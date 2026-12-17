"""Contact-only forearm hug of the imported carton; task-owned scene and measured acceptance.

Development candidate: not a qualified expert until recorded contact, retention,
support, prop displacement and both camera views have been reviewed.
"""
import json
import math

import numpy as np
from scipy.spatial.transform import Rotation
from scipy.optimize import lsq_linear

from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert import hands_open, stand, walk_to
from humanoid_newton.expert.bimanual import build_reference, kinematics, play_reference, measured_point, move_hands, solve_posture, support_robot_com
from humanoid_newton.expert.whole_body import BODY_JOINTS, FEET, WholeBodyIK

SIDES = ('left', 'right')


def _grip_entry_evidence(samples,minimum_N):
    """Check the established grip at each holding-stage entry, not just script completion."""
    evidence = {}
    for phase in ('lift','carry','above_deck','center_deck','place'):
        rows = [row for row in samples if row['stage']==phase][:5]
        medians = {side:float(np.median([row['normal_force_N'][side] for row in rows]))
                   if rows else 0. for side in SIDES}
        evidence[phase] = dict(periods=len(rows),median_normal_N=medians,
            loaded=bool(rows) and all(value>=minimum_N for value in medians.values()))
    return evidence


def _hug_contact_evidence(samples):
    """A rear forearm and a front hand patch on EACH side, not one first touch."""
    rows = samples[-5:]
    forces = {key:{side:float(np.median([row.get(key,{}).get(side,0.) for row in rows]))
                       if rows else 0. for side in SIDES}
              for key in ('forearm_normal_force_N','front_hand_normal_force_N')}
    return dict(periods=len(rows),median_N=forces,
                four_patches_loaded=len(rows)==5 and all(value>0. for pair in forces.values() for value in pair.values()))


class box_to_trolley(TaskEnv):
    read_contacts = True

    def start_upper_body(self):
        from humanoid_newton.env.robot import UPPER_BODY
        q = np.zeros(len(UPPER_BODY))
        for side, sign in [('left', 1), ('right', -1)]:
            for joint, value in self.config['expert']['start_arm'].items():
                q[UPPER_BODY.index(f'{side}_{joint}_joint')] = value*sign if joint == 'shoulder_roll' else value
        return q

    def _pose(self, name):
        items = [(label, value) for label, value in self.scene.object_pose().items()
                 if name in label.split('/')]
        if len(items) != 1:
            raise ValueError(f'Expected one rigid body for {name}: {[k for k, _ in items]}')
        return np.asarray(items[0][1][:3]), Rotation.from_quat(np.asarray(items[0][1])[ [4, 5, 6, 3]])

    def on_period(self):
        if not getattr(self, '_monitor', False):
            return
        box, rot = self._pose(self.config['expert']['box'])
        cart, _ = self._pose(self.config['expert']['trolley'])
        touching = {s: [] for s in SIDES}
        pressure = {s: 0. for s in SIDES}
        palm_pressure = {s: 0. for s in SIDES}
        front_pressure = {s: 0. for s in SIDES}
        forearm_pressure = {s: 0. for s in SIDES}
        cart_contacts = []
        box_robot_contacts = []
        contacts = self.contacts
        for ci, pair in enumerate(contacts.pairs if contacts is not None else ()):
            labels = [self.scene.labels[pair.body_a] if pair.body_a >= 0 else 'world',
                      self.scene.labels[pair.body_b] if pair.body_b >= 0 else 'world']
            if any('trolley' in x for x in labels) and contacts.spatial_forces_native is not None:
                cart_contacts.append(dict(bodies=labels,force_native=list(contacts.spatial_forces_native[ci])))
            if not any('big_box' in x for x in labels):
                continue
            if any('/g1/' in name for name in labels) and contacts.spatial_forces_native is not None:
                point = (contacts.points_a_local_m if 'big_box' in labels[0] else contacts.points_b_local_m)
                box_robot_contacts.append(dict(bodies=labels,force_native=list(contacts.spatial_forces_native[ci]),
                    box_point_local_m=None if point is None else list(point[ci])))
            for side in SIDES:
                touching[side].extend(x for x in labels if f'{side}_' in x and
                                      any(t in x for t in ('elbow', 'wrist', 'hand', 'finger', 'thumb')))
                if any(f'{side}_' in label and any(t in label for t in ('elbow','wrist','hand','finger','thumb')) for label in labels) and contacts.spatial_forces_native is not None:
                    # Newton 1.5.1 contacts.force: world force on body0, then COM torque ([N, N m]).
                    force = np.asarray(contacts.spatial_forces_native[ci][:3])
                    force_on_box = force if 'big_box' in labels[0] else -force
                    if hasattr(self, 'left'):
                        inward = -self.left if side == 'left' else self.left
                        value = max(0., float(force_on_box@inward))
                        pressure[side] += value
                        if any(side+'_'+part in label for label in labels for part in ('wrist','elbow')):
                            forearm_pressure[side] += value
                        if any(side+'_hand' in label for label in labels):
                            palm_pressure[side] += value
                            local = (contacts.points_a_local_m if 'big_box' in labels[0]
                                     else contacts.points_b_local_m)
                            if local is not None and float(np.asarray(local[ci])@self._box_forward_local)>0.:
                                front_pressure[side] += value
        self.samples.append(dict(t=self.scene.sim_time_s, stage=self.stage, box=box.tolist(),
                                 box_up=rot.apply([0, 0, 1]).tolist(), cart=cart.tolist(),
                                 contacts=touching, normal_force_N=pressure,hand_normal_force_N=palm_pressure,
                                 front_hand_normal_force_N=front_pressure,forearm_normal_force_N=forearm_pressure,cart_contacts=cart_contacts,box_robot_contacts=box_robot_contacts))

        # Log both sides of SONIC's reference/response map at the native rate.
        # References are encoder inputs, not measured joint or motor targets.
        robot = getattr(self,'robot',None)
        if robot is not None:
            held = robot.held_command()
            upper = held.get('upper_body')
            self.samples[-1].update(
                upper_body_reference_rad=None if upper is None else np.asarray(upper[0]).tolist(),
                measured_body_q_rad=np.asarray(robot.obs['body_q']).tolist(),
                measured_base_pose=np.asarray(robot.obs['floating_base_pose']).tolist(),
                planner_mode=held.get('mode'),motion_frame=robot.motion_frame())

    def _hands(self, centre, z, halfwidth):
        e = self.config['expert']
        # local +Y is the INSPIRE fingers; opposing palm normals point into the carton.
        finger = math.cos(math.radians(e['finger_pitch_deg']))*self.forward+math.sin(math.radians(e['finger_pitch_deg']))*np.array([0.,0.,1.])
        r = Rotation.from_matrix(np.column_stack((-self.left, finger, np.cross(-self.left,finger))))
        return {side: (np.r_[centre[:2], z] - e['wrist_back_m']*self.forward +
                       sign*halfwidth*self.left, r, np.zeros(3), None)
                for side, sign in (('left', 1), ('right', -1))}

    def _stream(self, keys, *, box_targets=None, hand_targets=None):
        kin = kinematics(self)
        ik = WholeBodyIK(kin.path)
        observed_q = np.asarray(self.robot.obs['body_q'])[
            [self.robot.names.index(n) for n in BODY_JOINTS]].copy()
        q = observed_q.copy()
        from humanoid_newton.env.robot import UPPER_BODY
        previous = getattr(self, '_last_reference_q', None)
        if previous is not None and self.robot.motion_frame() is not None:
            # Continue the commanded leg reference, not its gravity-loaded response.
            # Re-seeding from measured legs made each new stream partially unfold.
            for i,name in enumerate(BODY_JOINTS):
                if name not in UPPER_BODY:
                    q[i] = previous[i]
        self.record.setdefault('reference_starts', []).append(dict(t=self.scene.sim_time_s,
            phase=keys[0][1], observed_q=observed_q.tolist(), reference_q=q.tolist()))
        held = self.robot.held_command().get('upper_body')
        if held is not None:
            q = q.copy()
            for name, value in zip(UPPER_BODY, held[0]):
                q[BODY_JOINTS.index(name)] = value
        # Solve the support posture first. A high hand-position weight in the full
        # solve otherwise sacrifices torso/pelvis posture to unreachable low wrists.
        r0 = np.asarray(self.robot.obs['floating_base_pose'], float)
        ik.set(r0, observed_q)
        feet = {name: ik.pose(name) for name in FEET}
        com_xy = np.mean([p[:2] for p, _ in feet.values()], axis=0)
        body_root, body_q = r0.copy(), q.copy()
        prepared = []
        for duration, phase, goal in keys:
            goal = dict(goal)
            if goal.get('measured_seed'):
                body_root,body_q = r0.copy(),observed_q.copy()
                if goal.get('reference_grasp'):
                    for name in UPPER_BODY:
                        body_q[BODY_JOINTS.index(name)] = q[BODY_JOINTS.index(name)]
            target_com = com_xy+np.asarray(goal.get('com_offset_xy',[0.,0.]))
            if goal.get('loads'):
                support_target = target_com.copy()
                target_com = support_robot_com(support_target, ik.m.body_mass.sum(), goal['loads'])
                self.record.setdefault('payload_balance', []).append(dict(phase=phase,
                    support_xy=support_target.tolist(), robot_com_xy=target_com.tolist(),
                    robot_mass_kg=float(ik.m.body_mass.sum()),
                    loads=[dict(mass_kg=m, com_world_m=np.asarray(c).tolist()) for m,c in goal['loads']]))
            lower = {'waist_yaw_joint':-.03,'waist_roll_joint':-.03}|goal.get('joint_min',{})
            upper = {'waist_yaw_joint':.03,'waist_roll_joint':.03,
                     'waist_pitch_joint':self.config['expert']['pickup_waist_pitch_max_rad']}|goal.get('joint_max',{})
            body_root, body_q, support = solve_posture(ik, body_root, body_q, feet,
                pelvis_z=goal['pelvis_z'], torso_pitch=goal['torso_pitch'], hands={},
                com_xy=target_com, heading=self.robot.yaw(), keep_out=self._keep_out,
                torso_weight=goal.get('torso_weight',1.),
                pelvis_weight=20., joint_min=lower, joint_max=upper)
            # Re-solving the arms after support IK moved COM by up to 7 cm.
            # Warm-start naturally, then solve feet, hands and whole-robot COM together.
            from humanoid_newton.expert.bimanual import natural_arms
            body_q, figures = natural_arms(kin, ik, body_root, body_q, goal['hands'],
                prev=body_q, search=bool(goal.get('natural')), steady=bool(goal.get('steady')),
                keep_forearm=bool(goal.get('keep_forearm')),keep_from=q)
            body_root, body_q, coupled = solve_posture(ik, body_root, body_q, feet,
                pelvis_z=goal['pelvis_z'], torso_pitch=goal['torso_pitch'], hands=goal['hands'],
                com_xy=target_com, heading=self.robot.yaw(), keep_out=self._keep_out,
                torso_weight=goal.get('torso_weight',1.),
                pelvis_weight=20., hand_weight=20., iterations=500,
                posture=dict(zip(BODY_JOINTS, body_q)),
                joint_min=lower,joint_max=upper)
            self.record.setdefault('coupled_ik', []).append(dict(phase=phase,
                residual=coupled, natural_seed=figures))
            goal['body'] = (body_root.copy(), body_q.copy())
            # The solved body already includes its arms. Do not replace those arms
            # with a second uncoupled solve in build_reference.
            goal['hands'] = {}
            prepared.append((duration, phase, goal))
        keys = prepared
        roots, bodies, phases, residuals = build_reference(
            ik, self.robot.obs['floating_base_pose'], q, keys, heading=self.robot.yaw(), kin=kin,
            keep_out=self._keep_out)
        self.record.setdefault('ik', []).extend(residuals)
        if all(phase in ('lift','carry_hug','above_deck','center_deck','place') for phase in phases):
            lift = all(phase == 'lift' for phase in phases)
            label = 'lift' if lift else ('carry_hug' if all(p=='carry_hug' for p in phases) else 'placement')
            self._stream_with_pressure(roots,bodies,phases,label=label,
                                       preload_s=self.config['expert'].get('lift_preload_s',1.) if lift else 0.,
                                       box_targets=box_targets,hand_targets=hand_targets)
            self._last_reference_q = bodies[-1].copy()
            return
        is_clamp = all(phase == 'clamp' for phase in phases)
        played = play_reference(self, roots, bodies, phases, names_ik=BODY_JOINTS,
                               stop=(lambda frame: self._grip_ready()) if is_clamp else None)
        self._last_reference_q = bodies[min(played,len(bodies)-1)].copy()
        stopped = is_clamp and played < len(phases)-1
        if stopped:
            self.record['clamp_contact_stop'] = dict(t=self.scene.sim_time_s,
                force_N=self.samples[-1]['normal_force_N'],played=played,frames=len(phases))
        self.control_period(5 if stopped else 25)

    def _stream_with_pressure(self, roots, bodies, phases, *, label='lift', preload_s=1., box_targets=None, hand_targets=None):
        # Keep bilateral grip through a changing whole-body reference, as during walking.
        robot = self.robot
        kin = kinematics(self)
        order = [BODY_JOINTS.index(name) for name in robot.names]
        nominal = np.asarray(bodies)[:,order]
        preload = round(preload_s/.02)
        roots = np.concatenate((np.repeat(roots[:1],preload,axis=0),roots))
        nominal = np.concatenate((np.repeat(nominal[:1],preload,axis=0),nominal))
        phases = [label+'_preload']*preload+list(phases)
        if box_targets is not None:
            box_targets = np.concatenate((np.repeat(box_targets[:1],preload,axis=0),box_targets))
            if len(box_targets)!=len(nominal):
                raise ValueError('Box target and body reference lengths differ')
        if hand_targets is not None:
            hand_targets = [hand_targets[0]]*preload+list(hand_targets)
            if len(hand_targets)!=len(nominal):
                raise ValueError('Hand target and body reference lengths differ')
        guided_grasp = None
        if (label=='placement' and box_targets is not None and hand_targets is not None and
                self.config['expert'].get('placement_follow_actual_box',False)):
            box,rotation = self._pose(self.config['expert']['box'])
            guided_grasp = {side:(rotation.inv().apply(hand_targets[0][side]['p']-box),
                rotation.inv()*Rotation.from_matrix(hand_targets[0][side]['r'])) for side in SIDES}
        velocity_filtered = None
        delta = np.zeros_like(nominal[0])
        pressure_filtered = None
        two_patch = label=='placement' and hand_targets is not None and self.config['expert'].get('placement_two_patch',False)
        incremental = two_patch and self.config['expert'].get('placement_incremental',False)
        rear_filtered = dict(self.samples[-1]['forearm_normal_force_N']) if two_patch else None
        front_filtered = dict(self.samples[-1]['front_hand_normal_force_N']) if two_patch else None
        previous = nominal[0].copy()
        last = len(nominal)-1
        robot.stream_motion(roots,nominal)
        frame,settled = 0,0
        diagnostics = []
        enclosure_checked = False
        while True:
            if label=='lift' and preload and frame>=preload and not enclosure_checked:
                evidence = _hug_contact_evidence(self.samples)
                evidence['object_between_loaded_arms'] = self._grip_ready()
                evidence['enclosed'] = evidence['four_patches_loaded'] and evidence['object_between_loaded_arms']
                self.record['prelift_enclosure'] = evidence
                if not evidence['enclosed']:
                    raise ExpertFailure('No measured bilateral forearm/front-hand enclosure after preload')
                enclosure_checked = True
            k = min(frame+1,last)
            q = nominal[k].copy()
            pressure = self.samples[-1]['normal_force_N']
            target_pressures = {side:self.config['expert']['carry_normal_force_N'] for side in SIDES}
            lateral_error = 0.
            hand_errors = {}
            guided_hands = None
            if guided_grasp is not None:
                # Keep the acquired grasp on the REAL carton while the outer goal
                # moves it. An ideal-world hand target can race ahead of a tilting
                # load and lift the fingers above its side wall.
                actual_box,actual_rotation = self._pose(self.config['expert']['box'])
                first = SIDES[0]
                desired_rotation = Rotation.from_matrix(hand_targets[k][first]['r'])*guided_grasp[first][1].inv()
                fraction = self.config['expert']['placement_object_guidance_fraction']
                guided_box = actual_box+fraction*(box_targets[k]-actual_box)
                guided_rotation = Rotation.from_rotvec(fraction*(desired_rotation*actual_rotation.inv()).as_rotvec())*actual_rotation
                guided_hands = {side:dict(p=guided_box+guided_rotation.apply(point),
                    r=(guided_rotation*rotation).as_matrix()) for side,(point,rotation) in guided_grasp.items()}
            if box_targets is not None:
                now,prior = self.samples[-1],self.samples[-2]
                current = np.asarray(now['box'])
                velocity = (current-np.asarray(prior['box']))/max(now['t']-prior['t'],1e-9)
                velocity_filtered = velocity if velocity_filtered is None else velocity_filtered+.25*(velocity-velocity_filtered)
                desired_velocity = (box_targets[k]-box_targets[max(k-1,0)])/.02
                lateral_error = float((box_targets[k]-current)@self.left)
                speed_error = float((desired_velocity-velocity_filtered)@self.left)
                drive = (self.config['expert']['placement_center_gain_N_per_m']*lateral_error+
                         self.config['expert']['placement_center_damping_Ns_per_m']*speed_error)
                margin = self.config['expert']['carry_normal_force_N']-self.config['expert']['lift_min_normal_force_N']
                drive = float(np.clip(drive,-margin,margin))
                target_pressures = {side:value-sign*drive for (side,sign),value in
                    zip([('left',1),('right',-1)],target_pressures.values())}
            if pressure_filtered is None:
                pressure_filtered = dict(pressure)
            joint_patch_sides = []
            wrist_comfort_sides = []
            patch_targets = {}
            for side,sign in [('left',1),('right',-1)]:
                pressure_filtered[side] += .25*(pressure[side]-pressure_filtered[side])
                arm = [name for name in robot.names if name.startswith(side+'_') and
                       any(t in name for t in ('shoulder','elbow','wrist'))]
                ix = [robot.names.index(name) for name in arm]
                if incremental:
                    # Continue the held encoder reference. A moving ideal FK seed
                    # plus a bounded offset can pull a blocked grasp off its object.
                    q[ix] = previous[ix]
                else:
                    q[ix] += delta[ix]
                # Loaded arms can be far from their encoder references. Linearize
                # native contact feedback on the measured geometry, not a virtual
                # pose whose hands can lie deep inside the carton.
                evaluate = np.asarray(robot.obs['body_q']).copy()
                kin.set(robot.obs['floating_base_pose'],dict(zip(robot.names,evaluate)))
                normal_jac = sign*self.left@kin.jacobian(side+'_hand_base_link',arm)[:3]
                weight = np.array([.1 if 'wrist' in name else 1. for name in arm])
                direction = normal_jac*weight**2
                error = target_pressures[side]-pressure_filtered[side]
                step = -.00015*error*direction/(float(normal_jac@direction)+.001)
                correction_limit = np.array([.70 if any(j in name for j in ('wrist_pitch','wrist_yaw')) else .5 for name in arm])
                if hand_targets is not None:
                    # Retain normal force while correcting the two unconstrained
                    # tangential coordinates and hand turn. Front-palm force stays active.
                    actual,actual_r = measured_point(self,side,np.zeros(3),kin)
                    kin.set(robot.obs['floating_base_pose'],dict(zip(robot.names,evaluate)))
                    jac = kin.jacobian(side+'_hand_base_link',arm)
                    desired = hand_targets[k][side] if guided_hands is None else guided_hands[side]
                    position_error = desired['p']-actual
                    turn = (Rotation.from_matrix(desired['r'])*Rotation.from_matrix(actual_r).inv()).as_rotvec()
                    rear_jac = self._forearm_contact_jacobian(side,sign,arm,kin) if two_patch else None
                    if rear_jac is not None:
                        # Jointly retain the actual rear/front patches. Shoulder and
                        # elbow motion can supply the moment when wrists are at their
                        # comfort bound; two independent integrators cannot do that.
                        rear_filtered[side] += .25*(self.samples[-1]['forearm_normal_force_N'][side]-rear_filtered[side])
                        front_filtered[side] += .25*(self.samples[-1]['front_hand_normal_force_N'][side]-front_filtered[side])
                        front_target = self.config['expert']['palm_support_normal_force_N']
                        rear_target = max(0.,target_pressures[side]-front_target)
                        front_jac = self._front_palm_jacobian(side,sign,arm,kin)
                        J = np.vstack((self.forward@jac[:3],jac[2],rear_jac,front_jac,.15*jac[3:]))
                        task_error = np.r_[.08*float(self.forward@position_error),.08*position_error[2],
                            -.00015*(rear_target-rear_filtered[side]),
                            -.00012*(front_target-front_filtered[side]),.03*turn]
                        normal_rows = slice(2,4)
                        joint_patch_sides.append(side)
                        patch_targets[side] = dict(forearm_N=rear_target,front_N=front_target)
                    else:
                        J = np.vstack((self.forward@jac[:3],jac[2],sign*self.left@jac[:3],.15*jac[3:]))
                        task_error = np.r_[.08*float(self.forward@position_error),
                                           .08*position_error[2],-.00015*error,.03*turn]
                        normal_rows = slice(2,3)
                    wrist_actual = None
                    if label=='placement' and self.config['expert'].get('placement_measured_wrist_comfort',False):
                        wrist_indices = [arm.index(side+'_wrist_'+joint+'_joint') for joint in ('pitch','yaw')]
                        wrist_actual = evaluate[ix][wrist_indices]
                        bend = float(np.linalg.norm(wrist_actual))
                        comfort = self.config['expert']['max_wrist_bend_rad']
                        if bend>comfort:
                            # Actual joints, not their motion-encoder inputs, must
                            # remain comfortable. Share correction with the arm;
                            # do not wind up the separate distal-force integrator.
                            excess = wrist_actual*(1.-comfort/bend)
                            posture_jac = np.eye(len(arm))[wrist_indices]
                            strength = self.config['expert']['placement_wrist_comfort_weight']
                            gain = self.config['expert']['placement_wrist_comfort_gain']
                            J = np.vstack((J,strength*posture_jac))
                            task_error = np.r_[task_error,-strength*gain*excess]
                            wrist_comfort_sides.append(side)
                    weighted = J*weight
                    weighted[normal_rows] *= 10.
                    task_error[normal_rows] *= 10.
                    ranges = np.array([kin.model.joint(name).range for name in arm]).T
                    low = ranges[0].copy() if incremental else np.maximum(ranges[0],nominal[k,ix]-correction_limit)
                    high = ranges[1].copy() if incremental else np.minimum(ranges[1],nominal[k,ix]+correction_limit)
                    elbow = arm.index(side+'_elbow_joint')
                    low[elbow] = max(low[elbow],self.config['expert']['place_elbow_min_rad'])
                    lo = np.clip(low-q[ix],-.015,.015)
                    hi = np.maximum(np.clip(high-q[ix],-.015,.015),lo+1e-10)
                    system = np.vstack((weighted,np.sqrt(.001)*np.eye(len(arm))))
                    step = weight*lsq_linear(system,np.r_[task_error,np.zeros(len(arm))],
                        bounds=(lo/weight,hi/weight),method='bvls').x
                    hand_errors[side] = dict(actual_m=actual.tolist(),target_m=desired['p'].tolist(),
                        ideal_target_m=hand_targets[k][side]['p'].tolist(),
                        forward_m=float(self.forward@position_error),vertical_m=float(position_error[2]),
                        rotation_rad=float(np.linalg.norm(turn)),
                        measured_wrist_rad=None if wrist_actual is None else wrist_actual.tolist(),
                        measured_wrist_comfort_active=side in wrist_comfort_sides)
                limits = np.array([kin.model.joint(name).range for name in arm]).T
                if incremental:
                    q[ix] = np.clip(q[ix]+np.clip(step,-.015,.015),limits[0],limits[1])
                else:
                    delta[ix] = np.clip(delta[ix]+np.clip(step,-.015,.015),-correction_limit,correction_limit)
                    q[ix] = np.clip(nominal[k,ix]+delta[ix],limits[0],limits[1])
                delta[ix] = q[ix]-nominal[k,ix]
            front_force_sides = tuple(side for side in SIDES
                                      if side not in joint_patch_sides and side not in wrist_comfort_sides)
            if label=='placement' and not self.config['expert'].get('placement_front_force_feedback',True):
                front_force_sides = ()
            q = self._support_palms(q,force_sides=front_force_sides)
            delta = q-nominal[k]
            robot.command(mode=0,upper_body=q,upper_body_velocity=(q-previous)/.02)
            robot.send_command_now()
            previous = q.copy()
            self.stage = phases[min(frame,last)]
            self.control_period(1)
            frame = robot.motion_frame()
            if frame%10 == 0 and (not diagnostics or self.scene.sim_time_s-diagnostics[-1]['t'] >= .19):
                diagnostics.append(dict(t=self.scene.sim_time_s,pressure_N=dict(pressure_filtered),
                    delta_max_rad=float(np.abs(delta).max()),bottom_m=self._box_bottom(),palm_pressure_N=dict(self._palm_filtered),
                    lateral_error_m=lateral_error,target_pressure_N=dict(target_pressures),
                    hand_errors=hand_errors,patch_targets_N=patch_targets,
                    forearm_pressure_N=None if rear_filtered is None else dict(rear_filtered),
                    front_pressure_N=None if front_filtered is None else dict(front_filtered),
                    q_command=q.tolist(),q_nominal=nominal[k].tolist()))
            if frame >= last:
                settled += 1
                if settled >= 25:
                    break
        self.record[label+'_pressure_final_N'] = dict(pressure_filtered)
        self.record.setdefault(label+'_pressure_trace',[]).extend(diagnostics)

    def _front_palm_jacobian(self, side, sign, joints, kin):
        """Normal motion at a front-half hand patch, not a rear thumb/palm contact."""
        patches = []
        contacts = self.contacts
        if contacts is not None and contacts.points_a_local_m is not None:
            for i,pair in enumerate(contacts.pairs):
                labels = [self.scene.labels[b] if b>=0 else 'world' for b in (pair.body_a,pair.body_b)]
                if not any('big_box' in label for label in labels):
                    continue
                box_index = 0 if 'big_box' in labels[0] else 1
                robot_index = 1-box_index
                if '/g1/'+side+'_hand' not in labels[robot_index]:
                    continue
                points = (contacts.points_a_local_m,contacts.points_b_local_m)
                if float(np.asarray(points[box_index][i])@self._box_forward_local)<=0.:
                    continue
                force = np.asarray(contacts.spatial_forces_native[i][:3])*(1 if box_index==0 else -1)
                load = max(0.,float(force@(-sign*self.left)))
                # All arm joints are upstream of the hand base. Express the
                # actual patch there, so a curled finger needs no open-finger FK.
                hand_name = side+'_hand_base_link'
                hand_p,hand_q = self.scene.body_pose('g1/'+hand_name)
                body_p,body_q = self.scene.body_pose(labels[robot_index])
                hand_r = Rotation.from_quat(np.asarray(hand_q)[[1,2,3,0]])
                body_r = Rotation.from_quat(np.asarray(body_q)[[1,2,3,0]])
                world = body_p+body_r.apply(points[robot_index][i])
                point_h = hand_r.inv().apply(world-hand_p)
                patches.append((hand_name,point_h,load))
        if patches:
            active = [patch for patch in patches if patch[2]>0.]
            patches = active or [(body,point,1.) for body,point,_ in patches]
            self._front_palm_patches[side] = patches
        else:
            patches = self._front_palm_patches.get(side,[])
        if not patches:
            patches = [(side+'_hand_base_link',self._front_palm_points[side],1.)]
        normal = sign*self.left
        return sum(weight*(normal@kin.jacobian(body,joints,point_local_m=point)[:3])
                   for body,point,weight in patches)/sum(weight for _,_,weight in patches)

    def _forearm_contact_jacobian(self,side,sign,joints,kin):
        """Force-weighted native elbow/wrist patch motion in measured geometry."""
        patches = []
        contacts = self.contacts
        if contacts is not None and contacts.points_a_local_m is not None:
            for i,pair in enumerate(contacts.pairs):
                labels = [self.scene.labels[b] if b>=0 else 'world' for b in (pair.body_a,pair.body_b)]
                if not any('big_box' in label for label in labels):
                    continue
                box_index = 0 if 'big_box' in labels[0] else 1
                robot_index = 1-box_index
                body = labels[robot_index].rsplit('/',1)[-1]
                if not (body.startswith(side+'_') and any(part in body for part in ('_elbow','_wrist'))):
                    continue
                point = (contacts.points_a_local_m,contacts.points_b_local_m)[robot_index][i]
                force = np.asarray(contacts.spatial_forces_native[i][:3])*(1 if box_index==0 else -1)
                load = max(0.,float(force@(-sign*self.left)))
                patches.append((body,np.asarray(point,float).copy(),load))
        cache = self._forearm_patches
        if patches:
            active = [patch for patch in patches if patch[2]>0.]
            patches = active or [(body,point,1.) for body,point,_ in patches]
            cache[side] = patches
        else:
            patches = cache.get(side,[])
        if not patches:
            return None  # Use established feedback without inventing a loaded patch.
        return sum(weight*(sign*self.left@kin.jacobian(body,joints,point_local_m=point)[:3])
                   for body,point,weight in patches)/sum(weight for _,_,weight in patches)

    def _support_palms(self, q, target_normal_N=None, *, force_sides=None):
        # A second open-hand patch in front supplies pitching moment;
        # two rear forearm contacts alone let the carton rotate like a hinge.
        kin, robot = kinematics(self), self.robot
        pressure = self.samples[-1]['front_hand_normal_force_N']
        force_sides = SIDES if force_sides is None else force_sides
        if self._palm_filtered is None:
            self._palm_filtered = dict(pressure)
        from humanoid_newton.env.robot import UPPER_BODY
        for side, sign in [('left', 1), ('right', -1)]:
            self._palm_filtered[side] += .25*(pressure[side]-self._palm_filtered[side])
            names = [side+'_wrist_'+j+'_joint' for j in ('pitch','yaw')]
            ix = [robot.names.index(name) for name in names]
            if side in force_sides:
                evaluate = np.asarray(robot.obs['body_q']).copy()
                kin.set(robot.obs['floating_base_pose'],dict(zip(robot.names,evaluate)))
                jac = self._front_palm_jacobian(side,sign,names,kin)
                target = self.config['expert']['palm_support_normal_force_N'] if target_normal_N is None else target_normal_N
                error = target-self._palm_filtered[side]
                step = -.00012*error*jac/(float(jac@jac)+.001)
                q[ix] += np.clip(step,-.01,.01)
            limits = np.array([kin.model.joint(name).range for name in names]).T
            q[ix] = np.clip(q[ix],limits[0],limits[1])
            bend = float(np.linalg.norm(q[ix]))
            if bend > self.config['expert']['max_wrist_bend_rad']:
                q[ix] *= self.config['expert']['max_wrist_bend_rad']/bend
            previous = self._palm_command.get(side)
            if previous is None:
                held = robot.held_command().get('upper_body')
                previous = (np.array([held[0][UPPER_BODY.index(name)] for name in names])
                            if held is not None else np.asarray(robot.obs['body_q'])[ix].copy())
            change = q[ix]-previous
            # Both endpoints are inside the wrist comfort ball after initial
            # acquisition. A convex blend retains that bound without a jump.
            scale = max(1.,float(np.abs(change).max())/.015)
            q[ix] = previous+change/scale
            self._palm_command[side] = q[ix].copy()
        return q

    def _grip_ready(self):
        recent = self.samples[-5:]
        minimum = self.config['expert']['lift_min_normal_force_N']
        if len(recent) < 5 or not all(np.median([r['normal_force_N'][s] for r in recent]) >= minimum for s in SIDES):
            return False
        box,rotation = self._pose(self.config['expert']['box'])
        centre = box+rotation.apply([0.,0.,self.config['expert']['box_size_m'][2]/2])
        left = measured_point(self,'left',np.zeros(3))[0]
        right = measured_point(self,'right',np.zeros(3))[0]
        return bool((left-centre)@self.left > 0 and (right-centre)@self.left < 0)

    def _correct(self, centre, z, halfwidth):
        # Correct the full-body reference, as in the b4 streamed convergence routine.
        # A planner-only arm update leaves the encoder's held motion reference unchanged.
        e = self.config['expert']
        goals = self._hands(centre, z, halfwidth)
        bias = {side: np.zeros(3) for side in SIDES}
        for iteration in range(4):
            if self.stage == 'clamp' and self._grip_ready():
                return
            error = {side: measured_point(self, side, np.zeros(3))[0]-goals[side][0] for side in SIDES}
            self.record.setdefault('corrections', []).append(dict(iteration=iteration,
                error_m={s: v.tolist() for s,v in error.items()}))
            if max(np.linalg.norm(v) for v in error.values()) < .015:
                break
            bias = {side: bias[side]+.8*error[side] for side in SIDES}
            hands = {side: (h[0]-bias[side], *h[1:]) for side,h in goals.items()}
            if self.stage == 'clamp':
                self._grasp_bias = {side: value.copy() for side,value in bias.items()}
            self._stream([(1., self.stage, dict(pelvis_z=e['crouch_height_m'],
                torso_pitch=e['crouch_pitch_rad'], hands=hands))])

    def _bring_in_for_carry(self):
        """Bring an already lifted load toward the torso through native contact."""
        e = self.config['expert']
        pull = e.get('carry_hug_pull_m',0.)
        if not pull:
            return
        box,_ = self._pose(e['box'])
        near = box-pull*self.forward-.5*e['box_size_m'][1-int(e.get('grasp_lateral_axis',0))]*self.forward
        self._keep_out = [(body,point,near,normal,clearance)
                          for body,point,_,normal,clearance in self._keep_out]
        hands = {}
        for side in SIDES:
            p,r = measured_point(self,side,np.zeros(3))
            hands[side] = (p-pull*self.forward,Rotation.from_matrix(r),np.zeros(3),None)
        self._stream([(e['carry_hug_s'],'carry_hug',dict(pelvis_z=.78,torso_pitch=.05,
            hands=hands,natural=True,keep_forearm=True,torso_weight=1.,
            joint_min=e.get('pickup_joint_min',{}),joint_max=e.get('pickup_joint_max',{})))])
        evidence = _hug_contact_evidence(self.samples)
        evidence['object_between_loaded_arms'] = self._grip_ready()
        self.record['carry_hug_enclosure'] = evidence
        if not (evidence['four_patches_loaded'] and evidence['object_between_loaded_arms']):
            raise ExpertFailure('Lost measured forearm/front-hand enclosure while bringing load toward torso')

    def _begin_carry_force(self):
        from humanoid_newton.expert.bimanual import commanded_body
        self._force_q = commanded_body(self)
        self._force_nominal = self._force_q.copy()
        self._force_filtered = None

    def _carry_force(self, remaining_m):
        # Bilateral contact pressure, not an attachment: all forces still come from
        # the registered robot motors and native rigid contacts.
        kin = kinematics(self)
        robot = self.robot
        pressure = self.samples[-1]['normal_force_N']
        if self._force_filtered is None:
            self._force_filtered = dict(pressure)
        q = np.asarray(robot.obs['body_q']).copy()
        from humanoid_newton.env.robot import UPPER_BODY
        for name in UPPER_BODY:
            q[robot.names.index(name)] = self._force_q[robot.names.index(name)]
        for side, sign in [('left', 1), ('right', -1)]:
            self._force_filtered[side] += .25*(pressure[side]-self._force_filtered[side])
            arm = [n for n in robot.names if n.startswith(side+'_') and
                   any(t in n for t in ('shoulder', 'elbow', 'wrist'))]
            ix = [robot.names.index(n) for n in arm]
            kin.set(robot.obs['floating_base_pose'],dict(zip(robot.names,robot.obs['body_q'])))
            jac = kin.jacobian(side+'_hand_base_link', arm)[:3]
            normal_jac = sign*self.left@jac
            weight = np.array([.1 if 'wrist' in n else 1. for n in arm])
            direction = normal_jac*weight**2
            error = self.config['expert']['carry_normal_force_N']-self._force_filtered[side]
            step = -.00015*error*direction/(float(normal_jac@direction)+.001)
            q[ix] += np.clip(step, -.015, .015)
            limits = np.array([kin.model.joint(n).range for n in arm]).T
            q[ix] = np.clip(q[ix], np.maximum(limits[0], self._force_nominal[ix]-.2),
                           np.minimum(limits[1], self._force_nominal[ix]+.2))
            self._force_q[ix] = q[ix]
        q = self._support_palms(q)
        self._force_q = q.copy()
        return q

    def _box_corners(self):
        import itertools
        e = self.config['expert']
        p,r = self._pose(e['box'])
        a,b,c = e['box_size_m']
        corners = np.array(list(itertools.product([-a/2,a/2],[-b/2,b/2],[0,c])))
        return r.apply(corners)+p

    def _box_bottom(self):
        return float(self._box_corners()[:,2].min())

    def _deck_evidence(self):
        """Measured load, upright pose and entire footprint; load alone can be a drop."""
        e = self.config['expert']
        cart,cr = self._pose(e['trolley'])
        _,br = self._pose(e['box'])
        corners = cr.inv().apply(self._box_corners()-cart)
        tilt = math.degrees(math.acos(np.clip(br.apply([0.,0.,1.])[2],-1.,1.)))
        return dict(load_N=self._deck_load(),
            full_footprint_inside=bool(np.all(np.abs(corners[:,:2])<=np.asarray(e['deck_size_m'])/2)),
            tilt_deg=tilt,upright=tilt<self.config['success']['max_tilt_deg'],
            bottom_gap_m=float(corners[:,2].min()-e['deck_top_m']))

    def _deck_load(self):
        total = 0.
        if self.contacts is None or self.contacts.spatial_forces_native is None:
            return total
        for k,pair in enumerate(self.contacts.pairs):
            names = [self.scene.labels[b] if b >= 0 else 'world' for b in [pair.body_a,pair.body_b]]
            if any('big_box' in n for n in names) and any('trolley' in n for n in names):
                f = self.contacts.spatial_forces_native[k]
                total += max(0., f[2] if 'big_box' in names[0] else -f[2])
        return total

    def _prepare_pickup_stance(self):
        """Acquire a wider empty-hand stance by real, sequential foot motions."""
        from humanoid_newton.expert.whole_body import step_reference
        e = self.config['expert']
        settings = e.get('pickup_stance')
        if not settings or not settings.get('enabled',False):
            return
        robot,kin = self.robot,kinematics(self)
        self._stream([(settings['prepare_s'],'stance_prepare',dict(
            pelvis_z=settings['turn_height_m'],torso_pitch=0.,hands={}))])
        heading = math.atan2(self.forward[1],self.forward[0])
        for action in ('turn_left','turn_right','lower','spread_left','spread_right'):
            if action == 'lower':
                self._stream([(settings['prepare_s'],'stance_lower',dict(
                    pelvis_z=settings['spread_height_m'],torso_pitch=0.,hands={}))])
                continue
            side = action.rsplit('_',1)[-1]
            sign = 1 if side=='left' else -1
            observed = np.asarray(robot.obs['body_q'],float).copy()
            root = np.asarray(robot.obs['floating_base_pose'],float).copy()
            kin.set(root,dict(zip(robot.names,observed)))
            before = {which:kin.body_pose(which+'_ankle_roll_link')[0] for which in SIDES}
            target = before[side].copy()
            if action.startswith('spread'):
                box,_ = self._pose(e['box'])
                target += (sign*settings['halfwidth_m']-float((target-box)@self.left))*self.left
            candidates = []
            for count in settings['iterations']:
                ik = WholeBodyIK(kin.path)
                roots,bodies,phases,worst,_ = step_reference(ik,observed,root,list(robot.names),
                    foot=side,ankle_x=float(target[0]),land_y=float(target[1]),
                    land_yaw=heading+sign*settings['toe_out_rad'],hold_s=settings['hold_s'],recover_s=0.,
                    balance_arms=SIDES,balance_arm_excursion_rad=settings['arm_excursion_rad'],
                    pelvis_height_m=settings['turn_height_m'] if action.startswith('turn') else settings['spread_height_m'],
                    hold_waist=False,hold_body_orientation=False,iterations=count,pelvis_turn_weight=3.,
                    torso_weight=3.,shift_fraction=1.,**settings['step'])
                end = len(phases)-phases[::-1].index('hold')
                candidates.append((worst['foot_m']+worst['com_m'],roots[:end],bodies[:end],phases[:end],worst,count))
            _,roots,bodies,phases,worst,count = min(candidates,key=lambda row:row[0])
            robot.stream_motion(roots,bodies)
            frame,last = 0,len(phases)-1
            previous = bodies[0].copy()
            while True:
                k = min(frame+1,last)
                q = bodies[k]
                robot.command(mode=0,upper_body=q,upper_body_velocity=(q-previous)/.02)
                robot.send_command_now()
                previous = q.copy()
                self.stage = 'stance_'+action+'_'+phases[min(frame,last)]
                self.control_period(1)
                frame = robot.motion_frame()
                if frame>=last:
                    break
            self._last_reference_q = bodies[-1][[robot.names.index(name) for name in BODY_JOINTS]].copy()
            kin.set(robot.obs['floating_base_pose'],dict(zip(robot.names,robot.obs['body_q'])))
            self.record.setdefault('pickup_stance_steps',[]).append(dict(action=action,iterations=count,
                residual=worst,before={which:p.tolist() for which,p in before.items()},target=target.tolist(),
                after={which:kin.body_pose(which+'_ankle_roll_link')[0].tolist() for which in SIDES}))

    def _align_cart_feet(self):
        """Bring the leading foot back before bending beside the carton.

        Reuse the shared streamed single-foot step. Its IK sees measured arms
        for balance; the loaded arm command remains under pressure feedback.
        """
        from humanoid_newton.expert.whole_body import step_reference
        robot, kin = self.robot, kinematics(self)
        observed = np.asarray(robot.obs['body_q'],float).copy()
        root = np.asarray(robot.obs['floating_base_pose'],float).copy()
        kin.set(root,dict(zip(robot.names,observed)))
        before = {side:kin.body_pose(side+'_ankle_roll_link')[0] for side in SIDES}
        along = {side:float(p@self.forward) for side,p in before.items()}
        leading, rear = max(along,key=along.get), min(along,key=along.get)
        span = along[leading]-along[rear]
        if span <= 1e-6:
            return
        settings = dict(self.config['expert']['cart_step'])
        aim = before[leading]-(span+settings.pop('overshoot_m'))*self.forward
        hold_s, iterations = settings.pop('hold_s'), settings.pop('iterations')
        candidates = []
        for count in iterations:
            ik = WholeBodyIK(kin.path)
            roots,bodies,phases,worst,_ = step_reference(ik,observed,root,list(robot.names),
                foot=leading,ankle_x=float(aim[0]),land_y=float(aim[1]),land_yaw=robot.yaw(),
                held_arms=SIDES,hold_waist=True,hold_body_orientation=True,
                hold_s=hold_s,recover_s=0.,iterations=count,pelvis_turn_weight=10.,**settings)
            end = len(phases)-phases[::-1].index('hold')
            roots,bodies,phases = roots[:end],bodies[:end],phases[:end]
            candidates.append((worst['foot_m']+worst['com_m'],roots,bodies,phases,worst,count))
        _,roots,bodies,phases,worst,count = min(candidates,key=lambda c:c[0])
        self._begin_carry_force()
        robot.stream_motion(roots,bodies)
        frame,last = 0,len(phases)-1
        previous = self._force_q.copy()
        while True:
            self.stage = 'cart_step_'+phases[min(frame,last)]
            q = self._carry_force(0.)
            robot.command(mode=0,upper_body=q,upper_body_velocity=(q-previous)/.02)
            robot.send_command_now()
            previous = q.copy()
            self.control_period(1)
            frame = robot.motion_frame()
            if frame >= last:
                break
        self._last_reference_q = bodies[-1][[robot.names.index(n) for n in BODY_JOINTS]].copy()
        if not self.config['expert'].get('coupled_placement',False):
            robot.end_motion(upper_body=self._force_q.copy())
        kin.set(robot.obs['floating_base_pose'],dict(zip(robot.names,robot.obs['body_q'])))
        self.record['cart_foot_alignment'] = dict(leading=leading,span_before_m=span,
            aim=aim.tolist(),before={s:p.tolist() for s,p in before.items()},
            after={s:kin.body_pose(s+'_ankle_roll_link')[0].tolist() for s in SIDES},
            iterations=count,residual=worst,
            candidates=[dict(iterations=c[5],residual=c[4]) for c in candidates])

    def _encoder_grasp(self,box,rotation):
        """FK of the held SONIC input, explicitly separate from the physical grasp."""
        from humanoid_newton.expert.bimanual import commanded_body
        q = commanded_body(self)
        kin = kinematics(self)
        kin.set(self.robot.obs['floating_base_pose'],dict(zip(self.robot.names,q)))
        result = {}
        for side in SIDES:
            p,r = kin.hand_pose(side)
            result[side] = (rotation.inv().apply(p-box),rotation.inv()*Rotation.from_matrix(r))
        return result

    def _coupled_place(self,cart,cartrot,anchors):
        """Extend the retained load over the deck before lowering it beside the legs."""
        e = self.config['expert']
        axis = int(e.get('grasp_lateral_axis',0))
        forward = np.cross(-cartrot.apply(np.eye(3)[axis]),[0.,0.,1.])
        forward /= np.linalg.norm(forward)
        rear_faces = [cart+cartrot.apply([offset,0.,0.])-.5*e['box_size_m'][1-axis]*forward
                      for offset in (e['carry_lateral_offset_m'],e['deck_lateral_offset_m'])]
        near = min(rear_faces,key=lambda point:float(point@forward))
        self._keep_out = [(side+'_knee_link',point,near,forward,e['knee_clearance_m'])
            for side in SIDES for point in ((.064,0,.017),(.059,0,-.093),(.052,0,-.161),(.042,0,-.201))]
        limit = e['max_wrist_bend_rad']/math.sqrt(2.)
        lower = {side+'_wrist_'+joint+'_joint':-limit for side in SIDES for joint in ('pitch','yaw')}
        lower.update({side+'_elbow_joint':e['place_elbow_min_rad'] for side in SIDES})
        lower['waist_pitch_joint'] = 0.
        upper = {side+'_wrist_'+joint+'_joint':limit for side in SIDES for joint in ('pitch','yaw')}
        from humanoid_newton.expert.whole_body import smooth
        clear_first = e.get('place_center_before_lower',False)
        start,_ = self._pose(e['box'])
        clear_z = max(e['deck_top_m']+e['place_clearance_m'],float(start[2]-cart[2])) if clear_first else e['deck_top_m']+e['place_clearance_m']
        high_height = e['place_extend_pelvis_z_m'] if clear_first else e['place_above_pelvis_z_m']
        high_pitch = e['place_extend_torso_pitch_rad'] if clear_first else e['place_torso_pitch_rad']
        # A direct high approach avoids an intermediate offset that can force a
        # loaded wrist to the edge of its reach. Native enclosure is still checked.
        above_offset = e['deck_lateral_offset_m'] if e.get('place_direct_to_center',False) else e['carry_lateral_offset_m']
        high_specs = [
            ('above_deck',above_offset,clear_z,high_height,high_pitch,e['place_above_s']),
            ('center_deck',e['deck_lateral_offset_m'],clear_z,high_height,high_pitch,e['place_center_s'])]
        low_specs = [('place',e['deck_lateral_offset_m'],e['deck_top_m']+.002,
                      e['place_pelvis_z_m'],e['place_torso_pitch_rad'],e['place_lower_s'])]
        self.record['placement_anchor_local_m'] = {side:p.tolist() for side,(p,_) in anchors.items()}
        payload = None
        if e.get('placement_payload_balance',False):
            index = self.scene.body_index('objects/'+e['box'])
            masses = self.scene.model.body_mass.numpy()
            payload = (float(masses[index]), np.asarray(self.scene.model.body_com.numpy()[index],float))
            self.record['payload_model'] = dict(body_label=self.scene.labels[index],
                mass_kg=payload[0], com_local_m=payload[1].tolist(),
                native_robot_mass_kg=float(sum(m for label,m in zip(self.scene.labels,masses) if '/g1/' in label)))

        def stream_specs(specs,grasp):
            start,start_r = self._pose(e['box'])
            reference_grasp = e.get('placement_reference_grasp',False)
            planning_grasp = self._encoder_grasp(start,start_r) if reference_grasp else grasp
            targets = [start.copy()]
            hand_targets = [{side:dict(p=start+start_r.apply(p),r=(start_r*r).as_matrix())
                             for side,(p,r) in grasp.items()}]
            keys = []
            for phase,offset,z,height,pitch,seconds in specs:
                centre = cart+cartrot.apply([offset,0.,0.]);centre[2]=cart[2]+z
                count = round(seconds/.02)
                for frame in range(1,count+1):
                    u = smooth(frame/count)
                    position = start+u*(centre-start)
                    rotation = Rotation.from_rotvec(u*(cartrot*start_r.inv()).as_rotvec())*start_r
                    targets.append(position)
                    hand_targets.append({side:dict(p=position+rotation.apply(p),r=(rotation*r).as_matrix())
                                         for side,(p,r) in grasp.items()})
                start,start_r = centre.copy(),cartrot
                # Feedforward remains in encoder-reference FK space. Feedback
                # targets above remain measured physical grasp transforms.
                hands = {side:(centre+cartrot.apply(p),cartrot*r,np.zeros(3),None)
                         for side,(p,r) in planning_grasp.items()}
                keys.append((seconds,phase,dict(pelvis_z=height,torso_pitch=pitch,
                    torso_weight=e['place_torso_weight'],hands=hands,natural=True,keep_forearm=True,
                    measured_seed=(phase==specs[0][0]),reference_grasp=reference_grasp,
                    joint_min=lower,joint_max=upper,
                    loads=[] if payload is None else [(payload[0],centre+cartrot.apply(payload[1]))],
                    com_offset_xy=(e['place_com_lateral_m']*self.left[:2]))))
            self.record.setdefault('placement_segments',[]).append(dict(
                phases=[spec[0] for spec in specs],box_targets=np.asarray(targets),hand_targets=hand_targets,
                planning_grasp_space='encoder_reference_fk' if reference_grasp else 'measured_fk',
                planning_grasp_local_m={side:p.tolist() for side,(p,_) in planning_grasp.items()},
                planning_grasp_rotation_xyzw={side:r.as_quat().tolist() for side,(_,r) in planning_grasp.items()},
                physical_grasp_local_m={side:p.tolist() for side,(p,_) in grasp.items()}))
            self.record['placement_box_targets'] = np.concatenate([segment['box_targets'] for segment in self.record['placement_segments']])
            self.record['placement_hand_targets'] = [row for segment in self.record['placement_segments'] for row in segment['hand_targets']]
            self._stream(keys,box_targets=np.asarray(targets),hand_targets=hand_targets)

        if not clear_first:
            stream_specs(high_specs+low_specs,anchors)
            return
        stream_specs(high_specs,anchors)
        support = self._deck_evidence()
        enclosure = _hug_contact_evidence(self.samples)
        enclosure['object_between_loaded_arms'] = self._grip_ready()
        self.record['prelower_deck_alignment'] = support
        self.record['prelower_enclosure'] = enclosure
        if not (support['upright'] and support['full_footprint_inside'] and
                enclosure['four_patches_loaded'] and enclosure['object_between_loaded_arms']):
            raise ExpertFailure(f'Box is not enclosed upright over the whole deck before lowering: {support}, {enclosure}')
        # Continue from the measured, still-loaded grasp rather than accumulating
        # the encoder's imperfect high-segment endpoint as a physical anchor.
        box,rotation = self._pose(e['box'])
        grasp = {}
        for side in SIDES:
            p,r = measured_point(self,side,np.zeros(3))
            grasp[side] = (rotation.inv().apply(p-box),rotation.inv()*Rotation.from_matrix(r))
        self.record['placement_lower_anchor_local_m'] = {side:p.tolist() for side,(p,_) in grasp.items()}
        stream_specs(low_specs,grasp)

    def _hybrid_place(self, cart, cartrot):
        from humanoid_newton.expert.bimanual import commanded_body
        self._hybrid_q = commanded_body(self)
        self._hybrid_bias = {s: None for s in SIDES}
        self._hybrid_rotbias = {s: None for s in SIDES}
        self._hybrid_pressure = None
        e = self.config['expert']
        box, rotation = self._pose(e['box'])
        anchors = {}
        for side in SIDES:
            p,r = measured_point(self,side,np.zeros(3))
            anchors[side] = (rotation.inv().apply(p-box),rotation.inv()*Rotation.from_matrix(r))
        if e.get('coupled_placement',False):
            self._coupled_place(cart,cartrot,anchors)
        else:
            goal = cart+cartrot.apply([e['carry_lateral_offset_m'],0.,0.])
            goal[2] = cart[2]+e['deck_top_m']+e['place_clearance_m']
            # Keep the tilted envelope outside the handle until the box is upright.
            self._hybrid_segment('above_deck',box,rotation,goal,cartrot,anchors,
                e['place_above_s'],.65,e['place_waist_pitch_rad'])
            box, rotation = self._pose(e['box'])
            goal = cart+cartrot.apply([e['deck_lateral_offset_m'],0.,0.])
            goal[2] = cart[2]+e['deck_top_m']+e['place_clearance_m']
            self._hybrid_segment('center_deck',box,rotation,goal,cartrot,anchors,
                e['place_center_s'],.65,e['place_waist_pitch_rad'])
            box, rotation = self._pose(e['box'])
            goal[2] = cart[2]+e['deck_top_m']+.002
            self._hybrid_segment('place',box,rotation,goal,cartrot,anchors,
                e['place_lower_s'],e['place_pelvis_z_m'],e['place_waist_pitch_rad'])
        support = self._deck_evidence()
        load = support['load_N']
        self.record['deck_load_before_release_N'] = load
        self.record['deck_evidence_before_release'] = support
        if (load<=0. or abs(support['bottom_gap_m'])>.025 or not support['upright'] or
                not support['full_footprint_inside'] or not self._grip_ready()):
            raise ExpertFailure(f'Box is not held upright and supported on the whole deck before release: {support}')
        # Release from the measured contact pose, not an imperfect ideal deck goal.
        box, rotation = self._pose(e['box'])
        anchors = {}
        for side in SIDES:
            p, r = measured_point(self,side,np.zeros(3))
            anchors[side] = (rotation.inv().apply(p-box),rotation.inv()*Rotation.from_matrix(r))
        goal, cartrot = box, rotation
        self._hybrid_q = commanded_body(self)
        self._hybrid_bias = {s: None for s in SIDES}
        self._hybrid_rotbias = {s: None for s in SIDES}
        self._hybrid_pressure = None
        release_pitch = (self._hybrid_q[self.robot.names.index('waist_pitch_joint')]
                         if self.robot.motion_frame() is not None else e['place_waist_pitch_rad'])
        # Open the fingers while supported; keep thumb opposition until clear.
        from humanoid_newton.expert.hand_frames import OPEN_THUMB_OPPOSED
        self.robot.set_hands(left=OPEN_THUMB_OPPOSED,right=OPEN_THUMB_OPPOSED)
        # Relax both rear forearms and front fingers before withdrawing.
        self._hybrid_segment('release_relax',goal,cartrot,goal,cartrot,anchors,
            e['release_relax_s'],e['place_pelvis_z_m'],release_pitch,release=True)
        self._hybrid_segment('release',goal,cartrot,goal-e['release_withdraw_m']*self.forward,
            cartrot,anchors,e['place_release_s'],e['place_pelvis_z_m'],
            release_pitch,withdraw=True)
        hands_open(self)
        if self.robot.motion_frame() is not None:
            self.robot.end_motion(upper_body=self.robot.held_command()['upper_body'][0].copy())
        self.stage = 'retreat_clear'
        self.record['retreat'] = walk_to(self, (cart-.57*self.forward)[:2],
            math.degrees(math.atan2(self.forward[1],self.forward[0])),e['speed_mps'],
            radius_m=.06,yaw_tol_deg=5.,holding=SIDES,face_travel=False,max_walks=1,
            final_turn=False,settle_s=.3,slowdown_per_s=None)

    def _hybrid_segment(self,phase,p0,r0,p1,r1,anchors,seconds,height,pitch,release=False,withdraw=False):
        from humanoid_newton.env.robot import UPPER_BODY
        from humanoid_newton.expert.whole_body import smooth
        kin = kinematics(self)
        robot = self.robot
        n = max(1,int(round(seconds/.02)))
        h0 = float(robot.pelvis_pose()[0][2])
        q0 = self._hybrid_q.copy()
        wi = robot.names.index('waist_pitch_joint')
        pressure0 = self.config['expert']['carry_normal_force_N']
        diagnostics = []
        for k in range(n):
            self.stage = phase
            u = smooth((k+1)/n)
            pos = p0+u*(p1-p0)
            rot = Rotation.from_rotvec(u*(r1*r0.inv()).as_rotvec())*r0
            box, _ = self._pose(self.config['expert']['box'])
            # Gentle force imbalance centres the carton laterally while both arms retain pressure.
            lateral_error = float((pos-box)@self.left)
            pressure = self.samples[-1]['normal_force_N']
            if self._hybrid_pressure is None:
                self._hybrid_pressure = dict(pressure)
            q = np.asarray(robot.obs['body_q']).copy()
            for name in UPPER_BODY:
                q[robot.names.index(name)] = self._hybrid_q[robot.names.index(name)]
            errors = {}
            for side,sign in [('left',1),('right',-1)]:
                arm = [name for name in robot.names if name.startswith(side+'_') and
                       any(t in name for t in ('shoulder','elbow','wrist'))]
                ix = [robot.names.index(name) for name in arm]
                actual, actual_r = measured_point(self,side,np.zeros(3))
                # Loaded arms can be far from their encoder references. Linearize
                # native contact feedback on the measured geometry, not a virtual
                # pose whose hands can lie deep inside the carton.
                evaluate = np.asarray(robot.obs['body_q']).copy()
                kin.set(robot.obs['floating_base_pose'],dict(zip(robot.names,evaluate)))
                predicted, predicted_r = kin.hand_pose(side)
                predicted_r = Rotation.from_matrix(predicted_r)
                actual_r = Rotation.from_matrix(actual_r)
                offset = actual-predicted
                rotation_offset = actual_r*predicted_r.inv()
                if self._hybrid_bias[side] is None:
                    self._hybrid_bias[side] = offset.copy()
                    self._hybrid_rotbias[side] = rotation_offset
                else:
                    self._hybrid_bias[side] += .05*(offset-self._hybrid_bias[side])
                    delta = rotation_offset*self._hybrid_rotbias[side].inv()
                    self._hybrid_rotbias[side] = Rotation.from_rotvec(.05*delta.as_rotvec())*self._hybrid_rotbias[side]
                self._hybrid_pressure[side] += .25*(pressure[side]-self._hybrid_pressure[side])
                local,local_r = anchors[side]
                desired = pos+rot.apply(local)
                desired_r = rot*local_r
                normal = sign*self.left
                target_pressure = max(0.,pressure0*(0. if withdraw else 1-u if release else 1)
                    -(0. if release or withdraw else sign*50.*lateral_error))
                normal_error = -.00015*(target_pressure-self._hybrid_pressure[side])
                if withdraw:
                    desired += u*self.config['expert']['release_gap_m']*normal
                    normal_error = (1-u)*normal_error+u*.2*float((desired-self._hybrid_bias[side]-predicted)@normal)
                jac = kin.jacobian(side+'_hand_base_link',arm)
                J = np.vstack((self.forward@jac[:3],jac[2],normal@jac[:3],.15*jac[3:]))
                position_error = desired-self._hybrid_bias[side]-predicted
                orientation_error = (self._hybrid_rotbias[side].inv()*desired_r*predicted_r.inv()).as_rotvec()
                error = np.r_[.2*float(self.forward@position_error),.2*position_error[2],normal_error,.03*orientation_error]
                if release or withdraw:
                    # Let the unloaded wrist uncurl; the old grasp orientation
                    # otherwise commanded the front fingers back into the box.
                    J, error = J[:3], error[:3]
                weight = np.array([.1 if 'wrist' in name else 1. for name in arm])
                weighted = J*weight
                step = weight*(weighted.T@np.linalg.solve(weighted@weighted.T+.03**2*np.eye(len(error)),error))
                q[ix] += np.clip(step,-.015,.015)
                limits = np.array([kin.model.joint(name).range for name in arm]).T
                q[ix] = np.clip(q[ix],limits[0],limits[1])
                errors[side] = float(np.linalg.norm(desired-actual))
            q = self._support_palms(q,target_normal_N=0. if release or withdraw else None)
            q[wi] = (1-u)*q0[wi]+u*pitch
            velocity = (q-self._hybrid_q)/.02
            self._hybrid_q = q.copy()
            robot.command(mode=4,height=(1-u)*h0+u*height,upper_body=q,upper_body_velocity=velocity)
            if robot.motion_frame() is not None:
                robot.send_command_now()
            self.control_period(1)
            if k%10 == 0:
                diagnostics.append(dict(t=self.scene.sim_time_s,error_m=errors,
                    pressure_N=dict(self._hybrid_pressure),hand_pressure_N=dict(self.samples[-1]['hand_normal_force_N']),deck_load_N=self._deck_load(),bottom_m=self._box_bottom()))
        self.record.setdefault('placement_tracking',{})[phase] = diagnostics


    def _key(self, phase, centre, z, halfwidth, pelvis, pitch, seconds=2., natural=False):
        e = self.config['expert']
        hands = self._hands(centre, z, halfwidth)
        if phase == 'lift' and hasattr(self, '_grasp_bias'):
            bias = {side:value.copy() for side,value in self._grasp_bias.items()}
            if not e.get('lift_keep_vertical_bias',True):
                for value in bias.values():value[2]=0.
            self.record['lift_grasp_bias_m'] = {side:value.tolist() for side,value in bias.items()}
            hands = {side: (h[0]-bias[side], *h[1:]) for side,h in hands.items()}
        return (seconds, phase, dict(pelvis_z=pelvis, torso_pitch=pitch,
                                    hands=hands, natural=natural,
                                    torso_weight=1. if phase=='lift' else e.get('pickup_torso_weight',1.),
                                    joint_min=e.get('pickup_joint_min',{}),joint_max=e.get('pickup_joint_max',{}),
                                    com_offset_xy=np.zeros(2) if phase=='lift' else
                                        e.get('pickup_com_lateral_m',0.)*self.left[:2]))

    def play_expert(self):
        self.record, self.samples = {'config': self.config}, []
        self._grasp_bias = {side: np.zeros(3) for side in SIDES}
        self._last_reference_q = None
        self._palm_filtered = None
        self._front_palm_patches = {}
        self._forearm_patches = {}
        self._palm_command = {}
        axis = int(self.config['expert'].get('grasp_lateral_axis',0))
        self._box_forward_local = np.cross(-np.eye(3)[axis],[0.,0.,1.])
        from humanoid_newton.expert.hand_frames import hand_geometry,THUMB_OPPOSED_RAD
        self._front_palm_points = {}
        for side in SIDES:
            geometry = hand_geometry(side,THUMB_OPPOSED_RAD)
            centres = [vertices.mean(axis=0) for digit,body,vertices in geometry['geoms']
                       if digit in ('index','middle','ring','pinky')]
            self._front_palm_points[side] = np.mean(centres,axis=0)
        self._monitor = True
        try:
            self._play()
        finally:
            self._monitor = False
            serialized = json.dumps(dict(stage=self.stage,record=self.record,samples=self.samples),indent=1,
                default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x))
            (self.out_dir/'expert_record.json').write_text(serialized)
            # Shared collection reuses the environment log directory for many seeds.
            # Preserve the complete native-rate trace beside each recorded episode.
            payload = json.loads(serialized)
            for callback in tuple(getattr(self,'on_artifact',())):
                callback('expert_record.json',payload)

    def _play(self):
        e = self.config['expert']
        self.stage = 'open_hands'
        hands_open(self)
        box, rot = self._pose(e['box'])
        cart, cartrot = self._pose(e['trolley'])
        self.record['initial_box'] = box.tolist()
        self.record['initial_cart'] = cart.tolist()
        # Approach normal to the configured pair of opposing side faces.
        axis = int(e.get('grasp_lateral_axis',0))
        self.left = -rot.apply(np.eye(3)[axis])
        self.left[2] = 0.; self.left /= np.linalg.norm(self.left)
        self.forward = np.cross(self.left, [0., 0., 1.])
        yaw_deg = math.degrees(math.atan2(self.forward[1], self.forward[0]))
        near = box - .5*e['box_size_m'][1-axis]*self.forward
        self._keep_out = [(f'{side}_knee_link', point, near, self.forward, e['knee_clearance_m'])
                          for side in SIDES for point in ((.064,0,.017),(.059,0,-.093),(.052,0,-.161),(.042,0,-.201))]
        stance_settings = e.get('pickup_stance') or {}
        ready_after_stance = stance_settings.get('enabled',False) and stance_settings.get('prepare_with_arms_down',False)
        if not ready_after_stance:
            self.stage = 'orient_before_walk'
            ready_centre = np.asarray(self.robot.obs['floating_base_pose'][:3])+e.get('ready_forward_m',.12)*self.forward
            ready = self._hands(ready_centre,e.get('ready_height_m',.82),e.get('ready_halfwidth_m',.28))
            self.record['walk_ready'] = move_hands(self,
                {side: (h[0], h[1].as_matrix()) for side,h in ready.items()}, 2.,
                points_h={side: np.zeros(3) for side in SIDES}, settle_s=.5)
        self.stage = 'approach_box'
        self.record['approach'] = walk_to(self, (box-e['stance_back_m']*self.forward)[:2],
                                         yaw_deg, e['speed_mps'], radius_m=.035, yaw_tol_deg=3.,
                                         holding=() if ready_after_stance else SIDES)
        self._prepare_pickup_stance()
        if e.get('stop_after')=='stance':
            self.notices.append('Development stop after empty-hand stance; not a complete trajectory.')
            return
        self.stage = 'open_thumb_opposed'
        self.record['preshape_residual_rad'] = hands_open(self,thumb_opposed=True)
        if ready_after_stance:
            ready_centre = np.asarray(self.robot.obs['floating_base_pose'][:3])+e.get('ready_forward_m',.12)*self.forward
            ready = self._hands(ready_centre,e.get('ready_height_m',.82),e.get('ready_halfwidth_m',.28))
            self._stream([(2.,'orient_before_crouch',dict(pelvis_z=stance_settings['spread_height_m'],
                torso_pitch=0.,torso_weight=e['pickup_torso_weight'],hands=ready,natural=True))])
        box, _ = self._pose(e['box'])
        h, pitch = e['crouch_height_m'], e['crouch_pitch_rad']
        z = box[2]+e['clamp_height_m']
        self._stream([self._key('orient_and_crouch', box, z+e.get('approach_height_m',.08), e['open_halfwidth_m'],
                               h+.06, pitch, 3., True),
                      self._key('approach_open', box, z, e['open_halfwidth_m'], h, pitch, 2.)])
        self._correct(box, z, e['open_halfwidth_m'])
        self.stage = 'stop_before_clamp'
        self.control_period(15)
        self._stream([self._key('clamp', box, z, e['clamp_halfwidth_m'], h, pitch, 2.)])
        self._correct(box, z, e['clamp_halfwidth_m'])
        self.stage = 'close_fingers'
        command = np.asarray(e['hug_hand_command'],float)
        self.robot.set_hands(left=command,right=command)
        self.control_period(round(e['hand_close_s']/.02))
        self.record['finger_close'] = dict(command=command.tolist(),
            measured_rad={side:q.tolist() for side,q in self.robot.hand_q_rad().items()},
            normal_force_N=dict(self.samples[-1]['normal_force_N']),
            front_hand_normal_force_N=dict(self.samples[-1]['front_hand_normal_force_N']),
            object_between_loaded_arms=self._grip_ready())
        if e.get('stop_after') == 'clamp':
            self.notices.append('Development stop after clamp; not a complete trajectory.')
            return
        recent = self.samples[-10:]
        if not all(any(row['contacts'][s] for row in recent) for s in SIDES):
            raise ExpertFailure('No measured bilateral carton contact before lift')
        self._stream([self._key('lift', box, z+e['lift_m'], e['clamp_halfwidth_m'],
                               .78, .05, 4.)])
        lifted, _ = self._pose(e['box'])
        if lifted[2]-box[2] < e['lift_m']*.7:
            raise ExpertFailure(f'Box failed retention lift: {lifted[2]-box[2]:.3f} m')
        self.record['lifted'] = True
        if e.get('stop_after') == 'lift':
            self.notices.append('Development stop after retained lift; not a complete trajectory.')
            return
        self._bring_in_for_carry()
        self.robot.end_motion(upper_body=self.robot.held_command()['upper_body'][0].copy())
        self._begin_carry_force()
        # Let the planner consume its idle reference after streamed motion before
        # requesting gait. Continue native grip feedback throughout the handoff.
        self.stage = 'carry_transition'
        for _ in range(round(e.get('carry_settle_s',0.)/.02)):
            q = self._carry_force(0.)
            self.robot.command(mode=0,upper_body=q,upper_body_velocity=np.zeros_like(q))
            self.robot.send_command_now()
            self.control_period(1)
        self.stage = 'carry'
        # Align with the handle-clear deck target before the loaded box enters the cart.
        carry_target = cart+cartrot.apply([e['carry_lateral_offset_m'],0.,0.])-e['cart_stance_back_m']*self.forward
        self.record['carry_target_xy_m'] = carry_target[:2].tolist()
        self.record['carry'] = walk_to(self,carry_target[:2],yaw_deg,e.get('carry_speed_mps',e['speed_mps']),
            radius_m=.035,yaw_tol_deg=3.,holding=SIDES,arm=self._carry_force,
            face_travel=False,slowdown_per_s=None,final_turn=False,settle_s=.2,
            coast_m=e['carry_coast_m'],timeout_s=e['carry_timeout_s'])
        # walk_to reports a budget notice; its coast prediction is not a task
        # acceptance gate. Placement uses measured feet and must actually bring
        # the still-enclosed carton upright over the entire deck before lowering.
        if e.get('cart_align_feet',False):
            self._align_cart_feet()
        self._hybrid_place(cart,cartrot)
        self.stage = 'stand_clear'
        stand(self, self.config['success']['settle_s'])
        self.record['completed'] = True

    def run_reward(self):
        e = self.config['expert']
        box, r = self._pose(e['box']); cart, cr = self._pose(e['trolley'])
        relative = cr.inv().apply(box-cart)
        tilt = math.degrees(math.acos(np.clip(r.apply([0, 0, 1])[2], -1., 1.)))
        support = self._deck_evidence()
        inside = support['full_footprint_inside']
        supported = support['load_N']>0. and abs(support['bottom_gap_m'])<.015
        knee_contacts = [contact for row in self.samples for contact in row.get('box_robot_contacts',[])
                         if any('knee' in name for name in contact['bodies']) and
                         np.linalg.norm(contact['force_native'][:3]) > 0.]
        grip_entries = _grip_entry_evidence(self.samples,e['lift_min_normal_force_N'])
        after_release = [row for row in self.samples if row['stage'] in ('retreat_clear','stand_clear')]
        residual_contacts = [contact for row in after_release for contact in row.get('box_robot_contacts',[])
                             if np.linalg.norm(contact['force_native'][:3])>0.]
        return self.reward.check([
            self.reward.custom('no_knee_box_collision', not knee_contacts,
                force_contact_samples=len(knee_contacts),
                max_force_N=max((float(np.linalg.norm(c['force_native'][:3])) for c in knee_contacts),default=0.)),
            self.reward.custom('complete_contact_transfer', self.record.get('completed',False) and
                all(row['loaded'] for row in grip_entries.values()),grip_stage_entries=grip_entries),
            self.reward.custom('released_before_retreat',bool(after_release) and not residual_contacts,
                residual_force_contacts=len(residual_contacts)),
            self.reward.custom('box_supported_on_deck', inside and supported and tilt < self.config['success']['max_tilt_deg'],
                               relative=relative.tolist(), tilt_deg=tilt),
            self.reward.props_unmoved([e['trolley']]), self.reward.standing()])

    def get_score(self):
        return 100. if self.run_reward() else (40. if self.record.get('lifted') else 0.)
