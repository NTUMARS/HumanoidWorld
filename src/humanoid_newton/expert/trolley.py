"""Experimental measured-state trolley controller.

Interface: a live TaskEnv with read_contacts, canonical G1/INSPIRE RobotManager
in reference_pd mode, the task-owned frame index/initial pose, registered asset
metadata and a cart-motion measurement callback. Time advances exclusively through
TaskEnv.control_period. This controller never writes object poses or forces.

Single-run motion review is separate from task reward and dataset qualification.
The source-qualified collision model does not qualify the existing cuRobo spheres.
"""
from dataclasses import replace

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY, wrap_angle
from humanoid_newton.env.task_env import ExpertFailure
from .hands import hands_open, OPEN_TOLERANCE_RAD
from .locomotion import walk_to
from .grasp import hand_contacts, opposed
from .hand_frames import OPEN_THUMB_OPPOSED, hand_mesh_hulls
from .reach import measured_joints, BIAS_LIMIT_RAD, CORRECT_GAIN, CORRECT_EVERY
from .trolley_arms import TrolleyArms

APPROACH_STAGES = ('approach_sonic_default','approach_ready')


def group_yaw_inertia(poses, masses, local_com, local_inertia):
    """COM and vertical inertia from native local-COM tensors, without model writes."""
    poses,masses = np.asarray(poses,float),np.asarray(masses,float)
    rotation = Rotation.from_quat(poses[:,3:]).as_matrix()
    centres = poses[:,:3]+np.einsum('nij,nj->ni',rotation,local_com)
    centre = np.average(centres,axis=0,weights=masses)
    world = rotation@np.asarray(local_inertia)@rotation.transpose(0,2,1)
    inertia = np.sum(world[:,2,2]+masses*np.sum((centres[:,:2]-centre[:2])**2,axis=1))
    return centre,float(inertia)


def steering_force_allocation(points, centre, direction, total_force, yaw_torque):
    """Parallel hand forces with the requested net force and COM yaw moment.

    Compensate the mean-force moment as well as the differential moment: the
    handle lies behind the COM, so equal world-forward forces otherwise amplify yaw.
    """
    points = np.asarray(points,float)
    lever = np.cross(points-np.asarray(centre),np.asarray(direction))[:,2]
    matrix = np.vstack([np.ones(len(points)),lever])
    force,_,rank,_ = np.linalg.lstsq(matrix,[total_force,yaw_torque],rcond=None)
    return (np.full(len(points),total_force/len(points)) if rank<2 else force),bool(rank==2)


class TrolleyPushController:
    def __init__(self,env,*,frame_body,initial_pose,asset,measure_cart,goal_distance_m=None):
        self.env,self._frame,self.asset = env,int(frame_body),asset
        self.initial_position = np.array(initial_pose[:3],float)
        self.initial_rotation = Rotation.from_quat(initial_pose[3:]).as_matrix()
        self._forward = Rotation.from_quat(initial_pose[3:]).apply([1.,0.,0.])
        self.measure_cart = measure_cart
        self.goal_distance_m = goal_distance_m
        self.steering = self.steering_evidence = None
        self.stop_guidance_start = self.stop_guidance_forward = None
        self.pose_guidance_evidence = None
        self.docking_evidence = None
        self.release_evidence = None

    @property
    def robot(self):
        return self.env.robot

    @property
    def scene(self):
        return self.env.scene

    @property
    def config(self):
        return self.env.config

    @property
    def contacts(self):
        return self.env.contacts

    @property
    def stage(self):
        return self.env.stage

    @stage.setter
    def stage(self,value):
        self.env.stage = value

    @property
    def _forward_speed(self):
        return self.measure_cart()['trolley_forward_speed_mps']

    @property
    def push_distance_m(self):
        """Measured scene destination; legacy controller callers retain their configured goal."""
        if self.goal_distance_m is not None:
            return float(self.goal_distance_m)
        return float(self.config['expert']['push_distance_m'])

    def quality_summary(self):
        return self.measure_cart()

    def control_period(self,n=1):
        self.env.control_period(n)

    def _relax_free_arm(self,row):
        for side in ('left','right'):
            if side in self.sides:continue
            for suffix,value in self.config['expert']['free_arm_posture'].items():
                row[self.robot.names.index(f'{side}_{suffix}_joint')] = (
                    -value if side=='right' and suffix in ('shoulder_roll',) else value)
        return row


    def _targets(self, retreat=0., *, actual=False):
        pose = np.array(self.scene.body_q()[self._frame])
        rotation = Rotation.from_quat(pose[3:]).as_matrix()
        center = np.array(self.geometry['handle_center_m'])
        axis = rotation[:, 1]
        points = {self.sides[0]:pose[:3]+rotation@(center+[-retreat,0.,0.])} if len(self.sides)==1 else {
            side:pose[:3]+rotation@(center+[-retreat,y,0.]) for side,y in
            zip(('left','right'),reversed(self.geometry['handle_grasp_y_m']))}
        if not actual and self.stage == 'close_hands' and self.close_reference is not None:
            return {s:p.copy() for s,p in self.close_reference[0].items()},self.close_reference[1].copy()
        if (not actual and getattr(self,'velocity_push_active',False)
                and self.config['expert'].get('grasp_pose_guidance',False)):
            handle = pose[:3]+rotation@center
            heading = self.steering['desired'] if self.steering is not None else 0.
            guide = Rotation.from_rotvec([0.,0.,heading]).as_matrix()@self.initial_rotation
            axis = guide[:,1]
            progress = None
            if self.stage in ('stop','release_unload'):
                if self.stop_guidance_start is None:
                    self.stop_guidance_start = self.scene.sim_time_s
                    self.stop_guidance_forward = float(handle@self._forward)
                u = np.clip((self.scene.sim_time_s-self.stop_guidance_start)/
                            self.config['expert']['stop_target_blend_s'],0.,1.)
                progress = float(u**3*(10.-15.*u+6.*u*u))
                goal = (self.initial_position+self.push_distance_m*self._forward
                        +self.initial_rotation@center)
                along = ((1.-progress)*self.stop_guidance_forward+progress*float(goal@self._forward))
                # Motor targets hold the longitudinal stopping point. Lateral
                # and vertical centre coordinates keep following the real bar.
                handle = handle+self._forward*(along-float(handle@self._forward))
            points = ({self.sides[0]:handle} if len(self.sides)==1 else {
                s:handle+guide@np.array([0.,y,0.]) for s,y in
                zip(('left','right'),reversed(self.geometry['handle_grasp_y_m']))})
            self.pose_guidance_evidence = dict(hand_targets_world_m={s:p.tolist() for s,p in points.items()},
                axis_world=axis.tolist(),heading_rad=float(heading),stop_blend=progress)
        return points,axis


    def _push_effort(self, targets):
        """Drive arm motors from measured cart velocity; never force the object.

        Position references follow the actual handle. A small velocity error
        requests motor J^T F effort, including the source wheel roll torque.
        Body sway therefore does not prescribe a rigid forward hand distance.
        """
        cfg = self.config['expert']
        dt = CONTROL_STEPS*self.scene.dt_s
        blend = -np.expm1(-dt/cfg['push_speed_filter_s'])
        self.filtered_cart_speed += blend*(self._forward_speed-self.filtered_cart_speed)
        push_speed = cfg.get('push_speed_mps',cfg['speed_mps'])
        if self.stage == 'push':
            desired = push_speed
        else:
            position = np.asarray(self.scene.body_q()[self._frame,:3])
            travelled = float((position-self.initial_position)@self._forward)
            desired = float(np.clip((self.push_distance_m-travelled)/cfg['stop_position_time_constant_s'],
                                    -push_speed,push_speed))
        physics = self.asset_physics
        rolling = 4.*physics['wheel_roll_friction_nm']/self.geometry['wheel_radius_m']
        tau = cfg['push_velocity_time_constant_s'] if self.stage == 'push' else cfg['stop_velocity_time_constant_s']
        gap = float((np.mean(list(targets.values()),axis=0)-self.robot.pelvis_pose()[0])@self._forward)
        self.push_force_reference = (physics['mass_kg']*(desired-self.filtered_cart_speed)/tau
                                     + np.sign(desired)*rolling
                                     + (cfg['push_gap_gain_n_per_m']*(cfg['push_gap_m']-gap)
                                        if self.stage == 'push' else 0.))
        forces = np.full(len(targets),self.push_force_reference/len(targets))
        if self.steering is not None:
            poses = np.asarray(self.scene.body_q())[self.steering['bodies']]
            centre,inertia = group_yaw_inertia(poses,self.steering['mass'],
                self.steering['com'],self.steering['inertia'])
            pose = np.asarray(self.scene.body_q()[self._frame])
            forward = Rotation.from_quat(pose[3:]).apply([1.,0.,0.])
            heading = np.arctan2(np.cross(self._forward,forward)[2],self._forward[:2]@forward[:2])
            lateral = float((pose[:3]-self.initial_position)@np.r_[-self._forward[1],self._forward[0],0.])
            alpha = -np.expm1(-dt/cfg['steering_filter_s'])
            rate = (0. if self.steering['heading'] is None else
                    wrap_angle(heading-self.steering['heading'])/dt)
            self.steering['rate'] += alpha*(rate-self.steering['rate'])
            desired = -np.arctan2(lateral,cfg['steering_lookahead_m']) if self.stage=='push' else 0.
            self.steering['desired'] += alpha*wrap_angle(desired-self.steering['desired'])
            self.steering['heading'] = heading
            tau = cfg['steering_heading_time_constant_s']
            torque = -inertia*(wrap_angle(heading-self.steering['desired'])/tau**2+2*self.steering['rate']/tau)
            forces,available = steering_force_allocation(list(targets.values()),centre,self._forward,
                                                        self.push_force_reference,torque)
            if not available:
                notice = 'Hand geometry cannot allocate steering moment; keeping translational motor force'
                if notice not in self.env.notices:self.env.notices.append(notice)
            self.steering_evidence = dict(heading_rad=float(heading),lateral_m=lateral,
                desired_heading_rad=float(self.steering['desired']),yaw_rate_rad_s=float(self.steering['rate']),
                yaw_inertia_kg_m2=inertia,requested_yaw_torque_nm=float(torque),available=available,
                hand_force_n=dict(zip(targets,map(float,forces))))
        scale = getattr(self,'arm_force_scale',1.)
        for (side,target),force in zip(targets.items(),forces):
            self.robot.set_arm_contact_force(side,self._forward*force*scale,target,
                body=f"{side}_{cfg.get('push_force_link','hand_base_link')}")


    def _ik(self,root,joints,targets,axis,restart=False):
        if len(self.sides)==1:
            side = self.sides[0]
            sol,evidence = self.arms.solve_one(root,joints,side,targets[side],axis,restarts=restart)
            return sol,{side:evidence}
        return self.arms.solve_pair(root,joints,targets,axis,restarts=restart,
                                   fixed_pitch=joints['waist_pitch_joint'],
                                   axis_weight=self.config['expert'].get('grip_axis_weight',3.))


    def _freeze_contact_bias(self):
        """Freeze each contacting arm without stopping its unloaded partner."""
        for pair in self.contacts.pairs:
            labels = [self.scene.labels[b] for b in (pair.body_a,pair.body_b) if b>=0]
            if not any('/objects/trolley/' in label for label in labels):
                continue
            robot_labels = [label for label in labels if '/g1/' in label]
            for label in robot_labels:
                side = next((s for s in self.sides if f'/g1/{s}_hand_' in label),None)
                self.bias_frozen_sides.update(self.sides if side is None else (side,))
        self.bias_frozen = bool(self.bias_frozen_sides)


    def _solve(self, retreat=0., restart=False):
        joints = measured_joints(self)
        root = self.robot.obs['floating_base_pose']
        if self.velocity_push_active:
            self._push_effort(self._targets(actual=True)[0])
        targets, axis = self._targets()
        if len(self.bias_frozen_sides) < len(self.sides):
            # Stop calibration before contact can carry load. Proximity rows
            # never establish grasp success; closure still verifies applied load.
            self._freeze_contact_bias()
        row = np.array(self.robot.obs['body_q'], float)
        for name,value in self.waist_reference.items():
            row[self.robot.names.index(name)] = value
        seed = {**joints,**(self.grip_seed or {})}
        sol, evidence = self._ik(root,seed,targets,axis,restart)
        # Warm-start only the arms. Reusing a previous waist pitch would solve
        # against an old torso while the delivered waist follows its reference.
        self.grip_seed = {n:v for n,v in sol.items() if any(k in n for k in ('_shoulder_','_elbow_','_wrist_'))}
        # Keep a settled, comfortable lean instead of changing it while the
        # hands descend. Solve arms against the actual measured torso.
        if retreat:
            self.arms.kin.set(root,sol)
            pretargets = {}
            for side, target in targets.items():
                _, rotation = self.arms.kin.hand_pose(side)
                # The geometry screen certifies sliding along this web-opening
                # direction, which is forward AND down for an overhand grip.
                direction = rotation@self.arms.frames[side].approach_h
                pretargets[side] = target-retreat*direction
            sol,evidence = self._ik(root,{**joints,**sol},pretargets,axis)
        self.ik_evidence = evidence
        for name, value in sol.items():
            if any(k in name for k in ('_shoulder_','_elbow_','_wrist_')) or name == 'waist_pitch_joint':
                row[self.robot.names.index(name)] = value
        for name,value in self.waist_reference.items():
            row[self.robot.names.index(name)] = value
        for side in self.sides:
            for suffix in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow'):
                name = f'{side}_{suffix}_joint'
                index = self.robot.names.index(name)
                if self.correcting and side not in self.bias_frozen_sides:
                    self.joint_bias[index] = np.clip(self.joint_bias[index]+
                        CORRECT_GAIN/CORRECT_EVERY*(row[index]-joints[name]),-BIAS_LIMIT_RAD,BIAS_LIMIT_RAD)
                row[index] = np.clip(row[index]+self.joint_bias[index]*getattr(self,'contact_bias_scale',1.),
                                     *self.arms.kin.model.joint(name).range)
        return self._relax_free_arm(row)


    def _walk_push(self):
        cfg = self.config['expert']
        self.robot.command(mode=cfg.get('push_locomotion_mode', 1),movement=self._forward,facing=self._forward,
            speed=cfg['push_speed_mps'],upper_body=self._solve())

    def _ready_path_visible(self,start,goal):
        """Check the complete hand meshes during the short ready-arm transition."""
        from humanoid_newton.rendering.robot_cameras import points_in_image
        kin = self.arms.kin
        joints = measured_joints(self)
        for u in np.linspace(0.,1.,9):
            row = start+u*(goal-start)
            kin.set(self.robot.obs['floating_base_pose'],{**joints,**dict(zip(self.robot.names,row))})
            torso,rotation = kin.body_pose('torso_link')
            for parts in self.ready_hand_hulls.values():
                world = np.vstack([vertices@kin.body_pose(body)[1].T+kin.body_pose(body)[0]
                                   for body,vertices in parts])
                if not any(points_in_image(world,torso,rotation,view)[1].all()
                           for view in ('ego_view','chest')):
                    return False
        return True

    def _ready_arms(self,distance):
        """Keep the configured walking arms, then prepare smoothly near the cart."""
        cfg = self.config['expert']
        native_walk = cfg.get('native_empty_hand_walk',False)
        if self.ready_start_time is None:
            if distance>cfg['arm_ready_distance_m']:
                return None if native_walk else self.env.start_upper_body()
            start = np.asarray(self.robot.obs['body_q'],float).copy()
            goal = start.copy()
            for name,value in zip(UPPER_BODY,self.env.start_upper_body()):
                if not name.startswith('waist_'):
                    goal[self.robot.names.index(name)] = value
            # Prepare the existing interaction lean with the arms. Holding the
            # captured walking lean through deceleration can drive open thumbs
            # into the handle before the object-relative reach starts.
            for axis in ('pitch','roll'):
                name = f'waist_{axis}_joint'
                goal[self.robot.names.index(name)] = cfg.get(
                    f'interaction_waist_{axis}_rad',start[self.robot.names.index(name)])
            for side,sign in (('left',1.),('right',-1.)):
                for joint,value in cfg.get('arm_ready_posture',{}).items():
                    mirrored = joint in ('shoulder_roll','shoulder_yaw','wrist_roll','wrist_yaw')
                    goal[self.robot.names.index(f'{side}_{joint}_joint')] = value*(sign if mirrored else 1.)
            # This is a generic empty-walk posture, not an object-relative
            # reach. Record framing as a preference without blocking motion.
            self.ready_path_framed = self._ready_path_visible(start,goal)
            self.ready_start_time = self.scene.sim_time_s
            self.ready_start,self.ready_goal = start,goal
        self.stage = 'approach_ready'
        u = float(np.clip((self.scene.sim_time_s-self.ready_start_time)/cfg['arm_ready_s'],0.,1.))
        # Roundoff near u=1 can exceed one by an ulp; the motor blend requires
        # the mathematically bounded smoothstep, including at that endpoint.
        a = float(np.clip(u**3*(10.-15.*u+6.*u*u),0.,1.))
        # Preserve the native swing torque at capture and fade into the ready
        # reference, instead of abruptly braking a moving empty arm.
        self.robot.set_arm_policy_blend(1.-a if native_walk else 0.,wrist_fraction=0.)
        return self.ready_start+a*(self.ready_goal-self.ready_start)

    def _approach(self, duration):
        n = max(1, round(duration/(CONTROL_STEPS*self.scene.dt_s)))
        for i in range(1, n+1):
            u = i/n
            a = u**3*(10.-15.*u+6.*u*u)
            retreat = (1.-a)*self.config['expert']['pregrasp_retreat_m']
            self.robot.command(mode=0, upper_body=self._solve(retreat))
            self.control_period(1)


    def _blend(self, goal, duration):
        start = np.array(self.robot.obs['body_q'], float)
        n = max(1, round(duration/(CONTROL_STEPS*self.scene.dt_s)))
        for i in range(1, n+1):
            u = i/n
            a = u**3*(10.-15.*u+6.*u*u)
            self.robot.command(mode=0, upper_body=start+a*(goal-start))
            self.control_period(1)


    def _hold(self, duration, retreat=0.):
        self.correcting = True
        try:
            for _ in range(max(1, round(duration/(CONTROL_STEPS*self.scene.dt_s)))):
                self.robot.command(mode=0, upper_body=self._solve(retreat))
                self.control_period(1)
        finally:
            self.correcting = False


    def _enclosure(self):
        kin = self.arms.kin
        kin.set(self.robot.obs['floating_base_pose'], measured_joints(self))
        targets, _ = self._targets(actual=True)
        results = {}
        for side, center in targets.items():
            p, r = kin.hand_pose(side)
            web = self.arms.webs[side]
            results[side] = bool(web.window_contains(self.geometry['handle_radius_m'], (center-p)@r)[0])
        return results

    def _loaded_contacts(self, side, trolley_bodies):
        measurement = getattr(self.env,'contact_impulses',None)
        if measurement is None:
            return hand_contacts(self.env,side,trolley_bodies,require_force=True)
        forces = measurement['mean_force_n']
        return dict(thumb=forces[side+'_thumb']>0.,
            fingers=[digit for digit in ('index','middle','ring','pinky') if forces[side+'_'+digit]>0.],
            palm=forces[side+'_palm']>0.,source='current_control_period_contact_impulses',
            duration_s=measurement['duration_s'],solver_samples=measurement['solver_samples'],
            mean_force_n={digit:forces[side+'_'+digit] for digit in ('thumb','index','middle','ring','pinky','palm')})


    def _capture_grasp(self, targets):
        """Retain the measured grasp without jumping the delivered arm reference."""
        joints = measured_joints(self)
        self.arms.kin.set(self.robot.obs['floating_base_pose'],joints)
        delivered = dict(zip(UPPER_BODY,self.robot.held_command()['upper_body'][0]))
        for side in self.sides:
            p,r = self.arms.kin.hand_pose(side)
            frame = self.arms.frames[side]
            hand_from_web = frame.hand_from_web.copy()
            hand_from_web[:3,3] = r.T@(targets[side]-p)
            self.arms.frames[side] = replace(frame,hand_from_web=hand_from_web)
            for suffix in ('shoulder_pitch','shoulder_roll','shoulder_yaw','elbow'):
                name = f'{side}_{suffix}_joint'
                index = self.robot.names.index(name)
                self.joint_bias[index] = delivered[name]-joints[name]
        self.grip_seed = None

    def _release_solve(self, retreat_m):
        """Track measured world hand poses, independent of the loaded bar grip."""
        joints = measured_joints(self)
        root = self.robot.obs['floating_base_pose']
        row = np.array(self.robot.obs['body_q'],float)
        for side,(position,rotation) in self.release_hand_poses.items():
            solution,evidence = self.arms.solve_release(root,{**joints,**self.release_seed},side,
                position-retreat_m*self.release_directions[side],rotation,self.release_wrist_reference)
            self.release_seed.update(solution)
            for name,value in solution.items():
                row[self.robot.names.index(name)] = value
            self.release_evidence.setdefault('ik',{})[side] = evidence
        for name,value in self.waist_reference.items():
            row[self.robot.names.index(name)] = value
        return row

    def _release_hold(self, duration, retreat_m=0.):
        for _ in range(max(1,round(duration/(CONTROL_STEPS*self.scene.dt_s)))):
            self.robot.command(mode=0,upper_body=self._release_solve(retreat_m))
            self.control_period(1)

    def _release(self):
        """Unload, open, then withdraw the measured hands through their web opening."""
        cfg = self.config['expert']
        dt = CONTROL_STEPS*self.scene.dt_s
        self.release_evidence = dict(start_time_s=self.scene.sim_time_s,
            start_quality=self.quality_summary(), events=[])
        self.stage = 'release_unload'
        n = max(1,round(cfg['release_unload_s']/dt))
        for i in range(1,n+1):
            u = i/n
            self.arm_force_scale = 1.-u**3*(10.-15.*u+6.*u*u)
            self.contact_bias_scale = self.arm_force_scale
            self.robot.command(mode=0,upper_body=self._solve())
            self.control_period(1)
        self.velocity_push_active = False
        self.push_force_reference = 0.
        for side,target in self._targets(actual=True)[0].items():
            self.robot.set_arm_contact_force(side,np.zeros(3),target,
                body=f"{side}_{cfg.get('push_force_link','hand_base_link')}")
        measured_j = measured_joints(self)
        self.arms.kin.set(self.robot.obs['floating_base_pose'],measured_j)
        self.release_hand_poses = {s:self.arms.kin.hand_pose(s) for s in self.sides}
        self.release_directions = {s:r@self.arms.frames[s].approach_h
                                   for s,(_,r) in self.release_hand_poses.items()}
        self.release_wrist_reference = {f'{s}_wrist_{axis}_joint':measured_j[f'{s}_wrist_{axis}_joint']
                                        for s in self.sides for axis in ('pitch','yaw')}
        self.release_seed = {}
        self.release_evidence['measured_hand_reference'] = {
            s:dict(position_world_m=p.tolist(),rotation_world=r.tolist(),
                   opening_direction_world=self.release_directions[s].tolist())
            for s,(p,r) in self.release_hand_poses.items()}
        start_reference = np.array(self.robot.obs['body_q'],float)
        for name,value in zip(UPPER_BODY,self.robot.held_command()['upper_body'][0]):
            start_reference[self.robot.names.index(name)] = value
        self.stage = 'release_open'
        self.release_evidence['events'].append(dict(event='first_open_command',
            time_s=self.scene.sim_time_s,quality=self.quality_summary()))
        starts = self.robot.hand_cmd()
        n = max(1,round(cfg['release_open_s']/dt))
        for i in range(1,n+1):
            u = i/n
            a = u**3*(10.-15.*u+6.*u*u)
            self.robot.set_hands(**{s:starts[s]+a*(OPEN_THUMB_OPPOSED-starts[s]) for s in self.sides})
            goal = self._release_solve(0.)
            self.robot.command(mode=0,upper_body=start_reference+a*(goal-start_reference))
            self.control_period(1)
        for _ in range(max(1,round(cfg['release_open_timeout_s']/dt))):
            measured = self.robot.hand_q_rad()
            if all(np.max(np.abs(measured[s][1:]))<=OPEN_TOLERANCE_RAD for s in self.sides):
                break
            self._release_hold(dt)
        else:
            raise ExpertFailure('Handle release: fingers did not physically open')
        self.release_evidence['events'].append(dict(event='measured_fingers_open',
            time_s=self.scene.sim_time_s,quality=self.quality_summary(),
            hand_q_rad={s:q.tolist() for s,q in measured.items()}))
        # Withdraw the open palms from their measured pose. Keeping the old loaded
        # grasp bias/soft bar-axis objective left a 5.2 N palm load even
        # with all fingers open. Thumb opposition stays fixed beside the bar.
        self.stage = 'release_withdraw'
        n = max(1,round(cfg['release_withdraw_s']/dt))
        for i in range(1,n+1):
            u = i/n
            retreat = u**3*(10.-15.*u+6.*u*u)*self.geometry['handle_radius_m']
            self.robot.command(mode=0,upper_body=self._release_solve(retreat))
            self.control_period(1)
        self.stage = 'released'
        self._release_hold(cfg['release_final_stand_s'],retreat_m=self.geometry['handle_radius_m'])
        self.object_hand_interaction_active = False
        self.release_evidence['events'].append(dict(event='open_withdrawn_hands',
            time_s=self.scene.sim_time_s,quality=self.quality_summary()))


    def play_expert(self):
        cfg = self.config['expert']
        asset = self.asset
        self.geometry = asset['geometry']
        self.asset_physics = asset['physics']
        self.sides = tuple(cfg.get('hands',('left','right')))
        self.velocity_push_active = False
        self.arm_force_scale = 1.
        self.contact_bias_scale = 1.
        self.filtered_cart_speed = 0.
        self.steering = None
        self.steering_evidence = None
        self.stop_guidance_start = self.stop_guidance_forward = None
        self.pose_guidance_evidence = None
        self.docking_evidence = None
        if cfg.get('steering_heading_time_constant_s'):
            model = self.scene.model
            bodies = [i for i,label in enumerate(self.scene.labels) if '/objects/trolley/' in label]
            self.steering = dict(bodies=bodies,mass=model.body_mass.numpy()[bodies],
                com=model.body_com.numpy()[bodies],inertia=model.body_inertia.numpy()[bodies],
                heading=None,rate=0.,desired=0.)
        self.bias_frozen = False
        self.bias_frozen_sides = set()
        self.close_reference = None
        self.arms = TrolleyArms(self.geometry['handle_radius_m'], cfg['closure_command'])
        self.ready_start_time = None
        self.object_hand_interaction_active = False
        self.ready_hand_hulls = hand_mesh_hulls(self.arms.kin.model)
        self.ik_evidence = {}
        self.grip_seed = None
        self.correcting = False
        self.joint_bias = np.zeros(len(self.robot.names))
        self.stage = 'open_hands'
        hands_open(self.env)
        self.stage = 'approach_sonic_default'
        targets, axis = self._targets()
        handle = np.mean(list(targets.values()), axis=0)
        dock = handle[:2]-cfg['dock_behind_handle_m']*self._forward[:2]
        dock += cfg.get('stance_lateral_offset_m',0.)*axis[:2]
        native_walk = cfg.get('native_empty_hand_walk',False)
        if native_walk:
            self.robot.set_empty_wrist_reference([0.,0.],transition_s=cfg['empty_arm_transition_s'])
        docking = walk_to(self.env, dock, np.degrees(np.arctan2(self._forward[1], self._forward[0])),
                cfg['speed_mps'], radius_m=cfg['approach_radius_m'], yaw_tol_deg=5.,
                max_walks=cfg.get('approach_max_walks',3),
                slowdown_per_s=None, final_turn=False,settle_s=cfg['approach_settle_s'],
                coast_m=cfg.get('approach_coast_m'),
                straight_segment=cfg.get('approach_straight_segment',False),
                face_travel=cfg.get('approach_face_travel',True),
                arm=self._ready_arms,
                arm_during_settle=True,
                mode=cfg.get('approach_locomotion_mode', 1),
                speed_floor_from_facing=cfg.get('approach_speed_floor_from_facing', False),
                refresh_held_upper=cfg.get('approach_refresh_held_upper', False),
                face_goal_within_m=cfg['approach_face_goal_within_m'])
        self.docking_evidence = docking
        if docking['distance_m']>cfg['approach_radius_m']:
            self.env.notices.append(
                f"Using measured stopped stance for grasp ({docking['distance_m']:.3f} m from nominal dock)")
        if self.ready_start_time is None:
            self.env.notices.append('Walking ready-arm handoff was unavailable; preparing at the stopped stance')
            self._ready_arms(0.)
        while self.scene.sim_time_s-self.ready_start_time<cfg['arm_ready_s']:
            self.robot.command(mode=0,upper_body=self._ready_arms(0.))
            self.control_period(1)
        self.robot.set_arm_policy_blend(0.,wrist_fraction=0.)
        joints = measured_joints(self)
        self.waist_reference = {name:joints[name] for name in
                               ('waist_yaw_joint','waist_roll_joint','waist_pitch_joint')}
        self.waist_reference['waist_pitch_joint'] = cfg.get(
            'interaction_waist_pitch_rad',self.waist_reference['waist_pitch_joint'])
        self.waist_reference['waist_roll_joint'] = cfg.get(
            'interaction_waist_roll_rad',self.waist_reference['waist_roll_joint'])
        if cfg.get('align_waist_to_trolley',False):
            torso = np.asarray(self.scene.body_q()[self.scene.body_index('g1/torso_link')])
            torso_forward = Rotation.from_quat(torso[3:]).apply([1.,0.,0.])
            self.waist_reference['waist_yaw_joint'] += wrap_angle(
                np.arctan2(self._forward[1],self._forward[0])
                - np.arctan2(torso_forward[1],torso_forward[0]))
        self.stage = 'prepare_stance'
        row = np.array(self.robot.obs['body_q'], float)
        for name,value in self.waist_reference.items():
            row[self.robot.names.index(name)] = value
        self._relax_free_arm(row)
        self._blend(row, cfg['stance_settle_s'])
        self.stage = 'orient_open_hands'
        self.object_hand_interaction_active = True
        self.robot.set_hands(**{s:OPEN_THUMB_OPPOSED for s in self.sides})
        # Move directly from the carried pose to the clear, oriented pregrasp.
        # Do not fold the elbows down and raise the hands again on the way.
        # The final measured web-opening slide still starts after orientation.
        self._blend(self._solve(cfg['pregrasp_retreat_m'],restart=True),cfg['pregrasp_s'])
        self.stage = 'open_pregrasp'
        self._hold(cfg['pregrasp_settle_s'],retreat=cfg['pregrasp_retreat_m'])
        self.stage = 'reach_handle'
        self._approach(cfg['reach_s'])
        self.stage = 'verify_open_enclosure'
        self._hold(cfg['enclosure_settle_s'])
        enclosed = self._enclosure()
        print('enclosure', enclosed, 'ik', self.ik_evidence, flush=True)
        if not all(enclosed.values()):
            raise ExpertFailure(f'Open measured handle enclosure missing: {enclosed}')
        self.close_reference = self._targets(actual=True)
        self.stage = 'close_hands'
        self.arms.kin.set(self.robot.obs['floating_base_pose'],measured_joints(self))
        pose = np.array(self.scene.body_q()[self._frame])
        rotation = Rotation.from_quat(pose[3:]).as_matrix()
        center = pose[:3]+rotation@np.asarray(self.geometry['handle_center_m'])
        commands = {}
        self.closure_evidence = {}
        for side in self.sides:
            p,r = self.arms.kin.hand_pose(side)
            commands[side],self.closure_evidence[side] = self.arms.tangent_closure(
                side,p,r,center,rotation,preload=cfg['closure_preload_fraction'])
        n = max(1,round(cfg['closure_s']/(CONTROL_STEPS*self.scene.dt_s)))
        for i in range(1,n+1):
            u = i/n
            a = u**3*(10.-15.*u+6.*u*u)
            self.robot.set_hands(**{s:OPEN_THUMB_OPPOSED+a*(c-OPEN_THUMB_OPPOSED) for s,c in commands.items()})
            self.robot.command(mode=0,upper_body=self._solve())
            self.control_period(1)
        if cfg.get('complete_power_grasp',False):
            starts = self.robot.hand_cmd()
            power = np.asarray(cfg['closure_command'],float)
            n = max(1,round(cfg['grip_finish_s']/(CONTROL_STEPS*self.scene.dt_s)))
            for i in range(1,n+1):
                u = i/n
                a = u**3*(10.-15.*u+6.*u*u)
                commands = {s:starts[s]+a*(power-starts[s]) for s in self.sides}
                self.robot.set_hands(**commands)
                self.robot.command(mode=0,upper_body=self._solve())
                self.control_period(1)
            self.closure_evidence['power_grasp_command'] = power.tolist()
        self._hold(cfg['closure_settle_s'])
        trolley_bodies = [i for i, label in enumerate(self.scene.labels) if '/objects/trolley/' in label]
        contacts = {s:self._loaded_contacts(s,trolley_bodies) for s in self.sides}
        channels = {'pinky':0,'ring':1,'middle':2,'index':3,'thumb':4}
        # Advance through the driver's measured residual gently, respecting its
        # 130 ms delay. Stop each digit on actual load; confirm opposed wrap
        # separately before locomotion, never on the first contact alone.
        while not all(opposed(c) for c in contacts.values()):
            changed = False
            for side in self.sides:
                loaded = set(contacts[side]['fingers'])|({'thumb'} if contacts[side]['thumb'] else set())
                for digit,channel in channels.items():
                    # A past touch can unload when another digit seats the bar.
                    # Only current measured load stops this digit's advance.
                    if digit not in loaded:
                        value = max(float(cfg['closure_command'][channel]),
                                    commands[side][channel]-cfg['contact_closure_step'])
                        changed |= value != commands[side][channel]
                        commands[side][channel] = value
            self.robot.set_hands(**commands)
            self._hold(cfg['contact_closure_step_s'])
            contacts = {s:self._loaded_contacts(s,trolley_bodies) for s in self.sides}
            if not changed:
                break
        self.closure_evidence['physical_contact_commands'] = {s:c.tolist() for s,c in commands.items()}
        self.closure_evidence['confirmed_contacts'] = contacts
        if not all(opposed(c) for c in contacts.values()):
            raise ExpertFailure(f'Handle wrap lacks opposed loaded contacts: {contacts}')
        retained = self._enclosure()
        if not all(retained.values()):
            raise ExpertFailure(f'Measured handle enclosure lost during stopped closure: {retained}')
        self.close_reference = None
        actual_targets,_ = self._targets()
        # Retain the measured grasp transform. The nominal open-web frame is
        # only an approach affordance; it is not a measured loaded grasp.
        self._capture_grasp(actual_targets)
        self.stage = 'push'
        self.velocity_push_active = True
        while True:
            quality = self.quality_summary()
            if quality['forward_displacement_m'] >= self.push_distance_m:
                break
            # Recompute from the actual cart and robot poses, keeping neutral wrists.
            self._walk_push()
            self.control_period(1)
        self.stage = 'stop'
        self._hold(cfg['final_stand_s'])
        self._release()


