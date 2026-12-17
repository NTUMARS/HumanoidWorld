"""Independent right-hand basket transfer with inspectable live stage checkpoints."""
import json
import hashlib
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.collect.recorder import write_json
from humanoid_newton.env.robot import CONTROL_STEPS, HAND_OPEN, INSPIRE_SIM_JOINTS, UPPER_BODY
from humanoid_newton.env.task_env import TaskEnv, ExpertFailure
from humanoid_newton.expert.box_pick import (_measured_hand, _reach, _self_clearance,
                                            horizontal_bar_wrap, retained_horizontal_wrap, measured_box)
from humanoid_newton.expert.arm_posture import (BodyRelativeArmPath, bar_axis_plan,
                                              execute_bar_axis_reach, joint_withdraw_plan)
from humanoid_newton.expert.checkpoints import StageCheckpoints
from humanoid_newton.expert.grasp import _hand_open_check, _periods, hand_contacts, object_bodies, opposed
from humanoid_newton.expert.hand_frames import hand_geometry, inspire_web, THUMB_OPPOSED_RAD
from humanoid_newton.expert.hand_hold import HandPoseHold
from humanoid_newton.expert.release_clearance import measured_exit_clearance
from humanoid_newton.expert.locomotion import CALM_S, STILL_SPEED_MPS, quadratic_walk_path, walk_curve, walk_to
from humanoid_newton.expert.manipulation_object import RigidShapeObject
from humanoid_newton.expert.reach import (ArmKinematics, execute_reach, measured_joints,
                                        plan_metrics, planning_boxes, pose7, pose_error)
from humanoid_newton.runtime.project_catalog import REPO_ROOT


def _web_axis_from_measurement(thumb_yaw):
    # Constraint compliance can put measured q just past a nominal stop. Clamp
    # the geometry lookup only; measured state and physical commands stay intact.
    return inspire_web('right', float(np.clip(thumb_yaw, 0., THUMB_OPPOSED_RAD))).approach_h


class example_transfer_basket(TaskEnv):  # noqa: N801
    read_contacts = True

    def reset(self, seed, levels=()):
        """Optional explicit checkpoint branch, with a disclosed cold controller restart."""
        result = super().reset(seed, levels)
        joints = measured_joints(self)
        self.idle_upper = np.asarray([joints[name] for name in UPPER_BODY])
        source = self.config['expert'].get('resume_checkpoint')
        if source is None:
            return result
        path = REPO_ROOT/source
        checkpoint = json.loads(path.read_text())
        metadata = json.loads((path.parents[2]/'episode/metadata.json').read_text())
        current = self.scene.metadata()
        if metadata['scene'] != current['scene'] or metadata['body_labels'] != current['body_labels']:
            raise ValueError('Checkpoint must belong to the exact same independently composed scene/body order')
        self._recording = False
        command = checkpoint['hand_command']
        self.robot.set_hands(**command)
        for side in ('left','right'):
            _hand_open_check(self, side, command[side], 2.)
        state_path = path.parent/checkpoint['state_file']
        with np.load(state_path) as state:
            self.scene.write_joint_state(state['joint_q'], state['joint_qd'])
        self.robot.reseed(preserve_hands=True)
        held = checkpoint['held_command']
        q, dq = held['upper_body']
        self.robot.command(mode=0, upper_body=q, upper_body_velocity=dq)
        self.scene.reset_clock()
        self.reward.reset()
        self._frame_index, self._next_frame_step = -1, 0
        self._recording = True
        self.resume_record = dict(checkpoint=source, source_time_s=checkpoint['sim_time_s'],
            state_sha256=hashlib.sha256(state_path.read_bytes()).hexdigest(),
            cold_controller_restart=True, solver_history_restored=False,
            hand_response='Primed to saved command before restoring physical q/qd; not an exact actuator-history restore.')
        return dict(self.get_obs(), randomization=result['randomization'])

    def grasp_goal(self):
        center, rotation, _ = self.target.frame()
        transform = np.asarray(self.reference['handle_from_hand'])
        if 'grasp_center_in_hand_m' in self.parameters:
            hand_rotation = rotation@transform[:3, :3]
            return center-hand_rotation@np.asarray(self.parameters['grasp_center_in_hand_m']), hand_rotation
        return (center+rotation@transform[:3, 3]
                +np.asarray(self.parameters.get('grasp_offset_world_m', [0.,0.,0.]))), rotation@transform[:3, :3]

    def wrap(self, predicted=False):
        p, r = _measured_hand(self, 'right')
        center, rotation, half = self.target.frame()
        q = ([self.reference['closed_reference']['robot_joints_rad'][f'right_hand_{n}_joint']
              for n in INSPIRE_SIM_JOINTS] if predicted else self.robot.hand_q_rad()['right'])
        return horizontal_bar_wrap('right', r.T@(center-p), r.T@rotation, half, q)

    def supported(self, label):
        table = set(object_bodies(self, label))
        bodies = set(self.target.bodies)
        forces = self.contacts.spatial_forces_native
        return any(((pair.body_a in bodies and pair.body_b in table)
                    or (pair.body_b in bodies and pair.body_a in table))
                   and any(v != 0. for v in forces[i][:3])
                   for i, pair in enumerate(self.contacts.pairs))

    def basket_pose(self):
        row = np.asarray(self.scene.body_q())[self.target.bodies[0]]
        return row[:3].copy(), Rotation.from_quat(row[3:]).as_matrix()

    def handle_load(self):
        """Retained handle load includes the authored arch corners after acquisition.

        Initial enclosure/closure still targets the selected straight bar. Never
        count rim/wire contact as a held handle when it slides along the arch.
        """
        shapes = [i for i, name in enumerate(self.scene.model.shape_label)
                  if name in self.target.lift_exclude and name.rsplit('/', 1)[-1].startswith('handle_')]
        return hand_contacts(self, 'right', self.target.bodies, loaded_only=True, shapes=shapes)

    def capture_hold(self, *, control_point_h=None):
        held = self.robot.held_command().get('upper_body')
        if held is None:
            joints = measured_joints(self)
            self.robot.command(mode=0, upper_body=[joints[n] for n in UPPER_BODY])
            held = self.robot.held_command()['upper_body']
        hold_settings = dict(self.parameters['grasp_pose_hold'])
        if self.stage == 'carry_raise':
            hold_settings.update(self.parameters.get('carry_pose_hold', {}))
        self.pose_hold = HandPoseHold(self._arm_kinematics, dt_s=self.scene.dt_s*CONTROL_STEPS,
            time_scale=self.parameters['reach_time_scale'], **hold_settings)
        posture = {}
        if getattr(self, 'transport_posture', False):
            posture = dict(free_twist_axis_h=([0., 0., 1.] if self.parameters['carry_pose_mode'] == 'free_bar_twist'
                                             else None), preferred_joints={
                f'right_wrist_{axis}_joint': value for axis, value in self.parameters['carry_wrist_posture'].items()})
        self.pose_hold.capture('right', self.robot.obs['floating_base_pose'], measured_joints(self), held[0],
                               control_point_h=(self.reference['handle_center_in_hand_m']
                                                if control_point_h is None else control_point_h), **posture)

    def reach(self, name, goal, settings, *, exclude=(), arrival_check=None, advance_when=None, pose_target_transform=None):
        self.stage, self.pose_hold = name, None
        p, r = goal
        p = np.asarray(p)+np.asarray(settings.get('offset_world_m', [0., 0., 0.]))
        if 'goal_world_xyz_xyzw' in settings:
            selected = np.asarray(settings['goal_world_xyz_xyzw'])
            p, r = selected[:3], Rotation.from_quat(selected[3:]).as_matrix()
        if settings.get('advance_on_pose') and arrival_check is None:
            # Use the existing reach pose limits without the additional endpoint
            # dwell; actual opening and preclosure stillness remain separate.
            def arrival_check():
                actual_p, actual_r = _measured_hand(self, 'right')
                error = pose_error(p, r, actual_p, actual_r,
                                   control_point_h=self.reference['handle_center_in_hand_m'])
                return np.linalg.norm(error[:3]) <= .02 and np.linalg.norm(error[3:]) <= .10
        backend = settings.get('backend', self.parameters['transit_planner'])
        record = self.records.setdefault(name, {})
        if self.transport_posture and name in ('above_destination', 'lower_to_table'):
            free_axis = ([0., 0., 1.]
                if self.parameters['carry_pose_mode'] == 'free_bar_twist' else None)
            if self.parameters.get('placement_free_yaw', False):
                # The object may turn on the desk, but its up axis stays up.
                # Hand-local Z is the handle axis, not the basket's vertical.
                free_axis = r.T@np.array([0., 0., 1.])
                record['placement_free_axis_world'] = [0., 0., 1.]
            posture = self.parameters.get('placement_wrist_posture', self.parameters['carry_wrist_posture'])
            result = execute_bar_axis_reach(self, 'right', (p, r), record,
                point=np.asarray(self.reference['handle_center_in_hand_m']),
                preferred={f'right_wrist_{axis}_joint': value
                           for axis, value in posture.items()},
                duration_s=self.parameters['placement_reach_s'],
                free_twist_axis_h=free_axis,
                time_scale=settings.get('time_scale', self.parameters['reach_time_scale']),
                settle_s=settings.get('settle_s', self.parameters['reach_settle_s']),
                arrival_check=arrival_check, exclude=exclude,
                arrival_after_path=(name == 'lower_to_table' and self.parameters.get('placement_complete_path', False)))
            self.capture_hold()
            return result
        result = _reach(self, 'right', pose7(p, r), record, exclude=exclude, backend=backend,
            tracking='joint', control_point_h=self.reference['handle_center_in_hand_m'],
            time_scale=settings.get('time_scale', self.parameters['reach_time_scale']),
            settle_s=settings.get('settle_s', self.parameters['reach_settle_s']),
            arrival_check=arrival_check, advance_when=advance_when, pose_target_transform=pose_target_transform,
            preferred_joints={'right_wrist_pitch_joint': settings.get('wrist_pitch_rad',
                self.parameters['wrist_pitch_rad'])} if backend == 'line' and
                settings.get('use_wrist_preference', True) else None)
        self.capture_hold()
        return result

    def dock(self, settings):
        self.stage = 'walk_to_source'
        point = self.parameters['pickup_stance_xy_m']
        if 'pickup_stance_from_basket_xy_m' in self.parameters:
            point = self.basket_pose()[0][:2]+np.asarray(self.parameters['pickup_stance_from_basket_xy_m'])
        self.records['pickup_stance_world_xy_m'] = np.asarray(point).copy()
        posture = {}
        if self.parameters.get('dock_hold_arms_at_sides'):
            posture['upper_body'] = self.idle_upper.copy()
            self.records['dock_arm_reference'] = posture['upper_body'].copy()
        if 'pickup_stop_prediction_s' in self.parameters:
            posture['stop_prediction_s'] = self.parameters['pickup_stop_prediction_s']
        if self.parameters.get('preshape_during_dock', False):
            command = np.asarray(self.parameters.get(
                'approach_hand_command', self.reference['hand_command']), float)
            # Retain this open-finger preshape through walk_to's free-hand reset.
            # No object is held; native enclosure and loaded pickup checks follow.
            self.robot.set_hands(right=command)
            posture['holding'] = ('right',)
            self.records['dock_hand_preshape'] = dict(
                started_s=float(self.scene.sim_time_s), command=command.copy(),
                preserved_open_preshape=True, object_held=False)
        self.records['dock'] = walk_to(self, point,
            self.parameters['pickup_yaw_deg'],
            self.parameters.get('pickup_walk_speed_mps', self.parameters['walk_speed_mps']),
            radius_m=self.parameters['walk_radius_m'], yaw_tol_deg=self.parameters['yaw_tol_deg'],
            face_goal=True, max_walks=1, turn_between_walks=True, **posture)

    def idle(self, settings):
        self.stage = 'idle_at_sides'
        self.robot.set_hands(left=HAND_OPEN, right=HAND_OPEN)
        for side in ('left', 'right'):
            _hand_open_check(self, side, HAND_OPEN, 2.)
        self.control_period(_periods(self, self.parameters['initial_idle_s']))
        sides = {}
        for side in ('left', 'right'):
            p, _ = _measured_hand(self, side)
            elbow, _ = self._arm_kinematics.body_pose(side+'_elbow_link')
            sides[side] = dict(hand_position_m=p, elbow_position_m=elbow,
                               below_elbow=bool(p[2] < elbow[2]))
        self.records['initial_arms_at_sides'] = sides

    def prepare_hand(self, settings):
        self.stage = 'open_right_hand'
        command = self.parameters.get('approach_hand_command', self.reference['hand_command'])
        self.robot.set_hands(left=HAND_OPEN, right=command)
        if self.parameters.get('parallel_hand_preshape', False):
            # The clear-space pregrasp transit overlaps the real thumb response.
            # Actual opening remains mandatory before the horizontal approach.
            self.records['hand_preshape_started_s'] = self.scene.sim_time_s
        else:
            self.records['open_residual_rad'] = _hand_open_check(self, 'right', command, 2.)

    def stage_arm(self, settings):
        if self.parameters['initial_arm_raise_m'] == 0.:
            self.records['arm_staging'] = dict(mode='screened_pregrasp_transit', separate_vertical_raise=False)
            return
        # Raise in clear space beside the body before moving toward the basket.
        # Simultaneous rotation/forward travel from below its rim can sweep it.
        p, _ = _measured_hand(self, 'right')
        if settings.get('backoff_m'):
            yaw = self.robot.yaw()
            backward = -np.array([np.cos(yaw), np.sin(yaw), 0.])
            self.withdraw_arm_posture(backward, p, name='clear_hand_back',
                distance=settings['backoff_m'], rise=0., seconds=settings.get('backoff_s', .8),
                wrist_posture={})
            p, _ = _measured_hand(self, 'right')
        self.withdraw_arm_posture(np.zeros(3), p, name='raise_clear_hand', distance=0.,
            rise=settings.get('rise_m', self.parameters['initial_arm_raise_m']),
            seconds=settings.get('seconds', self.parameters['initial_arm_raise_s']),
            wrist_posture=settings.get('wrist_posture', self.parameters['initial_arm_wrist_posture']))

    def orient(self, settings):
        p, r = self.grasp_goal()
        p += [0., settings.get('pregrasp_back_m', self.parameters['pregrasp_back_m']),
               settings.get('pregrasp_up_m', self.parameters.get('pregrasp_up_m', 0.))]
        settings = {'backend':self.parameters.get('orient_planner', self.parameters['transit_planner']), **settings}
        result = self.reach('orient_right_hand', (p, r), settings)
        if self.parameters.get('parallel_hand_preshape', False):
            command = self.parameters.get('approach_hand_command', self.reference['hand_command'])
            self.records['open_residual_rad'] = _hand_open_check(self, 'right', command, 2.)
            self.records['hand_preshape_verified_s'] = self.scene.sim_time_s
        if result['rotation_error_rad'] > .10:
            raise ExpertFailure('Right hand has not finished orienting before horizontal approach')

    def approach(self, settings):
        goal = self.grasp_goal()
        arrival = lambda: self.wrap(True)['all_fingers_wrapped']
        try:
            self.reach('approach_handle', goal, settings, exclude=self.target.approach_exclude,
                       arrival_check=arrival)
        except ExpertFailure as error:
            backend = settings.get('backend', self.parameters['transit_planner'])
            if (not settings.get('fallback_curobo') or backend != 'line'
                    or 'LINE_IK_RESIDUAL' not in str(error)):
                raise
            self.records['approach_line_failure'] = dict(error=str(error),
                record=dict(self.records.get('approach_handle', {})))
            message = 'Handle approach: line IK unavailable; using the shared screened cuRobo reach'
            self.notices.append(message)
            print('NOTICE '+message, flush=True)
            self.reach('approach_handle', goal, {**settings, 'backend':'curobo', 'use_wrist_preference':False},
                       exclude=self.target.approach_exclude, arrival_check=arrival)

    def close_grasp(self, settings):
        if settings.get('align_handle_center'):
            p, r = _measured_hand(self, 'right')
            center, _, _ = self.target.frame()
            preferred = np.asarray(self.parameters['grasp_center_in_hand_m'])
            delta = center-r@preferred-p
            self.records['measured_handle_alignment'] = dict(delta_world_m=delta,
                actual_center_hand_m=r.T@(center-p), desired_center_hand_m=preferred)
            self.withdraw_segment('center_open_hand', delta, settings.get('align_s', .5))
        if 'fine_align_world_m' in settings:
            # Preserve the live joint reference for a small measured correction.
            # Replanning a nearly stationary reach can unload the previous bias
            # and sweep an open thumb through the handle before closure.
            self.withdraw_segment('fine_align_handle', settings['fine_align_world_m'],
                                  settings.get('fine_align_s', 1.))
        if settings.get('realign'):
            command = self.parameters.get('approach_hand_command', self.reference['hand_command'])
            self.robot.set_hands(right=command)
            _hand_open_check(self, 'right', command, 2.)
            self.reach('realign_handle', self.grasp_goal(), settings, exclude=self.target.approach_exclude)
        self.stage = 'stop_before_close'
        held = self.robot.held_command()['upper_body']
        complete_centering = bool(settings.get('complete_centering') and self.pose_hold is not None)
        centering_hold = self.pose_hold
        if not complete_centering:
            self.pose_hold = None
        self.robot.command(mode=0, upper_body=held[0], upper_body_velocity=np.zeros(len(held[0])))
        q = self.robot.hand_q_rad()['right']
        v = np.vstack([v for _, _, v in hand_geometry('right', q[0], q[1],
            finger_positions=dict(zip(('index','middle','ring','pinky'), q[2:])))['geoms']])
        p, r = _measured_hand(self, 'right')
        previous, calm = v@r.T+p, 0
        calm_needed = _periods(self, self.parameters.get('grasp_stop_calm_s', CALM_S))
        for _ in range(_periods(self, settings.get('stop_settle_s', 6.))):
            self.control_period(1)
            p, r = _measured_hand(self, 'right')
            current = v@r.T+p
            speed = np.linalg.norm(current-previous, axis=1).max()/(CONTROL_STEPS*self.scene.dt_s)
            previous = current
            calm = calm+1 if speed <= STILL_SPEED_MPS else 0
            if (complete_centering and settings.get('freeze_center_on_enclosure')
                    and self.pose_hold is not None and self.wrap(True)['all_fingers_wrapped']):
                # End the centering servo only after measured enclosure. Hold its
                # delivered joint reference, then measure the physical stop anew.
                # Continuing to chase the world target can prevent that stop.
                self.pose_hold = None
                held = self.robot.held_command()['upper_body']
                self.robot.command(mode=0, upper_body=held[0], upper_body_velocity=np.zeros(len(held[0])))
                self.records['centering_reference_frozen_s'] = self.scene.sim_time_s
                calm = 0
            elif (complete_centering and settings.get('freeze_center_on_enclosure')
                    and self.pose_hold is None and not self.wrap(True)['all_fingers_wrapped']):
                # The delivered reference can finish moving after the freeze.
                # If that loses enclosure, recover the same centering target
                # instead of waiting motionless outside the handle aperture.
                self.pose_hold = centering_hold
                self.records.setdefault('centering_reference_resumed_s', []).append(self.scene.sim_time_s)
                calm = 0
            if calm >= calm_needed and (not complete_centering or self.wrap(True)['all_fingers_wrapped']):
                break
        predicted = self.wrap(True)
        self.records['before_close'] = dict(calm_periods=calm, required_calm_periods=calm_needed,
                                            predicted_wrap=predicted)
        if calm < calm_needed or not predicted['all_fingers_wrapped']:
            raise ExpertFailure('Stopped right hand does not predict full handle enclosure')
        self.pose_hold = None
        held = self.robot.held_command()['upper_body']
        self.robot.command(mode=0, upper_body=held[0], upper_body_velocity=np.zeros(len(held[0])))
        self.stage = 'close_right_hand'
        opening = np.asarray(self.parameters.get('approach_hand_command', self.reference['hand_command']))
        closing = np.r_[np.full(5, self.parameters['grasp_min_command']), 0.]
        stable = 0
        for k in range(_periods(self, 3.)):
            blend = min(1., (k+1)*CONTROL_STEPS*self.scene.dt_s/self.parameters['closure_ramp_s'])
            self.robot.set_hands(right=opening+blend*(closing-opening))
            self.control_period(1)
            wrap = self.wrap()
            stable = stable+1 if blend == 1. and wrap['all_fingers_wrapped'] else 0
            if stable >= _periods(self, self.parameters.get('closed_wrap_stable_s', .2)):
                self.records['closed_wrap'] = wrap
                self.capture_hold()
                return
        raise ExpertFailure('Actual closed fingers do not surround the handle')

    def lift_source(self, settings):
        p, r = _measured_hand(self, 'right')
        rise = settings.get('lift_m', self.parameters['source_clearance_m'])
        self.reach('lift_source', (p+[0., 0., rise], r), settings, exclude=self.target.lift_exclude)
        proof_s = self.parameters.get('pickup_proof_s')
        proof, stable = [], 0
        if proof_s:
            for _ in range(_periods(self, self.parameters['pickup_proof_wait_s'])):
                self.control_period(1)
                sample = dict(time_s=self.scene.sim_time_s, contacts=self.target.contacts('right'),
                    source_supported=self.supported('basket_source_table'), wrap=self.wrap())
                valid = (not sample['source_supported'] and sample['contacts']['thumb']
                         and retained_horizontal_wrap(sample['wrap']))
                stable = stable+1 if valid else 0
                proof.append(dict(**sample, opposed_load=opposed(sample['contacts']),
                                  retained=valid, consecutive_periods=stable))
                if stable >= _periods(self, proof_s):
                    break
        else:
            self.control_period(_periods(self, .4))
        contacts = self.target.contacts('right')
        self.records['pickup'] = dict(contacts=contacts, basket_position_m=self.basket_pose()[0],
            source_supported=self.supported('basket_source_table'), proof=proof,
            proof_s=proof_s, consecutive_retained_periods=stable)
        if proof_s and stable < _periods(self, proof_s):
            raise ExpertFailure('Loaded unsupported thumb-under enclosure proof not yet complete')
        if self.supported('basket_source_table') or not contacts['thumb']:
            raise ExpertFailure('Basket has not left the source table in a loaded right-hand grasp')

    def prepare_walking_lift(self):
        """Start the screened lift on the same clock as the continuous walk."""
        p, r = _measured_hand(self, 'right')
        joints = measured_joints(self)
        base = self.robot.obs['floating_base_pose']
        point = np.asarray(self.reference['handle_center_in_hand_m'])
        offset = np.asarray(self.parameters.get('walking_lift_offset_world_m', [0., 0., 0.]), float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError('Walking lift offset must be a finite world XYZ vector')
        displacement = np.array([0., 0., self.parameters['source_clearance_m']])+offset
        plan = bar_axis_plan(self._arm_kinematics, 'right', base, joints,
            (p+displacement, r), point, {},
            self.parameters['walking_lift_s'], dt_s=CONTROL_STEPS*self.scene.dt_s,
            free_twist_axis_h=None)
        metrics = plan_metrics(plan, self._arm_kinematics,
                               planning_boxes(self, exclude=self.target.lift_exclude))
        collision = _self_clearance(plan, self._arm_kinematics)
        self.records['walking_lift'] = dict(plan=plan.response, metrics=metrics, self_collision=collision,
            trajectory=dict(joint_names=plan.joint_names, positions=plan.positions, dt_s=plan.dt_s),
            start_s=self.scene.sim_time_s, reference_duration_s=plan.duration_s,
            goal_displacement_world_m=displacement.copy())
        if metrics['min_obstacle_clearance']['clearance_m'] < 0. or collision['clearance_m'] < 0.:
            raise ExpertFailure('Walking lift intersects a registered collision screen')
        reference = self.robot.held_command()['upper_body'][0]
        gain = self.parameters.get('walking_lift_tracking_gain', 0.)
        self.arm_path = BodyRelativeArmPath(plan, self._arm_kinematics, base, joints, reference,
                                            point=point, residual_gain=gain)
        self.records['walking_lift']['tracking_residual_gain'] = gain
        self.walking_lift_start_s = self.scene.sim_time_s
        self.pending_pickup = dict(proof=[], stable=0,
            deadline_s=self.scene.sim_time_s+plan.duration_s+self.parameters['pickup_proof_wait_s'])
        self.pose_hold, self.carry_reference = None, None

    def sample_walking_pickup(self):
        pending = self.pending_pickup
        sample = dict(time_s=self.scene.sim_time_s, contacts=self.target.contacts('right'),
            source_supported=self.supported('basket_source_table'), wrap=self.wrap())
        valid = (not sample['source_supported'] and sample['contacts']['thumb']
                 and retained_horizontal_wrap(sample['wrap']))
        pending['stable'] = pending['stable']+1 if valid else 0
        pending['proof'].append(dict(**sample, opposed_load=opposed(sample['contacts']),
                                     retained=valid, consecutive_periods=pending['stable']))
        ready = pending['stable'] >= _periods(self, self.parameters['pickup_proof_s'])
        self.records['pickup'] = dict(contacts=sample['contacts'], basket_position_m=self.basket_pose()[0],
            source_supported=sample['source_supported'], proof=pending['proof'],
            proof_s=self.parameters['pickup_proof_s'], consecutive_retained_periods=pending['stable'],
            during_walking=True, complete=ready)
        if ready:
            self.records['pickup']['completed_s'] = self.scene.sim_time_s
            self.pending_pickup = None
        elif self.scene.sim_time_s >= pending['deadline_s']:
            raise ExpertFailure('Loaded unsupported thumb-under enclosure proof not yet complete while walking')

    def carry(self, settings):
        self.stage = 'carry_raise'
        self.transport_posture = self.parameters.get('carry_pose_mode') in ('free_bar_twist', 'full_pose_posture')
        self.capture_hold()
        opening = np.asarray(self.robot.hand_cmd()['right'])
        closing = np.r_[np.full(5, self.parameters['grasp_min_command']), 0.]
        if not np.array_equal(opening, closing):
            # A diagnostic pickup checkpoint may use an older closure recipe.
            # Apply the current grasp command through the real hand response,
            # never rewrite actuator/joint state to match a new profile.
            self.stage = 'retain_grasp'
            count = _periods(self, self.parameters['closure_ramp_s'])
            for i in range(count):
                self.robot.set_hands(right=opening+(i+1)/count*(closing-opening))
                self.control_period(1)
            self.records['carry_grip_update'] = dict(command=closing,
                contacts=self.handle_load(), actual_joints_rad=self.robot.hand_q_rad()['right'])
            self.stage = 'carry_raise'
        p, r = _measured_hand(self, 'right')
        root = self.robot.pelvis_pose()[0]
        yaw = Rotation.from_euler('z', self.robot.yaw()).as_matrix()
        waypoints = np.asarray(settings.get('route_waypoints_xy_m',
            [row['position_xy_m'] for row in self.parameters['route']]))
        route = np.vstack((root[:2], waypoints))
        length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
        curve = settings.get('carry_curve', self.parameters.get('carry_curve'))
        if curve:
            route, arc = quadratic_walk_path(root[:2], curve['control_xy_m'], waypoints[-1])
            length = arc[-1]
        else:
            arc = np.r_[0., np.cumsum(np.linalg.norm(np.diff(route, axis=0), axis=1))]
        if self.parameters.get('carry_level_basket'):
            _, basket_r = self.basket_pose()
            basket_yaw = np.arctan2(basket_r[1, 0], basket_r[0, 0])
            upright = Rotation.from_euler('z', basket_yaw).as_matrix()
            r = upright@basket_r.T@r
            self.records['carry_level_reference'] = dict(
                initial_basket_rotation=basket_r, desired_basket_rotation=upright,
                desired_hand_rotation=r)
        self.carry_reference = dict(offset=yaw.T@(p-root), rotation=yaw.T@r,
            root_z=root[2], start_hand_z=p[2], start_bottom_z=self.basket_pose()[0][2],
            path=route, arc=arc, progress=0.)
        if self.parameters.get('carry_body_relative', False):
            # Carry the delivered arm reference with the body. An optional
            # joint path raises it during the first steps without chasing
            # each gait oscillation through delayed world-pose IK.
            held = self.robot.held_command()['upper_body'][0]
            self.robot.command(upper_body=held, upper_body_velocity=np.zeros(len(held)))
            self.pose_hold, self.carry_reference = None, None
            self.records['body_relative_carry'] = dict(upper_body_reference=held,
                starting_basket_position_m=self.basket_pose()[0])
            if self.concurrent_pickup:
                self.prepare_walking_lift()
        for i, point in enumerate(waypoints):
            if curve:
                result = walk_curve(self, curve['control_xy_m'], waypoints[-1],
                    self.parameters['destination_yaw_deg'], settings.get('walk_speed_mps', self.parameters['walk_speed_mps']),
                    radius_m=self.parameters.get('carry_walk_radius_m', self.parameters['walk_radius_m']), holding=('right',),
                    **{key:value for key,value in curve.items() if key != 'control_xy_m'})
                self.records.setdefault('walks', []).append(result)
                self.checkpoints.save(self.checkpoints.directory, 'carry_curve_end')
                break
            held = self.robot.held_command()['upper_body'][0]
            result = walk_to(self, point, self.parameters['destination_yaw_deg'],
                settings.get('walk_speed_mps', self.parameters['walk_speed_mps']),
                radius_m=self.parameters['walk_radius_m'], yaw_tol_deg=self.parameters['yaw_tol_deg'],
                holding=('right',), upper_body=held,
                face_goal=self.parameters.get('carry_face_goal', False), turn_between_walks=True)
            self.records.setdefault('walks', []).append(result)
            self.checkpoints.save(self.checkpoints.directory, f'carry_waypoint_{i:02d}')
        if self.parameters.get('carry_stand_settle_s'):
            self.control_period(_periods(self, self.parameters['carry_stand_settle_s']))
        self.arm_path = None
        self.carry_reference = None
        self.capture_hold()
        contacts = self.handle_load()
        self.records['carry_end'] = dict(contacts=contacts, selected_bar_contacts=self.target.contacts('right'),
                                       basket_position_m=self.basket_pose()[0])
        if not contacts['thumb'] or self.supported('basket_source_table'):
            raise ExpertFailure('Right-hand load lost during carrying')
        if self.concurrent_pickup and not self.records.get('pickup', {}).get('complete'):
            raise ExpertFailure('Loaded unsupported thumb-under enclosure proof not yet complete while walking')

    def placement_goal(self, bottom):
        basket_p, basket_r = self.basket_pose()
        hand_p, hand_r = _measured_hand(self, 'right')
        if (self.transport_posture and self.parameters['carry_pose_mode'] == 'free_bar_twist'
                and not self.parameters.get('placement_free_yaw', False)):
            return np.asarray(bottom)+(hand_p-basket_p), hand_r
        goal_r = Rotation.from_euler('xyz', self.parameters['destination_basket_rotation_deg'], degrees=True).as_matrix()
        if self.parameters.get('placement_preserve_basket_yaw'):
            # Level the basket without twisting the measured grasp toward an
            # unrequested heading.
            goal_r = Rotation.from_euler('z', np.arctan2(basket_r[1, 0], basket_r[0, 0])).as_matrix()
        return np.asarray(bottom)+goal_r@basket_r.T@(hand_p-basket_p), goal_r@basket_r.T@hand_r

    def above_table(self, settings):
        bottom = np.asarray(self.parameters['destination_basket_bottom_m']).copy()
        bottom[2] = self.parameters['carry_bottom_z_m']
        self.reach('above_destination', self.placement_goal(bottom), settings, exclude=self.target.lift_exclude)

    def _placement_hand_torso_bottom(self, bottom, candidates_xy):
        """Opt-in measured-hand references; existing physical checks still apply."""
        try:
            candidates_xy = np.asarray(candidates_xy, float)
        except (TypeError, ValueError) as error:
            raise ExpertFailure('Torso-relative placement candidates must be finite XY pairs') from error
        if candidates_xy.shape in ((0,), (0, 2)):
            return None
        if (candidates_xy.ndim != 2 or candidates_xy.shape[1] != 2
                or not np.isfinite(candidates_xy).all()):
            raise ExpertFailure('Torso-relative placement candidates must have finite shape (N, 2)')
        joints = measured_joints(self)
        base = self.robot.obs['floating_base_pose']
        self._arm_kinematics.set(base, joints)
        torso_p, torso_r = self._arm_kinematics.body_pose('torso_link')
        nominal_hand, _ = self.placement_goal(bottom)
        world_to_torso = torso_r.T
        matrix = world_to_torso[:2, :2]
        valid = (np.isfinite(torso_p).all() and np.isfinite(world_to_torso).all()
            and np.isfinite(nominal_hand).all())
        if valid:
            # Numerical reference validity, never a physical success threshold.
            valid = np.linalg.cond(matrix) < 1./np.sqrt(np.finfo(float).eps)
        if not valid:
            raise ExpertFailure('Torso-relative placement XY reference is singular or nonfinite')
        hand_offset_xy = nominal_hand[:2]-bottom[:2]
        point = np.asarray(self.reference['handle_center_in_hand_m'])
        posture = self.parameters.get('placement_wrist_posture', self.parameters['carry_wrist_posture'])
        preferred = {f'right_wrist_{axis}_joint': value for axis, value in posture.items()}
        table_center, table_rotation, table_half = measured_box(self,
            self.config['success']['destination_table'], shape_suffix='collision/top')
        # Match the selected reach's existing registered obstacle exclusions.
        boxes = planning_boxes(self, exclude=self.target.lift_exclude)
        candidates = []
        for xy in candidates_xy:
            target = bottom.copy()
            try:
                delta_xy = np.linalg.solve(matrix,
                    xy-world_to_torso[:2, 2]*(nominal_hand[2]-torso_p[2]))
            except np.linalg.LinAlgError as error:
                raise ExpertFailure('Torso-relative placement XY reference could not be solved') from error
            target[:2] = torso_p[:2]+delta_xy-hand_offset_xy
            if not np.isfinite(target).all():
                raise ExpertFailure('Torso-relative placement produced a nonfinite reference')
            # Keep the existing desktop-center projection and overhang policy.
            local = table_rotation.T@(target-table_center)
            local[:2] = np.clip(local[:2], -table_half[:2], table_half[:2])
            target[:2] = (table_center+table_rotation@local)[:2]
            goal = self.placement_goal(target)
            axis = ([0., 0., 1.]
                if self.parameters['carry_pose_mode'] == 'free_bar_twist' else None)
            if self.parameters.get('placement_free_yaw', False):
                axis = goal[1].T@np.array([0., 0., 1.])
            plan = bar_axis_plan(self._arm_kinematics, 'right', base, joints,
                goal, point, preferred, self.parameters['placement_reach_s'], free_twist_axis_h=axis)
            metrics = plan_metrics(plan, self._arm_kinematics, boxes)
            collision = _self_clearance(plan, self._arm_kinematics)
            clear = (metrics['min_obstacle_clearance']['clearance_m'] >= 0.
                and collision['clearance_m'] >= 0.)
            travel = float(np.linalg.norm(np.diff(plan.positions, axis=0), axis=1).sum())
            residual = plan.response['tcp_residual_m']
            bend = float(np.linalg.norm(plan.positions[-1, -2:]-np.array([.1, 0.])))
            clear = bool(clear and np.isfinite(plan.positions).all()
                and np.isfinite([residual, travel, bend, 100.*residual+travel+.5*bend]).all())
            candidates.append(dict(fraction=None, bottom_m=target,
                requested_hand_torso_xy_m=xy,
                projected_hand_torso_xy_m=(world_to_torso@(goal[0]-torso_p))[:2],
                actual_planned_hand_torso_xy_m=(world_to_torso@(plan.goal_pose[:3]-torso_p))[:2],
                tcp_residual_m=residual, joint_travel_rad=travel, wrist_bend_rad=bend,
                score=100.*residual+travel+.5*bend, collision_screen_passed=clear,
                metrics=metrics, self_collision=collision))
        eligible = [row for row in candidates if row['collision_screen_passed']]
        record = self.records['placement_region_reference'] = dict(candidates=candidates,
            selected_fraction=None,
            ranking='Existing collision screens, then 100 * TCP residual in meters + joint travel + 0.5 * wrist bend in radians; not an acceptance gate')
        if not eligible:
            raise ExpertFailure('No torso-relative placement reference passes the existing collision screens')
        selected = min(eligible, key=lambda row: row['score'])
        record['selected_hand_torso_xy_m'] = selected['requested_hand_torso_xy_m']
        return selected['bottom_m'].copy()

    def placement_bottom(self):
        """Choose a short reachable lowering path within the existing desk region.

        The nominal-to-measured segment allows a natural off-center landing.
        This ranks references, not task outcomes; actual native support remains
        mandatory and no new placement-distance acceptance gate is introduced.
        """
        bottom = np.asarray(self.parameters['destination_basket_bottom_m'], float).copy()
        mode = self.parameters.get('placement_xy_mode')
        hand_xy = self.parameters.get('placement_hand_torso_xy_candidates')
        if mode == 'reachable_region' and hand_xy is not None:
            selected = self._placement_hand_torso_bottom(bottom, hand_xy)
            if selected is not None:
                self.records['placement_selected_bottom_m'] = selected.copy()
                return selected
        measured = self.basket_pose()[0]
        if mode == 'measured':
            bottom[:2] = measured[:2]
        elif mode == 'reachable_region':
            joints = measured_joints(self)
            base = self.robot.obs['floating_base_pose']
            point = np.asarray(self.reference['handle_center_in_hand_m'])
            posture = self.parameters.get('placement_wrist_posture', self.parameters['carry_wrist_posture'])
            preferred = {f'right_wrist_{axis}_joint': value for axis, value in posture.items()}
            table_center, table_rotation, table_half = measured_box(self,
                self.config['success']['destination_table'], shape_suffix='collision/top')
            candidates = []
            for fraction in self.parameters['placement_region_fractions']:
                target = bottom.copy()
                target[:2] += float(fraction)*(measured[:2]-bottom[:2])
                # Project only the reference center onto the registered desktop.
                # Broad supported placement still permits base overhang.
                local = table_rotation.T@(target-table_center)
                local[:2] = np.clip(local[:2], -table_half[:2], table_half[:2])
                target[:2] = (table_center+table_rotation@local)[:2]
                goal = self.placement_goal(target)
                axis = ([0., 0., 1.]
                    if self.parameters['carry_pose_mode'] == 'free_bar_twist' else None)
                if self.parameters.get('placement_free_yaw', False):
                    axis = goal[1].T@np.array([0., 0., 1.])
                plan = bar_axis_plan(self._arm_kinematics, 'right', base, joints,
                    goal, point, preferred, self.parameters['placement_reach_s'], free_twist_axis_h=axis)
                travel = float(np.linalg.norm(np.diff(plan.positions, axis=0), axis=1).sum())
                residual = plan.response['tcp_residual_m']
                bend = float(np.linalg.norm(plan.positions[-1, -2:]-np.array([.1, 0.])))
                candidates.append(dict(fraction=float(fraction), bottom_m=target,
                    tcp_residual_m=residual, joint_travel_rad=travel, wrist_bend_rad=bend,
                    score=100.*residual+travel+.5*bend))
            selected = min(candidates, key=lambda row: row['score'])
            bottom = selected['bottom_m'].copy()
            self.records['placement_region_reference'] = dict(candidates=candidates,
                selected_fraction=selected['fraction'],
                ranking='100 * TCP residual in meters + joint travel + 0.5 * wrist bend in radians; not an acceptance gate')
        self.records['placement_selected_bottom_m'] = bottom.copy()
        return bottom

    def lower(self, settings):
        self.destination_support_periods = 0
        stable_s = self.parameters.get('placement_support_stable_s', 0.)
        opened = False
        self.independent_support_periods = 0
        def landed():
            nonlocal opened
            supported = (self.supported('basket_table') and
                (not stable_s or self.destination_support_periods >= _periods(self, stable_s)))
            if not supported:
                return False
            if self.parameters.get('placement_unload_before_exit', False):
                if not opened:
                    self.robot.set_hands(right=self.parameters.get('release_hand_command', HAND_OPEN))
                    self.independent_support_periods = 0
                    opened = True
                    self.records['placement_open_started_s'] = self.scene.sim_time_s
                return self.independent_support_periods >= _periods(self, stable_s)
            return True
        bottom = self.placement_bottom()
        self.reach('lower_to_table', self.placement_goal(bottom),
                   settings, exclude=self.target.lift_exclude, arrival_check=landed)
        if not landed():
            raise ExpertFailure('Destination table does not yet provide stable basket support')
        # Release after the selected single path and native support confirmation.
        self.robot.set_hands(right=self.parameters.get('release_hand_command', HAND_OPEN))
        self.records['touchdown_release'] = dict(time_s=self.scene.sim_time_s,
            basket_position_m=self.basket_pose()[0], supported=True)

    def withdraw_segment(self, name, displacement, seconds, *, guard_rehook=False, rotation_goal=None,
                         rise_delay_fraction=0.):
        self.stage = name
        p, r = _measured_hand(self, 'right')
        # Once the basket is supported, move the wrist, not the old handle TCP.
        self.capture_hold(control_point_h=[0., 0., 0.])
        turn = np.zeros(3) if rotation_goal is None else Rotation.from_matrix(rotation_goal@r.T).as_rotvec()
        count = _periods(self, seconds)
        for i in range(count):
            alpha = (i+1)/count
            smooth = alpha**3*(10.-15.*alpha+6.*alpha**2)
            rotation = Rotation.from_rotvec(turn*smooth).as_matrix()@r
            offset = np.asarray(displacement)*smooth
            if rise_delay_fraction:
                rise = np.clip((alpha-rise_delay_fraction)/(1.-rise_delay_fraction), 0., 1.)
                offset[2] = displacement[2]*rise**3*(10.-15.*rise+6.*rise*rise)
            self.pose_hold.retarget('right', p+offset, rotation)
            self.control_period(1)
            if guard_rehook and alpha > rise_delay_fraction and not self.supported('basket_table'):
                contacts = hand_contacts(self, 'right', self.target.bodies, loaded_only=True)
                if contacts['thumb'] or contacts['fingers'] or contacts['palm']:
                    self.capture_hold()
                    raise ExpertFailure('Stop withdrawal: hand reloaded an unsupported basket')
        end_p, end_r = _measured_hand(self, 'right')
        self.records[name] = dict(start_position_m=p, end_position_m=end_p,
            target_displacement_m=displacement,
            rotation_error_rad=float(Rotation.from_matrix(end_r@r.T).magnitude()))
        return p, end_p

    def release(self, settings):
        self.stage = 'release_on_table'
        self.transport_posture = False
        if self.parameters.get('withdraw_mode') == 'joint_posture':
            self.release_joint_posture(settings)
            return
        if settings.get('reseat') and not self.supported('basket_table'):
            self.lower({})
        if not self.supported('basket_table'):
            raise ExpertFailure('Cannot release a basket not supported by the destination table')
        # Hold the contact-time pose during opening, never a lower placement target.
        p, r = _measured_hand(self, 'right')
        self.capture_hold()
        opening = self.parameters.get('release_hand_command', HAND_OPEN)
        self.robot.set_hands(right=opening)
        _hand_open_check(self, 'right', opening, 2.)
        natural = self.parameters.get('withdraw_mode') == 'joint_posture'
        if not natural:
            self.control_period(_periods(self, self.parameters['release_open_settle_s']))
        # Clear the thumb/fingertips backward before any upward withdrawal.
        yaw = self.robot.yaw()
        backward = -np.array([np.cos(yaw), np.sin(yaw), 0.])
        unhook_direction = backward
        if self.parameters.get('release_unhook_direction') == 'finger_axis':
            # Reverse the measured open-hand slide through the handle aperture.
            # With a relaxed carrying palm this need not be horizontal in world.
            _, hand_r = _measured_hand(self, 'right')
            unhook_direction = -hand_r[:, 1]
            self.records['unhook_direction_world'] = unhook_direction
        contacts = hand_contacts(self, 'right', self.target.bodies, loaded_only=True)
        if natural:
            self.withdraw_segment('unhook_open_hand', unhook_direction*self.parameters['release_unhook_back_m'],
                                  self.parameters['release_unhook_s'])
        else:
            self.withdraw_segment('unhook_open_hand', backward*self.parameters['release_unhook_back_m'],
                                  self.parameters['release_unhook_s'])
        contacts = hand_contacts(self, 'right', self.target.bodies, loaded_only=True)
        self.records['before_upward_withdrawal'] = dict(supported=self.supported('basket_table'),
            loaded_hand_contacts=contacts, hand_q_rad=self.robot.hand_q_rad()['right'])
        if not self.supported('basket_table') or contacts['thumb'] or contacts['fingers'] or contacts['palm']:
            raise ExpertFailure('Keep hand level: basket has not detached on the table')
        self.robot.set_hands(right=HAND_OPEN)
        _hand_open_check(self, 'right', HAND_OPEN, 2.)
        if natural:
            self.withdraw_arm_posture(backward, p,
                distance=max(0., self.parameters['withdraw_m']-self.parameters['release_unhook_back_m']))
            self.finish_release()
            return
        displacement = backward*max(0., self.parameters['withdraw_m']-self.parameters['release_unhook_back_m'])
        displacement[2] = self.parameters['withdraw_up_m']
        rotation_goal = None
        neutral = self.parameters.get('withdraw_wrist_posture')
        if neutral is not None:
            joints = measured_joints(self)
            self._arm_kinematics.set(self.robot.obs['floating_base_pose'],
                {**joints, **{f'right_wrist_{name}_joint': angle for name, angle in neutral.items()}})
            _, rotation_goal = self._arm_kinematics.hand_pose('right')
            self.records['withdraw_wrist_start_rad'] = {name: joints[f'right_wrist_{name}_joint']
                                                        for name in ('roll', 'pitch', 'yaw')}
        _, end_p = self.withdraw_segment('withdraw_right_hand', displacement,
            self.parameters['withdraw_s'], guard_rehook=True, rotation_goal=rotation_goal)
        if neutral is not None:
            joints = measured_joints(self)
            self.records['withdraw_wrist_end_rad'] = {name: joints[f'right_wrist_{name}_joint']
                                                      for name in ('roll', 'pitch', 'yaw')}
        self.records['withdraw_right_hand'].update(backward_world=backward,
            backward_progress_m=float((end_p-p)@backward), height_change_m=float(end_p[2]-p[2]))
        self.finish_release()

    def _inverse_entry_geometry(self):
        qhand = self.robot.hand_q_rad()['right']
        vertices = np.vstack([v for _, _, v in hand_geometry('right', qhand[0], qhand[1],
            finger_positions=dict(zip(('index','middle','ring','pinky'), qhand[2:])))['geoms']])
        p, r = _measured_hand(self, 'right')
        bar_p, bar_r, half = self.target.frame()
        entry_h = (_web_axis_from_measurement(float(qhand[0]))
            if self.parameters.get('release_unhook_direction') == 'web_axis' else np.array([0.,1.,0.]))
        exit_world = -r@entry_h
        projection = {}
        normal_to_bar = self.parameters.get('release_unhook_normal_to_bar', False)
        canonical_exit = exit_world.copy()
        if normal_to_bar:
            # A bar can roll relative to the palm during placement. Sliding
            # along its length then drags it through the opposed thumb. Leave
            # perpendicular to its measured long axis, on the support plane.
            bar_axis = bar_r[:, int(np.argmax(half))]
            normal = np.cross([0., 0., 1.], bar_axis)
            vertical = np.linalg.norm(normal) < 1e-10
            if not vertical:
                normal /= np.linalg.norm(normal)
                exit_world = normal if normal@canonical_exit >= 0. else -normal
            else:
                message = 'Vertical measured bar: using the canonical support-plane exit'
                self.notices.append(message)
                print('NOTICE '+message, flush=True)
            projection.update(exit_normal_to_bar=True, measured_bar_axis_world=bar_axis.copy(),
                bar_normal_vertical_fallback=bool(vertical), canonical_exit_world=canonical_exit)
        if normal_to_bar or self.parameters.get('release_unhook_project_support_plane', False):
            # Clear the opposed thumb along the level desktop before raising
            # the wrist. Recompute the measured extent along this actual exit.
            unprojected = exit_world.copy()
            exit_world[2] = 0.
            fallback = np.linalg.norm(exit_world) < 1e-10
            if fallback:
                yaw = self.robot.yaw()
                exit_world = -np.array([np.cos(yaw), np.sin(yaw), 0.])
                message = 'Vertical open-hand entry: using body-backward desktop-plane exit'
                self.notices.append(message)
                print('NOTICE '+message, flush=True)
            exit_world /= np.linalg.norm(exit_world)
            entry_h = -r.T@exit_world
            projection.update(exit_projected_to_support_plane=True,
                unprojected_exit_world=unprojected, exit_direction_world=exit_world.copy(),
                projection_fallback_to_body_backward=bool(fallback))
        center, radius = r.T@(bar_p-p), np.abs(r.T@bar_r)@half
        bar_near = float(entry_h@center-np.abs(entry_h@r.T@bar_r)@half)
        extent = float((vertices@entry_h).max())
        distance = max(self.parameters['release_unhook_back_m'], extent-bar_near+.02)
        lo, hi = vertices.min(axis=0), vertices.max(axis=0)
        overlap = bool(np.all(center+radius >= lo) and np.all(center-radius <= hi))
        metrics = dict(hand_extent_entry_axis_m=extent, bar_near_entry_axis_m=bar_near,
            distance_m=distance, executor_endpoint_allowance_m=.02,
            bar_overlaps_open_hand_envelope=overlap,
            hand_envelope_bounds_hand_m=[lo,hi], bar_bounds_hand_m=[center-radius,center+radius],
            **projection)
        return p,r,entry_h,exit_world,distance,metrics

    def release_joint_posture(self, settings):
        """Unload the supported basket before moving an independently open hand."""
        self.pose_hold = None
        held = self.robot.held_command()['upper_body'][0]
        self.robot.command(mode=0, upper_body=held, upper_body_velocity=np.zeros(len(held)))
        command = self.parameters.get('release_hand_command', HAND_OPEN)
        if settings.get('wait_supported_s'):
            self.robot.set_hands(right=command)
            self.control_period(_periods(self, settings['wait_supported_s']))
        touchdown = self.records.get('touchdown_release', {}).get('supported', False)
        if not self.supported('basket_table') and not touchdown:
            raise ExpertFailure('Cannot release a basket not supported by the destination table')
        p, _ = _measured_hand(self, 'right')
        self.robot.set_hands(right=command)
        _hand_open_check(self, 'right', command, 2.)
        self.control_period(_periods(self, settings.get('open_settle_s', self.parameters['release_open_settle_s'])))
        self.settle_open_support(settings)
        contacts = hand_contacts(self, 'right', self.target.bodies, loaded_only=True)
        yaw = self.robot.yaw()
        backward = -np.array([np.cos(yaw), np.sin(yaw), 0.])
        need_clearance = (self.parameters.get('release_unhook_direction') in ('backward_up', 'finger_axis', 'web_axis')
                          and 'unhook_open_hand' not in self.records)
        self.unhook_support_transfer = None
        geometry, aperture_overlap = None, False
        if (settings.get('clear_open_aperture') and
                self.parameters.get('release_unhook_direction') in ('web_axis','finger_axis','backward_up') and
                self.parameters.get('release_unhook_backend') in ('line','joint_posture')):
            geometry = self._inverse_entry_geometry()
            self.records['open_hand_aperture_check'] = geometry[-1]
            aperture_overlap = geometry[-1]['bar_overlaps_open_hand_envelope']
        # Zero contact load does not prove that the handle is outside the open
        # hand. When requested, clear that measured envelope before wrist turn.
        # A hand already clear of both load and envelope skips the stroke.
        if contacts['thumb'] or contacts['fingers'] or contacts['palm'] or aperture_overlap:
            # Reverse the open aperture's insertion direction. Horizontal world
            # motion is wrong after the palm has relaxed around the bar axis.
            _, hand_r = _measured_hand(self, 'right')
            direction = -hand_r[:, 1]
            displacement = direction*self.parameters['release_unhook_back_m']
            if self.parameters.get('release_unhook_direction') == 'backward_up':
                displacement = backward*self.parameters['release_unhook_back_m']
                displacement[2] = self.parameters['release_unhook_up_m']
            self.records['unhook_direction_world'] = displacement/np.linalg.norm(displacement)
            if not self.supported('basket_table'):
                message = 'Release: prior native touchdown confirmed; clear the open hand before final support check'
                self.notices.append(message)
                print('NOTICE '+message, flush=True)
            if self.parameters.get('release_unhook_backend') in ('line', 'joint_posture'):
                # One measured inverse-entry stroke. Its endpoint puts the near
                # bar face past the real open fingertips, allowing the existing
                # reach executor's 20 mm endpoint tolerance; this is a path
                # allowance, not a new success gate or a second probe.
                current_p,current_r,entry_h,exit_world,distance,metrics = (
                    self._inverse_entry_geometry() if geometry is None else geometry)
                displacement = exit_world*distance
                self.records['unhook_direction_world'] = exit_world
                self.records['unhook_entry_axis_hand'] = entry_h
                self.records['unhook_measured_geometry'] = metrics
                if (settings.get('supported_inverse_entry_unload')
                        and self.parameters['release_unhook_backend']=='line'
                        and displacement[2] <= 0. and (touchdown or self.supported('basket_table'))):
                    # A fixed-palm inverse-entry stroke may transfer load after
                    # confirmed touchdown. Initial unloading is not rehooking.
                    self.unhook_support_transfer = dict(confirmed_touchdown=True,
                        observed_unloaded=False, unsupported_initial_load_periods=0)
                    self.records['unhook_support_transfer'] = self.unhook_support_transfer
                if self.parameters['release_unhook_backend'] == 'joint_posture':
                    self.withdraw_arm_posture(exit_world, current_p, name='unhook_open_hand',
                        distance=distance, rise=float(displacement[2]),
                        seconds=max(self.parameters['release_unhook_s'], distance/.1),
                        wrist_posture={}, exclude=self.target.lift_exclude)
                else:
                    reach_options, clear_exit = {}, None
                    if settings.get('advance_on_clear_exit', False):
                        # Prove clearance along the initially screened exit, not
                        # a changing hand-local axis or a conservative local AABB.
                        fixed_exit_world = np.asarray(exit_world, float).copy()
                        required = _periods(self, self.parameters.get('placement_support_stable_s', .1))
                        axes_mode = settings.get('clear_exit_axes', 'initial_exit')
                        clear_exit = dict(exit_direction_world=fixed_exit_world.copy(), clear_exit_axes=axes_mode,
                            required_independent_support_periods=required, samples=[], stopped_on_arrival=False)
                        self.records['unhook_clear_exit'] = clear_exit

                        def arrived_clear_exit():
                            qhand = self.robot.hand_q_rad()['right']
                            vertices = np.vstack([v for _, _, v in hand_geometry('right', qhand[0], qhand[1],
                                finger_positions=dict(zip(('index','middle','ring','pinky'), qhand[2:])))['geoms']])
                            hand_p, hand_r = _measured_hand(self, 'right')
                            bar_p, bar_r, bar_half = self.target.frame()
                            sample = measured_exit_clearance(vertices, hand_p, hand_r, bar_p, bar_r, bar_half,
                                fixed_exit_world, metrics['executor_endpoint_allowance_m'], clear_exit_axes=axes_mode)
                            supported = self.supported('basket_table')
                            loads = hand_contacts(self, 'right', self.target.bodies, loaded_only=True)
                            loaded = bool(loads['thumb'] or loads['fingers'] or loads['palm'])
                            stable = getattr(self, 'independent_support_periods', 0)
                            ready = sample['clear'] and supported and not loaded and stable >= required
                            sample.update(time_s=self.scene.sim_time_s, supported=supported,
                                loaded_hand_contacts=loads, loaded=loaded, independent_support_periods=stable,
                                required_independent_support_periods=required, arrived=bool(ready))
                            clear_exit['samples'].append(sample)
                            return bool(ready)

                        # This replaces exact endpoint convergence. If it never
                        # fires, retain the complete original path/settle budget;
                        # the existing native release checks still own success.
                        reach_options['arrival_check'] = arrived_clear_exit
                    execution = self.reach('unhook_open_hand', (current_p+displacement, current_r),
                        dict(backend='line', use_wrist_preference=False, settle_s=1., time_scale=1.2),
                        exclude=self.target.lift_exclude, **reach_options)
                    if clear_exit is not None:
                        clear_exit['stopped_on_arrival'] = execution['stopped_on_arrival']
                        clear_exit['reached'] = execution['reached']
            else:
                self.withdraw_segment('unhook_open_hand', displacement,
                                      self.parameters['release_unhook_s'],
                                      guard_rehook=self.parameters.get('release_unhook_direction') in ('backward_up', 'finger_axis', 'web_axis'),
                                      rise_delay_fraction=(.5 if need_clearance and
                                          self.parameters.get('release_unhook_direction') == 'backward_up' else 0.))
            if settings.get('clearance_settle_s'):
                self.control_period(_periods(self, settings['clearance_settle_s']))
            contacts = hand_contacts(self, 'right', self.target.bodies, loaded_only=True)
        self.records['before_upward_withdrawal'] = dict(supported=self.supported('basket_table'),
            loaded_hand_contacts=contacts, hand_q_rad=self.robot.hand_q_rad()['right'])
        if not self.supported('basket_table') or contacts['thumb'] or contacts['fingers'] or contacts['palm']:
            raise ExpertFailure('Wait for supported basket and fully unloaded open hand')
        current, _ = _measured_hand(self, 'right')
        completed = max(0., float((current-p)@backward))
        self.records['completed_unhook_back_m'] = completed
        self.withdraw_arm_posture(backward, p, distance=max(0., self.parameters['withdraw_m']-completed))
        self.finish_release()

    def settle_open_support(self, settings):
        """Let an observed opening rebound settle without pulling an unsupported handle."""
        if not settings.get('settle_open_rebound') or self.supported('basket_table'):
            return
        started, stable = self.scene.sim_time_s, 0
        needed = _periods(self, self.parameters.get('placement_support_stable_s', .1))
        for _ in range(_periods(self, self.parameters['release_settle_s'])):
            self.control_period(1)
            stable = stable+1 if self.supported('basket_table') else 0
            if stable >= needed:
                break
        self.records['open_hand_support_rebound'] = dict(start_s=started,
            seconds=self.scene.sim_time_s-started, stable_periods=stable, required_periods=needed)
        if stable < needed:
            message = 'Opening rebound did not settle in the existing release interval; retaining native exit guards'
            self.notices.append(message)
            print('NOTICE '+message, flush=True)

    def check_release_contact(self, supported, loaded):
        """Distinguish initial supported inverse-entry unloading from a new hook."""
        transfer = getattr(self, 'unhook_support_transfer', None)
        initial_unloading = False
        if self.stage=='unhook_open_hand' and transfer is not None:
            if not loaded and not transfer['observed_unloaded']:
                transfer.update(observed_unloaded=True, first_unloaded_s=self.scene.sim_time_s)
            initial_unloading = transfer['confirmed_touchdown'] and not transfer['observed_unloaded']
            if initial_unloading and loaded and not supported:
                transfer['unsupported_initial_load_periods'] += 1
        if (self.stage in ('unhook_open_hand','withdraw_right_hand')
                and not supported and loaded and not initial_unloading):
            self.capture_hold()
            raise ExpertFailure('Stop withdrawal: hand reloaded an unsupported basket')

    def withdraw_arm_posture(self, backward, release_start, *, name='withdraw_right_hand',
                             wrist_posture=None, distance=None, rise=None, seconds=None, exclude=()):
        self.stage, self.pose_hold = name, None
        joints = measured_joints(self)
        displacement = backward*(self.parameters['withdraw_m'] if distance is None else distance)
        displacement[2] = self.parameters['withdraw_up_m'] if rise is None else rise
        plan = joint_withdraw_plan(self._arm_kinematics, 'right', self.robot.obs['floating_base_pose'],
            joints, displacement, self.parameters['withdraw_wrist_posture'] if wrist_posture is None else wrist_posture,
            self.parameters['withdraw_s'] if seconds is None else seconds)
        metrics = plan_metrics(plan, self._arm_kinematics, planning_boxes(self, exclude=exclude))
        clearance = _self_clearance(plan, self._arm_kinematics)
        self.records[name+'_plan'] = dict(plan=plan.response, metrics=metrics, self_collision=clearance)
        if metrics['min_obstacle_clearance']['clearance_m'] < 0. or clearance['clearance_m'] < 0.:
            if name == 'withdraw_right_hand':
                message = 'Direct wrist relaxation crosses an obstacle; using a screened cuRobo retreat'
                self.notices.append(message)
                print('NOTICE '+message, flush=True)
                self.records[name+'_plan']['fallback'] = 'curobo'
                self.reach(name, (plan.goal_pose[:3], Rotation.from_quat(plan.goal_pose[3:]).as_matrix()),
                    dict(backend='curobo', settle_s=self.parameters['withdraw_reach_settle_s']), exclude=exclude)
                end, _ = _measured_hand(self, 'right')
                self.records[name].update(backward_progress_m=float((end-release_start)@backward),
                    height_change_m=float(end[2]-release_start[2]))
                return
            raise ExpertFailure('Whole-arm withdrawal intersects a registered collision screen')
        held_reference = self.robot.held_command().get('upper_body')
        held = ([joints[n] for n in UPPER_BODY] if held_reference is None else held_reference[0])
        command = dict(zip(UPPER_BODY, held))
        bias = [command[n]-joints[n] for n in plan.joint_names]
        # A joint-posture path must not reintroduce a Cartesian orientation servo.
        execution = execute_reach(self, plan, correct=False, initial_bias=bias, settle=False,
            decay_initial_bias=self.parameters.get('release_decay_reference_bias', False))
        held = self.robot.held_command()['upper_body'][0]
        self.robot.command(mode=0, upper_body=held, upper_body_velocity=np.zeros(len(held)))
        end, _ = _measured_hand(self, 'right')
        self.records[name] = dict(execution=execution,
            backward_progress_m=float((end-release_start)@backward), height_change_m=float(end[2]-release_start[2]))

    def finish_release(self):
        self.robot.set_hands(right=HAND_OPEN)
        _hand_open_check(self, 'right', HAND_OPEN, 2.)
        self.stage = 'placed'
        self.control_period(_periods(self, self.parameters['release_settle_s']))
        contacts = hand_contacts(self, 'right', self.target.bodies, loaded_only=True)
        self.records['placed'] = dict(supported=self.supported('basket_table'), loaded_hand_contacts=contacts,
            basket_position_m=self.basket_pose()[0], nominal_bottom_m=self.parameters['destination_basket_bottom_m'])
        if not self.supported('basket_table') or contacts['thumb'] or contacts['fingers'] or contacts['palm']:
            raise ExpertFailure('Basket is not independently supported after right-hand release')

    def return_arms(self, settings):
        self.stage, self.pose_hold = 'arms_to_sides', None
        held = self.robot.held_command()['upper_body'][0].copy()
        target = self.idle_upper.copy()
        count = _periods(self, self.parameters['arm_return_s'])
        previous = held.copy()
        for i in range(count):
            alpha = (i+1)/count
            smooth = alpha**3*(10.-15.*alpha+6.*alpha**2)
            q = held+smooth*(target-held)
            dq = (q-previous)/(CONTROL_STEPS*self.scene.dt_s)
            self.robot.command(mode=0, upper_body=q, upper_body_velocity=dq)
            self.control_period(1)
            previous = q
        self.robot.command(mode=0, upper_body=target)
        self.control_period(_periods(self, 1.))
        sides = {}
        for side in ('left','right'):
            p, _ = _measured_hand(self, side)
            elbow, _ = self._arm_kinematics.body_pose(side+'_elbow_link')
            sides[side] = dict(hand_position_m=p, elbow_position_m=elbow, below_elbow=bool(p[2]<elbow[2]))
        self.records['arms_at_sides'] = sides
        contacts = hand_contacts(self, 'right', self.target.bodies, loaded_only=True)
        self.records['placed'].update(supported=self.supported('basket_table'), loaded_hand_contacts=contacts,
                                      basket_position_m=self.basket_pose()[0])
        if not all(value['below_elbow'] for value in sides.values()):
            raise ExpertFailure('Hands have not returned below the elbows at the body sides')

    def play_expert(self):
        self.parameters = self.config['expert']
        self.reference = json.loads((REPO_ROOT/self.parameters['grasp_reference_file']).read_text())
        self._arm_kinematics = ArmKinematics()
        self.target = RigidShapeObject(self, 'basket', self.parameters['grasp_shape'], max_closure=.5)
        self.records, self.trace = {}, []
        self.records['initial_episode'] = self.episode
        if hasattr(self, 'resume_record'):
            self.records['resume'] = self.resume_record
        self.destination_support_periods = 0
        self.independent_support_periods = 0
        self.pose_hold, self.carry_reference = None, None
        self.arm_path, self.pending_pickup = None, None
        self.concurrent_pickup = bool(self.parameters.get('lift_while_walking', False)
                                      and not hasattr(self, 'resume_record'))
        self.transport_posture = False
        self.right_hand_body = self.scene.labels.index('/World/envs/env_0/g1/right_hand_base_link')
        self.start_poses = np.asarray(self.scene.body_q()).copy()
        self.static_ids = [i for i, name in enumerate(self.scene.labels)
                           if '/g1/' not in name and i not in self.target.bodies]
        self.max_prop_displacement_m = 0.
        self.checkpoints = StageCheckpoints(self, self.out_dir/'checkpoints',
                                            repair=self.parameters.get('live_stage_repair', False))
        try:
            phases = [('idle',self.idle),('dock',self.dock),('open',self.prepare_hand),
                    ('stage_arm',self.stage_arm),('orient',self.orient),
                    ('approach',self.approach),('close',self.close_grasp),('pickup',self.lift_source),
                    ('carry',self.carry),('above_table',self.above_table),('lower',self.lower),
                    ('release',self.release),('arms',self.return_arms)]
            if not self.parameters.get('placement_hover', True):
                phases = [(name, operation) for name, operation in phases if name != 'above_table']
            if not self.parameters.get('return_arms_to_sides', True):
                phases = [(name, operation) for name, operation in phases if name != 'arms']
            if self.concurrent_pickup:
                phases = [(name, operation) for name, operation in phases if name != 'pickup']
            if hasattr(self, 'resume_record'):
                after = self.parameters['resume_after_stage']
                index = [name for name, _ in phases].index(after)
                phases = phases[index+1:]
                # Refresh measured native contacts before resumed stage predicates.
                self.capture_hold()
                self.control_period(1)
            for name, operation in phases:
                self.checkpoints.run(name, operation, self.records,
                    initial_settings=self.parameters.get('stage_parameters', {}).get(name))
        finally:
            write_json(self.out_dir/'transfer_record.json', dict(stages=self.records, trace=self.trace,
                       timing=dict(elapsed_s=self.scene.sim_time_s,
                           target_s=self.parameters.get('target_duration_s')),
                       max_other_prop_displacement_m=self.max_prop_displacement_m))

    def control_period(self, n=1):
        for _ in range(n):
            arm_path = getattr(self, 'arm_path', None)
            if arm_path is not None:
                elapsed = self.scene.sim_time_s-self.walking_lift_start_s
                self.stage = 'lift_while_walking' if elapsed < arm_path.plan.duration_s else 'carry_raise'
                held = self.robot.held_command()
                q, dq, tracking = arm_path.sample(elapsed, self.robot.obs['floating_base_pose'],
                    measured_joints(self), *held['upper_body'])
                self.robot.command(mode=held['mode'], movement=held['movement'], speed=held['speed'],
                                   height=held['height'], upper_body=q, upper_body_velocity=dq)
                if self.parameters.get('record_hand_targets', False) and tracking is not None:
                    self.records.setdefault('walking_lift_tracking', []).append(dict(
                        time_s=self.scene.sim_time_s, elapsed_s=elapsed, tracking=tracking))
            hold = getattr(self, 'pose_hold', None)
            if hold is not None:
                carry = self.carry_reference
                if carry is not None:
                    root = self.robot.pelvis_pose()[0]
                    yaw = Rotation.from_euler('z', self.robot.yaw()).as_matrix()
                    p = self.carry_hand_target(root, yaw)
                    hold.retarget('right', p, yaw@carry['rotation'])
                held = self.robot.held_command()
                if held.get('upper_body') is not None:
                    q, dq, tracking = hold.correct(self.robot.obs['floating_base_pose'], measured_joints(self),
                                            *held['upper_body'])
                    self.robot.command(mode=held['mode'], movement=held['movement'], speed=held['speed'],
                                       height=held['height'], upper_body=q, upper_body_velocity=dq)
                    if self.parameters.get('record_hand_targets', False):
                        hand = hold.hands['right']
                        actual_p, actual_r = _measured_hand(self, 'right')
                        self.records.setdefault('hand_control_trace', []).append(dict(
                            time_s=self.scene.sim_time_s, stage=self.stage,
                            target_hand_world_xyz_xyzw=pose7(hand['position'], hand['rotation']),
                            measured_hand_world_xyz_xyzw=pose7(actual_p, actual_r),
                            control_point_h=hand['point'].copy(),
                            filtered_error=hand['filtered_error'].copy(),
                            residual_bias_rad=hand['bias'].copy(), tracking=tracking))
            super().control_period(1)

    def carry_hand_target(self, root, yaw):
        """Tuck after source clearance, then extend/raise only near the desk.

        Project onto the same sampled route as the walker; summing pelvis
        displacement counts gait sway as travel and raises the hand too soon.
        """
        carry = self.carry_reference
        nearest = int(np.linalg.norm(carry['path']-root[:2], axis=1).argmin())
        carry['progress'] = max(carry['progress'], float(carry['arc'][nearest]))
        fraction = carry['progress']/carry['arc'][-1]
        start, end = (self.parameters['carry_raise_start_fraction'],
                      self.parameters['carry_raise_end_fraction'])
        u = np.clip((fraction-start)/(end-start), 0., 1.)
        rise = u**3*(10.-15.*u+6.*u*u)
        v = np.clip(carry['progress']/self.parameters['carry_tuck_distance_m'], 0., 1.)
        tuck = v**3*(10.-15.*v+6.*v*v)
        low_z = carry['start_hand_z']+tuck*(self.parameters['carry_low_bottom_z_m']-carry['start_bottom_z'])
        high_z = carry['start_hand_z']+self.parameters['carry_bottom_z_m']-carry['start_bottom_z']
        p = root+yaw@carry['offset']
        p[2] = low_z+rise*(high_z-low_z)
        forward = ((1.-rise)*(-tuck*self.parameters['carry_tuck_back_m'])
                   +rise*self.parameters['carry_raise_forward_m'])
        p += yaw[:, 0]*forward
        return p

    def on_period(self):
        if not hasattr(self, 'start_poses'):
            return
        poses = np.asarray(self.scene.body_q())
        if self.static_ids:
            self.max_prop_displacement_m = max(self.max_prop_displacement_m,
                float(np.linalg.norm(poses[self.static_ids,:3]-self.start_poses[self.static_ids,:3],axis=1).max()))
        if hasattr(self, 'target'):
            self.destination_support_periods = (getattr(self, 'destination_support_periods', 0)+1
                if self.supported('basket_table') else 0)
            loads, basket_contacts = [], []
            for i, pair in enumerate(self.contacts.pairs):
                if pair.body_a in self.target.bodies or pair.body_b in self.target.bodies:
                    force = self.contacts.spatial_forces_native[i]
                    if any(v != 0. for v in force):
                        basket_contacts.append(dict(
                            body_a=self.scene.labels[pair.body_a] if pair.body_a >= 0 else 'world',
                            body_b=self.scene.labels[pair.body_b] if pair.body_b >= 0 else 'world',
                            shape_a=self.scene.model.shape_label[pair.shape_a],
                            shape_b=self.scene.model.shape_label[pair.shape_b], force_native=force))
                mine, other = ((pair.body_a, pair.body_b) if pair.body_b in self.target.bodies
                               else (pair.body_b, pair.body_a))
                if other not in self.target.bodies or mine < 0 or '/g1/right_hand_' not in self.scene.labels[mine]:
                    continue
                force = self.contacts.spatial_forces_native[i]
                if any(v != 0. for v in force[:3]):
                    loads.append(dict(hand_body=self.scene.labels[mine],
                        shape_a=self.scene.model.shape_label[pair.shape_a],
                        shape_b=self.scene.model.shape_label[pair.shape_b],
                        force_native=force,
                        point_a_local_m=self.contacts.points_a_local_m[i],
                        point_b_local_m=self.contacts.points_b_local_m[i]))
            self.independent_support_periods = (getattr(self, 'independent_support_periods', 0)+1
                if self.supported('basket_table') and not loads else 0)
            self.trace.append(dict(time_s=self.scene.sim_time_s, stage=self.stage,
                basket_position_m=poses[self.target.bodies[0],:3],
                basket_pose_world_xyz_xyzw=poses[self.target.bodies[0]].copy(),
                right_hand_pose_world_xyz_xyzw=poses[self.right_hand_body].copy(),
                handle_contacts=self.target.contacts('right'),
                whole_handle_contacts=self.handle_load(),
                loaded_right_hand_pairs=loads, basket_contact_pairs=basket_contacts,
                source_supported=self.supported('basket_source_table'), destination_supported=self.supported('basket_table')))
            if getattr(self, 'pending_pickup', None) is not None:
                self.sample_walking_pickup()
            if self.stage in ('unhook_open_hand', 'withdraw_right_hand'):
                self.check_release_contact(self.supported('basket_table'), bool(loads))

    def run_reward(self):
        placed = getattr(self, 'records', {}).get('placed', {})
        contacts = placed.get('loaded_hand_contacts', {})
        released = bool(placed) and not (contacts.get('thumb') or contacts.get('fingers') or contacts.get('palm'))
        arm_checks = []
        if self.parameters.get('return_arms_to_sides', True):
            arm_checks.append(self.reward.custom('arms_at_sides',
                bool(getattr(self, 'records', {}).get('arms_at_sides')) and
                all(value['below_elbow'] for value in self.records['arms_at_sides'].values())))
        else:
            withdrawal = getattr(self, 'records', {}).get('withdraw_right_hand', {})
            arm_checks.append(self.reward.custom('hand_withdrawn',
                withdrawal.get('backward_progress_m', 0.) > 0.))
        return self.reward.check([
            self.reward.custom('destination_supported', placed.get('supported', False)),
            self.reward.custom('right_hand_released', released),
            *arm_checks,
            *([self.reward.custom('within_requested_duration', self.scene.sim_time_s <= self.parameters['target_duration_s'])]
              if self.parameters.get('target_duration_s') and not hasattr(self, 'resume_record') else []),
            self.reward.custom('other_props_unmoved', getattr(self, 'max_prop_displacement_m', 0.) == 0.),
            self.reward.standing()])
