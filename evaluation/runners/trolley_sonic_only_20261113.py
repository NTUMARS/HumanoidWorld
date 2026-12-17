"""Strict SONIC trolley prototype. Plans enter the canonical SONIC encoder only.

Static planning overrides remove all hybrid motor calls. No motor method is silently ignored.
"""
import time
import numpy as np
from scipy.spatial.transform import Rotation
from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY, wrap_angle
from humanoid_newton.env.task_env import TaskEnv, ExpertFailure
from humanoid_newton.expert.hands import hands_open, OPEN_TOLERANCE_RAD
from humanoid_newton.expert.locomotion import walk_to
from humanoid_newton.expert.grasp import opposed
from humanoid_newton.expert.hand_frames import OPEN_THUMB_OPPOSED, hand_mesh_hulls
from humanoid_newton.expert.reach import measured_joints
from humanoid_newton.expert.trolley_arms import TrolleyArms
from humanoid_newton.expert.trolley import TrolleyPushController
from humanoid_newton.tasks.trolley_push import trolley_push
from humanoid_newton.runtime.project_catalog import asset_metadata

class SonicTrolleyController(TrolleyPushController):
    def _freeze_contact_bias(self):
        # An open hand's first touch must not terminate the measured approach.
        if self.stage not in ('orient_open_hands','open_pregrasp','reach_handle','verify_open_enclosure'):
            return super()._freeze_contact_bias()

    def _push_effort(self, targets):
        """Steer the planned hand geometry; never request motor force."""
        self.push_force_reference = 0.
        if self.steering is None:
            return
        cfg = self.config['expert']
        dt = CONTROL_STEPS*self.scene.dt_s
        pose = np.asarray(self.scene.body_q()[self._frame])
        forward = Rotation.from_quat(pose[3:]).apply([1.,0.,0.])
        heading = np.arctan2(np.cross(self._forward,forward)[2],self._forward[:2]@forward[:2])
        lateral = float((pose[:3]-self.initial_position)@np.r_[-self._forward[1],self._forward[0],0.])
        alpha = -np.expm1(-dt/cfg['steering_filter_s'])
        desired = -np.arctan2(lateral,cfg['steering_lookahead_m']) if self.stage=='push' else 0.
        self.steering['desired'] += alpha*wrap_angle(desired-self.steering['desired'])
        self.steering['heading'] = heading
        self.steering_evidence = dict(heading_rad=float(heading),lateral_m=lateral,
            desired_heading_rad=float(self.steering['desired']),control='SONIC input geometry')

    def _ready_arms(self, distance):
        """Keep the configured walking arms, then prepare smoothly near the cart."""
        cfg = self.config['expert']
        native_walk = cfg.get('native_empty_hand_walk', False)
        if self.ready_start_time is None:
            if distance > cfg['arm_ready_distance_m']:
                return None if native_walk else self.env.start_upper_body()
            start = np.asarray(self.robot.obs['body_q'], float).copy()
            goal = start.copy()
            for (name, value) in zip(UPPER_BODY, self.env.start_upper_body()):
                if not name.startswith('waist_'):
                    goal[self.robot.names.index(name)] = value
            for axis in ('pitch', 'roll'):
                name = f'waist_{axis}_joint'
                goal[self.robot.names.index(name)] = cfg.get(f'interaction_waist_{axis}_rad', start[self.robot.names.index(name)])
            for (side, sign) in (('left', 1.0), ('right', -1.0)):
                for (joint, value) in cfg.get('arm_ready_posture', {}).items():
                    mirrored = joint in ('shoulder_roll', 'shoulder_yaw', 'wrist_roll', 'wrist_yaw')
                    goal[self.robot.names.index(f'{side}_{joint}_joint')] = value * (sign if mirrored else 1.0)
            self.ready_path_framed = self._ready_path_visible(start, goal)
            self.ready_start_time = self.scene.sim_time_s
            (self.ready_start, self.ready_goal) = (start, goal)
        self.stage = 'approach_ready'
        u = float(np.clip((self.scene.sim_time_s - self.ready_start_time) / cfg['arm_ready_s'], 0.0, 1.0))
        a = float(np.clip(u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u), 0.0, 1.0))
        return self.ready_start + a * (self.ready_goal - self.ready_start)

    def _release(self):
        """Unload, open, then withdraw the measured hands through their web opening."""
        cfg = self.config['expert']
        dt = CONTROL_STEPS * self.scene.dt_s
        self.release_evidence = dict(start_time_s=self.scene.sim_time_s, start_quality=self.quality_summary(), events=[])
        self.stage = 'release_unload'
        n = max(1, round(cfg['release_unload_s'] / dt))
        for i in range(1, n + 1):
            u = i / n
            self.arm_force_scale = 1.0 - u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)
            self.contact_bias_scale = self.arm_force_scale
            self.robot.command(mode=0, upper_body=self._solve())
            self.control_period(1)
        self.velocity_push_active = False
        self.push_force_reference = 0.0
        measured_j = measured_joints(self)
        self.arms.kin.set(self.robot.obs['floating_base_pose'], measured_j)
        self.release_hand_poses = {s: self.arms.kin.hand_pose(s) for s in self.sides}
        self.release_directions = {s: r @ self.arms.frames[s].approach_h for (s, (_, r)) in self.release_hand_poses.items()}
        self.release_wrist_reference = {f'{s}_wrist_{axis}_joint': measured_j[f'{s}_wrist_{axis}_joint'] for s in self.sides for axis in ('pitch', 'yaw')}
        self.release_seed = {}
        self.release_evidence['measured_hand_reference'] = {s: dict(position_world_m=p.tolist(), rotation_world=r.tolist(), opening_direction_world=self.release_directions[s].tolist()) for (s, (p, r)) in self.release_hand_poses.items()}
        start_reference = np.array(self.robot.obs['body_q'], float)
        for (name, value) in zip(UPPER_BODY, self.robot.held_command()['upper_body'][0]):
            start_reference[self.robot.names.index(name)] = value
        self.stage = 'release_open'
        self.release_evidence['events'].append(dict(event='first_open_command', time_s=self.scene.sim_time_s, quality=self.quality_summary()))
        starts = self.robot.hand_cmd()
        n = max(1, round(cfg['release_open_s'] / dt))
        for i in range(1, n + 1):
            u = i / n
            a = u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)
            self.robot.set_hands(**{s: starts[s] + a * (OPEN_THUMB_OPPOSED - starts[s]) for s in self.sides})
            goal = self._release_solve(0.0)
            self.robot.command(mode=0, upper_body=start_reference + a * (goal - start_reference))
            self.control_period(1)
        for _ in range(max(1, round(cfg['release_open_timeout_s'] / dt))):
            measured = self.robot.hand_q_rad()
            if all((np.max(np.abs(measured[s][1:])) <= OPEN_TOLERANCE_RAD for s in self.sides)):
                break
            self._release_hold(dt)
        else:
            raise ExpertFailure('Handle release: fingers did not physically open')
        self.release_evidence['events'].append(dict(event='measured_fingers_open', time_s=self.scene.sim_time_s, quality=self.quality_summary(), hand_q_rad={s: q.tolist() for (s, q) in measured.items()}))
        self.stage = 'release_withdraw'
        n = max(1, round(cfg['release_withdraw_s'] / dt))
        for i in range(1, n + 1):
            u = i / n
            retreat = u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u) * self.geometry['handle_radius_m']
            self.robot.command(mode=0, upper_body=self._release_solve(retreat))
            self.control_period(1)
        self.stage = 'released'
        self._release_hold(cfg['release_final_stand_s'], retreat_m=self.geometry['handle_radius_m'])
        self.object_hand_interaction_active = False
        self.release_evidence['events'].append(dict(event='open_withdrawn_hands', time_s=self.scene.sim_time_s, quality=self.quality_summary()))

    def play_expert(self):
        cfg = self.config['expert']
        asset = self.asset
        self.geometry = asset['geometry']
        self.asset_physics = asset['physics']
        self.sides = tuple(cfg.get('hands', ('left', 'right')))
        self.velocity_push_active = False
        self.arm_force_scale = 1.0
        self.contact_bias_scale = 1.0
        self.filtered_cart_speed = 0.0
        self.steering = None
        self.steering_evidence = None
        self.stop_guidance_start = self.stop_guidance_forward = None
        self.pose_guidance_evidence = None
        self.docking_evidence = None
        if cfg.get('steering_heading_time_constant_s'):
            model = self.scene.model
            bodies = [i for (i, label) in enumerate(self.scene.labels) if '/objects/trolley/' in label]
            self.steering = dict(bodies=bodies, mass=model.body_mass.numpy()[bodies], com=model.body_com.numpy()[bodies], inertia=model.body_inertia.numpy()[bodies], heading=None, rate=0.0, desired=0.0)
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
        (targets, axis) = self._targets()
        handle = np.mean(list(targets.values()), axis=0)
        dock = handle[:2] - cfg['dock_behind_handle_m'] * self._forward[:2]
        dock += cfg.get('stance_lateral_offset_m', 0.0) * axis[:2]
        native_walk = cfg.get('native_empty_hand_walk', False)
        docking = walk_to(self.env, dock, np.degrees(np.arctan2(self._forward[1], self._forward[0])), cfg['speed_mps'], radius_m=cfg['approach_radius_m'], yaw_tol_deg=5.0, max_walks=cfg.get('approach_max_walks', 3), slowdown_per_s=None, final_turn=False, settle_s=cfg['approach_settle_s'], coast_m=cfg.get('approach_coast_m'), straight_segment=cfg.get('approach_straight_segment', False), face_travel=cfg.get('approach_face_travel', True), arm=self._ready_arms, arm_during_settle=True, mode=cfg.get('approach_locomotion_mode', 1), face_goal_within_m=cfg['approach_face_goal_within_m'])
        self.docking_evidence = docking
        if docking['distance_m'] > cfg['approach_radius_m']:
            self.env.notices.append(f"Using measured stopped stance for grasp ({docking['distance_m']:.3f} m from nominal dock)")
        if self.ready_start_time is None:
            self.env.notices.append('Walking ready-arm handoff was unavailable; preparing at the stopped stance')
            self._ready_arms(0.0)
        while self.scene.sim_time_s - self.ready_start_time < cfg['arm_ready_s']:
            self.robot.command(mode=0, upper_body=self._ready_arms(0.0))
            self.control_period(1)
        joints = measured_joints(self)
        self.waist_reference = {name: joints[name] for name in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')}
        self.waist_reference['waist_pitch_joint'] = cfg.get('interaction_waist_pitch_rad', self.waist_reference['waist_pitch_joint'])
        self.waist_reference['waist_roll_joint'] = cfg.get('interaction_waist_roll_rad', self.waist_reference['waist_roll_joint'])
        if cfg.get('align_waist_to_trolley', False):
            torso = np.asarray(self.scene.body_q()[self.scene.body_index('g1/torso_link')])
            torso_forward = Rotation.from_quat(torso[3:]).apply([1.0, 0.0, 0.0])
            self.waist_reference['waist_yaw_joint'] += wrap_angle(np.arctan2(self._forward[1], self._forward[0]) - np.arctan2(torso_forward[1], torso_forward[0]))
        self.stage = 'prepare_stance'
        row = np.array(self.robot.obs['body_q'], float)
        for (name, value) in self.waist_reference.items():
            row[self.robot.names.index(name)] = value
        self._relax_free_arm(row)
        self._blend(row, cfg['stance_settle_s'])
        self.stage = 'orient_open_hands'
        self.object_hand_interaction_active = True
        self.robot.set_hands(**{s: OPEN_THUMB_OPPOSED for s in self.sides})
        self._blend(self._solve(cfg['pregrasp_retreat_m'], restart=True), cfg['pregrasp_s'])
        self.stage = 'open_pregrasp'
        self._hold(cfg['pregrasp_settle_s'], retreat=cfg['pregrasp_retreat_m'])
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
        self.arms.kin.set(self.robot.obs['floating_base_pose'], measured_joints(self))
        pose = np.array(self.scene.body_q()[self._frame])
        rotation = Rotation.from_quat(pose[3:]).as_matrix()
        center = pose[:3] + rotation @ np.asarray(self.geometry['handle_center_m'])
        commands = {}
        self.closure_evidence = {}
        for side in self.sides:
            (p, r) = self.arms.kin.hand_pose(side)
            (commands[side], self.closure_evidence[side]) = self.arms.tangent_closure(side, p, r, center, rotation, preload=cfg['closure_preload_fraction'])
        n = max(1, round(cfg['closure_s'] / (CONTROL_STEPS * self.scene.dt_s)))
        for i in range(1, n + 1):
            u = i / n
            a = u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)
            self.robot.set_hands(**{s: OPEN_THUMB_OPPOSED + a * (c - OPEN_THUMB_OPPOSED) for (s, c) in commands.items()})
            self.robot.command(mode=0, upper_body=self._solve())
            self.control_period(1)
        if cfg.get('complete_power_grasp', False):
            starts = self.robot.hand_cmd()
            power = np.asarray(cfg['closure_command'], float)
            n = max(1, round(cfg['grip_finish_s'] / (CONTROL_STEPS * self.scene.dt_s)))
            for i in range(1, n + 1):
                u = i / n
                a = u ** 3 * (10.0 - 15.0 * u + 6.0 * u * u)
                commands = {s: starts[s] + a * (power - starts[s]) for s in self.sides}
                self.robot.set_hands(**commands)
                self.robot.command(mode=0, upper_body=self._solve())
                self.control_period(1)
            self.closure_evidence['power_grasp_command'] = power.tolist()
        self._hold(cfg['closure_settle_s'])
        trolley_bodies = [i for (i, label) in enumerate(self.scene.labels) if '/objects/trolley/' in label]
        contacts = {s: self._loaded_contacts(s, trolley_bodies) for s in self.sides}
        channels = {'pinky': 0, 'ring': 1, 'middle': 2, 'index': 3, 'thumb': 4}
        while not all((opposed(c) for c in contacts.values())):
            changed = False
            for side in self.sides:
                loaded = set(contacts[side]['fingers']) | ({'thumb'} if contacts[side]['thumb'] else set())
                for (digit, channel) in channels.items():
                    if digit not in loaded:
                        value = max(float(cfg['closure_command'][channel]), commands[side][channel] - cfg['contact_closure_step'])
                        changed |= value != commands[side][channel]
                        commands[side][channel] = value
            self.robot.set_hands(**commands)
            self._hold(cfg['contact_closure_step_s'])
            contacts = {s: self._loaded_contacts(s, trolley_bodies) for s in self.sides}
            if not changed:
                break
        self.closure_evidence['physical_contact_commands'] = {s: c.tolist() for (s, c) in commands.items()}
        self.closure_evidence['confirmed_contacts'] = contacts
        if not all((opposed(c) for c in contacts.values())):
            raise ExpertFailure(f'Handle wrap lacks opposed loaded contacts: {contacts}')
        retained = self._enclosure()
        if not all(retained.values()):
            raise ExpertFailure(f'Measured handle enclosure lost during stopped closure: {retained}')
        self.close_reference = None
        (actual_targets, _) = self._targets()
        self._capture_grasp(actual_targets)
        self.stage = 'push'
        self.velocity_push_active = True
        while True:
            quality = self.quality_summary()
            if quality['forward_displacement_m'] >= self.push_distance_m:
                break
            self._walk_push()
            self.control_period(1)
        self.stage = 'stop'
        self._hold(cfg['final_stand_s'])
        self._release()

class SonicTrolleyTask(trolley_push):
    def __init__(self, config, run=None):
        super().__init__(config, {**(run or {}), 'arm_control':'sonic'})
        self.audit_steps = 0

    def assert_native(self):
        if self.robot is not None:
            for name in ('arm_override','stance_override','swing_clearance'):
                if getattr(self.robot,name,None) is not None:
                    raise RuntimeError('Forbidden motor bypass: '+name)

    def control_period(self, n=1):
        self.assert_native()
        scene,robot=self.scene,self.robot
        for _ in range(n):
            if scene.sim_time_s>150.:
                raise ExpertFailure('Native SONIC expert exceeded 150 simulation seconds')
            started=time.perf_counter()
            robot.begin_period()
            if self.read_contact_impulses:scene.begin_contact_period()
            for _ in range(CONTROL_STEPS):
                robot.apply_controls()
                # Latch the first actually applied token before recording frame zero.
                if self._recording and self._frame_index<0:self._emit_frame()
                scene.step()
                robot.observe()
                if self._recording and scene.physics_step==self._next_frame_step:self._emit_frame()
            if self.read_contacts:self.contacts=scene.read_contacts(robot.lockstep_step)
            if self.read_contact_impulses:
                self.contact_impulses=scene.read_contact_impulses(robot.lockstep_step)
                if self.contact_impulses is not None:
                    self.contact_impulses['period_end_sim_time_s']=scene.sim_time_s
                    self.contact_impulses['period_start_sim_time_s']=scene.sim_time_s-self.contact_impulses['duration_s']
            self.timing['periods']+=1
            self.timing['period_s']+=time.perf_counter()-started
            self._check_period()

    def reset(self, seed, levels=()):
        self._initial = None
        self.trolley_motion = None
        if self.config['expert'].get('alignment_placement'):
            from humanoid_newton.runtime.fixed_object_placement import resolve_fixed_alignment
            resolved_config = resolve_fixed_alignment(self.config, seed, levels)
            old = self.config['expert'].get('resolved_alignment_placement')
            new = resolved_config['expert']['resolved_alignment_placement']
            if self.scene is not None and old != new:
                self.close()
                self._episodes = 0
            self.config = resolved_config
        reset_obs = TaskEnv.reset(self, seed, levels)
        cfg = self.config['expert']
        self._frame = self.scene.body_index('objects/trolley/Frame')
        self._initial = np.array(self.scene.body_q(), float)
        self._forward = Rotation.from_quat(self._initial[self._frame, 3:]).apply([1.0, 0.0, 0.0])
        self._alignment_body = self.scene.body_index('objects/' + cfg['alignment_reference'])
        self._alignment_position = self._initial[self._alignment_body, :3].copy()
        self._goal_distance_m = float((self._alignment_position - self._initial[self._frame, :3]) @ self._forward)
        self._alignment_reference_contact = False
        self._previous = self._initial[self._frame, :3].copy()
        self._prop_displacement = {}
        self._prop_rotation = {}
        self._interaction_joint_bounds = {}
        self._nonhand_contacts = set()
        self._speed = 0.0
        self._forward_speed = 0.0
        self._max_wrist = 0.0
        self._pushed_by_hands = False
        self._active_hands_pushed = False
        self._bad_contact = False
        self._release_samples = []
        return dict(self.get_obs(), randomization=reset_obs['randomization'])

    def play_expert(self):
        instance = next((i for i in self.config['layout']['add_instances'] if i['name'] == 'trolley'))
        self.trolley_motion = SonicTrolleyController(self, frame_body=self._frame, initial_pose=self._initial[self._frame], asset=asset_metadata(instance['asset_id']), measure_cart=self.quality_summary, goal_distance_m=self._goal_distance_m)
        self.trolley_motion.play_expert()
