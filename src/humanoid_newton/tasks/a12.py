"""A12: carry a free rigid parcel through the open bedroom door of scan 081."""
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import CONTROL_STEPS, UPPER_BODY, heading_vector, inspire_to_sim, world_to_planner
from humanoid_newton.env.scene import quat_xyzw_to_wxyz, quat_wxyz_to_xyzw
from humanoid_newton.env.task_env import (
    ExpertFailure, TaskEnv,
)
from humanoid_newton.expert.hand_frames import FINGERS
from humanoid_newton.expert.reach import collision_boxes, collision_shapes
from humanoid_newton.runtime.project_catalog import asset_manifest


SIDES = ('left', 'right')
CARRY_ARM_LINKS = ('shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_yaw')
CARRY_ARM_FIELDS = ('shoulder_drop_m', 'forearm_rise_m', 'wrist_rise_m', 'forearm_pitch_deg')


def carry_arm_measurements(positions, indices):
    """Measure each arm with gravity as up. Positive rises put the wrist above the elbow."""
    shoulder, elbow, wrist_roll, wrist = np.moveaxis(positions[..., indices, :3], -2, 0)
    forearm = wrist - elbow
    pitch = np.degrees(np.arctan2(forearm[..., 2], np.linalg.norm(forearm[..., :2], axis=-1)))
    return np.stack((shoulder[..., 2] - elbow[..., 2], wrist_roll[..., 2] - elbow[..., 2],
                     forearm[..., 2], pitch), axis=-1)


class a12(TaskEnv):
    read_contacts = True
    contacts_per_tick = True

    def _settle_episode(self, start_yaw, resolved):
        self.prepare_episode_state()
        self.robot.reseed(seed_measured_hands=True, standing_upper_body=self.start_upper_body())
        self.robot.set_hands(*self.start_hand_commands())
        return self._settle_stable_start(self.config['episode']['stable_start_s'], resolved)

    def _settle_stable_start(self, stable_s, resolved):
        raise RuntimeError('A12 requires a recorded start via the evaluation suite')

    def reset(self, seed, levels=()):
        if self.robot is not None:
            self.robot.initial_commands_locked = False
        self.carry_trim = None
        return super().reset(seed, levels)

    def _prepare_reset(self, start_yaw):
        # Restore the new episode directly. The default reset opens the hands and turns in the old layout.
        pass

    def start_upper_body(self):
        posture = self.config['expert']['standing_arm_drive']
        return np.array([posture.get(name, 0.) for name in UPPER_BODY])

    def start_hand_commands(self):
        commands = self.config['expert']['hand_command']
        return commands['left'], commands['right']

    def prepare_episode_state(self):
        scene, spec = self.scene, self.config['expert']
        self.robot.track_arm_positions = True
        self.carry_target = np.asarray([spec['carry_posture'].get(name, 0.) for name in UPPER_BODY])
        self.robot.fixed_planner_upper_body = self.carry_target
        q = scene.host('joint_q').copy()
        for name, angle in spec['carry_seed_posture'].items():
            q[scene.joint_q_index(f'g1/{name}')] = angle
        for side, command in spec['hand_seed'].items():
            for name, angle in zip(self.robot.view.groups[f'{side}_hand'], inspire_to_sim(command), strict=True):
                q[scene.joint_q_index(f'g1/{name}')] = angle
        model = self.robot.view.source
        for kind, follower, leader, parameters in zip(model.eq_type, model.eq_obj1id, model.eq_obj2id,
                                                       model.eq_data, strict=True):
            if kind != mujoco.mjtEq.mjEQ_JOINT or leader < 0 or '_hand_' not in model.joint(follower).name:
                continue
            source = scene.joint_q_index(f'g1/{model.joint(leader).name}')
            target = scene.joint_q_index(f'g1/{model.joint(follower).name}')
            q[target] = np.polynomial.polynomial.polyval(q[source], parameters[:5])
        scene.write_joint_state(q)

        position, quat = scene.body_pose('g1/pelvis')
        pelvis = Rotation.from_quat(quat_wxyz_to_xyzw(quat))
        orientation = pelvis * Rotation.from_euler('xyz', spec['parcel_rpy_in_pelvis_deg'], degrees=True)
        scene.set_free_body_pose('parcel', position + pelvis.apply(spec['parcel_origin_in_pelvis_m']),
                                 quat_xyzw_to_wxyz(orientation.as_quat()))
        self.parcel = scene.body_index('parcel')
        self.robot_bodies = {index for index, label in enumerate(scene.labels) if '/g1/' in label}
        self.feet = {index for index in self.robot_bodies if scene.labels[index].endswith('_ankle_roll_link')}
        self.hand_bodies = {
            index: (side, next((digit for digit in ('thumb', *FINGERS) if f'_hand_{digit}' in scene.labels[index]),
                               'palm'))
            for side in SIDES for index in self.robot_bodies
            if f'/{side}_hand_' in scene.labels[index]
        }
        item = next(instance for instance in scene.definition['instances'] if instance['name'] == 'parcel')
        size = np.asarray(asset_manifest(item['asset_id'])['geometry']['size_m'])
        self.parcel_half = size / 2.
        self.parcel_center = np.array([0., 0., self.parcel_half[2]])
        self.room = Rotation.from_euler('z', self.config['success']['room_yaw_deg'], degrees=True)
        self.arm_indices = np.array([[scene.body_index(f'g1/{side}_{part}_link') for part in CARRY_ARM_LINKS]
                                     for side in SIDES])
        self.arm_audit = {}
        self.ground = scene.definition['robot_initial_pose']['ground_height_m']
        self.period_reading = {}
        self.first_scene_contact = None
        self.first_scene_contact_detail = {}
        self.carry_shapes = collision_shapes(scene.model, robot_prefix=None,
                                            include_bodies=self.robot_bodies | {self.parcel})
        self.finger_shapes = collision_shapes(
            scene.model, robot_prefix=None,
            include_bodies={index for index, (_, digit) in self.hand_bodies.items() if digit in FINGERS})
        self.first_dropped = None
        self.first_grip_loss = None
        self.corner_progress_m = -np.inf
        self.crossed = False
        self.crossing_velocity_room_y = 0.
    def _measure(self, poses):
        scene, contacts = self.scene, self.contacts
        positions = poses[:, :3]
        hands, obstacles, feet = set(), {}, set()
        thumbs_above = set()
        fingers_below = {side: set() for side in SIDES}
        contact_rows = () if contacts is None else zip(
            contacts.pairs, contacts.points_a_local_m, contacts.points_b_local_m, strict=True)
        for pair, point_a, point_b in contact_rows:
            for body, other, shape, point, own_point in ((pair.body_a, pair.body_b, pair.shape_b, point_b, point_a),
                                                         (pair.body_b, pair.body_a, pair.shape_a, point_a, point_b)):
                if body == self.parcel and other in self.hand_bodies:
                    side, digit = self.hand_bodies[other]
                    hands.add(side)
                    # Contact points are in the carton body frame. The inward-curled fingers may touch an edge
                    # while still reaching the lower face, so use their distance to that face directly.
                    thickness = self.parcel_half[1]
                    if digit == 'thumb' and abs(own_point[1] - thickness) <= .003:
                        thumbs_above.add(side)
                    elif digit in FINGERS and abs(own_point[1] + thickness) <= .003:
                        fingers_below[side].add(digit)
                if other != -1:
                    continue
                if body in self.feet and point[2] < self.ground + .08:
                    feet.add(scene.labels[body].rsplit('/', 1)[-1])
                elif body == self.parcel or body in self.robot_bodies:
                    label = scene.model.shape_label[shape]
                    obstacles[label] = dict(body=scene.labels[body].rsplit('/', 1)[-1],
                                            point_room_m=self.room.inv().apply(point).tolist())

        room_positions = self.room.inv().apply(positions)
        pelvis = room_positions[scene.robot_root]
        rotation = Rotation.from_quat(poses[self.parcel, 3:])
        carton_height = positions[self.parcel, 2] + rotation.apply(self.parcel_center)[2]
        carton_top = carton_height + abs(rotation.as_matrix()[2]) @ self.parcel_half
        arm_y = room_positions[self.arm_indices, 1]
        carton_y = self.room.inv().as_matrix()[1] @ rotation.as_matrix()
        carton_center_y = room_positions[self.parcel, 1] + carton_y @ self.parcel_center
        carton_radius_y = abs(carton_y) @ self.parcel_half
        carry_center_y = .5 * (min(arm_y.min(), carton_center_y - carton_radius_y)
                               + max(arm_y.max(), carton_center_y + carton_radius_y))
        opposed_hands = [side for side in SIDES if side in thumbs_above and fingers_below[side]]
        return {
            'pelvis_room_m': pelvis.tolist(),
            'carry_center_room_y_m': float(carry_center_y),
            'parcel_room_m': room_positions[self.parcel].tolist(),
            'parcel_top_z_m': float(carton_top),
            'hands_in_contact': sorted(hands),
            'thumbs_on_top': sorted(thumbs_above),
            'fingers_underneath': {side: sorted(fingers) for side, fingers in fingers_below.items()},
            'opposed_hands': opposed_hands,
            'arm_posture': {side: dict(zip(CARRY_ARM_FIELDS, measurements.tolist(), strict=True))
                            for side, measurements in zip(
                                SIDES, carry_arm_measurements(positions, self.arm_indices), strict=True)},
            'feet_on_floor': sorted(feet),
            'scene_contact_shapes': sorted(obstacles),
            'scene_contacts': obstacles,
        }

    def on_contact_tick(self):
        poses = self.scene.body_q()
        self.period_reading = reading = self._measure(poses)
        now = self.scene.sim_time_s
        self._audit_arm_posture(reading['arm_posture'], now)
        if getattr(self, 'scene_impact', None) is not None:
            self.scene_impact.observe(self)
        if not reading['hands_in_contact'] and self.first_dropped is None:
            # The parcel can settle below the pelvis. A dropped box has fallen clear of the
            # supporting fingers themselves, as measured from their current collision envelopes.
            lowest = min(float(box.center[2] - np.abs(box.rotation[2]) @ box.half)
                         for box in collision_boxes(self.finger_shapes, self.scene.body_q()))
            if reading['parcel_top_z_m'] < lowest:
                self.first_dropped = now
        if (self.stage != 'establish_carry' and not reading['hands_in_contact']
                and self.first_grip_loss is None):
            self.first_grip_loss = now

    def _audit_arm_posture(self, posture, time_s):
        limit = self.config['success']['max_forearm_pitch_deg']
        stage = self.arm_audit.setdefault(self.stage, {})
        for side, row in posture.items():
            if side not in stage:
                stage[side] = dict(samples=0, violations=0, first_violation_s=None,
                                   min_wrist_rise_m=row['wrist_rise_m'],
                                   min_forearm_rise_m=row['forearm_rise_m'],
                                   min_shoulder_drop_m=row['shoulder_drop_m'],
                                   max_forearm_pitch_deg=row['forearm_pitch_deg'])
            audit = stage[side]
            audit['samples'] += 1
            for key in ('wrist_rise_m', 'forearm_rise_m', 'shoulder_drop_m'):
                audit[f'min_{key}'] = min(audit[f'min_{key}'], row[key])
            audit['max_forearm_pitch_deg'] = max(audit['max_forearm_pitch_deg'], row['forearm_pitch_deg'])
            if (min(row['wrist_rise_m'], row['forearm_rise_m']) < 0.
                    or row['shoulder_drop_m'] <= 0. or row['forearm_pitch_deg'] > limit):
                audit['violations'] += 1
                if audit['first_violation_s'] is None:
                    audit['first_violation_s'] = time_s

    def on_period(self):
        reading = self.period_reading
        dt = CONTROL_STEPS * self.scene.dt_s
        velocity = self.room.inv().apply(self.robot.base_velocity()[:3])[1]
        weight = dt / (dt + self.config['expert']['crossing_velocity_filter_s'])
        self.crossing_velocity_room_y += weight * (velocity - self.crossing_velocity_room_y)
        if self.stage in ('approach_doorway', 'face_bedroom'):
            spec = self.config['expert']
            radius = spec['turn_radius_m']
            cx, cy = self._corner_center()
            x, y = reading['pelvis_room_m'][:2]
            if self.stage == 'approach_doorway' and y <= cy + spec['turn_lookahead_m']:
                self.stage = 'face_bedroom'
            if self.stage == 'face_bedroom':
                # Project onto the incoming tangent and quarter-circle. Lateral sway between alternating
                # stances must not send the requested heading back around the bend.
                progress = cy - y if y > cy else radius * np.arctan2(cy - y, max(x - cx, 0.))
                self.corner_progress_m = max(self.corner_progress_m, progress)
                if x <= cx and y <= cy:
                    self.stage = 'cross_doorway'
        if self.stage == 'cross_doorway':
            jamb_x, _ = self.config['success']['jamb_center_room_m']
            if reading['pelvis_room_m'][0] < jamb_x:
                self.crossed = True
                self.stage = 'enter_bedroom'

        if self.first_dropped is not None:
            raise ExpertFailure(f'parcel fell out of the carry at {self.first_dropped:.3f} s')
        if self.first_scene_contact is not None:
            raise ExpertFailure(f'robot or parcel hit the scene at {self.first_scene_contact:.3f} s')

    def task_state(self):
        return getattr(self, 'period_reading', {})

    def _emit_frame(self):
        first = self._frame_index == -1
        super()._emit_frame()
        if first:
            self.robot.initial_commands_locked = False

    def step(self, action):
        if self._recording and self._frame_index == -1:
            self._emit_frame()
        return super().step(action)

    def frame_state(self):
        frame = dict(super().frame_state(), task=self.task_state())
        frame['applied_body_target'] = self.robot.applied_body_target
        command = self.robot.held_command()
        frame['planner_command'] = dict(mode=command['mode'], speed=command['speed'],
                                        movement=command['movement'].tolist(), facing_yaw=command['facing_yaw'],
                                        wire_movement=world_to_planner(command['movement'], self.robot.planner_yaw),
                                        wire_facing=world_to_planner(heading_vector(command['facing_yaw']),
                                                                     self.robot.planner_yaw))
        if self._frame_index == 0:
            frame['stable_start'] = self.ready_samples.copy()
            frame['start_order'] = dict(commands_locked=self.robot.initial_commands_locked,
                                        last_stable_step=self.ready_samples[-1]['step'],
                                        frame_zero_step=self.scene.physics_step)
        return frame

    def _corner_center(self):
        spec = self.config['expert']
        x, y = spec['turn_stance_room_x_y_m']
        radius = spec['turn_radius_m']
        return x - radius, y + radius

    def run_reward(self):
        scene, reward = self.scene, self.reward
        normal = self.room.apply([1., 0., 0.])
        # Project conservative boxes enclosing each active G1 and parcel collider onto the doorway normal.
        rear = max(float(normal @ box.center + np.abs(normal @ box.rotation) @ box.half)
                   for box in collision_boxes(self.carry_shapes, scene.body_q()))
        clearance = self.config['success']['bedroom_entry_x_m'] - rear
        return reward.check([
            reward.custom('fully_in_bedroom', self.crossed and clearance > 0., rear_clearance_m=clearance),
            reward.custom('parcel_retained', self.first_dropped is None and self.first_grip_loss is None
                          and self.period_reading.get('opposed_hands') == list(SIDES),
                          first_drop_s=self.first_dropped, first_grip_loss_s=self.first_grip_loss,
                          hands=self.period_reading.get('hands_in_contact'),
                          opposed_hands=self.period_reading.get('opposed_hands')),
            reward.custom('scene_force_within_limit', self.first_scene_contact is None,
                          **self.scene_impact.report()),
            reward.custom('carry_arm_posture', bool(self.arm_audit) and all(
                not side['violations'] for stage in self.arm_audit.values() for side in stage.values()),
                stages=self.arm_audit, max_forearm_pitch_deg=self.config['success']['max_forearm_pitch_deg']),
            reward.standing(min_pelvis_z_m=self.ground + .6),
        ])
