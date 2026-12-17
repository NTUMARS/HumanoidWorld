"""B10: one floor parcel onto a parked platform cart, with measured lift/support.

The native task owns its scene and evaluator. Experimental bimanual control is
kept in evaluation/runners until physical and visual qualification permits promotion.
"""
from __future__ import annotations

import itertools

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert.grasp import hand_contacts, object_bodies, opposed
from humanoid_newton.runtime.project_catalog import asset_metadata

SIGNS = np.array(list(itertools.product((-1, 1), repeat=3)), float)


def forearm_contact_side(body_name):
    """Registered forearm and wrist housings, excluding the palm and digits.

    G1's rigid forearm exterior spans separate elbow and wrist motor bodies.
    Contact on these housings is arm contact; natural wrist posture is audited
    independently and is never inferred from a housing contact or a zero target.
    """
    return next((side for side in ('left', 'right') if body_name in
                 tuple(side+suffix for suffix in ('_elbow_link', '_wrist_roll_link',
                                                    '_wrist_pitch_link', '_wrist_yaw_link'))), None)


def retained_clamp(contacts, inward_force_n, object_between_hands):
    """Ongoing side clamp after opposed closure: actual bilateral inward load.

    A thumb may unload as gravity migrates onto fingers. This does not admit
    missing hand contact, an outward force, or cargo outside the actual hands.
    Initial closure/lift still requires opposed thumb/finger evidence.
    """
    return bool(object_between_hands and all((c['fingers'] or c['palm']) and inward_force_n[side] > 0.
                for side, c in contacts.items()))


class LoadingEvidence:
    """Observe a retained unsupported lift before stable cart support/release.

    Noise resolution is for pause/stability telemetry, not permission to move a
    prop. Every transient loaded high-hand sample remains a quality rejection.
    """

    def __init__(self, settings, sample):
        self.settings = settings
        self.initial_floor = bool(sample['floor_support'] and not sample['cart_support'])
        self.events = []
        self.lift_since = self.placed_since = None
        self.last_time = self.last_motion = float(sample['time_s'])
        self.anchor = np.asarray(sample['motion_points'], float).copy()
        self.anchor_angles = np.asarray(sample.get('motion_angles', []), float).copy()
        self.max_pause_s = 0.
        self.high_loaded_hands = False
        self.max_loaded_hand_above_shoulder_m = None
        self.retention_lost = False

    def observe(self, sample):
        now = float(sample['time_s'])
        points = np.asarray(sample['motion_points'], float)
        angles = np.asarray(sample.get('motion_angles', []), float)
        if now < self.last_time or not np.isfinite(points).all() or not np.isfinite(angles).all():
            raise ValueError('Invalid B10 measurement clock/points')
        if points.shape != self.anchor.shape or angles.shape != self.anchor_angles.shape:
            raise ValueError('B10 motion measurement schema changed within an episode')
        self.last_time = now
        self.max_pause_s = max(self.max_pause_s, now-self.last_motion)
        delta = angles-self.anchor_angles
        angular_motion = bool(delta.size and np.abs(np.arctan2(np.sin(delta), np.cos(delta))).max()
                              >= self.settings['motion_resolution_rad'])
        if np.linalg.norm(points-self.anchor, axis=1).max() >= self.settings['motion_resolution_m'] or angular_motion:
            self.last_motion, self.anchor, self.anchor_angles = now, points.copy(), angles.copy()
        if sample['payload_loaded']:
            above = float(sample['hand_above_shoulder_m'])
            self.max_loaded_hand_above_shoulder_m = max(
                above, self.max_loaded_hand_above_shoulder_m if self.max_loaded_hand_above_shoulder_m is not None else above)
            self.high_loaded_hands |= above > 0.
        bottom_ok = not self.settings.get('require_bottom_support', False) or sample.get('both_hands_support_bottom', False)
        forearms_ok = not self.settings.get('require_forearm_hug', False) or sample.get('both_forearms_loaded', False)
        if sample['free_bimanual_hold'] and bottom_ok and forearms_ok:
            if self.lift_since is None:
                self.lift_since = now
            if (self.initial_floor and not self.events
                    and now-self.lift_since >= self.settings['lift_retention_s']-1e-9):
                self.events.append(dict(event='floor_lifted_bimanual', time_s=now))
        else:
            self.lift_since = None
        if (self.events and not sample['floor_support'] and not sample['cart_support']
                and not sample.get('retained_bimanual_hold', sample['free_bimanual_hold'])):
            self.retention_lost = True
        placed = sample['cart_supported_released'] and sample['parcel_still']
        if placed and self.events:
            if self.placed_since is None:
                self.placed_since = now
            if len(self.events) == 1 and now-self.placed_since >= self.settings['placed_hold_s']-1e-9:
                self.events.append(dict(event='cart_supported_released_stable', time_s=now))
        else:
            self.placed_since = None

    def summary(self):
        return dict(initial_floor=self.initial_floor, events=self.events.copy(),
                    sequence_complete=len(self.events) == 2, max_pause_s=self.max_pause_s,
                    hands_below_shoulders=not self.high_loaded_hands,
                    max_loaded_hand_above_shoulder_m=self.max_loaded_hand_above_shoulder_m,
                    retained_during_transfer=not self.retention_lost,
                    natural_wrists='pending_visual_review')


class b10(TaskEnv):  # noqa: N801 (task id == module == class)
    read_contacts = True

    def __init__(self, config, run=None):
        super().__init__(config, run)
        self._evidence = self._sample = None

    def reset(self, seed, levels=()):
        self._evidence = self._sample = None
        super().reset(seed, levels)
        self._parcel_bodies = object_bodies(self, 'parcel')
        self._parcel_body = self._parcel_bodies[0]
        self._cart_body = self.scene.body_index('objects/cart')
        parcel_spec = next(x for x in self.config['layout']['add_instances'] if x['name'] == 'parcel')
        size = np.asarray(asset_metadata(parcel_spec['asset_id'])['geometry']['size_m'])
        self._parcel_corners_local = SIGNS*size/2 + [0., 0., size[2]/2]
        cart_spec = next(x for x in self.config['layout']['add_fixed_objects'] if x['name'] == 'cart')
        self._deck = asset_metadata(cart_spec['asset_id'])['geometry']['loading_deck']
        self._hand_points = self._registered_hand_points()
        self._prop_start = {i: q.copy() for i, q in enumerate(self.scene.body_q())
                            if '/g1/' not in self.scene.labels[i] and i not in self._parcel_bodies}
        self._prop_displacement = {i: 0. for i in self._prop_start}
        self._prop_rotation = {i: 0. for i in self._prop_start}
        self._previous_parcel = np.asarray(self.scene.body_q()[self._parcel_body]).copy()
        self._sample = self._measure()
        self._evidence = LoadingEvidence(self.config['success'], self._sample)
        self._evidence.observe(self._sample)
        return self.get_obs()

    def _registered_hand_points(self):
        """Actual native collision mesh vertices, including all fingers."""
        import newton
        model = self.scene.model
        parents, flags = model.shape_body.numpy(), model.shape_flags.numpy()
        transforms, scales = model.shape_transform.numpy(), model.shape_scale.numpy()
        points = {}
        for index, body in enumerate(parents):
            if int(body) < 0 or '_hand_' not in self.scene.labels[int(body)]:
                continue
            if not int(flags[index]) & int(newton.ShapeFlags.COLLIDE_SHAPES):
                continue
            source = model.shape_source[index]
            vertices = getattr(source, 'vertices', None) if source is not None else None
            if vertices is None:
                raise RuntimeError('B10 requires the registered native hand collision meshes')
            transform = transforms[index]
            local = (np.asarray(vertices)*scales[index]) @ Rotation.from_quat(transform[3:7]).as_matrix().T + transform[:3]
            points.setdefault(int(body), []).append(local)
        return {body: np.vstack(clouds) for body, clouds in points.items()}

    def _measure(self):
        scene = self.scene
        poses = np.asarray(scene.body_q(), float)
        parcel = poses[self._parcel_body]
        corners = parcel[:3]+self._parcel_corners_local @ Rotation.from_quat(parcel[3:]).as_matrix().T
        cart = poses[self._cart_body]
        local_corners = (corners-cart[:3]) @ Rotation.from_quat(cart[3:]).as_matrix()
        low, high = np.array(self._deck['min_m']), np.array(self._deck['max_m'])
        within = bool(np.all(local_corners[:, :2] >= low[:2]) and np.all(local_corners[:, :2] <= high[:2]))
        contacts = {s: hand_contacts(self, s, self._parcel_bodies, require_force=True) for s in ('left', 'right')}
        floor, support, touching_robot, loaded = False, False, False, False
        nonhand_robot_contact = False
        cart_force = np.zeros(3)
        hand_forces = {s: np.zeros(3) for s in ('left', 'right')}
        forearm_forces = {s: np.zeros(3) for s in ('left', 'right')}
        forearm_heights = {s: [] for s in ('left', 'right')}
        forbidden_robot_contact = False
        forbidden_links = set()
        bottom_forces = {s: 0. for s in ('left', 'right')}
        for index, pair in self.contacts.force_bearing_pairs():
            if pair.body_a not in self._parcel_bodies and pair.body_b not in self._parcel_bodies:
                continue
            is_a = pair.body_a in self._parcel_bodies
            other = pair.body_b if is_a else pair.body_a
            force = np.asarray(self.contacts.spatial_forces_native[index][:3])*(1. if is_a else -1.)
            shape = pair.shape_b if is_a else pair.shape_a
            if other == self._cart_body:
                normal = np.abs(self.contacts.normals_world[index])
                if (str(scene.model.shape_label[shape]).endswith('/'+self._deck['collider'])
                        and normal[2] > max(normal[0], normal[1]) and force[2] > 0.):
                    support = True
                    cart_force += force
            elif other < 0:
                floor |= 'floor' in str(scene.model.shape_label[shape]).lower() and force[2] > 0.
            elif '/g1/' in scene.labels[other]:
                touching_robot = True
                loaded |= '_hand_' in scene.labels[other]
                side = next((s for s in ('left', 'right') if f'/{s}_hand_' in scene.labels[other]), None)
                if side is None:
                    nonhand_robot_contact = True
                    forearm_side = forearm_contact_side(scene.labels[other].rsplit('/', 1)[-1])
                    if forearm_side is not None:
                        forearm_forces[forearm_side] += force
                        points = self.contacts.points_a_local_m if is_a else self.contacts.points_b_local_m
                        if points is not None:
                            forearm_heights[forearm_side].append((float(np.linalg.norm(force)),float(points[index][2])))
                    else:
                        forbidden_robot_contact = True
                        forbidden_links.add(scene.labels[other].rsplit('/', 1)[-1])
                else:
                    hand_forces[side] += force
                    points = self.contacts.points_a_local_m if is_a else self.contacts.points_b_local_m
                    if points is not None:
                        point = np.asarray(points[index])
                        size = self._parcel_corners_local.max(0)-self._parcel_corners_local.min(0)
                        distances = np.r_[abs(point[:2]-size[:2]/2), abs(point[:2]+size[:2]/2), abs(point[2]-size[2])]
                        if abs(point[2]) <= distances.min() and force[2] > 0.:
                            bottom_forces[side] += float(force[2])
        above, hands = [], []
        for side in ('left', 'right'):
            shoulder, _ = scene.body_pose(f'g1/{side}_shoulder_pitch_link')
            clouds = [poses[b, :3]+p @ Rotation.from_quat(poses[b, 3:]).as_matrix().T
                      for b, p in self._hand_points.items() if f'/{side}_hand_' in scene.labels[b]]
            above.append(float(np.vstack(clouds)[:, 2].max()-shoulder[2]))
            hands.append(scene.body_pose(f'g1/{side}_hand_base_link')[0])
        opened = all(np.all(np.asarray(self.robot.hand_state()[s])[:5] >= .95) for s in ('left', 'right'))
        previous = self._previous_parcel
        still = (np.linalg.norm(parcel[:3]-previous[:3]) <= self.config['success']['motion_resolution_m']
                 and (Rotation.from_quat(parcel[3:])*Rotation.from_quat(previous[3:]).inv()).magnitude()
                 <= self.config['success']['motion_resolution_rad'])
        self._previous_parcel = parcel.copy()
        axis = Rotation.from_quat(parcel[3:]).as_matrix()[:, 0]
        inward = dict(left=float(hand_forces['left']@axis), right=float(-hand_forces['right']@axis))
        between = float((hands[0]-parcel[:3])@axis) < 0. < float((hands[1]-parcel[:3])@axis)
        retained = not floor and not support and not nonhand_robot_contact and retained_clamp(contacts, inward, between)
        forearm_inward = dict(left=float(forearm_forces['left']@axis), right=float(-forearm_forces['right']@axis))
        forearms_loaded = all(v > 0. for v in forearm_inward.values())
        hugging = self.config['success'].get('require_forearm_hug', False)
        if hugging:
            retained = not floor and not support and not forbidden_robot_contact and between and forearms_loaded
        return dict(time_s=float(scene.sim_time_s), floor_support=bool(floor), cart_support=bool(support),
                    cart_upward_force_n=float(cart_force[2]),
                    payload_loaded=bool((loaded or (hugging and any(np.linalg.norm(f) > 0.
                        for f in forearm_forces.values()))) and not floor),
                    free_bimanual_hold=bool(retained and (hugging or all(opposed(c) for c in contacts.values()))),
                    both_forearms_loaded=bool(forearms_loaded), inward_forearm_force_n=forearm_inward,
                    forearm_contact_height_m={side:(float(np.average([z for _,z in values],
                        weights=[w for w,_ in values])) if values else None) for side,values in forearm_heights.items()},
                    retained_bimanual_hold=bool(retained), inward_hand_force_n=inward,
                    both_hands_support_bottom=all(v > 0. for v in bottom_forces.values()),
                    upward_bottom_hand_force_n=bottom_forces,
                    object_between_hands=bool(between), nonhand_robot_contact=bool(nonhand_robot_contact),
                    forbidden_robot_contact=bool(forbidden_robot_contact), forbidden_robot_contact_links=sorted(forbidden_links),
                    cart_supported_released=bool(support and within and not touching_robot and opened),
                    parcel_still=bool(still), hand_above_shoulder_m=max(above),
                    parcel_corners_m=corners.tolist(), parcel_contacts=contacts,
                    motion_points=np.array([self.robot.pelvis_pose()[0], *hands, parcel[:3]]),
                    motion_angles=np.r_[self.robot.yaw(), self.robot.hand_q_rad()['left'], self.robot.hand_q_rad()['right']])

    def on_period(self):
        if self._evidence is None:
            return
        self._sample = self._measure()
        self._evidence.observe(self._sample)
        for i, original in self._prop_start.items():
            pose = self.scene.body_q()[i]
            displacement = float(np.linalg.norm(pose[:3]-original[:3]))
            self._prop_displacement[i] = max(self._prop_displacement[i], displacement)
            if not np.array_equal(pose[3:], original[3:]):
                angle = (Rotation.from_quat(pose[3:])*Rotation.from_quat(original[3:]).inv()).magnitude()
                self._prop_rotation[i] = max(self._prop_rotation[i], float(angle))

    def quality_summary(self):
        return dict(**self._evidence.summary(),
                    prop_displacement_m={self.scene.labels[i]: v for i, v in self._prop_displacement.items()},
                    prop_rotation_rad={self.scene.labels[i]: v for i, v in self._prop_rotation.items()})

    def play_expert(self):
        raise ExpertFailure('B10 environment/evaluator available; experimental controller requires physical/keyframe review')

    def run_reward(self):
        sample, evidence = self._sample, self._evidence.summary()
        return self.reward.check([
            self.reward.custom('observed_floor_lift_and_cart_release', evidence['sequence_complete']),
            self.reward.custom('actual_stable_cart_support_and_release', sample['cart_supported_released'] and sample['parcel_still']),
            self.reward.custom('loaded_hands_below_shoulders', evidence['hands_below_shoulders']),
            self.reward.custom('pause_within_owner_limit', evidence['max_pause_s'] <= self.config['success']['max_pause_s']),
            self.reward.custom('retained_during_transfer', evidence['retained_during_transfer']),
            # Native poses are float32. Keep raw angular telemetry, but a
            # sub-ULP quaternion normalization change is not physical rotation.
            self.reward.custom('props_unmoved', all(v == 0. for v in self._prop_displacement.values())
                               and all(v <= np.finfo(np.float32).eps for v in self._prop_rotation.values())),
            self.reward.standing(),
        ])
