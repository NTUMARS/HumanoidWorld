"""A11 evaluation dynamics and physical checks for the two window tables."""
from itertools import product

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.env.robot import UPPER_BODY
from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert.grasp import hand_contacts, object_bodies
from humanoid_newton.expert.reach import planning_boxes
from humanoid_newton.runtime.project_catalog import asset_manifest

RIGHT = 'right'
PARCEL = 'parcel'
CORNER_SIGNS = np.array(list(product((-1., 1.), repeat=3)))
FEET = ('g1/left_ankle_roll_link', 'g1/right_ankle_roll_link')
WINDOW_TABLE_TOP = '/window_table_top'
WINDOW_SIDE_TABLE_TOP = '/window_side_table_top'
WINDOW_TABLE_TOPS = (WINDOW_TABLE_TOP, WINDOW_SIDE_TABLE_TOP)
WINDOW_TABLE_MIN_OVERLAP = .80


def _parcel_half(task):
    asset = next(i['asset_id'] for i in task.config['layout']['add_instances'] if i['name'] == PARCEL)
    return np.asarray(asset_manifest(asset)['geometry']['size_m']) / 2.


def window_table_overlap_fraction(corners, top):
    """Fraction of the projected carton footprint covered by the tabletop's upper face."""
    from scipy.spatial import ConvexHull

    box_xy = np.asarray(corners)[:, :2] - top.center[:2]
    surface = CORNER_SIGNS[CORNER_SIGNS[:, 2] > 0] * top.half
    table_xy = (surface @ top.rotation.T)[:, :2]
    footprint = ConvexHull(box_xy)
    clipped = list(box_xy[footprint.vertices])
    table = table_xy[ConvexHull(table_xy).vertices]
    for start, end in zip(table, np.roll(table, -1, axis=0)):
        edge = end - start
        inward = np.array([-edge[1], edge[0]])
        previous = clipped[-1]
        previous_distance = (previous - start) @ inward
        polygon, clipped = clipped, []
        for point in polygon:
            distance = (point - start) @ inward
            if (previous_distance >= 0) != (distance >= 0):
                proportion = previous_distance / (previous_distance - distance)
                clipped.append(previous + proportion * (point - previous))
            if distance >= 0:
                clipped.append(point)
            previous, previous_distance = point, distance
        if len(clipped) < 3:
            return 0.
    x, y = np.asarray(clipped).T
    area = abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) / 2.
    return round(float(np.clip(area / footprint.volume, 0., 1.)), 12)


def window_table_landing(env, contacts):
    """Measure coverage on a tabletop that is actually in contact with the carton."""
    supported = bool(contacts) and all(label.endswith(WINDOW_TABLE_TOPS) for label in contacts)
    contact_shapes = sorted(contacts)
    tops = []
    if supported and any(label.endswith(WINDOW_SIDE_TABLE_TOP) for label in contacts):
        right_top = next((box for box in planning_boxes(env, radius_m=None)
                          if box.name.endswith(WINDOW_SIDE_TABLE_TOP)), None)
        if right_top is None:
            raise ExpertFailure('The contacted right window table collider is missing from the scene geometry')
        tops.append(right_top)
    if not tops or any(label.endswith(WINDOW_TABLE_TOP) for label in contacts):
        tops.append(env._window_table_top())
    support_by_name = {label.rsplit('/', 1)[-1]: label for label in contact_shapes} if supported else {}
    placements = [dict(env._window_table_measurement(top, measure_overlap=True),
                       support_surface=support_by_name.get(top.name.rsplit('/', 1)[-1])) for top in tops]
    geometry = max(placements, key=lambda item: item['footprint_overlap_fraction'])
    return dict(geometry, supported=supported, contact_shapes=contact_shapes)


class A11(TaskEnv):
    read_contacts = True

    @property
    def grasp_side(self):
        return self.config.get('expert', {}).get('grasp_side', RIGHT)

    def start_upper_body(self):
        expert = self.config.get('expert', {})
        standby = expert.get('start_upper_body')
        if self.reset_levels:
            standby = (standby or {}) | expert.get('randomized_start_upper_body', {})
        if not standby:
            return None
        body = dict(zip(self.robot.names, self.robot.obs['body_q'], strict=True))
        return np.array([standby.get(name, body[name]) for name in UPPER_BODY])

    def _parcel(self):
        body, = object_bodies(self, PARCEL)
        position = self.scene.body_q()[body]
        rotation = Rotation.from_quat(position[3:]).as_matrix()
        return body, position[:3] + rotation[:, 2] * _parcel_half(self)[2], rotation

    def _touches(self, side=RIGHT):
        return hand_contacts(self, side, [self._parcel()[0]])

    def _parcel_non_hand_contacts(self):
        body, _, _ = self._parcel()
        hand_prefix = f'/g1/{self.grasp_side}_hand_'
        shape_labels = getattr(self, '_shape_labels', None)
        if shape_labels is None:
            shape_labels = self.scene.model.shape_label
        labels = set()
        for pair in self.contacts.pairs:
            if pair.body_a == body:
                other_body, other_shape = pair.body_b, pair.shape_b
            elif pair.body_b == body:
                other_body, other_shape = pair.body_a, pair.shape_a
            else:
                continue
            if other_body < 0 or hand_prefix not in self.scene.labels[other_body]:
                labels.add(shape_labels[other_shape])
        return labels

    def _window_table_top(self):
        for box in planning_boxes(self, radius_m=None):
            if box.name.endswith(WINDOW_TABLE_TOP):
                return box
        raise ExpertFailure('The window table support collider is missing')

    def _window_table_measurement(self, top, *, measure_overlap=False):
        _, center, rotation = self._parcel()
        half = _parcel_half(self)
        extent = np.abs(rotation) @ half
        low, high = center - extent, center + extent
        surface = top.center[2] + top.half[2]
        inside = bool(np.all(low[:2] >= top.center[:2] - top.half[:2])
                      and np.all(high[:2] <= top.center[:2] + top.half[:2]))
        measured = dict(inside=inside, bottom_gap_m=float(low[2] - surface),
                        upright_deg=float(np.degrees(np.arccos(np.clip(rotation[2, 2], -1., 1.)))),
                        minimum_m=low.tolist(), maximum_m=high.tolist())
        if measure_overlap:
            corners = (CORNER_SIGNS * half) @ rotation.T + center
            measured['footprint_overlap_fraction'] = window_table_overlap_fraction(corners, top)
        return measured


    def start_posture_audit(self):
        self._foot_indices = [self.scene.body_index(label) for label in FEET]
        self._landing_feet = None
        self.peak_unplanned_foot_drift = 0.

    def on_period(self):
        if not hasattr(self, '_foot_indices'):
            return
        contacts = self._parcel_non_hand_contacts()
        if not contacts or any(not label.endswith(WINDOW_TABLE_TOPS) for label in contacts):
            self._landing_feet = None
            return
        # The recorded drift audit starts at 90% coverage. Placement uses 80%.
        if window_table_landing(self, contacts)['footprint_overlap_fraction'] < .90:
            self._landing_feet = None
            return
        feet = self.scene.body_q()[self._foot_indices, :3]
        if self._landing_feet is None:
            self._landing_feet = feet.copy()
        self.peak_unplanned_foot_drift = max(
            self.peak_unplanned_foot_drift, float(np.linalg.norm(feet - self._landing_feet, axis=1).max()))

    def run_reward(self):
        geometry = window_table_landing(self, self._parcel_non_hand_contacts())
        released = not any(any(self._touches(side).values()) for side in ('left', 'right'))
        return self.reward.check([
            self.reward.custom('parcel_on_window_table',
                               geometry['supported'] and geometry['footprint_overlap_fraction'] >= WINDOW_TABLE_MIN_OVERLAP,
                               **geometry),
            self.reward.custom('released', released),
            self.reward.custom('feet_planted', self.peak_unplanned_foot_drift <= .025,
                               max_unplanned_foot_drift_m=self.peak_unplanned_foot_drift),
            self.reward.standing(min_pelvis_z_m=.68),
        ])
