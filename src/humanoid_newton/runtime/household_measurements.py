"""Native numeric evidence for household milestones; no simulator or GPU imports.

Bindings contain exact model labels and calibrated local geometry. Missing data
is unknown, never a negative contact observation or an invented rigid proxy.
"""
from copy import deepcopy
import math
import numpy as np

from .task_predicates import rotation_xyzw, contained, vector


def conjunction(values):
    values = list(values)
    if any(v is False for v in values):
        return False
    return None if any(v is None for v in values) else True


def rotation_angle(q0, q1):
    """Angle (rad) between two xyzw quaternions, normalized first and stable near zero.

    2*arccos(|q0.q1|) turns a 1e-6 norm error of identical float32 poses into 0.15 rad/s at 50 Hz: a bottle
    standing still on the shelf flickered between stopped and moving.
    """
    q0, q1 = (np.asarray(q, float)/np.linalg.norm(q) for q in (q0, q1))
    # Relative rotation q1 * conj(q0): its vector part has norm sin(angle/2), its scalar part cos(angle/2).
    w = q1[3]*q0[3] + np.dot(q1[:3], q0[:3])
    v = q0[3]*q1[:3] - q1[3]*q0[:3] - np.cross(q1[:3], q0[:3])
    return float(2*np.arctan2(np.linalg.norm(v), abs(w)))


class MissingEvidence(Exception):
    """An explicitly unavailable measurement, reported by the evaluator."""


class HouseholdMeasurements:
    def __init__(self, binding, settings, destination, *, measure_arrival=True, outside_region=None):
        self.binding, self.cfg = deepcopy(binding), deepcopy(settings)
        self.destination = destination
        self.measure_arrival = measure_arrival  # False for tasks without a carry stage (no approach region)
        self.outside_region = outside_region
        self.previous = None
        self.current = None
        self.history = []  # earlier contiguous snapshots within speed_window_s (motion measured over that baseline)
        self.references = {}
        self.source_seen = set()
        self.support_height = {}
        self.missing = set()
        self.details = {}
        self.hand_phases = {}
        self.hand_violations = []

    def _try(self, name, fn):
        try:
            value = fn()
            return bool(value) if isinstance(value, (bool, np.bool_)) else value
        except (KeyError, IndexError, MissingEvidence) as exc:
            self.missing.add(f'{name}: {exc}')
            return None

    def _index(self, group, label):
        labels = self.current[group]
        if group not in self.indices:
            if len(set(labels)) != len(labels):
                raise MissingEvidence(f'ambiguous native labels: {group}')
            self.indices[group] = {value: index for index, value in enumerate(labels)}
        if label not in self.indices[group]:
            raise MissingEvidence(f'missing {group}: {label}')
        return self.indices[group][label]

    def pose(self, body):
        pose = vector(self.current['body_q'][self._index('body_labels', body)], 7)
        rotation_xyzw(pose[3:])
        return pose

    def _contact(self, first, second):
        if not first or not second:
            raise MissingEvidence('empty native contact group')
        if self.current.get('contact_overflow') != 0:
            raise MissingEvidence('contact data unavailable or overflowed')
        labels = self.current['shape_labels']
        a = {self._index('shape_labels', label) for label in first}
        b = {self._index('shape_labels', label) for label in second}
        if a & b:
            raise ValueError('Contact groups must be disjoint')
        pairs, forces = self.current['contact_shape_pairs'], self.current['contact_forces']
        if len(pairs) != len(forces):
            raise ValueError('Contact force and pair counts differ')
        if self.active_contacts is None:
            active = set()
            for (i, j), force in zip(pairs, forces):
                if type(i) is not int or type(j) is not int or not (0 <= i < len(labels) and 0 <= j < len(labels)):
                    raise ValueError('Contact shape index out of range')
                force = np.asarray(force, dtype=float)
                if force.shape != (6,) or not np.isfinite(force).all():
                    raise ValueError('Invalid native spatial contact force')
                if np.linalg.norm(force[:3]) > self.cfg['minimum_contact_force_n']:
                    active.add((i, j))
            self.active_contacts = active
        return any((i in a and j in b) or (j in a and i in b) for i, j in self.active_contacts)

    def _previous_pose(self, body, sample=None):
        """The body's pose in an earlier contiguous sample (default: the previous one) and the time to the current one."""
        sample = self.previous if sample is None else sample
        if sample is None:
            raise MissingEvidence('two contiguous samples required for velocity')
        dt = self.current['sim_time_s'] - sample['sim_time_s']
        if not 0 < dt <= max(self.cfg['max_sample_gap_s'], self.cfg.get('speed_window_s', .1)) + 1e-9:
            raise MissingEvidence('velocity sample gap')
        labels = sample['body_labels']
        if labels.count(body) != 1:
            raise MissingEvidence('previous native body unavailable')
        before = vector(sample['body_q'][labels.index(body)], 7)
        rotation_xyzw(before[3:])
        return before, dt

    def _speed(self, body):
        before, dt = self._previous_pose(body)
        now = self.pose(body)
        return float(np.linalg.norm(now[:3]-before[:3])/dt), rotation_angle(before[3:], now[3:])/dt

    def _stopped(self, obj):
        """Every calibrated extent point moves below linear_speed_m_s and the object's z axis tilts below
        angular_speed_rad_s, between consecutive samples or on average over speed_window_s (default 0.1 s).

        Spin about its own z axis is not motion of the object's extent: a bottle standing still on the shelf jittered
        about its axis above 0.15 rad/s with its points still to 0.2 mm.
        Contact chatter rocks a resting bottle +-0.06 deg every other 20 ms sample (points 1 mm per sample, 0.05 m/s),
        which cancels over the window; sliding or tipping does not.
        """
        points = np.asarray(obj['extent_points_m'], dtype=float)
        now_rotation = rotation_xyzw(self.pose(obj['body'])[3:])

        def slow_since(sample):
            before, dt = self._previous_pose(obj['body'], sample)
            before_rotation = rotation_xyzw(before[3:])
            moved = self._points(obj) - (points @ before_rotation.T + before[:3])
            axis_now, axis_before = now_rotation[:, 2], before_rotation[:, 2]
            tilt = float(np.arctan2(np.linalg.norm(np.cross(axis_before, axis_now)), np.dot(axis_before, axis_now)))
            return bool(np.linalg.norm(moved, axis=1).max()/dt <= self.cfg['linear_speed_m_s']
                        and tilt/dt <= self.cfg['angular_speed_rad_s'])

        return slow_since(None) or (len(self.history) > 1 and slow_since(self.history[0]))

    def _region(self, name):
        region = self.binding['regions'][name]
        if region.get('representation', 'rigid') != 'rigid':
            raise MissingEvidence(f'unsupported region representation: {name}')
        if 'body' in region:
            pose = self.pose(region['body'])
            rotation = rotation_xyzw(pose[3:])
            position = pose[:3] + rotation @ vector(region.get('position_m', [0, 0, 0]), 3)
            local = rotation_xyzw(region.get('quaternion_xyzw', [0, 0, 0, 1]))
            # Return the rotation matrix directly for point transforms.
            return region, position, rotation @ local
        return region, vector(region['position_m'], 3), rotation_xyzw(region['quaternion_xyzw'])

    def _points(self, obj):
        if obj.get('representation', 'rigid') != 'rigid':
            raise MissingEvidence('soft/particle object requires qualified particle evidence adapter')
        points = np.asarray(obj['extent_points_m'], dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or len(points) < 4 or not np.isfinite(points).all():
            raise ValueError('At least four calibrated object extent points required')
        pose = self.pose(obj['body'])
        return points @ rotation_xyzw(pose[3:]).T + pose[:3]

    def _inside(self, obj, region_name):
        region, position, rotation = self._region(region_name)
        points = (self._points(obj) - position) @ rotation
        lower, upper = vector(region['lower_m'], 3), vector(region['upper_m'], 3)
        if np.any(lower >= upper):
            raise ValueError('Invalid region extent')
        return bool(np.all(points >= lower) and np.all(points <= upper))

    def _outside(self, obj, region_name):
        """Prove the entire extent is separated from a region on at least one axis."""
        region, position, rotation = self._region(region_name)
        points = (self._points(obj) - position) @ rotation
        lower, upper = vector(region['lower_m'], 3), vector(region['upper_m'], 3)
        if np.any(lower >= upper):
            raise ValueError('Invalid region extent')
        return bool(np.any(points.max(axis=0) <= lower) or np.any(points.min(axis=0) >= upper))

    def _hand_distance(self, hand, obj):
        """Distance from the hand-local grasp centre to the object's grasp axis segment (proximity hold)."""
        proximity = hand['proximity']
        wrist, target = self.pose(hand['body']), self.pose(obj['body'])
        centre = wrist[:3] + rotation_xyzw(wrist[3:]) @ vector(proximity['grasp_center_m'], 3)
        a, b = (target[:3] + rotation_xyzw(target[3:]) @ vector(p, 3) for p in obj['grasp_axis_m'])
        u = float(np.clip(np.dot(centre - a, b - a)/max(float(np.dot(b - a, b - a)), 1e-12), 0., 1.))
        return float(np.linalg.norm(centre - (a + u*(b - a))))

    def _released(self, obj):
        hands = self.binding['hands']
        if set(hands) != {'left', 'right'}:
            raise MissingEvidence('both hand collision groups required for release')
        # A proximity-hold hand has released only once it is also away from the object: a one-sample contact
        # gap while still gripping must not count as letting go.
        return not any(self._contact(obj['shapes'], hand['shapes']) or
                       ('proximity' in hand and self._hand_distance(hand, obj) <= hand['proximity']['max_distance_m'])
                       for hand in hands.values())

    def _held(self, object_id, obj):
        if obj.get('representation', 'rigid') != 'rigid':
            raise MissingEvidence('particle grasp evidence unsupported')
        if not self.binding.get('hands'):
            raise MissingEvidence('native hand bindings absent')
        results = []
        for name, hand in self.binding['hands'].items():
            def near():
                # Proximity hold: the object's grasp axis stays within max_distance_m of the hand's grasp
                # centre (hand-local). Finger contacts are not required; axial slip does not change it.
                distance = self._hand_distance(hand, obj)
                self.details[f'{object_id}/{name}/hand_distance_m'] = distance
                return distance <= hand['proximity']['max_distance_m']

            def measure():
                key = (object_id, name)
                contact = (self._contact(obj['shapes'], hand['thumb_shapes'])
                           and self._contact(obj['shapes'], hand['finger_shapes']))
                if not contact:
                    self.references.pop(key, None)
                    return False
                # Actual enclosure, independent of wrist-target error/contact alone.
                enclosure = hand['enclosure']
                wrist, target = self.pose(hand['body']), self.pose(obj['body'])
                relative = (target[:3]-wrist[:3]) @ rotation_xyzw(wrist[3:])
                grasp_point = target[:3] + rotation_xyzw(target[3:]) @ vector(obj['grasp_point_m'], 3)
                if not contained([grasp_point], wrist[:3], wrist[3:], enclosure['lower_m'], enclosure['upper_m']):
                    self.references.pop(key, None)
                    return False
                rotation = rotation_xyzw(wrist[3:]).T @ rotation_xyzw(target[3:])
                initial = self.references.get(key)
                self.references[key] = initial or (relative.copy(), rotation.copy())
                if initial is None:
                    return None
                angle = float(np.arccos(np.clip((np.trace(initial[1].T @ rotation)-1)/2, -1, 1)))
                stable = bool(np.linalg.norm(relative-initial[0]) <= self.cfg['relative_translation_m']
                              and angle <= self.cfg['relative_rotation_rad'])
                if not stable:
                    self.references[key] = (relative.copy(), rotation.copy())
                return stable
            value = self._try(f'{object_id}/{name}/held', near if 'proximity' in hand else measure)
            self.current_holds[(object_id, name)] = value
            results.append(value)
        return True if True in results else (None if None in results else False)

    def _arrived(self, obj):
        region, position, rotation = self._region(self.destination + '_approach')
        body = self.binding['robot']['body']
        point = (self.pose(body)[:3]-position) @ rotation
        inside = bool(np.all(point >= vector(region['lower_m'], 3)) and np.all(point <= vector(region['upper_m'], 3)))
        return inside and self._speed(body)[0] <= self.cfg['base_speed_m_s']

    def _joint_in(self, fixture, joint_key, range_key):
        joint = self._index('joint_labels', fixture[joint_key])
        start = self.current['joint_q_start'][joint]
        value = float(self.current['joint_q'][start])
        lower, upper = fixture[range_key]
        if not all(math.isfinite(x) for x in (value, lower, upper)) or lower > upper:
            raise ValueError('Invalid fixture joint range or value')
        self.details[fixture[joint_key]] = value
        return lower <= value <= upper

    def _audit_hands(self, objects):
        """Optional measured temporal audit; missing calibration stays unknown."""
        unknown = []
        for hand_name, hand in self.binding.get('hands', {}).items():
            audit = hand.get('audit')
            if not audit:
                unknown.append(hand_name + ': missing measured opening/orientation audit calibration')
                continue
            def opened():
                ranges = audit['open_joint_ranges']
                if not ranges:
                    raise MissingEvidence('open finger/thumb joint ranges absent')
                return all(self._joint_in(dict(joint=joint, allowed=limits), 'joint', 'allowed')
                           for joint, limits in ranges.items())
            is_open = self._try(hand_name+'/actual_open', opened)
            now = self.current['sim_time_s']
            walking = self._try('hand_audit/base_speed', lambda: self._speed(self.binding['robot']['body'])[0] > self.cfg['base_speed_m_s'])
            holds = [self.current_holds.get((oid, hand_name)) for oid in self.binding.get('objects', {})]
            if walking is True and is_open is False and holds and all(value is False for value in holds):
                if not self.hand_violations or self.hand_violations[-1].get('reason') != 'empty_hand_closed_while_walking' or self.hand_violations[-1].get('hand') != hand_name:
                    self.hand_violations.append(dict(step=self.current['step'], hand=hand_name, reason='empty_hand_closed_while_walking'))
            for oid, obj in self.binding.get('objects', {}).items():
                key = hand_name + ':' + oid
                state = self.hand_phases.setdefault(key, dict(phase='open_hand', settled_since=None))
                def geometry():
                    wrist, target = self.pose(hand['body']), self.pose(obj['body'])
                    relative = rotation_xyzw(target[3:]).T @ rotation_xyzw(wrist[3:])
                    desired = rotation_xyzw(obj['grasp_orientation_xyzw'])
                    angle = float(np.arccos(np.clip((np.trace(desired.T @ relative)-1)/2, -1, 1)))
                    point = target[:3] + rotation_xyzw(target[3:]) @ vector(obj['grasp_point_m'], 3)
                    inside = contained([point], wrist[:3], wrist[3:], hand['enclosure']['lower_m'], hand['enclosure']['upper_m'])
                    contact = (self._contact(obj['shapes'], hand['thumb_shapes']) and
                               self._contact(obj['shapes'], hand['finger_shapes']))
                    return inside, angle <= audit['orientation_tolerance_rad'], contact
                measured = self._try(key+'/hand_sequence', geometry)
                if measured is None or is_open is None:
                    unknown.append(key + ': incomplete measured hand sequence evidence')
                    continue
                inside, oriented, contact = measured
                phase = state['phase']
                if contact and phase not in ('close_hand', 'retained', 'lift_verified', 'violated'):
                    self.hand_violations.append(dict(step=self.current['step'], hand=hand_name,
                        object_id=oid, reason='closure_before_verified_open_orient_enclose_settle'))
                    state['phase'] = 'violated'
                elif phase == 'open_hand' and is_open and not inside:
                    state['phase'] = 'orient_hand'
                elif phase == 'orient_hand' and is_open and oriented and not inside:
                    state['phase'] = 'approach_object'
                elif phase == 'approach_object' and is_open and oriented and inside:
                    state['phase'] = 'settle_hand'
                elif phase == 'settle_hand':
                    speed = self._try(key+'/settle_speed', lambda: self._speed(hand['body'])[0])
                    if inside and oriented and is_open and speed is not None and speed <= audit['settle_linear_m_s']:
                        if state['settled_since'] is None:
                            state['settled_since'] = now
                        if now-state['settled_since'] >= audit['settle_dwell_s']:
                            state['phase'] = 'close_hand'
                    else:
                        state.update(phase='open_hand', settled_since=None)
                elif phase == 'close_hand' and contact and inside:
                    state['phase'] = 'retained'
                elif phase == 'retained' and self.current_holds.get((oid, hand_name)) is True and objects[oid]['lifted'] is True:
                    state['phase'] = 'lift_verified'
                elif phase in ('retained', 'lift_verified', 'violated') and is_open and not contact:
                    state.update(phase='open_hand', settled_since=None)
        if not self.binding.get('hands'):
            unknown.append('native hand bindings absent')
        return dict(status='violated' if self.hand_violations else 'unknown' if unknown else 'observing',
                    missing=unknown, phases=deepcopy(self.hand_phases), violations=deepcopy(self.hand_violations))

    def measure(self, snapshot):
        if self.current is not None:
            self.history.append(self.current)
        window = self.cfg.get('speed_window_s', .1)
        self.history = [s for s in self.history if snapshot['sim_time_s'] - s['sim_time_s'] <= window + 1e-9]
        self.previous, self.current = self.current, snapshot
        self.missing, self.details = set(), {}
        self.indices, self.active_contacts = {}, None
        self.current_holds = {}
        if self.previous is not None and snapshot['sim_time_s']-self.previous['sim_time_s'] > self.cfg['max_sample_gap_s'] + 1e-9:
            self.history = []
            self.references.clear()
            self.hand_phases.clear()
        def robot_ok():
            pose = self.pose(self.binding['robot']['body'])
            return bool(pose[2] >= self.cfg['robot_min_height_m'] and
                        rotation_xyzw(pose[3:])[2, 2] >= math.cos(self.cfg['robot_max_tilt_rad']))
        robot = self._try('robot', robot_ok)
        objects = {}
        for oid, obj in self.binding.get('objects', {}).items():
            inside = self._try(oid+'/inside', lambda: self._inside(obj, self.destination))
            released = self._try(oid+'/released', lambda: self._released(obj))
            held = self._try(oid+'/held', lambda: self._held(oid, obj))
            def resting():
                # Support contact, or (contact reads can drop for one sample) the lowest extent point lies on the
                # destination floor: within 1.2 cm above the region's lower bound, in the region frame.
                if self._contact(obj['shapes'], self.binding['regions'][self.destination]['support_shapes']):
                    return True
                region, position, rotation = self._region(self.destination)
                lowest = float(((self._points(obj) - position) @ rotation)[:, 2].min())
                return bool(region['lower_m'][2] - .005 <= lowest <= region['lower_m'][2] + .012)
            supported = self._try(oid+'/supported', resting)
            slow = self._try(oid+'/stopped', lambda: self._stopped(obj))
            source = self._try(oid+'/source', lambda: self._contact(obj['shapes'], self.binding['regions'][obj['source']]['support_shapes']))
            if source is True:
                self.source_seen.add(oid)
            # Support heights may change on a retry from a different support.
            for name, region in self.binding.get('regions', {}).items():
                if 'support_shapes' in region:
                    touch = self._try(oid+'/support/'+name, lambda: self._contact(obj['shapes'], region['support_shapes']))
                    if touch is True:
                        z = self._try(oid+'/height', lambda: float(self._points(obj)[:, 2].min()))
                        if z is not None:
                            self.support_height[oid] = z
            def lifted():
                if oid not in self.source_seen or oid not in self.support_height:
                    raise MissingEvidence('source support not observed')
                return bool(self._points(obj)[:, 2].min()-self.support_height[oid] >= self.cfg['lift_clearance_m'])
            objects[oid] = dict(held=held, lifted=self._try(oid+'/lifted', lifted),
                arrived=self._try(oid+'/arrived', lambda: self._arrived(obj)) if self.measure_arrival else None,
                placed=conjunction([inside, supported, released, slow]),
                inserted=conjunction([inside, released]), inside=inside, released=released, supported=supported)
            if self.outside_region:
                objects[oid]['outside'] = self._try(oid+'/outside', lambda: self._outside(obj, self.outside_region))
        fixtures = {}
        for name, fixture in self.binding.get('fixtures', {}).items():
            opening = self._try(name+'/open', lambda: self._joint_in(fixture, 'joint', 'open_range_rad'))
            closing = self._try(name+'/closed', lambda: self._joint_in(fixture, 'joint', 'closed_range_rad'))
            entry = dict(open=opening, close=closing)
            if 'pedal_joint' in fixture:
                contact = self._try(name+'/foot_contact', lambda: self._contact(self.binding['feet_shapes'], fixture['pedal_shapes']))
                pressed = self._try(name+'/pedal_pressed', lambda: self._joint_in(fixture, 'pedal_joint', 'pedal_pressed_range_rad'))
                returned = self._try(name+'/pedal_released', lambda: self._joint_in(fixture, 'pedal_joint', 'pedal_released_range_rad'))
                entry.update(press_pedal=conjunction([opening, pressed, contact]),
                             release_pedal=conjunction([closing, returned, None if contact is None else not contact]))
            fixtures[name] = entry
        return dict(objects=objects, fixtures=fixtures, robot_ok=robot,
                    missing=sorted(self.missing), measurements=self.details,
                    hand_contract=self._audit_hands(objects))
