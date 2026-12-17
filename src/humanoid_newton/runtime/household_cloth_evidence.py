"""Numeric garment evidence from coherent native soft snapshots, without GPU use.

``binding['cloth']`` freezes the object path, global particle range, each hand's
grasp-patch particle IDs and drift tolerance, source region/contact shapes,
source clearance, contact/release thresholds and destination geometry. Geometry
uses metres, forces newtons and body/region quaternions XYZW. A box uses the
destination region bounds; a drum requires an explicitly calibrated cylinder
in that region's frame (axis, center, radius and axial interval).

Snapshots retain the existing ``soft_objects`` particle arrays and native
``soft_contact_pairs`` with ``particle_indices`` and ``barycentric`` weights.
Both contact overflow fields and the final-iterate scope must be present. The
same adapter processes live samples and ordered JSON replay. It updates only
measurement history; it never moves cloth, adds attachments or declares task
success. Whole-garment deformation is deliberately excluded from grasp slip.
"""
from __future__ import annotations

from copy import deepcopy
import math
from typing import Any

import numpy as np

from .soft_grasp_evidence import soft_grasp_facts
from .soft_container_evidence import soft_container_facts
from .task_predicates import rotation_xyzw, vector


class _Unavailable(ValueError):
    """An unavailable or invalid numeric evidence contract."""


class HouseholdClothEvidence:
    """Measure pickup and insertion facts for one frozen native garment identity.

    ``checker_spec['evidence']`` names ``source``, ``destination`` and optional
    ``entry_fixture``. Calibration stays in the binding, never agent feedback.
    Missing/calibration gaps return unknown facts and explicit missing evidence.
    Native opposing contacts, patch enclosure and retained patch motion prove
    holding; pickup additionally needs observed source contact and clearance.
    Insertion needs all particles inside and both hands withdrawn/released.
    Support, velocity, transfer and the mandatory hand sequence are diagnostics,
    not additional task-success gates.
    """

    def __init__(self, binding: dict, checker_spec: dict, *, settings: dict | None = None):
        self.binding = deepcopy(binding)
        self.spec = deepcopy(checker_spec.get('evidence', {}))
        self.cfg = deepcopy(binding.get('cloth', {}))
        self.settings = deepcopy(settings or {})
        for key in ('max_sample_gap_s', 'minimum_contact_force_n'):
            if key not in self.cfg and key in self.settings:
                self.cfg[key] = self.settings[key]
        self.previous_time: float | None = None
        self.previous_step: int | None = None
        self.source_seen = False
        self.patch_references: dict[str, np.ndarray] = {}
        self.outside_seen = False
        self.entry_open: bool | None = None
        self.transfer_overlap_seen = False
        self.right_to_left_transfer_seen = False

    @staticmethod
    def _index(snapshot: dict, group: str, label: str) -> int:
        labels = snapshot[group]
        if not isinstance(label, str) or labels.count(label) != 1 or len(set(labels)) != len(labels):
            raise _Unavailable(f'exact unambiguous {group} label required: {label}')
        return labels.index(label)

    def _shapes(self, snapshot: dict, labels: list[str]) -> set[int]:
        if not labels or len(set(labels)) != len(labels):
            raise _Unavailable('nonempty unique native shape group required')
        return {self._index(snapshot, 'shape_labels', label) for label in labels}

    @staticmethod
    def _positive(value: Any, name: str, *, allow_zero: bool = False) -> float:
        if (type(value) not in (int, float) or not math.isfinite(value)
                or (value < 0 if allow_zero else value <= 0)):
            raise _Unavailable(f'finite calibrated {name} required')
        return float(value)

    def _frame(self, snapshot: dict, region_name: str) -> tuple[dict, np.ndarray, np.ndarray]:
        region = self.binding['regions'][region_name]
        if region.get('representation', 'rigid') != 'rigid':
            raise _Unavailable('cloth container/source requires a qualified rigid reference frame')
        position = vector(region['position_m'], 3)
        rotation = rotation_xyzw(region['quaternion_xyzw'])
        if 'body' in region:
            pose = vector(snapshot['body_q'][self._index(snapshot, 'body_labels', region['body'])], 7)
            parent = rotation_xyzw(pose[3:])
            position, rotation = pose[:3] + parent @ position, parent @ rotation
        return region, position, rotation

    @staticmethod
    def _bounds(region: dict) -> tuple[np.ndarray, np.ndarray]:
        lower, upper = vector(region['lower_m'], 3), vector(region['upper_m'], 3)
        if np.any(lower >= upper):
            raise _Unavailable('positive calibrated region extents required')
        return lower, upper

    def _geometry(self, snapshot: dict) -> tuple[np.ndarray, np.ndarray, list[dict]]:
        if not self.binding.get('cloth'):
            raise _Unavailable('frozen cloth identity and calibration absent')
        if self.spec.get('kind') != 'cloth':
            raise _Unavailable('cloth evidence specification required')
        if snapshot.get('contact_overflow') != 0 or snapshot.get('soft_contact_overflow') != 0:
            raise _Unavailable('native rigid/soft contact evidence absent or overflowed')
        if snapshot.get('soft_contact_scope') != 'final_soft_destination_iterate':
            raise _Unavailable('coherent final-iterate soft contact scope required')
        path = self.cfg['object_path']
        if not isinstance(path, str) or not path:
            raise _Unavailable('exact native garment object path required')
        obj = snapshot['soft_objects'][path]
        start, stop = obj['particle_start'], obj['particle_stop']
        if (type(start) is not int or type(stop) is not int
                or type(self.cfg['particle_start']) is not int or type(self.cfg['particle_stop']) is not int
                or start < 0 or stop <= start
                or (start, stop) != (self.cfg['particle_start'], self.cfg['particle_stop'])):
            raise _Unavailable('frozen native garment particle identity mismatch')
        points = np.asarray(obj['positions_world_m'], dtype=float)
        velocity = np.asarray(obj['velocities_world_mps'], dtype=float)
        if (points.shape != (stop - start, 3) or velocity.shape != points.shape
                or not np.isfinite(points).all() or not np.isfinite(velocity).all()):
            raise _Unavailable('complete finite native garment arrays required')
        rows = []
        for row in snapshot['soft_contact_pairs']:
            if row['object_path'] != path:
                continue
            shape, force = row['shape_id'], row['normal_force_n']
            ids, weights = row['particle_indices'], row['barycentric']
            if (type(shape) is not int or not 0 <= shape < len(snapshot['shape_labels'])
                    or type(force) not in (float, int) or not math.isfinite(force) or force < 0
                    or len(ids) != 3 or len(weights) != 3
                    or any(type(index) is not int or (index != -1 and not start <= index < stop) for index in ids)
                    or any(type(w) not in (float, int) or not math.isfinite(w) or w < 0 for w in weights)
                    or not math.isclose(sum(weights), 1., abs_tol=1.e-4)
                    or any(index == -1 and weight > 0 for index, weight in zip(ids, weights))):
                raise _Unavailable('invalid native garment contact identity/force')
            rows.append(row)
        return points, velocity, rows

    def _held(self, snapshot: dict, points: np.ndarray, rows: list[dict], source: set[int],
              threshold: float) -> tuple[dict[str, bool | None], dict]:
        holds, details = {}, {}
        start = self.cfg['particle_start']
        hand_groups = {side: self._shapes(snapshot, self.binding['hands'][side]['shapes'])
                       for side in ('left', 'right')}
        if hand_groups['left'] & hand_groups['right']:
            raise _Unavailable('left/right native hand groups must be disjoint')
        for side in ('left', 'right'):
            hand = self.binding['hands'][side]
            body = self._index(snapshot, 'body_labels', hand['body'])
            thumb = self._shapes(snapshot, hand['thumb_shapes'])
            fingers = self._shapes(snapshot, hand['finger_shapes'])
            shapes = hand_groups[side]
            if thumb & fingers or not thumb | fingers <= shapes or shapes & source:
                raise _Unavailable('disjoint source/opposing hand groups required')
            patch = self.cfg['grasp_patches'][side]
            ids = patch['particle_ids']
            if (not ids or len(ids) != len(set(ids))
                    or any(type(index) is not int or not start <= index < self.cfg['particle_stop'] for index in ids)):
                raise _Unavailable('exact native local grasp-patch particle IDs required')
            drift_limit = self._positive(patch['max_drift_m'], 'patch drift tolerance')
            pose = vector(snapshot['body_q'][body], 7)
            local = (points[np.asarray(ids) - start] - pose[:3]) @ rotation_xyzw(pose[3:])
            lower, upper = self._bounds(hand['enclosure'])
            enclosed = bool(np.all((local >= lower) & (local <= upper)))
            # Reuse shared force diagnostics, but only same-patch contacts prove holding.
            measured = soft_grasp_facts(snapshot, object_path=self.cfg['object_path'], hand_body=body,
                opposing_shapes={'thumb': thumb, 'finger': fingers}, source_shapes=source,
                min_contact_force_n=threshold)
            force = {'thumb': 0., 'finger': 0.}
            for row in rows:
                active = {index for index, weight in zip(row['particle_indices'], row['barycentric']) if weight > 0}
                if not active or not active <= set(ids):
                    continue
                for group, shapes_in_group in (('thumb', thumb), ('finger', fingers)):
                    if row['shape_id'] in shapes_in_group:
                        force[group] += row['normal_force_n']
            opposing = all(value >= threshold for value in force.values())
            retained, drift = False, None
            if enclosed and opposing:
                reference = self.patch_references.get(side)
                if reference is None:
                    self.patch_references[side] = local.copy()
                    retained = None
                else:
                    drift = float(np.linalg.norm(local - reference, axis=1).max())
                    retained = drift <= drift_limit
                    if not retained:
                        self.patch_references[side] = local.copy()
            else:
                self.patch_references.pop(side, None)
            holds[side] = retained
            details[side] = dict(enclosed=enclosed, opposing_patch_contact=opposing,
                patch_force_by_group_n=force, patch_drift_m=drift,
                hand_force_n=measured['hand_force_n'], held=retained)
        return holds, details

    def _released(self, snapshot: dict, points: np.ndarray, rows: list[dict]) -> tuple[bool, dict]:
        clearance = self._positive(self.cfg['release_clearance_m'], 'release clearance', allow_zero=True)
        threshold = self._positive(self.cfg['release_contact_force_n'], 'release contact threshold')
        released, details = True, {}
        groups = []
        for side in ('left', 'right'):
            hand = self.binding['hands'][side]
            shapes = self._shapes(snapshot, hand['shapes'])
            groups.append(shapes)
            pose = vector(snapshot['body_q'][self._index(snapshot, 'body_labels', hand['body'])], 7)
            local = (points - pose[:3]) @ rotation_xyzw(pose[3:])
            lower, upper = self._bounds(hand['enclosure'])
            enclosed = bool(np.any(np.all((local >= lower-clearance) & (local <= upper+clearance), axis=1)))
            force = sum(row['normal_force_n'] for row in rows if row['shape_id'] in shapes)
            side_released = force < threshold and not enclosed
            details[side] = dict(hand_force_n=force, particle_near_enclosure=enclosed, released=side_released)
            released = released and side_released
        if groups[0] & groups[1]:
            raise _Unavailable('left/right native hand groups must be disjoint')
        return bool(released), details

    def _inside(self, snapshot: dict, points: np.ndarray) -> tuple[bool, bool, dict]:
        region, position, rotation = self._frame(snapshot, self.spec['destination'])
        local = (points-position) @ rotation
        margin = self._positive(self.cfg['containment_margin_m'], 'containment margin', allow_zero=True)
        geometry = self.cfg['destination_geometry']
        if geometry['kind'] == 'box':
            lower, upper = self._bounds(region)
            if np.any(lower+margin >= upper-margin):
                raise _Unavailable('containment margin exceeds container interior')
            mask = np.all((local >= lower+margin) & (local <= upper-margin), axis=1)
        elif geometry['kind'] == 'cylinder':
            axis = vector(geometry['axis_m'], 3)
            if not math.isclose(float(np.linalg.norm(axis)), 1., abs_tol=1.e-6):
                raise _Unavailable('unit calibrated cylinder axis required')
            centered = local-vector(geometry['center_m'], 3)
            axial = centered @ axis
            radial = np.linalg.norm(centered-axial[:, None]*axis, axis=1)
            radius = self._positive(geometry['radius_m'], 'cylinder radius')
            low, high = geometry['lower_axial_m'], geometry['upper_axial_m']
            if not all(math.isfinite(value) for value in (low, high)) or low+margin >= high-margin or radius <= margin:
                raise _Unavailable('positive calibrated cylinder interior required')
            mask = (axial >= low+margin) & (axial <= high-margin) & (radial <= radius-margin)
        else:
            raise _Unavailable('explicit box or drum-cylinder calibration required')
        return bool(mask.all()), bool(mask.any()), dict(contained_particle_count=int(mask.sum()),
            particle_count=len(points), geometry_kind=geometry['kind'],
            bounds_local_m=dict(minimum=local.min(axis=0).tolist(), maximum=local.max(axis=0).tolist()))

    def _door_open(self, snapshot: dict) -> bool:
        fixture = self.binding['fixtures'][self.spec['entry_fixture']]
        joint = self._index(snapshot, 'joint_labels', fixture['joint'])
        value = float(snapshot['joint_q'][snapshot['joint_q_start'][joint]])
        low, high = fixture['open_range_rad']
        if not all(math.isfinite(x) for x in (value, low, high)) or low > high:
            raise _Unavailable('finite calibrated fixture joint range required')
        return low <= value <= high

    def _container_diagnostics(self, snapshot: dict) -> dict | None:
        """Reuse shared box diagnostics only when the exact body-local ABI fits.

        Missing support/velocity calibration cannot add a task-success gate.
        Region offsets, cylinders and absent shape groups use the measurements
        above; no proxy frame or fabricated contact group is supplied here.
        """
        region = self.binding['regions'][self.spec['destination']]
        calibration = self.cfg.get('container_diagnostics')
        if (not calibration or self.cfg['destination_geometry']['kind'] != 'box'
                or 'body' not in region or region['position_m'] != [0, 0, 0]
                or region['quaternion_xyzw'] != [0, 0, 0, 1]):
            return None
        lower, upper = self._bounds(region)
        return soft_container_facts(snapshot, object_path=self.cfg['object_path'],
            bin_body=self._index(snapshot, 'body_labels', region['body']),
            interior_shapes=self._shapes(snapshot, calibration['interior_shapes']),
            floor_shapes=set() if not calibration.get('floor_shapes') else self._shapes(snapshot, calibration['floor_shapes']),
            hand_shapes=self._shapes(snapshot, list(dict.fromkeys(
                self.binding['hands']['left']['shapes']+self.binding['hands']['right']['shapes']))),
            bounds_local_m={axis: [float(lower[i]), float(upper[i])] for i, axis in enumerate(('x', 'y', 'z'))},
            containment_margin_m=self.cfg['containment_margin_m'],
            min_support_force_n=calibration['min_support_force_n'],
            max_center_speed_mps=calibration['max_center_speed_mps'])

    def measure(self, snapshot: dict) -> dict:
        """Return native-derived facts, numeric diagnostics and explicit gaps."""
        facts: dict[str, bool | None] = dict(cloth_pickup=None, cloth_inserted=None)
        details: dict[str, Any] = {}
        missing = list(self.binding.get('calibration_gaps', []))
        missing += ['Unbound task role: '+name+' ('+reason+')'
                    for name, reason in self.binding.get('missing_roles', {}).items()]
        try:
            step, now = snapshot['step'], snapshot['sim_time_s']
            if (type(step) is not int or step < 0 or type(now) not in (int, float)
                    or not math.isfinite(now) or now < 0):
                raise _Unavailable('native step and simulation time required')
            if self.previous_step is not None and (step <= self.previous_step or now <= self.previous_time):
                raise _Unavailable('strictly ordered native cloth snapshots required')
            points, velocity, rows = self._geometry(snapshot)
            gap = self._positive(self.cfg['max_sample_gap_s'], 'maximum sample gap')
            if self.previous_time is not None and now-self.previous_time > gap+1.e-9:
                self.patch_references.clear()
                self.outside_seen, self.entry_open = False, None
                self.transfer_overlap_seen = False
            source = self._shapes(snapshot, self.cfg['source_shapes'])
            threshold = self._positive(self.cfg['minimum_contact_force_n'], 'contact force threshold')
            source_force = sum(row['normal_force_n'] for row in rows if row['shape_id'] in source)
            if source_force >= threshold:
                self.source_seen = True
            source_region, source_position, source_rotation = self._frame(snapshot, self.cfg['source_region'])
            lower, upper = self._bounds(source_region)
            local_source = (points-source_position) @ source_rotation
            distances = np.linalg.norm(np.maximum(np.maximum(lower-local_source, local_source-upper), 0.), axis=1)
            clearance = self._positive(self.cfg['source_clearance_m'], 'source clearance')
            separated = bool(source_force < threshold and distances.min() >= clearance)
            held, hold_details = self._held(snapshot, points, rows, source, threshold)
            holding = True if any(value is True for value in held.values()) else None if any(value is None for value in held.values()) else False
            facts['cloth_pickup'] = holding if self.source_seen and separated else False if self.source_seen else None
            if not self.source_seen:
                missing.append('garment initial native source contact not observed')
            inside, any_inside, containment = self._inside(snapshot, points)
            released, release_details = self._released(snapshot, points, rows)
            if 'entry_fixture' in self.spec:
                if not any_inside:
                    self.outside_seen, self.entry_open = True, None
                elif self.entry_open is None and self.outside_seen:
                    self.entry_open = self._door_open(snapshot)
                    self.outside_seen = False
                if inside and self.entry_open is None:
                    missing.append('washer opening at garment entry not observed')
                entry = self.entry_open
            else:
                entry = True
            facts['cloth_inserted'] = False if not inside or not released or entry is False else entry
            if held['left'] is True and held['right'] is True:
                self.transfer_overlap_seen = True
            if self.transfer_overlap_seen and held['left'] is True and held['right'] is False:
                self.right_to_left_transfer_seen = True
                self.transfer_overlap_seen = False
            elif held['left'] is not True:
                self.transfer_overlap_seen = False
            details = dict(object_path=self.cfg['object_path'], particle_start=self.cfg['particle_start'],
                particle_stop=self.cfg['particle_stop'], source_seen=self.source_seen,
                source_force_n=source_force, source_clearance_m=float(distances.min()), source_separated=separated,
                held_by_hand=held, grasp=hold_details, fully_inside=inside, containment=containment,
                released=released, release=release_details, washer_open_on_entry=entry,
                center_speed_m_s=float(np.linalg.norm(velocity.mean(axis=0))),
                right_to_left_transfer_seen=self.right_to_left_transfer_seen,
                hand_sequence_audit=dict(status='unknown', reason='cloth opening/orientation/settle audit calibration unavailable'))
            diagnostics = self._container_diagnostics(snapshot)
            if diagnostics is not None:
                details['container_diagnostics'] = diagnostics
            self.previous_step, self.previous_time = step, now
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            facts = dict(cloth_pickup=None, cloth_inserted=None)
            self.patch_references.clear()
            self.outside_seen, self.entry_open = False, None
            self.transfer_overlap_seen = False
            missing.append('cloth: '+str(exc))
        if self.binding.get('calibration_gaps') or self.binding.get('missing_roles'):
            facts = dict(cloth_pickup=None, cloth_inserted=None)
        return dict(facts=facts, measurements=details, missing=sorted(set(missing)))
