"""Replayable deformable-object facts for a measured container interior.

This module evaluates one coherent numeric snapshot. It does not infer grasp,
hand clearance, pedal pressure, stage dwell, or whole-task success.
"""
from __future__ import annotations

import numpy as np

from .task_predicates import rotation_xyzw


def soft_container_facts(snapshot: dict, *, object_path: str, bin_body: int,
                         interior_shapes: set[int], floor_shapes: set[int],
                         hand_shapes: set[int] | None, bounds_local_m: dict,
                         containment_margin_m: float, min_support_force_n: float,
                         max_center_speed_mps: float) -> dict:
    """Measure all vertices in bin XYZ, support force, hand contact, and motion.

    ``bounds_local_m`` has x/y/z two-element intervals in the bin body frame.
    Shape groups are resolved exact native IDs from the frozen scene binding.
    """
    if snapshot.get('contact_overflow') != 0 or snapshot.get('soft_contact_overflow') != 0:
        raise ValueError('Invalid rigid or soft contact snapshot')
    if snapshot.get('soft_contact_scope') != 'final_soft_destination_iterate':
        raise ValueError('Unsupported soft contact force scope')
    labels = snapshot['shape_labels']
    groups = (set(interior_shapes), set(floor_shapes), set(hand_shapes or ()))
    if (not groups[0] or any(not 0 <= shape < len(labels)
                                             for group in groups for shape in group)
            or any(groups[i] & groups[j] for i in range(3) for j in range(i+1, 3))):
        raise ValueError('Invalid native container contact groups')
    if not 0 <= bin_body < len(snapshot['body_labels']):
        raise ValueError('Invalid native bin body')
    bounds = np.asarray([bounds_local_m[axis] for axis in ('x', 'y', 'z')], dtype=float)
    if (bounds.shape != (3, 2) or not np.isfinite(bounds).all()
            or np.any(bounds[:, 0] >= bounds[:, 1])
            or not np.isfinite(containment_margin_m) or containment_margin_m < 0
            or np.any(bounds[:, 1] - bounds[:, 0] <= 2 * containment_margin_m)
            or not np.isfinite(min_support_force_n) or min_support_force_n <= 0
            or not np.isfinite(max_center_speed_mps) or max_center_speed_mps <= 0):
        raise ValueError('Invalid container geometry or calibrated thresholds')
    obj = snapshot['soft_objects'][object_path]
    position = np.asarray(obj['positions_world_m'], dtype=float)
    velocity = np.asarray(obj['velocities_world_mps'], dtype=float)
    if (position.ndim != 2 or position.shape[1] != 3 or not len(position)
            or velocity.shape != position.shape or not np.isfinite(position).all()
            or not np.isfinite(velocity).all()):
        raise ValueError('Invalid soft geometry or velocity')
    pose = np.asarray(snapshot['body_q'][bin_body], dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('Invalid bin pose')
    local = (position - pose[:3]) @ rotation_xyzw(pose[3:])
    inner_low = bounds[:, 0] + containment_margin_m
    inner_high = bounds[:, 1] - containment_margin_m
    fully_inside = bool(np.all((local >= inner_low) & (local <= inner_high)))
    above_rim = bool(np.any(local[:, 2] >= bounds[2, 1] - containment_margin_m))
    force = [0., 0., 0.]
    for row in snapshot['soft_contact_pairs']:
        if row['object_path'] != object_path:
            continue
        shape = row['shape_id']
        value = row['normal_force_n']
        if (not isinstance(shape, int) or not 0 <= shape < len(labels)
                or not np.isfinite(value) or value < 0):
            raise ValueError('Invalid native soft contact')
        for i, group in enumerate(groups):
            if shape in group:
                force[i] += value
    center_speed = float(np.linalg.norm(velocity.mean(axis=0)))
    return dict(fully_inside=fully_inside, above_rim=above_rim,
                interior_support=force[0] >= min_support_force_n,
                interior_force_n=force[0], floor_force_n=force[1],
                floor_support=force[1] >= min_support_force_n,
                hand_force_n=force[2] if hand_shapes is not None else None,
                hand_contact=force[2] > 1.e-6 if hand_shapes is not None else None,
                center_speed_mps=center_speed,
                stopped=center_speed <= max_center_speed_mps,
                bounds_local_m=dict(minimum=local.min(axis=0).tolist(),
                                    maximum=local.max(axis=0).tolist()))
