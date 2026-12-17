"""Replayable soft-object grasp measurements from native numeric snapshots.

Opposing contact, table support, and relative slip are separate facts. None of
them alone proves enclosure, lift, carry, or B4 task success.
"""
from __future__ import annotations

import math

import numpy as np

from .task_predicates import rotation_xyzw


def _hand_geometry(snapshot: dict, object_path: str, hand_body: int):
    if snapshot.get('contact_overflow') != 0 or snapshot.get('soft_contact_overflow') != 0:
        raise ValueError('Invalid rigid or soft contact snapshot')
    if snapshot.get('soft_contact_scope') != 'final_soft_destination_iterate':
        raise ValueError('Unsupported soft contact force scope')
    if not 0 <= hand_body < len(snapshot['body_labels']):
        raise ValueError('Invalid native hand body')
    obj = snapshot['soft_objects'][object_path]
    position = np.asarray(obj['positions_world_m'], dtype=float)
    velocity = np.asarray(obj['velocities_world_mps'], dtype=float)
    if (position.ndim != 2 or position.shape[1] != 3 or not len(position)
            or velocity.shape != position.shape or not np.isfinite(position).all()
            or not np.isfinite(velocity).all()):
        raise ValueError('Invalid soft geometry or velocity')
    start, stop = obj['particle_start'], obj['particle_stop']
    if (type(start) is not int or type(stop) is not int or start < 0
            or stop - start != len(position)):
        raise ValueError('Invalid native soft particle range')
    pose = np.asarray(snapshot['body_q'][hand_body], dtype=float)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError('Invalid native hand pose')
    local = (position - pose[:3]) @ rotation_xyzw(pose[3:])
    return obj, position, velocity, local


def soft_grasp_facts(snapshot: dict, *, object_path: str, hand_body: int,
                     opposing_shapes: dict[str, set[int]], source_shapes: set[int],
                     min_contact_force_n: float) -> dict:
    """Measure two disjoint hand contact groups and source support.

    Native shape IDs and the contact threshold must come from a frozen task
    binding/calibration. A positive contact pair can still be a one-sided push.
    """
    obj, position, velocity, local = _hand_geometry(snapshot, object_path, hand_body)
    shape_count = len(snapshot['shape_labels'])
    groups = {name: set(shapes) for name, shapes in opposing_shapes.items()}
    source = set(source_shapes)
    if (len(groups) != 2 or any(not isinstance(name, str) or not name or not shapes
                                for name, shapes in groups.items()) or not source
            or not math.isfinite(min_contact_force_n) or min_contact_force_n <= 0):
        raise ValueError('Two opposing contact groups, source and positive threshold required')
    all_groups = list(groups.values()) + [source]
    if (any(type(shape) is not int or not 0 <= shape < shape_count
            for shapes in all_groups for shape in shapes)
            or any(all_groups[i] & all_groups[j]
                   for i in range(len(all_groups)) for j in range(i + 1, len(all_groups)))):
        raise ValueError('Invalid or overlapping native contact shapes')
    force = {name: 0. for name in groups}
    source_force = 0.
    for row in snapshot['soft_contact_pairs']:
        if row['object_path'] != object_path:
            continue
        shape, value = row['shape_id'], row['normal_force_n']
        if (type(shape) is not int or not 0 <= shape < shape_count
                or not math.isfinite(value) or value < 0):
            raise ValueError('Invalid native soft contact')
        for name, shapes in groups.items():
            if shape in shapes:
                force[name] += value
        if shape in source:
            source_force += value
    return dict(object_path=object_path,
                particle_start=obj['particle_start'], particle_stop=obj['particle_stop'],
                center_world_m=position.mean(axis=0).tolist(),
                center_hand_m=local.mean(axis=0).tolist(),
                bounds_hand_m=dict(minimum=local.min(axis=0).tolist(),
                                   maximum=local.max(axis=0).tolist()),
                mean_velocity_world_mps=velocity.mean(axis=0).tolist(),
                contact_force_by_group_n=force,
                opposing_contact=all(value >= min_contact_force_n for value in force.values()),
                hand_force_n=sum(force.values()),
                source_force_n=source_force,
                source_supported=source_force >= min_contact_force_n)


def soft_hand_relative_motion(previous: dict, current: dict, *, object_path: str,
                              hand_body: int) -> dict:
    """Measure deformable particle and center motion in one hand frame.

    The caller supplies ordered snapshots from the same uninterrupted episode.
    Relative vertex displacement includes deformation as well as slip.
    """
    old_obj, old_world, _, old_local = _hand_geometry(previous, object_path, hand_body)
    new_obj, new_world, _, new_local = _hand_geometry(current, object_path, hand_body)
    if ((old_obj['particle_start'], old_obj['particle_stop'])
            != (new_obj['particle_start'], new_obj['particle_stop'])
            or old_local.shape != new_local.shape):
        raise ValueError('Soft particle identity changed between snapshots')
    old_step, new_step = previous['step'], current['step']
    old_time, new_time = previous['sim_time_s'], current['sim_time_s']
    if (type(old_step) is not int or type(new_step) is not int or new_step <= old_step
            or not all(math.isfinite(value) for value in (old_time, new_time))
            or new_time <= old_time):
        raise ValueError('Soft motion requires increasing step and simulation time')
    displacement = np.linalg.norm(new_local - old_local, axis=1)
    old_hand = np.asarray(previous['body_q'][hand_body], dtype=float)[:3]
    new_hand = np.asarray(current['body_q'][hand_body], dtype=float)[:3]
    dt = new_time - old_time
    return dict(dt_s=dt,
                center_drift_hand_m=float(np.linalg.norm(new_local.mean(axis=0)
                                                          - old_local.mean(axis=0))),
                particle_displacement_hand_p95_m=float(np.quantile(displacement, .95)),
                particle_displacement_hand_max_m=float(displacement.max()),
                object_center_rise_world_m=float(new_world[:, 2].mean()
                                                 - old_world[:, 2].mean()),
                hand_rise_world_m=float(new_hand[2] - old_hand[2]),
                object_center_speed_world_mps=float(np.linalg.norm(
                    new_world.mean(axis=0) - old_world.mean(axis=0)) / dt))
