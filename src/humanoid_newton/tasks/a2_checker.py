"""Measured A2 predicates, shared by live evaluation and recorded-state audits.

No expert stage or dataset success label enters this checker. Pose quaternions
are WXYZ; velocities are measured SI values. Contact evidence is mandatory.
"""
from dataclasses import dataclass
import math
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass
class A2Observation:
    cup_pose: list
    tray_pose: list
    cup_linear_velocity: list
    cup_angular_velocity: list
    cup_supported: bool
    cup_robot_contact: bool
    tray_displacement_m: float
    pelvis_z_m: float


def rotation(pose):
    w, x, y, z = pose[3:]
    return Rotation.from_quat([x, y, z, w])


def check(observation, parameters, *, cup_half_height_m):
    o = observation
    numeric = [*o.cup_pose, *o.tray_pose, *o.cup_linear_velocity,
               *o.cup_angular_velocity, o.tray_displacement_m, o.pelvis_z_m]
    if not np.isfinite(numeric).all():
        raise ValueError('Checker requires finite measured observations')
    cup_r, tray_r = rotation(o.cup_pose), rotation(o.tray_pose)
    base = np.asarray(o.cup_pose[:3]) + cup_r.apply([0., 0., -cup_half_height_m])
    local = tray_r.inv().apply(base - o.tray_pose[:3])
    axis = tray_r.inv().apply(cup_r.apply([0., 0., 1.]))
    tilt = math.degrees(math.acos(float(np.clip(axis[2], -1., 1.))))
    speed = float(np.linalg.norm(o.cup_linear_velocity))
    spin = float(np.linalg.norm(o.cup_angular_velocity))
    predicates = dict(
        cup_stands_on_tray=bool(np.all(np.abs(local[:2]) <= parameters['center_half_extent_m'])
            and abs(local[2] - parameters['target_tray_local_m'][2]) <= parameters['surface_tol_m']
            and o.cup_supported and tilt <= parameters['max_tilt_deg']),
        cup_released=not o.cup_robot_contact,
        cup_still=speed <= parameters['max_speed_mps'] and spin <= parameters['max_spin_radps'],
        props_unmoved=o.tray_displacement_m <= .005,
        standing=o.pelvis_z_m >= .6,
    )
    return dict(success=all(predicates.values()), predicates=predicates,
                measured=dict(base_tray_local_m=local.tolist(), tilt_deg=tilt, speed_mps=speed,
                              spin_radps=spin, supported=bool(o.cup_supported),
                              tray_displacement_m=o.tray_displacement_m, pelvis_z_m=o.pelvis_z_m))
