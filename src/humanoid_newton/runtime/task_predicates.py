"""Numeric task predicates in explicitly supplied local frames (metres/radians).

Geometry and active physical contacts must be supplied by the simulator adapter.
An object origin inside a region alone is deliberately insufficient for placement.
"""
import numpy as np


def vector(value, size):
    value = np.asarray(value, dtype=float)
    if value.shape != (size,) or not np.isfinite(value).all():
        raise ValueError(f'Expected finite vector of length {size}')
    return value


def rotation_xyzw(quaternion):
    x, y, z, w = vector(quaternion, 4)
    if abs(x*x+y*y+z*z+w*w-1) > 1e-4:
        raise ValueError('Expected unit xyzw quaternion')
    return np.array([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                     [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                     [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])


def points_in_frame(points_world, position, quaternion):
    points = np.asarray(points_world, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3 or not len(points) or not np.isfinite(points).all():
        raise ValueError('Expected nonempty finite Nx3 extent points')
    return (points-vector(position, 3)) @ rotation_xyzw(quaternion)


def contained(points_world, region_position, region_quaternion, lower, upper):
    lower, upper = vector(lower, 3), vector(upper, 3)
    if np.any(lower >= upper):
        raise ValueError('Region bounds must have positive extent')
    points = points_in_frame(points_world, region_position, region_quaternion)
    return bool(np.all(points >= lower) and np.all(points <= upper))


def stable_placement(*, points_world, region_position, region_quaternion, lower, upper,
                     linear_velocity, angular_velocity, support_contact, hand_contact):
    if type(support_contact) is not bool or type(hand_contact) is not bool:
        raise ValueError('Explicit measured contact flags required')
    inside = contained(points_world, region_position, region_quaternion, lower, upper)
    slow = np.linalg.norm(vector(linear_velocity, 3)) < .03
    slow &= np.linalg.norm(vector(angular_velocity, 3)) < .15
    return bool(inside and slow and support_contact and not hand_contact)


def joint_at_target(position_rad, target_rad, tolerance_rad):
    values = vector([position_rad, target_rad, tolerance_rad], 3)
    if values[2] <= 0:
        raise ValueError('Joint tolerance must be positive')
    return bool(abs(values[0]-values[1]) <= values[2])


def relative_pose_stable(initial_position, initial_quaternion, position, quaternion,
                         position_tolerance_m=.02, angle_tolerance_rad=.15):
    if position_tolerance_m <= 0 or angle_tolerance_rad <= 0:
        raise ValueError('Pose tolerances must be positive')
    first, current = vector(initial_quaternion, 4), vector(quaternion, 4)
    rotation_xyzw(first)
    rotation_xyzw(current)
    angle = 2*np.arccos(np.clip(abs(np.dot(first, current)), 0., 1.))
    return bool(np.linalg.norm(vector(position, 3)-vector(initial_position, 3)) <= position_tolerance_m
                and angle <= angle_tolerance_rad)
