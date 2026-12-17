"""Grasp candidates for objects with a grasp axis (cylinders: bottles, handle bars), referenced to the INSPIRE web.

A candidate puts the web frame of ``expert.hand_frames`` on the object: its origin (the centre of the thumb-index
window for the object's radius) on the object's grasp point, its window axis along the object axis, its approach
perpendicular to it. The hand's ``hand_base_link`` pose follows from the web frame's fixed transform; the pre-grasp
pose is the same hand pose backed off along the approach (the hand then moves along ``+approach`` and the object
enters the web, mandatory hand sequence: orient before the approach, approach, stop, close).

Candidates sample the rotation about the object axis and both thumb directions, keep the robot-facing half-space (the
hand travels away from the robot onto the object) and the comfortable orientations (open fingers within
``max_finger_offset_deg`` of the shoulder-to-object direction), and rank by a natural-posture cost
(natural reach, elbow off the ribs, no cross-body reach):

- fingers along the shoulder-to-object direction: the forearm points at the object with a neutral wrist;
- thumb up (the handshake posture: palm towards the body midline, elbow out);
- the hand on its own side of the pelvis (no cross-body reach).

A candidate whose open hand reaches below a given support surface (the counter under a standing bottle) is kept but
marked infeasible and ranked last. Pure numpy; the collision-free arm motion is cuRobo's job (``expert.reach``).
"""
from dataclasses import dataclass, field
import math

import numpy as np

PREGRASP_BACK_M = .10  # the slide length (the screens were clear up to 12 cm)
APPROACH_STEP_DEG = 10.
MAX_FINGER_OFFSET_DEG = 60.
# Natural-posture cost: finger offset per FINGER_COST_DEG, (1 - thumb_up) (0 thumb up .. 2 thumb down), hand
# across the pelvis midline per CROSS_BODY_COST_M; an infeasible candidate (hand into the support) adds
# INFEASIBLE_COST.
FINGER_COST_DEG = 45.
CROSS_BODY_COST_M = .10
INFEASIBLE_COST = 100.


def rotation_to_quat_xyzw(rotation) -> np.ndarray:
    """Unit quaternion (x, y, z, w; w >= 0) of a rotation matrix."""
    m = np.asarray(rotation, float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0.:
        s = 2.*math.sqrt(trace + 1.)
        q = [(m[2, 1] - m[1, 2])/s, (m[0, 2] - m[2, 0])/s, (m[1, 0] - m[0, 1])/s, .25*s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.*math.sqrt(1. + m[0, 0] - m[1, 1] - m[2, 2])
        q = [.25*s, (m[0, 1] + m[1, 0])/s, (m[0, 2] + m[2, 0])/s, (m[2, 1] - m[1, 2])/s]
    elif m[1, 1] > m[2, 2]:
        s = 2.*math.sqrt(1. + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0])/s, .25*s, (m[1, 2] + m[2, 1])/s, (m[0, 2] - m[2, 0])/s]
    else:
        s = 2.*math.sqrt(1. + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0])/s, (m[1, 2] + m[2, 1])/s, .25*s, (m[1, 0] - m[0, 1])/s]
    q = np.asarray(q)/np.linalg.norm(q)
    return -q if q[3] < 0 else q


def quat_xyzw_to_rotation(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float)/np.linalg.norm(q)
    return np.array([[1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
                     [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
                     [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]])


def pose7(position, rotation) -> np.ndarray:
    """x y z qx qy qz qw (the planner's and Newton's pose layout)."""
    return np.r_[np.asarray(position, float), rotation_to_quat_xyzw(rotation)]


def _unit(v):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError('zero-length direction')
    return v/n


def _angle_deg(a, b) -> float:
    return math.degrees(math.acos(float(np.clip(_unit(a) @ _unit(b), -1., 1.))))


@dataclass(frozen=True)
class GraspCandidate:
    """One grasp of an axis object. Poses are world x y z qx qy qz qw of ``<side>_hand_base_link`` (hand, pregrasp)
    and of the web frame (``web_pose``: origin on the object's grasp point)."""
    side: str
    hand_pose: np.ndarray
    pregrasp_pose: np.ndarray
    web_pose: np.ndarray
    approach: np.ndarray  # world unit vector: the hand's direction of travel from the pre-grasp to the grasp
    thumb_axis: np.ndarray  # world unit vector along the object axis towards the thumb
    cost: float
    feasible: bool
    terms: dict = field(default_factory=dict)  # measured cost terms (finger_offset_deg, thumb_up, ...)


def cylinder_grasp_candidates(web, grasp_point, axis_direction, *, shoulder, pelvis, pelvis_yaw_rad,
                              pregrasp_back_m: float = PREGRASP_BACK_M, approach_step_deg: float = APPROACH_STEP_DEG,
                              max_finger_offset_deg: float = MAX_FINGER_OFFSET_DEG,
                              support_z: float | None = None) -> list:
    """Ranked grasps (lowest cost first, infeasible last) of an object whose grasp axis passes ``grasp_point``.

    ``web``: an ``expert.hand_frames.WebFrame`` for the object's radius and the grasping side. ``axis_direction``: the
    object axis (sign irrelevant). ``shoulder``: the grasping arm's measured shoulder position (world), ``pelvis`` and
    ``pelvis_yaw_rad`` the measured pelvis position and heading. ``support_z``: height of the surface the object
    stands on; the open hand must stay above it at the grasp and the pre-grasp.
    """
    point = np.asarray(grasp_point, float)
    k = _unit(axis_direction)
    shoulder, pelvis = np.asarray(shoulder, float), np.asarray(pelvis, float)
    forward = np.array([math.cos(pelvis_yaw_rad), math.sin(pelvis_yaw_rad), 0.])
    left = np.array([-forward[1], forward[0], 0.])
    reach = point - shoulder
    out_of_axis = reach - (reach @ k)*k
    if np.linalg.norm(out_of_axis) < 1e-6:  # the object axis points at the shoulder: use the heading instead
        out_of_axis = forward - (forward @ k)*k
    e1 = _unit(out_of_axis)
    e2 = np.cross(k, e1)
    side_sign = 1. if web.side == 'right' else -1.  # a right hand left of the pelvis midline reaches across the body
    points_h = web.open_hand_points_h
    candidates = []
    for phi in np.radians(np.arange(0., 360., approach_step_deg)):
        approach = math.cos(phi)*e1 + math.sin(phi)*e2
        if approach @ e1 <= 1e-9:  # robot-facing half-space: the hand travels away from the robot onto the object
            continue
        for thumb in (k, -k):
            r_web = np.column_stack((approach, thumb, np.cross(approach, thumb)))
            hand_p, hand_r = web.hand_pose(point, r_web)
            fingers = hand_r @ web.fingers_h
            finger_offset = _angle_deg(fingers, reach)
            if finger_offset > max_finger_offset_deg:
                continue
            pre_p = hand_p - pregrasp_back_m*approach
            thumb_up = float(thumb[2])
            cross_body = max(0., side_sign*float((hand_p - pelvis) @ left))
            clearance = None
            if support_z is not None:
                lowest = min(float((points_h @ hand_r.T)[:, 2].min()) + p[2] for p in (hand_p, pre_p))
                clearance = lowest - float(support_z)
            feasible = clearance is None or clearance >= 0.
            cost = finger_offset/FINGER_COST_DEG + (1. - thumb_up) + cross_body/CROSS_BODY_COST_M
            cost += 0. if feasible else INFEASIBLE_COST
            terms = dict(finger_offset_deg=finger_offset, thumb_up=thumb_up, cross_body_m=cross_body,
                         approach_offset_deg=math.degrees(math.atan2(approach @ e2, approach @ e1)),
                         support_clearance_m=clearance)
            candidates.append(GraspCandidate(side=web.side, hand_pose=pose7(hand_p, hand_r),
                                             pregrasp_pose=pose7(pre_p, hand_r), web_pose=pose7(point, r_web),
                                             approach=approach, thumb_axis=thumb, cost=float(cost), feasible=feasible,
                                             terms=terms))
    return sorted(candidates, key=lambda c: (not c.feasible, c.cost))
