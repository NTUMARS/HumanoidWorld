"""Expert primitives shared by v2 tasks (RoboTwin ``play_once`` building blocks).

Every primitive drives the robot through ``env.robot`` commands and advances time only through
``env.control_period``, so recording and per-period checks see every step. Rules they keep: empty-hand walking
with both hands open, SONIC planner speed at least 0.2 m/s with full strides, closed loop on measured state, no
position gates beyond the task's own tolerances.

Grasp building blocks (phase 1 of the skill library, no grasp/close skill yet): ``hand_frames`` (the INSPIRE
thumb-index web frame from the robot MJCF), ``grasp_pose`` (ranked axis-object grasps around that frame) and ``reach``
(cuRobo arm plans from the measured state, streamed through SONIC with the measured-hand correction).
"""
from .grasp_pose import GraspCandidate, cylinder_grasp_candidates
from .hand_frames import OPEN_THUMB_OPPOSED, THUMB_OPPOSED_RAD, WebFrame, inspire_web, web_frame
from .hands import OPEN_TOLERANCE_RAD, hands_open
from .locomotion import stand, turn_to, walk_to
from .reach import execute_reach, plan_reach, reach_hand

__all__ = ['GraspCandidate', 'OPEN_THUMB_OPPOSED', 'OPEN_TOLERANCE_RAD', 'THUMB_OPPOSED_RAD', 'WebFrame',
           'cylinder_grasp_candidates', 'execute_reach', 'hands_open', 'inspire_web', 'plan_reach', 'reach_hand',
           'stand', 'turn_to', 'walk_to', 'web_frame']
