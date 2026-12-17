"""Walk to the EKRAR stand along a real teleop episode, then pick a garment with the right hand (SONIC throughout).

Walk: the episode's recorded SONIC stream (real_episode_to_npz.py) up to --walk-until-s, sent as eai_real_replay.py
sends it (one protocol-v3 pose window per 20 ms policy tick, no resend), both hands open (empty-hand walking). The
open-loop replay drifts a few cm between runs and the route passes between the side table and the bed, so each
window carries a small `heading_increment` (SONIC adds it to its delta heading, rotating the streamed motion) that
steers the pelvis back onto a reference route: the pelvis path of a collision-free replay of the same episode
(--reference-run) moved rigidly onto --start, cross-track error to its nearest point (pure pursuit, lookahead
STEER_LOOKAHEAD_M); off by default (--walk-until-s 0). Dock: SONIC's planner walks the planned arc to the stance
(pure pursuit: the only feedback, as SONIC takes a walking direction, not a path; world directions rotated into the
planner frame, which SONIC resets to the measured heading when it leaves streamed motion), then stands facing the
bag wherever the arc ends; the grasp is planned from that measured stance (no corrective steps).
SONIC then returns to its planner (standing) with the 17 waist and arm joints streamed (sonic_upper_body.py),
holding the arms where the walk left them. Dock: settle and measure the stance. Reach check: the right hand's grasp
pose on the garment's measured cloth (privileged geometry), solved with waist and arm IK from the measured state.
Garments are eai_cloth_runtime.py cloth. Writes a run directory that eai_route_walk_render.py renders.
Pick (mandatory hand sequence): open the right hand (thumb into opposition), orient it to the pregrasp, approach along
the fingers beside the garment's right-hand edge as seen from the robot (the chosen grasp point: the garment hangs as
a closed cloth tube about 10-12 cm across) until that edge is in the thumb-finger gap, settle, close (the cloth
hold confirmed by opposed thumb/palm-finger contacts), lift and pull it off the hook, carry over the hamper, open.
Arm rows: waist and right-arm IK on smoothstep lines, streamed at 50 Hz with the measured-hand outer loop of
eai_fridge_open.py. Level: single attempt, debug.

    unshare --user --map-root-user --net bash -c 'ip link set lo up && PXR_WORK_THREAD_LIMIT=1 \\
      PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners \\
      .venv_sim/bin/python evaluation/runners/eai_clothes_pick.py'
"""
import argparse
from datetime import datetime
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation, Slerp

from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import INSPIRE_SIM_KD, INSPIRE_SIM_KP
from humanoid_newton.collect.recorder import dumps_line
from humanoid_newton.env.robot import DebugLatch, inspire_to_sim, sim_to_inspire
from humanoid_newton.env.task_env import frame_physics_step
from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, asset_metadata, load_project_task
from humanoid_newton.runtime.project_scene import project_simulation
from humanoid_newton.runtime.scene_initialization import resolve_scene_initialization
from humanoid_newton.teleop.project_session import seed_sonic

sys.path.insert(0, str(Path(__file__).parent))
import eai_cloth_runtime  # noqa: E402
from eai_prop_clearance import prop_clouds, robot_clouds  # noqa: E402
from eai_cloth_playback import hamper_share  # noqa: E402
from eai_freezer_stance_screen import CENTER, hand_target  # noqa: E402
from eai_real_replay import WINDOW, held_frames  # noqa: E402
from fridge_door_screen import natural_posture  # noqa: E402
from gs_lab_fridge import read_config  # noqa: E402
from roa_curobo_pick import HAND_CLOSED, RIGHT_ARM, RIGHT_OPEN, SONIC_BIAS_ALPHA, ArmIK  # noqa: E402
from sonic_upper_body import SonicUpperBody  # noqa: E402
# b7 production: SONIC build whose LowState watchdog allows 2.1 s instead of 0.5 s (target/lockstep2s).
# Under simulation lockstep a GPU-contention stall is not a lost robot; the stock limit killed ~25% of runs.
_LOCKSTEP2S = REPO_ROOT/'whole_body_controller/gear_sonic_deploy/target/lockstep2s/g1_deploy_onnx_ref'
if _LOCKSTEP2S.exists():
    __import__('os').environ.setdefault('SONIC_DEPLOY_BINARY', str(_LOCKSTEP2S))

SCENARIO = 'eai_fridge_pico_collection'
SNAPSHOT_STEPS = 7          # 35 ms snapshots (eai_clothes_aura_eval.py); this runner records at the 30 Hz frame ticks
STEER_LOOKAHEAD_M, STEER_MAX_RAD, STEER_RATE_RAD_S = .4, np.radians(25.), np.radians(45.)  # 15 deg lagged 10 cm towards the bed
REACH_TOLERANCE_M = .008    # grasp candidates within this IK residual are preferred; else the smallest residual
SECURE_DEPTH_M = .03        # among those, grasps reaching this far past the garment's edge first: the 2 cm grasp chosen
# for its clearance held too little cloth, which slipped out on the lift
WAIST_PITCH_LIMIT, WAIST_ROLL_LIMIT = np.radians(20.), np.radians(15.)  # leaning over the hamper and to the right
WAIST_YAW_LIMIT = np.radians(45.)   # as eai_fridge_open.py
# Docking stance in front of the hamper, facing its centre, as the real operator stood (ep53 heading 0-20 deg at the
# grasp, hand 0.35 m ahead of the pelvis): pelvis FRONT_GAP_M from the bag's registered front face (the room side)
# and FRONT_RIGHT_M to the right of its centre line, towards the right-hand garment edge. The green garment's right
# edge: IK residual 2.8-4 mm here, 11-15 mm with the pelvis 0.2 m further back (offline scan). The
# standing pose's hands hover over the bag's rim (0.87 m), 9 cm short of the garment.
# 0.11 m left the hips 5.6 cm from the bag standing and the walking hands, which
# swing up to 0.19-0.26 m ahead of the pelvis in the last steps, pushed it 9.6-12.8 cm: 0.17 m, and the
# arms are held hanging for the last HOLD_ARMS_M of the walk. At 0.17 m the arriving knee (0.12-0.14 m ahead of the
# pelvis in a step) came to 1.5 cm of the bag and a hand touched its rim (0.2 cm): 0.22 m (arc scan:
# hands and knee 9.9 cm from the bag on the arrival; grasp IK residual 1.0 cm, lift 1.8 cm, offline plan).
FRONT_GAP_M, FRONT_RIGHT_M = .22, .065
HOLD_ARMS_M = .8
# Over the arc's last FACE_BLEND_M the commanded facing turns from the travel direction to the bag's facing while the
# robot walks on along the arc: the arc heads up to 57 deg in its last 0.5 m, SONIC turned late and arrived facing
# 46-74 deg with the hanging right hand swinging into the bag's front-right corner (0.6 cm, hamper moved 0.8 cm).
FACE_BLEND_M = .8
# The arc arrives at the stance heading ARRIVE_TURN_DEG left of the facing, then the robot turns in place to face the bag
# (its right hand moving back from the bag). Arriving along the arc's free 45-50 deg diagonal, the right hand crossed
# the bag's front-right corner and the in-place turn swung it into the bag (19.3 cm, 44 deg; stand 2 cm);
# ending the arc 0.35 m behind the stance bent it round the table, whose top the left hand
# brushed (0.4 cm); stopping 0.15 m short and side-stepping in facing the bag did not get there (SONIC's slow
# diagonal step, 16 cm short after 11 s); arriving at the facing itself (11 deg) bent the last 0.3 m by 38 deg
# and the robot circled the stance. Geometric scan of arcs (hands 0.27 m to the side): middle
# point ARC_TOWARD_BED_M from the gap's middle and 20 deg arrival keep 6.5 cm from the table top, 8.1 cm of foot room to
# the bed, 11 cm from the bag on the arrival and the turn; curvature at most 3.0/m (at the table).
# --at-stance starts AT_STANCE_BACK_M behind the stance and walks straight in (clean).
ARRIVE_TURN_DEG, AT_STANCE_BACK_M = 10.6, .35
# The arc ends FRONT_GAP_M from the bag, where arriving and turning are clean; then the robot walks WALK_IN_M straight
# ahead (arms hanging) and grasps from about 0.13 m. Grasping from 0.22 m the hand target was 0.61 m ahead of the pelvis
# with the arm nearly straight (elbow 5 deg from straight); as the arm reached, SONIC moved the pelvis 4-5 cm back and
# tilted it 3 deg back, the outer loop's elbow correction reached its clip and the hand stopped 5 cm short and 4 cm high
# and the cloth slipped out on the lift. The operator's pelvis was about
# 7.5 cm from the bag at the grasp.
WALK_IN_M = .09
FINE_RAMP_M = .3       # experimental: strides slow to the small-step speed over this before the switch point
FINE_BACKOFF_M = .12   # experimental: the stance's line this far behind it, for sideways corrections
# Both arms hanging nearly straight at the sides, slightly out (deg; G1 elbow 0 = 90 deg flexion): held for the last
# steps and, for the left arm, throughout the pick. Offline plan (eai_clothes_motion_plan.py) at the
# stance: hands 13.7 cm from the hamper (9.0 cm with the pelvis 5 cm further in), 6.2 cm from the robot's own legs;
# every planned arm motion at least 7.2 cm from hamper and stand (3.5 cm with the stance 5 cm closer). SONIC's walking
# mean pose (forearms in front of the thighs) left the hands 3.0 cm from the hamper (0.2 cm 5 cm closer) and, as the
# right arm's IK turned the waist, the left hand in it (0.1 cm); the project's standing posture (forearms horizontal,
# hands 0.87 m high in front) is not a hanging pose: raising both arms from hanging into it swept the hands through
# the hamper and the hamper into the stand's legs (stand knocked over).
ARMS_HANG_DEG = {f'{side}_{joint}': sign*value if joint.endswith(('roll_joint', 'yaw_joint')) else value
                 for side, sign in (('left', 1.), ('right', -1.))
                 for joint, value in (('shoulder_pitch_joint', 4.), ('shoulder_roll_joint', 14.), ('shoulder_yaw_joint', 0.),
                                      ('elbow_joint', 80.), ('wrist_roll_joint', 0.), ('wrist_pitch_joint', 0.),
                                      ('wrist_yaw_joint', 0.))}
# Raising the right hand from hanging (position only): out beside the right hip and up (RAISE_VIA), then to READY,
# over the bag and clear of the trunk, where the hand opens (thumb 11.6 cm from the body; 0.08 m ahead of the pelvis,
# 0.95 m high, the thumb was blocked by the chest), then to the pregrasp. Points: metres ahead
# of the pelvis, metres beyond the right shoulder towards the right (negative: outwards), height. Lowered the same way.
# At the measured stance the route with the largest planned clearance (Clearance) among RAISE_VIAS x READIES is used
# (the first pair is the offline-planned default): the stance is reached within about 10 cm (5.7 cm in, 9.6 cm
# left), which took the planned margins from 8 cm to 1.5-3.4 cm (eai_clothes_motion_plan.py at that pose).
# Experimental: the left arm drawn in a little while the hanging hand would pass close to the side table (forward
# kinematics: hand 9 cm further in, 5 cm higher, 7.8 cm from the own hip; the hanging hand's outermost point
# is 1.6 cm ahead of and 29.7 cm left of the pelvis).
ARM_TUCK_DEG = {'left_shoulder_pitch_joint': -8., 'left_shoulder_roll_joint': 5., 'left_shoulder_yaw_joint': 0.,
                'left_elbow_joint': 60., 'left_wrist_roll_joint': 0., 'left_wrist_pitch_joint': 0., 'left_wrist_yaw_joint': 0.}
HANG_HAND_XY = (.016, .297)   # pelvis frame: ahead, left
# v10 (--tuck-walk-release): the outermost hand point at the planner's mean walking arm (shoulder pitch -4, roll 20, yaw
# -35, elbow 59 deg, fitted to a recorded run; forward kinematics), used once the arms are held there.
WALK_HAND_XY = (.173, .248)
# v13 (--lower-side): hand points beside the hamper (forward, right of the shoulder line, height; the raise's pelvis
# frame) for the drop after the release. Offline at recorded release ends
# the straight drop passed the rim at 0.1-2.3 cm; via (0.25, -0.16, 0.95) 2.5-7.6 cm, shoulder pitch at most
# +4 deg, elbow flexion at most 106 deg.
LOWER_SIDE_POINTS = [(.25, -.16, .95), (.22, -.20, .92), (.20, -.24, .95), (.28, -.20, 1.0), (.15, -.22, .90)]
# v19: after a palm-down release the drop passed the rim at 0.9-3.5 cm by these points
# v8 (--tuck-posture soft): less forward and up than the v7 posture above (forward kinematics: hand 13.6 cm ahead, 6.7 cm
# in, 2.7 cm up against hanging, v7 17.1 / 7.8 / 4.6), at least 3.2 cm from the own thigh at +-25 deg hip pitch.
ARM_TUCK_SOFT_DEG = dict(ARM_TUCK_DEG, left_shoulder_pitch_joint=-5., left_shoulder_roll_joint=6., left_elbow_joint=64.)
TUCK_START_M, TUCK_FULL_M, TUCK_RAMP_S = .10, .03, .35
RAISE_VIAS = [(.04, -.12, .72), (.02, -.18, .76), (.03, -.24, .80)]
READIES = [(.25, -.05, .95), (.22, -.10, .97), (.30, -.05, .95)]
RAISE_VIA, READY = RAISE_VIAS[0], READIES[0]
# The arc is walked without stopping until DOCK_FINAL_M of it is left; then the robot stands, facing the bag (SONIC
# stands at once: told at 0.15 m, it stopped 0.149 m from the stance). No corrective steps:
# chasing a 5 cm stance tolerance, the slow walk shuffled +-10 cm for 6-15 s, and the grasp
# IK starts from the measured stance anyway.
DOCK_FINAL_M = .07  # stand told this short of the arc's end: at 0.25 m/s the robot steps about 6 cm on
# v31 (--stop-phase): told to stand while the right foot swung ahead of the planted left one (late swing, 1.0-1.5 m/s),
# SONIC set it down ahead and stood in a split stance, the right knee or ankle 0.1-1.3 cm from the hamper (9 of 9 such
# stops in gx2-gx11); told while the right foot was behind the planted left one and slow (stance or early swing), it
# brought the right foot alongside, 3.6-10.6 cm from the hamper (21 of 21). With the flag the stand command waits, from
# --stop-phase-from-m of the arc left, for the left ankle planted (slower than STOP_PHASE_PLANTED_M_S) at least
# STOP_PHASE_SEP_M ahead of the right one moving forwards slower than STOP_PHASE_SWING_M_S; at STOP_PHASE_LAST_M left it
# stands anyway. In a good phase it walks on to DOCK_FINAL_M unless the right foot starts its swing (forwards faster than
# STOP_PHASE_LIFT_M_S): a slow walk paused 0.6 s in double support, the good phase passed 0.14-0.22 m short, the right
# foot then landed 27 cm ahead and the stand at the arc's end took the left one 12 cm past the stance.
STOP_PHASE_SEP_M, STOP_PHASE_PLANTED_M_S, STOP_PHASE_SWING_M_S, STOP_PHASE_LAST_M = .08, .1, .5, .0
STOP_PHASE_LIFT_M_S = .2
WALK_STALL_S, WALK_STALL_M = 3., .03  # v35: the planner walk's stall fallback (pelvis moved under 3 cm in 3 s)
STOP_PHASE_WAIT_S = 1.5  # v32 (--stop-phase-wait): seconds in the stop-phase window before the stand is sent anyway
# v31 (--stop-phase-predict): after the stand command the pelvis went on 5-9 cm when the right foot was lifting from
# behind (it stepped alongside) and back 2-5 cm when it was planted (SONIC drew the left foot back); from the first
# docking check of 155 runs the grasp is reachable up to 8.4 cm short and the hamper 2 cm clear up to 4.2 cm past. The
# stand command goes when the predicted end lands in that band, the distance to the stance along the facing: a foot
# lifting from behind the planted other one (right, or left mirrored) within STOP_A_RANGE_M, both planted (right behind)
# within STOP_B_MAX_M, anyway at STOP_FORCE_M.
STOP_A_RANGE_M, STOP_B_MAX_M, STOP_FORCE_M = (.035, .14), .035, -.02
# Lifting: forwards at STOP_LIFT_V_M_S or the ankle STOP_LIFT_Z_M above its standing height (at 0.05 m/s and 1-2 cm the
# foot had not lifted: the pelvis stayed and the arrival was 9-10 cm short); planted: under STOP_PLANTED_Z_M.
STOP_LIFT_V_M_S, STOP_LIFT_Z_M, STOP_PLANTED_Z_M = .15, .025, .01
# The lift counts from behind the left foot once a good phase was seen, whatever the gap: a short step's 8.4 cm shrank to
# 6 cm as the right foot lifted, the walk went on, the right foot landed 23 cm ahead and the stand at the arc's end put
# the left hip into the hamper.
# Arriving, the walk slows like a person over the last ARRIVE_M of the arc (about two steps), linearly down to
# ARRIVE_SPEED_M_S: at 0.5 m/s at the end the robot slid two steps on after the stand command and stopped 18 cm past
# the stance, at 0.24 m/s 1.7 cm from it; at 0.15 m/s SONIC marched in place 0.15 m
# short for 16 s.
ARRIVE_M, ARRIVE_SPEED_M_S = .5, .25
# Arc walk (step like a person, every swing foot landing ahead of the other): SONIC SLOW_WALK at
# 0.4 m/s gave full steps (landing foot 0.27 m ahead of the other, median; 0.25 m/s: 0.13 m, half steps); 0.6 and
# 0.8 m/s overshot the arc's waypoints and circled. The arc is tracked by pure pursuit from the position PREDICT_S
# ahead along the current command (SONIC turns late) towards the point PURSUIT_LOOKAHEAD_M ahead on the arc. Without
# prediction, waypoint chasing swung the pelvis 0.23 m out towards the bed, pursuit 0.5 m ahead 13 cm,
# and 0.8 m ahead cut 9 cm in towards the table (left hand and elbow over its top). Predicting
# from the measured velocity followed the body's step sway: heading swung -30..+59 deg and the robot fell at the
# hamper.
WALK_SPEED_M_S, PURSUIT_LOOKAHEAD_M, PREDICT_S = .4, .35, .5  # pursuit cuts bends by about L^2 k / 8: the table is
# inside the bend round it (0.5 m ahead: 11 cm towards the table)
# The walk's reference arc: right round the side table through the middle of its gap to the bed, then left to the
# stance (one cubic, the expert's right-then-left turn). Scene measurements: side table top radius (collision) and the
# bed's north edge: the room collision's bed boxes end at y -3.943 and the scan has no splat above 3 cm north of
# -3.95 (the -3.77 used until then was 17 cm short). The gap is 0.67 m: walking with the planner's arm
# swing the hands reach 0.27 m out at 0.51 m height (table top 0.582 m), the right ankle 0.19 m.
TABLE_RADIUS_M, BED_EDGE_Y = .2135, -3.943
# The middle point sits ARC_TOWARD_BED_M south of the gap's middle (negative: north). With the free 45-50 deg arrival,
# 0 left the left elbow 6.7 cm from the table top's edge and the right foot about 10 cm from the bed collision
# (tracking error p95 11 cm), 0.03 was used until the 20 deg arrival (scan above).
# With the 0.22 m stance, -0.007 kept 7.3 cm from the table top and 6.1 cm foot room to the bed on the scan, but walked
# the left hand to 0.9-1.5 cm of the table top while the ankles kept 13.5-16.8 cm from the bed collision:
# 3 cm further towards the bed.
ARC_TOWARD_BED_M = .023
ARC_PAST_TABLE_M = .25      # the arc's middle point: this far east of the table centre, in the middle of the gap; 0.25 m
# keeps the arc 0.57 m from the table centre (0.13: 0.525 m, where the bend back to the stance passes the table)
WALK_HANDOFF_M = .35        # the stream hands over to the planner this close to the stance
GAP_RADIUS_M = .04          # cloth vertices this close to the thumb-finger gap centre count as in the hand
# Off the hook: the hand rises to LIFT_BELOW_HOOK_M under the hook while pulling PULL_OUT_M along the bisector of
# "towards the pelvis" and the hook tip's direction ("up, and towards itself"); the garment leaves the hook only when
# its top clears the branch or slides past the tip (hook friction, eai_cloth_runtime.HookSupport). Pulling towards the
# pelvis it came off with the hand at 1.32-1.35 m, along the bisector at 1.20 m (but
# 0.35 m out and 0.38 m right of the pelvis, beyond what SONIC tracked). Lift and carry constrain the hand position
# only (the wrist keeps its grasp angles): holding the grasp orientation up to 1.34 m bent the wrist pitch to 58-74 deg
# and in the carry to 83-86 deg and the wrist yaw to its -90 deg limit.
PULL_OUT_M, LIFT_BELOW_HOOK_M = .20, .04
# Hand height crossing to the hamper, and where it lets go: over the bag's front half, low enough that the hanging
# garment's lower half is below the rim (0.583 m). Over the centre the garment leant on the other one, whose hem
# hangs in the bag's back half, and stood up to the rim (59% inside); at 0.95 m its hem
# caught on the bag's front rim.
CARRY_Z, LOWER_Z = 1.05, .85
# v31 (--carry-over): the garment held by its edge hangs 0.45-0.53 m below the hand after the lift; carried at CARRY_Z
# its lowest part dragged over the hamper's rim and trailed 12-17 cm behind the hand, ended draped on the near rim (in
# the opening under half of it) and stayed there or on the fingers after the release (gx2/gx5: 9 of 13). Over the rim
# with CARRY_CLEAR_M under the garment (hand at most CARRY_Z_MAX) as the carry's middle point, over CARRY_OVER_S.
# --carry-center: to that point in CARRY_TOP_S, a CARRY_HOVER_S hover, then straight down in CARRY_DOWN_S with the
# measured garment (the middle of the hand and its lowest 30 %) moved over the opening's centre (at most
# CARRY_CORRECT_MAX_M), the lowest part DROP_BELOW_RIM_M inside (hand at least LOWER_Z_MIN). A 1.0 s descent tracked at
# 0.8-0.9 m/s turned the fingers from up to down in 0.3 s; the garment slid from the fingertips onto the thumb's base,
# stayed on it when the hand opened or was lost.
CARRY_CLEAR_M, CARRY_Z_MAX, CARRY_OVER_S = .06, 1.20, 3.6
CARRY_TOP_S, CARRY_HOVER_S, CARRY_DOWN_S = 2.2, .3, 1.8
CARRY_CORRECT_MAX_M, DROP_BELOW_RIM_M, LOWER_Z_MIN = .10, .08, .78
# Drop point: the bag centre moved DROP_TOWARD_M towards the robot and DROP_RIGHT_M to its right, in front of the right
# shoulder, so the forearm (the wrist keeps its grasp angles) points the fingers forward into the bag and tipping them
# down lets the cloth slide off their tips. Straight in front of the bag centre the fingers pointed left (0.56, 0.83),
# tipped down-left, the cloth stayed on the hand and was dragged over the front rim (36 % inside).
# Among DROPS (DROP_RIGHT_M, LOWER_Z) the one whose carry, fingertip tip and withdrawal keep the largest planned clearance
# at the measured stance: tipped down 60 deg from 0.85 m the ring finger reached the bag's right rim (0.3 cm).
DROPS = [(.10, .85), (.10, .90), (.07, .85), (.07, .90)]
DROP_TOWARD_M, DROP_RIGHT_M = .05, DROPS[0][0]
# Release: the open hand points its fingers RELEASE_TILT_DEG down into the bag (away from the robot) with the wrist
# pitch and yaw alone (at most WRIST_USE of their ranges; arm and waist stay) so the cloth slides off their tips, holds RELEASE_HOLD_S, then rises WITHDRAW_UP_M straight
# out of the cloth and goes back the way it was raised. A 6-D hand-orientation target for the tilt put the wrist pitch at
# its 91 deg limit and leant the waist 12 deg, swinging the hanging left hand 12 cm into the bag's opening (0.3 cm
# from it), and backing out along the fingers dragged the cloth over the front rim (46 % inside); backing out
# while tilting 30 deg dragged it too (14-22 vertices at the hand).
RELEASE_TILT_DEG, RELEASE_HOLD_S, WRIST_USE = 60., .5, .8
# The tip takes RELEASE_TILT_S: in 0.6 s SONIC's wrist lagged 13-22 deg and the outer loop's catch-up took the little
# finger to 0.5-1.7 cm of the bag's right rim where 6.4-7.5 cm were planned.
RELEASE_TILT_S = 1.2
# v31 (--palm-advance-once): the palm check advanced in steps aimed 1.5 cm short of the cloth, 0.4 s + 5 s/m each
# plus a 0.2 s hold; pushing the cloth ahead it took 2 steps and 1.3 s for 2.4 cm, the hand lingering at the
# garment. One move to PALM_ONCE_TARGET_M from the measured gap, 0.25 s + 4 s/m, no hold.
PALM_ONCE_TARGET_M = .012
# v31 (--release-slide): after the palm-down release the opened hand still held the garment draped over the fingers'
# backs or the thumb (fingers about level, friction 1.0) and the withdrawal dragged it 1-2 s (gx9, gx11: 6 of 12); the
# wrist then flexes RELEASE_SLIDE_FLEX_DEG more (at most RELEASE_SLIDE_MAX_FLEX_DEG, a person's comfortable flexion is
# 50) in the direction that points the fingers down, over RELEASE_SLIDE_S, and holds until no cloth is within 3 cm of
# the hand (at most RELEASE_SLIDE_WAIT_S) before withdrawing. Not effective: the vertices on the hand went 10 -> 8,
# 17 -> 15, 21 -> 19; not in the expert flags.
RELEASE_SLIDE_FLEX_DEG, RELEASE_SLIDE_MAX_FLEX_DEG, RELEASE_SLIDE_S, RELEASE_SLIDE_WAIT_S = 25., 45., .8, 1.2
# A whole-arm tip of the fingers 45-60 deg down (the hand in place) was tried and removed (gx14/gx15: the garment
# stayed, 10 -> 13 and 23 -> 14 vertices on the hand, the measured wrist flexion reaching 70-73 and deviation 38-41
# deg): the garment is woven between the parallel fingers and hangs from them, not from a slope too shallow.
WITHDRAW_UP_M = .12
HANDS_OPEN = np.zeros(6)    # vendor open (thumb yaw 0): both hands while walking empty-handed
# The grasping hand (--hand; the real demonstrations take the black garment with the LEFT hand) and the
# free one; LAT: the sign of the lateral offsets written for the right hand (outwards = -y of the robot), -1 mirrors
# them; ARM: the grasping arm's joints (RIGHT_ARM's names with the hand's prefix); the INSPIRE joint names of the
# grasping hand (HAND_DRIVEN, HAND_COUPLED) take its prefix in main.
GRASP, FREE, LAT = 'right', 'left', 1.
ARM = []  # filled in main


def side_joints(values, side):
    """A joint dict written for the left arm (`left_*` keys) for `side`: the prefix changed, roll and yaw mirrored."""
    out = {}
    for name, value in values.items():
        key = name.replace('left_', f'{side}_', 1) if name.startswith('left_') else name
        out[key] = -value if side == 'right' and name.endswith(('roll_joint', 'yaw_joint')) else value
    return out
# The real demonstrations' arms at frame 0 (`observation.state` 15:22 and 29:36, mean over the 30 episodes, sd
# 0.02-0.09 rad): the teleop rest pose the policy's first frames show, so the sim data start as the real ones.
# --start-arms real.
REAL_START_ARMS_RAD = {
    'left_shoulder_pitch_joint': .408, 'left_shoulder_roll_joint': .193, 'left_shoulder_yaw_joint': -.023,
    'left_elbow_joint': -.186, 'left_wrist_roll_joint': -.611, 'left_wrist_pitch_joint': -.045, 'left_wrist_yaw_joint': .065,
    'right_shoulder_pitch_joint': .348, 'right_shoulder_roll_joint': -.182, 'right_shoulder_yaw_joint': .148,
    'right_elbow_joint': -.05, 'right_wrist_roll_joint': .527, 'right_wrist_pitch_joint': -.201, 'right_wrist_yaw_joint': .063}
DOCK_BAG_CLEAR_M = .02      # v28 (--dock-graspable): the robot's closest point at least this far from the hamper
# v32 (--dock-axis-reach): a corrective step back at this speed. SONIC's steps come whole: asked for 8 cm it stepped 12 cm
# on at 0.17 m/s and 21 at 0.25, and back 10.6 at 0.25 and 13.6 at 0.35; back at 0.17 it marched in place for 11 s
# (gx37). The docking band is about 12 cm wide (-4.2..8.4 cm short), so one step brings an arrival outside it in.
DOCK_BACK_SPEED_M_S = .3
DOCK_STEP_M = .04  # v32: the pelvis this far along before the stand command; the step it began completes
# v32: a corrective step on at this speed: at 0.17 m/s SONIC swayed without stepping for 3 s, four times in one run;
# at 0.20 every step began within 0.9 s, 4.4-14.1 cm (gx44, 6 steps; 0.22 and 0.25: 8.5-17 cm)
DOCK_STEP_ON_SPEED_M_S = .2
# v32: on by the stance's distance ahead less DOCK_STEP_SHORT_M (the step under way completes after the stand), within
# [DOCK_STEP_M, DOCK_STEP_MAX_M]: 15.4 cm short, one 8 cm step left it 7.4 short and took three more. No step
# begun after DOCK_STEP_KICK_S: the speed goes up to DOCK_STEP_KICK_SPEED_M_S (a changed command replans; at 0.20 m/s
# one step still swayed 3 s without lifting a foot)
DOCK_STEP_SHORT_M, DOCK_STEP_MAX_M, DOCK_STEP_KICK_S, DOCK_STEP_KICK_SPEED_M_S = .06, .15, 1.2, .25
LEFT_HANG_S = 1.2           # v31 (--left-hang-after-grasp): the left arm's move down to hanging
# v30 (--walk-stop-graspable): over the arc's last WALK_STOP_M the docking check runs every WALK_STOP_TICKS policy ticks
# while walking. SONIC goes on after the stand command: the pelvis moved -11..+19 cm along the walk from the command to
# standing, best predicted by the pelvis speed v at the command, STOP_SLIDE_S*v+STOP_SLIDE_M (residual sd 4.5 cm; 46
# --arc-to-stance runs at 0.02-0.57 m/s); the check is made at that predicted stop. The speed swings
# 0.2-0.8 m/s within a step there: beyond STOP_SLIDE_MAX_M_S (the fitted range) the prediction ran 9-10 cm long.
WALK_STOP_M, WALK_STOP_TICKS = .5, 5
STOP_SLIDE_S, STOP_SLIDE_M, STOP_SLIDE_MAX_M_S = .30, -.055, .5
# v25 (--gaze): the waist's reach for looking (G1 waist pitch and roll +-29.8 deg; leaning further shifted the load
# forward), its lag and its speed: a person turns the head to a falling object over about half a second
GAZE_PITCH_DEG, GAZE_YAW_DEG, GAZE_TAU_S, GAZE_RATE_DEG_S = (-5., 20.), (-30., 30.), .4, 20.


class StageFailure(RuntimeError):
    pass


class StreamingSonic(SonicUpperBody):
    """SonicUpperBody that also streams recorded pose windows (SONIC's streamed-motion mode) and returns to the
    planner, where the upper body follows streamed joint targets again. Standing packets hold `hold_facing` (planner
    frame); SonicUpperBody's fixed [1, 0, 0] would turn a docked robot back to the heading of the mode switch."""
    hold_facing = (1., 0., 0.)

    def send(self, row, velocity):
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_planner_message
        self.arm_ref = (np.asarray(row, float).copy(), np.asarray(velocity, float).copy())
        packet = build_planner_message(mode=0, movement=[0., 0., 0.], facing=list(self.hold_facing), speed=0.,
                                       upper_body_position=np.asarray(row)[self.index].tolist(),
                                       upper_body_velocity=np.asarray(velocity)[self.index].tolist())
        with self.lock:
            self.packet = packet
            self.socket.send(packet)
            self.last_sent = time.monotonic()
        time.sleep(.002)

    def stream(self, window, enter):
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message
        packets = [pack_pose_message(window, topic='pose', version=3)]
        if enter:  # repeated for the first ticks: PUB may drop the very first message
            packets.insert(0, build_command_message(start=True, stop=False, planner=False))
        with self.lock:
            for packet in packets:
                self.socket.send(packet)
            # No resend: a repeated pose window makes SONIC force a catch-up and reset its heading.
            self.packet, self.last_sent = None, time.monotonic()
        time.sleep(.002)

    def walk(self, row, action, yaw0):
        """Planner walking packet; world movement/facing rotated into the planner frame (heading yaw0 at the switch).
        `row` None sends no upper-body targets: SONIC then keeps the planner's own upper body (its human-walk arm
        swing) instead of holding the arms."""
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_planner_message
        to_planner = Rotation.from_euler('z', -yaw0)
        packet = build_planner_message(mode=action['mode'], movement=to_planner.apply(action['movement']).tolist(),
                                       facing=to_planner.apply(action['facing']).tolist(), speed=action['speed_m_s'],
                                       upper_body_position=None if row is None else np.asarray(row)[self.index].tolist(),
                                       upper_body_velocity=None if row is None else [0.]*len(self.index))
        with self.lock:
            self.packet = packet
            self.socket.send(packet)
            self.last_sent = time.monotonic()
        time.sleep(.002)

    def to_planner(self, row):
        """Planner mode; the upper-body planner message goes first so it is fresh when the switch lands."""
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message
        self.send(row, np.zeros_like(row))
        with self.lock:
            self.socket.send(build_command_message(start=True, stop=False, planner=True))
        time.sleep(.002)


def spline_path(ik, posture, pelvis, names, q_start, points, rotation, seconds):
    """Joint rows through task-space waypoints: one cubic spline with zero end velocities (no stops between the
    waypoints), constant hand orientation, waist and arm IK per 20 ms row. Residuals over 1 cm are reported (the
    measured-hand outer loop corrects them); the path is followed regardless and the stage's own check judges the
    result (a 3 cm stop here ended a run at 3.01 cm while lifting to the hook's height, where the
    garment leaves the hook about 16 cm lower). Returns path, poses, worst."""
    from scipy.interpolate import CubicSpline
    points = np.asarray(points, float)
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    spline = CubicSpline(lengths/lengths[-1], points, bc_type='clamped')
    path, poses, q, worst = [], [], np.array(q_start, float), 0.
    for s_ in np.linspace(0., 1., int(seconds*50)+1):
        p_ = spline(s_*s_*(3-2*s_))
        q, perr, rerr = ik.solve(pelvis, names, q, p_, rotation, posture=posture)
        worst = max(worst, perr)
        path.append(q.copy())
        poses.append((p_, rotation))
    if worst > .01:
        print(f'NOTICE path IK residual up to {worst:.4f} m (outer loop corrects)', flush=True)
    return path, poses, round(worst, 4)


def wrist_tip_down(ik, pelvis, names, q, forward, tilt_deg, use):
    """Wrist pitch and yaw only (within `use` of their ranges, arm and waist unchanged) that point the fingers closest to
    `tilt_deg` below the horizontal along `forward` (forward kinematics over a grid). Returns the joint row."""
    target = np.r_[np.cos(np.radians(tilt_deg))*np.asarray(forward[:2], float), -np.sin(np.radians(tilt_deg))]
    ip, iy = names.index(f'{GRASP}_wrist_pitch_joint'), names.index(f'{GRASP}_wrist_yaw_joint')
    best = None
    for pitch in np.linspace(*(use*ik.m.joint(f'{GRASP}_wrist_pitch_joint').range), 25):
        for yaw in np.linspace(*(use*ik.m.joint(f'{GRASP}_wrist_yaw_joint').range), 25):
            q_t = np.array(q, float)
            q_t[ip], q_t[iy] = pitch, yaw
            ik.set(pelvis, names, q_t)
            score = float(ik.pose()[1].apply([0., 1., 0.]) @ target)
            if best is None or score > best[0]:
                best = (score, q_t)
    return best[1]


def wrist_tip_natural(ik, pelvis, names, q, forward, tilt_deg, max_flex_deg=60.):
    """Experimental: like wrist_tip_down, but within a human wrist's comfortable range: the forearm turns (wrist roll,
    pronation, up to 80 deg) and the hand flexes (wrist yaw, up to 60 deg); sideways deviation (wrist pitch) at most
    10 deg. G1's wrist pitch reaches 93 deg of deviation where a person has 20-40 deg."""
    target = np.r_[np.cos(np.radians(tilt_deg))*np.asarray(forward[:2], float), -np.sin(np.radians(tilt_deg))]
    ir, ip, iy = (names.index(f'{GRASP}_wrist_{j}_joint') for j in ('roll', 'pitch', 'yaw'))
    best = None
    for roll in np.radians(np.linspace(-90., 90., 19)):
        for yaw in np.radians(np.linspace(-max_flex_deg, max_flex_deg, 13)):
            for pitch in np.radians((-10., 0., 10.)):
                q_t = np.array(q, float)
                q_t[ir], q_t[ip], q_t[iy] = roll, pitch, yaw
                ik.set(pelvis, names, q_t)
                score = float(ik.pose()[1].apply([0., 1., 0.]) @ target)
                if best is None or score > best[0]:
                    best = (score, q_t)
    return best[1]


def outline_share(x):
    """v22: share of points inside the hamper's fitted outline (collision_fit.json: radius per angle and height band,
    1 cm allowance) at its registered pose."""
    import json as json_
    fit = json_.loads((REPO_ROOT/'assets/bundles/user/beige_hamper_001/BeigeHamper_Newton/collision_fit.json').read_text())
    ang, zl, radii = np.asarray(fit['angles']), np.asarray(fit['z_levels']), np.asarray(fit['radii'])
    bag = [i for i in eai_cloth_runtime.clothes_layout(read_config('eai_room_fridge_001'))['instances']
           if i['name'] == 'beige_hamper'][0]
    local = Rotation.from_euler('z', bag['rotation_deg'][2], degrees=True).inv().apply(np.asarray(x, float)-np.asarray(bag['position_m'], float))
    th = np.arctan2(local[:, 1], local[:, 0])
    j = np.clip(np.searchsorted(zl, np.clip(local[:, 2], zl[0], zl[-1])), 0, len(zl)-1)
    ai = np.argmin(np.abs(np.angle(np.exp(1j*(th[:, None]-ang[None])))), axis=1)
    return float(np.mean((np.hypot(local[:, 0], local[:, 1]) < radii[j, ai]+.01) & (local[:, 2] < zl[-1]+.02)))


def wrist_palm_down(ik, pelvis, names, q, forward, max_roll_deg=80., max_flex_deg=30.):
    """v18: release orientation with the palm facing down (the cloth falls out of the opening hand: with the hand-cloth
    friction at 1.0 it does not slide off fingers tipped 30 deg), mostly by turning the
    forearm (wrist roll up to `max_roll_deg`), flexion up to `max_flex_deg`, deviation at most 10 deg; the fingers
    leaning towards `forward` and down break ties. Palm normal: -x of the hand frame (the grasp gap's side)."""
    target = np.r_[np.cos(np.radians(30.))*np.asarray(forward[:2], float), -np.sin(np.radians(30.))]
    ir, ip, iy = (names.index(f'{GRASP}_wrist_{j}_joint') for j in ('roll', 'pitch', 'yaw'))
    best = None
    for roll in np.radians(np.arange(-max_roll_deg, max_roll_deg+1e-6, 10.)):
        for yaw in np.radians(np.linspace(-max_flex_deg, max_flex_deg, 7)):
            for pitch in np.radians((-10., 0., 10.)):
                q_t = np.array(q, float)
                q_t[ir], q_t[ip], q_t[iy] = roll, pitch, yaw
                ik.set(pelvis, names, q_t)
                r = ik.pose()[1]
                score = float(-LAT*r.apply([1., 0., 0.])@np.array([0., 0., -1.]))+.25*float(r.apply([0., 1., 0.])@target)  # the palm normal: -x_h (right), +x_h (left)
                if best is None or score > best[0]:
                    best = (score, q_t)
    return best[1]


def wrist_naturalness(q, names):
    """Experimental: how far a right-arm state's wrist is from a person's comfortable range (1 = at the edge):
    deviation (G1 wrist pitch) 15 deg, flexion (wrist yaw) 40 deg, forearm rotation (wrist roll) 60 deg."""
    roll, pitch, yaw = (abs(np.degrees(q[names.index(f'{GRASP}_wrist_{j}_joint')])) for j in ('roll', 'pitch', 'yaw'))
    return max(pitch/15., yaw/40., roll/60.)


def solve_position(ik, pelvis, names, q, position, posture, iterations=60, damping=.05, gain=.2):
    """DLS to the hand position only; the null space (orientation included) is pulled towards `posture`
    (joint -> angle), so the wrist keeps the posture's angles instead of a fixed hand orientation."""
    import mujoco
    q = np.array(q, float)
    idx = [names.index(n) for n in ik.joints]
    target = np.array([posture.get(n, q[i]) for n, i in zip(ik.joints, idx)])
    for _ in range(iterations):
        ik.set(pelvis, names, q)
        e = position-ik.pose()[0]
        jp, jr = np.zeros((3, ik.m.nv)), np.zeros((3, ik.m.nv))
        mujoco.mj_jacBody(ik.m, ik.d, jp, jr, ik.body)
        j = jp[:, ik.dofs]*ik.weights
        pinv = j.T @ np.linalg.inv(j @ j.T+damping**2*np.eye(3))
        step = ik.weights*(pinv @ e+(np.eye(len(idx))-pinv @ j) @ (gain*(target-q[idx])/ik.weights))
        q[idx] = np.clip(q[idx]+step, ik.ranges[:, 0], ik.ranges[:, 1])
        if np.linalg.norm(e) < 1e-4 and np.abs(step).max() < 1e-4:
            break
    ik.set(pelvis, names, q)
    return q, float(np.linalg.norm(position-ik.pose()[0]))


def position_path(ik, posture, pelvis, names, q_start, points, seconds, notice=True):
    """Joint rows through task-space waypoints (one clamped cubic, as spline_path) with the hand position only;
    the hand orientation each row ends up with is the planned one the outer loop tracks. Returns path, poses, worst."""
    from scipy.interpolate import CubicSpline
    points = np.asarray(points, float)
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    spline = CubicSpline(lengths/lengths[-1], points, bc_type='clamped')
    path, poses, q, worst = [], [], np.array(q_start, float), 0.
    for s_ in np.linspace(0., 1., int(seconds*50)+1):
        p_ = spline(s_*s_*(3-2*s_))
        q, perr = solve_position(ik, pelvis, names, q, p_, posture)
        worst = max(worst, perr)
        path.append(q.copy())
        poses.append(ik.pose())
    if worst > .01 and notice:
        print(f'NOTICE path IK residual up to {worst:.4f} m (outer loop corrects)', flush=True)
    return path, poses, round(worst, 4)


# Right hand: the six driven INSPIRE joints (RIGHT_OPEN / HAND_CLOSED order) and the MJCF's coupled joints with their
# ratios (equality constraints, which forward kinematics does not apply).
HAND_DRIVEN = ['right_hand_thumb_yaw_joint', 'right_hand_thumb_pitch_joint', 'right_hand_index_joint',
               'right_hand_middle_joint', 'right_hand_ring_joint', 'right_hand_pinky_joint']
HAND_COUPLED = [('right_hand_thumb_intermediate_joint', 1, 1.1425), ('right_hand_thumb_distal_joint', 1, .8578),
                *((f'right_hand_{f}_intermediate_joint', i, 1.1169) for i, f in enumerate(('index', 'middle', 'ring', 'pinky'), 2))]


# v32 (--wrist-human-range): G1 right wrist pitch range for the planner (deg): the hand turns in the palm's plane,
# positive towards the little finger (ulnar). A person's normal range is 20 radial, 30 ulnar (AAOS); inside it by the
# measured wrist's lag behind the sent one under the garment's load: radial up to 5 deg while lifting it off the hook
# (sent 16, measured 21.2; sent 21, measured 23.7), ulnar 3 deg at the release (sent 22, measured 25).
WRIST_DEVIATION_DEG = (-12., 26.)
RIGHT_OPEN_FULL = RIGHT_OPEN.copy()  # v32: the open grasping hand with every finger open (RIGHT_OPEN may be tucked)
CLOSE_FORCE_PARTS = {1: 'thumb', 2: 'index', 3: 'middle', 4: 'ring', 5: 'pinky'}  # v32: driven joint -> hand part
CLOSE_SETTLE_TICKS, CLOSE_MORE_S = 10, 1.
# v32 (--grip-hold-force): the hold closes at most this much past where the close settled (rad): 0.13-0.17 kept the
# garment; unbounded, the index closed to its limit 1.344 and the garment was threaded on it
GRIP_HOLD_MORE_RAD = .25  # v32 (--close-force-limit): held this many 20 ms ticks; regulation after the ramp


def hand_joints(drive):
    """Joint names and values of the right hand for a driven-joint vector (RIGHT_OPEN, HAND_CLOSED, ...)."""
    drive = np.asarray(drive, float)
    return HAND_DRIVEN+[n for n, _, _ in HAND_COUPLED], np.r_[drive, [drive[i]*k for _, i, k in HAND_COUPLED]]


class Clearance:
    """Planned robot states against the props' collision shapes (eai_prop_clearance clouds) at their current poses:
    the smallest distance per prop and the robot body closest to it, with the right hand at `hand` (driven joints;
    default open, thumb not turned). Evidence for each planned motion and the choice between candidates, not a stop.
    Without the hand joints the turned thumb was missing: the stand came 2.7-3.6 cm from it while closing.
    Only the bodies the planned waist and arm joints move (from waist_yaw_link up): standing 0.13 m from the hamper the
    left hip, 4.9 cm from it in every candidate, set every margin and the drop choice could not tell the hand's (the
    right little finger came to 0.6 cm of the rim). The post-run audit covers the whole robot."""

    def __init__(self, mjcf, config, labels):
        m, robot = robot_clouds(mjcf)
        def moved(i):
            while i > 0 and m.body(i).name != 'waist_yaw_link':
                i = int(m.body_parentid[i])
            return i > 0
        self.robot = {name: pts for name, pts in robot.items() if moved(m.body(name).id)}
        self.props = prop_clouds(config)
        self.index = {key: labels.index(label) for key, (label, _, _) in self.props.items()}

    def __call__(self, ik, pelvis, names, rows, body_q, every=5, hand=None):
        hand_names, hand_values = hand_joints(np.zeros(6) if hand is None else hand)
        trees = {}
        for key, (_, pts, _) in self.props.items():
            pose = body_q[self.index[key]]
            trees[key] = cKDTree(Rotation.from_quat(pose[3:7]).apply(pts)+pose[:3])
        best = {key: (np.inf, '') for key in trees}
        for q in list(rows[::every])+[rows[-1]]:
            ik.set(pelvis, names+hand_names, np.r_[q, hand_values])
            parts = []
            for name, pts in self.robot.items():
                b = ik.m.body(name).id
                parts.append((name, pts @ ik.d.xmat[b].reshape(3, 3).T+ik.d.xpos[b]))
            allpts = np.vstack([p for _, p in parts])
            owner = np.concatenate([[n]*len(p) for n, p in parts])
            for key, tree in trees.items():
                d, _ = tree.query(allpts)
                k = int(np.argmin(d))
                if d[k] < best[key][0]:
                    best[key] = (float(d[k]), owner[k])
        return {key: dict(min_m=round(v[0], 3), robot_body=v[1]) for key, v in best.items()}


def wrist_bend(ik, pelvis, names, q):
    """Experimental: angle (deg) between the forearm (elbow to wrist) and the open fingers (wrist to the finger middles)."""
    hand_names, hand_values = hand_joints(RIGHT_OPEN)
    ik.set(pelvis, names+hand_names, np.r_[q, hand_values])
    pos = lambda n: ik.d.xpos[ik.m.body(n).id].copy()
    elbow, wrist = pos(f'{GRASP}_elbow_link'), pos(f'{GRASP}_wrist_yaw_link')
    tips = np.mean([pos(f'{GRASP}_hand_{f}_intermediate') for f in ('index', 'middle', 'ring', 'pinky')], 0)
    fore, fingers = (wrist-elbow)/np.linalg.norm(wrist-elbow), (tips-wrist)/np.linalg.norm(tips-wrist)
    return float(np.degrees(np.arccos(np.clip(fore@fingers, -1., 1.))))


def pose_window(ep, rows, k):
    """Protocol-v3 pose window for policy tick k: recorded frames k-4..k (clipped), as eai_real_replay.py."""
    ks = [min(max(j, 0), len(rows)-1) for j in range(k-WINDOW+1, k+1)]
    r = rows[ks]
    joint_pos = np.zeros((WINDOW, 29))
    joint_pos[:, [23, 25, 27]] = ep['left_wrist'][r]
    joint_pos[:, [24, 26, 28]] = ep['right_wrist'][r]
    return {'smpl_pose': ep['smpl_pose'][r].astype(np.float32), 'smpl_joints': ep['smpl_joints'][r].astype(np.float32),
            'body_quat_w': ep['body_quat_w'][r].astype(np.float32), 'joint_pos': joint_pos,
            'joint_vel': np.zeros((WINDOW, 29)), 'frame_index': np.arange(k-WINDOW+1, k+1, dtype=np.int64)+WINDOW}


def reference_route(run):
    """Pelvis xy over simulation time from a replay run directory (states.jsonl, metadata.json)."""
    labels = json.loads((run/'metadata.json').read_text())['body_labels']
    pelvis = next(i for i, label in enumerate(labels) if label.endswith('/g1/pelvis'))
    rows = [json.loads(line) for line in (run/'states.jsonl').open()]
    return np.array([r['sim_time'] for r in rows]), np.array([r['body_q'][pelvis][:2] for r in rows])


def arc(start, via, end, end_yaw):
    """One clamped cubic from `start` (x, y, yaw_deg) through `via` to `end`, leaving and arriving along the given
    headings (chord-length parameter). Returns the spline and its parameter length."""
    from scipy.interpolate import CubicSpline
    points = np.array([start[:2], via, end], float)
    knots = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    heading = np.radians(start[2])
    return CubicSpline(knots, points, bc_type=((1, [np.cos(heading), np.sin(heading)]),
                                               (1, [np.cos(end_yaw), np.sin(end_yaw)]))), knots[-1]


def arc_route(reference, spline, length):
    """The walk's steering reference: the arc timed by the reference replay's own progress (standing until it walks,
    then its travelled distance), so the steering window (+-1.5 s) follows the stream along it."""
    times, path = reference
    k = max(1, int(round(.25/np.median(np.diff(times)))))  # speed over 0.5 s
    speed = np.zeros(len(times))
    speed[k:-k] = np.linalg.norm(path[2*k:]-path[:-2*k], axis=1)/(times[2*k:]-times[:-2*k])
    walking = int(np.argmax(speed > .15))
    step = np.r_[0., np.linalg.norm(np.diff(path, axis=0), axis=1)]
    travelled = np.cumsum(np.where(np.arange(len(times)) > walking, step, 0.))
    return times, spline(np.minimum(travelled, length))


def steer(route, t, xy, offset, dt=.02, window_s=1.5):
    """Heading increment (rad) for this tick: pure pursuit on the cross-track error to the route. The route point is
    the nearest one within +-window_s of t, so a robot running behind the reference is not taken as off the route."""
    times, path = route
    near = np.flatnonzero(np.abs(times-t) <= window_s)
    near = near[(near >= 2) & (near < len(times)-2)]
    if len(near) == 0:
        return 0., 0.
    i = int(near[np.argmin(np.linalg.norm(path[near]-xy, axis=1))])
    velocity = (path[i+2]-path[i-2])/(times[i+2]-times[i-2])
    if np.linalg.norm(velocity) < .1:  # standing in the reference: hold the current offset
        return 0., 0.
    tangent = velocity/np.linalg.norm(velocity)
    error = float(np.dot(xy-path[i], [-tangent[1], tangent[0]]))  # left of the route is positive
    desired = float(np.clip(-np.arctan2(error, STEER_LOOKAHEAD_M), -STEER_MAX_RAD, STEER_MAX_RAD))
    return float(np.clip(desired-offset, -STEER_RATE_RAD_S*dt, STEER_RATE_RAD_S*dt)), error


def edge_grasp(cloth, height, facing_yaw, depth, finger_yaw):
    """Right-hand grasp of the garment's right-hand edge as seen from the robot: the open
    hand's thumb-finger gap (fridge-handle geometry, fingers horizontal at `finger_yaw`, palm towards the garment,
    thumb up) centred `depth` inside the rightmost cloth of the vertex band at `height`, so the hand slides along the
    garment's right side and the edge enters the gap."""
    band = cloth[np.abs(cloth[:, 2]-height) < .03]
    if len(band) < 6:
        raise StageFailure(f'garment has no cloth near {height:.2f} m')
    right = np.array([np.sin(facing_yaw), -np.cos(facing_yaw)])  # the robot's right
    edge = band[np.argmax(band[:, :2] @ (LAT*right))]  # the right hand's edge, or the left hand's
    inward = band[:, :2].mean(0)-edge[:2]
    gap = np.r_[edge[:2]+depth*inward/np.linalg.norm(inward), height]
    p_grasp, r_grasp = hand_target(gap, np.array([np.cos(finger_yaw), np.sin(finger_yaw)]), GRASP, True)
    return p_grasp, r_grasp, gap


def docking_stance(centre, yaw_deg, half, side=-1.):
    """Stance in front of the bag (its room side, -x) facing its centre: FRONT_GAP_M from the registered outer box and
    FRONT_RIGHT_M to the right (side -1, -y: green garment) or left (side +1: black garment) of its centre line.
    Returns the stance and the facing (rad)."""
    half = np.abs(Rotation.from_euler('z', yaw_deg, degrees=True).as_matrix()[:2, :2]) @ np.asarray(half, float)[:2]
    centre = np.asarray(centre, float)[:2]
    stance = centre+[-half[0]-FRONT_GAP_M, side*FRONT_RIGHT_M]
    return stance, float(np.arctan2(*(centre-stance)[::-1]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--episode', type=Path, default=REPO_ROOT/'assets/bundles/user/eai_clothes_task_001/ep53.npz')
    p.add_argument('--start', nargs=3, type=float, default=(-2.25, -3.058, 0.), metavar=('X', 'Y', 'YAW_DEG'),
                   help='on the line through the side table and the stand, facing the wall (real episodes 10-97)')
    p.add_argument('--walk-until-s', type=float, default=0.,
                   help='recorded stream time walked before the planner (default 0: the planner walks the whole arc, '
                        'user 2026-10-19, most repeatable). The operator reaches for the garment from about 8.5 s: later '
                        'frames lean and reach, and the robot, still beside the side table, stumbled into the bed, '
                        'eai_clothes_pick_101827); the planner walks the rest of the arc')
    p.add_argument('--reference-run', type=Path,
                   default=REPO_ROOT/'assets/bundles/user/eai_clothes_task_001/ep53_reference_run',  # the ep53 replay run
                   help='collision-free replay of the episode whose pelvis path the walk is steered onto')
    p.add_argument('--no-steer', action='store_true', help='open-loop walk (no heading increments)')
    p.add_argument('--garment', default='GreenLinen')
    p.add_argument('--grasp-z', type=float, default=1.02, help='preferred grasp height on the garment (m)')
    p.add_argument('--approach-back-m', type=float, default=.10)
    p.add_argument('--friction', type=float, default=1., help='hand-cloth friction (not calibrated)')
    p.add_argument('--port', type=int, default=None, help='SONIC planner-input ZMQ port (default: this run\'s controller endpoint)')
    p.add_argument('--side', choices=('right', 'left'), default='right',
                   help='round the side table on its right (green garment) or left (black garment; arc mirrored)')
    p.add_argument('--walk-only', action='store_true', help='stop at the docking stance (path check, no grasp)')
    p.add_argument('--walk-speed', type=float, default=WALK_SPEED_M_S, help='planner speed along the arc (m/s, SLOW_WALK 0.1-0.8)')
    p.add_argument('--at-stance', action='store_true',
                   help='start AT_STANCE_BACK_M behind the arc\'s end, facing the hamper, and walk straight in: the '
                        'arrival and the pick without the route (starting at the stance with the standing arms, they '
                        'came down through the hamper, eai_clothes_pick_101715)')
    p.add_argument('--walk-in', type=float, default=WALK_IN_M,
                   help='straight walk from the arc\'s end to the grasp stance (m; 0: grasp where the arc ends)')
    p.add_argument('--at-stance-back', type=float, default=AT_STANCE_BACK_M,
                   help='with --at-stance: start this far behind the arc\'s end (m)')
    p.add_argument('--fine-speed', type=float, default=0., help='experimental small-step walk-in speed (m/s; 0: off)')
    p.add_argument('--fine-stop', type=float, default=.02, help='stand this far before the stance (m)')
    p.add_argument('--fine-tolerance', type=float, default=.03, help='walk-in again while further off (m)')
    p.add_argument('--fine-tries', type=int, default=4)
    p.add_argument('--fine-continuous', action='store_true', help='no stop at the arc\'s end: walk on into the small steps')
    p.add_argument('--fine-correct-speed', type=float, default=0., help='speed of corrections from standing (0: --fine-speed)')
    p.add_argument('--fine-lateral-tolerance', type=float, default=0., help='lateral tolerance (0: --fine-tolerance)')
    p.add_argument('--fine-axis-only', action='store_true', help='corrections only along the facing; sideways via the line behind')
    p.add_argument('--fine-switch-m', type=float, default=0., help='small steps (--fine-speed) over the arc\'s last metres (0: old ramp)')
    p.add_argument('--face-max-off-deg', type=float, default=0., help='facing at most this far off the travel direction (0: no limit)')
    p.add_argument('--e-back', type=float, default=0., help='arc ends this far behind the stance; stop, turn, walk in (0: off)')
    p.add_argument('--fine-first-short', type=float, default=0., help='first small-step move aims this far short of the stance (m)')
    p.add_argument('--fine-tolerance-far', type=float, default=0., help='along tolerance short of the stance (0: --fine-tolerance)')
    p.add_argument('--grasp-min-clearance', type=float, default=0., help='least wrist bend among grasps this clear (m; 0: most clearance)')
    p.add_argument('--dock-calm-ticks', type=int, default=25, help='still ticks that end a stand in docking')
    p.add_argument('--dock-turn-update-ticks', type=int, default=50, help='ticks between facing updates while turning in place')
    p.add_argument('--fast-hand', action='store_true', help='shorter holds in the hand stages, open as soon as measured open')
    p.add_argument('--tuck-near-m', type=float, default=0., help='tuck the left arm within this of the side table (m; 0: off)')
    p.add_argument('--tuck-ahead-m', type=float, default=0., help='tuck: also the hanging hand this far ahead along the arc '
                   '(anticipation; 0: the current pose only, v7)')
    p.add_argument('--tuck-posture', choices=('v7', 'soft'), default='v7', help='tuck posture (soft: v8)')
    p.add_argument('--release-wrist-free', action='store_true', help='no outer-loop wrist correction while releasing')
    p.add_argument('--tuck-from-walk', action='store_true', help='v9: arms held from the tuck at their mean walking posture '
                   '(last second of the planner swing), not hanging; hanging again over the arc\'s held last stretch')
    p.add_argument('--tuck-hysteresis-m', type=float, default=0., help='v9: a tucked arm stays until the table is this much '
                   'further than the tuck start')
    p.add_argument('--release-withdraw-arm', action='store_true', help='v9: release withdraw by shoulder and elbow, wrist held')
    p.add_argument('--grasp-depths', default='.03,.04,.02', help='2026-11-12: the edge depths (m, comma list, in this '
                   'order of preference among equals) the grasp search tries; deeper puts the edge across all four '
                   'fingers into the palm (owner: the whole hand must hold the garment)')
    p.add_argument('--grasp-prefer-depth', type=float, default=0., help='v10: among secure, clear grasps prefer this edge '
                   'depth (m; 0: off). Of 30 v6-v9 grasps, 8 failed, all without palm contact: 5 of 8 at 0.04 m, 3 of 22 at 0.03 m')
    p.add_argument('--lower-wrist-in-ik', action='store_true', help='v11: lower the hand with the wrist already on its way '
                   'to neutral in every row\'s shoulder-elbow IK (it was neutralised after the IK, which had placed the arm for the '
                   'release wrist: the arm swung out sideways and back, shoulder pitch up to +58 deg)')
    p.add_argument('--lower-direct', action='store_true', help='v11: after the release the arm drops straight to hanging (one '
                   'smooth joint blend, 1.6 s) when that keeps 2 cm from the hamper and the stand; the way back by READY and '
                   'RAISE_VIA bent the elbow past 90 deg with the shoulder 34-58 deg back and swung the forearm out sideways')
    p.add_argument('--lower-side', action='store_true', help='v13: with --lower-direct, when the straight drop passes the '
                   'hamper rim closer than 2 cm, first move the hand beside the bag (LOWER_SIDE_POINTS, wrist to neutral), then drop')
    p.add_argument('--pre-settle-s', type=float, default=0., help='v16: before the first recorded frame, the garments hang '
                   'awake this long in this runtime (robot standing), then freeze at rest: the start-up settle pins the top '
                   'fixed, the hook lets it rise and slide, so a garment woken by the hand sagged about 2 cm and its splats '
                   'moved 3 cm off the hook (eai_clothes_pick_fine_133738 at 16.65 s)')
    p.add_argument('--palm-check-m', type=float, default=0., help='v17: before closing, the cloth must be this close to the '
                   'palm (collision surface); further, the hand slides on along the fingers (0: off). Of 42 grasps all 9 '
                   'failed holds started 3.1-7.0 cm from the palm, the held ones mostly 1.0-3.6 cm')
    p.add_argument('--palm-advance-max-m', type=float, default=.03, help='v17: at most this much further along the fingers')
    p.add_argument('--release-back-m', type=float, default=0., help='v17: after the tip, withdraw first this far back '
                   'along the fingers (out from under the cloth), then rise half of WITHDRAW_UP_M (0: straight up, as before)')
    p.add_argument('--carry-over', action='store_true', help='v31: the carry\'s middle point high enough for the garment to '
                   'clear the hamper\'s rim by CARRY_CLEAR_M, the carry over CARRY_OVER_S')
    p.add_argument('--carry-over-s', type=float, default=None, help='v31: --carry-over\'s duration (CARRY_OVER_S 3.6 s): '
                   'at its 0.4 m/s the hanging garment swung round the fist as the carry began and wrapped the fingers '
                   '(fingertip contacts 6 -> 12-13; the garment then stayed on the opened hand: 033540, 034250)')
    p.add_argument('--carry-center', action='store_true', help='v31: with --carry-over, up to that point, hover '
                   'CARRY_HOVER_S, then straight down with the measured garment over the opening\'s centre (CARRY_*); '
                   'with a 1.0 s descent 0 of 6 (gx7), the 1.8 s descent untested')
    p.add_argument('--palm-advance-once', action='store_true', help='v31: the palm check advances once to '
                   'PALM_ONCE_TARGET_M from the measured gap, without the per-step hold')
    p.add_argument('--left-hang-out-deg', default='', help='v31: PITCH,ROLL (deg) added to the hanging left shoulder '
                   '(pitch back, roll out): carrying, the hanging left hand swung to 1.1-2.9 cm of the hamper\'s rim '
                   '(012342, 010744, 233631)')
    p.add_argument('--close-pinch', type=float, default=None, help='v31: the grasp closes the thumb, index and middle; '
                   'the ring and little fingers only to this flexion (rad; HAND_CLOSED 1.344): with all four wrapped round '
                   'the garment\'s edge it stayed round the opened fingers like a sleeve, the ring and little fingers '
                   'holding most of it (043404, 034250)')
    p.add_argument('--release-open-opposed', action='store_true', help='v31: the release opens the hand to RIGHT_OPEN '
                   '(the thumb stays opposed, straightened; palm down it points down) instead of HANDS_OPEN (thumb turned '
                   'out, level beside the palm, the garment hanging on it 1.1-1.4 s: 031952, 032552); back to HANDS_OPEN '
                   'as the arm lowers')
    p.add_argument('--waist-pitch-limit-deg', type=float, default=None, help='v31: the docking check\'s and the reach\'s '
                   'forward lean limit (WAIST_PITCH_LIMIT 20 deg; the joint allows 29.8): arrivals 7-8 cm short failed the '
                   '8 mm reach check and took 2-3 corrective steps (024637, 030305)')
    p.add_argument('--hand-cloth-radius-m', type=float, default=None, help='v31: cloth-hand contact at this distance '
                   'from the cloth\'s mid-surface instead of the 2 mm particle radius (linen 0.6 mm thick): the 4 mm coarse '
                   'cloth was squeezed into the 3 mm gaps between the INSPIRE fingers and held by the opened hand')
    p.add_argument('--hand-cloth-parts', default='shells', choices=('shells', 'fingers', 'all'), help='v31: the hand '
                   'shapes --hand-cloth-radius-m applies to: finger shells (pads, tips, thumb, palm 2 mm; the garment still '
                   'hung from the rubber tips, gx27 3 of 6), the four fingers (thumb and palm 2 mm), or all (the pinch '
                   'halved: a garment lost in the carry, 035840)')
    p.add_argument('--close-force-limit', type=float, default=None, help='v32: each finger (and the thumb\'s pitch) closes '
                   'while its cloth contact force (N; eai_cloth_runtime ClothSolver.hand_forces: VBD penalty summed over '
                   'vertex, edge and face contacts; before 2026-10-25 09:20 it took the model\'s stiffness, 1.9 times '
                   'these: the forces quoted below and the runs up to gx44 used 1200 = 630 now) is under this and stops '
                   'while at or over it, as the INSPIRE\'s force-limited grip; with one-way coupling the position-driven fingers closed through the '
                   'garment (the coarse triangles cut by the fingers, the cloth threaded on them: the garment stayed on the '
                   'opened hand, 051058)')
    p.add_argument('--tuck-fingers', type=float, default=None, help='v32: the ring and little fingers stay curled to '
                   'this flexion (rad; HAND_CLOSED 1.344) in the grasping hand (RIGHT_OPEN: the open, the approach, the '
                   'close) and open with the others at the release: a thumb, index and middle pinch, as a person picks '
                   'a garment off a hook. Opened, all four fingers had the garment round them like a sleeve after the '
                   'release, the ring and little fingers holding most of it (043404, 034250; with --close-pinch .35 they '
                   'still reached into the cloth, 051058)')
    p.add_argument('--lower-margin-m', type=float, default=.02, help='v32 (--lower-direct): the planned hamper/stand '
                   'clearance the arm\'s way down needs (beside the bag first: 5 mm less). The plan holds the pelvis still; '
                   'as the arm came down SONIC moved it 2-5 cm towards the bag: planned 2.0-2.5 cm straight down, measured '
                   '0-0.3 cm in 4 of 6 (the hand caught the rim and lifted the hamper 9.5 cm, 070143b); beside the bag the '
                   'plans keep 9-14 cm')
    p.add_argument('--dock-test-moves', default='', help='v32 experiment: after the docking walk, corrective moves along the '
                   'facing by these distances (m, comma separated; at --fine-correct-speed, no stop short), logged in '
                   'fine_dock')
    p.add_argument('--dock-axis-reach', action='store_true', help='v32 (--dock-graspable): corrections are single steps '
                   'along the facing: on by the stance\'s distance ahead where the hand cannot reach (towards the stance '
                   'itself the move took in its 11-16 cm lateral offset, graspable anyway, and SONIC marched in place 12 s, '
                   '045647), back at DOCK_BACK_SPEED_M_S where the body is too close to the bag; no stop short (final 0)')
    p.add_argument('--release-open-withdraw', action='store_true', help='v32 (--release-palm-down): the hand opens as it '
                   'starts drawing out (back along the fingers, then up) instead of opening, holding RELEASE_HOLD_S and '
                   'then withdrawing: a garment caught on the fingers came off only once the withdrawal began, 0.6-1.5 s '
                   'after the opening (072944, 073117)')
    p.add_argument('--wrist-human-range', action='store_true', help='v32: the planner keeps the right wrist\'s deviation '
                   'within WRIST_DEVIATION_DEG (inside a person\'s 20 deg radial and 30 deg ulnar by the wrist\'s lag under load)')
    p.add_argument('--close-squeeze-n', type=lambda v: tuple(float(x) for x in v.split(',')), default=None,
                   metavar='FINGER,THUMB', help='v34, with --close-force-limit: a finger (the thumb) stops once it holds '
                   'fabric against the other side of the hand (ClothSolver.hand_forces pinched: the thumb or palm '
                   'across) with this cloth force, the RH56DFX\'s grip (docs/unitree_g1/01_body_and_motors.md: 10 N per '
                   'finger, 15 N at the thumb), as its motor stalls on the squeezed fabric; pushing the hanging garment '
                   'before that (one-way contact: up to 100 N of penalty on a moving finger, 223439) does not stop it. '
                   'The lift and carry\'s grip hold keeps the same forces. Without it the fingers closed until the thumb '
                   'touched the index (0.1 mm, 102232), through the fabric between them')
    p.add_argument('--close-from-episode', action='store_true', help='v34: the hand closes to the real operator\'s '
                   'grip in --episode (its most closed right-hand command, RH56DFX units; ep53: 0.5 on every finger and '
                   'the thumb bend, held 11.7-15.8 s) instead of a fist (HAND_CLOSED): the force-limited fist stopped '
                   'the index and middle at DFX 0.26-0.36 and the thumb bend at 0.6 (223439, 223459)')
    p.add_argument('--pinch-close', type=float, default=None, help='v32: the index and middle close at most to this '
                   'flexion (rad; HAND_CLOSED 1.344), a pinch against the thumb rather than a fist: the force-limited '
                   'closure went on to 0.86 where the garment yielded and was then threaded on them (11 triangles, on the '
                   'opened hand 1.6 s, 072123); 0.53-0.74 with none (071643, 071833)')
    p.add_argument('--hold-closure', type=float, default=None, help='v32: the closure (fraction of the index and middle '
                   'range) the hold check needs besides the opposed thumb/palm and finger contacts (eai_cloth_runtime 0.35, '
                   'set for the fist): with --close-force-limit a thick fold stops the pinch where the cloth pushes back, '
                   'at 0.38-0.54 rad (0.34 of the range) with the thumb and the fingers 173 deg opposed (081022)')
    p.add_argument('--grip-stop-all', action='store_true', help='2026-11-13 (B7 green): with --cloth-grip-pin the ring '
                   'and little fingers stop at the pin too (the thumb pitch, index and middle did): the ring finger closed on '
                   'into a palm-fixed pinned particle, 3 mm inside it to the release (185254)')
    p.add_argument('--grip-hold-force', action='store_true', help='v32 (--close-force-limit): the force-limited grip goes '
                   'on through the lift and the carry (a driven joint closes on at half the ramp\'s rate while its part\'s '
                   'cloth force is under the limit), as the INSPIRE\'s force control keeps its force; held where the close '
                   'settled, the pinch let the garment slip off the hook (082458) or fall in the carry (082443)')
    p.add_argument('--hold-confirm-s', type=float, default=0., help='v32: without the opposed hold at the latest check after '
                   'the close, the hand holds on up to this long (s) for a check that has it: the force-limited fingers '
                   'can lose a contact for one 50 ms check (index 0.70, middle 0.77, opposition 172 deg, 110013)')
    p.add_argument('--cloth-hand-hulls', action='store_true', help='v32: the cloth meets each hand collision mesh\'s '
                   'convex hull (eai_cloth_runtime ClothSet.hand_hulls), the solids MuJoCo collides, instead of the vendor\'s '
                   'hollow visual parts')
    p.add_argument('--hand-shell-mu', type=float, default=None, help='v31: cloth friction of the INSPIRE fingers\' hard '
                   'shell meshes (the rubber pads, tips and the palm keep --friction): with 1.0 everywhere the garment '
                   'hung over the opened fingers\' backs after the release in a third of the runs (gx16); at 0.3 it still '
                   'did in 4 of 6 (gx17: it is woven between the parallel fingers), not in the expert flags')
    p.add_argument('--cloth-relax-top-free', action='store_true', help='v31: off the hook, the garment top band\'s 12x '
                   'bending stiffness and folded rest shape (the package\'s hold on the branch) return to the body\'s '
                   '(eai_cloth_runtime ClothSet.relax_top_free): held by the hand it stood 15-18 cm up as a stiff arch')
    p.add_argument('--stop-phase', action='store_true', help='v31: on the docking arc, the stand command waits for a gait '
                   'phase with the right foot behind the planted left one (STOP_PHASE_* constants)')
    p.add_argument('--stop-phase-predict', action='store_true', help='v31: on the docking arc, the stand command goes when '
                   'the predicted end (by the feet\'s phase) lands where the grasp is reachable and the hamper clear '
                   '(STOP_A_RANGE_M, STOP_B_MAX_M; window from --stop-phase-from-m)')
    p.add_argument('--stop-phase-lift-only', action='store_true', help='v31 (--stop-phase): stand only as the right foot '
                   'lifts from behind (or at the arc\'s end), not with it planted: planted, SONIC drew the left foot back '
                   '4-6 cm and the pelvis 2-5 cm (arrivals 7-8 cm short, corrective steps: 024637, 030305); lifting, the '
                   'right foot stepped alongside and the pelvis went on 5-9 cm (023646, 024107, 024137, 024607)')
    p.add_argument('--stop-phase-wait', action='store_true', help='v32 (--stop-phase): the stand command goes once the walk '
                   'has spent STOP_PHASE_WAIT_S in the window and is within the usual stand point, phase or not: with the '
                   'feet brought together no good phase came and the robot crept the last 7 cm for 14 s (094917)')
    p.add_argument('--stop-pelvis-max', type=float, default=None, help='v32 (--stop-phase): the stand command also waits '
                   'for the pelvis\'s planar speed to fall to this (m/s; it swings 0.1-0.8 within a step): in 43 docking '
                   'walks every stop under 0.2 arrived within -2.8..+5.4 cm, stops at 0.27-0.54 at -4.5..+9.7 cm with all '
                   'three corrective-step runs')
    p.add_argument('--stop-phase-from-m', type=float, default=.16, help='v31 (--stop-phase): the arc left from which a '
                   'good phase stops the walk')
    p.add_argument('--arrive-speed', type=float, default=ARRIVE_SPEED_M_S, help='v31: the slowest walking speed over the '
                   'last ARRIVE_M (m/s). At 0.25 the pelvis still moved 0.27-0.36 m/s at the stand command in some walks and '
                   'the last step put the right shin into the hamper (3.6 and 6.7 cm, 230832, 233621); at 0.20 two of '
                   'four walks needed corrective steps (gx8). The cause was the gait phase: see --stop-phase')
    p.add_argument('--end-rest-s', type=float, default=0., help='v31: after lower_hand, stand this long with the arms '
                   'hanging (the episode ended as the arm arrived)')
    p.add_argument('--face-done-m', type=float, default=0., help='v31: the facing blend (over --face-blend-m) is complete '
                   'this far before the arc\'s end (0: at the end). Completed at the end, the pelvis still lagged 4-10 deg '
                   'at the stop and SONIC turned in place for up to 1.4 s before the reach (230832, 230511)')
    p.add_argument('--release-slide', action='store_true', help='v31: with --release-palm-down, cloth still on the opened '
                   'hand: the fingers turn down until it slides off (RELEASE_SLIDE_* constants)')
    p.add_argument('--release-max-roll-deg', type=float, default=80., help='v31: --release-palm-down\'s largest forearm '
                   'turn (wrist roll); at 80 the measured turn reached 84-87 deg, the edge of a person\'s pronation')
    p.add_argument('--release-palm-down', action='store_true', help='v18: release by turning the palm down while still '
                   'holding (forearm turn, little bend), then opening the hand; then the withdraw')
    p.add_argument('--early-raise', action='store_true', help='v19: raise the right hand to READY while turning to the bag '
                   'and taking the last small steps (planned at the stance target), instead of after docking')
    p.add_argument('--arc-to-stance', action='store_true', help='v26: the arc ends at the grasp stance itself (no small '
                   'steps from standing after it: SONIC hardly steps from standing at the small-step speed, 1.6-4.7 s for '
                   '8-19 cm, and drifted sideways when the steps followed the walk, AB6)')
    p.add_argument('--arrive-right-back-deg', type=float, default=0., help='v29: while the arms are held for the arrival and '
                   'docking, the right shoulder pitched this much further back (deg): stopping at the grasp stance, the '
                   'hanging right hand swung forward into the bag\'s rim (thumb, 0.16-0.63 cm, GD runs)')
    p.add_argument('--dock-graspable', action='store_true', help='v28: docking accepts any stance at which the grasp is '
                   'reachable (best candidate IK residual within REACH_TOLERANCE_M from the measured state) and the whole '
                   'robot is DOCK_BAG_CLEAR_M clear of the hamper; else one step on (or back off the bag)')
    p.add_argument('--left-relax-from-m', type=float, default=0., help='v31: with --walk-stand-arms, the left arm '
                   'relaxes from standing to hanging over LEFT_HANG_S once at most this much of the docking arc is left '
                   '(0: off). Lowered after the grasp it swept over the hamper\'s rim, the fingers caught the wall and '
                   'threw the hamper 29 cm (eai_clothes_pick_fine_231232, _231552); held up it is in the falling '
                   'garment\'s way (223627)')
    p.add_argument('--left-relax-on-stop', action='store_true', help='v31: with --walk-stand-arms, the left arm relaxes '
                   'from standing to hanging over LEFT_HANG_S from the arc\'s stand command on (through the settling and the '
                   'reach): reaching with the right hand, a person lets the free arm down')
    p.add_argument('--left-hang-after-grasp', action='store_true', help='v31: with --walk-stand-arms, the left arm '
                   'relaxes to hanging over LEFT_HANG_S as the lift begins (a person carries one-handed with the other arm '
                   'down; held up over the bag it caught the falling garment, _223627), and both arms end hanging')
    p.add_argument('--drop-toward', type=float, default=DROP_TOWARD_M, help='v31: drop point this far from the bag '
                   'centre towards the robot (m); at 0.05 the garment leant on the black hem and the stand legs in the bag\'s '
                   'back half and stood up out of it (_224225)')
    p.add_argument('--arc-end-lateral-gain', type=float, default=0., help='v31: with --arc-end-direct, turn the heading '
                   'towards the arc by atan(gain * offset) (1/m, at most 35 deg), the offset from the pelvis low-passed over '
                   '0.5 s: the arrivals ended 5-12 cm right of the stance (inside of the last bend, gx1, gx3); gain 6 with '
                   '--arc-short-m .04: arrivals -19..+3 cm to the side, 3 of 6 corrective steps (gx4)')
    p.add_argument('--arc-short-m', type=float, default=0., help='v31: with --arc-to-stance the arc ends this far short '
                   'of the grasp stance (m): stopping at it, the arriving right knee pushed the bag 1.3 cm (_230437), the '
                   'stance leaving 1-2 cm for a step')
    p.add_argument('--face-blend-m', type=float, default=FACE_BLEND_M, help='v31: the facing turns from the travel '
                   'direction to the bag\'s over this much of the arc\'s end (m)')
    p.add_argument('--arc-end-direct', action='store_true', help='v31: once the pursuit point is the arc\'s end, walk '
                   'straight to it from the measured position (no prediction past the end)')
    p.add_argument('--dock-check-full', action='store_true', help='v31: the docking check tries the reach check\'s '
                   'grasp candidates (3 heights, 3 depths, 4 finger turns, the elevations) instead of 8; a stance where any '
                   'of them is reachable needs no corrective step (AB8: 4 of 6 dockings stepped at 8.3-22 mm with 8)')
    p.add_argument('--hand', choices=('right', 'left'), default='right',
                   help='the grasping hand (2026-11-05: the real demonstrations take the black garment with the left)')
    p.add_argument('--pull-s', type=float, default=3., help='v34: duration of the lift_check lift and pull (s); the real '
                   'operator lifts 15-27 cm in 1.2-2 s, and a slow pull does not beat the hook rail\'s weight friction')
    p.add_argument('--pull-along-branch', action='store_true',
                   help='v34: the lift_check pull runs along the branch towards the tip (not towards the pelvis)')
    p.add_argument('--start-arms', choices=('sonic', 'real'), default='sonic',
                   help='the standing arms: sonic (the controller\'s standing pose) or real (the real demonstrations\' '
                        'frame-0 arms, REAL_START_ARMS_RAD; with --walk-stand-arms held through the walk)')
    p.add_argument('--walk-stand-arms', action='store_true', help='v30 (user 2026-10-24): both arms held at the standing '
                   'posture (forearms level, hands about 0.88 m high) through the walk and the arrival instead of hanging, no '
                   'left-arm tuck (the arms pass 30 cm above the side table), and the reach starts from there: straight to '
                   'READY in --raise-s, without the RAISE_VIAS made for the hanging arm')
    p.add_argument('--walk-stop-graspable', action='store_true', help='v30 (user 2026-10-24): over the arc\'s last '
                   'WALK_STOP_M the stand command is sent as soon as the grasp is reachable --walk-stop-margin-m behind the '
                   'predicted stop and the body DOCK_BAG_CLEAR_M clear of the bag that much past it (instead of walking on to '
                   'DOCK_FINAL_M before the arc\'s end); the docking check after standing must then pass, else the episode '
                   'ends (no corrective steps)')
    p.add_argument('--walk-stop-margin-m', type=float, default=.05, help='v30: allowance either side of the predicted stop (m)')
    p.add_argument('--walk-stop-tolerance-m', type=float, help='v30: IK residual the walking check accepts (m; default '
                   '--dock-stop-tolerance-m): at 15 mm the walk stopped about 13 cm short of the stance, where the grasp '
                   'failed (eai_clothes_pick_fine_113205)')
    p.add_argument('--reach-speed', type=float, default=0., help='v30 (user 2026-10-24): after the arc\'s stand command the '
                   'reach starts once the pelvis is slower than this (m/s) instead of stand_facing\'s wait for the facing '
                   'within 5 deg and --dock-calm-ticks still (0: off)')
    p.add_argument('--dock-stop-tolerance-m', type=float, default=REACH_TOLERANCE_M, help='v30: IK residual the docking '
                   'checks accept (--dock-graspable, --walk-stop-graspable; m); the reach check still orders the grasp '
                   'candidates by REACH_TOLERANCE_M')
    p.add_argument('--arrive-turn-deg', type=float, help=f'v26: the arc\'s arrival heading left of the facing (deg; default '
                   f'{ARRIVE_TURN_DEG}: then a turn in place of 1-3 s)')
    p.add_argument('--lift-over-hook', type=float, default=None, help='v35: the lift ends this far (m) ABOVE the '
                   'branch tip instead of LIFT_BELOW_HOOK_M under the hook: with a hold near the gathered top (--grasp-z '
                   'near the hook) the top comes off the branch by rising, as the real operator\'s +15-27 cm wrist lift')
    p.add_argument('--pull-out-m', type=float, default=None, help='v35: the lift\'s travel along the pull direction '
                   '(default PULL_OUT_M %.2f m; the real operator: 5-16 cm sideways after the lift)' % PULL_OUT_M)
    p.add_argument('--pull-retry-m', type=float, default=0., help='v36 (2026-11-12, B7 GreenLinen): when the garment is '
                   'still on the hook after the lift_check pull but in the hand, the hand goes on this far along the same '
                   'pull (towards the tip), as a person pulls a caught collar a little further; 0: off (as before)')
    p.add_argument('--pull-retry-s', type=float, default=1.2, help='v36: duration of that extra pull (s)')
    p.add_argument('--gaze', action='store_true', help='v25: from the carry on the head camera follows the garment into the '
                   'bag (G1 has no neck: waist yaw and pitch, smoothed and rate limited), the right hand kept on its path, '
                   'the left hand where it hung')
    p.add_argument('--close-s', type=float, default=1.5, help='v24: duration of the closing ramp (s); a person closes in '
                   'well under a second, and the 1.5 s ramp read as a pause before the grasp')
    p.add_argument('--continuous-reach', action='store_true', help='v23: raise, orient and approach as one motion from '
                   'the hanging arm to the grasp (no stop at READY or the pregrasp), the thumb turning on the way')
    p.add_argument('--raise-s', type=float, default=1.5, help='v23: with --continuous-reach, time from hanging to READY (s)')
    p.add_argument('--overlap-orient-s', type=float, default=.4, help='v23: the move to the pregrasp starts this long before '
                   'the raise ends (s)')
    p.add_argument('--overlap-approach-s', type=float, default=.4, help='v23: the slide along the fingers starts this long '
                   'before the move to the pregrasp ends (s)')
    p.add_argument('--orient-s', type=float, default=2.5, help='v21: duration of the move to the pregrasp (s)')
    p.add_argument('--orient-hold-ticks', type=int, default=25, help='v21: hold after it with --fast-hand (policy ticks)')
    p.add_argument('--approach-s', type=float, default=2., help='v21: duration of the slide onto the garment edge (s)')
    p.add_argument('--drop-z', type=str, default='', help='v22: comma-separated drop heights replacing DROPS\' (m), with '
                   'the same right offsets (e.g. .78,.82)')
    p.add_argument('--drop-right', type=str, default='', help='v23: comma-separated right offsets of the drop point from '
                   'the bag centre replacing DROPS\' (m), with DROPS\' heights: garments released 11 cm or more right of '
                   'the centre hung beyond the bag\'s outline and fell out or over the rim (115330, 115356, 122111, 122116)')
    p.add_argument('--outline-share', action='store_true', help='v22: judge "in the hamper" by the bag\'s fitted outline '
                   '(collision_fit.json) instead of its square outer box, which also took in floor beside the bag')
    p.add_argument('--tuck-walk-release', action='store_true', help='v10: once the arms are held at the walking posture, '
                   'judge the table gap from that posture\'s hand (WALK_HAND_XY), not the hanging one')
    p.add_argument('--grasp-elevations', default='0', help='finger elevations along the forearm to try (deg, comma list)')
    p.add_argument('--grasp-natural', action='store_true', help='with --grasp-min-clearance: the most natural wrist')
    p.add_argument('--release-natural', action='store_true', help='release tip by forearm turn and flexion, little deviation')
    p.add_argument('--wrist-feedback-weight', type=float, default=1., help='wrist weight in the outer-loop correction (1: as arm)')
    p.add_argument('--wrist-feedback-limit-deg', type=float, default=0., help='wrist outer-loop correction limit (deg; 0: none)')
    p.add_argument('--arm-only-raise', action='store_true', help='raise and lower the hand by shoulder and elbow, wrist neutral')
    p.add_argument('--release-tilt-deg', type=float, default=RELEASE_TILT_DEG, help='natural release: fingers this far down')
    p.add_argument('--release-max-flex-deg', type=float, default=60., help='natural release: wrist flexion limit (deg)')
    p.add_argument('--cloth-hand-margin', type=float, default=0., help='extra hand thickness against cloth only (m)')
    p.add_argument('--cloth-vertices', type=int, default=eai_cloth_runtime.COARSE_VERTICES,
                   help='physics vertices per garment (250: 4 cm edges; 600: 2.5 cm; 1000: 2 cm, user 2026-10-24)')
    p.add_argument('--cloth-iterations', type=int, default=eai_cloth_runtime.ITERATIONS,
                   help='VBD iterations per physics step (600 vertices need 15 to hang as 250 do with 10, '
                        'eai_cloth_speed.py 2026-10-25)')
    p.add_argument('--cloth-shape-relax-s', type=float, default=0.,
                   help='starched linen (eai_cloth_runtime.ShapeKeeper; remote AURA eval: 0.5); 0: plain VBD cloth')
    p.add_argument('--cloth-shape-cluster-m', type=float, default=.25, help='ShapeKeeper cluster radius')
    p.add_argument('--cloth-particle-radius-m', type=float, default=None,
                   help='garment contact radius (package 2 mm; remote AURA eval 0.012)')
    p.add_argument('--cloth-self-contact-gap-m', type=float, default=None,
                   help='distance two skin sheets keep apart (package 2 mm; AURA eval 0.004, from the owner\'s squeezed '
                        'circumference, 2026-11-01)')
    p.add_argument('--cloth-grip-pin', action='store_true',
                   help='v35 (expert data only, never policy evaluation): fabric caught in the confirmed '
                        'pinch follows the palm (eai_cloth_runtime ClothSet.grip_pin), standing for the real hand\'s grip '
                        'that one-way coupling lacks; the pinching fingers stop where the pin formed and the release '
                        'follows the command (as eai_clothes_aura_eval --cloth-grip-pin). The recorded hand states and '
                        'commands stay the hand\'s own.')
    p.add_argument('--cloth-option', action='append', default=[], metavar='KEY=VALUE',
                   help='any other eai_cloth_runtime.ClothSet field for install() (JSON value), as the AURA eval\'s')
    p.add_argument('--hook-per-vertex', action='store_true',
                   help='hanging top vertices each on their own (before 2026-10-25) instead of the rigid top')
    p.add_argument('--cloth-self-contact-within', action='store_true',
                   help='self contact within each garment too, so a grasped garment bunches (user 2026-10-25)')
    p.add_argument('--e-end-tangent', type=float, default=None, help='arc arrival heading (deg; default: chord from the via)')
    args = p.parse_args()
    if args.tuck_fingers is not None:  # v32: the grasping hand's open shape for every stage and the clearance checks
        global RIGHT_OPEN
        RIGHT_OPEN_FULL[:] = RIGHT_OPEN
        RIGHT_OPEN = RIGHT_OPEN.copy()
        RIGHT_OPEN[4:6] = args.tuck_fingers
        if args.close_pinch is not None:
            p.error('--tuck-fingers keeps the ring and little fingers curled; --close-pinch sets their closure')
    if args.waist_pitch_limit_deg is not None:  # v31: the reach may lean further (the joint allows 29.8 deg)
        global WAIST_PITCH_LIMIT
        WAIST_PITCH_LIMIT = np.radians(args.waist_pitch_limit_deg)
    if args.continuous_reach and args.early_raise:
        p.error('--continuous-reach plans the raise after docking; --early-raise raises while docking')
    if args.walk_stand_arms and (args.early_raise or args.at_stance or not args.continuous_reach):
        p.error('--walk-stand-arms: the raise is planned from the standing arm after docking (--continuous-reach)')
    if args.carry_center and not args.carry_over:
        p.error('--carry-center needs --carry-over (the middle point over the rim)')
    if args.walk_stop_graspable and not (args.dock_graspable and args.arc_to_stance):
        p.error('--walk-stop-graspable needs --dock-graspable (the check after standing) and --arc-to-stance')
    side = -1. if args.side == 'right' else 1.
    global GRASP, FREE, LAT
    GRASP, FREE, LAT = (args.hand, 'left' if args.hand == 'right' else 'right', 1. if args.hand == 'right' else -1.)
    ARM[:] = [n.replace('right_', f'{GRASP}_', 1) for n in RIGHT_ARM]
    HAND_DRIVEN[:] = [n.replace('right_', f'{GRASP}_', 1) for n in HAND_DRIVEN]
    HAND_COUPLED[:] = [(n.replace('right_', f'{GRASP}_', 1), i, k) for n, i, k in HAND_COUPLED]
    ep = dict(np.load(args.episode))
    squeeze_n = lambda part: args.close_squeeze_n[1] if part == 'thumb' else args.close_squeeze_n[0]  # v34
    rows = held_frames(ep)[:int(round(args.walk_until_s/.02))+1]
    reference = reference_route(args.reference_run)
    cloth_options = dict(coarse_vertices=args.cloth_vertices, iterations=args.cloth_iterations,
                         self_contact_within=args.cloth_self_contact_within, hook_rigid_top=not args.hook_per_vertex,
                         shape_relax_s=args.cloth_shape_relax_s, shape_cluster_m=args.cloth_shape_cluster_m)
    if args.cloth_particle_radius_m is not None:
        cloth_options['particle_radius_m'] = args.cloth_particle_radius_m
    if args.cloth_self_contact_gap_m is not None:
        cloth_options['self_contact_gap_m'] = args.cloth_self_contact_gap_m
    cloth_options.update({k: json.loads(v) for k, v in (o.split('=', 1) for o in args.cloth_option)})
    if args.cloth_relax_top_free:  # v31
        cloth_options['relax_top_free'] = True
    if args.hand_shell_mu is not None:  # v31: the fingers' hard shells against cloth (eai_cloth_runtime ClothSolver)
        cloth_options['hand_shell_mu'] = args.hand_shell_mu
    if args.hand_cloth_radius_m is not None:  # v31: cloth-hand contact distance (eai_cloth_runtime ClothSolver)
        cloth_options.update(hand_contact_radius_m=args.hand_cloth_radius_m, hand_contact_parts=args.hand_cloth_parts)
    if args.cloth_hand_hulls:  # v32
        cloth_options['hand_hulls'] = True
    if args.hold_closure is not None:  # v32: the hold check's index/middle closure (eai_cloth_runtime ClothSet.hold_closure)
        cloth_options['hold_closure'] = args.hold_closure
    if args.cloth_grip_pin:
        cloth_options['grip_pin'] = True
    holder = (eai_cloth_runtime.install(friction=args.friction, hand_margin_m=args.cloth_hand_margin, **cloth_options)
              if args.cloth_hand_margin > 0 else eai_cloth_runtime.install(friction=args.friction, **cloth_options))
    task, source_scene = load_project_task(SCENARIO, hand='inspire')
    source_scene = eai_cloth_runtime.clothes_scene(source_scene)
    scene = resolve_scene_initialization(source_scene, task=task, enabled=False, lighting_enabled=False)
    x0, y0, yaw0 = args.start
    if args.at_stance:  # behind the dock stage's stance, facing the bag (registered hamper box, as cloths.hamper)
        bag = {i['name']: i for i in scene['instances']}[eai_cloth_runtime.HAMPER]
        size = np.asarray(asset_metadata(eai_cloth_runtime.HAMPER_ASSET)['physics']['nominal_outer_size_m'], float)
        (x0, y0), yaw0 = docking_stance(bag['position_m'], bag['rotation_deg'][2], size/2, side)
        x0, y0, yaw0 = x0-args.at_stance_back*np.cos(yaw0), y0-args.at_stance_back*np.sin(yaw0), np.degrees(yaw0)
    x0, y0, yaw0 = float(x0), float(y0), float(yaw0)
    scene['robot_initial_pose'] = dict(position=[x0, y0, .793], rotation_deg=[0., 0., yaw0])
    task['physics']['cuda_graph'] = False  # the garment solver replays its own graphs
    task['physics']['contact_overrides'] = list(task['physics'].get('contact_overrides', []))+eai_cloth_runtime.PROP_CONTACT_OVERRIDES
    output = REPO_ROOT/'results/outputs'/f'eai_clothes_pick_fine_{datetime.now():%H%M%S}'
    for suffix in 'bcdefghijklmnopqrstuvwxyz':  # the name repeats every day: an older run may hold it
        if not output.exists():
            break
        output = output.with_name(output.name.rstrip('bcdefghijklmnopqrstuvwxyz')+suffix)
    output.mkdir(parents=True)
    report = dict(level='single_attempt_debug', episode=str(args.episode), start=[x0, y0, yaw0],
                  at_stance=args.at_stance, walk_until_s=args.walk_until_s, garment=args.garment, argv=sys.argv[1:], stages=[])
    snapshots, cloth_frames, frames = [], dict(time_s=[], positions=[], awake=[]), []
    sonic = None
    try:
        with project_simulation(task, scene, output, render=False) as (sim, _):
            manager, model = sim.physics_manager, sim.physics_manager.get_model()
            solver, cloths = manager._solver, holder['cloths']
            dt = task['physics']['dt_s']
            view, sonic_config = seed_sonic(sim, task, scene)
            names = list(view.groups['body'])
            obs = view.prepare_obs()
            q_stand = np.asarray(obs['body_q'], float).copy()
            if args.start_arms == 'real':  # the real demonstrations' rest arms as the standing arms (REAL_START_ARMS_RAD)
                for joint, value in REAL_START_ARMS_RAD.items():
                    q_stand[names.index(joint)] = value
            labels = list(model.body_label)
            body = {label.rsplit('/', 1)[-1]: i for i, label in enumerate(labels) if '/g1/' in label}
            mjcf = asset_file(task['robot_asset'], task['robot_mjcf_field'])
            q_hold = q_stand.copy()  # both arms hanging (ARMS_HANG_DEG), the rest as standing
            for joint, deg in ARMS_HANG_DEG.items():
                q_hold[names.index(joint)] = np.radians(deg)
            if args.left_hang_out_deg:  # v31: the free left arm a little back and out of the hamper's way
                pitch_, roll_ = (float(v_) for v_ in args.left_hang_out_deg.split(','))
                q_hold[names.index(f'{FREE}_shoulder_pitch_joint')] += np.radians(pitch_)
                q_hold[names.index(f'{FREE}_shoulder_roll_joint')] += LAT*np.radians(roll_)
            clearance = Clearance(mjcf, read_config(scene['id']), labels)
            body_now = lambda: manager.get_state_0().body_q.numpy().astype(float)
            sonic = StreamingSonic(task, view, sonic_config, output/'controller', port=args.port)
            sonic.start(obs, q_stand)
            latch = DebugLatch(args.port+1)  # SONIC's g1_debug stream (body_q, last_action, token_state, ...), for the export
            latch.start()
            state = dict(step=0, stage='settle', right=HANDS_OPEN.copy(), rec0=0)
            finger_stop = {}  # --cloth-grip-pin: hand group -> sim joint limits while it holds pinned fabric

            def record():
                """One dataset frame (30 Hz ticks from the recording's start, as TaskEnv): the body poses (states.jsonl,
                the renders), the cloth, and frames.jsonl as collect/recorder writes it for lerobot_export: SONIC's
                latest g1_debug, the measured INSPIRE state and the commanded INSPIRE opening of both hands."""
                if not state.get('recording', True):  # v16: the pre-settle is not part of the episode
                    return
                s = manager.get_state_0()
                k = len(snapshots)
                snapshots.append(dict(frame_index=k, sim_time=state['step']*dt, stage=state['stage'], body_q=s.body_q.numpy().tolist()))
                frames.append(dict(frame_index=k, sim_time_s=state['step']*dt, physics_step=state['step'], stage=state['stage'],
                                   g1_debug=latch.latest(),
                                   inspire_state={side: sim_to_inspire(obs[f'{side}_hand_q']).tolist() for side in ('left', 'right')},
                                   inspire_cmd={GRASP: sim_to_inspire(state['right']).tolist(), FREE: sim_to_inspire(HANDS_OPEN).tolist()},
                                   inspire_cmd_age_ms=0.))
                cloth_frames['time_s'].append(state['step']*dt)
                cloth_frames['positions'].append(s.particle_q.numpy().astype(np.float32))
                cloth_frames['awake'].append(solver.awake())

            def physics_tick():
                """One SONIC policy period: four lockstep physics steps, hands on their PD targets."""
                nonlocal obs
                grip = state.get('grip')
                if grip is not None and state['stage'] in ('lift_check', 'carry'):  # v32 (--grip-hold-force)
                    forces = solver.hand_forces(manager.get_state_0(), side=GRASP)
                    right = np.asarray(state['right'], float).copy()
                    for j, part in CLOSE_FORCE_PARTS.items():
                        limit = grip['limit'] if args.close_squeeze_n is None else squeeze_n(part)
                        if forces[part] < limit and right[j] < grip['close'][j]:
                            right[j] = min(right[j]+grip['rate'][j], grip['close'][j])
                    grip['log'].append([round(state['step']*dt, 2), *right[1:4].round(3).tolist()])
                    state['right'] = right
                for _ in range(4):
                    commands = sonic.body_commands(obs, state['step'])
                    if args.cloth_grip_pin:  # the fabric stops the pinching fingers from the pin on (thumb pitch, index,
                        # middle: sim joints 1-3); opening is free; the release follows the command (command_closure)
                        holding = {f'{side}_hand' for side, _ in solver.grip.values()}
                        for group in holding-set(finger_stop):
                            finger_stop[group] = np.full(6, np.inf)
                            finger_stop[group][1:4] = obs[group+'_q'][1:4]
                            if args.grip_stop_all:  # the ring and little fingers too
                                finger_stop[group][4:6] = obs[group+'_q'][4:6]
                        for group in set(finger_stop)-holding:
                            del finger_stop[group]
                    for group, goal in ((f'{GRASP}_hand', state['right']), (f'{FREE}_hand', HANDS_OPEN)):
                        if group in finger_stop:
                            solver.command_closure[group.split('_')[0]] = float(np.mean(np.asarray(goal)[2:4]/1.344277))
                            goal = np.minimum(goal, finger_stop[group])
                        elif args.cloth_grip_pin:
                            solver.command_closure.pop(group.split('_')[0], None)
                        tau = INSPIRE_SIM_KP*(goal-obs[group+'_q'])-INSPIRE_SIM_KD*obs[group+'_dq']
                        commands.update({n: float(np.clip(v, -view.limits[n], view.limits[n]))
                                         for n, v in zip(view.groups[group], tau)})
                    view.write_named_controls(commands)
                    sim.step(render=False)
                    obs = view.prepare_obs()
                    state['step'] += 1
                    if state['step']-state['rec0'] >= frame_physics_step(len(snapshots), dt):
                        record()
                if obs['floating_base_pose'][2] < .6:
                    raise StageFailure(f'robot fell: pelvis at {obs["floating_base_pose"][2]:.2f} m')

            def stage(name, **evidence):
                entry = dict(name=name, t=round(state['step']*dt, 3), **evidence)
                report['stages'].append(entry)
                print(json.dumps(entry), flush=True)

            try:
                if args.pre_settle_s > 0:  # v16: garments to rest in this runtime, then frozen there, before recording
                    state['recording'] = False
                    lo_, hi_ = cloths.ranges[0][0]-cloths.start, cloths.ranges[-1][1]-cloths.start
                    before = manager.get_state_0().particle_q.numpy()[lo_:hi_].astype(float).copy()
                    for k_ in range(len(cloths.garments)):
                        solver.set_state(k_, eai_cloth_runtime.HANGING, state['step']*dt)
                    for i in range(int(args.pre_settle_s*50)):
                        sonic.send(q_stand, np.zeros_like(q_stand))
                        physics_tick()
                    after = manager.get_state_0().particle_q.numpy()[lo_:hi_].astype(float)
                    speed = np.linalg.norm(manager.get_state_0().particle_qd.numpy()[lo_:hi_], axis=1)
                    for k_ in range(len(cloths.garments)):
                        solver.set_state(k_, eai_cloth_runtime.FROZEN, state['step']*dt)
                    for st_ in (manager._state_0, manager._state_1):
                        if st_ is not None and st_.particle_qd is not None:
                            qd_ = st_.particle_qd.numpy()
                            qd_[lo_:hi_] = 0.
                            st_.particle_qd.assign(qd_)
                    moved_ = np.linalg.norm(after-before, axis=1)
                    report['pre_settle'] = dict(seconds=args.pre_settle_s, moved_median_cm=round(float(np.median(moved_))*100, 2),
                                                moved_max_cm=round(float(moved_.max())*100, 2),
                                                final_peak_speed_cm_s=round(float(speed.max())*100, 2))
                    print('pre_settle', json.dumps(report['pre_settle']), flush=True)
                    state['recording'], state['rec0'] = True, state['step']
                    record()  # frame 0 at the recording's first tick
                # settle: planner idle for 3 s, as the replays (at the stance with the arms hanging, as after the walk).
                for i in range(150):
                    s_ = min(1., i/50)
                    sonic.send(q_stand+s_*s_*(3-2*s_)*(q_hold-q_stand) if args.at_stance else q_stand, np.zeros_like(q_stand))
                    physics_tick()
                stage('settle', pelvis=obs['floating_base_pose'][:3].round(3).tolist())

                # walk: the recorded stream (at most --walk-until-s), both hands open, steered onto the reference arc
                # round the side table to the stance in front of the hamper; the planner takes over near it.
                state['stage'] = 'walk'
                bag = cloths.hamper
                approach, facing = docking_stance(bag['centre'], bag['yaw_deg'], bag['half'], side)
                stance = approach+args.walk_in*np.array([np.cos(facing), np.sin(facing)])
                (table,) = [i['position_m'][:2] for i in scene['instances'] if i['name'] == 'black_side_table']
                via = (table[0]+ARC_PAST_TABLE_M, (table[1]-TABLE_RADIUS_M+BED_EDGE_Y)/2-ARC_TOWARD_BED_M)
                if side > 0:  # mirrored about the table's line: as far north of the table centre
                    via = (via[0], 2*table[1]-via[1])
                arrival = facing+np.radians(ARRIVE_TURN_DEG if args.arrive_turn_deg is None else args.arrive_turn_deg)
                if args.at_stance:  # straight in
                    via, arrival = tuple((np.array([x0, y0])+approach)/2), facing
                arc_end = approach if not args.arc_to_stance else stance  # v26: the walk ends at the grasp stance
                if args.arc_to_stance and args.arc_short_m > 0:  # v31: aimed short of it (the knees' room on arrival)
                    arc_end = stance-args.arc_short_m*np.array([np.cos(facing), np.sin(facing)])
                if args.e_back > 0:  # experimental: the arc ends e_back behind the stance; stop, turn there, walk in
                    arc_end = stance-args.e_back*np.array([np.cos(facing), np.sin(facing)])
                    arrival = (np.radians(args.e_end_tangent) if args.e_end_tangent is not None
                               else float(np.arctan2(*(arc_end-np.asarray(via, float))[::-1])))
                spline, length = arc((x0, y0, yaw0), via, arc_end, arrival)
                route = arc_route(reference, spline, length)
                offset, errors = 0., []
                for k in range(WINDOW-1, len(rows) if not args.at_stance else 0):
                    if np.linalg.norm(obs['floating_base_pose'][:2]-approach) < WALK_HANDOFF_M:
                        break
                    window = pose_window(ep, rows, k)
                    increment, error = (0., 0.) if args.no_steer else steer(
                        route, state['step']*dt, obs['floating_base_pose'][:2], offset)
                    offset += increment
                    window['heading_increment'] = np.array([increment], np.float32)
                    errors.append((round(state['step']*dt, 2), round(error, 4), round(float(np.degrees(offset)), 2)))
                    sonic.stream(window, enter=k < WINDOW+5)
                    physics_tick()
                if errors:
                    report['steering'] = errors
                    worst = max(errors, key=lambda e: abs(e[1]))
                    stage('walk', pelvis=obs['floating_base_pose'][:3].round(3).tolist(), steered=not args.no_steer,
                          max_cross_track_m=worst[1], at_s=worst[0],
                          max_heading_offset_deg=max(abs(e[2]) for e in errors),
                          yaw_deg=round(float(Rotation.from_quat(np.roll(obs['floating_base_pose'][3:7], -1))
                                              .as_euler('xyz', degrees=True)[2]), 1))

                # dock: the planner walks on along the rest of the arc without stopping (pure pursuit, facing the travel
                # direction, the planner's own arm swing), then the last stretch to the stance in front of the hamper
                # (measured docking), facing it.
                state['stage'] = 'dock'
                walk_end = np.asarray(obs['body_q'], float).copy()
                yaw_of = lambda pose: float(Rotation.from_quat(np.roll(pose[3:7], -1)).as_euler('xyz')[2])
                yaw0 = yaw_of(obs['floating_base_pose'])  # SONIC resets its planner heading to this on the switch
                for _ in range(5):
                    sonic.to_planner(walk_end)
                    physics_tick()
                dock_notice, dock_log, tuck_log = None, [], []
                left_arm = [names.index(n) for n in ARM_TUCK_DEG]
                arms_all = [i for i, n in enumerate(names) if n.split('_')[0] in ('left', 'right')
                            and n.split('_')[1] in ('shoulder', 'elbow', 'wrist')]
                q_tuck = q_hold.copy()
                q_arrive = q_hold.copy()  # v29: the right arm a little back while the arms are held near the bag
                q_arrive[names.index(f'{GRASP}_shoulder_pitch_joint')] += np.radians(args.arrive_right_back_deg)
                for joint, deg in side_joints(ARM_TUCK_SOFT_DEG if args.tuck_posture == 'soft' else ARM_TUCK_DEG, FREE).items():
                    q_tuck[names.index(joint)] = np.radians(deg)

                relax = dict(start=None)  # v31 (--left-relax-on-stop): sim time the left arm began to relax
                left_arm_ = [names.index(n) for n in ARMS_HANG_DEG if n.startswith(f'{FREE}_')]

                def relaxed(row, at=None):
                    """`row` with the left arm on its way from standing to hanging (smoothstep over LEFT_HANG_S from
                    relax['start']); unchanged before that (--left-relax-from-m, --left-relax-on-stop)."""
                    if relax['start'] is None:
                        return row
                    s_ = float(np.clip(((state['step']*dt if at is None else at)-relax['start'])/LEFT_HANG_S, 0., 1.))
                    row = np.array(row, float)
                    row[left_arm_] = q_stand[left_arm_]+s_*s_*(3-2*s_)*(q_hold[left_arm_]-q_stand[left_arm_])
                    return row

                def follow(spline, length, hold_m, row, predict=True, face=None, speed_cap=None, final_m=DOCK_FINAL_M,
                           tuck_ok=False, walk_stop=False):
                    """Pure pursuit along `spline` at up to --walk-speed, slowing over the last ARRIVE_M, facing the
                    travel direction; both arms held hanging once at most `hold_m` of it is left. Returns the upper-body
                    row in use at the end. `predict` False pursues from the measured position: on a path shorter than
                    the prediction (0.1-0.2 m) the predicted point passed its end and turned the command backwards, and
                    the 0.13 m walk-in stepped 12 cm sideways. On the arc the prediction
                    stays: without it near the end the robot ran 13-18 cm past the arc into the hamper and the stand
                    (2 of 3 walks). `face` (rad): facing at the end, blended in over FACE_BLEND_M.
                    `walk_stop` (v30, --walk-stop-graspable): returns as soon as the docking check passes at the
                    predicted stop over the last WALK_STOP_M."""
                    nonlocal dock_notice
                    u = np.linspace(0., length, 800)
                    along = float(u[np.argmin(np.linalg.norm(spline(u)-obs['floating_base_pose'][:2], axis=1))])
                    start = state['step']*dt
                    command, sent, speed, held_from, facing_sent = None, -1., args.walk_speed, None, None
                    tuck = dict(lam=0.)
                    swing, walk_base, final_from = [], None, None  # v9 (--tuck-from-walk)
                    checked = -np.inf  # v30: physics step of the last walking docking check
                    walk_tolerance = args.dock_stop_tolerance_m if args.walk_stop_tolerance_m is None else args.walk_stop_tolerance_m
                    if args.walk_stand_arms:  # v30: the standing posture throughout, no tuck, no hanging hold
                        row = q_stand
                    xy_f = np.asarray(obs['floating_base_pose'][:2], float).copy()  # v31: low-passed (tau 0.5 s)
                    feet, phase_log, seen_good = [], [], [False]  # v31 (--stop-phase): ankles, phases, a good one seen
                    progress = []  # v35: (t, pelvis xy) for the stall fallback (SONIC standing on a slow-walk command)
                    if args.stop_phase_predict and tuck_ok:  # v31: the ankles' height standing (both feet down)
                        q_b0 = body_now()
                        ankle_ground = (float(q_b0[body['left_ankle_roll_link'], 2]), float(q_b0[body['right_ankle_roll_link'], 2]))
                    while True:
                        xy = obs['floating_base_pose'][:2]
                        xy_f = xy_f+(.02/.5)*(np.asarray(xy, float)-xy_f)
                        window = u[(u >= along-.1) & (u <= along+.6)]  # progress only forwards along the arc
                        along = max(along, float(window[np.argmin(np.linalg.norm(spline(window)-xy, axis=1))]))
                        if (args.left_relax_from_m > 0 and tuck_ok and args.walk_stand_arms and relax['start'] is None
                                and length-along <= args.left_relax_from_m):
                            relax['start'] = state['step']*dt  # v31: the free arm down while the bag is still ahead
                        stop_now, phase_ = length-along <= final_m, None
                        if args.stop_phase_predict and tuck_ok:  # v31: stand where the predicted end lands in the band
                            stop_now = False
                            if length-along <= args.stop_phase_from_m:
                                q_b = body_now()
                                feet.append((state['step']*dt, q_b[body['left_ankle_roll_link'], :3].copy(),
                                             q_b[body['right_ankle_roll_link'], :3].copy()))
                                if len(feet) > 5:
                                    (t_a, l_a, r_a), (t_b, l_b, r_b) = feet[-5], feet[-1]
                                    fwd_ = np.array([np.cos(facing), np.sin(facing)])
                                    sep_ = float((l_b[:2]-r_b[:2])@fwd_)
                                    vl_, vr_ = (float((l_b[:2]-l_a[:2])@fwd_)/(t_b-t_a), float((r_b[:2]-r_a[:2])@fwd_)/(t_b-t_a))
                                    zl_, zr_ = float(l_b[2]-ankle_ground[0]), float(r_b[2]-ankle_ground[1])
                                    short_ = float((stance-np.asarray(xy, float))@fwd_)
                                    l_still, r_still = abs(vl_) < STOP_PHASE_PLANTED_M_S, abs(vr_) < STOP_PHASE_PLANTED_M_S
                                    lift_r = (l_still and sep_ > .03 and (vr_ >= STOP_LIFT_V_M_S or zr_ >= STOP_LIFT_Z_M)
                                              and vr_ < STOP_PHASE_SWING_M_S)
                                    lift_l = (r_still and sep_ < -.03 and (vl_ >= STOP_LIFT_V_M_S or zl_ >= STOP_LIFT_Z_M)
                                              and vl_ < STOP_PHASE_SWING_M_S)
                                    planted_ = (l_still and abs(vr_) < .05 and sep_ > .03 and zr_ < STOP_PLANTED_Z_M)
                                    kind_ = ('A' if lift_r and STOP_A_RANGE_M[0] <= short_ <= STOP_A_RANGE_M[1] else
                                             'A mirrored' if lift_l and STOP_A_RANGE_M[0] <= short_ <= STOP_A_RANGE_M[1] else
                                             'B' if planted_ and short_ <= STOP_B_MAX_M else
                                             'forced' if short_ <= STOP_FORCE_M else None)
                                    phase_log.append([round(state['step']*dt, 2), round(short_, 3), round(sep_, 3), round(vl_, 2),
                                                      round(vr_, 2), round(zl_, 3), round(zr_, 3)])
                                    phase_ = dict(kind=kind_, short_m=round(short_, 3), left_ahead_m=round(sep_, 3), log=phase_log)
                                    stop_now = kind_ is not None
                        elif args.stop_phase and tuck_ok:  # v31: on the docking arc, stand on a gait phase (STOP_PHASE_*)
                            stop_now = False
                            if length-along <= args.stop_phase_from_m:
                                q_b = body_now()
                                feet.append((state['step']*dt, q_b[body['left_ankle_roll_link'], :2].copy(),
                                             q_b[body['right_ankle_roll_link'], :2].copy()))
                                if len(feet) > 5:
                                    (t_a, l_a, r_a), (t_b, l_b, r_b) = feet[-5], feet[-1]
                                    fwd_ = (np.array([np.cos(face), np.sin(face)]) if face is not None
                                            else np.asarray(command[:2], float)/np.linalg.norm(command[:2]))
                                    sep_ = float((l_b-r_b)@fwd_)
                                    v_l, v_r = float(np.linalg.norm(l_b-l_a))/(t_b-t_a), float((r_b-r_a)@fwd_)/(t_b-t_a)
                                    good_ = sep_ >= STOP_PHASE_SEP_M and v_l < STOP_PHASE_PLANTED_M_S and v_r < STOP_PHASE_SWING_M_S
                                    phase_ = dict(left_ahead_m=round(sep_, 3), left_speed_m_s=round(v_l, 3),
                                                  right_forward_m_s=round(v_r, 3), good=bool(good_), log=phase_log)
                                    phase_log.append([round(state['step']*dt, 2), round(float(length-along), 3), round(sep_, 3),
                                                      round(v_l, 2), round(v_r, 2)])
                                    # in a good phase: on to the usual stand point unless the right foot is lifting
                                    # (from behind the left one, once a good phase was seen: the gap shrinks as it lifts)
                                    seen_good[0] = seen_good[0] or good_
                                    lifting_ = (seen_good[0] and sep_ > 0. and v_l < STOP_PHASE_PLANTED_M_S
                                                and STOP_PHASE_LIFT_M_S <= v_r < STOP_PHASE_SWING_M_S)
                                    # v32: and the pelvis in its slow part of the step (double support): stops while it
                                    # surged at 0.27-0.54 m/s ended 9.7 cm short or 3.1 cm past with corrective steps
                                    # (3 of 18 runs), under 0.2 m/s within -2.8..5.4 cm (21 of 21 without)
                                    slow_ = (args.stop_pelvis_max is None
                                             or float(np.linalg.norm(obs['floating_base_vel'][:2])) <= args.stop_pelvis_max)
                                    # v32: and at most STOP_PHASE_WAIT_S in the window: the last steps brought the feet
                                    # together (6 cm apart, then level), no good phase came and the robot crept the
                                    # last 7 cm for 14 s to the arc's end
                                    waited_ = state['step']*dt-feet[0][0] >= STOP_PHASE_WAIT_S
                                    stop_now = ((good_ and length-along <= final_m and not args.stop_phase_lift_only and slow_)
                                                or (lifting_ and slow_) or length-along <= STOP_PHASE_LAST_M
                                                or (args.stop_phase_wait and waited_ and length-along <= final_m))
                        if stop_now:
                            dock_log.append(dict(t=round(state['step']*dt, 2), left_m=round(float(length-along), 3),
                                                 length_m=round(float(length), 3), speed_m_s=round(float(speed), 3),
                                                 pelvis_speed_m_s=round(float(np.linalg.norm(obs['floating_base_vel'][:2])), 3),
                                                 **({} if phase_ is None else dict(phase=phase_))))
                            return row
                        if (walk_stop and command is not None and length-along <= WALK_STOP_M
                                and state['step']-checked >= 4*WALK_STOP_TICKS):
                            checked = state['step']
                            pelvis_speed = float(np.linalg.norm(obs['floating_base_vel'][:2]))
                            ahead = STOP_SLIDE_S*min(pelvis_speed, STOP_SLIDE_MAX_M_S)+STOP_SLIDE_M  # the predicted stop
                            margin = args.walk_stop_margin_m
                            verdict = graspable_here(reach_shift=(ahead-margin)*command[:2],
                                                     bag_shift=(ahead+margin)*command[:2])
                            walk_stop_log.append(dict(t=round(state['step']*dt, 2), left_m=round(float(length-along), 3),
                                                      pelvis_speed_m_s=round(pelvis_speed, 3), ahead_m=round(ahead, 3), **verdict))
                            if verdict['reach_m'] <= walk_tolerance and verdict['bag_m'] >= DOCK_BAG_CLEAR_M:
                                dock_log.append(dict(t=round(state['step']*dt, 2), left_m=round(float(length-along), 3),
                                                     length_m=round(float(length), 3), speed_m_s=round(float(speed), 3),
                                                     pelvis_speed_m_s=round(pelvis_speed, 3), walk_stop=True))
                                return row
                        ahead = xy+(PREDICT_S*speed*command[:2] if command is not None and predict else 0.)
                        nearest = window[np.argmin(np.linalg.norm(spline(window)-ahead, axis=1))]
                        heading = spline(min(max(nearest, along)+PURSUIT_LOOKAHEAD_M, length))-ahead
                        if args.arc_end_direct and max(nearest, along)+PURSUIT_LOOKAHEAD_M >= length:
                            # v31: the pursuit point is the arc's end: walk along the arc to it, from the arc's point at
                            # the measured progress (the pelvis sways 3-5 cm a step) or, within 1 cm, along its end.
                            # From the predicted position (PREDICT_S ahead) the heading turned backwards once that passed
                            # the end, and SONIC marched in place 12-20 cm short for 2-8 s.
                            heading = spline(length)-spline(along)
                            if np.linalg.norm(heading) < .01:
                                heading = spline(length)-spline(length-.02)
                            if args.arc_end_lateral_gain > 0:  # back onto the arc: the filtered offset (no step sway)
                                d_ = heading/np.linalg.norm(heading)
                                n_ = np.array([-d_[1], d_[0]])
                                lat_ = float((spline(along)-xy_f)@n_)
                                ang_ = float(np.clip(np.arctan(args.arc_end_lateral_gain*lat_), -np.radians(35.), np.radians(35.)))
                                heading = np.cos(ang_)*d_+np.sin(ang_)*n_
                        heading = np.r_[heading/np.linalg.norm(heading), 0.]
                        now = state['step']*dt
                        if speed_cap is not None:
                            want = speed_cap
                        elif args.fine_switch_m > 0:  # natural strides, then small steps over the arc's last fine_switch_m
                            want = float(args.fine_speed+np.clip((length-along-args.fine_switch_m)/FINE_RAMP_M, 0., 1.)
                                         *(args.walk_speed-args.fine_speed))
                        else:
                            want = float(np.clip(args.walk_speed*(length-along)/ARRIVE_M, args.arrive_speed, args.walk_speed))
                        # the native planner regenerates its gait on any command change: hold sub-3-deg and small speed changes
                        look = heading
                        if face is not None and length-along < args.face_blend_m:
                            s_ = min(1., (args.face_blend_m-(length-along))/(args.face_blend_m-args.face_done_m))
                            a0 = np.arctan2(heading[1], heading[0])
                            turn = s_*s_*(3-2*s_)*np.angle(np.exp(1j*(face-a0)))
                            if args.face_max_off_deg > 0 and tuck_ok:  # on the arc only: docking keeps facing the bag
                                turn = float(np.clip(turn, -np.radians(args.face_max_off_deg), np.radians(args.face_max_off_deg)))
                            a = a0+turn
                            look = np.array([np.cos(a), np.sin(a), 0.])
                        if (command is None or heading@command < np.cos(np.radians(3.)) or abs(want-speed) >= .05
                                or look@facing_sent < np.cos(np.radians(3.)) or now-sent >= 1.):
                            command, sent, speed, facing_sent = heading, now, want, look
                        if now-start > 2*length/(speed_cap or args.walk_speed)+10.:  # fallback: stand where it is and go on
                            dock_notice = f'walk took over {now-start:.0f} s; {length-along:.2f} m left'
                            print('NOTICE docking:', dock_notice, flush=True)
                            return row
                        progress.append((now, np.asarray(xy, float).copy()))
                        while progress and now-progress[0][0] > WALK_STALL_S:
                            progress.pop(0)
                        if (now-start > WALK_STALL_S+1. and want > 0 and now-progress[0][0] >= WALK_STALL_S-.05
                                and float(np.linalg.norm(progress[-1][1]-progress[0][1])) < WALK_STALL_M):
                            # v35: SONIC stood still on a 0.18-0.2 m/s slow-walk command with the movement
                            # 20 deg off its facing (5 of 7 left-hand smokes; its command stream matched the runs that
                            # walked on): the fine docking takes over now instead of after the 23 s time fallback
                            dock_notice = f'walk stalled for {WALK_STALL_S:.0f} s; {length-along:.2f} m left'
                            print('NOTICE docking:', dock_notice, flush=True)
                            return row
                        if args.tuck_near_m > 0 and tuck_ok and not args.walk_stand_arms:  # experimental: draw the left arm in as the hanging hand nears the table
                            hx, hy = WALK_HAND_XY if args.tuck_walk_release and walk_base is not None else HANG_HAND_XY
                            def table_gap(p_, yaw_):  # the hanging hand's outermost point to the table top's edge
                                c_, s_y = np.cos(yaw_), np.sin(yaw_)
                                hand_xy = p_+np.array([c_*hx-s_y*hy, s_y*hx+c_*hy])
                                return float(np.linalg.norm(np.asarray(table, float)-hand_xy))-TABLE_RADIUS_M
                            clear_t = table_gap(xy, yaw_of(obs['floating_base_pose']))
                            if args.tuck_ahead_m > 0:  # v8: anticipation, the arc ahead facing as commanded there
                                for u_ in np.linspace(along, min(along+args.tuck_ahead_m, length), 7):
                                    d_ = spline(min(u_+.02, length))-spline(max(u_-.02, 0.))
                                    a_ = float(np.arctan2(d_[1], d_[0]))
                                    if face is not None and length-u_ < args.face_blend_m:
                                        f_ = 1.-(length-u_)/args.face_blend_m
                                        turn_ = f_*f_*(3-2*f_)*float(np.angle(np.exp(1j*(face-a_))))
                                        if args.face_max_off_deg > 0:
                                            turn_ = float(np.clip(turn_, -np.radians(args.face_max_off_deg),
                                                                  np.radians(args.face_max_off_deg)))
                                        a_ += turn_
                                    clear_t = min(clear_t, table_gap(spline(u_), a_))
                            want_l = float(np.clip((TUCK_START_M-clear_t)/(TUCK_START_M-TUCK_FULL_M), 0., 1.))
                            if tuck['lam'] > 0 and clear_t < TUCK_START_M+args.tuck_hysteresis_m:  # v9: no release yet
                                want_l = max(want_l, tuck['lam'])
                            was = tuck['lam']
                            step_l = 1./(TUCK_RAMP_S*50)
                            tuck['lam'] = float(np.clip(want_l, was-step_l, was+step_l))
                            if (was == 0.) != (tuck['lam'] == 0.):
                                tuck_log.append((round(state['step']*dt, 2), 'in' if tuck['lam'] > 0 else 'out'))
                            if tuck['lam'] > 0 and held_from is None:  # the arms are held from here on
                                held_from = (np.asarray(obs['body_q'], float).copy(), state['step'])
                                if args.tuck_from_walk and swing:  # v9: where the planner's swing was centred
                                    walk_base = q_hold.copy()
                                    walk_base[arms_all] = np.mean(swing, 0)[arms_all]
                        if held_from is None and args.tuck_from_walk and not args.walk_stand_arms:
                            swing.append(np.asarray(obs['body_q'], float).copy())
                            del swing[:-50]  # the last second
                        if (length-along <= hold_m or held_from is not None) and not args.walk_stand_arms:
                            if held_from is None:
                                held_from = (np.asarray(obs['body_q'], float).copy(), state['step'])
                            s_ = min(1., (state['step']-held_from[1])/100)  # 0.5 s (4 physics steps per tick)
                            base = q_arrive
                            if walk_base is not None:  # v9: walking posture, hanging over the held last stretch
                                base = walk_base
                                if length-along <= hold_m:
                                    final_from = state['step'] if final_from is None else final_from
                                    f_ = min(1., (state['step']-final_from)/100)
                                    base = walk_base+f_*f_*(3-2*f_)*(q_arrive-walk_base)
                            row = held_from[0]+s_*s_*(3-2*s_)*(base-held_from[0])
                            if tuck['lam'] > 0:
                                l_ = tuck['lam']*tuck['lam']*(3-2*tuck['lam'])
                                row = row.copy()
                                row[left_arm] += l_*(q_tuck[left_arm]-row[left_arm])
                        sonic.walk(upper_row(relaxed(row) if args.walk_stand_arms else row),
                                   dict(mode=1, movement=list(command), facing=list(facing_sent), speed_m_s=speed), yaw0)
                        physics_tick()

                early = dict(rows=[], i=0, plan=None)  # v19: raise rows sent while docking (one per policy tick)

                def upper_row(row):
                    if early['rows']:
                        row_ = early['rows'][min(early['i'], len(early['rows'])-1)]
                        early['i'] += 1
                        return row_
                    return row

                def stand_facing(row, seconds):  # experimental: --dock-calm-ticks, --dock-turn-update-ticks
                    """Stand facing the bag (turning in place) until still and within 5 deg of the facing (at most
                    `seconds`). SONIC's in-place turn stops short of small heading errors (11 deg left): as
                    WaypointAgent, every second the commanded facing moves on by 0.7 of the remaining error (at most
                    0.25 rad) while it exceeds 3 deg."""
                    commanded, calm = facing, 0
                    for tick in range(int(seconds*50)):
                        error = float(np.angle(np.exp(1j*(facing-yaw_of(obs['floating_base_pose'])))))
                        if tick % args.dock_turn_update_ticks == args.dock_turn_update_ticks-1 and abs(error) > np.radians(3.):
                            commanded += float(np.clip(.7*error, -.25, .25))
                        sonic.walk(upper_row(relaxed(row)), dict(mode=0, movement=[0., 0., 0.],
                                                                 facing=[np.cos(commanded), np.sin(commanded), 0.], speed_m_s=0.), yaw0)
                        physics_tick()
                        calm = calm+1 if abs(error) < np.radians(5.) and np.linalg.norm(obs['floating_base_vel'][:2]) < .03 else 0
                        if calm >= args.dock_calm_ticks:
                            return

                def step_once(d, distance, speed, row, kind, attempt, seconds=3.):
                    """v32 (--dock-axis-reach): one corrective step along the unit world direction `d` (xy) facing the bag:
                    one planner command held constant until the pelvis has moved `distance` along `d` (at most `seconds`),
                    then stand. The pursuit (follow) re-aimed its command at the end point every pelvis sway on a 6-8 cm
                    move and SONIC replans on any command change: at 0.17 m/s it marched in place for 11 s (gx37)."""
                    start, t0 = obs['floating_base_pose'][:2].copy(), state['step']*dt
                    before = stance-start
                    f_ = np.array([np.cos(facing), np.sin(facing)])
                    command_ = dict(mode=1, movement=[float(d[0]), float(d[1]), 0.], facing=[float(f_[0]), float(f_[1]), 0.],
                                    speed_m_s=float(speed))
                    for tick_ in range(int(seconds*50)):
                        moved_ = float((obs['floating_base_pose'][:2]-start)@d)
                        if moved_ >= distance:
                            break
                        if tick_ == int(DOCK_STEP_KICK_S*50) and moved_ < .01:  # no step begun: a new command replans
                            command_ = dict(command_, speed_m_s=(DOCK_STEP_KICK_SPEED_M_S if speed < DOCK_STEP_KICK_SPEED_M_S
                                                                 else 1.2*float(speed)))
                        sonic.walk(upper_row(relaxed(row) if args.walk_stand_arms else row), command_, yaw0)
                        physics_tick()
                    t_stand = state['step']*dt
                    stand_facing(row, 4.)
                    after = stance-obs['floating_base_pose'][:2]
                    side_ = np.array([-f_[1], f_[0]])
                    entry = dict(attempt=attempt, kind=kind, t_start=round(t0, 2), t_stand=round(t_stand, 2),
                                 t_settled=round(state['step']*dt, 2), start_along_m=round(float(before@f_), 3),
                                 start_lateral_m=round(float(before@side_), 3), end_along_m=round(float(after@f_), 3),
                                 end_lateral_m=round(float(after@side_), 3), step=True)
                    print('fine_dock', json.dumps(entry), flush=True)
                    return entry

                def stand_slow(row, seconds):
                    """v30 (--reach-speed): stand facing the bag until the pelvis is slower than --reach-speed (at most
                    `seconds`). Returns the seconds it took."""
                    for tick in range(int(seconds*50)):
                        sonic.walk(upper_row(relaxed(row)), dict(mode=0, movement=[0., 0., 0.],
                                                                 facing=[np.cos(facing), np.sin(facing), 0.], speed_m_s=0.), yaw0)
                        physics_tick()
                        if np.linalg.norm(obs['floating_base_vel'][:2]) < args.reach_speed:
                            break
                    return round((tick+1)/50, 2)

                k_g = [g.name for g in cloths.garments].index(args.garment)
                lo, hi = (r-cloths.start for r in cloths.ranges[k_g])
                garment_q = lambda: manager.get_state_0().particle_q.numpy()[lo:hi].astype(float)
                def graspable_here(reach_shift=(0., 0.), bag_shift=(0., 0.)):
                    """v28: at the measured stance, the best IK residual of the grasp candidates on the measured garment
                    (preferred height, both depths of the reach check, two finger turns, both elevations) and the whole
                    robot's (legs included) closest distance to the hamper's collision cloud. v30: the reach with the
                    pelvis moved by `reach_shift` and the distance with the robot moved by `bag_shift` (world xy, m)."""
                    from eai_prop_clearance import to_world
                    if 'ik' not in dock_ik:
                        ik_d = ArmIK(mjcf, ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', *ARM], body=f'{GRASP}_hand_base_link')
                        ik_d.ranges[0] = np.clip([-WAIST_YAW_LIMIT, WAIST_YAW_LIMIT], *ik_d.m.joint('waist_yaw_joint').range)
                        ik_d.ranges[1] = np.clip([-WAIST_ROLL_LIMIT, WAIST_ROLL_LIMIT], *ik_d.m.joint('waist_roll_joint').range)
                        ik_d.ranges[2] = np.clip([-WAIST_PITCH_LIMIT, WAIST_PITCH_LIMIT], *ik_d.m.joint('waist_pitch_joint').range)
                        _, clouds_ = robot_clouds(mjcf)
                        dock_ik.update(ik=ik_d, posture=natural_posture(GRASP), clouds=clouds_,
                                       bag=next(v for k, v in clearance.props.items() if k == 'hamper'))
                    ik_d, base, q_m = dock_ik['ik'], obs['floating_base_pose'].copy(), np.asarray(obs['body_q'], float)
                    base[:2] += reach_shift
                    yaw_m, cloth_m = yaw_of(base), garment_q()
                    best_ = np.inf
                    elevs_ = [float(x_) for x_ in args.grasp_elevations.split(',')]
                    grid_ = ([(h, d, t, e) for h in (args.grasp_z, args.grasp_z-.04, args.grasp_z+.04)
                              for d in (.03, .04, .02) for t in (0., -15., -30., 15.) for e in elevs_]
                             if args.dock_check_full else  # v31: the reach check's own candidates
                             [(args.grasp_z, d_, t_, e_) for d_ in (.03, .04) for t_ in (0., -15.) for e_ in elevs_])
                    for h_, d_, t_, e_ in grid_:
                        p_g, r_g, gap_ = edge_grasp(cloth_m, h_, yaw_m, d_, yaw_m+np.radians(t_))
                        if e_:
                            r_g = r_g*Rotation.from_euler('x', e_, degrees=True)
                            p_g = gap_-r_g.apply(CENTER[GRASP])
                        res_ = max(ik_d.solve(base, names, q_m, target, r_g, posture=dock_ik['posture'])[1]
                                   for target in (p_g-args.approach_back_m*r_g.apply([0., 1., 0.]), p_g))
                        best_ = min(best_, res_)
                    q_b = body_now()
                    label_, pts_, _ = dock_ik['bag']
                    bag_pts = to_world(pts_, q_b[labels.index(label_)])
                    tree_ = cKDTree(bag_pts)
                    shift_ = np.r_[bag_shift, 0.]
                    bag_ = min(float(tree_.query(to_world(pts, q_b[body[n]])+shift_)[0].min()) for n, pts in dock_ik['clouds'].items()
                               if n in body)
                    return dict(reach_m=round(float(best_), 4), bag_m=round(bag_, 3))

                dock_ik, walk_stop_log = {}, []

                # the arc to its end (the planner's arm swing, arms held for its last HOLD_ARMS_M; --at-stance: the
                # straight walk-in), turn in place to face the bag, then straight ahead to the grasp stance
                row = follow(spline, length, HOLD_ARMS_M, None if not args.at_stance else q_hold,
                             face=None if args.e_back > 0 else facing, tuck_ok=True, walk_stop=args.walk_stop_graspable)
                row = q_arrive if not args.walk_stand_arms else q_stand
                if args.left_relax_on_stop and args.walk_stand_arms and relax['start'] is None:  # v31: relaxes as it stops
                    relax['start'] = state['step']*dt
                if args.walk_stop_graspable:
                    report['walk_stop'] = walk_stop_log

                def fine_dock(row):
                    """Experimental: small steps to the grasp stance, facing the bag. The first move goes straight to the
                    stance at --fine-speed (continuing the arc's small steps). With --fine-axis-only the corrections then
                    step only along the facing (forwards or back) while outside --fine-tolerance there; further than
                    --fine-lateral-tolerance to the side, the robot moves onto the stance's line FINE_BACKOFF_M behind it
                    (backing off first if it is closer) and steps in, once. Corrections at --fine-correct-speed."""
                    from scipy.interpolate import CubicSpline
                    f = np.array([np.cos(facing), np.sin(facing)])
                    side_ = np.array([-f[1], f[0]])
                    log, backed_off = [], False
                    lat_tol = args.fine_lateral_tolerance or args.fine_tolerance
                    correct = args.fine_correct_speed or args.fine_speed

                    def move(target, kind, attempt, speed, final=None):
                        here = obs['floating_base_pose'][:2].copy()
                        before = stance-here
                        distance = float(np.linalg.norm(target-here))
                        if distance <= args.fine_stop+.005:
                            return
                        d = (target-here)/distance
                        line = CubicSpline([0., distance], np.vstack([here, target]), bc_type=((1, d), (1, d)))
                        t0, moving = state['step']*dt, float(np.linalg.norm(obs['floating_base_vel'][:2]))
                        follow(line, distance, np.inf, row, predict=False, face=facing, speed_cap=speed,
                               final_m=args.fine_stop if final is None else final)
                        t_stand = state['step']*dt
                        stand_facing(row, 4.)
                        after = stance-obs['floating_base_pose'][:2]
                        log.append(dict(attempt=attempt, kind=kind, t_start=round(t0, 2), t_stand=round(t_stand, 2),
                                        t_settled=round(state['step']*dt, 2), start_along_m=round(float(before@f), 3),
                                        start_lateral_m=round(float(before@side_), 3), start_speed_m_s=round(moving, 3),
                                        end_along_m=round(float(after@f), 3), end_lateral_m=round(float(after@side_), 3)))
                        print('fine_dock', json.dumps(log[-1]), flush=True)

                    for k_, d_ in enumerate(float(v_) for v_ in args.dock_test_moves.split(',') if v_):  # v32: experiment
                        log.append(step_once(np.sign(d_)*f, abs(d_), DOCK_BACK_SPEED_M_S if d_ < 0 else correct, row,
                                             f'test {d_:+.2f}', -1-k_))
                    for attempt in range(args.fine_tries):
                        here = obs['floating_base_pose'][:2].copy()
                        error = stance-here
                        along, lateral = float(error@f), float(error@side_)
                        far = args.fine_tolerance_far or args.fine_tolerance  # short of the stance: the reach allows more
                        if args.dock_graspable:  # v28: stand wherever the hand can grasp and the body is clear of the bag
                            verdict = graspable_here()
                            log.append(dict(attempt=attempt, check=verdict))
                            print('dock_check', json.dumps(verdict), flush=True)
                            if verdict['reach_m'] <= args.dock_stop_tolerance_m and verdict['bag_m'] >= DOCK_BAG_CLEAR_M:
                                break
                            if args.walk_stop_graspable:  # v30: no corrective steps, the episode ends
                                report['fine_dock'], report['dock_log'] = log, dock_log
                                raise StageFailure(f'not graspable where the walk stopped: reach {verdict["reach_m"]} m, '
                                                   f'bag {verdict["bag_m"]} m')
                            if verdict['bag_m'] < DOCK_BAG_CLEAR_M and args.dock_axis_reach:  # v32: one step back
                                log.append(step_once(-f, DOCK_STEP_M, DOCK_BACK_SPEED_M_S, row, 'off_bag', attempt))
                            elif verdict['bag_m'] < DOCK_BAG_CLEAR_M:  # too close: back off along the facing
                                move(here-.06*f, 'off_bag', attempt, correct)
                            elif args.dock_axis_reach:  # v32: one step on along the facing
                                log.append(step_once(f, float(np.clip(along-DOCK_STEP_SHORT_M, DOCK_STEP_M, DOCK_STEP_MAX_M)),
                                                     DOCK_STEP_ON_SPEED_M_S, row, 'reach', attempt))
                            else:  # cannot reach: on towards the stance
                                move(stance, 'reach', attempt, correct)
                            continue
                        if -args.fine_tolerance <= along <= far and abs(lateral) <= lat_tol:
                            break
                        if not args.fine_axis_only:
                            move(stance, 'to_stance', attempt, args.fine_speed if attempt == 0 else correct)
                        elif args.e_back > 0 and attempt == 0:  # straight in from the turn, strides slowing to the stop
                            move(stance, 'walk_in', attempt, None, DOCK_FINAL_M)
                        elif abs(lateral) > lat_tol and not backed_off:  # onto the stance's line away from the bag, then in
                            backed_off = True
                            if along < FINE_BACKOFF_M:
                                move(here+(along-FINE_BACKOFF_M)*f, 'back', attempt, correct)
                            move(stance-FINE_BACKOFF_M*f, 'to_line', attempt, args.fine_speed if attempt == 0 else correct)
                            move(stance, 'in', attempt, correct)
                        elif attempt == 0:  # aim short: a long first step must not carry the legs to the bag
                            move(stance-args.fine_first_short*f, 'to_stance', attempt, args.fine_speed)
                        elif along > far or along < -args.fine_tolerance:
                            move(here+along*f, 'axis', attempt, correct)
                        else:
                            break  # only sideways and within the limit, or backed off once already: accept
                    report['fine_dock'] = log

                if args.early_raise:  # v19: the raise planned at the stance target, sent from the turn on
                    ik_e = ArmIK(mjcf, ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', *ARM], body=f'{GRASP}_hand_base_link')
                    ik4_e = ArmIK(mjcf, ARM[:4], body=f'{GRASP}_hand_base_link')
                    posture_e = natural_posture(GRASP)
                    q_e = np.asarray(obs['body_q'], float).copy()
                    q_e[[names.index(n) for n in ARMS_HANG_DEG]] = q_hold[[names.index(n) for n in ARMS_HANG_DEG]]
                    w_, x_, y_, z_ = Rotation.from_euler('z', facing).as_quat()[[3, 0, 1, 2]]
                    pelvis_e = np.r_[stance, obs['floating_base_pose'][2], w_, x_, y_, z_]
                    fwd_e = np.array([np.cos(facing), np.sin(facing)])
                    left_e = np.array([-fwd_e[1], fwd_e[0]])
                    ik_e.set(pelvis_e, names, q_e)
                    lat_e = float(np.dot(ik_e.body_position(f'{GRASP}_shoulder_pitch_link')[:2]-stance, left_e))
                    point_e = lambda w: np.r_[stance+w[0]*fwd_e+(lat_e+LAT*w[1])*left_e, w[2]]
                    ik_e.set(pelvis_e, names, q_e)
                    p_hang_e = ik_e.pose()[0]
                    best_e, props_e = None, body_now()
                    for via in RAISE_VIAS:
                        for ready in READIES:
                            cand = position_path(ik4_e, posture_e, pelvis_e, names, q_e, [p_hang_e, point_e(via), point_e(ready)],
                                                 1.5, notice=False)
                            gap_e = clearance(ik_e, pelvis_e, names, cand[0], props_e)
                            margin_e = min(gap_e['hamper']['min_m'], gap_e['stand']['min_m'])
                            if best_e is None or margin_e > best_e[0]:
                                best_e = (margin_e, via, ready, cand, gap_e)
                    _, via_e, ready_e, (rows_e, _, res_e), gap_e = best_e
                    early.update(rows=[np.asarray(r_, float) for r_ in rows_e], i=0,
                                 plan=dict(via=via_e, ready=ready_e, residual=res_e, clearance=gap_e,
                                           t_start=round(state['step']*dt, 2)))
                if args.reach_speed > 0:  # v30: on as soon as the pelvis is slow
                    report['reach_speed_wait_s'] = stand_slow(row, 6.)
                elif not (args.fine_speed > 0 and args.fine_continuous):
                    stand_facing(row, 6.)
                if args.walk_in > 0:
                    here = obs['floating_base_pose'].copy()
                    stage('approach', target=arc_end.round(3).tolist(), pelvis=here[:3].round(3).tolist(),
                          yaw_deg=round(float(np.degrees(yaw_of(here))), 1),
                          position_error_m=round(float(np.linalg.norm(here[:2]-arc_end)), 3))
                    if args.fine_speed > 0:
                        fine_dock(row)
                        if args.fine_continuous and np.linalg.norm(obs['floating_base_vel'][:2]) > .05:
                            stand_facing(row, 4.)  # walked on from the arc and already within tolerance: stand
                    else:
                        spline, length = arc((*here[:2], np.degrees(facing)), tuple((here[:2]+stance)/2), stance, facing)
                        follow(spline, length, np.inf, row, predict=False)
                        stand_facing(row, 6.)
                report['dock_log'], report['tuck_log'] = dock_log, tuck_log
                pelvis = obs['floating_base_pose'].copy()
                # hold the measured docked heading from here on (planner frame: rotated by the switch heading yaw0)
                sonic.hold_facing = tuple(Rotation.from_euler('z', yaw_of(pelvis)-yaw0).apply([1., 0., 0.]))
                stage('dock', stance_target=[*stance.round(3).tolist(), round(float(np.degrees(facing)), 1)],
                      pelvis=pelvis[:3].round(3).tolist(), yaw_deg=round(float(np.degrees(yaw_of(pelvis))), 1),
                      position_error_m=round(float(np.linalg.norm(pelvis[:2]-stance)), 3), planner_yaw0_deg=round(float(np.degrees(yaw0)), 1),
                      notice=dock_notice)
                row = np.asarray(obs['body_q'], float).copy()
                if args.walk_only:
                    raise StageFailure('walk only: stopped at the stance')

                # reach_check: right-edge grasps on the measured garment (preferred height, depth and finger direction
                # first), IK from the measured state.
                cloth0 = garment_q()
                ik = ArmIK(mjcf, ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint', *ARM], body=f'{GRASP}_hand_base_link')
                ik.ranges[0] = np.clip([-WAIST_YAW_LIMIT, WAIST_YAW_LIMIT], *ik.m.joint('waist_yaw_joint').range)
                ik.ranges[1] = np.clip([-WAIST_ROLL_LIMIT, WAIST_ROLL_LIMIT], *ik.m.joint('waist_roll_joint').range)
                ik.ranges[2] = np.clip([-WAIST_PITCH_LIMIT, WAIST_PITCH_LIMIT], *ik.m.joint('waist_pitch_joint').range)
                ik_arm = ArmIK(mjcf, ARM, body=f'{GRASP}_hand_base_link')
                ik_fb = ArmIK(mjcf, ARM, body=f'{GRASP}_hand_base_link')  # outer-loop correction
                wrist = [ARM.index(f'{GRASP}_wrist_{j}_joint') for j in ('roll', 'pitch', 'yaw')]
                if args.wrist_feedback_weight < 1.:  # experimental: shoulder and elbow take the position error
                    ik_fb.weights[wrist] = args.wrist_feedback_weight
                ik_arm4 = ArmIK(mjcf, ARM[:4], body=f'{GRASP}_hand_base_link')  # experimental: hand position by shoulder and elbow, wrist held
                if args.wrist_human_range:  # v32: the wrist's deviation within a person's range in every planned motion
                    for ik_ in (ik, ik_arm, ik_fb):
                        k_ = ik_.joints.index(f'{GRASP}_wrist_pitch_joint')
                        ik_.ranges[k_] = np.clip(np.radians(WRIST_DEVIATION_DEG), *ik_.m.joint(f'{GRASP}_wrist_pitch_joint').range)
                # v25 (--gaze: the head follows the garment down into the bag instead of staring ahead).
                # G1 has no neck and the head camera sits on torso_link, so the robot looks with its waist: at every tick
                # the yaw and pitch that point the head camera's axis at the garment's centroid (Newton steps on a
                # finite-difference Jacobian), towards which the commanded waist moves by a first-order lag (GAZE_TAU_S)
                # and at most GAZE_RATE_DEG_S; the right hand stays on its planned position (shoulder and elbow, the wrist
                # as planned) and the left hand where it hung when the gaze began (leaning, the hanging left hand swung
                # into the bag's opening).
                gaze = dict(on=False)
                if args.gaze:
                    from humanoid_newton.rendering.camera_mounts import optical_pose
                    cam_pos, cam_rot = optical_pose('head')
                    cam_axis = cam_rot.apply([0., 0., -1.])  # a USD camera looks along its -z
                    LEFT4 = [f'{FREE}_{j}_joint' for j in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow')]
                    ik_left4 = ArmIK(mjcf, LEFT4, body=f'{FREE}_hand_base_link')
                    torso_id = ik.m.body('torso_link').id
                    i_yaw, i_pitch = names.index('waist_yaw_joint'), names.index('waist_pitch_joint')

                    def view_angles(q, target):
                        """Heading and depression (rad) of the head camera's axis, and of the line to `target`."""
                        ik.set(pelvis, names, q)
                        R, p_ = ik.d.xmat[torso_id].reshape(3, 3), ik.d.xpos[torso_id]
                        a, d = R@cam_axis, target-(R@cam_pos+p_)
                        d = d/np.linalg.norm(d)
                        return np.array([np.arctan2(a[1], a[0]), -np.arcsin(np.clip(a[2], -1., 1.))]), \
                            np.array([np.arctan2(d[1], d[0]), -np.arcsin(np.clip(d[2], -1., 1.))])

                    def gaze_waist(q, target):
                        q = np.array(q, float)
                        for _ in range(3):
                            now_, want_ = view_angles(q, target)
                            err = np.r_[np.angle(np.exp(1j*(want_[0]-now_[0]))), want_[1]-now_[1]]
                            J = np.zeros((2, 2))
                            for c_, i_ in enumerate((i_yaw, i_pitch)):
                                q_ = q.copy()
                                q_[i_] += 1e-3
                                d_ = view_angles(q_, target)[0]-now_
                                J[:, c_] = [np.angle(np.exp(1j*d_[0])), d_[1]]
                                J[:, c_] /= 1e-3
                            q[[i_yaw, i_pitch]] += np.linalg.lstsq(J, err, rcond=None)[0]
                            q[i_yaw] = np.clip(q[i_yaw], *np.radians(GAZE_YAW_DEG))
                            q[i_pitch] = np.clip(q[i_pitch], *sorted(np.radians(GAZE_PITCH_DEG)*gaze['down_sign']))
                        return q[[i_yaw, i_pitch]]

                    def gaze_row(row, pose):
                        target = garment_q().mean(0)
                        q_ = row.copy()
                        q_[i_yaw], q_[i_pitch] = gaze['w']
                        want = gaze_waist(q_, target)
                        step_ = np.radians(GAZE_RATE_DEG_S)*.02
                        gaze['w'] = gaze['w']+np.clip((.02/GAZE_TAU_S)*(want-gaze['w']), -step_, step_)
                        row = row.copy()
                        row[i_yaw], row[i_pitch] = gaze['w']
                        if state['stage'] == 'release':  # v25b: the palm stays as planned (down), the wrist takes the lean
                            row, _, _ = ik_arm.solve(pelvis, names, row, pose[0], pose[1], posture={n: row[names.index(n)] for n in ARM})
                        else:
                            row, _ = solve_position(ik_arm4, pelvis, names, row, pose[0], {n: row[names.index(n)] for n in ARM})
                        row, _ = solve_position(ik_left4, pelvis, names, row, gaze['left'], {n: row[names.index(n)] for n in LEFT4})
                        ik_arm.set(pelvis, names, row)
                        return row, ik_arm.pose()

                    def gaze_start():
                        q_ = np.asarray(obs['body_q'], float)
                        ik_left4.set(pelvis, names, q_)
                        # which sign of waist pitch looks down: the depression after a small positive pitch
                        q1 = q_.copy()
                        q1[i_pitch] += .05
                        gaze['down_sign'] = 1. if view_angles(q1, np.zeros(3))[0][1] > view_angles(q_, np.zeros(3))[0][1] else -1.
                        gaze.update(on=True, w=q_[[i_yaw, i_pitch]].copy(), left=ik_left4.pose()[0], prev=None, log=[])
                        report['gaze'] = gaze['log']  # filled as it goes, kept when a stage fails
                posture = natural_posture(GRASP)
                tried = []
                facing_now = yaw_of(pelvis)
                # Among the reachable candidates (secure depth first) the one whose arm (pregrasp and grasp states) stays farthest from the
                # hamper and the stand's collision shapes: in front of the hamper the garment's right edge hangs beside
                # the stand's converging legs (fingers pointing at them pushed the hand 6 cm up).
                props_now = body_now()
                best = None
                elevations = [float(e) for e in args.grasp_elevations.split(',')]
                for height, depth, turn, elev in [(h, d, t, e) for h in (args.grasp_z, args.grasp_z-.04, args.grasp_z+.04)
                                                  for d in [float(x) for x in args.grasp_depths.split(',')]
                                                  for t in (0., -15., -30., 15.) for e in elevations]:
                    p_grasp, r_grasp, gap = edge_grasp(cloth0, height, facing_now, depth, facing_now+np.radians(turn))
                    if elev:  # experimental: fingers inclined up along the forearm (about the palm-normal axis)
                        r_grasp = r_grasp*Rotation.from_euler('x', elev, degrees=True)
                        p_grasp = gap-r_grasp.apply(CENTER[GRASP])
                    p_pre = p_grasp-args.approach_back_m*r_grasp.apply([0., 1., 0.])
                    states, residual = [], 0.
                    for target in (p_pre, p_grasp):
                        q_c, perr, _ = ik.solve(pelvis, names, obs['body_q'], target, r_grasp, posture=posture)
                        states.append(q_c)
                        residual = max(residual, perr)
                    gaps_c = [clearance(ik, pelvis, names, states, props_now, every=1, hand=RIGHT_OPEN),
                              clearance(ik, pelvis, names, states[-1:], props_now, every=1, hand=HAND_CLOSED)]
                    margin = min(g[k]['min_m'] for g in gaps_c for k in ('hamper', 'stand'))
                    bend = wrist_bend(ik, pelvis, names, states[-1])
                    natural = max(wrist_naturalness(q_s, names) for q_s in states)
                    tried.append(dict(height_m=round(height, 3), edge_depth_m=depth, finger_turn_deg=turn, elevation_deg=elev,
                                      ik_residual_m=round(residual, 4), clearance_m=round(margin, 3), wrist_bend_deg=round(bend, 1),
                                      wrist_natural=round(natural, 2)))
                    reach = residual <= REACH_TOLERANCE_M
                    if args.grasp_natural and args.grasp_min_clearance > 0:  # experimental: the most natural wrist
                        ok = margin >= args.grasp_min_clearance
                        key = (True, depth >= SECURE_DEPTH_M, ok, -natural if ok else margin) if reach else (False, False, False, -residual)
                        if args.grasp_prefer_depth > 0:  # v10: the preferred depth first among the clear ones
                            key = key[:3]+(reach and ok and abs(depth-args.grasp_prefer_depth) < 1e-6,)+key[3:]
                    elif args.grasp_min_clearance > 0:  # experimental: the least bent wrist among those clear enough
                        ok = margin >= args.grasp_min_clearance
                        key = (True, depth >= SECURE_DEPTH_M, ok, -bend if ok else margin) if reach else (False, False, False, -residual)
                    else:
                        key = (True, depth >= SECURE_DEPTH_M, margin) if reach else (False, False, -residual)
                    if best is None or key > best[0]:
                        best = (key, p_grasp, r_grasp, gap, tried[-1])
                _, p_grasp, r_grasp, gap, chosen = best
                p_pre = p_grasp-args.approach_back_m*r_grasp.apply([0., 1., 0.])  # along the (possibly inclined) fingers
                report['grasp_candidates'] = tried
                stage('reach_check', chosen=chosen, tried=len(tried), gap_centre=gap.round(4).tolist(),
                      hand_base_target=p_grasp.round(4).tolist())

                hand_body, arm = body[f'{GRASP}_hand_base_link'], [names.index(n) for n in ARM]
                track = dict(bias=np.zeros(7), applied=np.zeros(7), ticks=0)
                report['arm_tracking'] = []  # per correction: hand error, outer-loop bias, sent and measured arm joints

                def hand_pose():
                    xq = manager.get_state_0().body_q.numpy()[hand_body]
                    return xq[:3].copy(), Rotation.from_quat(xq[3:7])

                def run_path(path, poses, extra=0, span=None):
                    """Joint rows to SONIC at 50 Hz with the outer-loop correction of eai_fridge_open.py, every fifth
                    policy tick across calls (one-row calls while the hand closes or opens must not correct every
                    tick: that is five times the gain, and the hand shook 3-6 mm per frame while closing). `span`
                    (start, stop): only those rows of `path`, the feed-forward velocity still from the whole path."""
                    first, stop = span if span is not None else (0, len(path)+extra)
                    for j in range(first, stop):
                        i = min(j, len(path)-1)
                        track['ticks'] += 1
                        base_row, pose_i = np.array(path[i], float), poses[i]
                        if gaze['on']:  # v25: the waist turns the head camera to the garment
                            base_row, pose_i = gaze_row(base_row, pose_i)
                            if track['ticks'] % 5 == 1:
                                gaze['log'].append((round(state['step']*dt, 2), *np.degrees(gaze['w']).round(1).tolist()))
                        if track['ticks'] % 5 == 1:
                            p_meas, r_meas = hand_pose()
                            p_des, r_des = pose_i
                            e = np.r_[p_des-p_meas, (r_des*r_meas.inv()).as_rotvec()]
                            ik_fb.set(obs['floating_base_pose'], names, obs['body_q'])
                            track['bias'] = np.clip(track['bias']+.3*ik_fb.delta(e), -.6, .6)
                            if args.wrist_feedback_limit_deg > 0:
                                lim = np.radians(args.wrist_feedback_limit_deg)
                                track['bias'][wrist] = np.clip(track['bias'][wrist], -lim, lim)
                            if args.release_wrist_free and state['stage'] == 'release':  # v8: the wrist as commanded
                                track['bias'][wrist] = 0.
                        track['applied'] += SONIC_BIAS_ALPHA*(track['bias']-track['applied'])
                        row = base_row.copy()
                        row[arm] += track['applied']
                        if args.wrist_human_range:  # v32: the correction too (it took the lift's wrist to 21.9 radial)
                            i_dev = names.index(f'{GRASP}_wrist_pitch_joint')
                            row[i_dev] = np.clip(row[i_dev], *np.radians(WRIST_DEVIATION_DEG))
                        if track['ticks'] % 5 == 1:
                            report['arm_tracking'].append(dict(
                                t=round(state['step']*dt, 2), stage=state['stage'], hand_error_m=e[:3].round(4).tolist(),
                                bias=track['bias'].round(3).tolist(), sent=row[arm].round(3).tolist(),
                                measured=np.asarray(obs['body_q'], float)[arm].round(3).tolist(),
                                waist_sent=row[[names.index(n) for n in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]].round(3).tolist()))
                        velocity = (np.asarray(path[min(i+1, len(path)-1)])-path[i])*50
                        if gaze['on']:
                            velocity = np.zeros_like(row) if gaze['prev'] is None else (base_row-gaze['prev'])*50
                            gaze['prev'] = base_row
                        sonic.send(row, velocity)
                        physics_tick()

                def task_path(q_start, p0, r0, p1, r1, seconds):
                    """Joint rows along a smoothstep line (orientation slerp), waist and arm IK per 20 ms row; residuals
                    as spline_path (the stage checks below measure the hand)."""
                    slerp = Slerp([0., 1.], Rotation.concatenate([r0, r1]))
                    path, poses, q, worst = [], [], np.array(q_start, float), 0.
                    for s_ in np.linspace(0., 1., int(seconds*50)+1):
                        s_ = s_*s_*(3-2*s_)
                        p_, r_ = p0+s_*(p1-p0), slerp([s_])[0]
                        q, perr, rerr = ik.solve(pelvis, names, q, p_, r_, posture=posture)
                        worst = max(worst, perr)
                        path.append(q.copy())
                        poses.append((p_, r_))
                    if worst > .01:
                        print(f'NOTICE path IK residual up to {worst:.4f} m (outer loop corrects)', flush=True)
                    return path, poses

                def garment_moved():
                    return round(float(np.linalg.norm(garment_q()-cloth0, axis=1).max()), 3)

                # raise_hand: the right hand from hanging up in front of the right shoulder, close to the body and over
                # the bag's frame (READY_*), position only (natural elbow lift); the left arm stays hanging.
                state['stage'] = 'raise_hand'
                forward = np.array([np.cos(facing_now), np.sin(facing_now)])
                left = np.array([-forward[1], forward[0]])
                ik.set(pelvis, names, obs['body_q'])
                lateral = float(np.dot(ik.body_position(f'{GRASP}_shoulder_pitch_link')[:2]-pelvis[:2], left))
                point = lambda w: np.r_[pelvis[:2]+w[0]*forward+(lateral+LAT*w[1])*left, w[2]]
                p_now, _ = hand_pose()
                q_now, props_now = np.asarray(obs['body_q'], float), body_now()
                if args.continuous_reach:
                    # v23 (--continuous-reach: from the hanging arm to the grasp in one motion, without
                    # the stop at READY): the separate stages' own joint paths, planned as they are (the raise by
                    # RAISE_VIA to READY with the most clearance, the move to the pregrasp turning into the grasp
                    # orientation, the slide along the fingers), overlapped in time and superposed in joint space, each
                    # path's increment added from its start, as a person's reach blends one sub-movement into the next:
                    # the hand passes near READY and the pregrasp without stopping, the wrist angles stay those of the
                    # stage paths, and from the end of the orientation on the path is the stage's own straight slide.
                    # The thumb turns into opposition at the end of the raise (the hand about at READY); when the
                    # orientation ends (the slide --overlap-approach-s in, the hand about 9 cm short of the grasp) the
                    # measured hand must be open and oriented (the mandatory sequence's evidence), else the reference
                    # waits there (1 s at most). A first version, one spline through READY arriving at the pregrasp along
                    # the fingers (AB1), bulged between READY and the pregrasp and bent the wrist sideways to 38-45 deg.
                    best = None
                    for via in (RAISE_VIAS if not args.walk_stand_arms else [None]):  # v30: standing hand straight to READY
                        for ready in READIES:
                            points_ = [p_now, point(ready)] if via is None else [p_now, point(via), point(ready)]
                            candidate = position_path(ik_arm4 if args.arm_only_raise else ik_arm, posture, pelvis, names,
                                                      q_now, points_, args.raise_s, notice=False)
                            gap_c = clearance(ik, pelvis, names, candidate[0], props_now)
                            margin = min(gap_c['hamper']['min_m'], gap_c['stand']['min_m'])
                            if best is None or margin > best[0]:
                                best = (margin, via, ready, candidate, gap_c)
                    _, via, ready, (raise_rows, _, raise_residual), _ = best
                    p_via, p_ready = None if via is None else point(via), point(ready)
                    via = [] if via is None else via  # reported as []: no via
                    ik.set(pelvis, names, raise_rows[-1])
                    orient_rows, _ = task_path(raise_rows[-1], *ik.pose(), p_pre, r_grasp, args.orient_s)
                    slide_rows, _ = task_path(orient_rows[-1], p_pre, r_grasp, p_grasp, r_grasp, args.approach_s)
                    k_open = len(raise_rows)-1                                   # end of the raise: the thumb turns
                    k1 = k_open-int(round(args.overlap_orient_s*50))             # the orientation starts
                    k_oriented = k1+len(orient_rows)-1                           # ... and ends
                    k2 = k_oriented-int(round(args.overlap_approach_s*50))       # the slide starts
                    parts = [(np.asarray(raise_rows), 0), (np.asarray(orient_rows), k1), (np.asarray(slide_rows), k2)]
                    path, poses = [], []
                    now_ = state['step']*dt
                    for row in range(k2+len(slide_rows)):
                        q_ = parts[0][0][min(row, k_open)].copy()
                        for (rows_p, start), (prev, _) in zip(parts[1:], parts[:-1]):
                            f_ = min(max(row-start, 0), len(rows_p)-1)
                            # the increment along this part, plus its start's IK offset from the previous part's end
                            q_ += rows_p[f_]-rows_p[0]+(f_/(len(rows_p)-1))*(rows_p[0]-prev[-1])
                        if relax['start'] is not None:  # v31: the left arm goes on relaxing on the same schedule
                            q_ = relaxed(q_, at=now_+.02*row)
                        path.append(q_)
                        ik.set(pelvis, names, q_)
                        poses.append(ik.pose())
                    gaps_c = dict(raise_hand=clearance(ik, pelvis, names, path[:k_open+1], props_now),
                                  orient_hand=clearance(ik, pelvis, names, path[k_open:k_oriented+1], props_now, hand=RIGHT_OPEN),
                                  approach_object=clearance(ik, pelvis, names, path[k_oriented:], props_now, hand=RIGHT_OPEN))
                    report['continuous_reach'] = dict(via=list(via), ready=list(ready), rows=[k1, k_open, k2, k_oriented, len(path)-1])
                    run_path(path, poses, span=(0, k1))
                    state['stage'] = 'orient_hand'
                    run_path(path, poses, span=(k1, k_open))
                    stage('raise_hand', hand_m=hand_pose()[0].round(3).tolist(), path_ik_residual_m=raise_residual,
                          clearance=gaps_c['raise_hand'], via=list(via), ready=list(ready), continuous=True)
                    state['right'] = RIGHT_OPEN.copy()  # the thumb turns on the way
                    run_path(path, poses, span=(k_open, k2))
                    state['stage'] = 'approach_object'
                    run_path(path, poses, span=(k2, k_oriented))
                    waited = 0
                    while True:  # evidence before the hand reaches the cloth: open and oriented, else wait here
                        open_error = float(np.abs(obs[f'{GRASP}_hand_q']-RIGHT_OPEN).max())
                        p_hand, r_hand = hand_pose()
                        errors = (float(np.linalg.norm(p_hand-poses[k_oriented][0])),
                                  float(np.linalg.norm((r_grasp*r_hand.inv()).as_rotvec())))
                        if (open_error < .05 and errors[1] <= .12) or waited >= 50:
                            break
                        run_path([path[k_oriented]], [poses[k_oriented]])
                        waited += 1
                    stage('open_hand', open_error_rad=round(open_error, 3), continuous=True)
                    if open_error > .08:
                        raise StageFailure(f'right hand did not open ({open_error:.3f} rad)')
                    stage('orient_hand', position_error_m=round(errors[0], 4), orientation_error_rad=round(errors[1], 3),
                          garment_moved_m=garment_moved(), clearance=gaps_c['orient_hand'], waited_s=round(waited/50, 2))
                    if errors[1] > .12:
                        raise StageFailure('hand not oriented for the grasp')
                    approach_gap = gaps_c['approach_object']
                    run_path(path, poses, span=(k_oriented, len(path)))
                else:
                    # the arm alone (waist still): with the waist in the IK the hanging left hand swayed to 2.1-4.9 cm of
                    # the hamper while raising and lowering; the route with the largest clearance
                    best = None
                    if early['plan'] is not None:  # v19: already raised while docking; hold READY under the outer loop
                        rest_ = [np.array(r_, float) for r_ in early['rows'][min(early['i'], len(early['rows'])-1):]]
                        early['rows'] = []  # the rows not yet sent while docking go now, under the outer loop
                        p_via, p_ready = point(early['plan']['via']), point(early['plan']['ready'])
                        path, poses = rest_, []
                        for r_ in rest_:
                            ik_arm.set(pelvis, names, r_)
                            poses.append(ik_arm.pose())
                        run_path(path, poses, extra=10)
                        stage('raise_hand', hand_m=hand_pose()[0].round(3).tolist(), path_ik_residual_m=early['plan']['residual'],
                              clearance=early['plan']['clearance'], via=list(early['plan']['via']), ready=list(early['plan']['ready']),
                              early=True, started_s=early['plan']['t_start'])
                    for via in (RAISE_VIAS if early['plan'] is None else []):
                        for ready in READIES:
                            candidate = position_path(ik_arm4 if args.arm_only_raise else ik_arm, posture, pelvis, names, q_now,
                                                      [p_now, point(via), point(ready)], 1.5, notice=False)
                            gap_c = clearance(ik, pelvis, names, candidate[0], props_now)
                            margin = min(gap_c['hamper']['min_m'], gap_c['stand']['min_m'])
                            if best is None or margin > best[0]:
                                best = (margin, via, ready, candidate, gap_c)
                    if early['plan'] is None:
                        _, via, ready, (path, poses, raise_residual), gap_m = best
                        p_via, p_ready = point(via), point(ready)
                        run_path(path, poses, extra=5 if args.fast_hand else 15)
                        stage('raise_hand', hand_m=hand_pose()[0].round(3).tolist(), path_ik_residual_m=raise_residual, clearance=gap_m,
                              via=list(via), ready=list(ready))

                    # open_hand: thumb rotated into opposition, fingers open, in front of the shoulder; verify measured joints.
                    state['stage'], state['right'] = 'open_hand', RIGHT_OPEN.copy()
                    if args.fast_hand:  # experimental: on as soon as the measured hand is open (0.2-1 s)
                        for i in range(50):
                            run_path([path[-1]], [poses[-1]])
                            if i >= 9 and float(np.abs(obs[f'{GRASP}_hand_q']-RIGHT_OPEN).max()) < .05:
                                break
                    else:
                        run_path([path[-1]], [poses[-1]], extra=50)
                    open_error = float(np.abs(obs[f'{GRASP}_hand_q']-RIGHT_OPEN).max())
                    stage('open_hand', open_error_rad=round(open_error, 3))
                    if open_error > .08:
                        raise StageFailure(f'right hand did not open ({open_error:.3f} rad)')

                    # orient_hand: to the pregrasp over the bag, turning into the grasp orientation, before any approach.
                    state['stage'] = 'orient_hand'
                    p_now, r_now = hand_pose()
                    path, poses = task_path(np.asarray(obs['body_q'], float), p_now, r_now, p_pre, r_grasp, args.orient_s)
                    gap_m = clearance(ik, pelvis, names, path, body_now(), hand=RIGHT_OPEN)
                    run_path(path, poses, extra=args.orient_hold_ticks if args.fast_hand else 40)
                    p_hand, r_hand = hand_pose()
                    errors = (float(np.linalg.norm(p_hand-p_pre)), float(np.linalg.norm((r_grasp*r_hand.inv()).as_rotvec())))
                    stage('orient_hand', position_error_m=round(errors[0], 4), orientation_error_rad=round(errors[1], 3),
                          garment_moved_m=garment_moved(), clearance=gap_m)
                    if errors[1] > .12:
                        raise StageFailure('hand not oriented for the grasp')

                    # approach_object + settle_hand: slide along the fingers so the cloth enters the thumb-finger gap, stop.
                    state['stage'] = 'approach_object'
                    path, poses = task_path(path[-1], p_pre, r_grasp, p_grasp, r_grasp, args.approach_s)
                    approach_gap = clearance(ik, pelvis, names, path, body_now(), hand=RIGHT_OPEN)
                    run_path(path, poses)
                state['stage'] = 'settle_hand'
                run_path([path[-1]], [poses[-1]], extra=10 if args.fast_hand else 20)
                p_hand, r_hand = hand_pose()
                d = garment_q()-(p_hand+r_hand.apply(CENTER[GRASP]))
                in_gap = int(((np.linalg.norm(d[:, :2], axis=1) < GAP_RADIUS_M) & (np.abs(d[:, 2]) < GAP_RADIUS_M)).sum())
                stage('settle_hand', cloth_vertices_in_gap=in_gap, garment_moved_m=garment_moved(),
                      hand_error_m=round(float(np.linalg.norm(p_hand-p_grasp)), 4), approach_clearance=approach_gap)
                if in_gap < 2:
                    raise StageFailure('no cloth in the thumb-finger gap')
                if args.palm_check_m > 0:  # v17: the cloth against the palm before closing (confirmed enclosure)
                    from eai_prop_clearance import to_world
                    palm_pts = robot_clouds(mjcf, spacing=.004)[1][f'{GRASP}_hand_base_link']
                    palm_gap = lambda: float(cKDTree(to_world(palm_pts, body_now()[body[f'{GRASP}_hand_base_link']]))
                                             .query(garment_q())[0].min())
                    fingers = r_grasp.apply([0., 1., 0.])
                    advanced, gaps, stop_ = 0., [round(palm_gap(), 4)], 'close enough'
                    while gaps[-1] > args.palm_check_m:
                        step_ = min(gaps[-1]-(PALM_ONCE_TARGET_M if args.palm_advance_once else .015),
                                    args.palm_advance_max_m-advanced)
                        if step_ < .005:
                            stop_ = 'advance limit'
                            break
                        path_a, poses_a = task_path(path[-1], p_grasp+advanced*fingers, r_grasp,
                                                    p_grasp+(advanced+step_)*fingers, r_grasp,
                                                    (.25+4.*step_) if args.palm_advance_once else .4+5.*step_)
                        gap_a = clearance(ik, pelvis, names, path_a, body_now(), hand=RIGHT_OPEN)
                        if min(gap_a['hamper']['min_m'], gap_a['stand']['min_m']) < .015:
                            stop_ = 'props too close'
                            break
                        run_path(path_a, poses_a, extra=0 if args.palm_advance_once else 10)
                        path, poses = path_a, poses_a
                        advanced += step_
                        gaps.append(round(palm_gap(), 4))
                    stage('palm_check', palm_gap_m=gaps, advanced_m=round(advanced, 3), stop=stop_)

                # close_hand: ramp the closure, hold; confirm the hold by opposed thumb/palm and finger contacts.
                state['stage'] = 'close_hand'
                closing_from = state['step']*dt
                hand_close = HAND_CLOSED.copy()  # thumb yaw, thumb pitch, index, middle, ring, pinky
                if args.close_from_episode:  # v34: the five flexions as the real operator closed them; thumb yaw as is
                    hand_close[1:] = inspire_to_sim(ep[f'{GRASP}_hand_state'].min(0))[1:]
                if args.close_pinch is not None:  # v31: thumb, index and middle pinch; ring and pinky only relaxed
                    hand_close[4:6] = args.close_pinch
                if args.tuck_fingers is not None:  # v32: they stay curled
                    hand_close[4:6] = args.tuck_fingers
                if args.pinch_close is not None:  # v32: index and middle at most to the pinch (pads on the thumb)
                    hand_close[2:4] = np.minimum(hand_close[2:4], args.pinch_close)
                n_close = max(1, int(round(args.close_s*50)))  # v24: the closing ramp's length
                stalled, close_log = {}, []  # v32: driven joint -> (measured angle, cloth force) where the force held it
                if args.close_force_limit is None:
                    for i in range(n_close+1):
                        state['right'] = RIGHT_OPEN+min(1., i/n_close)*(hand_close-RIGHT_OPEN)
                        run_path([path[-1]], [poses[-1]])
                else:
                    # v32: force-limited closure, as the INSPIRE's: each driven joint moves on at the ramp's rate while its
                    # part's cloth force is under the limit and stops where it is at or over it, moving on again once the
                    # force falls (the hanging garment yields: pushed, it rose to 2000 at 0.34 rad and fell to 550 within
                    # 0.2 s). After the ramp the regulation goes on until every joint is closed or has held
                    # CLOSE_SETTLE_TICKS in a row, at most CLOSE_MORE_S.
                    drive = RIGHT_OPEN.copy()
                    rate = (hand_close-RIGHT_OPEN)/n_close
                    holding = dict.fromkeys(CLOSE_FORCE_PARTS, 0)
                    for i in range(n_close+int(round(CLOSE_MORE_S*50))+1):
                        if args.close_squeeze_n is None:
                            forces = solver.hand_forces(manager.get_state_0(), side=GRASP)
                            stops = {part: forces[part] >= args.close_force_limit for part in CLOSE_FORCE_PARTS.values()}
                        else:  # v34: on the squeezed fabric only, at the RH56DFX's grip
                            forces, pinching = solver.hand_forces(manager.get_state_0(), side=GRASP, pinched=True)
                            stops = {part: part in pinching and forces[part] >= squeeze_n(part)
                                     for part in CLOSE_FORCE_PARTS.values()}
                        measured = np.asarray(obs[f'{GRASP}_hand_q'], float)
                        close_log.append([round(state['step']*dt, 2), *measured[1:4].round(3).tolist(),
                                          *(round(forces[p_]) for p_ in ('thumb', 'index', 'middle', 'base_link'))])
                        drive[0] = RIGHT_OPEN[0]+min(1., i/n_close)*(hand_close[0]-RIGHT_OPEN[0])
                        for j, part in CLOSE_FORCE_PARTS.items():
                            if stops[part]:
                                if not holding[j]:  # stop where the finger is, not where its command ran ahead to
                                    drive[j] = min(drive[j], float(measured[j]))
                                holding[j] += 1
                            else:
                                drive[j] = min(drive[j]+rate[j], hand_close[j])
                                holding[j] = 0
                        state['right'] = drive.copy()
                        run_path([path[-1]], [poses[-1]])
                        if i >= n_close and all(drive[j] >= hand_close[j]-1e-6 or holding[j] >= CLOSE_SETTLE_TICKS
                                                for j in CLOSE_FORCE_PARTS):
                            break
                    measured = np.asarray(obs[f'{GRASP}_hand_q'], float)
                    stalled = {j: (round(float(measured[j]), 3), round(forces[part])) for j, part in CLOSE_FORCE_PARTS.items()
                               if drive[j] < hand_close[j]-1e-6}
                run_path([path[-1]], [poses[-1]], extra=15 if args.fast_hand else 25)
                records = [r for r in solver.contact_log if r['garment'] == args.garment and r['time_s'] >= closing_from]
                stage('close_hand', garment_state=solver.states[k_g], held_checks=solver.held[k_g],
                      max_opposition_deg=max((r['max_angle_deg'] for r in records), default=0.),
                      parts=sorted({p for r in records for p in r['parts']}), hand_q=obs[f'{GRASP}_hand_q'].round(3).tolist(),
                      stalled={HAND_DRIVEN[j]: v for j, v in stalled.items()})
                if close_log:  # t, thumb pitch, index, middle (rad); thumb, index, middle, palm cloth force
                    report['close_log'] = close_log
                if args.grip_hold_force and args.close_force_limit is not None:  # v32: the force limit holds on
                    held_q = np.asarray(obs[f'{GRASP}_hand_q'], float)  # at most GRIP_HOLD_MORE_RAD past where the close settled
                    state['grip'] = dict(limit=args.close_force_limit, rate=.5*rate, log=[],
                                         close=np.minimum(hand_close, held_q+GRIP_HOLD_MORE_RAD))
                    report['grip_log'] = state['grip']['log']  # t, thumb pitch, index, middle commands (lift, carry)
                if args.hold_confirm_s > 0:  # v32: a contact lost at the one latest check is not a lost hold
                    waited_ = 0
                    while solver.held[k_g] < 1 and waited_ < int(round(args.hold_confirm_s*50)):
                        run_path([path[-1]], [poses[-1]])
                        waited_ += 1
                    records = [r for r in solver.contact_log if r['garment'] == args.garment and r['time_s'] >= closing_from]
                    report['close_contacts'] = records[-30:]
                    report['hold_confirm_wait_s'] = round(waited_/50, 2)
                if solver.held[k_g] < 1:  # opposed contacts at the latest check (3 in a row: a self-set count)
                    raise StageFailure('no opposed thumb/palm and finger hold on the garment')

                # lift_check: up to just under the hook while pulling out between the robot and the hook tip, hand
                # position only with the wrist keeping its grasp angles; the garment must come off the hook (runtime:
                # every top vertex past the tip or over the branch) in hand.
                state['stage'] = 'lift_check'
                c0 = garment_q().mean(0)
                hook = cloths.hooks[k_g]
                to_pelvis = (pelvis[:2]-p_grasp[:2])/np.linalg.norm(pelvis[:2]-p_grasp[:2])
                to_tip = (hook['end']-hook['start'])[:2]/np.linalg.norm((hook['end']-hook['start'])[:2])
                pull = np.r_[(to_pelvis+to_tip)/np.linalg.norm(to_pelvis+to_tip), 0.]
                if args.pull_along_branch:  # v34: out along the branch itself (its 21 deg rise included),
                    # as the real operator slides the collar off the tip with the hand under the hook; the sideways
                    # share of the old pull (towards the pelvis) pressed the collar against the branch and the hook's
                    # rail friction held it once its top could no longer rise through the branch
                    pull = (hook['end']-hook['start'])/np.linalg.norm(hook['end']-hook['start'])
                q_held = np.asarray(obs['body_q'], float)
                carry_posture = dict(posture, **{n: float(q_held[names.index(n)]) for n in ARM if 'wrist' in n})
                top = hook['start'][2]-LIFT_BELOW_HOOK_M
                if args.lift_over_hook is not None:  # v35: the hand rises past the branch's tip height, as
                    # the real operator's wrist (+15-27 cm from a hold near the top, then 5-16 cm sideways): a hold
                    # near the top lifts the gathered top off the branch instead of sliding it along the rail
                    top = hook['end'][2]+args.lift_over_hook
                pull_out = PULL_OUT_M if args.pull_out_m is None else args.pull_out_m
                p_up = np.r_[p_grasp[:2], top]+.3*pull_out*pull   # mostly up first, a little out
                p_lift = np.r_[p_grasp[:2], top]+pull_out*pull     # then out
                path, poses, lift_residual = position_path(ik, carry_posture, pelvis, names, path[-1],
                                                           [hand_pose()[0], p_up, p_lift], args.pull_s)
                if args.left_hang_after_grasp:  # v31: the free left arm relaxes to hanging as the lift begins
                    left_ = [names.index(n) for n in ARMS_HANG_DEG if n.startswith(f'{FREE}_')]
                    from_ = np.asarray(path[0], float)[left_]
                    for i_, row_ in enumerate(path):
                        s_ = min(1., i_/(LEFT_HANG_S*50))
                        row_[left_] = from_+s_*s_*(3-2*s_)*(q_hold[left_]-from_)
                lift_gap = clearance(ik, pelvis, names, path, body_now(), hand=HAND_CLOSED)
                lift_from = state['step']*dt
                run_path(path, poses, extra=15)
                report['lift_contacts'] = [r for r in solver.contact_log  # the hold through the lift (diagnostics)
                                           if r['garment'] == args.garment and r['time_s'] >= lift_from][::2][:80]

                def at_hand():
                    p_h, r_h = hand_pose()
                    return int((np.linalg.norm(garment_q()-(p_h+r_h.apply(CENTER[GRASP])), axis=1) < .06).sum())
                if args.pull_retry_m > 0 and solver.states[k_g] != eai_cloth_runtime.FREE and at_hand() >= 2:
                    # v36: GreenLinen's collar still on the branch after the pull in 49 of ~290 runs with
                    # the garment in the hand (a top vertex under the branch short of the tip): on along the same pull
                    p_now = hand_pose()[0]
                    path_r, poses_r, res_r = position_path(ik, carry_posture, pelvis, names, path[-1],
                                                           [p_now, p_now+args.pull_retry_m*pull], args.pull_retry_s)
                    run_path(path_r, poses_r, extra=15)
                    report['pull_retry'] = dict(m=args.pull_retry_m, residual_m=res_r, at_hand=at_hand(),
                                                freed=bool(solver.states[k_g] == eai_cloth_runtime.FREE))
                    path, poses = path_r, poses_r
                    lift_residual = max(lift_residual, res_r)
                rise = float(garment_q().mean(0)[2]-c0[2])
                stage('lift_check', garment_rise_m=round(rise, 3), cloth_vertices_at_hand=at_hand(),
                      garment_state=solver.states[k_g], path_ik_residual_m=lift_residual, clearance=lift_gap,
                      hand_z_m=round(float(hand_pose()[0][2]), 3))
                if solver.states[k_g] != eai_cloth_runtime.FREE or at_hand() < 2:
                    raise StageFailure('garment not taken off the hook with the hand')

                # carry: one smooth path, high over the hamper (hem clear of the rim), then down into its opening, as the
                # real operator lowered the hand to about the rim before letting go.
                state['stage'] = 'carry'
                if args.gaze:
                    gaze_start()
                towards = obs['floating_base_pose'][:2]-cloths.hamper['centre'][:2]
                towards /= np.linalg.norm(towards)
                q_lift, p_lifted, props_now = path[-1], hand_pose()[0], body_now()
                best = None
                rim_z = float(cloths.hamper['centre'][2]+2*cloths.hamper['half'][2])
                hang0 = float(p_lifted[2]-garment_q()[:, 2].min())  # v31: the garment's length below the hand
                z_top = float(np.clip(rim_z+hang0+CARRY_CLEAR_M, CARRY_Z, CARRY_Z_MAX))
                def withdraw_points(p_t, r_t):  # straight up, or (v17) back along the fingers first, then up
                    if args.release_back_m <= 0:
                        return [p_t, p_t+np.r_[0., 0., WITHDRAW_UP_M]]
                    back = -args.release_back_m*r_t.apply([0., 1., 0.])
                    return [p_t, p_t+back, p_t+back+np.r_[0., 0., WITHDRAW_UP_M/2]]
                rights_ = ([float(r_) for r_ in args.drop_right.split(',')] if args.drop_right
                           else sorted({d[0] for d in DROPS}, reverse=True))
                drops_ = (DROPS if not args.drop_z and not args.drop_right else
                          [(r_, z_) for r_ in rights_
                           for z_ in ([float(z_) for z_ in args.drop_z.split(',')] if args.drop_z
                                      else sorted({d[1] for d in DROPS}))])
                for drop_right, lower_z in drops_:  # carry, tip and withdrawal planned per drop point; the most clearance
                    centre_c = cloths.hamper['centre'][:2]+args.drop_toward*towards+LAT*drop_right*np.array([-towards[1], towards[0]])
                    n_top = None
                    if args.carry_center:  # v31: over the rim at z_top, then straight down (planned uncorrected here)
                        top_c = position_path(ik, carry_posture, pelvis, names, q_lift, [p_lifted, np.r_[centre_c, z_top]],
                                              CARRY_TOP_S, notice=False)
                        down_c = position_path(ik, carry_posture, pelvis, names, top_c[0][-1],
                                               [np.r_[centre_c, z_top], np.r_[centre_c, lower_z]], CARRY_DOWN_S, notice=False)
                        n_top = len(top_c[0])
                        carry_c = (top_c[0]+down_c[0][1:], top_c[1]+down_c[1][1:], max(top_c[2], down_c[2]))
                    else:  # v31 (--carry-over): the middle point over the rim with the garment clear of it
                        carry_c = position_path(ik, carry_posture, pelvis, names, q_lift,
                                                [p_lifted, np.r_[centre_c, z_top if args.carry_over else CARRY_Z],
                                                 np.r_[centre_c, lower_z]],
                                                (args.carry_over_s or CARRY_OVER_S) if args.carry_over else 3.,
                                                notice=False)
                    q_t = (wrist_palm_down(ik, pelvis, names, carry_c[0][-1], -towards, max_roll_deg=args.release_max_roll_deg,
                                           max_flex_deg=args.release_max_flex_deg)
                           if args.release_palm_down else
                           wrist_tip_natural(ik, pelvis, names, carry_c[0][-1], -towards, args.release_tilt_deg,
                                             args.release_max_flex_deg) if args.release_natural
                           else wrist_tip_down(ik, pelvis, names, carry_c[0][-1], -towards, RELEASE_TILT_DEG, WRIST_USE))
                    ik.set(pelvis, names, q_t)
                    p_t, r_t = ik.pose()
                    out_c = position_path(ik, dict(posture, **{n: float(q_t[names.index(n)]) for n in ARM if 'wrist' in n}),
                                          pelvis, names, q_t, withdraw_points(p_t, r_t), 1., notice=False)
                    rows_c = list(carry_c[0])+[carry_c[0][-1]+s_*(q_t-carry_c[0][-1]) for s_ in np.linspace(0, 1, 16)]+list(out_c[0])
                    gap_c = clearance(ik, pelvis, names, carry_c[0], props_now, hand=HAND_CLOSED)  # carried in the fist
                    gap_o = clearance(ik, pelvis, names, rows_c[len(carry_c[0]):], props_now)   # opened, tipped, out
                    margin = min(g[k]['min_m'] for g in (gap_c, gap_o) for k in ('hamper', 'stand'))
                    if best is None or margin > best[0]:
                        best = (margin, centre_c, lower_z, carry_c, dict(carry=gap_c, release=gap_o), drop_right, n_top)
                _, centre, lower_z, (path, poses, carry_residual), carry_gap, drop_right, n_top = best
                carry_over = None
                if n_top is not None:  # v31: up and over, hover, then down with the measured garment over the centre
                    run_path(path[:n_top], poses[:n_top], extra=int(round(CARRY_HOVER_S*50)))
                    x_, p_h = garment_q(), hand_pose()[0]
                    low_ = x_[x_[:, 2] <= np.percentile(x_[:, 2], 30)]
                    mid_ = .5*(p_h[:2]+low_.mean(0)[:2])
                    corr = cloths.hamper['centre'][:2]-mid_
                    if np.linalg.norm(corr) > CARRY_CORRECT_MAX_M:
                        corr *= CARRY_CORRECT_MAX_M/np.linalg.norm(corr)
                    hang_ = float(p_h[2]-x_[:, 2].min())
                    z_low = float(np.clip(rim_z-DROP_BELOW_RIM_M+hang_, LOWER_Z_MIN, lower_z))
                    for k_ in (1., .5, 0.):  # the correction as far as the arm keeps clear of the hamper and the stand
                        down, down_poses, down_res = position_path(ik, carry_posture, pelvis, names, path[n_top-1],
                                                                   [np.r_[centre, z_top], np.r_[centre+k_*corr, z_low]],
                                                                   CARRY_DOWN_S, notice=False)
                        down_gap = clearance(ik, pelvis, names, down, body_now(), hand=HAND_CLOSED)
                        if min(down_gap['hamper']['min_m'], down_gap['stand']['min_m']) >= .02 or k_ == 0.:
                            break
                    carry_over = dict(z_top=round(z_top, 3), hang_lift_m=round(hang0, 3), hang_top_m=round(hang_, 3),
                                      correction_m=(k_*corr).round(3).tolist(), z_low=round(z_low, 3), down_residual_m=down_res,
                                      low_minus_hand=(low_.mean(0)[:2]-p_h[:2]).round(3).tolist())
                    path, poses = down, down_poses
                    carry_residual = max(carry_residual, down_res)
                    run_path(path, poses, extra=15)
                else:
                    run_path(path, poses, extra=15)
                stage('carry', cloth_vertices_at_hand=at_hand(), garment_in_hamper=round(hamper_share(cloths, garment_q()), 2),
                      garment_lowest_z=round(float(garment_q()[:, 2].min()), 3), path_ik_residual_m=carry_residual,
                      hand_error_m=round(float(np.linalg.norm(hand_pose()[0]-poses[-1][0])), 4), clearance=carry_gap,
                      drop=[round(float(drop_right), 3), round(float(lower_z), 3)], carry_over=carry_over)
                if at_hand() < 2:
                    raise StageFailure('garment lost during the carry')

                # release: open the whole hand (thumb out of opposition), turn the fingers down where the hand is so
                # the cloth slides off them, then back out along the fingers and up; the garment must end in the hamper.
                state['stage'] = 'release'
                closed = np.asarray(obs[f'{GRASP}_hand_q'], float).copy()
                release_open = RIGHT_OPEN if args.release_open_opposed else HANDS_OPEN  # v31
                if args.tuck_fingers is not None:  # v32: all four fingers open at the release: the curled ring and little
                    release_open = (RIGHT_OPEN_FULL if args.release_open_opposed else HANDS_OPEN).copy()  # fingers hooked
                    # the garment against the palm and held it 2 s through the withdrawal
                if not args.release_palm_down:
                    for i in range(26):
                        state['right'] = closed+min(1., i/25)*(release_open-closed)
                        run_path([path[-1]], [poses[-1]])
                q_low = np.array(path[-1], float)
                q_tilt = (wrist_palm_down(ik, pelvis, names, q_low, -towards, max_roll_deg=args.release_max_roll_deg,
                                          max_flex_deg=args.release_max_flex_deg)
                          if args.release_palm_down else
                          wrist_tip_natural(ik, pelvis, names, q_low, -towards, args.release_tilt_deg,
                                            args.release_max_flex_deg) if args.release_natural
                          else wrist_tip_down(ik, pelvis, names, q_low, -towards, RELEASE_TILT_DEG, WRIST_USE))
                path, poses = [], []
                for s_ in np.linspace(0., 1., int(RELEASE_TILT_S*50)+1):
                    path.append(q_low+s_*s_*(3-2*s_)*(q_tilt-q_low))
                    ik.set(pelvis, names, path[-1])
                    poses.append(ik.pose())
                release_gap = clearance(ik, pelvis, names, path, body_now(), hand=HAND_CLOSED if args.release_palm_down else None)
                run_path(path, poses, extra=0 if args.release_palm_down else int(RELEASE_HOLD_S*50))
                withdrawn = False
                if args.release_palm_down and args.release_open_withdraw:  # v32: open while drawing the hand out
                    p_tilt = hand_pose()[0]
                    ik.set(pelvis, names, q_tilt)
                    r_tilt = ik.pose()[1]
                    path, poses, _ = position_path(ik_arm4 if args.release_withdraw_arm else ik,
                                                   dict(posture, **{n: float(q_tilt[names.index(n)]) for n in ARM
                                                                    if 'wrist' in n}),
                                                   pelvis, names, path[-1], withdraw_points(p_tilt, r_tilt),
                                                   1.2 if args.release_back_m > 0 else 1.)
                    withdraw_gap = clearance(ik, pelvis, names, path, body_now())
                    for i in range(len(path)+25):
                        state['right'] = closed+min(1., i/25)*(release_open-closed)
                        run_path(path, poses, span=(min(i, len(path)-1), min(i, len(path)-1)+1))
                    withdrawn = True
                elif args.release_palm_down:  # v18: palm down, then open the whole hand over the bag and let it fall
                    for i in range(26):
                        state['right'] = closed+min(1., i/25)*(release_open-closed)
                        run_path([path[-1]], [poses[-1]])
                    run_path([path[-1]], [poses[-1]], extra=int(RELEASE_HOLD_S*50))
                    if args.release_slide:  # v31: cloth still on the opened hand: fingers down until it slides off
                        hand_ids_ = [i_ for n_, i_ in body.items() if n_.startswith(f'{GRASP}_hand')]
                        on_hand = lambda: int((cKDTree(body_now()[hand_ids_, :3]).query(garment_q())[0] < .03).sum())
                        slide = dict(on_hand_before=on_hand())
                        if slide['on_hand_before'] > 0:
                            iy_ = names.index(f'{GRASP}_wrist_yaw_joint')
                            cands_ = []
                            for sgn_ in (1., -1.):  # the flexion direction that turns the fingers down
                                q_ = np.array(q_tilt, float)
                                q_[iy_] = float(np.clip(q_[iy_]+sgn_*np.radians(RELEASE_SLIDE_FLEX_DEG),
                                                        -np.radians(RELEASE_SLIDE_MAX_FLEX_DEG), np.radians(RELEASE_SLIDE_MAX_FLEX_DEG)))
                                ik.set(pelvis, names, q_)
                                cands_.append((float(ik.pose()[1].apply([0., 1., 0.])[2]), q_))
                            q_slide = min(cands_, key=lambda c_: c_[0])[1]
                            path, poses = [], []
                            for s_ in np.linspace(0., 1., int(RELEASE_SLIDE_S*50)+1):
                                path.append(q_tilt+s_*s_*(3-2*s_)*(q_slide-q_tilt))
                                ik.set(pelvis, names, path[-1])
                                poses.append(ik.pose())
                            run_path(path, poses)
                            waited = 0
                            while waited < RELEASE_SLIDE_WAIT_S*50 and on_hand() > 0:
                                run_path([path[-1]], [poses[-1]], extra=5)
                                waited += 5
                            q_tilt = q_slide  # the withdrawal keeps these wrist angles
                            slide.update(flexion_deg=round(float(np.degrees(q_slide[iy_])), 1), waited_s=round(waited/50, 2))
                        slide['on_hand_after'] = on_hand()
                        report['release_slide'] = slide
                if not withdrawn:
                    p_tilt = hand_pose()[0]
                    ik.set(pelvis, names, q_tilt)
                    r_tilt = ik.pose()[1]
                    path, poses, _ = position_path(ik_arm4 if args.release_withdraw_arm else ik,
                                                   dict(posture, **{n: float(q_tilt[names.index(n)]) for n in ARM
                                                                    if 'wrist' in n}),
                                                   pelvis, names, path[-1], withdraw_points(p_tilt, r_tilt),
                                                   1.2 if args.release_back_m > 0 else 1.)
                    withdraw_gap = clearance(ik, pelvis, names, path, body_now())
                    run_path(path, poses, extra=25)
                share = hamper_share(cloths, garment_q()) if not args.outline_share else outline_share(garment_q())
                stage('release', garment_in_hamper=round(share, 2), cloth_vertices_at_hand=at_hand(),
                      garment_centroid=garment_q().mean(0).round(3).tolist(),
                      clearance=dict(tilt=release_gap, withdraw=withdraw_gap))

                # lower_hand: back the way it was raised (READY, RAISE_VIA), then the arm down to hanging.
                state['stage'] = 'lower_hand'
                direct, side_path, lower_route = None, None, 'back by READY and RAISE_VIA'
                if args.lower_direct:  # v11: straight down to hanging if clear of the hamper and the stand
                    hang_row = (q_hold.copy() if not args.walk_stand_arms or args.left_hang_after_grasp
                                or relax['start'] is not None
                                else q_stand.copy())  # v30: back to standing; v31: the left arm hangs already
                    hang_row[[names.index(n) for n in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]] = 0.
                    end_row = np.array(path[-1], float)
                    w_idx = [names.index(f'{GRASP}_wrist_{j}_joint') for j in ('roll', 'pitch', 'yaw')]
                    ik_arm.set(pelvis, names, end_row)
                    p_end = ik_arm.pose()[0]
                    lower_cands = []
                    for side in [None]+(LOWER_SIDE_POINTS if args.lower_side else []):  # v13: beside the bag first
                        pre = []
                        if side is not None:
                            q_, w0, target = end_row.copy(), end_row[w_idx].copy(), point(side)
                            for s_ in np.linspace(0., 1., 61):
                                sm = s_*s_*(3-2*s_)
                                q_[w_idx] = w0*(1-sm)
                                q_, _ = solve_position(ik_arm4, pelvis, names, q_, p_end+sm*(target-p_end), posture)
                                pre.append(q_.copy())
                        start = pre[-1] if pre else end_row
                        rows_d = pre+[start+(i/80)**2*(3-2*i/80)*(hang_row-start) for i in range(81)]
                        gap_d = clearance(ik, pelvis, names, rows_d, body_now(), every=2)
                        margin_d = min(gap_d['hamper']['min_m'], gap_d['stand']['min_m'])
                        lower_cands.append((margin_d, side, pre, gap_d))
                        if side is None and margin_d >= args.lower_margin_m:  # straight down preferred when clear
                            break
                    ok_ = [c for c in lower_cands if c[0] >= (args.lower_margin_m if c[1] is None else args.lower_margin_m-.005)]
                    if ok_:  # v19: of the clear routes the one with the most room (straight down first if clear)
                        margin_d, side, pre, gap_d = ok_[0] if ok_[0][1] is None else max(ok_, key=lambda c: c[0])
                        direct, side_path = gap_d, pre
                        lower_route = 'straight down' if side is None else f'beside the bag {list(side)}, then down'
                    report['lower_candidates'] = [dict(side=None if c[1] is None else list(c[1]), margin_m=round(c[0], 3))
                                                  for c in lower_cands]
                if direct is not None:
                    lower_gap = direct
                    if side_path:
                        poses_s = []
                        for q_ in side_path:
                            ik_arm.set(pelvis, names, q_)
                            poses_s.append(ik_arm.pose())
                        run_path(side_path, poses_s, extra=5)
                elif args.arm_only_raise and args.lower_wrist_in_ik:  # v11: wrist blended before each row's IK
                    from scipy.interpolate import CubicSpline
                    w_idx = [names.index(f'{GRASP}_wrist_{j}_joint') for j in ('roll', 'pitch', 'yaw')]
                    q_ = np.array(path[-1], float)
                    w0 = q_[w_idx].copy()
                    pts = np.asarray([p_ for p_ in (hand_pose()[0], p_ready, p_via) if p_ is not None], float)
                    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
                    spl = CubicSpline(lengths/lengths[-1], pts, bc_type='clamped')
                    path, poses = [], []
                    for s_ in np.linspace(0., 1., int(1.6*50)+1):
                        sm = s_*s_*(3-2*s_)
                        q_[w_idx] = w0*(1-sm)
                        q_, _ = solve_position(ik_arm4, pelvis, names, q_, spl(sm), posture)
                        path.append(q_.copy())
                        ik_arm.set(pelvis, names, q_)
                        poses.append(ik_arm.pose())
                else:
                    path, poses, _ = position_path(ik_arm4 if args.arm_only_raise else ik_arm, posture, pelvis, names, path[-1],
                                                   [p_ for p_ in (hand_pose()[0], p_ready, p_via) if p_ is not None], 1.6)
                if direct is None and args.arm_only_raise and not args.lower_wrist_in_ik:  # the wrist back to neutral on the way down
                    w_idx = [names.index(f'{GRASP}_wrist_{j}_joint') for j in ('roll', 'pitch', 'yaw')]
                    w0 = np.array(path[0], float)[w_idx]
                    for i_, q_ in enumerate(path):
                        s_ = i_/max(1, len(path)-1)
                        q_[w_idx] = w0*(1-s_*s_*(3-2*s_))
                    poses = []
                    for q_ in path:
                        ik_arm.set(pelvis, names, q_)
                        poses.append(ik_arm.pose())
                if direct is None:
                    lower_gap = clearance(ik, pelvis, names, path, body_now())
                    run_path(path, poses, extra=10)
                arm_now = np.asarray(obs['body_q'], float).copy()
                arm_hang = (q_hold if not args.walk_stand_arms or args.left_hang_after_grasp or relax['start'] is not None
                            else q_stand).copy()
                arm_hang[[names.index(n) for n in ('waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint')]] = 0.
                ticks = 80 if direct is not None else 75
                hand_from = np.asarray(state['right'], float).copy()
                for i in range(ticks+1):
                    s_ = i/ticks
                    if args.release_open_opposed:  # v31: the thumb back out of opposition as the arm comes down
                        state['right'] = hand_from+s_*s_*(3-2*s_)*(HANDS_OPEN-hand_from)
                    sonic.send(arm_now+s_*s_*(3-2*s_)*(arm_hang-arm_now), (arm_hang-arm_now)/(ticks/50))
                    physics_tick()
                stage('lower_hand', clearance=lower_gap, direct=direct is not None, route=lower_route)
                for _ in range(int(round(args.end_rest_s*50))):  # v31: the episode ends standing still
                    sonic.send(arm_hang, np.zeros_like(arm_hang))
                    physics_tick()
                if share < .5:
                    raise StageFailure(f'garment not in the hamper ({share:.0%} inside)')
                report['stop_reason'] = 'all_stages_passed'
                if gaze['on']:
                    report['gaze'] = gaze['log']
            except StageFailure as failure:
                report['stop_reason'] = str(failure)
                print('STOP:', failure, flush=True)
            report.update(body_labels=labels, cloth_events=list(solver.events), grip_events=list(solver.grip_events),
                          g1_debug_frames=sum(f['g1_debug'] is not None for f in frames))
    finally:
        if sonic is not None:
            sonic.close()
        write_run(output, report, snapshots, cloth_frames, holder.get('cloths'), task, scene, frames)
        print(json.dumps({k: v for k, v in report.items() if k not in ('body_labels',)}, indent=1))
        print('output', output.relative_to(REPO_ROOT))


def write_run(output, report, snapshots, cloth_frames, cloths, task, scene, frames=()):
    """result.json plus the files eai_route_walk_render.py reads (metadata, states, route, cloth states) and
    frames.jsonl (the export's per-frame robot record)."""
    (output/'result.json').write_text(json.dumps(report, indent=1))
    if not snapshots or 'body_labels' not in report:
        return
    if frames:
        with (output/'frames.jsonl').open('w') as f:
            for row in frames:
                f.write(dumps_line(row)+'\n')
    mjcf = asset_file(task['robot_asset'], task['robot_mjcf_field'])
    (output/'metadata.json').write_text(json.dumps(dict(body_labels=report['body_labels'], scene=scene,
                                                        task_layout=eai_cloth_runtime.CLOTHES_TASK,
                                                        robot_mjcf=str(mjcf.relative_to(REPO_ROOT)))))
    if __import__('os').environ.get('HB_SETTLED'):  # the settled-hang file this run started from
        (output/'settled.txt').write_text(str(eai_cloth_runtime.SETTLED)+chr(10))
    with (output/'states.jsonl').open('w') as f:
        for row in snapshots:
            f.write(json.dumps(row)+'\n')
    (output/'route_walk.json').write_text(json.dumps(dict(trace=[], waypoints=[[0., 0.]], place=[],
                                                          cloth=dict(events=report.get('cloth_events', []))), indent=1))
    if cloths is not None and cloth_frames['positions']:
        coarse = {f'{name}{k}': getattr(cg, name) for k, cg in enumerate(cloths.coarse)
                  for name in ('cluster', 'faces', 'triangle', 'weights', 'offset', 'pins')}
        np.savez_compressed(output/'cloth_states.npz', time_s=np.array(cloth_frames['time_s']),
                            positions=np.stack(cloth_frames['positions']), awake=np.array(cloth_frames['awake']),
                            ranges=np.array(eai_cloth_runtime.display_ranges(cloths))-cloths.start,  # no hook loops
                            names=np.array([g.name for g in cloths.garments]), **coarse)


if __name__ == '__main__':
    main()
