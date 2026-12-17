"""Closed-loop test of a real-robot policy on task b6 (chip barrel from the cart into the pedal bin): a registered
policy (evaluation/policy/<Policy>/deploy.yml, served by evaluation/serve_policy.py) drives the G1 + INSPIRE in the
task's own environment instead of the scripted expert. b4_policy_eval.py is the cushion task's runner; this one has no
soft body and renders the policy's views with rigid_live_cameras.py (every scene body, the bin's lid and pedal too).

Same episode as the expert (`hb smoke b6`): `tasks/b6.py` builds the scene, `reset(seed, L1 L3)` places the robot and
the barrel at the randomized start with both hands open; success is eval_success (the barrel in the
bin, let go), its `run_reward` (also lid, pedal, cart and bin unmoved, standing) is recorded as task_success; the recording
(episode/: states.jsonl, frames.jsonl, metadata.json, result.json) is the expert's, so `hb render`,
b6_review_render.py and the b6 tools review it unchanged. Only the controller differs (as b4_policy_eval.py):

- after the reset's settle both hands turn their thumbs in to the real robot's open hand (INSPIRE [1,1,1,1,1,0]: the
  measured thumb rotation is 0 in every trash81 frame, dataset_stats.json), SONIC enters streamed motion with its own
  current token (g1_debug), held 0.5 s, then the policy starts at its frame 0 (30 fps, the real dataset's rate);
- at a query frame (every 12 frames, 0.4 s, the real client's 2.5 Hz; earlier when the chunk is shorter) physics
  pauses, the head and chest D455 views render (rigid_live_cameras.py: the offline display at this frame) and the
  policy sees them with state44 (body 29, measured INSPIRE openings, projected gravity) and the executed rows strictly
  before the frame (the SONIC token and the measured openings at each frame);
- each 20 ms SONIC tick takes the token of its frame from the chunk (row frame - query frame) by ZMQ protocol v4 (the
  official VLA path); the hands take that row's predicted measured openings as their INSPIRE command
  (RobotManager.set_hands: the real hand's dead time and speed limit, then the simulated PD).

The episode ends at the policy budget (--budget-s, default 60 policy seconds; the 81 real demonstrations average
21.7 s), at success (run_reward: barrel in the basket, released, lid closed, cart and bin unmoved, standing), 2 s after
the barrel reaches the floor, at the task's 120 s limit, or when the robot falls. Stage events are measured from the
simulation state when they first happen: the right hand touching the barrel, the barrel lifted, the barrel's origin
raised 3 cm, the barrel knocked over (axis 30 deg off vertical), the pedal pressed, the lid open, the barrel in the
basket, the barrel on the floor. 'barrel_lifted' (as configs/tasks/b6.yaml success: held by opposed
thumb and finger contacts, raised lift_min_m) is the hand's thumb and at least one finger on the barrel with the
barrel's lowest point (its collision cylinder from the pose) at least LIFT_M above the lowest point at the start, on
every frame of LIFT_HOLD_S, stamped at the window's first frame. 'barrel_origin_raised' is the rule 'barrel_lifted'
had before (the body origin, the base centre, LIFT_M above its start), kept as a diagnostic so older runs compare: a
barrel tipped onto its rim raises its origin by r sin(tilt) without leaving the cart (seed 180003: 3.0 cm at 65 deg,
never grasped). Extra outputs beside episode/:
policy_cameras.mp4 (the rendered query frames, head | chest), policy_trace.jsonl (per query), policy_arrays.npz,
policy_result.json, policy_server.log.

    bwrap --dev-bind / / --unshare-net -- bash -c 'PXR_WORK_THREAD_LIMIT=1 \\
      PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/b6_policy_eval.py --policy FLASH/b6v6_b512_s14000 --seed 1'

The defaults above are the trash81 Real2Sim protocol (--protocol trash81). Policies trained on the SIMULATED v5t7
"ready-start" dataset (hf://datasets/humanoid-benchmark/b6-pedal-bin-expert-v5) run with --protocol v5_ready_start,
which starts and runs the episode as that dataset's episodes did (V5_* below): the registered layout (no prop shift),
L1+L3 from the episode seed (149 dataset seeds refused: an evaluation seed is a new layout), the expert's own start
(hands opened, both forearms raised to expert.real_arms.start_* with the thumbs opposed, ready_start) up to the
dataset's frame 0, SONIC entering streamed motion with its planner token of that ready posture, the dataset's
instruction, the views through the per-view colour LUT the dataset videos went through (--view-look lut), and a 45 s
budget. --dry-run prints the resolved protocol and the seed's layout without a GPU.

--seeds S1,S2,... (reuses the scene instead of rebuilding it every rollout) runs the episodes in turn
in ONE process: the scene builds and SONIC starts once (TaskEnv.setup, ~26 s, as the expert collection runs its
attempts; without HB_POLICY_SERVER_DIR the policy server also loads once), then per seed TaskEnv.reset restores the
saved start and that episode runs exactly as a single --seed run, into <--output>/s<seed>/ with a single run's files
(policy_result.json with multi_episode: its index in the process, the return to the planner before it and its wall
times; SONIC's controller/ log and, without HB_POLICY_SERVER_DIR, the policy server stay in <--output>/;
multi_episode.json there lists the episodes). Per episode:
the recorder, the live renderer (a new child, so its stage and warm-up are a fresh run's), the video, the trace, the
frame callbacks and, with HB_POLICY_SERVER_DIR, the policy connection. Between two episodes return_to_planner (not
recorded) brings SONIC back from the policy's token streaming to its planner with the robot standing at the saved
start, as a fresh process stands before its first reset. The run-wide flags (layout, physics and sensor hypotheses)
apply once to every episode; the dataset starts and replays are refused. A fallen robot is restored; an episode error
writes that seed's policy_result.json and the next seed runs while the simulation is usable (two errors in a row, or
a robot that does not stand, stop the process: the seeds without a policy_result.json are to be run again).
"""
import argparse
from datetime import datetime
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

from humanoid_newton.rendering.scene_appearance import (
    add_appearance_arguments, appearance_from_args, appearance_metadata, write_appearance_record,
)

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/'evaluation'))
sys.path.insert(0, str(Path(__file__).parent))
import control_rate  # noqa: E402  (evaluation/control_rate.py)

# The policies run at their datasets' 30 Hz: one action row per frame, so the run spec sets frame_fps = FPS (a 30 Hz
# policy under a 50 Hz frame rate would run 1.67x fast).
FPS = 30
REPLAN = 12          # rows between queries: the real client's inference every 0.4 s (run_vla_inference.py rate 2.5 Hz)
HISTORY_ROWS = 40    # the interface's past_actions rows (a policy keeps what it uses: trash81 the last 16)
SWITCH_TICKS = 25    # 0.5 s of SONIC's own token before the policy (eai_clothes_aura_eval.py's switch)
THUMB_TURN_S = 3.    # at most this long for the thumbs to turn in to the real open hand before the policy
LIFT_M = .03         # the barrel counts as lifted this far above its start (configs/tasks/b6.yaml success.lift_min_m)
LIFT_HOLD_S = .5     # 'barrel_lifted': held (thumb + a finger) and its lowest point LIFT_M up on every frame this long
PRESS_DEG = 5.       # the pedal hinge this far from rest: pressed
LID_OPEN_DEG = 10.   # the lid hinge this far from rest: open
FLOOR_Z_M = .3       # the barrel's body origin below this, outside the basket: on the floor (cart top 0.772 m)
KNOCKED_DEG = 30.    # the barrel's axis this far from vertical: knocked over (the expert's recover limit is 5 deg)
# A live view this share of the renderer's own flat background grey (neutral, about 162): OVRTX drew no Gaussian
# splats (too little free GPU memory). The criterion of evaluation/runners/task_data/b6/tools/splat_check.py; a test on
# pixels near the image's mean colour would flag the chest view facing the plain wall beside the bin.
GREY_VOID, VOID_GREY = .3, 162
PACKAGE_INSTRUCTION = 'pick up the trash and throw it into the trash bin'
DATASET = Path(os.environ.get('HB_B6_TRASH81_DATASET', REPO / 'data/wb_trash_bin_sonic_v11_first30'))  # 30 real
# episodes of the trash81 recordings
BODY29 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 29, 30, 31, 32, 33, 34, 35]

# The v5t7 ready-start dataset (HF revision 9e14fe99):
# 149 expert episodes of the official v5 recipe (task config sha256 V5_TASK_SHA256, git 12f35ac8), L1+L3, each cut
# 67-74 frames (2.2-2.5 s) after the reset, at the first of 5 frames with both forearms within 7 deg of
# expert.real_arms.start_* (at most 10 deg/s), the hands within 0.02 of the thumb-opposed open hand and the base still,
# 5-12 standing frames before the walk (meta/cutpoints.jsonl); 586-699 frames (19.5-23.3 s, mean 21.7). The
# baselines (GR00T N1.7, pi0.5, ACT) train on the first 100 (episode_index 0-99, 65,127 frames).
V5_INSTRUCTION = 'Pick up the chip barrel from the cart, walk to the pedal bin, step on its pedal and drop it in.'
V5_TASK_SHA256 = 'de7d0b79c1f733eede9d03a6f35cb490b22d29e8ca33d89c0259f303e9fe0e2f'
V5_TRAINED = 100
V5_SEEDS = (  # episode seeds in episode_index order (meta/sim_episodes.jsonl); resolve_episode reproduces all 149 layouts
    210075, 230007, 210039, 210058, 210186, 230023, 210191, 210216, 200204, 210430, 210311, 200293, 240140,
    12200000, 230068, 210775, 11400156, 210569, 210559, 12200455, 240195, 230088, 240199, 12800186, 12400059,
    13400041, 12800667, 12001054, 12400139, 13200430, 12800965, 12201260, 13200936, 13201092, 13600052, 13600046,
    13600146, 13800037, 13600421, 13600605, 13600544, 13600644, 13600551, 13600681, 14200001, 14200112, 14000066,
    14000088, 14200159, 14400054, 150420059, 150420126, 150720021, 14200143, 150440025, 14400093, 150440018,
    150440055, 14200258, 600020013, 14400178, 650000057, 14200372, 14200413, 600000071, 14800023, 14600041,
    750000027, 15800029, 14800049, 14600025, 600050008, 15800055, 14600049, 15800075, 700031178, 16000192,
    600031480, 16000117, 15800105, 600070375, 16200106, 16000252, 600070435, 15800185, 750030465, 16000332,
    14800112, 16200583, 16000318, 600090022, 600080609, 600070871, 17400403, 16600990, 700110000, 19000315,
    17000038, 18400504, 600140225, 600110053, 600100051, 600110087, 600100053, 19201082, 600110108, 600110097,
    19800042, 600120025, 650070030, 600150033, 20600000, 19201283, 700120576, 21000306, 21800224, 600160027,
    23200147, 23000144, 20200880, 700140372, 21200648, 22200598, 21800556, 24200000, 650120093, 20400054, 23000576,
    21000884, 600170175, 600170161, 750090004, 23200980, 22201334, 600210025, 650110960, 700151320, 26400004,
    26400006, 650140032, 24200738, 24800494, 600210069, 600210052, 23001296, 26200272, 23201715, 26600351, 600190059)
# Evaluation seeds: 180000-189999, used by no b6 collection (this machine's stay below 125000, the 8 x 4090 machine's
# start at 199000) and none of V5_SEEDS.
V5_EVAL_SEEDS = (180000, 190000)
# The robot views' colour look of the dataset videos: rendering.episode_render maps every head and chest frame through
# the mount's per-view LUT (robot_cameras.view_colour_look, sim_episodes.jsonl cameras.views.*.colour_look); these
# are the files of the delivered G1 runtime (assets/runtime_distribution.json, unchanged since before the dataset).
V5_LUT_SHA256 = {'ego_view': 'aefdf6ceb4e941d69511db46da439ae162dbaef089b7ad7f261861d129e144e4',
                 'chest': '6e56e642efea38f5afbb3af8156ca4f3b5386715534571ab4e1b6b1c8b671cf8'}
# The b6 evaluation budget, every part of the standard pipeline (60 policy seconds). Success ends a run earlier.
V5_BUDGET_S = 60.
# Each protocol's defaults for the flags left unset: trash81 (the real-robot checkpoint, unchanged) and v5_ready_start.
PROTOCOLS = dict(trash81=dict(task_text=PACKAGE_INSTRUCTION, prop_shift=(-.015, .10), budget_s=60., start_hands='real_open',
                              view_look='raw'),
                 v5_ready_start=dict(task_text=V5_INSTRUCTION, prop_shift=(0., 0.), budget_s=V5_BUDGET_S, view_look='lut'))
V5_REFUSED = ('dataset_init', 'replay_episode', 'replay_g1', 'start_hands')  # the real trash81 starts and hands
# Flags that move a run away from the training episodes' simulation (their defaults keep it): a v5 run records them
V5_DEVIATIONS = ('barrel_shift', 'barrel_mass_kg', 'start_xy', 'start_yaw', 'no_joint_friction', 'native_friction_scale',
                 'symmetric_hands', 'no_sonic_gain_scales', 'ankle_gain_scale', 'knee_gain_scale', 'physics_profile',
                 'encoder_offset_deg', 'imu_pitch_offset_deg', 'ankle_torque_offset', 'com_shift_x', 'image_noise_std',
                 'swap_views')
ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')


# The registered sole-outline foot contacts (assets/robots/g1/collision/g1_29dof_with_inspire_official_hand_sole_outline.xml,
# eleven 5 mm spheres per ankle_roll_link), for setting a whole-body pose on the floor.
SOLE_SPHERES = np.array([[-.05, .025, -.03], [-.05, -.025, -.03], [.12, .03, -.03], [.12, -.03, -.03], [.137, .02, -.03],
                         [.137, -.02, -.03], [.13, .027, -.03], [.13, -.027, -.03], [.137, 0., -.022], [-.061, .012, -.03],
                         [-.061, -.012, -.03]])
SOLE_RADIUS = .005


def place_first_frame(env, real, at=None):
    """The whole body at the real episode's first frame (the start aligned completely): its 29 body
    joints, the pelvis roll and pitch of its IMU gravity at the sim's current position and heading, lowered so the
    lowest sole sphere touches the floor (z 0), velocities zero. Without it the legs stood in SONIC's default stance
    (ep18: left hip yaw 0.9 deg against the real 26.0, right -1.7 against -8.2) and the first real token turned the hips
    over the planted feet, twisting the pelvis about 10 deg right in the first 3 s."""
    from scipy.spatial.transform import Rotation
    scene = env.scene
    q = scene.host('joint_q').copy()
    for name, value in real['body'].items():
        q[scene.joint_q_index('g1/' + name)] = value
    scene.write_joint_state(q)
    position, quat = at if at is not None else scene.body_pose('g1/pelvis')  # the pelvis xy and heading to keep
    position = np.asarray(position, float).copy()
    yaw = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).as_euler('zyx')[0]
    gx, gy, _ = real['gravity']
    pitch = float(np.arcsin(np.clip(gx, -1., 1.)))
    roll = float(np.arcsin(np.clip(-gy/np.cos(pitch), -1., 1.)))
    rot = Rotation.from_euler('xyz', [roll, pitch, yaw])
    quat_wxyz = np.r_[rot.as_quat()[3], rot.as_quat()[:3]]

    def sole_z(side):
        p, qw = scene.body_pose(f'g1/{side}_ankle_roll_link')
        return (p + Rotation.from_quat([qw[1], qw[2], qw[3], qw[0]]).apply(SOLE_SPHERES))[:, 2].min() - SOLE_RADIUS

    def lowest():
        return min(sole_z(side) for side in ('left', 'right'))

    def tilt(side):
        # World up in the foot frame; (0, 0, 1) when the sole is flat.
        _, qw = scene.body_pose(f'g1/{side}_ankle_roll_link')
        return Rotation.from_quat([qw[1], qw[2], qw[3], qw[0]]).inv().apply([0., 0., 1.])[:2]

    def pose(q):
        scene.write_joint_state(q)
        scene.set_free_body_poses({'g1/pelvis': (position, quat_wxyz)})

    # Both soles flat on the floor, as the real robot stood (placed at the encoder and IMU values, the
    # ep18 right sole rested 1.4 deg tilted, rocked on its edge and spun 3.5 deg in 0.2 s while the hip twist
    # unloaded). Only the two ankle joints change, by a two-step Newton solve on the measured sole tilt.
    pose(q)
    ankle_change = {}
    for side in ('left', 'right'):
        ids = [scene.joint_q_index(f'g1/{side}_ankle_{a}_joint') for a in ('pitch', 'roll')]
        start = q[ids].copy()
        for _ in range(3):
            base = tilt(side)
            jac = np.zeros((2, 2))
            for c, i in enumerate(ids):
                q[i] += 1e-3; pose(q); jac[:, c] = (tilt(side) - base)/1e-3; q[i] -= 1e-3
            q[ids] -= np.linalg.solve(jac, base)
            pose(q)
        ankle_change[side] = np.degrees(q[ids] - start).round(2).tolist()
    position[2] -= lowest()
    pose(q)
    return dict(pelvis_xyz=position.round(4).tolist(), roll_deg=round(float(np.degrees(roll)), 2),
                pitch_deg=round(float(np.degrees(pitch)), 2), yaw_deg=round(float(np.degrees(yaw)), 2),
                ankle_pitch_roll_change_deg=ankle_change,
                sole_tilt_after_deg={side: np.degrees(np.arcsin(np.clip(tilt(side), -1, 1))).round(3).tolist()
                                     for side in ('left', 'right')},
                sole_height_after_mm={side: round(1000*float(sole_z(side)), 2) for side in ('left', 'right')})


def ankle_execution(pitch, roll):
    """The run's actuator execution model (src/humanoid_newton/engine/actuator_execution.py, opt-in): SONIC's ankle
    PD executed with its kp and kd times these factors, the command unchanged. Diagnostic: the real trash data give
    the ankle pitch 1.5x and roll 1x (single support, true frame times), the official v1.1 launch tuning, which
    SONIC now launches with by default, as on the robot (docs/unitree_g1/01_body_and_motors.md)."""
    joints = {f'{side}_ankle_{axis}_joint': dict(kp=float(f), kd=float(f))
              for side in ('left', 'right') for axis, f in (('pitch', pitch), ('roll', roll))}
    return dict(name=f'diagnostic_ankle_pitch{pitch:g}_roll{roll:g}', source='b6_policy_eval.py --ankle-gain-scale',
                joints=joints)


def symmetric_hand_masses(env):
    """Until the registered MJCF is regenerated (evaluation/runners/inspire_official_mjcf.py --symmetric-hand-masses-only):
    every left INSPIRE hand body gets the right hand
    body's mass, its inertia scaled alike (centre of mass kept). The vendor left URDF weighs 0.4 of the right one
    per link, 0.244 against 0.601 kg; the hands are mirror images (datasheet about 540 g)."""
    from newton import ModelFlags
    scene = env.scene
    model = scene.model
    labels = list(model.body_label)
    mass, inertia = model.body_mass.numpy(), model.body_inertia.numpy()
    inv_mass, inv_inertia = model.body_inv_mass.numpy(), model.body_inv_inertia.numpy()
    scaled = {}
    for i, label in enumerate(labels):
        if '/g1/left_hand_' not in label:
            continue
        j = labels.index(label.replace('/g1/left_hand_', '/g1/right_hand_'))
        f = float(mass[j]/mass[i])
        mass[i] *= f
        inertia[i] *= f
        inv_mass[i] = 1./mass[i]
        inv_inertia[i] = np.linalg.inv(inertia[i])
        scaled[label.split('/g1/')[-1]] = round(f, 4)
    for name, value in (('body_mass', mass), ('body_inertia', inertia), ('body_inv_mass', inv_mass),
                        ('body_inv_inertia', inv_inertia)):
        getattr(model, name).assign(value)
    scene.manager._solver.notify_model_changed(ModelFlags.BODY_INERTIAL_PROPERTIES)
    mj = scene.manager._solver.mjw_model.body_mass.numpy()[0]
    return dict(scaled=scaled, left_hand_kg=round(float(sum(mass[i] for i, l in enumerate(labels) if '/g1/left_hand_' in l)), 4),
                right_hand_kg=round(float(sum(mass[i] for i, l in enumerate(labels) if '/g1/right_hand_' in l)), 4),
                solver_total_kg=round(float(mj.sum()), 3))


def barrel_mass(env, kg):
    """For policy rollouts (not the registered 202 g): the chip barrel's mass set to ``kg``,
    its inertia scaled alike (centre of mass and shape kept), so it tips over less easily."""
    from newton import ModelFlags
    scene = env.scene
    model = scene.model
    labels = list(model.body_label)
    found = [i for i, l in enumerate(labels) if l.endswith('/waste_can_001')]
    if len(found) != 1:
        raise RuntimeError(f'barrel body: {len(found)} matches')
    i = found[0]
    mass, inertia = model.body_mass.numpy(), model.body_inertia.numpy()
    inv_mass, inv_inertia = model.body_inv_mass.numpy(), model.body_inv_inertia.numpy()
    before = float(mass[i]); f = float(kg)/before
    mass[i] *= f; inertia[i] *= f; inv_mass[i] = 1./mass[i]; inv_inertia[i] = np.linalg.inv(inertia[i])
    for name, value in (('body_mass', mass), ('body_inertia', inertia), ('body_inv_mass', inv_mass),
                        ('body_inv_inertia', inv_inertia)):
        getattr(model, name).assign(value)
    scene.manager._solver.notify_model_changed(ModelFlags.BODY_INERTIAL_PROPERTIES)
    return dict(label=labels[i], kg_before=round(before, 4), kg=round(float(mass[i]), 4))


HOLD = dict(q=None, gain=4.)


def joint_hold_patch():
    """While HOLD['q'] is set, each body joint is executed as SONIC's commanded PD times HOLD['gain'] (kp and kd) on
    the angle HOLD['q'] instead of SONIC's target; SONIC keeps running and observes the held pose. HOLD['q'] is the
    real frame's measured angle plus the real PD error divided by the gain, so at the real pose every joint gives the
    torque the robot's own command gave, only stiffer. Used to let the soles load at the real first frame before SONIC
    takes over (placed without it, the ep18 left foot slipped 4.2 deg in the first 0.2 s under the real
    stance's 10 N m hip-yaw twist; after a 0.3 s hold it stayed, CPU MuJoCo with the real PD targets; a fixed
    400 N m/rad hold oscillated the ankles at the 5 ms torque update and the robot hopped)."""
    import humanoid_newton.engine.sonic as sonic
    base = sonic.command_torques

    def held(snapshot, obs, groups, limits, gain_factors=None):
        values = base(snapshot, obs, groups, limits, gain_factors)
        if HOLD['q'] is None:
            return values
        h = HOLD['gain']
        for i, name in enumerate(groups.get('body', ())):
            if name in HOLD['q']:
                cmd = snapshot.low_cmd.motor_cmd[i]
                f = (gain_factors or {}).get(name, (1., 1.))[0]  # the run's actuator execution model, if any
                torque = f*h*(cmd.kp*(HOLD['q'][name] - obs['body_q'][i]) - cmd.kd*obs['body_dq'][i])
                values[name] = float(np.clip(torque, -limits[name], limits[name]))
        return values
    sonic.command_torques = held


def native_joint_friction(env, scale):
    """Unitree's official per-motor joint friction (assets/robots/g1/motor_friction.json, unitree_rl_lab
    unitree_actuators.py: Fs dry, Fd viscous) times ``scale``, as MuJoCo's native joint frictionloss (Fs) and extra
    damping (Fd), solved implicitly by the constraint solver: the registered explicit tanh couple chatters at the
    5 / 2.5 ms steps near zero speed (dt c / I 13-80 against a stability limit of 2), which is
    why scale 1 could not stand. Returns the per-joint values set."""
    from newton import ModelFlags
    from humanoid_newton.engine.joint_friction import load_joint_friction
    from humanoid_newton.runtime.project_catalog import asset_file
    scene = env.scene
    model = scene.model
    table = load_joint_friction(asset_file('robot:g1', 'motor_friction'))
    friction, damping = model.joint_friction.numpy(), model.joint_damping.numpy()
    qd_start = model.joint_qd_start.numpy()
    labels = list(model.joint_label)
    applied = {}
    from humanoid_newton.env.scene import resolve_label
    for name, (fs, fd, _) in table.items():
        k = int(qd_start[resolve_label(labels, name)])  # raises unless exactly one joint matches
        friction[k] = fs*scale
        damping[k] = damping[k] + fd*scale
        applied[name] = (round(float(friction[k]), 4), round(float(damping[k]), 4))
    if len(applied) != 29:
        raise RuntimeError(f'native joint friction resolved {len(applied)} of 29 G1 joints')
    model.joint_friction.assign(friction)
    model.joint_damping.assign(damping)
    solver = scene.manager._solver
    solver.notify_model_changed(ModelFlags.JOINT_DOF_PROPERTIES)
    mj = solver.mjw_model.dof_frictionloss.numpy().ravel()
    return dict(scale=scale, joints=len(applied), hip_yaw=applied.get('left_hip_yaw_joint'),
                knee=applied.get('left_knee_joint'), ankle_pitch=applied.get('left_ankle_pitch_joint'),
                solver_frictionloss_max=round(float(mj.max()), 4))


def mjcf_joint_friction(env):
    """The 29 body joints' friction and damping set back to the registered MJCF's own values (without Unitree's
    official joint friction). Returns the per-joint values set."""
    import mujoco
    from newton import ModelFlags
    from humanoid_newton.env.scene import resolve_label
    from humanoid_newton.engine.joint_friction import load_joint_friction
    from humanoid_newton.runtime.project_catalog import asset_file
    names = list(load_joint_friction(asset_file('robot:g1', 'motor_friction')))
    profile = env.scene.profile
    m = mujoco.MjModel.from_xml_path(str(asset_file(profile['robot_asset'], profile['robot_mjcf_field'])))
    scene = env.scene
    model = scene.model
    friction, damping = model.joint_friction.numpy(), model.joint_damping.numpy()
    qd_start = model.joint_qd_start.numpy()
    labels = list(model.joint_label)
    applied = {}
    for name in names:
        dof = m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)]
        k = int(qd_start[resolve_label(labels, name)])
        friction[k], damping[k] = float(m.dof_frictionloss[dof]), float(m.dof_damping[dof])
        applied[name] = (round(float(friction[k]), 4), round(float(damping[k]), 4))
    if len(applied) != 29:
        raise RuntimeError(f'MJCF joint friction resolved {len(applied)} of 29 G1 joints')
    model.joint_friction.assign(friction)
    model.joint_damping.assign(damping)
    solver = scene.manager._solver
    solver.notify_model_changed(ModelFlags.JOINT_DOF_PROPERTIES)
    mj = solver.mjw_model
    return dict(joints=len(applied), hip_yaw=applied['left_hip_yaw_joint'], knee=applied['left_knee_joint'],
                ankle_pitch=applied['left_ankle_pitch_joint'],
                solver_frictionloss_max=round(float(mj.dof_frictionloss.numpy().max()), 4),
                solver_damping_knee=round(float(mj.dof_damping.numpy().ravel()[int(qd_start[resolve_label(labels, 'left_knee_joint')])]), 4))


def dataset_rows(episode, rows, root=DATASET):
    """The first ``rows`` frames of a real episode: SONIC token (64), measured hands (12, left then right), the 29 body
    joints by name (rad), the pelvis IMU gravity."""
    import pyarrow.parquet as pq
    names = json.loads((root/'meta/info.json').read_text())['features']['observation.state']['names']
    table = pq.read_table(root/f'data/chunk-{episode//1000:03d}/episode_{episode:06d}.parquet',
                          columns=['action.motion_token', 'observation.state', 'observation.inspire_left_hand_state',
                                   'observation.inspire_right_hand_state', 'observation.projected_gravity',
                                   'action.wbc']).slice(0, rows)
    d = table.to_pydict()
    token = np.asarray(d['action.motion_token'], np.float32)
    hands = np.concatenate([np.asarray(d['observation.inspire_left_hand_state'], np.float32),
                            np.asarray(d['observation.inspire_right_hand_state'], np.float32)], 1)
    state0 = np.asarray(d['observation.state'][0], float)
    target0 = np.asarray(d['action.wbc'][0], float)  # SONIC's PD targets on the robot at that frame (last_action)
    return dict(token=token, hands=hands, body={names[i]: float(state0[i]) for i in BODY29},
                target={names[i]: float(target0[i]) for i in BODY29},
                gravity=np.asarray(d['observation.projected_gravity'][0], float))


def real_reference_50hz(episode, names, root=DATASET, lead_s=0., joints='observation.state'):
    """The real episode's measured body joints (``names`` order, rad) and pelvis pose as a 50 Hz reference:
    roots (N, 7) xyz + wxyz (slerp), bodies (N, 29) (linear). ``lead_s``: reference frame i is the measured state at
    i*20 ms + lead_s (the measured motion trails SONIC's own reference; the end is held). ``joints``: the body joint
    column, the measured 'observation.state' or the robot's PD targets 'action.wbc' (SONIC's own command)."""
    import pyarrow.parquet as pq
    from scipy.spatial.transform import Rotation, Slerp
    cols = json.loads((root/'meta/info.json').read_text())['features']['observation.state']['names']
    d = pq.read_table(root/f'data/chunk-{episode//1000:03d}/episode_{episode:06d}.parquet',
                      columns=[joints, 'observation.root_orientation', 'observation.root_position']).to_pydict()
    S, Q, P = (np.asarray(d[c], float) for c in (joints, 'observation.root_orientation', 'observation.root_position'))
    t30 = np.arange(len(S))/FPS; t50 = np.minimum(np.arange(0., t30[-1] + 1e-9, .02) + lead_s, t30[-1])
    bodies = np.stack([np.interp(t50, t30, S[:, cols.index(n)]) for n in names], 1)
    xyz = np.stack([np.interp(t50, t30, P[:, i]) for i in range(3)], 1)
    quat = Slerp(t30, Rotation.from_quat(Q[:, [1, 2, 3, 0]]))(t50).as_quat()[:, [3, 0, 1, 2]]
    return np.concatenate([xyz, quat], 1), bodies


class InvalidRun(RuntimeError):
    pass


def tilt_deg(quat_xyzw):
    """Angle of a body's z axis from the world vertical (body_q quaternion x y z w)."""
    from scipy.spatial.transform import Rotation
    return math.degrees(math.acos(min(1., abs(float(Rotation.from_quat(quat_xyzw).apply([0., 0., 1.])[2])))))


def grey_share(image):
    """Share of pixels of the renderer's neutral background grey (splat_check.gray_fraction)."""
    a = np.asarray(image, int)
    flat = ((np.abs(a[..., 0] - a[..., 1]) < 4) & (np.abs(a[..., 1] - a[..., 2]) < 4) & (np.abs(a[..., 0] - VOID_GREY) < 12))
    return float(flat.mean())


def apply_layout_args(config, args, report):
    """The layout flags on a task config before the scene builds: --start-xy/--start-yaw, --physics-profile,
    --prop-shift (cart and barrel together), --barrel-shift (the barrel alone, after the prop shift)."""
    if args.start_xy is not None:
        layout = config['layout']
        layout['robot_start'] = dict(position_xy_m=[float(args.start_xy[0]), float(args.start_xy[1])],
                                     yaw_deg=float(args.start_yaw if args.start_yaw is not None
                                                   else layout['robot_start']['yaw_deg']))
        report['robot_start'] = layout['robot_start']
    if args.physics_profile:
        config['physics_profile'] = args.physics_profile
        report['physics_profile'] = args.physics_profile
    if args.prop_shift is not None and any(args.prop_shift):
        for item in config['layout']['add_instances']:
            item['position_m'] = [item['position_m'][0] + args.prop_shift[0], item['position_m'][1] + args.prop_shift[1],
                                  item['position_m'][2]]
        report['prop_shift'] = list(args.prop_shift)
    if args.barrel_shift is not None and any(args.barrel_shift):
        item = [i for i in config['layout']['add_instances'] if i['name'] == 'waste_can_001'][0]
        item['position_m'] = [item['position_m'][0] + args.barrel_shift[0], item['position_m'][1] + args.barrel_shift[1],
                              item['position_m'][2]]
        report['barrel_shift'] = list(args.barrel_shift)


def view_looks(mode):
    """The colour look of the views the policy sees: 'raw' (the renderer's LDR output) or 'lut' (each mount's per-view LUT, which rendering.episode_render applies to every head and chest
    frame of the expert datasets since v3; robot_cameras.view_colour_look, its files checked against the v5 dataset's).
    Returns ({view: float RGB image -> float RGB image} or None, record)."""
    if mode == 'raw':
        return None, dict(look='raw')
    import hashlib
    from humanoid_newton.rendering.robot_cameras import view_colour_look
    from rigid_live_cameras import VIEWS
    looks, record = {}, dict(look=mode)
    for view in VIEWS:
        looks[view], info = view_colour_look(view)
        path = REPO/info['colour_lut'] if info.get('colour_lut') else None
        sha = hashlib.sha256(path.read_bytes()).hexdigest() if path is not None and path.is_file() else None
        record[view] = dict(info, sha256=sha, v5_dataset_lut=sha == V5_LUT_SHA256[view])
        if not record[view]['v5_dataset_lut']:
            print(f'NOTICE {view} look {info} (sha256 {sha}) is not the v5 dataset videos\' LUT', flush=True)
    return looks, record


def ready_start(env):
    """The v5 expert's own start (tasks/b6.py play_expert, stage open_hands, the same calls): both hands opened and
    verified (expert.hands_open), then, standing in planner mode 0, both forearms raised from SONIC's standing arms to
    expert.real_arms.start_* over real_arms.start_s (2.3 s, then held 0.3 s) with both hands at the thumb-opposed
    open command (b6._stand_arms). The v5 dataset's frame 0 is the end of this raise. Returns the measured posture."""
    from humanoid_newton.expert import hands_open
    robot = env.robot
    env.stage, env.record = 'open_hands', {}
    started = env.scene.sim_time_s
    hands_open(env)
    goal = env._real_arm_body(np.asarray(robot.obs['body_q'], float).copy(), 'start')
    env._stand_arms(goal, env.config['expert']['real_arms'].get('start_s', 1.5))
    names = list(robot.names)
    rows = [names.index(f'{side}_{joint}_joint') for side in ('left', 'right') for joint in ARM_JOINTS]
    error = np.degrees(np.abs(np.asarray(robot.obs['body_q'], float)[rows] - goal[rows]))
    return dict(seconds=round(env.scene.sim_time_s - started, 3), arm_error_max_deg=round(float(error.max()), 2),
                hands={side: np.round(v, 3).tolist() for side, v in robot.hand_state().items()},
                pelvis_xyz=robot.pelvis_pose()[0].round(4).tolist(), yaw_deg=round(math.degrees(robot.yaw()), 2))


def dry_run(args, levels, protocol, seed=None, extra=None):
    """--dry-run (CPU only): the task config as the run would build it (its hash against the v5 recipe's, the layout
    flags applied), the seed's robot start and barrel placement (env/seed.resolve_episode, as reset() places them) and
    the views' look; no policy server, simulation or renderer starts. ``seed``: one of --seeds (default --seed);
    ``extra``: fields added to the printout (the --seeds episode's place in the process)."""
    from humanoid_newton.collect.loop import _sha256_json
    from humanoid_newton.env.registry import load_task
    from humanoid_newton.env.seed import resolve_episode
    seed = args.seed if seed is None else seed
    env = task_env(args, dict(name='dry_run', frame_fps=FPS))
    config_sha = _sha256_json(env.config)  # the registered recipe, before the run's layout flags
    layout = {}
    apply_layout_args(env.config, args, layout)
    episode = resolve_episode(env.config, seed, levels)
    _, look = view_looks(args.view_look)
    print(json.dumps(dict(protocol, policy=args.policy, seed=seed, task_config_sha256=config_sha,
                          v5_recipe=config_sha == V5_TASK_SHA256, instruction=env.config['instruction'],
                          physics_profile=env.config.get('physics_profile'), layout_args=layout,
                          robot_start=episode['robot_start'], barrel=episode['free_bodies'].get('waste_can_001'),
                          randomization_notices=episode['notices'], view_look_record=look, **(extra or {})),
                     indent=1, default=float))


def sonic_token(env, timeout_s=10.):
    """SONIC's current 64-d motion token (g1_debug token_state), stepping physics until one is published."""
    robot, deadline = env.robot, time.monotonic() + timeout_s
    while True:
        message = robot.latest_debug()
        if message is not None and np.asarray(message.get('token_state', [])).size == 64:
            return np.asarray(message['token_state'], np.float32).ravel()
        if time.monotonic() > deadline:
            raise RuntimeError('SONIC published no 64-d token_state on g1_debug')
        env.control_period(1)


# --seeds: between two episodes (return_to_planner) the seed token is held at least SWITCH_TICKS and until the base is
# still RETURN_CALM_TICKS, at most RETURN_MAX_TICKS; SONIC's log must report its planner re-initialized within
# PLANNER_WAIT_TICKS of end_motion, then PLANNER_SETTLE_TICKS more standing periods
RETURN_MAX_TICKS, RETURN_CALM_TICKS, PLANNER_WAIT_TICKS, PLANNER_SETTLE_TICKS = 150, 15, 50, 10
FRESH_RESET_STEP = 4  # SONIC's lockstep step when a fresh process resets (TaskEnv.setup's one control period)
PLANNER_TICK_STEPS = 20  # SONIC runs its planner on the 100 ms lockstep ticks (20 physics steps)
REUSE_TILT_DEG = 15.  # after a --seeds reset the robot must stand: pelvis tilt at most this, pelvis at most
REUSE_DROP_M = .1     # this far below the start's (else the process stops: the simulation is not reusable)
PLANNER_FAILED = ('Error initializing planner', 'Planner initialization timeout', 'Planner failed to initialize')


class ReuseError(RuntimeError):
    """The --seeds process cannot run another episode on its simulation."""


def seed_list(text):
    """--seeds: comma-separated episode seeds, each run once, in this order."""
    try:
        seeds = tuple(int(s) for s in text.replace(' ', ',').split(',') if s.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f'{text!r}: comma-separated integer seeds')
    if not seeds:
        raise argparse.ArgumentTypeError('no seed')
    if len(set(seeds)) != len(seeds):
        raise argparse.ArgumentTypeError(f'{text!r}: a seed twice (one s<seed>/ directory each)')
    return seeds


def seed_split(seed):
    """A v5 evaluation seed's place against the dataset: unseen, or the layout of a trained or held-out episode."""
    split = V5_SEEDS.index(seed) if seed in V5_SEEDS else None
    return 'unseen' if split is None else 'trained' if split < V5_TRAINED else 'held_out'


def check_policy(policy, args, v5, report):
    """The connected policy against this runner (raises), its server's load report into ``report``."""
    if policy.layout != 'feedback76':
        raise RuntimeError(f'{args.policy}: b6 drives measured INSPIRE openings (sonic_dfx6), not {policy.layout}')
    report['policy_server'] = policy.report
    history, video = int(policy.report.get('history_length') or 1), int(policy.report.get('video_frames') or 0)
    # a model whose report says image_inputs 'current' reads obs['images'] only (B6ImageWAM: its history_length counts
    # past action rows, which past_actions carries); any other model with earlier frames needs them rendered
    current_only = policy.report.get('image_inputs') == 'current'
    if v5 and (video > 1 or ((history > 1 or video) and not current_only)):
        # this runner renders the query frames only and sends the current frame as history_images
        raise RuntimeError(f"{args.policy}: history_length {policy.report.get('history_length')}, video_frames "
                           f"{policy.report.get('video_frames')}: b6_policy_eval.py feeds one current frame")


def task_env(args, run_spec):
    """The b6 task with the registered configs/tasks/b6.yaml, or --task-config's file (e.g. the v5 recipe's
    b6.yaml, for models trained on v5 data after the registered recipe moved to v6)."""
    from humanoid_newton.env.registry import load_task, load_task_class, load_task_config
    if not args.task_config:
        return load_task('b6', run_spec)
    path = Path(args.task_config).resolve()
    if path.name != 'b6.yaml':
        raise SystemExit(f'--task-config {path}: the file must be named b6.yaml')
    return load_task_class('b6')(load_task_config('b6', path.parent), dict(run_spec))


def setup_env(args, v5, protocol, output, report):
    """The task environment, set up (scene built, SONIC started; logs under ``output``): the run's SONIC gain and
    actuator execution flags, the task config's hash against the v5 recipe's, the layout flags (apply_layout_args)."""
    from humanoid_newton.env.registry import load_task
    run_spec = dict(name='policy', output_dir=str(output), frame_fps=FPS)
    if args.no_sonic_gain_scales:
        run_spec['sonic_motor_gain_scales'] = None
    if args.ankle_gain_scale or args.knee_gain_scale:
        spec = ankle_execution(*args.ankle_gain_scale) if args.ankle_gain_scale else dict(
            name='diagnostic', source='b6_policy_eval.py --knee-gain-scale', joints={})
        if args.knee_gain_scale:
            f = float(args.knee_gain_scale)
            spec['joints'].update({f'{side}_knee_joint': dict(kp=f, kd=f) for side in ('left', 'right')})
            spec['name'] += f'_knee{f:g}'
        run_spec['actuator_execution'] = spec
        report['actuator_execution'] = run_spec['actuator_execution']
    env = task_env(args, run_spec)
    if args.task_config:
        protocol['task_config_file'] = str(args.task_config)
    if v5:
        from humanoid_newton.collect.loop import _sha256_json
        protocol['task_config_sha256'] = _sha256_json(env.config)  # the registered recipe the run builds on
        if protocol['task_config_sha256'] != V5_TASK_SHA256:
            print(f"NOTICE task config {protocol['task_config_sha256']} is not the v5 recipe's {V5_TASK_SHA256}",
                  flush=True)
    apply_layout_args(env.config, args, report)
    env.setup()
    return env


def patch_env(env, args, report):
    """The run-wide diagnostic changes on the set-up environment (they last for every episode of the process): hand
    and barrel masses, joint friction, sensor and actuator hypotheses. Returns the encoder offsets (rad by joint)."""
    if args.symmetric_hands:
        report['symmetric_hands'] = symmetric_hand_masses(env)
        print('symmetric hands', report['symmetric_hands'], flush=True)
    if args.barrel_mass_kg is not None:
        report['barrel_mass'] = barrel_mass(env, args.barrel_mass_kg)
        print('barrel mass', report['barrel_mass'], flush=True)
    if args.no_joint_friction:
        report['mjcf_joint_friction'] = mjcf_joint_friction(env)
        print('MJCF joint friction', report['mjcf_joint_friction'], flush=True)
    if args.native_friction_scale is not None:
        report['native_joint_friction'] = native_joint_friction(env, args.native_friction_scale)
        print('native joint friction', report['native_joint_friction'], flush=True)
    robot, scene = env.robot, env.scene
    enc = {}
    if args.encoder_offset_deg:
        enc = {k: math.radians(float(v)) for k, v in (item.split('=') for item in args.encoder_offset_deg.split(','))}
        names29 = list(robot.names)
        idx = {names29.index(k): v for k, v in enc.items()}
        orig_prepare = robot.view.prepare_obs
        def prepare_with_offset():
            o = orig_prepare()
            for i, v in idx.items():
                o['body_q'][i] += v
            return o
        robot.view.prepare_obs = prepare_with_offset  # SONIC's LowState and the PD both use this reading
        report['encoder_offset_deg'] = {k: round(math.degrees(v), 3) for k, v in enc.items()}
        print('encoder offsets (reading = true + offset):', report['encoder_offset_deg'], flush=True)
    if args.com_shift_x:
        from newton import ModelFlags
        model = scene.model; com = model.body_com.numpy().copy(); labels = list(model.body_label)
        rows = [i for i, l in enumerate(labels) if '/g1/' in l and 'hand' not in l]
        com[rows, 0] += args.com_shift_x
        model.body_com.assign(com); scene.manager._solver.notify_model_changed(ModelFlags.BODY_INERTIAL_PROPERTIES)
        report['com_shift_x_m'] = dict(shift=args.com_shift_x, bodies=len(rows))
        print('CoM shift', report['com_shift_x_m'], flush=True)
    if args.imu_pitch_offset_deg:
        from scipy.spatial.transform import Rotation as _R
        dq = _R.from_euler('y', args.imu_pitch_offset_deg, degrees=True)  # body-frame forward lean
        orig_prepare2 = robot.view.prepare_obs
        def prepare_with_imu():
            o = orig_prepare2()
            for key, sl in (('floating_base_pose', slice(3, 7)), ('secondary_imu_quat', slice(0, 4))):
                w, x, y, z = o[key][sl]
                q = (_R.from_quat([x, y, z, w]) * dq).as_quat()
                o[key][sl] = [q[3], q[0], q[1], q[2]]
            return o
        robot.view.prepare_obs = prepare_with_imu
        report['imu_pitch_offset_deg'] = args.imu_pitch_offset_deg
    if args.ankle_torque_offset is not None:
        from humanoid_newton.engine import sonic as _sonic
        orig_ct = _sonic.command_torques
        off = {'left_ankle_pitch_joint': args.ankle_torque_offset[0], 'right_ankle_pitch_joint': args.ankle_torque_offset[1]}
        def ct_with_offset(snapshot, obs, groups, limits, gain_factors=None):
            values = orig_ct(snapshot, obs, groups, limits, gain_factors)
            for n, c in off.items():
                if n in values:
                    values[n] = float(np.clip(values[n] + c, -limits[n], limits[n]))
            return values
        _sonic.command_torques = ct_with_offset
        report['ankle_torque_offset_nm'] = list(args.ankle_torque_offset)
    return enc


def barrel_low_point(env, label, row):
    """The barrel's lowest point (world z) as a function of its body pose (x y z qx qy qz qw): its collision cylinder
    (expert.grasp.object_geometry at the episode start: base centre, axis, height, inscribed radius), the base disc
    and axis fixed in the body. The lowest point of a cylinder is on a rim: z_base + min(0, h a_z) - r sqrt(1 - a_z^2).
    Returns (function, record)."""
    from humanoid_newton.expert.grasp import object_geometry
    from humanoid_newton.expert.grasp_pose import quat_xyzw_to_rotation
    geometry = object_geometry(env, label)
    if int(geometry['body']) != int(row):
        raise RuntimeError(f"{label}: geometry of body {geometry['body']}, the watched body is {row}")
    pose = np.asarray(env.scene.body_q()[row], float)
    rotation = quat_xyzw_to_rotation(pose[3:7])
    base = rotation.T @ (np.asarray(geometry['base'], float) - pose[:3])  # body frame
    axis = rotation.T @ np.asarray(geometry['axis'], float)
    height, radius = float(geometry['height_m']), float(geometry['radius_m'])

    def low(body_pose):
        body_pose = np.asarray(body_pose, float)
        r = quat_xyzw_to_rotation(body_pose[3:7])
        a_z = float((r @ axis)[2])
        return float(body_pose[2] + (r @ base)[2] + min(0., height*a_z) - radius*math.sqrt(max(0., 1. - a_z*a_z)))
    return low, dict(height_m=round(height, 4), radius_m=round(radius, 4), base_in_body_m=base.round(4).tolist(),
                     start_low_z_m=round(low(pose), 4))


def reset_pose(env):
    """The robot after the reset's settle against the episode's robot start (L3, else the saved start)."""
    from humanoid_newton.env.robot import tilt_of_wxyz, wrap_angle
    from humanoid_newton.env.task_env import episode_placements
    robot = env.robot
    position, quat = robot.pelvis_pose()
    (x, y), z, yaw = env._start_root()
    placed, _ = episode_placements(env.episode['randomization'])
    if placed is not None:
        (x, y), z, yaw = placed['xy'], placed.get('z', z), math.radians(placed['yaw_deg'])
    return dict(pelvis_xyz=position.round(4).tolist(), yaw_deg=round(math.degrees(robot.yaw()), 3),
                start_xyz=[round(float(v), 4) for v in (x, y, z)], start_yaw_deg=round(math.degrees(yaw), 3),
                yaw_error_deg=round(math.degrees(wrap_angle(robot.yaw() - yaw)), 3),
                tilt_deg=round(math.degrees(tilt_of_wxyz(quat)), 2))


def timing_mark(env):
    """The cumulative wall-time counters behind TaskEnv.timing_summary, for one episode's share (timing_since)."""
    return dict(env=dict(env.timing), robot=dict(env.robot.timing), scene=dict(env.scene.timing))


def timing_since(env, mark):
    """TaskEnv.timing_summary over the control periods since ``mark`` (a --seeds episode: its reset to its end; a
    single run's covers TaskEnv.setup's first period too)."""
    t, r, s = env.timing, env.robot.timing, env.scene.timing
    periods = t['periods'] - mark['env']['periods']
    frames = t['frames'] - mark['env']['frames']
    per = 1e3/max(1, periods)
    return dict(periods=periods, period_ms=per*(t['period_s'] - mark['env']['period_s']),
                sonic_lockstep_ms=per*(r['lockstep_s'] - mark['robot']['lockstep_s']),
                hands_ms=per*(r['hands_s'] - mark['robot']['hands_s']),
                physics_submit_ms=per*(s['step_s'] - mark['scene']['step_s']),
                observe_sync_ms=per*(r['observe_s'] - mark['robot']['observe_s']),
                frames=frames, frame_ms=1e3*(t['frame_s'] - mark['env']['frame_s'])/max(1, frames))


EVAL_SUCCESS_RULE = 'barrel centre inside the basket below its rim, touched by neither hand'
# The centre, not the base origin, must be inside: a barrel standing in the opening, its base 1-2 cm under the rim and
# most of it above, would otherwise pass the moment the fingers let go.


def eval_success(env):
    """Policy-evaluation success (an evaluation only asks whether the trash ends in the bin; a pushed
    cart does not fail it): EVAL_SUCCESS_RULE, the barrel's centre (its collision cylinder's axis midpoint) within the
    basket's inner walls and below the rim (tasks/b6 BIN_INNER_HALF_M, BIN_RIM_Z). The task's full run_reward (also the
    lid closed and the pedal up, the cart and the bin unmoved, standing) is recorded beside it as task_success."""
    from humanoid_newton.expert.grasp import hand_contacts, object_bodies, object_geometry
    from humanoid_newton.tasks.b6 import BIN, BIN_INNER_HALF_M, BIN_RIM_Z
    label = env.config['expert']['object']
    geometry = object_geometry(env, label)
    centre = np.asarray(geometry['base'], float) + np.asarray(geometry['axis'], float)*float(geometry['height_m'])/2
    bin_p, _ = env.scene.body_pose(BIN)
    d = centre - np.asarray(bin_p, float)
    inside = abs(d[0]) <= BIN_INNER_HALF_M[0] and abs(d[1]) <= BIN_INNER_HALF_M[1] and centre[2] < BIN_RIM_Z
    rows = object_bodies(env, label)
    touched = any(c['thumb'] or c['fingers'] or c['palm'] for c in (hand_contacts(env, h, rows) for h in ('left', 'right')))
    return bool(inside) and not touched


def env_usable(env):
    """Whether the set-up environment can run another episode: (bool, why not)."""
    robot = getattr(env, 'robot', None)
    if env is None or env.scene is None or robot is None:
        return False, 'the environment is closed'
    process = getattr(robot.process, 'process', None)
    if process is None or process.poll() is not None:
        return False, 'SONIC exited'
    return True, ''


def finish_period(env):
    """An error raised by a frame callback (the renderer, the policy) leaves TaskEnv.control_period inside its 20 ms
    period: its remaining physics steps as control_period runs them (SONIC's action of that tick), not recorded, so the
    next period starts on SONIC's tick. Returns the number of steps."""
    from humanoid_newton.env.robot import CONTROL_STEPS
    robot, scene = env.robot, env.scene
    steps = 0
    while robot.lockstep_step % CONTROL_STEPS:
        robot.apply_controls()
        scene.step()
        robot.observe()
        steps += 1
    if steps and env.read_contacts:
        env.contacts = scene.read_contacts(robot.lockstep_step)
    return steps


class EpisodeRun:
    """One policy episode on a set-up environment and its outputs, in ``output`` (a single --seed run's directory or
    <--output>/s<seed>/ of a --seeds process): play() resets and runs it, finish() writes policy_result.json and the
    rest (a single run's finally block). ``multi``: the --seeds episode's record (None for a single run)."""

    def __init__(self, args, levels, protocol, output, seed, looks, multi=None):
        self.args, self.levels, self.protocol, self.looks = args, tuple(levels), protocol, looks
        self.output, self.seed, self.multi = Path(output), seed, multi
        self.output.mkdir(parents=True)
        self.report = dict(policy=args.policy, seed=seed, levels=list(levels), task_text=args.task_text, replan=REPLAN,
                           render_steps=args.render_steps, budget_s=args.budget_s, swap_views=bool(args.swap_views),
                           image_noise_std=args.image_noise_std, dataset_init=args.dataset_init,
                           dataset_history=args.dataset_history if args.dataset_init is not None else 0,
                           start_xy=args.start_xy, start_yaw=args.start_yaw, protocol=protocol, stages=[])
        self.report['scene_appearance'] = args.scene_appearance  # --appearance (default normal)
        write_appearance_record(self.output, args.scene_appearance)
        self.trace = (self.output/'policy_trace.jsonl').open('x')
        self.frames = dict(state={}, dfx={}, token={})  # per policy frame
        self.chunks, self.queries = [], []
        self.env = self.policy = self.recorder = self.cameras = self.writer = None
        self.walls = dict(started=time.monotonic())
        self.task = dict(max_lift_m=0., max_low_lift_held_m=0., max_lid_deg=0., max_pedal_deg=0., max_tilt_deg=0.,
                         in_bin=False)
        self.seen = set()
        self.waste_row = self.hand_row = self.waste_z0 = None
        self.token0, self.tokens, self.g1ref, self.streaming = None, dict(sent=0), None, False
        self.frame_callback = None
        self.oom0 = 0  # a process-wide policy client's OOM retries before this episode

    def stage(self, name, at=None, **evidence):
        """A stage event at the current simulation time (``at``: an earlier one, s)."""
        entry = dict(name=name, t=round(self.env.scene.sim_time_s if at is None else at, 3), **evidence)
        self.report['stages'].append(entry)
        print(json.dumps(entry, default=float), flush=True)

    def props_moved(self):
        """Largest displacement of the cart's and the bin's bodies since the episode start (m)."""
        from humanoid_newton.tasks.b6 import BIN, CART
        env = self.env
        start, now = np.asarray(env.reward._start_body_q(), float), np.asarray(env.scene.body_q(), float)
        return {label: round(max(float(np.linalg.norm(now[i, :3] - start[i, :3])) for i in env.reward._rows(label)), 4)
                for label in (CART, BIN)}

    def task_summary(self):
        from humanoid_newton.tasks.b6 import LID, PEDAL
        if self.waste_row is None:
            raise RuntimeError('the episode did not start (no barrel watched)')
        scene = self.env.scene
        body = scene.body_q()
        waste = np.asarray(body[self.waste_row][:3], float)
        hand_base = np.asarray(body[self.hand_row][:3], float)
        return dict(self.task, barrel_xyz=waste.round(3).tolist(), barrel_lift_m=round(float(waste[2] - self.waste_z0), 3),
                    barrel_tilt_deg=round(tilt_deg(body[self.waste_row][3:7]), 1),
                    hand_to_barrel_m=round(float(np.linalg.norm(hand_base - waste)), 3),
                    lid_deg=round(math.degrees(scene.joint_q(LID)), 1), pedal_deg=round(math.degrees(scene.joint_q(PEDAL)), 1),
                    props_moved_m=self.props_moved())

    def send_token(self, token, enter=False):
        """SONIC's next tick takes ``token`` (ZMQ protocol v4, the official VLA path); ``enter``: also the command
        that enters streamed motion (repeated for the first ticks: PUB may drop the very first message)."""
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message
        robot = self.env.robot
        if self.g1ref is not None:  # g1 mode: the protocol-v1 stream (robot.begin_period) is the only input
            if robot._motion is None:
                roots, bodies = self.g1ref
                robot.stream_motion(np.repeat(roots[:1], 15000, 0), np.repeat(bodies[:1], 15000, 0))
                self.streaming = True
            return
        packet = pack_pose_message(dict(token_state=np.asarray(token, np.float32).reshape(1, -1),
                                        frame_index=np.array([self.tokens['sent']], np.int64)), topic='pose', version=4)
        self.tokens['sent'] += 1
        if enter:
            robot._send(build_command_message(start=True, stop=False, planner=False))
            self.streaming = True
        with robot.lock:  # sent by this period's begin_period; the heartbeat resends it while physics pauses
            robot._packet, robot._packet_new = packet, True

    def play(self, env, policy, *, real=None, replay=None, enc=None, handover=None, notices=()):
        """Reset to the seed's start, the protocol's start, the switch to streamed motion, then the policy (or the
        replay) until a stop; the outputs are written by finish(), also after an error. ``notices``: a --seeds
        episode's notices from the return to the planner before it."""
        from humanoid_newton.collect.recorder import EpisodeRecorder
        from humanoid_newton.env.task_env import EpisodeTimeout, ExpertFailure
        from humanoid_newton.expert.grasp import hand_contacts, object_bodies, opposed
        from humanoid_newton.rendering.episode_render import VideoWriter, to_uint8
        from humanoid_newton.tasks.b6 import BIN, BIN_INNER_HALF_M, BIN_RIM_Z, LID, PEDAL
        from rigid_live_cameras import SIZE, VIEWS, LiveCameraProcess
        from policy_client import state44
        args, report, frames, chunks, queries = self.args, self.report, self.frames, self.chunks, self.queries
        task, seen, looks, seed, levels, output, trace = (self.task, self.seen, self.looks, self.seed, self.levels,
                                                         self.output, self.trace)
        stage, send_token, walls = self.stage, self.send_token, self.walls
        v5 = args.protocol == 'v5_ready_start'
        enc = enc or {}
        self.env, self.policy = env, policy
        robot, scene = env.robot, env.scene
        env.reset(seed, levels)
        walls['reset'] = time.monotonic()
        report['randomization'] = env.episode['randomization']
        reset_pelvis = scene.body_pose('g1/pelvis')  # the start position and heading the whole-body placement keeps
        report['reset_pose'] = reset_pose(env)
        if self.multi is not None:
            env.notices.extend(notices)
            pose = report['reset_pose']
            if pose['tilt_deg'] > REUSE_TILT_DEG or pose['pelvis_xyz'][2] < pose['start_xyz'][2] - REUSE_DROP_M:
                raise ReuseError(f'the robot does not stand after the reset: {pose}')
        recorder = self.recorder = EpisodeRecorder(output/'episode', task_id='b6', config_name='policy', seed=seed,
                                                   levels=levels)
        recorder.begin(env, scene_appearance=args.scene_appearance)
        expert = env.config['expert']
        hand = expert['hand']
        waste_rows = object_bodies(env, expert['object'])
        waste_row = self.waste_row = waste_rows[0]
        waste_z0 = self.waste_z0 = float(scene.body_q()[waste_row][2])
        self.hand_row = scene.body_index(f'env_0/g1/{hand}_hand_base_link')
        barrel_low, report['barrel_low_point'] = barrel_low_point(env, expert['object'], waste_row)
        low_z0 = barrel_low(scene.body_q()[waste_row])
        metadata = scene.metadata()
        cameras = self.cameras = LiveCameraProcess(output/'live_cameras', dict(
            metadata=appearance_metadata(metadata, args.scene_appearance), first=dict(body_q=scene.body_q()),
            steps_per_frame=args.render_steps))
        walls['cameras'] = time.monotonic()
        writer = self.writer = VideoWriter(output/'policy_cameras.mp4', (SIZE[0]*len(VIEWS), SIZE[1]), FPS//REPLAN)  # query frames

        # SONIC's own token from its planner state, then streamed motion with it (the real client's command p)
        token0 = sonic_token(env)
        if args.replay_g1:
            if replay is None or real is None:
                raise SystemExit('--replay-g1 needs --replay-episode and --dataset-init')
            self.g1ref = real_reference_50hz(args.replay_episode, list(robot.names), lead_s=args.g1_lead_s,
                                             joints={'state': 'observation.state', 'target': 'action.wbc'}[args.g1_joints])
            report['replay_g1'] = dict(frames_50hz=len(self.g1ref[1]), lead_s=args.g1_lead_s, joints=args.g1_joints)
        g1ref = self.g1ref

        # the real robot's open hand: in every trash81 frame the measured thumb rotation is 0 (at most 0.1 left, 0.013
        # right; dataset_stats.json), the vendor open hand's is 1 (thumb not rotated); fingers and thumb bend open
        if v5:  # the v5 expert's own start up to the dataset's frame 0: hands open, forearms raised, thumbs opposed
            report['start_hands_mode'] = 'v5 ready start'
            report['ready_start'] = ready_start(env)
            print('ready start', report['ready_start'], flush=True)
            token0 = sonic_token(env)  # SONIC's planner token of the ready posture (it encodes the raised arms)
        else:
            hands_real_open = np.array([1., 1., 1., 1., 1., 0.] if args.start_hands == 'real_open' else [1.]*6)
            report['start_hands_mode'] = args.start_hands
            if real is not None:  # the real episode's measured first-frame hands
                hands_real_open = None
                robot.set_hands(left=np.clip(real['hands'][0, :6], 0., 1.), right=np.clip(real['hands'][0, 6:], 0., 1.))
            else:
                robot.set_hands(left=hands_real_open, right=hands_real_open)
            for _ in range(int(THUMB_TURN_S*50)):
                env.control_period(1)
                if args.start_hands == 'vendor_open' or max(robot.hand_state()[side][5] for side in ('left', 'right')) < .02:
                    break
        if real is not None:  # waist and arms to the real first frame (smoothstep), as the real client's command o
            from humanoid_newton.env.robot import UPPER_BODY
            names = list(robot.names)
            q_now = np.asarray(robot.obs['body_q'], float).copy()
            q_from = np.array([q_now[names.index(n)] for n in UPPER_BODY])
            q_to = np.array([real['body'][n] for n in UPPER_BODY])
            ramp = max(1, int(round(args.dataset_init_s*50)))
            for i in range(ramp + 25):
                a = min(1., (i + 1)/ramp)
                robot.command(mode=0, facing=None, upper_body=q_from + a*a*(3 - 2*a)*(q_to - q_from))
                env.control_period(1)
            q_now = np.asarray(robot.obs['body_q'], float)
            error = {n: round(float(q_now[names.index(n)] - real['body'][n]), 3) for n in UPPER_BODY}
            report['dataset_init_pose'] = dict(target={n: round(real['body'][n], 4) for n in UPPER_BODY}, error=error,
                                               error_max_rad=round(max(abs(v) for v in error.values()), 3))
            token0 = real['token'][0].copy()  # SONIC enters streamed motion with the real first-frame token
        self.token0 = token0  # also the standing token a --seeds return to the planner holds
        report['start_hands'] = {side: np.round(v, 3).tolist() for side, v in robot.hand_state().items()}
        for i in range(SWITCH_TICKS):
            send_token(token0, enter=i < 5)
            env.control_period(1)
        if real is not None and not args.upper_body_init_only:
            # SONIC now streams the real first token, its joint history filled with it; only then the whole body is put
            # at the real first frame (legs, feet, pelvis tilt) at the reset's position and heading, and held 0.5 s with
            # the same token. Placed before the switch, SONIC's history still held its default stance and the first
            # token turned the hips back over the planted feet (left hip yaw 26 -> 13 deg, the pelvis 10 deg right).
            for _ in range(SWITCH_TICKS):
                send_token(token0)
                env.control_period(1)
            real_true = {**real, 'body': {k: v - enc.get(k, 0.) for k, v in real['body'].items()}}  # true angles under the offsets
            if args.imu_pitch_offset_deg:  # the real gravity reading g_read = R_y(-d) g_true  ->  g_true = R_y(d) g_read
                from scipy.spatial.transform import Rotation as _R
                real_true['gravity'] = _R.from_euler('y', args.imu_pitch_offset_deg, degrees=True).apply(np.asarray(real['gravity'], float))
            report['dataset_init_whole_body'] = place_first_frame(env, real_true, at=reset_pelvis)
            if args.kinematic_hold_ticks > 0:
                # The start stays at the real first frame while SONIC runs on it: after each tick the placed state is
                # written back (velocities zero), so the decoder history (10 frames, 0.2 s) fills with the real pose
                # and the real token. Without it SONIC's history still held the pre-placement stance and its first
                # 0.17 s of commands rolled the right foot onto its edge and let the ep18 hip twist unwind (26 -> 16 deg).
                q_placed = scene.host('joint_q').copy()
                for _ in range(args.kinematic_hold_ticks):
                    send_token(token0)
                    env.control_period(1)
                    scene.write_joint_state(q_placed)
                    robot.obs = robot.view.prepare_obs()  # SONIC's next observation is the placed state (clock unchanged)
                report['kinematic_hold'] = dict(ticks=args.kinematic_hold_ticks, post_settle=not args.no_post_settle)
            if args.preload_s > 0:
                joint_hold_patch()
                q_all = scene.host('joint_q')
                HOLD['q'] = {n: float(q_all[scene.joint_q_index('g1/' + n)]) + (real['target'][n] - real['body'][n])/HOLD['gain']
                             for n in real['body']}
                for _ in range(max(1, int(round(args.preload_s*50)))):
                    send_token(token0)
                    env.control_period(1)
                HOLD['q'] = None
                report['preload'] = dict(seconds=args.preload_s, hip_yaw_deg={
                    side: round(float(np.degrees(scene.host('joint_q')[scene.joint_q_index(f'g1/{side}_hip_yaw_joint')])), 2)
                    for side in ('left', 'right')})
            for _ in range(0 if (args.kinematic_hold_ticks > 0 and args.no_post_settle) else SWITCH_TICKS):
                send_token(token0)
                env.control_period(1)
        stage('switch', seed_token_absmax=round(float(np.abs(token0).max()), 4),
              pelvis=robot.pelvis_pose()[0].round(3).tolist())
        report['seed_token'] = [round(float(v), 6) for v in np.asarray(token0, float).ravel()]
        walls['switch'] = time.monotonic()

        # policy: frame k at the episode frame start_frame + k
        env.stage = 'policy'
        start_frame = env._frame_index + 1
        chunk = dict(start=None, action=None, next=0, poly=None, t0=None)
        execution = control_rate.Execution(FPS)  # control-rate execution (evaluation/control_rate.py, FLASH)
        report['execution'] = execution.record
        state = dict(k=-1, floor_at=None, success=False)
        lift = dict(start=None, frames=0)  # the current held-and-clear window: its first frame and evidence, length
        lift_frames = int(round(LIFT_HOLD_S*FPS))
        if replay is not None and args.replay_until_s is not None:
            chunk['next'] = int(round(args.replay_until_s*FPS))  # the policy's first query at the handover
        if real is not None and args.dataset_history > 0:  # the real episode's first rows as the executed history
            rows = min(args.dataset_history, len(real['token']))
            for j in range(rows):
                frames['token'][j - rows] = real['token'][j].astype(np.float32)
                frames['dfx'][j - rows] = np.clip(real['hands'][j], 0., 1.).astype(np.float32)
            report['dataset_history_rows'] = rows

        def first(name, k, at=None, **evidence):
            seen.add(name)
            stage(name, at=at, frame=k, **evidence)

        def watch_task(k):
            body = scene.body_q()
            waste = np.asarray(body[waste_row][:3], float)
            bin_p, _ = scene.body_pose(BIN)
            d = waste - np.asarray(bin_p, float)
            inside = bool(abs(d[0]) <= BIN_INNER_HALF_M[0] and abs(d[1]) <= BIN_INNER_HALF_M[1]
                          and waste[2] < BIN_RIM_Z)
            lift_m = float(waste[2] - waste_z0)
            low_lift = barrel_low(body[waste_row]) - low_z0  # the barrel's lowest point above its start's
            tilt = tilt_deg(body[waste_row][3:7])
            lid, pedal = abs(math.degrees(scene.joint_q(LID))), abs(math.degrees(scene.joint_q(PEDAL)))
            contacts = hand_contacts(env, hand, waste_rows)
            held = opposed(contacts)  # the thumb and at least one finger (the palm or the thumb alone: not held)
            task['max_lift_m'] = round(max(task['max_lift_m'], lift_m), 3)
            if held:
                task['max_low_lift_held_m'] = round(max(task['max_low_lift_held_m'], low_lift), 3)
            task['max_tilt_deg'] = round(max(task['max_tilt_deg'], tilt), 1)
            task['max_lid_deg'] = round(max(task['max_lid_deg'], lid), 1)
            task['max_pedal_deg'] = round(max(task['max_pedal_deg'], pedal), 1)
            task['in_bin'] = task['in_bin'] or inside
            if 'hand_touches_barrel' not in seen and (contacts['thumb'] or contacts['fingers'] or contacts['palm']):
                first('hand_touches_barrel', k, hand=hand, **contacts)
            if 'barrel_origin_raised' not in seen and lift_m > LIFT_M:  # the older origin-based lift rule
                first('barrel_origin_raised', k, lift_m=round(lift_m, 3), tilt_deg=round(tilt, 1))
            if held and low_lift >= LIFT_M:  # held and clear: the window grows from its first frame
                if lift['start'] is None:
                    lift['start'] = (k, scene.sim_time_s, dict(lift_low_m=round(low_lift, 3), tilt_deg=round(tilt, 1),
                                                               hand=hand, **contacts))
                lift['frames'] += 1
                if 'barrel_lifted' not in seen and lift['frames'] >= lift_frames:
                    k0, t0, evidence = lift['start']
                    first('barrel_lifted', k0, at=t0, confirmed_frame=k, **evidence)
            else:
                lift.update(start=None, frames=0)
            if 'barrel_knocked_over' not in seen and tilt > KNOCKED_DEG:
                first('barrel_knocked_over', k, tilt_deg=round(tilt, 1), z_m=round(float(waste[2]), 3))
            if 'pedal_pressed' not in seen and pedal > PRESS_DEG:
                first('pedal_pressed', k, pedal_deg=round(pedal, 1))
            if 'lid_open' not in seen and lid > LID_OPEN_DEG:
                first('lid_open', k, lid_deg=round(lid, 1))
            if 'barrel_in_bin' not in seen and inside:
                first('barrel_in_bin', k, offset_m=d.round(3).tolist(), lid_deg=round(lid, 1))
            if inside:  # back inside the basket (a barrel tilted on the bin's floor can have its origin briefly
                state['floor_at'] = None  # outside the inner box; it is not on the floor)
            if state['floor_at'] is None and waste[2] < FLOOR_Z_M and not inside:
                state['floor_at'] = scene.sim_time_s
                first('barrel_on_floor', k, z_m=round(float(waste[2]), 3))

        def query(k):
            images = cameras.render(dict(index=k, body_q=scene.body_q()))
            grey = max(grey_share(images[v]) for v in VIEWS)  # on the renderer's own output
            if looks is not None:  # the dataset videos' colour look (--view-look lut), as episode_render writes them
                images = {v: to_uint8(looks[v](images[v])) for v in VIEWS}
            writer.write(np.concatenate([images[v] for v in VIEWS], axis=1))
            if grey > GREY_VOID:  # OVRTX drew no splats (too little GPU memory): a notice, the run goes on
                report.setdefault('grey_frames', []).append(dict(frame=k, share=round(grey, 2)))
                print(f'NOTICE live frame {k}: {grey:.2f} of a view renderer-background grey (splats missing?)', flush=True)
            past = np.zeros((HISTORY_ROWS, 76), np.float32)
            valid = np.zeros(HISTORY_ROWS, np.float32)
            for row, f in enumerate(range(k-HISTORY_ROWS, k)):
                if f in frames['token'] and f in frames['dfx']:
                    past[row] = np.r_[frames['token'][f], frames['dfx'][f]]
                    valid[row] = 1.
            t0 = time.monotonic()
            if args.swap_views:
                images = dict(ego_view=images['chest'], chest=images['ego_view'])
            if args.image_noise_std > 0:
                rng = np.random.default_rng(seed*100000 + k)
                images = {v: np.clip(images[v].astype(np.float32) + rng.normal(0., args.image_noise_std, images[v].shape),
                                     0, 255).astype(np.uint8) for v in images}
            meta, out = policy.predict(frame=k, history_frame=k, current=images, history=images,
                                       state=frames['state'][k], past_actions=past, history_valid=valid,
                                       seed=seed*100000+k)
            action = out['action']
            rows = int(meta['execution_steps'])
            hands = action[:rows, 64:76]
            entry = dict(frame=k, sim_time=round(scene.sim_time_s, 3), execution_steps=rows,
                         wall_s=round(time.monotonic()-t0, 3), head_s=meta['head_s'], history_rows=int(valid.sum()),
                         token_absmax=round(float(np.abs(action[:rows, :64]).max()), 4),
                         hand_out_of_range=int(((hands < 0) | (hands > 1)).sum()),
                         right_hand_mean=round(float(hands[:, 6:10].mean()), 3),
                         left_hand_mean=round(float(hands[:, 0:4].mean()), 3),
                         pelvis=robot.pelvis_pose()[0].round(3).tolist(), barrel_lift=round(task['max_lift_m'], 3))
            queries.append(entry)
            trace.write(json.dumps(entry)+'\n')
            chunks.append((k, action[:rows].copy()))
            chunk.update(start=k, action=action[:rows], next=k+max(1, min(REPLAN, rows)),
                         poly=execution.query(meta, out), t0=scene.sim_time_s)

        def on_frame(frame_state):
            k = frame_state['frame_index'] - start_frame
            if k < 0:
                return
            obs = robot.obs
            dfx = np.r_[frame_state['inspire_state']['left'], frame_state['inspire_state']['right']]
            frames['dfx'][k] = dfx.astype(np.float32)
            frames['state'][k] = state44(obs['body_q'], dfx[:6], dfx[6:], obs['floating_base_pose'][3:7])
            state['k'] = k
            watch_task(k)
            if replay is not None and (handover is None or k < handover):
                if k == 0:
                    report['replay_rows'] = len(replay['token'])
                return
            if k == chunk['next']:
                query(k)

        env.on_frame.append(on_frame)
        self.frame_callback = on_frame
        # No garbage collection during the policy: a full collection holds the GIL long enough to starve the LowState
        # heartbeat (SONIC stops after 500 ms)
        gc.freeze()
        gc.disable()
        budget_frames = int(round(args.budget_s*FPS))
        while True:
            k = max(state['k'], 0)
            if replay is not None and (handover is None or k < handover):  # the recorded row of this frame
                j = min(k, len(replay['token']) - 1)
                token, hands = replay['token'][j], np.clip(replay['hands'][j], 0., 1.)
                if g1ref is not None:
                    if 'g1_from' not in report['replay_g1']:
                        report['replay_g1']['g1_from'] = robot.motion_frame() + 1
                        robot.extend_motion(*g1ref, from_frame=report['replay_g1']['g1_from'])
                else:
                    frames['token'][k] = token.astype(np.float32)
                    send_token(token)
                robot.set_hands(left=hands[:6], right=hands[6:])
                if handover is None and k >= len(replay['token']) - 1 and state['k'] >= len(replay['token']) - 1:
                    report['stop_reason'] = 'replay: recorded rows exhausted'
                    break
            elif chunk['action'] is None:  # frame 0 not yet emitted: SONIC's own token
                send_token(token0)
            else:
                row = int(np.clip(k - chunk['start'], 0, len(chunk['action'])-1))
                token, hands = chunk['action'][row, :64], np.clip(chunk['action'][row, 64:76], 0., 1.)
                frames['token'][k] = token.astype(np.float32)  # the executed history: the 30 Hz row
                value = execution.period(chunk['poly'], scene.sim_time_s - (chunk['t0'] or 0.))
                if value is not None:  # FLASH: the polynomial at this 20 ms control period
                    token, hands = value[:64].astype(np.float32), np.clip(value[64:76], 0., 1.)
                send_token(token)
                robot.set_hands(left=hands[:6], right=hands[6:])
            try:
                env.control_period(1)
            except EpisodeTimeout as stop:
                report['stop_reason'] = f'timeout: {stop}'
                break
            except ExpertFailure as stop:
                report['stop_reason'] = f'failure: {stop}'
                if 'robot fell' in str(stop):  # TaskEnv._check_period: pelvis tilted over fall_tilt_deg (60)
                    first('robot_fell', state['k'], reason=str(stop))
                break
            if state['floor_at'] is not None and scene.sim_time_s - state['floor_at'] >= args.floor_stop_s:
                report['stop_reason'] = 'barrel on the floor'
                break
            if state['k'] > 0 and state['k'] % FPS == 0 and eval_success(env):
                state['success'] = True
                stage('success', **self.task_summary())
                report['stop_reason'] = 'success'
                break
            if state['k'] >= budget_frames:
                report['stop_reason'] = f'budget: {args.budget_s:g} policy seconds'
                break

    def finish(self, *, close_env, close_policy, mark=None, info_env=None):
        """The episode's outputs, also after an error: the reward and task summary, the recorder's result, the trace,
        policy_arrays.npz, policy_result.json and smoke_result.json. ``close_env`` / ``close_policy``: a single run
        closes its environment and policy client; a --seeds episode keeps the environment (its frame callback leaves,
        its renderer child is reaped) and closes only its own policy connection. ``mark`` (timing_mark): the episode's
        share of the wall-time split; ``info_env``: the process's environment when the episode never reached play().
        Returns the report."""
        args, report, walls, env = self.args, self.report, self.walls, self.env
        gc.enable()
        walls['ended'] = time.monotonic()
        if env is not None and env.scene is not None:
            try:
                task_success = bool(env.run_reward())  # the task's full check (its predicates: reward)
                reward = env.reward.summary()
                success = eval_success(env)
                report.update(success=success, success_rule=EVAL_SUCCESS_RULE, task_success=task_success,
                              reward=reward, score=float(env.get_score()),
                              task=self.task_summary(), sim_time_s=float(env.scene.sim_time_s),
                              timing=env.timing_summary() if mark is None else timing_since(env, mark),
                              notices=list(env.notices))
            except Exception as error:  # still write what was recorded
                report['reward_error'] = f'{type(error).__name__}: {error}'
            if self.recorder is not None:
                self.recorder.finish(dict(success=report.get('success'), stop_reason=report.get('stop_reason'),
                                          notices=report.get('notices', [])))
        report['wall_s'] = {k: round(v-walls['started'], 1) for k, v in walls.items()}
        report['queries'] = len(self.queries)
        if self.cameras is not None:
            report['mean_render_s'] = round(float(np.mean(self.cameras.render_seconds or [0.])), 3)
        oom = getattr(self.policy, 'oom_retries', None)
        report['oom_retries'] = oom if oom is None else oom - self.oom0
        self.trace.close()
        source = env if env is not None else info_env
        view = getattr(getattr(source, 'robot', None), 'view', None)  # before env.close() releases it
        report['actuator_execution_applied'] = sorted(getattr(view, 'gain_factors', None) or {})
        profile = getattr(getattr(getattr(source, 'robot', None), 'scene', None), 'profile', None) or {}
        report['sonic_motor_gain_scales'] = profile.get('sonic_motor_gain_scales')  # as launched
        if not close_env and env is not None:
            while self.frame_callback in env.on_frame:
                env.on_frame.remove(self.frame_callback)
        for closer in (self.writer.close if self.writer is not None else None,
                       self.cameras.close if self.cameras is not None else None,
                       env.close if (close_env and env is not None) else None,
                       self.policy.close if (close_policy and self.policy is not None) else None):
            if closer is not None:
                try:
                    closer()
                except Exception as error:
                    print('close failed:', error, flush=True)
        if not close_env and self.cameras is not None:  # the next episode's renderer needs the GPU memory back
            process = self.cameras.process
            process.join(timeout=30)
            if process.is_alive():
                print(f'NOTICE live renderer child {process.pid} still running after close: killed', flush=True)
                process.kill()
                process.join(timeout=10)
        frames, chunks = self.frames, self.chunks
        if frames['state']:
            order = sorted(frames['state'])  # policy frames (k >= 0)
            np.savez_compressed(self.output/'policy_arrays.npz', frame=np.array(order),
                                state44=np.stack([frames['state'][f] for f in order]),
                                dfx12=np.stack([frames['dfx'][f] for f in order]),
                                token=np.stack([frames['token'].get(f, np.full(64, np.nan)) for f in order]),
                                query_frame=np.array([f for f, _ in chunks]),
                                chunk=np.stack([a for _, a in chunks]) if chunks else np.zeros((0, 16, 76)))
        if self.multi is not None:
            span = lambda a, b: round(walls[b] - walls[a], 1) if a in walls and b in walls else None
            self.multi['wall_s'] = dict(return_to_planner=self.multi.get('return_to_planner_s'),
                                        reset=span('started', 'reset'), cameras=span('reset', 'cameras'),
                                        start=span('cameras', 'switch'), policy=span('switch', 'ended'),
                                        finish=round(time.monotonic() - walls['ended'], 1))
            report['multi_episode'] = self.multi
        (self.output/'policy_result.json').write_text(json.dumps(report, indent=1, default=float))
        if 'reward' in report:  # hb smoke's result file, read by the b6 tools
            (self.output/'smoke_result.json').write_text(json.dumps(dict(
                task='b6', seed=self.seed, levels=' '.join(self.levels), output_dir=str(self.output),
                expert=f"policy {args.policy}: {report.get('stop_reason')}", success=report.get('success'),
                reward=report['reward'], score=report.get('score'), sim_time_s=report.get('sim_time_s'),
                notices=report.get('notices', []), timing=report.get('timing'),
                episode_dir=str(self.output/'episode')), indent=1, default=float))
        print(json.dumps({k: report.get(k) for k in ('success', 'score', 'stop_reason', 'sim_time_s', 'queries',
                                                     'task', 'wall_s', 'mean_render_s')}, default=float))
        print('output', self.output)
        return report


def return_to_planner(env, run):
    """Between two --seeds episodes, not recorded: the robot standing at the saved start and SONIC back in its planner,
    as a fresh process stands before its first reset (then TaskEnv.reset stands facing the next start heading until
    still and restores the start, as in the expert collection).

    The episode ``run`` ended in the policy's token streaming (protocol v4) anywhere, possibly fallen. Still streaming,
    the saved start state is restored (the robot stands where a fresh process's robot stood; RobotManager.reseed: a
    fresh observation and hand model, both hands open) and SONIC decodes the episode's seed token (its own standing
    token) for at least SWITCH_TICKS until the base is still, so its observation history holds a standing robot (a
    fall meanwhile: restored and held once more). Then RobotManager.end_motion switches SONIC to its planner (idle,
    facing the measured heading, which end_motion takes as the planner frame): SONIC re-initializes the planner from
    the measured state at its next 100 ms tick and re-anchors its heading there; the robot is still, so the two agree
    (a moving robot would turn the next start by the yaw it made before that tick). SONIC's log must report the
    planner initialized; then standing periods, and as many more as bring SONIC's lockstep clock to a fresh process's
    phase at its first reset (the planner's 100 ms ticks fall on the same episode times).

    An episode that never entered streamed motion (an error before the switch) left SONIC in its planner: only the
    clock phase. An episode stopped by an error inside a control period (a frame callback's: the renderer, the policy)
    first finishes that period (finish_period). Raises ReuseError when the robot does not stand or SONIC reports a
    failed planner start. Returns the record (multi_episode.previous_return of the next episode)."""
    from humanoid_newton.env.robot import CONTROL_STEPS, tilt_of_wxyz
    from humanoid_newton.env.task_env import STILL_SPEED_M_S, STILL_YAW_RATE
    started = time.monotonic()
    usable, why = env_usable(env)
    if not usable:
        raise ReuseError(f'the simulation cannot run another episode: {why}')
    robot, scene = env.robot, env.scene
    env._recording, env.stage = False, None  # no frames, no fall or time-limit check (as TaskEnv.reset's stand)
    fall = float(env.run.get('fall_tilt_deg', 60.))

    def tilt():
        return math.degrees(tilt_of_wxyz(robot.obs['floating_base_pose'][3:7]))
    record = dict(after_seed=run.seed, streaming=run.streaming, end_tilt_deg=round(tilt(), 1),
                  end_pelvis_xyz=robot.pelvis_pose()[0].round(3).tolist(), period_finished_steps=finish_period(env),
                  restored=0, hold_ticks=0, notices=[])
    if run.streaming:
        for attempt in range(2):
            scene.restore_start_state()
            robot.reseed()  # its idle planner packet is replaced by the token below: SONIC still streams
            record['restored'] += 1
            calm = ticks = 0
            while ticks < RETURN_MAX_TICKS:
                run.send_token(run.token0)
                env.control_period(1)
                ticks += 1
                velocity = robot.base_velocity()
                calm = calm + 1 if (np.linalg.norm(velocity[:2]) < STILL_SPEED_M_S
                                    and abs(velocity[5]) < STILL_YAW_RATE) else 0
                if tilt() > fall or (ticks >= SWITCH_TICKS and calm >= RETURN_CALM_TICKS):
                    break
            record['hold_ticks'] += ticks
            if tilt() <= fall:
                break
        else:
            raise ReuseError(f'the robot fell twice at the saved start on the seed token (tilt {tilt():.0f} deg)')
        if calm < RETURN_CALM_TICKS:
            record['notices'].append(f'before reset (--seeds): base not still after {RETURN_MAX_TICKS} ticks on the '
                                     'seed token')
        log = robot.process.directory/'sonic.log'
        offset = log.stat().st_size
        robot.end_motion()
        run.streaming = False
        record['planner_yaw_deg'] = round(math.degrees(robot.planner_yaw), 3)
        text = ''
        for wait in range(1, PLANNER_WAIT_TICKS + 1):
            env.control_period(1)
            with log.open('rb') as handle:
                handle.seek(offset)
                text = handle.read().decode(errors='replace')
            if 'Planner initialized successfully!' in text or any(m in text for m in PLANNER_FAILED):
                break
        failed = [m for m in PLANNER_FAILED if m in text]
        if failed:
            raise ReuseError(f'SONIC did not re-initialize its planner: {failed} (see {log})')
        record.update(planner_reinitialized='Planner initialized successfully!' in text, planner_wait_ticks=wait)
        if not record['planner_reinitialized']:
            record['notices'].append(f'before reset (--seeds): SONIC logged no planner initialization within '
                                     f'{PLANNER_WAIT_TICKS} ticks of the switch')
        env.control_period(PLANNER_SETTLE_TICKS)
    pad = 0
    while (robot.lockstep_step - FRESH_RESET_STEP) % PLANNER_TICK_STEPS and pad < PLANNER_TICK_STEPS//CONTROL_STEPS:
        env.control_period(1)
        pad += 1
    if tilt() > fall:
        raise ReuseError(f'the robot fell in the planner before the next reset (tilt {tilt():.0f} deg)')
    record.update(pad_ticks=pad, tilt_deg=round(tilt(), 2), pelvis_xyz=robot.pelvis_pose()[0].round(4).tolist(),
                  yaw_deg=round(math.degrees(robot.yaw()), 3), seconds=round(time.monotonic() - started, 1))
    for notice in record['notices']:
        print(f'NOTICE {notice}', flush=True)
    print('return to planner', json.dumps(record, default=float), flush=True)
    return record


def write_json_atomic(path, value):
    partial = path.with_name(path.name + '.partial')
    partial.write_text(json.dumps(value, indent=1, default=float))
    os.replace(partial, path)


def run_seeds(args, levels, protocol, v5, seeds, output, looks):
    """--seeds: the episodes in turn on one simulation (see the module docstring). <output>/multi_episode.json: the
    process and its episodes, rewritten after each. Raises when the process stops before the last seed."""
    from policy_client import PolicyClient
    shared = os.environ.get('HB_POLICY_SERVER_DIR') or None
    output.mkdir(parents=True)
    walls = dict(started=time.monotonic())
    summary = dict(policy=args.policy, protocol=protocol['name'], seeds=list(seeds), output=str(output),
                   shared_server=shared, pid=os.getpid(), started_at=datetime.now().isoformat(timespec='seconds'),
                   episodes=[], stop_reason='running')
    path = output/'multi_episode.json'
    write_json_atomic(path, summary)
    process_report = {}  # the run-wide fields every episode's report carries (policy server, layout, run-wide patches)
    env = policy = None
    in_row = 0  # episode errors in a row
    try:
        if not shared:  # one server for the process (in <output>/), loaded before SONIC starts
            policy = PolicyClient(output, policy=args.policy, task=args.task_text)
            check_policy(policy, args, v5, process_report)
        walls['policy_loaded'] = time.monotonic()
        env = setup_env(args, v5, protocol, output, process_report)
        walls['setup'] = time.monotonic()
        enc = patch_env(env, args, process_report)
        process_wall = {k: round(v - walls['started'], 1) for k, v in walls.items() if k != 'started'}
        summary['process_wall_s'] = process_wall
        previous = None
        for index, seed in enumerate(seeds):
            back, back_s = None, None
            if previous is not None:
                t0 = time.monotonic()
                back = return_to_planner(env, previous)  # ReuseError: the process stops, this seed has no result
                back_s = round(time.monotonic() - t0, 1)
            episode_protocol = dict(protocol, seed_split=seed_split(seed)) if v5 else dict(protocol)
            multi = dict(index=index, episodes=len(seeds), seeds=list(seeds), process_dir=str(output),
                         shared_server=shared, process_wall_s=process_wall, previous_return=back,
                         return_to_planner_s=back_s)
            run = EpisodeRun(args, levels, episode_protocol, output/f's{seed}', seed, looks, multi=multi)
            run.report.update(process_report, replay_episode=None, replay_until_s=None)
            mark = timing_mark(env)
            error = None
            try:
                if shared:  # this episode's own connection to the persistent server (as a single run's)
                    run.policy = PolicyClient(run.output, policy=args.policy, task=args.task_text)
                    check_policy(run.policy, args, v5, run.report)
                else:
                    run.policy, run.oom0 = policy, policy.oom_retries
                    (run.output/'policy_server.json').write_text(json.dumps(dict(policy.report, process_server=str(output)),
                                                                            indent=1))
                    (run.output/'policy_server.log').write_text(f'process-wide policy server: {output} (its log: '
                                                                f'{output}/policy_server.log)\n')
                run.play(env, run.policy, enc=enc, notices=(back or {}).get('notices', ()))
            except BaseException as caught:
                error = caught
                run.report['stop_reason'] = f'error: {type(caught).__name__}: {caught}'
                traceback.print_exc()
            finally:
                report = run.finish(close_env=False, close_policy=bool(shared), mark=mark, info_env=env)
            summary['episodes'].append(dict(seed=seed, index=index, success=report.get('success'),
                                            stop_reason=report.get('stop_reason'), sim_time_s=report.get('sim_time_s'),
                                            wall_s=multi.get('wall_s'), output=str(run.output)))
            write_json_atomic(path, summary)
            previous = run
            if error is None:
                in_row = 0
                continue
            if not isinstance(error, Exception) or isinstance(error, ReuseError):
                raise error
            in_row += 1
            usable, why = env_usable(env)
            if not usable or in_row >= 2:
                raise ReuseError(f'stopped after seed {seed}: ' + (why if not usable else 'two episode errors in a row')
                                 ) from error
        summary['stop_reason'] = 'complete'
    except BaseException as error:
        summary['stop_reason'] = f'error: {type(error).__name__}: {error}'
        raise
    finally:
        gc.enable()
        done = {e['seed'] for e in summary['episodes']}
        summary['remaining_seeds'] = [s for s in seeds if s not in done]
        for closer in (env.close if env is not None else None, policy.close if policy is not None else None):
            if closer is not None:
                try:
                    closer()
                except Exception as error:
                    print('close failed:', error, flush=True)
        summary['wall_s'] = round(time.monotonic() - walls['started'], 1)
        write_json_atomic(path, summary)
        print('multi-episode', json.dumps({k: summary.get(k) for k in ('stop_reason', 'remaining_seeds', 'wall_s')}),
              flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--policy', default='FLASH/b6v6_b512_s14000')
    p.add_argument('--protocol', choices=tuple(PROTOCOLS), default='trash81',
                   help="the start and inputs the policy was trained under: trash81 (the real-robot checkpoint's "
                   'Real2Sim defaults) or v5_ready_start (policies trained on the simulated v5t7 ready-start dataset; '
                   'see the module docstring)')
    seeds_group = p.add_mutually_exclusive_group()
    seeds_group.add_argument('--seed', type=int, default=0, help='episode seed (L1 barrel, L3 robot start) and sampling '
                             'seed base (per query seed*100000 + frame)')
    seeds_group.add_argument('--seeds', type=seed_list, metavar='S1,S2,...',
                             help='several episodes in turn in one process (one scene build, SONIC start and policy '
                             'connection), each into <--output>/s<seed>/ as a single --seed run (see the module docstring)')
    p.add_argument('--allow-dataset-seed', action='store_true', help='with v5_ready_start: allow a seed of the 149 '
                   "dataset episodes (replays a training or held-out layout); otherwise refused")
    p.add_argument('--dry-run', action='store_true', help='print the resolved protocol and the seed\'s layout '
                   '(CPU only: no policy server, simulation or renderer) and exit')
    p.add_argument('--levels', default='L1 L3', help="randomization levels (the expert dataset's L1+L3), '' for the "
                   'fixed layout start')
    p.add_argument('--task-config', type=Path, default=None,
                   help='a b6.yaml to build the task from instead of configs/tasks/b6.yaml (e.g. the v5 recipe, git 9476e5e3, '
                        'for models trained on v5 data; its hash is checked against the v5 recipe as before)')
    p.add_argument('--task-text', help="the policy's training instruction (default: the protocol's; trash81: the "
                   'package caches only its own)')
    p.add_argument('--render-steps', type=int, default=8, help='renderer steps per query frame after the first')
    p.add_argument('--budget-s', type=float, help='policy seconds before the episode stops (default: the protocol\'s, '
                   '60 for both protocols)')
    p.add_argument('--view-look', choices=('raw', 'lut'), help="the policy views' colour look (default: the protocol's, "
                   "trash81 raw, v5_ready_start lut: the per-view LUT of the dataset videos); policy_cameras.mp4 shows "
                   'what the policy saw')
    p.add_argument('--floor-stop-s', type=float, default=2., help='stop this long after the barrel reaches the floor')
    p.add_argument('--output', type=Path, help='run directory (new); default evaluation/runners/task_data/b6/<time>_policy<seed> '
                   '(--seeds: the process directory, default evaluation/runners/task_data/b6/<time>_policy_seeds<first>x<count>)')
    p.add_argument('--dataset-init', type=int, metavar='EPISODE', help='start as the real episode: its first-frame '
                   'waist and arm joints (ramped over --dataset-init-s, smoothstep), measured hands, SONIC entering '
                   'streamed motion with its first-frame token, and its first --dataset-history rows (token + measured '
                   'hands) as the policy history before frame 0 (the real client\'s command o)')
    p.add_argument('--dataset-init-s', type=float, default=1.5, help='waist/arm transition to the first frame')
    p.add_argument('--upper-body-init-only', action='store_true', help='with --dataset-init: only the waist and arms '
                   "(the runs before 2026-11-05 04:55); default: the whole body and the pelvis tilt at the real first frame")
    p.add_argument('--dataset-history', type=int, default=16, help='real rows seeded as history (0: none)')
    p.add_argument('--start-xy', type=float, nargs=2, metavar=('X', 'Y'), help='pelvis start (m) replacing the layout '
                   "robot_start (e.g. the real start fitted by b6_start_fit.py); L3 still randomizes around it")
    p.add_argument('--start-yaw', type=float, help='pelvis start heading (deg) with --start-xy')
    p.add_argument('--barrel-shift', type=float, nargs=2, metavar=('DX', 'DY'), help='the chip barrel alone moved by this '
                   'world offset (m) after --prop-shift (policy rollouts: away from the walking hand)')
    p.add_argument('--barrel-mass-kg', type=float, help='the chip barrel\'s mass (kg) instead of the registered 0.202 '
                   '(policy rollouts: heavier, harder to knock over)')
    p.add_argument('--no-joint-friction', action='store_true',
                   help="A/B against the pre-2026-11-05 physics: the 29 body joints' friction and damping back to the "
                   "registered MJCF's own values (Unitree's official joint friction off, scale 0)")
    p.add_argument('--native-friction-scale', type=float, help="Unitree's official joint friction (motor_friction.json "
                   "Fs, Fd) times this scale as MuJoCo-native frictionloss and damping (not the explicit tanh couple)")
    p.add_argument('--kinematic-hold-ticks', type=int, default=0,
                   help='with --dataset-init: after the whole-body placement, this many SONIC ticks with the real first '
                        'token while the placed state (real first frame, zero velocity) is written back after every tick, '
                        "so SONIC's 10-frame history holds the real pose before release (no physics change)")
    p.add_argument('--no-post-settle', action='store_true',
                   help='with --kinematic-hold-ticks: release straight into the replay, without the 0.5 s settle')
    p.add_argument('--encoder-offset-deg', help='sensor-zero hypothesis for the real robot: joint=deg[,joint=deg]; the real '
                   'reading of that joint is taken as true + deg, so the first-frame placement puts the true angle at reading - deg '
                   'while SONIC (its observation and the PD it commands) sees true + deg, as on a robot with that zero offset')
    p.add_argument('--imu-pitch-offset-deg', type=float, default=0.,
                   help='sensor-zero hypothesis for the real IMU: its pitch reading = true + deg (forward lean); the placement '
                        'leans the true pelvis deg less forward than the real gravity reading says, SONIC sees true + deg')
    p.add_argument('--ankle-torque-offset', type=float, nargs=2, metavar=('LEFT', 'RIGHT'), default=None,
                   help='actuator hypothesis: constant N m added to the left/right ankle-pitch torque the sim executes '
                        '(single-support fit: the real ankle gives about +9 / +15 N m beyond 1.5x its PD); sim only, SONIC unchanged')
    p.add_argument('--com-shift-x', type=float, default=0.,
                   help='mass-distribution hypothesis: every G1 body centre of mass moved this far (m) along its body x '
                        '(forward in the standing pose); -0.013 = the whole-body CoM 1.3 cm back, the standing two-ankle deficit')
    p.add_argument('--preload-s', type=float, default=0., help='with --dataset-init: after the whole-body placement hold '
                   'the placed joint angles this long (stiff PD) while the soles load, then hand over to SONIC (see joint_hold_patch)')
    p.add_argument('--symmetric-hands', action='store_true',
                   help='left INSPIRE hand bodies get the right hand\'s masses (see symmetric_hand_masses)')
    p.add_argument('--no-sonic-gain-scales', action='store_true',
                   help="launch SONIC without its registered v1.1 deployment tuning (--motor-kp-scale 4,10=1.5 "
                        "--motor-kd-scale 4,10=1.5, the default, as on the robot); for A/B against older runs only")
    p.add_argument('--g1-lead-s', type=float, default=0., help='with --replay-g1: the reference runs this far ahead of '
                   'the measured motion (s)')
    p.add_argument('--g1-joints', choices=('state', 'target'), default='state',
                   help="with --replay-g1: the reference's body joints, the robot's measured joints (state) or its PD "
                   "targets action.wbc (target: SONIC's command on the robot, before the tracking lag)")
    p.add_argument('--replay-g1', action='store_true',
                   help='with --replay-episode and --dataset-init: no tokens; SONIC streams the real robot\'s measured 29 '
                   'body joints and pelvis orientation (resampled to 50 Hz) as a protocol-v1 reference and encodes it '
                   'itself every tick in its g1 mode, with the sim\'s own heading; the start hold streams the real first '
                   'frame (a ZMQ session cannot change protocol)')
    p.add_argument('--knee-gain-scale', type=float, metavar='F',
                   help='diagnostic: both knees\' PD executed with kp/kd times F (actuator execution model, alone or '
                   'with --ankle-gain-scale)')
    p.add_argument('--ankle-gain-scale', type=float, nargs=2, metavar=('PITCH', 'ROLL'),
                   help='the run\'s actuator execution model: ankle PD executed with kp/kd times these factors (see ankle_execution)')
    p.add_argument('--physics-profile', help="a registered physics profile id replacing the task's (e.g. "
                   "eai_fridge_pico_collection_sole_outline_torsion: torsional friction on the soles)")
    p.add_argument('--start-hands', choices=('real_open', 'vendor_open'),
                   help="trash81 without --dataset-init (default real_open): the open hand both hands take before the policy starts; real_open "
                   "turns the thumbs in ([1,1,1,1,1,0], the trash81 robot), vendor_open keeps the reset's [1]*6 (the "
                   'first frame of every simulated b6 expert episode, v1/v2: a policy trained on that data)')
    p.add_argument('--prop-shift', type=float, nargs=2, metavar=('DX', 'DY'),
                   help="(default: the protocol's, trash81 -0.015 0.10, v5_ready_start 0 0) "
                   "where the trash81 recordings had the cart and the barrel: the registered layout's cart and "
                   'barrel moved together by this world offset (m) before the scene builds (default: the real episode '
                   "18 replay from the layout start puts the right hand's palm at (-4.20, -1.40) at the real close, "
                   'the layout barrel is at (-4.187, -1.505); place them as the dataset had them). '
                   "'0 0' keeps the registered layout, which the expert dataset keeps using")
    p.add_argument('--replay-episode', type=int, metavar='EPISODE', help='diagnostic: no policy; SONIC executes the '
                   "real episode's recorded tokens and measured hands frame by frame (open loop) from the start "
                   '(--dataset-init of the same episode recommended): where the controller takes the robot in sim')
    p.add_argument('--image-noise-std', type=float, default=0., help='Gaussian pixel noise (8-bit levels) added to '
                   'both views before the policy sees them: the real D455 streams carry a per-pixel temporal noise of '
                   'about 4-7 levels (ep18 standing frames), the OVRTX renders about 1-2; the microwave Real2Sim runs '
                   'started walking only with sigma >= 4 (g1 session 2026-10-30). The recording and policy_cameras.mp4 '
                   'keep the clean renders')
    p.add_argument('--replay-until-s', type=float, help='with --replay-episode: the recorded rows drive the robot only '
                   'up to this policy time, then the policy takes over with the executed rows as its history')
    p.add_argument('--swap-views', action='store_true', help='diagnostic: feed the policy the chest render as '
                   "ego_view and the head render as chest (the owner's real_task/b6_garbage samples name the forward "
                   'view ego and the downward hand view chest, the opposite of the registered mounts); the recording '
                   'and policy_cameras.mp4 keep the true views')
    add_appearance_arguments(p)
    args = p.parse_args()
    args.scene_appearance = appearance_from_args(args)
    multi = args.seeds is not None
    seeds = tuple(args.seeds) if multi else (args.seed,)
    v5 = args.protocol == 'v5_ready_start'
    if multi:  # a real episode's start or a replay is a single run's diagnostic
        refused = [flag for flag, used in (('--dataset-init', args.dataset_init is not None),
                                           ('--replay-episode', args.replay_episode is not None),
                                           ('--replay-g1', args.replay_g1), ('--replay-until-s', args.replay_until_s is not None),
                                           ('--kinematic-hold-ticks', args.kinematic_hold_ticks > 0),
                                           ('--preload-s', args.preload_s > 0),
                                           ('--upper-body-init-only', args.upper_body_init_only)) if used]
        if refused:
            p.error(f'{", ".join(refused)}: a real episode\'s start or replay, one per process; not with --seeds')
    if v5:
        refused = [f'--{k.replace("_", "-")}' for k in V5_REFUSED if getattr(args, k) is not None and getattr(args, k) is not False]
        if refused:
            p.error(f'{", ".join(refused)}: a real trash81 start, not part of --protocol v5_ready_start')
        for seed in seeds:
            if seed in V5_SEEDS and not args.allow_dataset_seed:
                p.error(f'{"--seeds: " if multi else "--seed "}{seed} is the seed of v5 dataset episode '
                        f'{V5_SEEDS.index(seed)} (its layout); evaluation seeds: {V5_EVAL_SEEDS[0]}-{V5_EVAL_SEEDS[1] - 1} '
                        '(--allow-dataset-seed to replay it)')
    for key, value in PROTOCOLS[args.protocol].items():  # the protocol's values for the flags left unset
        if getattr(args, key) is None:
            setattr(args, key, value)
    levels = tuple(level for level in args.levels.replace(',', ' ').split() if level)
    protocol = dict(name=args.protocol, task_text=args.task_text, prop_shift=list(args.prop_shift),
                    budget_s=args.budget_s, view_look=args.view_look, levels=list(levels))
    if v5:
        protocol.update(dataset='hf://datasets/humanoid-benchmark/b6-pedal-bin-expert-v5 (v5t7 ready-start, 149 episodes)',
                        seed_split=seed_split(seeds[0]),  # --seeds: each episode's own
                        start='expert ready start (ready_start), then 0.5 s of streamed motion on its SONIC token')
        expected = PROTOCOLS['v5_ready_start']
        deviations = {k: getattr(args, k) for k in V5_DEVIATIONS if getattr(args, k) != p.get_default(k)}
        deviations.update({k: protocol[k] for k in ('task_text', 'view_look') if protocol[k] != expected[k]})
        if protocol['prop_shift'] != list(expected['prop_shift']):
            deviations['prop_shift'] = protocol['prop_shift']
        if sorted(part for level in levels for part in level.split('+')) != ['L1', 'L3']:
            deviations['levels'] = list(levels)
        protocol['deviations'] = deviations
        for k, v in deviations.items():
            print(f'NOTICE --protocol v5_ready_start with {k} = {v!r}: not the training episodes\' condition', flush=True)
    if multi:
        output = (args.output or REPO/'evaluation/runners/task_data/b6'/f'{datetime.now():%Y%m%d_%H%M%S}_{"v5policy" if v5 else "policy"}'
                  f'_seeds{seeds[0]}x{len(seeds)}').resolve()
    else:
        output = (args.output or REPO/'evaluation/runners/task_data/b6'/f'{datetime.now():%Y%m%d_%H%M%S}_{"v5policy" if v5 else "policy"}'
                  f'{args.seed}').resolve()
    if len(str(output/'policy.sock').encode()) > 107:  # AF_UNIX path limit
        p.error(f'{output}: run directory path too long for the policy socket; choose a shorter --output')
    if args.dry_run:
        if multi:
            for index, seed in enumerate(seeds):
                dry_run(args, levels, dict(protocol, seed_split=seed_split(seed)) if v5 else protocol, seed=seed,
                        extra=dict(multi_episode=dict(index=index, episodes=len(seeds), output=str(output/f's{seed}'))))
        else:
            dry_run(args, levels, protocol)
        return
    import importlib
    for module in ('gear_sonic.utils.teleop.zmq.zmq_planner_sender', 'humanoid_newton.collect.recorder',
                   'humanoid_newton.env.registry', 'humanoid_newton.env.task_env', 'humanoid_newton.expert.grasp',
                   'humanoid_newton.rendering.episode_render', 'humanoid_newton.tasks.b6', 'rigid_live_cameras'):
        importlib.import_module(module)  # every module the run uses, before its directory exists
    from policy_client import PolicyClient

    looks, protocol['view_look_record'] = view_looks(args.view_look)
    if multi:
        run_seeds(args, levels, protocol, v5, seeds, output, looks)
        return
    run = EpisodeRun(args, levels, protocol, output, args.seed, looks)
    report = run.report
    real = dataset_rows(args.dataset_init, max(1, args.dataset_history)) if args.dataset_init is not None else None
    replay = dataset_rows(args.replay_episode, 100000) if args.replay_episode is not None else None
    report['replay_episode'] = args.replay_episode
    try:
        handover = int(round(args.replay_until_s*FPS)) if (replay is not None and args.replay_until_s is not None) else None
        report['replay_until_s'] = args.replay_until_s
        if replay is None or handover is not None:
            run.policy = PolicyClient(output, policy=args.policy, task=args.task_text)  # loads before SONIC starts
            check_policy(run.policy, args, v5, report)
        run.walls['policy_loaded'] = time.monotonic()
        run.env = setup_env(args, v5, protocol, output, report)
        run.walls['setup'] = time.monotonic()
        enc = patch_env(run.env, args, report)
        run.play(run.env, run.policy, real=real, replay=replay, enc=enc, handover=handover)
    except BaseException as error:
        report['stop_reason'] = f'error: {type(error).__name__}: {error}'
        raise
    finally:
        run.finish(close_env=True, close_policy=True)


if __name__ == '__main__':
    main()
