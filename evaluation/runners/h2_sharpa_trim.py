"""Cropped-v2 training copies of the H2 + Sharpa a18 (pour water) and a17 (unscrew bottle cap) expert datasets.

Why: GR00T N1.7 stays at 0 % on a17/a18 and stalls where the experts pause (a17: the ~5 s standing after
the initialization, the holds near the cap; a18: the 0.3 s pre-grasp pause 77 mm out and 26 mm high). Its recipe
predicts 16 rows (0.53 s) without history, so a pause longer than that is labelled "hold" from inputs that do not
change. The trim removes those waits from the training data, ported to the H2 75-dim state. Rules, applied in this order:

0. The first INIT_FRAMES (3.1 s: SONIC initialization, stand, return) are kept; the evaluator replays them. Only
   still frames (STILL: smoothed wrist, arm/head, leg/waist, finger and pelvis speeds) can be removed by any rule.
1. ``pause``: >= 1 s over which the measured state (31 body joints, 44 Sharpa joints, pelvis, both wrists, the two
   objects) stays within PAUSE, the task state (water volumes and tilt / cap turns and height) and the arm-takeover
   flags do not change. Removed by thinning (B6 v2): from the last kept frame keep the farthest frame of the pause that
   matches it within SEAM (measured state, commanded targets, task state), drop those between, repeat. A pause yielding
   less than 0.3 s is left.
2. ``a20``: >= 0.4 s plateaus over which the state AND the commanded targets stay within A20, outside the pauses;
   the A20 maximize-cut (both ends keep 0-6 frames together), kept only if the two frames it actually joins match
   within 0.8 of A20.
3. ``pregrasp``: the same plateaus down to 4 frames (0.13 s), in the 2 s before each hand's first closing (a18 right hand on the
   handle; a17 left fist on the bottle, right fingers on the cap).

Every numeric column, sidecar row and video frame follows one keep mask; nothing is interpolated. The training clock is
rebuilt (frame_index, timestamp = k / 30, index); the sidecar keeps its native clocks (sim_time_s and record_index jump
at a cut). The expert's arm takeovers (first non-zero LowCmd feed-forward of that arm) are re-timed on the trimmed
clock: their medians replace the evaluator's ENGAGE constants (h2_sharpa_cropped_eval.py).

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/h2_sharpa_trim.py plan --task pour
    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/h2_sharpa_trim.py trim --task bottle --workers 8

Thresholds are the A20 / B6 values; the Sharpa joints are radians, so the INSPIRE finger fractions (0.02 / 0.01) are
scaled by ~1.5 rad of travel (0.03 / 0.015 rad). Handoff: docs/h2_cropped_data_handoff.md. Prototype; production
never imports debug/.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from humanoid_newton.collect.lerobot_export import ExportError, episode_stats, probe_video, video_info  # noqa: E402

VERSION = 'cropped-v2'
FPS = 30
INIT_FRAMES = 93  # 3.1 s: SONIC initialization ends at 3.07-3.08 s in every episode
SIM_PATH = 'sim/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'
ARM_DDS = {'left': list(range(15, 22)), 'right': list(range(22, 29))}
# hf_source / hf_target: the HF names at build time, stamped into meta/trim.json as provenance. With one
# dataset per task the targets are humanoid-benchmark/a18-pour-water,
# a17-unscrew-bottle and a14-screw-bulb (root, same commits); the a14 source is a14-screw-bulb/v2/; the a18 / a17 v1
# sources were deleted from HF (their local copies are each task's `source`).
TASKS = {
    'pour': dict(
        short='a18', source=ROOT / 'data/h2_pour_water/h2_pour_water_r1/lerobot',
        output=ROOT / 'data/h2_pour_water/h2_pour_water_r1/lerobot_cropped_v2',
        hf_source='humanoid-benchmark/a18-pour-water-expert-v1',
        hf_source_revision='8e956a102c84f991d2745a8cc66155c9991b742d',
        hf_target='humanoid-benchmark/a18-pour-water-expert-cropped-v2',
        # cup_ml, spill_ml, source_ml (mL), pouring (flag), tilt_deg: water flows during the tilted hold
        task_state=[1.0, 0.5, 1.0, 0.5, 1.0],
        arms=('right',), evaluator_engage={'right': 4.23},
        grasps=(dict(side='right', label='close'),)),
    'bottle': dict(
        short='a17', source=ROOT / 'data/h2_unscrew_bottle_cap/h2_unscrew_bottle_cap_r1/lerobot',
        output=ROOT / 'data/h2_unscrew_bottle_cap/h2_unscrew_bottle_cap_r1/lerobot_cropped_v2',
        hf_source='humanoid-benchmark/a17-unscrew-bottle-expert-v1',
        hf_source_revision='407e6e20db2debc9b77fc2813e3445f549d51a33',
        hf_target='humanoid-benchmark/a17-unscrew-bottle-expert-cropped-v2',
        # turns, engaged (flag), removed (flag), cap_height_m: the cap turns while the fingers stroke
        task_state=[0.005, 0.5, 0.5, 0.002],
        arms=('left', 'right'), evaluator_engage={'left': 9.22, 'right': 15.10},
        grasps=(dict(side='left', phase='grasp_bottle'), dict(side='right', phase='grip_cap'))),
    # a14: the v2 export with the SONIC planner command (action.planner, annotation.
    # locomotion_source; docs/a14_training_guide_v2.md 2.2). The cropped-v2 rules plus the planner guard: no frame of
    # a planner session (walks, turns in place, corrective steps, the stop) or flagged walking is removed, and a seam
    # joins two frames with the same planner command, so every session and its command rows stay as in v2.
    'bulb': dict(
        short='a14', version='cropped-v3', planner=True,
        source=ROOT / 'data/h2_screw_bulb_handover_new/h2_screw_bulb_handover_r2/lerobot_v2',
        output=ROOT / 'data/h2_screw_bulb_handover_new/h2_screw_bulb_handover_r2/lerobot_cropped_v3',
        hf_source='humanoid-benchmark/a14-unscrew-bulb-expert-v2',
        hf_source_revision='8411a6dac45d0097d6068a60307de0c2e3b621a7',
        hf_target='humanoid-benchmark/a14-screw-bulb-expert-cropped-v3',
        # turns, engaged (flag), lit (flag): the bulb turns while the right fingers stroke
        task_state=[0.005, 0.5, 0.5],
        arms=('left', 'right'), evaluator_engage={'left': 5.54, 'right': 40.78},
        grasps=(dict(side='left', label='lfive_close'), dict(side='right', label='socket_close'))),
    # a15: the offline hammer-and-nail collection (h2_sharpa_collect.py, profile h2_hammer_nail_r1,
    # 150 episodes) in the a17 format. No SONIC initialization to replay: the offline session's 1.0 s supported settle
    # before the first command is an ordinary wait (init 0), so no whole-body still over 1 s is left (expert-demo rule).
    # Published at the root of humanoid-benchmark/a15-hitting-nail.
    'hammer': dict(
        short='a15', init_frames=0,
        source=ROOT / 'data/h2_hammer_nail/h2_hammer_nail_r1/lerobot',
        output=ROOT / 'data/h2_hammer_nail/h2_hammer_nail_r1/lerobot_cropped_v2',
        hf_source='local data/h2_hammer_nail/h2_hammer_nail_r1/lerobot (not published)',
        hf_source_revision='export_check.json',
        hf_target='humanoid-benchmark/a15-hitting-nail',
        # nail_head_m, nail_driven_m (m), nail_done (flag): the nail moves only under a blow
        task_state=[0.0005, 0.0005, 0.5],
        arms=('right',), evaluator_engage={'right': None},
        grasps=(dict(side='right', label='close'),)),
    # a16: the offline screwdriver collection (h2_sharpa_collect.py, 150 episodes) in the a17 format,
    # as a15: no SONIC initialization (init 0). Profile h2_screwdriver_screw_r3 (robust expert) and the a19
    # chain: this cropped v1 -> h2_sharpa_trim_idle.py (3 frames) cropped-v2 -> h2_sharpa_trim_a29.py cropped-v3.
    'screwdriver': dict(
        short='a16', init_frames=0,
        source=ROOT / 'data/h2_screwdriver_screw/h2_screwdriver_screw_r3/lerobot',
        output=ROOT / 'data/h2_screwdriver_screw/h2_screwdriver_screw_r3/lerobot_cropped_v1',
        hf_source='local data/h2_screwdriver_screw/h2_screwdriver_screw_r3/lerobot (not published)',
        hf_source_revision='export_check.json',
        hf_target='humanoid-benchmark/a16-drive-screw',
        # screw_head_m, screw_driven_m (m), screw_done (flag): the screw moves only under a stroke
        task_state=[0.0005, 0.0005, 0.5],
        arms=('right',), evaluator_engage={'right': None},
        grasps=(dict(side='right', label='close'),)),
    # a19: the offline seal-cap collection (h2_sharpa_collect.py, profile h2_seal_bottle_cap_r1,
    # 150 episodes, table-assisted regrasp) in the a17 format; no SONIC initialization (init 0) as a15. A second pass
    # (evaluation/runners/task_data/h2_seal_bottle_cap/tools/a19_idle_trim.py) then leaves no still stretch over 6 frames.
    'seal': dict(
        short='a19', init_frames=0,
        source=ROOT / 'data/h2_seal_bottle_cap/h2_seal_bottle_cap_r1/lerobot',
        output=ROOT / 'data/h2_seal_bottle_cap/h2_seal_bottle_cap_r1/lerobot_cropped_v1',
        hf_source='local data/h2_seal_bottle_cap/h2_seal_bottle_cap_r1/lerobot (not published)',
        hf_source_revision='export_check.json',
        hf_target='humanoid-benchmark/a19-screw-bottle',
        # turns, engaged (flag), lit (flag: at the seat), cap_height_m: the cap turns while the fingers stroke
        task_state=[0.005, 0.5, 0.5, 0.002],
        arms=('left', 'right'), evaluator_engage={'left': None, 'right': None},
        grasps=(dict(side='left', phase='grasp_bottle'), dict(side='right', phase='pick_cap'))),
}
# a14: the largest change of any action.planner dimension a seam may join (the flags are 0 / 1, idle rows are exactly
# [0, 0, 1, 0, 1, 0, 0]); removable frames are outside every session anyway.
PLANNER_SEAM = 0.05
# The a14 v2 export (h2_a14_planner_export.stats) computed this int column's statistics as floats (min 0.0, max 3.0)
FLOAT_STATS = ('annotation.locomotion_source',)

# Range limits (A20 per-component convention: positions per axis, quaternions per component). `obj` is a resting
# object; `held` the same object once it left its start pose (it moves with the hand).
A20 = dict(body=0.06, hands=0.03, base_xyz=0.009, base_quat=0.008, wrist=0.008, body_target=0.17, hand_target=0.002,
           walk=0.5, obj_xyz=0.001, obj_quat=0.004, held_xyz=0.008, held_quat=0.016)
PAUSE = dict(body=0.12, hands=0.03, base_xyz=0.02, base_quat=0.035, wrist=0.02,
             obj_xyz=0.002, obj_quat=0.004, held_xyz=0.03, held_quat=0.06)
SEAM = dict(body=0.04, hands=0.015, base_xyz=0.005, base_quat=0.004, wrist=0.01, body_target=0.17, hand_target=0.002,
            walk=0.5, obj_xyz=0.002, obj_quat=0.004, held_xyz=0.01, held_quat=0.02)
# A frame may be removed only while the robot is still (3-frame mean of the per-frame speeds). The B6 / A20 ranges alone
# admit a 2-3 cm move inside a 1 s window: a17's last 3 cm descent onto the cap (37-46 mm/s) was thinned to 3x speed
# before this cap was added. Head joints count with the arms: a head turn moves the head camera.
STILL = dict(wrist_m_s=0.015, arm_head_rad_s=0.15, leg_waist_rad_s=0.15, fingers_rad_s=0.15, pelvis_m_s=0.02)
MIN_PAUSE_S, MIN_PAUSE_CUT_S = 1.0, 0.3
# a18's pre-grasp pause (6.3-6.6 s, 77 mm out, 26 mm high) is still for only 4-6 frames under STILL
MIN_PLATEAU_S, MIN_PREGRASP_FRAMES, PREGRASP_WINDOW_S, KEEP_S = 0.4, 4, 2.0, 0.2
MAX_SEAM_FRACTION = 0.8
HELD_MOVE_M, HELD_MOVE_Q = 0.003, 0.01
VIDEO_OPTIONS = {'preset': 'veryfast', 'crf': '18'}  # as the A20 / B6 trims


def array(table: pa.Table, key: str) -> np.ndarray:
    """A parquet column as (n,) or (n, width) numpy (fixed-size lists flattened, nested ones to (n, -1))."""
    column = table[key].combine_chunks()
    n = len(column)
    if pa.types.is_list(column.type) or pa.types.is_fixed_size_list(column.type):
        values = column
        while pa.types.is_list(values.type) or pa.types.is_fixed_size_list(values.type):
            values = values.flatten()
        return values.to_numpy(zero_copy_only=False).reshape(n, -1)
    return column.to_numpy(zero_copy_only=False)


def held_mask(xyz: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """From the first frame the object left its start pose on: it moves with the hand (looser limits)."""
    moved = (np.abs(xyz - xyz[0]).max(1) > HELD_MOVE_M) | (np.abs(quat - quat[0]).max(1) > HELD_MOVE_Q)
    held = np.zeros(len(xyz), bool)
    if moved.any():
        held[int(np.argmax(moved)):] = True
    return held


def load_episode(root: Path, info: dict, index: int, task: dict) -> dict:
    ctx = dict(episode_index=index, episode_chunk=index // info['chunks_size'])
    columns = ['observation.state', 'observation.eef_state', 'observation.object_state', 'observation.task_state',
               'action.body_target', 'action.hands', 'action.locomotion', 'annotation.phase']
    if task.get('planner'):
        columns += ['action.planner', 'annotation.locomotion_source']
    table = pq.read_table(root / info['data_path'].format(**ctx), columns=columns)
    sidecar = pq.read_table(root / SIM_PATH.format(**ctx), columns=['joint_q', 'lowcmd_applied', 'skill_status'])
    state, eef, obj = (array(table, k).astype(float) for k in
                       ('observation.state', 'observation.eef_state', 'observation.object_state'))
    joint_q = array(sidecar, 'joint_q').astype(float)
    tau = array(sidecar, 'lowcmd_applied').reshape(len(joint_q), 31, 5)[:, :, 4]
    takeover = {side: np.abs(tau[:, ARM_DDS[side]]).max(1) > 1e-9 for side in task['arms']}
    objects = []
    for k in (0, 7):
        xyz, quat = obj[:, k:k + 3], obj[:, k + 3:k + 7]
        objects.append((xyz, quat, held_mask(xyz, quat)))
    walk = array(table, 'action.locomotion')[:, :1].astype(float)
    ep = dict(
        n=len(state), body=state[:, :31], hands=state[:, 31:75], base_xyz=joint_q[:, :3], base_quat=joint_q[:, 3:7],
        wrist=eef[:, [0, 1, 2, 22, 23, 24]], body_target=array(table, 'action.body_target').astype(float),
        hand_target=array(table, 'action.hands').astype(float), walk=walk,
        objects=objects, task_state=array(table, 'observation.task_state').astype(float),
        takeover=np.column_stack([takeover[s] for s in task['arms']]).astype(float),
        takeover_frame={s: int(np.argmax(v)) if v.any() else None for s, v in takeover.items()},
        phase=array(table, 'annotation.phase').astype(int).ravel(),
        skills=[json.loads(x) for x in sidecar['skill_status'].to_pylist()])
    if task.get('planner'):
        planner = array(table, 'action.planner').astype(float)
        source = array(table, 'annotation.locomotion_source').ravel()
        # never removed: a planner session (walk, turn in place, corrective step, stop) or a flagged walking frame
        ep.update(planner=planner, locked=(planner[:, 0] > .5) | (source != 0) | (walk[:, 0] > .5))
    return ep


def scaled(ep: dict, limits: dict, task: dict, targets: bool) -> np.ndarray:
    """Every signal divided by its limit; two frames match when every column differs by <= 1, a window is still
    when every column's range is <= 1. The task state and the arm-takeover flags are always included."""
    keys = ['body', 'hands', 'base_xyz', 'base_quat', 'wrist'] + (['body_target', 'hand_target', 'walk'] if targets else [])
    parts = [ep[k] / limits[k] for k in keys]
    if targets and 'planner' in ep:
        parts.append(ep['planner'] / PLANNER_SEAM)
    for xyz, quat, held in ep['objects']:
        parts.append(xyz / np.where(held, limits['held_xyz'], limits['obj_xyz'])[:, None])
        parts.append(quat / np.where(held, limits['held_quat'], limits['obj_quat'])[:, None])
    parts += [ep['task_state'] / np.asarray(task['task_state']), ep['takeover'] / 0.5]
    out = np.column_stack(parts)
    if not np.isfinite(out).all():
        raise ExportError('non-finite signal')
    return out


def still_mask(ep: dict) -> np.ndarray:
    """Frames whose smoothed speeds are all within STILL."""
    def speed(x):
        return np.r_[np.zeros((1,) + x.shape[1:]), np.diff(x, axis=0)] * FPS

    def smooth(x):
        return np.convolve(x, np.ones(3) / 3, 'same')
    wrist = np.maximum(np.linalg.norm(speed(ep['wrist'][:, :3]), axis=1), np.linalg.norm(speed(ep['wrist'][:, 3:]), axis=1))
    checks = ((wrist, STILL['wrist_m_s']), (np.abs(speed(ep['body'][:, 15:31])).max(1), STILL['arm_head_rad_s']),
              (np.abs(speed(ep['body'][:, :15])).max(1), STILL['leg_waist_rad_s']),
              (np.abs(speed(ep['hands'])).max(1), STILL['fingers_rad_s']),
              (np.linalg.norm(speed(ep['base_xyz']), axis=1), STILL['pelvis_m_s']))
    still = np.logical_and.reduce([smooth(v) <= limit for v, limit in checks])
    return still & ~ep['locked'] if 'locked' in ep else still


def windows(sc: np.ndarray, minimum: int, lo: int, hi: int | None = None,
            still: np.ndarray | None = None) -> list[tuple[int, int]]:
    """Greedy maximal still windows [a, b) inside [lo, hi): from each still start the longest run of still frames
    whose every column stays within range 1; windows shorter than `minimum` are skipped one frame at a time."""
    hi = len(sc) if hi is None else hi
    still = np.ones(len(sc), bool) if still is None else still
    out, i = [], lo
    while i <= hi - minimum:
        if not still[i]:
            i += 1
            continue
        low = high = sc[i]
        j = i + 1
        while j < hi and still[j]:
            lo2, hi2 = np.minimum(low, sc[j]), np.maximum(high, sc[j])
            if np.max(hi2 - lo2) > 1:
                break
            low, high, j = lo2, hi2, j + 1
        if j - i >= minimum:
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def thin(seam: np.ndarray, start: int, stop: int) -> list[list]:
    """B6 v2 thinning from kept frame `start` to frame `stop` (kept): repeatedly jump to the farthest frame that
    matches the current one within SEAM. Returns the removed runs [a, b, seam_fraction]."""
    c, removed = start, []
    while c < stop:
        cand = np.arange(c + 1, stop + 1)
        ok = np.flatnonzero(np.max(np.abs(seam[cand] - seam[c]), axis=1) <= 1)
        m = int(cand[ok[-1]]) if len(ok) else c + 1
        if m > c + 1:
            removed.append([c + 1, m, round(float(np.max(np.abs(seam[m] - seam[c]))), 3)])
        c = m
    return removed


def closing_frames(ep: dict, task: dict, phases: list[str]) -> list[tuple[str, int]]:
    """Each hand's first closing on its object: the first running `fingers` skill with the label / in the phase."""
    out = []
    for grasp in task['grasps']:
        for k, s in enumerate(ep['skills']):
            if s.get('name') != 'fingers' or s.get('state') != 'running':
                continue
            if ('label' in grasp and s.get('label') == grasp['label']) or (
                    'phase' in grasp and phases[ep['phase'][k]] == grasp['phase']):
                out.append((grasp['side'], k))
                break
        else:
            raise ExportError(f'no closing for {grasp}')
    return out


def best_plateau_cut(a20: np.ndarray, keep: np.ndarray, a: int, b: int) -> tuple | None:
    """The A20 maximize-cut of plateau [a, b): both ends keep 0..KEEP_S frames together; the two frames actually
    joined (the last kept before, the first kept after, given earlier cuts) within MAX_SEAM_FRACTION."""
    retained = round(KEEP_S * FPS)
    best = None
    for left in range(retained + 1):
        for right in range(retained + 1 - left):
            s, e = a + left, b - right
            if e <= s or s < 1 or e >= len(keep):
                continue
            before = np.flatnonzero(keep[:s])
            after = np.flatnonzero(keep[e:])
            if not len(before) or not len(after):
                continue
            p, q = int(before[-1]), int(after[0]) + e
            seam = float(np.max(np.abs(a20[q] - a20[p])))
            candidate = (e - s, e, -seam, s)
            if seam <= MAX_SEAM_FRACTION and (best is None or candidate > best):
                best = candidate
    return best


def plan_episode(ep: dict, task: dict, phases: list[str]) -> tuple[np.ndarray, list[dict], list[dict]]:
    """The keep mask and the cut list of one episode (rules 0-3 of the module docstring)."""
    n = ep['n']
    pause_sc, seam_sc = scaled(ep, PAUSE, task, False), scaled(ep, SEAM, task, True)
    a20_sc = scaled(ep, A20, task, True)
    still = still_mask(ep)
    names = [phases[p] for p in ep['phase']]
    keep = np.ones(n, bool)
    cuts, uncut, protected = [], [], []

    def describe(rule, a, b, **extra):
        return dict(rule=rule, removed=[int(a), int(b)], frames=int(b - a), phases=list(dict.fromkeys(names[a:b])),
                    **extra)

    # 1. pauses (thinned)
    last_stop = -1
    init = task.get('init_frames', INIT_FRAMES)
    for i, j in windows(pause_sc, round(MIN_PAUSE_S * FPS), init, still=still):
        start = i if i == last_stop else i - 1  # a touching earlier pause ended on kept frame i
        stop = min(j, n - 1)
        removed = thin(seam_sc, start, stop)
        if sum(b - a for a, b, _ in removed) >= round(MIN_PAUSE_CUT_S * FPS):
            for a, b, seam in removed:
                keep[a:b] = False
                cuts.append(describe('pause', a, b, source_pause=[i, j], seam_fraction=seam))
            protected.append((i, j))
            last_stop = stop
        else:
            uncut.append(dict(rule='pause_uncut', source_pause=[i, j], pause_s=round((j - i) / FPS, 3),
                              phases=list(dict.fromkeys(names[i:j]))))

    def overlaps(a, b):
        return any(a <= q and p - 1 <= b for p, q in protected)

    def plateau_cuts(rule, minimum, lo, hi, **extra):
        for a, b in windows(a20_sc, minimum, lo, hi, still=still):
            if overlaps(a, b) or not keep[a:b].all():
                continue
            best = best_plateau_cut(a20_sc, keep, a, b)
            if best is None:
                continue
            _, e, seam, s = best
            keep[s:e] = False
            cuts.append(describe(rule, s, e, plateau=[a, b], seam_fraction=round(-seam, 3), **extra))

    # 2. A20 plateaus over the whole episode after the initialization
    plateau_cuts('a20', round(MIN_PLATEAU_S * FPS), init, n)
    # 3. short plateaus right before each first closing
    for side, close in closing_frames(ep, task, phases):
        lo = max(init, close - round(PREGRASP_WINDOW_S * FPS))
        plateau_cuts('pregrasp', MIN_PREGRASP_FRAMES, lo, close, hand=side, closing_frame=close)
    cuts.sort(key=lambda c: c['removed'][0])
    return keep, cuts, uncut


def engage_times(ep: dict, keep: np.ndarray) -> dict:
    """Each arm's takeover (first frame with feed-forward) on the source and the trimmed clock."""
    out = {}
    for side, frame in ep['takeover_frame'].items():
        if frame is None:
            continue
        if not keep[frame]:
            raise ExportError(f'the {side} takeover frame {frame} was removed')
        out[side] = dict(source_frame=frame, source_s=round(frame / FPS, 4), trimmed_frame=int(keep[:frame].sum()),
                         trimmed_s=round(float(keep[:frame].sum()) / FPS, 4))
    return out


def plan_dataset(task_name: str, source: Path | None = None) -> dict:
    task = TASKS[task_name]
    root = Path(source or task['source'])
    info = json.loads((root / 'meta/info.json').read_text())
    sims = [json.loads(line) for line in (root / 'meta/sim_episodes.jsonl').read_text().splitlines()]
    phases = list(sims[0]['phase_counts'])
    episodes = []
    for index in range(info['total_episodes']):
        ep = load_episode(root, info, index, task)
        keep, cuts, uncut = plan_episode(ep, task, phases)
        removed_by_phase = {}
        for k in np.flatnonzero(~keep):
            name = phases[ep['phase'][k]]
            removed_by_phase[name] = removed_by_phase.get(name, 0) + 1
        episodes.append(dict(episode_index=index, seed=sims[index].get('seed'), source_frames=ep['n'],
                             training_frames=int(keep.sum()), removed_frames=int((~keep).sum()),
                             removed_by_phase=removed_by_phase, engage=engage_times(ep, keep), cuts=cuts,
                             uncut_pauses=uncut, keep=keep))
    return dict(task=task_name, root=root, info=info, sims=sims, phases=phases, episodes=episodes)


def summarize(plan: dict) -> dict:
    task = TASKS[plan['task']]
    eps = plan['episodes']
    source = sum(e['source_frames'] for e in eps)
    removed = sum(e['removed_frames'] for e in eps)
    by_rule, by_phase = {}, {}
    for e in eps:
        for c in e['cuts']:
            by_rule[c['rule']] = by_rule.get(c['rule'], 0) + c['frames']
        for k, v in e['removed_by_phase'].items():
            by_phase[k] = by_phase.get(k, 0) + v
    per_ep = np.array([e['removed_frames'] for e in eps]) / FPS
    engage = {}
    for side in task['arms']:
        t = np.array([e['engage'][side]['trimmed_s'] for e in eps if side in e['engage']])
        s = np.array([e['engage'][side]['source_s'] for e in eps if side in e['engage']])
        if not len(t):
            continue  # no feed-forward takeover recorded for this arm (a15 offline)
        engage[side] = dict(trimmed_median_s=round(float(np.median(t)), 2), trimmed_range_s=[round(float(t.min()), 2), round(float(t.max()), 2)],
                            source_median_s=round(float(np.median(s)), 2), source_range_s=[round(float(s.min()), 2), round(float(s.max()), 2)],
                            evaluator_source_constant_s=task['evaluator_engage'][side])
    pregrasp = [c for e in eps for c in e['cuts'] if c['rule'] == 'pregrasp']
    return dict(episodes=len(eps), source_frames=source, training_frames=source - removed, removed_frames=removed,
                removed_pct=round(100 * removed / source, 2),
                removed_s_per_episode=dict(min=round(float(per_ep.min()), 2), median=round(float(np.median(per_ep)), 2),
                                           max=round(float(per_ep.max()), 2)),
                removed_frames_by_rule=by_rule, removed_s_per_episode_by_phase={k: round(v / len(eps) / FPS, 2) for k, v in by_phase.items()},
                cuts=sum(len(e['cuts']) for e in eps), uncut_pauses=sum(len(e['uncut_pauses']) for e in eps),
                pregrasp_cuts=dict(count=len(pregrasp), episodes=len({id(e) for e in eps for c in e['cuts'] if c['rule'] == 'pregrasp'}),
                                   frames_median=float(np.median([c['frames'] for c in pregrasp])) if pregrasp else 0),
                engage=engage)


def rules(task_name: str | None = None) -> dict:
    task = TASKS.get(task_name, {})
    extra = dict(planner_guard=dict(
        locked='planner_active > 0.5 or locomotion_source != 0 or action.locomotion walking > 0.5: never removed',
        seam_max_planner_change=PLANNER_SEAM)) if task.get('planner') else {}
    return dict(version=task.get('version', VERSION), fps=FPS, init_frames_kept=task.get('init_frames', INIT_FRAMES), still_speed_limits=STILL, pause_limits=PAUSE,
                seam_limits=SEAM,
                a20_limits=A20, min_pause_s=MIN_PAUSE_S, min_pause_cut_s=MIN_PAUSE_CUT_S, min_plateau_s=MIN_PLATEAU_S,
                min_pregrasp_frames=MIN_PREGRASP_FRAMES, pregrasp_window_s=PREGRASP_WINDOW_S, plateau_keep_s=KEEP_S,
                max_seam_fraction=MAX_SEAM_FRACTION, held_move=[HELD_MOVE_M, HELD_MOVE_Q],
                video=dict(encoder='humanoid_newton.rendering.episode_render.VideoWriter (h264 yuv420p faststart)',
                           options=VIDEO_OPTIONS, threads=1),
                range_convention='source frame [start, end) of the original LeRobot episode, zero-based',
                **extra)


# -- export -------------------------------------------------------------------------------------------------------------
def faststart(path: Path) -> bool:
    """moov before mdat (the top-level atoms of the mp4)."""
    data = path.read_bytes()[:1 << 20]
    moov, mdat = data.find(b'moov'), data.find(b'mdat')
    return moov != -1 and (mdat == -1 or moov < mdat)


def check_video(path: Path, frames: int, size: tuple, fps: int) -> dict:
    probe = probe_video(path)
    ok = (probe['frames'] == frames and probe['codec'] == 'h264' and probe['pix_fmt'] == 'yuv420p'
          and (probe['width'], probe['height']) == tuple(size) and probe['fps'] == fps and not probe['has_audio']
          and all(abs(float(p * probe['time_base']) - k / fps) < 1e-6 for k, p in enumerate(probe['pts']))
          and faststart(path))
    if not ok:
        raise ExportError(f'{path}: {dict((k, v) for k, v in probe.items() if k != "pts")} for {frames} frames')
    return dict(frames=frames)


def select_video(source: Path, target: Path, keep: np.ndarray, size: tuple, fps: int) -> str:
    """The keep mask applied to one video: copied when nothing is cut, else decoded and re-encoded frame by frame
    with the shared VideoWriter (PTS k / fps)."""
    import av
    from humanoid_newton.rendering.episode_render import VideoWriter
    target.parent.mkdir(parents=True, exist_ok=True)
    if keep.all():
        shutil.copyfile(source, target)
        check_video(target, len(keep), size, fps)
        return 'copied'
    writer = VideoWriter(target, size, fps)
    writer.stream.codec_context.thread_count = 1
    writer.stream.options = dict(VIDEO_OPTIONS)
    seen = 0
    try:
        with av.open(str(source)) as reader:
            stream = reader.streams.video[0]
            stream.codec_context.thread_count = 1
            for frame in reader.decode(stream):
                if (seen == len(keep) or (frame.width, frame.height) != tuple(size) or frame.pts is None
                        or abs(float(frame.pts * frame.time_base) - seen / fps) > 1e-6):
                    raise ExportError(f'{source}: unexpected source frame {seen}')
                if keep[seen]:
                    writer.write(frame.to_ndarray(format='rgb24'))
                seen += 1
        if seen != len(keep):
            raise ExportError(f'{source}: decoded {seen} frames, expected {len(keep)}')
        writer.close()
    except BaseException:
        writer.abort()
        raise
    check_video(target, int(keep.sum()), size, fps)
    return 'transcoded'


def stats_columns(table: pa.Table, features: dict) -> dict:
    """The columns episode_stats sees in the H2 exporter (h2_sharpa_dataset_export.export_run): every non-video feature
    but the tactile maps, multi-dimensional ones as float64 (n, -1), scalars as stored (ints stay ints). The exporter
    computed float statistics before the float32 cast, so float values differ from its numbers by ~1e-9."""
    n = table.num_rows
    out = {}
    for key, feature in features.items():
        if feature['dtype'] == 'video' or key == 'observation.tactile':
            continue
        values = array(table, key)
        if key in FLOAT_STATS:
            values = values.astype(float)
        if list(feature['shape']) != [1]:
            out[key] = values.astype(float).reshape(n, -1)
        elif values.dtype.kind == 'f':
            out[key] = values.astype(float)
        else:
            out[key] = values
    out['timestamp'] = np.arange(n) / FPS  # the exporter's float64 clock
    return out


def write_jsonl(path: Path, rows: list) -> None:
    path.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def trim_dataset(task_name: str, workers: int = 8, output: Path | None = None, source: Path | None = None) -> dict:
    task = TASKS[task_name]
    output = Path(output or task['output']).resolve()
    plan = plan_dataset(task_name, source)
    source, info, sims = plan['root'].resolve(), plan['info'], plan['sims']
    if output.exists() or output.is_relative_to(source):
        raise ExportError(f'choose a new output directory outside the source dataset: {output}')
    info_bytes = (source / 'meta/info.json').read_bytes()
    features = info['features']
    if info['codebase_version'] != 'v2.1' or info['fps'] != FPS or features['observation.state']['shape'] != [75]:
        raise ExportError('expected the 30 Hz H2 + Sharpa LeRobot v2.1 export (state75)')
    videos = {key: (f['info']['video.width'], f['info']['video.height']) for key, f in features.items()
              if f['dtype'] == 'video'}
    episodes = [json.loads(line) for line in (source / 'meta/episodes.jsonl').read_text().splitlines()]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f'.{output.name}-', dir=output.parent) as temp:
        dst = Path(temp) / 'dataset'
        meta = dst / 'meta'
        meta.mkdir(parents=True)
        for name in ('tasks.jsonl', 'modality.json'):
            shutil.copyfile(source / 'meta' / name, meta / name)
        stats_rows, offset, jobs = [], 0, []
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for row, ep_meta, sim in zip(plan['episodes'], episodes, sims, strict=True):
                index, keep = row['episode_index'], row['keep']
                ctx = dict(episode_index=index, episode_chunk=index // info['chunks_size'])
                data_path, sim_path = info['data_path'].format(**ctx), SIM_PATH.format(**ctx)
                table, sidecar = pq.read_table(source / data_path), pq.read_table(source / sim_path)
                n0 = table.num_rows
                if n0 != row['source_frames'] or sidecar.num_rows != n0 or ep_meta['length'] != n0 or sim['length'] != n0:
                    raise ExportError(f'episode {index}: inconsistent source lengths')
                if not (np.array_equal(array(table, 'frame_index'), np.arange(n0))
                        and np.array_equal(array(table, 'timestamp'), (np.arange(n0) / FPS).astype(np.float32))):
                    raise ExportError(f'episode {index}: unexpected source clock')
                kept = np.flatnonzero(keep)
                n = len(kept)
                out = table.take(pa.array(kept))
                for key, values in (('frame_index', np.arange(n, dtype=np.int64)),
                                    ('timestamp', (np.arange(n) / FPS).astype(np.float32)),
                                    ('index', np.arange(offset, offset + n, dtype=np.int64))):
                    i = out.schema.get_field_index(key)
                    out = out.set_column(i, out.schema.field(i), pa.array(values, type=out.schema.field(i).type))
                (dst / data_path).parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(out, dst / data_path, row_group_size=1000)
                (dst / sim_path).parent.mkdir(parents=True, exist_ok=True)
                pq.write_table(sidecar.take(pa.array(kept)), dst / sim_path, row_group_size=1000)
                stats_rows.append(dict(episode_index=index, stats=episode_stats(stats_columns(out, features))))
                for key, size in videos.items():
                    rel = info['video_path'].format(video_key=key, **ctx)
                    jobs.append((index, key, pool.submit(select_video, source / rel, dst / rel, keep, size, FPS)))
                phases = array(out, 'annotation.phase').ravel()
                ep_meta['length'] = n
                sim.update(length=n, phase_counts={name: int((phases == k).sum()) for k, name in enumerate(plan['phases'])},
                           training_frame_trim=dict(version=task.get('version', VERSION), source_frames=n0, training_frames=n,
                                                    removed_frames=n0 - n, engage=row['engage'], cuts=row['cuts'],
                                                    uncut_pauses=row['uncut_pauses'],
                                                    source_dataset=f"{task['hf_source']}@{task['hf_source_revision']}"))
                sim['video_source_untrimmed'] = sim.get('video_source')
                offset += n
            sources = {}
            for count, (index, key, job) in enumerate(jobs, 1):
                sources.setdefault(index, {})[key.rsplit('.', 1)[-1]] = job.result()
                if count % 40 == 0 or count == len(jobs):
                    print(f'[trim] {task_name}: {count}/{len(jobs)} videos written and checked', flush=True)
        for sim in sims:
            sim['video_source'] = sources[sim['episode_index']]
        for key in videos:
            first = dst / info['video_path'].format(video_key=key, episode_index=0, episode_chunk=0)
            got = video_info(first)
            if got != features[key]['info']:
                raise ExportError(f'{first}: video info {got} differs from {features[key]["info"]}')
        info = dict(info, total_frames=offset)
        (meta / 'info.json').write_text(json.dumps(info, indent=4, ensure_ascii=False))
        write_jsonl(meta / 'episodes.jsonl', episodes)
        write_jsonl(meta / 'episodes_stats.jsonl', stats_rows)
        write_jsonl(meta / 'sim_episodes.jsonl', sims)
        manifest = dict(
            version=task.get('version', VERSION), task=task_name, created=datetime.now().isoformat(timespec='seconds'),
            source_dataset=task['hf_source'], source_revision=task['hf_source_revision'],
            source_info_sha256=sha256(info_bytes).hexdigest(), target_dataset=task['hf_target'],
            code='evaluation/runners/h2_sharpa_trim.py', summary=summarize(plan), rules=rules(task_name),
            episodes=[{k: v for k, v in e.items() if k != 'keep'} for e in plan['episodes']])
        (meta / 'trim.json').write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + '\n')
        dst.rename(output)
    print(f'[trim] {task_name}: {output} ({manifest["summary"]["training_frames"]} of '
          f'{manifest["summary"]["source_frames"]} frames kept)', flush=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('command', choices=('plan', 'trim'))
    p.add_argument('--task', choices=tuple(TASKS), required=True)
    p.add_argument('--workers', type=int, default=8, help='parallel CPU video encoders (trim)')
    p.add_argument('--output', type=Path, help='trim: output directory (default: the task\'s output, '
                                               'lerobot_cropped_v2 / a14 lerobot_cropped_v3)')
    p.add_argument('--plan-out', type=Path, help='plan: write the cut list as JSON')
    p.add_argument('--source', type=Path, help="the source LeRobot export (default: the task's source)")
    args = p.parse_args()
    if args.command == 'plan':
        plan = plan_dataset(args.task, args.source)
        summary = summarize(plan)
        print(json.dumps(summary, indent=1))
        if args.plan_out:
            args.plan_out.write_text(json.dumps(dict(summary=summary, rules=rules(args.task), episodes=[
                {k: v for k, v in e.items() if k != 'keep'} for e in plan['episodes']]), indent=1) + '\n')
    else:
        trim_dataset(args.task, args.workers, args.output, args.source)


if __name__ == '__main__':
    main()
