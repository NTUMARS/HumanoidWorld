"""Per recorded a9 episode, what a frame-by-frame review of the pedal press looks for, measured from the recording
(frames.jsonl: stages, the pelvis, the lid and the pedal; states.jsonl: every body's world pose at 30 Hz; result.json:
success and notices), one JSON line per episode and a summary of the run. No rendering.

- start: how long the reset measured the robot standing stable before the first frame, and the standing frames' own
  largest joint speed and pelvis displacement;
- stillness (a9_pauses.py): the start's standing, the longest whole-body pause while the robot is doing the action,
  the stillness of the hold on the pedal at the end;
- walk: its duration, its shape (the heading against the stance heading: how much further off than at the start, how
  far past it to the other side; the pelvis's largest departure from the straight way; the peak yaw rate), the stop
  against the press stance (along and across the stance heading), stop-and-go events before the press (a correction
  step reads as one), the standing time from the last step to the press;
- press: the stance it starts from (pelvis, both ankles), the left foot's peak height, the toe's landing on the pedal
  plate (bin frame), when the lid passes the opening and how long it stays, the lid and pedal at the end;
- flaws: a second press, the support (right) foot's slide while the left foot is off the floor (SONIC's one-legged
  hop, b6 tools/hopstats.py: more than 3 cm), the pelvis's peak yaw rate in the press, the bin's largest displacement
  and turn over the episode, the soles' deepest point under the floor (b6_penetration_audit's sole spheres), the
  pelvis's lowest height, how still the end is.

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/a9_metrics.py <run dir or smoke dir> [...] [--table]

A run dir is a collection (episodes/<seed>/); a smoke dir holds episode/. --table prints one compact row per episode.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]


def rotation(q):
    """3x3 rotation matrix of a quaternion (x y z w)."""
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(q).as_matrix()


def sole_spheres(path):
    """The sole spheres of the left foot in its ankle roll link frame (N x 3, m) and their radius (m)."""
    import xml.etree.ElementTree as ET
    body = next(b for b in ET.parse(path).getroot().iter('body') if b.get('name') == 'left_ankle_roll_link')
    spheres = [g for g in body.findall('geom') if g.get('type') is None and g.get('mesh') is None]
    return np.array([[float(v) for v in g.get('pos').split()] for g in spheres]), float(spheres[0].get('size'))

sys.path.insert(0, str(Path(__file__).resolve().parent))
import a9_pauses  # noqa: E402

PRESS = ('settle', 'shift', 'swing_up', 'swing_over', 'touch', 'weight_forward', 'hold')
SOLE_TOE_H = np.array([.137, 0., -.03])  # tasks/b6.py: the sole outline's toe in the ankle roll link
PLATE_Y_M, PLATE_HALF_X_M = (.115, .165), .07  # eai_pedal_bin.xml pedal_collision_box in the bin frame (pedal towards +y)
BIN_FRONT_Y_M = .135  # the bin's front wall in its frame: the plate's strip outside it is y 0.135..0.165
HOP_M, WALK_MPS, STILL_MPS = .03, .15, .05
BIN_HOME_XY = (-5.16, -1.988)  # the bin's layout place (configs/scenes/eai_room_fridge_001.json, articulated)


def _yaw(q):  # x y z w
    x, y, z, w = q
    return math.atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z))


def _config():
    import yaml
    return yaml.safe_load((REPO/'configs/tasks/a9.yaml').read_text())


def metrics(episode: Path, config: dict, spheres, radius) -> dict:
    result_path = episode/'result.json' if (episode/'result.json').exists() else episode.parent/'smoke_result.json'
    result = json.loads(result_path.read_text())
    frames = [json.loads(line) for line in (episode/'frames.jsonl').open()]
    rows = [json.loads(line) for line in (episode/'states.jsonl').open()]
    labels = json.loads((episode/'metadata.json').read_text())['body_labels']
    ix = lambda s: next(i for i, label in enumerate(labels) if label.endswith(s))  # noqa: E731
    pelvis, la, ra, bin_, pedal = ix('/g1/pelvis'), ix('left_ankle_roll_link'), ix('right_ankle_roll_link'), \
        ix('env_0/garbage_bin'), ix('garbage_bin/pedal')
    q = np.array([r['body_q'] for r in rows])
    t = np.array([r['sim_time'] for r in rows])
    stages = [r['stage'] for r in rows]
    lid = np.abs(np.degrees([f['articulation_q']['garbage_bin/physics/cover_hinge'] for f in frames]))
    pedal_deg = np.abs(np.degrees([f['articulation_q']['garbage_bin/physics/pedal_hinge'] for f in frames]))
    n = min(len(lid), len(q))
    stance, success = config['expert']['bin_stance'], config['success']
    heading = np.array([math.cos(math.radians(stance['yaw_deg'])), math.sin(math.radians(stance['yaw_deg']))])
    left = np.array([-heading[1], heading[0]])
    # notices that are no corrective motion: a level the task does not define, the press reference's IK residual, a
    # start that was not stable (its own criterion: start_stable_s)
    no_motion = ('press reference', 'not standing stable')
    notices = [note for note in (result.get('notices') or [])
               if 'is not defined by task' not in note and not note.startswith(no_motion)]
    out = dict(episode=episode.parent.name if episode.name == 'episode' else episode.name, seed=result.get('seed'),
               success=bool(result.get('success')), total_s=round(float(t[-1]), 2),
               presses=1 + sum(bool(re.match(r'press \d', note)) for note in notices), notices=len(notices))
    xy = q[:, pelvis, :2]
    speed = np.r_[0., np.linalg.norm(np.diff(xy, axis=0), axis=1)/np.maximum(np.diff(t), 1e-6)]
    first = {s: stages.index(s) for s in dict.fromkeys(stages)}
    out['ready_s'] = round(float(t[first['walk_to_bin']]), 2) if 'walk_to_bin' in first else None
    # the start: the stable standing the reset measured before the first frame (a9._ready, in the episode's
    # randomization record; None in recordings before) and the recording's own standing frames
    standing = (result.get('randomization') or {}).get('start_standing') or {}
    if not standing and (episode.parent/'expert_record.json').exists():  # a smoke keeps it in its expert record
        standing = json.loads((episode.parent/'expert_record.json').read_text()).get('ready') or {}
    out['start_stable_s'] = standing.get('stable_s') if standing.get('ready', True) else 0.
    walk0 = first.get('walk_to_bin', 0)
    if walk0 > 0:
        rates = np.abs([f['g1_debug']['body_dq'] for f in frames[:walk0] if f.get('g1_debug')])
        out['start_dq_rad_s'] = round(float(rates.max()), 3) if rates.size else None
        out['start_moved_mm'] = round(1e3*float(np.linalg.norm(xy[:walk0 + 1] - xy[0], axis=1).max()), 1)
    # where the episode stands still (a9_pauses.py: the whole-body pause, measured, nothing removed): the
    # start's standing, the longest pause while the robot is doing the action (down to about
    # 0.4 s as far as possible), the stillness of the hold on the pedal at the end (kept in full)
    stillness = a9_pauses.measure(frames, q, labels, success['lid_open_deg'])
    out['start_still_s'], out['action_pause_max_s'] = stillness['start_s'], stillness['action_pause_max_s']
    out['action_pause_at_s'] = stillness['action_pause_at_s']
    out['action_pause_stages'] = stillness['action_pause_stages']
    out['hold_still_s'] = stillness.get('hold_still_max_s')
    press0 = next((i for i, s in enumerate(stages) if s in PRESS), None)  # the first press's stream start
    if press0 is None:
        out['failed_before_press'] = True
        return out
    # the walk's shape (from its randomized pose the robot corrects towards the bin; turning
    # away from it and back is a detour): the pelvis's heading against the stance heading, how much further off it
    # gets than it started (on the start's side) and how far past the stance heading to the other side; the pelvis's
    # largest departure from the straight way between where the walk starts and where it ends (the gait's own sway
    # is in it: 4 cm walking straight ahead, 8 cm on a diagonal); the peak yaw rate (five-frame mean)
    yaw_walk = np.degrees(np.unwrap([_yaw(row) for row in q[walk0:press0 + 1, pelvis, 3:]]))
    off = yaw_walk - yaw_walk[0] + ((yaw_walk[0] - stance['yaw_deg'] + 180.) % 360. - 180.)
    side = 1. if off[0] >= 0. else -1.
    out['walk_heading_peak_deg'] = round(float(np.abs(off).max()), 1)
    out['walk_heading_away_deg'] = round(max(float((side*off).max()) - abs(float(off[0])), 0.), 1)
    out['walk_heading_past_deg'] = round(max(float((-side*off).max()), 0.), 1)
    way = xy[press0] - xy[walk0]
    across = np.array([-way[1], way[0]])/max(float(np.linalg.norm(way)), 1e-9)
    out['walk_off_line_cm'] = round(100*float(np.abs((xy[walk0:press0 + 1] - xy[walk0]) @ across).max()), 1)
    if len(off) > 5:
        rate = np.convolve(np.gradient(off, t[walk0:press0 + 1]), np.ones(5)/5, mode='same')
        out['walk_yaw_rate_deg_s'] = round(float(np.abs(rate).max()), 0)
    # the feet on the walk: the left ankle's least distance to the left of the right one (across the stance heading;
    # 23 cm standing, under 0 the legs cross) and the pelvis's peak speed across it (a sideways lunge)
    apart = (q[walk0:press0 + 1, la, :2] - q[walk0:press0 + 1, ra, :2]) @ left
    out['walk_feet_apart_min_cm'] = round(100*float(apart.min()), 1)
    if press0 - walk0 > 5:
        sideways = np.convolve(np.gradient(xy[walk0:press0 + 1] @ left, t[walk0:press0 + 1]), np.ones(3)/3, mode='same')
        out['walk_sideways_peak_mps'] = round(float(np.abs(sideways).max()), 2)
    out['walk_s'] = round(float(t[press0] - t[walk0]), 2)
    walking = speed[walk0:press0] > WALK_MPS
    last_step = walk0 + int(np.flatnonzero(walking)[-1]) if walking.any() else walk0
    out['stand_before_press_s'] = round(float(t[press0] - t[last_step]), 2)
    # stop-and-go: the pelvis below STILL_MPS for at least two frames, then walking again, before the press
    still = speed[walk0:press0] < STILL_MPS
    go, state, run_still = 0, 'start', 0
    for k in range(len(still)):
        run_still = run_still + 1 if still[k] else 0
        if state == 'start' and walking[k]:
            state = 'walking'
        elif state == 'walking' and run_still >= 2:
            state = 'stopped'
        elif state == 'stopped' and walking[k]:
            go, state = go + 1, 'walking'
    out['stop_and_go'] = int(go)
    # the episode's own place of the bin and of the robot's start (the stance moves with the bin)
    bin_offset = q[0, bin_, :2] - np.array(BIN_HOME_XY)
    start_yaw = math.degrees(_yaw(q[0, pelvis, 3:])) % 360.
    start_from_line = np.asarray(stance['xy_m'], float) + bin_offset - xy[0]
    out['bin_dx_cm'], out['bin_dy_cm'] = round(100*float(bin_offset[0]), 1), round(100*float(bin_offset[1]), 1)
    out['start_ahead_m'] = round(float(start_from_line @ heading), 2)          # the walk's length along the heading
    out['start_beside_cm'] = round(100*float(start_from_line @ left), 1)       # + : the stance line to the robot's left
    out['start_yaw_off_deg'] = round((start_yaw - stance['yaw_deg'] + 180.) % 360. - 180., 1)
    offset = np.asarray(stance['xy_m'], float) + bin_offset - xy[press0]
    out['stance_along_cm'] = round(100*float(offset @ heading), 1)   # + : the pelvis short of the stance
    out['stance_across_cm'] = round(100*float(offset @ left), 1)     # + : the pelvis to the right of it
    out['stance_yaw_deg'] = round(math.degrees(_yaw(q[press0, pelvis, 3:])) % 360., 1)
    out['left_ankle_x'], out['right_ankle_x'] = round(float(q[press0, la, 0]), 3), round(float(q[press0, ra, 0]), 3)
    out['feet_split_cm'] = round(100*float((q[press0, la, :2] - q[press0, ra, :2]) @ heading), 1)  # + : left ahead
    # the first press only
    end1 = next((i for i in range(press0, len(stages)) if stages[i] not in PRESS), len(stages))
    sl = slice(press0, min(end1, n))
    out['swing_peak_cm'] = round(100*float(q[sl, la, 2].max() - q[press0, la, 2]), 1)
    lifted = [i for i in range(press0, min(end1, n)) if q[i, la, 2] > q[press0, la, 2] + .03 or stages[i] in
              ('touch', 'weight_forward', 'hold')]
    if lifted:
        slide = np.linalg.norm(q[lifted, ra, :2] - q[lifted[0], ra, :2], axis=1)
        out['support_slide_cm'] = round(100*float(slide.max()), 1)
        out['hop'] = bool(slide.max() > HOP_M)
    yaw = np.unwrap([_yaw(q[i, pelvis, 3:]) for i in range(press0, min(end1, n))])
    if len(yaw) > 2:
        out['press_yaw_rate_deg_s'] = round(float(np.degrees(np.abs(np.gradient(yaw, t[sl])).max())), 0)
        out['press_twist_deg'] = round(float(np.degrees(yaw[-1] - yaw[0])), 1)
    hold = next((i for i in range(press0, min(end1, n)) if stages[i] == 'hold'), None)
    if hold is not None:
        k = min(hold + 10, n - 1)
        rb = rotation(q[k, bin_, 3:])
        toe = (q[k, la, :3] + rotation(q[k, la, 3:]) @ SOLE_TOE_H - q[k, bin_, :3]) @ rb  # bin frame
        out['toe_past_front_cm'] = round(100*float(toe[1] - BIN_FRONT_Y_M), 1)   # - : into the bin's front wall line
        out['toe_on_strip'] = bool(BIN_FRONT_Y_M <= toe[1] <= PLATE_Y_M[1] + .137 and abs(toe[0]) <= PLATE_HALF_X_M + .02)
        out['toe_side_cm'] = round(100*float(toe[0]), 1)                          # bin x: 0 = the pedal's middle
        soles = (q[k, la, :3] + spheres @ rotation(q[k, la, 3:]).T - q[k, pedal, :3]) @ rotation(q[k, pedal, 3:])
        on = (np.abs(soles - np.array([0., .04, 0.])) <= np.array([.07, .025, .016]) + .004).all(1)
        out['soles_on_plate'] = int(on.sum())
    opened = np.flatnonzero(lid[:n] >= success['lid_open_deg'])
    out['lid_peak_deg'], out['lid_end_deg'] = round(float(lid[:n].max()), 1), round(float(lid[n - 1]), 1)
    out['pedal_end_deg'] = round(float(pedal_deg[n - 1]), 1)
    if len(opened):
        out['lid_open_at_s'] = round(float(t[opened[0]]), 2)
        out['stop_to_open_s'] = round(float(t[opened[0]] - t[last_step]), 2)
        closed_again = np.flatnonzero(lid[opened[0]:n] < success['lid_open_deg'])
        out['lid_open_for_s'] = round(float(t[n - 1] - t[opened[0]]), 2) if not len(closed_again) else \
            round(float(t[opened[0] + closed_again[0]] - t[opened[0]]), 2)
        out['lid_reclosed'] = bool(len(closed_again))
    # the hands' bodies against the lid's plate (eai_pedal_bin.xml cover_collision_box in the cover frame)
    cover = ix('garbage_bin/cover')
    hands = [i for i, label in enumerate(labels) if '/g1/' in label and ('_hand_' in label or 'wrist_yaw' in label)]
    gap = np.inf
    for i in range(len(q)):
        local = (q[i, hands, :3] - q[i, cover, :3]) @ rotation(q[i, cover, 3:])
        outside = np.maximum(np.abs(local - np.array([0., .166, .003])) - np.array([.165, .086, .011]), 0.)
        gap = min(gap, float(np.linalg.norm(outside, axis=1).min()))
    out['hand_lid_cm'] = round(100*gap, 1)  # link origins: the fingers' surfaces come 1-2 cm nearer
    moved = np.linalg.norm(q[:, bin_, :3] - q[0, bin_, :3], axis=1)
    turn = np.degrees(np.abs(np.unwrap([_yaw(row) for row in q[:, bin_, 3:]]) - _yaw(q[0, bin_, 3:])))
    out['bin_mm'], out['bin_turn_deg'] = round(1e3*float(moved.max()), 2), round(float(turn.max()), 2)
    depth = 0.
    for side in (la, ra):
        z = np.array([(q[i, side, :3] + spheres @ rotation(q[i, side, 3:]).T)[:, 2].min() for i in range(len(q))]) - radius
        depth = max(depth, float(-z.min()))
    out['floor_mm'] = round(1e3*depth, 2)
    out['pelvis_min_z'] = round(float(q[:, pelvis, 2].min()), 3)
    out['end_speed_mps'] = round(float(speed[-5:].mean()), 3)
    tilt = [math.degrees(math.acos(max(-1., min(1., float(rotation(row)[2, 2]))))) for row in q[:, pelvis, 3:]]
    out['pelvis_tilt_max_deg'] = round(max(tilt), 1)
    return out


TABLE = ('episode', 'success', 'presses', 'notices', 'bin_dx_cm', 'bin_dy_cm', 'start_ahead_m', 'start_beside_cm',
         'start_yaw_off_deg', 'start_stable_s', 'start_dq_rad_s', 'total_s', 'walk_s', 'walk_heading_away_deg',
         'walk_heading_past_deg', 'walk_off_line_cm', 'walk_yaw_rate_deg_s', 'stop_and_go', 'stand_before_press_s',
         'action_pause_max_s', 'hold_still_s',
         'stance_along_cm', 'stance_across_cm', 'stance_yaw_deg', 'feet_split_cm', 'swing_peak_cm', 'toe_past_front_cm',
         'toe_side_cm', 'soles_on_plate', 'lid_end_deg', 'stop_to_open_s', 'support_slide_cm', 'press_yaw_rate_deg_s',
         'press_twist_deg', 'hand_lid_cm', 'bin_mm', 'floor_mm')


def episodes_of(run: Path) -> list[Path]:
    if (run/'episode').is_dir():
        return [run/'episode']
    if (run/'frames.jsonl').exists():
        return [run]
    return sorted((p for p in (run/'episodes').glob('*') if (p/'frames.jsonl').exists()),
                  key=lambda p: (len(p.name), p.name))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--table', action='store_true', help='one compact row per episode instead of JSON lines')
    args = parser.parse_args()
    config = _config()
    spheres, radius = sole_spheres(REPO/'assets/robots/g1/collision/g1_29dof_with_inspire_official_hand_sole_outline.xml')
    out = []
    for run in args.runs:
        for episode in episodes_of(run):
            try:
                m = metrics(episode, config, spheres, radius)
            except Exception as exc:  # an unfinished or truncated episode: reported, not fatal
                m = dict(episode=episode.name, error=f'{type(exc).__name__}: {exc}')
            out.append(m)
            if not args.table:
                print(json.dumps(m))
    if args.table:
        print(' | '.join(TABLE))
        for m in out:
            print(' | '.join(str(m.get(k, '')) for k in TABLE))
    done = [m for m in out if 'error' not in m]
    pressed = [m for m in done if 'stance_along_cm' in m]
    if len(done) > 1:
        med = lambda k: float(np.median([m[k] for m in pressed if m.get(k) is not None]))  # noqa: E731
        first = [m for m in pressed if m['presses'] == 1 and m['success']]
        clean = [m for m in first if m['stop_and_go'] == 0 and m['notices'] == 0]
        print(f"summary: {len(done)} episodes, success {sum(m['success'] for m in done)}, first-press success "
              f"{len(first)}, clean (no notice, no stop-and-go) {len(clean)}; hops "
              f"{sum(bool(m.get('hop')) for m in pressed)}; medians: total {med('total_s'):.1f} s, walk "
              f"{med('walk_s'):.1f} s, stand before press {med('stand_before_press_s'):.2f} s, stance along "
              f"{med('stance_along_cm'):+.1f} cm (sd {np.std([m['stance_along_cm'] for m in pressed]):.1f}), across "
              f"{med('stance_across_cm'):+.1f} cm (sd {np.std([m['stance_across_cm'] for m in pressed]):.1f}), bin "
              f"{med('bin_mm'):.2f} mm, support slide {med('support_slide_cm'):.1f} cm")


if __name__ == '__main__':
    main()
