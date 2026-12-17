"""a9_pauses.py: where a recorded a9 episode stands still, and for how long. Measures only; no frame is removed.

a9's trajectories are not trimmed (the motion is continuous by itself, not pieced together by
deleting frames afterwards); while the robot is doing the action its pauses are to come down to about 0.4 s as far as
possible. The standing at the start and the holding of the pedal at the end are not pauses in that sense: the first is
the start (the robot stands stable for 5 s before the recording and for its first frames), the second stays in the
trajectory in full.

A pause is "whole body completely still" (the ranges of the
B6 trim with B4's torso rows): a stretch of recorded frames over which the measured state stays within
PAUSE, as the range over the stretch: every body joint, the fingers, the pelvis, the torso, both wrists, the bin's root
and every articulated joint of the scene (a lid still swinging is no pause). Three parts of an episode:

- start: the stretch from frame 0 on;
- action: from the end of that stretch to the frame the lid first reaches the opening (success.lid_open_deg): the
  walk, the stand before the press, the press. Its longest pause is the number the requirement is about;
- hold: from there to the last frame, the foot on the pedal: its stillness in all.

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/a9_pauses.py <run or smoke or episode dir> [...]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(REPO/'src')]

FPS = 30.
PAUSE = {'body_rad': .12, 'hands_fraction': .02, 'base_xyz_m': .02, 'base_quaternion': .035, 'torso_xyz_m': .02,
         'torso_quaternion': .035, 'wrist_xyz_m': .02, 'bin_xyz_m': .002, 'bin_quaternion': .004,
         'articulation_rad': .004}
LID = 'garbage_bin/physics/cover_hinge'
LISTED_S = .3  # the action's pauses listed from this length on


def _continuous(q):
    """Quaternions with the sign of each made continuous with the previous (q and -q are one rotation)."""
    q = q.copy()
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q


def scaled_state(frames, body_q, labels):
    """Per recorded frame the measured state, every signal divided by its PAUSE range: a stretch is a pause when no
    column's range over it exceeds 1. ``frames``: frames.jsonl rows; ``body_q``: (frames, bodies, 7) from
    states.jsonl; ``labels``: metadata.json body_labels."""
    row = lambda end: next(i for i, label in enumerate(labels) if label.endswith(end))  # noqa: E731
    torso, bin_ = row('/g1/torso_link'), row('env_0/garbage_bin')
    wrists = [row(f'/g1/{side}_hand_base_link') for side in ('left', 'right')]
    n = min(len(frames), len(body_q))
    frames, body_q = frames[:n], np.asarray(body_q[:n], float)
    groups = dict(
        body_rad=np.array([f['g1_debug']['body_q'] for f in frames], float),
        hands_fraction=np.array([f['inspire_state']['left'] + f['inspire_state']['right'] for f in frames], float),
        base_xyz_m=np.array([f['base_pose_world'][:3] for f in frames], float),
        base_quaternion=_continuous(np.array([f['base_pose_world'][3:7] for f in frames], float)),
        torso_xyz_m=body_q[:, torso, :3], torso_quaternion=_continuous(body_q[:, torso, 3:7]),
        wrist_xyz_m=np.concatenate([body_q[:, k, :3] for k in wrists], axis=1),
        bin_xyz_m=body_q[:, bin_, :3], bin_quaternion=_continuous(body_q[:, bin_, 3:7]),
        articulation_rad=np.array([list(f['articulation_q'].values()) for f in frames], float))
    return np.column_stack([groups[key]/limit for key, limit in PAUSE.items()])


def _reach(scaled, i, stop):
    """The first frame after i, at most ``stop``, at which the stretch from i leaves the PAUSE ranges."""
    low = high = scaled[i]
    j = i + 1
    while j < stop:
        low, high = np.minimum(low, scaled[j]), np.maximum(high, scaled[j])
        if np.max(high - low) > 1:
            break
        j += 1
    return j


def measure(frames, body_q, labels, lid_open_deg, fps=FPS) -> dict:
    """The episode's stillness by part (the module docstring): seconds, and for the action its longest pause with the
    time it starts at and the stages it spans, and every pause of at least LISTED_S."""
    scaled = scaled_state(frames, body_q, labels)
    n = len(scaled)
    stages = [f['stage'] for f in frames[:n]]
    lid = np.abs(np.degrees([f['articulation_q'][LID] for f in frames[:n]]))
    opened = np.flatnonzero(lid >= lid_open_deg)
    start_end = _reach(scaled, 0, n)
    action_end = int(opened[0]) if len(opened) else n
    out = dict(start_s=round(start_end/fps, 2), action_from_s=round(start_end/fps, 2),
               action_to_s=round(action_end/fps, 2), pressed=bool(len(opened)))
    stretches = sorted(((_reach(scaled, i, action_end) - i, i) for i in range(start_end, action_end)), reverse=True)
    taken, listed = np.zeros(n, bool), []
    for length, i in stretches:  # the longest first, each frame in one listed pause at most
        if length < round(LISTED_S*fps):
            break
        if not taken[i:i + length].any():
            taken[i:i + length] = True
            listed.append(dict(at_s=round(i/fps, 2), seconds=round(length/fps, 2),
                               stages='+'.join(dict.fromkeys(stages[i:i + length]))))
    length, first = stretches[0] if stretches else (0, start_end)
    out['action_pause_max_s'] = round(length/fps, 2)
    out['action_pause_at_s'] = round(first/fps, 2)
    out['action_pause_stages'] = '+'.join(dict.fromkeys(stages[first:first + length]))
    out['action_pauses'] = sorted(listed, key=lambda pause: pause['at_s'])
    if len(opened):  # the hold: the longest stretch of it, and the stretch that ends with the episode
        longest = max((_reach(scaled, i, n) - i for i in range(action_end, n)), default=0)
        k = n - 1
        low = high = scaled[k]
        while k > action_end:
            low, high = np.minimum(low, scaled[k - 1]), np.maximum(high, scaled[k - 1])
            if np.max(high - low) > 1:
                break
            k -= 1
        out.update(hold_s=round((n - action_end)/fps, 2), hold_still_max_s=round(longest/fps, 2),
                   hold_still_end_s=round((n - k)/fps, 2))
    return out


def of_episode(episode: Path, lid_open_deg: float) -> dict:
    from humanoid_newton.rendering.episode_render import read_episode
    frames = [json.loads(line) for line in open(episode/'frames.jsonl')]
    meta, _, body_q = read_episode(episode)
    return measure(frames, body_q, meta['body_labels'], lid_open_deg)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import a9_metrics
    opening = float(a9_metrics._config()['success']['lid_open_deg'])
    longest = []
    for path in args.paths:
        for episode in a9_metrics.episodes_of(path):
            name = episode.parent.name if episode.name == 'episode' else episode.name
            try:
                m = of_episode(episode, opening)
            except Exception as error:  # noqa: BLE001 (an unfinished episode is reported, not fatal)
                print(f'{name}: {error!r}')
                continue
            longest.append(m['action_pause_max_s'])
            pauses = ', '.join(f"{p['seconds']} s at {p['at_s']} s ({p['stages']})" for p in m['action_pauses'])
            print(f"{name}: start {m['start_s']} s; action {m['action_from_s']}-{m['action_to_s']} s, longest pause "
                  f"{m['action_pause_max_s']} s; " + (f"hold {m['hold_s']} s (still {m['hold_still_max_s']} s at most)"
                                                     if m['pressed'] else 'the lid did not open')
                  + (f"; action pauses of {LISTED_S} s and more: {pauses}" if pauses else ''))
    if len(longest) > 1:
        print(f'{len(longest)} episodes: longest pause in the action median {np.median(longest):.2f} s, max '
              f'{max(longest):.2f} s; over 0.4 s in {sum(v > .4 + 1e-9 for v in longest)}')


if __name__ == '__main__':
    main()
