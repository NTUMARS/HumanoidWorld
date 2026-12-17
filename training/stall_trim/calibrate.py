"""Calibrate a profile's limits against simulator truth (the sim sidecar), on the UNTRIMMED source dataset.

    python calibrate.py <dataset root> <out.json> [--profile NAME] [--episodes 0:25] [--workers 14]
                        [--grid vis=4,6,9 body=0.02,0.035 wrists=0.003,0.006 tok_n=3,8] [--tie base=wrists]

Truth per frame t (window of the next 10 frames; from the sidecar and the measured state, not from the image):
- truly still: body < 0.03 rad, wrists < 5 mm, pelvis < 5 mm, fingers < 0.005, every object (sim.object_pose.*,
  sim.cloth_centroid.*) < 5 mm, every articulation (sim.articulation_q) < 0.002 rad, hand command unchanged;
- robot moves (transition t -> t+1): a wrist or the pelvis >= 1.5 mm, fingers >= 0.003, or the hand command changes,
  while nothing in the scene moves;
- scene moves: an object >= 1 mm or an articulation >= 0.002 rad;
- slow motion: a wrist or the pelvis moves >= 1 mm per frame.
For each grid point: still_recall (share of truly still frames inside a detected stall; want high),
robot_motion_in_stall and env_motion_in_stall (share of those transitions inside a stall; want ~0, keep robot < ~1 %),
slow_motion_in_stall (share of stall transitions that are slow motion; want ~0), stall_frames.
Choose the strictest setting that keeps slow motions out of the stalls, write it into the profile with these numbers.
G1 reference: vis 6, body 0.02, wrists 0.003 -> recall 0.86, robot 0.0055, env 0.009 (all 150 episodes of B6). On the
first 25 episodes of each of three further sources the same limits give recall 0.84 to 0.90, robot 0.0007 to 0.0053
and env 0.015 to 0.019. The loosest grid point (vis 9, body 0.035, wrists 6 mm, tok_n 8) gives robot 0.022 to 0.033 and
slow motion 0.21 to 0.33 there.
Do not put rot_deg / scale / shift in the grid (the image alignments are computed once per episode).
Use it again whenever the robot, the action contract, the cameras or the recording rate change.
"""
from __future__ import annotations

import argparse
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from numpy.lib.stride_tricks import sliding_window_view as swv

import core
import features
import profiles

W = 10


def _rng(x, n):
    x = np.asarray(x, float).reshape(len(x), -1)
    if len(x) < W:
        return np.full(n, np.nan)
    v = swv(x, W, axis=0)
    r = (v.max(-1) - v.min(-1)).max(1)
    return np.r_[r, np.full(n - len(r), np.nan)]


def _step(x):
    x = np.asarray(x, float).reshape(len(x), -1)
    return np.r_[np.abs(np.diff(x, axis=0)).max(1), 0.]


def truth(root, i, z):
    info = json.loads((Path(root) / 'meta/info.json').read_text(encoding='utf-8'))
    vals = dict(episode_index=i, episode_chunk=i // info['chunks_size'])
    sim = pq.read_table(Path(root) / 'sim' / Path(*Path(info['data_path'].format(**vals)).parts[1:]))
    n = sim.num_rows
    col = lambda k: np.asarray(sim[k].to_pylist(), float)  # noqa: E731
    base = col('sim.base_pose_world')[:, :3]
    objs = [col(k)[:, :3] for k in sim.column_names if k.startswith(('sim.object_pose', 'sim.cloth_centroid'))]
    art = col('sim.articulation_q') if 'sim.articulation_q' in sim.column_names else np.zeros((n, 1))
    wr = z.get('motion:wrists', base)
    body = z.get('motion:body', np.zeros((n, 1)))
    hands = z.get('motion:hands', np.zeros((n, 1)))
    cmd = np.hstack([v for k, v in z.items() if k.startswith('command:')] or [np.zeros((n, 1))])
    with np.errstate(invalid='ignore'), __import__('warnings').catch_warnings():
        __import__('warnings').simplefilter('ignore', RuntimeWarning)   # the last W-1 frames have no full window (NaN)
        obj_r = np.nanmax([_rng(o, n) for o in objs], axis=0) if objs else np.zeros(n)
    still = ((_rng(body, n) < .03) & (_rng(wr, n) < .005) & (_rng(base, n) < .005) & (_rng(hands, n) < .005) &
             (obj_r < .005) & (_rng(art, n) < .002) & (_rng(cmd, n) < 1e-9))
    env = ((np.max([_step(o) for o in objs], axis=0) if objs else np.zeros(n)) >= .001) | (_step(art) >= .002)
    robot = ((_step(wr) >= .0015) | (_step(base) >= .0015) | (_step(hands) >= .003) | (_step(cmd) > 1e-9)) & ~env
    slow = (_step(wr) >= .001) | (_step(base) >= .001)
    return still, robot, env, slow


def one(args):
    root, i, prof, grid = args
    z = features.extract(root, i, prof)
    still, robot, env, slow = truth(root, i, z)
    imgs = {k: v for k, v in z.items() if k.startswith('img:')}
    rest = {k: v for k, v in z.items() if not k.startswith('img:')}
    views = cache = None
    out = []
    for thr in grid:
        ep = core.Episode(rest, thr)
        if views is None:
            views = core.Episode(dict(rest, **imgs), thr).views
            cache = {}
        ep.views, ep._cache = views, cache     # images and their alignments do not depend on the numeric limits
        m = np.zeros(ep.n, bool)
        inner = np.zeros(ep.n, bool)
        for s, e, _ in ep.holds(np.arange(ep.n)):
            m[s:e] = True
            inner[s:e - 1] = True
        out.append([int((m & still).sum()), int(still.sum()), int((inner & robot).sum()), int(robot.sum()),
                    int((inner & env).sum()), int(env.sum()), int((inner & slow).sum()), int(inner.sum()), int(m.sum())])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('out')
    ap.add_argument('--profile', default=None)
    ap.add_argument('--episodes', default='0:25')
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--grid', nargs='*', default=['vis=4,6,9', 'body=0.02,0.035', 'wrists=0.003,0.006', 'tok_n=3,8'])
    ap.add_argument('--tie', nargs='*', default=['base=wrists'], help='a=b: limit a follows limit b')
    a = ap.parse_args()
    info = json.loads((Path(a.root) / 'meta/info.json').read_text(encoding='utf-8'))
    prof = profiles.pick(info, a.profile)
    axes = [(k, [float(x) for x in v.split(',')]) for k, v in (g.split('=') for g in a.grid)]
    ties = dict(t.split('=') for t in a.tie)
    grid = []
    for combo in itertools.product(*[v for _, v in axes]):
        thr = dict(prof['limits'], **{k: x for (k, _), x in zip(axes, combo)})
        for k, src in ties.items():
            thr[k] = thr[src]
        grid.append(thr)
    lo, hi = map(int, a.episodes.split(':'))
    tot = np.zeros((len(grid), 9), int)
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, [(a.root, i, prof, grid) for i in range(lo, min(hi, info['total_episodes']))]):
            tot += np.array(r)
    rows = []
    for (combo, t) in zip(itertools.product(*[v for _, v in axes]), tot):
        rows.append(dict({k: x for (k, _), x in zip(axes, combo)},
                         still_recall=round(t[0] / max(t[1], 1), 3), robot_motion_in_stall=round(t[2] / max(t[3], 1), 4),
                         env_motion_in_stall=round(t[4] / max(t[5], 1), 4), slow_motion_in_stall=round(t[6] / max(t[7], 1), 4),
                         stall_frames=int(t[8]), still_frames=int(t[1])))
        print(json.dumps(rows[-1]), flush=True)
    Path(a.out).write_text(json.dumps(dict(profile=prof['name'], episodes=[lo, hi], rows=rows), indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
