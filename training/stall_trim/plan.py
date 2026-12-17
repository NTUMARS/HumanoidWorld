"""Stall-trim plan of a LeRobot v2.1 dataset: which source rows every episode keeps.

    python plan.py <dataset root> <plan.json> [--profile g1_sonic_inspire] [--workers 14] [--set vis=6 ...]

Per episode: the signals (features.extract), the opening rule and the iterated three-factor trim (core.trim) with the
success-flip frame protected, the seams of the kept timeline measured on the source. Writes
{"profile", "thr", "episodes": [{"ep": "ep_000000", "n", "three": {"kept_idx", "kept", "removed", "cuts", "seams",
"stalls_before", "stalls_after"}}]} and prints totals. The plan alone changes nothing; export.py writes the release.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import core
import features
import profiles


def one(args):
    root, i, prof, thr = args
    z = features.extract(root, i, prof)
    ep = core.Episode(z, thr)
    protect = core.success_protect(z.get('success'))
    before = ep.holds(np.arange(ep.n))
    idx, cuts = core.trim(ep, protect)
    after = ep.holds(idx)
    return dict(ep=f'ep_{i:06d}', n=ep.n, three=dict(
        kept=len(idx), removed=ep.n - len(idx), cuts=cuts, seams=core.seams(ep, idx), kept_idx=idx.tolist(),
        stalls_before=len(before), stalls_after=len(after), opening_removed=int(idx[0])))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('out')
    ap.add_argument('--profile', default=None)
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--set', nargs='*', default=[], help='override a limit, e.g. vis=6')
    ap.add_argument('--episodes', default=None, help='a:b, for calibration runs')
    a = ap.parse_args()
    info = json.loads((Path(a.root) / 'meta/info.json').read_text(encoding='utf-8'))
    prof = profiles.pick(info, a.profile)
    thr = dict(prof['limits'])
    for kv in a.set:
        k, v = kv.split('=')
        thr[k] = float(v)
    eps = range(info['total_episodes'])
    if a.episodes:
        lo, hi = map(int, a.episodes.split(':'))
        eps = range(lo, hi)
    out = []
    with ProcessPoolExecutor(a.workers) as ex:
        for r in ex.map(one, [(a.root, i, prof, thr) for i in eps], chunksize=1):
            out.append(r)
            if r['three']['stalls_after']:
                print('WARNING stalls left', r['ep'], r['three']['stalls_after'], flush=True)
    Path(a.out).write_text(json.dumps(dict(profile=prof['name'], thr=thr, episodes=out)), encoding='utf-8')
    n = sum(r['n'] for r in out)
    k = sum(r['three']['kept'] for r in out)
    print(json.dumps(dict(profile=prof['name'], episodes=len(out), frames=n, kept=k, removed=n - k,
                          removed_pct=round(100 * (n - k) / max(n, 1), 2),
                          opening_removed=sum(r['three']['opening_removed'] for r in out),
                          stalls_before=sum(r['three']['stalls_before'] for r in out),
                          stalls_after=sum(r['three']['stalls_after'] for r in out))))


if __name__ == '__main__':
    main()
