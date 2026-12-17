"""Check an exported release on what a policy reads: every episode, its DECODED videos.

    python verify.py <export root> <plan.json> <out.json> [--workers 14] [--episodes 1,2,3]

1. Consistency: info.total_frames == sum(episodes.jsonl lengths) == data rows; per episode the sim rows and every
   MP4's frame count equal its length; frame_index 0..n-1, index contiguous, timestamp = j / fps; sim clock starts at 0.
2. Stalls: the signals re-extracted from the exported files (videos decoded) and the three-factor stall detection run
   on the whole timeline of every episode with the plan's limits. Writes {"consistency", "checked", "n_holds",
   "max_len", "len_hist", "holds": {episode: [[start, end), ...]}}. A release needs n_problems == 0 and n_holds == 0
   (fix_decoded.py closes what re-encoding left; the last full run of this script is the release check).
--record <source root>: after a run over every episode, write the result into meta/stall_trim_3factor.json
   (`decoded_check`) and recompute meta/payload_sha256.json in the source's layout.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

import core
import features
import profiles


def consistency(root):
    info = json.loads((root / 'meta/info.json').read_text(encoding='utf-8'))
    eps = [json.loads(x) for x in (root / 'meta/episodes.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
    total = sum(e['length'] for e in eps)
    bad, nxt, rows = [], 0, 0
    if total != info['total_frames']:
        bad.append(('total_frames', total, info['total_frames']))
    for e in eps:
        i, n = e['episode_index'], e['length']
        vals = dict(episode_index=i, episode_chunk=i // info['chunks_size'])
        rel = Path(info['data_path'].format(**vals))
        t = pq.read_table(root / rel, columns=['frame_index', 'index', 'timestamp'])
        rows += t.num_rows
        if t.num_rows != n:
            bad.append((i, 'data rows', t.num_rows, n))
        if not (np.array_equal(t['frame_index'].to_numpy(), np.arange(n)) and
                np.array_equal(t['index'].to_numpy(), np.arange(n) + nxt) and
                np.allclose(t['timestamp'].to_numpy(), np.arange(n) / info['fps'], atol=1e-4)):
            bad.append((i, 'clock'))
        nxt += n
        sim = root / 'sim' / Path(*rel.parts[1:])
        if sim.exists():
            s = pq.read_table(sim)
            if s.num_rows != n:
                bad.append((i, 'sim rows'))
            if 'sim.time_s' in s.column_names and abs(s['sim.time_s'][0].as_py()) > 1e-9:
                bad.append((i, 'sim clock start'))
        vids = [root / info['video_path'].format(video_key=k, **vals) for k, f in info['features'].items() if f.get('dtype') == 'video']
        vids += sorted((root / 'extras').glob(f'*/chunk-{vals["episode_chunk"]:03d}/episode_{i:06d}.mp4'))
        for v in vids:
            with av.open(str(v)) as c:
                s = c.streams.video[0]
                frames = s.frames or sum(1 for _ in c.decode(s))
                if frames != n:
                    bad.append((i, v.name, frames))
    return dict(episodes=len(eps), total_frames=total, data_rows=rows, n_problems=len(bad), problems=bad[:20])


def job(args):
    root, prof, thr, i = args
    z = features.extract(root, i, prof)
    ep = core.Episode(z, thr)
    return i, ep.n, [[int(s), int(e)] for s, e, _ in ep.holds(np.arange(ep.n))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('root')
    ap.add_argument('plan')
    ap.add_argument('out')
    ap.add_argument('--workers', type=int, default=14)
    ap.add_argument('--episodes', default=None)
    ap.add_argument('--record', default=None, metavar='SOURCE', help='write decoded_check + payload (full runs only)')
    a = ap.parse_args()
    assert not (a.record and a.episodes), '--record needs a run over every episode'
    root = Path(a.root)
    c = consistency(root)
    print(json.dumps(c), flush=True)
    plan = json.load(open(a.plan, encoding='utf-8'))
    info = json.loads((root / 'meta/info.json').read_text(encoding='utf-8'))
    prof = profiles.pick(info, plan.get('profile'))
    eps = [int(x) for x in a.episodes.split(',')] if a.episodes else list(range(c['episodes']))
    holds = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for i, n, hs in ex.map(job, [(str(root), prof, plan['thr'], i) for i in eps], chunksize=1):
            holds[i] = hs
            if hs:
                print(i, n, hs, flush=True)
    lens = [e - s for v in holds.values() for s, e in v]
    res = dict(consistency=c, checked=len(eps), n_holds=len(lens), max_len=max(lens) if lens else 0,
               len_hist={str(k): lens.count(k) for k in sorted(set(lens))}, holds={str(k): v for k, v in holds.items() if v})
    Path(a.out).write_text(json.dumps(res), encoding='utf-8')
    print(json.dumps({k: v for k, v in res.items() if k != 'holds'}), flush=True)
    if a.record:
        record(root, a.record, len(eps), res['n_holds'], c['n_problems'])
        print('recorded decoded_check and payload_sha256.json', flush=True)


def record(root, source, checked, n_holds, n_problems):
    """Write the result of a full run into meta/stall_trim_3factor.json and recompute payload_sha256.json."""
    import datetime
    import export
    audit_p = Path(root) / 'meta/stall_trim_3factor.json'
    audit = json.loads(audit_p.read_text(encoding='utf-8'))
    audit['decoded_check'] = dict(date=datetime.date.today().isoformat(), episodes_checked=checked,
                                  stalls_of_4_or_more=n_holds, consistency_problems=n_problems,
                                  note='features re-extracted from this release (videos decoded), every episode, plan limits')
    audit_p.write_text(json.dumps(audit), encoding='utf-8')
    export.write_payload(root, source)


if __name__ == '__main__':
    main()
