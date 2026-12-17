"""Compare an exported trimmed release with its source, aspect by aspect. Prints what differs; everything but the
removed frames and the records of the trim must be identical.

- files: same set (source sub-versions such as v5/ or v1/ ignored), added files listed
- every meta file: byte-identical, or for the JSON/JSONL files that the trim updates, which keys changed / were added
- info.json: every field except total_frames and script_config.stall_trim_3factor identical
- parquet (data/ and sim/ of every episode): schema incl. HF metadata, compression, row groups; every kept row equals
  its source row (data: except frame_index, index, timestamp; sim: frame_index renumbered, sim.time_s and
  sim.physics_step shifted by their first kept value)
- every MP4: codec, profile, width, height, pix_fmt, frame rate, time base, x264 settings (SEI) equal to its source
Usage: compare_format.py <source root> <export root> [--videos-all]
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import av
import numpy as np
import pyarrow.parquet as pq

from export import SEI_KEYS, x264_opts

UPDATED = {'episodes.jsonl', 'episodes_stats.jsonl', 'stats.json', 'info.json', 'sim_episodes.jsonl', 'cutpoints.jsonl',
           'validation.json', 'payload_sha256.json'}


def load(p):
    t = p.read_text(encoding='utf-8')
    return [json.loads(x) for x in t.splitlines() if x.strip()] if p.suffix == '.jsonl' else json.loads(t)


def diff_keys(a, b, path='', out=None):
    out = Counter() if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in set(a) | set(b):
            if k not in a:
                out[f'+{path}.{k}'] += 1
            elif k not in b:
                out[f'-{path}.{k}'] += 1
            else:
                diff_keys(a[k], b[k], f'{path}.{k}', out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and a and isinstance(a[0], (dict, list)):
        for x, y in zip(a, b):
            diff_keys(x, y, f'{path}[]', out)
    elif a != b:
        out[f'~{path}'] += 1
    return out


def video_props(p):
    with av.open(str(p)) as c:
        s = c.streams.video[0]
        cc = s.codec_context
        props = (cc.name, cc.profile, cc.width, cc.height, cc.pix_fmt, str(s.average_rate), str(s.time_base))
    o = x264_opts(p)
    return props, {k: o.get(k) for k in SEI_KEYS}


def main(src, out, videos_all):
    src, out = Path(src), Path(out)
    sub = {p.name for p in src.iterdir() if p.is_dir() and p.name[:1] == 'v' and p.name[1:].isdigit()}
    sf = {p.relative_to(src).as_posix() for p in src.rglob('*') if p.is_file() and p.relative_to(src).parts[0] not in sub | {'.cache'}}
    of = {p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file()}
    print('files: source', len(sf), 'export', len(of), 'missing', sorted(sf - of)[:10], 'added', sorted(of - sf)[:10])
    print('source sub-versions not carried over:', sorted(sub))
    for p in sorted((src / 'meta').iterdir()):
        q = out / 'meta' / p.name
        if not q.exists():
            continue
        if p.read_bytes() == q.read_bytes():
            print(f'meta {p.name}: identical')
            continue
        if p.name in UPDATED and p.suffix in ('.json', '.jsonl'):
            d = diff_keys(load(p), load(q))
            if p.name == 'payload_sha256.json':
                d = Counter({'(file hashes)': sum(d.values())})
            print(f'meta {p.name}: updated, fields', dict(d.most_common(14)))
        else:
            print(f'meta {p.name}: DIFFERS (not expected)')
    si, oi = load(src / 'meta/info.json'), load(out / 'meta/info.json')
    oi2 = json.loads(json.dumps(oi))
    oi2['total_frames'] = si['total_frames']
    oi2['script_config'].pop('stall_trim_3factor', None)
    print('info.json other fields identical:', oi2 == si, '| indent same:',
          (src / 'meta/info.json').read_text(encoding='utf-8')[:12] == (out / 'meta/info.json').read_text(encoding='utf-8')[:12])
    audit = load(out / 'meta/stall_trim_3factor.json')
    info = si
    bad = Counter()
    vprops = Counter()
    for e in audit['episodes']:
        i = e['episode_index']
        kept = np.asarray(e['kept_source_rows'])
        vals = dict(episode_index=i, episode_chunk=i // info['chunks_size'])
        rel = Path(info['data_path'].format(**vals))
        for kind, r in (('data', rel), ('sim', Path('sim') / Path(*rel.parts[1:]))):
            if not (src / r).exists():
                continue
            fa, fb = pq.ParquetFile(src / r), pq.ParquetFile(out / r)
            if fa.schema_arrow != fb.schema_arrow or fa.schema_arrow.metadata != fb.schema_arrow.metadata:
                bad[f'{kind} schema'] += 1
            ma, mb = fa.metadata, fb.metadata
            size = ma.row_group(0).num_rows if ma.num_row_groups > 1 else max(ma.num_rows, mb.num_rows)  # writer's row-group size
            want = [size] * (mb.num_rows // size) + ([mb.num_rows % size] if mb.num_rows % size else [])
            if ([mb.row_group(j).num_rows for j in range(mb.num_row_groups)] != want or
                    ma.row_group(0).column(0).compression != mb.row_group(0).column(0).compression):
                bad[f'{kind} layout'] += 1
            ta, tb = fa.read().take(kept), fb.read()
            for c in ta.column_names:
                x, y = ta[c], tb[c]
                if kind == 'data' and c in ('frame_index', 'index', 'timestamp'):
                    continue
                if kind == 'sim' and c == 'frame_index':
                    continue
                if kind == 'sim' and c in ('sim.time_s', 'sim.physics_step'):
                    xv, yv = x.to_numpy(), y.to_numpy()
                    if not np.allclose(xv - xv[0], yv, atol=1e-9):
                        bad[f'sim {c}'] += 1
                    continue
                if not x.equals(y):
                    bad[f'{kind} column {c}'] += 1
        if videos_all or i < 20:
            vids = [Path(info['video_path'].format(video_key=k, **vals)) for k, f in info['features'].items() if f.get('dtype') == 'video']
            vids += [p.relative_to(src) for p in sorted((src / 'extras').glob(f'*/chunk-{vals["episode_chunk"]:03d}/episode_{i:06d}.mp4'))]
            for v in vids:
                a, b = video_props(src / v), video_props(out / v)
                vprops['same' if a == b else f'DIFF {v.parts[-2]} {a} {b}'] += 1
    print('parquet problems:', dict(bad) or 'none')
    print('videos compared:', dict(vprops))
    print('source video props example:', video_props(next((src / 'videos').rglob('*.mp4'))))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('out')
    ap.add_argument('--videos-all', action='store_true')
    a = ap.parse_args()
    main(a.src, a.out, a.videos_all)
