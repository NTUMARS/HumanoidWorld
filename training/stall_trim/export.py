"""Write the trimmed release of a LeRobot v2.1 dataset from a stall-trim plan (plan.py / fix_decoded.py).

Everything except the removed frames stays as in the source:
- data/: the kept rows unchanged, frame_index / index / timestamp renumbered.
- sim/: the kept rows; frame_index renumbered; sim.time_s and sim.physics_step restart at 0 on the first kept frame and
  jump at each cut (the convention of the source); sim.frame_index stays the frame of the original recording.
- every MP4 (training views and extras): the kept frames re-encoded with the SAME x264 settings as that source file
  (preset, crf, threads / slices read from its x264 SEI; the result's SEI is checked against it), then fully decoded
  and compared with the source frames (frame count, 64x48 grey thumbnails within 3 levels).
- meta/: episodes, episodes_stats, stats (numeric, same keys), info (total_frames, script_config), sim_episodes
  (length, sim_time_s, sim_time_offset_s), cutpoints (retained_frames, walk_output_frame_zero_based, global_index_range,
  exported video records), validation.json (a section added); every other meta file copied byte for byte. Source JSON
  indentation is kept. Per episode a `stall_trim_3factor` record (previous / kept / removed frames, kept runs in the
  previous timeline and in the original recording). meta/stall_trim_3factor.json is the audit (limits, kept source rows,
  seams). payload_sha256.json is recomputed in the source's layout.
--reuse DIR: episodes whose kept rows equal those of DIR's audit take their sim parquet and MP4s from DIR (they are
  the same bytes); data parquets are always rewritten (their global index depends on the earlier episodes).
Usage: export.py <source root> <plan json> <out dir> --label vN [--workers N] [--reuse DIR]
"""
import argparse
import hashlib
import json
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

RULE = ('stall trim: a stall is >= 4 consecutive frames over which the image (every training '
        'view, aligned within the augmentation range), the command (motion token, hand command, planner) and the '
        'measured motion (joints, fingers, gravity, wrists, pelvis) all stay within their limits; each stall keeps its '
        'first two and its last frame, repeated until none is left on the kept timeline and in the decoded videos. '
        'Opening: everything before the task starts is removed except the last ready frame.')


def rjson(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))


def indent_of(p):
    text = Path(p).read_text(encoding='utf-8')
    m = re.search(r'\n( +)"', text)
    return len(m.group(1)) if m else None


def wjson(p, obj, like=None):
    ind = indent_of(like) if like and Path(like).exists() else 4
    Path(p).write_text(json.dumps(obj, indent=ind, ensure_ascii=False), encoding='utf-8')


def jl(p):
    return [json.loads(x) for x in Path(p).read_text(encoding='utf-8').splitlines() if x.strip()]


def wjl(p, rows):
    Path(p).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def x264_opts(path):
    raw = open(path, 'rb').read(400000)
    i = raw.find(b'options: ')
    assert i >= 0, f'no x264 SEI in {path}'
    return dict(w.split('=', 1) for w in raw[i + 9:i + 1500].split(b'\x00')[0].decode(errors='replace').split() if '=' in w)


SEI_KEYS = ('crf', 'subme', 'ref', 'trellis', 'rc_lookahead', 'bframes', 'keyint', 'me', 'mixed_ref', 'weightp', 'analyse',
            'threads', 'sliced_threads', 'slices', 'b_adapt', 'direct', '8x8dct', 'deblock', 'aq', 'mbtree', 'psy_rd')


def preset_of(o):
    table = {('2', '1', '10'): 'veryfast', ('7', '3', '40'): 'medium', ('1', '1', '0'): 'superfast', ('4', '2', '20'): 'faster',
             ('6', '2', '30'): 'fast', ('8', '5', '50'): 'slow'}
    key = (o['subme'], o['ref'], o['rc_lookahead'])
    assert key in table, f'unknown x264 preset {key}'
    return table[key]


def runs(v):
    v = np.asarray(v)
    if not len(v):
        return []
    br = np.flatnonzero(np.diff(v) != 1)
    starts = np.r_[0, br + 1]
    ends = np.r_[br, len(v) - 1]
    return [[int(v[a]), int(v[b])] for a, b in zip(starts, ends)]


def reencode(src, dst, keep, fps):
    o = x264_opts(src)
    dst.parent.mkdir(parents=True, exist_ok=True)
    xp = f'threads={o["threads"]}' + (':sliced-threads=1' if o.get('sliced_threads') == '1' else ':sliced-threads=0')
    thumbs = []
    tmp = dst.with_suffix('.tmp.mp4')
    with av.open(str(src)) as r:
        s = r.streams.video[0]
        s.thread_type = 'AUTO'
        w, h = s.codec_context.width, s.codec_context.height
        c = av.open(str(tmp), 'w', options={'movflags': '+faststart'})
        st = c.add_stream('libx264', rate=fps)
        st.width, st.height, st.pix_fmt = w, h, 'yuv420p'
        st.options = {'preset': preset_of(o), 'crf': str(float(o['crf'])).rstrip('0').rstrip('.'), 'x264-params': xp}
        count = 0
        for i, f in enumerate(r.decode(s)):
            count += 1
            if i < len(keep) and keep[i]:
                thumbs.append(f.reformat(width=64, height=48, format='gray').to_ndarray().astype(np.float32))
                # the decoded YUV 4:2:0 planes go straight to the encoder: no RGB round trip (less loss, faster)
                for p in st.encode(av.VideoFrame.from_ndarray(f.to_ndarray(format='yuv420p'), format='yuv420p')):
                    c.mux(p)
        for p in st.encode():
            c.mux(p)
        c.close()
    assert count == len(keep), (src, count, len(keep))
    got = 0
    with av.open(str(tmp)) as r:
        for f, ref in zip(r.decode(video=0), thumbs):
            g = f.reformat(width=64, height=48, format='gray').to_ndarray().astype(np.float32)
            assert np.abs(g - ref).mean() <= 3., (dst, got)
            got += 1
    assert got == int(keep.sum()), (dst, got, int(keep.sum()))
    q = x264_opts(tmp)
    bad = {k: (o.get(k), q.get(k)) for k in SEI_KEYS if o.get(k) != q.get(k)}
    assert not bad, (dst, bad)
    tmp.replace(dst)


def row_group_size(path):
    """The source file's row-group size (the LeRobot writers use 1000 rows), so the parquet layout stays the same."""
    m = pq.ParquetFile(path).metadata
    return m.row_group(0).num_rows if m.num_row_groups > 1 else max(m.num_rows, 1)


def episode_job(args):
    src, out, info, ep, kept, offset, stat_keys, reuse = args
    src, out = Path(src), Path(out)
    vals = dict(episode_index=ep, episode_chunk=ep // info['chunks_size'])
    rel = Path(info['data_path'].format(**vals))
    data = pq.read_table(src / rel)
    n = data.num_rows
    keep = np.zeros(n, bool)
    keep[kept] = True
    idx = pa.array(np.asarray(kept, np.int64))
    k = len(kept)
    t = data.take(idx)
    for name, values in (('frame_index', np.arange(k)), ('index', np.arange(k) + offset), ('timestamp', np.arange(k) / info['fps'])):
        if name in t.column_names:
            i = t.schema.get_field_index(name)
            f = t.schema.field(i)
            t = t.set_column(i, f, pa.array(values.astype(f.type.to_pandas_dtype()), type=f.type))
    (out / rel).parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(t, out / rel, row_group_size=row_group_size(src / rel))
    rec = dict(sim_time_first_s=None, sim_time_last_s=None, kept_source_runs=None)
    simrel = Path('sim') / Path(*rel.parts[1:])
    if (src / simrel).exists():
        (out / simrel).parent.mkdir(parents=True, exist_ok=True)
        s = pq.read_table(src / simrel)
        assert s.num_rows == n
        st = s.take(idx)
        t0 = st['sim.time_s'][0].as_py() if 'sim.time_s' in st.column_names else None
        for name in ('frame_index', 'sim.time_s', 'sim.physics_step'):
            if name not in st.column_names:
                continue
            i = st.schema.get_field_index(name)
            f = st.schema.field(i)
            v = np.asarray(st[name].to_numpy(zero_copy_only=False))
            v = np.arange(k) if name == 'frame_index' else v - v[0]
            st = st.set_column(i, f, pa.array(v.astype(f.type.to_pandas_dtype()), type=f.type))
        if reuse and (Path(reuse) / simrel).exists():
            assert pq.read_table(Path(reuse) / simrel).equals(st), (ep, 'reused sim differs')
        pq.write_table(st, out / simrel, row_group_size=row_group_size(src / simrel))
        rec['sim_time_first_s'] = t0
        if 'sim.time_s' in st.column_names:
            rec['sim_time_last_s'] = st['sim.time_s'][k - 1].as_py()
        if 'sim.frame_index' in st.column_names:
            rec['kept_source_runs'] = runs(st['sim.frame_index'].to_numpy())
    videos = [Path(info['video_path'].format(video_key=key, **vals)) for key, feat in info['features'].items()
              if feat.get('dtype') == 'video']
    videos += [x.relative_to(src) for x in sorted((src / 'extras').glob(f'*/chunk-{vals["episode_chunk"]:03d}/episode_{ep:06d}.mp4'))]
    vrec = {}
    for v in videos:
        if reuse and (Path(reuse) / v).exists():
            (out / v).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(reuse) / v, out / v)
        else:
            reencode(src / v, out / v, keep, info['fps'])
        vrec[v.as_posix()] = dict(frames=k, duration_s=k / info['fps'], sha256=sha(out / v))
    stats = {}
    for key in stat_keys:
        if key not in t.column_names:
            continue
        x = np.asarray(t[key].to_pylist(), dtype=np.float64)
        if x.ndim == 1:
            x = x[:, None]
        stats[key] = dict(min=x.min(0).tolist(), max=x.max(0).tolist(), mean=x.mean(0).tolist(), std=x.std(0).tolist(), count=[k])
    return ep, k, stats, rec, vrec


def video_key_matches(name, relpath):
    """cutpoints video records are keyed 'observation.images.ego_view', 'ego_view' or an extras name ('clothes')."""
    parts = Path(relpath).parts
    view = parts[2] if parts[0] == 'videos' else parts[1]
    return name in (view, view.removeprefix('observation.images.'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('src')
    ap.add_argument('plan')
    ap.add_argument('out')
    ap.add_argument('--label', required=True)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--reuse', default=None)
    a = ap.parse_args()
    src, out = Path(a.src), Path(a.out)
    assert not out.exists(), out
    tmp = out.with_name(out.name + '.partial')
    if tmp.exists():
        shutil.rmtree(tmp)
    info = rjson(src / 'meta/info.json')
    plan = json.load(open(a.plan, encoding='utf-8'))
    recs = {int(r['ep'][3:9]): r for r in plan['episodes']}
    total = info['total_episodes']
    assert sorted(recs) == list(range(total)), 'plan must cover every episode'
    reuse_kept = {}
    if a.reuse:
        audit = rjson(Path(a.reuse) / 'meta/stall_trim_3factor.json')
        reuse_kept = {e['episode_index']: e['kept_source_rows'] for e in audit['episodes']}
    stat_keys = list(jl(src / 'meta/episodes_stats.jsonl')[0]['stats'].keys())
    offsets, off = [], 0
    for ep in range(total):
        offsets.append(off)
        off += len(recs[ep]['three']['kept_idx'])
    shutil.copytree(src / 'meta', tmp / 'meta')
    for f in ('README.md', '.gitattributes'):
        if (src / f).exists():
            shutil.copy2(src / f, tmp / f)
    jobs = []
    for ep in range(total):
        kept = recs[ep]['three']['kept_idx']
        same = a.reuse and reuse_kept.get(ep) == kept
        jobs.append((str(src), str(tmp), info, ep, kept, offsets[ep], stat_keys, a.reuse if same else None))
    print('episodes', total, 're-encoded', sum(j[-1] is None for j in jobs), flush=True)
    res = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for ep, k, st, rec, vrec in ex.map(episode_job, jobs):
            res[ep] = (k, st, rec, vrec)
            if ep % 25 == 0:
                print(ep, k, flush=True)
    prev_len = {e['episode_index']: e['length'] for e in jl(src / 'meta/episodes.jsonl')}

    def record(ep):
        k, _, rec, _ = res[ep]
        kept = recs[ep]['three']['kept_idx']
        r = dict(rule=RULE, version=a.label, previous_frames=prev_len[ep], kept_frames=k, removed_frames=prev_len[ep] - k,
                 opening_removed=int(kept[0]), kept_runs=runs(kept), audit='meta/stall_trim_3factor.json')
        if rec['kept_source_runs'] is not None:
            r['kept_source_runs'] = rec['kept_source_runs']
        return r

    eps = jl(src / 'meta/episodes.jsonl')
    for e in eps:
        e['length'] = res[e['episode_index']][0]
    wjl(tmp / 'meta/episodes.jsonl', eps)
    wjl(tmp / 'meta/episodes_stats.jsonl', [dict(episode_index=ep, stats=res[ep][1]) for ep in range(total)])
    if (src / 'meta/stats.json').exists():
        old = rjson(src / 'meta/stats.json')
        agg = {}
        for key, v in old.items():
            parts = [res[ep][1][key] for ep in range(total) if key in res[ep][1]]
            if not parts:
                agg[key] = v
                continue
            cnt = np.array([p['count'][0] for p in parts], float)
            mean = np.array([p['mean'] for p in parts])
            std = np.array([p['std'] for p in parts])
            m = (mean * cnt[:, None]).sum(0) / cnt.sum()
            var = ((std ** 2 + (mean - m) ** 2) * cnt[:, None]).sum(0) / cnt.sum()
            agg[key] = dict(min=np.min([p['min'] for p in parts], 0).tolist(), max=np.max([p['max'] for p in parts], 0).tolist(),
                            mean=m.tolist(), std=np.sqrt(var).tolist(), count=[int(cnt.sum())])
            agg[key] = {f: agg[key][f] for f in v}  # same fields, same order
        wjson(tmp / 'meta/stats.json', agg, like=src / 'meta/stats.json')
    src_total = info['total_frames']
    info['total_frames'] = int(sum(res[ep][0] for ep in range(total)))
    info.setdefault('script_config', {})['stall_trim_3factor'] = dict(
        version=a.label, rule=RULE, thresholds=plan['thr'], min_stall_frames=4, kept_per_stall=3,
        previous_total_frames=src_total, audit='meta/stall_trim_3factor.json')
    wjson(tmp / 'meta/info.json', info, like=src / 'meta/info.json')
    if (src / 'meta/sim_episodes.jsonl').exists():
        se = jl(src / 'meta/sim_episodes.jsonl')
        for s in se:
            ep = s['episode_index']
            k, _, rec, _ = res[ep]
            s['length'] = k
            if rec['sim_time_last_s'] is not None and 'sim_time_s' in s:
                s['sim_time_s'] = [0.0, round(rec['sim_time_last_s'], 6)]
            if rec['sim_time_first_s'] and 'sim_time_offset_s' in s and s['sim_time_offset_s'] is not None:
                s['sim_time_offset_s'] = round(s['sim_time_offset_s'] + rec['sim_time_first_s'], 6)
            s['stall_trim_3factor'] = record(ep)
        wjl(tmp / 'meta/sim_episodes.jsonl', se)
    if (src / 'meta/cutpoints.jsonl').exists():
        cp = jl(src / 'meta/cutpoints.jsonl')
        for c in cp:
            ep = c['episode_index']
            k, _, _, vrec = res[ep]
            kept = np.asarray(recs[ep]['three']['kept_idx'])
            if 'retained_frames' in c:
                c['retained_frames'] = k
            if c.get('walk_output_frame_zero_based') is not None:
                c['walk_output_frame_zero_based'] = int(np.searchsorted(kept, c['walk_output_frame_zero_based']))
            if 'global_index_range' in c:
                c['global_index_range'] = [offsets[ep], offsets[ep] + k - 1]
            if isinstance(c.get('video'), dict):
                for name, v in c['video'].items():
                    hit = [r for p, r in vrec.items() if video_key_matches(name, p)]
                    if len(hit) == 1 and isinstance(v, dict):
                        v.update(frames=hit[0]['frames'], duration_s=hit[0]['duration_s'], sha256=hit[0]['sha256'])
            c['stall_trim_3factor'] = record(ep)
        wjl(tmp / 'meta/cutpoints.jsonl', cp)
    if (src / 'meta/validation.json').exists():
        val = rjson(src / 'meta/validation.json')
        val['stall_trim_3factor'] = dict(version=a.label, previous_frames=src_total, training_frames=info['total_frames'],
                                         note='the fields above describe the previous trim; this section the stall trim; '
                                              'see meta/stall_trim_3factor.json for its checks')
        wjson(tmp / 'meta/validation.json', val, like=src / 'meta/validation.json')
    audit = dict(version=a.label, method=RULE, thresholds=plan['thr'], source_total_frames=src_total,
                 kept_total_frames=info['total_frames'],
                 episodes=[dict(episode_index=ep, source_frames=recs[ep]['n'], kept_frames=res[ep][0],
                                kept_source_rows=recs[ep]['three']['kept_idx'],
                                seams=[{kk: (round(vv, 4) if isinstance(vv, float) else vv) for kk, vv in s.items()}
                                       for s in recs[ep]['three'].get('seams', [])])
                           for ep in range(total)])
    (tmp / 'meta/stall_trim_3factor.json').write_text(json.dumps(audit), encoding='utf-8')
    write_payload(tmp, src)
    tmp.replace(out)
    print(json.dumps(dict(source_frames=src_total, kept_frames=info['total_frames'], removed=src_total - info['total_frames'],
                          episodes=total)), flush=True)


def write_payload(root, like_root):
    """payload_sha256.json in the source's layout: the same indentation, and .gitattributes listed only if the
    source lists it."""
    like = Path(like_root) / 'meta/payload_sha256.json'
    skip = {'meta/payload_sha256.json'}
    if like.exists() and '.gitattributes' not in json.loads(like.read_text(encoding='utf-8')):
        skip.add('.gitattributes')
    payload = {}
    for p in sorted(Path(root).rglob('*'), key=lambda q: q.relative_to(root).as_posix()):  # byte order, as the source
        if p.is_file() and p.relative_to(root).as_posix() not in skip:
            payload[p.relative_to(root).as_posix()] = dict(bytes=p.stat().st_size, sha256=sha(p))
    wjson(Path(root) / 'meta/payload_sha256.json', payload, like=Path(like_root) / 'meta/payload_sha256.json')
    return len(payload)


if __name__ == '__main__':
    main()
