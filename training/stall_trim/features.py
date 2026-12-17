"""Per-episode signals of a LeRobot v2.1 dataset for the stall check, read through a profile (profiles.py).

extract(root, episode, profile) -> dict: 'motion:<group>' / 'command:<group>' (T, d) float, optional 'token' (T, d),
'success' (T,) bool, 'img:<view>' (T, 84, 112) uint8 luminance of every video feature (640x480 -> 112x84, INTER_AREA,
then grey), decoded from the dataset's own MP4s (so a check of an export reads exactly what a policy will read).
"""
from __future__ import annotations

import json
from pathlib import Path

import av
import cv2
import numpy as np
import pyarrow.parquet as pq


def _col(table, name, sel):
    v = np.asarray(table[name].to_pylist(), dtype=np.float64)
    if v.ndim == 1:
        v = v[:, None]
    return v if sel is None else v[:, sel]


def _resolve(spec, data, sim):
    """A group spec is a list of alternatives; each alternative is a list of (column, index selection) parts that are
    concatenated. The first alternative whose columns all exist is used ('sim:<column>' reads the sim sidecar)."""
    for alt in spec:
        parts = []
        for name, sel in alt:
            t = sim if name.startswith('sim:') else data
            col = name.removeprefix('sim:')
            if t is None or col not in t.column_names:
                parts = None
                break
            parts.append(_col(t, col, sel))
        if parts:
            return np.hstack(parts)
    return None


def decode_luma(path, n):
    lum = []
    with av.open(str(path)) as c:
        s = c.streams.video[0]
        s.thread_type = 'AUTO'
        for f in c.decode(s):
            small = cv2.resize(f.to_ndarray(format='rgb24'), (112, 84), interpolation=cv2.INTER_AREA)
            lum.append(cv2.cvtColor(small, cv2.COLOR_RGB2GRAY))
    assert len(lum) == n, (path, len(lum), n)
    return np.stack(lum)


def extract(root, idx, profile):
    root = Path(root)
    info = json.loads((root / 'meta/info.json').read_text(encoding='utf-8'))
    vals = dict(episode_index=idx, episode_chunk=idx // info['chunks_size'])
    rel = Path(info['data_path'].format(**vals))
    data = pq.read_table(root / rel)
    simp = root / 'sim' / Path(*rel.parts[1:])
    sim = pq.read_table(simp) if simp.exists() else None
    n = data.num_rows
    assert sim is None or sim.num_rows == n, simp
    z = {}
    for kind in ('motion', 'command'):
        for g, spec in profile[kind].items():
            v = _resolve(spec, data, sim)
            if v is not None:
                z[f'{kind}:{g}'] = v
    if profile.get('token') and profile['token'] in data.column_names:
        z['token'] = _col(data, profile['token'], None)
    if profile.get('success'):
        name = profile['success']
        t = sim if name.startswith('sim:') else data
        col = name.removeprefix('sim:')
        if t is not None and col in t.column_names:
            z['success'] = np.asarray(t[col].to_pylist()).astype(bool)
    for key, feat in info['features'].items():
        if feat.get('dtype') == 'video':
            view = key.removeprefix('observation.images.')
            z['img:' + view] = decode_luma(root / info['video_path'].format(video_key=key, **vals), n)
    return z
