"""The hanging garment uniformly scaled, for a4's C generalization cases (larger / smaller garment): derived at run
time from the registered physics file assets/objects/project/sharpa90_laundry_garment_001/GreenLinen.npz into
cache/scaled_assets (git-ignored); no asset file and no registry entry is written or changed. The task's layout then
names the derived file (a4_generalization.edit_config: layout.add_garments[].file).

The rule: the same fabric cut to another size, on the same rack.
- the cloth's rest shape and its settled hang x s, the hang about the middle of the top vertices the hook carries
  (the file's ``pins``): the garment's top stays where it hangs on the hook's branch, the rest of it reaches s times
  as far down and to the sides;
- the mass x s^2 (the area's factor: the fabric's weight per area unchanged), the per-element materials, the bending
  stiffness and rest angles, the particle radius and the contact settings unchanged;
- the rack unchanged: the hook's branch, the stand's tubes and the mesh round the hook are copied as they are.
The display needs nothing: the renderers draw the garment from its simulated particles (rendering/garment_display.py),
with the linen texture at its own tile size.

    scaled_garment(source, s)  -> the cached file (cache/scaled_assets/<stem>_x<s>_<digest>.npz)
    prepare(scales)            -> the derived file of each scale, built before any rollout starts
    check(s)                   -> the scaled hang against the rack's tubes and the floor (numbers for the report)

    .venv_sim/bin/python evaluation/runners/task_data/a4/tools/generalization/scaled_garment.py --check
"""
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

REPO = Path(__file__).resolve().parents[6]
SOURCE = REPO/'assets/objects/project/sharpa90_laundry_garment_001/GreenLinen.npz'
ALGORITHM = 'uniform_scaled_garment_v1'
SCALED = ('rest', 'start')  # the arrays a scale changes (and mass_kg)


def scaled_arrays(data, s):
    """The file's arrays for the garment scaled by ``s`` (the module docstring's rule)."""
    s = float(s)
    out = {k: np.asarray(v) for k, v in data.items()}
    anchor = np.asarray(data['start'], float)[np.asarray(data['pins'], int)].mean(0)
    for key in SCALED:
        x = np.asarray(data[key], float)
        out[key] = (anchor + (x - anchor)*s).astype(np.asarray(data[key]).dtype)
    out['mass_kg'] = np.array(float(data['mass_kg'])*s*s)
    return out


def scaled_garment(source=SOURCE, s=1., cache_dir=None):
    """Path of the garment file ``source`` scaled by ``s`` (written once, then reused; atomic)."""
    s = float(s)
    source = Path(source).resolve()
    if s == 1.:
        return source
    if not s > 0:
        raise ValueError(f'scale must be positive: {s}')
    digest = hashlib.sha256(f'{ALGORITHM}/{s!r}/'.encode() + source.read_bytes()).hexdigest()[:20]
    cache = Path(cache_dir) if cache_dir is not None else REPO/'cache/scaled_assets'
    destination = cache/f'{source.stem}_x{s:g}_{digest}.npz'
    if destination.is_file():
        return destination
    with np.load(source, allow_pickle=False) as data:
        arrays = scaled_arrays({k: data[k] for k in data.files}, s)
    cache.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix='.' + destination.stem, suffix='.npz', dir=cache)
    os.close(fd)
    try:
        np.savez(temporary, **arrays)
        os.chmod(temporary, 0o644)
        os.replace(temporary, destination)
    finally:
        Path(temporary).unlink(missing_ok=True)
    return destination


def prepare(scales):
    """The derived file of each scale, built now. Returns their paths, relative to the repository."""
    return {f'{float(s):g}': str(scaled_garment(SOURCE, s).relative_to(REPO)) for s in scales}


def _capsule_distance(points, a, b, radius):
    ab = b - a
    t = np.clip(((points - a) @ ab)/max(float(ab @ ab), 1e-12), 0., 1.)
    return np.linalg.norm(points - (a + t[:, None]*ab), axis=1) - radius


def check(s, source=SOURCE):
    """The scaled hang in the stand's frame: its size, its lowest point above the floor, and how far its vertices
    stand inside the rack's tubes (the hook's own branch aside: the top hangs on it)."""
    with np.load(scaled_garment(source, s), allow_pickle=False) as data:
        d = {k: np.asarray(data[k]) for k in data.files}
    x = d['start'].astype(float)
    tri = d['rest'].astype(float)[d['faces']]
    area = float(np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1).sum()/2)
    radius = float(json.loads(str(d['cfg']))['particle_radius_m'])
    gaps = np.stack([_capsule_distance(x, a.astype(float), b.astype(float), float(r)) - radius
                     for a, b, r in zip(d['capsule_a'], d['capsule_b'], d['capsule_radius_m'])])
    inside = gaps.min(0) < 0.
    edge = np.linalg.norm(tri[:, 1] - tri[:, 0], axis=1)
    return dict(scale=float(s), mass_kg=round(float(d['mass_kg']), 4), area_m2=round(area, 4),
                weight_per_area_kg_m2=round(float(d['mass_kg'])/area, 4),
                hang_height_m=[round(float(x[:, 2].min()), 3), round(float(x[:, 2].max()), 3)],
                hang_width_m=round(float(np.ptp(x[:, :2], axis=0).max()), 3),
                mean_edge_m=round(float(edge.mean()), 4), vertices_inside_tubes=int(inside.sum()),
                deepest_inside_tubes_m=round(float(max(0., -gaps.min())), 4),
                top_vertices_m=np.round(x[d['pins'].astype(int)].mean(0), 4).tolist())


if __name__ == '__main__':
    if '--check' in sys.argv:
        for scale in [float(v) for v in sys.argv[sys.argv.index('--check') + 1:]] or (1., 1.15, .85):
            print(json.dumps(check(scale)), flush=True)
