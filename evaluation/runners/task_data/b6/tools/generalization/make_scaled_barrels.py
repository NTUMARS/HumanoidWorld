"""Scaled copies of the chip barrel for the b6 generalization suite (C1 taller x1.5 height, C2 wider x1.3
diameter): the registered build (assets/objects/project/chip_barrel_scan_001/chip_barrel_scan.usdc) with
its splat positions and sizes, its convex collider and its mass properties scaled about the bottom centre (the asset
origin). Mass scales with the volume (the same material): x1.5 taller, x1.69 wider; the centre of mass scales with the
shape; inertia from the scaled mass and shape. The two variants are already registered in assets/index.json.

    .venv_sim/bin/python evaluation/runners/task_data/b6/tools/generalization/make_scaled_barrels.py
(b6_gen_eval.py runs it on first use.)
"""
import json
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[6]  # repository root
SRC = ROOT/'assets/objects/project/chip_barrel_scan_001'
VARIANTS = {'chip_barrel_scan_tall150': (1., 1., 1.5), 'chip_barrel_scan_wide130': (1.3, 1.3, 1.)}


def build(name, s, out_dir):
    from pxr import Gf, Usd, Vt
    s = np.asarray(s, float)
    out = out_dir/'chip_barrel_scan.usdc'
    shutil.copyfile(SRC/'chip_barrel_scan.usdc', out)
    stage = Usd.Stage.Open(str(out))
    root = stage.GetPrimAtPath('/ChipBarrel')
    vis = stage.GetPrimAtPath('/ChipBarrel/visual')
    pos = np.asarray(vis.GetAttribute('positions').Get(), float)*s
    vis.GetAttribute('positions').Set(Vt.Vec3fArray.FromNumpy(pos.astype(np.float32)))
    # splat sizes: each Gaussian's axes scaled by the mean factor of the box (an anisotropic scale would also turn
    # them; the barrel's splats are small against the change, so the mean keeps their footprint)
    sc = np.asarray(vis.GetAttribute('scales').Get(), float)*float(np.cbrt(s.prod()))
    vis.GetAttribute('scales').Set(Vt.Vec3fArray.FromNumpy(sc.astype(np.float32)))
    ext = np.asarray(vis.GetAttribute('extent').Get(), float)*s
    vis.GetAttribute('extent').Set(Vt.Vec3fArray.FromNumpy(ext.astype(np.float32)))
    hull = stage.GetPrimAtPath('/ChipBarrel/collision/hull')
    pts = np.asarray(hull.GetAttribute('points').Get(), float)*s
    hull.GetAttribute('points').Set(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    if hull.GetAttribute('extent').HasValue():
        hull.GetAttribute('extent').Set(Vt.Vec3fArray.FromNumpy((np.asarray(hull.GetAttribute('extent').Get(), float)*s).astype(np.float32)))
    hull.GetAttribute('newton:maxHullVertices').Set(len(pts))
    m0 = float(root.GetAttribute('physics:mass').Get())
    vol = float(s.prod())
    m = m0*vol
    com = np.asarray(root.GetAttribute('physics:centerOfMass').Get(), float)*s
    i0 = np.asarray(root.GetAttribute('physics:diagonalInertia').Get(), float)
    # inertia of a body scaled by (sx, sy, sz) with mass x vol: I_xx ~ m (y^2 + z^2) etc.; split each original
    # diagonal into its second moments (I_xx = Syy + Szz, ...), scale them, recombine
    Sxx, Syy, Szz = (np.array([[-1, 1, 1], [1, -1, 1], [1, 1, -1]], float) @ i0)/2.
    Sxx, Syy, Szz = vol*Sxx*s[0]**2, vol*Syy*s[1]**2, vol*Szz*s[2]**2
    inertia = np.array([Syy + Szz, Sxx + Szz, Sxx + Syy])
    root.GetAttribute('physics:mass').Set(m)
    root.GetAttribute('physics:centerOfMass').Set(Gf.Vec3f(*com))
    root.GetAttribute('physics:diagonalInertia').Set(Gf.Vec3f(*inertia))
    stage.GetRootLayer().Save()
    meta = json.loads((SRC/'asset.json').read_text())
    meta['id'] = f'object:project:{name}'
    g = meta['geometry']
    meta['geometry'] = dict(diameter_m=round(g['diameter_m']*s[0], 4), rim_diameter_m=round(g['rim_diameter_m']*s[0], 4),
                            height_m=round(g['height_m']*s[2], 4), gaussians=g['gaussians'])
    meta['physics'] = dict(meta['physics'], mass_kg=round(m, 4),
                           parameter_status=f'mass x{vol:.3f} of the registered barrel (same material, scaled volume)')
    return meta, dict(id=meta['id'], mass_kg=m, com=com.tolist(), inertia=inertia.tolist(), geometry=meta['geometry'])


def main(root=None):
    if root is not None and Path(root).resolve() != ROOT:
        raise ValueError(f'{root} is not this checkout {ROOT}')
    from scaled_assets import ensure_variants
    ensure_variants(ROOT, SRC, VARIANTS, build)


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(ROOT/'evaluation/runners'))
    main()
