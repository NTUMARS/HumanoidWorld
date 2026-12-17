"""Scaled copies of the A1 bread roll for the A1 generalization suite (C1 larger x1.15, C2 smaller x0.85, uniform),
as b1's make_scaled_rice.py: the registered asset object:project:butter_roll_okajima_001 copied (its
visual and texture with it), every mesh (the visual surface, the convex hull collider) scaled about the asset origin
(the base centre, z up: the scaled roll still stands on the desk at the same layout position), the centre of mass x s,
the mass x s^3 (the same bread, scaled volume), the principal inertia x s^5.

Tracked (no run writes assets/index.json): the two asset.json, the scaled rigid .usda
and their assets/index.json entries are committed; `--rebuild` regenerates them (a maintainer step, then commit).
Generated: the scaled visual (visual/, a copy of the base asset's git-ignored visual surface and texture, scaled), by
``ensure_visuals``, under a file lock and written through a temporary file + rename, so parallel rollouts never see a
half-written file; `--visuals` (run_suite.py does it before the queue starts) or a1_gen_eval.py on first use.

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a1_bread_microwave/tools/generalization/make_scaled_bread.py --visuals
"""
import fcntl
import hashlib
import os
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[6]  # repository root
SRC_ID = 'butter_roll_okajima_001'
SRC = ROOT/'assets/objects/project'/SRC_ID
VARIANTS = {f'{SRC_ID}_s115': 1.15, f'{SRC_ID}_s085': .85}
RIGID, VISUAL = f'{SRC_ID}.usda', 'visual/butter_roll_visual.usdc'
LOCK = ROOT/'cache/locks/a1_scaled_bread.lock'
STAMPS = ROOT/'cache/a1_scaled_bread'  # per copy: the base visual it was built from (git-ignored)


def _scale_meshes(path, s):
    """Every Mesh of the stage at ``path`` scaled by ``s`` about the stage origin (points, extent; normals unchanged
    by a uniform scale). The asset has no transforms between the root and its meshes (build_usd.py)."""
    from pxr import Usd, UsdGeom, Vt
    stage = Usd.Stage.Open(str(path))
    count = 0
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        xf = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), float)
        if not np.allclose(xf, np.eye(4)):
            raise RuntimeError(f'{path}: {prim.GetPath()} has a transform; this tool scales points about the origin')
        pts = np.asarray(prim.GetAttribute('points').Get(), float)*s
        prim.GetAttribute('points').Set(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
        extent = prim.GetAttribute('extent')
        if extent and extent.HasValue():
            extent.Set(Vt.Vec3fArray.FromNumpy(np.array([pts.min(0), pts.max(0)], np.float32)))
        count += 1
    stage.GetRootLayer().Save()
    return count


def build(name, s):
    """The tracked files of one scaled copy: asset.json and the scaled rigid .usda (the visual: ``ensure_visuals``)."""
    from pxr import Gf, Usd
    out_dir = ROOT/'assets/objects/project'/name
    out_dir.mkdir(parents=True, exist_ok=True)
    rigid_name = f'{name}.usda'
    rigid, visual = out_dir/rigid_name, out_dir/VISUAL
    shutil.copyfile(SRC/RIGID, rigid)
    meshes = _scale_meshes(rigid, s)
    stage = Usd.Stage.Open(str(rigid))
    root = stage.GetDefaultPrim()
    m0 = float(root.GetAttribute('physics:mass').Get())
    m = m0*s**3
    com = np.asarray(root.GetAttribute('physics:centerOfMass').Get(), float)*s
    inertia = np.asarray(root.GetAttribute('physics:diagonalInertia').Get(), float)*s**5
    root.GetAttribute('physics:mass').Set(float(m))
    root.GetAttribute('physics:centerOfMass').Set(Gf.Vec3f(*com))
    root.GetAttribute('physics:diagonalInertia').Set(Gf.Vec3f(*inertia))
    stage.GetRootLayer().Save()
    meta = json.loads((SRC/'asset.json').read_text())
    meta['id'] = f'object:project:{name}'
    meta['source'] = (f'Uniformly scaled copy (x{s:g} about the base centre) of object:project:{SRC_ID} for the A1 '
                      f'generalization suite (evaluation/runners/task_data/a1_bread_microwave/tools/generalization/make_scaled_bread.py)')
    meta['status'] = 'evaluation_only_scaled_copy'
    meta['files'] = dict(newton_usd=str(rigid.relative_to(ROOT)), visual_usd=str(visual.relative_to(ROOT)),
                         builder='evaluation/runners/task_data/a1_bread_microwave/tools/generalization/make_scaled_bread.py',
                         source_asset=f'assets/objects/project/{SRC_ID}/asset.json')
    g = meta.get('geometry', {})
    if 'size_m' in g:
        g['size_m'] = [round(v*s, 5) for v in g['size_m']]
    meta['geometry'] = g
    meta['physics'] = dict(meta.get('physics', {}), mass_kg=round(m, 5),
                           parameter_status=f'mass x{s**3:.4f} of {SRC_ID} (same bread, scaled volume)')
    (out_dir/'asset.json').write_text(json.dumps(meta, indent=2) + '\n')
    return dict(id=meta['id'], scale=s, meshes=meshes, mass_kg=round(m, 5), com=com.round(5).tolist(),
                inertia=inertia.tolist(), size_m=g.get('size_m'))


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def ensure_visuals():
    """Each scaled copy's visual (visual/butter_roll_visual.usdc and its texture) from the base asset's, scaled; skipped
    when present and built from the same base visual (STAMPS/<name>.json). Locked and renamed into place."""
    source = SRC/VISUAL
    if not source.is_file():
        raise FileNotFoundError(f'{source}: the base bread visual (install the asset first: install.sh)')
    want = _sha256(source)
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    built = []
    with open(LOCK, 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for name, s in VARIANTS.items():
            out = ROOT/'assets/objects/project'/name/'visual'
            stamp = STAMPS/f'{name}.json'
            record = dict(source_sha256=want, scale=s)
            if stamp.is_file() and json.loads(stamp.read_text()) == record and (out/Path(VISUAL).name).is_file():
                continue
            out.mkdir(parents=True, exist_ok=True)
            for item in (SRC/'visual').rglob('*'):  # the texture(s)
                if item.is_file() and item != source:
                    target = out/item.relative_to(SRC/'visual')
                    target.parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_name(f'.tmp_{os.getpid()}_{target.name}')
                    shutil.copyfile(item, tmp)
                    os.replace(tmp, target)
            tmp = out/f'.tmp_{os.getpid()}_{source.name}'
            shutil.copyfile(source, tmp)
            _scale_meshes(tmp, s)
            os.replace(tmp, out/source.name)
            STAMPS.mkdir(parents=True, exist_ok=True)
            stamp.write_text(json.dumps(record) + '\n')
            built.append(name)
    return built


def main():
    if '--rebuild' in sys.argv:  # maintainer: the tracked files and their index entries (then commit them)
        index_path = ROOT/'assets/index.json'
        index = json.loads(index_path.read_text())
        for name, s in VARIANTS.items():
            info = build(name, s)
            index['assets'][info['id']] = f'objects/project/{name}/asset.json'
            print(json.dumps(info))
        index_path.write_text(json.dumps(index, indent=2) + '\n')
    if '--visuals' in sys.argv or '--rebuild' in sys.argv:
        print('scaled bread visuals built:', ensure_visuals() or 'none (up to date)')
    elif '--rebuild' not in sys.argv:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
