"""Scaled copies of the b1 rice ball for the b1 generalization suite (C1 taller x1.5 height, C2 wider x1.3 in both
horizontal axes), as b6's make_scaled_barrels.py: the registered asset object:project:
rice_roll_scan_big_1101_002 copied (its textures with it), its visual mesh, its authored convex collider and its mass
properties scaled about the body origin in the body frame. At the b1 layout rotation (-90, 0, -90) the body's local y is
the world vertical and local x / z the horizontal axes, so taller scales local y and wider local x and z. Mass scales
with the volume (the same rice): x1.5 taller, x1.69 wider; the centre of mass with the shape; inertia from the scaled
second moments. Uses the registered object:project:rice_roll_scan_big_1101_002_tall150 and ..._wide130 in assets/index.json
(local evaluation assets, git-ignored builds: not part of the dataset recipe).

    .venv_sim/bin/python evaluation/runners/task_data/b1/tools/generalization/make_scaled_rice.py
(b1_gen_eval.py runs it on first use.)
"""
import json
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[6]  # repository root
SRC_ID = 'rice_roll_scan_big_1101_002'
SRC = ROOT/'assets/objects/project'/SRC_ID
VARIANTS = {f'{SRC_ID}_tall150': (1., 1.5, 1.), f'{SRC_ID}_wide130': (1.3, 1., 1.3)}  # body-frame (x, y, z) factors


def _scale_mesh(prim, s, to_body):
    """Scale a mesh's points (and normals, extent) by s in the body frame; ``to_body``: the mesh frame -> body 4x4
    (row-vector convention, as USD)."""
    from pxr import Vt
    back = np.linalg.inv(to_body)
    pts = np.asarray(prim.GetAttribute('points').Get(), float)
    body = np.c_[pts, np.ones(len(pts))] @ to_body
    body[:, :3] *= s
    new = (body @ back)[:, :3]
    prim.GetAttribute('points').Set(Vt.Vec3fArray.FromNumpy(new.astype(np.float32)))
    normals = prim.GetAttribute('normals')
    if normals and normals.HasValue():  # normals take the inverse scale (in the body frame), renormalised
        n = np.asarray(normals.Get(), float) @ to_body[:3, :3]
        n = n/s
        n = (n @ back[:3, :3])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        normals.Set(Vt.Vec3fArray.FromNumpy(n.astype(np.float32)))
    extent = prim.GetAttribute('extent')
    if extent:
        extent.Set(Vt.Vec3fArray.FromNumpy(np.array([new.min(0), new.max(0)], np.float32)))


def _transform(prim):
    from pxr import UsdGeom
    return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), float)


def build(name, s, out_dir):
    from pxr import Gf, Usd
    s = np.asarray(s, float)
    shutil.copytree(SRC, out_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns('asset.json', 'build_report.json', 'README.md'))
    rigid, visual = out_dir/'rice_roll_rigid.usdc', out_dir/'visual/rice_roll_visual.usdc'
    stage = Usd.Stage.Open(str(rigid))
    root = stage.GetPrimAtPath('/RiceRollRigid')
    body = np.linalg.inv(_transform(root))
    surface = stage.GetPrimAtPath('/RiceRollRigid/visual/surface')
    to_body_visual = _transform(surface) @ body
    _scale_mesh(surface, s, to_body_visual)
    hull = stage.GetPrimAtPath('/RiceRollRigid/collision/hull')
    _scale_mesh(hull, s, _transform(hull) @ body)
    m0 = float(root.GetAttribute('physics:mass').Get())
    vol = float(s.prod())
    m = m0*vol
    com = np.asarray(root.GetAttribute('physics:centerOfMass').Get(), float)*s
    # inertia about the centre of mass: the body-frame tensor from the principal moments and axes, its second moments
    # S = tr(I)/2 - I scaled as D S D (x the volume for the mass), back to I and re-diagonalised
    i0 = np.asarray(root.GetAttribute('physics:diagonalInertia').Get(), float)
    principal = root.GetAttribute('physics:principalAxes')
    q = principal.Get() if principal and principal.HasValue() else Gf.Quatf(1., 0., 0., 0.)
    from scipy.spatial.transform import Rotation
    axes = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()  # columns: principal axes (body frame)
    tensor = axes @ np.diag(i0) @ axes.T
    second = np.trace(tensor)/2.*np.eye(3) - tensor
    second = vol*np.diag(s) @ second @ np.diag(s)
    tensor = np.trace(second)*np.eye(3) - second
    inertia, vectors = np.linalg.eigh(tensor)
    if np.linalg.det(vectors) < 0:
        vectors[:, 0] *= -1
    x, y, z, w = Rotation.from_matrix(vectors).as_quat()
    root.GetAttribute('physics:mass').Set(m)
    root.GetAttribute('physics:centerOfMass').Set(Gf.Vec3f(*com))
    root.GetAttribute('physics:diagonalInertia').Set(Gf.Vec3f(*inertia))
    root.GetAttribute('physics:principalAxes').Set(Gf.Quatf(float(w), float(x), float(y), float(z)))
    stage.GetRootLayer().Save()
    vstage = Usd.Stage.Open(str(visual))  # the renderer's copy of the same mesh, in the same body frame
    vsurface = vstage.GetPrimAtPath('/RiceRollVisual/surface')
    _scale_mesh(vsurface, s, to_body_visual)
    vstage.GetRootLayer().Save()
    meta = json.loads((SRC/'asset.json').read_text())
    meta['id'] = f'object:project:{name}'
    g = meta.get('geometry', {})
    for key in ('size_xyz_m', 'collision_size_xyz_m'):
        if key in g:
            g[key] = [round(v*f, 5) for v, f in zip(g[key], s)]
    meta['geometry'] = g
    meta['physics'] = dict(meta.get('physics', {}), mass_kg=round(m, 4),
                           parameter_status=f'mass x{vol:.3f} of {SRC_ID} (same material, scaled volume)')
    return meta, dict(id=meta['id'], mass_kg=round(m, 4), com=com.round(5).tolist(), inertia=inertia.tolist(),
                      size_xyz_m=g.get('size_xyz_m'))


def main():
    from scaled_assets import ensure_variants
    textures = tuple(p.relative_to(SRC) for p in sorted((SRC/'visual').glob('*.png')))
    ensure_variants(ROOT, SRC, VARIANTS, build, extra_files=textures)


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(ROOT/'evaluation/runners'))
    main()
