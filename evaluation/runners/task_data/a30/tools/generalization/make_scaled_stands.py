"""Scaled copies of the a30 umbrella stand for the a30 generalization suite (C1 taller x1.2 in height: the rim at 0.60 m;
C2 narrower x0.85 in both horizontal axes: the bore radius 0.0587 m), as b1's make_scaled_rice.py: the
registered asset object:project:umbrella_stand_ceramic_001 copied (its textures referenced from the source, not copied), every mesh of the body (the
visual body and the 21 authored convex colliders: bottom disc and wall blocks) and its mass properties scaled about
the body origin (the bottom centre; z up). Mass scales with the volume (the same stoneware): x1.2 taller, x0.7225
narrower; the centre of mass with the shape; inertia from the scaled second moments. Not wider: the stand stands
against the shoe cabinet (its layout pose clears the cabinet by about 8 cm). Registers
object:project:umbrella_stand_ceramic_001_tall120 and ..._narrow085 in assets/index.json (evaluation assets, not part of
the dataset recipe). The outputs (asset.json and the .usda) are committed; the textures come with the source asset
(install.sh --scene hws_079).

    .venv_sim/bin/python evaluation/runners/task_data/a30/tools/generalization/make_scaled_stands.py
(a30_gen_eval.py runs it on first use.)
"""
import json
from pathlib import Path
import shutil

import numpy as np

ROOT = Path(__file__).resolve().parents[6]  # repository root
SRC_ID = 'umbrella_stand_ceramic_001'
SRC = ROOT/'assets/objects/project'/SRC_ID
USD = 'umbrella_stand_ceramic.usda'
ROOT_PRIM = '/UmbrellaStand'
VARIANTS = {f'{SRC_ID}_tall120': (1., 1., 1.2), f'{SRC_ID}_narrow085': (.85, .85, 1.)}  # body-frame (x, y, z)
BORE_RADIUS_M, RIM_M = .069, .5  # the source's collider: inner radius, rim height (build_report.json)


def _transform(prim):
    from pxr import UsdGeom
    return np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), float)


def _scale_mesh(prim, s, to_body):
    """b1 make_scaled_rice.py's: a mesh's points (normals, extent) scaled by s in the body frame."""
    from pxr import Vt
    back = np.linalg.inv(to_body)
    pts = np.asarray(prim.GetAttribute('points').Get(), float)
    body = np.c_[pts, np.ones(len(pts))] @ to_body
    body[:, :3] *= s
    new = (body @ back)[:, :3]
    prim.GetAttribute('points').Set(Vt.Vec3fArray.FromNumpy(new.astype(np.float32)))
    normals = prim.GetAttribute('normals')
    if normals and normals.HasValue():
        n = np.asarray(normals.Get(), float) @ to_body[:3, :3]
        n = (n/s) @ back[:3, :3]
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        normals.Set(Vt.Vec3fArray.FromNumpy(n.astype(np.float32)))
    extent = prim.GetAttribute('extent')
    if extent:
        extent.Set(Vt.Vec3fArray.FromNumpy(np.array([new.min(0), new.max(0)], np.float32)))


def build(name, s, out_dir):
    from pxr import Gf, Usd, UsdGeom
    from scipy.spatial.transform import Rotation
    s = np.asarray(s, float)
    shutil.copytree(SRC, out_dir, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns('asset.json', 'build_report.json', 'README.md', 'textures'))
    text = (out_dir/USD).read_text()
    (out_dir/USD).write_text(text.replace('@./textures/', f'@../{SRC_ID}/textures/'))
    stage = Usd.Stage.Open(str(out_dir/USD))
    root = stage.GetPrimAtPath(ROOT_PRIM)
    body = np.linalg.inv(_transform(root))
    meshes = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)]
    for prim in meshes:
        _scale_mesh(prim, s, _transform(prim) @ body)
    m0 = float(root.GetAttribute('physics:mass').Get())
    vol = float(s.prod())
    m = m0*vol
    com = np.asarray(root.GetAttribute('physics:centerOfMass').Get(), float)*s
    i0 = np.asarray(root.GetAttribute('physics:diagonalInertia').Get(), float)
    principal = root.GetAttribute('physics:principalAxes')
    q = principal.Get() if principal and principal.HasValue() else Gf.Quatf(1., 0., 0., 0.)
    axes = Rotation.from_quat([*q.GetImaginary(), q.GetReal()]).as_matrix()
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
    meta = json.loads((SRC/'asset.json').read_text())
    meta['id'] = f'object:project:{name}'
    meta['geometry'] = dict(bore_radius_m=round(BORE_RADIUS_M*s[0], 5), rim_m=round(RIM_M*s[2], 5))
    meta['physics'] = dict(meta.get('physics', {}), mass_kg=round(m, 4),
                           parameter_status=f'mass x{vol:.4f} of {SRC_ID} (same material, scaled volume)')
    return meta, dict(id=meta['id'], meshes=len(meshes), mass_kg=round(m, 4), com=com.round(5).tolist(),
                      inertia=inertia.round(6).tolist(), **meta['geometry'])


def main():
    from scaled_assets import ensure_variants
    ensure_variants(ROOT, SRC, VARIANTS, build, prebuilt=True)


if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(ROOT/'evaluation/runners'))
    main()
