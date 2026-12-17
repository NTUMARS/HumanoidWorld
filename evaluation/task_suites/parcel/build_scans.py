"""Compile visual and static collision geometry together from the pinned kosmo_assets archives."""

import hashlib
import json
import sys
import zipfile
from pathlib import Path
import numpy as np
import ovrtx
from pxr import Usd, UsdGeom, UsdPhysics, UsdShade, Vt, Gf

revision = 'dc5c9a37dd2c2bc63befac400cd0c91abec0f0e6'
sources = json.loads((Path(__file__).with_name('scenes.json')).read_text())
assert sources['revision'] == revision
rooms = {s['folder'].split('/')[1][:2]: s for s in sources['scenes']}
assert len(rooms) == 5


def build(root, folder, key):
    spec = rooms[key]
    scene = spec['scene']
    for file, expected in spec['source_sha256'].items():
        with (folder / file).open('rb') as src:
            if hashlib.file_digest(src, 'sha256').hexdigest() != expected:
                raise ValueError(f'{scene}/{file} differs from the verified source')
    dest = root / 'assets/scenes/project' / scene
    dest.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(spec['source_xyz_to_world_row_matrix'], dtype=np.float64)
    assert np.allclose(matrix[:3, :3] @ matrix[:3, :3].T, np.eye(3))
    assert np.isclose(np.linalg.det(matrix[:3, :3]), 1)
    with zipfile.ZipFile(folder / 'gaussian.usdz') as archive:
        for entry in archive.namelist():
            if Path(entry).name != entry or not entry.endswith(('.usdc', '.usda')):
                raise ValueError(entry)
            archive.extract(entry, dest / 'gs')
    vis = Usd.Stage.CreateNew(str(dest / 'scene.usda'))
    visual = UsdGeom.Xform.Define(vis, '/World')
    vis.SetDefaultPrim(visual.GetPrim())
    UsdGeom.SetStageUpAxis(vis, 'Z')
    UsdGeom.SetStageMetersPerUnit(vis, 1.0)
    scan = UsdGeom.Xform.Define(vis, '/World/Scan')
    scan.GetPrim().GetReferences().AddReference('./gs/default.usda')
    scan.MakeMatrixXform().Set(Gf.Matrix4d(*matrix.ravel().tolist()))
    vis.GetRootLayer().Save()
    st = Usd.Stage.Open(str(folder / 'mesh.usdz'))
    mesh = next(p for p in st.Traverse() if p.IsA(UsdGeom.Mesh))
    pts = np.asarray(mesh.GetAttribute('points').Get())
    assert (np.array(mesh.GetAttribute('faceVertexCounts').Get()) == 3).all()
    pts = (pts @ matrix[:3, :3] + matrix[3, :3]).astype('f')
    faces = np.asarray(mesh.GetAttribute('faceVertexIndices').Get()).reshape(-1, 3)
    s = Usd.Stage.CreateNew(str(dest / 'collision.usdc'))
    obj = UsdGeom.Xform.Define(s, '/World')
    s.SetDefaultPrim(obj.GetPrim())
    UsdGeom.SetStageUpAxis(s, 'Z')
    UsdGeom.SetStageMetersPerUnit(s, 1.0)
    path = '/World/Scan/Collisions'
    UsdGeom.Xform.Define(s, path).MakeInvisible()
    mat = UsdShade.Material.Define(s, path + '/PhysicsMaterial')
    spec = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    spec.CreateStaticFrictionAttr(0.7)
    spec.CreateDynamicFrictionAttr(0.5)
    spec.CreateRestitutionAttr(0.0)
    UsdGeom.Xform.Define(s, path + '/Mesh_000')
    for i, start in enumerate(range(0, len(faces), 50000)):
        ids, indices = np.unique(faces[start : start + 50000].ravel(), return_inverse=True)
        tile = UsdGeom.Mesh.Define(s, path + f'/Mesh_000/tile_{i:05}')
        v = pts[ids]
        tile.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        tile.CreateExtentAttr(Vt.Vec3fArray.FromNumpy(np.stack([v.min(0), v.max(0)])))
        tile.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(indices.size // 3, 3, 'i')))
        tile.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(indices.astype('i')))
        tile.CreateSubdivisionSchemeAttr('none')
        tile.CreateDoubleSidedAttr(True)
        UsdPhysics.CollisionAPI.Apply(tile.GetPrim()).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(tile.GetPrim()).CreateApproximationAttr('none')
        UsdShade.MaterialBindingAPI.Apply(tile.GetPrim()).Bind(mat, materialPurpose='physics')
    s.GetRootLayer().Save()
    print(scene, len(faces), flush=True)


if __name__ == '__main__':
    for k in sys.argv[3:] or rooms:
        build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]) / rooms[k]['folder'], k)
