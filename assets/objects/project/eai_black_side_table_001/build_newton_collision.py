"""Reference v10 unchanged; represent its thin glass collision hull analytically.

Newton1.5.1's native mesh-hull contact produced ~10kN lateral forces against
basket floor wires without robot contact (basket timed_fresh_10). A Cylinder
keeps the source radius, thickness, pose and contact settings; all other source
prims, visual geometry, materials and rigid mass/inertia remain referenced.
Installed primary API: newton/_src/utils/import_usd.py, CylinderShape dispatch.
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
SOURCE = ROOT/'assets/bundles/user/steel_black_glass_table_v10/SteelBlackGlassTable_BaseHighlights_v10/SteelGlassTable.usd'


def build():
    original = Usd.Stage.Open(str(SOURCE))
    mesh = UsdGeom.Mesh(original.GetPrimAtPath('/Table/Collision/GlassTop'))
    points = np.asarray(mesh.GetPointsAttr().Get(),float)
    low, high = points.min(0), points.max(0)
    radius = float(np.linalg.norm(points[:,:2],axis=1).max())
    path = HERE/'steel_glass_table_newton.usda'
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage,UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage,1.)
    root = UsdGeom.Xform.Define(stage,'/Table').GetPrim()
    root.GetReferences().AddReference(os.path.relpath(SOURCE,HERE),'/Table')
    stage.SetDefaultPrim(root)
    cylinder = UsdGeom.Cylinder.Define(stage,'/Table/Collision/GlassTop')
    cylinder.CreateRadiusAttr(radius)
    cylinder.CreateHeightAttr(float(high[2]-low[2]))
    cylinder.CreateAxisAttr(UsdGeom.Tokens.z)
    UsdGeom.Xformable(cylinder).AddTranslateOp().Set(Gf.Vec3d(0.,0.,float((high[2]+low[2])/2)))
    cylinder.CreateExtentAttr([Gf.Vec3f(-radius,-radius,-float((high[2]-low[2])/2)),
                               Gf.Vec3f(radius,radius,float((high[2]-low[2])/2))])
    stage.GetRootLayer().Save()
    path.write_text(path.read_text().rstrip() + '\n')
    report = dict(source=str(SOURCE.relative_to(ROOT)),source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        builder_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        output=str(path.relative_to(ROOT)),output_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        collision_prim='/Table/Collision/GlassTop',source_type='Mesh convexHull',newton_type='Cylinder',
        source_bounds_m=[low.tolist(),high.tolist()],radius_m=radius,height_m=float(high[2]-low[2]),
        policy='Equivalent analytical thin disc; original source and every other prim remain referenced.',
        native_validation='Pending basket transfer native run; prior mesh-hull instability evidence timed_fresh_10.')
    (HERE/'newton_collision_report.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    build()
