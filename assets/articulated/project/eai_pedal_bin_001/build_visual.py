"""Build the pedal bin's visual wrapper from the team's unchanged package.

The wrapper has the prim layout the MJCF instance loader expects (`/World/garbage_bin` with `pedal` and `cover`
child prims at the MJCF body frames). Each of the three prims references the package with only its own part
active, expressed in the project frame (package rotated 180 deg about z) relative to its MJCF body frame. The
package's own physics (rigid bodies, colliders, joints) is switched off: physics/eai_pedal_bin.xml owns it.

    .venv_sim/bin/python assets/articulated/project/eai_pedal_bin_001/build_visual.py
"""
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

ASSET_ROOT = Path(__file__).resolve().parent
REPO_ROOT = ASSET_ROOT.parents[3]
PACKAGE = REPO_ROOT/'assets/bundles/user/eai_pedal_bin_001/teammate_package_20261018/asset/pedal_bin.usdc'
OUTPUT = ASSET_ROOT/'visual/eai_pedal_bin.usda'
# MJCF body frames in the project frame (physics/eai_pedal_bin.xml); package pivots from kinematics.json.
PARTS = {'': ('Body_STEP', (0., 0., 0.)), 'pedal': ('PedalPivot', (0., .1, .035)), 'cover': ('LidPivot', (0., -.137, .603))}
MOVING = ('PedalPivot', 'LidPivot')


def main():
    stage = Usd.Stage.CreateNew(str(OUTPUT))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/World').GetPrim())
    root = UsdGeom.Xform.Define(stage, '/World/garbage_bin')
    root.AddTransformOp().Set(Gf.Matrix4d(1.))
    reference = Path(PACKAGE).relative_to(REPO_ROOT)
    relative = Path(*(['..']*len(OUTPUT.parent.relative_to(REPO_ROOT).parts))) / reference
    for name, (part, pivot) in PARTS.items():
        frame = root if not name else UsdGeom.Xform.Define(stage, f'/World/garbage_bin/{name}')
        if name:
            frame.AddTransformOp().Set(Gf.Matrix4d(1.).SetTranslate(Gf.Vec3d(*pivot)))
        geom = UsdGeom.Xform.Define(stage, frame.GetPath().AppendChild('geom'))
        # Row vectors: package point -> rotate 180 deg about z -> subtract the body frame origin.
        geom.AddTransformOp().Set(Gf.Matrix4d(1.).SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 180.))
                                  * Gf.Matrix4d(1.).SetTranslate(-Gf.Vec3d(*pivot)))
        geom.GetPrim().GetReferences().AddReference(str(relative))
        assembly = geom.GetPath().AppendChild('Assembly')
        for other in ('Body_STEP', 'EKO_low_relief_logo', *MOVING):
            if other != part and not (part == 'Body_STEP' and other == 'EKO_low_relief_logo'):
                stage.GetPrimAtPath(assembly.AppendChild(other)).SetActive(False)
        stage.GetPrimAtPath(geom.GetPath().AppendChild('Joints')).SetActive(False)
        for prim in Usd.PrimRange(stage.GetPrimAtPath(geom.GetPath())):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
    stage.GetRootLayer().Save()
    print(OUTPUT)


if __name__ == '__main__':
    main()
