"""Add metric rigid bodies and simplified collisions to Blender USD exports."""

from __future__ import annotations

import json
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
SPECS = json.loads((ROOT / "specs.json").read_text())


# Colliders use the guide purpose: Newton draws default-purpose colliders, and a collider
# coincident with the visual mesh z-fights in camera images (palette speckles).


def add_box(stage, body, name, size, position):
    xform = UsdGeom.Xform.Define(stage, f"{body}/physics/{name}")
    xform.AddTranslateOp().Set(Gf.Vec3d(*position))
    xform.AddScaleOp().Set(Gf.Vec3f(*size))
    cube = UsdGeom.Cube.Define(stage, f"{body}/physics/{name}/shape")
    cube.CreateSizeAttr(1.0)
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())


def add_wedge(stage, body, size):
    x, y, z = size[0] / 2, size[1] / 2, size[2]
    points = [(-x,-y,0), (x,-y,0), (x,y,0), (-x,y,0),
              (-x,-y,z), (x,-y,z), (x,y,z*0.28), (-x,y,z*0.28)]
    faces = [(3,2,1,0), (0,1,5,4), (1,2,6,5), (2,3,7,6),
             (3,0,4,7), (4,5,6,7)]
    mesh = UsdGeom.Mesh.Define(stage, f"{body}/physics/collision_wedge")
    mesh.CreatePointsAttr([Gf.Vec3f(*p) for p in points])
    mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
    mesh.CreateFaceVertexIndicesAttr([i for face in faces for i in face])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr().Set("convexHull")


def decorate(stage, name, spec):
    root = stage.GetDefaultPrim()
    if not root:
        raise ValueError(f"Missing default USD prim for {name}")
    body = root.GetPath().pathString
    kind = spec["kind"]
    sx, sy, sz = spec["size_m"]
    mass = spec["mass_kg"]
    color = Gf.Vec3f(*spec["color"])

    # Keep flat display colors for the OpenGL viewer. USD/GLB retain the image textures.
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Gprim) and "collision" not in prim.GetName().lower():
            UsdGeom.Gprim(prim).CreateDisplayColorAttr().Set([color])

    UsdPhysics.RigidBodyAPI.Apply(root)
    mass_api = UsdPhysics.MassAPI.Apply(root)
    mass_api.CreateMassAttr(mass)
    if kind in {"tennis", "pingpong"}:
        radius = sx / 2
        center = (0.,0.,radius)
        inertia = (0.4*mass*radius**2,)*3
        ball = UsdGeom.Sphere.Define(stage, f"{body}/physics/collision_sphere")
        ball.CreateRadiusAttr(radius)
        ball.AddTranslateOp().Set(Gf.Vec3d(*center))
        ball.CreatePurposeAttr(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
    else:
        center = (0.,0.,sz/2)
        inertia = (mass*(sy**2+sz**2)/12,
                    mass*(sx**2+sz**2)/12,
                    mass*(sx**2+sy**2)/12)
        kind = spec["kind"]
        if kind in {"cube", "brick"}:
            add_box(stage, body, "collision_box", (sx,sy,sz), (0.,0.,sz/2))
        elif kind == "step":
            add_box(stage, body, "collision_lower", (sx,sy,sz/2), (0.,0.,sz/4))
            add_box(stage, body, "collision_upper", (sx/2,sy,sz/2), (-sx/4,0.,3*sz/4))
        elif kind == "wedge":
            add_wedge(stage, body, spec["size_m"])
        elif kind == "box":
            wall = (sx - spec["inner_size_m"][0]) / 2
            floor = sz - spec["inner_size_m"][2]
            add_box(stage, body, "collision_floor", (sx,sy,floor), (0.,0.,floor/2))
            add_box(stage, body, "collision_x_negative", (wall,sy,sz-floor), (-sx/2+wall/2,0.,(sz+floor)/2))
            add_box(stage, body, "collision_x_positive", (wall,sy,sz-floor), (sx/2-wall/2,0.,(sz+floor)/2))
            add_box(stage, body, "collision_y_negative", (sx-2*wall,wall,sz-floor), (0.,-sy/2+wall/2,(sz+floor)/2))
            add_box(stage, body, "collision_y_positive", (sx-2*wall,wall,sz-floor), (0.,sy/2-wall/2,(sz+floor)/2))
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*center))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    stage.GetRootLayer().Save()


def main():
    for name, spec in SPECS.items():
        path = PROJECT / name / f"{name}.usdc"
        stage = Usd.Stage.Open(str(path))
        if not stage:
            raise RuntimeError(f"Could not open {path}")
        decorate(stage, name, spec)
        print(f"Authored Newton rigid body: {name}")


if __name__ == "__main__":
    main()
