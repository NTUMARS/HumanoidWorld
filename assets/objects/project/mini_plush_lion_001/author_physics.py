"""Add one rigid-body proxy to the Blender USD export and write a MuJoCo model."""

from __future__ import annotations

from pathlib import Path

from pxr import Gf, Usd, UsdGeom, UsdPhysics


ROOT = Path(__file__).resolve().parent
NAME = "mini_plush_lion_001"
MASS_KG = 0.030  # Initial engineering estimate, not a weighed product.


def main() -> None:
    stage = Usd.Stage.Open(str(ROOT / f"{NAME}.usdc"))
    if stage is None or not stage.GetDefaultPrim():
        raise RuntimeError("Blender USD export is missing or has no default prim")
    body = stage.GetDefaultPrim()
    root = body.GetPath().pathString
    UsdPhysics.RigidBodyAPI.Apply(body)
    mass = UsdPhysics.MassAPI.Apply(body)
    mass.CreateMassAttr(MASS_KG)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0.062))
    # Box inertia around a 70 x 65 x 125 mm occupied envelope.
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(4.96e-5, 5.13e-5, 2.28e-5))

    def collision_sphere(name: str, radius: float, center: tuple[float, float, float]) -> None:
        prim = UsdGeom.Sphere.Define(stage, f"{root}/physics/{name}")
        prim.CreateRadiusAttr(radius)
        prim.AddTranslateOp().Set(Gf.Vec3d(*center))
        prim.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(prim.GetPrim())

    torso = UsdGeom.Capsule.Define(stage, f"{root}/physics/torso_collision")
    torso.CreateAxisAttr().Set(UsdGeom.Tokens.z)
    torso.CreateRadiusAttr(0.023)
    torso.CreateHeightAttr(0.042)
    torso.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.051))
    torso.CreatePurposeAttr().Set(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(torso.GetPrim())
    collision_sphere("head_collision", 0.027, (0, 0, 0.096))
    collision_sphere("left_foot_collision", 0.012, (-0.015, -0.006, 0.012))
    collision_sphere("right_foot_collision", 0.012, (0.015, -0.006, 0.012))
    stage.GetRootLayer().Save()

    physics = ROOT / "physics"
    physics.mkdir(exist_ok=True)
    (physics / f"{NAME}.xml").write_text("""<mujoco model="mini_plush_lion_001">
  <compiler angle="radian" autolimits="true"/>
  <asset><mesh name="visual_mesh" file="../mini_plush_lion_001.obj"/></asset>
  <worldbody>
    <body name="mini_plush_lion_001" pos="0 0 0">
      <freejoint/>
      <inertial pos="0 0 0.062" mass="0.030" diaginertia="4.96e-5 5.13e-5 2.28e-5"/>
      <geom name="visual" type="mesh" mesh="visual_mesh" contype="0" conaffinity="0" density="0" rgba="0.66 0.38 0.14 1"/>
      <geom name="torso_collision" type="capsule" fromto="0 0 0.030 0 0 0.072" size="0.023" density="0" friction="0.9 0.04 0.01"/>
      <geom name="head_collision" type="sphere" pos="0 0 0.096" size="0.027" density="0" friction="0.9 0.04 0.01"/>
      <geom name="left_foot_collision" type="sphere" pos="-0.015 -0.006 0.012" size="0.012" density="0" friction="0.9 0.04 0.01"/>
      <geom name="right_foot_collision" type="sphere" pos="0.015 -0.006 0.012" size="0.012" density="0" friction="0.9 0.04 0.01"/>
    </body>
  </worldbody>
</mujoco>
""")
    print(f"Authored rigid-body proxies for {NAME}")


if __name__ == "__main__":
    main()
