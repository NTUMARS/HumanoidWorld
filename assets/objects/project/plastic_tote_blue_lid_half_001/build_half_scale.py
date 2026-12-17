"""Derive the half-scale tote from plastic_tote_blue_lid_001.

Every length is scaled by 0.5 about the asset origin (bottom centre) and the
mass is halved, as requested for task a1. The diagonal inertia scales with
mass x length^2 (0.5 x 0.25). Static and dynamic friction are set to 1.5, an
operator-requested grasp aid, not a measured value; MuJoCo uses the larger
friction of each contact pair, so every tote contact uses 1.5. Render materials
are bound so Newton's warp camera uses the authored colours; it ignores
displayColor without a material.

Run from the repository root with the simulation environment:
    .venv_sim/bin/python assets/objects/project/plastic_tote_blue_lid_half_001/build_half_scale.py
"""
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / 'plastic_tote_blue_lid_001/alc6441_newton.usda'
OUTPUT = HERE / 'alc6441_half_newton.usda'
LENGTH_SCALE, MASS_SCALE = .5, .5
FRICTION = 1.5
COLORS = {'BodyAndLids': (0.08, 0.34, 0.76), 'Text': (0.88, 0.9, 0.94)}


def main():
    stage = Usd.Stage.Open(str(SOURCE))
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            points = UsdGeom.Mesh(prim).GetPointsAttr()
            points.Set([p * LENGTH_SCALE for p in points.Get()])
    box = stage.GetPrimAtPath('/Box')
    mass = box.GetAttribute('physics:mass')
    mass.Set(mass.Get() * MASS_SCALE)
    centre = box.GetAttribute('physics:centerOfMass')
    centre.Set(centre.Get() * LENGTH_SCALE)
    inertia = box.GetAttribute('physics:diagonalInertia')
    inertia.Set(inertia.Get() * (MASS_SCALE * LENGTH_SCALE ** 2))
    thickness = box.GetAttribute('material:wallThicknessM')
    thickness.Set(thickness.Get() * LENGTH_SCALE)
    physics_material = stage.GetPrimAtPath('/Box/PhysicsMaterial')
    for name in ('physics:staticFriction', 'physics:dynamicFriction'):
        physics_material.GetAttribute(name).Set(FRICTION)
    for name, color in COLORS.items():
        material = UsdShade.Material.Define(stage, f'/Box/Looks/{name}')
        shader = UsdShade.Shader.Define(stage, f'/Box/Looks/{name}/Shader')
        shader.CreateIdAttr('UsdPreviewSurface')
        shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.6)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        mesh = stage.GetPrimAtPath(f'/Box/Visual/{name}')
        UsdShade.MaterialBindingAPI.Apply(mesh).Bind(material)
    stage.GetRootLayer().Export(str(OUTPUT))


if __name__ == '__main__':
    main()
