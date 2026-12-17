"""Build `object:project:eai_b3_desk_75cm_001`: the team's B3 75 cm desk, matched to the scanned twin desk in eai.

The package (assets/bundles/user/b3_desk_75cm_001/teammate_package_20261016) is referenced unchanged. Appearance was
fitted on 2026-10-25 against the scanned workstation desk of eai_room_fridge_001 under the scene's lights (the user:
both desks are the same colour), evaluation/runners/eai_microwave_layout_stills.py:
- top veneer: textures/desk_wood_scan_matched.png = the package texture in linear RGB with its grain contrast reduced
  to CONTRAST about the mean, times GAIN (rendered top 232/203/145 vs the scan's 231/202/147);
- top edges (package material A2 laminated_edge, 0.71/0.52/0.32, rendered pale): EDGE_DIFFUSE (177/143/101 vs 168/142/101);
- the modesty panel (Cube_002) hidden: the scanned twin shows the wall under its top;
- the veneer matte (VENEER, 2026-11-13): the package's Principled BSDF (roughness 0.37 and 0.51, specular 0.5)
  mirrored the room's lights at a robot chest camera's grazing view, the top reading grey-white whatever its texture
  (task b4, evaluation/runners/task_data/b4/20261111_real_vs_sim); the real top is a matte light wood.
Rigid body with box colliders for the top, the two columns, feet and the frame under the top.

    PYTHONPATH=src .venv_sim/bin/python -I assets/objects/project/eai_b3_desk_75cm_001/build_usd.py
"""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

ASSET_DIR = Path(__file__).resolve().parent
REPO = ASSET_DIR.parents[3]
PACKAGE = REPO/'assets/bundles/user/b3_desk_75cm_001/teammate_package_20261016'
GAIN = (0.6571, 0.3714, 0.1861)
CONTRAST = 0.35
EDGE_DIFFUSE = (0.265, 0.164, 0.084)
VENEER = dict(roughness=.8, specular=.3)  # the veneer's Principled BSDF inputs (matte, as the real top)
HIDDEN = ['Cube_002']
MASS_KG = 30.  # estimate for a 120 x 75 cm height-adjustable desk; not measured
FRICTION = {'static': 0.5, 'dynamic': 0.4, 'restitution': 0.0}
# Package frame (origin at the floor centre, the modesty panel side at +y), measured from the package meshes.
COLLIDERS = {
    'top': ([-.60, -.375, .725], [.60, .375, .750]),
    'column_left': ([-.52, -.075, .04], [-.41, .08, .67]),
    'column_right': ([.41, -.075, .04], [.52, .08, .67]),
    'foot_left': ([-.51, -.34, 0.], [-.42, .34, .04]),
    'foot_right': ([.42, -.34, 0.], [.51, .34, .04]),
    'frame_left': ([-.54, -.32, .67], [-.39, .32, .725]),
    'frame_right': ([.39, -.32, .67], [.54, .32, .725]),
    'rail_front': ([-.42, -.28, .68], [.42, -.25, .72]),
    'rail_back': ([-.42, .25, .68], [.42, .28, .72]),
}


def lin(x):
    x = x/255.
    return np.where(x <= .04045, x/12.92, ((x+.055)/1.055)**2.4)


def srgb(v):
    v = np.clip(v, 0, 1)
    return 255*np.where(v <= .0031308, 12.92*v, 1.055*v**(1/2.4)-.055)


def matched_texture():
    tex = lin(np.asarray(Image.open(PACKAGE/'textures/desk_wood.png').convert('RGB')).astype(float))
    mean = tex.reshape(-1, 3).mean(0)
    out = srgb((mean+CONTRAST*(tex-mean))*np.asarray(GAIN))
    (ASSET_DIR/'textures').mkdir(exist_ok=True)
    path = ASSET_DIR/'textures/desk_wood_scan_matched.png'
    Image.fromarray(out.round().astype(np.uint8)).save(path)
    return path, out.reshape(-1, 3).mean(0)


def box(stage, path, lo, hi, material):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.)
    lo, hi = np.asarray(lo), np.asarray(hi)
    cube.AddTranslateOp().Set(Gf.Vec3d(*((lo+hi)/2)))
    cube.AddScaleOp().Set(Gf.Vec3f(*(hi-lo)))
    cube.CreatePurposeAttr(UsdGeom.Tokens.guide)
    cube.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material, UsdShade.Tokens.fallbackStrength, 'physics')


def main():
    texture, texture_mean = matched_texture()
    source = Usd.Stage.Open(str(PACKAGE/'desk_75cm.usdc'))
    stage = Usd.Stage.CreateNew(str(ASSET_DIR/'eai_b3_desk_75cm_001.usda'))
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/Desk'); stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass.CreateMassAttr(MASS_KG)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0., 0., .45))
    size = np.array([1.2, .75, .75])
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*(MASS_KG*(size[[1, 0, 0]]**2+size[[2, 2, 1]]**2)/12)))
    visual = UsdGeom.Xform.Define(stage, '/Desk/visual')
    visual.GetPrim().GetReferences().AddReference(os.path.relpath(PACKAGE/'desk_75cm.usdc', ASSET_DIR), '/root')
    replaced = edged = matte = 0
    for prim in source.Traverse():
        path = '/Desk/visual'+str(prim.GetPath())[len('/root'):]
        if prim.IsA(UsdShade.Shader) and UsdShade.Shader(prim).GetIdAttr().Get() == 'UsdUVTexture':
            file = prim.GetAttribute('inputs:file').Get()
            if file and Path(file.path).name == 'desk_wood.png':
                stage.OverridePrim(path).CreateAttribute('inputs:file', Sdf.ValueTypeNames.Asset).Set(
                    './'+texture.relative_to(ASSET_DIR).as_posix())
                replaced += 1
                surface = prim.GetParent().GetChild('Principled_BSDF')
                if surface:
                    surface_path = '/Desk/visual'+str(surface.GetPath())[len('/root'):]
                    for name, value in VENEER.items():
                        stage.OverridePrim(surface_path).CreateAttribute(f'inputs:{name}', Sdf.ValueTypeNames.Float).Set(value)
                    matte += 1
        if (prim.IsA(UsdShade.Shader) and UsdShade.Shader(prim).GetIdAttr().Get() == 'UsdPreviewSurface'
                and prim.GetParent().GetName().startswith('A2')):
            stage.OverridePrim(path).CreateAttribute('inputs:diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*EDGE_DIFFUSE))
            edged += 1
        if prim.GetName() in HIDDEN:
            stage.OverridePrim(path).CreateAttribute('visibility', Sdf.ValueTypeNames.Token).Set(UsdGeom.Tokens.invisible)
    if replaced != 2 or edged != 1 or matte != 2:
        raise ValueError(f'Expected 2 desk_wood textures, 1 A2 shader and 2 veneer BSDFs, found {replaced}, {edged}, {matte}')
    physics_material = UsdShade.Material.Define(stage, '/Desk/PhysicsMaterial')
    api = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    api.CreateStaticFrictionAttr(FRICTION['static']); api.CreateDynamicFrictionAttr(FRICTION['dynamic'])
    api.CreateRestitutionAttr(FRICTION['restitution'])
    for name, (lo, hi) in COLLIDERS.items():
        box(stage, f'/Desk/collision/{name}', lo, hi, physics_material)
    stage.GetRootLayer().Save()
    report = {'package': str(PACKAGE.relative_to(REPO)), 'texture': str(texture.relative_to(REPO)),
              'texture_mean_srgb': [round(float(v), 1) for v in texture_mean], 'gain_linear': GAIN, 'grain_contrast': CONTRAST,
              'edge_diffuse_linear': EDGE_DIFFUSE, 'veneer': VENEER, 'hidden': HIDDEN, 'mass_kg': MASS_KG, 'colliders': len(COLLIDERS)}
    (ASSET_DIR/'build_report.json').write_text(json.dumps(report, indent=1)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
