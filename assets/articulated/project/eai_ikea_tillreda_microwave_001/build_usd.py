"""Build `articulated:project:eai_ikea_tillreda_microwave_001`: the team's IKEA TILLREDA microwave as a hinged asset.

The package (assets/bundles/user/ikea_tillreda_microwave_001/teammate_package_20261023) is referenced unchanged: its
physics-free visual layer asset/microwave_runtime_closed.usdc, so the package's own preview physics layer (door body,
kinematic anchor, hinge, no colliders) is not composed in. This builder authors
- a cabinet body (whole package without the door) and a door body (the package door re-expressed about its hinge),
  joined by `door_hinge` about +z, 0 deg closed, -90 deg open (the package's sign and limits);
- box colliders measured from the package cavity mesh (floor, ceiling, left and back walls, control section), a
  cylinder for the glass turntable and a slab for the door, all `purpose = guide`;
- used, not spotless, whites (user, 2026-10-25): the white steel and ABS meshes rebound to materials whose diffuse and
  roughness textures are baked from a CC0 smudge mask (ambientCG SurfaceImperfections015); base colours lowered from the
  package's photo fit to match the scanned whites of eai_room_fridge_001 under the scene lights;
- primvars:enableFastRefractionShadow on the OmniGlass meshes (assets/GAUSSIAN_SCENES.md section 8).
Frame: the package's: origin at the floor centre, front (door) plane y = -0.154, hinge on the left seen from the front.

    PYTHONPATH=src .venv_sim/bin/python -I assets/articulated/project/eai_ikea_tillreda_microwave_001/build_usd.py
"""
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ASSET_DIR = Path(__file__).resolve().parent
REPO = ASSET_DIR.parents[3]
PACKAGE = REPO/'assets/bundles/user/ikea_tillreda_microwave_001/teammate_package_20261023'
VISUAL = PACKAGE/'asset/microwave_runtime_closed.usdc'
DOOR_PATH = '/Microwave/Door_PREVIEW_pivot___NOT_measured'
HINGE = (-0.21035, -0.1384575, 0.)  # package DoorHinge localPos0 (asset_info.json: hinge depth not measured)
LIMITS_DEG = (-105., 0.)  # open stop: the package's -90 deg is its inspection pose; replays of real episode 78 need
# 105 deg for the recorded hand to pass the open door (2026-10-25; the real stop is not measured yet)
HINGE_DAMPING_NMS_PER_RAD = 0.035  # package motion/parameters.json hinge_viscous_Nms_per_rad
CABINET_MASS_KG = 10.  # estimate; not measured
DOOR = {'path': DOOR_PATH, 'mass_kg': 1., 'com_m': (0.16883126, 0.007978741, 0.134478),  # package door body
        'inertia': (0.0045739543, 0.014559962, 0.010140034)}
# Package frame, from rays through the cabinet mesh (build_report.json): cavity x -0.215..0.091, z 0.040..0.245,
# back 0.169; outer shell x +-0.2197, top 0.2546; front plane -0.154; control section x 0.091..0.220.
CABINET_BOXES = {
    'floor': ([-.2197, -.154, .002], [.0914, .1694, .040]),
    'ceiling': ([-.2197, -.154, .245], [.0914, .1694, .2546]),
    'wall_left': ([-.2197, -.154, .040], [-.2125, .1694, .245]),
    'wall_back': ([-.2125, .163, .040], [.0914, .1694, .245]),
    'control_section': ([.0914, -.154, .002], [.2197, .1694, .2546]),
}
TURNTABLE = {'centre': (-.047, .0125), 'radius_m': .127, 'z_m': (.048, .054)}
DOOR_SLAB = ([-.218, -.154, .016], [.135, -.124, .253])
FRICTION = {'static': 0.5, 'dynamic': 0.4, 'restitution': 0.0}
WHITES = {  # package material name prefix: worn copy (package: steel 0.78/0.775/0.75 clearcoat .23, ABS 0.82/0.81/0.785)
    'White_coated_steel': {'name': 'worn_white_coated_steel', 'base': (0.668, 0.636, 0.578), 'clearcoat': 0.05},
    'Ivory_white_ABS': {'name': 'worn_ivory_white_abs', 'base': (0.703, 0.665, 0.604), 'clearcoat': 0.05},
}
WEAR_SOURCE = ASSET_DIR/'textures/source/SurfaceImperfections015_1K-JPG_Opacity.jpg'
WEAR = {'stretch_percentiles': (20, 98), 'gamma': 1.2, 'dirt': (0.22, 0.26, 0.34), 'roughness': (0.35, 0.35),
        'uv_scale': 0.1}  # mask stretched to 0-1; diffuse = base*(1 - dirt*m); roughness = r0 + r1*m; package UVs are inches


def lin_to_srgb(v):
    v = np.clip(v, 0, 1)
    return np.where(v <= .0031308, 12.92*v, 1.055*v**(1/2.4)-.055)


def bake_wear():
    """Diffuse and roughness textures from the smudge mask (UsdUVTexture scale/bias showed no effect under OVRTX)."""
    g = np.asarray(Image.open(WEAR_SOURCE).convert('L')).astype(float)/255
    lo, hi = np.percentile(g, WEAR['stretch_percentiles'])
    m = np.clip((g-lo)/(hi-lo), 0, 1)**WEAR['gamma']
    files = {}
    for spec in WHITES.values():
        linear = np.asarray(spec['base'])*(1-np.asarray(WEAR['dirt'])*m[..., None])
        files[spec['name']] = ASSET_DIR/f"textures/{spec['name']}_diffuse.png"
        Image.fromarray((lin_to_srgb(linear)*255).round().astype(np.uint8)).save(files[spec['name']])
    files['roughness'] = ASSET_DIR/'textures/worn_roughness.png'
    Image.fromarray(((WEAR['roughness'][0]+WEAR['roughness'][1]*m)*255).round().astype(np.uint8)).save(files['roughness'])
    return files, {'mask_mean': round(float(m.mean()), 3), 'mask_std': round(float(m.std()), 3)}


def worn_material(stage, path, spec, files):
    material = UsdShade.Material.Define(stage, path)
    surface = UsdShade.Shader.Define(stage, path+'/surface')
    surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('clearcoat', Sdf.ValueTypeNames.Float).Set(spec['clearcoat'])
    reader = UsdShade.Shader.Define(stage, path+'/st')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    for key, kind, output, file, space in [('diffuseColor', Sdf.ValueTypeNames.Color3f, 'rgb', files[spec['name']], 'sRGB'),
                                           ('roughness', Sdf.ValueTypeNames.Float, 'r', files['roughness'], 'raw')]:
        texture = UsdShade.Shader.Define(stage, f'{path}/{key}_texture')
        texture.CreateIdAttr('UsdUVTexture')
        texture.CreateInput('file', Sdf.ValueTypeNames.Asset).Set('./'+file.relative_to(ASSET_DIR).as_posix())
        texture.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(space)
        texture.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        texture.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        texture.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        texture.CreateOutput(output, Sdf.ValueTypeNames.Float3 if output == 'rgb' else Sdf.ValueTypeNames.Float)
        surface.CreateInput(key, kind).ConnectToSource(texture.ConnectableAPI(), output)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    return material


def box(stage, path, lo, hi, material):
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.)
    lo, hi = np.asarray(lo), np.asarray(hi)
    cube.AddTranslateOp().Set(Gf.Vec3d(*((lo+hi)/2)))
    cube.AddScaleOp().Set(Gf.Vec3f(*(hi-lo)))
    guide(cube, material)


def guide(geom, material):
    geom.CreatePurposeAttr(UsdGeom.Tokens.guide)
    geom.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(material, UsdShade.Tokens.fallbackStrength, 'physics')


def body(stage, path, offset, mass, com=None, inertia=None, size=None):
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*offset))
    UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
    api = UsdPhysics.MassAPI.Apply(xf.GetPrim())
    api.CreateMassAttr(mass)
    if com is not None:
        api.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    if inertia is None:
        s = np.asarray(size)
        inertia = mass*(s[[1, 0, 0]]**2+s[[2, 2, 1]]**2)/12
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*inertia))
    return xf


def appearance(stage, source, visual_root, shown, worn):
    """Rebind white meshes and subsets shown under `visual_root`, scale their UVs, mark glass."""
    counts = {'rebound': 0, 'uv_scaled': 0, 'glass': 0}
    scaled = set()
    for prim in source.Traverse():
        path = str(prim.GetPath())
        if not shown(path) or not (prim.IsA(UsdGeom.Mesh) or prim.IsA(UsdGeom.Subset)):
            continue
        target = visual_root+path[len('/Microwave'):]
        bound = UsdShade.MaterialBindingAPI(prim).GetDirectBindingRel().GetTargets()
        prefix = next((p for p in WHITES if bound and bound[0].name.startswith(p)), None)
        if prefix:
            UsdShade.MaterialBindingAPI.Apply(stage.OverridePrim(target)).Bind(worn[prefix])
            counts['rebound'] += 1
            mesh = prim if prim.IsA(UsdGeom.Mesh) else prim.GetParent()
            st = UsdGeom.PrimvarsAPI(mesh).GetPrimvar('st')
            if st and str(mesh.GetPath()) not in scaled:  # these meshes' other materials are untextured
                over = stage.OverridePrim(visual_root+str(mesh.GetPath())[len('/Microwave'):])
                UsdGeom.PrimvarsAPI(over).CreatePrimvar('st', st.GetTypeName(), st.GetInterpolation()).Set(
                    Vt.Vec2fArray.FromNumpy((np.asarray(st.Get())*WEAR['uv_scale']).astype(np.float32)))
                scaled.add(str(mesh.GetPath()))
                counts['uv_scaled'] += 1
        if prim.IsA(UsdGeom.Mesh):
            material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
            if material and any('Glass' in str(s.GetAttribute('info:mdl:sourceAsset').Get())
                                for s in Usd.PrimRange(material.GetPrim()) if s.GetAttribute('info:mdl:sourceAsset')):
                stage.OverridePrim(target).CreateAttribute('primvars:enableFastRefractionShadow', Sdf.ValueTypeNames.Bool).Set(True)
                counts['glass'] += 1
    return counts


def main():
    manifest = json.loads((PACKAGE/'manifest.json').read_text())
    bad = [f['path'] for f in manifest['files'] if hashlib.sha256((PACKAGE/f['path']).read_bytes()).hexdigest() != f['sha256']]
    if bad:
        raise ValueError(f'Package files differ from its manifest: {bad}')
    files, wear_stats = bake_wear()
    source = Usd.Stage.Open(str(VISUAL))
    pivot = np.array(UsdGeom.Xformable(source.GetPrimAtPath(DOOR['path'])).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation())
    if np.abs(pivot-HINGE).max() > 1e-5:
        raise ValueError(f'Door pivot {pivot} differs from the package hinge {HINGE}')
    stage = Usd.Stage.CreateNew(str(ASSET_DIR/'eai_ikea_tillreda_microwave_001.usda'))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/microwave'); stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())
    visual_ref = os.path.relpath(VISUAL, ASSET_DIR)
    worn = {prefix: worn_material(stage, f"/microwave/Looks/{spec['name']}", spec, files) for prefix, spec in WHITES.items()}
    physics_material = UsdShade.Material.Define(stage, '/microwave/PhysicsMaterial')
    api = UsdPhysics.MaterialAPI.Apply(physics_material.GetPrim())
    api.CreateStaticFrictionAttr(FRICTION['static']); api.CreateDynamicFrictionAttr(FRICTION['dynamic'])
    api.CreateRestitutionAttr(FRICTION['restitution'])

    # Cabinet: the whole package without its door.
    body(stage, '/microwave/cabinet', [0., 0., 0.], CABINET_MASS_KG, com=(0., .008, .127), size=(.44, .324, .255))
    cabinet_visual = UsdGeom.Xform.Define(stage, '/microwave/cabinet/visual')
    cabinet_visual.GetPrim().GetReferences().AddReference(visual_ref, '/Microwave')
    stage.OverridePrim('/microwave/cabinet/visual'+DOOR['path'][len('/Microwave'):]).SetActive(False)
    in_door = lambda p: p == DOOR['path'] or p.startswith(DOOR['path']+'/')
    cabinet_counts = appearance(stage, source, '/microwave/cabinet/visual', lambda p: not in_door(p), worn)
    for name, (lo, hi) in CABINET_BOXES.items():
        box(stage, f'/microwave/cabinet/collision/{name}', lo, hi, physics_material)
    turntable = UsdGeom.Cylinder.Define(stage, '/microwave/cabinet/collision/turntable')
    turntable.CreateAxisAttr('Z'); turntable.CreateRadiusAttr(TURNTABLE['radius_m'])
    turntable.CreateHeightAttr(TURNTABLE['z_m'][1]-TURNTABLE['z_m'][0])
    turntable.AddTranslateOp().Set(Gf.Vec3d(*TURNTABLE['centre'], sum(TURNTABLE['z_m'])/2))
    guide(turntable, physics_material)

    # Door: the package door only, re-expressed about the hinge.
    body(stage, '/microwave/door', HINGE, DOOR['mass_kg'], com=DOOR['com_m'], inertia=DOOR['inertia'])
    door_visual = UsdGeom.Xform.Define(stage, '/microwave/door/visual')
    door_visual.AddTranslateOp().Set(Gf.Vec3d(*(-np.asarray(HINGE))))
    door_visual.GetPrim().GetReferences().AddReference(visual_ref, '/Microwave')
    for child in source.GetPrimAtPath('/Microwave').GetChildren():
        # Keep children without geometry: the package's materials live in the Scope /Microwave/_materials.
        if str(child.GetPath()) != DOOR['path'] and any(p.IsA(UsdGeom.Gprim) for p in Usd.PrimRange(child)):
            stage.OverridePrim('/microwave/door/visual'+str(child.GetPath())[len('/Microwave'):]).SetActive(False)
    door_counts = appearance(stage, source, '/microwave/door/visual', in_door, worn)
    box(stage, '/microwave/door/collision/slab', np.asarray(DOOR_SLAB[0])-HINGE, np.asarray(DOOR_SLAB[1])-HINGE, physics_material)

    joint = UsdPhysics.RevoluteJoint.Define(stage, '/microwave/door_hinge')
    joint.CreateBody0Rel().SetTargets(['/microwave/cabinet'])
    joint.CreateBody1Rel().SetTargets(['/microwave/door'])
    joint.CreateAxisAttr('Z')
    joint.CreateLocalPos0Attr(Gf.Vec3f(*HINGE))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0.))
    joint.CreateLowerLimitAttr(LIMITS_DEG[0])
    joint.CreateUpperLimitAttr(LIMITS_DEG[1])
    drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), 'angular')
    drive.CreateStiffnessAttr(0.)
    drive.CreateDampingAttr(HINGE_DAMPING_NMS_PER_RAD*math.pi/180)  # USD angular drive gains are per degree
    stage.GetRootLayer().Save()
    report = {'package_manifest_checked': len(manifest['files']), 'visual_layer': str(VISUAL.relative_to(REPO)),
              'hinge_m': HINGE, 'limits_deg': LIMITS_DEG, 'hinge_damping_Nms_per_rad': HINGE_DAMPING_NMS_PER_RAD,
              'masses_kg': {'cabinet': CABINET_MASS_KG, 'door': DOOR['mass_kg']}, 'cavity_m': {'x': [-.215, .0914], 'y': [-.139, .1689],
              'z': [.040, .245]}, 'turntable': TURNTABLE, 'cabinet_colliders': len(CABINET_BOXES)+1,
              'appearance': {'cabinet': cabinet_counts, 'door': door_counts, 'wear_mask': wear_stats, 'wear': WEAR,
                             'whites': WHITES}}
    (ASSET_DIR/'build_report.json').write_text(json.dumps(report, indent=1)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    main()
