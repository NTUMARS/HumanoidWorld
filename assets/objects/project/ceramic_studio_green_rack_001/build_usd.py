"""Build the fixed green steel rack for Ceramic Studio (owner request 2026-10-31).

Project-authored procedural geometry styled after the small green-painted steel rack standing
against the studio's south wall (square tubes, sheet-steel shelf pans with folded lips, a
diagonal side brace, a rail above the top shelf). It is sized for H2 + Sharpa: the top shelf
is at 1.05 m, H2's hip height. A side reach with the top-down bulb grasp there keeps the elbow
under the shoulder for the pregrasp, grasp and lift (2026-10-31 IK study: at 1.18 m only
elbow-behind-shoulder branches reach it; at 1.00 m and below no consistent branch exists).
The front of the rack faces local +Y.

Run explicitly with the simulator Python; task startup only loads the written USD:

    .venv_sim/bin/python assets/objects/project/ceramic_studio_green_rack_001/build_usd.py

* Visual: rounded-box meshes (2-3 mm edge radius, exact vertex normals) in a green enamel
  material (UsdPreviewSurface plus native OmniPBR), black plastic feet, and a few lathe-turned
  clay pots and bowls on the lower shelves as studio decor. Decor is visual only.
* Collision: one convex box per post, shelf pan, rail and brace (invisible guide meshes).
  The shelf pan colliders are solid from the folded lip's bottom edge to the shelf surface.
* One fixed rigid body (``add_fixed_objects``); its mass and inertia are placeholders.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent
ROOT = ASSET_DIR.parents[3]
OUTPUT = ASSET_DIR / 'ceramic_studio_green_rack.usda'
ROOT_PRIM = '/GreenRack'

# Overall dimensions (metres). Local frame: origin at the floor centre, +X along the width,
# +Y toward the open front, +Z up.
WIDTH_M = .80
DEPTH_M = .36
POST_M = .030               # square tube
FOOT_M = .012               # black plastic foot cap under each post
SHELF_TOPS_M = (.10, .415, .73, 1.05)
PAN_LIP_M = .025            # folded lip depth below each shelf surface
PLATE_M = .004
LIP_THICKNESS_M = .003
BACK_POST_TOP_M = 1.17      # back posts carry the rail above the top shelf; front posts stop at it
RAIL_M = .020
BRACE_SECTION_M = (.025, .004)  # flat bar
EDGE_RADIUS_M = .0025

# Linear-space surface colours. Enamel green matched by eye to the studio's existing rack.
GREEN_ENAMEL = dict(color=(.012, .118, .040), roughness=.42)
BLACK_PLASTIC = dict(color=(.012, .012, .012), roughness=.6)
TERRACOTTA = dict(color=(.40, .14, .065), roughness=.88)
CREAM_GLAZE = dict(color=(.72, .66, .54), roughness=.22)
DARK_GLAZE = dict(color=(.035, .040, .045), roughness=.28)
CELADON_GLAZE = dict(color=(.30, .42, .36), roughness=.2)

MASS_KG = 14.
CENTER_OF_MASS_M = (0., 0., .56)
# Fixed-body placeholder, strictly descending like the studio table's (identity principal frame).
DIAGONAL_INERTIA_KG_M2 = (2.32, 1.72, .90)
FRICTION = .6


def fingerprint(path: Path) -> dict:
    path = Path(path).resolve(strict=True)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                size_bytes=path.stat().st_size)


def oriented_hull(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Outward-oriented triangle hull; returns the used point indices and triangles."""
    from scipy.spatial import ConvexHull
    result = ConvexHull(points)
    faces = result.simplices.copy()
    tri = points[faces]
    normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    inward = np.einsum('ij,ij->i', normals, result.equations[:, :3]) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    used, inverse = np.unique(faces, return_inverse=True)
    return used, inverse.reshape(-1, 3).astype(np.int32)


def rounded_box(size, radius=EDGE_RADIUS_M, steps=2) -> tuple[np.ndarray, np.ndarray]:
    """Points and exact normals of a box with rounded edges (Minkowski box + sphere), centred at 0."""
    size = np.asarray(size, float)
    radius = min(radius, .45 * size.min())
    core = size / 2. - radius
    grid = np.array([(i, j, k) for i in range(steps + 1) for j in range(steps + 1) for k in range(steps + 1)
                     if (i, j, k) != (0, 0, 0)], float)
    directions = np.unique(np.round(grid / np.linalg.norm(grid, axis=1, keepdims=True), 9), axis=0)
    points, normals = [], []
    for signs in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
        d = directions * signs
        points.append(core * signs + radius * d)
        normals.append(d)
    points, normals = np.vstack(points), np.vstack(normals)
    points, index = np.unique(np.round(points, 9), axis=0, return_index=True)
    return points, normals[index]


def lathe(profile, segments=48) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Surface of revolution about +Z of a (radius, z) polyline; smooth vertex normals."""
    profile = np.asarray(profile, float)
    angles = np.linspace(0., 2. * np.pi, segments, endpoint=False)
    tangent = np.gradient(profile, axis=0)
    normal_2d = np.c_[tangent[:, 1], -tangent[:, 0]]
    normal_2d /= np.maximum(np.linalg.norm(normal_2d, axis=1, keepdims=True), 1e-12)
    points, normals = [], []
    for a in angles:
        c, s = np.cos(a), np.sin(a)
        points.append(np.c_[profile[:, 0] * c, profile[:, 0] * s, profile[:, 1]])
        normals.append(np.c_[normal_2d[:, 0] * c, normal_2d[:, 0] * s, normal_2d[:, 1]])
    points, normals = np.vstack(points), np.vstack(normals)
    rows = len(profile)
    faces = []
    for k in range(segments):
        a, b = k * rows, ((k + 1) % segments) * rows
        for i in range(rows - 1):
            faces += [(a + i, a + i + 1, b + i + 1), (a + i, b + i + 1, b + i)]
    return points, normals, np.asarray(faces, np.int32)


def define_material(stage, name: str, spec: dict):
    """UsdPreviewSurface with a native OmniPBR output carrying the same constants."""
    from pxr import Gf, Sdf, UsdShade
    material = UsdShade.Material.Define(stage, f'{ROOT_PRIM}/materials/{name}')
    surface = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('surface'))
    surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*spec['color']))
    surface.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(spec['roughness']))
    surface.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')
    mdl = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('mdl'))
    mdl.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'), 'mdl')
    mdl.SetSourceAssetSubIdentifier('OmniPBR', 'mdl')
    mdl.CreateInput('diffuse_color_constant', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*spec['color']))
    mdl.CreateInput('reflection_roughness_constant', Sdf.ValueTypeNames.Float).Set(float(spec['roughness']))
    mdl.CreateInput('metallic_constant', Sdf.ValueTypeNames.Float).Set(0.)
    mdl.CreateInput('specular_level', Sdf.ValueTypeNames.Float).Set(.5)
    mdl.CreateOutput('out', Sdf.ValueTypeNames.Token).GetAttr().SetMetadata('renderType', 'material')
    material.CreateSurfaceOutput('mdl').ConnectToSource(mdl.ConnectableAPI(), 'out')
    return material


def visual_mesh(stage, path: str, points, normals, faces, material) -> None:
    from pxr import UsdGeom, UsdShade, Vt
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(points, np.float32)))
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(faces, np.int32).ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDoubleSidedAttr(False)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)


def transform(points, rotation=None, offset=(0., 0., 0.)):
    points = np.asarray(points, float)
    if rotation is not None:
        points = points @ np.asarray(rotation, float).T
    return points + np.asarray(offset, float)


def box_part(stage, path, size, centre, material, rotation=None, radius=EDGE_RADIUS_M) -> None:
    points, normals = rounded_box(size, radius)
    used, faces = oriented_hull(points)
    visual_mesh(stage, path, transform(points[used], rotation, centre), transform(normals[used], rotation),
                faces, material)


def collider(stage, path: str, size, centre, physics_material, rotation=None) -> dict:
    """Invisible convex box collider (guide purpose), the bulb socket's collider convention."""
    from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade, Vt
    half = np.asarray(size, float) / 2.
    corners = np.array([(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float) * half
    used, faces = oriented_hull(corners)
    vertices = transform(corners[used], rotation, centre)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePurposeAttr(UsdGeom.Tokens.guide)
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
    mesh.GetPrim().CreateAttribute('newton:maxHullVertices', Sdf.ValueTypeNames.Int).Set(len(vertices))
    for name in ('newton:contactGap', 'newton:contactMargin'):
        mesh.GetPrim().CreateAttribute(name, Sdf.ValueTypeNames.Float).Set(0.)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(physics_material, materialPurpose='physics')
    return dict(path=path, size_m=np.round(size, 4).tolist(), centre_m=np.round(centre, 4).tolist(),
                bounds_m=[vertices.min(0).round(4).tolist(), vertices.max(0).round(4).tolist()])


def rotation_between(a, b) -> np.ndarray:
    """Rotation matrix taking unit vector a to unit vector b (not antiparallel)."""
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    v, c = np.cross(a, b), float(a @ b)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1. + c)


def bar_between(p0, p1, section, side_normal):
    """Size, centre and rotation of a flat bar from p0 to p1 whose wide face has the given normal."""
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    axis = (p1 - p0) / np.linalg.norm(p1 - p0)
    thin = np.asarray(side_normal, float) - axis * (axis @ side_normal)
    thin /= np.linalg.norm(thin)
    wide = np.cross(axis, thin)
    rotation = np.column_stack((axis, wide, thin))  # local x = length, y = width, z = thickness
    return (float(np.linalg.norm(p1 - p0)), section[0], section[1]), (p0 + p1) / 2., rotation


def frame_parts() -> list[dict]:
    """Every steel part: name, size, centre, optional rotation, whether it collides."""
    w, d, p = WIDTH_M / 2., DEPTH_M / 2., POST_M
    x_post, y_post = w - p / 2., d - p / 2.
    parts = []
    for name, x, y in (('front_left', -x_post, y_post), ('front_right', x_post, y_post),
                       ('back_left', -x_post, -y_post), ('back_right', x_post, -y_post)):
        top = SHELF_TOPS_M[-1] if name.startswith('front') else BACK_POST_TOP_M
        parts.append(dict(name=f'post_{name}', size=(p, p, top - FOOT_M), centre=(x, y, FOOT_M + (top - FOOT_M) / 2.),
                          collide=True, collider_size=(p, p, top), collider_centre=(x, y, top / 2.)))
    for index, top in enumerate(SHELF_TOPS_M):
        parts.append(dict(name=f'shelf_{index}_plate', size=(WIDTH_M - .002, DEPTH_M - .002, PLATE_M),
                          centre=(0., 0., top - PLATE_M / 2.), collide=True,
                          collider_size=(WIDTH_M, DEPTH_M, PAN_LIP_M), collider_centre=(0., 0., top - PAN_LIP_M / 2.)))
        lip_z = top - PAN_LIP_M / 2.
        for side, size, centre in (
                ('front', (WIDTH_M - 2 * p, LIP_THICKNESS_M, PAN_LIP_M), (0., d - LIP_THICKNESS_M / 2., lip_z)),
                ('back', (WIDTH_M - 2 * p, LIP_THICKNESS_M, PAN_LIP_M), (0., -d + LIP_THICKNESS_M / 2., lip_z)),
                ('left', (LIP_THICKNESS_M, DEPTH_M - 2 * p, PAN_LIP_M), (-w + LIP_THICKNESS_M / 2., 0., lip_z)),
                ('right', (LIP_THICKNESS_M, DEPTH_M - 2 * p, PAN_LIP_M), (w - LIP_THICKNESS_M / 2., 0., lip_z))):
            parts.append(dict(name=f'shelf_{index}_lip_{side}', size=size, centre=centre, collide=False))
    rail_z = BACK_POST_TOP_M - RAIL_M / 2.
    parts.append(dict(name='rail_back', size=(WIDTH_M - 2 * p, RAIL_M, RAIL_M), centre=(0., -y_post, rail_z), collide=True))
    # One diagonal flat bar on each side in the middle bay, and a back X in the lowest bay.
    for side, x in (('left', -w - BRACE_SECTION_M[1] / 2.), ('right', w + BRACE_SECTION_M[1] / 2.)):
        size, centre, rotation = bar_between((x, -y_post, SHELF_TOPS_M[1] - PAN_LIP_M), (x, y_post, SHELF_TOPS_M[2] - PAN_LIP_M),
                                             BRACE_SECTION_M, (1., 0., 0.))
        parts.append(dict(name=f'brace_{side}', size=size, centre=centre, rotation=rotation, collide=True))
    y_back = -d - BRACE_SECTION_M[1] / 2.
    for index, (x0, x1) in enumerate(((-x_post, x_post), (x_post, -x_post))):
        offset = (0., -BRACE_SECTION_M[1] * index, 0.)  # the two bars of the X overlap face to face
        size, centre, rotation = bar_between(np.add((x0, y_back, SHELF_TOPS_M[0]), offset),
                                             np.add((x1, y_back, SHELF_TOPS_M[1] - PAN_LIP_M), offset),
                                             BRACE_SECTION_M, (0., 1., 0.))
        parts.append(dict(name=f'brace_back_{index}', size=size, centre=centre, rotation=rotation, collide=True))
    return parts


# Lathe profiles (radius, z) in metres from the base centre, outer wall up, rim, inner wall down.
POTS = {
    'flower_pot': [(0., 0.), (.050, 0.), (.054, .004), (.070, .118), (.077, .121), (.078, .136), (.072, .139),
                   (.066, .126), (.047, .016), (0., .014)],
    'vase': [(0., 0.), (.034, 0.), (.040, .006), (.056, .045), (.060, .085), (.050, .135), (.030, .175),
             (.028, .190), (.033, .205), (.027, .208), (.022, .192), (.024, .170), (.044, .130), (.052, .085),
             (.048, .045), (.030, .012), (0., .010)],
    'bowl': [(0., 0.), (.032, 0.), (.036, .004), (.058, .022), (.080, .052), (.084, .060), (.079, .061),
             (.054, .028), (.030, .010), (0., .008)],
    'cup': [(0., 0.), (.028, 0.), (.032, .004), (.038, .060), (.040, .085), (.035, .086), (.033, .062),
            (.027, .010), (0., .008)],
    'planter': [(0., 0.), (.085, 0.), (.090, .006), (.104, .150), (.112, .153), (.112, .165), (.104, .166),
                (.097, .152), (.081, .014), (0., .012)],
}
# Decor on the two lower shelves only; the top shelf stays clear for the task object.
DECOR = [
    dict(name='planter', pot='planter', material='terracotta', shelf=0, xy=(-.20, -.02)),
    dict(name='flower_pot', pot='flower_pot', material='terracotta', shelf=0, xy=(.16, .03)),
    dict(name='vase', pot='vase', material='cream_glaze', shelf=1, xy=(-.25, -.04)),
    dict(name='bowl_lower', pot='bowl', material='dark_glaze', shelf=1, xy=(.05, .01)),
    dict(name='bowl_upper', pot='bowl', material='celadon_glaze', shelf=1, xy=(.05, .01), stack=.034, scale=.86),
    dict(name='cup_0', pot='cup', material='cream_glaze', shelf=2, xy=(-.22, .04)),
    dict(name='cup_1', pot='cup', material='dark_glaze', shelf=2, xy=(-.13, .06)),
    dict(name='flower_pot_small', pot='flower_pot', material='terracotta', shelf=2, xy=(.20, -.03), scale=.72),
]


def build(output: Path = OUTPUT) -> dict:
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade
    from pxr import Usd
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, ROOT_PRIM).GetPrim()
    stage.SetDefaultPrim(root)
    UsdPhysics.RigidBodyAPI.Apply(root)
    mass = UsdPhysics.MassAPI.Apply(root)
    mass.CreateMassAttr(MASS_KG)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*CENTER_OF_MASS_M))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*DIAGONAL_INERTIA_KG_M2))
    materials = {name: define_material(stage, name, spec) for name, spec in (
        ('green_enamel', GREEN_ENAMEL), ('black_plastic', BLACK_PLASTIC), ('terracotta', TERRACOTTA),
        ('cream_glaze', CREAM_GLAZE), ('dark_glaze', DARK_GLAZE), ('celadon_glaze', CELADON_GLAZE))}
    steel = UsdShade.Material.Define(stage, f'{ROOT_PRIM}/physics_materials/painted_steel')
    api = UsdPhysics.MaterialAPI.Apply(steel.GetPrim())
    api.CreateStaticFrictionAttr(FRICTION)
    api.CreateDynamicFrictionAttr(FRICTION)
    api.CreateRestitutionAttr(0.)
    UsdGeom.Xform.Define(stage, f'{ROOT_PRIM}/visual')
    colliders = []
    for part in frame_parts():
        box_part(stage, f"{ROOT_PRIM}/visual/frame/{part['name']}", part['size'], part['centre'],
                 materials['green_enamel'], part.get('rotation'),
                 radius=min(EDGE_RADIUS_M, .4 * min(part['size'])))
        if part['collide']:
            colliders.append(collider(stage, f"{ROOT_PRIM}/collision/{part['name']}",
                                      part.get('collider_size', part['size']), part.get('collider_centre', part['centre']),
                                      steel, part.get('rotation')))
    w, d, p = WIDTH_M / 2., DEPTH_M / 2., POST_M
    for name, x, y in (('front_left', -w + p / 2., d - p / 2.), ('front_right', w - p / 2., d - p / 2.),
                       ('back_left', -w + p / 2., -d + p / 2.), ('back_right', w - p / 2., -d + p / 2.)):
        box_part(stage, f'{ROOT_PRIM}/visual/feet/{name}', (p + .004, p + .004, FOOT_M), (x, y, FOOT_M / 2.),
                 materials['black_plastic'], radius=.003)
    decor = []
    for item in DECOR:
        points, normals, faces = lathe(np.asarray(POTS[item['pot']]) * item.get('scale', 1.))
        base = (item['xy'][0], item['xy'][1], SHELF_TOPS_M[item['shelf']] + item.get('stack', 0.))
        visual_mesh(stage, f"{ROOT_PRIM}/visual/decor/{item['name']}", points + base, normals, faces,
                    materials[item['material']])
        decor.append(dict(item, base_m=list(map(float, base)), height_m=float(points[:, 2].max()),
                          radius_m=float(np.linalg.norm(points[:, :2], axis=1).max())))
    stage.GetRootLayer().Save()
    return dict(output=fingerprint(output), colliders=colliders, decor=decor, fixed=True, friction=FRICTION,
                mass_kg=MASS_KG, center_of_mass_m=list(CENTER_OF_MASS_M),
                diagonal_inertia_kg_m2=list(DIAGONAL_INERTIA_KG_M2),
                geometry=dict(width_m=WIDTH_M, depth_m=DEPTH_M, shelf_tops_m=list(SHELF_TOPS_M),
                              back_rail_top_m=BACK_POST_TOP_M, post_m=POST_M, pan_lip_m=PAN_LIP_M),
                frame='origin at the floor centre; +X width, +Y open front, +Z up')


def main() -> dict:
    argparse.ArgumentParser(description=__doc__).parse_args()
    report = dict(build(), builder=fingerprint(Path(__file__)), runtime_generation=False,
                  source='Project-authored procedural geometry; no third-party content',
                  collision_scope='Convex boxes per post, shelf pan, rail and brace; decor is visual only')
    (ASSET_DIR / 'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    result = main()
    print(json.dumps({k: v for k, v in result.items() if k not in ('colliders', 'decor')}, indent=2))
    print(f"{len(result['colliders'])} colliders, {len(result['decor'])} decor pieces")
