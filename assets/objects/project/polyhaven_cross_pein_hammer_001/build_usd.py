"""Build the A15 v2 assets (2026-11-23, owner: real hammer, realistic nail and board):

- ``assets/objects/project/polyhaven_cross_pein_hammer_001/hammer.usda``: the Poly Haven "Cross Pein Hammer" (CC0, by
  Tics, ``assets/bundles/poly_haven/cross_pein_hammer``, 2k USD) as a rigid prop. The scanned mesh and its PBR material
  are referenced unchanged (texture paths re-pointed to the local bundle); colliders are convex hulls of the mesh's own
  vertices: the handle in three pieces along its axis, the head as the face half and the pein half. Frame = the source
  mesh frame: the handle along +Z (butt at z -0.123, head at z 0.131..0.177), the head along X, the flat striking face
  at x -0.0444 (normal -X), the cross pein at x +0.0547. Mass 0.38 kg (head 0.30, handle 0.08): a 300 g cross pein.
- ``assets/articulated/project/workshop_nail_board_002/nail_board.usda``: a plywood block (Poly Haven "Plywood" 1k PBR)
  with a steel round wire nail (head 9 mm, shank 3.3 mm, 65 mm long) on a driven prismatic joint for the experiment's
  ``ratchet_joints`` stick-slip (as workshop_nail_board_001).
- ``assets/objects/project/workshop_hammer_rest_002/hammer_rest.usda``: a plywood block under the hammer's neck.

    PYTHONPATH=src .venv_sim/bin/python assets/objects/project/polyhaven_cross_pein_hammer_001/build_usd.py
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
from scipy.spatial import ConvexHull

REPO = Path(__file__).resolve().parents[4]
SRC = REPO / 'assets/bundles/poly_haven/cross_pein_hammer/cross_pein_hammer_2k.usdc'
PLY = REPO / 'assets/bundles/poly_haven/plywood'
HAMMER_DIR = REPO / 'assets/objects/project/polyhaven_cross_pein_hammer_001'
BOARD_DIR = REPO / 'assets/articulated/project/workshop_nail_board_002'
REST_DIR = REPO / 'assets/objects/project/workshop_hammer_rest_002'
STAND_DIR = REPO / 'assets/objects/project/workshop_hammer_stand_001'
MESH = '/cross_pein_hammer/cross_pein_hammer/RetopoFlow_001'
HEAD_Z = 0.128                 # the head starts above this along the handle
HANDLE_SPLITS = (-0.13, -0.03, 0.06, 0.136)
HEAD_MASS, HANDLE_MASS = 0.30, 0.08
FACE = dict(centre_m=[-0.0444, -0.0023, 0.1645], normal_local=[-1.0, 0.0, 0.0], size_m=[0.024, 0.022])
CONTACT = dict(solref=(0.004, 1.0), solimp=[0.99, 0.999, 0.001, 0.5, 2.0], condim=4, priority=1)
# Nail board.
BOARD_SIZE = (0.14, 0.10, 0.045)
NAIL_HEAD_R, NAIL_HEAD_H = 0.0045, 0.0025
NAIL_SHANK_R, NAIL_LENGTH = 0.00165, 0.065
NAIL_START_ABOVE = 0.035
TRAVEL = 0.031                # the head top ends 4 mm above the board top
NAIL_MASS = 0.05
DRIVE_KE, DRIVE_KD, ARMATURE = 2.0e4, 5.0, 0.1
REST_SIZE = (0.05, 0.03, 0.033)
STAND_SIZE = (0.11, 0.18, 0.07)   # x, y, height: the hammer lies on it, handle over its front edge


def rel(path: Path, start: Path) -> str:
    return './' + os.path.relpath(path, start).replace(os.sep, '/')


def physics_material(stage, path, friction):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(friction))
    api.CreateDynamicFrictionAttr(float(friction))
    api.CreateRestitutionAttr(0.0)
    mat.GetPrim().CreateAttribute('newton:torsionalFriction', Sdf.ValueTypeNames.Float, custom=True).Set(0.01)
    return mat


def collider(stage, path, points, material, hull_vertices=48):
    hull = ConvexHull(points)
    m = UsdGeom.Mesh.Define(stage, path)
    used = np.unique(hull.simplices)
    remap = {int(v): i for i, v in enumerate(used)}
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, points[v])) for v in used]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(hull.simplices)))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray([remap[int(v)] for s in hull.simplices for v in s]))
    prim = m.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, 'physics')
    for name, kind, value in (('mjc:condim', Sdf.ValueTypeNames.Int, CONTACT['condim']),
                              ('mjc:priority', Sdf.ValueTypeNames.Int, CONTACT['priority']),
                              ('mjc:solimp', Sdf.ValueTypeNames.FloatArray, Vt.FloatArray(CONTACT['solimp'])),
                              ('mjc:solref', Sdf.ValueTypeNames.Float2, Gf.Vec2f(*CONTACT['solref'])),
                              ('newton:contactGap', Sdf.ValueTypeNames.Float, 0.0),
                              ('newton:contactMargin', Sdf.ValueTypeNames.Float, 0.0),
                              ('newton:maxHullVertices', Sdf.ValueTypeNames.Int, hull_vertices)):
        prim.CreateAttribute(name, kind, custom=True).Set(value)
    UsdGeom.Imageable(prim).CreatePurposeAttr('guide')
    return m


def rigid(prim, mass, com, inertia):
    UsdPhysics.RigidBodyAPI.Apply(prim)
    api = UsdPhysics.MassAPI.Apply(prim)
    api.CreateMassAttr(float(mass))
    api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, com)))
    api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia)))


def new_stage(path, root):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    xf = UsdGeom.Xform.Define(stage, '/' + root)
    stage.SetDefaultPrim(xf.GetPrim())
    return stage, xf.GetPrim()


def source_points():
    s = Usd.Stage.Open(str(SRC))
    m = UsdGeom.Mesh(s.GetPrimAtPath(MESH))
    p = np.asarray(m.GetPointsAttr().Get(), float)
    xf = np.asarray(UsdGeom.Xformable(m.GetPrim()).ComputeLocalToWorldTransform(0))
    return p @ xf[:3, :3] + xf[3, :3], s


def build_hammer():
    pts, src = source_points()
    stage, root = new_stage(HAMMER_DIR / 'hammer.usda', 'Hammer')
    head = pts[pts[:, 2] > HEAD_Z]
    handle = pts[pts[:, 2] <= HEAD_Z + 0.008]
    h_c = np.r_[head.mean(0)]
    k_c = np.r_[handle.mean(0)]
    mass = HEAD_MASS + HANDLE_MASS
    com = (HEAD_MASS * h_c + HANDLE_MASS * k_c) / mass
    size_h, size_k = np.ptp(head, 0), np.ptp(handle, 0)
    i_head = HEAD_MASS / 12 * np.array([size_h[1] ** 2 + size_h[2] ** 2, size_h[0] ** 2 + size_h[2] ** 2,
                                        size_h[0] ** 2 + size_h[1] ** 2])
    i_handle = HANDLE_MASS / 12 * np.array([size_k[1] ** 2 + size_k[2] ** 2, size_k[0] ** 2 + size_k[2] ** 2,
                                            size_k[0] ** 2 + size_k[1] ** 2])

    def shift(i, m, d):
        return np.diag(i) + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    inertia = np.diag(shift(i_head, HEAD_MASS, h_c - com) + shift(i_handle, HANDLE_MASS, k_c - com))
    rigid(root, mass, com, inertia)
    visual = stage.DefinePrim('/Hammer/visual', 'Xform')
    visual.GetReferences().AddReference(rel(SRC, HAMMER_DIR), '/cross_pein_hammer')
    # Re-point the source's absolute staging texture paths to the local bundle (UsdPreviewSurface and MaterialX graphs).
    tex = SRC.parent / 'textures'
    for prim in Usd.PrimRange(src.GetPrimAtPath('/cross_pein_hammer/_materials')):
        attr = prim.GetAttribute('inputs:file')
        if attr and attr.Get() is not None:
            name = Path(attr.Get().path).name
            over = stage.OverridePrim(str(prim.GetPath()).replace('/cross_pein_hammer', '/Hammer/visual', 1))
            over.CreateAttribute('inputs:file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(rel(tex / name, HAMMER_DIR)))
    wood = physics_material(stage, '/Hammer/physics_materials/handle', 1.0)
    steel = physics_material(stage, '/Hammer/physics_materials/steel', 0.5)
    for k, (z0, z1) in enumerate(zip(HANDLE_SPLITS, HANDLE_SPLITS[1:])):
        piece = pts[(pts[:, 2] >= z0) & (pts[:, 2] <= z1) & (pts[:, 2] <= HEAD_Z + 0.008)]
        collider(stage, f'/Hammer/collision/handle_{k}', piece, wood)
    face_half = head[head[:, 0] < 0.006]
    pein_half = head[head[:, 0] >= 0.004]
    collider(stage, '/Hammer/collision/head_face', face_half, steel)
    collider(stage, '/Hammer/collision/head_pein', pein_half, steel)
    stage.GetRootLayer().Save()
    return dict(mass_kg=round(mass, 3), center_of_mass_m=com.round(5).tolist(), diagonal_inertia=inertia.round(7).tolist(),
                bounds_m=[pts.min(0).round(4).tolist(), pts.max(0).round(4).tolist()],
                handle_section_m=[round(float(np.ptp(handle[(handle[:, 2] > -0.1) & (handle[:, 2] < 0.0)][:, 0])), 4),
                                  round(float(np.ptp(handle[(handle[:, 2] > -0.1) & (handle[:, 2] < 0.0)][:, 1])), 4)])


def textured_material(stage, path, folder, prefix, scale_uv=1.0):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    reader = UsdShade.Shader.Define(stage, path + '/st')
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    st = reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)

    def tex(name, file, output, kind):
        t = UsdShade.Shader.Define(stage, f'{path}/{name}')
        t.CreateIdAttr('UsdUVTexture')
        t.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(file))
        t.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st)
        t.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        t.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        if kind == 'raw':
            t.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('raw')
        return t.CreateOutput(output, Sdf.ValueTypeNames.Float3 if output == 'rgb' else Sdf.ValueTypeNames.Float)
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).ConnectToSource(
        tex('diffuse', f'{folder}/{prefix}_diff_1k.jpg', 'rgb', 'srgb'))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).ConnectToSource(
        tex('roughness', f'{folder}/{prefix}_rough_1k.jpg', 'r', 'raw'))
    normal = UsdShade.Shader.Define(stage, f'{path}/normal')
    normal.CreateIdAttr('UsdUVTexture')
    normal.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f'{folder}/{prefix}_nor_gl_1k.jpg'))
    normal.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(st)
    normal.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set('raw')
    normal.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
    normal.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
    shader.CreateInput('normal', Sdf.ValueTypeNames.Normal3f).ConnectToSource(
        normal.CreateOutput('rgb', Sdf.ValueTypeNames.Float3))
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.0)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def box_mesh(stage, path, size, look=None, uv_per_m=4.0):
    """A box from (−sx/2, −sy/2, 0) to (sx/2, sy/2, sz) with per-face UVs (texture repeats every 1/uv_per_m m)."""
    sx, sy, sz = size
    x0, x1, y0, y1, z0, z1 = -sx / 2, sx / 2, -sy / 2, sy / 2, 0.0, sz
    faces = [((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)),   # top
             ((x0, y1, z0), (x1, y1, z0), (x1, y0, z0), (x0, y0, z0)),   # bottom
             ((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)),   # -y
             ((x1, y1, z0), (x0, y1, z0), (x0, y1, z1), (x1, y1, z1)),   # +y
             ((x0, y1, z0), (x0, y0, z0), (x0, y0, z1), (x0, y1, z1)),   # -x
             ((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1))]   # +x
    pts, uvs = [], []
    for quad in faces:
        a, b, c, d = (np.asarray(v) for v in quad)
        u, v = np.linalg.norm(b - a), np.linalg.norm(d - a)
        pts += [tuple(map(float, q)) for q in (a, b, c, d)]
        uvs += [(0, 0), (u * uv_per_m, 0), (u * uv_per_m, v * uv_per_m), (0, v * uv_per_m)]
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*p) for p in pts]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray([4] * 6))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(list(range(24))))
    m.CreateSubdivisionSchemeAttr('none')
    pv = UsdGeom.PrimvarsAPI(m).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying)
    pv.Set(Vt.Vec2fArray([Gf.Vec2f(*uv) for uv in uvs]))
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(x0, y0, z0), Gf.Vec3f(x1, y1, z1)]))
    if look is not None:
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(look)
    return m


def cube_collider(stage, path, size, centre, material):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    c.AddTranslateOp().Set(Gf.Vec3d(*centre))
    c.AddScaleOp().Set(Gf.Vec3f(*size))
    prim = c.GetPrim()
    UsdPhysics.CollisionAPI.Apply(prim)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, 'physics')
    UsdGeom.Imageable(prim).CreatePurposeAttr('guide')


def cylinder_points(radius, z0, z1, n=16):
    a = np.linspace(0, 2 * math.pi, n, endpoint=False)
    ring = np.c_[radius * np.cos(a), radius * np.sin(a)]
    return np.vstack([np.c_[ring, np.full(n, z0)], np.c_[ring, np.full(n, z1)]])


def cylinder_mesh(stage, path, radius, z0, z1, look, n=24):
    pts = cylinder_points(radius, z0, z1, n)
    counts, idx = [], []
    for k in range(n):
        a, b = k, (k + 1) % n
        counts.append(4)
        idx += [a, b, n + b, n + a]
    counts += [n, n]
    idx += list(range(n - 1, -1, -1)) + list(range(n, 2 * n))
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
    m.CreateSubdivisionSchemeAttr('none')
    UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(look)
    return m


def steel(stage, path):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.62, 0.62, 0.64))
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.33)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def build_board():
    stage, root = new_stage(BOARD_DIR / 'nail_board.usda', 'nail_board')
    UsdPhysics.ArticulationRootAPI.Apply(root)
    bx, by, bz = BOARD_SIZE
    ply = textured_material(stage, '/nail_board/materials/plywood', rel(PLY, BOARD_DIR), 'plywood')
    iron = steel(stage, '/nail_board/materials/steel')
    p_wood = physics_material(stage, '/nail_board/physics_materials/plywood', 0.8)
    p_steel = physics_material(stage, '/nail_board/physics_materials/steel', 0.5)
    board = UsdGeom.Xform.Define(stage, '/nail_board/board').GetPrim()
    rigid(board, 0.35, (0, 0, bz / 2), (3.5e-4, 6.3e-4, 8.6e-4))
    box_mesh(stage, '/nail_board/board/visual/block', BOARD_SIZE, ply)
    cube_collider(stage, '/nail_board/board/collision/block', BOARD_SIZE, (0, 0, bz / 2), p_wood)
    nail = UsdGeom.Xform.Define(stage, '/nail_board/nail')
    start = bz + NAIL_START_ABOVE
    nail.AddTranslateOp().Set(Gf.Vec3d(0, 0, start))
    rigid(nail.GetPrim(), NAIL_MASS, (0, 0, -0.02), (2e-6, 2e-6, 1e-6))
    cylinder_mesh(stage, '/nail_board/nail/visual/head', NAIL_HEAD_R, -NAIL_HEAD_H, 0.0, iron)
    cylinder_mesh(stage, '/nail_board/nail/visual/shank', NAIL_SHANK_R, -NAIL_LENGTH + 0.004, -NAIL_HEAD_H, iron, 12)
    tip = UsdGeom.Cone.Define(stage, '/nail_board/nail/visual/tip')
    tip.CreateRadiusAttr(NAIL_SHANK_R)
    tip.CreateHeightAttr(0.004)
    tip.CreateAxisAttr('Z')
    tip.AddTranslateOp().Set(Gf.Vec3d(0, 0, -NAIL_LENGTH + 0.002))
    tip.AddRotateXOp().Set(180.0)
    UsdShade.MaterialBindingAPI.Apply(tip.GetPrim()).Bind(iron)
    collider(stage, '/nail_board/nail/collision/head', cylinder_points(NAIL_HEAD_R, -NAIL_HEAD_H, 0.0), p_steel, 32)
    joint = UsdPhysics.PrismaticJoint.Define(stage, '/nail_board/nail_slide')
    joint.CreateAxisAttr('Z')
    joint.CreateBody0Rel().SetTargets(['/nail_board/board'])
    joint.CreateBody1Rel().SetTargets(['/nail_board/nail'])
    joint.CreateLocalPos0Attr(Gf.Vec3f(0, 0, start))
    joint.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    joint.CreateLowerLimitAttr(-TRAVEL)
    joint.CreateUpperLimitAttr(0.0)
    prim = joint.GetPrim()
    drive = UsdPhysics.DriveAPI.Apply(prim, 'linear')
    drive.CreateTypeAttr('force')
    drive.CreateStiffnessAttr(DRIVE_KE)
    drive.CreateDampingAttr(DRIVE_KD)
    drive.CreateTargetPositionAttr(0.0)
    for name, value in (('newton:armature', ARMATURE), ('newton:limitStiffness', 2.0e4), ('newton:limitDamping', 200.0)):
        prim.CreateAttribute(name, Sdf.ValueTypeNames.Float, custom=True).Set(float(value))
    stage.GetRootLayer().Save()


def build_rest():
    stage, root = new_stage(REST_DIR / 'hammer_rest.usda', 'HammerRest')
    rigid(root, 0.06, (0, 0, REST_SIZE[2] / 2), (1e-4, 1e-4, 1e-4))
    ply = textured_material(stage, '/HammerRest/materials/plywood', rel(PLY, REST_DIR), 'plywood')
    p = physics_material(stage, '/HammerRest/physics_materials/plywood', 0.8)
    box_mesh(stage, '/HammerRest/visual/block', REST_SIZE, ply)
    cube_collider(stage, '/HammerRest/collision/block', REST_SIZE, (0, 0, REST_SIZE[2] / 2), p)
    stage.GetRootLayer().Save()


def build_stand():
    """A plywood stand on the worktable for the hammer to lie on (A15 part 3 v4, 2026-11-23)."""
    stage, root = new_stage(STAND_DIR / 'hammer_stand.usda', 'HammerStand')
    rigid(root, 2.0, (0, 0, STAND_SIZE[2] / 2), (6e-3, 3e-3, 7e-3))
    ply = textured_material(stage, '/HammerStand/materials/plywood', rel(PLY, STAND_DIR), 'plywood')
    p = physics_material(stage, '/HammerStand/physics_materials/plywood', 0.8)
    box_mesh(stage, '/HammerStand/visual/block', STAND_SIZE, ply)
    cube_collider(stage, '/HammerStand/collision/block', STAND_SIZE, (0, 0, STAND_SIZE[2] / 2), p)
    stage.GetRootLayer().Save()


def main():
    info = build_hammer()
    build_board()
    build_rest()
    build_stand()
    print(json.dumps(dict(hammer=info, face=FACE, board=dict(size_m=BOARD_SIZE, start_head_above_board_m=NAIL_START_ABOVE,
                                                               travel_m=TRAVEL)), indent=1))


if __name__ == '__main__':
    main()
