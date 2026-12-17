"""Build the hammer-and-nail task assets (task A15 prototype, 2026-11-22): a claw hammer, its rest block and a pine
nail board with a nail on a friction-loaded prismatic joint.

Outputs (repository-relative, overwritten):

- ``assets/objects/project/workshop_claw_hammer_001/hammer.usda`` (rigid). The hammer frame is chosen so that the grip
  section of the handle coincides with the pour-water pitcher's handle bar (``ceramic_studio_pitcher_001``: bar axis
  along +Z at x = -0.084 m, radius 13 mm, grip between z 0.032 and 0.108 m). The validated right ``handle_fist`` design
  of the pour task (pitcher frame in the right palm frame) therefore applies to the hammer unchanged. The handle ends
  0.118 m up (the butt, just past the index finger, where the pitcher handle ends: the design puts the thumb there, and
  the first build, whose handle went on to the head on that side, met the thumb tip at 59 N during the approach) and
  runs down to the head at z -0.12 beyond the pinky, its axis along local +X: the striking face at the +X end, the claw
  at the -X end. Placed with rotation (0, 90, 0) deg the handle lies along world +X with the head at its -X end and the
  face down; the hammer rests on its face and on a pine block under the handle between the head and the grip.
  Choked up (v3): the head centre 0.19 m from the grip centre with a 0.30 kg head; at 0.285 m with 0.45 kg the
  lifted hammer's moment (about 1.3 N m) turned it out of the fist (probe 03).
- ``assets/objects/project/workshop_hammer_rest_001/hammer_rest.usda`` (rigid, used as a fixed prop): the block under
  the handle between the head and the grip (local z -0.08..-0.04) that keeps the grip section, cantilevered, 6 cm above
  the tabletop while the hammer rests on its face.
- ``assets/articulated/project/workshop_nail_board_001/nail_board.usda`` (articulated, used as a fixed prop): a pine
  board (articulation root) and a nail on the prismatic joint ``nail_slide`` (axis +Z, from 0 at the start, the head
  35 mm above the board, down to ``-TRAVEL``, the head 5 mm above it). The joint carries a stiff position drive (the
  wood's elastic hold) with armature; the experiment's ``ratchet_joints`` entry moves the drive target down whenever
  the drive force exceeds ``SLIP_N`` (stick-slip, ``h2_sonic_sharpa_sim.py``): a blow drives the nail in, while a
  resting or pressing hammer and gravity do not. MuJoCo's ``frictionloss`` was tried first and crept (soft friction:
  the 50 g nail sank 20 mm in 2 s under its own weight). A mechanism model for task logic, not wood mechanics.

    PYTHONPATH=src .venv_sim/bin/python assets/objects/project/workshop_claw_hammer_001/build_usd.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

REPO = Path(__file__).resolve().parents[4]
HAMMER_DIR = REPO / 'assets/objects/project/workshop_claw_hammer_001'
REST_DIR = REPO / 'assets/objects/project/workshop_hammer_rest_001'
BOARD_DIR = REPO / 'assets/articulated/project/workshop_nail_board_001'

# Hammer (hammer frame; see module doc).
BAR_X = -0.084
HANDLE_R = 0.013
HANDLE_Z = (-0.12, 0.118)
GRIP_Z = (-0.02, 0.118)            # black rubber sleeve at the butt end (visual only)
HEAD_Z = (-0.135, -0.105)          # head block extent along the handle (head centre z -0.12)
HEAD_X = (-0.144, -0.036)          # claw end .. face neck, along local X
HEAD_HALF_Y = 0.013
FACE_R = 0.016
FACE_X = (-0.036, -0.024)          # face cylinder; the striking plane at x = -0.024
HEAD_MASS, HANDLE_MASS = 0.30, 0.10
# Rest block: the handle bottom 47 mm above the tabletop (bar axis 60 mm, radius 13 mm).
REST_SIZE = (0.04, 0.05, 0.047)
# Nail board.
BOARD_SIZE = (0.12, 0.12, 0.05)
NAIL_HEAD_R, NAIL_HEAD_H = 0.012, 0.004
NAIL_SHANK_R, NAIL_LENGTH = 0.003, 0.09
NAIL_START_ABOVE = 0.035           # head top above the board top at the start
TRAVEL = 0.030                     # joint range: the head top ends 5 mm above the board top
NAIL_MASS = 0.05                   # heavier than a real nail (about 15 g) for the explicit 2 ms contact steps
SLIP_N = 10.0                      # stick-slip threshold of the experiment's ratchet_joints entry
DRIVE_KE, DRIVE_KD = 2.0e4, 5.0  # the joint's position drive (N/m, N s/m): the wood's elastic hold
ARMATURE = 0.1                     # kg on the slide: keeps the stiff drive stable at 2 ms steps
CONTACT = dict(solref=(0.004, 1.0), solimp=[0.99, 0.999, 0.001, 0.5, 2.0], condim=4, priority=1)


def cylinder(axis: int, centre, radius: float, length: float, n: int = 24):
    """Points and faces of a closed cylinder along local ``axis`` (0, 1, 2)."""
    u, v = [i for i in range(3) if i != axis]
    pts = []
    for end in (-0.5, 0.5):
        for k in range(n):
            p = np.zeros(3)
            p[axis] = end * length
            p[u], p[v] = radius * math.cos(2 * math.pi * k / n), radius * math.sin(2 * math.pi * k / n)
            pts.append(p + centre)
    counts, idx = [], []
    for k in range(n):
        a, b = k, (k + 1) % n
        counts.append(4)
        idx += [a, b, n + b, n + a]
    counts += [n, n]
    idx += list(range(n - 1, -1, -1)) + list(range(n, 2 * n))
    return np.asarray(pts), counts, idx


def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    pts = np.array([[x, y, z] for z in (lo[2], hi[2]) for y in (lo[1], hi[1]) for x in (lo[0], hi[0])])
    faces = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]]
    return pts, [4] * 6, [i for f in faces for i in f]


def material(stage, path, colour, metallic, roughness):
    mat = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + '/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(float(metallic))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(roughness))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return mat


def physics_material(stage, path, friction):
    mat = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(friction))
    api.CreateDynamicFrictionAttr(float(friction))
    api.CreateRestitutionAttr(0.0)
    mat.GetPrim().CreateAttribute('newton:torsionalFriction', Sdf.ValueTypeNames.Float, custom=True).Set(0.01)
    return mat


def mesh(stage, path, geometry, *, look=None, collider=None, hull_vertices=32):
    pts, counts, idx = geometry
    m = UsdGeom.Mesh.Define(stage, path)
    m.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in pts]))
    m.CreateFaceVertexCountsAttr(Vt.IntArray(counts))
    m.CreateFaceVertexIndicesAttr(Vt.IntArray(idx))
    m.CreateSubdivisionSchemeAttr('none')
    lo, hi = pts.min(0), pts.max(0)
    m.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, lo)), Gf.Vec3f(*map(float, hi))]))
    prim = m.GetPrim()
    if look is not None:
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(look)
    if collider is not None:
        UsdPhysics.CollisionAPI.Apply(prim)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr('convexHull')
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(collider, UsdShade.Tokens.weakerThanDescendants, 'physics')
        attrs = {'mjc:condim': (Sdf.ValueTypeNames.Int, CONTACT['condim']),
                 'mjc:priority': (Sdf.ValueTypeNames.Int, CONTACT['priority']),
                 'mjc:solimp': (Sdf.ValueTypeNames.FloatArray, Vt.FloatArray(CONTACT['solimp'])),
                 'mjc:solref': (Sdf.ValueTypeNames.Float2, Gf.Vec2f(*CONTACT['solref'])),
                 'newton:contactGap': (Sdf.ValueTypeNames.Float, 0.0),
                 'newton:contactMargin': (Sdf.ValueTypeNames.Float, 0.0),
                 'newton:maxHullVertices': (Sdf.ValueTypeNames.Int, hull_vertices)}
        for name, (kind, value) in attrs.items():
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


def hammer_mass():
    """Mass, centre of mass and principal-axis inertia (the hammer frame's axes) of handle cylinder + head box."""
    h_len = HANDLE_Z[1] - HANDLE_Z[0]
    h_c = np.array([BAR_X, 0.0, sum(HANDLE_Z) / 2])
    k_size = np.array([HEAD_X[1] - HEAD_X[0], 2 * HEAD_HALF_Y, HEAD_Z[1] - HEAD_Z[0]])
    k_c = np.array([sum(HEAD_X) / 2, 0.0, sum(HEAD_Z) / 2])
    mass = HANDLE_MASS + HEAD_MASS
    com = (HANDLE_MASS * h_c + HEAD_MASS * k_c) / mass
    i_handle = np.diag([HANDLE_MASS * (3 * HANDLE_R ** 2 + h_len ** 2) / 12] * 2 + [HANDLE_MASS * HANDLE_R ** 2 / 2])
    i_head = HEAD_MASS / 12 * np.diag([k_size[1] ** 2 + k_size[2] ** 2, k_size[0] ** 2 + k_size[2] ** 2,
                                       k_size[0] ** 2 + k_size[1] ** 2])

    def shift(i, m, d):
        return i + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))

    inertia = shift(i_handle, HANDLE_MASS, h_c - com) + shift(i_head, HEAD_MASS, k_c - com)
    return mass, com, np.diag(inertia)


def build_hammer():
    stage, root = new_stage(HAMMER_DIR / 'hammer.usda', 'Hammer')
    mass, com, inertia = hammer_mass()
    rigid(root, mass, com, inertia)
    wood = material(stage, '/Hammer/materials/ash', (0.72, 0.55, 0.34), 0.0, 0.55)
    rubber = material(stage, '/Hammer/materials/grip', (0.05, 0.05, 0.055), 0.0, 0.8)
    steel = material(stage, '/Hammer/materials/steel', (0.55, 0.56, 0.58), 1.0, 0.32)
    face = material(stage, '/Hammer/materials/face', (0.78, 0.78, 0.8), 1.0, 0.18)
    p_wood = physics_material(stage, '/Hammer/physics_materials/grip', 1.0)
    p_steel = physics_material(stage, '/Hammer/physics_materials/steel', 0.5)
    h_len = HANDLE_Z[1] - HANDLE_Z[0]
    g_len = GRIP_Z[1] - GRIP_Z[0]
    mesh(stage, '/Hammer/visual/handle', cylinder(2, [BAR_X, 0, sum(HANDLE_Z) / 2], HANDLE_R * 0.97, h_len), look=wood)
    mesh(stage, '/Hammer/visual/grip', cylinder(2, [BAR_X, 0, sum(GRIP_Z) / 2], HANDLE_R * 1.01, g_len), look=rubber)
    mesh(stage, '/Hammer/visual/head', box([HEAD_X[0], -HEAD_HALF_Y, HEAD_Z[0]], [HEAD_X[1], HEAD_HALF_Y, HEAD_Z[1]]),
         look=steel)
    mesh(stage, '/Hammer/visual/claw', box([HEAD_X[0] - 0.012, -0.009, HEAD_Z[0] + 0.004],
                                           [HEAD_X[0], 0.009, HEAD_Z[1] - 0.004]), look=steel)
    mesh(stage, '/Hammer/visual/face', cylinder(0, [sum(FACE_X) / 2, 0, sum(HEAD_Z) / 2], FACE_R, FACE_X[1] - FACE_X[0]),
         look=face)
    mesh(stage, '/Hammer/collision/handle', cylinder(2, [BAR_X, 0, sum(HANDLE_Z) / 2], HANDLE_R, h_len, 16),
         collider=p_wood)
    mesh(stage, '/Hammer/collision/head', box([HEAD_X[0] - 0.012, -HEAD_HALF_Y, HEAD_Z[0]],
                                              [HEAD_X[1], HEAD_HALF_Y, HEAD_Z[1]]), collider=p_steel)
    mesh(stage, '/Hammer/collision/face', cylinder(0, [sum(FACE_X) / 2, 0, sum(HEAD_Z) / 2], FACE_R,
                                                   FACE_X[1] - FACE_X[0], 16), collider=p_steel)
    stage.GetRootLayer().Save()
    return dict(mass_kg=mass, center_of_mass_m=com.round(5).tolist(), diagonal_inertia=inertia.round(7).tolist())


def build_rest():
    stage, root = new_stage(REST_DIR / 'hammer_rest.usda', 'HammerRest')
    sx, sy, sz = REST_SIZE
    rigid(root, 0.08, (0, 0, sz / 2), (1e-4, 1e-4, 1e-4))
    pine = material(stage, '/HammerRest/materials/pine', (0.78, 0.63, 0.42), 0.0, 0.7)
    p = physics_material(stage, '/HammerRest/physics_materials/pine', 0.8)
    geometry = box([-sx / 2, -sy / 2, 0], [sx / 2, sy / 2, sz])
    mesh(stage, '/HammerRest/visual/block', geometry, look=pine)
    mesh(stage, '/HammerRest/collision/block', geometry, collider=p)
    stage.GetRootLayer().Save()


def build_board():
    stage, root = new_stage(BOARD_DIR / 'nail_board.usda', 'nail_board')
    UsdPhysics.ArticulationRootAPI.Apply(root)
    bx, by, bz = BOARD_SIZE
    pine = material(stage, '/nail_board/materials/pine', (0.83, 0.68, 0.46), 0.0, 0.7)
    iron = material(stage, '/nail_board/materials/iron', (0.42, 0.43, 0.45), 1.0, 0.38)
    p_pine = physics_material(stage, '/nail_board/physics_materials/pine', 0.8)
    p_iron = physics_material(stage, '/nail_board/physics_materials/iron', 0.5)
    board = UsdGeom.Xform.Define(stage, '/nail_board/board').GetPrim()
    rigid(board, 0.35, (0, 0, bz / 2), (4.9e-4, 4.9e-4, 8.4e-4))
    geometry = box([-bx / 2, -by / 2, 0], [bx / 2, by / 2, bz])
    mesh(stage, '/nail_board/board/visual/block', geometry, look=pine)
    mesh(stage, '/nail_board/board/collision/block', geometry, collider=p_pine)
    nail = UsdGeom.Xform.Define(stage, '/nail_board/nail')
    start = bz + NAIL_START_ABOVE
    nail.AddTranslateOp().Set(Gf.Vec3d(0, 0, start))
    rigid(nail.GetPrim(), NAIL_MASS, (0, 0, -0.02), (2e-6, 2e-6, 1e-6))
    mesh(stage, '/nail_board/nail/visual/head', cylinder(2, [0, 0, -NAIL_HEAD_H / 2], NAIL_HEAD_R, NAIL_HEAD_H), look=iron)
    shank = NAIL_LENGTH - NAIL_HEAD_H
    mesh(stage, '/nail_board/nail/visual/shank', cylinder(2, [0, 0, -NAIL_HEAD_H - shank / 2], NAIL_SHANK_R, shank, 12),
         look=iron)
    mesh(stage, '/nail_board/nail/collision/head', cylinder(2, [0, 0, -NAIL_HEAD_H / 2], NAIL_HEAD_R, NAIL_HEAD_H, 16),
         collider=p_iron)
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
    return dict(start_head_above_board_m=NAIL_START_ABOVE, travel_m=TRAVEL, slip_n=SLIP_N, drive_ke=DRIVE_KE,
                board_size_m=list(BOARD_SIZE), board_top_m=bz)


def main():
    hammer = build_hammer()
    build_rest()
    board = build_board()
    print(json.dumps({'hammer': hammer, 'board': board}, indent=1))


if __name__ == '__main__':
    main()
