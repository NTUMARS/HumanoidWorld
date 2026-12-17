"""Build the registered rigid oak serving tray (project-built procedural geometry, Poly Haven CC0 scanned oak PBR maps).

Run explicitly with the simulator Python (.venv_sim/bin/python assets/objects/project/serving_tray_oak_001/build_usd.py);
runtime loads the resulting USD and never imports this builder.

Geometry (tray_carry lip grasp, spec of 2026-11-24, end boards and lips raised twice the same day for the hands' vertical window under the lips, to 0.156 (a 0.028 m lip pinched by the bent thumb was tried and dropped: the thumb pressing the lip's rear tipped the tray forward, tray_carry seeds 8-10); local X the length, Y the width, origin the bottom centre, +Z up):
- body footprint 0.40 x 0.28 m, vertical corners rounded 0.015 m (visual); base plate z 0..0.010;
- two side walls (+-Y) 0.012 m thick, top z 0.055;
- two end boards (+-X, outer faces at x = +-0.200) 0.014 m thick over the full width, top z 0.156 (visual: the top falls 10 mm towards both corners);
- two lips, one on top of each end board: z 0.140..0.156, protruding 0.070 m outward from the end board's outer face
  (x +-0.200..+-0.270), 0.130 m wide (centred), outer corners rounded 0.025 m. Nothing exists below z 0.140 at
  |x| > 0.200: the hands go under the lips, palm against the end board.
Visual: one eased-edge board per piece, as a joined wooden tray is built (base plate between the end boards, side walls on
the base between the end boards, end boards full height, lips on the end boards), each swept from its convex footprint.
Grain along X on the base and the side walls, along Y on the end boards and the lips; on the edges it wraps round the
outline. One UsdPreviewSurface with the Poly Haven white_oak_veneer diffuse, OpenGL normal and roughness maps (copied
into textures/), roughness remapped to a satin lacquer.
Collision: seven invisible box-shaped convex hulls (base, two side walls, two end boards, two lips), square corners.
Mass: 0.70 kg (estimate), uniform density over the seven boxes for the centre of mass and inertia; friction 0.5.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent
ROOT = ASSET_DIR.parents[3]
ASSET_ID = 'object:project:serving_tray_oak_001'
OUTPUT = ASSET_DIR/'serving_tray_oak.usdc'
TEXTURE_SOURCE = ROOT/'assets/materials/polyhaven/home_001'
TEXTURES = {'diff': 'white_oak_veneer_diff_1k.jpg', 'nor_gl': 'white_oak_veneer_nor_gl_1k.jpg',
            'rough': 'white_oak_veneer_rough_1k.jpg'}

# Geometry (metres), fixed by the tray_carry grasp design.
LENGTH, WIDTH, CORNER_R = .40, .28, .015
BASE_TOP = .010
SIDE_T, SIDE_TOP = .012, .055
END_T, END_TOP = .014, .156
LIP_OUT, LIP_W, LIP_T, LIP_R = .070, .130, .016, .025
LIP_BOTTOM = END_TOP - LIP_T  # 0.140
# Visual only: edge easing radii (metres), how far the base and side walls run into the end boards and the lips into
# them (hidden joints), arc samples per rounded corner.
EASE_R, SIDE_TOP_R, END_TOP_R, LIP_EASE_R = .0015, .002, .006, .003
# The end boards' top edge falls gently from the centre (z END_TOP) towards both corners by END_TOP_SAG_M (a parabola
# over the width), so the tall ends read as handles; visual only, the collider stays a full box to END_TOP.
END_TOP_SAG_M = .010
EMBED, LIP_EMBED = .001, .009
CORNER_SEGMENTS, ARC_SEGMENTS = 10, 4
# Appearance: metres per texture tile (across, along the grain), satin-lacquer roughness remap of the scanned map
# (mean 0.73 -> ~0.42), the repository's restrained OpenGL normal decode, a warm lacquer tint on the diffuse.
UV_ACROSS_M, UV_ALONG_M = .45, .9
ROUGH_SCALE, ROUGH_BIAS = 1., -.31
NORMAL_SCALE, NORMAL_BIAS = (.7, .7, 2., 1.), (-.35, -.35, -1., 0.)
DIFFUSE_TINT = (.94, .89, .82)

MASS_KG = .70  # estimate (solid oak at ~700 kg/m3 would weigh ~1.9 kg)
FRICTION = .5  # lacquered wood, estimate
CONTACT_GAP_M = .005
SHARP_DEG = 30.  # footprint corners sharper than this keep a crisp vertical edge


def fingerprint(path: Path) -> dict:
    path = path.resolve(strict=True)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                size_bytes=path.stat().st_size)


def corner_arc(centre, radius, a0, a1, segments=CORNER_SEGMENTS):
    a = np.radians(np.linspace(a0, a1, segments + 1))
    return np.asarray(centre) + radius*np.c_[np.cos(a), np.sin(a)]


def path_frames(poly):
    """Closed convex CCW footprint -> points, miter offset vectors (offset d moves each straight edge by d) and shading
    normals; corners sharper than SHARP_DEG are doubled so each face keeps its own normal (a crisp vertical edge)."""
    poly = np.asarray(poly, float)
    keep = np.r_[True, np.linalg.norm(np.diff(poly, axis=0), axis=1) > 1e-9]
    poly = poly[keep]
    if np.linalg.norm(poly[0] - poly[-1]) < 1e-9:
        poly = poly[:-1]
    n = len(poly)
    edges = np.roll(poly, -1, 0) - poly
    en = np.c_[edges[:, 1], -edges[:, 0]]
    en /= np.linalg.norm(en, axis=1, keepdims=True)
    pts, miter, normals = [], [], []
    for i in range(n):
        a, b = en[i - 1], en[i]
        m = (a + b)/(1. + np.dot(a, b))
        if np.degrees(np.arccos(np.clip(np.dot(a, b), -1, 1))) > SHARP_DEG:
            pts += [poly[i], poly[i]]
            miter += [m, m]
            normals += [a, b]
        else:
            pts.append(poly[i])
            miter.append(m)
            normals.append((a + b)/np.linalg.norm(a + b))
    return np.array(pts), np.array(miter), np.array(normals)


def slab(poly, z0, z1, ease_bottom, ease_top, grain='x', uv_offset=(0., 0.), sag=0., sag_half_width=1.):
    """A board: the convex footprint extruded z0..z1 with its bottom and top edges eased (quarter rounds); per-corner
    normals and UVs (caps planar, grain along ``grain``; side faces with the grain along the outline)."""
    P, M, N = path_frames(poly)
    prof, pn = [(-ease_bottom, z0)], [(0., -1.)]
    for a in np.radians(np.linspace(-90, 0, ARC_SEGMENTS + 1)[1:]):
        prof.append((-ease_bottom + ease_bottom*np.cos(a), z0 + ease_bottom + ease_bottom*np.sin(a)))
        pn.append((np.cos(a), np.sin(a)))
    for a in np.radians(np.linspace(0, 90, ARC_SEGMENTS + 1)):
        prof.append((-ease_top + ease_top*np.cos(a), z1 - ease_top + ease_top*np.sin(a)))
        pn.append((np.cos(a), np.sin(a)))
    rings = [np.c_[P + d*M, np.full(len(P), z)] for d, z in prof]
    ring_n = [np.c_[nd*N, np.full(len(P), nz)] for nd, nz in pn]
    if sag:
        # z' = z - s(y) (z - z0)/(z1 - z0), s(y) = sag (y/w)^2: the top falls towards +-w, the bottom stays; normals by
        # the inverse transpose of the warp's Jacobian.
        h = z1 - z0
        for k in range(len(rings)):
            y, z = rings[k][:, 1], rings[k][:, 2]
            sy, dsy, t = sag*(y/sag_half_width)**2, 2*sag*y/sag_half_width**2, (z - z0)/h
            n = ring_n[k].copy()
            dzdz = 1 - sy/h
            ring_n[k] = np.c_[n[:, 0], n[:, 1] + dsy*t*n[:, 2]/dzdz, n[:, 2]/dzdz]
            rings[k] = np.c_[rings[k][:, :2], z - sy*t]
    loop = np.vstack([P, P[:1]])
    along = np.r_[0., np.cumsum(np.linalg.norm(np.diff(loop, axis=0), axis=1))]/UV_ALONG_M
    across = np.r_[0., np.cumsum(np.linalg.norm(np.diff(np.asarray(prof), axis=0), axis=1))]/UV_ACROSS_M
    tris, norms, uvs = [], [], []
    m = len(P)
    for k in range(len(prof) - 1):
        for i in range(m):
            j = (i + 1) % m
            quad = [rings[k][i], rings[k][j], rings[k + 1][j], rings[k + 1][i]]
            qn = [ring_n[k][i], ring_n[k][j], ring_n[k + 1][j], ring_n[k + 1][i]]
            qt = [(across[k], along[i]), (across[k], along[i + 1]), (across[k + 1], along[i + 1]),
                  (across[k + 1], along[i])]
            for a, b, c in ((0, 1, 2), (0, 2, 3)):
                tris.append([quad[a], quad[b], quad[c]])
                norms.append([qn[a], qn[b], qn[c]])
                uvs.append([qt[a], qt[b], qt[c]])
    planar = (lambda q: (q[1]/UV_ACROSS_M, q[0]/UV_ALONG_M)) if grain == 'x' else (
        lambda q: (q[0]/UV_ACROSS_M, q[1]/UV_ALONG_M))
    for k, sign in ((0, -1.), (len(prof) - 1, 1.)):
        ring, rn = rings[k], ring_n[k]
        centre = ring.mean(0)
        cn = np.array([0., 0., sign]) if not sag or sign < 0 else rn.mean(0)
        for i in range(m):
            tri = [centre, ring[i], ring[(i + 1) % m]]
            tris.append(tri)
            norms.append([cn, rn[i], rn[(i + 1) % m]] if sag and sign > 0 else [[0., 0., sign]]*3)
            uvs.append([planar(q) for q in tri])
    tris, norms = np.asarray(tris, float), np.asarray(norms, float)
    uvs = np.asarray(uvs, float) + np.asarray(uv_offset, float)
    norms /= np.linalg.norm(norms, axis=2, keepdims=True)
    geo = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    keep = np.linalg.norm(geo, axis=1) > 1e-12
    flip = (geo*norms.mean(1)).sum(1) < 0
    tris[flip], norms[flip], uvs[flip] = tris[flip][:, ::-1], norms[flip][:, ::-1], uvs[flip][:, ::-1]
    return tris[keep], norms[keep], uvs[keep]


def mirror_x(poly):
    """The footprint turned 180 deg about Z (the -X end), still CCW."""
    return -np.asarray(poly, float)


def footprints():
    hx, hy, r = LENGTH/2, WIDTH/2, CORNER_R
    xi = hx - END_T  # end boards' inner faces
    cx, cy = hx - r, hy - r  # corner arc centres
    yb = cy + np.sqrt(r*r - (xi - cx)**2) if xi > cx else hy  # outline's y where it crosses the inner face
    a_end = np.degrees(np.arctan2(yb - cy, xi - cx))
    end = np.vstack([[(xi, -yb)], corner_arc((cx, -cy), r, -a_end, 0.), corner_arc((cx, cy), r, 0., a_end),
                     [(xi, yb)]])
    xb = xi + EMBED
    base = [(-xb, -hy), (xb, -hy), (xb, hy), (-xb, hy)]
    side = [(-xb, hy - SIDE_T), (xb, hy - SIDE_T), (xb, hy), (-xb, hy)]
    x0, x1, hw, lr = hx - LIP_EMBED, hx + LIP_OUT, LIP_W/2, LIP_R
    lip = np.vstack([[(x0, -hw)], corner_arc((x1 - lr, -hw + lr), lr, -90., 0.),
                     corner_arc((x1 - lr, hw - lr), lr, 0., 90.), [(x0, hw)]])
    return dict(base=base, side=side, end=end, lip=lip)


def visual_parts():
    f = footprints()
    side = np.asarray(f['side'])
    return {
        'base': slab(f['base'], 0., BASE_TOP, EASE_R, EASE_R, 'x', (0., 0.)),
        'side_pos_y': slab(side, BASE_TOP, SIDE_TOP, EASE_R, SIDE_TOP_R, 'x', (.21, .37)),
        'side_neg_y': slab(mirror_x(side), BASE_TOP, SIDE_TOP, EASE_R, SIDE_TOP_R, 'x',
                           (.63, .11)),
        'end_pos_x': slab(f['end'], 0., END_TOP, EASE_R, END_TOP_R, 'y', (.37, .52), END_TOP_SAG_M, WIDTH/2),
        'end_neg_x': slab(mirror_x(f['end']), 0., END_TOP, EASE_R, END_TOP_R, 'y', (.81, .29), END_TOP_SAG_M, WIDTH/2),
        'lip_pos_x': slab(f['lip'], LIP_BOTTOM, END_TOP, LIP_EASE_R, LIP_EASE_R, 'y', (.37, .52)),
        'lip_neg_x': slab(mirror_x(f['lip']), LIP_BOTTOM, END_TOP, LIP_EASE_R, LIP_EASE_R, 'y', (.81, .29)),
    }


def box(lo, hi):
    """Closed box mesh with outward-wound triangles (its convex hull): a triangle-mesh import collides one side only."""
    import trimesh
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    v = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    solid = trimesh.Trimesh(v, process=True).convex_hull
    if not solid.is_watertight or solid.volume <= 0 or len(solid.vertices) != 8:
        raise ValueError('collision box must be closed')
    return np.asarray(solid.vertices), np.asarray(solid.faces, np.int32)


def collision_boxes():
    hx, hy, xi = LENGTH/2, WIDTH/2, LENGTH/2 - END_T
    return {
        'base': ((-xi, -hy, 0.), (xi, hy, BASE_TOP)),
        'side_pos_y': ((-xi, hy - SIDE_T, BASE_TOP), (xi, hy, SIDE_TOP)),
        'side_neg_y': ((-xi, -hy, BASE_TOP), (xi, -hy + SIDE_T, SIDE_TOP)),
        'end_pos_x': ((xi, -hy, 0.), (hx, hy, END_TOP)),
        'end_neg_x': ((-hx, -hy, 0.), (-xi, hy, END_TOP)),
        'lip_pos_x': ((hx, -LIP_W/2, LIP_BOTTOM), (hx + LIP_OUT, LIP_W/2, END_TOP)),
        'lip_neg_x': ((-hx - LIP_OUT, -LIP_W/2, LIP_BOTTOM), (-hx, LIP_W/2, END_TOP)),
    }


def mass_properties(boxes, mass_kg=MASS_KG):
    vols = {n: float(np.prod(np.subtract(hi, lo))) for n, (lo, hi) in boxes.items()}
    rho = mass_kg/sum(vols.values())
    com = sum(rho*vols[n]*(np.add(lo, hi)/2) for n, (lo, hi) in boxes.items())/mass_kg
    inertia = np.zeros((3, 3))
    for n, (lo, hi) in boxes.items():
        m, s, c = rho*vols[n], np.subtract(hi, lo), np.add(lo, hi)/2 - com
        own = m/12*np.diag([s[1]**2 + s[2]**2, s[0]**2 + s[2]**2, s[0]**2 + s[1]**2])
        inertia += own + m*(np.dot(c, c)*np.eye(3) - np.outer(c, c))
    return com, inertia, rho, vols


def build(output: Path = OUTPUT) -> dict:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt
    tex_dir = ASSET_DIR/'textures'
    tex_dir.mkdir(exist_ok=True)
    for name in TEXTURES.values():
        shutil.copyfile(TEXTURE_SOURCE/name, tex_dir/name)
    parts = visual_parts()
    boxes = collision_boxes()
    com, inertia, rho, vols = mass_properties(boxes)
    if not np.allclose(inertia, np.diag(np.diag(inertia)), atol=1e-9):
        raise ValueError('expected a symmetric tray (diagonal inertia)')
    allpts = np.vstack([t.reshape(-1, 3) for t, _, _ in parts.values()])
    out = np.abs(allpts[:, 0]) > LENGTH/2 + 1e-6
    lowest_outside = float(allpts[out, 2].min())
    if lowest_outside < LIP_BOTTOM - 1e-6:
        raise ValueError(f'visual geometry below the lips outside the end boards: z {lowest_outside}')

    output = Path(output).resolve()
    if output.exists():
        output.unlink()
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/ServingTray')
    stage.SetDefaultPrim(root.GetPrim())
    UsdPhysics.RigidBodyAPI.Apply(root.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(root.GetPrim())
    mass_api.CreateMassAttr(MASS_KG)
    mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*com))
    mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*np.diag(inertia)))

    look = UsdShade.Material.Define(stage, '/ServingTray/Looks/lacquered_oak')
    surface = UsdShade.Shader.Define(stage, look.GetPath().AppendChild('surface'))
    surface.CreateIdAttr('UsdPreviewSurface')
    surface.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
    surface.CreateInput('ior', Sdf.ValueTypeNames.Float).Set(1.5)
    reader = UsdShade.Shader.Define(stage, look.GetPath().AppendChild('uv'))
    reader.CreateIdAttr('UsdPrimvarReader_float2')
    reader.CreateInput('varname', Sdf.ValueTypeNames.Token).Set('st')
    reader.CreateOutput('result', Sdf.ValueTypeNames.Float2)
    for key, target, out_name, space, scale, bias in (
            ('diff', 'diffuseColor', 'rgb', 'sRGB', (*DIFFUSE_TINT, 1.), None),
            ('rough', 'roughness', 'r', 'raw', (ROUGH_SCALE,)*3 + (1.,), (ROUGH_BIAS,)*3 + (0.,)),
            ('nor_gl', 'normal', 'rgb', 'raw', NORMAL_SCALE, NORMAL_BIAS)):
        tex = UsdShade.Shader.Define(stage, look.GetPath().AppendChild(key))
        tex.CreateIdAttr('UsdUVTexture')
        tex.CreateInput('file', Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(f'textures/{TEXTURES[key]}'))
        tex.CreateInput('sourceColorSpace', Sdf.ValueTypeNames.Token).Set(space)
        tex.CreateInput('wrapS', Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('wrapT', Sdf.ValueTypeNames.Token).Set('repeat')
        tex.CreateInput('st', Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), 'result')
        tex.CreateInput('scale', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*scale))
        if bias is not None:
            tex.CreateInput('bias', Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(*bias))
        value_type = Sdf.ValueTypeNames.Float if out_name == 'r' else Sdf.ValueTypeNames.Float3
        tex.CreateOutput(out_name, value_type)
        target_type = {'diffuseColor': Sdf.ValueTypeNames.Color3f, 'roughness': Sdf.ValueTypeNames.Float,
                       'normal': Sdf.ValueTypeNames.Normal3f}[target]
        surface.CreateInput(target, target_type).ConnectToSource(tex.ConnectableAPI(), out_name)
    look.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')

    triangles = 0
    for name, (tris, norms, uvs) in parts.items():
        mesh = UsdGeom.Mesh.Define(stage, f'/ServingTray/visual/{name}')
        pts = tris.reshape(-1, 3)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pts, np.float32)))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(tris), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(pts), dtype=np.int32)))
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(norms.reshape(-1, 3), np.float32)))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*pts.min(0).tolist()), Gf.Vec3f(*pts.max(0).tolist())]))
        UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                                UsdGeom.Tokens.faceVarying).Set(
            Vt.Vec2fArray.FromNumpy(np.ascontiguousarray(uvs.reshape(-1, 2), np.float32)))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
        triangles += len(tris)

    material = UsdShade.Material.Define(stage, '/ServingTray/physics_material')
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(FRICTION)
    api.CreateDynamicFrictionAttr(FRICTION)
    api.CreateRestitutionAttr(0.)
    for name, (lo, hi) in boxes.items():
        vertices, faces = box(lo, hi)
        collider = UsdGeom.Mesh.Define(stage, f'/ServingTray/collision/{name}')
        collider.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
        collider.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
        collider.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
        collider.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        collider.CreatePurposeAttr(UsdGeom.Tokens.guide)
        collider.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(collider.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.convexHull)
        collider.GetPrim().CreateAttribute('newton:maxHullVertices', Sdf.ValueTypeNames.Int).Set(8)
        collider.GetPrim().CreateAttribute('newton:contactGap', Sdf.ValueTypeNames.Float).Set(CONTACT_GAP_M)
        collider.GetPrim().CreateAttribute('newton:contactMargin', Sdf.ValueTypeNames.Float).Set(0.)
        UsdShade.MaterialBindingAPI.Apply(collider.GetPrim()).Bind(material, materialPurpose='physics')
    stage.GetRootLayer().Save()

    reopened = Usd.Stage.Open(str(output))
    rigid = [p.GetPath().pathString for p in reopened.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
    colliders = [p.GetPath().pathString for p in reopened.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    if rigid != ['/ServingTray'] or sorted(colliders) != sorted(f'/ServingTray/collision/{n}' for n in boxes):
        raise ValueError(f'expected one rigid body and the collider pieces: {rigid}, {colliders}')
    report = dict(
        asset_id=ASSET_ID, output=fingerprint(output),
        textures=[fingerprint(tex_dir/n) for n in TEXTURES.values()],
        texture_sources=[fingerprint(TEXTURE_SOURCE/n) for n in TEXTURES.values()],
        geometry=dict(body_length_m=LENGTH, body_width_m=WIDTH, corner_radius_m=CORNER_R, base_plate_z_m=[0., BASE_TOP],
                      side_wall_thickness_m=SIDE_T, side_wall_top_z_m=SIDE_TOP, end_board_thickness_m=END_T,
                      end_board_top_z_m=END_TOP, end_board_outer_face_x_m=LENGTH/2,
                      inner_length_m=LENGTH - 2*END_T, inner_width_m=WIDTH - 2*SIDE_T, inner_depth_m=SIDE_TOP - BASE_TOP,
                      lip_z_m=[LIP_BOTTOM, END_TOP], lip_x_m=[LENGTH/2, LENGTH/2 + LIP_OUT], lip_protrusion_m=LIP_OUT,
                      lip_width_m=LIP_W, lip_thickness_m=LIP_T, lip_corner_radius_m=LIP_R,
                      overall_m=[LENGTH + 2*LIP_OUT, WIDTH, END_TOP]),
        visual_bounds_m=[allpts.min(0).tolist(), allpts.max(0).tolist()], visual_triangles=int(triangles),
        visual_lowest_z_outside_end_boards_m=lowest_outside,
        visual_edge_easing_m=dict(boards=EASE_R, side_wall_top=SIDE_TOP_R, end_board_top=END_TOP_R, end_board_top_sag=END_TOP_SAG_M, lips=LIP_EASE_R),
        uv_tile_m=dict(across_grain=UV_ACROSS_M, along_grain=UV_ALONG_M),
        material=dict(roughness_scale_bias=[ROUGH_SCALE, ROUGH_BIAS], normal_scale=NORMAL_SCALE,
                      normal_bias=NORMAL_BIAS, diffuse_tint=DIFFUSE_TINT),
        collision_boxes_m={n: [list(lo), list(hi)] for n, (lo, hi) in boxes.items()},
        mass_kg=MASS_KG, density_kg_m3=rho, box_volumes_m3=vols, center_of_mass_m=com.tolist(),
        diagonal_inertia_kg_m2=np.diag(inertia).tolist(), friction=FRICTION, restitution=0.,
        contact_gap_m=CONTACT_GAP_M, contact_margin_m=0.,
        assumptions='Mass 0.70 kg and friction 0.5 are estimates; uniform density over the collision boxes',
        origin='bottom centre, +Z up, X the long axis (end boards and lips at +-X)', runtime_generation=False)
    (ASSET_DIR/'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    print(json.dumps(build(args.output), indent=2))
