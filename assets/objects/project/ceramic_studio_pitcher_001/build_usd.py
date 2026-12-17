"""Author the Ceramic Studio water pitcher and the clear glass tumbler as Newton rigid bodies (USD).

H2 + Sharpa pour-water task (owner request 2026-11-05): the right hand grasps the pitcher's handle with a fist and pours
into the tumbler standing on the table. Both are procedural (no registered pitcher exists; the registered cups are
opaque, soft or deformable). The liquid is not geometry: the task-owned pour coupling
(``humanoid_newton.engine.pour_coupling``) owns its volume, the renderer draws it from the recorded state, and its
weight acts through the coupling, so the assets carry the empty containers' mass. Keep the cavity numbers below equal
to the task config's ``pour_liquids`` parameters (``geometry()`` writes them to the build reports and manifests).

Pitcher (``ceramic_studio_pitcher_001``): a straight cylinder, 74 mm across and 135 mm tall (cavity 69 mm across from
5 mm up to the rim, 486 mL), a spout flaring the rim out to 49 mm from the axis at +X, and a D-shaped loop handle at
-X: a 26 mm bar 34 mm off the body (room for the Sharpa fingertips curling behind it) with an 80 mm tall opening
(four Sharpa fingers, about 20 mm each). Cream glaze with a cobalt band under the rim. Colliders: the body prism, a
spout hull and five handle hulls (top arm, top corner, bar, bottom corner, bottom arm); 0.18 kg empty.

Tumbler (``ceramic_studio_glass_tumbler_001``): a straight clear glass tumbler, 68 mm across and 95 mm tall (cavity
63 mm across from a 6 mm base, 266 mL). Visual (2026-11-06, owner: more glass-like, with the provided glass_water
looks): one closed solid glass body, a 2.5 mm wall with a fully rounded rim, a 0.8 mm fillet at the cavity floor and a
6 mm heavy base whose bottom is recessed 1.6 mm (the foot ring 0.3 mm above the tabletop, no face coplanar with the
table). Its material references the glass look of ``material:user:glass_water``. Nested refractive volumes (glass
holding the refractive liquid) need the opt-in RTPT budget ``splat_render.apply_transmission_budget``; the mesh
carries ``enableFastRefractionShadow`` and ``doNotCastShadows`` (its mesh shadow on the Gaussian-splat table stays
opaque and darkens the glass interior). Collider: one prism; 0.22 kg (heavy base); physics unchanged.

Frames: origin at the bottom centre, +Z up the axis; the pitcher's spout at +X, its handle at -X.

    PYTHONPATH=src .venv_sim/bin/python assets/objects/project/ceramic_studio_pitcher_001/build_usd.py
"""
from __future__ import annotations

import importlib.util
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
TUMBLER_DIR = HERE.parent / 'ceramic_studio_glass_tumbler_001'
_spec = importlib.util.spec_from_file_location(
    'glaze_bottle_builder', HERE.parent / 'ceramic_studio_glaze_bottle_001/build_usd.py')
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

# ----- pitcher (mm) ---------------------------------------------------------------------------------------------------
OUTER_R, INNER_R, FLOOR, RIM = 37., 34.5, 5., 135.
SPOUT_R, SPOUT_HALF_DEG, SPOUT_DROP, SPOUT_Z0 = 49., 38., 0., 112.
SPOUT_WIDTH = 22.
HANDLE_R = 13.
# Handle centreline (x, z) in the y = 0 plane: top arm, top corner, bar, bottom corner, bottom arm.
HANDLE_BAR_X, HANDLE_TOP_Z, HANDLE_BOTTOM_Z, HANDLE_CORNER = -84., 124., 16., 16.
BAND_Z = (118., 126.)
PITCHER_MASS_KG = .18
PITCHER_COM_MM = (-11., 0., 58.)
GLAZE_COLOR, GLAZE_ROUGHNESS = (.86, .83, .76), .35
BAND_COLOR = (.07, .15, .40)

# ----- tumbler (mm) ---------------------------------------------------------------------------------------------------
CUP_OUTER_R, CUP_INNER_R, CUP_FLOOR, CUP_RIM = 34., 31.5, 6., 95.
CUP_MASS_KG = .22
CUP_COM_MM = (0., 0., 30.)
# Visual glass body (mm): rounded rim, cavity-floor fillet, recessed bottom (centre height) and foot ring clearance.
CUP_FLOOR_FILLET, CUP_FOOT_R, CUP_RECESS, CUP_FOOT_LIFT = .8, 2.5, 1.6, .3
# Glass look: the provided package (assets/materials/glass_water/asset.json), referenced, not copied.
GLASS_LOOK_USD = ROOT / 'assets/materials/glass_water/glass_cup/Asset.usdc'
GLASS_LOOK_PRIM = '/Asset/Looks/Glass'


def handle_centreline(samples: int = 96) -> np.ndarray:
    """(x, z) mm along the handle loop from the upper body joint to the lower one."""
    c, x, top, bottom = HANDLE_CORNER, HANDLE_BAR_X, HANDLE_TOP_Z, HANDLE_BOTTOM_Z
    pieces = [np.linspace([-OUTER_R + 2., top - 2.], [x + c, top], 16)]
    t = np.linspace(math.pi / 2., math.pi, 12)
    pieces.append(np.c_[x + c + c * np.cos(t), top - c + c * np.sin(t)])
    pieces.append(np.linspace([x, top - c], [x, bottom + c], 36))
    t = np.linspace(math.pi, 1.5 * math.pi, 12)
    pieces.append(np.c_[x + c + c * np.cos(t), bottom + c + c * np.sin(t)])
    pieces.append(np.linspace([x + c, bottom], [-OUTER_R + 2., bottom + 2.], 16))
    line = np.vstack(pieces)
    keep = np.r_[True, np.linalg.norm(np.diff(line, axis=0), axis=1) > 1.e-6]
    return line[keep]


def tube(line_xz, radius, sides=24):
    """Swept circular tube mesh (points m, quad faces) along a centreline in the y = 0 plane, ends capped."""
    line = np.c_[line_xz[:, 0], np.zeros(len(line_xz)), line_xz[:, 1]]
    tangents = np.gradient(line, axis=0)
    tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
    side = np.array([0., 1., 0.])
    angles = np.linspace(0., 2. * math.pi, sides, endpoint=False)
    rings = []
    for p, t in zip(line, tangents):
        n = np.cross(side, t)
        n /= np.linalg.norm(n)
        rings.append(p + radius * (np.cos(angles)[:, None] * n + np.sin(angles)[:, None] * side))
    points = np.vstack(rings + [line[:1], line[-1:]]) / 1000.
    m, faces = len(rings), []
    for i in range(m - 1):
        for k in range(sides):
            a, b = i * sides + k, i * sides + (k + 1) % sides
            faces.append((a, a + sides, b + sides, b))
    first, last = m * sides, m * sides + 1
    faces += [(first, k, (k + 1) % sides) for k in range(sides)]
    faces += [(last, (m - 1) * sides + (k + 1) % sides, (m - 1) * sides + k) for k in range(sides)]
    return points, faces


def spout_bump(theta: np.ndarray) -> np.ndarray:
    """0..1 spout weight over the azimuth (1 at +X, 0 beyond ``SPOUT_HALF_DEG``)."""
    u = np.clip(np.abs(np.angle(np.exp(1j * theta))) / math.radians(SPOUT_HALF_DEG), 0., 1.)
    return np.cos(.5 * math.pi * u) ** 2


def pitcher_shell(segments: int = 128):
    """Hollow pitcher (points m, faces): outside up from the foot, a rounded lip, the inside down to the floor; rings
    above ``SPOUT_Z0`` flare out toward the spout lip (``SPOUT_R`` at the rim)."""
    path = [(0., 0.), (0., OUTER_R - 3.), (.8, OUTER_R - 1.), (3., OUTER_R), (RIM - 1.2, OUTER_R),
            (RIM - .2, OUTER_R - .6), (RIM, OUTER_R - 1.25), (RIM - .2, INNER_R + .6), (RIM - 1.2, INNER_R),
            (FLOOR + 3., INNER_R), (FLOOR + .6, INNER_R - 1.5), (FLOOR, INNER_R - 3.5), (FLOOR, 0.)]
    points, faces = B.lathe(path, segments, caps=False)
    thetas = np.linspace(0., 2. * math.pi, segments, endpoint=False)
    bump = spout_bump(thetas)
    for ring, (z, r) in enumerate(path):
        if z <= SPOUT_Z0 or r <= 0.:
            continue
        rise = ((z - SPOUT_Z0) / (RIM - SPOUT_Z0)) ** 2
        extra = (SPOUT_R - INNER_R) * rise * bump / 1000.
        sl = slice(ring * segments, (ring + 1) * segments)
        points[sl, 0] += extra * np.cos(thetas)
        points[sl, 1] += extra * np.sin(thetas)
    return points, faces


def spout_collider_points() -> np.ndarray:
    """Outer surface of the spout flare (m) for one convex hull."""
    pts = []
    for theta in np.radians(np.linspace(-SPOUT_HALF_DEG, SPOUT_HALF_DEG, 15)):
        b = float(spout_bump(np.array([theta]))[0])
        for z in np.linspace(SPOUT_Z0, RIM, 6):
            rise = ((z - SPOUT_Z0) / (RIM - SPOUT_Z0)) ** 2
            r = OUTER_R + (SPOUT_R - INNER_R) * rise * b
            pts.append((r * math.cos(theta), r * math.sin(theta), z))
    return np.asarray(pts) / 1000.


def handle_hulls():
    """Five convex pieces of the handle (name, points m): circles of ``HANDLE_R`` swept along each centreline piece."""
    c, x, top, bottom = HANDLE_CORNER, HANDLE_BAR_X, HANDLE_TOP_Z, HANDLE_BOTTOM_Z
    angles = np.linspace(0., 2. * math.pi, 16, endpoint=False)

    def sweep(line_xz):
        line = np.asarray(line_xz, float)
        tangents = np.gradient(line, axis=0) if len(line) > 1 else np.array([[1., 0.]])
        out = []
        for p, t in zip(line, tangents):
            t = t / np.linalg.norm(t)
            n = np.array([-t[1], t[0]])
            for a in angles:
                out.append((p[0] + HANDLE_R * math.cos(a) * n[0], HANDLE_R * math.sin(a), p[1] + HANDLE_R * math.cos(a) * n[1]))
        return np.asarray(out) / 1000.
    t_top = np.linspace(math.pi / 2., math.pi, 6)
    t_bot = np.linspace(math.pi, 1.5 * math.pi, 6)
    return [('handle_top', sweep(np.linspace([-OUTER_R + 2., top - 2.], [x + c, top], 4))),
            ('handle_top_corner', sweep(np.c_[x + c + c * np.cos(t_top), top - c + c * np.sin(t_top)])),
            ('handle_bar', sweep(np.linspace([x, top - c], [x, bottom + c], 4))),
            ('handle_bottom_corner', sweep(np.c_[x + c + c * np.cos(t_bot), bottom + c + c * np.sin(t_bot)])),
            ('handle_bottom', sweep(np.linspace([x + c, bottom], [-OUTER_R + 2., bottom + 2.], 4)))]


def glass_material(stage, path, usd_dir: Path):
    """The provided glass look, referenced relative to the authored USD (its MDL path resolves in the package)."""
    import os
    from pxr import UsdShade
    prim = stage.DefinePrim(path, 'Material')
    prim.GetReferences().AddReference(Path(os.path.relpath(GLASS_LOOK_USD, usd_dir)).as_posix(), GLASS_LOOK_PRIM)
    return UsdShade.Material(prim)


def arc(centre, radius, a0_deg, a1_deg, samples):
    return [(centre[0] + radius * math.cos(a), centre[1] + radius * math.sin(a))
            for a in np.radians(np.linspace(a0_deg, a1_deg, samples))]


def tumbler_profile() -> list:
    """(r, z) mm boundary of the solid glass body, counter-clockwise from the recessed bottom centre to the cavity
    floor centre: recess, foot ring, outer wall, rounded rim, inner wall, floor fillet, cavity floor."""
    wall = CUP_OUTER_R - CUP_INNER_R
    foot = CUP_OUTER_R - CUP_FOOT_R
    p = [(0., CUP_RECESS), (foot - 5.5, CUP_RECESS), (foot - 3., CUP_FOOT_LIFT), (foot, CUP_FOOT_LIFT)]
    p += arc((foot, CUP_FOOT_LIFT + CUP_FOOT_R), CUP_FOOT_R, -90., 0., 10)[1:]
    p += [(CUP_OUTER_R, CUP_RIM - wall / 2.)]
    p += arc((CUP_INNER_R + wall / 2., CUP_RIM - wall / 2.), wall / 2., 0., 180., 19)[1:]
    p += [(CUP_INNER_R, CUP_FLOOR + CUP_FLOOR_FILLET)]
    p += arc((CUP_INNER_R - CUP_FLOOR_FILLET, CUP_FLOOR + CUP_FLOOR_FILLET), CUP_FLOOR_FILLET, 0., -90., 7)[1:]
    return p + [(0., CUP_FLOOR)]


def revolve(profile_mm, segments: int = 128, hard_deg: float = 35.):
    """Closed surface of revolution of an (r, z) mm polyline traversed counter-clockwise (outward normal (dz, -dr)),
    starting and ending on the axis (triangle fans there). Corners sharper than ``hard_deg`` keep split normals:
    averaged normals across a sharp edge bend refraction. Returns points (m), faces and vertex normals."""
    prof = [tuple(map(float, q)) for q in profile_mm]
    edges = list(zip(prof[:-1], prof[1:]))
    edge_normals = []
    for (r0, z0), (r1, z1) in edges:
        d = np.array([r1 - r0, z1 - z0]) / math.hypot(r1 - r0, z1 - z0)
        edge_normals.append(np.array([d[1], -d[0]]))

    def end_normal(i, end):
        j = i - 1 if end == 0 else i + 1
        if j < 0 or j >= len(edges):
            return edge_normals[i]
        if math.degrees(math.acos(np.clip(edge_normals[i] @ edge_normals[j], -1., 1.))) > hard_deg:
            return edge_normals[i]
        v = edge_normals[i] + edge_normals[j]
        return v / np.linalg.norm(v)

    th = np.linspace(0., 2. * math.pi, segments, endpoint=False)
    c, s = np.cos(th), np.sin(th)
    points, normals, faces = [], [], []
    for i, ((r0, z0), (r1, z1)) in enumerate(edges):
        base = len(points)
        for (r, z), n in (((r0, z0), end_normal(i, 0)), ((r1, z1), end_normal(i, 1))):
            points += [(r * c[k] / 1000., r * s[k] / 1000., z / 1000.) for k in range(segments)]
            normals += [(n[0] * c[k], n[0] * s[k], n[1]) for k in range(segments)]
        for k in range(segments):
            a, b = base + k, base + (k + 1) % segments
            faces.append((a, b + segments, a + segments) if r0 == 0. else (a, b, b + segments) if r1 == 0.
                         else (a, b, b + segments, a + segments))
    return np.asarray(points), faces, np.asarray(normals)


def build_pitcher(output: Path) -> dict:
    from pxr import Sdf
    stage, root = B.new_stage(output, '/Pitcher')
    m, r, h = PITCHER_MASS_KG, OUTER_R / 1000., RIM / 1000.
    # Thin cylindrical shell plus the handle about 85 mm off the axis (about a fifth of the mass).
    inertia = (m * (r * r / 2. + h * h / 3.) * .9, m * (r * r / 2. + h * h / 3.) * .9 + .2 * m * .085 ** 2,
               .8 * m * r * r + .2 * m * .085 ** 2)
    B.rigid(root, m, np.asarray(PITCHER_COM_MM) / 1000., inertia)
    glaze = B.visual_material(stage, '/Pitcher/materials/glaze', GLAZE_COLOR, GLAZE_ROUGHNESS)
    band = B.visual_material(stage, '/Pitcher/materials/band', BAND_COLOR, .3)
    B.define_mesh(stage, '/Pitcher/visual/body', *pitcher_shell(), glaze)
    B.define_mesh(stage, '/Pitcher/visual/handle', *tube(handle_centreline(), HANDLE_R), glaze)
    # Cobalt band 0.3 mm proud of the outside, open over the spout and the handle joint.
    arc = np.linspace(np.radians(SPOUT_HALF_DEG + 6.), np.radians(360. - SPOUT_HALF_DEG - 6.), 96)
    arc = arc[np.abs(np.angle(np.exp(1j * (arc - math.pi)))) > np.radians(16.)]
    pieces = np.split(arc, np.flatnonzero(np.diff(arc) > .1) + 1)
    for i, piece in enumerate(pieces):
        pts = [[(OUTER_R + .3) * math.cos(a) / 1000., (OUTER_R + .3) * math.sin(a) / 1000., z / 1000.]
               for z in BAND_Z for a in piece]
        n = len(piece)
        B.define_mesh(stage, f'/Pitcher/visual/band_{i}', np.asarray(pts),
                      [(k, k + 1, n + k + 1, n + k) for k in range(n - 1)], band)
    material = B.physics_material(stage, '/Pitcher/physics_materials/glaze')
    shapes = [('body', B.prism(OUTER_R / 1000., 0., RIM / 1000.)), ('spout', spout_collider_points())]
    shapes += handle_hulls()
    colliders = [B.collider(stage, f'/Pitcher/collision/{name}', pts, material) for name, pts in shapes]
    root.CreateAttribute('humanoid:liquidOwner', Sdf.ValueTypeNames.String).Set('task pour coupling (pour_liquids)')
    stage.GetRootLayer().Save()
    return dict(output=B.fingerprint(output), colliders=colliders, mass_kg=m,
                center_of_mass_m=[v / 1000. for v in PITCHER_COM_MM], diagonal_inertia_kg_m2=[round(v, 8) for v in inertia],
                frame='origin at the bottom centre, +Z up the axis, spout at +X, handle at -X')


def build_tumbler(output: Path) -> dict:
    stage, root = B.new_stage(output, '/GlassTumbler')
    m, r, h = CUP_MASS_KG, CUP_OUTER_R / 1000., CUP_RIM / 1000.
    inertia = (m * (3 * r * r + h * h) / 12., m * (3 * r * r + h * h) / 12., m * r * r / 2.)
    B.rigid(root, m, np.asarray(CUP_COM_MM) / 1000., inertia)
    look = glass_material(stage, '/GlassTumbler/materials/glass', output.parent)
    from pxr import Sdf, UsdGeom, UsdShade, Vt
    points, faces, normals = revolve(tumbler_profile())
    mesh = UsdGeom.Mesh.Define(stage, '/GlassTumbler/visual/glass')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr([len(f) for f in faces])
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normals.astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
    mesh.CreateDoubleSidedAttr(True)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(look)
    # RTPT shadow rays stop at refractive geometry unless this is set (assets/GAUSSIAN_SCENES.md section 8); its mesh
    # shadow on the Gaussian-splat table stays opaque and darkens the glass interior, so it casts none.
    mesh.GetPrim().CreateAttribute('primvars:enableFastRefractionShadow', Sdf.ValueTypeNames.Bool).Set(True)
    mesh.GetPrim().CreateAttribute('primvars:doNotCastShadows', Sdf.ValueTypeNames.Bool).Set(True)
    material = B.physics_material(stage, '/GlassTumbler/physics_materials/glass')
    colliders = [B.collider(stage, '/GlassTumbler/collision/body', B.prism(r, 0., h), material)]
    stage.GetRootLayer().Save()
    return dict(output=B.fingerprint(output), colliders=colliders, mass_kg=m,
                center_of_mass_m=[v / 1000. for v in CUP_COM_MM], diagonal_inertia_kg_m2=[round(v, 8) for v in inertia],
                frame='origin at the bottom centre, +Z up the axis')


def geometry() -> dict:
    """Cavity and handle numbers (metres) shared with the task config's pour coupling and the grasp design."""
    cavity = math.pi * (INNER_R / 1000.) ** 2 * (RIM - FLOOR) / 1000.
    return dict(
        pitcher=dict(outer_radius_m=OUTER_R / 1000., height_m=RIM / 1000.,
                     cavity=dict(inner_radius_m=INNER_R / 1000., floor_height_m=FLOOR / 1000., rim_height_m=RIM / 1000.,
                                 capacity_ml=round(cavity * 1.e6, 1)),
                     spout=dict(point_m=[SPOUT_R / 1000., 0., RIM / 1000.], width_m=SPOUT_WIDTH / 1000.,
                                half_angle_deg=SPOUT_HALF_DEG),
                     handle=dict(bar_axis_x_m=HANDLE_BAR_X / 1000., bar_radius_m=HANDLE_R / 1000.,
                                 bar_z_m=[(HANDLE_BOTTOM_Z + HANDLE_CORNER) / 1000., (HANDLE_TOP_Z - HANDLE_CORNER) / 1000.],
                                 gap_to_body_m=(-HANDLE_BAR_X - HANDLE_R - OUTER_R) / 1000.,
                                 opening_height_m=(HANDLE_TOP_Z - HANDLE_BOTTOM_Z - 2. * HANDLE_R) / 1000.,
                                 arms_z_m=[HANDLE_BOTTOM_Z / 1000., HANDLE_TOP_Z / 1000.])),
        tumbler=dict(outer_radius_m=CUP_OUTER_R / 1000., inner_radius_m=CUP_INNER_R / 1000.,
                     floor_height_m=CUP_FLOOR / 1000., rim_height_m=CUP_RIM / 1000.,
                     capacity_ml=round(math.pi * CUP_INNER_R ** 2 * (CUP_RIM - CUP_FLOOR) / 1000., 1)))


def build() -> dict:
    builder = Path(__file__).resolve().relative_to(ROOT).as_posix()
    contact = dict(friction=B.FRICTION, torsional_friction_m=B.TORSIONAL_FRICTION_M, condim=B.CONDIM,
                   solref=list(B.SOLREF), solimp=list(B.SOLIMP), priority=B.PRIORITY)
    pitcher = dict(builder=builder, pitcher=build_pitcher(HERE / 'pitcher.usda'), geometry=geometry(), contact=contact,
                   colours=dict(glaze=GLAZE_COLOR, band=BAND_COLOR))
    (HERE / 'build_report.json').write_text(json.dumps(pitcher, indent=2) + '\n')
    tumbler = dict(builder=builder, tumbler=build_tumbler(TUMBLER_DIR / 'glass_tumbler.usda'),
                   geometry=geometry()['tumbler'], contact=contact,
                   appearance=dict(glass_look=dict(asset='material:user:glass_water',
                                                   usd=GLASS_LOOK_USD.relative_to(ROOT).as_posix(), prim=GLASS_LOOK_PRIM),
                                   visual_body_mm=dict(floor_fillet=CUP_FLOOR_FILLET, foot_radius=CUP_FOOT_R,
                                                       recess_height=CUP_RECESS, foot_lift=CUP_FOOT_LIFT),
                                   primvars=['enableFastRefractionShadow', 'doNotCastShadows'],
                                   render='needs splat_render.apply_transmission_budget when holding a refractive liquid'))
    (TUMBLER_DIR / 'build_report.json').write_text(json.dumps(tumbler, indent=2) + '\n')
    return dict(pitcher=pitcher, tumbler=tumbler)


if __name__ == '__main__':
    print(json.dumps(build(), indent=1))
