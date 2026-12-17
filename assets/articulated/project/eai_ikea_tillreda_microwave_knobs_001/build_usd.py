"""Build `articulated:project:eai_ikea_tillreda_microwave_knobs_001`: the TILLREDA microwave with turning knobs.

The hinged microwave `eai_ikea_tillreda_microwave_001` (cabinet, door, door hinge and cam latch) is referenced unchanged;
this builder only replaces its two control knobs, which are welded to the cabinet there, by bodies on revolute joints:
- `power_knob` on `power_knob_joint`: IKEA's five power levels (manual AA-2231537, TILLREDA 204.933.60: Min 115 W,
  230 W, Med 390 W, 540 W, Max 700 W), one click stop each at the panel's printed marks, 45 deg apart, clockwise seen
  from the front, hard stops at Min and Max (`rotary_detent` joint behaviour);
- `timer_knob` on `timer_knob_joint`: the clockwork timer, 0 to 30 min clockwise, scale from the printed numerals;
  winding works against the mainspring, released it runs back at one minute per minute and stops at 0 (`spring_timer`).
Each knob's angle 0 is its rest pose in IKEA's product photo (pe783444): power at Min, timer at 0.

Knob geometry: the package knobs are revolved shells, 35.5 mm across and 15.8 mm proud of the panel, with a flat face
and a 1 mm round-over. Their exact profile (radius against depth) is read from the package mesh and revolved again
with the pointer IKEA's photos show: a groove 0.5 mm wide and 0.4 mm deep from the rim to a quarter of the radius
(the package knobs carry a 0.8 x 0.4 mm dimple instead). Package ABS material, colliders a cylinder per knob.
Printed marks (package meshes, unchanged) give the stops and the scale; the builder checks them.

    PYTHONPATH=src .venv_sim/bin/python -I assets/articulated/project/eai_ikea_tillreda_microwave_knobs_001/build_usd.py
"""
import json
import math
import os
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

ASSET_DIR = Path(__file__).resolve().parent
REPO = ASSET_DIR.parents[3]
BASE = REPO/'assets/articulated/project/eai_ikea_tillreda_microwave_001/eai_ikea_tillreda_microwave_001.usda'
VISUAL = REPO/'assets/bundles/user/ikea_tillreda_microwave_001/teammate_package_20261023/asset/microwave_runtime_closed.usdc'
OUT = ASSET_DIR/'eai_ikea_tillreda_microwave_knobs_001.usda'
PANEL_Y = -0.1542  # front face of the printed control panel (package frame, door on -y)
ABS = '/microwave/cabinet/visual/_materials/Ivory_white_ABS___photographed_controls'
# IKEA product photo pe783444: a grey line from the rim to about a quarter of the radius. 0.5 x 0.4 mm read too faint
# in the renders (user 2026-12-08: clearer pointer), hence 0.8 x 1.0 mm and the groove's own darker grey.
GROOVE = {'width_m': 0.0008, 'depth_m': 0.001, 'inner_radius_fraction': 0.25, 'shade': (0.36, 0.355, 0.345)}
SEGMENTS = 288
SOLREF = (0.01, 1.)  # knob joint stops and dry friction: MuJoCo time constant (2 x the 5 ms runtime step), damping ratio
SOLIMP = [0.99, 0.9999, 0.001, 0.5, 2.]
KNOBS = {
    # armature: the switch rotor / clockwork train reflected to the knob, raised to 2e-4 kg m2 for the 5 ms step (the
    # 8 g knob alone, 1.3e-6, moved 15 deg in one step under a 0.15 N m push and rang +-30 deg on its stop; probe
    # 2026-12-08). Turning 90 deg in 0.3 s then takes ~0.015 N m of inertia, a quarter of the detent.
    'power': {'package': 'Power_knob___35_5mm_circular_ABS', 'pointer_deg': 180.,  # at Min (9 o'clock)
              'mass_kg': 0.008, 'armature': 2e-4, 'friction_nm': 0.006, 'damping_nm_s_per_rad': 0.01,
              'detent_torque_nm': 0.07},
    'timer': {'package': 'Timer_knob___35_6mm_circular_ABS', 'pointer_deg': 90.,  # at 0 (12 o'clock)
              'mass_kg': 0.008, 'armature': 2e-4, 'friction_nm': 0.005, 'damping_nm_s_per_rad': 0.01,
              'spring_torque_nm': 0.03, 'escapement_stiffness_nm_per_rad': 4.0, 'slip_torque_nm': 0.1},
}
POWER_MARKS = [('Min', ['Printed_scale_dot_004', 'Printed_Min']), ('230 W', ['Printed_scale_dot_003']),
               ('Med', ['Printed_scale_dot_002', 'Printed_Med']), ('540 W', ['Printed_scale_dot_001']),
               ('Max', ['Printed_scale_dot', 'Printed_Max'])]
POWER_WATTS = [115, 230, 390, 540, 700]
TIMER_NUMERALS = [0, 1, 2, 3, 4, 5, 10, 15, 20, 30]
# The oven lamp (user 2026-12-08: an indicator when the oven is on). The TILLREDA has no indicator LED: the cavity lamp
# lights while it cooks (manual: 'In low power microwave cooking, oven light may become dim'), i.e. while the timer is
# off 0 with the door shut (the interlock). Shown as the lit cavity itself: an emissive liner 3 mm inside the cavity's
# back, side walls, ceiling and floor (render only), the cavity's worn white when off, glowing warm white when on.
# A sphere light was tried first (2026-12-08/09): its light on the cavity walls goes through RTPT's light cache, which
# no per-light setting can bypass, so the cavity took ~3 s to light up and kept glowing after the lamp went off (lamp
# A/C/D renders, hws_079_a8); a directly seen emissive surface switches on the frame (user 2026-12-09: emissive then).
# Door glass (user 2026-12-09: weaker reflections, the lamp barely showed): the package's clear OmniGlass (ior 1.5,
# frosting 0.035) mirrored the lit room over the dark cavity; ior 1.2 (as an anti-reflective film) and frosting 0.12.
DOOR_GLASS = {'shader': 'door/visual/_materials/Door_smoked_outer_glazing/OmniGlass', 'inputs:glass_ior': 1.2,
              'inputs:frosting_roughness': 0.12}
LAMP = {'material': '/microwave/cabinet/lamp_glow', 'liner': '/microwave/cabinet/lamp_liner', 'inset_m': 0.003,
        'cavity_m': {'x': (-0.2125, 0.0914), 'y': (-0.139, 0.148), 'z': (0.040, 0.245)},  # back in front of the package's back wall (0.157-0.169, not flat)
        'off_colour': (0.02, 0.02, 0.02),  # nearly black: a lit liner bounced its own glow into RTPT's light cache and the
        # cavity kept glowing ~25 % for seconds after the lamp went off (2026-12-09); dark, only its emission shows
        'on_emission': (1.0, 0.55, 0.18), 'on_intensity': 1000.,  # warm amber of the earlier 2700 K lamp (user 2026-12-09); OmniPBR emissive_intensity, tuned in hws_079_a8
        # Task a8 (user 2026-12-09): the lamp lights once the power knob (the upper one) is turned to 90 deg (Med) and
        # stays on beyond it; 85 deg so the Med click stop (90 +- its 1-2 deg friction play) counts as on.
        'on_when': {'joint': 'power_knob_joint', 'body': 'power_knob', 'above_deg': 85.0, 'door_joint': 'door_hinge',
                    'door_closed_above_deg': -2.0}}


def world_points(stage, path):
    prim = stage.GetPrimAtPath(path)
    meshes = [p for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)]
    out = []
    for m in meshes:
        x = UsdGeom.Xformable(m).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        out += [np.array(x.Transform(Gf.Vec3d(*v))) for v in UsdGeom.Mesh(m).GetPointsAttr().Get()]
    return np.asarray(out)


def centre(stage, path):
    p = world_points(stage, path)
    return (p.min(0)+p.max(0))/2


def clockwise_deg(c, p):
    """Clockwise angle seen from the front (from -y) of point p about centre c, 0 at 12 o'clock."""
    return (90. - math.degrees(math.atan2(p[2]-c[2], p[0]-c[0]))) % 360.


def knob_profile(stage, name):
    """(radius, depth) outline of a package knob in the knob frame (origin on its axis in the panel plane, +y back
    into the panel), from the front centre round the rim to the back centre."""
    pts = world_points(stage, f'/Microwave/{name}')
    c = (pts.min(0)+pts.max(0))/2
    r = np.hypot(pts[:, 0]-c[0], pts[:, 2]-c[2])
    y = pts[:, 1]-PANEL_Y
    rings = {}
    for rr, yy in zip(np.round(r, 5), np.round(y, 5)):
        rings[yy] = max(rings.get(yy, 0.), rr)
    ys = sorted(rings)  # front (most negative) first: the face, the round-over, the side, the back
    return np.array([(0., ys[0])] + [(rings[yy], yy) for yy in ys] + [(0., ys[-1])]), c


def revolve_with_groove(profile, pointer_deg, groove):
    """Triangle mesh of the knob: the profile revolved about +y, a radial groove cut towards pointer_deg (angle in
    the x-z plane, counter-clockwise from +x seen from the front). Returns points, face counts, indices."""
    r_out = profile[:, 0].max()
    w, depth = groove['width_m'], groove['depth_m']
    r_in = groove['inner_radius_fraction']*r_out
    y_face = profile[1, 1]
    floor = y_face + depth
    # rings: centre, face rings (denser near the groove's inner end), then the outline beyond the flat face
    flat_r = profile[1, 0]
    face_r = sorted(set(np.round(np.r_[np.linspace(0, r_in, 9)[1:], np.linspace(r_in, flat_r, 25)], 7)))
    rings = [(r, y_face) for r in face_r] + [tuple(p) for p in profile[2:-1]]
    g = math.radians(pointer_deg)
    d_in = math.asin(w/2/r_in)
    base = [g + math.pi + 2*math.pi*j/SEGMENTS for j in range(SEGMENTS)]
    base = [a for a in base if abs(math.remainder(a - g, 2*math.pi)) > d_in*1.6]
    base = sorted(base, key=lambda a: math.remainder(a - g, 2*math.pi) % (2*math.pi))
    # columns: groove (5, counter-clockwise from the clockwise edge) then the rest counter-clockwise round to it
    kinds = ['edge_s', 'edge_f', 'mid_f', 'edge_f', 'edge_s'] + ['base']*len(base)
    pts, ring_rows, deep = [], [], []
    for k, (r, y) in enumerate(rings):
        grooved = r >= r_in - 1e-9 and y < floor
        d = math.asin(min(w/2/r, 1.)) if r >= r_in - 1e-9 else d_in  # inside the groove's end: plain columns
        offs = [-d, -d, 0., d, d]
        row = []
        for j, kind in enumerate(kinds):
            a = g + offs[j] if j < 5 else base[j-5]
            yy = max(y, floor) if (grooved and kind != 'edge_s' and kind != 'base') else y
            row.append(len(pts))
            pts.append((r*math.cos(a), yy, r*math.sin(a)))
            deep.append(yy != y)
        ring_rows.append(row)
        if abs(r - r_in) < 1e-9 and k + 1 < len(rings):  # the groove's inner end wall: the same ring, floored
            row = []
            for j, kind in enumerate(kinds):
                a = g + offs[j] if j < 5 else base[j-5]
                yy = max(y, floor) if kind in ('edge_f', 'mid_f') else y
                row.append(len(pts))
                pts.append((r*math.cos(a), yy, r*math.sin(a)))
                deep.append(yy != y)
            ring_rows.append(row)
    front_c, back_c = len(pts), len(pts)+1
    pts += [(0., profile[0, 1], 0.), (0., profile[-1, 1], 0.)]
    deep += [False, False]
    pts = np.asarray(pts)
    n = len(kinds)
    tris = []
    first = ring_rows[0]
    for j in range(n):
        tris.append((front_c, first[(j+1) % n], first[j]))
    for a, b in zip(ring_rows, ring_rows[1:]):
        for j in range(n):
            j2 = (j+1) % n
            tris += [(a[j], a[j2], b[j2]), (a[j], b[j2], b[j])]
    last = ring_rows[-1]
    for j in range(n):
        tris.append((back_c, last[j], last[(j+1) % n]))
    tris = np.asarray(tris)
    area = np.linalg.norm(np.cross(pts[tris[:, 1]]-pts[tris[:, 0]], pts[tris[:, 2]]-pts[tris[:, 0]]), axis=1)/2
    tris = tris[area > 1e-12]
    # outward: the front face's normals point to -y
    nrm = np.cross(pts[tris[:, 1]]-pts[tris[:, 0]], pts[tris[:, 2]]-pts[tris[:, 0]])
    vol = np.einsum('ij,ij->i', pts[tris[:, 0]], nrm).sum()/6
    if vol < 0:
        tris = tris[:, ::-1]
    groove_faces = np.flatnonzero(np.asarray(deep)[tris].any(axis=1))  # the groove's walls and floor
    return pts, tris, groove_faces, {'groove_inner_radius_m': r_in, 'groove_floor_y_m': floor, 'face_y_m': y_face,
                       'columns': n, 'rings': len(ring_rows), 'enclosed_volume_m3': abs(vol)}


def crease_normals(pts, tris, crease_deg=35.):
    """Face-varying normals, smoothed across edges flatter than crease_deg."""
    fn = np.cross(pts[tris[:, 1]]-pts[tris[:, 0]], pts[tris[:, 2]]-pts[tris[:, 0]])
    fa = np.linalg.norm(fn, axis=1, keepdims=True)
    fu = fn/np.maximum(fa, 1e-20)
    by_vertex = [[] for _ in range(len(pts))]
    for f, tri in enumerate(tris):
        for v in tri:
            by_vertex[v].append(f)
    cos = math.cos(math.radians(crease_deg))
    out = np.zeros((len(tris), 3, 3))
    for f, tri in enumerate(tris):
        for k, v in enumerate(tri):
            fs = [g for g in by_vertex[v] if fu[g] @ fu[f] > cos]
            s = (fn[fs]).sum(0)
            out[f, k] = s/np.linalg.norm(s)
    return out.reshape(-1, 3)


def groove_material(stage):
    path = '/microwave/Looks/knob_groove'
    if stage.GetPrimAtPath(path):
        return UsdShade.Material(stage.GetPrimAtPath(path))
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path+'/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*GROOVE['shade']))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(0.6)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return material


def knob_body(stage, key, spec, c, profile, material, physics_material):
    path = f'/microwave/{key}_knob'
    origin = np.array([c[0], PANEL_Y, c[2]])
    xf = UsdGeom.Xform.Define(stage, path)
    xf.AddTranslateOp().Set(Gf.Vec3d(*origin))
    UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
    r_out, y0, y1 = profile[:, 0].max(), profile[0, 1], profile[-1, 1]
    m, h = spec['mass_kg'], abs(y1 - y0)
    mass = UsdPhysics.MassAPI.Apply(xf.GetPrim())
    mass.CreateMassAttr(m)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(0., float((y0+y1)/2), 0.))
    i_axis, i_trans = m*r_out**2/2, m*(3*r_out**2+h**2)/12
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(i_trans, i_axis, i_trans))
    pts, tris, groove_faces, info = revolve_with_groove(profile, spec['pointer_deg'], GROOVE)
    info['groove_triangles'] = len(groove_faces)
    mesh = UsdGeom.Mesh.Define(stage, path+'/visual/knob')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray([3]*len(tris)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray(tris.reshape(-1).tolist()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(crease_normals(pts, tris).astype(np.float32)))
    mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
    mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*pts.min(0)), Gf.Vec3f(*pts.max(0))]))
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    subset = UsdGeom.Subset.CreateGeomSubset(mesh, 'groove', UsdGeom.Tokens.face, Vt.IntArray(groove_faces.tolist()),
                                             UsdShade.Tokens.materialBind)
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(groove_material(stage))
    # collider: the knob's proud part, 1 mm clear of the cabinet's control-section box (front y = -0.154)
    y_back = -0.154 - 0.001 - PANEL_Y
    col = UsdGeom.Cylinder.Define(stage, path+'/collision/knob')
    col.CreateAxisAttr('Y'); col.CreateRadiusAttr(float(r_out)); col.CreateHeightAttr(float(y_back - y0))
    col.AddTranslateOp().Set(Gf.Vec3d(0., (y0 + y_back)/2, 0.))
    col.CreatePurposeAttr(UsdGeom.Tokens.guide); col.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    UsdPhysics.CollisionAPI.Apply(col.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(col.GetPrim()).Bind(physics_material, UsdShade.Tokens.fallbackStrength, 'physics')
    return origin, {'origin_m': origin.round(5).tolist(), 'mesh': {'points': len(pts), 'triangles': len(tris), **info},
                    'collider': {'radius_m': float(r_out), 'y_m': [float(y0), float(y_back)]},
                    'mass_kg': m, 'inertia_axis_kg_m2': i_axis}


def joint(stage, key, spec, origin, limits_deg):
    j = UsdPhysics.RevoluteJoint.Define(stage, f'/microwave/{key}_knob_joint')
    j.CreateBody0Rel().SetTargets(['/microwave/cabinet'])
    j.CreateBody1Rel().SetTargets([f'/microwave/{key}_knob'])
    j.CreateAxisAttr('Y')  # +angle: clockwise seen from the front
    j.CreateLocalPos0Attr(Gf.Vec3f(*origin)); j.CreateLocalPos1Attr(Gf.Vec3f(0.))
    j.CreateLowerLimitAttr(limits_deg[0]); j.CreateUpperLimitAttr(limits_deg[1])
    drive = UsdPhysics.DriveAPI.Apply(j.GetPrim(), 'angular')
    drive.CreateStiffnessAttr(0.)
    drive.CreateDampingAttr(spec['damping_nm_s_per_rad']*math.pi/180)  # USD angular drive gains are per degree
    p = j.GetPrim()
    p.CreateAttribute('newton:armature', Sdf.ValueTypeNames.Float).Set(spec['armature'])
    p.CreateAttribute('newton:friction', Sdf.ValueTypeNames.Float).Set(spec['friction_nm'])
    # Hard stops and dry friction that hold against a finger. Newton's force-space limit gains become a MuJoCo time
    # constant far below 2 dt for an 8 g knob (clamped by refsafe, damping ratio ~6) and the default impedance 0.95
    # passes 5 % of the push through: 0.15 N m drove the power knob 140 deg past Max (probe 2026-12-08). Raw MuJoCo
    # values instead: the shortest safe time constant at the runtime's 5 ms step, critically damped, impedance 0.9999.
    for kind in ('limit', 'friction'):
        p.CreateAttribute(f'mjc:solref{kind}', Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(*SOLREF))
        p.CreateAttribute(f'mjc:solimp{kind}', Sdf.ValueTypeNames.FloatArray).Set(Vt.FloatArray(SOLIMP))


def main():
    source = Usd.Stage.Open(str(VISUAL))
    pc, tc = centre(source, f"/Microwave/{KNOBS['power']['package']}"), centre(source, f"/Microwave/{KNOBS['timer']['package']}")
    power_marks = []
    for label, prims in POWER_MARKS:
        power_marks.append({'label': label, 'clockwise_deg': [round(clockwise_deg(pc, centre(source, '/Microwave/'+p)), 2)
                                                              for p in prims]})
    dots = [m['clockwise_deg'][0] for m in power_marks]
    stops = [(s - dots[0]) % 360. for s in dots]  # clockwise from Min
    pitch = stops[-1]/(len(stops)-1)
    if any(abs(s - k*pitch) > 1.5 for k, s in enumerate(stops)) or abs(dots[0] - 270.) > 1.5:
        raise ValueError(f'Power marks not evenly spaced from 9 o\'clock: {power_marks}')
    timer_marks = [{'minutes': n, 'clockwise_deg': round(clockwise_deg(tc, centre(source, f'/Microwave/Printed_{n}')), 2)}
                   for n in TIMER_NUMERALS]
    scale_deg = [(m['clockwise_deg'] - timer_marks[0]['clockwise_deg']) % 360. for m in timer_marks]
    if any(b <= a for a, b in zip(scale_deg, scale_deg[1:])):
        raise ValueError(f'Timer numerals not clockwise in order: {timer_marks}')

    stage = Usd.Stage.CreateNew(str(OUT))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/microwave'); stage.SetDefaultPrim(root.GetPrim())
    root.GetPrim().GetReferences().AddReference(os.path.relpath(BASE, ASSET_DIR), '/microwave')
    for spec in KNOBS.values():  # the welded package knobs
        stage.OverridePrim(f"/microwave/cabinet/visual/{spec['package']}").SetActive(False)
    material = UsdShade.Material(stage.GetPrimAtPath(ABS))
    physics_material = UsdShade.Material(stage.GetPrimAtPath('/microwave/PhysicsMaterial'))
    if not material or not physics_material:
        raise ValueError('Base asset materials not found')
    report = {'base_usd': str(BASE.relative_to(REPO)), 'visual_layer': str(VISUAL.relative_to(REPO)), 'groove': GROOVE,
              'power_marks': power_marks, 'power_pitch_deg': pitch, 'timer_marks': timer_marks,
              'timer_scale_deg': [round(s, 2) for s in scale_deg], 'knobs': {}}
    for key, c, limits in (('power', pc, (0., (len(stops)-1)*pitch)), ('timer', tc, (0., scale_deg[-1]))):
        spec = KNOBS[key]
        profile, _ = knob_profile(source, spec['package'])
        origin, info = knob_body(stage, key, spec, c, profile, material, physics_material)
        joint(stage, key, spec, origin, limits)
        report['knobs'][key] = {**info, 'limits_deg': list(limits), **{k: v for k, v in spec.items() if k != 'package'},
                                'package_prim': spec['package'],
                                'profile_m': np.round(profile, 5).tolist()}
    glass = stage.GetPrimAtPath('/microwave/' + DOOR_GLASS['shader'])
    if not glass:
        raise ValueError(f"door glass shader not found: {DOOR_GLASS['shader']}")
    for name, value in DOOR_GLASS.items():
        if name != 'shader':
            glass.GetAttribute(name).Set(value)
    report['door_glass'] = DOOR_GLASS
    # the lamp: an emissive liner inside the cavity (no light prim)
    (x0, x1), (y0, y1), (z0, z1) = (np.asarray(LAMP['cavity_m'][k]) + (LAMP['inset_m'], -LAMP['inset_m']) for k in 'xyz')
    quads = [  # inward-facing: floor, left, right, ceiling, back (the door side open)
        [(x0, y1, z0), (x0, y0, z0), (x1, y0, z0), (x1, y1, z0)],
        [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
        [(x1, y1, z0), (x1, y0, z0), (x1, y0, z1), (x1, y1, z1)],
        [(x0, y0, z1), (x0, y1, z1), (x1, y1, z1), (x1, y0, z1)],
        [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)]]
    liner = UsdGeom.Mesh.Define(stage, LAMP['liner'])
    liner.CreatePointsAttr([Gf.Vec3f(*v) for q in quads for v in q])
    liner.CreateFaceVertexCountsAttr([4]*len(quads))
    liner.CreateFaceVertexIndicesAttr(list(range(4*len(quads))))
    liner.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    liner.CreateDoubleSidedAttr(True)
    corners = np.array([v for q in quads for v in q])
    liner.CreateExtentAttr([Gf.Vec3f(*corners.min(0)), Gf.Vec3f(*corners.max(0))])
    normals = [np.cross(np.subtract(q[1], q[0]), np.subtract(q[2], q[1])) for q in quads]
    liner.CreateNormalsAttr([Gf.Vec3f(*(n/np.linalg.norm(n))) for n in normals])
    liner.SetNormalsInterpolation(UsdGeom.Tokens.uniform)
    glow = UsdShade.Material.Define(stage, LAMP['material'])
    # OmniPBR (built into OVRTX, as the package's OmniGlass): its emission is seen directly on the frame. A
    # UsdPreviewSurface emissiveColor lit the surroundings but the liner itself stayed dark (2026-12-09).
    shader = UsdShade.Shader.Define(stage, LAMP['material'] + '/surface')
    shader.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'), 'mdl')
    shader.SetSourceAssetSubIdentifier('OmniPBR', 'mdl')
    shader.CreateInput('diffuse_color_constant', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*LAMP['off_colour']))
    shader.CreateInput('reflection_roughness_constant', Sdf.ValueTypeNames.Float).Set(0.6)
    shader.CreateInput('enable_emission', Sdf.ValueTypeNames.Bool).Set(True)
    shader.CreateInput('emissive_color', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*LAMP['on_emission']))
    shader.CreateInput('emissive_intensity', Sdf.ValueTypeNames.Float).Set(0.)  # off
    glow.CreateSurfaceOutput('mdl').ConnectToSource(shader.ConnectableAPI(), 'out')
    UsdShade.MaterialBindingAPI.Apply(liner.GetPrim()).Bind(glow)
    # the switching rule, read by rendering/episode_render.author_state_lamps from the recorded body poses
    lamp = shader.GetPrim()
    rule = LAMP['on_when']
    lamp.CreateAttribute('hb:lamp:attribute', Sdf.ValueTypeNames.String).Set('inputs:emissive_intensity')
    lamp.CreateAttribute('hb:lamp:onValue', Sdf.ValueTypeNames.Float).Set(float(LAMP['on_intensity']))
    for name, kind, value in (('switchBody', Sdf.ValueTypeNames.String, rule['body']), ('switchAxis', Sdf.ValueTypeNames.String, 'Y'),
                              ('switchOnAboveDeg', Sdf.ValueTypeNames.Float, rule['above_deg']),
                              ('interlockBody', Sdf.ValueTypeNames.String, 'door'), ('interlockAxis', Sdf.ValueTypeNames.String, 'Z'),
                              ('interlockClosedAboveDeg', Sdf.ValueTypeNames.Float, rule['door_closed_above_deg'])):
        lamp.CreateAttribute(f'hb:lamp:{name}', kind).Set(value)
    report['lamp'] = LAMP
    stage.GetRootLayer().Save()
    (ASSET_DIR/'build_report.json').write_text(json.dumps(report, indent=1)+'\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'knobs'}))
    for key, v in report['knobs'].items():
        print(key, {k: v[k] for k in ('origin_m', 'limits_deg', 'mesh', 'collider')})


if __name__ == '__main__':
    main()
