"""Build the lamp cord and power strip beside the bulb socket in Ceramic Studio (owner request 2026-11-01).

Project-authored procedural geometry that makes the bulb task read as a real lamp: a braided fabric cord leaves the
pull-chain socket's flange, lies on the tabletop and ends in a two-pin plug standing in the first outlet of a white
four-outlet power strip (Chinese five-hole outlets: a two-pin and a three-pin opening each, a rocker switch with a red
indicator). The strip's own white cord runs to the table's south edge, drapes over it and lies on the floor.

The asset origin is the bulb socket origin (base bottom centre on the tabletop) and it is placed at the socket's pose,
so the cord starts at the flange wherever the socket stands. The table edge and the floor are baked in from the
registered layout (``TABLE_EDGE_Y_M``, ``FLOOR_Z_M`` in this frame) and checked by the framework contract test.

Varied socket placements (bulb data collection, owner decision 2026-11-01) use a parametric variant for another
distance from the socket to the table's south edge: ``derived_usd(table_edge_y_m)`` builds it once into
``cache/derived/ceramic_studio_power_strip_001/`` (binary USD plus a receipt naming the builder hash) and a layout
references it through the fixed object's ``adapter_usd``. A socket closer to the edge than the registered one moves the
strip north (``strip_centre_for_edge``) so the strip stays on the tabletop and its cord runs south to the edge. A
scaled socket (bulb handover task, 2026-11-02) passes its flange radius (``flange_radius_m``, the scaled socket's
``outer_radius_m``) so the lamp cord still starts at the flange. At the registered edge and flange the variant
reproduces the registered geometry.

Run explicitly with the simulator Python; task startup only loads the written USD:

    .venv_sim/bin/python assets/objects/project/ceramic_studio_power_strip_001/build_usd.py
    .venv_sim/bin/python assets/objects/project/ceramic_studio_power_strip_001/build_usd.py --derived-edge-y -0.25

* Visual: rounded boxes and swept tubes with exact normals, UsdPreviewSurface plus native OmniPBR materials, built
  with the green rack builder's mesh and material helpers (``ceramic_studio_green_rack_001/build_usd.py``).
* Collision: one convex box for the strip and one for the plug (invisible guide meshes). The cords are visual only:
  they lie flat on the table or hang outside it, away from the robot's reach.
* One fixed rigid body (``add_fixed_objects``); its mass and inertia are placeholders.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent
ROOT = ASSET_DIR.parents[3]
OUTPUT = ASSET_DIR / 'ceramic_studio_power_strip.usda'
ROOT_PRIM = '/PowerStrip'
RACK_BUILDER = ROOT / 'assets/objects/project/ceramic_studio_green_rack_001/build_usd.py'
DERIVED_DIR = ROOT / 'cache/derived/ceramic_studio_power_strip_001'

# Socket flange: radius 0.0419 m, 0-0.011 m high.
FLANGE_RADIUS_M = .0419
CORD_EXIT_HEIGHT_M = .005
# Registered layout in this frame: socket at (-1.44, -0.10, 1.18); table south edge at world y -0.402, floor z 0.
TABLE_EDGE_Y_M = -.302
TABLETOP_THICKNESS_M = .045
FLOOR_Z_M = -1.18
# Power strip: long axis +X, outlets on the top face, cord out of the +X end.
STRIP_SIZE_M = (.30, .06, .036)
STRIP_CENTRE_XY_M = (.24, -.17)
# The strip cord needs this much tabletop south of the strip centre before it reaches the edge.
STRIP_EDGE_CLEARANCE_M = .12
# Registered lamp cord S-curve between the flange exit and the strip's north side (strip centre y -0.17).
LAMP_CORD_MID_XY_M = ((.058, -.062), (.078, -.098))
OUTLET_PITCH_M = .066
OUTLET_COUNT = 4
PLUG_SIZE_M = (.026, .015, .032)
LAMP_CORD_RADIUS_M = .003
STRIP_CORD_RADIUS_M = .0035

WHITE_ABS = dict(color=(.80, .80, .78), roughness=.38)
FACE_GREY = dict(color=(.70, .70, .69), roughness=.45)
SLOT_BLACK = dict(color=(.02, .02, .02), roughness=.7)
SWITCH_RED = dict(color=(.55, .04, .03), roughness=.3)
FABRIC_CORD = dict(color=(.045, .035, .028), roughness=.78)
BLACK_RUBBER = dict(color=(.015, .015, .015), roughness=.55)
WHITE_CABLE = dict(color=(.83, .83, .82), roughness=.42)

MASS_KG = .45
CENTER_OF_MASS_M = (.24, -.17, .018)
DIAGONAL_INERTIA_KG_M2 = (.0002, .0035, .0036)
FRICTION = .5


def helpers():
    """The green rack builder's mesh/material helpers, with this asset's root prim."""
    spec = importlib.util.spec_from_file_location('green_rack_builder', RACK_BUILDER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT_PRIM = ROOT_PRIM
    return module


def catmull_rom(points, samples_per_segment=12) -> np.ndarray:
    """Centripetal-free uniform Catmull-Rom polyline through ``points`` (end points repeated)."""
    p = np.asarray(points, float)
    p = np.vstack([p[0], p, p[-1]])
    out = []
    for i in range(1, len(p) - 2):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        for t in np.linspace(0., 1., samples_per_segment, endpoint=False):
            t2, t3 = t * t, t * t * t
            out.append(.5 * ((2. * p1) + (-p0 + p2) * t + (2. * p0 - 5. * p1 + 4. * p2 - p3) * t2
                             + (-p0 + 3. * p1 - 3. * p2 + p3) * t3))
    out.append(p[-2])
    return np.asarray(out)


def tube(path, radius, sides=14, caps=True) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Swept circular tube along a polyline with parallel-transport frames; smooth normals, flat end caps."""
    path = np.asarray(path, float)
    tangents = np.gradient(path, axis=0)
    tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1e-12)
    seed = np.array([0., 0., 1.]) if abs(tangents[0][2]) < .9 else np.array([1., 0., 0.])
    normal = np.cross(np.cross(tangents[0], seed), tangents[0])
    normal /= np.linalg.norm(normal)
    angles = np.linspace(0., 2. * np.pi, sides, endpoint=False)
    points, normals = [], []
    for k, t in enumerate(tangents):
        if k:
            normal = normal - (normal @ t) * t
            normal /= np.linalg.norm(normal)
        binormal = np.cross(t, normal)
        ring = np.outer(np.cos(angles), normal) + np.outer(np.sin(angles), binormal)
        points.append(path[k] + radius * ring)
        normals.append(ring)
    points, normals = np.vstack(points), np.vstack(normals)
    faces = []
    for k in range(len(path) - 1):
        a, b = k * sides, (k + 1) * sides
        for j in range(sides):
            jn = (j + 1) % sides
            # Ring order runs from the normal toward t x normal, so these windings face outward.
            faces += [(a + j, b + jn, b + j), (a + j, a + jn, b + jn)]
    if caps:
        rings = points.copy()
        for end, sign in ((0, -1.), (len(path) - 1, 1.)):
            centre = len(points)
            points = np.vstack([points, path[end], rings[end * sides:(end + 1) * sides]])
            normals = np.vstack([normals, np.tile(sign * tangents[end], (sides + 1, 1))])
            for j in range(sides):
                jn = (j + 1) % sides
                ring = (centre + 1 + j, centre + 1 + jn)
                faces.append((centre, *ring) if sign > 0 else (centre, ring[1], ring[0]))
    return points, normals, np.asarray(faces, np.int32)


def strip_centre_for_edge(table_edge_y_m: float = TABLE_EDGE_Y_M) -> tuple[float, float]:
    """Strip centre in the socket frame: the registered centre, moved north when the south edge is closer."""
    return STRIP_CENTRE_XY_M[0], max(STRIP_CENTRE_XY_M[1], float(table_edge_y_m) + STRIP_EDGE_CLEARANCE_M)


def _cord_exit(plug_x: float, sy: float, flange_radius_m: float = FLANGE_RADIUS_M) -> tuple[np.ndarray, np.ndarray]:
    exit_dir = np.array([plug_x, sy]) / np.linalg.norm([plug_x, sy])
    exit_xy = (float(flange_radius_m) - .002) * exit_dir
    return exit_xy, exit_dir


def lamp_cord_path(strip_centre_xy=STRIP_CENTRE_XY_M, flange_radius_m: float = FLANGE_RADIUS_M) -> np.ndarray:
    """Flange exit toward the plug, flat on the table, up beside the strip's north face and into the plug top."""
    sx, sy = strip_centre_xy
    plug_x = sx - STRIP_SIZE_M[0] / 2. + OUTLET_PITCH_M * .75
    north = sy + STRIP_SIZE_M[1] / 2.
    top = STRIP_SIZE_M[2] + PLUG_SIZE_M[2]
    exit_xy, exit_dir = _cord_exit(plug_x, sy, flange_radius_m)
    exit_height = CORD_EXIT_HEIGHT_M * float(flange_radius_m) / FLANGE_RADIUS_M
    r = LAMP_CORD_RADIUS_M
    # The S-curve keeps the registered shape and follows a moved strip: each middle point shifts by the blend of
    # the exit and strip-side end point shifts (identical to the registered points at the registered strip centre).
    registered_exit, registered_dir = _cord_exit(plug_x, STRIP_CENTRE_XY_M[1])
    start_shift = (exit_xy + .018 * exit_dir) - (registered_exit + .018 * registered_dir)
    end_shift = np.array([0., sy - STRIP_CENTRE_XY_M[1]])
    middle = [np.asarray(point) + (1. - t) * start_shift + t * end_shift
              for point, t in zip(LAMP_CORD_MID_XY_M, (1. / 3., 2. / 3.))]
    control = [
        (*exit_xy, exit_height),
        (*(exit_xy + .018 * exit_dir), r + .0005),
        (*middle[0], r), (*middle[1], r), (.094, north + .030, r), (plug_x - .006, north + .024, r),
        (plug_x - .002, north + .013, .010), (plug_x, north + .004, .040), (plug_x, north - .010, top + .006),
        (plug_x, sy + .003, top + .006), (plug_x, sy, top - .005),
    ]
    path = catmull_rom(control, 10)
    path[2:, 2] = np.maximum(path[2:, 2], r)  # rests on the tabletop, never sinks into it
    return path


def strip_cord_path(strip_centre_xy=STRIP_CENTRE_XY_M, table_edge_y_m: float = TABLE_EDGE_Y_M) -> np.ndarray:
    """Out of the strip's +X end, across the table to the south edge, over it, down to the floor and along it."""
    sx, sy = strip_centre_xy
    end_x = sx + STRIP_SIZE_M[0] / 2.
    r = STRIP_CORD_RADIUS_M
    edge = float(table_edge_y_m)
    x_drop = end_x + .085
    control = [
        (end_x - .004, sy, STRIP_SIZE_M[2] * .45), (end_x + .02, sy, .010), (end_x + .05, sy - .012, r),
        (x_drop - .01, sy - .06, r), (x_drop, edge + .03, r), (x_drop, edge - .002, r - .0005),
        (x_drop, edge - r - .006, -.012), (x_drop, edge - r - .004, -TABLETOP_THICKNESS_M - .02),
        (x_drop, edge - r - .004, -.40), (x_drop + .004, edge - r - .006, -.80),
        (x_drop + .008, edge - r - .01, FLOOR_Z_M + .07), (x_drop + .012, edge - .05, FLOOR_Z_M + r + .002),
        (x_drop + .03, edge - .14, FLOOR_Z_M + r), (x_drop + .07, edge - .26, FLOOR_Z_M + r),
    ]
    path = catmull_rom(control, 10)
    on_table = path[:, 1] > edge
    path[on_table, 2] = np.maximum(path[on_table, 2], r)
    path[:, 2] = np.maximum(path[:, 2], FLOOR_Z_M + r)
    return path


def build(output: Path = OUTPUT, table_edge_y_m: float = TABLE_EDGE_Y_M, flange_radius_m: float = FLANGE_RADIUS_M) -> dict:
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade
    h = helpers()
    strip_centre = strip_centre_for_edge(table_edge_y_m)
    near = np.array([strip_centre[0] - STRIP_SIZE_M[0] / 2., min(0., strip_centre[1] + STRIP_SIZE_M[1] / 2.)])
    if np.linalg.norm(near) < .10:
        # The hand wraps the bulb from the robot's side; keep the strip 10 cm from the socket axis (handoff section 15).
        raise ValueError(f'The table edge {table_edge_y_m} m leaves no room for the strip beside the socket')
    center_of_mass = (strip_centre[0], strip_centre[1], CENTER_OF_MASS_M[2])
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
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*center_of_mass))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*DIAGONAL_INERTIA_KG_M2))
    m = {name: h.define_material(stage, name, spec) for name, spec in (
        ('white_abs', WHITE_ABS), ('face_grey', FACE_GREY), ('slot_black', SLOT_BLACK), ('switch_red', SWITCH_RED),
        ('fabric_cord', FABRIC_CORD), ('black_rubber', BLACK_RUBBER), ('white_cable', WHITE_CABLE))}
    plastic = UsdShade.Material.Define(stage, f'{ROOT_PRIM}/physics_materials/abs_plastic')
    api = UsdPhysics.MaterialAPI.Apply(plastic.GetPrim())
    api.CreateStaticFrictionAttr(FRICTION)
    api.CreateDynamicFrictionAttr(FRICTION)
    api.CreateRestitutionAttr(0.)
    UsdGeom.Xform.Define(stage, f'{ROOT_PRIM}/visual')
    sx, sy = strip_centre
    length, width, height = STRIP_SIZE_M
    h.box_part(stage, f'{ROOT_PRIM}/visual/strip/body', STRIP_SIZE_M, (sx, sy, height / 2.), m['white_abs'], radius=.007)
    x0 = sx - length / 2. + OUTLET_PITCH_M * .75
    outlets = []
    for k in range(OUTLET_COUNT):
        x = x0 + k * OUTLET_PITCH_M
        face = (.050, .044, .0012)
        h.box_part(stage, f'{ROOT_PRIM}/visual/strip/outlet_{k}/face', face, (x, sy, height + face[2] / 2. - .0003),
                   m['face_grey'], radius=.0005)
        z = height + .0006
        slots = [((-.009, .010), (.0016, .0062, .0012)), ((.009, .010), (.0016, .0062, .0012))]  # two-pin
        three = [((0., -.004), (.0016, .0066, .0012))]
        for sign in (-1., 1.):
            three.append(((sign * .0068, -.0128), (.0016, .0066, .0012)))
        for j, ((dx, dy), size) in enumerate(slots + three):
            rotation = None
            if j >= 3:
                angle = np.radians(32. if dx > 0 else -32.)
                rotation = np.array([[np.cos(angle), -np.sin(angle), 0.], [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
            h.box_part(stage, f'{ROOT_PRIM}/visual/strip/outlet_{k}/slot_{j}', size, (x + dx, sy + dy, z),
                       m['slot_black'], rotation=rotation, radius=.0004)
        outlets.append(dict(index=k, centre_m=[float(x), float(sy), float(height)]))
    switch_x = sx + length / 2. - .024
    h.box_part(stage, f'{ROOT_PRIM}/visual/strip/switch', (.018, .026, .006), (switch_x, sy, height + .002),
               m['switch_red'], radius=.002)
    plug_x = x0
    plug_centre = (plug_x, sy, height + PLUG_SIZE_M[2] / 2.)
    h.box_part(stage, f'{ROOT_PRIM}/visual/plug/body', PLUG_SIZE_M, plug_centre, m['black_rubber'], radius=.004)
    h.box_part(stage, f'{ROOT_PRIM}/visual/plug/grip', (PLUG_SIZE_M[0] + .002, PLUG_SIZE_M[1] + .002, .004),
               (plug_x, sy, height + PLUG_SIZE_M[2] * .55), m['black_rubber'], radius=.0015)
    lamp_path = lamp_cord_path(strip_centre, flange_radius_m)
    points, normals, faces = tube(lamp_path, LAMP_CORD_RADIUS_M)
    h.visual_mesh(stage, f'{ROOT_PRIM}/visual/lamp_cord', points, normals, faces, m['fabric_cord'])
    exit_dir = np.r_[lamp_path[1][:2] - lamp_path[0][:2], 0.]
    exit_dir /= np.linalg.norm(exit_dir)
    bush = np.array([lamp_path[0] - .004 * exit_dir, lamp_path[0] + .006 * exit_dir])
    points, normals, faces = tube(bush, LAMP_CORD_RADIUS_M + .0013, sides=16)
    h.visual_mesh(stage, f'{ROOT_PRIM}/visual/lamp_cord_bushing', points, normals, faces, m['black_rubber'])
    strip_path = strip_cord_path(strip_centre, table_edge_y_m)
    points, normals, faces = tube(strip_path, STRIP_CORD_RADIUS_M)
    h.visual_mesh(stage, f'{ROOT_PRIM}/visual/strip_cord', points, normals, faces, m['white_cable'])
    colliders = [
        h.collider(stage, f'{ROOT_PRIM}/collision/strip', STRIP_SIZE_M, (sx, sy, height / 2.), plastic),
        h.collider(stage, f'{ROOT_PRIM}/collision/plug', PLUG_SIZE_M, plug_centre, plastic),
    ]
    stage.GetRootLayer().Save()
    return dict(output=h.fingerprint(output), colliders=colliders, outlets=outlets, fixed=True, friction=FRICTION,
                mass_kg=MASS_KG, center_of_mass_m=list(center_of_mass),
                diagonal_inertia_kg_m2=list(DIAGONAL_INERTIA_KG_M2),
                geometry=dict(strip_size_m=list(STRIP_SIZE_M), strip_centre_xy_m=list(strip_centre),
                              plug_centre_m=[float(v) for v in plug_centre], lamp_cord_radius_m=LAMP_CORD_RADIUS_M,
                              strip_cord_radius_m=STRIP_CORD_RADIUS_M,
                              lamp_cord_start_m=lamp_path[0].round(4).tolist(),
                              lamp_cord_end_m=lamp_path[-1].round(4).tolist(),
                              lamp_cord_length_m=float(np.linalg.norm(np.diff(lamp_path, axis=0), axis=1).sum()),
                              strip_cord_length_m=float(np.linalg.norm(np.diff(strip_path, axis=0), axis=1).sum()),
                              strip_cord_lowest_m=float(strip_path[:, 2].min() - STRIP_CORD_RADIUS_M),
                              strip_cord_edge_y_m=float(strip_path[:, 1].min()),
                              table_edge_y_m=float(table_edge_y_m), floor_z_m=FLOOR_Z_M,
                              flange_radius_m=float(flange_radius_m)),
                frame='origin at the bulb socket origin (base bottom centre on the tabletop); +Z up')


def derived_usd(table_edge_y_m: float, flange_radius_m: float = FLANGE_RADIUS_M) -> Path:
    """The parametric variant for a socket ``table_edge_y_m`` (socket frame, rounded to 1 mm) north of the table's
    south edge and a socket flange of ``flange_radius_m`` (rounded to 0.1 mm), built once into the derived cache; the
    key includes the builder and helper hashes."""
    edge = round(float(table_edge_y_m), 3)
    flange = round(float(flange_radius_m), 4)
    sources = hashlib.sha256(Path(__file__).read_bytes() + RACK_BUILDER.read_bytes()).hexdigest()[:12]
    flange_key = '' if flange == round(FLANGE_RADIUS_M, 4) else f'_flange_{round(10000. * flange):04d}'
    output = DERIVED_DIR / f'edge_{round(-1000. * edge):04d}mm{flange_key}_{sources}.usdc'
    receipt = output.with_suffix('.json')
    if output.is_file() and receipt.is_file():
        return output
    temporary = output.with_name(f'{output.stem}.tmp.usdc')
    report = build(temporary, edge, flange)
    temporary.replace(output)
    h = helpers()
    receipt.write_text(json.dumps(dict(
        report, output=h.fingerprint(output), table_edge_y_m=edge, flange_radius_m=flange,
        builder=h.fingerprint(Path(__file__)),
        helpers=h.fingerprint(RACK_BUILDER), registered_asset='object:project:ceramic_studio_power_strip_001',
        derived='Parametric variant for a moved socket; reference it with the fixed object adapter_usd'),
        indent=2) + '\n')
    return output


def main() -> dict:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--derived-edge-y', type=float,
                        help='Build only the cached variant for this socket-frame table edge y (m) and print its path')
    args = parser.parse_args()
    if args.derived_edge_y is not None:
        path = derived_usd(args.derived_edge_y)
        return dict(derived=path.relative_to(ROOT).as_posix())
    h = helpers()
    report = dict(build(), builder=h.fingerprint(Path(__file__)), helpers=h.fingerprint(RACK_BUILDER),
                  runtime_generation=False, source='Project-authored procedural geometry; no third-party content',
                  collision_scope='Convex boxes for the strip and the plug; the cords are visual only')
    (ASSET_DIR / 'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    result = main()
    print(json.dumps({k: v for k, v in result.items() if k not in ('colliders', 'outlets')}, indent=2))
