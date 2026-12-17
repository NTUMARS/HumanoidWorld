"""build_washer.py: washer number 3 of the scanned laundry room as an articulated asset with a door that opens.

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a4/tools/scene/build_washer.py

The scan's washers are one static picture ("assets are not cut out yet", the HF task-scenes card). The cabinet of
washer 3 stays in that picture; its door is taken out of the scene's Gaussians and stands as a modelled door on a
hinge (a chrome ring and a dark glass bowl, meshes), and what the open door shows (the panel under the ring, the
gasket, the drum) is a mesh too; the drum's mesh faces inwards only. Writes

    assets/articulated/project/sharpa90_laundry_washer_001/sharpa90_laundry_washer_001.usda   bodies, colliders, hinge
    assets/articulated/project/sharpa90_laundry_washer_001/washer_visual.usdc                  the door and the inside
    assets/bundles/user/sharpa90_laundry_075/background.usdc                                   the room without the door

(Tried first. The door's own Gaussians on the hinge, as c6's door leaf is shown: seen from behind the
open door was a smear, the scan holds its front only, and the cut left dark fringes on the shut door. A two-sided
drum: lit, it showed through the cabinet's thinly scanned side as a bulge. A white liner inside the cabinet's walls
against that: lit, it shaded grey through the scan and the cabinet looked dirty; emitting its colour, the renderer
showed it black.)

and prints the pose the scene config places the asset at. The manifest (asset.json, with the hinge's joint behaviour)
and the index entries are written by hand beside them.

Measured in the scene's wall frame (tools/build_scene.py; from the Gaussians' front view, evaluation/runners/task_data/a4/README.md):
the door's centre at u DOOR_U, DOOR_Z above the floor; the white front panel at v PANEL_V; the chrome ring RING_R in
radius, standing 3.2 cm before the panel; the glass a bowl reaching 9 cm behind it; the cabinet 0.59 m wide on the
plinth's top BASE_Z. The cabinet's depth (0.56 m) and the drum (0.47 m across, 0.36 m deep, its mouth 0.31 m) are a
front loader's usual sizes: the scan does not show them.

Asset frame: origin at the cabinet's base, in the middle of its front panel; +x along the wall (u; the door's hinge
side, the left of a person facing the washer), +y out of the panel into the room, +z up. The door hangs on a vertical
hinge HINGE_X from the centre and opens by negative angles (c6's convention) to OPEN_DEG.

Colliders (primitives only, as every articulated asset of the project): the cabinet as a shell with a square mouth in
its front and the drum as a box inside it (its floor 7 cm under the mouth's edge: what is put in stays in); the door
as a hub against the panel and a wider flange before it. The handle (at the rim's rightmost
point): at 3 o'clock, over HANDLE_HALF_DEG to either side (0.25 m of rim: a hand's width and 7 cm to spare either
way), the flange's rim stands FLANGE_GAP_M clear of the panel,
the groove fingers go into behind the rim's edge; round the rest of the rim the space under the flange is filled
(boxes). The groove's depth is not in the scan: 35 mm, what a handle made for fingers needs (the INSPIRE finger is
22 mm thick at its first link, 13 mm at its second; at the 24 mm only fingertips entered, in a window
of 26 x 6 mm: evaluation/runners/task_data/a4/README.md, the pull study). The modelled ring shows the same shape, so that fingers
behind the rim are seen behind it.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_scene as scene  # noqa: E402

REPO = scene.REPO
ASSET = 'sharpa90_laundry_washer_001'
OUT = REPO/'assets/articulated/project'/ASSET
DOOR_U, DOOR_Z, PANEL_V, BASE_Z, RING_R = -.575, .64, -.975, .20, .235
WIDTH, DEPTH, HEIGHT, WALL = .59, .56, .84, .02
MOUTH, DRUM_R, DRUM_DEPTH, DRUM_FRONT = .155, .235, .36, .04   # the mouth's half side; the drum behind the panel
# the hinge's axis: beside the ring and a door's thickness before the panel, so that the open door clears the panel
# (on the panel's plane the hub ran into it past 90 deg and the door stood at -117 from a start at -100)
HINGE_X, HINGE_Y, OPEN_DEG = RING_R + .020, .030, -125.
HUB_R, HUB_M, FLANGE_M, FLANGE_GAP_M = .20, .035, .010, .035   # the door: hub against the panel, flange before it
# the handle: the groove under the flange open over this sector (clock deg from 12 towards the right edge), filled
# elsewhere by boxes of FILL_STEP_DEG
HANDLE_CLOCK_DEG, HANDLE_HALF_DEG, FILL_STEP_DEG = 90., 30., 10.
DOOR_KG, CABINET_KG = 2.5, 60.
# lit mesh whites that sit beside the scan's baked white without standing out (a mesh at .90 shows through the thin
# scan as bright patches)
PANEL_RGB, SCREEN_RGB, SCREEN_M = (.78, .82, .85), (.66, .71, .74), .012
HINGE_DAMPING, LIMIT_STIFFNESS, LIMIT_DAMPING = .6, 2000., 20.  # N m s/rad, N m/rad, N m s/rad
# the door's Gaussians, taken out of the room's picture: within GLASS_R of the centre everything from the bowl's depth
# to the ring's face; from there to CUT_R the ring and the panel under it (the ring's shadow is baked into that
# panel: with the door open it stood as a dark fringe round the mouth); the modelled panel ring takes its place
GLASS_R, CUT_R, BOWL_M, RING_FROM_M, FACE_M = .200, .262, .115, -.030, .065
RING_IN_R, RING_OUT_R, RING_PROUD_M, RING_BRIGHT, RING_MAX_SCALE_M = .178, .246, .008, .42, .02


def frame(deg):
    a = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg)), 0.])
    n = np.array([-a[1], a[0], 0.])
    origin = np.array([*scene.ORIGIN_XY, 0.]) + a*DOOR_U + n*PANEL_V + np.array([0., 0., BASE_Z])
    rot = np.stack([a, n, [0., 0., 1.]], 1)   # asset axes as columns: asset -> scene
    return origin, rot


def door_gaussians(g, deg):
    """The scan's Gaussians that are the door of washer 3 (a boolean array): the modelled door stands in their place."""
    u, v, _, _ = scene.wall_frame(g['scene'][:, :2], deg)
    r = np.hypot(u - DOOR_U, g['scene'][:, 2] - DOOR_Z)
    depth = v - PANEL_V
    return (g['opacity'] >= scene.MIN_OPACITY) & (depth < FACE_M) & (
        ((r < GLASS_R) & (depth > -BOWL_M)) | ((r >= GLASS_R) & (r < CUT_R) & (depth > RING_FROM_M)))


def _material(stage, path, colour, roughness, metallic):
    from pxr import Gf, Sdf, UsdShade
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, f'{path}/Surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(metallic)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    return material


def _mesh(stage, path, points, quads, colour, roughness, metallic, inside_only=False):
    """``inside_only``: single-sided, its faces towards the axis (the drum: seen through the mouth, not from outside
    through the cabinet's thinly scanned walls)."""
    from pxr import Gf, UsdGeom, UsdShade, Vt
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, p)) for p in points]))
    mesh.CreateFaceVertexCountsAttr([4]*len(quads))
    mesh.CreateFaceVertexIndicesAttr([int(i) for quad in quads for i in quad])
    mesh.CreateDoubleSidedAttr(not inside_only)
    mesh.CreateSubdivisionSchemeAttr('none')
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(_material(stage, f'{path}_material', colour, roughness,
                                                                      metallic))


def ring_mesh(stage, path, rings, colour, roughness, metallic, centre=(0., 0.), segments=96, inside_only=False,
              clock=None, caps=False):
    """A surface of revolution about the door's axis (the body's y through x ``centre[0]``, z ``centre[1]``):
    ``rings`` [(radius, y)]. ``clock`` (from, to: deg from 12 o'clock towards the right edge, as seen from the room):
    that sector only, with ``caps`` its two end sections closed (the profile's polygon)."""
    points, quads = [], []
    if clock is None:
        angles, closed = [2*math.pi*k/segments for k in range(segments)], True
    else:  # the clock angle c is at t = c + 90 deg: (cos t, sin t) = (-sin c, cos c) in the body's (x, z)
        count = max(2, int(round(segments*(clock[1] - clock[0])/360.)) + 1)
        angles, closed = [math.radians(90. + clock[0] + (clock[1] - clock[0])*k/(count - 1)) for k in range(count)], False
    n = len(angles)
    for radius, y in rings:
        for t in angles:
            points.append((centre[0] + radius*math.cos(t), y, centre[1] + radius*math.sin(t)))
    for j in range(len(rings) - 1):
        for k in range(n if closed else n - 1):
            k1 = (k + 1) % n
            quad = (j*n + k, j*n + k1, (j + 1)*n + k1, (j + 1)*n + k)
            quads.append(quad[::-1] if inside_only else quad)
    if caps and not closed:  # the profile as a fan of quads about its first point, at both ends
        for k in (0, n - 1):
            for j in range(1, len(rings) - 1):
                quads.append((k, j*n + k, (j + 1)*n + k, (j + 1)*n + k))
    _mesh(stage, path, points, quads, colour, roughness, metallic, inside_only)


def ring_gaussians(g, deg):
    """The scan's Gaussians that are the chrome ring's front (a boolean array): what stands RING_PROUD_M and more before
    the panel between RING_IN_R and RING_OUT_R of the door's centre. With --door scan_ring they are the ring's picture on
    the door body."""
    u, v, _, _ = scene.wall_frame(g['scene'][:, :2], deg)
    r = np.hypot(u - DOOR_U, g['scene'][:, 2] - DOOR_Z)
    depth = v - PANEL_V
    sys.path.insert(0, str(REPO/'evaluation/runners'))
    import gs_splat_to_usd as gs
    bright = np.clip(.5 + gs.SH_C0*g['sh'][:, 0, :], 0., 1.).mean(1)
    # only the ring's own bright, small Gaussians: the dark and the wide ones are the shadow and blur at its edges,
    # which stood as dark fringes on the door
    return ((g['opacity'] >= scene.MIN_OPACITY) & (r >= RING_IN_R) & (r < RING_OUT_R) & (depth > RING_PROUD_M)
            & (depth < FACE_M) & (bright >= RING_BRIGHT) & (g['scale'].max(1) <= RING_MAX_SCALE_M))


def door_splats(stage, g, select, deg) -> None:
    """``select`` of the scan's Gaussians as the door body's picture (as evaluation/runners/gs_splat_to_usd.write_usd writes a
    field: the Gaussians stay in the capture frame, the prim's transform takes them into the door body's frame)."""
    from pxr import Gf, Sdf, UsdGeom, Vt
    origin, rot = frame(deg)
    hinge = origin + rot @ np.array([HINGE_X, HINGE_Y, DOOR_Z - BASE_Z])
    world_to_door = np.eye(4)
    world_to_door[:3, :3] = rot.T
    world_to_door[:3, 3] = -rot.T @ hinge
    transform = world_to_door @ g['transform']
    prim = stage.DefinePrim('/washer_visual/Door/Splats', 'ParticleField3DGaussianSplat')
    pos, scale, quat, opacity, sh = (g[k][select].astype(np.float32) for k in ('pos', 'scale', 'quat', 'opacity', 'sh'))
    UsdGeom.Xformable(prim).AddTransformOp().Set(Gf.Matrix4d(*transform.T.reshape(-1).tolist()))
    prim.CreateAttribute('positions', Sdf.ValueTypeNames.Point3fArray).Set(Vt.Vec3fArray.FromNumpy(pos))
    prim.CreateAttribute('orientations', Sdf.ValueTypeNames.QuatfArray).Set(
        Vt.QuatfArray([Gf.Quatf(float(w), float(x), float(y), float(z)) for x, y, z, w in quat]))
    prim.CreateAttribute('scales', Sdf.ValueTypeNames.Float3Array).Set(Vt.Vec3fArray.FromNumpy(scale))
    prim.CreateAttribute('opacities', Sdf.ValueTypeNames.FloatArray).Set(Vt.FloatArray.FromNumpy(opacity))
    prim.CreateAttribute('radiance:sphericalHarmonicsCoefficients', Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(sh.reshape(-1, 3))))
    prim.CreateAttribute('radiance:sphericalHarmonicsDegree', Sdf.ValueTypeNames.Int,
                         variability=Sdf.VariabilityUniform).Set(int(round(math.sqrt(sh.shape[1]))) - 1)
    prim.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray([Gf.Vec3f(*pos.min(0).tolist()), Gf.Vec3f(*pos.max(0).tolist())]))


def write_visual(g=None, ring=None, deg=None) -> None:
    """``ring`` (with ``g`` and ``deg``): the scan's own ring on the door instead of the modelled one."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.CreateNew(str(OUT/'washer_visual.usdc'))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, '/washer_visual').GetPrim())
    cz = DOOR_Z - BASE_Z
    # the door, in the door body's frame (its origin on the hinge axis): y is the distance before the panel less HINGE_Y
    UsdGeom.Xform.Define(stage, '/washer_visual/Door')
    c, y = (-HINGE_X, 0.), (lambda before_panel: before_panel - HINGE_Y)
    front = FLANGE_GAP_M + FLANGE_M
    if ring is None:
        # the collider's shape. At the handle: the hub's wall up from the panel, the flange's back, its rim, its face
        handle = (HANDLE_CLOCK_DEG - HANDLE_HALF_DEG, HANDLE_CLOCK_DEG + HANDLE_HALF_DEG)
        ring_mesh(stage, '/washer_visual/Door/handle', [(HUB_R, y(.003)), (HUB_R, y(FLANGE_GAP_M)), (RING_R, y(FLANGE_GAP_M)),
                                                        (RING_R, y(front - .003)), (RING_R - .004, y(front)),
                                                        (.185, y(front)), (.168, y(front - .011))],
                  (.78, .79, .81), .22, 1., c, clock=handle)
        # round the rest: the rim's wall from the panel to its face; its end sections close the groove's two ends
        ring_mesh(stage, '/washer_visual/Door/ring', [(HUB_R, y(.003)), (RING_R, y(.003)), (RING_R, y(front - .003)),
                                                      (RING_R - .004, y(front)), (.185, y(front)), (.168, y(front - .011))],
                  (.78, .79, .81), .22, 1., c, clock=(handle[1], handle[0] + 360.), caps=True)
    else:   # the scan's ring; behind it a plain rim so that the door has an edge and a back
        door_splats(stage, g, ring, deg)
        ring_mesh(stage, '/washer_visual/Door/rim', [(RING_R, y(.003)), (RING_R, y(.020)), (.168, y(.020))],
                  (.70, .72, .74), .4, .3, c)
    ring_mesh(stage, '/washer_visual/Door/glass', [(.168, y(front - .011)), (.155, y(-.005)), (.125, y(-.055)), (.065, y(-.085)),
                                                   (.0005, y(-.092))], (.025, .035, .05), .06, 0., c)
    ring_mesh(stage, '/washer_visual/Door/back', [(HUB_R, y(.003)), (.185, y(.001)), (.160, y(-.004))],
              (.86, .87, .88), .5, 0., c)
    # the cabinet's inside, in the asset frame: the panel under the ring, the gasket, the drum, a white liner
    UsdGeom.Xform.Define(stage, '/washer_visual/Cabinet')
    c = (0., cz)
    ring_mesh(stage, '/washer_visual/Cabinet/panel', [(CUT_R + .012, -.003), (GLASS_R - .005, -.003)], PANEL_RGB, .5,
              0., c)
    ring_mesh(stage, '/washer_visual/Cabinet/gasket', [(GLASS_R - .005, -.003), (MOUTH + .02, -.012), (MOUTH, -DRUM_FRONT),
                                                      (DRUM_R, -DRUM_FRONT - .005)], (.30, .30, .32), .85, 0., c)
    ring_mesh(stage, '/washer_visual/Cabinet/drum', [(DRUM_R, -DRUM_FRONT - .005), (DRUM_R, -DRUM_FRONT - DRUM_DEPTH),
                                                    (.0005, -DRUM_FRONT - DRUM_DEPTH)], (.42, .43, .46), .4, .6, c,
              inside_only=True)
    # screens inside the cabinet's two sides and its top, SCREEN_M behind the scanned surface: the scan's walls are
    # thin, and without them the lit drum shows through as a bulge. Open planes, not a box (a closed liner's inside
    # is dark and showed through the front panel)
    x, y0, y1, z0, z1 = WIDTH/2 - SCREEN_M, -DEPTH + .03, -.03, .03, HEIGHT - SCREEN_M
    points = [(-x, y0, z0), (-x, y1, z0), (-x, y1, z1), (-x, y0, z1), (x, y0, z0), (x, y1, z0), (x, y1, z1), (x, y0, z1)]
    _mesh(stage, '/washer_visual/Cabinet/screens', points, [(0, 1, 2, 3), (4, 5, 6, 7), (3, 2, 6, 7)], SCREEN_RGB, .6, 0.)
    stage.GetRootLayer().Save()


def cube(name, lo, hi, material, pad='            ') -> str:
    centre, size = (np.asarray(lo) + np.asarray(hi))/2, np.asarray(hi) - np.asarray(lo)
    return (f'{pad}def Cube "{name}" (\n{pad}    prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]\n'
            f'{pad})\n{pad}{{\n{pad}    rel material:binding:physics = </washer/physics_materials/{material}>\n'
            f'{pad}    uniform token purpose = "guide"\n{pad}    double size = 1\n'
            f'{pad}    float3 xformOp:scale = ({size[0]:.4f}, {size[1]:.4f}, {size[2]:.4f})\n'
            f'{pad}    double3 xformOp:translate = ({centre[0]:.4f}, {centre[1]:.4f}, {centre[2]:.4f})\n'
            f'{pad}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]\n{pad}}}\n')


def rim_fill(material, pad='            ') -> str:
    """Boxes under the flange round the rim outside the handle's sector (the door body's frame: its axis through
    x -HINGE_X, y the distance before the panel less HINGE_Y)."""
    out = ''
    count = int(round((360. - 2*HANDLE_HALF_DEG)/FILL_STEP_DEG))
    step = (360. - 2*HANDLE_HALF_DEG)/count
    size = (RING_R - HUB_R, FLANGE_GAP_M - .002, 2*RING_R*math.tan(math.radians(step)/2))
    for k in range(count):
        c = math.radians(HANDLE_CLOCK_DEG + HANDLE_HALF_DEG + (k + .5)*step)
        radial = (-math.sin(c), math.cos(c))                       # (x, z)
        mid = (HUB_R + RING_R)/2
        centre = (-HINGE_X + mid*radial[0], (.002 + FLANGE_GAP_M)/2 - HINGE_Y, mid*radial[1])
        turn = math.atan2(-radial[1], radial[0])                   # about y: the box's x onto the radial
        out += (f'{pad}def Cube "fill_{k:02d}" (\n{pad}    prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]\n'
                f'{pad})\n{pad}{{\n{pad}    rel material:binding:physics = </washer/physics_materials/{material}>\n'
                f'{pad}    uniform token purpose = "guide"\n{pad}    double size = 1\n'
                f'{pad}    quatd xformOp:orient = ({math.cos(turn/2):.8f}, 0, {math.sin(turn/2):.8f}, 0)\n'
                f'{pad}    float3 xformOp:scale = ({size[0]:.4f}, {size[1]:.4f}, {size[2]:.4f})\n'
                f'{pad}    double3 xformOp:translate = ({centre[0]:.4f}, {centre[1]:.4f}, {centre[2]:.4f})\n'
                f'{pad}    uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:orient", "xformOp:scale"]\n{pad}}}\n')
    return out


def cylinder(name, radius, y0, y1, x, material, pad='            ') -> str:
    return (f'{pad}def Cylinder "{name}" (\n{pad}    prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]\n'
            f'{pad})\n{pad}{{\n{pad}    uniform token axis = "Y"\n{pad}    double height = {y1 - y0:.4f}\n'
            f'{pad}    rel material:binding:physics = </washer/physics_materials/{material}>\n'
            f'{pad}    uniform token purpose = "guide"\n{pad}    double radius = {radius:.4f}\n'
            f'{pad}    double3 xformOp:translate = ({x:.4f}, {(y0 + y1)/2:.4f}, 0)\n'
            f'{pad}    uniform token[] xformOpOrder = ["xformOp:translate"]\n{pad}}}\n')


def write_physics() -> None:
    w, d, h, t, cz = WIDTH/2, DEPTH, HEIGHT, WALL, DOOR_Z - BASE_Z
    floor_z = cz - DRUM_R                                 # the drum's floor: 7-8 cm under the mouth's lower edge
    y0, y1 = -DRUM_FRONT - DRUM_DEPTH, -DRUM_FRONT
    cabinet = [
        ('side_left', (w - t, -d, 0), (w, 0, h)), ('side_right', (-w, -d, 0), (-w + t, 0, h)),
        ('top', (-w, -d, h - t), (w, 0, h)), ('bottom', (-w, -d, 0), (w, 0, t)), ('back', (-w, -d, 0), (w, -d + t, h)),
        ('front_above', (-w, -DRUM_FRONT, cz + MOUTH), (w, 0, h)), ('front_below', (-w, -DRUM_FRONT, 0), (w, 0, cz - MOUTH)),
        ('front_left', (MOUTH, -DRUM_FRONT, cz - MOUTH), (w, 0, cz + MOUTH)),
        ('front_right', (-w, -DRUM_FRONT, cz - MOUTH), (-MOUTH, 0, cz + MOUTH)),
        ('drum_floor', (-DRUM_R, y0, floor_z - t), (DRUM_R, y1, floor_z)),
        ('drum_ceiling', (-DRUM_R, y0, cz + DRUM_R), (DRUM_R, y1, cz + DRUM_R + t)),
        ('drum_left', (DRUM_R, y0, floor_z - t), (DRUM_R + t, y1, cz + DRUM_R + t)),
        ('drum_right', (-DRUM_R - t, y0, floor_z - t), (-DRUM_R, y1, cz + DRUM_R + t)),
        ('drum_back', (-DRUM_R - t, y0 - t, floor_z - t), (DRUM_R + t, y0, cz + DRUM_R + t))]
    per_deg = math.pi/180.
    # the door about its own centre of mass: a disc (axis y)
    inertia = (DOOR_KG*RING_R**2/4, DOOR_KG*RING_R**2/2, DOOR_KG*RING_R**2/4)
    text = f'''#usda 1.0
(
    defaultPrim = "washer"
    metersPerUnit = 1
    upAxis = "Z"
    doc = """Washer number 3 of Sharpa-90 scene 075 (the public laundry room) as a Newton articulation; built by
evaluation/runners/task_data/a4/tools/scene/build_washer.py. Frame origin at the cabinet's base in the middle of the front panel; +x the
door's hinge side (the left of a person facing it), +y out of the panel, +z up. The door opens by negative angles.
Units: SI, USD angular drive values per degree."""
)

def Xform "washer" (
    prepend apiSchemas = ["PhysicsArticulationRootAPI"]
)
{{
    def Scope "physics_materials"
    {{
        def Material "painted_steel" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {{
            float physics:dynamicFriction = 0.4
            float physics:restitution = 0
            float physics:staticFriction = 0.5
        }}
        def Material "door_ring" (
            prepend apiSchemas = ["PhysicsMaterialAPI"]
        )
        {{
            float physics:dynamicFriction = 0.5
            float physics:restitution = 0
            float physics:staticFriction = 0.6
        }}
    }}

    def Xform "cabinet" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {{
        point3f physics:centerOfMass = (0, {-d/2:.3f}, {h/2:.3f})
        float3 physics:diagonalInertia = ({CABINET_KG*(d*d + h*h)/12:.3f}, {CABINET_KG*(WIDTH**2 + h*h)/12:.3f}, {CABINET_KG*(WIDTH**2 + d*d)/12:.3f})
        float physics:mass = {CABINET_KG}

        def Xform "collision"
        {{
{''.join(cube(name, lo, hi, 'painted_steel') for name, lo, hi in cabinet)}        }}

        def Xform "visual" (
            prepend references = @./washer_visual.usdc@</washer_visual/Cabinet>
        )
        {{
        }}
    }}

    # The door: its frame on the hinge axis at the height of the door's centre. A {DOOR_KG} kg disc (glass bowl and
    # ring: an estimate). Colliders: the hub against the panel and the ring's flange before it; at the handle (3
    # o'clock, {HANDLE_HALF_DEG:.0f} deg to either side) the flange's rim stands {100*FLANGE_GAP_M:.1f} cm clear of the panel, the groove the
    # fingers take; round the rest of the rim the space under the flange is filled.
    def Xform "door" (
        prepend apiSchemas = ["PhysicsRigidBodyAPI", "PhysicsMassAPI"]
    )
    {{
        point3f physics:centerOfMass = ({-HINGE_X:.4f}, 0.008, 0)
        float3 physics:diagonalInertia = ({inertia[0]:.5f}, {inertia[1]:.5f}, {inertia[2]:.5f})
        float physics:mass = {DOOR_KG}
        double3 xformOp:translate = ({HINGE_X:.4f}, {HINGE_Y:.4f}, {cz:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate"]

        def Xform "collision"
        {{
{cylinder('hub', HUB_R, .002 - HINGE_Y, HUB_M - HINGE_Y, -HINGE_X, 'door_ring')}{cylinder('flange', RING_R, FLANGE_GAP_M - HINGE_Y, FLANGE_GAP_M + FLANGE_M - HINGE_Y, -HINGE_X, 'door_ring')}{rim_fill('door_ring')}        }}

        def Xform "visual" (
            prepend references = @./washer_visual.usdc@</washer_visual/Door>
        )
        {{
        }}
    }}

    # Hinge: closed at 0, opens to {OPEN_DEG:.0f} deg. Passive damping {HINGE_DAMPING} N m s/rad (an estimate: a
    # washer door stays about where it is left); the pull that holds it shut near 0 is the asset's joint behaviour.
    def PhysicsRevoluteJoint "hinge" (
        prepend apiSchemas = ["PhysicsDriveAPI:angular"]
    )
    {{
        float drive:angular:physics:damping = {HINGE_DAMPING*per_deg:.7f}
        float drive:angular:physics:stiffness = 0
        float drive:angular:physics:targetPosition = 0
        custom float newton:limitDamping = {LIMIT_DAMPING*per_deg:.6f}
        custom float newton:limitStiffness = {LIMIT_STIFFNESS*per_deg:.6f}
        uniform token physics:axis = "Z"
        rel physics:body0 = </washer/cabinet>
        rel physics:body1 = </washer/door>
        point3f physics:localPos0 = ({HINGE_X:.4f}, {HINGE_Y:.4f}, {cz:.4f})
        point3f physics:localPos1 = (0, 0, 0)
        float physics:lowerLimit = {OPEN_DEG:.1f}
        float physics:upperLimit = 0
    }}
}}
'''
    (OUT/f'{ASSET}.usda').write_text(text)


def main():
    report = json.loads((scene.COLLISION.parent/'build_report.json').read_text())
    floor, deg = report['floor_z_in_delivered_usd_m'], report['wall_deg']
    OUT.mkdir(parents=True, exist_ok=True)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--door', choices=('modelled', 'scan_ring'), default='modelled',
                        help="the door's ring: modelled, or the scan's own Gaussians on the door body (its glass and "
                             'back are modelled either way)')
    args = parser.parse_args()
    g = scene.splats(floor)
    door = door_gaussians(g, deg)
    ring = ring_gaussians(g, deg) if args.door == 'scan_ring' else None
    write_visual(g, ring, deg)
    write_physics()
    kept = scene.write_visual(floor, without=door)
    origin, _ = frame(deg)
    placement = dict(position_m=[round(float(x), 4) for x in origin], rotation_deg=[0., 0., round(deg, 2)],
                     door_gaussians=int(door.sum()), background_gaussians=kept, door_look=args.door,
                     ring_gaussians_on_the_door=int(0 if ring is None else ring.sum()),
                     door_centre_above_floor_m=DOOR_Z, hinge_axis_asset_xy_m=[HINGE_X, HINGE_Y])
    (OUT/'build_report.json').write_text(json.dumps(placement, indent=1))
    print(json.dumps(placement))


if __name__ == '__main__':
    main()
