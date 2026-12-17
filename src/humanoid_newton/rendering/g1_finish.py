"""Part-level G1 finish for RTX renders: black parts, motor discs and the official Inspire hand visuals.

With g1_29dof_with_inspire_official_hand.xml the MJCF already carries the vendor RH56DFX meshes, which are
finished in place by colour; with the older Unitree Inspire MJCF the aligned vendor parts replace its hand
visuals (add_official_inspire_hands).

Applied after attach_mjcf_visuals publishes the MJCF meshes. Only display meshes and materials change; MJCF
physics, joints and collision are untouched. The black/silver split follows Unitree's g1_43dof_s3.usda and
G1 product photos; the Inspire hand uses the vendor RH56DFX meshes (INSPIRE-ROBOTS, BSD-3-Clause) aligned to
the MJCF hand bodies by evaluation/runners/inspire_official_visuals.py (alignment residuals in alignment.json).
"""
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
INSPIRE_OFFICIAL = REPO / 'assets/bundles/inspire_rh56dfx_official'
RUBBER = REPO / 'assets/materials/ambientcg_rubber/Rubber004'  # ambientCG, CC0
PALM_WAVE = REPO / 'assets/materials/inspire_palm_wave/palm_wave_normal_dx.png'

# Black on the real robot but light in the MJCF colours: waist and ankle pitch.
DARK_LINKS = ('waist_yaw_link', 'waist_roll_link', 'left_ankle_pitch_link', 'right_ankle_pitch_link')
# The forearm shells (elbow, wrist roll, wrist pitch and wrist yaw links) have their own aluminium finish ('chrome', the
# name kept): the real forearm is a matte light-grey bead-blasted aluminium (L 218-225 with soft shading in real head
# camera frames); a polished finish showed white highlights beside near-black reflections.
CHROME_LINKS = ('left_elbow_link', 'right_elbow_link', 'left_wrist_roll_link', 'right_wrist_roll_link',
                'left_wrist_pitch_link', 'right_wrist_pitch_link', 'left_wrist_yaw_link', 'right_wrist_yaw_link')
CHROME_MDL = ('Aluminum_Anodized_Silver', {'anodization_bump_size': .1, 'anodization_roughness': .75,
                                           'color_1': (.615, .60, .565), 'enable_anodization_bump': True,
                                           'factor': .6, 'scratches': .15, 'wear': .2, 'abrasion': .2})
CHROME_PREVIEW = {'diffuseColor': (.615, .60, .565), 'roughness': .75, 'metallic': .9}
# Black motor discs on the inner side of knee and elbow: {mesh body: (child body on that joint, radius m)}.
MOTOR_DISCS = {'left_hip_yaw_link': ('left_knee_link', .045), 'right_hip_yaw_link': ('right_knee_link', .045),
               'left_shoulder_yaw_link': ('left_elbow_link', .035), 'right_shoulder_yaw_link': ('right_elbow_link', .035)}
# The real hand plastic is a matte light grey in the head camera, not a glossy white (no clearcoat); in shade it turns
# light grey, so the albedo stays below clipping.
WHITE_PLASTIC = {'diffuseColor': (.62, .62, .61), 'roughness': .7, 'metallic': 0.}
# The real arm's joint covers carry screw holes the MJCF shells lack: the wrist yaw link's oval cover (its +z face,
# 50 x 25 mm, towards the head camera on both arms). The left cover has four screws as a square turned 45 deg (one
# along the cover's length each way, one to each side) on a 7.5 mm circle round the yaw axis, the centre of the cover's
# rounded end; the right cover has two screws only, one in front (towards the hand) and one behind, at the left cover's
# along-length positions. Positions were read off real head-camera frames against a millimetre grid projected on the
# sim cover. Holes: dark discs of the given radius sunk half into the shell's surface.
# 'plane': (normal axis index, normal sign, [(a, b, hole radius) on the other two axes in order, m]).
SCREW_COVERS = {'left_wrist_yaw_link': ('plane', (2, 1, [(.0075, 0., .002), (0., .0075, .002), (-.0075, 0., .002), (0., -.0075, .002)])),
                'right_wrist_yaw_link': ('plane', (2, 1, [(.0075, 0., .002), (-.0075, 0., .002)])),
                # Inner side of the wrist (towards the body: +y right, -y left; the side the head camera sees at the
                # grasp): four screws, again a square turned 45 deg on a 7.5 mm circle (x along the link, z across).
                # On the forearm's (wrist roll link's) oval end that caps the pitch axis (x 38 mm, the rounded end
                # reaching x 56 mm), on both arms. The pitch link's own flat face round the pitch axis lies under that
                # cap and is never visible.
                'right_wrist_roll_link': ('plane', (1, 1, [(.0455, 0., .002), (.038, .0075, .002), (.0305, 0., .002), (.038, -.0075, .002)])),
                'left_wrist_roll_link': ('plane', (1, -1, [(.0455, 0., .002), (.038, .0075, .002), (.0305, 0., .002), (.038, -.0075, .002)]))}
# Each screw is a dark grey ring (the countersink, SCREW_RING) around a head in the arm's own finish.
SCREW_RING = {'diffuseColor': (.16, .16, .16), 'roughness': .6, 'metallic': 0.}
RUBBER_PREVIEW = {'diffuseColor': (.04, .04, .042), 'roughness': .75, 'metallic': 0.}
BLACK_THUMB_SHELLS = {f'inspire_{side}_thumb_2' for side in ('left', 'right')}


def _preview_surface(stage, material, inputs):
    from pxr import Gf, Sdf, UsdShade
    surface = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('surface'))
    surface.CreateIdAttr('UsdPreviewSurface')
    for key, value in inputs.items():
        kind = Sdf.ValueTypeNames.Color3f if isinstance(value, tuple) else Sdf.ValueTypeNames.Float
        surface.CreateInput(key, kind).Set(Gf.Vec3f(*value) if isinstance(value, tuple) else value)
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), 'surface')


def make_finish_material(stage, path, finish):
    """Create a shared G1 finish at an existing or new material path, without geometry changes."""
    from pxr import Gf, Sdf, UsdShade
    from humanoid_newton.rendering.mjcf_visuals import ANODIZED_MDL, G1_MDL_FINISHES
    if finish not in ('light', 'dark', 'chrome', 'rubber', 'rubber_wave', 'white_plastic'):
        raise ValueError(f'Unknown shared robot finish: {finish}')
    material = UsdShade.Material.Define(stage, path)
    if finish == 'white_plastic':
        _preview_surface(stage, material, WHITE_PLASTIC)
    elif finish in ('rubber', 'rubber_wave'):
        _preview_surface(stage, material, RUBBER_PREVIEW)  # non-MDL renderers
        mdl = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('mdl'))
        mdl.SetSourceAsset(Sdf.AssetPath('OmniPBR.mdl'), 'mdl')
        mdl.SetSourceAssetSubIdentifier('OmniPBR', 'mdl')
        texture = lambda kind: Sdf.AssetPath(str(RUBBER / f'Rubber004_1K-JPG_{kind}.jpg'))
        values = [('diffuse_texture', texture('Color'), False),
                  ('reflectionroughness_texture', texture('Roughness'), True),
                  ('reflection_roughness_texture_influence', 1., False),
                  ('diffuse_tint', Gf.Vec3f(.55), False)]
        if finish == 'rubber':  # meshes have no UVs: object-space projection, one tile per 5 cm
            values += [('normalmap_texture', texture('NormalDX'), True), ('project_uvw', True, False),
                       ('world_or_object', False, False), ('texture_scale', Gf.Vec2f(.05, .05), False)]
        else:  # palm pad: authored palm-plane UVs carry the wave grooves (6 cm tile)
            values += [('normalmap_texture', Sdf.AssetPath(str(PALM_WAVE)), True), ('bump_factor', 1., False)]
        kinds = {bool: Sdf.ValueTypeNames.Bool, float: Sdf.ValueTypeNames.Float, Sdf.AssetPath: Sdf.ValueTypeNames.Asset,
                 Gf.Vec3f: Sdf.ValueTypeNames.Color3f, Gf.Vec2f: Sdf.ValueTypeNames.Float2}
        for key, value, raw in values:
            attr = mdl.CreateInput(key, kinds[type(value)])
            attr.Set(value)
            if raw:
                attr.GetAttr().SetColorSpace('raw')
        material.CreateSurfaceOutput('mdl').ConnectToSource(mdl.ConnectableAPI(), 'out')
    else:
        name_mdl, inputs = CHROME_MDL if finish == 'chrome' else G1_MDL_FINISHES[finish == 'light']
        _preview_surface(stage, material, CHROME_PREVIEW if finish == 'chrome' else
                         {'diffuseColor': tuple(inputs['color_1']), 'roughness': .4,
                          'metallic': .35 if finish == 'light' else 0.})
        mdl = UsdShade.Shader.Define(stage, material.GetPath().AppendChild('mdl'))
        mdl.SetSourceAsset(Sdf.AssetPath(str(ANODIZED_MDL)), 'mdl')
        mdl.SetSourceAssetSubIdentifier(name_mdl, 'mdl')
        for key, value in inputs.items():
            kind = (Sdf.ValueTypeNames.Bool if isinstance(value, bool) else
                    Sdf.ValueTypeNames.Color3f if isinstance(value, tuple) else Sdf.ValueTypeNames.Float)
            mdl.CreateInput(key, kind).Set(Gf.Vec3f(*value) if isinstance(value, tuple) else value)
        material.CreateSurfaceOutput('mdl').ConnectToSource(mdl.ConnectableAPI(), 'out')
    return material


def bind_finish(stage, mesh_prim, faces, finish, name):
    """Bind 'dark'/'light'/'chrome' anodized MDL, 'rubber', 'rubber_wave' or 'white_plastic' to a face subset."""
    from pxr import UsdGeom, UsdShade
    material = make_finish_material(stage, mesh_prim.GetPath().AppendChild(name + '_material'), finish)
    subset = UsdShade.MaterialBindingAPI.Apply(mesh_prim).CreateMaterialBindSubset(
        name, [int(f) for f in faces], UsdGeom.Tokens.face)
    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(material)


def _meshes(stage, root, body):
    prim = stage.GetPrimAtPath(f'{root}/{body}')
    return [p for p in prim.GetChildren() if p.GetTypeName() == 'Mesh'] if prim else []


def _face_count(mesh_prim):
    return len(mesh_prim.GetAttribute('faceVertexCounts').Get())


def add_official_inspire_hands(stage, root, model):
    """Swap the Inspire hand/finger display meshes for the aligned vendor parts. Returns the bodies swapped."""
    from pxr import Sdf, UsdGeom, Vt
    body_names = {model.body(b).name for b in range(model.nbody)}
    swapped = []
    for side in ('left', 'right'):
        path = INSPIRE_OFFICIAL / f'inspire_official_{side}.npz'
        if f'{side}_hand_index_proximal' not in body_names or not path.is_file():
            continue
        parts = np.load(path)
        for body in sorted({k.split('::')[0] for k in parts.files}):
            if body not in body_names:
                raise ValueError(f'{path.name}: body {body} is not in the MJCF')
            for prim in _meshes(stage, root, body):
                UsdGeom.Imageable(prim).MakeInvisible()  # authored MJCF hand visual stays for traceability
            for key in [k for k in parts.files if k.startswith(body + '::') and not k.endswith('::rgba')]:
                link = key.split('::')[1]
                points = parts[key].reshape(-1, 3)
                mesh = UsdGeom.Mesh.Define(stage, f'{root}/{body}/inspire_{link}')
                mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
                mesh.CreateFaceVertexCountsAttr([3] * (len(points) // 3))
                mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.arange(len(points), dtype=np.int32)))
                mesh.CreateSubdivisionSchemeAttr('none')
                mesh.CreateDoubleSidedAttr(True)
                finish = 'white_plastic' if parts[key + '::rgba'][0] > .5 else ('rubber_wave' if link == 'plam' else 'rubber')
                if finish == 'rubber_wave':  # planar UVs on the pad's mean plane, metres / 6 cm tile
                    tri = points.reshape(-1, 3, 3)
                    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(0)
                    normal /= np.linalg.norm(normal)
                    u = np.cross(normal, [0., 1., 0.])
                    u /= np.linalg.norm(u)
                    v = np.cross(normal, u)
                    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                                            UsdGeom.Tokens.faceVarying).Set(
                        Vt.Vec2fArray.FromNumpy((np.stack([points @ u, points @ v], 1) / .06).astype(np.float32)))
                bind_finish(stage, mesh.GetPrim(), range(len(points) // 3), finish, 'finish')
            swapped.append(body)
    return swapped


def _palm_wave_uvs(mesh, points):
    """Planar UVs on the pad's mean plane (metres / 6 cm tile) for the wave-groove normal map."""
    from pxr import Sdf, UsdGeom, Vt
    faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    tri = points[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(0)
    normal /= np.linalg.norm(normal)
    u = np.cross(normal, [0., 1., 0.])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    corners = points[faces.reshape(-1)]
    UsdGeom.PrimvarsAPI(mesh).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying).Set(
        Vt.Vec2fArray.FromNumpy((np.stack([corners @ u, corners @ v], 1) / .06).astype(np.float32)))


def finish_native_inspire_hands(stage, root, model):
    """Finish vendor RH56DFX visual geoms authored in the MJCF (mesh names 'inspire_*'). Returns their bodies."""
    from pxr import UsdGeom
    bodies = []
    for g in range(model.ngeom):
        if model.geom_group[g] != 1 or model.geom_dataid[g] < 0:
            continue
        mesh_name = model.mesh(int(model.geom_dataid[g])).name
        if not mesh_name.startswith('inspire_'):
            continue
        body = model.body(int(model.geom_bodyid[g])).name
        prim = stage.GetPrimAtPath(f'{root}/{body}/visual_{g}')
        if not prim:
            continue
        material = int(model.geom_matid[g])
        color = model.mat_rgba[material] if material >= 0 else model.geom_rgba[g]
        dark = float(np.mean(color[:3])) < .5  # vendor URDF: rubber parts 0.30, plastic/bones ~0.9
        # On the real hands the thumb's proximal shell is black; the intermediate stays white.
        dark = dark or mesh_name in BLACK_THUMB_SHELLS
        finish = ('rubber_wave' if mesh_name == 'inspire_plam' else 'rubber') if dark else 'white_plastic'
        if finish == 'rubber_wave':
            mesh = UsdGeom.Mesh(prim)
            _palm_wave_uvs(mesh, np.asarray(mesh.GetPointsAttr().Get(), np.float64))
        bind_finish(stage, prim, range(_face_count(prim)), finish, 'finish')
        bodies.append(body)
    return sorted(set(bodies))


def apply_g1_finish(stage, root, model):
    """Apply the G1 part split under `root` for a compiled MuJoCo G1 model with Inspire hands."""
    import mujoco
    from pxr import UsdGeom
    body_names = {model.body(b).name for b in range(model.nbody)}
    for body in DARK_LINKS:
        for prim in _meshes(stage, root, body):
            bind_finish(stage, prim, range(_face_count(prim)), 'dark', 'finish')
    for body in CHROME_LINKS:
        for prim in _meshes(stage, root, body):
            bind_finish(stage, prim, range(_face_count(prim)), 'chrome', 'finish')
    for body, (joint_body, radius) in MOTOR_DISCS.items():
        if body not in body_names or joint_body not in body_names:
            continue
        child = model.body(joint_body).id
        joint = model.body_jntadr[child]
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, model.body_quat[child])
        rotation = rotation.reshape(3, 3)
        axis = rotation @ model.jnt_axis[joint]  # child joint in this (parent) body's frame
        anchor = model.body_pos[child] + rotation @ model.jnt_pos[joint]
        inner = -1 if body.startswith('left') else 1  # +y is the robot's left; inner side faces the midline
        for prim in _meshes(stage, root, body):
            mesh = UsdGeom.Mesh(prim)
            local = np.asarray(mesh.GetLocalTransformation()).T
            rel = np.asarray(mesh.GetPointsAttr().Get(), np.float64) @ local[:3, :3].T + local[:3, 3] - anchor
            along = rel @ axis
            radial = np.linalg.norm(rel - np.outer(along, axis), axis=1)
            faces = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
            disc = np.flatnonzero((radial[faces] < radius).all(1) & (along[faces] * inner > 0).all(1))
            if len(disc):
                bind_finish(stage, prim, disc, 'dark', 'motor')
    _screw_covers(stage, root, model)
    native = finish_native_inspire_hands(stage, root, model)
    if native:  # official RH56DFX model: hand visuals are already the vendor parts
        return native
    return add_official_inspire_hands(stage, root, model)

def _surface_height(triangles, spot, normal):
    """Height along `normal` of the outermost triangle hit by the line through `spot` (Moller-Trumbore) and that
    triangle's outward unit normal, or None."""
    origin, direction = spot + normal, -normal
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    e1, e2 = b - a, c - a
    pv = np.cross(direction, e2)
    det = np.einsum('ij,ij->i', e1, pv)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1./np.where(ok, det, 1.), 0.)
    tv = origin - a
    u = np.einsum('ij,ij->i', tv, pv)*inv
    qv = np.cross(tv, e1)
    v = (qv @ direction)*inv
    t = np.einsum('ij,ij->i', e2, qv)*inv
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
    if not hit.any():
        return None
    k = np.flatnonzero(hit)[np.argmin(t[hit])]
    face = np.cross(e1[k], e2[k])
    face /= np.linalg.norm(face)
    return float((origin + t[k]*direction) @ normal), face if face @ normal > 0 else -face


def _screw_covers(stage, root, model):
    """The covers' screws and notches (SCREW_COVERS): each a dark grey countersink ring sunk half into the shell's
    surface (the outermost shell surface along the cover's normal through the spot) around a head in the arm's finish 0.2 mm above
    it; children of the body's prim, so they move with it. Each arm is listed on its own (the two covers differ)."""
    from pxr import Gf, UsdGeom, UsdShade
    body_names = {model.body(b).name for b in range(model.nbody)}
    added = 0
    for body, (kind, (axis, sign, holes)) in SCREW_COVERS.items():
        if body not in body_names:
            continue
        prims = list(_meshes(stage, root, body))
        if not prims:
            continue
        triangles = []
        for prim in prims:
            mesh = UsdGeom.Mesh(prim)
            local = np.asarray(mesh.GetLocalTransformation()).T
            points = np.asarray(mesh.GetPointsAttr().Get(), np.float64) @ local[:3, :3].T + local[:3, 3]
            indices, start = np.asarray(mesh.GetFaceVertexIndicesAttr().Get()), 0
            for count in mesh.GetFaceVertexCountsAttr().Get():  # fan-triangulate each face
                face = indices[start:start + count]
                triangles += [points[[face[0], face[k], face[k + 1]]] for k in range(1, count - 1)]
                start += count
        triangles = np.asarray(triangles)
        normal = np.zeros(3)
        normal[axis] = sign
        others = [k for k in range(3) if k != axis]
        parent = prims[0].GetParent()
        ring = UsdShade.Material.Define(stage, parent.GetPath().AppendChild('screw_ring_material'))
        _preview_surface(stage, ring, SCREW_RING)
        head = make_finish_material(stage, parent.GetPath().AppendChild('screw_head_material'), 'chrome')
        for a, b, hole in holes:
            spot = np.zeros(3)
            spot[others[0]], spot[others[1]] = a, b
            hit = _surface_height(triangles, spot, normal)
            if hit is None:
                continue
            surface, outward = hit  # each screw sits square to the shell where it lands (curved covers too)
            position = spot + surface*normal
            for part, radius, length, material in (('ring', hole, .0012, ring), ('head', .7*hole, .0016, head)):
                cylinder = UsdGeom.Cylinder.Define(stage, parent.GetPath().AppendChild(f'screw_{part}_{added}'))
                cylinder.CreateRadiusAttr(radius)
                cylinder.CreateHeightAttr(length)
                cylinder.CreateAxisAttr('Z')
                xform = UsdGeom.Xformable(cylinder)
                xform.AddTranslateOp().Set(Gf.Vec3d(*position))
                xform.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(
                    Gf.Rotation(Gf.Vec3d(0., 0., 1.), Gf.Vec3d(*outward)).GetQuat())
                UsdShade.MaterialBindingAPI.Apply(cylinder.GetPrim()).Bind(material)
            added += 1
    return added
