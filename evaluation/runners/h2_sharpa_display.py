"""Bind original H2/Sharpa display meshes to measured physical link poses.

This references the canonical USD and shared finish overlay. It does not create
robot geometry or use the source USD's incompatible finger-joint metadata.
The registered per-mesh transforms relate original CAD coordinates to the
registered URDF's physical link coordinates; collapsed fixed links are resolved
from that same URDF. A source mesh that also carries another link's surface
(the hip-pitch meshes contain the hip-roll housing shell) is split by registered
face ranges, so each face follows its own physical link. Body CAD differences
remain explicit in the receipt.

Robot variants (asset `variants`): `wrist_camera` (recommended) adds the registered
camera module meshes and a USD camera per `camera_mounts.mounts` entry of the variant; they follow their
physical link like the original meshes. Entry points ask the user with `choose_variant`.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, asset_metadata


def load_display_bindings() -> tuple[dict, Path]:
    path = asset_file('robot:h2_sharpa', 'display_bindings')
    definition = json.loads(path.read_text())
    if definition.get('schema_version') != 1:
        raise ValueError('Unsupported H2 display registration schema')
    for key, field in [('source_usd', 'visual_usd'), ('source_urdf', 'urdf')]:
        source = asset_file('robot:h2_sharpa', field)
        if hashlib.sha256(source.read_bytes()).hexdigest() != definition['source_hashes'][key]:
            raise ValueError(f'H2 display registration is stale: {field}')
    if len({item['usd_mesh'] for item in definition['bindings']}) != len(definition['bindings']):
        raise ValueError('Duplicate H2 source mesh registration')
    for item in definition['bindings']:
        partitions = item.get('face_partitions', [])
        if len({partition['name'] for partition in partitions}) != len(partitions):
            raise ValueError(f'Duplicate H2 face partition name: {item["usd_mesh"]}')
        covered = []
        for partition in partitions:
            ranges = partition['faces']
            if (not ranges or any(len(pair) != 2 or not 0 <= pair[0] <= pair[1] for pair in ranges)
                    or any(left[1] >= right[0] for left, right in zip(ranges, ranges[1:]))):
                raise ValueError(f'Invalid H2 face ranges: {item["usd_mesh"]} {partition["name"]}')
            covered.extend(ranges)
        covered.sort()
        if any(left[1] >= right[0] for left, right in zip(covered, covered[1:])):
            raise ValueError(f'Overlapping H2 face partitions: {item["usd_mesh"]}')
    return definition, path


def _face_mask(ranges, face_count: int) -> np.ndarray:
    mask = np.zeros(face_count, dtype=bool)
    for first, last in ranges:
        if last >= face_count:
            raise ValueError(f'H2 face range {first}-{last} exceeds {face_count} source faces')
        mask[first:last + 1] = True
    return mask


def _bind_like(source, target) -> None:
    """Give a referenced partition the source prim's composed material bindings.

    A reference to one mesh cannot map the source's targets outside that mesh
    (its /H2/Looks materials), so the already-composed stage targets are authored.
    """
    for relationship in source.GetRelationships():
        targets = relationship.GetTargets()
        if targets:
            copy = target.CreateRelationship(relationship.GetName(), False)
            copy.SetTargets(targets)
            strength = relationship.GetMetadata('bindMaterialAs')
            if strength:
                copy.SetMetadata('bindMaterialAs', strength)


def _partition_display(stage, layer: Path, prim, item: dict) -> list[dict]:
    """Show each registered face partition once, following its own physical link.

    The source mesh keeps its unpartitioned faces; each partition is another
    reference to the same source mesh. Complementary standard UsdGeomMesh
    holeIndices select the faces; points, topology, normals and UVs stay in the
    referenced source/finish layers.
    """
    from pxr import UsdGeom

    mesh = UsdGeom.Mesh(prim)
    face_count = len(mesh.GetFaceVertexCountsAttr().Get())
    source_holes = np.zeros(face_count, dtype=bool)
    source_holes[np.asarray(mesh.GetHoleIndicesAttr().Get() or [], dtype=np.int64)] = True
    masks = [_face_mask(partition['faces'], face_count) for partition in item['face_partitions']]
    partitioned = np.logical_or.reduce(masks)
    children = [child for child in prim.GetChildren() if child.GetTypeName() == 'GeomSubset']
    items = []
    for partition, mask in zip(item['face_partitions'], masks):
        path = prim.GetPath().GetParentPath().AppendChild(f'{prim.GetName()}_{partition["name"]}')
        if stage.GetPrimAtPath(path):
            raise ValueError(f'H2 face partition prim already exists: {path}')
        part = stage.DefinePrim(path, 'Mesh')
        part.GetReferences().AddReference(str(layer), item['usd_mesh'])
        _bind_like(prim, part)
        for child in children:
            _bind_like(child, part.GetChild(child.GetName()))
        UsdGeom.Mesh(part).CreateHoleIndicesAttr(np.flatnonzero(source_holes | ~mask).tolist())
        items.append(dict(usd_mesh=item['usd_mesh'], face_partition=partition['name'],
                          physical_link=partition['physical_link'],
                          mesh_to_physical_link=partition['mesh_to_physical_link'],
                          scope=partition['scope'], evidence=partition['evidence'],
                          stage_mesh=str(path), faces=int(mask.sum())))
    mesh.CreateHoleIndicesAttr(np.flatnonzero(source_holes | partitioned).tolist())
    return items


def finish_layer() -> Path:
    """Reuse the existing finish writer in a source-addressed shared display cache."""
    from pxr import Usd
    from humanoid_newton.rendering.h2_finish import finish_dependencies, prepare_h2_finish_overlay

    dependencies = finish_dependencies()
    digest = hashlib.sha256(json.dumps(dependencies, sort_keys=True).encode()).hexdigest()
    layer = REPO_ROOT / 'cache/robot_visuals/h2_sharpa' / digest / 'h2_finish.usdc'
    if not layer.is_file():
        prepare_h2_finish_overlay(layer)
    stage = Usd.Stage.Open(str(layer))
    actual = json.loads(stage.GetRootLayer().customLayerData.get('h2_finish_dependencies', '{}'))
    if actual != dependencies:
        raise ValueError(f'Stale or incomplete H2 finish cache: {layer}')
    return layer


def choose_variant(requested: str | None = None) -> str:
    """The robot variant: `requested`, else the user's answer on a terminal, else the recommended one (notice)."""
    variants = asset_metadata('robot:h2_sharpa')['variants']
    options, recommended = variants['options'], variants['recommended']
    if requested is None and sys.stdin.isatty():
        names = list(options)
        print('H2 + Sharpa robot variant:')
        for number, name in enumerate(names, 1):
            print(f'  {number}. {name}{" (recommended)" if name == recommended else ""}: {options[name]["summary"]}')
        answer = input(f'Choose 1-{len(names)} [{names.index(recommended) + 1}]: ').strip()
        requested = names[int(answer) - 1] if answer.isdigit() and 1 <= int(answer) <= len(names) else answer
        requested = requested or recommended
    elif requested is None:
        requested = recommended
        print(f'Notice: no terminal to ask and no --robot-variant; using the recommended H2 variant {recommended!r}',
              file=sys.stderr)
    if requested not in options:
        raise ValueError(f'Unknown H2 variant {requested!r}; registered: {", ".join(options)}')
    return requested


def mount_optical_pose(mount: dict) -> np.ndarray:
    """Camera frame (x view, z image up) of a registered camera mount in its link frame."""
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler('xyz', mount['rpy_deg'], degrees=True).as_matrix()
    matrix[:3, 3] = mount['position_m']
    return matrix


def _gf_to_numpy(matrix) -> np.ndarray:
    return np.asarray(matrix, dtype=float).T  # Gf row-vector convention -> column-vector


def _camera_mount_display(stage, root_path: str, bindings: list[dict], variant: str) -> list[dict]:
    """Display-only module meshes (h2_wrist_camera_module) and a USD camera per mount of `variant`, as display
    items on the mount's link.

    Their static pose follows the link's original mesh in the canonical default pose; `author_motion` moves them
    with the measured link like every other display item.
    """
    from pxr import Gf, Usd, UsdGeom, UsdShade, Vt
    from h2_wrist_camera_module import module_meshes
    from humanoid_newton.rendering.camera_mounts import OPTICAL_TO_DEVICE
    from humanoid_newton.rendering.episode_render import to_gf
    from humanoid_newton.rendering.g1_finish import make_finish_material

    metadata = asset_metadata('robot:h2_sharpa')
    root = _gf_to_numpy(UsdGeom.Xformable(stage.GetPrimAtPath(root_path)).ComputeLocalToWorldTransform(
        Usd.TimeCode.Default()))
    items = []
    for name in metadata['variants']['options'][variant]['camera_mounts']:
        mount = metadata['camera_mounts']['mounts'][name]
        reference = next(item for item in bindings
                         if item['physical_link'] == mount['link'] and not item.get('face_partition'))
        mesh_world = _gf_to_numpy(UsdGeom.Xformable(stage.GetPrimAtPath(reference['stage_mesh']))
                                  .ComputeLocalToWorldTransform(Usd.TimeCode.Default()))
        link_rest = np.linalg.inv(root) @ mesh_world @ np.linalg.inv(reference['mesh_to_physical_link'])
        prefix = f'{root_path}/camera_mounts/{name}'
        poses = {}
        for part, source in module_meshes(mount).items():
            mesh = UsdGeom.Mesh.Define(stage, f'{prefix}/{part}')
            mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(source.vertices, dtype=np.float32)))
            mesh.CreateFaceVertexCountsAttr([3] * len(source.faces))
            mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.asarray(source.faces, np.int32).ravel()))
            mesh.CreateSubdivisionSchemeAttr('none')
            material = make_finish_material(stage, f'{prefix}/Looks/{part}', mount['module']['finishes'][part])
            UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
            poses[mesh.GetPath()] = (np.eye(4), dict(part=part))
        camera = UsdGeom.Camera.Define(stage, f'{prefix}/camera')
        width, height = mount['resolution']
        camera.CreateFocalLengthAttr(18. / np.tan(np.radians(mount['hfov_deg']) / 2))
        camera.CreateHorizontalApertureAttr(36.)
        camera.CreateVerticalApertureAttr(36. * height / width)
        camera.CreateClippingRangeAttr(Gf.Vec2f(.01, 100.))  # the lens front is 3.3 mm ahead of the optical centre
        optical = mount_optical_pose(mount)
        optical[:3, :3] = optical[:3, :3] @ OPTICAL_TO_DEVICE
        poses[camera.GetPath()] = (optical, dict(part='camera', resolution=[width, height]))
        for path, (to_link, info) in poses.items():
            UsdGeom.Xformable(stage.GetPrimAtPath(path)).AddTransformOp().Set(to_gf(link_rest @ to_link))
            items.append(dict(stage_mesh=str(path), physical_link=mount['link'],
                              mesh_to_physical_link=to_link.tolist(), camera_mount=name, **info))
    return items


def reference_display(stage, root_path='/World/envs/env_0/h2', variant='bare') -> tuple[list[dict], dict]:
    """Reference all original geometry and materials; hide source collision guides.

    Returns one display item per source mesh plus one per registered face partition, then the variant's camera
    module meshes and cameras (`choose_variant`; default bare, the source robot).
    """
    from pxr import Usd, UsdGeom

    definition, binding_path = load_display_bindings()
    layer = finish_layer()
    root = UsdGeom.Xform.Define(stage, root_path)
    root.GetPrim().GetReferences().AddReference(str(layer), '/H2')
    hidden = 0
    for prim in Usd.PrimRange(root.GetPrim()):
        if prim.IsA(UsdGeom.Imageable) and UsdGeom.Imageable(prim).ComputePurpose() == 'guide':
            UsdGeom.Imageable(prim).MakeInvisible()
            hidden += 1
    bindings, partitions = [], []
    for original in definition['bindings']:
        item = dict(original)
        item['stage_mesh'] = root_path + original['usd_mesh'].removeprefix('/H2')
        prim = stage.GetPrimAtPath(item['stage_mesh'])
        if not prim or not prim.IsA(UsdGeom.Mesh):
            raise ValueError(f'Registered H2 display mesh is absent: {item["stage_mesh"]}')
        bindings.append(item)
        if item.get('face_partitions'):
            parts = _partition_display(stage, layer, prim, item)
            bindings.extend(parts)
            partitions.extend({key: part[key] for key in ('usd_mesh', 'face_partition', 'physical_link', 'faces')}
                              for part in parts)
    mounts = _camera_mount_display(stage, root_path, bindings, variant)
    bindings.extend(mounts)
    report = dict(source_visual=str(asset_file('robot:h2_sharpa', 'visual_usd').relative_to(REPO_ROOT)),
                  finish_layer=str(layer.relative_to(REPO_ROOT)),
                  display_bindings=str(binding_path.relative_to(REPO_ROOT)),
                  display_binding_sha256=hashlib.sha256(binding_path.read_bytes()).hexdigest(),
                  source_hashes=definition['source_hashes'], visual_meshes=len(definition['bindings']),
                  display_prims=len(bindings), face_partitions=partitions,
                  guide_prims_hidden=hidden, geometry_generated=bool(mounts), variant=variant,
                  camera_mounts=[{key: item[key] for key in ('camera_mount', 'part', 'stage_mesh')}
                                 for item in mounts],
                  motion_source='Recorded measured physical body world poses; source USD joint metadata ignored',
                  limitations=definition['limitations'])
    return bindings, report


def _origin(joint) -> np.ndarray:
    element = joint.find('origin')
    matrix = np.eye(4)
    if element is not None:
        matrix[:3, :3] = Rotation.from_euler('xyz', np.fromstring(element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        matrix[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
    return matrix


def physical_link_mapping(body_labels) -> dict[str, tuple[int, np.ndarray]]:
    """Resolve every URDF link through only its authored fixed parents if collapsed."""
    tree = ET.parse(asset_file('robot:h2_sharpa', 'urdf')).getroot()
    links = {link.get('name') for link in tree.findall('link')}
    parents = {joint.find('child').get('link'): joint for joint in tree.findall('joint')}
    body_index = {}
    for index, label in enumerate(body_labels):
        name = str(label).rsplit('/', 1)[-1]
        if name in links:
            if name in body_index:
                raise ValueError(f'Ambiguous physical H2 link: {name}')
            body_index[name] = index
    resolved = {}

    def resolve(name):
        if name not in resolved:
            if name in body_index:
                resolved[name] = (body_index[name], np.eye(4))
            else:
                joint = parents.get(name)
                if joint is None or joint.get('type') != 'fixed':
                    raise ValueError(f'Measured physical movable H2 link is absent: {name}')
                parent_index, parent_transform = resolve(joint.find('parent').get('link'))
                resolved[name] = (parent_index, parent_transform @ _origin(joint))
        return resolved[name]

    for name in links:
        resolve(name)
    return resolved


def mesh_world_tracks(bindings, body_labels, body_q) -> list[np.ndarray]:
    """Independent original-mesh world transforms in column-vector convention."""
    from humanoid_newton.rendering.episode_render import pose_matrices

    poses = np.asarray(body_q, dtype=float)
    if poses.ndim != 3 or poses.shape[1:] != (len(body_labels), 7) or not np.isfinite(poses).all():
        raise ValueError('Expected finite measured body_q shaped (frames, bodies, 7 xyzw)')
    physical = pose_matrices(poses)
    mapping = physical_link_mapping(body_labels)
    result = []
    for item in bindings:
        index, fixed = mapping[item['physical_link']]
        result.append(physical[:, index] @ fixed @ np.asarray(item['mesh_to_physical_link'], dtype=float))
    return result


def author_motion(stage, bindings, body_labels, body_q, sequence) -> dict:
    """Override only referenced mesh transforms, never meshes, joints or physics."""
    from pxr import Usd, UsdGeom
    from humanoid_newton.rendering.episode_render import to_gf

    tracks = mesh_world_tracks(bindings, body_labels, body_q)
    for item, track in zip(bindings, tracks):
        prim = stage.GetPrimAtPath(item['stage_mesh'])
        xform = UsdGeom.Xformable(prim)
        xform.ClearXformOpOrder()
        op = xform.AddTransformOp(opSuffix='physical_mesh_pose')
        # Mesh-level reset disconnects incompatible source default body/finger
        # frames while preserving material subsets and every source vertex.
        xform.SetResetXformStack(True)
        for code, frame in enumerate(sequence):
            op.Set(to_gf(track[frame]), Usd.TimeCode(code))
    return dict(animated_meshes=len(tracks), measured_pose_frames=len(body_q),
                authored_time_codes=len(sequence), physics_steps=0)
