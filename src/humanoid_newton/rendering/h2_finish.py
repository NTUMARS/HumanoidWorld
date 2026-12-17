"""Material and shading-normal H2/Sharpa display overrides using the existing G1 resources.

The canonical H2 USD already contains the shell/motor face partitions and
separate Sharpa fingertip elastomers. Rebind its eight authored materials and
hide the registered marks (the embossed Unitree lettering); never duplicate its
meshes or apply G1-specific body, camera or hand geometry.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file
from .g1_finish import RUBBER, RUBBER_PREVIEW, make_finish_material
from .mjcf_visuals import ANODIZED_MDL, G1_MDL_FINISHES


def load_finish_profile() -> dict:
    path = asset_file('robot:h2_sharpa', 'visual_finish')
    profile = json.loads(path.read_text())
    if profile.get('schema_version') != 1 or not profile.get('material_finishes'):
        raise ValueError(f'Invalid H2 material finish profile: {path}')
    if set(profile['material_finishes'].values()) - {'light', 'dark', 'rubber'}:
        raise ValueError('H2 finish profile must reuse light/dark/rubber shared presets')
    overrides = profile.get('finish_overrides', {})
    if set(overrides) - {'light', 'dark'}:
        raise ValueError('H2 wear overrides are limited to the shared aluminium finishes')
    scalar_inputs = {'scratches', 'scratches_bump_strength', 'smudges', 'wear', 'abrasion', 'dirt_weight'}
    for finish, definition in overrides.items():
        if set(definition) - {'mdl', 'preview'}:
            raise ValueError(f'Unknown H2 finish override group: {finish}')
        for key, value in definition.get('mdl', {}).items():
            if key in scalar_inputs:
                valid = isinstance(value, (int, float)) and np.isfinite(value) and 0. <= value <= 1.
            elif key in {'color_1', 'texture_scale'}:
                expected = 3 if key == 'color_1' else 2
                values = np.asarray(value, dtype=np.float64)
                valid = values.shape == (expected,) and np.isfinite(values).all() and (values >= 0.).all()
                if key == 'texture_scale':
                    valid = valid and (values > 0.).all()
            else:
                valid = False
            if not valid:
                raise ValueError(f'Invalid H2 MDL override: {finish}/{key}')
        if set(definition.get('preview', {})) - {'diffuseColor', 'roughness', 'metallic'}:
            raise ValueError(f'Unknown H2 preview override: {finish}')
    uv = profile.get('wear_uv', {})
    if uv and (uv.get('projection') != 'body_local_box' or uv.get('coordinates') != 'metres'
               or not np.allclose(np.asarray(uv.get('mdl_texture_scale')) * uv.get('scratch_lookup_scale', 0.),
                                  uv.get('scratch_repeat_m', 0.))):
        raise ValueError('H2 wear UVs must use the registered physical scratch scale')
    smooth = profile.get('smooth_normals', {})
    if smooth and (set(smooth) - {'crease_angle_deg', 'notes'}
                   or not 0. < float(smooth.get('crease_angle_deg', 0.)) < 180.):
        raise ValueError('H2 smooth normals need only a crease angle between 0 and 180 degrees')
    for mesh, ranges in profile.get('erased_marks', {}).get('meshes', {}).items():
        if (not mesh.startswith('/H2/') or not ranges
                or any(len(pair) != 2 or not 0 <= pair[0] <= pair[1] for pair in ranges)
                or any(left[1] >= right[0] for left, right in zip(ranges, ranges[1:]))):
            raise ValueError(f'Invalid H2 erased mark: {mesh}')
    return profile


def preview_parameters(finish: str, *, profiled: bool = False) -> dict:
    """Shared G1 fallback, optionally with the registered H2-only colour/roughness."""
    if finish == 'rubber':
        return dict(RUBBER_PREVIEW)
    if finish not in ('light', 'dark'):
        raise ValueError(f'Unknown H2 material finish: {finish}')
    values = {'diffuseColor': tuple(G1_MDL_FINISHES[finish == 'light'][1]['color_1']),
              'roughness': .4, 'metallic': .35 if finish == 'light' else 0.}
    if profiled:
        values.update(load_finish_profile().get('finish_overrides', {}).get(finish, {}).get('preview', {}))
        values['diffuseColor'] = tuple(values['diffuseColor'])
    return values


def _apply_finish_overrides(stage, material, finish: str, profile: dict) -> None:
    """Author H2 inputs on the existing shared shader nodes; leave G1 defaults alone."""
    from pxr import Gf, Sdf, UsdShade

    definition = profile.get('finish_overrides', {}).get(finish, {})
    mdl = UsdShade.Shader(stage.GetPrimAtPath(material.GetPath().AppendChild('mdl')))
    surface = UsdShade.Shader(stage.GetPrimAtPath(material.GetPath().AppendChild('surface')))
    for key, value in definition.get('mdl', {}).items():
        if key == 'color_1':
            kind, value = Sdf.ValueTypeNames.Color3f, Gf.Vec3f(*value)
        elif key == 'texture_scale':
            kind, value = Sdf.ValueTypeNames.Float2, Gf.Vec2f(*value)
        else:
            kind, value = Sdf.ValueTypeNames.Float, float(value)
        mdl.CreateInput(key, kind).Set(value)
    for key, value in definition.get('preview', {}).items():
        kind = Sdf.ValueTypeNames.Color3f if key == 'diffuseColor' else Sdf.ValueTypeNames.Float
        surface.CreateInput(key, kind).Set(Gf.Vec3f(*value) if key == 'diffuseColor' else float(value))


def _author_wear_uvs(stage, root, profile: dict) -> dict:
    """Project face UVs in actual rigid-body-local metres, not inconsistent CAD UVs.

    This changes only a derived display primvar. Mesh points, face indices,
    source material subsets, body frames and physics remain untouched.
    """
    from pxr import Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, Vt

    definition = profile.get('wear_uv', {})
    if not definition:
        return {'meshes': 0, 'coordinates_changed': False}
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    projected = []
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh) or '/visuals/' not in str(prim.GetPath()):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == 'invisible' or mesh.ComputePurpose() == 'guide':
            continue
        materials = [UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]]
        materials.extend(UsdShade.MaterialBindingAPI(subset.GetPrim()).ComputeBoundMaterial()[0]
                         for subset in UsdGeom.Subset.GetGeomSubsets(mesh, elementType='face', familyName='materialBind'))
        finishes = {profile['material_finishes'].get(material.GetPrim().GetName())
                    for material in materials if material}
        if not finishes & {'light', 'dark'}:
            continue
        body = prim.GetParent()
        while body and body != root and not body.HasAPI(UsdPhysics.RigidBodyAPI):
            body = body.GetParent()
        if not body or body == root:
            raise ValueError(f'H2 visual has no owning rigid body: {prim.GetPath()}')
        relative, _ = cache.ComputeRelativeTransform(prim, body)
        transform = np.asarray(relative, dtype=np.float64).T
        points = np.asarray(mesh.GetPointsAttr().Get(), dtype=np.float64)
        points = points @ transform[:3, :3].T + transform[:3, 3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int64)
        corners = points[indices]
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        following = np.arange(len(indices)) + 1
        following[np.cumsum(counts) - 1] = starts
        normals = np.add.reduceat(np.cross(corners, corners[following]), starts, axis=0)
        axes = np.argmax(np.abs(normals), axis=1)
        signs = np.where(normals[np.arange(len(counts)), axes] < 0., -1., 1.)
        axes, signs = np.repeat(axes, counts), np.repeat(signs, counts)
        coordinates = corners[:, [1, 2]] * np.stack([signs, np.ones(len(signs))], axis=1)
        for axis, projection, sign in ((1, [0, 2], -1.), (2, [0, 1], 1.)):
            selected = axes == axis
            coordinates[selected] = corners[selected][:, projection] * np.stack(
                [sign * signs[selected], np.ones(int(selected.sum()))], axis=1)
        coordinates = coordinates.astype(np.float32)
        primvar = UsdGeom.PrimvarsAPI(prim).CreatePrimvar('st', Sdf.ValueTypeNames.TexCoord2fArray,
                                                       UsdGeom.Tokens.faceVarying)
        primvar.BlockIndices()
        primvar.Set(Vt.Vec2fArray.FromNumpy(coordinates))
        projected.append(str(prim.GetPath()))
    return {'meshes': len(projected), 'coordinates_changed': bool(projected),
            'projection': definition['projection'], 'coordinates': definition['coordinates'],
            'scratch_repeat_m': definition['scratch_repeat_m'], 'mesh_paths': projected}


def crease_normals(points, counts, indices, reference, crease_angle_deg: float) -> np.ndarray:
    """Face-varying normals averaged over welded neighbours within the crease angle.

    The source is unwelded triangle soup with mostly per-face normals, which
    renders curved shells as visible facets. Corners at the same position are
    welded (one millionth of the mesh diagonal), each corner averages the
    area-weighted normals of faces at that position whose normal lies within
    the crease angle of its own face, and sharper CAD edges stay hard. Face
    orientation follows the source normals.
    """
    points = np.asarray(points, dtype=np.float64)
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    corners = points[indices]
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    following = np.arange(len(indices)) + 1
    following[np.cumsum(counts) - 1] = starts
    area = np.add.reduceat(np.cross(corners, corners[following]), starts, axis=0)  # 2x area, Newell
    reference = np.asarray(reference, dtype=np.float64)
    if reference.shape == corners.shape:
        flip = (np.add.reduceat(reference, starts, axis=0) * area).sum(axis=1) < 0.
        area[flip] *= -1.
    length = np.linalg.norm(area, axis=1)
    unit = area / np.maximum(length, 1.e-30)[:, None]
    face = np.repeat(np.arange(len(counts)), counts)
    diagonal = float(np.linalg.norm(np.ptp(points, axis=0))) or 1.
    _, vertex = np.unique(np.round(corners / (diagonal * 1.e-6)).astype(np.int64), axis=0, return_inverse=True)
    vertex = vertex.reshape(-1)
    order = np.argsort(vertex, kind='stable')
    group_start = np.flatnonzero(np.r_[True, vertex[order][1:] != vertex[order][:-1]])
    group_size = np.diff(np.r_[group_start, len(order)])
    size = np.repeat(group_size, group_size)
    first = np.repeat(group_start, group_size)
    left = np.repeat(np.arange(len(order)), size)
    right = np.repeat(first, size) + np.arange(len(left)) - np.repeat(np.cumsum(size) - size, size)
    a, b = order[left], order[right]
    keep = (unit[face[a]] * unit[face[b]]).sum(axis=1) >= np.cos(np.radians(crease_angle_deg))
    normals = np.zeros_like(corners)
    np.add.at(normals, a[keep], area[face[b[keep]]])
    norm = np.linalg.norm(normals, axis=1)
    degenerate = norm < 1.e-30
    normals[~degenerate] /= norm[~degenerate, None]
    if reference.shape == corners.shape:
        # Sliver faces (about 1e-9 m^2) have a noise normal; keep the source one.
        source = np.add.reduceat(reference, starts, axis=0)
        source /= np.maximum(np.linalg.norm(source, axis=1), 1.e-30)[:, None]
        degenerate |= np.repeat((unit * source).sum(axis=1) < np.cos(np.radians(crease_angle_deg)), counts)
    # Zero-area or noisy faces have no direction of their own: keep the source normal.
    fallback = reference[degenerate] if reference.shape == corners.shape else np.zeros((int(degenerate.sum()), 3))
    length = np.linalg.norm(fallback, axis=1)
    fallback[length < 1.e-30] = (0., 0., 1.)
    normals[degenerate] = fallback / np.maximum(np.linalg.norm(fallback, axis=1), 1.e-30)[:, None]
    return normals.astype(np.float32)


def _author_smooth_normals(stage, root, profile: dict) -> dict:
    """Replace per-face shading normals in the derived overlay; points and faces stay."""
    from pxr import Usd, UsdGeom, Vt

    definition = profile.get('smooth_normals', {})
    if not definition:
        return {'meshes': 0}
    angle = float(definition['crease_angle_deg'])

    def flat_faces(values, counts, starts):
        spread = np.abs(values - np.repeat(values[starts], counts, axis=0)).max(axis=1)
        return int((np.maximum.reduceat(spread, starts) < 1.e-4).sum())

    meshes = faces = flat_before = flat_after = 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh) or '/visuals/' not in str(prim.GetPath()):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == 'invisible' or mesh.ComputePurpose() == 'guide':
            continue
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get(), dtype=np.int64)
        reference = np.asarray(mesh.GetNormalsAttr().Get() or [], dtype=np.float64)
        if mesh.GetNormalsInterpolation() != UsdGeom.Tokens.faceVarying or len(reference) != counts.sum():
            reference = np.zeros((0, 3))
        normals = crease_normals(mesh.GetPointsAttr().Get(), counts, mesh.GetFaceVertexIndicesAttr().Get(),
                                 reference, angle)
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        if len(reference):
            flat_before += flat_faces(reference, counts, starts)
        flat_after += flat_faces(normals, counts, starts)
        mesh.GetNormalsAttr().Set(Vt.Vec3fArray.FromNumpy(normals))
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)
        meshes += 1
        faces += len(counts)
    return {'meshes': meshes, 'faces': faces, 'crease_angle_deg': angle,
            'flat_shaded_faces_before': flat_before, 'flat_shaded_faces_after': flat_after}


def _erase_marks(stage, root_path: str, profile: dict) -> dict:
    """Hide the registered mark faces (holeIndices) and drop them from the material subsets; geometry stays.

    OVRTX ignores every material subset of a mesh when a subset is empty or holds hole faces (the whole mesh then
    renders in one fallback material), so the faces leave every subset and a subset left empty is deactivated.
    """
    from pxr import UsdGeom
    erased = {}
    for source_path, ranges in profile.get('erased_marks', {}).get('meshes', {}).items():
        path = root_path + source_path.removeprefix('/H2')
        mesh = UsdGeom.Mesh(stage.GetPrimAtPath(path))
        if not mesh:
            raise ValueError(f'H2 mesh with erased marks is absent: {path}')
        faces = np.concatenate([np.arange(first, last + 1) for first, last in ranges])
        if faces[-1] >= len(mesh.GetFaceVertexCountsAttr().Get()):
            raise ValueError(f'H2 erased mark faces exceed the faces of {path}')
        mesh.CreateHoleIndicesAttr(np.union1d(np.asarray(mesh.GetHoleIndicesAttr().Get() or [], np.int64),
                                              faces).tolist())
        emptied = []
        for child in mesh.GetPrim().GetChildren():
            if child.GetTypeName() == 'GeomSubset':
                subset = UsdGeom.Subset(child)
                indices = np.setdiff1d(np.asarray(subset.GetIndicesAttr().Get(), dtype=np.int64), faces)
                subset.GetIndicesAttr().Set(indices.tolist())
                if not len(indices):
                    child.SetActive(False)
                    emptied.append(child.GetName())
        erased[source_path] = dict(hidden_faces=int(len(faces)), deactivated_empty_subsets=emptied)
    return erased


def finish_dependencies() -> dict:
    """Fingerprint canonical geometry, profile, shared shader code and texture resources."""
    from . import g1_finish, mjcf_visuals
    files = {Path(__file__).resolve(), Path(g1_finish.__file__).resolve(), Path(mjcf_visuals.__file__).resolve(),
             asset_file('robot:h2_sharpa', 'visual_usd'), asset_file('robot:h2_sharpa', 'visual_finish'),
             REPO_ROOT / 'assets/robots/h2_sharpa/asset.json'}
    files.update(path for path in ANODIZED_MDL.parent.rglob('*') if path.is_file())
    files.update(path for path in RUBBER.rglob('*') if path.is_file())
    hashes = {}
    for path in sorted(files):
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[str(path.relative_to(REPO_ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'files': hashes, 'renderer_modules': ['OmniPBR.mdl'],
            'geometry_source': str(asset_file('robot:h2_sharpa', 'visual_usd').relative_to(REPO_ROOT))}


def apply_h2_finish(stage, root_path='/H2') -> dict:
    """Override material shaders only on an already referenced canonical H2 USD.

    Author into the caller's edit layer. Source face indices, transforms,
    original material assignments, physics and cameras remain unchanged.
    """
    from pxr import Sdf, Usd, UsdShade
    root = stage.GetPrimAtPath(root_path)
    if not root:
        raise ValueError(f'H2 display root is absent: {root_path}')
    profile = load_finish_profile()
    material_paths = []
    for name, finish in profile['material_finishes'].items():
        path = Sdf.Path(root_path).AppendChild('Looks').AppendChild(name)
        material = UsdShade.Material(stage.GetPrimAtPath(path))
        if not material:
            raise ValueError(f'Canonical H2 material is absent: {path}')
        material = make_finish_material(stage, path, finish)
        _apply_finish_overrides(stage, material, finish, profile)
        # The upstream OmniPBR connects all three MDL terminals to one node.
        # Keep only the display surface; the shared finish has no volume or displacement shader.
        material.CreateDisplacementOutput('mdl').GetAttr().ClearConnections()
        material.CreateVolumeOutput('mdl').GetAttr().ClearConnections()
        material_paths.append(str(path))
    repaired = 0
    for prim in Usd.PrimRange(root):
        if '/visuals/' in str(prim.GetPath()) and prim.GetRelationship('material:binding'):
            if not prim.HasAPI(UsdShade.MaterialBindingAPI):
                UsdShade.MaterialBindingAPI.Apply(prim)
                repaired += 1
    wear_uv = _author_wear_uvs(stage, root, profile)
    smooth_normals = _author_smooth_normals(stage, root, profile)
    erased_marks = _erase_marks(stage, root_path, profile)
    return {'materials': material_paths, 'binding_api_repairs': repaired,
            'source_face_partitions_preserved': not erased_marks, 'geometry_changed': False,
            'erased_marks': erased_marks,
            'material_finishes': profile['material_finishes'],
            'finish_overrides': profile.get('finish_overrides', {}), 'wear_uv': wear_uv,
            'smooth_normals': smooth_normals}


def prepare_h2_finish_overlay(output: Path) -> dict:
    """Write a small referenced material overlay and its dependency receipt on the CPU."""
    from pxr import Usd, UsdGeom
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    source = asset_file('robot:h2_sharpa', 'visual_usd')
    profile = load_finish_profile()
    if hashlib.sha256(source.read_bytes()).hexdigest() != profile['source_visual_sha256']:
        raise ValueError('Canonical H2 source hash changed; review its face/material partitions')
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateNew(str(output))
    # The source's authored body/mesh coordinates are Z-up metres despite its
    # Y-up/centimetre metadata. Correct display metadata without transforming
    # geometry, joints or recorded body coordinates.
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/H2')
    root.GetPrim().GetReferences().AddReference(str(source), '/H2')
    stage.SetDefaultPrim(root.GetPrim())
    report = apply_h2_finish(stage)
    dependencies = finish_dependencies()
    stage.GetRootLayer().customLayerData = {'h2_finish_dependencies': json.dumps(dependencies, sort_keys=True)}
    stage.GetRootLayer().Save()
    report.update(layer=str(output), dependencies=dependencies,
                  source_sha256=profile['source_visual_sha256'], gpu_initialized=False)
    output.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    return report
