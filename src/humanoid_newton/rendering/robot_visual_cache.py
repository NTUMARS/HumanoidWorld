"""G1 display layers, shared by offline episode stages: the registered display asset or a content-addressed cache.

Only the canonical ``attach_mjcf_visuals`` output is stored: mesh/material/camera display geometry, with no
episode transforms or task state. The referencing episode layer owns every recorded body pose. USD 25.05
references compose this geometry without copying it and permit those stronger per-episode transform opinions.

The registered display asset (the finished robot appearance is a delivered asset, so everyone
renders the same robot) is the same layer written with repository-relative asset paths by
``infra/assets/build_g1_display_usd.py`` and delivered through the G1 runtime release. It is used whenever its
recorded display key equals the key of the current display sources (the MJCF's visual content, the display code,
materials, camera mounts); otherwise the local cache is built and a notice names the stale or missing asset.
"""
from __future__ import annotations

import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

from humanoid_newton.runtime.fixtures import sha256
from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file, asset_manifest, asset_metadata

CACHE_ROOT = REPO_ROOT / 'cache/robot_visuals'
LAYER_ROOT = '/G1'
SCHEMA_VERSION = 1
ROBOT_ASSET = 'robot:g1'
DISPLAY_FIELD = 'display_usd'
DISPLAY_RECORD = 'g1_display'
DISPLAY_SCHEMA = 1
DISPLAY_GENERATOR = 'infra/assets/build_g1_display_usd.py'
# The display reads only the manifest's camera mounts (and the files it names, hashed on their own), so manifest
# edits elsewhere (hand response, reach profiles) do not make the delivered display stale.
_MANIFEST_SOURCES = {'assets/robots/g1/asset.json', 'assets/index.json'}
_notices = set()


def _mjcf_dependencies(source: Path) -> set[Path]:
    """The XML/include tree and its file-backed assets (paths follow MJCF's compiler directories)."""
    documents = {}

    def read(path):
        path = path.resolve()
        if path in documents:
            return
        root = documents[path] = ET.parse(path).getroot()
        for include in root.iter('include'):
            read(path.parent / include.attrib['file'])

    read(source)
    compiler = {}
    for root in documents.values():
        for item in root.iter('compiler'):
            compiler.update(item.attrib)
    files = set(documents)
    for root in documents.values():
        for item in root.iter():
            if item.tag not in ('mesh', 'texture', 'hfield', 'skin'):
                continue
            directory = compiler.get('meshdir' if item.tag == 'mesh' else 'texturedir',
                                     compiler.get('assetdir', '')) if item.tag in ('mesh', 'texture') else ''
            for key, value in item.attrib.items():
                if key != 'file' and not (item.tag == 'texture' and key.startswith('file')):
                    continue
                path = Path(value)
                if compiler.get('strippath') == 'true':
                    path = Path(path.name)
                files.add((source.parent / directory / path).resolve())
    return files


def _visual_dependencies() -> tuple[set[Path], list[str]]:
    """Registered camera files and local display resources, including USD reference/texture dependencies.

    Resource directories are fingerprinted recursively: the MDL files refer to adjacent textures which USD's
    dependency discovery does not traverse. Renderer-provided OmniPBR/OmniGlass modules are resolved by OVRTX,
    not local project files; their identifiers and the installed USD/MuJoCo versions enter the cache key.
    """
    from pxr import UsdUtils
    from . import camera_mounts, g1_finish, mjcf_visuals

    files = {Path(__file__).resolve(), Path(camera_mounts.__file__).resolve(),
             Path(g1_finish.__file__).resolve(), Path(mjcf_visuals.__file__).resolve(),
             REPO_ROOT / 'assets/robots/g1/asset.json', REPO_ROOT / 'assets/index.json',
             mjcf_visuals.ANODIZED_MDL, g1_finish.PALM_WAVE}
    directories = {g1_finish.INSPIRE_OFFICIAL, g1_finish.RUBBER, g1_finish.PALM_WAVE.parent,
                   mjcf_visuals.ANODIZED_MDL.parent}
    for field in ('head_camera_bracket_stl', 'chest_camera_bracket_stl', 'd455_usd'):
        files.add(asset_file('robot:g1', field))
    renderer_modules = set()

    def local_dependency(layer, dependency):
        # These bare identifiers belong to the renderer's MDL search path, not to the asset's directory.
        if dependency.assetPath in {'OmniPBR.mdl', 'OmniGlass.mdl'}:
            renderer_modules.add(dependency.assetPath)
            return UsdUtils.DependencyInfo('')
        return dependency

    layers, assets, unresolved = UsdUtils.ComputeAllDependencies(
        str(asset_file('robot:g1', 'd455_usd')), processingFunc=local_dependency)
    files.update(Path(layer.realPath) for layer in layers)
    for asset in assets:
        path = Path(asset)
        files.add(path)
        if path.suffix.lower() == '.mdl':
            directories.add(path.parent)
    if unresolved:
        raise FileNotFoundError('Unresolved G1 visual dependencies: ' + ', '.join(sorted(unresolved)))
    for directory in directories:
        # Optional historical aligned-hand displays are represented even when their directory is absent.
        files.update(path.resolve() for path in Path(directory).rglob('*') if path.is_file())
    return files, sorted(renderer_modules)


def _fingerprint(source: Path) -> dict:
    import mujoco
    from pxr import Usd

    visual_files, unresolved = _visual_dependencies()
    files = _mjcf_dependencies(source) | visual_files
    hashes = {}
    for path in sorted(files):
        before = path.stat()
        hashes[str(path)] = sha256(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise RuntimeError(f'Robot visual source changed while fingerprinting: {path}')
    versions = {}
    for package in ('ovrtx', 'numpy', 'scipy', 'trimesh'):
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = None
    return dict(schema_version=SCHEMA_VERSION, source=str(source), files=hashes,
                renderer_modules=unresolved, usd_version=Usd.GetVersion(), mujoco_version=mujoco.__version__,
                package_versions=versions)


def _read_layer(path: Path, key: str):
    from pxr import Sdf

    layer = Sdf.Layer.FindOrOpen(str(path))
    record = json.loads(layer.customLayerData['robot_visual_cache'])
    if record['key'] != key or layer.defaultPrim != LAYER_ROOT.lstrip('/'):
        raise ValueError(f'Invalid robot visual cache: {path}')
    layer.SetPermissionToEdit(False)
    return record['body_names']


def _visual_signature(robot) -> str:
    """Hash of everything the display reads from a compiled MJCF: the body tree and joint frames, and the visual
    group-1 mesh geoms in order with their mesh data, frames and colours. Geom indices and collision geoms are left
    out, so the controller MJCF and its sole-collision variants share one display."""
    import numpy as np

    digest = hashlib.sha256()

    def add(*values):
        for value in values:
            digest.update(np.ascontiguousarray(value).tobytes() if isinstance(value, np.ndarray) else repr(value).encode())

    for body in range(robot.nbody):
        add(robot.body(body).name, robot.body(int(robot.body_parentid[body])).name, robot.body_pos[body],
            robot.body_quat[body])
    for joint in range(robot.njnt):
        add(robot.body(int(robot.jnt_bodyid[joint])).name, int(robot.jnt_type[joint]), robot.jnt_pos[joint],
            robot.jnt_axis[joint])
    for geom in range(robot.ngeom):
        if robot.geom_group[geom] != 1:
            continue
        mesh = int(robot.geom_dataid[geom])
        material = int(robot.geom_matid[geom])
        add(robot.body(int(robot.geom_bodyid[geom])).name, int(robot.geom_type[geom]), robot.geom_pos[geom],
            robot.geom_quat[geom], robot.mat_rgba[material] if material >= 0 else robot.geom_rgba[geom])
        if mesh >= 0:
            vert, face = int(robot.mesh_vertadr[mesh]), int(robot.mesh_faceadr[mesh])
            nvert, nface = int(robot.mesh_vertnum[mesh]), int(robot.mesh_facenum[mesh])
            normal, nnormal = int(robot.mesh_normaladr[mesh]), int(robot.mesh_normalnum[mesh])
            add(robot.mesh(mesh).name, robot.mesh_vert[vert:vert + nvert], robot.mesh_face[face:face + nface],
                robot.mesh_facenormal[face:face + nface], robot.mesh_normal[normal:normal + nnormal])
    return digest.hexdigest()


def display_sources(robot) -> dict:
    """Machine-independent record of the display inputs: repository-relative source hashes, the MJCF's visual
    signature and the camera mounts."""
    files, renderer_modules = _visual_dependencies()
    sources = {}
    for path in sorted(files):
        relative = path.resolve().relative_to(REPO_ROOT).as_posix()  # raises for a source outside the repository
        if relative not in _MANIFEST_SOURCES:
            sources[relative] = sha256(path)
    return dict(schema_version=DISPLAY_SCHEMA, visual_model=_visual_signature(robot), sources=sources,
                camera_mounts=asset_metadata(ROBOT_ASSET)['camera_mounts'], renderer_modules=renderer_modules)


def display_key(sources: dict) -> str:
    return hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()


def _notice(message: str) -> None:
    if message not in _notices:
        _notices.add(message)
        print(f'[robot display] {message}', flush=True)


def display_path() -> Path | None:
    """Where the registered display asset belongs (it may not be installed yet)."""
    relative = asset_manifest(ROBOT_ASSET)['files'].get(DISPLAY_FIELD)
    if relative is None:
        return None
    path = (REPO_ROOT / relative).resolve()
    if not path.is_relative_to(REPO_ROOT):
        raise ValueError(f'Display asset path leaves the repository: {relative}')
    return path


def registered_display_layer(mjcf) -> tuple[Path, list[str]] | None:
    """The registered display asset if it was built from the current display sources, else None with a notice."""
    import mujoco
    from pxr import Sdf

    path = display_path()
    if path is None:
        return None
    relative = path.relative_to(REPO_ROOT)
    if not path.is_file():
        _notice(f'{relative} is not installed (bash install.sh); using the local display cache')
        return None
    layer = Sdf.Layer.FindOrOpen(str(path))
    record = json.loads(layer.customLayerData.get(DISPLAY_RECORD, 'null') or 'null')
    robot = mujoco.MjModel.from_xml_path(str(mjcf))
    current = display_sources(robot)
    if not record or record.get('key') != display_key(current):
        recorded = (record or {}).get('sources', {})
        changed = sorted(name for name in set(recorded.get('sources', {})) | set(current['sources'])
                         if recorded.get('sources', {}).get(name) != current['sources'].get(name))
        if recorded.get('visual_model') != current['visual_model']:
            changed.insert(0, 'MJCF visual geometry')
        if recorded.get('camera_mounts') != current['camera_mounts']:
            changed.insert(0, 'camera mounts')
        _notice(f'{relative} is stale ({", ".join(changed[:6]) or "record"} changed); using the local display cache. '
                f'Rebuild it with {DISPLAY_GENERATOR} and publish the G1 runtime release')
        return None
    body_names = [robot.body(body).name for body in range(1, robot.nbody)]
    if record['body_names'] != body_names or layer.defaultPrim != LAYER_ROOT.lstrip('/'):
        raise ValueError(f'Registered robot display does not match the MJCF bodies: {path}')
    layer.SetPermissionToEdit(False)
    return path, body_names


def _relative_asset_paths(layer, directory: Path) -> None:
    """Rewrite the display's absolute repository paths relative to the layer, so the delivered file is portable."""
    from pxr import UsdUtils

    directory = directory.resolve()

    def relative(asset):
        if not asset or not Path(asset).is_absolute():
            return asset
        target = Path(asset).resolve()
        if not target.is_relative_to(REPO_ROOT):
            raise ValueError(f'Robot display depends on a file outside the repository: {asset}')
        return Path(os.path.relpath(target, directory)).as_posix()

    UsdUtils.ModifyAssetPaths(layer, relative)


def display_asset_paths(path) -> list[str]:
    """Every asset path authored in a display layer (references, MDL sources, textures)."""
    from pxr import Sdf, UsdUtils

    found = []
    layer = Sdf.Layer.OpenAsAnonymous(str(path))

    def collect(asset):
        found.append(asset)
        return asset

    UsdUtils.ModifyAssetPaths(layer, collect)
    return found


def build_display_asset(mjcf, output) -> dict:
    """Write the registered display asset: the canonical display layer with relative asset paths and its display key.
    An explicit offline asset operation (``infra/assets/build_g1_display_usd.py``)."""
    import mujoco
    from pxr import Usd, UsdGeom
    from .mjcf_visuals import attach_mjcf_visuals

    source, output = Path(mjcf).resolve(), Path(output).resolve()
    robot = mujoco.MjModel.from_xml_path(str(source))
    sources = display_sources(robot)
    key = display_key(sources)
    body_names = [robot.body(body).name for body in range(1, robot.nbody)]
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f'.{output.stem}_', suffix='.usdc', dir=output.parent)
    os.close(descriptor)
    temporary = Path(temporary)
    temporary.unlink()
    stage = None
    try:
        stage = Usd.Stage.CreateNew(str(temporary))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, LAYER_ROOT).GetPrim())
        attach_mjcf_visuals(stage, LAYER_ROOT, robot)
        if display_sources(robot) != sources:
            raise RuntimeError('Robot display sources changed while building the display asset; retry')
        layer = stage.GetRootLayer()
        _relative_asset_paths(layer, output.parent)
        layer.customLayerData = {DISPLAY_RECORD: json.dumps(dict(
            key=key, body_names=body_names, mjcf=source.relative_to(REPO_ROOT).as_posix(), generator=DISPLAY_GENERATOR,
            sources=sources), sort_keys=True)}
        layer.Save()
        stage = None
        absolute = [asset for asset in display_asset_paths(temporary) if Path(asset).is_absolute()]
        if absolute:
            raise ValueError(f'Display asset kept absolute paths: {absolute[:3]}')
        temporary.chmod(0o644)
        os.replace(temporary, output)
    finally:
        stage = None
        temporary.unlink(missing_ok=True)
    return dict(path=output.relative_to(REPO_ROOT).as_posix(), key=key, bodies=len(body_names))


def robot_visual_layer(mjcf, *, cache_dir=None) -> tuple[Path, list[str]]:
    """Return one immutable display layer and its MJCF body names: the registered display asset when it matches
    the current display sources, else the derived local cache; never run a physics simulation."""
    import mujoco
    from pxr import Usd, UsdGeom
    from .mjcf_visuals import attach_mjcf_visuals

    source = Path(mjcf).resolve()
    registered = registered_display_layer(source)
    if registered is not None:
        return registered
    fingerprint = _fingerprint(source)
    key = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest()
    directory = Path(cache_dir) if cache_dir is not None else CACHE_ROOT
    directory.mkdir(parents=True, exist_ok=True)
    path = directory.resolve() / f'g1_{key}.usdc'
    if path.exists():
        return path, _read_layer(path, key)

    descriptor, temporary = tempfile.mkstemp(prefix=f'.g1_{key}_', suffix='.usdc', dir=directory)
    os.close(descriptor)
    temporary = Path(temporary)
    temporary.unlink()  # Usd.Stage.CreateNew creates the layer, rather than opening an empty file.
    stage = None
    try:
        robot = mujoco.MjModel.from_xml_path(str(source))
        body_names = [robot.body(body).name for body in range(1, robot.nbody)]
        stage = Usd.Stage.CreateNew(str(temporary))
        UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(stage, 1.)
        stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, LAYER_ROOT).GetPrim())
        attach_mjcf_visuals(stage, LAYER_ROOT, robot)
        # Do not publish a mixture if an agent edits the MJCF, meshes, mounts or visual code during the build.
        if _fingerprint(source) != fingerprint:
            raise RuntimeError('Robot visual sources changed during cache generation; retry with the new sources')
        stage.GetRootLayer().customLayerData = {
            'robot_visual_cache': json.dumps(dict(key=key, body_names=body_names, sources=fingerprint), sort_keys=True)}
        stage.GetRootLayer().Save()
        stage = None
        temporary.chmod(0o444)
        os.replace(temporary, path)  # concurrent builders can only publish complete layers of the same content key
    finally:
        stage = None
        temporary.unlink(missing_ok=True)
    return path, _read_layer(path, key)


def reference_robot_visuals(stage, root_path: str, mjcf, *, cache_dir=None) -> list[str]:
    """Reference the shared geometry; the caller authors recorded poses in its own stage's root layer."""
    from pxr import Sdf, UsdGeom

    path, body_names = robot_visual_layer(mjcf, cache_dir=cache_dir)
    root = UsdGeom.Xform.Define(stage, root_path).GetPrim()
    if not root.GetReferences().AddReference(str(path), Sdf.Path(LAYER_ROOT)):
        raise ValueError(f'Cannot reference robot visual cache: {path}')
    return body_names
