"""Offline render of one recorded episode: the head (``ego_view``) and chest D455 videos of the real G1 + INSPIRE
datasets, from the episode's ``states.jsonl`` and ``metadata.json``, through the project splat profile.

    from humanoid_newton.rendering.episode_render import render_episode
    render_episode('data/walk_to_target/demo_clean/episodes/0')   # bash scripts/hb.sh render walk_to_target demo_clean

Inputs (humanoid_newton.collect.recorder): ``states.jsonl``, one row per 30 Hz frame (frame_index, sim_time,
physics_step, stage, body_q N x 7 as x y z qx qy qz qw in Newton body order), and ``metadata.json``
(``SceneManager.metadata()``: body_labels, scene = the resolved scene definition with the task layout, robot_mjcf).

Outputs in the episode directory: ``<view>.mp4`` per view with exactly one image per states.jsonl row, h264 yuv420p
at ``fps`` with presentation times k / fps (the LeRobot export copies them unchanged), and ``cameras.json`` (per
view: resolution, K, mount, extrinsics, pitch, sources and notes; see robot_cameras.py). Both go to temporary names
and are moved into place only after every frame is encoded and each video is probed, so an interrupted render never
leaves a video that ``hb render`` would take as done. Stage and renderer log live in ``render_work/`` (removed after
a successful render unless ``keep_work``; kept for debugging when the render fails).

Pipeline:

1. ``compose_scene``: the recorded scene definition rebuilt on a USD stage the way the physics built it
   (runtime/project_catalog.build_project_scene on a CPU Newton builder, whose model is discarded: splat room, fixed
   and articulated props, lights), and a reference to the shared G1 display cache (the standard
   rendering/mjcf_visuals.py output: MJCF meshes in the vMaterials anodized finish, both official INSPIRE hands,
   the D455 mounts with their brackets; immutable layers in cache/robot_visuals/).
2. Every body takes its recorded pose relative to its USD parent (``body_locals``): time code c shows recorded frame
   ``splat_render.frame_sequence(N)[c]`` (16 warm-up codes repeating frame 0, then one per row); a body that never
   moves gets one value. Typeless group prims under the bodies are typed (engine/scene_objects.type_group_prims),
   else OVRTX leaves a frozen copy of a moved prop's meshes behind. Fixture lamps that follow the fixture's state (a
   microwave's oven lamp: ``hb:lamp:*`` attributes) take their on/off value per time code from the recorded poses of
   their switch and interlock bodies (``author_state_lamps``).
3. The views' cameras ride on the torso_link display prim (robot_cameras.py); one RenderProduct per view with the
   project profile (splat_render.apply_splat_render_profile: RealTimePathTracing 16 spp per step, no DLSS frame
   generation); no render setting is authored here.
4. ``splat_render.render_frames``: one renderer step per frame, CPU transform reads, warm-up frames rendered and
   dropped. Optional fixed world cameras (``world_cameras``) render beside the views for evidence (<name>.mp4).

Scope: rigid scenes (robot, rigid and articulated props from body_q, the splat room). Deformable displays (cloth and
cushion splats) are not ported: an episode that
carries their states is refused instead of being rendered with the garments frozen. A deformable display is one more
step in ``build_stage`` that authors time-sampled geometry on the same time codes, after the bodies.
"""
from __future__ import annotations

from fractions import Fraction
import json
import os
from pathlib import Path
import re
import shutil
import time

import numpy as np

from . import splat_render
from .robot_cameras import PARENT_BODY, VIEW_MOUNTS, cameras_record, view_colour_look

DATASET_VIEWS = ('ego_view', 'chest')
STATES_FILE, METADATA_FILE, CAMERAS_FILE = 'states.jsonl', 'metadata.json', 'cameras.json'
WORK_DIR = 'render_work'
STAGE_FILE = 'render.usdc'  # episode transforms/scene; shared G1 geometry is referenced from cache/robot_visuals/
ROBOT_ROOT = '/World/G1'  # G1 display prims: ROBOT_ROOT/<MJCF body>
ROBOT_SEGMENT = '/g1/'  # recorded robot body labels: <scene root>/g1/<MJCF body>
# A body whose local transform never leaves its first value by more than this (m; rotation matrix entries) is
# authored once instead of on every time code: 10 um / 1e-5 rad, invisible at any camera distance.
STATIC_TOLERANCE = 1e-5
DEFORMABLE_STATES = ('cloth_states.npz', 'cushion_states.npz')  # displays not ported yet (see the module docstring)
# garment_states.npz (rendering/garment_display.py) is drawn: the v2 garments as linen meshes
PROGRESS_EVERY_S = 30.


class EpisodeRenderError(RuntimeError):
    """The episode cannot be rendered as recorded (missing, inconsistent or unsupported inputs)."""


# -- inputs ------------------------------------------------------------------------------------------------------------
RAW_GRAY = 162  # the renderer's flat background where the Gaussian splats are missing (8-bit, raw)


def raw_gray_fraction(image) -> float:
    """Share of a raw render (float RGB 0..255) at the splatless flat grey."""
    a = np.asarray(image, np.float32)
    return float(((np.abs(a[..., 0] - a[..., 1]) < 4) & (np.abs(a[..., 1] - a[..., 2]) < 4)
                  & (np.abs(a[..., 0] - RAW_GRAY) < 12)).mean())


def raw_flat_fraction(image) -> float:
    """Share of a raw render (float RGB 0..255) that is exactly flat: 2 x 2 blocks of one neutral value. Where the
    Gaussian splats are missing the camera sees the dome, a constant: the grey of ``raw_gray_fraction`` under a
    uniform dome, black without one, two levels under a task's graded dome (layout.lighting dome_lower; a render
    without splats under a no-dome lighting comes out black and passes the grey check).
    Splats and lit meshes carry texture and sampling noise."""
    a = np.rint(np.asarray(image, np.float32)).astype(np.int16)
    same = ((a[:-1, :-1] == a[1:, :-1]) & (a[:-1, :-1] == a[:-1, 1:]) & (a[:-1, :-1] == a[1:, 1:])).all(-1)
    neutral = (np.abs(a[:-1, :-1, 0] - a[:-1, :-1, 1]) < 4) & (np.abs(a[:-1, :-1, 1] - a[:-1, :-1, 2]) < 4)
    return float((same & neutral).mean())


def read_episode(episode_dir) -> tuple[dict, list[dict], np.ndarray]:
    """metadata.json, the states.jsonl rows and their body poses (frames, bodies, 7), checked against each other."""
    episode_dir = Path(episode_dir)
    for name in (STATES_FILE, METADATA_FILE):
        if not (episode_dir / name).is_file():
            raise EpisodeRenderError(f'{episode_dir}: {name} missing (the recorder writes it per episode)')
    metadata = json.loads((episode_dir / METADATA_FILE).read_text())
    with (episode_dir / STATES_FILE).open() as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    if not rows:
        raise EpisodeRenderError(f'{episode_dir}: {STATES_FILE} has no rows')
    labels = metadata.get('body_labels') or []
    if not labels or len(set(labels)) != len(labels):
        raise EpisodeRenderError(f'{episode_dir}: {METADATA_FILE} needs unique body_labels')
    first = rows[0].get('frame_index')
    for k, row in enumerate(rows):
        if not isinstance(first, int) or row.get('frame_index') != first + k:
            raise EpisodeRenderError(f'{episode_dir}: {STATES_FILE} row {k} has frame_index '
                                     f'{row.get("frame_index")}, expected {first + k if isinstance(first, int) else 0}'
                                     ' (one row per frame, contiguous)')
    try:
        body_q = np.asarray([row['body_q'] for row in rows], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise EpisodeRenderError(f'{episode_dir}: {STATES_FILE} body_q rows are not N x 7 numbers ({exc})') from None
    if body_q.shape != (len(rows), len(labels), 7) or not np.isfinite(body_q).all():
        raise EpisodeRenderError(f'{episode_dir}: body_q has shape {body_q.shape}, expected '
                                 f'({len(rows)}, {len(labels)}, 7) finite values (x y z qx qy qz qw per body)')
    norms = np.linalg.norm(body_q[..., 3:], axis=-1)
    if np.abs(norms - 1.).max() > 1e-3:
        raise EpisodeRenderError(f'{episode_dir}: body_q quaternions are not unit (worst norm '
                                 f'{norms.flat[np.abs(norms - 1.).argmax()]:.6f})')
    return metadata, rows, body_q


def check_frame_clock(rows, fps: int, dt_s=None) -> None:
    """Rows must be consecutive frames at ``fps``: frame k is the physics tick round(k / (fps dt)), so its sim_time
    is within one physics step of t_0 + k / fps (half a frame when dt is unknown)."""
    try:
        times = np.asarray([row['sim_time'] for row in rows], dtype=float)
    except (KeyError, TypeError, ValueError):
        raise EpisodeRenderError(f'{STATES_FILE} rows need a numeric sim_time') from None
    tolerance = (float(dt_s) if dt_s else .5 / fps) + 1e-6
    error = np.abs(times - times[0] - np.arange(len(rows)) / fps)
    if error.max() > tolerance:
        k = int(error.argmax())
        raise EpisodeRenderError(f'{STATES_FILE} rows are not one per {fps} Hz frame: row {k} at sim_time '
                                 f'{times[k]:.4f} s, expected {times[0] + k / fps:.4f} s (tolerance {tolerance:.4f} s)')


def check_supported(episode_dir: Path, metadata: dict) -> list[str]:
    """Refuse what this renderer cannot show as recorded; returns notices for what it shows simplified."""
    definition = metadata.get('scene')
    if not isinstance(definition, dict) or 'compiler' not in definition:
        raise EpisodeRenderError(f'{episode_dir}: metadata.json scene is not a resolved scene definition (no '
                                 'compiler); episodes recorded by humanoid_newton.collect carry one')
    present = [name for name in DEFORMABLE_STATES if (episode_dir / name).exists()]
    if present:
        raise EpisodeRenderError(f'{episode_dir}: {", ".join(present)} present; deformable displays are not ported to '
                                 'the v2 renderer yet (reference: evaluation/runners/eai_route_walk_render.py)')
    notices = []
    if definition.get('soft_volumes'):
        notices.append('scene soft_volumes are shown undeformed (no soft-volume display yet)')
    if (episode_dir / 'soft_volume_states.npz').is_file():
        notices.append('recorded soft volumes shown as rigidly moving splat chunks (rendering/soft_volume_splats.py)')
    if (episode_dir / 'garment_states.npz').is_file():
        notices.append('recorded garments shown as linen meshes, not their scan splats (rendering/garment_display.py)')
    return notices


# -- pose math (column vectors; Gf uses row vectors) -------------------------------------------------------------------
def pose_matrices(poses) -> np.ndarray:
    """(..., 7) x y z qx qy qz qw -> (..., 4, 4) homogeneous transforms (column-vector convention)."""
    poses = np.asarray(poses, dtype=float)
    q = poses[..., 3:7] / np.linalg.norm(poses[..., 3:7], axis=-1, keepdims=True)
    x, y, z, w = np.moveaxis(q, -1, 0)
    m = np.zeros(poses.shape[:-1] + (4, 4))
    m[..., 0, 0], m[..., 0, 1], m[..., 0, 2] = 1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)
    m[..., 1, 0], m[..., 1, 1], m[..., 1, 2] = 2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)
    m[..., 2, 0], m[..., 2, 1], m[..., 2, 2] = 2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)
    m[..., :3, 3], m[..., 3, 3] = poses[..., :3], 1.
    return m


def to_gf(matrix):
    from pxr import Gf
    return Gf.Matrix4d(*map(float, np.asarray(matrix, dtype=float).T.ravel()))


def from_gf(matrix) -> np.ndarray:
    return np.array([[matrix[i][j] for j in range(4)] for i in range(4)], dtype=float).T


def _ancestor_body(label: str, bodies) -> str | None:
    path = label.rsplit('/', 1)[0]
    while path:
        if path in bodies:
            return path
        path = path.rsplit('/', 1)[0]
    return None


def body_locals(stage, labels, world) -> np.ndarray:
    """Local transforms (frames, bodies, 4, 4) that put the body prims ``labels`` at the world transforms ``world``
    (frames, bodies, 4, 4), relative to each prim's USD parent. A body nested in another body (a bin's lid) follows
    the nearest ancestor body's recorded pose through the static prims in between. Call before any body transform is
    written: the static transforms are read from the stage as composed."""
    from pxr import Usd, UsdGeom
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    index = {label: i for i, label in enumerate(labels)}
    local = np.empty_like(world)
    for i, label in enumerate(labels):
        prim = stage.GetPrimAtPath(label)
        if not prim:
            raise EpisodeRenderError(f'no display prim for recorded body {label}')
        parent = from_gf(cache.GetParentToWorldTransform(prim))
        ancestor = _ancestor_body(label, index)
        if ancestor is not None:
            static = from_gf(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ancestor)))
            parent = world[:, index[ancestor]] @ (np.linalg.inv(static) @ parent)
        local[:, i] = np.linalg.inv(parent) @ world[:, i]
    return local


def author_transforms(stage, labels, local, sequence) -> list[str]:
    """One transform op per body prim: a time sample on every time code c (recorded frame sequence[c]) when it moves,
    else one value. Returns the animated labels."""
    from pxr import Usd, UsdGeom
    from humanoid_newton.engine.scene_objects import type_group_prims
    animated = []
    for i, label in enumerate(labels):
        prim = stage.GetPrimAtPath(label)
        type_group_prims(prim)  # OVRTX does not carry a moved transform through typeless group prims
        if not prim.IsA(UsdGeom.Xformable):
            raise EpisodeRenderError(f'display prim {label} ({prim.GetTypeName() or "typeless"}) cannot take a pose')
        track = local[:, i]
        xformable = UsdGeom.Xformable(prim)
        xformable.ClearXformOpOrder()
        op = xformable.AddTransformOp(opSuffix='recorded_pose')
        if np.abs(track - track[0]).max() > STATIC_TOLERANCE:
            matrices = {}
            for code, frame in enumerate(sequence):
                if frame not in matrices:
                    matrices[frame] = to_gf(track[frame])
                op.Set(matrices[frame], Usd.TimeCode(code))
            animated.append(label)
        else:
            op.Set(to_gf(track[0]))
    return animated


LAMP_MARKER = 'hb:lamp:switchBody'
_AXES = {'X': np.array([1., 0., 0.]), 'Y': np.array([0., 1., 0.]), 'Z': np.array([0., 0., 1.])}


def relative_angle_deg(parent_world, child_world, axis) -> np.ndarray:
    """Per frame, the child body's rotation about ``axis`` (in the parent body's frame) relative to the parent, degrees:
    a hinge's angle from the two recorded body poses (frames, 4, 4), for bodies at rest aligned with each other."""
    r = np.swapaxes(parent_world[:, :3, :3], -1, -2) @ child_world[:, :3, :3]
    vee = np.stack([r[:, 2, 1] - r[:, 1, 2], r[:, 0, 2] - r[:, 2, 0], r[:, 1, 0] - r[:, 0, 1]], axis=-1)/2
    return np.degrees(np.arctan2(vee @ axis, (np.trace(r, axis1=1, axis2=2) - 1)/2))


def author_state_lamps(stage, labels, world, sequence) -> list[dict]:
    """Fixture lamps that light with the fixture's state (a microwave's oven lamp while its timer runs with the door
    shut). Every prim under a recorded body carrying ``hb:lamp:switchBody`` is a lamp: it is on, on a time code, while
    its switch body (a sibling of the lamp's body, by name) is turned past ``hb:lamp:switchOnAboveDeg`` about
    ``hb:lamp:switchAxis`` relative to the lamp's body and its interlock body (``hb:lamp:interlockBody``, if any) stays
    above ``hb:lamp:interlockClosedAboveDeg``. On, the lamp's ``hb:lamp:attribute`` (default ``inputs:intensity``, a
    light) takes ``hb:lamp:onValue`` (a light: ``hb:lamp:onIntensity``), off zero: e.g. an emissive shader's
    ``inputs:emissiveColor``, which RTPT shows on the frame (a light's bounce goes through its light cache and lags by
    seconds). ``world``: the recorded world transforms (frames, len(labels), 4, 4). Returns per lamp its path and the
    frames lit."""
    from pxr import Usd
    index = {label: i for i, label in enumerate(labels)}
    lamps = []
    for prim in stage.Traverse():
        marker = prim.GetAttribute(LAMP_MARKER)
        if not marker or not marker.HasAuthoredValue():
            continue
        path = str(prim.GetPath())
        body = _ancestor_body(path + '/_', index)
        if body is None:
            raise EpisodeRenderError(f'lamp {path} is under no recorded body')
        siblings = body.rsplit('/', 1)[0]

        def angle(name_attr, axis_attr):
            name = prim.GetAttribute(name_attr).Get()
            label = f'{siblings}/{name}'
            if label not in index:
                raise EpisodeRenderError(f'lamp {path}: {name_attr} {name} is not a recorded body ({label})')
            return relative_angle_deg(world[:, index[body]], world[:, index[label]],
                                      _AXES[str(prim.GetAttribute(axis_attr).Get())])

        lit = angle('hb:lamp:switchBody', 'hb:lamp:switchAxis') > prim.GetAttribute('hb:lamp:switchOnAboveDeg').Get()
        if prim.GetAttribute('hb:lamp:interlockBody').HasAuthoredValue():
            lit &= angle('hb:lamp:interlockBody', 'hb:lamp:interlockAxis') > prim.GetAttribute(
                'hb:lamp:interlockClosedAboveDeg').Get()
        name = prim.GetAttribute('hb:lamp:attribute')
        target = prim.GetAttribute(name.Get() if name and name.HasAuthoredValue() else 'inputs:intensity')
        if not target:
            raise EpisodeRenderError(f'lamp {path}: no attribute {name.Get() if name else "inputs:intensity"}')
        value = prim.GetAttribute('hb:lamp:onValue')
        on = value.Get() if value and value.HasAuthoredValue() else float(prim.GetAttribute('hb:lamp:onIntensity').Get())
        off = type(on)(0.) if isinstance(on, float) else type(on)(0.)
        if lit.all() or not lit.any():
            target.Set(on if lit[0] else off)
        else:
            for code, frame in enumerate(sequence):
                target.Set(on if lit[frame] else off, Usd.TimeCode(code))
        lamps.append({'path': path, 'attribute': target.GetName(), 'frames_lit': int(lit.sum()), 'frames': int(len(lit))})
    return lamps


# -- stage -------------------------------------------------------------------------------------------------------------
class _CpuBuilders:
    """Newton builders for rebuilding a scene on the render stage (the physics settings of the project scenes; the
    model is never finalized: only the USD side of the scene build is used)."""

    def create_builder(self):
        import newton
        builder = newton.ModelBuilder()
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        builder.default_shape_cfg.gap = 0.
        builder.default_shape_cfg.margin = 0.
        return builder


def compose_scene(stage, metadata: dict) -> tuple[list[str], list[str]]:
    """Scene and G1 display prims on ``stage``: the recorded scene definition built as the physics built it, the robot
    referenced at ROBOT_ROOT through rendering/robot_visual_cache.py, and the scene lights. Returns the scene's
    body labels (Newton order) and the robot's MJCF body names."""
    from humanoid_newton.engine.scene_builder import AssetSceneBuilder
    from humanoid_newton.runtime.project_catalog import REPO_ROOT, build_project_scene
    from humanoid_newton.runtime.project_scene import author_scene_lighting
    from .robot_visual_cache import reference_robot_visuals
    definition = metadata['scene']
    mjcf = REPO_ROOT / metadata['robot_mjcf']
    if not mjcf.is_file():
        raise EpisodeRenderError(f'robot_mjcf {metadata["robot_mjcf"]} not found under {REPO_ROOT}')
    definition = task_adapters(definition, metadata.get('task_id'))
    scene = AssetSceneBuilder(_CpuBuilders(), stage)
    scene.builder.begin_world()
    build_project_scene(scene, definition)
    scene.builder.end_world()
    robot_bodies = reference_robot_visuals(stage, ROBOT_ROOT, mjcf)
    author_scene_lighting(stage, task_lighting(definition, metadata.get('task_id')))
    return list(scene.builder.body_label), robot_bodies


def task_adapters(definition: dict, task_id) -> dict:
    """The recorded scene definition with its task's current display adapters (configs/tasks/<id>.yaml layout
    add_fixed_objects / add_instances ``adapter_usd``, display-only USDs): like the lighting, a display setting that
    every episode of a dataset shares whenever it was recorded. Matched by name and asset_id."""
    import copy
    import yaml
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    path = REPO_ROOT/'configs/tasks'/f'{task_id}.yaml'
    layout = ((yaml.safe_load(path.read_text()) or {}).get('layout') or {}) if task_id and path.is_file() else {}
    current = {(i['name'], i['asset_id']): i.get('adapter_usd')
               for key in ('add_fixed_objects', 'add_instances') for i in layout.get(key) or []}
    # the task's current background visual (layout.background_fields.background_field, a display file of the same
    # scan) for every episode, whenever recorded. The collision field is physics
    # and stays as recorded.
    background = (layout.get('background_fields') or {}).get('background_field')
    if background and definition.get('background_field') not in (None, background):
        definition = dict(definition, background_field=background)
    if not any(current.values()):
        return definition
    result = copy.deepcopy(definition)
    for key in ('fixed_objects', 'instances'):
        for item in result.get(key) or []:
            adapter = current.get((item.get('name'), item.get('asset_id')))
            if adapter:
                item['adapter_usd'] = adapter
    return result


def task_lighting(definition: dict, task_id) -> dict:
    """The recorded scene definition under its task's current lighting (configs/tasks/<id>.yaml layout.lighting): a
    display setting like the task's camera_look, so every episode of a dataset renders under one lighting whenever it
    was recorded. A definition recorded under another revision (the scene's own, or an earlier one of the task) gets
    the scene's own lights (configs/scenes/<id>.json) with the task's current lighting applied."""
    import copy, json
    import yaml
    from humanoid_newton.runtime.project_catalog import REPO_ROOT
    path = REPO_ROOT/'configs/tasks'/f'{task_id}.yaml'
    lighting = ((yaml.safe_load(path.read_text()) or {}).get('layout') or {}).get('lighting') if task_id and path.is_file() else None
    if not lighting or definition.get('lighting_revision') == lighting['revision']:
        return definition
    scene = json.loads((REPO_ROOT/'configs/scenes'/f"{definition['id']}.json").read_text())
    result = copy.deepcopy(definition)
    result['lighting_revision'], result['light_intensity'] = lighting['revision'], lighting['dome_intensity']
    result.pop('dome_lower', None)
    if 'dome_lower' in lighting:
        result['dome_lower'] = float(lighting['dome_lower'])
    result['area_lights'] = copy.deepcopy(scene.get('area_lights', []))
    for light in result['area_lights']:  # as runtime/task_scene_layout applies layout.lighting
        light['intensity'] *= lighting['area_intensity_scale']
        if not lighting['area_shaping']:
            light.pop('shaping', None)
    return result


def add_render_product(stage, path: str, camera_path, size) -> str:
    """RenderProduct of one camera with the LdrColor var that splat_render reads; the profile is applied after."""
    from pxr import Gf, Sdf
    product = stage.DefinePrim(path, 'RenderProduct')
    product.CreateAttribute('resolution', Sdf.ValueTypeNames.Int2).Set(Gf.Vec2i(int(size[0]), int(size[1])))
    product.CreateRelationship('camera').SetTargets([camera_path])
    var = stage.DefinePrim(f'{path}/LdrColor', 'RenderVar')
    var.CreateAttribute('sourceName', Sdf.ValueTypeNames.String).Set('LdrColor')
    product.CreateRelationship('orderedVars').SetTargets([var.GetPath()])
    return str(product.GetPath())


def robot_body_index(labels) -> dict:
    """MJCF body name -> index of the recorded robot body label."""
    index = {}
    for i, label in enumerate(labels):
        if ROBOT_SEGMENT in label:
            name = label.rsplit('/', 1)[-1]
            if name in index:
                raise EpisodeRenderError(f'two recorded robot bodies are named {name}')
            index[name] = i
    return index


def build_stage(path: Path, metadata: dict, body_q: np.ndarray, sequence, views, size, world_cameras=None,
                soft_volumes=None, garments=None) -> dict:
    """Write the render stage: scene, robot and cameras with the recorded poses on the time codes of ``sequence``.
    Returns the RenderProduct paths (views, then world cameras) and what was authored."""
    from pxr import Usd, UsdGeom
    from .robot_cameras import author_mount_camera, author_world_camera_track
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(sequence) - 1)
    stage.SetTimeCodesPerSecond(1)  # splat_render: one time code per renderer step
    scene_labels, robot_bodies = compose_scene(stage, metadata)
    from .scene_lighting import author_inserted_splat_shadows
    shadow_fields = author_inserted_splat_shadows(stage, metadata.get('task_layout'))
    labels = list(metadata['body_labels'])
    index = {label: i for i, label in enumerate(labels)}
    robot = robot_body_index(labels)
    missing = [name for name in robot_bodies if name not in robot]
    if missing:
        raise EpisodeRenderError(f'robot bodies without a recorded pose: {missing[:5]}')
    recorded = {label for label in labels if ROBOT_SEGMENT not in label}
    unrecorded, unbuilt = sorted(set(scene_labels) - recorded), sorted(recorded - set(scene_labels))
    if unrecorded or unbuilt:
        raise EpisodeRenderError('the rebuilt scene differs from the recorded one: '
                                 + (f'not recorded {unrecorded[:4]} ' if unrecorded else '')
                                 + (f'not rebuilt {unbuilt[:4]}' if unbuilt else ''))
    world = pose_matrices(body_q)
    robot_paths = [f'{ROBOT_ROOT}/{name}' for name in robot_bodies]
    scene_local = body_locals(stage, scene_labels, world[:, [index[label] for label in scene_labels]])
    robot_local = body_locals(stage, robot_paths, world[:, [robot[name] for name in robot_bodies]])
    lamps = author_state_lamps(stage, scene_labels, world[:, [index[label] for label in scene_labels]], sequence)
    animated = (author_transforms(stage, scene_labels, scene_local, sequence)
                + author_transforms(stage, robot_paths, robot_local, sequence))
    deformed = {}
    if soft_volumes:  # recorded soft volumes (soft_volume_splats.STATES_FILE): their splats follow the particles
        from .soft_volume_splats import author_soft_volumes
        from humanoid_newton.runtime.project_catalog import REPO_ROOT
        deformed = author_soft_volumes(stage, metadata['scene'], soft_volumes, sequence, len(body_q),
                                       robot=dict(mjcf=REPO_ROOT / metadata['robot_mjcf'], labels=labels, body_q=body_q))
    if garments is not None:  # recorded garments (garment_display.STATES_FILE) at the rows of ``sequence``
        from .garment_display import author_garments
        deformed = dict(deformed, **author_garments(stage, garments, sequence))
    products = []
    torso = f'{ROBOT_ROOT}/{PARENT_BODY}'
    for view in views:
        products.append(add_render_product(stage, f'/Render/{view}', author_mount_camera(stage, torso, view, size),
                                           size))
    for name, (eye, target) in (world_cameras or {}).items():
        if np.asarray(eye).ndim == 2 and len(eye) != len(body_q):
            raise EpisodeRenderError(f'world camera {name}: track has {len(eye)} rows for {len(body_q)} states')
        camera = author_world_camera_track(stage, f'/Render/Cameras/{name}', eye, target, size, sequence)
        products.append(add_render_product(stage, f'/Render/{name}', camera, size))
    splat_render.apply_splat_render_profile(stage, products)
    overlays = (metadata.get('display_conditions') or {}).get('overlay_layers')
    if overlays:  # a dataset's fixed render look (display_conditions.overlay_layers), under any appearance grading
        from .display_conditions import apply_overlay_layers
        apply_overlay_layers(stage, overlays, {})
    from .scene_appearance import apply_scene_appearance
    appearance = apply_scene_appearance(stage, metadata.get('scene_appearance'), Path(path).parent)
    stage.GetRootLayer().Save()
    moving_props = [label for label in animated if not label.startswith(ROBOT_ROOT + '/')]
    return {'products': products, 'torso_label': labels[robot[PARENT_BODY]], 'scene_bodies': len(scene_labels),
            'robot_bodies': len(robot_bodies), 'animated_bodies': len(animated), 'moving_props': moving_props,
            'soft_volumes': deformed, 'scene_appearance': appearance, 'state_lamps': lamps}


# -- video -------------------------------------------------------------------------------------------------------------
class VideoWriter:
    """h264 yuv420p mp4 written in process with PyAV, frame k at pts k with time base 1 / fps: the encoding of GR00T's
    VideoWriter (libx264 defaults) and of the LeRobot export's transcode."""

    def __init__(self, path: Path, size, fps: int):
        import av
        self.path, self.size, self.fps, self.frames = Path(path), (int(size[0]), int(size[1])), int(fps), 0
        self.container = av.open(str(self.path), mode='w', format='mp4', options={'movflags': '+faststart'})
        self.stream = self.container.add_stream('h264', rate=self.fps)
        self.stream.width, self.stream.height = self.size
        self.stream.pix_fmt = 'yuv420p'

    def write(self, rgb: np.ndarray) -> None:
        import av
        if rgb.shape != (self.size[1], self.size[0], 3) or rgb.dtype != np.uint8:
            raise EpisodeRenderError(f'{self.path.name}: image {rgb.shape} {rgb.dtype}, expected '
                                     f'({self.size[1]}, {self.size[0]}, 3) uint8')
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format='rgb24')
        frame.pts, frame.time_base = self.frames, Fraction(1, self.fps)
        for packet in self.stream.encode(frame):
            self.container.mux(packet)
        self.frames += 1

    def close(self) -> None:
        for packet in self.stream.encode():
            self.container.mux(packet)
        self.container.close()

    def abort(self) -> None:
        try:
            self.container.close()
        except Exception:  # noqa: BLE001 - the partial file is deleted next
            pass


def video_properties(path, fps: int) -> dict:
    """Codec, pixel format, size, rate, frame count and whether frame k is presented at k / fps (demuxed only)."""
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        info = {'codec': stream.codec_context.codec.canonical_name, 'pix_fmt': stream.codec_context.pix_fmt,
                'width': stream.width, 'height': stream.height, 'has_audio': bool(container.streams.audio),
                'fps': float(stream.base_rate) if stream.base_rate else None}
        pts = sorted(packet.pts for packet in container.demux(stream) if packet.pts is not None)
        info['frames'] = len(pts)
        info['aligned'] = bool(pts) and all(abs(float(p * stream.time_base) - k / fps) < 1e-6
                                            for k, p in enumerate(pts))
    return info


def check_video(path, frames: int, size, fps: int) -> dict:
    info = video_properties(path, fps)
    expected = {'codec': 'h264', 'pix_fmt': 'yuv420p', 'width': int(size[0]), 'height': int(size[1]),
                'fps': float(fps), 'has_audio': False, 'frames': frames, 'aligned': True}
    wrong = {key: info[key] for key, value in expected.items() if info[key] != value}
    if wrong:
        raise EpisodeRenderError(f'{path}: {wrong} differ from the expected {expected}')
    return info


def to_uint8(image) -> np.ndarray:
    """splat_render images (float32, 0..255, H x W x 3) as uint8 RGB."""
    return np.clip(np.rint(np.asarray(image, dtype=np.float32)[..., :3]), 0, 255).astype(np.uint8)


def _print(message: str) -> None:
    print(message, flush=True)


def _write_json(path: Path, value) -> None:
    tmp = path.with_name(f'.{path.name}.tmp-{os.getpid()}')
    tmp.write_text(json.dumps(value, indent=1) + '\n')
    tmp.replace(path)


# -- the render --------------------------------------------------------------------------------------------------------
def _check_request(views, size, fps, world_cameras):
    views = tuple(views)
    unknown = [view for view in views if view not in VIEW_MOUNTS]
    if unknown or len(set(views)) != len(views):
        raise ValueError(f'views must be distinct robot views of {sorted(VIEW_MOUNTS)}, got {list(views)}')
    size = tuple(size)
    if len(size) != 2 or any(isinstance(v, bool) or int(v) != v or v <= 0 or int(v) % 2 for v in size):
        raise ValueError(f'size must be (width, height) positive even integers (h264 yuv420p), got {size}')
    if isinstance(fps, bool) or int(fps) != fps or fps <= 0:
        raise ValueError(f'fps must be a positive integer, got {fps!r}')
    world_cameras = dict(world_cameras or {})
    for name, value in world_cameras.items():
        if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_]*', name) or name in VIEW_MOUNTS or name == 'Cameras':
            raise ValueError(f'world camera name {name!r} must be an identifier other than a robot view')
        if len(value) != 2:
            raise ValueError(f'world camera {name}: give (eye, target) in world metres')
        from .robot_cameras import world_camera_track
        world_cameras[name] = world_camera_track(*value)
    if not views and not world_cameras:
        raise ValueError('nothing to render: no views and no world cameras')
    return views, (int(size[0]), int(size[1])), int(fps), world_cameras


def review_dir(episode_dir, every: int) -> Path:
    """Where ``render_episode(..., every=N)`` writes: the episode itself for every 1, else ``<episode>/every<N>/``."""
    episode_dir = Path(episode_dir).resolve()
    return episode_dir if every == 1 else episode_dir / f'every{every}'


def camera_frame_rows(recorded: int, frame_fps: int, camera_fps: int) -> list[int]:
    """Recorded frame shown by each camera frame when the recording rate exceeds the camera's (official SONIC: 50 Hz
    rows, a 30 fps camera): camera frame j at time j / camera_fps shows the latest recorded frame at or before it,
    floor(j frame_fps / camera_fps). lerobot_export.camera_frame_of_row is the inverse map (latest image per row)."""
    if frame_fps % 10 or camera_fps % 10 or camera_fps > frame_fps:
        raise ValueError(f'camera rate {camera_fps} must not exceed the recording rate {frame_fps}')
    count = (recorded - 1)*camera_fps//frame_fps + 1
    return [j*frame_fps//camera_fps for j in range(count)]


def subsample_episode(rows, body_q, soft, fps: int, every: int):
    """Every ``every``-th recorded frame (states rows, body poses, recorded soft volumes) and its rate fps/every.

    A review samples a few frames per second (2 at ``every`` 15 of 30 fps); rendering only those makes a review render
    about fifteen times shorter. The dataset views are always rendered at the recorded rate (``every`` 1)."""
    if isinstance(every, bool) or int(every) != every or every < 1 or fps % int(every):
        raise ValueError(f'every must be a positive integer dividing the recording rate {fps}, got {every!r}')
    every = int(every)
    if every == 1:
        return rows, body_q, soft, fps
    if soft:
        soft = {name: dict(state, frame_index=np.arange(len(state['points'][::every])), points=state['points'][::every])
                for name, state in soft.items()}
    return rows[::every], body_q[::every], soft, fps // every


def render_episode(episode_dir, views=DATASET_VIEWS, size=(640, 480), fps=30, *, world_cameras=None,
                   keep_work=False, log=None, every=1, stage_modifier=None) -> dict:
    """Render ``<view>.mp4`` for each robot view (``ego_view``, ``chest``) and ``cameras.json`` into ``episode_dir``.

    ``fps`` is the video (camera) rate. An episode recorded faster than it (metadata ``frame_fps`` 50: a 50 Hz
    profile; a dataset camera at 30) renders its camera frames only: camera_frame_rows picks the latest recorded
    frame at each camera time. A review render (``every`` > 1) of such an episode keeps the same review rate:
    ``every`` is scaled to the recording rate (15 at 30 fps -> 25 of a 50 Hz recording, 2 fps).

    ``world_cameras``: optional ``{name: (eye, target)}`` world cameras (world metres, z up; fixed xyz or matching
    per-frame N x 3 tracks) rendered in the same
    pass as evidence (``<name>.mp4``; not dataset views). ``every`` > 1 renders every ``every``-th recorded frame only,
    at fps/every, into ``review_dir(episode_dir, every)`` (a review render; the dataset's videos are left as they are).
    Raises EpisodeRenderError for inputs it cannot render as recorded. ``log``: one-argument callable for progress
    lines (default: print, flushed). Returns paths, frame count, what was authored, wall times and notices."""
    started = time.perf_counter()
    log = log or _print
    views, size, fps, world_cameras = _check_request(views, size, fps, world_cameras)
    episode_dir = Path(episode_dir).resolve()
    metadata, rows, body_q = read_episode(episode_dir)
    frame_fps = int(metadata.get('frame_fps') or 30)   # episodes without the key are 30 Hz
    check_frame_clock(rows, frame_fps, metadata.get('dt_s'))
    source_dir = episode_dir
    camera_rows = None
    if frame_fps != fps and every != 1:  # a review render: the same review rate, counted in recorded frames
        if (every*frame_fps) % fps:
            raise EpisodeRenderError(f'every={every} at {fps} fps has no whole-frame match in a {frame_fps} Hz '
                                     f'recording; pass fps={frame_fps} with an every dividing it')
        every, fps = every*frame_fps//fps, frame_fps
    if frame_fps != fps:
        camera_rows = camera_frame_rows(len(rows), frame_fps, fps)
        rows, body_q = [rows[k] for k in camera_rows], body_q[camera_rows]
        world_cameras = {name: (eye[camera_rows], target[camera_rows]) if eye.ndim == 2 else (eye, target)
                         for name, (eye, target) in world_cameras.items()}
    if every != 1:
        from .soft_volume_splats import STATES_FILE as SOFT_STATES, read_states
        soft = read_states(source_dir / SOFT_STATES) if (source_dir / SOFT_STATES).is_file() else None
        rows, body_q, soft, fps = subsample_episode(rows, body_q, soft, fps, every)
        world_cameras = {name: (eye[::every], target[::every]) if eye.ndim == 2 else (eye, target)
                         for name, (eye, target) in world_cameras.items()}
        episode_dir = review_dir(source_dir, every)
        episode_dir.mkdir(exist_ok=True)
    notices = check_supported(source_dir, metadata)
    from pxr import Work
    Work.SetConcurrencyLimit(1)  # as PXR_WORK_THREAD_LIMIT=1 (scripts/hb.sh): threaded USD physics parsing segfaults
    frames = len(rows)
    sequence = splat_render.frame_sequence(frames)
    work = episode_dir / WORK_DIR
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    names = views + tuple(world_cameras)
    log(f'[render] {episode_dir}: {frames} frames ({rows[0]["sim_time"]:.2f}-{rows[-1]["sim_time"]:.2f} s), '
        f'{", ".join(names)} at {size[0]}x{size[1]} {fps} fps')
    temporary = {name: episode_dir / f'.{name}.rendering.mp4' for name in names}
    writers, timing = {}, {}
    try:
        if every == 1:
            from .soft_volume_splats import STATES_FILE as SOFT_STATES, read_states
            soft = read_states(episode_dir / SOFT_STATES) if (episode_dir / SOFT_STATES).is_file() else None
            if soft and camera_rows is not None:  # the recorded volumes at the camera frames only
                soft = {name: dict(state, frame_index=np.arange(len(camera_rows)), points=state['points'][camera_rows])
                        for name, state in soft.items()}
        garments = None
        if (source_dir / 'garment_states.npz').is_file():  # the recorded garments at the selected rows
            from .garment_display import at_frames, read_states as read_garments
            garments = at_frames(read_garments(source_dir / 'garment_states.npz'), [row['frame_index'] for row in rows])
        stage = build_stage(work / STAGE_FILE, metadata, body_q, sequence, views, size, world_cameras, soft, garments)
        if stage_modifier is not None:
            stage_modifier(work / STAGE_FILE, metadata, rows, body_q, sequence)
        timing['stage_s'] = time.perf_counter() - started
        log(f'[render] stage authored in {timing["stage_s"]:.1f} s: {stage["scene_bodies"]} scene + '
            f'{stage["robot_bodies"]} robot bodies, {stage["animated_bodies"]} animated'
            + (f' (moving props: {", ".join(stage["moving_props"][:6])})' if stage['moving_props'] else ''))
        writers = {name: VideoWriter(temporary[name], size, fps) for name in names}
        # the robot views' exposure / white-balance stand-in (asset.json camera_mounts.colour_gain); world cameras as rendered
        # (or the task's auto exposure: configs/tasks/<id>.yaml camera_look, robot_cameras.AutoExposureLook)
        look_records = {name: view_colour_look(name, metadata.get('task_id'), 1/fps)  # fps: the output rate
                        for name in names if name in VIEW_MOUNTS}
        looks = {name: look for name, (look, _) in look_records.items()}
        raw_gray, raw_flat = {}, {}
        count, first, report = 0, None, time.perf_counter()
        for images in splat_render.render_frames(work / STAGE_FILE, stage['products'], frames, work / 'render.log'):
            if len(images) != len(names):
                raise EpisodeRenderError(f'renderer returned {len(images)} images for {len(names)} products')
            for name, image in zip(names, images):
                if name in looks:  # the splatless share on the raw render, before a look can move its flat grey
                    raw_gray.setdefault(name, []).append(round(raw_gray_fraction(image), 3))
                    raw_flat.setdefault(name, []).append(round(raw_flat_fraction(image), 3))
                writers[name].write(to_uint8(looks[name](image) if name in looks else image))
            count += 1
            now = time.perf_counter()
            if first is None:
                first = now
                timing['first_frame_s'] = now - started - timing['stage_s']  # renderer start, load, warm-up
            if now - report > PROGRESS_EVERY_S:
                report = now
                log(f'[render] frame {count}/{frames}, {(now - first) / max(count - 1, 1):.3f} s per frame')
        if count != frames:
            raise EpisodeRenderError(f'renderer yielded {count} frames for {frames} states.jsonl rows')
        timing['frames_s'] = time.perf_counter() - first
        timing['per_frame_s'] = timing['frames_s'] / max(frames - 1, 1)
        for writer in writers.values():
            writer.close()
        checked = {name: check_video(temporary[name], frames, size, fps) for name in names}
        timing['total_s'] = time.perf_counter() - started
        render = {'module': __name__, 'frames': frames, 'fps': fps, 'scene_id': metadata.get('scene_id'),
                  'scene_appearance': metadata.get('scene_appearance'),
                  'profile': {'mode': splat_render.MODE, 'samples_per_step': splat_render.SAMPLES_PER_STEP,
                              'dlss_frame_generation': False, 'renderer_steps_per_frame': 1,
                              'warmup_frames': splat_render.WARMUP_FRAMES},
                  'animated_bodies': stage['animated_bodies'], 'moving_props': stage['moving_props'],
                  'object_splat_shadow_fields': stage['object_splat_shadow_fields'],
                  'state_lamps': stage['state_lamps'],
                  'wall_s': {key: round(value, 3) for key, value in timing.items()}, 'notices': notices}
        cameras = cameras_record(views, size, parent_label=stage['torso_label'], world_cameras=world_cameras,
                                 render=render)
        for name, fractions in raw_gray.items():
            # per frame, the share of the raw render at the renderer's flat splatless grey (an auto-exposure look
            # maps that grey to another level)
            cameras['views'][name]['raw_gray_fraction'] = fractions
            cameras['views'][name]['raw_flat_fraction'] = raw_flat[name]  # whatever the dome shows (raw_flat_fraction)
        for name, (look, record) in look_records.items():  # the look as used (a task's auto exposure included)
            cameras['views'][name]['lighting_revision'] = task_lighting(metadata['scene'], metadata.get('task_id')).get(
                'lighting_revision')
            cameras['views'][name]['colour_look'] = dict(record, **({'gain_range': [round(min(look.gains), 3),
                                                                                    round(max(look.gains), 3)]}
                                                                    if getattr(look, 'gains', None) else {}))
        _write_json(episode_dir / CAMERAS_FILE, cameras)
        outputs = {}
        for name in names:
            outputs[name] = episode_dir / f'{name}.mp4'
            temporary[name].replace(outputs[name])
    except BaseException:
        for writer in writers.values():
            writer.abort()
        for path in temporary.values():
            path.unlink(missing_ok=True)
        log(f'[render] failed; stage and renderer log kept in {work}')
        raise
    if not keep_work:
        shutil.rmtree(work, ignore_errors=True)
    log(f'[render] {frames} frames in {timing["total_s"]:.1f} s (stage {timing["stage_s"]:.1f} s, renderer start '
        f'and warm-up {timing["first_frame_s"]:.1f} s, {timing["per_frame_s"]:.3f} s per frame): '
        + ', '.join(str(path) for path in outputs.values()))
    return {'episode_dir': str(episode_dir), 'frames': frames, 'videos': {k: str(v) for k, v in outputs.items()},
            'cameras': str(episode_dir / CAMERAS_FILE), 'video_info': checked, 'stage': stage,
            'timing': timing, 'notices': notices, 'work_dir': str(work) if keep_work else None}
