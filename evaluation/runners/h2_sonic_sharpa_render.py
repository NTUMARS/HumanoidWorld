"""Render measured combined H2/Sharpa states without advancing physics.

The existing CombinedSimulation imports the registered original robot once on
the CPU. Only ``mj_forward`` is called for each recorded pose. EGL rendering
uses the GPU; this is evidence rendering, not another controller rollout.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def nearest_indices(recorded_times: np.ndarray, frame_times: np.ndarray) -> np.ndarray:
    right = np.searchsorted(recorded_times, frame_times).clip(0, len(recorded_times) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(recorded_times[left] - frame_times) <= abs(recorded_times[right] - frame_times), left, right)


def pose_mapping(simulation) -> tuple[np.ndarray, np.ndarray, int]:
    """Map all 75 named scalar joints, plus the sole free root, to compiled MuJoCo."""
    mj, model = simulation.mujoco, simulation.solver.mj_model
    bound = simulation.bound
    joint_ids = np.r_[bound.body_joint_indices, bound.hand_joint_indices]
    newton_q = np.r_[bound.body_q_indices, bound.hand_q_indices].astype(np.int64)
    mujoco_q = []
    for joint_id in joint_ids:
        # This is SolverMuJoCo's documented compilation spelling, not an
        # assumed articulation order or a separately authored robot model.
        label = simulation.model.joint_label[int(joint_id)].replace("/", "_")
        compiled = mj.mj_name2id(model, mj.mjtObj.mjOBJ_JOINT, label)
        if compiled < 0 or model.jnt_type[compiled] != mj.mjtJoint.mjJNT_HINGE:
            raise ValueError(f"Cannot map the recorded scalar joint {label}")
        mujoco_q.append(int(model.jnt_qposadr[compiled]))
    free = np.flatnonzero(model.jnt_type == mj.mjtJoint.mjJNT_FREE)
    if len(free) != 1:
        raise ValueError(f"Expected the existing robot's one free joint; found {len(free)}")
    if len(set(mujoco_q)) != 75 or len(set(newton_q)) != 75:
        raise ValueError("Recorded body/finger mapping is not one-to-one")
    return newton_q, np.asarray(mujoco_q, dtype=np.int64), int(model.jnt_qposadr[free[0]])


def assign_pose(data, pose: np.ndarray, mapping, root_q: int, timestamp: float) -> None:
    source, target, root_target = mapping
    data.qpos[target] = pose[source]
    free = pose[root_q:root_q + 7]
    data.qpos[root_target:root_target + 7] = [*free[:3], free[6], *free[3:6]]
    data.time = float(timestamp)


def runtime_labels(output: Path, times: np.ndarray) -> tuple[list[str], list[str], dict]:
    """Align actual native status approximately to physics time; never infer success."""
    result = json.loads((output / "result.json").read_text()) if (output / "result.json").is_file() else {}
    states = json.loads((output / "runtime_states.json").read_text()) if (output / "runtime_states.json").is_file() else []
    start = next((event["wall_time_s"] for event in result.get("stage_events", [])
                  if event.get("event") == "physics_started"), None)
    if start is None or not states:
        return ["status unavailable"] * len(times), ["unknown"] * len(times), {
            "runtime_status_alignment": "Unavailable; no policy phase is inferred from the pose."}
    ordered = sorted((state for state in states if type(state.get("sent_at_ms")) is int),
                     key=lambda state: state["sent_at_ms"])
    if not ordered:
        return ["status unavailable"] * len(times), ["unknown"] * len(times), {
            "runtime_status_alignment": "Unavailable; native timestamps are absent."}
    status_times = np.asarray([state["sent_at_ms"] / 1000. - start for state in ordered])
    indices = np.searchsorted(status_times, times, side="right") - 1
    phases, kinds = [], []
    for index in indices:
        if index < 0:
            phases.append("initializing")
            kinds.append("unknown")
        else:
            state = ordered[int(index)]
            phases.append(str(state.get("phase", "unknown")))
            kinds.append(str(state.get("body_kind", "unknown")))
    return phases, kinds, {
        "runtime_status_alignment": "Approximate: native wall timestamps minus runner physics_started event; "
                                    "support state and joint poses come directly from each NPZ record."}


def render(output: Path) -> dict:
    os.environ["MUJOCO_GL"] = "egl"
    sys.path.insert(0, str(ROOT / "src"))
    from humanoid_newton.cli.hb import EXIT_REAL_ROBOT, real_robot_block

    if real_robot_block("h2_sonic_sharpa_render"):
        raise SystemExit(EXIT_REAL_ROBOT)
    products = [output / name for name in ("combined_h2_sharpa.mp4", "contact_sheet.png", "keyframe.png",
                                           "render_receipt.json")]
    present = [str(path) for path in products if path.exists()]
    if present:
        raise FileExistsError(f"Preserve existing evidence; render products already exist: {present}")
    with np.load(output / "combined_states.npz", allow_pickle=False) as archive:
        times, positions, support = (archive[name].copy() for name in ("time", "q", "support"))
    if (times.ndim != 1 or len(times) == 0 or positions.ndim != 2 or len(positions) != len(times)
            or support.shape != times.shape or not np.isfinite(times).all()
            or not np.isfinite(positions).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("Recorded states must contain finite ordered times, matching poses and support flags")
    ready = json.loads((output / "worker_ready.json").read_text())
    frequency = int(ready.get("frequency_hz", ready.get("frequency", 500)))
    from h2_sonic_sharpa_sim import CombinedSimulation
    from humanoid_newton.rendering.episode_render import VideoWriter
    import cv2

    simulation = CombinedSimulation(frequency, device="cpu")
    mj, model = simulation.mujoco, simulation.solver.mj_model
    if positions.shape[1] != simulation.model.joint_coord_count:
        raise ValueError("Recorded coordinate count differs from the registered combined robot")
    mapping = pose_mapping(simulation)
    data = mj.MjData(model)
    phases, kinds, alignment = runtime_labels(output, times)
    # The following and overview cameras share one exact recorded configuration.
    # Portrait panels retain enough vertical coverage to show the feet and hands.
    follow, overview = mj.MjvCamera(), mj.MjvCamera()
    for camera in (follow, overview):
        camera.type = mj.mjtCamera.mjCAMERA_FREE
        camera.azimuth = 135.
    follow.distance, follow.elevation = 3.0, -9.
    overview.distance, overview.elevation = 4.4, -18.
    initial_root = positions[0, simulation.root_q:simulation.root_q + 3]
    overview.lookat[:] = [initial_root[0], initial_root[1], .85]
    fps = 25.
    frame_times = times[0] + np.arange(int(math.floor((times[-1] - times[0]) * fps)) + 1) / fps
    indices = nearest_indices(times, frame_times)
    unsupported = np.flatnonzero(~support.astype(bool))
    key_record = int(unsupported[len(unsupported) // 2]) if len(unsupported) else len(times) - 1
    key_frame = int(np.argmin(abs(indices - key_record)))
    sheet_indices = set(np.linspace(0, len(indices) - 1, min(9, len(indices)), dtype=int).tolist())
    sheet_indices.add(key_frame)
    if len(unsupported):
        sheet_indices.add(int(np.argmin(abs(indices - unsupported[0]))))
    model.vis.global_.offwidth = max(model.vis.global_.offwidth, 480)
    model.vis.global_.offheight = max(model.vis.global_.offheight, 720)
    renderer = mj.Renderer(model, height=720, width=480)
    writer = VideoWriter(products[0], (960, 720), int(fps))
    tiles = []
    key_metadata = None
    try:
        for frame_index, record_index in enumerate(indices):
            record_index = int(record_index)
            pose = positions[record_index]
            assign_pose(data, pose, mapping, simulation.root_q, times[record_index])
            mj.mj_forward(model, data)
            root = pose[simulation.root_q:simulation.root_q + 3]
            follow.lookat[:] = [root[0], root[1], max(.65, float(root[2]) + .05)]
            panels = []
            for camera, name in ((follow, "Following camera"), (overview, "Fixed overview")):
                renderer.update_scene(data, camera=camera)
                panel = cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2BGR)
                cv2.rectangle(panel, (0, 0), (479, 37), (24, 27, 32), -1)
                cv2.putText(panel, name, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, .65, (245, 245, 245), 1,
                            cv2.LINE_AA)
                panels.append(panel)
            frame = np.concatenate(panels, axis=1)
            cv2.rectangle(frame, (0, 630), (959, 719), (24, 27, 32), -1)
            hand_error = float(np.abs(simulation.bound.hand_state(pose)).max())
            lines = [f"Measured {times[record_index]:.2f} s | support {'ON' if support[record_index] else 'OFF'}"
                     f" | body: SONIC / {phases[record_index]} | reference: {kinds[record_index]}",
                     f"Sharpa: independent OPEN targets | max finger deviation {hand_error:.4f} rad",
                     "Recorded poses only; no physics replay or success label"]
            for line, y in zip(lines, (653, 679, 705)):
                cv2.putText(frame, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, .55, (245, 245, 245), 1,
                            cv2.LINE_AA)
            writer.write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if frame_index in sheet_indices:
                tiles.append(cv2.resize(frame, (480, 360), interpolation=cv2.INTER_AREA))
            if frame_index == key_frame:
                if not cv2.imwrite(str(products[2]), frame):
                    raise RuntimeError("Could not save the measured keyframe")
                key_metadata = dict(record_index=record_index, time_s=float(times[record_index]),
                                    support=bool(support[record_index]), phase=phases[record_index],
                                    max_finger_deviation_rad=hand_error)
    finally:
        writer.close()
        renderer.close()
    columns = min(3, len(tiles))
    sheet = np.full((360 * math.ceil(len(tiles) / columns), 480 * columns, 3), 32, dtype=np.uint8)
    for index, tile in enumerate(tiles):
        row, column = divmod(index, columns)
        sheet[row * 360:(row + 1) * 360, column * 480:(column + 1) * 480] = tile
    if not cv2.imwrite(str(products[1]), sheet):
        raise RuntimeError("Could not save the measured contact sheet")
    receipt = dict(video=products[0].name, contact_sheet=products[1].name, keyframe=products[2].name,
                   resolution=[960, 720], fps=fps, video_codec='h264', pixel_format='yuv420p',
                   video_frames=len(indices), recorded_states=len(times),
                   first_recorded_time_s=float(times[0]), last_recorded_time_s=float(times[-1]),
                   source_urdf_sha256=simulation.source_hash, mapped_scalar_joints=75,
                   interpolation="Nearest recorded pose, with no integration", physics_steps=0,
                   keyframe_selection="Middle unsupported record, otherwise final supported record",
                   keyframe_record=key_metadata, **alignment)
    products[3].write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def author_lit_parts(stage, threads, screw_frames, sequence) -> dict:
    """Light a screwed part from its recorded thread state: a warm sphere light inside the glass and the glass
    material's emission, time-sampled per rendered frame (0.4 s ramp). Display only; physics is unchanged.
    A thread entry's optional ``render.light_height_m`` places the light on the part axis (default 0.055 m, the glass
    centre of the registered bulb; a scaled bulb variant sets its own)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux
    receipt = {}
    for thread in threads:
        part = f"/World/envs/env_0/objects/{thread['part']}"
        if not stage.GetPrimAtPath(part):
            continue
        if thread.get('render', {}).get('glow', True) is False:
            # A thread whose seated state is not a lamp (the bottle cap) renders no light.
            receipt[thread['name']] = dict(part=part, light=None, scope='render.glow false: no lit display')
            continue
        light = UsdLux.SphereLight.Define(stage, f'{part}/lit_light')
        height = float(thread.get('render', {}).get('light_height_m', .055))
        UsdGeom.Xformable(light).AddTranslateOp().Set(Gf.Vec3d(0., 0., height))
        light.CreateRadiusAttr(.012)
        light.CreateColorAttr(Gf.Vec3f(1., .82, .55))
        light.CreateExposureAttr(0.)
        intensity = light.CreateIntensityAttr()
        shader = stage.OverridePrim(f'{part}/visual/Materials/GLASS/OmniPBR')
        emission = shader.CreateAttribute('inputs:emissive_intensity', Sdf.ValueTypeNames.Float)
        enable = shader.CreateAttribute('inputs:enable_emission', Sdf.ValueTypeNames.Bool)
        enable.Set(True)
        preview = stage.OverridePrim(f'{part}/visual/Materials/GLASS/pbr_shader')
        glow = preview.CreateAttribute('inputs:emissiveColor', Sdf.ValueTypeNames.Color3f)
        level, lit_frames, first_lit = 0., 0, None
        for code, frame in enumerate(sequence):
            state = screw_frames[frame].get(thread['name'], {})
            target = 1. if state.get('lit') else 0.
            level = target if level == target else min(1., level + .17) if target > level else max(0., level - .17)
            lit_frames += int(bool(state.get('lit')))
            if state.get('lit') and first_lit is None:
                first_lit = code
            intensity.Set(float(2.5e5 * level), Usd.TimeCode(code))
            emission.Set(float(8.e3 * level), Usd.TimeCode(code))
            glow.Set(Gf.Vec3f(1. * level, .85 * level, .55 * level), Usd.TimeCode(code))
        receipt[thread['name']] = dict(part=part, light=f'{part}/lit_light', lit_frames=lit_frames,
                                       first_lit_frame=first_lit, scope='Rendered state of the recorded thread')
    return receipt


def registered_look(asset_id: str, look: str) -> tuple[Path, str]:
    """USD file and prim of a registered material look (the asset's ``looks`` map in ``assets/index.json``)."""
    index = json.loads((ROOT / 'assets/index.json').read_text())['assets']
    if asset_id not in index:
        raise KeyError(f'Unregistered material asset: {asset_id}')
    looks = json.loads((ROOT / 'assets' / index[asset_id]).read_text()).get('looks', {})
    if look not in looks:
        raise KeyError(f'{asset_id} has no look {look!r} (looks: {sorted(looks)})')
    return (ROOT / looks[look]['usd']).resolve(strict=True), looks[look]['prim']


def display_overrides(config: dict, display_config: Path) -> dict:
    """Apply the display-only blocks of a registered experiment config to a recorded run's config: the RTPT
    ``render.transmission_bounces`` and each pour liquid's ``render`` block (matched by name). Cameras, physics and
    the recorded states are unchanged."""
    source = json.loads(Path(display_config).read_text())
    config = json.loads(json.dumps(config))
    if 'transmission_bounces' in source.get('render', {}):
        config['render']['transmission_bounces'] = source['render']['transmission_bounces']
    styles = {item['name']: item.get('render', {}) for item in source.get('pour_liquids', [])}
    for item in config.get('pour_liquids', []):
        if item['name'] not in styles:
            raise ValueError(f"--display-config has no pour liquid {item['name']!r}")
        item['render'] = styles[item['name']]
    return config


def look_digest(usd_path: Path) -> str:
    """sha256 of a rigid prop USD without its looks: every prim attribute and relationship except material/shader
    prims, ``primvars:*`` (UVs, display colours) and material bindings. Equal digests mean the same rigid body, mass,
    colliders, physics materials and visual geometry, so one asset can display recorded motion of the other."""
    import hashlib
    from pxr import Usd, UsdShade
    stage = Usd.Stage.Open(str(usd_path))
    digest = hashlib.sha256()
    for prim in stage.Traverse():
        if prim.IsA(UsdShade.Material) or prim.IsA(UsdShade.Shader):
            continue
        digest.update(f'{prim.GetPath()}:{prim.GetTypeName()}:{sorted(prim.GetAppliedSchemas())}'.encode())
        for attr in sorted(prim.GetAttributes(), key=lambda a: a.GetName()):
            if attr.GetName().startswith(('primvars:', 'material:binding')):
                continue
            digest.update(f'{attr.GetName()}={attr.Get()!r}'.encode())
        for rel in sorted(prim.GetRelationships(), key=lambda r: r.GetName()):
            if not rel.GetName().startswith('material:binding'):
                digest.update(f'{rel.GetName()}->{rel.GetTargets()}'.encode())
    return digest.hexdigest()


def display_assets(definition: dict, display_config: Path) -> tuple[dict, list]:
    """Show the display config's registered prop assets in a recorded scene (re-render the collected
    bottle-cap demos with the sage bottle). A recorded instance takes the asset id of the display config's
    ``layout_overrides`` entry of the same name only when both assets have the same ``look_digest`` (a look variant);
    any other difference would show motion the recorded physics did not produce, so it is refused."""
    sys.path.insert(0, str(ROOT / 'src'))
    from humanoid_newton.runtime.project_catalog import asset_file
    source = json.loads(Path(display_config).read_text())
    overrides = source.get('layout_overrides', {})
    registered = {item['name']: item['asset_id'] for key in ('add_instances', 'add_fixed_objects')
                  for item in overrides.get(key, [])}
    definition = json.loads(json.dumps(definition))
    swaps = []
    for key in ('instances', 'fixed_objects'):
        for item in definition.get(key, []):
            asset_id = registered.get(item['name'])
            if asset_id is None or asset_id == item['asset_id'] or item.get('loader') != 'rigid_usd' \
                    or 'adapter_usd' in item:
                continue
            recorded, shown = (look_digest(asset_file(a, 'newton_usd', ROOT)) for a in (item['asset_id'], asset_id))
            if recorded != shown:
                raise ValueError(f"--display-config: {item['name']} {asset_id} differs from the recorded "
                                 f"{item['asset_id']} beyond its look; re-collect instead of re-rendering")
            swaps.append(dict(name=item['name'], recorded=item['asset_id'], shown=asset_id, look_digest=recorded))
            item['asset_id'] = asset_id
    return definition, swaps


def author_pour_effects(stage, name, item, look, fx, sequence, frame_times, cup_path, decorate) -> dict:
    """Display motion of one liquid (``render.effects``): the cup fill with a rippled surface, the falling
    stream, splash droplets and foam from ``humanoid_newton.rendering.pour_effects.PourEffects``. Every time code gets a
    sample; pool prims keep their slot across frames (motion vectors stay continuous)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    from humanoid_newton.rendering.pour_effects import icosphere, mesh_normals

    def vec(values):
        return Vt.Vec3fArray.FromNumpy(np.asarray(values, np.float32))

    def define_mesh(path, faces, material, points=None, normals=None):
        m = UsdGeom.Mesh.Define(stage, path)
        faces = np.asarray(faces)
        m.CreateFaceVertexCountsAttr([faces.shape[1]] * len(faces))
        m.CreateFaceVertexIndicesAttr(faces.ravel().tolist())
        m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        m.CreateDoubleSidedAttr(True)
        m.CreateNormalsAttr()
        if points is not None:
            m.CreatePointsAttr(vec(points))
            m.GetNormalsAttr().Set(vec(normals))
        m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(material)
        decorate(m.GetPrim(), material is look)
        return m

    # Cup fill: side wall, bottom cap and a polar-grid top (rippled).
    seg, nr = 96, 24
    theta = np.linspace(0., 2. * math.pi, seg, endpoint=False)
    radii = fx.fill_r * np.arange(1, nr + 1) / nr
    base = [3 * seg + 2 + j * seg for j in range(nr)]
    tris = []
    for k in range(seg):
        k1 = (k + 1) % seg
        tris += [(k, k1, seg + k1), (k, seg + k1, seg + k), (3 * seg, 2 * seg + k1, 2 * seg + k),
                 (3 * seg + 1, base[0] + k, base[0] + k1)]
        for j in range(nr - 1):
            a, b, c, d = base[j] + k, base[j + 1] + k, base[j + 1] + k1, base[j] + k1
            tris += [(a, b, c), (a, c, d)]
    fill_faces = np.asarray(tris)
    fill = define_mesh(cup_path, fill_faces, look)
    fill_points, fill_normals, fill_visible = fill.CreatePointsAttr(), fill.GetNormalsAttr(), fill.CreateVisibilityAttr()
    cos, sin = np.cos(theta), np.sin(theta)
    wall = np.c_[fx.fill_r * cos, fx.fill_r * sin]
    # Source liquid: a clipped closed body (triangle soup, fixed size) in the source frame.
    body_count = fx.body_triangles
    body = define_mesh(f"/World/envs/env_0/objects/{item['source']}/pour_body",
                       np.arange(3 * body_count).reshape(-1, 3), look)
    body_points, body_normals, body_visible = body.CreatePointsAttr(), body.GetNormalsAttr(), body.CreateVisibilityAttr()
    hidden_body = np.zeros((3 * body_count, 3))
    # Stream.
    rings, sides = 40, 20
    stream = define_mesh(f'/World/PourLiquid_{name}/stream', fx.stream_faces(rings, sides), look)
    stream_points, stream_normals, stream_visible = stream.CreatePointsAttr(), stream.GetNormalsAttr(), \
        stream.CreateVisibilityAttr()
    hidden_stream = np.zeros((rings * sides + 2, 3))
    # Pools: splash droplets (the liquid look) and bubbles / foam (white).
    foam = UsdShade.Material.Define(stage, f'/World/PourLiquid_{name}/foam_material')
    shader = UsdShade.Shader.Define(stage, f'/World/PourLiquid_{name}/foam_material/surface')
    shader.CreateIdAttr('UsdPreviewSurface')
    shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.93, .92, .88))
    shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(.35)
    foam.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
    pools = {}
    for pool, count, material, sphere in (('drops', fx.N_DROPS, look, icosphere(1)), ('bubbles', fx.N_BUBBLES, foam,
                                                                                    icosphere(0))):
        ops = []
        for k in range(count):
            xform = UsdGeom.Xform.Define(stage, f'/World/PourLiquid_{name}/{pool}/p{k}')
            translate = xform.AddTranslateOp()
            orient = xform.AddOrientOp() if pool == 'drops' else None
            scale = xform.AddScaleOp()
            define_mesh(f'/World/PourLiquid_{name}/{pool}/p{k}/sphere', sphere[1], material, sphere[0], sphere[0])
            ops.append((translate, orient, scale, xform.CreateVisibilityAttr()))
        pools[pool] = ops
    cache, stream_frames = {}, 0
    for code, frame in enumerate(sequence):
        if frame not in cache:
            time = float(frame_times[frame])
            mean, h, depth = fx.surface(time, radii, theta)
            top = np.c_[np.tile(wall, (1, 1)), mean + h[-1]]
            points = np.vstack([np.c_[wall, np.full(seg, fx.floor)], top, np.c_[wall, np.full(seg, fx.floor)],
                                [[0., 0., fx.floor], [0., 0., mean + h[0, 0]]],
                                np.c_[(radii[:, None] * cos).ravel(), (radii[:, None] * sin).ravel(),
                                      (mean + h[1:]).ravel()]])
            normals = mesh_normals(points, fill_faces)
            normals[:2 * seg] = np.c_[np.tile(np.c_[cos, sin], (2, 1)), np.zeros(2 * seg)]
            normals[2 * seg:3 * seg + 1] = [0., 0., -1.]
            cache = {frame: (points, normals, depth > .0005, fx.stream(time, rings, sides), fx.droplets(time),
                             fx.bubbles(time), fx.source_body(time))}
        points, normals, show_fill, tube, drops, bubbles, source = cache[frame]
        tc = Usd.TimeCode(code)
        fill_points.Set(vec(points), tc)
        fill_normals.Set(vec(normals), tc)
        fill_visible.Set(UsdGeom.Tokens.inherited if show_fill else UsdGeom.Tokens.invisible, tc)
        if source is None:
            body_points.Set(vec(hidden_body), tc)
            body_normals.Set(vec(np.tile([0., 0., 1.], (len(hidden_body), 1))), tc)
            body_visible.Set(UsdGeom.Tokens.invisible, tc)
        else:
            body_points.Set(vec(source[0]), tc)
            body_normals.Set(vec(source[1]), tc)
            body_visible.Set(UsdGeom.Tokens.inherited, tc)
        if tube is None:
            stream_points.Set(vec(hidden_stream), tc)
            stream_normals.Set(vec(np.tile([0., 0., 1.], (len(hidden_stream), 1))), tc)
            stream_visible.Set(UsdGeom.Tokens.invisible, tc)
        else:
            stream_points.Set(vec(tube[0]), tc)
            stream_normals.Set(vec(tube[1]), tc)
            stream_visible.Set(UsdGeom.Tokens.inherited, tc)
            stream_frames += 1
        visible, pos, quat, scale = drops
        for k, (translate, orient, size, vis) in enumerate(pools['drops']):
            translate.Set(Gf.Vec3d(*map(float, pos[k])), tc)
            orient.Set(Gf.Quatf(*map(float, quat[k])), tc)
            size.Set(Gf.Vec3f(*map(float, scale[k])), tc)
            vis.Set(UsdGeom.Tokens.inherited if visible[k] else UsdGeom.Tokens.invisible, tc)
        visible, pos, radius = bubbles
        for k, (translate, _, size, vis) in enumerate(pools['bubbles']):
            translate.Set(Gf.Vec3d(*map(float, pos[k])), tc)
            size.Set(Gf.Vec3f(*(float(radius[k]),) * 3), tc)
            vis.Set(UsdGeom.Tokens.inherited if visible[k] else UsdGeom.Tokens.invisible, tc)
    return dict(stream_frames=stream_frames, drops=len(fx.drop_t), bubbles=len(fx.bub['t']), seed=fx.seed,
                source_body_triangles=body_count,
                stops=[round(t, 3) for t, _ in fx.stops], drips=len(fx.drip_impulses))


def author_pour_liquids(stage, liquids, pour_frames, sequence, effects_inputs=None) -> dict:
    """Draw each task liquid (``pour_liquids``, pour-water task) from its recorded coupling state: the fill
    of the cup (a closed cylinder in the cup frame), the free surface in the source (a disc on the recorded plane, in
    the source frame), the falling stream (a tube along the recorded ballistic path, world frame) and spill puddles on
    the spill plane. Display only; physics is unchanged.

    Material (``render``): ``material`` {``asset``, ``look``} references a registered look (the asset's ``looks`` map,
    e.g. the refractive water of ``material:user:glass_water``); without it an opaque preview colour (``color``,
    ``roughness``). ``cast_shadows: false`` keeps the liquid's mesh shadow off the Gaussian-splat surfaces (it stays
    opaque there). A refractive liquid inside glass needs the opt-in RTPT transmission budget
    (``render.transmission_bounces``). The cup fill and the stream carry smooth vertex normals (flat facets show as
    stripes through refraction). ``render.effects`` ({seed, splash, bubbles, ripples, disturbance}) replaces the static
    fill and stream with the display motion of ``author_pour_effects``; it needs ``effects_inputs`` (all recorded times,
    pour states and body poses, and the frame times)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt
    receipt = {}
    for item in liquids:
        name, params = item['name'], item.get('params', {})
        style = item.get('render', {})
        material = style.get('material')
        if material:
            look_usd, look_prim = registered_look(material['asset'], material['look'])
            prim = stage.DefinePrim(f'/World/PourLiquid_{name}/material', 'Material')
            prim.GetReferences().AddReference(str(look_usd), look_prim)
            look = UsdShade.Material(prim)
        else:
            look = UsdShade.Material.Define(stage, f'/World/PourLiquid_{name}/material')
            shader = UsdShade.Shader.Define(stage, f'/World/PourLiquid_{name}/material/surface')
            shader.CreateIdAttr('UsdPreviewSurface')
            shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*style.get('color', [.95, .4, .04])))
            shader.CreateInput('roughness', Sdf.ValueTypeNames.Float).Set(float(style.get('roughness', .25)))
            shader.CreateInput('metallic', Sdf.ValueTypeNames.Float).Set(0.)
            look.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), 'surface')
        cast_shadows = bool(style.get('cast_shadows', True))
        fx = None
        if style.get('effects') and effects_inputs is not None:
            from humanoid_newton.rendering.pour_effects import PourEffects
            labels = effects_inputs['body_labels']
            body = {key: next(i for i, label in enumerate(labels) if label.rsplit('/', 1)[-1] == item[key])
                    for key in ('source', 'target')}
            poses = effects_inputs['body_poses']
            fx = PourEffects(effects_inputs['record_times'],
                             [json.loads(state).get(name, {}) for state in effects_inputs['record_states']],
                             poses[:, body['target']], params, source_poses=poses[:, body['source']],
                             style=style['effects'] if isinstance(style['effects'], dict) else {})
        states = [frame.get(name, {}) for frame in pour_frames]
        segments = 96
        theta = np.linspace(0., 2. * math.pi, segments, endpoint=False)

        def mesh(path, count, faces, normals=None):
            m = UsdGeom.Mesh.Define(stage, path)
            m.CreateFaceVertexCountsAttr([len(f) for f in faces])
            m.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
            m.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
            m.CreateDoubleSidedAttr(True)
            if normals is not None:
                m.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(normals, np.float32)))
                m.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
            UsdShade.MaterialBindingAPI.Apply(m.GetPrim()).Bind(look)
            if material:
                # RTPT shadow rays stop at refractive geometry unless this is set (assets/GAUSSIAN_SCENES.md section 8).
                m.GetPrim().CreateAttribute('primvars:enableFastRefractionShadow', Sdf.ValueTypeNames.Bool).Set(True)
            if not cast_shadows:
                m.GetPrim().CreateAttribute('primvars:doNotCastShadows', Sdf.ValueTypeNames.Bool).Set(True)
            return m, m.CreatePointsAttr(), m.CreateVisibilityAttr()

        def set_points(attr, points, code):
            attr.Set(Vt.Vec3fArray.FromNumpy(np.asarray(points, np.float32)), Usd.TimeCode(code))

        # Cup fill (cup frame): side rings (radial normals), then the bottom and top caps (own rings and centres).
        cup_r = float(params.get('cup_inner_radius_m', .0315)) - .0004
        floor = float(params.get('cup_floor_height_m', .006)) + .0004
        ring = np.c_[cup_r * np.cos(theta), cup_r * np.sin(theta)]
        n = segments
        faces = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
        faces += [(4 * n, 2 * n + (k + 1) % n, 2 * n + k) for k in range(n)]
        faces += [(4 * n + 1, 3 * n + k, 3 * n + (k + 1) % n) for k in range(n)]
        radial = np.c_[np.cos(theta), np.sin(theta), np.zeros(n)]
        fill_normals = np.vstack([radial, radial, np.tile([0., 0., -1.], (n, 1)), np.tile([0., 0., 1.], (n, 1)),
                                  [[0., 0., -1.], [0., 0., 1.]]])
        cup_path = f"/World/envs/env_0/objects/{item['target']}/pour_fill"
        if fx is None:
            _, cup_points, cup_visible = mesh(cup_path, 4 * n + 2, faces, fill_normals)
        # Source surface: centre plus the wall ring.
        src_r = float(params.get('inner_radius_m', .0345)) - .0004
        src_floor = float(params.get('floor_height_m', .005))
        rim = float(params.get('rim_height_m', .135))
        surface_path = f"/World/envs/env_0/objects/{item['source']}/pour_surface"
        if fx is None:
            _, surface_points, surface_visible = mesh(surface_path, segments + 1,
                                                      [(segments, k, (k + 1) % segments) for k in range(segments)])
        else:
            surface_path = f"/World/envs/env_0/objects/{item['source']}/pour_body"
        # Stream: ``rings`` x ``sides`` tube.
        rings, sides = 16, 16
        tube_faces = [(i * sides + k, i * sides + (k + 1) % sides, (i + 1) * sides + (k + 1) % sides, (i + 1) * sides + k)
                      for i in range(rings - 1) for k in range(sides)]
        if fx is None:
            stream_mesh, stream_points, stream_visible = mesh(f'/World/PourLiquid_{name}/stream', rings * sides,
                                                              tube_faces, np.zeros((rings * sides, 3)))
            stream_normals = stream_mesh.GetNormalsAttr()
        else:
            def decorate(prim, refractive):
                if material and refractive:
                    prim.CreateAttribute('primvars:enableFastRefractionShadow', Sdf.ValueTypeNames.Bool).Set(True)
                if not cast_shadows:
                    prim.CreateAttribute('primvars:doNotCastShadows', Sdf.ValueTypeNames.Bool).Set(True)
            effects_receipt = author_pour_effects(stage, name, item, look, fx, sequence, effects_inputs['frame_times'],
                                                  cup_path, decorate)
        angles = np.linspace(0., 2. * math.pi, sides, endpoint=False)
        streamed = 0
        for code, frame_index in enumerate(sequence):
            state = states[frame_index]
            if fx is None:
                fill = float(state.get('cup_fill_m') or 0.)
                top = floor + max(fill, 0.)
                bottom_ring, top_ring = np.c_[ring, np.full(n, floor)], np.c_[ring, np.full(n, top)]
                set_points(cup_points, np.vstack([bottom_ring, top_ring, bottom_ring, top_ring,
                                                  [[0., 0., floor], [0., 0., top]]]), code)
                cup_visible.Set(UsdGeom.Tokens.inherited if fill > .0005 else UsdGeom.Tokens.invisible,
                                Usd.TimeCode(code))
            if fx is not None:
                continue
            up = np.asarray(state.get('up_local') or [0., 0., 1.], float)
            offset = state.get('surface_offset_m')
            source_ml = float(state.get('volume_source_ml') or 0.)
            if offset is not None and up[2] > .05 and source_ml > .5:
                z = (float(offset) - up[0] * src_r * np.cos(theta) - up[1] * src_r * np.sin(theta)) / up[2]
                z = np.clip(z, src_floor + .0003, rim - .0005)
                centre = np.clip(float(offset) / up[2], src_floor + .0003, rim - .0005)
                set_points(surface_points, np.vstack([np.c_[src_r * np.cos(theta), src_r * np.sin(theta), z],
                                                      [[0., 0., centre]]]), code)
                surface_visible.Set(UsdGeom.Tokens.inherited, Usd.TimeCode(code))
            else:
                set_points(surface_points, np.zeros((segments + 1, 3)), code)
                surface_visible.Set(UsdGeom.Tokens.invisible, Usd.TimeCode(code))
            exit_p, velocity, landing = (state.get(k) for k in ('stream_exit_m', 'stream_velocity_m_s', 'stream_landing_m'))
            flow = float(state.get('flow_ml_s') or 0.) * 1.e-6
            if fx is not None:
                continue
            if state.get('pouring') and exit_p and velocity and landing and flow > 0.:
                start, v0, end = (np.asarray(v, float) for v in (exit_p, velocity, landing))
                drop = max(start[2] - end[2], 0.)
                t_end = (v0[2] + math.sqrt(v0[2] ** 2 + 2. * 9.81 * drop)) / 9.81 if drop > 0. else 0.
                ts = np.linspace(0., max(t_end, 1.e-3), rings)
                centres = start + v0 * ts[:, None] + np.c_[np.zeros((rings, 2)), -.5 * 9.81 * ts ** 2]
                speeds = np.linalg.norm(v0 + np.c_[np.zeros((rings, 2)), -9.81 * ts], axis=1)
                radii = np.clip(np.sqrt(flow / (math.pi * np.maximum(speeds, .05))), .0012, .0045)
                tangents = np.gradient(centres, axis=0)
                tangents /= np.maximum(np.linalg.norm(tangents, axis=1, keepdims=True), 1.e-9)
                points, normals = [], []
                for c, tangent, radius in zip(centres, tangents, radii):
                    side = np.cross(tangent, [0., 0., 1.]) if abs(tangent[2]) < .95 else np.cross(tangent, [1., 0., 0.])
                    side /= np.linalg.norm(side)
                    normal = np.cross(tangent, side)
                    out = np.cos(angles)[:, None] * side + np.sin(angles)[:, None] * normal
                    points.append(c + radius * out)
                    normals.append(out)
                set_points(stream_points, np.vstack(points), code)
                set_points(stream_normals, np.vstack(normals), code)
                stream_visible.Set(UsdGeom.Tokens.inherited, Usd.TimeCode(code))
                streamed += 1
            else:
                set_points(stream_points, np.zeros((rings * sides, 3)), code)
                set_points(stream_normals, np.tile([0., 0., 1.], (rings * sides, 1)), code)
                stream_visible.Set(UsdGeom.Tokens.invisible, Usd.TimeCode(code))
        # Puddles: one disc per spill cell (1.5 mm film), growing with the recorded spill.
        cells = sorted({key for state in states for key in (state.get('spills') or {})})[:24]
        cell_m = float(params.get('spill_cell_m', .01))
        plane = float(params.get('spill_plane_z_m', 1.18)) + .0008
        for index, key in enumerate(cells):
            x, y = (int(v) * cell_m for v in key.split(','))
            disc = UsdGeom.Cylinder.Define(stage, f'/World/PourLiquid_{name}/puddle_{index}')
            disc.CreateHeightAttr(.0015)
            disc.CreateRadiusAttr(1.)
            disc.CreateAxisAttr('Z')
            UsdShade.MaterialBindingAPI.Apply(disc.GetPrim()).Bind(look)
            if material:
                disc.GetPrim().CreateAttribute('primvars:enableFastRefractionShadow', Sdf.ValueTypeNames.Bool).Set(True)
            if not cast_shadows:
                disc.GetPrim().CreateAttribute('primvars:doNotCastShadows', Sdf.ValueTypeNames.Bool).Set(True)
            xform = UsdGeom.Xformable(disc)
            xform.AddTranslateOp().Set(Gf.Vec3d(x, y, plane))
            scale = xform.AddScaleOp()
            for code, frame_index in enumerate(sequence):
                ml = float((states[frame_index].get('spills') or {}).get(key, 0.))
                radius = math.sqrt(ml * 1.e-6 / .0015 / math.pi) if ml > 0. else 1.e-5
                scale.Set(Gf.Vec3f(radius, radius, 1.), Usd.TimeCode(code))
        final = states[-1] if states else {}
        receipt[name] = dict(cup_prim=cup_path, surface_prim=surface_path,
                             stream_frames=effects_receipt['stream_frames'] if fx is not None else streamed,
                             effects=effects_receipt if fx is not None else None, puddles=len(cells),
                             material=(dict(material, usd=str(Path(look_usd).relative_to(ROOT)), prim=look_prim)
                                       if material else dict(preview_color=style.get('color', [.95, .4, .04]))),
                             cast_shadows=cast_shadows,
                             final_cup_ml=final.get('volume_cup_ml'), final_spill_ml=final.get('volume_spill_ml'),
                             scope='Rendered state of the recorded task liquid (virtual coupling), not fluid simulation')
    return receipt


CAMERA_NAMES = ('world', 'follow', 'hand', 'third_person', 'head', 'wrist', 'chest')
# Robot-mounted cameras come from the registered robot manifest (``camera_mounts``); data-collection videos use them.
MOUNTED_CAMERAS = ('head', 'wrist', 'chest')


def robot_camera_mounts() -> dict:
    """The registered H2 + Sharpa camera mounts (``assets/robots/h2_sharpa/asset.json``)."""
    manifest = json.loads((ROOT / 'assets/robots/h2_sharpa/asset.json').read_text())
    return manifest['camera_mounts']['mounts']


def mounted_camera_poses(link_poses: np.ndarray, mount: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Eye, view direction and image up (world) per frame from the measured link poses ``[x y z qx qy qz qw]``."""
    from scipy.spatial.transform import Rotation
    link = Rotation.from_quat(link_poses[:, 3:7])
    camera = link * Rotation.from_euler('xyz', mount['rpy_deg'], degrees=True)
    eye = link_poses[:, :3] + link.apply(np.asarray(mount['position_m'], float))
    return eye, camera.apply([1., 0., 0.]), camera.apply([0., 0., 1.])


def frame_title(name, time_s, stage, support, screw_frame: dict, pour_frame: dict, no_glow=()) -> str:
    """The review overlay of one camera frame (rollout, contact sheet; camera videos for training stay clean)."""
    title = f'{name} | {time_s:.2f} s | {stage} | support {"ON" if support else "OFF"}'
    for thread_name, thread in screw_frame.items():
        flag = (" REMOVED" if thread.get("removed") else "") if thread_name in no_glow \
            else (" LIT" if thread["lit"] else "")
        title += f' | turns {thread["turns"]:.2f}{flag}'
    for liquid in pour_frame.values():
        title += f' | cup {liquid["volume_cup_ml"]:.0f} mL'
        if liquid.get('volume_spill_ml'):
            title += f' spill {liquid["volume_spill_ml"]:.1f} mL'
    return title


def compose_review(session: Path, videos: Path, cameras, receipt: dict) -> dict:
    """Rebuild ``rollout.mp4`` and the contact sheet from the clean camera videos of a checked render (no GPU).

    Used after one camera is re-rendered (a changed robot mount): the titles, the side-by-side layout and the sheet
    rows match ``render_photoreal``; frames are the receipt's ``source_record_indices`` of the recording."""
    import av
    from PIL import Image, ImageDraw, ImageFont
    sys.path.insert(0, str(ROOT / 'src'))
    from humanoid_newton.rendering.episode_render import VideoWriter
    experiment = json.loads((session / 'experiment.json').read_text())
    no_glow = {item['name'] for item in experiment['config'].get('screw_threads', [])
               if item.get('render', {}).get('glow', True) is False}
    with np.load(session / 'combined_states.npz', allow_pickle=False) as archive:
        times, stages = archive['time'].copy(), archive['manipulation_stage'].astype(str).copy()
        support = archive['support'].astype(bool).copy()
        screw_json = (archive['screw_state_json'].astype(str).copy() if 'screw_state_json' in archive.files
                      else np.full(len(times), '{}'))
        pour_json = (archive['pour_state_json'].astype(str).copy() if 'pour_state_json' in archive.files
                     else np.full(len(times), '{}'))
    records = np.asarray(receipt['source_record_indices'], int)
    tag = receipt['receipt_file'].rsplit('_render_receipt.json', 1)[0]
    containers = [av.open(str(videos / receipt['videos'][name])) for name in cameras]
    fps = int(round(float(containers[0].streams.video[0].average_rate)))
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    sheet_frames = set(np.linspace(0, len(records)-1, min(8, len(records)), dtype=int).tolist())
    rollout_path, rows, writer, frames = videos / 'rollout.mp4', [], None, 0
    partial = rollout_path.with_name('rollout.partial.mp4')
    try:
        for frame, decoded in enumerate(zip(*[container.decode(video=0) for container in containers])):
            record = int(records[frame])
            screw, pour = json.loads(screw_json[record] or '{}'), json.loads(pour_json[record] or '{}')
            titled, sampled = [], []
            for name, item in zip(cameras, decoded):
                image = Image.fromarray(item.to_ndarray(format='rgb24'))
                ImageDraw.Draw(image).text((10, 9), frame_title(name, times[record], stages[record], support[record],
                                                                 screw, pour, no_glow),
                                           font=font, fill='white', stroke_width=2, stroke_fill='black')
                titled.append(image)
                if frame == 0:
                    image.save(videos / f'{tag}_{name}_first.png')
                if frame in sheet_frames:
                    sampled.append(image.resize((480, 270), Image.Resampling.LANCZOS))
            combined = Image.new('RGB', (sum(image.width for image in titled), max(image.height for image in titled)),
                                 '#000000')
            x = 0
            for image in titled:
                combined.paste(image, (x, 0)); x += image.width
            if writer is None:
                writer = VideoWriter(partial, combined.size, fps)
            writer.write(np.asarray(combined))
            if sampled:
                row = Image.new('RGB', (480*len(sampled), 270), '#202830')
                for column, image in enumerate(sampled):
                    row.paste(image, (480*column, 0))
                rows.append(row)
            frames += 1
    finally:
        if writer is not None:
            writer.close()
        for container in containers:
            container.close()
    if frames != len(records):
        partial.unlink(missing_ok=True)
        raise RuntimeError(f'Recomposed {frames} of {len(records)} frames')
    partial.replace(rollout_path)
    sheet = Image.new('RGB', (rows[0].width, 270*len(rows)), '#202830')
    for row, image in enumerate(rows):
        sheet.paste(image, (0, row*270))
    sheet.save(videos / f'{tag}_contact_sheet.png')
    return dict(rollout=rollout_path.name, frames=frames, fps=fps, cameras=list(cameras),
                contact_sheet=f'{tag}_contact_sheet.png')


def focal_for_hfov(hfov_deg: float, aperture_mm: float = 36.) -> float:
    return aperture_mm / 2. / math.tan(math.radians(hfov_deg) / 2.)


def render_photoreal(output: Path, *, prepare_only=False, cameras=None, product_dir=None, rollout=None,
                     frame_index=None, fps=None, resolution=None, titles=True, preview_times=None, start_s=None,
                     display_config=None, variant='bare') -> dict:
    """Render the recorded independent scene with explicitly registered skin meshes (robot `variant`).

    ``cameras`` selects a subset of world/follow/hand/third_person/head/wrist/chest (default world, follow, hand).
    ``head``, ``wrist`` and ``chest`` follow the measured links at the registered robot camera mounts; ``third_person`` is the
    experiment's ``render.third_person_camera``. ``product_dir`` receives the stage, videos, stills and receipts
    (default ``output``). ``rollout`` additionally writes one side-by-side H.264 video of the selected cameras;
    ``frame_index`` writes its per-frame recorded time index (JSON lines). ``fps`` and ``resolution`` override the
    experiment's render profile for every camera (data collection: 30 fps, 640x480). ``titles=False`` keeps the
    per-camera videos free of overlays (training data); the rollout and the contact sheet keep their titles.
    ``preview_times`` renders only the frames nearest those recorded times as PNG stills (camera checks).
    ``start_s`` starts the videos at that recorded time (the receipt's ``source_times_s`` give every frame's time).
    ``display_config`` re-renders a recorded run with the display-only blocks of a registered config
    (``display_overrides``: liquid material, RTPT transmission budget; ``display_assets``: a prop's registered look
    variant).
    ``variant`` is the robot:h2_sharpa display variant (``bare`` by default, as every recorded H2 dataset; ``wrist_camera``
    adds the wrist camera module's display meshes). It changes the display only, never the data cameras.
    """
    sys.path.insert(0, str(ROOT / 'src'))
    from humanoid_newton.cli.hb import EXIT_REAL_ROBOT, real_robot_block
    if not prepare_only and real_robot_block('h2_sharpa_eai_render'):
        raise SystemExit(EXIT_REAL_ROBOT)
    from pxr import Gf, Usd, UsdGeom, Work
    Work.SetConcurrencyLimit(1)
    from PIL import Image, ImageDraw, ImageFont
    from humanoid_newton.engine.scene_builder import AssetSceneBuilder
    from humanoid_newton.runtime.project_catalog import build_project_scene
    from humanoid_newton.runtime.project_scene import author_scene_lighting
    from humanoid_newton.rendering.episode_render import (
        _CpuBuilders, VideoWriter, author_transforms, body_locals, pose_matrices,
    )
    from humanoid_newton.rendering.splat_render import apply_transmission_budget, frame_sequence, render_frames
    from h2_sharpa_display import author_motion, reference_display
    from render_gs_first_frame import add_camera, add_product

    experiment = json.loads((output / 'experiment.json').read_text())
    asset_swaps = []
    if display_config is not None:
        experiment['config'] = display_overrides(experiment['config'], display_config)
        experiment['scene_definition'], asset_swaps = display_assets(experiment['scene_definition'], display_config)
    definition = experiment['scene_definition']
    tag = 'eai' if definition['id'].startswith('eai_') else definition['id']  # EAI keeps its existing names
    profile = experiment['config']['render']
    fps = float(fps or profile['fps'])
    size = tuple(resolution or profile['resolution'])
    with np.load(output / 'combined_states.npz', allow_pickle=False) as archive:
        times = archive['time'].copy()
        poses = archive['body_q'].copy()
        labels = archive['body_labels'].astype(str).tolist()
        support = archive['support'].astype(bool).copy()
        stages = archive['manipulation_stage'].astype(str).copy()
        screw_json = (archive['screw_state_json'].astype(str).copy() if 'screw_state_json' in archive.files
                      else np.full(len(times), '{}'))
        pour_json = (archive['pour_state_json'].astype(str).copy() if 'pour_state_json' in archive.files
                     else np.full(len(times), '{}'))
    if (len(times) < 1 or poses.shape != (len(times), len(labels), 7)
            or not np.isfinite(poses).all() or not np.isfinite(times).all()
            or np.any(np.diff(times) <= 0) or fps <= 0):
        raise ValueError('Invalid measured EAI replay timing/body-pose contract')
    first = max(float(times[0]), float(start_s)) if start_s is not None else float(times[0])
    frame_times = first + np.arange(int(math.floor((times[-1]-first)*fps))+1)/fps
    if preview_times:
        frame_times = np.asarray(preview_times, float)
    records = nearest_indices(times, frame_times)
    frame_poses = poses[records]
    sequence = frame_sequence(len(records))
    selected = tuple(cameras or CAMERA_NAMES[:3])
    if not selected or set(selected) - set(CAMERA_NAMES) or len(set(selected)) != len(selected):
        raise ValueError(f'cameras must be distinct names of {CAMERA_NAMES}')
    products_out = Path(product_dir) if product_dir is not None else output
    products_out.mkdir(parents=True, exist_ok=True)
    paths = dict(world=products_out/f'combined_h2_sharpa_{tag}.mp4',
                 follow=products_out/f'{tag}_follow.mp4', hand=products_out/f'{tag}_hand_closeup.mp4',
                 third_person=products_out/'third_person.mp4', head=products_out/'head.mp4',
                 wrist=products_out/'wrist.mp4', chest=products_out/'chest.mp4')
    paths = {name: path for name, path in paths.items() if name in selected and not preview_times}
    present = [str(path) for path in [*paths.values(), *([Path(rollout)] if rollout else [])] if path.exists()]
    if present:
        raise FileExistsError(f'Preserve existing measured render products: {present}')

    stage_path = products_out / f'{tag}_render.usdc'
    stage = Usd.Stage.CreateNew(str(stage_path))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    scene = AssetSceneBuilder(_CpuBuilders(), stage)
    scene.builder.begin_world()
    build_project_scene(scene, definition)
    scene.builder.end_world()
    scene_labels = list(scene.builder.body_label)
    source_index = {label: index for index, label in enumerate(labels)}
    if any(label not in source_index for label in scene_labels):
        raise ValueError('Recorded EAI props differ from the independently rebuilt shared scene')
    if scene_labels:
        scene_world = pose_matrices(frame_poses[:, [source_index[label] for label in scene_labels]])
        author_transforms(stage, scene_labels, body_locals(stage, scene_labels, scene_world), sequence)
    author_scene_lighting(stage, definition)
    screw_frames = [json.loads(screw_json[record]) for record in records]
    lit_receipt = author_lit_parts(stage, experiment['config'].get('screw_threads', []), screw_frames, sequence)
    # Threads that are not lamps (render.glow false, the bottle cap) show removed instead of LIT in the overlay.
    no_glow = {item['name'] for item in experiment['config'].get('screw_threads', [])
               if item.get('render', {}).get('glow', True) is False}
    pour_frames = [json.loads(pour_json[record]) for record in records]
    pour_receipt = (author_pour_liquids(stage, experiment['config']['pour_liquids'], pour_frames, sequence,
                                        effects_inputs=dict(record_times=times, record_states=pour_json,
                                                            body_poses=poses, body_labels=labels,
                                                            frame_times=frame_times))
                    if experiment['config'].get('pour_liquids') else {})
    bindings, display = reference_display(stage, variant=variant)
    display.update(author_motion(stage, bindings, labels, frame_poses, sequence))

    world_profile, hand_profile = profile['world_camera'], profile['hand_camera']
    hand_size = tuple(resolution or hand_profile.get('resolution', [640, 480]))
    mounts = robot_camera_mounts() if set(selected) & set(MOUNTED_CAMERAS) else {}
    # An optional follow_camera {"offset_m", "focal_mm"} sets its own eye offset from the measured pelvis.
    cameras = [('world', world_profile, size), ('follow', profile.get('follow_camera', world_profile), size),
               ('hand', hand_profile, hand_size)]
    if 'third_person' in selected:
        cameras.append(('third_person', profile['third_person_camera'], size))
    for name in MOUNTED_CAMERAS:
        if name in selected:
            mount = mounts[name]
            cameras.append((name, dict(mount, focal_mm=focal_for_hfov(mount['hfov_deg'])),
                            tuple(resolution or mount['resolution'])))
    cameras = sorted((camera for camera in cameras if camera[0] in selected), key=lambda camera: selected.index(camera[0]))
    products = []
    pelvis_index = next(i for i, label in enumerate(labels) if label.rsplit('/', 1)[-1] == 'pelvis')
    for index, (name, camera_profile, camera_size) in enumerate(cameras):
        if name in MOUNTED_CAMERAS:
            link = next(i for i, label in enumerate(labels) if label.rsplit('/', 1)[-1] == camera_profile['link'])
            eyes, views, ups = mounted_camera_poses(frame_poses[:, link], camera_profile)
            camera = add_camera(stage, f'/Render/EaiCamera{index}', eyes[sequence[0]], eyes[sequence[0]] + views[sequence[0]],
                                camera_profile['focal_mm'], up=ups[sequence[0]],
                                vertical_aperture=36.*camera_size[1]/camera_size[0])
            xform = UsdGeom.Xformable(camera)
            xform.ClearXformOpOrder()
            op = xform.AddTransformOp(opSuffix='robot_mount')
            for code, frame in enumerate(sequence):
                op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, eyes[frame])),
                                               Gf.Vec3d(*map(float, eyes[frame] + views[frame])),
                                               Gf.Vec3d(*map(float, ups[frame]))).GetInverse(), Usd.TimeCode(code))
            # Robot cameras see the hand at a few centimetres.
            camera.GetClippingRangeAttr().Set(Gf.Vec2f(.005, 1000))
            products.append(add_product(stage, f'/Render/EaiProduct{index}', camera, camera_size,
                                        16, 'RealTimePathTracing', 'reinhard'))
            continue
        if 'offset_m' in camera_profile:
            target = frame_poses[sequence[0], pelvis_index, :3].astype(float)
            eye = target + np.asarray(camera_profile['offset_m'], dtype=float)
        else:
            eye = np.asarray(camera_profile['eye_m'], dtype=float)
            target = np.asarray(camera_profile['target_m'], dtype=float)
        camera = add_camera(stage, f'/Render/EaiCamera{index}', eye, target, camera_profile['focal_mm'],
                            vertical_aperture=36.*camera_size[1]/camera_size[0])
        if name == 'follow':
            xform = UsdGeom.Xformable(camera)
            xform.ClearXformOpOrder()
            op = xform.AddTransformOp(opSuffix='follow_measured_pelvis')
            for code, frame in enumerate(sequence):
                measured_target = frame_poses[frame, pelvis_index, :3]
                measured_eye = measured_target + (eye-target)
                op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*map(float, measured_eye)),
                                               Gf.Vec3d(*map(float, measured_target)),
                                               Gf.Vec3d(0, 0, 1)).GetInverse(), Usd.TimeCode(code))
        products.append(add_product(stage, f'/Render/EaiProduct{index}', camera, camera_size,
                                    16, 'RealTimePathTracing', 'reinhard'))
    if profile.get('transmission_bounces'):
        # Opt-in profile part for nested refractive volumes (glass holding the refractive liquid).
        apply_transmission_budget(stage, products, int(profile['transmission_bounces']))
    stage.SetStartTimeCode(0)
    stage.SetEndTimeCode(len(sequence)-1)
    stage.SetTimeCodesPerSecond(1)
    stage.GetRootLayer().Save()
    (products_out/f'{tag}_display_receipt.json').write_text(json.dumps(display, indent=2)+'\n')
    if prepare_only:
        return dict(stage=str(stage_path), prepared_frames=len(records), display=display, gpu_used=False)

    if preview_times:
        stills = []
        for frame, images in enumerate(render_frames(stage_path, products, len(records), products_out/f'{tag}_render.log')):
            for (name, _, _), array in zip(cameras, images):
                still = products_out/f'preview_{name}_{float(times[records[frame]]):07.2f}s.png'
                Image.fromarray(np.clip(array, 0, 255).astype(np.uint8)).save(still)
                stills.append(str(still))
        return dict(stills=stills, preview_times_s=times[records].tolist(), physics_steps=0,
                    display_assets=asset_swaps)

    writers = {name: VideoWriter(paths[name], camera_size, int(fps)) for name, _, camera_size in cameras}
    rollout_size = (sum(camera_size[0] for _, _, camera_size in cameras), max(camera_size[1] for _, _, camera_size in cameras))
    if rollout:
        writers['rollout'] = VideoWriter(Path(rollout), rollout_size, int(fps))
    sheet_width = sum(480 if name != 'hand' else 360 for name, _, _ in cameras)
    font = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 18)
    sheet_frames = set(np.linspace(0, len(records)-1, min(8, len(records)), dtype=int).tolist())
    rows = []
    rendered = 0
    try:
        for frame, images in enumerate(render_frames(stage_path, products, len(records), products_out/f'{tag}_render.log')):
            record = int(records[frame])
            sampled, titled = [], []
            for (name, _, _), array in zip(cameras, images):
                image = Image.fromarray(np.clip(array, 0, 255).astype(np.uint8))
                if not titles:
                    writers[name].write(np.asarray(image))
                    image = image.copy()
                draw = ImageDraw.Draw(image)
                title = frame_title(name, times[record], stages[record], support[record], screw_frames[frame],
                                    pour_frames[frame], no_glow)
                draw.text((10, 9), title, font=font, fill='white', stroke_width=2, stroke_fill='black')
                if titles:
                    writers[name].write(np.asarray(image))
                titled.append(image)
                if frame == 0:
                    image.save(products_out/f'{tag}_{name}_first.png')
                if frame in sheet_frames:
                    width = 480 if name != 'hand' else 360
                    sampled.append(image.resize((width, 270), Image.Resampling.LANCZOS))
                if frame == len(records)-1 and name in ('world', 'hand'):
                    image.save(products_out/f'{tag}_{name}_keyframe.png')
            if rollout:
                combined = Image.new('RGB', rollout_size, '#000000')
                x = 0
                for image in titled:
                    combined.paste(image, (x, 0)); x += image.width
                writers['rollout'].write(np.asarray(combined))
            if sampled:
                row = Image.new('RGB', (sheet_width, 270), '#202830')
                x = 0
                for image in sampled:
                    row.paste(image, (x, 0)); x += image.width
                rows.append(row)
            rendered += 1
            if frame == 0 or (frame+1) % max(1, int(fps)*5) == 0:
                print(json.dumps({'rendered_frames': rendered, 'total_frames': len(records),
                                  'measured_time_s': float(times[record]), 'stage': str(stages[record])}), flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    if rendered != len(records):
        raise RuntimeError(f'Incomplete EAI video render: {rendered}/{len(records)}')
    sheet = Image.new('RGB', (sheet_width, 270*len(rows)), '#202830')
    for row, image in enumerate(rows):
        sheet.paste(image, (0, row*270))
    sheet.save(products_out/f'{tag}_contact_sheet.png')
    if frame_index:
        with Path(frame_index).open('w') as stream:
            for frame, record in enumerate(records):
                threads = screw_frames[frame]
                stream.write(json.dumps(dict(frame_index=frame, simulation_s=float(times[record]),
                                             stage=str(stages[record]), source='offline replay of recorded states',
                                             threads={key: dict(turns=value['turns'], lit=value['lit'])
                                                      for key, value in threads.items()},
                                             liquids={key: dict(source_ml=value['volume_source_ml'],
                                                                cup_ml=value['volume_cup_ml'],
                                                                spill_ml=value['volume_spill_ml'], pouring=value['pouring'])
                                                      for key, value in pour_frames[frame].items()})) + '\n')
    receipt = dict(videos={key: path.name for key, path in paths.items()}, video_frames=rendered,
                   rollout=dict(path=str(rollout), size=list(rollout_size), cameras=[name for name, _, _ in cameras])
                   if rollout else None, titles_in_camera_videos=bool(titles),
                   camera_mounts={name: mounts[name] for name in MOUNTED_CAMERAS if name in mounts and name in selected},
                   fps=fps, resolution={name: camera_size for name, _, camera_size in cameras},
                   codec='h264', pixel_format='yuv420p', faststart=True,
                   source_record_indices=records.tolist(), source_times_s=times[records].tolist(),
                   first_recorded_time_s=float(times[0]), last_recorded_time_s=float(times[-1]),
                   source_scene=definition, source_camera_profile=profile,
                   follow_camera='Measured pelvis target with the registered world camera eye-target vector',
                   interpolation='Nearest recorded physical body world poses, no physics integration',
                   all_camera_timestamps_synchronized=True, physics_steps=0, display=display, lit_parts=lit_receipt,
                   liquids=pour_receipt, transmission_bounces=profile.get('transmission_bounces'),
                   display_config=str(Path(display_config).resolve().relative_to(ROOT)) if display_config else None,
                   display_assets=asset_swaps, receipt_file=f'{tag}_render_receipt.json')
    (products_out/receipt['receipt_file']).write_text(json.dumps(receipt, indent=2)+'\n')
    return receipt


def compose_rollout(inputs, output_path: Path) -> dict:
    """Side-by-side H.264 composition of already rendered, frame-synchronized replay videos (no GPU)."""
    import av
    from humanoid_newton.rendering.episode_render import VideoWriter
    containers = [av.open(str(path)) for path in inputs]
    streams = [container.decode(video=0) for container in containers]
    fps = int(round(float(containers[0].streams.video[0].average_rate)))
    writer, frames = None, 0
    try:
        for decoded in zip(*streams):
            images = [frame.to_ndarray(format='rgb24') for frame in decoded]
            height = max(image.shape[0] for image in images)
            canvas = np.zeros((height, sum(image.shape[1] for image in images), 3), np.uint8)
            x = 0
            for image in images:
                canvas[:image.shape[0], x:x+image.shape[1]] = image; x += image.shape[1]
            if writer is None:
                writer = VideoWriter(Path(output_path), (canvas.shape[1], canvas.shape[0]), fps)
            writer.write(canvas)
            frames += 1
    finally:
        if writer is not None:
            writer.close()
        for container in containers:
            container.close()
    counts = [container_frames(path) for path in inputs]
    if any(count != frames for count in counts):
        raise RuntimeError(f'Composed {frames} frames from inputs of {counts} frames')
    return dict(rollout=str(output_path), frames=frames, fps=fps, inputs=[str(path) for path in inputs])


def container_frames(path) -> int:
    import av
    with av.open(str(path)) as container:
        return sum(1 for _ in container.decode(video=0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Existing combined run evidence directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--photoreal', action='store_true', help='Measured EAI scene with registered new-skin display')
    mode.add_argument('--urdf-preview', action='store_true', help='Original bare URDF diagnostic renderer')
    parser.add_argument('--prepare-only', action='store_true', help='Compose the photoreal replay stage on CPU only')
    parser.add_argument('--cameras', help='Comma-separated subset of world,follow,hand (default: all)')
    parser.add_argument('--products-dir', type=Path, help='Directory for the stage, videos and stills (default: --output)')
    parser.add_argument('--rollout', type=Path, help='Also write one side-by-side H.264 video of the selected cameras')
    parser.add_argument('--frame-index', type=Path, help='JSON-lines recorded-time index of the rollout frames')
    parser.add_argument('--compose-from', help='Comma-separated rendered videos to compose into --rollout (no GPU)')
    parser.add_argument('--fps', type=float, help='Override the experiment render fps for every camera')
    parser.add_argument('--resolution', type=int, nargs=2, metavar=('WIDTH', 'HEIGHT'),
                        help='Override every camera resolution')
    parser.add_argument('--no-titles', action='store_true', help='Camera videos without overlays (training data)')
    parser.add_argument('--preview-times', help='Comma-separated recorded times (s): render only these PNG stills')
    parser.add_argument('--start-s', type=float, help='Start the videos at this recorded time (s), e.g. after the '
                        'runtime start-up')
    parser.add_argument('--display-config', type=Path, help='Registered experiment config whose display-only blocks '
                        '(pour liquid render, render.transmission_bounces, prop look variants) replace the recorded ones')
    parser.add_argument('--robot-variant', help='robot:h2_sharpa variant of the photoreal replay (asked when omitted)')
    args = parser.parse_args()
    output = args.output.resolve()
    if args.compose_from:
        if not args.rollout:
            parser.error('--compose-from needs --rollout')
        sys.path.insert(0, str(ROOT / 'src'))
        print(json.dumps(compose_rollout([Path(item) for item in args.compose_from.split(',')], args.rollout), indent=2))
        return
    photoreal = args.photoreal or ((output/'experiment.json').is_file() and not args.urdf_preview)
    if args.prepare_only and not photoreal:
        parser.error('--prepare-only needs the photoreal EAI replay')
    if photoreal:
        sys.path.insert(0, str(ROOT / 'src'))
        from h2_sharpa_display import choose_variant
    result = (render_photoreal(output, prepare_only=args.prepare_only,
                               cameras=args.cameras.split(',') if args.cameras else None,
                               product_dir=args.products_dir, rollout=args.rollout, frame_index=args.frame_index,
                               fps=args.fps, resolution=args.resolution, titles=not args.no_titles,
                               preview_times=[float(v) for v in args.preview_times.split(',')] if args.preview_times else None,
                               start_s=args.start_s, display_config=args.display_config,
                               variant=choose_variant(args.robot_variant))
              if photoreal else render(output))
    if photoreal and not args.prepare_only and not args.preview_times:
        result = dict(videos=result['videos'], video_frames=result['video_frames'], fps=result['fps'],
                      receipt=result['receipt_file'], physics_steps=0)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
