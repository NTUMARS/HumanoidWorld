"""Live robot-camera frames (head and chest; also wrist for the 3-camera checkpoints) of a running H2 + Sharpa
episode for a camera-conditioned policy
(h2_sharpa_policy_eval.py), rendered as the offline renderer (h2_sonic_sharpa_render.render_photoreal) renders a recorded
episode, so that the policy sees what it was trained on (the a18 data: head + chest, 640x480, no titles).

The stage is render_photoreal's own replay stage, prepared once (``prepare_only``) from a two-record session at the
episode's first state: the registered scene with the task layout and lighting, the H2 display, the liquid look and
effects meshes, the head/chest products of the registered camera mounts and the RTPT transmission budget of the
experiment's render profile. Per frame, instead of authored time samples, the moving prims take values through OVRTX
(as b4_live_cameras.py): robot display meshes, free props and the two cameras get world transforms, the liquid meshes
get points and normals, splash drops and bubbles get world transforms (hidden ones a zero scale). The liquid display is
PourEffects of the coupling states recorded so far (causal: only the past). The project splat profile is the stage's
(RealTimePathTracing 16 spp per step, no DLSS frame generation); the first frame is stepped 1 + WARMUP_FRAMES times,
later ones ``steps_per_frame`` times.

``LiveCameraProcess`` runs the renderer in a spawned child process (its own CUDA context), outside the simulation.
"""
from __future__ import annotations

import json
import math
import multiprocessing as mp
from pathlib import Path
import queue
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
VIEWS = ('head', 'chest')
SIZE = (640, 480)
STEP_DELTA_S = .1  # splat_render's renderer step delta time


def _paths():
    for path in (ROOT / 'src', ROOT / 'evaluation/runners'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def prepare_session(directory: Path, experiment: dict, first: dict) -> Path:
    """A two-record replay session at the first state (render_photoreal needs a strictly increasing time axis)."""
    session = Path(directory) / 'live_session'
    session.mkdir(parents=True, exist_ok=True)
    (session / 'experiment.json').write_text(json.dumps(experiment))
    body_q = np.asarray(first['body_q'], np.float32)
    pour = json.dumps(first.get('pour', {}))
    np.savez_compressed(session / 'combined_states.npz', time=np.array([0., .02]), body_q=np.stack([body_q, body_q]),
                        body_labels=np.asarray(first['body_labels']), support=np.array([True, True]),
                        manipulation_stage=np.array(['policy', 'policy']), screw_state_json=np.array(['{}', '{}']),
                        pour_state_json=np.array([pour, pour]))
    return session


class LiveCameras:
    def __init__(self, directory, experiment, first, steps_per_frame=8, views=VIEWS):
        _paths()
        import ovrtx
        from pxr import Gf, Usd, UsdGeom
        from h2_sonic_sharpa_render import render_photoreal, robot_camera_mounts, focal_for_hfov  # noqa: F401
        from h2_sharpa_display import reference_display
        self.Gf = Gf
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.steps_per_frame, self.frames = int(steps_per_frame), 0
        self.labels = [str(label) for label in first['body_labels']]
        self.experiment = experiment
        self.views = tuple(views)  # registered robot mounts (head, chest; wrist for the 3-camera models)
        session = prepare_session(self.directory, experiment, first)
        stage_dir = self.directory / 'live_stage'
        prepared = render_photoreal(session, prepare_only=True, cameras=list(self.views), product_dir=stage_dir,
                                    fps=30, resolution=SIZE, titles=False)
        path = Path(prepared['stage'])
        stage = Usd.Stage.Open(str(path))
        # Robot display: the same mesh bindings render_photoreal authored (reference_display on a scratch stage).
        scratch = Usd.Stage.CreateInMemory()
        self.display_bindings, _ = reference_display(scratch)
        del scratch
        self.robot_paths = [item['stage_mesh'] for item in self.display_bindings]
        if any(not stage.GetPrimAtPath(p) for p in self.robot_paths):
            raise RuntimeError('robot display meshes differ from the prepared stage')
        # Free props: every scene body prim present on the stage (fixed ones keep their pose).
        index = {label: i for i, label in enumerate(self.labels)}
        robot_count = int(first['robot_body_count'])
        self.prop_paths = [label for label in self.labels[robot_count:] if stage.GetPrimAtPath(label)]
        self.prop_rows = [index[label] for label in self.prop_paths]
        # Cameras in views order (render_photoreal sorts by the selected order): /Render/EaiCamera{k}.
        self.camera_paths = [f'/Render/EaiCamera{k}' for k in range(len(self.views))]
        self.product_paths = [f'/Render/EaiProduct{k}' for k in range(len(self.views))]
        mounts = robot_camera_mounts()
        self.mounts = [mounts[name] for name in self.views]
        self.mount_rows = [next(i for i, label in enumerate(self.labels) if label.rsplit('/', 1)[-1] == m['link'])
                           for m in self.mounts]
        # Liquids with display effects (the a18 pour look).
        self.liquids = []
        for item in experiment['config'].get('pour_liquids', []):
            name = item['name']
            entry = dict(item=item, name=name,
                         fill=f"/World/envs/env_0/objects/{item['target']}/pour_fill",
                         body=f"/World/envs/env_0/objects/{item['source']}/pour_body",
                         stream=f'/World/PourLiquid_{name}/stream',
                         drops=[f'/World/PourLiquid_{name}/drops/p{k}' for k in range(128)],
                         bubbles=[f'/World/PourLiquid_{name}/bubbles/p{k}' for k in range(240)],
                         source_row=next(i for i, label in enumerate(self.labels) if label.rsplit('/', 1)[-1] == item['source']),
                         target_row=next(i for i, label in enumerate(self.labels) if label.rsplit('/', 1)[-1] == item['target']))
            for key in ('fill', 'body', 'stream'):
                if not stage.GetPrimAtPath(entry[key]):
                    raise RuntimeError(f'liquid prim missing: {entry[key]}')
            entry['counts'] = {key: len(UsdGeom.Mesh(stage.GetPrimAtPath(entry[key])).GetPointsAttr().Get(Usd.TimeCode(0)))
                               for key in ('fill', 'body', 'stream')}
            entry['pool_present'] = all(stage.GetPrimAtPath(p) for p in entry['drops'] + entry['bubbles'])
            self.liquids.append(entry)
        # Visibility is driven by geometry here (collapsed points, zero scale): clear the authored visibility samples.
        for entry in self.liquids:
            for p in [entry['fill'], entry['body'], entry['stream']] + entry['drops'] + entry['bubbles']:
                prim = stage.GetPrimAtPath(p)
                if not prim:
                    continue
                attribute = UsdGeom.Imageable(prim).GetVisibilityAttr()
                if attribute:
                    attribute.Clear()
                    attribute.Set(UsdGeom.Tokens.inherited)
        # The replay stage animates through time samples; the renderer would re-apply them every step (its clock
        # advances) over the live writes. Freeze every sampled attribute at its first-frame value.
        frozen = 0
        for prim in stage.Traverse():
            for attribute in prim.GetAttributes():
                if attribute.GetNumTimeSamples():
                    value = attribute.Get(Usd.TimeCode(0))
                    attribute.Clear()
                    if value is not None:
                        attribute.Set(value)
                    frozen += 1
        self.frozen_attributes = frozen
        # Lamps (screw threads with a lit display, h2_sonic_sharpa_render.author_lit_parts): the sphere light and the
        # glass emission follow the thread's live `lit` state (full level at once: one rendered frame per query).
        self.lamps = []
        for thread in experiment['config'].get('screw_threads', []):
            part = f"/World/envs/env_0/objects/{thread['part']}"
            light = f'{part}/lit_light'
            if thread.get('render', {}).get('glow', True) is False or not stage.GetPrimAtPath(light):
                continue
            self.lamps.append(dict(name=thread['name'], light=light, shader=f'{part}/visual/Materials/GLASS/OmniPBR',
                                   preview=f'{part}/visual/Materials/GLASS/pbr_shader', level=0.))
        self.lamp_error = None
        stage.GetRootLayer().Save()
        del stage
        self.stage_path = path
        self.renderer, self.bindings = None, {}
        try:
            self.renderer = ovrtx.Renderer(ovrtx.RendererConfig(
                log_file_path=str(self.directory / 'live_cameras_ovrtx.log'), read_gpu_transforms=False,
                keep_system_alive=True, suppress_deprecation_warnings=True,
                texture_streaming_mode=ovrtx.TextureStreamingMode.SYNCHRONOUS))
            self.renderer.open_usd(str(path))
            groups = dict(robot=self.robot_paths, props=self.prop_paths, cameras=self.camera_paths)
            for entry in self.liquids:
                groups[f'{entry["name"]}_pool'] = entry['drops'] + entry['bubbles']
            for key, paths in groups.items():
                if not paths:
                    continue
                self.renderer.write_attribute(paths, 'omni:resetXformStack', np.ones(len(paths), dtype=np.bool_))
                binding = self.renderer.bind_attribute(paths, 'omni:xform', semantic=ovrtx.Semantic.XFORM_MAT4x4,
                                                       prim_mode=ovrtx.PrimMode.EXISTING_ONLY)
                if binding is None:
                    raise RuntimeError(f'OVRTX transform binding failed: {key}')
                self.bindings[key] = binding
        except BaseException:
            self.close()
            raise

    # -- per-frame values --------------------------------------------------------------------------------------------
    @staticmethod
    def _rows(m):
        return np.swapaxes(m, -1, -2)  # column-vector -> USD row-vector

    def _camera_rows(self, body_q):
        from h2_sonic_sharpa_render import mounted_camera_poses
        out = []
        for mount, row in zip(self.mounts, self.mount_rows):
            eyes, views, ups = mounted_camera_poses(np.asarray(body_q, float)[None, row], mount)
            look = self.Gf.Matrix4d().SetLookAt(self.Gf.Vec3d(*map(float, eyes[0])),
                                                self.Gf.Vec3d(*map(float, eyes[0] + views[0])),
                                                self.Gf.Vec3d(*map(float, ups[0]))).GetInverse()
            out.append(np.array(look, dtype=np.float64))  # already USD row-vector convention
        return np.stack(out)

    def _liquid(self, entry, frame):
        """Fill/body/stream points and normals and the pool matrices at the frame's time from the past states."""
        from humanoid_newton.rendering.pour_effects import PourEffects, mesh_normals
        item, name = entry['item'], entry['name']
        history = frame['pour_history']
        times = np.asarray(history['time'], float)
        states = [json.loads(s).get(name, {}) for s in history['states']]
        style = item.get('render', {}).get('effects')
        fx = PourEffects(times, states, np.asarray(history['target_pose'], float), item.get('params', {}),
                         source_poses=np.asarray(history['source_pose'], float),
                         style=style if isinstance(style, dict) else {})
        t = float(frame['time_s'])
        seg, nr = 96, 24
        theta = np.linspace(0., 2. * math.pi, seg, endpoint=False)
        radii = fx.fill_r * np.arange(1, nr + 1) / nr
        cos, sin = np.cos(theta), np.sin(theta)
        wall = np.c_[fx.fill_r * cos, fx.fill_r * sin]
        mean, h, depth = fx.surface(t, radii, theta)
        top = np.c_[wall, mean + h[-1]]
        points = np.vstack([np.c_[wall, np.full(seg, fx.floor)], top, np.c_[wall, np.full(seg, fx.floor)],
                            [[0., 0., fx.floor], [0., 0., mean + h[0, 0]]],
                            np.c_[(radii[:, None] * cos).ravel(), (radii[:, None] * sin).ravel(), (mean + h[1:]).ravel()]])
        if entry.get('fill_faces') is None:
            base = [3 * seg + 2 + j * seg for j in range(nr)]
            tris = []
            for k in range(seg):
                k1 = (k + 1) % seg
                tris += [(k, k1, seg + k1), (k, seg + k1, seg + k), (3 * seg, 2 * seg + k1, 2 * seg + k),
                         (3 * seg + 1, base[0] + k, base[0] + k1)]
                for j in range(nr - 1):
                    a, b, c, d = base[j] + k, base[j + 1] + k, base[j + 1] + k1, base[j] + k1
                    tris += [(a, b, c), (a, c, d)]
            entry['fill_faces'] = np.asarray(tris)
        normals = mesh_normals(points, entry['fill_faces'])
        normals[:2 * seg] = np.c_[np.tile(np.c_[cos, sin], (2, 1)), np.zeros(2 * seg)]
        normals[2 * seg:3 * seg + 1] = [0., 0., -1.]
        if depth <= .0005:
            points = np.zeros_like(points)
        values = dict(fill=(points, normals))
        source = fx.source_body(t)
        count = entry['counts']['body']
        values['body'] = (np.zeros((count, 3)), np.tile([0., 0., 1.], (count, 1))) if source is None else source
        tube = fx.stream(t, 40, 20)
        count = entry['counts']['stream']
        values['stream'] = (np.zeros((count, 3)), np.tile([0., 0., 1.], (count, 1))) if tube is None else tube
        visible, pos, quat, scale = fx.droplets(t)
        from scipy.spatial.transform import Rotation
        mats = []
        for k in range(len(entry['drops'])):
            m = np.eye(4)
            if visible[k]:
                w, x, y, z = map(float, quat[k])
                m[:3, :3] = Rotation.from_quat([x, y, z, w]).as_matrix() @ np.diag(np.asarray(scale[k], float))
            else:
                m[:3, :3] = 0.
            m[:3, 3] = pos[k]
            mats.append(m)
        visible, pos, radius = fx.bubbles(t)
        for k in range(len(entry['bubbles'])):
            m = np.eye(4)
            m[:3, :3] *= float(radius[k]) if visible[k] else 0.
            m[:3, 3] = pos[k]
            mats.append(m)
        values['pool'] = np.stack(mats)
        return values

    def _lamps(self, frame):
        for lamp in self.lamps:
            level = 1. if (frame.get('screw') or {}).get(lamp['name'], {}).get('lit') else 0.
            if level == lamp['level'] or self.lamp_error:
                continue
            try:
                self.renderer.write_attribute([lamp['light']], 'inputs:intensity', np.array([2.5e5 * level], np.float32))
                self.renderer.write_attribute([lamp['shader']], 'inputs:emissive_intensity',
                                              np.array([8.e3 * level], np.float32))
                self.renderer.write_attribute([lamp['preview']], 'inputs:emissiveColor',
                                              np.array([[level, .85 * level, .55 * level]], np.float32))
                lamp['level'] = level
            except Exception as error:  # noqa: BLE001 - fall back to the unlit look, with a notice
                self.lamp_error = f'{type(error).__name__}: {error}'
                print(f'[live_cameras] lit look not written ({self.lamp_error}); the lamp renders unlit', flush=True)

    def _write(self, frame):
        body_q = np.asarray(frame['body_q'], float)
        self._lamps(frame)
        from humanoid_newton.rendering.episode_render import pose_matrices
        from h2_sharpa_display import mesh_world_tracks
        robot = mesh_world_tracks(self.display_bindings, self.labels, body_q[None])
        self.bindings['robot'].write(np.ascontiguousarray(self._rows(np.stack([m[0] for m in robot])), dtype=np.float64))
        if 'props' in self.bindings:
            world = pose_matrices(body_q)
            self.bindings['props'].write(np.ascontiguousarray(self._rows(world[self.prop_rows]), dtype=np.float64))
        self.bindings['cameras'].write(np.ascontiguousarray(self._camera_rows(body_q), dtype=np.float64))
        for entry in self.liquids:
            values = self._liquid(entry, frame)
            keys = ('fill', 'body', 'stream')
            paths = [entry[key] for key in keys]
            self.renderer.write_array_attribute(paths, 'points', [np.ascontiguousarray(values[key][0], np.float32)
                                                                  for key in keys])
            self.renderer.write_array_attribute(paths, 'normals', [np.ascontiguousarray(values[key][1], np.float32)
                                                                   for key in keys])
            if f'{entry["name"]}_pool' in self.bindings:
                self.bindings[f'{entry["name"]}_pool'].write(np.ascontiguousarray(self._rows(values['pool']), dtype=np.float64))

    def render(self, frame):
        """One frame -> {view: 480x640x3 uint8 RGB} for every view (head, chest[, wrist])."""
        import ovrtx
        _paths()
        from humanoid_newton.rendering.render_vars import render_var  # OVRTX 0.5 keys outputs by USD path
        from humanoid_newton.rendering.splat_render import WARMUP_FRAMES
        steps = 1 + WARMUP_FRAMES if self.frames == 0 else self.steps_per_frame
        self._write(frame)
        for _ in range(steps):
            results = self.renderer.step(set(self.product_paths), STEP_DELTA_S)
        images = {}
        for view, product in zip(self.views, self.product_paths):
            for result in results[product].frames[:1]:
                mapped = render_var(result, 'LdrColor').map(device=ovrtx.Device.CPU)
                pixels = np.from_dlpack(mapped).copy()
                if pixels.dtype == np.uint32:  # packed RGBA8
                    pixels = pixels.view(np.uint8).reshape(*pixels.shape, 4)
                images[view] = np.clip(pixels[..., :3], 0, 255).astype(np.uint8)
                mapped.unmap()
                del mapped
        del results
        self.frames += 1
        return images

    def close(self):
        for binding in self.bindings.values():
            binding.unbind()
        self.bindings = {}
        if self.renderer is not None:
            self.renderer.destroy()
            self.renderer = None


def _worker(directory, init, frames, results):
    try:
        cameras = LiveCameras(directory, **init)
        results.put(('ready', None, None))
        while True:
            frame = frames.get()
            if frame is None:
                break
            started = time.perf_counter()
            images = cameras.render(frame)
            results.put(('frame', frame['index'], dict(images=images, seconds=time.perf_counter() - started)))
        cameras.close()
    except BaseException:
        results.put(('error', None, traceback.format_exc()))


class LiveCameraProcess:
    """The live renderer in a spawned child: submit frames in order, collect images by frame index."""

    def __init__(self, directory, init, timeout_s=900.):
        context = mp.get_context('spawn')
        self.frames, self.results = context.Queue(), context.Queue()
        self.process = context.Process(target=_worker, args=(str(directory), init, self.frames, self.results),
                                       daemon=True)
        self.process.start()
        self.done, self.render_seconds = {}, []
        kind, _, payload = self._get(timeout_s)
        if kind != 'ready':
            raise RuntimeError(f'live camera renderer failed to start:\n{payload}')

    def _get(self, timeout_s):
        deadline = time.monotonic() + timeout_s
        while True:
            try:
                return self.results.get(timeout=1.)
            except queue.Empty:
                if not self.process.is_alive():
                    raise RuntimeError(f'live camera renderer exited ({self.process.exitcode})')
                if time.monotonic() > deadline:
                    raise TimeoutError('live camera renderer timed out')

    def render(self, frame, timeout_s=300.):
        self.frames.put(frame)
        while frame['index'] not in self.done:
            kind, k, payload = self._get(timeout_s)
            if kind == 'error':
                raise RuntimeError(f'live camera renderer failed:\n{payload}')
            self.done[k] = payload['images']
            self.render_seconds.append(payload['seconds'])
        return self.done.pop(frame['index'])

    def close(self):
        if self.process.is_alive():
            self.frames.put(None)
            self.process.join(timeout=60)
        if self.process.is_alive():
            self.process.terminate()
