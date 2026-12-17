"""Live head (ego_view) and chest D455 frames of a running task episode whose scene is rigid or articulated (b6: the
three-tier cart, the chip barrel, the pedal bin with its lid and pedal) for a camera-conditioned policy
(b6_policy_eval.py), rendered as the offline episode renderer renders the recorded episode. b4_live_cameras.py is the
soft-cushion variant of this module (the cushion's scan splats as deforming chunks); this one has no deformables.

The stage is `humanoid_newton.rendering.episode_render.build_stage` of the episode's metadata at its first frame: the
registered room with the task layout and its registered lights, the shared G1 display cache and the two D455 views
mounted on torso_link (the chest image turned 180 deg as the real dataset stores it). Per frame, instead of authored
time samples, the moving prims take world transforms through OVRTX bindings (as b4_live_cameras.py and
rendering/visual_snapshot.py): every recorded scene body from body_q (free props and articulated parts alike: with
omni:resetXformStack each prim takes its own world pose, so a lid nested under its bin needs no parent chain), the
robot links from body_q, and the two cameras from the torso pose and their mounts. The project splat profile is the
stage's (RealTimePathTracing 16 spp per step, no DLSS frame generation); the first frame is stepped 1 + WARMUP_FRAMES
times, later ones `steps_per_frame` times.

`LiveCameraProcess` runs the renderer in a spawned child process, outside the simulation's process.
"""
import multiprocessing as mp
import os
from pathlib import Path
import queue
import time
import traceback

import numpy as np

VIEWS = ('ego_view', 'chest')  # the policy's cameras, in its order
SIZE = (640, 480)
STEP_DELTA_S = .1  # splat_render's renderer step delta time
GREY_VOID = .30


def flat_background_fraction(image):
    """Estimate how much of a view shows the renderer's neutral clear colour.

    A textured wall can span most of the grey range. Use the densest three
    adjacent levels as in A4 and A9. Retain both existing colour ranges for
    the normal (162 +/- 11) and darker cross-room (90 +/- 8) backgrounds.
    """
    rgb = np.asarray(image, dtype=np.int16)
    neutral = (np.abs(rgb[..., 0] - rgb[..., 1]) < 4) & (np.abs(rgb[..., 1] - rgb[..., 2]) < 4)
    counts = np.bincount(rgb[..., 0][neutral], minlength=256)

    def peak(band):
        return (band[:-2] + band[1:-1] + band[2:]).max()

    return float((peak(counts[151:174]) + peak(counts[82:99])) / neutral.size)


class LiveCameras:
    backend = 'ovrtx'

    def __init__(self, directory, metadata, first, steps_per_frame=8, *, colour_look_views=(), views=VIEWS,
                 colour_look_dt_s=1/30):
        import ovrtx
        from pxr import Usd, UsdGeom
        from humanoid_newton.rendering.episode_render import (PARENT_BODY, ROBOT_ROOT, ROBOT_SEGMENT, build_stage,
                                                              from_gf, pose_matrices, robot_body_index)
        self.directory = Path(directory)
        self.views = tuple(views)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.steps_per_frame, self.frames = int(steps_per_frame), 0
        labels = list(metadata['body_labels'])
        body_q = np.asarray(first['body_q'], float)
        path = self.directory/'live_cameras.usdc'
        built = build_stage(path, metadata, body_q[None], [0], self.views, SIZE)
        from humanoid_newton.rendering.robot_cameras import view_colour_look
        # colour_look_dt_s: the spacing of the rendered frames (a stateful look, e.g. auto exposure, runs its time
        # constant on it; a policy queried every 12 frames renders at 0.4 s)
        self.colour_looks = {view: view_colour_look(view, metadata.get('task_id'), colour_look_dt_s)[0]
                             for view in colour_look_views}
        self.products = list(built['products'])
        if metadata.get('display_conditions'):
            # A10 display-only evaluation conditions (rendering/display_conditions.py); absent: the stage as built.
            from humanoid_newton.rendering.display_conditions import apply_display_conditions
            edited = Usd.Stage.Open(str(path))
            apply_display_conditions(edited, metadata['display_conditions'], self.directory)
            edited.GetRootLayer().Save()
            del edited
        stage = Usd.Stage.Open(str(path))
        robot = robot_body_index(labels)
        self.robot_paths = [f'{ROBOT_ROOT}/{n}' for n in robot if stage.GetPrimAtPath(f'{ROBOT_ROOT}/{n}')]
        self.robot_rows = [robot[p.rsplit('/', 1)[1]] for p in self.robot_paths]
        # every recorded scene body (build_stage checked that each has a display prim): props, cart, bin, lid, pedal
        index = {label: i for i, label in enumerate(labels)}
        scene = [label for label in labels if ROBOT_SEGMENT not in label]
        missing = [label for label in scene if not stage.GetPrimAtPath(label)]
        if missing:
            raise RuntimeError(f'recorded scene bodies without a display prim: {missing[:5]}')
        self.scene_paths, self.scene_rows = scene, [index[label] for label in scene]
        torso = f'{ROBOT_ROOT}/{PARENT_BODY}'
        self.torso_row = robot[PARENT_BODY]
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        torso_world = from_gf(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(torso)))
        self.camera_paths, self.camera_local = [], []
        for view in self.views:
            prim = next(p for p in stage.GetPrimAtPath(torso).GetChildren() if p.IsA(UsdGeom.Camera)
                        and p.GetName() == f"{dict(ego_view='head', chest='chest')[view]}_camera")
            self.camera_paths.append(str(prim.GetPath()))
            self.camera_local.append(np.linalg.inv(torso_world) @ from_gf(cache.GetLocalToWorldTransform(prim)))
        self.pose_matrices = pose_matrices
        self.setup_stage(stage, first)
        del stage
        self.renderer, self.bindings = None, []
        try:
            self.renderer = ovrtx.Renderer(ovrtx.RendererConfig(
                log_file_path=str(self.directory/'live_cameras_ovrtx.log'), read_gpu_transforms=False,
                keep_system_alive=True, suppress_deprecation_warnings=True,
                texture_streaming_mode=ovrtx.TextureStreamingMode.SYNCHRONOUS,
                active_cuda_gpus=os.environ.get('HB_OVRTX_CUDA_GPUS') or None))
            self.renderer.open_usd(str(path))
            for paths in (self.robot_paths, self.scene_paths, self.camera_paths):
                if not paths:
                    self.bindings.append(None)
                    continue
                self.renderer.write_attribute(paths, 'omni:resetXformStack', np.ones(len(paths), dtype=np.bool_))
                binding = self.renderer.bind_attribute(paths, 'omni:xform', semantic=ovrtx.Semantic.XFORM_MAT4x4,
                                                       prim_mode=ovrtx.PrimMode.EXISTING_ONLY)
                if binding is None:
                    raise RuntimeError('OVRTX transform binding failed')
                self.bindings.append(binding)
        except BaseException:
            self.close()
            raise

    def setup_stage(self, stage, first):
        """Let task-specific visual effects augment the shared stage before it opens."""

    def _write(self, frame):
        body_q = np.asarray(frame['body_q'], float)
        rows = lambda m: np.swapaxes(m, -1, -2)  # column-vector -> USD row-vector
        world = self.pose_matrices(body_q)
        torso = world[self.torso_row]
        values = [rows(world[self.robot_rows]), rows(world[self.scene_rows]) if self.scene_rows else None,
                  rows(np.stack([torso @ local for local in self.camera_local]))]
        for binding, value in zip(self.bindings, values):
            if binding is not None:
                binding.write(np.ascontiguousarray(value, dtype=np.float64))

    def render(self, frame):
        """One frame -> {'ego_view': HxWx3 uint8 RGB, 'chest': ...}."""
        images = self._render_images(frame)
        for view, rgb in images.items():
            if view in self.colour_looks:
                rgb = self.colour_looks[view](rgb)
            images[view] = np.clip(rgb, 0, 255).astype(np.uint8)
        return images

    def _render_images(self, frame):
        from humanoid_newton.rendering.render_vars import render_var
        import ovrtx
        from humanoid_newton.rendering.splat_render import WARMUP_FRAMES
        steps = 1 + WARMUP_FRAMES if self.frames == 0 else self.steps_per_frame
        for _ in range(steps):
            self._write(frame)
            results = self.renderer.step(set(self.products), STEP_DELTA_S)
        images = {}
        for view, product in zip(self.views, self.products):
            for result in results[product].frames[:1]:
                mapped = render_var(result, 'LdrColor').map(device=ovrtx.Device.CPU)
                pixels = np.from_dlpack(mapped).copy()
                if pixels.dtype == np.uint32:  # packed RGBA8
                    pixels = pixels.view(np.uint8).reshape(*pixels.shape, 4)
                images[view] = pixels[..., :3]
                mapped.unmap()
                del mapped
        del results
        self.frames += 1
        return images

    def close(self):
        for binding in self.bindings:
            if binding is not None:
                binding.unbind()
        self.bindings = []
        if self.renderer is not None:
            self.renderer.destroy()
            self.renderer = None


def _worker(directory, init, frames, results, camera_class, hybrid):
    try:
        if hybrid:
            from hybrid_room import hybrid_class
            camera_class = hybrid_class(camera_class, init.get('views', VIEWS), SIZE)
        cameras = camera_class(directory, **init)
        results.put(('ready', None, cameras.backend))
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

    def __init__(self, directory, init, timeout_s=900., *, camera_class=LiveCameras, hybrid=None):
        if hybrid is None:
            hybrid = os.environ.get('HB_HYBRID') == '1'
        context = mp.get_context('spawn')
        self.frames, self.results = context.Queue(), context.Queue()
        self.process = context.Process(target=_worker, args=(str(directory), init, self.frames, self.results, camera_class, hybrid),
                                       daemon=True)
        self.process.start()
        self.done, self.render_seconds = {}, []
        try:
            kind, _, payload = self._get(timeout_s)
            if kind != 'ready':
                raise RuntimeError(f'live camera renderer failed to start:\n{payload}')
        except BaseException:
            self.close()
            raise
        self.backend = payload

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
        """Submit one frame and wait for its images."""
        self.frames.put(frame)
        while frame['index'] not in self.done:
            kind, k, payload = self._get(timeout_s)
            if kind == 'error':
                raise RuntimeError(f'live camera renderer failed:\n{payload}')
            self.done[k] = payload['images']
            self.render_seconds.append(payload['seconds'])
        return self.done.pop(frame['index'])

    def render_checked(self, frame, report, timeout_s=300.):
        """Allow a late scan to load at the same pose before the policy receives a view."""
        deadline = time.monotonic() + timeout_s
        retries = 16  # At most one extra renderer warmup, within the original timeout.
        for attempt in range(retries + 1):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('Timed out waiting for the scene scan')
            images = self.render(frame, timeout_s=remaining)
            fractions = {view: flat_background_fraction(images[view]) for view in VIEWS}
            if max(fractions.values()) <= GREY_VOID:
                return images
            if attempt == retries:
                raise RuntimeError(f"Missing scene scan at frame {frame['index']} after {retries} retries: {fractions}")
            report.setdefault('render_retries', []).append(
                dict(frame=int(frame['index']), attempt=attempt + 1, flat_background=fractions))

    def close(self):
        if self.process.is_alive():
            self.frames.put(None)
            self.process.join(timeout=60)
        if self.process.is_alive():
            self.process.terminate()


class SplitLiveCameraProcess:
    """Render the B8 head with OVRTX and the chest with the hybrid renderer."""

    def __init__(self, directory, init, timeout_s=900., *, camera_class=LiveCameras):
        directory = Path(directory)
        self.head = LiveCameraProcess(directory/'head', {**init, 'views': ('ego_view',)},
                                      timeout_s, camera_class=camera_class, hybrid=False)
        try:
            self.chest = LiveCameraProcess(directory/'chest', {**init, 'views': ('chest',)},
                                           timeout_s, camera_class=camera_class, hybrid=True)
        except BaseException:
            self.head.close()
            raise
        self.backend = 'ovrtx_head_hybrid_chest' if self.chest.backend == 'hybrid' else 'ovrtx'
        self.render_seconds = []

    def render(self, frame, timeout_s=300.):
        head = self.head.render(frame, timeout_s)
        chest = self.chest.render(frame, timeout_s)
        self.render_seconds.append(self.head.render_seconds[-1] + self.chest.render_seconds[-1])
        return {**head, **chest}

    def close(self):
        try:
            self.chest.close()
        finally:
            self.head.close()
