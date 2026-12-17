"""A7 generalization policy cameras, migrated from the validated review renderer."""
import multiprocessing as mp
from pathlib import Path
import queue
import time
import traceback

import numpy as np

VIEWS = ('ego_view', 'chest')  # the policy's cameras, in its order
SIZE = (640, 480)
STEP_DELTA_S = .1  # splat_render's renderer step delta time


class LiveCameras:
    def __init__(self, directory, metadata, first, target_body, steps_per_frame=8):
        import ovrtx
        from pxr import Usd, UsdGeom
        from .. import training_render
        from humanoid_newton.rendering.episode_render import (PARENT_BODY, ROBOT_ROOT, build_stage, from_gf,
                                                              pose_matrices, robot_body_index)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.steps_per_frame, self.frames = int(steps_per_frame), 0
        labels = list(metadata['body_labels'])
        body_q = np.asarray(first['body_q'], float)
        path = self.directory/'live_cameras.usdc'
        rendered = training_render.render_metadata('A7', metadata)
        built = build_stage(path, rendered, body_q[None], [0], VIEWS, SIZE)
        self.products = list(built['products'])
        stage = Usd.Stage.Open(str(path))
        training_render.apply_cameras(stage, self.products, 'A7')
        import os
        from .camera_pose_variation import apply_head_pitch
        head_delta=float(os.environ.get('A7_HEAD_PITCH_DELTA_DEG','0'))
        if apply_head_pitch(stage,head_delta):
            stage.GetRootLayer().Save()
        import json
        from humanoid_newton.rendering.scene_appearance import resolve_appearance, apply_scene_appearance
        preset = os.environ.get('A7_APPEARANCE_PRESET', 'normal')
        appearance_record = resolve_appearance(preset)
        appearance_report = apply_scene_appearance(stage, appearance_record, self.directory)
        (self.directory / 'appearance.json').write_text(json.dumps(appearance_record, indent=2))
        (self.directory / 'appearance_report.json').write_text(json.dumps(appearance_report, indent=2, default=str))
        if preset != 'normal':
            stage.GetRootLayer().Save()
        from .door_visual_condition import apply as apply_door_visual
        if apply_door_visual(stage, self.directory):
            stage.GetRootLayer().Save()
        robot = robot_body_index(labels)
        self.robot_paths = [f'{ROBOT_ROOT}/{n}' for n in robot if stage.GetPrimAtPath(f'{ROBOT_ROOT}/{n}')]
        self.robot_rows = [robot[p.rsplit('/', 1)[1]] for p in self.robot_paths]
        index = {label: i for i, label in enumerate(labels)}
        object_prefix = target_body.rsplit('/', 1)[0] + '/'
        props = [label for label in labels if label.startswith(object_prefix)
                 and stage.GetPrimAtPath(label).IsA(UsdGeom.Xformable)]
        if target_body not in props:
            raise RuntimeError(f'Target door has no live transform binding: {target_body}: {props}')
        self.prop_paths, self.prop_rows = props, [index[label] for label in props]
        torso = f'{ROBOT_ROOT}/{PARENT_BODY}'
        self.torso_row = robot[PARENT_BODY]
        cache = UsdGeom.XformCache(Usd.TimeCode.Default())
        torso_world = from_gf(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(torso)))
        self.camera_paths, self.camera_local = [], []
        for view in VIEWS:
            prim = next(p for p in stage.GetPrimAtPath(torso).GetChildren() if p.IsA(UsdGeom.Camera)
                        and p.GetName() == f"{dict(ego_view='head', chest='chest')[view]}_camera")
            self.camera_paths.append(str(prim.GetPath()))
            self.camera_local.append(np.linalg.inv(torso_world) @ from_gf(cache.GetLocalToWorldTransform(prim)))
        self.pose_matrices = pose_matrices
        del stage
        self.renderer, self.bindings = None, []
        try:
            self.renderer = ovrtx.Renderer(ovrtx.RendererConfig(
                log_file_path=str(self.directory/'live_cameras_ovrtx.log'), read_gpu_transforms=False,
                keep_system_alive=True, suppress_deprecation_warnings=True, active_cuda_gpus="0",
                texture_streaming_mode=ovrtx.TextureStreamingMode.SYNCHRONOUS))
            self.renderer.open_usd(str(path))
            for paths in (self.robot_paths, self.prop_paths, self.camera_paths):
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

    def _write(self, frame):
        body_q = np.asarray(frame['body_q'], float)
        rows = lambda m: np.swapaxes(m, -1, -2)  # column-vector -> USD row-vector
        world = self.pose_matrices(body_q)
        torso = world[self.torso_row]
        values = [rows(world[self.robot_rows]), rows(world[self.prop_rows]) if self.prop_rows else None,
                  rows(np.stack([torso @ local for local in self.camera_local]))]
        for binding, value in zip(self.bindings, values):
            if binding is not None:
                binding.write(np.ascontiguousarray(value, dtype=np.float64))

    def render(self, frame):
        """One frame -> {'ego_view': HxWx3 uint8 RGB, 'chest': ...}."""
        import ovrtx
        from humanoid_newton.rendering.splat_render import WARMUP_FRAMES
        steps = 1 + WARMUP_FRAMES if self.frames == 0 else self.steps_per_frame
        for _ in range(steps):
            self._write(frame)
            results = self.renderer.step(set(self.products), STEP_DELTA_S)
        images = {}
        for view, product in zip(VIEWS, self.products):
            for result in results[product].frames[:1]:
                from humanoid_newton.rendering.render_vars import render_var
                with render_var(result, 'LdrColor').map(device=ovrtx.Device.CPU) as mapped:
                    pixels = np.from_dlpack(mapped).copy()
                if pixels.dtype == np.uint32:  # packed RGBA8
                    pixels = pixels.view(np.uint8).reshape(*pixels.shape, 4)
                images[view] = np.clip(pixels[..., :3], 0, 255).astype(np.uint8)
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
        """Submit one frame and wait for its images."""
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
