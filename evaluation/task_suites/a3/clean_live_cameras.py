"""A3 live cameras use the background and visibility settings of B4 training."""
import json
import os
from pathlib import Path

from . import live_cameras as a3_cameras
from .. import training_render

CAMERA_RENDER_REVISION = 'b4_b10_handle_visibility_20261113'

# The published A3 frames were rendered on driver 570.124.04, where the kitchen's sRGB textures (cabinet fronts,
# refrigerator) decode once. On driver 595.71.05 (RTX 4090, OVRTX 0.5.1) they come out about 25 % darker on every
# cold compile; authoring the textures as raw there matches the published reference (render_check probe, mean
# absolute difference ego 11.3 -> 3.9, chest 14.7 -> 5.3). HB_A3_TEXTURE_SPACE=sRGB|raw overrides
# the driver default; render_check compares the result with the reference either way.
PUBLISHED_DRIVER = '570.'


def texture_space():
    chosen = os.environ.get('HB_A3_TEXTURE_SPACE')
    if chosen:
        if chosen not in ('sRGB', 'raw'):
            raise ValueError(f'HB_A3_TEXTURE_SPACE must be sRGB or raw, not {chosen!r}')
        return chosen
    import subprocess
    driver = subprocess.run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader', '-i', '0'],
                            capture_output=True, text=True).stdout.strip()
    return 'sRGB' if driver.startswith(PUBLISHED_DRIVER) else 'raw'


def author_texture_space(stage, space):
    """Set every sRGB UsdUVTexture of the stage to ``space``; returns how many were changed."""
    changed = 0
    if space == 'sRGB':
        return changed
    for prim in stage.Traverse():
        if prim.GetTypeName() == 'Shader' and prim.GetAttribute('info:id').Get() == 'UsdUVTexture':
            attribute = prim.GetAttribute('inputs:sourceColorSpace')
            if attribute and attribute.Get() == 'sRGB':
                attribute.Set(space)
                changed += 1
    return changed

class LiveCameras(a3_cameras.LiveCameras):
    def __init__(self, directory, metadata, first, steps_per_frame=1):
        from unittest.mock import patch
        self.transform = training_render.training_color('A3')
        import humanoid_newton.rendering.episode_render as episode_render
        original_build=episode_render.build_stage
        def variant_build(path, metadata, *args, **kwargs):
            from pxr import Usd
            from .camera_variants import modify

            rendered = training_render.render_metadata('A3', metadata)
            with training_render.recorded_robot_display('A3'):
                result = original_build(path, rendered, *args, **kwargs)
            stage = Usd.Stage.Open(str(path))
            training_render.verify_display(stage, 'A3')
            training_render.apply_cameras(stage, result['products'], 'A3')
            modify(path)
            stage = Usd.Stage.Open(str(path))
            if author_texture_space(stage, texture_space()):
                stage.GetRootLayer().Save()
            return result
        with patch.object(episode_render, 'build_stage', variant_build):
            super().__init__(directory,metadata,first,steps_per_frame)

    def _write(self, frame):
        case=json.loads(os.environ['A3_CASE_JSON'])
        variant=case['variant']
        if variant['kind'] != 'whole_fridge_scale':
            return super()._write(frame)
        import numpy as np
        rows=lambda m: np.swapaxes(m,-1,-2)
        world=self.pose_matrices(np.asarray(frame['body_q'],float))
        torso=world[self.torso_row]
        scale=np.diag([1.,float(variant['width']),float(variant['height']),1.])
        props=world[self.prop_rows] @ scale if self.prop_rows else None
        values=[rows(world[self.robot_rows]),rows(props) if props is not None else None,
                rows(np.stack([torso @ local for local in self.camera_local]))]
        for binding,value in zip(self.bindings,values):
            if binding is not None:
                binding.write(np.ascontiguousarray(value,dtype=np.float64))

    def render(self, frame):
        images=super().render(frame)
        return {camera: self.transform(camera, rgb) for camera, rgb in images.items()}

# The existing worker instantiates its module's LiveCameras. Point it to the
# project-specific subclass in the spawned renderer, so the parent stays unchanged.
def render_worker(directory, init, frames, results):
    a3_cameras.LiveCameras = LiveCameras
    a3_cameras._worker(directory, init, frames, results)

class LiveCameraProcess(a3_cameras.LiveCameraProcess):
    def __init__(self, directory, init, timeout_s=900.):
        import multiprocessing as mp
        context=mp.get_context('spawn')
        self.frames,self.results=context.Queue(),context.Queue()
        self.process=context.Process(target=render_worker,
            args=(str(directory),init,self.frames,self.results),daemon=True)
        self.process.start()
        self.done,self.render_seconds={},[]
        kind,_,payload=self._get(timeout_s)
        if kind!='ready':
            self.close()
            raise RuntimeError(f'B4 live camera failed to start: {payload}')
