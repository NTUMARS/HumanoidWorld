"""Training-resolution original Gaussian room, live switch-controlled exposure."""
from pathlib import Path
import numpy as np
from evaluation import live_cameras as shared


class A26Cameras(shared.LiveCameras):
    def __init__(self, *args, **kwargs):
        shared.SIZE = (640, 400)
        self._light_history = []
        super().__init__(*args, **kwargs)

    def setup_stage(self, stage, first):
        from pxr import Sdf
        from humanoid_newton.rendering.switch_lighting import author_switch_lighting
        root = Path(__file__).resolve().parents[2]
        background = stage.GetPrimAtPath('/World/envs/env_0/gaussian_background')
        if not getattr(self,'cross_scene',False):
            background.GetReferences().SetReferences([Sdf.Reference(str(root/'assets/bundles/user/a26_room008/background_008fixed.usdc'))])
        author_switch_lighting(stage, [first], [0])
        self._lamps = [str(p.GetPath()) for p in stage.Traverse()
                       if p.GetTypeName() == 'RectLight' and '/lighting/room_light_' in str(p.GetPath())]
        stage.GetRootLayer().Save()

    def render(self, frame):
        from humanoid_newton.rendering.switch_lighting import gaussian_switch_gains, apply_display_light_gain
        on = frame['a26_task']['light_on']
        self.renderer.write_attribute(['/World/envs/env_0/light'], 'inputs:intensity', np.array([(750. if on else 500.)*getattr(self,'dome_scale',1.)], np.float32))
        if self._lamps:
            self.renderer.write_attribute(self._lamps, 'inputs:intensity', np.array(
                [15000. if on and not p.endswith('_00') else 0. for p in self._lamps], np.float32))
        images = super().render(frame)
        # Fill intervening physics frames using their actual measured light state
        # supplied by the runner, even when ACT only requests RGB every 16 rows.
        history = frame['light_history']
        gain = gaussian_switch_gains(history, fps=50)[-1]
        return {name: apply_display_light_gain(rgb, gain) for name,rgb in images.items()}
