"""A2 visual conditions on the shared native two-camera renderer."""
import numpy as np
from evaluation.live_cameras import LiveCameras


class A2Cameras(LiveCameras):
    def __init__(self, *args, case=None, **kwargs):
        self.case = case
        metadata = dict(kwargs['metadata'])
        if case and case['category'] == 'A':
            kind = case['kind']
            if kind == 'camera_pitch':
                metadata['display_conditions'] = dict(camera_pitch_deg=dict(head=-12., chest=-12.))
            elif kind == 'table_linen':
                metadata['display_conditions'] = dict(floor_overlay=dict(
                    texture='assets/bundles/user/eai_clothes_task_001/linen/GreenLinen_albedo.png',
                    center_xy_m=[-1.9,-5.275], size_m=[1.2,.75], repeat_m=.27, z_m=.7505, roughness=.85))
        kwargs['metadata'] = metadata
        super().__init__(*args, **kwargs)

    def setup_stage(self, stage, first):
        if not self.case or self.case['category'] != 'A':
            return
        from pxr import Gf, UsdGeom, UsdLux
        kind = self.case['kind']
        if kind == 'lighting':
            lights = [p for p in stage.Traverse() if p.HasAPI(UsdLux.LightAPI)]
            for p in lights:
                light = UsdLux.LightAPI(p)
                light.CreateIntensityAttr(float(light.GetIntensityAttr().Get() or 0.) * (.15 if p.IsA(UsdLux.DomeLight) else 0.))
            # Opposite-side warm directional key; augmentation geometry only.
            key = UsdLux.DistantLight.Define(stage, '/A2Visual/key')
            key.CreateIntensityAttr(1000.)
            key.CreateColorAttr(Gf.Vec3f(1.,.72,.45))
            # G1 faces -Y. Light travels from its right (-X) toward +X,
            # 35 degrees below horizontal. USD light rays start along -Z.
            UsdGeom.Xformable(key).AddRotateYOp().Set(-55.)
        elif kind == 'distractors':
            from humanoid_newton.runtime.project_catalog import asset_file
            from humanoid_newton.engine.scene_objects import type_group_prims
            source = asset_file('object:project:ceramic_tumbler_001', 'newton_usd')
            for i, (x,y) in enumerate([(-2.35,-5.47),(-1.45,-5.45),(-2.30,-5.30),(-1.50,-5.30)]):
                obj = UsdGeom.Xform.Define(stage, f'/A2Visual/cup_{i}')
                obj.GetPrim().GetReferences().AddReference(str(source))
                type_group_prims(obj.GetPrim())
                xf = UsdGeom.Xformable(obj)
                xf.ClearXformOpOrder()
                xf.AddTranslateOp().Set(Gf.Vec3d(x,y,.75+.0463887966))
        stage.GetRootLayer().Save()

    def render(self, frame):
        images = super().render(frame)
        if not self.case or self.case['category'] != 'A':
            return images
        kind = self.case['kind']
        from scipy.ndimage import gaussian_filter
        result = {}
        for i, (name, image) in enumerate(images.items()):
            rgb = image.astype(np.float32)
            if kind == 'colour_cast':
                rgb *= np.asarray([.72,.92,1.28], np.float32)
            elif kind == 'overexposure':
                rgb *= 2.
            elif kind == 'noise_blur':
                rgb = gaussian_filter(rgb, sigma=(2.5,2.5,0))
                rng = np.random.default_rng([self.case['policy_seed'], int(frame['index']), i])
                rgb += rng.normal(0.,18.,rgb.shape)
            result[name] = np.clip(rgb,0,255).astype(np.uint8)
        return result
