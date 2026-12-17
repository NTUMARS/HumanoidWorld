"""Actual live scene/image interventions for A26's fixed generalization cases."""
import numpy as np
from .live_cameras import A26Cameras


class GeneralizationCameras(A26Cameras):
    def __init__(self,directory,metadata,first,**kwargs):
        self.case=metadata.get('a26_generalization');self.cross_scene=bool(self.case and self.case['category']=='E')
        self.dome_scale=.15 if self.case and self.case['category']=='A' and self.case['kind']=='lighting' else 1.
        super().__init__(directory,metadata,first,**kwargs)

    def setup_stage(self,stage,first):
        super().setup_stage(stage,first)
        case=self.case
        if not case or case['category']!='A':return
        from humanoid_newton.rendering.display_conditions import apply_display_conditions
        kind=case['kind'];spec={}
        if kind=='camera_pitch':spec=dict(camera_pitch_deg=dict(head=-12.,chest=-12.))
        elif kind=='floor_texture':spec=dict(floor_overlay=dict(texture=case['parameters']['texture'],center_xy_m=[-4.15,-.45],size_m=[1.6,1.6],yaw_deg=0.,repeat_m=.27,z_m=.003,roughness=.85))
        elif kind=='distractors':
            positions=case['parameters']['positions_xy_m']
            spec=dict(distractors=[dict(name='a26_kosmo_'+str(i),asset_id=asset_id,position_xy_m=position,yaw_deg=0.)
                for i,(asset_id,position) in enumerate(zip(case['parameters']['asset_ids'],positions))])
        if spec:apply_display_conditions(stage,spec,self.directory)
        if kind=='camera_pitch':
            from pxr import UsdGeom
            from humanoid_newton.rendering.episode_render import from_gf,PARENT_BODY,ROBOT_ROOT
            cache=UsdGeom.XformCache()
            torso=from_gf(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(ROBOT_ROOT+'/'+PARENT_BODY)))
            self.camera_local=[np.linalg.inv(torso)@from_gf(cache.GetLocalToWorldTransform(stage.GetPrimAtPath(p))) for p in self.camera_paths]
        if kind=='lighting':
            from pxr import UsdLux,UsdGeom,Gf
            dome=UsdLux.DomeLight(stage.GetPrimAtPath('/World/envs/env_0/light'))
            dome.CreateIntensityAttr().Set(75.)
            light=UsdLux.DistantLight.Define(stage,'/World/envs/env_0/a26_generalization_key')
            light.CreateIntensityAttr(1800.);light.CreateColorAttr(Gf.Vec3f(1.,.72,.45))
            import math
            yaw=math.radians(128.9402526102421)
            direction=Gf.Vec3d(-math.sin(yaw)*math.cos(math.radians(35.)),math.cos(yaw)*math.cos(math.radians(35.)),-math.sin(math.radians(35.)))
            q=Gf.Rotation(Gf.Vec3d(0,0,-1),direction).GetQuat()
            UsdGeom.Xformable(light).AddOrientOp().Set(Gf.Quatf(q))
        stage.GetRootLayer().Save()
        self.condition_report=dict(case=case,display_conditions=spec,physics_unchanged=True)
        import json
        (self.directory/'applied_condition.json').write_text(json.dumps(self.condition_report,indent=1)+'\n')
