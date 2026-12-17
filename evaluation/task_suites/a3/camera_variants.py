from pathlib import Path
import json, os

def modify(path):
    case=json.loads(os.environ['A3_CASE_JSON'])
    kind=case['variant']['kind']
    if kind not in ('lighting','color','overexposure','head_pitch_plus5','silver_brushed_metal','darkgray_coated_metal','kettle_foodbox','whole_fridge_scale'):
        return
    from pxr import Usd
    stage=Usd.Stage.Open(str(path))
    if kind=='whole_fridge_scale':
        from pxr import UsdGeom, Gf
        width=float(case['variant']['width'])
        height=float(case['variant']['height'])
        scale=Gf.Matrix4d(1).SetScale(Gf.Vec3d(1.,width,height))
        for name in ('cabinet','upper_door','lower_door'):
            prim=stage.GetPrimAtPath('/World/envs/env_0/objects/refrigerator/'+name)
            assert prim, name
            ops=UsdGeom.Xformable(prim).GetOrderedXformOps()
            assert len(ops)==1, (name,ops)
            ops[0].Set(scale * ops[0].Get())
        receipt={'kind':kind,'width':width,'height':height,'body_local_scale':True}
    elif kind=='kettle_foodbox':
        from .live_kitchen_distractors import distractors
        distractors(stage)
        receipt={'kind':kind,'objects':['kettle','foodbox']}
    elif kind in ('silver_brushed_metal','darkgray_coated_metal'):
        from .live_fridge_appearance import exterior
        exterior(stage,kind)
        receipt={'kind':kind,'scope':'refrigerator_visual_only'}
    elif kind=='head_pitch_plus5':
        from .camera_pose_variation import apply_head_pitch
        assert apply_head_pitch(stage,5.)
        receipt={'kind':kind,'head_pitch_deg':5.,'chest_unchanged':True}
    else:
        from humanoid_newton.rendering.scene_appearance import apply_scene_appearance
        record=json.loads((Path(__file__).parent/'appearance_presets'/f'{kind}.json').read_text())
        receipt=apply_scene_appearance(stage,record,Path(path).parent)
    stage.GetRootLayer().Save()
    (Path(path).parent/'variant_application.json').write_text(json.dumps(receipt,indent=2))
