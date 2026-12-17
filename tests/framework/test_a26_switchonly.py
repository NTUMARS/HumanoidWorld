import json
from types import SimpleNamespace
import numpy as np
from pxr import Usd,UsdGeom


def test_background_placement_matches_physics_and_display(monkeypatch):
    from humanoid_newton.engine import gaussian_scene as g
    monkeypatch.setattr(g,'validate_gaussian_scene',lambda d:None)
    monkeypatch.setattr(g,'asset_file',lambda *a:'unused.usda')
    from humanoid_newton.engine import scene_objects
    monkeypatch.setattr(scene_objects,'add_scene_objects',lambda *a:None)
    stage=Usd.Stage.CreateInMemory();root='/World/envs/env_0/gaussian_background'
    captures=[]
    def add(binding,**kwargs):
        UsdGeom.Xform.Define(stage,root);captures.append(kwargs)
    scene=SimpleNamespace(stage=stage,add=add,manager=SimpleNamespace(_home_soft_volumes=[]))
    definition=dict(background_asset='scene:test',background_field='visual',collision_field='collision',
        background_transform=dict(position_m=[1.,-2.,.7],quaternion_wxyz=[2**-.5,0.,0.,2**-.5]))
    g.add_gaussian_scene(scene,definition)
    matrix=np.asarray(UsdGeom.Xformable(stage.GetPrimAtPath(root)).ComputeLocalToWorldTransform(0))
    assert np.allclose(matrix[3,:3],captures[0]['position'])
    assert np.allclose(np.array([1.,0.,0.])@matrix[:3,:3],[0.,1.,0.],atol=1e-6)
    assert captures[0]['quaternion']==definition['background_transform']['quaternion_wxyz']


def test_ten_scenes_five_cases_preserve_seed_bank_and_other_categories(tmp_path,monkeypatch):
    from evaluation.a26 import generalization_v3 as v3
    from evaluation.a26.generalization import manifest as v2
    dest=tmp_path/'configs/examples';dest.mkdir(parents=True)
    layouts=dict(repo_id='humanoid-benchmark/kosmo_assets',revision='d'*40,training_switch='trained',
        scenes={f'scene{i}':dict(theta_deg=10*i,target_origin_m=[i,0,0]) for i in range(10)})
    (dest/'a26_kosmo_switchonly_v3.json').write_text(json.dumps(layouts));monkeypatch.setattr(v3,'REPO',tmp_path)
    new=v3.manifest()['cases'];old=v2()['cases']
    assert new[:300]==old[:300] and len({c['seed'] for c in new})==350
    for i,c in enumerate(new[300:]):
        assert c['kind']==f'scene{i//5}' and c['parameters']['trial']==i%5
        assert c['seed']==old[300+i]['seed'] and c['layout_seed']==2600000+i%5
        assert c['base']==i%5
        assert c['parameters']['carry']=='switch_only'


def test_v3_prepare_transfers_only_the_switch(monkeypatch):
    from evaluation.a26.generalization_runtime import prepare,point,rotation
    from humanoid_newton.env import registry
    from evaluation.a26.generalization import pick
    base=registry.compose_task_scene(registry.load_task_config('a26_turn_on_light_wide20'))
    loader=registry.load_scene_config
    monkeypatch.setattr(registry,'load_scene_config',lambda name:loader(name) if name=='a26_room008' else dict(id=name,instances=[]))
    c=pick(2600300);c['kind']='test';c['parameters'].update(carry='switch_only',theta_deg=37.,target_origin_m=[2.,3.,0.])
    cfg,over,evidence=prepare(c);definition=over['scene_definition']
    assert [x['name'] for x in definition['fixed_objects']]==['wall_switch']
    old=next(x for x in base['fixed_objects'] if x['name']=='wall_switch')
    new=definition['fixed_objects'][0]
    assert new['asset_id']==old['asset_id']
    assert np.allclose(new['position_m'],point(old['position_m'],evidence['action_frame_calibration']))
    from humanoid_newton.env.seed import resolve_episode
    original=registry.load_task_config('a26_turn_on_light_wide20');draw=resolve_episode(original,c['layout_seed'],['L3'])['values']['L3']
    start=np.r_[np.asarray(original['layout']['robot_start']['position_xy_m'])+[draw['dx_m'],draw['dy_m']],.793]
    actual=np.array(definition['robot_initial_pose']['position'])
    assert np.allclose(actual-new['position_m'],rotation(evidence['action_frame_calibration'])@(start-np.asarray(old['position_m'])))
    # Layout is frozen before the native reset; its actual RNG can use the
    # globally unique rollout seed without drawing a different relative pose.
    reset=resolve_episode(cfg,c['seed'],['L3'])['values']['L3']
    assert reset['dx_m']==reset['dy_m']==reset['dyaw_deg']==0.


def test_wall_check_uses_actual_mesh_support_and_finite_wall():
    import newton
    from evaluation.a26.source_wall_check import SourceWallCheck
    class Array:
        def __init__(self,value):self.value=np.asarray(value)
        def numpy(self):return self.value
    model=SimpleNamespace(shape_body=Array([0]),shape_flags=Array([int(newton.ShapeFlags.COLLIDE_SHAPES)]),
        shape_transform=Array([[0,0,0,0,0,0,1]]),shape_scale=Array([[1,1,1]]),shape_type=Array([int(newton.GeoType.MESH)]),
        shape_source=[SimpleNamespace(vertices=np.array([[-.1,0,0],[.1,0,0],[0,.1,.1]]))],shape_label=['hand'])
    pose=np.array([[.2,0,1.,0,0,0,1.]])
    env=SimpleNamespace(scene=SimpleNamespace(model=model,labels=['/World/envs/env_0/g1/hand'],body_q=lambda:pose))
    wall=dict(normal_into_room=[1,0,0],point_m=[0,0,1.3],tangent=[0,1,0],tangent_limits_m=[-1,1],height_m=[.12,2.5],support_points=[[0.,1.]])
    checker=SourceWallCheck(env,wall);assert checker.update(env,0) is None
    pose[0,0]=.05;bad=checker.update(env,1);assert np.isclose(bad['signed_clearance_m'],-.05)
    pose[0,1]=2.;assert checker.update(env,2) is None
    # Crossing the same mathematical plane inside an unsupported doorway is
    # not evidence of a collision with the scanned wall.
    pose[0,1]=.5;assert checker.update(env,3) is None
    assert checker.unsupported_crossings==1
    # The measured local wall depth, rather than the fitted plane's zero,
    # determines whether the collision shape actually passed the source surface.
    shifted=SourceWallCheck(env,dict(wall,support_depth_m=[-.02]))
    pose[0,:2]=[.09,0.];assert shifted.update(env,4) is None
    pose[0,0]=.06;assert np.isclose(shifted.update(env,5)['signed_clearance_m'],-.02)
