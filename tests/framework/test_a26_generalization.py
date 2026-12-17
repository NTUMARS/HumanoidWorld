from collections import Counter
import numpy as np
from evaluation.a26.generalization import manifest,pick,post_image


def test_fixed_allocation_and_paired_layouts():
    cases=manifest()['cases']
    assert Counter(x['category'] for x in cases)==dict(plain=50,A=100,B=50,C=50,D=50,E=50)
    assert len({x['seed'] for x in cases})==350
    assert Counter(x['kind'] for x in cases if x['category']=='A')==dict(lighting=15,distractors=15,floor_texture=14,colour_cast=14,overexposure=14,noise_blur=14,camera_pitch=14)
    for x in cases:
        if x['category'] in ('A','C','D','E'):assert x['layout_seed']==2600000+x['base']
        else:assert x['seed']==x['layout_seed']
    assert len({x['layout_seed'] for x in cases if x['category']=='B'})==50


def test_perturbations_are_seeded_and_single_factor():
    image=np.full((400,640,3),96,np.uint8)
    noise=pick(2600055)
    a=post_image(noise,'chest',image,16);b=post_image(noise,'chest',image,16)
    assert np.array_equal(a,b) and not np.array_equal(a,image)
    assert not np.array_equal(a,post_image(noise,'chest',image,32))
    assert np.array_equal(post_image(pick(2600150),'chest',image,0),image)


def test_new_assets_are_pinned_to_owner_hf_and_keep_training_switch():
    from evaluation.a26.generalization import KOSMO
    cases=manifest()['cases'];revision=KOSMO['revision']
    assert KOSMO['training_switch']=='articulated:project:a26_wall_switch_reference_v3'
    e=[c for c in cases if c['category']=='E']
    assert Counter(c['kind'] for c in e)=={'a26_kosmo_home_v2':25,'a26_kosmo_office003_v2':25}
    for c in e+[c for c in cases if c['kind']=='distractors']:
        assert c['parameters']['source_repo']=='humanoid-benchmark/kosmo_assets'
        assert c['parameters']['revision']==revision and len(revision)==40
    assert len(pick(2600051)['parameters']['asset_ids'])==4


def test_cross_scene_transform_preserves_relative_geometry():
    from evaluation.a26.generalization_runtime import calibration,point,scene_action,rotation
    spec=calibration(pick(2600300));r=rotation(spec)
    a=np.array([-4.0,-.4,.8]);b=np.array([-4.7,.6,1.3])
    assert np.allclose(np.asarray(point(a,spec))-point(b,spec),r@(a-b))
    row=np.zeros(78);row[0]=1;row[1:4]=[.2,.3,0];row[4]=.7;row[53]=1;row[54:57]=a;row[57:61]=[1,0,0,0]
    out=scene_action(row,spec)
    assert np.allclose(out[1:4],r@row[1:4])
    assert np.allclose(out[54:57],point(a,spec))
    assert np.isclose(np.linalg.norm(out[57:61]),1.)
    assert np.array_equal(out[7:54],row[7:54])


def test_clearance_uses_native_body_ownership_not_geom_names():
    from types import SimpleNamespace
    import newton
    from evaluation.a26.generalization_runtime import room_clearance
    class Array:
        def __init__(self,value):self.value=np.asarray(value)
        def numpy(self):return self.value
    model=SimpleNamespace(shape_body=Array([0,-1]),shape_transform=Array([[0,0,0,0,0,0,1],[1,0,0,0,0,0,1]]),
        shape_collision_aabb_lower=Array([[-.1,-.1,-.1],[-.1,-.1,-.1]]),shape_collision_aabb_upper=Array([[.1,.1,.1],[.1,.1,.1]]),
        shape_flags=Array([int(newton.ShapeFlags.COLLIDE_SHAPES)]*2),shape_label=['generic_robot_geom','wall'])
    scene=SimpleNamespace(model=model,labels=['/World/envs/env_0/g1/pelvis'],body_q=lambda:np.array([[0,0,0,0,0,0,1.]]))
    passed,report=room_clearance(SimpleNamespace(scene=scene));assert passed and np.isclose(report['minimum_aabb_clearance_m'],.8)
    model.shape_transform=Array([[0,0,0,0,0,0,1],[.21,0,0,0,0,0,1]])
    passed,report=room_clearance(SimpleNamespace(scene=scene));assert not passed and report['aabb_clearance_m']<.03
