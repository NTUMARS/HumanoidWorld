"""Native configuration and static coordinate calibration for A26's cases."""
from copy import deepcopy
import math
import json
import numpy as np
from .generalization import REPO

# Use the registered training mount, without importing an asset generator.
_scene=json.loads((REPO/'configs/scenes/a26_room008.json').read_text())
_mount=next(row['position_m'] for row in _scene['fixed_objects'] if row['name']=='wall_switch')
ANCHOR=np.array([*_mount[:2],0.])

def calibration(case):
    if case is None or case['category']!='E':return dict(theta_deg=0.,source_origin=[0.,0.,0.],target_origin=[0.,0.,0.])
    return dict(theta_deg=case['parameters']['theta_deg'],source_origin=ANCHOR.tolist(),target_origin=case['parameters']['target_origin_m'])


def rotation(spec):
    a=math.radians(spec['theta_deg']);return np.array([[math.cos(a),-math.sin(a),0.],[math.sin(a),math.cos(a),0.],[0.,0.,1.]])


def point(value,spec):return ((np.asarray(value)-spec['source_origin'])@rotation(spec).T+spec['target_origin']).tolist()


def scene_action(value,spec):
    """Change only a fixed declared coordinate frame; no goal/state feedback."""
    from scipy.spatial.transform import Rotation
    out=np.asarray(value,float).copy();r=rotation(spec)
    out[1:4]=r@out[1:4];out[4]+=math.radians(spec['theta_deg'])
    if out[53]>=.5:
        out[54:57]=point(out[54:57],spec)
        w,x,y,z=out[57:61];q=Rotation.from_matrix(r)*Rotation.from_quat([x,y,z,w]);x,y,z,w=q.as_quat();out[57:61]=[w,x,y,z]
    return out


def prepare(case):
    from humanoid_newton.env.registry import load_task_config,compose_task_scene,load_scene_config
    from humanoid_newton.env.seed import resolve_episode
    config=load_task_config('a26_turn_on_light_wide20');definition=compose_task_scene(config);spec=calibration(case)
    evidence=dict(case=case,action_frame_calibration=spec)
    if case is None:return config,{},evidence
    if case['category']=='C':
        name='s115' if case['parameters']['scale']>1 else 's085'
        switch=next(x for x in definition['fixed_objects'] if x['name']=='wall_switch')
        switch['asset_id']=f'articulated:project:a26_wall_switch_reference_v3_{name}'
        center=np.asarray(switch['position_m']);config['expert']['press_point_world_m']=(center+case['parameters']['scale']*(np.asarray(config['expert']['press_point_world_m'])-center)).tolist()
        evidence['geometry']=dict(asset_id=switch['asset_id'],scale=case['parameters']['scale'])
    if case['category']=='E':
        resolved=resolve_episode(config,case['layout_seed'],['L3'])
        values=resolved['values']['L3'];start=deepcopy(config['layout']['robot_start'])
        start['position_xy_m']=(np.asarray(start['position_xy_m'])+[values['dx_m'],values['dy_m']]).tolist();start['yaw_deg']+=values['dyaw_deg']
        start['position_xy_m']=point([*start['position_xy_m'],0.],spec)[:2];start['yaw_deg']+=spec['theta_deg']
        switch=deepcopy(next(x for x in definition['fixed_objects'] if x['name']=='wall_switch'))
        switch['position_m']=point(switch['position_m'],spec);switch['rotation_deg'][2]+=spec['theta_deg']
        target=deepcopy(load_scene_config(case['kind']));target['instances']=[]
        target['fixed_objects']=[switch] if case['parameters'].get('carry')=='switch_only' else [dict(name='a26_task_fixture',asset_id='object:project:a26_room008_task_fixture_v1',loader='rigid_usd',position_m=spec['target_origin'],rotation_deg=[0.,0.,spec['theta_deg']],collision_approximation='authored'),switch]
        target['robot_initial_pose']=dict(position=[*start['position_xy_m'],.793],rotation_deg=[0.,0.,start['yaw_deg']],ground_height_m=0.)
        target['background_field']='visual_usd'
        definition=target;config['scene']=case['kind'];config['layout']['robot_start']=start
        config['layout']['add_fixed_objects']=deepcopy(target['fixed_objects'])
        config['randomization']['L3']['robot']=dict(xy_m=[0.,0.],yaw_deg=0.)
        config['expert']['press_point_world_m']=point(config['expert']['press_point_world_m'],spec)
        config['expert']['switch_normal_outward']=(rotation(spec)@np.asarray(config['expert']['switch_normal_outward'])).tolist()
        config['expert']['dock_xy_m']=point([*config['expert']['dock_xy_m'],0.],spec)[:2]
        config['expert']['facing_yaw_deg']+=spec['theta_deg']
        evidence['source_layout_draw']=resolved
        evidence['relative_geometry_preserved']=True
        evidence['transferred_objects']=[x['name'] for x in target['fixed_objects']]
    return config,dict(scene_definition=definition) if case['category'] in ('C','E') else {},evidence


def limits_ok(env,offsets):
    from humanoid_newton.env.scene import resolve_label
    q=np.asarray(env.start_upper_body(),float);lower=env.scene.model.joint_limit_lower.numpy();upper=env.scene.model.joint_limit_upper.numpy()
    starts=env.scene.model.joint_qd_start.numpy()
    for name,offset in offsets.items():
        joint=resolve_label(env.scene.joint_labels,'g1/'+name);d=int(starts[joint]);target=q[env.robot.names.index(name)]+offset
        if not lower[d]<=target<=upper[d]:return False
    return True


def room_clearance(env,margin=.03):
    """Conservative world-AABB clearance using registered native shape bounds.

    AABBs only reject extra candidates; passing guarantees each checked native
    collision shape is separated. Existing allowed foot-floor contacts are omitted.
    """
    from scipy.spatial.transform import Rotation
    from humanoid_newton.env.scene import transform_mul
    m=env.scene.model;poses=env.scene.body_q();body=m.shape_body.numpy();local=m.shape_transform.numpy()
    lo=m.shape_collision_aabb_lower.numpy();hi=m.shape_collision_aabb_upper.numpy();labels=list(m.shape_label)
    import newton
    flags=m.shape_flags.numpy()
    boxes={};robot=[];others=[]
    for i in range(len(body)):
        if not int(flags[i])&int(newton.ShapeFlags.COLLIDE_SHAPES):continue
        if not np.isfinite(lo[i]).all() or not np.isfinite(hi[i]).all():raise ValueError('Nonfinite collision-shape AABB')
        pose=local[i] if body[i]<0 else transform_mul(poses[body[i]],local[i])
        corners=np.array([[lo[i,j] if not (k>>j)&1 else hi[i,j] for j in range(3)] for k in range(8)])
        world=Rotation.from_quat(pose[3:]).apply(corners)+pose[:3];boxes[i]=(world.min(0),world.max(0))
        owner=env.scene.labels[body[i]] if body[i]>=0 else ''
        (robot if '/g1/' in owner else others).append(i)
    if not robot or not others:raise ValueError('Room-clearance query needs actual robot and scene collision shapes')
    minimum=float('inf')
    for i in robot:
        a,b=boxes[i]
        for j in others:
            if any(x in labels[j].lower() for x in ['floor','ground']):continue
            c,d=boxes[j];distance=float(np.linalg.norm(np.maximum(np.maximum(a-d,c-b),0.)))
            minimum=min(minimum,distance)
            if distance<margin:return False,dict(shape=labels[i],other=labels[j],aabb_clearance_m=distance,required_m=margin)
    if not np.isfinite(minimum):raise ValueError('No finite robot-to-room clearance was measured')
    return True,dict(minimum_aabb_clearance_m=minimum,required_m=margin,robot_shapes=len(robot),scene_shapes=len(others))
