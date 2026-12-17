"""Task configuration transforms; no privileged state is supplied to policies."""
from copy import deepcopy
import numpy as np

from .protocol import E_LOCK

SOURCE_TABLE = np.array([-1.9, -5.275, 0.])


def prepare(case):
    from humanoid_newton.env.registry import load_task_config
    from humanoid_newton.assets.household_props import CERAMIC_TUMBLER_HALF_EXTENTS_M
    config = load_task_config('a2_cup_to_tray')
    run = {}
    if case['category'] == 'C':
        scale = case['parameters']['scale']
        cup = next(x for x in config['layout']['add_instances'] if x['name'] == 'tumbler')
        cup['asset_id'] += '_s115' if scale > 1 else '_s085'
        cup['position_m'][2] += float(CERAMIC_TUMBLER_HALF_EXTENTS_M[2])*(scale-1.)
        run['a2_object_scale'] = scale
    elif case['category'] == 'E':
        from humanoid_newton.env.seed import resolve_episode
        from humanoid_newton.env.scene import resolve_scene
        # RNG streams include the scene identity. Resolve the paired source draw
        # first, then freeze it before moving the whole task to another scene.
        original = resolve_episode(config, case['layout_seed'], ['L1','L3'])
        layout = config['layout']
        layout['robot_start'] = dict(position_xy_m=original['robot_start']['position_xy_m'],
                                    yaw_deg=original['robot_start']['yaw_deg'])
        for item in layout['add_instances']:
            placement = original['free_bodies'].get(item['name'])
            if placement:
                item.update(position_m=placement['position_m'], rotation_deg=placement['rotation_deg'])
        config['randomization']['L1']['objects']['tumbler'] = dict(xy_m=[0.,0.], yaw_deg=0.)
        config['randomization']['L3']['robot'] = dict(xy_m=[0.,0.], yaw_deg=0.)
        scene = case['parameters']['scene']
        lock = E_LOCK
        if lock['repository']['id'] != 'humanoid-benchmark/kosmo_assets' or scene not in lock['scenes']:
            raise ValueError('Unpinned E scene')
        spec = lock['scenes'][scene]
        if (case['parameters']['table_xy_m'] != spec['table_xy_m'] or
                case['parameters']['revision'] != lock['repository']['revision']):
            raise ValueError('E scene differs from the pinned layout')
        delta = np.array([*spec['table_xy_m'], 0.])-SOURCE_TABLE
        config['scene'] = scene
        layout = config['layout']
        layout['robot_start']['position_xy_m'] = (np.asarray(layout['robot_start']['position_xy_m'])+delta[:2]).tolist()
        for item in layout['add_fixed_objects']+layout['add_instances']:
            item['position_m'] = (np.asarray(item['position_m'])+delta).tolist()
        # Do not change the robot/prop contact model. Only a room-specific bin
        # selector becomes optional when that bin is absent in the new room.
        profile, _ = resolve_scene(config)
        contacts = deepcopy(profile['physics']['contact_overrides'])
        for item in contacts:
            if item.get('shape', '').startswith('garbage_main_'):
                item['optional'] = True
        run['physics'] = dict(contact_overrides=contacts)
        run['a2_scene_transform'] = dict(translation_m=delta.tolist(), yaw_deg=0., assets=lock['repository'])
        run['a2_source_randomization'] = original
    if 'rollout_seed' in case:
        # Pair the layout draw while using a unique native reset and policy RNG.
        # This is versioned separately from the published E10 evaluation.
        from humanoid_newton.env.seed import resolve_episode
        resolved = resolve_episode(config, case['layout_seed'], ['L1', 'L3'])
        config['layout']['robot_start'] = dict(
            position_xy_m=resolved['robot_start']['position_xy_m'],
            yaw_deg=resolved['robot_start']['yaw_deg'])
        for item in config['layout']['add_instances']:
            placement = resolved['free_bodies'].get(item['name'])
            if placement:
                item.update(position_m=placement['position_m'], rotation_deg=placement['rotation_deg'])
        config['randomization']['L1']['objects']['tumbler'] = dict(xy_m=[0., 0.], yaw_deg=0.)
        config['randomization']['L3']['robot'] = dict(xy_m=[0., 0.], yaw_deg=0.)
        run['a2_paired_layout'] = resolved
        run['a2_rollout_seed'] = case['rollout_seed']
    return config, run


def posture_draw(seed, attempt):
    from humanoid_newton.env.robot import UPPER_BODY, ARMS_DOWN_RAD
    rng = np.random.default_rng(np.random.SeedSequence([seed, attempt]))
    result = {name: ARMS_DOWN_RAD.get(name, 0.) for name in UPPER_BODY}
    for side, sign in [('left', 1.), ('right', -1.)]:
        offsets = dict(shoulder_pitch=rng.uniform(-.7, .2), shoulder_roll=sign*rng.uniform(0., .45),
                       shoulder_yaw=rng.uniform(-.35, .35), elbow=rng.uniform(-.6, .4),
                       wrist_roll=rng.uniform(-.4, .4), wrist_pitch=rng.uniform(-.4, .4),
                       wrist_yaw=rng.uniform(-.4, .4))
        for name, value in offsets.items():
            key = f'{side}_{name}_joint'
            result[key] += value
    return [result[name] for name in UPPER_BODY]


def joint_limits_ok(env, pose):
    from humanoid_newton.env.robot import UPPER_BODY
    from humanoid_newton.env.scene import resolve_label
    model = env.scene.model
    lower, upper, starts = (getattr(model, n).numpy() for n in ('joint_limit_lower','joint_limit_upper','joint_qd_start'))
    return all(lower[int(starts[resolve_label(env.scene.joint_labels, 'g1/'+name)])] <= value
               <= upper[int(starts[resolve_label(env.scene.joint_labels, 'g1/'+name)])]
               for name, value in zip(UPPER_BODY, pose))


def robot_room_clearance(env, margin=.03):
    """Conservative native collision-shape AABBs, excluding intended floor contact."""
    import newton
    from scipy.spatial.transform import Rotation
    from humanoid_newton.env.scene import transform_mul
    m = env.scene.model
    body, local, low, high, flags = (getattr(m, n).numpy() for n in
        ('shape_body','shape_transform','shape_collision_aabb_lower','shape_collision_aabb_upper','shape_flags'))
    robot, other = [], []
    poses = env.scene.body_q()
    for i, owner in enumerate(body):
        if not int(flags[i]) & int(newton.ShapeFlags.COLLIDE_SHAPES):
            continue
        if not np.isfinite([low[i], high[i]]).all():
            continue
        pose = local[i] if owner < 0 else transform_mul(poses[owner], local[i])
        corners = np.array([[low[i,j] if not (k>>j)&1 else high[i,j] for j in range(3)] for k in range(8)])
        world = Rotation.from_quat(pose[3:]).apply(corners)+pose[:3]
        item = (world.min(0), world.max(0), str(m.shape_label[i]))
        label = env.scene.labels[owner] if owner >= 0 else ''
        if '/g1/' in label:
            robot.append(item)
        elif not any(x in item[2].lower() for x in ('floor','ground')):
            other.append(item)
    if not robot or not other:
        raise ValueError('Clearance requires native robot and room geometry')
    distances = [(float(np.linalg.norm(np.maximum(np.maximum(a-d, c-b), 0.))), rn, on)
                 for a,b,rn in robot for c,d,on in other]
    distance, rname, oname = min(distances)
    # The desk is axis-aligned with its nearest edge at y=-4.9. Even a
    # hand above the tabletop must stay on the robot's side of that edge.
    edge_y = float(SOURCE_TABLE[1] + .75/2)
    edge_gap = float(min(lower[1] for lower, _, _ in robot) - edge_y)
    self_contacts = [p for p in env.contacts.pairs if p.body_a >= 0 and p.body_b >= 0
                     and '/g1/' in env.scene.labels[p.body_a] and '/g1/' in env.scene.labels[p.body_b]]
    return min(distance, edge_gap) >= margin and not self_contacts, dict(clearance_m=distance,
        table_edge_clearance_m=edge_gap, robot_shape=rname,
        other_shape=oname, self_contacts=len(self_contacts), required_m=margin)
