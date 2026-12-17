"""Clearance between the G1 and the eai props: minimum distance between the robot's MJCF collision geometry and the
props' collision shapes as the scene builds them (Newton model, the shapes the simulation collides, with the run's task
layout), at the poses recorded in a run (states.jsonl) or at planned robot states. Audited:

- the clothes props (hamper, stand, side table; PROPS), which the clothes task b9's layout adds to the scene;
- in runs with a task layout, also the b3 props: the cart and the pedal bin's body and lid (TASK_PROPS); props absent
  from the run's scene are skipped;
- in task b12 runs, instead, the bed and the sofa (the room's static collision shapes, ROOM_PARTS).

Both sides are surface point clouds (about 1 cm spacing), so distances are good to about 1 cm; a negative overlap is
not detected as such, it reads as about 0. Use it on every trial: stage checks alone do not catch a pushed prop.

    PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=src:whole_body_controller:evaluation/runners .venv_sim/bin/python \
        evaluation/runners/eai_prop_clearance.py results/outputs/eai_clothes_pick_<time> [--every 2]
"""
import argparse
import json
from pathlib import Path
import re

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
PROPS = {'hamper': 'objects/beige_hamper', 'stand': 'objects/ekrar_hanging_clothes/EKRAR',
         'table': 'objects/black_side_table'}
# b3 props (task layout), as the end of their body labels (regex); the cart spans several bodies. The foot presses the
# bin's pedal by design, so the pedal is not audited.
TASK_PROPS = {'cart': r'objects/three_tier_cart_001/(Frame|Caster_\d|Wheel_\d)', 'bin': 'garbage_bin',
              'bin_lid': 'garbage_bin/cover'}


def _voxel(points, size):
    keys = np.floor(points/size).astype(np.int64)
    _, keep = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(keep)]


def _sample_triangles(vertices, triangles, spacing):
    """Vertices plus area-weighted samples on the triangles, about one per spacing^2."""
    tri = vertices[triangles]
    area = np.linalg.norm(np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0]), axis=1)/2
    count = np.maximum(0, np.round(area/spacing**2)).astype(int)
    rng = np.random.default_rng(0)
    rows = np.repeat(np.arange(len(tri)), count)
    u, v = rng.random(len(rows)), rng.random(len(rows))
    flip = u+v > 1
    u[flip], v[flip] = 1-u[flip], 1-v[flip]
    t = tri[rows]
    samples = t[:, 0]+u[:, None]*(t[:, 1]-t[:, 0])+v[:, None]*(t[:, 2]-t[:, 0])
    return np.vstack((vertices, samples))


def _box_points(half, spacing):
    axes = [np.linspace(-h, h, max(2, int(np.ceil(2*h/spacing))+1)) for h in half]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    on_face = np.any(np.isclose(np.abs(grid), half, atol=1e-9), axis=1)
    return grid[on_face]


def _round_points(radius, half_height, spacing, capsule):
    """Cylinder (capsule: hemispherical caps) along z."""
    n = max(8, int(np.ceil(2*np.pi*radius/spacing)))
    a = np.linspace(0, 2*np.pi, n, endpoint=False)
    zs = np.linspace(-half_height, half_height, max(2, int(np.ceil(2*half_height/spacing))+1))
    side = np.array([(radius*np.cos(x), radius*np.sin(x), z) for z in zs for x in a])
    if capsule:
        k = np.linspace(0, np.pi/2, max(3, int(np.ceil(radius*np.pi/2/spacing))+1))
        caps = np.array([(radius*np.cos(p)*np.cos(x), radius*np.cos(p)*np.sin(x), s*(half_height+radius*np.sin(p)))
                         for p in k for x in a for s in (-1, 1)])
    else:
        r = np.linspace(0, radius, max(2, int(np.ceil(radius/spacing))+1))
        caps = np.array([(q*np.cos(x), q*np.sin(x), s*half_height) for q in r for x in a for s in (-1, 1)])
    return np.vstack((side, caps))


def robot_clouds(mjcf, spacing=.01):
    """Collision geometry of the robot MJCF as points per body (body frame). Returns (model, {body name: points})."""
    m = mujoco.MjModel.from_xml_path(str(mjcf))
    clouds = {}
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        kind, size = int(m.geom_type[g]), m.geom_size[g]
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            mid = int(m.geom_dataid[g])
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid]+m.mesh_vertnum[mid]].astype(float)
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid]+m.mesh_facenum[mid]]
            local = _sample_triangles(v, f, spacing)
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            local = _round_points(size[0], 0., spacing, True)
        elif kind in (mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_CAPSULE):
            local = _round_points(size[0], size[1], spacing, kind == mujoco.mjtGeom.mjGEOM_CAPSULE)
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            local = _box_points(size[:3], spacing)
        else:
            continue
        quat = m.geom_quat[g]  # wxyz
        pts = Rotation.from_quat([quat[1], quat[2], quat[3], quat[0]]).apply(local)+m.geom_pos[g]
        name = m.body(int(m.geom_bodyid[g])).name
        clouds[name] = np.vstack((clouds[name], pts)) if name in clouds else pts
    return m, {k: _voxel(v, spacing) for k, v in clouds.items()}


def _scene_builder(config):
    from pxr import Usd, UsdGeom
    from humanoid_newton.engine.scene_builder import AssetSceneBuilder
    from humanoid_newton.runtime.project_catalog import build_project_scene
    from gs_lab_collision_floor import Manager
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    scene = AssetSceneBuilder(Manager(), stage)
    scene.builder.begin_world(); build_project_scene(scene, config); scene.builder.end_world()
    return scene.builder


def _body_points(b, body, spacing):
    """Collision shapes of one builder body as points in the body frame (None if it has none)."""
    import newton
    pts = []
    for s in range(len(b.shape_body)):
        if b.shape_body[s] != body or not (int(b.shape_flags[s]) & int(newton.ShapeFlags.COLLIDE_SHAPES)):
            continue
        kind, scale, src = b.shape_type[s], np.asarray(b.shape_scale[s], float), b.shape_source[s]
        if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
            local = _sample_triangles(np.asarray(src.vertices, float)*scale,
                                      np.asarray(src.indices, int).reshape(-1, 3), spacing)
        elif kind == newton.GeoType.BOX:
            local = _box_points(scale, spacing)
        elif kind in (newton.GeoType.CAPSULE, newton.GeoType.CYLINDER):
            local = _round_points(scale[0], scale[1], spacing, kind == newton.GeoType.CAPSULE)
        elif kind == newton.GeoType.SPHERE:
            local = _round_points(scale[0], 0., spacing, True)
        else:
            continue
        xf = b.shape_transform[s]
        p, q = np.asarray(xf[:3], float), np.asarray(xf[3:7], float)  # xyzw
        pts.append(Rotation.from_quat(q).apply(local)+p)
    return _voxel(np.vstack(pts), spacing) if pts else None


def prop_clouds(config, spacing=.01):
    """Collision shapes of the clothes props as the scene builds them (with the clothes task's layout unless the config
    already has a task layout), as points in each prop body's frame.
    Returns {prop key: (body label, points, rest pose x y z qx qy qz qw)}."""
    if 'task_scene_layout' not in config:
        from eai_cloth_runtime import clothes_layout
        config = clothes_layout(config)
    b = _scene_builder(config)
    out = {}
    for key, suffix in PROPS.items():
        (body,) = [i for i, label in enumerate(b.body_label) if label.endswith(suffix)]
        out[key] = (b.body_label[body], _body_points(b, body, spacing), np.asarray(b.body_q[body], float))
    return out


def body_clouds(config, patterns, spacing=.01):
    """prop_clouds for the props of `patterns` (key -> regex for the end of the body labels) present in the scene,
    each over all its bodies: {prop key: [(body label, points, rest pose), ...]}."""
    b = _scene_builder(config)
    out = {}
    for key, pattern in patterns.items():
        for body, label in enumerate(b.body_label):
            pts = _body_points(b, body, spacing) if re.search(f'(^|/){pattern}$', label) else None
            if pts is not None:
                out.setdefault(key, []).append((label, pts, np.asarray(b.body_q[body], float)))
    return out


# Task b12 (sofa cushion): the robot must touch neither the bed nor the sofa; their room collision shapes near the task.
ROOM_PARTS = {'bed': ((-1.5, -4.9, .05), (.6, -3.85, 1.2)), 'sofa': ((-3.7, -2.3, .05), (-.8, -.5, 1.3))}


def room_clouds(config, spacing=.01):
    """Static room collision shapes (as the scene builds them) inside ROOM_PARTS boxes, as world points.
    Returns {part: (None, points, identity pose)} in prop_clouds' format."""
    import newton
    b = _scene_builder(config)
    parts = {key: [] for key in ROOM_PARTS}
    for s in range(len(b.shape_body)):
        if b.shape_body[s] != -1 or not (int(b.shape_flags[s]) & int(newton.ShapeFlags.COLLIDE_SHAPES)) \
                or b.shape_label[s].endswith('floor_collision'):
            continue
        kind, scale, src = b.shape_type[s], np.asarray(b.shape_scale[s], float), b.shape_source[s]
        if kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH):
            local = _sample_triangles(np.asarray(src.vertices, float)*scale, np.asarray(src.indices, int).reshape(-1, 3), spacing)
        elif kind == newton.GeoType.BOX:
            local = _box_points(scale, spacing)
        else:
            continue
        xf = b.shape_transform[s]
        world = Rotation.from_quat(np.asarray(xf[3:7], float)).apply(local)+np.asarray(xf[:3], float)
        for key, (low, high) in ROOM_PARTS.items():
            inside = np.all((world >= low) & (world <= high), axis=1)
            if inside.any():
                parts[key].append(world[inside])
    identity = np.array([0., 0., 0., 0., 0., 0., 1.])
    return {key: (None, _voxel(np.vstack(pts), spacing), identity) for key, pts in parts.items() if pts}


def to_world(points, pose):
    """pose: x, y, z, qx, qy, qz, qw."""
    return Rotation.from_quat(pose[3:7]).apply(points)+pose[:3]


def run_clearance(run, every=1, near=.5):
    """Per recorded frame and prop: minimum robot-prop distance and the robot body closest. Returns a dict."""
    from gs_lab_fridge import read_config
    run = Path(run)
    meta = json.loads((run/'metadata.json').read_text())
    labels = meta['body_labels']
    rows = [json.loads(line) for line in (run/'states.jsonl').open()][::every]
    times = np.array([r['sim_time'] for r in rows])
    stages = [r.get('stage') for r in rows]
    _, robot = robot_clouds(REPO/meta['robot_mjcf'])
    index = {label.rsplit('/', 1)[-1]: i for i, label in enumerate(labels) if '/g1/' in label}
    robot = {name: pts for name, pts in robot.items() if name in index}
    config, patterns = read_config(meta['scene']['id']), PROPS
    if meta.get('task_layout'):  # the task's own objects on the shared scene, as the run built it (b3: bottle, cart)
        from humanoid_newton.runtime.project_catalog import load_household_task
        from humanoid_newton.runtime.task_scene_layout import apply_task_scene_layout
        config = apply_task_scene_layout(config, load_household_task(meta['task_layout']))
        patterns = {**PROPS, **TASK_PROPS}
    else:  # older clothes runs carry no task layout; their props are the clothes task's
        from eai_cloth_runtime import clothes_layout
        config = clothes_layout(config)
    if meta.get('task_layout') == 'b12':  # the room's bed and sofa: static shapes, as world points (body index None)
        props = {key: [(None, pts)] for key, (_, pts, _) in room_clouds(config).items()}
    else:
        props = {key: [(labels.index(label), pts) for label, pts, _ in bodies if label in labels]
                 for key, bodies in body_clouds(config, patterns).items()}
        props = {key: bodies for key, bodies in props.items() if bodies}
    result = {key: dict(distance=np.full(len(rows), np.inf), body=['']*len(rows)) for key in props}
    for f, row in enumerate(rows):
        q = np.asarray(row['body_q'], float)
        world = {name: to_world(pts, q[index[name]]) for name, pts in robot.items()}
        allpts = np.vstack(list(world.values()))
        owner = np.concatenate([[name]*len(p) for name, p in world.items()])
        low, high = allpts.min(0), allpts.max(0)
        for key, bodies in props.items():
            pw = np.vstack([pts if i is None else to_world(pts, q[i]) for i, pts in bodies])
            if np.any(pw.min(0) > high+near) or np.any(pw.max(0) < low-near):
                continue
            dist, which = cKDTree(allpts).query(pw)
            k = int(np.argmin(dist))
            result[key]['distance'][f], result[key]['body'][f] = float(dist[k]), owner[which[k]]
    return times, stages, result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--every', type=int, default=1, help='use every n-th recorded frame')
    args = p.parse_args()
    times, stages, result = run_clearance(args.run, args.every)
    summary = {}
    for key, r in result.items():
        d = r['distance']
        k = int(np.argmin(d))
        per_stage = {}
        for s, v in zip(stages, d):
            per_stage[s] = min(per_stage.get(s, np.inf), v)
        summary[key] = dict(min_m=round(float(d[k]), 3), at_s=round(float(times[k]), 2), stage=stages[k],
                            robot_body=r['body'][k],
                            per_stage_min_m={s: round(float(v), 3) for s, v in per_stage.items() if np.isfinite(v)})
        print(f"{key:7s} min {d[k]*100:5.1f} cm at {times[k]:.2f}s ({stages[k]}), robot {r['body'][k]}")
        print('         per stage (cm): ' + ', '.join(f'{s} {v*100:.1f}' for s, v in per_stage.items() if np.isfinite(v)))
    (args.run/'prop_clearance.json').write_text(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
