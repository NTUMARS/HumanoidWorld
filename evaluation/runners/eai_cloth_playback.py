"""Garment cloth under a recorded robot motion, offline: the robot's bodies follow a replay's recorded poses
(optionally shifted), only the cloth is simulated (eai_cloth_runtime.ClothSolver: wake, enclosure release, VBD and
the cloth contact pipeline).

With one-way coupling the cloth never acts on the robot, so this is the cloth response the runtime gives for that
robot motion, deterministic and faster than real time. Poses are interpolated between the recorded snapshots
(linear position, slerp rotation). Several shifts run on one build; each writes a directory that
`eai_route_walk_render.py` renders (metadata.json, resolved.json, states.jsonl with the robot shifted,
route_walk.json, cloth_states.npz, cloth_contacts.json), and summary.json lists events and garment outcomes.

    PXR_WORK_THREAD_LIMIT=1 PYTHONPATH=src:whole_body_controller:evaluation/runners .venv_sim/bin/python \
        evaluation/runners/eai_cloth_playback.py results/outputs/<replay dir> --shift 0 -0.16 0 --shift 0 -0.13 0 \
        --from-s 13 --output results/outputs/<dir>
"""
import argparse
import json
from pathlib import Path
import time

import newton
import numpy as np
from pxr import Usd, UsdGeom
from scipy.spatial.transform import Rotation
import warp as wp

import eai_cloth_runtime as ecr
from gs_lab_collision_floor import Manager
from humanoid_newton.engine.scene_builder import AssetBinding, AssetSceneBuilder
from humanoid_newton.runtime.project_catalog import asset_file, build_project_scene

ROOT = '/World/envs/env_0'


def build(resolved, friction):
    """Robot and scene as `project_simulation` builds them, with the garments as cloth."""
    holder = ecr.install(friction=friction)
    task, definition = resolved['task'], resolved['scene']
    stage = Usd.Stage.CreateInMemory(); UsdGeom.SetStageUpAxis(stage, 'Z'); UsdGeom.SetStageMetersPerUnit(stage, 1.)
    manager = Manager()
    manager._home_soft_props = manager._home_soft_volumes = None
    manager.request_extended_contact_attribute = lambda name: None  # contact forces are not read here
    scene = AssetSceneBuilder(manager, stage, newton_contacts=not task['physics'].get('use_mujoco_contacts', False))
    scene.builder.begin_world()
    visual = task['robot_visual_field']
    scene.add(AssetBinding('g1', 'mjcf', str(asset_file(task['robot_asset'], task['robot_mjcf_field'])),
                           str(asset_file(task['robot_asset'], visual)) if visual else None, ROOT+'/g1', 'g1'),
              (0., 0., 0.))
    build_project_scene(scene, definition, ROOT)
    for i, kind in enumerate(scene.builder.shape_type):  # full-surface contact samples these meshes' SDFs
        if (kind in (newton.GeoType.MESH, newton.GeoType.CONVEX_MESH)
                and int(scene.builder.shape_flags[i]) & int(newton.ShapeFlags.COLLIDE_PARTICLES)):
            scene.builder.shape_force_sdf[i] = True
    scene.builder.end_world()
    return scene.builder.finalize(device='cuda:0'), holder['cloths']


def pose_at(times, poses, t):
    """Body poses (bodies x 7, xyz + xyzw) at time t: linear position, slerp rotation."""
    k = int(np.clip(np.searchsorted(times, t)-1, 0, len(times)-2))
    a = float(np.clip((t-times[k])/(times[k+1]-times[k]), 0, 1))
    r0, r1 = Rotation.from_quat(poses[k, :, 3:]), Rotation.from_quat(poses[k+1, :, 3:])
    r = r0*Rotation.from_rotvec((r0.inv()*r1).as_rotvec()*a)
    return np.concatenate([poses[k, :, :3]*(1-a)+poses[k+1, :, :3]*a, r.as_quat()], axis=1)


def hamper_share(cloths, x):
    """Share of the points inside the hamper's outer box (registered size, footprint and height)."""
    bag = cloths.hamper
    local = Rotation.from_euler('z', bag['yaw_deg'], degrees=True).inv().apply(x-bag['centre'])
    half = bag['half']
    return float(np.mean((np.abs(local[:, 0]) < half[0]) & (np.abs(local[:, 1]) < half[1])
                         & (local[:, 2] < 2*half[2])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('replay', type=Path, help='eai_real_replay.py output (states.jsonl, metadata.json, resolved.json)')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--shift', nargs=3, type=float, action='append', metavar=('DX', 'DY', 'DZ'),
                   help='added to every recorded robot body position (m); repeat for several runs on one build')
    p.add_argument('--friction', type=float, default=1., help='cloth contact friction (not calibrated)')
    p.add_argument('--from-s', type=float, default=0.)
    p.add_argument('--to-s', type=float, default=None)
    args = p.parse_args()
    meta = json.loads((args.replay/'metadata.json').read_text())
    resolved = json.loads((args.replay/'resolved.json').read_text())
    rows = [json.loads(line) for line in (args.replay/'states.jsonl').open()]
    model, cloths = build(resolved, args.friction)
    labels = list(model.body_label)
    if labels != meta['body_labels']:
        raise RuntimeError('Body order differs from the recording')
    robot = np.array([ecr.is_robot(label) for label in labels])
    times = np.array([r['sim_time'] for r in rows])
    recorded = np.array([r['body_q'] for r in rows], float)
    solver = ecr.ClothSolver(model, [cloths], {'use_mujoco_contacts': False, 'njmax': 4000, 'nconmax': 2000})
    dt = resolved['task']['physics']['dt_s']
    start, stop = args.from_s, args.to_s if args.to_s is not None else float(times[-1])
    control = model.control()
    com = model.body_com.numpy()
    route_source = json.loads((args.replay/'route_walk.json').read_text())
    coarse = {f'{name}{k}': getattr(cg, name) for k, cg in enumerate(cloths.coarse)
              for name in ('cluster', 'faces', 'triangle', 'weights', 'offset', 'pins')}
    args.output.mkdir(parents=True, exist_ok=False)
    summary = []
    for shift in args.shift or [[0., 0., 0.]]:
        poses = recorded.copy()
        poses[:, robot, :3] += shift
        a, b = model.state(), model.state()  # garments back on the hook (model.particle_q), all frozen
        for k, state in enumerate(solver.states):
            if state != ecr.FROZEN:
                solver.set_state(k, ecr.FROZEN)
        solver.events, solver.contact_log, solver.held = [], [], [0]*len(cloths.garments)

        def write(state, t, previous=None):
            q = pose_at(times, poses, t)
            state.body_q.assign(q.astype(np.float32))
            if previous is not None:  # finite-difference twist: COM velocity and angular velocity (world)
                r0, r1 = Rotation.from_quat(previous[:, 3:]), Rotation.from_quat(q[:, 3:])
                w = (r1*r0.inv()).as_rotvec()/dt
                v = (q[:, :3]-previous[:, :3])/dt+np.cross(w, r1.apply(com))
                state.body_qd.assign(np.concatenate([v, w], axis=1).astype(np.float32))
            return q

        snapshot_every = max(1, round(np.median(np.diff(times))/dt))
        frames = {'time_s': [], 'positions': [], 'awake': []}
        previous = write(a, start)
        steps, started = int(round((stop-start)/dt)), time.perf_counter()
        for n in range(steps):
            t = start+(n+1)*dt
            previous = write(b, t, previous)
            if (n+1) % cloths.check_every == 0:
                solver._update(a, t)
            if solver.awake():
                solver.pipeline.collide(a, solver.cloth_contacts)
                solver.soft.step(a, b, control, solver.cloth_contacts, dt)
            else:
                wp.copy(b.particle_q, a.particle_q); wp.copy(b.particle_qd, a.particle_qd)
            a, b = b, a
            if (n+1) % snapshot_every == 0:
                frames['time_s'].append(t)
                frames['positions'].append(a.particle_q.numpy().astype(np.float32))
                frames['awake'].append(solver.awake())
        wall = time.perf_counter()-started
        solver.check_soft_state(a)

        out = args.output/('shift_%+.3f_%+.3f_%+.3f' % tuple(shift))
        out.mkdir()
        (out/'metadata.json').write_text(json.dumps(meta))
        (out/'resolved.json').write_text(json.dumps(resolved))
        with (out/'states.jsonl').open('w') as f:  # every snapshot, so stage times stay those of the replay
            for row, q in zip(rows, poses):
                f.write(json.dumps(dict(row, body_q=q.tolist()))+'\n')
        positions = np.stack(frames['positions'])
        np.savez_compressed(out/'cloth_states.npz', time_s=np.array(frames['time_s']), positions=positions,
                            awake=np.array(frames['awake']), ranges=np.array(cloths.ranges)-cloths.start,
                            names=np.array([g.name for g in cloths.garments]), **coarse)
        (out/'cloth_contacts.json').write_text(json.dumps(solver.contact_log))
        result = {'shift_m': shift, 'events': list(solver.events), 'wall_s': round(wall, 1), 'sim_s': round(steps*dt, 2)}
        for g, (lo, hi) in zip(cloths.garments, np.array(cloths.ranges)-cloths.start):
            x = positions[:, lo:hi]
            result[g.name] = {'max_centroid_z': round(float(x[:, :, 2].mean(1).max()), 3),
                              'final_centroid': np.round(x[-1].mean(0), 3).tolist(),
                              'final_in_hamper': round(hamper_share(cloths, x[-1]), 2)}
        route = dict(route_source, playback={'source': str(args.replay), 'shift_m': shift, 'from_s': start,
                                             'to_s': stop, 'wall_s': round(wall, 1), 'sim_s': round(steps*dt, 2)},
                     cloth={'events': list(solver.events), 'friction': args.friction,
                            'setting': {k: getattr(cloths, k) for k in ('coarse_vertices', 'iterations',
                                                                        'self_contact', 'full_surface_contact')}})
        (out/'route_walk.json').write_text(json.dumps(route, indent=2))
        print(json.dumps(result), flush=True)
        summary.append(result)
    (args.output/'summary.json').write_text(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
