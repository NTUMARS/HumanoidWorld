"""ROA tracks a cuRobo right-hand reach over the dining table in Newton.

Stand at dining_left_00 with arms lowered, pause physics, plan the upper body with
cuRobo in .venv_curobo (table and bottles as boxes), then track the stretched plan
with ROA while legs/root keep the standing reference. Hands are held open. Records
native robot/table and robot/bottle contacts, bottle drift and hand tracking error.
This is a reach probe only: no grasp, walking or task success is implied.
"""
import argparse
from contextlib import nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from humanoid_newton.controllers.registry import create_reference_controller
from humanoid_newton.engine.contacts import NewtonContactReader
from humanoid_newton.runtime.project_catalog import REPO_ROOT, load_project_task
from humanoid_newton.runtime.project_scene import project_simulation
from humanoid_newton.runtime.scene_initialization import resolve_scene_initialization
from humanoid_newton.teleop.project_session import seed_sonic

sys.path.insert(0, str(Path(__file__).parent))
from scalebfm_room001_stand import H264Recorder  # noqa: E402

ARMS_DOWN = dict(right_shoulder_pitch_joint=.2, left_shoulder_pitch_joint=.2,
                 right_elbow_joint=1.3, left_elbow_joint=1.3,
                 right_shoulder_roll_joint=-.15, left_shoulder_roll_joint=.15)
RIGHT_GOAL = dict(right_shoulder_pitch_joint=-.3, right_elbow_joint=0., right_shoulder_roll_joint=-.1)
HAND_OPEN = np.array([.7, 0., 0., 0., 0., 0.])  # Measured collision-free preshape (thumb yaw first).
TABLE_TOP_Z, TABLE_SLAB_M = .808, .04  # Slab thickness is an assumption, not measured.
BOTTLE_HALF_WIDTH_M = .04


def obstacles(scene):
    nav = {o['name']: o['xy_bounds_m'] for o in scene['randomization']['navigation']['static_obstacles']}
    boxes = [dict(name='dining_table_top', min=[*nav['dining_table_top'][:2], TABLE_TOP_Z - TABLE_SLAB_M],
                  max=[*nav['dining_table_top'][2:], TABLE_TOP_Z])]
    for name, xy in nav.items():
        if name.startswith('dining_table_tapered_leg'):
            boxes.append(dict(name=name, min=[*xy[:2], 0.], max=[*xy[2:], TABLE_TOP_Z - TABLE_SLAB_M]))
    for inst in scene['instances']:
        if 'bottle' in inst.get('name', '') and 'position_m' in inst:
            x, y, z = inst['position_m']
            h = BOTTLE_HALF_WIDTH_M
            boxes.append(dict(name=inst['name'], min=[x - h, y - h, TABLE_TOP_Z],
                              max=[x + h, y + h, TABLE_TOP_Z + 2*(z - TABLE_TOP_Z)]))
    return boxes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stance', default='dining_left_00')
    parser.add_argument('--stand-s', type=float, default=2.)
    parser.add_argument('--reach-s', type=float, default=3.)
    parser.add_argument('--hold-s', type=float, default=2.)
    parser.add_argument('--record-video', action='store_true')
    args = parser.parse_args()
    task, source_scene = load_project_task('room_table_manipulation_001-B-02', hand='inspire')
    scene = resolve_scene_initialization(source_scene, task=task, seed=0,
                                         lighting_enabled=False if args.record_video else None)
    stance = next(s for s in source_scene['randomization']['candidate_stances'] if s['name'] == args.stance)
    x, y, floor = stance['position_m']
    scene['robot_initial_pose'] = dict(position=[x, y, .793 + floor], rotation_deg=[0., 0., stance['yaw_deg']])
    task['physics']['cuda_graph'] = False
    output = REPO_ROOT/'results/outputs'/('roa_curobo_reach_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
    output.mkdir(parents=True)
    boxes = obstacles(scene)
    robot_yml = REPO_ROOT/'results/outputs/curobo_g1_inspire/g1_29dof_inspire_curobo.yml'
    config = REPO_ROOT/'cache/mimiclite_models/roa/policy.yaml'
    dt = task['physics']['dt_s']
    report = dict(level='reach_probe_only', stance=stance, obstacles=boxes, arms_down=ARMS_DOWN,
                  right_goal=RIGHT_GOAL, hand_open=HAND_OPEN.tolist(), grasp_or_task_success=False)
    series, violations = [], []
    recorder = H264Recorder(output, task['cameras']['width'], task['cameras']['height'], filename='episode.mp4') if args.record_video else None
    with project_simulation(task, scene, output, render=args.record_video) as (sim, cameras):
        import newton
        import warp as wp
        manager = sim.physics_manager
        model = manager.get_model()
        view, _ = seed_sonic(sim, task, scene)
        names = list(view.groups['body'])
        for side in ('left_hand', 'right_hand'):
            assert view.groups[side][0].endswith('thumb_yaw_joint'), view.groups[side]
        starts = dict(zip(model.joint_label, model.joint_q_start.numpy()))
        q = manager.get_state_0().joint_q.numpy().copy()
        for name, value in ARMS_DOWN.items():
            q[starts['g1/' + name]] = value
        for state in (manager.get_state_0(), manager.get_state_1()):
            state.joint_q.assign(q)
            state.joint_qd.zero_()
            newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        wp.synchronize()
        view.refresh_after_seed()
        obs = view.prepare_obs()
        q_ref = np.asarray(obs['body_q'], float).copy()
        root_ref = np.asarray(obs['floating_base_pose'], float).copy()
        stand_frames = int(args.stand_s*50)
        controller = create_reference_controller('mimiclite_roa', config, names,
                                                 np.tile(q_ref, (stand_frames + 10, 1)),
                                                 np.tile(root_ref, (stand_frames + 10, 1)))
        body_labels = list(model.body_label)
        shape_body = model.shape_body.numpy()
        shape_labels = list(getattr(model, 'shape_label', None) or model.shape_key)
        robot_shapes = {i for i, b in enumerate(shape_body) if b >= 0 and '/g1/' in body_labels[b]}
        # Scene furniture shapes carry no semantic labels, so any non-foot robot
        # contact with a non-robot shape counts as a violation.
        foot_shapes = {i for i in robot_shapes if body_labels[shape_body[i]].endswith('ankle_roll_link')}
        bottle_names = [b['name'] for b in boxes if 'bottle' in b['name']]
        bottle_bodies = {n: next(i for i, label in enumerate(body_labels) if n in label) for n in bottle_names}
        hand_body = next(i for i, label in enumerate(body_labels) if label.endswith('/g1/right_hand_base_link'))
        report['shape_counts'] = dict(robot=len(robot_shapes), foot=len(foot_shapes))
        if not foot_shapes:
            raise RuntimeError('No foot shapes found for contact classification')
        reader = NewtonContactReader(manager)
        bottle_start = {n: manager.get_state_0().body_q.numpy()[i][:3].copy() for n, i in bottle_bodies.items()}

        def camera_frame():
            camera = cameras['third_person']
            root = np.asarray(obs['floating_base_pose'][:3], np.float32)
            # Rear-left, raised view inside the room (floor y starts at 0.1 m) aimed at the table edge.
            target = root + np.array([.22, -.1, .04], np.float32)
            camera.set_world_poses_from_view(np.array([root + [-.63, .75, .7]]), np.array([target]))
            if task['cameras'].get('renderer') == 'ovrtx':
                sim.render()
            camera.update(dt, force_recompute=True)
            recorder.write(camera.data.output['rgb'].warp.numpy()[0])

        plan_world = None
        target = q_ref.copy()
        step, stop_reason = 0, None
        total_steps = None
        with recorder or nullcontext():
            while total_steps is None or step < total_steps:
                if step == stand_frames*4 and total_steps is None:
                    # Physics is paused: no sim.step() happens while planning.
                    request = dict(robot_yml=str(robot_yml), pelvis_pose_wxyz=obs['floating_base_pose'].tolist(),
                                   start_q={n: float(v) for n, v in zip(names, q_ref)},
                                   measured_q={n: float(v) for n, v in zip(names, obs['body_q'])},
                                   goal_q=RIGHT_GOAL, hold_links=['left_hand_base_link'],
                                   obstacles=boxes, duration_s=args.reach_s)
                    (output/'plan_request.json').write_text(json.dumps(request, indent=1))
                    env = dict(os.environ, CUDA_HOME='/usr/local/cuda-12.4')
                    subprocess.run([str(REPO_ROOT/'.venv_curobo/bin/python'), str(Path(__file__).parent/'curobo_plan_request.py'),
                                    '--request', str(output/'plan_request.json'),
                                    '--response', str(output/'plan_response.json')], check=True, env=env)
                    plan = json.loads((output/'plan_response.json').read_text())
                    report['plan'] = {k: v for k, v in plan.items() if k not in ('positions', 'right_hand_base_pelvis')}
                    if not plan['success'] or plan['start_collision'][0] > 0:
                        stop_reason = 'planning_failed'
                        break
                    frame0 = step//4
                    upper = [names.index(n) for n in plan['joint_names']]
                    path = np.tile(q_ref, (len(plan['positions']), 1))
                    path[:, upper] = plan['positions']
                    hold = int(args.hold_s*50)
                    controller.reference_q = np.concatenate((np.tile(q_ref, (frame0, 1)), path,
                                                             np.tile(path[-1], (hold, 1))))
                    controller.reference_root = np.tile(root_ref, (len(controller.reference_q), 1))
                    from scipy.spatial.transform import Rotation
                    pelvis = np.asarray(request['pelvis_pose_wxyz'])
                    rotation = Rotation.from_quat(pelvis[[4, 5, 6, 3]])
                    plan_world = rotation.apply(np.asarray(plan['right_hand_base_pelvis'])) + pelvis[:3]
                    report['plan_frame0'] = frame0
                    total_steps = (len(controller.reference_q) - 1)*4
                if step % 4 == 0:
                    target = controller.step(step, obs['body_q'], obs['body_dq'],
                                             obs['floating_base_pose'][3:7], obs['floating_base_vel'][3:6])
                torque = controller.kp*(target - obs['body_q']) - controller.kd*obs['body_dq']
                commands = {n: float(np.clip(v, -view.limits[n], view.limits[n])) for n, v in zip(names, torque)}
                for side in ('left_hand', 'right_hand'):
                    hand_torque = 4.*(HAND_OPEN - obs[side + '_q']) - .2*obs[side + '_dq']
                    commands.update({n: float(np.clip(v, -view.limits[n], view.limits[n]))
                                     for n, v in zip(view.groups[side], hand_torque)})
                view.write_named_controls(commands)
                sim.step(render=False)
                obs = view.prepare_obs()
                step += 1
                contacts = reader.capture(step)
                for pair in contacts.pairs:
                    pair_shapes = {pair.shape_a, pair.shape_b}
                    mine = pair_shapes & robot_shapes
                    if len(mine) == 1 and not mine & foot_shapes:
                        robot_shape = next(iter(mine))
                        other = next(iter(pair_shapes - mine))
                        violations.append(dict(time_s=step*dt, robot=body_labels[shape_body[robot_shape]],
                                               other=shape_labels[other]))
                if recorder and step % 10 == 0:
                    camera_frame()
                if step % 4 == 0:
                    body_q = manager.get_state_0().body_q.numpy()
                    frame = step//4
                    entry = dict(time_s=step*dt, root=obs['floating_base_pose'][:3].tolist(),
                                 hand=body_q[hand_body][:3].tolist(),
                                 bottle_drift_m=max(float(np.linalg.norm(body_q[i][:3] - bottle_start[n]))
                                                    for n, i in bottle_bodies.items()),
                                 bottles={n: body_q[i][:3].tolist() for n, i in bottle_bodies.items()})
                    if plan_world is not None and frame >= report['plan_frame0']:
                        k = min(frame - report['plan_frame0'], len(plan_world) - 1)
                        entry['hand_error_m'] = float(np.linalg.norm(body_q[hand_body][:3] - plan_world[k]))
                    series.append(entry)
                if obs['floating_base_pose'][2] < .68:
                    stop_reason = 'root_below_0.68_m'
                    break
    errors = [e['hand_error_m'] for e in series if 'hand_error_m' in e]
    report.update(completed_steps=step, sim_time_s=step*dt, stop_reason=stop_reason,
                  min_root_height_m=min(e['root'][2] for e in series),
                  max_bottle_drift_m=max(e['bottle_drift_m'] for e in series),
                  robot_table_or_bottle_contacts=len(violations), first_contacts=violations[:10],
                  hand_error_max_m=max(errors) if errors else None,
                  hand_error_final_m=errors[-1] if errors else None,
                  hand_final_world=series[-1]['hand'], series=series)
    (output/'result.json').write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k not in ('series', 'obstacles')}, indent=1))
    print('output', output.relative_to(REPO_ROOT))


if __name__ == '__main__':
    main()
