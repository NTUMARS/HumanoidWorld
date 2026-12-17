"""Run the real G1/SONIC lockstep controller on LAB's native collision floor.

Retain actual world poses for OVRTX evidence. This is a bounded clear-lane floor
test, not whole-scene obstacle avoidance or movable Gaussian furniture.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import mujoco
import newton
import numpy as np
from scipy.spatial.transform import Rotation

from humanoid_newton.engine.contacts import NewtonContactReader
from humanoid_newton.runtime.project_catalog import REPO_ROOT, _named, _read, asset_file, asset_metadata, load_project_task
from humanoid_newton.runtime.project_scene import project_simulation
from humanoid_newton.teleop.benchmark_action import prepare_action
from humanoid_newton.teleop.project_session import seed_sonic

sys.path.insert(0, str(Path(__file__).parent))
from sonic_upper_body import SonicUpperBody
from render_gs_episode import mjcf_visuals


class WalkingSonic(SonicUpperBody):
    """Refresh validated movement packets using the existing owned transports."""
    def send(self, row, velocity):
        packet, _, _ = prepare_action(self.action)
        with self.lock:
            self.packet = packet
            self.socket.send(packet)
            self.last_sent = time.monotonic()
        time.sleep(0.002)


def run(args):
    if args.robot_variant == 'old':
        from robot_variant import use_old_robot
        use_old_robot()
    index = _read(REPO_ROOT / 'configs/index.json')
    scene = _named(index, 'scenes', args.scene, REPO_ROOT)
    if args.walk_config_scene:  # an authored scene (e.g. home_001) borrows another scene's gates and stages
        cfg = _named(index, 'scenes', args.walk_config_scene, REPO_ROOT)['walking_probe']
        cfg['spawn_xy_source_units'] = scene['robot_initial_pose']['position'][:2]
        cfg['spawn_yaw_deg'] = scene['robot_initial_pose']['rotation_deg'][2]
    else:
        cfg = scene['walking_probe']
    task, _ = load_project_task(cfg['runtime'], hand='inspire')
    task['scene_id'] = scene['id']
    task['robot_spawn_translation_m'] = [0, 0, 0]
    if not args.cuda_graph:
        task['physics']['cuda_graph'] = False
    if args.contacts != 'config':
        task['physics']['use_mujoco_contacts'] = args.contacts == 'mujoco'
    if args.spawn_xy is not None:
        cfg['spawn_xy_source_units'] = list(args.spawn_xy)
    if args.heading_deg is not None:  # e.g. walk toward a wall to check that the robot stops
        heading = np.radians(args.heading_deg)
        cfg['spawn_yaw_deg'] = args.heading_deg
        for stage in cfg['stages']:
            stage['facing'] = [float(np.cos(heading)), float(np.sin(heading)), 0]
    task['cameras']['renderer'] = 'ovrtx'
    task['cameras']['enable_head_camera'] = False
    mjcf = asset_file(task['robot_asset'], task['robot_mjcf_field'])
    source = mujoco.MjModel.from_xml_path(str(mjcf))
    floor_z = asset_metadata(scene['background_asset']).get('collision_floor', {}).get('top_z_source_units', 0.)
    scene['robot_initial_pose'] = {
        'position': [*cfg['spawn_xy_source_units'], floor_z + float(source.qpos0[2])],
        'rotation_deg': [0, 0, cfg['spawn_yaw_deg']],
        'ground_height_m': floor_z,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'resolved.json').write_text(json.dumps({'task': task, 'scene': scene,
        'physics_floor_z': floor_z, 'robot_mjcf_sha256': hashlib.sha256(mjcf.read_bytes()).hexdigest(),
        'transport': 'loopback DDS domain 0 + localhost ZMQ; simulation-clock lockstep',
        'renderer': 'OVRTX; recorded actual world poses with no trajectory placement'}, indent=2))
    result = {'status': 'started', 'scope': 'G1 clear-lane floor walking only', 'stages': [],
              'robot_controller': 'Delivered SONIC v1.1 + target-velocity planner V2',
              'newton_version': newton.__version__, 'floor_z_source_units': floor_z,
              'wall_and_furniture_collision_validated': False,
              'contact_backend': 'mujoco' if task['physics'].get('use_mujoco_contacts', False) else 'newton',
              'cuda_graph': bool(task['physics']['cuda_graph']),
              'spawn_xy_source_units': cfg['spawn_xy_source_units'], 'spawn_yaw_deg': cfg['spawn_yaw_deg'],
              'robot_variant': args.robot_variant}
    torque_peak, torque_at_limit = {}, {}
    hand_contacts = {'samples_with_force': 0, 'peak_force_n': 0.}
    controller = None
    records = []
    samples = []
    try:
        with project_simulation(task, scene, args.output, render=False) as (sim, _):
            manager = sim.physics_manager
            model = manager.get_model()
            view, robot_config = seed_sonic(sim, task, scene)
            open_hand = np.asarray(cfg['open_hand_rad'])
            # Hand stiffness belongs to the hand model (fitted to the real RH56DFX), not to a scene.
            from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import INSPIRE_SIM_KD, INSPIRE_SIM_KP
            result['hand_pd'] = {'kp': INSPIRE_SIM_KP, 'kd': INSPIRE_SIM_KD}
            starts = dict(zip(model.joint_label, model.joint_q_start.numpy()))
            q = manager.get_state_0().joint_q.numpy().copy()
            for side in ('left_hand', 'right_hand'):
                for name, angle in zip(view.groups[side], open_hand, strict=True):
                    q[starts['g1/' + name]] = angle
            for state in (manager.get_state_0(), manager.get_state_1()):
                state.joint_q.assign(q)
                state.joint_qd.zero_()
                newton.eval_fk(model, state.joint_q, state.joint_qd, state)
            view.refresh_after_seed()
            obs = view.prepare_obs()
            (args.output / 'metadata.json').write_text(json.dumps({'body_labels': model.body_label,
                'shape_labels': model.shape_label, 'robot_asset': task['robot_asset'],
                'robot_mjcf': str(mjcf.relative_to(REPO_ROOT)), 'scene': scene,
                'dt_s': task['physics']['dt_s'], 'snapshot_fps': cfg['video']['fps']}, indent=2))
            floor_ids = [i for i, label in enumerate(model.shape_label)  # one slab, or pieces under floor_collision/
                         if label.endswith('/floor_collision') or '/floor_collision/' in label]
            shape_body = model.shape_body.numpy()
            colliding = model.shape_flags.numpy() & int(newton.ShapeFlags.COLLIDE_SHAPES)
            static = np.flatnonzero((shape_body == -1) & (colliding != 0)).tolist()
            obstacles = [i for i in static if '/obstacles/' in model.shape_label[i]]  # scan boxes (gs_scan_collision.py)
            if args.walk_config_scene:  # authored scene: the static box or plane under the spawn at floor height
                transforms, scales_all, types = (model.shape_transform.numpy(), model.shape_scale.numpy(),
                                                 model.shape_type.numpy())
                sx, sy = cfg['spawn_xy_source_units']
                floor_ids = [i for i in static if types[i] == int(newton.GeoType.PLANE) or (
                    types[i] == int(newton.GeoType.BOX) and abs(sx-transforms[i, 0]) <= scales_all[i, 0]
                    and abs(sy-transforms[i, 1]) <= scales_all[i, 1]
                    and abs(transforms[i, 2]+scales_all[i, 2]-floor_z) < .05)]
                result['other_static_colliders'] = len(static) - len(floor_ids)
                if not floor_ids:
                    raise RuntimeError('No floor collider under the spawn')
            elif not floor_ids or sorted(floor_ids + obstacles) != static:
                raise RuntimeError(f'Unexpected static colliders: {static}, floor: {floor_ids}')
            floor_set = set(floor_ids)
            feet = {side: next(i for i, name in enumerate(model.body_label)
                              if name.endswith(f'/g1/{side}_ankle_roll_link')) for side in ('left', 'right')}
            sphere_ids = {side: [i for i, owner in enumerate(shape_body) if owner == body and colliding[i]
                                and model.shape_type.numpy()[i] == int(newton.GeoType.SPHERE)]
                          for side, body in feet.items()}
            if any(len(ids) != 4 for ids in sphere_ids.values()):
                raise ValueError('Expected the original four contact spheres per G1 foot')
            local_shapes, scales = model.shape_transform.numpy(), model.shape_scale.numpy()
            # Bound each visual part by a sphere in its own body frame. The
            # separation of those enclosing spheres is a conservative lower
            # bound on thumb/index mesh separation, measured independently on
            # each hand; it is not inferred from a thumb target error.
            visuals = mjcf_visuals(mjcf)
            hand_geometry = {}
            for side in ('left', 'right'):
                parts = []
                for part in ('thumb_distal', 'index_intermediate'):
                    name = f'{side}_hand_{part}'
                    vertices = np.concatenate([v for v, _ in visuals[name]])
                    centre = (vertices.min(0) + vertices.max(0)) / 2
                    radius = float(np.linalg.norm(vertices-centre, axis=1).max())
                    body = next(i for i, label in enumerate(model.body_label) if label.endswith('/'+name))
                    parts.append((body, centre, radius))
                hand_geometry[side] = parts
            reader = NewtonContactReader(manager)
            hand_bodies = {i for i, label in enumerate(model.body_label) if '/g1/' in label and '_hand_' in label}
            controller = WalkingSonic(task, view, robot_config, args.output, port=args.port,
                                       camera_port=args.port+1)
            def action(stage):
                return {k: stage[k] for k in ('mode', 'movement', 'facing', 'speed_m_s')} | {
                    'left_closure': [0]*6, 'right_closure': [0]*6}
            controller.action = action(cfg['stages'][0])
            controller.start(obs, np.asarray(obs['body_q']))
            started = time.monotonic()
            result['controller_ready'] = controller.process.poll()
            step = 0
            stride = int(round(1 / (cfg['video']['fps'] * task['physics']['dt_s'])))
            dt = task['physics']['dt_s']
            with (args.output / 'steps.jsonl').open('w') as raw, (args.output / 'states.jsonl').open('w') as states:
                for stage in cfg['stages']:
                    before = len(records)
                    controller.action = action(stage)
                    print('STAGE', stage['name'], 'step', step, flush=True)
                    for _ in range(int(round(stage['seconds']/dt))):
                        if step % 4 == 0:
                            controller.send(np.asarray(obs['body_q']), np.zeros(29))
                        commands = controller.body_commands(obs, step)
                        for name, value in commands.items():  # body torques after the motor limit clip
                            torque_peak[name] = max(torque_peak.get(name, 0.), abs(value))
                            torque_at_limit[name] = torque_at_limit.get(name, 0) + (abs(value) >= view.limits[name] - 1e-6)
                        for side in ('left_hand', 'right_hand'):
                            torque = INSPIRE_SIM_KP*(open_hand-obs[side+'_q']) - INSPIRE_SIM_KD*obs[side+'_dq']
                            commands.update({n: float(np.clip(t, -view.limits[n], view.limits[n]))
                                             for n, t in zip(view.groups[side], torque, strict=True)})
                        view.write_named_controls(commands)
                        sim.step(render=False)
                        obs = view.prepare_obs()
                        step += 1
                        poses = manager.get_state_0().body_q.numpy()
                        foot_bottom = {}
                        for side, body in feet.items():
                            pose = poses[body]
                            rotation = Rotation.from_quat(pose[3:])
                            foot_bottom[side] = float(min((pose[:3]+rotation.apply(local_shapes[i,:3]))[2]
                                                         - scales[i,0] for i in sphere_ids[side]))
                        root = np.asarray(obs['floating_base_pose'])
                        tilt = float(np.arccos(np.clip(Rotation.from_quat(root[[4,5,6,3]]).as_matrix()[2,2], -1, 1)))
                        hand_error = float(max(np.max(np.abs(obs[side+'_q']-open_hand))
                                               for side in ('left_hand','right_hand')))
                        flexor_error = float(max(np.max(np.abs(obs[side+'_q'][1:]-open_hand[1:]))
                                                 for side in ('left_hand', 'right_hand')))
                        hand_gap = {}
                        for side, parts in hand_geometry.items():
                            centres = [poses[b,:3] + Rotation.from_quat(poses[b,3:]).apply(c)
                                       for b, c, _ in parts]
                            hand_gap[side] = float(np.linalg.norm(centres[0]-centres[1])
                                                   - sum(r for _, _, r in parts))
                        row = {'step': step, 'sim_time_s': step*dt, 'stage': stage['name'],
                               'root_wxyz': root.tolist(), 'root_tilt_rad': tilt,
                               'root_height_above_floor': float(root[2]-floor_z),
                               'root_speed_xy': float(np.linalg.norm(obs['floating_base_vel'][:2])),
                               'foot_bottom_z': foot_bottom,
                               'foot_clearance': {s: z-floor_z for s, z in foot_bottom.items()},
                               'left_hand_q': obs['left_hand_q'].tolist(), 'right_hand_q': obs['right_hand_q'].tolist(),
                               'hand_open_max_error_rad': hand_error,
                               'hand_flexor_open_max_error_rad': flexor_error,
                               'thumb_index_gap_lower_bound': hand_gap,
                               'policy_ack_step': controller.clock.last_ack_step}
                        if step % stride == 0:
                            # Export the solver's current contacts explicitly, as production capture does:
                            # a reader registered after CUDA graph capture is not refreshed by the graph.
                            view.solver.update_contacts(manager.get_contacts(), manager.get_state_0())
                            contact = reader.capture(step)
                            foot_contacts = []
                            # Contact forces exist only where the reader exports them;
                            # contact pairs alone still prove foot/floor contact.
                            forces = getattr(contact, 'spatial_forces_native', None) or [None] * len(contact.pairs)
                            for pair, force in zip(contact.pairs, forces):
                                if pair.shape_a in floor_set or pair.shape_b in floor_set:
                                    other = pair.body_b if pair.shape_a in floor_set else pair.body_a
                                    side = next((s for s, b in feet.items() if b == other), None)
                                    if side:
                                        foot_contacts.append({'foot': side, 'force_native': None if force is None else list(force),
                                                              'shape_a': pair.shape_a, 'shape_b': pair.shape_b})
                                # Hands against the robot's own body (e.g. thumb on the hip while walking).
                                elif (force is not None and min(pair.body_a, pair.body_b) >= 0
                                        and {pair.body_a, pair.body_b} & hand_bodies):
                                    linear_n = float(np.linalg.norm(force[:3]))
                                    if linear_n > 1e-3:
                                        hand_contacts['samples_with_force'] += 1
                                        hand_contacts['peak_force_n'] = max(hand_contacts['peak_force_n'], linear_n)
                            row['floor_foot_contacts'] = foot_contacts
                            snapshot = {'sequence': step, 'sim_time': step*dt, 'body_q': poses.tolist(),
                                        'stage': stage['name']}
                            states.write(json.dumps(snapshot, separators=(',', ':'))+'\n')
                            samples.append(row.copy())
                        raw.write(json.dumps(row, separators=(',', ':'))+'\n')
                        records.append(row)
                        gates = cfg['gates']
                        if tilt > gates['abort_tilt_rad'] or row['root_height_above_floor'] < gates['minimum_pelvis_height_above_floor']:
                            raise RuntimeError('G1 lost balance or fell below the configured pelvis-height bound')
                    interval = records[before:]
                    result['stages'].append({'name': stage['name'], 'start_step': before,
                        'end_step': step, 'start_xy': interval[0]['root_wxyz'][:2],
                        'end_xy': interval[-1]['root_wxyz'][:2],
                        'maximum_tilt_rad': max(r['root_tilt_rad'] for r in interval)})
                    if stage['name'] == 'settle' and (flexor_error > cfg['hand_flexor_open_error_max_rad']
                            or min(hand_gap.values()) < cfg['minimum_thumb_index_gap_source_units']):
                        raise RuntimeError('Both hands require measured straight flexors and an open thumb web before walking')
            result['solver_status'] = manager.status_snapshot()
            result['wall_time_s'] = time.monotonic() - started  # controller lockstep included
            result['status'] = 'completed'
    except Exception as error:
        result['status'] = 'failed'
        result['error'] = repr(error)
        raise
    finally:
        if controller is not None:
            controller.close()
        result['physics_steps'] = len(records)
        result['snapshots'] = len(samples)
        result['hand_body_contacts'] = hand_contacts  # reported, not gated
        if records:
            result['minimum_root_height_above_floor'] = min(r['root_height_above_floor'] for r in records)
            result['maximum_root_tilt_deg'] = float(np.degrees(max(r['root_tilt_rad'] for r in records)))
            # Reported, not gated: every scene peaks at 8-10 mm in the first 20 ms when the robot lands
            # from its spawn pose (also home_001); standing sinks under 1 mm, walking 3-6 mm.
            result['maximum_foot_penetration_source_units'] = max(0, -min(z for r in records for z in r['foot_clearance'].values()))
            result['maximum_hand_open_error_rad'] = max(r['hand_open_max_error_rad'] for r in records)
            result['maximum_hand_flexor_open_error_rad'] = max(r['hand_flexor_open_max_error_rad'] for r in records)
            result['minimum_thumb_index_gap_lower_bound'] = min(z for r in records for z in r['thumb_index_gap_lower_bound'].values())
            result['foot_contact_samples'] = sum(bool(r.get('floor_foot_contacts')) for r in samples)
            walk = [r for r in records if r['stage']=='walk']
            stop = [r for r in records if r['stage']=='stop']
            if walk:
                result['walk_displacement_xy'] = (np.array(walk[-1]['root_wxyz'][:2])-np.array(walk[0]['root_wxyz'][:2])).tolist()
                result['walk_distance_source_units'] = float(np.linalg.norm(result['walk_displacement_xy']))
            if stop:
                result['final_stop_speed_xy'] = stop[-1]['root_speed_xy']
            result['passed'] = bool(result['status']=='completed'
                and result.get('walk_distance_source_units', 0) >= cfg['gates']['minimum_walk_displacement_source_units']
                and result.get('final_stop_speed_xy', 99) <= cfg['gates']['maximum_stop_speed_source_units_per_s']
                and result['maximum_hand_flexor_open_error_rad'] <= cfg['hand_flexor_open_error_max_rad']
                and result['minimum_thumb_index_gap_lower_bound'] >= cfg['minimum_thumb_index_gap_source_units'])
        result['body_torque_peak_n_m'] = torque_peak
        result['body_torque_limit_n_m'] = {name: view.limits[name] for name in torque_peak}
        result['body_steps_at_torque_limit'] = {k: v for k, v in torque_at_limit.items() if v}
        (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', default='eai_room_001')
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--port', default=15576, type=int)
    parser.add_argument('--contacts', choices=('config', 'mujoco', 'newton'), default='config',
                        help='Contact backend: the runtime config value, MuJoCo contacts or Newton collision')
    parser.add_argument('--cuda-graph', action='store_true',
                        help="Keep the runtime's CUDA graph setting instead of running without it")
    parser.add_argument('--spawn-xy', type=float, nargs=2, help='Override the scene walk spawn [m]')
    parser.add_argument('--heading-deg', type=float, help='Override spawn yaw and stage facing (world frame)')
    parser.add_argument('--walk-config-scene',
                        help="Borrow this scene's walking_probe for a scene without one; start at the scene's own pose")
    parser.add_argument('--robot-variant', choices=('current', 'old'), default='current',
                        help='old: the G1 before the rev_1_0 switch (evaluation/runners/robot_variant.py)')
    run(parser.parse_args())


if __name__ == '__main__':
    main()
