"""Evaluate a SONIC/DFX6 policy on a frozen B5 chair layout, without expert control.

The policy sees live head/chest RGB and proprioception. Success is measured
from contacts and chair geometry; the expert's stage flags are never set.
"""
import argparse
from collections import deque
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from basket_policy_eval import (FPS, HISTORY, INFERENCE_SEED, REPLAN, PolicyClient, check_recording,
                                predict, resolve_policy, state44)
import control_rate  # noqa: E402  (evaluation/control_rate.py; on sys.path via basket_policy_eval)
from humanoid_newton.cli.hb import real_robot_block
from humanoid_newton.collect.recorder import EpisodeRecorder, dumps_line, write_json
from humanoid_newton.env.registry import validate_task_config
from humanoid_newton.env.robot import CONTROL_STEPS, HAND_OPEN, heading_vector, wrap_angle
from humanoid_newton.env.task_env import ExpertFailure, TaskEnv
from humanoid_newton.expert.grasp import _hand_open_check, _periods, hand_contacts, object_bodies, opposed
from humanoid_newton.expert.locomotion import STILL_SPEED_MPS
from humanoid_newton.expert.reach import collision_boxes, collision_shapes, quat_xyzw_to_rotation
from humanoid_newton.rendering.episode_render import VideoWriter, check_video
from humanoid_newton.runtime.project_catalog import asset_metadata
from rigid_live_cameras import LiveCameraProcess, SIZE, VIEWS

POLICY = 'ACT/b5_b512_s4000'


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


class PolicyChair(TaskEnv):
    """Measure B5 completion directly from the policy rollout."""

    read_contacts = True

    def reset(self, seed, levels=()):
        observation = super().reset(seed, levels)
        self._chair_bodies = object_bodies(self, self.config['expert']['object'])
        instance = next(item for item in self.config['layout']['add_instances']
                        if item['name'] == self.config['expert']['object'])
        interaction = asset_metadata(instance['asset_id']).get('interaction', {})
        grasp_body = interaction.get('grasp_body')
        self._chair_body = (next(i for i in self._chair_bodies if self.scene.labels[i].endswith('/'+grasp_body))
                            if grasp_body else self._chair_bodies[0])
        self._chair_frame = interaction.get('task_frame_in_grasp_body',
                                           dict(position_m=[0., 0., 0.], rotation_deg=[0., 0., 0.]))
        self._table_top = next(box for box in collision_boxes(collision_shapes(self.scene.model), self.scene.body_q())
                               if self.config['expert']['table'] in box.name and box.name.endswith('/collision/top'))
        self._prop_bodies = [i for i, label in enumerate(self.scene.labels)
                             if '/g1/' not in label and i not in self._chair_bodies]
        self._chair_speed = 0.
        return observation

    def _chair(self):
        pose = self.scene.body_q()[self._chair_body]
        rotation = quat_xyzw_to_rotation(pose[3:7])
        frame = getattr(self, '_chair_frame', dict(position_m=[0., 0., 0.], rotation_deg=[0., 0., 0.]))
        return (pose[:3]+rotation @ np.asarray(frame['position_m']),
                rotation @ Rotation.from_euler('xyz', frame['rotation_deg'], degrees=True).as_matrix())

    def _contact(self, side):
        return hand_contacts(self, side, self._chair_bodies, loaded_only=True)

    def _floor_supported(self):
        labels = self.scene.model.shape_label
        forces = self.contacts.spatial_forces_native
        if forces is None:
            raise ValueError('B5 support verification requires native contact forces')
        return any((pair.body_a in self._chair_bodies and 'floor_collision' in labels[pair.shape_b])
                   or (pair.body_b in self._chair_bodies and 'floor_collision' in labels[pair.shape_a])
                   for index, pair in enumerate(self.contacts.pairs)
                   if np.any(np.asarray(forces[index][:3]) != 0.))

    def _insertion_center_error(self, position):
        """Separate the final table-center region from the left-biased approach target."""
        parameters = self.config['expert']
        forward = heading_vector(math.radians(parameters['target_yaw_deg']))
        lateral = np.array([-forward[1], forward[0], 0.])
        reference = (self._table_top.center if parameters.get('center_reference') == 'table'
                     else np.asarray(parameters['target_position_m']))
        return float((position-reference) @ lateral)

    def _insertion_depth_remaining(self, position):
        """Measure acceptance from the front table edge without changing navigation."""
        parameters = self.config['expert']
        forward = heading_vector(math.radians(parameters['target_yaw_deg']))
        if 'insertion_depth_m' not in parameters:
            return float((np.asarray(parameters['target_position_m'])-position) @ forward)
        extent = float(np.abs(self._table_top.rotation.T @ forward) @ self._table_top.half)
        return float((self._table_top.center-position) @ forward-extent+parameters['insertion_depth_m'])

    def _requires_centered_insertion(self):
        parameters = self.config['expert']
        return parameters.get('require_centered_insertion', parameters.get('center_under_table', False))

    def _measure_motion(self):
        poses = self.scene.body_q()
        chair_position, _ = self._chair()
        self._chair_speed = float(np.linalg.norm(chair_position-self._last_chair_position)
                                  /(self.scene.dt_s*CONTROL_STEPS))
        self._last_chair_position = chair_position.copy()
        if self._prop_bodies:
            distance = np.linalg.norm(poses[self._prop_bodies, :3]-self._props_start[self._prop_bodies, :3], axis=1)
            index = int(np.argmax(distance))
            if distance[index] > self._prop_motion['max_displacement_m']:
                self._prop_motion = dict(max_displacement_m=float(distance[index]),
                                        body=self.scene.labels[self._prop_bodies[index]])

    def task_state(self):
        if not hasattr(self, '_chair_body'):
            return {}
        position, rotation = self._chair()
        return dict(chair_position_m=position.tolist(),
                    chair_yaw_deg=math.degrees(math.atan2(rotation[1, 0], rotation[0, 0])),
                    chair_speed_mps=self._chair_speed)

    def start_measurement(self):
        self._props_start = self.scene.body_q().copy()
        self._prop_motion = dict(max_displacement_m=0., body=None)
        self._last_chair_position = self._chair()[0].copy()
        self._chair_speed = 0.
        self.trace = []
        self.grasp_periods = 0
        self.required_grasp_periods = _periods(self, self.config['expert']['grip_check_s'])
        self.grasped_at = None
        self.grasp_position = None
        self.completed_at = None
        self.last_checks = {}

    def on_period(self):
        if self.stage != 'policy':
            return
        self._measure_motion()
        parameters = self.config['expert']
        position, rotation = self._chair()
        loaded = {side: self._contact(side) for side in ('left', 'right')}
        contact = {side: hand_contacts(self, side, self._chair_bodies) for side in ('left', 'right')}
        supported = self._floor_supported()
        bilateral = supported and all(opposed(c) for c in loaded.values())
        self.grasp_periods = self.grasp_periods + 1 if bilateral else 0
        if self.grasp_periods >= self.required_grasp_periods and self.grasped_at is None:
            self.grasped_at = self.scene.sim_time_s
            self.grasp_position = position.copy()
        hand_free = all(not (c['thumb'] or c['fingers'] or c['palm']) for c in contact.values())
        forward = heading_vector(math.radians(parameters['target_yaw_deg']))
        pushed_after_grasp = (self.grasp_position is not None
                              and float((position - self.grasp_position) @ forward) > 0.)
        local = (position - self._table_top.center) @ self._table_top.rotation
        yaw = math.degrees(math.atan2(rotation[1, 0], rotation[0, 0]))
        yaw_error = math.degrees(wrap_angle(math.radians(yaw - parameters['target_yaw_deg'])))
        checks = dict(grasped=bool(self.grasped_at is not None),
                      forward_motion_after_grasp=bool(pushed_after_grasp),
                      chair_under_table=bool(np.all(np.abs(local[:2]) <= self._table_top.half[:2])),
                      chair_supported=bool(supported),
                      chair_upright=bool(rotation[2, 2] >= math.cos(math.radians(parameters['yaw_tolerance_deg']))),
                      chair_released=hand_free,
                      chair_still=bool(self._chair_speed <= STILL_SPEED_MPS),
                      props_exactly_static=self._prop_motion['max_displacement_m'] == 0.,
                      standing=bool(self.reward.standing()))
        if parameters.get('align_then_straight_push', False):
            checks['chair_target_depth'] = self._insertion_depth_remaining(position) <= 0.
        if self._requires_centered_insertion():
            checks['chair_centered'] = abs(self._insertion_center_error(position)) <= parameters['center_tolerance_m']
        if parameters.get('push_strategy') not in ('forward', 'body_hold'):
            checks['chair_aligned'] = abs(yaw_error) <= parameters['yaw_tolerance_deg']
        self.last_checks = checks
        self.trace.append(dict(sim_time_s=self.scene.sim_time_s, chair_position_m=position,
                               chair_yaw_error_deg=yaw_error, chair_speed_mps=self._chair_speed,
                               remaining_depth_m=self._insertion_depth_remaining(position),
                               lateral_error_m=self._insertion_center_error(position),
                               loaded_contacts=loaded, all_contacts=contact,
                               consecutive_supported_grasp_periods=self.grasp_periods,
                               checks=checks, prop_displacement=dict(self._prop_motion)))
        if all(checks.values()) and self.completed_at is None:
            self.completed_at = self.scene.sim_time_s


def rollout(policy, output, seed, budget, task, report, stack, sonic_startup_timeout_s=120.,
            *, generalization=None):
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message

    options = dict(name='policy', output_dir=str(output), frame_fps=FPS,
                   sonic_startup_timeout_s=sonic_startup_timeout_s)
    if generalization is not None:
        options.update(generalization.run_options(task))
    env = stack.enter_context(PolicyChair(task, options))
    # The provided configuration already contains the frozen training-distribution
    # draw. Do not apply a second L1/L3 draw here.
    env.reset(seed if generalization is None else generalization.initialization_seed, ())
    scene, robot = env.scene, env.robot
    env._recording = False
    robot.set_hands(HAND_OPEN, HAND_OPEN)
    for side in ('left', 'right'):
        _hand_open_check(env, side, HAND_OPEN, 3.)
    token = np.asarray((robot.latest_debug() or {}).get('token_state', []), np.float32)
    if token.shape != (64,) or not np.isfinite(token).all():
        raise RuntimeError('SONIC did not publish a finite initial token')
    tick = 0

    def send(value, enter=False):
        nonlocal tick
        if enter:
            robot._send(build_command_message(start=True, stop=False, planner=False))
        packet = pack_pose_message(dict(token_state=value.reshape(1, 64), frame_index=np.array([tick], np.int64)),
                                   topic='pose', version=4)
        with robot.lock:
            robot._packet, robot._packet_new = packet, True
        tick += 1

    for i in range(25):
        send(token, enter=i < 5)
        env.control_period(1)
    if generalization is not None:
        generalization.restore(env, report)
        token = generalization.initial_token()
    scene.reset_clock()
    env._frame_index, env._next_frame_step = -1, 0
    env.reward.reset()
    env.start_measurement()
    env.stage = 'policy'
    report['criteria'] = dict(grip_check_s=task['expert']['grip_check_s'],
                              required_supported_grasp_periods=env.required_grasp_periods,
                              control_period_s=scene.dt_s * CONTROL_STEPS,
                              still_speed_mps=STILL_SPEED_MPS,
                              basis='Task B5 geometry and native loaded bilateral opposition; no expert flags')
    recorder = EpisodeRecorder(output/'episode', task_id='b5', config_name='policy', seed=seed)
    recorder.begin(env)
    stack.callback(lambda: recorder.finish(report))
    camera_init = dict(metadata=scene.metadata(), first=dict(body_q=scene.body_q()), steps_per_frame=1,
                       colour_look_views=('chest',))
    camera_kwargs = {} if generalization is None else generalization.camera_kwargs(camera_init)
    cameras = LiveCameraProcess(output/'live_cameras', camera_init, **camera_kwargs)
    stack.callback(cameras.close)
    video = output/'policy_cameras.mp4'
    writer = VideoWriter(video, (SIZE[0]*2, SIZE[1]), FPS)

    def verify_video():
        if writer.frames:
            report['video'] = check_video(video, writer.frames, writer.size, FPS)
    stack.callback(verify_video)
    stack.callback(writer.close)
    policy_trace = stack.enter_context((output/'policy_trace.jsonl').open('x'))
    inference_seed = report.get('inference_seed_base', INFERENCE_SEED)
    history = deque(maxlen=HISTORY)
    chunk, last_hands, image = None, None, None
    execution = control_rate.Execution(FPS)  # control-rate execution (evaluation/control_rate.py, FLASH)
    report['execution'] = execution.record
    poly = dict(chunk=None, t0=0.)

    def on_frame(row):
        nonlocal chunk, last_hands, image
        frame = row['frame_index']
        left, right = (row['inspire_state'][side] for side in ('left', 'right'))
        if frame == 0 and 'cohort' in report:
            report['first_policy_frame'] = dict(joint_q=row['joint_q_full'], inspire_state=row['inspire_state'],
                                                token=token.tolist())
        if last_hands is not None:
            history.append(np.r_[token, last_hands])
        last_hands = np.r_[left, right]
        if frame >= budget:
            return
        if frame % REPLAN == 0:
            if real_robot_block('b5-policy-monitor'):
                raise RuntimeError('Real-robot controller started during the simulation')
            images = cameras.render(dict(index=frame, body_q=row['body_q']))
            for name, rgb in images.items():
                if np.mean(np.ptp(rgb, axis=-1) < 3) > .99:
                    raise RuntimeError(f'{name} is almost entirely gray at frame {frame}')
                if 'cohort' in report and np.all(rgb == 91, axis=-1).mean() > .5:
                    raise RuntimeError(f'{name} is missing the Gaussian room background at frame {frame}')
            state = state44(robot.obs['body_q'], left, right, row['base_pose_world'][3:7])
            meta, reply = predict(policy, frame, images, state, history or [np.r_[token, left, right]], inference_seed)
            chunk = reply['action']
            if (meta['execution_steps'] < REPLAN or chunk.ndim != 2 or chunk.shape[0] < REPLAN
                    or chunk.shape[1] != 76 or not np.isfinite(chunk).all()):
                raise RuntimeError('Policy must provide at least 12 finite SONIC/DFX6 action rows')
            poly.update(chunk=execution.query(meta, reply), t0=scene.sim_time_s)
            image = np.concatenate([images[key] for key in VIEWS], axis=1)
            event = dict(frame=frame, inference_s=meta['head_s'], chair_xyz=env._chair()[0],
                         grasped_at_s=env.grasped_at, checks=env.last_checks)
            policy_trace.write(dumps_line(event) + '\n')
            policy_trace.flush()
            print(dumps_line(event), flush=True)
        # Rendered policy inputs are held between queries, as in B8. One video
        # frame per recorded state avoids extra frames on early success.
        writer.write(image)

    env.on_frame.append(on_frame)
    env._recording = True
    try:
        env._emit_frame()
        while env._frame_index < budget-1 and env.completed_at is None:
            index = env._frame_index % REPLAN
            token = chunk[index, :64]  # the executed history (30 Hz row)
            hands = np.clip(chunk[index, 64:], 0., 1.)
            value = execution.period(poly['chunk'], scene.sim_time_s - poly['t0'])
            if value is not None:  # FLASH: the polynomial at this 20 ms control period
                hands = np.clip(value[64:76], 0., 1.)
            robot.set_hands(hands[:6], hands[6:])
            send(token if value is None else value[:64].astype(np.float32))
            env.control_period(1)
        report['stop_reason'] = 'measured task complete' if env.completed_at is not None else 'policy budget elapsed'
    except ExpertFailure as stop:
        report['stop_reason'] = str(stop)
    finally:
        with (output/'tracking.jsonl').open('x') as stream:
            for row in env.trace:
                stream.write(dumps_line(row) + '\n')
        report.update(sim_time_s=scene.sim_time_s, frames=recorder.frames, checks=env.last_checks,
                      success=bool(env.last_checks and all(env.last_checks.values())),
                      grasped_at_s=env.grasped_at, completed_at_s=env.completed_at,
                      max_other_prop_displacement=dict(env._prop_motion),
                      final_chair_xyz=env._chair()[0])


def main(argv=None, *, generalization=None, task_override=None, provenance=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', default=POLICY)
    parser.add_argument('--task-config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--budget-s', type=float, default=60.)
    parser.add_argument('--sonic-startup-timeout-s', type=float, default=120.,
                        help='Controller readiness timeout, including scene initialization (maximum 600 s)')
    parser.add_argument('--recorded-dataset', type=Path)
    parser.add_argument('--training-episode', type=int, default=0)
    parser.add_argument('--offline-only', action='store_true')
    args = parser.parse_args(argv)
    if not math.isfinite(args.budget_s) or args.budget_s < 1 / FPS:
        parser.error('--budget-s must allow at least one policy frame')
    if not math.isfinite(args.sonic_startup_timeout_s) or not 0 < args.sonic_startup_timeout_s <= 600:
        parser.error('--sonic-startup-timeout-s must be in (0, 600]')
    if args.offline_only and not args.recorded_dataset:
        parser.error('--offline-only requires --recorded-dataset')
    if real_robot_block('b5-policy'):
        raise SystemExit(75)
    if not args.offline_only:
        from evaluation.controller_network import validate_endpoint
        validate_endpoint()
    # Match the actual B5 b85b7e9 training render, not B8's camera colour look.
    if os.environ.get('HB_VIEW_LOOK') not in (None, '', 'lut'):
        parser.error('B5 requires raw head and registered chest LUT, not global raw look')
    policy_config = resolve_policy(args.policy)
    if policy_config['action_space'] != 'sonic_dfx6':
        parser.error('B5 evaluation requires SONIC/DFX6 actions')
    task = yaml.safe_load(args.task_config.read_text()) if task_override is None else task_override
    if generalization is not None and task_override is None:
        task = generalization.configure(task)
    episode = task.setdefault('episode', {})
    if episode.get('max_duration_s') is not None:
        episode['max_duration_s'] = max(episode['max_duration_s'], args.budget_s + .02)
    validate_task_config(task, 'b5', source=str(args.task_config))
    output = args.output.resolve()
    if len(str(output/'policy.sock').encode()) > 107:
        parser.error('Use a shorter --output path for the Unix policy socket')
    output.mkdir(parents=True, exist_ok=False)
    effective_config = output/'task_config.yaml'
    effective_config.write_text(yaml.safe_dump(task, sort_keys=False))
    report = dict(task='b5', seed=args.seed, scene_seed=args.seed, policy=policy_config['name'],
                  inference_seed_base=INFERENCE_SEED, inference_seed_rule='inference_seed_base * 100000 + frame',
                  sonic_startup_timeout_s=args.sonic_startup_timeout_s,
                  task_config_sha256=digest(args.task_config), runner_sha256=digest(__file__),
                  layout=task['layout'], budget_s=args.budget_s, task_timeout_s=episode.get('max_duration_s'),
                  camera_look=dict(ego_view='raw', chest='registered_lut'),
                  success=False, offline_only=args.offline_only)
    if provenance is not None:
        report.update(provenance, effective_task_config_sha256=digest(effective_config))
    try:
        with ExitStack() as stack:
            policy = PolicyClient(output, policy=policy_config['name'], task=task['instruction'])
            stack.callback(policy.close)
            report['policy_server'] = policy.report
            if args.recorded_dataset:
                check_recording(policy, args.recorded_dataset, output, INFERENCE_SEED,
                                policy_config['name'], args.training_episode)
            if not args.offline_only:
                rollout(policy, output, args.seed, round(FPS*args.budget_s), task, report, stack,
                        args.sonic_startup_timeout_s, generalization=generalization)
    except Exception as error:
        report.update(error=f'{type(error).__name__}: {error}', success=False, invalid=True)
        raise
    finally:
        write_json(output/'policy_result.json', report)


if __name__ == '__main__':
    main()
