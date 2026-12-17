"""Evaluate one policy on a frozen B8 layout with live cameras and contacts."""

import argparse
from collections import deque
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from basket_generalization import GeneralizationCameras
from basket_policy_eval import (FPS, GREY_VOID, HISTORY, REPLAN, PolicyClient, check_recording, control_rate,
                                predict, resolve_policy, state44)
from b8_generalization_runtime import read_runtime_case, read_runtime_inputs, restore_posture
from b8_training_start import TrainingFrameZero
from b8_wipe_effects import MeasuredWipe, held
from b8_wipe_replay import add_stain_display, digest, vertex_normals
from humanoid_newton.cli.hb import real_robot_block
from humanoid_newton.collect.recorder import EpisodeRecorder, dumps_line, write_json
from humanoid_newton.env.registry import validate_task_config
from humanoid_newton.env.robot import HAND_OPEN
from humanoid_newton.env.task_env import ExpertFailure
from humanoid_newton.expert.grasp import _hand_open_check, hand_contacts
from humanoid_newton.expert.manipulation_object import manipulation_object
from humanoid_newton.expert.reach import collision_boxes, collision_shapes
from humanoid_newton.rendering.episode_render import VideoWriter, check_video, raw_gray_fraction
from humanoid_newton.tasks.b8 import b8
from rigid_live_cameras import LiveCameras, LiveCameraProcess, SIZE, SplitLiveCameraProcess, VIEWS

STAIN_PATH = '/World/B8VirtualStains'


def control_times(scene, robot, env):
    return dict(physics_step=scene.timing['step_s'], contact_read=scene.timing['contact_read_s'],
                sonic_lockstep=robot.timing['lockstep_s'], hand_controls=robot.timing['hands_s'],
                state_readback=robot.timing['observe_s'], frame_state=env.timing['frame_state_s'],
                on_period=env.timing['on_period_s'])


def round_summary(samples):
    steady = samples[1:]
    summary = dict(steady_rounds=len(steady), first_query_s=samples[0] if samples else None)
    if steady:
        total = sum(row['total'] for row in steady)
        summary['steady'] = {}
        for key in steady[0]:
            values = [row[key] for row in steady]
            summary['steady'][key] = dict(mean_s=float(np.mean(values)), median_s=float(np.median(values)),
                                          p95_s=float(np.percentile(values, 95)), wall_fraction=sum(values)/total)
    return summary


class WipeCameras(LiveCameras):
    def setup_stage(self, stage, first):
        from pxr import Usd, UsdGeom, UsdShade, Vt

        settings = first['effects']
        model = MeasuredWipe(settings, first['table_top'], first['table_rotation'])
        self.skin_path = first['tool_path'] + '/VisualSkin'
        root = stage.GetPrimAtPath(first['tool_path'])
        shape, = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Gprim)
                  and UsdGeom.Imageable(p).ComputeVisibility() != 'invisible']
        material = UsdShade.MaterialBindingAPI(shape).ComputeBoundMaterial()[0]
        UsdGeom.Imageable(shape).CreateVisibilityAttr().Set('invisible')
        mesh = UsdGeom.Mesh.Define(stage, self.skin_path)
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(model.faces), 4, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(model.faces.ravel()))
        mesh.CreateSubdivisionSchemeAttr('none')
        mesh.SetNormalsInterpolation('vertex')
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(first['skin']))
        _, self.groups = np.unique(np.round(model.rest, 9), axis=0, return_inverse=True)
        self.faces = model.faces
        mesh.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(vertex_normals(first['skin'], self.faces, self.groups)))
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)

        stride = settings['mask_display_stride']
        y, x = np.mgrid[stride//2:model.stain.initial.shape[0]:stride,
                        stride//2:model.stain.initial.shape[1]:stride]
        active = model.stain.initial[y, x] > 0
        self.y, self.x = y[active], x[active]
        add_stain_display(stage, settings, model.stain, model.top, model.table_rotation,
                          self.y, self.x, stride, [model.stain.initial[self.y, self.x].astype(np.float32)],
                          [0], path=STAIN_PATH)
        stage.GetRootLayer().Save()
        self.last_mask = None

    def _write(self, frame):
        super()._write(frame)
        mask = frame['opacity'][self.y, self.x].astype(np.float32)
        if not np.array_equal(mask, self.last_mask):
            self.renderer.write_array_attribute([STAIN_PATH], 'primvars:displayOpacity', [mask])
            self.last_mask = mask
        skin = frame['skin']
        normals = vertex_normals(skin, self.faces, self.groups)
        self.renderer.write_array_attribute([self.skin_path], 'points', [skin])
        self.renderer.write_array_attribute([self.skin_path], 'normals', [normals])


class WipeGeneralizationCameras(WipeCameras, GeneralizationCameras):
    def setup_stage(self, stage, first):
        WipeCameras.setup_stage(self, stage, first)
        GeneralizationCameras.setup_stage(self, stage, first)


class PolicyWipe(b8):
    def start_measurement(self, effects):
        self.tool = manipulation_object(self, effects['tool'])
        self.hand = effects['hand']
        boxes = collision_boxes(collision_shapes(self.scene.model), self.scene.body_q(), radius_m=None)
        self.table = next(box for box in boxes if f"{effects['table']}/collision/top" in box.name)
        top = self.table.center + self.table.rotation[:, 2]*self.table.half[2]
        self.wipe = MeasuredWipe(dict(effects, cleaning_stages=['policy']), top, self.table.rotation)
        self.skin = self.wipe.rest.copy() + [0, 0, self.wipe.half[2]]
        self.skin[:, 2] = np.maximum(self.skin[:, 2], self.wipe.skin_floor_m)
        self.trace = []
        self.initial_tool_z = float(self.tool.frame()[0][2])
        self.grasp_run = 0
        self.grasped_at = None
        self.release_at = None

    def on_period(self):
        super().on_period()
        if self.stage != 'policy':
            return
        contacts = self.contacts
        native = []
        for index, pair in enumerate(contacts.pairs):
            if pair.body_a in self.tool.bodies:
                other, point = pair.body_b, contacts.points_a_local_m[index]
            elif pair.body_b in self.tool.bodies:
                other, point = pair.body_a, contacts.points_b_local_m[index]
            else:
                continue
            force = contacts.spatial_forces_native[index]
            native.append(dict(other_body=self.scene.labels[other] if other >= 0 else 'world',
                               tool_point_body_local_m=point,
                               linear_force_magnitude_n=float(np.linalg.norm(force[:3]))))
        grip = hand_contacts(self, self.hand, self.tool.bodies, loaded_only=True)
        sides = {side: self.tool.contacts(side) for side in ('left', 'right')}
        hand_free = all(not any(c.get(key) for key in ('thumb', 'fingers', 'palm')) for c in sides.values())
        pose = self.tool.pose()
        row = dict(sim_time_s=self.scene.sim_time_s, stage=self.stage, tool_native_contacts=native,
                   object_pose_world_xyz_xyzw=pose, loaded_hand_object_contacts=grip,
                   hand_contacts=sides, hand_free=hand_free)
        skin, feedback = self.wipe.update(row, .02)
        self.skin = skin.astype(np.float32)
        supported = feedback['table_load_magnitude_n'] > 0
        self.grasp_run = self.grasp_run + 1 if held(grip) and not supported else 0
        if self.grasp_run >= 25 and self.grasped_at is None:
            self.grasped_at = self.scene.sim_time_s
        footprint = self.table.rotation.T @ (pose[:3] - self.table.center)
        _, rotation, half = self.tool.frame()
        extent = np.abs(self.table.rotation.T @ rotation) @ half
        on_table = bool(np.all(np.abs(footprint[:2]) + extent[:2] <= self.table.half[:2]))
        row.update(feedback, supported=supported, footprint_on_table=on_table,
                   pelvis_xyz=self.robot.pelvis_pose()[0], inspire_state=self.robot.hand_state(),
                   inspire_command=self.robot.hand_cmd(), prop_displacement=self._pickup_prop_motion)
        self.trace.append(row)
        if self.grasped_at is not None and feedback['remaining_opacity_fraction'] == 0 and supported and hand_free and on_table:
            self.release_at = self.scene.sim_time_s


def rollout(policy, output, seed, budget, task, effects, report, stack, *, case=None, extra=None, training_start=None):
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message

    setup_started = perf_counter()
    extra = extra or {}
    run = dict(name='policy', output_dir=str(output), frame_fps=FPS)
    if 'scene_definition' in extra:
        run['scene_definition'] = extra['scene_definition']
    env = stack.enter_context(PolicyWipe(task, run))
    env.reset(seed, ())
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
    if 'posture' in extra:
        restore_posture(env, extra['posture'])
    if training_start is not None:
        report['training_frame0_restore'] = training_start.restore(env)
    env.start_measurement(effects)
    env.stage = 'policy'
    scene.reset_clock()
    env._frame_index, env._next_frame_step = -1, 0
    env.reward.reset()
    first = dict(body_q=scene.body_q(), effects=effects, table_top=env.wipe.top,
                 table_rotation=env.wipe.table_rotation, skin=env.skin.astype(np.float32),
                 tool_path=scene.labels[next(iter(env.tool.bodies))])
    write_json(output/'tracking_manifest.json', dict(visual_effects=dict(
        table_center_world_m=env.wipe.top, table_rotation_world=env.wipe.table_rotation)))
    recorder = EpisodeRecorder(output/'episode', task_id='b8', config_name='policy', seed=seed)
    recorder.begin(env)
    stack.callback(lambda: recorder.finish(report))
    camera_kwargs = dict(metadata=scene.metadata(), first=first, steps_per_frame=1)
    camera_class = WipeCameras
    if case and case['group'] == 'A':
        camera_kwargs.update(case=case, spec=case['appearance'])
        camera_class = WipeGeneralizationCameras
    camera_started = perf_counter()
    camera_process = LiveCameraProcess
    if os.environ.get('HB_HYBRID') == 'chest':
        if camera_class is WipeCameras:
            camera_process = SplitLiveCameraProcess
        else:
            print('[hybrid] using OVRTX for the B8 appearance case', flush=True)
    cameras = camera_process(output/'live_cameras', camera_kwargs, camera_class=camera_class)
    report.update(camera_setup_s=perf_counter() - camera_started, camera_backend=cameras.backend)
    stack.callback(cameras.close)
    video = output/'policy_cameras.mp4'
    writer = VideoWriter(video, (SIZE[0]*2, SIZE[1]), FPS)
    def verify_video():
        if writer.frames:
            report['video'] = check_video(video, writer.frames, writer.size, FPS)
    stack.callback(verify_video)
    stack.callback(writer.close)
    policy_trace = stack.enter_context((output/'policy_trace.jsonl').open('x'))
    history = deque(maxlen=HISTORY)
    seed_idle_history = policy.report.get('model') != 'flash'
    execution = control_rate.Execution(FPS)
    report['execution'] = execution.record
    chunk = polynomial = None
    query_time_s = 0.
    last_hands = None
    samples = []

    def on_frame(row):
        nonlocal chunk, last_hands, polynomial, query_time_s, previous_control, previous_end
        frame = row['frame_index']
        left, right = (row['inspire_state'][side] for side in ('left', 'right'))
        if last_hands is not None:
            history.append(np.r_[token, last_hands])
        last_hands = np.r_[left, right]
        if frame % REPLAN != 0 or frame >= budget:
            return
        if real_robot_block('b8-policy-monitor'):
            raise RuntimeError('Real-robot controller started during the simulation')
        camera_started = perf_counter()
        images = cameras.render(dict(index=frame, body_q=row['body_q'], skin=env.skin.astype(np.float32),
                                     opacity=env.wipe.stain.opacity))
        camera_s = perf_counter() - camera_started
        for name, rgb in images.items():
            grey = raw_gray_fraction(rgb)
            if grey > GREY_VOID:
                report.setdefault('grey_frames', []).append(dict(frame=frame, view=name, share=round(grey, 3)))
            if np.mean(np.ptp(rgb, axis=-1) < 3) > .99:
                raise RuntimeError(f'{name} is almost entirely gray at frame {frame}')
        state = state44(robot.obs['body_q'], left, right, row['base_pose_world'][3:7])
        request_history = history
        if not request_history and seed_idle_history:
            request_history = [np.r_[token, left, right]]
        policy_started = perf_counter()
        meta, reply = predict(policy, frame, images, state, request_history, seed)
        policy_s = perf_counter() - policy_started
        chunk = reply['action']
        if meta['execution_steps'] < REPLAN or not np.isfinite(chunk).all():
            raise RuntimeError('Policy must provide at least 12 finite action rows')
        polynomial = execution.query(meta, reply)
        query_time_s = scene.sim_time_s
        video_started = perf_counter()
        image = np.concatenate([images[key] for key in VIEWS], axis=1)
        for _ in range(min(REPLAN, budget-frame)):
            writer.write(image)
        end = perf_counter()
        control = control_times(scene, robot, env)
        parts = {key: value - previous_control[key] for key, value in control.items()}
        render_s = cameras.render_seconds[-1]
        parts.update(camera_render=render_s, camera_transport=camera_s - render_s,
                     policy_model=meta['head_s'], policy_overhead=policy_s - meta['head_s'],
                     video_write=end - video_started)
        total = end - previous_end
        parts.update(other=total - sum(parts.values()), total=total)
        samples.append(parts)
        previous_control, previous_end = control, end
        event = dict(frame=frame, inference_s=meta['head_s'], round_timing_s=parts, tool_xyz=env.tool.frame()[0],
                     grasped_at=env.grasped_at, stain_remaining=float(env.wipe.stain.opacity.sum()
                                                                   / env.wipe.initial_opacity),
                     history_rows_sent=len(request_history), right_hand=right)
        policy_trace.write(dumps_line(event) + '\n')
        policy_trace.flush()
        print(dumps_line(event), flush=True)

    env.on_frame.append(on_frame)
    env._recording = True
    previous_control = control_times(scene, robot, env)
    previous_end = perf_counter()
    report['rollout_setup_s'] = previous_end - setup_started
    try:
        env._emit_frame()
        while env._frame_index < budget-1 and env.release_at is None:
            index = env._frame_index % REPLAN
            token = chunk[index, :64]
            action = execution.period(polynomial, scene.sim_time_s - query_time_s)
            if action is None:
                action = chunk[index]
            hands = np.clip(action[64:], 0., 1.)
            robot.set_hands(hands[:6], hands[6:])
            send(action[:64].astype(np.float32, copy=False))
            env.control_period(1)
        report['stop_reason'] = 'supported release after cleaning' if env.release_at else 'policy budget elapsed'
    except ExpertFailure as stop:
        report['stop_reason'] = str(stop)
    finally:
        report['round_timing'] = round_summary(samples)
        with (output/'tracking.jsonl').open('x') as stream:
            for row in env.trace:
                stream.write(dumps_line(row) + '\n')
        last = env.trace[-1] if env.trace else {}
        stain = env.wipe.summary()
        np.savez_compressed(output/'stain_masks.npz', initial=env.wipe.stain.initial,
                            final=env.wipe.stain.opacity,
                            x_table_m=env.wipe.stain.x + effects['patch_center_in_table_m'][0],
                            y_table_m=env.wipe.stain.y + effects['patch_center_in_table_m'][1])
        props = env._pickup_prop_motion
        checks = dict(grasp=env.grasped_at is not None, cleaned=stain['removed_opacity_fraction'] == 1.,
                      release_after_cleaning=env.release_at is not None,
                      props_exactly_static=props['max_displacement_m'] == 0., standing=env.reward.standing())
        report.update(sim_time_s=scene.sim_time_s, frames=recorder.frames, checks=checks,
                      success=all(checks.values()), grasped_at_s=env.grasped_at, released_at_s=env.release_at,
                      stain=stain, max_other_prop_displacement=props, final_supported=last.get('supported'),
                      final_hand_free=last.get('hand_free'), final_tool_pose=last.get('object_pose_world_xyz_xyzw'),
                      max_tool_lift_m=max([0.] + [r['object_pose_world_xyz_xyzw'][2]-env.initial_tool_z for r in env.trace]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', required=True, help='Registered SONIC/DFX6 policy and checkpoint')
    parser.add_argument('--task-config', type=Path)
    parser.add_argument('--effects', type=Path)
    parser.add_argument('--generalization-manifest', type=Path)
    parser.add_argument('--generalization-case')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--budget-s', type=float, default=60.)
    parser.add_argument('--recorded-dataset', type=Path)
    parser.add_argument('--training-episode', type=int, default=37)
    parser.add_argument('--start-from-training-frame0', type=Path, metavar='DATASET',
                        help='Restore the observed training posture before the first live query')
    args = parser.parse_args()
    if args.training_episode < 0:
        parser.error('--training-episode must be nonnegative')
    case, extra = None, None
    if args.generalization_manifest or args.generalization_case:
        if not (args.generalization_manifest and args.generalization_case) or args.task_config or args.effects:
            parser.error('Use both generalization arguments, or pass --task-config and --effects')
        if args.start_from_training_frame0 is not None:
            parser.error('--start-from-training-frame0 requires an explicit task config and effects')
        case = read_runtime_case(args.generalization_manifest, args.generalization_case, args.seed)
        task, effects, extra = read_runtime_inputs(args.generalization_manifest, case)
        args.task_config = args.generalization_manifest.parent / case['task_config']
        args.effects = args.generalization_manifest.parent / case['effects_config']
    else:
        if not (args.task_config and args.effects):
            parser.error('Pass --task-config and --effects, or both generalization arguments')
        task = yaml.safe_load(args.task_config.read_text())
        effects = json.loads(args.effects.read_text())
    if not math.isfinite(args.budget_s) or args.budget_s < 1 / FPS:
        parser.error('--budget-s must allow at least one policy frame')
    if real_robot_block('b8-policy'):
        raise SystemExit(75)
    policy_config = resolve_policy(args.policy)
    if policy_config['action_space'] != 'sonic_dfx6':
        parser.error('B8 evaluation requires SONIC/DFX6 actions')
    policy_name = policy_config['name']
    # This closed-loop runner owns the policy clock. Keep the expert timeout
    # from ending the run before its last requested frame and contact sample.
    episode = task.setdefault('episode', {})
    if episode.get('max_duration_s') is not None:
        episode['max_duration_s'] = max(episode['max_duration_s'], args.budget_s + .02)
    validate_task_config(task, 'b8', source=str(args.task_config))
    training_start = (TrainingFrameZero(args.start_from_training_frame0, args.training_episode)
                      if args.start_from_training_frame0 is not None else None)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/'visual_effects_config.json', effects)
    report = dict(task='b8', seed=args.seed, policy=policy_name, task_config_sha256=digest(args.task_config),
                  effects_sha256=digest(args.effects), layout=task['layout'], budget_s=args.budget_s,
                  task_timeout_s=episode.get('max_duration_s'))
    if case:
        report['generalization'] = dict(id=case['id'], group=case['group'], condition=case['condition'],
                                        manifest_sha256=digest(args.generalization_manifest),
                                        files_sha256=case['files_sha256'])
    try:
        with ExitStack() as stack:
            policy = PolicyClient(output, policy=policy_name, task=task['instruction'])
            stack.callback(policy.close)
            report['policy_server'] = policy.report
            if args.recorded_dataset:
                check_recording(policy, args.recorded_dataset, output, args.seed,
                                policy_name, args.training_episode)
            rollout(policy, output, args.seed, round(FPS*args.budget_s), task, effects, report, stack,
                    case=case, extra=extra, training_start=training_start)
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        report['stop_reason'] = f"error: {report['error']}"
        raise
    finally:
        write_json(output/'policy_result.json', report)


if __name__ == '__main__':
    main()
