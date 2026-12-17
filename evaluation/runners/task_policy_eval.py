"""Camera-conditioned native token policy evaluation of a registered TaskEnv task (B17 tray_carry_bar, A5
box_to_trolley_v2_factory, ...): the generic form of trolley_v3_policy_eval.py.

    python evaluation/runners/task_policy_eval.py --policy <Policy>/<checkpoint> --task-config <resolved task json> \
        --seed N --output <dir> [--eval-conditions <json>] [--appearance <preset>] [--budget-s S]

The task's scripted expert is never called. The scene, the L1 + L3 reset, SONIC and the cameras are the collection's
own; the policy owns the robot from the first frame (SONIC motion token 64 + INSPIRE left 6 / right 6, 16-row chunks
at 30 Hz, queried every 16 frames with the head and chest views, state44 and the executed-action history).

Success is the task's own checker, ``TaskEnv.run_reward()``, evaluated every ``CHECK_EVERY`` control periods (a task
whose checker needs state that only its expert writes has a hook, TASK_HOOKS); the episode ends when it holds, at the
policy budget,
when a task object is dropped (``DROP_GRACE_S`` later), when the robot falls, or at the task's own time limit.
An infrastructure error is never a failure: status ``infrastructure_error``, success ``null`` (re-run the seed).

``layout.robot_initial_joints_deg`` (generalization category D) is held as the reset's commanded arm posture for any
task, through the ``TaskEnv.start_upper_body`` hook; absent, the reset is exactly the collection's.
"""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

SUCCESS_RULE = 'task_run_reward_v1'
CHECK_EVERY = 5        # control periods between success checks (0.1 s at 50 Hz)
DROP_GRACE_S = 2.0     # the episode ends this long after a task object is dropped
FPS = 30               # policy / dataset frame rate
HISTORY_ROWS = 40

REPO = Path(__file__).resolve().parents[2]
_HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(_HERE), str(REPO/'src'), str(REPO/'evaluation'), str(REPO/'evaluation/runners'),
                str(REPO/'whole_body_controller'),
                str(REPO/'whole_body_controller/external_dependencies/unitree_sdk2_python')]
os.environ['PYTHONPATH'] = os.pathsep.join(sys.path[:6])
os.environ['CYCLONEDDS_HOME'] = str(REPO/'whole_body_controller/runtime/cyclonedds')
from humanoid_newton.collect.recorder import EpisodeRecorder, to_jsonable  # noqa: E402
from humanoid_newton.env.registry import load_task_class  # noqa: E402
from humanoid_newton.env.task_env import ExpertFailure, EpisodeTimeout  # noqa: E402
from humanoid_newton.env.robot import RobotManager, UPPER_BODY  # noqa: E402
from humanoid_newton.rendering.episode_render import VideoWriter  # noqa: E402
from humanoid_newton.cli.hb import real_robot_block  # noqa: E402
from policy_client import PolicyClient, PreviewStop, state44  # noqa: E402
from rigid_live_cameras import LiveCameraProcess  # noqa: E402

# Expert-only motor interfaces: a policy rollout must never reach them.
HYBRID_API = ('set_arm_contact_force', 'set_arm_policy_blend', 'set_empty_wrist_reference', 'set_swing_clearance',
              'set_stance_reference', 'set_stance_support_wrenches')


class TaskHook:
    """What a task needs beyond its ``run_reward()`` to be checked without its expert. ``hold_checks``: consecutive
    true checks (every CHECK_EVERY periods) before success."""
    hold_checks = 1

    def begin(self, env):
        pass

    def before_check(self, env):
        pass


class BoxToTrolleyHook(TaskHook):
    """box_to_trolley_v2*: run_reward() reads record['final'], which only the expert's last stage writes. Here the
    task's own per-period monitor (hand / deck forces on the carton) runs from the first policy frame and the same
    deck evidence (_deck_evidence: carton on the deck, level, borne by it, no hand force over the last 10 periods)
    is taken at every check; success must hold for 0.5 s. Its fall check keeps the pelvis-height test; the test
    against SONIC's planner target does not apply to streamed tokens."""
    hold_checks = 5

    def begin(self, env):
        import math
        yaw = env.robot.yaw()
        env.forward = np.array([math.cos(yaw), math.sin(yaw), 0.])
        env.left = np.array([-math.sin(yaw), math.cos(yaw), 0.])
        env.record, env.samples = {}, []
        env._fall_grace_until = float('inf')
        env._monitor = True

    def before_check(self, env):
        del env.samples[:-50]
        env.record['final'] = env._deck_evidence()


TASK_HOOKS = {'box_to_trolley_v2': BoxToTrolleyHook, 'box_to_trolley_v2_factory': BoxToTrolleyHook}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=to_jsonable) + '\n')


def collect_profile(name='demo_randomized'):
    import yaml
    profile = yaml.safe_load((REPO/'configs/collect'/f'{name}.yaml').read_text())
    return {k: v for k, v in profile.items() if k not in ('path', 'sha256')}


def with_initial_joints(task_class):
    """The task class with layout.robot_initial_joints_deg applied to the reset's commanded upper body."""
    class _Task(task_class):
        def start_upper_body(self):
            row = super().start_upper_body()
            joints = dict((self.config.get('layout') or {}).get('robot_initial_joints_deg') or {})
            if not joints:
                return row
            from humanoid_newton.env.robot import sonic_default_upper_body
            row = np.array(sonic_default_upper_body(self.robot) if row is None else row, float)
            unknown = sorted(set(joints) - set(UPPER_BODY))
            if unknown:
                raise ValueError(f'robot_initial_joints_deg: not streamed upper-body joints: {unknown}')
            for name, degrees in joints.items():
                row[UPPER_BODY.index(name)] = np.radians(float(degrees))
            return row
    _Task.__name__ = _Task.__qualname__ = task_class.__name__
    return _Task


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--policy', required=True)
    parser.add_argument('--task-config', type=Path, required=True, help='Resolved task configuration (JSON)')
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--levels', default='L1,L3', help='Randomization levels of the reset (the dataset: L1,L3)')
    parser.add_argument('--budget-s', type=float, default=None,
                        help='Policy seconds; default: the task config episode.max_duration_s')
    parser.add_argument('--policy-device', default='cuda:0')
    parser.add_argument('--render-gpu', default=None, help='Optional physical GPU for the renderer child')
    from humanoid_newton.rendering.scene_appearance import (add_appearance_arguments, appearance_from_args,
                                                            appearance_metadata, write_appearance_record)
    add_appearance_arguments(parser)
    parser.add_argument('--eval-conditions', type=Path, default=None, help='Optional evaluation-condition JSON')
    args = parser.parse_args()
    os.chdir(REPO)
    if real_robot_block('task policy evaluation'):
        return 75
    output = args.output
    result_file = output / ('preview_result.json' if os.environ.get('HB_PREVIEW_FIRST_FRAME') else 'policy_result.json')
    output.mkdir(parents=True, exist_ok=False)
    levels = [level for level in args.levels.split(',') if level]
    appearance = appearance_from_args(args)
    conditions = None
    if args.eval_conditions is not None:
        from humanoid_newton.rendering.eval_conditions import load_eval_conditions
        from humanoid_newton.rendering.scene_appearance import resolve_appearance
        conditions = load_eval_conditions(args.eval_conditions)
        if conditions.get('appearance'):
            if args.appearance != 'normal':
                raise SystemExit('--appearance and an --eval-conditions appearance are exclusive')
            appearance = resolve_appearance(conditions['appearance']['preset'], conditions['appearance']['config'])
        write(output/'eval_conditions.json', conditions)
    write_appearance_record(output, appearance)
    (output/'action_chunks').mkdir()
    task_config = json.loads(args.task_config.read_text())
    task_id = task_config['id']
    budget_s = float(args.budget_s if args.budget_s is not None else task_config['episode']['max_duration_s'])
    report = dict(policy=args.policy, seed=args.seed, status='initializing', success=None, success_rule=SUCCESS_RULE,
                  task=task_id, task_config=str(args.task_config), levels=levels, budget_s=budget_s,
                  expert_controller_enabled=False,
                  metric_note='Success is the task checker run_reward() (the success block of the task '
                              'configuration), first control period it holds.',
                  native_action_contract='SONIC token64 + measured INSPIRE left6/right6; no expert arm / '
                                         'contact-force / swing controller')
    if conditions is not None:
        report['eval_conditions'] = dict(name=conditions.get('name'), category=conditions.get('category'),
                                         source=conditions['source'],
                                         blocks=sorted(k for k in ('appearance', 'display', 'image') if conditions.get(k)))
    env = policy = cameras = writer = recorder = None
    records, chunks = [], []
    trace = (output/'policy_trace.jsonl').open('x')
    started = time.monotonic()
    state = {'k': -1, 'action': None, 'query': 0, 'chunk_start': 0, 'sent': 0}
    hist = {'token': {}, 'dfx': {}}
    try:
        policy = PolicyClient(output, policy=args.policy, task=task_config['instruction'], device=args.policy_device)

        def forbidden(*a, **k):
            raise RuntimeError('Hybrid motor API forbidden in policy evaluation')
        for name in HYBRID_API:
            if hasattr(RobotManager, name):
                setattr(RobotManager, name, forbidden)
        run = dict(collect_profile(), name='policy_eval', out_dir=str(output/'native'),
                   output_dir=str(output/'native'), sonic_startup_timeout_s=600., frame_fps=FPS, render=False)
        env = with_initial_joints(load_task_class(task_id))(task_config, run)
        env.reset(args.seed, levels)
        robot, scene = env.robot, env.scene
        write(output/'resolved_task_config.json', env.config)
        write(output/'randomization.json', env.episode)
        robot.arm_override = None
        robot.stance_override = None
        robot.swing_clearance = None
        robot.command(mode=0, upper_body=None)
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message, build_command_message

        def send_token(token, enter=False):
            packet = pack_pose_message(dict(token_state=np.asarray(token, np.float32).reshape(1, -1),
                                            frame_index=np.array([state['sent']], np.int64)), topic='pose', version=4)
            state['sent'] += 1
            if enter:
                robot._send(build_command_message(start=True, stop=False, planner=False))
            with robot.lock:
                robot._packet, robot._packet_new = packet, True
        debug = robot.latest_debug()
        if debug is None or np.asarray(debug.get('token_state', [])).size != 64:
            raise RuntimeError('SONIC has no token_state after the reset')
        token0 = np.asarray(debug['token_state'], np.float32).ravel()
        send_token(token0, enter=True)
        live_metadata = appearance_metadata(scene.metadata(), appearance)
        if conditions is not None and conditions.get('display'):
            live_metadata = dict(live_metadata, display_conditions=conditions['display'])
        visible = os.environ.get('CUDA_VISIBLE_DEVICES')
        if args.render_gpu is not None:
            os.environ['CUDA_VISIBLE_DEVICES'] = args.render_gpu
        try:
            cameras = LiveCameraProcess(output/'live_cameras', dict(metadata=live_metadata,
                                        first=dict(body_q=scene.body_q()), steps_per_frame=1))
        finally:
            if visible is None:
                os.environ.pop('CUDA_VISIBLE_DEVICES', None)
            else:
                os.environ['CUDA_VISIBLE_DEVICES'] = visible
        writer = VideoWriter(output/'policy_cameras.mp4', (1280, 480), FPS)
        recorder = EpisodeRecorder(output/'episode', task_id=task_id, config_name='policy_eval', seed=args.seed,
                                   levels=levels)
        recorder.begin(env)
        env._frame_index, env._next_frame_step = -1, 0
        env.stage = 'policy'
        hook = TASK_HOOKS.get(task_id, TaskHook)()
        hook.begin(env)
        report['task_hook'] = type(hook).__name__

        def query(k):
            images = cameras.render_checked(dict(index=k, body_q=scene.body_q()), report,
                                            timeout_s=900. if k == 0 else 300.)
            if conditions is not None and conditions.get('image'):
                from humanoid_newton.rendering.image_conditions import apply_image_conditions
                images = {v: apply_image_conditions(img, conditions['image'], seed=args.seed, frame=k, view=v)
                          for v, img in images.items()}
            combined = np.concatenate([images[v] for v in ('ego_view', 'chest')], axis=1)
            measured, obs = robot.hand_state(), robot.obs
            proprio = state44(obs['body_q'], measured['left'], measured['right'], obs['floating_base_pose'][3:7])
            past = np.zeros((HISTORY_ROWS, 76), np.float32)
            valid = np.zeros(HISTORY_ROWS, np.float32)
            for row, f in enumerate(range(k - HISTORY_ROWS, k)):
                if f in hist['token'] and f in hist['dfx']:
                    past[row] = np.r_[hist['token'][f], hist['dfx'][f]]
                    valid[row] = 1.
            meta, out = policy.predict(frame=k, history_frame=k, current=images, history=images, state=proprio,
                                       past_actions=past, history_valid=valid, seed=args.seed*100000 + k)
            action = np.asarray(out['action'])[:16]
            if action.shape != (16, 76) or not np.isfinite(action).all():
                raise ValueError(f'Unexpected action {action.shape}')
            # rows executed before the next query: the policy server's execution_steps (deploy.yml config), <= 16
            steps = max(1, min(16, int(meta.get('execution_steps') or 16)))
            for _ in range(steps):  # each held observation for its steps / 30 s in the video
                writer.write(combined)
            np.savez_compressed(output/'action_chunks'/f'{k:06d}.npz', action=action, state=proprio, frame=k)
            if k == 0:
                from PIL import Image
                Image.fromarray(combined).save(output/'first_policy_view.png')
            chunks.append(action.copy())
            records.append(dict(frame=k, state=proprio.copy()))
            state.update(action=action, chunk_start=k, query=k + steps)
            trace.write(json.dumps(dict(frame=k, sim_time_s=scene.sim_time_s, policy=meta), default=to_jsonable) + '\n')
            trace.flush()

        def on_frame(frame):
            k = frame['frame_index']
            state['k'] = k
            if k >= 0:
                m = robot.hand_state()
                hist['dfx'][k] = np.r_[m['left'], m['right']].astype(np.float32)
            if k >= 0 and k == state['query']:
                query(k)
        env.on_frame.append(on_frame)
        report['status'] = 'running'
        write(result_file, report)
        # No garbage collection during the policy: a full collection holds the GIL long enough to starve the LowState
        # heartbeat (SONIC stops after 500 ms without it); as b6_policy_eval.py.
        gc.freeze()
        gc.disable()
        period, t0, dropped_at, held = 0, scene.sim_time_s, None, 0
        while True:
            k = max(0, state['k'])
            if state['action'] is not None:
                row = state['action'][min(15, max(0, k - state['chunk_start']))]
                hist['token'][k] = np.asarray(row[:64], np.float32)
                send_token(row[:64])
                robot.set_hands(left=np.clip(row[64:70], 0, 1), right=np.clip(row[70:76], 0, 1))
            else:
                send_token(token0)
            try:
                env.control_period(1)
            except (ExpertFailure, EpisodeTimeout) as error:
                report.update(status='completed', success=False, stop_reason=f'{type(error).__name__}: {error}')
                break
            period += 1
            elapsed = scene.sim_time_s - t0
            if period % 250 == 0:
                print('POLICY_PROGRESS', state['k'], round(elapsed, 2), flush=True)
            if period % CHECK_EVERY == 0:
                hook.before_check(env)
                held = held + 1 if bool(env.run_reward()) else 0
                if held >= hook.hold_checks:
                    report.update(status='completed', success=True, stop_reason='success')
                    break
            if not bool(env.reward.standing()):
                report.update(status='completed', success=False, stop_reason='robot fell')
                break
            dropped = getattr(env, '_dropped', None)
            if dropped is not None and dropped_at is None:
                dropped_at = elapsed
            if dropped_at is not None and elapsed - dropped_at >= DROP_GRACE_S:
                report.update(status='completed', success=False, stop_reason='task object dropped')
                break
            if elapsed >= budget_s:
                report.update(status='completed', success=False, stop_reason=f'budget {budget_s:g} s')
                break
        report['policy_s'] = scene.sim_time_s - t0
    except PreviewStop:
        report.update(status='preview', success=None)
    except BaseException as error:  # noqa: BLE001 - infrastructure errors never become failures
        report.update(status='infrastructure_error', success=None, error=f'{type(error).__name__}: {error}',
                      traceback=traceback.format_exc())
        print(report['traceback'], flush=True)
    finally:
        gc.enable()
        if env is not None and env.scene is not None and report['status'] != 'initializing':
            try:
                if report.get('task_hook'):
                    hook.before_check(env)
                report.update(task_reward=bool(env.run_reward()), task_reward_detail=env.reward.summary(),
                              sim_time_s=env.scene.sim_time_s, notices=env.notices)
            except Exception as error:  # noqa: BLE001
                report['reward_error'] = f'{type(error).__name__}: {error}'
        report.update(wall_s={'total': time.monotonic() - started}, queries=len(chunks))
        write(result_file, report)
        if recorder is not None:
            try:
                recorder.finish(report)
            except Exception as error:  # noqa: BLE001
                recorder.detach()
                report.update(status='infrastructure_error', success=None, finalization_error=str(error))
        for obj in (writer, cameras, env, policy):
            if obj is not None:
                try:
                    obj.close()
                except Exception as error:  # noqa: BLE001
                    report.setdefault('cleanup_errors', []).append(str(error))
        trace.close()
        if chunks:
            np.savez_compressed(output/'policy_arrays.npz', chunks=np.stack(chunks),
                                query_frames=[r['frame'] for r in records], states=np.stack([r['state'] for r in records]))
        write(result_file, report)
        print(json.dumps({k: v for k, v in report.items() if k != 'traceback'}, default=to_jsonable), flush=True)
    return 0 if report['status'] in ('completed', 'preview') else 1


if __name__ == '__main__':
    raise SystemExit(main())
