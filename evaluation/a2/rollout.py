"""A2 native evaluation through the common policy server and 50 Hz action API."""
import argparse
from collections import deque
from contextlib import ExitStack
import gc
from importlib.metadata import version
import json
import os
from pathlib import Path
import queue
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'src'), str(ROOT/'evaluation'), str(ROOT/'evaluation')]
from humanoid_newton.cli.hb import real_robot_block
from humanoid_newton.collect.recorder import EpisodeRecorder, write_json
from humanoid_newton.env.task_env import ExpertFailure
from humanoid_newton.tasks.a2_cup_to_tray import a2_cup_to_tray
from evaluation.a2.protocol import pick
from evaluation.a2.conditions import prepare, posture_draw, joint_limits_ok, robot_room_clearance
from policy_client import PolicyClient, state44
from evaluation.live_cameras import LiveCameraProcess
from .live_cameras import A2Cameras


def _close_cameras(cameras):
    """Check the native renderer's actual exit and any shutdown error from its worker."""
    with ExitStack() as stack:
        stack.callback(cameras.frames.close)
        stack.callback(cameras.results.close)
        cameras.close()
        # LiveCameraProcess may terminate a timed-out worker without joining it.
        worker = cameras.process
        worker.join(timeout=5)
        if worker.exitcode is None:
            raise TimeoutError('A2 camera worker did not shut down')
        stack.callback(worker.close)
        if worker.exitcode != 0:
            raise RuntimeError(f'A2 camera worker exited with code {worker.exitcode}')
        # The worker catches Python exceptions, puts the traceback on the result
        # queue and exits with code zero. The synchronous caller has no outstanding frames.
        try:
            kind, _, detail = cameras.results.get_nowait()
        except queue.Empty:
            return
        raise RuntimeError(f'Unexpected A2 camera response during shutdown ({kind}): {detail}')


def main():
    try:
        _run()
    finally:
        # Drop cyclic native resources after the rollout locals have gone out
        # of scope and before the interpreter starts unloading extension modules.
        gc.collect()


def _run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--case', default='plain000')
    p.add_argument('--protocol-version', choices=['e10_v1', 'unique350_v2'], default='e10_v1')
    p.add_argument('--policy', default='ACT/a2_reference50')
    p.add_argument('--task-text')
    p.add_argument('--budget-s', type=float, default=60.)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--policy-python', type=Path)
    p.add_argument('--expert-dataset', type=Path, help='Expert socket diagnostic; never an ACT result')
    p.add_argument('--expert-episode', type=int, default=0)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--preflight-only', action='store_true')
    args = p.parse_args()
    if real_robot_block('a2-evaluation'):
        raise RuntimeError('Real-robot guard refused simulation startup')
    if args.budget_s <= 0:
        p.error('--budget-s must be positive')
    preview = bool(os.environ.get('HB_PREVIEW_FIRST_FRAME')) and not args.preflight_only
    render_only = preview or args.preflight_only
    case = pick(args.case, args.protocol_version)
    if args.expert_dataset:
        if case['category'] != 'plain':
            p.error('Expert socket diagnostics use the source collection scene')
        source = next(json.loads(line) for line in (args.expert_dataset/'meta/sim_episodes.jsonl').open()
                      if json.loads(line)['episode_index'] == args.expert_episode)
        case = dict(case, id=f'expert{args.expert_episode:03d}', layout_seed=source['seed'], paired_plain=None)
    config, run = prepare(case)
    config['episode']['max_duration_s'] = args.budget_s + .1
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    run.update(output_dir=str(out), frame_fps=50, settle_s=1., sonic_startup_timeout_s=600.)
    report = dict(task='a2_cup_to_tray', case=case, protocol_version=args.protocol_version,
                  frame_fps=50, replan_frames=16, budget_s=args.budget_s,
                  evaluation_started=False, success=False, invalid=False, periods=0, queries=0,
                  mode='scene_preflight' if args.preflight_only else 'ACT_closed_loop',
                  renderer={name:version(name) for name in ['ovrtx','ovstage','isaaclab-ov']})
    if args.expert_dataset:
        report.update(mode='expert_socket_diagnostic', expert_episode=args.expert_episode)
    if preview:
        report.update(mode='preview', success=None)
    if not report['renderer']['ovrtx'].startswith('0.5.1.'):
        raise ValueError('A2 evaluation requires main OVRTX 0.5.1 renderer')
    started = time.monotonic()
    env = a2_cup_to_tray(config, run)
    try:
        with ExitStack() as stack:
            # RobotManager.stop owns the SDK channels. A second Close would
            # delete an already released native writer at the end of the run.
            stack.callback(env.close)
            policy = None
            if not render_only:
                from evaluation.a2.replay import send_action
                from humanoid_newton.rendering.episode_render import VideoWriter
                sockets = ROOT/'cache/a2_sockets'
                sockets.mkdir(parents=True, exist_ok=True)
                server_dir = Path(tempfile.mkdtemp(prefix=f'{os.getpid()}-', dir=sockets))
                from policy_client import resolve_policy
                cfg = resolve_policy(args.policy)
                if args.checkpoint:
                    cfg['checkpoint_path'] = str(args.checkpoint.resolve())
                if args.policy_python:
                    cfg['python'] = str(args.policy_python.absolute())
                if args.expert_dataset:
                    cfg.update(name='A2ExpertReplay/source', policy_name='A2ExpertReplay',
                               folder=str(ROOT/'evaluation/policy/A2ExpertReplay'), config=dict(episode=args.expert_episode),
                               checkpoint_path=str(args.expert_dataset.resolve()))
                policy = PolicyClient(server_dir, policy=args.policy, policy_config=cfg,
                                      task=args.task_text or config['instruction'])
                stack.callback(policy.close)
                report['policy_server'] = dict(directory=str(server_dir), report=policy.report)
            env.setup()
            if case['category'] == 'D':
                draws = []
                for attempt in range(case['parameters']['max_draws']):
                    pose = posture_draw(case['parameters']['draw_seed'], attempt)
                    if not joint_limits_ok(env, pose):
                        draws.append(dict(attempt=attempt, accepted=False, reason='joint_limits'))
                        continue
                    env.run['a2_initial_upper'] = pose
                    env.reset(case.get('rollout_seed', case['layout_seed']), ['L1','L3'])
                    ok, evidence = robot_room_clearance(env)
                    draws.append(dict(attempt=attempt, accepted=ok, evidence=evidence, pose=pose))
                    if ok:
                        break
                else:
                    raise RuntimeError('No collision-free D posture after the declared deterministic draw limit')
                report['posture_draws'] = draws
            else:
                env.reset(case.get('rollout_seed', case['layout_seed']), ['L1','L3'])
            write_json(out/'initialization.json', dict(episode=env.episode, run=run,
                                                      first_frame=env.frame_state()))
            recorder = EpisodeRecorder(out/'episode', task_id=env.id, config_name='policy_evaluation',
                                       seed=case['layout_seed'], levels=['L1','L3'])
            stack.callback(recorder.detach)
            recorder.begin(env)
            # Source collection used LUTs for both 640x480 D455 views.
            metadata = dict(env.scene.metadata(), task_id=env.id)
            cameras = LiveCameraProcess(out/'cameras', dict(metadata=metadata, first=dict(body_q=env.scene.body_q()),
                                        steps_per_frame=1, colour_look_views=('ego_view','chest'), case=case),
                                        camera_class=A2Cameras, hybrid=False)
            stack.callback(_close_cameras, cameras)
            from PIL import Image
            video = None
            if not render_only:
                video = VideoWriter(out/'policy_inputs.mp4', (1280,480), 50)
                stack.callback(video.close)
                (out/'query_inputs').mkdir()
            history = deque(maxlen=40)
            query_trace = stack.enter_context((out/'queries.jsonl').open('x'))
            check_trace = stack.enter_context((out/'checker.jsonl').open('x'))
            action_trace = stack.enter_context((out/'actions.jsonl').open('x'))
            chunk = None
            native_failure = None
            budget = 1 if render_only else (int(policy.report['action_rows']) if args.expert_dataset else round(args.budget_s*50))
            for frame in range(budget):
                if frame % 16 == 0:
                    images = cameras.render(dict(index=frame, body_q=env.scene.body_q()))
                    if preview and not {'ego_view', 'chest'} <= images.keys():
                        raise RuntimeError('A2 preview requires both camera views')
                    for view,rgb in images.items():
                        if rgb.shape != (480,640,3) or np.mean(np.ptp(rgb,axis=-1)<3) > .99:
                            raise RuntimeError(f'{view}: invalid or gray policy image')
                        if np.all(rgb == 91,axis=-1).mean() > .5:
                            raise RuntimeError(f'{view}: missing Gaussian background')
                        if frame == 0:
                            prefix = 'preview' if preview else 'initial'
                            Image.fromarray(rgb).save(out/f'{prefix}_{view}.png')
                    if preview:
                        # PolicyClient writes to its socket directory. Publish the validated
                        # camera pair in the queue work directory before any policy action.
                        report['stop_reason'] = 'preview complete'
                        return
                    if args.preflight_only:
                        report['preflight_passed'] = True
                        break
                    hands = env.robot.hand_state()
                    state = state44(env.robot.obs['body_q'],hands['left'],hands['right'],env.robot.pelvis_pose()[1])
                    past = np.zeros((40,76),np.float32)
                    valid = np.zeros(40,np.float32)
                    if history:
                        past[-len(history):] = history
                        valid[-len(history):] = 1.
                    meta, reply = policy.predict(frame=frame, history_frame=frame, current=images, history=images,
                        state=state, past_actions=past, history_valid=valid, seed=case['policy_seed']*100000+frame)
                    chunk = reply['action']
                    if (min(meta.get('action_rows', 0), meta.get('execution_steps', 0), chunk.shape[0]) < 16
                            or chunk.shape[1:] != (76,) or not np.isfinite(chunk).all()):
                        raise ValueError('ACT must return at least 16 finite rows of action76')
                    query_trace.write(json.dumps(dict(frame=frame, physics_step=env.scene.physics_step,
                        seed=case['policy_seed']*100000+frame, state=state.tolist(), reply=meta))+'\n')
                    query_trace.flush()
                    np.savez_compressed(out/'query_inputs'/f'{frame:06d}.npz', state=state,
                                        ego_view=images['ego_view'], chest=images['chest'], action=chunk)
                    image = np.concatenate([images['ego_view'],images['chest']],axis=1)
                    report['queries'] += 1
                video.write(image)
                action = chunk[frame%16]
                command_step=env.scene.physics_step
                send_action(env, action, frame)
                try:
                    env.control_period(1)
                except ExpertFailure as exc:
                    # Native fall/episode guards run after the physics period.
                    # Preserve that terminal action and its measured evidence.
                    native_failure = str(exc)
                report.update(evaluation_started=True, periods=frame+1)
                hands = env.robot.hand_state()
                history.append(np.r_[action[:64],hands['left'],hands['right']])
                check = env.measured_check()
                action_trace.write(json.dumps(dict(frame=frame, physics_step=command_step,
                                                   action=action.tolist()))+'\n')
                check_trace.write(json.dumps(dict(frame=frame, **check))+'\n')
                if (frame+1) % 16 == 0:
                    action_trace.flush()
                    check_trace.flush()
                if native_failure or check['success']:
                    break
            if not args.preflight_only:
                report['success'] = bool(env.run_reward()) and native_failure is None
                report['checker'] = env.last_a2_check
            report['stop_reason'] = ('preflight complete' if args.preflight_only else native_failure
                                     or ('native task success' if report['success'] else 'budget elapsed'))
            if video is not None:
                report['policy_input_video'] = dict(path='policy_inputs.mp4', frames=video.frames,
                    fps=50, images_held_between_16_frame_queries=True)
            if recorder.frames:
                recorder.finish(report)
    except ExpertFailure as exc:
        report.update(stop_reason=str(exc), success=None if preview else False, invalid=not report['evaluation_started'])
    except Exception as exc:
        report.update(invalid=True, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['wall_s'] = dict(total=time.monotonic()-started)
        write_json(out/('preview_result.json' if preview else 'result.json'), report)
        print(json.dumps(report),flush=True)


if __name__ == '__main__':
    import faulthandler
    faulthandler.enable()
    os.environ.setdefault('PYTHONFAULTHANDLER', '1')
    main()
