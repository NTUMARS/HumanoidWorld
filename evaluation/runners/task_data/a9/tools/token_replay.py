"""Pure replay of a recorded a9 episode's dataset action: the export -> replay audit of an expert episode.

The dataset's action is the 64-d SONIC motion token and the measured INSPIRE hands of every 30 Hz frame
(configs/collect/lerobot_g1_inspire_v21.json: action.motion_token, observation.inspire_*_hand_state). This tool builds
the task again, resets it with the source episode's seed and levels, puts SONIC into token streaming (ZMQ protocol v4,
the VLA path of evaluation/runners/b6_policy_eval.py --replay-episode) and feeds each 20 ms tick the token and the measured
hands of the source frame it falls in, open loop, with no expert, planner command or streamed reference. The task's
own reward judges the end; the replay is recorded like a smoke (episode/), so the a9 tools and the renderer read it.

An expert episode whose replay passes is driven by its recorded action alone; one whose original passes and whose
replay fails used something the action does not carry, or sits too close to a limit.

    bash evaluation/runners/task_data/a9/tools/replay.sh <source episode dir> [--output DIR] [--repeat N]

Writes <output>/replay_result.json (success, the reward's predicates, the pelvis's and the left ankle's largest
deviation from the source, the lid's timing against the source) and one row in evaluation/runners/task_data/a9/rollouts.md.
"""
import argparse
from datetime import datetime
import gc
import json
import math
from pathlib import Path
import sys

import numpy as np

FPS = 30
SWITCH_TICKS = 25  # 0.5 s of SONIC's own token after the switch to streaming, before the recorded ones (b6_policy_eval)
REPO = Path(__file__).resolve().parents[5]


def source_rows(episode: Path) -> dict:
    frames = [json.loads(line) for line in (episode/'frames.jsonl').open()]
    token = np.array([f['g1_debug']['token_state'] for f in frames], np.float32).reshape(len(frames), -1)
    if token.shape[1] != 64:
        raise SystemExit(f'{episode}: frames carry {token.shape[1]}-d tokens, expected 64')
    hands = np.array([[*f['inspire_state']['left'], *f['inspire_state']['right']] for f in frames], np.float32)
    result = json.loads((episode/'result.json').read_text())
    return dict(token=token, hands=hands, seed=int(result['seed']), levels=list(result.get('levels') or []),
                stage=[f['stage'] for f in frames],
                pelvis=np.array([f['base_pose_world'][:3] for f in frames]),
                lid=np.abs(np.degrees([f['articulation_q']['garbage_bin/physics/cover_hinge'] for f in frames])),
                time=np.array([f['sim_time_s'] for f in frames]), success=bool(result.get('success')))


def replay_once(source: Path, rows: dict, output: Path) -> dict:
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message
    from humanoid_newton.collect import rollouts
    from humanoid_newton.collect.recorder import EpisodeRecorder
    from humanoid_newton.env.registry import load_task
    from humanoid_newton.env.task_env import EpisodeTimeout, ExpertFailure
    task_id = 'a9'
    env = load_task(task_id, dict(name='replay', output_dir=str(output)))
    report = dict(task=task_id, source=str(source), seed=rows['seed'], levels=rows['levels'], rows=len(rows['token']),
                  source_success=rows['success'], output_dir=str(output))
    command = f'evaluation/runners/task_data/a9/tools/replay.sh {source.relative_to(REPO) if source.is_relative_to(REPO) else source}'
    recorder = None
    try:
        env.setup()
        env.reset(rows['seed'], rows['levels'])
        env._lid_open_s, env._lid_peak_deg = 0., 0.  # a9.on_period's evidence, as play_expert starts it
        robot, scene = env.robot, env.scene
        recorder = EpisodeRecorder(output/'episode', task_id=task_id, config_name='replay', seed=rows['seed'],
                                   levels=rows['levels'])
        recorder.begin(env)
        state = dict(k=-1, sent=0)
        token0 = None
        while token0 is None:  # SONIC's own token from its planner state
            message = robot.latest_debug()
            if message is not None and np.asarray(message.get('token_state', [])).size == 64:
                token0 = np.asarray(message['token_state'], np.float32).ravel()
            else:
                env.control_period(1)

        def send_token(token, enter=False):
            packet = pack_pose_message(dict(token_state=np.asarray(token, np.float32).reshape(1, -1),
                                            frame_index=np.array([state['sent']], np.int64)), topic='pose', version=4)
            state['sent'] += 1
            if enter:  # repeated for the first ticks: PUB may drop the very first message
                robot._send(build_command_message(start=True, stop=False, planner=False))
            with robot.lock:  # sent by this period's begin_period; the heartbeat resends it while physics pauses
                robot._packet, robot._packet_new = packet, True

        env.stage = 'replay_switch'
        robot.set_hands(left=np.clip(rows['hands'][0, :6], 0., 1.), right=np.clip(rows['hands'][0, 6:], 0., 1.))
        for i in range(SWITCH_TICKS):
            send_token(token0, enter=i < 5)
            env.control_period(1)
        start_frame = env._frame_index + 1
        report['switch_s'] = float(scene.sim_time_s)

        def on_frame(frame_state):
            state['k'] = frame_state['frame_index'] - start_frame

        env.on_frame.append(on_frame)
        last = len(rows['token']) - 1
        pelvis, lid = [], []
        gc.freeze()
        gc.disable()  # a full collection can starve the LowState heartbeat (b6_policy_eval)
        try:
            while True:
                k = int(np.clip(state['k'], 0, last))
                env.stage = rows['stage'][k]  # the source's stage labels, so the a9 tools read the replay as an episode
                send_token(rows['token'][k])
                hands = np.clip(rows['hands'][k], 0., 1.)
                robot.set_hands(left=hands[:6], right=hands[6:])
                try:
                    env.control_period(1)
                except EpisodeTimeout as stop:
                    report['stop_reason'] = f'timeout: {stop}'
                    break
                except ExpertFailure as stop:
                    report['stop_reason'] = f'failure: {stop}'
                    break
                pelvis.append((state['k'], *robot.pelvis_pose()[0]))
                lid.append((state['k'], abs(math.degrees(scene.joint_q('garbage_bin/physics/cover_hinge')))))
                if state['k'] >= last:
                    report['stop_reason'] = 'recorded rows exhausted'
                    break
        finally:
            gc.enable()
        recorder.detach()
        success = bool(env.run_reward())
        report.update(success=success, reward=env.reward.summary(), score=float(env.get_score()),
                      sim_time_s=float(scene.sim_time_s), notices=list(env.notices))
        # against the source, frame by frame
        pelvis, lid = np.array(pelvis), np.array(lid)
        index = np.clip(pelvis[:, 0].astype(int), 0, last)
        deviation = np.linalg.norm(pelvis[:, 1:3] - rows['pelvis'][index, :2], axis=1)
        opened = lambda values, times: next((float(t) for v, t in zip(values, times) if v >= env.config['success']['lid_open_deg']), None)  # noqa: E731
        report['against_source'] = dict(
            pelvis_xy_max_m=float(deviation.max()), pelvis_xy_end_m=float(deviation[-1]),
            pelvis_xy_at_s=float(rows['time'][index[int(deviation.argmax())]]),
            lid_end_deg=dict(source=float(rows['lid'][-1]), replay=float(lid[-1, 1])),
            lid_open_at_s=dict(source=opened(rows['lid'], rows['time']),
                               replay=opened(lid[:, 1], rows['time'][np.clip(lid[:, 0].astype(int), 0, last)])))
        recorder.finish(dict(success=success, stop_reason=report.get('stop_reason'), notices=report['notices']))
        report['episode_dir'] = str(output/'episode')
        rollouts.append_rollout(task_id, output.name, command, f"{rows['seed']} / {'+'.join(rows['levels']) or 'none'}",
                                f"replay {'success' if success else 'failure'} of {source.parent.name}; "
                                f"{report.get('stop_reason')}; pelvis within {100*deviation.max():.1f} cm of the source",
                                output)
    except BaseException as error:
        report.setdefault('stop_reason', f'error: {type(error).__name__}: {error}')
        raise
    finally:
        env.close()
        output.mkdir(parents=True, exist_ok=True)
        (output/'replay_result.json').write_text(json.dumps(report, indent=1, default=float))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('episode_dir', type=Path, help='the source episode (frames.jsonl, result.json)')
    parser.add_argument('--output', type=Path, help='default: evaluation/runners/task_data/a9/<time>_replay_<source run>')
    args = parser.parse_args()
    from humanoid_newton.cli.hb import EXIT_REAL_ROBOT, real_robot_block
    if real_robot_block('replay'):
        return EXIT_REAL_ROBOT
    source = args.episode_dir.resolve()
    rows = source_rows(source)
    name = source.parent.name if source.name == 'episode' else f'{source.parent.parent.name}_{source.name}'
    output = (args.output or REPO/'evaluation/runners/task_data/a9'/f'{datetime.now():%Y%m%d_%H%M%S}_replay_{name}').resolve()
    if output.exists():
        raise SystemExit(f'output exists, choose a fresh directory: {output}')
    report = replay_once(source, rows, output)
    print(json.dumps({k: report.get(k) for k in ('success', 'score', 'stop_reason', 'sim_time_s', 'against_source')},
                     indent=1, default=float))
    for predicate in report['reward']['predicates']:
        print(predicate['name'], predicate['value'], {k: (round(v, 4) if isinstance(v, float) else v)
                                                      for k, v in predicate['measured'].items()})
    print('output', output)
    return 0 if report['success'] else 1


if __name__ == '__main__':
    sys.exit(main())
