"""Replay a published A2 expert through native physics and the measured checker."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq

from humanoid_newton.cli.hb import real_robot_block
from humanoid_newton.collect.recorder import EpisodeRecorder, write_json
from humanoid_newton.env.registry import load_task


def send_action(env, action, frame):
    from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message
    action = np.asarray(action, np.float32)
    if action.shape != (76,) or not np.isfinite(action).all():
        raise ValueError('A2 action must contain 76 finite values')
    packet = pack_pose_message({'token_state': action[None, :64],
                                'frame_index': np.array([frame], np.int64)}, topic='pose', version=4)
    if frame < 5:
        env.robot._send(build_command_message(start=True, stop=False, planner=False))
    with env.robot.lock:
        env.robot._packet, env.robot._packet_new = packet, True
    env.robot.set_hands(left=np.clip(action[64:70], 0, 1), right=np.clip(action[70:76], 0, 1))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, type=Path)
    p.add_argument('--episode', type=int, default=0)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--hands', choices=['commanded', 'measured'], default='commanded')
    args = p.parse_args()
    if real_robot_block('a2-expert-interface-check'):
        raise RuntimeError('Real-robot guard refused simulation startup')
    metadata = next(json.loads(line) for line in (args.dataset/'meta/sim_episodes.jsonl').open()
                    if json.loads(line)['episode_index'] == args.episode)
    hand = ('teleop.inspire_{}_hand_cmd' if args.hands == 'commanded'
            else 'observation.inspire_{}_hand_state')
    columns = ['action.motion_token', hand.format('left'), hand.format('right')]
    parquet = args.dataset/f'data/chunk-{args.episode//1000:03d}/episode_{args.episode:06d}.parquet'
    table = pq.read_table(parquet, columns=columns).to_pydict()
    actions = np.concatenate([np.asarray(table[k], np.float32) for k in columns], axis=1)
    args.output.mkdir(parents=True, exist_ok=False)
    report = dict(mode='expert_command_replay', episode=args.episode, seed=metadata['seed'],
                  levels=metadata['levels'], frame_fps=50, hands=args.hands, actions=len(actions),
                  evaluation_started=False, success=False, invalid=False, periods=0)
    env = load_task('a2_cup_to_tray', dict(output_dir=str(args.output.resolve()),
                    frame_fps=50, settle_s=1., sonic_startup_timeout_s=600.))
    recorder = EpisodeRecorder(args.output/'episode', task_id='a2_cup_to_tray', config_name='expert_replay',
                               seed=metadata['seed'], levels=metadata['levels'])
    started = time.monotonic()
    try:
        env.setup()
        initial = env.reset(metadata['seed'], metadata['levels'])
        write_json(args.output/'reset.json', initial)
        if not np.isclose(env.scene.dt_s*4, .02):
            raise ValueError('Expected 50 Hz control')
        recorder.begin(env)
        env.stage = 'expert_replay'
        report['evaluation_started'] = True
        with (args.output/'checker.jsonl').open('x') as checks:
            for frame, action in enumerate(actions):
                send_action(env, action, frame)
                env.control_period(1)
                report['periods'] += 1
                checks.write(json.dumps(dict(frame=frame, **env.measured_check()))+'\n')
        report['success'] = bool(env.run_reward())
        report['checker'] = env.last_a2_check
        report['reward'] = env.reward.summary()
    except Exception as exc:
        report.update(invalid=True, error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        report['wall_s'] = dict(total=time.monotonic()-started)
        write_json(args.output/'result.json', report)
        try:
            if recorder.frames:
                recorder.finish(report)
        finally:
            recorder.detach()
            env.close()
        print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
