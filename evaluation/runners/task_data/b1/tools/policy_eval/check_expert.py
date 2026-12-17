"""Check paired, untrimmed B1 v2 exports against the rollout loader and task. CPU only, no policy or simulation."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[6]
sys.path[:0] = [str(ROOT/'src'), str(ROOT/'evaluation/runners')]
import b1_policy_eval as runner
from humanoid_newton.env.registry import load_task_config
from humanoid_newton.env.seed import resolve_episode
from humanoid_newton.tasks.b1 import b1

REVISIONS = {30: 'b58f0434c93935446e54f756c72cbe0161e632be', 50: '8a63e2207b9ba1cfc4360c2b10ff0436dcaed5c4'}


def download(root, hz):
    from huggingface_hub import snapshot_download
    snapshot_download(f'humanoid-benchmark/b1-riceball-microwave-expert-v2-{hz}hz', repo_type='dataset',
                      revision=REVISIONS[hz], local_dir=root, allow_patterns=['meta/*', 'data/**/*.parquet',
                                                                             'sim/**/*.parquet'])


def inspect_episode(task, args, index):
    args.replay_episode = index
    ep = runner.load_replay(args)
    actual = resolve_episode(task.config, ep['seed'], ['L1', 'L3'])
    runner.check_replay_layout(ep, actual['values'])
    sim = ep['sim']
    # Use the task's geometry on recorded states. Contact, balance and desk motion require a physical replay.
    local = task.rice_local(sim['rice_pose_world'][-1, :3])
    for tick in range(len(ep['token50'])):
        token, hands = runner.replay_action(ep, tick, 50, 'command50')
        if not np.array_equal(token, ep['token50'][tick]) or not np.array_equal(hands, ep['commands'][tick]):
            raise ValueError(f'Command mismatch on episode {index}, tick {tick}')
        token, hands = runner.replay_action(ep, tick, 30, 'measured30')
        k = int(ep['frame_at_tick'][tick])
        if not np.array_equal(token, ep['token30'][k]) or not np.array_equal(hands, np.clip(ep['hands'][k], 0., 1.)):
            raise ValueError(f'Training action mismatch on episode {index}, tick {tick}')
    return dict(episode=index, seed=ep['seed'], frames=len(ep['token30']), ticks=len(ep['token50']),
                final_in_cavity=bool(task.in_cavity(local)),
                final_door_closed=bool(abs(sim['door_deg'][-1]) <= task.config['success']['closed_deg']))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset30', required=True, type=Path)
    p.add_argument('--dataset50', required=True, type=Path)
    p.add_argument('--download', action='store_true', help='fetch the pinned exports without videos into fresh folders')
    p.add_argument('--output', required=True, type=Path)
    args = p.parse_args()
    if args.download:
        for hz, root in ((30, args.dataset30), (50, args.dataset50)):
            if root.exists() and any(root.iterdir()):
                p.error(f'Use an empty directory for download: {root}')
            download(root, hz)
    task = object.__new__(b1)
    task.config = load_task_config('b1')
    results = [inspect_episode(task, args, i) for i in range(200)]
    summary = dict(check='expert input and state geometry only', episodes=len(results),
                   distinct_seeds=len({x['seed'] for x in results}), frames=sum(x['frames'] for x in results),
                   ticks=sum(x['ticks'] for x in results), in_cavity=sum(x['final_in_cavity'] for x in results),
                   door_closed=sum(x['final_door_closed'] for x in results))
    print(json.dumps(summary))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(summary=summary, episodes=results), indent=2)+'\n', encoding='utf-8')
    if any(summary[k] != 200 for k in ('distinct_seeds', 'in_cavity', 'door_closed')):
        raise SystemExit('Unexpected B1 expert layout or end geometry; see output')


if __name__ == '__main__':
    main()
