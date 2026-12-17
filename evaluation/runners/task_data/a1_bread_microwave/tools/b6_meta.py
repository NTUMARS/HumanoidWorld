"""Add b6-pedal-bin's extra meta files to an untrimmed A1 LeRobot export, before the three-factor stall trim.

A1 is exported as b6 is. b6-pedal-bin v7 carries, besides what `hb export` writes:
  meta/stats.json         the dataset-wide statistics (LeRobot's aggregate of episodes_stats.jsonl: min, max, mean,
                          std, count per feature); the trim's export.py recomputes it for the kept rows when present;
  meta/cutpoints.jsonl    per episode: seed, source episode, source frames (the trim adds its stall_trim_3factor record
                          and retained_frames);
  meta/validation.json    the exporter's checks (the trim adds its section);
  meta/review.jsonl       per episode: seed, the automatic screen's result (screen_a1.py), review fields.
README.md (the dataset card) comes after the trim and the review.

usage: python b6_meta.py <untrimmed dataset> <screen.json> [--run <collect run dir>]
The run dir defaults to the dataset's script_config; it is read for the source episode path of each seed."""
import argparse
import json
from pathlib import Path

import numpy as np


def jl(path):
    return [json.loads(x) for x in Path(path).read_text(encoding='utf-8').splitlines() if x.strip()]


def wjl(path, rows):
    Path(path).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')


def aggregate(stats_rows):
    """LeRobot v2.1 aggregate_stats: count-weighted mean, pooled variance, overall min / max."""
    out = {}
    for key in stats_rows[0]['stats']:
        rows = [r['stats'][key] for r in stats_rows]
        count = np.array([np.asarray(r['count'], float).reshape(-1)[0] for r in rows])
        mins = np.stack([np.asarray(r['min'], float) for r in rows])
        maxs = np.stack([np.asarray(r['max'], float) for r in rows])
        means = np.stack([np.asarray(r['mean'], float) for r in rows])
        stds = np.stack([np.asarray(r['std'], float) for r in rows])
        w = (count/count.sum()).reshape((-1,) + (1,)*(means.ndim - 1))
        mean = (w*means).sum(0)
        var = (w*(stds**2 + (means - mean)**2)).sum(0)
        out[key] = dict(min=mins.min(0).tolist(), max=maxs.max(0).tolist(), mean=mean.tolist(),
                        std=np.sqrt(var).tolist(), count=[int(count.sum())])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('dataset', type=Path)
    parser.add_argument('screen', type=Path)
    args = parser.parse_args()
    meta = args.dataset/'meta'
    info = json.loads((meta/'info.json').read_text(encoding='utf-8'))
    episodes = jl(meta/'episodes.jsonl')
    sim = {r['episode_index']: r for r in jl(meta/'sim_episodes.jsonl')}
    screen = json.loads(args.screen.read_text(encoding='utf-8'))
    screen = {str(r['seed']): r for r in (screen if isinstance(screen, list) else screen.get('episodes', screen.values()))}
    stats = aggregate(jl(meta/'episodes_stats.jsonl'))
    (meta/'stats.json').write_text(json.dumps(stats, indent=4), encoding='utf-8')
    cut, review = [], []
    for e in episodes:
        i = e['episode_index']
        s = sim.get(i, {})
        seed = str(s.get('seed'))
        cut.append(dict(episode_index=i, seed=seed, source_episode=s.get('source_episode'),
                        source_frames=e['length'], retained_frames=e['length']))
        row = screen.get(seed, {})
        review.append(dict(episode_index=i, seed=seed, screen_passed=row.get('passed'),
                           screen=row.get('checks', row.get('screen')), owner_viewed=False))
    wjl(meta/'cutpoints.jsonl', cut)
    wjl(meta/'review.jsonl', review)
    lengths = [e['length'] for e in episodes]
    validation = dict(status='pass' if sum(lengths) == info['total_frames'] else 'fail',
                      episodes=len(episodes), frames=int(sum(lengths)), total_frames=info['total_frames'],
                      screen='evaluation/runners/task_data/a1_bread_microwave/tools/screen_a1.py: every episode passed' if all(
                          r['screen_passed'] for r in review) else 'some episodes did not pass the screen',
                      per_episode=[dict(episode_index=e['episode_index'], seed=str(sim.get(e['episode_index'], {})
                                                                                    .get('seed')), frames=e['length'])
                                   for e in episodes])
    (meta/'validation.json').write_text(json.dumps(validation, indent=2), encoding='utf-8')
    print(f'[b6_meta] {meta}: stats.json, cutpoints.jsonl, review.jsonl, validation.json for {len(episodes)} episodes')


if __name__ == '__main__':
    main()
