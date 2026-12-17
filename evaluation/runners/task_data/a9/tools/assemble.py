"""Assemble the screen's passes of one or more a9 collection rounds into one run directory that `hb render` and
`hb export` read: episodes/<seed> as links to the rounds' episode folders, seed.txt, and passes.json (per pass: the
round it came from and its measured values). Nothing is copied or rendered; an existing link is kept.

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/assemble.py --out data/a9/expert_final_run \\
        data/a9_prod_r1/a9/demo_randomized [data/a9_prod_r2/a9/demo_randomized ...] [--limit 100]

Then: bash scripts/hb.sh render --run-dir data/a9/expert_final_run      (the two dataset views of every pass)
      tools/splat_check.py on every episode, tools/replay.sh on a sample
      bash scripts/hb.sh export --run-dir data/a9/expert_final_run --out-dir data/a9/expert_final_lerobot

The rounds must use different seeds (the export numbers the episodes by ascending seed). --limit keeps the first N
passes in the order of the rounds given, then by seed.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import a9_metrics as M  # noqa: E402
import screen  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--out', type=Path, required=True, help='the run directory to assemble')
    parser.add_argument('--limit', type=int, help='at most this many passes')
    args = parser.parse_args()
    config = M._config()
    spheres, radius = M.sole_spheres(REPO/'assets/robots/g1/collision/g1_29dof_with_inspire_official_hand_sole_outline.xml')
    passes = []
    for run in args.runs:
        for episode in M.episodes_of(run):
            if not screen.accepted(episode):
                continue
            m = M.metrics(episode, config, spheres, radius)
            if not any(screen.criteria(m).values()):
                passes.append(dict(seed=int(episode.name), source=str(episode.resolve()), metrics=m))
    if args.limit:
        passes = passes[:args.limit]
    seeds = [p['seed'] for p in passes]
    if len(set(seeds)) != len(seeds):
        raise SystemExit(f'the rounds share seeds: {sorted(s for s in set(seeds) if seeds.count(s) > 1)}')
    (args.out/'episodes').mkdir(parents=True, exist_ok=True)
    for p in passes:
        link = args.out/'episodes'/str(p['seed'])
        if link.is_symlink() or link.exists():
            if link.resolve() != Path(p['source']):
                raise SystemExit(f"{link} exists and is not {p['source']}")
            continue
        link.symlink_to(p['source'], target_is_directory=True)
    (args.out/'seed.txt').write_text(' '.join(str(s) for s in sorted(seeds)) + ' ')
    (args.out/'passes.json').write_text(json.dumps(sorted(passes, key=lambda p: p['seed']), indent=1))
    print(f'{len(passes)} passes linked into {args.out} (seed.txt, passes.json)')


if __name__ == '__main__':
    main()
