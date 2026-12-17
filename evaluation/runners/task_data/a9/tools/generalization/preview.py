"""Previews of the a9 generalization suite's variants (evaluation/runners/a9_generalization.py: A, B, C, D, E): each variant
runs once through the real runner (evaluation/runners/a9_gen_eval.py, the shared queue, one policy second), and the first
policy frame (head | chest, as the policy gets it) is kept as a PNG.

    .venv_sim/bin/python evaluation/runners/task_data/a9/tools/generalization/preview.py --out data/eval/a9/generalization_preview \\
        --policy <Policy>/<checkpoint> [--workers 3]          # writes runs.txt, runs the queue (foreground)
    .venv_sim/bin/python evaluation/runners/task_data/a9/tools/generalization/preview.py --out <the same> --collect   # PNGs, index.json

Seeds: A, C, D and E variants are forced on one plain seed (--base-seed, default 240000: the same start in every
picture, so only the condition differs; the unconditioned reference ``plain`` runs too, once); a B variant runs on the
pipeline seed of its own that draws the largest value (the far end of its range is what a layout check has to see).
--extra-scenes NAME ...: placed kosmo environments outside E_SCENES, previewed as E.cross_scene.<NAME>.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

REPO = Path(__file__).resolve().parents[6]
sys.path.insert(0, str(REPO/'evaluation/runners'))
RUNNER = ('evaluation/runners/a9_gen_eval.py --policy {policy} --seed {seed} --gen-case {name} --budget-s 1 '
          '--task-text {task} --output {output}')
PLAIN_RUNNER = 'evaluation/runners/a9_policy_eval.py --policy {policy} --seed {seed} --budget-s 1 --task-text {task} --output {output}'


def plan(base_seed, extra_scenes=()):
    """[(name, seed, case)] of every variant; name: CATEGORY.KIND.VARIANT."""
    import a9_generalization as g
    out = [(f'E.cross_scene.{s}', base_seed, g.forced_case(f'E/cross_scene/{s}', base_seed)) for s in extra_scenes]
    for category in ('A', 'B', 'C', 'D', 'E'):
        for kind, params_list in g.variants(category):
            for i, params in enumerate(params_list):
                seed = base_seed
                if category == 'B':
                    own = [s for s in range(g.SUITE_FIRST, g.SUITE_FIRST + g.PIPELINE_SIZE)
                           if g.PIPELINE[s - g.SUITE_FIRST] == (category, kind, params)]
                    seed = max(own, key=lambda s: g.draw(g.suite_case(s)))
                case = g.forced_case(f'{category}/{kind}/{i}', seed)
                out.append((f'{category}.{kind}.{i}', seed, case))
    return out[len(extra_scenes):] + out[:len(extra_scenes)]


def run(a):
    import a9_generalization as g
    out = a.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    cases = plan(a.base_seed, a.extra_scenes)
    listed = [c for c in cases if not a.only or c[0].startswith(tuple(a.only))]  # --only: a later round of some variants
    (out/'runs.txt').write_text(''.join(f'{a.policy} {seed} {name}\n' for name, seed, _ in listed))
    (out/'runs_plain.txt').write_text(f'{a.policy} {a.base_seed} plain\n')
    (out/'plan.json').write_text(json.dumps([dict(name=n, seed=s, case=c, drawn=g.draw(c), description=g.describe(c))
                                             for n, s, c in cases], indent=1))
    env = dict(os.environ, PYTHONPATH='src:evaluation', HB_SONIC_STARTUP_TIMEOUT_S='600')
    python = str(REPO/'.venv_sim/bin/python')
    task = subprocess.run([python, '-c', "from humanoid_newton.env.registry import load_task_config; "
                           "print(load_task_config('a9')['instruction'])"], cwd=REPO, env=dict(env, PYTHONPATH='src'),
                          capture_output=True, text=True, check=True).stdout.strip()
    for runs, runner in (('runs_plain.txt', PLAIN_RUNNER), ('runs.txt', RUNNER)):
        if runs == 'runs_plain.txt' and (out/'plain/policy_result.json').exists():
            continue  # the reference exists already (a later round of some variants)
        code = subprocess.run([python, 'evaluation/eval_queue.py', '--out', str(out), '--runs', str(out/runs),
                               '--workers', str(a.workers), '--wait-empty-mb', '0', '--stagger-s', str(a.stagger_s),
                               '--runner', runner, '--task', task], cwd=REPO, env=env).returncode
        print(f'queue {runs}: exit {code}', flush=True)
    print('PREVIEW_DONE', flush=True)


def collect(a):
    import cv2
    out = a.out.resolve()
    cases = json.loads((out/'plan.json').read_text())
    index = []
    (out/'frames').mkdir(exist_ok=True)
    for entry in [dict(name='plain', seed=a.base_seed, description='plain (training randomization only)')] + cases:
        folder = out/entry['name']
        item = dict(entry, ok=False)
        result = folder/'policy_result.json'
        if result.exists():
            r = json.loads(result.read_text())
            item.update(error=r.get('error'), grey_frames=r.get('grey_frames'), robot_start=r.get('robot_start'),
                        randomization=r.get('randomization'), applied=(r.get('generalization') or {}).get('config'),
                        render=(r.get('generalization') or {}).get('render'), notices=r.get('notices'),
                        start_standing=r.get('start_standing'))
            video = cv2.VideoCapture(str(folder/'policy_cameras.mp4'))
            ok, frame = video.read()
            video.release()
            if ok and not r.get('error'):
                cv2.imwrite(str(out/'frames'/f"{entry['name']}.png"), frame)
                item['ok'] = True
                item['frame'] = f"frames/{entry['name']}.png"
        else:
            item['error'] = 'no result' + (' (failed mark)' if (out/f"{entry['name']}.failed").exists() else '')
        index.append(item)
    (out/'index.json').write_text(json.dumps(index, indent=1))
    for item in index:
        print(('ok ' if item['ok'] else 'BAD'), item['name'], item['seed'], item.get('error') or '',
              'grey' if item.get('grey_frames') else '')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--policy', help='a registered <Policy>/<checkpoint> (needed to run; not for --collect)')
    p.add_argument('--base-seed', type=int, default=240000)
    p.add_argument('--workers', type=int, default=3)
    p.add_argument('--stagger-s', type=float, default=25.)
    p.add_argument('--only', nargs='*', default=[], help='run only the variants whose name starts with one of these')
    p.add_argument('--extra-scenes', nargs='*', default=[], help='placed kosmo environments outside E_SCENES')
    p.add_argument('--collect', action='store_true')
    args = p.parse_args()
    if not args.collect and not args.policy:
        p.error('--policy is needed to run the previews')
    (collect if args.collect else run)(args)
