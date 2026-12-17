"""Closed-loop evaluation of policies trained on the cropped-v2 H2 + Sharpa datasets (a18 pour, a17 bottle cap).

Added beside h2_sharpa_policy_eval.py, which stays unchanged and still evaluates every checkpoint trained
on the untrimmed data. This runner imports it and keeps its tasks, layouts (fixed / random seeds 1000 + i / train),
success checks, execution (30 Hz rows on PD, 16-row chunks, live head + chest renders), budgets and outputs. It changes
only what the trim changes:

1. When each arm gets the expert's feed-forward. h2_sharpa_policy_eval switches it on at the median time the expert's
   skill server took the arm over on the untrimmed clock (pour right 4.23 s; bottle cap left 9.22 s, right 15.10 s).
   The trim removed waiting before those takeovers, so here the medians on the trimmed clock are read from the cropped
   dataset's meta/trim.json (summary.engage): pour right 3.75 s; bottle cap left 3.77 s, right 9.43 s.
2. ``--policy expert --mode replay`` replays the cropped dataset's rows (executor parity of the trimmed data).
3. ``--model groot|psi0|fastwam --checkpoint DIR``: a local checkpoint folder trained on the cropped data, served with
   that model's adapter (GR00T: its dataset_meta/modality.json cameras; Psi0: its run_config.json cameras; FastWAM:
   h2_policy_adapters/fastwam.py, head + chest, in data/hb_models/stacks/FastWAM/.venv).

Every other option is h2_sharpa_policy_eval's (``--mode``, ``--episodes``, ``--start``, ``--gpu``, ``--out``,
``--budget-s``, ``--no-demo``, ``--exec-rows``, ``--adapter-option``; ``--engage-s`` still overrides the pour value).

    .venv_sim/bin/python evaluation/runners/h2_sharpa_cropped_eval.py --task bottle --policy expert --mode replay \\
        --episodes 5 --gpu 0 --out data/eval/h2_unscrew_bottle_cap/H2Expert/a17_cropped_v2_replay/<run>
    .venv_sim/bin/python evaluation/runners/h2_sharpa_cropped_eval.py --task pour --model groot \\
        --checkpoint data/hb_models/groot/a18-pour-water/cropped-v2/step-004000 --mode random --episodes 10 \\
        --gpu 1 --out data/eval/h2_pour_water/H2GR00T_N17/a18_cropped_v2_s4000/<run>

It also takes the cropped-v3 idle trim of the HF roots (h2_sharpa_trim_idle.py: no still stretch
over 3 frames, SONIC's 3 s initialization cut; ``--dataset <dir>``); result labels follow the dataset's trim version.

Handoff: docs/h2_cropped_data_handoff.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h2_sharpa_policy_eval as ev  # noqa: E402
import h2_sharpa_trim as T  # noqa: E402

CROPPED = {'pour': T.TASKS['pour'], 'bottle': T.TASKS['bottle']}
MODELS = ('groot', 'psi0', 'fastwam', 'ode_mlp', 'flash')  # ode_mlp / flash = evaluation/baselines checkpoints


VERSIONS = (T.VERSION, 'cropped-v3', 'cropped-v4')  # v3: idle trim (h2_sharpa_trim_idle.py); v4: A29 3-frame trim (h2_sharpa_trim_a29.py)


def load_manifest(dataset: Path) -> dict:
    manifest = json.loads((dataset / 'meta/trim.json').read_text())
    if manifest.get('version') not in VERSIONS:
        raise SystemExit(f'{dataset}: trim version {manifest.get("version")}, expected one of {VERSIONS}')
    return manifest


class CroppedReplay(ev.ExpertReplay):
    """The recorded action.body_target + action.hands rows of a cropped training episode (frame 0 = time 0, 30 Hz)."""
    root: Path = None

    def __init__(self, data: Path):
        super().__init__(data)
        self.info = dict(load_s=0., checkpoint=str(self.root))

    def start(self, index: int):
        import pyarrow.parquet as pq
        info = json.loads((self.root / 'meta/info.json').read_text())
        path = self.root / info['data_path'].format(episode_index=index, episode_chunk=index // info['chunks_size'])
        table = pq.read_table(path, columns=['action.body_target', 'action.hands']).to_pydict()
        self.rows = np.concatenate([np.asarray(table['action.body_target'], np.float32),
                                    np.asarray(table['action.hands'], np.float32)], 1)
        self.cursor = 0


def install(task: str, dataset: Path, manifest: dict, model: str | None, checkpoint: Path | None, label: str | None):
    """Patch h2_sharpa_policy_eval for the cropped data (module state only; its file is not touched)."""
    engage = {side: v['trimmed_median_s'] for side, v in manifest['summary']['engage'].items()}
    if task == 'bottle':
        ev.TASKS['bottle']['engage'] = tuple((side, engage[side]) for side in ('left', 'right'))
    CroppedReplay.root = dataset
    ev.ExpertReplay = CroppedReplay
    short = CROPPED[task]['short']
    tag = manifest['version'].replace('-', '_')  # cropped_v2 / cropped_v3
    original = ev.policy_spec

    def policy_spec(name: str, task_name: str, baseline_checkpoint: Path | None = None) -> dict:
        # baseline_checkpoint: ev.main's --checkpoint (FM-DiT / DP / ACT only); this runner's own --checkpoint is
        # consumed by main() below, so it reaches here as None unless a baseline is named.
        if name == 'expert':
            spec = original(name, task_name)
            return dict(spec, checkpoint=f'{short}_{tag}_replay', path=dataset)
        if name == 'fastwam_cropped':
            stack = ev.STACKS / 'FastWAM'
            return dict(label='H2FastWAM', checkpoint=label or f'{short}_{tag}_{checkpoint.name}',
                        python=stack / '.venv/bin/python', adapter=ev.ADAPTERS / 'fastwam.py', path=checkpoint,
                        views=('head', 'chest'),
                        config=dict(repo=str(stack), models=str(stack / 'models'), prompt=ev.TASKS[task_name]['prompt']))
        if name in ('ode_mlp_cropped', 'flash_cropped'):
            # evaluation/baselines ODE-MLP / FLASH checkpoint (model.pt + config.json, contract h2_sharpa) through
            # h2_sharpa_policy_eval's baseline path (adapter h2_policy_adapters/baseline.py, with the history).
            spec = original(name[:-len('_cropped')], task_name, checkpoint)
            step = spec['checkpoint'].rsplit('_s', 1)[-1]
            return dict(spec, checkpoint=label or f'{short}_{tag}_s{step}')
        if name in ('groot_cropped', 'psi0_cropped'):
            base = name.split('_')[0]
            spec = original(base, task_name)
            ckpt = label or f'{short}_{tag}_{checkpoint.name}'
            spec.update(path=checkpoint, checkpoint=ckpt)
            if base == 'groot':
                spec['views'] = ev.checkpoint_views(checkpoint)
            else:
                run_config = checkpoint / 'run_config.json'
                if run_config.exists():
                    keys = json.loads(run_config.read_text())['data']['transform']['repack']['image_keys']
                    spec['views'] = tuple(k.rsplit('.', 1)[1] for k in keys)
                spec['config'] = dict(spec['config'], run_dir=str(ev.HB_MODELS / f'psi0_run/{ckpt}'))
            return spec
        return original(name, task_name, baseline_checkpoint)

    ev.policy_spec = policy_spec
    ev.POLICY_NAMES = tuple(ev.POLICY_NAMES) + ('groot_cropped', 'psi0_cropped', 'fastwam_cropped', 'ode_mlp_cropped',
                                               'flash_cropped')
    return engage


def main():
    p = argparse.ArgumentParser(add_help=False, allow_abbrev=False)  # `--mode` must not match `--model`
    p.add_argument('--task', choices=tuple(CROPPED), default='pour')
    p.add_argument('--dataset', type=Path, help="the cropped dataset (default: the task's lerobot_cropped_v2)")
    p.add_argument('--model', choices=MODELS, help='a checkpoint trained on the cropped data (with --checkpoint)')
    p.add_argument('--checkpoint', type=Path, help='its local folder')
    p.add_argument('--label', help='checkpoint label in run.json / the result paths (default: <a17|a18>_cropped_v2_<folder>)')
    p.add_argument('-h', '--help', action='store_true')
    known, rest = p.parse_known_args()
    if known.help:
        print(__doc__)
        sys.argv = [sys.argv[0], '--help']
        ev.main()
        return
    dataset = Path(known.dataset or CROPPED[known.task]['output']).resolve()
    manifest = load_manifest(dataset)
    if (known.model is None) != (known.checkpoint is None):
        raise SystemExit('--model and --checkpoint go together')
    if known.model and any(a == '--policy' or a.startswith('--policy=') for a in rest):
        raise SystemExit('--model replaces --policy')
    checkpoint = known.checkpoint.expanduser().resolve() if known.checkpoint else None
    engage = install(known.task, dataset, manifest, known.model, checkpoint, known.label)
    argv = ['--task', known.task] + rest
    if known.model:
        argv += ['--policy', f'{known.model}_cropped']
    if known.task == 'pour' and not any(a == '--engage-s' or a.startswith('--engage-s=') for a in rest):
        argv += ['--engage-s', str(engage['right'])]
    out = next((Path(rest[i + 1]) for i, a in enumerate(rest[:-1]) if a == '--out'), None)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / 'cropped_eval.json').write_text(json.dumps(dict(
            runner='evaluation/runners/h2_sharpa_cropped_eval.py', dataset=str(dataset),
            dataset_hf=f"{manifest['target_dataset']}", source_dataset=f"{manifest['source_dataset']}@{manifest['source_revision']}",
            trim_version=manifest['version'], engage_s=engage,
            untrimmed_engage_s={k: v['evaluator_source_constant_s'] for k, v in manifest['summary']['engage'].items()},
            model=known.model, checkpoint=str(checkpoint) if checkpoint else None, argv=argv), indent=1) + '\n')
    print(f'[cropped-eval] {known.task}: dataset {dataset.name}, arm feed-forward from {engage} s '
          f'(untrimmed evaluator: { {k: v["evaluator_source_constant_s"] for k, v in manifest["summary"]["engage"].items()} })',
          flush=True)
    sys.argv = [sys.argv[0]] + argv
    ev.main()


if __name__ == '__main__':
    main()
