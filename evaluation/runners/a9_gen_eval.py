"""a9 policy evaluation under the generalization suite (a9_generalization.py):
a9_policy_eval.py with its hooks filled for one pipeline seed
(--seed in 250000-250299 picks the case, a9_generalization.PIPELINE; --gen-case CATEGORY/KIND/VARIANT forces one on
another seed, e.g. B/robot_position/0). A plain seed (240000-240099) runs a9_policy_eval.py unchanged, so one queue
with this runner can hold a complete evaluation. Every other argument is a9_policy_eval.py's; policy_result.json gets
``generalization`` (the case and what was applied).

The fixed suite (evaluation/task_suites/run_suite.py --task A9, as A3 / A7 / A1): --case-id <id> (the queue's name,
its last component a case of evaluation/task_suites/a9/cases_20261212.json) checks --seed against the case's scene
seed and the case against this pipeline, and sets a9_policy_eval.py's --inference-seed to the case's suite seed
(42-391). --prepare-inputs builds the generated inputs (floor textures, the scaled bins) and exits: run_suite.py runs
it once before the queue.

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/a9_gen_eval.py --policy <Policy>/<checkpoint> --seed 250000 --output <dir>

Many rollouts: evaluation/eval_queue.py with --runner 'evaluation/runners/a9_gen_eval.py --policy {policy} --seed {seed}
--task-text {task} --output {output}'. Previews of every variant (one policy second each):
evaluation/runners/task_data/a9/tools/generalization/preview.py.

E (cross scene) needs the kosmo_assets environments in use (hf://datasets/humanoid-benchmark/kosmo_assets at the
revision of evaluation/task_suites/a9/kosmo_placements.json: environments/<name>/gaussian.usdz of
a9_generalization.E_SCENES) in $HB_KOSMO_ASSETS_DIR or --kosmo-dir (default: data/kosmo_assets); a capture whose
SHA-256 differs from the placement file's stops the run (download: evaluation/runners/task_data/a9/tools/generalization/fetch_kosmo.py).
C (bin size) derives the scaled bin into cache/scaled_assets (evaluation/runners/task_data/a9/tools/generalization/scaled_bin.py).
"""
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

REPO = Path(__file__).resolve().parents[2]
B6_TOOLS = REPO/'evaluation/runners/task_data/b6/tools/generalization'
A9_TOOLS = REPO/'evaluation/runners/task_data/a9/tools/generalization'
PLAIN_SEEDS = range(240000, 240100)  # a9's plain seeds (eval_plain.sh: the standard 50 extended to 100)


def _pop(argv, flag):
    if flag in argv:
        i = argv.index(flag)
        value = argv[i+1]
        del argv[i:i+2]
        return value
    return None


def _tool(name):
    spec = importlib.util.spec_from_file_location(f'a9_gen_tool_{name}', A9_TOOLS/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def suite_case(case_id, seed):
    """The fixed suite's case (evaluation/task_suites/a9) and its inference seed; checked against this pipeline."""
    sys.path.insert(0, str(REPO))
    from evaluation.task_suites.a9.cases import case_by_id
    from evaluation.task_suites.prepare_runs import inference_seed_for_case
    import a9_generalization as g
    case = case_by_id(case_id.rsplit('/', 1)[-1])
    if seed != case['scene_seed']:
        raise SystemExit(f'a9_gen_eval.py: --seed {seed} is not case {case["case_id"]}\'s scene seed {case["scene_seed"]}')
    if case['category'] != 'ordinary':
        mine = g.suite_case(seed)
        # the table is JSON (lists); the pipeline's params hold tuples: compare both as JSON
        if json.loads(json.dumps([mine['category'], mine['kind'], mine['params']])) != [case['category'], case['kind'], case['variant']]:
            raise SystemExit(f'a9_gen_eval.py: case {case["case_id"]} differs from the pipeline at seed {seed}: {mine}')
    elif seed not in g.PLAIN_SEEDS:
        raise SystemExit(f'a9_gen_eval.py: case {case["case_id"]}: seed {seed} is not one of the plain 50')
    return case, inference_seed_for_case('A9', case['case_id'])


def pick_case(argv):
    import a9_generalization as g
    forced = _pop(argv, '--gen-case')
    case_id = _pop(argv, '--case-id')
    kosmo = _pop(argv, '--kosmo-dir') or os.environ.get(g.KOSMO_DIR_ENV) or str(REPO/'data/kosmo_assets')
    os.environ[g.KOSMO_DIR_ENV] = str(Path(kosmo).resolve())
    seed = int(argv[argv.index('--seed')+1]) if '--seed' in argv else None
    if case_id:
        if forced:
            raise SystemExit('a9_gen_eval.py: --case-id and --gen-case exclude each other')
        suite, inference_seed = suite_case(case_id, seed)
        argv += ['--inference-seed', str(inference_seed)]
        if suite['category'] == 'ordinary':
            return None
        case = g.suite_case(seed)
    elif forced:  # dots for slashes too, so that a queue's {name} (a folder name) can carry the case
        case = g.forced_case(forced.replace('.', '/'), seed)
    elif seed is not None and seed in PLAIN_SEEDS:
        return None  # a plain rollout: a9_policy_eval.py unchanged
    elif seed is None or not g.in_suite(seed):
        raise SystemExit(f'a9_gen_eval.py: --seed must be a pipeline seed {g.SUITE_FIRST}-'
                         f'{g.SUITE_FIRST+g.PIPELINE_SIZE-1} or a plain seed (or give --gen-case CATEGORY/KIND/VARIANT)')
    else:
        case = g.suite_case(seed)
    if case['category'] in g.NOT_WIRED:
        raise SystemExit(f"a9_gen_eval.py: category {case['category']} ({g.describe(case)}) is not wired yet: it "
                         'waits for a decision (a9_generalization.py)')
    return case


def ensure_inputs(case=None):
    """The generated inputs a case needs (all of them without ``case``: --prepare-inputs), built on first use under a
    lock, so parallel rollouts neither build twice nor read a half-written file: the floor textures (cache/,
    git-ignored, b6's tool) and the scaled bins (cache/scaled_assets, scaled_bin.py)."""
    import a9_generalization as g
    import b6_generalization as b6
    lock_path = REPO/'cache/locks/a9_generated_inputs.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if case is None or case['kind'] == 'floor_texture':
            textures = [REPO/b6.FLOOR_TEXTURES[t] for t in (case and [case['params']['texture']] or b6.FLOOR_TEXTURES)]
            if not all(t.is_file() for t in textures):
                spec = importlib.util.spec_from_file_location('gen_tool_textures', B6_TOOLS/'gen_textures.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                module.write_all(REPO/b6.TEXTURE_DIR)
        scales = ([p['scale'] for _, _, p in g.CATEGORY_CASES['C']] if case is None else
                  [g.bin_scale(case)] if g.bin_scale(case) is not None else [])
        if scales:
            built = _tool('scaled_bin').prepare(scales)
            if case is None:
                print('scaled bins', json.dumps(built), flush=True)
    if case is not None and case['kind'] == 'cross_scene':  # the capture must be the pinned one
        scene = g.render_options(case)['scene']
        capture = Path(scene['usd'])
        if not capture.is_file():
            raise SystemExit(f'a9_gen_eval.py: {capture} is missing: download environments/{scene["scene_id"]}/'
                             f'gaussian.usdz of humanoid-benchmark/kosmo_assets@{scene["revision"]} and pass --kosmo-dir')
        digest = hashlib.sha256()
        with open(capture, 'rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                digest.update(block)
        if scene.get('gaussian_sha256') and digest.hexdigest() != scene['gaussian_sha256']:
            raise SystemExit(f'a9_gen_eval.py: {capture} is not the capture of kosmo_assets@{scene["revision"]} '
                             '(SHA-256 differs from kosmo_placements.json)')


def install(case):
    import a9_generalization as g
    import a9_policy_eval as ev
    ensure_inputs(case)
    record = dict(case=case, description=g.describe(case))
    seed = case.get('forced_on_seed') or case['seed']
    image_case = case['kind'] in g.IMAGE_KINDS
    if g.bin_scale(case) is not None:  # C: the scene loader takes the scaled bin (physics and display)
        record['scaled_bin'] = _tool('scaled_bin').install(g.bin_scale(case))

    class Run(ev.Run):
        def configure(self, env):
            record['config'] = g.edit_config(env.config, case)
            self.report['generalization'] = record

        def post_image(self, view, image, k):
            if not image_case:
                return image
            return g.post_image(case, view, np.asarray(image, np.uint8), seed, k)

    ev.Run = Run
    # render stage: the renderer child applies the case's options (a9_gen_cameras.py: b6's floor and camera pitch,
    # and the E kosmo scene swap)
    import rigid_live_cameras
    import a9_gen_cameras
    a9_gen_cameras.LiveCameraProcess.GEN = g.render_options(case)
    rigid_live_cameras.LiveCameraProcess = a9_gen_cameras.LiveCameraProcess
    record['render'] = a9_gen_cameras.LiveCameraProcess.GEN
    print(f'GENERALIZATION {record["description"]}', flush=True)
    return record


def main():
    if '--prepare-inputs' in sys.argv:
        ensure_inputs()
        print('A9 generated inputs ready', flush=True)
        return
    case = pick_case(sys.argv)
    if case is not None:
        install(case)
    import a9_policy_eval as ev
    ev.main()


if __name__ == '__main__':
    main()
