"""A1 policy evaluation under the generalization suite (a1_generalization.py): a1_policy_eval.py with its hooks filled
for one pipeline seed (--seed in 260000-260299 picks the case, a1_generalization.PIPELINE; --gen-case
CATEGORY/KIND/VARIANT forces one on another seed, for previews, e.g. B/robot_position/0). A plain seed (230000-230049)
runs a1_policy_eval.py unchanged, so one queue with this runner and the seeds 230000-230049 + 260000-260299 is a
complete evaluation (plain 50 + generalization 300). Every other argument is a1_policy_eval.py's; policy_result.json
gets ``generalization`` (the case and what was applied). Built as b1_gen_eval.py.

The fixed suite (evaluation/task_suites/run_suite.py --task A1, as A3 / A7): --case-id <id> (the queue's name, its last
component a case of evaluation/task_suites/a1/cases_20261212.json) checks --seed against the case's scene seed and the
case against this pipeline, and sets a1_policy_eval.py's --inference-seed to the case's suite seed (42-391).
--kosmo-dir: the kosmo_assets download for E (default $HB_KOSMO_ASSETS_DIR). --prepare-inputs builds the generated
inputs (floor textures, scaled bread visuals) and exits: run_suite.py runs it once before the queue.

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/a1_gen_eval.py --policy ACT/a1_b512_s4000 --seed 260000 --output <dir>

E (cross scene) needs the kosmo_assets environments (hf://datasets/humanoid-benchmark/kosmo_assets at the revision of
evaluation/task_suites/a1/kosmo_placements.json; their gaussian.usdz) and $HB_KOSMO_ASSETS_DIR or --kosmo-dir.
"""
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

REPO = Path(__file__).resolve().parents[2]
B6_TOOLS = REPO/'evaluation/runners/task_data/b6/tools/generalization'
A1_TOOLS = REPO/'evaluation/runners/task_data/a1_bread_microwave/tools/generalization'


def _pop(argv, flag):
    if flag in argv:
        i = argv.index(flag)
        value = argv[i+1]
        del argv[i:i+2]
        return value
    return None


def suite_case(case_id, seed):
    """The fixed suite's case (evaluation/task_suites/a1) and its inference seed; checked against this pipeline."""
    sys.path.insert(0, str(REPO))
    from evaluation.task_suites.a1.cases import case_by_id
    from evaluation.task_suites.prepare_runs import inference_seed_for_case
    import a1_generalization as g
    case = case_by_id(case_id.rsplit('/', 1)[-1])
    if seed != case['scene_seed']:
        raise SystemExit(f'a1_gen_eval.py: --seed {seed} is not case {case["case_id"]}\'s scene seed {case["scene_seed"]}')
    if case['category'] != 'ordinary':
        mine = g.suite_case(seed)
        # the table is JSON (lists); the pipeline's params hold tuples: compare both as JSON
        if json.loads(json.dumps([mine['category'], mine['kind'], mine['params']])) != [case['category'], case['kind'], case['variant']]:
            raise SystemExit(f'a1_gen_eval.py: case {case["case_id"]} differs from the pipeline at seed {seed}: {mine}')
    return case, inference_seed_for_case('A1', case['case_id'])


def pick_case(argv):
    import a1_generalization as g
    forced = _pop(argv, '--gen-case')
    case_id = _pop(argv, '--case-id')
    kosmo = _pop(argv, '--kosmo-dir')
    if kosmo:
        os.environ[g.KOSMO_DIR_ENV] = str(Path(kosmo).resolve())
    seed = int(argv[argv.index('--seed')+1]) if '--seed' in argv else None
    if case_id:
        if forced:
            raise SystemExit('a1_gen_eval.py: --case-id and --gen-case exclude each other')
        case, inference_seed = suite_case(case_id, seed)
        argv += ['--inference-seed', str(inference_seed)]
        if case['category'] == 'ordinary':
            return None
        return g.suite_case(seed)
    if forced:
        return g.forced_case(forced, seed)
    if seed is not None and seed in g.PLAIN_SEEDS:
        return None  # the plain 50: a1_policy_eval.py unchanged (one runner for a complete evaluation)
    if seed is None or not g.in_suite(seed):
        raise SystemExit(f'a1_gen_eval.py: --seed must be a pipeline seed {g.SUITE_FIRST}-'
                         f'{g.SUITE_FIRST+g.PIPELINE_SIZE-1} (or give --gen-case CATEGORY/KIND/VARIANT)')
    return g.suite_case(seed)


def _tool(directory, name):
    spec = importlib.util.spec_from_file_location(f'gen_tool_{name}', directory/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_inputs(case=None):
    """The generated inputs a case needs (all of them without ``case``), built on first use under a lock, so parallel
    rollouts neither build twice nor read a half-written file: the floor textures (cache/, git-ignored, b6's tool) and
    the scaled bread visuals (make_scaled_bread.ensure_visuals; their asset entries are tracked, nothing writes
    assets/index.json)."""
    import a1_generalization as g
    import b6_generalization as b6
    kinds = {case['kind']} if case else {'floor_texture', *g.SCALED_BREAD}
    if 'floor_texture' in kinds:
        lock_path = REPO/'cache/locks/a1_floor_textures.lock'
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with open(lock_path, 'w') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            textures = [REPO/b6.FLOOR_TEXTURES[t] for t in (case and [case['params']['texture']] or b6.FLOOR_TEXTURES)]
            if not all(t.is_file() for t in textures):
                _tool(B6_TOOLS, 'gen_textures').write_all(REPO/b6.TEXTURE_DIR)
    if kinds & set(g.SCALED_BREAD):
        _tool(A1_TOOLS, 'make_scaled_bread').ensure_visuals()


def install(case):
    import a1_generalization as g
    import a1_policy_eval as ev
    ensure_inputs(case)
    record = dict(case=case, description=g.describe(case))
    seed = case.get('forced_on_seed') or case['seed']
    image_case = case['kind'] in ('lighting', 'colour_cast', 'overexposure', 'noise_blur')

    class Run(ev.Run):
        def configure(self, env):
            record['config'] = g.edit_config(env.config, case, self.seed, self.levels)
            self.report['generalization'] = record

        def post_image(self, view, image, k):
            if not image_case:
                return image
            return g.post_image(case, view, np.asarray(image, np.uint8), seed, k)

    ev.Run = Run
    # render stage: the renderer child applies the case's options (a1_gen_cameras.py: b6's light, floor and camera
    # pitch, and the E kosmo scene swap keeping the objects the case names)
    import rigid_live_cameras
    import a1_gen_cameras
    a1_gen_cameras.LiveCameraProcess.GEN = g.render_options(case)
    rigid_live_cameras.LiveCameraProcess = a1_gen_cameras.LiveCameraProcess
    record['render'] = a1_gen_cameras.LiveCameraProcess.GEN
    print(f'GENERALIZATION {record["description"]}', flush=True)
    return record


def main():
    if '--prepare-inputs' in sys.argv:
        ensure_inputs()
        print('A1 generated inputs ready', flush=True)
        return
    case = pick_case(sys.argv)
    if case is not None:
        install(case)
    import a1_policy_eval as ev
    ev.main()


if __name__ == '__main__':
    main()
