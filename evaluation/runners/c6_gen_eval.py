"""c6 policy evaluation under the generalization suite (c6_generalization.py): c6_policy_eval.py with its hooks filled for
one pipeline seed (--seed in 190000-190249 picks the case, c6_generalization.PIPELINE; --gen-case CATEGORY/KIND/VARIANT
forces one on another seed, e.g. B/robot_position/0). A plain seed (180000-180049) runs c6_policy_eval.py unchanged, so
one queue with this runner holds a complete evaluation. Every other argument is c6_policy_eval.py's; policy_result.json
gets ``generalization`` (the case and what was applied).

The fixed suite (evaluation/task_suites/run_suite.py --task C6): --case-id <id> (the queue's name, its last component a
case of evaluation/task_suites/c6/cases_20261215.json) checks --seed against the case's scene seed and the case against
this pipeline, and sets --inference-seed to the case's suite seed (42-341). --prepare-inputs builds the generated inputs
(floor textures, the scaled bottles) and exits: run_suite.py runs it once before the queue.

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      "$HB_PYTHON" evaluation/runners/c6_gen_eval.py --policy <Policy>/<checkpoint> --seed 190000 --output <dir>

Previews of every variant (one policy second each): evaluation/runners/task_data/c6/tools/generalization/preview.py.
"""
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

REPO = Path(__file__).resolve().parents[2]
B6_TOOLS = REPO/'evaluation/runners/task_data/b6/tools/generalization'


def _pop(argv, flag):
    if flag in argv:
        i = argv.index(flag)
        value = argv[i+1]
        del argv[i:i+2]
        return value
    return None


def _tool(folder, name):
    spec = importlib.util.spec_from_file_location(f'c6_gen_tool_{name}', folder/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def suite_case(case_id, seed):
    """The fixed suite's case (evaluation/task_suites/c6) and its inference seed; checked against this pipeline."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from evaluation.task_suites.c6.cases import case_by_id
    from evaluation.task_suites.prepare_runs import inference_seed_for_case
    import c6_generalization as g
    case = case_by_id(case_id.rsplit('/', 1)[-1])
    if seed != case['scene_seed']:
        raise SystemExit(f'c6_gen_eval.py: --seed {seed} is not case {case["case_id"]}\'s scene seed {case["scene_seed"]}')
    if case['category'] != 'ordinary':
        mine = g.suite_case(seed)
        # the table is JSON (lists); the pipeline's params hold tuples: compare both as JSON
        if json.loads(json.dumps([mine['category'], mine['kind'], mine['params']])) != [case['category'], case['kind'], case['variant']]:
            raise SystemExit(f'c6_gen_eval.py: case {case["case_id"]} differs from the pipeline at seed {seed}: {mine}')
    elif seed not in g.PLAIN_SEEDS:
        raise SystemExit(f'c6_gen_eval.py: case {case["case_id"]}: seed {seed} is not one of the plain 50')
    return case, inference_seed_for_case('C6', case['case_id'])


def pick_case(argv):
    import c6_generalization as g
    forced = _pop(argv, '--gen-case')
    case_id = _pop(argv, '--case-id')
    seed = int(argv[argv.index('--seed')+1]) if '--seed' in argv else None
    if case_id:
        if forced:
            raise SystemExit('c6_gen_eval.py: --case-id and --gen-case exclude each other')
        suite, inference_seed = suite_case(case_id, seed)
        argv += ['--inference-seed', str(inference_seed)]
        return None if suite['category'] == 'ordinary' else g.suite_case(seed)
    if forced:  # dots for slashes too, so that a queue's {name} (a folder name) can carry the case
        return g.forced_case(forced.replace('.', '/'), seed)
    if seed is not None and seed in g.PLAIN_SEEDS:
        return None  # a plain rollout: c6_policy_eval.py unchanged
    if seed is None or not g.in_suite(seed):
        raise SystemExit(f'c6_gen_eval.py: --seed must be a pipeline seed {g.SUITE_FIRST}-'
                         f'{g.SUITE_FIRST+g.PIPELINE_SIZE-1} or a plain seed (or give --gen-case CATEGORY/KIND/VARIANT)')
    return g.suite_case(seed)


def ensure_inputs(case=None):
    """The generated inputs a case needs (all of them without ``case``: --prepare-inputs), built on first use under a
    lock, so parallel rollouts neither build twice nor read a half-written file; all git-ignored, under cache/: the floor
    textures (b6's tool), the scaled bottles (assets/scaled_usd.py)."""
    import fcntl
    import b6_generalization as b6
    import c6_generalization as g
    lock_path = REPO/'cache/locks/c6_generated_inputs.lock'
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if case is None or case['kind'] == 'floor_texture':
            textures = [REPO/b6.FLOOR_TEXTURES[t] for t in (case and [case['params']['texture']] or b6.FLOOR_TEXTURES)]
            if not all(t.is_file() for t in textures):
                _tool(B6_TOOLS, 'gen_textures').write_all(REPO/b6.TEXTURE_DIR)
        scales = [p['scale'] for c, _, p in g.CATEGORY_CASES['C'] if case is None or (c, p) == (case['category'], case['params'])]
        if scales:
            from humanoid_newton.assets.scaled_usd import scaled_usd
            from humanoid_newton.runtime.project_catalog import asset_file
            bottle = asset_file('object:project:square_tea_bottle_500ml_001', 'newton_usd')
            built = {s: str(scaled_usd(bottle, s)) for s in scales}
            if case is None:
                print('scaled bottles', json.dumps(built), flush=True)


def install(case):
    import c6_generalization as g
    import c6_policy_eval as ev
    ensure_inputs(case)
    record = dict(case=case, description=g.describe(case))
    seed = case.get('forced_on_seed') or case['seed']
    arm = g.arm_offsets_rad(case)
    image_case = case['kind'] in g.IMAGE_KINDS

    class Run(ev.Run):
        def configure(self, env):
            record['config'] = g.edit_config(env.config, case)
            if arm:
                from humanoid_newton.env.robot import UPPER_BODY
                from humanoid_newton.env.task_env import CONTROL_STEPS
                control_period, settling = env.control_period, []

                def start_upper_body():  # the reset settles as the plain one does, on SONIC's planner arms
                    settling.append(True)

                def settle_then_posture(n=1):
                    control_period(n)
                    if not settling:
                        return
                    settling.clear()  # the reset's own settle has just ended: the standing body plus the offsets
                    names, body = list(env.robot.names), [float(v) for v in env.robot.obs['body_q']]
                    record['standing_upper_body'] = {n: round(body[names.index(n)], 4) for n in UPPER_BODY}
                    for joint, offset in arm.items():
                        body[names.index(joint)] += offset
                    record['start_upper_body'] = {n: round(body[names.index(n)], 4) for n in UPPER_BODY}
                    env.robot.command(mode=0, upper_body=body)  # the reset's facing stays
                    control_period(int(round(g.D_SETTLE_S/(CONTROL_STEPS*env.scene.dt_s))))
                env.start_upper_body, env.control_period = start_upper_body, settle_then_posture
                record['arm_offsets_rad'], record['posture_settle_s'] = arm, g.D_SETTLE_S
            self.report['generalization'] = record

        def post_image(self, view, image, k):
            if not image_case:
                return image
            return g.post_image(case, view, np.asarray(image, np.uint8), seed, k)

    ev.Run = Run
    # render stage: the renderer child applies the case's options (c6_gen_cameras.py)
    import rigid_live_cameras
    import c6_gen_cameras
    c6_gen_cameras.LiveCameraProcess.GEN = g.render_options(case)
    rigid_live_cameras.LiveCameraProcess = c6_gen_cameras.LiveCameraProcess
    record['render'] = c6_gen_cameras.LiveCameraProcess.GEN
    print(f'GENERALIZATION {record["description"]}', flush=True)
    return record


def main():
    if '--prepare-inputs' in sys.argv:
        ensure_inputs()
        print('C6 generated inputs ready', flush=True)
        return
    case = pick_case(sys.argv)
    if case is not None:
        install(case)
    import c6_policy_eval as ev
    ev.main()


if __name__ == '__main__':
    main()
