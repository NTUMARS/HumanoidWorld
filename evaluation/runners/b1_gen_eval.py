"""b1 policy evaluation under the generalization suite (b1_generalization.py): b1_policy_eval.py with its hooks filled
for one pipeline seed (--seed in 210000-210299 picks the case, b1_generalization.PIPELINE; --gen-case
CATEGORY/KIND/VARIANT forces one on another seed, for previews, e.g. B/robot_position/0). A plain seed (200000-200049)
runs b1_policy_eval.py unchanged, so one queue with this runner and the seeds 200000-200049 + 210000-210299 is a complete
evaluation (plain 50 + generalization 300). Every other argument is b1_policy_eval.py's; policy_result.json gets
``generalization`` (the case and what was applied).

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/b1_gen_eval.py --policy GR00T_N17/b1v2_b512_s4000 --seed 210000 --output <dir>

Many rollouts: evaluation/eval_queue.py with --runner 'evaluation/runners/b1_gen_eval.py --policy {policy} --seed {seed}
--task-text {task} --output {output}' and the seeds 210000-210299. E uses the pinned kosmo_assets captures
under HB_KOSMO_ASSETS_DIR (evaluation/runners/task_data/b1/tools/policy_eval/README.md).
"""
import importlib.util
import os
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

REPO = Path(__file__).resolve().parents[2]
B6_TOOLS = REPO/'evaluation/runners/task_data/b6/tools/generalization'
B1_TOOLS = REPO/'evaluation/runners/task_data/b1/tools/generalization'


def _pop(argv, flag):
    if flag in argv:
        i = argv.index(flag)
        value = argv[i+1]
        del argv[i:i+2]
        return value
    return None


def fixed_case(case_id, seed):
    """Reject stale case tables and bind inference to the full-suite position, even for single cases."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from evaluation.task_suites.b1.cases import case_by_id
    from evaluation.task_suites.prepare_runs import inference_seed_for_case
    import b1_generalization as g

    name = case_id.rsplit('/', 1)[-1]
    row = case_by_id(name)
    if seed != row['scene_seed']:
        raise SystemExit(f'B1 case {name} requires seed {row["scene_seed"]}, got {seed}')
    case = None if seed in PLAIN_SEEDS else g.suite_case(seed)
    actual = [case['category'], case['kind'], case['params']] if case else ['ordinary', 'normal', {}]
    if json.loads(json.dumps(actual)) != [row['category'], row['kind'], row['variant']]:
        raise SystemExit(f'B1 case {name} differs from the live pipeline at {seed}')
    return case, inference_seed_for_case('B1', name)


def pick_case(argv):
    import b1_generalization as g
    forced = _pop(argv, '--gen-case')
    case_id = _pop(argv, '--case-id')
    kosmo = _pop(argv, '--kosmo-dir')
    if kosmo:
        os.environ[g.KOSMO_DIR_ENV] = str(Path(kosmo).resolve())
    if case_id is not None:
        if forced is not None or any(x.split('=')[0] in ('--replay-episode', '--inference-seed') for x in argv):
            raise SystemExit('--case-id owns the B1 variant and inference seed and cannot be used for expert replay')
        seed = int(argv[argv.index('--seed')+1]) if '--seed' in argv else None
        case, inference = fixed_case(case_id, seed)
        argv.extend(['--inference-seed', str(inference)])
        return case
    if any(x.split('=')[0] == '--replay-episode' for x in argv):
        if forced is not None:
            raise SystemExit('An expert episode must use its recorded layout, without --gen-case')
        return None
    seed = int(argv[argv.index('--seed')+1]) if '--seed' in argv else None
    if forced:
        return g.forced_case(forced, seed)
    if seed is not None and seed in PLAIN_SEEDS:
        return None  # the plain 50: b1_policy_eval.py unchanged (one runner for a complete evaluation)
    if seed is None or not g.in_suite(seed):
        raise SystemExit(f'b1_gen_eval.py: --seed must be a pipeline seed {g.SUITE_FIRST}-'
                         f'{g.SUITE_FIRST+g.PIPELINE_SIZE-1} (or give --gen-case CATEGORY/KIND/VARIANT)')
    return g.suite_case(seed)


def _tool(directory, name):
    spec = importlib.util.spec_from_file_location(f'gen_tool_{name}', directory/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_inputs(case):
    """The generated inputs a case needs, built on first use: the floor textures (cache/, git-ignored, b6's tool) and
    the scaled rice balls (assets/objects/project/rice_roll_scan_big_1101_002_{tall150,wide130}, registered in
    assets/index.json)."""
    import b1_generalization as g
    import b6_generalization as b6
    if case['kind'] == 'floor_texture' and not (REPO/b6.FLOOR_TEXTURES[case['params']['texture']]).is_file():
        _tool(B6_TOOLS, 'gen_textures').write_all(REPO/b6.TEXTURE_DIR)
    if case['kind'] in g.SCALED_RICE:
        _tool(B1_TOOLS, 'make_scaled_rice').main()


def install(case):
    import b1_generalization as g
    import b1_policy_eval as ev
    ensure_inputs(case)
    record = dict(case=case, description=g.describe(case))
    seed = case.get('forced_on_seed') or case['seed']
    arm = g.arm_offsets_rad(case)
    image_case = case['kind'] in ('lighting', 'colour_cast', 'overexposure', 'noise_blur')

    class Run(ev.Run):
        def configure(self, env):
            record['config'] = g.edit_config(env.config, case)
            if arm:
                names = list(NEUTRAL_NAMES)
                neutral = env.start_upper_body

                def start_upper_body():
                    actual = [n.rsplit('/', 1)[-1] for n in list(env.robot.names)[:len(names)]]
                    if actual != names:
                        raise RuntimeError(f'robot joint order differs from NEUTRAL_NAMES: {actual}')
                    body = list(neutral())
                    for joint, offset in arm.items():
                        body[names.index(joint)] += offset
                    record['start_upper_body'] = [round(v, 4) for v in body]
                    return body
                env.start_upper_body = start_upper_body
                record['arm_offsets_rad'] = arm
            self.report['generalization'] = record

        def post_image(self, view, image, k):
            if not image_case:
                return image
            return g.post_image(case, view, np.asarray(image, np.uint8), seed, k)

    ev.Run = Run
    # render stage: the renderer child applies the case's options (b1_gen_cameras.py)
    import rigid_live_cameras
    import b1_gen_cameras
    b1_gen_cameras.LiveCameraProcess.GEN = g.render_options(case)
    rigid_live_cameras.LiveCameraProcess = b1_gen_cameras.LiveCameraProcess
    record['render'] = b1_gen_cameras.LiveCameraProcess.GEN
    print(f'GENERALIZATION {record["description"]}', flush=True)
    return record


# The 29 body joints in MJCF order (the order of tasks/b1.py NEUTRAL_BODY and start_upper_body).
NEUTRAL_NAMES = tuple(f'{s}_{j}_joint' for s in ('left', 'right')
                      for j in ('hip_pitch', 'hip_roll', 'hip_yaw', 'knee', 'ankle_pitch', 'ankle_roll')) + (
    'waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint') + tuple(
    f'{s}_{j}_joint' for s in ('left', 'right')
    for j in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw'))


PLAIN_SEEDS = range(200000, 200050)  # the standard pipeline's plain 50 of task b1 (evaluation/README.md)


def main():
    if sys.argv[1:] == ['--prepare-inputs']:
        import b1_generalization as g
        _tool(B1_TOOLS, 'make_scaled_rice').main()
        for _, kind, params in g.PIPELINE:
            if kind == 'floor_texture':
                ensure_inputs(dict(kind=kind, params=params))
        print('B1 generated inputs ready', flush=True)
        return
    case = pick_case(sys.argv)
    if case is not None:
        install(case)
    import b1_policy_eval as ev
    ev.main()


if __name__ == '__main__':
    main()
