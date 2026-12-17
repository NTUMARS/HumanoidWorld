"""a30 policy evaluation under the generalization suite (a30_generalization.py): a30_policy_eval.py with its hooks
filled for one pipeline seed (--seed in 240000-240299 picks the case, a30_generalization.PIPELINE; --gen-case
CATEGORY/KIND/VARIANT forces one on another seed, for previews, e.g. B/stand_position/0). A plain seed (230000-230049)
runs a30_policy_eval.py unchanged, so one queue with this runner and the seeds 230000-230049 + 240000-240299 is a
complete evaluation (plain 50 + generalization 300). Every other argument is a30_policy_eval.py's; policy_result.json
gets ``generalization`` (the case and what was applied).

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/a30_gen_eval.py --policy ACT/<checkpoint> --seed 240000 --output <dir>

Many rollouts: evaluation/eval_queue.py with --runner 'evaluation/runners/a30_gen_eval.py --policy {policy} --seed {seed}
--task-text {task} --output {output}' and the seeds 230000-230049 240000-240299 (docs/a30_evaluation.md). E (cross
scene) needs the Kosmo scenes built for a30 (A30_KOSMO_DIR, evaluation/runners/task_data/a30/tools/generalization/kosmo_scenes.py).
Short test (10 rollouts per sub-kind): --gen-case <CATEGORY/KIND/VARIANT> on 10 seeds, E as
E/cross_scene/quick0..quick9 (a30_generalization.QUICK_E_SCENES).
"""
import importlib.util
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

REPO = Path(__file__).resolve().parents[2]
B6_TOOLS = REPO/'evaluation/runners/task_data/b6/tools/generalization'
A30_TOOLS = REPO/'evaluation/runners/task_data/a30/tools/generalization'


def _pop(argv, flag):
    if flag in argv:
        i = argv.index(flag)
        value = argv[i+1]
        del argv[i:i+2]
        return value
    return None


def pick_case(argv):
    import a30_generalization as g
    forced = _pop(argv, '--gen-case')
    seed = int(argv[argv.index('--seed')+1]) if '--seed' in argv else None
    if forced:
        return g.forced_case(forced, seed)
    if seed is not None and g.is_plain(seed):
        return None  # the plain 50: a30_policy_eval.py unchanged (one runner for a complete evaluation)
    if seed is None or not g.in_suite(seed):
        raise SystemExit(f'a30_gen_eval.py: --seed must be a plain seed {g.PLAIN_FIRST}-{g.PLAIN_FIRST+g.PLAIN_SIZE-1} '
                         f'or a pipeline seed {g.SUITE_FIRST}-{g.SUITE_FIRST+g.PIPELINE_SIZE-1} '
                         '(or give --gen-case CATEGORY/KIND/VARIANT)')
    return g.suite_case(seed)


def _tool(directory, name):
    spec = importlib.util.spec_from_file_location(f'gen_tool_{name}', directory/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_inputs(case):
    """The generated inputs a case needs, built on first use: the floor textures (cache/, git-ignored, b6's tool) and
    the scaled stands (assets/objects/project/umbrella_stand_ceramic_001_{tall120,narrow085}, registered in
    assets/index.json)."""
    import a30_generalization as g
    import b6_generalization as b6
    if case['kind'] == 'floor_texture' and not (REPO/b6.FLOOR_TEXTURES[case['params']['texture']]).is_file():
        _tool(B6_TOOLS, 'gen_textures').write_all(REPO/b6.TEXTURE_DIR)
    if case['kind'] in g.SCALED_STANDS:
        _tool(A30_TOOLS, 'make_scaled_stands').main()


def install(case):
    import a30_generalization as g
    import a30_policy_eval as ev
    ensure_inputs(case)
    record = dict(case=case, description=g.describe(case))
    seed = case.get('forced_on_seed') or case['seed']
    arm = g.arm_offsets_rad(case)
    image_case = case['kind'] in ('lighting', 'colour_cast', 'overexposure', 'noise_blur')

    class Run(ev.Run):
        use_dataset_start = not arm  # D: the initial arm posture is the condition (reset's start, offsets added)

        def configure(self, env):
            record['config'] = g.edit_config(env.config, case)
            if arm:
                from humanoid_newton.env.robot import UPPER_BODY
                neutral = env.start_upper_body
                unknown = sorted(set(arm) - set(UPPER_BODY))
                if unknown:
                    raise RuntimeError(f'arm offsets name joints outside UPPER_BODY: {unknown}')

                def start_upper_body():
                    body = np.array(neutral(), float)
                    for joint, offset in arm.items():
                        body[UPPER_BODY.index(joint)] += offset
                    record['start_upper_body'] = [round(float(v), 4) for v in body]
                    return body
                env.start_upper_body = start_upper_body  # a30.reset settles in it, the umbrella follows the wrist
                record['arm_offsets_rad'] = arm
            self.report['generalization'] = record

        def post_image(self, view, image, k):
            if not image_case:
                return image
            return g.post_image(case, view, np.asarray(image, np.uint8), seed, k)

    ev.Run = Run
    # render stage: the renderer child applies the case's options (b1_gen_cameras.py: b6's light / floor / camera
    # pitch, and the cross-scene swap keeping the objects the case names)
    import rigid_live_cameras
    import b1_gen_cameras
    b1_gen_cameras.LiveCameraProcess.GEN = g.render_options(case)
    rigid_live_cameras.LiveCameraProcess = b1_gen_cameras.LiveCameraProcess
    record['render'] = b1_gen_cameras.LiveCameraProcess.GEN
    print(f'GENERALIZATION {record["description"]}', flush=True)
    return record


def main():
    case = pick_case(sys.argv)
    if case is not None:
        install(case)
    import a30_policy_eval as ev
    ev.main()


if __name__ == '__main__':
    main()
