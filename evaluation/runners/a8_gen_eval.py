"""a8 policy evaluation under the generalization suite (a8_generalization.py): a8_policy_eval.py with its hooks filled
for one pipeline seed (--seed in 920000-920299 picks the case, a8_generalization.PIPELINE; --gen-case
CATEGORY/KIND/VARIANT forces one on another seed, for previews and the short test, e.g. B/microwave_position/0). A plain
seed (910000-910049) runs a8_policy_eval.py unchanged, so one queue with this runner and the seeds 910000-910049 +
920000-920299 is a complete evaluation (plain 50 + generalization 300). Every other argument is a8_policy_eval.py's;
policy_result.json gets ``generalization`` (the case and what was applied).

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/a8_gen_eval.py --policy ACT/a8_s120 --seed 920000 --output <dir>

Many rollouts: evaluation/eval_queue.py with --runner 'evaluation/runners/a8_gen_eval.py --policy {policy} --seed {seed}
--task-text {task} --output {output}' and the seeds 910000-910049 920000-920299 (docs/a8_evaluation.md). E (cross
scene) needs the a8 E backgrounds built from the Kosmo captures (evaluation/runners/task_data/a8/tools/generalization/kosmo_build_a8.py
-> cache/kosmo_a8, or A8_KOSMO_DIR) with the placements in placements_kosmo_a8.json next to it.
Short test (10 rollouts per item): a8_generalization.quick_runs() (--list-quick prints it),
--gen-case <CATEGORY/KIND/VARIANT> on 10 seeds each, E as E/cross_scene/quick0..quick9 (QUICK_E_SCENES).
"""
import importlib.util
import json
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


def pick_case(argv):
    import a8_generalization as g
    forced = _pop(argv, '--gen-case')
    seed = int(argv[argv.index('--seed')+1]) if '--seed' in argv else None
    if forced:
        return g.forced_case(forced, seed)
    if seed is not None and g.is_plain(seed):
        return None  # the plain 50: a8_policy_eval.py unchanged (one runner for a complete evaluation)
    if seed is None or not g.in_suite(seed):
        raise SystemExit(f'a8_gen_eval.py: --seed must be a plain seed {g.PLAIN_FIRST}-{g.PLAIN_FIRST+g.PLAIN_SIZE-1} '
                         f'or a pipeline seed {g.SUITE_FIRST}-{g.SUITE_FIRST+g.PIPELINE_SIZE-1} '
                         '(or give --gen-case CATEGORY/KIND/VARIANT)')
    return g.suite_case(seed)


def _tool(directory, name):
    spec = importlib.util.spec_from_file_location(f'gen_tool_{name}', directory/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_inputs(case):
    """The generated inputs a case needs, built on first use: the floor textures (cache/, git-ignored, b6's tool)."""
    import b6_generalization as b6
    if case['kind'] == 'floor_texture' and not (REPO/b6.FLOOR_TEXTURES[case['params']['texture']]).is_file():
        _tool(B6_TOOLS, 'gen_textures').write_all(REPO/b6.TEXTURE_DIR)


def install(case):
    import a8_generalization as g
    import a8_policy_eval as ev
    ensure_inputs(case)
    record = dict(case=case, description=g.describe(case))
    seed = case.get('forced_on_seed') or case['seed']
    arm = g.arm_offsets_rad(case)
    image_case = case['kind'] in ('lighting', 'colour_cast', 'overexposure', 'noise_blur')

    class Run(ev.Run):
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
                env.start_upper_body = start_upper_body  # a8.reset settles in it (and stands still 5 frames)
                record['arm_offsets_rad'] = arm
            self.report['generalization'] = record

        def post_image(self, view, image, k):
            if not image_case:
                return image
            return g.post_image(case, view, np.asarray(image, np.uint8), seed, k)

    ev.Run = Run
    # render stage: the renderer child applies the case's options (a8_gen_cameras.py: b6's light / floor / camera
    # pitch, b1's cross-scene swap keeping the microwave, and a8's visual-only table for E)
    import rigid_live_cameras
    import a8_gen_cameras
    a8_gen_cameras.LiveCameraProcess.GEN = g.render_options(case)
    rigid_live_cameras.LiveCameraProcess = a8_gen_cameras.LiveCameraProcess
    record['render'] = a8_gen_cameras.LiveCameraProcess.GEN
    print(f'GENERALIZATION {record["description"]}', flush=True)
    return record


def main():
    if '--list-quick' in sys.argv:  # the short test's rollouts: name seed [--gen-case SPEC]
        import a8_generalization as g
        for name, seed, spec in g.quick_runs():
            print(name, seed, *(['--gen-case', spec] if spec else []))
        return
    case = pick_case(sys.argv)
    if case is not None:
        install(case)
    import a8_policy_eval as ev
    ev.main()


if __name__ == '__main__':
    main()
