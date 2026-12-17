"""b6 policy evaluation under the generalization suite (b6_generalization.py): b6_policy_eval.py unchanged, its
functions wrapped for one pipeline seed (--seed in 190000-190299 picks the case, b6_generalization.PIPELINE; --gen-case
INDEX forces CASES[INDEX] on another seed, for previews). Same arguments as b6_policy_eval.py; the run's report gets ``generalization`` (the case, what was
applied) and the conditions act as b6_generalization.py describes.

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/b6_gen_eval.py --protocol v5_ready_start --task-config <v5 b6.yaml> \\
      --policy FLASH/b6v6_b512_s14000 --seed 190000 --output <dir>
"""
import importlib.util
from pathlib import Path
import sys

import numpy as np

import b6_generalization as gen
import b6_policy_eval as ev


def pick_case(argv):
    seed = forced = None
    for i, a in enumerate(argv):
        if a == '--seed':
            seed = int(argv[i+1])
        if a == '--gen-case':
            forced = int(argv[i+1])
    if forced is not None:
        if not 0 <= forced < len(gen.CASES):
            raise SystemExit(f'b6_gen_eval.py: --gen-case must be a CASES index 0-{len(gen.CASES)-1}')
        i = argv.index('--gen-case')
        del argv[i:i+2]
        case = gen.case_by_index(forced, seed)
        case['forced_on_seed'] = seed
        return case
    if seed is None or not gen.in_suite(seed):
        raise SystemExit(f'b6_gen_eval.py: --seed must be a pipeline seed {gen.SUITE_FIRST}-'
                         f'{gen.SUITE_FIRST+gen.PIPELINE_SIZE-1} (or give --gen-case INDEX)')
    return gen.suite_case(seed)


def set_levels(argv, case):
    levels = 'L1 L3'
    if '--levels' in argv:
        i = argv.index('--levels')
        levels = argv[i+1]
        del argv[i:i+2]
    argv += ['--levels', ' '.join(gen.levels_for(case, levels.split()))]


TOOLS = Path(__file__).resolve().parent/'task_data/b6/tools/generalization'


def _tool(name):
    spec = importlib.util.spec_from_file_location(f'b6_gen_{name}', TOOLS/f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_inputs(case):
    """Build the generated inputs a case needs on first use: the floor textures (cache/, git-ignored) and the scaled
    barrels (assets/objects/project/chip_barrel_scan_{tall150,wide130}, registered in assets/index.json)."""
    repo = Path(ev.REPO)
    if case['kind'] == 'floor_texture' and not (repo/gen.FLOOR_TEXTURES[case['params']['texture']]).is_file():
        _tool('gen_textures').write_all(repo/gen.TEXTURE_DIR)
    if case['kind'] in gen.SCALED_BARRELS:
        _tool('make_scaled_barrels').main(repo)


def install(case):
    ensure_inputs(case)
    record = dict(case=case, description=gen.describe(case))

    # config: layout conditions after the runner's own layout flags
    apply_layout_args = ev.apply_layout_args

    def layout(config, args, report):
        apply_layout_args(config, args, report)
        record['config'] = gen.apply_config(config, case, report)
        offset = gen.bin_offset(case)
        if offset is not None:
            config['layout'].setdefault('position_offsets', []).append(
                dict(kind='articulated', name='garbage_bin', translation_m=offset))
            record['bin_offset_m'] = offset
        report['generalization'] = record
    ev.apply_layout_args = layout

    # B2: scene_offsets.offset_named_positions learns kind 'articulated' (the scene's one articulated object)
    from humanoid_newton.runtime import task_scene_layout
    offset_named_positions = task_scene_layout.offset_named_positions

    def offsets(scene, entries):
        own = [e for e in entries if e.get('kind') == 'articulated']
        result = offset_named_positions(scene, [e for e in entries if e.get('kind') != 'articulated'])
        for e in own:
            item = result.get('articulated')
            if not item or item.get('name') != e['name']:
                raise ValueError(f"no articulated scene object {e['name']}")
            item['position_m'] = [a + b for a, b in zip(item['position_m'], e['translation_m'])]
        return result
    task_scene_layout.offset_named_positions = offsets

    # D1: offsets on the ready-start arm goal
    arm = gen.arm_offsets_rad(case)
    if arm:
        ready_start = ev.ready_start

        def ready(env):
            names = list(env.robot.names)
            original = env._real_arm_body

            def goal(q, which):
                g = np.asarray(original(q, which), float).copy()
                for joint, d in arm.items():
                    g[names.index(joint)] += d
                return g
            env._real_arm_body = goal
            try:
                out = ready_start(env)
            finally:
                env._real_arm_body = original
            record['ready_start'] = out
            return out
        ev.ready_start = ready

    # render stage: the renderer child applies the case's options
    import rigid_live_cameras
    import b6_gen_cameras
    b6_gen_cameras.LiveCameraProcess.GEN = gen.render_options(case)
    rigid_live_cameras.LiveCameraProcess = b6_gen_cameras.LiveCameraProcess
    record['render'] = b6_gen_cameras.LiveCameraProcess.GEN

    # image: after the dataset look, per view and frame
    view_looks = ev.view_looks

    def looks(mode):
        out, info = view_looks(mode)
        if out is None or case['kind'] not in ('lighting', 'colour_cast', 'overexposure', 'noise_blur'):
            return out, info
        from humanoid_newton.rendering.episode_render import to_uint8
        frames = {v: 0 for v in out}
        seed = case.get('forced_on_seed') or case['seed']  # the suite's first 60 seeds: SUITE_FIRST + index, as before

        def wrap(view, look):
            def f(image):
                k = frames[view]
                frames[view] += 1
                return gen.post_image(case, view, to_uint8(look(image)), seed, k).astype(np.float32)
            return f
        info = dict(info, generalization_image=case['kind'])
        return {v: wrap(v, l) for v, l in out.items()}, info
    ev.view_looks = looks
    print(f'GENERALIZATION {record["description"]}', flush=True)
    return record


def main():
    case = pick_case(sys.argv)
    set_levels(sys.argv, case)
    install(case)
    ev.main()


if __name__ == '__main__':
    main()
