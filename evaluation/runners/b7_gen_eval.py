"""b7 policy evaluation under the generalization suite (b7_generalization.py), for either garment: --garment black runs
b7_policy_eval.py, --garment green b7green_policy_eval.py; their functions wrapped for one pipeline seed (--seed in
701000-701299 picks the case; --gen-case CATEGORY/KIND/VARIANT forces one on another seed, for previews, e.g.
B/robot_start/0). Every other argument is the runner's. The run's protocol gets ``generalization`` (the case and what
was applied).

    PYTHONPATH=src:whole_body_controller:whole_body_controller/external_dependencies/unitree_sdk2_python:evaluation/runners:evaluation \\
      .venv_sim/bin/python evaluation/runners/b7_gen_eval.py --garment black --policy GR00T_N17/b7black_trim_s4000 --seed 701000 --output <dir>
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))


def _pop(argv, flag, default=None):
    if flag in argv:
        i = argv.index(flag)
        value = argv[i+1]
        del argv[i:i+2]
        return value
    return default


def pick_case(argv):
    import b7_generalization as g7
    garment = _pop(argv, '--garment', 'black')
    forced = _pop(argv, '--gen-case')
    seed = int(argv[argv.index('--seed')+1]) if '--seed' in argv else None
    if forced:
        category, kind, variant = forced.split('/')
        variants = []
        for c in g7.PIPELINE:
            if c[0] == category and c[1] == kind and c[2] not in variants:
                variants.append(c[2])
        case = dict(category=category, kind=kind, params=dict(variants[int(variant)]), seed=seed, forced_on_seed=seed)
    else:
        if seed is None or not g7.in_suite(seed):
            raise SystemExit(f'b7_gen_eval.py: --seed must be a pipeline seed {g7.SUITE_FIRST}-'
                             f'{g7.SUITE_FIRST+g7.PIPELINE_SIZE-1} (or give --gen-case CATEGORY/KIND/VARIANT)')
        case = g7.suite_case(seed)
    return garment, case


def install(garment, case):
    if garment == 'green':
        import b7green_policy_eval  # noqa: F401  (rebinds b7_policy_eval to the green set-up)
    elif garment != 'black':
        raise SystemExit('--garment black|green')
    import b7_policy_eval as b7
    import b7_generalization as g7
    import b7_gen_cameras
    import eai_cloth_runtime as ecr
    import eai_clothes_pick_fine_v20 as v20
    import eai_robot_camera_live as erl
    import real_look_live
    record = dict(case=case, description=g7.describe(case), garment=garment)

    # B1: the robot start
    seed_start = b7.seed_start
    b7.seed_start = lambda seed: g7.robot_start(case, seed_start(seed))
    # B2 / A2: the physics scene's layout (the cameras' config gets the same in their child)
    clothes_scene = ecr.clothes_scene

    def scene_(scene):
        out = clothes_scene(scene)
        record['layout'] = g7.edit_layout(out, case)
        return out
    ecr.clothes_scene = scene_
    # C: the garments scaled (physics here, display in the camera child)
    scale = g7.garment_scale(case)
    if scale:
        import b7_gen_garments
        from humanoid_newton.runtime.project_catalog import asset_metadata
        record['garment_scale'] = b7_gen_garments.install(scale, display=False, name=b7.GARMENT)
        measured = asset_metadata(ecr.GARMENT_ASSET)['garment_measurements']['garments']
        mass = {n: float(m['mass_kg'])*(scale**2 if n == b7.GARMENT else 1.) for n, m in measured.items() if 'mass_kg' in m}
        record['garment_mass_kg'] = mass
        cloth_install_options = b7.cloth_install_options

        def options(args):
            return dict(cloth_install_options(args), garment_mass_kg=mass)
        b7.cloth_install_options = options
    # D: the standing arm posture
    arm = g7.arm_offsets_rad(case)
    if arm:
        missing = set(arm) - set(v20.REAL_START_ARMS_RAD)
        if missing:
            raise SystemExit(f'arm offsets for joints outside REAL_START_ARMS_RAD: {sorted(missing)}')
        v20.REAL_START_ARMS_RAD = {k: v + arm.get(k, 0.) for k, v in v20.REAL_START_ARMS_RAD.items()}
        record['start_arms_rad'] = v20.REAL_START_ARMS_RAD
    # render stage
    b7_gen_cameras.RobotCameraProcess.GEN = dict(case=case, render=g7.render_options(case), garment_scale=scale,
                                                  garment_name=b7.GARMENT)
    import json
    import os
    if os.environ.get('HB_B7GEN_REVIEW'):  # previews: JSON {name: [eye, target]} fixed world cameras
        b7_gen_cameras.RobotCameraProcess.GEN['review_views'] = json.loads(os.environ['HB_B7GEN_REVIEW'])
    erl.RobotCameraProcess = b7_gen_cameras.RobotCameraProcess
    record['render'] = b7_gen_cameras.RobotCameraProcess.GEN['render']
    # image: after the dataset look
    view_looks = real_look_live.view_looks
    if case['kind'] in ('lighting', 'colour_cast', 'overexposure', 'noise_blur'):
        seed = case.get('forced_on_seed') or case['seed']

        def looks_():
            looks, info = view_looks()
            counters = {m: 0 for m in looks}

            def wrap(m, look):
                def f(image):
                    out, blur = look(image)
                    k = counters[m]
                    counters[m] += 1
                    return g7.post_image(case, m, out, seed, k), blur
                return f
            return {m: wrap(m, l) for m, l in looks.items()}, dict(info, generalization_image=case['kind'])
        real_look_live.view_looks = looks_
    # the report
    run_episode = b7.run_episode

    def run(args, protocol, expert, cloth_options, output):
        protocol['generalization'] = record
        return run_episode(args, protocol, expert, cloth_options, output)
    b7.run_episode = run
    print(f'GENERALIZATION {garment} {record["description"]}', flush=True)
    return b7


def main():
    garment, case = pick_case(sys.argv)
    b7 = install(garment, case)
    b7.main()


if __name__ == '__main__':
    main()
