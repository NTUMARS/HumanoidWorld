"""Record the code and inputs used for a suite, independent of machine paths."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import subprocess

from .training_render import ASSET_HASH_FILE, PROFILE_FILE

ROOT = Path(__file__).resolve().parents[2]


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def distribution_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def source_commit():
    archive = ROOT / '.evaluation-source-commit'
    if archive.is_file():
        return archive.read_text(encoding='utf-8').strip()
    try:
        result = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT,
                                capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return result.stdout.strip()


A1_SOURCES = ('evaluation/runners/a1_policy_eval.py', 'evaluation/runners/a1_gen_eval.py', 'evaluation/runners/a1_generalization.py',
              'evaluation/runners/a1_gen_cameras.py', 'evaluation/runners/b6_generalization.py', 'evaluation/runners/b6_gen_cameras.py',
              'evaluation/runners/rigid_live_cameras.py', 'configs/tasks/a1_bread_microwave.yaml',
              'src/humanoid_newton/tasks/a1_bread_microwave.py',
              'evaluation/runners/task_data/a1_bread_microwave/tools/generalization/make_scaled_bread.py')


def _policy_checkpoint(name):
    """Digest the evaluated weights with the same algorithm used by workers."""
    from .checkpoint_files import checkpoint_sha256
    from policy_client import resolve_policy
    return checkpoint_sha256(resolve_policy(name)['checkpoint_path'])


C6_SOURCES = ('evaluation/runners/c6_policy_eval.py', 'evaluation/runners/c6_gen_eval.py', 'evaluation/runners/c6_generalization.py',
              'evaluation/runners/c6_gen_cameras.py', 'evaluation/runners/b6_policy_eval.py',
              'evaluation/runners/b6_generalization.py', 'evaluation/runners/b6_gen_cameras.py', 'evaluation/runners/rigid_live_cameras.py',
              'configs/tasks/c6.yaml', 'configs/scenes/kosmo_home_crossroom_001.json',
              'src/humanoid_newton/tasks/c6.py', 'src/humanoid_newton/assets/scaled_usd.py',
              'evaluation/runners/task_data/b6/tools/generalization/gen_textures.py',
              'assets/objects/project/square_tea_bottle_500ml_001/asset.json',
              'assets/articulated/project/kosmo_home_bathroom_door_001/asset.json',
              'assets/scenes/project/kosmo_home_crossroom_001/collision.usda')


B1_SOURCES = ('evaluation/runners/b1_policy_eval.py', 'evaluation/runners/b1_gen_eval.py', 'evaluation/runners/b1_generalization.py',
              'evaluation/runners/b1_gen_cameras.py', 'evaluation/runners/b6_generalization.py', 'evaluation/runners/b6_gen_cameras.py',
              'evaluation/runners/rigid_live_cameras.py', 'configs/tasks/b1.yaml', 'src/humanoid_newton/tasks/b1.py',
              'evaluation/runners/task_data/b1/tools/generalization/make_scaled_rice.py', 'evaluation/runners/task_data/b6/tools/generalization/gen_textures.py',
              'assets/articulated/project/eai_ikea_tillreda_microwave_001/b1_roof_collision_v771.usda',
              'assets/objects/project/rice_roll_scan_big_1101_002/asset.json', 'evaluation/control_rate.py')
A9_SOURCES = ('evaluation/runners/a9_policy_eval.py', 'evaluation/runners/a9_gen_eval.py', 'evaluation/runners/a9_generalization.py',
              'evaluation/runners/a9_gen_cameras.py', 'evaluation/runners/b6_generalization.py', 'evaluation/runners/b6_gen_cameras.py',
              'evaluation/runners/rigid_live_cameras.py', 'configs/tasks/a9.yaml', 'configs/tasks/b6.yaml',
              'src/humanoid_newton/tasks/a9.py', 'src/humanoid_newton/tasks/b6.py',
              'src/humanoid_newton/assets/scaled_usd.py', 'evaluation/runners/task_data/a9/tools/generalization/scaled_bin.py',
              'evaluation/runners/task_data/b6/tools/generalization/gen_textures.py',
              'assets/articulated/project/eai_pedal_bin_001/asset.json',
              'assets/articulated/project/eai_pedal_bin_001/physics/eai_pedal_bin.xml',
              'assets/articulated/project/eai_pedal_bin_001/visual/eai_pedal_bin.usda')

# A4: the runner, the task (a4 with the garment runtime and its display), the suite's tools, and the laundry
# room's files outside assets/distribution.json (a4/cases.py SCENE_FILES and DISPLAY, the display built per checkout)
A4_SOURCES = ('evaluation/runners/a4_policy_eval.py', 'evaluation/runners/a4_gen_eval.py', 'evaluation/runners/a4_generalization.py',
              'evaluation/runners/a4_gen_cameras.py', 'evaluation/runners/garment_live_cameras.py',
              'evaluation/runners/b6_generalization.py', 'evaluation/runners/b6_gen_cameras.py', 'evaluation/runners/rigid_live_cameras.py',
              'configs/tasks/a4.yaml', 'configs/scenes/sharpa90_laundry_075.json',
              'configs/sharpa90_laundry_075_collection_sole_outline.json', 'src/humanoid_newton/tasks/a4.py',
              'src/humanoid_newton/engine/home_soft/garment.py', 'src/humanoid_newton/engine/home_soft/hand_feedback.py',
              'src/humanoid_newton/rendering/garment_display.py',
              'evaluation/runners/task_data/a4/tools/generalization/scaled_garment.py',
              'evaluation/runners/task_data/b6/tools/generalization/gen_textures.py',
              'evaluation/runners/task_data/a4/tools/scene/build_clean_visual.py')


def build_receipt(args, source, cases):
    from .sonic_runtime import require_standard_sonic
    if args.task == 'A11':
        from .a11 import assets
        from .a11.cases import load_case

        reference = args.policy == ['ACT/a11_grasp']
        if reference:
            for name, sha in assets.CHECKPOINT.items():
                assets.verify(source / 'checkpoint' / name, sha)
        sonic = digest(require_standard_sonic())  # the standard SONIC, as every G1 task (a11/runtime.py)
        for case in cases:
            load_case(source, case)
        return dict(task=args.task, suite=args.suite, budget_s=args.budget_s, policy=args.policy[0],
                    checkpoint_sha256=assets.MODEL_SHA if reference else _policy_checkpoint(args.policy[0]), inputs_sha256=assets.INPUTS['inputs.zip'],
                    rooms_sha256=assets.INPUTS['rooms.zip'], scan_sha256=assets.ROOM_SHA,
                    runtime_revision=assets.KOSMO_REV, scan_revision=assets.SCENE_REV,
                    model_revision=assets.ACT_REV, dataset_revision=assets.DATA_REV,
                    sonic_sha256=sonic, ovrtx=distribution_version('ovrtx'), cases=cases)
    if args.task == 'A12':
        from .parcel.assets import ACT_REV, DATA_REV, INPUT_SHA, MODEL_SHA, verify_checkpoint
        from .parcel.live_start import is_live
        from .parcel.policy_start import load

        reference = args.policy == ['ACT/a12_step5000']
        if reference:
            verify_checkpoint(source / 'checkpoint')
        model_sha = MODEL_SHA if reference else _policy_checkpoint(args.policy[0])
        for case in cases:
            if is_live(case):  # no recorded start to verify
                continue
            folder = source / 'starts' / case['case_id']
            binding = json.loads((folder / 'policy_start.json').read_text())['binding']
            expected = dict(binding, task='A12', case=case['case_id'], seed=case['scene_seed'],
                            layout_seed=case['layout_seed'], inference_seed=case['inference_seed'],
                            checkpoint_sha256=model_sha, policy=args.policy[0])
            load(folder, expected)
        binary = require_standard_sonic()  # the standard SONIC, as every G1 task (parcel/runtime.py)
        return dict(task=args.task, suite=args.suite, commit=source_commit(), budget_s=args.budget_s,
                    policy=args.policy[0], checkpoint_sha256=model_sha, inputs_sha256=INPUT_SHA,
                    model_revision=ACT_REV, dataset_revision=DATA_REV,
                    sonic_sha256=digest(binary), ovrtx=distribution_version('ovrtx'), cases=cases)
    from policy_client import resolve_policy

    if args.task == 'A1':
        return build_a1_receipt(args, source, cases)
    if args.task == 'B1':
        from .b1 import cases as suite

        return _runner_receipt(args, source, cases, suite, B1_SOURCES,
                               'after reset and 0.5 s of the current SONIC token, 30 fps, a query every 12 frames')
    if args.task == 'C6':
        return build_c6_receipt(args, source, cases)
    if args.task == 'A9':
        return build_a9_receipt(args, source, cases)
    if args.task == 'A4':
        return build_a4_receipt(args, source, cases)
    if args.task == 'A3':
        from .a3.case_inputs import case_paths

        inputs = [path for case in cases for path in case_paths(source, case['case_id'])]
    else:
        inputs = [source / relative for relative in ('execution.json', 'controls.jsonl', 'simulation/index.json')]
    engine_paths = ('src/humanoid_newton/engine/joint_behaviors.py',
                    'src/humanoid_newton/env/robot.py',
                    'src/humanoid_newton/teleop/sonic_agent_process.py')
    entry_paths = ('evaluation/eval_queue.py', 'evaluation/policy_client.py', 'evaluation/serve_policy.py')
    sources = [ROOT / p for p in (*engine_paths, *entry_paths)]
    sources.extend(sorted(Path(__file__).parent.rglob('*.py')))
    policies = {}
    for name in args.policy:
        cfg = resolve_policy(name)
        folder = Path(cfg['folder'])
        checkpoint = Path(cfg['checkpoint_path'])
        model_receipt = checkpoint / 'nas_download_receipt.json'
        model_lock = json.loads(model_receipt.read_text(encoding='utf-8')) if model_receipt.is_file() else {}
        policies[name] = {'adapter_sha256': digest(folder / 'model.py'),
                          'checkpoint': {k: model_lock[k] for k in ('repo', 'revision', 'prefix') if k in model_lock}}
    from humanoid_newton.runtime.project_catalog import asset_file
    from .room_layouts import LAYOUT_PATH, is_rebuilt

    scene_assets = {case['variant']['background_asset'] for case in cases if is_rebuilt(case)}
    if scene_assets:
        sources.append(LAYOUT_PATH)
    scene_payloads = [
        asset_file(asset, field) for asset in sorted(scene_assets)
        for field in ('visual_usd', 'collision_usd')
    ]
    return {
        'scene_asset_sha256': {p.relative_to(ROOT).as_posix(): digest(p) for p in scene_payloads},
        'source_commit': source_commit(),
        'source_sha256': {p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        'initial_stable_frames': 5, 'frame_fps': 30, 'budget_s': args.budget_s,
        'sonic_sha256': digest(require_standard_sonic()),
        'train_camera_profile_sha256': digest(PROFILE_FILE),
        'train_asset_lock_sha256': digest(ASSET_HASH_FILE),
        'input_sha256': {p.relative_to(source).as_posix(): digest(p) for p in inputs},
        'runtime': {pkg: distribution_version(pkg) for pkg in ('ovrtx', 'ovstage', 'isaaclab', 'newton', 'warp-lang')},
        'policies': policies,
    }


def _policies(args):
    from policy_client import resolve_policy

    policies = {}
    for name in args.policy:
        cfg = resolve_policy(name)
        folder = Path(cfg['folder'])
        checkpoint = Path(cfg['checkpoint_path'])
        model_receipt = checkpoint / 'nas_download_receipt.json'
        model_lock = json.loads(model_receipt.read_text(encoding='utf-8')) if model_receipt.is_file() else {}
        from .checkpoint_files import checkpoint_sha256
        policies[name] = {'adapter_sha256': digest(folder / 'model.py'),
                          'checkpoint': {k: model_lock[k] for k in ('repo', 'revision', 'prefix') if k in model_lock},
                          'model_sha256': checkpoint_sha256(checkpoint)}
        if args.task == 'B1':
            from .b1.checkpoints import rollout_receipt
            pinned = rollout_receipt(name, checkpoint)
            if pinned is not None:
                policies[name]['checkpoint'] = pinned
    return policies


def build_a1_receipt(args, source, cases):
    """A1 (evaluation/runners/a1_gen_eval.py): its runner, task and suite sources, the colour look files, the kosmo captures
    the selected E cases render (``source``: the kosmo_assets download) and the policies."""
    from .a1 import cases as suite

    return _runner_receipt(args, source, cases, suite, A1_SOURCES,
                           'after the reset settle to the start arms (a1_policy_eval.py), 30 fps, a query every 12 frames')


def build_a9_receipt(args, source, cases):
    """A9 (evaluation/runners/a9_gen_eval.py): its runner, task (a9 on b6's bin and press) and suite sources, the pedal bin's
    asset files the C cases scale, the colour look files, the kosmo captures the selected E cases render (``source``:
    the kosmo_assets download) and the policies."""
    from .a9 import cases as suite

    return _runner_receipt(args, source, cases, suite, A9_SOURCES,
                           'after the reset stood stable for 5 s in the ready posture and 0.5 s of SONIC\'s own token '
                           '(a9_policy_eval.py), 30 fps, a query every 12 frames')


def build_a4_receipt(args, source, cases):
    """A4 (evaluation/runners/a4_gen_eval.py): its runner, task, garment runtime and suite sources, the laundry room's files
    (the git files and the display built from the cleaned scan), the colour look files, the kosmo captures the
    selected E cases render (``source``: the kosmo_assets download) and the policies."""
    from .a4 import cases as suite

    return _runner_receipt(args, source, cases, suite, (*A4_SOURCES, *suite.SCENE_FILES, suite.DISPLAY),
                           'after the reset stood stable for 5 s in the ready posture (a4_policy_eval.py), 30 fps, a '
                           'query every 12 frames')


def build_c6_receipt(args, source, cases):
    """C6 (evaluation/runners/c6_gen_eval.py): its runner, task, scene and suite sources, the bottle the C cases scale, the
    colour look files and the policies (no E: no kosmo captures)."""
    from .c6 import cases as suite

    return _runner_receipt(args, source, cases, suite, C6_SOURCES,
                           'after the reset settle in SONIC\'s own standing arms and 0.5 s of its own token '
                           '(c6_policy_eval.py), 30 fps, a query every 12 frames')


def _runner_receipt(args, source, cases, suite, task_sources, policy_start):
    from .sonic_runtime import require_standard_sonic

    MANIFEST, PLACEMENTS = suite.MANIFEST, getattr(suite, 'PLACEMENTS', None)
    engine_paths = ('src/humanoid_newton/engine/joint_behaviors.py',
                    'src/humanoid_newton/env/robot.py',
                    'src/humanoid_newton/teleop/sonic_agent_process.py')
    entry_paths = ('evaluation/eval_queue.py', 'evaluation/policy_client.py', 'evaluation/serve_policy.py')
    sources = [ROOT / p for p in (*engine_paths, *entry_paths, *task_sources)]
    sources.extend(sorted(Path(__file__).parent.rglob('*.py')))
    sources.extend(p for p in (MANIFEST, PLACEMENTS) if p is not None)
    look = sorted((ROOT / 'assets/robots/g1/camera_look').rglob('*'))
    inputs = {}
    for relative, expected, _ in (suite.kosmo_files(cases) if source is not None and PLACEMENTS is not None else ()):
        observed = digest(source / relative)
        if observed != expected:
            raise ValueError(f'{source / relative}: sha256 {observed}, the placements pin {expected}')
        inputs[relative] = observed
    return {
        'source_commit': source_commit(),
        'source_sha256': {p.relative_to(ROOT).as_posix(): digest(p) for p in sources},
        'camera_look_sha256': {p.relative_to(ROOT).as_posix(): digest(p) for p in look if p.is_file()},
        'policy_start': policy_start,
        'frame_fps': 30, 'budget_s': args.budget_s,
        'sonic_sha256': digest(require_standard_sonic()),
        'input_sha256': inputs,
        'runtime': {pkg: distribution_version(pkg) for pkg in ('ovrtx', 'ovstage', 'isaaclab', 'newton', 'warp-lang')},
        'policies': _policies(args),
    }
