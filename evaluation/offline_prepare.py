"""Validate a prebuilt G1 asset bundle instead of executing YAML download/build commands.

The standard group installer checks runtime assets and locked policy files separately.
Only A2 needs machine-local registration before launch. No Hub cache or Git checkout is
required by these checks. The simulation and policy processes still use local IPC.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PREPARED_TASKS = frozenset({
    'a2', 'a3', 'a4', 'a7', 'a8', 'a9', 'a11', 'a20', 'a30', 'b1', 'b5', 'b8',
})


def configure_offline() -> bool:
    """Call before importing Hub clients. Only HB_OFFLINE=1 selects the portable bundle."""
    if os.environ.get('HB_OFFLINE') != '1':
        return False
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                      HF_HUB_DISABLE_TELEMETRY='1', NO_ALBUMENTATIONS_UPDATE='1', GIT_NO_LAZY_FETCH='1')
    return True


def _path(relative):
    relative = Path(relative)
    if relative.is_absolute() or '..' in relative.parts:
        raise ValueError(f'Expected a checkout-relative path, got {relative}')
    path = ROOT / relative
    if not path.resolve().is_relative_to(ROOT):
        raise ValueError(f'Offline asset points outside the checkout: {relative}')
    return path


def _file(relative, sha256=None, size=None):
    path = _path(relative)
    if not path.is_file():
        raise FileNotFoundError(f'Missing offline asset: {relative}')
    length = path.stat().st_size
    if not length or (size is not None and length != size):
        raise ValueError(f'Incomplete offline asset: {relative}')
    if length < 1024 and path.read_bytes().startswith(b'version https://git-lfs.github.com/spec/v1'):
        raise ValueError(f'Unresolved Git LFS pointer: {relative}')
    if sha256 is not None:
        with path.open('rb') as stream:
            if hashlib.file_digest(stream, 'sha256').hexdigest() != sha256:
                raise ValueError(f'SHA-256 mismatch: {relative}')
    return path


def _json(relative):
    return json.loads(_file(relative).read_text(encoding='utf-8'))


def _write_registration(path, data):
    """Only publish complete JSON to concurrent A2 launches."""
    if path.is_symlink():
        raise ValueError(f'Unexpected symlink for A2 registration: {path}')
    if path.exists() and json.loads(path.read_text(encoding='utf-8')) == data:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as staging:
        tmp = Path(staging) / path.name
        tmp.write_text(json.dumps(data, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, path)


def _source_link(source, dataset, check_only):
    link = _path(source)
    target = _path(dataset)
    if not check_only:
        link.parent.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            try:
                link.symlink_to(os.path.relpath(target, link.parent), target_is_directory=True)
            except FileExistsError:
                pass  # Another launch may have registered it. Verify the actual destination below.
    if not check_only or link.is_symlink() or link.exists():
        if not link.is_symlink() or link.resolve() != target.resolve():
            raise ValueError(f'A2 requires {source} to link to {dataset}')


def _collection(check_only):
    from evaluation.collection_install import release_digest

    release = _json('evaluation/collection_releases.json')['A2']
    model = release['model']
    checkpoint = Path('cache/collection/models/A2') / model['revision'] / model['prefix']
    dataset = Path('cache/collection/datasets/a2_e10')
    scenes = _json('evaluation/a2/e_scenes.lock.json')
    for base, files in (
        (checkpoint, model['files']),
        (dataset, scenes['files']),
        (Path(), release['runtime']['files']),
        (Path(), _json('evaluation/a2/assets.lock.json')['files']),
    ):
        for name, record in files.items():
            if '__pycache__' in Path(name).parts or name.endswith('.pyc'):
                continue
            _file(base / name, record['sha256'], record.get('size', record.get('size_bytes')))
    for scene in scenes['scenes']:
        _file(Path('assets/scenes/project') / scene / 'collision_source.usdc')
    config = _json(checkpoint / 'config.json')
    if config['dataset']['fps'] != 50 or config['contract']['name'] != 'g1_sonic_cmd':
        raise ValueError('A2 requires its original 50 Hz g1_sonic_cmd contract')

    source = 'assets/bundles/user/a2_e10/source'
    _source_link(source, dataset, check_only)
    if check_only:
        return

    # Store only checkout-relative names, as required by the release manifest.
    receipt = dict(task='A2', release_lock_sha256=release_digest('A2'), model=model,
                   source_links={source: dataset.as_posix()})
    _write_registration(_path('cache/collection_install/A2.json'), receipt)
    registry = _path('cache/collection_install/policies.json')
    policies = json.loads(registry.read_text(encoding='utf-8')) if registry.exists() else {}
    policies['ACT/' + release['alias']] = dict(path=checkpoint.as_posix(), python='.venvs/baselines/bin/python')
    _write_registration(registry, policies)


def _kitchen(task):
    from evaluation.task_suites import task_config
    from evaluation.task_suites.room_layouts import ROOMS, asset_id
    from evaluation.task_suites.training_render import check_file

    config = task_config.load(task)
    task_config.initial_scene(config)  # Verify the archive SHA-256 and its recorded scene.
    hashes = _json('evaluation/task_suites/training_asset_hashes.json')
    for name, sha in (hashes['common'] | hashes['training_room'] | hashes[task]).items():
        check_file(_path(name), sha)
    index = _json('assets/index.json')['assets']
    for room in ROOMS:
        key = asset_id(task, room)
        if key not in index:
            raise ValueError(f'{key} is missing from assets/index.json')
        entry = _json(Path('assets') / index[key])
        placement = room['placements'][task]
        if entry['id'] != key or any(entry[k] != placement[k] for k in ('splats', 'splat_sha256')):
            raise ValueError(f'Room crop differs from the registered layout: {key}')
        for field in ('visual_usd', 'collision_usd'):
            _file(entry['files'][field])

    if task == 'A7':
        from evaluation.task_suites.a7.door_geometry import VARIANTS, resolve_variant
        for kind in (*VARIANTS, 'hinge_120'):
            resolve_variant(kind)
        for name in ('execution.json', 'controls.jsonl', 'simulation/index.json'):
            _file(Path(config['initial_state']['repository_path']) / name)
        return

    from evaluation.task_suites.a3.case_inputs import case_paths
    from evaluation.task_suites.prepare_runs import select_cases
    digest = task_config.sha256(task)
    for case in select_cases(task, 'all', None):
        archive, receipt = case_paths('cache/a3_inputs', case['case_id'])
        data = _json(receipt)
        if data['task_config_sha256'] != digest or data['case_id'] != case['case_id']:
            raise ValueError(f'Case or task configuration differs from {receipt}')
        _file(archive, data['archive_sha256'])


A4_INPUTS = {
    'GreenLinen.npz': 'c809a673bf7b41200beb97e2b4b57f2f949958c6db54f8a9daeab0e173a106b5',
    'washer_visual.usdc': '74cbee52b67ce3d3e7d9246ad00d7381e413615305a2d792d56e2631109c495f',
}


def _captures(task):
    if task == 'a4':
        from evaluation.task_suites.a4 import cases
        for name in (*cases.SCENE_FILES, cases.DISPLAY):
            _file(name, A4_INPUTS.get(Path(name).name))
    elif task == 'a9':
        from evaluation.task_suites.a9 import cases
    else:
        from evaluation.task_suites.b1 import cases
    for name, sha, size in cases.kosmo_files(cases.generalization_cases()):
        _file(Path('assets/external/kosmo_assets') / name, sha, size)


def _crops(task):
    lock = _json('evaluation/assets/kosmo_assets.lock.json')
    scenes = {Path(lock['files'][key]['local']).parent.name for key in lock['groups'][f'rooms:{task}_e']}
    if len(scenes) != 5:
        raise ValueError(f'Expected five locked {task} room crops')
    if task == 'a8':
        _file('assets/scenes/project/hws_079_a8/splat_cleanup.usdc')
        for name in scenes:
            _file(f'cache/kosmo_a8/{name}/scene.usdc')
        return

    from evaluation.task_suites.a30.cases import TRAINING_EPISODES
    for name in scenes:
        _file(f'cache/a30_kosmo/{name}/scene_a30.usdc')
    base = Path('datasets/a30-umbrella-stand')
    _file(base / 'meta/info.json')
    with _file(base / 'meta/sim_episodes.jsonl').open(encoding='utf-8') as stream:
        episodes = sorted(json.loads(line)['episode_index'] for line in stream)
    if episodes != list(range(TRAINING_EPISODES)):
        raise ValueError('The A30 start episode table is incomplete or duplicated')
    for episode in episodes:
        for kind in ('data', 'sim'):
            _file(base / kind / f'chunk-000/episode_{episode:06d}.parquet')


def _check_locked_manifests(task):
    """Catch scene drift before starting a policy server, including on a shallow clone."""
    from humanoid_newton.runtime.locked_inputs import compare_input

    if task == 'a20':
        plans = [_json('configs/examples/basket_generalization_300_unique_scene_lock.json')['input_sha256']]
    elif task == 'b5':
        folder = Path('configs/examples/b5_policy_evaluation')
        plans = list(_json(folder / 'inputs.json')['files'].values())
        plans.append(_json(folder / 'generalization_20261129.json')['input_sha256'])
    else:
        return
    for plan in plans:
        for name, expected in plan.items():
            if name.endswith('.json'):
                problem, _ = compare_input(_path(name), expected, ROOT, allow_git=False)
                if problem:
                    raise ValueError(f'{name}: {problem}')


def _basket(task):
    _check_locked_manifests(task)
    if task == 'a20':
        for name in ('wood_brick_001', 'wood_cube_001'):
            folder = Path('assets/objects/project') / name
            _file(folder / f'{name}.usdc')
            for path in _path(folder).rglob('*'):
                if path.is_file():
                    _file(path.relative_to(ROOT))
    from evaluation.runners.fetch_humanworld_collisions import ROOMS
    floor = 'b5' if task == 'b5' else 'a20'
    for sid in ROOMS:
        folder = Path(f'assets/scenes/project/humanworld_{sid}_{floor}_flat')
        _file(folder / 'collision.usdc', _json(folder / 'derivation.json')['collision_usdc_sha256'])
    if task == 'b8':
        base = Path('cache/b8_generalization')
        data = _json(base / 'manifest.json')
        _file('configs/examples/b8_generalization_plan.json', data['plan_sha256'])
        if data['task'] != 'b8' or not data.get('runtime_prepared') or len(data['cases']) != 300:
            raise ValueError('Expected 300 prebuilt B8 runtime cases')
        for case in data['cases']:
            for key, sha in case['files_sha256'].items():
                _file(base / case[key], sha)


def prepare(task: str, *, check_only: bool = False) -> None:
    """Check offline inputs. Never run a download, Git LFS pull, or preprocessing subprocess."""
    if not configure_offline():
        raise ValueError('Offline preparation requires HB_OFFLINE=1')
    if task not in PREPARED_TASKS:
        return  # Other tasks use only the shared asset installer.
    try:
        if task == 'a2':
            _collection(check_only)
        elif task in ('a3', 'a7'):
            _kitchen(task.upper())
        elif task in ('a4', 'a9', 'b1'):
            _captures(task)
        elif task in ('a8', 'a30'):
            _crops(task)
        elif task == 'a11':
            from evaluation.task_suites.a11.assets import install
            install(check_only=True)
        else:
            _basket(task)
    except FileNotFoundError as error:
        raise FileNotFoundError(f'{task} offline inputs: {error}') from error
    except (OSError, ValueError, LookupError, TypeError, RuntimeError, StopIteration,
            zipfile.BadZipFile, tarfile.TarError, EOFError) as error:
        raise ValueError(f'{task} offline inputs: {error}') from error
