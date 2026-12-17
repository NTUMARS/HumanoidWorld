"""Evaluation assets. A new machine installs the release lock (the assets/ folder of ntumars/HumanoidWorld, below);
the source locks that follow are how the release was assembled (evaluation/hb_eval/build_release.py).

Sources: one pinned Hugging Face dataset (humanoid-benchmark/kosmo_assets).

The lock file (``evaluation/assets/kosmo_assets.lock.json``) pins the repository revision and lists, per file, its
size and SHA-256 and where it goes in the checkout; ``groups`` name the files a task needs (``runtime_g1``,
``runtime_h2``, scene groups, task groups). Robot runtime groups are archives, installed by
``infra/assets/install_runtime_assets.py`` from the same repository.

Existing verified files are kept; a local file whose content differs from the lock is an error (never overwritten).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOCK = ROOT / 'evaluation/assets/kosmo_assets.lock.json'
CHECKPOINT_LOCK = ROOT / 'evaluation/assets/checkpoints.lock.json'  # policy checkpoints: own repository per file
RUNTIME_MANIFESTS = {'runtime_g1': ROOT / 'assets/runtime_distribution.json',
                     'runtime_h2': ROOT / 'assets/h2_sharpa_distribution.json'}


RELEASE_LOCK = ROOT / 'evaluation/assets/humanoidworld.lock.json'
_release = None


def release_lock() -> dict | None:
    """The assets/ folder of ntumars/HumanoidWorld: every file the release's tasks need beyond Git, at its checkout path
    (``files``: path -> size and SHA-256; ``tasks``: task id -> paths, ``runtime_g1`` the robot runtime archives)."""
    global _release
    if _release is None and RELEASE_LOCK.is_file():
        _release = json.loads(RELEASE_LOCK.read_text())
    return _release


def release_record(relative: str | None) -> dict | None:
    lock = release_lock()
    return None if lock is None or relative is None else lock['files'].get(relative)


def _lfs_pointer(path: Path) -> bool:
    """A Git LFS pointer left by a clone without git-lfs: the release holds the real file."""
    if path.stat().st_size > 1024:
        return False
    return path.read_bytes().startswith(b'version https://git-lfs.github.com/spec/')


def install_release_file(relative: str, record: dict, *, root: Path = ROOT, target: Path | None = None,
                         check_only: bool = False, offline: bool = False) -> str:
    """One release file at its checkout path: 'verified', 'downloaded'; raises when absent (check/offline) or when
    a different local file is there (kept unchanged, except a Git LFS pointer, which is replaced)."""
    import os
    import tempfile
    from infra.assets.install_scene_assets import matches_file
    target = target or root / relative
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'{relative}: destination escapes the checkout')
    pinned = {'size_bytes': record['size_bytes'], 'sha256': record['sha256']}
    if target.is_file():
        if matches_file(target, pinned):
            return 'verified'
        if not _lfs_pointer(target):
            raise ValueError(f'Local file differs from the release lock; preserved unchanged: {relative}')
    if check_only or offline:
        raise FileNotFoundError(f'asset absent: {relative}')
    from huggingface_hub import hf_hub_download
    repository = release_lock()['repository']
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.release_') as tmp:
        for attempt in range(5):  # transient gateway / connection errors of the hub or a mirror
            try:
                fetched = Path(hf_hub_download(repository['id'], '/'.join(filter(None, (repository.get('path'), relative))),
                                               repo_type=repository['type'],
                                               revision=repository['revision'], local_dir=tmp))
                break
            except Exception as error:
                status = getattr(getattr(error, 'response', None), 'status_code', None)
                if attempt == 4 or not (status is None or status >= 500 or status == 429):
                    raise
                import time
                time.sleep(5 * 2 ** attempt)
        if not matches_file(fetched, pinned):
            raise ValueError(f'{relative}: SHA-256 verification failed')
        os.replace(fetched, target)
    return 'downloaded'


def install_release(task: str, *, check_only: bool = False, offline: bool = False, root: Path = ROOT,
                    workers: int = 8, verified_paths: set[str] | None = None) -> dict:
    """Verify one task and its G1 runtime, installing missing files when requested.

    Pass the same initially empty set for successive tasks in one run with the same
    root, lock and mode. Archive paths enter it only after the unpacked runtime
    passes validation. A failed call leaves the caller's set unchanged.
    """
    from collections import Counter
    from concurrent.futures import ThreadPoolExecutor
    from infra.assets import install_runtime_assets
    lock = release_lock()
    if task not in lock['tasks']:
        raise KeyError(f'{task}: not in {RELEASE_LOCK.relative_to(ROOT)}')
    verified = verified_paths if verified_paths is not None else set()
    archives = set(lock['tasks']['runtime_g1'])
    required = archives | set(lock['tasks'][task])
    names = sorted(required - verified)
    counts = Counter()
    if names:
        with ThreadPoolExecutor(workers) as pool:
            counts.update(pool.map(lambda n: install_release_file(n, lock['files'][n], root=root,
                                                                  check_only=check_only, offline=offline), names))
    if len(names) < len(required):
        counts['already_verified'] = len(required) - len(names)
    if archives and archives <= verified:
        runtime = {'already_verified': 1}
    else:
        manifest = install_runtime_assets.load_manifest(RUNTIME_MANIFESTS['runtime_g1'])
        runtime = install_runtime_assets.install(manifest, root, check_only=check_only, offline=True)
    result = {'release': lock['repository']['revision'][:8], 'files': dict(counts), 'runtime_g1': runtime}
    verified.update(names)
    return result


def load_lock(path: Path = LOCK) -> dict:
    lock = json.loads(path.read_text())
    if lock.get('schema_version') != 1:
        raise ValueError(f'{path}: unsupported lock schema')
    if path == LOCK and CHECKPOINT_LOCK.is_file():  # merged: checkpoint files carry their own repository
        extra = json.loads(CHECKPOINT_LOCK.read_text())
        lock['files'].update(extra['files'])
        lock['groups'].update(extra['groups'])
        lock['missing'].update(extra['missing'])
    return lock


def group_files(lock: dict, groups: list[str]) -> list[str]:
    names: set[str] = set()
    for group in groups:
        if group in RUNTIME_MANIFESTS:
            continue
        if group not in lock['groups']:
            raise KeyError(f'unknown asset group {group!r}; known: {sorted(lock["groups"])}')
        names.update(lock['groups'][group])
    return sorted(names)


def _scene_manifest(lock: dict, names: list[str]) -> dict:
    """The lock restated in install_scene_assets' schema: local paths as keys, one pseudo-scene with them all."""
    files = {lock['files'][n]['local']: {'size_bytes': lock['files'][n]['size_bytes'],
                                         'sha256': lock['files'][n]['sha256']} for n in names}
    return {'schema_version': 1, 'repository': lock['repository'], 'files': files, 'scenes': {'selection': sorted(files)}}


def _install_one(lock: dict, name: str, root: Path, *, check_only: bool, offline: bool, reuse_from) -> None:
    import os
    import shutil
    import tempfile
    from infra.assets.install_scene_assets import is_bytecode_cache, matches_file
    rec = lock['files'][name]
    record = {'size_bytes': rec['size_bytes'], 'sha256': rec['sha256']}
    target = (root / rec['local']).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f'{name}: destination escapes the checkout')
    if is_bytecode_cache(rec['local']):
        return
    if target.exists():
        if matches_file(target, record):
            return
        raise ValueError(f'Local file differs from the lock; preserved unchanged: {target}')
    source = next((r / rec['local'] for r in reuse_from if matches_file(r / rec['local'], record)), None)
    if check_only or (offline and source is None):
        raise FileNotFoundError(f'asset absent: {rec["local"]}')
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        if source is None:
            from huggingface_hub import hf_hub_download
            r = rec.get('repository') or lock['repository']
            fetched = Path(hf_hub_download(r['id'], rec.get('remote', name), repo_type=r['type'],
                                           revision=r['revision'], local_dir=tmp))
        else:
            fetched = Path(tmp) / 'payload'
            shutil.copyfile(source, fetched)
        if not matches_file(fetched, record):
            raise ValueError(f'{name}: SHA-256 verification failed')
        os.replace(fetched, target)


def install(groups: list[str], *, check_only: bool = False, offline: bool = False,
            reuse_from: tuple[Path, ...] = (), root: Path = ROOT) -> dict:
    from infra.assets import install_runtime_assets, install_scene_assets
    lock = load_lock()
    remote_of = {rec['local']: name for name, rec in lock['files'].items()}
    result = {}
    names = group_files(lock, groups)
    if names:
        def download(local_name: str, repository: dict, staging: Path) -> Path:
            from huggingface_hub import hf_hub_download
            return Path(hf_hub_download(repo_id=repository['id'], repo_type=repository['type'],
                                        revision=repository['revision'], filename=remote_of[local_name],
                                        local_dir=staging))
        under_assets = [n for n in names if lock['files'][n]['local'].startswith('assets/')]
        elsewhere = [n for n in names if n not in under_assets]
        result['files'] = install_scene_assets.install(
            _scene_manifest(lock, under_assets), ['selection'], root, check_only=check_only, offline=offline,
            reuse_roots=tuple(reuse_from), download=download) if under_assets else {}
        for n in elsewhere:  # e.g. the A20 reference episode under data/
            _install_one(lock, n, root, check_only=check_only, offline=offline, reuse_from=reuse_from)
        if elsewhere:
            result['other_files'] = len(elsewhere)
    for group in groups:
        if group in RUNTIME_MANIFESTS:
            manifest = copy.deepcopy(install_runtime_assets.load_manifest(RUNTIME_MANIFESTS[group]))
            manifest['repository'] = dict(lock['repository'])  # the same archives, mirrored into kosmo_assets
            result[group] = install_runtime_assets.install(manifest, root, check_only=check_only, offline=offline,
                                                           reuse_roots=tuple(reuse_from))
    if "task:a12" in groups:
        from evaluation.task_suites.parcel import assets as parcel_assets
        result["task:a12"] = parcel_assets.install(root, check_only=check_only, offline=offline, reuse_from=reuse_from)
    return result
