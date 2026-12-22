"""Evaluation assets. A new machine installs the asset library ntumars/HumanoidWorld (main branch, placed by
evaluation/assets/humanoidworld.layout.json, below). Policy checkpoints (``checkpoints.json``) follow the main branch
of their own public model repository. The G1 runtime is unpacked from its archives
(``infra/assets/install_runtime_assets.py``), which the asset library installs.

Existing files are kept and never overwritten.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINT_LOCK = ROOT / 'evaluation/assets/checkpoints.json'  # policy checkpoints: own repository per file
RUNTIME_MANIFESTS = {'runtime_g1': ROOT / 'assets/runtime_distribution.json'}


RELEASE_LAYOUT = ROOT / 'evaluation/assets/humanoidworld.layout.json'
_release = None


def release_lock() -> dict | None:
    """ntumars/HumanoidWorld: where each file the release's tasks need beyond Git is stored in the library.

    ``tasks``: task id -> checkout paths (``runtime_g1``: the robot runtime archives); ``files``: checkout path ->
    {'source': path in the library} plus ``member`` for a file stored inside a library archive (an environment
    .usdz). No revision and no checksums: downloads follow the library's main branch."""
    global _release
    if _release is None and RELEASE_LAYOUT.is_file():
        layout = json.loads(RELEASE_LAYOUT.read_text())
        sources, members, prefix = layout.get('sources', {}), layout.get('members', {}), layout['default_prefix']
        paths = sorted({p for names in layout['tasks'].values() for p in names})
        layout['files'] = {p: ({'source': members[p][0], 'member': members[p][1]} if p in members
                               else {'source': sources.get(p, prefix + p)}) for p in paths}
        _release = layout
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
    """One release file at its checkout path: 'present' or 'downloaded'; raises when absent (check/offline).

    An existing file is kept as it is (a Git LFS pointer counts as absent). Nothing is compared with a checksum:
    the file is whatever the library's main branch holds."""
    import os
    import tempfile
    target = target or root / relative
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'{relative}: destination escapes the checkout')
    if target.is_file() and not _lfs_pointer(target):
        return 'present'
    if check_only or offline:
        raise FileNotFoundError(f'asset absent: {relative} (install the asset library: scripts/g1.sh --download)')
    from huggingface_hub import hf_hub_download
    repository = release_lock()['repository']

    def fetch(**options):
        for attempt in range(5):  # transient gateway / connection errors of the hub or a mirror
            try:
                return Path(hf_hub_download(repository['id'], record.get('source', relative),
                                            repo_type=repository['type'], **options))
            except Exception as error:
                status = getattr(getattr(error, 'response', None), 'status_code', None)
                if attempt == 4 or not (status is None or status >= 500 or status == 429):
                    raise
                import time
                time.sleep(5 * 2 ** attempt)

    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=target.parent, prefix='.release_') as tmp:
        if 'member' in record:  # one file of an archive: the archive is fetched once into the Hub cache
            import shutil
            import zipfile
            fetched = Path(tmp) / 'member'
            with zipfile.ZipFile(fetch()) as archive, archive.open(record['member']) as src, \
                    fetched.open('xb') as dst:
                shutil.copyfileobj(src, dst)
        else:
            fetched = fetch(local_dir=tmp)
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
        raise KeyError(f'{task}: not in {RELEASE_LAYOUT.relative_to(ROOT)}')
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
    result = {'release': lock['repository']['id'], 'files': dict(counts), 'runtime_g1': runtime}
    verified.update(names)
    return result


def load_lock(path: Path = CHECKPOINT_LOCK) -> dict:
    """The checkpoint list: per group ``ckpt:<Family>/<name>`` its files, each from its own model repository (main
    branch); ``missing`` names checkpoints that are not published. No file: an empty list."""
    if not path.is_file():
        return {'schema_version': 1, 'files': {}, 'groups': {}, 'missing': {}}
    lock = json.loads(path.read_text())
    if lock.get('schema_version') != 1:
        raise ValueError(f'{path}: unsupported lock schema')
    for key in ('files', 'groups', 'missing'):
        lock.setdefault(key, {})
    return lock


def group_files(lock: dict, groups: list[str]) -> list[str]:
    names: set[str] = set()
    for group in groups:
        if group in RUNTIME_MANIFESTS or group == 'task:a12':
            continue
        if group not in lock['groups']:
            raise KeyError(f'unknown asset group {group!r}; known: {sorted(lock["groups"])}')
        names.update(lock['groups'][group])
    return sorted(names)


def _digest(record: dict) -> dict:
    """The size and SHA-256 a record pins, if any."""
    return {key: record[key] for key in ('size_bytes', 'sha256') if key in record}


def _install_one(lock: dict, name: str, root: Path, *, check_only: bool, offline: bool, reuse_from) -> None:
    import os
    import shutil
    import tempfile
    from infra.assets.install_scene_assets import is_bytecode_cache, matches_file
    rec = lock['files'][name]
    record = _digest(rec)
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
            r = rec['repository']
            fetched = Path(hf_hub_download(r['id'], rec.get('remote', name), repo_type=r['type'],
                                           revision=r.get('revision'), local_dir=tmp))
        else:
            fetched = Path(tmp) / 'payload'
            shutil.copyfile(source, fetched)
        if not matches_file(fetched, record):
            raise ValueError(f'{name}: verification failed')
        os.replace(fetched, target)


def install(groups: list[str], *, check_only: bool = False, offline: bool = False,
            reuse_from: tuple[Path, ...] = (), root: Path = ROOT) -> dict:
    """Checkpoint groups (``ckpt:<Family>/<name>``), the G1 runtime (``runtime_g1``, unpacked from the archives the
    asset library installs) and ``task:a12`` (its inputs, also from the asset library)."""
    from infra.assets import install_runtime_assets
    lock = load_lock()
    result = {}
    names = group_files(lock, groups)
    for n in names:
        _install_one(lock, n, root, check_only=check_only, offline=offline, reuse_from=reuse_from)
    if names:
        result['other_files'] = len(names)
    for group in groups:
        if group in RUNTIME_MANIFESTS:
            manifest = install_runtime_assets.load_manifest(RUNTIME_MANIFESTS[group])
            result[group] = install_runtime_assets.install(manifest, root, check_only=check_only, offline=offline,
                                                           reuse_roots=tuple(reuse_from))
    if "task:a12" in groups:
        from evaluation.task_suites.parcel import assets as parcel_assets
        result["task:a12"] = parcel_assets.install(root, check_only=check_only, offline=offline, reuse_from=reuse_from)
    return result
