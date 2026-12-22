"""Hugging Face downloads of the evaluation, served from the checkout and the asset library ntumars/HumanoidWorld.

Every evaluation input fetched from a Hugging Face repository is a file of the checkout:

- with ``local_dir`` inside the checkout, at ``<local_dir>/<filename>`` (where the caller asked for it);
- otherwise at ``assets/hf/<type>s/<name>/<revision>/<filename>`` (instead of the user's HF cache), ``<name>``
  being the repository id without the benchmark's organization (``humanoid-benchmark/act`` -> ``act``).

A file already there is used as is (callers verify their own pins). A missing one is taken from
the asset library ntumars/HumanoidWorld (main branch) when its layout lists that path
(evaluation/assets/humanoidworld.layout.json), so a new machine needs no other repository.
Only a file the library does not list is fetched from its own repository, and only from a public repository named
with its organization (``<org>/<name>``); ``HB_HUB_RELEASE_ONLY=1`` forbids that too. The functions take the arguments of the huggingface_hub functions they
replace.
"""
from __future__ import annotations

import fnmatch
import json
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MIRROR = 'assets/hf'
ORGANIZATION = 'humanoid-benchmark'  # the benchmark's model repositories, mirrored without it


def _rev(revision) -> str:
    return str(revision) if revision else 'main'


def _folder(repo_id: str, repo_type: str | None) -> Path:
    name = repo_id.split('/', 1)[1] if repo_id.startswith(ORGANIZATION + '/') else repo_id
    return ROOT / MIRROR / f'{repo_type or "model"}s' / name


def mirror_path(repo_id: str, filename: str, *, repo_type: str | None = None, revision=None) -> Path:
    return _folder(repo_id, repo_type) / _rev(revision) / filename


def _inside(path: Path) -> str | None:
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return None


def _place(dest: Path, fetch) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix='.hub_') as tmp:
        staged = Path(fetch(Path(tmp)))
        os.replace(staged, dest)


def _from_release(relative: str, dest: Path) -> bool:
    from evaluation.hb_eval import assets
    record = assets.release_record(relative)
    if record is None:
        return False
    assets.install_release_file(relative, record, root=ROOT, target=dest)
    return True


def _from_source(dest: Path, repo_id, name, repo_type, revision, kwargs) -> None:
    if os.environ.get('HB_HUB_RELEASE_ONLY') or '/' not in repo_id:
        raise FileNotFoundError(f'{repo_id}@{_rev(revision)}/{name}: not in the asset library '
                                '(install it: scripts/g1.sh --download)')
    import huggingface_hub
    kwargs = {k: v for k, v in kwargs.items() if k in ('token', 'force_download', 'endpoint', 'etag_timeout')}

    def fetch(tmp: Path) -> Path:
        return Path(huggingface_hub.hf_hub_download(repo_id, name, repo_type=repo_type, revision=revision,
                                                    local_dir=tmp, **kwargs))
    _place(dest, fetch)


def hf_hub_download(repo_id: str, filename: str, *, subfolder: str | None = None, repo_type: str | None = None,
                    revision=None, local_dir=None, cache_dir=None, **kwargs) -> str:
    name = f'{subfolder}/{filename}' if subfolder else filename
    canonical = mirror_path(repo_id, name, repo_type=repo_type, revision=revision)
    dest = Path(local_dir) / name if local_dir is not None else canonical
    if _inside(dest) is None:  # a scratch directory outside the checkout: keep the checkout copy, hand over a copy
        if not canonical.is_file():
            hf_hub_download(repo_id, filename, subfolder=subfolder, repo_type=repo_type, revision=revision, **kwargs)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(canonical, dest)
        return str(dest)
    if dest.is_file():
        return str(dest)
    if not _from_release(_inside(dest), dest):
        _from_source(dest, repo_id, name, repo_type, revision, kwargs)
    return str(dest)


def list_repo_files(repo_id: str, *, repo_type: str | None = None, revision=None, **kwargs) -> list[str]:
    """The file list of a pinned revision, kept in the checkout next to its mirrored files."""
    listing = _folder(repo_id, repo_type) / f'{_rev(revision)}.files.json'
    if not listing.is_file() and not _from_release(_inside(listing), listing):
        if os.environ.get('HB_HUB_RELEASE_ONLY') or '/' not in repo_id:
            raise FileNotFoundError(f'{listing}: not in the asset library (install it: scripts/g1.sh --download)')
        from huggingface_hub import HfApi
        names = HfApi().list_repo_files(repo_id, repo_type=repo_type, revision=revision,
                                        token=kwargs.get('token'))
        listing.parent.mkdir(parents=True, exist_ok=True)
        listing.write_text(json.dumps(sorted(names), indent=0) + '\n')
    return json.loads(listing.read_text())


def snapshot_download(repo_id: str, *, repo_type: str | None = None, revision=None, local_dir=None,
                      allow_patterns=None, ignore_patterns=None, max_workers: int = 8, **kwargs) -> str:
    def matches(name, patterns):
        patterns = [patterns] if isinstance(patterns, str) else patterns
        return any(fnmatch.fnmatch(name, p) or (p.endswith('/') and name.startswith(p)) for p in patterns)
    names = [n for n in list_repo_files(repo_id, repo_type=repo_type, revision=revision, **kwargs)
             if (not allow_patterns or matches(n, allow_patterns))
             and not (ignore_patterns and matches(n, ignore_patterns))]
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max(1, max_workers)) as pool:
        list(pool.map(lambda n: hf_hub_download(repo_id, n, repo_type=repo_type, revision=revision,
                                                local_dir=local_dir, **kwargs), names))
    if local_dir is not None:
        return str(local_dir)
    return str(_folder(repo_id, repo_type) / _rev(revision))
