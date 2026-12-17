"""Check files against the SHA-256 pins of an evaluation input lock.

A lock pins each input's SHA-256 when an evaluation protocol is frozen. Binary
inputs (USD, meshes, textures, checkpoints) must still match byte for byte.
Shared JSON manifests such as ``asset.json`` are edited by unrelated tasks, so
a JSON input whose bytes differ is compared with the locked version, recovered
from git history by its SHA-256:

* formatting differences pass silently;
* additions pass with a notice: a new top-level entry, new entries in a list
  of strings (a file list, for example), or a new string entry in an object whose
  locked values are all strings (an asset's ``files`` table, for example);
* every other difference fails: a changed or removed locked value, or a new
  field inside a locked entry, which could change a parameter the runtime reads.

The locked version is read from ``configs/locked_inputs/<sha256>.json`` when present
(a checkout without the full history, such as the evaluation release), else from git.
A JSON input whose locked version is in neither place fails as before.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

STORE = Path('configs/locked_inputs')


def file_sha256(path) -> str:
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def git_version(root, relative: str, sha256: str) -> bytes | None:
    """Return the bytes of a committed version of ``relative`` whose SHA-256 is ``sha256``."""
    try:
        log = subprocess.run(['git', '-C', str(root), 'log', '--all', '-m', '--format=', '--raw', '--no-abbrev',
                              '--no-renames', '--', relative],
                             capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    blobs = []
    for line in log.splitlines():
        if line.startswith(':'):
            blobs += [blob for blob in line.split('\t', 1)[0].split()[2:4] if blob.strip('0')]
    blobs = list(dict.fromkeys(blobs))
    if not blobs:
        return None
    try:
        output = subprocess.run(['git', '-C', str(root), 'cat-file', '--batch'], input='\n'.join(blobs).encode() + b'\n',
                                capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    offset = 0
    while offset < len(output):
        end = output.index(b'\n', offset)
        header = output[offset:end].split()
        offset = end + 1
        if len(header) != 3 or header[1] != b'blob':
            continue
        size = int(header[2])
        data = output[offset:offset + size]
        offset += size + 1
        if hashlib.sha256(data).hexdigest() == sha256:
            return data
    return None


def _same(old, new) -> bool:
    if isinstance(old, bool) or isinstance(new, bool):
        return type(old) is type(new) and old == new
    if isinstance(old, (int, float)) and isinstance(new, (int, float)):
        return old == new
    if isinstance(old, list) and isinstance(new, list):
        return len(old) == len(new) and all(map(_same, old, new))
    if isinstance(old, dict) and isinstance(new, dict):
        return old.keys() == new.keys() and all(_same(old[key], new[key]) for key in old)
    return type(old) is type(new) and old == new


def json_drift(locked, current) -> tuple[list[str], list[str]]:
    """Return the changed and the added JSON paths of ``current`` relative to ``locked``."""
    changed, added = [], []

    def walk(old, new, where):
        if isinstance(old, dict) and isinstance(new, dict):
            for key, value in old.items():
                if key in new:
                    walk(value, new[key], f'{where}/{key}')
                else:
                    changed.append(f'{where}/{key} removed')
            table = all(isinstance(value, str) for value in old.values())
            for key in sorted(new.keys() - old.keys()):
                if where and table and isinstance(new[key], str):
                    added.append(f'{where}/{key}')
                elif where:
                    changed.append(f'{where}/{key} added inside a locked entry')
                else:
                    added.append(f'/{key}')
        elif isinstance(old, list) and isinstance(new, list) and all(isinstance(item, str) for item in old + new):
            remaining = iter(new)
            if not all(item in remaining for item in old):
                changed.append(where or '/')
            elif len(new) > len(old):
                added.append(f'{where or "/"} +{len(new) - len(old)} entries')
        elif not _same(old, new):
            changed.append(where or '/')

    walk(locked, current, '')
    return changed, sorted(added)


def compare_input(path, expected: str, root, *, allow_git: bool = True) -> tuple[str | None, str | None]:
    """Return ``(problem, notice)`` for one locked input; both are None when the bytes match.

    ``problem`` is ``'missing'``, ``'changed'`` or ``'changed: <detail>'``.
    """
    path = Path(path)
    if not path.is_file():
        return 'missing', None
    if file_sha256(path) == expected:
        return None, None
    if path.suffix != '.json':
        return 'changed', None
    try:
        relative = path.relative_to(root).as_posix()
    except ValueError:
        return 'changed', None
    stored = Path(root) / STORE / f'{expected}.json'
    if stored.is_file():
        locked = stored.read_bytes()
        if hashlib.sha256(locked).hexdigest() != expected:
            return 'changed: invalid archived input checksum', None
    elif allow_git:
        locked = git_version(root, relative, expected)
    else:
        return 'changed: missing archived input in this release', None
    if locked is None:
        return 'changed: the locked version is not in the git history, so it cannot be compared by content', None
    try:
        changed, added = json_drift(json.loads(locked), json.loads(path.read_text()))
    except ValueError:
        return 'changed: not valid JSON', None
    if changed:
        shown = ', '.join(changed[:5]) + (f' and {len(changed) - 5} more' if len(changed) > 5 else '')
        return f'changed: {shown}', None
    if added:
        return None, f'{relative} differs from the lock only by additions: {", ".join(added)}; locked values unchanged'
    return None, f'{relative} differs from the lock only in formatting'
