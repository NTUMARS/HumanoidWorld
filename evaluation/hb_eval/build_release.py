"""Assemble humanoid-benchmark/HumanoidWorld_assets: every file the release's tasks need beyond Git.

Maintainers only. A user installs the result with ``evaluation/run.py --task <id> --fetch``
(evaluation/hb_eval/assets.py ``install_release``).

1. ``capture BASE TREE --task ID --out files.json``: ``BASE`` is a checkout with only the Git files and the robot
   runtime installed; ``TREE`` is a copy of it in which ``evaluation/run.py --task ID --prepare --from-sources``
   ran (the task's assets from their source repositories and every prepare step of every category). Every regular
   file of ``TREE`` that ``BASE`` lacks or holds with other content is an input of the task (downloads land in the
   checkout through evaluation/hb_eval/hub.py). Excluded: results, Python caches, environments, checkpoints/
   (models come from their own public repositories, evaluation/assets/checkpoints.lock.json), Hugging Face
   download metadata. A text file naming the tree's absolute path is reported: the release must not hold one.
2. ``runtime BASE --out runtime.json``: the runtime archives of ``BASE`` (cache/asset_downloads/).
3. ``assemble files.json... --runtime runtime.json --stage DIR --lock PATH``: one hard link per path into ``DIR``
   (the upload folder; a path captured with different content by two tasks is an error) and the lock, its revision
   left for ``pin``.
4. ``pin --lock PATH --revision SHA``: the uploaded commit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

REPOSITORY = {'id': 'humanoid-benchmark/HumanoidWorld_assets', 'type': 'dataset'}
EXCLUDE_TOP = {'results', '.venv_sim', '.venvs', 'upstream', 'checkpoints', '.git'}
EXCLUDE_PARTS = {'__pycache__', '.cache', '.pytest_cache'}
TEXT = {'.json', '.jsonl', '.yaml', '.yml', '.usda', '.txt', '.csv', '.md', '.toml', '.cfg', '.xml'}


def sha256(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def walk(root: Path):
    for directory, dirs, files in os.walk(root):
        rel_dir = Path(directory).relative_to(root)
        if rel_dir.parts and (rel_dir.parts[0] in EXCLUDE_TOP or EXCLUDE_PARTS & set(rel_dir.parts)):
            dirs[:] = []
            continue
        dirs[:] = [d for d in dirs if not (not rel_dir.parts and d in EXCLUDE_TOP) and d not in EXCLUDE_PARTS
                   and not d.startswith(('.hub_', '.release_', '.runtime_download_'))]
        for name in files:
            path = Path(directory) / name
            if path.is_symlink() or not path.is_file() or name.endswith(('.pyc', '.part', '.lock', '.sock')):
                continue
            yield (rel_dir / name).as_posix(), path


def capture(base: Path, tree: Path) -> tuple[dict, list[str]]:
    files, absolute = {}, []
    marks = {str(tree.resolve()).encode()}
    for relative, path in walk(tree):
        old = base / relative
        st = path.stat()
        if old.is_file() and not old.is_symlink():
            ost = old.stat()
            if (ost.st_ino == st.st_ino and ost.st_dev == st.st_dev) or (  # a hard link, or `cp -a` (same mtime)
                    ost.st_size == st.st_size and (ost.st_mtime_ns == st.st_mtime_ns or sha256(old) == sha256(path))):
                continue
        files[relative] = {'size_bytes': st.st_size, 'sha256': sha256(path)}
        if path.suffix in TEXT and st.st_size < (64 << 20) and any(m in path.read_bytes() for m in marks):
            absolute.append(relative)
    return files, absolute


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    c = sub.add_parser('capture')
    c.add_argument('base', type=Path)
    c.add_argument('tree', type=Path)
    c.add_argument('--task', required=True)
    c.add_argument('--out', type=Path, required=True)
    r = sub.add_parser('runtime')
    r.add_argument('base', type=Path)
    r.add_argument('--out', type=Path, required=True)
    a = sub.add_parser('assemble')
    a.add_argument('captures', type=Path, nargs='+')
    a.add_argument('--runtime', type=Path, required=True)
    a.add_argument('--stage', type=Path, required=True)
    a.add_argument('--lock', type=Path, required=True)
    n = sub.add_parser('pin')
    n.add_argument('--lock', type=Path, required=True)
    n.add_argument('--revision', required=True)
    args = p.parse_args()

    if args.command == 'capture':
        files, absolute = capture(args.base, args.tree)
        args.out.write_text(json.dumps({'task': args.task, 'tree': str(args.tree.resolve()), 'files': files,
                                        'absolute_paths': absolute}, indent=1, sort_keys=True) + '\n')
        print(f'{args.task}: {len(files)} files, {sum(f["size_bytes"] for f in files.values()) / 1e9:.2f} GB, '
              f'{len(absolute)} with an absolute path{": " + ", ".join(absolute[:5]) if absolute else ""}')
    elif args.command == 'runtime':
        root = args.base / 'cache/asset_downloads'
        files = {path.relative_to(args.base).as_posix(): {'size_bytes': path.stat().st_size, 'sha256': sha256(path)}
                 for path in sorted(root.rglob('*')) if path.is_file()}
        args.out.write_text(json.dumps({'task': 'runtime_g1', 'tree': str(args.base.resolve()), 'files': files},
                                       indent=1, sort_keys=True) + '\n')
        print(f'runtime_g1: {len(files)} archives, {sum(f["size_bytes"] for f in files.values()) / 1e9:.2f} GB')
    elif args.command == 'assemble':
        lock = {'schema_version': 1, 'repository': dict(REPOSITORY, revision=None), 'files': {}, 'tasks': {}}
        source = {}
        for doc in [json.loads(f.read_text()) for f in [*args.captures, args.runtime]]:
            if doc.get('absolute_paths'):
                raise SystemExit(f'{doc["task"]}: files naming the build tree: {doc["absolute_paths"][:5]}')
            lock['tasks'][doc['task']] = sorted(doc['files'])
            for relative, record in doc['files'].items():
                known = lock['files'].setdefault(relative, record)
                if known != record:
                    raise SystemExit(f'{relative}: different content in {doc["task"]} and {source[relative]}')
                source.setdefault(relative, doc['task'])
                target = args.stage / relative
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    os.link(Path(doc['tree']) / relative, target)
        lock['files'] = dict(sorted(lock['files'].items()))
        lock['tasks'] = dict(sorted(lock['tasks'].items()))
        args.lock.write_text(json.dumps(lock, indent=1) + '\n')
        total = sum(f['size_bytes'] for f in lock['files'].values())
        print(f'{len(lock["files"])} files, {total / 1e9:.2f} GB, {len(lock["tasks"])} task lists -> {args.stage}')
    else:
        lock = json.loads(args.lock.read_text())
        lock['repository']['revision'] = args.revision
        args.lock.write_text(json.dumps(lock, indent=1) + '\n')


if __name__ == '__main__':
    main()
