"""Replace Git LFS pointers under the given paths by their content (`git lfs pull --include`); a task YAML's prepare
step. Files that already hold their content are left alone, so a checkout without Git works once they are in place.

    .venv_sim/bin/python evaluation/lfs_pull.py assets/objects/project/wood_brick_001 assets/objects/project/wood_cube_001
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POINTER = b'version https://git-lfs.github.com/spec/v1'


def pointers(paths):
    return [p for path in paths for p in sorted((ROOT / path).rglob('*') if (ROOT / path).is_dir() else [ROOT / path])
            if p.is_file() and p.stat().st_size < 1024 and p.read_bytes().startswith(POINTER)]


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit(__doc__)
    missing = pointers(paths)
    if not missing:
        print(f'LFS content present: {" ".join(paths)}')
        return
    include = ','.join(f'{p.rstrip("/")}/**' if (ROOT / p).is_dir() else p for p in paths)
    try:
        subprocess.run(['git', 'lfs', 'pull', '--include', include], cwd=ROOT, check=True)
    except (OSError, subprocess.CalledProcessError) as error:
        sys.exit(f'{len(missing)} Git LFS pointers ({missing[0].relative_to(ROOT)} ...) and `git lfs pull` failed: {error}')
    left = pointers(paths)
    if left:
        sys.exit(f'still LFS pointers after git lfs pull: {", ".join(str(p.relative_to(ROOT)) for p in left)}')
    print(f'LFS content pulled: {len(missing)} files')


if __name__ == '__main__':
    main()
