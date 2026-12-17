"""Allocate task recording directories before launching the operator panel."""
import argparse
import os
from pathlib import Path
import re


def task_directory(datasets: Path, task: str | None = None) -> Path:
    if task is not None and (not re.fullmatch(r'[\w-][\w .-]*', task)
                             or task in {'.', '..'} or task.endswith((' ', '.'))):
        raise ValueError('Task names may only contain letters, digits, spaces, underscores or hyphens, and no path separators')
    datasets.mkdir(parents=True, exist_ok=True)
    if task is not None:
        target = datasets / task
        if target.is_symlink():
            raise ValueError('Task directory must not be a symlink')
        target.mkdir(exist_ok=True)
        return target
    index = 1
    while True:
        target = datasets / f'demo{index}'
        try:
            target.mkdir()
            return target
        except FileExistsError:
            index += 1


def main():
    parser = argparse.ArgumentParser(description='Single-window SONIC simulation; R starts/stops recording')
    parser.add_argument('--record', action='store_true', help='Prepare the task recording directory; press R in the window to start/stop')
    parser.add_argument('--tasks', help='Task name; if omitted, picks demo1, demo2, ...')
    args = parser.parse_args()
    delivery = Path(__file__).resolve().parents[2]
    try:
        output = task_directory(delivery.parent / 'datasets', args.tasks)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    relative_output = os.path.relpath(output, delivery)
    print(f'Recording directory: {relative_output} (relative to the controller folder; R starts, R again stops)', flush=True)
    env = dict(os.environ, NEWTON_CAMERA='1', NEWTON_RECORD_DIR=relative_output)
    os.chdir(delivery)
    os.execvpe('bash', ['bash', str(delivery / 'run_newton_sonic_drive.sh')], env)


if __name__ == '__main__':
    main()
