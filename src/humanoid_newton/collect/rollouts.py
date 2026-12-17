"""Rollout log: one Markdown table row per finished ``hb smoke`` or ``hb collect`` in
``evaluation/runners/task_data/<task>/rollouts.md``.

The task folder holds the task's status page (``README.md``), this log and the dated reports, all tracked; the evidence
folders ``evaluation/runners/task_data/<task>/<rollout_id>/`` beside them are git-ignored.
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import subprocess

REPO_ROOT = Path(__file__).resolve().parents[3]
TASKS_DIR = REPO_ROOT / 'evaluation' / 'runners' / 'task_data'
ROLLOUTS_FILE = 'rollouts.md'
HEADER = """# {task}: rollouts

One row per rollout, oldest first. `hb smoke` and `hb collect` append their row when they finish; add other runs by
hand. Evidence folders beside this file are local (git-ignored); the task's status page is README.md.

| date | rollout | command | commit | seeds / levels | result | evidence |
| --- | --- | --- | --- | --- | --- | --- |
"""


def git_commit(root: Path = REPO_ROOT) -> str:
    """Short HEAD hash, ``(dirty)`` when tracked files differ from it; ``unknown`` without git."""
    try:
        head = subprocess.run(['git', 'rev-parse', '--short=8', 'HEAD'], cwd=root, capture_output=True, text=True,
                              timeout=30, check=True).stdout.strip()
        dirty = subprocess.run(['git', 'status', '--porcelain', '--untracked-files=no'], cwd=root,
                               capture_output=True, text=True, timeout=60, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 'unknown'
    return f'{head} (dirty)' if dirty else head


def repo_path(path) -> str:
    """``path`` relative to the repository when inside it (else absolute), as a folder: ``evaluation/runners/task_data/x/y/``."""
    path = Path(path).resolve()
    try:
        text = path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        text = path.as_posix()
    return text.rstrip('/') + '/'


def append_rollout(task_id: str, rollout_id: str, command: str, seeds: str, result: str, evidence, *,
                   when: datetime | None = None) -> Path:
    """Append one row to ``TASKS_DIR/<task>/rollouts.md``, creating the file with its header; returns the file."""
    path = TASKS_DIR / task_id / ROLLOUTS_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_text(HEADER.format(task=task_id))
    cells = [f'{when or datetime.now():%Y-%m-%d}', rollout_id, f'`{command}`', git_commit(), seeds, result,
             f'`{repo_path(evidence)}`']
    lead = '' if path.read_bytes().endswith(b'\n') else '\n'
    with path.open('a') as handle:
        handle.write(lead + '| ' + ' | '.join(str(cell).replace('|', '\\|').replace('\n', ' ') for cell in cells)
                     + ' |\n')
    return path
