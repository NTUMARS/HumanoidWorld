"""Which step is the best one so far, and when to stop (decided from the in-training MSE alone).

* Full checkpoints are written only at the planned steps (about 60 %, about 80 %, last; steps.py).
* Best checkpoint: after half of the planned steps, every new lowest nMSE replaces `<run>/best` (weights only).
* Early stop: measurements during the learning-rate warm-up are ignored; the run stops when `patience` consecutive
  measurements (6 x 250 = 1500 steps) did not go below the lowest one before them, and never before the first planned
  checkpoint exists. Keep `best` of such a run.

The nMSE is summed over all ranks before it gets here, so every rank takes the same decision.
"""
from __future__ import annotations

from collections import namedtuple
import json
import math
from pathlib import Path

Decision = namedtuple('Decision', 'best stop')


class Monitor:
    def __init__(self, save_steps, max_steps, warmup_steps, patience=6, early_stop=True, best_after=None):
        self.save_steps = sorted(int(s) for s in save_steps)
        self.max_steps, self.warmup_steps, self.patience = int(max_steps), int(warmup_steps), int(patience)
        self.early_stop = bool(early_stop)
        self.best_after = self.max_steps // 2 if best_after is None else int(best_after)
        self.lowest = self.best = None  # (nmse, step): after the warm-up / among the steps that may become `best`
        self.stale = 0
        self.last_step = 0

    def update(self, step, nmse):
        step, nmse = int(step), float(nmse)
        if not math.isfinite(nmse):
            raise ValueError(f'nMSE {nmse} at step {step}')
        self.last_step = step
        if step > self.warmup_steps:
            if self.lowest is None or nmse < self.lowest[0]:
                self.lowest, self.stale = (nmse, step), 0
            else:
                self.stale += 1
        best = step > self.best_after and (self.best is None or nmse < self.best[0])
        if best:
            self.best = (nmse, step)
        stop = (self.early_stop and self.stale >= self.patience and self.save_steps[0] < step < self.max_steps)
        return Decision(best, stop)

    def replay(self, path, before):
        """Restore the state of an interrupted run from its log; a later line for the same step replaces an earlier."""
        path, rows = Path(path), {}
        for line in path.read_text(encoding='utf-8').splitlines() if path.is_file() else []:
            row = json.loads(line)
            if 'nmse' in row and int(row['step']) < before:
                rows[int(row['step'])] = float(row['nmse'])
        for step in sorted(rows):
            self.update(step, rows[step])
        return len(rows)

    def is_planned(self, step):
        return int(step) in self.save_steps or int(step) == self.max_steps

    def stop_record(self, step):
        return dict(rule=f'{self.patience} consecutive measurements without a new lowest nMSE, warm-up '
                         f'({self.warmup_steps} steps) excluded', stopped_at_step=int(step), planned_steps=self.max_steps,
                    lowest=dict(nmse=self.lowest[0], step=self.lowest[1]),
                    best_checkpoint=None if self.best is None else dict(nmse=self.best[0], step=self.best[1]))
