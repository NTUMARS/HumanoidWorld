"""Replace <run>/best by a finished directory, so that an interrupted save never leaves half a checkpoint there."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil


def publish(staging, run_dir, step, nmse, **extra):
    staging, best = Path(staging), Path(run_dir) / 'best'
    (staging / 'best.json').write_text(json.dumps(dict(step=int(step), nmse=float(nmse), **extra), indent=2) + '\n')
    shutil.rmtree(best, ignore_errors=True)
    os.replace(staging, best)
    print(f'[hb] step {step}: lowest action nMSE so far ({nmse:.5f}) -> {best}', flush=True)


def write_stop(run_dir, record):
    (Path(run_dir) / 'early_stop.json').write_text(json.dumps(record, indent=2) + '\n')
    print(f'[hb] early stop at step {record["stopped_at_step"]}: {record["rule"]}', flush=True)
