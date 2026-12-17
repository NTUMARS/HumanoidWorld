"""Check the OVRTX caches render the A3/A7 kitchen as published, before a batch starts.

With an empty OVRTX 0.5.1 cache, the first compile of the kitchen's textured materials (the cabinet fronts and the
refrigerator) sometimes lands on the fallback material: those surfaces render about 25 % darker for the whole run,
and the driver shader cache keeps that state for every later run (RTX 4090 / driver 570.124.04: about
half of the cold compiles; a good cache stays good, a bad one stays bad). The NVIDIA driver keeps one cache file per
concurrently running renderer process (cache/nv_shadercache/vulkan/GLCache/*/*/*.bin): a second live-camera process
does not read the first one's file but compiles into its own, from scratch, mid-episode (outlasting the 300 s frame
timeout with two workers compiling at once) and with the same chance of the fallback state. The published results
were rendered from caches that held good pipelines for every concurrent renderer.

This check prepares ``slots`` verified driver-cache files, one per concurrent renderer of the batch (the queue's
--workers; HB_RENDER_SLOTS raises it when several suites share the cache). For each slot it starts a holder process
that renders a recorded A3 episode and a recorded A7 episode (render_probe/: frame 0 and every 2 s, so the opened
fridge and the cabinet interior compile too) through the evaluation's own live cameras and compares frame 0 of each
with the published reference (160 x 120, mean absolute difference on 0-255; good 1-11, fallback 15-23). A passing
holder stays alive so the next holder gets a new cache file; a failing one exits and the file it wrote is deleted
before it is tried again. The pass is stamped in the cache directory with the OVRTX version, GPU driver and slot
count, so later batches with no more workers return at once.

    .venv_sim/bin/python -m evaluation.task_suites.render_check --slots 2   # run_suite calls it before the queue
"""
import argparse
import fcntl
import json
import multiprocessing as mp
import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import traceback

import numpy as np

# As eval_queue runs every rollout (threaded USD parsing aborts the live-camera stage build); before pxr loads.
os.environ.setdefault('PXR_WORK_THREAD_LIMIT', '1')
os.environ.setdefault('A3_CASE_JSON', json.dumps({'variant': {'kind': 'normal'}}))  # the ordinary A3 cameras

PROBES = Path(__file__).with_name('render_probe')
VIEWS = ('ego_view', 'chest')
# Both views of both probes must stay below this. RTX 4090 / driver 595.71.05 renders A3 in the dark state on every
# cold compile (5 of 5: ego 11.3, chest 14.7; cabinet fronts and refrigerator 25 % darker, the rest
# within 1-3 of the reference), which the earlier threshold of 15 let through.
THRESHOLD = 12.
COLD_TIMEOUT_S = 3600.  # a cold cache compiles the live-camera pipelines on the first frames (8-20 min observed)
A7_DOOR = '/World/envs/env_0/objects/lower_cabinets_left_3/right_door'
GENERATED = ('DerivedDataCache', 'nv_shadercache', 'texturecache')
STAMP = 'hb_render_check.json'


def cache_dir() -> Path:
    import ovrtx
    return (Path(ovrtx.__file__).parent / 'bin' / 'cache').resolve()


def environment() -> dict:
    from importlib.metadata import version
    card = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0] or '0'
    gpu = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader', '-i', card],
                         capture_output=True, text=True).stdout.strip()
    return {'ovrtx': version('ovrtx'), 'ovstage': version('ovstage'), 'gpu': gpu}


def render_probe(task, directory: Path) -> dict:
    """Frame 0 of the probe as the evaluation's live cameras render it in this process, 160 x 120 per view."""
    from PIL import Image
    probe = PROBES / f'{task.lower()}_live'
    metadata = json.loads((probe / 'metadata.json').read_text())
    frames = json.loads((probe / 'body_q.json').read_text())
    if task == 'A3':
        from evaluation.task_suites.a3.clean_live_cameras import LiveCameras
        cameras = LiveCameras(directory, metadata, dict(body_q=frames[0]), steps_per_frame=1)
    else:
        from evaluation.task_suites.a7.live_cameras import LiveCameras
        cameras = LiveCameras(directory, metadata, dict(body_q=frames[0]), A7_DOOR, steps_per_frame=2)
    try:
        images = [cameras.render(dict(index=k, body_q=body_q)) for k, body_q in enumerate(frames)]
    finally:
        cameras.close()
    return {view: Image.fromarray(np.asarray(images[0][view], np.uint8)).resize((160, 120), Image.BILINEAR)
            for view in VIEWS}


def differences(task, images) -> dict:
    from PIL import Image
    probe = PROBES / f'{task.lower()}_live'
    return {view: float(np.abs(np.asarray(images[view], np.float32) - np.asarray(
        Image.open(probe / f'reference_{view}.png').convert('RGB'), np.float32)).mean()) for view in VIEWS}


def _holder(work, results, release):
    """One renderer process: both probes, report, then keep the driver cache file open until released.

    ``release`` is the child end of a Pipe: recv() returns (or raises EOFError) when the parent sends or closes.
    A multiprocessing Event is not used: Event.set() waits for every waiter to acknowledge and hung with four
    holders."""
    try:
        result = {task: differences(task, render_probe(task, Path(work) / task)) for task in ('A3', 'A7')}
        results.put(('done', result))
    except BaseException:
        results.put(('error', traceback.format_exc()))
        return
    try:
        release.recv()
    except EOFError:
        pass


def _slot_files(cache: Path) -> dict:
    root = cache / 'nv_shadercache'
    return {p: (p.stat().st_mtime_ns, p.stat().st_size) for p in root.rglob('*') if p.is_file()} if root.is_dir() else {}


def ensure(slots: int = 2, attempts: int = 4, force: bool = False) -> dict:
    cache = cache_dir()
    if not (cache / 'shadercache').is_dir():
        raise FileNotFoundError(f'{cache}/shadercache: the OVRTX package ships it; reinstall ovrtx')
    env = environment()
    with open(cache / '.hb_render_check.lock', 'w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # one cold compile per cache, before any rollout renders
        stamp = cache / STAMP
        if not force and stamp.is_file():
            record = json.loads(stamp.read_text())
            if record.get('environment') == env and record.get('slots', 0) >= slots:
                return record
        for name in GENERATED:  # every driver cache file below is then one of the verified holders'
            shutil.rmtree(cache / name, ignore_errors=True)
        stamp.unlink(missing_ok=True)
        context = mp.get_context('spawn')
        holders, history = [], []  # (process, parent end of its release pipe)
        with tempfile.TemporaryDirectory(prefix='hb_render_check_') as work:
            try:
                for slot in range(slots):
                    for attempt in range(1, attempts + 1):
                        before = _slot_files(cache)
                        results = context.Queue()
                        release, child_end = context.Pipe()
                        process = context.Process(target=_holder, daemon=True,
                                                  args=(f'{work}/{slot}_{attempt}', results, child_end))
                        process.start()
                        child_end.close()
                        try:
                            kind, payload = results.get(timeout=COLD_TIMEOUT_S)
                        except queue.Empty:
                            kind, payload = 'error', f'no result in {COLD_TIMEOUT_S:.0f} s'
                        if kind == 'error':
                            raise RuntimeError(f'render check renderer failed:\n{payload}')
                        ok = all(max(d.values()) < THRESHOLD for d in payload.values())
                        history.append({'slot': slot, 'attempt': attempt, 'mean_abs_difference': payload, 'ok': ok})
                        print(f'render check slot {slot + 1}/{slots} attempt {attempt}: {payload} -> '
                              f'{"ok" if ok else "fallback materials; discarding this cache file"}', flush=True)
                        if ok:
                            holders.append((process, release))
                            break
                        process.kill()  # its cache file is discarded below
                        process.join()
                        release.close()
                        for path, state in _slot_files(cache).items():
                            if before.get(path) != state:
                                path.unlink(missing_ok=True)
                    else:
                        raise RuntimeError(f'OVRTX does not render the A3/A7 kitchen as published after {attempts} '
                                           f'attempts for cache slot {slot + 1} ({env}); {history}')
            finally:
                for process, release in holders:
                    try:
                        release.send('exit')
                    except OSError:
                        pass
                for process, release in holders:
                    process.join(timeout=120)
                    if process.is_alive():  # the driver writes its cache file while rendering, not only at exit
                        process.kill()
                        process.join()
                    release.close()
        record = {'environment': env, 'slots': slots, 'threshold': THRESHOLD, 'history': history}
        stamp.write_text(json.dumps(record, indent=1) + '\n')
        return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--slots', type=int, default=2, help='Concurrent renderers of the batch (queue --workers)')
    parser.add_argument('--attempts', type=int, default=4)
    parser.add_argument('--force', action='store_true', help='Prepare the slots even when the cache is stamped')
    parser.add_argument('--write-reference', choices=('A3', 'A7'),
                        help='Maintainers: store this task probe\'s frame 0 as the reference (published renderer only)')
    args = parser.parse_args()
    # This preflight runs before eval_queue assigns GPUs. Match its first rollout
    # worker before importing OVRTX or spawning any renderer processes.
    cards = [c for c in os.environ.get('HB_ROLLOUT_GPUS', '').split(',') if c]
    if cards:
        os.environ['CUDA_VISIBLE_DEVICES'] = cards[0]
    if args.write_reference:
        with tempfile.TemporaryDirectory(prefix='hb_render_reference_') as work:
            images = render_probe(args.write_reference, Path(work))
        for view, image in images.items():
            image.save(PROBES / f'{args.write_reference.lower()}_live' / f'reference_{view}.png', optimize=True)
        return 0
    slots = max(args.slots, int(os.environ.get('HB_RENDER_SLOTS', 0) or 0))
    print(json.dumps(ensure(slots, args.attempts, args.force)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
