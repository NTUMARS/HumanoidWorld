"""end_crop.py: the end of an a9 episode in the dataset that is delivered. Nothing inside an episode is removed.

The complete video shows the about 2 s of holding the pedal in full; the delivered version has the
long standstill at the end cut, handled as the start is (the 5 s of stable standing are before the first frame, 10
standing frames are kept). The audit against data/b6-pedal-bin of ntumars/HumanoidWorld found the whole body still for 1 s and
more at the end of 101 of 111 passes (median 2.07 s), where b6's episodes end in motion and no pause over 1 s is allowed
anywhere.

An episode is cut after the first KEEP frames of rest on the pedal: the first frame, with the lid at LID_DEG or more,
from which KEEP consecutive frames are a whole-body pause (a9_pauses.PAUSE: every joint, the
fingers, the pelvis, the torso, the wrists, the bin, lid and pedal within their ranges). The frames from the first to
that cut are kept as recorded: the walk, the press, the lid fully open, the foot on the pedal, KEEP still frames.

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/end_crop.py <run dir> --out <cropped run dir>
    bash scripts/hb.sh export --run-dir <cropped run dir> --out-dir <dataset dir>
    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/end_crop.py --annotate <cropped run dir> <dataset dir>

<run dir>: an assembled run (tools/assemble.py: episodes/<seed>, seed.txt), every pass with its rendered views. The
cropped run holds, per episode, the first frames of frames.jsonl and states.jsonl, the records as they are (result.json
with the recording's frame count and last frame as cut, and the cut under ``end_crop``) and every view's video cut to
the same frames (ego_view, chest, left, review; decoded and encoded again by the exporter's own transcoder, the
renders have B frames), with seed.txt and end_crop.jsonl (one line per episode). --annotate, after the export: the
cuts into the dataset's meta/end_crop.jsonl by episode index, and ``trimmed_trailing_frames`` into every row of
meta/sim_episodes.jsonl.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[5]
sys.path[:0] = [str(REPO/'src'), str(Path(__file__).resolve().parent)]
import a9_pauses  # noqa: E402

KEEP, LID_DEG, FPS = 10, 80., 30
VIEWS = ('ego_view', 'chest', 'left', 'review')
RECORDS = ('qa.json', 'metadata.json', 'cameras.json')


def end_frame(frames, body_q, labels, keep=KEEP, lid_deg=LID_DEG) -> dict:
    """Where the episode is cut: ``end`` (frames [0, end) are kept), the frame the rest starts at, the frames the lid
    reaches 45 deg and ``lid_deg`` at, and the still tail of the recording as it is and as cut (frames). Without a
    rest of ``keep`` frames after the lid is open the episode is kept whole (``rest`` None)."""
    scaled = a9_pauses.scaled_state(frames, body_q, labels)
    n = len(scaled)
    lid = np.abs(np.degrees([f['articulation_q'][a9_pauses.LID] for f in frames[:n]]))
    opened, full = np.flatnonzero(lid >= 45.), np.flatnonzero(lid >= lid_deg)
    rest = None
    if len(full):
        rest = next((i for i in range(int(full[0]), n - keep + 1) if a9_pauses._reach(scaled, i, n) - i >= keep), None)
    end = n if rest is None else rest + keep

    def tail(stop):  # the frames at the end of [0, stop) that are one whole-body pause
        k = stop - 1
        low = high = scaled[k]
        while k > 0:
            low, high = np.minimum(low, scaled[k - 1]), np.maximum(high, scaled[k - 1])
            if np.max(high - low) > 1:
                break
            k -= 1
        return stop - k

    return dict(source_frames=n, end=end, removed_frames=n - end, rest_frame=rest,
                lid_45_frame=int(opened[0]) if len(opened) else None,
                lid_full_frame=int(full[0]) if len(full) else None, still_tail_frames_source=tail(n),
                still_tail_frames=tail(end), lid_end_deg=round(float(lid[end - 1]), 1), keep_frames=keep,
                lid_deg=lid_deg)


def crop(run: Path, out: Path, keep: int) -> None:
    from humanoid_newton.collect import lerobot_export as export
    from humanoid_newton.rendering.episode_render import read_episode
    seeds = [int(s) for s in (run/'seed.txt').read_text().split()]
    (out/'episodes').mkdir(parents=True, exist_ok=True)
    records = []
    for seed in seeds:
        source, target = (run/'episodes'/str(seed)).resolve(), out/'episodes'/str(seed)
        lines = (source/'frames.jsonl').read_text().splitlines(keepends=True)
        frames = [json.loads(line) for line in lines]
        meta, _, body_q = read_episode(source)
        cut = end_frame(frames, body_q, meta['body_labels'], keep)
        end = cut['end']
        target.mkdir(parents=True, exist_ok=True)
        (target/'frames.jsonl').write_text(''.join(lines[:end]))
        (target/'states.jsonl').write_text(''.join((source/'states.jsonl').read_text().splitlines(keepends=True)[:end]))
        for name in RECORDS:
            if (source/name).exists():
                shutil.copyfile(source/name, target/name)
        result = json.loads((source/'result.json').read_text())
        last = frames[end - 1]
        recording = dict(result.get('recording') or {})
        recording.update(frames=end, g1_debug_frames=min(end, recording.get('g1_debug_frames', end)),
                         sim_duration_s=last['sim_time_s'],
                         last_frame={key: last[key] for key in ('frame_index', 'sim_time_s', 'physics_step', 'stage')})
        result.update(recording=recording, end_crop=dict(cut, source=str(source)))
        (target/'result.json').write_text(json.dumps(result, indent=1))
        videos = {}
        for view in VIEWS:
            if not (source/f'{view}.mp4').exists():
                continue
            info = export.probe_video(source/f'{view}.mp4')
            if info['frames'] != cut['source_frames']:
                raise SystemExit(f"{source}/{view}.mp4: {info['frames']} frames for {cut['source_frames']} recorded")
            export._transcode(source/f'{view}.mp4', target/f'{view}.mp4', start=0, length=end, width=info['width'],
                              height=info['height'], fps=FPS)
            videos[view] = end
        records.append(dict(seed=seed, **cut, source=str(source), videos=sorted(videos)))
        print(f"{seed}: {cut['source_frames']} -> {end} frames ({cut['removed_frames']} cut), still at the end "
              f"{cut['still_tail_frames_source']} -> {cut['still_tail_frames']} frames, lid {cut['lid_end_deg']} deg"
              + ('' if cut['rest_frame'] is not None else '  NO REST FOUND: kept whole'))
    (out/'seed.txt').write_text(' '.join(str(s) for s in sorted(seeds)) + ' ')
    (out/'end_crop.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in sorted(records, key=lambda r: r['seed'])))
    if (run/'passes.json').exists():
        shutil.copyfile(run/'passes.json', out/'passes.json')
    kept, total = sum(r['end'] for r in records), sum(r['source_frames'] for r in records)
    tails = [r['still_tail_frames'] for r in records]
    print(f'{len(records)} episodes: {kept} of {total} frames kept ({100*(1 - kept/total):.1f} % cut); still at the '
          f'end '
          f'{min(tails)/FPS:.2f}-{max(tails)/FPS:.2f} s; kept whole (no rest found): '
          f"{sum(r['rest_frame'] is None for r in records)}")


def annotate(run: Path, dataset: Path) -> None:
    cuts = {r['seed']: r for r in map(json.loads, (run/'end_crop.jsonl').read_text().splitlines())}
    path = dataset/'meta'/'sim_episodes.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    out = []
    for row in rows:
        cut = cuts[int(row['seed'])]
        if cut['end'] != row['length']:
            raise SystemExit(f"seed {row['seed']}: the dataset has {row['length']} frames, the cut {cut['end']}")
        row['trimmed_trailing_frames'] = cut['removed_frames']
        out.append(dict(episode_index=row['episode_index'], **{k: v for k, v in cut.items() if k != 'source'}))
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    (dataset/'meta'/'end_crop.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in out))
    print(f'{len(out)} episodes annotated in {dataset}/meta (end_crop.jsonl, sim_episodes.jsonl)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='the assembled run directory (with --annotate: the cropped one)')
    parser.add_argument('dataset', type=Path, nargs='?', help='with --annotate: the exported dataset directory')
    parser.add_argument('--out', type=Path, help='the cropped run directory to write')
    parser.add_argument('--keep', type=int, default=KEEP, help='still frames kept at the end')
    parser.add_argument('--annotate', action='store_true', help='write the cuts into an exported dataset')
    args = parser.parse_args()
    if args.annotate:
        if args.dataset is None:
            parser.error('--annotate needs the dataset directory')
        annotate(args.run, args.dataset)
    elif args.out is None:
        parser.error('--out is required')
    else:
        crop(args.run, args.out, args.keep)


if __name__ == '__main__':
    main()
