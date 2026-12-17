"""Per-frame check of a9's training views (ego_view.mp4, chest.mp4) for frames rendered without the Gaussian splats
(the renderer's flat gray background, 162): b6's check (evaluation/runners/task_data/b6/tools/splat_check.py) with a texture condition.

b6's condition (a pixel near that gray with equal channels, more than 30 % of the frame) reads a9's chest view as
splatless: without b6's cart the chest camera faces the partition wall behind the bin, whose scan is a light gray near
162 (38-40 % of the frame at the press stance, smokes 20261119_225833, _234234). The missing-splat background is one
flat value; the wall's gray spreads over 20 levels (151..173, at most 3 % of the frame on any one). So the measure here
is the share of the frame on the fullest three neighbouring gray levels among those pixels: 9 % for the wall's worst
frame, at least b6's 51-87 % for a frame without splats (flat nearly everywhere).

usage: PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a9/tools/splat_check.py <episode or review dir> [...]
Prints per video: frames, the worst flat-gray fraction (and b6's looser count), the gray frames and their span.
Exit code 1 if any video has a gray frame."""
import sys
from pathlib import Path

import numpy as np

GRAY, GRAY_FRACTION, GRAY_RANGE = 162, .3, 30  # gray levels GRAY +- GRAY_RANGE are searched for the flat value
VIEWS = ('ego_view', 'chest')


def gray_fractions(image):
    """(flat gray, b6's loose gray) fractions of an RGB frame: the frame's share on the fullest three neighbouring
    levels of its gray pixels (equal channels within 4 levels), and b6's count of pixels within 12 levels of GRAY."""
    a = image.astype(int)
    equal = (np.abs(a[..., 0] - a[..., 1]) < 4) & (np.abs(a[..., 1] - a[..., 2]) < 4)
    loose = equal & (np.abs(a[..., 0] - GRAY) < 12)
    levels = a[..., 0][equal & (np.abs(a[..., 0] - GRAY) <= GRAY_RANGE)]
    counts = np.bincount(levels - (GRAY - GRAY_RANGE), minlength=2*GRAY_RANGE + 1)
    flat = np.convolve(counts, np.ones(3, int), 'same').max()/a[..., 0].size
    return float(flat), float(loose.mean())


def splatless(image) -> bool:
    return gray_fractions(image)[0] > GRAY_FRACTION


def check(path):
    import av
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        rate = float(stream.average_rate)
        values = [gray_fractions(frame.to_ndarray(format='rgb24')) for frame in container.decode(video=0)]
    flat = np.array([v[0] for v in values])
    bad = np.flatnonzero(flat > GRAY_FRACTION)
    return dict(frames=len(values), worst=float(flat.max()), worst_loose=float(max(v[1] for v in values)),
                gray_frames=int(len(bad)), span_s=None if not len(bad) else (bad[0]/rate, (bad[-1] + 1)/rate))


def main():
    failed = 0
    for directory in map(Path, sys.argv[1:]):
        for view in VIEWS:
            path = directory/f'{view}.mp4'
            if not path.exists():
                print(f'MISSING {path}')
                failed += 1
                continue
            r = check(path)
            failed += r['gray_frames'] > 0
            span = '' if r['span_s'] is None else f", {r['span_s'][0]:.1f}-{r['span_s'][1]:.1f} s"
            print(f"{'GRAY' if r['gray_frames'] else 'ok  '} {directory} {view}.mp4: {r['frames']} frames, worst flat gray "
                  f"{100*r['worst']:.0f} % (loose {100*r['worst_loose']:.0f} %), gray frames {r['gray_frames']}{span}")
    print(f'{failed} videos with gray frames')
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
