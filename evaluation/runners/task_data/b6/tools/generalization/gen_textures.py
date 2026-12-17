"""Procedural floor textures for the b6 generalization suite's A3 (the catalog's floor material images are
uninstalled LFS pointers): 1024 x 1024 sRGB PNGs, one texture tile = 1 m of floor (b6_generalization FLOOR_TILE_M).
wood_floor: 6 planks of 16.7 cm with grain and per-plank tone; tiles: 2 x 2 light stone tiles of 50 cm with grout;
carpet: a dark red short-pile carpet. Deterministic (fixed seeds).

    python evaluation/runners/task_data/b6/tools/generalization/gen_textures.py cache/b6_generalization/textures
(b6_gen_eval.py runs it on first use.)
"""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

N = 1024


def wood(rng):
    img = np.zeros((N, N, 3), np.float32)
    planks = 6
    w = N//planks
    y = np.arange(N)[:, None].astype(np.float32)
    for k in range(planks):
        base = np.array([0.36, 0.25, 0.16])*rng.uniform(.85, 1.1)
        x = np.arange(w)[None, :].astype(np.float32)
        grain = (np.sin((y*rng.uniform(.10, .16) + np.sin(x*.05 + rng.uniform(0, 6))*1.5)) + 1)/2
        fine = rng.normal(0, .04, (N, w))
        tone = base[None, None, :]*(0.92 + .12*grain[..., None] + fine[..., None])
        img[:, k*w:(k+1)*w] = tone
        img[:, k*w:k*w + 2] *= .55  # seam
        off = int(rng.integers(0, N))  # an end joint per plank
        img[off:off + 2, k*w:(k+1)*w] *= .6
    return img


def tiles(rng):
    img = np.ones((N, N, 3), np.float32)*np.array([0.55, 0.53, 0.50])
    img += rng.normal(0, .025, (N, N, 1))
    blotch = cv2.GaussianBlur(rng.normal(0, .06, (N, N)).astype(np.float32), (0, 0), 12)
    img += blotch[..., None]
    t = N//2
    for i in range(2):
        for j in range(2):
            img[i*t:(i+1)*t, j*t:(j+1)*t] *= rng.uniform(.95, 1.04)
    for k in range(3):
        img[max(k*t - 4, 0):k*t + 4, :] = (0.30, 0.29, 0.28)
        img[:, max(k*t - 4, 0):k*t + 4] = (0.30, 0.29, 0.28)
    return img


def carpet(rng):
    img = np.ones((N, N, 3), np.float32)*np.array([0.30, 0.08, 0.09])
    pile = cv2.GaussianBlur(rng.normal(0, 1, (N, N)).astype(np.float32), (0, 0), 1.2)
    img *= (1 + .18*pile[..., None])
    img *= (1 + .08*cv2.GaussianBlur(rng.normal(0, 1, (N, N)).astype(np.float32), (0, 0), 20)[..., None])
    return img


def write_all(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    # Several suites share these textures. Expose only complete PNGs to readers.
    with TemporaryDirectory(dir=out) as tmp:
        for name, f, seed in (('wood_floor', wood, 1), ('tiles', tiles, 2), ('carpet', carpet, 3)):
            img = np.clip(f(np.random.default_rng(seed)), 0, 1)
            path = Path(tmp) / f'{name}.png'
            if not cv2.imwrite(str(path), (img[..., ::-1]*255 + .5).astype(np.uint8)):
                raise OSError(f'Could not write {path}')
            path.replace(out / path.name)
            print(out / path.name)


def main():
    write_all(sys.argv[1])


if __name__ == '__main__':
    main()
