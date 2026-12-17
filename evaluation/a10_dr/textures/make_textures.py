"""Procedural, tileable floor textures for the A10 A3 floor-texture condition (deterministic, 1024 px).

The registered polyhaven / ambientCG floor maps in this checkout are git-LFS pointers, so the A3
overlays use these generated maps (plus the one real ambientCG map, Rubber004). Re-running this
script reproduces the files byte for byte (fixed seeds, PNG without timestamps).
"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

N = 1024


def periodic_noise(rng, scale_px, n=N):
    """Tileable smooth noise in [0, 1]: white noise low-passed in the Fourier domain (periodic)."""
    white = rng.standard_normal((n, n))
    f = np.fft.fftfreq(n)
    radius = np.sqrt(f[:, None] ** 2 + f[None, :] ** 2)
    smooth = np.real(np.fft.ifft2(np.fft.fft2(white) * np.exp(-(radius * scale_px) ** 2)))
    smooth -= smooth.min()
    return smooth / max(smooth.max(), 1e-9)


def rgb(img):
    return Image.fromarray(np.clip(img * 255, 0, 255).astype(np.uint8), 'RGB')


def wood_planks(rng):
    y, x = np.mgrid[0:N, 0:N] / N
    rows = 8
    plank = np.floor(y * rows).astype(int)
    shift = rng.random(rows)[plank]
    grain = periodic_noise(rng, 4.) * .5 + .5 * np.sin(2 * np.pi * (y * rows * 6 + 3 * periodic_noise(rng, 40.)))
    tone = rng.uniform(.8, 1.15, rows)[plank]
    base = np.stack([.55, .36, .2])[None, None] * (tone * (.75 + .25 * grain))[..., None]
    seam_y = (y * rows) % 1 < .012
    seam_x = ((x + shift) * 2) % 1 < .006
    base[seam_y | seam_x] *= .35
    return rgb(base)


def checker_tiles(rng):
    y, x = np.mgrid[0:N, 0:N] / N
    tiles = 4
    check = ((np.floor(x * tiles) + np.floor(y * tiles)) % 2).astype(float)
    colour = np.where(check[..., None] > 0, np.array([.92, .91, .88]), np.array([.08, .08, .09]))
    colour = colour * (.93 + .07 * periodic_noise(rng, 30.))[..., None]
    grout = ((x * tiles) % 1 < .015) | ((y * tiles) % 1 < .015)
    colour[grout] = [.55, .55, .52]
    return rgb(colour)


def terracotta_tiles(rng):
    y, x = np.mgrid[0:N, 0:N] / N
    tiles = 5
    idx = (np.floor(x * tiles) * 7 + np.floor(y * tiles) * 13).astype(int) % 25
    tone = rng.uniform(.85, 1.1, 25)[idx]
    colour = np.array([.72, .36, .2])[None, None] * (tone * (.85 + .15 * periodic_noise(rng, 20.)))[..., None]
    grout = ((x * tiles) % 1 < .02) | ((y * tiles) % 1 < .02)
    colour[grout] = [.78, .74, .66]
    return rgb(colour)


def concrete(rng):
    n = .55 * periodic_noise(rng, 60.) + .3 * periodic_noise(rng, 12.) + .15 * periodic_noise(rng, 3.)
    colour = np.array([.5, .5, .48])[None, None] * (.75 + .5 * n)[..., None]
    return rgb(colour)


def blue_carpet(rng):
    n = .6 * periodic_noise(rng, 2.) + .4 * periodic_noise(rng, 25.)
    colour = np.array([.12, .2, .45])[None, None] * (.7 + .6 * n)[..., None]
    return rgb(colour)


def white_marble(rng):
    y, x = np.mgrid[0:N, 0:N] / N
    turb = periodic_noise(rng, 50.) * 2 + periodic_noise(rng, 15.)
    veins = np.abs(np.sin(2 * np.pi * (x * 2 + y * 2 + turb * 1.2))) ** .25
    colour = np.array([.93, .92, .9])[None, None] * (.55 + .45 * veins)[..., None]
    colour[..., 2] *= 1.02
    return rgb(colour)


TEXTURES = dict(wood_planks=(wood_planks, 11), checker_tiles=(checker_tiles, 12), terracotta_tiles=(terracotta_tiles, 13),
                concrete=(concrete, 14), blue_carpet=(blue_carpet, 15), white_marble=(white_marble, 16))

if __name__ == '__main__':
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for name, (fn, seed) in TEXTURES.items():
        fn(np.random.default_rng(seed)).save(out / f'{name}.png', optimize=False)
        print(out / f'{name}.png')
