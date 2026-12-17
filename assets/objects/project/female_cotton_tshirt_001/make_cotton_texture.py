"""Generate a small, tileable unbleached-cotton color texture."""

from pathlib import Path

import numpy as np
from PIL import Image


size = 128
y, x = np.mgrid[:size, :size]
rng = np.random.default_rng(7)

# Crossing yarns give the material a subtle weave without high-frequency
# detail that would shimmer in the real-time Newton viewer.
warp = np.cos(2.0 * np.pi * x / 8.0) ** 8
weft = np.cos(2.0 * np.pi * y / 8.0) ** 8
weave = 6.0 * (warp + weft - np.mean(warp + weft))
grain = rng.normal(0.0, 1.4, (size, size))
brightness = weave + grain

base = np.array([223.0, 214.0, 196.0])
image = np.clip(base[None, None, :] + brightness[:, :, None], 0, 255).astype(np.uint8)
destination = Path(__file__).with_name("cotton_weave.png")
Image.fromarray(image, mode="RGB").save(destination)
print(destination)
