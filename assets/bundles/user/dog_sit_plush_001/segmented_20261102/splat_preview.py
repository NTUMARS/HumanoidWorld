"""Orthographic CPU Gaussian-splat preview (EWA projection, back-to-front alpha compositing).

Usage: python -I splat_preview.py TOOLS_DIR PLY OUT.png [--removed SRC_PLY REMOVED.npy] [--res M] [--zmin Z] [--flip]
Panels: views from -Y, +X, +Y, -X and from above; optional red overlay of removed splats.
"""
import argparse
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation

ap = argparse.ArgumentParser()
ap.add_argument("tools")
ap.add_argument("ply")
ap.add_argument("out")
ap.add_argument("--removed", nargs=2)
ap.add_argument("--res", type=float, default=0.001)
ap.add_argument("--zmin", type=float, help="keep only splats above this source z (close-up)")
ap.add_argument("--flip", action="store_true", help="rotate 180 deg about X (show a hanging object upright)")
args = ap.parse_args()
sys.path.insert(0, args.tools)
import gsply


def load(path, idx=None):
    _, d = gsply.read(path)
    if idx is not None:
        d = d[idx]
    R = Rotation.from_quat(np.stack([d["rot_1"], d["rot_2"], d["rot_3"], d["rot_0"]], 1)).as_matrix()
    S = gsply.scale(d)
    cov = np.einsum("nij,nj,nkj->nik", R, S ** 2, R)
    return gsply.xyz(d), cov, gsply.rgb(d), gsply.alpha(d)


p, cov, col, alp = load(args.ply)
if args.removed:
    rp, rcov, _, ralp = load(args.removed[0], np.load(args.removed[1]))
    p, cov = np.concatenate([p, rp]), np.concatenate([cov, rcov])
    col = np.concatenate([col, np.tile([1.0, 0.0, 0.0], (len(rp), 1))])
    alp = np.concatenate([alp, ralp])
if args.zmin is not None:
    k = p[:, 2] > args.zmin
    p, cov, col, alp = p[k], cov[k], col[k], alp[k]
if args.flip:
    F = np.diag([1.0, -1.0, -1.0])
    p, cov = p @ F.T, F @ cov @ F.T
centre = (p.min(0) + p.max(0)) / 2
p = p - centre

# camera axes (right, up, toward-viewer) for each panel
VIEWS = {"front (-Y)": ([1, 0, 0], [0, 0, 1], [0, -1, 0]), "right (+X)": ([0, 1, 0], [0, 0, 1], [1, 0, 0]),
         "back (+Y)": ([-1, 0, 0], [0, 0, 1], [0, 1, 0]), "left (-X)": ([0, -1, 0], [0, 0, 1], [-1, 0, 0]),
         "top (+Z)": ([1, 0, 0], [0, 1, 0], [0, 0, 1])}
half = np.abs(p).max() + 0.02
N = int(2 * half / args.res)
panels = []
for name, (r, u, f) in VIEWS.items():
    B = np.array([r, u, f], float)
    q = p @ B.T
    c2 = np.einsum("ij,njk,lk->nil", B[:2], cov, B[:2]) + np.eye(2) * (0.3 * args.res) ** 2
    inv = np.linalg.inv(c2)
    rad = 3 * np.sqrt(np.linalg.eigvalsh(c2)[:, 1])
    img = np.ones((N, N, 3))
    for i in np.argsort(q[:, 2]):  # far to near
        cx, cy = (q[i, 0] + half) / args.res, (half - q[i, 1]) / args.res
        rr = rad[i] / args.res
        x0, x1 = max(int(cx - rr), 0), min(int(cx + rr) + 1, N)
        y0, y1 = max(int(cy - rr), 0), min(int(cy + rr) + 1, N)
        if x0 >= x1 or y0 >= y1:
            continue
        xs = (np.arange(x0, x1) + 0.5) * args.res - half - q[i, 0]
        ys = half - (np.arange(y0, y1) + 0.5) * args.res - q[i, 1]
        X, Y = np.meshgrid(xs, ys)
        w = alp[i] * np.exp(-0.5 * (inv[i, 0, 0] * X * X + 2 * inv[i, 0, 1] * X * Y + inv[i, 1, 1] * Y * Y))
        w = np.minimum(w, 0.99)[..., None]
        img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - w) + col[i] * w
    im = Image.fromarray((img * 255).astype(np.uint8))
    dr = ImageDraw.Draw(im)
    dr.text((6, 6), name, fill=(0, 0, 0))
    bar = int(0.1 / args.res)
    dr.line([(6, N - 10), (6 + bar, N - 10)], fill=(0, 0, 0), width=3)
    dr.text((6, N - 26), "10 cm", fill=(0, 0, 0))
    panels.append(im)
sheet = Image.new("RGB", (N * len(panels), N), "white")
for k, im in enumerate(panels):
    sheet.paste(im, (k * N, 0))
sheet.save(args.out)
print(args.out, sheet.size, "splats", len(p))
