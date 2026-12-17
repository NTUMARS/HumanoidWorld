"""Find a clear straight trolley lane (5 m x 2.4 m) in Kosmo environments, from their splats (A10 E room choice).

    .venv_sim/bin/python -I evaluation/a10_dr/kosmo_lane_screen.py OUT_DIR assets/external/kosmo_assets/environments/<env> ...
Writes OUT_DIR/<env>.json (lane centre, heading, clearance, robot start) and OUT_DIR/<env>.png (top view).
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Usd, UsdGeom
from scipy import ndimage

LENGTH, WIDTH, STEP = 5.0, 2.4, 0.1


def splats(env):
    scene = Usd.Stage.Open(str(env / 'scene.usdc'), load=Usd.Stage.LoadNone)
    xc = UsdGeom.XformCache()
    to_z_up = np.array(xc.GetLocalToWorldTransform(scene.GetPrimAtPath('/World/Background')))
    floor_top = None
    cube = scene.GetPrimAtPath('/World/FloorCollider')
    if cube:
        m = np.array(xc.GetLocalToWorldTransform(cube))
        size = UsdGeom.Cube(cube).GetSizeAttr().Get() or 2.0
        floor_top = float((np.array([0, 0, size / 2, 1]) @ m)[2])
    objects = []
    for prim in scene.Traverse():
        if prim.GetName() == 'Collider' and prim.IsA(UsdGeom.Mesh):
            pts = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get())
            m = np.array(xc.GetLocalToWorldTransform(prim))
            objects.append(pts @ m[:3, :3] + m[3, :3])
    stage = Usd.Stage.Open(str(env / 'gaussian.usdz'))
    out = []
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'ParticleField3DGaussianSplat':
            continue
        p = np.asarray(prim.GetAttribute('positions').Get(), np.float64)
        o = np.asarray(prim.GetAttribute('opacities').Get(), np.float64)
        local = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(prim))
        w = (np.c_[p, np.ones(len(p))] @ local @ to_z_up)[:, :3]
        out.append(np.c_[w, o][o >= 0.05])
    return np.concatenate(out), floor_top, (np.concatenate(objects) if objects else np.zeros((0, 3)))


def screen(env, out_dir):
    allp, floor_top, obj = splats(env)
    faint = allp[:, :3]
    pts = allp[allp[:, 3] >= 0.3, :3]
    z = pts[:, 2]
    if floor_top is None:
        hist, edges = np.histogram(z, bins=np.arange(np.percentile(z, 1), np.percentile(z, 60), .02))
        floor_top = float(edges[hist.argmax()] + .01)
    floor = faint[np.abs(faint[:, 2] - floor_top) < .10]
    obstacle = np.concatenate([pts[(z > floor_top + .15) & (z < floor_top + 1.9)],
                               obj[(obj[:, 2] > floor_top + .05) & (obj[:, 2] < floor_top + 1.9)]])
    lo = np.floor(np.percentile(floor[:, :2], .5, axis=0)) - 1
    hi = np.ceil(np.percentile(floor[:, :2], 99.5, axis=0)) + 1
    shape = np.ceil((hi - lo) / STEP).astype(int) + 1

    def grid(p, min_hits):
        ij = np.floor((p[:, :2] - lo) / STEP).astype(int)
        ok = ((ij >= 0) & (ij < shape)).all(1)
        g = np.zeros(tuple(shape), int)
        np.add.at(g, (ij[ok, 0], ij[ok, 1]), 1)
        return g >= min_hits

    support = ndimage.binary_fill_holes(ndimage.binary_closing(grid(floor, 3), iterations=2))
    occupied = ndimage.binary_opening(grid(obstacle, 3), iterations=1) | grid(obstacle, 15)
    blocked = ndimage.binary_dilation(occupied, iterations=2)
    free = support & ~blocked
    distance = ndimage.distance_transform_edt(free) * STEP
    centre_xy = lo + (np.argwhere(support).mean(0) + .5) * STEP
    result = dict(env=env.name, floor_z=floor_top, free_area_m2=float(free.sum() * STEP * STEP),
                  max_clearance_m=float(distance.max()), lane=None)
    cand = np.argwhere(distance > WIDTH / 2)
    best = None
    if len(cand):
        if len(cand) > 6000:
            cand = cand[np.linspace(0, len(cand) - 1, 6000).astype(int)]
        centers = lo + (cand + .5) * STEP
        for yaw in np.arange(0, 180, 5):
            d = np.array([np.cos(np.radians(yaw)), np.sin(np.radians(yaw))])
            lines = centers[:, None, :] + np.linspace(-LENGTH / 2, LENGTH / 2, 51)[None, :, None] * d
            ij = np.floor((lines - lo) / STEP).astype(int)
            valid = ((ij >= 0) & (ij < shape)).all(axis=(1, 2))
            sel = np.flatnonzero(valid)
            if not len(sel):
                continue
            q = ij[sel]
            clr = distance[q[:, :, 0], q[:, :, 1]].min(1)
            score = clr - .001 * np.linalg.norm(centers[sel] - centre_xy, axis=1)
            k = int(score.argmax())
            if clr[k] > WIDTH / 2 and (best is None or score[k] > best[0]):
                best = (float(score[k]), centers[sel[k]], d, float(clr[k]), float(yaw))
    if best:
        _, c, d, clr, yaw = best
        start = c - (LENGTH / 2 - .4) * d
        result['lane'] = dict(centre_xy=c.tolist(), heading_deg=yaw, clearance_m=clr,
                              robot_start_xy=start.tolist())
    img = np.zeros(tuple(shape) + (3,), np.uint8)
    img[support] = (90, 90, 90)
    img[free] = (200, 200, 200)
    img[occupied] = (200, 60, 60)
    im = Image.fromarray(np.transpose(img, (1, 0, 2))[::-1]).resize((shape[0] * 4, shape[1] * 4), Image.NEAREST)
    if best:
        dr = ImageDraw.Draw(im)
        n = np.array([-d[1], d[0]])
        corners = [c + a * LENGTH / 2 * d + b * WIDTH / 2 * n for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        px = [(((p - lo) / STEP)[0] * 4, (shape[1] - 1 - (p - lo)[1] / STEP) * 4) for p in corners]
        dr.polygon(px, outline=(30, 120, 255), width=3)
        s = (start - lo) / STEP
        dr.ellipse([s[0] * 4 - 8, (shape[1] - 1 - s[1]) * 4 - 8, s[0] * 4 + 8, (shape[1] - 1 - s[1]) * 4 + 8], fill=(0, 180, 0))
    im.save(out_dir / f'{env.name}.png')
    (out_dir / f'{env.name}.json').write_text(json.dumps(result, indent=1))
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for e in sys.argv[2:]:
        try:
            screen(Path(e), out)
        except Exception as exc:  # report and continue with the next room
            print(json.dumps(dict(env=Path(e).name, error=f'{type(exc).__name__}: {exc}')), flush=True)
