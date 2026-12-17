"""place_scenes.py SCENE_DIR OUT.json: for each Sharpa scene, the placement of the b6 task (E cross scene) whose task
footprint holds the fewest occupied 10 cm cells of the scene's collision surfaces between 5 cm and 1.8 m. Candidates: every
capture-trajectory point of candidate_cameras.json (walkable floor) x 8 headings (view heading + k x 45 deg). The task
footprint (task world): x -5.65..-2.55, y -2.65..-0.95 (start, cart, bin and 0.5 m around them).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom

NOMINAL = np.array([-3.075, -2.10]); NOMINAL_YAW = 172.0
BOX = ((-5.65, -2.55), (-2.65, -0.95))


def obstacles(usd, spacing=.05):
    """Points sampled over the collision triangles (one per ~spacing^2 of area; a flat wall is a few triangles, so its
    vertices alone would not mark it) with height 5 cm-1.8 m."""
    stage = Usd.Stage.Open(str(usd))
    rng = np.random.default_rng(0)
    pts = []
    for p in stage.Traverse():
        if not (p.IsA(UsdGeom.Mesh) and '/Collisions/' in str(p.GetPath())):
            continue
        mesh = UsdGeom.Mesh(p)
        v = np.asarray(mesh.GetPointsAttr().Get(), float)
        m = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(p), float)
        v = v @ m[:3, :3] + m[3, :3]
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        idx = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        if not (counts == 3).all():
            continue
        tri = v[idx.reshape(-1, 3)]
        z = tri[:, :, 2]
        tri = tri[(z.max(1) > .05) & (z.min(1) < 1.8)]
        area = .5*np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
        n = np.maximum(1, np.ceil(area/spacing**2)).astype(int)
        rep = np.repeat(np.arange(len(tri)), n)
        a, b = rng.random(len(rep)), rng.random(len(rep))
        flip = a + b > 1
        a[flip], b[flip] = 1 - a[flip], 1 - b[flip]
        t = tri[rep]
        q = t[:, 0] + a[:, None]*(t[:, 1] - t[:, 0]) + b[:, None]*(t[:, 2] - t[:, 0])
        pts.append(q[(q[:, 2] > .05) & (q[:, 2] < 1.8)])
    return np.vstack(pts)


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    result = {}
    for d in sorted(p for p in root.iterdir() if (p/'scene.usdc').is_file() and (p/'candidate_cameras.json').is_file()):
        obs = obstacles(d/'scene.usdc')[:, :2]
        best = None
        for view in json.loads((d/'candidate_cameras.json').read_text()):
            eye, target = np.asarray(view['eye'][:2]), np.asarray(view['target'][:2])
            base = math.degrees(math.atan2(*(target - eye)[::-1]))
            for k in range(8):
                heading = base + 45*k
                phi = NOMINAL_YAW - heading
                c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
                R = np.array([[c, -s], [s, c]])
                w = (obs - eye) @ R.T + NOMINAL
                sel = (w[:, 0] > BOX[0][0]) & (w[:, 0] < BOX[0][1]) & (w[:, 1] > BOX[1][0]) & (w[:, 1] < BOX[1][1])
                inside = len(np.unique(np.floor(w[sel]/.1).astype(np.int64), axis=0)) if sel.any() else 0  # 10 cm cells
                if best is None or inside < best['inside']:
                    best = dict(view=int(view['index']), view_name=view['name'], extra_yaw_deg=45.*k, inside=inside)
        result[d.name] = best
        print(d.name, best, flush=True)
    out.write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
    main()
