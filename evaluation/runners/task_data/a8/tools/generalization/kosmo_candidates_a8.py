"""kosmo_candidates_a8.py OUT_DIR ENV [ENV ...]: candidate a8 E placements for a person to choose from (a
closed door is a flat panel like a wall to the occupancy test, so the automatic search in kosmo_place_a8.py cannot tell
a table pushed against a wall from one blocking a door; a person looks).

For each environment (OUT_DIR/<ENV>/scene.usdc, the floor z from OUT_DIR/placements_kosmo_a8*.json): every placement
with the table and the robot zone on clear captured floor (kosmo_place_a8's tests; against a wall or furniture, or
free-standing as a dining table), ranked as there; up to N_CAND of them at least SEP_M apart. What makes a
placement wrong -- blocking a door or a passage, a table where no one would put one -- is judged by eye on the
images. Each is drawn from the scene's own Gaussians (centres with their degree-0 colour, a point
renderer; no GPU) from two viewpoints: behind the robot's start (1.0 m back, 1.6 m up) and from the side (the table at
the centre), the 079 table (white) and the microwave (grey) inserted where they would stand. Output:

  <ENV>/candidates_a8.jpg     the candidates side by side (index in the corner)
  <ENV>/candidates_a8.json    [{index, anchor_xy, heading_deg, walls, occupied, robot_blocked, ...}]

The chosen index goes to placements_kosmo_a8.json with kosmo_place_a8.py --choose ENV=INDEX.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kosmo_place_a8 as kp  # noqa: E402

N_CAND = 8
SEP_M = 1.2
W, H = 400, 300


def _colours(usd):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(usd))
    m = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Background')))
    xyz, op, rgb = [], [], []
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'ParticleField3DGaussianSplat':
            continue
        p = np.asarray(prim.GetAttribute('positions').Get(), np.float64)
        xyz.append((np.c_[p, np.ones(len(p))] @ m)[:, :3])
        op.append(np.asarray(prim.GetAttribute('opacities').Get(), np.float32))
        sh = np.asarray(prim.GetAttribute('radiance:sphericalHarmonicsCoefficients').Get(), np.float32)
        deg = prim.GetAttribute('radiance:sphericalHarmonicsDegree').Get() or 0
        dc = sh.reshape(len(p), (deg + 1)**2, 3)[:, 0] if len(sh) != len(p) else sh
        rgb.append(np.clip(.5 + .28209*dc, 0, 1))
    return np.vstack(xyz), np.concatenate(op), np.vstack(rgb)


def candidates(g, n=N_CAND):
    out = []
    for relaxed in (False, True):
        axis = kp.wall_axis(g)
        offsets = (0., -5., 5., -10., 10.) if relaxed else (0.,)
        max_blocked, min_floor, min_back = (8, .6, .35) if relaxed else (4, .7, .5)
        heads = [(axis + 90.*k + d) % 360. for k in range(4) for d in offsets]
        found = []
        for anchor in kp._centres(*np.nonzero(g.floor), g):
            for heading in heads:
                t = kp.to_scene(kp.REGIONS['table'], anchor, heading)
                if g.look(t, g.blocked_any, True).sum() > 3 or g.look(t, g.floor, False).mean() < .6:
                    continue
                occ = {k: float(g.look(kp.to_scene(kp.REGIONS[k], anchor, heading), g.blocked_any, False).mean())
                       for k in ('back', 'side_w', 'side_e')}
                walls = [k for k, v in occ.items() if v >= min_back]  # none: free-standing (a dining table)
                blocked, floor = kp._robot(g, anchor, heading)
                if blocked > max_blocked or floor < min_floor:
                    continue
                rank = 0 if len(walls) >= 2 else (1 if walls and walls[0] != 'back' else (2 if walls else 3))
                found.append(((blocked, rank, -round(max(occ.values()), 1), -floor),
                              dict(anchor_xy=[round(float(a), 3) for a in anchor], heading_deg=float(heading),
                                   wall_axis_deg=float(axis), relaxed=relaxed, walls=walls,
                                   occupied={k: round(v, 3) for k, v in occ.items()}, robot_blocked=blocked,
                                   robot_floor=round(floor, 3))))
        found.sort(key=lambda f: f[0])
        for _, c in found:
            if all(np.hypot(*(np.array(c['anchor_xy']) - o['anchor_xy'])) >= SEP_M for o in out):
                out.append(c)
            if len(out) >= n:
                return out
        if out:
            return out
    return out


def _box_points(lo, hi, rgb, step=.01):
    """Points on the faces of an axis-aligned box (task frame), with one colour."""
    pts = []
    for ax in range(3):
        for side in (lo[ax], hi[ax]):
            others = [i for i in range(3) if i != ax]
            a = np.arange(lo[others[0]], hi[others[0]] + 1e-9, step)
            b = np.arange(lo[others[1]], hi[others[1]] + 1e-9, step)
            A, B = np.meshgrid(a, b)
            q = np.zeros((A.size, 3))
            q[:, ax], q[:, others[0]], q[:, others[1]] = side, A.ravel(), B.ravel()
            pts.append(q)
    p = np.vstack(pts)
    return p, np.tile(rgb, (len(p), 1))


def _objects():
    """The 079 table (top and legs) and the microwave as coloured points, task frame (z from the floor)."""
    t = kp.TABLE
    top, tc = _box_points((t[0][0], t[1][0], .742), (t[0][1], t[1][1], .772), (.92, .92, .90))
    parts, cols = [top], [tc]
    for x in (t[0][0] + .06, t[0][1] - .11):
        for y in (t[1][0] + .06, t[1][1] - .11):
            p, c = _box_points((x, y, 0.), (x + .05, y + .05, .742), (.55, .40, .26), .02)
            parts.append(p); cols.append(c)
    p, c = _box_points((-1.75, -1.64, .772), (-1.31, -1.316, 1.027), (.25, .25, .25))
    parts.append(p); cols.append(c)
    p, c = _box_points((-1.75, -1.33, .80), (-1.60, -1.316, 1.0), (.75, .75, .75))  # the knob panel
    parts.append(p); cols.append(c)
    return np.vstack(parts), np.vstack(cols)


def _render(pts, rgb, eye, target, fov_deg=80.):
    f = np.asarray(target) - eye
    f /= np.linalg.norm(f)
    r = np.cross(f, [0, 0, 1.]); r /= np.linalg.norm(r)
    u = np.cross(r, f)
    d = pts - eye
    z = d @ f
    ok = z > .15
    x, y, z, c = (d[ok] @ r), (d[ok] @ u), z[ok], rgb[ok]
    fpx = (W/2)/math.tan(math.radians(fov_deg/2))
    px = np.round(W/2 + fpx*x/z).astype(int)
    py = np.round(H/2 - fpx*y/z).astype(int)
    img = np.full((H, W, 3), 30, np.uint8)
    # 2 x 2 px per point closes the gaps between splat centres; painter's order over all of them: far first, near last
    qx = np.concatenate([px + dx for dx in (0, 1) for _ in (0, 1)])
    qy = np.concatenate([py + dy for _ in (0, 1) for dy in (0, 1)])
    qz, qc = np.tile(z, 4), np.tile((c*255).astype(np.uint8), (4, 1))
    m = (qx >= 0) & (qx < W) & (qy >= 0) & (qy < H)
    order = np.argsort(-qz[m])
    img[qy[m][order], qx[m][order]] = qc[m][order]
    return img


def main():
    from PIL import Image, ImageDraw
    out = Path(sys.argv[1])
    floors = {}
    for f in sorted(out.glob('placements_kosmo_a8*.json')):
        floors.update({k: v for k, v in json.loads(f.read_text()).items() if v and 'floor_z' in v})
    for name in sys.argv[2:]:
        usd = out/name/'scene.usdc'
        floor_z = float(floors[name]['floor_z'])
        xyz, op, rgb = _colours(usd)
        g = kp.Grid(xyz, op, floor_z)
        cands = candidates(g)
        keep = (op >= .2) & (xyz[:, 2] > floor_z - .1) & (xyz[:, 2] < floor_z + 2.6)
        xyz, rgb = xyz[keep], rgb[keep]
        obj, ocol = _objects()
        tiles = []
        for i, c in enumerate(cands):
            anchor, heading = np.array(c['anchor_xy']), c['heading_deg']
            o = np.c_[kp.to_scene(obj[:, :2], anchor, heading), obj[:, 2] + floor_z]
            pts, col = np.vstack([xyz, o]), np.vstack([rgb, ocol])
            start = kp.to_scene([kp.START], anchor, heading)[0]
            hd = np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
            mw = np.r_[anchor, floor_z + .9]
            back = np.r_[start - 1.0*hd, floor_z + 1.6]
            side_dir = np.array([-hd[1], hd[0]])
            table_c = kp.to_scene([((kp.TABLE[0][0] + kp.TABLE[0][1])/2, (kp.TABLE[1][0] + kp.TABLE[1][1])/2)],
                                  anchor, heading)[0]
            side = np.r_[table_c + 2.6*side_dir + .8*hd, floor_z + 1.7]
            views = [_render(pts, col, back, mw), _render(pts, col, side, np.r_[table_c, floor_z + .6])]
            tile = Image.fromarray(np.concatenate(views, 1))
            ImageDraw.Draw(tile).text((6, 4), f'#{i} walls={c["walls"]} relaxed={c["relaxed"]}', fill=(255, 60, 60))
            tiles.append(tile)
            c['index'] = i
        if not tiles:
            print(name, 'no candidates', flush=True)
            continue
        sheet = Image.new('RGB', (2*W, H*len(tiles)))
        for i, t in enumerate(tiles):
            sheet.paste(t, (0, i*H))
        sheet.save(out/name/'candidates_a8.jpg', quality=85)
        (out/name/'candidates_a8.json').write_text(json.dumps(cands, indent=1))
        print(name, len(cands), flush=True)


if __name__ == '__main__':
    main()
