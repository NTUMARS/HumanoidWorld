"""kosmo_place_a8.py SRC_DIR OUT_DIR ENV [ENV ...]: the a8 E (cross scene) placements in the Kosmo environments (HF
humanoid-benchmark/kosmo_assets), on the scenes cropped for a30 (evaluation/runners/task_data/a30/tools/generalization/
kosmo_scenes.py: SRC_DIR/<ENV>/scene_a30.usdc, the environment's Gaussian capture cropped 9 m round a clear floor area,
/World/Background (its Z-up transform) /Gaussians, and SRC_DIR/placements_kosmo_a30.json with its floor z).

A placement must make sense in the scene, not only swap the background, and the robot, the microwave and the table
keep their training relative positions: the 079 table (the visual table of a8_gen_cameras.py, its
footprint and 0.772 m top; the floor at z 0, the scene not moved vertically) stands square to the scene's walls with
its far end against a wall or furniture, and the robot stands in front of it on clear captured floor. The
scene_surface mode below (the microwave on a surface of the scene) is kept as an option (``place(surface=True)``) but
not used, since it changes the table and the floor height.

  mode scene_surface (preferred): a horizontal surface of the scene (table, counter, sideboard: the top layer of
    splats 0.70-0.86 m above the floor) that carries the whole microwave footprint (``FOOT``, 0.60 x 0.44 m: the
    microwave over its L1 range, >= 85 % of the cells within 3 cm of one height), nothing above it for 0.40 m (the microwave and the hand),
    the strip in front of the microwave either the same surface or free (its front edge within 0.18 m, the knob in
    reach as on the 079 table), and the robot zone in front (``ROBOT``: the start area, the walk, the stance and the
    right arm's sweep) clear from 0.10 to 1.80 m above captured floor. The scene is moved so that this surface is at
    the 079 table top (0.772 m, the physics); the floor then differs by at most 7 cm.
  mode against_wall (used): the visual-only table of a8_gen_cameras.py (the 079 table's footprint) on clear captured
    floor, against a wall or furniture as a dining table is pushed: its far end (``BACK``) or a long side (``SIDE_W``
    / ``SIDE_E``, not beside the robot) >= 50 % occupied, a corner (both) preferred; the robot zone clear as above.

Search: microwave centres on a 10 cm grid (surface cells, or floor cells for against_wall) x the 4 robot headings
along the scene's walls (``wall_axis``: the table square to the room, as furniture stands); among the candidates that pass, the fewest occupied cells in the robot zone, then the surface height closest to
0.772 m, then the flattest surface, then the most floor. Output in OUT_DIR:

  <ENV>/scene.usdc            SRC_DIR/<ENV>/scene_a30.usdc, hard-linked (the same bytes; copied when linking fails)
  <ENV>/placement_a8.png      top view: occupied cells (orange), surfaces (blue), captured floor (violet), the
                              microwave footprint (red), the robot zone (green), the visual table (white)
  placements_kosmo_a8.json    {ENV: mode, anchor_xy (microwave centre, scene), heading_deg (robot facing, scene),
                               floor_z, h_rel, surface_z (scene_surface), robot_blocked, robot_floor, ...}

(Search aid only: the evaluated placements were chosen by eye from kosmo_candidates_a8.py images and live in
placements_kosmo_a8.json; kosmo_build_a8.py builds the scenes for a8_generalization.render_options.)

Needs numpy, usd-core, pillow; CPU only.
"""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys

import numpy as np

MW = np.array([-1.53, -1.48])      # the microwave's nominal centre (task frame, configs/tasks/a8.yaml)
NOMINAL_YAW = -90.0                # the robot faces -y
START = (-1.505, -0.606)           # the robot's nominal start (task frame)
TABLE_TOP = .772
V = .05                            # grid cell (m)
FOOT = ((-1.83, -1.23), (-1.72, -1.28))     # microwave footprint and its L1 range (x +-5, y -5..+1 cm, yaw +-15 deg)
EDGE = ((-1.83, -1.23), (-1.28, -1.13))     # in front of it: the same surface or free
ROBOT = ((-1.90, -1.15), (-1.13, -0.25))    # start area, walk, stance, the right arm's sweep
TABLE = ((-1.925, -1.115), (-2.522, -1.218))  # the 079 table (against_wall: the visual table)
BACK = ((-1.925, -1.115), (-2.75, -2.55))   # behind the table's far end
SIDE_W = ((-2.13, -1.95), (-2.52, -1.40))    # beside its long sides (the robot's right / left), not beside the robot
SIDE_E = ((-1.09, -0.91), (-2.52, -1.40))
BAND = (.10, 1.80)
H_RANGE = (.70, .86)


def _load(usd):
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(usd))
    m = np.array(UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Background')))
    xyz, op = [], []
    for prim in stage.Traverse():
        if prim.GetTypeName() != 'ParticleField3DGaussianSplat':
            continue
        p = np.asarray(prim.GetAttribute('positions').Get(), np.float64)
        xyz.append((np.c_[p, np.ones(len(p))] @ m)[:, :3])
        op.append(np.asarray(prim.GetAttribute('opacities').Get(), np.float32))
    return np.vstack(xyz), np.concatenate(op)


class Grid:
    """2D maps (V cells, 2 cm layers, heights relative to floor_z): occupied layers 0.10-1.80 m, captured floor, the
    top of a surface in 0.62-0.95 m and the occupied layers 0.06-0.40 m above that top."""

    def __init__(self, xyz, opacity, floor_z):
        p = xyz[opacity >= .2]
        p = p[(p[:, 2] > floor_z - .15) & (p[:, 2] < floor_z + 2.2)]
        keys, counts = np.unique(np.floor(np.c_[p[:, :2]/V, (p[:, 2] - floor_z)/.02]).astype(np.int64), axis=0,
                                 return_counts=True)
        keys = keys[counts >= 3]
        self.lo = keys[:, :2].min(0)
        self.shape = tuple(keys[:, :2].max(0) - self.lo + 1)
        ij = keys[:, :2] - self.lo
        z = (keys[:, 2] + .5)*.02
        self.blocked = np.zeros(self.shape, np.int16)
        np.add.at(self.blocked, (ij[:, 0], ij[:, 1]), ((z > BAND[0]) & (z < BAND[1])).astype(np.int16))
        self.blocked_any = self.blocked >= 2
        self.floor = np.zeros(self.shape, bool)
        f = np.abs(z) < .06
        self.floor[ij[f, 0], ij[f, 1]] = True
        self.top = np.full(self.shape, np.nan)
        s = np.nonzero((z > .62) & (z < .95))[0]
        s = s[np.argsort(z[s])]  # ascending: the highest layer in the band is written last
        self.top[ij[s, 0], ij[s, 1]] = z[s]
        self.above = np.zeros(self.shape, np.int16)
        t = self.top[ij[:, 0], ij[:, 1]]
        a = np.isfinite(t) & (z > t + .06) & (z < t + .40)
        np.add.at(self.above, (ij[a, 0], ij[a, 1]), 1)

    def look(self, pts, arr, fill):
        ij = np.floor(pts/V).astype(np.int64) - self.lo
        ok = (ij[:, 0] >= 0) & (ij[:, 1] >= 0) & (ij[:, 0] < self.shape[0]) & (ij[:, 1] < self.shape[1])
        out = np.full(len(pts), fill, dtype=arr.dtype)
        out[ok] = arr[ij[ok, 0], ij[ok, 1]]
        return out


def _cells(box):
    xs = np.arange(box[0][0] + V/2, box[0][1], V)
    ys = np.arange(box[1][0] + V/2, box[1][1], V)
    return np.array([(x, y) for x in xs for y in ys])


REGIONS = {k: _cells(b) for k, b in dict(foot=FOOT, edge=EDGE, robot=ROBOT, table=TABLE, back=BACK, side_w=SIDE_W,
                                         side_e=SIDE_E).items()}


def to_scene(task_pts, anchor, heading):
    """Task-frame points -> scene: the task microwave centre MW goes to ``anchor``, the task heading -90 to ``heading``."""
    phi = math.radians(heading - NOMINAL_YAW)
    c, s = math.cos(phi), math.sin(phi)
    return (np.asarray(task_pts) - MW) @ np.array([[c, -s], [s, c]]).T + anchor


def _robot(g, anchor, heading):
    r = to_scene(REGIONS['robot'], anchor, heading)
    return int(g.look(r, g.blocked_any, True).sum()), float(g.look(r, g.floor, False).mean())


def _centres(i, j, g):
    return np.unique(np.round((np.c_[i, j] + g.lo + .5)*V/.10)*.10, axis=0)


def wall_axis(g):
    """The scene's dominant wall direction (deg, 0-90): the rotation that makes the tall occupied cells (walls,
    furniture sides: >= 12 layers 0.10-1.80 m) line up best along x and y (sharpest projections)."""
    i, j = np.nonzero(g.blocked >= 12)
    pts = (np.c_[i, j] + g.lo + .5)*V
    best = (-1., 0.)
    for a in np.arange(0., 90., 1.):
        c, s = math.cos(math.radians(a)), math.sin(math.radians(a))
        u, w = pts @ np.array([c, s]), pts @ np.array([-s, c])
        score = sum(float((np.bincount(np.floor((x - x.min())/V).astype(int))**2).sum()) for x in (u, w))
        best = max(best, (score, a))
    return best[1]


def place(g, relaxed=False, surface=False):
    """surface: also try the scene_surface mode (off:, the robot, microwave and table keep their
    training relative positions, so every E scene uses the visual 079 table against a wall). relaxed (only when the strict search finds nothing): headings within 10 deg of the walls, up to 8 occupied
    cells (stray splats) in the robot zone, >= 60 % captured floor there, >= 35 % of the strip behind the table
    occupied."""
    axis = wall_axis(g)
    offsets = (0., -5., 5., -10., 10.) if relaxed else (0.,)
    max_blocked, min_floor, min_back = (8, .6, .35) if relaxed else (4, .7, .5)
    heads = np.array([(axis + 90.*k + d) % 360. for k in range(4) for d in offsets])
    best = None
    for anchor in (_centres(*np.nonzero(np.isfinite(g.top) & (g.above == 0)), g) if surface else []):
        for heading in heads:
            f = to_scene(REGIONS['foot'], anchor, heading)
            top = g.look(f, g.top, np.nan)
            if np.isnan(top).mean() > .15:
                continue
            h = float(np.nanmedian(top))
            if not H_RANGE[0] <= h <= H_RANGE[1]:
                continue
            flat = float((np.abs(top - h) < .03).mean())
            clear = float((g.look(f, g.above, 9) == 0).mean())
            if flat < .85 or clear < .9:
                continue
            e = to_scene(REGIONS['edge'], anchor, heading)
            if ((np.abs(g.look(e, g.top, np.nan) - h) < .03) | (g.look(e, g.blocked, 99) == 0)).mean() < .9:
                continue
            blocked, floor = _robot(g, anchor, heading)
            if blocked > max_blocked or floor < min_floor:
                continue
            key = (blocked, round(abs(h - TABLE_TOP)/.02), -round(flat, 2), -floor)
            if best is None or key < best[0]:
                best = (key, dict(mode='scene_surface', wall_axis_deg=float(axis), relaxed=relaxed, anchor_xy=[round(float(a), 3) for a in anchor],
                                  heading_deg=float(heading), h_rel=round(h, 3), flat=round(flat, 3),
                                  robot_blocked=blocked, robot_floor=round(floor, 3)))
    if best:
        return best[1]
    for anchor in _centres(*np.nonzero(g.floor), g):
        for heading in heads:
            t = to_scene(REGIONS['table'], anchor, heading)
            if g.look(t, g.blocked_any, True).sum() > 3 or g.look(t, g.floor, False).mean() < .6:
                continue
            occ = {k: float(g.look(to_scene(REGIONS[k], anchor, heading), g.blocked_any, False).mean())
                   for k in ('back', 'side_w', 'side_e')}
            walls = [k for k, v in occ.items() if v >= min_back]
            if not walls:
                continue
            blocked, floor = _robot(g, anchor, heading)
            if blocked > max_blocked or floor < min_floor:
                continue
            # a corner (end and a long side against walls) first, then a long side, then the end only
            rank = 0 if len(walls) >= 2 else (1 if walls[0] != 'back' else 2)
            back = occ['back']
            key = (blocked, rank, -round(max(occ.values()), 1), -floor)
            if best is None or key < best[0]:
                best = (key, dict(mode='against_wall', wall_axis_deg=float(axis), relaxed=relaxed, anchor_xy=[round(float(a), 3) for a in anchor],
                                  heading_deg=float(heading), walls=walls, occupied={k: round(v, 3) for k, v in occ.items()},
                                  robot_blocked=blocked,
                                  robot_floor=round(floor, 3)))
    return best[1] if best else None


def preview(path, g, pl):
    from PIL import Image, ImageDraw
    px = 4
    a = np.zeros(g.shape + (3,), np.uint8)
    a[g.floor] = (70, 70, 110)
    a[g.blocked_any] = (220, 150, 60)
    a[np.isfinite(g.top) & (g.above == 0)] = (60, 140, 220)
    img = Image.fromarray(np.repeat(np.repeat(a.transpose(1, 0, 2)[::-1], px, 0), px, 1))
    dr = ImageDraw.Draw(img)

    def to(p):
        ij = np.asarray(p)/V - g.lo
        return (ij[0]*px, (g.shape[1] - ij[1])*px)

    anchor, heading = np.array(pl['anchor_xy']), pl['heading_deg']
    boxes = [(ROBOT, (80, 255, 80)), (FOOT, (255, 60, 60))] + ([(TABLE, (255, 255, 255))]
                                                              if pl['mode'] == 'against_wall' else [])
    for box, colour in boxes:
        corners = [(box[0][0], box[1][0]), (box[0][1], box[1][0]), (box[0][1], box[1][1]), (box[0][0], box[1][1])]
        dr.polygon([to(c) for c in to_scene(corners, anchor, heading)], outline=colour)
    start = to_scene([START], anchor, heading)[0]
    tip = start + .5*np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
    dr.line([to(start), to(tip)], fill=(255, 60, 60), width=3)
    img.save(path)


def main():
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    # floor z: the a30 table, else any earlier a8 table in OUT_DIR (the a30 crops are rebuilt over time; the hard-linked
    # OUT_DIR/<ENV>/scene.usdc keeps the bytes)
    floors = {}
    for f in sorted(out.glob('placements_kosmo_a8*.json')) + [src/'placements_kosmo_a30.json']:
        if f.is_file():
            floors.update({k: v for k, v in json.loads(f.read_text()).items() if v and 'floor_z' in v})
    table_path = out/'placements_kosmo_a8.json'
    table = json.loads(table_path.read_text()) if table_path.is_file() else {}
    for name in sys.argv[3:]:
        usd = src/name/'scene_a30.usdc'
        dst = out/name/'scene.usdc'
        if not (dst.is_file() or usd.is_file()) or not floors.get(name):
            print(name, 'no source scene', flush=True)
            continue
        (out/name).mkdir(exist_ok=True)
        if not dst.exists():
            try:
                os.link(usd, dst)
            except OSError:
                shutil.copy2(usd, dst)
        floor_z = float(floors[name]['floor_z'])
        g = Grid(*_load(dst), floor_z)
        pl = place(g) or place(g, relaxed=True)
        if pl is None:
            print(name, 'no placement', flush=True)
            table[name] = None
        else:
            preview(out/name/'placement_a8.png', g, pl)
            digest = hashlib.sha256()
            with open(dst, 'rb') as f:
                for block in iter(lambda: f.read(1 << 24), b''):
                    digest.update(block)
            pl.update(floor_z=round(floor_z, 4), usd='scene.usdc', sha256=digest.hexdigest(),
                      source='kosmo_assets environments/' + name + ' (a30 crop scene_a30.usdc)')
            if pl['mode'] == 'scene_surface':
                pl['surface_z'] = round(floor_z + pl['h_rel'], 4)
            table[name] = pl
            print(name, pl, flush=True)
        table_path.write_text(json.dumps(table, indent=1))


if __name__ == '__main__':
    main()
