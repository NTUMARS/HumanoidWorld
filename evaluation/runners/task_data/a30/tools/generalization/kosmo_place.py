"""kosmo_place.py: the a30 placement in a Kosmo environment that matches the 079 entrance the robot physically walks in
(a cross-scene case places the task sensibly in the new room, not a background behind it).

E is a visual swap: the physics stays the 079 entrance (the shoe cabinet the robot walks along, the stand at the
cabinet's south end against the east wall, the walls, the dining table in the south-west). A placement is sensible
when the new room's furniture and walls stand where 079 has its obstacles (so the walk round the cabinet, the stand
leaning on something and the walls the cameras see agree with the physics) and the robot's own path is clear,
captured floor.

  kosmo_place.py grid KOSMO_ROOT GRID_DIR ENV [ENV ...]
      the environment's 10 cm occupancy in its Z-up frame (splats of opacity 0.2 or more, 10 cm..1.8 m above the floor
      collider, 3 or more per cell) and captured floor (within 8 cm of it): GRID_DIR/<ENV>/grid.npz
  kosmo_place.py place GRID_DIR OCCUPANCY_079 ENV [ENV ...]
      the search: robot start on a 0.1 m grid over the floor collider x headings every 10 deg; on the task region
      (task world x 5.0..7.6, y -3.4..-0.5: the footprint and the 079 walls round it, 10 cm cells):
        hard: the path (start -> via -> stance +-0.45 m, the stand 0.35 m, where 079 is free) holds at most 2 occupied cells and is 90 %
              or more captured floor; the 079 obstacle cells within 0.45 m of the stand (the cabinet end, the wall) are
              50 % or more occupied in the room (the stand leans on something real, not on unseen space); the stand's
              own cells (0.12 m) are free and 60 % or more captured floor;
        score: the share of the 079 obstacle cells occupied in the room (1 cell tolerance) minus half the share of the
              079 free cells off the path that the room fills.
      GRID_DIR/placements_kosmo_a30.json {ENV: start_xy, heading_deg, floor_z, score, match, spurious, support,
      path_cells, path_floor_fraction, method} (None: no sensible placement) and GRID_DIR/<ENV>/placement.png (task
      world: 079 obstacles in grey, the room's occupancy in orange, captured floor in blue, the path and the stand).

kosmo_scenes.py then crops the capture round the chosen placement (it keeps a placement it finds in the table).
Needs numpy, usd-core, pillow; CPU only.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kosmo_scenes as ks  # noqa: E402

CELL = 0.1
REGION = ((5.0, 7.6), (-3.4, -0.5))
HEADINGS = np.arange(0., 360., 10.)
STEP = 0.1
SUPPORT_RADIUS = 0.45
STAND_FREE = 0.12


def make_grid(root, out, name):
    data = ks._load(root/'environments'/name)
    xyz, op = [], []
    for prim in data['chunks']:
        p = np.asarray(prim.GetAttribute('positions').Get(), np.float64)
        xyz.append((np.c_[p, np.ones(len(p))] @ data['to_z_up'])[:, :3])
        op.append(np.asarray(prim.GetAttribute('opacities').Get(), np.float32))
    xyz, op = np.vstack(xyz), np.concatenate(op)
    fz, (lo, hi) = data['floor_z'], (data['floor_box'][0][:2], data['floor_box'][1][:2])
    origin = lo - 1.
    shape = np.ceil((hi + 1. - origin)/CELL).astype(int)
    h = xyz[:, 2] - fz
    ok = (op >= .2) & np.all(xyz[:, :2] >= origin, axis=1) & np.all(xyz[:, :2] < origin + shape*CELL, axis=1)

    def count(sel):
        idx = np.floor((xyz[sel, :2] - origin)/CELL).astype(int)
        g = np.zeros(shape, np.int32)
        np.add.at(g, (idx[:, 0], idx[:, 1]), 1)
        return g
    occ = count(ok & (h > ks.BAND[0]) & (h < ks.BAND[1]))
    flo = count(ok & (np.abs(h) < .08))
    (out/name).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/name/'grid.npz', occ=occ, floor=flo, origin=origin, cell=CELL, floor_z=fz,
                        floor_lo=lo, floor_hi=hi, to_z_up=data['to_z_up'], splats=len(xyz),
                        info=json.dumps(data['info']))
    return dict(shape=shape.tolist(), splats=len(xyz), occupied=int((occ >= 3).sum()), floor=int((flo >= 2).sum()))


def task_cells():
    """The task region's cell centres (task world) and their 079 labels."""
    xs = np.arange(REGION[0][0], REGION[0][1], CELL) + CELL/2
    ys = np.arange(REGION[1][0], REGION[1][1], CELL) + CELL/2
    return np.array([[x, y] for x in xs for y in ys])


def occ079_labels(cells, occupancy_079):
    d = np.load(occupancy_079)
    top, x0, y0, res = d['top'], float(d['x0']), float(d['y0']), float(d['res'])
    out = np.zeros(len(cells), bool)
    half = CELL/2
    for k, (x, y) in enumerate(cells):  # occupied: any 079 column in the cell above 10 cm
        i0, i1 = int((x - half - x0)/res), int(math.ceil((x + half - x0)/res))
        j0, j1 = int((y - half - y0)/res), int(math.ceil((y + half - y0)/res))
        i0, j0 = max(i0, 0), max(j0, 0)
        block = top[i0:max(i1, i0), j0:max(j1, j0)]
        out[k] = block.size > 0 and float(block.max()) > .10
    return out


def place(grid, occ079, cells):
    occ = grid['occ'] >= 3
    flo = grid['floor'] >= 2
    dil = occ.copy()  # 1 cell tolerance for the match
    dil[1:] |= occ[:-1]; dil[:-1] |= occ[1:]; dil[:, 1:] |= occ[:, :-1]; dil[:, :-1] |= occ[:, 1:]
    origin, shape = grid['origin'], np.array(occ.shape)
    path = ks._in_corridor(cells) & ~occ079  # the corridor where 079 is free (its cabinet end is the stand's support)
    free_off_path = ~occ079 & ~path
    near_stand = np.linalg.norm(cells - ks.STAND_XY, axis=1)
    support = occ079 & (near_stand < SUPPORT_RADIUS)
    stand_free = near_stand < STAND_FREE
    lo, hi = grid['floor_lo'], grid['floor_hi']
    xs, ys = np.arange(lo[0], hi[0], STEP), np.arange(lo[1], hi[1], STEP)
    starts = np.array([[x, y] for x in xs for y in ys])
    best = None
    diag = dict(candidates=0, path_clear=0, path_floor=0, support=0, stand=0, path_and_floor=0, path_floor_support=0,
                path_floor_stand=0, support_stand=0, all=0)
    for heading in HEADINGS:
        phi = math.radians(ks.NOMINAL_YAW - heading)
        c, s = math.cos(phi), math.sin(phi)
        off = (cells - ks.NOMINAL) @ np.array([[c, -s], [s, c]])  # R(phi)^T applied to rows: task -> scene offsets
        for chunk in np.array_split(starts, max(1, len(starts)//2000)):
            p = chunk[:, None, :] + off[None]
            idx = np.floor((p - origin)/CELL).astype(int)
            inside = np.all((idx >= 0) & (idx < shape), axis=2)
            ix, iy = np.clip(idx[..., 0], 0, shape[0] - 1), np.clip(idx[..., 1], 0, shape[1] - 1)
            o, od, f = occ[ix, iy] & inside, dil[ix, iy] & inside, flo[ix, iy] & inside
            path_occ = (o & path).sum(1)
            path_floor = (f & path).sum(1)/path.sum()
            sup = (o & support).sum(1)/max(1, support.sum())
            stand_floor = (f & stand_free).sum(1)/stand_free.sum()
            c1, c2, c3 = path_occ <= 2, path_floor >= .9, sup >= .5
            c4 = ~(o & stand_free).any(1) & (stand_floor >= .6)
            ok = c1 & c2 & c3 & c4
            for key, v in (('candidates', np.ones_like(ok)), ('path_clear', c1), ('path_floor', c2), ('support', c3),
                           ('stand', c4), ('path_and_floor', c1 & c2), ('path_floor_support', c1 & c2 & c3),
                           ('path_floor_stand', c1 & c2 & c4), ('support_stand', c3 & c4), ('all', ok)):
                diag[key] += int(v.sum())
            if not ok.any():
                continue
            match = (od & occ079).sum(1)/occ079.sum()
            spurious = (o & free_off_path).sum(1)/free_off_path.sum()
            score = np.where(ok, match - .5*spurious, -np.inf)
            k = int(np.argmax(score))
            if best is None or score[k] > best['score']:
                best = dict(start_xy=[round(float(chunk[k, 0]), 3), round(float(chunk[k, 1]), 3)],
                            heading_deg=float(heading), score=round(float(score[k]), 4),
                            match=round(float(match[k]), 3), spurious=round(float(spurious[k]), 3),
                            support=round(float(sup[k]), 3), path_cells=int(path_occ[k]),
                            path_floor_fraction=round(float(path_floor[k]), 3), method='match079')
    print('  candidates passing:', diag, flush=True)
    return best


def preview(path, grid, occ079, cells, best):
    from PIL import Image, ImageDraw
    px = 30
    w, h = int((REGION[0][1] - REGION[0][0])/CELL), int((REGION[1][1] - REGION[1][0])/CELL)
    img = Image.new('RGB', (w*px, h*px), (20, 20, 20))
    dr = ImageDraw.Draw(img)
    to = lambda x, y: ((x - REGION[0][0])/CELL*px, (REGION[1][1] - y)/CELL*px)
    phi = math.radians(ks.NOMINAL_YAW - best['heading_deg'])
    c, s = math.cos(phi), math.sin(phi)
    p = (cells - ks.NOMINAL) @ np.array([[c, -s], [s, c]]) + np.array(best['start_xy'])
    idx = np.floor((p - grid['origin'])/CELL).astype(int)
    shape = np.array(grid['occ'].shape)
    inside = np.all((idx >= 0) & (idx < shape), axis=1)
    ix, iy = np.clip(idx[:, 0], 0, shape[0] - 1), np.clip(idx[:, 1], 0, shape[1] - 1)
    o = (grid['occ'][ix, iy] >= 3) & inside
    f = (grid['floor'][ix, iy] >= 2) & inside
    for (x, y), oo, ff, l79 in zip(cells, o, f, occ079):
        a, b = to(x - CELL/2, y + CELL/2)
        fill = (230, 140, 50) if oo else (70, 70, 120) if ff else (20, 20, 20)
        dr.rectangle([a, b, a + px - 1, b + px - 1], fill=fill)
        if l79:
            dr.rectangle([a + 3, b + 3, a + px - 4, b + px - 4], outline=(220, 220, 220), width=2)
    dr.line([to(*q) for q in ks.PATH], fill=(80, 255, 255), width=4)
    x, y = to(*ks.STAND_XY); r = .08/CELL*px
    dr.ellipse([x - r, y - r, x + r, y + r], outline=(255, 60, 60), width=4)
    img.save(path)


def main():
    mode = sys.argv[1]
    if mode == 'grid':
        root, out = Path(sys.argv[2]), Path(sys.argv[3])
        for name in sys.argv[4:]:
            print(name, make_grid(root, out, name), flush=True)
        return
    out, occupancy_079 = Path(sys.argv[2]), sys.argv[3]
    cells = task_cells()
    occ079 = occ079_labels(cells, occupancy_079)
    table_path = out/'placements_kosmo_a30.json'
    table = json.loads(table_path.read_text()) if table_path.is_file() else {}
    for name in sys.argv[4:]:
        g = dict(np.load(out/name/'grid.npz'))
        best = place(g, occ079, cells)
        if best is not None:
            best['floor_z'] = round(float(g['floor_z']), 4)
            info = json.loads(str(g['info']))
            best.update(environment=info.get('environmentName'), source_scene_id=info.get('sourceSceneID'))
            preview(out/name/'placement.png', g, occ079, cells, best)
        table[name] = best
        print(name, best, flush=True)
        table_path.write_text(json.dumps(table, indent=1))


if __name__ == '__main__':
    main()
