"""kosmo_scenes.py KOSMO_ROOT OUT_DIR ENV [ENV ...]: the a30 E (cross scene) scenes from the 25 Kosmo environments
(HF humanoid-benchmark/kosmo_assets, environments/<NN_ID_name>/: scene.usdc and gaussian.usdz, the repository layout).

For each environment: the full-scene Gaussian capture (gaussian.usdz; the segmented background.usdz without the
furniture is the same frame, checked on 13_008: the background splats sit on the capture's), its Z-up transform
(scene.usdc /World/Background) and floor (the top of scene.usdc /World/FloorCollider); the a30 placement: the robot start
and heading in the scene whose task footprint (task world x 5.3..7.3, y -3.2..-0.6: the start area, the walk round the
shoe cabinet and the stand; place_scenes.py's) holds the fewest occupied 10 cm cells between 10 cm and 1.8 m above the
floor (3 splats or more of opacity 0.2 or more), among the candidates (a 0.25 m grid over the floor collider x 8
headings) whose own path (start -> via -> stance buffered 0.45 m, and the stand 0.35 m: ``PATH``) is 90 % or more captured floor
(the footprint 50 % or more) and that see content 1-5 m ahead (40 deg either side): first the fewest occupied cells on
the path, then in the footprint (where 079 has its shoe cabinet, so furniture there is in place), then more floor on
the path and more content ahead. Output in OUT_DIR:

  <ENV>/scene_a30.usdc   the capture cropped to 7 m (xy) round the footprint and -0.3..3.5 m in height, opacity 0.02
                         or more, at most MAX_SPLATS (the most opaque), all per-splat attributes kept, under
                         /World/Background (its Z-up transform) /Gaussians
  <ENV>/placement.png    top view: occupied cells, captured floor, the footprint and the start
  placements_kosmo_a30.json  {ENV: start_xy, heading_deg, floor_z, inside, floor_fraction, ahead, splats, kept}

A placement with method match079 (kosmo_place.py: matched to the 079 entrance the robot walks in) is
kept: only the crop is written. The fixed placements are committed beside this file (placements_kosmo_a30.json, read
when OUT_DIR has no table yet), so building a scene needs only the HF environment:

    hf download humanoid-benchmark/kosmo_assets --repo-type dataset --local-dir cache/kosmo_assets \
        --include 'environments/19_058_hotel_guest_room/*'
    .venv_sim/bin/python evaluation/runners/task_data/a30/tools/generalization/kosmo_scenes.py cache/kosmo_assets cache/a30_kosmo \
        19_058_hotel_guest_room

The crop is deterministic: the scene_a30.usdc's sha256 is recorded in the committed table (scene_a30_sha256) for the
suite's five E scenes. The search below is the older, footprint-only one.

kosmo_scenes.py --recrop OUT_DIR ENV [ENV ...]: crop built scenes again with the current limits (no download).

a30_generalization.render_options reads them (A30_KOSMO_DIR, default cache/a30_kosmo in the repository): the
scene's start goes to the task's nominal start (5.86, -1.07), its heading to -73 deg, its floor to z 0.

Needs numpy, scipy, usd-core, pillow; CPU only.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np

COMMITTED = Path(__file__).resolve().parent/'placements_kosmo_a30.json'  # the fixed placements (kosmo_place.py)
NOMINAL = np.array([5.86, -1.07]); NOMINAL_YAW = -73.0
BOX = ((5.3, 7.3), (-3.2, -0.6))
CELL = 0.1
BAND = (0.10, 1.8)
CROP_XY_M, CROP_Z = 7.0, (-0.3, 3.5)
# at most this many splats (the most opaque kept): 7 M splats ran the shared 24 GB 4090 out of memory in the renderer
MAX_SPLATS = 3_000_000
MIN_OPACITY = 0.02
CHUNK = 200000
# the robot's own path in the task world (start -> via -> stance; a30 c13) buffered 0.45 m, and the stand 0.35 m
PATH = np.array([[5.86, -1.07], [6.3, -2.3], [6.52, -2.585]]); PATH_BUFFER = 0.45
STAND_XY = np.array([6.86, -2.613]); STAND_RADIUS = 0.35


def _in_corridor(w):
    d = np.full(len(w), np.inf)
    for a, b in zip(PATH[:-1], PATH[1:]):
        ab = b - a
        u = np.clip(((w - a) @ ab)/(ab @ ab), 0., 1.)
        d = np.minimum(d, np.linalg.norm(w - (a + u[:, None]*ab), axis=1))
    return (d < PATH_BUFFER) | (np.linalg.norm(w - STAND_XY, axis=1) < STAND_RADIUS)


def _corridor_cells():
    xs = np.arange(BOX[0][0], BOX[0][1], CELL) + CELL/2
    ys = np.arange(BOX[1][0], BOX[1][1], CELL) + CELL/2
    g = np.array([[x, y] for x in xs for y in ys])
    return int(_in_corridor(g).sum())


def _load(env):
    from pxr import Usd, UsdGeom
    scene = Usd.Stage.Open(str(env/'scene.usdc'), load=Usd.Stage.LoadNone)
    cache = UsdGeom.XformCache()
    bg = scene.GetPrimAtPath('/World/Background')
    ops = [(o.GetOpName(), o.GetOpType(), o.Get()) for o in UsdGeom.Xformable(bg).GetOrderedXformOps()]
    to_z_up = np.array(cache.GetLocalToWorldTransform(bg))  # row vectors: world = [p, 1] @ M
    floor = scene.GetPrimAtPath('/World/FloorCollider')
    size = floor.GetAttribute('size').Get() or 2.0
    m = np.array(cache.GetLocalToWorldTransform(floor))
    h = size/2
    corners = np.array([[sx*h, sy*h, sz*h, 1.] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    w = corners @ m
    floor_box = (w[:, :3].min(0), w[:, :3].max(0))
    src = Usd.Stage.Open(str(env/'gaussian.usdz'))
    chunks = [p for p in src.Traverse() if p.GetTypeName() == 'ParticleField3DGaussianSplat']
    return dict(stage=src, ops=ops, to_z_up=to_z_up, floor_z=float(floor_box[1][2]), floor_box=floor_box, chunks=chunks,
                info=dict(scene.GetRootLayer().customLayerData))


def _attrs(prim):
    """Authored per-splat arrays and the other authored attributes of a ParticleField prim."""
    import numpy as np
    pos = prim.GetAttribute('positions').Get()
    n = len(pos)
    per, other = {}, {}
    for a in prim.GetAttributes():
        if not a.HasAuthoredValue() or a.GetName() == 'extent':
            continue
        v = a.Get()
        try:
            length = len(v)
        except TypeError:
            length = None
        if length == n and a.GetTypeName().isArray:
            per[a.GetName()] = (a.GetTypeName(), np.asarray(v))
        else:
            other[a.GetName()] = (a.GetTypeName(), v)
    return per, other


def _cells(points, weight_min=3):
    keys, counts = np.unique(np.floor(points/CELL).astype(np.int64), axis=0, return_counts=True)
    return (keys[counts >= weight_min] + .5)*CELL


def _to_task(p, start, heading):
    phi = math.radians(NOMINAL_YAW - heading)
    c, s = math.cos(phi), math.sin(phi)
    return (p - start) @ np.array([[c, -s], [s, c]]).T + NOMINAL


def _in_box(w):
    return (w[:, 0] > BOX[0][0]) & (w[:, 0] < BOX[0][1]) & (w[:, 1] > BOX[1][0]) & (w[:, 1] < BOX[1][1])


def place(xyz, opacity, floor_z, floor_box):
    from scipy.spatial import cKDTree
    ok = opacity >= .2
    h = xyz[:, 2] - floor_z
    occ = _cells(xyz[ok & (h > BAND[0]) & (h < BAND[1]), :2])
    flo = _cells(xyz[ok & (np.abs(h) < .08), :2], 2)
    t_occ, t_flo = cKDTree(occ), cKDTree(flo)
    box_cells = (BOX[0][1] - BOX[0][0])*(BOX[1][1] - BOX[1][0])/CELL**2
    corridor_cells = _corridor_cells()
    lo, hi = floor_box[0][:2] + .5, floor_box[1][:2] - .5
    best = None
    for x in np.arange(lo[0], hi[0], .25):
        for y in np.arange(lo[1], hi[1], .25):
            s = np.array([x, y])
            near_o = occ[t_occ.query_ball_point(s, 5.2)]
            near_f = flo[t_flo.query_ball_point(s, 4.)]
            if len(near_f) < .5*box_cells:
                continue
            for k in range(8):
                heading = 45.*k
                wo, wf = _to_task(near_o, s, heading), _to_task(near_f, s, heading)
                in_path = int(_in_corridor(wo).sum()) if len(wo) else 0
                path_floor = float(_in_corridor(wf).sum()/corridor_cells)
                floor_frac = float(_in_box(wf).sum()/box_cells)
                if path_floor < .9 or floor_frac < .5:
                    continue
                inside = int(_in_box(wo).sum()) if len(wo) else 0
                d = near_o - s
                r = np.hypot(d[:, 0], d[:, 1])
                ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) - heading
                ang = (ang + 180) % 360 - 180
                ahead = int(((r > 1) & (r < 5) & (np.abs(ang) < 40)).sum())
                if ahead < 50:
                    continue
                key = (in_path, inside, -path_floor, -ahead)
                if best is None or key < best[0]:
                    best = (key, dict(start_xy=[round(float(x), 3), round(float(y), 3)], heading_deg=heading,
                                      path_cells=in_path, inside=inside, path_floor_fraction=round(path_floor, 3),
                                      floor_fraction=round(floor_frac, 3), ahead=ahead))
    return best[1] if best else None, occ, flo


def footprint_centre(start, heading):
    """The footprint's centre in the scene (the inverse of _to_task)."""
    c_task = np.array([np.mean(BOX[0]), np.mean(BOX[1])])
    phi = math.radians(NOMINAL_YAW - heading)
    c, s = math.cos(phi), math.sin(phi)
    return np.array([[c, -s], [s, c]]).T @ (c_task - NOMINAL) + start


def write_crop(out, data, keep_fn):
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt
    stage = Usd.Stage.CreateNew(str(out))
    stage.SetMetadata('upAxis', 'Z')
    stage.SetMetadata('metersPerUnit', 1.0)
    world = UsdGeom.Xform.Define(stage, '/World')
    stage.SetDefaultPrim(world.GetPrim())
    bg = UsdGeom.Xform.Define(stage, '/World/Background')
    bg.AddTransformOp().Set(Gf.Matrix4d(*data['to_z_up'].ravel().tolist()))
    UsdGeom.Xform.Define(stage, '/World/Background/Gaussians')
    kept_total, k = 0, 0
    buffers, other = {}, None
    def flush():
        nonlocal k, buffers
        if not buffers:
            return
        prim = stage.DefinePrim(f'/World/Background/Gaussians/chunk_{k:04d}', 'ParticleField3DGaussianSplat')
        for name, (tname, arrs) in buffers.items():
            arr = np.concatenate(arrs)
            prim.CreateAttribute(name, tname).Set(tname.type.pythonClass.FromNumpy(arr)
                                                  if hasattr(tname.type.pythonClass, 'FromNumpy') else arr)
        for name, (tname, v) in other.items():
            prim.CreateAttribute(name, tname).Set(v)
        p = np.concatenate(buffers['positions'][1])
        prim.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(
            Vt.Vec3fArray([Gf.Vec3f(*p.min(0).tolist()), Gf.Vec3f(*p.max(0).tolist())]))
        k += 1
        buffers = {}
    count = 0
    for prim in data['chunks']:
        per, oth = _attrs(prim)
        other = oth
        keep = keep_fn(per['positions'][1], per['opacities'][1])
        if not keep.any():
            continue
        for name, (tname, arr) in per.items():
            buffers.setdefault(name, (tname, []))[1].append(arr[keep])
        count += int(keep.sum())
        kept_total += int(keep.sum())
        if count >= CHUNK:
            flush()
            count = 0
    flush()
    stage.GetRootLayer().Save()
    return kept_total


def capped_keep(data, centre, floor_z):
    """The crop test (radius, height band, opacity), with the opacity floor raised so at most MAX_SPLATS pass."""
    m = data['to_z_up']

    def geometric(p, o):
        w = np.c_[np.asarray(p, np.float64), np.ones(len(p))] @ m
        return ((np.hypot(w[:, 0] - centre[0], w[:, 1] - centre[1]) < CROP_XY_M)
                & (w[:, 2] - floor_z > CROP_Z[0]) & (w[:, 2] - floor_z < CROP_Z[1]) & (np.asarray(o) >= MIN_OPACITY))
    ops = []
    for prim in data['chunks']:
        p = np.asarray(prim.GetAttribute('positions').Get())
        o = np.asarray(prim.GetAttribute('opacities').Get())
        ops.append(o[geometric(p, o)])
    ops = np.concatenate(ops)
    floor = MIN_OPACITY if len(ops) <= MAX_SPLATS else float(np.partition(ops, len(ops) - MAX_SPLATS)[len(ops) - MAX_SPLATS])
    return lambda p, o: geometric(p, o) & (np.asarray(o) >= floor)


def recrop(out, name, table):
    """Crop a built <ENV>/scene_a30.usdc again with the current limits."""
    from pxr import Usd, UsdGeom
    path = out/name/'scene_a30.usdc'
    src = Usd.Stage.Open(str(path))
    bg = src.GetPrimAtPath('/World/Background')
    data = dict(stage=src, to_z_up=np.array(UsdGeom.XformCache().GetLocalToWorldTransform(bg)),
                chunks=[p for p in src.Traverse() if p.GetTypeName() == 'ParticleField3DGaussianSplat'])
    place = table[name]
    centre = footprint_centre(np.array(place['start_xy']), place['heading_deg'])
    tmp = out/name/'scene_a30.tmp.usdc'
    kept = write_crop(tmp, data, capped_keep(data, centre, place['floor_z']))
    del data, src
    tmp.replace(path)
    place['kept'] = kept
    return kept


def preview(path, occ, flo, start, heading, floor_box):
    from PIL import Image, ImageDraw
    lo = floor_box[0][:2] - .5  # the floor collider (far stray splats left out)
    hi = floor_box[1][:2] + .5
    occ = occ[np.all((occ > lo) & (occ < hi), axis=1)]
    flo = flo[np.all((flo > lo) & (flo < hi), axis=1)]
    px = 40
    size = np.ceil((hi - lo)*px).astype(int)
    img = Image.new('RGB', tuple(size), (20, 20, 20))
    dr = ImageDraw.Draw(img)
    to = lambda p: ((p[0] - lo[0])*px, (hi[1] - p[1])*px)
    for p in flo:
        x, y = to(p); dr.rectangle([x, y, x + 3, y + 3], fill=(70, 70, 110))
    for p in occ:
        x, y = to(p); dr.rectangle([x, y, x + 3, y + 3], fill=(220, 150, 60))
    phi = math.radians(NOMINAL_YAW - heading)
    c, s = math.cos(phi), math.sin(phi)
    inv = lambda w: np.array([[c, -s], [s, c]]).T @ (np.asarray(w) - NOMINAL) + start
    box = [inv(w) for w in ((BOX[0][0], BOX[1][0]), (BOX[0][1], BOX[1][0]), (BOX[0][1], BOX[1][1]), (BOX[0][0], BOX[1][1]))]
    dr.polygon([to(b) for b in box], outline=(80, 255, 80))
    dr.line([to(inv(w)) for w in PATH], fill=(80, 255, 255), width=int(2*PATH_BUFFER*px))
    x, y = to(inv(STAND_XY)); r = STAND_RADIUS*px
    dr.ellipse([x - r, y - r, x + r, y + r], outline=(80, 255, 255), width=3)
    x, y = to(start)
    dr.ellipse([x - 6, y - 6, x + 6, y + 6], fill=(255, 60, 60))
    tip = start + .8*np.array([math.cos(math.radians(heading)), math.sin(math.radians(heading))])
    dr.line([to(start), to(tip)], fill=(255, 60, 60), width=3)
    img.save(path)


def main():
    if sys.argv[1] == '--recrop':
        out = Path(sys.argv[2])
        table_path = out/'placements_kosmo_a30.json'
        table = json.loads((table_path if table_path.is_file() else COMMITTED).read_text())
        for name in sys.argv[3:]:
            print(name, 'kept', recrop(out, name, table), flush=True)
            table_path.write_text(json.dumps(table, indent=1))
        return
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    table_path = out/'placements_kosmo_a30.json'
    table = json.loads((table_path if table_path.is_file() else COMMITTED).read_text())
    for name in sys.argv[3:]:
        env = root/'environments'/name
        data = _load(env)
        given = table.get(name)
        if given and given.get('method') == 'match079':  # kosmo_place.py's placement (matched to 079): crop only
            centre = footprint_centre(np.array(given['start_xy']), given['heading_deg'])
            (out/name).mkdir(exist_ok=True)
            given['kept'] = write_crop(out/name/'scene_a30.usdc', data, capped_keep(data, centre, data['floor_z']))
            print(name, given, flush=True)
            table_path.write_text(json.dumps(table, indent=1))
            continue
        xyz, op = [], []
        for prim in data['chunks']:
            p = np.asarray(prim.GetAttribute('positions').Get(), np.float64)
            xyz.append(np.c_[p, np.ones(len(p))] @ data['to_z_up'])
            op.append(np.asarray(prim.GetAttribute('opacities').Get(), np.float32))
        xyz, op = np.vstack(xyz)[:, :3], np.concatenate(op)
        best, occ, flo = place(xyz, op, data['floor_z'], data['floor_box'])
        if best is None:
            print(name, 'no placement', flush=True)
            table[name] = None
            continue
        start = np.array(best['start_xy'])
        centre = footprint_centre(start, best['heading_deg'])
        m, fz = data['to_z_up'], data['floor_z']

        keep = capped_keep(data, centre, fz)
        (out/name).mkdir(exist_ok=True)
        kept = write_crop(out/name/'scene_a30.usdc', data, keep)
        preview(out/name/'placement.png', occ, flo, start, best['heading_deg'], data['floor_box'])
        table[name] = dict(best, floor_z=round(fz, 4), splats=int(len(xyz)), kept=kept,
                           environment=data['info'].get('environmentName'),
                           source_scene_id=data['info'].get('sourceSceneID'))
        print(name, table[name], flush=True)
        table_path.write_text(json.dumps(table, indent=1))


if __name__ == '__main__':
    main()
