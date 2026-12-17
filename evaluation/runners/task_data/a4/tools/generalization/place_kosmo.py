"""place_kosmo.py KOSMO_DIR OUT_JSON: the a4 placement in each kosmo_assets environment (E cross scene, visual swap;
the: E draws from the 25 open-sourced environments of
hf://datasets/humanoid-benchmark/kosmo_assets, the first open-source release). The method is a9's tool of the same
name (and A1's before it), with a4's footprint. Writes OUT_JSON
(evaluation/task_suites/a4/kosmo_placements.json), read by a4_generalization.render_options.

Per environment (its scene.usdc and mesh.usdz; the full capture gaussian.usdz is what the renderer shows):
- the capture frame -> Z up: the world transform scene.usdc gives /World/Background (the captures are Y down); the
  floor height: the top face of scene.usdc's /World/FloorCollider;
- the full-scene mesh (mesh.usdz, the capture frame of gaussian.usdz), sampled on its triangles, in 10 cm cells:
  floor (upward faces within 4 cm of the floor: the mesh's own floor, the densest height of upward faces within
  30 cm of the collider's top, which then becomes z 0) and obstacles (any surface 5 cm to 1.8 m above it);
- candidates: every 20 cm floor point x 16 headings; the a4 task footprint mapped into the scene at that start and
  heading. The footprint is given in the training room's wall frame (a4_generalization.py: the robot starts at
  (u -0.20, v -0.15) facing -u, the rack stands at (u -1.90, v 0.35)): u -2.35..0.30, v -0.70..1.00, the start area
  with its +-0.15 m and +-20 deg, the walk, the rack with its feet and its +-5 cm, 0.2-0.3 m around. Kept: at least
  95 % of the footprint on the scene's floor, the fewest obstacle points in it; among those: the most wall behind the
  rack (u -2.80..-2.35, v 0.00..0.70: 10 cm cells with a surface both 0.1-0.7 m and 1.3-1.9 m up, so a table or a
  chair does not count; in tenths: a drying rack stands with its back to a wall, as in the training room, 0.5 m
  before the window wall), then the most scene surface in view beyond the rack (u -5.5..-2.35, v -1.6..2.3,
  0.05-2.5 m up);
- used (``scenes``) only where the best placement has no obstacle point in the footprint: the robot's path and the
  rack stand clear of the scene's furniture. The others are listed in ``unplaced`` with their best count.
The robot start (task world NOMINAL, yaw 165) maps onto the chosen scene point and heading: world = Rz(yaw) * capture
+ translate, the floor at z 0; the task's own rack and garment stay, the room's physics too (E is a visual swap).

EXCLUDE: 17_075_communal_laundry, the a4 training room itself (another capture of room 075: not a new scene).

    .venv_sim/bin/python evaluation/runners/task_data/a4/tools/generalization/place_kosmo.py <kosmo_assets dir> \\
        evaluation/task_suites/a4/kosmo_placements.json [--hashes]
(needs every environment's mesh.usdz and scene.usdc; --hashes only fills in the SHA-256 of the captures present)
"""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

REVISION = 'dc5c9a37dd2c2bc63befac400cd0c91abec0f0e6'  # humanoid-benchmark/kosmo_assets main
EXCLUDE = ('17_075_communal_laundry',)
NOMINAL = np.array([-5.521, -0.567]); NOMINAL_YAW = 165.0  # configs/tasks/a4.yaml robot_start
WALL_ORIGIN, WALL_DEG = np.array([-5.3, -.45]), -9.1  # the training room's wall frame (a4_generalization.py)
BOX = ((-2.35, .30), (-.70, 1.00))  # wall frame (u range, v range), as the two boxes below
WALL_BOX = ((-2.80, -2.35), (0., .70))
WALL_BANDS = ((.1, .7), (1.3, 1.9))  # a wall has a surface in both; a table or a chair only in the lower
VIEW_BOX = ((-5.5, -2.35), (-1.6, 2.3))
CELL, STEP, HEADINGS = .10, .20, 16
FLOOR_TOL, LOW, HIGH, VIEW_HIGH = .04, .05, 1.8, 2.5
MIN_FLOOR = .95


def _rot(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]])


def _box_points(box, step):
    """Sample points of a wall-frame box, in task world coordinates."""
    us = np.arange(box[0][0] + step/2, box[0][1], step)
    vs = np.arange(box[1][0] + step/2, box[1][1], step)
    uv = np.stack(np.meshgrid(us, vs), -1).reshape(-1, 2)
    c, s = math.cos(math.radians(WALL_DEG)), math.sin(math.radians(WALL_DEG))
    return WALL_ORIGIN + uv[:, :1]*np.array([c, s]) + uv[:, 1:]*np.array([-s, c])


def capture_frame(scene_usd):
    """(4x4 row-vector transform capture -> Z up, floor height in that frame) from the environment's scene.usdc."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(scene_usd), load=Usd.Stage.LoadNone)
    cache = UsdGeom.XformCache()
    matrix = np.asarray(cache.GetLocalToWorldTransform(stage.GetPrimAtPath('/World/Background')), float)
    floor = stage.GetPrimAtPath('/World/FloorCollider')
    size = float(floor.GetAttribute('size').Get())
    corners = np.array([[x*size, y*size, z*size, 1.] for x in (-.5, .5) for y in (-.5, .5) for z in (-.5, .5)])
    top = float((corners @ np.asarray(cache.GetLocalToWorldTransform(floor), float))[:, 2].max())
    return matrix, top


def surface_samples(mesh_usd, matrix, floor_z, spacing=.05, seed=0):
    """Points on the mesh's triangles (about one per spacing^2) and their face normals' z, Z up, the floor at 0."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(mesh_usd))
    points, counts, normals_z = [], [], []
    rng = np.random.default_rng(seed)
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        world = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(prim), float) @ matrix
        v = np.asarray(mesh.GetPointsAttr().Get(), float)
        v = np.c_[v, np.ones(len(v))] @ world
        v = v[:, :3] - [0., 0., floor_z]
        fc = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        fi = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        if not (fc == 3).all():  # fan-triangulate
            starts = np.r_[0, np.cumsum(fc)[:-1]]
            tris = [np.c_[np.full(c - 2, fi[s]), fi[s + 1:s + c - 1], fi[s + 2:s + c]] for s, c in zip(starts, fc)]
            tri = np.concatenate(tris)
        else:
            tri = fi.reshape(-1, 3)
        a, b, c = v[tri[:, 0]], v[tri[:, 1]], v[tri[:, 2]]
        cross = np.cross(b - a, c - a)
        area = np.linalg.norm(cross, axis=1)/2
        nz = np.abs(cross[:, 2])/np.maximum(2*area, 1e-12)
        n = rng.poisson(area/spacing**2) + 1
        idx = np.repeat(np.arange(len(tri)), n)
        r1, r2 = rng.random(len(idx)), rng.random(len(idx))
        flip = r1 + r2 > 1
        r1[flip], r2[flip] = 1 - r1[flip], 1 - r2[flip]
        p = a[idx] + r1[:, None]*(b - a)[idx] + r2[:, None]*(c - a)[idx]
        points.append(p)
        normals_z.append(nz[idx])
        counts.append(len(tri))
    return np.concatenate(points), np.concatenate(normals_z), int(sum(counts))


def floor_shift(points, normals_z):
    """The mesh floor's height above the collider top: the mode (2 cm bins) of upward faces within 30 cm."""
    z = points[(normals_z > .8) & (np.abs(points[:, 2]) < .3), 2]
    hist, edges = np.histogram(z, bins=np.arange(-.3, .3001, .02))
    i = int(hist.argmax())
    sel = z[(z >= edges[i] - .02) & (z < edges[i + 1] + .02)]
    return float(np.median(sel))


def place(points, normals_z):
    floor = points[(np.abs(points[:, 2]) < FLOOR_TOL) & (normals_z > .8)][:, :2]
    obstacle = points[(points[:, 2] > LOW) & (points[:, 2] < HIGH)][:, :2]
    view = points[(points[:, 2] > LOW) & (points[:, 2] < VIEW_HIGH)][:, :2]
    bands = [points[(points[:, 2] > lo_) & (points[:, 2] < hi_)][:, :2] for lo_, hi_ in WALL_BANDS]
    lo = np.floor(np.r_[floor, obstacle].min(0)/CELL).astype(int) - 40
    hi = np.floor(np.r_[floor, obstacle].max(0)/CELL).astype(int) + 40
    shape = tuple(hi - lo + 1)

    def grid(xy):
        g = np.zeros(shape, bool)
        c = np.floor(xy/CELL).astype(int) - lo
        g[c[:, 0], c[:, 1]] = True
        return g

    floor_g, obst_g, view_g = grid(floor), grid(obstacle), grid(view)
    wall_g = grid(bands[0]) & grid(bands[1])
    cand = np.unique(np.floor(floor/STEP).astype(int), axis=0)*STEP + STEP/2
    cand = cand[floor_g[tuple((np.floor(cand/CELL).astype(int) - lo).T)]]
    foot, sight = _box_points(BOX, CELL/2) - NOMINAL, _box_points(VIEW_BOX, CELL) - NOMINAL
    behind = _box_points(WALL_BOX, CELL) - NOMINAL
    best = None
    for k in range(HEADINGS):
        heading = 360.*k/HEADINGS  # the robot's heading in the scene
        phi = NOMINAL_YAW - heading  # world = Rz(phi) * scene + t
        back = _rot(-phi)
        off_f, off_s, off_w = foot @ back.T, sight @ back.T, behind @ back.T

        def look(g, offsets):
            q = cand[:, None, :] + offsets[None]
            c = np.floor(q/CELL).astype(int) - lo
            inside = (c >= 0).all(-1) & (c[..., 0] < shape[0]) & (c[..., 1] < shape[1])
            c = np.clip(c, 0, np.array(shape) - 1)
            return g[c[..., 0], c[..., 1]] & inside

        hits = look(obst_g, off_f).sum(1)
        cover = look(floor_g, off_f).mean(1)
        seen = look(view_g, off_s).mean(1)
        walled = look(wall_g, off_w).mean(1)
        for i in np.flatnonzero(cover >= MIN_FLOOR):
            key = (int(hits[i]), -round(float(walled[i]), 1), -round(float(seen[i]), 3))
            if best is None or key < best[0]:
                best = (key, dict(start_xy=cand[i].round(3).tolist(), heading_deg=heading, yaw_deg=phi,
                                  footprint_obstacle_points=int(hits[i]), footprint_floor=round(float(cover[i]), 3),
                                  wall_behind_rack=round(float(walled[i]), 3), view_surface=round(float(seen[i]), 3)))
    if best is None:
        raise RuntimeError('no candidate with the footprint on the floor')
    result = best[1]
    t = NOMINAL - _rot(result['yaw_deg']) @ np.asarray(result['start_xy'])
    result['translate_xy_m'] = t.round(4).tolist()
    return result


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def fill_hashes(root, out):
    """--hashes: the SHA-256 and size of every placed environment's gaussian.usdz that is present under ``root`` (the
    placements were searched on the meshes; the captures of the environments in use are downloaded afterwards)."""
    doc = json.loads(out.read_text())
    for name, scene in doc['scenes'].items():
        gaussian = root/scene['usd']
        if gaussian.is_file():
            scene['gaussian_sha256'], scene['gaussian_bytes'] = sha256(gaussian), gaussian.stat().st_size
            print(name, scene['gaussian_sha256'][:16], scene['gaussian_bytes'], flush=True)
    out.write_text(json.dumps(doc, indent=1) + '\n')


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    if '--hashes' in sys.argv:
        return fill_hashes(root, out)
    envs = sorted(d for d in (root/'environments').iterdir() if (d/'mesh.usdz').is_file() and d.name not in EXCLUDE)
    scenes, unplaced = {}, {}
    for d in envs:
        matrix, floor_z = capture_frame(d/'scene.usdc')
        points, nz, tris = surface_samples(d/'mesh.usdz', matrix, floor_z)
        shift = floor_shift(points, nz)
        points[:, 2] -= shift
        floor_z += shift
        p = place(points, nz)
        print(d.name, p, flush=True)
        if p['footprint_obstacle_points']:
            unplaced[d.name] = dict(footprint_obstacle_points=p['footprint_obstacle_points'],
                                    footprint_floor=p['footprint_floor'])
            continue
        gaussian = d/'gaussian.usdz'
        have = gaussian.is_file()
        scenes[d.name] = dict(p, usd=f'environments/{d.name}/gaussian.usdz', prim='/World/Gaussians',
                              capture_to_z_up=matrix.round(9).tolist(), floor_z=round(floor_z, 4),
                              gaussian_sha256=sha256(gaussian) if have else None,
                              gaussian_bytes=gaussian.stat().st_size if have else None,
                              mesh_triangles=tris)
    doc = dict(source='hf://datasets/humanoid-benchmark/kosmo_assets', revision=REVISION, excluded=list(EXCLUDE),
               tool='evaluation/runners/task_data/a4/tools/generalization/place_kosmo.py', wall_frame=dict(origin_xy_m=WALL_ORIGIN.tolist(), wall_deg=WALL_DEG), wall_box_uv_m=WALL_BOX,
               view_box_uv_m=VIEW_BOX, footprint_uv_m=BOX, nominal_start=[*NOMINAL.tolist(), NOMINAL_YAW], scenes=scenes, unplaced=unplaced)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + '\n')


if __name__ == '__main__':
    main()
