"""place_kosmo.py KOSMO_DIR OUT_JSON: the A1 placement in each kosmo_assets environment (E cross scene, visual swap;
group decision: E draws from the 25 open-sourced environments of hf://datasets/humanoid-benchmark/
kosmo_assets). Writes OUT_JSON (evaluation/task_suites/a1/kosmo_placements.json), read by
a1_generalization.render_options.

Per environment (its scene.usdc and mesh.usdz; the full capture gaussian.usdz is what the renderer shows):
- the capture frame -> Z up: the world transform scene.usdc gives /World/Background (the captures are Y down); the
  floor height: the top face of scene.usdc's /World/FloorCollider;
- the full-scene mesh (mesh.usdz, the capture frame of gaussian.usdz), sampled on its triangles, in 10 cm cells:
  floor (upward faces within 4 cm of the floor: the mesh's own floor, the densest height of upward faces within
  30 cm of the collider's top, which then becomes z 0) and obstacles (any surface 5 cm to 1.8 m above it);
- candidates: every 20 cm floor point x 16 headings; the A1 task footprint (task world x -3.1..-1.1, y -5.8..-3.6:
  the start area, the desk with the microwave and 0.15-0.4 m around) mapped into the scene at that start and heading;
  kept: at least 95 % of the footprint on the scene's floor, the fewest obstacle points in it; best among those: the
  most scene surface in view beyond the desk (task world x -4..0, y -8.5..-5.8, 0.05-2.5 m up), so the policy sees the
  room rather than empty floor;
- used (``scenes``) only where the best placement has no obstacle point in the footprint: the desk and the robot's
  path stand clear of the scene's furniture (the Sharpa placements had 6-53 cells inside: furniture through
  the desk). The others are listed in ``unplaced`` with their best count.
The robot start (task world NOMINAL, yaw -90) maps onto the chosen scene point and heading: world = Rz(yaw) * capture
+ translate, the floor at z 0; the task's own desk, microwave and bread stay (b1_gen_cameras' keep).

EXCLUDE: 01_EAI_single_room_apartment, the A1 training room itself (another capture of the eai room: not a new scene).

    .venv_sim/bin/python evaluation/runners/task_data/a1_bread_microwave/tools/generalization/place_kosmo.py <kosmo_assets dir> \\
        evaluation/task_suites/a1/kosmo_placements.json
"""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

REVISION = 'dc5c9a37dd2c2bc63befac400cd0c91abec0f0e6'  # humanoid-benchmark/kosmo_assets main
EXCLUDE = ('01_EAI_single_room_apartment',)
NOMINAL = np.array([-2.47, -3.95]); NOMINAL_YAW = -90.0  # configs/tasks/a1_bread_microwave.yaml robot_start
BOX = ((-3.1, -1.1), (-5.8, -3.6))
VIEW_BOX = ((-4.0, 0.0), (-8.5, -5.8))
CELL, STEP, HEADINGS = .10, .20, 16
FLOOR_TOL, LOW, HIGH, VIEW_HIGH = .04, .05, 1.8, 2.5
MIN_FLOOR = .95


def _rot(deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[c, -s], [s, c]])


def _box_points(box, step):
    xs = np.arange(box[0][0] + step/2, box[0][1], step)
    ys = np.arange(box[1][0] + step/2, box[1][1], step)
    return np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)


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
    lo = np.floor(np.r_[floor, obstacle].min(0)/CELL).astype(int) - 40
    hi = np.floor(np.r_[floor, obstacle].max(0)/CELL).astype(int) + 40
    shape = tuple(hi - lo + 1)

    def grid(xy):
        g = np.zeros(shape, bool)
        c = np.floor(xy/CELL).astype(int) - lo
        g[c[:, 0], c[:, 1]] = True
        return g

    floor_g, obst_g, view_g = grid(floor), grid(obstacle), grid(view)
    cand = np.unique(np.floor(floor/STEP).astype(int), axis=0)*STEP + STEP/2
    cand = cand[floor_g[tuple((np.floor(cand/CELL).astype(int) - lo).T)]]
    foot, sight = _box_points(BOX, CELL/2) - NOMINAL, _box_points(VIEW_BOX, CELL) - NOMINAL
    best = None
    for k in range(HEADINGS):
        heading = 360.*k/HEADINGS  # the robot's heading in the scene
        phi = NOMINAL_YAW - heading  # world = Rz(phi) * scene + t
        back = _rot(-phi)
        off_f, off_s = foot @ back.T, sight @ back.T

        def look(g, offsets):
            q = cand[:, None, :] + offsets[None]
            c = np.floor(q/CELL).astype(int) - lo
            inside = (c >= 0).all(-1) & (c[..., 0] < shape[0]) & (c[..., 1] < shape[1])
            c = np.clip(c, 0, np.array(shape) - 1)
            return g[c[..., 0], c[..., 1]] & inside

        hits = look(obst_g, off_f).sum(1)
        cover = look(floor_g, off_f).mean(1)
        seen = look(view_g, off_s).mean(1)
        for i in np.flatnonzero(cover >= MIN_FLOOR):
            key = (int(hits[i]), -round(float(seen[i]), 3))
            if best is None or key < best[0]:
                best = (key, dict(start_xy=cand[i].round(3).tolist(), heading_deg=heading, yaw_deg=phi,
                                  footprint_obstacle_points=int(hits[i]), footprint_floor=round(float(cover[i]), 3),
                                  view_surface=round(float(seen[i]), 3)))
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


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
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
        scenes[d.name] = dict(p, usd=f'environments/{d.name}/gaussian.usdz', prim='/World/Gaussians',
                              capture_to_z_up=matrix.round(9).tolist(), floor_z=round(floor_z, 4),
                              gaussian_sha256=sha256(gaussian), gaussian_bytes=gaussian.stat().st_size,
                              mesh_triangles=tris)
    doc = dict(source='hf://datasets/humanoid-benchmark/kosmo_assets', revision=REVISION, excluded=list(EXCLUDE),
               tool='evaluation/runners/task_data/a1_bread_microwave/tools/generalization/place_kosmo.py',
               footprint_xy_m=BOX, nominal_start=[*NOMINAL.tolist(), NOMINAL_YAW], scenes=scenes, unplaced=unplaced)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + '\n')


if __name__ == '__main__':
    main()
