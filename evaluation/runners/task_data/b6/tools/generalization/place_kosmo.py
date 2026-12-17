"""place_kosmo.py KOSMO_DIR OUT_JSON --task b6|b7: the b6 / b7 E cross-scene placements in the kosmo_assets
environments (E rooms only from the 25 environments of hf://datasets/humanoid-benchmark/kosmo_assets,
in place of main's Sharpa scenes sharpa11_20261107, which are not among them). Writes OUT_JSON
(evaluation/runners/task_data/b6/kosmo_placements_<task>.json), read by b6_generalization / b7_generalization
render_options. The A1 tool (main debug/tasks/a1_bread_microwave/tools/generalization/place_kosmo.py) with the b6 / b7
task footprint, start and view:

- b6: the robot start [-3.075, -2.10] yaw 172, footprint x -5.65..-2.55, y -2.65..-0.95 (start, cart, bin and 0.5 m
  around them; main's Sharpa search, evaluation/runners/task_data/b6/tools/generalization/place_scenes.py), view beyond
  the bin (x -8.5..-5.65, y -3.5..0.5);
- b7: the robot start [-2.25, -3.058] yaw 0, footprint x -2.7..1.1, y -3.65..-2.45 (the start, the side table at x -0.89,
  the hamper at 0.37 and the stand at 0.63 on y -3.04 (configs/tasks/b9.json) and 0.45-0.6 m around them), view beyond
  the stand (x 1.1..4.0, y -4.5..-1.5).

Per environment (scene.usdc and mesh.usdz; the renderer shows the full capture gaussian.usdz, a visual swap: physics
stays the task's room):
- the capture frame -> Z up: the world transform scene.usdc gives /World/Background; the floor height: the top face of
  scene.usdc's /World/FloorCollider, refined to the mesh's own floor;
- the mesh sampled on its triangles in 10 cm cells: floor (upward faces within 4 cm) and obstacles (5 cm to 1.8 m);
- candidates: every 20 cm floor point x 16 headings; kept: at least 95 % of the footprint on the scene's floor, the
  fewest obstacle points in it; best among those: the most scene surface in view;
- used (``scenes``) only with no obstacle point in the footprint; the others are listed in ``unplaced``.

EXCLUDE: 01_EAI_single_room_apartment, the training room itself.

    .venv_sim/bin/python evaluation/runners/task_data/b6/tools/generalization/place_kosmo.py <kosmo_assets dir> \\
        evaluation/runners/task_data/b6/kosmo_placements_b6.json --task b6
"""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

REVISION = 'dc5c9a37dd2c2bc63befac400cd0c91abec0f0e6'  # humanoid-benchmark/kosmo_assets main
EXCLUDE = ('01_EAI_single_room_apartment',)
TASKS = dict(
    b6=dict(nominal=(-3.075, -2.10), yaw=172.0, box=((-5.65, -2.55), (-2.65, -0.95)), view=((-8.5, -5.65), (-3.5, 0.5))),
    b7=dict(nominal=(-2.25, -3.058), yaw=0.0, box=((-2.7, 1.1), (-3.65, -2.45)), view=((1.1, 4.0), (-4.5, -1.5))))
NOMINAL, NOMINAL_YAW, BOX, VIEW_BOX = None, None, None, None  # set from TASKS by main()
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
    import argparse
    global NOMINAL, NOMINAL_YAW, BOX, VIEW_BOX
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kosmo_dir', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--task', choices=tuple(TASKS), required=True)
    parser.add_argument('--mesh-dir', type=Path, help='where mesh.usdz / scene.usdc are, if not under kosmo_dir')
    args = parser.parse_args()
    spec = TASKS[args.task]
    NOMINAL, NOMINAL_YAW, BOX, VIEW_BOX = np.array(spec['nominal']), spec['yaw'], spec['box'], spec['view']
    root, out, meshes = args.kosmo_dir, args.out, args.mesh_dir or args.kosmo_dir
    envs = sorted(d for d in (meshes/'environments').iterdir() if (d/'mesh.usdz').is_file() and d.name not in EXCLUDE)
    scenes, unplaced = {}, {}
    for d in envs:
        matrix, floor_z = capture_frame(d/'scene.usdc')
        points, nz, tris = surface_samples(d/'mesh.usdz', matrix, floor_z)
        shift = floor_shift(points, nz)
        points[:, 2] -= shift
        floor_z += shift
        try:
            p = place(points, nz)
        except RuntimeError as error:  # no start where the footprint lies on the scene's floor
            print(d.name, error, flush=True)
            unplaced[d.name] = dict(footprint_obstacle_points=None, footprint_floor=None, reason=str(error))
            continue
        print(d.name, p, flush=True)
        if p['footprint_obstacle_points']:
            unplaced[d.name] = dict(footprint_obstacle_points=p['footprint_obstacle_points'],
                                    footprint_floor=p['footprint_floor'])
            continue
        gaussian = root/'environments'/d.name/'gaussian.usdz'
        scenes[d.name] = dict(p, usd=f'environments/{d.name}/gaussian.usdz', prim='/World/Gaussians',
                              capture_to_z_up=matrix.round(9).tolist(), floor_z=round(floor_z, 4),
                              gaussian_sha256=sha256(gaussian), gaussian_bytes=gaussian.stat().st_size,
                              mesh_triangles=tris)
    doc = dict(source='hf://datasets/humanoid-benchmark/kosmo_assets', revision=REVISION, excluded=list(EXCLUDE),
               tool='evaluation/runners/task_data/b6/tools/generalization/place_kosmo.py', task=args.task,
               footprint_xy_m=BOX, nominal_start=[*NOMINAL.tolist(), NOMINAL_YAW], scenes=scenes, unplaced=unplaced)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1) + '\n')


if __name__ == '__main__':
    main()
