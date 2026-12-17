"""build_scene.py: the scanned laundry room (Sharpa-90 scene 075, HF humanoid-benchmark/task-scenes) as a registered
gaussian_floor_v1 scene: the visual file and the collision file. The scene config, the manifest and the index entries
are written by hand beside them (configs/scenes/sharpa90_laundry_075.json, assets/scenes/project/.../asset.json).

    PYTHONPATH=src .venv_sim/bin/python evaluation/runners/task_data/a4/tools/scene/build_scene.py [--source DIR] [--visual] [--report]

Source (downloaded, not in Git): <DIR>/075_gaussians.ply (3DGS point cloud, scanner frame, up is -Y, metres) and
<DIR>/usd/075/collisions.usdc (the scan's mesh, the same frame). Scene frame: (x, z, -y + floor), Z up, metres, the
laundry room's floor at z = 0: the frame of the delivered scene.usd, lifted so that the floor is at 0. The room's
walls stand at WALL_DEG to the axes; nothing is turned.

- Floor height: the median of the mesh's floor points on the open floor of the laundry room (the project's rule:
  z = 0 is the room's median lidar floor, docs/3dgs_assets_pipeline/01_floor.md).
- Visual: the Gaussians as evaluation/runners/gs_splat_to_usd.py writes them, with the known up and floor point, cropped to
  CROP_M (far floaters), into assets/bundles/user/sharpa90_laundry_075/background.usdc (--visual; 194 MB).
  tools/build_washer.py writes the same file without the Gaussians of the door it makes movable.
- Collision: one floor slab (top z = 0) and 2.5D boxes for what stands on it, from the mesh's points between MIN_Z
  and MAX_Z on a CELL grid laid along the walls (so that the plinths, the washers and the walls come out as a few
  clean boxes): a column's top (to 2 cm up to COARSE_FROM_M: the plinths; to 10 cm above: nothing there is stepped
  on), tops above TALL_M full height, equal neighbours merged. The boxes are invisible
  Cubes turned by WALL_DEG. Regions named in OPEN_UV are left free (the washer that the task replaces by its
  articulated asset; the plinth under it stays). Written to assets/scenes/project/sharpa90_laundry_075/collision.usda.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[6]
SCENE = 'sharpa90_laundry_075'
SOURCE = REPO/'cache/asset_downloads/task-scenes/scenes/075'
VISUAL = REPO/f'assets/bundles/user/{SCENE}/background.usdc'
COLLISION = REPO/f'assets/scenes/project/{SCENE}/collision.usda'
WALL_DEG = -9.0                      # the washer wall's direction from +x (fitted below, reported)
ORIGIN_XY = (-5.3, -0.45)            # about the middle of the laundry room: the origin of the wall frame (u, v)
ROOM_UV = (-3.0, -2.45, 3.0, 2.45)   # the laundry room with its walls, in the wall frame (m)
FLOOR_UV = (-2.0, -0.7, 1.9, 0.9)    # open floor before the washers: where the floor height is measured
SLAB_XY = (-8.6, -3.4, 3.2, 2.4)     # the floor slab (scene x0, y0, x1, y1): the room and the corridor before its door
CROP_M = (-14., -10., -1.5, 11., 9., 5.)
CELL, MIN_Z, MAX_Z, TALL_M, QUANTUM, MIN_POINTS = .05, .06, 1.8, 1.5, .02, 3
COARSE_FROM_M, COARSE_M = .30, .10   # tops above COARSE_FROM_M (washers, shelves) are rounded up to COARSE_M
FRICTION = .7
# name -> (u0, v0, u1, v1, from_z): columns cut down to from_z there. washer_3: the washer the task opens stands as
# the articulated asset articulated:project:sharpa90_laundry_washer_001 (tools/build_washer.py); the plinth stays.
OPEN_UV = {'washer_3': (-.92, -1.60, -.20, -.90, .20)}
MIN_OPACITY = .02


def scan_points() -> np.ndarray:
    """The scan mesh's vertices in the scene frame before the floor shift: (x, z, -y)."""
    from pxr import Usd, UsdGeom
    stage = Usd.Stage.Open(str(SOURCE/'usd/075/collisions.usdc'))
    cache, parts = UsdGeom.XformCache(), []
    for prim in stage.Traverse():
        if prim.IsA(UsdGeom.Mesh):
            points = UsdGeom.Mesh(prim).GetPointsAttr().Get()
            if points is not None:
                m = np.array(cache.GetLocalToWorldTransform(prim))
                parts.append(np.asarray(points, np.float64) @ m[:3, :3] + m[3, :3])
    p = np.concatenate(parts)
    return np.stack([p[:, 0], p[:, 2], -p[:, 1]], 1)


def wall_frame(points_xy, deg):
    a = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
    n = np.array([-a[1], a[0]])
    d = points_xy - np.asarray(ORIGIN_XY)
    return d @ a, d @ n, a, n


def floor_height(points) -> tuple:
    u, v, _, _ = wall_frame(points[:, :2], WALL_DEG)
    z = points[:, 2]
    rough = np.median(z[(u > FLOOR_UV[0]) & (u < FLOOR_UV[2]) & (v > FLOOR_UV[1]) & (v < FLOOR_UV[3])
                        & (z < np.percentile(z, 40))])
    on = (u > FLOOR_UV[0]) & (u < FLOOR_UV[2]) & (v > FLOOR_UV[1]) & (v < FLOOR_UV[3]) & (np.abs(z - rough) < .04)
    return float(np.median(z[on])), np.percentile(z[on], [10, 90]) - np.median(z[on]), int(on.sum())


def wall_angle(points) -> float:
    """The long wall behind the washers, fitted: its direction from +x (deg)."""
    u, v, a, n = wall_frame(points[:, :2], WALL_DEG)
    wall = (u > -2.6) & (u < 2.3) & (v < -1.7) & (v > -2.5) & (points[:, 2] > 1.25) & (points[:, 2] < 1.75)
    uu, vv = u[wall], v[wall]
    edges = np.arange(-2.6, 2.31, .2)   # the wall's own face per 20 cm of its length, not pipes and sockets before it
    face = [(e + .1, np.percentile(vv[(uu >= e) & (uu < e + .2)], 15)) for e in edges[:-1]
            if ((uu >= e) & (uu < e + .2)).sum() > 50]
    slope = np.polyfit(*np.array(face).T, 1)[0]
    return WALL_DEG + math.degrees(math.atan(slope))


def boxes(points, deg) -> list:
    """2.5D boxes in the wall frame: (u0, v0, u1, v1, height)."""
    u, v, _, _ = wall_frame(points[:, :2], deg)
    z = points[:, 2]
    keep = (u > ROOM_UV[0]) & (u < ROOM_UV[2]) & (v > ROOM_UV[1]) & (v < ROOM_UV[3]) & (z > MIN_Z) & (z < MAX_Z)
    u, v, z = u[keep], v[keep], z[keep]
    nu, nv = round((ROOM_UV[2] - ROOM_UV[0])/CELL), round((ROOM_UV[3] - ROOM_UV[1])/CELL)
    iu = np.clip(((u - ROOM_UV[0])/CELL).astype(int), 0, nu - 1)
    iv = np.clip(((v - ROOM_UV[1])/CELL).astype(int), 0, nv - 1)
    count = np.zeros((nv, nu), int)
    np.add.at(count, (iv, iu), 1)
    top = np.zeros((nv, nu))
    np.maximum.at(top, (iv, iu), z)
    top[count < MIN_POINTS] = 0.
    height = np.where(top >= TALL_M, MAX_Z, np.ceil(top/QUANTUM - 1e-9)*QUANTUM)
    coarse = (top > COARSE_FROM_M) & (top < TALL_M)
    height[coarse] = np.minimum(np.ceil(top[coarse]/COARSE_M - 1e-9)*COARSE_M, MAX_Z)
    height[top <= 0] = 0.
    for u0, v0, u1, v1, from_z in OPEN_UV.values():
        cu = (np.arange(nu) + .5)*CELL + ROOM_UV[0]
        cv = (np.arange(nv) + .5)*CELL + ROOM_UV[1]
        inside = ((cv[:, None] > v0) & (cv[:, None] < v1)) & ((cu[None, :] > u0) & (cu[None, :] < u1))
        height[inside] = np.minimum(height[inside], from_z)
    h = np.round(height/QUANTUM).astype(int)
    done, out = np.zeros_like(h, bool), []
    for j in range(nv):
        for i in range(nu):
            if h[j, i] == 0 or done[j, i]:
                continue
            i1 = i
            while i1 + 1 < nu and h[j, i1 + 1] == h[j, i] and not done[j, i1 + 1]:
                i1 += 1
            j1 = j
            while j1 + 1 < nv and (h[j1 + 1, i:i1 + 1] == h[j, i]).all() and not done[j1 + 1, i:i1 + 1].any():
                j1 += 1
            done[j:j1 + 1, i:i1 + 1] = True
            out.append((ROOM_UV[0] + i*CELL, ROOM_UV[1] + j*CELL, ROOM_UV[0] + (i1 + 1)*CELL,
                        ROOM_UV[1] + (j1 + 1)*CELL, h[j, i]*QUANTUM))
    return out


def cube(name, centre, size, quat=None) -> str:
    orient = '' if quat is None else f'            quatd xformOp:orient = ({quat[0]:.8f}, 0, 0, {quat[1]:.8f})\n'
    order = '"xformOp:translate", ' + ('' if quat is None else '"xformOp:orient", ') + '"xformOp:scale"'
    return (f'        def Cube "{name}" (\n'
            f'            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]\n'
            f'        )\n        {{\n            rel material:binding:physics = </{SCENE}/floor_physics_material>\n'
            f'            custom float newton:contactGap = 0\n            custom float newton:contactMargin = 0\n'
            f'            bool physics:collisionEnabled = 1\n            uniform token purpose = "proxy"\n'
            f'            double size = 1\n            token visibility = "invisible"\n'
            f'            float3 xformOp:scale = ({size[0]:.4f}, {size[1]:.4f}, {size[2]:.4f})\n{orient}'
            f'            double3 xformOp:translate = ({centre[0]:.4f}, {centre[1]:.4f}, {centre[2]:.4f})\n'
            f'            uniform token[] xformOpOrder = [{order}]\n        }}\n')


def write_collision(found, deg) -> None:
    a = np.array([math.cos(math.radians(deg)), math.sin(math.radians(deg))])
    n = np.array([-a[1], a[0]])
    quat = (math.cos(math.radians(deg)/2), math.sin(math.radians(deg)/2))
    x0, y0, x1, y1 = SLAB_XY
    text = (f'#usda 1.0\n(\n    defaultPrim = "{SCENE}"\n    metersPerUnit = 1\n    upAxis = "Z"\n'
            f'    doc = "Built by evaluation/runners/task_data/a4/tools/scene/build_scene.py from the scan mesh of Sharpa-90 scene 075"\n)\n\n'
            f'def Xform "{SCENE}"\n{{\n'
            + '    def Xform "floor"\n    {\n'
            + cube('floor_collision', ((x0 + x1)/2, (y0 + y1)/2, -.05), (x1 - x0, y1 - y0, .1))
            + '    }\n\n    def Xform "obstacles"\n    {\n')
    for k, (u0, v0, u1, v1, height) in enumerate(found):
        centre = np.asarray(ORIGIN_XY) + a*(u0 + u1)/2 + n*(v0 + v1)/2
        text += cube(f'obstacle_{k:04d}', (centre[0], centre[1], height/2), (u1 - u0, v1 - v0, height), quat)
    text += ('    }\n\n    def Material "floor_physics_material" (\n'
             '        prepend apiSchemas = ["PhysicsMaterialAPI"]\n'
             f'    )\n    {{\n        float physics:dynamicFriction = {FRICTION}\n'
             '        float physics:restitution = 0\n'
             f'        float physics:staticFriction = {FRICTION}\n    }}\n}}\n')
    COLLISION.parent.mkdir(parents=True, exist_ok=True)
    COLLISION.write_text(text)


def splats(floor):
    """The scan's Gaussians as evaluation/runners/gs_splat_to_usd.py reads them, their positions in the scene frame, and the
    capture -> scene transform (the known up and floor point: no fit)."""
    sys.path.insert(0, str(REPO/'evaluation/runners'))
    import gs_splat_to_usd as gs
    pos, scale, quat, opacity, sh = gs.load_ply(SOURCE/'075_gaussians.ply')
    up, centre = np.array([0., -1., 0.]), np.array([0., -floor, 0.])
    rot, _ = gs.align(np.asarray([centre]), up, centre)
    transform = np.eye(4)
    transform[:3, :3] = rot.as_matrix()
    transform[:3, 3] = -rot.apply(centre)
    scene = (transform[:3, :3] @ pos.T).T + transform[:3, 3]
    return dict(pos=pos, scale=scale, quat=quat, opacity=opacity, sh=sh, scene=scene, transform=transform, rot=rot,
                centre=centre)


def write_visual(floor, without=None) -> int:
    """background.usdc: the Gaussians above MIN_OPACITY inside CROP_M, less those ``without`` selects (a boolean array
    over the scan's Gaussians: the parts that move with an articulated asset)."""
    sys.path.insert(0, str(REPO/'evaluation/runners'))
    import gs_splat_to_usd as gs
    g = splats(floor)
    keep = (g['opacity'] >= MIN_OPACITY) & np.all((g['scene'] >= CROP_M[:3]) & (g['scene'] <= CROP_M[3:]), axis=1)
    if without is not None:
        keep &= ~without
    # the source named by its place in the checkout: an absolute path would differ between machines, and the file's
    # bytes with it
    metadata = {'source': (SOURCE/'075_gaussians.ply').relative_to(REPO).as_posix(), 'metres_per_unit': 1.,
                'splats': int(keep.sum()),
                'source_splats': int(len(keep)), 'crop_m': list(CROP_M), 'sh_degree': 0,
                'floor_alignment': 'known_origin', 'camera_up_capture': [0., -1., 0.],
                'capture_to_scene_rotation_xyzw': g['rot'].as_quat().tolist(),
                'capture_floor_center': g['centre'].tolist(),
                'removed_for_articulated_assets': int(0 if without is None else without.sum())}
    VISUAL.parent.mkdir(parents=True, exist_ok=True)
    gs.write_usd(VISUAL, *(g[k][keep].astype(np.float32) for k in ('pos', 'scale', 'quat', 'opacity', 'sh')),
                 g['transform'], metadata)
    return int(keep.sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--visual', action='store_true',
                        help='also write the visual file, whole (tools/build_washer.py writes it without the door)')
    args = parser.parse_args()
    points = scan_points()
    floor, spread, used = floor_height(points)
    points[:, 2] -= floor
    deg = wall_angle(points)
    found = boxes(points, deg)
    write_collision(found, deg)
    report = dict(scene=SCENE, floor_z_in_delivered_usd_m=round(floor, 4),
                  floor_spread_10_90_m=np.round(spread, 4).tolist(), floor_points=used, wall_deg=round(deg, 2),
                  origin_xy_m=ORIGIN_XY, boxes=len(found), slab_xy_m=SLAB_XY, open_uv=OPEN_UV,
                  boxes_by_height_m={f'{h:.2f}': sum(1 for b in found if abs(b[4] - h) < 1e-6)
                                     for h in sorted({round(b[4], 2) for b in found})})
    (COLLISION.parent/'build_report.json').write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    if args.visual:
        print('visual:', write_visual(floor), 'Gaussians')


if __name__ == '__main__':
    main()
