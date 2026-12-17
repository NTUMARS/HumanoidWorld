"""Register a Gaussian background for the G1 clear-lane walking probe.

Prototype only. Moves the visual payload into a git-ignored bundle, authors one
static floor slab (the walking probe accepts exactly one static collider),
finds the longest straight lane with robot clearance on an occupancy grid, and
writes the asset manifest and scene config with a ``walking_probe`` block that
``gs_lab_walk.py`` consumes. Walls and furniture get no collision here.

Occupancy comes from an aligned collision mesh when the source has one (NuRec),
otherwise from opaque Gaussian centres. Both are approximate.
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
from pxr import Gf, Usd, UsdGeom
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
RES = 0.05


def triangles(P, F):
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    return (a + b + c) / 3, n


def field_transform(field):
    """Local-to-world of the splat field. pxr may not know the 3DGS schema and then
    ignores its xformOp, so compose the authored op with the parent transform."""
    op = field.GetAttribute('xformOp:transform')
    local = op.Get() if op and op.Get() is not None else Gf.Matrix4d(1)
    return np.asarray(local * UsdGeom.Xformable(field.GetParent()).ComputeLocalToWorldTransform(0)).T


def world_points(stage, mesh_ply=None):
    """Return mesh triangle centroids + normals (``mesh_ply`` in the splat capture
    frame, or a NuRec ``/World/mesh``), else Gaussian centres."""
    field = next(p for p in stage.Traverse() if p.GetTypeName() == 'ParticleField3DGaussianSplat')
    if mesh_ply is not None:
        import trimesh
        m = trimesh.load(mesh_ply, process=False)
        M = field_transform(field)
        return (*triangles(np.asarray(m.vertices) @ M[:3, :3].T + M[:3, 3], np.asarray(m.faces)),
                f'capture mesh {mesh_ply.name}')
    mesh = stage.GetPrimAtPath('/World/mesh')
    if mesh:
        P = np.asarray(mesh.GetAttribute('points').Get())
        M = np.asarray(UsdGeom.Xformable(mesh).ComputeLocalToWorldTransform(0)).T
        P = P @ M[:3, :3].T + M[:3, 3]
        F = np.asarray(mesh.GetAttribute('faceVertexIndices').Get()).reshape(-1, 3)
        return (*triangles(P, F), 'collision mesh')
    P = np.asarray(field.GetAttribute('positions').Get())
    keep = np.asarray(field.GetAttribute('opacities').Get()) > 0.5
    M = field_transform(field)
    return P[keep] @ M[:3, :3].T + M[:3, 3], None, 'Gaussian centres'


def find_lane(points, normals, floor_z, centre, radius, clearance, max_len):
    rel = points[:, 2] - floor_z
    near = np.all(np.abs(points[:, :2] - centre) < radius, axis=1)
    pts, z = points[near], rel[near]
    lo = pts[:, :2].min(0)
    shape = tuple(int(v) for v in (np.ceil((pts[:, :2].max(0) - lo) / RES).astype(int) + 1)[::-1])
    ij = ((pts[:, :2] - lo) / RES).astype(int)

    def grid(mask, k):
        g = np.zeros(shape, int)
        np.add.at(g, (ij[mask, 1], ij[mask, 0]), 1)
        return g >= k
    flat = np.ones(len(z), bool) if normals is None else np.abs(normals[near][:, 2]) > 0.9
    floor = grid((np.abs(z) < 0.05) & flat, 1)
    floor = ndimage.binary_fill_holes(ndimage.binary_closing(floor, iterations=3))
    obst = grid((z > 0.06) & (z < 1.6), 1 if normals is not None else 3)
    free = floor & ~ndimage.binary_dilation(obst, iterations=int(np.ceil(clearance / RES)))
    best = (0, None)
    ys, xs = np.nonzero(free)
    for ang in np.radians(np.arange(0, 180, 15)):
        d = np.array([np.cos(ang), np.sin(ang)])
        for sign in (1, -1):
            for k in np.random.default_rng(0).choice(len(xs), min(len(xs), 4000), replace=False):
                p = np.array([xs[k], ys[k]], float)
                n = 0
                while n * RES < max_len:
                    q = (p + sign * d * (n + 1)).round().astype(int)
                    if not (0 <= q[0] < shape[1] and 0 <= q[1] < shape[0] and free[q[1], q[0]]):
                        break
                    n += 1
                if n * RES > best[0]:
                    best = (n * RES, (p * RES + lo, np.degrees(np.arctan2(sign * d[1], sign * d[0]))))
    return best, free, lo


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--id', required=True)
    ap.add_argument('--visual', required=True, type=Path, help='Gaussian USD/USDZ to move into the bundle')
    ap.add_argument('--floor-z', type=float, default=0.0)
    ap.add_argument('--centre', type=float, nargs=2, required=True)
    ap.add_argument('--radius', type=float, default=8.0)
    ap.add_argument('--source', required=True)
    ap.add_argument('--license', required=True)
    ap.add_argument('--clearance', type=float, default=0.45)
    ap.add_argument('--walk-seconds', type=float, default=6.0)
    ap.add_argument('--copy', action='store_true', help='copy instead of move the visual payload')
    ap.add_argument('--mesh', type=Path, help='capture-frame mesh PLY (e.g. the scan mesh_raw.ply) for occupancy')
    a = ap.parse_args()
    bundle = REPO / 'assets/bundles/user' / a.id
    scene_dir = REPO / 'assets/scenes/project' / a.id
    bundle.mkdir(parents=True, exist_ok=True)
    scene_dir.mkdir(parents=True, exist_ok=True)
    (bundle / '.gitignore').write_text('*\n!.gitignore\n')
    visual = bundle / ('background' + a.visual.suffix)
    if not visual.exists():
        (shutil.copy2 if a.copy else shutil.move)(a.visual, visual)
    stage = Usd.Stage.Open(str(visual))
    pts, normals, source = world_points(stage, a.mesh)
    max_len = 0.3 * a.walk_seconds + 0.6
    (length, lane), free, lo = find_lane(pts, normals, a.floor_z, np.array(a.centre), a.radius,
                                         a.clearance, max_len)
    if lane is None or length < 1.2:
        raise SystemExit(f'No clear lane >= 1.2 m found (best {length:.2f} m)')
    start, yaw = lane
    # Floor slab: cover the free region bounding box plus margin.
    ys, xs = np.nonzero(free)
    x0, y0 = lo + np.array([xs.min(), ys.min()]) * RES - 1.0
    x1, y1 = lo + np.array([xs.max(), ys.max()]) * RES + 1.0
    sx, sy = x1 - x0, y1 - y0
    collision = scene_dir / 'collision.usda'
    collision.write_text(f'''#usda 1.0
(
    defaultPrim = "{a.id}"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{a.id}"
{{
    def Cube "floor_collision" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        rel material:binding:physics = </{a.id}/floor_physics_material>
        custom float newton:contactGap = 0
        custom float newton:contactMargin = 0
        bool physics:collisionEnabled = 1
        uniform token purpose = "proxy"
        double size = 1
        token visibility = "invisible"
        float3 xformOp:scale = ({sx:.3f}, {sy:.3f}, 0.1)
        double3 xformOp:translate = ({(x0 + x1) / 2:.3f}, {(y0 + y1) / 2:.3f}, {a.floor_z - 0.05:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }}

    def Material "floor_physics_material" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {{
        float physics:dynamicFriction = 0.7
        float physics:restitution = 0
        float physics:staticFriction = 0.7
    }}
}}
''')
    rel = lambda p: str(p.relative_to(REPO))
    asset_id = f'scene:project:{a.id}'
    manifest = {
        'id': asset_id, 'type': 'scene', 'source': a.source, 'license': a.license,
        'status': 'walking_probe_candidate',
        'files': {'visual_usd': rel(visual), 'collision_usd': rel(collision)},
        'coordinate_policy': 'Source frame; Z-up; floor slab top at floor_z; metre scale nominal',
        'collision_floor': {'bounds_xy_m': [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)],
                            'top_z_source_units': a.floor_z, 'thickness_source_units': 0.1,
                            'friction': 0.7, 'restitution': 0.0, 'contact_gap': 0.0, 'contact_margin': 0.0},
        'limitations': ['Only a flat floor slab has collision; walls and furniture are visual only.',
                        'The visual payload is git-ignored and must be re-fetched on another machine.'],
    }
    (scene_dir / 'asset.json').write_text(json.dumps(manifest, indent=2) + '\n')
    lab = json.loads((REPO / 'configs/scenes/lab_home_001.json').read_text())
    probe = lab['walking_probe']
    yaw_r = np.radians(yaw)
    fwd = [round(float(np.cos(yaw_r)), 4), round(float(np.sin(yaw_r)), 4), 0]
    probe.update({'spawn_xy_source_units': [round(float(v), 3) for v in start], 'spawn_yaw_deg': round(float(yaw), 1),
                  'route_clearance_source_units': a.clearance, 'lane': {'length_m': round(length, 2),
                  'occupancy_source': source}})
    probe['stages'] = [
        {'name': 'settle', 'seconds': 3, 'mode': 0, 'movement': [0, 0, 0], 'facing': fwd, 'speed_m_s': 0},
        {'name': 'walk', 'seconds': a.walk_seconds, 'mode': 1, 'movement': fwd, 'facing': fwd, 'speed_m_s': 0.3},
        {'name': 'stop', 'seconds': 3, 'mode': 0, 'movement': [0, 0, 0], 'facing': fwd, 'speed_m_s': 0}]
    # Camera: the first candidate ahead of or beside the lane that lies on free
    # floor, so it never ends up behind a wall.
    f2, left = np.array(fwd[:2]), np.array([-fwd[1], fwd[0]])
    tgt = start + 0.5 * length * f2
    eye = None
    for ahead, side in ((length + 1.5, 1.5), (length + 1.5, -1.5), (0.5 * length, 2.5),
                        (0.5 * length, -2.5), (length + 1.0, 0.0), (-1.5, 1.5), (-1.5, -1.5)):
        p = start + ahead * f2 + side * left
        i, j = ((p - lo) / RES).astype(int)
        if 0 <= j < free.shape[0] and 0 <= i < free.shape[1] and free[j, i]:
            eye = p
            break
    if eye is None:
        raise SystemExit('No free camera position near the lane')
    probe['video'].update({'camera_eye_source_units': [round(float(eye[0]), 3), round(float(eye[1]), 3), a.floor_z + 1.6],
                           'camera_target_source_units': [round(float(tgt[0]), 3), round(float(tgt[1]), 3), a.floor_z + 0.7]})
    config = {'schema_version': 1, 'id': a.id, 'compiler': 'gaussian_floor_v1', 'background_asset': asset_id,
              'background_field': 'visual_usd', 'collision_field': 'collision_usd', 'light_intensity': 1000,
              'instances': [], 'coordinate_policy': manifest['coordinate_policy'], 'walking_probe': probe}
    (REPO / f'configs/scenes/{a.id}.json').write_text(json.dumps(config, indent=2) + '\n')
    for index_path, group, key, value in ((REPO / 'assets/index.json', 'assets', asset_id, rel(scene_dir / 'asset.json')[len('assets/'):]),
                                          (REPO / 'configs/index.json', 'scenes', a.id, f'scenes/{a.id}.json')):
        index = json.loads(index_path.read_text())
        if index[group].get(key) != value:
            index[group] = {key: value, **index[group]}
            index_path.write_text(json.dumps(index, indent=2) + '\n')
    print(json.dumps({'id': a.id, 'lane_m': round(length, 2), 'spawn': probe['spawn_xy_source_units'],
                      'yaw_deg': probe['spawn_yaw_deg'], 'occupancy': source}))


if __name__ == '__main__':
    main()
