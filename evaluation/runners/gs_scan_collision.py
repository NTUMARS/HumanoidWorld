"""Floor and obstacle collision boxes for a registered Gaussian scene, from a scan mesh or from its splats.

Prototype. The floor is one horizontal slab at the registered floor height spanning the scanned floor of the
spawn room (floor evidence near the floor plane, cut at walls). Walls and furniture become boxes: points above
the floor are binned on a 2.5D grid, each cell keeps its top height, and cells are merged greedily into
floor-standing boxes. Overhangs (table undersides) become solid; this is meant for walking, not for reaching
under furniture. Boxes avoid MuJoCo's convex-hull treatment of a single room mesh.

Point sources:

- A capture mesh (e.g. a scan's ``mesh_raw.ply``) in the splat capture frame, placed with the splat field's
  transform: triangle centroids, and upward triangles near the floor for the slab.
- ``--splats``: opaque Gaussian centres of the scene's registered visual USD (each field's own transform
  applied), for scans without a mesh. Splats are noisier than lidar and their centres sit slightly inside
  surfaces, so this path filters more: a cell needs ``--min-hits`` centres between ``--min-z`` and
  ``--support-max-z`` (the robot's height), which drops lamps and racks hanging above the robot instead of
  turning them into floor-standing pillars; its top is the ``--min-hits``-th highest centre, so one floater
  cannot raise it; 8-connected groups holding fewer than ``--min-component-splats`` centres are dropped as
  floaters; gaps narrower than ``2 * --close-radius`` are closed; the registered fixed objects' collision
  footprints plus ``--exclude-margin`` stay free (they bring their own collision). White walls and glass give few
  opaque centres, so perimeter gaps a disk of ``--seal-radius`` cannot pass are plugged at their mouths, what
  lies outside the room (seen through windows) is dropped, and the room's outer layer gets ``--wall-top`` and is
  thickened outwards to ``--wall-thickness`` behind the visible face.
  Floor evidence for the slab uses fainter splats (``--floor-min-opacity``): floors are often reconstructed with
  faint splats.

``--halfspace`` also writes ``collision_halfspace.usda``: it references ``collision.usda`` and replaces only the
finite floor cube by a Z-up plane at its top (the EAI precedent for heavy robots). Its floor is unbounded, so the
report checks that the spawn's free floor is enclosed by boxes.

    .venv_sim/bin/python evaluation/runners/gs_scan_collision.py eai_room_001 ~/Downloads/B3/output/mesh/mesh_raw.ply
    .venv_sim/bin/python evaluation/runners/gs_scan_collision.py my_scan_001 --splats --spawn 0.8 0.4 \\
        --halfspace --receipt-dir assets/bundles/user/my_scan_001/derived/collision_v1
"""
import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from pxr import Sdf, Usd, UsdGeom, UsdPhysics
from scipy import ndimage

sys.path.insert(0, str(Path(__file__).parent))
from gs_walk_scene_setup import REPO, field_transform, world_points  # noqa: E402


def height_grid(points, bounds, floor_z, res, min_z, max_z, min_hits):
    x0, y0, x1, y1 = bounds
    shape = (int(np.ceil((y1 - y0) / res)), int(np.ceil((x1 - x0) / res)))
    z = points[:, 2] - floor_z
    keep = (z > min_z) & (z < max_z) & (points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] >= y0) & (points[:, 1] < y1)
    i = ((points[keep, 1] - y0) / res).astype(int)
    j = ((points[keep, 0] - x0) / res).astype(int)
    hits = np.zeros(shape, int)
    np.add.at(hits, (i, j), 1)
    top = np.zeros(shape)
    np.maximum.at(top, (i, j), z[keep])
    occupied = ndimage.binary_closing(ndimage.binary_opening(hits >= min_hits), iterations=1)
    # keep each cell's measured top height; only cells added by the closing borrow a neighbour's height
    filled = occupied & (hits < min_hits)
    top = np.where(filled, ndimage.grey_dilation(top, size=3), top)
    return np.where(occupied, top, 0.), occupied


def merge_boxes(top, occupied, tolerance):
    """Greedy rectangles over occupied cells whose heights stay within ``tolerance``."""
    used = np.zeros_like(occupied)
    boxes = []
    rows, cols = occupied.shape
    for r in range(rows):
        for c in range(cols):
            if not occupied[r, c] or used[r, c]:
                continue
            h0 = top[r, c]
            ok = lambda rr, cc: occupied[rr, cc] and not used[rr, cc] and abs(top[rr, cc] - h0) <= tolerance
            c1 = c
            while c1 + 1 < cols and ok(r, c1 + 1):
                c1 += 1
            r1 = r
            while r1 + 1 < rows and all(ok(r1 + 1, cc) for cc in range(c, c1 + 1)):
                r1 += 1
            used[r:r1 + 1, c:c1 + 1] = True
            boxes.append((r, c, r1, c1, float(top[r:r1 + 1, c:c1 + 1].max())))
    return boxes


# splat source -------------------------------------------------------------------------------------------------------

def splat_points(stage, min_opacity):
    """Gaussian centres above ``min_opacity`` (scene frame: each field's own transform applied) and opacities."""
    points, opacities = [], []
    for field in (p for p in stage.Traverse() if p.GetTypeName() == 'ParticleField3DGaussianSplat'):
        P = np.asarray(field.GetAttribute('positions').Get(), float)
        opacity = np.asarray(field.GetAttribute('opacities').Get(), float)
        M = field_transform(field)
        keep = opacity > min_opacity
        points.append(P[keep] @ M[:3, :3].T + M[:3, 3])
        opacities.append(opacity[keep])
    if not points:
        raise SystemExit('No ParticleField3DGaussianSplat in the visual USD')
    return np.concatenate(points), np.concatenate(opacities)


def splat_height_grid(points, bounds, floor_z, res, min_z, max_z, support_max_z, min_hits):
    """Per cell: top (the ``min_hits``-th highest centre between ``min_z`` and ``max_z``), centre count in that
    band, and support (centres between ``min_z`` and ``support_max_z``)."""
    x0, y0, x1, y1 = bounds
    shape = (int(np.ceil((y1 - y0) / res)), int(np.ceil((x1 - x0) / res)))
    z = points[:, 2] - floor_z
    keep = (z > min_z) & (z < max_z) & (points[:, 0] >= x0) & (points[:, 0] < x1) & (points[:, 1] >= y0) & (points[:, 1] < y1)
    cell = ((points[keep, 1] - y0) / res).astype(int) * shape[1] + ((points[keep, 0] - x0) / res).astype(int)
    zk = z[keep]
    n = shape[0] * shape[1]
    hits = np.bincount(cell, minlength=n)
    support = np.bincount(cell[zk < support_max_z], minlength=n)
    zs = zk[np.lexsort((zk, cell))]  # by cell, then height
    end = np.cumsum(hits)
    has = hits > 0
    top = np.zeros(n)
    top[has] = zs[end[has] - np.minimum(hits[has], min_hits)]
    return top.reshape(shape), hits.reshape(shape), support.reshape(shape)


def fixed_object_footprints(config):
    """XY convex hull of each registered fixed object's collision geometry at its scene pose."""
    from scipy.spatial import ConvexHull
    from scipy.spatial.transform import Rotation
    sys.path.insert(0, str(REPO / 'src'))
    from humanoid_newton.runtime.project_catalog import asset_file
    footprints = []
    for item in config.get('fixed_objects', []):
        path = asset_file(item['asset_id'], 'newton_usd')
        stage = Usd.Stage.Open(str(path))
        bbox = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.proxy,
                                                          UsdGeom.Tokens.render, UsdGeom.Tokens.guide])
        corners = []
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            if prim.IsA(UsdGeom.Mesh):
                P = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), float)
                M = np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T
                corners.append(P @ M[:3, :3].T + M[:3, 3])
            else:
                box = bbox.ComputeWorldBound(prim).ComputeAlignedRange()
                lo, hi = np.asarray(box.GetMin()), np.asarray(box.GetMax())
                corners.append(np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])]))
        if not corners:
            continue
        P = np.concatenate(corners) @ Rotation.from_euler('xyz', item['rotation_deg'], degrees=True).as_matrix().T
        P += np.asarray(item['position_m'], float)
        xy = P[:, :2]
        footprints.append({'name': item['name'], 'asset_id': item['asset_id'], 'newton_usd': str(Path(path).relative_to(REPO)),
                           'polygon_xy_m': xy[ConvexHull(xy).vertices].round(4).tolist()})
    return footprints


def polygon_cells(shape, bounds, res, polygon, grow):
    """Cells whose square comes within ``grow`` of a convex counter-clockwise polygon (separating-axis test on
    the polygon's edges; slightly conservative at its corners)."""
    x0, y0 = bounds[:2]
    X, Y = np.meshgrid(x0 + (np.arange(shape[1]) + .5) * res, y0 + (np.arange(shape[0]) + .5) * res)
    poly = np.asarray(polygon, float)
    inside = np.ones(shape, bool)
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        n = np.array([q[1] - p[1], p[0] - q[0]]) / np.linalg.norm(q - p)  # outward normal
        inside &= (X - p[0]) * n[0] + (Y - p[1]) * n[1] <= grow + res / 2 * (abs(n[0]) + abs(n[1]))
    return inside


def disk(radius_cells):
    r = int(radius_cells)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx ** 2 + yy ** 2 <= r * r


def enclosure(occupied, seed, clearance_cells=0):
    """Free cells 4-connected to ``seed`` (after growing obstacles by ``clearance_cells``), and whether they
    reach the grid border, i.e. leak out of the boxed room."""
    blocked = ndimage.binary_dilation(occupied, structure=disk(clearance_cells)) if clearance_cells else occupied
    labels, _ = ndimage.label(~blocked)
    if labels[seed] == 0:
        return None, False
    region = labels == labels[seed]
    return region, bool(region[0].any() or region[-1].any() or region[:, 0].any() or region[:, -1].any())


def seal_room(occupied, top, seed, radius_cells):
    """Plug perimeter gaps narrower than about ``2 * radius_cells`` so the spawn's free floor is enclosed.

    A disk of that radius (a robot) cannot pass such a gap: the area it can sweep from the spawn stops at the gap's
    mouth. Free cells next to that area which connect to the grid border without crossing it are the gap mouths;
    they become plugs. Enclosed slivers (room corners, behind furniture) are not plugged, so the room stays as
    measured and only its perimeter is completed. Plugs take the highest top within the radius (the wall beside
    the gap). Returns the occupancy and tops with plugs, the plug mask, and whether the disk still leaks."""
    se = disk(radius_cells)
    swept, leaks = enclosure(occupied, seed, radius_cells)
    plug = np.zeros_like(occupied)
    if swept is None or leaks:
        return occupied, top, plug, True
    swept = ndimage.binary_dilation(swept, structure=se) & ~occupied
    rest = ~occupied & ~swept
    labels, _ = ndimage.label(rest)
    border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    outside = np.isin(labels, border[border > 0])
    plug = outside & ndimage.binary_dilation(swept)
    top = np.where(plug, ndimage.grey_dilation(np.where(occupied, top, 0.), footprint=se), top)
    return occupied | plug, top, plug, False


# outputs ------------------------------------------------------------------------------------------------------------

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def layer_files(path):
    """A USD layer and the layers and assets it composes, recursively."""
    seen, todo = [], [Path(path).resolve()]
    while todo:
        p = todo.pop()
        if p in seen or not p.is_file():
            continue
        seen.append(p)
        if p.suffix in ('.usd', '.usda', '.usdc'):
            layer = Sdf.Layer.FindOrOpen(str(p))
            todo += [Path(layer.ComputeAbsolutePath(d)) for d in layer.GetCompositionAssetDependencies()]
    return seen


def write_halfspace(path, scene_id, base, slab_centre, slab_size, floor_z):
    """Optional solid-ground variant (EAI precedent): reference ``base`` and replace only the finite floor cube by a
    Z-up plane at its top surface. Obstacles, physics material and contact settings come from ``base`` unchanged."""
    path.write_text(f'''#usda 1.0
(
    defaultPrim = "{scene_id}"
    metersPerUnit = 1
    upAxis = "Z"
    doc = "Optional solid-ground collision representation. References {base.name} (scan obstacles and physics material); replaces only the finite floor cube by a Z-up halfspace at the same top surface. No obstacle, friction, contact softness or visual changes."
)

def Xform "{scene_id}" (
    prepend references = @{base.name}@</{scene_id}>
)
{{
    def Plane "floor_collision"
    {{
        uniform token axis = "Z"
        double width = {slab_size[0]:.3f}
        double length = {slab_size[1]:.3f}
        double3 xformOp:translate = ({slab_centre[0]:.3f}, {slab_centre[1]:.3f}, {floor_z:g})
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }}
}}
''')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scene_id')
    ap.add_argument('mesh', type=Path, nargs='?', help='capture-frame mesh PLY (omit with --splats)')
    ap.add_argument('--res', type=float, default=0.05, help='grid cell (m)')
    ap.add_argument('--min-z', type=float, default=0.06, help='ignore scan floor bumps below this height (m)')
    ap.add_argument('--max-z', type=float, default=2.2, help='ignore ceiling and lamps above this height (m)')
    ap.add_argument('--min-hits', type=int, help='points a cell needs (default: 2 mesh triangles, 3 splat centres)')
    ap.add_argument('--margin', type=float, default=1.0, help='grow the floor-slab bounds so walls just outside get boxes (m)')
    ap.add_argument('--wall-cut', type=float, default=0.25, help='floor is split at obstacles taller than 0.5 m grown by this (m)')
    ap.add_argument('--tolerance', type=float, default=0.01, help='height spread allowed inside one box (m)')
    ap.add_argument('--spawn', type=float, nargs=2, metavar=('X', 'Y'),
                    help='a point on the room floor (default: the scene config walking_probe spawn)')
    ap.add_argument('--halfspace', action='store_true',
                    help='also write collision_halfspace.usda (floor cube replaced by a Z-up plane) and register it')
    ap.add_argument('--dry-run', action='store_true',
                    help='write the collision layers and report under cache/outputs only; leave the scene unchanged')
    ap.add_argument('--receipt-dir', type=Path, help='write build_receipt.json and the cell grids here')
    sp = ap.add_argument_group('splat source')
    sp.add_argument('--splats', action='store_true', help="opaque Gaussian centres of the scene's visual USD instead of a mesh")
    sp.add_argument('--visual', type=Path, help='splat USD (default: the registered visual_usd)')
    sp.add_argument('--min-opacity', type=float, default=0.3,
                    help='obstacle evidence: Gaussian opacity above this (0.5 leaves gaps in white walls)')
    sp.add_argument('--floor-min-opacity', type=float, default=0.1, help='floor evidence (slab extent): opacity above this')
    sp.add_argument('--support-max-z', type=float, default=1.85,
                    help='a cell needs --min-hits centres below this height (m; the robot height): hanging items above it get no box')
    sp.add_argument('--min-component-splats', type=int, default=20,
                    help='drop 8-connected occupied groups holding fewer centres (floaters)')
    sp.add_argument('--close-radius', type=float, default=0.1, help='close gaps narrower than twice this (m)')
    sp.add_argument('--exclude-margin', type=float, default=0.05,
                    help="no boxes within this distance of the registered fixed objects' collision footprints (m)")
    sp.add_argument('--seal-radius', type=float, default=0.25,
                    help='plug room-perimeter gaps a disk of this radius cannot pass, at their mouths only (m; 0: off)')
    sp.add_argument('--wall-top', type=float, default=2.2,
                    help="top of the boxed room's outer layer (walls, doors, windows; m; 0: keep measured tops)")
    sp.add_argument('--wall-thickness', type=float, default=0.2,
                    help='the outer layer is thickened outwards, behind the visible wall face, to this (m)')
    sp.add_argument('--room-reach', type=float, default=0.1,
                    help='drop groups farther than --wall-cut plus this from the room floor, and cells farther than that '
                         'beyond the floor slab (the outside seen through windows; m)')
    a = ap.parse_args()
    if a.splats == (a.mesh is not None):
        ap.error('give either a capture mesh or --splats')
    min_hits = a.min_hits if a.min_hits is not None else (3 if a.splats else 2)

    scene_dir = REPO / 'assets/scenes/project' / a.scene_id
    asset_path = scene_dir / 'asset.json'
    config_path = REPO / 'configs/scenes' / f'{a.scene_id}.json'
    asset = json.loads(asset_path.read_text())
    config = json.loads(config_path.read_text())
    inputs = {'asset_manifest': {'path': str(asset_path.relative_to(REPO)), 'sha256': sha256(asset_path)},
              'scene_config': {'path': str(config_path.relative_to(REPO)), 'sha256': sha256(config_path)}}
    floor = asset['collision_floor']
    floor_z = floor['top_z_source_units'] if 'top_z_source_units' in floor else floor['top_z_m']
    probe = config.get('walking_probe')
    spawn = a.spawn if a.spawn else probe['spawn_xy_source_units']
    bounds = np.asarray(floor['bounds_xy_m']) + np.array([-1, -1, 1, 1]) * a.margin
    x0, y0 = bounds[:2]
    seed = (int((spawn[1] - y0) / a.res), int((spawn[0] - x0) / a.res))
    stats, footprints = {}, []
    plug = None
    if a.splats:
        visual = REPO / (a.visual if a.visual else asset['files']['visual_usd'])
        inputs['visual_usd'] = [{'path': str(p.relative_to(REPO)), 'sha256': sha256(p)} for p in layer_files(visual)]
        pts, opacity = splat_points(Usd.Stage.Open(str(visual)), min(a.min_opacity, a.floor_min_opacity))
        floor_xy = pts[(np.abs(pts[:, 2] - floor_z) < .04) & (opacity > a.floor_min_opacity), :2]
        floor_xy = floor_xy[np.all((floor_xy >= bounds[:2]) & (floor_xy < bounds[2:]), axis=1)]
        points = pts[opacity > a.min_opacity]
        source = f'Gaussian centres of {visual.name}, opacity > {a.min_opacity}'
        top, hits, support = splat_height_grid(points, bounds, floor_z, a.res, a.min_z, a.max_z, a.support_max_z, min_hits)
        stats['opaque_centres'] = int(len(points))
        stats['floor_evidence_centres'] = int(len(floor_xy))
        stats['cells_with_centres'] = int((hits > 0).sum())
        stats['cells_with_min_hits'] = int((hits >= min_hits).sum())
        occupied = support >= min_hits
        stats['cells_supported'] = int(occupied.sum())
        stats['cells_dropped_hanging'] = int(((hits >= min_hits) & ~occupied).sum())
        labels, n = ndimage.label(occupied, structure=np.ones((3, 3)))
        sums = ndimage.sum_labels(hits, labels, np.arange(1, n + 1))
        occupied = np.isin(labels, 1 + np.flatnonzero(sums >= a.min_component_splats))
        stats['groups_dropped_floaters'] = int((sums < a.min_component_splats).sum())
        stats['cells_dropped_floaters'] = int(stats['cells_supported'] - occupied.sum())
        footprints = fixed_object_footprints(config)
        excluded = np.zeros_like(occupied)
        for item in footprints:
            excluded |= polygon_cells(occupied.shape, bounds, a.res, item['polygon_xy_m'], a.exclude_margin)
            inputs.setdefault('fixed_objects', []).append(
                {'name': item['name'], 'asset_id': item['asset_id'], 'newton_usd': item['newton_usd'],
                 'sha256': sha256(REPO / item['newton_usd'])})
        stats['cells_dropped_fixed_objects'] = int((occupied & excluded).sum())
        occupied &= ~excluded
        if a.close_radius > 0:
            closed = ndimage.binary_closing(occupied, structure=disk(round(a.close_radius / a.res))) & ~excluded
            filled = closed & ~occupied
            # gap cells take the highest neighbouring top within the closing radius
            top = np.where(filled, ndimage.grey_dilation(np.where(occupied, top, 0.), footprint=disk(round(a.close_radius / a.res))), top)
            occupied |= closed
            stats['cells_added_closing'] = int(filled.sum())
        if a.seal_radius > 0:
            occupied, top, plug, unsealed = seal_room(occupied, top, seed, round(a.seal_radius / a.res))
            plug &= ~excluded
            occupied &= ~excluded
            stats['cells_added_seal'] = int(plug.sum())
            if unsealed:
                print(f'Notice: gaps wider than {2 * a.seal_radius} m remain in the room perimeter; no plugs added', flush=True)
        top = np.where(occupied, top, 0.)
    else:
        stage = Usd.Stage.Open(str(REPO / asset['files']['visual_usd']))
        points, normals, source = world_points(stage, a.mesh)
        top, occupied = height_grid(points, bounds, floor_z, a.res, a.min_z, a.max_z, min_hits)
        # floor footprint: upward-facing triangles within 4 cm of the floor plane
        up = (np.abs(points[:, 2] - floor_z) < .04) & (normals[:, 2] > .9)
        floor_xy = points[up, :2]

    rows, cols = top.shape
    i, j = ((floor_xy[:, 1] - y0) / a.res).astype(int), ((floor_xy[:, 0] - x0) / a.res).astype(int)
    ok = (i >= 0) & (i < rows) & (j >= 0) & (j < cols)
    footprint = np.zeros((rows, cols), bool)
    footprint[i[ok], j[ok]] = True
    footprint = ndimage.binary_fill_holes(ndimage.binary_closing(footprint, iterations=2))
    # keep the room that contains the spawn: cut the floor at walls (obstacle cells grown by ``wall_cut``),
    # take the spawn's region, then grow it back up to the walls
    grow = int(np.ceil(a.wall_cut / a.res))
    cut = footprint & ~ndimage.binary_dilation(occupied & (top > .5), iterations=grow)
    labels, _ = ndimage.label(cut)
    if a.splats and not labels[seed]:
        raise SystemExit(f'Spawn {spawn} is not on the cut floor: choose a point on open floor')
    room = labels == labels[seed]
    footprint = footprint & ndimage.binary_dilation(room, iterations=grow + 1)
    if a.splats:
        # drop what lies outside the room (e.g. seen through windows): occupied groups that do not come within
        # ``wall_cut + room_reach`` of the room floor, and any cell farther than that beyond the floor slab
        reach = grow + int(np.ceil(a.room_reach / a.res))
        labels, _ = ndimage.label(occupied, structure=np.ones((3, 3)))
        near = np.unique(labels[ndimage.binary_dilation(room, structure=disk(reach)) & occupied])
        kept = np.isin(labels, near[near > 0])
        rr, cc = np.nonzero(footprint)
        slab = np.zeros_like(kept)
        slab[max(rr.min() - reach, 0):rr.max() + reach + 1, max(cc.min() - reach, 0):cc.max() + reach + 1] = True
        kept &= slab
        stats['cells_dropped_outside_room'] = int((occupied & ~kept).sum())
        occupied = kept
        top = np.where(occupied, top, 0.)
        # the room's outer layer (cells next to the free space outside the boxed room) is wall, door or window;
        # white paint, frosted and clear glass give few opaque centres, so its measured top is often far too low
        region, leaks = enclosure(occupied, seed)
        if a.wall_top > 0 and region is not None and not leaks:
            labels, _ = ndimage.label(~occupied)
            border = np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
            outside = np.isin(labels, border[border > 0])
            outer = occupied & ndimage.binary_dilation(outside)
            stats['outer_wall_cells'] = int(outer.sum())
            stats['outer_wall_cells_raised'] = int((outer & (top < a.wall_top)).sum())
            top = np.where(outer, np.maximum(top, a.wall_top), top)
            # thicken that layer outwards, into the wall body behind the visible face: a one-cell wall lets a heavy
            # robot pushing into it cross the box midplane (the thin-floor failure); the room side is unchanged
            if a.wall_thickness > a.res:
                back = outside & ndimage.binary_dilation(outer, structure=disk(round(a.wall_thickness / a.res) - 1))
                stats['wall_backing_cells'] = int(back.sum())
                occupied |= back
                top = np.where(back, a.wall_top, top)
        elif a.wall_top > 0:
            print('Notice: the boxed room is open; outer wall tops left as measured', flush=True)
        stats['cells_final'] = int(occupied.sum())
    boxes = merge_boxes(top, occupied, a.tolerance)
    # one horizontal slab spanning the room's floor footprint (walls may overlap its edges)
    rr, cc = np.nonzero(footprint)
    fx0, fy0 = x0 + cc.min() * a.res, y0 + rr.min() * a.res
    fx1, fy1 = x0 + (cc.max() + 1) * a.res, y0 + (rr.max() + 1) * a.res
    floor_prim = f'''
    def Cube "floor_collision" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
    )
    {{
        rel material:binding:physics = </{a.scene_id}/floor_physics_material>
        custom float newton:contactGap = 0
        custom float newton:contactMargin = 0
        bool physics:collisionEnabled = 1
        uniform token purpose = "proxy"
        double size = 1
        token visibility = "invisible"
        float3 xformOp:scale = ({fx1 - fx0:.3f}, {fy1 - fy0:.3f}, 0.1)
        double3 xformOp:translate = ({(fx0 + fx1) / 2:.3f}, {(fy0 + fy1) / 2:.3f}, {floor_z - .05:.4f})
        uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
    }}
'''
    prims = []
    for k, (r0, c0, r1, c1, h) in enumerate(boxes):
        sx, sy = (c1 - c0 + 1) * a.res, (r1 - r0 + 1) * a.res
        cx, cy = x0 + (c0 * a.res + sx / 2), y0 + (r0 * a.res + sy / 2)
        prims.append(f'''
        def Cube "obstacle_{k:04d}" (
            prepend apiSchemas = ["PhysicsCollisionAPI", "MaterialBindingAPI"]
        )
        {{
            rel material:binding:physics = </{a.scene_id}/floor_physics_material>
            bool physics:collisionEnabled = 1
            uniform token purpose = "proxy"
            double size = 1
            token visibility = "invisible"
            float3 xformOp:scale = ({sx:.3f}, {sy:.3f}, {h:.3f})
            double3 xformOp:translate = ({cx:.3f}, {cy:.3f}, {floor_z + h / 2:.4f})
            uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:scale"]
        }}''')
    out = REPO / 'cache/outputs' / f'gs_scan_collision_{a.scene_id}'
    out.mkdir(parents=True, exist_ok=True)
    collision = (out if a.dry_run else scene_dir) / 'collision.usda'
    collision.write_text(f'''#usda 1.0
(
    defaultPrim = "{a.scene_id}"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{a.scene_id}"
{{
{floor_prim}
    def Xform "obstacles"
    {{{''.join(prims)}
    }}

    def Material "floor_physics_material" (
        prepend apiSchemas = ["PhysicsMaterialAPI"]
    )
    {{
        float physics:dynamicFriction = {floor['friction']}
        float physics:restitution = {floor['restitution']}
        float physics:staticFriction = {floor['friction']}
    }}
}}
''')
    halfspace = None
    if a.halfspace:
        halfspace = collision.with_name('collision_halfspace.usda')
        write_halfspace(halfspace, a.scene_id, collision, ((fx0 + fx1) / 2, (fy0 + fy1) / 2), (fx1 - fx0, fy1 - fy0), floor_z)
    floor['bounds_xy_m'] = [round(float(v), 3) for v in (fx0, fy0, fx1, fy1)]
    if not a.dry_run:
        if halfspace is not None:
            asset['files']['collision_halfspace_usd'] = str(halfspace.relative_to(REPO))
        asset_path.write_text(json.dumps(asset, indent=2) + '\n')

    # Top view: height (white = tall) with box outlines, for a quick visual check.
    img = Image.fromarray((np.clip(top / a.max_z, 0, 1) * 255).astype(np.uint8)[::-1]).convert('RGB').resize(
        (top.shape[1] * 4, top.shape[0] * 4), Image.NEAREST)
    draw = ImageDraw.Draw(img)
    rows = top.shape[0]
    for r0, c0, r1, c1, _ in boxes:
        draw.rectangle((c0 * 4, (rows - 1 - r1) * 4, (c1 + 1) * 4 - 1, (rows - r0) * 4 - 1), outline=(255, 80, 0))
    if probe:
        sx, sy = probe['spawn_xy_source_units']
        c, r = (sx - x0) / a.res * 4, (rows - (sy - y0) / a.res) * 4
        draw.ellipse((c - 8, r - 8, c + 8, r + 8), outline=(0, 200, 255), width=3)
    seal = None
    if a.splats:
        pix = lambda x, y: ((x - x0) / a.res * 4, (rows - (y - y0) / a.res) * 4)
        if plug is not None:
            for r, c in zip(*np.nonzero(plug & occupied)):  # perimeter plugs, not measured cells
                draw.rectangle((c * 4 + 1, (rows - 1 - r) * 4 + 1, c * 4 + 2, (rows - 1 - r) * 4 + 2), fill=(0, 255, 0))
        draw.rectangle((*pix(fx0, fy1), *pix(fx1, fy0)), outline=(40, 120, 255), width=2)
        for item in footprints:
            draw.polygon([pix(*p) for p in item['polygon_xy_m']], outline=(255, 0, 255))
        c, r = pix(*spawn)
        draw.ellipse((c - 8, r - 8, c + 8, r + 8), outline=(0, 200, 255), width=3)
        # with an unbounded (halfspace) floor only the boxes keep the robot in the room
        region, leaks = enclosure(occupied, seed)
        _, leaks_robot = enclosure(occupied, seed, int(np.ceil(.2 / a.res)))
        seal = {'free_cells_4_connected_to_spawn': int(region.sum()), 'leaks_at_cell_size': leaks,
                'leaks_for_0_2_m_radius': leaks_robot}
    img.save(out / 'top_view.png')
    report = {'scene': a.scene_id, 'mesh': str(a.mesh), 'occupancy_source': source, 'boxes': len(boxes),
              'floor_slab_m': [round(float(fx1 - fx0), 2), round(float(fy1 - fy0), 2)],
              'floor_bounds_xy_m': floor['bounds_xy_m'],
              'occupied_cells': int(occupied.sum()), 'grid_shape': list(top.shape), 'res_m': a.res,
              'min_z_m': a.min_z, 'max_z_m': a.max_z, 'tolerance_m': a.tolerance}
    if a.splats:
        report.update({'mesh': None, 'collision_usd': str(collision.relative_to(REPO)), 'dry_run': a.dry_run,
                       'halfspace_usd': str(halfspace.relative_to(REPO)) if halfspace else None,
                       'spawn_xy_m': list(spawn), 'filters': stats, 'enclosure': seal,
                       'fixed_object_footprints': footprints})
    (out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    if a.receipt_dir:
        receipt_dir = a.receipt_dir if a.receipt_dir.is_absolute() else REPO / a.receipt_dir
        receipt_dir.mkdir(parents=True, exist_ok=True)
        img.save(receipt_dir / 'top_view.png')
        np.savez_compressed(receipt_dir / 'grids.npz', top_m=top, occupied=occupied, footprint=footprint, room=room,
                            plug=plug if plug is not None else np.zeros_like(occupied), bounds_xy_m=bounds, res_m=a.res)
        outputs = {name: {'path': str(p.relative_to(REPO)), 'sha256': sha256(p), 'size_bytes': p.stat().st_size}
                   for name, p in (('collision_usd', collision), ('collision_halfspace_usd', halfspace)) if p}
        receipt = {'scene': a.scene_id, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds'),
                   'generator': {'path': str(Path(__file__).resolve().relative_to(REPO)), 'sha256': sha256(__file__)},
                   'command': sys.argv, 'inputs': inputs,
                   'parameters': {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(a).items()} | {'min_hits': min_hits},
                   'outputs': outputs, 'report': report,
                   'manifest_updated': not a.dry_run}
        (receipt_dir / 'build_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('scene', 'occupancy_source', 'boxes', 'floor_slab_m', 'floor_bounds_xy_m')}
                     | {'filters': stats, 'enclosure': seal}) if a.splats else json.dumps(report))


if __name__ == '__main__':
    main()
