"""Build the registered soft tufted chair cushion (task b4) from the owner's Gaussian-splat scan of the real cushion.

Run explicitly with the simulator Python; runtime loads the outputs and never imports this converter. The source scan
stays unchanged under assets/bundles/user/tufted_cushion_scan_20261101 (scanned 2026-11-01).

The scan is a room-scale capture around the cushion hanging by its two ties from a drying-rack bar, so both faces and
the edges are seen. The converter fits the cushion's mid-plane (PCA of the opaque splats around SEED_CENTRE_M),
orients it (+Z the slub-woven front, which the owner calls the patterned face; +Y towards the tied edge), measures the
square outline and the thickness, straightens the slight bend of the hanging cushion, and keeps the cushion's splats
and its laundry tag. The ties (delete them), the rack and the room are dropped.

Physics is a free tetrahedral volume for the production `soft_volume` loader (engine/home_soft/soft_volume.py): a
structured grid over the outline with TET_LAYERS through a smooth thickness profile fitted to the scan. The mass is
the owner's weighing (239 g). Young's modulus reproduces the owner's plate test (a 1 kg plate, 15 cm across, presses
the middle down about 5 cm); see YOUNG_PA. The display is the tetrahedral surface coloured from the splats (the
runtime skin) plus the splats themselves with a tetrahedral binding for a deforming splat renderer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ASSET_DIR = Path(__file__).resolve().parent
ROOT = ASSET_DIR.parents[3]
ASSET_ID = 'object:project:tufted_cushion_scan_001'
SOURCE = ROOT/'assets/bundles/user/tufted_cushion_scan_20261101/scan/output/ply-result/point_cloud/iteration_100/point_cloud.ply'
OUTPUT_USD = ASSET_DIR/'tufted_cushion_scan.usdc'
VOLUME, VISUAL, PHYSICS = ASSET_DIR/'volume.npz', ASSET_DIR/'visual.npz', ASSET_DIR/'physics.json'
# The middle of the hanging cushion in scan coordinates, and the scan direction of the front face's normal (the
# slub-woven face, rendered and confirmed by the owner on 2026-11-01).
SEED_CENTRE_M, SEED_RADIUS_M = (-.085, -.394, -.453), .17
FRONT_HINT = (-.652, -.753, -.088)
SEED_OPACITY, BODY_OPACITY = .5, .5
GRID_M, STRAP_OPEN_M = .005, .04  # outline raster; an opening wider than a tie strap removes the straps
EDGE_PERCENTILE = .3              # outline edges from the opaque body splats (fuzzy rims excluded)
CELL_M, MIN_CELL_SPLATS = .03, 30  # thickness survey: per cell the 3rd/97th percentile across the cushion
# Cross-sections of the straightened scan close the edges into sewn seams 1-3.5 cm thick (1 cm at the tied edge);
# fuzzy rim splats would otherwise pull the fitted edge thickness up to the puff's. The 3x3 tufting (puffs about
# 7 cm, tuft lines about 5 cm) is averaged into the smooth profile.
RIM_RANGE_M = (.015, .0301)
KEEP_MARGIN_M, MIN_OPACITY, MAX_SPLAT_SCALE_M = .012, .05, .02
# The laundry tag hangs from the tied edge beside one tie; it is kept. Tie straps continue up to the bar, the tag stops.
TAG_BAND_M, STRAP_BAND_M, TAG_COLUMN_M = (.004, .045), (.05, .09), .01
# 2.4 cm cells, 3 layers (closed-loop evaluation must be fast; was 1.2 cm, 5 layers, 6732 particles,
# needing 40 VBD iterations): 1224 particles, converged at 10 iterations (README Coarse mesh)
TET_CELL_M, TET_LAYERS, EDGE_ROW = .024, 3, .4
# Along the tied edge (u, the asset's x) the cells are finer: 2.4 cm left gaps between the seam's particles that the
# INSPIRE thumb slipped into and the fingers pressed into (task b4, 2026-11-03 00:24): 1.6 cm (1.2 cm converged worse:
# 46-50 deg on the table edge at 10-15 VBD iterations)
TET_CELL_U_M = .016
MASS_KG = .239  # weighed by the owner, 2026-11-01
# The cotton cover: a membrane over the surface triangles (VBD neo-Hookean, N/m). Without it the fill alone stretched
# like taffy under a pinch (hung from two pinches: 116 % longer, edges up to 10x; the robot's carry dragged it to the
# floor and the solve blew up, b4 2026-11-02); hang test evaluation/runners/tufted_cushion_hang_test.py. 100 N/m: 8.5 %
# (50/150/300 N/m: 9.2/6.3/6.2 %); stiffer covers need a fill too soft to hold the plate (200 N/m: the plate went
# through). The real cover's slack is not modelled: it would let the plate sink with a stiffer cover.
# the plate test above was inaccurate; remeasured, an 800 g cup about 8 cm across presses the cushion
# about 4 cm. evaluation/runners/tufted_cushion_plate_test.py --mass 0.8 --radius 0.04 (report beside this file), fill and
# cover scaled together from the plate fit (240 Pa, 100 N/m: the cup 5.51 cm): 360/150 4.58 cm, 440/183 3.90 cm,
# 600/250 3.07 cm. The real cushion's taut, stuffed cover makes it much stiffer in bending than in compression; this
# isotropic fill cannot have both (a held-out cantilever needs about 4 kPa to stay level).
# bending_n_m: dihedral bending across the cover's surface edges, an effective term for the stuffed, tufted cover,
# fitted to the owner's table-edge test at 40 VBD iterations (two thirds over the edge: 34.8 deg for 34; README Bending)
COVER = dict(stretch_n_per_m=183., area_n_per_m=183., damping_n_s_per_m=1.83, bending_n_m=2.5, bending_damping=.025)
# Cup test reproduced by evaluation/runners/tufted_cushion_plate_test.py (report beside this file), with the cover.
YOUNG_PA = 250.  # the inset mesh, 12 VBD iterations: the cup 3.22 cm (owner 4 cm; owner: need not be that soft)
POISSON = .15        # fibre batting; not measured
# Viscosity on the strain rate (VBD tetrahedral damping). A resting cushion does not move: at 1 Pa s the particles on
# the floor chatter at 6 cm/s (99th percentile); 10 Pa s (relaxation about 10 ms at YOUNG_PA) brings it to 5 mm/s.
# Not measured; the b12 cushion lost VBD convergence only from 30 Pa s at five times this stiffness.
DAMPING_PA_S = 10.
FRICTION = .7        # cotton on cotton/rubber; not measured
CONTACT_STIFFNESS_N_PER_M, CONTACT_DAMPING, CONTACT_MARGIN_M = 5.e4, 1., .004
# Contact skin of the particles. The rest mesh is raised by it, so the skin of the bottom particles rests on z 0: a
# cushion placed with its particles on the support is kicked up by the overlap (seen in the plate test).
PARTICLE_RADIUS_M, FRICTION_EPSILON_M_S = .002, .01
# The contact radius written to physics.json: 2 mm let the INSPIRE thumb pass between the 1.2 cm-spaced particles into
# the seam (README Coupling, 2026-11-02); the mesh keeps the 2 mm skin placement above.
CONTACT_RADIUS_M = .012  # 2.4 cm particle spacing: the gaps between surface particles about 1 cm
# The lower half of the particles within EDGE_BAND_M of the outline (the seam's underside) contact at EDGE_RADIUS_M: at
# 12 mm the thumb could not go under the seam (task b4, 2026-11-02 23:15); the whole seam at 6 mm left 2 cm gaps that
# the gripping fingers on its top sank into (22:19).
EDGE_RADIUS_M, EDGE_BAND_M = .006, .012
# INSET_M > 0 (--contact-radius): the particle surface that far inside the fitted surface, so the contact skin is the
# visual surface; seams keep at least SEAM_MIN_M of particles through their thickness. 0: the placement above.
INSET_M, SEAM_MIN_M = CONTACT_RADIUS_M, .008


def fingerprint(path: Path) -> dict:
    path = path.resolve(strict=True)
    return dict(path=path.relative_to(ROOT).as_posix(), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                size_bytes=path.stat().st_size)


def load_ply(path: Path):
    """Original 3DGS point_cloud.ply: log scales, logit opacity, rot (w, x, y, z), f_dc (degree 0)."""
    with open(path, 'rb') as f:
        header = []
        while (line := f.readline().decode().strip()) != 'end_header':
            header.append(line.split())
        count = next(int(h[2]) for h in header if h[:2] == ['element', 'vertex'])
        names = [h[2] for h in header if h[0] == 'property']
        v = np.fromfile(f, dtype=[(n, '<f4') for n in names], count=count)
    g = lambda *n: np.stack([np.asarray(v[k], np.float64) for k in n], axis=1)
    quat = g('rot_1', 'rot_2', 'rot_3', 'rot_0')
    quat /= np.linalg.norm(quat, axis=1, keepdims=True)
    return dict(pos=g('x', 'y', 'z'), scale=np.exp(g('scale_0', 'scale_1', 'scale_2')), quat=quat,
                opacity=1/(1 + np.exp(-np.asarray(v['opacity'], np.float64))), dc=g('f_dc_0', 'f_dc_1', 'f_dc_2'))


def outline_axes(u, v):
    """In-plane edge directions of the square body: minimum-area rectangle of the opaque splats' raster after
    an opening that removes the tie straps."""
    import cv2
    lo = np.array([u.min(), v.min()])
    ij = ((np.c_[u, v] - lo)/GRID_M).astype(int)
    raster = np.zeros(ij.max(0)[::-1] + 1, np.uint8)
    raster[ij[:, 1], ij[:, 0]] = 255
    raster = cv2.morphologyEx(raster, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    k = int(round(STRAP_OPEN_M/GRID_M)) | 1
    raster = cv2.morphologyEx(raster, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raster)
    body = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    rows, cols = np.nonzero(labels == body)
    angle = np.radians(cv2.minAreaRect(np.c_[cols, rows].astype(np.float32))[2])
    return np.array([np.cos(angle), np.sin(angle)]), np.array([-np.sin(angle), np.cos(angle)])


def measure(splats):
    """Cushion frame in scan coordinates, outline, straightening surface and thickness survey."""
    pos, opa = splats['pos'], splats['opacity']
    seed = (np.linalg.norm(pos - SEED_CENTRE_M, axis=1) < SEED_RADIUS_M) & (opa > SEED_OPACITY)
    centre = pos[seed].mean(0)
    e1, e2, normal = np.linalg.svd(pos[seed] - centre, full_matrices=False)[2]
    normal = normal if normal @ FRONT_HINT > 0 else -normal
    rel = pos - centre
    w = rel @ normal
    near = (np.abs(w) < .09) & (np.linalg.norm(rel - np.outer(w, normal), axis=1) < .36) & (opa > BODY_OPACITY)
    a1, a2 = outline_axes(rel[near] @ e1, rel[near] @ e2)
    axes = [a1[0]*e1 + a1[1]*e2, a2[0]*e1 + a2[1]*e2]
    up = np.array([0., 0., 1.])  # the ties hang the tied edge uppermost
    y_axis = max(axes, key=lambda a: abs(a @ up))
    y_axis = y_axis if y_axis @ up > 0 else -y_axis
    x_axis = np.cross(y_axis, normal)
    rotation = np.stack([x_axis, y_axis, normal])  # rows: scan -> cushion frame
    local = rel @ rotation.T
    mid_xy = np.zeros(2)
    for _ in range(2):  # the seed centre is not the outline centre: measure, recentre, measure again
        x, y = local[:, 0] - mid_xy[0], local[:, 1] - mid_xy[1]
        body = near & (np.abs(x) < .26) & (y > -.26) & (y < .24)
        side = lambda sel, axis, q: float(np.percentile(local[body & sel, axis], q))
        # The tag sits on the tied edge at one end, the ties at both ends: the tied edge is read between them.
        x_lo, x_hi = side(np.abs(y) < .12, 0, EDGE_PERCENTILE), side(np.abs(y) < .12, 0, 100 - EDGE_PERCENTILE)
        y_lo, y_hi = side(np.abs(x) < .12, 1, EDGE_PERCENTILE), side(np.abs(x) < .07, 1, 100 - EDGE_PERCENTILE)
        mid_xy = np.array([(x_lo + x_hi)/2, (y_lo + y_hi)/2])
        half = np.array([(x_hi - x_lo)/2, (y_hi - y_lo)/2])
    xy = local[:, :2] - mid_xy
    # Thickness survey and the bend of the hanging cushion (quadratic mid-surface, weighted by splat count).
    edges = [np.arange(-h, h + 1e-9, CELL_M) for h in half]
    cells = []
    inside = body & (np.abs(xy[:, 0]) <= half[0]) & (np.abs(xy[:, 1]) <= half[1])
    for i in range(len(edges[0]) - 1):
        for j in range(len(edges[1]) - 1):
            s = (inside & (xy[:, 0] >= edges[0][i]) & (xy[:, 0] < edges[0][i + 1])
                 & (xy[:, 1] >= edges[1][j]) & (xy[:, 1] < edges[1][j + 1]))
            if s.sum() >= MIN_CELL_SPLATS:
                top, bottom = np.percentile(local[s, 2], [97, 3])
                cells.append(((edges[0][i] + edges[0][i + 1])/2, (edges[1][j] + edges[1][j + 1])/2,
                              top - bottom, (top + bottom)/2, s.sum()))
    cells = np.array(cells)
    quad = lambda X, Y: np.c_[np.ones_like(X), X, Y, X*X, X*Y, Y*Y]
    sw = np.sqrt(cells[:, 4])
    bend = np.linalg.lstsq(quad(cells[:, 0], cells[:, 1])*sw[:, None], cells[:, 3]*sw, rcond=None)[0]
    return dict(centre=centre, rotation=rotation, local=local, xy=xy, half=half, mid_xy=mid_xy, cells=cells,
                bend=bend, quad=quad)


def profile(u, v, half, thick, power, rim):
    """Full thickness of a pillow: thick * e(u/a) * e(v/b), e(s) = sqrt(1 - |s|^power), at least rim."""
    e = lambda s: np.sqrt(np.clip(1 - np.abs(s)**power, 0, 1))
    return np.maximum(thick*e(u/half[0])*e(v/half[1]), rim)


def fit_profile(m):
    """Least-squares (count weighted) fit of the thickness survey."""
    c = m['cells']
    best = None
    for power in np.arange(2., 12.01, .25):
        for rim in np.arange(*RIM_RANGE_M, .0025):
            shape = profile(c[:, 0], c[:, 1], m['half'], 1., power, 0.)
            ok = shape > 0
            thick = float(np.sum(c[ok, 4]*shape[ok]*c[ok, 2])/np.sum(c[ok, 4]*shape[ok]**2))
            err = float(np.sum(c[:, 4]*(profile(c[:, 0], c[:, 1], m['half'], thick, power, rim) - c[:, 2])**2)
                        / c[:, 4].sum())
            if best is None or err < best[0]:
                best = (err, thick, float(power), float(rim))
    return dict(thickness_m=best[1], power=best[2], rim_m=best[3], rms_m=best[0]**.5)


def tag_mask(m, opacity):
    """Splats of the laundry tag: just beyond the tied edge, in columns the tie straps do not continue above."""
    xy, z = m['xy'], m['local'][:, 2]
    b = m['half'][1]
    flat = (np.abs(z) < .06) & (opacity > BODY_OPACITY) & (np.abs(xy[:, 0]) < m['half'][0] + .02)
    band = flat & (xy[:, 1] > b + TAG_BAND_M[0]) & (xy[:, 1] < b + TAG_BAND_M[1])
    strap = flat & (xy[:, 1] > b + STRAP_BAND_M[0]) & (xy[:, 1] < b + STRAP_BAND_M[1])
    bins = np.arange(-m['half'][0] - .02, m['half'][0] + .02 + TAG_COLUMN_M, TAG_COLUMN_M)
    count = np.histogram(xy[band, 0], bins)[0]
    strap_count = np.histogram(xy[strap, 0], bins)[0]
    near_strap = np.convolve(strap_count, np.ones(3), 'same') > 0  # a strap leans across neighbouring columns
    tag_cols = (count >= 20) & ~near_strap
    if not tag_cols.any():
        raise ValueError('laundry tag not found beside the tied edge')
    cols = np.flatnonzero(tag_cols)  # the largest contiguous run of tag columns
    runs = np.split(cols, np.flatnonzero(np.diff(cols) > 1) + 1)
    run = max(runs, key=len)
    lo, hi = bins[run[0]], bins[run[-1] + 1]
    return (xy[:, 1] > b - .005) & (xy[:, 1] < b + TAG_BAND_M[1]) & (xy[:, 0] >= lo) & (xy[:, 0] < hi) & (np.abs(z) < .06)


def tet_mesh(half, fit):
    """Structured grid over the outline (cells of about TET_CELL_M, an extra row near each edge), TET_LAYERS through
    the fitted thickness, each hexahedral cell split into the 6 tetrahedra around its main diagonal (conforming)."""
    def nodes(h, size):  # uniform, plus one row EDGE_ROW of a cell inside each edge, where the seam closes steeply
        cell = 2*h/max(1, round(2*h/size))
        inner = h - EDGE_ROW*cell
        return np.unique(np.r_[np.linspace(-h, h, round(2*h/cell) + 1), -inner, inner])
    ua, va = nodes(half[0] - INSET_M, TET_CELL_U_M), nodes(half[1] - INSET_M, TET_CELL_M)
    n = np.array([len(ua) - 1, len(va) - 1])
    u, v, s = np.meshgrid(ua, va, np.linspace(-1, 1, TET_LAYERS + 1), indexing='ij')
    t = profile(u, v, half, fit['thickness_m'], fit['power'], fit['rim_m'])
    if INSET_M:
        t = np.maximum(t - 2*INSET_M, SEAM_MIN_M)
    lift = 0. if INSET_M else PARTICLE_RADIUS_M
    points = np.stack([u, v, lift + fit['thickness_m']/2 + s*t/2], -1).reshape(-1, 3)
    vid = np.arange(len(points)).reshape(u.shape)
    tets = []
    for i in range(n[0]):
        for j in range(n[1]):
            for k in range(TET_LAYERS):
                c = lambda a, b, d: vid[i + a, j + b, k + d]
                for a, b in (((1, 0, 0), (1, 1, 0)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (1, 1, 0)),
                             ((0, 1, 0), (0, 1, 1)), ((0, 0, 1), (1, 0, 1)), ((0, 0, 1), (0, 1, 1))):
                    tets.append([c(0, 0, 0), c(*a), c(*b), c(1, 1, 1)])
    tets = np.asarray(tets, np.int32)
    e = points[tets]
    vol = np.einsum('ij,ij->i', np.cross(e[:, 1] - e[:, 0], e[:, 2] - e[:, 0]), e[:, 3] - e[:, 0])
    tets[vol < 0] = tets[vol < 0][:, [0, 2, 1, 3]]
    return points, tets, float(np.abs(vol).sum()/6)


def surface(points, tets):
    """Boundary triangles (faces used by one tetrahedron), wound outward."""
    faces = np.concatenate([tets[:, [0, 2, 1]], tets[:, [0, 1, 3]], tets[:, [0, 3, 2]], tets[:, [1, 2, 3]]])
    key = np.sort(faces, axis=1)
    _, first, counts = np.unique(key, axis=0, return_index=True, return_counts=True)
    faces = faces[first[counts == 1]]
    centre = points.mean(0)
    tri = points[faces]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    inward = np.einsum('ij,ij->i', normal, tri.mean(1) - centre) < 0
    faces[inward] = faces[inward][:, [0, 2, 1]]
    return faces.astype(np.int32)


def barycentric_binding(points, tets, query):
    """Containing (or nearest, extrapolated) tetrahedron and barycentric weights of each query point."""
    from scipy.spatial import cKDTree
    corners = points[tets]
    inverse = np.linalg.inv(np.stack([corners[:, i] - corners[:, 0] for i in (1, 2, 3)], axis=2))
    _, candidates = cKDTree(corners.mean(1)).query(query, k=12)
    best_id = np.zeros(len(query), np.int64)
    best_w = np.zeros((len(query), 4))
    best_score = np.full(len(query), -np.inf)
    for c in candidates.T:
        local = np.einsum('nij,nj->ni', inverse[c], query - corners[c, 0])
        w = np.c_[1 - local.sum(1), local]
        score = w.min(1)
        better = score > best_score
        best_id[better], best_w[better], best_score[better] = c[better], w[better], score[better]
    return best_id.astype(np.int32), best_w, inverse


def build(output: Path = OUTPUT_USD) -> dict:
    from pxr import Gf, Sdf, Usd, UsdGeom, Vt
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation
    splats = load_ply(SOURCE)
    m = measure(splats)
    fit = fit_profile(m)
    xy, opacity = m['xy'], splats['opacity']
    straight = m['local'][:, 2] - m['quad'](xy[:, 0], xy[:, 1]) @ m['bend']
    t = profile(xy[:, 0], xy[:, 1], m['half'], fit['thickness_m'], fit['power'], fit['rim_m'])
    body = ((np.abs(xy[:, 0]) <= m['half'][0] + KEEP_MARGIN_M) & (np.abs(xy[:, 1]) <= m['half'][1] + KEEP_MARGIN_M)
            & (np.abs(straight) <= t/2 + KEEP_MARGIN_M))
    tag = tag_mask(m, opacity)
    keep = (body | tag) & (opacity > MIN_OPACITY) & (splats['scale'].max(1) < MAX_SPLAT_SCALE_M)
    pos = np.c_[xy[keep], straight[keep] + fit['thickness_m']/2 + (0. if INSET_M else PARTICLE_RADIUS_M)]
    quat = (Rotation.from_matrix(m['rotation'])*Rotation.from_quat(splats['quat'][keep])).as_quat()  # xyzw
    colour = np.clip(.5 + .28209*splats['dc'][keep], 0, 1)

    points, tets, volume = tet_mesh(m['half'], fit)
    faces = surface(points, tets)
    used = np.unique(faces)
    # Display colour of the surface: the mean of the nearest opaque kept splats.
    opaque = opacity[keep] > BODY_OPACITY
    _, near = cKDTree(pos[opaque]).query(points, k=24)
    vertex_colour = colour[opaque][near].mean(1)
    splat_tet, splat_weights, tet_inverse = barycentric_binding(points, tets, pos)
    density = MASS_KG/volume

    np.savez(VOLUME, vertices=points, tets=tets, surface_faces=faces,
             rest_volumes=np.abs(np.einsum('ij,ij->i', np.cross(points[tets[:, 1]] - points[tets[:, 0]],
                                                                   points[tets[:, 2]] - points[tets[:, 0]]),
                                           points[tets[:, 3]] - points[tets[:, 0]]))/6, tet_inverse=tet_inverse)
    identity = np.repeat(np.arange(len(points), dtype=np.int32)[:, None], 4, axis=1)
    np.savez(VISUAL, vertices=points.astype(np.float32), faces=faces, colors=vertex_colour.astype(np.float32),
             bind_indices=identity, bind_weights=np.tile(np.array([1., 0., 0., 0.], np.float32), (len(points), 1)),
             splat_tet_ids=splat_tet, splat_weights=splat_weights.astype(np.float32),
             tet_inverse=tet_inverse.astype(np.float32))
    PHYSICS.write_text(json.dumps(dict(
        young_modulus_pa=YOUNG_PA, poisson_ratio=POISSON, density=density, mass_kg=MASS_KG, damping_pa_s=DAMPING_PA_S,
        contact_damping=CONTACT_DAMPING, friction=FRICTION, friction_velocity_epsilon_m_s=FRICTION_EPSILON_M_S,
        particle_radius_m=CONTACT_RADIUS_M, edge_particle_radius_m=EDGE_RADIUS_M, edge_band_m=EDGE_BAND_M, edge_bottom_only=True, volume_m3=volume,
        size_m=[2*float(m['half'][0]), 2*float(m['half'][1]), fit['thickness_m']], cover=COVER,
        parameter_status=('Mass weighed (239 g). Inset mesh (2.4 cm cells, 1.6 cm along the tied edge, 2026-11-03) at 12 '
                          'VBD iterations: fill 250 Pa and cover bending 2.5 from the owner table-edge test (two thirds '
                          'over: 39.3 deg for 34) and cup test (3.22 cm for 4; owner: need not be that soft); cover '
                          'stretch from the hang test; contact radius 12 mm with the particle surface inset by it, 6 mm '
                          'for the seam rows lower half. Poisson ratio, damping and friction are estimates')), indent=2) + '\n')

    output = Path(output).resolve()
    stage = Usd.Stage.CreateNew(str(output))
    UsdGeom.SetStageUpAxis(stage, 'Z')
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    root = UsdGeom.Xform.Define(stage, '/Cushion')
    stage.SetDefaultPrim(root.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, '/Cushion/mesh')
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(faces.ravel()))
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreateDisplayColorPrimvar(UsdGeom.Tokens.vertex).Set(
        Vt.Vec3fArray.FromNumpy(vertex_colour.astype(np.float32)))
    field = stage.DefinePrim('/Cushion/splats', 'ParticleField3DGaussianSplat')
    field.CreateAttribute('positions', Sdf.ValueTypeNames.Point3fArray).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(pos, np.float32)))
    field.CreateAttribute('orientations', Sdf.ValueTypeNames.QuatfArray).Set(
        Vt.QuatfArray([Gf.Quatf(float(w), float(x), float(y), float(z)) for x, y, z, w in quat]))
    field.CreateAttribute('scales', Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(splats['scale'][keep], np.float32)))
    field.CreateAttribute('opacities', Sdf.ValueTypeNames.FloatArray).Set(
        Vt.FloatArray.FromNumpy(np.ascontiguousarray(opacity[keep], np.float32)))
    field.CreateAttribute('radiance:sphericalHarmonicsCoefficients', Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray.FromNumpy(np.ascontiguousarray(splats['dc'][keep], np.float32)))
    field.CreateAttribute('radiance:sphericalHarmonicsDegree', Sdf.ValueTypeNames.Int,
                          variability=Sdf.VariabilityUniform).Set(0)
    field.CreateAttribute('extent', Sdf.ValueTypeNames.Float3Array).Set(
        Vt.Vec3fArray([Gf.Vec3f(*pos.min(0).tolist()), Gf.Vec3f(*pos.max(0).tolist())]))
    # Rest-pose splats would stay behind a moving cushion: a deforming splat renderer shows them from the binding.
    UsdGeom.Imageable(field).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
    stage.GetRootLayer().Save()

    reopened = Usd.Stage.Open(str(output))
    if not reopened.GetPrimAtPath('/Cushion/mesh') or not reopened.GetPrimAtPath('/Cushion/splats'):
        raise ValueError('cushion display prims missing')
    # Tetrahedron quality: 12*(3V)^(2/3)/sum(edge^2), 1 for a regular tetrahedron.
    c = points[tets]
    vol = np.abs(np.einsum('ij,ij->i', np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]), c[:, 3] - c[:, 0]))/6
    edges2 = sum(np.sum((c[:, i] - c[:, j])**2, 1) for i in range(4) for j in range(i + 1, 4))
    shape_eta = 12*(3*vol)**(2/3)/edges2
    report = dict(
        asset_id=ASSET_ID, output=fingerprint(output), volume=fingerprint(VOLUME), visual=fingerprint(VISUAL),
        physics=fingerprint(PHYSICS), sources=[fingerprint(SOURCE)],
        frame=dict(scan_centre_m=m['centre'].tolist(), scan_to_cushion_rotation=m['rotation'].tolist(),
                   outline_centre_offset_m=m['mid_xy'].tolist(),
                   bend_coefficients=m['bend'].tolist(), bend_range_m=float(np.ptp(m['cells'][:, 3]))),
        outline_m=[2*float(m['half'][0]), 2*float(m['half'][1])], thickness_fit=fit,
        thickness_survey_cells=len(m['cells']), splats=int(keep.sum()), tag_splats=int((keep & tag & ~body).sum()),
        particles=len(points), tetrahedra=len(tets), surface_triangles=len(faces), surface_vertices=len(used),
        volume_m3=volume, density_kg_m3=density, mass_kg=MASS_KG,
        min_shape_eta=float(shape_eta.min()), mean_shape_eta=float(shape_eta.mean()),
        splats_outside_volume=int((splat_weights.min(1) < -1e-6).sum()),
        material=dict(young_pa=YOUNG_PA, poisson=POISSON, damping_pa_s=DAMPING_PA_S, friction=FRICTION,
                      cover=COVER),
        mass_evidence='Weighed 2026-11-01 (239 g)',
        assumptions='Poisson ratio, damping and friction are not measured; the fill is one uniform material',
        origin='bottom centre of the lying cushion (particle contact skin at z 0); +Z the slub-woven front, +Y towards the tied edge',
        runtime_generation=False)
    (VOLUME.parent/'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=OUTPUT_USD)
    parser.add_argument('--out-dir', type=Path, default=None,
                        help='write a variant (USD, volume, visual, physics, report) there instead of the asset')
    parser.add_argument('--cell', type=float, default=TET_CELL_M, help='tetrahedral grid cell (m)')
    parser.add_argument('--cell-u', type=float, default=TET_CELL_U_M, help='grid cell along the tied edge (m)')
    parser.add_argument('--layers', type=int, default=TET_LAYERS, help='tetrahedral layers through the thickness')
    parser.add_argument('--contact-radius', type=float, default=None,
                        help='contact radius (m), the particle surface inset by it (INSET_M)')
    parser.add_argument('--seam-min', type=float, default=SEAM_MIN_M, help='least particle thickness of a seam (m)')
    args = parser.parse_args()
    TET_CELL_M, TET_CELL_U_M, TET_LAYERS, SEAM_MIN_M = args.cell, args.cell_u, args.layers, args.seam_min
    if args.contact_radius is not None:
        CONTACT_RADIUS_M = INSET_M = args.contact_radius
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        VOLUME, VISUAL, PHYSICS = args.out_dir/'volume.npz', args.out_dir/'visual.npz', args.out_dir/'physics.json'
        args.output = args.out_dir/OUTPUT_USD.name
    print(json.dumps(build(args.output), indent=2))
