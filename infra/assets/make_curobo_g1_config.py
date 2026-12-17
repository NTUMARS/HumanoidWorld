"""Write registered cuRobo arm configs from their authoritative robot source.

The G1 + INSPIRE branch uses spheres inscribed in the collision hulls. The
experimental H2 + Sharpa branch references its original URDF. It offers a
conservative hull-volume cover, or G1's inscribed approximation with explicit
gaps and mandatory independent native-geometry trajectory sweeps. It never
writes another robot.

Step 3 of the planner model (see mjcf_to_urdf.py; moved from ``evaluation/runners/`` because it produces the
registered ``assets/robots/g1/planning/`` files). Plans pelvis-rooted waist (3) + both arms (14); INSPIRE finger joints
are locked (every request replaces the template values with the measured ones). Legs are not collision bodies.
Runs in ``.venv_sim`` (numpy, trimesh, PyYAML; the URDF is read with ElementTree). With ``--output`` ending in
``.json`` and ``--provenance``, writes the registered files: the config with repository-relative paths, the
planning-only URDF copy beside it and ``provenance.json`` with the SHA-256 of every source and output file.

    .venv_sim/bin/python infra/assets/mjcf_to_urdf.py --output results/g1.urdf
    .venv_sim/bin/python infra/assets/check_urdf_fk.py --urdf results/g1.urdf
    .venv_sim/bin/python infra/assets/make_curobo_g1_config.py --urdf results/g1.urdf \
        --output assets/robots/g1/planning/g1_inspire_upper_body.json --hand-tolerance-m 0.005 \
        --waist-tilt-limit-rad 0.174533 --provenance assets/robots/g1/planning/provenance.json
    .venv_sim/bin/python infra/assets/check_urdf_fk.py --urdf assets/robots/g1/planning/g1_inspire_upper_body.urdf \
        --spheres assets/robots/g1/planning/g1_inspire_upper_body.json
"""
import argparse
from dataclasses import dataclass
from datetime import date
import hashlib
import json
import re
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation
import trimesh
import yaml

REPO = Path(__file__).resolve().parents[2]

WAIST = ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint']
ARM = ['shoulder_pitch_joint', 'shoulder_roll_joint', 'shoulder_yaw_joint', 'elbow_joint',
       'wrist_roll_joint', 'wrist_pitch_joint', 'wrist_yaw_joint']
FINGERS = ['thumb_yaw_joint', 'thumb_pitch_joint', 'index_joint', 'middle_joint', 'ring_joint', 'pinky_joint']
ARM_LINKS = ['shoulder_pitch_link', 'shoulder_roll_link', 'shoulder_yaw_link', 'elbow_link',
             'wrist_roll_link', 'wrist_pitch_link', 'wrist_yaw_link']
HAND_LINKS = ['hand_base_link', 'hand_thumb_proximal_base', 'hand_thumb_proximal', 'hand_thumb_intermediate',
              'hand_thumb_distal', 'hand_index_proximal', 'hand_index_intermediate', 'hand_middle_proximal',
              'hand_middle_intermediate', 'hand_ring_proximal', 'hand_ring_intermediate',
              'hand_pinky_proximal', 'hand_pinky_intermediate']


@dataclass(frozen=True)
class PrimitiveCollision:
    kind: str
    parameters: tuple


def inscribed_spheres(hull, tolerance, max_spheres, rng):
    """Greedy cover of the hull surface by spheres that lie entirely inside the hull.

    MuJoCo collides each mesh geom as its convex hull, so the hull is the physical shape.
    A candidate's radius is its distance to the nearest hull face (exact inside a convex
    polytope); a surface sample is covered when it lies within `tolerance` of a sphere.
    """
    normals, anchors = hull.face_normals, hull.triangles[:, 0]
    step = float(np.clip(hull.extents.min()/12, .002, .01))
    axes = [np.arange(lo + step/2, hi, step) for lo, hi in hull.bounds.T]
    grid = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    radius = np.min(np.einsum('fk,fk->f', normals, anchors)[None] - grid @ normals.T, axis=1)
    keep = radius > .0015
    grid, radius = grid[keep], radius[keep]
    if not len(grid):  # thinner than 3 mm (e.g. a CoACD palm sliver): no sphere fits; reported, not covered
        return np.zeros((0, 3)), np.zeros(0), 0., float('inf')
    if len(grid) > 4000:
        pick = rng.choice(len(grid), 4000, replace=False)
        grid, radius = grid[pick], radius[pick]
    samples, _ = trimesh.sample.sample_surface(hull, 1500, seed=0)
    gap = np.linalg.norm(samples[None] - grid[:, None], axis=2) - radius[:, None]
    covers = gap <= tolerance
    chosen, covered = [], np.zeros(len(samples), bool)
    while len(chosen) < max_spheres and covered.mean() < .98:
        gain = (covers & ~covered).sum(1)
        best = int(np.argmax(gain))
        if gain[best] == 0:
            break
        chosen.append(best)
        covered |= covers[best]
    worst_gap = float(gap[chosen].min(0).max()) if chosen else float('inf')
    return grid[chosen], radius[chosen], float(covered.mean()), worst_gap


def urdf_collisions(urdf):
    """{link: [(mesh file, 4x4 origin, scale)]} and {child link: parent link} of a URDF."""
    root = ET.parse(urdf).getroot()
    collisions = {}
    for link in root.findall('link'):
        rows = []
        for c in link.findall('collision'):
            mesh = c.find('geometry/mesh')
            if mesh is None:
                primitive = c.find('geometry')[0]
                if primitive.tag == 'sphere':
                    path = PrimitiveCollision('sphere', (float(primitive.get('radius')),))
                elif primitive.tag == 'cylinder':
                    path = PrimitiveCollision('cylinder', tuple(float(primitive.get(k)) for k in ('radius', 'length')))
                else:
                    raise ValueError(f'Unsupported source collision primitive: {primitive.tag}')
            else:
                path = Path(mesh.get('filename'))
                if not path.is_absolute():
                    # Converted G1 URDF paths are repository-relative. Original
                    # vendor URDF paths remain relative to their original file.
                    path = REPO/path if (REPO/path).is_file() else Path(urdf).resolve().parent/path
            o = c.find('origin')
            transform = np.eye(4)
            if o is not None:
                angles = [float(v) for v in o.get('rpy', '0 0 0').split()]
                transform[:3, :3] = Rotation.from_euler('xyz', angles).as_matrix()
                transform[:3, 3] = [float(v) for v in o.get('xyz', '0 0 0').split()]
            scale = np.array([float(v) for v in mesh.get('scale').split()]) if mesh is not None and mesh.get('scale') else np.ones(3)
            rows.append((path, transform, scale))
        collisions[link.get('name')] = rows
    parents = {j.find('child').get('link'): j.find('parent').get('link') for j in root.findall('joint')}
    return collisions, parents


def link_meshes(collisions, link, merge=False):
    """The link's collision meshes placed in the link frame; ``merge``: one mesh, the convex hull of all of them."""
    meshes = []
    for path, transform, scale in collisions[link]:
        if isinstance(path, PrimitiveCollision):
            raise ValueError('Analytic source primitives require the conservative H2 branch')
        mesh = trimesh.load(path, force='mesh')
        mesh.apply_scale(scale)
        mesh.apply_transform(transform)
        meshes.append(mesh)
    if merge and len(meshes) > 1:
        return [trimesh.convex.convex_hull(np.vstack([m.vertices for m in meshes]))]
    return meshes


def link_spheres(collisions, link, tolerance, max_spheres, report, merge=False):
    rng = np.random.default_rng(0)
    result = []
    for mesh in link_meshes(collisions, link, merge):
        centers, radii, coverage, worst = inscribed_spheres(mesh.convex_hull, tolerance, max_spheres, rng)
        report.append(dict(link=link, spheres=len(radii), coverage=round(coverage, 3),
                           worst_surface_gap_mm=round(worst*1000, 1),
                           min_radius_mm=round(float(radii.min())*1000, 1) if len(radii) else None,
                           hull_extents_mm=[round(float(v)*1000, 1) for v in mesh.convex_hull.extents]))
        result += [dict(center=[round(float(v), 5) for v in p], radius=round(float(r), 5))
                   for p, r in zip(centers, radii)]
    return result


def _merge_cover_cells(grid, counts, keep, lo, step, planes, protrusion_limit):
    """Merge rectangular neighbors without increasing the fine cover's padding.

    Each replacement sphere contains the entire merged block. Its maximum
    protrusion across every original hull face may not exceed the original
    fine-cell cover's worst protrusion. This reduces interior/transverse sphere
    count while preserving pad/finger boundary resolution.
    """
    blocks = [dict(low=point.copy(), high=point+1, cells=[int(index)])
              for index, point in enumerate(grid) if keep[index]]
    changed = True
    while changed:
        changed = False
        for axis in range(3):
            groups = {}
            other = [i for i in range(3) if i != axis]
            for block in blocks:
                key = tuple(block['low'][other].tolist()+block['high'][other].tolist())
                groups.setdefault(key, []).append(block)
            following = []
            for key in sorted(groups):
                row = sorted(groups[key], key=lambda b: int(b['low'][axis]))
                i = 0
                while i < len(row):
                    a = row[i]
                    if i+1 < len(row) and a['high'][axis] == row[i+1]['low'][axis]:
                        b = row[i+1]
                        low, high = np.minimum(a['low'], b['low']), np.maximum(a['high'], b['high'])
                        centre = lo+(low+high)*step/2
                        radius = np.linalg.norm((high-low)*step/2)
                        protrusion = float((planes[:, :3] @ centre+planes[:, 3]+radius).max())
                        if protrusion <= protrusion_limit+1.e-12:
                            following.append(dict(low=low, high=high, cells=a['cells']+b['cells']))
                            changed, i = True, i+2
                            continue
                    following.append(a)
                    i += 1
            blocks = following
    return blocks


def conservative_cell_spheres(vertices, cell_m):
    """Conservative volume cover of a source convex hull by cell circumspheres.

    The grid partitions the complete hull AABB. A cell is discarded only when
    a source hull face strictly separates every corner from the hull. Every
    remaining cell is wholly enclosed in its assigned sphere. Thus no source
    hull volume is omitted, including thin pads; this is not a sample-coverage
    criterion. Certificate checks include all original input mesh vertices.
    """
    from scipy.spatial import ConvexHull
    vertices = np.asarray(vertices, dtype=float)
    hull = ConvexHull(vertices)
    planes = hull.equations
    lo, hi = vertices.min(0), vertices.max(0)
    counts = np.maximum(1, np.ceil((hi-lo)/float(cell_m)).astype(int))
    step = (hi-lo)/counts
    grid = np.stack(np.meshgrid(*[np.arange(n) for n in counts], indexing='ij'), -1).reshape(-1, 3)
    centres = lo + (grid+.5)*step
    # min over the eight corners for every outward supporting plane.
    signed_min = centres @ planes[:, :3].T + planes[:, 3] - np.abs(planes[:, :3]) @ (step/2)
    outside = signed_min > 1.e-12
    keep = ~outside.any(1)
    fine_radius = float(np.linalg.norm(step/2))
    initial_protrusion = float((centres[keep] @ planes[:, :3].T+planes[:, 3]+fine_radius).max())
    blocks = _merge_cover_cells(grid, counts, keep, lo, step, planes, initial_protrusion)
    kept = np.array([lo+(b['low']+b['high'])*step/2 for b in blocks])
    half = np.array([(b['high']-b['low'])*step/2 for b in blocks])
    serial_centres = np.round(kept, 10)
    radius = np.linalg.norm(half, axis=1) + np.linalg.norm(serial_centres-kept, axis=1) + 1.e-10
    radii = np.ceil(radius*1.e10)/1.e10
    signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    corners = signs[None] * half[:, None]
    cell_error = np.linalg.norm((kept[:, None]+corners)-serial_centres[:, None], axis=2).max(1)-radii
    assignment = np.full(len(grid), -1, dtype=int)
    for index, block in enumerate(blocks):
        assignment[block['cells']] = index
    vertex_cell = np.clip(np.floor((vertices-lo)/np.maximum(step, 1.e-30)).astype(int), 0, counts-1)
    vertex_flat = np.ravel_multi_index(vertex_cell.T, counts)
    vertex_sphere = assignment[vertex_flat]
    if np.any(vertex_sphere < 0):
        raise ValueError('Source mesh vertices were excluded from the conservative cover')
    vertex_error = np.linalg.norm(vertices-serial_centres[vertex_sphere], axis=1)-radii[vertex_sphere]
    if cell_error.max(initial=0.) > 1.e-9 or vertex_error.max(initial=0.) > 1.e-9:
        raise ValueError('Conservative hull-volume cover certificate failed')
    # Padding is diagnostic, not a modified physical collider. This reports the
    # largest protrusion across an original supporting plane, with honest name.
    protrusion = (serial_centres @ planes[:, :3].T + planes[:, 3] + radii[:, None]).max(initial=0.)
    certificate = dict(method='hull_aabb_cell_circumspheres', input_vertices=len(vertices),
        hull_faces=len(planes), grid_counts=counts.tolist(), grid_bounds_m=[lo.tolist(), hi.tolist()],
        cell_step_m=step.tolist(), requested_max_cell_m=float(cell_m), retained_cells=int(keep.sum()),
        cover_block_count=len(blocks),
        merged_blocks=[dict(grid_low=b['low'].tolist(), grid_high=b['high'].tolist(),
                            source_flat_cells=b['cells']) for b in blocks],
        excluded_cells=int((~keep).sum()), retained_flat_indices=np.flatnonzero(keep).tolist(),
        excluded_separating_plane={str(int(i)): int(np.flatnonzero(outside[i])[0]) for i in np.flatnonzero(~keep)},
        max_cell_corner_outside_sphere_m=float(cell_error.max(initial=0.)),
        max_source_vertex_outside_sphere_m=float(vertex_error.max(initial=0.)),
        max_face_normal_protrusion_m=float(max(protrusion, 0.)),
        fine_cover_max_face_normal_protrusion_m=float(max(initial_protrusion, 0.)),
        max_sphere_radius_m=float(radii.max(initial=0.)), covers_complete_source_hull_volume=True)
    return serial_centres, radii, certificate


def conservative_link_spheres(collisions, link, cell_m):
    """Physical mesh hulls plus exact sphere/cylinder source primitives."""
    spheres, reports = [], []
    for geometry, transform, scale in collisions[link]:
        start = len(spheres)
        if isinstance(geometry, PrimitiveCollision):
            if geometry.kind == 'sphere':
                centres = np.array([[0., 0., 0.]])
                radii = np.array([geometry.parameters[0]])
                certificate = dict(method='exact_source_sphere', source_radius_m=geometry.parameters[0],
                                   covers_complete_source_hull_volume=True)
            else:
                radius, length = geometry.parameters
                count = max(1, int(np.ceil(length/cell_m)))
                spacing = length/count
                centres = np.column_stack((np.zeros(count), np.zeros(count),
                                           -length/2+(np.arange(count)+.5)*spacing))
                radii = np.full(count, np.hypot(radius, spacing/2))
                certificate = dict(method='analytic_cylinder_slice_circumspheres', source_radius_m=radius,
                                   source_length_m=length, slice_length_m=spacing,
                                   covers_complete_source_hull_volume=True)
            centres = centres @ transform[:3, :3].T + transform[:3, 3]
            radii += 1.e-10
            source = dict(primitive=geometry.kind, parameters=list(geometry.parameters))
        else:
            mesh = trimesh.load(geometry, force='mesh', process=False)
            vertices = np.asarray(mesh.vertices)*scale
            vertices = vertices @ transform[:3, :3].T + transform[:3, 3]
            # Source link frames need not align with the physical collider's
            # long/thin axes. A rigid OBB frame improves pad precision and
            # sphere budget; the final centres are transformed back to the
            # unchanged original link frame.
            physical_hull = trimesh.convex.convex_hull(vertices)
            cover_from_link, _ = trimesh.bounds.oriented_bounds(physical_hull)
            cover_vertices = vertices @ cover_from_link[:3, :3].T + cover_from_link[:3, 3]
            centres, radii, certificate = conservative_cell_spheres(cover_vertices, cell_m)
            link_from_cover = np.linalg.inv(cover_from_link)
            centres = centres @ link_from_cover[:3, :3].T + link_from_cover[:3, 3]
            certificate['cover_from_link_matrix'] = cover_from_link.tolist()
            source = dict(mesh=str(geometry.resolve().relative_to(REPO)), sha256=sha256(geometry))
        spheres.extend(dict(center=[float(v) for v in p], radius=float(r)) for p, r in zip(centres, radii))
        reports.append(dict(link=link, sphere_start=start, sphere_count=len(radii), source=source,
                            collision_origin_matrix=transform.tolist(), collision_scale=scale.tolist(), **certificate))
    return spheres, reports


def source_self_collision_ignores(urdf, collision_links):
    """Only welded bodies and directly neighboring source collision bodies.

    A chain of links without collision geometry can hold the axes of one
    compound joint (waist, wrist, CMC). Walk through those empty frames only,
    stopping at the first collision-bearing component. Never skip a physical
    collision body or exempt an entire hand, opposite arm, or hip/hand pair.
    """
    root = ET.parse(urdf).getroot()
    union = {link.get('name'): link.get('name') for link in root.findall('link')}
    def find(name):
        while union[name] != name:
            union[name] = union[union[name]]
            name = union[name]
        return name
    for joint in root.findall('joint'):
        if joint.get('type') == 'fixed':
            union[find(joint.find('child').get('link'))] = find(joint.find('parent').get('link'))
    physical = {find(name) for name in collision_links}
    parents = {find(j.find('child').get('link')): find(j.find('parent').get('link'))
               for j in root.findall('joint') if find(j.find('parent').get('link')) != find(j.find('child').get('link'))}
    edges = set()
    for component in physical:
        parent = parents.get(component)
        while parent is not None and parent not in physical:
            parent = parents.get(parent)
        if parent is not None:
            edges.add(frozenset((component, parent)))
    ignored, reasons = {}, []
    for i, a in enumerate(collision_links):
        for b in collision_links[i+1:]:
            reason = ('same_source_fixed_component' if find(a) == find(b) else
                      'source_direct_collision_neighbors_through_empty_frames' if frozenset((find(a), find(b))) in edges else None)
            if reason:
                ignored.setdefault(a, []).append(b)
                reasons.append(dict(links=[a, b], reason=reason))
    return ignored, reasons


def inscribed_h2_link_spheres(collisions, link, tolerance, maximum):
    """G1's approximate fitting, with honest source-volume gaps for this H2 trial.

    Thin or curved boundaries can be absent from inscribed spheres. The report
    never treats sampled surface coverage as a full-geometry certificate;
    native source-geometry sweeps remain required for every planned trajectory.
    """
    spheres, reports = [], []
    for geometry, transform, scale in collisions[link]:
        if isinstance(geometry, PrimitiveCollision):
            if geometry.kind == 'sphere':
                centres, radii = np.zeros((1, 3)), np.array([geometry.parameters[0]])
                primitive_gap = 0.
            else:
                radius, length = geometry.parameters
                count = max(1, int(np.ceil(length/(radius*1.5))))
                centres = np.column_stack((np.zeros(count), np.zeros(count),
                    np.linspace(-max(length/2-radius, 0.), max(length/2-radius, 0.), count)))
                radii = np.full(count, min(radius, length/2))
                z_probes = np.r_[-length/2, length/2, (centres[:-1, 2]+centres[1:, 2])/2]
                primitive_gap = float((np.hypot(radius, np.abs(z_probes[:, None]-centres[None, :, 2]))-radii[None]).min(1).max())
            centres = centres @ transform[:3, :3].T+transform[:3, 3]
            source = dict(primitive=geometry.kind, parameters=list(geometry.parameters))
            entry = dict(method='source_primitive_inscribed_spheres', sampled_surface_coverage=None,
                         worst_sampled_surface_gap_m=None, worst_source_surface_gap_m=primitive_gap)
        else:
            mesh = trimesh.load(geometry, force='mesh', process=False)
            mesh.apply_scale(scale)
            mesh.apply_transform(transform)
            hull = mesh.convex_hull
            centres, radii, coverage, worst = inscribed_spheres(hull, tolerance, maximum, np.random.default_rng(0))
            source = dict(mesh=str(geometry.resolve().relative_to(REPO)), sha256=sha256(geometry))
            entry = dict(method='g1_shared_inscribed_greedy_surface_fit', sampled_surface_coverage=coverage,
                         worst_sampled_surface_gap_m=worst if np.isfinite(worst) else None,
                         no_sphere_fits=not len(radii), hull_extents_m=hull.extents.tolist())
        reports.append(dict(link=link, sphere_start=len(spheres), sphere_count=len(radii), source=source,
                            requested_surface_tolerance_m=tolerance,
                            covers_complete_source_hull_volume=False, **entry))
        spheres.extend(dict(center=[float(v) for v in point], radius=float(radius)) for point, radius in zip(centres, radii))
    return spheres, reports


def write_h2_config(args):
    """Original registered H2 URDF, 15 active body joints, measured locks."""
    import sys
    sys.path.insert(0, str(REPO/'src'))
    from humanoid_newton.runtime.project_catalog import asset_file
    urdf = asset_file('robot:h2_sharpa', 'urdf').resolve()
    if args.urdf.resolve() != urdf:
        raise ValueError('H2 planning must reference the registered original URDF directly')
    if args.waist_tilt_limit_rad is not None:
        raise ValueError('H2 planning preserves original joint limits; do not generate another URDF')
    root = ET.parse(urdf).getroot()
    movable = [joint.get('name') for joint in root.findall('joint') if joint.get('type') != 'fixed']
    planned = ['waist_pitch_joint'] + [f'{side}_{name}' for side in ('right', 'left') for name in ARM]
    if len(movable) != 75 or not set(planned) <= set(movable):
        raise ValueError('The original H2/Sharpa joint contract changed')
    collisions, _ = urdf_collisions(urdf)
    excluded = [f'{side}_ankle_{axis}_link' for side in ('left', 'right') for axis in ('roll', 'pitch')]
    links = [name for name, rows in collisions.items() if rows and name not in excluded]
    spheres, reports = {}, []
    for link in links:
        hand = any(token in link for token in ('thumb_', 'index_', 'middle_', 'ring_', 'pinky_', 'hand_C_MC'))
        cell = (args.pad_cover_cell_m if 'elastomer' in link else
                args.palm_cover_cell_m if link.endswith('hand_C_MC') else
                args.hand_cover_cell_m if hand else args.body_cover_cell_m)
        if args.h2_sphere_fit == 'conservative':
            spheres[link], rows = conservative_link_spheres(collisions, link, cell)
        else:
            tolerance = args.hand_tolerance_m if hand else args.body_tolerance_m
            maximum = 40 if link.endswith('hand_C_MC') else 16 if 'elastomer' in link else 12 if hand else 30
            spheres[link], rows = inscribed_h2_link_spheres(collisions, link, tolerance, maximum)
        reports.extend(rows)
    count = sum(map(len, spheres.values()))
    if count >= 1024:
        raise ValueError(f'{count} spheres exceed pinned cuRobo budget; change the explicit fitting parameters')
    ignored, reasons = source_self_collision_ignores(urdf, links)
    kinematics = dict(urdf_path=str(urdf.relative_to(REPO)),
        asset_root_path=str(urdf.parent.relative_to(REPO)), base_link='pelvis', ee_link='right_hand_C_MC',
        link_names=[link.get('name') for link in root.findall('link')],
        lock_joints={name: 0. for name in movable if name not in planned}, extra_links=None,
        collision_link_names=links, collision_spheres=spheres, collision_sphere_buffer=0.,
        extra_collision_spheres={}, self_collision_ignore=ignored, self_collision_buffer={},
        use_global_cumul=True, mesh_link_names=links, external_asset_path=None,
        cspace=dict(joint_names=planned, retract_config=[0.]*len(planned),
                    null_space_weight=[1.]*len(planned), cspace_distance_weight=[1.]*len(planned),
                    max_jerk=500., max_acceleration=15.))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(robot_cfg=dict(kinematics=kinematics)), indent=2)+'\n')
    coverage_scope = ('Conservative complete source collision-hull volume' if args.h2_sphere_fit == 'conservative' else
                      'Approximate inscribed sphere fit, with explicitly reported missing source volume; '
                      'every trajectory requires an independent full native-geometry sweep')
    scope = (coverage_scope+' for head, torso, pelvis, hips, upper legs/knees, '
             'both arms and all Sharpa collision links. Four terminal ankle/foot links are excluded only from '
             'arm-planner spheres because they remain fixed support; physical foot contact and standing checks '
             'remain mandatory. No complete foot/world avoidance claim. No non-adjacent robot collision ignored.')
    geometry_report = dict(schema_version=1, robot_asset='robot:h2_sharpa', source_urdf=str(urdf.relative_to(REPO)),
        method=('conservative source hull-volume cell cover and exact primitives' if args.h2_sphere_fit == 'conservative'
                else 'G1 shared inscribed sphere approximation; not a complete-volume collision certificate'),
        sphere_fit=args.h2_sphere_fit, sphere_count=count,
        body_surface_tolerance_m=args.body_tolerance_m, hand_surface_tolerance_m=args.hand_tolerance_m,
        collision_scope=scope, excluded_collision_links=excluded, ignored_pairs=reasons,
        body_cover_cell_m=args.body_cover_cell_m, hand_cover_cell_m=args.hand_cover_cell_m,
        pad_cover_cell_m=args.pad_cover_cell_m, palm_cover_cell_m=args.palm_cover_cell_m,
        geometries=reports)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(geometry_report, indent=2)+'\n')
    if args.profile:
        profile = json.loads((REPO/'configs/planning/g1_inspire_curobo.json').read_text())
        profile.update(id='h2_sharpa_curobo', robot_asset='robot:h2_sharpa', hand='sharpa',
            request_contract='named_joints_v1', waist_mode='planned', execution_mode='trajectory',
            base_link='pelvis', ee_links=dict(right='right_hand_C_MC', left='left_hand_C_MC'),
            measured_joint_names=movable, planned_joint_names=dict(right=planned, left=planned),
            asset_root_path=str(urdf.parent.relative_to(REPO)), self_collision_scope='full',
            model_asset_fields=dict(config='sharpa_arm_planner_config', urdf='urdf',
                                    provenance='sharpa_arm_planner_provenance'),
            evidence_limit='Planner/runtime settings are shared trajectory shaping, not H2 tracking calibration; '
                           'measured enclosure, contacts, support separation and retention still qualify execution.')
        profile.pop('execution_limits', None)  # INSPIRE tracking tolerances are not H2/Sharpa calibration.
        profile['other_hand_scope'] = ('Both hands are empty during staging in this experiment. A held object '
                                       'requires locking its arm or an explicit carried-object constraint.')
        profile['collision_sphere_fit'] = args.h2_sphere_fit
        profile['requires_native_geometry_sweep'] = args.h2_sphere_fit == 'inscribed'
        args.profile.parent.mkdir(parents=True, exist_ok=True)
        args.profile.write_text(json.dumps(profile, indent=2)+'\n')
    if args.provenance:
        files = [args.output, urdf, Path(__file__).resolve(), REPO/'infra/assets/check_urdf_fk.py',
                 REPO/'assets/robots/h2_sharpa/asset.json']
        files.extend(path for rows in collisions.values() for path, _, _ in rows if isinstance(path, Path))
        if args.profile:
            files.append(args.profile)
        if args.report:
            files.append(args.report)
        record = dict(schema_version=1, robot_asset='robot:h2_sharpa',
            source='Registered original H2+Sharpa URDF; no converted or copied robot model. '
                   'Generated by the shared infra/assets/make_curobo_g1_config.py --robot-asset robot:h2_sharpa entry.',
            curobo_commit='5810bc9cb69129a0e1a8aad47704bd6da35370c0', collision_scope=scope,
            collision_method=geometry_report['method'], source_limits_preserved=True,
            finger_lock_policy='Each request replaces every non-active source joint, including all 44 fingers, '
                               'with current measured values. Zero template locks are not an executable hand posture.',
            source_hashes={str(Path(f).resolve().relative_to(REPO)): sha256(f) for f in sorted(set(files))})
        args.provenance.parent.mkdir(parents=True, exist_ok=True)
        args.provenance.write_text(json.dumps(record, indent=2)+'\n')
    print(f'{args.output}: {len(planned)} planned joints, {count} {args.h2_sphere_fit} spheres on {len(links)} links')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--urdf', type=Path, required=True)
    p.add_argument('--robot-asset', choices=('robot:g1', 'robot:h2_sharpa'), default='robot:g1')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--body-tolerance-m', type=float, default=.01)
    p.add_argument('--hand-tolerance-m', type=float, default=.003)
    p.add_argument('--report', type=Path)
    p.add_argument('--profile', type=Path, help='Optional H2 named-joint planner profile output')
    p.add_argument('--body-cover-cell-m', type=float, default=.08)
    p.add_argument('--hand-cover-cell-m', type=float, default=.008)
    p.add_argument('--pad-cover-cell-m', type=float, default=.004)
    p.add_argument('--palm-cover-cell-m', type=float, default=.012)
    p.add_argument('--h2-sphere-fit', choices=('conservative', 'inscribed'), default='conservative',
                   help='H2: exact hull-volume cover, or the G1 approximate fit plus mandatory native-geometry sweeps')
    p.add_argument('--merge-hull', action='append', default=[], metavar='LINK_SUFFIX',
                   help='fit the spheres of links ending with this to the convex hull of all their collision meshes '
                        '(e.g. hand_base_link: the palm block of many CoACD pieces); repeatable')
    p.add_argument('--link-fit', action='append', default=[], metavar='LINK_SUFFIX=TOL:MAX',
                   help='surface tolerance (m) and spheres per mesh for links ending with LINK_SUFFIX; repeatable')
    p.add_argument('--provenance', type=Path,
                   help='write provenance.json (requires a .json --output inside the repository)')
    p.add_argument('--mjcf', type=Path, default=REPO/'whole_body_controller/gear_sonic/data/robot_model/model_data/g1/'
                   'g1_29dof_with_inspire_official_hand.xml', help='the source MJCF, hashed into the provenance')
    p.add_argument('--waist-tilt-limit-rad', type=float,
                   help='Clip waist roll/pitch limits (yaw untouched) in a planning-only URDF copy')
    args = p.parse_args()
    if any(not np.isfinite(value) or value <= 0. for value in
           (args.body_cover_cell_m, args.hand_cover_cell_m, args.pad_cover_cell_m, args.palm_cover_cell_m)):
        p.error('Conservative cover cell sizes must be finite and positive')
    if args.robot_asset == 'robot:h2_sharpa':
        return write_h2_config(args)
    if args.profile:
        p.error('--profile is currently the H2 named-joint profile output')
    urdf = args.urdf.resolve()
    if args.waist_tilt_limit_rad is not None:
        text, limit = urdf.read_text(), args.waist_tilt_limit_rad
        for joint in ('waist_roll_joint', 'waist_pitch_joint'):
            text, count = re.subn(rf'(<joint name="{joint}".*?<limit )lower="[^"]*" upper="[^"]*"',
                                  rf'\g<1>lower="{-limit:.9g}" upper="{limit:.9g}"', text, flags=re.S)
            assert count == 1, joint
        urdf = args.output.with_suffix('.urdf').resolve()
        urdf.parent.mkdir(parents=True, exist_ok=True)
        urdf.write_text(text)
    collisions, parent = urdf_collisions(urdf)
    sides = ['left', 'right']
    collision_links = (['pelvis', 'torso_link'] + [f'{s}_{l}' for s in sides for l in ARM_LINKS]
                       + [f'{s}_{l}' for s in sides for l in HAND_LINKS])
    # Spheres stay inside each geom's convex hull (the MuJoCo collision shape); hands get a
    # tighter surface tolerance so the thin fingers are represented faithfully.
    report = []
    fits = {}
    for item in args.link_fit:
        suffix, values = item.split('=')
        tolerance, count = values.split(':')
        fits[suffix] = (float(tolerance), int(count))

    def fit(link):
        for suffix, value in fits.items():
            if link.endswith(suffix):
                return value
        return (args.hand_tolerance_m, 80 if link.endswith('hand_base_link') else 40) if '_hand_' in link else (
            args.body_tolerance_m, 30)
    spheres = {l: link_spheres(collisions, l, *fit(l), report,
                               merge=any(l.endswith(suffix) for suffix in args.merge_hull)) for l in collision_links}
    spheres = {l: s for l, s in spheres.items() if s}

    def near(a, b):  # within two tree hops, e.g. link, parent and grandparent
        up = lambda l: {l, parent.get(l), parent.get(parent.get(l))}
        return b in up(a) or a in up(b)
    ignore = {}
    names = list(spheres)
    for i, a in enumerate(names):
        for b in names[i+1:]:
            same_hand = any(a.startswith(f'{s}_hand') and b.startswith(f'{s}_hand') for s in sides)
            wrist_hand = any({a, b} <= {f'{s}_wrist_pitch_link', f'{s}_wrist_yaw_link', f'{s}_wrist_roll_link',
                                        *[f'{s}_{h}' for h in HAND_LINKS]} for s in sides)
            # Pelvis and torso are joined through the three waist joints (three tree hops).
            waist = {a, b} == {'pelvis', 'torso_link'}
            if near(a, b) or same_hand or wrist_hand or waist:
                ignore.setdefault(a, []).append(b)
    # Match cuRobo's kinematic order (ee_link chain first) so indices agree.
    joints = WAIST + [f'{s}_{j}' for s in ('right', 'left') for j in ARM]
    fingers = [f'{s}_hand_{j}' for s in sides for j in FINGERS]
    registered = args.output.suffix == '.json'
    urdf_path = str(urdf.relative_to(REPO)) if registered and urdf.is_relative_to(REPO) else str(urdf)
    config = dict(robot_cfg=dict(kinematics=dict(
        urdf_path=urdf_path, asset_root_path='', base_link='pelvis',
        # The SIMPLE cuRobo fork builds only links reachable from link_names, so
        # collision links must be listed; links without goal poses add no cost.
        ee_link='right_hand_base_link',
        link_names=list(dict.fromkeys(['right_hand_base_link', 'left_hand_base_link', *spheres])),
        # Open preshapes: left thumb yaw 0.7 (measured); right thumb rotated fully into
        # opposition (1.3 rad limit) before approach. Nominal -0.1 penetrates the palm.
        lock_joints={j: ((1.3 if j.startswith('right') else .7) if j.endswith('thumb_yaw_joint') else 0.)
                     for j in fingers}, extra_links=None,
        collision_link_names=list(spheres), collision_spheres=spheres, collision_sphere_buffer=0.,
        extra_collision_spheres={}, self_collision_ignore=ignore, self_collision_buffer={},
        use_global_cumul=True, mesh_link_names=list(spheres), external_asset_path=None,
        cspace=dict(joint_names=joints, retract_config=[0.]*len(joints),
                    null_space_weight=[1.]*len(joints), cspace_distance_weight=[1.]*len(joints),
                    max_jerk=500., max_acceleration=15.))))
    count = sum(map(len, spheres.values()))
    if count >= 1024:
        raise SystemExit(f'{count} spheres: cuRobo self-collision needs fewer than 1024')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(config, indent=2) + '\n' if registered else yaml.safe_dump(config, sort_keys=False)
    args.output.write_text(text)
    if args.report:
        args.report.write_text(yaml.safe_dump(report, sort_keys=False))
    if args.provenance:
        write_provenance(args, urdf, collisions, count)
    print(f'{args.output}: {len(joints)} planned joints, {count} spheres on {len(spheres)} links')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def write_provenance(args, urdf, collisions, count):
    """provenance.json: the planner's identity and the SHA-256 of its outputs, the source MJCF and every collision
    mesh (planning/arm_request.py refuses a planner whose sources changed)."""
    output = args.output.resolve()
    if output.suffix != '.json' or not output.is_relative_to(REPO):
        raise SystemExit('--provenance needs a .json --output inside the repository')
    meshes = sorted({p for rows in collisions.values() for p, _, _ in rows})
    files = [output, urdf, args.mjcf.resolve(), *meshes]
    tilt = args.waist_tilt_limit_rad
    record = dict(
        schema_version=1, robot_asset='robot:g1',
        source=(f'G1 rev_1_0 body + official INSPIRE RH56DFX hands, regenerated {date.today().isoformat()}: '
                'infra/assets/mjcf_to_urdf.py on the robot MJCF (collision origins = geom pose * inverse mesh pose), '
                f'then make_curobo_g1_config.py --hand-tolerance-m {args.hand_tolerance_m:g}'
                + (f' --waist-tilt-limit-rad {tilt:g}' if tilt is not None else '')
                + ''.join(f' --merge-hull {m}' for m in args.merge_hull)
                + ''.join(f' --link-fit {f}' for f in args.link_fit)
                + f' ({count} spheres; cuRobo self-collision needs < 1024).'),
        curobo_commit='5810bc9cb69129a0e1a8aad47704bd6da35370c0',
        waist_roll_pitch_limit_rad=tilt,
        collision_scope=('Pelvis, torso, arms and hands; excludes legs and intra-hand pairs configured in '
                         'self_collision_ignore. Inscribed spheres approximate collision hulls and do not certify full '
                         'native clearance.'),
        finger_lock_policy=('Every planning request replaces template values with current measured finger joints; no '
                            'fixed thumb preshape or object grasp pose.'),
        source_hashes={str(Path(f).resolve().relative_to(REPO)): sha256(f) for f in files})
    args.provenance.write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
