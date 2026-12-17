"""Check the cuRobo planner model against the robot MJCF (step 2 and 4 of the planner model, see mjcf_to_urdf.py).

1. Kinematics: link poses of the URDF and the MJCF over random joint samples.
2. Collision placement: every URDF collision mesh, placed by its URDF origin, against MuJoCo's compiled collision hull
   of the same geom (largest distance between the two hulls' vertex sets, both directions).
3. With ``--spheres <cuRobo config .json/.yml>``: every planner sphere against its link's MJCF collision hulls
   (centres inside a hull; how far centres and sphere surfaces reach outside the nearest hull).

Exit 1 on a kinematic error above 1e-5 m / 1e-4 rad or a mesh placement error above 1e-5 m.
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from mjcf_to_urdf import DEFAULT_MJCF, REPO


def mjcf_hulls(model, data):
    """{body: [hull vertices (n, 3) in the body frame]} of the MJCF collision mesh geoms (MuJoCo collides hulls)."""
    out = {}
    for g in range(model.ngeom):
        if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or not (model.geom_contype[g] or model.geom_conaffinity[g]):
            continue
        b = model.geom_bodyid[g]
        k = model.geom_dataid[g]
        v = model.mesh_vert[model.mesh_vertadr[k]:model.mesh_vertadr[k] + model.mesh_vertnum[k]]
        r0, p0 = data.xmat[b].reshape(3, 3), data.xpos[b]
        world = v @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
        local = (world - p0) @ r0
        out.setdefault(model.body(b).name, []).append(local[ConvexHull(local).vertices])
    return out


def urdf_hulls(urdf):
    """{link: [hull vertices (n, 3) in the link frame]} of the URDF collision meshes placed by their origins."""
    import trimesh
    out = {}
    for link in ET.parse(urdf).getroot().findall('link'):
        for c in link.findall('collision'):
            mesh = c.find('geometry/mesh')
            path = Path(mesh.get('filename'))
            mesh_file = path if path.is_absolute() else REPO/path
            v = np.asarray(trimesh.load(mesh_file, force='mesh', process=False).vertices)
            if mesh.get('scale'):
                v = v*np.array([float(s) for s in mesh.get('scale').split()])
            o = c.find('origin')
            xyz = np.array([float(s) for s in o.get('xyz', '0 0 0').split()]) if o is not None else np.zeros(3)
            angles = [float(s) for s in o.get('rpy', '0 0 0').split()] if o is not None else [0., 0., 0.]
            v = v @ Rotation.from_euler('xyz', angles).as_matrix().T + xyz
            out.setdefault(link.get('name'), []).append(v[ConvexHull(v).vertices])
    return out


def _outside(points, hull_vertices):
    """Largest distance of points outside a convex hull (0 when all lie inside or on it; a lower bound outside)."""
    e = ConvexHull(hull_vertices).equations
    return float(max(np.max(points @ e[:, :3].T + e[:, 3], axis=1).max(), 0.))


def placement_error(urdf_by_link, mjcf_by_link):
    """Largest symmetric hull-to-hull distance between each URDF hull and its best-matching MJCF hull of the link
    (every vertex of each hull lies on the other: the hulls coincide)."""
    worst, where = 0., None
    for link, hulls in urdf_by_link.items():
        references = mjcf_by_link.get(link, [])
        for h in hulls:
            errors = [max(_outside(h, ref), _outside(ref, h)) for ref in references]
            error = min(errors) if errors else np.inf
            if error > worst:
                worst, where = float(error), link
    return worst, where


def sphere_report(config, mjcf_by_link):
    """Planner spheres against the MJCF hulls of their link (hull half-space test)."""
    kinematics = config['robot_cfg']['kinematics']
    total = inside = 0
    worst_centre = worst_surface = 0.
    per_link = {}
    for link, spheres in kinematics['collision_spheres'].items():
        if not spheres:
            continue
        planes = [ConvexHull(h).equations for h in mjcf_by_link[link]]
        centres = np.array([s['center'] for s in spheres])
        radii = np.array([s['radius'] for s in spheres])
        # signed distance to the nearest hull (inside negative; the max over face planes is exact inside, a lower
        # bound outside)
        d = np.min([np.max(centres @ e[:, :3].T + e[:, 3], axis=1) for e in planes], axis=0)
        total += len(d)
        inside += int((d <= 1e-9).sum())
        worst_centre = max(worst_centre, float(d.max()))
        worst_surface = max(worst_surface, float((d + radii).max()))
        per_link[link] = dict(spheres=len(d), inside=int((d <= 1e-9).sum()),
                              centre_out_max_mm=round(1e3*max(d.max(), 0.), 1))
    return dict(spheres=total, centres_inside=inside, centre_outside_max_mm=round(1e3*worst_centre, 2),
                surface_outside_max_mm=round(1e3*worst_surface, 2), per_link=per_link)


def source_urdf_fk(root, values):
    """Independent XML tree FK, including source fixed links and original axes."""
    pending = list(root.findall('joint'))
    children = {joint.find('child').get('link') for joint in pending}
    poses = {link.get('name'): np.eye(4) for link in root.findall('link') if link.get('name') not in children}
    while pending:
        following = []
        for joint in pending:
            parent, child = (joint.find(name).get('link') for name in ('parent', 'child'))
            if parent not in poses:
                following.append(joint)
                continue
            origin = joint.find('origin')
            local = np.eye(4)
            if origin is not None:
                local[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                local[:3, :3] = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            if joint.get('type') != 'fixed':
                axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
                axis /= np.linalg.norm(axis)
                motion = np.eye(4)
                if joint.get('type') in ('revolute', 'continuous'):
                    motion[:3, :3] = Rotation.from_rotvec(axis*values[joint.get('name')]).as_matrix()
                elif joint.get('type') == 'prismatic':
                    motion[:3, 3] = axis*values[joint.get('name')]
                else:
                    raise ValueError(f'Unsupported source joint {joint.get("type")}')
                local = local @ motion
            poses[child] = poses[parent] @ local
        if len(following) == len(pending):
            raise ValueError('Disconnected or cyclic source URDF')
        pending = following
    return poses


def verify_h2_cover(urdf, config, report):
    """Verify the saved volume certificate against source meshes and final spheres.

    Every source hull is contained in its grid AABB. A discarded cell must have
    a valid supporting-plane separator; all other cells must be partitioned into
    the recorded rectangular blocks. Their eight corners must lie in the final
    serialized sphere, so convexity covers every point in each block. This
    verifies volume coverage, rather than relying on sampled surface coverage.
    """
    import hashlib
    import trimesh
    from make_curobo_g1_config import PrimitiveCollision, urdf_collisions
    collisions, _ = urdf_collisions(urdf)
    kin = config['robot_cfg']['kinematics']
    excluded = {f'{side}_ankle_{axis}_link' for side in ('left', 'right') for axis in ('roll', 'pitch')}
    expected = {link for link, rows in collisions.items() if rows and link not in excluded}
    if set(kin['collision_spheres']) != expected or set(report['excluded_collision_links']) != excluded:
        raise ValueError('H2 collision scope differs from original source geometry')
    geometries = report['geometries']
    if len(geometries) != sum(len(collisions[link]) for link in expected):
        raise ValueError('Missing source collision geometry certificate')
    worst_corner = worst_vertex = 0.
    index = 0
    for link, rows in collisions.items():
        if link not in expected:
            continue
        offset = 0
        for geometry, origin, scale in rows:
            entry = geometries[index]
            index += 1
            if entry['link'] != link or entry['sphere_start'] != offset:
                raise ValueError('Collision certificate order/offset mismatch')
            saved = kin['collision_spheres'][link][offset:offset+entry['sphere_count']]
            offset += len(saved)
            centres = np.array([sphere['center'] for sphere in saved])
            radii = np.array([sphere['radius'] for sphere in saved])
            if not len(saved) or not np.isfinite(centres).all() or not np.isfinite(radii).all() or (radii <= 0).any():
                raise ValueError('Invalid collision sphere data')
            if not np.allclose(origin, entry['collision_origin_matrix'], atol=1.e-12, rtol=0) or not np.allclose(scale, entry['collision_scale'], atol=0, rtol=0):
                raise ValueError('Collision source origin or scale changed')
            if isinstance(geometry, PrimitiveCollision):
                local = (centres-origin[:3, 3]) @ origin[:3, :3]
                if geometry.kind == 'sphere':
                    valid = len(saved) == 1 and np.linalg.norm(local[0])+geometry.parameters[0] <= radii[0]+1.e-9
                else:
                    radius, length = geometry.parameters
                    ordered = np.argsort(local[:, 2])
                    z = local[ordered, 2]
                    bounds = np.r_[-length/2, (z[:-1]+z[1:])/2, length/2]
                    required = np.hypot(radius+np.linalg.norm(local[ordered, :2], axis=1),
                                        np.maximum(z-bounds[:-1], bounds[1:]-z))
                    valid = (np.diff(bounds) >= 0).all() and (required <= radii[ordered]+1.e-9).all()
                if not valid:
                    raise ValueError(f'Source primitive not fully covered: {link}')
                continue
            if hashlib.sha256(geometry.read_bytes()).hexdigest() != entry['source']['sha256']:
                raise ValueError(f'Source collision mesh changed: {geometry}')
            vertices = np.asarray(trimesh.load(geometry, force='mesh', process=False).vertices)*scale
            vertices = vertices @ origin[:3, :3].T + origin[:3, 3]
            cover = np.asarray(entry['cover_from_link_matrix'])
            if not np.allclose(cover[:3, :3].T @ cover[:3, :3], np.eye(3), atol=1.e-10):
                raise ValueError('Cover frame is not rigid')
            v = vertices @ cover[:3, :3].T + cover[:3, 3]
            planes = ConvexHull(v).equations
            lo, hi = np.asarray(entry['grid_bounds_m'])
            counts = np.asarray(entry['grid_counts'], dtype=int)
            step = (hi-lo)/counts
            if (counts < 1).any() or not np.allclose(v.min(0), lo, atol=1.e-10) or not np.allclose(v.max(0), hi, atol=1.e-10):
                raise ValueError('Cover grid does not contain source hull')
            grid = np.stack(np.meshgrid(*[np.arange(n) for n in counts], indexing='ij'), -1).reshape(-1, 3)
            cell_centres = lo+(grid+.5)*step
            separated = ((cell_centres @ planes[:, :3].T+planes[:, 3]-np.abs(planes[:, :3]) @ (step/2)) > 1.e-12).any(1)
            retained = np.flatnonzero(~separated)
            if not np.array_equal(retained, entry['retained_flat_indices']):
                raise ValueError('Cover discarded an intersecting source-hull cell')
            assigned = []
            cover_inverse = np.linalg.inv(cover)
            for sphere_index, block in enumerate(entry['merged_blocks']):
                low, high = np.asarray(block['grid_low']), np.asarray(block['grid_high'])
                if (low < 0).any() or (high > counts).any() or (high <= low).any():
                    raise ValueError('Invalid cover block')
                cells = np.stack(np.meshgrid(*[np.arange(a, b) for a, b in zip(low, high)], indexing='ij'), -1).reshape(-1, 3)
                flat = np.ravel_multi_index(cells.T, counts)
                if set(flat) != set(block['source_flat_cells']):
                    raise ValueError('Cover block does not match its assigned cells')
                assigned.extend(flat.tolist())
                corners = np.array(np.meshgrid(*zip(lo+low*step, lo+high*step), indexing='ij')).reshape(3, -1).T
                corners = corners @ cover_inverse[:3, :3].T+cover_inverse[:3, 3]
                worst_corner = max(worst_corner, float((np.linalg.norm(corners-centres[sphere_index], axis=1)-radii[sphere_index]).max()))
            if sorted(assigned) != retained.tolist() or len(saved) != len(entry['merged_blocks']):
                raise ValueError('Cover blocks omit or duplicate retained cells')
            worst_vertex = max(worst_vertex, float((np.linalg.norm(vertices[:, None]-centres[None], axis=2)-radii[None]).min(1).max()))
        if offset != len(kin['collision_spheres'][link]):
            raise ValueError('Uncertified extra collision spheres')
    if worst_corner > 1.e-9 or worst_vertex > 1.e-9:
        raise ValueError('Final serialized spheres do not cover source hull volume')
    return dict(spheres=sum(map(len, kin['collision_spheres'].values())), links=len(expected),
                source_geometries=len(geometries), max_block_corner_outside_m=worst_corner,
                max_source_vertex_outside_m=worst_vertex, full_source_hull_volume_covered=True)


def verify_h2_inscribed(urdf, config, report):
    """Check approximate spheres are inside source colliders; never certify coverage."""
    import trimesh
    from make_curobo_g1_config import PrimitiveCollision, urdf_collisions
    collisions, _ = urdf_collisions(urdf)
    kin = config['robot_cfg']['kinematics']
    excluded = {f'{side}_ankle_{axis}_link' for side in ('left', 'right') for axis in ('roll', 'pitch')}
    expected = {link for link, rows in collisions.items() if rows and link not in excluded}
    if set(kin['collision_spheres']) != expected or {entry['link'] for entry in report['geometries']} != expected:
        raise ValueError('Inscribed sphere report omits source collision links')
    worst, missing = 0., []
    count = 0
    for entry in report['geometries']:
        link = entry['link']
        rows = collisions[link]
        if len(rows) != 1:
            raise ValueError('Inscribed H2 validation needs one certificate per source collision')
        geometry, origin, scale = rows[0]
        spheres = kin['collision_spheres'][link]
        if not spheres:
            missing.append(link)
            continue
        count += len(spheres)
        centres = np.asarray([row['center'] for row in spheres])
        radii = np.asarray([row['radius'] for row in spheres])
        if not np.isfinite(centres).all() or not np.isfinite(radii).all() or (radii <= 0).any():
            raise ValueError('Invalid inscribed sphere data')
        if isinstance(geometry, PrimitiveCollision):
            local = (centres-origin[:3, 3]) @ origin[:3, :3]
            if geometry.kind == 'sphere':
                outside = np.linalg.norm(local, axis=1)+radii-geometry.parameters[0]
            else:
                radius, length = geometry.parameters
                outside = np.maximum(np.linalg.norm(local[:, :2], axis=1)+radii-radius,
                                     np.abs(local[:, 2])+radii-length/2)
        else:
            vertices = np.asarray(trimesh.load(geometry, force='mesh', process=False).vertices)*scale
            vertices = vertices @ origin[:3, :3].T+origin[:3, 3]
            planes = ConvexHull(vertices).equations
            outside = (centres @ planes[:, :3].T+planes[:, 3]+radii[:, None]).max(1)
        worst = max(worst, float(outside.max()))
    if count != report['sphere_count'] or count >= 1024 or worst > 1.e-8:
        raise ValueError('Inscribed sphere source-placement/budget check failed')
    gaps = [entry['worst_sampled_surface_gap_m'] for entry in report['geometries']
            if entry.get('worst_sampled_surface_gap_m') is not None]
    return dict(spheres=count, links=len(kin['collision_spheres']), max_sphere_outside_source_hull_m=worst,
                collision_links_with_no_spheres=missing,
                worst_sampled_source_surface_gap_m=max(gaps, default=None),
                full_source_hull_volume_covered=False, requires_independent_native_geometry_sweep=True)


def check_h2_source(args):
    """Original H2 source FK against MuJoCo's independent URDF importer, CPU only."""
    root = ET.parse(args.urdf).getroot()
    spec = mujoco.MjSpec.from_file(str(args.urdf.resolve()))
    spec.compiler.fusestatic = False
    spec.meshdir = str(args.urdf.resolve().parent)
    model = spec.compile()
    data = mujoco.MjData(model)
    source_joints = [joint for joint in root.findall('joint') if joint.get('type') != 'fixed']
    if model.njnt != len(source_joints) or model.njnt != 75:
        raise ValueError('H2 source joint contract changed')
    rng = np.random.default_rng(0)
    worst_p = worst_r = 0.
    for sample in range(args.samples):
        values = {}
        for joint in source_joints:
            limits = joint.find('limit')
            q = 0. if sample == 0 else rng.uniform(float(limits.get('lower')), float(limits.get('upper')))
            values[joint.get('name')] = q
            data.qpos[model.joint(joint.get('name')).qposadr[0]] = q
        mujoco.mj_kinematics(model, data)
        poses = source_urdf_fk(root, values)
        for name, pose in poses.items():
            body = data.body(name)
            worst_p = max(worst_p, float(np.linalg.norm(body.xpos-pose[:3, 3])))
            delta = body.xmat.reshape(3, 3).T @ pose[:3, :3]
            worst_r = max(worst_r, float(Rotation.from_matrix(delta).magnitude()))
    result = dict(robot_asset='robot:h2_sharpa', source_urdf=str(args.urdf), samples=args.samples,
                  joints=model.njnt, links=len(poses), max_pos_err_m=worst_p, max_rot_err_rad=worst_r,
                  comparison='Independent source XML FK versus MuJoCo URDF importer; cuRobo runtime FK remains a worker check')
    if args.spheres:
        if not args.cover_report:
            raise ValueError('H2 conservative spheres require --cover-report')
        config, report = json.loads(args.spheres.read_text()), json.loads(args.cover_report.read_text())
        validate = verify_h2_inscribed if report.get('sphere_fit') == 'inscribed' else verify_h2_cover
        result['coverage'] = validate(args.urdf, config, report)
    if worst_p > 1.e-5 or worst_r > 1.e-4:
        raise ValueError('H2 source FK mismatch')
    print(json.dumps(result, indent=2))
    if args.json_output:
        args.json_output.parent.mkdir(parents=True, exist_ok=True)
        args.json_output.write_text(json.dumps(result, indent=2)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mjcf', type=Path, default=REPO/DEFAULT_MJCF)
    p.add_argument('--urdf', type=Path, required=True)
    p.add_argument('--robot-asset', choices=('robot:g1', 'robot:h2_sharpa'), default='robot:g1')
    p.add_argument('--spheres', type=Path, help='cuRobo robot config (.json or .yml) whose spheres to check')
    p.add_argument('--cover-report', type=Path, help='H2 hull-volume certificate from the existing config generator')
    p.add_argument('--json-output', type=Path, help='Optional H2 source-FK and coverage check evidence')
    p.add_argument('--samples', type=int, default=100)
    args = p.parse_args()
    if args.samples < 1:
        p.error('--samples must be positive')
    if args.robot_asset == 'robot:h2_sharpa':
        return check_h2_source(args)
    src = mujoco.MjModel.from_xml_path(str(args.mjcf))
    spec = mujoco.MjSpec.from_file(str(args.urdf))
    # The URDF is kinematics-only; MuJoCo still needs inertia to compile.
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_TRUE
    spec.compiler.boundmass, spec.compiler.boundinertia = 1e-3, 1e-6
    spec.meshdir = str(REPO)
    dst = spec.compile()
    sd, dd = mujoco.MjData(src), mujoco.MjData(dst)
    joints = [mujoco.mj_id2name(dst, mujoco.mjtObj.mjOBJ_JOINT, j) for j in range(dst.njnt)]
    bodies = [mujoco.mj_id2name(dst, mujoco.mjtObj.mjOBJ_BODY, b) for b in range(1, dst.nbody)]
    assert len(joints) == src.njnt - 1, (len(joints), src.njnt)
    rng = np.random.default_rng(0)
    worst_p = worst_r = 0.
    for _ in range(args.samples):
        sd.qpos[:] = 0
        sd.qpos[3] = 1  # identity free-joint orientation, origin position
        for j in joints:
            sj, dj = src.joint(j), dst.joint(j)
            q = rng.uniform(*sj.range)
            sd.qpos[sj.qposadr[0]] = dd.qpos[dj.qposadr[0]] = q
        mujoco.mj_kinematics(src, sd)
        mujoco.mj_kinematics(dst, dd)
        base = sd.body('pelvis').xpos.copy()
        for b in bodies:
            worst_p = max(worst_p, np.abs(sd.body(b).xpos - base - dd.body(b).xpos).max())
            q = np.abs(np.dot(sd.body(b).xquat, dd.body(b).xquat))
            worst_r = max(worst_r, 2*np.arccos(min(1., q)))
    sd.qpos[:] = src.qpos0
    mujoco.mj_kinematics(src, sd)
    reference = mjcf_hulls(src, sd)
    placement, link = placement_error(urdf_hulls(args.urdf), reference)
    report = dict(joints=len(joints), links=len(bodies), samples=args.samples, max_pos_err_m=float(worst_p),
                  max_rot_err_rad=float(worst_r), collision_mesh_placement_err_m=placement,
                  worst_placement_link=link)
    if args.spheres:
        text = args.spheres.read_text()
        if args.spheres.suffix == '.json':
            config = json.loads(text)
        else:
            import yaml
            config = yaml.safe_load(text)
        report['spheres'] = sphere_report(config, reference)
        report['spheres'].pop('per_link')
    print(json.dumps(report, indent=1))
    if worst_p > 1e-5 or worst_r > 1e-4 or placement > 1e-5:
        raise SystemExit('URDF does not match the MJCF')


if __name__ == '__main__':
    main()
