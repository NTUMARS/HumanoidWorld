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


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mjcf', type=Path, default=REPO/DEFAULT_MJCF)
    p.add_argument('--urdf', type=Path, required=True)
    p.add_argument('--spheres', type=Path, help='cuRobo robot config (.json or .yml) whose spheres to check')
    p.add_argument('--samples', type=int, default=100)
    args = p.parse_args()
    if args.samples < 1:
        p.error('--samples must be positive')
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
