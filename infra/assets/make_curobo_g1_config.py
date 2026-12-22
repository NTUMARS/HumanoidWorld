"""Write registered cuRobo arm configs from their authoritative robot source.

The G1 + INSPIRE config uses spheres inscribed in the collision hulls.

Step 3 of the planner model (see mjcf_to_urdf.py; moved from ``evaluation/runners/`` because it produces the
registered ``assets/robots/g1/planning/`` files). Plans pelvis-rooted waist (3) + both arms (14); INSPIRE finger joints
are locked (every request replaces the template values with the measured ones). Legs are not collision bodies.
Runs in ``.venv_sim`` (numpy, trimesh, PyYAML; the URDF is read with ElementTree). With ``--output`` ending in
``.json`` and ``--provenance``, writes the registered files: the config with repository-relative paths, the
planning-only URDF copy beside it and ``provenance.json`` listing every source and output file.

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
            raise ValueError('Analytic source primitives are not supported by the inscribed sphere fit')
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


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--urdf', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--body-tolerance-m', type=float, default=.01)
    p.add_argument('--hand-tolerance-m', type=float, default=.003)
    p.add_argument('--report', type=Path)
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


def write_provenance(args, urdf, collisions, count):
    """provenance.json: the planner's identity and the list of its outputs, the source MJCF and every collision
    mesh (planning/arm_request.py refuses a planner whose source files are missing)."""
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
        source_files=[str(Path(f).resolve().relative_to(REPO)) for f in files])
    args.provenance.write_text(json.dumps(record, indent=2) + '\n')


if __name__ == '__main__':
    main()
