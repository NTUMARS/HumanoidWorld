"""H2 right-wrist camera module meshes from the registered dimensions (robot:h2_sharpa `camera_mounts.mounts.wrist`).

Placeholder design (no real CAD yet): a 3D-printed cuff around the right_wrist_yaw_link housing with a
camera pod under the palm side and a lens barrel, placed so that the lens's optical centre is the registered mount pose
(the a18 pour-water wrist camera). A 42 mm D405 at that pose would cut into the wrist housing, so the pod holds a
32 x 25 mm board camera. `module_meshes` builds the printed part (cuff + pod) and the lens in the link frame (metres)
for the display; run as a script, this checks that no display vertex of the wrist link and hand lies inside them and
can export both parts as OBJ files for other tools or printing. Display only: no collision, no mass.

Link frame W = right_wrist_yaw_link: x along the fingers, palm side -z, thumb +y. Camera frame C (x view, z image up)
= W * T(position_m) * R(rpy_deg, extrinsic xyz).

    PYTHONPATH=src:evaluation/runners .venv_sim/bin/python evaluation/runners/h2_wrist_camera_module.py [--obj-dir DIR]
"""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from humanoid_newton.runtime.project_catalog import asset_file, asset_metadata

ROBOT = 'robot:h2_sharpa'
MOUNT = 'wrist'


def _rounded_rect(half_y, half_z, radius, offset=0., n=10):
    """Closed counter-clockwise (y, z) loop of a rounded rectangle, offset outward by `offset`."""
    cy, cz, r = half_y - radius, half_z - radius, radius + offset
    points = []
    for (sy, sz), start in zip(((1, 1), (-1, 1), (-1, -1), (1, -1)), (0, 90, 180, 270)):
        for phi in np.radians(np.linspace(start, start + 90, n)):
            points.append((sy * cy + r * np.cos(phi), sz * cz + r * np.sin(phi)))
    return np.asarray(points)


def _prism(profile, x0, x1):
    """Solid extrusion of a convex closed (y, z) profile along x."""
    import trimesh
    k = len(profile)
    ring = lambda x: np.c_[np.full(k, x), profile]  # noqa: E731
    vertices = np.vstack([ring(x0), ring(x1), [[x0, *profile.mean(0)], [x1, *profile.mean(0)]]])
    faces = []
    for i in range(k):
        j = (i + 1) % k
        faces += [(i, j, k + j), (i, k + j, k + i), (2 * k, j, i), (2 * k + 1, k + i, k + j)]
    mesh = trimesh.Trimesh(vertices, faces)
    mesh.fix_normals()
    return mesh


def _tube(inner, outer, x0, x1):
    """Solid closed band between two matching closed (y, z) loops, extruded along x."""
    import trimesh
    k = len(inner)
    rails = [np.c_[np.full(k, x), loop] for x, loop in ((x0, inner), (x0, outer), (x1, inner), (x1, outer))]
    a, b, c, d = (np.arange(k) + m * k for m in range(4))  # inner x0, outer x0, inner x1, outer x1
    faces = []
    for i in range(k):
        j = (i + 1) % k
        for p, q in ((a, c), (b, d), (a, b), (c, d)):  # inner wall, outer wall, x0 cap, x1 cap
            faces += [(p[i], p[j], q[j]), (p[i], q[j], q[i])]
    mesh = trimesh.Trimesh(np.vstack(rails), faces)
    mesh.fix_normals()
    return mesh


def _cylinder_x(radius, x0, x1):
    import trimesh
    mesh = trimesh.creation.cylinder(radius, x1 - x0, sections=48)
    mesh.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [0, 1, 0]))
    mesh.apply_translation([(x0 + x1) / 2, 0, 0])
    return mesh


def _dimensions(mount):
    module = mount['module']
    return module['cuff_in_link_frame'], module['pod_in_camera_frame'], module['lens_in_camera_frame']


def module_meshes(mount):
    """{display part: trimesh in W} of a registered camera mount; the cuff and the pod are one printed part."""
    import trimesh
    from h2_sharpa_display import mount_optical_pose
    cuff, pod, lens = _dimensions(mount)
    t_wc = mount_optical_pose(mount)
    pod_mesh = _prism(_rounded_rect(pod['half_y_m'], pod['half_z_m'], pod['corner_radius_m']), *pod['x_m'])
    lens_mesh = _cylinder_x(lens['radius_m'], *lens['x_m'])
    for mesh in (pod_mesh, lens_mesh):
        mesh.apply_transform(t_wc)
    bore = _rounded_rect(cuff['half_y_m'], cuff['half_z_m'], cuff['corner_radius_m'])
    outer = _rounded_rect(cuff['half_y_m'], cuff['half_z_m'], cuff['corner_radius_m'], cuff['wall_m'])
    return dict(mount=trimesh.util.concatenate([_tube(bore, outer, *cuff['x_m']), pod_mesh]), lens=lens_mesh)


def obj_text(name, mesh):
    lines = [f'# H2 right wrist camera module: {name} (evaluation/runners/h2_wrist_camera_module.py)',
             '# Frame right_wrist_yaw_link, metres. Placeholder design, no CAD.', f'o {name}']
    lines += [f'v {x:.6f} {y:.6f} {z:.6f}' for x, y, z in mesh.vertices]
    lines += [f'f {a + 1} {b + 1} {c + 1}' for a, b, c in mesh.faces]
    return '\n'.join(lines) + '\n'


def _in_rounded_rect(yz, half_y, half_z, radius, offset=0.):
    q = np.abs(yz) - [half_y - radius, half_z - radius]
    return np.linalg.norm(np.maximum(q, 0.), axis=1) + np.minimum(q.max(1), 0.) <= radius + offset


def clearance_report(mount):
    """Display vertices of the meshes on the wrist link (the hand included) inside the module solids, in W."""
    from pxr import Usd, UsdGeom
    from h2_sharpa_display import mount_optical_pose, physical_link_mapping, reference_display
    stage = Usd.Stage.CreateInMemory()
    bindings, _ = reference_display(stage, '/World/H2')
    urdf = ET.parse(asset_file(ROBOT, 'urdf')).getroot()
    moving = ['pelvis'] + [j.find('child').get('link') for j in urdf.findall('joint') if j.get('type') != 'fixed']
    mapping = physical_link_mapping(moving)
    wrist = mapping[mount['link']][0]
    points = []
    for item in bindings:
        index, fixed = mapping[item['physical_link']]
        if index != wrist or item.get('face_partition'):
            continue
        source = np.asarray(UsdGeom.Mesh(stage.GetPrimAtPath(item['stage_mesh'])).GetPointsAttr().Get(), float)
        to_w = fixed @ np.asarray(item['mesh_to_physical_link'], float)
        points.append(source @ to_w[:3, :3].T + to_w[:3, 3])
    w = np.vstack(points)
    t_wc = mount_optical_pose(mount)
    c = (w - t_wc[:3, 3]) @ t_wc[:3, :3]
    cuff, pod, lens = _dimensions(mount)
    within = lambda p, span: (p[:, 0] >= span[0]) & (p[:, 0] <= span[1])  # noqa: E731
    in_bore = _in_rounded_rect(w[:, 1:], cuff['half_y_m'], cuff['half_z_m'], cuff['corner_radius_m'])
    in_pod = _in_rounded_rect(c[:, 1:], pod['half_y_m'], pod['half_z_m'], pod['corner_radius_m'])
    return dict(robot_points_checked=len(w), outside_cuff_bore=int((within(w, cuff['x_m']) & ~in_bore).sum()),
                inside_pod=int((within(c, pod['x_m']) & in_pod).sum()),
                inside_lens=int((within(c, lens['x_m']) & (np.linalg.norm(c[:, 1:], axis=1) <= lens['radius_m'])).sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--obj-dir', type=Path, help='also write <part>.obj (link frame, metres) into this new folder')
    args = parser.parse_args()
    from pxr import Work
    Work.SetConcurrencyLimit(1)
    mount = asset_metadata(ROBOT)['camera_mounts']['mounts'][MOUNT]
    meshes = module_meshes(mount)
    report = dict(clearance=clearance_report(mount),
                  parts={part: dict(vertices=len(mesh.vertices), faces=len(mesh.faces),
                                    size_m=np.ptp(mesh.vertices, axis=0).round(4).tolist())
                         for part, mesh in meshes.items()})
    if args.obj_dir:
        args.obj_dir.mkdir(parents=True, exist_ok=False)
        for part, mesh in meshes.items():
            (args.obj_dir / f'{part}.obj').write_text(obj_text(part, mesh))
        report['obj_dir'] = str(args.obj_dir)
    print(json.dumps(report, indent=2))
    if sum(report['clearance'][key] for key in ('outside_cuff_bore', 'inside_pod', 'inside_lens')):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
