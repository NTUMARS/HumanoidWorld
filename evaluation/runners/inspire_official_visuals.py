"""Align the official Inspire RH56DFX visual meshes (vendor URDF) to the G1 Inspire MJCF hand bodies.

Visual-only: the MJCF keeps physics, joints and collision. Only the hand and fingers are used; the vendor's
2-DoF wrist module (r_wrist_base_link, r_wrist_yaw) is dropped because the G1 hand mounts on G1's own wrist.
Each vendor link group is expressed in the matching MJCF body frame: a global rigid fit of the hand base at the
zero pose, then per-link ICP refinement against the existing MJCF visual mesh. Writes one .npz per side with
the aligned triangles, vendor part name and vendor rgba, plus alignment residuals.

    .venv_sim/bin/python evaluation/runners/inspire_official_visuals.py VENDOR_URDF_DIR OUT_DIR
"""
import argparse
import itertools
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from render_gs_episode import read_stl

REPO = Path(__file__).resolve().parents[2]
MJCF = REPO / 'whole_body_controller/gear_sonic/data/robot_model/model_data/g1/g1_29dof_with_inspire_hand.xml'
FINGERS = ('index', 'middle', 'ring', 'little')
MJCF_FINGER = {'index': 'index', 'middle': 'middle', 'ring': 'ring', 'little': 'pinky'}


def groups(side):
    """{MJCF body: [vendor links whose visuals ride on it]} for one side."""
    s, h = side[0], side
    out = {f'{h}_hand_base_link': [f'{s}_hand_base', 'plam'],
           f'{h}_hand_thumb_proximal_base': [f'{h}_thumb_1'],
           f'{h}_hand_thumb_proximal': [f'{h}_thumb_2', f'{h}_thumb_rubber_1'],
           f'{h}_hand_thumb_intermediate': [f'{h}_thumb_3', f'{h}_thumb_rubber_2'],
           f'{h}_hand_thumb_distal': [f'{h}_thumb_4', f'{h}_thumb_rubber_3', f'{h}_thumb_pad', f'{h}_thumb_tip']}
    for f in FINGERS:
        g = MJCF_FINGER[f]
        out[f'{h}_hand_{g}_proximal'] = [f'{h}_{f}_1', f'{h}_{f}_rubber_1']
        out[f'{h}_hand_{g}_intermediate'] = [f'{h}_{f}_2', f'{h}_{f}_rubber_2', f'{h}_{f}_pad', f'{h}_{f}_tip']
    return out


def origin_matrix(element):
    m = np.eye(4)
    if element is not None:
        m[:3, :3] = Rotation.from_euler('xyz', np.fromstring(element.get('rpy', '0 0 0'), sep=' ')).as_matrix()
        m[:3, 3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
    return m


def vendor_world(root):
    """Zero-pose world transforms and (triangles, rgba) per vendor link."""
    parent = {j.find('child').get('link'): j for j in root.iter('joint')}
    cache = {}
    def world(link):
        if link not in cache:
            j = parent.get(link)
            cache[link] = np.eye(4) if j is None else world(j.find('parent').get('link')) @ origin_matrix(j.find('origin'))
        return cache[link]
    return {l.get('name'): world(l.get('name')) for l in root.iter('link')}


def mjcf_body_points(model, body):
    pts = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != body or model.geom_group[g] != 1:
            continue
        d = model.geom_dataid[g]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, model.geom_quat[g])
        pts.append(model.mesh_vert[model.mesh_vertadr[d]:model.mesh_vertadr[d] + model.mesh_vertnum[d]] @ R.reshape(3, 3).T
                   + model.geom_pos[g])
    return np.concatenate(pts)


def icp(source, target, init, iterations=60, trim=.9):
    """Rigid point-to-point ICP (trimmed). Returns the 4x4 transform and RMS of the kept pairs."""
    tree = cKDTree(target)
    T = init.copy()
    for _ in range(iterations):
        moved = source @ T[:3, :3].T + T[:3, 3]
        dist, idx = tree.query(moved)
        keep = dist <= np.quantile(dist, trim)
        a, b = moved[keep], target[idx[keep]]
        ca, cb = a.mean(0), b.mean(0)
        U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        R = Vt.T @ D @ U.T
        step = np.eye(4)
        step[:3, :3], step[:3, 3] = R, cb - R @ ca
        T = step @ T
    moved = source @ T[:3, :3].T + T[:3, 3]
    dist, _ = tree.query(moved)
    return T, float(np.sqrt(np.mean(dist[dist <= np.quantile(dist, trim)] ** 2))), float(np.median(dist))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vendor_dir', type=Path, help='folder containing RH56DFX_L_with_Wrist and RH56DFX_R_with_Wrist')
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    report = {}
    for side, tag in (('left', 'L'), ('right', 'R')):
        package = args.vendor_dir / f'RH56DFX_{tag}_with_Wrist'
        root = ET.parse(package / 'urdf' / f'RH56DFX_{tag}_with_Wrist.urdf').getroot()
        world = vendor_world(root)
        visuals = {}
        for link in root.iter('link'):
            v = link.find('visual')
            if v is None:
                continue
            tri = read_stl(package / 'meshes' / Path(v.find('geometry/mesh').get('filename')).name)
            local = origin_matrix(v.find('origin'))
            rgba = np.fromstring(v.find('material/color').get('rgba'), sep=' ')
            visuals[link.get('name')] = (tri @ local[:3, :3].T + local[:3, 3], rgba)

        base_body = model.body(f'{side}_hand_base_link').id
        base_pose = np.eye(4)
        base_pose[:3, :3], base_pose[:3, 3] = data.xmat[base_body].reshape(3, 3), data.xpos[base_body]
        mapping = groups(side)
        vendor_base = f'{tag.lower()}_hand_base'

        def vendor_points(links, frame):
            """Vendor link triangles expressed in the frame of vendor link `frame` (zero pose)."""
            inv = np.linalg.inv(world[frame])
            out = []
            for l in links:
                T = inv @ world[l]
                out.append(visuals[l][0] @ T[:3, :3].T + T[:3, 3])
            return out

        # 1) global fit: vendor hand base + palm pad onto MJCF hand base, over the 24 axis-aligned rotations
        src = np.concatenate(vendor_points(mapping[f'{side}_hand_base_link'], vendor_base))[::3]
        tgt = mjcf_body_points(model, base_body)
        best = None
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((1, -1), repeat=3):
                R = np.zeros((3, 3))
                for i, (p, sgn) in enumerate(zip(perm, signs)):
                    R[i, p] = sgn
                if np.linalg.det(R) < 0:
                    continue
                init = np.eye(4)
                init[:3, :3] = R
                init[:3, 3] = tgt.mean(0) - R @ src.mean(0)
                T, rms, med = icp(src, tgt, init, iterations=30)
                if best is None or rms < best[1]:
                    best = (T, rms, med)
        vendor_base_to_mjcf_base = best[0]
        print(f'{side}: global hand-base fit RMS {best[1]*1000:.2f} mm', flush=True)

        out, side_report = {}, {}
        for body, links in mapping.items():
            bid = model.body(body).id
            pose = np.eye(4)
            pose[:3, :3], pose[:3, 3] = data.xmat[bid].reshape(3, 3), data.xpos[bid]
            frame = links[0]
            # vendor link frame -> MJCF body frame through the global fit at the zero pose
            init = np.linalg.inv(pose) @ base_pose @ vendor_base_to_mjcf_base @ np.linalg.inv(world[vendor_base]) @ world[frame]
            parts = vendor_points(links, frame)
            target = mjcf_body_points(model, bid)
            T, rms, med = icp(np.concatenate(parts)[::2], target, init)
            drift = np.linalg.inv(init) @ T
            side_report[body] = {'vendor_links': links, 'icp_rms_mm': round(rms * 1000, 3), 'median_mm': round(med * 1000, 3),
                                 'refinement_mm': round(float(np.linalg.norm(drift[:3, 3])) * 1000, 3),
                                 'refinement_deg': round(float(np.degrees(Rotation.from_matrix(drift[:3, :3]).magnitude())), 3)}
            print(f'  {body:34s} rms {rms*1000:6.2f} mm  median {med*1000:6.2f} mm  '
                  f'refine {side_report[body]["refinement_mm"]:.2f} mm / {side_report[body]["refinement_deg"]:.2f} deg', flush=True)
            for link, tri in zip(links, parts):
                out[f'{body}::{link}'] = (tri @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
                out[f'{body}::{link}::rgba'] = visuals[link][1].astype(np.float32)
        np.savez_compressed(args.output / f'inspire_official_{side}.npz', **out)
        report[side] = {'global_base_fit_rms_mm': round(best[1] * 1000, 3), 'bodies': side_report}
    (args.output / 'alignment.json').write_text(json.dumps(report, indent=2) + '\n')
    print(args.output / 'alignment.json')


if __name__ == '__main__':
    main()
