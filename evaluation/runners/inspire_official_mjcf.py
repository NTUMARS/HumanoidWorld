"""Rebuild the G1 MJCF Inspire hands from the official INSPIRE-ROBOTS RH56DFX URDF (vendor package).

Keeps the delivered model's body, joint and actuator names, the wrist mount and all non-hand content.
Everything inside each hand comes from the vendor URDF: link frames, joint axes and limits (0 = open),
mimic multipliers (as equality polycoefs), masses/inertias, visual meshes and collision meshes. The vendor
2-DoF wrist module is excluded; the vendor hand base is mounted where the aligned vendor hand base sits on the
delivered hand base (rigid fit of the two hand-base meshes). Fixed vendor sub-links (rubber, pad, tip, palm
pad) are merged into their moving parent body. The hand-base collision and the finger and thumb shell collisions
(merged per finger link, pads and tips apart) are convex-decomposed with CoACD.

    pip install --no-deps --target "$TMPDIR/coacd_lib" coacd   # generation only, outside the project environment
    PYTHONPATH="$TMPDIR/coacd_lib" .venv_sim/bin/python evaluation/runners/inspire_official_mjcf.py VENDOR_URDF_DIR
"""
import argparse
import hashlib
import json
import re
import shutil
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).parent))
from inspire_official_visuals import origin_matrix
from inspire_joint_mapping import kabsch
from render_gs_episode import read_stl

REPO = Path(__file__).resolve().parents[2]
MODEL_DIR = REPO / 'whole_body_controller/gear_sonic/data/robot_model/model_data/g1'
SOURCE = MODEL_DIR / 'g1_29dof_with_inspire_hand.xml'
TARGET = MODEL_DIR / 'g1_29dof_with_inspire_official_hand.xml'
MESH_SUBDIR = 'inspire_official'  # model_data/g1/inspire_official/meshes
BUNDLE = REPO / 'assets/bundles/inspire_rh56dfx_official'
FINGERS = (('index', 'index'), ('middle', 'middle'), ('ring', 'ring'), ('pinky', 'little'))


def structure(side):
    """[(MJCF body, vendor moving link, [vendor fixed links merged in], MJCF joint or None, MJCF parent)]"""
    h, t = side, side[0]
    rows = [(f'{h}_hand_base_link', f'{t}_hand_base', ['plam'], None, None),
            (f'{h}_hand_thumb_proximal_base', f'{h}_thumb_1', [], f'{h}_hand_thumb_yaw_joint', f'{h}_hand_base_link'),
            (f'{h}_hand_thumb_proximal', f'{h}_thumb_2', [f'{h}_thumb_rubber_1'], f'{h}_hand_thumb_pitch_joint', f'{h}_hand_thumb_proximal_base'),
            (f'{h}_hand_thumb_intermediate', f'{h}_thumb_3', [f'{h}_thumb_rubber_2'], f'{h}_hand_thumb_intermediate_joint', f'{h}_hand_thumb_proximal'),
            (f'{h}_hand_thumb_distal', f'{h}_thumb_4', [f'{h}_thumb_rubber_3', f'{h}_thumb_pad', f'{h}_thumb_tip'], f'{h}_hand_thumb_distal_joint', f'{h}_hand_thumb_intermediate')]
    for mj, vd in FINGERS:
        joint = f'{h}_hand_{mj}_joint'
        rows += [(f'{h}_hand_{mj}_proximal', f'{h}_{vd}_1', [f'{h}_{vd}_rubber_1'], joint, f'{h}_hand_base_link'),
                 (f'{h}_hand_{mj}_intermediate', f'{h}_{vd}_2', [f'{h}_{vd}_rubber_2', f'{h}_{vd}_pad', f'{h}_{vd}_tip'],
                  f'{h}_hand_{mj}_intermediate_joint', f'{h}_hand_{mj}_proximal')]
    return rows


def fmt(values):
    return ' '.join(f'{float(v):.9g}' for v in values)


def quat_wxyz(R):
    x, y, z, w = Rotation.from_matrix(R).as_quat()
    return [w, x, y, z]


def combine_inertia(parts):
    """parts: [(mass, com(3), inertia 3x3 about com, all in one frame)] -> mass, com, inertia about com."""
    mass = sum(m for m, _, _ in parts)
    com = sum(m * c for m, c, _ in parts) / mass
    total = np.zeros((3, 3))
    for m, c, I in parts:
        d = c - com
        total += I + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))
    return mass, com, total


def write_stl(path, vertices, faces):
    tri = vertices[faces].astype(np.float32)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    with open(path, 'wb') as stream:
        stream.write(b'Inspire RH56DFX hand base convex piece (CoACD)'.ljust(80, b' '))
        stream.write(struct.pack('<I', len(tri)))
        for n, t in zip(normal.astype(np.float32), tri):
            stream.write(n.tobytes() + t.tobytes() + b'\0\0')


def enclosed_volume(vertices, faces):
    """Absolute signed volume of a triangulated CoACD piece, in cubic metres."""
    tri = np.asarray(vertices, dtype=np.float64)[np.asarray(faces, dtype=np.int64)]
    return abs(np.einsum('ij,ij->', tri[:, 0], np.cross(tri[:, 1], tri[:, 2]))) / 6.0


FINGER_DEFAULT_TEMPLATE = '    <default class="finger_motor">\n      <joint damping="0.05" armature="0.01" frictionloss="0.1"/>\n    </default>'
FINGER_DEFAULT_FITTED = '    <default class="finger_motor">\n      <joint damping="0.05" armature="0.001" frictionloss="0.02"/>\n    </default>'


def refresh_reach_profile():
    """Re-measure the right-hand reach profile on TARGET and fingerprint every file it loads (asset.json)."""
    path = REPO / 'assets/robots/g1/asset.json'
    asset = json.loads(path.read_text())
    target = str(TARGET.relative_to(REPO))
    if asset['files']['inspire_controller_mjcf'] != target:
        return None
    model = mujoco.MjModel.from_xml_path(str(TARGET))
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    profile = asset['right_hand_reach_profiles']['inspire']
    reference = model.body(profile['reference_body']).id
    wrist = model.body('right_wrist_yaw_link').id
    profile['wrist_to_reference_m'] = float(np.linalg.norm(data.xpos[reference] - data.xpos[wrist]))
    upper = profile['arm_chain_to_wrist_m'] + profile['wrist_to_reference_m'] - profile['reach_safety_margin_m']
    profile['max_distance_m'] = upper
    profile['forward_range_m'][1] = upper
    text = TARGET.read_text()
    meshdir = TARGET.parent / re.search(r'meshdir="([^"]+)"', text).group(1)
    files = sorted({str((meshdir / f).resolve().relative_to(REPO)) for f in re.findall(r'<mesh [^>]*file="([^"]+)"', text)})
    digest = lambda f: hashlib.sha256((REPO / f).read_bytes()).hexdigest()
    profile['source_sha256'] = {target: digest(target), **{f: digest(f) for f in files}}
    path.write_text(json.dumps(asset, indent=2, ensure_ascii=False) + '\n')
    return profile['wrist_to_reference_m']


REV_1_0_BODY = REPO / 'whole_body_controller/gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml'
REV_1_0_SHIFT_M = .010  # rev_1_0 torso_link origin sits 10 mm lower (waist_roll 0.044, torso 0 vs 0.035 + 0.019)


def apply_rev_1_0_body(text):
    """G1 rev_1_0 waist/torso (the SONIC v1.1 training robot) from Unitree's rev_1_0 MJCF; hands untouched.

    Meshes, inertials and joint frames come from REV_1_0_BODY. Everything else attached to torso_link (head,
    logo, shoulders, IMU site, MJCF head camera) moves +10 mm in the torso frame, so it stays put in the world.
    The rev_1_0 torso has no separate waist_support_link geometry."""
    if 'torso_link_rev_1_0.STL' in text:
        return text
    rev = ET.parse(REV_1_0_BODY).getroot()
    bodies = {b.get('name'): b for b in rev.iter('body')}

    def inertial(name):
        a = bodies[name].find('inertial').attrib
        return (f'<inertial pos="{a["pos"]}" quat="{a["quat"]}" mass="{a["mass"]}" '
                f'diaginertia="{a["diaginertia"]}" />')

    def sub(pattern, replacement, count=1):
        nonlocal text
        text, n = re.subn(pattern, replacement, text, flags=re.S)
        if n != count:
            raise ValueError(f'rev_1_0 body edit matched {n} times, expected {count}: {pattern}')

    for part in ('waist_yaw_link', 'waist_roll_link', 'torso_link'):
        sub(f'file="{part}.STL"', f'file="{part}_rev_1_0.STL"')
        sub(f'(<body name="{part}"[^>]*>\\s*)<inertial [^>]*/>', lambda m, p=part: m.group(1) + inertial(p))
    sub(r'<body name="waist_roll_link" pos="-0.0039635 0 0.035">', '<body name="waist_roll_link" pos="-0.0039635 0 0.044">')
    sub(r'<body name="torso_link" pos="0 0 0.019">', '<body name="torso_link">')
    sub(r'pos="0.0039635 0 -0.054"', 'pos="0.0039635 0 -0.044"', count=6)  # logo + head (visual and collision)
    sub(r'\s*<geom pos="0.0039635 0 -0.044" quat="1 0 0 0" type="mesh"[^>]*mesh="waist_support_link" />', '', count=2)
    sub(r'<camera name="head_camera" pos="0.095 0 0.16"', '<camera name="head_camera" pos="0.095 0 0.17"')
    sub(r'<site name="imu" size="0.01" pos="-0.03959 -0.00224 0.13792" />',
        '<site name="imu" size="0.01" pos="-0.03959 -0.00224 0.14792" />')
    for side in ('0.10022', '-0.10021'):
        sub(f'pos="0.0039563 {side} 0.23778"', f'pos="0.0039563 {side} 0.24778"')
    return text


# Motor model per body joint: reflected rotor armature [kg m^2] and the motor torque limit [N m], as in SONIC's
# training and deploy actuator config (gear_sonic/envs/manager_env/robots/g1.py, policy_parameters.hpp). It matches
# Unitree's rev_1_0 (unitree_rl_lab, g1_29dof_rev_1_0.urdf) except hip pitch: N7520-22.5 there ("old is 7520_14 new
# is 7520_22"), N7520-14.3 / 88 N m in Unitree's files (follow SONIC).
ARMATURE_5020, ARMATURE_7520_14, ARMATURE_7520_22, ARMATURE_4010 = 0.003609725, 0.010177520, 0.025101925, 0.00425
REV_1_0_MOTORS = {
    'hip_pitch': (ARMATURE_7520_22, 139), 'hip_yaw': (ARMATURE_7520_14, 88), 'waist_yaw': (ARMATURE_7520_14, 88),
    'hip_roll': (ARMATURE_7520_22, 139), 'knee': (ARMATURE_7520_22, 139),
    'ankle_pitch': (2*ARMATURE_5020, 50), 'ankle_roll': (2*ARMATURE_5020, 50),  # two 5020 through the linkage
    'waist_roll': (2*ARMATURE_5020, 50), 'waist_pitch': (2*ARMATURE_5020, 50),
    'shoulder_pitch': (ARMATURE_5020, 25), 'shoulder_roll': (ARMATURE_5020, 25), 'shoulder_yaw': (ARMATURE_5020, 25),
    'elbow': (ARMATURE_5020, 25), 'wrist_roll': (ARMATURE_5020, 25),
    'wrist_pitch': (ARMATURE_4010, 5), 'wrist_yaw': (ARMATURE_4010, 5)}


# RH56DFX hand motor torque limits [N m] (MJCF ctrlrange), per hand joint. Listings give at least 15 N at the thumb and
# 10 N per finger; at the fingertip lever, coupled joints included, that is about 2.7 N m thumb bend and 1.25 N m per
# finger. Thumb yaw keeps 1 N m. The vendor URDF's effort="1" on every joint is an export placeholder.
# docs/unitree_g1/01_body_and_motors.md#real-teleoperation-operating-range-rh56dfx
INSPIRE_DFX_MOTORS = {'thumb_yaw': 1., 'thumb_pitch': 2.7, 'index': 1.25, 'middle': 1.25, 'ring': 1.25, 'pinky': 1.25}


def apply_inspire_dfx_motors(text):
    """Both hands' motor ctrlrange from INSPIRE_DFX_MOTORS; idempotent."""
    for side in ('left', 'right'):
        for key, limit in INSPIRE_DFX_MOTORS.items():
            name = f'{side}_hand_{key}_joint'
            motor = re.search(f'<motor name="[^"]*" joint="{name}" ctrlrange="[^"]*"', text)
            if motor is None:
                raise ValueError(f'No motor for {name}')
            text = text.replace(motor.group(0),
                                re.sub(r'ctrlrange="[^"]*"', f'ctrlrange="-{limit:g} {limit:g}"', motor.group(0)))
    return text


# Hand joint limits and mimic equalities (the screw self-lock is a joint limit too). MuJoCo's default soft constraint
# (solref 0.02, solimp 0.9 0.95) on the 0.001 armature yields under a grip: the four fingers pressing a held barrel
# onto the thumb pushed the thumb bend 0.055 rad past its lock and past its own open stop. Real RH56DFX
# linkages are rigid: in 15 teleoperation datasets the holding thumb bend stays at 0.5-0.86 and never returns to open.
# timeconst 0.01 s is MuJoCo's floor for the 5 ms control step (2 x dt).
INSPIRE_HAND_CONSTRAINT = 'solref="0.01 1" solimp="0.99 0.999 0.001"'
INSPIRE_HAND_LIMIT = 'solreflimit="0.01 1" solimplimit="0.99 0.999 0.001"'


def apply_inspire_hand_constraints(text):
    """Stiff hand joint limits (finger_motor class) and hand mimic equalities; idempotent."""
    if FINGER_DEFAULT_FITTED not in text and INSPIRE_HAND_LIMIT not in text:
        raise ValueError('finger_motor default not the fitted one')
    text = text.replace(FINGER_DEFAULT_FITTED, FINGER_DEFAULT_FITTED.replace('"/>', f'" {INSPIRE_HAND_LIMIT}/>'), 1)
    return re.sub(r'(<joint joint1="(?:left|right)_hand_\w+" joint2="(?:left|right)_hand_\w+" polycoef="[^"]*")(/>)',
                  rf'\1 {INSPIRE_HAND_CONSTRAINT}\2', text)


# Finger and thumb collision outlines. Each finger link carries several overlapping vendor shells (cover,
# rubber, pad, tip); one convex hull per shell filled the concave sides of its link, so the union of the hulls reached
# 3.3-4.7 mm beyond the union of the meshes on the palm (grasp) side of the finger and thumb links. At the real
# power-grasp end pose the thumb and index meshes touch while their hulls overlapped 3 mm (the sim thumb stopped at
# 0.535 instead of the real 0.50). A link listed in FINGER_BODY_PIECES collides as CoACD pieces of its merged shells
# (pads and tips keep their own hulls, already within 0.5 mm): (piece cap, concavity threshold). Per-shell
# decomposition of the thin shells needed 6-8 pieces each for less (790 hand shapes at 16 per shell).
FINGER_HULL_KEEP = ('_pad', '_tip')
# Excess (mm) one hull -> chosen, right hand, palm side max/p95 and all directions p95/p99: finger proximal
# 4.6/3.4 -> 3.1/2.4 (all 2.6/4.0 -> 2.3/2.6), finger intermediate 3.4/2.9 -> 1.9/1.1 (all 2.1/3.1 -> 1.1/1.6), thumb
# intermediate 4.7/2.8 -> 1.8/0.7, thumb proximal base 1.8/1.7 -> 1.8/0.4. 8 pieces for the finger intermediate (1.9/1.1)
# and the thumb distal changed little and left the thumb-index overlap of the real power-grasp end pose at 3.4 mm, so they
# were dropped (as few shapes as useful). The thumb proximal and distal links' hulls are within 1.5 mm already.
FINGER_BODY_PIECES = {'finger_proximal': (4, .01), 'finger_intermediate': (4, .01), 'thumb_intermediate': (4, .005),
                      'thumb_proximal_base': (4, .02)}
# the ring and little fingers' collision must not stand out of their visual shells anywhere (an
# inset is preferred). CoACD's pieces stood up to 0.24 mm out (support function over 2000 directions); those links'
# pieces are eroded by their largest excess plus INSET_MARGIN_M. Pads and tips stay their vendor hulls (no excess).
INSET_FINGERS = ('ring', 'pinky')
INSET_MARGIN_M = 5e-5
_N = 2000
_I = np.arange(_N) + .5
_PHI, _TH = np.arccos(1 - 2*_I/_N), np.pi*(1 + 5**.5)*_I
SUPPORT_DIRECTIONS = np.c_[np.cos(_TH)*np.sin(_PHI), np.sin(_TH)*np.sin(_PHI), np.cos(_PHI)]


def support_excess(pieces, shell_vertices):
    """Largest distance (m) by which the pieces reach past the shells in any direction (support functions)."""
    h_pieces = (np.vstack([pv for pv, _ in pieces]) @ SUPPORT_DIRECTIONS.T).max(0)
    return float((h_pieces - (np.asarray(shell_vertices) @ SUPPORT_DIRECTIONS.T).max(0)).max())


def erode_convex(vertices, distance):
    """Convex piece shrunk by moving every face plane `distance` inward (erosion by a ball); (vertices, faces)."""
    from scipy.optimize import linprog
    from scipy.spatial import ConvexHull, HalfspaceIntersection
    eq = ConvexHull(np.asarray(vertices, dtype=np.float64)).equations.copy()  # n.x + c <= 0, |n| = 1
    eq[:, 3] += distance
    # interior point: the centre of the largest ball inside the eroded piece (Chebyshev centre)
    res = linprog([0, 0, 0, -1], A_ub=np.c_[eq[:, :3], np.ones(len(eq))], b_ub=-eq[:, 3],
                  bounds=[(None, None)]*3 + [(0, None)])
    if not res.success or res.x[3] <= 1e-6:
        raise ValueError(f'piece thinner than twice the inset {distance*1000:.2f} mm')
    hull = ConvexHull(HalfspaceIntersection(eq, res.x[:3]).intersections)
    faces = hull.simplices.copy()
    centre = hull.points[hull.vertices].mean(0)
    tri = hull.points[faces]
    outward = np.einsum('ij,ij->i', np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), tri.mean(1) - centre) > 0
    faces[~outward] = faces[~outward][:, ::-1]
    return hull.points, faces


def inset_pieces(body, pieces, shell_vertices, report):
    """INSET_FINGERS links: erode every piece so none reaches past the shells (idempotent: the inset is the excess
    left plus the margin, zero once the pieces sit INSET_MARGIN_M inside)."""
    if not any(f'_{finger}_' in body for finger in INSET_FINGERS):
        return pieces
    excess = support_excess(pieces, shell_vertices)
    inset = max(0., excess + INSET_MARGIN_M) if excess > -INSET_MARGIN_M/2 else 0.
    report.update(excess_before_mm=round(1000*excess, 3), inset_mm=round(1000*inset, 3))
    if inset == 0.:
        return pieces
    pieces = [erode_convex(pv, inset) for pv, _ in pieces]
    report['excess_after_mm'] = round(1000*support_excess(pieces, shell_vertices), 3)
    return pieces


FINGER_COLLISION_GEOM = re.compile(r'^(?P<pad>[ \t]*)<geom type="mesh" density="0" rgba="(?P<rgba>[^"]*)" '
                                   r'mesh="(?P<mesh>inspire_(?:left|right)_[a-z0-9_]+)" '
                                   r'pos="(?P<pos>[^"]*)" quat="(?P<quat>[^"]*)" />$')


def finger_body_kind(body):
    """'finger_proximal' for right_hand_index_proximal etc., 'thumb_intermediate' for right_hand_thumb_intermediate."""
    return re.sub(r'^(?:left|right)_hand_(?:(index|middle|ring|pinky)_)?', lambda g: 'finger_' if g[1] else '', body)


def _coacd_pieces(job):
    import coacd
    vertices, faces, cap, threshold = job
    coacd.set_log_level('error')
    pieces = coacd.run_coacd(coacd.Mesh(vertices, faces), threshold=threshold, max_convex_hull=cap,
                             preprocess_mode='auto', resolution=2000, seed=0)
    return [(np.asarray(pv), np.asarray(pf)) for pv, pf in pieces]


def decompose_finger_collisions(text, model_dir, report):
    """Replace the shell collision hulls of each FINGER_BODY_PIECES link (not its pad and tip) by CoACD pieces of the
    link's merged shells, in the link frame; idempotent."""
    files = dict(re.findall(r'<mesh name="(inspire_(?:left|right)_[a-z0-9_]+)" file="([^"]+)"', text))
    collision_dir = model_dir / MESH_SUBDIR / 'meshes' / 'collision'
    collision_dir.mkdir(parents=True, exist_ok=True)
    lines, stack, members = text.split('\n'), [], {}
    for i, line in enumerate(lines):
        opened = re.match(r'\s*<body name="([^"]+)"', line)
        if opened:
            stack.append(opened[1])
        elif line.strip() == '</body>':
            stack.pop()
        elif stack and FINGER_BODY_PIECES.get(finger_body_kind(stack[-1])):
            geom = FINGER_COLLISION_GEOM.match(line)
            if geom and not geom['mesh'].endswith(FINGER_HULL_KEEP) and '_collision_' not in geom['mesh']:
                members.setdefault(stack[-1], []).append((i, geom))
    jobs = {}
    for body, geoms in members.items():
        verts, faces, offset = [], [], 0
        for _, geom in geoms:
            tri = read_stl((MODEL_DIR / 'meshes' / files[geom['mesh']]).resolve())
            v, inverse = np.unique(tri.reshape(-1, 3).round(7), axis=0, return_inverse=True)
            w, x, y, z = np.fromstring(geom['quat'], sep=' ')
            verts.append(v @ Rotation.from_quat([x, y, z, w]).as_matrix().T + np.fromstring(geom['pos'], sep=' '))
            faces.append(inverse.reshape(-1, 3) + offset)
            offset += len(v)
        jobs[body] = (np.vstack(verts), np.vstack(faces), *FINGER_BODY_PIECES[finger_body_kind(body)])
    # the links are independent: one CoACD process each (deterministic, seed 0)
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(min(len(jobs), 12), mp_context=multiprocessing.get_context('fork')) as pool:
        results = dict(zip(jobs, pool.map(_coacd_pieces, jobs.values()))) if jobs else {}
    assets, replace = [], {}
    for body, geoms in members.items():
        report[body] = dict(shells=[g['mesh'] for _, g in geoms])
        pieces = inset_pieces(body, results[body], jobs[body][0], report[body])
        valid = [(k, pv, pf) for k, (pv, pf) in enumerate(pieces) if enclosed_volume(pv, pf) >= 1e-10]
        report[body].update(pieces=len(pieces), kept=len(valid))
        stem = body.replace('_hand_', '_')
        new = []
        for k, pv, pf in valid:
            write_stl(collision_dir / f'{stem}_collision_{k}.STL', np.asarray(pv), np.asarray(pf))
            assets.append(f'    <mesh name="inspire_{stem}_collision_{k}" file="../{MESH_SUBDIR}/meshes/collision/'
                          f'{stem}_collision_{k}.STL" inertia="shell" />')
            new.append(f'{geoms[0][1]["pad"]}<geom type="mesh" density="0" rgba="{geoms[0][1]["rgba"]}" '
                       f'mesh="inspire_{stem}_collision_{k}" />')
        replace[geoms[0][0]] = '\n'.join(new)
        for i, _ in geoms[1:]:
            replace[i] = None
    out = [replace.get(i, line) for i, line in enumerate(lines)]
    text = '\n'.join(line for line in out if line is not None)
    return text.replace('  </asset>', '\n'.join(assets) + '\n  </asset>', 1) if assets else text


def inset_existing_pieces(target, model_dir):
    """inset_pieces on the INSET_FINGERS links of an already decomposed MJCF: each link's CoACD piece STLs against its
    shells (the link's non-pad, non-tip visual meshes, the decomposition's input); the STLs are rewritten in place."""
    m = mujoco.MjModel.from_xml_path(str(target))
    text = target.read_text()
    files = dict(re.findall(r'<mesh name="(inspire_(?:left|right)_[a-z0-9_]+)" file="([^"]+)"', text))
    meshdir = target.parent / (re.search(r'<compiler[^>]*meshdir="([^"]*)"', text) or [None, ''])[1]
    report = {}
    for b in range(m.nbody):
        body = m.body(b).name
        if not FINGER_BODY_PIECES.get(finger_body_kind(body)) or not any(f'_{f}_' in body for f in INSET_FINGERS):
            continue
        shells, pieces = [], []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] != b or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                continue
            name = m.mesh(m.geom_dataid[g]).name
            if '_collision_' in name:
                tri = read_stl((meshdir / files[name]).resolve())
                v, inverse = np.unique(tri.reshape(-1, 3).astype(np.float64).round(9), axis=0, return_inverse=True)
                pieces.append((name, v, inverse.reshape(-1, 3)))
            elif not (m.geom_contype[g] or m.geom_conaffinity[g]) and not name.endswith(FINGER_HULL_KEEP):
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, m.geom_quat[g])
                shells.append(m.geom_pos[g] + v @ R.reshape(3, 3).T)
        report[body] = {}
        new = inset_pieces(body, [(v, f) for _, v, f in pieces], np.vstack(shells), report[body])
        if not report[body].get('inset_mm'):
            continue  # already inside: leave the files untouched
        for (name, _, _), (v, f) in zip(pieces, new):
            write_stl((meshdir / files[name]).resolve(), np.asarray(v), np.asarray(f))
    return report


def apply_rev_1_0_motors(text):
    """Per-joint SONIC/rev_1_0 rotor armature and torque limits for the 29 body joints.

    Replaces the template's uniform armature 0.01; damping and frictionloss stay as delivered (no real-robot
    calibration). Hip roll and hip pitch use the N7520-22.5 limit (139 N m) on the joint and its motor."""
    for side in ('left_', 'right_', ''):
        for key, (armature, limit) in REV_1_0_MOTORS.items():
            name = f'{side}{key}_joint'
            if (side == '') != key.startswith('waist'):
                continue
            pattern = f'<joint name="{name}"'
            if text.count(pattern) != 1:
                raise ValueError(f'Expected one joint {name}')
            start = text.index(pattern)
            end = text.index('>', start)
            if text[end - 1] == '/':
                end -= 1  # self-closing element: insert before '/>'
            element = text[start:end].rstrip()
            element = re.sub(r'\s+armature="[^"]*"', '', element)
            element = re.sub(r'actuatorfrcrange="[^"]*"', f'actuatorfrcrange="-{limit} {limit}"', element)
            text = text[:start] + element + f' armature="{armature:.9g}" ' + text[end:]
            motor = re.search(f'<motor name="[^"]*" joint="{name}" ctrlrange="[^"]*"', text)
            if motor is None:
                raise ValueError(f'No motor for {name}')
            text = text.replace(motor.group(0), re.sub(r'ctrlrange="[^"]*"', f'ctrlrange="-{limit} {limit}"', motor.group(0)))
    return text


HAND_INERTIAL = re.compile(r'(<body name="(left|right)_hand_(\w+)"[^>]*>\s*)<inertial pos="([^"]+)" mass="([^"]+)" fullinertia="([^"]+)" />')


def symmetric_hand_masses(text):
    """Left hand bodies get the right hand's vendor masses; each keeps its own centre of mass and inertia shape.

    The two vendor URDFs disagree although the hands are mirror images of one mass: every left
    link of RH56DFX_L_with_Wrist.urdf weighs 0.4 of its right counterpart (inertias likewise, centres of mass
    mirrored), 0.244 kg per hand against 0.601 kg; the RH56DFX datasheet gives about 540 g. The left file's
    geometry is kept and its mass and inertia scaled per body to the right file's mass (inertia scales with mass
    for the same geometry). Returns the text and the per-body scale factors."""
    found = {(m.group(2), m.group(3)): m for m in HAND_INERTIAL.finditer(text)}
    factors = {}
    for (side, part), match in found.items():
        if side != 'left':
            continue
        right = found.get(('right', part))
        if right is None:
            raise ValueError(f'No right counterpart for left_hand_{part}')
        scale = float(right.group(5)) / float(match.group(5))
        factors[part] = scale
    def replace(match):
        if match.group(2) != 'left':
            return match.group(0)
        scale = factors[match.group(3)]
        inertia = np.fromstring(match.group(6), sep=' ') * scale
        return (f'{match.group(1)}<inertial pos="{match.group(4)}" mass="{float(match.group(5)) * scale:.9g}" '
                f'fullinertia="{fmt(inertia)}" />')
    return HAND_INERTIAL.sub(replace, text), factors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('vendor_dir', type=Path, nargs='?')
    parser.add_argument('--inspire-dfx-motors-only', action='store_true',
                        help='Apply INSPIRE_DFX_MOTORS and the stiff hand constraints to the existing TARGET and refresh '
                             'the reach profile fingerprints')
    parser.add_argument('--finger-collision-only', action='store_true',
                        help='Decompose the existing TARGET\'s finger and thumb shell collisions with CoACD and refresh the '
                             'reach profile fingerprints')
    parser.add_argument('--finger-inset-only', action='store_true',
                        help='Erode the existing TARGET\'s INSET_FINGERS collision pieces in place (inset_pieces)')
    parser.add_argument('--rev-1-0-body-only', action='store_true',
                        help='Apply the rev_1_0 waist/torso and motors to the existing TARGET and refresh the reach profile')
    parser.add_argument('--symmetric-hand-masses-only', action='store_true',
                        help='Give the existing TARGET\'s left hand the right hand\'s vendor masses (symmetric_hand_masses)')
    parser.add_argument('--symmetric-output', type=Path, default=TARGET,
                        help='where --symmetric-hand-masses-only writes (default TARGET; a scratch path for a trial)')
    parser.add_argument('--coacd-threshold', type=float, default=.02)
    parser.add_argument('--max-convex-hulls', type=int, default=16)
    parser.add_argument('--output-model-dir', type=Path, default=MODEL_DIR,
                        help='model directory; use a separate debug output for trials')
    args = parser.parse_args()
    if args.inspire_dfx_motors_only:
        TARGET.write_text(apply_inspire_hand_constraints(apply_inspire_dfx_motors(TARGET.read_text())))
        print('INSPIRE DFX motor limits and hand constraints applied to', TARGET, '; reach profile refreshed, wrist_to_reference_m =',
              refresh_reach_profile())
        return
    if args.finger_collision_only:
        pieces = {}
        TARGET.write_text(decompose_finger_collisions(TARGET.read_text(), MODEL_DIR, pieces))
        print(json.dumps(pieces), '\nfinger collisions decomposed in', TARGET, '; reach profile refreshed, '
              'wrist_to_reference_m =', refresh_reach_profile())
        return
    if args.finger_inset_only:
        print(json.dumps(inset_existing_pieces(TARGET, MODEL_DIR), indent=1), '\nreach profile refreshed, '
              'wrist_to_reference_m =', refresh_reach_profile())
        return
    if args.rev_1_0_body_only:
        TARGET.write_text(apply_rev_1_0_motors(apply_rev_1_0_body(TARGET.read_text())))
        print('rev_1_0 body applied to', TARGET, '; reach profile refreshed, wrist_to_reference_m =',
              refresh_reach_profile())
        return
    if args.symmetric_hand_masses_only:
        text, factors = symmetric_hand_masses(TARGET.read_text())
        args.symmetric_output.write_text(text)
        print('left hand masses scaled to the right hand\'s:', json.dumps({k: round(v, 4) for k, v in factors.items()}),
              '->', args.symmetric_output)
        if args.symmetric_output.resolve() == TARGET.resolve():
            print('reach profile refreshed, wrist_to_reference_m =', refresh_reach_profile())
        return
    if args.vendor_dir is None:
        parser.error('vendor_dir is required unless --rev-1-0-body-only')
    if args.max_convex_hulls < 1:
        parser.error('--max-convex-hulls must be positive')
    model_dir = args.output_model_dir.resolve()
    model_dir.mkdir(parents=True, exist_ok=True)
    target = model_dir / TARGET.name
    if model_dir != MODEL_DIR and not (model_dir / 'meshes').exists():
        (model_dir / 'meshes').symlink_to(MODEL_DIR / 'meshes', target_is_directory=True)
    import coacd
    coacd.set_log_level('error')
    source_model = mujoco.MjModel.from_xml_path(str(SOURCE))
    mesh_dir = model_dir / MESH_SUBDIR / 'meshes'
    (mesh_dir / 'collision').mkdir(parents=True, exist_ok=True)
    text = SOURCE.read_text()
    assets, equalities, report = [], [], {'source_mjcf_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
    for side, tag in (('left', 'L'), ('right', 'R')):
        package = args.vendor_dir / f'RH56DFX_{tag}_with_Wrist'
        root = ET.parse(package / 'urdf' / f'RH56DFX_{tag}_with_Wrist.urdf').getroot()
        links = {l.get('name'): l for l in root.iter('link')}
        parent_joint = {j.find('child').get('link'): j for j in root.iter('joint')}

        def rel(child, ancestor):
            """Fixed-pose transform of `child` in `ancestor` frame at zero joint angles."""
            T = np.eye(4)
            while child != ancestor:
                j = parent_joint[child]
                T = origin_matrix(j.find('origin')) @ T
                child = j.find('parent').get('link')
            return T

        # mount: vendor hand-base frame expressed in the delivered MJCF hand-base frame
        base_link = f'{tag.lower()}_hand_base'
        vis = links[base_link].find('visual')
        raw = read_stl(package / 'meshes' / Path(vis.find('geometry/mesh').get('filename')).name)
        raw = raw @ origin_matrix(vis.find('origin'))[:3, :3].T + origin_matrix(vis.find('origin'))[:3, 3]
        aligned = np.load(BUNDLE / f'inspire_official_{side}.npz')[f'{side}_hand_base_link::{base_link}'].reshape(-1, 3)
        vendor_in_old_base = kabsch(raw.reshape(-1, 3), aligned)
        old = source_model.body(f'{side}_hand_base_link')
        old_pose = np.eye(4)
        old_pose[:3, :3] = Rotation.from_quat([*old.quat[1:], old.quat[0]]).as_matrix()
        old_pose[:3, 3] = old.pos
        mount = old_pose @ vendor_in_old_base  # new hand-base body pose in the wrist_yaw_link frame

        def mesh_asset(link):
            name = f'inspire_{link}'
            src = package / 'meshes' / Path(links[link].find('visual/geometry/mesh').get('filename')).name
            shutil.copyfile(src, mesh_dir / src.name)
            # body inertials come from the vendor; shell inertia only avoids volume checks on thin parts
            assets.append(f'    <mesh name="{name}" file="../{MESH_SUBDIR}/meshes/{src.name}" inertia="shell" />')
            return name

        bodies = {}
        for body, moving, fixed, joint, parent in structure(side):
            geoms, inertia_parts = [], []
            for link in [moving] + fixed:
                T = rel(link, moving)
                v = links[link].find('visual')
                Tv = T @ origin_matrix(v.find('origin'))
                rgba = v.find('material/color').get('rgba')
                name = mesh_asset(link)
                pose = f'pos="{fmt(Tv[:3, 3])}" quat="{fmt(quat_wxyz(Tv[:3, :3]))}"'
                geoms.append(f'<geom type="mesh" contype="0" conaffinity="0" group="1" density="0" rgba="{rgba}" mesh="{name}" {pose} />')
                if link != base_link:
                    geoms.append(f'<geom type="mesh" density="0" rgba="{rgba}" mesh="{name}" {pose} />')
                inertial = links[link].find('inertial')
                Ti = T @ origin_matrix(inertial.find('origin'))
                m = float(inertial.find('mass').get('value'))
                a = {k: float(inertial.find('inertia').get(k)) for k in ('ixx', 'ixy', 'ixz', 'iyy', 'iyz', 'izz')}
                I = np.array([[a['ixx'], a['ixy'], a['ixz']], [a['ixy'], a['iyy'], a['iyz']], [a['ixz'], a['iyz'], a['izz']]])
                inertia_parts.append((m, Ti[:3, 3], Ti[:3, :3] @ I @ Ti[:3, :3].T))
            if body.endswith('hand_base_link'):
                # Standard RH56DFX wrist cylinder (no 2-DoF wrist module) that mounts on the G1 wrist: taken from the
                # delivered Unitree hand-base mesh (part above the palm block), moved into the vendor hand frame.
                old_tri = read_stl(MODEL_DIR / 'inspire_hand/meshes' / f'{tag}_hand_base_link.STL').reshape(-1, 3, 3)
                keep = (old_tri[:, :, 1] >= -.0522).all(1)
                cyl = old_tri[keep].reshape(-1, 3)
                inv = np.linalg.inv(vendor_in_old_base)
                cyl = (cyl @ inv[:3, :3].T + inv[:3, 3]).reshape(-1, 3, 3)
                verts, index = np.unique(cyl.reshape(-1, 3).round(7), axis=0, return_inverse=True)
                fname = f'{tag}_wrist_cylinder_from_unitree.STL'
                write_stl(mesh_dir / fname, verts, index.reshape(-1, 3))
                assets.append(f'    <mesh name="inspire_{tag.lower()}_wrist_cylinder" file="../{MESH_SUBDIR}/meshes/{fname}" inertia="shell" />')
                geoms.append(f'<geom type="mesh" contype="0" conaffinity="0" group="1" density="0" rgba="1 1 1 1" mesh="inspire_{tag.lower()}_wrist_cylinder" />')
                geoms.append(f'<geom type="mesh" density="0" rgba="1 1 1 1" mesh="inspire_{tag.lower()}_wrist_cylinder" />')
                report[f'{side}_wrist_cylinder_faces'] = int(keep.sum())
            if body.endswith('hand_base_link'):  # concave palm: convex pieces instead of one hull
                tri = read_stl(package / 'meshes' / Path(links[base_link].find('visual/geometry/mesh').get('filename')).name)
                Tv = origin_matrix(links[base_link].find('visual/origin'))
                verts, inverse = np.unique((tri @ Tv[:3, :3].T + Tv[:3, 3]).reshape(-1, 3).round(7), axis=0, return_inverse=True)
                pieces = coacd.run_coacd(coacd.Mesh(verts, inverse.reshape(-1, 3)), threshold=args.coacd_threshold,
                                         max_convex_hull=args.max_convex_hulls,
                                         preprocess_mode='auto', resolution=2000, seed=0)
                rgba = links[base_link].find('visual/material/color').get('rgba')
                valid_pieces = [(i, pv, pf) for i, (pv, pf) in enumerate(pieces)
                                if enclosed_volume(pv, pf) >= 1e-8]
                report[f'{side}_hand_base_degenerate_pieces_dropped'] = len(pieces) - len(valid_pieces)
                for i, pv, pf in valid_pieces:
                    fname = f'{base_link}_collision_{i}.STL'
                    write_stl(mesh_dir / 'collision' / fname, np.asarray(pv), np.asarray(pf))
                    assets.append(f'    <mesh name="inspire_{base_link}_collision_{i}" file="../{MESH_SUBDIR}/meshes/collision/{fname}" inertia="shell" />')
                    geoms.append(f'<geom type="mesh" density="0" rgba="{rgba}" mesh="inspire_{base_link}_collision_{i}" />')
                report[f'{side}_hand_base_collision_pieces'] = len(valid_pieces)
            mass, com, I = combine_inertia(inertia_parts)
            full = [I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]]
            body_lines = [f'<inertial pos="{fmt(com)}" mass="{mass:.9g}" fullinertia="{fmt(full)}" />']
            if joint:
                j = parent_joint[moving]
                axis = np.fromstring(j.find('axis').get('xyz'), sep=' ')
                lim = j.find('limit')
                lo, hi = float(lim.get('lower')), float(lim.get('upper'))
                mimic = j.find('mimic')
                if mimic is not None:  # vendor ranges of mimic joints follow the driver
                    driver = mimic.get('joint')
                    multiplier = float(mimic.get('multiplier', 1))
                    driver_mj = {'thumb_2': f'{side}_hand_thumb_pitch_joint', 'thumb_3': f'{side}_hand_thumb_intermediate_joint'}
                    key = driver.replace(f'{side}_', '').replace('_joint', '')
                    if key in driver_mj:
                        driver_name = driver_mj[key]
                    else:
                        finger = next(mj for mj, vd in FINGERS if key == f'{vd}_1')
                        driver_name = f'{side}_hand_{finger}_joint'
                    equalities.append((joint, driver_name, multiplier))
                body_lines.append(f'<joint name="{joint}" pos="0 0 0" axis="{fmt(axis)}" range="{lo:.9g} {hi:.9g}" class="finger_motor" />')
                pose = rel(moving, parent_joint[moving].find('parent').get('link'))
                parent_moving = next(r[1] for r in structure(side) if r[0] == parent)
                pose = rel(parent_joint[moving].find('parent').get('link'), parent_moving) @ pose
            else:
                pose = mount
            bodies[body] = dict(parent=parent, pose=pose, lines=body_lines + geoms)

        def emit(body, indent):
            b = bodies[body]
            pad = ' ' * indent
            out = [f'{pad}<body name="{body}" pos="{fmt(b["pose"][:3, 3])}" quat="{fmt(quat_wxyz(b["pose"][:3, :3]))}">']
            out += [f'{pad}  {line}' for line in b['lines']]
            for child in [k for k, v in bodies.items() if v['parent'] == body]:
                out += emit(child, indent + 2)
            out.append(f'{pad}</body>')
            return out

        start = text.index(f'<body name="{side}_hand_base_link"')
        line_start = text.rindex('\n', 0, start) + 1
        indent = start - line_start
        depth, i = 0, start
        for match in re.finditer(r'<body\b|</body>', text[start:]):
            depth += 1 if match.group() == '<body' else -1
            if depth == 0:
                end = start + match.end()
                break
        replacement = '\n'.join(emit(f'{side}_hand_base_link', indent)).lstrip()
        text = text[:start] + f'<!-- {side} Inspire RH56DFX hand from the vendor URDF (evaluation/runners/inspire_official_mjcf.py) -->\n' + ' ' * indent + replacement + text[end:]

    # equality: driver -> follower, with vendor multipliers composed onto the actuated driver
    composed = {}
    for follower, driver, k in equalities:
        composed[follower] = (driver, k)
    def resolve(name):
        if name not in composed:
            return name, 1.
        d, k = composed[name]
        root_driver, k2 = resolve(d)
        return root_driver, k * k2
    eq_lines = '\n'.join(f'    <joint joint1="{f}" joint2="{resolve(f)[0]}" polycoef="0 {resolve(f)[1]:.9g} 0 0 0"/>' for f in composed)
    text = re.sub(r'<equality>.*?</equality>', f'<equality>\n    <!-- vendor URDF mimic multipliers -->\n{eq_lines}\n  </equality>', text, flags=re.S)
    # The thumb root is a mated hinge: vendor geometry keeps 0.1-0.4 mm to the palm over the whole range, so
    # convex-piece overlaps there are assembly clearance, not contact. Joint limits bound that motion.
    excludes = '\n'.join(f'    <exclude body1="{s}_hand_base_link" body2="{s}_hand_thumb_proximal" />' for s in ('left', 'right'))
    text = text.replace('  </equality>', f'  </equality>\n  <contact>\n    <!-- vendor-mated thumb hinge (inspire_official_mjcf.py) -->\n{excludes}\n  </contact>', 1)
    text = text.replace('  </asset>', '\n'.join(dict.fromkeys(assets)) + '\n  </asset>', 1)
    # Unitree template finger joints (armature 0.01, frictionloss 0.1) close a finger about twice as slowly
    # as the real RH56DFX; these values fit real step responses (debug/reports/inspire_real_alignment_2026-10-15.md).
    if FINGER_DEFAULT_TEMPLATE not in text:
        raise ValueError('Unitree finger_motor default changed; refit the hand joint dynamics')
    text = text.replace(FINGER_DEFAULT_TEMPLATE, FINGER_DEFAULT_FITTED, 1)
    text = apply_inspire_hand_constraints(apply_inspire_dfx_motors(apply_rev_1_0_motors(apply_rev_1_0_body(text))))  # SONIC v1.1 body, Unitree motors
    text, report['left_hand_mass_scale_to_right'] = symmetric_hand_masses(text)
    report['finger_collision_pieces'] = {}
    text = decompose_finger_collisions(text, model_dir, report['finger_collision_pieces'])
    target.write_text(text)
    shutil.copyfile(BUNDLE / 'LICENSE', model_dir / MESH_SUBDIR / 'LICENSE')
    model = mujoco.MjModel.from_xml_path(str(target))
    report.update(target=str(target.relative_to(REPO)), coacd_threshold=args.coacd_threshold,
                  max_convex_hulls=args.max_convex_hulls,
                  nbody=model.nbody, njnt=model.njnt, nu=model.nu, neq=model.neq,
                  ranges={model.joint(j).name: [round(float(x), 6) for x in model.jnt_range[j]]
                          for j in range(model.njnt) if '_hand_' in model.joint(j).name},
                  equalities=[(f, *resolve(f)) for f in composed])
    (model_dir / MESH_SUBDIR / 'build_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({k: report[k] for k in ('nbody', 'njnt', 'nu', 'neq')}), target)
    print('reach profile refreshed, wrist_to_reference_m =', refresh_reach_profile())


if __name__ == '__main__':
    main()
