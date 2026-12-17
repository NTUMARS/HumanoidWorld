"""Measured H2/Sharpa adaptation of the G1 bottle-grasp sequence.

This prototype shares G1's pose-error/DLS and smooth joint-stream mathematics,
but resolves the H2 arm and 44 Sharpa coordinates by their registered names.
Only an independent MuJoCo kinematics buffer is written. The native SONIC
controller remains the sole body-effort owner; this module never steps physics.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import time
import xml.etree.ElementTree as ET

import numpy as np
from scipy.optimize import least_squares, linprog
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from humanoid_newton.expert.grasp import HOLD_S, object_geometry
from humanoid_newton.expert.grasp_pose import quat_xyzw_to_rotation
from humanoid_newton.expert.locomotion import CALM_S, STILL_SPEED_MPS
from humanoid_newton.expert.reach import ARM_ACCEL, ARM_OMEGA, ARM_SPEED, collision_shapes, dls_step, pose_error
from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file


def _suffix(label):
    return str(label).rsplit('/', 1)[-1]


def _unit(vector):
    vector = np.asarray(vector, float)
    norm = np.linalg.norm(vector)
    if norm < 1.e-10:
        raise ValueError('A grasp direction is undefined')
    return vector / norm


class SourceFrames:
    """Read-only FK of source hand/fixed frames; no generated robot model."""

    def __init__(self, source):
        root = ET.parse(source).getroot()
        self.directory = Path(source).parent
        self.collision_meshes = {}
        for link in root.findall('link'):
            collision = link.find('collision')
            mesh = None if collision is None else collision.find('geometry/mesh')
            if mesh is not None:
                self.collision_meshes[link.get('name')] = self.directory / mesh.get('filename')
        self.joints = {}
        self.limits = {}
        for joint in root.findall('joint'):
            origin = joint.find('origin')
            transform = np.eye(4)
            if origin is not None:
                transform[:3, 3] = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                transform[:3, :3] = Rotation.from_euler(
                    'xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            axis = joint.find('axis')
            name = joint.get('name')
            self.joints[joint.find('child').get('link')] = dict(
                parent=joint.find('parent').get('link'), name=name, type=joint.get('type'),
                transform=transform,
                axis=np.fromstring(axis.get('xyz'), sep=' ') if axis is not None else np.zeros(3))
            limit = joint.find('limit')
            if limit is not None:
                self.limits[name] = tuple(float(limit.get(key)) for key in ('lower', 'upper'))

    def relative(self, link, ancestor, angles=None):
        angles = angles or {}
        if link == ancestor:
            return np.eye(4)
        joint = self.joints[link]
        motion = np.eye(4)
        angle = float(angles.get(joint['name'], 0.))
        if joint['type'] == 'revolute' and angle:
            motion[:3, :3] = Rotation.from_rotvec(joint['axis'] * angle).as_matrix()
        return self.relative(joint['parent'], ancestor, angles) @ joint['transform'] @ motion

    def surviving_frame(self, link, names):
        """Resolve fixed links removed by the existing URDF import."""
        transform = np.eye(4)
        while link not in names:
            joint = self.joints[link]
            if joint['type'] != 'fixed':
                raise ValueError(f'An articulated source frame was lost: {link}')
            transform = joint['transform'] @ transform
            link = joint['parent']
        return link, transform


@dataclass
class SharpaWindow:
    side: str
    source: SourceFrames
    preshape: dict
    closed: dict
    centre: np.ndarray
    radius: float

    def polygon(self, angles):
        palm = f'{self.side}_hand_C_MC'
        frames = [self.source.relative(f'{self.side}_{name}', palm, angles)
                  for name in ('thumb_CMC_VL', 'thumb_fingertip', 'index_fingertip', 'index_MCP_VL')]
        return np.array([frame[[0, 2], 3] for frame in frames])

    def contains(self, centre, radius, angles):
        """Circle-in-window evidence from measured thumb/index frames, not wrist error."""
        points = self.polygon(angles)
        hull = ConvexHull(points)
        distances = -(hull.equations[:, :2] @ np.asarray(centre)[[0, 2]] + hull.equations[:, 2])
        clearance = float(distances.min() - radius)
        return clearance >= 0., clearance


def sharpa_window(source, side='right', object_radius_m=.032, centre_offset_m=None):
    """Choose a source-limit-valid open opposition and a geometry-derived curl.

    Sharpa's thumb CMC FE opens the opposing side of its thumb/index window.
    The two-dimensional window is in the palm X/Z plane; its Y axis is the
    bottle axis. Physical contacts are separately required before a lift.
    """
    palm = f'{side}_hand_C_MC'
    best = None
    fe_name, aa_name = f'{side}_thumb_CMC_FE', f'{side}_thumb_CMC_AA'
    fe_limits, aa_limits = source.limits[fe_name], source.limits[aa_name]
    for fe in np.linspace(max(0., fe_limits[0]), fe_limits[1], 9):
        for aa in np.linspace(aa_limits[0], min(.3, aa_limits[1]), 5):
            q = {fe_name: float(fe), aa_name: float(aa)}
            dummy = SharpaWindow(side, source, q, {}, np.zeros(3), 0.)
            try:
                hull = ConvexHull(dummy.polygon(q))
            except Exception:
                continue
            # Largest circle enclosed by the open thumb/index skeleton.
            a = np.column_stack((hull.equations[:, :2], np.ones(len(hull.equations))))
            result = linprog([0., 0., -1.], A_ub=a, b_ub=-hull.equations[:, 2],
                             bounds=[(None, None), (None, None), (0., None)], method='highs')
            if result.success and (best is None or result.x[2] > best[0]):
                best = (float(result.x[2]), q, result.x[:2])
    if best is None:
        raise ValueError('The registered Sharpa source has no usable opposition window')
    radius, preshape, plane_centre = best
    centre = np.array([plane_centre[0], .02 if side == 'right' else -.02, plane_centre[1]])
    if centre_offset_m is not None:
        offset = np.asarray(centre_offset_m, float)
        if offset.shape != (3,) or not np.isfinite(offset).all():
            raise ValueError('Sharpa enclosure offset must be a finite source-palm three-vector')
        centre += offset
        probe = SharpaWindow(side, source, preshape, {}, centre, radius)
        if not probe.contains(centre, object_radius_m, preshape)[0]:
            raise ValueError('Requested enclosure centre does not admit the object in the source window')
    closed = dict(preshape)
    for digit in ('index', 'middle', 'ring', 'pinky'):
        for suffix, value in (('MCP_FE', 1.15), ('PIP', 1.35), ('DIP', .8)):
            name = f'{side}_{digit}_{suffix}'
            closed[name] = float(np.clip(value, *source.limits[name]))
    # The thumb target is solved on the original source kinematics, retaining
    # opposition while drawing its tip onto the far side of the bottle.
    # CMC opposition is established before approach and held throughout closure.
    # Only the distal flexion coordinates are optimized for the closing curl.
    thumb = [f'{side}_thumb_{suffix}' for suffix in ('MCP_FE', 'MCP_AA', 'IP')]
    x0 = np.array([.4, 0., .3])
    lower, upper = np.array([source.limits[name] for name in thumb]).T
    target = centre + [object_radius_m, 0., 0.]

    def residual(angles):
        q = dict(preshape, **dict(zip(thumb, angles)))
        tip = source.relative(f'{side}_thumb_fingertip', palm, q)[:3, 3]
        return np.r_[20. * (tip - target), .025 * (angles - x0)]

    result = least_squares(residual, x0, bounds=(lower, upper), max_nfev=60)
    closed.update(zip(thumb, map(float, result.x)))
    return SharpaWindow(side, source, preshape, closed, centre, radius)


class _SceneView:
    def __init__(self, sim):
        self.sim, self.model, self.labels = sim, sim.model, sim.body_labels

    def body_q(self):
        return self.sim.state.body_q.numpy()


class H2Manipulation:
    """50 Hz stepper: references only, measured hand sequence and evidence."""

    def __init__(self, sim, config, planner=None):
        import mujoco
        self.sim, self.mj, self.model = sim, mujoco, sim.solver.mj_model
        self.code_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        self.data = mujoco.MjData(self.model)
        self.config = config.get('manipulation', config)
        self.planner = planner
        self.planner_stage = None
        self.planner_events = []
        self.planner_velocity = None
        self.correction_stage = None
        self.staging_positions = None
        self.staging_screen = None
        self.staging_duration_s = None
        self.staging_adjacency = None
        self.staging_execution_started = None
        self.staging_calm_s = 0.
        self.preshape_start_angles = None
        self.preshape_screen = None
        self.preshape_execution_started = None
        self.preshape_calm_s = 0.
        self.orient_calm_s = 0.
        self.settle_calm_s = 0.
        self.last_thumb_tip = None
        self.side = self.config.get('hand', 'right')
        self.object = self.config.get('object', 'tea_bottle')
        self.source = SourceFrames(asset_file('robot:h2_sharpa', 'urdf'))
        self.body_names = list(sim.bound.source.body_names)
        self.hand_names = list(sim.bound.source.hand_names)
        # One source waist pitch coordinate gives the tall H2 the same natural
        # forward-lean option used by the G1 whole-body reaches. The other waist
        # coordinates and the other arm remain held; source limits still apply.
        self.arm_names = ['waist_pitch_joint', *[f'{self.side}_{name}_joint' for name in
                          ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                           'wrist_roll', 'wrist_pitch', 'wrist_yaw')]]
        self.arm_dds = np.array([self.body_names.index(name) for name in self.arm_names])
        native_joints = dict(zip(self.body_names, sim.bound.body_joint_indices))
        compiled = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                    str(sim.model.joint_label[int(native_joints[name])]).replace('/', '_')) for name in self.arm_names]
        if min(compiled) < 0:
            raise ValueError('The actual compiled H2 arm could not be mapped by name')
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in compiled], int)
        self.dof = np.array([self.model.jnt_dofadr[j] for j in compiled], int)
        self.limits = self.model.jnt_range[compiled].copy()
        names = {_suffix(label): index for index, label in enumerate(sim.body_labels)}
        palm_body, self.palm_offset = self.source.surviving_frame(f'{self.side}_hand_C_MC', names)
        self.palm_newton = names[palm_body]
        mjc_to_newton = np.asarray(sim.solver.mjc_body_to_newton.numpy()).reshape(-1)
        matches = np.flatnonzero(mjc_to_newton == self.palm_newton)
        if len(matches) != 1:
            raise ValueError('Compiled palm body mapping is ambiguous')
        self.palm_mj = int(matches[0])
        digits = ('thumb', 'index', 'middle', 'ring', 'pinky')
        self.grasp_hand_bodies = {self.palm_newton} | {
            index for index, label in enumerate(sim.body_labels)
            if any(f'{self.side}_{digit}_' in str(label) for digit in digits)}
        robot_joints = np.r_[sim.bound.body_joint_indices, sim.bound.hand_joint_indices]
        self.robot_q_source = np.r_[sim.bound.body_q_indices, sim.bound.hand_q_indices].astype(int)
        robot_mj_joints = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                             str(sim.model.joint_label[int(joint)]).replace('/', '_'))
                           for joint in robot_joints]
        self.robot_q_target = np.array([self.model.jnt_qposadr[joint] for joint in robot_mj_joints], int)
        self.robot_dof_target = np.array([self.model.jnt_dofadr[joint] for joint in robot_mj_joints], int)
        root_bodies = np.flatnonzero(mjc_to_newton == sim.root_body)
        roots = [j for j in range(self.model.njnt)
                 if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                 and self.model.jnt_bodyid[j] in root_bodies]
        if len(roots) != 1:
            raise ValueError('The robot free joint is ambiguous in the composed scene')
        self.root_q_target = int(self.model.jnt_qposadr[roots[0]])
        self.object_indices = sim.object_bodies[self.object]
        self.object_body = self.object_indices[0]
        self.hand_target = np.zeros(44)
        self.env = type('GeometryView', (), {'scene': _SceneView(sim)})()
        self.shapes = collision_shapes(sim.model)
        initial_geometry = object_geometry(self.env, self.object, self.shapes)
        rows = np.flatnonzero(self.shapes.body == self.object_body)
        signs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], float)
        body_pose = sim.state.body_q.numpy()[self.object_body]
        body_r = quat_xyzw_to_rotation(body_pose[3:7])
        grasp_world = initial_geometry['base'] + initial_geometry['axis'] * float(self.config.get('grasp_height_m', .11))
        grasp_local = body_r.T @ (grasp_world-body_pose[:3])
        section_rows, section_points = [], []
        for row in rows:
            corners = (signs*self.shapes.half[row]) @ quat_xyzw_to_rotation(
                self.shapes.quat_xyzw[row]).T + self.shapes.center[row]
            if corners[:, 2].min() <= grasp_local[2] <= corners[:, 2].max():
                section_rows.append(int(row))
                section_points.append(corners)
        if not section_rows:
            raise ValueError('The measured grasp height intersects no object collision component')
        self.radius = float(max(min(self.shapes.half[row, :2]) for row in section_rows))
        self.barrel_points = np.vstack(section_points)
        self.section_labels = [self.shapes.labels[row] for row in section_rows]
        self.window = sharpa_window(self.source, self.side, self.radius,
                                   self.config.get('enclosure_offset_palm_m'))
        import trimesh
        self.pad_points = {}
        for digit in ('thumb', 'index', 'middle', 'ring', 'pinky'):
            name = f'{self.side}_{digit}_elastomer'
            self.pad_points[digit] = np.asarray(trimesh.load_mesh(
                self.source.collision_meshes[name], process=False).vertices, float)
        import yaml
        layout_reference = config.get('layout_reference', 'configs/tasks/example_pick_bottle.yaml')
        self.lift_min_m = float(yaml.safe_load((REPO_ROOT / layout_reference).read_text())['success']['lift_min_m'])
        self.stage = 'waiting'
        self.events, self.history = [], []
        self.done = self.failed = self.success = False
        self.docked = False
        self.reason = None
        self.qref = self.velocity = self.x = None
        self.started = self.phase_started = self.last_time = None
        self.last_palm = None
        self.dock_calm_s = 0.
        self.max_update_ms = 0.
        self.hold_started = None
        self.hold_samples = []
        self.hold_relative_pose = None
        self.last_evidence = {}
        self._jp = np.zeros((3, self.model.nv))
        self._jr = np.zeros((3, self.model.nv))

    def _sync(self):
        # Independent kinematics data: never modify the live solver's qpos.
        self.data.qpos[:] = self.sim.solver.mj_data.qpos
        q = self.sim.state.joint_q.numpy()
        self.data.qpos[self.robot_q_target] = q[self.robot_q_source]
        root = q[self.sim.root_q:self.sim.root_q + 7]
        self.data.qpos[self.root_q_target:self.root_q_target + 7] = np.r_[root[:3], root[6], root[3:6]]
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)

    def body_gravity_torque(self):
        """Static gravity torque on the 31 DDS body joints at the measured pose; contacts excluded."""
        self._sync()
        self.data.qvel[:] = 0.
        bias = np.zeros(self.model.nv)
        self.mj.mj_rne(self.model, self.data, 0, bias)
        return bias[self.robot_dof_target[:len(self.body_names)]]

    def _palm(self):
        rotation = self.data.xmat[self.palm_mj].reshape(3, 3)
        position = self.data.xpos[self.palm_mj] + rotation @ self.palm_offset[:3, 3]
        return position.copy(), rotation @ self.palm_offset[:3, :3]

    def _transition(self, stage, **details):
        self.stage, self.phase_started = stage, self.sim.elapsed
        backend = ('screened_reference_departure' if stage == 'clear_open_hands' else
                   'screened_hand_reference' if stage == 'preshape_hand' else
                   'curobo' if self.planner is not None and stage in ('orient_hand', 'approach_object') else 'measured_dls')
        self.events.append(dict(stage=stage, time_s=self.sim.elapsed, backend=backend, **details))
        self.planner_stage = None
        self.planner_velocity = None
        if self.planner is not None and stage == 'settle_hand':
            # Continue from the actual measured arm after trajectory streaming.
            # Closing/retention permit intended grasp contact; the bounded lift
            # is measured IK until carried-object planning is implemented.
            q, _ = self.sim.bound.body_state(self.sim.state.joint_q.numpy(), self.sim.state.joint_qd.numpy())
            self.qref, self.x = q.copy(), q[self.arm_dds].copy()
            self.velocity = np.zeros(len(self.arm_dds))

    def _fail(self, reason):
        self.done, self.failed, self.reason = True, True, reason
        self._transition('failed', reason=reason)

    def _hand_angles(self):
        values = self.sim.bound.hand_state(self.sim.state.joint_q.numpy())
        return dict(zip(self.hand_names, map(float, values)))

    def _target_hand(self, angles):
        self.hand_target[:] = 0.
        for name, value in angles.items():
            self.hand_target[self.hand_names.index(name)] = value

    def _open_geometry(self, angles, side=None):
        """Measured finger extension admits the actual bottle diameter.

        Joint error remains diagnostic: INSPIRE's numerical opening tolerance
        is not treated as a calibration of the different Sharpa mechanism.
        """
        side = self.side if side is None else side
        palm, extensions = f'{side}_hand_C_MC', {}
        for digit in ('index', 'middle', 'ring', 'pinky'):
            root = f'{side}_{digit}_MCP_VL'
            tip = f'{side}_{digit}_fingertip'
            zero_root = self.source.relative(root, palm)[:3, 3]
            zero_tip = self.source.relative(tip, palm)[:3, 3]
            actual_root = self.source.relative(root, palm, angles)[:3, 3]
            actual_tip = self.source.relative(tip, palm, angles)[:3, 3]
            extensions[digit] = float((actual_tip-actual_root) @ _unit(zero_tip-zero_root))
        return all(value >= 2.*self.radius for value in extensions.values()), extensions

    def _enclosure(self, palm_p, palm_r, angles, object_pose):
        """3-D hand/body overlap and circle-in-window along the pad heights.

        The barrel is the largest measured collision-box component. Finger pad
        intervals come from the original Sharpa elastomer collision meshes at
        the measured joint positions, including fixed-frame transforms. Each
        participating pad must overlap the barrel along the palm's finger-span
        axis, and its overlap endpoints must see the tilted object axis inside
        the actual thumb/index window. This is enclosure evidence, not contact.
        """
        object_r = quat_xyzw_to_rotation(object_pose[3:7])
        points = (self.barrel_points @ object_r.T + object_pose[:3] - palm_p) @ palm_r
        interval = [float(points[:, 1].min()), float(points[:, 1].max())]
        centre = points.mean(0)
        axis = palm_r.T @ object_r[:, 2]
        axis_cosine = abs(float(axis[1]))
        if axis_cosine <= np.finfo(float).eps:
            return False, dict(axis_in_palm=axis.tolist(), reason='Object axis has no pad-height span')
        projected_radius = self.radius / axis_cosine
        overlaps, clearances, active = {}, [], []
        palm = f'{self.side}_hand_C_MC'
        for digit, vertices in self.pad_points.items():
            transform = self.source.relative(f'{self.side}_{digit}_elastomer', palm, angles)
            pad = vertices @ transform[:3, :3].T + transform[:3, 3]
            pad_interval = [float(pad[:, 1].min()), float(pad[:, 1].max())]
            low, high = max(interval[0], pad_interval[0]), min(interval[1], pad_interval[1])
            overlaps[digit] = dict(pad_interval_m=pad_interval, overlap_m=float(high-low))
            if low <= high:
                active.append(digit)
                for height in (low, high):
                    axis_point = centre + axis * ((height-centre[1])/axis[1])
                    _, clearance = self.window.contains(axis_point, projected_radius, angles)
                    clearances.append(clearance)
        finite = bool(np.isfinite(clearances).all())
        minimum = float(min(clearances)) if finite and clearances else None
        opposed_height = 'thumb' in active and any(digit != 'thumb' for digit in active)
        enclosed = opposed_height and finite and minimum is not None and minimum >= 0.
        return enclosed, dict(axis_in_palm=axis.tolist(),
                              axis_offset_rad=float(np.arccos(np.clip(axis_cosine, 0., 1.))),
                              section_interval_m=interval, section_components=self.section_labels,
                              pad_overlaps=overlaps, overlapping_digits=active,
                              projected_radius_m=projected_radius,
                              minimum_window_clearance_m=minimum)

    def _contacts(self, contacts=None):
        digits, rows = set(), []
        for row in self.sim.contacts() if contacts is None else contacts:
            a, b = int(row['body_a']), int(row['body_b'])
            if a in self.object_indices:
                hand = b
            elif b in self.object_indices:
                hand = a
            else:
                continue
            if hand < 0:
                continue
            label = str(self.sim.body_labels[hand])
            if f'{self.side}_' not in label:
                continue
            if float(row.get('dist_m', row.get('distance_m', 0.))) > 0.:
                continue
            digit = next((d for d in ('thumb', 'index', 'middle', 'ring', 'pinky')
                          if f'{self.side}_{d}_' in label), 'palm')
            digits.add(digit)
            rows.append(dict(digit=digit, body_label=label,
                             distance_m=float(row.get('dist_m', row.get('distance_m', 0.)))))
        return dict(thumb='thumb' in digits, fingers=sorted(digits & {'index', 'middle', 'ring', 'pinky'}),
                    palm='palm' in digits, rows=rows)

    def _support_contacts(self, contacts):
        """Actual object contacts outside its grasping hand, including world support.

        No separation-distance threshold is introduced: an intersecting contact
        or a positive applied normal force is support/touch evidence. Other
        robot parts, including the other hand, are not silently counted as the
        intended grasping hand.
        """
        rows = []
        for contact in contacts:
            a, b = int(contact['body_a']), int(contact['body_b'])
            if a in self.object_indices:
                other = b
            elif b in self.object_indices:
                other = a
            else:
                continue
            if other in self.object_indices or other in self.grasp_hand_bodies:
                continue
            distance = float(contact.get('dist_m', contact.get('distance_m', 0.)))
            force = contact.get('force_contact', ())
            normal_force = float(force[0]) if len(force) else 0.
            if distance > 0. and normal_force <= 0.:
                continue
            rows.append(dict(body=other, label='world' if other < 0 else str(self.sim.body_labels[other]),
                             distance_m=distance, applied_normal_force_n=normal_force))
        return rows

    def _record_hold(self, now, palm_p, palm_r, object_pose, contacts, support_contacts, raised):
        """Evidence at every 50 Hz update in the existing G1 HOLD_S window."""
        relative_p = palm_r.T @ (object_pose[:3]-palm_p)
        relative_r = palm_r.T @ quat_xyzw_to_rotation(object_pose[3:7])
        if self.hold_started is None:
            self.hold_started = now
            self.hold_relative_pose = (relative_p.copy(), relative_r.copy())
        reference_p, reference_r = self.hold_relative_pose
        opposed = bool(contacts['thumb'] and contacts['fingers'])
        row = dict(time_s=now, opposed=opposed, support_separated=not support_contacts,
                   support_contacts=support_contacts, object_raised_m=raised,
                   object_relative_palm_position_m=relative_p.tolist(),
                   relative_position_drift_m=float(np.linalg.norm(relative_p-reference_p)),
                   relative_rotation_drift_rad=float(np.linalg.norm(Rotation.from_matrix(
                       relative_r @ reference_r.T).as_rotvec())))
        row['valid'] = bool(opposed and not support_contacts and raised >= self.lift_min_m)
        self.hold_samples.append(row)
        return row

    def _dock_evidence(self, control, contacts):
        pose = self.sim.state.body_q.numpy()[self.sim.root_body]
        velocity = self.sim.state.body_qd.numpy()[self.sim.root_body, :3]
        up = quat_xyzw_to_rotation(pose[3:7])[:, 2]
        feet, nonfeet = [], []
        for contact in contacts:
            if float(contact.get('dist_m', 0.)) > 0.:
                continue
            a, b = int(contact['body_a']), int(contact['body_b'])
            # The registered background collider is world-static. Vertical
            # contact normals distinguish its floor from its walls.
            if min(a, b) != -1:
                continue
            normal = np.asarray(contact.get('normal_world', [0., 0., 1.]))
            if abs(normal[2]) < np.linalg.norm(normal[:2]):
                continue
            index = max(a, b)
            if index < 0:
                continue
            label = str(self.sim.body_labels[index])
            if not any(token in label for token in ('left_', 'right_', 'pelvis', 'torso', 'head')):
                continue
            row = dict(label=label, distance_m=float(contact['dist_m']))
            (feet if '_ankle_' in label or '_foot' in label else nonfeet).append(row)
        return dict(pelvis_position_m=pose[:3].tolist(), pelvis_quaternion_xyzw=pose[3:7].tolist(),
                    pelvis_up_cosine=float(up[2]), pelvis_speed_m_s=float(np.linalg.norm(velocity)),
                    foot_floor_contacts=feet, nonfoot_floor_contacts=nonfeet,
                    support_released=bool((control or {}).get('release', True)))

    def _begin(self, stage='dock'):
        self._sync()
        q, _ = self.sim.bound.body_state(self.sim.state.joint_q.numpy(), self.sim.state.joint_qd.numpy())
        self.qref, self.x, self.velocity = q.copy(), q[self.arm_dds].copy(), np.zeros(len(self.arm_dds))
        self.geometry = object_geometry(self.env, self.object, self.shapes)
        self.initial_object = self.sim.state.body_q.numpy()[self.object_body].copy()
        self.initial_base_z = float(self.geometry['base'][2])
        axis = _unit(self.geometry['axis'])
        if axis[2] < 0:
            axis = -axis
        object_r = quat_xyzw_to_rotation(self.initial_object[3:7])
        pelvis = self.sim.state.body_q.numpy()[self.sim.root_body, :3]
        toward = self.geometry['base'] - pelvis
        # Box face axes preserve the square bottle's measured width, as in G1's
        # face-aligned ranked grasp, rather than grasping its wider diagonal.
        candidates = [sign * object_r[:, i] for i in (0, 1) for sign in (-1., 1.)]
        self.approach = max(candidates, key=lambda a: float(a @ toward))
        self.approach = _unit(self.approach - axis * (self.approach @ axis))
        self.goal_r = np.column_stack((np.cross(axis, self.approach), axis, self.approach))
        # The tall H2 reaches a counter-height bottle with the hand angled
        # down, as a person does; a level hand is out of reach with waist and
        # wrist pitch at their limits (adaptive_04 IK_FAIL).
        tilt = float(self.config.get('approach_tilt_deg', 0.))
        if tilt:
            self.goal_r = self.goal_r @ Rotation.from_euler('x', tilt, degrees=True).as_matrix()
            self.approach = self.goal_r[:, 2]
        point = self.geometry['base'] + axis * float(self.config.get('grasp_height_m', .11))
        self.goal_p = point - self.goal_r @ self.window.centre
        self.pre_p = self.goal_p - float(self.config.get('pregrasp_back_m', .12)) * self.approach
        self.motion_start_p, self.motion_start_r = self._palm()
        self.started = self.sim.elapsed
        self.docked = stage in ('open_hand', 'clear_open_hands')
        self._transition(stage, object_radius_m=self.radius,
                         source_window_radius_m=self.window.radius,
                         grasp_point_world_m=point.tolist(), preshape=self.window.preshape)

    def _reach(self, position, rotation, dt):
        target = self.x.copy()
        # Two small DLS updates per 20 ms: no full forward/contact solve and no
        # long-running planner inside the realtime simulation loop.
        for _ in range(2):
            self.data.qpos[self.qadr] = target
            self.mj.mj_kinematics(self.model, self.data)
            self.mj.mj_comPos(self.model, self.data)
            p, r = self._palm()
            self.mj.mj_jac(self.model, self.data, self._jp, self._jr, p, self.palm_mj)
            jacobian = np.vstack((self._jp[:, self.dof], self._jr[:, self.dof]))
            step = dls_step(jacobian, pose_error(position, rotation, p, r), damping=.03)
            target = np.clip(target + step, self.limits[:, 0], self.limits[:, 1])
        # The same critically damped streaming filter as expert.reach.
        acceleration = np.clip(ARM_OMEGA**2 * (target - self.x) - 2. * ARM_OMEGA * self.velocity,
                               -ARM_ACCEL, ARM_ACCEL)
        self.velocity = np.clip(self.velocity + acceleration * dt, -ARM_SPEED, ARM_SPEED)
        self.x = np.clip(self.x + self.velocity * dt, self.limits[:, 0], self.limits[:, 1])
        self.qref[self.arm_dds] = self.x

    def _correct_after_plan(self, position, rotation, dt):
        """Hold a world palm target after a snapshot plan with the measured DLS stream.

        The plan assumes the pelvis stays where it was at the request; while the
        arms reached forward the policy moved it 4.4 cm back and turned it
        0.08 rad (arm_07), leaving the palm 6.9 cm / 0.11 rad off.
        """
        if self.correction_stage != self.stage:
            self.correction_stage = self.stage
            self.x, self.velocity = self.qref[self.arm_dds].copy(), np.zeros(len(self.arm_dds))
        self.planner_velocity = None
        self._reach(position, rotation, dt)

    def _planned_reach(self, position, rotation):
        """Plan once from measured state; execute named body references in sim time."""
        if self.planner_stage != self.stage:
            try:
                receipt = self.planner.plan(self, position, rotation, self.stage)
            except Exception as error:
                if getattr(error, 'fatal_planning_error', False):
                    raise
                self._fail(f'cuRobo {self.stage} failed: {error}')
                return False
            self.planner_stage = self.stage
            self.planner_events.append(dict(stage=self.stage, time_s=self.sim.elapsed, receipt=receipt))
        q, dq, done = self.planner.sample(self.sim.elapsed-self.phase_started)
        self.qref = np.asarray(q, float).copy()
        self.planner_velocity = np.asarray(dq, float).copy()
        return bool(done)

    def _adaptive_clearance_positions(self, body_q, intervals):
        """Propose a small arm motion from the actual signed-distance gradient.

        Only independent kinematics buffers are written. Every proposal still
        faces the same exact-geometry monotonic-departure check as configured
        staging, so a local gradient cannot authorize a colliding reference.
        """
        from h2_sharpa_planning import screen_compiled_path
        self._sync()
        data = self.mj.MjData(self.model)
        data.qpos[:] = self.data.qpos
        start = data.qpos.copy()
        initial_pairs = self.staging_screen['initial_contact_pairs']
        pairs = []
        for row in initial_pairs:
            pair = [self.mj.mj_name2id(self.model, self.mj.mjtObj.mjOBJ_GEOM, name)
                    for name in row['geom_names']]
            if min(pair) < 0:
                raise ValueError('An initial contact geom is absent from the compiled staging model')
            pairs.append(pair)
        active = [i for i, name in enumerate(self.body_names)
                  if any(joint in name for joint in ('shoulder_', 'elbow_', 'wrist_'))]
        if len(active) != 14:
            raise ValueError('Adaptive staging requires the original 14 named H2 arm coordinates')
        names = [self.body_names[i] for i in active]
        addresses = self.robot_q_target[:len(self.body_names)][active]
        gradient = np.zeros((len(pairs), len(active)))
        probe_rad = .001
        for column, address in enumerate(addresses):
            self.planner._check_stop()
            for sign in (-1., 1.):
                data.qpos[:] = start
                data.qpos[address] += sign*probe_rad
                self.mj.mj_forward(self.model, data)
                for row, (a, b) in enumerate(pairs):
                    gradient[row, column] += sign*float(self.mj.mj_geomDistance(
                        self.model, data, a, b, .1, None))/(2.*probe_rad)
        u = np.linspace(0., 1., intervals+1)
        smooth = u*u*(3.-2.*u)
        if not pairs:
            directions = [(0., np.zeros(len(active)))]
        else:
            direction = gradient.T @ np.linalg.pinv(gradient @ gradient.T) @ np.ones(len(pairs))
            magnitude = float(np.max(np.abs(direction)))
            if not np.isfinite(direction).all() or magnitude <= np.finfo(float).eps:
                raise ValueError('No arm direction can separate the measured initial contact geometry')
            direction /= magnitude
            directions = [(float(step), direction) for step in self.config['clearance_staging'].get(
                'adaptive_joint_steps_rad', [.15, .30, .45])]
        attempts = []
        for step, direction in directions:
            self.planner._check_stop()
            if not np.isfinite(step) or step < 0.:
                raise ValueError('Adaptive staging joint steps must be finite and nonnegative')
            target = body_q.copy()
            for index, name, value in zip(active, names, body_q[active]+step*direction):
                target[index] = np.clip(value, *self.source.limits[name])
            positions = body_q[None, :]+smooth[:, None]*(target-body_q)[None, :]
            response = dict(joint_names=self.body_names, positions=positions.tolist(),
                            interpolation_dt_s=self.staging_dt, duration_s=self.staging_duration_s)
            screen = screen_compiled_path(self, response, check_stop=self.planner._check_stop,
                                          allow_initial_contact_departure=True)
            attempts.append(dict(maximum_proposed_joint_step_rad=step, screen=screen))
            if screen['passed']:
                self.events.append(dict(stage='adaptive_clearance_staging', time_s=self.sim.elapsed,
                    notice='Configured staging did not fit the actual posture; using its checked contact-distance gradient',
                    active_joint_names=names, distance_gradient_m_per_rad=gradient.tolist(),
                    normalized_joint_direction=direction.tolist(), attempts=attempts,
                    source_limits_preserved=True, actual_initial_contacts=initial_pairs))
                return positions, screen
        self.events.append(dict(stage='adaptive_clearance_staging_rejected', time_s=self.sim.elapsed,
                                active_joint_names=names, attempts=attempts))
        raise ValueError('No adaptive arm proposal monotonically cleared the measured initial contacts')

    def _prepare_clearance_staging(self):
        """Screen a measured contact-departure posture before a strict arm plan.

        This handles an already-touching nominal hand/hip pose. The explicit
        departure screen permits only non-increasing original contacts and
        requires a clear endpoint; it never disables collision in physics.
        """
        from h2_sharpa_planning import compiled_source_adjacency, screen_compiled_path
        if self.planner is None:
            raise ValueError('Clearance staging requires the explicit planning pause')
        specification = self.config['clearance_staging']
        requested_duration = float(specification['duration_s'])
        if not np.isfinite(requested_duration) or requested_duration <= 0.:
            raise ValueError('Clearance staging duration must be finite and positive')
        with self.planner.pause('clear_open_hands'):
            self.planner._check_stop()
            q, _ = self.sim.bound.body_state(self.sim.state.joint_q.numpy(), self.sim.state.joint_qd.numpy())
            offsets = (specification['body_joint_offset_waypoints_rad']
                       if 'body_joint_offset_waypoints_rad' in specification
                       else [specification['body_joint_offset_rad']])
            if not offsets:
                raise ValueError('Clearance staging needs a named source-relative waypoint')
            waypoints = []
            for waypoint in offsets:
                target = q.copy()
                for name, offset in waypoint.items():
                    if name not in self.body_names:
                        raise ValueError(f'Clearance staging has no named body joint {name}')
                    index = self.body_names.index(name)
                    value = float(q[index])+float(offset)
                    if not np.isfinite(value) or not self.source.limits[name][0] <= value <= self.source.limits[name][1]:
                        raise ValueError(f'Clearance staging exceeds the original source limit of {name}')
                    target[index] = value
                waypoints.append(target)
            self.staging_dt = .02
            intervals = max(1, int(np.ceil(requested_duration/len(waypoints)/self.staging_dt)))
            self.staging_duration_s = len(waypoints)*intervals*self.staging_dt
            u = np.linspace(0., 1., intervals+1)
            smooth = u*u*(3.-2.*u)
            pieces, previous = [q[None, :]], q
            for target in waypoints:
                pieces.append((previous[None, :]+smooth[:, None]*(target-previous)[None, :])[1:])
                previous = target
            positions = np.vstack(pieces)
            response = dict(joint_names=self.body_names, positions=positions.tolist(),
                            interpolation_dt_s=self.staging_dt, duration_s=self.staging_duration_s)
            self.staging_screen = screen_compiled_path(self, response,
                check_stop=self.planner._check_stop, allow_initial_contact_departure=True)
            self.staging_adjacency, _ = compiled_source_adjacency(self.source,
                {_suffix(label): index for index, label in enumerate(self.sim.body_labels)})
            receipt = dict(body_joint_offset_waypoints_rad=offsets,
                duration_s=self.staging_duration_s, screen=self.staging_screen,
                source='Measured body pose and registered original H2 source limits',
                semantics='Existing-contact departure; not an initially collision-free trajectory')
            self.events.append(dict(stage='clear_open_hands_screen', time_s=self.sim.elapsed, **receipt))
            if not self.staging_screen['passed']:
                if not specification.get('adaptive_contact_departure', True):
                    raise ValueError('Full geometry rejected the measured hand-clearance departure')
                positions, self.staging_screen = self._adaptive_clearance_positions(q, len(positions)-1)
            self.staging_positions = positions
            self.staging_execution_started = self.sim.elapsed

    def _clearance_staging_contacts(self, rows):
        """Measured non-neighbour robot self contacts; no hand/hip exemption."""
        contacts = []
        for row in rows:
            a, b = int(row['body_a']), int(row['body_b'])
            if not (0 <= a < self.sim.robot_body_count and 0 <= b < self.sim.robot_body_count):
                continue
            if float(row.get('dist_m', 0.)) >= 0. or frozenset((a, b)) in self.staging_adjacency:
                continue
            contacts.append(dict(body_a=str(self.sim.body_labels[a]), body_b=str(self.sim.body_labels[b]),
                                 distance_m=float(row['dist_m'])))
        return contacts

    def update(self, control=None):
        before = time.perf_counter()
        if self.done:
            return self._result()
        if self.started is None:
            self._begin()
        now = self.sim.elapsed
        dt = .02 if self.last_time is None else max(1.e-6, now - self.last_time)
        self.last_time = now
        self._sync()
        measured_p, measured_r = self._palm()
        measured_angles = self._hand_angles()
        phase = now - self.phase_started
        target_pose = self.sim.state.body_q.numpy()[self.object_body]
        displacement = float(np.linalg.norm(target_pose[:3] - self.initial_object[:3]))
        hand_speed = 0. if self.last_palm is None else float(np.linalg.norm(measured_p - self.last_palm) / dt)
        self.last_palm = measured_p.copy()
        contact_rows = self.sim.contacts()
        contacts = self._contacts(contact_rows)
        evidence = dict(time_s=now, phase=self.stage, palm_position_m=measured_p.tolist(),
                        object_displacement_m=displacement,
                        object_displacement_before_close_m=displacement if self.stage in
                            ('open_hand', 'orient_hand', 'preshape_hand', 'approach_object', 'settle_hand') else None,
                        palm_speed_m_s=hand_speed, contacts=contacts)
        if self.stage == 'dock':
            dock = self._dock_evidence(control, contact_rows)
            evidence['dock'] = dock
            self.hand_target[:] = 0.
            if dock['nonfoot_floor_contacts'] or dock['pelvis_up_cosine'] <= 0.:
                self._fail('The measured robot is fallen; mandatory standing dock was not established')
            else:
                supported = dock['support_released'] and bool(dock['foot_floor_contacts'])
                still = dock['pelvis_speed_m_s'] < STILL_SPEED_MPS
                self.dock_calm_s = self.dock_calm_s + dt if supported and still else 0.
                if self.dock_calm_s >= CALM_S:
                    self._begin('clear_open_hands' if self.config.get('clearance_staging') else 'open_hand')
                elif phase >= float(self.config.get('phase_timeout_s', 6.)):
                    self._fail('Measured foot support and a settled standing dock were not established')
        elif self.stage == 'clear_open_hands':
            self.hand_target[:] = 0.
            both_open = {side: self._open_geometry(measured_angles, side)[0] for side in ('left', 'right')}
            evidence['both_open_geometry_usable'] = both_open
            if not all(both_open.values()):
                if phase >= float(self.config.get('open_timeout_s', 2.)):
                    self._fail('Both empty hands did not open before clearance staging')
            else:
                if self.staging_positions is None:
                    try:
                        self._prepare_clearance_staging()
                    except Exception as error:
                        if getattr(error, 'fatal_planning_error', False):
                            raise
                        self._fail(f'Hand clearance staging failed: {error}')
                if not self.failed:
                    staging_phase = now-self.staging_execution_started
                    sample = max(0., staging_phase)/self.staging_dt
                    i = min(int(sample), len(self.staging_positions)-1)
                    j = min(i+1, len(self.staging_positions)-1)
                    u = min(1., sample-i)
                    self.qref = (1.-u)*self.staging_positions[i]+u*self.staging_positions[j]
                    self.planner_velocity = ((self.staging_positions[j]-self.staging_positions[i])/self.staging_dt
                                             if staging_phase < self.staging_duration_s else np.zeros(31))
                    contacts = self._clearance_staging_contacts(contact_rows)
                    evidence['nonadjacent_self_contacts'] = contacts
                    settled = not contacts and hand_speed <= STILL_SPEED_MPS
                    self.staging_calm_s = self.staging_calm_s+dt if staging_phase >= self.staging_duration_s and settled else 0.
                    if self.staging_calm_s >= CALM_S:
                        self._transition('open_hand', measured_nonadjacent_self_contacts=[])
                    elif staging_phase >= self.staging_duration_s+float(self.config.get('phase_timeout_s', 6.)):
                        self._fail('Measured hand/hip clearance did not follow the screened staging reference')
        elif self.stage == 'open_hand':
            self.hand_target[:] = 0.
            worst = float(max(abs(value) for value in measured_angles.values()))
            evidence['open_error_rad'] = worst
            usable, extensions = self._open_geometry(measured_angles)
            evidence.update(open_geometry_usable=usable, finger_extension_m=extensions,
                            required_object_diameter_m=2.*self.radius)
            if usable:
                self.motion_start_p, self.motion_start_r = measured_p, measured_r
                self._transition('orient_hand', measured_open_error_rad=worst)
            elif phase >= float(self.config.get('open_timeout_s', 2.)):
                self._fail('Measured Sharpa finger extension did not admit the object diameter')
        elif self.stage == 'orient_hand':
            duration = float(self.config.get('orient_s', 2.))
            reached = True
            if self.planner is not None:
                reached = self._planned_reach(self.pre_p, self.goal_r)
                duration = max(duration, float(self.planner.duration_s))
                self._target_hand({})
                if reached and not self.failed:
                    self._correct_after_plan(self.pre_p, self.goal_r, dt)
            else:
                self._target_hand(self.window.preshape)
                u = np.clip(phase / duration, 0., 1.)
                turn = min(1., u / .4)
                move = max(0., (u - .4) / .6)
                turn, move = turn*turn*(3.-2.*turn), move*move*(3.-2.*move)
                rotation = Rotation.from_rotvec(turn * Rotation.from_matrix(
                    self.goal_r @ self.motion_start_r.T).as_rotvec()).as_matrix() @ self.motion_start_r
                self._reach(self.motion_start_p + move*(self.pre_p-self.motion_start_p), rotation, dt)
            error = pose_error(self.pre_p, self.goal_r, measured_p, measured_r)
            evidence.update(position_error_m=float(np.linalg.norm(error[:3])),
                            orientation_error_rad=float(np.linalg.norm(error[3:])))
            preshape_error = max(abs(measured_angles[name] - value) for name, value in self.window.preshape.items())
            evidence['preshape_error_rad'] = float(preshape_error)
            usable, clearance = self.window.contains(self.window.centre, self.radius, measured_angles)
            evidence.update(preshape_aperture_usable=usable, preshape_window_clearance_m=clearance)
            if self.planner is not None:
                # Let the measured correction settle before the preshape screen.
                still = self.correction_stage == self.stage and hand_speed <= STILL_SPEED_MPS
                self.orient_calm_s = self.orient_calm_s+dt if still else 0.
            ready = usable if self.planner is None else self.orient_calm_s >= CALM_S
            if not self.failed and reached and phase >= duration and np.linalg.norm(error[3:]) <= .10 and ready:
                # Preserve G1's notice-on-position-miss behavior: begin the
                # approach at the measured oriented pose and let measured
                # enclosure determine whether closure is permissible. With a
                # plan, the measured correction has settled at the planned
                # pregrasp and preshape keeps holding it.
                if self.planner is None:
                    self.pre_p = measured_p.copy()
                self._transition('preshape_hand' if self.planner is not None else 'approach_object',
                                 measured_palm_position_m=measured_p.tolist())
            elif not self.failed and phase >= duration + float(self.config.get('phase_timeout_s', 6.)):
                self._fail('Oriented pregrasp was not reached on the measured hand')
        elif self.stage == 'preshape_hand':
            duration = float(self.config.get('preshape_s', .6))
            if self.planner is not None:
                self._correct_after_plan(self.pre_p, self.goal_r, dt)
            if self.preshape_start_angles is None:
                try:
                    self.preshape_screen = self.planner.screen_hand_target(self, self.window.preshape, stage='preshape')
                    self.preshape_start_angles = measured_angles.copy()
                    self.preshape_execution_started = self.sim.elapsed
                    self.events.append(dict(stage='preshape_screen', time_s=self.sim.elapsed,
                                            screen=self.preshape_screen))
                except Exception as error:
                    if getattr(error, 'fatal_planning_error', False):
                        raise
                    self._fail(f'Full geometry rejected the measured thumb preshape: {error}')
            if not self.failed:
                preshape_phase = now-self.preshape_execution_started
                u = float(np.clip(preshape_phase/duration, 0., 1.))
                smooth = u*u*(3.-2.*u)
                self._target_hand({name: (1.-smooth)*self.preshape_start_angles[name]+smooth*self.window.preshape.get(name, 0.)
                                   for name in self.hand_names})
                usable, clearance = self.window.contains(self.window.centre, self.radius, measured_angles)
                thumb_local = self.source.relative(f'{self.side}_thumb_fingertip',
                    f'{self.side}_hand_C_MC', measured_angles)[:3, 3]
                thumb_tip = measured_p+measured_r@thumb_local
                thumb_speed = 0. if self.last_thumb_tip is None else float(np.linalg.norm(thumb_tip-self.last_thumb_tip)/dt)
                self.last_thumb_tip = thumb_tip.copy()
                orientation = float(np.linalg.norm(pose_error(self.pre_p, self.goal_r, measured_p, measured_r)[3:]))
                evidence.update(preshape_aperture_usable=usable, preshape_window_clearance_m=clearance,
                                thumb_tip_speed_m_s=thumb_speed, orientation_error_rad=orientation)
                settled = usable and orientation <= .10 and thumb_speed <= STILL_SPEED_MPS and hand_speed <= STILL_SPEED_MPS
                self.preshape_calm_s = self.preshape_calm_s+dt if preshape_phase >= duration and settled else 0.
                if self.preshape_calm_s >= CALM_S:
                    self.pre_p = measured_p.copy()
                    self._transition('approach_object', measured_palm_position_m=measured_p.tolist())
                elif preshape_phase >= duration+float(self.config.get('phase_timeout_s', 6.)):
                    self._fail('Measured thumb opposition did not settle at the oriented staging pose')
        elif self.stage == 'approach_object':
            duration = float(self.config.get('approach_s', 2.))
            reached = True
            if self.planner is not None:
                reached = self._planned_reach(self.goal_p, self.goal_r)
                duration = max(duration, float(self.planner.duration_s))
            else:
                u = np.clip(phase / duration, 0., 1.)
                self._reach(self.pre_p + u*(self.goal_p-self.pre_p), self.goal_r, dt)
            if not self.failed and reached and phase >= duration:
                self._transition('settle_hand')
        elif self.stage == 'settle_hand':
            self._reach(self.goal_p, self.goal_r, dt)
            centre_world = self.geometry['base'] + self.geometry['axis'] * float(self.config.get('grasp_height_m', .11))
            centre_hand = measured_r.T @ (centre_world - measured_p)
            enclosed, enclosure = self._enclosure(measured_p, measured_r, measured_angles, target_pose)
            evidence.update(enclosed=enclosed, enclosure_3d=enclosure,
                            object_in_palm_frame_m=centre_hand.tolist())
            # One still sample is not a stopped hand: arm_09 closed while the palm
            # still moved at 0.03-0.11 m/s and pushed the bottle 6 cm. Require
            # the same calm interval as the other measured settles.
            settled = enclosed and hand_speed <= STILL_SPEED_MPS
            self.settle_calm_s = self.settle_calm_s+dt if phase >= float(self.config.get('settle_s', .6)) and settled else 0.
            if self.settle_calm_s >= CALM_S:
                # A displacement associated with actual pre-close hand contact
                # invalidates the owner's no-push sequence; 10 um is numerical
                # readback precision, not a centimetre simulation gate.
                if (contacts['thumb'] or contacts['fingers'] or contacts['palm']) and displacement > 1.e-5:
                    self._fail('The object was displaced by the open hand before closure')
                else:
                    self._transition('close_hand', enclosure=evidence.copy())
            elif phase >= float(self.config.get('settle_s', .6)) + float(self.config.get('phase_timeout_s', 6.)):
                self._fail('The measured hand did not stop with the bottle enclosed')
        elif self.stage == 'close_hand':
            duration = float(self.config.get('close_s', 1.2))
            u = float(np.clip(phase / duration, 0., 1.))
            angles = {name: (1.-u)*self.window.preshape.get(name, 0.) + u*self.window.closed.get(name, 0.)
                      for name in set(self.window.preshape) | set(self.window.closed)}
            self._target_hand(angles)
            self._reach(self.goal_p, self.goal_r, dt)
            if phase >= duration:
                if contacts['thumb'] and contacts['fingers']:
                    self._transition('lift_check', opposed_contacts=contacts)
                elif phase >= duration + .5:
                    self._fail('Closure did not establish opposed thumb and finger contacts')
        elif self.stage == 'lift_check':
            duration = float(self.config.get('lift_s', 1.5))
            lift = float(self.config.get('lift_m', .05))
            u = float(np.clip(phase / duration, 0., 1.))
            self._reach(self.goal_p + [0., 0., u*lift], self.goal_r, dt)
            raised = float(target_pose[2] - self.initial_object[2])
            evidence['object_raised_m'] = raised
            supports = self._support_contacts(contact_rows)
            evidence.update(support_contacts=supports, support_separated=not supports)
            if phase >= duration:
                evidence['hold'] = self._record_hold(now, measured_p, measured_r, target_pose,
                                                     contacts, supports, raised)
            if self.hold_started is not None and now-self.hold_started >= HOLD_S:
                # Every observed sample in the complete hold window must keep
                # opposing contacts and be free of external/other-body support.
                self.success = bool(self.hold_samples and all(row['valid'] for row in self.hold_samples))
                self.done, self.failed = True, not self.success
                self.reason = None if self.success else 'The post-lift hold did not retain opposed contacts and support separation'
                self._transition('finished' if self.success else 'failed', object_raised_m=raised,
                                 contacts=contacts, hold_s=float(now-self.hold_started),
                                 hold_samples=len(self.hold_samples))
        self.last_evidence = evidence
        self.history.append(evidence)
        self.max_update_ms = max(self.max_update_ms, 1000.*(time.perf_counter()-before))
        return self._result()

    def _result(self):
        derivative = np.zeros(31)
        if self.velocity is not None:
            derivative[self.arm_dds] = self.velocity
        if self.planner_velocity is not None:
            derivative = self.planner_velocity.copy()
        reference = None
        if self.qref is not None and self.docked:
            reference = dict(q=self.qref.tolist(), dq=derivative.tolist())
            # The planned horizon describes the path, not a measured correction.
            if (self.stage in ('orient_hand', 'approach_object') and self.planner_stage == self.stage
                    and self.correction_stage != self.stage and hasattr(self.planner, 'reference_horizon')):
                reference.update(self.planner.reference_horizon(self.sim.elapsed-self.phase_started))
        return dict(stage=self.stage, reference=reference, hand_target=self.hand_target.tolist(),
            evidence=self.last_evidence, done=self.done, failed=self.failed, success=self.success)

    def summary(self):
        return dict(done=self.done, completed=self.done, failed=self.failed, success=self.success,
                    stage=self.stage, reason=self.reason, events=self.events,
                    max_update_ms=self.max_update_ms, geometry_source='registered original H2+Sharpa URDF',
                    helper_source_sha256=self.code_sha256, controlled_joint_names=self.arm_names,
                    section_radius_m=self.radius, section_components=self.section_labels,
                    retention_hold_s=HOLD_S, retention_samples=self.hold_samples,
                    retention_sampling='Every skill update (50 Hz); gaps between physics steps are not inferred',
                    planner_events=self.planner_events,
                    clearance_staging_screen=self.staging_screen,
                    preshape_screen=self.preshape_screen,
                    planning_scope='cuRobo open transit/approach; measured DLS grasp hold/lift' if self.planner is not None else 'measured DLS only',
                    reused_skills=['expert.grasp.object_geometry', 'expert.reach.pose_error',
                                   'expert.reach.dls_step', 'expert.reach smooth stream',
                                   'expert.grasp mandatory phase and opposed-contact sequence'],
                    evidence=self.history)
