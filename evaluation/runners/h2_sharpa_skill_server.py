"""Worker-side primitive controllers for agentic H2 + Sharpa skills (prototype).

The agentic frontend (``CaP-Dex-System-h2-sharpa``) decides *what* to do; this module runs
the bounded 50 Hz controllers that do it inside the Newton worker, next to the physics:

* ``hold``      keep the current arm/hand references for a duration;
* ``arm_release`` give one arm back to SONIC (it hangs and swings with the body; the next arm command re-engages it);
* ``look_at``   head gaze toward a world point or a tracked object (or neutral), rate limited, on the head motors;
* ``hand``      interpolate independent Sharpa finger targets to a flexion pose;
* ``arm_pose``  minimum-jerk Cartesian palm path to a world pose, tracked by measured DLS IK;
* ``twist``     rotate the palm about a world axis through a point (wrist strokes);
* ``arm_joints``  minimum-jerk joint-space move to the posture-scored IK solution of a world palm pose
  (low elbow near the body, nearest to the current arm); for large transfers such as a reach from the
  hanging arm or a carry, where a Cartesian path flips IK branches and swings the elbow;
* ``fingers``   fingertip waypoints (world points, converted into the palm frame measured at the start, or palm-frame
  points) solved by per-digit IK and played as minimum-jerk joint segments; a digit with ``stop_on_contact_n`` stops
  advancing (plus a small preload) once its contact force on ``contact_object`` reaches that value; ``squeeze_m``
  instead moves listed fingertips radially toward a world axis from their current command; ``joint_waypoints``
  replace the fingertip IK with joint targets and ``joint_squeeze`` offsets the current joint command (the same contact
  stops). The wrist stays where
  the world palm hold keeps it; used for five-finger wraps, grip squeezes and in-hand screw strokes;

Arm joints follow direct joint references (SONIC keeps legs, waist and balance) with a
gravity/bias feed-forward from the compiled MuJoCo model, because the runtime's arm gains
(40/20 Nm/rad) alone sag by tenths of a radian. Commands arrive in ``control.json`` as
``{"command": {"id", "name", "params"}}``; status goes to ``skill_status.json``.
Controllers never step physics and never move props on their own.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline, Slerp

from h2_sharpa_skills import SourceFrames, _suffix
from humanoid_newton.expert.reach import dls_step, pose_error
from humanoid_newton.runtime.project_catalog import asset_file

ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
DIGITS = ('thumb', 'index', 'middle', 'ring', 'pinky')
# Out of the fingertip pad in the distal phalanx frame (the elastomer side of the Sharpa meshes, both hands).
PAD_AXIS = np.array([0., 1., 0.])
# Natural forward-reach arm posture (shoulder pitch/roll/yaw, elbow, wrist roll/pitch/yaw; elbow 0 = 90 deg bent):
# elbow out to the side, from the bulb reach study. Only biases the IK null space.
REST_POSTURE = {'right': [-.2, -.6, .25, -.4, .6, 0., .1], 'left': [-.2, .6, -.25, -.4, -.6, 0., -.1]}
# IK seeds for ``arm_joints``: the forward reach above and a side reach with the elbow at the side and the forearm
# turned outward (rack study; the left arm mirrors roll, yaw and the wrist roll/yaw signs).
SEED_POSTURES = {'right': [REST_POSTURE['right'], [-.38, .35, -1.98, -.75, -.23, .29, .88]],
                 'left': [REST_POSTURE['left'], [-.38, -.35, 1.98, -.75, .23, .29, -.88]]}


def branch_seeds(arm, q_now, count=12, seed=0):
    """Current arm, the posture library, then reproducible random seeds over 80 % of each joint range."""
    rng = np.random.default_rng(int(seed))
    centre, half = arm.limits.mean(axis=1), .5 * (arm.limits[:, 1] - arm.limits[:, 0])
    return ([np.asarray(q_now, float)] + [np.asarray(q, float) for q in SEED_POSTURES[arm.side]]
            + [centre + .8 * half * rng.uniform(-1., 1., len(centre)) for _ in range(int(count))])


def ik_constraint(params: dict) -> dict:
    """``free_axis`` / ``wrist_limit`` of an arm command for :meth:`ArmKinematics.solve`."""
    out = {}
    if params.get('free_axis') is not None:
        out['free_axis'] = np.asarray(params['free_axis'], float)
    if params.get('wrist_limit') is not None:
        out['wrist_limit'] = float(params['wrist_limit'])
    if params.get('elbow_max') is not None:
        out['elbow_max'] = float(params['elbow_max'])
    if params.get('tool_offset') is not None:
        out['tool_offset'] = np.asarray(params['tool_offset'], float)
    return out


def tool_error(params: dict, p_goal, r_goal, p_meas, r_meas) -> float:
    """Position error (m) of an arm command's tool point (``tool_offset``, the palm origin by default)."""
    tool = np.asarray(params.get('tool_offset') or [0., 0., 0.], float)
    return float(np.linalg.norm(np.asarray(p_goal) + np.asarray(r_goal) @ tool - (np.asarray(p_meas) + np.asarray(r_meas) @ tool)))


def min_jerk(u: float) -> float:
    u = float(np.clip(u, 0., 1.))
    return float(np.clip(u ** 3 * (10. - 15. * u + 6. * u * u), 0., 1.))


class ArmKinematics:
    """Independent MuJoCo kinematics of one H2 arm on the compiled scene model (never the live data)."""

    def __init__(self, sim, side: str, source: SourceFrames | None = None):
        import mujoco
        self.sim, self.side, self.mj = sim, side, mujoco
        self.model = sim.solver.mj_model
        self.data = mujoco.MjData(self.model)
        self.source = source or SourceFrames(asset_file('robot:h2_sharpa', 'urdf'))
        self.body_names = list(sim.bound.source.body_names)
        self.names = [f'{side}_{name}_joint' for name in ARM_JOINTS]
        self.dds = np.array([self.body_names.index(name) for name in self.names])
        native = dict(zip(self.body_names, sim.bound.body_joint_indices))
        compiled = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                      str(sim.model.joint_label[int(native[name])]).replace('/', '_'))
                    for name in self.names]
        if min(compiled) < 0:
            raise ValueError('The compiled H2 arm could not be mapped by name')
        self.qadr = np.array([self.model.jnt_qposadr[j] for j in compiled], int)
        self.dof = np.array([self.model.jnt_dofadr[j] for j in compiled], int)
        self.limits = self.model.jnt_range[compiled].copy()
        labels = {_suffix(label): index for index, label in enumerate(sim.body_labels)}
        palm_body, self.palm_offset = self.source.surviving_frame(f'{side}_hand_C_MC', labels)
        mjc_to_newton = np.asarray(sim.solver.mjc_body_to_newton.numpy()).reshape(-1)
        matches = np.flatnonzero(mjc_to_newton == labels[palm_body])
        if len(matches) != 1:
            raise ValueError('Compiled palm body mapping is ambiguous')
        self.palm_mj = int(matches[0])
        robot_joints = np.r_[sim.bound.body_joint_indices, sim.bound.hand_joint_indices]
        self.robot_q_source = np.r_[sim.bound.body_q_indices, sim.bound.hand_q_indices].astype(int)
        self.robot_q_target = np.array([self.model.jnt_qposadr[mujoco.mj_name2id(
            self.model, mujoco.mjtObj.mjOBJ_JOINT, str(sim.model.joint_label[int(joint)]).replace('/', '_'))]
            for joint in robot_joints], int)
        root_bodies = np.flatnonzero(mjc_to_newton == sim.root_body)
        roots = [j for j in range(self.model.njnt) if self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                 and self.model.jnt_bodyid[j] in root_bodies]
        if len(roots) != 1:
            raise ValueError('The robot free joint is ambiguous in the composed scene')
        self.root_q_target = int(self.model.jnt_qposadr[roots[0]])
        self.root_mj = int(root_bodies[0])

        def mj_body(name):
            found = np.flatnonzero(mjc_to_newton == labels[name])
            if len(found) != 1:
                raise ValueError(f'Compiled body mapping is ambiguous: {name}')
            return int(found[0])
        self.elbow_mj, self.shoulder_mj = mj_body(f'{side}_elbow_link'), mj_body(f'{side}_shoulder_pitch_link')
        # Arm chain (shoulder to fingertips) and free objects, for the planning collision query.
        names = [self.model.body(i).name for i in range(self.model.nbody)]
        parts = ('shoulder', 'elbow', 'wrist', 'hand', 'thumb', 'index', 'middle', 'ring', 'pinky')
        # Match the link part after '_<side>_': every compiled name also carries the 'H2_with_sharpa_hands' prefix.
        self.chain_mj = {i for i, name in enumerate(names) if f'_{side}_' in name
                         and any(k in name.split(f'_{side}_', 1)[1] for k in parts)}
        self.free_mj = {b for b in range(self.model.nbody)
                        if any(self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
                               for j in range(self.model.body_jntadr[b], self.model.body_jntadr[b] + self.model.body_jntnum[b]))}
        self.body_names = names
        self._jp = np.zeros((3, self.model.nv))
        self._jr = np.zeros((3, self.model.nv))
        # Sharpa hand of this side: 44 hand joints in the bound order, per-digit slots and fingertip frames (the
        # URDF fingertip links are merged into the distal phalanges by the fixed-joint collapse).
        self.hand_names = list(sim.bound.source.hand_names)
        hand_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT,
                                      str(sim.model.joint_label[int(j)]).replace('/', '_'))
                    for j in sim.bound.hand_joint_indices]
        self.hand_qadr = np.array([self.model.jnt_qposadr[j] for j in hand_ids], int)
        self.hand_dof = np.array([self.model.jnt_dofadr[j] for j in hand_ids], int)
        self.hand_limits = self.model.jnt_range[hand_ids].copy()
        self.digit_slots = {d: np.array([i for i, n in enumerate(self.hand_names) if n.startswith(f'{side}_{d}_')])
                            for d in DIGITS}
        self.tip_mj, self.tip_offset = {}, {}
        self.tip_body_newton = {}
        for digit in DIGITS:
            body, offset = self.source.surviving_frame(f'{side}_{digit}_fingertip', labels)
            self.tip_mj[digit], self.tip_offset[digit] = mj_body(body), offset[:3, 3].copy()
            self.tip_body_newton[digit] = int(labels[body])

    def sync(self):
        """Copy the measured live robot coordinates into the independent kinematics buffer."""
        self.data.qpos[:] = self.sim.solver.mj_data.qpos
        q = self.sim.state.joint_q.numpy()
        self.data.qpos[self.robot_q_target] = q[self.robot_q_source]
        root = q[self.sim.root_q:self.sim.root_q + 7]
        self.data.qpos[self.root_q_target:self.root_q_target + 7] = np.r_[root[:3], root[6], root[3:6]]
        self.data.qvel[:] = 0.
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)

    def measured_q(self) -> np.ndarray:
        q, _ = self.sim.bound.body_state(self.sim.state.joint_q.numpy(), self.sim.state.joint_qd.numpy())
        return q[self.dds].copy()

    def palm(self, q_arm=None):
        if q_arm is not None:
            self.data.qpos[self.qadr] = q_arm
            self.mj.mj_kinematics(self.model, self.data)
            self.mj.mj_comPos(self.model, self.data)
        rotation = self.data.xmat[self.palm_mj].reshape(3, 3)
        return (self.data.xpos[self.palm_mj] + rotation @ self.palm_offset[:3, 3],
                rotation @ self.palm_offset[:3, :3])

    def solve(self, position, rotation, q_init, iterations=40, damping=.03, rotation_weight=.6,
              rest=None, rest_weight=0., free_axis=None, wrist_limit=None, elbow_max=None, tool_offset=None,
              stop_error=None):
        """Joint-limited DLS from ``q_init``; returns (q, position error m, rotation error rad).

        ``free_axis`` (world unit vector): only the direction of that axis in the palm frame is constrained, the turn
        about it is free (a held axisymmetric bulb may turn about its own axis), so the rotation error is the swing
        that aligns the palm's idea of the axis with the axis. ``wrist_limit`` (rad): wrist pitch and yaw stay within
        +-that for this solve (handover task, round 4: the hand continues the forearm). ``elbow_max`` (rad) caps the
        elbow: the H2 elbow is straightest near 1.5 rad and bends backwards beyond it (joint range to 3.07; round-4
        solutions reached 2.3). ``tool_offset`` (palm frame): the position goal and the error are for that point (its goal
        ``position + rotation @ tool_offset``), so a free turn about ``free_axis`` turns the hand about the held bulb's
        own axis instead of swinging the bulb about the palm (round 4: the bulb fell from a lift). ``stop_error``
        ((m, rad) or None): return as soon as both errors are below it (the branch search of ``arm_joints``; a seed
        otherwise runs every iteration, and 12 seeds of 100 iterations on consecutive realtime updates put the paced
        worker 20 ms behind, bottle-cap realtime runs 03-04)."""
        limits = self.limits.copy()
        if elbow_max is not None:
            limits[3, 1] = min(limits[3, 1], float(elbow_max))
        if wrist_limit is not None:
            limits[5:7, 0] = np.maximum(limits[5:7, 0], -float(wrist_limit))
            limits[5:7, 1] = np.minimum(limits[5:7, 1], float(wrist_limit))
        q = np.clip(np.asarray(q_init, float).copy(), limits[:, 0], limits[:, 1])
        weights = np.r_[np.ones(3), np.full(3, rotation_weight)]
        axis = None if free_axis is None else np.asarray(free_axis, float) / np.linalg.norm(free_axis)
        goal_axis = None if axis is None else np.asarray(rotation, float).T @ axis
        tool = np.zeros(3) if tool_offset is None else np.asarray(tool_offset, float)
        goal_point = np.asarray(position, float) + np.asarray(rotation, float) @ tool

        def error_of(p, r):
            if axis is None:
                error = pose_error(position, rotation, p, r)
                error[:3] = goal_point - (p + r @ tool)
                return error
            held = r @ goal_axis
            cross, dot = np.cross(held, axis), float(held @ axis)
            norm = float(np.linalg.norm(cross))
            swing = cross / norm * math.atan2(norm, dot) if norm > 1.e-9 else np.zeros(3)
            return np.r_[goal_point - (p + r @ tool), swing]

        for _ in range(iterations):
            p, r = self.palm(q)
            self.mj.mj_jac(self.model, self.data, self._jp, self._jr, p + r @ tool, self.palm_mj)
            jacobian = np.vstack((self._jp[:, self.dof], self._jr[:, self.dof]))
            if axis is not None:
                jacobian[3:] = (np.eye(3) - np.outer(axis, axis)) @ jacobian[3:]
            error = error_of(p, r)
            if stop_error is not None and float(np.linalg.norm(error[:3])) <= stop_error[0] \
                    and float(np.linalg.norm(error[3:])) <= stop_error[1]:
                break
            weighted = weights[:, None] * jacobian
            step = dls_step(weighted, weights * error, damping=damping)
            if rest is not None and rest_weight:
                # Posture bias in the task null space: keeps a natural elbow-out branch without moving the palm.
                pinv = weighted.T @ np.linalg.solve(weighted @ weighted.T + damping ** 2 * np.eye(6), np.eye(6))
                step += (np.eye(len(q)) - pinv @ weighted) @ (rest_weight * (np.asarray(rest) - q))
            q = np.clip(q + np.clip(step, -.25, .25), limits[:, 0], limits[:, 1])
        p, r = self.palm(q)
        error = error_of(p, r)
        return q, float(np.linalg.norm(error[:3])), float(np.linalg.norm(error[3:]))

    def posture(self, q_arm) -> dict:
        """Elbow offsets from the shoulder (m) for arm joints q: below it, outward beyond it, forward of it."""
        self.palm(q_arm)
        elbow, shoulder = self.data.xpos[self.elbow_mj], self.data.xpos[self.shoulder_mj]
        outward = shoulder[:2] - self.data.xpos[self.root_mj][:2]
        outward /= max(np.linalg.norm(outward), 1.e-9)
        forward = self.data.xmat[self.root_mj].reshape(3, 3)[:2, 0]
        forward /= max(np.linalg.norm(forward), 1.e-9)
        return dict(elbow_below_shoulder_m=float(shoulder[2] - elbow[2]),
                    elbow_outward_m=float((elbow[:2] - shoulder[:2]) @ outward),
                    elbow_forward_m=float((elbow[:2] - shoulder[:2]) @ forward))

    def arm_contacts(self, q_arm, depth_m=.0005) -> set:
        """Penetrating contacts of the arm chain with anything outside it except free objects (held or target
        props), as (arm body, other body) name pairs. Call after :meth:`sync`; uses the independent buffer."""
        self.palm(q_arm)
        self.mj.mj_collision(self.model, self.data)
        pairs = set()
        for index in range(self.data.ncon):
            contact = self.data.contact[index]
            if contact.dist > -depth_m:
                continue
            a, b = int(self.model.geom_bodyid[contact.geom1]), int(self.model.geom_bodyid[contact.geom2])
            if (a in self.chain_mj) == (b in self.chain_mj):
                continue
            arm, other = (a, b) if a in self.chain_mj else (b, a)
            if other not in self.free_mj:
                pairs.add((self.body_names[arm], self.body_names[other]))
        return pairs

    def branch_score(self, q_arm, q_reference, q_start=None, samples=8) -> tuple[float, dict]:
        """Lower is better: no arm collision at the goal or along the joint path from ``q_start``, the elbow low,
        clear of the torso, not behind the shoulder ("chicken wing") and not far out, joint-limit margin, then
        little joint travel (rack side-reach study and realtime elbow-torso contact)."""
        posture = self.posture(q_arm)
        margin = np.minimum(q_arm - self.limits[:, 0], self.limits[:, 1] - q_arm)
        # Human-range comfort (ARM_JOINTS order): an external shoulder rotation near -1.8 rad with the wrist yaw at its
        # limit kept the elbow low but made the standing SONIC policy crouch and step back in realtime.
        comfort = (max(0., abs(q_arm[2]) - 1.) + max(0., abs(q_arm[6]) - .9) + .5 * max(0., abs(q_arm[4]) - 1.2))
        score = (-.5 * posture['elbow_below_shoulder_m'] + 1.5 * max(0., -posture['elbow_forward_m'] - .02)
                 + .5 * max(0., posture['elbow_outward_m'] - .12) + 1. * max(0., .07 - posture['elbow_outward_m'])
                 + 1. * comfort
                 + .5 * float(np.clip(.08 - margin, 0., None).sum()) + .03 * float(np.linalg.norm(q_arm - q_reference)))
        start_pairs = self.arm_contacts(q_start) if q_start is not None else set()
        colliding = []
        path = [q_start + min_jerk(u) * (q_arm - q_start) for u in np.linspace(0., 1., samples + 1)[1:]] \
            if q_start is not None else [q_arm]
        for k, q in enumerate(path):
            pairs = self.arm_contacts(q) - start_pairs
            if pairs:
                colliding.append(dict(sample=k + 1, pairs=sorted(pairs)[:3]))
        score += 1. * len(colliding)
        return score, dict(posture, min_limit_margin_rad=float(margin.min()), colliding_samples=len(colliding),
                           first_collision=colliding[0] if colliding else None)

    # ----- Sharpa fingertips (palm frame; the arm and the rest of the robot stay at the synced coordinates) -----
    def _set_hand(self, q_hand):
        self.data.qpos[self.hand_qadr] = q_hand
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)

    def _tip_world(self, digit):
        rotation = self.data.xmat[self.tip_mj[digit]].reshape(3, 3)
        return self.data.xpos[self.tip_mj[digit]] + rotation @ self.tip_offset[digit]

    def _palm_frame(self):
        rotation = self.data.xmat[self.palm_mj].reshape(3, 3)
        return (self.data.xpos[self.palm_mj] + rotation @ self.palm_offset[:3, 3], rotation @ self.palm_offset[:3, :3])

    def fingertips(self, q_hand) -> dict:
        """Fingertip points of this side in the palm frame for 44 hand joints ``q_hand``."""
        self._set_hand(q_hand)
        p, r = self._palm_frame()
        return {digit: r.T @ (self._tip_world(digit) - p) for digit in DIGITS}

    def pad_normal(self, digit) -> np.ndarray:
        """World direction out of a fingertip pad: +Y of the distal phalanx frame, the elastomer side of the Sharpa
        meshes (``elastomer_HB1_*.STL``), at the buffer's current coordinates."""
        return self.data.xmat[self.tip_mj[digit]].reshape(3, 3) @ PAD_AXIS

    def solve_fingertips(self, targets: dict, q_init, iterations=30, damping=.004, limit_margin=.02, pad_normals=None,
                         pad_weight=.02):
        """Per-digit joint-limited DLS of fingertip positions (palm frame); digits absent from ``targets`` keep
        ``q_init``. ``pad_normals`` (palm frame, optional per digit) also turns that digit's pad toward the given
        direction, weighted ``pad_weight`` metres per radian (handover task: the left claw's thumb reached its point
        with the back of the tip toward the glass, realtime). Returns (44 joint targets, {digit:
        position error m}); the pad angles are in ``last_pad_errors_rad``. Uses the independent buffer."""
        q = np.asarray(q_init, float).copy()
        low, high = self.hand_limits[:, 0] + limit_margin, self.hand_limits[:, 1] - limit_margin
        errors, self.last_pad_errors_rad = {}, {}
        for digit, target in targets.items():
            slots = self.digit_slots[digit]
            q[slots] = np.clip(q[slots], low[slots], high[slots])
            normal = (pad_normals or {}).get(digit)
            if normal is not None:
                normal = np.asarray(normal, float) / np.linalg.norm(normal)
            for _ in range(iterations):
                self._set_hand(q)
                p, r = self._palm_frame()
                tip = self._tip_world(digit)
                error = r @ np.asarray(target, float) - (tip - p)
                turn = np.cross(self.pad_normal(digit), r @ normal) if normal is not None else np.zeros(3)
                if np.linalg.norm(error) < 2.e-4 and np.linalg.norm(turn) < 2.e-3:
                    break
                self.mj.mj_jac(self.model, self.data, self._jp, self._jr, tip, self.tip_mj[digit])
                jacobian, residual = self._jp[:, self.hand_dof[slots]], error
                if normal is not None:
                    jacobian = np.vstack((jacobian, pad_weight * self._jr[:, self.hand_dof[slots]]))
                    residual = np.r_[error, pad_weight * turn]
                step = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + damping ** 2 * np.eye(len(residual)),
                                                    residual)
                q[slots] = np.clip(q[slots] + np.clip(step, -.15, .15), low[slots], high[slots])
            self._set_hand(q)
            p, r = self._palm_frame()
            errors[digit] = float(np.linalg.norm(r.T @ (self._tip_world(digit) - p) - np.asarray(target, float)))
            if normal is not None:
                self.last_pad_errors_rad[digit] = float(np.arccos(np.clip(self.pad_normal(digit) @ (r @ normal), -1., 1.)))
        return q, errors

    def bias_torque(self, q_arm) -> np.ndarray:
        """Static gravity generalized force at the arm DOFs (RNE, zero velocity, no collision pass).

        Call after :meth:`sync`; the rest of the robot stays at its measured coordinates.
        """
        self.data.qpos[self.qadr] = q_arm
        self.data.qvel[:] = 0.
        self.mj.mj_kinematics(self.model, self.data)
        self.mj.mj_comPos(self.model, self.data)
        self.mj.mj_comVel(self.model, self.data)
        result = np.zeros(self.model.nv)
        self.mj.mj_rne(self.model, self.data, 0, result)
        return result[self.dof].copy()


def catmull_rom(points, samples: int = 24) -> np.ndarray:
    """Dense points of a centripetal Catmull-Rom curve through ``points`` (end tangents from reflected end points)."""
    p = np.asarray(points, float)
    ext = np.vstack([2. * p[0] - p[1], p, 2. * p[-1] - p[-2]])
    out = [p[0]]
    for i in range(1, len(ext) - 2):
        q0, q1, q2, q3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        t0 = 0.
        t1 = t0 + max(np.linalg.norm(q1 - q0), 1.e-9) ** .5
        t2 = t1 + max(np.linalg.norm(q2 - q1), 1.e-9) ** .5
        t3 = t2 + max(np.linalg.norm(q3 - q2), 1.e-9) ** .5
        for t in np.linspace(t1, t2, samples + 1)[1:]:
            a1 = (t1 - t) / (t1 - t0) * q0 + (t - t0) / (t1 - t0) * q1
            a2 = (t2 - t) / (t2 - t1) * q1 + (t - t1) / (t2 - t1) * q2
            a3 = (t3 - t) / (t3 - t2) * q2 + (t - t2) / (t3 - t2) * q3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
    return np.asarray(out)


def top_grasp_rotation(heading_rad: float, pitch_rad: float = 0., twist_rad: float = 0.) -> np.ndarray:
    """Palm frame for a grasp from above: palm +X (normal) mostly down, fingers +Z toward ``heading``.

    ``pitch`` tips the fingers down by that angle; ``twist`` rotates the whole hand about world +Z.
    """
    fingers = np.array([math.cos(heading_rad) * math.cos(pitch_rad), math.sin(heading_rad) * math.cos(pitch_rad),
                        -math.sin(pitch_rad)])
    down = np.array([0., 0., -1.])
    normal = down - (down @ fingers) * fingers
    normal /= np.linalg.norm(normal)
    frame = np.column_stack((normal, np.cross(fingers, normal), fingers))
    return Rotation.from_euler('z', twist_rad).as_matrix() @ frame


def finger_pose_targets(names, lower, upper, side: str, pose: dict) -> np.ndarray:
    """44 Sharpa targets: one hand set from a flexion pose, joints absent from the pose stay at zero.

    ``pose`` keys: ``index``/``middle``/``ring``/``pinky`` flexion fractions f (MCP_FE = 0.75 f * 1.571,
    PIP = 1.2 f, DIP = 0.8 f, as in the top-grasp shape study), ``spread`` (MCP_AA rad, index +/-),
    thumb ``thumb_cmc_fe``/``thumb_cmc_aa``/``thumb_mcp_fe``/``thumb_mcp_aa``/``thumb_ip`` (rad) and
    optional raw ``joints`` {name: rad}. Values are clipped to the source limits.
    """
    target = np.zeros(len(names))
    values = {}
    for digit in ('index', 'middle', 'ring', 'pinky'):
        f = float(pose.get(digit, 0.))
        values.update({f'{side}_{digit}_MCP_FE': .75 * f * 1.571, f'{side}_{digit}_PIP': 1.2 * f,
                       f'{side}_{digit}_DIP': .8 * f})
    spread = float(pose.get('spread', 0.))
    values.update({f'{side}_index_MCP_AA': spread, f'{side}_pinky_MCP_AA': -spread})
    for key in ('cmc_fe', 'cmc_aa', 'mcp_fe', 'mcp_aa', 'ip'):
        if f'thumb_{key}' in pose:
            values[f'{side}_thumb_{key.upper()}'] = float(pose[f'thumb_{key}'])
    values.update(pose.get('joints', {}))
    for slot, name in enumerate(names):
        if name in values:
            target[slot] = values[name]
    return np.clip(target, lower, upper)


class SkillServer:
    """Bounded primitive controllers; one command at a time, references persist after completion."""

    def __init__(self, sim, config: dict):
        self.sim = sim
        self.config = config.get('skill_server', {})
        source = SourceFrames(asset_file('robot:h2_sharpa', 'urdf'))
        self.arms = {side: ArmKinematics(sim, side, source) for side in self.config.get('hands', ['right'])}
        self.hand_names = list(sim.bound.source.hand_names)
        dofs = sim.bound.hand_qd_indices
        self.hand_lower = sim.model.joint_limit_lower.numpy()[dofs]
        self.hand_upper = sim.model.joint_limit_upper.numpy()[dofs]
        self.hand_target = np.zeros(44)
        self.hand_side_slots = {side: np.array([i for i, name in enumerate(self.hand_names) if name.startswith(side + '_')])
                                for side in ('left', 'right')}
        q, _ = sim.bound.body_state(sim.state.joint_q.numpy(), sim.state.joint_qd.numpy())
        self.qref = q.copy()
        self.dqref = np.zeros(31)
        # Arms take direct joint references only after their first arm command, each at its measured posture; an arm
        # not yet commanded stays with SONIC (it swings with the walking reference). With one configured arm this is
        # the original single-engagement behaviour.
        self.engaged_sides = []
        self.command = None
        self.status = dict(id=None, name=None, state='idle')
        self.history = []
        self.max_update_ms = 0.
        # Update cost per controller stage {stage: [count, total ms, max ms, updates over 5 ms]} (bottle-cap realtime
        # runs 03-04: the paced worker fell 20 ms behind; this locates the expensive updates).
        self.update_ms = {}
        self.last_time = None
        self.gravity = bool(self.config.get('gravity_compensation', True))
        self.tau = np.zeros(31)
        # Optional bounded integral correction of the direct arm reference on the measured joint error. Off by
        # default: in offline trials its wind-up during the raise shifted the hand at closure and missed the bulb.
        self.integral = np.zeros(31)
        # World-frame palm hold between arm commands: the standing policy sways the base by millimetres to a
        # centimetre, so a joint-space freeze would carry the hand into a light object before closure.
        self.hold_pose = {}
        # While the runner walks (control phase 'walk') the arm keeps its joint reference (a carry posture moves with
        # the body); a world-frame hold would pull the hand back toward the start of the walk.
        self.walking = False
        self.post_walk, self.still_s = False, 0.
        self.integral_gain = float(self.config.get('arm_integral_gain_per_s', 0.))
        self.integral_limit = float(self.config.get('arm_integral_limit_rad', .15))
        # Optional integral on an arm that is holding (no arm command of its own running), frozen while it moves (bottle-cap
        # task: the five-finger strokes pushed the soft-held hands 1-5 cm away and they did not come back).
        self.hold_integral_gain = float(self.config.get('hold_integral_gain_per_s', 0.))
        self.hold_integral_limit = float(self.config.get('hold_integral_limit_rad', .1))
        self.hold_integral_decay_s = float(self.config.get('hold_integral_decay_s', .5))
        # Arms whose hold integral is on (``arm_hold_integral {sides}``); a fist closing on the bottle with it always on
        # pushed the arm off and the lift failed (offline cap_off_22), so a skill switches it on for its hold phase.
        self.hold_sides = set()
        self.arm_dds = np.zeros(0, int)
        # Head gaze (``look_at``): pitch/yaw references on the two head motors, outside the 29-joint SONIC policy (the
        # runtime holds them at 0 with its own gains). Inactive until the first ``look_at``.
        names = list(sim.bound.source.body_names)
        self.head_dds = np.array([names.index('head_pitch_joint'), names.index('head_yaw_joint')])
        self.head_ref = np.zeros(2)
        self.head_active = False
        self.gaze = None
        # Held payloads (``payload {side, object}``, pour-water task): the gravity feed-forward of that arm
        # also carries the object's weight (its model mass plus the task liquid it holds) at its centre of mass. The
        # 0.18 kg pitcher with 250 mL left the arm 2.7 cm low (offline pour probe 01). Off until the first ``payload``.
        self.payloads = {}
        # Arms being handed back to SONIC: side -> (start time, ramp seconds); their override weight falls to 0.
        self.releasing = {}
        # Background ``arm_pose`` moves: side -> the command record, advanced by ``_background_step`` (opt-in).
        self.background = {}
        self.contact_bodies = {}
        for side in ('left', 'right'):
            for index, label in enumerate(sim.body_labels):
                if index >= sim.robot_body_count:
                    continue
                text = str(label)
                digit = next((d for d in DIGITS if f'{side}_{d}_' in text), None)
                if digit is None and (f'{side}_hand' in text or f'{side}_wrist_yaw' in text):
                    digit = 'palm'
                if digit:
                    self.contact_bodies[index] = (side, digit)

        # ``engage_at_start`` (A19): these arms are engaged at the first update, so their direct
        # reference holds the start pose with the gravity feed-forward from t = 0 instead of the stand PD alone until the
        # arm's first command (an evaluator then needs no per-task switch-on time). Absent (the default): no change.
        # HB_H2_ENGAGE_AT_START=left,right (or 'none') overrides it for experiments.
        sides = os.environ.get('HB_H2_ENGAGE_AT_START')
        sides = self.config.get('engage_at_start', []) if sides is None else [s for s in sides.split(',') if s]
        self._engage_at_start = tuple(side for side in sides if side in self.arms)
        self.engaged_at_start = None

    @property
    def engaged(self) -> bool:
        return bool(self.engaged_sides)

    def engage(self, side):
        """Start direct references for one arm at its measured joints (no jump at engagement). A hand-back to SONIC in
        progress is cancelled: the arm stays engaged at its present reference."""
        self.releasing.pop(side, None)
        if side in self.engaged_sides:
            return
        arm = self.arms[side]
        arm.sync()
        self.qref[arm.dds] = arm.measured_q()
        self.dqref[arm.dds] = 0.
        self.engaged_sides.append(side)
        self.arm_dds = np.concatenate([self.arms[s].dds for s in self.engaged_sides])

    # ----- measurement -----------------------------------------------------------------------
    def palm_pose(self, side, measured=True):
        arm = self.arms[side]
        arm.sync()
        if not measured:
            return arm.palm(self.qref[arm.dds])
        return arm.palm()

    def hand_contacts(self, contacts=None):
        """Per side and object: which digits are in (non-positive distance) contact."""
        result = {side: {} for side in ('left', 'right')}
        owners = {}
        for name, indices in self.sim.object_bodies.items():
            for index in indices:
                owners[index] = name
        rows = self.sim.contacts() if contacts is None else contacts
        for row in rows:
            if float(row.get('dist_m', 0.)) > 0.:
                continue
            a, b = int(row['body_a']), int(row['body_b'])
            for hand, other in ((a, b), (b, a)):
                if hand in self.contact_bodies:
                    side, digit = self.contact_bodies[hand]
                    target = owners.get(other, 'world' if other < 0 else
                                        ('robot' if other < self.sim.robot_body_count else 'other'))
                    entry = result[side].setdefault(target, {})
                    entry[digit] = entry.get(digit, 0.) + abs(float(row['force_contact'][0]))
        return result

    def hand_tip_contacts(self, contacts=None):
        """Per side and object: normal force of each digit's distal phalanx (fingertip pad), as ``_tip_contacts``
        (``hand_contacts`` counts any phalanx: a thumb pressing with its proximal phalanx only reads as held)."""
        result = {side: {} for side in ('left', 'right')}
        tips = {arm.tip_body_newton[d]: (side, d) for side, arm in self.arms.items() for d in DIGITS}
        owners = {}
        for name, indices in self.sim.object_bodies.items():
            for index in indices:
                owners[index] = name
        rows = self.sim.contacts() if contacts is None else contacts
        for row in rows:
            if float(row.get('dist_m', 0.)) > 0.:
                continue
            a, b = int(row['body_a']), int(row['body_b'])
            for tip, other in ((a, b), (b, a)):
                if tip in tips and other in owners:
                    side, digit = tips[tip]
                    entry = result[side].setdefault(owners[other], {})
                    entry[digit] = entry.get(digit, 0.) + abs(float(row['force_contact'][0]))
        return result

    def measured_palms(self):
        out = {}
        hand = self.sim.bound.hand_state(self.sim.state.joint_q.numpy())
        for side, arm in self.arms.items():
            p, r = self.palm_pose(side)
            tips = arm.fingertips(hand)
            arm.sync()
            out[side] = dict(position_m=p.tolist(), quat_xyzw=Rotation.from_matrix(r).as_quat().tolist(),
                             fingertips_world_m={d: (p + r @ v).tolist() for d, v in tips.items()})
        return out

    # ----- command handling ------------------------------------------------------------------
    def _start(self, command):
        name, params = command['name'], dict(command.get('params', {}))
        side = params.get('side', next(iter(self.arms), 'right'))
        if name in ('arm_pose', 'twist', 'arm_joints') and side not in self.arms:
            raise ValueError(f'No arm controller for side {side}')
        background = name == 'arm_pose' and bool(params.get('background'))
        if background and any(params.get(key) for key in ('orient_window', 'pour_stop', 'free_axis', 'hold')):
            raise ValueError('a background arm_pose takes a path, orient_fraction, rest_q/rest_body_q, rest_weight, '
                             'rotation_weight and hand_joints only')
        if self.background:
            # A later command for an arm ends that side's background move where it is (the new arm command starts from
            # the present reference); a hand command for its side only ends its hand-joint blend.
            for one in (('left', 'right') if side == 'both' else (side,)):
                if one in self.background and name in ('arm_pose', 'twist', 'arm_joints', 'arm_release'):
                    self._background_done(one, 'superseded')
                elif one in self.background and name in ('hand', 'fingers'):
                    self.background[one].pop('h1', None)
        self.command = dict(id=command['id'], name=name, params=params, side=side, started=self.sim.elapsed,
                            calm_s=0.)
        if name in ('arm_pose', 'twist', 'arm_joints'):
            arm = self.arms[side]
            self.engage(side)
            arm.sync()
            p0, r0 = arm.palm(self.qref[arm.dds])
            self.command.update(p0=p0, r0=r0, q_start=self.qref[arm.dds].copy())
            if name == 'arm_pose':
                self.command['p1'] = np.asarray(params['position_m'], float)
                self.command['r1'] = Rotation.from_quat(params['quat_xyzw']).as_matrix()
                self.command['slerp'] = Slerp([0., 1.], Rotation.from_matrix([r0, self.command['r1']]))
                # Optional via points: one min-jerk timing over the arc length of the polyline.
                points = np.vstack([p0, *[np.asarray(v, float) for v in params.get('via_m', [])], self.command['p1']])
                if params.get('path_smooth') and len(points) > 2:
                    # ``path_smooth`` (pour-water task): a centripetal Catmull-Rom curve through the via points
                    # instead of the polyline, whose corners turned the hand at 5 m/s2 (naturalness review of pour
                    # realtime 04); still one minimum-jerk timing over its arc length.
                    points = catmull_rom(points)
                lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
                self.command.update(path=points, path_s=lengths / max(lengths[-1], 1.e-9))
                if params.get('via_quat_xyzw') is not None:
                    # ``via_quat_xyzw`` (one per via, handover task): the palm orientation at each via, a C2
                    # rotation spline through start, vias and end over the path fraction (``orient_window`` unused):
                    # a hand raised out at the side points its fingers outward and turns forward as it folds in, instead
                    # of the start-to-end slerp that pointed them forward at the side and put the elbow behind the back.
                    quats = params['via_quat_xyzw']
                    if len(quats) != len(params.get('via_m', [])):
                        raise ValueError('via_quat_xyzw needs one orientation per via_m point')
                    step = 24 if params.get('path_smooth') and len(params['via_m']) else 1
                    knots = [0.] + [float(self.command['path_s'][(i + 1) * step]) for i in range(len(quats))] + [1.]
                    if any(b <= a for a, b in zip(knots, knots[1:])):
                        raise ValueError('via_quat_xyzw: the vias must lie strictly inside the path')
                    keys = Rotation.from_matrix(np.stack([r0, *Rotation.from_quat(quats).as_matrix(),
                                                          self.command['r1']]))
                    self.command['rot_spline'] = RotationSpline(knots, keys)
                if params.get('hand_joints'):
                    # A hand pose ({joint: rad}) played with the same timing as the move (bottle-cap task: the
                    # fist preshape and the open claw form on the way instead of in a pause before or after the reach).
                    h1 = self.hand_target.copy()
                    for joint, value in params['hand_joints'].items():
                        h1[self.hand_names.index(joint)] = float(value)
                    self.command.update(h0=self.hand_target.copy(), h1=np.clip(h1, self.hand_lower, self.hand_upper))
            elif name == 'arm_joints':
                # IK seeds are evaluated one per 50 Hz update (about 4 ms each) to keep the realtime budget.
                q_now = self.qref[arm.dds].copy()
                seeds = branch_seeds(arm, q_now, params.get('branch_seeds', 12), params.get('seed', 0))
                if params.get('seed_q') is not None:
                    # A preferred posture (an offline natural-posture scan) is tried first and kept whenever its IK
                    # converges, so the move and the Cartesian moves after it stay on that branch (handover task, round
                    # 4: the posture-scored branch choice reached the bulb with the elbow at 2.45 rad and the shoulder
                    # raised, and the next moves flung the bulb).
                    seeds = [np.asarray(params['seed_q'], float)] + seeds
                if params.get('goal_q') is None and params.get('goal_body_q') is not None:
                    # ``goal_body_q``: a recorded whole-body posture (snapshot ``body_q_dds``), this arm's joints are the goal
                    # (pour-water task: the arm lowered to its standing posture and held there; handing it back
                    # to SONIC with ``arm_release`` snapped the elbow 0.76 rad in 0.3 s, pour realtime 03).
                    params['goal_q'] = np.asarray(params['goal_body_q'], float)[arm.dds].tolist()
                if params.get('goal_q') is not None:
                    # A joint goal given directly (no IK); the settle check is then in joint space.
                    arm.sync()
                    p1, r1 = arm.palm(np.asarray(params['goal_q'], float))
                    arm.sync()
                elif 'placement' in params:
                    # Target relative to the pelvis heading ([forward, right, world z] and a rotation in the heading
                    # frame), resolved now: the joint goal then keeps that body-relative pose while the robot walks on
                    # (handover task: the left arm reaches for the bulb during the end of the walk).
                    p1, r1 = self._heading_pose(params['placement'], params['quat_heading'])
                else:
                    p1, r1 = np.asarray(params['position_m'], float), Rotation.from_quat(params['quat_xyzw']).as_matrix()
                self.command.update(p1=p1, r1=r1, seeds=seeds, q_reference=q_now, candidates=[], q_goal=None,
                                    moving_since=None)
                if params.get('hand_joints'):
                    # A hand pose ({joint: rad}) played with the same timing as the arm move.
                    h1 = self.hand_target.copy()
                    for joint, value in params['hand_joints'].items():
                        h1[self.hand_names.index(joint)] = float(value)
                    self.command.update(h0=self.hand_target.copy(), h1=np.clip(h1, self.hand_lower, self.hand_upper))
            else:
                axis = np.asarray(params.get('axis_dir', [0., 0., 1.]), float)
                self.command.update(axis=axis / np.linalg.norm(axis),
                                    point=np.asarray(params['axis_point_m'], float))
                if params.get('angle_profile'):
                    # ``angle_profile`` {t, u} (fractions of the duration and of the angle, pour-water task):
                    # a shape-preserving cubic through these points replaces the minimum-jerk timing, e.g. quick to the
                    # pour onset, then slow (the naturalness review of pour realtime 01 saw a stall between two twists).
                    # (imported at module level: the first-use import took 15 ms inside the paced loop, pour realtime 03)
                    profile = params['angle_profile']
                    self.command['profile'] = PchipInterpolator(np.asarray(profile['t'], float),
                                                                np.asarray(profile['u'], float))
        elif name == 'fingers':
            arm = self.arms[side]
            arm.sync()
            p_palm, r_palm = arm.palm()
            frame = params.get('frame', 'world')
            waypoints = []
            if params.get('squeeze_m'):
                # Squeeze relative to the current command (not the measured pads, which sit at the glass while the
                # command is a few millimetres inside it): each listed fingertip moves radially toward the axis.
                commanded = arm.fingertips(self.hand_target)
                arm.sync()
                axis_point = r_palm.T @ (np.asarray(params['axis_point_m'], float) - p_palm)
                axis_dir = r_palm.T @ np.asarray(params.get('axis_dir', [0., 0., 1.]), float)
                axis_dir /= np.linalg.norm(axis_dir)
                squeezed = {}
                for digit, amount in params['squeeze_m'].items():
                    radial = commanded[digit] - axis_point
                    radial -= axis_dir * (axis_dir @ radial)
                    squeezed[digit] = commanded[digit] - float(amount) * radial / max(np.linalg.norm(radial), 1.e-9)
                # ``pad_toward_axis``: those squeezed pads also turn toward the axis.
                normals = {d: (-(squeezed[d] - axis_point - axis_dir * (axis_dir @ (squeezed[d] - axis_point)))).tolist()
                           for d in params.get('pad_toward_axis', []) if d in squeezed}
                params = dict(params, waypoints=[{d: v.tolist() for d, v in squeezed.items()}], frame='palm',
                              pad_normals=normals or None)
                frame = 'palm'
            for point_set in params.get('waypoints', []):
                waypoints.append({d: (r_palm.T @ (np.asarray(v, float) - p_palm) if frame == 'world' else np.asarray(v, float))
                                  for d, v in point_set.items()})
            # ``joint_waypoints`` ({joint name: rad} per waypoint) replace the fingertip IK: the plan is those joints
            # (handover task, left five-finger side grasp: the IK from the open hand landed on other finger branches).
            # Contact stops and timing work as for fingertip waypoints.
            plan = []
            for joints in params.get('joint_waypoints', []):
                q = (plan[-1] if plan else self.hand_target).copy()
                for joint, value in joints.items():
                    q[self.hand_names.index(joint)] = float(value)
                plan.append(np.clip(q, self.hand_lower, self.hand_upper))
            # ``joint_squeeze`` ({joint name: rad}): one waypoint at the current command plus these offsets (a squeeze
            # along a joint-space closure path; the five-finger grasp's fingertip-IK squeeze pushed pads off the glass).
            if params.get('joint_squeeze'):
                q = self.hand_target.copy()
                for joint, delta in params['joint_squeeze'].items():
                    q[self.hand_names.index(joint)] += float(delta)
                plan.append(np.clip(q, self.hand_lower, self.hand_upper))
            if plan:
                waypoints = [{} for _ in plan]
            # Optional pad directions per digit, in the waypoints' frame (``solve_fingertips``).
            pad_normals = {d: (r_palm.T @ np.asarray(v, float) if frame == 'world' else np.asarray(v, float))
                           for d, v in (params.get('pad_normals') or {}).items()}
            segments = params.get('segment_s') or [float(params.get('duration_s', 1.)) / len(waypoints)] * len(waypoints)
            self.command['params'] = params
            self.command.update(waypoints=waypoints, segment_s=[max(float(v), 1.e-3) for v in segments], plan=plan,
                                q_plan=plan[-1] if plan else self.hand_target.copy(), ik_errors=[], frozen={},
                                segment=0 if plan else None, segment_started=self.sim.elapsed,
                                q_from=self.hand_target.copy(), contact_u={}, max_force={},
                                pad_normals=pad_normals or None, pad_errors=[])
        elif name == 'hand':
            # ``side`` 'both': one command opens both hands together (handover task review: the start waited
            # for two hand commands in turn before the first step).
            self.command.update(h0=self.hand_target.copy(), h1=self.hand_target.copy())
            for one in (('left', 'right') if side == 'both' else (side,)):
                slots = self.hand_side_slots[one]
                goal = finger_pose_targets(self.hand_names, self.hand_lower, self.hand_upper, one, params.get('pose', {}))
                self.command['h1'][slots] = goal[slots]
        elif name == 'payload':
            # ``object`` None clears the side's payload.
            if params.get('object'):
                body = self.sim.object_bodies[params['object']][0]
                self.payloads[side] = dict(object=params['object'], body=body,
                                           mass=float(self.sim.model.body_mass.numpy()[body]),
                                           com=self.sim.model.body_com.numpy()[body].astype(float).copy(),
                                           scale=float(params.get('scale', 1.)))
            else:
                self.payloads.pop(side, None)
        elif name == 'look_at':
            # Gaze target: a world point (``point_m``), a tracked object (``object`` plus ``offset_m``) or neither
            # (neutral: ``neutral_pitch_rad`` down, yaw 0); the head turns at most ``rate_rad_s``.
            self.gaze = dict(point=params.get('point_m'), object=params.get('object'),
                             offset=np.asarray(params.get('offset_m', [0., 0., 0.]), float),
                             neutral_pitch=float(params.get('neutral_pitch_rad', self.config.get('neutral_head_pitch_rad', .2))),
                             rate=float(params.get('rate_rad_s', 1.2)), pitch_bias=float(params.get('pitch_bias_rad', 0.)))
            self.head_active = True
        elif name == 'arm_release':
            # Give the arm back to SONIC (no direct references, no palm hold): a resting arm then hangs and swings with
            # the body instead of holding its palm fixed in the world while the torso moves (handover task: the
            # left arm bent and stuck out sideways while the right hand screwed). Send it from the
            # hanging posture so that the hand-over to SONIC's own arm reference is small.
            # The hand-back ramps over ``duration_s`` (the worker blends the direct reference into SONIC's with a
            # minimum-jerk weight): an abrupt switch snapped the arm at 3.6-4.8 rad/s (naturalness review of realtime
            # lfive_full 16). While any arm is engaged the whole ``qref`` is streamed to SONIC as its motion reference, so
            # SONIC holds a released arm where its reference stopped: an arm handed back at the tuck stayed bent for 66 s
            # and both arms snapped down 1.1 rad in 0.2 s when the last arm was released and the stream ended (realtime
            # lfive_full 19). ``goal_body_q`` (a recorded snapshot ``body_q_dds``, the standing arms) moves this arm's
            # reference there on the same minimum-jerk profile, so the direct reference and SONIC's both bring it down.
            # ``ramp_s`` (optional, handover task): the blend runs this long while the command itself ends after
            # ``duration_s``, so the next command (the other arm's reach) starts while this arm is still coming down.
            if side in self.engaged_sides:
                arm = self.arms[side]
                goal = params.get('goal_body_q')
                ramp = params.get('ramp_s', params.get('duration_s', 1.))
                self.releasing[side] = dict(started=self.sim.elapsed, ramp=max(float(ramp), 1.e-3),
                                            q0=self.qref[arm.dds].copy(),
                                            goal=None if goal is None else np.asarray(goal, float)[arm.dds])
            self.hold_pose.pop(side, None)
        elif name == 'arm_hold_integral':
            self.hold_sides = {str(one) for one in params.get('sides', [])} & set(self.arms)
        elif name != 'hold':
            raise ValueError(f'Unknown skill-server command: {name}')
        self.status = dict(id=command['id'], name=name, state='running', started_s=self.sim.elapsed,
                           label=params.get('label'))
        if background:
            # ``background`` (bottle-cap task: the left hand held the bottle long before the right
            # hand rose): the move runs on its own clock beside the following commands, which then serve the other arm,
            # and across the CaP call boundaries; the command itself succeeds at once. It tracks the same path, timing,
            # orientation and hand-joint blend as a foreground ``arm_pose`` (``_background_step``) and then holds its
            # target palm pose like a succeeded one. A later command for that arm ends it where it is.
            self.background[side] = self.command
            self.hold_pose.pop(side, None)
            self._finish('succeeded', background=True)

    def _finish(self, state, reason=None, **evidence):
        self.status = dict(self.status, state=state, reason=reason, finished_s=self.sim.elapsed,
                           evidence=evidence)
        self.history.append(dict(self.status))
        self.command = None

    def _background_step(self, now, dt):
        """One IK tracking step of every background ``arm_pose`` (its own path, minimum-jerk timing, ``orient_fraction``
        slerp, null-space bias and hand-joint blend); a finished one holds its target palm pose."""
        for side, b in list(self.background.items()):
            arm, params = self.arms[side], b['params']
            phase = now - b['started']
            duration = max(float(params.get('duration_s', 1.)), 1.e-3)
            u = min_jerk(phase / duration)
            position = np.array([np.interp(u, b['path_s'], b['path'][:, axis]) for axis in range(3)])
            rotation = b['slerp'](min(1., u / float(params.get('orient_fraction', 1.)))).as_matrix()
            if 'h1' in b:
                slots = self.hand_side_slots[side]
                self.hand_target[slots] = (b['h0'] + u * (b['h1'] - b['h0']))[slots]
            rest = params.get('rest_q')
            if rest is None and params.get('rest_body_q') is not None:
                rest = np.asarray(params['rest_body_q'], float)[arm.dds]
            pe, re = self._track(arm, position, rotation, dt, rest, params.get('rest_weight'),
                                 params.get('rotation_weight'), ik_constraint(params))
            b['max_ik_position_error_m'] = max(b.get('max_ik_position_error_m', 0.), pe)
            b['max_ik_rotation_error_rad'] = max(b.get('max_ik_rotation_error_rad', 0.), re)
            if phase >= duration:
                self.hold_pose[side] = (b['p1'], b['r1'])
                self._background_done(side, 'finished')

    def _background_done(self, side, state):
        """End one background move and record it (``history``: its own row after the command's immediate success)."""
        b = self.background.pop(side)
        arm = self.arms[side]
        arm.sync()
        p_meas, _ = arm.palm()
        arm.sync()
        self.history.append(dict(id=b['id'], name='arm_pose', state=state, background=True, started_s=b['started'],
                                 finished_s=self.sim.elapsed, label=b['params'].get('label'),
                                 evidence=dict(palm_target_error_m=float(np.linalg.norm(p_meas - b['p1'])),
                                               max_ik_position_error_m=b.get('max_ik_position_error_m'),
                                               max_ik_rotation_error_rad=b.get('max_ik_rotation_error_rad'))))

    def _track(self, arm, position, rotation, dt, rest=None, rest_weight=None, rotation_weight=None, constraint=None):
        """One IK tracking step; ``rest``/``rest_weight`` (an ``arm_pose`` command's ``rest_q``/``rest_weight``)
        override the configured null-space posture bias for that command."""
        q_prev = self.qref[arm.dds].copy()
        if rest is None:
            rest = self.config.get('ik_rest_q', {}).get(arm.side, REST_POSTURE[arm.side])
        if rest_weight is None:
            rest_weight = float(self.config.get('ik_rest_weight', 0.))
        # ``rotation_weight`` (an ``arm_pose`` parameter): a lower weight lets the palm tilt a little where a wrist joint
        # meets its limit instead of the arm changing branch (handover task, round 4 descent).
        q, pe, re = arm.solve(position, rotation, q_prev, iterations=int(self.config.get('ik_iterations', 12)),
                              rest=rest, rest_weight=float(rest_weight),
                              **({} if rotation_weight is None else dict(rotation_weight=float(rotation_weight))),
                              **(constraint or {}))
        arm.sync()
        speed = float(self.config.get('max_joint_speed_rad_s', 2.5))
        q = q_prev + np.clip(q - q_prev, -speed * dt, speed * dt)
        self.qref[arm.dds] = q
        self.dqref[arm.dds] = (q - q_prev) / dt
        return pe, re

    def update(self, control: dict) -> dict:
        started = time.perf_counter()
        now = self.sim.elapsed
        dt = .02 if self.last_time is None else max(1.e-4, now - self.last_time)
        self.last_time = now
        if self._engage_at_start:
            for side in self._engage_at_start:
                self.engage(side)
            self.engaged_at_start = dict(time_s=round(float(now), 4), sides=list(self._engage_at_start))
            self._engage_at_start = ()
        command = control.get('command')
        if command and command.get('id') != self.status.get('id'):
            try:
                self._start(command)
            except Exception as error:
                self.status = dict(id=command.get('id'), name=command.get('name'), state='failed',
                                   reason=f'{type(error).__name__}: {error}', evidence={})
                self.history.append(dict(self.status))
        self.dqref[:] = 0.
        c = self.command
        stage = 'idle' if c is None else c['name']
        if c is not None and c['name'] == 'arm_joints' and c.get('q_goal') is None:
            stage = 'arm_joints:plan'
        elif c is not None and c['name'] == 'fingers' and len(c['plan']) < len(c['waypoints']):
            stage = 'fingers:plan'
        if self.background:
            stage += '+background'
        walking = control.get('phase') == 'walk'
        if walking:
            self.post_walk, self.still_s = True, 0.
        elif self.post_walk:
            # The walk stops on a predicted coast and the base keeps moving 0.25-0.4 m: keep the arm's joint hold
            # until the pelvis is still, then hold the palm where the body brought it. Re-anchoring at once left the
            # hand behind and dragged the arm behind the back (realtime episode review).
            speed = float(np.linalg.norm(self.sim.state.body_qd.numpy()[self.sim.root_body][:2]))
            self.still_s = self.still_s + dt if speed < float(self.config.get('settled_speed_m_s', .05)) else 0.
            arm_command = c is not None and c['name'] in ('arm_pose', 'twist', 'arm_joints')
            if self.still_s >= float(self.config.get('settled_s', .3)) or arm_command:
                for side in self.hold_pose:
                    arm = self.arms[side]
                    arm.sync()
                    self.hold_pose[side] = arm.palm(self.qref[arm.dds])
                    arm.sync()
                self.post_walk = False
        self.walking = walking
        if not walking and not self.post_walk:
            # During an arm command the other arm keeps its joints unless ``hold_idle_arm`` (handover task): then it
            # keeps tracking its world-frame palm hold (realtime: SONIC turned the waist 19 deg while
            # the right arm reached, and the left hand holding the bulb swung 15 cm with the torso).
            busy = c['side'] if c is not None and c['name'] in ('arm_pose', 'twist', 'arm_joints') else None
            for side, (position, rotation) in self.hold_pose.items():
                if busy is None or (side != busy and self.config.get('hold_idle_arm', False)):
                    self._track(self.arms[side], position, rotation, dt)
        if c is not None:
            params, phase = c['params'], now - c['started']
            duration = max(float(params.get('duration_s', 1.)), 1.e-3)
            u = min_jerk(phase / duration)
            if c['name'] in ('hold', 'arm_release', 'look_at', 'arm_hold_integral', 'payload'):
                if phase >= duration:
                    self._finish('succeeded')
            elif c['name'] == 'arm_joints':
                self._arm_joints(c, params, now, dt)
            elif c['name'] == 'fingers':
                self._fingers(c, params, now)
            elif c['name'] == 'hand':
                self.hand_target = (1. - u) * c['h0'] + u * c['h1']
                if phase >= duration + float(params.get('settle_s', .2)):
                    sides = ('left', 'right') if c['side'] == 'both' else (c['side'],)
                    slots = np.concatenate([self.hand_side_slots[one] for one in sides])
                    measured = self.sim.bound.hand_state(self.sim.state.joint_q.numpy())
                    error = np.abs(measured[slots] - self.hand_target[slots])
                    contacts = self.hand_contacts()
                    self._finish('succeeded', max_joint_error_rad=float(error.max()),
                                 mean_joint_error_rad=float(error.mean()),
                                 contacts=contacts[c['side']] if c['side'] != 'both' else contacts)
            else:
                arm = self.arms[c['side']]
                if c['name'] == 'arm_pose':
                    position = np.array([np.interp(u, c['path_s'], c['path'][:, axis]) for axis in range(3)])
                    if 'rot_spline' in c:
                        s = None
                    elif params.get('orient_window') is not None:
                        # ``orient_window`` [start, end] (fractions of the path): the hand keeps its orientation until
                        # the path reaches ``start`` and turns with its own minimum-jerk easing in time until it reaches
                        # ``end``, so a turn ends at zero angular speed (``orient_fraction`` clamps the slerp and stopped
                        # turns dead: 244 deg/s, pour realtime 04) and an open hand can keep its fingers level until it
                        # is clear of the tabletop. The window is converted to time (the path itself is minimum-jerk in
                        # time; easing in path fraction compounded to 121 deg/s, offline pour probe 11).
                        grid = np.linspace(0., 1., 201)
                        t0, t1 = (float(np.interp(float(v), [min_jerk(x) for x in grid], grid))
                                  for v in params['orient_window'])
                        s = min_jerk(float(np.clip((phase / duration - t0) / max(t1 - t0, 1.e-6), 0., 1.)))
                    else:
                        s = min(1., u / float(params.get('orient_fraction', 1.)))
                    rotation = (c['rot_spline'](float(np.clip(u, 0., 1.))).as_matrix() if s is None
                                else c['slerp'](s).as_matrix())
                    if 'h1' in c:
                        slots = self.hand_side_slots[c['side']]
                        self.hand_target[slots] = (c['h0'] + u * (c['h1'] - c['h0']))[slots]
                else:
                    if 'profile' in c:
                        u = float(np.clip(c['profile'](min(1., phase / duration)), 0., 1.))
                    turn = Rotation.from_rotvec(c['axis'] * float(params['angle_rad']) * u)
                    rotation = turn.as_matrix() @ c['r0']
                    position = c['point'] + turn.apply(c['p0'] - c['point'])
                    # ``arc_lift_m``: the palm rises along the axis by this much in the middle of the turn and comes back
                    # down by its end (bottle-cap task: the open claw swings back over the cap instead of
                    # dragging its fingertips round the skirt).
                    position = position + c['axis'] * float(params.get('arc_lift_m', 0.)) * math.sin(math.pi * u)
                rest = params.get('rest_q')
                if rest is None and params.get('rest_body_q') is not None:
                    # A recorded whole-body posture (snapshot ``body_q_dds``): this arm's joints are the null-space bias.
                    rest = np.asarray(params['rest_body_q'], float)[arm.dds]
                pe, re = self._track(arm, position, rotation, dt, rest, params.get('rest_weight'),
                                     params.get('rotation_weight'), ik_constraint(params))
                c['ik_error'] = (pe, re)
                c['max_ik_position_error_m'] = max(c.get('max_ik_position_error_m', 0.), pe)
                c['max_ik_rotation_error_rad'] = max(c.get('max_ik_rotation_error_rad', 0.), re)
                tolerance = float(params.get('ik_tolerance_m', .01))
                stop = params.get('pour_stop')
                poured = None
                if stop and phase < duration and getattr(self.sim, 'pours', None):
                    # ``pour_stop`` {liquid, cup_ml} (pour-water task): end the move once the task's virtual
                    # liquid has this much in the cup (privileged coupling state, like a contact stop); the arm holds
                    # the reached pose.
                    state = self.sim.pour_states().get(stop.get('liquid', 'water'), {})
                    poured = float(state.get('volume_cup_ml') or 0.)
                if poured is not None and poured >= float(stop['cup_ml']):
                    self._end_arm(arm, c, 'succeeded', 'pour_target_reached', achieved_fraction=float(u),
                                  cup_ml=poured)
                elif c['name'] == 'twist' and (pe > tolerance or re > .08) and phase < duration:
                    # Joint limits reached: stop the stroke here and report the achieved angle.
                    self._end_arm(arm, c, 'failed', 'ik_limit_reached', achieved_fraction=float(u))
                elif phase >= duration:
                    p_meas, r_meas = arm.palm()
                    target_p, target_r = (c['p1'], c['r1']) if c['name'] == 'arm_pose' else (position, rotation)
                    settled = tool_error(params, target_p, target_r, p_meas, r_meas) <= float(params.get('position_tolerance_m', .015))
                    c['calm_s'] = c['calm_s'] + dt if settled else 0.
                    if c['calm_s'] >= float(params.get('settle_s', .2)):
                        self._end_arm(arm, c, 'succeeded', None)
                    elif phase >= duration + float(params.get('settle_timeout_s', 1.5)):
                        self._end_arm(arm, c, 'failed', 'palm_did_not_settle_at_target')
        if self.background:
            # After the foreground command, so a hand command of the other side cannot overwrite this hand's blend.
            self._background_step(now, dt)
        for side, rel in list(self.releasing.items()):
            if rel['goal'] is not None:
                arm = self.arms[side]
                q = rel['q0'] + min_jerk((now - rel['started']) / rel['ramp']) * (rel['goal'] - rel['q0'])
                self.dqref[arm.dds] = (q - self.qref[arm.dds]) / dt
                self.qref[arm.dds] = q
            if now - rel['started'] >= rel['ramp'] and side in self.engaged_sides:
                arm = self.arms[side]
                self.dqref[arm.dds] = 0.
                self.engaged_sides.remove(side)
                self.arm_dds = (np.concatenate([self.arms[s].dds for s in self.engaged_sides]) if self.engaged_sides
                                else np.zeros(0, int))
                self.integral[arm.dds] = 0.
                self.tau[arm.dds] = 0.
                del self.releasing[side]
        if self.head_active and self.gaze is not None:
            self.head_ref += np.clip(self._gaze_angles() - self.head_ref, -self.gaze['rate'] * dt, self.gaze['rate'] * dt)
        if self.engaged:
            moving = (self.command['side'] if self.command is not None
                      and self.command['name'] in ('arm_pose', 'twist', 'arm_joints') else None)
            for arm in (self.arms[s] for s in self.engaged_sides):
                arm.sync()
                measured = arm.measured_q()
                if self.gravity:
                    self.tau[arm.dds] = arm.bias_torque(measured)
                    if arm.side in self.payloads:
                        self.tau[arm.dds] += self._payload_torque(arm, self.payloads[arm.side])
                error = self.qref[arm.dds] - measured
                if self.hold_integral_gain and arm.side in self.hold_sides:
                    if not walking and arm.side != moving and arm.side not in self.releasing:
                        self.integral[arm.dds] = np.clip(self.integral[arm.dds] + self.hold_integral_gain * error * dt,
                                                         -self.hold_integral_limit, self.hold_integral_limit)
                elif self.hold_integral_gain:
                    # Switched off: the correction fades out instead of stepping the arm.
                    self.integral[arm.dds] *= max(0., 1. - dt / max(self.hold_integral_decay_s, 1.e-3))
                else:
                    self.integral[arm.dds] = np.clip(self.integral[arm.dds] + self.integral_gain * error * dt,
                                                     -self.integral_limit, self.integral_limit)
        elapsed_ms = 1000. * (time.perf_counter() - started)
        self.max_update_ms = max(self.max_update_ms, elapsed_ms)
        row = self.update_ms.setdefault(stage, [0, 0., 0., 0])
        row[0] += 1
        row[1] += elapsed_ms
        row[2] = max(row[2], elapsed_ms)
        row[3] += elapsed_ms > 5.
        return dict(reference=dict(q=self.qref.tolist(), dq=self.dqref.tolist(), controlled=self.arm_dds.tolist())
                    if self.engaged else None,
                    hand_target=self.hand_target.tolist(), stage=self.status.get('name') or 'idle',
                    status=self.status)

    def _arm_joints(self, c, params, now, dt):
        """Plan (one IK seed per update), then a minimum-jerk joint move, then the settle check."""
        arm = self.arms[c['side']]
        if c['q_goal'] is None:
            if params.get('goal_q') is not None:
                c['seeds'] = []
                c['candidates'] = [dict(score=0., posture=None, preferred=True,
                                        q=np.clip(np.asarray(params['goal_q'], float), arm.limits[:, 0], arm.limits[:, 1]))]
            else:
                seed = c['seeds'].pop(0)
                first = c.setdefault('tried', 0) == 0
                c['tried'] += 1
                stop = self.config.get('branch_ik_stop')
                q, pe, re = arm.solve(c['p1'], c['r1'], seed, iterations=int(self.config.get('branch_ik_iterations', 100)),
                                      stop_error=None if stop is None else (float(stop[0]), float(stop[1])),
                                      **ik_constraint(params))
                # ``max_travel_rad``: no branch switch (handover task: a candidate 2.3 rad of shoulder roll and
                # 4 rad of forearm roll away swung the arm up over the outside to the bulb, realtime lfive_full 36).
                travel_limit = params.get('max_travel_rad')
                far = travel_limit is not None and float(np.abs(q - self.qref[arm.dds]).max()) > float(travel_limit)
                if far:
                    c['too_far'] = c.get('too_far', 0) + 1
                if not far and pe <= float(params.get('ik_tolerance_m', .003)) and re <= float(params.get('ik_tolerance_rad', .03)):
                    score, posture = arm.branch_score(q, c['q_reference'], q_start=self.qref[arm.dds].copy())
                    c['candidates'].append(dict(score=score, q=q, posture=posture,
                                                preferred=first and params.get('seed_q') is not None
                                                and not posture.get('colliding_samples')))
                    if c['candidates'][-1]['preferred']:
                        c['seeds'] = []
                arm.sync()
            if not c['seeds']:
                if not c['candidates']:
                    self._end_arm(arm, c, 'failed', 'no_ik_solution')
                    return
                best = min(c['candidates'], key=lambda item: (not item.get('preferred'), item['score']))
                q_start = self.qref[arm.dds].copy()
                # Mean joint speed cap: a 1.6 s swing of the forearm outward (shoulder yaw 2.3 rad/s peak) made the
                # standing SONIC policy step backward in realtime; slower swings keep it balanced.
                travel = float(np.abs(best['q'] - q_start).max())
                duration = max(float(params.get('duration_s', 1.)),
                               travel / float(params.get('max_mean_joint_speed_rad_s', .6)), 1.e-3)
                c.update(q_goal=best['q'], chosen=best, q_start=q_start, moving_since=now, duration=duration,
                         travel_rad=travel)
                if params.get('keep_axis_palm') is not None:
                    # ``keep_axis_palm`` (palm frame, the held object's axis): every update corrects the interpolated
                    # joints so that axis keeps its world direction at the start (handover task: the joint
                    # move from the straight-wrist pick to the carry tipped the bulb 22 deg on the way and flung it).
                    arm.sync()
                    r0 = arm.palm(q_start)[1]
                    axis = r0 @ np.asarray(params['keep_axis_palm'], float)
                    c['keep'] = dict(r0=r0, axis=axis / np.linalg.norm(axis), q_prev=q_start.copy(), worst_rad=0.)
            return
        duration = c['duration']
        phase = now - c['moving_since']
        u = min_jerk(phase / duration)
        q = c['q_start'] + u * (c['q_goal'] - c['q_start'])
        if 'keep' in c:
            q = self._keep_axis(arm, c, params, q, min(1., phase / duration), dt)
        self.dqref[arm.dds] = (q - self.qref[arm.dds]) / dt
        self.qref[arm.dds] = q
        if 'h1' in c:
            slots = self.hand_side_slots[c['side']]
            self.hand_target[slots] = (c['h0'] + u * (c['h1'] - c['h0']))[slots]
        if phase < duration:
            return
        if 'placement' in params:
            c['p1'], c['r1'] = self._heading_pose(params['placement'], params['quat_heading'])
        arm.sync()
        p_meas, r_meas = arm.palm()
        settled = tool_error(params, c['p1'], c['r1'], p_meas, r_meas) <= float(params.get('position_tolerance_m', .015))
        if params.get('goal_q') is not None:
            final_q = c['keep']['q_prev'] if 'keep' in c else c['q_goal']
            settled = float(np.abs(arm.measured_q() - final_q).max()) <= float(params.get('joint_tolerance_rad', .1))
        c['calm_s'] = c['calm_s'] + dt if settled else 0.
        if c['calm_s'] >= float(params.get('settle_s', .2)):
            self._end_arm(arm, c, 'succeeded', None)
        elif phase >= duration + float(params.get('settle_timeout_s', 1.5)):
            self._end_arm(arm, c, 'failed', 'palm_did_not_settle_at_target')

    def _keep_axis(self, arm, c, params, q, s, dt):
        """Interpolated arm joints ``q`` corrected so the held axis keeps its start direction: a few warm-started DLS
        iterations with the tool point at the interpolated posture's, the turn about the axis free, the command's wrist
        and elbow limits, the null space biased toward ``q``. ``s`` (0-1, time fraction) ramps the null-space pull and
        its floors in over the first ``keep_ramp`` of the move, and each update changes the joints by at most
        ``keep_max_rate_rad_s`` * ``dt``: the full pull at the first update jumped the wrist roll 0.15 rad in 20 ms and
        flung the bulb (offline pick_handoff)."""
        keep = c['keep']
        ramp = min(1., s / max(float(params.get('keep_ramp', .3)), 1.e-3))
        constraint = ik_constraint(params)
        tool = constraint.get('tool_offset', np.zeros(3))
        arm.sync()
        p_l, r_l = arm.palm(q)
        position = p_l + r_l @ tool - keep['r0'] @ tool
        # ``keep_rest_min`` ({joint index: rad}): floors of the null-space target (the left carry keeps the shoulder roll
        # out: the interpolated path took the elbow through the torso side and stalled the arm, offline).
        rest = np.asarray(q, float).copy()
        for index, low in (params.get('keep_rest_min') or {}).items():
            rest[int(index)] += ramp * max(0., float(low) - rest[int(index)])
        q_out, _, swing = arm.solve(position, keep['r0'], keep['q_prev'], iterations=int(params.get('keep_iterations', 8)),
                                    free_axis=keep['axis'], wrist_limit=constraint.get('wrist_limit'),
                                    elbow_max=constraint.get('elbow_max'), tool_offset=tool, rest=rest,
                                    rest_weight=ramp * float(params.get('keep_rest_weight', .2)))
        step = float(params.get('keep_max_rate_rad_s', 2.)) * dt
        q_out = keep['q_prev'] + np.clip(q_out - keep['q_prev'], -step, step)
        arm.sync()
        keep['q_prev'] = q_out
        keep['worst_rad'] = max(keep['worst_rad'], float(swing))
        return q_out

    def _fingers(self, c, params, now):
        """Plan one fingertip waypoint per update, then play min-jerk joint segments with optional contact stops."""
        arm = self.arms[c['side']]
        if len(c['plan']) < len(c['waypoints']):
            arm.sync()
            # ``pad_weight`` (metres per radian, default 0.02) weights the optional pad directions against the
            # fingertip positions; a small weight only picks the pad-facing branch of the redundant finger (handover
            # task, three-finger side grasp of the upper glass: 0.005 keeps the tips within 2.5 mm).
            targets = c['waypoints'][len(c['plan'])]
            solve = dict(iterations=int(self.config.get('finger_ik_iterations', 40)), pad_normals=c.get('pad_normals'),
                         pad_weight=float(c['params'].get('pad_weight', .02)))
            if self.config.get('finger_plan_per_digit') and len(targets) > 1:
                # One digit per update (bottle-cap task): a five-digit waypoint with pad directions took
                # about 10 ms in one update, and the paced realtime worker has about 6 ms of slack per 20 ms.
                part = c.setdefault('partial', dict(digits=list(targets), q=c['q_plan'], errors={}, pads={}))
                digit = part['digits'].pop(0)
                part['q'], errors = arm.solve_fingertips({digit: targets[digit]}, part['q'], **solve)
                part['errors'].update(errors)
                part['pads'].update(arm.last_pad_errors_rad)
                arm.sync()
                if part['digits']:
                    return
                q, errors, pads = part['q'], part['errors'], part['pads']
                del c['partial']
            else:
                q, errors = arm.solve_fingertips(targets, c['q_plan'], **solve)
                pads = dict(arm.last_pad_errors_rad)
            if c.get('pad_normals'):
                c['pad_errors'].append(pads)
            arm.sync()
            c['plan'].append(q)
            c['ik_errors'].append(errors)
            c['q_plan'] = q
            if len(c['plan']) == len(c['waypoints']):
                c.update(segment=0, segment_started=now, q_from=self.hand_target.copy())
            return
        slots = self.hand_side_slots[c['side']]
        threshold = params.get('stop_on_contact_n')
        target_object = params.get('contact_object', 'bulb')
        index = c['segment']
        if index < len(c['plan']):
            if params.get('timing') == 'path':
                # One minimum-jerk profile over the whole polyline of planned waypoints (no stops between them).
                duration = float(sum(c['segment_s']))
                phase = now - c['segment_started']
                along = min_jerk(phase / duration) * len(c['plan'])
                k = min(int(along), len(c['plan']) - 1)
                u = along - k
                start = c['q_from'] if k == 0 else c['plan'][k - 1]
                goal = c['plan'][k]
                command = (1. - u) * start + u * goal
                if phase >= duration:
                    command = c['plan'][-1].copy()
            else:
                duration = c['segment_s'][index]
                phase = now - c['segment_started']
                u = min_jerk(phase / duration)
                goal = c['plan'][index]
                command = (1. - u) * c['q_from'] + u * goal
                start = c['q_from']
            if threshold is not None:
                forces = self.hand_contacts()[c['side']].get(target_object, {})
                for digit, force in forces.items():
                    c['max_force'][digit] = max(c['max_force'].get(digit, 0.), force)
                tip_only = params.get('contact_bodies', 'tip') == 'tip'
                tip_forces = self._tip_contacts(c['side'], target_object) if tip_only else forces
                measured = None
                for digit in params.get('servo_digits', DIGITS):
                    if digit in c['frozen'] or tip_forces.get(digit, 0.) < float(threshold):
                        continue
                    # Freeze at the measured joints (the soft fingers lag the command) plus a small preload along
                    # this segment's joint direction, so the pad presses on without a deep commanded penetration.
                    if measured is None:
                        measured = self.sim.bound.hand_state(self.sim.state.joint_q.numpy())
                    c['frozen'][digit] = measured + float(params.get('preload_u', .1)) * (goal - start)
                    c['contact_u'][digit] = float(u)
            for digit, q_frozen in c['frozen'].items():
                digit_slots = arm.digit_slots[digit]
                command[digit_slots] = q_frozen[digit_slots]
            self.hand_target[slots] = command[slots]
            if phase >= duration:
                if params.get('timing') == 'path':
                    c['segment'] = len(c['plan'])
                else:
                    c['q_from'] = self.hand_target.copy()
                    c['segment'] = index + 1
                c['segment_started'] = now
            return
        if now - c['segment_started'] < float(params.get('settle_s', .1)):
            return
        measured = self.sim.bound.hand_state(self.sim.state.joint_q.numpy())
        arm.sync()
        tips = arm.fingertips(measured)
        commanded = arm.fingertips(self.hand_target)
        arm.sync()
        error = np.abs(measured[slots] - self.hand_target[slots])
        contacts = self.hand_contacts()[c['side']]
        tip_contacts = self._tip_contacts(c['side'], target_object)
        missing = [d for d in params.get('require_contact', []) if tip_contacts.get(d, 0.) <= 0.]
        self._finish('failed' if missing else 'succeeded', f'no contact: {missing}' if missing else None,
                     max_joint_error_rad=float(error.max()), ik_errors=c['ik_errors'], pad_errors_rad=c.get('pad_errors'),
                     contact_u=c['contact_u'], max_contact_force_n=c['max_force'],
                     fingertips_palm_m={d: v.tolist() for d, v in tips.items()},
                     target_fingertips_palm_m={d: v.tolist() for d, v in commanded.items()}, contacts=contacts,
                     tip_contacts=tip_contacts)

    def _tip_contacts(self, side, target_object):
        """Per digit: normal force of the distal phalanx (fingertip pad) on ``target_object``."""
        arm = self.arms[side]
        tips = {arm.tip_body_newton[d]: d for d in DIGITS}
        owners = set(self.sim.object_bodies.get(target_object, []))
        out = {}
        for row in self.sim.contacts():
            if float(row.get('dist_m', 0.)) > 0.:
                continue
            a, b = int(row['body_a']), int(row['body_b'])
            for tip, other in ((a, b), (b, a)):
                if tip in tips and other in owners:
                    out[tips[tip]] = out.get(tips[tip], 0.) + abs(float(row['force_contact'][0]))
        return out

    def payload_weight(self, load) -> float:
        """Weight (N) of a held payload: the object's mass plus the task liquid it holds now."""
        weight = load['mass'] * 9.81
        for pour in getattr(self.sim, 'pours', []):
            if pour['source'] == load['body']:
                liquid = pour['liquid']
                weight += liquid.params.density_kg_m3 * 9.81 * liquid.volume
        return load['scale'] * weight

    def _payload_torque(self, arm, load) -> np.ndarray:
        """Arm joint torques holding the payload's weight at its centre of mass (call right after ``bias_torque``,
        whose kinematics are at the measured arm joints)."""
        pose = self.sim.state.body_q.numpy()[load['body']]
        com = pose[:3] + Rotation.from_quat(pose[3:7]).apply(load['com'])
        arm.mj.mj_jac(arm.model, arm.data, arm._jp, arm._jr, com, arm.palm_mj)
        return arm._jp[2, arm.dof] * self.payload_weight(load)

    def _end_arm(self, arm, c, state, reason, **extra):
        # Hold the last commanded palm target in the world frame until the next arm command.
        targeted = c['name'] in ('arm_pose', 'arm_joints')
        # A move with a free turn (``free_axis``) holds the palm where its commanded posture puts it, not the nominal
        # target orientation (the hold would turn the hand back).
        free = c.get('params', {}).get('free_axis') is not None or 'keep' in c
        # A joint-space goal (``goal_q``) holds the palm where its last reference puts it now: its ``p1`` is the palm
        # pose in the world at the command's start, and a goal_q move started on a walk then held a point 1 m behind
        # the stopped robot and dragged the arm back over the shoulder (handover task, realtime 39-41).
        joint_goal = c['name'] == 'arm_joints' and c.get('params', {}).get('goal_q') is not None
        arm.sync()
        # A move ended early by ``pour_stop`` holds where it stopped.
        early = reason == 'pour_target_reached'
        self.hold_pose[c['side']] = ((c['p1'], c['r1']) if targeted and state == 'succeeded' and not free and not joint_goal
                                     and not early
                                     else arm.palm(self.qref[arm.dds]))
        if c.get('params', {}).get('hold') == 'joints':
            # ``hold='joints'``: the arm keeps its joint reference after the command (the hand moves with the body) instead
            # of tracking a world-frame palm pose: the robot drifted 14 cm after walk 1 while the raised empty hand was
            # held in the world, and the arm stretched to an elbow-straight, flipped posture (handover realtime 57).
            self.hold_pose.pop(c['side'], None)
        arm.sync()
        p_meas, r_meas = arm.palm()
        target_p = c.get('p1') if targeted else None
        if c['name'] == 'arm_joints':
            chosen = c.get('chosen')
            if 'keep' in c:
                extra['keep_axis_worst_rad'] = c['keep']['worst_rad']
            extra.update(ik_candidates=len(c['candidates']), duration_s=c.get('duration'), travel_rad=c.get('travel_rad'),
                         chosen_posture=None if chosen is None else chosen['posture'],
                         chosen_q=None if chosen is None else chosen['q'].tolist())
        evidence = dict(measured_palm_position_m=p_meas.tolist(),
                        measured_palm_quat_xyzw=Rotation.from_matrix(r_meas).as_quat().tolist(),
                        max_ik_position_error_m=c.get('max_ik_position_error_m'),
                        max_ik_rotation_error_rad=c.get('max_ik_rotation_error_rad'),
                        arm_q=self.qref[arm.dds].tolist(), contacts=self.hand_contacts()[c['side']], **extra)
        if target_p is not None:
            error = pose_error(c['p1'], c['r1'], p_meas, r_meas)
            evidence.update(position_error_m=float(np.linalg.norm(error[:3])),
                            rotation_error_rad=float(np.linalg.norm(error[3:])))
        if c['name'] == 'twist':
            relative = Rotation.from_matrix(r_meas @ c['r0'].T).as_rotvec()
            evidence['measured_palm_rotation_about_axis_rad'] = float(relative @ c['axis'])
        self._finish(state, reason, **evidence)

    def _heading_pose(self, placement, quat_heading):
        """World palm pose of ``placement`` ([forward, right, world z] from the measured pelvis along its heading) and
        ``quat_heading`` (xyzw, in the heading frame)."""
        q = self.sim.state.joint_q.numpy()
        root = q[self.sim.root_q:self.sim.root_q + 7]
        yaw = float(Rotation.from_quat(root[3:7]).as_euler('xyz')[2])
        forward = np.array([math.cos(yaw), math.sin(yaw)])
        right = np.array([forward[1], -forward[0]])
        xy = root[:2] + float(placement[0]) * forward + float(placement[1]) * right
        return (np.array([xy[0], xy[1], float(placement[2])]),
                Rotation.from_euler('z', yaw).as_matrix() @ Rotation.from_quat(quat_heading).as_matrix())

    def _gaze_angles(self):
        """Head (pitch, yaw) that points the head's +X at the gaze target from the measured torso pose, within the
        joint limits (pitch about the torso's +Y, positive down, then yaw about the pitched +Z)."""
        g = self.gaze
        point = g['point']
        if g['object'] is not None:
            body = self.sim.object_bodies.get(g['object'], [None])[0]
            if body is not None:
                point = self.sim.state.body_q.numpy()[body, :3] + g['offset']
        if point is None:
            return np.array([g['neutral_pitch'], 0.])
        arm = next(iter(self.arms.values()))
        arm.sync()
        model, data = arm.model, arm.data
        if not hasattr(self, '_head_joint'):
            self._head_joint = next(j for j in range(model.njnt) if model.joint(j).name.endswith('head_pitch_joint'))
            self._head_limits = model.jnt_range[[self._head_joint, self._head_joint + 1]].copy()
        body = model.jnt_bodyid[self._head_joint]
        parent = model.body_parentid[body]
        rotation = data.xmat[parent].reshape(3, 3)
        direction = rotation.T @ (np.asarray(point, float) - data.xanchor[self._head_joint])
        direction /= max(np.linalg.norm(direction), 1.e-9)
        pitch = math.atan2(-direction[2], direction[0]) + self.gaze.get('pitch_bias', 0.)
        yaw = math.asin(float(np.clip(direction[1], -1., 1.)))
        margin = .05
        return np.array([np.clip(pitch, self._head_limits[0, 0] + margin, self._head_limits[0, 1] - margin),
                         np.clip(yaw, self._head_limits[1, 0] + margin, self._head_limits[1, 1] - margin)])

    def override(self):
        """Direct arm joint references and feed-forward, plus the head gaze references once a ``look_at`` ran, for the
        worker's LowCmd application (the runtime's gains stay)."""
        parts = []
        if self.engaged and len(self.arm_dds):
            weight = np.ones(len(self.arm_dds))
            for side, rel in self.releasing.items():
                mask = np.isin(self.arm_dds, self.arms[side].dds)
                weight[mask] = 1. - min_jerk((self.sim.elapsed - rel['started']) / rel['ramp'])
            parts.append((self.arm_dds, self.qref[self.arm_dds] + self.integral[self.arm_dds], self.dqref[self.arm_dds],
                          self.tau[self.arm_dds], weight))
        if self.head_active:
            parts.append((self.head_dds, self.head_ref.copy(), np.zeros(2), np.zeros(2), np.ones(2)))
        if not parts:
            return None
        return dict(indices=np.concatenate([x[0] for x in parts]), q=np.concatenate([x[1] for x in parts]),
                    dq=np.concatenate([x[2] for x in parts]), tau=np.concatenate([x[3] for x in parts]),
                    weight=np.concatenate([x[4] for x in parts]))

    def summary(self):
        return dict(history=self.history, max_update_ms=self.max_update_ms, status=self.status,
                    update_ms={k: dict(count=v[0], mean=v[1] / max(v[0], 1), max=v[2], over_5ms=v[3])
                               for k, v in self.update_ms.items()},
                    gravity_compensation=self.gravity, engaged_at_start=self.engaged_at_start,
                    controlled_arms=list(self.arms),
                    engaged_arms=list(self.engaged_sides))


def task_snapshot(sim, server=None, contacts=None) -> dict:
    """Privileged measured snapshot shared by the realtime worker and the offline session."""
    pose = sim.state.body_q.numpy()[sim.root_body]
    up = Rotation.from_quat(pose[3:7]).apply([0., 0., 1.])
    q, qd = sim.bound.body_state(sim.state.joint_q.numpy(), sim.state.joint_qd.numpy())
    displacements = sim.object_displacements()
    snapshot = dict(time_s=float(sim.elapsed), root_pose_world=pose.tolist(), body_q_dds=q.tolist(),
                    body_dq_dds=qd.tolist(), hand_q=sim.bound.hand_state(sim.state.joint_q.numpy()).tolist(),
                    objects={name: dict(pose=value, displacement_m=displacements[name])
                             for name, value in sim.object_poses().items()},
                    screw=sim.screw_states(), pour=sim.pour_states() if getattr(sim, 'pours', None) else {},
                    fallen=bool(up[2] < .6 or pose[2] < .6),
                    pelvis_up_cosine=float(up[2]))
    if server is not None:
        # One contact query for both digit tables (the realtime loop builds a snapshot per recorded sample).
        rows = sim.contacts() if contacts is None else contacts
        snapshot.update(palms=server.measured_palms(), hand_contacts=server.hand_contacts(rows),
                        hand_tip_contacts=server.hand_tip_contacts(rows), skill=server.status)
    return snapshot
