"""A30 right-arm IK for a held umbrella (MuJoCo kinematics of the controller MJCF, CPU only).

The umbrella is rigidly related to the right wrist-yaw link by the transform measured in the simulation at the time
of planning (``T_wrist_umbrella``), so the plan follows the actual grasp. The solver moves the right arm's 7 joints
(and optionally the waist pitch) so the umbrella tip reaches a world point with the umbrella axis on a target
direction; damped least squares with joint limits, from the measured posture.
"""
from pathlib import Path

import numpy as np

MJCF_REL = 'assets/robots/g1/collision/g1_29dof_with_inspire_official_hand_sole_outline.xml'
RIGHT_ARM = ['right_shoulder_pitch_joint', 'right_shoulder_roll_joint', 'right_shoulder_yaw_joint',
             'right_elbow_joint', 'right_wrist_roll_joint', 'right_wrist_pitch_joint', 'right_wrist_yaw_joint']
WRIST_BODY = 'right_wrist_yaw_link'


def quat_to_mat(wxyz):
    w, x, y, z = np.asarray(wxyz, float) / np.linalg.norm(wxyz)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def pose_mat(pos, wxyz):
    T = np.eye(4)
    T[:3, :3] = quat_to_mat(wxyz)
    T[:3, 3] = pos
    return T


class UmbrellaArmIK:
    def __init__(self, repo_root, extra_joints=()):
        import mujoco
        self.mj = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(Path(repo_root) / MJCF_REL))
        self.d = mujoco.MjData(self.m)
        self.joints = list(RIGHT_ARM) + list(extra_joints)
        self.jid = [mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joints]
        self.qadr = np.array([self.m.jnt_qposadr[j] for j in self.jid])
        self.dadr = np.array([self.m.jnt_dofadr[j] for j in self.jid])
        self.lo = np.array([self.m.jnt_range[j][0] for j in self.jid]) + 1e-3
        self.hi = np.array([self.m.jnt_range[j][1] for j in self.jid]) - 1e-3
        self.wrist = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, WRIST_BODY)

    def set_state(self, base_pos, base_wxyz, joint_values: dict):
        d = self.d
        d.qpos[:3] = base_pos
        d.qpos[3:7] = base_wxyz
        for name, v in joint_values.items():
            j = self.mj.mj_name2id(self.m, self.mj.mjtObj.mjOBJ_JOINT, name)
            if j >= 0:
                d.qpos[self.m.jnt_qposadr[j]] = v
        self.mj.mj_kinematics(self.m, d); self.mj.mj_comPos(self.m, d)

    def wrist_pose(self):
        T = np.eye(4)
        T[:3, :3] = self.d.xmat[self.wrist].reshape(3, 3)
        T[:3, 3] = self.d.xpos[self.wrist]
        return T

    def umbrella_pose(self, T_wu):
        return self.wrist_pose() @ T_wu

    def q(self):
        return self.d.qpos[self.qadr].copy()

    def solve(self, T_wu, tip_target, axis_target=(0., 0., 1.), iters=200, axis_weight=0.3, damping=0.02,
              q_rest=None, rest_weight=0.0, hook_target=None, hook_weight=0.15, posture=None, posture_weight=None):
        """Return (q for self.joints, tip error m, axis error deg)."""
        mj, m, d = self.mj, self.m, self.d
        axis_target = np.asarray(axis_target, float) / np.linalg.norm(axis_target)
        tip_local = T_wu[:3, 3]                         # umbrella origin = tip, in the wrist frame
        axis_local = T_wu[:3, :3] @ np.array([0, 0, 1.])  # umbrella +z in the wrist frame
        hook_local = T_wu[:3, :3] @ np.array([1., 0, 0])  # umbrella +x: the crook's side
        jacp, jacr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            W = self.wrist_pose()
            tip = W[:3, :3] @ tip_local + W[:3, 3]
            axis = W[:3, :3] @ axis_local
            e_p = np.asarray(tip_target) - tip
            e_r = np.cross(axis, axis_target)
            mj.mj_jac(m, d, jacp, jacr, tip, self.wrist)
            Jp = jacp[:, self.dadr]
            Jr = jacr[:, self.dadr]
            # d(axis)/dq = w x axis -> rotation error drive via cross(axis, target) ~ angular velocity
            J = np.vstack([Jp, axis_weight * Jr])
            e = np.r_[e_p, axis_weight * e_r]
            if hook_target is not None:  # secondary: the crook turned to a horizontal direction (yaw about world z)
                h = W[:3, :3] @ hook_local
                hp = np.array([h[0], h[1], 0.])
                if np.linalg.norm(hp) > 1e-6:
                    hp /= np.linalg.norm(hp)
                    e_h = float(np.cross(hp, np.asarray(hook_target, float))[2])
                    J = np.vstack([J, hook_weight * Jr[2:3]])
                    e = np.r_[e, hook_weight * e_h]
            if q_rest is not None and rest_weight > 0:
                J = np.vstack([J, rest_weight * np.eye(len(self.joints))])
                e = np.r_[e, rest_weight * (np.asarray(q_rest) - self.q())]
            if posture is not None and posture_weight is not None:  # per-joint pull (e.g. the wrist towards straight)
                pw = np.asarray(posture_weight, float)
                J = np.vstack([J, np.diag(pw)])
                e = np.r_[e, pw * (np.asarray(posture, float) - self.q())]
            dq = J.T @ np.linalg.solve(J @ J.T + damping ** 2 * np.eye(len(e)), e)
            dq = np.clip(dq, -0.1, 0.1)
            qn = np.clip(self.q() + dq, self.lo, self.hi)
            d.qpos[self.qadr] = qn
            mj.mj_kinematics(m, d); mj.mj_comPos(m, d)
        W = self.wrist_pose()
        tip = W[:3, :3] @ tip_local + W[:3, 3]
        axis = W[:3, :3] @ axis_local
        ang = float(np.degrees(np.arccos(np.clip(axis @ axis_target, -1, 1))))
        return self.q(), float(np.linalg.norm(np.asarray(tip_target) - tip)), ang

    def tip_and_axis(self, T_wu):
        U = self.umbrella_pose(T_wu)
        return U[:3, 3].copy(), U[:3, 2].copy()
