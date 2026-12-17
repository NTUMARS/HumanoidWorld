"""ScaleBFM adapter for synchronous 200 Hz physics / 50 Hz policy updates.

Uses EGalahad/sim2real observations without modification. Reference FK runs on
the caller's MuJoCo model on CPU; dynamics remain owned by Newton. Positions
are metres, joints radians, angular velocity body-frame rad/s, quaternions wxyz.
Only the released whole-body mode (7) is supported. Local and global tracking
use the upstream observation core without changing model weights.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

from .joint_parameters import named_values


class ScaleBFMController:
    """Return named joint targets from finite 50 Hz root/joint reference arrays."""

    def __init__(self, config_path: Path, joint_names: list[str],
                 reference_q: np.ndarray, reference_root: np.ndarray,
                 reference_model, *, reference_forcing: bool = True,
                 reference_body_pos: np.ndarray | None = None,
                 reference_body_quat: np.ndarray | None = None) -> None:
        import mujoco
        from sim2real.rl_policy.observations import Observation, ObsGroup
        from sim2real.rl_policy.inference.onnx_module import ONNXModule

        config_path = Path(config_path)
        self.config = cfg = yaml.safe_load(config_path.read_text())
        self.names = list(joint_names)
        self.policy_joint_names = cfg['policy_joint_names']
        if (len(self.names) != 29 or len(set(self.names)) != 29
                or len(self.policy_joint_names) != 29
                or set(self.names) != set(self.policy_joint_names)):
            raise ValueError('Expected exactly the 29 named G1 body joints')
        self.action_order = [self.policy_joint_names.index(n) for n in self.names]
        self.default = named_values(cfg['default_joint_pos'], self.names)
        self.kp = named_values(cfg['joint_kp'], self.names)
        self.kd = named_values(cfg['joint_kd'], self.names)
        self.scale = named_values(cfg['action_scale'], self.names)
        if np.any(self.scale <= 0) or np.any(self.kp <= 0) or np.any(self.kd < 0):
            raise ValueError('Invalid ScaleBFM gains or action limits')
        self.reference_q = np.asarray(reference_q, dtype=float).copy()
        self.reference_forcing = reference_forcing
        if not isinstance(reference_forcing, bool):
            raise ValueError('reference_forcing must be a bool')
        roots = np.asarray(reference_root, dtype=float)
        if (self.reference_q.ndim != 2 or self.reference_q.shape[1] != 29
                or len(self.reference_q) < 2 or roots.shape != (len(self.reference_q), 7)
                or not np.isfinite(self.reference_q).all() or not np.isfinite(roots).all()
                or not np.allclose(np.linalg.norm(roots[:, 3:], axis=1), 1., atol=1e-4)):
            raise ValueError('Invalid 50 Hz reference arrays or root quaternions')
        self.motion_future_steps = np.asarray(cfg['motion']['future_steps'], dtype=int)
        if not np.array_equal(self.motion_future_steps, np.arange(6)):
            raise ValueError('Expected released six-frame reference context')
        if cfg['motion']['motion_dt_s'] != .02:
            raise ValueError('Expected 50 Hz reference')
        self.state_processor = SimpleNamespace(joint_names=self.names)
        self.groups = {}
        common = None
        for group, items in cfg['observation'].items():
            funcs = {}
            for key, spec in items.items():
                spec = dict(spec)
                target = spec.pop('_target_')
                if target != 'scalebfm.scalebfm_' + group or key != group:
                    raise ValueError('Unsupported ScaleBFM observation contract')
                if (spec['control_mode'] != 7 or spec['reference_forcing'] is not True
                        or spec['action_names'] != self.policy_joint_names):
                    raise ValueError('Expected released whole-body action contract')
                spec['reference_forcing'] = reference_forcing
                if common is not None and spec != common:
                    raise ValueError('ScaleBFM observation groups must share one history')
                common = spec.copy()
                funcs[key] = Observation.resolve(target)(env=self, **spec)
            self.groups[group] = ObsGroup(group, funcs)
        if common is None:
            raise ValueError('Missing observations')
        self.motion_body_names = common['selected_body_names']
        if self.motion_body_names[0] != 'pelvis':
            raise ValueError('Expected pelvis reference anchor')
        model = reference_model
        body_ids = [model.body(n).id for n in self.motion_body_names]
        joints = [model.joint(n).id for n in self.names]
        if any(model.jnt_type[i] != mujoco.mjtJoint.mjJNT_HINGE for i in joints):
            raise ValueError('Expected scalar hinge body joints')
        q_indices = model.jnt_qposadr[joints]
        pelvis_id = model.body('pelvis').id
        free = [i for i in range(model.njnt) if model.jnt_bodyid[i] == pelvis_id
                and model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
        if len(free) != 1:
            raise ValueError('Expected one free pelvis joint for reference FK')
        root_index = model.jnt_qposadr[free[0]]
        if (reference_body_pos is None) != (reference_body_quat is None):
            raise ValueError('Reference body positions and quaternions must be supplied together')
        if reference_body_pos is not None:
            body_names = cfg['observation']['root_quat_buffer']['root_quat_buffer']['body_names']
            selected = [body_names.index(name) for name in self.motion_body_names]
            positions = np.asarray(reference_body_pos, dtype=float)
            quaternions = np.asarray(reference_body_quat, dtype=float)
            if (positions.shape != (len(roots), len(body_names), 3)
                    or quaternions.shape != (len(roots), len(body_names), 4)
                    or not np.isfinite(positions).all() or not np.isfinite(quaternions).all()
                    or not np.allclose(np.linalg.norm(quaternions, axis=-1), 1., atol=1e-3)):
                raise ValueError('Invalid official 50 Hz body reference arrays')
            self.reference_pos = positions[:, selected].copy()
            self.reference_quat = quaternions[:, selected].copy()
        else:
            data = mujoco.MjData(model)
            self.reference_pos = np.empty((len(roots), len(body_ids), 3))
            self.reference_quat = np.empty((len(roots), len(body_ids), 4))
            for i, (q, root) in enumerate(zip(self.reference_q, roots, strict=True)):
                data.qpos[q_indices] = q
                data.qpos[root_index:root_index + 7] = root
                mujoco.mj_kinematics(model, data)
                self.reference_pos[i] = data.xpos[body_ids]
                self.reference_quat[i] = data.xquat[body_ids]
        self.runtime = ONNXModule(str(config_path.with_suffix('.onnx')), providers='cpu')
        if set(self.runtime.in_keys) != set(self.groups):
            raise ValueError('ONNX input bindings do not match configuration')
        self.reset()

    def reset(self) -> None:
        """Clear policy history; next update must start at physics step zero."""
        self.last_step = None
        self.total_inference_cnt = 0
        self.action = np.zeros(29, dtype=np.float32)
        self.root_origin_xy = None

    def step(self, physics_step: int, q: np.ndarray, dq: np.ndarray,
             root_wxyz: np.ndarray, angular_velocity_body: np.ndarray,
             root_xyz: np.ndarray | None = None) -> np.ndarray:
        """Consume one state snapshot; output follows constructor joint order."""
        if (not isinstance(physics_step, (int, np.integer)) or physics_step % 4
                or (self.last_step is None and physics_step != 0)
                or (self.last_step is not None and physics_step != self.last_step + 4)):
            raise ValueError('Expected consecutive 50 Hz updates over 200 Hz physics')
        arrays = [np.asarray(v, dtype=float) for v in (q, dq, root_wxyz, angular_velocity_body)]
        if ([v.shape for v in arrays] != [(29,), (29,), (4,), (3,)]
                or not all(np.isfinite(v).all() for v in arrays)
                or not np.isclose(np.linalg.norm(arrays[2]), 1., atol=1e-4)):
            raise ValueError('Invalid robot observation or non-unit quaternion')
        state = self.state_processor
        state.joint_pos, state.joint_vel, state.root_quat_w, state.root_ang_vel_b = arrays
        if not self.reference_forcing:
            if root_xyz is None:
                raise ValueError('Global tracking requires measured root_xyz')
            position = np.asarray(root_xyz, dtype=float)
            if position.shape != (3,) or not np.isfinite(position).all():
                raise ValueError('Invalid measured root_xyz')
            if self.root_origin_xy is None:
                self.root_origin_xy = position[:2].copy()
            state.root_pos_w = np.array([
                *(position[:2] - self.root_origin_xy), position[2],
            ], dtype=np.float32)
        frames = np.minimum(physics_step // 4 + self.motion_future_steps, len(self.reference_q) - 1)
        self.motion_data = SimpleNamespace(body_pos_w=self.reference_pos[frames][None],
                                          body_quat_w=self.reference_quat[frames][None])
        # All nine terms share one upstream core. Reset/update it exactly once;
        # the shared payload and inference counter guard against repeated rolls.
        cores = {id(term.core): term.core for group in self.groups.values()
                 for term in group.funcs.values()}
        payload = {'action': self.action}
        for core in cores.values():
            if self.last_step is None:
                core.reset()
            core.update_once(payload)
        inputs = {name: group.compute() for name, group in self.groups.items()}
        outputs = self.runtime(inputs)
        action = np.asarray(outputs['action'], dtype=np.float32)
        if action.shape != (29,) or not np.isfinite(action).all():
            raise ValueError('Invalid ScaleBFM action')
        # Match upstream base_policy: raw action feeds both history and targets.
        # Its exported YAML clip_actions value is not applied by that runtime.
        self.action = action
        self.last_step = physics_step
        self.total_inference_cnt += 1
        return self.default + self.action[self.action_order] * self.scale
