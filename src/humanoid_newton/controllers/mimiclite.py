"""Synchronous adapter using RoboParty's unmodified observations.

Reference: EGalahad/sim2real f22fc8e4a0d9adee1a9ac1c2663bc4c81727586d.
No DDS/network I/O. Units: radians, metres, seconds; quaternions: wxyz.
Only the released pelvis/joint-command ROA contract is supported here.
"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

# Preserve the existing public import used by external experimental scripts.
from .joint_parameters import named_values




class MimicLiteController:
    """One update per 20 ms simulated time; reuse returned target for four ticks."""

    def __init__(self, config_path, joint_names, reference_q, reference_root):
        from sim2real.rl_policy.observations import Observation, ObsGroup
        from sim2real.rl_policy.inference.onnx_module import ONNXModule

        config_path = Path(config_path)
        self.config = cfg = yaml.safe_load(config_path.read_text())
        self.names = list(joint_names)
        self.joint_names_simulation = cfg['joint_names_simulation']
        self.policy_joint_names = cfg['policy_joint_names']
        if len(self.names) != 29 or len(set(self.names)) != 29 or set(self.names) != set(self.policy_joint_names):
            raise ValueError('Expected exactly the 29 named G1 body joints')
        self.order = [self.names.index(n) for n in self.joint_names_simulation]
        self.action_order = [self.policy_joint_names.index(n) for n in self.names]
        self.num_actions = 29
        self.default = named_values(cfg['default_joint_pos'], self.names, default=0.)
        self.kp = named_values(cfg['joint_kp'], self.names)
        self.kd = named_values(cfg['joint_kd'], self.names)
        self.scale = np.asarray(cfg['action_scale'])[self.action_order]
        if self.scale.shape != (29,) or not np.isfinite(self.scale).all() or np.any(self.scale <= 0):
            raise ValueError('Invalid action scale')
        self.reference_q = np.asarray(reference_q, dtype=float)
        self.reference_root = np.asarray(reference_root, dtype=float)
        if (self.reference_q.ndim != 2 or self.reference_q.shape[1] != 29
                or self.reference_root.shape != (len(self.reference_q), 7)
                or len(self.reference_q) < 2
                or not np.isfinite(self.reference_q).all()
                or not np.isfinite(self.reference_root).all()
                or not np.allclose(np.linalg.norm(self.reference_root[:, 3:], axis=1), 1., atol=1e-4)):
            raise ValueError('Invalid 50 Hz reference arrays or non-unit root quaternion')
        supported = {'mimic_lite.ref_body_pos_future_local', 'mimic_lite.ref_root_ori_future_b',
            'mimic_lite.ref_joint_pos_future', 'mimic_lite.root_ang_vel_history',
            'mimic_lite.projected_gravity_history', 'mimic_lite.joint_pos_history',
            'mimic_lite.joint_vel_history', 'mimic_lite.prev_actions'}
        for items in cfg['observation'].values():
            for term in items.values():
                if term['_target_'] not in supported:
                    raise ValueError(f'Unsupported observation: {term}')
                if term['_target_'].endswith('ref_body_pos_future_local') and term.get('body_names') != 'pelvis':
                    raise ValueError('This adapter provides pelvis reference only')
        if cfg['motion']['anchor_body_name'] != 'pelvis' or cfg['motion']['root_body_name'] != 'pelvis':
            raise ValueError('Unsupported reference frame')
        # The released network consumes pelvis and joints, not toe/body FK.
        # Restrict unused motion metadata; do not invent missing toe transforms.
        self.motion_config = {**cfg['motion'], 'body_names': ['pelvis']}
        self.motion_future_steps = np.asarray(cfg['motion']['future_steps'])
        self.motion_joint_names = self.joint_names_simulation
        self.motion_body_names = self.body_names_simulation = ['pelvis']
        self.state_processor = SimpleNamespace(joint_names=self.joint_names_simulation)
        self.groups = {}
        for group, items in cfg['observation'].items():
            funcs = {}
            for key, spec in items.items():
                spec = dict(spec)
                cls = Observation.resolve(spec.pop('_target_'))
                funcs[key] = cls(env=self, **spec)
            self.groups[group] = ObsGroup(group, funcs)
        self.runtime = ONNXModule(str(config_path.with_suffix('.onnx')), providers='cpu')
        self.reset()

    def reset(self):
        self.last_step = None
        self.action = np.zeros(29, dtype=np.float32)
        self.carry = {}

    def step(self, physics_step, q, dq, root_wxyz, angular_velocity_body):
        if (physics_step % 4 or (self.last_step is None and physics_step != 0)
                or (self.last_step is not None and physics_step != self.last_step + 4)):
            raise ValueError('Expected consecutive 50 Hz updates over 200 Hz physics')
        arrays = [np.asarray(v, dtype=float) for v in (q, dq, root_wxyz, angular_velocity_body)]
        if [v.shape for v in arrays] != [(29,), (29,), (4,), (3,)] or not all(np.isfinite(v).all() for v in arrays):
            raise ValueError('Invalid robot observation')
        q, dq, quat, gyro = arrays
        if not np.isclose(np.linalg.norm(quat), 1., atol=1e-4):
            raise ValueError('Non-unit robot quaternion')
        state = self.state_processor
        state.joint_pos, state.joint_vel = q[self.order], dq[self.order]
        state.root_quat_w, state.root_ang_vel_b = quat, gyro
        frames = np.clip(physics_step // 4 + self.motion_future_steps, 0, len(self.reference_q) - 1)
        roots = self.reference_root[frames]
        zeros = np.zeros((1, len(frames), 1, 3))
        self.motion_data = SimpleNamespace(
            joint_pos=self.reference_q[frames][:, self.order][None],
            joint_vel=np.zeros((1, len(frames), 29)),
            body_pos_w=roots[None, :, None, :3], body_quat_w=roots[None, :, None, 3:],
            body_lin_vel_w=zeros, body_ang_vel_w=zeros)
        for group in self.groups.values():
            for term in group.funcs.values():
                if self.last_step is None:
                    term.reset()
                term.update({'action': self.action})
        inputs = {name: group.compute().astype(np.float32) for name, group in self.groups.items()}
        inputs.update(self.carry)
        outputs = self.runtime(inputs)
        self.action = np.asarray(outputs['action'], dtype=np.float32)
        if self.action.shape != (29,) or not np.isfinite(self.action).all():
            raise ValueError('Invalid MimicLite action')
        self.carry = {key[1]: value for key, value in outputs.items() if isinstance(key, tuple) and key[0] == 'next'}
        self.last_step = physics_step
        return self.default + self.action[self.action_order] * self.scale
