"""Source-derived own-coordinate passive fields for the combined H2 robot.

Named closed-chain output hinges have their own source passive fields that can
be mapped by matching coordinates. Additional motor and rod passives require a
constraint-tangent projection and remain unmodeled. A direct-only profile is
retained for bounded CPU comparisons. Gains, masses and hand targets do not change.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


@dataclass(frozen=True)
class NativeJointPassives:
    profile_id: str
    source_mjcf: str
    source_mjcf_sha256: str
    body_names: tuple[str, ...]
    joint_passives: dict[str, dict[str, float]]
    unresolved_closed_loop: tuple[str, ...]

    @property
    def direct(self):
        """Direct-coordinate subset retained for diagnostic callers."""
        return {name: values for name, values in self.joint_passives.items()
                if name not in self.unresolved_closed_loop}

    def apply_to_builder(self, builder, binding) -> dict:
        """Apply disjoint native scalar fields before solver construction."""
        body_names = tuple(binding.source.body_names)
        if body_names != self.body_names:
            raise ValueError('Passive profile and native DDS body contracts disagree')
        fields = {'armature': 'joint_armature', 'damping': 'joint_damping',
                  'frictionloss': 'joint_friction'}
        changed = {}
        for name, dof in zip(body_names, binding.body_qd_indices):
            if name not in self.joint_passives:
                continue
            before = {}
            for native_name, target_name in fields.items():
                values = getattr(builder, target_name)
                before[native_name] = float(values[int(dof)])
                values[int(dof)] = self.joint_passives[name][native_name]
            changed[name] = {'before': before, 'after': dict(self.joint_passives[name])}
        return dict(profile_id=self.profile_id, source_mjcf=self.source_mjcf,
                    source_mjcf_sha256=self.source_mjcf_sha256,
                    mapped_joint_count=len(changed),
                    direct_joint_count=sum(name not in self.unresolved_closed_loop for name in changed),
                    own_coordinate_joints=changed,
                    mapped_closed_loop_output_joints=[name for name in changed
                                                     if name in self.unresolved_closed_loop],
                    unresolved_closed_loop_joints=list(self.unresolved_closed_loop),
                    scope='Named hinge own-coordinate passive fields only; additional reflected motor/rod terms unmodeled')


def _registered_source(root: Path, relative: str, digest: str) -> Path:
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'Invalid passive-profile source: {relative}')
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f'Passive-profile source SHA256 changed: {relative}')
    return path


def load_native_joint_passives(root: Path, profile_path: Path, body_names) -> NativeJointPassives:
    """Read source field values from the registered pinned native MJCF on CPU."""
    import mujoco

    root = Path(root).resolve()
    definition = json.loads(Path(profile_path).read_text())
    if definition.get('schema_version') != 1 or definition.get('id') not in (
            'native_direct_joint_subset', 'native_logical_hinge_fields'):
        raise ValueError('Unknown H2 passive profile')
    mjcf = _registered_source(root, definition['source_mjcf'], definition['source_mjcf_sha256'])
    config = _registered_source(root, definition['source_sim_config'], definition['source_sim_config_sha256'])
    native = yaml.safe_load(config.read_text())
    names = tuple(body_names)
    if len(names) != 31 or len(set(names)) != 31 or set(names) != set(native['MUJOCO_BODY_JOINT_LOGICAL_NAMES']):
        raise ValueError('Native logical/DDS body names disagree')
    coupled = {name for group in native['MUJOCO_CLOSED_LOOP_TRANSMISSIONS']
               for name in group['output_joints']}
    if not coupled <= set(names):
        raise ValueError('Closed-loop source names are outside the body contract')
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    joint_passives = {}
    for name in names:
        if name in coupled and definition['id'] == 'native_direct_joint_subset':
            continue
        joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint < 0 or model.jnt_type[joint] != mujoco.mjtJoint.mjJNT_HINGE:
            raise ValueError(f'Expected a direct native scalar joint: {name}')
        dof = int(model.jnt_dofadr[joint])
        values = dict(armature=float(model.dof_armature[dof]),
                      damping=float(model.dof_damping[dof]),
                      frictionloss=float(model.dof_frictionloss[dof]))
        if not np.isfinite(list(values.values())).all() or min(values.values()) < 0:
            raise ValueError(f'Invalid native passive fields: {name}')
        joint_passives[name] = values
    return NativeJointPassives(definition['id'], definition['source_mjcf'],
                              definition['source_mjcf_sha256'], names, joint_passives,
                              tuple(name for name in names if name in coupled))


def load_native_direct_passives(root: Path, profile_path: Path, body_names) -> NativeJointPassives:
    """Compatibility entry for the earlier direct-only diagnostic."""
    return load_native_joint_passives(root, profile_path, body_names)
