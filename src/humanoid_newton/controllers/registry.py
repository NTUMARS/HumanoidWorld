"""Lazy construction of optional synchronous reference-tracking controllers.

SONIC owns a separate process/DDS lifecycle and is not a synchronous backend.
Importing this module loads no policy, simulation, GPU or network runtime.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np


class ReferenceController(Protocol):
    """29 named joints; rad, rad/s; root quaternion wxyz; body angular velocity.

    Call step every four 200 Hz physics ticks. Output is a position target in
    constructor joint order. The caller owns PD actuation, hands and physics.
    Reset clears policy history; restart step numbering at zero afterwards.
    """

    kp: np.ndarray
    kd: np.ndarray
    reference_q: np.ndarray
    reference_root: np.ndarray

    def reset(self) -> None: ...

    def step(self, physics_step: int, q: np.ndarray, dq: np.ndarray,
             root_wxyz: np.ndarray, angular_velocity_body: np.ndarray) -> np.ndarray: ...


@dataclass(frozen=True)
class ControllerSpec:
    """Installed artifact location and supported reference-update contract."""

    name: str
    config_relative_path: str
    supports_online_reference: bool
    requires_reference_model: bool


_SPECS = (
    ControllerSpec('mimiclite_roa', 'cache/mimiclite_models/roa/policy.yaml', True, False),
    ControllerSpec('scalebfm_m', 'cache/scalebfm_models/m/policy.yaml', False, True),
    ControllerSpec('scalebfm_xl', 'cache/scalebfm_models/xl/policy.yaml', False, True),
)
CONTROLLER_NAMES = tuple(spec.name for spec in _SPECS)


def controller_spec(name: str) -> ControllerSpec:
    """Reject unsupported backends instead of silently selecting another one."""
    for spec in _SPECS:
        if spec.name == name:
            return spec
    raise ValueError(f'Unsupported synchronous controller: {name}; expected {CONTROLLER_NAMES}')


def create_reference_controller(name: str, config_path: Path, joint_names: list[str],
                                reference_q: np.ndarray, reference_root: np.ndarray,
                                *, reference_model=None) -> ReferenceController:
    """Create one adapter; dependency loading stays inside the selected backend."""
    spec = controller_spec(name)
    if spec.requires_reference_model and reference_model is None:
        raise ValueError(f'{name} requires a MuJoCo reference model for reference FK')
    if spec.name == 'mimiclite_roa':
        from .mimiclite import MimicLiteController
        return MimicLiteController(config_path, joint_names, reference_q, reference_root)
    from .scalebfm import ScaleBFMController
    return ScaleBFMController(config_path, joint_names, reference_q, reference_root, reference_model)
