"""Synchronous Python SONIC for the H2 policy evaluation (the bulb-handover robot must walk with
SONIC's balance, not fall; no motion tokens).

The collection ran the pinned TRACE C++ runtime (upstream/SONIC_unitree_h2, 50 Hz on the wall clock, 500 ms state
timeout), which cannot pause while the evaluation renders and infers. This module reproduces its running-phase tick
in simulation time instead: the encoder observation of an ``h2`` joint reference (mode 0: ten frames at 0.1 s of the
29 policy-order joint positions and velocities and the root orientation relative to the heading alignment of the
first command, src/runtime/include/observations.hpp ``Encoder``), the decoder observation (token + ten ticks of
angular velocity, joint offsets, velocities, previous actions and gravity, ``Decoder``) and the action to DDS targets
(default + scale x clamp(action, +-6), main.cpp ``Tick``). The released ONNX models run in a helper process with
onnxruntime (h2_sonic_ort_server.py). Constants come from the pinned policy_parameters.hpp.

The evaluation feeds the policy's predicted body targets as the reference (as the expert's skill server fed SONIC its
manipulation references); SONIC's legs and waist are executed, the arms keep the policy's targets (the expert's arm
overrides).
"""
from __future__ import annotations

import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
CHECKOUT = ROOT / 'upstream/SONIC_unitree_h2'
# HB_MODELS as h2_sharpa_policy_eval.py (default data/hb_models in this checkout).
ORT_PYTHON = Path(os.environ.get('HB_MODELS') or ROOT / 'data/hb_models') / 'stacks/sonic_ort/.venv/bin/python'
TICK_S = 0.02


def _array(text: str, name: str, kind=float) -> np.ndarray:
    match = re.search(name + r'\s*=\s*\{([^}]+)\}', text)
    if match is None:
        raise ValueError(f'{name} is absent from policy_parameters.hpp')
    values = re.findall(r'-?\d+(?:\.\d+)?', match.group(1))
    return np.asarray([kind(v) for v in values])


class SonicH2:
    """One running SONIC instance (one episode). ``tick(state, reference)`` -> 29 DDS targets for joints 0-28."""

    def __init__(self, checkout: Path = CHECKOUT, ort_python: Path = ORT_PYTHON):
        header = (checkout / 'src/runtime/include/policy_parameters.hpp').read_text()
        self.policy_to_dds = _array(header, 'h2lora_body_to_h2_dds', int)
        self.default = _array(header, 'h2_native_default_angles_policy')
        self.scale = _array(header, 'h2_native_action_scale_policy')
        if (len(self.policy_to_dds) != 29 or sorted(self.policy_to_dds) != list(range(29))
                or len(self.default) != 29 or len(self.scale) != 29):
            raise ValueError('Pinned H2 native policy constants changed')
        self.process = subprocess.Popen(
            [str(ort_python), '-I', '-B', str(Path(__file__).with_name('h2_sonic_ort_server.py')),
             str(checkout / 'models/sonic_h2_released')], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        if self.process.stdout.read(1) != b'R':
            raise RuntimeError('SONIC ONNX server did not start')
        self.last_action = np.zeros(29)
        self.history: list[np.ndarray] = []
        self.alignment = None
        self.token = np.zeros(64, np.float32)

    # -- observations (observations.hpp) -------------------------------------------------------------------------
    @staticmethod
    def _heading(quat_wxyz) -> Rotation:
        w, x, y, z = quat_wxyz
        yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return Rotation.from_euler('z', yaw)

    def encoder_input(self, root_wxyz, positions, velocities, root_reference_wxyz) -> np.ndarray:
        """positions, velocities: (10, 29) policy order at 0.1 s; root_reference_wxyz: (10, 4)."""
        root = Rotation.from_quat(np.roll(np.asarray(root_wxyz, float), -1))
        if self.alignment is None:  # the first command of this producer fixes the heading alignment
            self.alignment = self._heading(root_wxyz) * self._heading(root_reference_wxyz[0]).inv()
        out = np.zeros(1751, np.float32)
        out[0], out[1] = 0., 1.
        out[4:294] = np.asarray(positions, np.float32).reshape(-1)
        out[294:584] = np.asarray(velocities, np.float32).reshape(-1)
        for f in range(10):
            relative = root.inv() * self.alignment * Rotation.from_quat(np.roll(np.asarray(root_reference_wxyz[f], float), -1))
            out[590 + f * 6:596 + f * 6] = relative.as_matrix()[:, :2].reshape(-1)
        return out

    def decoder_rest(self, root_wxyz, angular_velocity_local, q_dds, dq_dds) -> np.ndarray:
        """The decoder input after the token (930): ten ticks of history, the newest last."""
        root = Rotation.from_quat(np.roll(np.asarray(root_wxyz, float), -1))
        gravity = root.inv().apply([0., 0., -1.])
        frame = np.concatenate([angular_velocity_local, np.asarray(q_dds)[self.policy_to_dds] - self.default,
                                np.asarray(dq_dds)[self.policy_to_dds], self.last_action, gravity])
        if not self.history:
            self.history = [frame] * 10
        else:
            self.history = self.history[1:] + [frame]
        h = np.asarray(self.history)
        return np.concatenate([h[:, 0:3].reshape(-1), h[:, 3:32].reshape(-1), h[:, 32:61].reshape(-1),
                               h[:, 61:90].reshape(-1), h[:, 90:93].reshape(-1)]).astype(np.float32)

    # -- one 20 ms tick (main.cpp Tick, running phase) ------------------------------------------------------------
    def tick(self, root_wxyz, angular_velocity_local, q_dds, dq_dds, positions, velocities, root_reference_wxyz):
        encoder = self.encoder_input(root_wxyz, positions, velocities, root_reference_wxyz)
        rest = self.decoder_rest(root_wxyz, angular_velocity_local, q_dds, dq_dds)
        payload = np.concatenate([encoder, rest]).astype('<f4').tobytes()
        self.process.stdin.write(struct.pack('<I', len(payload)) + payload)
        self.process.stdin.flush()
        reply = np.frombuffer(self.process.stdout.read(4 * 93), '<f4')
        self.token, action = reply[:64].copy(), reply[64:].astype(float)
        if not np.isfinite(action).all():
            raise ValueError('non-finite SONIC action')
        self.last_action = np.clip(action, -6., 6.)
        targets = np.zeros(29)
        targets[self.policy_to_dds] = self.default + self.scale * self.last_action
        return targets

    def reference(self, rows_dds: np.ndarray, start_row: float, hz: float = 30.):
        """Ten 0.1 s samples of a 30 Hz DDS body-target sequence from fractional row ``start_row`` (held at the
        last row): (positions, velocities) in policy order."""
        rows = np.asarray(rows_dds, float)[:, :29]
        positions, velocities = [], []
        velocity_rows = np.vstack([np.diff(rows, axis=0) * hz, np.zeros((1, 29))])
        for f in range(10):
            r = min(max(start_row + f * .1 * hz, 0.), len(rows) - 1.)
            lo = int(np.floor(r)); hi = min(lo + 1, len(rows) - 1); u = r - lo
            positions.append(((1 - u) * rows[lo] + u * rows[hi])[self.policy_to_dds])
            velocities.append((velocity_rows[lo] if r < len(rows) - 1 else np.zeros(29))[self.policy_to_dds])
        return np.asarray(positions), np.asarray(velocities)

    def close(self):
        try:
            self.process.stdin.write(struct.pack('<I', 0))
            self.process.stdin.flush()
            self.process.wait(timeout=10)
        except Exception:  # noqa: BLE001
            self.process.kill()
