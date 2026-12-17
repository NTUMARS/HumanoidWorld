"""Dependency-free wire types for the official sim2real tracking Robot I/O.

The policy runtime stays in its own environment.  Newton only shares these
small loopback ZMQ messages with it, so Isaac Lab never needs to import the
``sim2real`` package or ONNX Runtime.

Wire compatibility is pinned to EGalahad/sim2real's ``LowStateMessage``,
``LowCmdMessage``, ``PicoControllerStateMessage`` and ``HandGripMessage``.
"""
from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np


G1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
    "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)

PORTS = dict(motion=28701, low_state=5590, low_cmd=5591,
             pico_controller=5592, hand_grip=5593)

_UINT32 = struct.Struct("<I")
_LOW_STATE_HEADER = struct.Struct("<III")
_COMMAND_FOOTER = struct.Struct("<QQ")
_PICO_CONTROLLER = struct.Struct("<QBBBB")
_HAND_GRIP = struct.Struct("<Qff")


def _float_vector(value, name: str, *, length: int | None = None) -> np.ndarray:
    result = np.asarray(value, dtype=np.float32).reshape(-1)
    if length is not None and result.size != length:
        raise ValueError(f"{name} must contain {length} values, got {result.size}")
    if not np.isfinite(result).all():
        raise ValueError(f"{name} contains non-finite values")
    return result.copy()


@dataclass(frozen=True)
class LowCommand:
    q_target: np.ndarray
    dq_target: np.ndarray
    tau_ff: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    source_time_ns: int | None = None
    sequence: int = 0

    def __post_init__(self) -> None:
        arrays = tuple(_float_vector(getattr(self, field), field)
                       for field in ("q_target", "dq_target", "tau_ff", "kp", "kd"))
        count = arrays[0].size
        if count == 0 or any(array.size != count for array in arrays[1:]):
            raise ValueError("LowCommand arrays must have the same non-zero length")
        if self.source_time_ns is not None and not 0 <= int(self.source_time_ns) < 2**64:
            raise ValueError("source_time_ns must fit uint64")
        if not 0 <= int(self.sequence) < 2**64:
            raise ValueError("sequence must fit uint64")
        for field, array in zip(("q_target", "dq_target", "tau_ff", "kp", "kd"), arrays,
                                strict=True):
            object.__setattr__(self, field, array)

    def to_bytes(self) -> bytes:
        payload = _UINT32.pack(self.q_target.size)
        payload += b"".join(array.tobytes() for array in (
            self.q_target, self.dq_target, self.tau_ff, self.kp, self.kd))
        if self.source_time_ns is not None:
            payload += _COMMAND_FOOTER.pack(int(self.source_time_ns), int(self.sequence))
        return payload

    @classmethod
    def from_bytes(cls, data: bytes) -> "LowCommand":
        if len(data) < _UINT32.size:
            raise ValueError("LowCommand data is too short")
        (count,) = _UINT32.unpack_from(data)
        segment = count * np.dtype(np.float32).itemsize
        payload_size = _UINT32.size + 5 * segment
        if len(data) not in (payload_size, payload_size + _COMMAND_FOOTER.size):
            raise ValueError("LowCommand has an invalid payload size")
        arrays = []
        offset = _UINT32.size
        for _ in range(5):
            arrays.append(np.frombuffer(data, dtype="<f4", count=count, offset=offset).copy())
            offset += segment
        if len(data) == payload_size:
            return cls(*arrays)
        source_time_ns, sequence = _COMMAND_FOOTER.unpack_from(data, offset)
        return cls(*arrays, source_time_ns=source_time_ns, sequence=sequence)


@dataclass(frozen=True)
class LowState:
    quaternion_wxyz: np.ndarray
    gyroscope_xyz: np.ndarray
    joint_positions: np.ndarray
    joint_velocities: np.ndarray
    joint_torques: np.ndarray | None = None
    tick_ms: int = 0

    def __post_init__(self) -> None:
        quaternion = _float_vector(self.quaternion_wxyz, "quaternion_wxyz", length=4)
        gyroscope = _float_vector(self.gyroscope_xyz, "gyroscope_xyz", length=3)
        positions = _float_vector(self.joint_positions, "joint_positions")
        velocities = _float_vector(self.joint_velocities, "joint_velocities", length=positions.size)
        torques = (None if self.joint_torques is None else
                   _float_vector(self.joint_torques, "joint_torques", length=positions.size))
        if positions.size == 0:
            raise ValueError("LowState must contain joints")
        if not 0 <= int(self.tick_ms) < 2**32:
            raise ValueError("tick_ms must fit uint32")
        object.__setattr__(self, "quaternion_wxyz", quaternion)
        object.__setattr__(self, "gyroscope_xyz", gyroscope)
        object.__setattr__(self, "joint_positions", positions)
        object.__setattr__(self, "joint_velocities", velocities)
        object.__setattr__(self, "joint_torques", torques)

    def to_bytes(self) -> bytes:
        arrays = [self.quaternion_wxyz, self.gyroscope_xyz,
                  self.joint_positions, self.joint_velocities]
        if self.joint_torques is not None:
            arrays.append(self.joint_torques)
        return (_LOW_STATE_HEADER.pack(self.joint_positions.size, int(self.tick_ms),
                                       int(self.joint_torques is not None))
                + b"".join(array.tobytes() for array in arrays))

    @classmethod
    def from_bytes(cls, data: bytes) -> "LowState":
        if len(data) < _LOW_STATE_HEADER.size:
            raise ValueError("LowState data is too short")
        count, tick_ms, has_torque = _LOW_STATE_HEADER.unpack_from(data)
        if has_torque not in (0, 1):
            raise ValueError("LowState has an invalid torque flag")
        float_count = 7 + 2 * count + has_torque * count
        expected = _LOW_STATE_HEADER.size + float_count * np.dtype(np.float32).itemsize
        if len(data) != expected:
            raise ValueError("LowState has an invalid payload size")
        values = np.frombuffer(data, dtype="<f4", offset=_LOW_STATE_HEADER.size).copy()
        offset = 0
        quaternion, offset = values[offset:offset + 4], offset + 4
        gyroscope, offset = values[offset:offset + 3], offset + 3
        positions, offset = values[offset:offset + count], offset + count
        velocities, offset = values[offset:offset + count], offset + count
        torques = values[offset:offset + count] if has_torque else None
        return cls(quaternion, gyroscope, positions, velocities, torques, tick_ms)


@dataclass(frozen=True)
class PicoControllerState:
    timestamp_ns: int
    a: bool
    b: bool
    x: bool
    y: bool

    @classmethod
    def from_bytes(cls, data: bytes) -> "PicoControllerState":
        if len(data) != _PICO_CONTROLLER.size:
            raise ValueError("PicoControllerState has an invalid payload size")
        timestamp_ns, a, b, x, y = _PICO_CONTROLLER.unpack(data)
        return cls(timestamp_ns, bool(a), bool(b), bool(x), bool(y))


@dataclass(frozen=True)
class HandGrip:
    timestamp_ns: int
    left: float
    right: float

    @classmethod
    def from_bytes(cls, data: bytes) -> "HandGrip":
        if len(data) != _HAND_GRIP.size:
            raise ValueError("HandGrip has an invalid payload size")
        timestamp_ns, left, right = _HAND_GRIP.unpack(data)
        values = np.asarray((left, right), dtype=float)
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError("HandGrip values must be finite and within [0, 1]")
        return cls(timestamp_ns, float(left), float(right))
