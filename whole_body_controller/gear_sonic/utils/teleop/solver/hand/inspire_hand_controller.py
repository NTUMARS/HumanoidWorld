"""DDS controller for six-axis INSPIRE hands.

The preferred DFX transport uses Unitree's standard ``MotorCmds_`` message and
therefore works without the vendor INSPIRE Python SDK.  FTP transport remains
available when ``inspire_dds`` is installed or discoverable through
``INSPIRE_HAND_SDK_ROOT``.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
import time

import numpy as np

INSPIRE_NUM_MOTORS = 6
# Simulation joint limits (rad) in hardware order: little, ring, middle, index, thumb bend, thumb rotation.
# From the official INSPIRE-ROBOTS RH56DFX URDF (vendor package 2026-10-14): 0 = open, upper = closed,
# matching g1_29dof_with_inspire_official_hand.xml. The real hand receives normalized values only.
INSPIRE_JOINT_RANGES = (
    (0.0, 1.344277),
    (0.0, 1.344277),
    (0.0, 1.344277),
    (0.0, 1.344277),
    (0.0, 0.523477),
    (0.0, 1.310384),
)


def get_inspire_hand_transport_mode(*, hand_sim: bool, transport: str | None = None) -> str:
    """Return and validate the requested INSPIRE DDS transport."""
    del hand_sim
    normalized = "DFX" if transport is None else transport.strip().upper()
    if normalized not in {"DFX", "FTP"}:
        raise ValueError(f"Unsupported INSPIRE hand transport: {transport}")
    return normalized


def _normalized_to_radians(value: float, lower: float, upper: float) -> float:
    """Convert INSPIRE normalized convention (1=open) to joint radians."""
    value = float(np.clip(value, 0.0, 1.0))
    return upper - value * (upper - lower)


def _validated_command(command, *, name: str) -> np.ndarray:
    result = np.asarray(command, dtype=np.float64)
    if result.shape != (INSPIRE_NUM_MOTORS,):
        raise ValueError(f"{name} must have shape ({INSPIRE_NUM_MOTORS},), got {result.shape}")
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} contains non-finite values")
    return np.clip(result, 0.0, 1.0)


def _enable_optional_ftp_sdk_path() -> None:
    sdk_root = os.environ.get("INSPIRE_HAND_SDK_ROOT")
    if not sdk_root:
        return
    path = Path(sdk_root).expanduser().resolve()
    if not path.is_dir():
        raise FileNotFoundError(f"INSPIRE_HAND_SDK_ROOT does not exist: {path}")
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


class InspireHandController:
    """Publish normalized left/right INSPIRE commands at a fixed rate."""

    def __init__(self, mode: str = "DFX", fps: float = 50.0, sim: bool = False):
        self.mode = get_inspire_hand_transport_mode(hand_sim=sim, transport=mode)
        self.fps = float(fps)
        if self.fps <= 0.0:
            raise ValueError("fps must be positive")
        self.sim = bool(sim)
        self._left_command = np.ones(INSPIRE_NUM_MOTORS, dtype=np.float64)
        self._right_command = np.ones(INSPIRE_NUM_MOTORS, dtype=np.float64)
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._running = threading.Event()
        self._publisher = None
        self._left_publisher = None
        self._right_publisher = None

    def _init_dds(self) -> None:
        if self._publisher is not None or self._left_publisher is not None:
            return

        from unitree_sdk2py.core.channel import ChannelPublisher

        if self.mode == "DFX":
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_

            self._publisher = ChannelPublisher("rt/inspire/cmd", MotorCmds_)
            self._publisher.Init()
            return

        _enable_optional_ftp_sdk_path()
        try:
            from inspire_dds import inspire_hand_ctrl
        except ImportError as exc:
            raise ImportError(
                "FTP transport requires inspire_dds. Install the INSPIRE SDK or set "
                "INSPIRE_HAND_SDK_ROOT; alternatively use --inspire-transport dfx."
            ) from exc
        self._left_publisher = ChannelPublisher("rt/inspire_hand/ctrl/l", inspire_hand_ctrl)
        self._right_publisher = ChannelPublisher("rt/inspire_hand/ctrl/r", inspire_hand_ctrl)
        self._left_publisher.Init()
        self._right_publisher.Init()

    def update_normalized_commands(self, left_command, right_command) -> None:
        left = _validated_command(left_command, name="left_command")
        right = _validated_command(right_command, name="right_command")
        with self._lock:
            self._left_command = left
            self._right_command = right

    def start(self) -> None:
        if self._thread is not None:
            return
        self._init_dds()
        self._running.set()
        self._thread = threading.Thread(
            target=self._control_loop,
            name="inspire-hand-dds",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _control_loop(self) -> None:
        period = 1.0 / self.fps
        while self._running.is_set():
            started = time.monotonic()
            with self._lock:
                left = self._left_command.copy()
                right = self._right_command.copy()
            self._send_command(left, right)
            time.sleep(max(0.0, period - (time.monotonic() - started)))

    def _send_command(self, left: np.ndarray, right: np.ndarray) -> None:
        if self.mode == "DFX":
            self._send_dfx(left, right)
        else:
            self._send_ftp(left, right)

    def _send_dfx(self, left: np.ndarray, right: np.ndarray) -> None:
        from unitree_sdk2py.idl.default import unitree_go_msg_dds__MotorCmd_
        from unitree_sdk2py.idl.unitree_go.msg.dds_ import MotorCmds_

        message = MotorCmds_()
        message.cmds = [unitree_go_msg_dds__MotorCmd_() for _ in range(12)]
        # Same normalized message in sim and on the robot; the sim bridge converts to radians.
        for index in range(INSPIRE_NUM_MOTORS):
            message.cmds[index].q = float(right[index])
            message.cmds[6 + index].q = float(left[index])
        self._publisher.Write(message)

    def _send_ftp(self, left: np.ndarray, right: np.ndarray) -> None:
        from inspire_dds import inspire_hand_ctrl

        def make_message(command: np.ndarray):
            return inspire_hand_ctrl(
                pos_set=[0] * INSPIRE_NUM_MOTORS,
                angle_set=[int(value * 1000) for value in command],
                force_set=[0] * INSPIRE_NUM_MOTORS,
                speed_set=[0] * INSPIRE_NUM_MOTORS,
                mode=0b0001,
            )

        self._left_publisher.Write(make_message(left))
        self._right_publisher.Write(make_message(right))
