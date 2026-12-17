"""Controller-driven INSPIRE hand gestures shared by real and simulated hands."""

from __future__ import annotations

from enum import IntEnum
import time

import numpy as np


class HandGestureMode(IntEnum):
    OPEN = -1
    POWER_GRASP = 0
    PINCH = 1
    INDEX_CURL = 2


class ControllerHandModeState:
    """Select left/right gestures from single-button rising edges."""

    def __init__(self, grip_threshold: float = 0.5, transition_duration: float = 1.2):
        self.left_mode = HandGestureMode.OPEN
        self.right_mode = HandGestureMode.OPEN
        self.left_previous_mode = self.left_mode
        self.right_previous_mode = self.right_mode
        self.left_transition_start: float | None = None
        self.right_transition_start: float | None = None
        self.grip_threshold = float(grip_threshold)
        self.transition_duration = float(transition_duration)
        self._previous_inputs = {
            "a": False,
            "b": False,
            "x": False,
            "y": False,
            "left_grip": False,
            "right_grip": False,
        }

    def update(
        self,
        *,
        a_pressed: bool = False,
        b_pressed: bool = False,
        x_pressed: bool = False,
        y_pressed: bool = False,
        left_grip: float = 0.0,
        right_grip: float = 0.0,
        now: float | None = None,
    ) -> bool:
        now = time.monotonic() if now is None else float(now)
        inputs = {
            "a": bool(a_pressed),
            "b": bool(b_pressed),
            "x": bool(x_pressed),
            "y": bool(y_pressed),
            "left_grip": float(left_grip) > self.grip_threshold,
            "right_grip": float(right_grip) > self.grip_threshold,
        }
        changed = False
        if sum(inputs.values()) == 1:
            active = next(name for name, value in inputs.items() if value)
            if not self._previous_inputs[active]:
                mapping = {
                    "a": ("right", HandGestureMode.POWER_GRASP),
                    "b": ("right", HandGestureMode.PINCH),
                    "right_grip": ("right", HandGestureMode.INDEX_CURL),
                    "x": ("left", HandGestureMode.POWER_GRASP),
                    "y": ("left", HandGestureMode.PINCH),
                    "left_grip": ("left", HandGestureMode.INDEX_CURL),
                }
                side, mode = mapping[active]
                changed = self._set_mode(side, mode, now)
        self._previous_inputs = inputs
        return changed

    def _set_mode(self, side: str, mode: HandGestureMode, now: float) -> bool:
        current = getattr(self, f"{side}_mode")
        if current == mode:
            return False
        setattr(self, f"{side}_previous_mode", current)
        setattr(self, f"{side}_mode", mode)
        setattr(self, f"{side}_transition_start", now)
        return True

    def blend(self, side: str, now: float | None = None):
        if side not in {"left", "right"}:
            raise ValueError(f"Unsupported hand side: {side}")
        now = time.monotonic() if now is None else float(now)
        previous = getattr(self, f"{side}_previous_mode")
        current = getattr(self, f"{side}_mode")
        started = getattr(self, f"{side}_transition_start")
        if started is None or self.transition_duration <= 0.0:
            return current, current, 1.0
        alpha = float(np.clip((now - started) / self.transition_duration, 0.0, 1.0))
        return previous, current, alpha


def compute_inspire_normalized_commands(
    state: ControllerHandModeState,
    left_trigger: float,
    right_trigger: float,
    *,
    now: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return hardware-order commands where one is open and zero is closed."""

    def endpoints(mode: HandGestureMode) -> tuple[np.ndarray, np.ndarray]:
        if mode == HandGestureMode.OPEN:
            opened = closed = np.ones(6, dtype=np.float64)
        elif mode == HandGestureMode.POWER_GRASP:
            opened = np.array([1, 1, 1, 1, 1, 0], dtype=np.float64)
            closed = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0], dtype=np.float64)
        elif mode == HandGestureMode.PINCH:
            opened = np.array([0, 0, 0, 1, 0.95, 0], dtype=np.float64)
            closed = np.array([0, 0, 0, 0.5, 0.5, 0], dtype=np.float64)
        elif mode == HandGestureMode.INDEX_CURL:
            opened = np.array([0, 0, 0, 1, 0, 0], dtype=np.float64)
            closed = np.array([0, 0, 0, 0.1, 0, 0], dtype=np.float64)
        else:
            raise ValueError(f"Unsupported hand gesture mode: {mode}")
        return opened, closed

    def for_mode(mode: HandGestureMode, trigger: float) -> np.ndarray:
        opened, closed = endpoints(mode)
        closure = float(np.clip(trigger, 0.0, 1.0))
        return opened + closure * (closed - opened)

    def for_side(side: str, trigger: float) -> np.ndarray:
        previous, current, alpha = state.blend(side, now)
        return for_mode(previous, trigger) + alpha * (
            for_mode(current, trigger) - for_mode(previous, trigger)
        )

    return for_side("left", left_trigger), for_side("right", right_trigger)
