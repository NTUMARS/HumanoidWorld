"""The real robot's 7D virtual hand -> Inspire DFX6 command conversion, for simulated closed-loop policy tests.

`G1ToInspireHandConverter` is copied verbatim from GR00T-WholeBodyControl gear_sonic/scripts/run_vla_inference.py
(the `--hand-backend dfx` path the real G1 uses for dfx78 policies: 64-d SONIC token plus a 7D
virtual hand per side). This repository's whole_body_controller copy predates it; its G1GripperInverseKinematicsSolver
is byte-identical. Output: normalized DFX6 command in hardware order (pinky, ring, middle, index, thumb bend, thumb
rotation; 1 open), as published on rt/inspire/cmd.
"""
from typing import Literal

import numpy as np

from gear_sonic.utils.teleop.solver.hand.g1_gripper_ik_solver import G1GripperInverseKinematicsSolver


class G1ToInspireHandConverter:
    """Convert the policy's 7D virtual hand target to the collected DFX 6D convention."""

    def __init__(self):
        self._templates = {
            side: self._build_templates(side) for side in ("left", "right")
        }
        self._last_mode = {"left": None, "right": None}
        self._last_info = {"left": None, "right": None}

    @staticmethod
    def _thumb_rotation_min_q(side: str) -> float:
        return -0.5 if side == "left" else 0.5

    @classmethod
    def _non_index_prefold_q(cls, side: str, middle_close: np.ndarray) -> np.ndarray:
        q_desired = np.zeros(7, dtype=np.float64)
        q_desired[0] = cls._thumb_rotation_min_q(side)
        q_desired[3:] = middle_close[3:]
        return q_desired

    @staticmethod
    def _command_profiles() -> dict[str, tuple[np.ndarray, np.ndarray]]:
        # DFX normalized convention used during collection: 1.0=open, 0.0=closed.
        return {
            "open": (
                np.array([1, 1, 1, 1, 1, 0], dtype=np.float64),
                np.array([1, 1, 1, 1, 1, 0], dtype=np.float64),
            ),
            "power_grasp": (
                np.array([1, 1, 1, 1, 1, 0], dtype=np.float64),
                np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0], dtype=np.float64),
            ),
            "pinch": (
                np.array([0, 0, 0, 1, 0.95, 0], dtype=np.float64),
                np.array([0, 0, 0, 0.5, 0.5, 0], dtype=np.float64),
            ),
            "index_curl": (
                np.array([0, 0, 0, 1, 0, 0], dtype=np.float64),
                np.array([0, 0, 0, 0.1, 0, 0], dtype=np.float64),
            ),
        }

    @classmethod
    def _build_templates(cls, side: str) -> list[dict[str, object]]:
        solver = G1GripperInverseKinematicsSolver(side=side)
        middle_close = np.asarray(solver._get_middle_close_q_desired(), dtype=np.float64)
        index_close = np.asarray(solver._get_index_close_q_desired(), dtype=np.float64)
        commands = cls._command_profiles()
        open_q = np.zeros(7, dtype=np.float64)
        power_pre_q = np.zeros(7, dtype=np.float64)
        power_pre_q[0] = cls._thumb_rotation_min_q(side)
        power_closed_q = middle_close.copy()
        power_closed_q[0] = cls._thumb_rotation_min_q(side)
        pinch_pre_q = cls._non_index_prefold_q(side, middle_close)
        pinch_closed_q = pinch_pre_q.copy()
        pinch_closed_q[1:3] = index_close[1:3]
        index_pre_q = cls._non_index_prefold_q(side, middle_close)
        index_pre_q[0] = index_close[0]
        index_closed_q = index_pre_q.copy()
        index_closed_q[1:3] = index_close[1:3]
        joint_profiles = {
            "open": (open_q, open_q),
            "power_grasp": (power_pre_q, power_closed_q),
            "pinch": (pinch_pre_q, pinch_closed_q),
            "index_curl": (index_pre_q, index_closed_q),
        }
        return [
            {
                "name": name,
                "pre_q": joint_profiles[name][0],
                "closed_q": joint_profiles[name][1],
                "pre_cmd": commands[name][0],
                "closed_cmd": commands[name][1],
            }
            for name in ("open", "power_grasp", "pinch", "index_curl")
        ]

    @staticmethod
    def _project(q: np.ndarray, template: dict[str, object]) -> tuple[float, float]:
        pre_q = np.asarray(template["pre_q"], dtype=np.float64)
        closed_q = np.asarray(template["closed_q"], dtype=np.float64)
        delta = closed_q - pre_q
        denominator = float(np.dot(delta, delta))
        closure = (
            0.0
            if denominator < 1e-12
            else float(np.clip(np.dot(q - pre_q, delta) / denominator, 0.0, 1.0))
        )
        error = float(np.linalg.norm(q - (pre_q + closure * delta)))
        return error, closure

    def convert(
        self,
        hand_joints: np.ndarray,
        side: Literal["left", "right"],
        source_order: Literal["group", "actuated"] = "group",
    ) -> np.ndarray:
        # GR00T and the modified step-8430 FastWAM output group order
        # [index0, index1, middle0, middle1, thumb0, thumb1, thumb2]. The
        # recorded teleop hand fields and safe-pose IK use actuated order [thumb0, thumb1,
        # thumb2, index0, index1, middle0, middle1]. Templates use the latter.
        q = np.asarray(hand_joints, dtype=np.float64).reshape(7)
        if source_order == "group":
            q = q[[4, 5, 6, 0, 1, 2, 3]]
        elif source_order != "actuated":
            raise ValueError(f"Unsupported hand action order: {source_order}")
        candidates = [
            (*self._project(q, template), template) for template in self._templates[side]
        ]
        minimum_error = min(error for error, _closure, _template in candidates)
        tied = [item for item in candidates if item[0] <= minimum_error + 1e-5]
        selected = tied[0]
        previous_mode = self._last_mode[side]
        if previous_mode is not None:
            selected = next(
                (item for item in tied if item[2]["name"] == previous_mode), selected
            )
        error, closure, template = selected
        del error
        self._last_mode[side] = str(template["name"])
        pre_cmd = np.asarray(template["pre_cmd"], dtype=np.float64)
        closed_cmd = np.asarray(template["closed_cmd"], dtype=np.float64)
        command = np.clip(pre_cmd + closure * (closed_cmd - pre_cmd), 0.0, 1.0)
        self._last_info[side] = (self._last_mode[side], closure, command.copy())
        return command

    def debug_summary(self) -> str:
        def describe(side: str) -> str:
            info = self._last_info[side]
            if info is None:
                return "none"
            mode, closure, command = info
            return f"{mode} c={closure:.2f} dfx={np.round(command, 3).tolist()}"

        return f"L {describe('left')} | R {describe('right')}"
