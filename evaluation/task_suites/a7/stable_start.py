"""B6 ready-start criteria applied to measurements on the B4 simulation clock."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


STABLE_FRAMES = 5
# humanoid-benchmark/b6-pedal-bin-expert-v5@9f4c91db, meta/cutpoints.jsonl.
LIMITS = {
    "max_arm_error_deg": 7.0,
    "max_arm_speed_deg_s": 10.0,
    "max_hand_error": 0.02,
    "base_speed_m_s": 0.04,
    "base_angular_speed_rad_s": 0.08,
    "max_leg_waist_speed_rad_s": 0.15,
}


@dataclass(frozen=True)
class ReadyStart:
    source_frame_index: int
    physics_step: int
    sim_time_s: float
    metrics: dict[str, float]


class StableStartGate:
    def __init__(self, robot, minimum_stable_s=0.0):
        self.robot = robot
        self.minimum_stable_s = minimum_stable_s
        self.stable_since_s = None
        # Match the SONIC planner packet: left and right for each arm joint.
        arm_names = [f"{side}_{joint}_joint" for joint in (
            "shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
            "wrist_roll", "wrist_pitch", "wrist_yaw",
        ) for side in ("left", "right")]
        self.arms = [robot.names.index(name) for name in arm_names]
        arm_indices = set(self.arms)
        self.legs_waist = [i for i in range(len(robot.names)) if i not in arm_indices]
        stand = robot.held_command()
        if stand["mode"] != 0 or np.any(stand["movement"]) or stand["speed"] != 0:
            raise ValueError("B4 startup needs the neutral stand command from reset")
        if stand["upper_body"] is None:
            raise ValueError("B4 startup needs its normal reset arm reference")
        self.arm_targets = np.array(stand["upper_body"][0][3:], dtype=float, copy=True)
        if self.arm_targets.shape != (len(self.arms),):
            raise ValueError("Expected both arms in SONIC planner joint order")
        self.hand_targets = robot.hand_cmd()
        self.last_frame = None
        self.consecutive = 0
        self.ready = None

    def observe(self, frame):
        if self.ready is not None:
            return self.ready
        robot = self.robot
        body_q = np.asarray(robot.obs["body_q"], dtype=float)
        body_dq = np.asarray(robot.obs["body_dq"], dtype=float)
        base = robot.base_velocity()
        measured = frame["inspire_state"]
        hand_error = np.concatenate(
            [np.asarray(measured[side]) - self.hand_targets[side] for side in ("left", "right")]
        )
        metrics = {
            "max_arm_error_deg": float(np.degrees(np.abs(body_q[self.arms] - self.arm_targets)).max()),
            "max_arm_speed_deg_s": float(np.degrees(np.abs(body_dq[self.arms])).max()),
            "max_hand_error": float(np.abs(hand_error).max()),
            "base_speed_m_s": float(np.linalg.norm(base[:3])),
            "base_angular_speed_rad_s": float(np.linalg.norm(base[3:])),
            "max_leg_waist_speed_rad_s": float(np.abs(body_dq[self.legs_waist]).max()),
        }
        index = int(frame["frame_index"])
        if self.last_frame is not None and index != self.last_frame + 1:
            self.consecutive = 0
        self.last_frame = index
        stable = all(np.isfinite(metrics[key]) and metrics[key] <= limit for key, limit in LIMITS.items())
        sim_time_s = float(frame["sim_time_s"])
        if not stable:
            self.consecutive = 0
            self.stable_since_s = None
            return None
        if self.consecutive == 0:
            self.stable_since_s = sim_time_s
        self.consecutive += 1
        stable_elapsed_s = sim_time_s - self.stable_since_s
        if self.consecutive >= STABLE_FRAMES and stable_elapsed_s + 1e-9 >= self.minimum_stable_s:
            if self.minimum_stable_s:
                metrics.update(stable_since_s=self.stable_since_s, stable_elapsed_s=stable_elapsed_s)
            self.ready = ReadyStart(index, int(frame["physics_step"]), sim_time_s, metrics)
        return self.ready


class NeutralStartGuard:
    """Verify that the live B4 worker owns only the reset stand until action zero."""

    def __init__(self, robot):
        self.robot = robot
        self.retired = False
        with robot.lock:
            stand = robot.held_command()
            self.heading = float(stand["facing_yaw"])
            yaw_delta = (self.heading - robot.yaw() + np.pi) % (2 * np.pi) - np.pi
            if abs(yaw_delta) > 1e-10 or not np.isfinite(yaw_delta):
                raise RuntimeError("B4 reset commands a change of heading before action zero")
            if stand["upper_body"] is None:
                raise RuntimeError("B4 reset lacks fixed upper-body targets")
            self.upper = np.array(stand["upper_body"], dtype=float, copy=True)
            if self.upper.shape != (2, 17) or not np.isfinite(self.upper).all() or np.any(self.upper[1]):
                raise RuntimeError("B4 reset needs finite upper-body positions and zero target velocities")
            self.hands = robot.hand_cmd()
            self.packet = robot._packet
            if self.packet is None:
                raise RuntimeError("B4 reset has no neutral planner packet")
            self._verify_locked()

    def _verify_locked(self):
        robot = self.robot
        if robot._motion is not None:
            raise RuntimeError("A whole-body motion stream is active before B4 action zero")
        if robot._packet != self.packet:
            raise RuntimeError("The neutral planner packet changed before B4 action zero")
        stand = robot.held_command()
        if (
            stand["mode"] != 0
            or np.any(stand["movement"])
            or stand["speed"] != 0
            or stand["height"] is not None
            or stand["facing_yaw"] != self.heading
            or robot.facing_yaw != self.heading
            or not np.array_equal(stand["upper_body"], self.upper)
        ):
            raise RuntimeError("An extra body command appeared before B4 action zero")
        hands = robot.hand_cmd()
        if any(not np.array_equal(hands[side], target) for side, target in self.hands.items()):
            raise RuntimeError("The hand command changed before B4 action zero")
        preset = np.r_[self.hands["right"], self.hands["left"]]
        actuator = robot._actuator
        targets = [target for _, target in actuator._pending]
        if actuator._target is not None:
            targets.append(actuator._target)
        if any(not np.array_equal(target, preset) for target in targets):
            raise RuntimeError("A residual hand command is active before B4 action zero")

    def verify(self):
        with self.robot.lock:
            self._verify_locked()

    def retire(self):
        robot = self.robot
        with robot.lock:
            self._verify_locked()
            robot._packet = None
            robot._packet_new = False
            self.retired = True
