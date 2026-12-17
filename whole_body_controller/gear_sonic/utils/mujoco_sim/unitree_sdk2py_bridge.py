"""Bridge between Unitree SDK2 DDS topics and the MuJoCo simulation.

Subscribes to low-level motor commands (body + hands) and publishes
simulated sensor state (joint pos/vel, IMU, odometry) back over DDS,
so the WBC policy sees the sim as a real robot.
"""

import sys
import threading
from collections import deque
from typing import Dict, Tuple

import numpy as np
import scipy.spatial.transform
from unitree_sdk2py.core.channel import ChannelPublisher, ChannelSubscriber
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__MotorCmd_ as MotorCmd_default,
    unitree_go_msg_dds__MotorState_ as MotorState_default,
    unitree_go_msg_dds__WirelessController_,
    unitree_hg_msg_dds__HandCmd_ as HandCmd_default,
    unitree_hg_msg_dds__HandState_ as HandState_default,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import (
    MotorCmds_,
    MotorStates_,
    WirelessController_,
)
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_, OdoState_

INSPIRE_FTP_MAX_COMMAND = 1000.0
# Same table as inspire_hand_controller.INSPIRE_JOINT_RANGES (official RH56DFX URDF, 0 = open).
INSPIRE_JOINT_RANGES = [
    (0.0, 1.344277),
    (0.0, 1.344277),
    (0.0, 1.344277),
    (0.0, 1.344277),
    (0.0, 0.523477),
    (0.0, 1.310384),
]


def _ftp_angle_set_to_radians(angle_set: int, min_val: float, max_val: float) -> float:
    normalized = np.clip(float(angle_set) / INSPIRE_FTP_MAX_COMMAND, 0.0, 1.0)
    return max_val - normalized * (max_val - min_val)


# rt/inspire/cmd and rt/inspire/state carry the real DFX driver's normalized values (1 = open);
# the simulated hand converts at this boundary so sim and real messages are identical.
def _dfx_normalized_to_radians(value: float, min_val: float, max_val: float) -> float:
    return max_val - float(np.clip(value, 0.0, 1.0)) * (max_val - min_val)


def _dfx_radians_to_normalized(q: float, min_val: float, max_val: float) -> float:
    return float(np.clip((max_val - q) / (max_val - min_val), 0.0, 1.0))


def inspire_measured_from_obs(obs, drive=None) -> np.ndarray:
    """Measured DFX state (12: right then left, hardware order, normalized, 1 = open) from the simulator's
    ``right_hand_q`` / ``left_hand_q`` (MuJoCo motor order, the reverse of hardware order); with ``drive`` (an
    InspireDriveCompression) the reading includes the drive's compression, as the real actuator reports it."""
    out = np.empty(12)
    for offset, side in ((0, "right"), (6, "left")):
        q = obs[f"{side}_hand_q"] if drive is None else drive.reading_q(obs, side)
        for hardware_idx, (min_val, max_val) in enumerate(INSPIRE_JOINT_RANGES):
            out[offset + hardware_idx] = _dfx_radians_to_normalized(q[5 - hardware_idx], min_val, max_val)
    return out


# Joint PD gains of the simulated RH56DFX. With the fitted finger joints (armature 0.001,
# frictionloss 0.02) and the 0.7 N m finger effort limit they reproduce the real step response.
INSPIRE_SIM_KP = 16.0
INSPIRE_SIM_KD = 0.2


# Speed limit per INSPIRE channel (pinky, ring, middle, index, thumb bend, thumb rotation), normalized
# units per second. Refit 2026-11-06 on 13 real teleoperation datasets (about 7000 free and blocked
# steps of 0.5): the real fingers peak at 2.9 /s and the thumb bend at 1.8 /s, the same in every
# dataset; the former 5 /s on every channel made the simulated fingers 1.6 times and the thumb bend
# 2.6 times too fast. The thumb rotation uses the thumb bend speed: it rarely moves in
# the recordings (operators keep it at 0); the one free move found (hsj wb_my_task_sonic_v11 episode 2447)
# runs at about 2 /s. The fit gave fingers 3.0 /s and thumb 1.7 /s; the owner set both 20 % slower
# (2026-11-07: the simulated hand looked fast; on the b6 barrel it led the real closing by about one frame).
# Replaying the 293 real steps at these speeds the 90 % times trail the real ones by one 30 fps frame
# and the peaks are 2.3 /s and 1.4 /s. Evidence: debug/reports/inspire_real_alignment_2026-10-15.md.
INSPIRE_SPEED_PER_S = (2.4, 2.4, 2.4, 2.4, 1.36, 1.36)


class InspireDfxActuatorModel:
    """Real RH56DFX command response on simulation time: dead time, then a speed-limited move.

    Replaying real commands (293 free 0.5 steps) on the simulated hand with INSPIRE_SIM_KP/KD, the
    defaults give the real state's first change about 0.2 s after the command, peaks of 2.3 /s (fingers)
    and 1.4 /s (thumb) against the real 2.9 and 1.8 /s (the owner's 20 % slower setting, see
    INSPIRE_SPEED_PER_S). ``speed_per_s``: a scalar or one value
    per INSPIRE channel (6, used for both hands, or 12).
    """

    def __init__(self, delay_s: float = 0.11, speed_per_s=INSPIRE_SPEED_PER_S, initial_position=None):
        self.delay_s = delay_s
        self.speed_per_s = np.resize(np.asarray(speed_per_s, dtype=np.float64), 12)
        self._pending = deque()
        self._target = None
        self._position = np.ones(12)
        if initial_position is not None:
            initial = np.asarray(initial_position, dtype=np.float64)
            if initial.shape != (12,) or not np.isfinite(initial).all():
                raise ValueError('Inspire initial_position requires twelve finite normalized channels')
            self._position = np.clip(initial, 0., 1.)
        self._time = None
        self.last_command = self._position.copy()

    def command(self, values, now: float) -> None:
        self.last_command = np.clip(np.asarray(values, dtype=np.float64), 0.0, 1.0)
        self._pending.append((now, self.last_command))

    def step(self, now: float, measured=None) -> np.ndarray:
        """``measured``: the hand's measured state (12, normalized, 1 = open), when known. A real RH56DFX finger
        stopped by an object does not wind its setpoint on towards the command: opened after a blocked grasp it
        starts after the same dead time as in free air (2026-11-07, 15 datasets: 0.233 s blocked, 0.200 s free).
        So an opening target starts from the measured position where that is more open than the setpoint."""
        while self._pending and now - self._pending[0][0] >= self.delay_s - 1e-9:
            self._target = self._pending.popleft()[1]
        if self._target is not None and measured is not None:
            opening = self._target > self._position
            self._position = np.where(opening, np.maximum(self._position, np.minimum(measured, self._target)),
                                      self._position)
        if self._target is not None and self._time is not None:
            limit = self.speed_per_s * max(0.0, now - self._time)
            self._position += np.clip(self._target - self._position, -limit, limit)
        self._time = now
        return self._position.copy()


# Drive compliance between the INSPIRE actuator and the finger. The driver reports the actuator's
# position, and a real blocked finger reads further closed than the rigid simulated stop (b6 barrel, 79 real grasps:
# fingers 0.64 against 0.67; the scanned rice balls likewise). The simulated reading is the joint angle plus a
# compression that follows the closing motor torque over the stiffness (hardware order, N m/rad; the thumb rotation
# does not give) with time constant INSPIRE_DRIVE_TAU_S, while the joint has (nearly) stopped: full below the first,
# none above the second INSPIRE_DRIVE_STALL_RAD_S speed, so free motion reads as before (replayed free closes: within
# 0.001 fingers, 0.006 thumb). Real readings stop abruptly at contact (13 datasets: 0.00-0.01 further after the fast
# closing ends), so the give follows within 0.02 s (owner; 0.1 s first, which made the reading creep). Fitted on the b6
# replay: held fingers 0.636 mean against the real 0.636. Evidence: debug/reports/inspire_real_alignment_2026-10-15.md.
INSPIRE_DRIVE_STIFFNESS = (27.0, 27.0, 27.0, 27.0, 170.0, float("inf"))
INSPIRE_DRIVE_TAU_S = 0.02
INSPIRE_DRIVE_STALL_RAD_S = (0.05, 1.0)


class InspireDriveCompression:
    """Per-hand drive compression (rad, MuJoCo motor order) added to the joint angle in the reported INSPIRE state."""

    def __init__(self):
        self.offset = {"right": np.zeros(6), "left": np.zeros(6)}
        self._time = None

    def step(self, now: float, torque: dict, velocity: dict) -> None:
        """``torque`` and ``velocity``: per side, the hand motors' applied torque (closing +) and joint velocity in
        MuJoCo motor order, on simulation time."""
        dt = 0.0 if self._time is None else max(0.0, now - self._time)
        self._time = now
        stiffness = np.asarray(INSPIRE_DRIVE_STIFFNESS, dtype=np.float64)[::-1]
        low, high = INSPIRE_DRIVE_STALL_RAD_S
        follow = 1.0 - np.exp(-dt / INSPIRE_DRIVE_TAU_S)
        for side, tau in torque.items():
            stall = np.clip((high - np.abs(np.asarray(velocity[side], dtype=np.float64))) / (high - low), 0.0, 1.0)
            target = np.clip(np.asarray(tau, dtype=np.float64), 0.0, None) / stiffness * stall
            self.offset[side] += (target - self.offset[side]) * follow

    def reading_q(self, obs, side: str) -> np.ndarray:
        """The joint angles the actuator reports: measured joints plus the compression."""
        return np.asarray(obs[f"{side}_hand_q"], dtype=np.float64) + self.offset[side]


class UnitreeSdk2Bridge:
    """
    This class is responsible for bridging the Unitree SDK2 with the Groot environment.
    It is responsible for sending and receiving messages to and from the Unitree SDK2.
    Both the body and hand are supported.
    """

    def __init__(self, config):
        # Note that we do not give the mjdata and mjmodel to the UnitreeSdk2Bridge.
        # It is unsafe and would be unflexible if we use a hand-plugged robot model

        robot_type = config["ROBOT_TYPE"]
        if "g1" in robot_type or "h1-2" in robot_type:
            from unitree_sdk2py.idl.default import (
                unitree_hg_msg_dds__IMUState_ as IMUState_default,
                unitree_hg_msg_dds__LowCmd_,
                unitree_hg_msg_dds__LowState_ as LowState_default,
                unitree_hg_msg_dds__OdoState_ as OdoState_default,
            )
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import IMUState_, LowCmd_, LowState_

            self.low_cmd = unitree_hg_msg_dds__LowCmd_()
        elif "h1" == robot_type or "go2" == robot_type:
            from unitree_sdk2py.idl.default import (
                unitree_go_msg_dds__LowCmd_,
                unitree_go_msg_dds__LowState_ as LowState_default,
                unitree_hg_msg_dds__IMUState_ as IMUState_default,
            )
            from unitree_sdk2py.idl.unitree_go.msg.dds_ import IMUState_, LowCmd_, LowState_

            self.low_cmd = unitree_go_msg_dds__LowCmd_()
        else:
            raise ValueError(f"Invalid robot type '{robot_type}'. Expected 'g1', 'h1', or 'go2'.")

        self.num_body_motor = config["NUM_MOTORS"]
        self.num_hand_motor = config.get("NUM_HAND_MOTORS", 0)
        self.use_sensor = config["USE_SENSOR"]
        self.hand_type = config.get("HAND_TYPE", "dex3").lower()
        if self.hand_type not in {"dex3", "inspire"}:
            raise ValueError(f"Unsupported HAND_TYPE: {self.hand_type}")

        # Inspire DDS order: pinky, ring, middle, index, thumb pitch, thumb yaw.
        # MuJoCo actuator order is the exact reverse.
        self.inspire_to_mj_order = [5, 4, 3, 2, 1, 0]

        # Subscribers may invoke callbacks from Init(), so locks must exist first.
        self.low_cmd_lock = threading.Lock()
        self.low_cmd_condition = threading.Condition(self.low_cmd_lock)
        self.left_hand_cmd_lock = threading.Lock()
        self.right_hand_cmd_lock = threading.Lock()
        self.inspire_hand_cmd_lock = threading.Lock()
        self.inspire_actuator = InspireDfxActuatorModel()
        self.inspire_sim_time = 0.0
        self.inspire_drive = None  # an InspireDriveCompression set by the hand's owner; None reports the joints

        self.have_imu_ = False
        self.have_frame_sensor_ = False

        # Unitree sdk2 message
        self.low_state = LowState_default()
        self.low_state_puber = ChannelPublisher("rt/lowstate", LowState_)
        self.low_state_puber.Init()

        # Only create odo_state for supported robot types
        if "g1" in robot_type or "h1-2" in robot_type:
            self.odo_state = OdoState_default()
            self.odo_state_puber = ChannelPublisher("rt/odostate", OdoState_)
            self.odo_state_puber.Init()
        else:
            self.odo_state = None
            self.odo_state_puber = None
        self.torso_imu_state = IMUState_default()
        self.torso_imu_puber = ChannelPublisher("rt/secondary_imu", IMUState_)
        self.torso_imu_puber.Init()

        if self.hand_type == "inspire":
            self.inspire_hand_state = MotorStates_()
            self.inspire_hand_state.states = [MotorState_default() for _ in range(12)]
            self.inspire_hand_state_puber = ChannelPublisher("rt/inspire/state", MotorStates_)
            self.inspire_hand_state_puber.Init()
            self.left_hand_state = None
            self.left_hand_state_puber = None
            self.right_hand_state = None
            self.right_hand_state_puber = None
        else:
            self.left_hand_state = HandState_default()
            self.left_hand_state_puber = ChannelPublisher("rt/dex3/left/state", HandState_)
            self.left_hand_state_puber.Init()
            self.right_hand_state = HandState_default()
            self.right_hand_state_puber = ChannelPublisher("rt/dex3/right/state", HandState_)
            self.right_hand_state_puber.Init()
            self.inspire_hand_state = None
            self.inspire_hand_state_puber = None

        self.low_cmd_suber = ChannelSubscriber("rt/lowcmd", LowCmd_)
        self.low_cmd_suber.Init(self.LowCmdHandler, 1)

        self.left_hand_cmd = HandCmd_default()
        self.right_hand_cmd = HandCmd_default()
        if self.hand_type == "inspire":
            self.inspire_hand_cmd = MotorCmds_()
            self.inspire_hand_cmd.cmds = [MotorCmd_default() for _ in range(12)]
            self.inspire_hand_cmd_suber = ChannelSubscriber("rt/inspire/cmd", MotorCmds_)
            self.inspire_hand_cmd_suber.Init(self.InspireHandCmdHandler, 1)

            # FTP support is optional; DFX uses only Unitree's standard message types.
            self.left_hand_cmd_suber = None
            self.right_hand_cmd_suber = None
            try:
                from inspire_dds import inspire_hand_ctrl

                self.left_hand_cmd_suber = ChannelSubscriber(
                    "rt/inspire_hand/ctrl/l", inspire_hand_ctrl
                )
                self.left_hand_cmd_suber.Init(self.LeftInspireFtpCmdHandler, 1)
                self.right_hand_cmd_suber = ChannelSubscriber(
                    "rt/inspire_hand/ctrl/r", inspire_hand_ctrl
                )
                self.right_hand_cmd_suber.Init(self.RightInspireFtpCmdHandler, 1)
            except ImportError:
                print("[sim] inspire_dds not installed; FTP disabled, DFX remains available")
        else:
            self.inspire_hand_cmd = None
            self.inspire_hand_cmd_suber = None
            self.left_hand_cmd_suber = ChannelSubscriber("rt/dex3/left/cmd", HandCmd_)
            self.left_hand_cmd_suber.Init(self.LeftHandCmdHandler, 1)
            self.right_hand_cmd_suber = ChannelSubscriber("rt/dex3/right/cmd", HandCmd_)
            self.right_hand_cmd_suber.Init(self.RightHandCmdHandler, 1)

        self.wireless_controller = unitree_go_msg_dds__WirelessController_()
        self.wireless_controller_puber = ChannelPublisher(
            "rt/wirelesscontroller", WirelessController_
        )
        self.wireless_controller_puber.Init()

        # joystick
        self.key_map = {
            "R1": 0,
            "L1": 1,
            "start": 2,
            "select": 3,
            "R2": 4,
            "L2": 5,
            "F1": 6,
            "F2": 7,
            "A": 8,
            "B": 9,
            "X": 10,
            "Y": 11,
            "up": 12,
            "right": 13,
            "down": 14,
            "left": 15,
        }
        self.joystick = None

        self.reset()

    def reset(self):
        with self.low_cmd_lock:
            self.low_cmd_received = False
            self.new_low_cmd = False
        with self.left_hand_cmd_lock:
            self.left_hand_cmd_received = False
            self.new_left_hand_cmd = False
        with self.right_hand_cmd_lock:
            self.right_hand_cmd_received = False
            self.new_right_hand_cmd = False
        with self.inspire_hand_cmd_lock:
            self.inspire_hand_cmd_received = False
            self.new_inspire_hand_cmd = False
            self.inspire_actuator = InspireDfxActuatorModel()

    def LowCmdHandler(self, msg):
        with self.low_cmd_condition:
            self.low_cmd = msg
            self.low_cmd_received = True
            self.new_low_cmd = True
            self.low_cmd_condition.notify_all()

    def LeftHandCmdHandler(self, msg):
        with self.left_hand_cmd_lock:
            self.left_hand_cmd = msg
            self.left_hand_cmd_received = True
            self.new_left_hand_cmd = True

    def RightHandCmdHandler(self, msg):
        with self.right_hand_cmd_lock:
            self.right_hand_cmd = msg
            self.right_hand_cmd_received = True
            self.new_right_hand_cmd = True

    def InspireHandCmdHandler(self, msg):
        """Handle combined DFX commands (right motors 0:6, left motors 6:12)."""
        with self.inspire_hand_cmd_lock:
            self.inspire_hand_cmd = msg
            # PublishLowState applies the command after the real hand's dead time and speed limit.
            self.inspire_actuator.command([cmd.q for cmd in msg.cmds[:12]], self.inspire_sim_time)
            with self.right_hand_cmd_lock:
                self.right_hand_cmd_received = True
                self.new_right_hand_cmd = True
            with self.left_hand_cmd_lock:
                self.left_hand_cmd_received = True
                self.new_left_hand_cmd = True
            self.inspire_hand_cmd_received = True
            self.new_inspire_hand_cmd = True

    def _copy_inspire_dfx_hand(self, values, *, offset: int, destination) -> None:
        """Write normalized DFX values (12, right then left, hardware order) as joint targets."""
        for mj_idx in range(self.num_hand_motor):
            hardware_idx = self.inspire_to_mj_order[mj_idx]
            min_val, max_val = INSPIRE_JOINT_RANGES[hardware_idx]
            target = destination.motor_cmd[mj_idx]
            target.mode = 1
            target.q = _dfx_normalized_to_radians(values[offset + hardware_idx], min_val, max_val)
            target.dq = 0.0
            target.tau = 0.0
            target.kp = INSPIRE_SIM_KP
            target.kd = INSPIRE_SIM_KD

    def _apply_inspire_ftp_cmd(self, msg, destination) -> None:
        for mj_idx in range(self.num_hand_motor):
            hardware_idx = self.inspire_to_mj_order[mj_idx]
            min_val, max_val = INSPIRE_JOINT_RANGES[hardware_idx]
            target = destination.motor_cmd[mj_idx]
            target.mode = 1
            target.q = _ftp_angle_set_to_radians(msg.angle_set[hardware_idx], min_val, max_val)
            target.dq = 0.0
            target.tau = 0.0
            target.kp = INSPIRE_SIM_KP
            target.kd = INSPIRE_SIM_KD

    def LeftInspireFtpCmdHandler(self, msg):
        with self.left_hand_cmd_lock:
            self._apply_inspire_ftp_cmd(msg, self.left_hand_cmd)
            self.left_hand_cmd_received = True
            self.new_left_hand_cmd = True

    def RightInspireFtpCmdHandler(self, msg):
        with self.right_hand_cmd_lock:
            self._apply_inspire_ftp_cmd(msg, self.right_hand_cmd)
            self.right_hand_cmd_received = True
            self.new_right_hand_cmd = True

    def inspire_dataset_fields(self) -> dict | None:
        """Latest DFX command/state in the real recorder's LeRobot fields (hardware order, 1 = open)."""
        if self.hand_type != "inspire":
            return None
        with self.inspire_hand_cmd_lock:
            received = getattr(self, "inspire_hand_cmd_received", False)
            cmds = list(self.inspire_hand_cmd.cmds) if received else []
        fields = {}
        for side, offset in (("right", 0), ("left", 6)):
            # The hand starts open before the first command, as in the real recorder.
            fields[f"teleop.inspire_{side}_hand_cmd"] = [
                float(cmds[offset + i].q) if len(cmds) == 12 else 1.0 for i in range(6)]
            fields[f"observation.inspire_{side}_hand_state"] = [
                float(self.inspire_hand_state.states[offset + i].q) for i in range(6)]
        return fields

    def cmd_received(self):
        with self.low_cmd_lock:
            low_cmd_received = self.low_cmd_received
        with self.left_hand_cmd_lock:
            left_hand_cmd_received = self.left_hand_cmd_received
        with self.right_hand_cmd_lock:
            right_hand_cmd_received = self.right_hand_cmd_received
        with self.inspire_hand_cmd_lock:
            inspire_hand_cmd_received = self.inspire_hand_cmd_received
        return (
            low_cmd_received
            or left_hand_cmd_received
            or right_hand_cmd_received
            or inspire_hand_cmd_received
        )

    def PublishLowState(self, obs: Dict[str, any]):
        if self.hand_type == "inspire" and getattr(self, "inspire_hand_cmd_received", False):
            self.inspire_sim_time = float(obs["time"])
            values = self.inspire_actuator.step(self.inspire_sim_time, inspire_measured_from_obs(obs))
            with self.right_hand_cmd_lock:
                self._copy_inspire_dfx_hand(values, offset=0, destination=self.right_hand_cmd)
            with self.left_hand_cmd_lock:
                self._copy_inspire_dfx_hand(values, offset=6, destination=self.left_hand_cmd)
        elif self.hand_type == "inspire":
            self.inspire_sim_time = float(obs["time"])
        # publish body state
        if self.use_sensor:
            raise NotImplementedError("Sensor data is not implemented yet.")
        else:
            for i in range(self.num_body_motor):
                self.low_state.motor_state[i].q = obs["body_q"][i]
                self.low_state.motor_state[i].dq = obs["body_dq"][i]
                self.low_state.motor_state[i].ddq = obs["body_ddq"][i]
                self.low_state.motor_state[i].tau_est = obs["body_tau_est"][i]

        if self.use_sensor and self.have_frame_sensor_:
            raise NotImplementedError("Frame sensor data is not implemented yet.")
        else:
            # Get data from ground truth
            self.odo_state.position[:] = obs["floating_base_pose"][:3]
            self.odo_state.linear_velocity[:] = obs["floating_base_vel"][:3]
            self.odo_state.orientation[:] = obs["floating_base_pose"][3:7]
            self.odo_state.angular_velocity[:] = obs["floating_base_vel"][3:6]
            # quaternion: w, x, y, z
            self.low_state.imu_state.quaternion[:] = obs["floating_base_pose"][3:7]
            # angular velocity
            self.low_state.imu_state.gyroscope[:] = obs["floating_base_vel"][3:6]
            # linear acceleration
            self.low_state.imu_state.accelerometer[:] = obs["floating_base_acc"][:3]

            self.torso_imu_state.quaternion[:] = obs["secondary_imu_quat"]
            self.torso_imu_state.gyroscope[:] = obs["secondary_imu_vel"][3:6]

        # acceleration: x, y, z (only available when frame sensor is enabled)
        if self.have_frame_sensor_:
            raise NotImplementedError("Frame sensor data is not implemented yet.")
        self.low_state.tick = obs.get("sim_tick_ms", int(obs["time"] * 1e3))
        self.low_state.reserve[0] = 0x53494D31 if obs.get("sim_clock_session") else 0
        self.low_state.reserve[1] = obs.get("sim_clock_session", 0)
        self.low_state_puber.Write(self.low_state)

        self.odo_state.tick = self.low_state.tick
        self.odo_state_puber.Write(self.odo_state)

        self.torso_imu_puber.Write(self.torso_imu_state)

        # Publish hand state in each hardware interface's native ordering.
        if self.hand_type == "inspire":
            for hardware_idx in range(self.num_hand_motor):
                mj_idx = self.inspire_to_mj_order[hardware_idx]
                min_val, max_val = INSPIRE_JOINT_RANGES[hardware_idx]
                span = max_val - min_val
                for offset, side in ((0, "right"), (6, "left")):
                    state = self.inspire_hand_state.states[offset + hardware_idx]
                    q = obs[f"{side}_hand_q"] if self.inspire_drive is None else self.inspire_drive.reading_q(obs, side)
                    state.q = _dfx_radians_to_normalized(q[mj_idx], min_val, max_val)
                    state.dq = -float(obs[f"{side}_hand_dq"][mj_idx]) / span
            self.inspire_hand_state_puber.Write(self.inspire_hand_state)
        else:
            for i in range(self.num_hand_motor):
                self.left_hand_state.motor_state[i].q = obs["left_hand_q"][i]
                self.left_hand_state.motor_state[i].dq = obs["left_hand_dq"][i]
            self.left_hand_state_puber.Write(self.left_hand_state)

            for i in range(self.num_hand_motor):
                self.right_hand_state.motor_state[i].q = obs["right_hand_q"][i]
                self.right_hand_state.motor_state[i].dq = obs["right_hand_dq"][i]
            self.right_hand_state_puber.Write(self.right_hand_state)

    def GetAction(self) -> Tuple[np.ndarray, bool, bool]:
        with self.low_cmd_lock:
            body_q = [self.low_cmd.motor_cmd[i].q for i in range(self.num_body_motor)]
        with self.left_hand_cmd_lock:
            left_hand_q = [self.left_hand_cmd.motor_cmd[i].q for i in range(self.num_hand_motor)]
        with self.right_hand_cmd_lock:
            right_hand_q = [self.right_hand_cmd.motor_cmd[i].q for i in range(self.num_hand_motor)]
        with self.low_cmd_lock, self.left_hand_cmd_lock, self.right_hand_cmd_lock:
            is_new_action = self.new_low_cmd and self.new_left_hand_cmd and self.new_right_hand_cmd
            if is_new_action:
                self.new_low_cmd = False
                self.new_left_hand_cmd = False
                self.new_right_hand_cmd = False

        return (
            np.concatenate([body_q[:-7], left_hand_q, body_q[-7:], right_hand_q]),
            self.cmd_received(),
            is_new_action,
        )

    def PublishWirelessController(self):
        import pygame

        if self.joystick is not None:
            pygame.event.get()
            key_state = [0] * 16
            key_state[self.key_map["R1"]] = self.joystick.get_button(self.button_id["RB"])
            key_state[self.key_map["L1"]] = self.joystick.get_button(self.button_id["LB"])
            key_state[self.key_map["start"]] = self.joystick.get_button(self.button_id["START"])
            key_state[self.key_map["select"]] = self.joystick.get_button(self.button_id["SELECT"])
            key_state[self.key_map["R2"]] = self.joystick.get_axis(self.axis_id["RT"]) > 0
            key_state[self.key_map["L2"]] = self.joystick.get_axis(self.axis_id["LT"]) > 0
            key_state[self.key_map["F1"]] = 0
            key_state[self.key_map["F2"]] = 0
            key_state[self.key_map["A"]] = self.joystick.get_button(self.button_id["A"])
            key_state[self.key_map["B"]] = self.joystick.get_button(self.button_id["B"])
            key_state[self.key_map["X"]] = self.joystick.get_button(self.button_id["X"])
            key_state[self.key_map["Y"]] = self.joystick.get_button(self.button_id["Y"])
            key_state[self.key_map["up"]] = self.joystick.get_hat(0)[1] > 0
            key_state[self.key_map["right"]] = self.joystick.get_hat(0)[0] > 0
            key_state[self.key_map["down"]] = self.joystick.get_hat(0)[1] < 0
            key_state[self.key_map["left"]] = self.joystick.get_hat(0)[0] < 0

            # Pack 16 button states into a single integer via bit-shifting
            key_value = 0
            for i in range(16):
                key_value += key_state[i] << i

            self.wireless_controller.keys = key_value
            self.wireless_controller.lx = self.joystick.get_axis(self.axis_id["LX"])
            self.wireless_controller.ly = -self.joystick.get_axis(self.axis_id["LY"])
            self.wireless_controller.rx = self.joystick.get_axis(self.axis_id["RX"])
            self.wireless_controller.ry = -self.joystick.get_axis(self.axis_id["RY"])

            self.wireless_controller_puber.Write(self.wireless_controller)

    def SetupJoystick(self, device_id=0, js_type="xbox"):
        import pygame

        pygame.init()
        pygame.joystick.init()
        joystick_count = pygame.joystick.get_count()
        if joystick_count > 0:
            self.joystick = pygame.joystick.Joystick(device_id)
            self.joystick.init()
        else:
            print("No gamepad detected.")
            sys.exit()

        if js_type == "xbox":
            if sys.platform.startswith("linux"):
                self.axis_id = {
                    "LX": 0,
                    "LY": 1,
                    "RX": 3,
                    "RY": 4,
                    "LT": 2,
                    "RT": 5,
                    "DX": 6,
                    "DY": 7,
                }
                self.button_id = {
                    "X": 2,
                    "Y": 3,
                    "B": 1,
                    "A": 0,
                    "LB": 4,
                    "RB": 5,
                    "SELECT": 6,
                    "START": 7,
                    "XBOX": 8,
                    "LSB": 9,
                    "RSB": 10,
                }
            elif sys.platform == "darwin":
                self.axis_id = {
                    "LX": 0,
                    "LY": 1,
                    "RX": 2,
                    "RY": 3,
                    "LT": 4,
                    "RT": 5,
                }
                self.button_id = {
                    "X": 2,
                    "Y": 3,
                    "B": 1,
                    "A": 0,
                    "LB": 9,
                    "RB": 10,
                    "SELECT": 4,
                    "START": 6,
                    "XBOX": 5,
                    "LSB": 7,
                    "RSB": 8,
                    "DYU": 11,
                    "DYD": 12,
                    "DXL": 13,
                    "DXR": 14,
                }
            else:
                print("Unsupported OS. ")

        elif js_type == "switch":
            self.axis_id = {
                "LX": 0,
                "LY": 1,
                "RX": 2,
                "RY": 3,
                "LT": 5,
                "RT": 4,
                "DX": 6,
                "DY": 7,
            }
            self.button_id = {
                "X": 3,
                "Y": 4,
                "B": 1,
                "A": 0,
                "LB": 6,
                "RB": 7,
                "SELECT": 10,
                "START": 11,
            }
        else:
            print("Unsupported gamepad. ")

    def PrintSceneInformation(self):
        from loguru import logger
        import mujoco
        from termcolor import colored

        print(" ")
        logger.info(colored("<<------------- Link ------------->>", "green"))
        for i in range(self.mj_model.nbody):
            name = mujoco.mj_id2name(self.mj_model, mujoco._enums.mjtObj.mjOBJ_BODY, i)
            if name:
                logger.info(f"link_index: {i}, name: {name}")
        print(" ")

        logger.info(colored("<<------------- Joint ------------->>", "green"))
        for i in range(self.mj_model.njnt):
            name = mujoco.mj_id2name(self.mj_model, mujoco._enums.mjtObj.mjOBJ_JOINT, i)
            if name:
                logger.info(f"joint_index: {i}, name: {name}")
        print(" ")

        logger.info(colored("<<------------- Actuator ------------->>", "green"))
        for i in range(self.mj_model.nu):
            name = mujoco.mj_id2name(self.mj_model, mujoco._enums.mjtObj.mjOBJ_ACTUATOR, i)
            if name:
                logger.info(f"actuator_index: {i}, name: {name}")
        print(" ")

        logger.info(colored("<<------------- Sensor ------------->>", "green"))
        index = 0
        for i in range(self.mj_model.nsensor):
            name = mujoco.mj_id2name(self.mj_model, mujoco._enums.mjtObj.mjOBJ_SENSOR, i)
            if name:
                logger.info(
                    f"sensor_index: {index}, name: {name}, dim: {self.mj_model.sensor_dim[i]}"
                )
            index = index + self.mj_model.sensor_dim[i]
        print(" ")


class ElasticBand:
    """
    ref: https://github.com/unitreerobotics/unitree_mujoco
    """

    def __init__(self):
        self.kp_pos = 10000
        self.kd_pos = 1000
        self.kp_ang = 1000
        self.kd_ang = 10
        self.point = np.array([0, 0, 1])
        self.length = 0
        self.enable = True

    def Advance(self, pose):
        pos = pose[0:3]
        quat = pose[3:7]
        lin_vel = pose[7:10]
        ang_vel = pose[10:13]

        δx = self.point - pos
        f = self.kp_pos * (δx + np.array([0, 0, self.length])) + self.kd_pos * (0 - lin_vel)

        # Convert quaternion from MuJoCo [w,x,y,z] to scipy [x,y,z,w]
        quat = np.array([quat[1], quat[2], quat[3], quat[0]])
        rot = scipy.spatial.transform.Rotation.from_quat(quat)
        rotvec = rot.as_rotvec()
        torque = -self.kp_ang * rotvec - self.kd_ang * ang_vel

        return np.concatenate([f, torque])

    def MujuocoKeyCallback(self, key):
        import glfw

        if key == glfw.KEY_7:
            self.length -= 0.1
        if key == glfw.KEY_8:
            self.length += 0.1
        if key == glfw.KEY_9:
            self.enable = not self.enable

    def handle_keyboard_button(self, key):
        if key == "9":
            self.enable = not self.enable
            print(f"ElasticBand enable: {self.enable}")
