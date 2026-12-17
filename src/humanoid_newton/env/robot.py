"""RobotManager: the deployed SONIC controller, the official INSPIRE hands and the robot's measured state.

SONIC v1.1 (the real robot's delivered C++ executable) drives the 29 body joints in simulation-clock lockstep over
loopback DDS: one SONIC action per 20 ms control period of four 5 ms physics steps. Planner commands (mode, movement,
facing, speed, optional height and streamed upper body) go over ZMQ in SONIC's planner frame; this module takes
world-frame directions and rotates them into that frame (the robot heading when SONIC started control; the frame stays
fixed across soft resets because SONIC keeps running). The two INSPIRE RH56DFX hands are commanded here in the real
hand's units (normalized, 1 = open) and order, pass the real hand's response model (dead time, speed limit) and are
held by the simulated hand PD. SONIC's ``g1_debug`` state stream is latched in a background thread for recording.

SONIC uses DDS and ZMQ on loopback: in its own network
namespace (``scripts/hb.sh``) with domain 0 and ports 5556/5557, or on a shared host loopback with the DDS domain and
ports of ``controller_endpoint()`` (one domain per run, as hb.sh assigns where no namespace is available);
``SonicAgentProcess`` refuses a second controller in one namespace and domain.
The opt-in experimental ``reference_pd`` arm override records its applied references/torques separately from SONIC
actions.
"""
from contextlib import ExitStack
from pathlib import Path
import os
import threading
import time

import numpy as np

# SONIC's streamed upper-body order (zmq_manager.hpp, upper_body_joint_isaaclab_order_in_mujoco_index).
UPPER_BODY = ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
              *[f'{side}_{joint}_joint' for joint in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                                                      'wrist_roll', 'wrist_pitch', 'wrist_yaw')
                for side in ('left', 'right')]]
# INSPIRE RH56DFX as the real driver reports and accepts it (rt/inspire/cmd, rt/inspire/state, LeRobot datasets):
# normalized, 1 = open, 0 = closed, in this order.
INSPIRE_ORDER = ('pinky', 'ring', 'middle', 'index', 'thumb_bend', 'thumb_rotation')
# Joint ranges (rad, 0 = open) in INSPIRE_ORDER, from the official RH56DFX URDF; the same table as
# gear_sonic.utils.teleop.solver.hand.inspire_hand_controller.INSPIRE_JOINT_RANGES (checked against it in start()).
INSPIRE_RANGES_RAD = ((0., 1.344277), (0., 1.344277), (0., 1.344277), (0., 1.344277), (0., .523477), (0., 1.310384))
# The simulated hand's joints (MJCF actuator order) are INSPIRE_ORDER reversed: thumb yaw (rotation), thumb pitch
# (bend), index, middle, ring, pinky (unitree_sdk2py_bridge.inspire_to_mj_order).
INSPIRE_SIM_JOINTS = ('thumb_yaw', 'thumb_pitch', 'index', 'middle', 'ring', 'pinky')
HAND_OPEN = np.ones(6)  # vendor open (thumb rotation 0): both hands while walking empty-handed
# The real DFX driver updates rt/inspire/state at about 15 Hz: in the 30 fps recordings a moving finger's state repeats
# the previous frame's value in 57 % of the frames.
INSPIRE_STATE_PERIOD_S = 1/15
# Arms hanging beside the body in the seeded start; the
# other joints start at the controller's DEFAULT_DOF_ANGLES.
ARMS_DOWN_RAD = dict(right_shoulder_pitch_joint=.2, left_shoulder_pitch_joint=.2, right_elbow_joint=1.3,
                     left_elbow_joint=1.3, right_shoulder_roll_joint=-.15, left_shoulder_roll_joint=.15)
CONTROL_STEPS = 4  # physics steps per SONIC policy period (20 ms at the 5 ms physics step)
# Streamed whole-body motion (protocol v1): SONIC's IsaacLab joint order (gear_sonic g1.py
# G1_ISAACLAB_JOINTS); each policy tick gets one window of the last MOTION_WINDOW and the next MOTION_LOOKAHEAD frames
# (SONIC's joint encoder reads 0.9 s ahead of its playback cursor; with past frames only it saw a frozen future).
ISAACLAB_JOINTS = [
    *(name for leg, waist in (('hip_pitch', 'waist_yaw'), ('hip_roll', 'waist_roll'), ('hip_yaw', 'waist_pitch'))
      for name in (f'left_{leg}_joint', f'right_{leg}_joint', f'{waist}_joint')),
    *(f'{side}_{joint}_joint' for joint in ('knee', 'shoulder_pitch', 'ankle_pitch', 'shoulder_roll', 'ankle_roll',
                                             'shoulder_yaw', 'elbow', 'wrist_roll', 'wrist_pitch', 'wrist_yaw')
      for side in ('left', 'right')),
]
MOTION_WINDOW, MOTION_LOOKAHEAD = 5, 50
MOTION_DT_S = .02  # one reference frame per policy tick
SONIC_ZMQ_PORT, G1_DEBUG_PORT = 5556, 5557  # planner input; g1_debug output (g1_deploy_onnx_ref default)


def controller_endpoint():
    """This process's SONIC endpoint: DDS domain ``SONIC_DDS_DOMAIN`` (default 0), ZMQ planner-input port
    ``SONIC_ZMQ_PORT`` and g1_debug output port ``SONIC_ZMQ_OUT_PORT`` (defaults 5556 and 5557 plus twice the
    domain), as scripts/hb.sh exports them for a run on a shared host loopback."""
    import os
    domain = int(os.environ.get('SONIC_DDS_DOMAIN', 0))
    return (domain, int(os.environ.get('SONIC_ZMQ_PORT', SONIC_ZMQ_PORT + 2*domain)),
            int(os.environ.get('SONIC_ZMQ_OUT_PORT', G1_DEBUG_PORT + 2*domain)))
# Planner modes (localmotion_kplanner.hpp LocomotionMode): 0 idle, 1 slow walk (0.2-0.8 m/s used; at least 0.2),
# 4 squat (with height); static modes ignore movement and speed.
STATIC_MODES = (0, 4, 5, 6, 7, 9)


def sonic_default_upper_body(robot=None) -> np.ndarray:
    """Registered controller's carried-arm start pose, in streamed joint order.

    DEFAULT_DOF_ANGLES gives near-horizontal forearms on the canonical model.
    The C++ policy action bias, planner arm swing and arms-down startup override
    are different references. Reuse the loaded robot's source configuration.
    """
    if robot is not None and robot.config is not None:
        names, config = robot.names, robot.config
    else:
        import mujoco
        import yaml
        from humanoid_newton.runtime.project_catalog import asset_file
        config = yaml.safe_load(asset_file('robot:g1','inspire_controller_config').read_text())
        model = mujoco.MjModel.from_xml_path(str(asset_file('robot:g1','inspire_controller_mjcf')))
        names = [model.joint(int(j)).name for j in model.actuator_trnid[:,0]
                 if '_hand_' not in model.joint(int(j)).name]
    angles = dict(zip(names, config['DEFAULT_DOF_ANGLES'], strict=True))
    return np.array([angles[name] for name in UPPER_BODY], dtype=float)


def inspire_to_sim(values) -> np.ndarray:
    """INSPIRE command or state (INSPIRE_ORDER, normalized, 1 = open) -> simulated joint angles (rad, sim order)."""
    v = np.clip(np.asarray(values, float), 0., 1.)
    if v.shape != (6,):
        raise ValueError(f'An INSPIRE hand vector has 6 values: {v.shape}')
    return np.array([hi - x*(hi - lo) for x, (lo, hi) in zip(v, INSPIRE_RANGES_RAD)])[::-1]


def sim_to_inspire(q) -> np.ndarray:
    """Simulated joint angles (rad, sim order) -> INSPIRE units (INSPIRE_ORDER, normalized, 1 = open), clipped as the
    simulated DDS state (unitree_sdk2py_bridge._dfx_radians_to_normalized)."""
    q = np.asarray(q, float)
    if q.shape != (6,):
        raise ValueError(f'A simulated INSPIRE hand has 6 joints: {q.shape}')
    return np.array([np.clip((hi - x)/(hi - lo), 0., 1.) for x, (lo, hi) in zip(q[::-1], INSPIRE_RANGES_RAD)])


def yaw_of_wxyz(quat) -> float:
    """Heading (rad) of a wxyz quaternion: rotation of the body x axis about world z."""
    w, x, y, z = np.asarray(quat, float)
    return float(np.arctan2(2.*(w*z + x*y), 1. - 2.*(y*y + z*z)))


def tilt_of_wxyz(quat) -> float:
    """Angle (rad) between the body z axis and world z."""
    w, x, y, z = np.asarray(quat, float)/np.linalg.norm(quat)
    return float(np.arccos(np.clip(1. - 2.*(x*x + y*y), -1., 1.)))


def wrap_angle(angle) -> float:
    return float((angle + np.pi) % (2.*np.pi) - np.pi)


def heading_vector(yaw) -> np.ndarray:
    return np.array([np.cos(yaw), np.sin(yaw), 0.])


def world_to_planner(vector, planner_yaw) -> list:
    """World-frame direction -> SONIC's planner frame (x along the heading at which SONIC started control), unit
    length in the horizontal plane; a zero vector stays zero."""
    v = np.zeros(3)
    v[:len(vector)] = np.asarray(vector, float)[:3]
    v[2] = 0.
    norm = np.linalg.norm(v)
    if norm < 1e-9:
        return [0., 0., 0.]
    c, s = np.cos(planner_yaw), np.sin(planner_yaw)
    x, y = v[0]/norm, v[1]/norm
    return [float(c*x + s*y), float(-s*x + c*y), 0.]


class DebugLatch:
    """Latest SONIC ``g1_debug`` message (ZMQ SUB, msgpack), received in a background thread.

    SONIC publishes one message per control tick (gear_sonic_deploy zmq_output_handler.hpp: body_q, last_action,
    token_state, base_quat, init_base_quat, ...; joints in MuJoCo order). ``latest()`` returns the newest message,
    or None until the first one arrives.
    """

    def __init__(self, port=G1_DEBUG_PORT, topic=b'g1_debug'):
        self.port, self.topic = port, topic
        self.lock = threading.Lock()
        self.message, self.count, self.received_at = None, 0, None
        self.stopping = threading.Event()
        self.thread = None
        self.error = None

    def start(self):
        self.thread = threading.Thread(target=self._run, name='g1_debug_latch', daemon=True)
        self.thread.start()

    def _run(self):
        import msgpack
        import zmq
        context = zmq.Context()
        socket = context.socket(zmq.SUB)
        socket.setsockopt(zmq.SUBSCRIBE, self.topic)
        socket.setsockopt(zmq.LINGER, 0)
        socket.connect(f'tcp://127.0.0.1:{self.port}')
        try:
            while not self.stopping.is_set():
                if not socket.poll(50):
                    continue
                while True:  # drain: keep only the newest message
                    try:
                        raw = socket.recv(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    message = msgpack.unpackb(raw[len(self.topic):], raw=False)
                    with self.lock:
                        self.message, self.count, self.received_at = message, self.count + 1, time.monotonic()
        except Exception as exc:  # recorded and raised to the caller by latest()
            self.error = exc
        finally:
            socket.close()
            context.term()

    def latest(self):
        if self.error is not None:
            raise RuntimeError(f'g1_debug subscriber failed: {self.error!r}')
        with self.lock:
            return self.message

    def stop(self):
        self.stopping.set()
        if self.thread is not None:
            self.thread.join(timeout=2.)


def close_simulation_channels(bridge):
    """Join the SDK reader threads before Python unloads the native DDS runtime."""
    if bridge is None:
        return
    # The SDK's Close deletes the native reader/writer and cannot be called
    # twice. Detach each handle first, including on partially initialized bridges.
    with ExitStack() as channels:
        for name in ('low_state_puber', 'odo_state_puber', 'torso_imu_puber', 'wireless_controller_puber',
                     'inspire_hand_state_puber', 'left_hand_state_puber', 'right_hand_state_puber',
                     'low_cmd_suber', 'inspire_hand_cmd_suber', 'left_hand_cmd_suber', 'right_hand_cmd_suber'):
            endpoint = getattr(bridge, name, None)
            if endpoint is not None:
                setattr(bridge, name, None)
                channels.callback(endpoint.Close)


class RobotManager:
    """G1 rev_1_0 + official INSPIRE hands under SONIC in one simulation process.

    Lifecycle: ``launch()`` (optional, before the scene build: SONIC's TensorRT engines load while the scene builds),
    ``start()`` (after ``SceneManager.build()``), then per control period ``begin_period()`` and per physics step
    ``apply_controls()`` / ``observe()`` (TaskEnv.control_period owns the loop), ``reseed()`` after a state restore,
    ``stop()``.
    """

    initial_commands_locked = False

    def __init__(self, scene, out_dir, *, zmq_port=None, debug_port=None, startup_timeout_s=120., arm_control='sonic',
                 reference_dir=None):
        if arm_control not in ('sonic', 'reference_pd'):
            raise ValueError(f'Unknown arm control: {arm_control}')
        self.arm_control, self.arm_override = arm_control, None
        self.stance_override = None
        self.scene = scene
        self.out_dir = Path(out_dir)
        self.dds_domain, default_port, default_debug = controller_endpoint()
        self.zmq_port = default_port if zmq_port is None else zmq_port
        self.debug_port = default_debug if debug_port is None else debug_port
        self.startup_timeout_s = startup_timeout_s
        # Optional SONIC motion reference directory (None: the delivery's reference/example/). SONIC starts from the
        # first motion its directory listing returns, and that order depends on the filesystem; a directory holding
        # one motion makes the startup reference independent of where the checkout lives.
        self.reference_dir = reference_dir
        self.process = self.view = self.config = self.bridge = self.clock = None
        self._lowstate_relay = None
        self.low_cmd_reader = None
        self.context = self.socket = None
        self.controller_dir = None
        self.debug = DebugLatch(self.debug_port)
        self.names = []  # SONIC body joints (29, MJCF order)
        self.obs = None
        self.lockstep_step = 0  # SONIC's simulation clock: consecutive across episodes (a skipped step stops it)
        self.planner_yaw = None
        self.facing_yaw = None  # last commanded facing (world, rad)
        self._command = None
        self.track_arm_positions = False
        self.fixed_planner_upper_body = None
        self.arm_motor_targets = None
        self.applied_body_target = None
        self._packet, self._packet_new = None, False
        self._motion = None  # streamed whole-body motion (stream_motion), else None: planner commands
        self.streamed_upper_body_via_motion = False  # opt-in mirror of native upper references in both inputs
        self.swing_clearance = None
        self._hand_cmd = dict(left=HAND_OPEN.copy(), right=HAND_OPEN.copy())
        self._actuator = None
        self._hand_goal = dict(left=np.zeros(6), right=np.zeros(6))
        self.lock = threading.Lock()
        self.last_obs, self.last_state, self.last_sent = None, 0., 0.
        self.stopping = threading.Event()
        self.heartbeat = threading.Thread(target=self._heartbeat, name='sonic_heartbeat', daemon=True)
        self.timing = dict(lockstep_s=0., hands_s=0., observe_s=0.)

    # lifecycle ------------------------------------------------------------------------------------------------------

    def launch(self):
        """Start the SONIC executable (loopback only). Needs no simulation state."""
        if self.process is not None:
            return
        from datetime import datetime
        import os
        from humanoid_newton.teleop.project_session import _operator_environment
        from humanoid_newton.teleop.sonic_agent_process import SonicAgentProcess
        directory = self.out_dir/'controller'
        if directory.exists():  # a resumed run in the same output directory: one controller log per process
            directory = self.out_dir/f'controller_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}'
        self.controller_dir = directory
        (directory/'mailbox').mkdir(parents=True)
        task = self.scene.profile
        self.process = SonicAgentProcess(task, directory/'sonic', port=self.zmq_port, out_port=self.debug_port,
                                         dds_domain=self.dds_domain,
                                         environment=_operator_environment(task, directory/'mailbox', directory, 15565,
                                                                           False),
                                         timeout_s=self.startup_timeout_s, reference_dir=self.reference_dir)

    def start(self):
        """Seed the standing pose (arms down, hands open), connect DDS/ZMQ, wait for SONIC's CONTROL state and planner,
        then keep SONIC's state lease alive in a heartbeat thread. The scene must be built."""
        import zmq
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import INSPIRE_JOINT_RANGES, UnitreeSdk2Bridge
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message
        from humanoid_newton.teleop.project_session import seed_sonic
        from humanoid_newton.teleop.simulation_clock import SimulationClock
        if not np.allclose(np.asarray(INSPIRE_JOINT_RANGES, float), np.asarray(INSPIRE_RANGES_RAD)):
            raise RuntimeError('INSPIRE joint ranges differ from the controller delivery')
        self.launch()
        scene = self.scene
        self.view, self.config = seed_sonic(scene.sim, scene.profile, scene.definition)
        scene.invalidate()  # seed_sonic wrote the state directly
        self.names = list(self.view.groups['body'])
        if self.arm_control == 'reference_pd':
            from humanoid_newton.engine.arm_reference import ArmReferencePD
            self.arm_override = ArmReferencePD(self.view.source, self.names, UPPER_BODY)
        if [n.split('_hand_', 1)[1].removesuffix('_joint') for n in self.view.groups['right_hand']] != \
                list(INSPIRE_SIM_JOINTS):
            raise RuntimeError(f'Unexpected INSPIRE joint order: {self.view.groups["right_hand"]}')
        q = scene.host('joint_q').copy()
        for name, value in ARMS_DOWN_RAD.items():
            q[scene.joint_q_index('g1/' + name)] = value
        for group in ('left_hand', 'right_hand'):
            for name in self.view.groups[group]:
                q[scene.joint_q_index('g1/' + name)] = 0.  # vendor open
        scene.write_joint_state(q)
        self.obs = self.view.prepare_obs()
        self.planner_yaw = yaw_of_wxyz(self.obs['floating_base_pose'][3:7])
        self.facing_yaw = self.planner_yaw
        ChannelFactoryInitialize(self.dds_domain, 'lo')
        self.bridge = UnitreeSdk2Bridge(self.config)
        self._connect_loopback_relay()
        from humanoid_newton.teleop import latest_low_cmd
        if latest_low_cmd.enabled():
            self.low_cmd_reader = latest_low_cmd.LatestLowCmd(self.bridge)
        self.clock = SimulationClock()
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.bind(f'tcp://127.0.0.1:{self.zmq_port}')
        self.debug.start()
        self._reset_hands()
        self.command(mode=0)
        started, last = time.monotonic(), 0.
        # SONIC cannot report ready before LowState flows, so the scene build since launch() does not count
        self.process.started = started
        while True:  # physics held until SONIC reports CONTROL and planner readiness
            status = self.process.poll()
            self.clock.stamp_paused(self.obs)
            self.bridge.PublishLowState(self.obs)
            now = time.monotonic()
            if status['initialized'] and now - last >= .05:
                self.socket.send(build_command_message(start=not status['control'], stop=False, planner=True))
                last = now
            if status['control'] and status['planner']:
                break
            if now - started > getattr(self.process, 'timeout_s', self.startup_timeout_s):  # includes engine build
                raise TimeoutError(f'SONIC not ready: {status}')
            time.sleep(.01)
        for _ in range(10):  # let the idle planner message land before physics starts
            self._send(self._packet)
            time.sleep(.02)
        with self.lock:  # keep LowState flowing until the first physics step
            self.last_obs, self.last_state = self.obs, time.monotonic()
        self.heartbeat.start()

    def _connect_loopback_relay(self):
        """Keep the latest exact simulation sample alive through blocking native calls."""
        if (self._lowstate_relay is not None or os.environ.get('HB_G1_LOOPBACK_RELAY') != '1'
                or not 100 <= self.dds_domain < 200
                or getattr(self.bridge, '_simulation_lowstate_relay', None) is not None):
            return
        # Only the G1 evaluation launcher opts in. A10 already owns an identical writer.
        from lowstate_relay import LowStateRelay
        relay = LowStateRelay(self.dds_domain, self.controller_dir)
        try:
            self.bridge.low_state_puber.Write = relay.write
        except BaseException:
            relay.close()
            raise
        self._lowstate_relay = relay

    def stop(self):
        self.stopping.set()
        if self.heartbeat.is_alive():
            self.heartbeat.join(timeout=5.)
        self.debug.stop()
        self.low_cmd_reader = None
        try:
            if self.process is not None:
                self.process.close()
                self.process = None
        finally:
            if self._lowstate_relay is not None:
                self._lowstate_relay.close()
                self._lowstate_relay = None
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        if self.context is not None:
            self.context.term()
            self.context = None
        if self.heartbeat.is_alive():
            raise RuntimeError('SONIC heartbeat did not stop before DDS cleanup')
        close_simulation_channels(self.bridge)

    # commands -------------------------------------------------------------------------------------------------------

    def _check_initial_command_lock(self):
        if self.initial_commands_locked:
            raise RuntimeError('Cannot change a standing-start command before recording frame zero')

    def command(self, *, mode=0, movement=None, facing=None, speed=0., height=None, upper_body=None,
                upper_body_velocity=None) -> None:
        """Planner command, held until the next one. ``movement`` and ``facing`` are world-frame directions (only
        their horizontal parts count); ``facing=None`` keeps the last commanded facing and ``movement=None`` moves along
        the facing (zero in static modes such as idle). ``upper_body``: None leaves the upper body to SONIC's planner
        (its own arm swing), else the 17 streamed joints in UPPER_BODY order or all 29 body joints in MJCF order (rad).
        With ``track_arm_positions`` enabled, the arm entries target the live motor servos directly.
        ``fixed_planner_upper_body`` optionally supplies the matching fixed posture for SONIC's balance reference.
        ``height``: squat modes only."""
        self._check_initial_command_lock()
        if self.planner_yaw is None:
            raise RuntimeError('RobotManager.start() first')
        if facing is not None:
            f = np.asarray(facing, float)
            if np.linalg.norm(f[:2]) < 1e-9:
                raise ValueError('facing needs a horizontal direction')
            self.facing_yaw = float(np.arctan2(f[1], f[0]))
        facing_world = heading_vector(self.facing_yaw)
        if movement is not None:
            movement_world = np.asarray(movement, float)
        else:
            movement_world = np.zeros(3) if int(mode) in STATIC_MODES else facing_world
        rows = None
        if upper_body is not None:
            rows = self._upper_body_rows(upper_body, upper_body_velocity)
        self.set_arm_motor_targets(rows if self.track_arm_positions else None)
        self._command = dict(mode=int(mode), movement=np.asarray(movement_world, float)[:3].copy(),
                             facing_yaw=self.facing_yaw, speed=float(speed), height=height, upper_body=rows)
        if self._motion is not None and self.streamed_upper_body_via_motion:
            # Mirror the SAME reference in both native input paths. Delivered
            # binaries may retain the planner upper-body buffer while streamed
            # source revisions clear it. Sending only the motion window leaves
            # that retained buffer stale. Neither path is a motor override.
            with self.lock:
                if rows is not None:
                    self._motion_upper_body(rows)
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_planner_message
        planner_rows = rows
        if self.track_arm_positions and rows is not None:
            # A loaded task can give SONIC its fixed carrying posture while the servos compensate gravity.
            planner_rows = (None if self.fixed_planner_upper_body is None
                            else self._upper_body_rows(self.fixed_planner_upper_body, None))
        packet = build_planner_message(
            mode=int(mode), movement=world_to_planner(movement_world, self.planner_yaw),
            facing=world_to_planner(facing_world, self.planner_yaw), speed=float(speed),
            height=-1. if height is None else float(height),
            upper_body_position=None if planner_rows is None else planner_rows[0].tolist(),
            upper_body_velocity=None if planner_rows is None else planner_rows[1].tolist())
        with self.lock:
            self._packet, self._packet_new = packet, True

    def set_arm_motor_targets(self, rows) -> None:
        """Refresh arm motor position and velocity rows in UPPER_BODY order between planner updates."""
        self._check_initial_command_lock()
        self.arm_motor_targets = None if rows is None else dict(
            zip(UPPER_BODY[3:], zip(rows[0][3:], rows[1][3:], strict=True), strict=True))

    def stream_motion(self, roots, bodies) -> None:
        """Switch SONIC to streamed whole-body motion: ``roots`` (N, 7) pelvis xyz + wxyz, ``bodies`` (N, 29) body
        joints in MJCF order (rad), one frame per 20 ms tick from the next control period on. SONIC anchors the
        reference's first root orientation on the measured base, so it starts from the measured state. The last frame
        is held after the end; ``motion_frame()`` is SONIC's playback frame, ``end_motion()`` returns to the planner.
        The heartbeat never resends a pose window (a repeated window makes SONIC force a catch-up and restart at frame
        0), so the control loop must not pause while streaming."""
        self._check_initial_command_lock()
        roots, bodies = np.asarray(roots, float), np.asarray(bodies, float)
        if roots.ndim != 2 or roots.shape[1] != 7 or bodies.shape != (len(roots), len(self.names)):
            raise ValueError(f'stream_motion takes (N, 7) roots and (N, {len(self.names)}) bodies: '
                             f'{roots.shape}, {bodies.shape}')
        wire = [self.names.index(n) for n in ISAACLAB_JOINTS]
        joints = bodies[:, wire]
        self.arm_motor_targets = None
        with self.lock:
            self._motion = dict(quat=roots[:, 3:7].astype(np.float32), joints=joints.astype(np.float32),
                                velocity=np.gradient(joints, MOTION_DT_S, axis=0).astype(np.float32),
                                k=MOTION_WINDOW - 1, sent=0)
            self._packet, self._packet_new = None, False

    def extend_motion(self, roots, bodies, from_frame: int) -> None:
        """Replace the streamed reference from ``from_frame`` on (frames before it, already in SONIC's windows,
        stay)."""
        self._check_initial_command_lock()
        motion = self._motion
        if motion is None:
            raise RuntimeError('extend_motion while not streaming')
        wire = [self.names.index(n) for n in ISAACLAB_JOINTS]
        joints = np.asarray(bodies, float)[:, wire]
        keep = slice(0, int(from_frame))
        with self.lock:
            motion['quat'] = np.concatenate((motion['quat'][keep], np.asarray(roots, np.float32)[:, 3:7]))
            motion['joints'] = np.concatenate((motion['joints'][keep], joints.astype(np.float32)))
            motion['velocity'] = np.gradient(motion['joints'].astype(float), MOTION_DT_S, axis=0).astype(np.float32)

    def _motion_upper_body(self, rows):
        """Update the next encoder window; caller holds ``lock``.

        Row order is the public UPPER_BODY order. This only changes SONIC input,
        never DDS targets, gains, hand commands or physical state. Past the end
        of a motion, materialize its held final pose up to the next playback row.
        Existing future root/leg references and already consumed rows survive.
        """
        motion = self._motion
        position, velocity = (np.asarray(row, np.float32) for row in rows)
        if not np.isfinite(position).all() or not np.isfinite(velocity).all():
            raise ValueError('Streamed upper-body references must be finite')
        first = max(0, motion['k'] - MOTION_WINDOW + 1)
        padding = first + 1 - len(motion['joints'])
        if padding > 0:
            for key in ('quat', 'joints'):
                motion[key] = np.concatenate((motion[key], np.repeat(motion[key][-1:], padding, axis=0)))
            motion['velocity'] = np.concatenate((motion['velocity'], np.zeros((padding, len(self.names)), np.float32)))
        wire = [ISAACLAB_JOINTS.index(name) for name in UPPER_BODY]
        motion['joints'][first:, wire] = position
        motion['velocity'][first:, wire] = velocity

    def motion_frame(self) -> int | None:
        """The reference frame SONIC plays this tick (its cursor is the window start), None when not streaming."""
        motion = self._motion
        return None if motion is None else max(0, min(motion['k'] - MOTION_WINDOW, len(motion['joints']) - 1))

    def motion_length(self) -> int:
        return 0 if self._motion is None else len(self._motion['joints'])

    def motion_joint_reference(self):
        """Copy the current streamed input in robot joint order, or None.

        This is raw motion input, not a decoded motor target or measured state.
        A retained planner upper-body buffer may override it inside the encoder;
        motion echo alone cannot establish the final encoder input.
        """
        with self.lock:
            motion = self._motion
            if motion is None:
                return None
            frame = self.motion_frame()
            wire = [ISAACLAB_JOINTS.index(name) for name in self.names]
            return dict(frame=frame, joint_positions=motion['joints'][frame, wire].copy(),
                        joint_velocities=motion['velocity'][frame, wire].copy())

    def end_motion(self, upper_body=None) -> None:
        """Back to SONIC's planner, idle, facing the measured heading; ``upper_body`` (MJCF 29 or UPPER_BODY 17) keeps
        the arms streamed (e.g. a holding arm). SONIC re-anchors its heading at the switch, so the planner frame is
        the measured heading from here on."""
        self._check_initial_command_lock()
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message
        with self.lock:
            self._motion = None
        self.planner_yaw = self.yaw()
        self.facing_yaw = self.planner_yaw
        self.command(mode=0, facing=heading_vector(self.planner_yaw), upper_body=upper_body)
        self._send(self._packet)  # the planner message first, fresh when the switch lands
        self._send(build_command_message(start=True, stop=False, planner=True))
        time.sleep(.002)

    def _motion_packets(self) -> list:
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message, pack_pose_message
        motion = self._motion
        k, last = motion['k'], len(motion['joints']) - 1
        frames = [min(max(j, 0), last) for j in range(k - MOTION_WINDOW + 1, k + MOTION_LOOKAHEAD + 1)]
        window = {'body_quat_w': motion['quat'][frames], 'joint_pos': motion['joints'][frames],
                  'joint_vel': motion['velocity'][frames],
                  'frame_index': np.arange(k - MOTION_WINDOW + 1, k + MOTION_LOOKAHEAD + 1, dtype=np.int64)
                  + MOTION_WINDOW}  # positive, consecutive
        packets = [pack_pose_message(window, topic='pose', version=1)]
        if motion['sent'] < MOTION_WINDOW + 5:  # enter streamed motion (repeated: PUB may drop the first message)
            packets.insert(0, build_command_message(start=True, stop=False, planner=False))
        motion['k'] += 1
        motion['sent'] += 1
        return packets

    def _upper_body_rows(self, position, velocity):
        q = np.asarray(position, float)
        index = [self.names.index(n) for n in UPPER_BODY]
        if q.shape == (len(self.names),):
            q = q[index]
        elif q.shape != (len(UPPER_BODY),):
            raise ValueError(f'upper_body takes {len(UPPER_BODY)} streamed or {len(self.names)} body joints: {q.shape}')
        if velocity is None:
            v = np.zeros_like(q)
        else:
            v = np.asarray(velocity, float)
            if v.shape == (len(self.names),):
                v = v[index]
            elif v.shape != q.shape:
                raise ValueError(f'upper_body_velocity shape {v.shape} does not match upper_body')
        return q, v

    def update_arm_joint_reference(self, position, velocity=None):
        """Update experimental arm motor references without resending a gait packet.

        An existing streamed upper body is required. Legs, waist, planner
        direction/speed and the native planner packet remain unchanged.
        """
        if self.arm_override is None or self._command.get('upper_body') is None:
            raise ValueError('Arm-only reference requires reference_pd and a held upper body')
        names = {self.names[i] for i in self.arm_override.arm}
        if set(position) != names or (velocity is not None and set(velocity) != names):
            raise ValueError('Arm-only reference requires exactly the registered fourteen arm joints')
        q, v = (row.copy() for row in self._command['upper_body'])
        for name in names:
            index = UPPER_BODY.index(name)
            q[index] = position[name]
            v[index] = 0. if velocity is None else velocity[name]
        if not np.isfinite(q).all() or not np.isfinite(v).all():
            raise ValueError('Nonfinite arm-only reference')
        self._command['upper_body'] = (q, v)

    def set_arm_contact_force(self, side, force_world, point_world, *, body=None):
        """Experimental arm-reference mode: contact force feed-forward through motor torques."""
        if self.arm_override is None:
            raise ValueError('Arm contact force requires the experimental reference_pd run mode')
        self.arm_override.set_contact_force(side, force_world, point_world, body=body)

    def set_empty_wrist_reference(self, reference=None, *, transition_s=0.):
        """Opt-in pitch/yaw motor references when native walking has no streamed arms.

        Preserve the native forearm roll, arm swing, gait packet and all gains.
        An explicit manipulation reference takes precedence over this fallback.
        """
        if self.arm_override is None:
            if reference is not None:raise ValueError('Empty wrist reference requires reference_pd')
            return
        if reference is None:
            self.arm_override.empty_wrist_reference=None
            return
        values=np.asarray(reference,float)
        if values.shape!=(2,) or not np.isfinite(values).all():
            raise ValueError('Empty wrist reference requires finite pitch/yaw radians')
        if not np.isfinite(transition_s) or transition_s<0.:
            raise ValueError('Empty arm transition requires finite nonnegative seconds')
        if self.arm_override.empty_arm_transition_s!=float(transition_s):
            self.arm_override._empty_transition=None
        self.arm_override.empty_wrist_reference=values.copy()
        self.arm_override.empty_arm_transition_s=float(transition_s)

    def set_arm_payload_support(self, side, force_world):
        """Experimental payload weight compensation, applied through arm motors only."""
        if self.arm_override is None:
            raise ValueError('Payload support requires the experimental reference_pd run mode')
        self.arm_override.set_payload_support(side, force_world)

    def set_arm_reference_friction(self, side=None):
        """Compensate streamed arm motion using only the registered friction profile.

        None disables the opt-in feed-forward. Physical friction, gains, limits,
        hand motors and native policy motion remain unchanged.
        """
        if side not in (None, 'left', 'right'):
            raise ValueError('Reference friction requires left, right or None')
        if self.arm_override is None:
            if side is not None:
                raise ValueError('Reference friction requires reference_pd run mode')
            return
        parameters = {}
        if side is not None:
            from humanoid_newton.engine.joint_friction import applied_joint_friction
            from humanoid_newton.runtime.project_catalog import asset_file
            profile = applied_joint_friction(asset_file('robot:g1', 'motor_friction'))
            parameters = {self.names[i]: profile[self.names[i]] for i in self.arm_override.arm
                          if self.names[i].startswith(side+'_') and self.names[i] in profile}
        self.arm_override.set_reference_friction(parameters)

    def set_arm_reference_acceleration(self, acceleration=None):
        """Opt-in inertia compensation at explicit streamed-arm accelerations."""
        if self.arm_override is None:
            if acceleration:
                raise ValueError('Reference acceleration requires reference_pd run mode')
            return
        self.arm_override.set_reference_acceleration(acceleration)

    def set_waist_reference_pd(self, enabled, *, loads=()):
        """Opt-in waist reference PD; full stance references retain priority."""
        if self.arm_override is None:
            if enabled:
                raise ValueError('Waist reference PD requires reference_pd run mode')
            return
        self.arm_override.set_waist_reference(enabled, loads=loads)

    def set_stance_reference(self, root, joints, velocity=None, *, support=('left', 'right'), scope='full', loads=(),
                             support_contacts=None, support_geometry='measured_points'):
        """Opt-in quasistatic leg/waist motor references; no physical support is added."""
        if self.arm_override is None:
            raise ValueError('Experimental stance references require reference_pd')
        if self.stance_override is None:
            from humanoid_newton.engine.stance_reference import StanceReferencePD
            self.stance_override = StanceReferencePD(self.arm_override.model, self.names)
        self.stance_override.set_reference(root, joints, velocity, support=support, scope=scope, loads=loads,
                                          support_contacts=support_contacts, support_geometry=support_geometry)

    def set_swing_clearance(self, extra_m, *, reference_height_m=.06, ramp_s=.08):
        """Opt-in experimental swing-leg target offsets; native gains/model stay unchanged."""
        if not extra_m:
            self.swing_clearance = None
            return
        if self.arm_override is None:
            raise ValueError('Swing clearance experiment requires reference_pd mode')
        from humanoid_newton.engine.swing_clearance import SwingClearance
        self.swing_clearance = SwingClearance(self.arm_override.model,self.names,float(extra_m),
            reference_height_m=reference_height_m,ramp_s=ramp_s)

    def clear_stance_reference(self, transition_s=.6):
        """Return leg/waist torque ownership to SONIC before native locomotion."""
        if self.stance_override is not None:
            self.stance_override.clear(self.time_s, transition_s)

    def set_arm_grip_coupling(self, enabled):
        """Experimental consensus of the two retained hand-reference frames."""
        if self.arm_override is None:
            raise ValueError('Arm grip coupling requires the experimental reference_pd run mode')
        self.arm_override.set_grip_coupling(enabled)

    def set_arm_aperture_compliance(self, enabled, *, preserve_wrists=False):
        """Opt-in paired-force aperture compliance for the experimental arm controller."""
        if self.arm_override is None:
            if enabled:
                raise ValueError('Arm aperture compliance requires the experimental reference_pd run mode')
            return
        self.arm_override.aperture_compliance = bool(enabled)
        self.arm_override.aperture_preserve_wrists = bool(preserve_wrists)

    def set_arm_policy_blend(self, fraction, *, wrist_fraction=None):
        """Blend native SONIC arm torques into the experimental loaded arm control."""
        value = float(fraction)
        if not np.isfinite(value) or not 0. <= value <= 1.:
            raise ValueError('Arm policy blend requires a finite fraction in [0, 1]')
        if wrist_fraction is not None and (not np.isfinite(wrist_fraction) or not 0. <= wrist_fraction <= 1.):
            raise ValueError('Wrist policy blend requires a finite fraction in [0, 1]')
        if self.arm_override is None:
            if value or wrist_fraction:
                raise ValueError('Arm policy blend requires the experimental reference_pd run mode')
            return
        self.arm_override.policy_blend = value
        self.arm_override.policy_wrist_blend = None if wrist_fraction is None else float(wrist_fraction)

    def clear_arm_contact_forces(self):
        if self.arm_override is not None:
            self.arm_override.clear_contact_forces()

    def set_hands(self, left=None, right=None) -> None:
        """INSPIRE commands in the real hand's order and units (INSPIRE_ORDER, normalized, 1 = open); None keeps that
        hand's command. The joints follow through the real hand's response (InspireDfxActuatorModel: 0.11 s dead
        time, then speed-limited: fingers 2.4 /s, thumb 1.36 /s) and the simulated hand PD."""
        self._check_initial_command_lock()
        for side, values in (('left', left), ('right', right)):
            if values is None:
                continue
            v = np.asarray(values, float)
            if v.shape != (6,) or not np.isfinite(v).all():
                raise ValueError(f'{side} INSPIRE command needs 6 finite values: {values}')
            self._hand_cmd[side] = np.clip(v, 0., 1.)
        self._actuator.command(np.concatenate([self._hand_cmd['right'], self._hand_cmd['left']]), self.time_s)

    def _reset_hands(self, seed_measured=False):
        from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import InspireDfxActuatorModel, InspireDriveCompression
        sides = ('right', 'left')
        self._hand_cmd = {side: sim_to_inspire(self.obs[f'{side}_hand_q']) if seed_measured else HAND_OPEN.copy()
                          for side in sides}
        self._actuator = InspireDfxActuatorModel(
            initial_position=np.concatenate([self._hand_cmd[side] for side in sides]) if seed_measured else None)
        self._drive = InspireDriveCompression()  # the reading includes the drive's give under load
        if getattr(self, 'bridge', None) is not None:
            self.bridge.inspire_drive = self._drive
        self._hand_goal = {side: inspire_to_sim(command) for side, command in self._hand_cmd.items()}
        self._hand_state = None

    # measured state -------------------------------------------------------------------------------------------------

    @property
    def time_s(self) -> float:
        """SONIC clock time (s): continues across episodes."""
        return self.lockstep_step*self.scene.dt_s

    def pelvis_pose(self):
        """Measured pelvis position (3,) and orientation (wxyz, 4), world frame."""
        pose = np.asarray(self.obs['floating_base_pose'], float)
        return pose[:3].copy(), pose[3:7].copy()

    def yaw(self) -> float:
        return yaw_of_wxyz(self.obs['floating_base_pose'][3:7])

    def base_velocity(self) -> np.ndarray:
        """Floating-base velocity as MuJoCo's free joint reports it: linear (world), angular (body)."""
        return np.asarray(self.obs['floating_base_vel'], float).copy()

    def hand_q_rad(self) -> dict:
        return {side: np.asarray(self.obs[side + '_hand_q'], float).copy() for side in ('left', 'right')}

    def hand_state(self) -> dict:
        """Measured INSPIRE state as the real driver reports it (rt/inspire/state): refreshed on a fixed
        INSPIRE_STATE_PERIOD_S grid (the first read in each 1/15 s slot) and held in between, so recordings, policy
        observations and experts see the real rate whatever the reading rate: 15 Hz, the real driver's usual interval
        (in real demos 71 % of the updates are 2 frames apart at 30 fps; skipped updates are not modelled)."""
        slot = int(np.floor(self.time_s/INSPIRE_STATE_PERIOD_S + 1e-6))
        if self._hand_state is None or slot != self._hand_state[0]:
            self._hand_state = (slot, {side: sim_to_inspire(self._drive.reading_q(self.obs, side))
                                       for side in ('left', 'right')})
        return {side: v.copy() for side, v in self._hand_state[1].items()}

    def hand_cmd(self) -> dict:
        return {side: v.copy() for side, v in self._hand_cmd.items()}

    def latest_debug(self):
        return self.debug.latest()

    def held_command(self) -> dict:
        return dict(self._command)

    # control period (TaskEnv.control_period owns the loop) ---------------------------------------------------------

    def begin_period(self):
        """A changed planner packet goes out before the DDS state that triggers SONIC's next policy tick."""
        if self.lockstep_step % CONTROL_STEPS:
            raise RuntimeError(f'Control periods start on a SONIC tick: step {self.lockstep_step}')
        if self._motion is not None:
            with self.lock:
                if self.streamed_upper_body_via_motion and self._packet_new:
                    if self._packet is not None:
                        self.socket.send(self._packet)
                    self._packet_new = False
                for packet in self._motion_packets():
                    self.socket.send(packet)
                self.last_sent = time.monotonic()
            time.sleep(.002)
            return
        with self.lock:
            packet, new = self._packet, self._packet_new
            self._packet_new = False
        if new:
            self._send(packet)
            time.sleep(.002)

    def apply_controls(self):
        """Lockstep SONIC, optional experimental arm references, and official INSPIRE hand PD."""
        from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import INSPIRE_SIM_KD, INSPIRE_SIM_KP
        from humanoid_newton.engine.sonic import command_torques
        t0 = time.perf_counter()
        step, obs = self.lockstep_step, self.obs
        self.clock.stamp(obs, step)
        while True:
            self._publish(obs)
            if (self.low_cmd_reader.wait_for_action(self.clock, step) if self.low_cmd_reader is not None
                    else self.clock.wait_for_action(self.bridge, step)):
                break
            self.process.poll()
        with self.bridge.low_cmd_lock:
            if not self.clock.ready(self.bridge.low_cmd, step):
                raise RuntimeError('SONIC action changed under the lock')
            commands = command_torques(self.bridge, obs, {'body': self.names}, self.view.limits,
                                      self.view.gain_factors, joint_targets=self.arm_motor_targets)
            if self.arm_motor_targets is not None:
                motors = self.bridge.low_cmd.motor_cmd
                self.applied_body_target = [float(self.arm_motor_targets[name][0] if name in self.arm_motor_targets
                                                  else motors[i].q) for i, name in enumerate(self.names)]
            else:
                self.applied_body_target = None
            if self.arm_override is not None:
                self.arm_override.apply(commands, obs, self.bridge.low_cmd, self.view.limits,
                                        self.held_command().get('upper_body'), policy_tick=step//CONTROL_STEPS,
                                        time_s=self.time_s)
            if self.stance_override is not None:
                self.stance_override.apply(commands, obs, self.bridge.low_cmd, self.view.limits,
                                           policy_tick=step//CONTROL_STEPS, time_s=self.time_s)
            if self.arm_override is not None and getattr(self.arm_override, 'waist_reference_enabled', False):
                self.arm_override.apply_waist(commands, obs, self.bridge.low_cmd, self.view.limits,
                    self.held_command().get('upper_body'),
                    active=self.stance_override is None or self.stance_override.reference is None)
            if self.swing_clearance is not None:
                if self.stance_override is not None and self.stance_override.reference is not None:
                    raise RuntimeError('Swing clearance and quasistatic stance cannot own the same leg targets')
                self.swing_clearance.apply(commands,obs,self.bridge.low_cmd,self.view.limits,
                    reference=self.debug.latest(),enabled=self.held_command()['mode'] in (1,2,20,21),
                    policy_tick=step//CONTROL_STEPS,time_s=self.time_s,gain_factors=self.view.gain_factors)
        t1 = time.perf_counter()
        measured = np.concatenate([sim_to_inspire(self._drive.reading_q(obs, 'right')),
                                   sim_to_inspire(self._drive.reading_q(obs, 'left'))])
        applied = self._actuator.step(self.time_s, measured)  # right 0:6, left 6:12, INSPIRE_ORDER
        self._hand_goal = dict(right=inspire_to_sim(applied[:6]), left=inspire_to_sim(applied[6:]))
        hand_tau = {}
        for side in ('left', 'right'):
            group = side + '_hand'
            names = self.view.groups[group]
            limits = np.array([self.view.limits[n] for n in names])
            tau = np.clip(INSPIRE_SIM_KP*(self._hand_goal[side] - obs[group + '_q'])
                          - INSPIRE_SIM_KD*obs[group + '_dq'], -limits, limits)
            commands.update({n: float(v) for n, v in zip(names, tau)})
            hand_tau[side] = tau
        self._drive.step(self.time_s, hand_tau, {side: obs[side + '_hand_dq'] for side in ('left', 'right')})
        # a one-way soft volume stops the fingers that close on it (SoftVolumeSolver.finger_feedback)
        feedback = getattr(getattr(self.scene.manager, '_solver', None), 'finger_feedback', None)
        if feedback is not None:
            manager = self.scene.manager
            feedback(manager.get_state_0(), manager.get_control(),
                     {n: commands[n] for side in ('left', 'right') for n in self.view.groups[side + '_hand']},
                     self.scene.dt_s)
        self.view.inspire_self_lock({n: float(g) for side in ('left', 'right')
                                     for n, g in zip(self.view.groups[side + '_hand'], self._hand_goal[side])}, obs)
        self.view.write_named_controls(commands)
        self.timing['lockstep_s'] += t1 - t0
        self.timing['hands_s'] += time.perf_counter() - t1
        # Read-only callers may retain the actual values written above. This
        # return value supplies no command and does not change execution.
        return commands

    def observe(self):
        """After a physics step: new proprioception, SONIC clock advanced."""
        t0 = time.perf_counter()
        self.obs = self.view.prepare_obs()
        self.lockstep_step += 1
        self.timing['observe_s'] += time.perf_counter() - t0

    def reseed(self, *, preserve_hands=False, seed_measured_hands=False, standing_upper_body=None):
        """After the scene state was written (restore, placements): fresh observation, hands open in the hand model,
        idle command facing the new measured heading. SONIC's clock continues: the heartbeat keeps republishing the
        last stamped state until the next control period publishes this one with the next lockstep step.
        ``preserve_hands`` retains an already verified preshape and its actuator response state during an
        explicitly initialized robot pose; default episode resets still open both hands.
        """
        self.obs = self.view.prepare_obs()
        self.stance_override = None
        self.swing_clearance = None
        if not preserve_hands:
            self._reset_hands(seed_measured_hands)
        self.command(mode=0, facing=heading_vector(self.yaw()), upper_body=standing_upper_body)

    # transport ------------------------------------------------------------------------------------------------------

    def send_command_now(self) -> None:
        """Send the held planner packet immediately. Opt-in motion-window
        mirroring also places the same upper-body values in the pose window,
        supporting binaries with retained or cleared planner buffers. It never
        adds a motor-control channel. Receipt alone is not encoder-use proof."""
        with self.lock:
            packet = self._packet
        if packet is not None:
            self._send(packet)

    def _send(self, packet):
        with self.lock:
            self.socket.send(packet)
            self.last_sent = time.monotonic()

    def _publish(self, obs):
        with self.lock:
            self.bridge.PublishLowState(obs)
            self.last_obs, self.last_state = obs, time.monotonic()

    def _heartbeat(self):
        """SONIC stops after 500 ms without LowState and drops planner input after 1 s: while the main loop pauses
        (setup, recording, planning), republish the last state and planner packet."""
        while not self.stopping.wait(.05):
            with self.lock:
                now = time.monotonic()
                if self.last_obs is not None and now - self.last_state > .05:
                    self.bridge.PublishLowState(self.last_obs)
                    self.last_state = now
                if self._packet is not None and now - self.last_sent > .1:
                    self.socket.send(self._packet)
                    self.last_sent = now
