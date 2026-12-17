"""Drive the delivered SONIC C++ policy with streamed upper-body joint targets.

SONIC stands (planner idle) while the 17 waist+arm joints follow targets sent in the
planner message's `upper_body_position`/`upper_body_velocity` fields. Physics runs in
the project's simulation-clock lockstep (`SONIC_SIM_LOCKSTEP=1`, loopback DDS only):
one SONIC action per four 5 ms physics steps. Hands are not commanded through SONIC.

`arm_control='pd'` follows KPI (kpi-robot.github.io, Sec. III-B): SONIC still commands legs
and waist and observes the actual arms, but the 14 arm motors ignore SONIC's targets and
track the streamed reference with SONIC's own PD gains plus model gravity compensation.

`arm_control='kpi'` is the paper's realization: SONIC gets VR three-point targets (encoder
mode 1; wrists and head from FK of the reference, in the pelvis frame) and commands legs and
waist; each arm gets Cartesian impedance at the hand base, every physics step:
tau = J^T (Kp e - Kd v) + gravity + null-space posture, Kd critically damped on the arm's
operational-space inertia. Rotational stiffness and null-space gains are not given in the
paper and are chosen here.
"""
from pathlib import Path
import threading
import time

import numpy as np

# VR three-point frames and local offsets (gear_sonic/utils/teleop/vis/vr3pt_pose_visualizer.py:73-85,
# g1_deploy_onnx_ref.cpp:1145-1149); order left wrist, right wrist, head.
VR_3POINT = [('left_wrist_yaw_link', (.18, -.025, 0.)), ('right_wrist_yaw_link', (.18, .025, 0.)),
             ('torso_link', (0., 0., .35))]
KPI_STIFFNESS_N_M, KPI_ROT_STIFFNESS_NM_RAD = 1000., 20.  # translational: KPI's upper bound (tracking)
KPI_NULL_KP, KPI_NULL_KD = 10., 1.

# Order decoded by zmq_manager.hpp / upper_body_joint_isaaclab_order_in_mujoco_index.
UPPER_BODY = ['waist_yaw_joint', 'waist_roll_joint', 'waist_pitch_joint',
              *[f'{side}_{joint}_joint' for joint in ('shoulder_pitch', 'shoulder_roll', 'shoulder_yaw', 'elbow',
                                                      'wrist_roll', 'wrist_pitch', 'wrist_yaw')
                for side in ('left', 'right')]]


def launch_sonic(task, directory, *, port=None, camera_port=15565):
    """Start the delivered SONIC executable before the simulation is built: loading its TensorRT engines takes ~27 s
    and needs no simulation state, so it can overlap the ~25 s scene build. Pass the result to SonicUpperBody.
    DDS domain and ports: env/robot.py controller_endpoint (SONIC_DDS_DOMAIN, SONIC_ZMQ_PORT, SONIC_ZMQ_OUT_PORT; a
    private network namespace needs none of them); `port` overrides the planner-input port."""
    from humanoid_newton.env.robot import controller_endpoint
    from humanoid_newton.teleop.project_session import _operator_environment
    from humanoid_newton.teleop.sonic_agent_process import SonicAgentProcess
    directory = Path(directory)
    mailbox = directory/'mailbox'
    mailbox.mkdir(parents=True)
    domain, default_port, out_port = controller_endpoint()
    return SonicAgentProcess(task, directory/'sonic', port=default_port if port is None else port, out_port=out_port,
                             dds_domain=domain,
                             environment=_operator_environment(task, mailbox, directory, camera_port, False))


class SonicUpperBody:
    def __init__(self, task, view, config, directory, *, port=None, camera_port=15565, target_alpha=None,
                 arm_control='sonic', mjcf=None, process=None):
        import zmq
        from humanoid_newton.env.robot import controller_endpoint
        port = controller_endpoint()[1] if port is None else port  # planner-input ZMQ port of this run's controller
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize
        from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import UnitreeSdk2Bridge
        from humanoid_newton.teleop.simulation_clock import SimulationClock
        self.view, self.names = view, list(view.groups['body'])
        self.index = [self.names.index(n) for n in UPPER_BODY]
        if arm_control not in ('sonic', 'pd', 'pd_waist', 'kpi'):
            raise ValueError(f'Unknown arm control: {arm_control}')
        self.arm_control, self.arm_ref = arm_control, None
        # kpi: optional commanded world pose of right_hand_base_link (position, scipy Rotation); the
        # impedance tracks it directly instead of FK of the joint reference.
        self.right_hand_target = None
        # Optional planner locomotion sent with the streamed upper body: dict(mode=1, movement=[x, y, 0], facing=[x, y,
        # 0], speed=m/s) in SONIC's planner frame (the robot's heading when SONIC started; facing [1, 0, 0] keeps that
        # heading). None: stand (planner idle).
        self.locomotion = None
        if arm_control != 'sonic':  # 'pd_waist' also takes the waist away from SONIC (legs only)
            import mujoco
            self.arm = [i for i, n in enumerate(self.names) if '_shoulder_' in n or '_elbow_' in n or '_wrist_' in n
                        or (arm_control == 'pd_waist' and n.startswith('waist_'))]
            self.model = mujoco.MjModel.from_xml_path(str(mjcf))
            self.data = mujoco.MjData(self.model)
            self.qadr = [int(self.model.joint(n).qposadr[0]) for n in self.names]
            self.arm_dof = [int(self.model.joint(self.names[i]).dofadr[0]) for i in self.arm]
            self.ref_data = mujoco.MjData(self.model)
            self.sides = {side: dict(body=self.model.body(f'{side}_hand_base_link').id,
                                     joints=[i for i in self.arm if self.names[i].startswith(side)],
                                     dofs=[d for i, d in zip(self.arm, self.arm_dof) if self.names[i].startswith(side)])
                          for side in ('left', 'right')}
        from humanoid_newton.env.robot import controller_endpoint
        ChannelFactoryInitialize(controller_endpoint()[0], 'lo')
        self.bridge = UnitreeSdk2Bridge(config)
        self.clock = SimulationClock()
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.PUB)
        self.socket.setsockopt(zmq.LINGER, 0)
        self.socket.bind(f'tcp://127.0.0.1:{port}')
        self.process = process or launch_sonic(task, directory, port=port, camera_port=camera_port)
        self.packet, self.last_sent = None, 0.
        # Optional per-physics-step low-pass of SONIC's joint position targets (motor-driver-like);
        # None applies SONIC's commands unchanged.
        self.target_alpha, self.filtered_q = target_alpha, None
        # SONIC stops after 500 ms without LowState; renders and planning pause the main loop.
        self.lock, self.last_obs, self.last_state = threading.Lock(), None, 0.
        self.stopping = threading.Event()
        self.heartbeat = threading.Thread(target=self._heartbeat, daemon=True)

    def start(self, obs, row, timeout_s=120.):
        """Hold physics until SONIC reports CONTROL and planner readiness."""
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_command_message
        started, last = time.monotonic(), 0.
        # SONIC cannot report ready before LowState flows, so the scene build since launch_sonic() does not count
        self.process.started = started
        timeout_s = max(timeout_s, getattr(self.process, 'timeout_s', 0.))  # includes a first-start engine build
        while True:
            status = self.process.poll()
            self.clock.stamp_paused(obs)
            self.bridge.PublishLowState(obs)
            now = time.monotonic()
            if status['initialized'] and now - last >= .05:
                self.socket.send(build_command_message(start=not status['control'], stop=False, planner=True))
                last = now
            if status['control'] and status['planner']:
                break
            if now - started > timeout_s:
                raise TimeoutError(f'SONIC not ready: {status}')
            time.sleep(.01)
        for _ in range(10):  # let the idle planner message land before physics starts
            self.send(row, np.zeros_like(row))
            time.sleep(.02)
        # Keep LowState flowing until the first physics step: callers may spend >500 ms on setup.
        with self.lock:
            self.last_obs, self.last_state = obs, time.monotonic()
        self.heartbeat.start()

    def _publish(self, obs):
        with self.lock:
            self.bridge.PublishLowState(obs)
            self.last_obs, self.last_state = obs, time.monotonic()

    def _heartbeat(self):
        while not self.stopping.wait(.05):
            with self.lock:
                now = time.monotonic()
                if self.last_obs is not None and now - self.last_state > .05:
                    self.bridge.PublishLowState(self.last_obs)
                    self.last_state = now
                if self.packet is not None and now - self.last_sent > .1:
                    self.socket.send(self.packet)
                    self.last_sent = now

    def send(self, row, velocity):
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import build_planner_message
        self.arm_ref = (np.asarray(row, float).copy(), np.asarray(velocity, float).copy())
        if self.arm_control == 'kpi':
            position, orientation = self._three_point(row)
            packet = build_planner_message(mode=0, movement=[0., 0., 0.], facing=[1., 0., 0.], speed=0.,
                                           vr_3pt_position=position, vr_3pt_orientation=orientation)
            with self.lock:
                self.packet = packet
                self.socket.send(packet)
                self.last_sent = time.monotonic()
            time.sleep(.002)
            return
        locomotion = self.locomotion or dict(mode=0, movement=[0., 0., 0.], facing=[1., 0., 0.], speed=0.)
        packet = build_planner_message(**locomotion,
                                       upper_body_position=np.asarray(row)[self.index].tolist(),
                                       upper_body_velocity=np.asarray(velocity)[self.index].tolist())
        with self.lock:
            self.packet = packet
            self.socket.send(packet)
            self.last_sent = time.monotonic()
        time.sleep(.002)  # ZMQ before the DDS state that triggers this policy tick

    def keepalive(self, obs, step):
        """While physics is paused (e.g. waiting for cuRobo), keep SONIC's 1 s input lease."""
        self.process.poll()
        self.clock.stamp(obs, step)
        self._publish(obs)

    def body_commands(self, obs, step):
        """Lockstep: publish this step's state, wait for SONIC's matching action, return PD torques."""
        from humanoid_newton.engine.sonic import command_torques
        self.clock.stamp(obs, step)
        while True:
            self._publish(obs)
            if self.clock.wait_for_action(self.bridge, step):
                break
            self.process.poll()
        with self.bridge.low_cmd_lock:
            if not self.clock.ready(self.bridge.low_cmd, step):
                raise RuntimeError('SONIC action changed under the lock')
            if self.arm_control == 'kpi':
                return self._arm_impedance(obs, command_torques(self.bridge, obs, {'body': self.names}, self.view.limits))
            if self.arm_control != 'sonic':
                return self._arm_override(obs, command_torques(self.bridge, obs, {'body': self.names}, self.view.limits))
            if self.target_alpha is None:
                return command_torques(self.bridge, obs, {'body': self.names}, self.view.limits)
            cmd = [self.bridge.low_cmd.motor_cmd[i] for i in range(len(self.names))]
            target = np.array([c.q for c in cmd])
            self.filtered_q = target if self.filtered_q is None else \
                self.filtered_q + self.target_alpha*(target - self.filtered_q)
            q, dq = np.asarray(obs['body_q']), np.asarray(obs['body_dq'])
            return {n: float(np.clip(c.tau + c.kp*(fq - q[i]) + c.kd*(c.dq - dq[i]), -self.view.limits[n], self.view.limits[n]))
                    for i, (n, c, fq) in enumerate(zip(self.names, cmd, self.filtered_q))}

    def _reference_fk(self, row, base=(0., 0., 0., 1., 0., 0., 0.)):
        import mujoco
        d = self.ref_data
        d.qpos[:7] = base
        d.qpos[self.qadr] = row
        mujoco.mj_kinematics(self.model, d)
        return d

    def _three_point(self, row):
        """Wrist/head targets of the reference posture in the pelvis frame (positions, wxyz quats)."""
        import mujoco
        d = self._reference_fk(row)
        position, orientation = [], []
        for body, offset in VR_3POINT:
            b = self.model.body(body).id
            position += (d.xpos[b] + d.xmat[b].reshape(3, 3) @ np.asarray(offset)).tolist()
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, d.xmat[b])
            orientation += quat.tolist()
        return position, orientation

    def _arm_impedance(self, obs, commands):
        """KPI Eq. (6) per hand: tau = J^T(Kp e - Kd v) + gravity + null-space posture."""
        import mujoco
        from scipy.spatial.transform import Rotation
        m, d = self.model, self.data
        d.qpos[:7] = obs['floating_base_pose']
        d.qpos[self.qadr] = obs['body_q']
        d.qvel[:] = 0.
        mujoco.mj_forward(m, d)  # qvel = 0: qfrc_bias is gravity only; qM at the measured pose
        M = np.zeros((m.nv, m.nv))
        mujoco.mj_fullM(m, d, M)
        q, dq = np.asarray(obs['body_q']), np.asarray(obs['body_dq'])
        q_ref = self.arm_ref[0]
        # Hand targets: reference waist/arms on the measured pelvis, so waist sway is corrected at the hand.
        ref = self._reference_fk(q_ref, obs['floating_base_pose'])
        stiffness = np.r_[[KPI_STIFFNESS_N_M]*3, [KPI_ROT_STIFFNESS_NM_RAD]*3]
        for name, side in self.sides.items():
            b, joints, dofs = side['body'], side['joints'], side['dofs']
            jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
            mujoco.mj_jacBody(m, d, jp, jr, b)
            J = np.vstack((jp, jr))[:, dofs]
            r_now = Rotation.from_matrix(d.xmat[b].reshape(3, 3))
            p_ref, r_ref = ref.xpos[b], Rotation.from_matrix(ref.xmat[b].reshape(3, 3))
            if name == 'right' and self.right_hand_target is not None:
                p_ref, r_ref = self.right_hand_target
            e = np.r_[p_ref - d.xpos[b], (r_ref*r_now.inv()).as_rotvec()]
            v = J @ dq[joints]
            m_inv = np.linalg.inv(M[np.ix_(dofs, dofs)])
            lam = np.linalg.inv(J @ m_inv @ J.T + 1e-6*np.eye(6))
            w, U = np.linalg.eigh(lam)
            lam_sqrt = U @ np.diag(np.sqrt(np.clip(w, 0., None))) @ U.T
            damping = lam_sqrt @ np.diag(np.sqrt(stiffness)) + np.diag(np.sqrt(stiffness)) @ lam_sqrt  # critical
            tau = J.T @ (stiffness*e - damping @ v)
            j_bar = m_inv @ J.T @ lam  # dynamically consistent null space
            null = np.eye(len(dofs)) - J.T @ j_bar.T
            tau += null @ (KPI_NULL_KP*(q_ref[joints] - q[joints]) - KPI_NULL_KD*dq[joints])
            tau += d.qfrc_bias[dofs]
            for i, t in zip(joints, tau):
                n = self.names[i]
                commands[n] = float(np.clip(t, -self.view.limits[n], self.view.limits[n]))
        return commands

    def _arm_override(self, obs, commands):
        """Arm torque = SONIC's kp/kd on the streamed reference + gravity at the measured pose."""
        import mujoco
        d = self.data
        d.qpos[:7] = obs['floating_base_pose']
        d.qpos[self.qadr] = obs['body_q']
        d.qvel[:] = 0.
        mujoco.mj_forward(self.model, d)  # qvel = 0: qfrc_bias is gravity only
        q, dq = np.asarray(obs['body_q']), np.asarray(obs['body_dq'])
        q_ref, dq_ref = self.arm_ref
        for i, dof in zip(self.arm, self.arm_dof):
            c, n = self.bridge.low_cmd.motor_cmd[i], self.names[i]
            tau = d.qfrc_bias[dof] + c.kp*(q_ref[i] - q[i]) + c.kd*(dq_ref[i] - dq[i])
            commands[n] = float(np.clip(tau, -self.view.limits[n], self.view.limits[n]))
        return commands

    def close(self):
        from humanoid_newton.env.robot import close_simulation_channels
        self.stopping.set()
        if self.heartbeat.is_alive():
            self.heartbeat.join(timeout=5.)
        for name, method in (('process', 'close'), ('socket', 'close'), ('context', 'term')):
            resource = getattr(self, name, None)
            if resource is not None:
                getattr(resource, method)()
                setattr(self, name, None)
        if self.heartbeat.is_alive():
            raise RuntimeError('SONIC heartbeat did not stop before DDS cleanup')
        close_simulation_channels(self.bridge)
