"""Newton/MuJoCo-Warp simulation backend connected to the Unitree DDS bridge."""

from pathlib import Path
import os
import signal
import threading
from threading import Thread
import time
from typing import Any, Dict

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from gear_sonic.utils.mujoco_sim.robot import Robot
from gear_sonic.utils.mujoco_sim.unitree_sdk2py_bridge import ElasticBand, UnitreeSdk2Bridge

GEAR_SONIC_ROOT = Path(__file__).resolve().parents[3]


class NewtonEnv:
    """One Newton world whose motor I/O is exposed through UnitreeSdk2Bridge."""

    def __init__(self, config: Dict[str, Any], *, onscreen: bool = True):
        # Keep Newton optional for users who only install the regular MuJoCo environment.
        try:
            # Loading PyOpenGL after pyglet creates its context can make
            # glCreateShader segfault on NVIDIA/X11, so load it first.
            import OpenGL.GL  # noqa: F401, I001
            import newton
            import warp as wp
        except ImportError as exc:
            raise RuntimeError(
                "The Newton backend is not installed. Activate .venv_newton before using "
                "--simulator newton."
            ) from exc

        self.newton = newton
        self.wp = wp
        self.config = config
        self.robot = Robot(config)
        self.sim_dt = float(config["SIMULATE_DT"])
        self.sim_time = 0.0
        self.unitree_bridge = None
        self.last_torques = None
        self.elastic_band = ElasticBand() if config.get("ENABLE_ELASTIC_BAND", False) else None
        self._keys_down = set()

        xml_path = Path(config["ROBOT_SCENE"])
        if not xml_path.is_absolute():
            xml_path = GEAR_SONIC_ROOT / xml_path
        if not xml_path.is_file():
            raise FileNotFoundError(f"Newton MJCF scene does not exist: {xml_path}")
        self.xml_path = xml_path.resolve()

        # MuJoCo is used here only to read authoritative qpos/dof/actuator names and
        # addresses. Physics is stepped by Newton's SolverMuJoCo/MuJoCo-Warp backend.
        self.mj_model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self._build_index_maps()

        builder = newton.ModelBuilder()
        builder.add_mjcf(str(self.xml_path), enable_self_collisions=True)
        # The importer hides colliders when visual meshes exist anywhere in the
        # scene. Static terrain has no separate visual meshes, so expose it.
        for i, body in enumerate(builder.shape_body):
            if body == -1:
                builder.shape_flags[i] |= newton.ShapeFlags.VISIBLE
                if builder.shape_label[i].endswith('/floor'):
                    builder.shape_color[i] = (0.2, 0.3, 0.4)
        device = config.get("NEWTON_DEVICE", "cuda:0")
        self.model = builder.finalize(device=device)
        if self.model.joint_coord_count != self.mj_model.nq:
            raise RuntimeError(
                f"Newton/MuJoCo qpos mismatch: {self.model.joint_coord_count} != "
                f"{self.mj_model.nq}"
            )
        if self.model.joint_dof_count != self.mj_model.nv:
            raise RuntimeError(
                f"Newton/MuJoCo qvel mismatch: {self.model.joint_dof_count} != "
                f"{self.mj_model.nv}"
            )
        if self.model.mujoco.ctrl.shape[0] != self.mj_model.nu:
            raise RuntimeError(
                f"Newton/MuJoCo actuator mismatch: {self.model.mujoco.ctrl.shape[0]} != "
                f"{self.mj_model.nu}"
            )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_0)
        newton.eval_fk(self.model, self.model.joint_q, self.model.joint_qd, self.state_1)

        self.collision_pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.collision_pipeline.contacts()
        self.solver = newton.solvers.SolverMuJoCo(
            self.model,
            use_mujoco_cpu=False,
            use_mujoco_contacts=bool(config.get("NEWTON_USE_MUJOCO_CONTACTS", True)),
            solver="newton",
            integrator="implicitfast",
            cone="elliptic",
            iterations=int(config.get("NEWTON_SOLVER_ITERATIONS", 100)),
            ls_iterations=int(config.get("NEWTON_LINESEARCH_ITERATIONS", 50)),
            njmax=int(config.get("NEWTON_NJMAX", 6000)),
            nconmax=int(config.get("NEWTON_NCONMAX", 2500)),
        )
        self.use_cuda_graph = bool(config.get('NEWTON_CUDA_GRAPH', os.environ.get('NEWTON_CUDA_GRAPH', '1') == '1'))
        if self.use_cuda_graph and not str(device).startswith('cuda'):
            raise ValueError('NEWTON_CUDA_GRAPH requires a CUDA device')
        self._physics_graphs = {}
        self._physics_warmed = False

        self.viewer = newton.viewer.ViewerGL(vsync=False) if onscreen else None
        if self.viewer is not None:
            self.viewer.set_model(self.model)
            self.viewer.set_camera(wp.vec3(2.5, -3.0, 1.8), -18.0, 140.0)

        self.torque_limit = np.asarray(config["motor_effort_limit_list"], dtype=np.float32)
        if self.torque_limit.shape != (self.mj_model.nu,):
            raise ValueError(
                "motor_effort_limit_list must follow MJCF actuator order and contain "
                f"{self.mj_model.nu} values, got {self.torque_limit.size}"
            )
        self.torques = np.zeros(self.mj_model.nu, dtype=np.float32)
        self.last_qd = self.state_0.joint_qd.numpy()
        self.root_body_idx = next(i for i, name in enumerate(self.model.body_label)
                                  if name.endswith('/pelvis'))
        self.torso_body_idx = next(i for i, name in enumerate(self.model.body_label)
                                   if name.endswith('/torso_link'))
        self.band_body_idx = self.root_body_idx if config.get('enable_waist', True) else self.torso_body_idx
        print(
            f"[newton] loaded {self.xml_path.name}: {self.model.body_count} bodies, "
            f"{self.model.joint_dof_count} DOFs, {self.mj_model.nu} actuators on {device}"
        )
        print("[newton] ready; original MuJoCo controls: 9 toggle band, 7/8 height, Backspace reset")

    def _build_index_maps(self) -> None:
        joint_to_actuator = {}
        for actuator_id in range(self.mj_model.nu):
            joint_id = int(self.mj_model.actuator_trnid[actuator_id, 0])
            if joint_id >= 0:
                joint_to_actuator[joint_id] = actuator_id

        actuated_joint_ids = set(joint_to_actuator)
        body_joint_ids = []
        left_joint_ids = []
        right_joint_ids = []
        for joint_id in range(self.mj_model.njnt):
            name = self.mj_model.joint(joint_id).name
            if joint_id not in actuated_joint_ids:
                continue
            if any(
                token in name
                for token in (
                    "hip",
                    "knee",
                    "ankle",
                    "waist",
                    "shoulder",
                    "elbow",
                    "wrist",
                )
            ):
                # Match DefaultEnv and the Unitree LowCmd motor ordering: body
                # joints retain their order in the source MJCF.
                body_joint_ids.append(joint_id)
            elif "left_hand" in name:
                left_joint_ids.append(joint_id)
            elif "right_hand" in name:
                right_joint_ids.append(joint_id)

        expected_body = int(self.config["NUM_MOTORS"])
        expected_hand = int(self.config.get("NUM_HAND_MOTORS", 0))
        if len(body_joint_ids) != expected_body:
            raise ValueError(f"Expected {expected_body} body motors, found {len(body_joint_ids)}")
        if len(left_joint_ids) != expected_hand or len(right_joint_ids) != expected_hand:
            raise ValueError(
                f"Expected {expected_hand} motors per hand, found "
                f"left={len(left_joint_ids)}, right={len(right_joint_ids)}"
            )

        def addresses(joint_ids, source):
            return np.asarray([source[joint_id] for joint_id in joint_ids], dtype=np.int32)

        self.body_qpos_adr = addresses(body_joint_ids, self.mj_model.jnt_qposadr)
        self.body_dof_adr = addresses(body_joint_ids, self.mj_model.jnt_dofadr)
        self.body_actuator_idx = addresses(body_joint_ids, joint_to_actuator)
        self.left_hand_qpos_adr = addresses(left_joint_ids, self.mj_model.jnt_qposadr)
        self.left_hand_dof_adr = addresses(left_joint_ids, self.mj_model.jnt_dofadr)
        self.left_hand_actuator_idx = addresses(left_joint_ids, joint_to_actuator)
        self.right_hand_qpos_adr = addresses(right_joint_ids, self.mj_model.jnt_qposadr)
        self.right_hand_dof_adr = addresses(right_joint_ids, self.mj_model.jnt_dofadr)
        self.right_hand_actuator_idx = addresses(right_joint_ids, joint_to_actuator)
        self.torso_body_idx = next(
            i
            for i, name in enumerate(self.mj_model.body(i).name for i in range(self.mj_model.nbody))
            if name == "torso_link"
        ) - 1  # Newton omits MuJoCo's synthetic world body.

    @staticmethod
    def _pd(commands, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        values = np.empty(len(commands), dtype=np.float32)
        for i, command in enumerate(commands):
            values[i] = (
                command.tau
                + command.kp * (command.q - q[i])
                + command.kd * (command.dq - qd[i])
            )
        return values

    def set_unitree_bridge(self, bridge: UnitreeSdk2Bridge) -> None:
        self.unitree_bridge = bridge

    def _compute_torques(self, q: np.ndarray, qd: np.ndarray) -> np.ndarray:
        torques = np.zeros_like(self.torques)
        bridge = self.unitree_bridge
        with bridge.low_cmd_lock:
            body_commands = list(bridge.low_cmd.motor_cmd[: bridge.num_body_motor])
            body_torques = self._pd(
                body_commands, q[self.body_qpos_adr], qd[self.body_dof_adr]
            )
        torques[self.body_actuator_idx] = body_torques

        if bridge.num_hand_motor:
            with bridge.left_hand_cmd_lock:
                left_commands = list(
                    bridge.left_hand_cmd.motor_cmd[: bridge.num_hand_motor]
                )
                left_torques = self._pd(
                    left_commands,
                    q[self.left_hand_qpos_adr],
                    qd[self.left_hand_dof_adr],
                )
            with bridge.right_hand_cmd_lock:
                right_commands = list(
                    bridge.right_hand_cmd.motor_cmd[: bridge.num_hand_motor]
                )
                right_torques = self._pd(
                    right_commands,
                    q[self.right_hand_qpos_adr],
                    qd[self.right_hand_dof_adr],
                )
            torques[self.left_hand_actuator_idx] = left_torques
            torques[self.right_hand_actuator_idx] = right_torques
        return np.clip(torques, -self.torque_limit, self.torque_limit)

    def prepare_obs(self, q: np.ndarray, qd: np.ndarray) -> Dict[str, Any]:
        qdd = (qd - self.last_qd) / self.sim_dt
        body_q = self.state_0.body_q.numpy()
        body_qd = self.state_0.body_qd.numpy()

        # Newton stores transforms as xyz + quaternion xyzw; Unitree/MuJoCo DDS
        # messages use xyz + quaternion wxyz.
        root_pose = np.concatenate((q[:3], q[[6, 3, 4, 5]]))
        torso_quat_xyzw = body_q[self.torso_body_idx, 3:7]
        torso_quat_wxyz = torso_quat_xyzw[[3, 0, 1, 2]]
        root_vel = qd[:6].copy()
        root_vel[3:] = Rotation.from_quat(q[3:7]).inv().apply(root_vel[3:])
        torso_vel = body_qd[self.torso_body_idx].copy()
        torso_vel[:3] = Rotation.from_quat(torso_quat_xyzw).inv().apply(torso_vel[:3])
        torso_vel[3:] = Rotation.from_quat(torso_quat_xyzw).inv().apply(torso_vel[3:])
        obs = {
            "floating_base_pose": root_pose,
            "floating_base_vel": root_vel,
            "floating_base_acc": qdd[:6].copy(),
            "secondary_imu_quat": torso_quat_wxyz,
            # Newton's public body twist convention is (linear_world, angular_world).
            "secondary_imu_vel": torso_vel,
            "body_q": q[self.body_qpos_adr].copy(),
            "body_dq": qd[self.body_dof_adr].copy(),
            "body_ddq": qdd[self.body_dof_adr].copy(),
            "body_tau_est": self.torques[self.body_actuator_idx].copy(),
            "time": self.sim_time,
        }
        if self.robot.NUM_HAND_JOINTS:
            obs.update(
                {
                    "left_hand_q": q[self.left_hand_qpos_adr].copy(),
                    "left_hand_dq": qd[self.left_hand_dof_adr].copy(),
                    "right_hand_q": q[self.right_hand_qpos_adr].copy(),
                    "right_hand_dq": qd[self.right_hand_dof_adr].copy(),
                }
            )
        return obs

    def sim_step(self) -> Dict[str, Any]:
        if self.unitree_bridge is None:
            raise RuntimeError("Unitree DDS bridge is not initialized")
        q = self.state_0.joint_q.numpy()
        qd = self.state_0.joint_qd.numpy()
        obs = self.prepare_obs(q, qd)
        self.unitree_bridge.PublishLowState(obs)
        if self.unitree_bridge.joystick:
            self.unitree_bridge.PublishWirelessController()

        self.torques = self._compute_torques(q, qd)
        self.last_torques = self.torques.copy()
        self.control.mujoco.ctrl.assign(self.torques)
        self.last_qd = qd.copy()
        self.state_0.clear_forces()
        if self.elastic_band and self.elastic_band.enable:
            transform = self.state_0.body_q.numpy()[self.band_body_idx]
            velocity = self.state_0.body_qd.numpy()[self.band_body_idx]
            pose = np.concatenate((transform[:3], transform[[6, 3, 4, 5]], velocity))
            forces = np.zeros((self.model.body_count, 6), dtype=np.float32)
            forces[self.band_body_idx] = self.elastic_band.Advance(pose)
            self.state_0.body_f.assign(forces)
        if self.viewer is not None:
            self.viewer.apply_forces(self.state_0)
        if not self.config.get("NEWTON_USE_MUJOCO_CONTACTS", True):
            self.collision_pipeline.collide(self.state_0, self.contacts)
        self._step_physics()
        self.sim_time += self.sim_dt
        if self.state_0.joint_q.numpy()[2] < 0.2:
            print('[newton] Robot fell; resetting as in DefaultEnv')
            self.reset()
        return obs

    def _step_physics(self):
        """Capture only solver work; fresh DDS/PD/band inputs stay outside capture.

        Both ping-pong buffers and the control allocation retain their identity.
        Graphs read their current contents, including control/forces updated this tick.
        A first eager step initializes solver buffers before capture.
        """
        if self.use_cuda_graph and self._physics_warmed:
            if not self._physics_graphs:
                for source, target in [(self.state_0, self.state_1), (self.state_1, self.state_0)]:
                    with self.wp.ScopedCapture(device=self.model.device) as capture:
                        self.solver.step(source, target, self.control, self.contacts, self.sim_dt)
                    self._physics_graphs[id(source)] = capture.graph
                print('[newton] CUDA Graph enabled: solver only; DDS, PD and band updated every tick', flush=True)
            self.wp.capture_launch(self._physics_graphs[id(self.state_0)])
        else:
            self.solver.step(self.state_0, self.state_1, self.control, self.contacts, self.sim_dt)
            self._physics_warmed = True
        self.state_0, self.state_1 = self.state_1, self.state_0

    def render(self) -> None:
        if self.viewer is None:
            return
        self.viewer.begin_frame(self.sim_time)
        self.viewer.log_state(self.state_0)
        self.viewer.log_contacts(self.contacts, self.state_0)
        self.viewer.end_frame()
        pressed = {key for key in ('7', '8', '9', 'backspace') if self.viewer.is_key_down(key)}
        for key in pressed - self._keys_down:
            self.handle_keyboard_button(key)
        self._keys_down = pressed

    def handle_keyboard_button(self, key):
        if key == '9' and hasattr(self, 'operator_control_ready'):
            if self.operator_control_ready and self.elastic_band:
                self.elastic_band.enable = False  # UI workflow: release once, never toggle back.
            return
        if key == 'backspace':
            self.reset()
        elif self.elastic_band:
            if key == '7':
                self.elastic_band.length -= 0.1
            elif key == '8':
                self.elastic_band.length += 0.1
            else:
                self.elastic_band.handle_keyboard_button(key)

    def reset(self) -> None:
        self.state_0.joint_q.assign(self.model.joint_q)
        self.state_0.joint_qd.assign(self.model.joint_qd)
        self.state_1.joint_q.assign(self.model.joint_q)
        self.state_1.joint_qd.assign(self.model.joint_qd)
        self.newton.eval_fk(
            self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0
        )
        self.newton.eval_fk(
            self.model, self.state_1.joint_q, self.state_1.joint_qd, self.state_1
        )
        self.torques.fill(0.0)
        self.last_qd = self.state_0.joint_qd.numpy()
        self.sim_time = 0.0

    def close(self) -> None:
        if self.viewer is not None:
            self.viewer.close()


class NewtonSimulator:
    """Lifecycle wrapper compatible with SimulatorFactory and run_sim_loop.py."""

    def __init__(
        self, config: Dict[str, Any], env_name: str = "default", redis_client=None, **kwargs
    ):
        if env_name != "default":
            raise ValueError("Newton currently supports only env_name='default'")
        self.capture_requested = (kwargs.get("offscreen", False)
                                  or kwargs.get("enable_image_publish", False)
                                  or os.environ.get('NEWTON_CAMERA', '0') == '1')
        self.capture = None
        self._closed = False
        self.camera_port = int(os.environ.get('NEWTON_CAMERA_PORT', '5555'))
        self.config = config
        self.sim_dt = float(config["SIMULATE_DT"])
        self.viewer_dt = float(config.get("VIEWER_DT", 0.02))
        self._running = True
        self.sim_thread = None
        self.sim_env = NewtonEnv(config, onscreen=kwargs.get("onscreen", True))
        self.operator_link = None
        if os.environ.get('NEWTON_UI_DIR'):
            from gear_sonic.utils.newton_sim.operator_link import OperatorLink
            self.operator_link = OperatorLink(os.environ['NEWTON_UI_DIR'], self.sim_env)
        self.unitree_bridge = UnitreeSdk2Bridge(config)
        if config["USE_JOYSTICK"]:
            self.unitree_bridge.SetupJoystick(
                device_id=config["JOYSTICK_DEVICE"], js_type=config["JOYSTICK_TYPE"]
            )
        self.sim_env.set_unitree_bridge(self.unitree_bridge)

    def start_as_thread(self) -> None:
        self.sim_thread = Thread(target=self.start)
        self.sim_thread.start()

    def start(self) -> None:
        step_count = 0
        render_period = max(1, round(self.viewer_dt / self.sim_dt))
        previous_sigterm = None
        if threading.current_thread() is threading.main_thread():
            previous_sigterm = signal.signal(signal.SIGTERM, lambda *_: setattr(self, '_running', False))
        try:
            if self.capture_requested:
                from gear_sonic.utils.newton_sim.capture import NewtonCapture
                self.capture = NewtonCapture(
                    self.sim_env, port=self.camera_port,
                    output=os.environ.get('NEWTON_RECORD_DIR'),
                    fps=int(os.environ.get('NEWTON_CAMERA_FPS', '10')),
                    depth=os.environ.get('NEWTON_RECORD_DEPTH', '0') == '1',
                    auto_record=not bool(os.environ.get('NEWTON_UI_DIR')),
                )
                self.sim_env.capture_controller = self.capture
            while self._running and (
                self.sim_env.viewer is None or self.sim_env.viewer.is_running()
            ):
                started = time.monotonic()
                self.sim_env.sim_step()
                if self.operator_link is not None:
                    self.operator_link.update()
                if self.capture is not None:
                    self.capture.update()
                if step_count % render_period == 0:
                    self.sim_env.render()
                remaining = self.sim_dt - (time.monotonic() - started)
                if remaining > 0:
                    time.sleep(remaining)
                step_count += 1
        except KeyboardInterrupt:
            print("Newton simulator interrupted by user.")
        finally:
            self.close()
            if previous_sigterm is not None:
                signal.signal(signal.SIGTERM, previous_sigterm)

    def start_image_publish_subprocess(self, *args, **kwargs) -> None:
        self.capture_requested = True
        self.camera_port = int(kwargs.get('camera_port', self.camera_port))

    def reset(self) -> None:
        self.sim_env.reset()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._running = False
        if self.capture is not None:
            self.capture.close()
            self.capture = None
        self.sim_env.close()

    def get_privileged_obs(self) -> Dict[str, Any]:
        return {}

    def handle_keyboard_button(self, key) -> None:
        self.sim_env.handle_keyboard_button(key)
