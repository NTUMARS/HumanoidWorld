"""TaskEnv: the task backbone (RoboDojo ``env/`` managers, RoboTwin ``_base_task`` expert and success check).

One process builds the scene and starts SONIC once (``setup``); episodes restore the saved start state and apply the
episode's randomization (``reset``); every 20 ms control period goes through ``control_period``, the only place physics
advances, so recording, contact reads and per-period checks hook in there. Frame k of an episode is emitted to the
``on_frame`` callbacks at physics step round(k / (30 * dt)) with ``frame_state()``; frame 0 is the state ``reset`` left.

A task module ``humanoid_newton/tasks/<id>.py`` defines ``class <id>(TaskEnv)`` with ``play_expert`` (scripted expert
from ``humanoid_newton.expert`` primitives; raise ExpertFailure on a failed stage) and ``run_reward`` (RewardManager
predicates over the measured state).
"""
from datetime import datetime
from fractions import Fraction
import math
import os
from pathlib import Path
import time

import numpy as np

from .robot import CONTROL_STEPS, HAND_OPEN, RobotManager, heading_vector, tilt_of_wxyz, wrap_angle, yaw_of_wxyz
from .scene import SceneManager, quat_wxyz_to_xyzw, quat_xyzw_to_wxyz, transform_inv, transform_mul

FRAME_FPS = 30  # the default recording rate, the rate of every dataset, training and evaluation. A collection profile's
# ``frame_fps`` (run dict) may set 50, one frame per SONIC control tick as the official exporter (demo_randomized_50hz).
FRAME_FPS_CHOICES = (30, 50)
COMMAND_KEYS = ('mode', 'movement', 'facing', 'speed', 'height', 'upper_body', 'upper_body_velocity')
# Between episodes (not recorded): stand with both hands open facing the next start heading before the state jumps back,
# at least RESET_STAND_S and until the base is still for RESET_CALM_S, at most RESET_MAX_S.
RESET_STAND_S, RESET_CALM_S, RESET_MAX_S = 1., .5, 8.
STILL_SPEED_M_S, STILL_YAW_RATE = .05, .1


class ExpertFailure(RuntimeError):
    """A scripted expert could not complete a stage; the episode is rejected with this reason."""


class EpisodeTimeout(ExpertFailure):
    """The task's ``episode.max_duration_s`` elapsed."""


def frame_physics_step(k: int, dt_s: float, fps: int = FRAME_FPS) -> int:
    """Physics step at which frame k is taken: round(k / (fps * dt)), in exact arithmetic (dt as its decimal)."""
    if k < 0:
        raise ValueError('Frame index must be non-negative')
    return int(round(Fraction(k)/(Fraction(fps)*Fraction(str(dt_s)))))


def yaw_quat_wxyz(yaw) -> np.ndarray:
    return np.array([math.cos(yaw/2.), 0., 0., math.sin(yaw/2.)])


def euler_xyz_deg_to_wxyz(rotation_deg) -> np.ndarray:
    """Extrinsic XYZ Euler degrees (the scene configs' rotation_deg) -> wxyz quaternion."""
    from scipy.spatial.transform import Rotation
    x, y, z, w = Rotation.from_euler('xyz', rotation_deg, degrees=True).as_quat()
    return np.array([w, x, y, z])


def episode_placements(episode: dict | None):
    """Normalize env/seed.resolve_episode's placements.

    Returns (robot_start, objects): robot_start None or dict(xy=(x, y), yaw_deg=d[, z=z]); objects
    {name: dict(position_m, quat_wxyz)}. Accepted robot_start forms: the layout's {position_xy_m, yaw_deg}, the
    scene's {position, rotation_deg}; free bodies: {name: {position_m|position, rotation_deg|quat_wxyz}} or a list of
    such dicts with ``name``.
    """
    episode = episode or {}
    start = episode.get('robot_start')
    robot = None
    if start is not None:
        if 'position_xy_m' in start:
            robot = dict(xy=tuple(map(float, start['position_xy_m'])), yaw_deg=float(start.get('yaw_deg', 0.)))
        elif 'position' in start:
            rotation = list(start.get('rotation_deg', [0., 0., 0.]))
            if abs(rotation[0]) > 1e-9 or abs(rotation[1]) > 1e-9:
                raise ValueError(f'Robot start must be upright: {start}')
            robot = dict(xy=tuple(map(float, start['position'][:2])), z=float(start['position'][2]),
                         yaw_deg=float(rotation[2]))
        else:
            raise ValueError(f'Unknown robot_start form: {start}')
    bodies = episode.get('free_bodies') or {}
    if isinstance(bodies, list):
        bodies = {item['name']: item for item in bodies}
    objects = {}
    for name, item in bodies.items():
        position = item.get('position_m', item.get('position'))
        if position is None or len(position) != 3:
            raise ValueError(f'Free body {name} needs a 3D position: {item}')
        if 'quat_wxyz' in item:
            quat = np.asarray(item['quat_wxyz'], float)
        elif 'rotation_deg' in item:
            quat = euler_xyz_deg_to_wxyz(item['rotation_deg'])
        else:
            raise ValueError(f'Free body {name} needs rotation_deg or quat_wxyz: {item}')
        objects[name] = dict(position_m=np.asarray(position, float), quat_wxyz=quat/np.linalg.norm(quat))
    return robot, objects


class TaskEnv:
    """Base class of every v2 task; see the module docstring."""

    read_contacts = False  # True: one contact read per control period into self.contacts (engine/contacts)
    contacts_per_tick = False
    read_contact_impulses = False  # Optional native substep integrals, reset every control period.
    restore_particles = False  # True: each reset also restores the particles' start positions (soft-volume tasks)

    def __init__(self, config: dict, run: dict | None = None):
        self.id = config['id']
        self.config = config
        self.run = dict(run or {})
        self.scene: SceneManager | None = None
        self.robot: RobotManager | None = None
        self.reward = None
        self.on_frame = []
        self.on_artifact = []  # callbacks(name, JSON value): extra evidence owned by the active episode
        self.on_close = []  # callables run by close() before SONIC and the scene stop (e.g. expert.reach's planner)
        self.stage = None
        self.episode = None
        self.contacts = None
        self.contact_impulses = None
        self.timing = dict(periods=0, period_s=0., frames=0, frame_s=0., on_period_s=0., frame_state_s=0.)
        self.notices = []
        self.out_dir = None
        self._recording = False
        self._frame_index, self._next_frame_step = -1, 0
        self.frame_fps = int(self.run.get('frame_fps') or FRAME_FPS)
        if self.frame_fps not in FRAME_FPS_CHOICES:
            raise ValueError(f'frame_fps must be one of {FRAME_FPS_CHOICES}, got {self.run.get("frame_fps")!r}')
        self._episodes = 0
        self._start_pelvis = None

    # lifecycle ------------------------------------------------------------------------------------------------------

    def setup(self) -> None:
        """Once per process: build the scene with the task layout (Isaac Lab captures the outer CUDA graph when the
        solver initializes, inside the build), start SONIC, save the start state, run one standing control period
        (the lockstep loop checked before the first reset)."""
        if self.scene is not None:
            return
        from humanoid_newton.runtime.project_catalog import REPO_ROOT
        self.out_dir = Path(self.run.get('out_dir') or self.run.get('output_dir') or REPO_ROOT/'results/outputs'/(
            f'{self.id}_{datetime.now():%Y%m%d_%H%M%S}_{os.getpid()}')).resolve()
        self.out_dir.mkdir(parents=True, exist_ok=True)
        try:
            started = time.perf_counter()
            self.scene = SceneManager(self.config, self.run, self.out_dir)
            self.scene.resolve()
            self.robot = RobotManager(self.scene, self.out_dir,
                                      startup_timeout_s=float(os.environ.get('HB_SONIC_STARTUP_TIMEOUT_S')  # default unset (4090 nodes: 600)
                                                            or self.run.get('sonic_startup_timeout_s', 120.)),
                                      arm_control=self.run.get('arm_control', 'sonic'),
                                      reference_dir=self.run.get('sonic_reference_dir') or os.environ.get('HB_SONIC_REFERENCE_DIR'))
            self.robot.launch()  # TensorRT engines load while the scene builds
            launched = time.perf_counter()
            self.scene.build()
            built = time.perf_counter()
            # Sensor construction may compile GPU kernels and hold the GIL.
            # Finish it before SONIC enters CONTROL and its LowState watchdog
            # requires the heartbeat thread to run continuously.
            if self.read_contacts:
                self.scene.enable_contacts()
            contacts_ready = time.perf_counter()
            self.robot.start()
            ready = time.perf_counter()
            self.scene.save_start_state(particles=self.restore_particles)
            position, quat = self.scene.body_pose('g1/pelvis')
            self._start_pelvis = (float(position[0]), float(position[1]), float(position[2]), yaw_of_wxyz(quat))
            from .reward import RewardManager
            self.reward = RewardManager(self)
            self.control_period(1)
            self.timing.update(sonic_launch_s=launched - started, scene_build_s=built - launched,
                               contact_setup_s=contacts_ready - built,
                               sonic_start_s=ready - contacts_ready, first_period_s=time.perf_counter() - ready,
                               setup_s=time.perf_counter() - started)
        except BaseException:
            self.close()
            raise

    def close(self) -> None:
        try:
            while self.on_close:
                self.on_close.pop()()
        finally:
            try:
                if self.robot is not None:
                    self.robot.stop()
            finally:
                if self.scene is not None:
                    self.scene.close()
                self.robot = self.scene = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def reset(self, seed: int, levels=()) -> dict:
        """Restore the start state, apply the episode's robot start (L3) and free-body poses (L1) from env/seed.py,
        settle standing with the hands as start_hands() (default both open) and the arms as start_upper_body(); the
        episode clock and frames start here. Returns get_obs() with the episode's ``randomization``
        (env/seed.resolve_episode). ``notices`` restart with each episode."""
        self.setup()
        from .seed import resolve_episode
        started = time.perf_counter()
        self.reset_seed, self.reset_levels = seed, list(levels)  # for start_upper_body / start_hands overrides
        resolved = resolve_episode(self.config, seed, levels)
        robot_start, objects = episode_placements(resolved)
        self._recording = False
        self.stage = None
        self.notices = list(resolved.get('notices') or [])
        scene, robot = self.scene, self.robot
        start_xy, start_z, start_yaw = self._start_root()
        if robot_start is not None:
            start_xy = robot_start['xy']
            start_z = robot_start.get('z', start_z)
            start_yaw = math.radians(robot_start['yaw_deg'])
        self._prepare_reset(start_yaw)
        scene.restore_start_state()
        poses = {}
        if robot_start is not None:
            poses['g1/pelvis'] = ((*start_xy, start_z), yaw_quat_wxyz(start_yaw))
        for name, item in objects.items():
            label = self._instance_root_label(name)
            poses[label] = self._instance_body_pose(name, item['position_m'], item['quat_wxyz'], label=label)
        if poses:
            scene.set_free_body_poses(poses)
            if scene.garments is not None:  # a frozen garment rides its stand moved by L1 (task a4)
                scene.place_garments_on_stands()
        settle_s = self._settle_episode(start_yaw, resolved)
        scene.reset_clock()
        self.contact_impulses = None
        self.episode = dict(seed=seed, levels=list(levels), randomization=resolved, settle_s=settle_s,
                            start_object_pose=scene.object_pose())
        self.reward.reset()  # start poses for props_unmoved
        self._frame_index, self._next_frame_step = -1, 0
        self._recording = True
        self._episodes += 1
        self.timing['reset_s'] = time.perf_counter() - started
        return dict(self.get_obs(), randomization=resolved)

    def _settle_episode(self, start_yaw, resolved):
        robot = self.robot
        robot.reseed()
        robot.command(mode=0, facing=heading_vector(start_yaw), upper_body=self.start_upper_body())
        robot.set_hands(*self.start_hands())
        settle_s = float(self.run.get('settle_s', 1.))
        self.control_period(int(round(settle_s/(CONTROL_STEPS*self.scene.dt_s))))
        return settle_s

    def on_contact_tick(self):
        """Called after each measured physics tick for tasks opting into contacts_per_tick."""

    def _start_root(self):
        """The saved start's pelvis: xy, z, yaw (world)."""
        x, y, z, yaw = self._start_pelvis
        return (x, y), z, yaw

    def _prepare_reset(self, start_yaw):
        """SONIC keeps running across episodes and its planner keeps its heading: before the state jumps back, stand
        with both hands open facing the next start heading until still (not recorded)."""
        robot = self.robot
        if self._episodes == 0 and abs(wrap_angle(start_yaw - robot.facing_yaw)) < math.radians(.5):
            return  # fresh from setup: standing at the start
        if math.degrees(tilt_of_wxyz(robot.obs['floating_base_pose'][3:7])) > float(self.run.get('fall_tilt_deg', 60.)):
            self.notices.append('before reset: robot down, state restored without standing first')
            return
        robot.set_hands(HAND_OPEN, HAND_OPEN)
        robot.command(mode=0, facing=heading_vector(start_yaw))
        period_s = CONTROL_STEPS*self.scene.dt_s
        calm = 0
        for i in range(int(round(RESET_MAX_S/period_s))):
            try:
                self.control_period(1)
            except ExpertFailure as exc:
                self.notices.append(f'before reset: {exc}')
                return
            velocity = robot.base_velocity()
            still = np.linalg.norm(velocity[:2]) < STILL_SPEED_M_S and abs(velocity[5]) < STILL_YAW_RATE
            calm = calm + 1 if still else 0
            if (i + 1)*period_s >= RESET_STAND_S and calm*period_s >= RESET_CALM_S:
                return
        self.notices.append(f'before reset: base not still after {RESET_MAX_S} s')

    def _instance_root_label(self, name):
        """The body an L1 instance is moved by: the body of its own name (a rigid instance), else its one world-free
        root body (an articulated instance, e.g. a cart's frame: its casters and wheels follow by forward
        kinematics)."""
        scene = self.scene
        try:
            scene.body_index(name)
            return name
        except KeyError:
            pass
        roots = [b for b in scene.object_bodies if f'/{name}/' in scene.labels[b]]
        if len(roots) != 1:
            raise ValueError(f'Episode places {name!r}: no body of that name and {len(roots)} free root bodies under it')
        prefix = '/World/envs/env_0/'
        label = scene.labels[roots[0]]
        return label[len(prefix):] if label.startswith(prefix) else label

    def _instance_body_pose(self, name, position_m, quat_wxyz, label=None):
        """World pose of an instance's body for an episode pose given in the layout's instance convention: the layout
        pose -> episode pose motion applied to the body's start pose (robust to the body frame's offset from the asset
        origin)."""
        scene = self.scene
        items = [i for i in scene.definition.get('instances', []) if i['name'] == name]
        if len(items) != 1:
            raise ValueError(f'Episode places {name!r}, which is not one task instance of the scene')
        layout = np.r_[items[0]['position_m'], quat_wxyz_to_xyzw(euler_xyz_deg_to_wxyz(items[0]['rotation_deg']))]
        episode = np.r_[position_m, quat_wxyz_to_xyzw(quat_wxyz)]
        body = scene.body_q()[scene.body_index(label or name)]
        moved = transform_mul(transform_mul(episode, transform_inv(layout)), body)
        return moved[:3], quat_xyzw_to_wxyz(moved[3:])

    # task overrides -------------------------------------------------------------------------------------------------

    def play_expert(self) -> None:
        raise NotImplementedError(f'{type(self).__name__}.play_expert')

    def run_reward(self) -> bool:
        raise NotImplementedError(f'{type(self).__name__}.run_reward')

    def get_score(self) -> float:
        """Stage score in [0, 100]; tasks override with RewardManager.score()."""
        return 100. if self.run_reward() else 0.

    def task_state(self) -> dict:
        """Task-specific privileged state for get_obs() (override)."""
        return {}

    def start_upper_body(self):
        """Arms held from the reset's settle on (override): the 17 streamed upper-body joints or all 29 body joints
        (MJCF order, rad), for a task whose real start has the arms off SONIC's own. None: SONIC's planner arms."""
        return None

    def start_hands(self):
        """(left, right) INSPIRE 6-vectors (1 = open) the reset settles the hands to (override: a task whose real start
        holds the hands otherwise, e.g. open with the thumbs opposed). Default: both HAND_OPEN."""
        return HAND_OPEN, HAND_OPEN

    def on_period(self) -> None:
        """Per-period check during an episode (override; e.g. stage conditions on the measured state)."""

    # stepping -------------------------------------------------------------------------------------------------------

    def step(self, action: dict) -> dict:
        """One 20 ms control period. Planner keys (COMMAND_KEYS) replace the held planner command (omit all to hold
        it); ``left_hand`` / ``right_hand`` are INSPIRE 6-vectors (1 = open)."""
        unknown = set(action) - set(COMMAND_KEYS) - {'left_hand', 'right_hand'}
        if unknown:
            raise ValueError(f'Unknown action keys: {sorted(unknown)}')
        command = {k: action[k] for k in COMMAND_KEYS if k in action}
        if command:
            self.robot.command(**command)
        if 'left_hand' in action or 'right_hand' in action:
            self.robot.set_hands(left=action.get('left_hand'), right=action.get('right_hand'))
        self.control_period(1)
        return self.get_obs()

    def control_period(self, n: int = 1) -> None:
        """Advance n x 20 ms (4 x 5 ms physics each) with the robot's held command: the only place physics advances."""
        scene, robot = self.scene, self.robot
        for _ in range(n):
            started = time.perf_counter()
            if self._recording and self._frame_index < 0:
                self._emit_frame()  # frame 0: the state reset() left
            tick_contacts = self.read_contacts and self.contacts_per_tick and self._recording
            robot.begin_period()
            if self.read_contact_impulses:
                scene.begin_contact_period()
            for _ in range(CONTROL_STEPS):
                robot.apply_controls()
                scene.step()
                robot.observe()
                if tick_contacts:
                    self.contacts = scene.read_contacts(robot.lockstep_step)
                    self.on_contact_tick()
                if self._recording and scene.physics_step == self._next_frame_step:
                    self._emit_frame()
            if self.read_contacts and not tick_contacts:
                self.contacts = scene.read_contacts(robot.lockstep_step)
            if self.read_contact_impulses:
                self.contact_impulses = scene.read_contact_impulses(robot.lockstep_step)
                if self.contact_impulses is not None:
                    self.contact_impulses['period_end_sim_time_s'] = scene.sim_time_s
                    self.contact_impulses['period_start_sim_time_s'] = scene.sim_time_s-self.contact_impulses['duration_s']
            self.timing['periods'] += 1
            self.timing['period_s'] += time.perf_counter() - started
            self._check_period()

    def _check_period(self):
        tilt = math.degrees(tilt_of_wxyz(self.robot.obs['floating_base_pose'][3:7]))
        fallen = tilt > float(self.run.get('fall_tilt_deg', 60.))
        if not self._recording:
            return
        if fallen:
            raise ExpertFailure(f'robot fell: pelvis tilted {tilt:.0f} deg at {self.scene.sim_time_s:.2f} s')
        limit = (self.config.get('episode') or {}).get('max_duration_s')
        if limit is not None and self.scene.sim_time_s >= float(limit) - 1e-9:
            raise EpisodeTimeout(f'episode.max_duration_s {limit} s elapsed (stage {self.stage})')
        started = time.perf_counter()
        self.on_period()
        self.timing['on_period_s'] += time.perf_counter() - started

    def _emit_frame(self):
        started = time.perf_counter()
        self._frame_index += 1
        self._next_frame_step = frame_physics_step(self._frame_index + 1, self.scene.dt_s, self.frame_fps)
        if self.on_frame:
            state_started = time.perf_counter()
            state = self.frame_state()
            self.timing['frame_state_s'] += time.perf_counter() - state_started
            for callback in list(self.on_frame):
                callback(state)
        self.timing['frames'] += 1
        self.timing['frame_s'] += time.perf_counter() - started

    # observations ---------------------------------------------------------------------------------------------------

    def get_obs(self) -> dict:
        """Proprioception and task state (images are rendered offline)."""
        robot, scene = self.robot, self.scene
        obs = robot.obs
        return dict(sim_time_s=scene.sim_time_s, physics_step=scene.physics_step, stage=self.stage,
                    base_pose_world=np.asarray(obs['floating_base_pose'], float).copy(),
                    base_velocity=robot.base_velocity(), body_q=np.asarray(obs['body_q'], float).copy(),
                    body_dq=np.asarray(obs['body_dq'], float).copy(), inspire_state=robot.hand_state(),
                    inspire_cmd=robot.hand_cmd(), task=self.task_state())

    def frame_state(self) -> dict:
        """Everything the recorder stores for one frame (``frame_fps``, 30 Hz by default)."""
        robot, scene = self.robot, self.scene
        state, cmd = robot.hand_state(), robot.hand_cmd()
        result = {'frame_index': self._frame_index, 'sim_time_s': scene.sim_time_s, 'physics_step': scene.physics_step,
                'stage': self.stage, 'g1_debug': robot.latest_debug(),
                'inspire_state': {side: state[side].tolist() for side in ('left', 'right')},
                'inspire_cmd': {side: cmd[side].tolist() for side in ('left', 'right')},
                'base_pose_world': [float(v) for v in robot.obs['floating_base_pose']],
                'body_q': scene.body_q().tolist(), 'joint_q_full': scene.host('joint_q').tolist(),
                'articulation_q': scene.articulation_q(), 'object_pose': scene.object_pose()}
        if getattr(robot, 'arm_override', None) is not None:
            result.update(arm_control=robot.arm_control, arm_reference_applied=robot.arm_override.last,
                          arm_contact_force_reference=robot.arm_override.last_forces)
            if getattr(robot.arm_override, 'waist_reference_enabled', False):
                result['waist_reference_applied'] = robot.arm_override.last_waist
        if getattr(robot, 'stance_override', None) is not None:
            allocation = getattr(robot.stance_override, 'allocation', None)
            if allocation is not None:
                result['stance_support_allocation'] = allocation
            reference = robot.stance_override.reference
            applied = robot.stance_override.last
            waist = getattr(getattr(robot, 'arm_override', None), 'last_waist', None)
            if applied is not None and waist is not None:
                applied = {name:row for name,row in applied.items() if name not in waist}
            result.update(stance_reference_applied=applied,
                          stance_support_wrenches=getattr(robot.stance_override, 'wrenches', None),
                          stance_reference_target=None if reference is None else
                              dict(root_wxyz=reference[0], support_feet=reference[3], scope=robot.stance_override.scope,
                                   measured_contact_loads=[dict(body=body, point_world_m=point, force_on_object_world_n=force)
                                       for body, point, force in getattr(robot.stance_override,'loads',())]))
        if getattr(robot, 'swing_clearance', None) is not None:
            result['swing_clearance_applied'] = robot.swing_clearance.last
        return result

    def timing_summary(self) -> dict:
        """Wall-time split per 20 ms control period (ms) over all periods so far."""
        periods = max(1, self.timing['periods'])
        robot, scene = self.robot.timing, self.scene.timing
        return dict(periods=self.timing['periods'], period_ms=1e3*self.timing['period_s']/periods,
                    sonic_lockstep_ms=1e3*robot['lockstep_s']/periods, hands_ms=1e3*robot['hands_s']/periods,
                    physics_submit_ms=1e3*scene['step_s']/periods, observe_sync_ms=1e3*robot['observe_s']/periods,
                    frames=self.timing['frames'], frame_ms=1e3*self.timing['frame_s']/max(1, self.timing['frames']))

