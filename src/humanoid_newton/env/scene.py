"""SceneManager: one physics scene per process, built once with the task's layout, its start state restored per episode.

The physics/controller profile is a registered collection scenario (default ``eai_fridge_pico_collection``: 5 ms step,
outer CUDA graph, Newton contacts, G1 rev_1_0 + official INSPIRE hands, SONIC v1.1; ``run['profile']`` selects another);
the scene is the task's ``scene`` with the task-owned ``layout`` applied through ``runtime/task_scene_layout.py``
(``registry.layout_task``: the YAML layout is the legacy ``scene_layouts[scene]`` entry). ``project_simulation`` stays
open for the life of the process (ExitStack).

Host reads of the GPU state are cached until the next physics step or state write: a control period reads the state
once, and a 30 Hz frame tick inside a period reads it at its own step.
"""
from contextlib import ExitStack
from copy import deepcopy
from pathlib import Path
import time

import numpy as np

ROOT = '/World/envs/env_0'
DEFAULT_PROFILE = 'eai_fridge_pico_collection'
ROBOT_PREFIX = '/g1/'  # robot body labels: ROOT/g1/<link>
JOINT_FREE, JOINT_REVOLUTE, JOINT_PRISMATIC = 4, 1, 0  # newton.JointType values (Newton 1.5)
JOINT_FIXED = 3


def short_label(label: str) -> str:
    """Body or joint label without the environment root (``refrigerator/physics/upper_hinge``)."""
    prefix = ROOT + '/'
    return label[len(prefix):] if label.startswith(prefix) else label


def resolve_label(labels, name: str) -> int:
    """Index of ``name`` in ``labels``: the exact label, else the one label ending in ``/name``."""
    labels = list(labels)
    if name in labels:
        return labels.index(name)
    suffix = '/' + name.lstrip('/')
    hits = [i for i, label in enumerate(labels) if label.endswith(suffix)]
    if len(hits) != 1:
        raise KeyError(f'{name!r} matches {len(hits)} labels' + (f': {[labels[i] for i in hits[:4]]}' if hits else ''))
    return hits[0]


def quat_wxyz_to_xyzw(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, float)
    return np.array([x, y, z, w])


def quat_xyzw_to_wxyz(q) -> np.ndarray:
    x, y, z, w = np.asarray(q, float)
    return np.array([w, x, y, z])


def _quat_mul(a, b):
    """Hamilton product of xyzw quaternions."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([aw*bx + ax*bw + ay*bz - az*by, aw*by - ax*bz + ay*bw + az*bx,
                     aw*bz + ax*by - ay*bx + az*bw, aw*bw - ax*bx - ay*by - az*bz])


def _quat_rotate(q, v):
    u = np.asarray(q[:3], float)
    w = float(q[3])
    v = np.asarray(v, float)
    return v + 2.*np.cross(u, np.cross(u, v) + w*v)


def transform_mul(a, b) -> np.ndarray:
    """Compose rigid transforms (x y z qx qy qz qw): a then b in a's frame."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.r_[a[:3] + _quat_rotate(a[3:], b[:3]), _quat_mul(a[3:], b[3:])]


def transform_inv(a) -> np.ndarray:
    a = np.asarray(a, float)
    q = np.r_[-a[3:6], a[6]]/np.dot(a[3:], a[3:])
    return np.r_[-_quat_rotate(q, a[:3]), q]


def free_joint_q(body_world, joint_x_p, joint_x_c) -> np.ndarray:
    """Free-joint coordinates (x y z qx qy qz qw) that put the child body at ``body_world``: body = X_p * q * X_c^-1."""
    return transform_mul(transform_mul(transform_inv(joint_x_p), body_world), joint_x_c)


def resolve_scene(task_config: dict, run: dict | None = None) -> tuple[dict, dict]:
    """(physics/controller profile, scene definition with the task layout), without GPU work."""
    from humanoid_newton.runtime.project_catalog import load_project_task
    from humanoid_newton.runtime.scene_initialization import resolve_scene_initialization
    from humanoid_newton.runtime.task_scene_layout import apply_task_scene_layout
    from .registry import layout_task, load_scene_config
    run = run or {}
    profile_id = run.get('profile', task_config.get('physics_profile', DEFAULT_PROFILE))
    profile, profile_scene = load_project_task(profile_id, hand=run.get('hand', 'inspire'),
                                               scene_id=task_config['scene'])
    if 'actuator_execution' in run:  # a run's actuator execution model (None: off) replaces the profile's
        from humanoid_newton.engine.actuator_execution import resolve_actuator_execution
        resolve_actuator_execution(run['actuator_execution'])
        profile['physics']['actuator_execution'] = run['actuator_execution']
    if 'sonic_motor_gain_scales' in run:  # the controller's launch gain flags (None: none), as on the robot
        from humanoid_newton.teleop.sonic_agent_process import motor_gain_scale_arguments
        motor_gain_scale_arguments(run['sonic_motor_gain_scales'])
        profile['sonic_motor_gain_scales'] = run['sonic_motor_gain_scales']
    if run.get('physics'):  # an experiment's overrides of profile physics keys (e.g. b4's B4_EXPERT_PATCH 'physics')
        profile['physics'] = dict(profile['physics'], **run['physics'])
    overrides = task_config.get('contacts', {}).get('overrides', [])
    if overrides:
        physics = profile['physics']
        physics['contact_overrides'] = [*physics.get('contact_overrides', []), *deepcopy(overrides)]
    scene = profile_scene if profile_scene['id'] == task_config['scene'] else load_scene_config(task_config['scene'])
    definition = apply_task_scene_layout(scene, layout_task(task_config))
    if 'scene_definition' in run:
        from humanoid_newton.engine.gaussian_scene import validate_gaussian_scene
        definition = deepcopy(run['scene_definition'])
        if definition.get('compiler') != 'gaussian_floor_v1':
            raise ValueError('Scene override requires the shared gaussian_floor_v1 compiler')
        validate_gaussian_scene(definition)
    definition = resolve_scene_initialization(definition, task=profile, enabled=False, lighting_enabled=False)
    return profile, definition


class SceneManager:
    """Physics scene of one task: build once, step, read and write state."""

    def __init__(self, task_config: dict, run: dict | None, out_dir):
        self.task_config, self.run, self.out_dir = task_config, dict(run or {}), Path(out_dir)
        self.profile = self.definition = None
        self.sim = self.manager = self.model = None
        self.garments = None  # the scene's garment solver, if it has garments (set by build())
        self.labels: list[str] = []  # body labels, body_q order
        self.joint_labels: list[str] = []
        self.object_bodies: list[int] = []  # free bodies outside the robot (task objects)
        self.articulation_joints: list[int] = []  # revolute/prismatic joints outside the robot
        self.robot_root = None
        self.dt_s = None
        self.sim_time_s, self.physics_step = 0., 0  # episode clock (TaskEnv.reset zeroes it)
        self._stack = None
        self._host = {}
        self._start = None
        self._contacts = None
        self.timing = dict(step_s=0., contact_read_s=0.)

    # build ----------------------------------------------------------------------------------------------------------

    def resolve(self):
        if self.definition is None:
            self.profile, self.definition = resolve_scene(self.task_config, self.run)
        return self.profile, self.definition

    def build(self) -> None:
        """Enter ``project_simulation`` (held open until close()) with the task layout applied."""
        from humanoid_newton.runtime.project_scene import project_simulation
        self.resolve()
        self.dt_s = float(self.profile['physics']['dt_s'])
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._stack = ExitStack()
        try:
            self.sim, _ = self._stack.enter_context(project_simulation(self.profile, self.definition, self.out_dir,
                                                                       render=False))
        except BaseException:
            self._stack.close()
            raise
        self.manager = self.sim.physics_manager
        self.model = self.manager.get_model()
        self.garments = getattr(self.model, 'garment_solver', None)  # engine/home_soft/garment.GarmentSolver
        self.labels = list(self.model.body_label)
        self.joint_labels = list(self.model.joint_label)
        jtype = self.model.joint_type.numpy()
        parent, child = self.model.joint_parent.numpy(), self.model.joint_child.numpy()
        self._q_start, self._qd_start = self.model.joint_q_start.numpy(), self.model.joint_qd_start.numpy()
        self._x_p, self._x_c = self.model.joint_X_p.numpy(), self.model.joint_X_c.numpy()
        self.robot_root = resolve_label(self.labels, 'g1/pelvis')
        self._free = {int(child[j]): j for j in range(len(jtype))
                      if int(jtype[j]) == JOINT_FREE and int(parent[j]) == -1}
        self._fixed = {int(child[j]): j for j in range(len(jtype))
                       if int(jtype[j]) == JOINT_FIXED and int(parent[j]) == -1}
        self.object_bodies = [b for b in sorted(self._free)
                              if b != self.robot_root and ROBOT_PREFIX not in self.labels[b]]
        self.articulation_joints = [j for j in range(len(jtype)) if int(jtype[j]) in (JOINT_REVOLUTE, JOINT_PRISMATIC)
                                    and ROBOT_PREFIX not in self.labels[int(child[j])]]

    def close(self) -> None:
        if self._stack is not None:
            self._stack.close()
            self._stack = None

    # stepping and host cache ----------------------------------------------------------------------------------------

    def step(self) -> None:
        t0 = time.perf_counter()
        self.sim.step(render=False)
        self.timing['step_s'] += time.perf_counter() - t0
        self.physics_step += 1
        self.sim_time_s = self.physics_step*self.dt_s
        self._host.clear()
        if self.garments is not None and self.physics_step % self.garments.check_every == 0:
            # the garments' host-side checks (wake, hold, grip pin, off the hook): values only, outside the graph
            t0 = time.perf_counter()
            self.garments.update(self.sim_time_s, self.host)
            self.timing['step_s'] += time.perf_counter() - t0

    def reset_clock(self) -> None:
        self.physics_step, self.sim_time_s = 0, 0.

    def invalidate(self) -> None:
        self._host.clear()

    def host(self, name: str) -> np.ndarray:
        """``state_0.<name>`` on the host, copied at most once per physics step (read-only view)."""
        if name not in self._host:
            array = getattr(self.manager.get_state_0(), name).numpy()
            array.setflags(write=False)  # shared by every reader of this step
            self._host[name] = array
        return self._host[name]

    # reads ----------------------------------------------------------------------------------------------------------

    def body_index(self, label: str) -> int:
        return resolve_label(self.labels, label)

    def instance_root_body(self, name: str) -> int:
        """World-free body of a task instance, including an articulated asset's nested root.

        A multi-body instance is placed through its unique world free joint;
        wheel/hinge children keep their joint coordinates and follow canonical FK.
        """
        try:
            body = self.body_index(name)
        except KeyError:
            body = None
        if body in self._free:
            return body
        prefix = ROOT+'/objects/'+name
        roots = [b for b in self._free
                 if self.labels[b]==prefix or self.labels[b].startswith(prefix+'/')]
        if len(roots)!=1:
            raise ValueError(f'Instance {name!r} has {len(roots)} world-free root bodies; expected one')
        return roots[0]

    def joint_index(self, name: str) -> int:
        return resolve_label(self.joint_labels, name)

    def joint_q_index(self, name: str) -> int:
        return int(self._q_start[self.joint_index(name)])

    def body_q(self) -> np.ndarray:
        """(N, 7) x y z qx qy qz qw, Newton body order (``labels``)."""
        return self.host('body_q')

    def body_pose(self, label: str):
        """World position (3,) and orientation (wxyz, 4) of a body (exact label or unique ``/suffix``)."""
        xq = self.body_q()[self.body_index(label)]
        return np.array(xq[:3], float), quat_xyzw_to_wxyz(xq[3:7])

    def joint_q(self, name: str) -> float:
        return float(self.host('joint_q')[self.joint_q_index(name)])

    def articulation_q(self) -> dict:
        """{joint: q} of the scene's revolute (rad) and prismatic (m) joints outside the robot."""
        q = self.host('joint_q')
        return {short_label(self.joint_labels[j]): float(q[self._q_start[j]]) for j in self.articulation_joints}

    def object_pose(self) -> dict:
        """{body: [x, y, z, qw, qx, qy, qz]} of the free-floating bodies outside the robot (task objects)."""
        body_q = self.body_q()
        return {short_label(self.labels[b]): [*map(float, body_q[b, :3]),
                                              *map(float, quat_xyzw_to_wxyz(body_q[b, 3:7]))]
                for b in self.object_bodies}

    # writes (reset time) --------------------------------------------------------------------------------------------

    def write_joint_state(self, joint_q, joint_qd=None) -> None:
        """Both state buffers coherently, forward kinematics, solver data refreshed (forces cleared)."""
        import newton
        import warp as wp
        for state in (self.manager.get_state_0(), self.manager.get_state_1()):
            state.joint_q.assign(np.asarray(joint_q, np.float32))
            if joint_qd is None:
                state.joint_qd.zero_()
            else:
                state.joint_qd.assign(np.asarray(joint_qd, np.float32))
            state.clear_forces()
            newton.eval_fk(self.model, state.joint_q, state.joint_qd, state)
        wp.synchronize()
        self.refresh_solver()
        self.invalidate()

    def refresh_solver(self) -> None:
        """GPU forward dynamics at the written state without time integration, so observations read the new state
        (the same refresh as SonicStateView.refresh_after_seed)."""
        import mujoco_warp
        solver = self.manager._solver
        if solver.use_mujoco_cpu:
            raise RuntimeError('The scene requires GPU physics')
        solver._update_mjc_data(solver.mjw_data, self.model, self.manager.get_state_0())
        solver._apply_mjc_control(self.model, self.manager.get_state_0(), self.manager.get_control(), solver.mjw_data)
        mujoco_warp.forward(solver.mjw_model, solver.mjw_data)

    def save_start_state(self, particles: bool = False) -> None:
        """The seeded start (joint positions; velocities zero) that every episode restores; ``particles`` also keeps
        the particle positions (a task's soft volumes; TaskEnv.restore_particles opts in)."""
        self._start = dict(joint_q=self.host('joint_q').copy())
        if (particles or self.garments is not None) and self.model.particle_count:
            self._start['particle_q'] = self.host('particle_q').copy()

    def restore_start_state(self) -> None:
        if self._start is None:
            raise RuntimeError('save_start_state() first')
        self.write_joint_state(self._start['joint_q'])
        runtime = getattr(self.manager, '_joint_behavior_runtime', None)
        if runtime is not None:
            runtime.reset()
        if 'particle_q' in self._start:
            self.write_particle_state(self._start['particle_q'])
        if self.garments is not None:
            self.garments.reset_garments()  # frozen at their hang, nothing pinned

    def write_particle_state(self, particle_q) -> None:
        """Soft-volume particle positions into both state buffers, at rest."""
        import warp as wp
        for state in (self.manager.get_state_0(), self.manager.get_state_1()):
            state.particle_q.assign(np.asarray(particle_q, np.float32))
            state.particle_qd.zero_()
        wp.synchronize()
        self.invalidate()

    def soft_volume(self, name: str):
        """A task's registered soft volume (engine/home_soft/soft_volume.SoftVolume: its particle interval
        ``start:stop`` in ``particle_q`` and its rest points)."""
        for volume in getattr(self.model, 'soft_volumes', None) or ():
            if volume.name == name:
                return volume
        raise KeyError(f'No soft volume {name!r}')

    def soft_volume_points(self, name: str) -> np.ndarray:
        """(n, 3) world particle positions of soft volume ``name`` this physics step (read-only view)."""
        volume = self.soft_volume(name)
        return self.host('particle_q')[volume.start:volume.stop]

    def garment(self, name: str | None = None):
        """(index, engine/home_soft/garment.Garment) of a task's garment (its particle interval ``start:stop`` in
        ``particle_q``); ``name`` None: the only one."""
        items = self.garments.garments if self.garments is not None else []
        for k, item in enumerate(items):
            if name in (None, item.name) and (name is not None or len(items) == 1):
                return k, item
        raise KeyError(f'No garment {name!r}')

    def garment_points(self, name: str | None = None) -> np.ndarray:
        """(n, 3) world particle positions of a garment this physics step (read-only view)."""
        _, item = self.garment(name)
        return self.host('particle_q')[item.start:item.stop]

    def place_garments_on_stands(self) -> list:
        """Reset-time, after a free stand was moved (task randomization L1): each frozen garment's particles placed
        at its settled hang carried by its stand's motion since the scene was built (the hook rail and the stand's
        cloth colliders follow the stand body by themselves), at rest. A stand within 1 mm and 0.05 deg of its build
        pose leaves its garment as it is. Returns the names of the garments moved."""
        solver = self.garments
        if solver is None:
            return []
        from scipy.spatial.transform import Rotation
        body_q, q = self.host('body_q'), self.host('particle_q').copy()
        moved = []
        for k, g in enumerate(solver.garments):
            stand = solver.stand_bodies[k]
            if stand < 0 or solver.states[k] != 'frozen':
                continue
            build_r, build_t = solver.stand_build[k]
            now = np.asarray(body_q[stand], float)
            motion = Rotation.from_quat(now[3:7])*build_r.inv()
            if np.linalg.norm(now[:3] - build_t) <= .001 and motion.magnitude() <= np.radians(.05):
                continue
            q[g.start:g.stop] = motion.apply(np.asarray(g.points, float) - build_t) + now[:3]
            moved.append(g.name)
        if moved:
            self.write_particle_state(q)
        return moved

    def set_joint_q(self, name: str, value: float) -> None:
        """One joint's position (its velocity zeroed); other joints keep position and velocity."""
        j = self.joint_index(name)
        q, qd = self.host('joint_q').copy(), self.host('joint_qd').copy()
        q[self._q_start[j]] = value
        qd[self._qd_start[j]] = 0.
        self.write_joint_state(q, qd)

    def set_free_body_pose(self, label: str, position, quat_wxyz) -> None:
        """Place a free-floating body (task object or the robot root) at a world pose, at rest (reset-time, L1/L3)."""
        self.set_free_body_poses({label: (position, quat_wxyz)})

    def set_fixed_body_pose(self, label: str, position, quat_wxyz) -> None:
        """Relocate a world-fixed root between episodes without rebuilding the scene.

        As in engine.task_scene.restore, update the fixed joint frame and notify
        the native solver before its next step. The following reset settle drains
        that notification. Never call while recording an episode.
        """
        import newton

        body = self.body_index(label)
        if body not in self._fixed:
            raise ValueError(f'{self.labels[body]} has no world fixed joint')
        j = self._fixed[body]
        target = np.r_[np.asarray(position, float), quat_wxyz_to_xyzw(quat_wxyz)/np.linalg.norm(quat_wxyz)]
        frames = self._x_p.copy()
        frames[j] = transform_mul(target, self._x_c[j])
        if np.array_equal(frames, self._x_p):
            return
        self.model.joint_X_p.assign(frames)
        self._x_p = frames
        self.manager.add_model_change(newton.ModelFlags.JOINT_PROPERTIES)
        self.write_joint_state(self.host('joint_q').copy(), self.host('joint_qd').copy())

    def set_free_body_poses(self, poses: dict) -> None:
        """Several free bodies in one state write: {label: (position (3,), quat_wxyz (4,))}."""
        q, qd = self.host('joint_q').copy(), self.host('joint_qd').copy()
        for label, (position, quat_wxyz) in poses.items():
            body = self.body_index(label)
            if body not in self._free:
                raise ValueError(f'{self.labels[body]} has no world free joint')
            j = self._free[body]
            target = np.r_[np.asarray(position, float), quat_wxyz_to_xyzw(quat_wxyz)/np.linalg.norm(quat_wxyz)]
            start, vstart = int(self._q_start[j]), int(self._qd_start[j])
            q[start:start + 7] = free_joint_q(target, self._x_p[j], self._x_c[j])
            qd[vstart:vstart + 6] = 0.
        self.write_joint_state(q, qd)

    # contacts (optional; one read per control period) ---------------------------------------------------------------

    def enable_contacts(self) -> None:
        """Register the catch-all contact sensor; call before the first physics step (CUDA graph capture)."""
        from humanoid_newton.engine.contacts import NewtonContactReader
        if self._contacts is None:
            self._contacts = NewtonContactReader(self.manager)

    def read_contacts(self, step_id: int):
        """Active contact rows after the last step (engine/contacts.ContactSnapshot); ``step_id`` must increase."""
        started = time.perf_counter()
        self.manager._solver.update_contacts(self.manager.get_contacts(), self.manager.get_state_0())
        snapshot = self._contacts.capture(step_id)
        self.timing['contact_read_s'] += time.perf_counter() - started
        return snapshot

    def begin_contact_period(self):
        runtime = getattr(self.manager,'_contact_impulse_runtime',None)
        if runtime is not None:
            runtime.reset()

    def read_contact_impulses(self, step_id):
        runtime = getattr(self.manager,'_contact_impulse_runtime',None)
        return None if runtime is None else runtime.read(step_id)

    def begin_contact_period(self):
        runtime = getattr(self.manager,'_contact_impulse_runtime',None)
        if runtime is not None:
            runtime.reset()

    def read_contact_impulses(self, step_id):
        runtime = getattr(self.manager,'_contact_impulse_runtime',None)
        return None if runtime is None else runtime.read(step_id)

    # renderer metadata ----------------------------------------------------------------------------------------------

    def metadata(self) -> dict:
        """What the offline renderer needs (metadata.json keys body_labels, scene, robot_mjcf, plus
        the task identity and layout)."""
        from humanoid_newton.runtime.project_catalog import REPO_ROOT, asset_file
        self.resolve()
        mjcf = asset_file(self.profile['robot_asset'], self.profile['robot_mjcf_field'])
        return dict(task_id=self.task_config['id'], scene_id=self.definition['id'], scene=deepcopy(self.definition),
                    task_layout=deepcopy(self.task_config.get('layout') or {}), body_labels=list(self.labels),
                    robot_mjcf=str(mjcf.relative_to(REPO_ROOT)), profile=self.profile['id'],
                    physics=deepcopy(self.profile['physics']), dt_s=self.dt_s,
                    object_bodies=[short_label(self.labels[b]) for b in self.object_bodies],
                    articulation_joints=[short_label(self.joint_labels[j]) for j in self.articulation_joints])
