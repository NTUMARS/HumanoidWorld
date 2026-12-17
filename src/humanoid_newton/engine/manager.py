"""The approved status hook; Isaac Lab retains solver lifecycle ownership."""
import numpy as np
from isaaclab_newton.physics import NewtonMJWarpManager, MJWarpSolverCfg
from isaaclab.utils.configclass import configclass


class SimpleNewtonMJWarpManager(NewtonMJWarpManager):
    _home_soft_props = None
    # Tetrahedral soft furniture (engine/home_soft/soft_volume.py); never together with shell props.
    _home_soft_volumes = None
    # Hanging garments as one-way cloth (engine/home_soft/garment.py); not together with the two above.
    _home_garments = None
    # Fixture joint behaviours (engine/joint_behaviors.py) collected while the home scene is built.
    _joint_behaviors = None
    _robot_joint_friction = None
    _joint_friction_runtime = None
    _contact_impulse_config = None
    _contact_impulse_runtime = None
    _robot_native_friction = None

    @classmethod
    def _create_solver(cls, model, solver_cfg):
        if cls._home_garments:
            from newton.solvers import SolverMuJoCo
            from .home_soft.garment import GarmentSolver
            if cls._home_soft_volumes or cls._home_soft_props:
                raise RuntimeError('Garments share no solver with soft volumes or shell props yet')
            kwargs = cls._filter_solver_kwargs(SolverMuJoCo, solver_cfg)
            kwargs.pop('ls_parallel', None)
            # one cloth step per physics tick: every num_substeps solver steps
            solver = GarmentSolver(model, cls._home_garments, kwargs, every=cls._num_substeps)
            model.garment_solver = solver
            return solver
        if cls._home_soft_volumes and not cls._home_soft_props:
            from newton.solvers import SolverMuJoCo
            from .home_soft.soft_volume import SoftVolumeSolver
            kwargs = cls._filter_solver_kwargs(SolverMuJoCo, solver_cfg)
            kwargs.pop('ls_parallel', None)
            model.soft_volumes = cls._home_soft_volumes
            solver = SoftVolumeSolver(model, cls._home_soft_volumes, kwargs, iterations=solver_cfg.soft_volume_iterations,
                                      coupling_iterations=solver_cfg.coupling_iterations,
                                      hand_margin_m=solver_cfg.soft_volume_hand_margin_m,
                                      soft_substeps=solver_cfg.soft_volume_substeps,
                                      coupling=solver_cfg.soft_volume_coupling,
                                      hand_feedback=solver_cfg.soft_volume_hand_feedback,
                                      proxy_bodies=solver_cfg.soft_volume_proxy_bodies)
            print(f'Soft volumes: {len(cls._home_soft_volumes)}; {model.particle_count} particles, '
                  f'{model.tet_count} tetrahedra', flush=True)
            return solver
        if not cls._home_soft_props:
            return super()._create_solver(model, solver_cfg)
        from newton.solvers import SolverMuJoCo
        from .home_soft.soft_prop_solver import SoftPropSolver

        kwargs = cls._filter_solver_kwargs(SolverMuJoCo, solver_cfg)
        kwargs.pop('ls_parallel', None)
        model.soft_props = cls._home_soft_props
        solver = SoftPropSolver(model, cls._home_soft_props, kwargs,
                                iterations=solver_cfg.soft_iterations,
                                coupling_iterations=solver_cfg.coupling_iterations,
                                contact_stiffness_n_per_m=solver_cfg.soft_contact_ke_n_per_m)
        solver.current_state = cls.get_state_0
        print(f'Home deformable props: {len(cls._home_soft_props)}; '
              f'{model.particle_count} particles, {model.tri_count} triangles', flush=True)
        return solver

    @classmethod
    def _initialize_contacts(cls):
        super()._initialize_contacts()
        if cls._home_garments:
            import warp as wp
            # one tick on scratch states: the cloth kernels load before the graph capture and the controller
            if cls._collision_pipeline is not None:
                cls._collision_pipeline.collide(cls._model.state(), cls._contacts)
            # the rigid pipeline leaves the particles alone: the garment solver finds its own cloth contacts
            if cls._collision_pipeline is not None:
                cls._collision_pipeline._soft_rigid_contact_pair_count = 0
            cls._solver.warm_up(cls._model.control(), cls._contacts, cls._solver_dt)
            wp.synchronize()
        if cls._home_soft_volumes and not cls._home_soft_props:
            # One coupled step on scratch states before the controller starts: the first step loads and compiles the
            # soft solver's kernels (about 0.4 s), and inside the first control period it outlasted SONIC's 500 ms
            # LowState watchdog.
            import warp as wp
            scratch, out, control = cls._model.state(), cls._model.state(), cls._model.control()
            if cls._collision_pipeline is not None:
                cls._collision_pipeline.collide(scratch, cls._contacts)
            cls._solver.step(scratch, out, control, cls._contacts, cls._solver_dt)
            wp.synchronize()

    @classmethod
    def _build_solver(cls, model, solver_cfg):
        cls._joint_friction_runtime = None
        cls._joint_behavior_runtime = None
        if cls._robot_native_friction:
            # Official joint friction as MuJoCo-native terms (motor_friction.json application mujoco_native): Fs is
            # the dof frictionloss, Fd adds to the joint damping; set on the finalized model before the MuJoCo export.
            labels = list(model.joint_label)
            qd_start = model.joint_qd_start.numpy()
            friction, damping = model.joint_friction.numpy(), model.joint_damping.numpy()
            for path, fs, fd in cls._robot_native_friction:
                hits = [i for i, label in enumerate(labels) if label == path or label.endswith('/' + path)]
                if len(hits) != 1:
                    raise ValueError(f'Native friction joint must resolve exactly once: {path} ({len(hits)})')
                k = int(qd_start[hits[0]])
                if int(qd_start[hits[0] + 1]) - k != 1:
                    raise ValueError(f'Native friction requires a single hinge: {path}')
                friction[k] = fs
                damping[k] = damping[k] + fd
            model.joint_friction.assign(friction)
            model.joint_damping.assign(damping)
        if cls._robot_joint_friction:
            from .joint_friction import JointFriction
            # Replace passive terms before the native MuJoCo model is exported.
            cls._joint_friction_runtime = JointFriction(model, cls._robot_joint_friction)
        super()._build_solver(model, solver_cfg)
        if cls._contact_impulse_config:
            from .contact_impulses import ContactImpulseSensor
            cls._contact_impulse_runtime = ContactImpulseSensor(model,cls._solver,cls._contact_impulse_config)
        if cls._joint_friction_runtime is not None:
            # Recompute from the current state before every substep, including graph replay.
            cls.register_state_force_callback(cls._joint_friction_runtime.apply)
        if cls._joint_behaviors:
            from .joint_behaviors import JointBehaviors
            # Registered before CUDA graph capture, which follows solver construction.
            cls._joint_behavior_runtime = JointBehaviors(model, cls._joint_behaviors, cls._solver, dt=cls._solver_dt)
            cls.register_state_force_callback(cls._joint_behavior_runtime.apply)
        if cls._home_soft_props or cls._home_soft_volumes or cls._home_garments:
            from isaaclab_newton.physics.newton_manager import NewtonManager
            NewtonManager._use_single_state = False

    @classmethod
    def status_snapshot(cls):
        solver = cls._solver
        overflow = solver.mjw_data.overflow.numpy()
        return {'use_mujoco_cpu': bool(solver.use_mujoco_cpu),
                'overflow': int(np.max(np.abs(overflow))),
                'overflow_values': overflow.tolist()}

    @classmethod
    def _step_solver(cls, state_0, state_1, control, contacts, substep_dt):
        super()._step_solver(state_0,state_1,control,contacts,substep_dt)
        if cls._contact_impulse_runtime is not None:
            cls._contact_impulse_runtime.sample(state_1,substep_dt)

    @classmethod
    def _solver_specific_clear(cls):
        super()._solver_specific_clear()
        cls._contact_impulse_runtime = None
        cls._contact_impulse_config = None

    @classmethod
    def _check_solver_status(cls):
        status = cls.status_snapshot()
        if status['use_mujoco_cpu'] or status['overflow']:
            raise RuntimeError(f'MJWarp status failure: {status}')


@configclass
class SimpleMJWarpSolverCfg(MJWarpSolverCfg):
    class_type: type = SimpleNewtonMJWarpManager
    soft_iterations: int = 8
    # VBD iterations per coupling pass for tetrahedral soft volumes (validated value; shells use soft_iterations).
    soft_volume_iterations: int = 10
    # VBD substeps of the soft volumes per coupled step (SoftVolumeSolver): the volumes step at a smaller dt than the
    # rigid MuJoCo partition and the coupling exchange (1: the same dt).
    soft_volume_substeps: int = 1
    # 'proxy' (two-way lagged proxy bodies) or 'one_way' (MuJoCo, then VBD against the bodies' poses; SoftVolumeSolver)
    soft_volume_coupling: str = 'proxy'
    # one_way: the fingers stall on the soft volume (engine/home_soft/hand_feedback.py)
    soft_volume_hand_feedback: bool = False
    # 'all' or 'robot': the bodies that get a proxy in the soft volumes' VBD (SoftVolumeSolver)
    soft_volume_proxy_bodies: str = 'all'
    # Contact thickness of the robot hands in the soft volumes' particle contact only (SoftVolumeSolver).
    soft_volume_hand_margin_m: float = 0.
    coupling_iterations: int = 2
    soft_contact_ke_n_per_m: float | None = None
    integrator: str = 'implicitfast'
    cone: str = 'elliptic'
    # Friction-to-normal impedance ratio; a task may set physics.impratio. At 10 a fingertip hold of the b13 rice ball
    # crept out; 50 holds it (MuJoCo Warp has no noslip solver).
    impratio: float = 50.0
    tolerance: float = 1e-8
    ls_tolerance: float = 0.01
    ccd_iterations: int = 50
    # Up to four contacts per convex pair instead of one. A single contact lets a
    # mesh-hull prop resting on a box support yaw-creep in place.
    enable_multiccd: bool = False
