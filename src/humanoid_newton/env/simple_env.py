"""Original SIMPLE Task lifecycle with one native Newton GPU physics owner."""
from pathlib import Path
import json
import gymnasium as gym
import numpy as np

from humanoid_newton.runtime.task_source import TaskRuntimeAdapter
from humanoid_newton.engine.task_view import TaskEvaluator, NewtonTaskPhysicsView


class SimpleNewtonEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 50}

    def __init__(self, task, *, physics='newton_mjwarp', renderer='newton_warp',
                 data_root=None, output=None, simple_root=None):
        if physics != 'newton_mjwarp': raise ValueError('Only native Newton MJWarp GPU physics is supported')
        if renderer not in ('newton_warp', 'ovrtx', 'isaac_rtx'): raise ValueError(f'Unknown renderer: {renderer}')
        self.simple_root = Path(simple_root or Path(__file__).resolve().parents[2]/'upstream/SIMPLE')
        checkout = Path(__file__).resolve().parents[3]
        self.data_root = Path(data_root or checkout/'data')
        self.output, self.renderer = Path(output or checkout/'results/replay'), renderer
        self.output.mkdir(parents=True, exist_ok=True)
        self.adapter = TaskRuntimeAdapter(self.simple_root, self.data_root, task)
        self.task, self.definition = self.adapter.task, self.adapter.definition
        self.action_space = self.task.action_space
        self.render_mode = 'rgb_array'
        self.step_count = self.physics_ticks = self.reset_count = 0
        self._success = False
        self.sim = self.cameras = self._context = None
        self._fingerprint = None
        self.phase = 'warmup'
        if any((self.output/name).exists() for name in ('physics.jsonl', 'actions.jsonl')):
            raise FileExistsError(f'Environment trace output must be fresh: {self.output}')
        self._trace = (self.output/'physics.jsonl').open('x')
        self._actions = (self.output/'actions.jsonl').open('x')

    def _build(self):
        from isaaclab.sim import SimulationCfg, build_simulation_context
        from isaaclab_newton.physics import NewtonCfg, NewtonShapeCfg
        from humanoid_newton.engine.manager import SimpleMJWarpSolverCfg
        from humanoid_newton.engine.task_scene import TaskSceneCompiler
        from humanoid_newton.rendering.task_cameras import TaskCameras
        from humanoid_newton.engine.contacts import NewtonContactReader
        generation = self.output/f'scene-{self.reset_count:03d}'
        generation.mkdir()
        dt = self.task.metadata['physics_dt']
        cfg = SimulationCfg(dt=dt, device='cuda:0', physics=NewtonCfg(
            solver_cfg=SimpleMJWarpSolverCfg(save_to_mjcf=str(generation/'model.xml')),
            default_shape_cfg=NewtonShapeCfg(gap=0., margin=0.), use_cuda_graph=False))
        self._context = build_simulation_context(sim_cfg=cfg, create_new_stage=True)
        self.sim = self._context.__enter__()
        self.compiler = TaskSceneCompiler(self.sim, self.task, self.data_root, generation)
        self.bindings = self.compiler.build()
        self.cameras = TaskCameras(self.sim, self.task, self.bindings, self.renderer, generation/'rendering')
        self.sim.reset()
        self.bindings = self.compiler.bind()
        self.contacts = NewtonContactReader(self.sim.physics_manager)
        self.observation_space = gym.spaces.Dict({
            'joint_qpos': gym.spaces.Box(-np.inf, np.inf, (43,), np.float32),
            **{key: gym.spaces.Box(0, 255, (1080,1920,3), np.uint8) for key in self.cameras.cameras}})

    def _bind_control(self):
        manager = self.sim.physics_manager
        model = manager.get_model()
        starts = model.joint_q_start.numpy()
        roots = [int(starts[i]) for i,name in enumerate(model.joint_label)
                 if name.startswith('g1/') and starts[i+1]-starts[i] == 7]
        if len(roots) != 1: raise ValueError('Expected exactly one original robot free root')
        self._root_q_start = roots[0]
        if self.definition.controller == 'mp_amo':
            from humanoid_newton.engine.g1_source import read_g1_contract, load_amo_policy
            from humanoid_newton.engine.state import NewtonStateView
            from humanoid_newton.engine.control import G1MPControlBridge, G1MPStepper, NewtonControlView
            source = self.simple_root/'src/simple/robots'
            config = read_g1_contract(source/'g1_wholebody.py')
            self.state_view = NewtonStateView(manager, config['joint_names'], self.bindings.robot.root_prim_path)
            policy = load_amo_policy(source/'policy', self.data_root/'robots/g1', config['joint_names'])
            self.bridge = G1MPControlBridge(config, policy, self.state_view)
            self.stepper = G1MPStepper(self.sim, self.bridge, self.state_view,
                                     NewtonControlView(manager, self.bindings.index), self.task.metadata['physics_dt'])
        else:
            import mujoco
            from gear_sonic.utils.mujoco_sim.configs import SimLoopConfig
            from humanoid_newton.engine.sonic import SonicStateView
            from humanoid_newton.engine.sonic_actions import SonicActionBridge
            self.sonic_config = SimLoopConfig().load_wbc_yaml()
            self.sonic_config['ENV_NAME'] = 'simple'
            source = mujoco.MjModel.from_xml_path(str(self.data_root/self.task.robot.mjcf_path))
            self.state_view = SonicStateView(manager, source, self.sonic_config,
                                            episode_time_origin=manager.get_simulation_time())
            self.bridge = SonicActionBridge(self.state_view, self.sonic_config)
            self.task.robot.prepare_obs = self.state_view.prepare_obs

    def reset(self, *, seed=None, options=None):
        from humanoid_newton.engine.task_scene import scene_fingerprint
        super().reset(seed=seed)
        self.adapter.reset(seed=seed, options=options)
        fingerprint = scene_fingerprint(self.task)
        self.reset_count += 1
        self.phase = 'warmup'
        self._source_render_steps = 0
        if self.sim is None or fingerprint != self._fingerprint:
            self._close_context()
            self._build()
            restored = dict(joint_q=self.bindings.initial_state['joint_q'],
                            control=self.bindings.initial_control, rebuilt=True)
        else:
            from humanoid_newton.rendering.task_cameras import camera_specs
            fresh = camera_specs(self.task, self.bindings, 1920, 1080)
            current = {key: {k:v for k,v in spec.items() if k != 'authored_projection_verified'}
                       for key, spec in self.cameras.specs.items()}
            if fresh != current:
                raise ValueError('Changed camera calibration/mount requires a validated renderer reconfiguration')
            restored = self.compiler.restore()
            restored['rebuilt'] = False
        self._fingerprint = fingerprint
        self._bind_control()
        self.cameras.reset()
        self._write_json(self.output/f'reset-{self.reset_count:03d}.json', restored)
        # Initial direct authored controls, no policy action; exactly one physics tick.
        self.sim.step(render=False)
        self.physics_ticks += 1
        self._capture_tick('reset')
        self._source_layout_step()
        self.step_count, self._success = 0, False
        self.close_cmd_received = False
        return self._get_obs(), self._get_info()

    def _advance_action(self, action):
        if self.sim is None: raise RuntimeError('Reset the environment before step')
        if self.definition.controller == 'mp_amo':
            def after_tick(tick, before, values):
                self.physics_ticks += 1
                self._capture_tick('action', values)
            self.stepper.step(action, after_tick=after_tick)
            self._source_layout_step()
        else:
            for _ in range(4):
                _, values = self.bridge.apply_action(action)
                self.sim.step(render=False)
                self.physics_ticks += 1
                self._capture_tick('action', values)
                self._source_layout_step()

    def _source_layout_step(self):
        """MujocoSimulator.step's delayed Layout update: MP/action, Sonic/tick."""
        self._source_render_steps += 1
        if self._source_render_steps <= 5: return
        state = self.sim.physics_manager.get_state_0()
        poses = state.body_q.numpy()
        for key,index in self.bindings.object_bodies.items():
            actor = self.task.layout.actors[key]
            actor.pose.position = poses[index,:3].tolist()
            actor.pose.quaternion = poses[index,[6,3,4,5]].tolist()
        q = np.asarray(state.joint_q.numpy()[self._root_q_start:self._root_q_start+7], dtype=float)
        self.task.layout.actors['robot'].pose.position = np.round(q[:3],3).tolist()
        self.task.layout.actors['robot'].pose.quaternion = np.round(q[[6,3,4,5]],3).tolist()

    def _capture_tick(self, kind, values=None):
        from humanoid_newton.engine.state import check_finite
        manager = self.sim.physics_manager
        check_finite(manager)
        self.snapshot = self.contacts.capture(self.physics_ticks)
        state = manager.get_state_0()
        row = dict(step=self.physics_ticks, reset=self.reset_count, phase=self.phase, kind=kind,
                   joint_q=state.joint_q.numpy(), joint_qd=state.joint_qd.numpy(),
                   body_q=state.body_q.numpy(), body_qd=state.body_qd.numpy(),
                   control=manager.get_control().mujoco.ctrl.numpy(), named_control=values,
                   contacts=[vars(pair) for pair in self.snapshot.pairs], overflow=self.snapshot.overflow)
        native = manager._solver.mjw_data
        row['native'] = {name:getattr(native,name).numpy() for name in
                         ('qpos','qvel','qacc','actuator_force','time')}
        self._trace.write(json.dumps(row, default=self._json_default)+'\n')

    def _physics_view(self):
        model = self.sim.physics_manager.get_model()
        body_aliases = {model.body_label[index]: name for name,index in self.bindings.body_aliases.items()}
        starts = model.joint_q_start.numpy()
        joint_aliases = {name: model.joint_label[index] for name,index in self.bindings.joint_aliases.items()
                         if starts[index+1] > starts[index]}
        return NewtonTaskPhysicsView.from_manager(self.adapter.task_id, self.sim.physics_manager,
            self.bindings.index, body_aliases, joint_aliases, self.snapshot, lambda: self.physics_ticks)

    def _get_obs(self):
        if self.definition.controller == 'mp_amo':
            qpos = self.state_view.joint_qpos()
        else:
            obs = self.state_view.prepare_obs()
            named = {name: value for group,names in self.state_view.groups.items()
                     for name,value in zip(names, obs[group+'_q'])}
            qpos = np.asarray([named[name] for name in self.task.robot.joint_names], dtype=np.float32)
        return {'joint_qpos': qpos, **self.render()}

    def _get_info(self):
        poses = self.sim.physics_manager.get_state_0().body_q.numpy()
        info = {key: poses[index][[0,1,2,6,3,4,5]].copy() for key,index in self.bindings.object_bodies.items()}
        if self.definition.controller == 'sonic_decoupled': info['proprio'] = self.state_view.prepare_obs()
        return info

    def step(self, action):
        self._advance_action(action)
        self.step_count += 1
        observation, info = self._get_obs(), self._get_info()
        reward, terminated, truncated = TaskEvaluator().evaluate(self.task, info, self._physics_view())
        self._success = terminated
        self._write_action_trace(action, info, reward, terminated)
        return observation, reward, terminated, truncated, info

    def _write_action_trace(self, action, info, reward, success):
        self._actions.write(json.dumps(dict(step=self.physics_ticks, action_index=self.step_count,
            reset=self.reset_count, phase=self.phase, action_type=action.type, parameters=action.parameters,
            info=info, reward=float(reward), success=bool(success)), default=self._json_default)+'\n')

    @staticmethod
    def _json_default(value):
        if hasattr(value, 'tolist'): return value.tolist()
        raise TypeError(f'Unserializable trace value: {type(value)}')

    def _write_json(self, path, value):
        path.write_text(json.dumps(value, indent=2, default=self._json_default)+'\n')

    def render(self):
        if self.cameras is None: raise RuntimeError('Reset before rendering')
        return self.cameras.render()

    def _close_context(self):
        if self.cameras is not None:
            self.cameras.close()
            self.cameras = None
        if self._context is not None:
            self._context.__exit__(None, None, None)
            self._context = self.sim = None

    def close(self):
        try:
            self._close_context()
        finally:
            self._trace.close()
            self._actions.close()
