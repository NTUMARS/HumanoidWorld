"""G1 MP dispatch; preserve source PD cadence and held arm/hand controls."""
import math


def pd_torque(target, position, stiffness, velocity, damping, limit):
    if not all(math.isfinite(v) for v in (target, position, stiffness, velocity, damping, limit)):
        raise ValueError('Nonfinite PD input')
    return max(-limit, min(limit, (target - position) * stiffness - velocity * damping))


class NewtonControlView:
    def __init__(self, manager, index):
        self.control = manager.get_control()
        self.slots = dict(index.actuator_by_name)

    def write(self, values):
        import numpy as np
        array = self.control.mujoco.ctrl.numpy()
        for name, value in values.items():
            if not math.isfinite(value):
                raise ValueError(f'Nonfinite control: {name}')
            array[self.slots['g1/' + name]] = value
        self.control.mujoco.ctrl.assign(np.asarray(array, dtype=np.float32))


class G1MPControlBridge:
    def __init__(self, config, policy, state=None):
        self.config = config
        self.policy = policy
        self.state = state
        self.names = config['joint_names']
        self.hand_names = config['hand_names']
        self.joint_indices = {name: i for i, name in enumerate(self.names)}
        self.reset()

    def reset(self, state=None):
        if state is not None:
            self.state = state
        if hasattr(self, 'held') and self.policy is not None:
            # SIMPLE recreates AMO on robot reset, including both history
            # buffers, the reset orientation, commands and gait phase.
            self.policy.__init__(robot_type=self.policy.robot_type,
                                 device=self.policy.device, joint_names=self.policy.joint_names)
        self.command = None
        self.is_replay = self.is_eval = False
        self.target_waist_qpos = self.target_hand_qpos = self.last_target_hand_qpos = None
        self.height = self.desired_robot_pose = None
        self.last_target_yaw = 0
        self.held = dict.fromkeys(self.names, 0.0)
        self.pd_target = None
        self.output_joint_names = self.names[:15]
        self.policy_calls = 0

    def torque(self, name, target, state):
        i = self.joint_indices[name]
        return pd_torque(target, state.qpos[name], self.config['stiffness'][i],
                         state.qvel[name], self.config['damping'][i], self.config['torque_limits'][i])

    def apply_action(self, action, state=None):
        state = state if state is not None else self.state.snapshot()
        params, kind = action.parameters, action.type
        if kind == 'loco_command':
            command = params.get('command')
            if command is None or len(command) == 0:
                command = self.policy._last_commands
            if params.get('keep_waist_pose', False):
                self.command[:4] = command[:4]
            else:
                self.command = command
                self.target_waist_qpos = None
            self.last_target_yaw = self.command[1]
            self.height = self.command[3]
            self.command[5] = -.15
            self.desired_robot_pose = params['desired_robot_pose'] if params.get('motion_type') == 'walk' else None
        elif kind == 'replay_move_actuators':
            self.command = [0, 0, 0, 0, 0, -.15, 0]
            self.is_replay = True
            targets = params['target_qpos']
            self.target_waist_qpos = [targets[n] for n in self.names[12:15]]
            self.pd_target = []
            self.output_joint_names = self.names[:15]
            for name, value in targets.items():
                if name in self.names[:15]:
                    self.pd_target.append(value)
                else:
                    self.held[name] = self.torque(name, value, state) if name in self.hand_names else value
        elif 'eval' in kind:
            self.is_eval = True
            self.command = params['action_command']
            self.target_waist_qpos = [params['waist_qpos'][n] for n in self.names[12:15]]
            for name, value in params['target_qpos'].items():
                self.held[name] = self.torque(name, value, state) if name in self.hand_names else value
        elif any(token in kind for token in ('move_qpos', 'open_eef', 'close_eef')):
            self.command = [0, self.last_target_yaw, 0, self.height or 0, 0, -.15, 0, 0]
            targets = params['target_qpos']
            if kind in ('open_eef', 'close_eef'):
                uid = params.get('hand_uid')
                if uid is None:
                    raise ValueError('Source G1 eef commands require a hand_uid')
                side = 'left' if 'left' in uid else 'right' if 'right' in uid else None
                selected = [n for n in self.hand_names if side is None or side in n]
                for hand in ('left', 'right'):
                    if side is None or side == hand:
                        names = [n for n in self.hand_names if hand in n]
                        values = [0.] * 7 if kind == 'open_eef' else self.config[hand + '_eef_close']
                        self.held.update(zip(names, values))
                if kind == 'open_eef':
                    self.target_hand_qpos = dict.fromkeys(self.hand_names, 0.) if side is None else self.last_target_hand_qpos.copy()
                    self.target_hand_qpos.update(dict.fromkeys(selected, 0.))
            else:
                self.target_waist_qpos = [targets[n] for n in self.names[12:15]]
                keep = params.get('keep_force', False)
                keys = list(targets)[3:24] if keep else list(targets)[3:]
                for name in keys:
                    self.held[name] = self.torque(name, targets[name], state) if name in self.hand_names else targets[name]
                self.target_hand_qpos = {n: targets[n] for n in self.hand_names if n in targets}
                if keep:
                    for name in self.hand_names:
                        if 'right' in name:
                            i = self.joint_indices[name]
                            self.target_hand_qpos[name] = state.qpos[name] + (
                                self.held[name] + state.qvel[name] * self.config['damping'][i]) / self.config['stiffness'][i]
                self.last_target_hand_qpos = self.target_hand_qpos.copy()
        else:
            raise ValueError(f'Unknown G1 action: {kind}')

    def before_physics_tick(self, state, control=None, tick_index=0):
        state = state.snapshot() if hasattr(state, 'snapshot') else state
        if tick_index == 0 and not self.is_replay:
            joints, sensors = state.policy_inputs()
            fn = self.policy.get_eval_action if self.is_eval else self.policy.get_action
            target, names = fn(joints, {}, sensors, self.command)
            self.pd_target, self.output_joint_names = list(target), list(names)
            self.policy_calls += 1
        if self.target_waist_qpos is not None:
            self.pd_target[12:15] = self.target_waist_qpos
        values = self.held.copy()
        for target, name in zip(self.pd_target, self.output_joint_names):
            values[name] = self.torque(name, target, state)
        if control is not None:
            control.write(values)
        return values


class G1MPStepper:
    """The MP action cadence; Task metadata supplies the physics timestep."""
    ticks_per_action = 10

    def __init__(self, sim, bridge, state, control, physics_dt):
        if not math.isclose(physics_dt, .002, rel_tol=0, abs_tol=1e-12):
            raise ValueError('Pinned G1 MP policy requires Task physics_dt=0.002')
        if not math.isclose(sim.get_physics_dt(), physics_dt, rel_tol=0, abs_tol=1e-12):
            raise ValueError('Simulation timestep differs from Task physics_dt')
        self.sim, self.bridge, self.state, self.control = sim, bridge, state, control
        self.physics_dt = physics_dt
        self.physics_ticks = 0

    def step(self, action, after_tick=None):
        from humanoid_newton.engine.state import check_finite
        self.bridge.apply_action(action, self.state.snapshot())
        for tick in range(self.ticks_per_action):
            before = self.state.snapshot()
            values = self.bridge.before_physics_tick(before, self.control, tick)
            self.sim.step(render=False)
            check_finite(self.sim.physics_manager)
            self.physics_ticks += 1
            if after_tick is not None:
                after_tick(tick, before, values)
