"""Sonic's existing motor and inertial-frame contracts over Newton state."""
import numpy as np


def body_inertial_velocity(cvel, subtree_com, inertial_position, inertial_rotation):
    """Match mj_objectVelocity(mjOBJ_BODY, local=1), returned linear then angular.

    MuJoCo BODY means the inertial frame, not the regular body frame. The
    controller's original prepare_obs uses this exact convention.
    """
    angular = np.asarray(cvel[:3])
    linear = np.asarray(cvel[3:]) + np.cross(angular, np.asarray(inertial_position) - subtree_com)
    rotation = np.asarray(inertial_rotation).reshape(3, 3)
    return np.concatenate((rotation.T @ linear, rotation.T @ angular))


def command_torques(snapshot, obs, groups, limits, gain_factors=None, *, joint_targets=None):
    """Apply the received Sonic feed-forward/PD command to this physics tick.

    ``gain_factors`` ({body joint: (kp factor, kd factor)}, engine/actuator_execution.py) scales the PD part of the
    named body joints as the simulation executes it. ``joint_targets`` may supply a (position, velocity) reference
    for selected joints while retaining their live LowCmd gains, feed-forward torque and effort limits.
    """
    messages = {'body': snapshot.low_cmd, 'left_hand': snapshot.left_hand_cmd,
                'right_hand': snapshot.right_hand_cmd}
    values = {}
    for group, names in groups.items():
        for i, name in enumerate(names):
            cmd = messages[group].motor_cmd[i]
            q, dq = obs[group + '_q'][i], obs[group + '_dq'][i]
            target_q, target_dq = (cmd.q, cmd.dq) if joint_targets is None else joint_targets.get(name, (cmd.q, cmd.dq))
            inputs = [cmd.tau, target_q, target_dq, cmd.kp, cmd.kd, q, dq, limits[name]]
            if not np.isfinite(inputs).all():
                raise ValueError(f'Nonfinite Sonic command/state: {name}')
            factor = gain_factors.get(name) if gain_factors and group == 'body' else None
            if factor is None:
                torque = cmd.tau + cmd.kp * (target_q - q) + cmd.kd * (target_dq - dq)
            else:
                torque = cmd.tau + factor[0] * cmd.kp * (target_q - q) + factor[1] * cmd.kd * (target_dq - dq)
            values[name] = float(np.clip(torque, -limits[name], limits[name]))
    return values


class SonicStateView:
    """Read native MJWarp arrays; preserve source joint and inertial axes.

    Newton can diagonalize inertia with different principal axes. Sonic's
    secondary IMU uses the original MJCF's inertial axes, so those constant
    axes are composed with the native regular-body transform explicitly.
    """
    episode_time_origin = None

    def __init__(self, manager, source, config, *, episode_time_origin=None):
        import mujoco
        self.manager, self.solver = manager, manager._solver
        self.compact_transfers = bool(config.get('SONIC_COMPACT_TRANSFERS', True))
        self.episode_time_origin = episode_time_origin
        self.source = source
        native = self.solver.mj_model
        self.groups = {'body': [], 'left_hand': [], 'right_hand': []}
        self.qindices, self.vindices, self.aindices, self.control_slots = {}, {}, {}, {}
        hand_count = 6 if config.get('HAND_TYPE', 'dex3') == 'inspire' else 7
        source_joint_ids = [int(j) for j in source.actuator_trnid[:, 0]]
        source_names = [source.joint(i).name for i in source_joint_ids]
        if (source.nu != 29 + 2 * hand_count or len(set(source_joint_ids)) != source.nu
                or source.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE):
            raise ValueError('Expected the selected floating G1 Sonic motor profile')
        self.limits = dict(zip(source_names, config['motor_effort_limit_list'], strict=True))
        self.gain_factors = {}  # actuator execution model (engine/actuator_execution.py); set by seed_sonic
        self.inspire = hand_count == 6
        self.source_indices = {}
        ctrl_sources = self.solver.mjc_actuator_ctrl_source.numpy()
        ctrl_indices = self.solver.mjc_actuator_to_newton_idx.numpy()
        for i, name in zip(source_joint_ids, source_names, strict=True):
            group = 'left_hand' if 'left_hand' in name else 'right_hand' if 'right_hand' in name else 'body'
            self.groups[group].append(name)
            joint = native.joint('g1_' + name)
            self.qindices[name], self.vindices[name] = int(joint.qposadr[0]), int(joint.dofadr[0])
            matches = np.flatnonzero(native.actuator_trnid[:, 0] == joint.id)
            if len(matches) != 1:
                raise ValueError(f'Ambiguous or changed source motor order: {name}')
            ai = self.aindices[name] = int(matches[0])
            if int(ctrl_sources[ai]) != 1:
                raise ValueError('Sonic requires native ctrl-direct motors')
            self.control_slots[name] = int(ctrl_indices[ai])
            self.source_indices[name] = i
        if [len(v) for v in self.groups.values()] != [29, hand_count, hand_count]:
            raise ValueError('Invalid Sonic body/hand groups')
        roots = np.flatnonzero(native.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
        root = native.joint(int(roots[0]))
        self.root_q, self.root_v = int(root.qposadr[0]), int(root.dofadr[0])
        body_map = self.solver.mjc_body_to_newton.numpy()[0]
        labels = manager.get_model().body_label
        self.torso = next(i for i, j in enumerate(body_map) if j >= 0 and labels[j].endswith('/torso_link'))
        self.root_body = int(native.body_rootid[self.torso])
        torso = source.body('torso_link').id
        self.torso_ipos = source.body_ipos[torso].copy()
        rotation = np.empty(9)
        mujoco.mju_quat2Mat(rotation, source.body_iquat[torso])
        self.torso_irot = rotation.reshape(3, 3)

    def refresh_after_seed(self):
        """GPU forward dynamics at the injected state, with no time integration.

        Isaac Lab's generic FK refreshes Newton body transforms only. This
        pinned solver adapter also refreshes acceleration/force/IMU buffers
        before the first DDS publication; it never calls CPU mj_step.

        With MuJoCo's own collision detection off (Newton contacts), the
        forward pass would reuse the contacts the last physics step loaded:
        those of the scene build, before the robot moved to its start pose.
        In a scanned HumanWorld room the robot stood inside walls there, and
        thousands of such stale contacts overflowed the constraint rows and
        made the accelerations non-finite. They are
        dropped here; the first physics step loads the contacts of this pose.
        """
        import mujoco_warp
        solver = self.solver
        if solver.use_mujoco_cpu:
            raise RuntimeError('Sonic validation requires GPU physics')
        solver._update_mjc_data(solver.mjw_data, self.manager.get_model(), self.manager.get_state_0())
        solver._apply_mjc_control(self.manager.get_model(), self.manager.get_state_0(),
                                  self.manager.get_control(), solver.mjw_data)
        if not solver.mjw_model.opt.run_collision_detection:
            solver.mjw_data.nacon.zero_()
        mujoco_warp.forward(solver.mjw_model, solver.mjw_data)

    def prepare_obs(self):
        if getattr(self, 'compact_transfers', True) and getattr(getattr(self.solver.mjw_data.qpos, 'device', None), 'is_cuda', False):
            return self._prepare_obs_compact()
        return self.prepare_obs_reference()

    def _prepare_obs_compact(self):
        from .gpu_transfer import SelectedReadback
        names = [name for group in self.groups.values() for name in group]
        if not hasattr(self, '_readback'):
            def components(body, width):
                return list(range(body * width, (body + 1) * width))
            selection = {
                'qpos': list(range(self.root_q, self.root_q + 7)) + [self.qindices[n] for n in names],
                'qvel': list(range(self.root_v, self.root_v + 6)) + [self.vindices[n] for n in names],
                'qacc': list(range(self.root_v, self.root_v + 6)) + [self.vindices[n] for n in names],
                'actuator_force': [self.aindices[n] for n in names],
                'xquat': components(self.torso, 4), 'xmat': components(self.torso, 9),
                'xpos': components(self.torso, 3), 'cvel': components(self.torso, 6),
                'subtree_com': components(self.root_body, 3), 'time': [0]}
            self._readback = SelectedReadback(self.solver.mjw_data, selection)
        arrays = self._readback.read()
        rotation = arrays['xmat'].reshape(3, 3)
        pos = arrays['xpos'] + rotation @ self.torso_ipos
        obs = {'floating_base_pose': arrays['qpos'][:7].copy(),
               'floating_base_vel': arrays['qvel'][:6].copy(),
               'floating_base_acc': arrays['qacc'][:6].copy(),
               'secondary_imu_quat': arrays['xquat'].copy(),
               'secondary_imu_vel': body_inertial_velocity(arrays['cvel'], arrays['subtree_com'],
                                                          pos, rotation @ self.torso_irot),
               'time': (float(arrays['time'][0]) if self.episode_time_origin is None else
                        self.manager.get_simulation_time() - self.episode_time_origin)}
        offset = 0
        for group, group_names in self.groups.items():
            count = len(group_names)
            for suffix, field, start in [('_q', 'qpos', 7), ('_dq', 'qvel', 6),
                                         ('_ddq', 'qacc', 6), ('_tau_est', 'actuator_force', 0)]:
                obs[group + suffix] = arrays[field][start + offset:start + offset + count].copy()
            offset += count
        if not all(np.isfinite(v).all() for v in obs.values()):
            raise ValueError('Nonfinite Sonic proprioception')
        return obs

    def prepare_obs_reference(self):
        """Unoptimized reference retained for numerical equivalence tests."""
        data = self.solver.mjw_data
        arrays = {n: getattr(data, n).numpy()[0] for n in (
            'qpos', 'qvel', 'qacc', 'actuator_force', 'xquat', 'xmat', 'xpos', 'subtree_com', 'cvel')}
        obs = {'floating_base_pose': arrays['qpos'][self.root_q:self.root_q + 7].copy(),
               'floating_base_vel': arrays['qvel'][self.root_v:self.root_v + 6].copy(),
               'floating_base_acc': arrays['qacc'][self.root_v:self.root_v + 6].copy(),
               'secondary_imu_quat': arrays['xquat'][self.torso].copy(),
               'time': (float(data.time.numpy()[0]) if self.episode_time_origin is None else
                        self.manager.get_simulation_time() - self.episode_time_origin)}
        rotation = arrays['xmat'][self.torso].reshape(3, 3)
        pos = arrays['xpos'][self.torso] + rotation @ self.torso_ipos
        obs['secondary_imu_vel'] = body_inertial_velocity(
            arrays['cvel'][self.torso], arrays['subtree_com'][self.root_body],
            pos, rotation @ self.torso_irot)
        for group, names in self.groups.items():
            for suffix, field, indices in [('_q', 'qpos', self.qindices), ('_dq', 'qvel', self.vindices),
                                            ('_ddq', 'qacc', self.vindices), ('_tau_est', 'actuator_force', self.aindices)]:
                obs[group + suffix] = arrays[field][[indices[n] for n in names]].copy()
        if not all(np.isfinite(v).all() for v in obs.values()):
            raise ValueError('Nonfinite Sonic proprioception')
        return obs

    def write_command(self, snapshot, *, observation=None):
        """Use an explicit current-step observation, or read one for legacy callers.

        The caller must not advance or reset physics between reading observation
        and applying the command. Commands may update while physics is paused.
        """
        obs = self.prepare_obs() if observation is None else observation
        values = command_torques(snapshot, obs, self.groups, self.limits, self.gain_factors)
        if getattr(self, 'inspire', False):
            self.inspire_self_lock({name: float(message.motor_cmd[i].q)
                                    for group, message in (('left_hand', snapshot.left_hand_cmd),
                                                           ('right_hand', snapshot.right_hand_cmd))
                                    for i, name in enumerate(self.groups[group])}, obs)
        self.write_named_controls(values)
        return obs, values

    def inspire_self_lock(self, goals, obs):
        """RH56DFX linear servos are screw-driven: a grasped object cannot push a stopped finger back open.

        ``goals``: this step's target angle (rad; sim joint angles grow as the hand closes) per INSPIRE joint name.
        While a joint is commanded further closed than it is, its opening limit (a solver constraint) follows the
        most closed position it reached; an opening command releases it. No slack: with 0.02 rad of slack and the
        soft limit a held barrel pushed the thumb bend from 0.90 back to open; real holds never return.
        """
        if not hasattr(self, '_inspire_lock_joints'):
            self._inspire_lock_joints = {name: self.solver.mj_model.joint('g1_' + name).id
                                         for group in ('left_hand', 'right_hand') for name in self.groups[group]}
            self._inspire_base_range = self.solver.mjw_model.jnt_range.numpy().copy()
            self._inspire_locks = {}
        q = {name: float(obs[group + '_q'][i]) for group in ('left_hand', 'right_hand')
             for i, name in enumerate(self.groups[group])}
        locks = self._inspire_locks
        for name, goal in goals.items():
            x = q[name]
            locks[name] = max(locks.get(name) or x, x) if goal > x + 1e-3 else None
        ranges = self._inspire_base_range.copy()
        for name, value in locks.items():
            if value is not None:
                j = self._inspire_lock_joints[name]
                ranges[:, j, 0] = max(self._inspire_base_range[0, j, 0], value)
        self.solver.mjw_model.jnt_range.assign(ranges)

    def write_named_controls(self, values):
        ctrl = self.manager.get_control().mujoco.ctrl
        if getattr(self, 'compact_transfers', True) and getattr(getattr(ctrl, 'device', None), 'is_cuda', False):
            from .gpu_transfer import IndexedControlWriter
            names = tuple(values)
            if not hasattr(self, '_control_writer') or self._control_names != names or self._control_writer.ctrl is not ctrl:
                self._control_writer = IndexedControlWriter(ctrl, [self.control_slots[n] for n in names])
                self._control_names = names
            self._control_writer.write([values[n] for n in names])
            return
        array = ctrl.numpy()
        for name, value in values.items():
            array[self.control_slots[name]] = value
        ctrl.assign(array)
