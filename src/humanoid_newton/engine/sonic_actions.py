"""The pinned G1 Sonic motor and elastic-band ActionCmd boundary for Newton."""
from types import SimpleNamespace

import numpy as np

from humanoid_newton.engine.sonic import body_inertial_velocity, command_torques


def _vector(value, count, field):
    array = np.asarray(value, dtype=float)
    if array.shape != (count,):
        raise ValueError(f'{field} must have shape ({count},), got {array.shape}')
    if not np.isfinite(array).all():
        raise ValueError(f'Nonfinite Sonic {field}')
    return array


class SonicActionBridge:
    """Apply source actions through named Newton Control and State slots.

    This bounded adapter supports the source's USE_SENSOR=False and
    FREE_BASE=False configuration. The free physical root remains passive;
    FREE_BASE refers to the source's optional six extra root actuators.

    Inject the unchanged upstream ElasticBand to enable band actions. Its
    cached wrench is added before every solver substep, like persistent
    MuJoCo xfrc_applied. Host buffer updates require use_cuda_graph=False;
    under that setting registration after solver initialization is supported.
    """
    def __init__(self, view, config, *, elastic_band=None, band_body='pelvis'):
        if config.get('USE_SENSOR', False):
            raise ValueError('Sonic ActionCmd bridge requires USE_SENSOR=False')
        if config.get('FREE_BASE', False):
            raise ValueError('Sonic ActionCmd bridge requires FREE_BASE=False')
        self.view, self.config = view, config
        self.elastic_band = elastic_band
        self._torques = {name: 0. for names in view.groups.values() for name in names}
        self._band_wrench = np.zeros(6)
        if elastic_band is not None:
            if getattr(view.manager._cfg, 'use_cuda_graph', True):
                raise ValueError('Sonic elastic_band requires use_cuda_graph=False')
            body_map = view.solver.mjc_body_to_newton.numpy()
            if body_map.shape[0] != 1:
                raise ValueError('Sonic elastic_band requires one Newton world')
            labels = view.manager.get_model().body_label
            matches = [(i, int(j)) for i, j in enumerate(body_map[0])
                       if j >= 0 and labels[int(j)].endswith('/' + band_body)]
            if len(matches) != 1:
                raise ValueError(f'Ambiguous or missing Sonic band body: {band_body}')
            self._band_native_body, self._band_newton_body = matches[0]
            self._band_root = int(view.solver.mj_model.body_rootid[self._band_native_body])
            self._band_ipos = view.source.body_ipos[view.source.body(band_body).id].copy()
            view.manager.register_state_force_callback(self._apply_band_force)

    def _band_pose(self):
        data = self.view.solver.mjw_data
        arrays = {field: getattr(data, field).numpy()[0] for field in
                  ('xpos', 'xquat', 'xmat', 'cvel', 'subtree_com')}
        body = self._band_native_body
        position = arrays['xpos'][body]
        rotation = arrays['xmat'][body].reshape(3, 3)
        com_position = position + rotation @ self._band_ipos
        velocity = body_inertial_velocity(arrays['cvel'][body], arrays['subtree_com'][self._band_root],
                                          com_position, np.eye(3))
        # Source xpos/xquat describe the regular body frame, whereas
        # mj_objectVelocity(BODY, local=0) describes the COM in world axes.
        return _vector(np.concatenate((position, arrays['xquat'][body], velocity)), 13, 'band pose')

    def _apply_band_force(self, state):
        if not self._band_wrench.any():
            return
        forces = state.body_f.numpy()
        body = self._band_newton_body
        # Pinned Newton apply_mjc_body_f_kernel copies this world COM wrench
        # to xfrc_applied. Both use [force, torque]; no lever-arm shift applies.
        forces[body] += self._band_wrench
        _vector(forces[body], 6, 'accumulated band force')
        state.body_f.assign(forces)

    def _write_motors(self, values):
        clipped = {}
        for name, torque in values.items():
            limit = self.view.limits[name]
            if not np.isfinite([torque, limit]).all() or limit < 0:
                raise ValueError(f'Nonfinite Sonic torque or invalid limit: {name}')
            clipped[name] = float(np.clip(torque, -limit, limit))
        self.view.write_named_controls(clipped)
        self._torques = clipped
        return clipped.copy()

    def _pd(self, values, obs, group, target, kp, kd):
        names = self.view.groups[group]
        count = len(names)
        target_name = 'target_q' if group == 'body' else group + '_q'
        target = _vector(target, count, target_name)
        q = _vector(obs[group + '_q'], count, group + '_q state')
        dq = _vector(obs[group + '_dq'], count, group + '_dq state')
        torques = kp * (target - q) - kd * dq
        values.update(zip(names, torques, strict=True))

    def apply_action(self, action_cmd):
        """Return (fresh obs, named torques) for motors, or the band's COM wrench."""
        if action_cmd.type == 'elastic_band':
            if self.elastic_band is None:
                raise ValueError('Sonic elastic_band action requires an upstream ElasticBand instance')
            wrench = _vector(self.elastic_band.Advance(self._band_pose()), 6, 'band wrench')
            self._band_wrench = wrench.copy()
            return wrench.copy()
        if action_cmd.type == 'wbc_torque':
            if action_cmd['use_sensor']:
                raise ValueError('Sonic wbc_torque requires use_sensor=False')
            obs = self.view.prepare_obs()
            snapshot = SimpleNamespace(**{field: action_cmd[field] for field in
                ('low_cmd', 'left_hand_cmd', 'right_hand_cmd')})
            values = command_torques(snapshot, obs, self.view.groups, self.view.limits,
                                     getattr(self.view, 'gain_factors', None))
            return obs, self._write_motors(values)
        if action_cmd.type == 'decoupled_wbc':
            obs = self.view.prepare_obs()
            count = len(self.view.groups['body'])
            kp = _vector(self.config.get('MOTOR_KP', [100.] * count), count, 'MOTOR_KP')
            kd = _vector(self.config.get('MOTOR_KD', [5.] * count), count, 'MOTOR_KD')
            # Source self.torques survives commands that omit a hand target.
            values = self._torques.copy()
            self._pd(values, obs, 'body', action_cmd['target_q'], kp, kd)
            for group in ('left_hand', 'right_hand'):
                target = action_cmd[group + '_q']
                if target is not None:
                    self._pd(values, obs, group, target, np.array([5., 5., 5., 2.5, 2.5, 2.5, 2.5]), 1.)
            return obs, self._write_motors(values)
        raise ValueError(f'Unsupported Sonic action: {action_cmd.type}')

    def reset(self):
        """Clear cached commands and named controls; preserve other state forces."""
        self._write_motors(dict.fromkeys(self._torques, 0.))
        self._band_wrench[:] = 0.
