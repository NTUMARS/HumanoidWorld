"""Named Newton state and the two read-only sensor inputs consumed by AMO."""
from dataclasses import dataclass
from types import SimpleNamespace
import math


def check_finite(manager):
    """Check native state, controls and active solver contacts, with or without actuators."""
    import numpy as np
    state, control = manager.get_state_0(), manager.get_control()
    fields = [(state, ('body_q', 'body_qd', 'body_f', 'joint_q', 'joint_qd')),
              (control, ('joint_f', 'joint_target_q', 'joint_target_qd')),
              (manager._solver.mjw_data, ('qpos', 'qvel', 'qacc', 'ctrl'))]
    # ctrl-direct MJCF actuators request this optional Control namespace.
    # Procedural passive/contact-only scenes do not have it.
    if hasattr(control, 'mujoco'):
        fields.append((control.mujoco, ('ctrl',)))
    for obj, names in fields:
        for name in names:
            value = getattr(obj, name)
            if value is not None and not np.isfinite(value.numpy()).all():
                raise RuntimeError(f'Nonfinite {type(obj).__name__}.{name}')
    data = manager._solver.mjw_data
    count = int(data.nacon.numpy().sum())
    for name in ('pos', 'dist', 'frame'):
        if not np.isfinite(getattr(data.contact, name).numpy()[:count]).all():
            raise RuntimeError(f'Nonfinite contact.{name}')
    return count


def body_sensor_values(transform, velocity, gyro_cutoff=34.9):
    if len(transform) != 7 or len(velocity) != 6 or not all(math.isfinite(v) for v in (*transform, *velocity)):
        raise ValueError('Invalid body transform or velocity')
    x, y, z, w = transform[3:]
    if abs(x*x + y*y + z*z + w*w - 1) > 1e-4:
        raise ValueError('Body quaternion is not normalized')
    vx, vy, vz = velocity[3:]
    # Inverse body rotation: Newton angular velocity is world-frame; the
    # source gyro uses the pelvis IMU frame (identity rotation in this MJCF).
    tx, ty, tz = 2*(-y*vz + z*vy), 2*(-z*vx + x*vz), 2*(-x*vy + y*vx)
    local = (vx + w*tx - y*tz + z*ty,
             vy + w*ty - z*tx + x*tz,
             vz + w*tz - x*ty + y*tx)
    # Authored MuJoCo gyro cutoff is component-wise clipping, not a filter.
    return (w, x, y, z), tuple(max(-gyro_cutoff, min(gyro_cutoff, v)) for v in local)


@dataclass(frozen=True)
class StateSnapshot:
    qpos: dict
    qvel: dict
    orientation: object
    angular_velocity: object

    def policy_inputs(self):
        import numpy as np
        joints = {name: SimpleNamespace(qpos=np.asarray([value], dtype=np.float32),
                                        qvel=np.asarray([self.qvel[name]], dtype=np.float32))
                  for name, value in self.qpos.items()}
        return joints, AMOSensors(self.orientation, self.angular_velocity)


class AMOSensors:
    """Only AMO's read-only sensor protocol; no MuJoCo model/data emulation."""
    def __init__(self, orientation, angular_velocity):
        import numpy as np
        self.values = {'orientation': np.asarray(orientation, dtype=np.float32),
                       'angular-velocity': np.asarray(angular_velocity, dtype=np.float32)}

    def sensor(self, name):
        return SimpleNamespace(data=self.values[name])


class NewtonStateView:
    def __init__(self, manager, joint_names, root_prim_path='/World/g1'):
        self.manager = manager
        self.joint_names = tuple(joint_names)
        model = manager.get_model()
        by_name = {name: i for i, name in enumerate(model.joint_label)}
        q_start, qd_start = model.joint_q_start.numpy(), model.joint_qd_start.numpy()
        self.q_indices = [int(q_start[by_name['g1/' + name]]) for name in joint_names]
        self.qd_indices = [int(qd_start[by_name['g1/' + name]]) for name in joint_names]
        self.pelvis = list(model.body_label).index(root_prim_path + '/g1_29dof_wholebody_dex3/pelvis')

    def snapshot(self):
        state = self.manager.get_state_0()
        q, qd = state.joint_q.numpy(), state.joint_qd.numpy()
        orientation, angular = body_sensor_values(state.body_q.numpy()[self.pelvis],
                                                  state.body_qd.numpy()[self.pelvis])
        return StateSnapshot(dict(zip(self.joint_names, q[self.q_indices])),
                             dict(zip(self.joint_names, qd[self.qd_indices])), orientation, angular)

    def joint_qpos(self):
        import numpy as np
        return np.asarray(list(self.snapshot().qpos.values()), dtype=np.float32)
