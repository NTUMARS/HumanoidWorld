"""A7's recorded magnetic capture, scoped to construction of its scene."""
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import warp as wp

from humanoid_newton.engine import joint_behaviors


@wp.kernel
def _cancel_outer_damping(q: wp.array(dtype=wp.float32), qd: wp.array(dtype=wp.float32),
                          qi: wp.array(dtype=wp.int32), qdi: wp.array(dtype=wp.int32),
                          child: wp.array(dtype=wp.int32), parent: wp.array(dtype=wp.int32),
                          axis: wp.array(dtype=wp.vec3), params: wp.array2d(dtype=wp.float32),
                          enabled: wp.array(dtype=wp.int32), body_f: wp.array(dtype=wp.spatial_vector)):
    i = wp.tid()
    if enabled[i] != 0 and wp.abs(q[qi[i]] - params[i, 0]) >= params[i, 2]:
        correction = params[i, 6] * qd[qdi[i]]
        if wp.abs(q[qi[i]] - params[i, 0]) > params[i, 7]:
            correction = correction - params[i, 3] * (params[i, 1] - q[qi[i]])
        couple = correction * axis[i]
        wp.atomic_add(body_f, child[i], wp.spatial_vector(wp.vec3(0.), couple))
        if parent[i] >= 0:
            wp.atomic_add(body_f, parent[i], wp.spatial_vector(wp.vec3(0.), -couple))


class A7JointBehaviors(joint_behaviors.JointBehaviors):
    """Cancel main's magnetic damping outside the recorded capture region."""

    def __init__(self, model, specs, solver=None, dt=None):
        magnetic = [s for s in specs if s['kind'] == 'magnetic_door']
        for spec in magnetic:
            if spec.get('capture_only') and spec.get('hold_open_fraction') != 0:
                raise ValueError('A7 capture-only requires no hold-open force')
        self._capture_mask = wp.array(np.asarray([int(s.get('capture_only', False)) for s in magnetic],
                                                  dtype=np.int32), dtype=wp.int32, device=model.device)
        super().__init__(model, specs, solver, dt=dt)

    def apply(self, state):
        super().apply(state)
        if self.count:
            wp.launch(_cancel_outer_damping, dim=self.count, device=self.params.device,
                      inputs=[state.joint_q, state.joint_qd, *self.indices, self.axis, self.params,
                              self._capture_mask], outputs=[state.body_f])


@contextmanager
def a7_capture_runtime():
    # The manager imports this symbol while the A7 scene is built. No other scene is patched.
    with patch.object(joint_behaviors, 'JointBehaviors', A7JointBehaviors):
        yield
