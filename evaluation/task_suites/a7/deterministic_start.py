"""Opt-in GPU solver and snapshot variants for a headless A7 control replay."""
from contextlib import contextmanager
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np


@contextmanager
def deterministic_scene_setup(enabled):
    if not enabled:
        yield
        return

    from isaaclab_newton import physics

    original = physics.NewtonCfg

    def build_cfg(*args, **settings):
        # The backend chooses RUN_TO_RUN mode and disables its internal sensor
        # kernels. Robot proprioception is read directly from rigid-body state.
        return original(*args, **settings, deterministic=True)

    with patch.object(physics, 'NewtonCfg', new=build_cfg):
        if os.getenv('A7_DETERMINISTIC_DENSE') != '1':
            yield
            return

        from humanoid_newton.engine.manager import SimpleNewtonMJWarpManager
        from newton.solvers import SolverMuJoCo

        def create_solver(cls, model, solver_cfg):
            if cls._home_soft_volumes or cls._home_soft_props:
                raise ValueError('Dense A7 probe expects a rigid scene')
            kwargs = cls._filter_solver_kwargs(SolverMuJoCo, solver_cfg)
            kwargs.pop('ls_parallel', None)
            return SolverMuJoCo(model, **(kwargs | {'jacobian': 'dense'}))

        # This substitution is only active while building the optional probe scene.
        with patch.object(SimpleNewtonMJWarpManager, '_create_solver', new=classmethod(create_solver)):
            yield


SENSOR_FIELDS = ('actuator_force', 'xquat', 'xmat', 'xpos', 'subtree_com', 'cvel')


def transfer_observation_buffers(output, solver, restore_from):
    data = solver.mjw_data
    if restore_from is not None:
        with np.load(Path(restore_from)/'initial_observation_buffers.npz', allow_pickle=False) as buffers:
            if set(buffers.files) != set(SENSOR_FIELDS):
                raise ValueError('The saved observation buffers do not match the simulator')
            for field in SENSOR_FIELDS:
                getattr(data, field).assign(buffers[field])
    np.savez_compressed(Path(output)/'initial_observation_buffers.npz',
                        **{field:getattr(data, field).numpy() for field in SENSOR_FIELDS})
