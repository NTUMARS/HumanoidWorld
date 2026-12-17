"""Benchmark v2 task backbone (RoboDojo-style ``env/``): TaskEnv with its scene, robot, reward and seed managers.

Importing this package starts no simulator; GPU modules load in ``TaskEnv.setup()``.

The older SIMPLE gym environment lives in ``simple_env.py``; ``humanoid_newton.env.SimpleNewtonEnv`` (and the gym
entry point ``humanoid_newton.env:SimpleNewtonEnv``) load it lazily, so importing this package needs no gymnasium.
"""
from .task_env import EpisodeTimeout, ExpertFailure, TaskEnv, frame_physics_step

__all__ = ['EpisodeTimeout', 'ExpertFailure', 'TaskEnv', 'frame_physics_step']


def __getattr__(name):
    if name == 'SimpleNewtonEnv':
        from .simple_env import SimpleNewtonEnv
        return SimpleNewtonEnv
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
