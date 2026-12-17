"""Benchmark v2 tasks: one module per task, ``humanoid_newton.tasks.<id>`` defining ``class <id>(TaskEnv)`` with its
configuration in ``configs/tasks/<id>.yaml`` (RoboDojo rule: id == file stem == module == class; see
``env/registry.py``). ``walk_to_target`` is the example and template task.
"""
