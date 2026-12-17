"""Data collection of benchmark v2 (RoboTwin-style): seed search, per-episode evidence, QA gates, LeRobot export.

- ``loop``: ``run(task_id, config_name, ...)`` tries seeds in order until N episodes are accepted (``seed.txt``,
  resume), one TaskEnv per process, headless physics.
- ``recorder``: per-episode frames.jsonl / states.jsonl / metadata.json / result.json from ``TaskEnv.on_frame``.
- ``qa``: acceptance gates (task success, props unmoved, robot standing, complete recording) and pending manual checks.
- ``lerobot_export``: LeRobot v2.1 writer in the real G1 + INSPIRE schema (pyarrow + PyAV, imported lazily).
- ``cli``: ``main(command, argv)`` for ``hb collect | render | export | summarize``.
- ``rollouts``: one row per finished ``hb smoke`` or ``hb collect`` in ``evaluation/runners/task_data/<task>/rollouts.md``.

Submodules are imported on use; importing this package loads no simulator, pyarrow or PyAV.
"""
