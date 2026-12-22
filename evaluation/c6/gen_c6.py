"""C6 c6 (fetch the tea bottle from the bathroom through the ajar door, put it on the dining table; scene
kosmo_home_crossroom_001): the evaluation job file, plain 50 only (C6 is evaluated on plain; main has
the task and the expert data but no policy runner, so it runs on the shared task runner like B17 / A5 / A29).

    python evaluation/c6/gen_c6.py   # task_configs/base.json, jobs/plain_350.json

The protocol and the shared builders are in evaluation/task_dr/suite_gen.py. Deterministic. The base seeds
2026120901..50 are disjoint from the expert dataset's (data/c6-bathroom-door-fetch of ntumars/HumanoidWorld: seeds
under 3000, main debug/tasks/c6/approved_expert_trajectories.md). Success is the task's own checker (door open >= 30
deg, the bottle upright on the dining table's top, released, robot standing); the episode limit is the task's 160 s.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO/'src'), str(REPO/'evaluation/task_dr')]
from humanoid_newton.env.registry import load_task_config  # noqa: E402
from suite_gen import Suite  # noqa: E402

BASE = load_task_config('c6')
# plain only: no display-only distractor regions or floor overlay are needed
SUITE = Suite(HERE, BASE, 2026120900, regions={}, big_region=None, small_region=None, floor=None)

if __name__ == '__main__':
    SUITE.build_plain()
    print('wrote plain')
