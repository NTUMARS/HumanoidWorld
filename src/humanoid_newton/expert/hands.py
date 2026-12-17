"""INSPIRE hand primitives: open and verify on the measured hand."""
import numpy as np

from humanoid_newton.env.robot import CONTROL_STEPS, HAND_OPEN, inspire_to_sim
from humanoid_newton.env.task_env import ExpertFailure

# An open hand: every joint within this of its open angle (0 rad), measured.
OPEN_TOLERANCE_RAD = .1


def hands_open(env, sides=('left', 'right'), *, timeout_s=1.5, thumb_opposed=False) -> float:
    """Open the given hands (INSPIRE 1.0: fingers open, thumb unrotated) and verify on the measured joints.

    ``thumb_opposed=True`` rotates the open thumb to opposition and verifies that pose.
    The default keeps empty-hand walking unchanged. The body keeps its held command. Returns the largest remaining joint angle (rad) once every joint of each hand is
    within OPEN_TOLERANCE_RAD of open; raises ExpertFailure if that does not happen within ``timeout_s`` (the real hand
    takes up to ~0.85 s: 0.11 s dead time, then fingers 2.4 /s and thumb 1.36 /s).
    """
    robot = env.robot
    sides = tuple(sides)
    if not sides or set(sides) - {'left', 'right'}:
        raise ValueError(f'sides must name left and/or right: {sides}')
    from .hand_frames import OPEN_THUMB_OPPOSED
    command = OPEN_THUMB_OPPOSED if thumb_opposed else HAND_OPEN
    goal = inspire_to_sim(command)
    robot.set_hands(**{side: command for side in sides})
    periods = max(1, int(round(timeout_s/(CONTROL_STEPS*env.scene.dt_s))))
    worst = np.inf
    for _ in range(periods):
        env.control_period(1)
        q = robot.hand_q_rad()
        worst = max(float(np.abs(q[side]-goal).max()) for side in sides)
        if worst <= OPEN_TOLERANCE_RAD:
            return worst
    raise ExpertFailure(f'hands {"+".join(sides)} not open after {timeout_s} s: a joint is {worst:.3f} rad from open')
