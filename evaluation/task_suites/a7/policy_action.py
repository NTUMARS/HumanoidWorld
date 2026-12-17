"""Action dispatch shared by B4 expert collection, export replay and policy evaluation.

The caller owns the environment reset, observation sampling and physics clock.
Only the 76 values supplied by the action source reach the robot interface.
"""
from __future__ import annotations

import numpy as np


FPS = 30
TOKEN_SIZE = 64
ACTION_SIZE = 76
REPLAN_FRAMES = 12


class PolicyActionPlayer:
    def __init__(self, robot, send_token, submit_before_control_tick, *, journal=None):
        self.robot = robot
        self.send_token = send_token
        self.submit = submit_before_control_tick
        self.journal = journal
        self.actions = None
        self.first_frame = None
        self.first_time = None
        self.last_frame = None

    def start_chunk(self, frame, time_s, rows, measured_hands):
        rows = np.array(rows, dtype=np.float32, copy=True)
        measured_hands = np.asarray(measured_hands, dtype=np.float32)
        if rows.ndim != 2 or rows.shape[1] != ACTION_SIZE or len(rows) == 0:
            raise ValueError(f"Expected action rows of shape (n, {ACTION_SIZE}), got {rows.shape}")
        if measured_hands.shape != (12,) or not np.isfinite(measured_hands).all():
            raise ValueError("Expected twelve finite measured INSPIRE states")
        if not np.isfinite(rows).all():
            raise ValueError("Nonfinite action")
        if self.last_frame is not None and frame <= self.last_frame:
            raise ValueError("New chunk must start at an unconsumed observation frame")
        self.actions = rows[:REPLAN_FRAMES].copy()
        self.first_frame = frame
        self.first_time = time_s
        self.hand_knots = np.clip(np.vstack((measured_hands, self.actions[:, TOKEN_SIZE:])), 0, 1)
        return self.actions.copy()

    @property
    def next_query_frame(self):
        return 0 if self.actions is None else self.first_frame + len(self.actions)

    def execute(self, frame, time_s, control_id):
        if self.actions is None or not self.first_frame <= frame < self.next_query_frame:
            raise ValueError("No action for this observation frame")
        expected = 0 if self.last_frame is None else self.last_frame + 1
        if frame != self.last_frame and frame != expected:
            raise ValueError(f"Expected next action frame {expected}, got {frame}")
        row = self.actions[frame - self.first_frame]
        token = row[:TOKEN_SIZE]
        if frame != self.last_frame:
            self.submit(self.robot, control_id, token, self.send_token)
            if self.journal is not None:
                self.journal.append(frame, row)
            self.last_frame = frame
        phase = np.clip((time_s - self.first_time) * FPS, 0, len(self.hand_knots) - 1)
        lower = int(phase)
        upper = min(lower + 1, len(self.hand_knots) - 1)
        fraction = phase - lower
        hand = (1. - fraction) * self.hand_knots[lower] + fraction * self.hand_knots[upper]
        self.robot.set_hands(left=hand[:6], right=hand[6:])
        return token.copy(), hand
