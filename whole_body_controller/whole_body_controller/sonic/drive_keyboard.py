"""Whole-body controller desktop adapter for the unchanged SONIC keyboard controller.

Run Newton separately, then run this module. Only loopback simulation is used.
"""

import os
from pathlib import Path
import pty
import signal
import subprocess
import time
import tkinter as tk


class Drive:
    """Quantized speed ramp matching SONIC SLOW_WALK's 0.2..0.8 m/s range."""

    def __init__(self):
        self.speed = 0
        self.direction = 0
        self.last_ramp = 0.0
        self.last_turn = float("-inf")
        self.stop_retries = 0

    def stop(self):
        self.speed = 0
        self.direction = 0
        # SONIC can read the last W and R in one update, where W wins.
        # Repeat braking on subsequent UI ticks before accepting new throttle.
        self.stop_retries = 3
        return "r"

    def step(self, keys, now):
        if "space" in keys:
            return self.stop()
        if self.stop_retries:
            self.stop_retries -= 1
            return "r"
        direction = int("w" in keys) - int("s" in keys)
        # Brake to zero before reversing. No throttle from steering alone.
        target = 8 if direction and direction in (self.direction, 0) else 0
        if not self.direction and direction:
            self.direction = direction
            target = 8
        command = ""
        if now - self.last_ramp >= 0.2:
            self.last_ramp = now
            if self.speed < target:
                if self.speed == 0:
                    command += "1" + "9" * 10  # Select slow walk and clamp to 0.2.
                    self.speed = 2
                else:
                    self.speed += 1
                    command += "0"
            elif self.speed > target:
                if self.speed <= 2:
                    return self.stop()
                self.speed -= 1
                command += "9"
        if self.speed:
            if ("a" in keys) != ("d" in keys):
                command += "a" if "a" in keys else "d"
            # Direction last overrides A/D's original implicit forward command.
            command += "w" if self.direction > 0 else "s"
        elif ("a" in keys) != ("d" in keys) and now - self.last_turn >= 0.4:
            # Original Q/E change facing by +/- pi/6 without forward motion.
            # Rate-limit their discrete heading requests independently of throttle.
            self.last_turn = now
            command += "q" if "a" in keys else "e"
        return command


def main():
    from .control_panel import main as panel_main
    panel_main()


if __name__ == "__main__":
    main()
