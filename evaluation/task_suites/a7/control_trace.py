"""Compare acknowledged body commands and hand actuator targets at 50 Hz."""
import json
from itertools import zip_longest

import numpy as np


CONTROL_TRACE_FILE = "task_controls.jsonl"
TIMING = ("frame_index", "relative_physics_step", "control_step", "low_command_tick_ms")
TARGETS = ("input_token", "sonic_token", "motor_targets", "hand_targets", "hand_drive_targets_rad")


def compare_control_traces(current, reference):
    """Report the first differing control period and maximum target errors."""
    max_errors = dict.fromkeys(TARGETS, 0.0)
    first_difference = None
    current_ticks = reference_ticks = 0
    with current.open(encoding="utf-8") as actual, reference.open(encoding="utf-8") as expected:
        for index, (a_line, b_line) in enumerate(zip_longest(actual, expected)):
            current_ticks += a_line is not None
            reference_ticks += b_line is not None
            if a_line is None or b_line is None:
                if first_difference is None:
                    first_difference = dict(tick_index=index, fields=["missing_tick"])
                continue
            a, b = json.loads(a_line), json.loads(b_line)
            different = [name for name in TIMING if a[name] != b[name]]
            if a["motor_fields"] != b["motor_fields"]:
                raise ValueError(f"Incompatible motor field order at tick {index}")
            for name in TARGETS:
                x, y = a[name], b[name]
                if name in ("hand_targets", "hand_drive_targets_rad"):
                    x, y = [x["left"], x["right"]], [y["left"], y["right"]]
                x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
                if x.shape != y.shape or not np.isfinite(x).all() or not np.isfinite(y).all():
                    raise ValueError(f"Incompatible or nonfinite {name} at tick {index}")
                error = float(np.max(np.abs(x - y), initial=0.0))
                max_errors[name] = max(max_errors[name], error)
                if error:
                    different.append(name)
            if different and first_difference is None:
                first_difference = dict(tick_index=index, fields=different,
                                        current_relative_step=a["relative_physics_step"],
                                        reference_relative_step=b["relative_physics_step"])
    return dict(current_ticks=current_ticks, reference_ticks=reference_ticks,
                exact_match=current_ticks > 0 and first_difference is None,
                first_difference=first_difference, overlapping_ticks_max_abs_errors=max_errors)
