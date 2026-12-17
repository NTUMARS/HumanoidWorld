"""Build the policy's measured-hand and executed-token history window."""
import numpy as np


def build_action_history(index, commands, measured, length=40, width=76):
    if length < 1 or width != 76:
        raise ValueError("Action history requires a positive window and 76 action columns")
    past = np.zeros((length, width), np.float32)
    valid = np.zeros(length, np.float32)
    for row, frame in enumerate(range(index - length, index)):
        if frame in commands:
            if frame not in measured:
                raise ValueError(f"Missing measured hands for executed frame {frame}")
            token = np.asarray(commands[frame], dtype=np.float32)
            hands = np.asarray(measured[frame], dtype=np.float32)
            if token.shape != (64,) or hands.shape != (12,) or not np.isfinite(token).all() or not np.isfinite(hands).all():
                raise ValueError(f"Invalid action history at frame {frame}")
            past[row, :64], past[row, 64:], valid[row] = token, hands, 1.
    return past, valid