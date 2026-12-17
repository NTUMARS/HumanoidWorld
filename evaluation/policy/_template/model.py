"""Template adapter: copy this folder to evaluation/policy/<YourPolicy>/, fill in the two methods, and register your
checkpoints in deploy.yml. The contract is in evaluation/README.md#the-model-interface; a complete example is
evaluation/policy/ACT/model.py.
"""
import numpy as np


class Model:
    # Optional: what the simulation sends besides the current images (evaluation/README.md#observations).
    video_frames = 0    # > 0: also the last N head and chest frames at 30 Hz, t-N+1..t
    history_length = 1  # 2: also the head and chest frames 15 frames (0.5 s) before t

    def __init__(self, cfg):
        """Load the model once. cfg: deploy.yml plus checkpoint_name, checkpoint_path, task (the instruction),
        device ("cuda:0") and work_dir (this run's directory, for scratch files)."""
        self.info = dict()  # optional: fields copied into the run's result.json (e.g. checkpoint_step)
        raise NotImplementedError('load your checkpoint from cfg["checkpoint_path"]')

    def reset(self):
        """Optional: called when a rollout starts (each rollout is one client connection), before its first
        get_action. Clear any per-episode state here (observation history, recurrent state, a cached chunk)."""

    def get_action(self, obs):
        """One action chunk, (T, 76) for sonic_dfx6 or (T, 78) for sonic_hand7, T <= 40, in physical units: row 0 is
        executed at frame obs["frame"]. The runner queries again after 12 rows (0.4 s), as the real robot client.
        Return the array, or a dict with "action" and optional "execution_steps" (rows to execute before the next
        query), "sampling_steps" and "router" (per-column weights, logged)."""
        raise NotImplementedError
