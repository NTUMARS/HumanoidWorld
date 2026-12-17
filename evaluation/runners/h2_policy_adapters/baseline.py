"""FM-DiT / DP / ACT baseline adapter for the H2 evaluations (h2_sharpa_policy_server.py --adapter).

Checkpoint: a directory written by evaluation/baselines/train.py with the `h2_sharpa` contract (state78 =
observation.state 75 + projected gravity 3; action75 = body_target31 | hands44, absolute targets) or `h2_sharpa_planner`
(action82 = action75 + the 7-D SONIC planner command). Loaded with evaluation/baselines/runtime.BaselinePolicy (the
EMA weights, strict). Observation: the checkpoint's cameras (head, chest by default) as the raw 480x640 RGB live
frames, resized as the training cache (OpenCV INTER_AREA to the checkpoint's image size), and state78; FM-DiT / DP / ACT read no
history; FLASH and the ODE policies read past_actions / history_valid (the executed rows
before the query, as evaluation/baselines/adapters.py does for G1). Output: the checkpoint's 16 rows (physical) and their normalized form. FM-DiT
and DP draw their noise from a torch generator seeded with the request's seed; ACT decodes from the zero latent.
Runs in data/hb_models/stacks/baselines/.venv (evaluation/baselines/requirements.txt).
"""
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[3]


class Policy:
    def __init__(self, config, device):
        started = time.monotonic()
        if str(REPO / 'evaluation') not in sys.path:
            sys.path.insert(0, str(REPO / 'evaluation'))
        from baselines.runtime import BaselinePolicy
        self.policy = BaselinePolicy(config['checkpoint'], device=device, policy=config.get('policy'),
                                     robot='h2_sharpa')
        prompt = config.get('prompt')
        if prompt is not None and prompt.strip() != (self.policy.task_text or '').strip():
            raise ValueError(f'prompt {prompt!r} is not the training task {self.policy.task_text!r}')
        if self.policy.state_dim != 78 or self.policy.action_dim not in (75, 82):
            raise ValueError(f'expected state78 / action75 or 82, got {self.policy.state_dim} / '
                             f'{self.policy.action_dim}')
        self.uses_history = self.policy.name == 'flash' or bool(getattr(self.policy, 'uses_previous', False))
        # execution (evaluation/control_rate.py): control_rate (FLASH's default) also returns the
        # chunk's polynomial, which the runner evaluates at every 500 Hz physics step; frame_rate (every other model)
        # returns the 16 rows only, as before. --adapter-option execution="frame_rate" keeps a FLASH on the rows.
        self.execution = config.get('execution') or ('control_rate' if self.policy.has_polynomial else 'frame_rate')
        if self.execution not in ('frame_rate', 'control_rate'):
            raise ValueError(f'execution {self.execution!r}: frame_rate or control_rate')
        if self.execution == 'control_rate' and not self.policy.has_polynomial:
            raise ValueError(f'execution control_rate: {self.policy.name} has no polynomial chunk')
        self.info = dict(self.policy.info(), load_s=round(time.monotonic() - started, 1), execution=self.execution,
                         inputs='current frames + state78' + (' + executed-action history' if self.uses_history else ''))

    def act(self, images, state, past_actions, history_valid, seed):
        if self.uses_history:
            # a FLASH trained with first_history 'frame0': with no valid row (--first-history zeros), the
            # frame-0 row = the measured state75 in action75 order (the checkpoint's first_history_state, matched by
            # joint name as the runner's state_to_action), replicated as in training; the runner's --first-history
            # state row is that same row and passes unchanged. Zero-start checkpoints: unchanged.
            past_actions, history_valid = self.policy.start_history(state, past_actions, history_valid)
            out = self.policy.predict(images, state, seed=seed, past_actions=past_actions, history_valid=history_valid)
        else:
            out = self.policy.predict(images, state, seed=seed)
        self._log(images, state, past_actions, history_valid, seed, out)  # HB-H2-DIAGLOG-20261128
        if self.execution == 'control_rate':  # (action, raw, extra): h2_sharpa_policy_server.py passes extra on
            coeff, spec = self.policy.polynomial(out[1])
            return out[0], out[1], dict(polynomial=spec, poly_coeff=coeff)
        return out

    def _log(self, images, state, past_actions, history_valid, seed, out):
        import os
        folder = os.environ.get('HB_H2_LOG_DIR')
        if not folder:
            return
        import numpy as np
        from baselines.data import resize_frame
        os.makedirs(folder, exist_ok=True)
        self._n = getattr(self, '_n', -1) + 1
        frames = np.stack([resize_frame(np.asarray(images[c]), self.policy.image_hw) for c in self.policy.cameras])
        np.savez_compressed(os.path.join(folder, f'q_{self._n:04d}.npz'), state=np.asarray(state, np.float32),
                            past_actions=np.asarray(past_actions, np.float32), history_valid=np.asarray(history_valid, np.float32),
                            seed=np.int64(seed), action=np.asarray(out[0], np.float32), raw=np.asarray(out[1], np.float32),
                            images=frames.astype(np.uint8))
