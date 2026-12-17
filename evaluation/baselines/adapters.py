"""The G1 evaluation adapters of the baselines (evaluation/README.md#the-model-interface): `make_model('fm_dit')`
returns the `Model` class that `evaluation/policy/FMDiT/model.py` exports (likewise DP, ACT, FLASH, ODEMLP, ODEDiT).

Observation: the current ego_view and chest frames (480x640 RGB, resized as the training cache) and state44; FM-DiT,
DP and ACT read no past actions or earlier frames (one frame); FLASH and the ODE policies also read the interface's
executed rows before the query (`past_actions`, `history_valid`: the token sent and the INSPIRE opening measured at
each earlier frame): FLASH for its polynomial history, the ODE policies the last one (frame t-1) as their start.
Output: the checkpoint's whole chunk (16 rows of action76, row 0 executed at the request's frame), `execution_steps`
rows of it executed before the next query (deploy.yml `config: execution_steps`, default the whole chunk; the runners
re-query after at most 12 rows), the request's seed for the sampling noise (FM-DiT, DP).

Deployment-side fixes (B7 green diagnosis; both off unless a deploy.yml entry's `config` sets them, and
recorded in the server report, policy_server.json):
- `state_mask_span: <float>`: every state dimension whose training range (config.json stats max - min) is below the
  threshold is fed the value its normalizer maps to 0 (-offset / scale of the policy's state normalizer), whatever
  the live value. A near-constant training dimension (e.g. the B7 green left-hand DFX values, span 0.0014, scale 1406)
  otherwise turns a 0.002 sim-side offset into an out-of-range input of -2.7.
- `start_history: <json file>` (FLASH, ODE): at a query with no valid executed row (the episode's first), one valid
  history row is supplied instead of none: the file's `row76` token part with the hands measured at the query
  (state44[29:41]; FLASH's and ODE's history rows carry the measured DFX6), as a training item one frame after the
  episode start sees it. Relative paths resolve against the policy folder. Refused for a FLASH checkpoint trained
  with first_history 'frame0', which does the same by itself: at a query with no valid executed row it
  gets one valid row = its recorded start token (the median frame-0 token of its training episodes) + the measured
  DFX6 of the query, exactly the row its training used at each episode's first frame (flash.py; no config needed).

Checkpoints trained with the experimental switches (train.py `--norm range` / `--encoder act`) need no
deploy setting: the range normalization (hands by physical range, near-constant hand / gravity state dims fed their
training value, near-constant hand action dims returned as their training value, state clipped to +-5) is in the
checkpoint's normalizers and config, ACT's encoder in its config; `state_mask_span` is refused for them.

Execution (`execution: control_rate | frame_rate`; FLASH only, default control_rate): with
control_rate the reply also carries the chunk's polynomial (`polynomial`, `poly_coeff`: flash.physical_polynomial) and
the runners evaluate it at every 20 ms SONIC / INSPIRE control period (evaluation/control_rate.py) instead of sending
the 30 Hz row of the current frame; frame_rate (and every other baseline) returns the rows only, as before. Recorded
in the server report (policy_server.json `execution`).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .runtime import BaselinePolicy

WIDTH = {'sonic_dfx6': 76}
EXECUTIONS = ('frame_rate', 'control_rate')  # evaluation/control_rate.py
HANDS = slice(29, 41)  # state44: the measured left and right DFX6, the hands of an executed history row


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def make_model(policy_name: str):
    class Model:
        history_length = 1  # the current head and chest frames only
        video_frames = 0

        def __init__(self, cfg):
            self.policy = BaselinePolicy(cfg['checkpoint_path'], device=cfg.get('device', 'cuda:0'),
                                         policy=policy_name, robot='g1')
            contract = self.policy.contract
            require(cfg['action_space'] in WIDTH and contract['action_space'] == cfg['action_space']
                    and self.policy.action_dim == WIDTH[cfg['action_space']] and self.policy.state_dim == 44
                    and list(self.policy.cameras) == ['ego_view', 'chest'],
                    f"checkpoint contract {contract['name']} does not serve {cfg['action_space']}")
            extra = cfg.get('config') or {}
            if extra.get('check_task', True):
                require(cfg['task'].strip() == (self.policy.task_text or '').strip(),
                        f'task text {cfg["task"]!r} is not the training task {self.policy.task_text!r}')
            self.execution_steps = int(extra.get('execution_steps') or self.policy.horizon)
            require(1 <= self.execution_steps <= self.policy.horizon, f'execution_steps {self.execution_steps}')
            self.uses_history = self.policy.name == 'flash' or self.policy.uses_previous
            self.info = dict(self.policy.info(), execution_steps=self.execution_steps,
                             inputs='current frames + state44' + (' + executed-action history' if self.uses_history
                                                                    else ''))
            self.state_mask = None
            if extra.get('state_mask_span') is not None:
                self.state_mask = self._state_mask(float(extra['state_mask_span']))
            self.execution = extra.get('execution') or ('control_rate' if self.policy.has_polynomial else 'frame_rate')
            require(self.execution in EXECUTIONS, f'execution {self.execution!r}: one of {EXECUTIONS}')
            require(self.execution == 'frame_rate' or self.policy.has_polynomial,
                    f'execution control_rate: {self.policy.name} has no polynomial chunk')
            self.info['execution'] = self.execution
            self.start_token = None
            if extra.get('start_history'):
                self.start_token = self._start_history(extra['start_history'], Path(cfg['folder']))

        def _state_mask(self, threshold):
            # runtime.BaselinePolicy.state_mask (shared with the H2 adapter); a --norm range checkpoint refuses it (it
            # holds its near-constant dims by itself)
            try:
                dims, fill, info = self.policy.state_mask(threshold)
            except ValueError as error:
                raise RuntimeError(str(error)) from None
            self.info['state_mask'] = info
            return dims, fill

        def _start_history(self, spec, folder):
            require(self.uses_history, f'start_history: {self.policy.name} reads no executed-action history')
            require(getattr(self.policy.model, 'first_history_source', None) is None,
                    "start_history: this FLASH checkpoint was trained with first_history 'frame0' and carries its "
                    'own episode-start row (flash.py); the deployment-side start row is for zero-start checkpoints')
            path = Path(spec) if Path(spec).is_absolute() else folder/spec
            data = json.loads(path.read_text())
            row = np.asarray(data['row76'], np.float32)
            require(row.shape == (self.policy.action_dim,) and np.isfinite(row).all(),
                    f'start_history {path}: row76 has shape {row.shape}')
            self.info['start_history'] = dict(
                switch='start_history', file=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                dataset=data.get('dataset'), token_absmax=float(np.abs(row[:64]).max()),
                token=[float(x) for x in row[:64]], hands='measured DFX6 of the query (state44[29:41]), as the '
                'history rows of training and of the interface carry the measured opening; the file\'s hands unused',
                rule='a query with no valid executed row gets this one valid row (has_history True / ODE start = '
                     'this row) instead of the zero start (deployment-side exception)')
            return row[:64].copy()

        def get_action(self, obs):
            state = obs['state']
            if self.state_mask is not None:
                dims, fill = self.state_mask
                state = np.array(state, np.float32, copy=True).reshape(-1)
                state[dims] = fill
            if self.uses_history:
                past, valid = obs['past_actions'], obs['history_valid']
                if self.start_token is not None and not (np.asarray(valid, np.float32).reshape(-1) > .5).any():
                    hands = np.asarray(obs['state'], np.float32).reshape(-1)[HANDS]  # measured, never masked
                    past = np.concatenate([self.start_token, hands])[None].astype(np.float32)
                    valid = np.ones(1, np.float32)
                # a 'frame0' FLASH (flash.py): no valid row -> its frame-0 row from the measured, unmasked
                # state (the stored start token + state44[29:41]), as training; unchanged for every other checkpoint
                past, valid = self.policy.start_history(obs['state'], past, valid)
                action, raw = self.policy.predict(obs['images'], state, seed=obs['seed'],
                                                  past_actions=past, history_valid=valid)
            else:
                action, raw = self.policy.predict(obs['images'], state, seed=obs['seed'])
            out = dict(action=action, execution_steps=self.execution_steps, sampling_steps=self.policy.sampling_steps)
            if self.execution == 'control_rate':
                out['poly_coeff'], out['polynomial'] = self.policy.polynomial(raw)
            return out

    Model.__name__ = Model.__qualname__ = f'Model_{policy_name}'
    return Model
