"""A7 V4 policy query contract for the main resident inference client.

The environment owns reset, stepping, action playback and termination. This
adapter introduces no scripted arm/leg actions or trajectory compensation.
"""
from __future__ import annotations
import time
import numpy as np
from .rgb_sensor_condition import RGBSensorCondition
from ..action_history import build_action_history

ACTION_WIDTH = 76
ACTION_ROWS = 40


class PolicyControl:
    def __init__(self, policy, camera, scene_seed, condition='normal', *, inference_seed):
        self.policy, self.camera = policy, camera
        self.sensor = RGBSensorCondition(condition, scene_seed)
        self.inference_seed = inference_seed
        self.queries = []
        self.executed_tokens = {}
        self.measured_hands = {}

    def record_measurement(self, frame, hands):
        self.measured_hands[frame] = np.asarray([*hands['left'], *hands['right']], dtype=np.float32)

    def record_execution(self, frame, token):
        self.executed_tokens[frame] = np.asarray(token, dtype=np.float32).copy()

    def __call__(self, obs, size):
        index = int(obs['frame_index'])
        if size < 1 or size > 16:
            raise ValueError('requested action length must be between 1 and 16')
        render_started = time.monotonic()
        views = self.camera.render(dict(index=index, body_q=obs['body_q']))
        render_s = time.monotonic() - render_started
        views = dict(ego_view=self.sensor.apply('head', views['ego_view']),
                     chest=self.sensor.apply('chest', views['chest']))
        past, valid = build_action_history(index, self.executed_tokens, self.measured_hands,
                                           ACTION_ROWS, ACTION_WIDTH)
        count = int(valid.sum())
        if count != min(index, ACTION_ROWS):
            raise RuntimeError(f'Executed action history is incomplete at A7 frame {index}: {count} rows')
        rpc_started = time.monotonic()
        metadata, response = self.policy.predict(
            frame=index, history_frame=index, current=views, history=views,
            state=obs['policy_state44'], past_actions=past,
            history_valid=valid, seed=self.inference_seed)
        rpc_s = time.monotonic() - rpc_started
        rows = np.asarray(response['action'], dtype=np.float32)
        horizon = int(metadata['execution_steps'])
        if rows.shape != (ACTION_ROWS, ACTION_WIDTH) or not 1 <= horizon <= ACTION_ROWS or not np.isfinite(rows[:horizon]).all():
            raise ValueError(f'invalid action shape {rows.shape} or horizon {horizon}')
        used = min(size, horizon)
        self.queries.append(dict(frame=index, requested_seed=self.inference_seed, rows=used, horizon=horizon,
                                 valid_history=count, render_s=render_s,
                                 rpc_s=rpc_s, head_s=metadata['head_s']))
        return rows[:used]


def terminal_success(terminal_door_deg):
    """Historical V4 A7 metric: target right door's terminal absolute angle < 2 degrees."""
    value = float(terminal_door_deg)
    if not np.isfinite(value) or value < 0:
        raise ValueError('terminal door angle must be a finite, absolute angle')
    return value < 2.0
