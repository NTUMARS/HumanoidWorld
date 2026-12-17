"""Diagnostic adapter: published expert commands through the ordinary policy wire.

This is explicitly expert replay, never a learned-policy evaluation result.
"""
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq


class Model:
    history_length = 1
    video_frames = 0

    def __init__(self, cfg):
        root = Path(cfg['checkpoint_path'])
        ep = int(cfg['config']['episode'])
        columns = ['action.motion_token', 'teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd']
        table = pq.read_table(root/f'data/chunk-{ep//1000:03d}/episode_{ep:06d}.parquet', columns=columns).to_pydict()
        self.actions = np.concatenate([np.asarray(table[c], np.float32) for c in columns], axis=1)
        self.info = dict(expert_replay=True, episode=ep, action_rows=len(self.actions), execution_steps=16,
                         uses_images=False, uses_state=False, action_contract='g1_sonic_cmd')

    def get_action(self, obs):
        start = int(obs['frame'])
        index = np.minimum(np.arange(start,start+16), len(self.actions)-1)
        return dict(action=self.actions[index], execution_steps=16)
