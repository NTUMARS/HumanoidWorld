"""A26 ACT adapter for the repository's common policy socket interface."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from baselines.runtime import BaselinePolicy


class Model:
    def __init__(self, cfg):
        self.policy = BaselinePolicy(cfg['checkpoint_path'], device=cfg.get('device','cuda:0'), policy='act', robot='g1')
        assert self.policy.contract['name'] == 'a26_g1_hybrid78_v1'
        assert self.policy.config['dataset']['fps'] == 50
        self.info = dict(self.policy.info(), frame_fps=50, action_space='a26_g1_hybrid78_v1')

    def get_action(self, obs):
        action, raw = self.policy.predict(obs['images'], obs['state'], seed=obs['seed'])
        assert action.shape == (16,78) and np.isfinite(action).all()
        return dict(action=action, execution_steps=16, sampling_steps=1)
