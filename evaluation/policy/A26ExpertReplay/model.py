"""Recorded expert commands through exactly the common socket action interface."""
from pathlib import Path
import numpy as np


class Model:
    def __init__(self,cfg):
        self.rows=np.load(cfg['checkpoint_path'])
        assert self.rows.ndim==2 and self.rows.shape[1]==78 and np.isfinite(self.rows).all()
        self.info=dict(model='recorded_expert_diagnostic',action_dim=78,state_dim=44,action_chunk=16,
            source=str(Path(cfg['checkpoint_path']).resolve()),rows=len(self.rows),frame_fps=50,
            learned_policy=False)
    def get_action(self,obs):
        start=int(obs['frame']);indices=np.minimum(np.arange(start,start+16),len(self.rows)-1)
        return dict(action=self.rows[indices].astype(np.float32),execution_steps=16,sampling_steps=1)
