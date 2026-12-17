"""A8DatasetReplay: the interface check of task a8 (the a18 note's step 2: the training expert trajectories through
the evaluation interface). Not a learned policy: each query returns the recorded rows of one training episode (SONIC
token 64 + commanded left/right INSPIRE openings 12, the g1_sonic_cmd contract) from the queried frame on, served by
evaluation/serve_policy.py like any policy, so the whole path (policy server, live cameras, chunk execution, history,
outputs) runs on expert data.

Episode: the one whose seed is the rollout seed (obs["seed"] // 100000), else the seed modulo the episodes; with
a8_policy_eval.py the robot starts as the dataset did (a8 records from 5 still frames), and with the
episode's own seed (meta/sim_episodes.jsonl) the microwave stands where it stood, so the rollout replays the episode.
config: dataset (an a8 LeRobot root; the untrimmed export keeps the recorded timeline), lead (rows ahead of the queried frame, default 1: the dataset's row
k is what SONIC executed up to frame k, a8_policy_eval.py --replay-lead), chunk (rows per reply, default 16).
"""
import json
from pathlib import Path

import numpy as np


class Model:
    def __init__(self, cfg):
        import pyarrow.parquet as pq
        conf = dict(cfg.get('config') or {})
        self.root = Path(conf.get('dataset') or cfg['checkpoint_path'])
        self.lead, self.chunk = int(conf.get('lead', 1)), int(conf.get('chunk', 16))
        self.episodes = [json.loads(line) for line in (self.root/'meta/sim_episodes.jsonl').open()]
        self.by_seed = {int(e['seed']): int(e['episode_index']) for e in self.episodes}
        self._pq, self.rows, self.episode = pq, None, None
        self.info = dict(dataset=str(self.root), lead=self.lead, chunk=self.chunk)

    def _load(self, seed):
        episode = self.by_seed.get(seed, seed % len(self.episodes))
        table = self._pq.read_table(self.root/f'data/chunk-000/episode_{episode:06d}.parquet',
                                    columns=['action.motion_token', 'teleop.inspire_left_hand_cmd',
                                             'teleop.inspire_right_hand_cmd'])
        cols = [np.asarray(table[c].to_pylist(), np.float32) for c in table.column_names]
        self.rows, self.episode = np.concatenate(cols, axis=1), episode
        self.info.update(episode=episode, episode_seed=int(self.episodes[episode]['seed']), rows=len(self.rows))

    def get_action(self, obs):
        if self.rows is None:
            self._load(int(obs['seed']) // 100000)
        start = int(obs['frame']) + self.lead
        idx = np.clip(np.arange(start, start + self.chunk), 0, len(self.rows) - 1)
        return self.rows[idx]
