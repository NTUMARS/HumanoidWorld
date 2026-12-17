"""DatasetReplay: an expert dataset served through the policy interface, the check of a task's evaluation interface
(replay the expert trajectories through the test interface before a model). Not a model.

For a G1 LeRobot v2.1 expert dataset whose `meta/sim_episodes.jsonl` records each episode's seed: the runner's request
carries the sampling seed `seed * 100000 + frame` (evaluation/README.md#observations), so the episode is the one
recorded with `seed` and the chunk is its rows `frame .. frame + rows - 1` (the last row repeated past the end):
`action.motion_token` and the hand command (`config: hands: cmd`, teleop.inspire_*_hand_cmd, the g1_sonic_cmd action;
`measured`: observation.inspire_*_hand_state, the g1_sonic_dfx6 action). Run the runner with the episode's own seed
(e.g. `a1_policy_eval.py --policy DatasetReplay/a1_untrimmed --seed <the episode's seed>`): the task's reset places the
same start, and the replay drives the robot open loop through exactly the path a policy's actions take (server,
wire, chunk execution, hand commands, live cameras, stage events, success).

Per query, `<work_dir>/replay_check.jsonl` gets the live state44 against the dataset's state44 at that frame (body
29 from observation.state[0:29], measured DFX6, projected gravity: the contracts' state, evaluation/baselines/data.py):
the largest body-joint, hand and gravity differences. Use the untrimmed export: the stall-trimmed release skips frames.
"""
import json
from pathlib import Path

import numpy as np


def _columns(path, names):
    import pyarrow.parquet as pq
    t = pq.read_table(path, columns=list(names))
    out = {}
    for n in names:
        col = t[n].combine_chunks()
        out[n] = (col.flatten().to_numpy().reshape(t.num_rows, col.type.list_size).astype(np.float32)
                  if hasattr(col.type, 'list_size') else col.to_numpy())
    return out


class Model:
    video_frames = 0
    history_length = 1

    def __init__(self, cfg):
        self.root = Path(cfg['checkpoint_path'])
        conf = cfg.get('config') or {}
        self.rows = int(conf.get('rows', 16))
        self.hands = conf.get('hands', 'cmd')
        if self.hands not in ('cmd', 'measured'):
            raise ValueError(f"DatasetReplay: config hands must be cmd or measured, got {self.hands!r}")
        info = json.loads((self.root/'meta/info.json').read_text())
        self.chunk_size = int(info['chunks_size'])
        self.seeds = {}
        for line in (self.root/'meta/sim_episodes.jsonl').open():
            e = json.loads(line)
            self.seeds[int(e['seed'])] = int(e['episode_index'])
        self.episodes = {}
        work = Path(cfg.get('work_dir') or '.')
        self.check = (work/'replay_check.jsonl').open('a')
        self.info = dict(dataset=str(self.root), hands=self.hands, rows=self.rows, episodes=len(self.seeds),
                         trimmed='stall_trim_3factor' in (info.get('script_config') or {}))

    def _episode(self, ep):
        if ep not in self.episodes:
            chunk = ep//self.chunk_size
            hand = (('teleop.inspire_left_hand_cmd', 'teleop.inspire_right_hand_cmd') if self.hands == 'cmd' else
                    ('observation.inspire_left_hand_state', 'observation.inspire_right_hand_state'))
            names = ['action.motion_token', *hand, 'observation.state', 'observation.inspire_left_hand_state',
                     'observation.inspire_right_hand_state', 'observation.projected_gravity']
            c = _columns(self.root/f'data/chunk-{chunk:03d}/episode_{ep:06d}.parquet', names)
            action = np.c_[c['action.motion_token'], c[hand[0]], c[hand[1]]].astype(np.float32)
            state = np.c_[c['observation.state'][:, :29], c['observation.inspire_left_hand_state'],
                          c['observation.inspire_right_hand_state'], c['observation.projected_gravity']]
            self.episodes[ep] = (action, state.astype(np.float32))
        return self.episodes[ep]

    def get_action(self, obs):
        seed, frame = int(obs['seed'])//100000, int(obs['frame'])
        if seed not in self.seeds:
            raise KeyError(f'DatasetReplay: no episode of {self.root} was recorded with seed {seed}')
        ep = self.seeds[seed]
        action, state = self._episode(ep)
        idx = np.minimum(np.arange(frame, frame + self.rows), len(action) - 1)
        live = np.asarray(obs['state'], np.float32)
        ref = state[min(frame, len(state) - 1)]
        diff = np.abs(live - ref)
        self.check.write(json.dumps(dict(seed=seed, episode=ep, frame=frame, past_end=bool(frame >= len(action)),
                                         body_max_rad=round(float(diff[:29].max()), 4),
                                         hands_max=round(float(diff[29:41].max()), 4),
                                         gravity_max=round(float(diff[41:44].max()), 4))) + '\n')
        self.check.flush()
        return action[idx]
