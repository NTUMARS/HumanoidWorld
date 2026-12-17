"""Queue placeholder for the H2 + Sharpa checkpoints of an evaluation/baselines policy (MLP).

evaluation/eval_queue.py starts one shared server per policy before its rollouts; an H2 rollout
(evaluation/runners/queue_h2_rollout.py) does not use it: the H2 runner serves the checkpoint itself through
evaluation/runners/h2_sharpa_policy_server.py and h2_policy_adapters/baseline.py. This model only checks that the registered
checkpoint is an h2_sharpa one (state78 / action75, head + chest) of the deploy entry's h2_model, trained on the task
text the queue passes, and loads nothing (no GPU). get_action refuses.
"""
import json
from pathlib import Path


class Model:
    history_length = 1
    video_frames = 0

    def __init__(self, cfg):
        c = json.loads((Path(cfg['checkpoint_path']) / 'config.json').read_text())
        k = c['contract']
        if (k.get('robot') != 'h2_sharpa' or k.get('state_dim') != 78 or k.get('action_dim') != 75
                or list(k.get('cameras', [])) != ['head', 'chest']):
            raise RuntimeError(f"{cfg['checkpoint_path']}: contract {k.get('name')} is not h2_sharpa state78/action75 head+chest")
        if c['policy']['policy'] != cfg.get('h2_model'):
            raise RuntimeError(f"{cfg['checkpoint_path']}: a {c['policy']['policy']} checkpoint, deploy says {cfg.get('h2_model')}")
        if (cfg.get('task') or '').strip() != (c.get('task_text') or '').strip():
            raise RuntimeError(f"task text {cfg.get('task')!r} is not the training task {c.get('task_text')!r}")
        self.info = dict(h2_placeholder=True, step=c.get('step'), h2_task=cfg.get('h2_task'),
                         note='queue placeholder; the H2 rollout serves this checkpoint itself')

    def get_action(self, obs):  # noqa: ARG002
        raise RuntimeError('H2 rollouts do not use the shared queue server (evaluation/runners/queue_h2_rollout.py)')
