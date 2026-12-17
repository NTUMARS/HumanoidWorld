"""pi0.5 (openpi, PyTorch weights) adapter for the H2 pour-water evaluation (h2_sharpa_policy_server.py --adapter).

Checkpoint: hf://humanoid-benchmark/pi05 a18-pour-water/epoch-020 (protocol.json there). Loaded exactly as its
protocol says: register the HB configs by importing code/hb_pi05/hb_g1_config.py, then
openpi.policies.policy_config.create_trained_policy(get_config('pi05_hb_h2_a18'), <folder>) with the folder's
assets/h2_a18/norm_stats.json (quantile normalization). Inputs as HBInputs: observation/head and observation/chest
raw 480x640 RGB (openpi's ResizeImages(224, 224) = the training frames' resize_with_pad), observation/state = the
78-D state75 + projected gravity, and the training prompt; sample_actions runs eagerly (no torch.compile: no C
compiler on this host). pi0.5 has no action or image history. Output: 16 rows of the 76-D model action, HBOutputs drops the zero pad dim -> (16, 75) body_target31 | hands44, physical units.
Sampling noise is drawn from the request seed. Runs in data/hb_models/stacks/openpi/.venv (transformers patched
with openpi's transformers_replace).
"""
import os
import sys
import time

import numpy as np


class Policy:
    def __init__(self, config, device):
        started = time.monotonic()
        os.environ.setdefault('JAX_PLATFORMS', 'cpu')  # jax only runs the input/output transforms
        for path in (config['code'], config['aug']):
            if path not in sys.path:
                sys.path.insert(0, path)
        import torch
        import hb_g1_config  # noqa: F401 - registers pi05_hb_* in openpi's config table
        from openpi.policies import policy_config
        from openpi.training import config as openpi_config
        self.torch = torch
        self.prompt = config['prompt']
        import dataclasses
        train_config = openpi_config.get_config(config['config_name'])
        # torch.compile (default max-autotune) needs a C compiler for triton, which this host lacks: run eagerly.
        train_config = dataclasses.replace(
            train_config, model=dataclasses.replace(train_config.model, pytorch_compile_mode=None))
        self.horizon = train_config.model.action_horizon
        self.model_dim = train_config.model.action_dim
        self.policy = policy_config.create_trained_policy(train_config, config['checkpoint'], pytorch_device=device)
        self.info = dict(model='pi0.5 (openpi PyTorch)', checkpoint=config['checkpoint'],
                         openpi_config=config['config_name'], action_horizon=self.horizon,
                         model_action_dim=self.model_dim, max_token_len=train_config.model.max_token_len,
                         load_s=round(time.monotonic() - started, 1))

    def act(self, images, state, past_actions, history_valid, seed):  # noqa: ARG002 - no history input
        noise = np.random.default_rng(int(seed) % (2 ** 63)).standard_normal(
            (self.horizon, self.model_dim)).astype(np.float32)
        obs = {'observation/head': np.ascontiguousarray(images['head'], np.uint8),
               'observation/chest': np.ascontiguousarray(images['chest'], np.uint8),
               'observation/state': np.asarray(state, np.float32), 'prompt': self.prompt}
        with self.torch.inference_mode():
            out = self.policy.infer(obs, noise=noise)
        action = np.asarray(out['actions'], np.float32)
        if action.shape != (self.horizon, 75):
            raise ValueError(f'pi0.5 returned {action.shape}, expected ({self.horizon}, 75)')
        return action, action
