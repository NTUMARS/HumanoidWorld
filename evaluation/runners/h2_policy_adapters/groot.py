"""GR00T N1.7 adapter for the H2 pour-water evaluation (h2_sharpa_policy_server.py --adapter).

Checkpoint: hf://humanoid-benchmark/groot a18-pour-water/epoch-020 (full model incl. the frozen Cosmos-Reason2-2B
backbone; protocol.json there); also a17-unscrew-bottle/epoch-020, the 3-camera re-trains a17-unscrew-bottle/b256/
step-004000 and a14-unscrew-bulb/step-004000 (video head / chest / wrist, the folder's own code/hb_groot/
h2w3_body31_hand44_h16.py). Loaded with NVIDIA Isaac-GR00T's own Gr00tPolicy(embodiment 'new_embodiment', the
folder), whose processor carries the a18 modality config (code/hb_groot/h2_body31_hand44_h16.py) and statistics.json.
The backbone class and the Qwen3-VL processor are built from nvidia/Cosmos-Reason2-2B (gated; revision 9ce19a1 in
the HF hub cache, read offline). Observation: video head / chest (1 frame, raw 480x640 RGB; GR00T's eval transform
resizes), state groups sliced from state78 by the checkpoint's dataset_meta/modality.json, the training task text.
Output: body_target31 | left_hand_target22 | right_hand_target22 = (16, 75) physical, absolute targets. Noise comes
from torch's global generator, seeded per request. Runs in data/hb_models/stacks/Isaac-GR00T/.venv.
"""
import json
from pathlib import Path
import sys
import time

import numpy as np

ACTION_KEYS = ('body_target', 'left_hand_target', 'right_hand_target')
# a14 v2 (guide, hf a14-unscrew-bulb/v2-b512): the same three plus the 7-D SONIC planner command
# (code/hb_groot/h2_body31_hand44_planner7_h16.py) -> chunks of 82 = body31 | hands44 | planner7.
ACTION_KEYS_V2 = ACTION_KEYS + ('planner',)


class Policy:
    def __init__(self, config, device):
        started = time.monotonic()
        folder = Path(config['checkpoint'])
        code = folder / 'code/hb_groot'  # the checkpoint's own copy when it ships one (the 3-camera re-trains)
        code = str(code) if code.is_dir() else config['code']
        if code not in sys.path:
            sys.path.insert(0, code)
        import torch
        import hb_offline_fix  # noqa: F401 - tokenizer loading with HF_HUB_OFFLINE=1 (transformers 4.57)
        from gr00t.policy.gr00t_policy import Gr00tPolicy
        self.torch = torch
        self.prompt = config['prompt']
        modality = json.loads((folder / 'dataset_meta/modality.json').read_text())['state']
        self.state_slices = {}
        for name, spec in modality.items():
            offset = 75 if spec['original_key'] == 'observation.projected_gravity' else 0
            self.state_slices[name] = slice(offset + spec['start'], offset + spec['end'])
        self.policy = Gr00tPolicy('new_embodiment', str(folder), device=device)
        configs = self.policy.modality_configs
        self.video_keys = list(configs['video'].modality_keys)
        self.state_keys = list(configs['state'].modality_keys)
        self.language_key = self.policy.language_key
        if set(self.state_keys) != set(self.state_slices) or self.video_keys not in (['head', 'chest'], ['head', 'chest', 'wrist']) \
                or list(configs['action'].modality_keys) not in (list(ACTION_KEYS), list(ACTION_KEYS_V2)):
            raise ValueError(f'unexpected modality config: {self.video_keys} {self.state_keys} '
                             f'{configs["action"].modality_keys}')
        self.horizon = len(configs['action'].delta_indices)
        self.action_keys = tuple(configs['action'].modality_keys)
        self.width = 82 if self.action_keys == ACTION_KEYS_V2 else 75
        # Optional override of the flow-matching Euler steps (inference_steps; checkpoint default: conf.yaml
        # num_inference_timesteps, 4). The action head reads the attribute on every call.
        head = self.policy.model.action_head
        trained_steps = int(head.num_inference_timesteps)
        if config.get('inference_steps'):
            head.num_inference_timesteps = int(config['inference_steps'])
        self.info = dict(model='GR00T N1.7', checkpoint=str(folder), code=code, action_horizon=self.horizon,
                         action_keys=list(self.action_keys), action_dim=self.width,
                         inference_steps=int(head.num_inference_timesteps), default_inference_steps=trained_steps,
                         video_keys=self.video_keys, state_keys=self.state_keys, language_key=self.language_key,
                         load_s=round(time.monotonic() - started, 1))

    def act(self, images, state, past_actions, history_valid, seed):  # noqa: ARG002 - no history input
        state = np.asarray(state, np.float32)
        obs = dict(video={k: np.ascontiguousarray(images[k], np.uint8)[None, None] for k in self.video_keys},
                   state={k: state[None, None, self.state_slices[k]].copy() for k in self.state_keys},
                   language={self.language_key: [[self.prompt]]})
        self.torch.manual_seed(int(seed) % (2 ** 63))
        action, _ = self.policy.get_action(obs)
        chunk = np.concatenate([np.asarray(action[k], np.float32)[0] for k in self.action_keys], -1)
        if chunk.shape != (self.horizon, self.width):
            raise ValueError(f'GR00T returned {chunk.shape}, expected ({self.horizon}, {self.width})')
        return chunk, chunk
