"""Psi0 (Psi-Zero) adapter for the H2 pour-water evaluation (h2_sharpa_policy_server.py --adapter).

Checkpoint: hf://humanoid-benchmark/psi0 a18-pour-water/epoch-020 (VLM + action expert weights, run_config.json,
clip_pooled_cache.pt; protocol.json there); the same for a17 epoch-020 and the 3-camera re-trains
(a18 / a17 b512/step-004000, a14 step-004000: image keys head, chest, wrist, otherwise the same model config). Mirrors the upstream server src/psi/deploy/serve_psi0_simple.py of
Psi0 805fcda (the model code is unchanged since 2830f93, the sonic 1.1 release the run starts from):

- launch config: the run's run_config.json validated by code/hb_psi0/hb_psi0_config.DynamicLaunchConfig (registered as
  psi.config.train.hb_psi0_config); its bounds normalization (action/state min/max) is stored inline;
- model: Psi0Model.from_pretrained on a run-directory shim (checkpoints/ckpt_<step>/model.safetensors -> the HF file);
  the Qwen3-VL backbone config and processor come from Qwen/Qwen3-VL-2B-Instruct (QWEN3VL_VARIANT), weights from
  the checkpoint; sdpa attention (no flash-attn build here);
- request: the checkpoint's [head, chest(, wrist)] PIL images through the run's resize + center crop (270x480), the instruction lowercased
  (every repack transform does), the normalized 78-D state as (1, 1, 78), the instruction's pooled CLIP embedding
  from clip_pooled_cache.pt, 10 flow steps; the 30 denormalized rows come back (the evaluation executes 16).
Noise from torch's global generator, seeded per request. Runs in data/hb_models/stacks/Psi0/.venv.
"""
import json
import os
from pathlib import Path
import sys
import time

import numpy as np


class Policy:
    def __init__(self, config, device):
        started = time.monotonic()
        os.environ.setdefault('HB_AUG_DIR', config['aug'])
        if config['code'] not in sys.path:
            sys.path.insert(0, config['code'])
        import torch
        from PIL import Image
        from torchvision.transforms import v2
        import hb_psi0_config
        sys.modules['psi.config.train.hb_psi0_config'] = hb_psi0_config
        import psi.models.psi0 as psi0_module
        from psi.utils import apply_legacy_model_config_defaults, pad_to_len
        self.torch, self.Image, self.pad_to_len = torch, Image, pad_to_len
        psi0_module.QWEN3VL_VARIANT = config['vlm']  # local Qwen/Qwen3-VL-2B-Instruct snapshot
        folder = Path(config['checkpoint'])
        conf = apply_legacy_model_config_defaults(json.loads((folder / 'run_config.json').read_text()))
        launch = hb_psi0_config.DynamicLaunchConfig.model_validate(conf)
        protocol = json.loads((folder / 'protocol.json').read_text())
        # weights-only continuations (A800 cont8k) record total_steps but no global_step; the step only names the ckpt link
        step = int(protocol['global_step'] if 'global_step' in protocol else protocol['total_steps'])
        run_dir = Path(config['run_dir'])
        ckpt = run_dir / 'checkpoints' / f'ckpt_{step}'
        ckpt.mkdir(parents=True, exist_ok=True)
        link = ckpt / 'model.safetensors'
        if not link.exists():
            link.symlink_to(folder / 'model.safetensors')
        self.device = torch.device(device)
        self.model = psi0_module.Psi0Model.from_pretrained(run_dir, step, launch, device=device)
        self.model.to(device)
        self.model.eval()
        self.field = launch.data.transform.field
        model_transform = launch.data.transform.model
        self.image_transform = v2.Compose([model_transform.resize(), model_transform.center_crop()])
        self.pad_state_dim = launch.data.transform.repack.pad_state_dim or self.field.pad_state_dim
        image_keys = list(launch.data.transform.repack.image_keys)
        if image_keys not in (['observation.images.head', 'observation.images.chest'],
                              ['observation.images.head', 'observation.images.chest', 'observation.images.wrist']):
            raise ValueError(f'unexpected image keys {image_keys}')
        self.views = tuple(key.rsplit('.', 1)[1] for key in image_keys)  # the training order: head, chest[, wrist]
        self.instruction = config['prompt'].lower()
        cache = torch.load(folder / launch.model.pooled_cache_path, map_location='cpu')
        if self.instruction not in cache:
            raise KeyError(f'instruction not in the pooled cache; keys: {list(cache)}')
        self.pooled = cache[self.instruction].reshape(1, -1).to(self.device)
        self.Da, self.Tp = launch.model.action_dim, launch.model.action_chunk_size
        self.steps = int(launch.model.eval_diffusion_steps or 10)
        self.info = dict(model='Psi0', checkpoint=str(folder), step=step, views=list(self.views), action_chunk=self.Tp,
                         action_dim=int(self.Da),
                         flow_steps=self.steps, vlm_config=config['vlm'], pooled_dim=int(self.pooled.shape[-1]),
                         load_s=round(time.monotonic() - started, 1))

    def act(self, images, state, past_actions, history_valid, seed):  # noqa: ARG002 - no history input
        torch = self.torch
        views = [[self.image_transform(self.Image.fromarray(np.ascontiguousarray(images[k], np.uint8)))
                  for k in self.views]]
        states = np.asarray(state, np.float32)[None]
        states, _ = self.pad_to_len(states, self.pad_state_dim, dim=1)
        if self.field.normalize_state:
            states = self.field.normalize_state_func(states)
        states = torch.as_tensor(np.asarray(states, np.float32), device=self.device)
        torch.manual_seed(int(seed) % (2 ** 63))
        raw = self.model.predict_action(observations=views, states=states.unsqueeze(0), instructions=[self.instruction],
                                        num_inference_steps=self.steps, traj2ds=None, pooled_projections=self.pooled)
        raw = raw.reshape(-1, self.Da).float().cpu().numpy()
        action = np.asarray(self.field.denormalize(raw), np.float32)
        if action.shape != (self.Tp, self.Da) or self.Da not in (75, 82):  # 82: a14 v2 (hb75 + the planner command)
            raise ValueError(f'Psi0 returned {action.shape}, expected ({self.Tp}, 75 or 82)')
        return action, raw.astype(np.float32)
