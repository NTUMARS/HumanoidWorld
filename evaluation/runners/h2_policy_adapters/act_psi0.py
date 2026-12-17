"""ACT (Psi0 baselines/act) adapter for the H2 closed-loop evaluation (h2_sharpa_policy_server.py --adapter).

Checkpoint: hf://humanoid-benchmark/act a17-unscrew-bottle/epoch-020 (model.safetensors = the ACTPolicy state dict,
run_config.json, dataset_statistics.json, protocol.json: global step 3315, batch 696, 20 epochs of
a17-unscrew-bottle-expert-v1 @407e6e2, i.e. the untrimmed v1 data). Trained with Psi0 cda3fdf (scripts/train.py,
psi.trainers.act_g1.ActG1Trainer) plus code/hb_act. This adapter mirrors the upstream server
src/act/deploy/act_g1_serve_simple.py. It uses the Psi0 805fcda source of the Psi0 stack, where src/act and
baselines/act are byte-identical to cda3fdf; the psi.config changes since cda3fdf only add options that default
to off.

- launch config: the run's run_config.json validated by code/hb_act/hb_act_config.DynamicLaunchConfig (registered
  as psi.config.train.hb_act_config). It imports the sibling code/hb_psi0/hb_psi0_config, which imports
  the augmentation module from HB_AUG_DIR = config['aug']; the augmentation is not used here. The bounds normalization
  (action/state min/max = the min/max of dataset_statistics.json, stats_psi0.json of the v1 view) is stored inline.
  stat_path points to the training machine and is never read.
- model: act.models.act.ACTPolicy(ACTConfig(<run_config model>)), ResNet18 + 4 encoder / 1 decoder layers, VAE
  latent 32, chunk 16. pretrained_backbone_weights=None means no torchvision download; every backbone tensor,
  FrozenBatchNorm buffers included, comes from the checkpoint. load_state_dict(strict=True), fp32 (the upstream
  server's precision; training ran bf16 autocast on fp32 weights), eval(). At inference the VAE encoder is unused
  (latent = 0), so the chunk is deterministic.
- request: the run's image keys [head, chest] as uint8 HxWx3 -> PIL -> ToImage, ToDtype(float32, scale) ->
  Resize(256x480, NEAREST) -> CenterCrop(224x224) -> ImageNet mean/std. This is the training HbACTModelTransform
  without its HB v2 augmentation; native ColorJitter was off in training. Shape (1, n_cameras, 3, 224, 224). The
  78-D state (observation.state[0:75] + projected gravity 3 = observation.hb78) is bounds-normalized to [-1, 1]
  and clipped, shape (1, 78). No history input: past_actions and history_valid are ignored, as in training. The
  instruction is not a model input.
- reply: `raw` = the model's 16 x 75 chunk in normalized units, and `action` = 0.5 (raw + 1)(max - min) + min =
  action.hb75 = body_target31 (DDS order) + hands44 (dataset order), absolute targets. No dimension of this
  checkpoint has a degenerate range (|max - min| < 1e-4 (|max| + |min|)), so upstream's special case for
  that never applies.
Seeded per request (torch.manual_seed), following the other adapters; nothing is sampled. Runs in
HB_MODELS/stacks/Psi0/.venv (the Psi0 venv; see stacks/Psi0/HB_SETUP.md).
Config: repo (stacks/Psi0, whose src/ is appended to sys.path as the upstream serve script does via PYTHONPATH),
code (hf_new/act/code/hb_act), aug (hf_new/act/code/hb_aug), prompt (only recorded), checkpoint (the epoch folder).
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
        src = str(Path(config['repo']) / 'src')
        if src not in sys.path:
            sys.path.append(src)  # after site-packages: the venv's editable psi install wins when present
        if config['code'] not in sys.path:
            sys.path.insert(0, config['code'])
        import torch
        from PIL import Image
        from safetensors.torch import load_file
        from torchvision.transforms import v2
        import hb_act_config
        sys.modules['psi.config.train.hb_act_config'] = hb_act_config
        from act.models.act import ACTConfig, ACTPolicy
        from psi.config.transform import pad_to_len
        self.torch, self.Image, self.pad_to_len = torch, Image, pad_to_len
        folder = Path(config['checkpoint'])
        launch = hb_act_config.DynamicLaunchConfig.model_validate(json.loads((folder / 'run_config.json').read_text()))
        protocol = json.loads((folder / 'protocol.json').read_text())
        m = launch.model
        act_config = ACTConfig(
            n_obs_steps=m.n_obs_steps, chunk_size=m.chunk_size, n_action_steps=m.n_action_steps,
            action_dim=m.action_dim, state_dim=m.state_dim, dim_model=m.dim_model, n_heads=m.n_heads,
            dim_feedforward=m.dim_feedforward, feedforward_activation=m.feedforward_activation,
            n_encoder_layers=m.n_encoder_layers, n_decoder_layers=m.n_decoder_layers, pre_norm=m.pre_norm,
            dropout=m.dropout, use_vae=m.use_vae, latent_dim=m.latent_dim,
            n_vae_encoder_layers=m.n_vae_encoder_layers, kl_weight=m.kl_weight,
            temporal_ensemble_coeff=m.temporal_ensemble_coeff,
            pretrained_backbone_weights=None)  # every tensor is in the checkpoint (strict load below)
        if m.temporal_ensemble_coeff is not None:
            raise ValueError('temporal ensembling is stateful across requests; the evaluator queries chunks')
        self.device = torch.device(device)
        model = ACTPolicy(config=act_config, dataset_stats=None)
        model.load_state_dict(load_file(folder / 'model.safetensors'), strict=True)
        self.model = model.to(self.device).eval()
        self.field = launch.data.transform.field
        if self.field.action_norm_type != 'bounds' or not self.field.normalize_state or self.field.use_norm_mask:
            raise ValueError(f'unexpected normalization {self.field.action_norm_type} '
                             f'(normalize_state {self.field.normalize_state}, use_norm_mask {self.field.use_norm_mask})')
        mt = launch.data.transform.model
        self.image_transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True), mt.resize(),
                                           mt.center_crop(), mt.normalize()])
        self.pad_state_dim = launch.data.transform.repack.pad_state_dim or self.field.pad_state_dim
        image_keys = list(launch.data.transform.repack.image_keys)
        if image_keys != ['observation.images.head', 'observation.images.chest']:
            raise ValueError(f'unexpected image keys {image_keys}')
        self.views = tuple(key.rsplit('.', 1)[1] for key in image_keys)  # the training order: head, chest
        self.Da, self.Tp = int(m.action_dim), int(m.n_action_steps)
        self.prompt = config.get('prompt')
        self.info = dict(model='ACT (Psi0 baselines/act)', checkpoint=str(folder), step=int(protocol['global_step']),
                         views=list(self.views), action_chunk=self.Tp, action_dim=self.Da, state_dim=int(m.state_dim),
                         image_size=list(mt.center_crop.size), use_vae=bool(m.use_vae),
                         params_m=round(sum(p.numel() for p in self.model.parameters()) / 1e6, 1),
                         load_s=round(time.monotonic() - started, 1))

    def act(self, images, state, past_actions, history_valid, seed):  # noqa: ARG002 - no history input
        torch = self.torch
        views = torch.stack([self.image_transform(self.Image.fromarray(np.ascontiguousarray(images[k], np.uint8)))
                             for k in self.views])[None].to(self.device)  # (1, n_cameras, 3, 224, 224)
        states = np.asarray(state, np.float32)[None]
        states, _ = self.pad_to_len(states, self.pad_state_dim, dim=1)
        states = torch.as_tensor(np.asarray(self.field.normalize_state_func(states), np.float32), device=self.device)
        torch.manual_seed(int(seed) % (2 ** 63))
        with torch.inference_mode():
            raw = self.model.predict_action({'observation.images': views, 'observation.state': states})
        raw = raw.reshape(-1, self.Da)[:self.Tp].float().cpu().numpy()
        action = np.asarray(self.field.denormalize(raw), np.float32)
        if action.shape != (self.Tp, self.Da) or self.Da != 75:
            raise ValueError(f'ACT returned {action.shape}, expected ({self.Tp}, 75)')
        return action, raw.astype(np.float32)
