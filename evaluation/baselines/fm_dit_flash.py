"""FM-DiT (FLASH): the flow-matching DiT of NTUMARS/FLASH-Policy @ f47e490 behind the baselines contract.

Not the `fm_dit` baseline of policies.py (FM-DiT, ported from DextraVerse's IL core), which stays unchanged for the
checkpoints trained with it. It is a second implementation of the same policy family.


Ported from `roboverse_learn/il/policies/fm/fm_dit_image_policy.py` (`FlowMatchingDiTImagePolicy`) with
`configs/policy_config/fm_dit.yaml` and `configs/train_config/default_train.yaml`, FLASH-Policy's own FM-DiT baseline.
Its network is FLASH's (flow_net.FlowTransformer with the torchtune RoPE, MultiImageObsEncoder), so this module
reuses flash.py's port of them; only the flow and the sampler differ from FLASH:

- loss: x_t = (1 - t) noise + t a with t ~ U(0, 1) and noise ~ N(0, I) over the whole normalized chunk; MSE of the
  DiT's output against a - noise (obs_as_global_cond: no inpainting mask, every element counts);
- sampling: num_inference_steps 10 midpoint steps from noise (20 DiT calls), t = 0 -> 1;
- fm_dit.yaml: DiT 512 wide, 4 blocks, 8 heads, mlp ratio 4, dropout 0.1, time embedding 256; one ResNet18 per camera
  from scratch with GroupNorm, ImageNet normalization of the range-normalized image; the state joins the image
  features as the low-dim input (agent_pos), as in FLASH's encoder;
- default_train.yaml: seed 42, AdamW lr 1e-4 (betas 0.95 / 0.999, weight decay 1e-6), 500 warm-up steps then
  diffusers' cosine, Diffusion Policy's EMAModel (power 0.75, max 0.9999), the encoder at the full learning rate
  (train.py FM_DIT_FLASH_TRAINING).

What the humanoid interface changes, as for FLASH (flash.py, aligned with FLASH's port):
one observation frame (the current ego_view and chest frames and state44; the runners render no 8-frame history),
16 rows of action76 at 30 Hz from the query frame (row 0 = the query frame, the LeRobot rows t..t+15, as every
baseline), the augmentation in place of the native random_crop (inert upstream without crop_shape), the
benchmark's batch 512 on one GPU. The runners re-query after at most 12 rows (FLASH-Policy executes 8 of 16).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .flash import FlashFlowTransformer, FlashObsEncoder

# fm_dit.yaml: the PolicyConfig fields of an FM-DiT (FLASH) run
FM_DIT_FLASH_POLICY_FIELDS = dict(hidden_dim=512, num_layers=4, num_heads=8, mlp_ratio=4.0, dropout=0.1,
                               time_embed_dim=256, num_inference_steps=10, backbone='resnet18',
                               backbone_weights=None, backbone_norm='group')
UPSTREAM = 'NTUMARS/FLASH-Policy@f47e490 roboverse_learn/il/policies/fm/fm_dit_image_policy.py (fm_dit.yaml)'


class FMDiTFlashPolicy(nn.Module):
    """FLASH-Policy's FlowMatchingDiTImagePolicy on the baselines contract (module docstring). The policies.BasePolicy
    contract (an nn.Module, as flash.FlashPolicy, so that policies.py can register it without an import cycle)."""
    name = 'fm_dit_flash'
    backbone_prefix = 'obs_encoder.rgb.'
    lead_rows = 0

    def __init__(self, cfg, init_weights=None):
        super().__init__()
        from .policies import make_normalizers
        self.cfg = cfg
        make_normalizers(self, cfg)  # default Normalizer, or RangeNormalizer with extra.norm (normalization.py)
        self.obs_encoder = FlashObsEncoder(cfg.n_cameras, cfg.state_dim, backbone=cfg.backbone, weights=init_weights)
        # fm_dit_image_policy.py: max_seq_len = horizon (the RoPE cache covers the action tokens)
        self.model = FlashFlowTransformer(input_dim=cfg.action_dim, condition_dim=self.obs_encoder.feature_dim,
                                          hidden_dim=cfg.hidden_dim, output_dim=cfg.action_dim,
                                          num_layers=cfg.num_layers, num_heads=cfg.num_heads,
                                          mlp_ratio=cfg.mlp_ratio, dropout=cfg.dropout,
                                          time_embed_dim=cfg.time_embed_dim, max_seq_len=cfg.horizon)

    def fit_normalizers(self, stats: dict):
        """LinearNormalizer 'limits' (upstream's default): state and action min / max to [-1, 1]; a range-normalized policy: its
        extra.norm record (normalization.py)."""
        from .policies import fit_range_normalizers
        if fit_range_normalizers(self):
            return
        self.state_norm.fit(stats['state']['min'], stats['state']['max'])
        self.action_norm.fit(stats['action']['min'], stats['action']['max'])

    @property
    def sampling_steps(self) -> int:
        return int(self.cfg.num_inference_steps or 10)

    def condition(self, images, state):
        return self.obs_encoder(images, self.state_norm.normalize(state))

    def compute_loss(self, images, state, action):
        cond = self.condition(images, state)
        target = self.action_norm.normalize(action.float())
        noise = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device)
        te = t.view(-1, 1, 1)
        x_t = (1 - te) * noise + te * target
        loss = F.mse_loss(self.model(x_t, t, cond).float(), target - noise)
        return loss, dict(fm=float(loss.detach()))

    @torch.no_grad()
    def predict(self, images, state, generator=None):
        cond = self.condition(images, state)
        B, steps = images.shape[0], self.sampling_steps
        x = torch.randn((B, self.cfg.horizon, self.cfg.action_dim), device=images.device, dtype=torch.float32,
                        generator=generator)
        times = torch.linspace(0, 1.0, steps + 1)
        for i in range(steps):  # conditional_sample: the midpoint rule
            t0 = times[i].view(1).expand(B).to(images.device)
            t1 = times[i + 1].view(1).expand(B).to(images.device)
            dt = (t1 - t0).view(-1, 1, 1)
            x_mid = x + self.model(x, t0, cond).float() * dt / 2
            x = x + dt * self.model(x_mid, t0 + (t1 - t0) / 2, cond).float()
        return self.action_norm.unnormalize(x), x
