"""The baseline policies behind one contract; the first three ported from DextraVerse's imitation-learning core:

- `fm_dit`, `FMDiTPolicy` (reference: dextraverse/algorithms/il/models/fm_dit.py + fm_base.py): flow matching, MSE on
  the velocity `a - noise`; sampled with 10 midpoint steps from noise (20 DiT calls);
- `dp`, `DPPolicy` (ddpm_dit.py + ddpm_base.py: Diffusion Policy with a DiT backbone): DDPM epsilon MSE over 100
  steps; sampled with the 100 DDPM steps;
- `act`, `ACTPolicy` (act.py + nets/act/): L1 + `kl_weight` x KL of the CVAE; decoded from the zero latent in one pass;
- `flash`, `flash.FlashPolicy` (NTUMARS/FLASH-Policy @ f47e490): polynomial-coefficient flow from the fitted history
  of the executed actions to the future, one Euler step; its contract adds the history (flash.py's docstring).
- `fm_dit_flash`, `fm_dit_flash.FMDiTFlashPolicy` (FLASH-Policy @ f47e490's own FM-DiT): flow matching from
  noise as `fm_dit`, on FLASH's networks (DiT 512, one from-scratch GroupNorm ResNet18 per camera) and recipe; a
  separate entry: `fm_dit` keeps its checkpoints and behaviour (fm_dit_flash.py's docstring).

Two follow ODE Policy's G1 port (Jia et al., github.com/NTUMARS/ODE-POLICY branch real-g1 @fd8bec47:
model.py `SonicLatentODE`, data.py), with its GR00T backbone replaced by ODE Policy's own
image encoder (ode_policy main @cea26d94, ode.yaml), each in its authors' configuration (not aligned with the others):

- `ode_mlp`, `ODEPolicy`: the body part of the action (G1: the SONIC motion token) is an ODE state, db/dt =
  f(b, s | c) with a FiLM residual MLP field, integrated with Euler one row per step from the body row executed at t-1;
  the hands are decoded from c; masked MSE of the integrated path and the hands;
- `ode_dit`, `ODEDiTPolicy`: the same with ODE Policy's DiT (adaLN) field (ode_dit.yaml).

Contract (every policy): `compute_loss(images, state, action) -> (loss, metrics)` and
`predict(images, state, generator) -> (action, normalized action)`; images (B, n_cameras, 3, H, W) float in [0, 1],
state (B, state_dim) and action (B, lead_rows + horizon, action_dim) in physical units. Each policy owns its
`Normalizer` (DextraVerse's LinearNormalizer 'limits' mode: state and action to [-1, 1] per dimension, constant
dimensions shifted to 0), saved in its state dict. One observation frame (n_obs_steps 1: the current images and
state); the chunk's row 0 is the action of the observation's own frame (the LeRobot rows t..t+horizon-1). A policy
with `lead_rows` 1 (the ODE policies) also reads the row before, t-1, and the rows' validity (ChunkDataset `lead`),
and its `predict` takes `previous`, the action row executed at t-1. The ODE policies normalize with their own bounds
(q01 / q99, the DFX6 hands fixed at [0, 1], clipped to [-5, 5]). The configuration that builds a policy is a plain
dict (`PolicyConfig` fields), stored in the checkpoint.

The ResNet18 of FM-DiT, DP and ACT starts from torchvision's ImageNet-1k weights (`backbone_weights` 'IMAGENET1K_V1',
the default) and is fine-tuned with the policy, its BatchNorm frozen at the pretrained statistics
(`backbone_norm` 'frozen_bn', as ACT always does); `backbone_weights` None trains from scratch with DextraVerse's
GroupNorm encoder (FM-DiT, DP) or ACT's frozen-BatchNorm one. The ODE policies default to ODE Policy's encoder: one
ResNet18 per camera, from scratch, GroupNorm. A checkpoint load builds the structure without fetching any weights.

Experimental, opt-in (a config without these keys builds exactly the policies above):
- `extra.norm` (train.py --norm range, normalization.py): RangeNormalizer for every policy (hands at their physical range,
  near-constant hand / gravity values held at their training value, the normalized state clipped to +-5);
- `extra.encoder` {'version': 'act'} (train.py --encoder act; FLASH and the ODE policies): ACT's image encoder, one
  ResNet18 per camera from torchvision IMAGENET1K_V1 with frozen BatchNorm, ImageNet-normalized [0, 1] images
  (ENCODER_ACT);
- `extra.ode` {...} (train.py --ode-recipe extended; the ODE policies, with --norm range): ODE
  Policy's latest recipe (ODE_EXTENDED).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from .act_nets import DETRVAE, Transformer, build_backbone, build_style_encoder, kl_divergence
from .nets import IMAGENET_MEAN, IMAGENET_STD, FlowTransformer, ImageStateEncoder
from .ode_nets import DiTVectorField, VectorField

ODE_POLICIES = ('ode_mlp', 'ode_dit')
# Defaults that differ by policy. horizon and backbone_weights resolve in PolicyConfig; backbone_lr_scale (and amp)
# are the training script's. The ODE policies: 16-row chunks (the G1 port's H16; its deployment re-plans about 4 rows
# before a chunk ends, as the benchmark clients' query every 12 rows), ODE Policy's encoder from scratch at the full
# learning rate (ode.yaml, default_train.yaml). Mixed precision as the G1 port: the encoder under bf16 autocast, the
# ODE head in FP32.
# The training recipe of ODE Policy's default_train.yaml (the same NTUMARS trainer as FLASH's): seed 42, lr 1e-4 at
# the benchmark's batch 512 without batch scaling (as every model of the protocol), 500-step warm-up then diffusers' cosine, Diffusion Policy's EMAModel as upstream counts it.
POLICY_DEFAULTS = {name: dict(horizon=16, backbone_weights=None, backbone_lr_scale=1.0, seed=42,
                              schedule='diffusers_cosine', ema_schedule='diffusion_policy_emamodel')
                   for name in ODE_POLICIES}
# ACT's image encoder for FLASH and the ODE policies (train.py --encoder act, recorded as extra.encoder): torchvision
# ImageNet-1k weights, BatchNorm frozen at the pretrained statistics (act_nets.FrozenBatchNorm2d), the [0, 1] images
# ImageNet-normalized (mean / std only), the backbone at 0.1 x the learning rate (ACT / FM-DiT), one ResNet per
# camera
ENCODER_ACT = dict(version='act', backbone_weights='IMAGENET1K_V1', backbone_norm='frozen_bn',
                   image_norm='imagenet_mean_std', backbone_lr_scale=0.1)
ENCODER_POLICIES = ('flash', *ODE_POLICIES)


# extended ODE recipe (train.py --ode-recipe extended): ODE Policy's latest recipe (github.com/JIAjindou/ODE_Policy a17ef60, RESULTS.md sections 31-35,
# neural_ode/pbs/toolhang.pbs "newcfg": cond_use_s=true field_use_s=false grip_ode=true grip_clamp field_dropout=0.3
# field_dropout_pose=true solver=euler, the start perturbation perturb_prob 0.5 / decay 0.7, vel_scale 0.05), on top
# of --norm range --encoder act. Recorded as extra.ode; a config without it builds the policy unchanged.
# - cond_state: the normalized state joins the image features in the condition, c = Linear-SiLU-Linear(
#   [LayerNorm(features), s]) (ODE Policy's cond_net over its low-dim keys); field_state False: the field reads (a, c)
#   only (section 31: a field that reads the proprioception copies it and ignores the images; PickCube 43 -> 99);
# - hands_in_ode: the whole action row (body + hands) is the ODE state, carried from the row executed before as the
#   body (grip_ode: section 30, the hand state works as the field's clock); every Euler step clamps the hands to
#   +-hand_clamp in normalized units (their physical range under --norm range; grip_clamp, section 33);
# - field_scale: the velocity scale (vel_scale 0.05: a = a + 0.05 f(a | c));
# - dropout 0.3 on the field's hidden units, one mask per sample for the whole chunk, the body output only
#   (field_dropout_pose: the hands come from a pass without dropout; toolhang README, Square 73 -> 93);
# - the start perturbation (training): with probability perturb_prob a chunk's body start moves by N(0, perturb_std)
#   (physical units; H2 / G1 joint targets in rad, 0.03 as ODE Policy's joint-space ManiSkill runs) and the targets by
#   that offset x perturb_decay^k at row k (section 31: drowns the field's "copy my own lead" shortcut).
# Not taken over: the side head (off in the latest ManiSkill runs, section 35), the RK4 / 1732-wide field of the
# earlier configs, the 2-frame observation (the benchmark reads one frame; ODE Policy section 29 recommends one).
ODE_EXTENDED = dict(cond_state=True, field_state=False, hands_in_ode=True, hand_clamp=1.0, field_scale=0.05,
              dropout=0.3, dropout_body_only=True, perturb_prob=0.5, perturb_std=0.03, perturb_decay=0.7)


def ode_settings(cfg) -> dict | None:
    """extra.ode of a PolicyConfig (ODE_EXTENDED with its recorded values), None for the earlier ODE recipe."""
    spec = (getattr(cfg, 'extra', None) or {}).get('ode')
    if spec is None:
        return None
    unknown = set(spec) - set(ODE_EXTENDED)
    if unknown:
        raise ValueError(f'extra.ode: unknown settings {sorted(unknown)}')
    if cfg.policy != 'ode_mlp':
        raise ValueError(f'extra.ode applies to ode_mlp, not {cfg.policy!r}')
    if norm_settings(cfg) is None:
        raise ValueError('extra.ode (extended ODE recipe) builds on --norm range (the hands at their physical range)')
    return {**ODE_EXTENDED, **spec}


def encoder_settings(cfg) -> dict | None:
    """extra.encoder of a PolicyConfig ({'version': 'act', ...}), None for the policy's native encoder."""
    spec = (getattr(cfg, 'extra', None) or {}).get('encoder')
    if spec is None:
        return None
    if spec.get('version') != 'act':
        raise ValueError(f"extra.encoder version {spec.get('version')!r}: only 'act'")
    if cfg.policy not in ENCODER_POLICIES:
        raise ValueError(f'extra.encoder applies to {ENCODER_POLICIES}, not {cfg.policy!r}')
    if cfg.backbone_norm != 'frozen_bn' or cfg.backbone_weights != spec['backbone_weights']:
        raise ValueError(f"extra.encoder 'act' needs backbone_norm 'frozen_bn' and backbone_weights "
                         f"{spec['backbone_weights']!r}, got {cfg.backbone_norm!r} / {cfg.backbone_weights!r}")
    return spec


@dataclass
class PolicyConfig:
    """Everything that builds a policy (stored in the checkpoint's config.json). Model defaults are DextraVerse's
    configs/algorithm/il/model/{fm_dit,ddpm_dit,act}.yaml and, for the ODE policies (`ode_*` fields), ODE Policy's G1
    port (configs/g1.yaml `head`) and ode_dit.yaml for the DiT field."""
    policy: str
    n_cameras: int
    state_dim: int
    action_dim: int
    horizon: int | None = None  # None: the policy's default (POLICY_DEFAULTS, else 16)
    backbone: str = 'resnet18'
    # torchvision weights to initialize from; None = from scratch; 'default': IMAGENET1K_V1, the ODE policies None
    backbone_weights: str | None = 'default'
    backbone_norm: str | None = None  # 'frozen_bn' or 'group'; None: frozen_bn when pretrained or ACT, else group
    # FM-DiT / DP (DiT backbone)
    hidden_dim: int = 384
    num_layers: int = 4
    num_heads: int = 8
    mlp_ratio: float = 4.0
    dropout: float = 0.1
    time_embed_dim: int = 128
    num_inference_steps: int | None = None  # None: FM-DiT 10 midpoint steps, DP every training timestep (100)
    # DP noise schedule (diffusers DDPMScheduler)
    num_train_timesteps: int = 100
    beta_schedule: str = 'squaredcos_cap_v2'
    prediction_type: str = 'epsilon'
    clip_sample: bool = True
    # ACT
    act_hidden_dim: int = 512
    dim_feedforward: int = 3200
    enc_layers: int = 4
    dec_layers: int = 7
    nheads: int = 8
    latent_dim: int = 32
    kl_weight: float = 10.0
    # ODE policies (G1 port, configs/g1.yaml head: width 512, 4 FiLM layers, cond 512, field_scale 1). ode_body_dim:
    # the leading action columns integrated as the ODE state, the rest decoded from the condition (G1: the token 64 and
    # the DFX6 12; train.py sets it to the contract's first action group, H2: body_target 31). ODE-DiT: ODE Policy's
    # DiT field, 512 wide, 4 blocks, 8 heads, 4 tokens (ode_dit.yaml).
    ode_body_dim: int | None = None
    ode_width: int = 512
    ode_layers: int = 4
    ode_cond_dim: int = 512
    ode_field_scale: float = 1.0
    ode_dit_hidden: int = 512
    ode_dit_layers: int = 4
    ode_dit_heads: int = 8
    ode_dit_tokens: int = 4
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        defaults = POLICY_DEFAULTS.get(self.policy, {})
        if self.horizon is None:
            self.horizon = int(defaults.get('horizon', 16))
        if self.backbone_weights == 'default':
            self.backbone_weights = defaults.get('backbone_weights', 'IMAGENET1K_V1')
        if self.backbone_norm is None:
            self.backbone_norm = 'frozen_bn' if self.backbone_weights or self.policy == 'act' else 'group'
        if self.policy == 'act' and self.backbone_norm != 'frozen_bn':
            raise ValueError("ACT's backbone keeps frozen BatchNorm (backbone_norm 'frozen_bn')")

    @classmethod
    def from_dict(cls, data: dict) -> PolicyConfig:
        known = {k: v for k, v in data.items() if k in cls.__dataclass_fields__}
        return cls(**known)

    def to_dict(self) -> dict:
        return asdict(self)


class Normalizer(nn.Module):
    """Per-dimension affine map to [-1, 1] from the training data's min/max (DextraVerse LinearNormalizer, mode
    'limits', fit_offset, range_eps 1e-4): x_n = x * scale + offset; a dimension whose range is below range_eps gets
    scale 1 and maps its value to 0."""

    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer('scale', torch.ones(dim))
        self.register_buffer('offset', torch.zeros(dim))

    @torch.no_grad()
    def fit(self, minimum, maximum, range_eps=1e-4):
        lo = torch.as_tensor(minimum, dtype=torch.float32)
        hi = torch.as_tensor(maximum, dtype=torch.float32)
        span = hi - lo
        ignore = span < range_eps
        span[ignore] = 2.0
        scale = 2.0 / span
        offset = -1.0 - scale * lo
        offset[ignore] = -lo[ignore]
        self.scale.copy_(scale)
        self.offset.copy_(offset)

    def normalize(self, x):
        return x * self.scale + self.offset

    def unnormalize(self, x):
        return (x - self.offset) / self.scale


class RangeNormalizer(Normalizer):
    """Range normalization (normalization.py, opt-in `train.py --norm range`): the affine map of Normalizer from the bounds of the
    checkpoint's `extra.norm` record (hands at their physical range), plus

    - constant dimensions (`const_mask`, a hand or gravity value whose training span is below const_span): normalize
      returns 0 whatever the input, unnormalize returns the training value `const_value` whatever the model output;
    - `clip` (the state normalizer: normalization.STATE_CLIP): the normalized values are clipped to +-clip.
    The buffers are saved with the policy, so a deployment applies the same rules from model.pt alone."""

    def __init__(self, dim: int, clip=None):
        super().__init__(dim)
        self.register_buffer('const_mask', torch.zeros(dim, dtype=torch.bool))
        self.register_buffer('const_value', torch.zeros(dim))
        self.clip = None if clip is None else float(clip)

    @torch.no_grad()
    def fit_range(self, lo, hi, const_dims, const_values):
        self.fit(lo, hi)
        dims = torch.as_tensor(list(const_dims), dtype=torch.long)
        values = torch.as_tensor(list(const_values), dtype=torch.float32)
        self.const_mask.zero_()
        self.const_value.zero_()
        if len(dims):
            self.scale[dims] = 1.0
            self.offset[dims] = -values  # the training value maps to 0 even without the mask
            self.const_mask[dims] = True
            self.const_value[dims] = values

    def normalize(self, x):
        y = x * self.scale + self.offset
        if self.clip is not None:
            y = y.clamp(-self.clip, self.clip)
        return torch.where(self.const_mask, torch.zeros_like(y), y)

    def unnormalize(self, x):
        y = (x - self.offset) / self.scale
        return torch.where(self.const_mask, self.const_value.to(y.dtype), y)


NORM_KINDS = ('range',)  # a checkpoint without extra.norm uses the default Normalizer


def norm_settings(cfg) -> dict | None:
    """The range normalization record of a PolicyConfig (extra.norm, normalization.build_spec), None for the default normalizer."""
    spec = (getattr(cfg, 'extra', None) or {}).get('norm')
    if spec is None:
        return None
    if spec.get('version') not in NORM_KINDS:
        raise ValueError(f"extra.norm version {spec.get('version')!r}: one of {NORM_KINDS}")
    for key, dim in (('state', cfg.state_dim), ('action', cfg.action_dim)):
        if len(spec[key]['lo']) != dim or len(spec[key]['hi']) != dim:
            raise ValueError(f'extra.norm {key}: {len(spec[key]["lo"])} bounds, the policy has {dim} values')
    return spec


def make_normalizers(module: nn.Module, cfg):
    """module.state_norm and module.action_norm (in this order, as every checkpoint's state dict): the default Normalizer,
    or RangeNormalizer when cfg.extra.norm is set (the state one clipped)."""
    spec = norm_settings(cfg)
    if spec is None:
        module.state_norm = Normalizer(cfg.state_dim)
        module.action_norm = Normalizer(cfg.action_dim)
    else:
        module.state_norm = RangeNormalizer(cfg.state_dim, clip=spec['state_clip'])
        module.action_norm = RangeNormalizer(cfg.action_dim)


def fit_range_normalizers(module: nn.Module) -> bool:
    """Fit a range-normalized policy's normalizers from its extra.norm record (the stats are already in it); False for the default normalizer."""
    spec = norm_settings(module.cfg)
    if spec is None:
        return False
    for key, norm in (('state', module.state_norm), ('action', module.action_norm)):
        s = spec[key]
        norm.fit_range(s['lo'], s['hi'], s['const_dims'], s['const_values'])
    return True


class BasePolicy(nn.Module):
    name = ''
    backbone_prefix = ''  # state-dict prefix of the image backbone (its own learning rate in training)
    lead_rows = 0  # action rows before the observation's frame that a training item carries (ODE: 1, the start)

    def __init__(self, cfg: PolicyConfig, init_weights=None):
        super().__init__()
        self.cfg = cfg
        make_normalizers(self, cfg)

    def fit_normalizers(self, stats: dict):
        if fit_range_normalizers(self):
            return
        self.state_norm.fit(stats['state']['min'], stats['state']['max'])
        self.action_norm.fit(stats['action']['min'], stats['action']['max'])

    @property
    def sampling_steps(self) -> int:
        return 1

    def compute_loss(self, images, state, action):
        raise NotImplementedError

    def predict(self, images, state, generator=None):
        raise NotImplementedError


class DiTPolicy(BasePolicy):
    """Shared by FM-DiT and DP: the shared-ResNet image + state encoder and the AdaLN DiT over the action chunk
    (global observation conditioning, DextraVerse obs_as_global_cond)."""
    backbone_prefix = 'obs_encoder.rgb.'

    def __init__(self, cfg: PolicyConfig, init_weights=None):
        super().__init__(cfg)
        self.obs_encoder = ImageStateEncoder(cfg.n_cameras, cfg.state_dim, backbone=cfg.backbone,
                                             weights=init_weights, norm=cfg.backbone_norm)
        self.model = FlowTransformer(input_dim=cfg.action_dim, condition_dim=self.obs_encoder.feature_dim,
                                     hidden_dim=cfg.hidden_dim, output_dim=cfg.action_dim, num_layers=cfg.num_layers,
                                     num_heads=cfg.num_heads, mlp_ratio=cfg.mlp_ratio, dropout=cfg.dropout,
                                     time_embed_dim=cfg.time_embed_dim)

    def condition(self, images, state):
        return self.obs_encoder(images, self.state_norm.normalize(state))


class FMDiTPolicy(DiTPolicy):
    """Flow-matching DiT (DextraVerse FlowMatchingDiTImagePolicy): x_t = (1 - t) noise + t a, t ~ U(0, 1), the DiT
    regresses the velocity a - noise; sampling integrates t = 0 -> 1 with the midpoint rule."""
    name = 'fm_dit'

    @property
    def sampling_steps(self) -> int:
        return int(self.cfg.num_inference_steps or 10)

    def compute_loss(self, images, state, action):
        cond = self.condition(images, state)
        target = self.action_norm.normalize(action)
        noise = torch.randn_like(target)
        t = torch.rand(target.shape[0], device=target.device)
        te = t.view(-1, 1, 1)
        x_t = (1 - te) * noise + te * target
        loss = F.mse_loss(self.model(x_t, t, cond), target - noise)
        return loss, dict(fm=float(loss.detach()))

    @torch.no_grad()
    def predict(self, images, state, generator=None):
        cond = self.condition(images, state)
        B, steps = images.shape[0], self.sampling_steps
        x = torch.randn((B, self.cfg.horizon, self.cfg.action_dim), device=cond.device, dtype=cond.dtype,
                        generator=generator)
        times = torch.linspace(0, 1.0, steps + 1, device=cond.device)
        for i in range(steps):
            t0 = times[i].view(1).expand(B)
            t1 = times[i + 1].view(1).expand(B)
            dt = (t1 - t0).view(-1, 1, 1)
            x_mid = x + self.model(x, t0, cond) * dt / 2
            x = x + dt * self.model(x_mid, t0 + (t1 - t0) / 2, cond)
        return self.action_norm.unnormalize(x), x


class DPPolicy(DiTPolicy):
    """Diffusion Policy with the DiT backbone (DextraVerse DiffusionDiTImagePolicy, ddpm_dit.yaml): DDPM with 100
    training steps, squaredcos_cap_v2 betas, fixed_small variance, clipped samples, epsilon prediction; sampled with
    every training step (100 DiT calls)."""
    name = 'dp'

    def __init__(self, cfg: PolicyConfig, init_weights=None):
        super().__init__(cfg, init_weights)
        from diffusers.schedulers.scheduling_ddpm import DDPMScheduler
        self.noise_scheduler = DDPMScheduler(num_train_timesteps=cfg.num_train_timesteps, beta_start=0.0001,
                                             beta_end=0.02, beta_schedule=cfg.beta_schedule,
                                             variance_type='fixed_small', clip_sample=cfg.clip_sample,
                                             prediction_type=cfg.prediction_type)

    @property
    def sampling_steps(self) -> int:
        return int(self.cfg.num_inference_steps or self.cfg.num_train_timesteps)

    def compute_loss(self, images, state, action):
        cond = self.condition(images, state)
        target = self.action_norm.normalize(action)
        noise = torch.randn_like(target)
        t = torch.randint(0, self.noise_scheduler.config.num_train_timesteps, (target.shape[0],),
                          device=target.device).long()
        noisy = self.noise_scheduler.add_noise(target, noise, t)
        pred = self.model(noisy, t, cond)
        goal = noise if self.cfg.prediction_type == 'epsilon' else target
        loss = F.mse_loss(pred, goal)
        return loss, dict(ddpm=float(loss.detach()))

    @torch.no_grad()
    def predict(self, images, state, generator=None):
        cond = self.condition(images, state)
        scheduler = self.noise_scheduler
        x = torch.randn((images.shape[0], self.cfg.horizon, self.cfg.action_dim), device=cond.device,
                        dtype=cond.dtype, generator=generator)
        scheduler.set_timesteps(self.sampling_steps, device=cond.device)
        for t in scheduler.timesteps:
            x = scheduler.step(self.model(x, t.to(cond.device), cond), t, x, generator=generator).prev_sample
        return self.action_norm.unnormalize(x), x


class ACTPolicy(BasePolicy):
    """ACT (DextraVerse ACTImagePolicy, act.yaml): ImageNet-normalized cameras through one ResNet with frozen
    BatchNorm (spatial tokens, no pooling), the normalized state as qpos, a CVAE style encoder over the action chunk in
    training, the DETR decoder with `horizon` queries; loss L1 + kl_weight x KL; inference decodes from the zero
    latent (deterministic)."""
    name = 'act'
    backbone_prefix = 'model.backbone.'

    def __init__(self, cfg: PolicyConfig, init_weights=None):
        super().__init__(cfg)
        transformer = Transformer(d_model=cfg.act_hidden_dim, nhead=cfg.nheads, num_encoder_layers=cfg.enc_layers,
                                  num_decoder_layers=cfg.dec_layers, dim_feedforward=cfg.dim_feedforward,
                                  dropout=cfg.dropout, return_intermediate_dec=False)
        self.model = DETRVAE(build_backbone(cfg.backbone, hidden_dim=cfg.act_hidden_dim, weights=init_weights),
                             transformer,
                             build_style_encoder(cfg.act_hidden_dim, cfg.nheads, cfg.dim_feedforward, cfg.enc_layers,
                                                 cfg.dropout),
                             qpos_dim=cfg.state_dim, action_dim=cfg.action_dim, num_queries=cfg.horizon,
                             latent_dim=cfg.latent_dim)
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1), persistent=False)

    def compute_loss(self, images, state, action):
        target = self.action_norm.normalize(action)
        a_hat, (mu, logvar) = self.model(self.state_norm.normalize(state), (images - self.mean) / self.std,
                                         actions=target)
        l1 = F.l1_loss(a_hat, target)
        kl = kl_divergence(mu, logvar)
        return l1 + self.cfg.kl_weight * kl, dict(l1=float(l1.detach()), kl=float(kl.detach()))

    @torch.no_grad()
    def predict(self, images, state, generator=None):  # noqa: ARG002 - deterministic (zero latent)
        a_hat, _ = self.model(self.state_norm.normalize(state), (images - self.mean) / self.std)
        return self.action_norm.unnormalize(a_hat), a_hat


class ODEPolicy(BasePolicy):
    """ODE policy as ODE Policy's G1 port (`SonicLatentODE`): the body part b of the action row (the first
    ode_body_dim columns; G1 the SONIC motion token 64) is integrated with Euler, one row per unit of time,
    b_{k+1} = b_k + field_scale * f(b_k, s | c), from b_0 = the body row before the chunk; the remaining columns (G1:
    the measured DFX6 12) are decoded from c for every row (linear, SiLU, linear; continuous, no sigmoid). c =
    Linear(LayerNorm(image features)): one ResNet18 per view (ODE Policy's encoder, in place of the G1 port's GR00T
    reader); the state enters the field only, never the condition or the hands.

    Normalization (the G1 port's): per-dimension q01 / q99 of the training rows to [-1, 1], the UNIT_RANGE columns
    (DFX6) fixed at [0, 1], constant dimensions shifted to 0, clipped to [-5, 5]; the executed body row at inference is
    not clipped (a carried endpoint may leave the interval). Start: training teacher-forces b_0 = the recorded body row
    t-1, the normalized-zero BOS at an episode's first frame; execution starts from the body part of the row executed
    at t-1 (the interface's past_actions[-1]), BOS without one. Loss: masked MSE in normalized units (rows past the
    episode's end left out), body and hands weighted by their widths. The ODE head runs in FP32 (the encoder under the
    caller's autocast). Deterministic; no start perturbation (the G1 port's).

    extended ODE recipe (extra.ode, ODE_EXTENDED): the state goes to the condition instead of the field, the hands join the ODE
    state (clamped, carried from the executed row), field scale 0.05, body-only dropout 0.3, the training start
    perturbation; see ODE_EXTENDED."""
    name = 'ode_mlp'
    field_arch = 'mlp'
    backbone_prefix = 'obs_encoder.rgb.'
    lead_rows = 1
    CLIP = 5.0

    def __init__(self, cfg: PolicyConfig, init_weights=None):
        super().__init__(cfg)
        if cfg.ode_body_dim is None or not 0 < cfg.ode_body_dim <= cfg.action_dim:
            raise ValueError(f'ode_body_dim must be in 1..{cfg.action_dim}, got {cfg.ode_body_dim}')
        body, hands = cfg.ode_body_dim, cfg.action_dim - cfg.ode_body_dim
        self.ode = ode_settings(cfg)  # None: the earlier recipe (unchanged); else extended ODE recipe (ODE_EXTENDED)
        encoder_settings(cfg)  # extra.encoder 'act': ImageNet weights + frozen BatchNorm, the ImageNet mean / std
        # below (ImageStateEncoder) already; checked to be consistent with backbone_weights / backbone_norm
        self.obs_encoder = ImageStateEncoder(cfg.n_cameras, 0, backbone=cfg.backbone, weights=init_weights,
                                             norm=cfg.backbone_norm, shared=False)  # images only
        self.context_norm = nn.LayerNorm(self.obs_encoder.feature_dim)
        if self.ode is not None:
            rec = self.ode
            cond_in = self.obs_encoder.feature_dim + (cfg.state_dim if rec['cond_state'] else 0)
            self.cond_net = nn.Sequential(nn.Linear(cond_in, cfg.ode_cond_dim), nn.SiLU(),
                                          nn.Linear(cfg.ode_cond_dim, cfg.ode_cond_dim))
            dim = cfg.action_dim if rec['hands_in_ode'] else body
            self.field = VectorField(cfg.ode_cond_dim, cfg.state_dim if rec['field_state'] else 0, cfg.ode_width,
                                     cfg.ode_layers, dim, dim, dropout=rec['dropout'])
            if not rec['hands_in_ode'] and hands:
                self.hand_hidden = nn.Linear(cfg.ode_cond_dim, cfg.ode_cond_dim)
                self.hand_output = nn.Linear(cfg.ode_cond_dim, cfg.horizon * hands)
            else:
                self.hand_output = None
            return
        self.context_proj = nn.Linear(self.obs_encoder.feature_dim, cfg.ode_cond_dim)
        if self.field_arch == 'dit':
            self.field = DiTVectorField(cfg.ode_cond_dim, cfg.state_dim, cfg.ode_dit_hidden, cfg.ode_dit_layers, body,
                                        body, num_heads=cfg.ode_dit_heads, n_tokens=cfg.ode_dit_tokens)
        else:
            self.field = VectorField(cfg.ode_cond_dim, cfg.state_dim, cfg.ode_width, cfg.ode_layers, body, body)
        self.hand_hidden = nn.Linear(cfg.ode_cond_dim, cfg.ode_cond_dim)
        self.hand_output = nn.Linear(cfg.ode_cond_dim, cfg.horizon * hands) if hands else None

    def fit_normalizers(self, stats: dict):
        """The G1 port's bounds: q01 / q99 (from stats, else min / max), the stats' unit_dims fixed at [0, 1]. A range-normalized
        policy: its extra.norm record (built from the same q01 / q99 bounds, the hands at their physical range)."""
        if fit_range_normalizers(self):
            return
        for key, norm in (('state', self.state_norm), ('action', self.action_norm)):
            entry = stats[key]
            lo = torch.as_tensor(entry.get('q01', entry['min']), dtype=torch.float64).clone()
            hi = torch.as_tensor(entry.get('q99', entry['max']), dtype=torch.float64).clone()
            unit = torch.as_tensor(entry.get('unit_dims', []), dtype=torch.long)
            lo[unit], hi[unit] = 0.0, 1.0
            norm.fit(lo, hi)

    @property
    def sampling_steps(self) -> int:
        """Euler steps (field calls) per query."""
        return int(self.cfg.horizon)

    def features(self, images):
        return self.obs_encoder(images, images.new_zeros(images.shape[0], 0))

    def head(self, features, s, b0, n_steps):
        """FP32: (body path (B, n_steps, body), hands (B, n_steps, hands)) in normalized units."""
        cfg = self.cfg
        if self.ode is not None:
            return self._head_extended(features, s, b0, n_steps)
        c = self.context_proj(self.context_norm(features.float()))
        film = self.field.precompute(c)  # c is fixed over the chunk
        b, path = b0, []
        for _ in range(n_steps):  # Euler, dt = one row
            b = b + cfg.ode_field_scale * self.field(b, s, c, film)
            path.append(b)
        path = torch.stack(path, dim=1)
        hands = cfg.action_dim - cfg.ode_body_dim
        if not hands:
            return path, path[..., :0]
        out = self.hand_output(F.silu(self.hand_hidden(c))).view(c.shape[0], cfg.horizon, hands)
        return path, out[:, :n_steps]

    @property
    def ode_dim(self) -> int:
        """Width of the ODE state: the body part, or (extended recipe, hands_in_ode) the whole action row."""
        return self.cfg.action_dim if self.ode is not None and self.ode['hands_in_ode'] else self.cfg.ode_body_dim

    def _head_extended(self, features, s, a0, n_steps):
        """extended ODE recipe (ODE_EXTENDED): FP32 (body path, hands) in normalized units; a0 is the start of the ODE state."""
        cfg, rec, body = self.cfg, self.ode, self.cfg.ode_body_dim
        f = self.context_norm(features.float())
        c = self.cond_net(torch.cat([f, s], dim=-1) if rec['cond_state'] else f)
        sf = s if rec['field_state'] else s[..., :0]
        film = self.field.precompute(c)
        self.field.reset_dropout()  # one mask per sample for this chunk (training only)
        drop_first = body if rec['dropout_body_only'] and self.ode_dim > body else None
        clamp = float(rec['hand_clamp'] or 0)
        a, path = a0, []
        for _ in range(n_steps):  # Euler, dt = one row
            a = a + rec['field_scale'] * self.field(a, sf, c, film, drop_first=drop_first)
            if clamp and self.ode_dim > body:  # the hand state within its physical range (grip_clamp)
                a = torch.cat([a[..., :body], a[..., body:].clamp(-clamp, clamp)], dim=-1)
            path.append(a)
        path = torch.stack(path, dim=1)
        if self.ode_dim > body:
            return path[..., :body], path[..., body:]
        if self.hand_output is None:
            return path, path[..., :0]
        out = self.hand_output(F.silu(self.hand_hidden(c))).view(c.shape[0], cfg.horizon, -1)
        return path, out[:, :n_steps]

    def _perturb_start(self, a0, target):
        """extended ODE recipe, training: with probability perturb_prob the body start moves by N(0, perturb_std physical)
        and the body targets by that offset x perturb_decay^k at row k = 1..H (ODE Policy compute_loss)."""
        rec, body = self.ode, self.cfg.ode_body_dim
        if not self.training or not rec['perturb_prob'] or not rec['perturb_std']:
            return a0, target
        std = float(rec['perturb_std']) * self.action_norm.scale[:body].abs()
        std = torch.where(self.action_norm.const_mask[:body], torch.zeros_like(std), std)
        on = (torch.rand(a0.shape[0], 1, device=a0.device) < float(rec['perturb_prob'])).to(a0.dtype)
        delta = torch.randn(a0.shape[0], body, device=a0.device, dtype=a0.dtype) * std * on
        decay = float(rec['perturb_decay']) ** torch.arange(1, target.shape[1] + 1, device=a0.device, dtype=a0.dtype)
        a0 = torch.cat([a0[:, :body] + delta, a0[:, body:]], dim=-1)
        target = torch.cat([target[..., :body] + delta[:, None, :] * decay[None, :, None], target[..., body:]], dim=-1)
        return a0, target

    def compute_loss(self, images, state, action, valid=None):
        cfg = self.cfg
        H, body = cfg.horizon, cfg.ode_body_dim
        if action.shape[1] != H + 1:
            raise ValueError(f'the ODE policy trains on the row before + {H} rows, got {action.shape[1]} rows')
        valid = torch.ones(action.shape[:2], device=action.device) if valid is None else valid.to(action.device)
        features = self.features(images)
        with torch.autocast(device_type=images.device.type, enabled=False):
            s = self.state_norm.normalize(state.float()).clamp(-self.CLIP, self.CLIP)
            nact = self.action_norm.normalize(action.float()).clamp(-self.CLIP, self.CLIP)
            b0 = nact[:, 0, :self.ode_dim] * valid[:, :1].float()  # BOS (normalized zero) at an episode's first frame
            target, mask = nact[:, 1:], valid[:, 1:, None].float()
            if self.ode is not None:
                b0, target = self._perturb_start(b0, target)
            path, hands = self.head(features, s, b0, H)

            def masked(pred, goal):
                m = mask.expand_as(goal)
                return ((pred - goal).square() * m).sum() / m.sum().clamp_min(1)

            body_loss = masked(path, target[..., :body])
            hand_loss = masked(hands, target[..., body:]) if hands.shape[-1] else body_loss.new_zeros(())
            loss = (body * body_loss + (cfg.action_dim - body) * hand_loss) / cfg.action_dim
        return loss, dict(body=float(body_loss.detach()), hand=float(hand_loss.detach()))

    @torch.no_grad()
    def predict(self, images, state, generator=None, previous=None, has_previous=None):  # noqa: ARG002
        """previous: (B, action_dim) physical, the row executed at t-1 (its body part is the start); None, or a False
        in has_previous (B,), starts from the BOS."""
        cfg = self.cfg
        features = self.features(images)
        with torch.autocast(device_type=images.device.type, enabled=False):
            s = self.state_norm.normalize(state.float()).clamp(-self.CLIP, self.CLIP)
            b0 = features.new_zeros(images.shape[0], self.ode_dim, dtype=torch.float32)
            if previous is not None:
                start = self.action_norm.normalize(previous.to(device=images.device, dtype=torch.float32))
                keep = (torch.ones(images.shape[0], device=images.device) if has_previous is None else
                        has_previous.to(images.device).float())
                b0 = start[:, :self.ode_dim] * keep[:, None]  # unclipped carry (extended recipe: the hands too)
            path, hands = self.head(features, s, b0, cfg.horizon)
            raw = torch.cat([path, hands], dim=-1)
        return self.action_norm.unnormalize(raw), raw


class ODEDiTPolicy(ODEPolicy):
    """ODE-DiT: the ODE policy with ODE Policy's DiT (adaLN) vector field (ode_dit.yaml) over [b, s]."""
    name = 'ode_dit'
    field_arch = 'dit'


from .flash import FlashPolicy  # noqa: E402 - FLASH (flash.py) builds on this module's Normalizer and nets.py
from .fm_dit_flash import FMDiTFlashPolicy  # noqa: E402 - FM-DiT (FLASH) (FLASH-Policy's FM-DiT) builds on flash.py's networks

POLICIES = {cls.name: cls for cls in (FMDiTPolicy, DPPolicy, ACTPolicy, FlashPolicy, ODEPolicy, ODEDiTPolicy,
                                      FMDiTFlashPolicy)}
LABELS = {'fm_dit': 'FM-DiT', 'dp': 'DP (DDPM-DiT)', 'act': 'ACT', 'flash': 'FLASH', 'ode_mlp': 'ODE-MLP',
          'ode_dit': 'ODE-DiT', 'fm_dit_flash': 'FM-DiT (FLASH)'}


def build_policy(cfg: PolicyConfig | dict, pretrained: bool = True) -> BasePolicy:
    """The policy of `cfg`; pretrained=True initializes the backbone from cfg.backbone_weights (training),
    False builds the same structure with random weights (a checkpoint load, which must not download anything)."""
    cfg = cfg if isinstance(cfg, PolicyConfig) else PolicyConfig.from_dict(cfg)
    if cfg.policy not in POLICIES:
        raise KeyError(f'unknown baseline {cfg.policy!r}; one of {sorted(POLICIES)}')
    cfg = replace(cfg)  # a copy (resolved backbone_norm)
    return POLICIES[cfg.policy](cfg, init_weights=cfg.backbone_weights if pretrained else None)
