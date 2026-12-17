"""FLASH (Bai et al., "FLASH: Efficient Visuomotor Policy via Sparse Sampling", NeurIPS 2026) behind the baselines
contract: history-to-future polynomial flow matching with a DiT backbone and one Euler step at inference.

Ported from NTUMARS/FLASH-Policy @ f47e490 (Apache-2.0): `roboverse_learn/il/policies/flash/flash_policy.py`
(`FlashDiTImagePolicy`: basis, least-squares and Tikhonov history fits, KKT C1 boundary constraint, loss, sampler),
`utils/models/flow_net.py` + `policies/dp/models/diffusion/positional_embedding.py` (the DiT and its torchtune RoPE,
which differs from the DextraVerse RoPE of nets.py), `utils/vision/multi_image_obs_encoder.py` (one ResNet18 per
camera, GroupNorm, ImageNet normalization of the range-normalized image) and `configs/policy_config/flash.yaml` +
`configs/train_config/default_train.yaml` (the defaults below). Architecture, initialization and loss are unchanged.

What the humanoid interface changes (recorded in every checkpoint's config):

- **Action space and history.** FLASH fits its flow start to the measured history of the action quantity (Franka
  joint positions). The G1 action76 is the SONIC motion token (64, a latent with no measured counterpart) plus the
  measured INSPIRE openings (12). The history is therefore the *executed* action rows - the token sent at each frame
  and the opening measured at it, the interface's `past_actions` - ending one frame before the query (row t-1: the
  token of frame t is what the policy is asked for). Training reads the same dataset rows. `n_history` points at the
  sampling stride; rows before the episode start repeat its first row (FLASH's edge padding).
- **Episode start (`first_history`).** With no executed row at all (the episode's first frame, the
  first query of a rollout) upstream still has a history: its dataset pads the n_obs_steps window with the first
  frame and its runner repeats the first observation. `'frame0'` (the default of every new training) does the same:
  the history is one row h0 replicated over the n_history points (has_history True), built from the frame's
  OBSERVATION only (never the anchor's own action row): every history value that the state measures is taken from
  the state (`first_history_state`: its index in the contract's state; G1 the measured DFX6 = state44[29:41], H2
  action75 = observation.state75 matched by joint name, data.first_history_layout), and the value that nothing
  measures (the G1 SONIC token) is a fixed start (`first_history_value`: the element-wise median of the frame-0
  tokens of the training episodes, computed once by train.py). Both lists are recorded in the checkpoint's config, and
  the deployment (runtime.BaselinePolicy.start_history, used by the G1 and H2 adapters) builds the same h0 from the
  first query's measured state. A checkpoint whose config has no `first_history` (every FLASH checkpoint trained
  earlier) is `'zero'`: no row means has_history False and the flow starts from the zero coefficients, in
  training as at deployment, exactly as it was trained and evaluated.
- **Sampling stride.** The model's points are `stride` dataset frames apart (30 Hz data: stride 2 = 67 ms, the paper's
  4 x 15 ms = 60 ms). Every dataset frame is an anchor (FLASH's converter keeps only every stride-th frame: one phase
  of the same sparse data).
- **Observation.** The current ego_view and chest frames and state44 condition the DiT (n_obs 1); FLASH's 8-frame
  observation history is not rendered by the benchmark runners. state44 is the low-dim encoder input as agent_pos is.
- **Output.** The polynomial is evaluated at every 30 Hz frame from the anchor (`rows` rows, row 0 = the query frame):
  the rows the runners record as executed (the next query's history, as in training). The
  adapters also return the polynomial itself (`physical_polynomial`) and the runners evaluate it at the downstream
  controller's rate, as upstream's runner resamples it at the simulator's control rate (evaluation/control_rate.py:
  H2 every 500 Hz physics step, with the analytic derivative as the arm velocity feed-forward; G1 every 20 ms SONIC /
  INSPIRE control period, where the interface has no velocity channel). A deploy entry with `execution: frame_rate`
  keeps the per-frame execution of the evaluations before.
- Polynomial fits run in float32 outside autocast (FLASH runs them inside its bf16 autocast); the encoder and the
  DiT run under the trainer's bf16 autocast as upstream.
- The augmentation replaces the native image augmentation (FLASH's random_crop is configured but inert without
  crop_shape).
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from .nets import IMAGENET_MEAN, IMAGENET_STD, Mlp, SinusoidalPosEmb, replace_batchnorm_with_groupnorm

# configs/policy_config/flash.yaml (+ default_runner.yaml horizon 16 / n_obs 8 / n_action 8) stride 2
FLASH_DEFAULTS = dict(stride=2, n_history=8, n_action=8, rows=16, poly_order=6, fit_pad=1, boundary_constraint=True,
                      poly_prefix=1, poly_suffix=1, history_noise_std=0.5, history_reg_lambda=0.1,
                      consistency_weight=1.0, solver='euler',
                      # the history at the episode start (module docstring): 'frame0' (new trainings)
                      # or 'zero'; train.py fills the frame-0 row's sources (one entry per action value: the state
                      # index it is read from, -1 for a fixed value) and its fixed values (0 where read from the state)
                      first_history='frame0', first_history_state=None, first_history_value=None)
FIRST_HISTORY = ('frame0', 'zero')
# PolicyConfig fields of a FLASH run (flash.yaml + default_train.yaml): DiT 512 x 4 x 8, dropout 0, time embedding
# 256, one inference step, ResNet18 from scratch with GroupNorm, one per camera
FLASH_POLICY_FIELDS = dict(hidden_dim=512, num_layers=4, num_heads=8, mlp_ratio=4.0, dropout=0.0, time_embed_dim=256,
                           num_inference_steps=1, backbone='resnet18', backbone_weights=None, backbone_norm='group')


def flash_settings(cfg) -> dict:
    """The FLASH settings of a PolicyConfig (cfg.extra['flash'] over the defaults); unknown keys are an error."""
    given = dict((cfg.extra or {}).get('flash', {}))
    unknown = sorted(set(given) - set(FLASH_DEFAULTS))
    if unknown:
        raise KeyError(f'unknown FLASH settings {unknown}; known: {sorted(FLASH_DEFAULTS)}')
    out = dict(FLASH_DEFAULTS, **given)
    if 'first_history' not in given:  # an older checkpoint: the zero start it was trained with
        out['first_history'] = 'zero'
    if out['solver'] not in ('euler', 'midpoint'):
        raise ValueError(f"solver {out['solver']!r}")
    if out['poly_prefix'] is None or int(out['poly_prefix']) < 0:
        raise ValueError('this port implements poly_prefix >= 0 (flash.yaml: 1)')
    if out['first_history'] not in FIRST_HISTORY:
        raise ValueError(f"first_history {out['first_history']!r}, expected one of {FIRST_HISTORY}")
    if out['first_history'] == 'frame0':
        index, value = out['first_history_state'], out['first_history_value']
        if index is None or value is None or len(index) != len(value):
            raise ValueError("first_history 'frame0' needs first_history_state and first_history_value of the same "
                             'length (train.py fills them from the dataset)')
    return out


def first_history_source(settings: dict):
    """(state index (Da,) int64, fixed value (Da,) float32) of the frame-0 history row of a 'frame0' FLASH, else
    None ('zero')."""
    if settings['first_history'] != 'frame0':
        return None
    return (np.asarray(settings['first_history_state'], np.int64),
            np.asarray(settings['first_history_value'], np.float32))


def first_history_row(source, state) -> np.ndarray:
    """h0 (Da,) float32: the history row of a frame with no executed row before it, from that frame's state: value d
    is state[index[d]], or the fixed value[d] where index[d] is -1."""
    index, value = source
    state = np.asarray(state, np.float32).reshape(-1)
    if index.max(initial=-1) >= len(state):
        raise ValueError(f'first_history_state reads state index {int(index.max())}, the state has {len(state)}')
    return np.where(index >= 0, state[np.maximum(index, 0)], value).astype(np.float32)


# --- networks: utils/models/flow_net.py and positional_embedding.py of FLASH-Policy ------------------------------
class RotaryPosEmbFlash(nn.Module):
    """torchtune RoPE as FLASH builds it: `dim` = the model width, its dim/2 frequencies split over the heads, pairs
    interleaved (x[..., 0::2], x[..., 1::2])."""

    def __init__(self, dim: int, max_seq_len: int = 256, base: int = 10_000):
        super().__init__()
        self.dim, self.base, self.max_seq_len = dim, base, max_seq_len
        theta = 1.0 / (base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        self.register_buffer('theta', theta, persistent=False)
        seq_idx = torch.arange(max_seq_len, dtype=theta.dtype)
        idx_theta = torch.einsum('i, j -> ij', seq_idx, theta).float()
        self.register_buffer('cache', torch.stack([torch.cos(idx_theta), torch.sin(idx_theta)], dim=-1),
                             persistent=False)

    def forward(self, x):  # x: (B, heads, S, head_dim)
        x = x.permute(0, 2, 1, 3)
        B, S, heads, head_dim = x.size()
        rope = self.cache[:S].view(1, S, heads, head_dim // 2, 2)
        xs = x.float().reshape(*x.shape[:-1], head_dim // 2, 2)
        out = torch.stack([xs[..., 0] * rope[..., 0] - xs[..., 1] * rope[..., 1],
                           xs[..., 1] * rope[..., 0] + xs[..., 0] * rope[..., 1]], -1)
        return out.flatten(3).permute(0, 2, 1, 3).type_as(x)


class FlashAttention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, attn_drop=0.0, proj_drop=0.0, max_seq_len=256, qk_norm=True):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.attn_drop = attn_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.rope = RotaryPosEmbFlash(dim, max_seq_len=max_seq_len)

    def forward(self, x):
        B, S, C = x.shape
        q, k, v = self.qkv(x).reshape(B, S, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = self.rope(self.q_norm(q)), self.rope(self.k_norm(k))
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, S, C)))


class FlashAdaLNBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, dropout=0.0, max_seq_len=256):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = FlashAttention(dim, num_heads=num_heads, attn_drop=dropout, proj_drop=dropout,
                                   max_seq_len=max_seq_len)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=lambda: nn.GELU(approximate='tanh'), drop=0)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.dim = dim
        nn.init.constant_(self.ada_ln[-1].weight, 0)
        nn.init.constant_(self.ada_ln[-1].bias, 0)

    def forward(self, x, t, c):
        B = x.shape[0]
        gamma1, gamma2, scale1, scale2, shift1, shift2 = self.ada_ln(F.silu(t + c)).view(B, 6, 1, self.dim).unbind(1)
        x = x + self.attn(self.norm1(x).mul(scale1.add(1)).add_(shift1)).mul_(gamma1)
        return x + self.mlp(self.norm2(x).mul(scale2.add(1)).add_(shift2)).mul_(gamma2)


class FlashFlowTransformer(nn.Module):
    """FLASH's FlowTransformer: AdaLN DiT over the C coefficient rows (tokens of width action_dim)."""

    def __init__(self, input_dim, condition_dim, hidden_dim, output_dim, num_layers, num_heads, mlp_ratio=4.0,
                 dropout=0.1, time_embed_dim=256, max_seq_len=256):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.time_embed = nn.Sequential(SinusoidalPosEmb(time_embed_dim), nn.Linear(time_embed_dim, time_embed_dim * 4),
                                        nn.Mish(), nn.Linear(time_embed_dim * 4, hidden_dim))
        self.cond_embed = nn.Linear(condition_dim, hidden_dim)
        self.transformer_blocks = nn.ModuleList(
            [FlashAdaLNBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio, dropout=dropout, max_seq_len=max_seq_len)
             for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, output_dim)

        def basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(basic_init)
        nn.init.normal_(self.time_embed[1].weight, std=0.02)
        nn.init.normal_(self.time_embed[3].weight, std=0.02)

    def forward(self, x, t, global_cond):
        if not torch.is_tensor(t):
            t = torch.tensor(t, device=x.device)
        if t.ndim == 0:
            t = t.expand(x.shape[0])
        x = self.input_proj(x)
        t = self.time_embed(t)
        c = self.cond_embed(global_cond)
        for block in self.transformer_blocks:
            x = block(x, t, c)
        return self.out_proj(self.norm(x))


class FlashObsEncoder(nn.Module):
    """FLASH's MultiImageObsEncoder (share_rgb_model False, use_group_norm, imagenet_norm, no resize / crop): one
    torchvision ResNet (classifier removed) per camera, every copy deep-copied from one initialization, BatchNorm
    replaced by GroupNorm(C // 16) after the copy; each [0, 1] image goes through FLASH's range normalizer (x 2 - 1)
    and then torchvision's ImageNet Normalize, as upstream composes them. Output: the cameras' pooled features in the
    contract's camera order, then the normalized state. (B, n_cameras * 512 + state_dim).

    style 'act' (experimental, train.py --encoder act, extra.encoder; policies.ENCODER_ACT): ACT's encoder in the same
    one-ResNet-per-camera structure: each ResNet from `weights` (IMAGENET1K_V1) with BatchNorm frozen at the
    pretrained statistics (nets.get_resnet norm 'frozen_bn'), the [0, 1] image normalized with the ImageNet mean / std
    only (the statistics the weights were trained with; the default composition above feeds them (2x - 1 - mean) / std,
    which a from-scratch GroupNorm network absorbs but pretrained BatchNorm statistics do not)."""

    def __init__(self, n_cameras, state_dim, backbone='resnet18', weights=None, style='flash'):
        super().__init__()
        if style == 'act':
            from .nets import get_resnet
            self.rgb = nn.ModuleList([get_resnet(backbone, weights=weights, norm='frozen_bn')
                                      for _ in range(n_cameras)])
        elif style == 'flash':
            base = getattr(torchvision.models, backbone)(weights=weights)
            base.fc = nn.Identity()
            self.rgb = nn.ModuleList([replace_batchnorm_with_groupnorm(copy.deepcopy(base))
                                      for _ in range(n_cameras)])
        else:
            raise ValueError(f"encoder style {style!r}: 'flash' or 'act'")
        self.style = style
        self.n_cameras, self.state_dim = int(n_cameras), int(state_dim)
        self.register_buffer('mean', torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(IMAGENET_STD).view(1, 3, 1, 1), persistent=False)
        self.feature_dim = self.n_cameras * (512 if backbone in ('resnet18', 'resnet34') else 2048) + self.state_dim

    def forward(self, images, state):
        """images (B, n_cameras, 3, H, W) in [0, 1]; state (B, state_dim) normalized."""
        x = images * 2.0 - 1.0 if self.style == 'flash' else images  # get_image_range_normalizer: [0, 1] -> [-1, 1]
        feats = [net((x[:, i] - self.mean) / self.std) for i, net in enumerate(self.rgb)]
        return torch.cat([*feats, state], dim=-1)


# --- the policy ---------------------------------------------------------------------------------------------------
def legendre_basis(s: torch.Tensor, degree: int):
    """Shifted Legendre basis on s in [0, 1] and its first / second derivatives (FLASH's _build_legendre_basis)."""
    x = 2 * s - 1
    H, C = len(s), degree + 1
    P = torch.zeros(H, C, dtype=s.dtype)
    dP = torch.zeros(H, C, dtype=s.dtype)
    d2P = torch.zeros(H, C, dtype=s.dtype)
    P[:, 0] = 1.0
    if C > 1:
        P[:, 1] = x
        dP[:, 1] = 1.0
    for n in range(1, C - 1):
        P[:, n + 1] = ((2 * n + 1) * x * P[:, n] - n * P[:, n - 1]) / (n + 1)
        dP[:, n + 1] = ((2 * n + 1) * (P[:, n] + x * dP[:, n]) - n * dP[:, n - 1]) / (n + 1)
        d2P[:, n + 1] = ((2 * n + 1) * (2 * dP[:, n] + x * d2P[:, n]) - n * d2P[:, n - 1]) / (n + 1)
    return P, 2 * dP, 4 * d2P


def history_rows(rows, valid, stride: int, n_history: int, first_row=None):
    """The FLASH history of one query from its executed rows.

    rows (N, D) and valid (N,): consecutive frames ending at the frame before the query (row N - 1 = t - 1), a valid
    contiguous suffix (the interface's past_actions / history_valid; the dataset's rows before an anchor). Returns
    (history (n_history, D) float32 at frames t-1-(n_history-1-j)*stride, has_history bool): a point before the first
    valid row repeats that row (FLASH's edge padding). With no valid row: `first_row` (D,) given (a 'frame0' FLASH:
    first_history_row of the query frame) -> that row at every point, has_history True; else has_history False (the
    zero start of a 'zero' FLASH)."""
    rows = np.asarray(rows, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool).reshape(-1)
    span = (n_history - 1) * stride + 1
    if len(rows) < span or len(valid) != len(rows):
        raise ValueError(f'need >= {span} history rows (stride {stride} x {n_history} points), got {rows.shape}')
    if not valid.any():
        if first_row is not None:
            first_row = np.asarray(first_row, np.float32).reshape(-1)
            if first_row.shape != (rows.shape[1],) or not np.isfinite(first_row).all():
                raise ValueError(f'first_row {first_row.shape}: expected {rows.shape[1]} finite values')
            return np.repeat(first_row[None], n_history, axis=0), True
        return np.zeros((n_history, rows.shape[1]), np.float32), False
    first = int(np.argmax(valid))
    if not valid[first:].all():
        raise ValueError('history_valid must be a contiguous suffix')
    idx = len(rows) - 1 - (n_history - 1 - np.arange(n_history)) * stride
    return rows[np.maximum(idx, first)].copy(), True


class FlashPolicy(nn.Module):
    """FLASH (FlashDiTImagePolicy) on the baselines contract.

    Training: compute_loss(images, state, poly, history, has_history) with poly (B, H_ext, Da) the physical action
    rows at the polynomial's extended grid (anchor index fit_pad + poly_prefix, `stride` frames apart, clamped at the
    episode's ends), history (B, n_history, Da) from history_rows (at an episode start: first_history_row
    replicated for 'frame0', the zero start for 'zero'). Inference: predict(images, state, history,
    has_history) -> the physical (B, rows, Da) chunk at 30 Hz from the query frame, and the normalized coefficients."""
    name = 'flash'
    backbone_prefix = 'obs_encoder.rgb.'

    def __init__(self, cfg, init_weights=None):
        super().__init__()
        from .policies import encoder_settings, make_normalizers
        self.cfg = cfg
        make_normalizers(self, cfg)  # default Normalizer, or RangeNormalizer with extra.norm (normalization.py)
        f = self.flash = flash_settings(cfg)
        self.stride, self.n_history, self.n_action = int(f['stride']), int(f['n_history']), int(f['n_action'])
        self.rows, self.poly_order, self.fit_pad = int(f['rows']), int(f['poly_order']), int(f['fit_pad'])
        self.prefix, self.suffix = int(f['poly_prefix']), int(f['poly_suffix'])
        self.boundary_constraint = bool(f['boundary_constraint'])
        self.history_noise_std = float(f['history_noise_std'])
        self.history_reg_lambda = float(f['history_reg_lambda'])
        self.consistency_weight = float(f['consistency_weight'])
        self.solver = f['solver']
        self.first_history = f['first_history']
        self.first_history_source = first_history_source(f)  # None for a 'zero' FLASH
        if self.first_history_source is not None and len(self.first_history_source[0]) != cfg.action_dim:
            raise ValueError(f'first_history_state has {len(self.first_history_source[0])} entries, the action '
                             f'{cfg.action_dim}')
        if cfg.horizon != self.rows:
            raise ValueError(f'PolicyConfig.horizon {cfg.horizon} must equal the FLASH output rows {self.rows}')
        C = self.num_coeff = self.poly_order + 1
        H_poly = self.H_poly = self.prefix + self.n_action + self.suffix
        H_ext = self.H_ext = H_poly + 2 * self.fit_pad
        self.anchor = self.fit_pad + self.prefix  # anchor index in the extended grid
        last_dense = (self.rows - 1) / self.stride
        if self.prefix + last_dense > H_poly - 1 + 1e-9:
            raise ValueError(f'{self.rows} rows at stride {self.stride} reach past the fitted polynomial')

        s_ext = torch.linspace(0.0, 1.0, H_ext, dtype=torch.float64)
        s_mid = s_ext[self.fit_pad:self.fit_pad + H_poly] if self.fit_pad > 0 else s_ext
        eval_ext, d1_ext, _ = legendre_basis(s_ext, self.poly_order)
        StS = eval_ext.T @ eval_ext
        lstsq = torch.linalg.solve(StS, eval_ext.T)
        eval_mid, _, _ = legendre_basis(s_mid, self.poly_order)
        coeff_scale = torch.norm(lstsq, dim=1).clamp(min=1e-8)
        self.register_buffer('_lstsq_matrix', lstsq.float())
        self.register_buffer('_coeff_scale', coeff_scale.float().view(1, -1, 1))
        # history fit (flash_policy.py, poly_prefix branch): the first n_history rows of the core grid, Tikhonov
        S_hist = eval_mid.double() if H_poly == self.n_history else eval_mid[:self.n_history, :].double()
        StS_hist = S_hist.T @ S_hist
        if self.history_reg_lambda > 0:
            StS_hist = StS_hist + self.history_reg_lambda * torch.eye(C, dtype=torch.float64)
        self.register_buffer('_history_lstsq_matrix', torch.linalg.solve(StS_hist, S_hist.T).float())
        if self.boundary_constraint:  # KKT C1 at the execution start and the next window's start
            idx = [self.fit_pad + self.prefix, self.fit_pad + self.prefix + self.n_action]
            if idx[1] >= H_ext:
                raise ValueError(f'bc_overlap {idx[1]} >= H_ext {H_ext}: increase fit_pad')
            A_pos, A_vel = eval_ext[idx, :], d1_ext[idx, :]
            A = torch.cat([A_pos, A_vel], dim=0)
            StS_inv_AT = torch.linalg.solve(StS, torch.eye(C, dtype=torch.float64)) @ A.T
            self.register_buffer('_bc_eval_pos', A_pos.float())
            self.register_buffer('_bc_eval_vel', A_vel.float())
            self.register_buffer('_bc_correction', (StS_inv_AT @ torch.linalg.inv(A @ StS_inv_AT)).float())
            self.register_buffer('_bc_pos_indices', torch.tensor(idx, dtype=torch.long))
        # the 30 Hz output rows: frame k after the anchor sits at grid index anchor + k / stride
        s_dense = torch.tensor([(self.anchor + k / self.stride) / (H_ext - 1) for k in range(self.rows)],
                               dtype=torch.float64)
        self.register_buffer('_dense_eval_matrix', legendre_basis(s_dense, self.poly_order)[0].float())

        self.obs_encoder = FlashObsEncoder(cfg.n_cameras, cfg.state_dim, backbone=cfg.backbone, weights=init_weights,
                                           style='act' if encoder_settings(cfg) else 'flash')
        self.model = FlashFlowTransformer(input_dim=cfg.action_dim, condition_dim=self.obs_encoder.feature_dim,
                                          hidden_dim=cfg.hidden_dim, output_dim=cfg.action_dim,
                                          num_layers=cfg.num_layers, num_heads=cfg.num_heads, mlp_ratio=cfg.mlp_ratio,
                                          dropout=cfg.dropout, time_embed_dim=cfg.time_embed_dim)

    def fit_normalizers(self, stats: dict):
        from .policies import fit_range_normalizers
        if fit_range_normalizers(self):  # extra.norm: the bounds and constants recorded in the config
            return
        self.state_norm.fit(stats['state']['min'], stats['state']['max'])
        self.action_norm.fit(stats['action']['min'], stats['action']['max'])

    @property
    def sampling_steps(self) -> int:
        return int(self.cfg.num_inference_steps or 1)

    @property
    def history_span(self) -> int:
        """Executed rows a query needs: (n_history - 1) * stride + 1."""
        return (self.n_history - 1) * self.stride + 1

    def first_history_row(self, state):
        """h0 (Da,) of a query with no executed row before it, from its physical state ('frame0'); None ('zero')."""
        return None if self.first_history_source is None else first_history_row(self.first_history_source, state)

    def extended_offsets(self) -> np.ndarray:
        """Frame offsets from the anchor of the extended polynomial grid (for the training targets)."""
        return (np.arange(self.H_ext) - self.anchor) * self.stride

    # polynomial operations, float32 and outside autocast ----------------------------------------------------------
    def _to_coeff(self, traj_n):
        return torch.einsum('ch,bhd->bcd', self._lstsq_matrix, traj_n) / self._coeff_scale

    def _history_coeff(self, history, has_history):
        with torch.autocast(history.device.type, enabled=False):
            h = torch.einsum('ch,bhd->bcd', self._history_lstsq_matrix, self.action_norm.normalize(history.float()))
            h = h / self._coeff_scale
            return torch.where(has_history.view(-1, 1, 1).bool(), h, torch.zeros_like(h))

    def _apply_boundary_constraint(self, norm_coeff, traj_n):
        raw = norm_coeff * self._coeff_scale
        idx, H = self._bc_pos_indices, traj_n.shape[1]
        cur_pos = torch.einsum('kc,bcd->bkd', self._bc_eval_pos, raw)
        tgt_pos = traj_n[:, idx, :]
        vel = []
        for i in idx.tolist():
            if i + 1 < H:
                v = (traj_n[:, i + 1] - traj_n[:, i - 1]) * (H - 1) / 2
            elif i >= 2:
                v = (3 * traj_n[:, i] - 4 * traj_n[:, i - 1] + traj_n[:, i - 2]) * (H - 1) / 2
            else:
                v = (traj_n[:, i] - traj_n[:, i - 1]) * (H - 1)
            vel.append(v)
        tgt_vel = torch.stack(vel, dim=1)
        cur_vel = torch.einsum('kc,bcd->bkd', self._bc_eval_vel, raw)
        residual = torch.cat([cur_pos - tgt_pos, cur_vel - tgt_vel], dim=1)
        return (raw - torch.einsum('ck,bkd->bcd', self._bc_correction, residual)) / self._coeff_scale

    def target_coeff(self, poly):
        with torch.autocast(poly.device.type, enabled=False):
            traj_n = self.action_norm.normalize(poly.float())
            coeff = self._to_coeff(traj_n)
            if self.boundary_constraint:
                coeff = self._apply_boundary_constraint(coeff, traj_n)
            return coeff

    def dense_from_coeff(self, norm_coeff):
        """(B, rows, Da) physical actions at the 30 Hz frames from the anchor."""
        with torch.autocast(norm_coeff.device.type, enabled=False):
            raw = norm_coeff.float() * self._coeff_scale
            return self.action_norm.unnormalize(torch.einsum('hc,bcd->bhd', self._dense_eval_matrix, raw))

    def physical_polynomial(self, norm_coeff):
        """The chunk's polynomial in physical units, for control-rate execution (evaluation/control_rate.py; upstream's
        runner `_resample_polynomial`): (B, C, Da) float64 coefficients q with action(s) = sum_c P_c(s) q_c (the
        normalizer is affine and P_0 = 1, so q_0 carries its offset), and the grid of the 30 Hz rows: row k of
        dense_from_coeff is s = s0 + k * ds_per_frame."""
        with torch.autocast(norm_coeff.device.type, enabled=False):
            raw = (norm_coeff.float() * self._coeff_scale).double()
            scale = self.action_norm.scale.double().view(1, 1, -1)
            q = raw / scale
            q[:, 0] = q[:, 0] - (self.action_norm.offset.double() / self.action_norm.scale.double()).view(1, -1)
            const = getattr(self.action_norm, 'const_mask', None)  # RangeNormalizer: values held at the training value
            if const is not None and bool(const.any()):
                q[:, :, const] = 0.0
                q[:, 0, const] = self.action_norm.const_value.double()[const]
        return q, dict(basis='legendre', degree=self.poly_order, s0=self.anchor / (self.H_ext - 1),
                       ds_per_frame=1.0 / (self.stride * (self.H_ext - 1)), rows=self.rows)

    def condition(self, images, state):
        return self.obs_encoder(images, self.state_norm.normalize(state))

    # training and inference ------------------------------------------------------------------------------------------
    def compute_loss(self, images, state, poly, history, has_history):
        target = self.target_coeff(poly)
        hist = self._history_coeff(history, has_history)
        if self.training and self.history_noise_std > 0:
            hist = hist + torch.randn_like(hist) * self.history_noise_std
        cond = self.condition(images, state)
        t = torch.rand(target.shape[0], device=target.device)
        te = t.view(-1, 1, 1)
        x_t = (1 - te) * hist + te * target
        loss_fm = F.mse_loss(self.model(x_t, t, cond).float(), target - hist)
        loss, metrics = loss_fm, dict(fm=float(loss_fm.detach()))
        if self.consistency_weight > 0:
            v0 = self.model(hist, torch.zeros_like(t), cond).float()
            loss_c = F.mse_loss(hist + v0, target)
            loss = loss + self.consistency_weight * loss_c
            metrics['consistency'] = float(loss_c.detach())
        return loss, metrics

    @torch.no_grad()
    def predict_coeff(self, images, state, history, has_history):
        cond = self.condition(images, state)
        x = self._history_coeff(history, has_history)
        times = torch.linspace(0, 1.0, self.sampling_steps + 1)
        for i in range(self.sampling_steps):
            t0 = times[i].view(1).expand(x.shape[0]).to(x.device)
            t1 = times[i + 1].view(1).expand(x.shape[0]).to(x.device)
            dt = (t1 - t0).view(-1, 1, 1)
            if self.solver == 'euler':
                x = x + dt * self.model(x, t0, cond).float()
            else:
                x_mid = x + self.model(x, t0, cond).float() * dt / 2
                x = x + dt * self.model(x_mid, t0 + (t1 - t0) / 2, cond).float()
        return x

    @torch.no_grad()
    def predict(self, images, state, history, has_history, generator=None):  # noqa: ARG002 - deterministic
        coeff = self.predict_coeff(images, state, history, has_history)
        return self.dense_from_coeff(coeff), coeff
