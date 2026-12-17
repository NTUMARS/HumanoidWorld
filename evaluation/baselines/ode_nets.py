"""Vector fields of the ODE policy baselines (ODE-MLP, ODE-DiT).

Ported from ODE Policy (Jindou Jia et al., https://github.com/NTUMARS/ODE-POLICY, branch main @cea26d94, Apache-2.0):
`ode_policy/policies/ode/ode_image_policy.py` (`_FiLMLayer`, `VectorField`, `DiTVectorField`) and the DiT parts it
uses, `ode_policy/utils/models/flow_net.py` (`Attention`, `AdaLNBlock`), `ode_policy/utils/models/layers.py` (`Mlp`)
and `ode_policy/policies/dp/models/diffusion/positional_embedding.py` (`RotaryPosEmb`, torchtune's interleaved RoPE
over the full width, which differs from the DextraVerse RoPE of nets.py). Architectures and initializations are
unchanged. The body-only dropout pass (`drop_first`) is used by the extended ODE recipe only (policies.ODE_EXTENDED, ODE Policy
a17ef60 `field_dropout_pose`), where the hands are part of the ODE state.

Both fields are autonomous (no time input): f(a, s | c) depends only on where the action state `a` is, the
proprioception `s` (when the field reads it) and the per-chunk condition `c`; the output layer starts at zero, so an
untrained policy holds its start action.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FiLMLayer(nn.Module):
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.lin = nn.Linear(dim, dim)
        self.film = nn.Linear(cond_dim, 2 * dim)

    def forward(self, h, c=None, gb=None):
        g, b = gb if gb is not None else self.film(c).chunk(2, dim=-1)
        return h + F.silu(self.lin(h) * (1 + g) + b)


class VectorField(nn.Module):
    """ODE-MLP: f(a, s | c), a FiLM-modulated residual MLP. Training-only dropout on the hidden units keeps one mask
    per sample for every field call until reset_dropout(), so a whole integrated chunk sees one thinned field."""

    def __init__(self, cond_dim, state_dim, hidden_dim, num_layers, out_dim, pose_dim, dropout=0.0):
        super().__init__()
        self.dropout, self._masks = float(dropout), None
        self.inp = nn.Linear(pose_dim + state_dim, hidden_dim)
        self.layers = nn.ModuleList([FiLMLayer(hidden_dim, cond_dim) for _ in range(num_layers)])
        self.out = nn.Linear(hidden_dim, out_dim)
        self.feat_dim = hidden_dim
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def precompute(self, c):
        """FiLM scale/shift depend on c only; computed once per integration."""
        return [layer.film(c).chunk(2, dim=-1) for layer in self.layers]

    def reset_dropout(self):
        self._masks = None

    def forward(self, a, s, c, film=None, drop_first=None):
        """drop_first (extended ODE recipe, ODE Policy a17ef60 `field_dropout_pose`): the dropout thins only the first
        drop_first output columns (the body); the others (the hands) come from a second pass without dropout, so a
        dropped field never touches the hand state (ODE Policy: full-output dropout broke the timed release)."""
        if self.training and self.dropout > 0 and drop_first is not None:
            v = self._forward(a, s, c, film, True)
            v0 = self._forward(a, s, c, film, False)
            return torch.cat([v[..., :drop_first], v0[..., drop_first:]], dim=-1)
        return self._forward(a, s, c, film, self.training and self.dropout > 0)

    def _forward(self, a, s, c, film, drop):
        h = self.inp(torch.cat([a, s], dim=-1))
        if drop and (self._masks is None or self._masks[0].shape != h.shape):
            keep = 1.0 - self.dropout
            self._masks = [torch.bernoulli(torch.full_like(h, keep)) / keep for _ in self.layers]
        for i, layer in enumerate(self.layers):
            h = layer(h, c, None if film is None else film[i])
            if drop:
                h = h * self._masks[i]
        return self.out(h)


class RotaryPosEmb(nn.Module):
    """Rotary positional embedding (torchtune), built over the full width `dim` and applied to the heads' slices."""

    def __init__(self, dim: int, max_seq_len: int = 256, base: int = 10_000):
        super().__init__()
        self.dim, self.base, self.max_seq_len = dim, base, max_seq_len
        theta = 1.0 / (base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
        self.register_buffer('theta', theta, persistent=False)
        seq_idx = torch.arange(max_seq_len, dtype=theta.dtype)
        idx_theta = torch.einsum('i, j -> ij', seq_idx, theta).float()
        self.register_buffer('cache', torch.stack([torch.cos(idx_theta), torch.sin(idx_theta)], dim=-1),
                             persistent=False)

    def forward(self, x):
        """x (B, num_heads, S, head_dim) -> the same shape."""
        x = x.permute(0, 2, 1, 3)  # (B, S, num_heads, head_dim)
        B, S, num_heads, head_dim = x.size()
        rope_cache = self.cache[:S]
        xshaped = x.float().reshape(*x.shape[:-1], head_dim // 2, 2)
        rope_cache = rope_cache.view(1, S, num_heads, head_dim // 2, 2)
        x_out = torch.stack([xshaped[..., 0] * rope_cache[..., 0] - xshaped[..., 1] * rope_cache[..., 1],
                             xshaped[..., 1] * rope_cache[..., 0] + xshaped[..., 0] * rope_cache[..., 1]], -1)
        return x_out.flatten(3).permute(0, 2, 1, 3).type_as(x)


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, attn_drop=0., proj_drop=0., max_seq_len=64, qk_norm=True):
        super().__init__()
        assert dim % num_heads == 0, 'dim should be divisible by num_heads'
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.attn_drop = attn_drop
        self.proj_drop = nn.Dropout(proj_drop)
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else nn.Identity()
        self.proj = nn.Linear(dim, dim)
        self.rope = RotaryPosEmb(dim, max_seq_len=max_seq_len)

    def forward(self, x, mask=None):
        B, S, C = x.shape
        qkv = self.qkv(x).reshape(B, S, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q, k = self.rope(self.q_norm(q)), self.rope(self.k_norm(k))
        if self.training:
            x = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.attn_drop)
        else:
            x = F.scaled_dot_product_attention(q, k, v)
        return self.proj_drop(self.proj(x.transpose(1, 2).reshape(B, S, C)))


class Mlp(nn.Module):
    """The ViT MLP (timm.layers.Mlp) as ODE Policy's utils/models/layers.py, linear layers only."""

    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.norm = nn.Identity()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        return self.drop2(self.fc2(self.norm(self.drop1(self.act(self.fc1(x))))))


class AdaLNBlock(nn.Module):
    """Adaptive-LayerNorm transformer block as in DiT (Peebles et al. 2022); ada_ln starts at zero (adaLN-zero)."""

    def __init__(self, dim, num_heads, mlp_ratio=4., dropout=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(dim, num_heads=num_heads, attn_drop=dropout, proj_drop=dropout)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=lambda: nn.GELU(approximate='tanh'), drop=0)
        self.ada_ln = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        self.dim = dim
        nn.init.constant_(self.ada_ln[-1].weight, 0)
        nn.init.constant_(self.ada_ln[-1].bias, 0)


class DiTVectorField(nn.Module):
    """ODE-DiT: the vector field built from DiT blocks. [a, s] is projected to n_tokens tokens; every block's
    LayerNorm scales/shifts/gates are regressed from the condition c (no time input: the field is autonomous); the
    tokens are pooled for the output. Same interface and zero-initialized output as VectorField."""

    def __init__(self, cond_dim, state_dim, hidden_dim, num_layers, out_dim, pose_dim, num_heads=8, n_tokens=4,
                 mlp_ratio=4.0):
        super().__init__()
        self.n_tokens, self.hidden_dim, self.feat_dim = n_tokens, hidden_dim, hidden_dim
        self.inp = nn.Linear(pose_dim + state_dim, n_tokens * hidden_dim)
        self.pos = nn.Parameter(torch.zeros(1, n_tokens, hidden_dim))
        self.cond = nn.Linear(cond_dim, hidden_dim)
        self.blocks = nn.ModuleList([AdaLNBlock(hidden_dim, num_heads, mlp_ratio) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)
        self.out = nn.Linear(hidden_dim, out_dim)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def precompute(self, c):
        """The adaLN scales/shifts/gates depend on c only: computed once per integration."""
        cc = F.silu(self.cond(c))
        return [blk.ada_ln(cc).view(c.shape[0], 6, 1, self.hidden_dim).unbind(1) for blk in self.blocks]

    def forward(self, a, s, c, film=None):
        B = a.shape[0]
        x = self.inp(torch.cat([a, s], dim=-1)).view(B, self.n_tokens, self.hidden_dim) + self.pos
        mods = self.precompute(c) if film is None else film
        for blk, (g1, g2, sc1, sc2, sh1, sh2) in zip(self.blocks, mods):
            x = x + blk.attn(blk.norm1(x) * (1 + sc1) + sh1) * g1
            x = x + blk.mlp(blk.norm2(x) * (1 + sc2) + sh2) * g2
        return self.out(self.norm(x).mean(dim=1))
