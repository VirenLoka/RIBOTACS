"""Discrete flow matching over SELFIES tokens, conditioned on an RNA target.

Interpolant: the masked (absorbing) path. x_0 is an all-[MASK] sequence, x_1 is
a molecule, and at time t each position independently shows its true token with
probability t. The network is the denoiser p(x_1 | x_t, t, RNA); sampling walks
t from 0 to 1, unmasking positions as it goes.

Conditioning is cross-attention onto the per-residue RNA bank from
`ribotac.condition` (RiNALMo state + loop type + unpaired probability + pocket
prior). Classifier-free guidance drops the whole bank for a learned null at
p_uncond, and at sampling time the guided logits are renormalised before they
set the unmasking rate -- in the discrete setting an unnormalised CFG combination
changes *how fast* tokens unmask, not just which token is chosen, which is not
what we want to control.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

RINALMO_DIM = 1280


# --------------------------------------------------------------------------
def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) *
                      torch.arange(half, dtype=torch.float32, device=t.device) / half)
    a = t.float()[:, None] * freqs[None] * 1000.0
    return torch.cat([torch.cos(a), torch.sin(a)], dim=-1)


class Attention(nn.Module):
    """Self-attention when kv is None, else cross-attention onto kv."""

    def __init__(self, dim: int, heads: int, kv_dim: int | None = None):
        super().__init__()
        self.h, self.dh = heads, dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(kv_dim or dim, dim, bias=False)
        self.v = nn.Linear(kv_dim or dim, dim, bias=False)
        self.o = nn.Linear(dim, dim, bias=False)
        # QK-norm. Without it this model diverges: an earlier run trained
        # cleanly to loss 0.66 by step 13k and then blew up to 2.2 by step
        # 16k and never recovered. Unbounded attention-logit growth is the
        # usual cause, and normalising q and k bounds the logits directly.
        self.q_norm = nn.RMSNorm(self.dh)
        self.k_norm = nn.RMSNorm(self.dh)

    def forward(self, x, kv=None, kv_mask=None):
        B, L, _ = x.shape
        src = x if kv is None else kv
        q = self.q_norm(self.q(x).view(B, L, self.h, self.dh)).transpose(1, 2)
        k = self.k_norm(self.k(src).view(B, src.shape[1], self.h, self.dh)).transpose(1, 2)
        v = self.v(src).view(B, src.shape[1], self.h, self.dh).transpose(1, 2)
        attn_mask = None
        if kv_mask is not None:                      # (B, Lk), 1 = attendable
            attn_mask = kv_mask[:, None, None, :].bool()
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        return self.o(o.transpose(1, 2).reshape(B, L, -1))


class Block(nn.Module):
    """Pre-norm self-attn / cross-attn / FFN, each gated by adaLN-zero on t."""

    def __init__(self, dim, heads, ff, t_dim):
        super().__init__()
        self.n1, self.n2, self.n3 = (nn.LayerNorm(dim, elementwise_affine=False)
                                     for _ in range(3))
        self.self_attn = Attention(dim, heads)
        self.cross_attn = Attention(dim, heads)
        self.ff = nn.Sequential(nn.Linear(dim, ff), nn.GELU(), nn.Linear(ff, dim))
        self.ada = nn.Linear(t_dim, 9 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, temb, cond, cond_mask):
        p = self.ada(temb)[:, None]                  # (B,1,9D)
        s1, b1, g1, s2, b2, g2, s3, b3, g3 = p.chunk(9, dim=-1)
        x = x + g1 * self.self_attn(self.n1(x) * (1 + s1) + b1)
        x = x + g2 * self.cross_attn(self.n2(x) * (1 + s2) + b2, cond, cond_mask)
        x = x + g3 * self.ff(self.n3(x) * (1 + s3) + b3)
        return x


@dataclass
class FlowConfig:
    vocab: int = 110
    max_len: int = 72
    dim: int = 512
    heads: int = 8
    layers: int = 8
    ff: int = 2048
    t_dim: int = 256
    cond_dim: int = 1291
    p_uncond: float = 0.1


class RiboFlow(nn.Module):
    def __init__(self, cfg: FlowConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.dim)
        self.pos = nn.Parameter(torch.zeros(1, cfg.max_len, cfg.dim))
        nn.init.normal_(self.pos, std=0.02)

        self.t_mlp = nn.Sequential(nn.Linear(cfg.t_dim, cfg.t_dim), nn.SiLU(),
                                   nn.Linear(cfg.t_dim, cfg.t_dim))
        # RiNALMo states and the hand-built annotation channels live on very
        # different scales, so only the former is normalised.
        self.lm_norm = nn.LayerNorm(RINALMO_DIM)
        self.cond_proj = nn.Linear(cfg.cond_dim, cfg.dim)
        self.null = nn.Parameter(torch.zeros(1, 1, cfg.dim))
        nn.init.normal_(self.null, std=0.02)

        self.blocks = nn.ModuleList(
            [Block(cfg.dim, cfg.heads, cfg.ff, cfg.t_dim) for _ in range(cfg.layers)])
        self.out_norm = nn.LayerNorm(cfg.dim, elementwise_affine=False)
        self.out_ada = nn.Linear(cfg.t_dim, 2 * cfg.dim)
        nn.init.zeros_(self.out_ada.weight)
        nn.init.zeros_(self.out_ada.bias)
        self.head = nn.Linear(cfg.dim, cfg.vocab)

    # ---- conditioning -----------------------------------------------------
    def encode_cond(self, cond, cond_mask, drop):
        """(B,Lr,cond_dim) -> (B,Lr,dim), with dropped rows replaced by null."""
        if cond is None:
            B = drop.shape[0]
            c = self.null.expand(B, 1, -1)
            return c, torch.ones(B, 1, device=c.device)
        x = torch.cat([self.lm_norm(cond[..., :RINALMO_DIM]),
                       cond[..., RINALMO_DIM:]], dim=-1)
        c = self.cond_proj(x)
        d = drop[:, None, None]
        c = torch.where(d, self.null.expand_as(c), c)
        m = torch.where(drop[:, None], torch.ones_like(cond_mask), cond_mask)
        return c, m

    def forward(self, x_t, t, cond=None, cond_mask=None, drop=None):
        """x_t (B,L) token ids, t (B,) in [0,1] -> logits (B,L,V)."""
        B = x_t.shape[0]
        if drop is None:
            drop = torch.zeros(B, dtype=torch.bool, device=x_t.device)
        temb = self.t_mlp(timestep_embedding(t, self.cfg.t_dim))
        c, m = self.encode_cond(cond, cond_mask, drop)
        h = self.tok(x_t) + self.pos[:, :x_t.shape[1]]
        for blk in self.blocks:
            h = blk(h, temb, c, m)
        s, b = self.out_ada(temb)[:, None].chunk(2, dim=-1)
        return self.head(self.out_norm(h) * (1 + s) + b)


# --------------------------------------------------------------------------
# training objective
# --------------------------------------------------------------------------
def corrupt(x1: torch.Tensor, t: torch.Tensor, mask_id: int):
    """Masked interpolant: keep each token with probability t."""
    keep = torch.rand(x1.shape, device=x1.device) < t[:, None]
    return torch.where(keep, x1, torch.full_like(x1, mask_id))


def flow_loss(model, x1, cond, cond_mask, mask_id, t_eps=1e-3):
    """Masked-diffusion NELBO: 1/(1-t) weighted CE on the masked positions."""
    B, L = x1.shape
    dev = x1.device
    t = torch.rand(B, device=dev) * (1 - 2 * t_eps) + t_eps
    x_t = corrupt(x1, t, mask_id)
    drop = torch.rand(B, device=dev) < model.cfg.p_uncond
    logits = model(x_t, t, cond, cond_mask, drop)

    is_m = x_t == mask_id
    ce = F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                         x1.reshape(-1), reduction="none").view(B, L)
    ce = (ce * is_m).sum(1)                       # per-sample sum over masked
    w = 1.0 / (1.0 - t).clamp(min=t_eps)
    return (w * ce).mean() / L, is_m.float().mean().detach()


# --------------------------------------------------------------------------
# sampling
# --------------------------------------------------------------------------
@torch.no_grad()
def sample(model, n, mask_id, cond=None, cond_mask=None, steps=128,
           cfg_scale=0.0, temperature=1.0, device="cuda", generator=None):
    """Unmask from t=0 to t=1. cfg_scale 0 means plain conditional sampling."""
    cfg = model.cfg
    x = torch.full((n, cfg.max_len), mask_id, dtype=torch.long, device=device)
    ts = torch.linspace(0, 1, steps + 1, device=device)
    use_cfg = cfg_scale > 0 and cond is not None
    no_drop = torch.zeros(n, dtype=torch.bool, device=device)
    all_drop = torch.ones(n, dtype=torch.bool, device=device)

    for i in range(steps):
        t, dt = ts[i], ts[i + 1] - ts[i]
        tb = t.expand(n)
        lg = model(x, tb, cond, cond_mask, no_drop)
        if use_cfg:
            lu = model(x, tb, cond, cond_mask, all_drop)
            lg = lu + cfg_scale * (lg - lu)
        # renormalise before the rate is derived from it
        p = F.softmax(lg / max(temperature, 1e-6), dim=-1)
        x1 = torch.multinomial(p.view(-1, p.shape[-1]), 1,
                               generator=generator).view(n, -1)
        rate = (dt / (1 - t).clamp(min=1e-3)).clamp(max=1.0)
        hit = (x == mask_id) & (torch.rand(x.shape, device=device,
                                           generator=generator) < rate)
        x = torch.where(hit, x1, x)

    still = x == mask_id
    if still.any():                                # finish anything left over
        lg = model(x, torch.ones(n, device=device), cond, cond_mask, no_drop)
        x = torch.where(still, lg.argmax(-1), x)
    return x
