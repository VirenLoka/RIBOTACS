"""Load pretrained RiNALMo without flash-attn.

RiNALMo's giga-v1 was trained with FlashAttention and its checkpoint stores a
packed `Wqkv`. flash-attn is not installed here (and has no wheel for
torch 2.14+cu126), but the repo ships a complete standard-attention fallback
whose RoPE is the same half-split/GPT-NeoX scheme flash-attn uses with
`interleaved=False`. So we take the fallback and remap the packed projection.

`rearrange(qkv, "b s (three h d) -> b s three h d", three=3, h=heads)` makes
`three` the slowest-varying axis, so rows [0:D] of Wqkv are Q, [D:2D] are K and
[2D:3D] are V, and within each the layout is (heads, head_dim) -- exactly what
`MultiHeadAttention.view(bs, -1, num_heads, c_head)` expects.

Correctness is not assumed: `verify_mlm` re-derives it from the model's own
masked-language-model head.
"""
from __future__ import annotations

import pickle
import sys
import types
from pathlib import Path

import numpy as np
import torch

RINALMO_DIR = "/home/jovyan/RIBOTAC/RiNALMo"
WEIGHTS = Path.home() / ".cache" / "rinalmo_pretrained" / "giga-v1.pt"


def _stub_flash_attn() -> None:
    """Make `rinalmo.model.attention` importable without flash-attn.

    Only the non-flash path is ever executed, so these stubs raise if called;
    a silent no-op here would be far worse than a loud failure.
    """
    if "flash_attn" in sys.modules:
        return

    def _unavailable(*_a, **_k):
        raise RuntimeError(
            "flash-attn is not installed; this build must run use_flash_attn=False"
        )

    fa = types.ModuleType("flash_attn")
    fa.flash_attn_varlen_qkvpacked_func = _unavailable
    fa.flash_attn_qkvpacked_func = _unavailable

    rotary = types.ModuleType("flash_attn.layers.rotary")
    rotary.RotaryEmbedding = _unavailable
    layers = types.ModuleType("flash_attn.layers")
    layers.rotary = rotary

    bert_padding = types.ModuleType("flash_attn.bert_padding")
    bert_padding.unpad_input = _unavailable
    bert_padding.pad_input = _unavailable

    fa.layers = layers
    fa.bert_padding = bert_padding
    sys.modules.update({
        "flash_attn": fa,
        "flash_attn.layers": layers,
        "flash_attn.layers.rotary": rotary,
        "flash_attn.bert_padding": bert_padding,
    })


def _remap_state_dict(sd: dict, embed_dim: int) -> dict:
    out = {}
    for k, v in sd.items():
        if k.endswith("mh_attn.Wqkv.weight"):
            base = k[: -len("mh_attn.Wqkv.weight")] + "mh_attn.mh_attn."
            q, kk, vv = v[:embed_dim], v[embed_dim:2 * embed_dim], v[2 * embed_dim:]
            out[base + "to_q.weight"] = q
            out[base + "to_k.weight"] = kk
            out[base + "to_v.weight"] = vv
        elif k.endswith("mh_attn.out_proj.weight"):
            out[k[: -len("mh_attn.out_proj.weight")] + "mh_attn.mh_attn.out_proj.weight"] = v
        else:
            out[k] = v
    return out


def load_rinalmo(device: str = "cuda:1", dtype: torch.dtype = torch.float32):
    _stub_flash_attn()
    if RINALMO_DIR not in sys.path:
        sys.path.insert(0, RINALMO_DIR)

    from rinalmo.config import model_config
    from rinalmo.data.alphabet import Alphabet
    from rinalmo.model.model import RiNALMo

    config = model_config("giga")
    config.model.transformer.use_flash_attn = False

    model = RiNALMo(config)
    sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    sd = _remap_state_dict(sd, config.globals.embed_dim)

    missing, unexpected = model.load_state_dict(sd, strict=False)
    # inv_freq is a deterministic RoPE buffer the flash build never stored.
    bad_missing = [k for k in missing if not k.endswith("rotary_emb.inv_freq")]
    if bad_missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={bad_missing} unexpected={unexpected}")

    model = model.to(device=device, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, Alphabet(**config["alphabet"])


@torch.no_grad()
def verify_mlm(model, alphabet, device: str, n_mask: int = 60) -> float:
    """Recover masked nucleotides. A broken Wqkv split or wrong RoPE lands at chance (~25%)."""
    seq = ("GGCUGGGUUUUUCCUUCGAAAGAAGGUUUUUAUCCCAGUC"
           "GGGUCCAGGCCUGCAGUAAUGGGGAUCCUAUAGUGAGUCGU")
    tokens = torch.tensor(alphabet.batch_tokenize([seq]), dtype=torch.int64, device=device)
    g = torch.Generator(device="cpu").manual_seed(0)
    pos = torch.randperm(tokens.shape[1] - 2, generator=g)[:n_mask] + 1

    correct = 0
    for p in pos.tolist():
        t = tokens.clone()
        truth = t[0, p].item()
        t[0, p] = alphabet.mask_idx
        logits = model(t)["logits"]
        correct += int(logits[0, p].argmax().item() == truth)
    return correct / len(pos)


RNA_PICKLE = "/home/jovyan/RIBOTAC/embeddings/rna_giga-v1.pkl"


def load_rna_bank(device="cpu", dtype=torch.float32):
    """(T, S, 1280) padded per-residue representations, (T, S) validity, metadata.

    Rows are ordered by `target_idx`, so row i of the bank is the target that
    `ribotac.data` calls column i. CLS sits at index 0 and EOS at the end of
    each unpadded span; both are kept attendable as sequence-level context.
    """
    with open(RNA_PICKLE, "rb") as f:
        payload = pickle.load(f)
    emb = payload["embeddings"]
    order = sorted(emb.values(), key=lambda d: d["target_idx"])

    S = max(d["representation"].shape[0] for d in order)
    T = len(order)
    dim = order[0]["representation"].shape[1]
    repr_ = np.zeros((T, S, dim), dtype=np.float32)
    valid = np.zeros((T, S), dtype=np.float32)
    for i, d in enumerate(order):
        n = d["representation"].shape[0]
        repr_[i, :n] = d["representation"]
        valid[i, :n] = 1.0
    meta = [{k: d[k] for k in ("target", "sequence", "structure_type",
                               "target_idx", "loto_group")} for d in order]
    return (torch.tensor(repr_, dtype=dtype, device=device),
            torch.tensor(valid, dtype=dtype, device=device), meta)
