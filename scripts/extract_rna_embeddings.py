"""Extract frozen per-residue RiNALMo embeddings for the 27 ROBIN RNA targets.

Writes embeddings/rna_giga-v1.pkl. Per-residue, NOT pooled: the cross-attention
trunk attends over residues, so pooling here would throw away the structure the
model is supposed to use.

Each sequence is run on its own rather than as a padded batch, so no result can
depend on what else shared its batch.
"""
from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/home/jovyan/RIBOTAC")
from ribotac.data import load_targets
from ribotac.rna_encoder import load_rinalmo, verify_mlm

OUT = Path("/home/jovyan/RIBOTAC/embeddings/rna_giga-v1.pkl")
DEVICE = "cuda:1"


@torch.no_grad()
def main() -> None:
    targets = load_targets()
    model, alphabet = load_rinalmo(DEVICE)

    acc = verify_mlm(model, alphabet, DEVICE, n_mask=40)
    print(f"sanity: masked-nt recovery {100*acc:.1f}% (chance 25%)")

    store, t0 = {}, time.time()
    for r in targets.itertuples():
        tokens = torch.tensor(alphabet.batch_tokenize([r.sequence]),
                              dtype=torch.int64, device=DEVICE)
        rep = model(tokens)["representation"][0].float().cpu().numpy()
        # token 0 is CLS, token -1 is EOS; keep them but mark the nucleotides.
        residue_mask = np.zeros(rep.shape[0], dtype=np.float32)
        residue_mask[1:1 + len(r.sequence)] = 1.0
        assert rep.shape[0] == len(r.sequence) + 2, (r.target, rep.shape)
        store[r.target] = dict(
            target=r.target, sequence=r.sequence, structure_type=r.structure_type,
            target_idx=int(r.target_idx), loto_group=int(r.loto_group),
            representation=rep, residue_mask=residue_mask,
            tokens=tokens[0].cpu().numpy(),
        )
        print(f"  {r.target:<16} {len(r.sequence):>3} nt -> {rep.shape}  "
              f"|x| {np.linalg.norm(rep, axis=-1).mean():.2f}")

    payload = dict(
        embeddings=store,
        meta=dict(model="RiNALMo giga-v1", embed_dim=int(rep.shape[-1]),
                  n_targets=len(store), pooled=False,
                  includes_cls_eos=True, flash_attn=False,
                  mlm_sanity_accuracy=float(acc),
                  note="per-residue, frozen; CLS at index 0, EOS at index -1"),
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"\nwrote {OUT}  ({OUT.stat().st_size/1e6:.1f} MB, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
