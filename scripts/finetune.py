"""Conditional fine-tuning on ROBIN positives, with CFG.

Two streams per batch:

  conditional   a (compound, target) positive, carrying that target's condition
                bank row. Weighted 1/n_targets_hit, so the 133 promiscuous
                compounds that carry 25.5% of all positives cannot teach the
                model to emit the same pan-RNA binder under every condition.
  unconditional a compound drawn from the whole screened library with the
                condition dropped. This anchors p(x) on assay-relevant
                chemistry rather than letting it drift to pooled binders.

p_uncond dropout still applies to the conditional stream, so the unconditional
branch CFG divides by is a blend of library chemistry and pooled binders.

Only the train fold is ever touched; valid/test come from the cached
series-aware split, where no test active is within Tanimoto 0.55 of a training
one.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/jovyan/RIBOTAC")

from ribotac.data import build_compound_table                 # noqa: E402
from ribotac.condition import build_condition_bank            # noqa: E402
from ribotac.flow import RiboFlow, FlowConfig, flow_loss, sample, corrupt  # noqa: E402
from ribotac.tokens import SelfiesVocab                       # noqa: E402
from ribotac.progress import TrainingMonitor                  # noqa: E402

CORPUS = "/home/jovyan/RIBOTAC/data/corpus"
RUNS = "/home/jovyan/RIBOTAC/runs"


def fingerprints(smiles):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    out = []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if s else None
        if m is not None:
            out.append(gen.GetFingerprint(m))
    return out


@torch.no_grad()
def specificity(model, vocab, bank, tbl, split, targets_to_check,
                device, n=96, steps=64, cfg_scale=2.0):
    """Do molecules sampled for target t look more like t's held-out actives
    than like other targets' held-out actives?

    Reported as the gap in mean nearest-neighbour Tanimoto. A model whose
    conditioning does nothing scores ~0 however good its chemistry is.
    """
    from rdkit import DataStructs
    model.eval()
    hit = tbl.y_hit * tbl.mask
    held = {}
    for t in range(len(tbl.targets)):
        idx = np.where((split == "valid") & (hit[:, t] > 0))[0]
        if len(idx) >= 8:
            held[t] = fingerprints(tbl.smiles[idx])

    gaps, rows = [], []
    for t in targets_to_check:
        if t not in held:
            continue
        cond = bank.cond[t:t + 1].expand(n, -1, -1).to(device)
        cmask = bank.valid[t:t + 1].expand(n, -1).to(device)
        ids = sample(model, n, vocab.mask_id, cond, cmask, steps=steps,
                     cfg_scale=cfg_scale, device=device)
        smis = [vocab.decode(r) for r in ids.cpu().numpy()]
        fps = fingerprints([s for s in smis if s])
        if not fps:
            continue
        own = np.mean([max(DataStructs.BulkTanimotoSimilarity(f, held[t])) for f in fps])
        others = [u for u in held if u != t]
        oth = np.mean([
            np.mean([max(DataStructs.BulkTanimotoSimilarity(f, held[u])) for f in fps])
            for u in others])
        gaps.append(own - oth)
        rows.append(dict(target=str(tbl.targets["target"].iloc[t]),
                         own=float(own), other=float(oth), gap=float(own - oth),
                         valid_frac=len(fps) / n,
                         uniq=len(set(s for s in smis if s)) / max(1, len(fps))))
    model.train()
    return (float(np.mean(gaps)) if gaps else 0.0), rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default=f"{RUNS}/pretrain.pt")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--cond-frac", type=float, default=0.5)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--eval-every", type=int, default=1000)
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--out", default=f"{RUNS}/finetune.pt")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device(a.device)

    vocab = SelfiesVocab.load(f"{CORPUS}/vocab.json")
    tbl, _ = build_compound_table()
    X = np.load(f"{CORPUS}/robin.npy")
    rid = np.load(f"{CORPUS}/robin_ids.npy", allow_pickle=True)
    pos_of = {c: i for i, c in enumerate(rid)}
    row = np.array([pos_of.get(c, -1) for c in tbl.compound_id])
    # 144 ROBIN molecules exceed max_len SELFIES tokens and have no row.
    # They are excluded rather than silently mapped to row 0.
    encodable = row >= 0
    print(f"{(~encodable).sum()} compounds too long to encode, excluded", flush=True)
    Xr = torch.from_numpy(X[np.clip(row, 0, None)].astype(np.int64))

    split = np.load(f"{CORPUS}/split.npz", allow_pickle=True)["split"]
    bank = build_condition_bank(verbose=False)
    cond_all = bank.cond.to(dev)
    valid_all = bank.valid.to(dev)

    hit = tbl.y_hit * tbl.mask
    n_hits = hit.sum(1)
    tr = (split == "train") & encodable
    ci, ti = np.where((hit > 0) & tr[:, None])
    w = 1.0 / n_hits[ci]
    w = w / w.sum()
    lib = np.where(tr)[0]
    print(f"conditional pairs {len(ci)} over {len(np.unique(ci))} compounds; "
          f"library stream {len(lib)}", flush=True)

    ck = torch.load(a.init, map_location="cpu")
    cfg = FlowConfig(**ck["cfg"])
    model = RiboFlow(cfg).to(dev)
    model.load_state_dict(ck["model"])
    print(f"loaded {a.init} (pretrain step {ck['step']})", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    n_c = int(a.batch * a.cond_frac)
    n_u = a.batch - n_c
    rng = np.random.default_rng(0)
    check = [int(t) for t in np.argsort(-hit.sum(0))[:6]]
    hist, best = [], -1e9
    t0 = time.time()
    run = 0.0
    status = a.out.replace(".pt", "_status.txt")
    mon = TrainingMonitor(a.steps, desc="finetune(ROBIN)",
                          status_path=status, log_every=200)
    print(f"live status: watch -n1 cat {status}", flush=True)

    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, step / max(a.warmup, 1))

        k = rng.choice(len(ci), n_c, p=w)
        cc, tt = ci[k], ti[k]
        lu = rng.choice(lib, n_u)
        x1 = torch.cat([Xr[cc], Xr[lu]]).to(dev)
        cond = torch.cat([cond_all[tt], cond_all[0:1].expand(n_u, -1, -1)])
        cmask = torch.cat([valid_all[tt], valid_all[0:1].expand(n_u, -1)])
        force = torch.cat([torch.zeros(n_c, dtype=torch.bool),
                           torch.ones(n_u, dtype=torch.bool)]).to(dev)

        with torch.autocast("cuda", dtype=torch.bfloat16):
            B, L = x1.shape
            t = torch.rand(B, device=dev) * 0.998 + 1e-3
            x_t = corrupt(x1, t, vocab.mask_id)
            drop = force | (torch.rand(B, device=dev) < model.cfg.p_uncond)
            logits = model(x_t, t, cond, cmask, drop)
            is_m = x_t == vocab.mask_id
            ce = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), x1.reshape(-1),
                reduction="none").view(B, L)
            loss = (((ce * is_m).sum(1)) / (1 - t).clamp(min=1e-3)).mean() / L

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        li = loss.item()
        run += li

        el = time.time() - t0
        seen = step * a.batch
        mon.update(step, loss=li, lr=opt.param_groups[0]["lr"],
                   grad=float(gnorm), epoch=seen / max(len(ci), 1), seen=seen,
                   gpu_gb=torch.cuda.max_memory_allocated(dev) / 1e9,
                   tokens_per_s=(seen * cfg.max_len / el) if el > 0 else 0.0)
        if step % 200 == 0:
            run = 0.0

        if step % a.eval_every == 0 or step == a.steps:
            gap, rows = specificity(model, vocab, bank, tbl, split, check,
                                    dev, cfg_scale=a.cfg_scale)
            mon.stats["note"] = (f"specificity gap {gap:+.4f} "
                                 f"(ceiling-equivalent ~0.616 AUROC)")
            mon.event(f"step {step}: specificity gap {gap:+.4f}")
            print(f"  [eval {step}] mean specificity gap {gap:+.4f}", flush=True)
            for r in rows:
                print(f"     {r['target']:<14} own {r['own']:.3f}  "
                      f"other {r['other']:.3f}  gap {r['gap']:+.3f}  "
                      f"uniq {r['uniq']:.2f}", flush=True)
            hist.append(dict(step=step, gap=gap, rows=rows))
            if gap > best:
                best = gap
                torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                            "step": step, "gap": gap}, a.out)
                print(f"     saved (best so far)", flush=True)

    mon.close()
    json.dump(hist, open(a.out.replace(".pt", "_hist.json"), "w"), indent=2)
    print(f"\nbest specificity gap {best:+.4f} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
