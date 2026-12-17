"""Unconditional pretraining of the discrete flow on ChEMBL.

This stage learns chemistry. The RNA cross-attention is fed the learned null
embedding throughout (there is no RNA target for a ChEMBL molecule), so the
cross-attention weights stay near their adaLN-zero initialisation and the
conditional stage is what actually trains them. That is deliberate: pretraining
should not be given a fake condition to latch onto.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/jovyan/RIBOTAC")

from ribotac.flow import RiboFlow, FlowConfig, flow_loss, sample      # noqa: E402
from ribotac.tokens import SelfiesVocab                               # noqa: E402
from ribotac.progress import TrainingMonitor                          # noqa: E402

CORPUS = "/home/jovyan/RIBOTAC/data/corpus"
RUNS = "/home/jovyan/RIBOTAC/runs"


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * step / max(warmup, 1)
    p = (step - warmup) / max(total - warmup, 1)
    return base * 0.5 * (1 + math.cos(math.pi * min(p, 1.0)))


@torch.no_grad()
def chem_report(model, vocab, device, n=256, steps=64):
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors, QED
    RDLogger.DisableLog("rdApp.*")
    model.eval()
    ids = sample(model, n, vocab.mask_id, steps=steps, device=device)
    smis = [vocab.decode(r) for r in ids.cpu().numpy()]
    good = [s for s in smis if s]
    mw, qed = [], []
    for s in good:
        m = Chem.MolFromSmiles(s)
        if m and m.GetNumHeavyAtoms() >= 4:
            mw.append(Descriptors.MolWt(m))
            qed.append(QED.qed(m))
    model.train()
    return dict(valid=len(good) / n, unique=len(set(good)) / max(len(good), 1),
                n_nontrivial=len(mw),
                mw=float(np.median(mw)) if mw else 0.0,
                qed=float(np.median(qed)) if qed else 0.0,
                example=good[0] if good else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=1000)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--dim", type=int, default=512)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=2000)
    ap.add_argument("--max-hours", type=float, default=6.0)
    ap.add_argument("--out", default=f"{RUNS}/pretrain.pt")
    a = ap.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    torch.manual_seed(0)

    vocab = SelfiesVocab.load(f"{CORPUS}/vocab.json")
    X = np.load(f"{CORPUS}/chembl.npy")
    print(f"corpus {X.shape}  vocab {vocab.size}  max_len {vocab.max_len}", flush=True)
    n_val = min(20000, len(X) // 20)
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(X))
    Xva, Xtr = X[perm[:n_val]], X[perm[n_val:]]
    Xtr_t = torch.from_numpy(Xtr.astype(np.int64))
    Xva_t = torch.from_numpy(Xva.astype(np.int64))

    dev = torch.device(a.device)
    cfg = FlowConfig(vocab=vocab.size, max_len=vocab.max_len,
                     dim=a.dim, layers=a.layers)
    model = RiboFlow(cfg).to(dev)
    print("params %.1fM" % (sum(p.numel() for p in model.parameters()) / 1e6), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01,
                            betas=(0.9, 0.95))

    t0 = time.time()
    hist = []
    run = 0.0
    best_val = float("inf")
    best_run = float("inf")
    bad = 0
    best_path = a.out.replace(".pt", "_best.pt")
    status = a.out.replace(".pt", "_status.txt")
    mon = TrainingMonitor(a.steps, desc="pretrain(ChEMBL)",
                          status_path=status, log_every=a.log_every)
    print(f"live status: watch -n1 cat {status}", flush=True)

    for step in range(1, a.steps + 1):
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
        idx = torch.randint(0, len(Xtr_t), (a.batch,))
        x1 = Xtr_t[idx].to(dev, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = flow_loss(model, x1, None, None, vocab.mask_id)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        li = loss.item()
        run += li

        el = time.time() - t0
        seen = step * a.batch
        mon.update(step, loss=li, lr=opt.param_groups[0]["lr"],
                   grad=float(gnorm), epoch=seen / len(Xtr_t), seen=seen,
                   gpu_gb=torch.cuda.max_memory_allocated(dev) / 1e9,
                   tokens_per_s=(seen * vocab.max_len / el) if el > 0 else 0.0)

        if step % a.log_every == 0:
            cur = run / a.log_every
            # Divergence guard. A previous run fell to 0.66 and then blew up
            # to 2.2 over ~2k steps; by the time it was noticed the only saved
            # checkpoint was the diverged one. Stop early and keep the best.
            if step > a.warmup * 2:
                best_run = min(best_run, cur)
                bad = bad + 1 if cur > 2.5 * best_run else 0
                if bad:
                    mon.event(f"loss {cur:.3f} vs best {best_run:.3f} "
                              f"({bad}/3 before abort)")
                if bad >= 3:
                    mon.event(f"DIVERGED - stopping, best weights at {best_path}")
                    mon.close()
                    print(f"DIVERGED: loss {cur:.3f} vs best {best_run:.3f}; "
                          f"stopping. Best weights at {best_path}", flush=True)
                    break
            run = 0.0

        if step % a.eval_every == 0 or step == a.steps:
            model.eval()
            with torch.no_grad():
                vl = 0.0
                for k in range(0, min(len(Xva_t), 4096), 512):
                    xb = Xva_t[k:k + 512].to(dev)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        l, _ = flow_loss(model, xb, None, None, vocab.mask_id)
                    vl += l.item()
                vl /= max(1, len(range(0, min(len(Xva_t), 4096), 512)))
            rep = chem_report(model, vocab, dev)
            mon.stats["val_loss"] = vl
            mon.stats["best_val"] = min(best_val, vl)
            mon.val_hist.append((step, vl))
            mon.stats["note"] = (f"sampled: valid {rep['valid']:.2f}  "
                                 f"uniq {rep['unique']:.2f}  "
                                 f"nontrivial {rep['n_nontrivial']}/256  "
                                 f"MW {rep['mw']:.0f}  QED {rep['qed']:.2f}  "
                                 f"e.g. {rep['example'][:40]}")
            print(f"  [eval {step}] val_loss {vl:.4f}  valid {rep['valid']:.2f}  "
                  f"uniq {rep['unique']:.2f}  nontrivial {rep['n_nontrivial']}  "
                  f"MW {rep['mw']:.0f}  QED {rep['qed']:.2f}", flush=True)
            print(f"            e.g. {rep['example'][:90]}", flush=True)
            hist.append(dict(step=step, val_loss=vl, **rep))
            ck = {"model": model.state_dict(), "cfg": cfg.__dict__,
                  "step": step, "val_loss": vl, "hist": hist}
            torch.save(ck, a.out)
            if vl < best_val:
                best_val = vl
                torch.save(ck, best_path)
                mon.event(f"new best val_loss {vl:.4f} (step {step})")
                print(f"            new best val_loss {vl:.4f} -> {best_path}",
                      flush=True)
            model.train()

        if (time.time() - t0) / 3600 > a.max_hours:
            print(f"time budget reached at step {step}", flush=True)
            break

    mon.close()
    torch.save({"model": model.state_dict(), "cfg": cfg.__dict__,
                "step": step, "hist": hist}, a.out)
    json.dump(hist, open(a.out.replace(".pt", "_hist.json"), "w"), indent=2)
    print(f"\nsaved {a.out}  (best val_loss {best_val:.4f} at {best_path})",
          flush=True)


if __name__ == "__main__":
    main()
