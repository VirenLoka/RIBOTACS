"""Does conditioning work, and how does it compare to the ceiling?

Primary metric mirrors the feasibility test exactly, so the numbers are
directly comparable. There, ECFP4+LR separated one target's REAL actives from
other targets' REAL actives at mean AUROC 0.616 (null 0.498). Here the same
probe, trained only on train-fold real actives, is asked to separate molecules
GENERATED for target t from molecules generated for other targets.

  ~0.50  conditioning does nothing; CFG is cosmetic
  ~0.616 conditioning carries as much target signal as the data itself holds
  >0.616 the probe is reading an artefact, not chemistry -- check novelty

Also reports whether generation merely regurgitates training actives, which
would inflate everything above.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings

import numpy as np
import torch

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/jovyan/RIBOTAC")

from ribotac.data import build_compound_table              # noqa: E402
from ribotac.condition import build_condition_bank         # noqa: E402
from ribotac.flow import RiboFlow, FlowConfig, sample      # noqa: E402
from ribotac.tokens import SelfiesVocab                    # noqa: E402

CORPUS = "/home/jovyan/RIBOTAC/data/corpus"
RUNS = "/home/jovyan/RIBOTAC/runs"


def fps_of(smiles):
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    X, keep = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s) if s else None
        if m is None:
            continue
        a = np.zeros(2048, dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(gen.GetFingerprint(m), a)
        X.append(a)
        keep.append(s)
    return (np.array(X) if X else np.zeros((0, 2048), np.uint8)), keep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=f"{RUNS}/finetune.pt")
    ap.add_argument("--n", type=int, default=512, help="samples per target")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--cfg-scale", type=float, default=2.0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=f"{RUNS}/evaluation.json")
    ap.add_argument("--shuffle-cond", action="store_true",
                    help="NEGATIVE CONTROL: generate target t's molecules using "
                         "a different target's condition, then score them as if "
                         "they were t's. If conditioning is real this must "
                         "collapse to ~0.5; if it stays high, the metric is "
                         "reading an artefact rather than the RNA.")
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = torch.device(a.device)

    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import Descriptors, QED, rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")

    vocab = SelfiesVocab.load(f"{CORPUS}/vocab.json")
    tbl, _ = build_compound_table()
    split = np.load(f"{CORPUS}/split.npz", allow_pickle=True)["split"]
    bank = build_condition_bank(verbose=False)
    hit = tbl.y_hit * tbl.mask

    ck = torch.load(a.ckpt, map_location="cpu")
    model = RiboFlow(FlowConfig(**ck["cfg"])).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    print(f"loaded {a.ckpt} (step {ck['step']})", flush=True)

    # targets with enough train actives to fit a probe
    cand = [t for t in range(len(tbl.targets))
            if hit[split == "train", t].sum() >= 60]
    names = tbl.targets["target"].tolist()
    print(f"evaluating {len(cand)} targets, {a.n} samples each, "
          f"cfg={a.cfg_scale}", flush=True)

    gen = {}
    src = dict(zip(cand, cand))
    if a.shuffle_cond:
        perm = list(cand)
        rs = np.random.default_rng(7)
        while True:                      # derangement: no target keeps its own
            rs.shuffle(perm)
            if all(x != y for x, y in zip(cand, perm)):
                break
        src = dict(zip(cand, perm))
        print("NEGATIVE CONTROL: conditions deranged across targets", flush=True)
    for t in cand:
        c_t = src[t]
        cond = bank.cond[c_t:c_t + 1].expand(a.n, -1, -1).to(dev)
        cmask = bank.valid[c_t:c_t + 1].expand(a.n, -1).to(dev)
        with torch.no_grad():
            ids = sample(model, a.n, vocab.mask_id, cond, cmask,
                         steps=a.steps, cfg_scale=a.cfg_scale, device=dev)
        gen[t] = [vocab.decode(r) for r in ids.cpu().numpy()]
        print(f"  {names[t]:<16} {sum(1 for s in gen[t] if s)}/{a.n} decoded",
              flush=True)

    # ---------- primary: target attribution of generated molecules ----------
    print("\n=== conditional specificity (ceiling from real data: 0.616) ===",
          flush=True)
    rows = []
    for t in cand:
        tr_pos = np.where((split == "train") & (hit[:, t] > 0))[0]
        tr_neg = np.where((split == "train") & (hit[:, t] == 0) &
                          (hit.sum(1) > 0))[0]
        Xp, _ = fps_of(tbl.smiles[tr_pos])
        Xn, _ = fps_of(tbl.smiles[tr_neg])
        if len(Xp) < 30 or len(Xn) < 60:
            continue
        clf = LogisticRegression(max_iter=3000, C=0.1)
        clf.fit(np.vstack([Xp, Xn]),
                np.r_[np.ones(len(Xp)), np.zeros(len(Xn))])

        Xg, _ = fps_of(gen[t])
        Xo, _ = fps_of([s for u in cand if u != t for s in gen[u]])
        if len(Xg) < 20 or len(Xo) < 20:
            continue
        sg, so = clf.predict_proba(Xg)[:, 1], clf.predict_proba(Xo)[:, 1]
        auc_gen = roc_auc_score(np.r_[np.ones(len(sg)), np.zeros(len(so))],
                                np.r_[sg, so])

        te = np.where((split == "test") & (hit[:, t] > 0))[0]
        teo = np.where((split == "test") & (hit[:, t] == 0) &
                       (hit.sum(1) > 0))[0]
        Xte, _ = fps_of(tbl.smiles[te])
        Xteo, _ = fps_of(tbl.smiles[teo])
        auc_real = float("nan")
        if len(Xte) >= 8 and len(Xteo) >= 20:
            auc_real = roc_auc_score(
                np.r_[np.ones(len(Xte)), np.zeros(len(Xteo))],
                np.r_[clf.predict_proba(Xte)[:, 1],
                      clf.predict_proba(Xteo)[:, 1]])
        rows.append(dict(target=names[t], auc_generated=auc_gen,
                         auc_real_heldout=auc_real, n_gen=len(Xg)))
        print(f"  {names[t]:<16} generated {auc_gen:.3f}   "
              f"real held-out {auc_real:.3f}", flush=True)

    if rows:
        mg = float(np.mean([r["auc_generated"] for r in rows]))
        mr = float(np.nanmean([r["auc_real_heldout"] for r in rows]))
        print(f"\n  MEAN generated {mg:.3f}   real held-out {mr:.3f}   "
              f"feasibility ceiling 0.616", flush=True)

    # ---------- distribution health + memorisation ----------
    print("\n=== distribution ===", flush=True)
    allgen = [s for t in cand for s in gen[t] if s]
    lib_fp, _ = fps_of(tbl.smiles)
    gfp, gs = fps_of(allgen)
    fgen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    libbits = [fgen.GetFingerprint(m) for m in
               (Chem.MolFromSmiles(s) for s in tbl.smiles) if m]
    nn = []
    for s in gs[:1500]:
        m = Chem.MolFromSmiles(s)
        nn.append(max(DataStructs.BulkTanimotoSimilarity(
            fgen.GetFingerprint(m), libbits)))
    nn = np.array(nn)
    libset = set(Chem.MolToSmiles(m) for m in
                 (Chem.MolFromSmiles(s) for s in tbl.smiles) if m)
    mw = [Descriptors.MolWt(Chem.MolFromSmiles(s)) for s in gs[:2000]]
    qed = [QED.qed(Chem.MolFromSmiles(s)) for s in gs[:2000]]
    scaf = set()
    for s in gs[:3000]:
        m = Chem.MolFromSmiles(s)
        try:
            scaf.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
        except Exception:
            pass
    dist = dict(n=len(allgen), unique=len(set(gs)) / max(1, len(gs)),
                exact_copies=sum(1 for s in gs if s in libset) / max(1, len(gs)),
                nn_tanimoto_median=float(np.median(nn)),
                frac_near_duplicate=float((nn >= 0.7).mean()),
                scaffolds=len(scaf), mw=float(np.median(mw)),
                qed=float(np.median(qed)))
    for k, v in dist.items():
        print(f"  {k:<22} {v}", flush=True)
    print("  (library reference: MW 337, QED 0.73)", flush=True)

    json.dump(dict(specificity=rows, distribution=dist,
                   cfg_scale=a.cfg_scale, ckpt=a.ckpt),
              open(a.out, "w"), indent=2, default=float)
    print(f"\nwrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
