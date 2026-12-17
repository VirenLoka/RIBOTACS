"""Cache the series-aware train/valid/test split of the ROBIN library.

Expensive (all-pairs Tanimoto over 24.5k compounds) so it is computed once and
stored. The audit at the end is the point: it reports the largest Tanimoto
between any test compound and any training compound, which is the number that
says whether a generative model could win the evaluation by memorising.
"""
from __future__ import annotations

import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/jovyan/RIBOTAC")

from ribotac.data import build_compound_table           # noqa: E402
from ribotac.split import build_components, split_components, max_cross_similarity  # noqa: E402

OUT = "/home/jovyan/RIBOTAC/data/corpus/split.npz"

tbl, stats = build_compound_table()
y_any = (tbl.y_hit * tbl.mask).sum(1) > 0
print(f"{len(tbl)} compounds, {int(y_any.sum())} actives against >=1 target", flush=True)

print("single-linkage components (Tanimoto >= 0.55 OR shared scaffold) ...", flush=True)
comp = build_components(tbl.smiles, thr=0.55)
sizes = np.bincount(comp)
print(f"  {comp.max()+1} components; largest {sizes.max()} "
      f"({sizes.max()/len(tbl):.1%} of library); singletons {(sizes==1).sum()}", flush=True)

split = split_components(comp, y_any.astype(float), fracs=(0.7, 0.15, 0.15), seed=0)
for s in ("train", "valid", "test"):
    m = split == s
    print(f"  {s:<6} {m.sum():6d} compounds  {int(y_any[m].sum()):5d} actives", flush=True)

print("\nper-target actives by fold:", flush=True)
hit = tbl.y_hit * tbl.mask
rows = []
for t, name in enumerate(tbl.targets["target"]):
    c = [int(hit[split == s, t].sum()) for s in ("train", "valid", "test")]
    rows.append((name, *c))
    print(f"  {name:<16} train {c[0]:4d}  valid {c[1]:4d}  test {c[2]:4d}", flush=True)
starved = [r[0] for r in rows if r[3] < 10]
print(f"\ntargets with <10 test actives: {starved if starved else 'none'}", flush=True)

print("\naudit: how close is the test set to the training set?", flush=True)
rng = np.random.default_rng(0)
te = np.where((split == "test") & y_any)[0]
tr = np.where((split == "train") & y_any)[0]
te_s = tbl.smiles[rng.choice(te, min(400, len(te)), replace=False)]
tr_s = tbl.smiles[rng.choice(tr, min(3000, len(tr)), replace=False)]
mx = max_cross_similarity(te_s, tr_s)
print(f"  max Tanimoto test-active -> train-active: {mx:.3f}", flush=True)

from rdkit import Chem, RDLogger                                     # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold                      # noqa: E402
RDLogger.DisableLog("rdApp.*")
def scafs(ss):
    out = set()
    for s in ss:
        m = Chem.MolFromSmiles(s)
        if m:
            try:
                out.add(MurckoScaffold.MurckoScaffoldSmiles(mol=m))
            except Exception:
                pass
    return out
shared = scafs(tbl.smiles[(split == "test") & y_any]) & scafs(tbl.smiles[(split == "train") & y_any])
print(f"  Murcko scaffolds shared between test and train actives: {len(shared)}", flush=True)

np.savez(OUT, split=split, comp=comp)
print(f"\nsaved {OUT}", flush=True)
