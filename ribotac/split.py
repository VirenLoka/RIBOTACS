"""Series-aware splitting, so a held-out molecule is never a near-copy of a
training one.

ROBIN's actives are mostly singletons -- 1.06-1.63 actives per chemotype -- but
the few real series are exactly what a generative model would memorise and what
a naive random or scaffold split would then reward. Compounds are joined into
components by single linkage over (Tanimoto >= thr) OR (shared Bemis-Murcko
scaffold), and whole components go to one side of the split.

Threshold: 0.60, chosen by sweeping it on this library. Single linkage
percolates sharply below it -- at 0.55 the largest component holds 21.8% of the
library and 26% of all actives, which is chaining rather than a chemical series
(two members can be nearly dissimilar). At 0.60 the largest component is 6.8%
of the library and 8.6% of actives, and the split still guarantees that no
test compound is within Tanimoto 0.60 of any training compound.
"""
from __future__ import annotations

import numpy as np


def _series_scaffold(mol, min_rings: int = 2, min_atoms: int = 9) -> str:
    """Murcko scaffold, but only when it is specific enough to mean 'series'.

    Plain benzene is the Murcko scaffold of 402 compounds in this library, and
    they are not a series -- linking on it chains a quarter of the library into
    one component. A scaffold is used as a linkage key only if it has at least
    two rings and nine heavy atoms; single-ring cores are too generic.
    """
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold
    try:
        smi = MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return ""
    if not smi:
        return ""
    sm = Chem.MolFromSmiles(smi)
    if sm is None:
        return ""
    if sm.GetRingInfo().NumRings() < min_rings or sm.GetNumHeavyAtoms() < min_atoms:
        return ""
    return smi


class _UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_components(smiles, thr: float = 0.60, block: int = 2048) -> np.ndarray:
    """Component id per compound under single linkage."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds import MurckoScaffold
    RDLogger.DisableLog("rdApp.*")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps, scaf = [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        fps.append(gen.GetFingerprint(m) if m else None)
        scaf.append(_series_scaffold(m) if m else "")

    n = len(smiles)
    uf = _UF(n)
    # shared scaffold
    by_scaf: dict[str, int] = {}
    for i, s in enumerate(scaf):
        if not s:
            continue
        if s in by_scaf:
            uf.union(by_scaf[s], i)
        else:
            by_scaf[s] = i
    # Tanimoto linkage
    valid = [i for i in range(n) if fps[i] is not None]
    for start in range(0, len(valid), block):
        chunk = valid[start:start + block]
        for i in chunk:
            sims = DataStructs.BulkTanimotoSimilarity(fps[i], [fps[j] for j in valid])
            for k, sim in enumerate(sims):
                if sim >= thr and valid[k] != i:
                    uf.union(i, valid[k])

    root = {}
    comp = np.zeros(n, dtype=np.int64)
    for i in range(n):
        r = uf.find(i)
        comp[i] = root.setdefault(r, len(root))
    return comp


def split_components(comp: np.ndarray, y: np.ndarray, fracs=(0.7, 0.15, 0.15),
                     seed: int = 0) -> np.ndarray:
    """Assign whole components to train/valid/test, balancing positive count.

    Greedy largest-first on positives, each component going to whichever fold
    is furthest below its quota, so rare actives do not all land in one fold.
    """
    rng = np.random.default_rng(seed)
    ids = np.unique(comp)
    pos = np.array([y[comp == c].sum() for c in ids])
    size = np.array([(comp == c).sum() for c in ids])
    order = np.argsort(-(pos * 1000 + size) + rng.random(len(ids)) * 1e-6)

    total_pos = max(pos.sum(), 1)
    quota = np.array(fracs) * total_pos
    got = np.zeros(3)
    got_n = np.zeros(3)
    assign = {}
    for k in order:
        deficit = quota - got
        # tie-break on raw size so folds stay reasonably sized when pos==0
        j = int(np.argmax(deficit + (got_n.max() - got_n) * 1e-6))
        assign[ids[k]] = j
        got[j] += pos[k]
        got_n[j] += size[k]

    out = np.empty(len(comp), dtype=object)
    names = np.array(["train", "valid", "test"])
    for c, j in assign.items():
        out[comp == c] = names[j]
    return out.astype(str)


def max_cross_similarity(smiles_a, smiles_b, block: int = 512) -> float:
    """Largest Tanimoto between any a and any b. The split's own audit."""
    from rdkit import Chem, DataStructs, RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    RDLogger.DisableLog("rdApp.*")
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fa = [gen.GetFingerprint(m) for m in (Chem.MolFromSmiles(s) for s in smiles_a) if m]
    fb = [gen.GetFingerprint(m) for m in (Chem.MolFromSmiles(s) for s in smiles_b) if m]
    best = 0.0
    for f in fa:
        if fb:
            best = max(best, max(DataStructs.BulkTanimotoSimilarity(f, fb)))
    return best
