"""ChEMBL -> filtered SELFIES token arrays, plus the ROBIN set and a shared vocab.

Finding 2 of FEASIBILITY.md is why this exists: ROBIN's per-target actives are
~180 singleton chemotypes, far too few to learn chemistry from. The prior comes
from ChEMBL; ROBIN only steers it.

Leakage guard: every ChEMBL molecule whose InChIKey connectivity block matches
*any* ROBIN compound is dropped from the pretraining corpus. Otherwise a
held-out active could be memorised during pretraining and the conditional
evaluation would be measuring recall, not generation.
"""
from __future__ import annotations

import argparse
import gzip
import os
import sys
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/jovyan/RIBOTAC")

CHEMREPS = "/home/jovyan/RIBOTAC/data/chembl/chembl_37_chemreps.txt.gz"
OUT = "/home/jovyan/RIBOTAC/data/corpus"
ALLOWED = {"C", "N", "O", "S", "F", "Cl", "Br", "I", "P"}
MAX_LEN = 72


def _prep(args):
    """(smiles, inchikey) -> (selfies, connectivity_block) or None."""
    smi, ik = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import Descriptors
    RDLogger.DisableLog("rdApp.*")
    import selfies as sf

    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    # keep the largest fragment: ChEMBL is full of salts
    frags = Chem.GetMolFrags(m, asMols=True, sanitizeFrags=False)
    if len(frags) > 1:
        m = max(frags, key=lambda f: f.GetNumHeavyAtoms())
        try:
            Chem.SanitizeMol(m)
        except Exception:
            return None
    n = m.GetNumHeavyAtoms()
    if n < 8 or n > 50:
        return None
    if not (150.0 <= Descriptors.MolWt(m) <= 600.0):
        return None
    for a in m.GetAtoms():
        if a.GetSymbol() not in ALLOWED:
            return None
    try:
        s = sf.encoder(Chem.MolToSmiles(m))
    except Exception:
        return None
    if s is None:
        return None
    return s, (ik.split("-")[0] if ik else "")


def robin_keys_and_selfies():
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    from rdkit.Chem.inchi import MolToInchiKey
    from ribotac.data import build_compound_table
    from ribotac.tokens import smiles_to_selfies

    tbl, _ = build_compound_table()
    keys, sel, keep = set(), [], []
    for cid, smi in zip(tbl.compound_id, tbl.smiles):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        try:
            keys.add(MolToInchiKey(m).split("-")[0])
        except Exception:
            pass
        s = smiles_to_selfies(smi)
        if s is not None:
            sel.append(s)
            keep.append(cid)
    return keys, sel, keep, tbl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="0 = all of ChEMBL")
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-len", type=int, default=MAX_LEN)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    print("reading ROBIN ...", flush=True)
    robin_keys, robin_sel, robin_ids, tbl = robin_keys_and_selfies()
    print(f"  {len(robin_sel)} ROBIN molecules, {len(robin_keys)} connectivity keys")

    print("reading ChEMBL ...", flush=True)
    rows = []
    with gzip.open(CHEMREPS, "rt") as f:
        header = f.readline().rstrip("\n").split("\t")
        i_smi, i_ik = header.index("canonical_smiles"), header.index("standard_inchi_key")
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) > max(i_smi, i_ik) and p[i_smi]:
                rows.append((p[i_smi], p[i_ik]))
            if a.limit and len(rows) >= a.limit:
                break
    print(f"  {len(rows)} ChEMBL entries", flush=True)

    print(f"filtering + encoding on {a.workers} workers ...", flush=True)
    with Pool(a.workers) as pool:
        res = pool.map(_prep, rows, chunksize=400)

    kept, leak = [], 0
    for r in res:
        if r is None:
            continue
        s, ck = r
        if ck and ck in robin_keys:
            leak += 1
            continue
        kept.append(s)
    print(f"  passed filters: {len(kept) + leak}")
    print(f"  dropped as ROBIN overlap: {leak}")
    print(f"  pretraining corpus: {len(kept)}")

    from ribotac.tokens import build_vocab
    print("building shared vocab ...", flush=True)
    vocab = build_vocab(kept + robin_sel, max_len=a.max_len)
    print(f"  vocab {vocab.size} tokens, max_len {vocab.max_len}")
    vocab.save(f"{OUT}/vocab.json")

    def encode_all(lst, name):
        """Returns the token array and the indices of `lst` that survived.

        Molecules longer than max_len are dropped, so anything stored
        alongside the array must be filtered by the same indices or the rows
        silently stop lining up with their labels.
        """
        ids, keep_idx, drop = [], [], 0
        for i, s in enumerate(lst):
            e = vocab.encode(s)
            if e is None:
                drop += 1
            else:
                ids.append(e)
                keep_idx.append(i)
        arr = np.asarray(ids, dtype=np.uint16)
        np.save(f"{OUT}/{name}.npy", arr)
        print(f"  {name}: {arr.shape} ({drop} too long/unknown)")
        return arr, np.asarray(keep_idx)

    print("encoding ...", flush=True)
    encode_all(kept, "chembl")
    rob, rob_keep = encode_all(robin_sel, "robin")
    rid = np.asarray(robin_ids)[rob_keep]
    assert len(rid) == len(rob), "robin ids and token rows must line up"
    np.save(f"{OUT}/robin_ids.npy", rid)
    print("\ndone ->", OUT)


if __name__ == "__main__":
    main()
