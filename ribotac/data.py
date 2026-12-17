"""ROBIN pair data for the RIBOTAC validator.

RNA targets only (RiNALMo is an RNA model, so the 9 DNA G-quadruplexes are
dropped). One dataset item is a *compound*, carrying its labels against every
RNA target it was screened against. Batching by compound rather than by pair
means MoLFormer runs once per molecule instead of once per pair, which is a
~27x saving, and it leaves the molecule gradient path untouched.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

ROBIN = "/home/jovyan/RIBOTAC/data/ROBIN"
TARGETS_CSV = f"{ROBIN}/extracted_dataset/ROBIN_targets.csv"
LONG_CSV = f"{ROBIN}/extracted_dataset/ROBIN_compound_target_long.csv"
COMPOUNDS_CSV = f"{ROBIN}/ml_dataset/compounds.csv"

SEQ_COL = "Sequence (5' to 3')"

# Two sequences in ROBIN are not plain nucleotide strings.
#   RRE2B_MeA embeds literal "(m6A)" for methylated adenosine
#   ENE_A9 joins two strands with the literal word " and "
# RiNALMo has no modified-base token and no chain-break token, so m6A collapses
# to A and the two ENE strands are concatenated 5'->3' in the order given.
def clean_sequence(seq: str) -> str:
    seq = seq.replace("(m6A)", "A").replace(" and ", "")
    seq = "".join(seq.split()).upper()
    if not set(seq) <= set("ACGU"):
        raise ValueError(f"non-ACGU residues remain: {sorted(set(seq) - set('ACGU'))}")
    return seq


def load_targets() -> pd.DataFrame:
    """The 27 RNA targets, cleaned, with leave-target-out grouping."""
    t = pd.read_csv(TARGETS_CSV)
    t = t[t["Biomolecule Type"] == "RNA"].copy()
    t["sequence"] = t[SEQ_COL].map(clean_sequence)
    t = t.rename(columns={"Nucleic Acid Target": "target",
                          "Structure Type": "structure_type"})
    t = t[["target", "structure_type", "sequence", "Hit Rate"]].reset_index(drop=True)

    # Targets whose cleaned sequences collide are indistinguishable to the RNA
    # encoder (RRE2B / RRE2B_MeA differ only by methylation). They must share a
    # leave-target-out fold or the held-out target is literally in train.
    t["loto_group"] = t.groupby("sequence").ngroup()
    t["target_idx"] = np.arange(len(t))
    return t


def _id_alias_map(comp: pd.DataFrame) -> dict[str, str]:
    """ml_dataset merged 77 duplicate-structure groups; map merged ids back."""
    alias = {cid: cid for cid in comp["compound_id"]}
    for cid, merged in zip(comp["compound_id"], comp["merged_ids"].fillna("")):
        for other in str(merged).split("|"):
            other = other.strip()
            if other:
                alias[other] = cid
    return alias


def build_pairs() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    targets = load_targets()
    comp = pd.read_csv(COMPOUNDS_CSV)
    alias = _id_alias_map(comp)

    long = pd.read_csv(LONG_CSV)
    stats = {"pairs_all": len(long), "targets_all": long["Target"].nunique()}

    long = long[long["Target"].isin(set(targets["target"]))].copy()
    stats["pairs_rna"] = len(long)

    long["compound_id"] = long["Name"].map(alias)
    stats["pairs_unmapped_compound"] = int(long["compound_id"].isna().sum())
    long = long.dropna(subset=["compound_id"])

    # Merged duplicates screened under several ids collapse to one row per
    # (compound, target): max keeps "hit against this target at least once",
    # consistent with how ml_dataset built its compound-level labels.
    agg = (long.groupby(["compound_id", "Target"], sort=False)
               .agg(hit=("Hit", "max"), z=("Z_score_treated", "max"))
               .reset_index())
    stats["pairs_after_merge"] = len(agg)
    stats["positives"] = int(agg["hit"].sum())
    stats["hit_rate"] = float(agg["hit"].mean())
    return agg, targets, stats


@dataclass
class CompoundTable:
    """Dense compound x target label matrices, aligned to targets.target_idx."""
    compound_id: np.ndarray      # (N,)
    smiles: np.ndarray           # (N,)
    scaffold_split: np.ndarray   # (N,) train/valid/test
    y_hit: np.ndarray            # (N, T) float32, 0/1, meaningless where mask==0
    y_z: np.ndarray              # (N, T) float32
    mask: np.ndarray             # (N, T) float32, 1 = screened
    targets: pd.DataFrame

    def __len__(self) -> int:
        return len(self.compound_id)


def build_compound_table() -> tuple[CompoundTable, dict]:
    agg, targets, stats = build_pairs()
    comp = pd.read_csv(COMPOUNDS_CSV)[["compound_id", "smiles", "scaffold_split"]]
    comp = comp[comp["compound_id"].isin(set(agg["compound_id"]))].reset_index(drop=True)

    row = {c: i for i, c in enumerate(comp["compound_id"])}
    col = dict(zip(targets["target"], targets["target_idx"]))
    N, T = len(comp), len(targets)

    y_hit = np.zeros((N, T), dtype=np.float32)
    y_z = np.zeros((N, T), dtype=np.float32)
    mask = np.zeros((N, T), dtype=np.float32)
    ri = agg["compound_id"].map(row).to_numpy()
    ci = agg["Target"].map(col).to_numpy()
    y_hit[ri, ci] = agg["hit"].to_numpy(dtype=np.float32)
    y_z[ri, ci] = agg["z"].to_numpy(dtype=np.float32)
    mask[ri, ci] = 1.0

    stats.update(n_compounds=N, n_targets=T,
                 screened_cells=int(mask.sum()),
                 split_counts=comp["scaffold_split"].value_counts().to_dict())
    return CompoundTable(comp["compound_id"].to_numpy(), comp["smiles"].to_numpy(),
                         comp["scaffold_split"].to_numpy(), y_hit, y_z, mask,
                         targets), stats


if __name__ == "__main__":
    tbl, stats = build_compound_table()
    print(json.dumps(stats, indent=2, default=str))
    t = tbl.targets
    print(f"\n{len(t)} RNA targets, {t.loto_group.nunique()} LOTO groups")
    dup = t[t.duplicated("sequence", keep=False)]
    if len(dup):
        print("sequence collisions (forced into one fold):",
              dup.groupby("sequence")["target"].apply(list).tolist())
    print("\nlen range", t.sequence.str.len().min(), "-", t.sequence.str.len().max())
    print("per-target screened:", tbl.mask.sum(0).astype(int).tolist())
    print("per-target positives:", (tbl.y_hit * tbl.mask).sum(0).astype(int).tolist())
