"""Build the per-residue RNA condition bank for conditional generation.

ROBIN is a binding assay: it says *that* a compound binds a construct, never
*where*. So the "pocket" is an assumption, and this module is built to make the
strength of that assumption explicit per residue rather than to hide it.

Each target becomes an (L, D) bank, one row per RiNALMo token:

    [0:1280]   RiNALMo giga-v1 per-residue state      (pretrained, frozen)
    [1280:1289] loop-type one-hot, 9 classes          (ViennaRNA, or G4 rules)
    [1289]     unpaired probability from the partition function
    [1290]     pocket prior in [0, 1]

The pocket prior is graded by how much is actually known:

  * 4 riboswitches with a holo PDB structure -> 1.0 on residues within 5 A of
    the native ligand, mapped through a global alignment of the PDB construct
    onto the ROBIN construct. These are the only residues in the whole dataset
    where "pocket" means something experimental.
  * other folded targets -> unpaired probability restricted to non-helical
    elements (hairpin/internal/bulge/multiloop), the Inforna premise that small
    molecules bind RNA at non-canonical, non-helical sites.
  * G-quadruplexes -> ViennaRNA cannot fold these at all, so loops between
    G-tracts are marked instead and the fold-based channels are zeroed.

ViennaRNA cannot predict pseudoknots. All four pseudoknotted targets happen to
be the riboswitches that have experimental structures, so the two sources of
pocket information complement rather than overlap.
"""
from __future__ import annotations

import os
import re
import urllib.request
from dataclasses import dataclass

import numpy as np
import torch

PDB_CACHE = "/home/jovyan/RIBOTAC/data/pdb_cache"

LOOP_CLASSES = ["stem", "hairpin", "internal", "bulge", "multiloop",
                "exterior", "g4_tract", "g4_loop", "terminal"]
LOOP_IDX = {c: i for i, c in enumerate(LOOP_CLASSES)}

# target -> (pdb id, ligand chem-comp id). Only these four have a holo
# structure with a genuine bound ligand; verified by PDB sequence search.
HOLO = {
    "PreQ1":  ("3FU2", "PRF"),
    "SAM_ll": ("2QWY", "SAM"),
    "ZTP":    ("5BTP", "AMZ"),
    "TPP":    ("2GDI", "TPP"),
}

RNA_RESNAMES = {"A", "U", "G", "C", "RA", "RU", "RG", "RC",
                "ADE", "URA", "GUA", "CYT"}


# --------------------------------------------------------------------------
# secondary structure
# --------------------------------------------------------------------------
def loop_types(ss: str) -> list[str]:
    """Classify every position of a dot-bracket string by its enclosing loop.

    Paired positions are 'stem'. Unpaired positions take the type of the loop
    that directly contains them, decided by the number of helices branching
    off that loop and whether unpaired bases sit on one or both strands.
    """
    n = len(ss)
    pt = [0] * (n + 1)
    stack: list[int] = []
    for i, c in enumerate(ss, 1):
        if c == "(":
            stack.append(i)
        elif c == ")":
            j = stack.pop()
            pt[j], pt[i] = i, j
    if stack:
        raise ValueError("unbalanced dot-bracket")

    types = ["stem"] * n

    def scan(lo: int, hi: int, closing: tuple[int, int] | None) -> None:
        unpaired, branches = [], []
        k = lo
        while k <= hi:
            if pt[k] == 0:
                unpaired.append(k)
                k += 1
            else:
                branches.append((k, pt[k]))
                k = pt[k] + 1
        if closing is None:
            t = "exterior"
        elif not branches:
            t = "hairpin"
        elif len(branches) == 1:
            i, j = closing
            b0, b1 = branches[0]
            left, right = b0 - i - 1, j - b1 - 1
            t = "internal" if (left and right) else "bulge"
        else:
            t = "multiloop"
        for u in unpaired:
            types[u - 1] = t
        for b0, b1 in branches:
            scan(b0 + 1, b1 - 1, (b0, b1))

    scan(1, n, None)
    return types


def fold(seq: str) -> tuple[str, list[str], np.ndarray]:
    """MFE structure, per-residue loop type, and unpaired probability."""
    import RNA
    fc = RNA.fold_compound(seq)
    ss, _ = fc.mfe()
    fc.exp_params_rescale(_)
    fc.pf()
    bpp = fc.bpp()                      # 1-indexed, upper triangular
    n = len(seq)
    paired = np.zeros(n)
    for i in range(1, n + 1):
        for j in range(i + 1, n + 1):
            p = bpp[i][j]
            if p:
                paired[i - 1] += p
                paired[j - 1] += p
    return ss, loop_types(ss), np.clip(1.0 - paired, 0.0, 1.0)


def g4_annotate(seq: str) -> list[str]:
    """G-tract vs loop for a G-quadruplex, which ViennaRNA cannot fold."""
    types = ["g4_loop"] * len(seq)
    for m in re.finditer(r"G{2,}", seq):
        for i in range(m.start(), m.end()):
            types[i] = "g4_tract"
    return types


# --------------------------------------------------------------------------
# experimental pockets
# --------------------------------------------------------------------------
def _fetch_cif(pdb_id: str) -> str:
    os.makedirs(PDB_CACHE, exist_ok=True)
    path = os.path.join(PDB_CACHE, f"{pdb_id.lower()}.cif")
    if not os.path.exists(path):
        url = f"https://files.rcsb.org/download/{pdb_id.upper()}.cif"
        req = urllib.request.Request(url, headers={"User-Agent": "research-client/1.0"})
        with urllib.request.urlopen(req, timeout=60) as r, open(path, "wb") as f:
            f.write(r.read())
    return path


def holo_pocket(pdb_id: str, ligand: str, robin_seq: str,
                cutoff: float = 5.0) -> tuple[np.ndarray, dict]:
    """Residues of `robin_seq` within `cutoff` A of `ligand` in `pdb_id`.

    The PDB construct and the ROBIN construct are different molecules (often
    different organisms), so the contact set is mapped across a global
    alignment. The returned report carries the alignment identity: a low value
    means the mapping should not be trusted.
    """
    from Bio.PDB import MMCIFParser
    from Bio.Align import PairwiseAligner

    st = MMCIFParser(QUIET=True).get_structure(pdb_id, _fetch_cif(pdb_id))
    model = next(iter(st))

    lig_atoms = [a for res in model.get_residues()
                 if res.get_resname().strip() == ligand
                 for a in res.get_atoms() if a.element != "H"]
    if not lig_atoms:
        raise ValueError(f"ligand {ligand} not found in {pdb_id}")
    lig = np.array([a.get_coord() for a in lig_atoms])

    # longest RNA chain
    best, best_res = None, []
    for ch in model:
        res = [r for r in ch
               if r.get_resname().strip() in RNA_RESNAMES and r.id[0] == " "]
        if len(res) > len(best_res):
            best, best_res = ch.id, res
    if len(best_res) < 10:
        raise ValueError(f"no RNA chain in {pdb_id}")

    pdb_seq = "".join(r.get_resname().strip()[-1] for r in best_res).replace("T", "U")
    contact = np.zeros(len(best_res))
    for k, r in enumerate(best_res):
        xyz = np.array([a.get_coord() for a in r.get_atoms() if a.element != "H"])
        if len(xyz) and np.min(np.linalg.norm(xyz[:, None] - lig[None], axis=-1)) <= cutoff:
            contact[k] = 1.0

    al = PairwiseAligner()
    al.mode, al.match_score, al.mismatch_score = "global", 2.0, -1.0
    al.open_gap_score, al.extend_gap_score = -5.0, -0.5
    aln = al.align(robin_seq, pdb_seq)[0]
    mask = np.zeros(len(robin_seq))
    matched = ident = 0
    for (rs, re_), (ps, pe) in zip(aln.aligned[0], aln.aligned[1]):
        for off in range(re_ - rs):
            matched += 1
            if robin_seq[rs + off] == pdb_seq[ps + off]:
                ident += 1
            if contact[ps + off]:
                mask[rs + off] = 1.0
    report = dict(pdb=pdb_id, ligand=ligand, pdb_chain=best,
                  pdb_len=len(pdb_seq), robin_len=len(robin_seq),
                  aligned=matched,
                  identity=round(ident / max(matched, 1), 3),
                  coverage=round(matched / len(robin_seq), 3),
                  contacts_pdb=int(contact.sum()), contacts_mapped=int(mask.sum()))
    return mask, report


# --------------------------------------------------------------------------
# assembly
# --------------------------------------------------------------------------
@dataclass
class ConditionBank:
    cond: torch.Tensor     # (T, L, D)
    valid: torch.Tensor    # (T, L) 1 where a real token sits
    meta: list[dict]
    dim: int

    def __len__(self) -> int:
        return self.cond.shape[0]


def build_condition_bank(device="cpu", verbose=True) -> ConditionBank:
    from ribotac.rna_encoder import load_rna_bank

    rna, valid, meta = load_rna_bank(device="cpu")
    T, L, E = rna.shape
    extra = len(LOOP_CLASSES) + 2
    cond = torch.zeros(T, L, E + extra, dtype=torch.float32)
    cond[:, :, :E] = rna

    for t, m in enumerate(meta):
        seq = m["sequence"]
        n = len(seq)
        n_tok = int(valid[t].sum().item())
        # RiNALMo emits CLS + residues + EOS
        if n_tok != n + 2:
            raise ValueError(f"{m['target']}: {n_tok} tokens for {n} residues")
        is_g4 = m["structure_type"] == "G-quadruplex"

        if is_g4:
            types = g4_annotate(seq)
            p_unp = np.zeros(n)
            ss = "." * n
        else:
            ss, types, p_unp = fold(seq)

        pocket = np.zeros(n)
        src = "none"
        if m["target"] in HOLO:
            pdb, lig = HOLO[m["target"]]
            pocket, rep = holo_pocket(pdb, lig, seq)
            src = f"holo:{pdb}"
            m["pocket_report"] = rep
        elif is_g4:
            pocket = np.array([1.0 if ty == "g4_loop" else 0.0 for ty in types])
            src = "g4_loops"
        else:
            # Non-helical elements are the Inforna premise. Exterior
            # single-strand is accessible but a poorer site, so it is
            # down-weighted -- unless the construct has no helix at all, in
            # which case there is nothing to prefer and it is all we have.
            soft = {"hairpin", "internal", "bulge", "multiloop"}
            n_bp = ss.count("(")
            ext_w = 1.0 if n_bp == 0 else 0.3
            w = [1.0 if ty in soft else (ext_w if ty == "exterior" else 0.0)
                 for ty in types]
            pocket = np.array([w[i] * p_unp[i] for i in range(n)])
            src = "unfolded" if n_bp == 0 else "ss_loops"

        # residues occupy token positions 1..n; CLS/EOS get 'terminal'
        cond[t, 0, E + LOOP_IDX["terminal"]] = 1.0
        cond[t, n + 1, E + LOOP_IDX["terminal"]] = 1.0
        for i, ty in enumerate(types):
            cond[t, i + 1, E + LOOP_IDX[ty]] = 1.0
        cond[t, 1:n + 1, E + len(LOOP_CLASSES)] = torch.tensor(p_unp, dtype=torch.float32)
        cond[t, 1:n + 1, E + len(LOOP_CLASSES) + 1] = torch.tensor(pocket, dtype=torch.float32)

        m.update(mfe_structure=ss, n_basepairs=ss.count("("), pocket_source=src,
                 pocket_residues=int((pocket > 0.5).sum()),
                 pocket_weight=float(pocket.sum()))
        if verbose:
            print(f"{m['target']:<16} {m['structure_type']:<20} {n:>3}nt  "
                  f"pocket={src:<11} strong={int((pocket>0.5).sum()):>3} "
                  f"weight={pocket.sum():6.2f}")

    return ConditionBank(cond.to(device), valid.to(device), meta, E + extra)


if __name__ == "__main__":
    bank = build_condition_bank()
    print(f"\nbank {tuple(bank.cond.shape)}  dim={bank.dim}")
    print("\n=== experimental pocket mappings ===")
    for m in bank.meta:
        if "pocket_report" in m:
            r = m["pocket_report"]
            print(f"{m['target']:<8} {r['pdb']}/{r['ligand']}  chain {r['pdb_chain']}  "
                  f"pdb {r['pdb_len']}nt vs robin {r['robin_len']}nt  "
                  f"aligned {r['aligned']} id={r['identity']} cov={r['coverage']}  "
                  f"contacts {r['contacts_pdb']}->{r['contacts_mapped']}")
