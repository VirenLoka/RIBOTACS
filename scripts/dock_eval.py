"""Structure-based check on the four riboswitches with experimental pockets.

Docking is only trustworthy here if it first reproduces something known, so the
script runs a retrospective control before it judges anything generated: dock
ROBIN's real actives and real inactives for the target and report EF1%. If the
control cannot enrich real actives, that target's verdict on generated
molecules is reported as untrustworthy rather than quietly used.

The generative question is specificity, not raw score: molecules generated FOR
this target are docked into this pocket alongside molecules generated for the
OTHER riboswitches and alongside random library compounds. A model whose
conditioning does nothing scores the same for all three.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/jovyan/RIBOTAC")

from ribotac.condition import HOLO, _fetch_cif, RNA_RESNAMES   # noqa: E402

RUNS = "/home/jovyan/RIBOTAC/runs"
DOCK = "/home/jovyan/RIBOTAC/data/dock"
SMINA = "/home/jovyan/.local/bin/smina"


def prepare_receptor(pdb_id: str, ligand: str) -> tuple[str, str]:
    """Split the holo structure into an RNA-only receptor and its native ligand."""
    from Bio.PDB import MMCIFParser, PDBIO, Select
    os.makedirs(DOCK, exist_ok=True)
    rec = f"{DOCK}/{pdb_id}_receptor.pdb"
    lig = f"{DOCK}/{pdb_id}_native.pdb"
    if os.path.exists(rec) and os.path.exists(lig):
        return rec, lig

    st = MMCIFParser(QUIET=True).get_structure(pdb_id, _fetch_cif(pdb_id))
    model = next(iter(st))
    best, n_best = None, 0
    for ch in model:
        n = sum(1 for r in ch if r.get_resname().strip() in RNA_RESNAMES and r.id[0] == " ")
        if n > n_best:
            best, n_best = ch.id, n

    class Rec(Select):
        def accept_residue(self, r):
            return r.get_resname().strip() in RNA_RESNAMES and r.id[0] == " "

        def accept_chain(self, c):
            return c.id == best

    class Lig(Select):
        def accept_residue(self, r):
            return r.get_resname().strip() == ligand

    io = PDBIO()
    io.set_structure(st)
    io.save(rec, Rec())
    io.save(lig, Lig())
    return rec, lig


def _embed(args):
    """SMILES -> a single 3D conformer written to SDF. Returns path or None."""
    smi, path = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    m = Chem.AddHs(m)
    p = AllChem.ETKDGv3()
    p.randomSeed = 0xC0FFEE
    if AllChem.EmbedMolecule(m, p) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=400)
    except Exception:
        pass
    w = Chem.SDWriter(path)
    w.write(m)
    w.close()
    return path


def _dock(args):
    rec, native, ligsdf, exhaust = args
    out = ligsdf.replace(".sdf", "_out.sdf")
    cmd = [SMINA, "-r", rec, "-l", ligsdf, "--autobox_ligand", native,
           "--autobox_add", "4", "-o", out, "--num_modes", "1",
           "--exhaustiveness", str(exhaust), "--cpu", "1", "--seed", "0", "--quiet"]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    except Exception:
        return None
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        for m in Chem.SDMolSupplier(out):
            if m is not None and m.HasProp("minimizedAffinity"):
                return float(m.GetProp("minimizedAffinity"))
    except Exception:
        return None
    return None


def dock_many(smiles, rec, native, workers, exhaust, tag):
    tmp = tempfile.mkdtemp(prefix=f"dock_{tag}_", dir="/tmp/claude-1000/s/504820587804/scratchpad")
    jobs = [(s, f"{tmp}/{i}.sdf") for i, s in enumerate(smiles)]
    with ProcessPoolExecutor(workers) as ex:
        paths = list(ex.map(_embed, jobs, chunksize=4))
    ok = [(s, p) for (s, _), p in zip(jobs, paths) if p]
    with ProcessPoolExecutor(workers) as ex:
        scores = list(ex.map(_dock, [(rec, native, p, exhaust) for _, p in ok],
                             chunksize=1))
    return [(s, sc) for (s, _), sc in zip(ok, scores) if sc is not None]


def ef(scores_act, scores_dec, frac=0.01):
    """Enrichment factor: lower (more negative) smina score is better."""
    allsc = [(s, 1) for s in scores_act] + [(s, 0) for s in scores_dec]
    allsc.sort(key=lambda x: x[0])
    n = max(1, int(round(len(allsc) * frac)))
    top = sum(l for _, l in allsc[:n])
    base = len(scores_act) / len(allsc)
    return (top / n) / base if base > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", default=f"{RUNS}/samples.json",
                    help="{target: [smiles, ...]} written by sample_targets.py")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--exhaustiveness", type=int, default=8)
    ap.add_argument("--out", default=f"{RUNS}/docking.json")
    a = ap.parse_args()

    from sklearn.metrics import roc_auc_score
    from ribotac.data import build_compound_table
    tbl, _ = build_compound_table()
    split = np.load("/home/jovyan/RIBOTAC/data/corpus/split.npz",
                    allow_pickle=True)["split"]
    hit = tbl.y_hit * tbl.mask
    names = tbl.targets["target"].tolist()
    rng = np.random.default_rng(0)

    gen = json.load(open(a.samples)) if os.path.exists(a.samples) else {}
    if not gen:
        print(f"no samples at {a.samples}; running retrospective control only")

    report = {}
    for tname, (pdb, lig) in HOLO.items():
        t = names.index(tname)
        rec, native = prepare_receptor(pdb, lig)
        print(f"\n=== {tname}  ({pdb}, native {lig}) ===", flush=True)

        # --- retrospective control: can docking tell real actives from decoys?
        act = tbl.smiles[(hit[:, t] > 0)]
        dec_idx = np.where((hit[:, t] == 0) & (tbl.mask[:, t] > 0))[0]
        act = list(rng.choice(act, min(a.n, len(act)), replace=False))
        dec = list(tbl.smiles[rng.choice(dec_idx, min(a.n * 3, len(dec_idx)),
                                         replace=False)])
        ra = dock_many(act, rec, native, a.workers, a.exhaustiveness, f"{tname}_act")
        rd = dock_many(dec, rec, native, a.workers, a.exhaustiveness, f"{tname}_dec")
        sa = [s for _, s in ra]
        sd = [s for _, s in rd]
        if len(sa) < 20 or len(sd) < 40:
            print("  control failed to produce enough poses; skipping target")
            continue
        auc_ctrl = roc_auc_score(np.r_[np.ones(len(sa)), np.zeros(len(sd))],
                                 np.r_[-np.array(sa), -np.array(sd)])
        e1 = ef(sa, sd, 0.01)
        trust = auc_ctrl >= 0.55
        print(f"  control: real actives {np.median(sa):.2f} vs decoys "
              f"{np.median(sd):.2f} kcal/mol   AUROC {auc_ctrl:.3f}  "
              f"EF1% {e1:.2f}   -> {'usable' if trust else 'NOT TRUSTWORTHY'}",
              flush=True)
        entry = dict(pdb=pdb, ligand=lig, control_auroc=float(auc_ctrl),
                     control_ef1=float(e1), trustworthy=bool(trust),
                     median_active=float(np.median(sa)),
                     median_decoy=float(np.median(sd)))

        # --- generated molecules, if any
        if tname in gen:
            own = list(gen[tname])[:a.n]
            cross = [s for u, v in gen.items() if u != tname
                     for s in list(v)[:max(1, a.n // 3)]][:a.n]
            ro = dock_many(own, rec, native, a.workers, a.exhaustiveness, f"{tname}_gen")
            rc = dock_many(cross, rec, native, a.workers, a.exhaustiveness, f"{tname}_x")
            so = [s for _, s in ro]
            sc = [s for _, s in rc]
            if len(so) >= 20 and len(sc) >= 20:
                auc_spec = roc_auc_score(
                    np.r_[np.ones(len(so)), np.zeros(len(sc))],
                    np.r_[-np.array(so), -np.array(sc)])
                print(f"  generated for {tname}: {np.median(so):.2f}   "
                      f"generated for others: {np.median(sc):.2f}   "
                      f"specificity AUROC {auc_spec:.3f}", flush=True)
                print(f"  (reference: real actives {np.median(sa):.2f}, "
                      f"library decoys {np.median(sd):.2f})", flush=True)
                entry.update(median_generated=float(np.median(so)),
                             median_cross=float(np.median(sc)),
                             specificity_auroc=float(auc_spec),
                             best_generated=sorted(ro, key=lambda x: x[1])[:5])
        report[tname] = entry

    json.dump(report, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
