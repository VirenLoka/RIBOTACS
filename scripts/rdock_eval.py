"""rDock virtual screening against the four riboswitch pockets.

rDock, not Vina/smina. Vina-family scoring functions are parameterised on
protein-ligand complexes; rDock descends from RiboDock and ships RNA-specific
formal-charge definitions (its RbtIonicAtoms.prm is branched from
RbtRNAScoringFunction.prm and is keyed by nucleotide residue). An earlier smina
control could not separate ROBIN actives from decoys at all (AUROC 0.508-0.552).

Order of business is unchanged: prove the method on known answers before
letting it judge anything generated. The retrospective control docks ROBIN's
real actives and real inactives for the target and reports AUROC and EF1%. A
target that fails the control is reported as untrustworthy rather than used.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/jovyan/RIBOTAC")

from ribotac.condition import HOLO, _fetch_cif, RNA_RESNAMES   # noqa: E402

# The bioconda rdock=2013.1 build segfaults on any receptor at all (verified
# on a 24-atom benzamide), so the 24.04.204_legacy build is used instead.
# Open Babel comes from the other env, which is only a file converter here.
RDOCK = "/home/jovyan/.conda/envs/rdock2"
RBT_ROOT = f"{RDOCK}/share/rDock"
OBABEL = "/home/jovyan/.conda/envs/rdock_env/bin/obabel"
WORK = "/home/jovyan/RIBOTAC/data/rdock"
RUNS = "/home/jovyan/RIBOTAC/runs"

SYSTEM_PRM = """RBT_PARAMETER_FILE_V1.00
TITLE {title}

RECEPTOR_FILE {receptor}
RECEPTOR_FLEX 3.0

SECTION MAPPER
    SITE_MAPPER RbtLigandSiteMapper
    REF_MOL {ref}
    RADIUS 8.0
    SMALL_SPHERE 1.0
    MIN_VOLUME 100
    MAX_CAVITIES 1
    VOL_INCR 0.0
    GRIDSTEP 0.5
END_SECTION

SECTION CAVITY
    SCORING_FUNCTION RbtCavityGridSF
    WEIGHT 1.0
END_SECTION
"""


def renv() -> dict:
    e = dict(os.environ)
    e["RBT_ROOT"] = RBT_ROOT
    e["PATH"] = f"{RDOCK}/bin:" + e.get("PATH", "")
    e["LD_LIBRARY_PATH"] = f"{RDOCK}/lib:" + e.get("LD_LIBRARY_PATH", "")
    return e


def _fix_receptor_mol2(path: str) -> int:
    """Make an Open Babel MOL2 readable by rDock, in place.

    Three things are wrong with the default output for a nucleic acid:
      * the MOLECULE counts line declares 0 substructures and no
        @<TRIPOS>SUBSTRUCTURE section is written, which rDock rejects;
      * residue names carry their index (G1, A2), so they never match
        rDock's per-residue tables;
      * phosphate oxygens are named OP1/OP2 (current PDB nomenclature) while
        rDock's RbtIonicAtoms.prm keys them as O1P/O2P. Without the rename the
        backbone formal charges are silently never applied -- and those
        charges are most of what makes RNA docking work.
    """
    import collections
    lines = open(path).read().split("\n")
    ai, bi = lines.index("@<TRIPOS>ATOM"), lines.index("@<TRIPOS>BOND")
    subs: "collections.OrderedDict[int, tuple[str,int]]" = collections.OrderedDict()
    fixed = []
    for ln in lines[ai + 1:bi]:
        p = ln.split()
        if len(p) >= 8:
            nm = {"OP1": "O1P", "OP2": "O2P", "OP3": "O3P"}.get(p[1], p[1])
            if nm != p[1]:
                ln = ln.replace(f" {p[1]:<9s}", f" {nm:<9s}", 1)
            sid = int(p[6])
            if sid not in subs:
                subs[sid] = (re.sub(r"\d+$", "", p[7]) or p[7], int(p[0]))
        fixed.append(ln)
    lines[ai + 1:bi] = fixed
    c = lines[2].split()
    lines[2] = f" {c[0]} {c[1]} {len(subs)} 0 0"
    lines[3] = "PROTEIN"
    sub = ["@<TRIPOS>SUBSTRUCTURE"] + [
        f"{sid:7d} {nm:<8s} {root:7d} RESIDUE           4 A     {nm:<4s}  1 ROOT"
        for sid, (nm, root) in subs.items()]
    open(path, "w").write("\n".join(lines).rstrip("\n") + "\n"
                          + "\n".join(sub) + "\n")
    return len(subs)


def prepare_target(name: str, pdb_id: str, ligand: str) -> str:
    """RNA-only MOL2 receptor + native ligand SD + cavity. Returns the .prm."""
    from Bio.PDB import MMCIFParser, PDBIO, Select
    d = f"{WORK}/{name}"
    os.makedirs(d, exist_ok=True)
    prm = f"{d}/system.prm"
    if os.path.exists(f"{d}/system.as"):
        return prm

    st = MMCIFParser(QUIET=True).get_structure(pdb_id, _fetch_cif(pdb_id))
    model = next(iter(st))
    best, n_best = None, 0
    for ch in model:
        n = sum(1 for r in ch
                if r.get_resname().strip() in RNA_RESNAMES and r.id[0] == " ")
        if n > n_best:
            best, n_best = ch.id, n

    class Rec(Select):
        def accept_residue(self, r):
            return r.get_resname().strip() in RNA_RESNAMES and r.id[0] == " "

        def accept_chain(self, c):
            return c.id == best

    # Structures often carry several copies of the native ligand (2QWY has
    # three SAM, in chains A/B/C). Using all of them as the cavity reference
    # makes the site mapper span the whole structure. Keep only the copy
    # actually bound to the receptor chain being docked against.
    rec_atoms = np.array([a.get_coord() for r in model[best]
                          if r.get_resname().strip() in RNA_RESNAMES
                          for a in r.get_atoms()])
    copies = [r for r in model.get_residues()
              if r.get_resname().strip() == ligand]
    if not copies:
        raise RuntimeError(f"ligand {ligand} not found in {pdb_id}")

    def _contact(res):
        xyz = np.array([a.get_coord() for a in res.get_atoms()])
        return np.min(np.linalg.norm(xyz[:, None] - rec_atoms[None], axis=-1))

    chosen = min(copies, key=_contact)
    print(f"  {len(copies)} copies of {ligand}; using chain "
          f"{chosen.get_parent().id} resid {chosen.id[1]} "
          f"({_contact(chosen):.2f} A from receptor chain {best})", flush=True)

    class Lig(Select):
        def accept_residue(self, r):
            return r is chosen

    io = PDBIO()
    io.set_structure(st)
    io.save(f"{d}/receptor.pdb", Rec())
    io.save(f"{d}/native.pdb", Lig())

    # rDock wants an all-atom MOL2 receptor; RNA needs its hydrogens built.
    subprocess.run([OBABEL, f"{d}/receptor.pdb", "-O", f"{d}/receptor.mol2",
                    "-h", "--partialcharge", "gasteiger"],
                   check=True, capture_output=True, env=renv())
    n_sub = _fix_receptor_mol2(f"{d}/receptor.mol2")
    print(f"  receptor: {n_sub} residues, MOL2 patched for rDock", flush=True)
    subprocess.run([OBABEL, f"{d}/native.pdb", "-O", f"{d}/native.sd", "-h"],
                   check=True, capture_output=True, env=renv())

    open(prm, "w").write(SYSTEM_PRM.format(
        title=name, receptor=f"{d}/receptor.mol2", ref=f"{d}/native.sd"))
    r = subprocess.run([f"{RDOCK}/bin/rbcavity", "-was", "-d", "-r", prm],
                       capture_output=True, text=True, env=renv(), cwd=d)
    vol = [l.strip() for l in r.stdout.splitlines()
           if l.strip().lower().startswith("total volume")]
    print(f"  cavity: {vol[0] if vol else 'volume not reported'}", flush=True)
    if vol and vol[0].split()[-2] == "0":
        raise RuntimeError(f"{name}: cavity has zero volume")
    if not os.path.exists(f"{d}/system.as"):
        raise RuntimeError(f"rbcavity failed for {name}: {r.stdout[-400:]} {r.stderr[-400:]}")
    return prm


def _embed_chunk(args):
    """Write a multi-record 3D SD file for one chunk of SMILES."""
    smis, path, off = args
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem
    RDLogger.DisableLog("rdApp.*")
    w = Chem.SDWriter(path)
    kept = []
    for i, smi in enumerate(smis):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        m = Chem.AddHs(m)
        p = AllChem.ETKDGv3()
        p.randomSeed = 0xC0FFEE
        if AllChem.EmbedMolecule(m, p) != 0:
            continue
        try:
            AllChem.MMFFOptimizeMolecule(m, maxIters=400)
        except Exception:
            pass
        m.SetProp("_Name", f"L{off + i}")
        w.write(m)
        kept.append(off + i)
    w.close()
    return path, kept


def _dock_chunk(args):
    prm, sdin, nruns = args
    out = sdin[:-3] + "_out"
    cmd = [f"{RDOCK}/bin/rbdock", "-i", sdin, "-o", out, "-r", prm,
           "-p", f"{RBT_ROOT}/data/scripts/dock.prm", "-n", str(nruns)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, timeout=7200,
                       env=renv())
    except Exception:
        return {}
    best: dict[str, float] = {}
    try:
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        for m in Chem.SDMolSupplier(out + ".sd"):
            if m is None or not m.HasProp("SCORE.INTER"):
                continue
            nm = m.GetProp("_Name")
            sc = float(m.GetProp("SCORE.INTER"))
            if nm not in best or sc < best[nm]:
                best[nm] = sc
    except Exception:
        return {}
    return best


def dock_many(smiles, prm, workers, nruns, tag):
    d = f"/tmp/claude-1000/s/504820587804/scratchpad/rd_{tag}"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d, exist_ok=True)
    n = max(1, len(smiles) // workers + 1)
    chunks = [(smiles[i:i + n], f"{d}/c{i}.sd", i)
              for i in range(0, len(smiles), n)]
    with ProcessPoolExecutor(workers) as ex:
        built = list(ex.map(_embed_chunk, chunks))
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(_dock_chunk, [(prm, p, nruns) for p, k in built if k]))
    scores = {}
    for r in res:
        scores.update(r)
    out = []
    for i, smi in enumerate(smiles):
        v = scores.get(f"L{i}")
        if v is not None:
            out.append((smi, v))
    return out


def ef(act, dec, frac=0.01):
    """Enrichment factor; rDock SCORE.INTER is better when more negative."""
    allsc = [(s, 1) for s in act] + [(s, 0) for s in dec]
    allsc.sort(key=lambda x: x[0])
    n = max(1, int(round(len(allsc) * frac)))
    base = len(act) / len(allsc)
    return (sum(l for _, l in allsc[:n]) / n) / base if base > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-act", type=int, default=150)
    ap.add_argument("--dec-mult", type=int, default=3)
    ap.add_argument("--nruns", type=int, default=15)
    ap.add_argument("--workers", type=int, default=56)
    ap.add_argument("--samples", default=f"{RUNS}/samples.json")
    ap.add_argument("--out", default=f"{RUNS}/rdock.json")
    a = ap.parse_args()

    from sklearn.metrics import roc_auc_score
    from ribotac.data import build_compound_table
    tbl, _ = build_compound_table()
    hit = tbl.y_hit * tbl.mask
    names = tbl.targets["target"].tolist()
    rng = np.random.default_rng(0)
    gen = json.load(open(a.samples)) if os.path.exists(a.samples) else {}

    report = {}
    for tname, (pdb, lig) in HOLO.items():
        t = names.index(tname)
        print(f"\n=== {tname}  ({pdb}, native {lig}) ===", flush=True)
        try:
            prm = prepare_target(tname, pdb, lig)
        except Exception as e:
            print(f"  receptor prep failed: {e}", flush=True)
            continue

        act_i = np.where(hit[:, t] > 0)[0]
        dec_i = np.where((hit[:, t] == 0) & (tbl.mask[:, t] > 0))[0]
        act = list(tbl.smiles[rng.choice(act_i, min(a.n_act, len(act_i)),
                                         replace=False)])
        dec = list(tbl.smiles[rng.choice(dec_i, min(a.n_act * a.dec_mult,
                                                    len(dec_i)), replace=False)])
        print(f"  docking {len(act)} actives + {len(dec)} inactives "
              f"(rDock, {a.nruns} runs each) ...", flush=True)
        ra = dock_many(act, prm, a.workers, a.nruns, f"{tname}_a")
        rd = dock_many(dec, prm, a.workers, a.nruns, f"{tname}_d")
        sa = np.array([s for _, s in ra])
        sd = np.array([s for _, s in rd])
        if len(sa) < 20 or len(sd) < 40:
            print(f"  too few poses ({len(sa)}/{len(sd)}); skipping", flush=True)
            continue
        auc = roc_auc_score(np.r_[np.ones(len(sa)), np.zeros(len(sd))],
                            np.r_[-sa, -sd])
        e1, e5 = ef(sa, sd, 0.01), ef(sa, sd, 0.05)
        ok = auc >= 0.55
        print(f"  actives {np.median(sa):7.2f}   inactives {np.median(sd):7.2f}"
              f"   AUROC {auc:.3f}   EF1% {e1:.2f}   EF5% {e5:.2f}   "
              f"-> {'USABLE' if ok else 'NOT TRUSTWORTHY'}", flush=True)
        entry = dict(pdb=pdb, ligand=lig, n_act=len(sa), n_dec=len(sd),
                     raw_active=[[m, float(v)] for m, v in ra],
                     raw_inactive=[[m, float(v)] for m, v in rd],
                     median_active=float(np.median(sa)),
                     median_inactive=float(np.median(sd)),
                     auroc=float(auc), ef1=float(e1), ef5=float(e5),
                     trustworthy=bool(ok))

        if tname in gen:
            own = list(gen[tname])[:a.n_act]
            cross = [s for u, v in gen.items() if u != tname
                     for s in list(v)[:max(1, a.n_act // 3)]][:a.n_act]
            ro = dock_many(own, prm, a.workers, a.nruns, f"{tname}_g")
            rc = dock_many(cross, prm, a.workers, a.nruns, f"{tname}_x")
            so = np.array([s for _, s in ro])
            sc = np.array([s for _, s in rc])
            if len(so) >= 20 and len(sc) >= 20:
                spec = roc_auc_score(np.r_[np.ones(len(so)), np.zeros(len(sc))],
                                     np.r_[-so, -sc])
                print(f"  generated-for-{tname} {np.median(so):7.2f}   "
                      f"generated-for-others {np.median(sc):7.2f}   "
                      f"specificity AUROC {spec:.3f}", flush=True)
                entry.update(median_generated=float(np.median(so)),
                             median_cross=float(np.median(sc)),
                             specificity_auroc=float(spec),
                             best_generated=sorted(ro, key=lambda x: x[1])[:5])
        report[tname] = entry

    os.makedirs(RUNS, exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")
    if report:
        good = [k for k, v in report.items() if v["trustworthy"]]
        print(f"targets where rDock passes the retrospective control: "
              f"{good if good else 'NONE'}")


if __name__ == "__main__":
    main()
