# Feasibility — RNA-conditioned flow matching for small-molecule generation on ROBIN

Analysis date 2026-12-15. Every number below was computed on the ROBIN data in
this repo or queried from the PDB; nothing is quoted from memory.

## Verdict in one paragraph

**Buildable, but only under a specific framing.** The RNA condition carries
real signal — target-A actives are distinguishable from other-target actives at
mean AUROC **0.616** against a permutation null of 0.498, with 18/27 targets
above 0.60. That is genuine and it is weak. The harder problem is that ROBIN's
actives contain **almost no chemical series**: 1.06–1.63 actives per chemotype,
so a per-target active set is ~180 singletons, not a handful of learnable
families. A model asked to *learn the conditional density of binders from
scratch* on that will fail. A model that gets its chemistry from a large
pretrained unconditional prior and uses the RNA only as a **weak steering
signal through CFG** is well matched to what the data can support. Set the
success bar at "conditioning measurably shifts the distribution toward the
right target", not "generates a potent binder".

## 1. The decisive test: does the condition carry signal?

If actives for SAM_ll are chemically indistinguishable from actives for TPP,
CFG has nothing to steer toward and the model emits generic RNA binders no
matter what you condition on. Tested directly: for each target, ECFP4 +
logistic regression separating *that target's actives* from *actives of other
targets* (never from inactives — that would measure "is it an RNA binder", not
"which RNA"). Scaffold-grouped 5-fold CV, so no chemical series spans folds.
Each run paired with a label-permutation null.

| | |
|---|---|
| mean AUROC | **0.616** |
| mean permutation null | 0.498 |
| targets > 0.60 | 18 / 27 |
| best | MALAT1 0.733, Glutamine_RS 0.711, SAM_ll 0.679 |
| worst | HBV 0.510, Pre_miR_21 0.533, FGFR 0.545 |

**This 0.616 is the practical ceiling on conditional specificity.** A generative
model cannot manufacture signal the data does not contain. Four targets
(HBV, Pre_miR_21, FGFR, Pre_miR_31) sit at chance and should be expected to
behave as unconditional draws.

## 2. The real obstacle: no chemical series to learn

| target | actives | chemotypes (Tanimoto 0.4) | actives / chemotype |
|---|---|---|---|
| EWSR1 | 292 | 199 | 1.47 |
| SAM_ll | 197 | 179 | **1.10** |
| MALAT1 | 191 | 117 | 1.63 |
| TPP | 163 | 136 | 1.20 |
| HBV | 54 | 49 | 1.10 |

Mean pairwise Tanimoto **within** a target's actives is 0.1129; **across**
targets 0.1084; between **random** library pairs 0.1127. Active sets are no
more self-similar than random draws from the library.

Normally a generative model learns "this scaffold family binds". Here every
active is essentially its own chemotype, so there is no family to learn. The
conditional distribution is a diffuse cloud over 13,552 scaffolds, estimated
from ~180 points. This is the single strongest argument for leaning on a
pretrained prior and against training a conditional generator from scratch.

## 3. Promiscuity: a third of the signal is target-generic

2,002 distinct compounds produce all 3,741 positives.

* **64.5%** of actives hit exactly **one** target (1,291 compounds, 34.5% of positives)
* 133 compounds hit **>=5** targets and carry **25.5%** of all positives
* one compound hits 21 of 27 targets

The 1,291 target-exclusive actives are the usable conditioning signal. The
promiscuous tail should be downweighted during conditional training or it will
teach the model to emit pan-RNA binders under every condition — but it is
exactly the right material for the **unconditional** branch of CFG.

## 4. Property space gives you nothing

| | library median | actives median |
|---|---|---|
| MW | 337 | 333 |
| logP | 2.72 | 3.11 |
| TPSA | 70.8 | 64.7 |
| QED | 0.73 | 0.71 |

Actives are marginally more lipophilic and that is all. No property filter
substitutes for the model.

## 5. The pocket question

ROBIN is a small-molecule-microarray **binding** assay over a pooled library.
It records *that* a compound binds a construct, never *where*. Pocket identity
is therefore an assumption at every point in this project, not a label.

PDB sequence-searched all 27 cleaned ROBIN sequences:

* **10 / 27** have any experimental structure
* **4 / 27** have a *holo* structure with a genuine bound ligand — and they are
  exactly the four riboswitches:

| target | PDB | native ligand |
|---|---|---|
| PreQ1 | 3FU2 | PRF, 7-deaza-7-aminomethyl-guanine (179 Da) |
| SAM_ll | 2QWY | SAM, S-adenosylmethionine (398 Da) |
| ZTP | 5BTP | AMZ, AICAR ribonucleotide (338 Da) |
| TPP | 2GDI / 9C6J | TPP, thiamine diphosphate (425 Da) |

(Lower bound — the 6 G-quadruplex targets are 10–31 nt and too short for
reliable sequence search, so their zero is a search artefact, not evidence.)
Independently, a 2026 docking preprint runs retrospective ROBIN screening on
exactly these four PDB entries, so the choice has precedent.

### Why not predict the missing pockets in 3D

CASP16's nucleic-acid assessment found RNA 3D accuracy still
**template-dependent, with "little to no success when a similar structure is
unavailable"**, and AlphaFold3 averages TM-score **0.510** on RNA against 0.898
on protein monomers. Running a pocket finder on a 0.51-TM model compounds two
unreliable steps. **Keep predicted 3D off the critical path.**

### Recommended: a residue-level condition, no fabricated geometry

Per target, an `(L, d)` bank where each residue carries three channels:

1. **RiNALMo giga-v1 per-residue embedding** (1280-d) — already extracted in
   `embeddings/rna_giga-v1.pkl`.
2. **Secondary-structure context** from ViennaRNA 2.8 (installed, verified):
   loop-type one-hot (hairpin / internal / bulge / multiloop / exterior /
   stem), pair partner, and unpaired probability from the partition function.
   This is the Inforna/2DCS premise — small molecules bind RNA at
   non-canonical, non-helical elements — and secondary structure prediction is
   far more reliable than tertiary.
3. **A soft pocket-prior mask**, graded by how much is actually known:
   * the 4 riboswitches: **hard mask** from residues within 5 A of the native
     ligand in the holo structure;
   * folded targets: unpaired-probability-weighted loop/bulge/junction residues;
   * the 6 G-quadruplexes: RNAfold is invalid for G4s, so a G4-specific
     annotation (G-tract positions, loop residues) instead.

The molecule cross-attends to this bank; CFG drops the whole condition at
p_uncond = 0.1.

**Why this shape.** It fabricates no geometry, it degrades gracefully from
"experimentally known pocket" to "nothing but sequence", and it generalises
across targets through a shared motif vocabulary rather than through global
sequence identity — which matters when there are only 27 conditions. It also
buys a free falsifiable check: **if the model has learned anything real, its
cross-attention on the four riboswitches should concentrate on the
experimentally known pocket residues.** Nothing in training tells it to, so
that is an honest test, not a fit.

Caveat found while testing: RNAfold's MFE for SAM_ll is
`...(((((......)))))..((.((((.(((........)))...))))))`, which **misses the
H-type pseudoknot** — ViennaRNA cannot predict pseudoknots. Conveniently, all
four pseudoknot targets are riboswitches with experimental structures, so the
two sources are complementary rather than overlapping.

## 6. Evaluation — the risk that is not yet covered

The previous classifier was meant to be the validator and it did not beat
ECFP4 baselines, so it cannot score generated molecules. Proposed instead, in
descending order of how much it would convince a skeptic:

1. **Conditional specificity.** Sample under condition *t* and under *t'*.
   Score both with an ECFP classifier trained only on *real* held-out actives.
   If samples for *t* do not out-score samples for *t'*, CFG did nothing. This
   is the primary metric and it is calibrated against the 0.616 ceiling.
2. **Held-out-series retrieval.** Withhold whole chemical series of target *t*
   and measure whether conditioned samples approach them in chemical space.
3. **Docking** into the 4 riboswitch holo pockets (AutoDock Vina / rDock) —
   fully external and structure-based, EF1% as in the ROBIN docking literature.
4. **Distribution health**: validity, uniqueness, novelty vs the library, FCD,
   scaffold diversity.

## 7. Risks, ranked

| risk | severity | mitigation |
|---|---|---|
| conditioning ceiling is only ~0.62 AUROC | **high** | state it up front; measure against it rather than against perfection |
| ~180 singleton chemotypes per target | **high** | pretrained unconditional prior; condition only steers |
| 25% of positives come from promiscuous compounds | medium | downweight in the conditional branch, keep for the unconditional branch |
| pocket is an assumption everywhere | medium | graded mask; riboswitch attention check |
| 4 targets sit at chance | low | exclude from headline claims |
| no trustworthy learned validator | medium | specificity test + external docking |
