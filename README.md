# RIBOTAC — RNA-conditioned generative design of small-molecule binders

Goal: a **flow-matching generative model** that, conditioned on a target RNA,
samples small molecules likely to bind it. Trained on the positives in ROBIN
and steered at sampling time with classifier-free guidance.

> **History.** This repo previously held a bidirectional cross-attention
> *classifier* (RiNALMo x MoLFormer) intended as a differentiable validator for
> soft-prompted generation. It was removed on 2026-12-15: across six targets it
> did not beat ECFP4/descriptor baselines (mean dAUROC +0.004, 95% CI
> [-0.037, +0.046]), and no result survived multiple-testing correction. Its
> numbers live in the project memory, not here.

## Layout

```
data/ROBIN/              the dataset, untouched upstream checkout
  extracted_dataset/     ROBIN_targets.csv, ROBIN_compound_target_long.csv
  ml_dataset/            compounds.csv
embeddings/
  rna_giga-v1.pkl        per-residue RiNALMo giga-v1 states, 27 RNA targets
RiNALMo/                 upstream RiNALMo checkout (model code + weights loader)
ribotac/
  data.py                ROBIN -> compound x target label matrices
  rna_encoder.py         RiNALMo loader (no flash-attn) + load_rna_bank()
scripts/
  extract_rna_embeddings.py   regenerates embeddings/rna_giga-v1.pkl
```

## Environment

`/home/jovyan/RIBOTAC/.venv`, built with `--system-site-packages` on top of the
`harness` conda env (py3.11, torch 2.14.1+cu126, transformers 5.19, rdkit,
sklearn, lightning). The disk is at 95%, so the env is a thin overlay rather
than a clone.

**Always export these** — the Rust tokenizer and scipy both exhaust the thread
pool on this box otherwise:

```bash
export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 \
       OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       PYTHONPATH=/home/jovyan/RIBOTAC
```

Use **`cuda:1`**. GPU 0 is occupied by another job.

## RNA representations

`scripts/extract_rna_embeddings.py` runs RiNALMo **giga-v1** (650M, embed_dim
1280) over the 27 cleaned RNA sequences, one at a time so no result depends on
a padding neighbour, and stores **per-residue** states (CLS at index 0, EOS
last) — not a pooled vector, so downstream conditioning can attend to
individual nucleotides.

`ribotac.rna_encoder.load_rinalmo()` stubs out `flash_attn` and splits the
checkpoint's packed `Wqkv` into `to_q/to_k/to_v` under the `(three h d)`
layout. This is verified, not assumed: `verify_mlm()` recovers **49.1%** of
masked nucleotides on the real ROBIN targets, against 25.2% and 29.2% for the
two competing layouts and ~25% for chance.

## Data decisions

* **RNA only.** The 9 DNA G-quadruplex targets are dropped; RiNALMo is an RNA
  model. 27 targets remain, 612,669 screened pairs, 3,741 positives (0.61%).
* **`RRE2B` and `RRE2B_MeA` are byte-identical** once `(m6A)` is stripped, since
  RiNALMo has no modified-base token. Any split must force them together;
  otherwise the "unseen" target is literally in train.
* `ENE_A9` is two strands joined in the source by the word `" and "`; they are
  concatenated 5'->3' (RiNALMo has no chain-break token).
* Labels are a thresholded continuous measurement
  (`Z_treated>=3 AND Z_final>=3 AND CV_treated<130`), not ground truth.
* ROBIN is a **binding** assay over a pooled library. It reports that a
  compound binds a target, never *where* on the target it binds. Pocket
  identity is therefore a modelling assumption throughout, not a label.

## The model

**Discrete flow matching over SELFIES tokens, cross-attending to a per-residue
RNA condition, steered by classifier-free guidance.**

```
ribotac/
  data.py        ROBIN -> compound x target label matrices
  rna_encoder.py RiNALMo loader (no flash-attn) + load_rna_bank()
  condition.py   (27, 86, 1291) condition bank: RiNALMo state + loop type
                 + unpaired probability + graded pocket prior
  tokens.py      SELFIES vocab; validity is a guarantee, not a metric
  split.py       series-aware split (Tanimoto 0.55 OR specific shared scaffold)
  flow.py        masked-interpolant discrete flow + adaLN-zero DiT + CFG
scripts/
  prepare_corpus.py  ChEMBL 37 -> filtered SELFIES arrays + shared vocab
  make_split.py      cache + audit the series-aware split
  pretrain.py        unconditional prior on ChEMBL
  finetune.py        conditional stage on ROBIN positives
  sample_targets.py  generate per target under CFG
  evaluate.py        conditional specificity vs the 0.616 ceiling
  dock_eval.py       smina into the 4 experimental riboswitch pockets
```

Interpolant: x_0 is all-`[MASK]`, x_1 is a molecule, and at time t each position
independently shows its true token with probability t. The network is the
denoiser p(x_1 | x_t, t, RNA); sampling walks t from 0 to 1, unmasking as it
goes. Guided logits are **renormalised before** they set the unmasking rate —
in the discrete case an unnormalised CFG combination changes *how fast* tokens
unmask, not only which token is chosen.

### Why two stages

ROBIN's per-target actives are ~180 singleton chemotypes (FEASIBILITY.md §2),
far too few to learn chemistry from. So ChEMBL supplies the prior and ROBIN
only steers it. Pretraining is given no RNA condition at all rather than a fake
one, so the cross-attention is trained solely by the conditional stage.

**Leakage guard.** 9,283 ChEMBL molecules matched a ROBIN compound by InChIKey
connectivity block — 38% of the ROBIN library — and are dropped from the
pretraining corpus. Without that, a held-out active could be memorised during
pretraining and the evaluation would measure recall, not generation.

### Promiscuity weighting

133 compounds hit >=5 targets and carry 25.5% of all positives. In the
conditional stream each positive is weighted 1/n_targets_hit, so they cannot
teach the model to emit the same pan-RNA binder under every condition; they
still appear in the unconditional stream, where that is exactly the right
distribution.
