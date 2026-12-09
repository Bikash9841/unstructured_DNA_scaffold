# Reinforcement Learning for Unstructured DNA Scaffold Generation

Fine-tuning the [HyenaDNA](https://huggingface.co/LongSafari/hyenadna-medium-160k-seqlen-hf)
genomic foundation model with **GRPO** (Group Relative Policy Optimization) to
generate 300 bp **biophysically neutral** DNA — sequence that folds as little as
possible, keeps a balanced base composition, and carries no repetitive structure.

Useful as spacers, linkers and filler in synthetic constructs, where the DNA has
to be present but must not *do* anything. Rather than training on a curated
corpus, neutrality is defined as a scoring function and the model is optimized
against it with reinforcement learning.

---

## Quickstart

```bash
conda create -n <env_name> python=3.13
conda activate <env_name>
pip install -r requirements.txt
```

**Train**

```bash
python3 -m src.model.train --epochs 1
```

Writes weights and tokenizer to `artifacts/`, metrics to `outputs/metrics/`,
and training-curve figures to `outputs/plots/`.

**Generate**

```bash
python3 -m src.model.inference                # one sequence
python3 -m src.model.inference -n 20 --out scaffolds.fasta
python3 -m src.model.inference --prompt TATGAGGACGAATCTCCCGCTTATA
```

Prints each sequence with its reward breakdown; `--out` writes FASTA.

**Notebooks**

- `tests/notebooks/GRPO_finetune.ipynb` — the complete training walkthrough.
- `eval/evaluations.ipynb` — reproduces every evaluation figure and table.

---

## Project structure

```
dna_scaffold/
├── src/
│   ├── model/
│   │   ├── model.py          loads HyenaDNA and applies the three TRL patches
│   │   ├── train.py          GRPO training entry point
│   │   └── inference.py      CLI generator
│   └── utils/
│       ├── config.py         paths, TOTAL_LEN, checkpoint and dataset names
│       ├── reward1.py        the six reward terms and their three groups
│       ├── reward_func.py    the reward functions GRPOTrainer consumes
│       ├── folding.py        ViennaRNA wrapper (fold_dna)
│       ├── helper_functions.py  logit mask, dataset builder, loading, sampling
│       ├── generate_plots.py training-curve figures
│       └── evaluate_reward.py
├── eval/evaluations.ipynb    base vs tuned vs barcodes vs promoters vs random
├── tests/                    unit tests + the training walkthrough notebook
├── data/                     orthogonal 25-mer barcode FASTA
├── artifacts/                trained weights and tokenizers
├── outputs/{metrics,plots}/  training metrics and figures
└── final_report/             the written report
```

---

## How it works

**Model.** `hyenadna-medium-160k-seqlen-hf`, a character-level genomic LM.
Three patches in `model.py` make it run inside TRL's `GRPOTrainer`:

1. An **ACGT-only logit mask** — `lm_head` has 16 outputs for a 12-token
   vocabulary, and the padding logits crash sampling. Masking everything but the
   four bases also stops special tokens appearing mid-sequence.
2. **Length-aware generation** — `max_completion_length` is one global number, so
   a seeded prompt would overshoot. The patch counts the prompt's nucleotides and
   generates only the remainder, keeping every sequence at exactly 300 nt.
3. A **forward kwarg filter** — HyenaDNA's `forward()` rejects `attention_mask`,
   which TRL always passes.

**Prompts.** 1000 per epoch: 30% start from `[BOS]` and write all 300 bases, 70%
continue a 25 bp orthogonal barcode and write the remaining 275. Both the seed
and the completion are scored, so the model is accountable for the junction.

**Reward.** Three functions, summed by TRL at equal weight. Each is the *worst*
of its members rather than their average, so a strong term cannot mask a broken
one:

| reward function | terms it combines |
|---|---|
| `folding` | ViennaRNA MFE per base and paired fraction |
| `composition` | GC level (40–60%) and strand parity (A≈T, G≈C) |
| `pattern` | k-mer entropy, homopolymer runs, 5-mer over-representation |

Every cutoff was calibrated by simulation against random 300 bp DNA, so
chance-level sequence scores ~1.0 on the constraint terms and ~0.37 on folding.

---

## Results

100 generated sequences against four comparison groups:

| group | folding | composition | pattern | total |
|---|---|---|---|---|
| **tuned** | **0.886** | **0.992** | **0.932** | **2.809** |
| barcodes (validated neutral) | 0.744 | 0.872 | 0.948 | 2.565 |
| random DNA | 0.351 | 0.998 | 0.940 | 2.290 |
| base HyenaDNA | 0.429 | 0.758 | 0.577 | 1.764 |
| human promoters | 0.301 | 0.690 | 0.715 | 1.706 |

Folding more than doubles over the base model with Cliff's δ = 1.0 against base,
random and promoters — every generated sequence outscores every sequence in those
groups — while composition and pattern stay at random-DNA level.

Human promoters score *below* random DNA on folding: natural regulatory sequence
is more structured than chance, which is why neutral DNA has to be designed
rather than sampled from the genome.

**Reward hacking, and the fix.** Weighting folding at 2× the other terms produced
folding 0.944 — bought by making the strand 71% pyrimidine, so almost no base had
a pairing partner left. GC content stayed in band throughout and did not catch
it; the strand-parity term did. Equal weights resolved it: parity went from 0.644
to 1.000 for 0.085 of folding. Both runs are kept in `artifacts/` as an ablation.

---

## Notes

- All reward cutoffs are calibrated for **300 nt**. Several terms are
  length-dependent (`kmer_term` counts absolute occurrences, the folding
  reference is a 300-nt genome average), so change `TOTAL_LEN` and the thresholds
  need recalibrating.
- Generation runs 300 sequential forward passes over the growing prefix, with no
  state caching. A single 300 nt sequence takes ~2.2 s on one A100; batched
  generation amortizes this heavily.

---

You can find the complete report of the project in the **`final_report/`** folder.