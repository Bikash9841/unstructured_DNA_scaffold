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

**Web APP**

```bash
python3 -m streamlit run app/app.py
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

**Extended evaluation**

```bash
python3 modelEval/run_evaluation.py --n 50 --weights 1 1 1
```

Runs matched-length reward validation, comparative model evaluation against
simulated annealing and other reference populations, and supplementary
sequence metrics. Pre-generated sequences are included, so model inference
or retraining is not required.

Writes evaluation results to `modelEval/results/weights_111/`. Use
`--weights 2 1 1` to evaluate the earlier folding-weighted checkpoint and
write results to `modelEval/results/weights_211/`.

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
├── modelEval/
│   ├── baselines.py          random DNA and simulated annealing
│   ├── evaluation.py         evaluation metrics and statistical tests
│   ├── generate_samples.py   generates base and fine-tuned model sequences
│   ├── run_evaluation.py     extended evaluation entry point
│   ├── training_metrics.py   earlier training log analysis
│   ├── generated/            saved base and fine-tuned model sequences
│   │   ├── hyenadna_untrained.txt
│   │   ├── hyenadna_trained_211.txt
│   │   ├── hyenadna_trained_111.txt
│   │   └── hyenadna_trained_111.meta.txt
│   └── results/              evaluation results and statistical comparisons
│       ├── weights_211/      earlier folding-weighted checkpoint
│       └── weights_111/      main equal-weight checkpoint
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

1000 generated sequences against four comparison groups:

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

## Extended model evaluation

The `modelEval/` directory evaluates both the earlier folding-weighted checkpoint
with reward weights `(2, 1, 1)` and the main equal-weight checkpoint with
reward weights `(1, 1, 1)`, extending the evaluation in `eval/evaluations.ipynb`.
The same evaluation protocol is used for both checkpoints, with separate
saved sequences and result directories.

The evaluation is divided into three stages:

1. **Reward validation** — compares the six reward terms across designed
   barcodes, random DNA, human promoters, base HyenaDNA and tuned HyenaDNA.
   All populations are evaluated at 25 nt to control for sequence length.
2. **Model comparison** — compares 50 sequences per method at 300 nt, including
   simulated annealing as a classical optimization baseline.
3. **Supplementary metrics** — measures 6-mer Jensen–Shannon divergence,
   complementary nucleotide balance and sequence diversity to examine
   trade-offs beyond the training objective.

**Reward validation.** One random 25 nt window is extracted from each longer
sequence to match the length of the designed barcodes. We use 500 sequences
per reference population and 50 per HyenaDNA model.

| group | folding | 95% CI |
|---|---|---|
| barcodes | 0.733 | [0.715, 0.751] |
| random DNA | 0.712 | [0.691, 0.733] |
| human promoters | 0.628 | [0.606, 0.651] |
| base HyenaDNA | 0.748 | [0.679, 0.815] |
| **tuned (2, 1, 1)** | **0.932** | [0.894, 0.967] |
| **tuned (1, 1, 1)** | **0.949** | [0.911, 0.980] |

Barcodes score higher than promoters on the folding reward, although their
difference from random DNA is not statistically significant. The 5-mer
repetition term saturates near 1.0 across populations at this length,
showing that some reward terms are length-dependent. The equal-weight model
also receives a mean complexity reward of 0.549 at 25 nt, reinforcing the
need for length-specific calibration.

**Simulated annealing.** Inspired by R2oDNA Designer, the baseline starts
from random DNA and proposes single-nucleotide substitutions with a budget
of 500 reward evaluations per sequence. Annealing optimizes the product of
the six reward terms, while GRPO optimizes the weighted sum of the three
reward groups.

**Comparative results — folding-weighted checkpoint (2, 1, 1).**
50 sequences per method at 300 nt, with a maximum additive reward of 4:

| group | additive | multiplicative | folding | 6-mer divergence | G/C balance | diversity |
|---|---|---|---|---|---|---|
| **tuned (2, 1, 1)** | **3.455** | 0.482 | **0.930** | 0.884 | 0.394 | 0.673 |
| annealing | 3.293 | **0.646** | 0.647 | 0.840 | 0.816 | 0.748 |
| random DNA | 2.636 | 0.328 | 0.355 | 0.830 | 0.896 | 0.750 |
| base HyenaDNA | 2.260 | 0.205 | 0.427 | 0.829 | 0.767 | 0.740 |
| human promoters | 2.029 | 0.147 | 0.298 | 0.761 | 0.797 | 0.738 |

The tuned model achieves a higher folding reward and additive reward than
simulated annealing, while annealing performs better on its multiplicative
objective. Since the methods optimize different reward aggregations, the
comparison describes their performance under the evaluated configurations.

Mean predicted MFE improves from -25.20 to -1.31 kcal/mol after fine-tuning.
However, G/C balance decreases from 0.767 to 0.394, diversity decreases from
0.740 to 0.673, and 6-mer divergence from the promoter reference increases.

These results highlight the trade-off between reducing predicted secondary
structure and preserving other sequence properties when folding is weighted
more heavily.

**Comparative results — equal-weight checkpoint (1, 1, 1).**
50 sequences per method at 300 nt, with a maximum additive reward of 3:

| group | folding | composition | pattern | additive | multiplicative |
|---|---|---|---|---|---|
| **tuned (1, 1, 1)** | **0.888** | 0.993 | 0.940 | **2.822** | **0.829** |
| annealing | 0.647 | 0.999 | 1.000 | 2.646 | 0.646 |
| random DNA | 0.355 | 0.999 | 0.927 | 2.281 | 0.328 |
| base HyenaDNA | 0.427 | 0.779 | 0.627 | 1.833 | 0.205 |
| human promoters | 0.298 | 0.730 | 0.703 | 1.731 | 0.147 |

The equal-weight model achieves higher folding, additive and multiplicative
rewards than simulated annealing under the evaluated configurations, while
composition and pattern scores remain close to those achieved by annealing.
Composition and pattern here refer to the aggregated reward groups, not the
individual GC-content or homopolymer terms.

Compared with the earlier folding-weighted checkpoint, the equal-weight
model achieves improved G/C balance (0.394 to 0.818), diversity (0.673 to
0.726), and multiplicative reward (0.482 to 0.829), with a slightly lower
folding reward (0.930 to 0.888). Mean predicted MFE is -2.60 kcal/mol,
compared with -25.20 for the base model and -12.90 for annealing.
The mean 6-mer divergence from the promoter reference is 0.865, compared
with 0.884 for the earlier checkpoint. Diversity remains below the base
model (0.740).

The additive rewards for the two checkpoints have different weightings and
maximum values and should not be directly compared. The comparison with
annealing uses different optimization objectives and does not establish
general superiority over classical optimization.

**Statistical evaluation.** We use bootstrap 95% confidence intervals,
Kolmogorov–Smirnov tests for reward validation, and Welch's t-tests for
comparative model evaluation, with Holm–Bonferroni correction for multiple
comparisons. All seven predeclared comparisons in the 300 nt evaluation
remain significant after correction for both checkpoints.

### Running the extended evaluation

```bash
# main equal-weight checkpoint
python3 modelEval/run_evaluation.py --n 50 --weights 1 1 1 --validation-n 500

# earlier folding-weighted checkpoint
python3 modelEval/run_evaluation.py --n 50 --weights 2 1 1 --validation-n 500

# smaller test run in a separate output directory
python3 modelEval/run_evaluation.py --n 5 --weights 1 1 1 --skip-validation --results-dir modelEval/results/smoke_111

# skip the matched-length reward validation
python3 modelEval/run_evaluation.py --n 50 --weights 1 1 1 --skip-validation
```

The evaluation uses the saved sequences in `modelEval/generated/` and does
not require a GPU. `--weights` selects both the trained sequence file and
additive scoring weights. The default is `(2, 1, 1)` to preserve the original
evaluation configuration. Results are written to the corresponding
`weights_211/` or `weights_111/` directory under `modelEval/results/`.
Running the same configuration again overwrites its result CSVs; use
`--results-dir` to keep test runs or repeated evaluations separate.

**Generate evaluation samples (optional)**

```bash
python3 modelEval/generate_samples.py --n 50 --out new_untrained
python3 modelEval/generate_samples.py --trained --n 50 --out new_trained_211
python3 modelEval/generate_samples.py --state-dict artifacts/hyenadna_vienna_equal_reward_weights_tuned.pt --n 50 --out new_trained_111
```

The `--trained` flag loads `artifacts/hyenadna_vienna_tuned.pt`.
Use `--state-dict` to specify a different checkpoint.

The `--out` flag allows new samples to be generated without overwriting the
original evaluation sequences. `run_evaluation.py` reads
`hyenadna_untrained.txt` and either `hyenadna_trained_211.txt` or
`hyenadna_trained_111.txt` from `modelEval/generated/`, depending on the
selected weights. To evaluate newly generated samples, preserve the original
files and use the corresponding filenames above. Generation also writes a
`.meta.txt` file recording the checkpoint and sampling settings.

**Training metrics**

```bash
python3 modelEval/training_metrics.py
```

Summarizes the earlier 200-step training log, including reward progression,
policy entropy, KL divergence and within-group reward variation.
Use `--csv` to specify another compatible training log.

**Evaluation outputs**

| file | contents |
|---|---|
| `comparison.csv` | model comparison and supplementary sequence metrics |
| `reward_validation.csv` | reward validation tests and adjusted p-values |
| `reward_validation_scores.csv` | individual reward scores at 25 nt |
| `tests_300bp.csv` | Welch's t-tests, effect sizes and adjusted p-values |

All four files are stored under `modelEval/results/weights_211/` for the
original evaluation presented in Section 4.2 of the project report and under
`modelEval/results/weights_111/` for the additional equal-weight evaluation.
The original results are preserved unchanged. Newly generated `comparison.csv`
files also include the selected reward weights and the aggregated
`composition_group` and `pattern_group` scores.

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