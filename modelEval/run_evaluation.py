
import argparse
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import pandas as pd
import RNA

from baselines import random_sequence, simulated_annealing
from evaluation import (KMER_SIZES, TERM_NAMES, VALIDATION_WINDOW, bootstrap_ci,
                        format_table, holm_bonferroni, kfold_split, kmer_freqs,
                        load_barcodes, saturation, summarize_group,
                        validate_reward, welch_ttest, windows)

PRIMARY_LENGTH = 300
N_EVALS = 500
K_FOLDS = 5
PARQUET = os.path.join(ROOT, "data", "test.parquet")
FASTA = os.path.join(ROOT, "data", "bc25mer.240k.fasta")
GENERATED_DIR = os.path.join(HERE, "generated")
RESULTS_DIR = os.path.join(HERE, "results")

os.makedirs(GENERATED_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

RNA.params_load_DNA_Mathews2004()
RNA.cvar.noGU = 1
RNA.cvar.noLP = 1

TRAINED = "HyenaDNA+GRPO"
UNTRAINED = "HyenaDNA base"
ANNEALING = "annealing"
RANDOM = "random DNA"
REAL = "promoters"
NEUTRAL = "bc25mer"

# Declared before any test runs, so the Holm correction covers a family fixed in
# advance. Each entry answers a question the paper asks.
TEST_FAMILY = [
    (TRAINED, UNTRAINED, "folding", "training raised the folding term"),
    (TRAINED, UNTRAINED, "reward_trained", "training raised its own objective"),
    (TRAINED, UNTRAINED, "kmer6", "change in promoter-reference divergence"),
    (TRAINED, UNTRAINED, "chargaff_gc", "change in G/C balance"),
    (TRAINED, ANNEALING, "folding", "folding vs classical search"),
    (TRAINED, ANNEALING, "reward_trained", "our objective vs classical search"),
    (TRAINED, ANNEALING, "kmer6", "promoter-reference divergence vs classical search"),
]


# keeps very small p values from all printing as 0.0000.
def fmt_p(p):
    return f"{p:>9.1e}" if p < 1e-4 else f"{p:>9.4f}"


# reads sequences from generate_samples.py. trim_to must stay None when the
# caller is going to window them, or every window is the same prefix.
def load_generated(name, min_length, trim_to=None):
    path = os.path.join(GENERATED_DIR, name + ".txt")
    try:
        with open(path) as handle:
            lines = [line.strip().upper() for line in handle if line.strip()]
    except FileNotFoundError:
        return []
    kept = [s for s in lines if len(s) >= min_length]
    return [s[:trim_to] for s in kept] if trim_to else kept


# the k-fold split.
def promoter_folds():
    frame = pd.read_parquet(PARQUET)
    sequences = frame[frame.label == 1]["sequence"].tolist()
    return sequences, kfold_split(sequences, K_FOLDS, seed=1)


# assembles every method at one length.
# UPDATED: selects trained sequences from the requested checkpoint.
def build_groups(length, n_runs, promoters, folds,
                 trained_stem="hyenadna_trained_211"):
    reference = [promoters[i] for i in folds[0]]
    scored_pool = [promoters[i] for i in folds[1]]
    ref_kmers = {k: kmer_freqs(reference, k) for k in KMER_SIZES}

    rng = random.Random(0)
    groups, timings, notes = {}, {}, []

    start = time.time()
    groups[ANNEALING] = [simulated_annealing(length, N_EVALS, s)[0]
                         for s in range(n_runs)]
    timings[ANNEALING] = (time.time() - start) / n_runs

    groups[RANDOM] = [random_sequence(length, rng) for _ in range(n_runs)]
    timings[RANDOM] = 0.0

    usable = [s[:length] for s in scored_pool if len(s) >= length]
    if usable:
        groups[REAL] = usable[:n_runs]
        timings[REAL] = 0.0

    for stem, label in [("hyenadna_untrained", UNTRAINED),
                        (trained_stem, TRAINED)]:
        seqs = load_generated(stem, length, trim_to=length)
        if seqs:
            groups[label] = seqs[:n_runs]
            timings[label] = 0.0

    return groups, timings, ref_kmers, notes


# Welch's two-sample test on each declared pair.
def run_test_family(by_name):
    results = []
    for left, right, metric, question in TEST_FAMILY:
        if left not in by_name or right not in by_name:
            continue
        a = by_name[left]["raw"].get(metric)
        b = by_name[right]["raw"].get(metric)
        if not a or not b or len(a) < 2 or len(b) < 2:
            continue
        welch = welch_ttest(a, b)
        results.append({
            "left": left, "right": right, "metric": metric, "question": question,
            "p": welch["p"], "t": welch["t"], "cohens_d": welch["cohens_d"],
            "mean_difference": welch["mean_difference"],
            "n_left": welch["n_left"], "n_right": welch["n_right"],
        })
    return holm_bonferroni(results)


# asks whether the reward agrees with the bc25mer reference about which
# sequences are neutral.
# UPDATED: uses sequences from the selected checkpoint.
def stage_reward_validation(n, per_seq, promoters, seed=0,
                            trained_stem="hyenadna_trained_211"):
    if not os.path.exists(FASTA):
        print("  bc25mer FASTA not found, stage skipped\n")
        return
    rng = random.Random(seed)
    barcodes = load_barcodes(FASTA, n * 4)
    rng.shuffle(barcodes)
    pool = list(promoters)
    rng.shuffle(pool)

    groups = {
        NEUTRAL: barcodes[:n],
        RANDOM: ["".join(rng.choice("ACGT") for _ in range(VALIDATION_WINDOW))
                 for _ in range(n)],
        REAL: windows(pool[:n // per_seq + 1], VALIDATION_WINDOW, per_seq, rng)[:n],
    }
    sources = {NEUTRAL: n, RANDOM: n, REAL: n // per_seq + 1}
    for stem, label in [("hyenadna_untrained", UNTRAINED),
                        (trained_stem, TRAINED)]:
        seqs = load_generated(stem, VALIDATION_WINDOW * 2)
        if seqs:
            groups[label] = windows(seqs, VALIDATION_WINDOW, per_seq, rng)[:n]
            sources[label] = len(seqs)

    scored, rows = validate_reward(groups, NEUTRAL)
    for row in rows:
        row["p"] = row["p_ks"]
    rows = holm_bonferroni(rows)

    width = max(len(name) for name in groups) + 2
    print(f"  {'term':12}{'group':{width}}{'mean':>9}{'95% CI':>20}"
          f"{'at 1.0':>8}{'windows':>9}{'sources':>9}")
    for term in TERM_NAMES:
        for i, name in enumerate(groups):
            values = scored[name][term]
            mean, low, high = bootstrap_ci(values)
            flat = saturation(values)
            print(f"  {term if i == 0 else '':12}{name:{width}}{mean:>9.3f}"
                  f"{f'[{low:.3f}, {high:.3f}]':>20}{flat:>8.2f}"
                  f"{len(values):>9}{sources[name]:>9}")
        print()

    flat_terms = [t for t in TERM_NAMES
                  if all(saturation(scored[n][t]) > 0.95 for n in groups)]
    if flat_terms:
        print(f"  saturated at {VALIDATION_WINDOW} bp for every group: "
              f"{', '.join(flat_terms)}\n")

    if rows:
        print(f"  {'group':{width}}{'term':12}{'diff':>9}{'d':>7}{'KS':>8}"
              f"{'KS p':>9}{'p_holm':>9}")
        for r in rows:
            mark = " *" if r["significant"] else ""
            print(f"  {r['group']:{width}}{r['term']:12}{r['mean_difference']:>+9.3f}"
                  f"{r['cohens_d']:>+7.2f}{r['ks_statistic']:>8.3f}"
                  f"{fmt_p(r['p_ks'])}{fmt_p(r['p_adjusted'])}{mark}")
        pd.DataFrame(rows).to_csv(
            os.path.join(RESULTS_DIR, "reward_validation.csv"), index=False)
        pd.DataFrame([{"group": name, "term": term, "score": v}
                      for name in scored for term in scored[name]
                      for v in scored[name][term]]).to_csv(
            os.path.join(RESULTS_DIR, "reward_validation_scores.csv"), index=False)
    print()


def main():
    # UPDATED: results directory is selected using the reward weights.
    global RESULTS_DIR

    parser = argparse.ArgumentParser(
        description="Evaluate the reward, the trained model, and its output.")
    parser.add_argument("--length", type=int, default=PRIMARY_LENGTH)
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--validation-n", type=int, default=500)
    parser.add_argument("--windows-per-seq", type=int, default=1,
                        help="windows taken from each long sequence in stage 1. "
                             "1 keeps them independent; higher values inflate the "
                             "sample without adding information")
    parser.add_argument("--skip-validation", action="store_true")

    # supports both folding-weighted and equal-weight checkpoints.
    parser.add_argument(
        "--weights",
        type=int,
        nargs=3,
        default=[2, 1, 1],
        metavar=("FOLDING", "COMPOSITION", "PATTERN"),
        help="Reward weights used by the evaluated checkpoint."
    )

    # optional separate directory for smoke tests or repeated runs.
    parser.add_argument(
        "--results-dir",
        default=None,
        help="Optional output directory for this evaluation."
    )

    args = parser.parse_args()

    if args.n < 2:
        parser.error("--n must be at least 2.")

    if args.length < 1:
        parser.error("--length must be positive.")

    if args.validation_n < 2 or args.windows_per_seq < 1:
        parser.error("Invalid reward validation sample settings.")

    # match the selected weights to the generated sequence file.
    weights = tuple(args.weights)

    if weights not in ((2, 1, 1), (1, 1, 1)):
        parser.error("Supported reward weights are (2,1,1) and (1,1,1).")

    weight_tag = "".join(str(w) for w in weights)
    trained_stem = f"hyenadna_trained_{weight_tag}"

    # keep the two sets of results separate.
    RESULTS_DIR = (
        os.path.abspath(args.results_dir)
        if args.results_dir
        else os.path.join(HERE, "results", f"weights_{weight_tag}")
    )

    # check inputs before running expensive annealing evaluations.
    for stem in ("hyenadna_untrained", trained_stem):
        seqs = load_generated(stem, args.length)

        if len(seqs) < args.n:
            parser.error(
                f"{stem}.txt contains {len(seqs)} usable sequences; "
                f"{args.n} required."
            )

    os.makedirs(RESULTS_DIR, exist_ok=True)

    print(f"Reward weights: {weights}")
    print(f"Maximum additive reward: {sum(weights)}")
    print(f"Trained sequences: {trained_stem}.txt")
    print(f"Results directory: {RESULTS_DIR}\n")

    promoters, folds = promoter_folds()
    rows = []
    bar = "=" * 78

    if not args.skip_validation:
        print(f"{bar}\nSTAGE 1  REWARD VALIDATION   "
              f"reference: bc25mer | length: {VALIDATION_WINDOW} bp | "
              f"{args.windows_per_seq} window(s) per sequence\n{bar}")

        # UPDATED: select the correct trained checkpoint population.
        stage_reward_validation(
            args.validation_n,
            args.windows_per_seq,
            promoters,
            trained_stem=trained_stem
        )

    for length in [args.length]:
        print(f"{bar}\nSTAGE 2  MODEL COMPARISON   "
              f"length: {length} bp | n={args.n} | {N_EVALS} evals per search\n{bar}")

        # UPDATED: select trained sequences by checkpoint.
        groups_raw, timings, ref_kmers, notes = build_groups(
            length, args.n, promoters, folds,
            trained_stem=trained_stem
        )
        for note in notes:
            print(f"  {note}")

        # UPDATED: score every population using the same selected weights.
        groups = [
            summarize_group(name, seqs, ref_kmers, weights=weights)
            for name, seqs in groups_raw.items()
        ]
        by_name = {g["method"]: g for g in groups}

        print()
        print(format_table(groups, metrics=("reward_trained", "folding", "mfe",
                                            "kmer6", "diversity")))

        # report the three aggregated reward groups.
        print()
        print(format_table(
            groups,
            metrics=("folding", "composition_group", "pattern_group")
        ))

        print()
        print(format_table(groups, metrics=("reward", "complexity", "composition",
                                            "repeat", "symmetry")))

        print(f"\n{bar}\nSTAGE 3  SUPPLEMENTARY METRICS\n{bar}\n")
        print(format_table(groups, metrics=tuple(f"kmer{k}" for k in KMER_SIZES)))
        print()
        print(format_table(groups, metrics=("mfe", "chargaff_at", "chargaff_gc")))

        print(f"\n  {'method':18}{'sec/seq':>14}")
        for name in groups_raw:
            measured = not (timings[name] == 0.0 and name.startswith("HyenaDNA"))
            cell = f"{timings[name]:>14.2f}" if measured else f"{'not measured':>14}"
            print(f"  {name:18}{cell}")

        if True:
            ran = run_test_family(by_name)
            print(f"\n  Welch two-sample t-test, Holm-corrected over "
                  f"{len(ran)} declared comparisons\n")
            print(f"  {'comparison':46}{'diff':>9}{'d':>7}{'p':>9}{'p_holm':>9}")
            for r in ran:
                label = f"{r['left']} vs {r['right']} [{r['metric']}]"
                mark = " *" if r["significant"] else ""
                print(f"  {label:46}{r['mean_difference']:>+9.4f}"
                      f"{r['cohens_d']:>+7.2f}{fmt_p(r['p'])}"
                      f"{fmt_p(r['p_adjusted'])}{mark}")
            pd.DataFrame(ran).to_csv(
                os.path.join(RESULTS_DIR, f"tests_{length}bp.csv"), index=False)

        for g in groups:
            measured = not (timings[g["method"]] == 0.0
                            and g["method"].startswith("HyenaDNA"))
            row = {"length": length, "method": g["method"], "n": g["n"],
                   "sec_per_seq": timings[g["method"]] if measured else None}

            # record the reward configuration in the comparison CSV.
            row["weight_folding"] = weights[0]
            row["weight_composition"] = weights[1]
            row["weight_pattern"] = weights[2]

            # UPDATED: include aggregated composition and pattern scores.
            for metric in ("reward", "reward_trained", "diversity", "folding",
                           "composition_group", "pattern_group",
                           "complexity", "composition", "repeat", "symmetry",
                           "mfe", "chargaff_at", "chargaff_gc", "kmer6"):
                if metric in g:
                    row[metric] = g[metric][0]
            rows.append(row)
        print()

    pd.DataFrame(rows).to_csv(os.path.join(RESULTS_DIR, "comparison.csv"),
                              index=False)
    print(f"\n  * Holm-adjusted p < 0.05")
    print(f"  results written to {RESULTS_DIR}")


if __name__ == "__main__":
    main()
