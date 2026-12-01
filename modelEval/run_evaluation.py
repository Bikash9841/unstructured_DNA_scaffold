import os
import random
import sys
import time

# HERE is this folder, whatever the working directory is. Everything below is
# built from it, so the script runs the same from PowerShell inside ModelEval,
# from the project root, or from VS Code's Run button.
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))

import pandas as pd
import RNA

from baselines import (fit_markov, random_sequence, sample_markov,
                       simulated_annealing)
from evaluation import (KMER_SIZES, format_table, kmer_freqs, paired_ttest,
                        summarize_group)

LENGTH = 300
N_EVALS = 500
N_RUNS = 5
FIT_FOLD = 500
REF_FOLD = 500
PARQUET = os.path.join(HERE, "..", "testdata", "test.parquet")
GENERATED_DIR = os.path.join(HERE, "generated")
RESULTS_DIR = os.path.join(HERE, "results")

os.makedirs(GENERATED_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

RNA.params_load_DNA_Mathews2004()
RNA.cvar.noGU = 1
RNA.cvar.noLP = 1


# rnainverse
# Input: length, how long the sequence should be. seed, for the random start.
# Output: a DNA string.
# Purpose: ViennaRNA's own inverse-folding routine, asked for a structure with no
# base pairs at all. This is the one genuinely off-the-shelf published tool in
# the comparison: it ships with ViennaRNA and we did not implement or adapt it.
def rnainverse(length, seed):
    rng = random.Random(seed)
    start = "".join(rng.choice("ACGT") for _ in range(length))
    seq, _ = RNA.inverse_fold(start, "." * length)
    return seq.upper().replace("U", "T")


# load_generated
# Input: name, the file stem to look for inside the generated/ folder.
# Output: a list of DNA strings, or an empty list if the file is not there.
# Purpose: reads sequences produced elsewhere, one per line, so the HyenaDNA
# runs can join the table without this script needing a GPU. Save untrained
# samples as generated/hyenadna_untrained.txt and trained ones as
# generated/hyenadna_trained.txt.
def load_generated(name):
    path = os.path.join(GENERATED_DIR, name + ".txt")
    try:
        with open(path) as handle:
            return [line.strip().upper() for line in handle if line.strip()]
    except FileNotFoundError:
        return []


# split_promoters
# Input: nothing. Reads the promoter parquet.
# Output: three disjoint lists of promoter sequences, (fit, reference, scored).
# Purpose: keeps the Markov chain's training data, the k-mer reference set and
# the promoters that appear in the table completely separate. Fitting a Markov
# chain and then measuring its k-mer distance against the same promoters grades
# it on its own training data, which made it look more natural than real DNA.
# Shuffling once and taking three non-overlapping slices is the cross-validation
# split that removes that circularity.
def split_promoters():
    frame = pd.read_parquet(PARQUET)
    promoters = frame[frame.label == 1].sample(frac=1.0, random_state=1)
    sequences = promoters["sequence"].tolist()
    fit = sequences[:FIT_FOLD]
    reference = sequences[FIT_FOLD:FIT_FOLD + REF_FOLD]
    scored = sequences[FIT_FOLD + REF_FOLD:FIT_FOLD + REF_FOLD + N_RUNS]
    return fit, reference, scored


# build_groups
# Input: nothing. Reads the promoter parquet and the generated/ folder.
# Output: (dict of method name to sequences, dict of method name to seconds per
# sequence, dict of k to the reference k-mer frequencies).
# Purpose: assembles every method into one place so they are all scored the same
# way.
def build_groups():
    fit, reference, scored = split_promoters()
    ref_kmers = {k: kmer_freqs(reference, k) for k in KMER_SIZES}

    rng = random.Random(0)
    groups, timings = {}, {}

    start = time.time()
    groups["simulated annealing"] = [
        simulated_annealing(LENGTH, N_EVALS, s)[0] for s in range(N_RUNS)]
    timings["simulated annealing"] = (time.time() - start) / N_RUNS

    start = time.time()
    groups["RNAinverse"] = [rnainverse(LENGTH, s) for s in range(N_RUNS)]
    timings["RNAinverse"] = (time.time() - start) / N_RUNS

    markov_table = fit_markov(fit, order=3)
    start = time.time()
    groups["Markov chain (MLE)"] = [
        sample_markov(markov_table, LENGTH, 3, random.Random(s)) for s in range(N_RUNS)]
    timings["Markov chain (MLE)"] = (time.time() - start) / N_RUNS

    groups["random DNA"] = [random_sequence(LENGTH, rng) for _ in range(N_RUNS)]
    timings["random DNA"] = 0.0
    groups["real promoters"] = scored
    timings["real promoters"] = 0.0

    for name, label in [("hyenadna_untrained", "HyenaDNA untrained"),
                        ("hyenadna_trained", "HyenaDNA + GRPO")]:
        seqs = load_generated(name)
        if seqs:
            groups[label] = seqs
            timings[label] = 0.0

    return groups, timings, ref_kmers


# report_pairs
# Input: by_name, a dict of method name to its summarize_group result. pairs, a
# list of (left method, right method, metric).
# Output: nothing. Prints one line per comparison.
# Purpose: runs the paired two-tailed t-test for each comparison we care about
# and skips cleanly when a method has no sequences yet or the two groups are
# different sizes, which cannot be paired.
def report_pairs(by_name, pairs):
    for left, right, metric in pairs:
        if left not in by_name or right not in by_name:
            print(f"  {metric:12} {left} vs {right}: skipped, no sequences for one of them")
            continue
        a, b = by_name[left]["raw"][metric], by_name[right]["raw"][metric]
        if len(a) != len(b):
            print(f"  {metric:12} {left} vs {right}: skipped, {len(a)} vs {len(b)} samples")
            continue
        r = paired_ttest(a, b)
        verdict = "SIGNIFICANT" if r["significant_at_05"] else "not significant"
        print(f"  {metric:12} {left} vs {right}: diff {r['mean_difference']:+.4f}  "
              f"t={r['t']:+.2f}  p={r['p']:.4f}  d={r['cohens_d']:+.2f}  -> {verdict}")


def main():
    groups_raw, timings, ref_kmers = build_groups()
    groups = [summarize_group(name, seqs, ref_kmers)
              for name, seqs in groups_raw.items()]

    print(f"{LENGTH} bp sequences, {N_EVALS} reward evaluations per search run.")
    print(f"Markov fitted on {FIT_FOLD} promoters, k-mer reference from a "
          f"disjoint {REF_FOLD}, and the promoters in the table are disjoint "
          f"from both.")
    print("Every cell is mean [95% bootstrap CI] over 2000 resamples.\n")
    print(format_table(groups))

    print("\nHELD-OUT REALISM: per-sequence k-mer distance to the reference promoters")
    print("(lower = more natural). The reward only uses 2-mers and 3-mers, so these")
    print("are not optimized for, and each sequence is scored on its own so the")
    print("numbers carry confidence intervals.\n")
    print(format_table(groups, metrics=tuple(f"kmer{k}" for k in KMER_SIZES)))

    print(f"\n{'method':24}{'sec/seq':>10}")
    for name in groups_raw:
        print(f"{name:24}{timings[name]:>10.1f}")

    by_name = {g["method"]: g for g in groups}

    print("\nPAIRED TWO-TAILED T-TESTS on matched seeds")
    print("Does our method beat classical search on realism?")
    report_pairs(by_name, [
        ("HyenaDNA + GRPO", "simulated annealing", "kmer4"),
        ("HyenaDNA + GRPO", "simulated annealing", "reward"),
    ])
    print("Did RL change anything, and what did it cost?")
    report_pairs(by_name, [
        ("HyenaDNA + GRPO", "HyenaDNA untrained", "reward"),
        ("HyenaDNA + GRPO", "HyenaDNA untrained", "kmer4"),
        ("HyenaDNA + GRPO", "HyenaDNA untrained", "chargaff_gc"),
    ])
    print("Baseline sanity checks that do not need the trained model.")
    report_pairs(by_name, [
        ("simulated annealing", "random DNA", "reward"),
        ("simulated annealing", "random DNA", "kmer4"),
        ("simulated annealing", "Markov chain (MLE)", "reward"),
        ("Markov chain (MLE)", "random DNA", "kmer4"),
    ])

    columns = ["reward", "folding", "mfe", "chargaff_at", "chargaff_gc"]
    columns += [f"kmer{k}" for k in KMER_SIZES]
    frame = pd.DataFrame([
        {"method": g["method"], "n": g["n"],
         **{m: g[m][0] for m in columns},
         "sec_per_seq": timings[g["method"]]}
        for g in groups])
    out_path = os.path.join(RESULTS_DIR, "comparison.csv")
    frame.to_csv(out_path, index=False)
    print("\nwrote " + out_path)


if __name__ == "__main__":
    main()