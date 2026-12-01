import math
import os
import random
import sys
from collections import Counter

# Puts the project root on the import path so this file can be run from any
# folder, including VS Code's Run button. __file__ is this script's own path, so
# unlike "..", it does not depend on where python was launched from.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scipy import stats

from folding import fold_dna
from reward import terms, total_multiplicative

KMER_SIZES = (4, 5, 6)


# chargaff_balance
# Input: seq, a DNA string.
# Output: two numbers from 0 to 1, (A/T balance, G/C balance).
# Purpose: Chargaff's second parity rule says that within one DNA strand A is
# roughly equal to T and G is roughly equal to C. Real DNA obeys it; the reward
# never checks it. 1.0 means perfectly balanced, 0.0 means one base is absent.
# This is what catches a sequence that avoids folding by starving one partner.
def chargaff_balance(seq):
    a, c, g, t = (seq.count(b) for b in "ACGT")
    return min(a, t) / max(a, t, 1), min(g, c) / max(g, c, 1)


# kmer_freqs
# Input: seqs, a list of DNA strings. k, the k-mer length.
# Output: a dict mapping each k-mer to its frequency.
# Purpose: summarizes composition. Used at k of 4, 5 and 6, which the reward
# never looks at, so it is a held-out measure of realism.
def kmer_freqs(seqs, k):
    counts = Counter(s[i:i + k] for s in seqs for i in range(len(s) - k + 1))
    total = sum(counts.values())
    return {kmer: n / total for kmer, n in counts.items()}


# js_divergence
# Input: p and q, two k-mer frequency dicts.
# Output: a number from 0 to 1, lower meaning more similar.
# Purpose: Jensen-Shannon divergence between two compositions. Symmetric, and
# finite even when one side lacks a k-mer the other has.
def js_divergence(p, q):
    total = 0.0
    for key in set(p) | set(q):
        pi, qi = p.get(key, 0.0), q.get(key, 0.0)
        mid = 0.5 * (pi + qi)
        if pi > 0:
            total += 0.5 * pi * math.log2(pi / mid)
        if qi > 0:
            total += 0.5 * qi * math.log2(qi / mid)
    return total


# sequence_kmer_gap
# Input: seq, one DNA string. ref_freqs, the reference k-mer frequencies from a
# held-out set of real promoters. k, the k-mer length.
# Output: one number, lower meaning the sequence looks more like real DNA.
# Purpose: measures realism for a single sequence rather than for a whole group.
# Pooling every sequence of a method into one frequency table gives one number
# with no spread, which cannot be bootstrapped or tested. Scoring each sequence
# on its own gives one value per sequence, so the same confidence intervals and
# paired t-tests used for the reward apply to realism as well.
def sequence_kmer_gap(seq, ref_freqs, k):
    return js_divergence(kmer_freqs([seq], k), ref_freqs)


# measure
# Input: seq, a DNA string. ref_kmers, a dict of k to reference k-mer
# frequencies, or None to skip the realism metrics.
# Output: a dict of every per-sequence number we report.
# Purpose: one place that defines what gets measured, so every method is scored
# identically. Folding and the reward come from our objective; MFE, the two
# Chargaff balances and the k-mer gaps are all held out from it.
def measure(seq, ref_kmers=None):
    folding, complexity, composition, repeat = terms(seq)
    at_balance, gc_balance = chargaff_balance(seq)
    _, mfe = fold_dna(seq)
    row = {
        "reward": total_multiplicative(seq),
        "folding": folding,
        "complexity": complexity,
        "composition": composition,
        "repeat": repeat,
        "mfe": mfe,
        "chargaff_at": at_balance,
        "chargaff_gc": gc_balance,
    }
    if ref_kmers:
        for k in KMER_SIZES:
            row[f"kmer{k}"] = sequence_kmer_gap(seq, ref_kmers[k], k)
    return row


# bootstrap_ci
# Input: values, a list of numbers. n_boot, how many resamples. alpha, so 0.05
# gives a 95 percent interval. seed, for reproducibility.
# Output: (mean, low, high).
# Purpose: a confidence interval without assuming the values are normal. This is
# the bootstrap procedure from the Model Evaluation lecture: resample the values
# with replacement, recompute the mean, repeat, then take percentiles of those
# means. Use it on any metric where you want error bars.
def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    values = list(values)
    if len(values) < 2:
        v = values[0] if values else float("nan")
        return v, float("nan"), float("nan")
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    low = means[int(alpha / 2 * n_boot)]
    high = means[int((1 - alpha / 2) * n_boot)]
    return sum(values) / n, low, high


# paired_ttest
# Input: a and b, two equal-length lists of measurements, paired so that a[i] and
# b[i] come from the same seed or the same test case.
# Output: a dict with the mean difference, the t statistic, the p value, Cohen's
# d effect size, and whether p is below 0.05.
# Purpose: the test from the Model Evaluation lecture for deciding whether two
# algorithms really differ. It works on the differences c_i = a_i - b_i, so
# pairing by seed removes the variation that both methods share. scipy's
# ttest_rel is two-tailed, which is what we want: we are asking whether the two
# differ, not assuming in advance which way.
def paired_ttest(a, b):
    a, b = list(a), list(b)
    if len(a) != len(b):
        raise ValueError("paired test needs equal-length, matched samples")
    diffs = [x - y for x, y in zip(a, b)]
    mean_diff = sum(diffs) / len(diffs)
    t_stat, p_value = stats.ttest_rel(a, b)
    spread = (sum((d - mean_diff) ** 2 for d in diffs) / (len(diffs) - 1)) ** 0.5
    return {
        "mean_difference": mean_diff,
        "t": float(t_stat),
        "p": float(p_value),
        "cohens_d": mean_diff / spread if spread else float("inf"),
        "significant_at_05": bool(p_value < 0.05),
    }


# summarize_group
# Input: name, what to call the method. seqs, its generated sequences.
# ref_kmers, the held-out reference frequencies, or None. n_boot and seed,
# passed to bootstrap_ci.
# Output: a dict of metric name to (mean, low, high), plus the raw per-sequence
# values so they can be fed to paired_ttest.
# Purpose: turns a set of sequences into the row of a results table.
def summarize_group(name, seqs, ref_kmers=None, n_boot=2000, seed=0):
    rows = [measure(s, ref_kmers) for s in seqs]
    out = {"method": name, "n": len(seqs), "raw": {}}
    for key in rows[0]:
        values = [r[key] for r in rows]
        out["raw"][key] = values
        out[key] = bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return out


# format_table
# Input: groups, a list of dicts from summarize_group. metrics, which keys to show.
# Output: a printable string.
# Purpose: prints each method as "mean [low, high]" so every number in the paper
# carries its uncertainty. Metrics missing from a group are left blank rather
# than crashing, so a run without the reference k-mers still prints.
def format_table(groups, metrics=("reward", "folding", "mfe", "chargaff_gc", "kmer4")):
    width = max(len(g["method"]) for g in groups) + 2
    header = f"{'method':{width}}{'n':>4}" + "".join(f"{m:>26}" for m in metrics)
    lines = [header, "-" * len(header)]
    for g in groups:
        line = f"{g['method']:{width}}{g['n']:>4}"
        for m in metrics:
            if m not in g:
                line += f"{'':>26}"
                continue
            mean, low, high = g[m]
            cell = f"{mean:.3f} [{low:.3f},{high:.3f}]"
            line += f"{cell:>26}"
        lines.append(line)
    return "\n".join(lines)