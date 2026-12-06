import math
import os
import warnings
import random
import sys
from collections import Counter

# Puts src/utils on the import path so this file can be run from any folder,
# including VS Code's Run button. __file__ is this script's own path, so unlike
# "..", it does not depend on where python was launched from. reward1 imports
# folding directly, so that one directory is all that is needed.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "src", "utils"))

import RNA
from scipy import stats

from baselines import mean_pairwise_difference
from folding import fold_dna, load_dna_params
from reward1 import grouped_terms, terms, total_additive, total_multiplicative

KMER_SIZES = (4, 5, 6)
TERM_NAMES = ("folding", "complexity", "composition", "repeat", "symmetry", "kmer")
VALIDATION_WINDOW = 25


# ViennaRNA models G-quadruplexes only when md.gquad is set, and the reward
# leaves it off, so a sequence can score 0.0 MFE while still structured.
def mfe_with_gquad(seq):
    load_dna_params()
    md = RNA.md()
    md.noGU = 1
    md.noLP = 1
    md.temperature = 37.0
    md.gquad = 1
    _, energy = RNA.fold_compound(seq.upper(), md).mfe()
    return float(energy)


# Chargaff's second parity rule, A about equal to T and G to C within one
# strand. 1.0 is balanced, 0.0 means one base is absent.
def chargaff_balance(seq):
    a, c, g, t = (seq.count(b) for b in "ACGT")
    return min(a, t) / max(a, t, 1), min(g, c) / max(g, c, 1)


# summarizes composition.
def kmer_freqs(seqs, k):
    counts = Counter(s[i:i + k] for s in seqs for i in range(len(s) - k + 1))
    total = sum(counts.values())
    if total == 0:
        return {}
    return {kmer: n / total for kmer, n in counts.items()}


# Jensen-Shannon divergence between two compositions.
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


# realism for one sequence, so it carries a spread and can be tested.
def sequence_kmer_gap(seq, ref_freqs, k):
    return js_divergence(kmer_freqs([seq], k), ref_freqs)


# one place that defines what gets measured, so every method is scored
# identically.
def measure(seq, ref_kmers=None):
    folding, complexity, composition, repeat, symmetry, kmer = terms(seq)
    _, composition_group_score, pattern_group_score = grouped_terms(seq)
    at_balance, gc_balance = chargaff_balance(seq)
    _, mfe = fold_dna(seq)
    gquad = mfe_with_gquad(seq)
    row = {
        "reward": total_multiplicative(seq),
        "reward_trained": total_additive(seq),
        "folding": folding,
        "complexity": complexity,
        "composition": composition,
        "repeat": repeat,
        "symmetry": symmetry,
        "kmer_term": kmer,
        "composition_group": composition_group_score,
        "pattern_group": pattern_group_score,
        "mfe": mfe,
        "mfe_gquad": gquad,
        "gquad_gap": mfe - gquad,
        "purine": (seq.count("A") + seq.count("G")) / len(seq),
        "chargaff_at": at_balance,
        "chargaff_gc": gc_balance,
    }
    if ref_kmers:
        for k in KMER_SIZES:
            row[f"kmer{k}"] = sequence_kmer_gap(seq, ref_kmers[k], k)
    return row


# a confidence interval without assuming normality.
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


# the two-sample test for two different methods.
def welch_ttest(a, b):
    a, b = list(a), list(b)
    if len(a) < 2 or len(b) < 2:
        raise ValueError("each group needs at least two measurements")
    mean_a, mean_b = sum(a) / len(a), sum(b) / len(b)
    var_a = sum((x - mean_a) ** 2 for x in a) / (len(a) - 1)
    var_b = sum((x - mean_b) ** 2 for x in b) / (len(b) - 1)
    pooled = math.sqrt(((len(a) - 1) * var_a + (len(b) - 1) * var_b)
                       / (len(a) + len(b) - 2))
    t_stat, p_value = stats.ttest_ind(a, b, equal_var=False)
    return {
        "mean_difference": mean_a - mean_b,
        "t": float(t_stat),
        "p": float(p_value),
        # Zero spread means both groups are constant. If their means also match
        # there is no effect at all, so report 0 rather than an infinity that
        # would sort to the top of any table.
        "cohens_d": ((mean_a - mean_b) / pooled if pooled
                     else (0.0 if mean_a == mean_b else float("inf"))),
        "n_left": len(a),
        "n_right": len(b),
    }


# corrects for testing many hypotheses at once.
def holm_bonferroni(results, alpha=0.05):
    # A test that could not produce a p value is treated as the weakest
    # possible evidence rather than being allowed to sort to the front.
    for r in results:
        if not isinstance(r.get("p"), float) or r["p"] != r["p"]:
            r["p"] = 1.0
    order = sorted(range(len(results)), key=lambda i: results[i]["p"])
    running = 0.0
    m = len(results)
    for rank, index in enumerate(order):
        adjusted = min(1.0, (m - rank) * results[index]["p"])
        running = max(running, adjusted)
        results[index]["p_adjusted"] = running
        results[index]["significant"] = running < alpha
    return results


# k-fold partition, used to keep reference, scored and fitted promoter sets
# disjoint.
def kfold_split(items, k=5, seed=0):
    indices = list(range(len(items)))
    random.Random(seed).shuffle(indices)
    return [indices[i::k] for i in range(k)]


# the scale a k-mer gap should be read against, since 0.84 means nothing on
# its own.
def real_vs_real_floor(promoters, k_folds=5, seed=0, limit=10):
    folds = kfold_split(promoters, k_folds, seed)
    gaps = {k: [] for k in KMER_SIZES}
    for held_out in folds:
        rest = [promoters[i] for f in folds if f is not held_out for i in f]
        reference = {k: kmer_freqs(rest, k) for k in KMER_SIZES}
        for index in held_out[:limit]:
            for k in KMER_SIZES:
                gaps[k].append(sequence_kmer_gap(promoters[index], reference[k], k))
    return gaps


# turns a set of sequences into one row of a results table.
def summarize_group(name, seqs, ref_kmers=None, n_boot=2000, seed=0):
    if not seqs:
        return {"method": name, "n": 0, "raw": {}}
    rows = [measure(s, ref_kmers) for s in seqs]
    out = {"method": name, "n": len(seqs), "raw": {}}
    # One number for the whole group rather than per sequence, so it gets no
    # interval. A method whose sequences are near-copies of each other scores low
    # here even when every individual sequence looks fine.
    # One number for the whole group, so it has no interval of its own. The
    # table prints the bounds as the mean so the column stays readable.
    spread = mean_pairwise_difference(seqs)
    out["diversity"] = (spread, spread, spread)
    for key in rows[0]:
        values = [r[key] for r in rows]
        out["raw"][key] = values
        out[key] = bootstrap_ci(values, n_boot=n_boot, seed=seed)
    return out


# prints each method as "mean [low, high]" so every number carries its
# uncertainty rather than standing alone.
def format_table(groups, metrics=("reward", "folding", "mfe", "chargaff_gc", "kmer6")):
    width = max(len(g["method"]) for g in groups) + 2
    header = f"{'method':{width}}{'n':>4}" + "".join(f"{m:>26}" for m in metrics)
    lines = [header, "-" * len(header)]
    for g in groups:
        line = f"{g['method']:{width}}{g['n']:>4}"
        for m in metrics:
            if m not in g:
                line += f"{'-':>26}"
                continue
            mean, low, high = g[m]
            # A single group-level number has no interval. Printing identical
            # bounds would imply a precision that was never computed.
            if low == high == mean or low != low:
                cell = f"{mean:.3f}"
            else:
                cell = f"{mean:.3f} [{low:.3f},{high:.3f}]"
            line += f"{cell:>26}"
        lines.append(line)
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Reference-based reward validation
#
# A separate question from how the model performs. Here we ask whether the
# reward agrees with an outside source about which sequences are good, using
# the bc25mer barcode set: 240,000 sequences designed to be biologically inert.
# The reward never saw them.
# ---------------------------------------------------------------------------


# the neutral reference set, designed to be biologically inert.
def load_barcodes(path, limit):
    seqs = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith(">"):
                seqs.append(line.upper())
                if len(seqs) >= limit:
                    break
    return seqs


# puts long sequences on the same footing as the 25 bp barcodes, since the
# reward terms behave differently at different lengths.
def windows(seqs, size, per_seq, rng):
    out = []
    for seq in seqs:
        if len(seq) < size:
            continue
        for _ in range(per_seq):
            start = rng.randrange(len(seq) - size + 1)
            out.append(seq[start:start + size])
    return out


# one score per term per sequence, so a reference becomes a distribution
# rather than a single example.
def term_scores(seqs):
    scored = {name: [] for name in TERM_NAMES}
    for seq in seqs:
        for name, value in zip(TERM_NAMES, terms(seq)):
            scored[name].append(value)
    return scored


# a term scoring 1.0 for almost everything at this length carries no
# information, so agreement on it is not evidence.
def saturation(values):
    if not values:
        return 0.0
    return sum(1 for v in values if v >= 0.9999) / len(values)


# scores every group on all six terms against the neutral reference, skipping
# terms saturated for both.
def validate_reward(groups, reference):
    scored = {name: term_scores(seqs) for name, seqs in groups.items()}
    rows = []
    # A term that is constant for one group, such as a symmetry score pinned at
    # zero, makes scipy warn about precision loss. The statistic is still the
    # right one; the warning is about the arithmetic, not the comparison.
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    for name in groups:
        if name == reference:
            continue
        for term in TERM_NAMES:
            a, b = scored[name][term], scored[reference][term]
            if saturation(a) > 0.95 and saturation(b) > 0.95:
                continue
            welch = welch_ttest(a, b)
            ks_stat, ks_p = stats.ks_2samp(a, b)
            rows.append({
                "group": name, "term": term,
                "mean_difference": welch["mean_difference"],
                "cohens_d": welch["cohens_d"], "p_welch": welch["p"],
                "ks_statistic": float(ks_stat), "p_ks": float(ks_p),
            })
    return scored, rows
