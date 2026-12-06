import math
import os
import random
import sys
from collections import Counter

# Puts the project root on the import path so this file can be run from any
# folder, including VS Code's Run button. __file__ is this script's own path, so
# unlike "..", it does not depend on where python was launched from.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(ROOT, "src", "utils"))

from reward1 import total_multiplicative

BASES = "ACGT"

# DnaChisel is optional: the rest of the baselines run without it.
try:
    from dnachisel import (AvoidHairpins, AvoidPattern, DnaOptimizationProblem,
                           EnforceGCContent, HomopolymerPattern,
                           UniquifyAllKmers, random_dna_sequence)
    HAVE_DNACHISEL = True
except ImportError:
    HAVE_DNACHISEL = False


# the one published, installable design tool in the comparison.
def dnachisel_design(length, seed, stem_size=10, hairpin_window=100):
    if not HAVE_DNACHISEL:
        return None
    problem = DnaOptimizationProblem(
        sequence=random_dna_sequence(length, seed=seed),
        constraints=[
            AvoidHairpins(stem_size=stem_size, hairpin_window=hairpin_window),
            EnforceGCContent(mini=0.40, maxi=0.60, window=50),
            AvoidPattern(HomopolymerPattern("A", 6)),
            AvoidPattern(HomopolymerPattern("C", 6)),
            AvoidPattern(HomopolymerPattern("G", 6)),
            AvoidPattern(HomopolymerPattern("T", 6)),
        ],
        objectives=[UniquifyAllKmers(k=8)],
        logger=None,
    )
    try:
        problem.resolve_constraints()
        problem.optimize()
    except Exception:
        return None
    return problem.sequence


# the starting point for both search methods.
def random_sequence(length, rng):
    return "".join(rng.choice(BASES) for _ in range(length))


# the classical optimizer R2oDNA Designer uses (Casini et al. 2014, Monte
# Carlo simulated annealing on a weighted penalty score).
def simulated_annealing(length, n_evals, seed=0, t_start=0.05, t_end=0.0005):
    rng = random.Random(seed)
    current = list(random_sequence(length, rng))
    current_score = total_multiplicative("".join(current))
    best_seq, best = "".join(current), current_score
    history = [best]

    for step in range(1, n_evals):
        temperature = t_start * (t_end / t_start) ** (step / n_evals)
        position = rng.randrange(length)
        was = current[position]
        current[position] = rng.choice([b for b in BASES if b != was])
        score = total_multiplicative("".join(current))

        loss = current_score - score
        if loss <= 0 or rng.random() < math.exp(-loss / temperature):
            current_score = score
            if score > best:
                best_seq, best = "".join(current), score
        else:
            current[position] = was
        history.append(best)

    return best_seq, best, history


# measures diversity.
def mean_pairwise_difference(seqs):
    if len(seqs) < 2:
        return float("nan")
    diffs = []
    for i in range(len(seqs)):
        for j in range(i + 1, len(seqs)):
            a, b = seqs[i], seqs[j]
            n = min(len(a), len(b))
            diffs.append(sum(1 for x, y in zip(a[:n], b[:n]) if x != y) / n)
    return sum(diffs) / len(diffs)


