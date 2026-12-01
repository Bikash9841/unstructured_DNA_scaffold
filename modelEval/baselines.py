import math
import os
import random
import sys
from collections import Counter

# Puts the project root on the import path so this file can be run from any
# folder, including VS Code's Run button. __file__ is this script's own path, so
# unlike "..", it does not depend on where python was launched from.
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reward import total_multiplicative

BASES = "ACGT"


# random_sequence
# Input: length, how many letters. rng, a random.Random instance.
# Output: a DNA string.
# Purpose: the starting point for both search methods.
def random_sequence(length, rng):
    return "".join(rng.choice(BASES) for _ in range(length))


# simulated_annealing
# Input: length, the sequence length. n_evals, how many reward evaluations it is
# allowed. seed, for reproducibility. t_start and t_end, the temperature schedule.
# Output: (best sequence, best reward, list of the best-so-far at each step).
# Purpose: the classical optimizer R2oDNA Designer uses (Casini et al. 2014,
# Monte Carlo simulated annealing on a weighted penalty score). Each step changes
# one nucleotide. A change that scores better is always kept. A change that scores
# worse is kept with probability exp(-loss / temperature), which lets the search
# climb out of dead ends early on. The temperature falls geometrically, so late
# steps behave like plain hill climbing.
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


# kmer_freqs
# Input: seqs, a list of DNA strings. k, the k-mer length.
# Output: a dict mapping each k-mer to how often it appears, as a fraction.
# Purpose: summarizes the composition of a set of sequences. Used with k of 4, 5
# and 6, which the reward never looks at, so it is a held-out measure.
def kmer_freqs(seqs, k):
    counts = Counter(s[i:i + k] for s in seqs for i in range(len(s) - k + 1))
    total = sum(counts.values())
    return {kmer: n / total for kmer, n in counts.items()}


# js_divergence
# Input: p and q, two k-mer frequency dicts from kmer_freqs.
# Output: a number from 0 to 1.
# Purpose: how different two sets of sequences look in their k-mer composition.
# 0 means identical composition, higher means more different. This is the
# Jensen-Shannon divergence, which unlike KL is symmetric and never infinite
# when one side is missing a k-mer the other has.
def js_divergence(p, q):
    keys = set(p) | set(q)
    total = 0.0
    for key in keys:
        pi, qi = p.get(key, 0.0), q.get(key, 0.0)
        mid = 0.5 * (pi + qi)
        if pi > 0:
            total += 0.5 * pi * math.log2(pi / mid)
        if qi > 0:
            total += 0.5 * qi * math.log2(qi / mid)
    return total


# mean_pairwise_difference
# Input: seqs, a list of DNA strings, assumed the same length.
# Output: the average fraction of positions at which two sequences differ.
# Purpose: measures diversity. Near 0.75 means the sequences are unrelated, as
# two random DNA strings share about a quarter of their positions by chance.
# Near 0 means the method keeps producing the same sequence.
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


# fit_markov
# Input: seqs, real DNA sequences to learn from. order, how many previous letters
# to condition on.
# Output: a dict mapping each context of `order` letters to counts of what
# followed it.
# Purpose: fits a Markov chain by maximum likelihood, which for this model is
# just counting. This is the "model what real DNA looks like" baseline: it has no
# idea about folding, it only reproduces the letter statistics of its training
# sequences.
def fit_markov(seqs, order=3):
    table = {}
    for s in seqs:
        for i in range(len(s) - order):
            context = s[i:i + order]
            table.setdefault(context, Counter())[s[i + order]] += 1
    return table


# sample_markov
# Input: table, from fit_markov. length, how many letters to generate. order,
# the same order the table was fitted with. rng, a random.Random.
# Output: a DNA string.
# Purpose: generates new DNA by repeatedly sampling the next letter from the
# counts seen after the current context. Falls back to a uniform choice when a
# context was never seen in training.
def sample_markov(table, length, order=3, rng=None):
    rng = rng or random.Random(0)
    seed_context = rng.choice(list(table.keys()))
    out = list(seed_context)
    while len(out) < length:
        counts = table.get("".join(out[-order:]))
        if not counts:
            out.append(rng.choice(BASES))
            continue
        letters, weights = zip(*counts.items())
        out.append(rng.choices(letters, weights=weights)[0])
    return "".join(out[:length])