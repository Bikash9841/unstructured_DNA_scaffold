import math
import itertools
from collections import Counter

from src.utils.folding import fold_dna


# Reference points for "folds like ordinary DNA", used to turn the raw folding
# numbers into 0-to-1 scores. These are yardsticks, not physical constants: they
# decide what score typical DNA gets, and shifting them moves every score the
# same way.
# The energy one is the human genome-wide average from Szlachta et al. 2018
# (Genome Biology 19:89): -30.2 kcal/mol over 300-nt windows, so -0.101 per base.
# They folded 19.9 million windows in ViennaRNA DNA mode. Their settings allowed
# GT wobble pairs and G-quadruplexes and ours do not, so this is a close reference
# rather than an exact match.
# The pairing one is what random 300 bp DNA does in our own setup (200 sequences,
# ViennaRNA 2.7.2, DNA mode, noGU, noLP, 37 C).
# Shorter sequences fold less per base, so they score a little higher and longer
# ones a little lower. That is fine while every generated sequence is about the
# same length.
MFE_PER_BASE_SCALE = -30.2 / 300
PAIRED_FRAC_SCALE = 0.525


# Cutoffs for the terms added after the first training run. Every one was
# calibrated by simulation against random 300 bp DNA, so that chance-level
# sequences score at or near 1.0 and only genuinely unusual sequences are
# penalized. If you change the generated length, recalibrate KMER_BOUNDS, which
# is an absolute count rather than a frequency.
REPEAT_BOUNDS = (5, 8)        # longest homopolymer run; random median is 5
SYM_GLOBAL = (0.20, 1.00)     # whole-sequence strand skew; random median is 0.086
SYM_WINDOW = (0.35, 1.00)     # worst-window strand skew
SYM_WIN_LEN = 150             # window length for the local parity check
KMER_K = 5                    # k-mer size for the over-representation check
KMER_BOUNDS = (6, 14)         # max count of any k-mer; random median is 3


# _ent
# Input: s, a DNA string. k, the window size (2 for pairs of letters, 3 for triples).
# Output: a number from 0 to 1.
# Purpose: measures how varied the short patterns are. It slides a window of size k
# along the sequence and counts each pattern. With p = how often a pattern appears,
# entropy = -sum(p * ln(p)), divided by ln(4^k) so the best possible score is 1.
# Close to 1 means random-looking. Close to 0 means the same few patterns repeat.
# Only usable while 4^k is small next to the number of windows: at k=6 there are
# 4096 possible 6-mers but only 295 windows in a 300-mer, so even random DNA
# scores about 0.68. That is why repeats are caught by kmer_term instead.
def _ent(s, k):
    counts = Counter(s[i:i + k] for i in range(len(s) - k + 1))
    n = sum(counts.values())
    h = -sum((v / n) * math.log(v / n) for v in counts.values())
    return h / math.log(4 ** k)


# _ramp
# Input: x, the value to score. lo and hi, the two cutoffs.
# Output: a number from 0 to 1.
# Purpose: a straight-line score. Gives 0 when x is at or below lo, 1 when x is at
# or above hi, and a proportional value in between: (x - lo) / (hi - lo).
def _ramp(x, lo, hi):
    return min(1.0, max(0.0, (x - lo) / (hi - lo)))


# _worst_window
# Input: fn, a scoring function. seq, a DNA string. win, the window length.
# step, how far to slide between windows.
# Output: the lowest score any window earns.
# Purpose: lets a whole-sequence average be checked locally, so a sequence cannot
# satisfy a term on average while being pathological over a stretch of itself.
# Falls back to scoring the whole sequence when it is shorter than one window.
def _worst_window(fn, seq, win, step=10):
    if len(seq) <= win:
        return fn(seq)
    return min(fn(seq[i:i + win]) for i in range(0, len(seq) - win + 1, step))


# folding_term
# Input: seq, a DNA string. w, how much weight the energy score a gets (default 0.5).
# Output: a number from 0 to 1. 1 means no folding at all.
# Purpose: scores how unfolded the sequence is, using ViennaRNA. With L = length,
# both halves divide by L so a long sequence is not punished just for being long:
#   a = exp(-(MFE / L) / MFE_PER_BASE_SCALE)        how strong the folding energy is
#   b = exp(-(paired / L) / PAIRED_FRAC_SCALE)      how many bases are paired
# A ratio of 1 means it folds like random DNA and scores about 0.37. A ratio of 0
# means nothing folds and scores 1. The result is w * a + (1 - w) * b.
# This term is deliberately monotone: for a neutral scaffold there is no benefit to
# having any structure, so less is always better. What keeps that from being gamed
# is symmetry_term, which blocks the only cheap route to a low score.
def folding_term(seq, w=0.5):
    structure, mfe = fold_dna(seq)
    length = len(seq)
    energy_ratio = (mfe / length) / MFE_PER_BASE_SCALE
    paired_ratio = (1 - structure.count(".") / length) / PAIRED_FRAC_SCALE
    a = math.exp(-energy_ratio)
    b = math.exp(-paired_ratio)
    return w * a + (1 - w) * b


# complexity_term
# Input: seq, a DNA string.
# Output: a number from 0 to 1. 1 means the sequence looks varied and natural.
# Purpose: catches repetitive DNA such as poly-A or A/C-only. It averages the
# 2-letter and 3-letter pattern entropy, then scores it: 0 at 0.6 or below,
# 1 at 0.8 or above. Blind to longer periods by construction, so it is paired with
# kmer_term inside pattern_group.
def complexity_term(seq):
    h = (_ent(seq, 2) + _ent(seq, 3)) / 2
    return _ramp(h, 0.6, 0.8)


# composition_term
# Input: seq, a DNA string.
# Output: a number from 0 to 1. 1 means GC content is between 40 and 60 percent.
# Purpose: keeps the base mix balanced. With g = (G count + C count) / length,
# the score rises from 0 at g = 0.2 to 1 at g = 0.4, stays 1 until 0.6, then falls
# to 0 at g = 0.8.
# Note that GC content is unchanged by swapping G for C or A for T, so this term
# cannot see strand skew at all. symmetry_term covers that.
def composition_term(seq):
    g = (seq.count("G") + seq.count("C")) / len(seq)
    rising = _ramp(g, 0.2, 0.4)
    falling = 1 - _ramp(g, 0.6, 0.8)
    return min(rising, falling)


# repeat_term
# Input: seq, a DNA string.
# Output: a number from 0 to 1. 1 means no long runs of one letter.
# Purpose: penalizes runs like AAAAAAAAAA. It loops over the runs of identical
# letters (itertools.groupby) and takes the longest one. A run of 5 or less scores
# 1 and a run of 8 or more scores 0.
# The lower cutoff is 5 because that is what chance produces: in random 300 bp DNA
# the longest run is 4 or 5 about 78 percent of the time, and 8 or more only 1.3
# percent of the time. An earlier version ramped from 3, which taxed the two most
# common outcomes and pushed the model into the top few percent of run-free
# sequences, a signature of its own.
def repeat_term(seq):
    longest = max(len(list(group)) for _, group in itertools.groupby(seq))
    return 1 - _ramp(longest, *REPEAT_BOUNDS)


# _parity
# Input: seq, a DNA string. lo and hi, the cutoffs for the worse of the two skews.
# Output: a number from 0 to 1.
# Purpose: the inner half of symmetry_term. Measures AT skew as |A - T| / (A + T)
# and GC skew as |G - C| / (G + C), then scores whichever is worse.
def _parity(seq, lo, hi):
    a, t, g, c = (seq.count(x) for x in "ATGC")
    at_skew = abs(a - t) / (a + t) if (a + t) else 1.0
    gc_skew = abs(g - c) / (g + c) if (g + c) else 1.0
    return 1 - _ramp(max(at_skew, gc_skew), lo, hi)


# symmetry_term
# Input: seq, a DNA string.
# Output: a number from 0 to 1. 1 means A = T and G = C, overall and everywhere.
# Purpose: enforces Chargaff's second parity rule, which real single strands of
# double-stranded genomes obey. This is the term that keeps folding_term honest.
# A strand can only fold by pairing with itself, so MFE goes to 0 whenever one
# base's partner is depleted, and every cheap route to a high folding score shows
# up here as a large skew: 83 percent purine scores 0.80 skew, 67 percent
# pyrimidine scores 0.84, A/C-only scores 1.00, A40/C40/G10/T10 scores 0.74.
# Checked twice. Globally, with cutoffs set against random 300 bp DNA, whose skew
# has median 0.086 and 99th percentile 0.230. And on the worst 150 nt window, so a
# locally G-free or C-free stretch cannot hide inside a balanced total; random DNA
# scores 0.999 on that check (5th percentile 1.000), so chance-level sequences pay
# nothing for it. The score is the lower of the two.
def symmetry_term(seq):
    global_score = _parity(seq, *SYM_GLOBAL)
    local_score = _worst_window(
        lambda w: _parity(w, *SYM_WINDOW), seq, SYM_WIN_LEN
    )
    return min(global_score, local_score)


# kmer_term
# Input: seq, a DNA string.
# Output: a number from 0 to 1. 1 means no k-mer is over-represented.
# Purpose: catches tandem and dispersed repeats that 2/3-mer entropy cannot see.
# complexity_term scored one generated sequence 0.99 while CTCAC occurred 14 times
# in 300 nt against an expectation of 0.29. Raising k inside complexity_term does
# not work, for the reason given on _ent, so this counts directly instead.
# In 8000 random 300-mers the maximum 5-mer count has median 3, 95th percentile 4,
# 99th percentile 5 and extreme 9, so 99.9 percent of random sequences score 1.0
# while both known exploits, at counts of 14 and 16, score 0.0.
def kmer_term(seq):
    if len(seq) <= KMER_K:
        return 0.0
    counts = Counter(seq[i:i + KMER_K] for i in range(len(seq) - KMER_K + 1))
    return 1 - _ramp(max(counts.values()), *KMER_BOUNDS)


# composition_group
# Input: seq, a DNA string.
# Output: a number from 0 to 1.
# Purpose: everything about base frequencies, as one reward. Takes the worse of GC
# level and strand parity rather than their average, because an average lets a
# perfect GC content mask broken parity. GRPO only ranks completions within a
# group and never differentiates the reward, so the kink in min costs nothing.
def composition_group(seq):
    return min(composition_term(seq), symmetry_term(seq))


# pattern_group
# Input: seq, a DNA string.
# Output: a number from 0 to 1.
# Purpose: everything about sequence patterns, as one reward: short-pattern
# entropy, homopolymer runs and k-mer over-representation. Worst-of, for the same
# reason as composition_group.
def pattern_group(seq):
    return min(complexity_term(seq), repeat_term(seq), kmer_term(seq))


# terms
# Input: seq, a DNA string.
# Output: six numbers, in this order:
# (folding, complexity, composition, repeat, symmetry, kmer).
# Purpose: computes every individual score for one sequence so you can see which
# one is pulling the reward down. Training uses the three groups rather than these,
# so this is the diagnostic view.
def terms(seq):
    """
    returns folding, complexity, composition, repeat, symmetry, kmer
    """
    return (
        folding_term(seq),
        complexity_term(seq),
        composition_term(seq),
        repeat_term(seq),
        symmetry_term(seq),
        kmer_term(seq),
    )


# grouped_terms
# Input: seq, a DNA string.
# Output: three numbers: (folding, composition, pattern).
# Purpose: the same three scores the three reward functions give GRPO, so a
# sequence can be scored offline exactly as training scores it.
def grouped_terms(seq):
    """
    returns folding, composition, pattern
    """
    return (folding_term(seq), composition_group(seq), pattern_group(seq))


# total_additive
# Input: seq, a DNA string. w, the weight on each of the three groups.
# Output: a number from 0 to 4 with the default weights.
# Purpose: the exact sum GRPO optimizes, for scoring sequences outside training.
# TRL sums its reward functions after applying reward_weights, so keep w here in
# step with reward_weights in the notebook.
# Addition is the right combination rule across groups: multiplying all of them
# would zero the reward, and with it the within-group variance GRPO needs, for
# every completion early in training.
def total_additive(seq, w=(2.0, 1.0, 1.0)):
    folding, composition, pattern = grouped_terms(seq)
    return w[0] * folding + w[1] * composition + w[2] * pattern


# total_multiplicative
# Input: seq, a DNA string.
# Output: a number from 0 to 1.
# Purpose: the strict version, where a zero in any one of the six individual terms
# makes the whole score zero. Too unforgiving to train on, but useful as a single
# pass-or-fail number when reporting final sequences. Random 300 bp DNA scores
# about 0.34 here.
def total_multiplicative(seq):
    return math.prod(terms(seq))


# clean_sequence
# Input: text, the raw string from the generator (may be lowercase or have stray tokens).
# Output: a string containing only the letters A, C, G, T. Can be empty.
# Purpose: makes the generator's text safe to score. It uppercases everything and
# drops any character that is not A, C, G or T.
def clean_sequence(text):
    return "".join(c for c in text.upper() if c in "ACGT")


# safe_reward
# Input: text, the raw string from the generator. min_len, the shortest sequence
# we score (50 is a placeholder).
# Output: one number from 0 to 1.
# Purpose: scores one generated sequence without crashing on bad text. It cleans
# the text, returns 0 if fewer than min_len letters are left, and otherwise
# returns total_multiplicative of the cleaned sequence.
def safe_reward(text, min_len=50):
    seq = clean_sequence(text)
    if len(seq) < min_len:
        return 0.0
    return total_multiplicative(seq)


# _texts
# Input: completions, the list GRPO passes in. Each item is either a plain string
# or a chat-style message list like [{"role": "assistant", "content": "..."}].
# Output: a list of plain strings, one per item.
# Purpose: lets dna_reward_func work with either input format.
def _texts(completions):
    return [c[0]["content"] if isinstance(c, list) else c for c in completions]


# dna_reward_func
# Input: completions, the list of generated sequences GRPO passes in, one per
# generation. **kwargs, extra fields GRPO sends that we do not use.
# Output: a list of numbers from 0 to 1, one per sequence, in the same order.
# Purpose: a single-function reward, kept for quick tests. Training uses the three
# separate functions in the notebook instead, so that each group gets its own
# logged curve and its own weight.
def dna_reward_func(completions, **kwargs):
    return [safe_reward(t) for t in _texts(completions)]