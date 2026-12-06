"""The three reward functions GRPOTrainer consumes.

TRL slices the prompt off before calling a reward function, so the seed is
requested through the `prompts` kwarg and re-attached: the model is then
accountable for the junction, not just for the bases it wrote. The seed is
identical across a GRPO group, so its own contribution to the score cancels in
the within-group normalization.

Grouping is worst-of rather than average, because an average lets terms trade
inside a group -- a perfect GC content masking broken parity. GRPO only ranks
completions and never differentiates the reward, so the kink in min() is free.
"""

from src.utils.config import TOTAL_LEN, MIN_SCORED_LEN
from src.utils.reward1 import folding_term, composition_group, pattern_group, clean_sequence


def _clean_one(x):
    """TRL hands over either a plain string or a chat-style message list."""
    if isinstance(x, list):
        x = x[0]["content"]
    return clean_sequence(x)


def _full(completions, prompts):
    """Seed plus completion, trimmed to exactly TOTAL_LEN. The trim is a safety
    net -- generation already stops at the right length."""
    if prompts is None:
        prompts = [""] * len(completions)
    return [(_clean_one(p) + _clean_one(c))[:TOTAL_LEN]
            for p, c in zip(prompts, completions)]


def folding_reward_func(completions, prompts=None, **kwargs):
    """ViennaRNA MFE and paired fraction. Less structure is always better."""
    return [folding_term(s) if len(s) >= MIN_SCORED_LEN else 0.0
            for s in _full(completions, prompts)]


def composition_reward_func(completions, prompts=None, **kwargs):
    """GC level and strand parity, worst-of."""
    return [composition_group(s) if len(s) >= MIN_SCORED_LEN else 0.0
            for s in _full(completions, prompts)]


def pattern_reward_func(completions, prompts=None, **kwargs):
    """Entropy, homopolymer runs, k-mer over-representation, worst-of."""
    return [pattern_group(s) if len(s) >= MIN_SCORED_LEN else 0.0
            for s in _full(completions, prompts)]


REWARD_FUNCS = [folding_reward_func, composition_reward_func, pattern_reward_func]