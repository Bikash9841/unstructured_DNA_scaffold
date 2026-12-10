"""Draw a DNA/RNA secondary structure from ViennaRNA dot-bracket notation.

    from plot_fold import plot_fold
    structure, mfe = fold_dna(seq)
    plot_fold(seq, structure, mfe)

An arc diagram: the sequence runs left to right, and every arc joins two bases
that pair with each other. No arcs means nothing folds.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Arc

BASE_COLOR = {"A": "#2E9E52", "T": "#C53030", "U": "#C53030",
              "G": "#D69E2E", "C": "#2B6CB0"}


def pairs_from_dotbracket(structure):
    """[(i, j), ...] zero-based, from '((..))' notation."""
    stack, pairs = [], []
    for i, ch in enumerate(structure):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            if not stack:
                raise ValueError(f"unbalanced ')' at position {i}")
            pairs.append((stack.pop(), i))
    if stack:
        raise ValueError(f"unbalanced '(' at position(s) {stack}")
    return sorted(pairs)


def stems(pairs):
    """Group pairs into stems: consecutive (i,j) that stack on each other."""
    out, cur = [], []
    for i, j in pairs:
        if cur and i == cur[-1][0] + 1 and j == cur[-1][1] - 1:
            cur.append((i, j))
        else:
            if cur:
                out.append(cur)
            cur = [(i, j)]
    if cur:
        out.append(cur)
    return out


def plot_fold(seq, structure, mfe=None, ax=None, title=None,
              show_letters=None, arc_scale=0.55, figsize=None):
    """Arc diagram of one folded sequence. Returns the axes."""
    seq = seq.upper()
    n = len(seq)
    if len(structure) != n:
        raise ValueError(f"sequence is {n} nt but structure is {len(structure)}")

    pairs = pairs_from_dotbracket(structure)
    groups = stems(pairs)
    paired_frac = 2 * len(pairs) / n
    if show_letters is None:
        show_letters = n <= 90

    if ax is None:
        figsize = figsize or (max(8, n * 0.16), 4.2)
        _, ax = plt.subplots(figsize=figsize)

    # backbone
    ax.plot([0, n - 1], [0, 0], color="#CBD5E0", lw=2, zorder=1)

    # bases
    if show_letters:
        for i, ch in enumerate(seq):
            ax.text(i, -0.9, ch, ha="center", va="top", fontsize=9,
                    fontweight="bold", color=BASE_COLOR.get(ch, "#4A5568"))
        ax.scatter(range(n), [0] * n, s=14,
                   c=[BASE_COLOR.get(c, "#A0AEC0") for c in seq], zorder=3)
    else:
        ax.scatter(range(n), [0] * n, s=6,
                   c=[BASE_COLOR.get(c, "#A0AEC0") for c in seq], zorder=3)

    # arcs, one colour per stem
    palette = plt.cm.tab10.colors
    max_h = 1.0
    for k, stem in enumerate(groups):
        col = palette[k % len(palette)]
        for i, j in stem:
            span = j - i
            h = span * arc_scale
            max_h = max(max_h, h)
            ax.add_patch(Arc(((i + j) / 2, 0), width=span, height=h,
                             theta1=0, theta2=180, lw=1.8, color=col, zorder=2))

    ax.set_xlim(-2, n + 1)
    ax.set_ylim(-3.2 if show_letters else -1.5, max_h / 2 * 1.12 + 1)
    ax.axis("off")

    bits = []
    if title:
        bits.append(title)
    if mfe is not None:
        bits.append(f"MFE {mfe:.2f} kcal/mol")
    bits.append(f"{len(pairs)} base pairs  ·  {paired_frac:.0%} of bases paired")
    ax.set_title("     ".join(bits), fontsize=12, fontweight="bold",
                 color="#1A202C", loc="left", pad=10)
    return ax


def compare_folds(entries, figsize=(14, 3.4)):
    """entries = [(label, seq, structure, mfe), ...] stacked for comparison."""
    fig, axes = plt.subplots(len(entries), 1,
                             figsize=(figsize[0], figsize[1] * len(entries)))
    axes = np.atleast_1d(axes)
    for ax, (label, seq, structure, mfe) in zip(axes, entries):
        plot_fold(seq, structure, mfe, ax=ax, title=label)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Stem-loop drawing: the physical picture. Paired bases form a ladder (stem);
# bases enclosed by a pair are pushed onto a circle (loop).
# ---------------------------------------------------------------------------

from src.utils.layout_fold import layout as _layout


def plot_structure(seq, structure, mfe=None, ax=None, title=None,
                   show_letters=None, figsize=(7, 7)):
    """Draw a sequence as stems and loops. Returns the axes."""
    seq = seq.upper()
    n = len(seq)
    if len(structure) != n:
        raise ValueError(f"sequence is {n} nt but structure is {len(structure)}")

    xs, ys, pairs = _layout(structure)
    if show_letters is None:
        show_letters = n <= 120

    if ax is None:
        _, ax = plt.subplots(figsize=figsize)

    # backbone
    ax.plot(xs, ys, color="#A0AEC0", lw=1.6, zorder=1, solid_capstyle="round")

    # base pairs (the rungs of the ladder)
    for i, j in pairs:
        ax.plot([xs[i], xs[j]], [ys[i], ys[j]], color="#4A5568",
                lw=1.4, zorder=2, alpha=0.75)

    # bases
    size = 150 if show_letters else 22
    ax.scatter(xs, ys, s=size, zorder=3, linewidths=0.6, edgecolors="white",
               c=[BASE_COLOR.get(c, "#A0AEC0") for c in seq])
    if show_letters:
        for i, ch in enumerate(seq):
            ax.text(xs[i], ys[i], ch, ha="center", va="center",
                    fontsize=6.5, fontweight="bold", color="white", zorder=4)

    # 5' / 3' ends
    ax.annotate("5'", (xs[0], ys[0]), textcoords="offset points",
                xytext=(-14, -12), fontsize=11, fontweight="bold", color="#2D3748")
    ax.annotate("3'", (xs[-1], ys[-1]), textcoords="offset points",
                xytext=(10, -12), fontsize=11, fontweight="bold", color="#2D3748")

    ax.set_aspect("equal")
    ax.axis("off")
    ax.margins(0.08)

    bits = []
    if title:
        bits.append(title)
    if mfe is not None:
        bits.append(f"MFE {mfe:.2f} kcal/mol")
    bits.append(f"{len(pairs)} base pairs  ·  {2*len(pairs)/n:.0%} paired")
    ax.set_title("     ".join(bits), fontsize=12, fontweight="bold",
                 color="#1A202C", pad=12)
    return ax


def compare_structures(entries, figsize=(6.5, 6.5)):
    """entries = [(label, seq, structure, mfe), ...] side by side."""
    fig, axes = plt.subplots(1, len(entries),
                             figsize=(figsize[0] * len(entries), figsize[1]))
    axes = np.atleast_1d(axes)
    for ax, (label, seq, structure, mfe) in zip(axes, entries):
        plot_structure(seq, structure, mfe, ax=ax, title=label)
    plt.tight_layout()
    return fig


def plot_structure_auto(seq, structure, mfe=None, title=None,
                        width=14, max_h=9.0, min_h=1.8, **kw):
    """plot_structure in its own figure, sized from the data.

    A compact folded blob and a nearly straight 300-mer have wildly different
    shapes; putting them in equal-height subplots squashes one of them. This
    gives each its own correctly-proportioned figure. Returns (fig, ax).
    """
    xs, ys, _ = _layout(structure)
    span_x = max(max(xs) - min(xs), 1.0) + 3
    span_y = max(max(ys) - min(ys), 1.0) + 3
    scale = min(width / span_x, max_h / span_y)
    figsize = (span_x * scale, max(min_h, span_y * scale))

    fig, ax = plt.subplots(figsize=figsize)
    plot_structure(seq, structure, mfe, ax=ax, title=title, **kw)
    fig.tight_layout()
    return fig, ax