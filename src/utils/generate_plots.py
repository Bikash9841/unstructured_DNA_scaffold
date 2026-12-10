"""Training-curve plots.

Imported by train.py to write figures at the end of a run, or run standalone to
regenerate them from a saved metrics CSV:

    python3 src/utils/generate_plots.py outputs/run2_metrics.csv --name run2
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")          # headless: cluster nodes have no display
import matplotlib.pyplot as plt
import pandas as pd

# sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.utils.config import OUTPUTS_DIR_PLOT


def _pick(df, candidates):
    """First column name that exists, across TRL versions."""
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _clean_name(col):
    if col.startswith("rewards/") and col.endswith("/mean"):
        return col[len("rewards/"):-len("/mean")].replace("_reward_func", "")
    if col.startswith("reward/"):
        return col[len("reward/"):]
    return col


def _plot_smoothed(ax, steps, values, color, label=None, std=None):
    """Raw values faint, moving average solid, optional +/-1 std band."""
    window = max(1, min(10, len(values) // 5))
    smooth = pd.Series(values).rolling(window=window, min_periods=1).mean().to_numpy()

    if std is not None:
        ax.fill_between(steps, values - std, values + std, color=color, alpha=0.15)

    if window > 1:
        ax.plot(steps, values, color=color, alpha=0.28, linewidth=1.0)
        ax.plot(steps, smooth, color=color, linewidth=2.2, label=label)
    else:
        ax.plot(steps, values, color=color, marker="o", markersize=3.5,
                linewidth=2.0, label=label)


def _sub_reward_cols(df):
    return [c for c in df.columns
            if (c.startswith("rewards/") and c.endswith("/mean") and c != "rewards/mean")
            or (c.startswith("reward/") and not c.endswith("/std"))]


def plot_dashboard(df, path, title=None):
    """Six panels: loss, reward, within-group std, KL, entropy, grad norm."""
    reward_std_col = _pick(df, ["reward_std", "rewards/std"])
    zero_std_col = _pick(df, ["frac_reward_zero_std", "frac_zero_std_groups"])

    panels = [
        (_pick(df, ["loss"]), "GRPO Loss (= beta x KL)", "tab:red", None),
        (_pick(df, ["reward", "rewards/mean"]), "Mean Composite Reward",
         "tab:green", reward_std_col),
        (reward_std_col, "Within-Group Reward Std", "tab:olive", None),
        (_pick(df, ["kl", "objective/kl"]), "KL Divergence (vs. Reference)",
         "tab:blue", None),
        (_pick(df, ["entropy", "policy/entropy"]), "Policy Token Entropy",
         "tab:purple", None),
        (_pick(df, ["grad_norm"]), "Gradient Norm", "tab:orange", None),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(17, 9.5))
    axes = axes.flatten()

    for ax, (col, name, color, band) in zip(axes, panels):
        if col is None or df[col].dropna().empty:
            ax.set_title(f"{name}\n(not logged in this run)")
            ax.axis("off")
            continue
        cols = ["step", col] + ([band] if band and band in df.columns else [])
        sub = df[cols].dropna(subset=[col])
        std = sub[band].to_numpy() if (band and band in sub.columns) else None
        _plot_smoothed(ax, sub["step"].to_numpy(), sub[col].to_numpy(), color, std=std)
        ax.set_title(name, fontweight="bold")
        ax.set_xlabel("Step")
        ax.grid(True, alpha=0.3)

    # zero-std group fraction on the reward-std panel: the share of groups that
    # gave no gradient at all
    if reward_std_col and zero_std_col and not df[zero_std_col].dropna().empty:
        twin = axes[2].twinx()
        sub = df[["step", zero_std_col]].dropna()
        twin.plot(sub["step"], sub[zero_std_col], color="tab:gray",
                  linestyle="--", alpha=0.75)
        twin.set_ylabel("Zero-Std Group Fraction", color="tab:gray")
        twin.set_ylim(-0.05, 1.05)

    if title:
        fig.suptitle(title, fontweight="bold", y=1.0)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_sub_rewards(df, path, title=None):
    """One panel per reward function, plus an overlay."""
    cols = _sub_reward_cols(df)
    if not cols:
        return None

    n = len(cols)
    fig, axes = plt.subplots(1, n + 1, figsize=(5.2 * (n + 1), 4.5))
    axes = [axes] if n == 0 else list(axes)
    palette = plt.cm.tab10.colors

    for i, col in enumerate(cols):
        ax, name, color = axes[i], _clean_name(col), palette[i % len(palette)]
        std_col = col.replace("/mean", "/std") if col.endswith("/mean") else f"{col}/std"
        take = ["step", col] + ([std_col] if std_col in df.columns else [])
        sub = df[take].dropna(subset=[col])
        std = sub[std_col].to_numpy() if std_col in sub.columns else None
        _plot_smoothed(ax, sub["step"].to_numpy(), sub[col].to_numpy(),
                       color, label=name, std=std)
        ax.set_title(f"Reward: {name}", fontweight="bold")
        ax.set_xlabel("Step")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(True, alpha=0.3)

    overlay = axes[-1]
    for i, col in enumerate(cols):
        sub = df[["step", col]].dropna()
        _plot_smoothed(overlay, sub["step"].to_numpy(), sub[col].to_numpy(),
                       palette[i % len(palette)], label=_clean_name(col))
    overlay.set_title("All Sub-Rewards Overlay", fontweight="bold")
    overlay.set_xlabel("Step")
    overlay.set_ylim(-0.05, 1.05)
    overlay.legend(loc="best")
    overlay.grid(True, alpha=0.3)

    if title:
        fig.suptitle(title, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def generate_plots(metrics, out_dir=OUTPUTS_DIR_PLOT, name="run"):
    """metrics: a DataFrame or a path to a metrics CSV. Returns written paths."""
    df = metrics if isinstance(metrics, pd.DataFrame) else pd.read_csv(metrics)
    if "step" in df.columns:
        df = df.groupby("step", as_index=False).mean(numeric_only=True)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    written = [plot_dashboard(df, out_dir / f"{name}_dashboard.png", title=name)]
    sub = plot_sub_rewards(df, out_dir / f"{name}_individual_rewards.png", title=name)
    if sub:
        written.append(sub)

    for p in written:
        print(f"plot      -> {p}")
    return written


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv", help="path to a metrics CSV written by train.py")
    p.add_argument("--name", default=None, help="basename for the figures")
    p.add_argument("--out-dir", default=None)
    args = p.parse_args()

    name = args.name or Path(args.csv).stem.replace("_metrics", "")
    generate_plots(args.csv, args.out_dir or OUTPUTS_DIR_PLOT, name)


if __name__ == "__main__":
    main()