import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(HERE))

import pandas as pd

DEFAULT_CSV = os.path.join(os.path.dirname(HERE), "outputs", "metrics",
                           "hyenadna_grpo_metrics_200step.csv")
PLATEAU_FRACTION = 0.5
WEIGHTS = (2.0, 1.0, 1.0)   # reward_weights in the training notebook

# The trainer names these columns after the reward functions it was given, and
# that naming changed when the four individual rewards were grouped into three.
# Both schemes are listed so either run's CSV reads correctly; missing columns
# are skipped.
TERMS = [
    # grouped, weights (2.0, 1.0, 1.0)
    ("rewards/folding_reward_func/mean", "folding"),
    ("rewards/composition_reward_func/mean", "composition group"),
    ("rewards/pattern_reward_func/mean", "pattern group"),
    # the earlier four-function run
    ("rewards/vienna_reward_func/mean", "folding"),
    ("rewards/compl_reward_func/mean", "complexity"),
    ("rewards/compo_reward_func/mean", "composition"),
    ("rewards/rep_reward_func/mean", "repeat"),
]


# reads the training log that GRPOTrainer wrote.
def load_metrics(path):
    frame = pd.read_csv(path)
    return frame.sort_values("step").reset_index(drop=True)


# the reward climbs steeply early and then flattens.
def plateau_window(frame, fraction=PLATEAU_FRACTION):
    cut = int(len(frame) * (1 - fraction))
    return frame.iloc[cut:]


# shows what each reward term did over training.
def term_summary(frame):
    tail = plateau_window(frame)
    rows = []
    for column, label in TERMS:
        if column not in frame.columns:
            continue
        rows.append((label, frame[column].iloc[0], frame[column].iloc[-1],
                     tail[column].mean(), tail[column].std()))
    return rows


# three columns say whether the policy stayed close to the pretrained genomic
# prior.
def policy_drift(frame):
    out = {}
    for column in ("kl", "entropy", "reward_std", "frac_reward_zero_std"):
        if column in frame.columns:
            out[column] = (frame[column].iloc[0], frame[column].iloc[-1])
    return out


# a preliminary answer to "does the trained model beat classical search on
# folding", using the training log rather than held-out samples.
def compare_to_baseline(frame, baseline_folding, baseline_name):
    tail = plateau_window(frame)
    # Whichever name this run's folding reward function was logged under.
    column = next((c for c in ("rewards/folding_reward_func/mean",
                               "rewards/vienna_reward_func/mean")
                   if c in frame.columns), None)
    if column is None:
        return "  no folding reward column in this log, skipping the comparison"
    mean = tail[column].mean()
    spread = tail[column].std()
    verdict = "above" if mean > baseline_folding else "below"
    return (f"  trained policy folding term, converged: {mean:.3f} +/- {spread:.3f} "
            f"over {len(tail)} logged steps\n"
            f"  {baseline_name} folding term: {baseline_folding:.3f}\n"
            f"  the trained policy sits {verdict} {baseline_name} on folding\n"
            f"  (training-time telemetry, not held-out generation)")


def main():
    parser = argparse.ArgumentParser(
        description="Summarize a GRPO training run from the trainer's metrics CSV.")
    parser.add_argument("--csv", default=DEFAULT_CSV)
    parser.add_argument("--baseline-folding", type=float, default=0.632,
                        help="folding term reached by simulated annealing")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"no metrics CSV at {args.csv}")
        print("save the trainer's hyenadna_grpo_metrics.csv there to include "
              "training-side evidence.")
        return

    frame = load_metrics(args.csv)
    steps = int(frame["step"].iloc[-1])
    print(f"GRPO training log: {len(frame)} logged points, {steps} steps, "
          f"{frame['epoch'].iloc[-1]:.1f} epochs")
    if "step_time" in frame.columns:
        print(f"{frame['step_time'].mean():.2f} s/step")
    if "completions/mean_length" in frame.columns:
        print(f"completions {frame['completions/mean_length'].iloc[-1]:.0f} bp, "
              f"clipped ratio {frame['completions/clipped_ratio'].iloc[-1]:.2f}")

    print("\nREWARD TERMS over training")
    print(f"{'term':14}{'first':>10}{'last':>10}{'plateau':>12}{'std':>10}")
    for label, first, last, mean, spread in term_summary(frame):
        flag = "   saturated" if mean > 0.999 else ""
        print(f"{label:14}{first:>10.3f}{last:>10.3f}{mean:>12.3f}{spread:>10.3f}{flag}")

    if "reward" in frame.columns:
        print(f"\ntotal weighted sum, the quantity GRPO optimized: "
              f"{frame['reward'].iloc[0]:.3f} -> {frame['reward'].iloc[-1]:.3f} "
              f"out of {sum(WEIGHTS):.1f}")

    print("\nPOLICY DRIFT from the pretrained prior")
    drift = policy_drift(frame)
    for column, (first, last) in drift.items():
        arrow = "flat" if abs(last - first) < 1e-9 else (
            "rising" if last > first else "falling")
        print(f"  {column:22}{first:>9.3f} -> {last:<9.3f} {arrow}")
    if "entropy" in drift:
        print(f"  maximum entropy for four equally likely bases is ln(4) = 1.386")

    print("\nPRELIMINARY COMPARISON")
    print(compare_to_baseline(frame, args.baseline_folding, "simulated annealing"))


if __name__ == "__main__":
    main()
