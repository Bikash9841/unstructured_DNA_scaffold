"""GRPO fine-tuning of HyenaDNA for neutral 300 bp DNA.

    python src/model/train.py
    python src/model/train.py --epochs 3 --examples 1000 --name run2
    python src/model/train.py --reward-weights 2 1 1

Saves the tuned weights and tokenizer to artifacts/ and the metrics to outputs/.
"""

import argparse
import sys
from pathlib import Path

# sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

import pandas as pd
import torch
from trl import GRPOConfig, GRPOTrainer

from src.utils.config import ARTIFACTS_DIR, DATA_DIR, FASTA_NAME, OUTPUTS_DIR_METRIC,OUTPUTS_DIR_PLOT, TOTAL_LEN
from src.utils.helper_functions import build_prompt_dataset, mask_to_nucleotides
from src.model.model import build_training_model
from src.utils.generate_plots import generate_plots
from src.utils.reward_func import REWARD_FUNCS


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--name", default="hyenadna_vienna_tuned",
                   help="basename for the saved weights, tokenizer and metrics")
    p.add_argument("--fasta", default=f"{DATA_DIR}/{FASTA_NAME}",
                   help=f"barcode FASTA (default data/{FASTA_NAME})")
    p.add_argument("--examples", type=int, default=1000)
    p.add_argument("--frac-denovo", type=float, default=0.30)
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--num-generations", type=int, default=5,
                   help="GRPO group size; also the per-device batch size, so "
                        "each batch holds exactly one prompt")
    p.add_argument("--grad-accum", type=int, default=5)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--beta", type=float, default=0.001, help="KL coefficient")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--reward-weights", type=float, nargs=3,
                   default=[1.0, 1.0, 1.0],
                   metavar=("FOLDING", "COMPOSITION", "PATTERN"),
                   help="equal by default: weighting folding higher lets the "
                        "model buy folding with strand skew")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR_METRIC.mkdir(parents=True, exist_ok=True)

    model, tokenizer = build_training_model()

    train_dataset, _ = build_prompt_dataset(
        n_examples=args.examples,
        frac_denovo=args.frac_denovo,
        fasta=args.fasta or (DATA_DIR / FASTA_NAME),
        seed=args.seed,
    )
    seed_nt = [sum(ch in "ACGT" for ch in p) for p in train_dataset["prompt"]]
    print(f"dataset: {len(train_dataset)} prompts | seed lengths "
          f"{sorted(set(seed_nt))} | generating "
          f"{sorted({TOTAL_LEN - k for k in set(seed_nt)})}")

    training_args = GRPOConfig(
        # output_dir=str(OUTPUTS_DIR_METRIC / f"{args.name}_trainer"),
        learning_rate=args.lr,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.num_generations,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=TOTAL_LEN,
        temperature=args.temperature,
        beta=args.beta,
        reward_weights=list(args.reward_weights),
        logging_steps=10,
        remove_unused_columns=False,   # keeps `prompt` reachable in rewards
        trust_remote_code=True,
        save_strategy="no",            # safetensors chokes on shared .freq buffers
        seed=args.seed,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=REWARD_FUNCS,
        args=training_args,
        train_dataset=train_dataset,
    )

    # The reference model is a deepcopy made inside the trainer. Without the same
    # logit mask, policy and reference normalize over different supports and the
    # KL term stops meaning anything.
    ref = getattr(trainer, "ref_model", None)
    if ref is not None and not ref.lm_head._forward_hooks:
        mask_to_nucleotides(ref, tokenizer)
    print("ref model hooks:", None if ref is None else len(ref.lm_head._forward_hooks))

    print("Starting GRPO Training.....")
    trainer.train()

    weights_path = ARTIFACTS_DIR / f"{args.name}.pt"
    tokenizer_path = ARTIFACTS_DIR / f"{args.name}_tokenizer"
    metrics_path = OUTPUTS_DIR_METRIC / f"{args.name}_metrics.csv"

    torch.save(model.state_dict(), weights_path)
    tokenizer.save_pretrained(tokenizer_path)

    df = pd.DataFrame(trainer.state.log_history)
    if "step" in df.columns:
        df = df.groupby("step", as_index=False).mean(numeric_only=True)
    df.to_csv(metrics_path, index=False)

    print(f"\nweights   -> {weights_path}")
    print(f"tokenizer -> {tokenizer_path}")
    print(f"metrics   -> {metrics_path}")

    if not args.no_plots:
        generate_plots(df, OUTPUTS_DIR_PLOT, args.name)

    cols = [c for c in df.columns if c.startswith("rewards/") and c.endswith("/mean")]
    if cols and len(df):
        last = df.iloc[-1]
        print("\nfinal step:")
        for c in cols:
            print(f"  {c.split('/')[1]:28s} {last[c]:.3f}")
        for c in ("reward", "kl", "entropy"):
            if c in df.columns:
                print(f"  {c:28s} {last[c]:.3f}")


if __name__ == "__main__":
    main()
