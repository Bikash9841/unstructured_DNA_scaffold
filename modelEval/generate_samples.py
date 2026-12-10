import argparse
import os
import random
import sys

# Windows plus Anaconda loads two copies of Intel's OpenMP library, one from
# Anaconda's MKL and one from pip's torch, and the second copy aborts the
# process. This flag tells OpenMP to continue anyway. It has to be set before
# torch is imported, so it goes above that import rather than with the others.
# Harmless on Linux, where the conflict does not happen.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.append(os.path.join(ROOT, "src", "utils"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

GENERATED_DIR = os.path.join(HERE, "generated")
PRETRAINED = "LongSafari/hyenadna-medium-160k-seqlen-hf"
TUNED = os.path.join(ROOT, "artifacts", "hyenadna_vienna_tuned.pt")
FASTA = os.path.join(ROOT, "data", "bc25mer.240k.fasta")
BOS_PREFIX = "[BOS]"
BASES = "ACGT"


# loads HyenaDNA and, when given a path, applies the GRPO-trained weights on
# top.
def load_model(state_dict_path=None):
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(PRETRAINED, trust_remote_code=True)
    if tokenizer.pad_token is None:
        if getattr(tokenizer, "eos_token", None):
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            model.resize_token_embeddings(len(tokenizer))
    if state_dict_path:
        state = torch.load(state_dict_path, map_location="cpu")
        missing, unexpected = model.load_state_dict(state, strict=False)
        loaded = len(state) - len(unexpected)
        print(f"  loaded {loaded} of {len(state)} saved tensors, "
              f"{len(missing)} missing, {len(unexpected)} unexpected")
        # A checkpoint that only partly applies would be evaluated under the
        # label of the trained model while being mostly the pretrained one, so
        # stop rather than report a result that is not what it claims to be.
        if missing or unexpected:
            raise SystemExit(
                "checkpoint does not match the model: refusing to generate. "
                "Check that the state dict came from this architecture.")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device


# the same forward hook the training notebook puts on lm_head, so sampling
# here matches sampling during training.
def add_nucleotide_mask(tokenizer, model):
    nuc_ids = [tokenizer.convert_tokens_to_ids(c) for c in BASES]
    assert all(isinstance(i, int) and i >= 0 for i in nuc_ids), nuc_ids
    allow = torch.full((model.lm_head.out_features,), float("-inf"))
    allow[nuc_ids] = 0.0

    def hook(module, inputs, output):
        return output + allow.to(device=output.device, dtype=output.dtype)

    model.lm_head._forward_hooks.clear()
    model.lm_head.register_forward_hook(hook)
    return nuc_ids


# the seed prompts training used for 70 percent of its examples.
def load_barcodes(path, limit=5000):
    seqs = []
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line and not line.startswith(">"):
                seqs.append(line.upper())
                if len(seqs) >= limit:
                    break
    return seqs


# generates the whole batch together.
def sample_batch(tokenizer, model, device, nuc_ids, prompts, length,
                 temperature=1.0, seed=0):
    torch.manual_seed(seed)
    encoded = [tokenizer(p, return_tensors="pt")["input_ids"][0] for p in prompts]
    width = min(len(e) for e in encoded)
    ids = torch.stack([e[:width] for e in encoded]).to(device)

    nuc = torch.tensor(nuc_ids, device=device)
    prompt_nt = int(torch.isin(ids, nuc).sum(dim=1).min().item())
    steps = max(0, length - prompt_nt)

    with torch.no_grad():
        for _ in range(steps):
            logits = model(input_ids=ids).logits[:, -1, :]
            if temperature != 1.0 and temperature > 0.0:
                logits = logits / temperature
            probs = torch.softmax(logits, dim=-1)
            ids = torch.cat([ids, torch.multinomial(probs, num_samples=1)], dim=-1)

    lookup = {int(i): b for i, b in zip(nuc_ids, BASES)}
    out = []
    for row in ids:
        out.append("".join(lookup[int(t)] for t in row if int(t) in lookup)[:length])
    return out


# one sequence per line, which is the format run_evaluation.py reads.
def write_sequences(name, seqs, settings):
    os.makedirs(GENERATED_DIR, exist_ok=True)
    path = os.path.join(GENERATED_DIR, name + ".txt")
    with open(path, "w") as handle:
        handle.write("\n".join(seqs) + "\n")
    # Record how these were made, next to the file, so two sets generated under
    # different settings cannot be compared by accident.
    with open(os.path.join(GENERATED_DIR, name + ".meta.txt"), "w") as handle:
        for key, value in sorted(settings.items()):
            handle.write(f"{key}: {value}\n")
    print(f"wrote {len(seqs)} sequences of {len(seqs[0])} bp to {path}")


def main():
    parser = argparse.ArgumentParser(
        description="Sample DNA from HyenaDNA, trained or untrained, into generated/.")
    parser.add_argument("--state-dict", default=None,
                        help=f"trained weights, normally {TUNED}")
    parser.add_argument("--trained", action="store_true",
                        help="shorthand for --state-dict pointing at artifacts/")
    parser.add_argument("--out", default=None, help="file stem inside generated/")
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--length", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeded", action="store_true",
                        help="start each sequence from a bc25mer barcode, as 70 "
                             "percent of training prompts did")
    args = parser.parse_args()

    state = args.state_dict or (TUNED if args.trained else None)
    stem = args.out or ("hyenadna_trained" if state else "hyenadna_untrained")

    print(f"loading {'trained weights' if state else 'pretrained model'}")
    tokenizer, model, device = load_model(state)
    nuc_ids = add_nucleotide_mask(tokenizer, model)

    rng = random.Random(args.seed)
    if args.seeded:
        barcodes = load_barcodes(FASTA)
        prompts = [BOS_PREFIX + rng.choice(barcodes) for _ in range(args.n)]
    else:
        prompts = [BOS_PREFIX + rng.choice(BASES) for _ in range(args.n)]

    print(f"sampling {args.n} sequences of {args.length} bp on {device}")
    seqs = sample_batch(tokenizer, model, device, nuc_ids, prompts,
                        args.length, args.temperature, args.seed)
    write_sequences(stem, seqs, {
        "checkpoint": PRETRAINED,
        "state_dict": state or "none (pretrained)",
        "n": args.n, "length": args.length,
        "temperature": args.temperature, "seed": args.seed,
        "prompt": "bc25mer seed" if args.seeded else "de novo",
    })


if __name__ == "__main__":
    main()
