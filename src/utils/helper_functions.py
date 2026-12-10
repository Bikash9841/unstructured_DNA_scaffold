"""Shared helpers: the ACGT logit mask, dataset construction, loading a tuned
checkpoint, and sampling from it."""

import random

import torch
import torch.nn.functional as F
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils.config import (ARTIFACTS_DIR, BASE_CHECKPOINT, DATA_DIR, DENOVO_PROMPT,
                    FASTA_NAME, TOTAL_LEN)
from src.utils.reward1 import clean_sequence


# --------------------------------------------------------------------------
# Patch 1 -- used at training time and at inference time
# --------------------------------------------------------------------------

def mask_to_nucleotides(model, tokenizer):
    """Add a -inf bias to lm_head so only A, C, G, T can ever be sampled.

    lm_head has 16 outputs against a 12-token vocabulary, so 12-15 are hardware
    padding that crashes sampling. Masking everything except the four bases also
    stops [BOS]/[SEP]/[PAD] appearing mid-sequence. Registered as a hook so the
    same mask applies during generation and during TRL's log-prob computation,
    keeping policy and reference on the same support.
    """
    nuc_ids = [tokenizer.convert_tokens_to_ids(c) for c in "ACGT"]
    assert all(isinstance(i, int) and i >= 0 for i in nuc_ids), nuc_ids

    allow = torch.full((model.lm_head.out_features,), float("-inf"))
    allow[nuc_ids] = 0.0

    def hook(module, inputs, output):
        return output + allow.to(device=output.device, dtype=output.dtype)

    model.lm_head._forward_hooks.clear()
    model.lm_head.register_forward_hook(hook)
    return nuc_ids


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------

def load_barcodes(path=None):
    """Read a FASTA of orthogonal barcodes into a list of strings."""
    path = path or (DATA_DIR / FASTA_NAME)
    seqs = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith(">"):
                seqs.append(line.upper())
    return seqs


def build_prompt_dataset(n_examples=1000, frac_denovo=0.30, fasta=None, seed=0):
    """Prompts are either DENOVO_PROMPT (model writes all TOTAL_LEN bases) or a
    single 25 bp barcode (model writes the rest). Barcodes are drawn without
    replacement, so no seed repeats."""
    barcodes = load_barcodes(fasta)
    rng = random.Random(seed)

    n_denovo = int(round(frac_denovo * n_examples))
    n_seeded = n_examples - n_denovo

    prompts = [DENOVO_PROMPT] * n_denovo
    prompts += rng.sample(barcodes, n_seeded)
    rng.shuffle(prompts)

    return Dataset.from_dict({"prompt": prompts}), barcodes


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------

def load_tuned_model(weights=None, tokenizer_dir=None,
                     base=BASE_CHECKPOINT, device=None):
    """Rebuild the architecture from the base checkpoint, load the tuned weights
    into it, apply the logit mask. Returns (model, tokenizer)."""
    weights = weights or (ARTIFACTS_DIR / "hyenadna_vienna_equal_reward_weights_tuned.pt")
    tokenizer_dir = tokenizer_dir or (ARTIFACTS_DIR / "hyenadna_vienna_tokenizer")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(tokenizer_dir), trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True)

    state = torch.load(weights, map_location="cpu")

    # Training may have resized embeddings when adding a pad token; match
    # whatever shape the saved weights expect before loading them.
    emb_key = next(k for k in state if k.endswith("word_embeddings.weight"))
    n_emb = state[emb_key].shape[0]
    if model.get_input_embeddings().weight.shape[0] != n_emb:
        model.resize_token_embeddings(n_emb)

    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded {weights} | missing {len(missing)} | unexpected {len(unexpected)}")
    if missing:
        print("  missing:", missing[:5])      # .freq filter buffers are fine here
    if unexpected:
        print("  unexpected:", unexpected[:5])

    model.to(device).eval()
    nuc_ids = mask_to_nucleotides(model, tokenizer)
    print(f"device {device} | ACGT ids {dict(zip('ACGT', nuc_ids))}")
    return model, tokenizer


@torch.no_grad()
def generate(model, tokenizer, prompt=None, n=1, total_len=TOTAL_LEN,
             temperature=1.0, top_k=4):
    """Sample n sequences of exactly `total_len` nucleotides, seed included.

    prompt=None      -> de novo, the model writes all total_len bases
    prompt="ACGT..." -> the model continues it up to total_len total

    All n sequences share one prompt, so they generate as a single batch.
    """
    raw = prompt if prompt else DENOVO_PROMPT
    seed_nt = len(clean_sequence(raw))
    steps = max(1, total_len - seed_nt)

    ids = tokenizer(raw, return_tensors="pt")["input_ids"]
    ids = ids.repeat(n, 1).to(model.device)

    for _ in range(steps):
        logits = model(input_ids=ids).logits[:, -1, :] / temperature
        if top_k:
            values, _ = torch.topk(logits, top_k)
            logits = logits.masked_fill(logits < values[:, -1:], -float("Inf"))
        nxt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
        ids = torch.cat([ids, nxt], dim=-1)

    return [clean_sequence(tokenizer.decode(row, skip_special_tokens=True))
            for row in ids]