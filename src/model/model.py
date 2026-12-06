"""Build the HyenaDNA policy GRPOTrainer can train.

Three patches are needed to run HyenaDNA inside TRL:

  1. ACGT-only logit mask   -- lm_head has 16 outputs for a 12-token vocab, and
                               the 4 padding logits crash sampling. Lives in
                               utils/helper_functions.py because inference needs
                               it too.
  2. Length-aware generate  -- max_completion_length is one global number, so a
                               seeded prompt would overshoot TOTAL_LEN.
  3. Forward kwarg filter   -- HyenaDNA's forward() rejects attention_mask,
                               which TRL always passes.
"""

import functools
import inspect
import sys
import types
from pathlib import Path

# sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "utils"))

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from src.utils.config import BASE_CHECKPOINT, TOTAL_LEN
from src.utils.helper_functions import mask_to_nucleotides


def load_base(base=BASE_CHECKPOINT):
    """Pretrained model and tokenizer, with the pad token and generation_config
    GRPOTrainer requires."""
    model = AutoModelForCausalLM.from_pretrained(
        base, trust_remote_code=True, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)

    if tokenizer.pad_token is None:
        if getattr(tokenizer, "eos_token", None):
            tokenizer.pad_token = tokenizer.eos_token
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
            model.resize_token_embeddings(len(tokenizer))

    model.generation_config = GenerationConfig(
        bos_token_id=getattr(tokenizer, "bos_token_id", None),
        eos_token_id=getattr(tokenizer, "eos_token_id", None),
        pad_token_id=tokenizer.pad_token_id,
    )
    return model, tokenizer


def patch_length_aware_generate(model, nuc_ids, total_len=TOTAL_LEN):
    """Patch 2. Counts the nucleotides already in the prompt and generates only
    total_len minus that, so seed + completion is always total_len.

    Every row of a batch is the same prompt while
    per_device_train_batch_size == num_generations, so one target length serves
    the whole batch and the returned tensor needs no padding and no EOS.
    """

    def patched_generate(self, inputs=None, generation_config=None, **kwargs):
        input_ids = inputs if inputs is not None else kwargs.get("input_ids")
        if input_ids is None:
            raise ValueError("input_ids must be provided to generate()")

        max_new_tokens = kwargs.get("max_new_tokens", total_len)
        temperature = kwargs.get("temperature", 1.0)
        top_k = kwargs.get("top_k", 4)

        if generation_config is not None:
            max_new_tokens = getattr(generation_config, "max_new_tokens", max_new_tokens)
            temperature = getattr(generation_config, "temperature", temperature)
            top_k = getattr(generation_config, "top_k", top_k)
        max_new_tokens = kwargs.get("max_new_tokens", max_new_tokens)

        generated = input_ids.clone().to(self.device)

        nuc = torch.tensor(nuc_ids, device=generated.device)
        prompt_nt = int(torch.isin(generated, nuc).sum(dim=1).min().item())
        steps = max(1, min(total_len - prompt_nt, max_new_tokens))

        with torch.no_grad():
            for _ in range(steps):
                logits = self(input_ids=generated).logits[:, -1, :]

                if temperature != 1.0 and temperature > 0.0:
                    logits = logits / temperature

                if top_k is not None and top_k > 0:
                    values, _ = torch.topk(logits, top_k)
                    logits = logits.masked_fill(logits < values[:, -1:], -float("Inf"))

                probs = F.softmax(logits, dim=-1)
                generated = torch.cat(
                    [generated, torch.multinomial(probs, num_samples=1)], dim=-1)

        return generated

    model.generate = types.MethodType(patched_generate, model)
    return model


def _patch_class_forward(cls):
    if getattr(cls.forward, "_is_patched_for_grpo", False):
        return

    original_forward = cls.forward
    sig = inspect.signature(original_forward)
    accepts_kwargs = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

    if not accepts_kwargs:
        @functools.wraps(original_forward)
        def patched_forward(self, *args, **kwargs):
            valid = {k: v for k, v in kwargs.items() if k in sig.parameters}
            return original_forward(self, *args, **valid)

        patched_forward._is_patched_for_grpo = True
        cls.forward = patched_forward


def patch_forward_kwargs(model):
    """Patch 3. Applied at the class level so the trainer's reference model,
    which is a deepcopy, is covered too."""
    _patch_class_forward(type(model))
    if hasattr(model, "base_model"):
        _patch_class_forward(type(model.base_model))
    if hasattr(model, "hyena"):
        _patch_class_forward(type(model.hyena))
    return model


def build_training_model(base=BASE_CHECKPOINT, total_len=TOTAL_LEN):
    """Pretrained model and tokenizer with all three patches applied."""
    model, tokenizer = load_base(base)
    nuc_ids = mask_to_nucleotides(model, tokenizer)
    patch_length_aware_generate(model, nuc_ids, total_len)
    patch_forward_kwargs(model)
    print(f"model ready | vocab {tokenizer.vocab_size} "
          f"| lm_head {model.lm_head.out_features} "
          f"| ACGT ids {dict(zip('ACGT', nuc_ids))}")
    return model, tokenizer