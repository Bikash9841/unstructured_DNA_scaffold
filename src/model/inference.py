"""Generate neutral DNA from the GRPO-tuned HyenaDNA and score it.

    python inference.py -n 10
    python inference.py -n 10 --prompt TATGAGGACGAATCTCCCGCTTATA
    python inference.py -n 20 --out scaffolds.fasta --length 300
"""

import argparse
import statistics
import sys

# sys.path.append("../")

from src.utils.helper_functions import load_tuned_model, generate, TOTAL_LEN
from src.utils.reward1 import terms, grouped_terms, total_additive

TERM_NAMES = ["folding", "complexity", "composition", "repeat", "symmetry", "kmer"]


def skews(seq):
    a, t, g, c = (seq.count(x) for x in "ATGC")
    at = abs(a - t) / (a + t) if (a + t) else 1.0
    gc = abs(g - c) / (g + c) if (g + c) else 1.0
    return at, gc


def report(seqs, prompt=None, verbose=True):
    """Scores every sequence, prints a table, returns the rows."""
    rows = []
    for i, s in enumerate(seqs, 1):
        t = terms(s)
        rows.append(t)
        if not verbose:
            continue
        '''
        at, gc = skews(s)
        gc_frac = (s.count("G") + s.count("C")) / len(s)
        print(f"\n>>> seq {i}  len={len(s)}  GC={gc_frac:.3f}  "
              f"AT_skew={at:.3f}  GC_skew={gc:.3f}"
              + (f"  seeded={s.startswith(prompt)}" if prompt else ""))
        '''
        print(s)
        # print("    " + "  ".join(f"{n}={v:.3f}" for n, v in zip(TERM_NAMES, t)))

        print(f"    grouped={[round(x, 3) for x in grouped_terms(s)]}"
              f"  total={total_additive(s):.3f}")

    print("\n" + "=" * 70)
    print(f"mean over {len(seqs)} sequences")
    means = {n: statistics.mean(c) for n, c in zip(TERM_NAMES, zip(*rows))}
    for n, v in means.items():
        print(f"  {n:12s} {v:.3f}")
    print(f"  {'TOTAL':12s} {statistics.mean(total_additive(s) for s in seqs):.3f}")
    return rows


def write_fasta(path, seqs, tag="neutral"):
    with open(path, "w") as f:
        for i, s in enumerate(seqs, 1):
            fold, comp, patt = grouped_terms(s)
            f.write(f">{tag}_{i} len={len(s)} folding={fold:.3f} "
                    f"composition={comp:.3f} pattern={patt:.3f}\n{s}\n")
    print(f"\nwrote {len(seqs)} sequences to {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-n", "--num", type=int, default=1,
                   help="how many sequences to generate (default 1)")
    p.add_argument("--prompt", default=None,
                   help="seed sequence to continue; omit for de novo")
    p.add_argument("--length", type=int, default=TOTAL_LEN,
                   help=f"total length including the seed (default {TOTAL_LEN})")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-k", type=int, default=4)
    p.add_argument("--out", default=None, help="write results to this FASTA file")
    p.add_argument("--quiet", action="store_true",
                   help="print only the mean table, not each sequence")
    p.add_argument("--weights", default=None, help="override the .pt path")
    p.add_argument("--tokenizer", default=None, help="override the tokenizer dir")
    args = p.parse_args()

    kwargs = {}
    if args.weights:
        kwargs["weights"] = args.weights
    if args.tokenizer:
        kwargs["tokenizer_dir"] = args.tokenizer
    model, tokenizer = load_tuned_model(**kwargs)

    seqs = generate(model, tokenizer, prompt=args.prompt, n=args.num,
                    total_len=args.length, temperature=args.temperature,
                    top_k=args.top_k)

    report(seqs, prompt=args.prompt, verbose=not args.quiet)

    if args.out:
        write_fasta(args.out, seqs)


if __name__ == "__main__":
    main()