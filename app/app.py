"""Neutral DNA Scaffold — side-by-side comparison app.

    python3 -m streamlit run app/app.py

Pick two sources, draw one 300 nt sequence from each, fold both and compare
their secondary structure and the three reward scores.
"""

import random

import matplotlib.pyplot as plt
import streamlit as st
import torch

from src.utils.config import ARTIFACTS_DIR, TOTAL_LEN
from src.utils.folding import fold_dna
from src.utils.helper_functions import (generate, load_barcodes, load_tuned_model,
                                        mask_to_nucleotides)
from src.model.model import load_base
from src.utils.plot_fold import plot_structure_auto
from src.utils.reward1 import clean_sequence, grouped_terms

GROUP_NAMES = ["folding", "composition", "pattern"]

GENERATED = {"Base HyenaDNA", "GRPO-tuned"}
SOURCES = ["GRPO-tuned", "Base HyenaDNA", "Random DNA",
           "Human promoter", "Validated barcodes"]

st.set_page_config(page_title="Neutral DNA Scaffold", layout="wide")


# --------------------------------------------------------------------------
# cached loaders
# --------------------------------------------------------------------------

@st.cache_resource(show_spinner="loading base HyenaDNA…")
def get_base():
    m, t = load_base()
    mask_to_nucleotides(m, t)
    return m, t


@st.cache_resource(show_spinner="loading tuned model…")
def get_tuned(weights_name):
    # train.py saves "<name>.pt" alongside "<name>_tokenizer", so derive the
    # tokenizer from the chosen weights rather than using the default.
    stem = weights_name[:-3] if weights_name.endswith(".pt") else weights_name
    tok_dir = ARTIFACTS_DIR / f"{stem}_tokenizer"
    if not tok_dir.is_dir():
        tok_dir = None
    return load_tuned_model(weights=ARTIFACTS_DIR / weights_name,
                            tokenizer_dir=tok_dir)


@st.cache_data(show_spinner="loading barcodes…")
def get_barcodes():
    return load_barcodes()


@st.cache_data(show_spinner="loading promoters…")
def get_promoters():
    from datasets import load_dataset
    ds = load_dataset("InstaDeepAI/nucleotide_transformer_downstream_tasks")
    split = "test" if "test" in ds else "train"
    rows = ds[split].filter(lambda x: x["task"] == "promoter_all")
    seqs = [clean_sequence(r["sequence"]) for r in rows if r["label"] == 1]
    return [s for s in seqs if len(s) == TOTAL_LEN]


def weight_files():
    return sorted(p.name for p in ARTIFACTS_DIR.glob("*.pt")) or ["(none found)"]


# --------------------------------------------------------------------------
# sequence sources
# --------------------------------------------------------------------------

def make_sequence(source, seed, temperature, top_k, weights_name):
    rng = random.Random(seed)
    if source == "Base HyenaDNA":
        torch.manual_seed(seed)
        m, t = get_base()
        return generate(m, t, n=1, temperature=temperature, top_k=top_k)[0]
    if source == "GRPO-tuned":
        torch.manual_seed(seed)
        m, t = get_tuned(weights_name)
        return generate(m, t, n=1, temperature=temperature, top_k=top_k)[0]
    if source == "Random DNA":
        return "".join(rng.choice("ACGT") for _ in range(TOTAL_LEN))
    if source == "Human promoter":
        return rng.choice(get_promoters())
    if source == "Validated barcodes":
        bcs = get_barcodes()
        return "".join(rng.sample(bcs, TOTAL_LEN // len(bcs[0])))
        # return bcs
    raise ValueError(source)


# --------------------------------------------------------------------------
# sidebar
# --------------------------------------------------------------------------

st.sidebar.header("Compare")
src_a = st.sidebar.selectbox("Left", SOURCES, index=1)
src_b = st.sidebar.selectbox("Right", SOURCES, index=0)

st.sidebar.header("Checkpoint")
weights_name = st.sidebar.selectbox("tuned weights", weight_files())

st.sidebar.header("Sampling")
needs_model = {src_a, src_b} & GENERATED
temperature = st.sidebar.slider("temperature", 0.5, 1.5, 1.0, 0.05,
                                disabled=not needs_model)
top_k = st.sidebar.slider("top-k", 1, 4, 4, 1, disabled=not needs_model)
base_seed = st.sidebar.number_input(
    "base seed", 0, 10_000, 0, 1,
    help="Every click advances the seed, so you always get new sequences. "
         "Reset this to repeat a run from the beginning.")

go = st.sidebar.button("Generate", type="primary", use_container_width=True)

st.sidebar.caption(
    "Generated sequences are 300 nt. Barcodes are validated 25-mers. "
    "Promoters are 300 bp positives from `promoter_all`."
)


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

st.title("Unstructured DNA Scaffold Generation")
st.caption("Each generated sequence is scored with the three "
           "reward functions the model was trained on. Stems and loops mark "
           "bases that pair with each other, so a flat line means no folding.")

if "run" not in st.session_state:
    st.session_state["run"] = 0

if go:
    # advance on every click so the same seed box does not return the same
    # sequence twice
    st.session_state["run"] += 1
    rs = int(base_seed) + st.session_state["run"] * 7919
    with st.spinner("Generating sequences..."):
        st.session_state["pair"] = [
            (src_a, make_sequence(src_a, rs, temperature, top_k, weights_name)),
            (src_b, make_sequence(src_b, rs + 1, temperature, top_k, weights_name)),
        ]

if "pair" not in st.session_state:
    st.info("Pick two sources in the sidebar and press **Generate**.")
    st.stop()

scored = []

for col, (name, seq) in zip(st.columns(2), st.session_state["pair"]):
    structure, mfe = fold_dna(seq)
    g = grouped_terms(seq)
    scored.append((name, seq, structure, mfe, g))

    with col:
        st.subheader(name)
        for box, label, val in zip(st.columns(3), GROUP_NAMES, g):
            box.metric(label, f"{val:.3f}")
        st.caption(f"MFE **{mfe:.2f}** kcal/mol  ·  "
                   f"{structure.count('(')} base pairs  ·  "
                   f"{2*structure.count('(')/len(seq):.0%} of bases paired")

        fig, _ = plot_structure_auto(seq, structure, mfe, title=None, width=9,
                                     max_h=7.0)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        with st.expander("sequence and structure"):
            st.code("\n".join(seq[i:i + 60] for i in range(0, len(seq), 60)),
                    language=None)
            st.code("\n".join(structure[i:i + 60]
                              for i in range(0, len(structure), 60)), language=None)

fasta = "".join(f">{n.replace(' ', '_')}\n{s}\n" for n, s, *_ in scored)
st.download_button("Download both as FASTA", fasta, "comparison.fasta",
                   "text/plain")