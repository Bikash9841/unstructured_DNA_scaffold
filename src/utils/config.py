"""Shared constants and project paths. Imported by everything else."""

from pathlib import Path

# .../dna_scaffold/src/utils/config.py -> .../dna_scaffold
ROOT          = Path(__file__).resolve().parents[2]
DATA_DIR      = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
OUTPUTS_DIR_PLOT = ROOT / "outputs/plots"
OUTPUTS_DIR_METRIC = ROOT / "outputs/metrics"

BASE_CHECKPOINT = "LongSafari/hyenadna-medium-160k-seqlen-hf"
FASTA_NAME      = "bc25mer.240k.fasta"

TOTAL_LEN      = 300      # seed + generated, always
MIN_SCORED_LEN = 250      # guard: a scored sequence should be exactly TOTAL_LEN
DENOVO_PROMPT  = "[BOS]"  # prompt used when there is no seed
