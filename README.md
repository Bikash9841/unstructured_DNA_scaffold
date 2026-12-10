# Reinforcement Learning for Unstructured DNA Scaffold Generation

Fine-tuning the [HyenaDNA](https://huggingface.co/LongSafari/hyenadna-medium-160k-seqlen-hf)
genomic foundation model with **GRPO** (Group Relative Policy Optimization) to
generate 300 bp **biophysically neutral** DNA — sequence that folds as little as
possible, keeps a balanced base composition, and carries no repetitive structure.

Useful as spacers, linkers and filler in synthetic constructs, where the DNA has
to be present but must not *do* anything. Rather than training on a curated
corpus, neutrality is defined as a scoring function and the model is optimized
against it with reinforcement learning.

---

## Quickstart

```bash
conda create -n <env_name> python=3.13
conda activate <env_name>
pip install -r requirements.txt

python3 -m streamlit run app/app.py --server.port 8501 --server.headless true
```