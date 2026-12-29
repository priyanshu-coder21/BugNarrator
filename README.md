# BugNarrator

**Live Demo:** [bugnarrator.streamlit.app](https://bugnarrator.streamlit.app)

BugNarrator is a custom decoder-only Transformer built from scratch in PyTorch—including a custom Byte-Level BPE tokenizer—that turns informal software bug descriptions into structured 7-field bug reports.

## Overview

Developers and testers often log issues in casual prose:

> *"Hey, I ran into a bug on Firefox 73.0 on Linux. When I type something in the URL bar, no suggestions or search engines pop down at all. I expected suggestions related to my typed query to show up."*

BugNarrator converts that input into a standardized report with 7 fields (`Title`, `Description`, `Steps to Reproduce`, `Expected Result`, `Actual Result`, `Environment`, `Severity`). When environment details are missing, the model outputs `Not specified`, and `Severity` defaults to `Needs Review` to discourage hallucination.

## Architecture (v2.1 — Regularized Weight-Tied BPE GPT)

```text
Input Token IDs (<BUG>\n{raw_bug}\n\n<REPORT>\n...)
        │
        ▼
Token Embedding (2048 × 256) + Positional Embedding (512 × 256) + Dropout (0.25)
        │
        ▼
6 × Pre-LayerNorm Transformer Blocks
   ├── LayerNorm -> Masked Multi-Head Self-Attention (8 heads, causal SDPA) -> Residual
   └── LayerNorm -> Feed-Forward Network (256 -> 1024 GELU -> 256)          -> Residual
        │
        ▼
Final LayerNorm -> Weight-Tied Linear LM Head (256 -> 2048) -> Next-Token Logits
```

- **Parameters:** `5,389,824` (~5.39M trainable parameters with tied embedding/LM head weights; `20.6 MB` checkpoint)
- **Tokenizer:** Custom Byte-Level BPE (`model/bpe_tokenizer.py`) trained on `dataset/train.csv` (`vocab_size = 2,048`: 5 special tokens + 256 UTF-8 bytes + 1,787 learned merges)
- **Loss:** Report-only cross-entropy (`ignore_index = -100` on `<BUG>` prompt and `<PAD>` tokens) with `label_smoothing = 0.05` during training
- **Decoding:** Greedy or Temperature/Top-K sampling with frequency-scaled repetition penalty (`1.15`, whitespace-exempt), consecutive-token cap, and no-repeat 4-gram blocking

## Dataset

Built from open-source **VS Code** (`ms_vscode_bugs`) and **Firefox** (`firefox`) bug reports in [av9ash/gitbugs](https://github.com/av9ash/gitbugs) (CC BY 4.0):

| Split | Rows | VS Code | Firefox |
| --- | ---: | ---: | ---: |
| **Train (80%)** | 2,822 | 1,600 | 1,222 |
| **Validation (10%)** | 352 | 200 | 152 |
| **Test (10%)** | 354 | 200 | 154 |
| **Total Cleaned** | **3,528** | **2,000** | **1,528** |

- Stratified split by project with zero ID overlap across splits.
- Byte-Level BPE achieves `3.56×` compression over character-level tokens (median `218`, max `467` tokens — zero truncated rows at `block_size = 512`).
- ~20% of examples omit environment metadata in both input and target (`Environment: Not specified`).

### Dataset Citation
```bibtex
@article{patil2025gitbugs,
  title={GitBugs: Bug Reports for Duplicate Detection, Retrieval Augmented Generation, Triage, and More},
  author={Patil, Avinash},
  journal={arXiv preprint arXiv:2504.09651},
  year={2025}
}
```

## Model Iterations & Results

### 1. v1 — Character-Level Baseline (`vocab=145`, `block_size=1024`, `5.07M` params)
Trained for 20 epochs with fused causal scaled dot-product attention and non-persistent causal masks. Loss converged cleanly (`val_loss = 1.0307`, `test_loss = 1.0159`), and early headings appeared reliably, but character-level reports ran 800–925 tokens long—causing frequent truncation before `Environment:` and `Severity:` (**6.2%** 7-field validity, **0.2391** ROUGE-L).

### 2. v2 — Byte-Level BPE (`vocab=2048`, `block_size=512`, `5.92M` params)
Replaced character tokenization with a custom Byte-Level BPE tokenizer (`3.56×` shorter sequences), cutting `block_size` to `512`. 7-field format validity jumped from **6.2% → 92.4%** and ROUGE-L rose to **0.4124**, though light regularization (`dropout=0.1`, `weight_decay=0.01`) caused `val_loss` to overfit after Epoch 17 (`2.8284`).

### 3. v2.1 — Weight Tying, Regularization & Decoding Guards (`5.39M` params)
Added GPT-2 weight tying (`lm_head.weight = token_embedding_table.weight`), increased `dropout` to `0.25` and `weight_decay` to `0.1`, added `label_smoothing = 0.05`, and enabled early stopping (`patience = 5`). Validation loss improved smoothly to **`2.5739`** at Epoch 33 (matching held-out **`test_loss = 2.5759`**), 7-field validity reached **`98.3%`** (`348/354`), and ROUGE-L reached **`0.4638`**. During live app testing, numeric version strings occasionally triggered greedy token loops, which were resolved in `inference/generate.py` with a frequency-scaled repetition penalty, consecutive-token cap, and no-repeat 4-gram blocking.

### Test Set Comparison (354 Held-Out Bugs)

| Metric | v1 Char-Level | v2 BPE | **v2.1 Regularized BPE** |
| --- | ---: | ---: | ---: |
| **Parameters** | 5.07M | 5.92M | **5.39M** *(weight-tied)* |
| **Best Epoch** | 20 | 17 | **33** |
| **Train / Val Loss** | `1.02` / `1.03` *(char)* | `1.79` / `2.83` *(BPE)* | **`2.22` / `2.57`** *(BPE)* |
| **Held-Out Test Loss** | `1.0159` *(char)* | `2.8174` *(BPE)* | **`2.5759`** *(BPE)* |
| **Average ROUGE-L (F1)** | `0.2391` | `0.4124` | **`0.4638`** |
| **7-Field Format Validity** | `6.2%` | `92.4%` | **`98.3%`** *(348 / 354)* |
| **Environment Hallucination Rate** | `1.4%` | `5.6%` | **`5.6%`** |

### Per-Field Presence (v2.1, 354 Test Bugs)

| Field | Presence Rate |
| --- | ---: |
| `Title:` | **100.0%** |
| `Description:` | **99.7%** |
| `Expected Result:` | **99.4%** |
| `Actual Result:` | **99.4%** |
| `Steps to Reproduce:` | **99.2%** |
| `Environment:` | **99.2%** |
| `Severity:` | **98.9%** |

![Training and Validation Loss Curve](checkpoints/loss_curve.png)

## Project Structure

```text
BugNarrator/
├── dataset/
│   ├── build_dataset.py         # Extracts bug pairs from av9ash/gitbugs
│   ├── clean_and_split.py       # Cleans, scrubs PII, validates, splits 80/10/10
│   ├── raw_data.csv
│   ├── cleaned_data.csv
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── model/
│   ├── tokenizer.py             # Character-level tokenizer + loader
│   ├── vocab.json               # Saved char vocabulary (145 tokens)
│   ├── bpe_tokenizer.py         # Custom Byte-Level BPE tokenizer
│   ├── bpe_tokenizer.json       # Saved BPE merges (2,048 tokens)
│   ├── dataset.py               # PyTorch Dataset & DataLoader with loss masking
│   ├── attention.py             # Single-head & multi-head causal self-attention
│   ├── transformer.py           # FeedForward & Pre-LN Transformer block
│   └── gpt.py                   # Weight-tied BugNarratorGPT architecture
├── training/
│   ├── train.py                 # Training loop (AdamW, cosine LR, early stopping)
│   └── evaluate.py              # Test loss, ROUGE-L, format & hallucination metrics
├── inference/
│   └── generate.py              # Autoregressive decoding with repetition guards
├── app/
│   └── streamlit_app.py         # Streamlit web UI
├── checkpoints/
│   ├── model.pth                # Trained v2.1 weights (20.6 MB)
│   ├── training_history.json    # Epoch-by-epoch loss history
│   ├── loss_curve.png           # Train vs. validation loss plot
│   └── eval_results.json        # Test evaluation metrics
├── requirements.txt
└── README.md
```

## Quickstart

```bash
# Activate virtual environment
source venv/bin/activate

# Train BPE v2.1
PYTHONPATH=. python training/train.py --tokenizer bpe --epochs 35 --batch-size 16 --block-size 512 --dropout 0.25 --weight-decay 0.1 --label-smoothing 0.05 --patience 5 --lr 3e-4

# Evaluate on held-out test set
PYTHONPATH=. python training/evaluate.py --num-samples 0 --max-new-tokens 300 --repetition-penalty 1.15 --greedy

# Generate a bug report from CLI
PYTHONPATH=. python inference/generate.py --greedy --bug "Login page freezes on Chrome after wrong password."

# Launch Streamlit app
streamlit run app/streamlit_app.py
```

## Limitations & Future Work

- **Corpus size:** Trained from scratch on `2,822` real bug pairs (~5.39M params) with no pretrained weights. Structure adherence is high (`98.3%`), while phrasing on unseen identifiers can still paraphrase loosely. Scaling to 15K–30K pairs across more projects would improve span fidelity.
- **Domain coverage:** Training data currently comes from VS Code and Firefox; adding mobile, backend API, and web app bug reports would broaden generalization.
