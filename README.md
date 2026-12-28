# BugNarrator — Custom GPT-Based Software Bug Report Generator

**Live Demo:** [bugnarrator.streamlit.app](https://bugnarrator.streamlit.app)

BugNarrator is a decoder-only Transformer (modeled after Karpathy's NanoGPT and built from scratch in PyTorch—including a from-scratch Byte-Level BPE tokenizer) that transforms informal, unstructured software bug descriptions into standardized 7-field software bug reports.

## Problem Statement

Developers and QA testers frequently report bugs in casual, inconsistent prose:

> *"Hey, I ran into a bug on Firefox 73.0 on Linux. When I type something in the URL bar, no suggestions or search engines pop down at all. I expected suggestions related to my typed query to show up."*

BugNarrator maps that informal description to a canonical 7-field report (`Title`, `Description`, `Steps to Reproduce`, `Expected Result`, `Actual Result`, `Environment`, `Severity`) while defaulting `Severity` to `Needs Review` and `Environment` to `Not specified` when omitted from the input to discourage hallucination.

## Final Model Architecture (v2.1 — Regularized Weight-Tied BPE GPT)

```text
Input Token IDs (<BUG>\n{raw_bug}\n\n<REPORT>\n...)
        │
        ▼
Token Embedding (2048 × 256) + Positional Embedding (512 × 256) + Dropout (0.25)
        │
        ▼
6 × Pre-LayerNorm Transformer Blocks
   ├── LayerNorm -> Masked Multi-Head Self-Attention (8 heads, fused causal SDPA) -> Residual
   └── LayerNorm -> Feed-Forward Network (256 -> 1024 GELU -> 256)                -> Residual
        │
        ▼
Final LayerNorm -> Weight-Tied Linear LM Head (256 -> 2048) -> Next-Token Logits
```

- **Parameters:** `5,389,824` (~5.39M trainable parameters with GPT-2 weight tying, checkpoint size `20.6 MB`)
- **Tokenizer:** From-scratch Byte-Level BPE (`model/bpe_tokenizer.py`, Karpathy `minbpe`-style, zero external tokenizer dependencies) fitted exclusively on `dataset/train.csv` (`vocab_size = 2,048` = 5 special tokens + 256 UTF-8 bytes + 1,787 learned merges)
- **Loss Function:** Report-only cross-entropy loss (`ignore_index = -100` on `<BUG>` prompt and `<PAD>` tokens) with `label_smoothing = 0.05` during training and pure cross-entropy for validation/test evaluation
- **Decoding Safeguards:** Greedy or Temperature/Top-K sampling with frequency-scaled repetition penalty (`1.15`, whitespace-exempt), consecutive-token guard, and no-repeat 4-gram blocking

## Dataset

Built from real-world open-source bug reports in **[av9ash/gitbugs](https://github.com/av9ash/gitbugs)** (CC BY 4.0) covering **VS Code** (`ms_vscode_bugs`) and **Firefox** (`firefox`):

| Split | Rows | VS Code | Firefox |
| --- | ---: | ---: | ---: |
| **Train (80%)** | 2,822 | 1,600 | 1,222 |
| **Validation (10%)** | 352 | 200 | 152 |
| **Test (10%)** | 354 | 200 | 154 |
| **Total Cleaned** | **3,528** | **2,000** | **1,528** |

- Stratified split by project with zero ID leakage across splits.
- With Byte-Level BPE (`3.56×` compression over char-level), full sequences have median `218` tokens and max `467` tokens (`0` truncated rows at `block_size = 512`).
- ~20% of examples intentionally omit environment metadata in both input and target (`Environment: Not specified`) to teach anti-hallucination behavior.

### Dataset Citation
```bibtex
@article{patil2025gitbugs,
  title={GitBugs: Bug Reports for Duplicate Detection, Retrieval Augmented Generation, Triage, and More},
  author={Patil, Avinash},
  journal={arXiv preprint arXiv:2504.09651},
  year={2025}
}
```

## Model Evolution & Engineering Iterations

Rather than stopping at the first working model, BugNarrator was iterated through four concrete engineering stages—each driven by a specific failure mode observed in validation or live testing:

### 1. v1 — Character-Level GPT Baseline (`vocab=145`, `block_size=1024`, `5.07M` params)
- **What we built:** A pure character-level NanoGPT with fused causal scaled dot-product attention (`F.scaled_dot_product_attention`) and non-persistent causal masks (shrinking checkpoints from ~221 MB down to ~19 MB). Trained 20 epochs on Colab T4 (`17.2 min`).
- **What we observed:** Train (`1.0171`), validation (`1.0307`), and test (`1.0159`) loss converged without overfitting, and early headings appeared reliably (`Title:` 99.7%, `Description:` 96.6%, `Steps:` 91.8%). However, character-level reports were ~800–925 tokens long—causing frequent truncation before `Environment:` (10.7%) and `Severity:` (6.8%), yielding only **6.2% full 7-field validity** and **0.2391 ROUGE-L**.

### 2. v2 — From-Scratch Byte-Level BPE Upgrade (`vocab=2048`, `block_size=512`, `5.92M` params)
- **Change made:** Built a custom Byte-Level BPE tokenizer (`model/bpe_tokenizer.py`) trained strictly on `dataset/train.csv`, compressing sequences **`3.56×`** (median `218` tokens, max report `277` tokens) and cutting `block_size` in half to `512`.
- **Impact:** Colab T4 training sped up **2.6×** (`6.7 min`), **7-field format validity jumped from `6.2% → 92.4%`**, and **ROUGE-L rose `+72%` (`0.2391 → 0.4124`)**.
- **New bottleneck observed:** With `5.92M` parameters and light regularization (`dropout=0.1`, `weight_decay=0.01`), `val_loss` hit its floor at Epoch 17 (`2.8284`) and rose to `2.9433` by Epoch 30 while `train_loss` fell to `1.1344`—classic overfitting.

### 3. v2.1 — Weight Tying, Regularization & Early Stopping (`5.39M` params)
- **Change made:** Applied GPT-2 weight tying (`lm_head.weight = token_embedding_table.weight`, removing 526K redundant parameters), increased `dropout` to `0.25` and `weight_decay` to `0.1`, added `label_smoothing = 0.05`, and enabled early stopping (`patience = 5`).
- **Impact:** Overfitting disappeared—`val_loss` descended smoothly to **`2.5739`** at Epoch 33, matching held-out **`test_loss = 2.5759`** almost identically. **7-field format validity climbed to `98.3%`** (`348/354` test bugs) and **ROUGE-L reached `0.4638`** (nearly `2×` v1).

### 4. Production Decoding Fix — Eliminating Degenerate Loops
- **What we observed:** During live Streamlit testing on numeric version strings (e.g., `Firefox 73.0`), a flat set-based repetition penalty allowed greedy argmax to loop indefinitely on a single digit (`333333...`).
- **Change made:** Upgraded `inference/generate.py` with a **frequency-scaled repetition penalty** (exempting structural newlines/spaces), a consecutive-token cap (blocking 3 identical tokens in a row), and **no-repeat 4-gram blocking**—eliminating repetition loops across all presets without retraining.

### Progression Summary (354 Held-Out Test Bugs)

| Metric | v1 Char-Level | v2 BPE | **v2.1 Regularized BPE** |
| --- | ---: | ---: | ---: |
| **Parameters** | 5.07M | 5.92M | **5.39M** *(weight-tied)* |
| **Best Epoch / Convergence** | 20 | 17 *(overfit after)* | **33** *(smooth fit)* |
| **Train / Val Loss** | `1.02` / `1.03` *(char)* | `1.79` / `2.83` *(BPE)* | **`2.22` / `2.57`** *(BPE)* |
| **Held-Out Test Loss** | `1.0159` *(char)* | `2.8174` *(BPE)* | **`2.5759`** *(BPE)* |
| **Average ROUGE-L (F1)** | `0.2391` | `0.4124` | **`0.4638`** |
| **7-Field Format Validity** | `6.2%` | `92.4%` | **`98.3%`** *(348 / 354)* |
| **Environment Hallucination Rate** | `1.4%` | `5.6%` | **`5.6%`** |

### Final Per-Field Presence (v2.1 across 354 Test Bugs)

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

### Sample Test Prediction (v2.1 — `vscode_90456`, ROUGE-L `0.6715`)

**Input:**
> *"Seeing an issue here. Open Editors: "Close All Editors" does not close all editors. When I open editors as shown in the screenshot; then Quit; then Start again, open Editors: "Close All Editors" does not close all editors. Tested on VS Code."*

**Model Output:**
```text
Title: Editors: "Close all editors: Editors "Closes" does not close
Description: Editors: Editors: "Close: Editors" does not shown
Steps to Reproduce:
1. Open a "Close all editors"
2. Open some editors: "Close
3. Click on the editor: "Closes"
4. = 🐛 the editor does not close all editors
Expected Result: Not specified
Actual Result: Editors: Editors: "Closes: Editors: Editor" does not close
Environment: VS Code
Severity: Needs Review
```

## Repository Structure

```text
BugNarrator/
├── docs/
│   └── spec.md                  # Input-output specification & 7-field rules
├── dataset/
│   ├── build_dataset.py         # Extracts real structured pairs from av9ash/gitbugs
│   ├── clean_and_split.py       # Cleans, scrubs PII, validates, splits 80/10/10
│   ├── raw_data.csv
│   ├── cleaned_data.csv
│   ├── train.csv
│   ├── val.csv
│   └── test.csv
├── model/
│   ├── tokenizer.py             # v1 Character-level tokenizer + unified loader
│   ├── vocab.json               # v1 Saved char vocabulary (145 tokens)
│   ├── bpe_tokenizer.py         # v2 From-scratch Byte-Level BPE tokenizer
│   ├── bpe_tokenizer.json       # v2 Saved BPE merges (2,048 tokens)
│   ├── dataset.py               # PyTorch Dataset & DataLoader with loss masking
│   ├── attention.py             # Single-head & fused multi-head causal attention
│   ├── transformer.py           # FeedForward & Pre-LN Transformer block
│   └── gpt.py                   # Weight-tied BugNarratorGPT architecture
├── training/
│   ├── train.py                 # AdamW, cosine LR, label smoothing, early stopping
│   └── evaluate.py              # Test loss, ROUGE-L, format & hallucination metrics
├── inference/
│   └── generate.py              # Autoregressive decoding with repetition & n-gram guards
├── app/
│   └── streamlit_app.py         # Interactive Streamlit web interface
├── notebooks/
│   └── train_colab.ipynb        # Google Colab T4 GPU training & evaluation notebook
├── checkpoints/
│   ├── model.pth                # Trained v2.1 weights (20.6 MB)
│   ├── training_history.json    # Epoch-by-epoch loss history
│   ├── loss_curve.png           # Train vs. validation loss plot
│   └── eval_results.json        # Full 354-row test evaluation metrics
├── requirements.txt
└── README.md
```

## Quickstart

```bash
# 1. Activate virtual environment
source venv/bin/activate

# 2. Train BPE v2.1 locally (auto-uses MPS on Apple Silicon or CUDA if available)
PYTHONPATH=. python training/train.py --tokenizer bpe --epochs 35 --batch-size 16 --block-size 512 --dropout 0.25 --weight-decay 0.1 --label-smoothing 0.05 --patience 5 --lr 3e-4

# 3. Evaluate on all 354 held-out test bugs
PYTHONPATH=. python training/evaluate.py --num-samples 0 --max-new-tokens 300 --repetition-penalty 1.15 --greedy

# 4. Generate a bug report from CLI
PYTHONPATH=. python inference/generate.py --greedy --bug "Login page freezes on Chrome after wrong password."

# 5. Launch Streamlit web UI
streamlit run app/streamlit_app.py
```

## Limitations & Future Directions

- **Small-corpus factual fidelity:** Trained purely from scratch on `2,822` real bug pairs (~5.39M params) with no pretraining, the model nails the 7-field structure (`98.3%`) and domain vocabulary, though phrasing can still paraphrase loosely on unseen identifiers. Scaling to 15K–30K pairs across additional `GitBugs` projects (Hadoop, Spark, Cassandra) or initializing from a small pretrained decoder would improve exact span copying.
- **Cross-domain generalization:** Current training data focuses on VS Code and Firefox; adding mobile, backend API, and e-commerce bug corpora would broaden real-world coverage.
