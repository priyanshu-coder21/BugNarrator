# BugNarrator — Custom GPT-Based Software Bug Report Generator

**Live Demo:** [bugnarrator.streamlit.app](https://bugnarrator.streamlit.app)

BugNarrator is a decoder-only Transformer (modeled after Karpathy's NanoGPT and built from scratch in PyTorch) that transforms informal, unstructured software bug descriptions into standardized 7-field software bug reports.

## Problem Statement

Developers and QA testers frequently report bugs in casual, inconsistent prose:

> *"Hey, I ran into a bug on Firefox 73.0 on Linux. When I type something in the URL bar, no suggestions or search engines pop down at all. I expected suggestions related to my typed query to show up."*

BugNarrator maps that informal description to a canonical 7-field report (`Title`, `Description`, `Steps to Reproduce`, `Expected Result`, `Actual Result`, `Environment`, `Severity`) while defaulting `Severity` to `Needs Review` and `Environment` to `Not specified` when omitted from the input to discourage hallucination.

## Model Architecture

```text
Input Token IDs (<BUG>\n{raw_bug}\n\n<REPORT>\n...)
        │
        ▼
Token Embedding (145 × 256) + Positional Embedding (1024 × 256) + Dropout (0.1)
        │
        ▼
6 × Pre-LayerNorm Transformer Blocks
   ├── LayerNorm -> Masked Multi-Head Self-Attention (8 heads, fused causal SDPA) -> Residual
   └── LayerNorm -> Feed-Forward Network (256 -> 1024 GELU -> 256)                -> Residual
        │
        ▼
Final LayerNorm -> Linear LM Head (256 -> 145) -> Next-Token Logits
```

- **Parameters:** `5,070,993` (~5.07M trainable parameters, checkpoint size `19.4 MB`)
- **Tokenizer:** Character-level tokenizer fitted exclusively on `dataset/train.csv` (`vocab_size = 145`, including `<PAD>`, `<UNK>`, `<BUG>`, `<REPORT>`, `<EOS>`)
- **Loss Function:** Report-only cross-entropy loss (`ignore_index = -100` on all `<BUG>` prompt and `<PAD>` tokens)

## Dataset

Built from real-world open-source bug reports in **[av9ash/gitbugs](https://github.com/av9ash/gitbugs)** (CC BY 4.0) covering **VS Code** (`ms_vscode_bugs`) and **Firefox** (`firefox`):

| Split | Rows | VS Code | Firefox |
| --- | ---: | ---: | ---: |
| **Train (80%)** | 2,822 | 1,600 | 1,222 |
| **Validation (10%)** | 352 | 200 | 152 |
| **Test (10%)** | 354 | 200 | 154 |
| **Total Cleaned** | **3,528** | **2,000** | **1,528** |

- Stratified split by project with zero ID leakage across splits.
- Maximum full-sequence length: **925 characters** (`0` truncated rows at `block_size = 1024`).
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

## Training & Evaluation Results

Trained for **20 epochs** on a **Google Colab T4 GPU** (`batch_size = 16`, `lr = 3e-4` with linear warmup + cosine decay, `AdamW`, gradient clipping `1.0`, total time `17.2 min`) and evaluated across all **354 held-out test examples** using greedy decoding (`max_new_tokens = 350`):

| Metric | Value |
| --- | ---: |
| **Epoch 1 Train / Val Loss** | `3.3661` / `2.6058` |
| **Best Train Loss (Epoch 20)** | `1.0171` |
| **Best Validation Loss (Epoch 20)** | `1.0307` |
| **Held-Out Test Loss (354 rows)** | `1.0159` |
| **Average ROUGE-L (F1)** | `0.2391` |
| **Environment Hallucination Rate** | `1.4%` |
| **Full 7-Field Format Validity (`max_new_tokens=350`)** | `6.2%` |

### Per-Field Generation Presence (354 Test Examples)

| Field | Presence Rate |
| --- | ---: |
| `Title:` | **99.7%** |
| `Description:` | **96.6%** |
| `Steps to Reproduce:` | **91.8%** |
| `Expected Result:` | **54.5%** |
| `Actual Result:` | **30.2%** |
| `Environment:` | **10.7%** |
| `Severity:` | **6.8%** |

![Training and Validation Loss Curve](checkpoints/loss_curve.png)

### Sample Test Prediction (`firefox_1661656`, ROUGE-L `0.3529`)

**Input:**
> *"Hey, I ran into a bug: If you clicked on link to pdf in webmail, this happens: mail page went blank then returned to mail. Instead, it should be: pdf should have downloaded NOTE I could dowload the files from other browsers Edge & Chrome. This happens on Firefox 80.0 on Windows 10."*

**Model Output:**
```text
Title: Firefox lang in when addownload in the page
Description: Firefox does not shown appear in the page in download all open a file with the page
Steps to Reproduce:
1. Open a the page
Expected Result: It should be the shower be and a file the page
Actual Result: The page the page in the page
Environment: Firefox 10.0 on Windows 10
Severity: Need
```

### Error Analysis
1. **No overfitting:** Train (`1.0171`), validation (`1.0307`), and test (`1.0159`) cross-entropy losses track tightly together across all 20 epochs.
2. **Length truncation at 350 characters:** Notice `Title:` (99.7%), `Description:` (96.6%), and `Steps to Reproduce:` (91.8%) appear almost every time, while later fields (`Environment:`, `Severity:`) drop off because character-level reports often exceed `max_new_tokens = 350` (cutting off mid-word, e.g., `Severity: Need`). Increasing `max_new_tokens` to `550–600` avoids premature cutoffs.
3. **Character-level copying bottleneck:** While the 5.07M char-level GPT learns the exact 7-field template structure and domain context (`Firefox`, `Windows 10`, `Settings`, `download`), copying exact multi-character identifiers over 400+ character spans is difficult at the character level. Upgrading to **BPE subword tokenization** (reducing sequence length ~3–4×) is the highest-impact next improvement.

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
│   ├── tokenizer.py             # Character-level tokenizer + special tokens
│   ├── vocab.json               # Saved vocabulary (145 tokens)
│   ├── dataset.py               # PyTorch Dataset & DataLoader with loss masking
│   ├── attention.py             # Single-head & fused multi-head causal attention
│   ├── transformer.py           # FeedForward & Pre-LN Transformer block
│   └── gpt.py                   # Complete BugNarratorGPT architecture
├── training/
│   ├── train.py                 # AdamW, cosine LR, validation, checkpointing
│   └── evaluate.py              # Test loss, ROUGE-L, format & hallucination metrics
├── inference/
│   └── generate.py              # Autoregressive greedy & Top-K generation
├── app/
│   └── streamlit_app.py         # Interactive Streamlit web interface
├── notebooks/
│   └── train_colab.ipynb        # Google Colab T4 GPU full-training notebook
├── checkpoints/
│   ├── model.pth                # Trained 20-epoch weights (19.4 MB)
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

# 2. Train locally (auto-uses MPS on Apple Silicon or CUDA if available)
PYTHONPATH=. python training/train.py --epochs 20 --batch-size 16 --lr 3e-4

# 3. Evaluate on held-out test set
PYTHONPATH=. python training/evaluate.py --num-samples 0 --max-new-tokens 550 --greedy

# 4. Generate a bug report from CLI
PYTHONPATH=. python inference/generate.py --greedy --max-new-tokens 550 --bug "Login page freezes on Chrome after wrong password."

# 5. Launch Streamlit web UI
streamlit run app/streamlit_app.py
```

## Limitations & Future Improvements

- **BPE Subword Tokenization:** Replacing character-level tokenization with a BPE tokenizer (vocab ~2,000–4,000) will shorten sequence length by ~3–4× and substantially improve factual copying accuracy and ROUGE-L.
- **Longer Decoding Budget:** Use `max_new_tokens >= 550` during inference/evaluation so character-level reports are not truncated before `Environment` and `Severity`.
- **Broader Domain Coverage:** Expand beyond VS Code and Firefox to additional `GitBugs` projects (e.g., Hadoop, Spark, Cassandra) and web-app bug categories.
