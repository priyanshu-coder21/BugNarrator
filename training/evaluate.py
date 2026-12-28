"""Evaluation suite for BugNarratorGPT on the held-out test set.

Computes:
- Test cross-entropy loss (report tokens only)
- ROUGE-L F1 score against reference structured reports
- 7-field format validity rate (all canonical headings present in order & non-empty)
- Per-field heading presence rate
- Unsupported-environment (hallucination) rate
Saves full metrics and sample predictions to checkpoints/eval_results.json.
"""

import argparse
import json
import re
from pathlib import Path

import pandas as pd
from rouge_score import rouge_scorer

from inference.generate import BugNarratorGenerator, DEFAULT_CHECKPOINT
from model.dataset import create_dataloaders
from training.train import evaluate_loss

BASE_DIR = Path(__file__).resolve().parent.parent
TEST_CSV = BASE_DIR / "dataset" / "test.csv"
EVAL_OUT = BASE_DIR / "checkpoints" / "eval_results.json"

REQUIRED_HEADERS = [
    "Title:",
    "Description:",
    "Steps to Reproduce:",
    "Expected Result:",
    "Actual Result:",
    "Environment:",
    "Severity:",
]


def parse_fields(report: str) -> dict[str, str]:
    found = {}
    positions = []
    for h in REQUIRED_HEADERS:
        idx = report.find(h)
        if idx != -1:
            positions.append((idx, h))
    positions.sort(key=lambda x: x[0])
    for i, (start_idx, h) in enumerate(positions):
        val_start = start_idx + len(h)
        val_end = positions[i + 1][0] if i + 1 < len(positions) else len(report)
        found[h] = report[val_start:val_end].strip()
    return found


def check_format_validity(report: str) -> bool:
    positions = [report.find(h) for h in REQUIRED_HEADERS]
    if any(p == -1 for p in positions) or positions != sorted(positions):
        return False
    fields = parse_fields(report)
    return all(bool(fields.get(h, "").strip()) for h in REQUIRED_HEADERS)


def check_env_hallucination(raw_bug: str, report: str) -> bool:
    """Return True if generated Environment introduces tokens absent from raw_bug."""
    fields = parse_fields(report)
    env_val = fields.get("Environment:", "").strip()
    if not env_val or env_val.lower() == "not specified":
        return False
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", env_val) if len(t) >= 3]
    if not tokens:
        return False
    raw_lower = raw_bug.lower()
    return not any(t in raw_lower for t in tokens)


def main():
    p = argparse.ArgumentParser(description="Evaluate BugNarratorGPT on test.csv")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--num-samples", type=int, default=0, help="Number of test rows to decode (0 = all)")
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--repetition-penalty", type=float, default=1.15)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    args = p.parse_args()

    gen = BugNarratorGenerator(checkpoint_path=args.checkpoint, device=args.device)
    _, _, test_loader = create_dataloaders(
        gen.tokenizer, batch_size=8, block_size=gen.model.config.block_size
    )

    test_loss = evaluate_loss(gen.model, test_loader, gen.device, max_batches=None if args.num_samples <= 0 else 10)
    print(f"Tokenizer: {gen.tokenizer_type.upper()} (vocab={gen.tokenizer.vocab_size}) | Test loss: {test_loss:.4f}")

    df_test = pd.read_csv(TEST_CSV)
    eval_df = df_test if args.num_samples <= 0 else df_test.head(args.num_samples)

    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    rouge_scores = []
    valid_count = 0
    hallucination_count = 0
    field_hits = {h: 0 for h in REQUIRED_HEADERS}
    samples_out = []

    for i, (_, row) in enumerate(eval_df.iterrows(), start=1):
        raw_bug = str(row["raw_bug"])
        ref_report = str(row["structured_report"])
        pred_report = gen.generate(
            raw_bug,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_k=args.top_k,
            greedy=args.greedy,
            repetition_penalty=args.repetition_penalty,
        )

        r_l = scorer.score(ref_report, pred_report)["rougeL"].fmeasure
        rouge_scores.append(r_l)

        is_valid = check_format_validity(pred_report)
        if is_valid:
            valid_count += 1

        is_hallucinated = check_env_hallucination(raw_bug, pred_report)
        if is_hallucinated:
            hallucination_count += 1

        parsed = parse_fields(pred_report)
        for h in REQUIRED_HEADERS:
            if parsed.get(h, "").strip():
                field_hits[h] += 1

        if i <= 5:
            samples_out.append(
                {
                    "id": str(row["id"]),
                    "raw_bug": raw_bug,
                    "reference": ref_report,
                    "prediction": pred_report,
                    "rougeL": round(r_l, 4),
                    "format_valid": is_valid,
                    "env_hallucination": is_hallucinated,
                }
            )

    n = len(eval_df)
    results = {
        "checkpoint": str(args.checkpoint),
        "tokenizer_type": gen.tokenizer_type,
        "checkpoint_meta": gen.checkpoint_meta,
        "decoding": {
            "greedy": args.greedy,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "max_new_tokens": args.max_new_tokens,
        },
        "num_decoded_samples": n,
        "test_loss": round(test_loss, 4),
        "avg_rougeL": round(sum(rouge_scores) / max(1, n), 4),
        "format_validity_rate": round(valid_count / max(1, n), 4),
        "env_hallucination_rate": round(hallucination_count / max(1, n), 4),
        "field_presence_rate": {h: round(field_hits[h] / max(1, n), 4) for h in REQUIRED_HEADERS},
        "sample_predictions": samples_out,
    }

    EVAL_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(EVAL_OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("\n=== Evaluation Summary ===")
    print(f"Samples evaluated        : {n}")
    print(f"Test Loss                : {results['test_loss']:.4f}")
    print(f"Average ROUGE-L          : {results['avg_rougeL']:.4f}")
    print(f"7-Field Format Validity  : {results['format_validity_rate'] * 100:.1f}%")
    print(f"Env Hallucination Rate   : {results['env_hallucination_rate'] * 100:.1f}%")
    print(f"Saved evaluation results -> {EVAL_OUT}")


if __name__ == "__main__":
    main()
