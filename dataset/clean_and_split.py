"""Clean, validate, scrub PII, and split raw_data.csv into train/val/test (80/10/10)."""

import re
import unicodedata
from pathlib import Path

import pandas as pd

SEED = 42
BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "raw_data.csv"
CLEANED_CSV = BASE_DIR / "cleaned_data.csv"
TRAIN_CSV = BASE_DIR / "train.csv"
VAL_CSV = BASE_DIR / "val.csv"
TEST_CSV = BASE_DIR / "test.csv"

REQUIRED_HEADERS = [
    "Title:",
    "Description:",
    "Steps to Reproduce:",
    "Expected Result:",
    "Actual Result:",
    "Environment:",
    "Severity:",
]

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
TOKEN_RE = re.compile(r"\b(?:ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z\-_]{20,})\b")
PASSWORD_RE = re.compile(r"(password\s*[:=]\s*)\S+", re.IGNORECASE)


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = IP_RE.sub("[REDACTED_IP]", text)
    text = TOKEN_RE.sub("[REDACTED_TOKEN]", text)
    text = PASSWORD_RE.sub(r"\1[REDACTED]", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.split("\n")]
    return "\n".join(ln for ln in lines if ln).strip()


def validate_report(raw_bug: str, report: str) -> bool:
    # 1. All 7 headings present in exact order
    positions = []
    for h in REQUIRED_HEADERS:
        idx = report.find(h)
        if idx == -1:
            return False
        positions.append(idx)
    if positions != sorted(positions):
        return False

    # 2. Check no empty field values
    for i, h in enumerate(REQUIRED_HEADERS):
        start = positions[i] + len(h)
        end = positions[i + 1] if i + 1 < len(REQUIRED_HEADERS) else len(report)
        val = report[start:end].strip()
        if not val:
            return False

    # 3. Anti-hallucination check: Environment must appear in raw_bug unless "Not specified"
    env_start = positions[5] + len("Environment:")
    env_end = positions[6]
    env_val = report[env_start:env_end].strip()
    if env_val != "Not specified":
        # At least one meaningful token from Environment must exist in raw_bug
        tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", env_val) if len(t) >= 3]
        raw_lower = raw_bug.lower()
        if tokens and not any(t in raw_lower for t in tokens):
            return False

    return True


def main():
    df = pd.read_csv(RAW_CSV)
    initial_count = len(df)
    print(f"Loaded {initial_count} rows from {RAW_CSV.name}")

    # Drop nulls / empties
    df = df.dropna(subset=["raw_bug", "structured_report"]).copy()
    df["raw_bug"] = df["raw_bug"].map(normalize_text)
    df["structured_report"] = df["structured_report"].map(normalize_text)
    df = df[(df["raw_bug"].str.len() >= 25) & (df["structured_report"].str.len() >= 80)]

    # Deduplicate on normalized lowercase raw_bug and structured_report
    df["_norm_bug"] = df["raw_bug"].str.lower().str.replace(r"[^a-z0-9]+", " ", regex=True).str.strip()
    before_dedup = len(df)
    df = df.drop_duplicates(subset=["_norm_bug"]).drop(columns=["_norm_bug"])
    print(f"Removed {before_dedup - len(df)} duplicate raw_bug entries.")

    # Validate 7-field template and anti-hallucination consistency
    valid_mask = [validate_report(b, r) for b, r in zip(df["raw_bug"], df["structured_report"])]
    invalid_count = len(df) - sum(valid_mask)
    df = df[valid_mask].reset_index(drop=True)
    print(f"Removed {invalid_count} invalid/inconsistent rows. Final cleaned count: {len(df)}")

    df.to_csv(CLEANED_CSV, index=False)

    # Stratified 80 / 10 / 10 split by source_project
    train_parts, val_parts, test_parts = [], [], []
    for proj, grp in df.groupby("source_project"):
        grp = grp.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
        n = len(grp)
        n_train = int(n * 0.80)
        n_val = int(n * 0.10)
        train_parts.append(grp.iloc[:n_train])
        val_parts.append(grp.iloc[n_train : n_train + n_val])
        test_parts.append(grp.iloc[n_train + n_val :])

    train_df = pd.concat(train_parts, ignore_index=True).sample(frac=1.0, random_state=SEED)
    val_df = pd.concat(val_parts, ignore_index=True).sample(frac=1.0, random_state=SEED)
    test_df = pd.concat(test_parts, ignore_index=True).sample(frac=1.0, random_state=SEED)

    # Verify zero leakage
    assert set(train_df["id"]).isdisjoint(set(val_df["id"]))
    assert set(train_df["id"]).isdisjoint(set(test_df["id"]))
    assert set(val_df["id"]).isdisjoint(set(test_df["id"]))

    train_df.to_csv(TRAIN_CSV, index=False)
    val_df.to_csv(VAL_CSV, index=False)
    test_df.to_csv(TEST_CSV, index=False)

    print("\n=== Split Summary ===")
    print(f"Cleaned total : {len(df)}")
    print(f"Train (80%)   : {len(train_df)}  {train_df['source_project'].value_counts().to_dict()}")
    print(f"Val   (10%)   : {len(val_df)}   {val_df['source_project'].value_counts().to_dict()}")
    print(f"Test  (10%)   : {len(test_df)}   {test_df['source_project'].value_counts().to_dict()}")

    seq_lens = (df["raw_bug"].str.len() + df["structured_report"].str.len() + 25)
    print(f"\nSequence char length -> min: {seq_lens.min()}, median: {int(seq_lens.median())}, p95: {int(seq_lens.quantile(0.95))}, max: {seq_lens.max()}")
    print("\n=== Sample Cleaned Pair ===")
    sample = train_df.iloc[0]
    print(f"ID: {sample['id']} ({sample['source_project']})")
    print(f"RAW BUG:\n{sample['raw_bug']}\n")
    print(f"STRUCTURED REPORT:\n{sample['structured_report']}")


if __name__ == "__main__":
    main()
