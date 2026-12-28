"""Character-level tokenizer with special control tokens for BugNarrator.

Special tokens:
    <PAD>    (0): Right-padding token for variable-length batches.
    <UNK>    (1): Fallback token for unseen characters at validation/inference time.
    <BUG>    (2): Marks the start of the informal bug description.
    <REPORT> (3): Marks the boundary where structured report generation begins.
    <EOS>    (4): Marks the end of the structured bug report.
"""

import json
from pathlib import Path

import pandas as pd

SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BUG>", "<REPORT>", "<EOS>"]
BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_CSV = BASE_DIR / "dataset" / "train.csv"
DEFAULT_VOCAB_PATH = Path(__file__).resolve().parent / "vocab.json"


class CharTokenizer:
    def __init__(self, stoi: dict[str, int]):
        self.stoi = dict(stoi)
        self.itos = {i: ch for ch, i in self.stoi.items()}
        self.pad_id = self.stoi["<PAD>"]
        self.unk_id = self.stoi["<UNK>"]
        self.bug_id = self.stoi["<BUG>"]
        self.report_id = self.stoi["<REPORT>"]
        self.eos_id = self.stoi["<EOS>"]
        self.special_ids = {
            self.pad_id,
            self.unk_id,
            self.bug_id,
            self.report_id,
            self.eos_id,
        }

    @property
    def vocab_size(self) -> int:
        return len(self.stoi)

    @classmethod
    def fit_from_csv(cls, csv_path: Path = DEFAULT_TRAIN_CSV) -> "CharTokenizer":
        df = pd.read_csv(csv_path)
        chars = set()
        for col in ("raw_bug", "structured_report"):
            for text in df[col].dropna().astype(str):
                chars.update(text)

        sorted_chars = sorted(chars)
        stoi = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        offset = len(SPECIAL_TOKENS)
        for i, ch in enumerate(sorted_chars):
            if ch not in stoi:
                stoi[ch] = offset + i
        return cls(stoi)

    def encode_text(self, text: str) -> list[int]:
        return [self.stoi.get(ch, self.unk_id) for ch in text]

    def encode_prompt(self, raw_bug: str) -> list[int]:
        """Encode inference prompt: <BUG>\n{raw_bug}\n\n<REPORT>\n"""
        return (
            [self.bug_id]
            + self.encode_text(f"\n{raw_bug.strip()}\n\n")
            + [self.report_id]
            + self.encode_text("\n")
        )

    def encode_pair(self, raw_bug: str, structured_report: str) -> tuple[list[int], int]:
        """Encode a full training pair and return (token_ids, report_start_index).

        report_start_index is the index of the first target token belonging to
        the structured report (immediately after '<REPORT>\\n').
        """
        prompt_ids = self.encode_prompt(raw_bug)
        report_ids = self.encode_text(structured_report.strip()) + [self.eos_id]
        return prompt_ids + report_ids, len(prompt_ids)

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        out = []
        for idx in ids:
            if skip_special and idx in self.special_ids:
                continue
            out.append(self.itos.get(int(idx), "<UNK>"))
        return "".join(out)

    def save(self, path: Path = DEFAULT_VOCAB_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"stoi": self.stoi}, f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: Path = DEFAULT_VOCAB_PATH) -> "CharTokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["stoi"])


def main():
    tok = CharTokenizer.fit_from_csv(DEFAULT_TRAIN_CSV)
    tok.save(DEFAULT_VOCAB_PATH)
    print(f"Fitted tokenizer on {DEFAULT_TRAIN_CSV.name} -> saved {DEFAULT_VOCAB_PATH.name}")
    print(f"Vocabulary size: {tok.vocab_size} (including {len(SPECIAL_TOKENS)} special tokens)")
    print("Special token IDs:", {t: tok.stoi[t] for t in SPECIAL_TOKENS})

    # Round-trip verification
    sample_bug = "Login button freezes on Chrome when password is wrong."
    sample_report = "Title: Login freeze\nSeverity: Needs Review"
    ids, report_start = tok.encode_pair(sample_bug, sample_report)
    decoded_full = tok.decode(ids, skip_special=False)
    decoded_report = tok.decode(ids[report_start:], skip_special=True)
    assert decoded_report == sample_report, f"Mismatch: {decoded_report!r} != {sample_report!r}"
    print(f"Round-trip check PASSED! Sequence length={len(ids)}, report_start_idx={report_start}")
    print(f"Decoded preview:\n{decoded_full}")


def load_tokenizer(tokenizer_type: str = "bpe"):
    """Load either the v2 Byte-Level BPE tokenizer ('bpe') or v1 CharTokenizer ('char')."""
    if tokenizer_type == "bpe":
        from model.bpe_tokenizer import BPETokenizer, DEFAULT_BPE_PATH
        return BPETokenizer.load(DEFAULT_BPE_PATH)
    if tokenizer_type == "char":
        return CharTokenizer.load(DEFAULT_VOCAB_PATH)
    raise ValueError(f"Unknown tokenizer_type: {tokenizer_type!r}. Expected 'bpe' or 'char'.")


if __name__ == "__main__":
    main()
