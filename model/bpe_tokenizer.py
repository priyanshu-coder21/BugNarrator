"""From-scratch Byte-Level BPE Tokenizer (Karpathy minbpe-style) for BugNarrator v2.

Zero external tokenizer dependencies (uses only Python stdlib + `regex`).
- Base vocabulary: 5 special control tokens + 256 raw UTF-8 bytes = 261 tokens.
- Learned merges: trained strictly on dataset/train.csv up to vocab_size (default 2048).
- Drop-in compatible interface with CharTokenizer:
  `encode_text`, `encode_prompt`, `encode_pair`, `decode`, `save`, `load`.
"""

import json
from collections import Counter
from pathlib import Path

import pandas as pd
import regex as re

SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<BUG>", "<REPORT>", "<EOS>"]
# GPT-2 / GPT-4 style pre-tokenization regex (keeps punctuation & newlines clean)
GPT2_SPLIT_PATTERN = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_TRAIN_CSV = BASE_DIR / "dataset" / "train.csv"
DEFAULT_BPE_PATH = Path(__file__).resolve().parent / "bpe_tokenizer.json"


def _merge_word(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out = []
    i = 0
    n = len(ids)
    a, b = pair
    while i < n:
        if i + 1 < n and ids[i] == a and ids[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPETokenizer:
    def __init__(self, merges: list[tuple[int, int, int]]):
        self.special_to_id = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
        self.id_to_special = {idx: tok for tok, idx in self.special_to_id.items()}

        self.pad_id = self.special_to_id["<PAD>"]
        self.unk_id = self.special_to_id["<UNK>"]
        self.bug_id = self.special_to_id["<BUG>"]
        self.report_id = self.special_to_id["<REPORT>"]
        self.eos_id = self.special_to_id["<EOS>"]
        self.special_ids = set(self.special_to_id.values())

        self.byte_offset = len(SPECIAL_TOKENS)  # 5 -> byte b maps to id (5 + b)
        self.merges: list[tuple[int, int, int]] = [tuple(m) for m in merges]
        self.merge_ranks: dict[tuple[int, int], tuple[int, int]] = {
            (a, b): (rank, new_id) for rank, (a, b, new_id) in enumerate(self.merges)
        }

        # Build id -> raw bytes lookup for fast decoding
        self.vocab_bytes: dict[int, bytes] = {
            self.byte_offset + b: bytes([b]) for b in range(256)
        }
        for a, b, new_id in self.merges:
            self.vocab_bytes[new_id] = self.vocab_bytes[a] + self.vocab_bytes[b]

        self._compiled_pat = re.compile(GPT2_SPLIT_PATTERN)
        self._chunk_cache: dict[str, list[int]] = {}

    @property
    def vocab_size(self) -> int:
        return self.byte_offset + 256 + len(self.merges)

    @classmethod
    def train_from_csv(
        cls,
        csv_path: Path = DEFAULT_TRAIN_CSV,
        vocab_size: int = 2048,
        min_freq: int = 2,
    ) -> "BPETokenizer":
        byte_offset = len(SPECIAL_TOKENS)
        num_merges = vocab_size - (byte_offset + 256)
        assert num_merges > 0, f"vocab_size must be > {byte_offset + 256}"

        df = pd.read_csv(csv_path)
        pat = re.compile(GPT2_SPLIT_PATTERN)

        # Count unique pre-tokenized chunks so BPE merges operate on unique words (very fast)
        word_freqs: Counter[tuple[int, ...]] = Counter()
        for col in ("raw_bug", "structured_report"):
            for text in df[col].dropna().astype(str):
                for chunk in pat.findall(text):
                    ids = tuple(byte_offset + b for b in chunk.encode("utf-8"))
                    word_freqs[ids] += 1

        merges: list[tuple[int, int, int]] = []
        next_id = byte_offset + 256

        for step in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for word, freq in word_freqs.items():
                if len(word) < 2:
                    continue
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i + 1])] += freq

            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < min_freq:
                break

            merges.append((best_pair[0], best_pair[1], next_id))

            # Apply merge across unique words containing best_pair
            a, b = best_pair
            new_word_freqs: Counter[tuple[int, ...]] = Counter()
            for word, freq in word_freqs.items():
                if len(word) >= 2 and a in word and b in word:
                    merged = _merge_word(word, best_pair, next_id)
                    new_word_freqs[merged] += freq
                else:
                    new_word_freqs[word] += freq
            word_freqs = new_word_freqs
            next_id += 1

        return cls(merges=merges)

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached

        ids = [self.byte_offset + b for b in chunk.encode("utf-8")]
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            best_new_id = None
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                info = self.merge_ranks.get(pair)
                if info is not None:
                    rank, new_id = info
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_pair = pair
                        best_new_id = new_id
            if best_pair is None:
                break
            ids = list(_merge_word(tuple(ids), best_pair, best_new_id))

        self._chunk_cache[chunk] = ids
        return ids

    def encode_text(self, text: str) -> list[int]:
        out: list[int] = []
        for chunk in self._compiled_pat.findall(text):
            out.extend(self._encode_chunk(chunk))
        return out

    def encode_prompt(self, raw_bug: str) -> list[int]:
        return (
            [self.bug_id]
            + self.encode_text(f"\n{raw_bug.strip()}\n\n")
            + [self.report_id]
            + self.encode_text("\n")
        )

    def encode_pair(self, raw_bug: str, structured_report: str) -> tuple[list[int], int]:
        prompt_ids = self.encode_prompt(raw_bug)
        report_ids = self.encode_text(structured_report.strip()) + [self.eos_id]
        return prompt_ids + report_ids, len(prompt_ids)

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        parts: list[str] = []
        byte_buf = bytearray()

        def flush_bytes():
            if byte_buf:
                parts.append(byte_buf.decode("utf-8", errors="replace"))
                byte_buf.clear()

        for idx in ids:
            idx = int(idx)
            if idx in self.special_ids:
                if not skip_special:
                    flush_bytes()
                    parts.append(self.id_to_special[idx])
            else:
                b = self.vocab_bytes.get(idx)
                if b is not None:
                    byte_buf.extend(b)
        flush_bytes()
        return "".join(parts)

    def save(self, path: Path = DEFAULT_BPE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "type": "bpe",
                    "special_tokens": SPECIAL_TOKENS,
                    "vocab_size": self.vocab_size,
                    "merges": self.merges,
                },
                f,
                ensure_ascii=False,
            )

    @classmethod
    def load(cls, path: Path = DEFAULT_BPE_PATH) -> "BPETokenizer":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return cls(merges=data["merges"])


def main():
    import time

    t0 = time.time()
    tok = BPETokenizer.train_from_csv(DEFAULT_TRAIN_CSV, vocab_size=2048)
    tok.save(DEFAULT_BPE_PATH)
    elapsed = time.time() - t0
    print(f"Trained BPE tokenizer in {elapsed:.1f}s -> saved {DEFAULT_BPE_PATH.name}")
    print(f"Vocabulary size: {tok.vocab_size} (5 special + 256 bytes + {len(tok.merges)} merges)")

    # Verify lossless round-trip and measure compression across train.csv
    df = pd.read_csv(DEFAULT_TRAIN_CSV)
    char_lens, bpe_lens, report_bpe_lens = [], [], []
    for _, row in df.iterrows():
        raw_bug = str(row["raw_bug"])
        report = str(row["structured_report"])
        ids, report_start = tok.encode_pair(raw_bug, report)
        char_lens.append(len(raw_bug) + len(report) + 25)
        bpe_lens.append(len(ids))
        report_bpe_lens.append(len(ids) - report_start)

    # Exact lossless round-trip check on first 20 rows
    for i in range(20):
        row = df.iloc[i]
        ids, report_start = tok.encode_pair(str(row["raw_bug"]), str(row["structured_report"]))
        decoded_report = tok.decode(ids[report_start:], skip_special=True)
        assert decoded_report == str(row["structured_report"]).strip(), f"Round-trip failed on row {i}"

    avg_char = sum(char_lens) / len(char_lens)
    avg_bpe = sum(bpe_lens) / len(bpe_lens)
    print(f"Round-trip check PASSED on 20/20 training pairs!")
    print(f"Compression ratio : {avg_char / avg_bpe:.2f}x shorter than char-level")
    print(f"Full sequence BPE : min={min(bpe_lens)}, median={sorted(bpe_lens)[len(bpe_lens)//2]}, max={max(bpe_lens)}")
    print(f"Report-only BPE   : min={min(report_bpe_lens)}, median={sorted(report_bpe_lens)[len(report_bpe_lens)//2]}, max={max(report_bpe_lens)}")


if __name__ == "__main__":
    main()
