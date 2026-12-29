"""Dataset and DataLoader with report-only loss masking."""

from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from model.tokenizer import load_tokenizer

IGNORE_INDEX = -100
DEFAULT_BLOCK_SIZE = 512
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "dataset"


class BugReportDataset(Dataset):
    def __init__(
        self,
        csv_path: Path,
        tokenizer,
        block_size: int = DEFAULT_BLOCK_SIZE,
    ):
        self.df = pd.read_csv(csv_path)
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.samples: list[tuple[list[int], list[int]]] = []
        self.truncated_count = 0

        for _, row in self.df.iterrows():
            ids, report_start = tokenizer.encode_pair(
                str(row["raw_bug"]), str(row["structured_report"])
            )
            if len(ids) > block_size + 1:
                ids = ids[: block_size + 1]
                self.truncated_count += 1

            x = ids[:-1]
            y = ids[1:]

            # Mask prompt tokens so loss is computed only on the report
            mask_until = max(0, min(report_start - 1, len(y)))
            y_masked = [IGNORE_INDEX] * mask_until + y[mask_until:]
            self.samples.append((x, y_masked))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[list[int], list[int]]:
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    def collate_fn(batch: list[tuple[list[int], list[int]]]) -> tuple[torch.Tensor, torch.Tensor]:
        max_len = max(len(x) for x, _ in batch)
        xs, ys = [], []
        for x, y in batch:
            pad_len = max_len - len(x)
            xs.append(x + [pad_id] * pad_len)
            ys.append(y + [IGNORE_INDEX] * pad_len)
        return torch.tensor(xs, dtype=torch.long), torch.tensor(ys, dtype=torch.long)

    return collate_fn


def create_dataloaders(
    tokenizer,
    batch_size: int = 16,
    block_size: int = DEFAULT_BLOCK_SIZE,
    dataset_dir: Path = DATASET_DIR,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    train_ds = BugReportDataset(dataset_dir / "train.csv", tokenizer, block_size=block_size)
    val_ds = BugReportDataset(dataset_dir / "val.csv", tokenizer, block_size=block_size)
    test_ds = BugReportDataset(dataset_dir / "test.csv", tokenizer, block_size=block_size)

    collate_fn = make_collate_fn(tokenizer.pad_id)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return train_loader, val_loader, test_loader


def main():
    tok = load_tokenizer("bpe")
    train_loader, val_loader, test_loader = create_dataloaders(
        tok, batch_size=16, block_size=DEFAULT_BLOCK_SIZE
    )

    print(f"Tokenizer: BPE (vocab_size={tok.vocab_size}), block_size={DEFAULT_BLOCK_SIZE}")
    print(f"Train samples: {len(train_loader.dataset)} ({len(train_loader)} batches), truncated: {train_loader.dataset.truncated_count}")
    print(f"Val   samples: {len(val_loader.dataset)} ({len(val_loader)} batches), truncated: {val_loader.dataset.truncated_count}")
    print(f"Test  samples: {len(test_loader.dataset)} ({len(test_loader)} batches), truncated: {test_loader.dataset.truncated_count}")

    x_batch, y_batch = next(iter(train_loader))
    print(f"\nSample batch shapes -> x: {tuple(x_batch.shape)}, y: {tuple(y_batch.shape)}")
    active_tokens = (y_batch != IGNORE_INDEX).sum().item()
    masked_tokens = (y_batch == IGNORE_INDEX).sum().item()
    print(f"Target tokens -> active (report + EOS): {active_tokens}, masked (-100 prompt + pad): {masked_tokens}")

    first_active_idx = (y_batch[0] != IGNORE_INDEX).nonzero(as_tuple=True)[0][0].item()
    preview_target = tok.decode(
        [t for t in y_batch[0, first_active_idx : first_active_idx + 12].tolist() if t != IGNORE_INDEX],
        skip_special=False,
    )
    print(f"Row 0 first active target idx: {first_active_idx} -> starts with: {preview_target!r}")
    assert preview_target.startswith("Title:"), f"Expected report target to start with 'Title:', got {preview_target!r}"
    print("BPE Dataset & DataLoader verification PASSED!")


if __name__ == "__main__":
    main()
