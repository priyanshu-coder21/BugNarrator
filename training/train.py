"""Training pipeline for BugNarratorGPT (AdamW, cosine LR, regularization, early stopping)."""

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from model.dataset import create_dataloaders
from model.gpt import BugNarratorGPT, GPTConfig
from model.tokenizer import load_tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
CHECKPOINT_DIR = BASE_DIR / "checkpoints"


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_optimizer(model: nn.Module, lr: float, weight_decay: float = 0.1) -> torch.optim.Optimizer:
    """Apply weight decay to unique 2D+ weight matrices, skip biases and LayerNorm parameters."""
    seen = set()
    decay_params, nodecay_params = [], []
    for p in model.parameters():
        if not p.requires_grad or p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if p.dim() >= 2:
            decay_params.append(p)
        else:
            nodecay_params.append(p)
    return torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.95),
    )


def get_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    if step >= total_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate_loss(
    model: BugNarratorGPT,
    loader,
    device: torch.device,
    max_batches: int | None = None,
) -> float:
    model.eval()
    total_loss = 0.0
    batches = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        # Always evaluate pure cross-entropy (label_smoothing=0.0) for apples-to-apples val/test loss
        _, loss = model(x, y, label_smoothing=0.0)
        total_loss += loss.item()
        batches += 1
        if max_batches is not None and batches >= max_batches:
            break
    model.train()
    return total_loss / max(1, batches)


def plot_loss_curve(history: list[dict], out_path: Path, tokenizer_type: str = "bpe") -> None:
    epochs = [h["epoch"] for h in history]
    train_losses = [h["train_loss"] for h in history]
    val_losses = [h["val_loss"] for h in history]

    plt.figure(figsize=(8, 4.8))
    plt.plot(epochs, train_losses, marker="o", linewidth=2, label="Train Loss")
    plt.plot(epochs, val_losses, marker="s", linewidth=2, label="Validation Loss")
    plt.title(f"BugNarratorGPT ({tokenizer_type.upper()} Regularized) Training & Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss (Report Tokens Only)")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    device = select_device(args.device)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    tokenizer = load_tokenizer(args.tokenizer)
    train_loader, val_loader, _ = create_dataloaders(
        tokenizer, batch_size=args.batch_size, block_size=args.block_size
    )

    config = GPTConfig(
        vocab_size=tokenizer.vocab_size,
        block_size=args.block_size,
        n_embd=args.n_embd,
        n_head=args.n_head,
        n_layer=args.n_layer,
        dropout=args.dropout,
    )
    model = BugNarratorGPT(config, tie_weights=True).to(device)
    optimizer = build_optimizer(model, lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = (
        min(len(train_loader), args.max_steps_per_epoch)
        if args.max_steps_per_epoch is not None
        else len(train_loader)
    )
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.1 * total_steps))
    min_lr = args.lr * 0.1

    print(f"Device          : {device}")
    print(f"Tokenizer       : {args.tokenizer} (vocab_size={tokenizer.vocab_size}, block_size={args.block_size})")
    print(f"Model params    : {model.count_parameters():,} (weight-tied)")
    print(
        f"Regularization  : dropout={args.dropout}, weight_decay={args.weight_decay}, "
        f"label_smoothing={args.label_smoothing}, patience={args.patience}"
    )
    print(f"Epochs          : {args.epochs} ({steps_per_epoch} steps/epoch, {total_steps} total steps)")

    history = []
    best_val_loss = float("inf")
    epochs_no_improve = 0
    global_step = 0
    start_time = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        batches_run = 0
        t0 = time.time()

        for step_idx, (x, y) in enumerate(train_loader, start=1):
            lr = get_lr(global_step, total_steps, args.lr, min_lr, warmup_steps)
            for pg in optimizer.param_groups:
                pg["lr"] = lr

            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            _, loss = model(x, y, label_smoothing=args.label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

            epoch_loss += loss.item()
            batches_run += 1
            global_step += 1

            if args.max_steps_per_epoch is not None and step_idx >= args.max_steps_per_epoch:
                break

        avg_train_loss = epoch_loss / max(1, batches_run)
        val_loss = evaluate_loss(model, val_loader, device, max_batches=args.max_val_batches)
        elapsed = time.time() - t0

        record = {
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_loss, 4),
            "lr": round(lr, 6),
            "seconds": round(elapsed, 2),
        }
        history.append(record)
        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"train_loss: {avg_train_loss:.4f} | val_loss: {val_loss:.4f} | "
            f"lr: {lr:.6f} | time: {elapsed:.1f}s"
        )

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            epochs_no_improve = 0
            ckpt_path = CHECKPOINT_DIR / "model.pth"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": config.to_dict(),
                    "tokenizer_type": args.tokenizer,
                    "tie_weights": True,
                    "epoch": epoch,
                    "train_loss": avg_train_loss,
                    "val_loss": val_loss,
                    "vocab_size": tokenizer.vocab_size,
                },
                ckpt_path,
            )
            print(f"  -> Saved new best checkpoint to {ckpt_path} (val_loss={val_loss:.4f})")
        else:
            epochs_no_improve += 1
            if args.patience > 0 and epochs_no_improve >= args.patience:
                print(
                    f"  -> Early stopping triggered at epoch {epoch} "
                    f"(no val_loss improvement for {args.patience} consecutive epochs)."
                )
                break

    history_path = CHECKPOINT_DIR / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "device": str(device),
                "tokenizer_type": args.tokenizer,
                "tie_weights": True,
                "regularization": {
                    "dropout": args.dropout,
                    "weight_decay": args.weight_decay,
                    "label_smoothing": args.label_smoothing,
                    "patience": args.patience,
                },
                "config": config.to_dict(),
                "best_val_loss": round(best_val_loss, 4),
                "total_seconds": round(time.time() - start_time, 2),
                "history": history,
            },
            f,
            indent=2,
        )

    plot_path = CHECKPOINT_DIR / "loss_curve.png"
    plot_loss_curve(history, plot_path, tokenizer_type=args.tokenizer)
    print(f"\nTraining complete in {time.time() - start_time:.1f}s.")
    print(f"Saved history -> {history_path}")
    print(f"Saved plot    -> {plot_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train BugNarratorGPT")
    p.add_argument("--tokenizer", choices=["bpe", "char"], default="bpe")
    p.add_argument("--epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--n-embd", type=int, default=256)
    p.add_argument("--n-head", type=int, default=8)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.25)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--patience", type=int, default=5)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--max-steps-per-epoch", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
