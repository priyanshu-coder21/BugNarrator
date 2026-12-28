"""Decoder-only GPT model architecture for BugNarrator (with GPT-2 weight tying)."""

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.dataset import IGNORE_INDEX
from model.transformer import TransformerBlock


@dataclass
class GPTConfig:
    vocab_size: int = 2048
    block_size: int = 512
    n_embd: int = 256
    n_head: int = 8
    n_layer: int = 6
    dropout: float = 0.25

    def to_dict(self) -> dict:
        return asdict(self)


class BugNarratorGPT(nn.Module):
    """Custom NanoGPT-style decoder-only Transformer for structured bug generation."""

    def __init__(self, config: GPTConfig, tie_weights: bool = True):
        super().__init__()
        self.config = config
        self.token_embedding_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_embedding_table = nn.Embedding(config.block_size, config.n_embd)
        self.emb_drop = nn.Dropout(config.dropout)
        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    n_embd=config.n_embd,
                    n_head=config.n_head,
                    block_size=config.block_size,
                    dropout=config.dropout,
                )
                for _ in range(config.n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        self.apply(self._init_weights)

        # Weight tying (GPT-2 / NanoGPT): shares token embedding & LM head weights
        if tie_weights:
            self.lm_head.weight = self.token_embedding_table.weight

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> int:
        # Use data_ptr deduplication so tied weights are counted once
        seen = set()
        total = 0
        for p in self.parameters():
            if p.requires_grad and p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                total += p.numel()
        return total

    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        label_smoothing: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        B, T = idx.shape
        assert (
            T <= self.config.block_size
        ), f"Sequence length {T} exceeds block_size {self.config.block_size}"

        pos = torch.arange(0, T, device=idx.device, dtype=torch.long)
        tok_emb = self.token_embedding_table(idx)
        pos_emb = self.position_embedding_table(pos)
        x = self.emb_drop(tok_emb + pos_emb)

        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=IGNORE_INDEX,
                label_smoothing=label_smoothing,
            )
        return logits, loss


def main():
    from model.dataset import create_dataloaders
    from model.tokenizer import load_tokenizer

    torch.manual_seed(42)
    tok = load_tokenizer("bpe")
    config = GPTConfig(vocab_size=tok.vocab_size, block_size=512)
    model = BugNarratorGPT(config)
    model.eval()

    n_params = model.count_parameters()
    print(f"BugNarratorGPT (tied weights) initialized: {n_params:,} trainable params ({n_params / 1e6:.2f}M)")

    train_loader, _, _ = create_dataloaders(tok, batch_size=4, block_size=config.block_size)
    x_batch, y_batch = next(iter(train_loader))
    with torch.no_grad():
        logits, loss = model(x_batch, y_batch)

    expected_rand_loss = math.log(tok.vocab_size)
    print(f"Input shape : {tuple(x_batch.shape)}, Logits shape: {tuple(logits.shape)}")
    print(f"Initial loss: {loss.item():.4f} (expected random ~ln({tok.vocab_size}) = {expected_rand_loss:.4f})")

    x_test = x_batch[:1, :40].clone()
    x_pert = x_test.clone()
    x_pert[0, 20] = (x_pert[0, 20] + 1) % tok.vocab_size
    with torch.no_grad():
        out_orig, _ = model(x_test)
        out_pert, _ = model(x_pert)
    max_diff_past = (out_orig[:, :20, :] - out_pert[:, :20, :]).abs().max().item()
    assert max_diff_past == 0.0, f"Causal leakage detected! diff={max_diff_past}"
    print("Weight-tied BPE GPT sanity checks PASSED!")


if __name__ == "__main__":
    main()
