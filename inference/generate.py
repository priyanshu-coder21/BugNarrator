"""Autoregressive bug report generator for BugNarratorGPT.

Supports:
- Auto-detection of v2 BPE vs. v1 Char tokenizer and tied vs. untied checkpoints
- Greedy decoding (deterministic argmax) & Temperature-scaled Top-K sampling
- Frequency-scaled repetition penalty + no-repeat n-gram blocking to prevent
  degenerate token loops (e.g. '333333...')
- Clean stopping on <EOS> token or max_new_tokens
"""

import argparse
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F

from model.gpt import BugNarratorGPT, GPTConfig
from model.tokenizer import load_tokenizer

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_CHECKPOINT = BASE_DIR / "checkpoints" / "model.pth"


def select_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BugNarratorGenerator:
    def __init__(
        self,
        checkpoint_path: Path = DEFAULT_CHECKPOINT,
        tokenizer_type: str | None = None,
        device: str = "auto",
    ):
        self.device = select_device(device)
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        config = GPTConfig(**ckpt["config"])

        resolved_tok_type = tokenizer_type or ckpt.get("tokenizer_type")
        if resolved_tok_type is None:
            resolved_tok_type = "bpe" if config.vocab_size > 256 else "char"

        self.tokenizer_type = resolved_tok_type
        self.tokenizer = load_tokenizer(resolved_tok_type)

        # Support both tied (bias=False) and older untied (bias=True) checkpoints seamlessly
        has_bias = "lm_head.bias" in ckpt["model_state_dict"]
        self.model = BugNarratorGPT(config, tie_weights=not has_bias).to(self.device)
        if has_bias:
            self.model.lm_head = torch.nn.Linear(config.n_embd, config.vocab_size, bias=True).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.checkpoint_meta = {
            "tokenizer_type": self.tokenizer_type,
            "vocab_size": self.tokenizer.vocab_size,
            "block_size": config.block_size,
            "tie_weights": not has_bias,
            "epoch": ckpt.get("epoch"),
            "train_loss": ckpt.get("train_loss"),
            "val_loss": ckpt.get("val_loss"),
            "params": self.model.count_parameters(),
        }

    @torch.no_grad()
    def generate(
        self,
        raw_bug: str,
        max_new_tokens: int = 300,
        temperature: float = 0.6,
        top_k: int = 30,
        greedy: bool = False,
        repetition_penalty: float = 1.15,
        no_repeat_ngram_size: int = 4,
    ) -> str:
        prompt_ids = self.tokenizer.encode_prompt(raw_bug)
        block_size = self.model.config.block_size
        if len(prompt_ids) >= block_size:
            prompt_ids = prompt_ids[-(block_size - 1) :]

        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        generated_ids: list[int] = []
        # Do not penalize structural whitespace tokens (newlines / spaces)
        exempt_ids = set(self.tokenizer.encode_text("\n "))

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self.model(idx_cond)
            next_logits = logits[:, -1, :]

            # Never emit <PAD>, <BUG>, or <REPORT> inside the generated report
            next_logits[:, self.tokenizer.pad_id] = float("-inf")
            next_logits[:, self.tokenizer.bug_id] = float("-inf")
            next_logits[:, self.tokenizer.report_id] = float("-inf")

            # Frequency-scaled repetition penalty over recent non-whitespace tokens
            if repetition_penalty > 1.0 and generated_ids:
                recent_counts = Counter(t for t in generated_ids[-32:] if t not in exempt_ids)
                for tok_id, count in recent_counts.items():
                    factor = repetition_penalty ** min(count, 4)
                    val = next_logits[0, tok_id]
                    next_logits[0, tok_id] = val * factor if val < 0 else val / factor

            # Hard-prevent emitting the exact same non-whitespace token 3 times in a row
            if (
                len(generated_ids) >= 2
                and generated_ids[-1] == generated_ids[-2]
                and generated_ids[-1] not in exempt_ids
            ):
                next_logits[0, generated_ids[-1]] = float("-inf")

            # Block repeating any exact n-gram already emitted in the report
            if no_repeat_ngram_size >= 2 and len(generated_ids) >= no_repeat_ngram_size - 1:
                prefix = tuple(generated_ids[-(no_repeat_ngram_size - 1) :])
                banned = set()
                for i in range(len(generated_ids) - no_repeat_ngram_size + 1):
                    if tuple(generated_ids[i : i + no_repeat_ngram_size - 1]) == prefix:
                        banned.add(generated_ids[i + no_repeat_ngram_size - 1])
                for b_id in banned:
                    next_logits[0, b_id] = float("-inf")

            if greedy or temperature <= 0.0:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                scaled = next_logits / max(temperature, 1e-5)
                if top_k is not None and top_k > 0:
                    k = min(top_k, scaled.size(-1))
                    top_vals, _ = torch.topk(scaled, k)
                    threshold = top_vals[:, -1].unsqueeze(-1)
                    scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
                probs = F.softmax(scaled, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            token_int = int(next_id.item())
            if token_int == self.tokenizer.eos_id:
                break

            generated_ids.append(token_int)
            idx = torch.cat([idx, next_id], dim=1)

        return self.tokenizer.decode(generated_ids, skip_special=True).strip()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate a structured bug report with BugNarratorGPT")
    p.add_argument(
        "--bug",
        type=str,
        default="The login page freezes on Chrome when I submit an incorrect password.",
    )
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--max-new-tokens", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--repetition-penalty", type=float, default=1.15)
    p.add_argument("--no-repeat-ngram-size", type=int, default=3)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    gen = BugNarratorGenerator(checkpoint_path=args.checkpoint, device=args.device)
    print(
        f"Loaded checkpoint ({gen.tokenizer_type.upper()} vocab={gen.checkpoint_meta['vocab_size']}, "
        f"{gen.checkpoint_meta['params']:,} params, val_loss={gen.checkpoint_meta['val_loss']:.4f}) on {gen.device}"
    )
    print(f"\nInput Bug:\n{args.bug}\n")
    report = gen.generate(
        args.bug,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        greedy=args.greedy,
        repetition_penalty=args.repetition_penalty,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
    )
    print(f"Generated Report:\n{report}")


if __name__ == "__main__":
    main()
