"""Autoregressive bug report generator for BugNarratorGPT.

Supports:
- Greedy decoding (deterministic argmax)
- Temperature-scaled Top-K sampling
- Context-window cropping to model.config.block_size
- Clean stopping on <EOS> token or max_new_tokens
"""

import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

from model.gpt import BugNarratorGPT, GPTConfig
from model.tokenizer import CharTokenizer, DEFAULT_VOCAB_PATH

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
        vocab_path: Path = DEFAULT_VOCAB_PATH,
        device: str = "auto",
    ):
        self.device = select_device(device)
        self.tokenizer = CharTokenizer.load(vocab_path)

        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        config = GPTConfig(**ckpt["config"])
        self.model = BugNarratorGPT(config).to(self.device)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.eval()
        self.checkpoint_meta = {
            "epoch": ckpt.get("epoch"),
            "train_loss": ckpt.get("train_loss"),
            "val_loss": ckpt.get("val_loss"),
            "params": self.model.count_parameters(),
        }

    @torch.no_grad()
    def generate(
        self,
        raw_bug: str,
        max_new_tokens: int = 450,
        temperature: float = 0.7,
        top_k: int = 40,
        greedy: bool = False,
    ) -> str:
        prompt_ids = self.tokenizer.encode_prompt(raw_bug)
        block_size = self.model.config.block_size
        if len(prompt_ids) >= block_size:
            prompt_ids = prompt_ids[-(block_size - 1) :]

        idx = torch.tensor([prompt_ids], dtype=torch.long, device=self.device)
        generated_ids: list[int] = []

        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits, _ = self.model(idx_cond)
            next_logits = logits[:, -1, :]  # (1, vocab_size)

            # Never emit <PAD>, <BUG>, or <REPORT> inside the generated report
            next_logits[:, self.tokenizer.pad_id] = float("-inf")
            next_logits[:, self.tokenizer.bug_id] = float("-inf")
            next_logits[:, self.tokenizer.report_id] = float("-inf")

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
    p.add_argument("--max-new-tokens", type=int, default=400)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--device", type=str, default="auto")
    return p.parse_args()


def main():
    args = parse_args()
    gen = BugNarratorGenerator(checkpoint_path=args.checkpoint, device=args.device)
    print(f"Loaded checkpoint ({gen.checkpoint_meta['params']:,} params, val_loss={gen.checkpoint_meta['val_loss']:.4f}) on {gen.device}")
    print(f"\nInput Bug:\n{args.bug}\n")
    report = gen.generate(
        args.bug,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        greedy=args.greedy,
    )
    print(f"Generated Report ({'greedy' if args.greedy else f'temp={args.temperature}, top_k={args.top_k}'}):\n{report}")


if __name__ == "__main__":
    main()
