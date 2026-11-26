"""Variants of the gym's FakeScope-small method, built on method/fakescope_small.py unchanged.

The method module's own train() and predict() are used; only the model class it builds is
swapped (the module-level name FakeScopeSmall is rebound before train/predict run).

  --variant default : the reference model as shipped
  --variant blind   : key idea removed - the image is blanked before the frozen vision encoder,
                      so instruction tuning sees no visual evidence (language prior only)
  --variant patch   : a LLaVA-style fix closer to the paper - instead of one pooled CLIP vector,
                      all 256 patch tokens from the penultimate CLIP layer are projected into the
                      language model (LLaVA-v1.5 / the paper's backbone use patch tokens)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import method.fakescope_small as fs  # noqa: E402

BaseModel = fs.FakeScopeSmall


class BlindFakeScope(BaseModel):
    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        return super().forward(torch.zeros_like(pixel_values), input_ids)


class PatchFakeScope(BaseModel):
    N_IMG = 256

    def __init__(self, vision_name, vocab_size, hidden=384, layers=4, heads=6, max_len=64):
        super().__init__(vision_name, vocab_size, hidden, layers, heads, max_len)
        self.pos = nn.Parameter(torch.zeros(1, max_len + self.N_IMG, hidden))

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        # Sequences are [<bos>, <img>, text...]; <img> is replaced by N_IMG projected patch tokens.
        assert bool(input_ids[:, 1].eq(3).all()), "expected <img> at position 1"
        with torch.no_grad():
            feats = self.vision(pixel_values=pixel_values, output_hidden_states=True).hidden_states[-2][:, 1:]
        n = feats.shape[1]
        tok = self.embed(input_ids)
        x = torch.cat([tok[:, :1], self.projector(feats), tok[:, 2:]], dim=1)
        bsz, seq_len = x.shape[0], x.shape[1]
        pad = torch.cat([input_ids[:, :1].eq(0), torch.zeros(bsz, n, dtype=torch.bool, device=x.device), input_ids[:, 2:].eq(0)], dim=1)
        causal = torch.triu(torch.ones(seq_len, seq_len, device=x.device), diagonal=1).bool()
        h = self.decoder(x + self.pos[:, :seq_len], mask=causal, src_key_padding_mask=pad)
        out = self.lm_head(h)
        # Map back to the text positions: <bos> -> 0, <img> -> last patch token, text j -> n + j - 1.
        return torch.cat([out[:, :1], out[:, n:]], dim=1)


VARIANTS = {"default": BaseModel, "blind": BlindFakeScope, "patch": PatchFakeScope}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="default")
    parser.add_argument("--train-data-dir", required=True)
    parser.add_argument("--test-data-dir", default=str(ROOT / "data" / "fakescope_synth"))
    parser.add_argument("--vision-model", default="data/downloads/clip-vit-large-patch14")
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--hidden", type=int, default=384)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=6)
    parser.add_argument("--max-len", type=int, default=56)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    fs.FakeScopeSmall = VARIANTS[args.variant]
    train_args = argparse.Namespace(
        data_dir=args.train_data_dir, vision_model=args.vision_model, output_dir=args.checkpoint_dir,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, hidden=args.hidden, layers=args.layers,
        heads=args.heads, max_len=args.max_len, workers=args.workers, seed=args.seed, variant=args.variant,
    )
    fs.train(train_args)
    fs.predict(argparse.Namespace(data_dir=args.test_data_dir, checkpoint_dir=args.checkpoint_dir, output=args.output))


if __name__ == "__main__":
    main()
