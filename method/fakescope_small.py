from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import CLIPImageProcessor, CLIPVisionModel


SPECIAL = ["<pad>", "<bos>", "<eos>", "<img>", "<unk>"]


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class WordVocab:
    def __init__(self, tokens: list[str]):
        self.itos = tokens
        self.stoi = {t: i for i, t in enumerate(tokens)}

    @classmethod
    def build(cls, records: list[dict], min_freq: int = 1) -> "WordVocab":
        counter = Counter()
        for rec in records:
            counter.update(tokenize(rec["question"]))
            counter.update(tokenize(rec["answer"]))
        words = [w for w, c in sorted(counter.items()) if c >= min_freq and w not in SPECIAL]
        return cls(SPECIAL + words)

    def encode(self, text: str, add_eos: bool = False) -> list[int]:
        ids = [self.stoi.get(t, self.stoi["<unk>"]) for t in tokenize(text)]
        if add_eos:
            ids.append(self.stoi["<eos>"])
        return ids

    def decode(self, ids: list[int]) -> str:
        words = []
        for i in ids:
            tok = self.itos[int(i)]
            if tok == "<eos>":
                break
            if tok not in SPECIAL:
                words.append(tok)
        return " ".join(words)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.itos, indent=2))

    @classmethod
    def load(cls, path: Path) -> "WordVocab":
        return cls(json.loads(path.read_text()))


def tokenize(text: str) -> list[str]:
    text = text.lower()
    for ch in ".,;:!?()[]{}\"'":
        text = text.replace(ch, f" {ch} ")
    return text.split()


class InstructionDataset(Dataset):
    def __init__(self, records: list[dict], data_dir: Path, vocab: WordVocab, processor: CLIPImageProcessor, max_len: int = 48):
        self.records = records
        self.data_dir = data_dir
        self.vocab = vocab
        self.processor = processor
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx]
        img = Image.open(self.data_dir / rec["image"]).convert("RGB")
        pixels = self.processor(images=img, return_tensors="pt")["pixel_values"][0]
        prompt = ["<bos>", "<img>"] + tokenize(rec["question"])
        answer = tokenize(rec["answer"]) + ["<eos>"]
        ids = [self.vocab.stoi.get(t, self.vocab.stoi["<unk>"]) for t in prompt + answer]
        labels = [-100] * len(prompt) + [self.vocab.stoi.get(t, self.vocab.stoi["<unk>"]) for t in answer]
        ids = ids[: self.max_len]
        labels = labels[: self.max_len]
        pad = self.max_len - len(ids)
        ids += [self.vocab.stoi["<pad>"]] * pad
        labels += [-100] * pad
        return {"pixel_values": pixels, "input_ids": torch.tensor(ids), "labels": torch.tensor(labels)}


class FakeScopeSmall(nn.Module):
    def __init__(self, vision_name: str, vocab_size: int, hidden: int = 384, layers: int = 4, heads: int = 6, max_len: int = 64):
        super().__init__()
        self.vision = CLIPVisionModel.from_pretrained(vision_name)
        for p in self.vision.parameters():
            p.requires_grad = False
        self.projector = nn.Linear(self.vision.config.hidden_size, hidden)
        self.embed = nn.Embedding(vocab_size, hidden)
        self.pos = nn.Parameter(torch.zeros(1, max_len, hidden))
        block = nn.TransformerEncoderLayer(hidden, heads, dim_feedforward=hidden * 4, batch_first=True, activation="gelu")
        self.decoder = nn.TransformerEncoder(block, layers)
        self.lm_head = nn.Linear(hidden, vocab_size)
        self.max_len = max_len

    def forward(self, pixel_values: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            image_features = self.vision(pixel_values=pixel_values).pooler_output
        x = self.embed(input_ids)
        img_positions = input_ids.eq(3)
        if img_positions.any():
            projected = self.projector(image_features)
            x[img_positions] = projected.repeat_interleave(img_positions.sum(dim=1), dim=0)
        seq_len = input_ids.shape[1]
        causal = torch.triu(torch.ones(seq_len, seq_len, device=input_ids.device), diagonal=1).bool()
        pad_mask = input_ids.eq(0)
        h = self.decoder(x + self.pos[:, :seq_len], mask=causal, src_key_padding_mask=pad_mask)
        return self.lm_head(h)


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    records = read_jsonl(Path(args.data_dir) / "train_instructions.jsonl")
    vocab = WordVocab.build(records)
    vocab.save(out / "vocab.json")
    processor = CLIPImageProcessor.from_pretrained(args.vision_model)
    dataset = InstructionDataset(records, Path(args.data_dir), vocab, processor, args.max_len)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FakeScopeSmall(args.vision_model, len(vocab.itos), args.hidden, args.layers, args.heads, args.max_len).to(device)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    model.train()
    for epoch in range(args.epochs):
        total = 0.0
        for batch in tqdm(loader, desc=f"epoch {epoch+1}/{args.epochs}"):
            pixel_values = batch["pixel_values"].to(device)
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            logits = model(pixel_values, input_ids)
            loss = nn.functional.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), labels[:, 1:].reshape(-1), ignore_index=-100)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.item())
        print(json.dumps({"epoch": epoch + 1, "loss": total / max(1, len(loader))}))
    torch.save({"model": model.state_dict(), "args": vars(args)}, out / "model.pt")


def token_soft_score(model: FakeScopeSmall, vocab: WordVocab, processor: CLIPImageProcessor, image: Image.Image, question: str, device: torch.device) -> tuple[float, str]:
    model.eval()
    fake_id = vocab.stoi["fake"]
    real_id = vocab.stoi["real"]
    ids = [vocab.stoi["<bos>"], vocab.stoi["<img>"]] + vocab.encode(question)
    prefix = ids + vocab.encode("this image is")
    input_ids = torch.tensor(prefix, device=device).unsqueeze(0)
    pixels = processor(images=image, return_tensors="pt")["pixel_values"].to(device)
    with torch.no_grad():
        logits = model(pixels, input_ids)[0, -1]
        pair = torch.stack([logits[fake_id], logits[real_id]])
        probs = torch.softmax(pair, dim=0)
    prob_fake = float(probs[0].cpu())
    pred = "fake" if prob_fake >= 0.5 else "real"
    text = f"this image is {pred} ."
    return prob_fake, text


def predict(args: argparse.Namespace) -> None:
    ckpt_dir = Path(args.checkpoint_dir)
    vocab = WordVocab.load(ckpt_dir / "vocab.json")
    state = torch.load(ckpt_dir / "model.pt", map_location="cpu")
    train_args = state["args"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FakeScopeSmall(train_args["vision_model"], len(vocab.itos), train_args["hidden"], train_args["layers"], train_args["heads"], train_args["max_len"]).to(device)
    model.load_state_dict(state["model"])
    processor = CLIPImageProcessor.from_pretrained(train_args["vision_model"])
    records = read_jsonl(Path(args.data_dir) / "test_manifest.jsonl")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w") as f:
        for rec in tqdm(records, desc="predict"):
            img = Image.open(Path(args.data_dir) / rec["image"]).convert("RGB")
            prob_fake, text = token_soft_score(model, vocab, processor, img, "What is the authenticity of this image?", device)
            out = dict(rec)
            out.update({"prob_fake": prob_fake, "prediction": "fake" if prob_fake >= 0.5 else "real", "response": text})
            f.write(json.dumps(out) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--data-dir", default="data/fakescope_synth")
    tr.add_argument("--vision-model", default="data/downloads/clip-vit-large-patch14")
    tr.add_argument("--output-dir", default="checkpoints/fakescope_small")
    tr.add_argument("--epochs", type=int, default=3)
    tr.add_argument("--batch-size", type=int, default=32)
    tr.add_argument("--lr", type=float, default=2e-4)
    tr.add_argument("--hidden", type=int, default=384)
    tr.add_argument("--layers", type=int, default=4)
    tr.add_argument("--heads", type=int, default=6)
    tr.add_argument("--max-len", type=int, default=56)
    tr.add_argument("--workers", type=int, default=2)
    tr.add_argument("--seed", type=int, default=7)
    pr = sub.add_parser("predict")
    pr.add_argument("--data-dir", default="data/fakescope_synth")
    pr.add_argument("--checkpoint-dir", default="checkpoints/fakescope_small")
    pr.add_argument("--output", default="scoring/predictions/fakescope_small.jsonl")
    args = parser.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
