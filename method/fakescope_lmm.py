"""Scaled FakeScope: a LLaVA-style LMM instruction-tuned for image forensics, scored by token soft-scoring.

Paper method (Sec. V) and how it is kept here:

* Backbone: a pretrained LLaVA-style LMM (vision encoder -> MLP projector -> LLM). The paper uses
  7B LLaVA-v1.5 / mPLUG-Owl2; this scaled version uses LLaVA-Interleave-Qwen-0.5B (SigLIP-so400m
  encoder, 729 patch tokens per image, 2-layer MLP projector, Qwen1.5-0.5B LLM).
* Supervised visual instruction tuning: the vision encoder is frozen; the projector and the whole
  language model are fully fine-tuned. No data augmentation (paper Sec. VI-A1).
* Instruction data (FakeInstruct, scaled): every training image gets a multi-turn conversation with
  absolute authenticity judgments (the standard question, a yes/no question and a one-word choice)
  and one contextual forensic turn describing the image's provenance (which kind of generator made
  it, or that it is a camera photograph). ``--instructions absolute`` drops the contextual turn
  (paper Table VIII, "only absolute").
* Token soft-scoring (Eq. 2): prompt with the chat template, the question "What is the authenticity
  of this image?" and the answer prefix "This image is"; sum the logits of the case variants of the
  anchor tokens ``fake`` and ``real``; softmax over the two sums gives P(fake).

Outputs one JSONL row per dev and test image: ``{"id", "prob_fake", "response"}``.
"""
from __future__ import annotations

import argparse
import io
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

MODEL_DIR = "data/downloads/llava-interleave-qwen-0.5b"
DATA_DIR = "data/genimage"
QUESTION = "What is the authenticity of this image?"
ANSWER_PREFIX = "This image is"
N_IMAGE_TOKENS = 729
VISION_SIZE = 384

ORIGIN = {
    "adm": "a class-conditional pixel-space diffusion model",
    "glide": "a text-guided pixel-space diffusion model",
    "vqdm": "a vector-quantized diffusion model",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def load_pixels(records: list[dict], data_dir: Path) -> np.ndarray:
    out = np.empty((len(records), 224, 224, 3), dtype=np.uint8)
    for i, rec in enumerate(records):
        with Image.open(data_dir / rec["image"]) as img:
            out[i] = np.asarray(img.convert("RGB").resize((224, 224), Image.Resampling.BICUBIC) if img.size != (224, 224) else img.convert("RGB"))
    return out


def to_vision_input(batch_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [B,H,W,3] -> normalised float [B,3,384,384] as the SigLIP processor would produce."""
    x = batch_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(VISION_SIZE, VISION_SIZE), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
    return (x - 0.5) / 0.5


# --------------------------------------------------------------------------- prompts


class Prompter:
    def __init__(self, tokenizer, image_token_id: int):
        self.tok = tokenizer
        self.image_token_id = image_token_id
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def conversation(self, turns: list[tuple[str, str]]) -> tuple[list[int], list[int]]:
        ids: list[int] = []
        labels: list[int] = []

        def add(piece: list[int], learn: bool) -> None:
            ids.extend(piece)
            labels.extend(piece if learn else [-100] * len(piece))

        for i, (question, answer) in enumerate(turns):
            if i == 0:
                add(self._ids("<|im_start|>user\n"), False)
                add([self.image_token_id] * N_IMAGE_TOKENS, False)
                add(self._ids("\n" + question + "<|im_end|>\n<|im_start|>assistant\n"), False)
            else:
                add(self._ids("<|im_start|>user\n" + question + "<|im_end|>\n<|im_start|>assistant\n"), False)
            add(self._ids(answer + "<|im_end|>"), True)
            add(self._ids("\n"), False)
        return ids, labels

    def scoring_prompt(self) -> list[int]:
        ids = self._ids("<|im_start|>user\n") + [self.image_token_id] * N_IMAGE_TOKENS
        ids += self._ids("\n" + QUESTION + "<|im_end|>\n<|im_start|>assistant\n")
        ids += self._ids(ANSWER_PREFIX)
        return ids

    def anchor_ids(self) -> tuple[list[int], list[int]]:
        fake, real = [], []
        for f_word, r_word in ((" fake", " real"), (" Fake", " Real"), (" FAKE", " REAL")):
            f_ids, r_ids = self._ids(f_word), self._ids(r_word)
            if len(f_ids) == 1 and len(r_ids) == 1:
                fake.append(f_ids[0])
                real.append(r_ids[0])
        if not fake:
            raise RuntimeError("no single-token anchor pair found")
        return fake, real


def build_turns(label: str, generator: str, rng: random.Random, instructions: str) -> list[tuple[str, str]]:
    turns = [(QUESTION, f"{ANSWER_PREFIX} {label}.")]
    extra = [
        (rng.choice(["Was this image generated by an AI model?", "Is this image AI-generated?"]),
         "Yes, it was generated by an AI model." if label == "fake" else "No, it is a real photograph."),
        (rng.choice(["Is this image real or fake? Answer with one word.", "Is this image fake or real? Answer with one word."]),
         "Fake." if label == "fake" else "Real."),
    ]
    if instructions == "full":
        if label == "fake":
            origin = f"It was synthesized by {ORIGIN.get(generator, 'an image generation model')}."
        else:
            origin = "It is a camera photograph; it was not produced by an image generator."
        extra.append((rng.choice(["Describe the likely origin of this image.", "Where does this image most likely come from?"]), origin))
    rng.shuffle(extra)
    return turns + extra


def augment(img_uint8: np.ndarray, rng: random.Random) -> np.ndarray:
    """Blur + JPEG augmentation (each with probability 0.5) and horizontal flip."""
    img = Image.fromarray(img_uint8)
    if rng.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.1, 1.5)))
    if rng.random() < 0.5:
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=rng.randint(60, 95))
        img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    if rng.random() < 0.5:
        img = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    return np.asarray(img)


# --------------------------------------------------------------------------- model


def load_model(model_dir: str, device: torch.device):
    from transformers import AutoTokenizer, LlavaForConditionalGeneration

    model = LlavaForConditionalGeneration.from_pretrained(model_dir, dtype=torch.float32, attn_implementation="sdpa")
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model.to(device)
    return model, tokenizer


def vision_tower(model):
    return model.model.vision_tower


def hidden_states(model, input_ids, pixel_values, attention_mask):
    out = model.model(input_ids=input_ids, pixel_values=pixel_values, attention_mask=attention_mask, use_cache=False)
    return out.last_hidden_state


def autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    records = read_jsonl(data_dir / "train.jsonl")
    rng = random.Random(args.seed)
    if args.train_fraction < 1.0:
        by_label: dict[str, list[dict]] = {}
        for rec in records:
            by_label.setdefault(rec["generator"], []).append(rec)
        records = []
        for gen in sorted(by_label):
            items = by_label[gen]
            rng.shuffle(items)
            records.extend(items[: max(1, int(round(len(items) * args.train_fraction)))])
    print(json.dumps({"train_images": len(records), "seed": args.seed, "instructions": args.instructions, "augment": args.augment}), flush=True)
    pixels = load_pixels(records, data_dir)

    model, tokenizer = load_model(args.model_dir, device)
    prompter = Prompter(tokenizer, model.config.image_token_index)
    for p in vision_tower(model).parameters():
        p.requires_grad_(False)
    vision_tower(model).eval()
    params = [p for p in model.parameters() if p.requires_grad]
    print(json.dumps({"trainable_params": sum(p.numel() for p in params)}), flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999))

    steps_per_epoch = math.ceil(len(records) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(round(0.03 * total_steps)))

    def lr_at(step: int) -> float:
        if step < warmup:
            return args.lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return args.lr * 0.5 * (1.0 + math.cos(math.pi * progress))

    model.train()
    vision_tower(model).eval()
    step = 0
    t0 = time.time()
    running = 0.0
    for epoch in range(args.epochs):
        order = list(range(len(records)))
        rng.shuffle(order)
        for b in range(0, len(order), args.batch_size):
            if step >= total_steps:
                break
            idx = order[b : b + args.batch_size]
            seqs = [prompter.conversation(build_turns(records[i]["label"], records[i]["generator"], rng, args.instructions)) for i in idx]
            max_len = max(len(s[0]) for s in seqs)
            input_ids = torch.full((len(idx), max_len), prompter.pad_id, dtype=torch.long)
            labels = torch.full((len(idx), max_len), -100, dtype=torch.long)
            mask = torch.zeros((len(idx), max_len), dtype=torch.long)
            for row, (ids, lab) in enumerate(seqs):
                input_ids[row, : len(ids)] = torch.tensor(ids)
                labels[row, : len(lab)] = torch.tensor(lab)
                mask[row, : len(ids)] = 1
            batch_pix = pixels[idx]
            if args.augment == "blurjpeg":
                batch_pix = np.stack([augment(im, rng) for im in batch_pix])
            pix = to_vision_input(torch.from_numpy(np.ascontiguousarray(batch_pix)).to(device))
            input_ids, labels, mask = input_ids.to(device), labels.to(device), mask.to(device)
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            with autocast(device):
                h = hidden_states(model, input_ids, pix, mask)
                target = labels[:, 1:]
                keep = target != -100
                logits = model.lm_head(h[:, :-1][keep])
            loss = F.cross_entropy(logits.float(), target[keep])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            running += float(loss.item())
            step += 1
            if step % args.log_every == 0 or step == total_steps:
                print(json.dumps({"epoch": epoch + 1, "step": step, "of": total_steps, "loss": round(running / args.log_every, 4),
                                  "lr": lr_at(step - 1), "elapsed_s": round(time.time() - t0, 1)}), flush=True)
                running = 0.0
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items() if ".vision_tower." not in f".{k}"}
    torch.save({"state_dict": state, "args": vars(args)}, out / "trainable.pt")
    print(json.dumps({"saved": str(out / "trainable.pt"), "train_seconds": round(time.time() - t0, 1)}), flush=True)


@torch.no_grad()
def predict(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    handle = output.open("w")  # created first, filled progressively: a crash leaves a partial (failed) file

    model, tokenizer = load_model(args.model_dir, device)
    if args.checkpoint_dir.lower() != "none":
        state = torch.load(Path(args.checkpoint_dir) / "trainable.pt", map_location="cpu")["state_dict"]
        missing, unexpected = model.load_state_dict({k: v.float() for k, v in state.items()}, strict=False)
        assert not unexpected, unexpected
        assert all(".vision_tower." in f".{k}" for k in missing), [k for k in missing if ".vision_tower." not in f".{k}"][:5]
    model.eval()
    prompter = Prompter(tokenizer, model.config.image_token_index)
    fake_ids, real_ids = prompter.anchor_ids()
    prompt = torch.tensor(prompter.scoring_prompt(), dtype=torch.long, device=device)

    records = []
    for split in args.splits.split(","):
        records.extend(read_jsonl(data_dir / f"{split}.jsonl"))
    if args.limit:
        records = records[: args.limit]
    t0 = time.time()
    for b in range(0, len(records), args.batch_size):
        chunk = records[b : b + args.batch_size]
        pix = to_vision_input(torch.from_numpy(load_pixels(chunk, data_dir)).to(device))
        ids = prompt.unsqueeze(0).expand(len(chunk), -1)
        with autocast(device):
            h = hidden_states(model, ids, pix, torch.ones_like(ids))[:, -1]
            logits = model.lm_head(h).float()
        z = torch.stack([logits[:, fake_ids].sum(-1), logits[:, real_ids].sum(-1)], dim=-1)
        p_fake = torch.softmax(z, dim=-1)[:, 0].cpu().tolist()
        for rec, p in zip(chunk, p_fake):
            word = "fake" if p >= 0.5 else "real"
            handle.write(json.dumps({"id": rec["id"], "prob_fake": float(p), "response": f"{ANSWER_PREFIX} {word}."}) + "\n")
    handle.close()
    print(json.dumps({"predicted": len(records), "output": str(output), "seconds": round(time.time() - t0, 1)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--data-dir", default=DATA_DIR)
    tr.add_argument("--model-dir", default=MODEL_DIR)
    tr.add_argument("--output-dir", default="checkpoints/fakescope_lmm")
    tr.add_argument("--epochs", type=int, default=2)
    tr.add_argument("--batch-size", type=int, default=16)
    tr.add_argument("--lr", type=float, default=2e-5)
    tr.add_argument("--seed", type=int, default=0)
    tr.add_argument("--instructions", choices=["full", "absolute"], default="full")
    tr.add_argument("--augment", choices=["none", "blurjpeg"], default="none")
    tr.add_argument("--train-fraction", type=float, default=1.0)
    tr.add_argument("--max-steps", type=int, default=0)
    tr.add_argument("--log-every", type=int, default=50)
    pr = sub.add_parser("predict")
    pr.add_argument("--data-dir", default=DATA_DIR)
    pr.add_argument("--model-dir", default=MODEL_DIR)
    pr.add_argument("--checkpoint-dir", default="checkpoints/fakescope_lmm", help="'none' scores the untuned LMM (zero-shot)")
    pr.add_argument("--output", default="scoring/predictions/fakescope_lmm.jsonl")
    pr.add_argument("--splits", default="dev,test")
    pr.add_argument("--batch-size", type=int, default=32)
    pr.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.cmd == "train":
        train(args)
    else:
        predict(args)


if __name__ == "__main__":
    main()
