"""Scaled FakeScope: a LLaVA-1.5-style LMM instruction-tuned for image forensics, scored by token soft-scoring.

Paper method (Sec. V) and how it is kept here:

* Backbone: a pretrained LLaVA-1.5-architecture LMM. The paper uses LLaVA-v1.5-7B (CLIP ViT-L/14-336
  -> 2-layer MLP projector -> Vicuna-7B) and mPLUG-Owl2. This scaled version uses TinyLLaVA-1.4B
  (``bczhou/tiny-llava-v1-hf``): the same CLIP ViT-L/14-336 vision tower (penultimate-layer patch
  features, 576 image tokens), the same 2-layer GELU MLP projector and a Llama-family LLM
  (TinyLlama-1.1B), trained with the LLaVA-1.5 recipe.
* Supervised visual instruction tuning: the vision encoder is frozen; the projector and the whole
  language model are fully fine-tuned (bf16 autocast, AdamW, lr 2e-5, cosine schedule with 3% warmup,
  no weight decay, as in LLaVA-1.5). No data augmentation (paper Sec. VI-A1).
* Instruction data (FakeInstruct, scaled): every training image gets a multi-turn conversation in
  the LLaVA-1.5 (Vicuna v1) template. It holds absolute authenticity judgments (the standard
  question, a yes/no question and a one-word choice) and one contextual turn describing the image's
  provenance (which kind of generator made it, or that it is a camera photograph).
  ``--instructions absolute`` drops the contextual turn (paper Table VIII, "only absolute").
* Token soft-scoring (Eq. 2), at inference only: prompt "USER: <image>\\nWhat is the authenticity
  of this image? ASSISTANT: This image is", take the next-token logits of the anchor tokens
  ``fake`` / ``real`` (case variants are summed when they are single tokens; for this tokenizer
  only the lowercase pair is), and softmax over the two sums gives P(fake).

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

MODEL_DIR = "data/downloads/tiny-llava-v1-hf"
DATA_DIR = "data/genimage"
SYSTEM = ("A chat between a curious user and an artificial intelligence assistant. "
          "The assistant gives helpful, detailed, and polite answers to the user's questions.")
QUESTION = "What is the authenticity of this image?"
ANSWER_PREFIX = "This image is"
VISION_SIZE = 336
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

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
            img = img.convert("RGB")
            if img.size != (224, 224):
                img = img.resize((224, 224), Image.Resampling.BICUBIC)
            out[i] = np.asarray(img)
    return out


def to_vision_input(batch_uint8: torch.Tensor) -> torch.Tensor:
    """uint8 [B,H,W,3] -> float [B,3,336,336], resized (bicubic) and normalised like CLIPImageProcessor."""
    x = batch_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    x = F.interpolate(x, size=(VISION_SIZE, VISION_SIZE), mode="bicubic", align_corners=False).clamp_(0.0, 1.0)
    mean = torch.tensor(CLIP_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(CLIP_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


# --------------------------------------------------------------------------- prompts


class Prompter:
    """LLaVA-1.5 (Vicuna v1) conversation template: '<SYSTEM> USER: <image>\\nQ ASSISTANT: A</s>USER: Q2 ASSISTANT: A2</s>'."""

    def __init__(self, tokenizer, image_token_id: int, n_image_tokens: int):
        self.tok = tokenizer
        self.image_token_id = image_token_id
        self.n_image_tokens = n_image_tokens
        self.pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        self.eos = tokenizer.eos_token

    def _expand(self, ids: list[int], labels: list[int]) -> tuple[list[int], list[int]]:
        out_ids, out_labels = [], []
        for t, lab in zip(ids, labels):
            if t == self.image_token_id:
                out_ids.extend([t] * self.n_image_tokens)
                out_labels.extend([-100] * self.n_image_tokens)
            else:
                out_ids.append(t)
                out_labels.append(lab)
        if out_ids.count(self.image_token_id) != self.n_image_tokens:
            raise RuntimeError("expected exactly one <image> placeholder")
        return out_ids, out_labels

    def conversation(self, turns: list[tuple[str, str]]) -> tuple[list[int], list[int]]:
        """Tokenise a whole conversation; only assistant answers (and their </s>) are learned."""
        text = SYSTEM + " "
        spans = []
        for i, (question, answer) in enumerate(turns):
            text += "USER: " + ("<image>\n" if i == 0 else "") + question + " ASSISTANT: "
            start = len(text)
            text += answer + self.eos
            spans.append((start, len(text)))
        enc = self.tok(text, return_offsets_mapping=True)
        ids = enc["input_ids"]
        labels = []
        for t, (a, b) in zip(ids, enc["offset_mapping"]):
            learn = b > a and any(b > s and a < e for s, e in spans)
            labels.append(t if learn else -100)
        return self._expand(ids, labels)

    def scoring_prompt(self) -> list[int]:
        text = SYSTEM + " USER: <image>\n" + QUESTION + " ASSISTANT: " + ANSWER_PREFIX
        ids = self.tok(text)["input_ids"]
        return self._expand(ids, ids)[0]

    def anchor_ids(self) -> tuple[list[int], list[int]]:
        """Token ids of the anchor words as they follow the answer prefix (single-token case variants only)."""
        base = self.tok(ANSWER_PREFIX)["input_ids"]
        fake, real = [], []
        for f_word, r_word in (("fake", "real"), ("Fake", "Real"), ("FAKE", "REAL")):
            f_ids = self.tok(f"{ANSWER_PREFIX} {f_word}")["input_ids"]
            r_ids = self.tok(f"{ANSWER_PREFIX} {r_word}")["input_ids"]
            if f_ids[: len(base)] == base and r_ids[: len(base)] == base and len(f_ids) == len(r_ids) == len(base) + 1:
                fake.append(f_ids[-1])
                real.append(r_ids[-1])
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


def make_prompter(model, tokenizer) -> Prompter:
    n_tokens = int(getattr(model.config, "image_seq_length", 0) or (VISION_SIZE // 14) ** 2)
    return Prompter(tokenizer, model.config.image_token_index, n_tokens)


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
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_dir = Path(args.data_dir)
    records = read_jsonl(data_dir / "train.jsonl")
    rng = random.Random(args.seed)
    if args.train_fraction < 1.0:
        by_gen: dict[str, list[dict]] = {}
        for rec in records:
            by_gen.setdefault(rec["generator"], []).append(rec)
        records = []
        for gen in sorted(by_gen):
            items = by_gen[gen]
            rng.shuffle(items)
            records.extend(items[: max(1, int(round(len(items) * args.train_fraction)))])
    print(json.dumps({"train_images": len(records), "seed": args.seed, "instructions": args.instructions,
                      "augment": args.augment, "epochs": args.epochs}), flush=True)
    pixels = load_pixels(records, data_dir)

    model, tokenizer = load_model(args.model_dir, device)
    prompter = make_prompter(model, tokenizer)
    for p in vision_tower(model).parameters():
        p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]
    print(json.dumps({"trainable_params": sum(p.numel() for p in params)}), flush=True)
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0, betas=(0.9, 0.999),
                                  **({"fused": True} if device.type == "cuda" else {}))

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
    micro = max(1, min(args.micro_batch_size or args.batch_size, args.batch_size))
    for epoch in range(args.epochs):
        order = list(range(len(records)))
        rng.shuffle(order)
        for b in range(0, len(order), args.batch_size):
            if step >= total_steps:
                break
            idx = order[b : b + args.batch_size]
            seqs = [prompter.conversation(build_turns(records[i]["label"], records[i]["generator"], rng, args.instructions)) for i in idx]
            n_target = sum(sum(1 for t in lab[1:] if t != -100) for _ids, lab in seqs)
            batch_pix = pixels[idx]
            if args.augment == "blurjpeg":
                batch_pix = np.stack([augment(im, rng) for im in batch_pix])
            for group in optimizer.param_groups:
                group["lr"] = lr_at(step)
            optimizer.zero_grad(set_to_none=True)
            loss_sum = 0.0
            for m0 in range(0, len(idx), micro):
                part = seqs[m0 : m0 + micro]
                max_len = max(len(s[0]) for s in part)
                input_ids = torch.full((len(part), max_len), prompter.pad_id, dtype=torch.long)
                labels = torch.full((len(part), max_len), -100, dtype=torch.long)
                mask = torch.zeros((len(part), max_len), dtype=torch.long)
                for row, (ids, lab) in enumerate(part):
                    input_ids[row, : len(ids)] = torch.tensor(ids)
                    labels[row, : len(lab)] = torch.tensor(lab)
                    mask[row, : len(ids)] = 1
                pix = to_vision_input(torch.from_numpy(np.ascontiguousarray(batch_pix[m0 : m0 + micro])).to(device))
                input_ids, labels, mask = input_ids.to(device), labels.to(device), mask.to(device)
                with autocast(device):
                    h = hidden_states(model, input_ids, pix, mask)
                    target = labels[:, 1:]
                    keep = target != -100
                    logits = model.lm_head(h[:, :-1][keep])
                loss = F.cross_entropy(logits.float(), target[keep], reduction="sum") / n_target
                loss.backward()
                loss_sum += float(loss.item())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            running += loss_sum
            step += 1
            if step % args.log_every == 0 or step == total_steps:
                print(json.dumps({"epoch": epoch + 1, "step": step, "of": total_steps, "loss": round(running / args.log_every, 4),
                                  "lr": lr_at(step - 1), "elapsed_s": round(time.time() - t0, 1)}), flush=True)
                running = 0.0
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items() if ".vision_tower." not in f".{k}"}
    torch.save({"state_dict": state, "args": vars(args)}, out / "trainable.pt.part")
    (out / "trainable.pt.part").rename(out / "trainable.pt")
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
        missing, unexpected = model.load_state_dict(state, strict=False)  # copied into the fp32 parameters
        del state
        assert not unexpected, unexpected
        assert all(".vision_tower." in f".{k}" for k in missing), [k for k in missing if ".vision_tower." not in f".{k}"][:5]
    model.eval()
    prompter = make_prompter(model, tokenizer)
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
    tr.add_argument("--micro-batch-size", type=int, default=8, help="gradient accumulation chunk (memory only; same update)")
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
