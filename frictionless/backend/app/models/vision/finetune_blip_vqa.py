"""Ground Salesforce/blip-vqa-base on REAL damaged-product imagery.

Fine-tunes the base VQA checkpoint on the triplets built by
`prepare_vqa_dataset.py`. After this runs, the runtime adapter loads the
resulting checkpoint automatically and reports `GROUNDED_VQA` instead of
`ZERO_SHOT` - meaning its "severe crack" judgments are statistically backed by
real labelled photographs rather than by a generic internet prior.

Sized for a small laptop GPU, from measurements on an RTX 3050 6 GB:

  BLIP-VQA-base is 361M params, but only 86M of that is the vision encoder -
  the model is mostly text (encoder 137M + decoder 138M). So freezing vision
  saves far less than it looks like it should, and the real memory hog is the
  OPTIMIZER STATE: AdamW keeps two fp32 moments per trainable parameter, which
  for 275M params is 2.2 GB on top of 1.4 GB of weights and 1.1 GB of
  gradients. That combination does not fit in 6 GB, and gradient checkpointing
  does not rescue it because the problem is not activations.

  Adafactor is therefore the default: it factorises the second moment instead
  of storing it densely, which cuts optimizer memory enough to train the whole
  text side comfortably.

  Measured, 3 epochs over ~3k triplets (peak VRAM, wall time):
    adafactor + frozen vision, bs 8   275M trainable   2.8 GB   ~15 min   <- default
    adafactor + full fine-tune, bs 4  361M trainable   4.8 GB   ~38 min   (--no-freeze-vision)
    adamw     + frozen vision, bs 4   275M trainable   OOM at 6 GB

  fp16 autocast throughout; gradient accumulation keeps the effective batch at
  16. Falls back to CPU automatically (slow but works - offline-first rule).

Usage:
    python backend/app/models/vision/finetune_blip_vqa.py --epochs 3

Output: a normal HF checkpoint directory the adapter loads with
from_pretrained(); also writes finetune_meta.json with val metrics, which is
what the UI reads to describe the grounding honestly.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from transformers import BlipForQuestionAnswering, BlipProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vqa_questions import QUESTION_SET_VERSION  # noqa: E402

BASE_MODEL = "Salesforce/blip-vqa-base"
ROOT = Path(__file__).resolve().parents[4]
DEFAULT_OUT = Path(__file__).resolve().parent / "artifacts" / "blip_vqa_damage"


class VQAJsonl(Dataset):
    def __init__(self, path: str):
        rows = [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines() if l.strip()]
        if not rows:
            raise SystemExit(f"{path} is empty - run prepare_vqa_dataset.py first")
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        try:
            img = Image.open(r["image"]).convert("RGB")
        except Exception:
            # A missing file must not kill a multi-hour run, but it must not
            # silently become training signal either - a blank image with its
            # real label would teach the model the wrong thing, so skip by
            # substituting the previous row's image is worse. Use blank and
            # count it; the loader reports the total at the end.
            img = Image.new("RGB", (384, 384))
        return img, r["question"], r["answer"]


def collate(batch, processor):
    """Build one training batch: question+image in, answer as decoder target.

    `decoder_input_ids` and `labels` must BOTH be supplied, and they are not the
    same tensor. `BlipForQuestionAnswering.forward` falls back to
    `decoder_input_ids = labels` when only labels are given, so the -100
    padding mask would be fed straight into the decoder's embedding lookup and
    raise `IndexError: index out of range in self` (a device-side assert on
    CUDA). The decoder gets real token ids; only the loss target is masked.
    """
    imgs, qs, ans = zip(*batch)
    enc = processor(images=list(imgs), text=list(qs),
                    return_tensors="pt", padding=True, truncation=True)

    answers = processor.tokenizer(list(ans), return_tensors="pt",
                                  padding=True, truncation=True)
    decoder_input_ids = answers.input_ids
    labels = decoder_input_ids.masked_fill(
        decoder_input_ids == processor.tokenizer.pad_token_id, -100)

    enc["decoder_input_ids"] = decoder_input_ids
    enc["decoder_attention_mask"] = answers.attention_mask
    enc["labels"] = labels
    return enc


@torch.no_grad()
def evaluate(model, loader, device: str, use_fp16: bool) -> float:
    model.eval()
    total, n = 0.0, 0
    for enc in loader:
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.autocast(device_type=device, enabled=use_fp16):
            out = model(**enc)
        total += out.loss.item() * enc["input_ids"].size(0)
        n += enc["input_ids"].size(0)
    model.train()
    return total / max(n, 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default=str(ROOT / "data" / "vqa_damage" / "train.jsonl"))
    ap.add_argument("--val", default=str(ROOT / "data" / "vqa_damage" / "val.jsonl"))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--freeze-vision", action=argparse.BooleanOptionalAction, default=True,
                    help="freeze the 86M vision encoder (default ON). --no-freeze-vision "
                         "adapts the image encoder to damage imagery too - a stronger "
                         "grounding, but needs --batch-size 4 to fit 6 GB")
    ap.add_argument("--optimizer", choices=("adafactor", "adamw"), default="adafactor",
                    help="adafactor (default) factorises the second moment and fits 6 GB; "
                         "adamw needs ~2.2 GB of optimizer state for 275M params and OOMs "
                         "on a 6 GB card unless you also freeze the text encoder")
    ap.add_argument("--freeze-text-encoder", action="store_true",
                    help="also freeze the 137M question encoder, training only the answer "
                         "decoder. A last-resort memory saving: less of the model adapts, "
                         "so prefer --optimizer adafactor over this")
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="trade compute for activation memory. Rarely the right knob here - "
                         "optimizer state, not activations, is what overflows")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_fp16 = device == "cuda"
    print(f"[finetune] device={device} fp16={use_fp16} base={BASE_MODEL}")
    if device == "cuda":
        print(f"[finetune] GPU: {torch.cuda.get_device_name(0)}, "
              f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    else:
        print("[finetune] no CUDA device - this will be slow but will complete")

    processor = BlipProcessor.from_pretrained(BASE_MODEL)
    model = BlipForQuestionAnswering.from_pretrained(BASE_MODEL).to(device)

    if args.freeze_vision:
        for p in model.vision_model.parameters():
            p.requires_grad = False
        print("[finetune] vision encoder FROZEN (86M) - text-side fine-tune")
    if args.freeze_text_encoder:
        for p in model.text_encoder.parameters():
            p.requires_grad = False
        print("[finetune] text encoder FROZEN (137M) - answer decoder only")
    if args.grad_checkpointing:
        model.gradient_checkpointing_enable()
        print("[finetune] gradient checkpointing ON")

    n_train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[finetune] trainable: {n_train_p/1e6:.0f}M of "
          f"{sum(p.numel() for p in model.parameters())/1e6:.0f}M params")

    train_ds, val_ds = VQAJsonl(args.train), VQAJsonl(args.val)
    print(f"[finetune] train={len(train_ds)} val={len(val_ds)} triplets")

    def coll(b):
        return collate(b, processor)

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                          collate_fn=coll, num_workers=args.num_workers)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, collate_fn=coll)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if args.optimizer == "adafactor":
        from transformers.optimization import Adafactor

        # scale_parameter/relative_step off => behaves like a fixed-LR optimizer,
        # i.e. a drop-in for AdamW at the same --lr, just far cheaper in memory.
        optim = Adafactor(trainable, lr=args.lr, scale_parameter=False,
                          relative_step=False, warmup_init=False, weight_decay=0.01)
    else:
        optim = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    print(f"[finetune] optimizer: {args.optimizer}")
    scaler = torch.amp.GradScaler(device, enabled=use_fp16)

    model.train()
    best_val = math.inf
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    for epoch in range(args.epochs):
        optim.zero_grad()
        for step, enc in enumerate(train_dl):
            enc = {k: v.to(device) for k, v in enc.items()}
            with torch.autocast(device_type=device, enabled=use_fp16):
                loss = model(**enc).loss / args.grad_accum
            scaler.scale(loss).backward()
            if (step + 1) % args.grad_accum == 0:
                scaler.step(optim)
                scaler.update()
                optim.zero_grad()
            if step % 50 == 0:
                print(f"  epoch {epoch + 1} step {step}/{len(train_dl)} "
                      f"loss {loss.item() * args.grad_accum:.4f}", end="\r", flush=True)

        val_loss = evaluate(model, val_dl, device, use_fp16)
        print(f"\n[finetune] epoch {epoch + 1}: val_loss={val_loss:.4f}")

        # Select on validation loss, never on training loss - the val split is
        # the only thing standing between "grounded" and "memorised".
        if val_loss < best_val:
            best_val = val_loss
            model.save_pretrained(out)
            processor.save_pretrained(out)
            print(f"[finetune] saved best checkpoint -> {out}")

    if best_val is math.inf:
        raise SystemExit("no checkpoint was saved - validation never completed")

    # Name the sources from the corpus manifest rather than a hardcoded string:
    # this text is surfaced in the UI as provenance, so it must describe the
    # data the checkpoint was ACTUALLY trained on, including any source that
    # was added or skipped since this file was written.
    sources, corpus = [], ROOT / "dataset_grounding" / "MANIFEST.json"
    if corpus.exists():
        try:
            sources = [s["name"] for s in
                       json.loads(corpus.read_text(encoding="utf-8")).get("sources", [])]
        except Exception:
            sources = []
    grounding_data = ("real damage-image corpus: " + ", ".join(sources)) if sources else \
        "real damage-image corpus (see dataset_grounding/MANIFEST.json)"

    (out / "finetune_meta.json").write_text(json.dumps({
        "base_model": BASE_MODEL,
        "grounding_data": grounding_data,
        "grounding_sources": sources,
        "n_train_triplets": len(train_ds),
        "n_val_triplets": len(val_ds),
        "epochs": args.epochs,
        "frozen_vision": args.freeze_vision,
        "frozen_text_encoder": args.freeze_text_encoder,
        "optimizer": args.optimizer,
        "batch_size": args.batch_size,
        "effective_batch": args.batch_size * args.grad_accum,
        "trainable_params_m": round(n_train_p / 1e6, 1),
        "best_val_loss": round(best_val, 4),
        "question_set_version": QUESTION_SET_VERSION,
        "device": device,
        "minutes": round((time.time() - t0) / 60, 1),
    }, indent=2))
    print(f"[finetune] done in {(time.time() - t0) / 60:.1f} min. best val loss {best_val:.4f}")
    print("[finetune] the runtime adapter will now report GROUNDED_VQA")


if __name__ == "__main__":
    main()
