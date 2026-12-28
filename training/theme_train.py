"""
The theme model: a copy of the composer, fine-tuned to write a piece's opening theme
-- its first 8 bars (plus a pickup bar, if any).

    python -m training.theme_train --init checkpoints/composer.safetensors            # -> checkpoints_theme/best.safetensors
    python -m training.theme_train --init checkpoints/composer.safetensors --smoke    # a few steps, to test

Why: the composer's openings are figuration rather than
themes. Against real openings it writes too stepwise a melody (16 % leaps vs 26 %),
too uniform a rhythm (bar pairs with the same rhythm 36 % vs 25 %), restates bar 1 in
bar 5 half as often (7 % vs 15 %), and does not breathe at the phrase ends (fewer
notes in bar 4: 39 % vs 53 %; bar 8: 31 % vs 48 %). Openings are where composers
write themes; in the composer's training they are a few per cent of the music.

Each example is a piece's start: <bos> Key_ Time_ Tempo_ Mode_ and its bars up to the
end of the 8th full bar, every token counted in the loss. Train uses every
transposition in data/bin/train.bin, val the val pieces' openings. In generate.py,
compose(theme=...) lets this model write bars 1-8 (following the harmony plan) and the
composer continue from there.
"""

import argparse
import contextlib
import json
import math
import os
import sys
import time

import numpy as np
import torch

import checkpoint

import tokenizer as T
from model import GPT, GPTConfig

sys.stdout.reconfigure(line_buffering=True)

ap = argparse.ArgumentParser()
ap.add_argument("--init", required=True, help="composer checkpoint to start from")
ap.add_argument("--out_dir", default="checkpoints_theme")
ap.add_argument("--patience", type=int, default=8)
ap.add_argument("--peak_lr", type=float, default=3e-5)
ap.add_argument("--max_iters", type=int, default=1500)
ap.add_argument("--batch_size", type=int, default=16)
ap.add_argument("--micro_batch", type=int, default=8, help="sequences per forward pass (small GPUs)")
ap.add_argument("--eval_every", type=int, default=25)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

THEME_BARS = 8
BLOCK = 1024                       # an 8-bar opening is ~400-700 tokens
data_dir = os.path.join("data", "bin")
device = "cuda" if torch.cuda.is_available() else "cpu"
autocast_ctx = torch.autocast(device_type=device, dtype=torch.bfloat16) if device == "cuda" \
    else contextlib.nullcontext()
max_iters, eval_every, batch_size = args.max_iters, args.eval_every, args.batch_size
warmup_iters = min(100, eval_every * 2)
if args.smoke:
    max_iters, warmup_iters, eval_every, batch_size = 20, 5, 10, 4
micro = min(args.micro_batch, batch_size)
torch.manual_seed(1337)
rng = np.random.default_rng(1337)


def get_lr(it):
    if it < warmup_iters:
        return args.peak_lr * (it + 1) / warmup_iters
    r = min(1.0, (it - warmup_iters) / max(1, max_iters - warmup_iters))
    return args.peak_lr / 10 + 0.5 * (1 + math.cos(math.pi * r)) * (args.peak_lr * 9 / 10)


class Openings:
    """Every piece's opening (from <bos> to the end of its 8th full bar) in a token file."""

    def __init__(self, path, meta):
        ids = np.asarray(np.memmap(path, dtype=np.dtype(meta["dtype"]), mode="r"))
        itos = meta["itos"]
        is_bar = np.array([t.startswith("Bar_") for t in itos])
        pickup = itos.index("Bar_0")
        bos = np.flatnonzero(ids == meta["bos_id"])
        eos = np.flatnonzero(ids == meta["eos_id"])
        bar_pos = np.flatnonzero(is_bar[ids])
        self.seqs = []
        for b in bos:
            e = eos[np.searchsorted(eos, b)]
            bars = bar_pos[(bar_pos > b) & (bar_pos < e)]
            full = [p for p in bars if ids[p] != pickup]
            if len(full) <= THEME_BARS:
                continue                                 # too short to have more than its theme
            end = full[THEME_BARS]                       # the 9th full bar starts here
            self.seqs.append(ids[b:min(end, b + BLOCK + 1)].astype(np.int64))
        n = np.array([len(s) for s in self.seqs])
        print(f"  {os.path.basename(path)}: {len(self.seqs):,} openings, tokens median {int(np.median(n))}, "
              f"max {n.max()}")

    def batch(self, idx):
        x = np.full((len(idx), BLOCK), T.PAD, dtype=np.int64)
        y = np.full((len(idx), BLOCK), -100, dtype=np.int64)
        for r, k in enumerate(idx):
            s = self.seqs[k]
            x[r, :len(s) - 1] = s[:-1]
            y[r, :len(s) - 1] = s[1:]
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


@torch.no_grad()
def val_loss(model, val):
    model.eval()
    tot, n = 0.0, 0
    for i in range(0, len(val.seqs), micro):
        x, y = val.batch(range(i, min(i + micro, len(val.seqs))))
        with autocast_ctx:
            _, loss = model(x, y)
        cnt = int((y != -100).sum())
        tot += loss.item() * cnt
        n += cnt
    model.train()
    return tot / max(n, 1)


def main():
    ckpt = checkpoint.load(args.init, device)
    config = ckpt["config"]
    with open(os.path.join(data_dir, "meta.json")) as f:
        meta = json.load(f)
    print(f"init {args.init}: step {ckpt['iter']}, val {ckpt.get('best_val_loss')}")
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    train = Openings(os.path.join(data_dir, "train.bin"), meta)
    val = Openings(os.path.join(data_dir, "val.bin"), meta)
    if args.smoke:
        val.seqs = val.seqs[:8]
    opt = torch.optim.AdamW(model.parameters(), lr=get_lr(0), weight_decay=0.1)
    os.makedirs(args.out_dir, exist_ok=True)

    def save(name, it, vl, best, best_it):
        checkpoint.save({"model": model.state_dict(), "config": config, "iter": it, "val_loss": vl,
                    "best_val_loss": best, "best_iter": best_it, "vocab": meta["itos"],
                    "kind": "theme", "init": args.init}, os.path.join(args.out_dir, name))

    best, best_it, stale, t0 = float("inf"), 0, 0, time.time()
    epoch = len(train.seqs) / batch_size
    print(f"{len(train.seqs):,} train openings = {epoch:.0f} steps per epoch; max_iters {max_iters} "
          f"(~{max_iters / epoch:.1f} epochs), peak lr {args.peak_lr:.1e}, batch {batch_size} (micro {micro})")
    model.train()
    for it in range(max_iters + 1):
        if it % eval_every == 0:
            vl = val_loss(model, val)
            if vl < best:
                best, best_it, stale, note = vl, it, 0, "* new best *"
                save("best.safetensors", it, vl, best, best_it)
            else:
                stale += 1
                note = f"(no improvement: {stale}/{args.patience})"
            print(f"[eval] step {it:5d}/{max_iters} | opening val loss {vl:.4f} (ppl {math.exp(vl):.2f}) | "
                  f"best {best:.4f}@{best_it} | {time.time() - t0:.0f}s {note}")
            if stale >= args.patience:
                print(f"stopping early at step {it}")
                break
        lr = get_lr(it)
        for g in opt.param_groups:
            g["lr"] = lr
        idx = rng.integers(len(train.seqs), size=batch_size)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for i in range(0, batch_size, micro):
            x, y = train.batch(idx[i:i + micro])
            with autocast_ctx:
                _, loss = model(x, y)
            (loss * len(idx[i:i + micro]) / batch_size).backward()
            tot += loss.item() * len(idx[i:i + micro]) / batch_size
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % 25 == 0:
            print(f"  step {it:5d} | train loss {tot:.4f} | lr {lr:.2e} | {time.time() - t0:.0f}s")
    save("last.safetensors", it, vl, best, best_it)
    print(f"done: best opening val loss {best:.4f} at step {best_it} -> {args.out_dir}/best.safetensors")


if __name__ == "__main__":
    main()
