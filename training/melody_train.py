"""
The melody model: writes a tune -- an opening theme's melody alone, one note at a time
-- learned from song books.

    python -m training.melody_train --init checkpoints/theme.safetensors            # -> checkpoints_melody/best.safetensors
    python -m training.melody_train --init checkpoints/theme.safetensors --smoke    # a few steps, to test

Why: the composer is good at transitions and figuration but weak at themes (
too stepwise, too even, no restatement, no breathing). Song books are full of short,
singable, clearly phrased tunes. The PDMX songs (left out of the composer's corpus for
their choral, block-chord piano writing) are such a book: here only their tune is used.

Each example: <bos> Key_ Time_ Tempo_ Mode_, then the first 8 full bars (and a pickup,
if any) with, per onset, the top right-hand note only (Pos_ R Pitch_ Dur_) -- the
song's melody (tokenizer.py merges a voice part into the right hand). No left hand, no
harmony, no markings. Every transposition from -6 to +5 semitones; 10 % of the songs
held out for validation. In generate.compose(melody_model=...), the tune comes first,
the harmony is planned to fit it (harmonize.py), and the composer accompanies it.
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

THEME_BARS = 8
BLOCK = 512                        # an 8-bar tune is ~100-250 tokens
SHIFTS = range(-6, 6)


def tune(ids):
    """A piece's tokens -> its opening tune's tokens (see the module doc), or None."""
    names = [T.ITOS[int(i)] for i in ids]
    if len(names) < 6 or not names[4].startswith("Mode_"):
        return None
    out = [int(i) for i in ids[:5]]
    full, bar, onsets = 0, None, {}

    def flush():
        for pos in sorted(onsets):
            p, d = onsets[pos]
            out.extend([T.STOI[f"Pos_{pos}"], T.STOI["R"], T.STOI[f"Pitch_{p}"], T.STOI[f"Dur_{d}"]])
        onsets.clear()

    pos, hand, pitch = 0, None, None
    for t in names[5:]:
        if t.startswith("Bar_"):
            flush()
            if t != "Bar_0":
                full += 1
            if full > THEME_BARS:
                break
            out.append(T.STOI[t])
            bar = t
        elif t.startswith("Time_") and bar is not None:
            return None                                   # a metre change in the opening
        elif t.startswith("Pos_"):
            pos = int(t[4:])
        elif t in ("L", "R"):
            hand = t
        elif t.startswith("Pitch_"):
            pitch = int(t[6:])
        elif t.startswith("Dur_") and pitch is not None:
            if hand == "R" and (pos not in onsets or pitch > onsets[pos][0]):
                onsets[pos] = (pitch, int(t[4:]))
            pitch = None
        elif t == "<eos>":
            break
    flush()
    if full <= THEME_BARS:
        return None                                       # the piece is no longer than its tune
    with_notes = len({i for i, t in enumerate(out) if T.ITOS[t] == "R"})
    return out if with_notes >= 2 * THEME_BARS else None  # a real tune: 2+ notes a bar on average


def load_songs(sources=("songs",), val_frac=0.10, seed=1337):
    songs = []
    for line in open(os.path.join("data", "corpus", "corpus_v4.jsonl"), encoding="utf8"):
        p = json.loads(line)
        if p["source"] in sources:
            songs.append([t if isinstance(t, int) else T.STOI[t] for t in p["tokens"]])
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(songs))
    n_val = max(1, int(len(songs) * val_frac))
    val = [tune(songs[i]) for i in idx[:n_val]]
    train = []
    for i in idx[n_val:]:
        for s in SHIFTS:
            t = T.transpose(songs[i], s) if s else songs[i]
            if t is not None and (m := tune(t)):
                train.append(m)
    return [m for m in train if m], [m for m in val if m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="checkpoint to start from (theme.safetensors or the composer)")
    ap.add_argument("--out_dir", default="checkpoints_melody")
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--peak_lr", type=float, default=3e-5)
    ap.add_argument("--max_iters", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--micro_batch", type=int, default=16)
    ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    autocast = torch.autocast(device_type=device, dtype=torch.bfloat16) if device == "cuda" \
        else contextlib.nullcontext()
    max_iters, eval_every, batch_size = args.max_iters, args.eval_every, args.batch_size
    warmup = min(100, eval_every * 2)
    if args.smoke:
        max_iters, warmup, eval_every, batch_size = 20, 5, 10, 4
    micro = min(args.micro_batch, batch_size)
    torch.manual_seed(1337)
    rng = np.random.default_rng(1337)

    train, val = load_songs()
    n = np.array([len(s) for s in train])
    print(f"tunes: {len(train):,} train (with transpositions), {len(val)} val; tokens median {int(np.median(n))}, "
          f"max {n.max()}")
    if args.smoke:
        val = val[:8]

    def batch(seqs):
        x = np.full((len(seqs), BLOCK), T.PAD, dtype=np.int64)
        y = np.full((len(seqs), BLOCK), -100, dtype=np.int64)
        for r, s in enumerate(seqs):
            s = s[:BLOCK + 1]
            x[r, :len(s) - 1] = s[:-1]
            y[r, :len(s) - 1] = s[1:]
        return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)

    def lr_at(it):
        if it < warmup:
            return args.peak_lr * (it + 1) / warmup
        r = min(1.0, (it - warmup) / max(1, max_iters - warmup))
        return args.peak_lr / 10 + 0.5 * (1 + math.cos(math.pi * r)) * (args.peak_lr * 9 / 10)

    ckpt = checkpoint.load(args.init, device)
    config = ckpt["config"]
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    print(f"init {args.init}: step {ckpt['iter']}")

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot = cnt = 0
        for i in range(0, len(val), micro):
            x, y = batch(val[i:i + micro])
            with autocast:
                _, loss = model(x, y)
            k = int((y != -100).sum())
            tot += loss.item() * k
            cnt += k
        model.train()
        return tot / max(cnt, 1)

    opt = torch.optim.AdamW(model.parameters(), lr=lr_at(0), weight_decay=0.1)
    os.makedirs(args.out_dir, exist_ok=True)

    def save(name, it, vl, best, best_it):
        checkpoint.save({"model": model.state_dict(), "config": config, "iter": it, "val_loss": vl,
                    "best_val_loss": best, "best_iter": best_it, "vocab": T.VOCAB,
                    "kind": "melody", "init": args.init}, os.path.join(args.out_dir, name))

    best, best_it, stale, t0, vl = float("inf"), 0, 0, time.time(), None
    print(f"{len(train) / batch_size:.0f} steps per epoch; max_iters {max_iters}, peak lr {args.peak_lr:.1e}")
    model.train()
    for it in range(max_iters + 1):
        if it % eval_every == 0:
            vl = val_loss()
            if vl < best:
                best, best_it, stale, note = vl, it, 0, "* new best *"
                save("best.safetensors", it, vl, best, best_it)
            else:
                stale += 1
                note = f"(no improvement: {stale}/{args.patience})"
            print(f"[eval] step {it:5d}/{max_iters} | tune val loss {vl:.4f} | best {best:.4f}@{best_it} | "
                  f"{time.time() - t0:.0f}s {note}")
            if stale >= args.patience:
                print(f"stopping early at step {it}")
                break
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        idx = rng.integers(len(train), size=batch_size)
        opt.zero_grad(set_to_none=True)
        tot = 0.0
        for i in range(0, batch_size, micro):
            x, y = batch([train[k] for k in idx[i:i + micro]])
            with autocast:
                _, loss = model(x, y)
            (loss * len(idx[i:i + micro]) / batch_size).backward()
            tot += loss.item() * len(idx[i:i + micro]) / batch_size
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % 25 == 0:
            print(f"  step {it:5d} | train loss {tot:.4f} | {time.time() - t0:.0f}s")
    save("last.safetensors", it, vl, best, best_it)
    print(f"done: best tune val loss {best:.4f} at step {best_it} -> {args.out_dir}/best.safetensors")


if __name__ == "__main__":
    main()
