"""
The cadence model: a copy of the composer,
fine-tuned to write the last 8 bars of a piece -- its closing cadence.

    python -m training.cadence_train --init checkpoints/composer.safetensors            # -> checkpoints_cadence/best.safetensors
    python -m training.cadence_train --init checkpoints/composer.safetensors --smoke    # a few steps, to test

Why: the composer sees ~109M tokens of music, but only one ending per piece (2,242
pieces, times their transpositions). Endings are a small share of what it learns, and
generated pieces tend to stop rather than close. This model sees nothing but endings.

Each training example is one piece's ending, in this form:

    <bos> Key_ Time_ Tempo_ Mode_ [Dyn_]     what is in force where the context starts
    Bar_ ... Bar_ ...                        >= 8 bars of the piece before the ending
    Ending                                   marker: the final 8 bars start here
    Bar_ ... Bar_ End_4 ... Bar_ End_1 ...   the final 8 bars (with the usual countdown)
    <eos>

The loss counts only the tokens after the Ending marker, so the model learns to
write the ending and nothing else. The context start is chosen at random (any bar
boundary from the piece's beginning to 8 bars before the ending, as long as the
example fits in block_size), so the model learns to work from short and long
contexts alike. Train uses every transposition in data/bin/train.bin; val uses the
val pieces with 4 fixed context choices each.

The model starts from the composer's weights (--init): it already knows music and
only needs to specialise. In generate.py, compose() lets the composer write the body
of a piece and this model the final 8 bars.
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
ap.add_argument("--out_dir", default="checkpoints_cadence")
ap.add_argument("--patience", type=int, default=6)
ap.add_argument("--peak_lr", type=float, default=1e-4)
ap.add_argument("--max_iters", type=int, default=4000)
ap.add_argument("--batch_size", type=int, default=16)
ap.add_argument("--eval_every", type=int, default=100)
ap.add_argument("--smoke", action="store_true")
args = ap.parse_args()

ENDING_BARS = T.ENDING_BARS
MIN_CONTEXT_BARS = 8
data_dir = os.path.join("data", "bin")
device = "cuda" if torch.cuda.is_available() else "cpu"
autocast_ctx = torch.autocast(device_type=device, dtype=torch.bfloat16) if device == "cuda" \
    else contextlib.nullcontext()
warmup_iters = min(100, args.eval_every * 2)
eval_every = args.eval_every
batch_size = args.batch_size
max_iters = args.max_iters
if args.smoke:
    max_iters, warmup_iters, eval_every, batch_size = 20, 5, 10, 2
torch.manual_seed(1337)
rng = np.random.default_rng(1337)


def get_lr(it):
    if it < warmup_iters:
        return args.peak_lr * (it + 1) / warmup_iters
    r = min(1.0, (it - warmup_iters) / max(1, max_iters - warmup_iters))
    return args.peak_lr / 10 + 0.5 * (1 + math.cos(math.pi * r)) * (args.peak_lr * 9 / 10)


class Endings:
    """The pieces of one token file, with their bar positions, for ending examples."""

    def __init__(self, path, meta, block_size):
        ids = np.asarray(np.memmap(path, dtype=np.dtype(meta["dtype"]), mode="r"))
        self.ids, self.block = ids, block_size
        itos = meta["itos"]
        is_bar = np.array([t.startswith("Bar_") for t in itos])
        self.kinds = {name: np.array([t.startswith(p) for t in itos]) for name, p in
                      (("key", "Key_"), ("time", "Time_"), ("tempo", "Tempo_"), ("mode", "Mode_"))}
        self.kinds["dyn"] = np.array([t.startswith("Dyn_") and t not in ("Dyn_sf", "Dyn_fp") for t in itos])
        bos = np.flatnonzero(ids == meta["bos_id"])
        eos = np.flatnonzero(ids == meta["eos_id"])
        bar_pos = np.flatnonzero(is_bar[ids])
        self.pieces = []                     # (bos, eos, bar positions, index of ending's first bar)
        skipped = 0
        for b in bos:
            e = eos[np.searchsorted(eos, b)]
            bars = bar_pos[(bar_pos > b) & (bar_pos < e)]
            if len(bars) < ENDING_BARS + MIN_CONTEXT_BARS:
                skipped += 1
                continue
            es = len(bars) - ENDING_BARS
            # the context must hold >= 8 bars and everything must fit in block_size
            first_ok = [k for k in range(es - MIN_CONTEXT_BARS + 1)
                        if (e + 1 - bars[k]) + 7 <= block_size]
            if not first_ok:
                skipped += 1
                continue
            self.pieces.append((int(b), int(e), bars, es, first_ok[0]))
        print(f"  {os.path.basename(path)}: {len(self.pieces):,} endings ({skipped} pieces too short or too long)")

    def prefix(self, b, cs):
        """<bos> and Key/Time/Tempo/Mode/Dyn in force at position cs of the piece at b."""
        seg = self.ids[b:cs]
        out = [T.BOS]
        for name in ("key", "time", "tempo", "mode", "dyn"):
            hits = np.flatnonzero(self.kinds[name][seg])
            if len(hits):
                out.append(int(seg[hits[-1]]))
        return out

    def example(self, k, choice):
        """(x, y) for piece k; choice in [0, 1) picks the context start."""
        b, e, bars, es, first = self.pieces[k]
        last = es - MIN_CONTEXT_BARS              # latest context start (bar index)
        cbar = first + int(choice * (last - first + 1))
        cs = int(bars[cbar])
        ending = int(bars[es])
        seq = self.prefix(b, cs) + self.ids[cs:ending].tolist() + [T.STOI["Ending"]] \
            + self.ids[ending:e + 1].tolist()
        seq = seq[:self.block + 1]
        m = seq.index(T.STOI["Ending"])
        x = np.full(self.block, T.PAD, dtype=np.int64)
        y = np.full(self.block, -100, dtype=np.int64)
        x[:len(seq) - 1] = seq[:-1]
        tgt = np.array(seq[1:], dtype=np.int64)
        tgt[:m] = -100                            # only the tokens after the marker count
        y[:len(tgt)] = tgt
        return x, y


def batch(ds, idx, choices):
    xs, ys = zip(*(ds.example(k, c) for k, c in zip(idx, choices)))
    return (torch.from_numpy(np.stack(xs)).to(device), torch.from_numpy(np.stack(ys)).to(device))


@torch.no_grad()
def val_loss(model, val):
    model.eval()
    tot, n = 0.0, 0
    items = [(k, c) for k in range(len(val.pieces)) for c in (0.0, 0.33, 0.67, 1.0)]
    for i in range(0, len(items), batch_size):
        chunk = items[i:i + batch_size]
        x, y = batch(val, [k for k, _ in chunk], [c for _, c in chunk])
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
    if config.vocab_size < len(T.VOCAB):
        raise SystemExit(f"{args.init} has vocab {config.vocab_size}, the Ending marker needs {len(T.VOCAB)}")
    block = config.block_size
    print(f"init {args.init}: step {ckpt['iter']}, val {ckpt.get('best_val_loss')}, block {block}")
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    train = Endings(os.path.join(data_dir, "train.bin"), meta, block)
    val = Endings(os.path.join(data_dir, "val.bin"), meta, block)
    if args.smoke:
        val.pieces = val.pieces[:4]
    opt = torch.optim.AdamW(model.parameters(), lr=get_lr(0), weight_decay=0.1)
    os.makedirs(args.out_dir, exist_ok=True)

    def save(name, it, vl, best, best_it):
        checkpoint.save({"model": model.state_dict(), "config": config, "iter": it, "val_loss": vl,
                    "best_val_loss": best, "best_iter": best_it, "vocab": meta["itos"],
                    "kind": "cadence", "init": args.init}, os.path.join(args.out_dir, name))

    best, best_it, stale, t0 = float("inf"), 0, 0, time.time()
    epoch = len(train.pieces) / batch_size
    print(f"{len(train.pieces):,} train endings = {epoch:.0f} steps per epoch; max_iters {max_iters} "
          f"(~{max_iters / epoch:.1f} epochs), peak lr {args.peak_lr:.1e}")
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
            print(f"[eval] step {it:5d}/{max_iters} | ending val loss {vl:.4f} (ppl {math.exp(vl):.2f}) | "
                  f"best {best:.4f}@{best_it} | {time.time() - t0:.0f}s {note}")
            if stale >= args.patience:
                print(f"stopping early at step {it}")
                break
        lr = get_lr(it)
        for g in opt.param_groups:
            g["lr"] = lr
        idx = rng.integers(len(train.pieces), size=batch_size)
        x, y = batch(train, idx, rng.random(batch_size))
        with autocast_ctx:
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if it % 25 == 0:
            print(f"  step {it:5d} | train loss {loss.item():.4f} | lr {lr:.2e} | {time.time() - t0:.0f}s")
    save("last.safetensors", it, vl, best, best_it)
    print(f"done: best ending val loss {best:.4f} at step {best_it} -> {args.out_dir}/best.safetensors")


if __name__ == "__main__":
    main()
