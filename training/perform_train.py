"""
Train the AI pianist (perform.PerfNet) on data/perform/{train,val}.pt.

  python -m training.perform_train [--steps 6000] [--batch 32]

Each training example is a random window of perform.WINDOW consecutive notes
from one performance, transposed by a random -3..+3 semitones (pitch feature
only; the expressive targets don't change), together with that performance's
style index (perform.PerfNet.style) -- hidden 15 % of the time so the model also
learns the average pianist. In 10 % of windows the written markings are hidden, so
it still plays an unmarked score sensibly. Validation runs over fixed windows of the held-out
pieces with the average pianist (their pianists' styles are unknown). Saves
checkpoints/pianist.safetensors (lowest val loss).
"""

import argparse
import math
import os
import random
import time

import torch

import checkpoint

import perform as P

DATA = os.path.join("data", "perform")
OUT = os.path.join("checkpoints", "pianist.safetensors")
STYLE_DROP = 0.15
MARK_DROP = 0.10             # hide all written markings in this share of windows
MARK_COLS = [list(P.FEATS).index(k) for k in P.MARK_FEATS]
n_styles = 0                 # set in main(): number of training performances


def windows(items, w):
    """Fixed, non-overlapping windows over every performance (for validation)."""
    out = []
    for it in items:
        n = len(it["y"])
        for s in range(0, n, w):
            e = min(n, s + w)
            out.append((it, max(0, e - w), e))      # last window shifted back to stay full
    return out


def batch(items, b, w, device, train=True, fixed=None):
    xs, ys, pads, ps, sts = [], [], [], [], []
    picks = fixed if fixed is not None else [None] * b
    for f in picks:
        if f is None:
            it = random.choice(items)
            n = len(it["y"])
            s = random.randrange(0, max(1, n - w + 1))
            e = min(n, s + w)
        else:
            it, s, e = f
        x = it["x"][s:e].long()
        if train:
            x = x.clone()
            x[:, 0] = (x[:, 0] + random.randint(-3, 3)).clamp(0, 87)
            if random.random() < MARK_DROP:
                x[:, MARK_COLS] = 0
        y = it["y"][s:e]
        k = len(y)
        pad = torch.zeros(w, dtype=torch.bool)
        pad[k:] = True
        xs.append(torch.nn.functional.pad(x, (0, 0, 0, w - k)))
        ys.append(torch.nn.functional.pad(y, (0, 0, 0, w - k), value=float("nan")))
        pads.append(pad)
        ps.append(it["log_spq"])
        sts.append(it["style"] if train and random.random() > STYLE_DROP else n_styles)
    return (torch.stack(xs).to(device), torch.stack(ys).to(device),
            torch.stack(pads).to(device), torch.tensor(ps, device=device),
            torch.tensor(sts, device=device))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--eval_every", type=int, default=250)
    args = ap.parse_args()

    torch.manual_seed(1337)
    random.seed(1337)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train = torch.load(os.path.join(DATA, "train.pt"), weights_only=False)
    val = torch.load(os.path.join(DATA, "val.pt"), weights_only=False)
    global n_styles
    for k, it in enumerate(train):
        it["style"] = k
    n_styles = len(train)
    style_names = [it["id"].rsplit(".", 1)[0] for it in train]     # e.g. Chopin/Ballades/1/Ali01
    w = P.WINDOW
    val_w = windows(val, w)
    print(f"train {len(train)} performances, val {len(val)} ({len(val_w)} windows), device {device}")

    model = P.PerfNet(styles=n_styles, marks=True).to(device)
    print(f"PerfNet: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    warm = 200

    def lr_at(i):
        if i < warm:
            return args.lr * (i + 1) / warm
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (i - warm) / (args.steps - warm))))

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot, parts, n = 0.0, {}, 0
        for k in range(0, len(val_w), args.batch):
            chunk = val_w[k:k + args.batch]
            x, y, pad, ps, st = batch(val, len(chunk), w, device, train=False, fixed=chunk)
            with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                pred, pp = model(x, pad, st)
            l, pr = P.loss_fn(pred.float(), pp.float(), y, ps)
            tot += float(l) * len(chunk)
            for a, v in pr.items():
                parts[a] = parts.get(a, 0) + v * len(chunk)
            n += len(chunk)
        model.train()
        return tot / n, {a: v / n for a, v in parts.items()}

    best, bad, t0 = float("inf"), 0, time.time()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    for i in range(args.steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(i)
        x, y, pad, ps, st = batch(train, args.batch, w, device)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            pred, pp = model(x, pad, st)
        loss, _ = P.loss_fn(pred.float(), pp.float(), y, ps)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if i % args.eval_every == 0 or i == args.steps - 1:
            vl, parts = evaluate()
            mark = ""
            if vl < best:
                best, bad, mark = vl, 0, " * new best *"
                checkpoint.save({"model": model.state_dict(), "cfg": model.cfg, "step": i, "val": vl,
                            "feats": P.FEATS, "targets": P.TARGETS, "style_names": style_names}, OUT)
            else:
                bad += 1
            print(f"step {i:>5} | train {float(loss):.4f} | val {vl:.4f} | "
                  + " ".join(f"{a} {v:.3f}" for a, v in parts.items())
                  + f" | {time.time() - t0:.0f}s{mark}", flush=True)
            if bad >= 6:
                print("early stop: no improvement in 6 evals")
                break
    print(f"best val {best:.4f} -> {OUT}")


if __name__ == "__main__":
    main()
