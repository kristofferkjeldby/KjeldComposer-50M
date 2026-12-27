"""
The diffusion harmony model: an alternative to harmony.py's left-to-right planner.
It writes the same harmonic skeleton (per bar the bass step on beat 1, or none), but
sees the whole piece at once and fills it in over several rounds.

    python harmony_diffusion.py train                  # -> checkpoints/harmony_diffusion.safetensors
    python harmony_diffusion.py sample --form sonata72

How it works (masked / "fill in the blanks" diffusion, as in MaskGIT and MDLM):

  canvas   one slot per bar: the bass step 0..11 above the tonic, or 12 = no bass
           note on beat 1. Next to each slot the model is told (never asked) the
           bar's phrase position (Bar_ label), how many bars are left until the end,
           and the mode.
  training take a real skeleton, hide a random share of its slots (anywhere from
           almost none to all of them) and ask the model to fill the hidden ones in.
           It is bidirectional -- every slot sees every other slot, before and after
           -- so it learns how a bar fits between what comes before and after it.
  writing  start with every slot hidden except the waypoints (a form's cadences, and
           the V-I close). In each of ROUNDS rounds the model guesses all hidden
           slots; a share of the guesses is kept (more each round), the rest stay
           hidden for the next round, now with more of the piece to lean on.
           Waypoints are simply slots that are filled from the start.

Which guesses are kept: in random order (ORDER). Keeping the surest first (MaskGIT)
locks in the safest answers -- tonic, same bass as the neighbour -- early and they
breed: 61 % tonic / 56 % repeated bass vs the corpus's 31 % / 31 %. Random order
gives 29 % / 26 % and the bass motion closest to the corpus of all planners.

Unlike the left-to-right planner it cannot get key or time signature changes (the
canvas has no place for them) and needs the phrase labels in advance (forms give
them; otherwise 1..8 repeating). The piece's header (key, metre, tempo, mode) comes
from the left-to-right harmony model, as there.
"""

import argparse
import math
import os
import random
import sys
import time

import numpy as np
import torch

import checkpoint
import torch.nn as nn
import torch.nn.functional as F

import tokenizer as T

NONE, MASK = 12, 13                 # slot values: 0..11 step, 12 no bass note, 13 hidden
MAX_BARS = 256
MAX_LEFT = 32                       # bars-to-end embedding is capped here
WINDOW = 128                        # training crops longer pieces to this many bars
ROUNDS = 24
ORDER = "random"
REFINE = 0                          # refinement passes after the fill (see fill). OFF
                                    # redoing the least likely
                                    # bars swaps the unusual for the generic -- 4 passes raise
                                    # same-bass 32 -> 55 %, copied 8-bar runs 14 -> 51 %
KEY_LEAD = 4                        # bars refilled before / after a return in a picked key
REFINE_SHARE = 0.15                 # share of bars redone in the first pass
NB = T.ENDING_BARS


# ---------------------------------------------------------------- data
def canvas(skel):
    """A skeleton (harmony.skeleton ids) -> (steps, labels, mode) arrays."""
    steps, labels = [], []
    for i in skel[5:]:
        t = T.ITOS[i]
        if t.startswith("Bar_"):
            steps.append(NONE)
            labels.append(int(t[4:]))
        elif t.startswith("Deg_") and steps:
            steps[-1] = int(t[4:])
    return np.array(steps), np.array(labels), int(T.ITOS[skel[4]] == "Mode_minor")


def batch(items, rng, device, mask_rate=None):
    """Pieces -> (x, labels, left, mode, y) with a random share of slots hidden."""
    n = max(len(s) for s, _, _ in items)
    B = len(items)
    x = np.full((B, n), MASK, dtype=np.int64)
    y = np.full((B, n), -100, dtype=np.int64)
    lab = np.zeros((B, n), dtype=np.int64)
    left = np.zeros((B, n), dtype=np.int64)
    pad = np.ones((B, n), dtype=bool)
    mode = np.zeros(B, dtype=np.int64)
    for r, (s, l, m) in enumerate(items):
        k = len(s)
        rate = mask_rate if mask_rate is not None else rng.random()
        hide = rng.random(k) < max(rate, 1.0 / k)
        x[r, :k] = np.where(hide, MASK, s)
        y[r, :k] = np.where(hide, s, -100)
        lab[r, :k] = l
        left[r, :k] = np.minimum(np.arange(k)[::-1], MAX_LEFT - 1)
        pad[r, :k] = False
        mode[r] = m
    t = lambda a: torch.from_numpy(a).to(device)
    return t(x), t(lab), t(left), t(mode), t(pad), t(y)


def crop(item, rng):
    s, l, m = item
    if len(s) <= WINDOW:
        return item
    a = rng.integers(0, len(s) - WINDOW + 1)
    return s[a:a + WINDOW], l[a:a + WINDOW], m      # (bars-to-end is then window-relative)


# ---------------------------------------------------------------- model
class Denoiser(nn.Module):
    def __init__(self, n_layer=6, n_head=4, d=256, dropout=0.1):
        super().__init__()
        self.cfg = dict(n_layer=n_layer, n_head=n_head, d=d, dropout=dropout)
        self.step = nn.Embedding(MASK + 1, d)
        self.label = nn.Embedding(T.PHRASE + 1, d)
        self.left = nn.Embedding(MAX_LEFT, d)
        self.mode = nn.Embedding(2, d)
        self.pos = nn.Embedding(MAX_BARS, d)
        layer = nn.TransformerEncoderLayer(d, n_head, 4 * d, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, n_layer, enable_nested_tensor=False)   # (not used with norm_first)
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, NONE + 1)

    def forward(self, x, lab, left, mode, pad):
        pos = torch.arange(x.shape[1], device=x.device).clamp_max(MAX_BARS - 1)
        h = self.step(x) + self.label(lab) + self.left(left) + self.mode(mode)[:, None] + self.pos(pos)
        h = self.enc(h, src_key_padding_mask=pad)
        return self.head(self.ln(h))


# ---------------------------------------------------------------- training
def train(args):
    import harmony as H
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)
    rng = np.random.default_rng(1337)
    tr, va = H.load_skeletons(args.hymns)
    tr = [c for c in map(canvas, tr) if len(c[0]) >= 4]
    va = [c for c in map(canvas, va) if len(c[0]) >= 4]
    print(f"canvases: {len(tr)} train, {len(va)} val; median {int(np.median([len(c[0]) for c in tr]))} bars")
    model = Denoiser().to(device)
    print(f"model: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M parameters")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    bs, warm, every = 32, 200, 200
    vrng = np.random.default_rng(7)
    # fixed val batches at three hiding rates (a quarter, half, all but a few)
    val_batches = [(rate, [crop(c, vrng) for c in va[k:k + bs]], np.random.default_rng(k))
                   for rate in (0.25, 0.5, 0.9) for k in range(0, len(va), bs)]

    def lr_at(it):
        if it < warm:
            return args.lr * (it + 1) / warm
        r = min(1.0, (it - warm) / max(1, args.max_iters - warm))
        return args.lr / 10 + 0.5 * (1 + math.cos(math.pi * r)) * args.lr * 0.9

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot, n = 0.0, 0
        for rate, items, r in val_batches:
            x, lab, left, mode, pad, y = batch(items, np.random.default_rng(int(rate * 100)), device, rate)
            logits = model(x, lab, left, mode, pad)
            loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1), ignore_index=-100,
                                   reduction="sum")
            tot += loss.item()
            n += int((y != -100).sum())
        model.train()
        return tot / max(n, 1)

    best, best_it, stale, t0 = float("inf"), 0, 0, time.time()
    for it in range(args.max_iters + 1):
        if it % every == 0:
            vl = val_loss()
            note = ""
            if vl < best:
                best, best_it, stale, note = vl, it, 0, "* new best *"
                checkpoint.save({"model": model.state_dict(), "cfg": model.cfg, "iter": it, "best_val_loss": best,
                            "kind": "harmony_diffusion"}, args.out)
            else:
                stale += 1
                note = f"(no improvement {stale}/{args.patience})"
            print(f"[eval] step {it:5d} | val loss {vl:.4f} | best {best:.4f}@{best_it} | "
                  f"{time.time() - t0:.0f}s {note}", flush=True)
            if stale >= args.patience:
                break
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        items = [crop(tr[k], rng) for k in rng.integers(len(tr), size=bs)]
        x, lab, left, mode, pad, y = batch(items, rng, device)
        logits = model(x, lab, left, mode, pad)
        loss = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1), ignore_index=-100)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    print(f"done: best val {best:.4f} at step {best_it} -> {args.out}")


# ---------------------------------------------------------------- generation
def load(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = checkpoint.load(path, device)
    m = Denoiser(**ck["cfg"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


@torch.no_grad()
def fill(model, labels, mode, points, temperature=1.0, rounds=ROUNDS, seed=None, order=None,
         refine=REFINE, refine_share=REFINE_SHARE, ties=None, fit=None, keys=None):
    """
    Fill a canvas: labels (per bar), mode (0 major / 1 minor), points {bar index: step}
    fixed from the start. Returns the step per bar (NONE = no bass note).
    order: which hidden slots are filled each round -- "random" (as the model was
    trained: any slot can be hidden; keeps the variety of the corpus) or "confident"
    (the surest first, MaskGIT; tends to lock in the tonic and repeated bass notes).
    refine: refinement passes after the fill. Each pass scores every non-waypoint bar
    by hiding it alone and asking the model how likely its step is between its
    neighbours (in one batch); the least likely refine_share of the bars (shrinking
    each pass) are hidden again and refilled with the rest of the piece in view.
    ties: {bar: (source bar, shift, minor)} -- a return: never guessed itself, it takes the
    source bar's step (harmony.tie_step) as soon as that is filled.
    keys: harmony.key_returns -- returns in a key of the model's choice (shift None in
    ties). The rest of the piece is filled first; then each key is scored by how likely
    the model finds the theme's steps in it there, one key is drawn by those odds, and the
    KEY_LEAD free bars on either side are filled again, to lead into and out of it.
    Canvases longer than WINDOW (the longest the model was trained on; positions after it
    are untrained) are read in two overlapping windows, each used for its own half.
    fit: {bar: 12 log-odds} -- a given melody's pull on the bar's step (harmonize.py),
    added to the model's; such a bar always gets a step.
    """
    from harmony import tie_step
    ties = dict(ties or {})
    order = order or ORDER
    dev = next(model.parameters()).device
    gen = torch.Generator(device="cpu").manual_seed(seed if seed is not None else int(time.time() * 1000) % 2**31)
    n = len(labels)
    x = torch.full((1, n), MASK, dtype=torch.long)
    for b, v in points.items():
        if 0 <= b < n:
            x[0, b] = v
    lab = torch.tensor([labels])
    left = torch.tensor([[min(n - 1 - i, MAX_LEFT - 1) for i in range(n)]])
    md = torch.tensor([mode])
    pad = torch.zeros((1, n), dtype=torch.bool)

    bias = None
    if fit:
        bias = torch.zeros((n, MASK + 1))
        for b, f in fit.items():
            if 0 <= b < n:
                bias[b, :12] = torch.as_tensor(f, dtype=torch.float)
                bias[b, NONE:] = float("-inf")

    def run(xs):
        k = xs.shape[0]

        def read(a, b):
            return model(xs[:, a:b].to(dev), lab[:, a:b].expand(k, -1).to(dev), left[:, a:b].expand(k, -1).to(dev),
                         md.expand(k).to(dev), pad[:, a:b].expand(k, -1).to(dev)).float().cpu()
        if n <= WINDOW:
            out = read(0, n)
        else:
            assert n <= 2 * WINDOW, "too many bars for two windows"
            h = n // 2
            out = torch.cat([read(0, WINDOW)[:, :h], read(n - WINDOW, n)[:, h - (n - WINDOW):]], 1)
        return out + bias[:, :out.shape[-1]] if bias is not None else out

    def sync():
        for b, (src, shift, minor) in ties.items():
            if b < n and shift is not None and x[0, src] != MASK:
                v = int(x[0, src])
                x[0, b] = v if v == NONE else tie_step(v, shift, minor)

    tied = torch.zeros(n, dtype=torch.bool)
    tied[[b for b in ties if b < n]] = True

    def unmask(rounds):
        sync()
        hidden0 = int(((x[0] == MASK) & ~tied).sum())
        for r in range(rounds):
            hidden = ((x[0] == MASK) & ~tied).nonzero().flatten()
            if len(hidden) == 0:
                break
            probs = F.softmax(run(x)[0] / max(temperature, 1e-4), -1)
            guess = torch.multinomial(probs, 1, generator=gen).flatten()
            # cosine schedule: how many slots stay hidden after this round
            keep_hidden = int(math.floor(hidden0 * math.cos(math.pi / 2 * (r + 1) / rounds)))
            n_fill = max(1, len(hidden) - keep_hidden)
            if order == "random":
                pick = hidden[torch.randperm(len(hidden), generator=gen)]
            else:
                conf = probs.gather(1, guess[:, None]).flatten().log()
                conf = conf + temperature * -torch.log(-torch.log(torch.rand(n, generator=gen) + 1e-9) + 1e-9)
                pick = hidden[conf[hidden].argsort(descending=True)]
            for b in pick[:n_fill].tolist():
                x[0, b] = int(guess[b])
            sync()

    unmask(rounds)
    for start, src, nk, opts in keys or []:
        cand = x.repeat(len(opts), 1)
        want = torch.tensor([[v if v == NONE else tie_step(v, *o) for v in x[0, src:src + nk].tolist()]
                             for o in opts])
        lp = torch.zeros(len(opts))
        for j in range(nk):                        # the theme's bars one by one, the rest in view
            lp += F.log_softmax(run(cand)[:, start + j], -1).gather(1, want[:, j:j + 1]).flatten()
            cand[:, start + j] = want[:, j]
        o = opts[int(torch.multinomial(F.softmax(lp / max(temperature, 1e-4), -1), 1, generator=gen))]
        for j in range(nk):
            ties[start + j] = (src + j, *o)
        for b in [*range(start - KEY_LEAD, start), *range(start + nk, start + nk + KEY_LEAD)]:
            if 0 <= b < n and b not in points and b not in ties:
                x[0, b] = MASK
        unmask(max(2, rounds // 4))
    free = torch.tensor([b for b in range(n) if b not in points and b not in ties])
    for r in range(refine if len(free) else 0):
        xs = x.repeat(len(free), 1)
        xs[torch.arange(len(free)), free] = MASK          # each free bar hidden on its own
        lp = F.log_softmax(run(xs)[torch.arange(len(free)), free], -1)
        lp = lp.gather(1, x[0, free][:, None]).flatten()    # how likely is the step it has
        k = max(1, round(len(free) * refine_share * (1 - r / refine)))
        x[0, free[lp.argsort()[:k]]] = MASK
        unmask(max(2, rounds // 6))
    return x[0].tolist()


def plan(model, harm, bars, key=None, time_sig=None, tempo=None, mode=None, temperature=1.0,
         seed=None, keep_bars=0, form=None, refine=REFINE, fit=None):
    """Same interface and result as harmony.plan: (header dict, per-bar header ids)."""
    import harmony as H
    if form:
        bars = H.FORMS[form]["bars"]
    # the header (key, metre, tempo, mode): from the left-to-right harmony model, 0 bars
    hdr = H.header(harm, key, time_sig, tempo, mode, temperature, seed)
    points = H.form_points(form, hdr["mode"]) if form else {}
    points.setdefault(bars - 2, 7)
    points.setdefault(bars - 1, 0)
    labels = [b % T.PHRASE + 1 for b in range(bars)]
    ties = H.form_ties(form, hdr["mode"]) if form else {}
    steps = fill(model, labels, int(hdr["mode"] == "minor"), points, temperature, seed=seed, refine=refine,
                 ties=ties, fit=fit, keys=H.key_returns(form, hdr["mode"]) if form else None)
    out = []
    for b, (lab, st) in enumerate(zip(labels, steps)):
        h = [T.STOI[f"Bar_{lab}"]]
        if bars - b <= 4:
            h.append(T.STOI[f"End_{bars - b}"])
        if st != NONE:
            h.append(T.STOI[f"Deg_{st}"])
        out.append(h)
    return hdr, out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "sample"])
    ap.add_argument("--out", default="checkpoints/harmony_diffusion.safetensors")
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--max_iters", type=int, default=8000)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--form", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--hymns", action="store_true", help="also train on the PDMX songs' skeletons")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.cmd == "train":
        train(args)
    else:
        import harmony as H
        m = load(args.out)
        hdr, bars = plan(m, H.load("checkpoints/harmony.safetensors"), args.bars, seed=args.seed, form=args.form,
                         temperature=args.temperature)
        print(hdr)
        print("  ".join(" ".join(T.ITOS[i] for i in b) for b in bars))
