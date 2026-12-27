"""
The harmony model: writes a piece's harmonic skeleton -- per bar only its phrase
position, key / time signature changes and the bass step (the lowest left-hand note
on beat 1, relative to the tonic) -- for the composer and the cadence model to fill
out with notes (generate.compose(..., harmony=...)).

    python harmony.py train                           # -> checkpoints/harmony.safetensors
    python harmony.py train --cadence                 # -> checkpoints/harmony_cadence.safetensors
    python harmony.py sample --bars 32                # print a skeleton

Why a separate model: the composer picks each bar's bass step in one token at the
start of the bar, and in that single choice it leans on the safest answer (tonic)
far more than real music does -- the harmony becomes static. A model that sees only
the harmony learns its movement (cadences, sequences, modulations) directly, over
the whole piece: a 100-bar skeleton is ~250 tokens.

Skeleton tokens (the composer's own vocabulary and bar-header order):

    <bos> Key_-1 Time_3/4 Tempo_5 Mode_minor
    Bar_1 Deg_0  Bar_2 Deg_7  Bar_3 Key_2 Deg_0  Bar_4  Bar_5 End_4 Deg_5 ... <eos>

A bar without Deg_ has no left-hand note on beat 1. Tempo changes are left to the
composer. Train augments by moving every key signature by the same random amount
(the steps are relative to the tonic, so they stay valid).

Waypoints: before choosing, each bar is told the next harmonic goal --
Goal_s (the bass step a coming bar must have) and In_n (how many bars ahead, 0 =
this bar) -- inserted after Bar_ / End_:

    Bar_1 Goal_7 In_3 Deg_0  Bar_2 Goal_7 In_2 Deg_5  Bar_3 Goal_7 In_1 Deg_2
    Bar_4 Goal_7 In_0 Deg_7  Bar_5 Goal_0 In_3 ...

A left-to-right model cannot look ahead; this way it knows where it has to arrive
and learns how to get there (as the End_ countdown teaches it to close). In training
the waypoints are picked from each real skeleton (mostly phrase ends, at varying
distances; 15 % of skeletons get none, so it also writes freely) and Goal_/In_ are
given, never predicted (their loss is masked). At generation a form template
(FORMS: a 16-bar period, AABA song, ternary ABA, a 72- and a 144-bar sonata) gives the
waypoints and fixes the phrase labels; the bars in between are the model's.

The harmony cadence model (--cadence) is this model fine-tuned on the last 8 bars
of each skeleton after an Ending marker, as cadence_train.py does for the composer.
At generation the final two bars are fixed to a V-I close (Deg_7, Deg_0).

Sampling temperature 1.15 (generate.compose's default) gives skeletons whose bass
movement matches the corpus (tonic 26 % vs 28 %, same step as the bar
before 31 % vs 26-31 %, 3.8 different steps per 8 bars, as in the corpus); at 1.0
the plan leans on the tonic (34 % / 40 % / 3.2).
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

import checkpoint

import tokenizer as T
from model import GPT, GPTConfig

HEADER_KINDS = ("End_", "Key_", "Time_", "Deg_")
GOAL_KINDS = ("Goal_", "In_")
NB = T.ENDING_BARS
BLOCK = 1024
MAX_IN = 15                          # In_0 .. In_15: a goal further away is not shown yet
GAPS = [2, 3, 4, 4, 4, 4, 4, 5, 6, 7, 8, 8, 8, 8, 8, 10, 12, 12, 16]   # bars between waypoints
NO_GOALS = 0.15
GOAL_IDS = {T.STOI[t] for t in T.VOCAB if t.startswith(GOAL_KINDS)}

# Form templates: bar (1-based) -> bass step of a waypoint, (major, minor). Steps are
# semitones above the tonic: 0 I, 2 ii / V of V, 3 III, 4 iii, 5 IV, 7 V, 8 VI, 9 vi,
# 10 VII (V of III). Bars are labelled as 8-bar phrases from bar 1, with no key or
# time changes (so the steps keep their meaning). The last two bars are V-I anyway.
FORMS = {
    "period16": {
        "name": "Period (16 bars)", "bars": 16,
        "sections": {1: "Antecedent", 9: "Consequent"},
        "points": {1: (0, 0), 4: (7, 7), 8: (7, 7), 9: (0, 0), 12: (5, 5), 15: (7, 7), 16: (0, 0)},
        "returns": [(9, 1, 6, "same")],
    },
    "aaba32": {
        "name": "Song form AABA (32 bars)", "bars": 32,
        "sections": {1: "A", 9: "A", 17: "B", 25: "A"},
        "points": {1: (0, 0), 4: (7, 7), 8: (7, 7), 9: (0, 0), 12: (7, 7), 16: (0, 0),
                   17: (5, 3), 20: (9, 10), 24: (7, 7), 25: (0, 0), 28: (7, 7), 31: (7, 7), 32: (0, 0)},
        "returns": [(9, 1, 7, "same"), (25, 1, 6, "same")],
    },
    "ternary48": {
        "name": "Ternary ABA (48 bars)", "bars": 48,
        "sections": {1: "A", 17: "B", 33: "A"},
        "points": {1: (0, 0), 4: (7, 7), 8: (7, 7), 9: (0, 0), 12: (7, 7), 16: (0, 0),
                   17: (5, 3), 20: (0, 10), 24: (5, 3), 28: (2, 5), 32: (7, 7),
                   33: (0, 0), 36: (7, 7), 40: (7, 7), 41: (0, 0), 44: (5, 5), 47: (7, 7), 48: (0, 0)},
        "returns": [(33, 1, 14, "same")],
    },
    "sonata72": {
        "name": "Sonata form (72 bars)", "bars": 72,
        "sections": {1: "Exposition: theme 1", 9: "Transition", 17: "Theme 2", 25: "Development",
                     41: "Recapitulation: theme 1", 49: "Transition", 57: "Theme 2 (home key)",
                     65: "Coda"},
        "points": {1: (0, 0), 4: (7, 7), 8: (0, 0), 12: (9, 8), 16: (2, 10),       # half cadence: V of the new key
                   17: (7, 3), 20: (2, 10), 24: (7, 3),                          # theme 2 in V (III), cadence there
                   28: (9, 5), 32: (4, 8), 36: (5, 5), 38: (7, 7), 40: (7, 7),    # development, back to V
                   41: (0, 0), 44: (7, 7), 48: (0, 0), 52: (5, 5), 56: (7, 7),    # recapitulation, stays home
                   57: (0, 0), 60: (5, 5), 63: (7, 7), 64: (0, 0),
                   65: (0, 0), 68: (5, 5), 71: (7, 7), 72: (0, 0)},              # coda: the final V-I
        # the development opens with theme 1's head a fifth up (its texture back after
        # theme 2); the recapitulation brings both themes home, theme 2 whole -- the
        # cadence model then writes the coda freely
        "returns": [(25, 1, 4, "develop"), (41, 1, 8, "same"), (57, 17, 8, "dominant")],
        "themes": [(17, "dominant")],          # theme 2: the theme model writes it (in V / III)
    },
    # sonata72 with every part doubled. Each theme is stated twice (the
    # second time with a new ending), and the development brings back both: theme 1 at its
    # start, theme 2 halfway in a key the harmony model picks (kind "key", THEME_KEYS).
    # No waypoints in bars 57-64, so the plan is free to lead into that key.
    "sonata144": {
        "name": "Long sonata form (144 bars)", "bars": 144,
        "sections": {1: "Exposition: theme 1", 17: "Transition", 33: "Theme 2",
                     49: "Development: theme 1", 65: "Development: theme 2",
                     81: "Recapitulation: theme 1", 97: "Transition", 113: "Theme 2 (home key)",
                     129: "Coda"},
        "points": {1: (0, 0), 4: (7, 7), 8: (0, 0), 15: (7, 7), 16: (0, 0),
                   20: (5, 5), 24: (9, 8), 32: (2, 10),                          # half cadence: V of the new key
                   33: (7, 3), 36: (2, 10), 40: (7, 3), 47: (2, 10), 48: (7, 3),
                   76: (5, 5), 78: (7, 7), 80: (7, 7),                           # development, back to V
                   100: (5, 5), 104: (0, 0), 108: (5, 5), 112: (7, 7),
                   129: (0, 0), 132: (5, 5), 136: (0, 0),
                   137: (0, 0), 140: (5, 5), 143: (7, 7), 144: (0, 0)},
        "returns": [(9, 1, 6, "same"), (41, 33, 6, "same"), (49, 1, 8, "develop"), (65, 33, 8, "key"),
                    (81, 1, 16, "same"), (113, 33, 16, "dominant")],
        "themes": [(33, "dominant")],
    },
}


# Returns: (first bar, first source bar, bars, kind) -- the theme comes back. Those bars
# take the source bars' right hand (generate.compose forces it; the left hand is the
# composer's) and their harmony (tied in the planners). kind "same": unchanged;
# "develop": a theme comes back a fifth up (the development's start, in both modes);
# "dominant": a theme first heard in the dominant (minor: the relative major) comes
# back in the home key -- steps move down a fifth (minor: down a minor third), the
# melody with them (in minor also into the minor mode). The last two bars of a form
# are never a return (the V-I close).
# "key": a theme first heard in the dominant / relative major comes back in a key the
# harmony planner picks among THEME_KEYS (the closely related keys not used for it
# elsewhere), in that key's mode.
RETURN_SHIFT = {("same", "major"): 0, ("same", "minor"): 0,
                ("dominant", "major"): -7, ("dominant", "minor"): -3,
                ("develop", "major"): 7, ("develop", "minor"): 7}
# sections of forms that are not in FORMS, for saved pieces that name them (display only)
OLD_FORMS = {"sonata64": ("Sonata form (64 bars)",
                          {1: "Exposition: theme 1", 9: "Transition", 17: "Theme 2", 25: "Development",
                           41: "Recapitulation: theme 1", 49: "Transition", 57: "Theme 2 (home key)"})}


# step of the new tonic above the home tonic -> (mode, key signature: sharps added to home's)
THEME_KEYS = {"major": {2: ("minor", -1), 4: ("minor", 1), 5: ("major", -1), 9: ("minor", 0)},
              "minor": {5: ("minor", -1), 8: ("major", -1), 10: ("major", 1)}}
THEME2_TONIC = {"major": 7, "minor": 3}            # theme 2's tonic in the exposition
_MAJ = "Cb Gb Db Ab Eb Bb F C G D A E B F# C#".split()
_MIN = "Ab Eb Bb F C G D A E B F# C# G# D# A#".split()


def tie_step(v, shift, minor=None):
    """A source bar's step in its return: moved by shift; minor (the return's tonic as a
    step): into that minor mode, third and sixth lowered like the melody's (move_rh)."""
    v = (v + shift) % 12
    return (v - 1) % 12 if minor is not None and (v - minor) % 12 in (4, 9) else v


def form_ties(form, mode):
    """{bar index: (source bar index, step shift, minor tonic or None)} of a form's returns
    (0-based); see tie_step. Kind "key": shift None, the planner's choice (key_returns)."""
    out = {}
    for start, src, n, kind in FORMS[form].get("returns", []):
        for k in range(n):
            out[start - 1 + k] = (src - 1 + k, RETURN_SHIFT.get((kind, mode)),
                                  0 if kind == "dominant" and mode == "minor" else None)
    return out


def key_returns(form, mode):
    """The returns whose key the planner picks: [(first bar, first source bar, bars,
    [(shift, minor tonic or None) per key of THEME_KEYS])], 0-based."""
    opts = [((k - THEME2_TONIC[mode]) % 12, k if md == "minor" else None)
            for k, (md, _) in THEME_KEYS[mode].items()]
    return [(start - 1, src - 1, n, opts) for start, src, n, kind in FORMS[form].get("returns", [])
            if kind == "key"]


def picked_key(steps, start, src, mode):
    """The key a planner picked for a "key" return, from the steps per bar: (shift, minor
    tonic or None, key signature change, mode). The source's first bar is on its tonic (a
    waypoint), so the return's first step is the new tonic."""
    k = steps[start]
    md, sig = THEME_KEYS[mode][k]
    return (k - steps[src]) % 12, k if md == "minor" else None, sig, md


def key_name(sig, mode):
    sig = sig - 12 if sig > 7 else sig + 12 if sig < -7 else sig
    return f"{(_MIN if mode == 'minor' else _MAJ)[sig + 7]} {mode}"


def form_points(form, mode):
    """A form's waypoints as {bar index (0-based): step} for the mode (returns excluded:
    their steps come from the source bars)."""
    m = 1 if mode == "minor" else 0
    ties = form_ties(form, mode)
    return {b - 1: v[m] for b, v in FORMS[form]["points"].items() if b - 1 not in ties}


def skeleton(ids):
    """A piece's tokens -> its skeleton tokens (ids), header and <eos> included."""
    out, in_hdr = list(ids[:5]), False
    for i in ids[5:]:
        t = T.ITOS[i]
        if t.startswith("Bar_"):
            out.append(i)
            in_hdr = True
        elif in_hdr and t.startswith(HEADER_KINDS):
            out.append(i)
        elif in_hdr and t.startswith("Tempo_"):
            continue
        else:
            in_hdr = False
        if t == "<eos>":
            out.append(i)
            break
    return out


def bars_of(skel):
    """Skeleton ids -> list of per-bar header id lists (Bar_ first)."""
    out = []
    for i in skel:
        t = T.ITOS[i]
        if t.startswith("Bar_"):
            out.append([i])
        elif out and t.startswith(HEADER_KINDS):
            out[-1].append(i)
    return out


def add_goals(s, rng, none_p=NO_GOALS):
    """A skeleton with waypoints picked from its own bars, announced by Goal_/In_."""
    if rng.random() < none_p:
        return list(s)
    bars = bars_of(s)
    n = len(bars)
    lab = [int(T.ITOS[b[0]][4:]) for b in bars]
    deg = [next((int(T.ITOS[i][4:]) for i in b if T.ITOS[i].startswith("Deg_")), None) for b in bars]
    struct = {i for i in range(n) if deg[i] is not None and
              (lab[i] in (1, 4, 8) or i == n - 1 or (i + 1 < n and lab[i + 1] in (0, 1)))}
    anyb = {i for i in range(n) if deg[i] is not None}
    points, pos = [], -1
    while True:
        t = pos + (rng.randint(1, 8) if pos < 0 else rng.choice(GAPS))
        if t >= n:
            break
        pick = None
        for pool in (struct, anyb if rng.random() < 0.5 else ()):
            pick = next((t + d for d in (0, -1, 1, -2, 2) if t + d in pool and t + d > pos), None)
            if pick is not None:
                break
        if pick is None:
            pos = t
            continue
        points.append(pick)
        pos = pick
    out, j = list(s[:5]), 0
    for i, b in enumerate(bars):
        while j < len(points) and points[j] < i:
            j += 1
        k = 1 + (len(b) > 1 and T.ITOS[b[1]].startswith("End_"))
        g = []
        if j < len(points) and points[j] - i <= MAX_IN:
            g = [T.STOI[f"Goal_{deg[points[j]]}"], T.STOI[f"In_{points[j] - i}"]]
        out += b[:k] + g + b[k:]
    return out + [T.EOS]


def shift_keys(ids, off):
    if off == 0:
        return ids
    out = []
    for i in ids:
        t = T.ITOS[i]
        if t.startswith("Key_"):
            k = (int(t[4:]) + off + 6) % 12 - 6
            out.append(T.STOI[f"Key_{k}"])
        else:
            out.append(i)
    return out


def load_skeletons(hymns=False):
    """
    (train, val) skeletons of the corpus split (data/bin/splits.json).
    hymns: also train on the skeletons of the PDMX songs -- mostly hymns, left out
    of the composer's corpus for their choral texture, but their harmony (clean
    cadences and progressions) is fine; the harmony model never sees texture.
    """
    with open(os.path.join("data", "bin", "splits.json"), encoding="utf8") as f:
        sp = json.load(f)
    val_ids = {m["id"] for m in sp["val"]}
    train_ids = set(sp["train_ids"])
    train, val = [], []
    with open(os.path.join("data", "corpus", "corpus.jsonl"), encoding="utf8") as f:
        for line in f:
            p = json.loads(line)
            s = skeleton(T.add_endings(p["tokens"]))
            if p["id"] in val_ids:
                val.append(s)
            elif p["id"] in train_ids:
                train.append(s)
    if hymns:
        n = len(train)
        with open(os.path.join("data", "corpus", "corpus_v4.jsonl"), encoding="utf8") as f:
            for line in f:
                p = json.loads(line)
                if p["source"] == "songs":
                    train.append(skeleton(T.add_endings(p["tokens"])))
        print(f"+ {len(train) - n} song / hymn skeletons in train")
    return train, val


# ---------------------------------------------------------------- training examples
def example_full(s, rng):
    """A whole skeleton (or a window of a very long one) -> (x, y)."""
    if len(s) > BLOCK + 1:
        a = rng.randrange(5, len(s) - BLOCK + 5)
        state = {}
        for i in s[:a]:
            t = T.ITOS[i]
            for kind in ("Key_", "Time_"):
                if t.startswith(kind):
                    state[kind] = i
        hdr = [T.BOS, state.get("Key_", s[1]), state.get("Time_", s[2]), s[3], s[4]]
        seq = hdr + s[a:a + BLOCK + 1 - 5]
        mask_n = 5
    else:
        seq, mask_n = s, 0
    return seq, mask_n


def example_ending(s, rng, choice=None):
    """Context bars + Ending + the last NB bars; loss only after the marker."""
    bar_idx = [k for k, i in enumerate(s) if T.ITOS[i].startswith("Bar_")]
    if len(bar_idx) < NB + 4:
        return None
    es = bar_idx[-NB]
    starts = bar_idx[:len(bar_idx) - NB - 3]          # >= 4 bars of context
    c = choice if choice is not None else rng.random()
    a = starts[int(c * (len(starts) - 1) + 0.5)]
    seq = s[:5] + s[a:es] + [T.STOI["Ending"]] + s[es:]
    seq = seq[-(BLOCK + 1):] if len(seq) > BLOCK + 1 else seq
    return seq, seq.index(T.STOI["Ending"])


def to_batch(items, device):
    x = np.full((len(items), BLOCK), T.PAD, dtype=np.int64)
    y = np.full((len(items), BLOCK), -100, dtype=np.int64)
    for r, (seq, mask_n) in enumerate(items):
        n = len(seq) - 1
        x[r, :n] = seq[:-1]
        tgt = np.array(seq[1:])
        tgt[:mask_n] = -100
        tgt[np.isin(tgt, list(GOAL_IDS))] = -100     # waypoints are given, not predicted
        y[r, :n] = tgt
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def train(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1337)
    rng = random.Random(1337)
    tr, va = load_skeletons(args.hymns)
    print(f"skeletons: {len(tr)} train, {len(va)} val; median {int(np.median([len(s) for s in tr]))} tokens")
    if args.endings:
        init = checkpoint.load(args.init, device)
        config = init["config"]
        model = GPT(config).to(device)
        model.load_state_dict(init["model"])
        make = lambda s: example_ending(add_goals(shift_keys(s, rng.randrange(-5, 7)), rng), rng)
        val_items = [e for k, s in enumerate(va) for c in (0.0, 0.5, 1.0)
                     if (e := example_ending(add_goals(s, random.Random(k)), rng, c))]
        lr, max_iters, out = args.lr or 5e-5, args.max_iters or 1500, args.out or "checkpoints/harmony_cadence.safetensors"
    else:
        config = GPTConfig(vocab_size=len(T.VOCAB), block_size=BLOCK, n_layer=4, n_head=4, n_embd=256,
                           dropout=0.2, tied=True)
        model = GPT(config).to(device)
        make = lambda s: example_full(add_goals(shift_keys(s, rng.randrange(-5, 7)), rng), rng)
        val_items = [example_full(add_goals(s, random.Random(k)), random.Random(k)) for k, s in enumerate(va)]
        lr, max_iters, out = args.lr or 1e-3, args.max_iters or 6000, args.out or "checkpoints/harmony.safetensors"
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    bs, warm, every = 32, 100, 100

    def lr_at(it):
        if it < warm:
            return lr * (it + 1) / warm
        r = min(1.0, (it - warm) / max(1, max_iters - warm))
        return lr / 10 + 0.5 * (1 + math.cos(math.pi * r)) * lr * 0.9

    @torch.no_grad()
    def val_loss():
        model.eval()
        tot = n = 0
        for k in range(0, len(val_items), bs):
            x, y = to_batch(val_items[k:k + bs], device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
                _, loss = model(x, y)
            c = int((y != -100).sum())
            tot += loss.item() * c
            n += c
        model.train()
        return tot / max(n, 1)

    best, best_it, stale, t0 = float("inf"), 0, 0, time.time()
    model.train()
    for it in range(max_iters + 1):
        if it % every == 0:
            vl = val_loss()
            note = ""
            if vl < best:
                best, best_it, stale, note = vl, it, 0, "* new best *"
                checkpoint.save({"model": model.state_dict(), "config": config, "iter": it, "best_val_loss": best,
                            "vocab": T.VOCAB, "kind": "harmony_cadence" if args.endings else "harmony"}, out)
            else:
                stale += 1
                note = f"(no improvement {stale}/{args.patience})"
            print(f"[eval] step {it:5d} | val loss {vl:.4f} | best {best:.4f}@{best_it} | {time.time() - t0:.0f}s {note}",
                  flush=True)
            if stale >= args.patience:
                break
        for g in opt.param_groups:
            g["lr"] = lr_at(it)
        items = []
        while len(items) < bs:
            e = make(rng.choice(tr))
            if e is not None:
                items.append(e)
        x, y = to_batch(items, device)
        with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=device == "cuda"):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    print(f"done: best val {best:.4f} at step {best_it} -> {out}")


# ---------------------------------------------------------------- generation
@torch.no_grad()
def plan(harm, harm_end, bars, key=None, time_sig=None, tempo=None, mode=None, temperature=1.0,
         seed=None, keep_bars=0, form=None, force=True, fit=None, count=False):
    """
    A skeleton of `bars` bars: the harmony model writes bars - NB bars, the harmony
    cadence model (or the harmony model, if None) the final NB bars with the countdown
    and a V-I close. Returns (header dict, per-bar header token lists for the composer:
    Bar_, End_, Time_/Key_ changes, Deg_ -- no waypoint tokens).
    keep_bars: no key / time changes in the first bars (a melody opening).
    form: a FORMS name -- its bar count, phrase labels and waypoints; else free (the
    model picks labels and key / time changes; the only waypoints are the V-I close).
    force=False: the waypoints are announced (Goal_/In_) but not imposed, except the
    V-I close -- to measure how well the model aims by itself.
    count: bars numbered 1..8 over and over, as a form's are (else the model's own labels).

    fit: {bar index: 12 log-odds} -- a given melody's pull on each bar's step
    (harmonize.py), added to the model's odds; such a bar always gets a step.
    """
    import generate as G
    dev = harm.tok_emb.weight.device
    gen = torch.Generator().manual_seed(seed if seed is not None else int(time.time() * 1000) % 2**31)
    kind = lambda p: torch.tensor([t.startswith(p) for t in T.VOCAB], device=dev)
    M = {p: kind(p) for p in ("Key_", "Time_", "Tempo_", "Mode_", "Bar_", "Deg_")}
    M["Tempo_"][T.STOI["Tempo_0"]] = False
    if form:
        bars = FORMS[form]["bars"]
    body_bars = max(bars - NB, 1)
    goals = harm.config.vocab_size > T.STOI["In_15"]        # a model trained with waypoints

    deg_ids = torch.tensor([T.STOI[f"Deg_{s}"] for s in range(12)], device=dev)

    def pick(logits, allowed, bias=None):
        if bias is not None:
            logits = logits.clone()
            logits[deg_ids] += torch.as_tensor(bias, dtype=logits.dtype, device=dev)
        lg = logits.masked_fill(~allowed, float("-inf")) / max(temperature, 1e-4)
        return int(torch.multinomial(torch.softmax(lg, -1).cpu(), 1, generator=gen))

    run = G.Cached(harm)
    toks = [T.BOS]
    logits = run(toks)
    fixed = [f"Key_{key}" if key is not None else None, f"Time_{time_sig}" if time_sig else None,
             f"Tempo_{tempo}" if tempo else None, f"Mode_{mode}" if mode else None]
    for k, p in enumerate(("Key_", "Time_", "Tempo_", "Mode_")):
        nxt = T.STOI[fixed[k]] if fixed[k] else pick(logits, M[p])
        toks.append(nxt)
        logits = run([nxt])
    points = form_points(form, T.ITOS[toks[4]][5:]) if form else {}
    ties = form_ties(form, T.ITOS[toks[4]][5:]) if form else {}
    key_at = {a: (n, opts) for a, _, n, opts in key_returns(form, T.ITOS[toks[4]][5:])} if form else {}
    points.setdefault(bars - 2, 7)                          # the V-I close
    points.setdefault(bars - 1, 0)
    steps_of = []                                           # step per bar so far (None: none)

    out, label_next = [], None
    for b in range(bars):
        ending = b >= body_bars
        if b == body_bars:                                   # the ending: harmony cadence model
            ctx = toks[:5] + toks[5:][-(BLOCK - 5 - 6 * NB - 4):]
            if harm_end is not None:
                ctx = ctx + [T.STOI["Ending"]]
            run = G.Cached(harm_end or harm)
            logits = run(ctx)
            label_next = None
        if form or count:
            lab = T.STOI[f"Bar_{b % T.PHRASE + 1}"]
        elif ending:
            lab = T.STOI[f"Bar_{b - body_bars + 1}"]
        else:
            lab = label_next if label_next is not None else pick(logits, M["Bar_"])
        label_next = None
        hdr = [lab]
        if bars - b <= 4:
            hdr.append(T.STOI[f"End_{bars - b}"])
        goal = []
        nxt_p = min((p for p in points if p >= b), default=None)
        if goals and nxt_p is not None and nxt_p - b <= MAX_IN:
            goal = [T.STOI[f"Goal_{points[nxt_p]}"], T.STOI[f"In_{nxt_p - b}"]]
        toks += hdr + goal
        logits = run(hdr + goal)
        free = not form and not ending and b >= max(keep_bars, 1)
        stage = 0                                            # header order: Time_, Key_, Deg_
        while True:
            if b in key_at:                                  # a return in a key of the model's choice:
                n_k, opts = key_at.pop(b)                    # the odds of its first step, the new tonic
                first = steps_of[ties[b][0]]
                ok = torch.zeros_like(M["Deg_"])
                ok[[T.STOI[f"Deg_{tie_step(first, *o)}"] for o in opts]] = True
                k = int(T.ITOS[pick(logits, ok)][4:])
                o = next(o for o in opts if tie_step(first, *o) == k)
                ties.update({b + j: (ties[b + j][0], *o) for j in range(n_k)})
            if b in ties:                                    # a return: the source bar's step
                src, shift, minor = ties[b]
                if steps_of[src] is None:
                    break
                nxt = T.STOI[f"Deg_{tie_step(steps_of[src], shift, minor)}"]
            elif b in points and (force or b >= bars - 2):
                nxt = T.STOI[f"Deg_{points[b]}"]
            else:
                allowed = M["Deg_"] | M["Bar_"]               # a step, or none (next bar)
                if free and stage == 0:
                    allowed = allowed | M["Key_"]          # key changes; never metre changes
                if fit and b in fit:
                    allowed = M["Deg_"]                    # a melody bar: always a step
                nxt = pick(logits, allowed, fit.get(b) if fit else None)
            t = T.ITOS[nxt]
            if t.startswith("Bar_"):
                label_next = nxt if free else None
                break
            toks.append(nxt)
            hdr.append(nxt)
            logits = run([nxt])
            if t.startswith("Deg_"):
                break
            stage = 1 if t.startswith("Time_") else 2
        out.append(hdr)
        steps_of.append(next((int(T.ITOS[i][4:]) for i in hdr if T.ITOS[i].startswith("Deg_")), None))
    header = {"key": int(T.ITOS[toks[1]][4:]), "time": T.ITOS[toks[2]][5:],
              "tempo": int(T.ITOS[toks[3]][6:]), "mode": T.ITOS[toks[4]][5:]}
    return header, out


@torch.no_grad()
def header(harm, key=None, time_sig=None, tempo=None, mode=None, temperature=1.0, seed=None):
    """Only a piece's header (key, metre, tempo, mode), sampled as plan() does."""
    import generate as G
    dev = harm.tok_emb.weight.device
    gen = torch.Generator().manual_seed(seed if seed is not None else int(time.time() * 1000) % 2**31)
    run = G.Cached(harm)
    logits = run([T.BOS])
    toks = [T.BOS]
    fixed = [f"Key_{key}" if key is not None else None, f"Time_{time_sig}" if time_sig else None,
             f"Tempo_{tempo}" if tempo else None, f"Mode_{mode}" if mode else None]
    for k, p in enumerate(("Key_", "Time_", "Tempo_", "Mode_")):
        allowed = torch.tensor([t.startswith(p) and t != "Tempo_0" for t in T.VOCAB], device=dev)
        lg = logits.masked_fill(~allowed, float("-inf")) / max(temperature, 1e-4)
        nxt = T.STOI[fixed[k]] if fixed[k] else int(torch.multinomial(torch.softmax(lg, -1).cpu(), 1,
                                                                       generator=gen))
        toks.append(nxt)
        logits = run([nxt])
    return {"key": int(T.ITOS[toks[1]][4:]), "time": T.ITOS[toks[2]][5:],
            "tempo": int(T.ITOS[toks[3]][6:]), "mode": T.ITOS[toks[4]][5:]}


def load(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = checkpoint.load(path, device)
    m = GPT(ck["config"]).to(device)
    m.load_state_dict(ck["model"])
    m.eval()
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["train", "sample"])
    ap.add_argument("--cadence", "--endings", dest="endings", action="store_true")
    ap.add_argument("--init", default="checkpoints/harmony.safetensors")
    ap.add_argument("--out", default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--max_iters", type=int, default=None)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--form", choices=list(FORMS), default=None)
    ap.add_argument("--hymns", action="store_true", help="also train on the PDMX songs' skeletons")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    if args.cmd == "train":
        train(args)
    else:
        h = load("checkpoints/harmony.safetensors")
        hp = "checkpoints/harmony_cadence.safetensors" if os.path.exists("checkpoints/harmony_cadence.safetensors") else None
        he = load(hp) if hp else None
        header, bars = plan(h, he, args.bars, seed=args.seed, form=args.form, temperature=1.15)
        print(header)
        print("  ".join(" ".join(T.ITOS[i] for i in b) for b in bars))
