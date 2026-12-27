"""
Harmony from a melody: which bass step (Deg_) fits a bar's melody.

A melody decides much of its harmony: a bar whose tune sits on G, B and D wants V, not
IV. The harmony planners (harmony.py, harmony_diffusion.py) choose each bar's step from
the harmony model; with a melody given (a user's melody, the melody model's), plan(...,
fit=...) adds this module's score to the model's odds, so the plan follows the tune.

The score is learned from the corpus (train split): for each bar, its step and its
melody -- the top right-hand note at each onset, weighted by duration, beat 1 counted
double -- give P(melody pitch class | step, mode), relative to the tonic. A bar's score
for step s is the weighted sum of log P(pc | s) over its melody, minus the same for an
average step (so it only says how much better or worse s fits than usual).

  python harmonize.py build            # -> checkpoints/melody_fit.json (+ held-out test)
"""

import json
import math
import os
import sys

import numpy as np

import tokenizer as T

FIT_PATH = os.path.join("checkpoints", "melody_fit.json")
BEAT1 = 2.0                        # weight of a melody note on beat 1
SMOOTH = 0.5                       # add-k smoothing of the counts


def melody_of(notes, meta):
    """Per bar: [(pitch class relative to the tonic, weight)] of the melody (top
    right-hand note at each onset), and the bar's step (or None)."""
    mode = meta.get("mode") or "major"
    by_on = {}
    for n in notes:
        if n["hand"] == "R":
            k = (n["bar"], n["start"])
            if k not in by_on or n["pitch"] > by_on[k]["pitch"]:
                by_on[k] = n
    out = [[] for _ in meta["bars"]]
    for (b, _), n in by_on.items():
        bar = meta["bars"][b]
        w = min(n["dur"], bar["length"]) / T.TPQ * (BEAT1 if n["pos"] == 0 else 1.0)
        out[b].append(((n["pitch"] - T.tonic(bar.get("key", 0), mode)) % 12, w))
    return out, [b.get("deg") for b in meta["bars"]], mode


def score(melody, table, mode):
    """A bar's melody -> 12 log-odds, one per step (0 = fits as well as an average step)."""
    lp = np.log(np.array(table[mode]))                       # [step][pc]
    s = np.zeros(12)
    for pc, w in melody:
        col = lp[:, pc]
        s += w * (col - col.mean())
    return s


def fit(melody_bars, mode, table=None, weight=1.0):
    """{bar index: 12 log-odds} for the bars that have melody notes."""
    table = table or load()
    return {b: weight * score(m, table, mode) for b, m in enumerate(melody_bars) if m}


_table = None


def load(path=FIT_PATH):
    global _table
    if _table is None:
        with open(path, encoding="utf8") as f:
            _table = json.load(f)
    return _table


def from_tokens(ids):
    """Melody bars of a token list (prompt bars or a whole piece)."""
    notes, meta = T.decode(ids)
    return melody_of(notes, meta)


def build():
    sp = json.load(open(os.path.join("data", "bin", "splits.json"), encoding="utf8"))
    test_ids = {m["id"] for m in sp["val"] + sp["test"]}
    counts = {m: np.full((12, 12), SMOOTH) for m in ("major", "minor")}
    test = []
    for line in open(os.path.join("data", "corpus", "corpus.jsonl"), encoding="utf8"):
        p = json.loads(line)
        ids = [t if isinstance(t, int) else T.STOI[t] for t in p["tokens"]]
        mel, degs, mode = from_tokens(ids)
        if p["id"] in test_ids:
            test.append((mel, degs, mode))
            continue
        for m, d in zip(mel, degs):
            if d is None:
                continue
            for pc, w in m:
                counts[mode][d, pc] += w
    table = {m: (c / c.sum(1, keepdims=True)).tolist() for m, c in counts.items()}
    os.makedirs(os.path.dirname(FIT_PATH), exist_ok=True)
    with open(FIT_PATH, "w", encoding="utf8") as f:
        json.dump(table, f)
    print(f"-> {FIT_PATH}")
    # held-out: how often is the real step the best-fitting one, or among the best 3?
    prior = {m: c.sum(1) / c.sum() for m, c in counts.items()}
    hit1 = hit3 = base = n = 0
    for mel, degs, mode in test:
        for m, d in zip(mel, degs):
            if d is None or not m:
                continue
            s = score(m, table, mode) + np.log(prior[mode])
            order = np.argsort(-s)
            hit1 += order[0] == d
            hit3 += d in order[:3]
            base += d == int(np.argmax(prior[mode]))
            n += 1
    print(f"held-out bars: {n:,}; real step = best fit {hit1 / n:.1%}, in best 3 {hit3 / n:.1%} "
          f"(always the most common step: {base / n:.1%})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf8")
    if sys.argv[1:] == ["build"]:
        build()


MAJ = [0, 2, 4, 5, 7, 9, 11]
MIN = [0, 2, 3, 5, 7, 8, 10]


def chord(step, mode):
    """Pitch classes (relative to the tonic) of the diatonic triad on a bass step; V
    (and in minor the raised-3rd V) with its 7th."""
    if mode == "minor" and step == 7:
        return {7, 11, 2, 5}
    sc = MAJ if mode == "major" else MIN
    if step not in sc:
        return {step, (step + 4) % 12, (step + 7) % 12}
    i = sc.index(step)
    out = {sc[i], sc[(i + 2) % 7], sc[(i + 4) % 7]}
    if step == 7:
        out.add(5)
    return out


SCALES = {"major": set(MAJ), "minor": set(MIN) | {9, 11}}      # minor: raised 6th / 7th too


def leading(ids, mode):
    """Chromatic leading tones of a melody: a scale-foreign note that rises a semitone to
    its goal (F sharp - G in C major; goals with a diminished triad left out). Two
    {bar index: 12 flags (0 / 1)} of the bass steps such a bar asks for: goal -- the bar
    holding the goal wants the goal's own chord, its root in the bass; lead -- a leading
    tone whose goal only comes in the next bar wants that chord's dominant (the
    dominant's root, or the leading tone itself, in the bass)."""
    notes, meta = T.decode(ids)
    top = {}
    for n in notes:
        if n["hand"] == "R":
            k = (n["bar"], n["start"])
            if k not in top or n["pitch"] > top[k]["pitch"]:
                top[k] = n
    mel = [top[k] for k in sorted(top)]
    sc, goal_bars, lead_bars = SCALES[mode], {}, {}
    for a, c in zip(mel, mel[1:]):
        t = T.tonic(meta["bars"][a["bar"]].get("key", 0), mode)
        lt, goal = (a["pitch"] - t) % 12, (c["pitch"] - t) % 12
        if lt in sc or c["pitch"] - a["pitch"] != 1 or c["bar"] - a["bar"] not in (0, 1):
            continue
        if goal == (11 if mode == "major" else 2) or goal not in sc:
            continue
        goal_bars.setdefault(c["bar"], np.zeros(12))[goal] = 1.0
        if c["bar"] != a["bar"]:
            lead_bars.setdefault(a["bar"], np.zeros(12))[[(goal + 7) % 12, lt]] = 1.0
    return goal_bars, lead_bars
