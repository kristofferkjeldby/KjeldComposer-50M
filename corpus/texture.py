"""
How hymn-like / non-pianistic is a piece? Per piece, from its tokens:

  plod   share of bars whose right hand moves only in beats: every RH onset on a
         beat and every RH note exactly one beat long
  beat   share of RH notes exactly one beat long
  chord  share of RH onsets that are chords (2+ notes: soprano + alto)
  block  share of bars in block-chord / chorale texture: every RH onset struck
         together with the left hand, and at least half of them RH chords
  homo   share of RH onsets struck together with a LH note (homorhythm)

    python -m corpus.texture               # per source, and the most chorale-like pieces
    python -m corpus.texture --generated   # also the last pieces in samples/generated

chorale(): the corpus filter (build_corpus.py). Hymn / chorale settings
(both hands striking chords together on every beat) are not pianistic, and the
composer copies their plodding quarter-note melodies: >= 70 % of RH onsets with the
left hand AND >= 25 % of RH notes exactly one beat long. Block-chord pieces that
move (Rachmaninoff, Chopin etudes) have few plain beat notes and stay.
"""
import collections, glob, json, os, sys
import numpy as np
import tokenizer as T

K = ("plod", "beat", "chord", "block", "homo")


def beat_of(time):
    n, d = time
    if d == 8 and n % 3 == 0 and n > 3:
        return 36                           # compound: dotted quarter
    return {2: 48, 4: 24, 8: 12, 16: 6}.get(d, 24)


def plod(ids):
    notes, meta = T.decode(ids)
    by_bar = collections.defaultdict(list)
    lh_pos = collections.defaultdict(set)
    for n in notes:
        if n["hand"] == "R":
            by_bar[n["bar"]].append(n)
        else:
            lh_pos[n["bar"]].add(n["pos"])
    bars = beats = rn = plodding = onsets = chords = block = homo = 0
    for bi, ns in by_bar.items():
        b = beat_of(meta["bars"][bi]["time"])
        bars += 1
        rn += len(ns)
        beats += sum(n["dur"] == b for n in ns)
        pos = collections.Counter(n["pos"] for n in ns)
        onsets += len(pos)
        n_ch = sum(c >= 2 for c in pos.values())
        chords += n_ch
        if len(pos) >= 2 and all(p % b == 0 for p in pos) and all(n["dur"] == b for n in ns):
            plodding += 1
        together = [p for p in pos if p in lh_pos[bi]]
        homo += len(together)
        if len(pos) >= 2 and len(together) == len(pos) and n_ch * 2 >= len(pos):
            block += 1
    return {"plod": plodding / max(bars, 1), "beat": beats / max(rn, 1), "chord": chords / max(onsets, 1),
            "block": block / max(bars, 1), "homo": homo / max(onsets, 1)}


CHORALE_HOMO, CHORALE_BEAT = 0.70, 0.25


def chorale(ids):
    t = plod(ids)
    return t["homo"] >= CHORALE_HOMO and t["beat"] >= CHORALE_BEAT


def row(name, rs):
    return f"{name:10s} {len(rs):6d}" + "".join(f"{np.mean([r[k] for r in rs]):7.1%}" for k in K)


if __name__ == "__main__":
    rows = []
    with open(os.path.join("data", "corpus", "corpus.jsonl"), encoding="utf8") as f:
        for line in f:
            p = json.loads(line)
            rows.append((p["source"], p["id"], p["title"], p.get("composer", ""), plod(p["tokens"])))
    print(f"{'source':10s} {'pieces':>6s}" + "".join(f"{k:>7s}" for k in K))
    for src in sorted({r[0] for r in rows}):
        print(row(src, [r[4] for r in rows if r[0] == src]))
    if "--generated" in sys.argv:
        gen = []
        for path in sorted(glob.glob(os.path.join("samples", "generated", "*.txt")))[-60:]:
            ids = [T.STOI[t] for t in open(path, encoding="utf8").read().split() if t in T.STOI]
            gen.append(plod(ids))
        print(row("generated", gen))
    print("\nmost chorale-like pieces:")
    for r in sorted(rows, key=lambda r: -r[4]["block"])[:25]:
        print(f"  block {r[4]['block']:4.0%} beat {r[4]['beat']:4.0%} {r[0]:8s} {r[3][:18]:18s} {r[2][:60]}")
