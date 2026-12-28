"""
Turn data/corpus/corpus.jsonl into training files:

  data/bin/train.bin   uint16 token ids, pieces concatenated (<bos> ... <eos> each)
  data/bin/val.bin
  data/bin/test.bin
  data/bin/meta.json   vocabulary, special ids, sizes, settings
  data/bin/splits.json which pieces are in which split (for evaluation scripts)

Split: by work *group* (build_corpus.py puts arrangements/near-copies of the
same work in one group), so no version of a val/test piece is seen in training.
Train is augmented with every transposition (-6..+5 semitones) that stays on
the piano; val/test are kept in the original key so their loss is comparable.

  python -m corpus.prepare [--val 0.05] [--test 0.05] [--seed 1337]
"""

import argparse
import json
import os
import random
from collections import Counter, defaultdict

import numpy as np

import tokenizer as T

CORPUS = os.path.join("data", "corpus", "corpus.jsonl")
OUT_DIR = os.path.join("data", "bin")
SHIFTS = range(-6, 6)


def split_groups(pieces, val_frac, test_frac, seed):
    """Assign whole groups to val/test until each holds ~frac of all tokens."""
    groups = defaultdict(list)
    for p in pieces:
        groups[p["group"]].append(p)
    order = sorted(groups)
    random.Random(seed).shuffle(order)
    total = sum(p["n_tokens"] for p in pieces)
    split, filled = {}, Counter()
    for g in order:
        size = sum(p["n_tokens"] for p in groups[g])
        if filled["val"] + size <= val_frac * total:
            name = "val"
        elif filled["test"] + size <= test_frac * total:
            name = "test"
        else:
            name = "train"
        filled[name] += size
        for p in groups[g]:
            split[p["id"]] = name
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--test", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    with open(CORPUS, encoding="utf8") as f:
        pieces = [json.loads(line) for line in f]
    print(f"{len(pieces):,} pieces from {CORPUS}")
    for p in pieces:                       # End_4..End_1 countdown (no-op if already there)
        p["tokens"] = T.add_next(T.add_endings(p["tokens"]))     # + Next_ look-ahead
        p["n_tokens"] = len(p["tokens"])

    split = split_groups(pieces, args.val, args.test, args.seed)

    seqs = {"train": [], "val": [], "test": []}
    n_keys = Counter()
    for p in pieces:
        s = split[p["id"]]
        if s == "train":
            for shift in SHIFTS:
                t = p["tokens"] if shift == 0 else T.transpose(p["tokens"], shift)
                if t is not None:
                    seqs[s].append(t)
                    n_keys[p["id"]] += 1
        else:
            seqs[s].append(p["tokens"])

    # shuffle so the 12 transpositions of a piece are not neighbours in the file
    random.Random(args.seed).shuffle(seqs["train"])

    os.makedirs(OUT_DIR, exist_ok=True)
    sizes = {}
    for s, lst in seqs.items():
        arr = np.fromiter((i for seq in lst for i in seq), dtype=np.uint16)
        arr.tofile(os.path.join(OUT_DIR, f"{s}.bin"))
        sizes[s] = int(arr.size)

    # how long is a piece / a bar? (helps choosing block_size)
    bar_ids = {T.STOI[f"Bar_{i}"] for i in range(T.PHRASE + 1)}
    per_piece = np.array([p["n_tokens"] for p in pieces])
    per_bar = np.array([p["n_tokens"] / max(1, sum(i in bar_ids for i in p["tokens"])) for p in pieces])

    meta = {
        "vocab_size": len(T.VOCAB),
        "itos": T.VOCAB,
        "bos_id": T.BOS, "eos_id": T.EOS, "pad_id": T.PAD,
        "ticks_per_quarter": T.TPQ,
        "dtype": "uint16",
        "tokens": sizes,
        "pieces": {s: sum(1 for v in split.values() if v == s) for s in ("train", "val", "test")},
        "train_transpositions": list(SHIFTS),
        "seed": args.seed,
        "corpus": CORPUS,
    }
    with open(os.path.join(OUT_DIR, "meta.json"), "w", encoding="utf8") as f:
        json.dump(meta, f, indent=1)

    with open(os.path.join(OUT_DIR, "splits.json"), "w", encoding="utf8") as f:
        json.dump({s: [{"id": p["id"], "composer": p["composer"], "title": p["title"], "source": p["source"]}
                       for p in pieces if split[p["id"]] == s] for s in ("val", "test")}
                  | {"train_ids": [p["id"] for p in pieces if split[p["id"]] == "train"]},
                  f, ensure_ascii=False, indent=1)

    print(f"\nvocab {len(T.VOCAB)}")
    for s in ("train", "val", "test"):
        comp = Counter(p["composer"] for p in pieces if split[p["id"]] == s)
        print(f"  {s:<5} {meta['pieces'][s]:>5} pieces  {sizes[s]:>12,} tokens"
              + (f"  (avg {np.mean(list(n_keys.values())):.1f} keys per piece)" if s == "train" else "")
              + ("" if s == "train" else "   " + ", ".join(f"{c} {n}" for c, n in comp.most_common(6))))
    print(f"\ntokens per piece: median {int(np.median(per_piece)):,}, "
          f"10%-90% {int(np.percentile(per_piece, 10)):,}-{int(np.percentile(per_piece, 90)):,}")
    print(f"tokens per bar:   median {np.median(per_bar):.0f}, 90% {np.percentile(per_bar, 90):.0f}")
    for block in (1024, 2048, 4096):
        print(f"  block_size {block}: ~{block / np.median(per_bar):.0f} bars of context")
    print(f"\nwrote {OUT_DIR}/train.bin, val.bin, test.bin, meta.json, splits.json")


if __name__ == "__main__":
    main()
