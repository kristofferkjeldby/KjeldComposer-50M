"""
Build the KjeldComposer corpus: tokenize every source, remove duplicates, group
related pieces for the train/val split, and record provenance for attribution.

Sources (fetched by fetch_sources.py into data/sources, PDMX by pdmx_filter.py):
  dcml      DCML corpora (EPFL), MuseScore editions as ms3 note tables     CC BY-NC-SA 4.0
  haydn     Haydn piano sonatas, Humdrum (Craig Sapp)                      CC BY-NC-SA 4.0
  chopin    Chopin first editions, Humdrum (NIFC)                          CC BY 4.0
  asap      ASAP dataset scores, MusicXML (Foscarin et al.)                CC BY-NC-SA 4.0
  pdmx      PDMX, public-domain / CC0 MuseScore uploads (Long et al.)      Public domain / CC0
  songs     PDMX piano arrangements of free songs (songs_filter.py)        Public domain / CC0
            -- left out (SKIP_SOURCES): mostly hymn settings, block chords in quarter
               notes, a texture the composer model copies
  lieder    OpenScore Lieder, voice + piano, melody into the right hand    CC0
  mutopia   Mutopia Project, LilyPond editions read from their score-MIDI  PD / CC BY / CC BY-SA
            (fetch_mutopia.py; no written markings except the tempo word; Classical and
            Romantic pieces, Baroque only small teaching pieces as for PDMX)

The same piece often appears in several sources (a Beethoven sonata in DCML, ASAP
and PDMX). Pieces are compared by their pitch 5-grams:
  containment >= DUP     -> duplicate, keep the one from the better source
  containment >= GROUP   -> related (e.g. an arrangement): same split group
Source priority (best first): dcml, haydn, chopin, asap, pdmx, mutopia, lieder, songs.

Chorale filter: pieces in hymn / chorale texture are dropped from every
source (texture.chorale: right hand struck with the left hand and moving in plain
beats), as not pianistic.

Output: data/corpus/corpus.jsonl, one piece per line, with
  id, source, license, composer, era, title, path, n_notes, n_tokens, group, tokens

  python -m corpus.build_corpus            (uses all CPU cores)
"""

import glob
import json
import os
import re
from collections import Counter, defaultdict
from multiprocessing import Pool

import pandas as pd

import tokenizer as T

SRC = os.path.join("data", "sources")
OUT_DIR = os.path.join("data", "corpus")
DUP, GROUP = 0.5, 0.2
NGRAM = 5
SKIP_SOURCES = {"songs"}
PRIORITY = {"dcml": 0, "haydn": 1, "chopin": 2, "asap": 3, "pdmx": 4, "mutopia": 5, "lieder": 6, "songs": 7}
MUTOPIA_ERAS = {"baroque": "baroque", "classical": "classical", "romantic": "romantic",
                "technique": "romantic"}      # Technique = exercises / studies

ERA = {
    "Haydn": "classical", "Mozart": "classical", "Beethoven": "classical",
    "Kozeluch": "classical", "J.C. Bach": "classical", "Clementi": "classical",
    "Schubert": "romantic", "Chopin": "romantic", "Schumann": "romantic", "Liszt": "romantic",
    "Brahms": "romantic", "Tchaikovsky": "romantic", "Dvorak": "romantic", "Grieg": "romantic",
    "Rachmaninoff": "romantic", "Medtner": "romantic", "Scriabin": "romantic",
    "Balakirev": "romantic", "Glinka": "romantic",
}

DCML = {   # repo -> composer
    "mozart_piano_sonatas": "Mozart", "beethoven_piano_sonatas": "Beethoven",
    "kozeluh_sonatas": "Kozeluch", "jc_bach_sonatas": "J.C. Bach",
    "chopin_mazurkas": "Chopin", "schumann_kinderszenen": "Schumann",
    "liszt_pelerinage": "Liszt", "dvorak_silhouettes": "Dvorak",
    "tchaikovsky_seasons": "Tchaikovsky", "grieg_lyric_pieces": "Grieg",
    "medtner_tales": "Medtner", "rachmaninoff_piano": "Rachmaninoff",
}

ASAP_COMPOSERS = {"Balakirev", "Beethoven", "Brahms", "Chopin", "Glinka", "Haydn", "Liszt",
                  "Mozart", "Rachmaninoff", "Schubert", "Schumann", "Scriabin"}

LICENSE = {"dcml": "CC BY-NC-SA 4.0", "haydn": "CC BY-NC-SA 4.0", "chopin": "CC BY 4.0",
           "asap": "CC BY-NC-SA 4.0"}


# -----------------------------------------------------------------------------
# Collect files

def kern_title(path):
    title = ""
    with open(path, encoding="utf8", errors="replace") as f:
        for line in f:
            if not line.startswith("!!"):
                break
            m = re.match(r"!!!(OTL|OPS|OMV)[^:]*:\s*(.*)", line)
            if m and m.group(2).strip():
                title += (" " if title else "") + m.group(2).strip()
    return title or os.path.basename(path)


def collect():
    items = []

    for repo, composer in DCML.items():
        for f in sorted(glob.glob(os.path.join(SRC, repo, "notes", "*.notes.tsv"))):
            name = os.path.basename(f).replace(".notes.tsv", "")
            items.append(dict(source="dcml", composer=composer, title=f"{repo}/{name}", path=f))

    for f in sorted(glob.glob(os.path.join(SRC, "haydn-piano-sonatas", "kern", "*.krn"))):
        items.append(dict(source="haydn", composer="Haydn", title=kern_title(f), path=f))

    # Chopin first editions: per opus, the primary first edition ("1"), solo piano only
    editions = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(SRC, "humdrum-chopin-first-editions", "kern", "*.krn"))):
        parts = os.path.basename(f)[:-4].split("-")
        if len(parts) < 3 or (len(parts) > 3 and not parts[3].isdigit()):
            continue                                  # chamber music part (-piano, -violino ...)
        editions[parts[0]].append((parts[1] != "1", parts[1], parts[2], f))
    for opus, eds in editions.items():
        best = min(eds)[:3]
        for e in eds:
            if e[:3] == best:
                items.append(dict(source="chopin", composer="Chopin", title=kern_title(e[3]), path=e[3]))

    for f in sorted(glob.glob(os.path.join(SRC, "asap-dataset", "*", "**", "xml_score.musicxml"),
                              recursive=True)):
        rel = os.path.relpath(f, os.path.join(SRC, "asap-dataset")).replace(os.sep, "/")
        composer = rel.split("/")[0]
        if composer in ASAP_COMPOSERS:
            items.append(dict(source="asap", composer=composer,
                              title=rel.rsplit("/", 1)[0], path=f))

    pieces = os.path.join("data", "pdmx", "pieces.csv")
    if os.path.exists(pieces):
        for r in pd.read_csv(pieces).itertuples(index=False):
            f = os.path.join("data", "pdmx", r.mxl.lstrip("./"))
            if os.path.exists(f):
                items.append(dict(source="pdmx", composer=r.composer, title=str(r.title), path=f,
                                  era=getattr(r, "era", None),
                                  license="Public domain" if r.license == "publicdomain" else "CC0 1.0"))

    # piano arrangements of free songs (songs_filter.py): melody over accompaniment
    songs = os.path.join("data", "pdmx", "songs.csv")
    if os.path.exists(songs):
        for r in pd.read_csv(songs, low_memory=False).itertuples(index=False):
            f = os.path.join("data", "pdmx", r.mxl.lstrip("./"))
            if os.path.exists(f):
                who = r.composer_name if isinstance(r.composer_name, str) else "Traditional"
                items.append(dict(source="songs", composer=who[:40], title=str(r.title), path=f, era="song",
                                  license="Public domain" if r.license == "publicdomain" else "CC0 1.0"))

    # OpenScore Lieder (CC0): voice + piano, the melody merged into the right hand
    # (tokenizer._merge_song); converted from MuseScore files to MusicXML (SOURCES.md)
    for f in sorted(glob.glob(os.path.join(SRC, "lieder", "mxl", "**", "*.mxl"), recursive=True)):
        rel = os.path.relpath(f, os.path.join(SRC, "lieder", "mxl")).replace(os.sep, "/")
        composer = rel.split("/")[0].split(",")[0].replace("_", " ")
        items.append(dict(source="lieder", composer=composer, title=rel.rsplit("/", 1)[0], path=f,
                          era="lied", license="CC0 1.0"))

    cat = os.path.join(SRC, "mutopia", "catalogue.csv")
    if os.path.exists(cat):
        from corpus.pdmx_filter import easy_baroque
        for r in pd.read_csv(cat, dtype=str).fillna("").itertuples(index=False):
            era = MUTOPIA_ERAS.get(r.style.strip().lower())
            if era is None or (era == "baroque" and not easy_baroque({"title": f"{r.title} {r.opus}"})):
                continue
            composer = re.sub(r"(?:[A-Z][a-z]?)+$", "", r.composer) or r.composer   # BeethovenLv -> Beethoven
            mids = [m for m in r.midi_files.split(";") if m]
            for m in mids:
                f = os.path.join(SRC, "mutopia", *r.folder.split("/"), m)
                if os.path.exists(f):
                    title = r.title + (f" ({os.path.splitext(m)[0]})" if len(mids) > 1 else "")
                    items.append(dict(source="mutopia", composer=composer, title=title, path=f,
                                      era=era, license=r.licence))

    items = [it for it in items if it["source"] not in SKIP_SOURCES]
    for it in items:
        it.setdefault("license", LICENSE.get(it["source"]))
        it["era"] = it.get("era") or ERA.get(it["composer"], "romantic" if it["source"] == "pdmx" else None)
    return items


# -----------------------------------------------------------------------------
# Tokenize (in parallel)

def work(item):
    import warnings
    warnings.filterwarnings("ignore")
    try:
        ids, stats = T.encode(item["path"])
    except T.TokenizeError as e:
        return {**item, "error": str(e)}
    except Exception as e:
        return {**item, "error": f"crash: {type(e).__name__}"}
    return {**item, "tokens": ids, "n_tokens": len(ids), "n_notes": stats["notes"]}


def fingerprint(ids):
    pitches = [i for i in ids if T.ITOS[i].startswith("Pitch_")]
    return {tuple(pitches[k:k + NGRAM]) for k in range(len(pitches) - NGRAM + 1)}


# -----------------------------------------------------------------------------

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    items = collect()
    print(f"{len(items)} files: " + ", ".join(f"{s} {n}" for s, n in Counter(i['source'] for i in items).items()))

    with Pool() as pool:
        done = []
        for k, r in enumerate(pool.imap_unordered(work, items, chunksize=4)):
            done.append(r)
            if (k + 1) % 250 == 0:
                print(f"  tokenized {k + 1}/{len(items)}")

    from corpus import texture
    for r in done:
        if "error" not in r and texture.chorale(r["tokens"]):
            r["error"] = "chorale texture (texture.chorale)"
    errors = Counter((r["source"], r["error"]) for r in done if "error" in r)
    ok = [r for r in done if "error" not in r]
    print(f"\ntokenized {len(ok)}/{len(items)}")
    for (s, e), n in sorted(errors.items()):
        print(f"  failed {s:<7} {e:<35} {n}")

    # --- dedup + grouping -----------------------------------------------------
    ok.sort(key=lambda r: (PRIORITY[r["source"]], -r["n_notes"]))
    fps = [fingerprint(r["tokens"]) for r in ok]
    parent = list(range(len(ok)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    index = defaultdict(list)            # n-gram -> pieces containing it (skip very common ones)
    for i, fp in enumerate(fps):
        for g in fp:
            index[g].append(i)
    dropped, dup_pairs = set(), []
    for i, fp in enumerate(fps):
        if not fp:
            continue
        shared = Counter()
        for g in fp:
            lst = index[g]
            if len(lst) <= 50:
                shared.update(j for j in lst if j > i)
        for j, n in shared.items():
            c = n / min(len(fp), len(fps[j]))     # containment of the smaller in the larger
            if c >= GROUP:
                parent[find(j)] = find(i)
            if c >= DUP and j not in dropped and i not in dropped:
                dropped.add(j)                   # j comes later = worse source / fewer notes
                dup_pairs.append((c, ok[i], ok[j]))

    kept = [r for k, r in enumerate(ok) if k not in dropped]
    groups = {}
    for k, r in enumerate(ok):
        if k not in dropped:
            r["group"] = groups.setdefault(find(k), len(groups))

    print(f"\nduplicates removed: {len(dropped)}")
    by = Counter((a["source"], b["source"]) for _, a, b in dup_pairs)
    for (a, b), n in by.most_common():
        print(f"  {b:<7} copy of {a:<7} {n}")
    print("  examples:")
    for c, a, b in sorted(dup_pairs, key=lambda x: x[0])[:: max(1, len(dup_pairs) // 8)][:8]:
        print(f"    {c:.2f}  [{b['source']}] {b['title'][:40]:<40}  =  [{a['source']}] {a['title'][:40]}")

    # --- write ----------------------------------------------------------------
    out_path = os.path.join(OUT_DIR, "corpus.jsonl")
    with open(out_path, "w", encoding="utf8") as f:
        for i, r in enumerate(kept):
            rec = {"id": i, **{k: r[k] for k in ("source", "license", "composer", "era", "title",
                                                   "path", "n_notes", "n_tokens", "group", "tokens")}}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    df = pd.DataFrame([{k: v for k, v in r.items() if k != "tokens"} for r in kept])
    lines = [f"Corpus: {len(df):,} pieces, {len(groups):,} split groups, "
             f"{df.n_notes.sum():,} notes, {df.n_tokens.sum():,} tokens", "",
             "By source:"]
    for s, g in df.groupby("source"):
        lines.append(f"  {s:<7} {len(g):>5} pieces {g.n_notes.sum():>10,} notes   {g.license.iloc[0] if g.license.nunique() == 1 else 'licence per piece (' + ', '.join(sorted(g.license.unique()))[:60] + '...)'}")
    lines += ["", "By era:"]
    for s, g in df.groupby("era"):
        lines.append(f"  {s:<10} {len(g):>5} pieces {g.n_notes.sum():>10,} notes")
    lines += ["", "By composer:"]
    for s, g in sorted(df.groupby("composer"), key=lambda x: -x[1].n_notes.sum()):
        lines.append(f"  {s:<16} {len(g):>5} pieces {g.n_notes.sum():>10,} notes")
    summary = "\n".join(lines)
    print("\n" + summary)
    with open(os.path.join(OUT_DIR, "summary.txt"), "w", encoding="utf8") as f:
        f.write(summary + "\n")
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
