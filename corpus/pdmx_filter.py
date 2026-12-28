"""
Filter PDMX down to two-staff Classical/Romantic piano scores.

PDMX (Long et al., 2024) is ~254k public-domain / CC0 MuseScore scores.
Zenodo record: https://zenodo.org/records/15571083

Two stages:

  Stage 1 (metadata only, fast):
      python -m corpus.pdmx_filter
    Downloads PDMX.csv (225 MB) if missing, keeps rows that are
      - a single track with MIDI program 0 (piano) -- a two-staff piano
        part is ONE track in MuseScore, so this is the piano test
      - valid per PDMX, minus exact re-uploads (PDMX's own dedup via --pdmx-dedup)
      - not flagged with a license conflict (unless --allow-license-conflict)
      - by a composer on the list below (Classical/Romantic; Baroque only
        small teaching pieces)
      - at least --min-notes notes and --min-bars bars
    Writes data/pdmx/candidates.csv and prints a funnel + per-composer counts.

  Stage 2 (opens the actual scores):
      python -m corpus.pdmx_filter --check-staves
    Streams mxl.tar.gz (1.9 GB) from Zenodo without saving the whole archive
    (or reads a local copy via --mxl-tar), opens each candidate's MusicXML and
    keeps it only if it is exactly one part, two staves, each starting in
    treble or bass clef, piano-like instrument, and both hands actually play.
    Kept .mxl files are extracted to data/pdmx/mxl/..., and simple per-hand
    statistics are written to data/pdmx/pieces.csv (read by build_corpus.py).
"""

import argparse
import io
import os
import re
import sys
import tarfile
import unicodedata
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter

import pandas as pd
import requests

ZENODO = "https://zenodo.org/api/records/15571083/files/{}/content"
DATA_DIR = os.path.join("data", "pdmx")

# -----------------------------------------------------------------------------
# Composer list. name -> (era, regex patterns matched against normalized text:
# lowercase, accents stripped, punctuation turned into spaces).
# Distinctive surnames match alone; common surnames need a first name.
# Baroque (Bach, Handel, Scarlatti) is mostly contrapuntal, not melody-plus-
# accompaniment: only its small teaching pieces are kept (easy_baroque).

COMPOSERS = {
    # Classical era, roughly 1750-1820
    "Haydn":            ("classical", [r"\bhaydn\b"]),
    "Mozart":           ("classical", [r"\bmozart\b"]),
    "Clementi":         ("classical", [r"\bclementi\b"]),
    "Dussek":           ("classical", [r"\bdussek\b", r"\bdusik\b"]),
    "Kuhlau":           ("classical", [r"\bkuhlau\b"]),
    "Diabelli":         ("classical", [r"\bdiabelli\b"]),
    "Hummel":           ("classical", [r"\bhummel\b"]),
    "Beethoven":        ("classical", [r"\bbeethoven\b"]),
    # Romantic era, roughly 1810-1910
    "Czerny":           ("romantic", [r"\bczerny\b"]),
    "Field":            ("romantic", [r"\bjohn field\b"]),
    "Weber":            ("romantic", [r"\bvon weber\b", r"\bcarl maria\b"]),
    "Schubert":         ("romantic", [r"\bschubert\b"]),
    "Mendelssohn":      ("romantic", [r"\bmendelssohn\b", r"\bfanny hensel\b"]),
    "Chopin":           ("romantic", [r"\bchopin\b"]),
    "Schumann":         ("romantic", [r"\bschumann\b"]),
    "Liszt":            ("romantic", [r"\bliszt\b"]),
    "Alkan":            ("romantic", [r"\balkan\b"]),
    "Heller":           ("romantic", [r"\bstephen heller\b", r"\bstephan heller\b"]),
    "Burgmuller":       ("romantic", [r"\bburgmu e?ller\b", r"\bburgmueller\b", r"\bburgmuller\b"]),
    "Gurlitt":          ("romantic", [r"\bgurlitt\b"]),
    "Brahms":           ("romantic", [r"\bbrahms\b"]),
    "Franck":           ("romantic", [r"\bcesar franck\b"]),
    "Saint-Saens":      ("romantic", [r"\bsaint saens\b"]),
    "Bizet":            ("romantic", [r"\bbizet\b"]),
    "Smetana":          ("romantic", [r"\bsmetana\b"]),
    "Dvorak":           ("romantic", [r"\bdvorak\b"]),
    "Tchaikovsky":      ("romantic", [r"\btchaikovsk", r"\btschaikowsk", r"\bchaikovsk", r"\bcajkovsk", r"\btchaikowsk"]),
    "Mussorgsky":       ("romantic", [r"\bmussorgsk", r"\bmoussorgsk", r"\bmusorgsk"]),
    "Borodin":          ("romantic", [r"\bborodin\b"]),
    "Rimsky-Korsakov":  ("romantic", [r"\brimsky"]),
    "Grieg":            ("romantic", [r"\bgrieg\b"]),
    "Faure":            ("romantic", [r"\bgabriel faure\b", r"\bfaure\b"]),
    "Chaminade":        ("romantic", [r"\bchaminade\b"]),
    "Godard":           ("romantic", [r"\bbenjamin godard\b"]),
    "Moszkowski":       ("romantic", [r"\bmoszkowski\b"]),
    "Reinecke":         ("romantic", [r"\breinecke\b"]),
    "Gottschalk":       ("romantic", [r"\bgottschalk\b"]),
    "MacDowell":        ("romantic", [r"\bmacdowell\b", r"\bmac dowell\b"]),
    "Albeniz":          ("romantic", [r"\balbeniz\b"]),
    "Granados":         ("romantic", [r"\bgranados\b"]),
    "Elgar":            ("romantic", [r"\belgar\b"]),
    "Lyadov":           ("romantic", [r"\blyadov\b", r"\bliadov\b", r"\bliadoff\b"]),
    "Arensky":          ("romantic", [r"\barensky\b"]),
    "Sibelius":         ("romantic", [r"\bsibelius\b"]),
    "Rachmaninoff":     ("romantic", [r"\brachmanino"]),
    "Scriabin":         ("romantic", [r"\bscriabin\b", r"\bskryabin\b"]),
    # teaching repertoire (sonatinas, studies, children's pieces)
    "Turk":             ("classical", [r"\bturk\b", r"\btuerk\b"]),
    "Hassler":          ("classical", [r"\bhassler\b", r"\bhaessler\b"]),
    "Neefe":            ("classical", [r"\bneefe\b"]),
    "Attwood":          ("classical", [r"\battwood\b"]),
    "Pleyel":           ("classical", [r"\bpleyel\b"]),
    "Vanhal":           ("classical", [r"\bvanhal\b", r"\bwanhal\b"]),
    "Andre":            ("classical", [r"\banton andre\b"]),
    "Latour":           ("classical", [r"\blatour\b"]),
    "Steibelt":         ("classical", [r"\bsteibelt\b"]),
    "Cramer":           ("classical", [r"\bj b cramer\b", r"\bjohann baptist cramer\b"]),
    "Lemoine":          ("romantic", [r"\blemoine\b"]),
    "Duvernoy":         ("romantic", [r"\bduvernoy\b"]),
    "Bertini":          ("romantic", [r"\bbertini\b"]),
    "Kohler":           ("romantic", [r"\bkohler\b", r"\bkoehler\b"]),
    "Streabbog":        ("romantic", [r"\bstreabbog\b"]),
    "Beyer":            ("romantic", [r"\bferdinand beyer\b"]),
    "Le Couppey":       ("romantic", [r"\ble couppey\b"]),
    "Loeschhorn":       ("romantic", [r"\bloeschhorn\b", r"\bloschhorn\b"]),
    "Lack":             ("romantic", [r"\btheodore lack\b"]),
    "Spindler":         ("romantic", [r"\bspindler\b"]),
    "Lichner":          ("romantic", [r"\blichner\b"]),
    "Wohlfahrt":        ("romantic", [r"\bwohlfahrt\b"]),
    "Hunten":           ("romantic", [r"\bhunten\b", r"\bhuenten\b"]),
    "Behr":             ("romantic", [r"\bfranz behr\b"]),
    "Oesten":           ("romantic", [r"\boesten\b"]),
    "Ellmenreich":      ("romantic", [r"\bellmenreich\b"]),
    "Lange":            ("romantic", [r"\bgustav lange\b"]),
    "Merkel":           ("romantic", [r"\bgustav merkel\b"]),
    "Kullak":           ("romantic", [r"\bkullak\b"]),
    "Hanon":            ("romantic", [r"\bhanon\b"]),
    "Schmitt":          ("romantic", [r"\baloys schmitt\b"]),
    "Concone":          ("romantic", [r"\bconcone\b"]),
    "Gade":             ("romantic", [r"\bgade\b"]),
    "Kirchner":         ("romantic", [r"\btheodor kirchner\b"]),
    "Jensen":           ("romantic", [r"\badolf jensen\b"]),
    "Volkmann":         ("romantic", [r"\bvolkmann\b"]),
    "Glinka":           ("romantic", [r"\bglinka\b"]),
    "Maykapar":         ("romantic", [r"\bmaykapar\b", r"\bmaikapar\b"]),
    "Rebikov":          ("romantic", [r"\brebikov\b"]),
    # Baroque: only small teaching pieces, chosen by title (easy_baroque below)
    "Bach":             ("baroque", [r"\bbach\b"]),
    "Handel":           ("baroque", [r"\bhandel\b", r"\bhaendel\b"]),
    "Telemann":         ("baroque", [r"\btelemann\b"]),
    "Petzold":          ("baroque", [r"\bpetzold\b"]),
    "Purcell":          ("baroque", [r"\bpurcell\b"]),
    "Rameau":           ("baroque", [r"\brameau\b"]),
    "Couperin":         ("baroque", [r"\bcouperin\b"]),
    "Kuhnau":           ("baroque", [r"\bkuhnau\b"]),
    "Scarlatti":        ("baroque", [r"\bscarlatti\b"]),
    "Pachelbel":        ("baroque", [r"\bpachelbel\b"]),
    "Graupner":         ("baroque", [r"\bgraupner\b"]),
}

# A Baroque piece is kept only when its title marks it as an easy teaching piece
# (dances, little preludes, the Anna Magdalena notebook) and not as counterpoint.
EASY_BAROQUE = re.compile(
    r"\b(minuet\w*|menuet\w*|musette|marche?|marsch|polonai?s\w*|polonoise|gavott\w*|bourr\w*|"
    r"rigaudon|rigadoon|hornpipe|air|aria|little prelude\w*|short prelude\w*|kleine\w* pr\w*|"
    r"anna magdalena|notenbuch\w*|notebook|easy|beginner\w*|children|bwv 9[2-4]\d|bwv 999|bwv anh\w*)\b")
NOT_EASY = re.compile(
    r"\b(fug\w*|invention\w*|sinfonia\w*|toccata\w*|partita\w*|chaconne|passacaglia|variation\w*|"
    r"goldberg|concert\w*|overture|ouverture|fantasia|sonata|jazz\w*|viol\w*|guitar|gitarre|lute)\b")


def easy_baroque(row):
    text = " ".join(normalize(row.get(f)) for f in ("title", "song_name", "subtitle"))
    return bool(EASY_BAROQUE.search(text)) and not NOT_EASY.search(text)

_COMPILED = {name: [re.compile(p) for p in pats] for name, (_, pats) in COMPOSERS.items()}

# fields searched in priority order: the first field with a match decides
NAME_FIELDS = ["composer_name", "artist_name", "title", "subtitle", "song_name"]


def normalize(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace("ß", "ss")
    return re.sub(r"[^a-z0-9]+", " ", s)


def match_composer(row):
    """Return canonical composer name or None. Earliest match in the first matching field wins."""
    for field in NAME_FIELDS:
        text = normalize(row.get(field))
        if not text:
            continue
        best = None
        for name, regs in _COMPILED.items():
            for r in regs:
                m = r.search(text)
                if m and (best is None or m.start() < best[0]):
                    best = (m.start(), name)
        if best:
            return best[1]
    return None


def download(name, dest):
    if os.path.exists(dest):
        return
    print(f"downloading {name} ...")
    with requests.get(ZENODO.format(name), stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp = dest + ".part"
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        os.replace(tmp, dest)


# -----------------------------------------------------------------------------
# Stage 1

def stage1(args):
    csv_path = os.path.join(DATA_DIR, "PDMX.csv")
    download("PDMX.csv", csv_path)
    df = pd.read_csv(csv_path, low_memory=False)

    funnel = [("all scores", len(df))]

    def step(label, mask):
        nonlocal df
        df = df[mask]
        funnel.append((label, len(df)))

    step("single piano track", df["tracks"].astype(str) == "0")
    step("valid (PDMX all_valid)", df["subset:all_valid"] == True)
    if args.pdmx_dedup:
        # PDMX's own dedup; it also drops distinct pieces (e.g. separate Czerny exercises)
        step("PDMX deduplicated subset", df["subset:deduplicated"] == True)
    if not args.allow_license_conflict:
        step("no license conflict", df["license_conflict"] == False)
    step(f">= {args.min_notes} notes", df["n_notes"] >= args.min_notes)
    step(f">= {args.min_bars} bars", df["song_length.bars"] >= args.min_bars)
    if args.min_rating > 0:
        step(f"rating >= {args.min_rating}", (df["is_rated"] == True) & (df["rating"] >= args.min_rating))

    df = df.copy()
    df["composer"] = df.apply(match_composer, axis=1)
    step("Classical/Romantic composer", df["composer"].notna())
    df["era"] = df["composer"].map(lambda c: COMPOSERS[c][0])
    step("Baroque: easy teaching pieces only", (df["era"] != "baroque") | df.apply(easy_baroque, axis=1))
    # conservative dedup: same composer + identical note and bar count = re-upload.
    # Near-duplicates (different arrangements of Fur Elise) are kept here;
    # build_corpus.py removes them with a content-based check.
    df = df.sort_values("n_ratings", ascending=False)
    step("drop exact re-uploads", ~df.duplicated(["composer", "n_notes", "song_length.bars"]))

    print("\nFunnel:")
    for label, n in funnel:
        print(f"  {label:<30} {n:>8,}")

    print("\nBy era:")
    for era, n in df["era"].value_counts().items():
        print(f"  {era:<12} {n:>6,}")

    print("\nBy composer:")
    for name, n in df["composer"].value_counts().items():
        print(f"  {name:<18} {n:>6,}")

    print(f"\nTotal notes: {df['n_notes'].sum():,}  (median {int(df['n_notes'].median())} per piece)")

    out = df[["mxl", "composer", "era", "title", "composer_name", "artist_name", "genres",
              "rating", "n_ratings", "complexity", "n_notes", "song_length.bars",
              "license", "license_conflict"]]
    out_path = os.path.join(DATA_DIR, "candidates.csv")
    out.to_csv(out_path, index=False)
    print(f"\nwrote {len(out):,} rows to {out_path}")


# -----------------------------------------------------------------------------
# Stage 2

PIANO_NAME = re.compile(r"piano|klavier|pianoforte|fortepiano|clavier|keyboard", re.I)


def strip_ns(root):
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def inspect_mxl(data):
    """Return (ok, reason, stats) for one .mxl file's bytes."""
    try:
        z = zipfile.ZipFile(io.BytesIO(data))
        names = [n for n in z.namelist() if not n.startswith("META-INF") and n.endswith((".xml", ".musicxml"))]
        if not names:
            return False, "no xml", {}
        root = strip_ns(ET.fromstring(z.read(names[0])))
    except Exception:
        return False, "unreadable", {}

    if root.tag != "score-partwise":
        return False, "not partwise", {}
    parts = root.findall("part")
    if len(parts) != 1:
        return False, "not one part", {}

    sp = root.find("part-list/score-part")
    name = (sp.findtext("part-name") or "") if sp is not None else ""
    program = sp.findtext("midi-instrument/midi-program") if sp is not None else None
    if not (PIANO_NAME.search(name) or (not name.strip() and program in (None, "1"))):
        return False, "not piano", {}

    part = parts[0]
    staves = part.findtext("measure/attributes/staves")
    if staves != "2":
        return False, "not two staves", {}

    clefs = {}
    for clef in part.find("measure").iter("clef"):
        clefs[clef.get("number", "1")] = clef.findtext("sign")
    # Romantic pieces often start the left hand in treble clef, so allow any G/F combination
    if clefs.get("1") not in ("G", "F") or clefs.get("2") not in ("G", "F"):
        return False, "unusual clefs", {}

    # per-hand counts: notes, notes stacked in chords, distinct voices
    n = {1: 0, 2: 0}
    chord = {1: 0, 2: 0}
    voices = {1: set(), 2: set()}
    for note in part.iter("note"):
        if note.find("rest") is not None or note.find("grace") is not None:
            continue
        s = int(note.findtext("staff") or 1)
        if s not in n:
            continue
        n[s] += 1
        if note.find("chord") is not None:
            chord[s] += 1
        voices[s].add(note.findtext("voice") or "1")

    total = n[1] + n[2]
    if total == 0 or min(n[1], n[2]) < 0.1 * total:
        return False, "one hand (almost) silent", {}

    stats = {
        "measures": len(part.findall("measure")),
        "notes_rh": n[1],
        "notes_lh": n[2],
        # share of notes that sit on top of another note at the same time
        "chord_frac_rh": round(chord[1] / max(n[1], 1), 3),
        "chord_frac_lh": round(chord[2] / max(n[2], 1), 3),
        "voices_rh": len(voices[1]),
        "voices_lh": len(voices[2]),
    }
    return True, "ok", stats


def stage2(args):
    cand_path = os.path.join(DATA_DIR, "candidates.csv")
    if not os.path.exists(cand_path):
        sys.exit("run stage 1 first (python -m corpus.pdmx_filter)")
    cand = pd.read_csv(cand_path)
    wanted = {p.lstrip("./"): i for i, p in zip(cand.index, cand["mxl"])}
    print(f"checking {len(wanted):,} candidates")

    if args.mxl_tar:
        src = open(args.mxl_tar, "rb")
    else:
        print("streaming mxl.tar.gz from Zenodo (1.9 GB, nothing saved except kept files) ...")
        resp = requests.get(ZENODO.format("mxl.tar.gz"), stream=True, timeout=60)
        resp.raise_for_status()
        resp.raw.decode_content = True
        src = resp.raw

    reasons = Counter()
    rows = []
    seen = 0
    with tarfile.open(fileobj=src, mode="r|gz") as tar:
        for member in tar:
            if not member.isfile():
                continue
            key = member.name.lstrip("./")
            if key not in wanted:
                continue
            data = tar.extractfile(member).read()
            ok, reason, stats = inspect_mxl(data)
            reasons[reason] += 1
            seen += 1
            if ok:
                dest = os.path.join(DATA_DIR, key)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "wb") as f:
                    f.write(data)
                rows.append({"idx": wanted[key], **stats})
            if seen % 1000 == 0:
                print(f"  {seen:,}/{len(wanted):,} checked, {len(rows):,} kept")
    src.close()

    print("\nStaff check results:")
    for reason, k in reasons.most_common():
        print(f"  {reason:<28} {k:>6,}")
    missing = len(wanted) - seen
    if missing:
        print(f"  {'not found in archive':<28} {missing:>6,}")

    stats = pd.DataFrame(rows).set_index("idx")
    pieces = cand.join(stats, how="inner")
    out_path = os.path.join(DATA_DIR, "pieces.csv")
    pieces.to_csv(out_path, index=False)

    print("\nKept by era:")
    for era, k in pieces["era"].value_counts().items():
        print(f"  {era:<12} {k:>6,}")
    print("\nKept by composer:")
    for name, k in pieces["composer"].value_counts().items():
        print(f"  {name:<18} {k:>6,}")
    print(f"\nKept {len(pieces):,} pieces, {pieces['measures'].sum():,} measures, "
          f"{(pieces['notes_rh'] + pieces['notes_lh']).sum():,} notes")
    print(f"median chord share: right hand {pieces['chord_frac_rh'].median():.2f}, "
          f"left hand {pieces['chord_frac_lh'].median():.2f}")
    print(f"wrote {out_path}; scores in {os.path.join(DATA_DIR, 'mxl')}")


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-staves", action="store_true", help="run stage 2 on candidates.csv")
    ap.add_argument("--mxl-tar", help="local path to mxl.tar.gz instead of streaming from Zenodo")
    ap.add_argument("--allow-license-conflict", action="store_true",
                    help="keep scores PDMX flags with a license conflict")
    ap.add_argument("--pdmx-dedup", action="store_true",
                    help="also apply PDMX's own deduplicated subset (aggressive)")
    ap.add_argument("--min-notes", type=int, default=64)
    ap.add_argument("--min-bars", type=int, default=8)
    ap.add_argument("--min-rating", type=float, default=0.0,
                    help="if > 0, keep only rated scores with at least this rating (most scores are unrated)")
    args = ap.parse_args()

    os.makedirs(DATA_DIR, exist_ok=True)
    if args.check_staves:
        stage2(args)
    else:
        stage1(args)
