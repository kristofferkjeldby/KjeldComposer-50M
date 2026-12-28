"""
Download the Mutopia Project's solo piano scores as score-MIDI (data/sources/mutopia).

  python -m corpus.fetch_mutopia

Mutopia (https://www.mutopiaproject.org) typesets public-domain music in LilyPond
and publishes each piece as LilyPond source, PDF and MIDI under Public Domain,
CC BY or CC BY-SA. There is no MusicXML, so the composer reads the MIDI that
LilyPond made from the score (tokenizer: .mid support): exact written rhythms,
one track per staff (= hand), key and time signatures.

Steps: walk the piano listing (make-table.cgi), read each piece's .rdf metadata,
keep pieces written for "Piano" alone, download the .mid (or -mids.zip) next to
the .rdf. Writes data/sources/mutopia/catalogue.csv (one row per piece: folder,
title, composer, opus, style, date, licence, source edition, maintainer) for the
attributions. Already downloaded pieces are skipped, so it can be re-run. Polite:
one request at a time with a short pause.
"""

import csv
import io
import os
import re
import time
import xml.etree.ElementTree as ET
import zipfile

import requests

SITE = "https://www.mutopiaproject.org"
OUT = os.path.join("data", "sources", "mutopia")
LISTING = SITE + "/cgibin/make-table.cgi?startat={}&Instrument=Piano"
NS = {"mp": "http://www.mutopiaproject.org/piece-data/0.1/",
      "rdf": "http://www.w3.org/1999/02/22-rdf-syntax-ns#"}
FIELDS = ["folder", "title", "composer", "opus", "for", "style", "date", "licence", "source",
          "maintainer", "id", "midi_files"]
PAUSE = 0.4

session = requests.Session()
session.headers["User-Agent"] = "KjeldComposer-research-fetcher/1.0 (non-commercial music research)"


def get(url, tries=3):
    for k in range(tries):
        try:
            r = session.get(url, timeout=60)
            time.sleep(PAUSE)
            if r.status_code == 200:
                return r
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(3 * (k + 1))
    return None


def solo_keyboard(instr):
    """'Piano', 'Harpsichord, Piano', 'Piano/Harpsichord/Clavichord': one player at a
    keyboard, piano among the options (no voice, other instruments or four hands)."""
    parts = {p.strip() for p in re.split(r"[,/]| or ", instr.lower()) if p.strip()}
    return "piano" in parts and parts <= {"piano", "harpsichord", "clavichord", "fortepiano", "pianoforte"}


def folders():
    """All piece folders in the piano listing."""
    out, start = [], 0
    while True:
        r = get(LISTING.format(start))
        if r is None:
            break
        found = re.findall(r'href="(https://www\.mutopiaproject\.org/ftp/[^"]+/)"', r.text)
        new = [f for f in dict.fromkeys(found) if f not in out]
        out += new
        print(f"  listing from {start}: {len(new)} pieces (total {len(out)})", flush=True)
        if f"startat={start + 10}&" not in r.text:
            break
        start += 10
    return out


def read_rdf(folder_url):
    r = get(folder_url)
    if r is None:
        return None
    rdfs = re.findall(r'href="([^"]+\.rdf)"', r.text)
    if not rdfs:
        return None
    rr = get(folder_url + rdfs[0])
    if rr is None:
        return None
    try:
        d = ET.fromstring(rr.content).find("rdf:Description", NS)
    except ET.ParseError:
        return None
    meta = {k: (d.findtext(f"mp:{k}", default="", namespaces=NS) or "").strip()
            for k in ("title", "composer", "opus", "for", "style", "date", "licence", "source",
                      "maintainer", "id", "midFile")}
    meta["rdf"] = rr.content
    return meta


def main():
    os.makedirs(OUT, exist_ok=True)
    cat_path = os.path.join(OUT, "catalogue.csv")
    done = {}
    if os.path.exists(cat_path):
        with open(cat_path, encoding="utf8") as f:
            done = {row["folder"]: row for row in csv.DictReader(f)}
    print("reading the piano listing ...")
    fl = folders()
    rows, skipped = list(done.values()), {}
    for k, url in enumerate(fl):
        rel = url.split("/ftp/", 1)[1].strip("/")
        if rel in done:
            continue
        meta = read_rdf(url)
        if meta is None:
            skipped["no metadata"] = skipped.get("no metadata", 0) + 1
            continue
        if not solo_keyboard(meta["for"]):
            skipped["not solo piano"] = skipped.get("not solo piano", 0) + 1
            continue
        r = get(url + meta["midFile"]) if meta["midFile"] else None
        if r is None:
            skipped["no midi"] = skipped.get("no midi", 0) + 1
            continue
        dest = os.path.join(OUT, *rel.split("/"))
        os.makedirs(dest, exist_ok=True)
        names = []
        if meta["midFile"].endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                for n in z.namelist():
                    if n.lower().endswith((".mid", ".midi")):
                        with open(os.path.join(dest, os.path.basename(n)), "wb") as f:
                            f.write(z.read(n))
                        names.append(os.path.basename(n))
        else:
            with open(os.path.join(dest, meta["midFile"]), "wb") as f:
                f.write(r.content)
            names.append(meta["midFile"])
        with open(os.path.join(dest, "piece.rdf"), "wb") as f:
            f.write(meta["rdf"])
        row = {k: meta.get(k, "") for k in FIELDS}
        row.update(folder=rel, midi_files=";".join(sorted(names)))
        rows.append(row)
        if len(rows) % 25 == 0:
            print(f"  {k + 1}/{len(fl)} checked, {len(rows)} solo piano pieces", flush=True)
            _write(cat_path, rows)
    _write(cat_path, rows)
    fetch_ly(rows)
    with open(os.path.join(OUT, "SOURCE.txt"), "w", encoding="utf8") as f:
        f.write("The Mutopia Project, https://www.mutopiaproject.org -- solo piano pieces, score-MIDI "
                "made by LilyPond from the typeset scores.\nLicences per piece (Public Domain, CC BY, "
                f"CC BY-SA): see catalogue.csv.\nDownloaded {time.strftime('%Y-%m-%d')} by fetch_mutopia.py\n")
    from collections import Counter
    print(f"\n{len(rows)} solo piano pieces; skipped: {skipped}")
    print("licences:", dict(Counter(r["licence"] for r in rows)))
    print("top composers:", Counter(r["composer"] for r in rows).most_common(25))


def fetch_ly(rows):
    """The LilyPond source of each piece (pickup length, tempo word: tokenizer._ly_info)."""
    n = 0
    for row in rows:
        dest = os.path.join(OUT, *row["folder"].split("/"))
        rdf = os.path.join(dest, "piece.rdf")
        if not os.path.exists(rdf) or any(f.endswith(".ly") for f in os.listdir(dest)):
            continue
        ly = (ET.parse(rdf).getroot().find("rdf:Description", NS).findtext("mp:lyFile", "", NS) or "").strip()
        if not ly:
            continue
        r = get(f"{SITE}/ftp/{row['folder']}/{ly}")
        if r is None:
            continue
        if ly.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                for name in z.namelist():
                    if name.endswith((".ly", ".ily")):
                        out = os.path.join(dest, os.path.basename(name))
                        with open(out if name.endswith(".ly") else out + ".ly", "wb") as f:
                            f.write(z.read(name))
        else:
            with open(os.path.join(dest, ly), "wb") as f:
                f.write(r.content)
        n += 1
        if n % 50 == 0:
            print(f"  LilyPond sources: {n}", flush=True)
    print(f"  LilyPond sources downloaded: {n}")


def _write(path, rows):
    with open(path, "w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
