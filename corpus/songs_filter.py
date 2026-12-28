"""
Piano arrangements of songs from PDMX: a clear right-hand melody over a left-hand
accompaniment (data/pdmx/songs.csv, used by build_corpus.py as source "songs").

    python -m corpus.songs_filter            # stage 1 (metadata), stage 2 (scores), cleanup

Copyright: PDMX uploads are marked public domain / CC0 by their uploaders, but an
arrangement of a song is still covered by the song's own copyright. So only songs
whose melodies are free are kept: folk / traditional / anonymous songs, hymns and
gospel songs (mostly 19th century), carols, lieder, old popular songs and rags --
and anything film / game / anime / pop / rock / cover is excluded, as are the
modern songwriters found by reading the kept list (MODERN_NAMES, MODERN_TITLES).

Stage 1 (PDMX.csv): one piano track, no licence conflict, PDMX-deduplicated, and
song-like by title / tags / genre / names (SONG) but not modern (MODERN).
Stage 2 (mxl.tar.gz): exactly one part, two staves, both hands play (pdmx_filter's
inspect_mxl) -- most folk uploads are a bare melody on one staff and drop out here.
Cleanup: >= 8 bars, at most 2 arrangements per title, not already in pieces.csv.
"""

import collections
import os
import re
import sys
import tarfile

import pandas as pd

DATA = os.path.join("data", "pdmx")

SONG = re.compile(r"\bfolk|traditional|\btrad\b|hymn|carol|christmas|noel|lullaby|wiegenlied|\blied\b|\bsong\b|"
                  r"songs|ballad|chanson|canci|volkslied|spiritual|gospel|piewnik|pie[sś]ni|muzykawokalna|"
                  r"copyrightfreeoldjazz|creolejazz|ragtime|patriotic|anthem|national|children|nursery|"
                  r"kinderlied|polka|march")
MODERN = re.compile(r"anime|disney|undertale|nintendo|videogame|video game|pokemon|zelda|mario|minecraft|"
                    r"soundtrack|\bost\b|movie|film|cover|pop\b|rock|metal|hiphop|rap\b|game of thrones|"
                    r"gameofthrones|ghibli|naruto|toby ?fox|marvel|star wars|harry potter|beatles|queen|"
                    r"coldplay|taylor swift|billie|adele|ed sheeran|imagine dragons|einaudi|yiruma|hisaishi|"
                    r"zimmer|williams|kpop|bts|blackpink|fnaf|meme|electronic|dubstep|edm")
# found by reading the stage-2 list: 20th-century songwriters (still in copyright),
# game / cartoon music, modern worship songs, and two Nazi-era songs
MODERN_NAMES = re.compile(
    r"simon & garfunkel|leonard cohen|mariah carey|irving berlin|gene autry|johnny marks|john denver|"
    r"gershwin|guaraldi|shearing|louis armstrong|kirk franklin|bethel music|lumineers|passenger|"
    r"lucio dalla|paolo conte|carosone|rupert holmes|rosenstock|bruno major|rusty cage|miracle musical|"
    r"refreshments|the solids|emmylou|freddie|murcury|luar na lubre|amaia|iklim|joseph m\. martin|"
    r"lillenas|sergio ortega|horst wessel|herms niel|koji kondo|kazumi totaka|k.hei tanaka|"
    r"blasting company|tom brier|akuno|mothy|siegel|praise song|firefly|hugh martin|maurice abrahams|"
    r"herve roy|zakura|landao|h\.e\.r\.|lord kristine|tomnikowski", re.I)
MODERN_TITLES = re.compile(
    r"all i want for christmas|jingle bell rock|rudolph|frosty|let it snow|white christmas|"
    r"winter wonderland|santa claus is coming|last christmas|feliz navidad|rockin.? around|"
    r"have yourself a merry|the christmas song|silver bells|beginning to look|sleigh ride|"
    r"little drummer boy|do you hear what i hear|mary,? did you know|over the rainbow|fly me to the moon|"
    r"moon river|hallelujah|yesterday|let it be|imagine|can.t help falling|someone like you|"
    r"river flows|interstellar|my heart will go on|pirate|megalovania|never gonna|let it go|frozen|"
    r"a thousand years|all of me|bohemian|wonderwall|viva la vida|clocks|faded|unravel|lemon|"
    r"kiss the rain|meet me in st|charlie brown|linus|sound of silence|scarborough", re.I)


def stage1():
    df = pd.read_csv(os.path.join(DATA, "PDMX.csv"), low_memory=False)
    solo = df[(df.tracks.astype(str) == "0") & (df.license_conflict == False)
              & (df["subset:deduplicated"] == True) & df.mxl.notna()].copy()
    txt = (solo.title.fillna("") + " " + solo.song_name.fillna("") + " " + solo.tags.fillna("") + " "
           + solo.genres.fillna("") + " " + solo.artist_name.fillna("") + " "
           + solo.composer_name.fillna("")).str.lower()
    cand = solo[txt.str.contains(SONG) & ~txt.str.contains(MODERN)]
    print(f"stage 1: {len(solo):,} solo piano (no licence conflict, deduplicated) -> {len(cand):,} song-like")
    cand.to_csv(os.path.join(DATA, "song_candidates.csv"), index=False)
    return cand


def stage2(cand):
    sys.argv = sys.argv[:1]
    from corpus import pdmx_filter as PF
    wanted = {p.lstrip("./"): i for i, p in zip(cand.index, cand.mxl)}
    reasons, rows = collections.Counter(), []
    with tarfile.open(os.path.join(DATA, "mxl.tar.gz"), "r|gz") as tar:
        for m in tar:
            k = m.name.lstrip("./")
            if not m.isfile() or k not in wanted:
                continue
            data = tar.extractfile(m).read()
            ok, why, st = PF.inspect_mxl(data)
            reasons[why] += 1
            if ok:
                dest = os.path.join(DATA, k)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                with open(dest, "wb") as f:
                    f.write(data)
                rows.append({"idx": wanted[k], **st})
    print("stage 2:", dict(reasons))
    p = cand.join(pd.DataFrame(rows).set_index("idx"), how="inner")
    p.to_csv(os.path.join(DATA, "song_pieces.csv"), index=False)
    return p


def cleanup(p):
    who = (p.composer_name.fillna("") + " " + p.artist_name.fillna("") + " " + p.title.fillna(""))
    n0 = len(p)
    p = p[~who.str.contains(MODERN_NAMES) & ~p.title.fillna("").str.contains(MODERN_TITLES)]
    p = p[p.measures >= 8]
    classical = pd.read_csv(os.path.join(DATA, "pieces.csv"))
    p = p[~p.mxl.isin(classical.mxl)]
    norm = (p.title.fillna("").str.lower().str.replace(r"[^a-z ]", "", regex=True)
            .str.replace(r"\b(for piano|piano|arr|arranged|easy|solo|version|by)\b.*", "", regex=True).str.strip())
    p = p.assign(_t=norm).sort_values("n_ratings", ascending=False)
    p = p.groupby("_t", group_keys=False).head(2).drop(columns="_t")
    print(f"cleanup: {n0} -> {len(p)} (modern songwriters / titles, < 8 bars, already used, "
          f"> 2 arrangements of a title)")
    p.to_csv(os.path.join(DATA, "songs.csv"), index=False)
    print(f"wrote {DATA}/songs.csv: {len(p)} songs, {int(p.measures.sum()):,} bars; "
          f"genres {p.genres.fillna('none').value_counts().head(4).to_dict()}")


if __name__ == "__main__":
    cand = stage1()
    sp = os.path.join(DATA, "song_pieces.csv")
    p = pd.read_csv(sp, low_memory=False) if "--reuse" in sys.argv and os.path.exists(sp) else stage2(cand)
    cleanup(p)
