"""
Download the score corpora used by build_corpus.py into data/sources,
pinned to the exact commits the KjeldComposer corpus was built from, as plain
folders (no git history; each gets a SOURCE.txt naming the repo and commit).
A folder that already exists is left alone. See SOURCES.md for authors,
licences and citations.

  python -m corpus.fetch_sources

PDMX is handled separately by pdmx_filter.py (it streams from Zenodo).
"""

import os
import shutil
import stat
import subprocess

SRC = os.path.join("data", "sources")

REPOS = {
    # DCML corpora (EPFL / Anton Bruckner University), CC BY-NC-SA 4.0
    "mozart_piano_sonatas":    ("DCMLab/mozart_piano_sonatas",    "5337257a5318711e6302cfe85c3f1a6ade3c6271"),
    "beethoven_piano_sonatas": ("DCMLab/beethoven_piano_sonatas", "ea7181bff88abc8713257234f7ec4033178c57a9"),
    "kozeluh_sonatas":         ("DCMLab/kozeluh_sonatas",         "23c1983a48809647af1a08d54b1fade39ec93995"),
    "jc_bach_sonatas":         ("DCMLab/jc_bach_sonatas",         "ac9fd07905eb62c3d8cfbd96811491170a216232"),
    "chopin_mazurkas":         ("DCMLab/chopin_mazurkas",         "5931135e614985023b96de2a291c74b7ef90b287"),
    "schumann_kinderszenen":   ("DCMLab/schumann_kinderszenen",   "ee929c1556bc937fe1ea7303cac4476e37caa4d1"),
    "liszt_pelerinage":        ("DCMLab/liszt_pelerinage",        "f1cfd308adba5763aad3a18885eac48d42449fc4"),
    "dvorak_silhouettes":      ("DCMLab/dvorak_silhouettes",      "f228006fcd8696c809cfc8e701ed215cec3d07f1"),
    "tchaikovsky_seasons":     ("DCMLab/tchaikovsky_seasons",     "5af15033c5f9c282f38fcf71234b86349e61e8c3"),
    "grieg_lyric_pieces":      ("DCMLab/grieg_lyric_pieces",      "91a304563521f3f273b8c0aadec1ce2ede2d1384"),
    "medtner_tales":           ("DCMLab/medtner_tales",           "1d2e58ba8d329463829e45e75900af43be4256bf"),
    "rachmaninoff_piano":      ("DCMLab/rachmaninoff_piano",      "a73f3246a764215863000357c81309b210a43f15"),
    # Humdrum editions
    "haydn-piano-sonatas":     ("craigsapp/haydn-piano-sonatas",  "299abc8f11eed4982f9fcddf2fc519b7b50b6214"),
    "humdrum-chopin-first-editions":
                               ("pl-wnifc/humdrum-chopin-first-editions", "95dfb105c1669c72d10b04088566154f12d3dc1c"),
    # ASAP (scores only are used), CC BY-NC-SA 4.0
    "asap-dataset":            ("fosfrancesco/asap-dataset",      "afc815c75c42e83a79c03feb6da8a35e77d4c6b8"),
    # (n)ASAP note alignments (score note <-> performed note), for the performance
    # model (perform_data.py), CC BY-NC-SA 4.0
    "nasap":                   ("CPJKU/asap-dataset",             "df61839a2fefaf0df1a82240dd9a4f530d67a11a"),
}


def run(*cmd, cwd=None):
    subprocess.run(cmd, cwd=cwd, check=True)


def main():
    os.makedirs(SRC, exist_ok=True)
    for name, (repo, commit) in REPOS.items():
        path = os.path.join(SRC, name)
        if os.path.isdir(path):
            print(f"  {name:<32} already there")
            continue
        print(f"downloading {repo} @ {commit[:10]}")
        run("git", "init", "-q", path)
        run("git", "remote", "add", "origin", f"https://github.com/{repo}.git", cwd=path)
        run("git", "fetch", "-q", "--depth", "1", "origin", commit, cwd=path)
        run("git", "checkout", "-q", commit, cwd=path)
        shutil.rmtree(os.path.join(path, ".git"), onerror=_force)
        write_source(path, repo, commit)
        print(f"  {name:<32} {commit[:10]}")


def write_source(path, repo, commit):
    with open(os.path.join(path, "SOURCE.txt"), "w", encoding="utf8") as f:
        f.write(f"https://github.com/{repo}\ncommit {commit}\n"
                "See SOURCES.md in the project root for licence and citation.\n")


def _force(func, p, _):
    os.chmod(p, stat.S_IWRITE)        # git marks pack files read-only (Windows)
    func(p)


if __name__ == "__main__":
    main()
