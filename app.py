"""
KjeldComposer local frontend server.

  python app.py                 then open http://localhost:8765
  python app.py --port 9000
  python app.py --host 0.0.0.0  to accept visitors from outside this machine

Serves frontend/ and a small JSON API (standard library only, plus the project's
own modules):

  GET  /api/status                 checkpoints and forms available, device
  POST /api/generate               {checkpoint, bars, form, themes, key, mode, time, tempo, temperature,
                                    top_k, seed, melody?} -> {job}; generation runs in a background thread.
                                   melody: an opening in melody.py's text format to continue
  POST /api/theme                  {key, mode, time, tempo, temperature, seed} or {stem} -> an 8-bar
                                   theme over a planned harmony (the Theme tab)
  POST /api/tune                   {key, mode, time, tempo, temperature, close, seed} or
                                   {stem, harmony} -> an 8-bar tune, harmonized if asked (the Melody tab)
  POST /api/melody                 {melody, key, mode, time} -> the melody alone as sheet music + info
                                   (or {error}), for the live preview
  GET  /api/job?id=...             {state, bar, bars, result?}
  POST /api/cancel                 {job} -> stops that job
  GET  /api/load?stem=..           a piece saved earlier in samples/generated/ (token file)
  GET  /api/perform?stem=..&seed=..&expr=..  the AI pianist's performance of a saved piece
                                   (seed picks the pianist style + sampled interpretation)

A result holds the MusicXML (for the sheet music), the performance (notes with
velocities, pedal changes, bars -- for the piano) and links to MIDI/MusicXML/token
files saved in samples/generated/.
"""

import argparse
import contextlib
import glob
import json
import os
import random
import threading
import time
import traceback
import uuid
import warnings
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

# requests (pulled in by a library) warns that its urllib3/chardet versions are newer than
# it was tested with; harmless here -- nothing in the app goes through requests
warnings.filterwarnings("ignore", message=r"urllib3 .* doesn't match a supported version")

import numpy as np

import melody
import generate as G
import render
import tokenizer as T

ROOT = os.path.dirname(os.path.abspath(__file__))
FRONTEND = os.path.join(ROOT, "frontend")
CKPT_DIR = os.path.join(ROOT, "checkpoints")

# A public instance (the Hugging Face Space: KJELD_PUBLIC=1) is shared by strangers:
# pieces are kept for an hour only and under names that cannot be guessed, and the
# long sonata is left out.
PUBLIC = os.environ.get("KJELD_PUBLIC") == "1"
MAX_BARS = 72 if PUBLIC else None
KEEP_SECONDS = 3600
if PUBLIC:
    # its own folder: tidy_up() deletes what is in it, and must never see the pieces
    # of the local app in samples/generated
    G.OUT_DIR = os.path.join("samples", "public")

_models = {}
_model_lock = threading.Lock()
_jobs = {}


class Queue:
    """One piece is written at a time; the others wait in line, first come first served."""

    def __init__(self):
        self.cv = threading.Condition()
        self.line = []

    def ahead(self, ticket):
        with self.cv:
            return self.line.index(ticket) if ticket in self.line else 0

    @contextlib.contextmanager
    def turn(self, ticket=None):
        ticket = ticket or object()
        with self.cv:
            self.line.append(ticket)
            while self.line[0] is not ticket:
                self.cv.wait()
        try:
            yield
        finally:
            with self.cv:
                self.line.pop(0)
                self.cv.notify_all()


QUEUE = Queue()


def stem_for(tag):
    """A new piece's file name; on a public instance with a random tail."""
    return time.strftime("%Y%m%d-%H%M%S") + "_" + tag + ("_" + uuid.uuid4().hex[:8] if PUBLIC else "")


def forms():
    import harmony as H
    return {k: f for k, f in H.FORMS.items() if not MAX_BARS or f["bars"] <= MAX_BARS}


def tidy_up():
    """On a public instance: forget pieces and finished jobs older than KEEP_SECONDS."""
    if not PUBLIC:
        return
    now = time.time()
    assert G.OUT_DIR.endswith("public")
    for p in glob.glob(os.path.join(ROOT, G.OUT_DIR, "*")):
        with contextlib.suppress(OSError):
            if now - os.path.getmtime(p) > KEEP_SECONDS:
                os.remove(p)
    for k in [k for k, j in _jobs.items() if j.get("ended") and now - j["ended"] > KEEP_SECONDS]:
        _jobs.pop(k, None)


def checkpoints():
    return sorted(os.path.basename(p) for p in glob.glob(os.path.join(CKPT_DIR, "*.safetensors"))
                  if os.path.basename(p).startswith("composer"))


_ender = {}
_theme = {}
_melody = {}


_harm = {}
VERSIONS = {}                                     # checkpoint path -> "file, step N, saved <date>"


def version(path, step=None):
    """A model's version as the bar map's hover text shows it."""
    if step is not None or path not in VERSIONS:
        date = time.strftime("%Y-%m-%d %H:%M", time.localtime(os.path.getmtime(path)))
        VERSIONS[path] = os.path.basename(path) + (f", step {step}" if step is not None else "") + f", saved {date}"
    return VERSIONS[path]


def get_harmony():
    """(harmony model, harmony cadence model or None), or None (harmony.py)."""
    import harmony as H
    paths = [os.path.join(CKPT_DIR, "harmony.safetensors"), os.path.join(CKPT_DIR, "harmony_cadence.safetensors")]
    with _model_lock:
        if not os.path.exists(paths[0]):
            return None
        stamp = tuple(os.path.getmtime(p) if os.path.exists(p) else 0 for p in paths)
        if _harm.get("stamp") != stamp:
            _harm.update(stamp=stamp, models=(H.load(paths[0]),
                                              H.load(paths[1]) if os.path.exists(paths[1]) else None))
        return _harm["models"]


_diff = {}


def get_diffusion():
    """The diffusion harmony model (harmony_diffusion.py), or None."""
    import harmony_diffusion as HD
    path = os.path.join(CKPT_DIR, "harmony_diffusion.safetensors")
    with _model_lock:
        if not os.path.exists(path):
            return None
        if _diff.get("mtime") != os.path.getmtime(path):
            _diff.update(mtime=os.path.getmtime(path), model=HD.load(path))
        return _diff["model"]


def get_ender():
    """The cadence model (cadence_train.py: writes the final 8 bars), or None."""
    path = os.path.join(CKPT_DIR, "cadence.safetensors")
    with _model_lock:
        if not os.path.exists(path):
            return None
        mtime = os.path.getmtime(path)
        if _ender.get("mtime") != (path, mtime):
            m, inf = G.load(path)
            _ender.update(mtime=(path, mtime), model=m)
            version(path, inf["iter"])
        return _ender["model"]


def get_theme():
    """The theme model (theme_train.py: writes the opening 8 bars), or None."""
    path = os.path.join(CKPT_DIR, "theme.safetensors")
    with _model_lock:
        if not os.path.exists(path):
            return None
        mtime = os.path.getmtime(path)
        if _theme.get("mtime") != mtime:
            m, inf = G.load(path)
            _theme.update(mtime=mtime, model=m)
            version(path, inf["iter"])
        return _theme["model"]


def get_melody():
    """The melody model (melody_train.py: song-like tunes for the themes), or None."""
    path = os.path.join(CKPT_DIR, "melody.safetensors")
    with _model_lock:
        if not os.path.exists(path):
            return None
        mtime = os.path.getmtime(path)
        if _melody.get("mtime") != mtime:
            m, inf = G.load(path)
            _melody.update(mtime=mtime, model=m)
            version(path, inf["iter"])
        return _melody["model"]


# block chords for a bass step (the planners plan the bass, not the chord): the triads
# that contain the bass note, as root position, 6 or 6/4 -- (root, pitch classes, name)
# above the tonic; secondary dominants for the chromatic basses a tune often has
TRIADS = {
    "major": [(0, (0, 4, 7), "I"), (2, (2, 5, 9), "ii"), (4, (4, 7, 11), "iii"), (5, (5, 9, 0), "IV"),
              (7, (7, 11, 2), "V"), (9, (9, 0, 4), "vi"), (11, (11, 2, 5), "vii°"),
              (2, (2, 6, 9), "V/V"), (4, (4, 8, 11), "V/vi"), (9, (9, 1, 4), "V/ii")],
    "minor": [(0, (0, 3, 7), "i"), (2, (2, 5, 8), "ii°"), (3, (3, 7, 10), "III"), (5, (5, 8, 0), "iv"),
              (7, (7, 11, 2), "V"), (8, (8, 0, 3), "VI"), (10, (10, 2, 5), "VII"), (11, (11, 2, 5), "vii°"),
              (2, (2, 6, 9), "V/V")],
}
# bass = root / third / fifth: suffix, preference (a 6/4 outside a cadence is rare: it needs
# to cover a clearly larger share of the melody, a fifth of it, to be chosen)
INVERSION = {0: ("", 0.15), 1: ("6", 0.1), 2: ("6/4", -0.2)}
# the weak triads: on a tie, a bass E in C major is I6 rather than iii, a bass B is V6
# rather than vii° (the root-position preference alone would choose iii / vii° with no
# melody note asking for them)
WEAK = {"iii": 0.1, "vii°": 0.1, "ii°": 0.1}
# a chromatic leading tone in the tune (F sharp - G in C major) asks for a dominant
# (harmonize.leading): the bar holding its goal takes the goal's chord, root in
# the bass (LT_GOAL: a hard rule) -- real pieces have V or V6 in the bass of the bar such
# a tone resolves into in 74 %. A leading tone whose goal comes in
# the next bar: LT_FIT log-odds for the secondary dominant's bass in its own bar
LT_GOAL = True
# the tune's plan: its bars as the opening of a longer piece, written by the harmony model.
# (False: a plan of just the tune's length, which is one free bar and then an ending by
# the harmony cadence model.)
TUNE_OPENING = True
LT_FIT = 2.0


def block_chord(step, melody, mode):
    """The chord over a bass step that covers most of the bar's melody (weighted notes,
    harmonize.melody_of), root position preferred on ties: (pitch classes, name)."""
    total = sum(w for _, w in melody) or 1.0
    best = None
    for root, pcs, name in TRIADS[mode]:
        if step not in pcs[:3]:
            continue
        inv = pcs[:3].index(step)
        suffix, pref = INVERSION[inv]
        cover = sum(w for pc, w in melody if pc in pcs) / total
        cand = (cover + pref - WEAK.get(name, 0.0), pcs, name.replace("/", suffix + "/") if "/" in name else name + suffix)
        if best is None or cand[0] > best[0]:
            best = cand
    if best is None:                                        # no listed chord on this bass: its plain triad
        import harmonize as HZ
        pcs = tuple(sorted(HZ.chord(step, mode)))
        return pcs, render.NUMERALS[mode][step]
    return best[1], best[2]


def make_tune(params):
    """The Melody tab: one tune from the melody model alone (8 bars, as it writes a
    piece's themes), then its harmony: the harmony planner with the tune's fit, as a
    piece does it ("planner"), or none. With harmony, the bars get their bass step and,
    if asked, a plain left-hand chord to hear it. Also per bar: the steps the melody
    alone fits best (harmonize.py), to see what the tune itself asks for."""
    import harmony as H
    import harmonize as HZ
    mm = get_melody()
    if mm is None:
        raise RuntimeError("no melody model (checkpoints/melody.safetensors)")
    seed = int(params["seed"]) if params.get("seed") not in (None, "") else random.randrange(1_000_000)
    key = int(params["key"]) if params.get("key") not in (None, "") else None
    mode = params.get("mode") or None
    time_sig = params.get("time") or None
    tempo = int(params["tempo"]) if params.get("tempo") else None
    harm = get_harmony()
    if harm is not None and None in (key, mode, time_sig, tempo):
        h0 = H.header(harm[0], key, time_sig, tempo, mode, 1.15, seed)
        key, time_sig, tempo, mode = h0["key"], h0["time"], h0["tempo"] or None, h0["mode"]
    key, mode, time_sig, tempo = key or 0, mode or "major", time_sig or "4/4", tempo or 4
    close = float(params["close"]) if params.get("close") not in (None, "") else G.TUNE_CLOSE
    old = read_tokens(params["stem"]) if params.get("stem") else None
    if old:                                                    # harmonize this tune again
        head = old[:5]
        key, time_sig = int(T.ITOS[head[1]][4:]), T.ITOS[head[2]][5:]
        tempo, mode = int(T.ITOS[head[3]][6:]), T.ITOS[head[4]][5:]
        tune, hand = [], None
        for t in old[5:]:
            n = T.ITOS[t]
            if n in ("L", "R"):
                hand = n
            if t == T.EOS or n.startswith("Deg_") or n == "L" or (hand == "L" and n.startswith(("Pitch_", "Dur_"))):
                continue
            if n.startswith("Pos_") and tune and T.ITOS[tune[-1]].startswith("Pos_"):
                tune.pop()                                    # a beat-1 Pos_ left with only chord notes
            tune.append(t)
        if tune and T.ITOS[tune[-1]].startswith("Pos_"):
            tune.pop()
        tune = [t for i, t in enumerate(tune) if not (T.ITOS[t].startswith("Pos_") and i + 1 < len(tune)
                                                        and T.ITOS[tune[i + 1]].startswith(("Bar_", "Pos_")))]
    else:
        tune = G._tune(mm, key, time_sig, tempo, mode, float(params.get("temperature", 1.0)), None, seed, close=close,
                       pickup=True)
        head = [T.BOS, T.STOI[f"Key_{key}"], T.STOI[f"Time_{time_sig}"], T.STOI[f"Tempo_{tempo}"], T.STOI[f"Mode_{mode}"]]
    bars_, _, _ = HZ.from_tokens(head + tune)
    nb = len(bars_)
    fits = HZ.fit(bars_, mode)
    steps = [None] * nb
    if params.get("harmony", "none") == "planner" and harm is not None:
        fit = HZ.fit(bars_, mode, weight=0.5)                # as compose() weighs a melody
        goal_bars, lead_bars = HZ.leading(head + tune, mode)    # leading tone -> a dominant
        for b, want in lead_bars.items():
            if any(x in pcs for _, pcs, _ in TRIADS[mode] for x in np.nonzero(want)[0] if x not in HZ.SCALES[mode]):
                fit[b] = fit.get(b, np.zeros(12)) + LT_FIT * want
        for b, want in goal_bars.items() if LT_GOAL else ():
            if b < nb - 2:                                    # not the cadence bars (V - I)
                fit[b] = np.where(want > 0, fit.get(b, np.zeros(12)), -1e4)
        first = 1 if T.ITOS[tune[0]] == "Bar_0" and nb > 1 else 0    # bar 1 (after a pickup)
        fit[first] = np.where(np.arange(12) == 0, 0.0, -1e4)          # starts on I
        if TUNE_OPENING:
            # planned as the first bars of a longer piece (the bars after them dropped), numbered
            # 1..8 after any pickup, closing V - I
            n = nb - first
            only = lambda st: np.where(np.arange(12) == st, 0.0, -1e4)
            f2 = {b - first: v for b, v in fit.items() if b >= first}
            if n >= 2:
                f2[n - 2], f2[n - 1] = only(7), only(0)
            _, sk = H.plan(harm[0], harm[1], n + H.NB, key, time_sig, tempo, mode, temperature=1.15, seed=seed,
                           keep_bars=n, count=True, fit=f2)
            sk = [[]] * first + sk[:n]
        else:
            _, sk = H.plan(harm[0], harm[1], nb, key, time_sig, tempo, mode, temperature=1.15, seed=seed,
                           keep_bars=nb, fit=fit)
        steps = [next((int(T.ITOS[x][4:]) for x in h if T.ITOS[x].startswith("Deg_")), None) for h in sk]
        if first == 1:
            steps[0] = None                                    # a pickup: no chord of its own
    chords = params.get("chords", True) not in (False, "0", "false")
    tonic = T.tonic(key, mode)
    blen = T.bar_ticks(tuple(int(x) for x in time_sig.split("/")))
    durs = sorted(int(t[4:]) for t in T.VOCAB if t.startswith("Dur_"))
    hold = max(d for d in durs if d <= blen)
    out, b = list(head), -1
    voiced = {i: block_chord(steps[i], bars_[i], mode) for i in range(nb) if steps[i] is not None}
    for i, t in enumerate(tune):
        if t is None:                                          # already written with its bar's chord
            continue
        name = T.ITOS[t]
        out.append(t)
        if not name.startswith("Bar_"):
            continue
        b += 1
        st = steps[b] if b < nb else None
        if st is None:
            continue
        out.append(T.STOI[f"Deg_{st}"])
        if chords:
            root = 43 + (tonic + st - 43) % 12                 # bass G2..F#3
            ps = [root] + sorted(root + (pc - st) % 12 for pc in voiced[b][0] if pc != st)
            lh = [T.STOI["L"]] + [x for p in ps for x in (T.STOI[f"Pitch_{p}"], T.STOI[f"Dur_{hold}"])]
            nxt = tune[i + 1] if i + 1 < len(tune) else None
            if nxt is not None and T.ITOS[nxt] == "Pos_0":    # the tune starts on beat 1: share it
                out.append(nxt)
                out += lh
                tune[i + 1] = None
            else:
                out += [T.STOI["Pos_0"]] + lh
    out = [t for t in out if t is not None] + [T.EOS]
    names = render.NUMERALS[mode]
    fit_rows = [{"bar": i + 1, "chosen": voiced[i][1] if i in voiced else "",
                 "best": [[names[s], round(float(f[s]), 1)] for s in np.argsort(-f)[:3]]}
                for i, f in ((i, fits.get(i, np.zeros(12))) for i in range(nb))]
    stem = stem_for(f"tune{seed}" + ("h" if any(x is not None for x in steps) else ""))
    who = {"melody": nb, "melody_model": True}
    labels = [voiced[i][1] if i in voiced else "" for i in range(nb)] if voiced else None
    res = package(out, f"seed {seed}", stem, who=who, chords=labels, kind="tune",
                  models={"tune": version(os.path.join(CKPT_DIR, "melody.safetensors")),
                          "harmony": "left-to-right planner: " + version(os.path.join(CKPT_DIR, "harmony.safetensors"))})
    res["fit"] = fit_rows
    res["info"].update(seed=seed, close=close, model="melody model")
    return res


def make_theme(params):
    """The Theme tab: the theme model on its own -- an 8-bar opening (both hands) over a
    harmony plan made as for a piece's opening: I in bar 1, V in bar 4 (the sonata's half
    cadence), V-I in bars 7-8, the rest the harmony planner's. With "stem": the same
    harmony again (that theme's bass steps), a new texture."""
    import harmony as H
    theme, harm = get_theme(), get_harmony()
    if theme is None or harm is None:
        raise RuntimeError("needs the theme model and the harmony model")
    seed = int(params["seed"]) if params.get("seed") not in (None, "") else random.randrange(1_000_000)
    old = read_tokens(params["stem"]) if params.get("stem") else None
    if old:
        key, time_sig = int(T.ITOS[old[1]][4:]), T.ITOS[old[2]][5:]
        tempo, mode = int(T.ITOS[old[3]][6:]), T.ITOS[old[4]][5:]
        bars = T.decode(old)[1]["bars"]
        skel = [[T.STOI[f"Bar_{b['label']}"]] + ([T.STOI[f"Deg_{b['deg']}"]] if b.get("deg") is not None else [])
                for b in bars]
    else:
        key = int(params["key"]) if params.get("key") not in (None, "") else None
        mode = params.get("mode") or None
        time_sig = params.get("time") or None
        tempo = int(params["tempo"]) if params.get("tempo") else None
        only = lambda s: np.where(np.arange(12) == s, 0.0, -1e4)
        # planned as the first 8 bars of a longer piece (the bars after them dropped): bars
        # numbered 1..8 and written by the harmony model itself. (A plan just 8 bars long
        # would be one free bar -- labelled 0, a pickup, or 1 -- and a 7-bar ending by the
        # harmony cadence model, numbered 1..7.)
        n = G.THEME_BARS
        hdr, skel = H.plan(harm[0], harm[1], n + H.NB, key, time_sig, tempo, mode, temperature=1.15,
                           seed=seed, keep_bars=n, count=True,
                           fit={0: only(0), 3: only(7), n - 2: only(7), n - 1: only(0)})
        skel = skel[:n]
        key, time_sig, tempo, mode = hdr["key"], hdr["time"], hdr["tempo"] or 4, hdr["mode"]
        # an opening, not an ending: no End_ countdown in its last bars
        skel = [[x for x in h if not T.ITOS[x].startswith("End_")] for h in skel]
    out = G._theme_sample(theme, G.THEME_BARS, key, time_sig, float(params.get("temperature", 1.0)), None, seed,
                          tempo=tempo, mode=mode, plan=G._for(theme, skel)[:G.THEME_BARS])
    toks = list(out) + [T.EOS]
    names = render.NUMERALS[mode]
    meta = T.decode(toks)[1]
    rows = [{"bar": i + 1, "chosen": names[b["deg"]] if b.get("deg") is not None else ""}
            for i, b in enumerate(meta["bars"])]
    stem = stem_for(f"theme{seed}")
    res = package(toks, f"seed {seed}", stem, who={"theme": G.THEME_BARS}, kind="theme",
                  models={"theme": version(os.path.join(CKPT_DIR, "theme.safetensors")),
                          "harmony": "left-to-right planner: " + version(os.path.join(CKPT_DIR, "harmony.safetensors"))})
    res["plan"] = rows
    res["info"].update(seed=seed, model="theme model")
    return res


def get_model(name):
    with _model_lock:
        if name not in _models:
            _models.clear()                       # keep one model in memory
            _models[name] = G.load(os.path.join(CKPT_DIR, name))
        return _models[name]


_pianist = None


def pianist():
    """The AI pianist (perform.py), if checkpoints/pianist.safetensors exists."""
    global _pianist
    path = os.path.join(CKPT_DIR, "pianist.safetensors")
    if _pianist is None and os.path.isfile(path):
        import perform
        _pianist = (perform, perform.load(path))
    return _pianist


def _seed(stem, k=0):
    return (sum(map(ord, stem)) * 7919 + k) % 1_000_000


def read_tokens(stem):
    path = os.path.join(ROOT, G.OUT_DIR, os.path.basename(stem) + ".txt")
    if not stem or not os.path.isfile(path):
        return None
    with open(path, encoding="utf8") as f:
        return [T.STOI[t] for t in f.read().split() if t in T.STOI]


def form_info(form):
    """(display name, {bar index: section name}) of a harmony.FORMS form, or (None, None)."""
    import harmony as H
    if form in H.OLD_FORMS:
        name, sec = H.OLD_FORMS[form]
        return name, {b - 1: n for b, n in sec.items()}
    if form not in H.FORMS:
        return None, None
    f = H.FORMS[form]
    return f["name"], {b - 1: n for b, n in f["sections"].items()}


def roles(tokens, who):
    """Per bar, the model that wrote it (generate.compose's who), and whether its right
    hand is a returning theme."""
    n = sum(T.ITOS[t].startswith("Bar_") for t in tokens)
    out = []
    for i in range(n):
        tune = who.get("melody_model")             # the melody model wrote the themes' tunes
        r = (("tune" if tune else "melody") if i < who.get("melody", 0)
             else ("tune" if tune else "theme") if i < who.get("theme", 0)
             or any(a <= i < b for a, b in who.get("themes", []))
             else "cadence" if who.get("cadence") is not None and i >= who["cadence"] else "composer")
        out.append({"by": r, "ret": i in who.get("returns", [])})
    return out


def piece_title(meta, form=None, kind="piece"):
    """A title for a piece from what it is: its form, time signature, tempo and key, as
    "Minuet in G major". kind: "piece", "tune" (Melody tab) or "theme" (Theme tab)."""
    import harmony as H
    mode = meta.get("mode") or "major"
    time, tempo = "%d/%d" % tuple(meta["time"]), meta.get("tempo") or 0
    slow, fast = tempo in (1, 2), tempo in (5, 6)        # Largo, Adagio / Allegro, Presto
    if kind == "tune":
        name = "Melody"
    elif kind == "theme":
        name = "Theme"
    elif form == "sonata144":
        name = "Sonata"
    elif form == "sonata72":
        name = "Sonatina"
    elif form == "aaba32":
        name = "Song without Words"
    elif form == "ternary48":
        name = (("Scherzo" if fast else "Minuet") if time == "3/4"
                else "Romance" if slow else "Intermezzo")
    elif time == "3/4" and not slow and form == "period16":
        name = "Waltz"
    elif time in ("6/8", "12/8"):
        name = "Barcarolle" if not fast else "Gigue"
    elif form == "period16":
        name = "Bagatelle"
    else:                                                # a free piece: named by its tempo
        name = {1: "Elegy" if mode == "minor" else "Nocturne", 2: "Elegy" if mode == "minor" else "Nocturne",
                3: "Prelude", 4: "Impromptu", 5: "Etude", 6: "Toccata"}.get(tempo, "Prelude")
    key = H.key_name(meta["key"], mode)
    return f"{name} in {key[0]}{key[1:].replace('b', '♭', 1).replace('#', '♯', 1)}"


def package(tokens, sub, stem, save=True, form=None, who=None, models=None, chords=None, kind="piece"):
    """Everything the frontend needs for one piece. sub: the line under the title
    (the seed)."""
    side = os.path.join(ROOT, G.OUT_DIR, stem + ".json")
    if save:
        tidy_up()
    files = G.save(tokens, stem) if save else [os.path.join(ROOT, G.OUT_DIR, stem + ext)
                                              for ext in (".mid", ".musicxml", ".txt")]
    by = roles(tokens, who) if who else None
    if save and (form or by):
        with open(side, "w", encoding="utf8") as f:
            json.dump({"form": form, "roles": by, "models": models, "chords": chords}, f)
    elif not save and os.path.exists(side):
        with open(side, encoding="utf8") as f:
            sc = json.load(f)
            form, by, models = sc.get("form"), sc.get("roles"), sc.get("models")
            chords = sc.get("chords")
    form_name, sections = form_info(form)
    notes, meta = T.decode(tokens)
    import harmony as H
    for start, src, _, kind in H.FORMS.get(form, {}).get("returns", []):
        if kind == "key" and start in H.FORMS[form]["sections"]:      # name the key the planner picked
            md = meta.get("mode") or "major"
            _, _, sig, kmode = H.picked_key([b.get("deg") for b in meta["bars"]], start - 1, src - 1, md)
            sections[start - 1] += f" ({H.key_name(meta['key'] + sig, kmode)})"
    title = piece_title(meta, form, kind)
    xml = render.musicxml(tokens, title=title, sub=sub)
    return {
        "title": title, "subtitle": sub,
        "musicxml": render.add_harmony(xml, tokens, sections, numerals_too=False) if sections else xml,
        "musicxml_harmony": render.add_harmony(xml, tokens, sections, labels=chords),   # numerals + sections
        "performance": render.performance(tokens, seed=hash(stem) % 1000),
        "ai": pianist()[0].perform(pianist()[1], tokens, seed=_seed(stem)) if pianist() else None,
        "stem": stem,
        "info": {"tokens": len(tokens), "notes": len(notes), "bars": len(meta["bars"]),
                 "key": meta["key"], "mode": meta.get("mode"), "time": meta["time"], "tempo": meta.get("tempo") or 0,
                 "marks": len(meta.get("marks", [])), "form": form_name,
                 "labels": [b["label"] for b in meta["bars"]], "roles": by,
                 "models": models},
        "files": {os.path.splitext(f)[1][1:]: "/" + os.path.relpath(f, ROOT).replace(os.sep, "/")
                  for f in files},
        "text": " ".join(T.ITOS[i] for i in tokens[:400]),
    }


def run_job(job_id, params):
    job = _jobs[job_id]
    with QUEUE.turn(job_id):
        if job.get("cancel"):
            job["state"], job["error"] = "error", "cancelled"
        else:
            job["state"] = "loading"
            _run_job(job, params)
    job["ended"] = time.time()


def _run_job(job, params):
    try:
        if params.get("form") and params["form"] not in forms():
            raise ValueError("this form is not available here")
        if MAX_BARS:
            params["bars"] = min(int(params.get("bars", 32)), MAX_BARS)
        model, info = get_model(params["checkpoint"])
        job["state"] = "generating"

        def progress(bar, bars):
            # the parts of a piece (opening theme, second theme, body, ending) each count
            # their own bars: the counter only ever moves forward
            job["bar"] = max(job.get("bar", 0), bar)
            job["bars"] = max(bars, job["bar"])

        seed = params.get("seed")
        seed = int(seed) if seed not in (None, "") else random.randrange(1_000_000)
        key = params.get("key")
        key = int(key) if key not in (None, "") else None
        mode = params.get("mode") or None
        form = params.get("form") or None
        time_sig, prompt, bars = params.get("time") or None, None, int(params.get("bars", 32))
        if (params.get("melody") or "").strip():
            prompt, mi = melody.to_prompt(params["melody"], time_sig or "4/4", key, mode)
            key, time_sig, mode = mi["key"], mi["time"], mi["mode"]
            bars = max(bars, mi["bars"] + 8)          # leave the model room after the opening
        t0 = time.time()
        ender = get_ender() if params.get("ending", True) not in (False, "0", "false") else None
        if ender is not None and ender.config.vocab_size != model.config.vocab_size:
            ender = None                              # cadence model made for another composer
        harm = get_harmony() if params.get("harmony", True) not in (False, "0", "false") else None
        if harm is not None and model.config.vocab_size <= T.STOI["Deg_11"]:
            harm = None                               # a composer without bass steps
        if form:
            import harmony as H
            if harm is None or form not in H.FORMS or (prompt and mi["bars"] > H.FORMS[form]["bars"] - 8):
                form = None                           # a form needs the harmony model (and room)
            else:
                bars = H.FORMS[form]["bars"]
                job["bars"] = bars
        # the harmony planner: diffusion for a form (closer to real pieces in tonic balance,
        # chord change rate and phrase echoes), left-to-right for free form (local chord
        # grammar as good or better, and key changes)
        diff = get_diffusion() if harm is not None and form else None
        theme = get_theme() if harm is not None else None
        tunes = get_melody() if harm is not None and params.get("themes") == "melody" and not prompt else None
        if theme is not None and theme.config.vocab_size != model.config.vocab_size:
            theme = None                              # theme model made for another composer
        who = {}
        tokens = G.compose(model, ender, harmony=harm[0] if harm else None,
                           harmony_end=harm[1] if harm else None, bars=bars, key=key, time_sig=time_sig, mode=mode,
                           prompt=None if harm is not None else prompt, melody=prompt if harm is not None else None,
                          tempo=int(params["tempo"]) if params.get("tempo") else None,
                          temperature=float(params.get("temperature", 1.0)),
                          top_k=int(params.get("top_k") or 0) or None,
                          seed=seed, progress=progress, form=form, diffusion=diff, theme=theme, who=who, melody_model=tunes,
                          cancel=lambda: job.get("cancel", False))
        job["state"] = "rendering"
        # each model's version, for the bar map's hover text
        models = {"composer": version(os.path.join(CKPT_DIR, params["checkpoint"]), info["iter"])}
        if theme is not None:
            models["theme"] = version(os.path.join(CKPT_DIR, "theme.safetensors"))
        if tunes is not None:
            models["tune"] = version(os.path.join(CKPT_DIR, "melody.safetensors"))
        if ender is not None:
            models["cadence"] = version(os.path.join(CKPT_DIR, "cadence.safetensors"))
        if diff is not None:
            models["harmony"] = "diffusion planner: " + version(os.path.join(CKPT_DIR, "harmony_diffusion.safetensors"))
        elif harm is not None:
            models["harmony"] = "left-to-right planner: " + version(os.path.join(CKPT_DIR, "harmony.safetensors"))
        stem = stem_for(f"seed{seed}")
        job["result"] = package(tokens, f"seed {seed}", stem, form=form, who=who, models=models)
        job["result"]["info"].update(seed=seed, seconds=round(time.time() - t0, 1),
                                     checkpoint=params["checkpoint"], step=info["iter"],
                                     cadence_model=ender is not None, harmony_model=harm is not None,
                                     theme_model=theme is not None,
                                     planner="diffusion" if diff is not None else "left-to-right" if harm else None)
        job["state"] = "done"
    except Exception as e:
        traceback.print_exc()
        job["state"], job["error"] = "error", f"{type(e).__name__}: {e}"


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=FRONTEND, **kw)

    def end_headers(self):
        # the browser asks again each time (a 304 if unchanged): changes to the page show
        # up on a normal reload, without Ctrl+F5
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def log_message(self, fmt, *args):
        if "/api/job" not in (str(args[0]) if args else ""):
            super().log_message(fmt, *args)

    def send_json(self, obj, code=200):
        body = json.dumps(obj).encode("utf8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def translate_path(self, path):
        # /samples/... is served from the project root, everything else from frontend/
        p = urlparse(path).path
        if p.startswith("/samples/"):
            return os.path.join(ROOT, *p.lstrip("/").split("/"))
        return super().translate_path(path)

    def do_GET(self):
        url = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(url.query).items()}
        if url.path == "/api/status":
            import torch
            import harmony as H
            return self.send_json({"checkpoints": checkpoints(),
                                   "device": "cuda" if torch.cuda.is_available() else "cpu",
                                   "diffusion": os.path.exists(os.path.join(CKPT_DIR, "harmony_diffusion.safetensors")),
                                   "forms": [{"id": k, "name": f["name"], "bars": f["bars"]}
                                             for k, f in forms().items()]})
        if url.path == "/api/job":
            job = _jobs.get(q.get("id"))
            if not job:
                return self.send_json({"error": "unknown job"}, 404)
            out = {k: v for k, v in job.items() if k != "cancel"}
            if job["state"] == "queued":
                out["ahead"] = QUEUE.ahead(q.get("id"))
            return self.send_json(out)
        if url.path == "/api/load":
            stem = os.path.basename(q.get("stem", ""))
            tokens = read_tokens(stem)
            if tokens is None:
                return self.send_json({"error": "no such piece"}, 404)
            return self.send_json(package(tokens, stem, stem, save=False))
        if url.path == "/api/perform":
            stem = os.path.basename(q.get("stem", ""))
            tokens = read_tokens(stem)
            if tokens is None or not pianist():
                return self.send_json({"error": "no such piece or no AI pianist"}, 404)
            seed = int(q.get("seed", _seed(stem)))
            return self.send_json(pianist()[0].perform(pianist()[1], tokens, seed=seed,
                                                       expression=float(q.get("expr", 1.0))))
        return super().do_GET()

    def do_POST(self):
        url = urlparse(self.path)
        length = int(self.headers.get("Content-Length", 0))
        params = json.loads(self.rfile.read(length) or b"{}")
        if url.path == "/api/generate":
            if not params.get("checkpoint"):
                ck = checkpoints()
                if not ck:
                    return self.send_json({"error": "no checkpoints in checkpoints/"}, 400)
                params["checkpoint"] = "composer.safetensors" if "composer.safetensors" in ck else ck[-1]
            job_id = uuid.uuid4().hex[:8]
            _jobs[job_id] = {"state": "queued", "bar": 0, "bars": int(params.get("bars", 32))}
            threading.Thread(target=run_job, args=(job_id, params), daemon=True).start()
            return self.send_json({"job": job_id})
        if url.path == "/api/theme":
            try:
                with QUEUE.turn():
                    res = make_theme(params)
                return self.send_json(res)
            except Exception as e:
                traceback.print_exc()
                return self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)
        if url.path == "/api/tune":
            try:
                with QUEUE.turn():
                    res = make_tune(params)
                return self.send_json(res)
            except Exception as e:
                traceback.print_exc()
                return self.send_json({"error": f"{type(e).__name__}: {e}"}, 500)
        if url.path == "/api/melody":
            try:
                key = params.get("key")
                prompt, mi = melody.to_prompt(params.get("melody", ""), params.get("time") or "4/4",
                                              int(key) if key not in (None, "") else None,
                                              params.get("mode") or None)
            except melody.MelodyError as e:
                return self.send_json({"error": str(e)})
            ids = melody.preview_tokens(prompt, mi["key"], mi["time"], mi["mode"])
            return self.send_json({"musicxml": render.musicxml(ids, title=""), "info": mi})
        if url.path == "/api/cancel":
            if params.get("job") in _jobs:
                _jobs[params["job"]]["cancel"] = True
            return self.send_json({"ok": True})
        self.send_json({"error": "not found"}, 404)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept visitors from outside this machine")
    args = ap.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"KjeldComposer: http://localhost:{args.port}  (checkpoints: {', '.join(checkpoints()) or 'none'})")
    server.serve_forever()
