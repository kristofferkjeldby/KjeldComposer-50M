"""
KjeldComposer tokenizer: two-staff piano MusicXML  <->  REMI-style tokens.

A piece becomes a "sentence" like:

    <bos> Key_-3 Time_3/4 Tempo_5 Mode_major
    Bar_0 Pos_48 Dyn_p R Pitch_67 Dur_24
    Bar_1 Pos_0 L Pitch_48 Dur_72 Pitch_55 Dur_72 R Pitch_72 Dur_36
          Pos_36 R Pitch_74 Dur_12
          ...
    <eos>

Tokens
  Bar_0        incomplete opening bar (pickup)
  Bar_1..8     position of the bar in an 8-bar phrase cycle. Counted from the
               first full bar, restarted at double barlines, repeat signs and
               key/time changes; a 2nd ending takes the count the 1st had.
  End_4..1     countdown on the last four bars of a piece (End_1 = final bar)
  Time_n/d     time signature (start of piece and when it changes)
  Key_k        key signature as number of sharps (+) / flats (-)
  Pos_p        onset inside the bar, in ticks; 24 ticks = one quarter note
  L / R        hand (bass staff / treble staff); written when the hand changes
  Pitch_p      MIDI pitch 21..108 (the 88 piano keys)
  Dur_d        note length in ticks (24 = quarter, 12 = eighth, 8 = triplet eighth)

  Tempo_k      tempo character, 1..6 = Largo/Grave, Adagio, Andante, Moderato/
               Allegretto, Allegro, Presto/Vivace (from the tempo word, else from
               the metronome mark); Tempo_0 = unmarked. Third header token, and
               after Bar_ (with Key_/Time_) where it changes
  Dyn_d        dynamic: ppp pp p mp mf f ff fff, sf (sf/sfz/fz/rf/rinforzando), fp
  Cresc / Dim  crescendo / diminuendo starts (hairpin or written cresc./dim.)
  HairpinEnd   end of a hairpin
  Rit / Accel  rit./rall./allargando... / accel./stringendo...
  ATempo       a tempo / Tempo I
  Fermata      fermata on the notes (or rest) at this position
  Mode_major / Mode_minor
               fourth header token: the piece is in the key signature's major key or
               its relative minor. Taken from the score where it says (DCML's expert
               key, Humdrum *c:, MusicXML <mode>, LilyPond's key), else inferred
               (infer_mode: last bass note, else pitch profile; ~96 % agree with the
               written modes)
  Deg_s        bass step of the bar: the lowest left-hand note on beat 1, in semitones
               above the piece's tonic (key signature + mode; 0 = tonic, 7 = dominant
               in major and minor alike). After the bar's header tokens, only in bars
               whose left hand plays on beat 1. A cheap harmony hint, not an analysis:
               it follows the key signature, not modulations.
  Next_s       the next bar's Deg_ step, last token of a bar's header
  Goal_s In_n  harmony model only: the next waypoint's bass step, n bars ahead
  Markings come right after the Pos_ they belong to (a Pos_ of their own if no
  note starts there), in the order Dyn_, Cresc/Dim/HairpinEnd, Rit/Accel/ATempo,
  Fermata. calando/morendo/smorzando give Dim + Rit.

Order inside one onset: left hand low->high, then right hand low->high.
Tied notes are merged into one long note. Grace notes are dropped.
Spelling (C# vs Db), articulation (staccato, accents), slurs and pedalling are
not encoded.

Usage
  python tokenizer.py score.mxl --show 80 --midi out.mid   one file
  python tokenizer.py --test data/pdmx/mxl                  round-trip test on a folder
"""

import argparse
import glob
import io
import os
import random
import re
import struct
import zipfile
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from fractions import Fraction

# -----------------------------------------------------------------------------
# Vocabulary

TPQ = 24                    # ticks per quarter note
MAX_POS = 8 * TPQ           # bars up to 8 quarters long (e.g. 4/2, 12/8 fits)
PITCH_LO, PITCH_HI = 21, 108
PHRASE = 8                  # Bar_1 .. Bar_8
ENDING = 4                  # End_4 .. End_1 on the last bars of a piece


def _dur_values():
    v = list(range(1, TPQ + 1))                      # every tick up to a quarter
    v += list(range(TPQ + 6, 4 * TPQ + 1, 6))        # 16th steps up to a whole note
    v += list(range(5 * TPQ, 16 * TPQ + 1, TPQ))     # quarter steps up to 4 whole notes
    return v


DUR_VALUES = _dur_values()

# performance markings
TEMPO_NAMES = ["unmarked", "Largo", "Adagio", "Andante", "Moderato", "Allegro", "Presto"]   # Tempo_0..6
DYNAMICS = ["ppp", "pp", "p", "mp", "mf", "f", "ff", "fff", "sf", "fp"]
MARKS_OTHER = ["Cresc", "Dim", "HairpinEnd", "Rit", "Accel", "ATempo", "Fermata"]
# order of marking tokens at one position
MARK_ORDER = [f"Dyn_{d}" for d in DYNAMICS] + MARKS_OTHER
MARK_SET = set(MARK_ORDER)
TIME_SIGS = [f"{n}/{d}" for d in (2, 4, 8, 16) for n in range(1, 17)]

SPECIAL = ["<pad>", "<bos>", "<eos>"]
VOCAB = (SPECIAL
         + [f"Bar_{i}" for i in range(PHRASE + 1)]
         + ["L", "R"]
         + [f"Time_{t}" for t in TIME_SIGS]
         + [f"Key_{k}" for k in range(-7, 8)]
         + [f"Pos_{p}" for p in range(MAX_POS)]
         + [f"Pitch_{p}" for p in range(PITCH_LO, PITCH_HI + 1)]
         + [f"Dur_{d}" for d in DUR_VALUES]
         # countdown on the last ENDING bars of a piece
         + [f"End_{k}" for k in range(1, ENDING + 1)]
         # performance markings
         + [f"Tempo_{k}" for k in range(len(TEMPO_NAMES))]
         + [f"Dyn_{d}" for d in DYNAMICS]
         + MARKS_OTHER
         # bass step per bar
         + [f"Deg_{s}" for s in range(12)]
         + ["Mode_major", "Mode_minor"]
         # cadence model (cadence_train.py): marks where the final ENDING_BARS bars begin
         + ["Ending"]
         # look-ahead: Next_s = the next bar's bass step, last in a bar's
         # header (composer); Goal_s + In_n = the next harmonic waypoint and how many
         # bars away it is (harmony model only, see harmony.py)
         + [f"Next_{s}" for s in range(12)]
         + [f"Goal_{s}" for s in range(12)]
         + [f"In_{n}" for n in range(16)])
ENDING_BARS = 8
STOI = {t: i for i, t in enumerate(VOCAB)}
ITOS = {i: t for t, i in STOI.items()}
BOS, EOS, PAD = STOI["<bos>"], STOI["<eos>"], STOI["<pad>"]


class TokenizeError(Exception):
    pass


def quantize_dur(ticks):
    """Nearest allowed duration value (ties go to the shorter one)."""
    return min(DUR_VALUES, key=lambda d: (abs(d - ticks), d))


def tonic(key, mode="major"):
    """Pitch class of the tonic of a key signature (sharps +, flats -) in a mode."""
    return (7 * key + (9 if mode == "minor" else 0)) % 12


_PROFILE_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_PROFILE_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def infer_mode(bars, method="combined"):
    """
    Major or relative minor of the opening key signature, for scores that don't say:
      final   the piece's last bass note is the major or the minor tonic
      profile how long each pitch class sounds (Krumhansl-Kessler profiles of the
              major key vs its relative minor), over the bars in the opening key
      combined  final if the last bass note is one of the two tonics, else profile
    """
    key = bars[0]["key"]
    t_maj = tonic(key)
    t_min = (t_maj + 9) % 12
    last = next((b for b in reversed(bars) if b["notes"]), None)
    final = None
    if last is not None:
        lows = [p for pos, hand, p, _ in last["notes"] if hand == "L"] or [p for _, _, p, _ in last["notes"]]
        pc = min(lows) % 12
        final = "major" if pc == t_maj else "minor" if pc == t_min else None
    if method == "final":
        return final or "major"
    if method == "combined" and final:
        return final
    hist = [0.0] * 12
    for b in bars:
        if b["key"] != key:
            continue
        for _, _, p, d in b["notes"]:
            hist[p % 12] += d
    if not any(hist):
        return "major"

    def corr(prof, t):
        xs = [prof[(pc - t) % 12] for pc in range(12)]
        mx, my = sum(xs) / 12, sum(hist) / 12
        num = sum((x - mx) * (y - my) for x, y in zip(xs, hist))
        den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in hist)) ** 0.5
        return num / den if den else 0.0
    return "minor" if corr(_PROFILE_MINOR, t_min) > corr(_PROFILE_MAJOR, t_maj) else "major"


def bass_step(notes, key, mode="major"):
    """Deg_ value of a bar: lowest left-hand note starting on beat 1 vs the tonic, or None."""
    low = [p for pos, hand, p, _ in notes if pos == 0 and hand == "L"]
    return (min(low) - tonic(key, mode)) % 12 if low else None


def bar_ticks(time):
    n, d = time
    return n * 4 * TPQ // d


# -----------------------------------------------------------------------------
# MusicXML parsing

STEP = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
SECTION_STYLES = {"light-light", "light-heavy", "heavy-light", "heavy-heavy"}


# -----------------------------------------------------------------------------
# Markings: dynamics and tempo words -> marking kinds (shared by all formats)

_DYN_ALIASES = {"sfz": "sf", "sffz": "sf", "fz": "sf", "rf": "sf", "rfz": "sf", "sfpp": "fp",
                "sfp": "fp", "fff": "fff", "ffff": "fff", "pppp": "ppp", "sff": "sf", "fzp": "fp"}

# tempo words, checked in this order (first match wins) -> Tempo_k
_TEMPO_WORDS = [
    (r"allegro moderato|allegro non (?:troppo|tanto)\b(?! vivace)", 5),
    (r"prestissimo|presto|vivacissimo|vivace|allegro (?:molto|assai|vivace)|molto allegro|schnell|rasch|\bvif\b|\bvivo\b", 6),
    (r"allegretto|moderato|tempo di (?:minuetto|menuetto|valse|marcia)|minuetto|menuetto|comodo|m[aä]ssig|mod[ée]r[ée]", 4),
    (r"allegro|animato|lebhaft|anim[ée]|\bvite\b", 5),
    (r"andantino|andante|gehend", 3),
    (r"adagietto|adagio|larghetto|langsam", 2),
    (r"larghissimo|largo|grave|lentissimo|lento|\blent\b", 1),
]


def dyn_kind(name):
    """'p', 'sfz', ... -> 'Dyn_p', 'Dyn_sf' (None if not a dynamic we encode)."""
    name = (name or "").strip().lower()
    name = _DYN_ALIASES.get(name, name)
    return f"Dyn_{name}" if name in DYNAMICS else None


def marks_from_text(text):
    """
    A written direction ('cresc.', 'poco rit.', 'Allegro ma non troppo', 'p dolce',
    'a tempo', 'calando') -> marking kinds, e.g. ['Dyn_p'] or ['Tempo_5'].
    """
    import re
    t = " ".join((text or "").lower().split())
    if not t:
        return []
    out = []
    for w in re.findall(r"[a-z]+", t):                      # stand-alone dynamics: 'sempre p'
        k = dyn_kind(w)
        if k and k not in out:
            out.append(k)
    if re.search(r"\b(rinf\w*|sforz\w*)", t):
        out.append("Dyn_sf")
    if re.search(r"\b(calando|morendo|smorz\w*|perdendo\w*|mancando)\b", t):
        out += ["Dim", "Rit"]
    else:
        if re.search(r"\b(dim\w*|decresc\w*)", t):
            out.append("Dim")
        elif re.search(r"\bcresc", t):
            out.append("Cresc")
        if re.search(r"\b(rit|ritard\w*|riten\w*|rall\w*|allarg\w*|slent\w*)\b", t):
            out.append("Rit")
    if re.search(r"\b(accel\w*|string\w*|stretto|affrett\w*|pi[uù] mosso|animando)\b", t):
        out.append("Accel")
    if re.search(r"\ba tempo\b|\btempo (i|1|primo)\b|\bin tempo\b", t):
        out.append("ATempo")
    else:
        for pat, k in _TEMPO_WORDS:
            if re.search(pat, t):
                out.append(f"Tempo_{k}")
                break
    return out


def tempo_from_qpm(qpm):
    """Metronome (quarter notes per minute) -> tempo class 1..6 (used when no tempo word)."""
    for k, top in enumerate((56, 76, 96, 116, 150), start=1):
        if qpm <= top:
            return k
    return 6


def _load_root(path):
    if path.endswith(".mxl"):
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist()
                     if not n.startswith("META-INF") and n.endswith((".xml", ".musicxml"))]
            if not names:
                raise TokenizeError("no xml in mxl")
            data = z.read(names[0])
    else:
        with open(path, "rb") as f:
            data = f.read()
    root = ET.fromstring(data)
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    if root.tag != "score-partwise":
        raise TokenizeError("not partwise")
    return root


def _time_of(t_el):
    try:
        beats = sum(int(b) for b in t_el.findtext("beats").split("+"))
        return beats, int(t_el.findtext("beat-type"))
    except Exception:
        return None


def _new_measure(time, key, notes, length, implicit=False, section_start=False, ending=None,
                 time_changed=False, key_changed=False, marks=None):
    return {"time": time, "key": key, "notes": notes, "length": length, "implicit": implicit,
            "section_start": section_start, "ending": ending,
            "time_changed": time_changed, "key_changed": key_changed,
            "marks": marks or []}        # [onset_q, kind]; kind is a marking token or TempoNum_k


_UNIT_Q = {"whole": 4, "half": 2, "quarter": 1, "eighth": Fraction(1, 2), "16th": Fraction(1, 4),
           "32nd": Fraction(1, 8), "breve": 8}


def _direction_marks(el):
    """MusicXML <direction> -> marking kinds."""
    out = []
    for dt in el.findall("direction-type"):
        for c in dt:
            if c.tag == "dynamics":
                for d in c:
                    k = dyn_kind(d.text if d.tag == "other-dynamics" else d.tag)
                    if k:
                        out.append(k)
            elif c.tag == "wedge":
                out.append({"crescendo": "Cresc", "diminuendo": "Dim", "stop": "HairpinEnd"}.get(c.get("type"), ""))
            elif c.tag == "words":
                out += marks_from_text(c.text)
            elif c.tag == "metronome":
                try:
                    q = _UNIT_Q[c.findtext("beat-unit")] * (Fraction(3, 2) if c.find("beat-unit-dot") is not None else 1)
                    out.append(f"TempoNum_{tempo_from_qpm(float(c.findtext('per-minute')) * q)}")
                except (KeyError, TypeError, ValueError):
                    pass
    snd = el.find("sound")
    if snd is not None and snd.get("tempo") and not any(k.startswith("TempoNum") for k in out):
        try:
            out.append(f"TempoNum_{tempo_from_qpm(float(snd.get('tempo')))}")
        except ValueError:
            pass
    return [k for k in out if k]


def _parse_part(part, forced_hand, stats):
    """One MusicXML <part> -> list of raw measures. forced_hand puts every note in one hand."""
    divisions = 1
    time, key = (4, 4), 0
    raw = []
    ties = {}                # (hand, pitch) -> note list of an open tie
    next_section = False

    for mi, m in enumerate(part.findall("measure")):
        start_time, start_key = time, key
        cur = Fraction(0)    # cursor in quarters from measure start
        far = Fraction(0)    # furthest point reached
        last_onset = Fraction(0)
        notes = []           # [onset_q, hand, pitch, dur_q]
        marks = []           # [onset_q, kind]
        section_start, next_section = next_section, False
        ending = None

        for el in m:
            tag = el.tag
            if tag == "attributes":
                divisions = int(el.findtext("divisions") or divisions)
                f = el.findtext("key/fifths")
                if f is not None:
                    key = max(-7, min(7, int(f)))
                t = el.find("time")
                if t is not None:
                    time = _time_of(t) or time
            elif tag == "backup":
                cur -= Fraction(int(el.findtext("duration")), divisions)
            elif tag == "forward":
                cur += Fraction(int(el.findtext("duration")), divisions)
                far = max(far, cur)
            elif tag == "barline":
                loc = el.get("location", "right")
                style = el.findtext("bar-style")
                rep = el.find("repeat")
                end = el.find("ending")
                if end is not None and end.get("type") == "start":
                    ending = (end.get("number") or "1").split(",")[0].strip()
                if loc == "left" and ((rep is not None and rep.get("direction") == "forward")
                                      or style in SECTION_STYLES):
                    section_start = True
                if loc == "right" and ((rep is not None and rep.get("direction") == "backward")
                                       or style in SECTION_STYLES):
                    next_section = True
            elif tag == "direction":
                off = Fraction(int(el.findtext("offset") or 0), divisions)
                marks += [[cur + off, k] for k in _direction_marks(el)]
            elif tag == "note":
                if el.find("grace") is not None:
                    stats["grace_dropped"] += 1
                    continue
                dur = Fraction(int(el.findtext("duration") or 0), divisions)
                is_chord = el.find("chord") is not None
                onset = last_onset if is_chord else cur
                if not is_chord:
                    last_onset = cur
                    cur += dur
                    far = max(far, cur)
                for nt in el.findall("notations"):
                    if nt.find("fermata") is not None:
                        marks.append([onset, "Fermata"])
                    for d in nt.findall("dynamics"):
                        for x in d:
                            k = dyn_kind(x.tag)
                            if k:
                                marks.append([onset, k])
                if el.find("rest") is not None or el.find("cue") is not None:
                    continue
                p = el.find("pitch")
                if p is None:          # unpitched
                    continue
                pitch = (12 * (int(p.findtext("octave")) + 1) + STEP[p.findtext("step")]
                         + round(float(p.findtext("alter") or 0)))
                if forced_hand:
                    hand = forced_hand
                else:
                    hand = "R" if (el.findtext("staff") or "1").strip() == "1" else "L"
                tie_types = {t.get("type") for t in el.findall("tie")}
                k = (hand, pitch)
                if "stop" in tie_types and k in ties:
                    ties[k][3] += dur
                    if "start" not in tie_types:
                        del ties[k]
                    continue
                note = [onset, hand, pitch, dur]
                notes.append(note)
                if "start" in tie_types:
                    ties[k] = note

        raw.append(_new_measure(time, key, notes, far, m.get("implicit") == "yes",
                                section_start, ending,
                                time != start_time and mi > 0, key != start_key and mi > 0,
                                marks=marks))
    return raw


def _merge_parts(upper, lower):
    """Two single-staff parts (treble on top, bass below) -> one two-hand measure list."""
    if len(upper) != len(lower):
        raise TokenizeError("parts differ in length")
    out = []
    for a, b in zip(upper, lower):
        m = dict(a)
        m["notes"] = a["notes"] + b["notes"]
        m["marks"] = a["marks"] + b["marks"]
        m["length"] = max(a["length"], b["length"])
        m["section_start"] = a["section_start"] or b["section_start"]
        m["ending"] = a["ending"] or b["ending"]
        out.append(m)
    return out


def _merge_song(voice, piano, stats):
    """A song: voice part + two-staff piano part -> piano solo with the sung melody in the
    right hand (as in a piano arrangement of the song). A voice note the piano's right
    hand already plays (same onset and pitch) is not doubled; the voice's own dynamics
    are dropped (they are the singer's)."""
    if len(voice) != len(piano):
        raise TokenizeError("parts differ in length")
    out = []
    for v, p in zip(voice, piano):
        m = dict(p)
        have = {(on, pitch) for on, hand, pitch, _ in p["notes"] if hand == "R"}
        extra = [n for n in v["notes"] if (n[0], n[2]) not in have]
        stats["song melody notes"] += len(extra)
        m["notes"] = p["notes"] + extra
        m["length"] = max(v["length"], p["length"])
        out.append(m)
    return out


def _staves(part):
    return (part.findtext("measure/attributes/staves") or "1").strip()


def _raw_from_root(root, stats):
    parts = root.findall("part")
    if len(parts) == 1:
        raw = _parse_part(parts[0], None, stats)
    elif len(parts) == 2 and _staves(parts[0]) == "1" and _staves(parts[1]) == "2":
        raw = _merge_song(_parse_part(parts[0], "R", stats), _parse_part(parts[1], None, stats), stats)
    elif len(parts) == 2:
        raw = _merge_parts(_parse_part(parts[0], "R", stats), _parse_part(parts[1], "L", stats))
    else:
        raise TokenizeError(f"{len(parts)} parts")
    mode = (root.findtext(".//attributes/key/mode") or "").strip().lower()
    if raw and mode in ("major", "minor"):
        raw[0]["mode_hint"] = mode                 # written in the score (Humdrum *c: too)
    return raw


def _strip_spines(text, drop=("**fing",)):
    """
    Remove whole Humdrum spines of the given types (e.g. fingering), following spine
    splits (*^), merges (*v), exchanges (*x) and terminations (*-). music21 attaches a
    **dynam spine to the **kern spine directly left of it, so a **fing spine in
    between makes it drop every dynamic (the Chopin first editions) -- as does a
    **dynam spine without a *staff assignment, which gets *staff1/2 here.
    """
    import re
    out, types = [], []
    for line in text.split("\n"):
        if not line or line.startswith("!!"):
            out.append(line)
            continue
        cols = line.split("\t")
        if line.startswith("**"):
            types = cols[:]
        if len(cols) != len(types):              # unexpected layout: leave the file alone
            return text
        if any(c.startswith("*staff") for c in cols):     # dynamics without a staff: both
            cols = ["*staff1/2" if t == "**dynam" and c == "*" else c for c, t in zip(cols, types)]
        if not line.startswith(("*", "!", "=")):          # data line: keep plain dynamics only
            cols = ["." if t == "**dynam" and not re.fullmatch(r"[pmfsrz<>()]+|\.", c.strip()) else c
                    for c, t in zip(cols, types)]
        keep = [c for c, t in zip(cols, types) if t not in drop]
        out.append("\t".join(keep))
        if all(c.startswith("*") for c in cols) and any(c in ("*^", "*v", "*x", "*-", "*+") for c in cols):
            new, i = [], 0
            while i < len(cols):
                c, t = cols[i], types[i]
                if c == "*^":
                    new += [t, t]
                elif c == "*v":
                    while i + 1 < len(cols) and cols[i + 1] == "*v":
                        i += 1
                    new.append(t)
                elif c == "*-":
                    pass
                elif c == "*x" and i + 1 < len(cols) and cols[i + 1] == "*x":
                    new += [types[i + 1], t]
                    i += 1
                elif c == "*+":
                    new += [t, "**new"]
                else:
                    new.append(t)
                i += 1
            types = new
    return "\n".join(out)


def _kern_root(path):
    """Humdrum **kern -> MusicXML tree via music21 (only needed for .krn files)."""
    import music21
    from music21.musicxml.m21ToXml import GeneralObjectExporter
    with open(path, encoding="utf8", errors="replace") as f:
        text = f.read()
    score = music21.converter.parse(path, format="humdrum")
    if "**fing" in text or "**dynam" in text:
        # the cleaned text gives music21 the dynamics; keep it only if the notes are identical
        try:
            alt = music21.converter.parseData(_strip_spines(text), format="humdrum")
            sig = lambda sc: sorted((float(n.getOffsetInHierarchy(sc)), str(n.pitches), float(n.quarterLength))
                                    for n in sc.recurse().notes)
            if sig(alt) == sig(score):
                score = alt
        except Exception:                          # noqa: BLE001 - fall back to the original
            pass
    root = ET.fromstring(GeneralObjectExporter(score).parse())
    for el in root.iter():
        if "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


_MSCX_DUR = {"long": 16, "breve": 8, "whole": 4, "half": 2, "quarter": 1, "eighth": Fraction(1, 2),
             "16th": Fraction(1, 4), "32nd": Fraction(1, 8), "64th": Fraction(1, 16),
             "128th": Fraction(1, 32)}
_MSCX_GRACE = {"acciaccatura", "appoggiatura", "grace4", "grace8", "grace16", "grace32",
               "grace8after", "grace16after", "grace32after"}


def _dcml_marks(mscx_path):
    """
    Markings from a MuseScore 3 file (the DCML corpora's source): dynamics, tempo,
    hairpins, staff texts (cresc., rit., a tempo ...) and fermatas.
    Returns {mc: [[onset_q, kind], ...]}, mc = measure count from 1, as in the tsv tables.
    MuseScore writes such elements just before the chord/rest they belong to, so
    their position is the running time of the voice they appear in.
    """
    out = defaultdict(list)
    if not os.path.isfile(mscx_path):
        return out
    score = ET.parse(mscx_path).getroot().find("Score")
    if score is None:
        return out
    text_of = lambda e: "".join(e.find("text").itertext()) if e.find("text") is not None else ""
    for staff in score.findall("Staff"):
        for mc, meas in enumerate(staff.findall("Measure"), start=1):
            for voice in meas.findall("voice"):
                cur = Fraction(0)
                tuplets = []                                   # stack of ratios
                for el in voice:
                    tag = el.tag
                    if tag in ("Chord", "Rest"):
                        for a in el.findall("Articulation"):
                            if "fermata" in (a.findtext("subtype") or "").lower():
                                out[mc].append([cur, "Fermata"])
                        if tag == "Chord" and any(el.find(g) is not None for g in _MSCX_GRACE):
                            continue
                        dt = el.findtext("durationType")
                        if dt == "measure":
                            d = Fraction(el.findtext("duration") or "1") * 4
                        else:
                            d = _MSCX_DUR.get(dt, 0)
                            dots = int(el.findtext("dots") or 0)
                            d = d * (2 - Fraction(1, 2 ** dots))
                            for r in tuplets:
                                d *= r
                        cur += d
                    elif tag == "Tuplet":
                        try:
                            tuplets.append(Fraction(int(el.findtext("normalNotes")), int(el.findtext("actualNotes"))))
                        except (TypeError, ValueError, ZeroDivisionError):
                            tuplets.append(Fraction(1))
                    elif tag == "endTuplet":
                        if tuplets:
                            tuplets.pop()
                    elif tag == "location":
                        cur += Fraction(el.findtext("fractions") or "0") * 4
                    elif tag == "Dynamic":
                        k = dyn_kind(el.findtext("subtype")) or next(
                            (x for x in marks_from_text(text_of(el)) if x.startswith("Dyn_")), None)
                        if k:
                            out[mc].append([cur, k])
                    elif tag == "Tempo":
                        kinds = [x for x in marks_from_text(text_of(el)) if not x.startswith("Dyn_")]
                        try:
                            kinds.append(f"TempoNum_{tempo_from_qpm(float(el.findtext('tempo')) * 60)}")
                        except (TypeError, ValueError):
                            pass
                        out[mc] += [[cur, k] for k in kinds]
                    elif tag in ("StaffText", "Expression", "SystemText"):
                        out[mc] += [[cur, k] for k in marks_from_text(text_of(el))]
                    elif tag == "Fermata":
                        out[mc].append([cur, "Fermata"])
                    elif tag == "Spanner" and el.get("type") == "HairPin":
                        hp = el.find("HairPin")
                        if hp is not None:
                            sub = (hp.findtext("subtype") or "0").strip()
                            out[mc].append([cur, "Dim" if sub in ("1", "3") else "Cresc"])
                        elif el.find("prev") is not None:
                            out[mc].append([cur, "HairpinEnd"])
    return out


def _raw_from_dcml(notes_path, stats):
    """
    DCML corpus: <corpus>/notes/<piece>.notes.tsv plus <corpus>/measures/<piece>.measures.tsv,
    as extracted from MuseScore by the ms3 library. Times are fractions of a whole note.
    """
    import pandas as pd
    meas_path = notes_path.replace("notes", "measures")
    meas = pd.read_csv(meas_path, sep="\t", dtype=str)
    notes = pd.read_csv(notes_path, sep="\t", dtype=str)
    if (notes["staff"].astype(int) > 2).any():
        raise TokenizeError("more than two staves")
    has_grace = "gracenote" in notes
    by_mc = {mc: g for mc, g in notes.groupby(notes["mc"].astype(int))}
    corpus_dir = os.path.dirname(os.path.dirname(notes_path))
    piece = os.path.basename(notes_path)[:-len(".notes.tsv")]
    marks_by_mc = _dcml_marks(os.path.join(corpus_dir, "MS3", piece + ".mscx"))

    raw, ties = [], {}
    prev_time = prev_key = prev_mn = prev_volta = None
    next_section = False
    for row in meas.itertuples(index=False):
        n, d = row.timesig.split("/")
        time, key = (int(n), int(d)), int(row.keysig)
        repeats = row.repeats if isinstance(row.repeats, str) else ""
        barline = row.barline if isinstance(row.barline, str) else ""
        section_start = next_section or repeats == "start" or barline.startswith("start-repeat")
        next_section = repeats == "end" or barline in ("double", "end", "end-repeat")
        volta = getattr(row, "volta", None)
        volta = volta if isinstance(volta, str) else None
        ending = volta if volta and volta != prev_volta else None
        prev_volta = volta

        mnotes = []
        g = by_mc.get(int(row.mc))
        if g is not None:
            for nr in g.itertuples(index=False):
                if has_grace and isinstance(nr.gracenote, str):
                    stats["grace_dropped"] += 1
                    continue
                onset = Fraction(nr.mc_onset) * 4
                dur = Fraction(nr.duration) * 4
                hand = "R" if nr.staff == "1" else "L"
                pitch = int(nr.midi)
                k = (hand, pitch)
                tied = nr.tied if isinstance(nr.tied, str) else None
                if tied in ("0", "-1") and k in ties:
                    ties[k][3] += dur
                    if tied == "-1":
                        del ties[k]
                    continue
                note = [onset, hand, pitch, dur]
                mnotes.append(note)
                if tied == "1":
                    ties[k] = note

        raw.append(_new_measure(time, key, mnotes, Fraction(row.act_dur) * 4,
                                implicit=row.mn == prev_mn, section_start=section_start,
                                ending=ending,
                                time_changed=prev_time is not None and time != prev_time,
                                key_changed=prev_key is not None and key != prev_key,
                                marks=marks_by_mc.get(int(row.mc), [])))
        prev_time, prev_key, prev_mn = time, key, row.mn
    if raw:
        meta_path = os.path.join(corpus_dir, "metadata.tsv")
        if os.path.exists(meta_path):
            md = pd.read_csv(meta_path, sep="	", dtype=str)
            k = md.loc[md["piece"] == piece, "annotated_key"] if "annotated_key" in md else []
            if len(k) and isinstance(k.iloc[0], str) and k.iloc[0][:1].isalpha():
                raw[0]["mode_hint"] = "minor" if k.iloc[0][0].islower() else "major"   # expert key
    return raw


# -----------------------------------------------------------------------------
# Score-MIDI (LilyPond output, e.g. the Mutopia Project)

_MIDI_KEYS = {k: i for i, k in enumerate(
    ["Cb", "Gb", "Db", "Ab", "Eb", "Bb", "F", "C", "G", "D", "A", "E", "B", "F#", "C#"], start=-7)}
_MIDI_KEYS.update({k: i for i, k in enumerate(
    ["Abm", "Ebm", "Bbm", "Fm", "Cm", "Gm", "Dm", "Am", "Em", "Bm", "F#m", "C#m", "G#m", "D#m", "A#m"],
    start=-7)})


def _ly_info(midi_path):
    """
    The LilyPond source of a Mutopia MIDI (saved next to it by fetch_mutopia.py): the
    pickup length in quarters (first \\partial) and the written tempo word. The source
    is the .ly with the MIDI's own name (multi-movement editions have one per movement),
    else all .ly files of the folder when it holds a single MIDI. The pickup is only
    trusted when that source has one \\score.
    """
    folder = os.path.dirname(midi_path)
    own = os.path.splitext(midi_path)[0] + ".ly"
    if os.path.exists(own):
        lys = [own]
    elif len(glob.glob(os.path.join(folder, "*.mid"))) == 1:
        lys = sorted(glob.glob(os.path.join(folder, "*.ly")))
    else:
        lys = []
    if not lys:
        return None, None
    text = ""
    for p in lys:
        with open(p, encoding="utf8", errors="replace") as f:
            text += f.read() + "\n"
    text = re.sub(r"%\{.*?%\}", " ", text, flags=re.S)
    text = re.sub(r"%[^\n]*", " ", text)
    def length(m):
        q = Fraction(4, int(m.group(1)))
        q *= 2 - Fraction(1, 2 ** len(m.group(2)))              # dots
        if m.group(3):
            q *= Fraction(int(m.group(3)), int(m.group(4) or 1))
        return q

    partials = [length(m) for m in
                re.finditer(r"\\partial\s+(\d+)(\.*)\s*(?:\*\s*(\d+)(?:\s*/\s*(\d+))?)?", text)]
    pickup = None
    if len(re.findall(r"\\score\b", text)) <= 1:
        pickup = partials[0] if partials else Fraction(0)
    elif len(set(partials)) <= 1:
        # several \score blocks (e.g. one for print, one for MIDI) with one pickup value
        pickup = partials[0] if partials else Fraction(0)
    tempo = None
    m = re.search(r'\\tempo\s*(?:\\markup\s*\{[^}]*?)?"([^"]+)"', text)
    if m:
        tempo = m.group(1)
    else:
        m = re.search(r'\bpiece\s*=\s*"([^"]+)"', text)       # header: piece = "Allegro"
        if m:
            tempo = m.group(1)
    return pickup, tempo


def _guess_pickup(notes, bar_q):
    """Pickup length (quarters) for a score without one written down: the phase that
    puts the most long notes and bass notes on downbeats (ties prefer no pickup)."""
    step = Fraction(1, 4)
    best = (None, Fraction(0))
    k = 0
    while k * step < bar_q:
        p = k * step
        score = 0.0
        for onset, hand, _, dur in notes:
            if onset >= p and (onset - p) % bar_q == 0:
                score += min(float(dur), 4.0) + (1.0 if hand == "L" else 0.0)
        if best[0] is None or score > best[0] * 1.15:      # a clear win needed to move
            best = (score, p)
        k += 1
    return best[1]


def _raw_from_midi(path, stats):
    """
    Score-MIDI as LilyPond writes it: a control track (time signatures, tempo) and one
    track per staff ('up:...', 'down:...'; with older LilyPond versions one per voice, named
    staff:voice). Upper staff = right hand. Times are exact written values, except:
    grace notes (very short, off the grid -- dropped), and a constant shift of the
    whole piece when it starts with a grace note (removed).
    """
    import mido
    mf = mido.MidiFile(path)
    tpq = mf.ticks_per_beat
    times, keys, staves, tempo_us, midi_mode = {}, {}, {}, None, None
    for tr in mf.tracks:
        name, t, on, notes = None, 0, {}, []
        for x in tr:
            t += x.time
            if x.type == "track_name":
                name = x.name
            elif x.type == "time_signature":
                times[t] = (x.numerator, x.denominator)
            elif x.type == "key_signature" and x.key in _MIDI_KEYS:
                keys.setdefault(t, _MIDI_KEYS[x.key])
                if t == 0 and midi_mode is None:
                    midi_mode = "minor" if x.key.endswith("m") else "major"
            elif x.type == "set_tempo" and t == 0:
                tempo_us = x.tempo
            elif x.type == "note_on" and x.velocity > 0:
                on.setdefault((x.channel, x.note), []).append(t)
            elif x.type in ("note_off", "note_on") and on.get((x.channel, x.note)):
                s = on[(x.channel, x.note)].pop(0)
                notes.append((s, x.note, t - s))
        if notes:
            staff = (name or f"track{len(staves)}").split(":")[0].strip() or f"track{len(staves)}"
            staves.setdefault(staff, []).extend(notes)
    if len(staves) != 2:
        raise TokenizeError(f"{len(staves)} staves")
    grid = tpq // TPQ if tpq % TPQ == 0 else None
    if grid is None:
        raise TokenizeError(f"MIDI resolution {tpq} not a multiple of {TPQ}")

    # LilyPond's grace notes knock a staff off the grid by a few ticks, from that point
    # on (each staff on its own). The drift is under one grid step, so each onset snaps
    # to the nearest grid point. A short note whose offset differs from its neighbours'
    # in the same staff is a grace note itself: dropped, as in the other formats.
    shift = 0
    notes = []
    for hand, (staff, ns) in zip(("R", "L"), staves.items()):
        ns = sorted(ns)
        res = [s % grid for s, _, _ in ns]
        for i, (s, p, d) in enumerate(ns):
            local = Counter(res[max(0, i - 8):i] + res[i + 1:i + 9]).most_common(1)
            if local and res[i] != local[0][0] and d < tpq // 8:
                stats["grace_dropped"] += 1
                continue
            if res[i]:
                stats["onset_drift_snapped"] += 1
            notes.append((Fraction(round(s / grid), TPQ), hand, p, Fraction(max(1, round(d / grid)), TPQ)))
    if not notes:
        raise TokenizeError("no notes")
    first = min(n[0] for n in notes)
    notes = [(o - first, h, p, d) for o, h, p, d in notes]   # LilyPond may start late

    tmap = sorted((Fraction(max(0, t - shift), tpq) - first, ts) for t, ts in times.items()) or [(0, (4, 4))]
    tmap = [(max(Fraction(0), t), ts) for t, ts in tmap]
    tmap = list(dict(tmap).items())                    # last event wins at the same time
    if tmap[0][0] > 0:
        tmap.insert(0, (Fraction(0), tmap[0][1]))
    kmap = sorted((max(Fraction(0), Fraction(max(0, t - shift), tpq) - first), k) for t, k in keys.items()) or [(0, 0)]
    kmap = list(dict(kmap).items())

    pickup, tempo_word = _ly_info(path)
    bar0 = Fraction(bar_ticks(tmap[0][1]), TPQ)
    if pickup is None:
        until = tmap[1][0] if len(tmap) > 1 else None
        pickup = _guess_pickup([n for n in notes if until is None or n[0] < until], bar0)
        stats["pickup_guessed"] += 1
        if pickup:
            # checked against pieces whose source states the pickup: "no pickup" guesses
            # are right ~90 % of the time, "pickup" guesses only ~60 %: don't risk the bars
            raise TokenizeError("pickup unknown")
    pickup = pickup % bar0

    end = max(o + d for o, _, _, d in notes)
    starts = [Fraction(0)] if pickup else []
    t, ti = pickup, 0
    while t < end:
        starts.append(t)
        while ti + 1 < len(tmap) and tmap[ti + 1][0] <= t:
            ti += 1
        nxt = t + Fraction(bar_ticks(tmap[ti][1]), TPQ)
        if ti + 1 < len(tmap) and t < tmap[ti + 1][0] < nxt:
            nxt = tmap[ti + 1][0]                      # a change off our bar grid: cut there
        t = nxt
    starts.append(max(t, end))

    def at(m, x):
        v = m[0][1]
        for tt, val in m:
            if tt <= x:
                v = val
        return v

    raw, prev_time, prev_key = [], None, None
    by_bar = defaultdict(list)
    import bisect
    for o, h, p, d in notes:
        bi = bisect.bisect_right(starts, o) - 1
        by_bar[bi].append([o - starts[bi], h, p, d])
    for bi in range(len(starts) - 1):
        s, e = starts[bi], starts[bi + 1]
        time, key = at(tmap, s), at(kmap, s)
        marks = []
        if bi == 0:
            k = [m for m in marks_from_text(tempo_word or "") if m.startswith("Tempo_")]
            if k:
                marks.append([Fraction(0), k[0]])
            elif tempo_us and abs(60e6 / tempo_us - 60) > 0.5:      # 60 = LilyPond's default
                marks.append([Fraction(0), f"TempoNum_{tempo_from_qpm(60e6 / tempo_us)}"])
        raw.append(_new_measure(time, key, by_bar.get(bi, []), e - s,
                                time_changed=prev_time is not None and time != prev_time,
                                key_changed=prev_key is not None and key != prev_key,
                                marks=marks))
        prev_time, prev_key = time, key
    if raw and midi_mode:
        raw[0]["mode_hint"] = midi_mode           # LilyPond's \key x \major / \minor
    return raw


def _finalize(raw, stats):
    """Merge split measures, place the pickup, quantize to the tick grid."""
    # merge a short measure with a following implicit one (bar split around a repeat)
    bars = []
    i = 0
    while i < len(raw):
        b = raw[i]
        nominal = Fraction(bar_ticks(b["time"]), TPQ)
        if (i + 1 < len(raw) and 0 < b["length"] < nominal and raw[i + 1]["implicit"]
                and b["length"] + raw[i + 1]["length"] == nominal):
            nxt = raw[i + 1]
            b = dict(b)
            b["notes"] = b["notes"] + [[o + b["length"], h, p, d] for o, h, p, d in nxt["notes"]]
            b["marks"] = b["marks"] + [[o + b["length"], k] for o, k in nxt["marks"]]
            b["length"] = nominal
            if nxt["section_start"] or nxt["ending"]:
                # boundary inside the bar: phrase restarts at the next full bar
                if i + 2 < len(raw):
                    raw[i + 2]["section_start"] = True
            i += 2
        else:
            i += 1
        bars.append(b)

    # pickup: incomplete first bar -> notes moved to the end of the bar
    if bars and 0 < bars[0]["length"] < Fraction(bar_ticks(bars[0]["time"]), TPQ):
        shift = Fraction(bar_ticks(bars[0]["time"]), TPQ) - bars[0]["length"]
        bars[0]["notes"] = [[o + shift, h, p, d] for o, h, p, d in bars[0]["notes"]]
        bars[0]["marks"] = [[o + shift, k] for o, k in bars[0]["marks"]]
        bars[0]["pickup"] = True
        if len(bars) > 1:
            bars[1]["section_start"] = True
    for b in bars:
        b.setdefault("pickup", False)

    # quantize to the tick grid, drop out-of-range notes, dedupe
    hands = set()
    for b in bars:
        out = {}
        b["too_long"] = False
        for onset, hand, pitch, dur in b["notes"]:
            t = onset * TPQ
            pos = round(t)
            if t != pos:
                stats["onset_off_grid"] += 1
            if not PITCH_LO <= pitch <= PITCH_HI:
                stats["pitch_out_of_range"] += 1
                continue
            if pos < 0 or pos >= MAX_POS:
                b["too_long"] = True       # cadenza / overfull bar: dropped in encode()
                continue
            d_exact = dur * TPQ
            d = quantize_dur(max(1, round(d_exact)))
            if d != d_exact:
                stats["dur_rounded"] += 1
            k = (pos, hand, pitch)
            out[k] = max(out.get(k, 0), d)
            stats["notes"] += 1
            hands.add(hand)
        b["notes"] = sorted(((pos, hand, pitch, d) for (pos, hand, pitch), d in out.items()),
                            key=lambda n: (n[0], n[1] == "R", n[2]))
    if hands != {"L", "R"}:
        raise TokenizeError("one hand only")
    _finalize_marks(bars)
    return bars


def _finalize_marks(bars):
    """
    Quantize markings to the tick grid. A marking on (or past) the closing barline
    moves to the start of the next bar. Tempo goes to the bar: b["tempo"] = class
    1..6 set in this bar (a tempo word beats a metronome mark), else None. The rest
    become b["marks"] = sorted unique [(pos, kind)], one dynamic per position.
    """
    for bi, b in enumerate(bars):
        length = bar_ticks(b["time"])
        words, nums, marks = [], [], {}
        for onset, kind in b["marks"]:
            pos = max(0, round(onset * TPQ))
            if pos >= length and kind != "Fermata" and bi + 1 < len(bars):
                bars[bi + 1]["marks"].insert(0, [Fraction(0), kind])     # not quantized yet
                continue
            pos = min(pos, length - 1)
            if kind.startswith("TempoNum_"):
                nums.append(int(kind[9:]))
            elif kind.startswith("Tempo_"):
                words.append(int(kind[6:]))
            elif kind in MARK_SET:
                if kind.startswith("Dyn_"):
                    marks = {(p, k): v for (p, k), v in marks.items() if not (p == pos and k.startswith("Dyn_"))}
                marks[(pos, kind)] = True
        b["tempo"] = words[-1] if words else (nums[-1] if nums else None)
        b["marks"] = sorted(marks, key=lambda m: (m[0], MARK_ORDER.index(m[1])))


def parse(path):
    """
    Read a two-hand piano score. Supported:
      .mxl / .musicxml / .xml   one part with two staves, or two single-staff parts, or a
                                song: a voice part + a two-staff piano part (the melody
                                goes into the right hand; _merge_song)
      .krn                      Humdrum (converted with music21)
      .notes.tsv                DCML corpus tables (needs the matching .measures.tsv)
      .mid                      score-MIDI written by LilyPond (Mutopia), one track per staff
    Returns a list of bars; each bar is a dict with
      time, key, notes [(pos, hand, pitch, dur)], pickup, section_start,
      ending ('1', '2', ... or None), time_changed, key_changed, too_long
    and a stats Counter (quantization, dropped notes).
    """
    stats = Counter()
    if path.endswith(".notes.tsv"):
        raw = _raw_from_dcml(path, stats)
    elif path.lower().endswith((".mid", ".midi")):
        raw = _raw_from_midi(path, stats)
    else:
        root = _kern_root(path) if path.endswith(".krn") else _load_root(path)
        raw = _raw_from_root(root, stats)
        if path.endswith(".krn") and raw:
            with open(path, encoding="utf8", errors="replace") as f:      # *c: = C minor, *E-: = E-flat major
                m = re.search(r"^\*([a-gA-G])[#-]*:", f.read(), re.M)
            if m:
                raw[0]["mode_hint"] = "minor" if m.group(1).islower() else "major"
    return _finalize(raw, stats), stats


def phrase_labels(bars):
    """Bar_0 for a pickup, else 1..8 counting with restarts (see module docstring)."""
    labels = []
    count = 0
    saved = {}       # count before the 1st ending started
    for i, b in enumerate(bars):
        if b["pickup"]:
            labels.append(0)
            continue
        if i == 0 or b["section_start"] or b["time_changed"] or b["key_changed"]:
            count = 0
        if b["ending"] == "1":
            saved["1"] = count
        elif b["ending"] is not None and "1" in saved:
            count = saved["1"]
        count = count % PHRASE + 1
        labels.append(count)
    return labels


# -----------------------------------------------------------------------------
# Encode / decode

def encode(path, return_bars=False):
    bars, stats = parse(path)
    if not bars or stats["notes"] == 0:
        raise TokenizeError("empty")
    labels = phrase_labels(bars)

    # drop over-long bars (cadenzas written in one bar); labels of the rest stay put
    n_long = sum(b["too_long"] for b in bars)
    if n_long > 0.05 * len(bars):
        raise TokenizeError("too many over-long bars")
    stats["bars_dropped"] += n_long
    stats["notes"] -= sum(len(b["notes"]) for b in bars if b["too_long"])
    kept = [(b, lab) for b, lab in zip(bars, labels) if not b["too_long"]]
    bars, labels = [b for b, _ in kept], [lab for _, lab in kept]

    def time_tok(t):
        s = f"Time_{t[0]}/{t[1]}"
        if s not in STOI:
            raise TokenizeError(f"unsupported time signature {s}")
        return s

    tempo = bars[0].get("tempo") or 0
    mode = bars[0].get("mode_hint") or infer_mode(bars)
    toks = ["<bos>", f"Key_{bars[0]['key']}", time_tok(bars[0]["time"]), f"Tempo_{tempo}", f"Mode_{mode}"]
    for bi, (b, lab) in enumerate(zip(bars, labels)):
        toks.append(f"Bar_{lab}")
        if b["time_changed"]:
            toks.append(time_tok(b["time"]))
        if b["key_changed"]:
            toks.append(f"Key_{b['key']}")
        if bi > 0 and b.get("tempo") and b["tempo"] != tempo:
            tempo = b["tempo"]
            toks.append(f"Tempo_{tempo}")
        step = bass_step(b["notes"], b["key"], mode)
        if step is not None:
            toks.append(f"Deg_{step}")
        marks = defaultdict(list)
        for pos, kind in b.get("marks", []):
            marks[pos].append(kind)
        notes = defaultdict(list)
        for pos, hand, pitch, dur in b["notes"]:
            notes[pos].append((hand, pitch, dur))
        for pos in sorted(set(marks) | set(notes)):
            toks.append(f"Pos_{pos}")
            toks += marks[pos]
            last_hand = None
            for hand, pitch, dur in notes[pos]:
                if hand != last_hand:
                    toks.append(hand)
                    last_hand = hand
                toks += [f"Pitch_{pitch}", f"Dur_{dur}"]
    toks.append("<eos>")
    ids = add_endings([STOI[t] for t in toks])
    if return_bars:
        return ids, stats, bars, labels
    return ids, stats


def decode(ids):
    """
    Tokens -> notes. Tolerant of malformed model output.
    Returns (notes, meta) where notes are dicts with
      start, dur (absolute ticks), hand, pitch, bar (index), pos
    and meta has the first time signature, key and tempo class, plus per bar
      start, length (ticks), label (0..8), time, key, tempo (current class),
      deg (bass step, if written)
    and the markings: meta["marks"] = [{tick, bar, pos, kind}] (kind = token text).
    """
    notes = []
    time = (4, 4)
    meta = {"time": None, "key": None, "tempo": None, "mode": None, "bars": [], "marks": []}
    key, tempo = 0, 0
    bar_idx, bar_start, this_len = -1, 0, bar_ticks(time)
    pos, hand, pitch = 0, "R", None

    def flush(d):
        nonlocal pitch
        if pitch is not None and bar_idx >= 0:
            notes.append({"start": bar_start + pos, "dur": d, "hand": hand,
                          "pitch": pitch, "bar": bar_idx, "pos": pos})
        pitch = None

    for i in ids:
        t = ITOS.get(int(i), "<pad>")
        if t == "<eos>":
            break
        kind, _, val = t.partition("_")
        if kind != "Dur" and pitch is not None:
            flush(TPQ)                    # pitch without duration -> quarter
        if kind == "Bar":
            if bar_idx >= 0:
                bar_start += this_len
            bar_idx += 1
            this_len = bar_ticks(time)
            pos, hand = 0, "R"
            meta["bars"].append({"start": bar_start, "length": this_len, "label": int(val),
                                 "time": time, "key": key, "tempo": tempo})
        elif kind == "Time":
            n, d = val.split("/")
            time = (int(n), int(d))
            this_len = bar_ticks(time)
            meta["time"] = meta["time"] or time
            if meta["bars"]:
                meta["bars"][-1].update(time=time, length=this_len)
        elif kind == "Key":
            key = int(val)
            meta["key"] = meta["key"] if meta["key"] is not None else key
            if meta["bars"]:
                meta["bars"][-1]["key"] = key
        elif kind == "Pos":
            pos = int(val)
        elif t in ("L", "R"):
            hand = t
        elif kind == "Pitch":
            pitch = int(val)
        elif kind == "Dur":
            flush(int(val))
        elif kind == "End":
            if meta["bars"]:
                meta["bars"][-1]["end"] = int(val)
        elif kind == "Tempo":
            tempo = int(val)
            if meta["tempo"] is None:
                meta["tempo"] = tempo
            if meta["bars"]:
                meta["bars"][-1]["tempo"] = tempo
        elif kind == "Mode":
            meta["mode"] = val
        elif kind == "Deg":
            if meta["bars"]:
                meta["bars"][-1]["deg"] = int(val)
        elif t in MARK_SET:
            if bar_idx >= 0:
                meta["marks"].append({"tick": bar_start + pos, "bar": bar_idx, "pos": pos, "kind": t})
    if pitch is not None:
        flush(TPQ)
    return notes, meta


def add_endings(ids):
    """
    Insert End_k after the Bar_ token of each of the last ENDING bars of a piece
    (k = bars left including this one, so the final bar gets End_1). Lets the model
    learn what the approach to a final cadence looks like, and lets generation tell
    it when to end. Idempotent; works on one piece (<bos> ... <eos>).
    """
    if any(ITOS[i].startswith("End_") for i in ids):
        return list(ids)
    bar_idx = [k for k, i in enumerate(ids) if ITOS[i].startswith("Bar_")]
    last = bar_idx[-ENDING:]
    out, j = [], 0
    for k, i in enumerate(ids):
        out.append(i)
        if j < len(last) and k == last[j]:
            out.append(STOI[f"End_{len(last) - j}"])
            j += 1
    return out


HEADER_PREFIXES = ("Bar_", "End_", "Time_", "Key_", "Tempo_", "Deg_")


def add_next(ids):
    """
    Insert Next_s (the following bar's Deg_ step) at the end of each bar's header, so
    the composer knows where the harmony goes next while it writes this bar (a
    leading tone, a passing bass note). No Next_ when the next bar has no Deg_ or
    this is the last bar. Idempotent; works on one piece (<bos> ... <eos>).
    """
    if any(ITOS[i].startswith("Next_") for i in ids):
        return list(ids)
    bar_idx = [k for k, i in enumerate(ids) if ITOS[i].startswith("Bar_")]
    degs = []
    for a, b in zip(bar_idx, bar_idx[1:] + [len(ids)]):
        d = None
        for k in range(a + 1, b):
            t = ITOS[ids[k]]
            if t.startswith("Deg_"):
                d = int(t[4:])
                break
            if not t.startswith(HEADER_PREFIXES):
                break
        degs.append(d)
    insert = {}                             # position after the header -> Next_ id
    for j, a in enumerate(bar_idx[:-1]):
        if degs[j + 1] is None:
            continue
        k = a + 1
        while k < len(ids) and ITOS[ids[k]].startswith(HEADER_PREFIXES):
            k += 1
        insert[k] = STOI[f"Next_{degs[j + 1]}"]
    out = []
    for k, i in enumerate(ids):
        if k in insert:
            out.append(insert[k])
        out.append(i)
    return out


def transpose(ids, semitones):
    """Shift every pitch and key signature; None if a note leaves the piano range."""
    out = []
    for i in ids:
        t = ITOS[int(i)]
        if t.startswith("Pitch_"):
            p = int(t[6:]) + semitones
            if not PITCH_LO <= p <= PITCH_HI:
                return None
            out.append(STOI[f"Pitch_{p}"])
        elif t.startswith("Key_"):
            k = ((int(t[4:]) + 7 * semitones + 6) % 12) - 6     # stays in -6..5
            out.append(STOI[f"Key_{k}"])
        else:
            out.append(int(i))
    return out


# -----------------------------------------------------------------------------
# Minimal MIDI writer (format 1: tempo track, right hand, left hand)

def _vlq(n):
    b = [n & 0x7F]
    n >>= 7
    while n:
        b.append((n & 0x7F) | 0x80)
        n >>= 7
    return bytes(reversed(b))


def _track(events):
    data, last = b"", 0
    for t, ev in sorted(events, key=lambda e: (e[0], e[1][0] & 0xF0 != 0x80)):
        data += _vlq(t - last) + ev
        last = t
    data += _vlq(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(data)) + data


def write_midi(notes, path, meta=None, qpm=90, ppq=480):
    scale = ppq // TPQ
    n, d = (meta or {}).get("time") or (4, 4)
    tempo = int(60_000_000 / qpm)
    conductor = [(0, b"\xff\x51\x03" + tempo.to_bytes(3, "big")),
                 (0, b"\xff\x58\x04" + bytes([n, d.bit_length() - 1, 24, 8]))]
    tracks = [_track(conductor)]
    for ch, hand in enumerate(("R", "L")):
        ev = [(0, bytes([0xC0 | ch, 0]))]
        for x in notes:
            if x["hand"] != hand:
                continue
            s = x["start"] * scale
            ev.append((s, bytes([0x90 | ch, x["pitch"], 80])))
            ev.append((s + x["dur"] * scale, bytes([0x80 | ch, x["pitch"], 0])))
        tracks.append(_track(ev))
    with open(path, "wb") as f:
        f.write(b"MThd" + struct.pack(">IHHH", 6, 1, len(tracks), ppq) + b"".join(tracks))


# -----------------------------------------------------------------------------
# Tests

def roundtrip_ok(ids, bars):
    expected = sorted((bi, pos, hand, pitch, dur)
                      for bi, b in enumerate(bars) for pos, hand, pitch, dur in b["notes"])
    notes, meta = decode(ids)
    got = sorted((x["bar"], x["pos"], x["hand"], x["pitch"], x["dur"]) for x in notes)
    exp_marks = sorted((bi, pos, k) for bi, b in enumerate(bars) for pos, k in b.get("marks", []))
    got_marks = sorted((m["bar"], m["pos"], m["kind"]) for m in meta["marks"])
    exp_tempo, cur = [], bars[0].get("tempo") or 0 if bars else 0
    for b in bars:
        cur = b.get("tempo") or cur
        exp_tempo.append(cur)
    got_tempo = [b["tempo"] for b in meta["bars"]]
    return expected == got and exp_marks == got_marks and exp_tempo == got_tempo


def bar_similarity(all_bars, max_lag=16):
    """Mean Jaccard overlap of (hand, pos, pitch) between bar i and bar i+lag, per lag."""
    sums, counts = defaultdict(float), defaultdict(int)
    for bars in all_bars:
        sets = [{(h, p, q) for p, h, q, _ in b["notes"]} for b in bars if not b["pickup"]]
        for lag in range(1, max_lag + 1):
            for i in range(len(sets) - lag):
                a, b = sets[i], sets[i + lag]
                if a and b:
                    sums[lag] += len(a & b) / len(a | b)
                    counts[lag] += 1
    return {lag: sums[lag] / counts[lag] for lag in sums if counts[lag]}


def run_test(folder):
    files = sorted(glob.glob(os.path.join(folder, "**", "*.mxl"), recursive=True)
                   + glob.glob(os.path.join(folder, "**", "*.musicxml"), recursive=True))
    print(f"{len(files)} files")
    errors, stats = Counter(), Counter()
    ok_rt, n_ok, n_tokens, n_keys = 0, 0, 0, 0
    labels_all, all_bars = Counter(), []
    for f in files:
        try:
            ids, st, bars, labels = encode(f, return_bars=True)
        except TokenizeError as e:
            errors[str(e)] += 1
            continue
        except Exception as e:
            errors[f"crash: {type(e).__name__}"] += 1
            continue
        n_ok += 1
        n_tokens += len(ids)
        stats.update(st)
        labels_all.update(labels)
        all_bars.append(bars)
        ok_rt += roundtrip_ok(ids, bars)
        for s in range(-6, 6):
            t = transpose(ids, s)
            if t is not None:
                n_keys += 1
                back = transpose(t, -s)
                pitches = lambda x: [i for i in x if ITOS[i].startswith("Pitch_")]
                assert back is not None and pitches(back) == pitches(ids), f

    print(f"\nencoded {n_ok}/{len(files)}")
    for e, k in errors.most_common():
        print(f"  failed: {e:<40} {k}")
    print(f"round-trip exact: {ok_rt}/{n_ok}")
    print(f"tokens: {n_tokens:,} total, {n_tokens / max(stats['notes'], 1):.2f} per note, "
          f"vocab {len(VOCAB)}")
    print(f"notes: {stats['notes']:,}  onset off grid: {stats['onset_off_grid']:,}  "
          f"duration rounded: {stats['dur_rounded']:,}  out of range: {stats['pitch_out_of_range']:,}  "
          f"grace dropped: {stats['grace_dropped']:,}  over-long bars dropped: {stats['bars_dropped']:,}")
    print(f"transposition: on average {n_keys / max(n_ok, 1):.1f} of 12 keys fit the piano range "
          f"-> ~{n_keys / max(n_ok, 1) * n_tokens / max(n_ok, 1) * n_ok:,.0f} tokens with augmentation")
    print("bar labels: " + "  ".join(f"Bar_{k}:{labels_all[k]}" for k in range(PHRASE + 1)))

    sim = bar_similarity(all_bars)
    print("\nbar n vs bar n+lag, mean note overlap (Jaccard):")
    top = max(sim.values())
    for lag, s in sorted(sim.items()):
        print(f"  +{lag:<3} {s:.3f}  {'#' * int(40 * s / top)}")


# -----------------------------------------------------------------------------

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="a .mxl / .musicxml file")
    ap.add_argument("--show", type=int, default=60, help="print the first N tokens")
    ap.add_argument("--midi", help="write the decoded tokens to this MIDI file")
    ap.add_argument("--test", metavar="FOLDER", help="round-trip test every score in FOLDER")
    args = ap.parse_args()

    if args.test:
        run_test(args.test)
    elif args.file:
        ids, st, bars, labels = encode(args.file, return_bars=True)
        print(" ".join(ITOS[i] for i in ids[:args.show]) + (" ..." if len(ids) > args.show else ""))
        print(f"\n{len(ids):,} tokens, {st['notes']:,} notes, {len(bars)} bars, "
              f"round-trip {'OK' if roundtrip_ok(ids, bars) else 'MISMATCH'}")
        if args.midi:
            notes, meta = decode(ids)
            write_midi(notes, args.midi, meta)
            print(f"wrote {args.midi}")
    else:
        ap.print_help()
