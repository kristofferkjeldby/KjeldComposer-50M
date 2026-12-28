"""
Render KjeldComposer tokens for people: as sheet music (MusicXML) and as a
performance (velocities + sustain pedal) for the frontend's piano.

  musicxml(ids, title)  -> MusicXML string (grand staff, via music21)
  performance(ids)      -> dict of notes with velocities, pedal change points, bars

The tokens carry written dynamics but no pedalling, so the performance follows the
dynamics and applies a few simple rules a pianist would: melody (top right-hand note) louder than accompaniment,
bass slightly brought out, downbeat accents, a swell towards the middle of each
8-bar phrase (from the Bar_1..8 labels), a little timing/velocity randomness, and
a pedal change whenever the bass moves to a new harmony.
"""

import math
import random
from bisect import bisect_right
from collections import defaultdict
from fractions import Fraction

import tokenizer as T

# notatable lengths in ticks (24 per quarter), longest first
BINARY = [96, 72, 48, 36, 24, 18, 12, 9, 6, 3]          # whole .. 32nd, incl. dotted
TRIPLET = [32, 16, 8, 4, 2, 1]                           # half-triplet .. 64th-triplet


def _greedy(t, vals):
    parts = []
    for v in vals:
        while t >= v:
            parts.append(v)
            t -= v
    return parts


def split_ticks(t):
    """
    Split a length into notatable pieces (tied together in the score).
    Multiples of 3 ticks are ordinary (dotted) values down to 32nds; anything else
    is whole quarters plus a triplet remainder, e.g. 28 -> quarter + 16th-triplet.
    """
    if t % 3 == 0:
        return _greedy(t, BINARY)
    q = (t // T.TPQ) * T.TPQ
    return _greedy(q, BINARY) + _greedy(t - q, TRIPLET)


# -----------------------------------------------------------------------------
# Sheet music

def _bars_and_notes(ids):
    notes, meta = T.decode(ids)
    bars = meta["bars"] or [{"start": 0, "length": T.bar_ticks((4, 4)), "label": 1,
                             "time": (4, 4), "key": 0}]
    # add bars at the end for notes that ring past the last barline
    end = max((n["start"] + n["dur"] for n in notes), default=0)
    while bars[-1]["start"] + bars[-1]["length"] < end:
        b = bars[-1]
        bars.append({**b, "start": b["start"] + b["length"], "label": b["label"] % T.PHRASE + 1})
    return notes, bars


def _segments(notes, bars):
    """Notes -> per (bar, hand) segments, split at barlines with tie flags."""
    starts = [b["start"] for b in bars]
    out = defaultdict(list)
    for n in notes:
        s, e = n["start"], n["start"] + n["dur"]
        bi = max(0, bisect_right(starts, s) - 1)
        first = True
        while s < e and bi < len(bars):
            b = bars[bi]
            bend = b["start"] + b["length"]
            seg_end = min(e, bend)
            if seg_end > s:
                out[(bi, n["hand"])].append({
                    "start": s - b["start"], "dur": seg_end - s, "pitch": n["pitch"],
                    "tie_stop": not first, "tie_start": seg_end < e,
                })
                first = False
            s = seg_end
            bi += 1
    return out


SHARP_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
FLAT_NAMES = ["C", "D-", "D", "E-", "E", "F", "G-", "G", "A-", "A", "B-", "B"]


def _spell(m21, midi, key):
    """Sharps in sharp keys (and C major / A minor), flats in flat keys."""
    name = (FLAT_NAMES if key < 0 else SHARP_NAMES)[midi % 12]
    return m21.pitch.Pitch(f"{name}{midi // 12 - 1}")


def _element(m21, chord_notes, ticks, key, tie_start, tie_stop):
    """One notatable note/chord/rest of `ticks` length."""
    ql = Fraction(ticks, T.TPQ)
    if not chord_notes:
        el = m21.note.Rest(quarterLength=ql)
    elif len(chord_notes) == 1:
        el = m21.note.Note(_spell(m21, chord_notes[0], key), quarterLength=ql)
    else:
        el = m21.chord.Chord([_spell(m21, p, key) for p in chord_notes], quarterLength=ql)
    if chord_notes:
        if tie_start and tie_stop:
            el.tie = m21.tie.Tie("continue")
        elif tie_start:
            el.tie = m21.tie.Tie("start")
        elif tie_stop:
            el.tie = m21.tie.Tie("stop")
    return el


def _append(m21, stream_, pitches, ticks, key, tie_start=False, tie_stop=False, hidden=False):
    """Append a note/chord/rest (split into tied notatable pieces); returns the first piece."""
    parts = split_ticks(ticks)
    first = None
    for k, t in enumerate(parts):
        el = _element(m21, pitches, t, key,
                      tie_start=tie_start or k < len(parts) - 1,
                      tie_stop=tie_stop or k > 0)
        if hidden and not pitches:
            el.style.hideObjectOnPrint = True
        stream_.append(el)
        first = first or el
    return first


def _voices(segs):
    """Group segments into chords and pack the chords into non-overlapping voices."""
    chords = defaultdict(list)
    for s in segs:
        chords[(s["start"], s["dur"], s["tie_start"], s["tie_stop"])].append(s["pitch"])
    voices = []                                    # each: (end, [chord...])
    for (start, dur, ts, tp), pitches in sorted(chords.items()):
        for v in voices:
            if v[0] <= start:
                v[0] = start + dur
                v[1].append((start, dur, sorted(pitches), ts, tp))
                break
        else:
            voices.append([start + dur, [(start, dur, sorted(pitches), ts, tp)]])
    return [v[1] for v in voices]


_TEXT = {"Rit": "rit.", "Accel": "accel.", "ATempo": "a tempo"}


def _place_marks(m21, m, b, marks, bi):
    """Dynamics and tempo words of bar bi into the right-hand measure m."""
    for mk in marks:
        if mk["bar"] != bi:
            continue
        off = Fraction(max(0, mk["pos"] - b.get("lead", 0)), T.TPQ)     # (a pickup bar starts late)
        k = mk["kind"]
        if k.startswith("Dyn_"):
            d = m21.dynamics.Dynamic(k[4:])
            d.placement = "below"
            m.insert(off, d)
        elif k in _TEXT:
            te = m21.expressions.TextExpression(_TEXT[k])
            te.style.fontStyle = "italic"
            te.placement = "above"
            m.insert(off, te)


def _hairpins_and_fermatas(m21, marks, at_tick):
    """Cresc/Dim with a HairpinEnd -> wedges between right-hand notes (else 'cresc.' text);
    Fermata -> on the right-hand note there (left hand if the right hand has none)."""
    ticks = sorted(at_tick["R"])
    by_tick = sorted(marks, key=lambda x: x["tick"])
    spanners = []
    for i, mk in enumerate(by_tick):
        k, t = mk["kind"], mk["tick"]
        if k == "Fermata":
            el = at_tick["R"].get(t) or at_tick["L"].get(t)
            if el is not None:
                el.expressions.append(m21.expressions.Fermata())
        elif k in ("Cresc", "Dim"):
            end = next((x["tick"] for x in by_tick[i + 1:] if x["kind"] in ("HairpinEnd", "Cresc", "Dim")
                        and x["tick"] > t), None)
            closes = end is not None and next(x for x in by_tick[i + 1:] if x["tick"] == end and
                                               x["kind"] in ("HairpinEnd", "Cresc", "Dim"))["kind"] == "HairpinEnd"
            inside = [x for x in ticks if t <= x < end] if closes else []
            if closes and len(inside) >= 2:
                sp = (m21.dynamics.Crescendo if k == "Cresc" else m21.dynamics.Diminuendo)(
                    at_tick["R"][inside[0]], at_tick["R"][inside[-1]])
                sp.placement = "below"
                spanners.append(sp)
            else:
                el = at_tick["R"].get(t) or (at_tick["R"][ticks[-1]] if ticks else None)
                te = m21.expressions.TextExpression("cresc." if k == "Cresc" else "dim.")
                te.style.fontStyle = "italic"
                te.placement = "below"
                if el is not None:
                    el.activeSite.insert(el.offset, te)
    return spanners


def musicxml(ids, title="KjeldComposer", sub=None):
    import music21 as m21
    from music21.musicxml.m21ToXml import GeneralObjectExporter

    notes, bars = _bars_and_notes(ids)
    segs = _segments(notes, bars)
    marks = T.decode(ids)[1]["marks"]
    at_tick = {"R": {}, "L": {}}           # absolute tick -> first visible note/rest there

    score = m21.stream.Score()
    score.metadata = m21.metadata.Metadata(title=title, composer="KjeldComposer")
    if sub:
        score.metadata.movementName = sub          # the small line under the title
    staves = {"R": m21.stream.PartStaff(id="RH"), "L": m21.stream.PartStaff(id="LH")}
    clef_now = {"R": None, "L": None}

    # a pickup (Bar_0 first): its notes sit at the end of a full-length bar in the
    # tokens; in the score the bar is cut to start at its first note, numbered 0
    lead = 0
    if bars and bars[0]["label"] == 0 and len(bars) > 1:
        lead = min((s["start"] for h in "RL" for s in segs.get((0, h), [])), default=0)
    for bi, b in enumerate(bars):
        prev = bars[bi - 1] if bi else None
        if bi == 0 and lead:
            b = {**b, "start": b["start"] + lead, "length": b["length"] - lead, "lead": lead}
            for h in "RL":
                segs[(0, h)] = [{**s, "start": s["start"] - lead} for s in segs.get((0, h), [])]
        for hand, part in staves.items():
            m = m21.stream.Measure(number=bi if bars[0]["label"] == 0 and lead else bi + 1)
            if bi == 0 and lead:
                m.paddingLeft = Fraction(lead, T.TPQ)
            if prev is None or b["time"] != prev["time"]:
                m.insert(0, m21.meter.TimeSignature(f"{b['time'][0]}/{b['time'][1]}"))
            if prev is None or b["key"] != prev["key"]:
                m.insert(0, m21.key.KeySignature(b["key"]))
            tempo = b.get("tempo") or 0
            if hand == "R" and tempo and (prev is None or tempo != (prev.get("tempo") or 0)):
                mm = m21.tempo.MetronomeMark(text=T.TEMPO_NAMES[tempo])
                m.insert(0, mm)

            hs = segs.get((bi, hand), [])
            # clef follows the register this hand is actually playing in
            if hs:
                avg = sum(s["pitch"] for s in hs) / len(hs)
                want = ("bass" if avg < 55 else "treble") if hand == "R" else ("treble" if avg > 64 else "bass")
            else:
                want = clef_now[hand] or ("treble" if hand == "R" else "bass")
            if want != clef_now[hand]:
                m.insert(0, m21.clef.TrebleClef() if want == "treble" else m21.clef.BassClef())
                clef_now[hand] = want

            voices = _voices(hs)
            if not voices:
                r = m21.note.Rest(quarterLength=Fraction(b["length"], T.TPQ))
                r.fullMeasure = True
                m.append(r)
                at_tick[hand].setdefault(b["start"], r)
            if hand == "R":
                _place_marks(m21, m, b, marks, bi)
            for vi, chords in enumerate(voices):
                target = m21.stream.Voice(id=str(vi + 1)) if len(voices) > 1 else m
                cur = 0
                for start, dur, pitches, ts, tp in chords:
                    if start > cur:
                        r = _append(m21, target, [], start - cur, b["key"], hidden=vi > 0)
                        if vi == 0:
                            at_tick[hand].setdefault(b["start"] + cur, r)
                    el = _append(m21, target, pitches, dur, b["key"], tie_start=ts, tie_stop=tp)
                    if not tp:
                        at_tick[hand].setdefault(b["start"] + start, el)
                    cur = start + dur
                if cur < b["length"] and vi == 0:
                    r = _append(m21, target, [], b["length"] - cur, b["key"])
                    at_tick[hand].setdefault(b["start"] + cur, r)
                if target is not m:
                    # two or more voices on a staff: the higher voice's stems up, the lower
                    # one's down, so they do not cross (a held bass under moving eighths)
                    hi = sum(sum(c[2]) / len(c[2]) for c in chords if c[2]) / max(1, sum(1 for c in chords if c[2]))
                    others = [sum(sum(c[2]) / len(c[2]) for c in v if c[2]) / max(1, sum(1 for c in v if c[2]))
                              for j, v in enumerate(voices) if j != vi]
                    up = hi >= sum(others) / len(others)
                    for el in target.notes:
                        el.stemDirection = "up" if up else "down"
                    m.insert(0, target)
            part.append(m)

    for sp in _hairpins_and_fermatas(m21, marks, at_tick):
        staves["R"].insert(0, sp)
    for part in staves.values():                      # final double barline
        measures = part.getElementsByClass(m21.stream.Measure)
        if measures:
            measures[-1].rightBarline = m21.bar.Barline("final")
    staves["R"].insert(0, m21.instrument.Piano())
    for part in staves.values():
        score.insert(0, part)
    score.insert(0, m21.layout.StaffGroup([staves["R"], staves["L"]], symbol="brace",
                                          barTogether=True, name="Piano"))
    return _fix_tempo_xml(GeneralObjectExporter(score).parse().decode("utf8"))


def _fix_tempo_xml(xml):
    """music21 writes a MetronomeMark as an empty <words /> direction carrying the
    <sound tempo>, plus the tempo word in a second direction. OpenSheetMusicDisplay
    crashes on the empty <words /> ('TempoExpressions'), so move the <sound> into the
    tempo word's direction and drop the empty one."""
    import re
    empty = re.compile(r'[ \t]*<direction[^>]*>\s*<direction-type>\s*<words\s*/>\s*</direction-type>'
                       r'(?:(?!</direction>).)*?(<sound tempo="[^"]*"\s*/>)(?:(?!</direction>).)*?</direction>\s*\n?',
                       re.S)
    out, pos = [], 0
    for m in empty.finditer(xml):
        out.append(xml[pos:m.start()])
        rest = xml[m.end():]
        word = re.match(r'(\s*<direction[^>]*>\s*<direction-type>\s*<words[^>]*>[^<]+</words>(?:(?!</direction>).)*?)(</direction>)',
                        rest, re.S)
        if word and "<sound" not in word.group(1):
            out.append(word.group(1) + "  " + m.group(1) + "\n      " + word.group(2))
            pos = m.end() + word.end()
        else:
            pos = m.end()                         # no tempo word next to it: drop it
    out.append(xml[pos:])
    return "".join(out)


# -----------------------------------------------------------------------------
# Performance

def _beat_ticks(time):
    n, d = time
    if d == 8 and n % 3 == 0 and n > 3:
        return 3 * T.TPQ // 2          # compound meter: dotted-quarter beat
    return 4 * T.TPQ // d


LEVEL_VEL = {"ppp": 30, "pp": 40, "p": 52, "mp": 62, "mf": 72, "f": 84, "ff": 96, "fff": 106}


def _loudness(marks, bars):
    """
    tick -> right-hand base velocity from the written dynamics: the current level
    (mf-ish 68 before the first marking), hairpins ramping +-12 towards their end
    (HairpinEnd, the next dynamic, or two bars), fp = loud attack then p.
    Returns (base(tick), accents{tick: extra velocity}).
    """
    marks = sorted(marks, key=lambda x: x["tick"])
    bar_len = bars[0]["length"] if bars else 4 * T.TPQ
    levels, ramps, accents = [(0, 68)], [], {}
    for i, mk in enumerate(marks):
        k, t = mk["kind"], mk["tick"]
        if k.startswith("Dyn_") and k[4:] in LEVEL_VEL:
            levels.append((t, LEVEL_VEL[k[4:]]))
        elif k == "Dyn_sf":
            accents[t] = accents.get(t, 0) + 18
        elif k == "Dyn_fp":
            accents[t] = accents.get(t, 0) + 14
            levels.append((t + 1, LEVEL_VEL["p"]))
        elif k in ("Cresc", "Dim"):
            end = next((x["tick"] for x in marks[i + 1:] if x["tick"] > t and
                        (x["kind"] in ("HairpinEnd", "Cresc", "Dim") or x["kind"].startswith("Dyn_"))),
                       t + 2 * bar_len)
            ramps.append((t, min(end, t + 4 * bar_len), 12 if k == "Cresc" else -12))
    lt = [t for t, _ in levels]

    def base(tick):
        v = levels[bisect_right(lt, tick) - 1][1]
        for a, b, amount in ramps:
            if a <= tick < b:
                v += amount * (tick - a) / max(1, b - a)
        return v
    return base, accents


def performance(ids, seed=0):
    rng = random.Random(seed)
    notes, bars = _bars_and_notes(ids)
    starts = [b["start"] for b in bars]
    meta = T.decode(ids)[1]
    marks = meta["marks"]
    base, accents = _loudness(marks, bars)
    has_dyn = any(m["kind"].startswith("Dyn_") for m in marks)

    onsets = defaultdict(list)
    for k, n in enumerate(notes):
        onsets[(n["start"], n["hand"])].append(k)

    out = []
    for k, n in enumerate(notes):
        b = bars[max(0, bisect_right(starts, n["start"]) - 1)]
        pos = n["start"] - b["start"]
        same = [notes[j]["pitch"] for j in onsets[(n["start"], n["hand"])]]
        v = base(n["start"]) - (0 if n["hand"] == "R" else 14) + accents.get(n["start"], 0)
        if n["hand"] == "R":
            v += 12 if n["pitch"] == max(same) else -6        # melody vs inner voices
        elif n["pitch"] == min(same):
            v += 5                                           # bass line
        if pos == 0:
            v += 7                                           # downbeat
        elif pos % _beat_ticks(b["time"]) == 0:
            v += 2
        lab = b["label"]
        swell = 4 if has_dyn else 8                          # gentler when the score has dynamics
        v += swell * math.sin(math.pi * (lab - 0.5) / 8) - swell / 2 if lab else -2   # phrase swell
        v += rng.gauss(0, 3)
        out.append({"t": n["start"], "d": n["dur"], "p": n["pitch"], "h": n["hand"],
                    "v": int(max(20, min(112, v))), "j": round(rng.gauss(0, 0.006), 4)})

    # pedal: change at every bar start and whenever the lowest sounding new bass note
    # moves to another pitch class (a new harmony)
    changes = {b["start"] for b in bars}
    bass_pc = None
    for (t, hand), ks in sorted(onsets.items()):
        if hand != "L":
            continue
        pc = min(notes[j]["pitch"] for j in ks) % 12
        if pc != bass_pc:
            changes.add(t)
            bass_pc = pc
    end = max((n["start"] + n["dur"] for n in notes), default=0)
    return {
        "tpq": T.TPQ,
        "notes": out,
        "pedal_changes": sorted(changes),
        "bars": [{"start": b["start"], "length": b["length"], "label": b["label"],
                  "time": list(b["time"]), "key": b["key"], "end": b.get("end"),
                  "tempo": b.get("tempo", 0)} for b in bars],
        "marks": [[m["tick"], m["kind"]] for m in marks],
        "tempo": meta.get("tempo") or 0,
        "end": end,
    }


# ---------------------------------------------------------------- harmony
# The bar's bass step (Deg_, semitones above the tonic) as a Roman numeral, in the
# chord a bass on that degree most often carries in the key's own scale. It is a
# reading of the bass only: a bar marked iii in major may be I6 (third in the bass).
NUMERALS = {
    "major": ["I", "♭II", "ii", "♭III", "iii", "IV", "♯IV", "V", "♭VI", "vi", "♭VII", "vii°"],
    "minor": ["i", "♭II", "ii°", "III", "♯III", "iv", "♯iv", "V", "VI", "♯vi", "VII", "vii°"],
}


def numerals(ids):
    """Per bar: the Roman numeral of its bass step ('' if none), with the new key
    named where the key signature changes (e.g. 'G: I')."""
    meta = T.decode(ids)[1]
    mode = meta.get("mode") or "major"
    out, prev_key = [], None
    for b in meta["bars"]:
        d = b.get("deg")
        txt = NUMERALS[mode][d] if d is not None else ""
        if prev_key is not None and b["key"] != prev_key:
            tonic = T.tonic(b["key"], mode)
            name = (NAMES_FLAT if b["key"] < 0 else NAMES_SHARP)[tonic]
            txt = f"{name if mode == 'major' else name.lower()}: {txt}".strip()
        prev_key = b["key"]
        out.append(txt)
    return out


NAMES_SHARP = ["C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B"]
NAMES_FLAT = ["C", "D♭", "D", "E♭", "E", "F", "G♭", "G", "A♭", "A", "B♭", "B"]


def add_harmony(xml, ids, sections=None, numerals_too=True, labels=None):
    """The MusicXML with each bar's numeral written under the bass staff at beat 1,
    and the form's section names ({bar index: name}) above the treble staff.
    None if the piece has no bass steps (no Deg_ tokens). numerals_too=False:
    the section names only (the plain score)."""
    import re
    from xml.sax.saxutils import escape
    if labels is None:                    # (given: e.g. the Melody tab's chords, V6 etc.)
        labels = numerals(ids) if numerals_too else [None] * xml.count("<measure")
    if numerals_too and not any(labels):
        return None
    sections = sections or {}
    out, pos = [], 0
    for k, m in enumerate(re.finditer(r"<measure\b[^>]*>", xml)):
        if k >= len(labels):
            break
        at = m.end()
        attr = re.match(r"\s*<attributes>.*?</attributes>", xml[at:], re.S)
        if attr:
            at += attr.end()
        out.append(xml[pos:at])
        pos = at
        if k in sections:
            out.append('\n      <direction placement="above"><direction-type>'
                       f'<words font-size="12" font-style="italic" font-weight="bold">{escape(sections[k])}</words>'
                       '</direction-type><staff>1</staff></direction>')
        if labels[k]:
            out.append('\n      <direction placement="below"><direction-type>'
                       f'<words font-size="11" font-weight="bold">{escape(labels[k])}</words>'
                       '</direction-type><staff>2</staff></direction>')
    out.append(xml[pos:])
    return "".join(out)
