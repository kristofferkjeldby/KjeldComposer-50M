"""
A user-entered opening melody -> the first bars of a piece, for the composer to
continue (generate.sample(..., prompt=...)).

Melody text: notes and rests separated by spaces, each with an optional length.

  E5/4 D5/8 C5/8 D5/4 E5 E5 E5/2 | D5/4 D5 D5/2 r/4

  note     letter A-G, optional # or b (## / bb too), octave number (C4 = middle C)
  rest     r
  length   /1 whole  /2 half  /4 quarter  /8 eighth  /16 sixteenth
           add '.' for dotted (/4. = dotted quarter), 't' for a triplet (/8t)
           no length = the same as the previous one (the first defaults to /4)
  |        an optional bar line: checked, so a bar that doesn't add up is reported

The melody goes in the right hand. It may end in the middle of a bar: the model
picks up from there.
"""

import re

import tokenizer as T

STEPS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
NOTE_RE = re.compile(r"^([A-Ga-g])(#{1,2}|b{1,2})?(-?\d)(?:/(\d+)(\.?)(t?))?$")
REST_RE = re.compile(r"^[rR](?:/(\d+)(\.?)(t?))?$")
LENGTHS = {1: 4 * T.TPQ, 2: 2 * T.TPQ, 4: T.TPQ, 8: T.TPQ // 2, 16: T.TPQ // 4}
MAX_BARS = 16


class MelodyError(ValueError):
    pass


def _length(num, dot, trip, prev):
    if num is None:
        return prev
    n = int(num)
    if n not in LENGTHS:
        raise MelodyError(f"unknown length /{n} (use /1 /2 /4 /8 /16)")
    d = LENGTHS[n]
    if dot:
        d = d * 3 // 2
    if trip:
        d = d * 2 // 3
    return d


def parse(text):
    """-> events [(pitch or None for a rest, ticks)] and the positions of '|' (ticks)."""
    events, barlines, t, prev = [], [], 0, T.TPQ
    for k, word in enumerate(text.replace("|", " | ").split()):
        if word == "|":
            barlines.append(t)
            continue
        m = NOTE_RE.match(word)
        if m:
            letter, acc, octave, num, dot, trip = m.groups()
            pitch = 12 * (int(octave) + 1) + STEPS[letter.upper()]
            pitch += (acc or "").count("#") - (acc or "").count("b")
            if not T.PITCH_LO <= pitch <= T.PITCH_HI:
                raise MelodyError(f"'{word}' is outside the piano (A0 .. C8)")
            prev = _length(num, dot, trip, prev)
            events.append((pitch, prev))
        else:
            m = REST_RE.match(word)
            if not m:
                raise MelodyError(f"can't read '{word}' (write notes like C4, F#5/8, Bb3/2. and rests like r/4)")
            prev = _length(*m.groups(), prev)
            events.append((None, prev))
        t += prev
    return events, barlines


# Krumhansl-Kessler key profiles: how strongly each scale degree belongs to a key
_MAJOR = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
_MINOR = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def guess_key(events):
    """guess_key_mode() without the mode."""
    return guess_key_mode(events)[0]


def guess_key_mode(events):
    """(key signature, "major"/"minor"). The key signature (-6..6) that fits the melody best: among the signatures
    whose scale holds the most of its notes (minor counted with its raised 7th),
    the major or minor key whose profile correlates best with how long each pitch
    class sounds (the last note counts double: melodies like to end at home)."""
    import numpy as np
    hist = np.zeros(12)
    notes = [(p, d) for p, d in events if p is not None]
    if not notes:
        return 0, "major"
    for k, (p, d) in enumerate(notes):
        hist[p % 12] += d * (2 if k == len(notes) - 1 else 1)
    best = None
    for tonic in range(12):
        for prof, minor in ((_MAJOR, False), (_MINOR, True)):
            r = np.corrcoef(hist, np.roll(prof, tonic))[0, 1] if hist.std() > 0 else 0
            sig = ((tonic + (3 if minor else 0)) * 7) % 12          # sharps of the relative major
            sig = sig - 12 if sig > 6 else sig
            scale = [0, 2, 3, 5, 7, 8, 10, 11] if minor else [0, 2, 4, 5, 7, 9, 11]
            inside = sum(d for p, d in notes if (p - tonic) % 12 in scale)
            score = (inside, round(float(r), 6), -abs(sig))
            if best is None or score > best[0]:
                best = (score, sig, "minor" if minor else "major")
    return best[1], best[2]


def to_prompt(text, time_sig="4/4", key=None, mode=None):
    """
    Melody text -> (prompt token ids for generate.sample, info). The prompt is the
    bars only (Bar_1 Pos_.. R Pitch_.. Dur_.. ...); sample() writes the header
    (key, time, tempo, mode) itself. info: key, mode, time, bars, notes, ticks, warnings.
    key / mode None: guessed from the melody.
    """
    events, barlines = parse(text)
    pitches = [p for p, _ in events if p is not None]
    if not pitches:
        raise MelodyError("the melody has no notes")
    n, d = (int(x) for x in time_sig.split("/"))
    bar_len = T.bar_ticks((n, d))
    g_key, g_mode = guess_key_mode(events)
    if key is None:
        key = g_key
        mode = mode or g_mode
    elif mode is None:
        mode = g_mode if g_key == key else "major"
    total = sum(dur for _, dur in events)
    n_bars = -(-total // bar_len)
    if n_bars > MAX_BARS:
        raise MelodyError(f"the melody is {n_bars} bars long: at most {MAX_BARS}, so the model has room to compose")
    warnings = [f"bar line at beat {1 + (b % bar_len) / (4 * T.TPQ / d):g} of bar {b // bar_len + 1}: "
                "the bar before it doesn't add up" for b in barlines if b % bar_len]

    toks, t, cur_bar = [], 0, -1
    for pitch, dur in events:
        bi, pos = divmod(t, bar_len)
        while cur_bar < bi:
            cur_bar += 1
            toks.append(f"Bar_{cur_bar % 8 + 1}")
        if pitch is not None:
            toks += [f"Pos_{pos}", "R", f"Pitch_{pitch}", f"Dur_{T.quantize_dur(dur)}"]
        t += dur
    return [T.STOI[x] for x in toks], {"key": key, "mode": mode, "time": f"{n}/{d}", "bars": n_bars,
                                       "notes": len(pitches), "ticks": total, "warnings": warnings,
                                       "events": [[p, dur] for p, dur in events]}


def preview_tokens(prompt, key, time_sig, mode="major"):
    """A complete token list for just the melody (to show it as sheet music)."""
    return [T.BOS, T.STOI[f"Key_{key}"], T.STOI[f"Time_{time_sig}"], T.STOI["Tempo_0"],
            T.STOI[f"Mode_{mode or 'major'}"]] + prompt + [T.EOS]
