"""
Build the AI pianist's training set from (n)ASAP (data/sources/nasap): for every
recorded performance, the score notes in playing order (repeats unfolded), the
model's input features (perform.features) and what the pianist did with each
note (perform.TARGETS).

  python -m corpus.perform_data        -> data/perform/{train,val}.pt + summary

How the targets are measured:
  - onset groups: all score notes starting together. A group's performed time is
    the median onset of its played notes (so the targets for single notes inside a
    chord -- "dev" -- are small asynchronies, e.g. a melody note played early)
  - local tempo at a group: seconds per quarter from a straight line through the
    groups within +-2 quarters of it, relative to the piece's median; this is the
    rubato curve
  - articulation: held length vs the written length at that local tempo
  - pedal: sustain (CC64 >= 64) halfway to the next group = "down"; dipping
    below 64 between the previous halfway point and this one while down again
    = a pedal change at this group
Notes the pianist missed (no aligned performed note) get no note-level targets.
Performances where less than 80 % of the score notes are aligned are skipped.
"""

import glob
import os
import random
import signal
import warnings
import multiprocessing as mp
import time
from multiprocessing import Pool

import numpy as np
import torch

import perform as P
import tokenizer as T

NASAP = os.path.join("data", "sources", "nasap")
OUT = os.path.join("data", "perform")
TIMEOUT = 120      # seconds per performance (see main)
WIN_Q = 2.0          # half-width (quarters) of the window the local tempo is measured over


def _score(part, up):
    """Unfolded partitura part -> common score format (+ ids), in playing order."""
    import partitura as pt
    sna = up.note_array(include_staff=True)
    notes, ids = [], []
    for r in sna:
        if r["duration_quarter"] <= 0:          # grace notes: no written length
            continue
        notes.append({"start": float(r["onset_quarter"]), "dur": float(r["duration_quarter"]),
                      "pitch": int(r["pitch"]), "hand": "R" if r["staff"] <= 1 else "L"})
        ids.append(str(r["id"]))
    bars, count, prev_num = [], 0, None
    tsm, ksm = up.time_signature_map, up.key_signature_map
    for k, m in enumerate(up.iter_all(pt.score.Measure)):
        s, e = float(up.quarter_map(m.start.t)), float(up.quarter_map(m.end.t))
        ts = tsm(m.start.t)
        time = (int(ts[0]), int(ts[1]))
        key = int(ksm(m.start.t)[0])
        full = 4 * time[0] / time[1]
        pickup = k == 0 and e - s < full - 1e-6
        jump = prev_num is not None and m.number != prev_num + 1        # repeat taken
        changed = bars and (bars[-1]["time"] != time or bars[-1]["key"] != key)
        if pickup:
            label = 0
        else:
            if k == 0 or jump or changed:
                count = 0
            count = count % 8 + 1
            label = count
        bars.append({"start": s, "length": e - s, "time": time, "key": key, "label": label})
        prev_num = m.number
    return notes, ids, bars


def _marks(up):
    """
    The score's written markings, in playing order, as [(quarters, kind)] with the
    composer's marking tokens (tokenizer.marks_from_text decides, so 'calando' is Dim +
    Rit as in the corpus). Hairpin wedges get a HairpinEnd; a metronome mark gives the
    tempo class only where no tempo word is written in the same place.
    """
    import partitura as pt
    S = pt.score
    qm = up.quarter_map
    out = []
    fallback = [(S.ResetTempoDirection, "ATempo"), (S.DecreasingTempoDirection, "Rit"),
                (S.IncreasingTempoDirection, "Accel"), (S.DecreasingLoudnessDirection, "Dim"),
                (S.IncreasingLoudnessDirection, "Cresc")]
    for d in up.iter_all(S.Direction, include_subclasses=True):
        if isinstance(d, (S.PedalDirection, S.OctaveShiftDirection, S.ArticulationDirection)):
            continue
        q = float(qm(d.start.t))
        kinds = T.marks_from_text(d.raw_text or d.text or "")
        if not kinds and isinstance(d, S.LoudnessDirection):
            k = T.dyn_kind(d.text)
            kinds = [k] if k else []
        if not kinds:
            kinds = next(([k] for cls, k in fallback if isinstance(d, cls)), [])
        out += [(q, k) for k in kinds if k in T.MARK_SET or k.startswith("Tempo_")]
        if getattr(d, "wedge", False) and d.end is not None:
            out.append((float(qm(d.end.t)), "HairpinEnd"))
    for f in up.iter_all(S.Fermata):
        out.append((float(qm(f.start.t)), "Fermata"))
    words = {round(q, 3) for q, k in out if k.startswith("Tempo_")}
    for t in up.iter_all(S.Tempo):
        q = float(qm(t.start.t))
        if round(q, 3) not in words and not any(abs(q - w) < 4 for w in words):
            out.append((q, f"Tempo_{T.tempo_from_qpm(6e7 / t.microseconds_per_quarter)}"))
    return sorted(set(out), key=lambda m: (m[0], T.MARK_ORDER.index(m[1]) if m[1] in T.MARK_SET else -1))


def _pedal_fn(perf):
    ev = sorted((c["time"], c["value"]) for c in perf.performedparts[0].controls if c["number"] == 64)
    t = np.array([e[0] for e in ev]) if ev else np.zeros(0)
    v = np.array([e[1] for e in ev]) if ev else np.zeros(0)

    def value_at(x):
        k = np.searchsorted(t, x, side="right") - 1
        return np.where(k >= 0, v[np.maximum(k, 0)] if len(v) else 0, 0)

    def min_between(a, b):
        lo = float(value_at(a))
        inside = v[(t > a) & (t <= b)] if len(t) else []
        return min([lo] + list(inside))
    return value_at, min_between


def one(match_path):
    import partitura as pt
    warnings.filterwarnings("ignore")
    folder = os.path.dirname(match_path)
    try:
        score = pt.load_musicxml(os.path.join(folder, "xml_score.musicxml"))
        if len(score.parts) != 1:
            return None, "not one part"
        perf, align = pt.load_match(match_path)
        up = pt.score.unfold_part_alignment(score.parts[0], align)
        notes, ids, bars = _score(score.parts[0], up)
        marks = _marks(up)
        if len({n["hand"] for n in notes}) < 2:
            return None, "one staff"
    except Exception as e:                         # noqa: BLE001 - report and skip
        return None, f"parse: {type(e).__name__}"

    pna = perf.note_array()
    by_id = {str(r["id"]): r for r in pna}
    matched = {a["score_id"]: by_id[a["performance_id"]] for a in align
               if a["label"] == "match" and a["performance_id"] in by_id}

    idx = P.order(notes)
    notes = [notes[i] for i in idx]
    ids = [ids[i] for i in idx]
    perf_on = np.array([matched[i]["onset_sec"] if i in matched else np.nan for i in ids])
    perf_dur = np.array([matched[i]["duration_sec"] if i in matched else np.nan for i in ids])
    vel = np.array([matched[i]["velocity"] if i in matched else np.nan for i in ids], dtype=float)
    rate = np.isfinite(perf_on).mean()
    if rate < 0.8:
        return None, f"alignment {rate:.0%}"

    # onset groups and their performed times
    S = np.array(sorted({n["start"] for n in notes}))
    gi = np.searchsorted(S, [n["start"] for n in notes])
    G = np.array([np.nanmedian(perf_on[gi == k]) if np.isfinite(perf_on[gi == k]).any() else np.nan
                  for k in range(len(S))])
    ok = np.isfinite(G)
    # drop groups that run backwards in time (alignment slips)
    keep = ok.copy()
    last = -np.inf
    for k in np.where(ok)[0]:
        if G[k] < last:
            keep[k] = False
        else:
            last = G[k]
    Sm, Gm = S[keep], G[keep]
    if len(Sm) < 16:
        return None, "too few groups"
    Gall = np.interp(S, Sm, Gm)

    # local tempo (seconds per quarter) per group
    spq = np.zeros(len(S))
    for k, s in enumerate(S):
        lo = np.searchsorted(Sm, s - WIN_Q)
        hi = np.searchsorted(Sm, s + WIN_Q, side="right")
        while hi - lo < 4 and (lo > 0 or hi < len(Sm)):
            lo, hi = max(0, lo - 1), min(len(Sm), hi + 1)
        xs, ys = Sm[lo:hi], Gm[lo:hi]
        spq[k] = np.polyfit(xs, ys, 1)[0] if np.ptp(xs) > 0 else np.nan
    med = np.nanmedian(spq[spq > 0])
    spq = np.where(np.isfinite(spq) & (spq > 0), spq, med)
    spq = np.clip(spq, med / 3, med * 3)
    tempo_g = np.log(spq / med)

    value_at, min_between = _pedal_fn(perf)
    mids = np.array([(Gall[k] + Gall[k + 1]) / 2 if k + 1 < len(S) else Gall[k] + 0.2 for k in range(len(S))])
    down_g = np.array([float(value_at(m) >= 64) for m in mids])
    lift_g = np.zeros(len(S))
    for k in range(1, len(S)):
        if down_g[k] and min_between(mids[k - 1], mids[k]) < 64:
            lift_g[k] = 1.0

    y = np.full((len(notes), len(P.TARGETS)), np.nan, dtype=np.float32)
    has = np.isfinite(perf_on)
    durs = np.array([n["dur"] for n in notes])
    y[:, 0] = np.where(has, vel / 127, np.nan)
    y[:, 1] = tempo_g[gi]
    y[:, 2] = np.where(has & keep[gi], np.clip((perf_on - G[gi]) * 10, -1.5, 1.5), np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        art = np.log2(perf_dur / (durs * spq[gi]))
    y[:, 3] = np.where(has & np.isfinite(art), np.clip(art, -4, 2), np.nan)
    y[:, 4] = down_g[gi]
    y[:, 5] = lift_g[gi]

    rel = os.path.relpath(match_path, NASAP).replace("\\", "/")
    return {
        "id": rel,
        "piece": os.path.dirname(rel),
        "x": torch.from_numpy(P.features(notes, bars, marks).astype(np.int16)),
        "n_marks": len(marks),
        "y": torch.from_numpy(y),
        "log_spq": float(np.log(med)),
        "align": float(rate),
    }, None


def _timed(path, started):
    started[path] = (time.time(), os.getpid())
    return one(path)


def main():
    paths = sorted(glob.glob(os.path.join(NASAP, "**", "*.match"), recursive=True))
    print(f"{len(paths)} performances")
    # partitura's repeat unfolding tries combinations of repeats and can run for ages
    # (and eat GBs) on a few repeat-heavy pieces: give each performance TIMEOUT s
    manager = mp.Manager()
    started = manager.dict()                 # path -> time a worker picked it up
    pool = Pool(max(1, os.cpu_count() - 1))
    jobs = {p: pool.apply_async(_timed, (p, started)) for p in paths}
    res, t0 = {}, time.time()
    while len(res) < len(paths):
        for p, job in jobs.items():
            if p in res:
                continue
            if job.ready():
                res[p] = job.get()
            elif p in started and time.time() - started[p][0] > TIMEOUT:
                res[p] = (None, "timeout")
                try:                         # free the worker (the pool starts a new one)
                    os.kill(started[p][1], signal.SIGTERM)
                except OSError:
                    pass
                print(f"  timeout: {os.path.relpath(p, NASAP)}", flush=True)
            if len(res) % 100 == 0 and p in res:
                print(f"  {len(res)}/{len(paths)} ({time.time() - t0:.0f}s)", flush=True)
        time.sleep(1)
    res = [res[p] for p in paths]
    pool.terminate()
    items = [r for r, _ in res if r is not None]
    from collections import Counter
    print("skipped:", dict(Counter(e for _, e in res if e is not None)))

    pieces = sorted({it["piece"] for it in items})
    random.Random(1337).shuffle(pieces)
    val_pieces = set()
    n_val = 0
    total = sum(len(it["y"]) for it in items)
    for p in pieces:                                     # ~6 % of notes, by whole piece
        if n_val >= 0.06 * total:
            break
        val_pieces.add(p)
        n_val += sum(len(it["y"]) for it in items if it["piece"] == p)
    os.makedirs(OUT, exist_ok=True)
    for name, sel in (("train", lambda it: it["piece"] not in val_pieces),
                      ("val", lambda it: it["piece"] in val_pieces)):
        part = [it for it in items if sel(it)]
        torch.save(part, os.path.join(OUT, f"{name}.pt"))
        notes = sum(len(it["y"]) for it in part)
        print(f"  {name:<5} {len(part):>4} performances of {len({it['piece'] for it in part}):>3} pieces, {notes:,} notes")
    y = torch.cat([it["y"] for it in items])
    for k, t in enumerate(P.TARGETS):
        col = y[:, k][~torch.isnan(y[:, k])]
        print(f"  {t:<6} mean {col.mean():+.3f}  std {col.std():.3f}  ({len(col):,} notes)")
    qpm = [60 / np.exp(it["log_spq"]) for it in items]
    print(f"  tempo  median {np.median(qpm):.0f} qpm (10-90%: {np.percentile(qpm, 10):.0f}-{np.percentile(qpm, 90):.0f})")


if __name__ == "__main__":
    main()
