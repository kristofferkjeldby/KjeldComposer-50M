"""
KjeldComposer's AI pianist: turns a score (our tokens) into an expressive
performance -- when each note is played, how loud, how long it is held, and
where the sustain pedal goes down and comes up.

Trained on (n)ASAP: ~1,000 recorded performances by real pianists, each note
aligned to the score note it plays (perform_data.py builds the training set,
perform_train.py trains). This file holds what both training and the app need:

  score_from_tokens(ids)     -> notes, bars, marks  (the common score format)
  features(notes, bars, marks) -> one row of small integers per note (model input),
                                the last six describe the written markings
  PerfNet                    -> the model
  load(path) / perform(model, ids) -> a performance for the frontend

The common score format: notes are dicts with start / dur (in quarter notes),
pitch, hand ("L"/"R"); bars are dicts with start / length (quarters), time
(n, d), key, label (phrase bar 0..8), and bars are listed in playing order.

What the model predicts, per note:
  vel    velocity / 127
  tempo  log(local seconds-per-quarter / the piece's typical seconds-per-quarter)
         (rubato: shared by all notes of a chord)
  dev    onset of this note minus the chord's onset, in 1/10 s (e.g. melody leading)
  art    log2(held length / written length at the local tempo) (legato, staccato)
  pdown  sustain pedal down after this onset (logit)
  plift  pedal lifted and re-pressed at this onset -- a pedal change (logit)
and per piece: log seconds-per-quarter (the tempo a pianist would choose).

For vel / tempo / dev / art the model also predicts a spread (the scale of a
Laplace distribution): how much pianists differ at that point. The expected
value alone is a flat "average pianist" -- every pianist's rubato and
dynamics cancel out in the mean -- so playback *samples* within that spread
(rubato smoothed over about a beat so it breathes rather than jitters).
"""

import math
import random

import numpy as np
import torch

import checkpoint
import torch.nn as nn
import torch.nn.functional as F

import tokenizer as T

TIMES = ["4/4", "3/4", "2/4", "6/8", "2/2", "3/8", "12/8", "9/8", "6/4"]   # else "other"
FEATS = {           # name -> number of categories
    "pitch": 88, "hand": 2, "dur": 25, "metric": 5, "beat": 12, "label": 9,
    "to_end": 9, "where": 10, "role": 4, "size": 6, "ioi_next": 26, "ioi_prev": 26,
    "time": len(TIMES) + 1, "chord": 10,
    # written markings (see mark_states); all 0 when the score has none
    "dyn": 9, "accent": 3, "wedge": 7, "tempo_mark": len(T.TEMPO_NAMES), "tchange": 9, "fermata": 2,
}
MARK_FEATS = ["dyn", "accent", "wedge", "tempo_mark", "tchange", "fermata"]
LEVELS = {f"Dyn_{d}": i + 1 for i, d in enumerate(T.DYNAMICS[:8])}       # ppp=1 .. fff=8
TARGETS = ["vel", "tempo", "dev", "art", "pdown", "plift"]
N_REG = 4           # the first four are regressed with a predicted spread (head outputs 6 + 4)
WINDOW = 512        # notes the model sees at once


# -----------------------------------------------------------------------------
# Score format and features

def score_from_tokens(ids):
    notes, meta = T.decode(ids)
    q = T.TPQ
    out = [{"start": n["start"] / q, "dur": max(n["dur"], 1) / q, "pitch": n["pitch"], "hand": n["hand"]}
           for n in notes]
    bars = [{"start": b["start"] / q, "length": b["length"] / q, "time": tuple(b["time"]),
             "key": b["key"], "label": b["label"]} for b in meta["bars"]]
    return out, bars, marks_from_meta(meta)


def marks_from_meta(meta):
    """decode() metadata -> [(quarters, kind)]: the marking tokens, plus Tempo_k
    where the tempo word is set (the start, and each bar that changes it)."""
    q = T.TPQ
    marks = [(m["tick"] / q, m["kind"]) for m in meta.get("marks", [])]
    cur = 0
    for b in meta["bars"]:
        t = b.get("tempo") or 0
        if t and t != cur:
            marks.append((b["start"] / q, f"Tempo_{t}"))
        cur = t or cur
    return sorted(marks, key=lambda m: m[0])


def mark_states(onsets, bars, marks):
    """
    Per distinct onset (sorted quarters), the written markings in force there:
      dyn       current dynamic level, 1 = ppp .. 8 = fff (0 = none yet); fp sets p after it
      accent    1 = sf, 2 = fp on this onset
      wedge     inside a crescendo (1..3 = first..last third) or diminuendo (4..6); it
                runs to its HairpinEnd, the next dynamic or hairpin, at most 3 bars
      tempo_mark  the tempo word in force (Tempo_k, 0 = none)
      tchange   inside a rit. (1..4 = quarter of its span) or accel. (5..8); runs to an
                a tempo / new tempo / the next rit. or accel., at most 2 bars
      fermata   1 = this onset has a fermata
    A point marking that falls between onsets goes to the next onset (within a quarter).
    """
    on = np.asarray(onsets, dtype=float)
    n = len(on)
    out = {k: np.zeros(n, dtype=np.int64) for k in MARK_FEATS}
    if not marks or n == 0:
        return out
    marks = sorted(marks, key=lambda m: m[0])
    eps = 1e-6
    starts = np.array([b["start"] for b in bars]) if bars else None

    def bar_len(q):
        if starts is None:
            return 4.0
        return bars[max(0, int(np.searchsorted(starts, q + eps)) - 1)]["length"]

    def at(q):
        k = int(np.searchsorted(on, q - eps))
        return k if k < n and on[k] - q <= 1.0 + eps else None

    def until(i, stops, cap):
        q = marks[i][0]
        nxt = [m[0] for m in marks[i + 1:] if m[0] > q + eps and stops(m[1])]
        return min(nxt[0] if nxt else np.inf, q + cap)

    for i, (q, k) in enumerate(marks):
        if k in LEVELS:
            out["dyn"][on >= q - eps] = LEVELS[k]
        elif k == "Dyn_fp":
            out["dyn"][on > q + eps] = LEVELS["Dyn_p"]
        elif k.startswith("Tempo_"):
            out["tempo_mark"][on >= q - eps] = int(k[6:])
        if k in ("Dyn_sf", "Dyn_fp", "Fermata"):
            j = at(q)
            if j is not None:
                if k == "Fermata":
                    out["fermata"][j] = 1
                else:
                    out["accent"][j] = 1 if k == "Dyn_sf" else 2
        elif k in ("Cresc", "Dim"):
            end = until(i, lambda x: x in LEVELS or x in ("HairpinEnd", "Cresc", "Dim", "Dyn_fp"), 3 * bar_len(q))
            sel = (on >= q - eps) & (on < end - eps)
            part = np.minimum(2, (3 * (on[sel] - q) / max(end - q, eps)).astype(int))
            out["wedge"][sel] = part + (1 if k == "Cresc" else 4)
        elif k in ("Rit", "Accel"):
            end = until(i, lambda x: x.startswith("Tempo_") or x in ("ATempo", "Rit", "Accel"), 2 * bar_len(q))
            sel = (on >= q - eps) & (on < end - eps)
            part = np.minimum(3, (4 * (on[sel] - q) / max(end - q, eps)).astype(int))
            out["tchange"][sel] = part + (1 if k == "Rit" else 5)
    return out


def beat_len(time):
    """Beat length in quarters (compound metres count dotted quarters)."""
    n, d = time
    if d == 8 and n % 3 == 0 and n > 3:
        return 1.5
    return 4 / d


def _log_bucket(x, lo=-4.0, steps=3, n=25):
    """log2-scaled bucket for a length in quarters (1/16 .. 8 quarters)."""
    if x <= 0:
        return 0
    return int(min(n - 1, max(0, round((math.log2(x) - lo) * steps))))


def order(notes):
    """The order the model reads notes in: by onset, left hand first, low to high."""
    return sorted(range(len(notes)), key=lambda i: (notes[i]["start"], notes[i]["hand"] != "L", notes[i]["pitch"]))


def features(notes, bars, marks=None):
    """notes must already be in order(); marks: [(quarters, kind)] or None.
    Returns int64 array [N, len(FEATS)]."""
    n = len(notes)
    out = np.zeros((n, len(FEATS)), dtype=np.int64)
    if n == 0:
        return out
    starts = np.array([b["start"] for b in bars]) if bars else np.zeros(1)
    onsets = np.array(sorted({x["start"] for x in notes}))
    total = max(x["start"] + x["dur"] for x in notes) or 1.0

    groups, hand_groups = {}, {}
    for i, x in enumerate(notes):
        groups.setdefault(x["start"], []).append(i)
        hand_groups.setdefault((x["start"], x["hand"]), []).append(i)
    ms = mark_states(onsets, bars, marks)
    ms_cols = [ms[k] for k in MARK_FEATS]

    for i, x in enumerate(notes):
        bi = max(0, int(np.searchsorted(starts, x["start"] + 1e-6)) - 1) if bars else 0
        b = bars[bi] if bars else {"start": 0.0, "length": 4.0, "time": (4, 4), "label": 1}
        pos = x["start"] - b["start"]
        bl = beat_len(b["time"])
        if abs(pos) < 1e-6:
            metric = 0
        elif abs(pos / bl - round(pos / bl)) < 1e-6:
            metric = 1
        elif abs(2 * pos / bl - round(2 * pos / bl)) < 1e-6:
            metric = 2
        elif abs(4 * pos / bl - round(4 * pos / bl)) < 1e-6:
            metric = 3
        else:
            metric = 4
        hg = hand_groups[(x["start"], x["hand"])]
        pitches = [notes[j]["pitch"] for j in hg]
        if len(hg) == 1:
            role = 0
        elif x["pitch"] == max(pitches):
            role = 1
        elif x["pitch"] == min(pitches):
            role = 2
        else:
            role = 3
        k = int(np.searchsorted(onsets, x["start"]))
        nxt = onsets[k + 1] - x["start"] if k + 1 < len(onsets) else None
        prv = x["start"] - onsets[k - 1] if k > 0 else None
        ts = f"{b['time'][0]}/{b['time'][1]}"
        out[i] = [
            min(87, max(0, x["pitch"] - 21)),
            0 if x["hand"] == "L" else 1,
            _log_bucket(x["dur"]),
            metric,
            min(11, int(pos / bl + 1e-6)),
            int(b.get("label", 1)) % 9,
            min(8, len(bars) - 1 - bi) if bars else 8,
            min(9, int(10 * x["start"] / total)),
            role,
            min(5, len(hg) - 1),
            25 if nxt is None else _log_bucket(nxt),
            25 if prv is None else _log_bucket(prv),
            TIMES.index(ts) if ts in TIMES else len(TIMES),
            min(9, len(groups[x["start"]]) - 1),
        ] + [int(c[k]) for c in ms_cols]
    return out


# -----------------------------------------------------------------------------
# Model

class PerfNet(nn.Module):
    def __init__(self, d=256, layers=6, heads=8, dropout=0.2, window=WINDOW, styles=0, marks=False):
        super().__init__()
        self.cfg = dict(d=d, layers=layers, heads=heads, dropout=dropout, window=window, styles=styles, marks=marks)
        # a model without the marking features (marks=False) reads only the first 14 features
        self.n_feats = len(FEATS) if marks else len(FEATS) - len(MARK_FEATS)
        self.embs = nn.ModuleList(nn.Embedding(k, d) for k in list(FEATS.values())[:self.n_feats])
        # one learned style vector per training performance (what *this* pianist did
        # differently), plus index `styles` = the average pianist
        self.style = nn.Embedding(styles + 1, d)        # N(0, 1) init, as the note features
        self.pos = nn.Embedding(window, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)   # (not used with norm_first)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(TARGETS) + N_REG)
        self.piece = nn.Linear(d, 1)

    def forward(self, x, pad=None, style=None):
        """x: [B, N, F] ints; pad: [B, N] True where padding; style: [B] ints (None =
        the average pianist). Returns ([B,N,10], [B]): 6 targets, then 4 log-spreads."""
        if style is None:
            style = torch.full((x.shape[0],), self.cfg["styles"], device=x.device)
        h = sum(e(x[..., k]) for k, e in enumerate(self.embs)) + self.style(style).unsqueeze(1)
        h = h + self.pos(torch.arange(x.shape[1], device=x.device))
        h = self.norm(self.enc(h, src_key_padding_mask=pad))
        out = self.head(h)
        if pad is None:
            pooled = h.mean(1)
        else:
            keep = (~pad).unsqueeze(-1).float()
            pooled = (h * keep).sum(1) / keep.sum(1).clamp(min=1)
        return out, self.piece(pooled).squeeze(-1)


SCALE0 = [0.1, 0.2, 0.15, 0.8]      # typical spread per regressed target (sets the starting point)


def loss_fn(pred, piece_pred, y, piece_y, weights=(1, 1, 0.5, 1, 0.5, 0.5)):
    """
    y: [B,N,6] with NaN where there is no target. Regressed targets use the Laplace
    negative log-likelihood |y - mu| / b + log b with the predicted spread b (shifted
    by log SCALE0 so it starts near the data's spread; constant terms dropped).
    Returns total, dict of parts (for regressed targets the plain mean |y - mu| too).
    """
    parts = {}
    total = 0.0
    for k, name in enumerate(TARGETS):
        m = ~torch.isnan(y[..., k])
        if not m.any():
            continue
        p, t = pred[..., k][m], y[..., k][m]
        if name in ("pdown", "plift"):
            l = F.binary_cross_entropy_with_logits(p, t)
        else:
            log_b = pred[..., len(TARGETS) + k][m].clamp(-4, 4)
            err = (t - p).abs() / SCALE0[k]
            l = (err * torch.exp(-log_b) + log_b).mean()
            parts[name + "_l1"] = float((t - p).abs().mean())
        parts[name] = float(l)
        total = total + weights[k] * l
    pl = F.smooth_l1_loss(piece_pred, piece_y, beta=0.5)
    parts["piece"] = float(pl)
    return total + 0.2 * pl, parts


# -----------------------------------------------------------------------------
# Inference

def load(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = checkpoint.load(path, device)
    model = PerfNet(**ck["cfg"]).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    model.style_names = ck.get("style_names", [])
    return model


@torch.no_grad()
def predict(model, feats, style=None):
    """
    Run the model over a whole piece in overlapping windows; returns ([N,10], log spq):
    the 6 targets, then the spreads b of the first 4 (in target units).
    """
    dev = next(model.parameters()).device
    n, w = len(feats), model.cfg["window"]
    out = np.zeros((n, len(TARGETS) + N_REG), dtype=np.float32)
    weight = np.zeros(n, dtype=np.float32)
    pieces = []
    step = w // 2
    starts = list(range(0, max(1, n - w + step), step)) if n > w else [0]
    for s in starts:
        e = min(n, s + w)
        s = max(0, e - w)
        x = torch.from_numpy(feats[s:e]).unsqueeze(0).to(dev)
        st = None if style is None else torch.tensor([style], device=dev)
        p, pp = model(x, style=st)
        # triangular weights: trust the middle of a window more than its edges
        k = e - s
        tri = np.minimum(np.arange(1, k + 1), np.arange(k, 0, -1)).astype(np.float32)
        tri = np.minimum(tri, step) if n > w else np.ones(k, dtype=np.float32)
        out[s:e] += p[0].float().cpu().numpy() * tri[:, None]
        weight[s:e] += tri
        pieces.append(float(pp[0]))
    out /= np.maximum(weight, 1e-6)[:, None]
    out[:, len(TARGETS):] = np.exp(np.clip(out[:, len(TARGETS):], -4, 4)) * np.array(SCALE0, dtype=np.float32)
    return out, float(np.mean(pieces))


def _smooth(x, k=5):
    if len(x) < 3:
        return x
    k = min(k, len(x) | 1)
    pad = np.pad(x, (k // 2, k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def perform(model, ids, style="random", expression=1.0, seed=None):
    """
    Tokens -> performance for the frontend, in score time *and* seconds:
      notes: t (ticks), d (ticks, written), p, h, v (velocity), on (s), off (s)
      onsets: [tick, seconds] per distinct onset (the cursor's time map)
      pedal: [[seconds, 0|127], ...]; qpm: the tempo the model suggests
    Seconds are at the suggested tempo; the frontend rescales for its tempo slider.

    style: "random" (one of the training pianists' styles, chosen by seed), an
    int, or None (the average pianist). expression (0..2): 0 = the model's
    expected performance (flat, "mechanical"); 1 = sampled within the predicted
    spread, about as varied as real pianists; 2 = exaggerated. seed fixes the
    sampled interpretation.
    """
    notes, bars, marks = score_from_tokens(ids)
    idx = order(notes)
    notes = [notes[i] for i in idx]
    if not notes:
        return {"notes": [], "onsets": [], "pedal": [], "qpm": 90.0}
    n_styles = model.cfg.get("styles", 0)
    if style == "random":
        style = random.Random(seed).randrange(n_styles) if n_styles else None
    elif style is not None and not 0 <= int(style) < n_styles:
        style = None
    pred, log_spq = predict(model, features(notes, bars, marks if model.cfg.get("marks") else None)[:, :model.n_feats], style)
    spq = float(np.clip(math.exp(log_spq), 0.25, 1.5))
    e = float(np.clip(expression, 0, 2))
    rng = np.random.default_rng(seed)

    onsets = sorted({x["start"] for x in notes})
    at = {s: k for k, s in enumerate(onsets)}
    g = np.array([at[x["start"]] for x in notes])              # onset group of each note
    cnt = np.bincount(g, minlength=len(onsets)).astype(float)
    spread = pred[:, len(TARGETS):len(TARGETS) + N_REG]

    # 1) the expected shape, a little enlarged with expression
    for k in range(N_REG):
        mu = pred[:, k].mean()
        pred[:, k] = mu + (1 + 0.3 * e) * (pred[:, k] - mu)

    # 2) sampled variation within the predicted spread (Gaussian of std b, clipped):
    #    loudness and articulation partly shared by a chord, asynchrony per note
    def z(n):
        return np.clip(rng.standard_normal(n), -2.5, 2.5)
    zg, zn = z(len(onsets))[g], z(len(notes))
    pred[:, 0] += e * spread[:, 0] * (0.8 * zg + 0.6 * zn)
    pred[:, 2] += e * spread[:, 2] * z(len(notes))
    pred[:, 3] += e * spread[:, 3] * (0.6 * z(len(onsets))[g] + 0.8 * zn)

    # rubato: one tempo per onset (mean over its notes), plus variation that is
    # smooth in score time (Gaussian weights over ~1.5 quarters, variance kept)
    tempo = np.bincount(g, weights=pred[:, 1], minlength=len(onsets)) / np.maximum(cnt, 1)
    b_t = np.bincount(g, weights=spread[:, 1], minlength=len(onsets)) / np.maximum(cnt, 1)
    zt, on_q = z(len(onsets)), np.array(onsets)
    smooth_z = np.zeros(len(onsets))
    for k, q in enumerate(on_q):
        lo, hi = np.searchsorted(on_q, q - 4.5), np.searchsorted(on_q, q + 4.5)
        w = np.exp(-0.5 * ((on_q[lo:hi] - q) / 1.5) ** 2)
        smooth_z[k] = (w @ zt[lo:hi]) / math.sqrt((w ** 2).sum())
    tempo = _smooth(np.clip(tempo + e * b_t * smooth_z, -1.2, 1.2), 3)
    times = np.zeros(len(onsets))
    for k in range(1, len(onsets)):
        times[k] = times[k - 1] + (onsets[k] - onsets[k - 1]) * spq * math.exp(tempo[k - 1])
    times += 0.3

    out = []
    for x, p in zip(notes, pred):
        k = at[x["start"]]
        on = times[k] + float(np.clip(p[2], -1.5, 1.5)) / 10
        held = x["dur"] * spq * math.exp(tempo[k]) * 2 ** float(np.clip(p[3], -4, 1.5))
        out.append({"t": round(x["start"] * T.TPQ), "d": round(x["dur"] * T.TPQ), "p": x["pitch"],
                    "h": x["hand"], "v": int(np.clip(round(p[0] * 127), 15, 120)),
                    "on": round(float(max(0.0, on)), 4), "off": round(float(max(on + 0.04, on + held)), 4)})

    # pedal: per onset, mean of its notes' predictions
    down = np.zeros(len(onsets))
    lift = np.zeros(len(onsets))
    for x, p in zip(notes, pred):
        down[at[x["start"]]] += 1 / (1 + math.exp(-p[4]))
        lift[at[x["start"]]] += 1 / (1 + math.exp(-p[5]))
    down /= np.maximum(cnt, 1)
    lift /= np.maximum(cnt, 1)
    pedal, is_down = [], False
    for k, t in enumerate(times):
        want = down[k] > 0.5
        if want and (not is_down or lift[k] > 0.5):
            if is_down:
                pedal.append([round(float(t) - 0.01, 4), 0])         # lift just as the new harmony sounds
            pedal.append([round(float(t) + 0.06, 4), 127])           # ... and press again right after (legato pedal)
            is_down = True
        elif not want and is_down:
            pedal.append([round(float(t), 4), 0])
            is_down = False
    end = max(o["off"] for o in out)
    if is_down:
        pedal.append([round(float(end) + 0.5, 4), 0])

    return {
        "notes": out,
        "onsets": [[round(s * T.TPQ), round(float(t), 4)] for s, t in zip(onsets, times)],
        "pedal": pedal,
        "qpm": round(60 / spq, 1),
        "style": style,
        "style_name": (model.style_names[style] if style is not None and style < len(getattr(model, "style_names", []))
                       else "average pianist"),
        "expression": expression,
        "end_sec": round(end, 3),
    }
