"""
Generate pieces with a trained KjeldComposer checkpoint.

  python generate.py checkpoints/composer.safetensors --bars 32 --n 3
  python generate.py checkpoints/composer.safetensors --key -3 --time 3/4 --temperature 0.9 --seed 7

Writes MIDI + MusicXML + tokens to samples/generated/. Also used by app.py.

Compared with model.generate() this adds:
  - a KV cache (keys/values of earlier tokens are kept instead of recomputed), so
    each new token costs one small forward pass instead of a full-context one
  - light grammar constraints: the piece starts <bos> Key_ Time_ Tempo_ Mode_ Bar_; a
    Pitch_ is always followed by a Dur_; Key_/Time_/Tempo_ changes only directly
    after a Bar_; markings (Dyn_, Cresc, Rit, Fermata ...) only right after a Pos_;
    Pos_ values increase within a bar and stay below the bar length
  - a planned ending: the End_4..End_1 countdown is inserted on the last bars, so
    the model knows the final cadence is coming (see sample())
When the piece outgrows block_size, the context is cut to the most recent tokens
and the current Key_/Time_/Tempo_/Mode_/dynamic are put in front -- the same prefix the
model saw in training (base_train.py's get_batch).
"""

import argparse
import os
import time

import numpy as np
import torch

import checkpoint
import torch.nn.functional as F

import tokenizer as T
from model import GPT, GPTConfig

OUT_DIR = os.path.join("samples", "generated")


def load(path, device=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = checkpoint.load(path, device)
    v = ckpt.get("vocab")
    if v and v != T.VOCAB[:len(v)]:
        # a checkpoint whose vocabulary is a prefix of tokenizer.py's (tokens are only
        # ever appended) still works: it just never produces the later tokens
        raise ValueError("checkpoint vocabulary does not match tokenizer.py")
    model = GPT(ckpt["config"]).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, {"iter": ckpt["iter"], "best_val_loss": ckpt.get("best_val_loss"), "device": device}


class Cached:
    """Incremental forward pass over model.py's GPT, keeping each layer's keys/values."""

    def __init__(self, model):
        self.m = model
        self.reset()

    def reset(self):
        self.k = [None] * len(self.m.blocks)
        self.v = [None] * len(self.m.blocks)
        self.length = 0

    def truncate(self, length):
        """Forget everything after the first `length` tokens (to redo a bar)."""
        self.k = [k[:, :, :length] if k is not None else None for k in self.k]
        self.v = [v[:, :, :length] if v is not None else None for v in self.v]
        self.length = length

    @torch.no_grad()
    def __call__(self, ids):
        """Feed new token ids (list); returns logits for the token after the last one."""
        m = self.m
        dev = m.tok_emb.weight.device
        idx = torch.tensor([ids], device=dev)
        pos = torch.arange(self.length, self.length + len(ids), device=dev)
        x = m.tok_emb(idx) + m.pos_emb(pos)
        n, past = len(ids), self.length
        mask = None
        if n > 1 and past > 0:       # several new tokens after cached ones: causal among them
            mask = torch.ones(n, past + n, dtype=torch.bool, device=dev).tril(diagonal=past)
        for li, block in enumerate(m.blocks):
            a = block.attn
            h = block.ln1(x)
            q, k, v = a.qkv_proj(h).split(a.n_embd, dim=2)
            B, n, C = q.shape
            q, k, v = (t.view(B, n, a.n_head, a.head_dim).transpose(1, 2) for t in (q, k, v))
            if self.k[li] is not None:
                k = torch.cat([self.k[li], k], dim=2)
                v = torch.cat([self.v[li], v], dim=2)
            self.k[li], self.v[li] = k, v
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=past == 0 and n > 1)
            x = x + a.out_proj(out.transpose(1, 2).contiguous().view(B, n, C))
            x = x + block.mlp(block.ln2(x))
        self.length += len(ids)
        logits = m.head(m.ln_f(x[:, -1]))[0].float()
        if len(logits) < len(T.VOCAB):          # a checkpoint with a smaller vocabulary
            logits = F.pad(logits, (0, len(T.VOCAB) - len(logits)), value=float("-inf"))
        return logits


def _mask(prefix):
    return torch.tensor([t.startswith(prefix) for t in T.VOCAB])


MASKS = {p: _mask(p) for p in ("Key_", "Time_", "Bar_", "Dur_", "Pitch_", "Pos_", "End_", "Tempo_", "Deg_", "Mode_",
                                "Next_", "Goal_", "In_")}
MASKS["L"] = torch.tensor([t == "L" for t in T.VOCAB])
MASKS["Pos_0"] = torch.tensor([t == "Pos_0" for t in T.VOCAB])
# Pitch_ tokens of each pitch class (the bass note a Deg_ step asks for)
PITCH_PC = [torch.tensor([t.startswith("Pitch_") and int(t[6:]) % 12 == pc for t in T.VOCAB])
            for pc in range(12)]
MASKS["Mark"] = torch.tensor([t in T.MARK_SET for t in T.VOCAB])
MASKS["Hand"] = torch.tensor([t in ("L", "R") for t in T.VOCAB])
LEVELS = {T.STOI[f"Dyn_{d}"] for d in T.DYNAMICS if d not in ("sf", "fp")}


# keep a bar that exactly repeats the bar before it with this probability (index: how
# many copies in a row it would make, 2 = the first repeat). The corpus repeats the
# previous bar in 1.2 % of bars, the composer in 7.9 %: most copies are redone.
REPEAT_KEEP = {2: 0.15, 3: 0.05}
REPEAT_TRIES = 4                     # after this many redos of one bar, accept it
# the bar's bass step (Deg_) when the composer picks it itself (no harmony plan): the
# learned odds give 37 % tonic / 41 % same step as the bar before (corpus:
# 24 % / 28 %); 1.3 / 0.6 gives 29 % / 24 %
DEG_TEMPERATURE = 1.3
DEG_SAME = 0.6


def bar_rh(tokens, a, b):
    """The right hand of tokens[a:b] (one bar): ((pos, ((pitch, dur), ...)), ...)."""
    out, pos, hand, pitch = {}, 0, None, None
    for t in tokens[a:b]:
        s = T.ITOS[t]
        if s.startswith("Pos_"):
            pos = int(s[4:])
        elif s in ("L", "R"):
            hand = s
        elif s.startswith("Pitch_"):
            pitch = int(s[6:])
        elif s.startswith("Dur_") and pitch is not None:
            if hand == "R":
                out.setdefault(pos, {})[pitch] = int(s[4:])
            pitch = None
    return tuple((q, tuple(sorted(v.items()))) for q, v in sorted(out.items()))


def move_rh(onsets, semis, minor_tonic=None):
    """A right hand moved by semis; minor_tonic (a pitch class): also into the minor mode
    of that tonic (its major third and sixth lowered a semitone)."""
    def mv(p):
        p += semis
        if minor_tonic is not None and (p - minor_tonic) % 12 in (4, 9):
            p -= 1
        while p > T.PITCH_HI:
            p -= 12
        while p < T.PITCH_LO:
            p += 12
        return p
    out = []
    for pos, notes in onsets:
        moved = {}
        for p, d in notes:
            moved[mv(p)] = max(d, moved.get(mv(p), 0))
        out.append((pos, tuple(sorted(moved.items()))))
    return tuple(out)


def theme_rh(tokens, bar_starts, spec, cache):
    """
    The right hand a return bar must play (see compose): spec {"src": source bar,
    "opts": transpositions to choose from, "minor": tonic pitch class or None, "block":
    the return's source bars} or {"fixed": onsets}. One transposition per return, the
    one that keeps the theme nearest the piece's right-hand register so far (cache).
    """
    if "fixed" in spec:
        return spec["fixed"]
    if spec["src"] >= len(bar_starts):
        return None

    def span(j):
        return bar_starts[j], bar_starts[j + 1] if j + 1 < len(bar_starts) else len(tokens)

    block = spec["block"]
    key = (block, spec["opts"])              # (the same bars may come back in several keys)
    if key not in cache:
        if len(spec["opts"]) == 1:
            cache[key] = spec["opts"][0]
        else:
            src = [p for j in block if j < len(bar_starts) for _, ns in bar_rh(tokens, *span(j)) for p, _ in ns]
            every = [p for _, ns in bar_rh(tokens, bar_starts[0], len(tokens)) for p, _ in ns]
            m, avg = (sum(src) / len(src), sum(every) / len(every)) if src and every else (0, 0)
            cache[key] = min(spec["opts"], key=lambda o: abs(m + o - avg))
    return move_rh(bar_rh(tokens, *span(spec["src"])), cache[key], spec["minor"])


def _bar_content(tokens, a, b):
    """The tokens of a bar (Bar_ at a, next Bar_ at b) without its Bar_/End_ labels."""
    return [t for t in tokens[a + 1:b] if not T.ITOS[t].startswith(("Bar_", "End_"))]


# Rule penalties (soft): log-odds subtracted from a choice that breaks a rule, so it
# stays possible but rarer. Each is measured against real pieces.
#   fifths    a right-hand top note making parallel fifths with the bass
#   downbeat  a right-hand note on beat 1 forming a 2nd, 7th or tritone with the bass
#   gap       a silence of a beat or more inside a bar that is not a period end (Bar_8)
#   span      one hand's chord wider than a 10th
#   cross     a left-hand note above the right hand's top note (sounding, or about to be
#             given at this onset) -- the hands crossing
#   cluster   a 2nd between neighbouring notes of one hand's chord
#   leap      the top voice leaping more than an octave
#   cad_foreign  in a cadence's V bar (V7) and I bar, notes outside the chord
#   cad_lt    (a bonus) the leading tone in the right hand of a cadence's V bar
#   final_top ending the piece on a final chord whose top note is not the tonic
#   arr_top   an inner V-I arrival (the I bar of a Bar_8 after V): the right hand's first
#             chord ending with a top note that is not the tonic (and a bonus for a tonic
#             above it)
#   settle    a period end (Bar_8, not the piece's close): a new onset in the bar's second
#             half -- the rhythm settles on the arrival
#   end_short notes shorter than an eighth, or onsets closer than an eighth, in the
#             last two bars (a calm close)
#
# Tuned on 80 pieces each (32 bars, as the app composes them) against the held-out real
# pieces:
#                  real    none    fifths 3 / downbeat 0.5 / gap 1    fifths 2 / downbeat 0.25
#   par. fifths    0.49 %  0.85 %+ 0.16 %-                            0.29 %
#   downbeat diss. 13.8 %  15.9 %  11.0 %-                            13.5 %
#   mid-bar gaps   3.1 %   3.0 %   0.7 %-                             2.6 %
#   rhythm repeat  32.8 %  37.0 %  41.5 %+                            37.3 %
# (+/- clearly above/below real). The composer already leaves gaps as often as real
# music, and pushing it lower makes it fill bars with repeated rhythms: gap stays off.
# span / cross / cluster / leap are already at the real rate: off too.
# end_short (a calm close, by taste: the composer's endings are no busier than real ones
# without it): short notes in the last two bars 18.9 % -> 13.5 % (paired 95 % change
# -9.7 .. -2.1 points; real 24 %), endings mostly of short notes 11 % -> 6 %, nothing
# else changes (same seeds).
# notes one hand strikes at once (hard rule: no 7-note chords in one hand).
# Chords of 6+ notes are 0.1 % of real onsets (scores that put both
# hands' notes on one staff) and, without the rule, 0.05 % of generated ones (7 % of
# generated pieces have one)
MAX_NOTES = 5
MAX_SPAN = 19                       # semitones: a 12th, the widest chord one hand plays (hard rule)
# cross: with the melody model's tunes as a fixed right hand the composer's left hand
# runs above them (left hand above the melody 3.4 % of onsets, real 0.7 %); with
# cross 2: 0.8 % (melody below the left hand 4.2 % -> 1.6 %, real 1.2 %), 40 pieces each.
# cadence: the final V-I is muddy without these -- 20 pieces, same seeds, real (whole corpus)
# / without / with cad_foreign 1.5, cad_lt 1, final_top 3: leading tone resolved 85 / 43 / 82 %,
# top voice on the tonic 76 / 40 / 65 %, chord-foreign time in the V bar 24 / 36 / 15 %, in the
# I bar 3.5 / 12.4 / 6.8 %, clean cadence 39 / 15 / 50 %; nothing before the cadence changes.
# arr_top / settle (sonata72 with the theme model, 20 pieces, same
# seeds, real / without / with arr_top 2, settle 1): inner V-I arrivals with the top voice on
# the tonic 54 / 38 / 50 % (only 8 such arrivals -- a direction, not proof); period ends whose
# last melody note lasts 2+ beats 7.7 / 5.0 / 7.5 %; fermatas at period ends 3.7 / 1.3 / 2.1 %;
# no other measure moves. The tune's bar-8 close (TUNE_CLOSE, sample's close) also favours a
# tonic-chord note: 65 -> 87 % of 60 tunes (song books 57 %: they often end bar 8 on V).
PENALTIES = {"fifths": 2.0, "downbeat": 0.25, "end_short": 1.5, "cross": 2.0,
             "cad_foreign": 1.5, "cad_lt": 1.0, "final_top": 3.0, "arr_top": 2.0, "settle": 1.0}
DISSONANT = (1, 2, 6, 10, 11)


def _beat(bar_len, time):
    n, d = time
    q = T.TPQ * 4 // d
    return q * 3 if d == 8 and n % 3 == 0 and n > 3 else q


def _penalty(S, pen, allowed, masks, pitch_ids, pos_ids, dur_ids=None):
    """Log-odds to subtract per token, or None."""
    vec = None
    t = S["t0"] + max(S["last_pos"], 0) if S["t0"] is not None else None

    def add(cond, w):
        nonlocal vec
        if w and bool(cond.any()):
            vec = (vec if vec is not None else torch.zeros_like(pitch_ids, dtype=torch.float)) + cond.float() * w
    if t is None:
        return None
    pitch_ok = bool((allowed & masks["Pitch_"]).any())
    if pitch_ok and S["last_pos"] >= 0:
        snd = [p for a, e, p, _ in S["snd"] if a <= t < e]
        here = S["on_notes"]
        hand = S["hand"]
        mine = [p for h, p in here if h == hand]
        P = masks["Pitch_"]
        if hand == "R" and snd:
            bass, top = min(snd), max(snd)
            if pen.get("fifths") and S["outer_prev"] is not None:
                b0, s0 = S["outer_prev"]
                if bass != b0:
                    up = bass > b0
                    add(P & ((pitch_ids - bass) % 12 == 7) & (pitch_ids > top) & (pitch_ids != s0)
                        & ((pitch_ids > s0) == up) & ((s0 - b0) % 12 == 7), pen["fifths"])
            if pen.get("downbeat") and S["last_pos"] == 0:
                iv = (pitch_ids - bass) % 12
                d = torch.zeros_like(P)
                for x in DISSONANT:
                    d |= iv == x
                add(P & d & (pitch_ids > bass), pen["downbeat"])
            if pen.get("leap") and S["outer_prev"] is not None:
                add(P & (pitch_ids > top) & ((pitch_ids - S["outer_prev"][1]).abs() > 12), pen["leap"])
        if pen.get("cross") and hand == "L":
            # the left hand stays under the melody: no note above the right hand's top
            # note sounding now (held from before) or, in a bar with a given right hand,
            # about to be played at this onset
            rh_now = [p for a, e, p, h in S["snd"] if h == "R" and a <= t < e]
            if S["themed"] and S["rh"] and S["rh"][0][0] == S["last_pos"]:
                rh_now += [p for p, _ in S["rh"][0][1]]
            if rh_now:
                add(P & (pitch_ids > max(rh_now)), pen["cross"])
        if mine and pen.get("span"):
            add(P & (pitch_ids - min(mine) > 16), pen["span"])
        if mine and pen.get("cluster"):
            add(P & (pitch_ids - max(mine) <= 2), pen["cluster"])
    # cadences: a planned V-I at a phrase end (V in a Bar_7 announcing I, I in a Bar_8
    # after V) or the piece's close (End_2, End_1)
    if pen.get("cad_foreign") or pen.get("cad_lt") or pen.get("final_top") or pen.get("arr_top"):
        d = int(T.ITOS[S["deg_tok"]][4:]) if S["deg_tok"] is not None else None
        prev = int(T.ITOS[S["prev_deg"]][4:]) if S["prev_deg"] is not None else None
        is_v = d == 7 and (S["countdown"] == 2 or (S["next_deg"] == 0 and S["label"] == 7))
        is_i = d == 0 and (S["countdown"] == 1 or (prev == 7 and S["label"] == 8))
        ton = T.tonic(S["key_sig"], S["mode_name"])
        rel = (pitch_ids - ton) % 12
        P = masks["Pitch_"]
        if (is_v or is_i) and pen.get("cad_foreign") and bool((allowed & P).any()):
            tones = (7, 11, 2, 5) if is_v else (0, 3 if S["mode_name"] == "minor" else 4, 7)
            ok = torch.zeros_like(P)
            for x in tones:
                ok |= rel == x
            add(allowed & P & ~ok, pen["cad_foreign"])
        if is_v and pen.get("cad_lt") and S["hand"] == "R" and bool((allowed & P).any()):
            add(allowed & P & (rel == 11), -pen["cad_lt"])           # a bonus: the leading tone
        if S["countdown"] == 1 and pen.get("final_top") and bool(allowed[T.EOS]) \
                and S["hand"] == "R" and S["on_notes"]:
            top = max(p for h, p in S["on_notes"] if h == "R") if any(h == "R" for h, _ in S["on_notes"]) else None
            if top is not None and (top - ton) % 12 != 0:
                eos = torch.zeros_like(P)
                eos[T.EOS] = True
                add(eos, pen["final_top"])                         # not yet: the top note is not the tonic
        if is_i and S["countdown"] is None and pen.get("arr_top") and S["last_pos"] == 0 \
                and S["hand"] == "R" and bool((allowed & P).any()):
            rtop = [p for h, p in S["on_notes"] if h == "R"]
            if rtop and (max(rtop) - ton) % 12 != 0:
                add(allowed & ~P, pen["arr_top"])                  # not yet: the top is not the tonic
                add(allowed & P & (rel == 0) & (pitch_ids > max(rtop)), -pen["arr_top"])
    if pen.get("settle") and S["label"] == 8 and S["countdown"] is None and S["last_pos"] >= 0 \
            and S["t0"] is not None:
        half = S["bar_len"] // 2
        add(allowed & masks["Pos_"] & (pos_ids >= half) & (pos_ids > S["last_pos"]), pen["settle"])
    if pen.get("end_short") and S["countdown"] in (1, 2):
        short = T.TPQ // 2
        if dur_ids is not None:
            add(allowed & masks["Dur_"] & (dur_ids < short), pen["end_short"])
        if S["last_pos"] >= 0:
            add(allowed & masks["Pos_"] & (pos_ids - S["last_pos"] < short), pen["end_short"])
    if pen.get("gap") and S["label"] not in (0, 8) and S["countdown"] != 1:
        beat = _beat(S["bar_len"], S["time"])
        pos_c = allowed & masks["Pos_"]
        if bool(pos_c.any()):
            add(pos_c & (S["t0"] + pos_ids - S["sound_end"] >= beat), pen["gap"])
        if bool((allowed & masks["Bar_"]).any()) and S["t0"] + S["bar_len"] - S["sound_end"] >= beat:
            add(masks["Bar_"] & allowed, pen["gap"])
    return vec


def _close_onset(S):
    """The onset just written is over: remember its outer voices, drop ended notes."""
    if S["t0"] is None or S["last_pos"] < 0:
        return
    t = S["t0"] + S["last_pos"]
    if S["on_notes"]:
        snd = [p for a, e, p, _ in S["snd"] if a <= t < e]
        if len(snd) >= 2:
            S["outer_prev"] = (min(snd), max(snd))
    S["on_notes"] = ()
    S["snd"] = tuple(n for n in S["snd"] if n[1] > t)


def off_grid(v):
    """Ticks (a tensor) not on a 32nd or a triplet 16th."""
    return (v % 3 != 0) & (v % 4 != 0)


@torch.no_grad()
def sample(model, bars=32, key=None, time_sig=None, temperature=1.0, top_k=None,
           seed=None, progress=None, cancel=None, tempo=None, prompt=None, mode=None,
           open_end=False, ending=False, repeat_keep=REPEAT_KEEP, cadence=True,
           deg_temperature=DEG_TEMPERATURE, deg_same=DEG_SAME, plan=None, rh=None, penalties=None,
           melody_only=False, close=0.0, start_pcs=None, lt_bonus=0.0, grid=False, tidy=False, long_last=0.0):
    """
    Returns a full token list (<bos> ... <eos>). key: int -7..7 or None (model
    chooses); time_sig: "3/4" etc. or None; tempo: 1..6 (Largo .. Presto) or None;
    mode: "major" / "minor" (the key signature's major key or its relative minor) or None.
    progress(bar, bars) is called per bar. prompt: token ids forced right after the
    header (opening bars from melody.to_prompt, or the context for an ending); the
    model continues them.

    `bars` is a minimum: the End_4..End_1 countdown starts at the first Bar_5 from
    bar bars-3 on, so the final cadence lands on a Bar_8 (end of an 8-bar phrase).
    If the phrase labels never get there, the countdown is forced from bar bars+4.
    The model cannot end before the countdown, and must end (<eos>) after End_1.

    open_end: write exactly `bars` bars and stop there, no countdown and no <eos> (the
    body of a piece whose ending the cadence model writes; see compose()).
    ending: the cadence model's mode. The prompt ends with the Ending marker; the
    model then writes ENDING_BARS bars, the countdown on the last four, and <eos>.

    cadence: a V-I close. The bar before the last (End_2) starts with Deg_7 (the bass on
    the dominant: V, or the cadential 6/4), the final bar (End_1) with Deg_0 (the tonic
    on beat 1, as in 65 % of the corpus's final bars), and the final bar is one held
    chord: every note starts on beat 1 and lasts at least half the bar.

    deg_temperature / deg_same: how the bar's bass step (Deg_) is chosen. The model
    makes that choice once per bar and leans on the safest answer (tonic) more than
    real music does; the Deg_ share of the probability is kept, but spread within the
    steps with this temperature, and the previous bar's step is weighted by deg_same.

    plan: a harmonic skeleton to fill out (harmony.plan): per bar its header tokens
    (Bar_ label, End_, Key_/Time_ changes, Deg_), used in order for the bars the model
    writes after the prompt. The model then chooses no Key_/Time_/Deg_ of its own and
    ends (or stops, open_end) when the plan is used up.

    A bar the model writes as an exact copy of the bar before is redone (back to its
    Bar_, sampled again) unless a random draw keeps it (repeat_keep; {} = off).

    rh: {index in plan: theme_rh spec} -- bars whose right hand is given (a form's
    returning theme). The model must reach each of its onset positions; there, after
    any left-hand notes, "R" brings in the given notes; it writes no right-hand notes
    of its own in that bar, and its left hand freely.

    melody_only: the melody model's tune (melody_train.py) -- one right-hand note per
    onset, no left hand, harmony, markings, key/tempo changes or pickup bar.
    lt_bonus: in a minor key, log-odds added to the raised 7th (the leading tone).

    grid: only onsets and lengths on the usual rhythm grid (32nds and triplet 16ths) --
    no quintuplets and the like, which the tokens hold only roughly.

    long_last: with open_end, the last bar favours long notes -- a note shorter than a beat,
    or an onset less than a beat after the one before, costs up to long_last log-odds
    (the shorter, the more).

    tidy: no key struck while it is still held, and no left-hand note held beyond the
    end of the next bar.
    start_pcs: pitch classes above the tonic the piece's first note must be on (a hard
    rule), e.g. (0, 4, 7): a tune starts on 1, 3 or 5.
    close: with open_end, the last bar closes the phrase -- once past its middle, a
    further onset or a final note that stops before the bar line costs close log-odds.
    """
    dev = model.tok_emb.weight.device
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed if seed is not None else int(time.time() * 1000) % 2**31)
    block = model.config.block_size
    masks = {k: v.to(dev) for k, v in MASKS.items()}
    banned = torch.zeros(len(T.VOCAB), dtype=torch.bool, device=dev)
    banned[[T.BOS, T.PAD]] = True
    if "Ending" in T.STOI:
        banned[T.STOI["Ending"]] = True
    banned |= masks["Goal_"] | masks["In_"]                  # harmony model's tokens
    if melody_only:
        banned |= (masks["Deg_"] | masks["Next_"] | masks["Key_"] | masks["Tempo_"] | masks["Mark"]
                   | masks["L"] | masks["End_"])
        R_ONLY = masks["Hand"] & ~masks["L"]
    has_endings = "End_1" in T.STOI and model.config.vocab_size > T.STOI["End_1"]
    has_marks = model.config.vocab_size > T.STOI["Fermata"]       # dynamics / tempo tokens
    pitch_pc = [m.to(dev) for m in PITCH_PC]
    has_mode = model.config.vocab_size > T.STOI["Mode_minor"]
    has_deg = model.config.vocab_size > T.STOI["Deg_11"]
    has_next = model.config.vocab_size > T.STOI["Next_11"]   # the next bar's step in the header
    header_last = ("Bar_", "End_", "Key_", "Time_", "Tempo_")
    pos_ids = torch.tensor([int(t[4:]) if t.startswith("Pos_") else -1 for t in T.VOCAB], device=dev)
    pitch_ids = torch.tensor([int(t[6:]) if t.startswith("Pitch_") else -1 for t in T.VOCAB], device=dev)
    dur_ids = torch.tensor([int(t[4:]) if t.startswith("Dur_") else -1 for t in T.VOCAB], device=dev)

    run = Cached(model)
    tokens = [T.BOS]
    logits = run(tokens)
    S = dict(n_bars=0, cur_key=None, cur_time=None, cur_tempo=None, cur_dyn=None, cur_mode=None,
             mode_name="major",
             key_sig=0,                  # current key signature (for Deg_ -> bass pitch class)
             deg_done=False, need_bass=None,  # Deg_ written in this bar / its bass still to come
             bar_len=T.bar_ticks((4, 4)), last_pos=-1,
             countdown=None,             # bars left including the current one, once ending
             end_bars=None,              # bars since the Ending marker (ending mode)
             min_pitch=None,             # a chord's notes go up (one hand, one position)
             prev_deg=None, deg_tok=None,    # the previous bar's / this bar's Deg_ id
             planned=0,                  # bars of `plan` used so far
             next_done=False, next_deg=None,  # Next_ written in this bar / its step
             commit=None,                # the step this bar's Deg_ must be (previous bar's Next_)
             rh=None, themed=False,      # given right hand still to come in this bar (onsets)
             rh_at=False, rh_lock=False, hand=None, rh_open=False,   # at a given onset / its notes written
             # for the rule penalties: absolute time of the bar, notes that may still sound
             # (start, end, pitch), notes struck at this onset (hand, pitch), the outer
             # voices (bass, top) at the onset before, when the last note ends
             t0=None, time=(4, 4), label=1, snd=(), on_notes=(), outer_prev=None,
             sound_end=0, pend=None)
    pen = {k: v for k, v in {**PENALTIES, **(penalties or {})}.items() if v}
    queue = list(prompt or [])           # tokens to force after the header
    max_tokens = len(queue) + (bars + 12) * 400
    bar_starts = []                      # index in tokens of each Bar_
    snap = None                          # state at the start of the current bar (for a redo)
    resets, tries, pending = 0, 0, []
    hdr_open = False                     # a planned bar header is still being forced
    theme_cache = {}                     # transposition per returning theme
    R_ID = T.STOI["R"]

    while len(tokens) < max_tokens:
        if cancel and cancel():
            break
        last = T.ITOS[tokens[-1]]
        n_bars = S["n_bars"]
        if len(tokens) == 1:
            allowed = masks["Key_"]
            forced = T.STOI[f"Key_{key}"] if key is not None else None
        elif len(tokens) == 2:
            allowed = masks["Time_"]
            forced = T.STOI[f"Time_{time_sig}"] if time_sig else None
        elif len(tokens) == 3 and has_marks:
            allowed = masks["Tempo_"].clone()
            allowed[T.STOI["Tempo_0"]] = False              # always a marked tempo
            forced = T.STOI[f"Tempo_{tempo}"] if tempo else None
        elif len(tokens) == 4 and has_mode:
            allowed = masks["Mode_"]
            forced = T.STOI[f"Mode_{mode}"] if mode else None
        else:
            forced = None
            if n_bars == 0:
                allowed = masks["Bar_"]
            elif last.startswith("Pitch_"):
                allowed = masks["Dur_"]
                if cadence and S["countdown"] == 1:                 # the final chord: held
                    long = masks["Dur_"] & (dur_ids >= S["bar_len"] // 2) & (dur_ids <= S["bar_len"])
                    if long.any():
                        allowed = long
            elif last.startswith("Pos_") and melody_only:
                allowed = R_ONLY                            # a tune: the right hand only
            elif last.startswith("Pos_"):
                allowed = masks["Mark"] | masks["Hand"]     # markings, then the notes
                if S["need_bass"] is not None:
                    allowed = masks["Mark"] | masks["L"]    # the bar's bass note comes first
                if S["themed"] and not S["rh_at"] and not (S["rh_open"] and not S["rh"]):
                    allowed = allowed.clone()
                    allowed[R_ID] = False                   # given right hand: none of its own
            elif last.startswith("Deg_"):
                allowed = masks["Pos_0"].clone()            # the bass step is on beat 1
                if has_next and plan is None and S["countdown"] != 1:
                    allowed |= masks["Next_"]               # ... after the look-ahead
            elif last.startswith("Next_") and S["deg_done"]:
                allowed = masks["Pos_0"]
            else:
                allowed = ~masks["Dur_"] & ~masks["End_"] & ~banned & ~masks["Time_"]   # no metre changes
                if not last.startswith(("Bar_", "End_", "Key_", "Time_", "Tempo_")):
                    allowed = allowed & ~masks["Key_"] & ~masks["Time_"] & ~masks["Tempo_"] & ~masks["Deg_"]
                if S["deg_done"]:
                    allowed = allowed & ~masks["Deg_"]          # one bass step per bar
                if S["next_done"] or not last.startswith(header_last) or plan is not None                         or S["countdown"] == 1:
                    allowed = allowed & ~masks["Next_"]         # one look-ahead, in the header
                if plan is None and S["commit"] is not None and not S["deg_done"]                         and last.startswith(header_last):
                    # the previous bar announced this bar's step (Next_): write it first
                    allowed = allowed & (masks["Key_"] | masks["Tempo_"])
                    allowed[T.STOI[f"Deg_{S['commit']}"]] = True
                allowed[T.STOI["Tempo_0"]] = False
                if melody_only:
                    allowed = allowed & ~banned
                    allowed[T.STOI["Bar_0"]] = False            # no pickup
                    if last.startswith("Dur_") or last == "R":
                        allowed = allowed & (masks["Pitch_"] if last == "R" else ~masks["Pitch_"])
                if last not in T.MARK_SET:
                    allowed = allowed & ~masks["Mark"]          # markings only right after Pos_
                else:
                    allowed = allowed & ~masks["Pitch_"]        # notes start with L / R
                # onsets move forward inside the bar and stay inside it (as in every
                # tokenized score); this rules out over-full bars
                allowed = allowed & ~(masks["Pos_"] & ~(pos_ids > S["last_pos"])
                                      | masks["Pos_"] & (pos_ids >= S["bar_len"]))
                if S["need_bass"] is not None:
                    if last in T.MARK_SET:
                        allowed = masks["Mark"] | masks["L"]
                    elif last == "L":
                        allowed = pitch_pc[S["need_bass"]]      # the step's pitch class
                if open_end:
                    allowed[T.EOS] = False                      # the cadence model ends it
                elif has_endings:
                    if S["countdown"] == 1:
                        allowed = allowed & ~masks["Bar_"]        # final bar: finish with <eos>
                    else:
                        allowed[T.EOS] = False                    # no ending before the countdown
                if plan is not None:
                    allowed = allowed & ~masks["Key_"] & ~masks["Time_"] & ~masks["Deg_"] & ~masks["Next_"]
                    if S["planned"] < len(plan):
                        allowed[T.EOS] = False
                    elif not open_end:
                        allowed = allowed & ~masks["Bar_"]     # the plan's last bar: end here
                        allowed[T.EOS] = True
                if S["themed"] and S["rh"]:                     # given onsets still to come
                    allowed = allowed & ~masks["Bar_"] & ~(masks["Pos_"] & (pos_ids > S["rh"][0][0]))
                    allowed[T.EOS] = False
                if S["themed"] and not last.startswith(header_last + ("Deg_", "Next_")):
                    if S["rh_at"]:                              # at a given onset: LH, then R
                        if last in T.MARK_SET:
                            allowed = allowed & (masks["Mark"] | masks["Hand"])
                        else:
                            allowed = allowed & masks["Pitch_"]
                            allowed[R_ID] = True
                    elif not (S["rh_open"] and not S["rh"]):     # (open: after the given notes)
                        allowed[R_ID] = False
                        if S["rh_lock"]:
                            allowed = allowed & ~masks["Pitch_"] & ~masks["Hand"]
            if S["min_pitch"] is not None:                   # as in every score: low to high
                allowed = allowed & ~(masks["Pitch_"] & (pitch_ids < S["min_pitch"]))
                # one hand's chord: no wider than a 12th (a hand cannot reach further)
                mine = [p for h, p in S["on_notes"] if h == S["hand"]]
                if mine:
                    allowed = allowed & ~(masks["Pitch_"] & (pitch_ids > min(mine) + MAX_SPAN))
                if len(mine) >= MAX_NOTES:               # a hand has five fingers
                    allowed = allowed & ~masks["Pitch_"]
            if cadence and S["countdown"] == 1:
                allowed = allowed & ~(masks["Pos_"] & (pos_ids > 0))  # final bar: one chord on beat 1
            if cadence and last == "End_1" and has_deg and plan is None:
                forced = T.STOI["Deg_0"]                    # the final bar: tonic in the bass
            if cadence and last == "End_2" and has_deg and plan is None:
                forced = T.STOI["Deg_7"]                    # the bar before: dominant in the bass
            if cadence and has_next and plan is None and S["countdown"] in (2, 3)                     and bool((allowed & masks["Next_"]).any()):
                # announce the V-I close: Next_7 in the bar before it, Next_0 then
                want = T.STOI["Next_7" if S["countdown"] == 3 else "Next_0"]
                allowed = allowed & ~masks["Next_"] & ~masks["Pos_"] & ~masks["Hand"] & ~masks["Bar_"]
                allowed[T.EOS] = False
                allowed[want] = True
            if queue:
                forced = queue.pop(0)

        if forced is None:
            if pending:                          # forced tokens not yet fed to the model
                logits = run(pending)
                pending = []
            lg = logits.masked_fill(~allowed, float("-inf")) / max(temperature, 1e-4)
            if pen:
                pv = _penalty(S, pen, allowed, masks, pitch_ids, pos_ids, dur_ids)
                if pv is not None:
                    lg = lg - pv
            if start_pcs and not S.get("any_pitch") and bool((allowed & masks["Pitch_"]).any()):
                ton = T.tonic(S["key_sig"], S["mode_name"])
                ok = torch.zeros_like(masks["Pitch_"])
                for x in start_pcs:
                    ok |= (pitch_ids - ton) % 12 == x
                if bool((allowed & ok).any()):
                    lg = lg.masked_fill(masks["Pitch_"] & ~ok, float("-inf"))
            def ban(mask):                       # a hard rule, unless it would leave no choice
                nonlocal lg
                if bool((allowed & ~mask).any()):
                    lg = lg.masked_fill(mask, float("-inf"))
            if melody_only and S["t0"] is not None:
                # one voice: the next note starts once the last one has ended
                ban(masks["Pos_"] & (S["t0"] + pos_ids < S["sound_end"]))
            if tidy and S["t0"] is not None and S["last_pos"] >= 0:
                now = S["t0"] + S["last_pos"]
                held = [n[2] for n in S["snd"] if n[0] < now < n[1]]
                if held:
                    ban(masks["Pitch_"] & torch.isin(pitch_ids, torch.tensor(held, device=dev)))
                if S.get("hand") == "L":
                    ban(masks["Dur_"] & (dur_ids > 2 * S["bar_len"] - S["last_pos"]))
            if grid:
                ban((masks["Pos_"] & off_grid(pos_ids)) | (masks["Dur_"] & off_grid(dur_ids)))
            if lt_bonus and S["mode_name"] == "minor":
                lt = masks["Pitch_"] & ((pitch_ids - T.tonic(S["key_sig"], "minor")) % 12 == 11)
                lg = lg + lt_bonus * lt.float()
            if melody_only and S.get("prev_mel") is not None:
                ban(masks["Pitch_"] & ((pitch_ids - S["prev_mel"]).abs() > MAX_LEAP))
            if melody_only and close and open_end and S["n_bars"] == bars:
                # the closing bar comes to rest: its last note starts in the first half, lands
                # on 1, 3 or 5 and is held to the bar line; nothing after it
                half, blen = S["bar_len"] // 2, S["bar_len"]
                ton = T.tonic(S["key_sig"], S["mode_name"])
                tri = (0, 3 if S["mode_name"] == "minor" else 4, 7)
                # (onsets up to mid-bar; a note that does not reach the bar line ends by
                # mid-bar, so there is always room for the closing note after it)
                if S.get("closed"):
                    ban(masks["Pos_"] | masks["Hand"] | masks["Pitch_"])
                else:
                    ban(masks["Bar_"] | (masks["Pos_"] & (pos_ids > half)))
                    p = max(S["last_pos"], 0)
                    trip = torch.zeros_like(masks["Pitch_"])
                    for x in tri:
                        trip |= (pitch_ids - ton) % 12 == x
                    if p >= half:                    # the last possible onset: the closing note
                        ban(masks["Pitch_"] & ~trip)
                    if S["pend"] is not None:
                        reach = masks["Dur_"] & (p + dur_ids >= blen)
                        if (S["pend"] - ton) % 12 in tri:
                            ban(masks["Dur_"] & ~reach & (p + dur_ids > half))
                        else:
                            ban(reach | (masks["Dur_"] & (p + dur_ids > half)))
                    elif S["last_pos"] >= 0 and not last.startswith("Pos_"):
                        ban(masks["Hand"])           # one note per onset
            if long_last and open_end and S["n_bars"] == bars and S["t0"] is not None:
                beat = _beat(S["bar_len"], S["time"])
                lg = lg - long_last * (masks["Dur_"] * (1 - dur_ids / beat).clamp(min=0))
                if S["last_pos"] >= 0:
                    lg = lg - long_last * (masks["Pos_"] * (1 - (pos_ids - S["last_pos"]) / beat).clamp(0, 1))
            if close and open_end and S["n_bars"] == bars and S["last_pos"] >= 0:
                # the tune's closing note: a tonic-chord tone (and, past mid-bar, no further onset
                # and a note that lasts to the bar line)
                tri = torch.zeros_like(masks["Pitch_"])
                ton = T.tonic(S["key_sig"], S["mode_name"])
                for x in (0, 3 if S["mode_name"] == "minor" else 4, 7):
                    tri |= (pitch_ids - ton) % 12 == x
                reach = masks["Dur_"] & (dur_ids >= S["bar_len"] - S["last_pos"])
                if S["pend"] is not None and (S["pend"] - ton) % 12 not in (0, 3 if S["mode_name"] == "minor" else 4, 7):
                    lg = lg - close * reach.float()
                if S["last_pos"] >= S["bar_len"] // 2:
                    lg = lg - close * (masks["Pos_"].float() + (masks["Dur_"] & ~reach).float()
                                       + (masks["Pitch_"] & ~tri).float())
            if top_k:
                v, _ = torch.topk(lg, min(top_k, int(allowed.sum())))
                lg[lg < v[-1]] = float("-inf")
            probs = F.softmax(lg, dim=-1)
            # the bass step is chosen at Deg_ (or, with look-ahead, at Next_ a bar early)
            dm = (masks["Deg_"] | masks["Next_"]) & allowed
            same = S["prev_deg"]
            if bool((masks["Next_"] & allowed).any()):
                same = T.STOI[f"Next_{T.ITOS[S['deg_tok']][4:]}"] if S["deg_tok"] is not None else None
            if (deg_temperature != 1.0 or deg_same != 1.0) and plan is None and bool(dm.any()):
                pd = probs * dm
                mass = pd.sum()
                if mass > 0:
                    w = (pd / mass).clamp_min(1e-12) ** (1.0 / deg_temperature) * dm
                    if same is not None:
                        w[same] *= deg_same
                    probs = probs * ~dm + w / w.sum() * mass
            probs = probs.cpu()
            nxt = int(torch.multinomial(probs, 1, generator=gen))
        else:
            nxt = forced

        if ending and S["end_bars"] is not None and T.ITOS[nxt].startswith("Bar_") and plan is None:
            # the ending is one 8-bar phrase: its bars are labelled 1..8 (final cadence on 8)
            nxt = T.STOI[f"Bar_{min(S['end_bars'] + 1, T.PHRASE)}"]
        t = T.ITOS[nxt]
        # a bar just finished: redo it if it copies the bar before (sampled bars only)
        if (t.startswith("Bar_") or t == "<eos>") and forced is None and repeat_keep \
                and len(bar_starts) >= 2 and snap is not None and snap["resets"] == resets and not S["themed"]                 and snap["bar"] == bar_starts[-1]:
            cur = _bar_content(tokens, bar_starts[-1], len(tokens))
            prev = _bar_content(tokens, bar_starts[-2], bar_starts[-1])
            if cur == prev and cur:
                copies = 2
                for j in range(len(bar_starts) - 2, 0, -1):
                    if _bar_content(tokens, bar_starts[j - 1], bar_starts[j]) != cur:
                        break
                    copies += 1
                keep = repeat_keep.get(copies, min(repeat_keep.values()))
                if tries < REPEAT_TRIES and float(torch.rand(1, generator=gen)) >= keep:
                    tries += 1
                    del tokens[snap["len"]:]
                    run.truncate(snap["cache"])
                    logits, pending = snap["logits"], []
                    S = dict(snap["S"])
                    continue
        if t == "<eos>":
            break
        new = [nxt]
        theme = None
        if t.startswith("Bar_"):
            if plan is not None and forced is None:
                if S["planned"] >= len(plan):
                    break                                # open_end: the planned body is done
                hdr = plan[S["planned"]]
                theme = rh.get(S["planned"]) if rh else None
                S["rh_open"] = bool(theme and theme.get("open"))
                theme = theme_rh(tokens, bar_starts, theme, theme_cache) if theme else None
                S["planned"] += 1
                nxt, t = hdr[0], T.ITOS[hdr[0]]
                new = [nxt]
                queue[:0] = hdr[1:]                      # End_/Key_/Time_/Deg_ come next
                hdr_open = bool(hdr[1:])
            elif (open_end or not has_endings) and n_bars == bars and not ending and plan is None:
                break
            S["n_bars"] = n_bars = n_bars + 1
            _close_onset(S)
            S["t0"] = 0 if S["t0"] is None else S["t0"] + S["bar_len"]
            S["label"] = int(t[4:])
            S["last_pos"] = -1
            S["deg_done"], S["need_bass"] = False, None
            S["min_pitch"] = None
            S["prev_deg"], S["deg_tok"] = S["deg_tok"], None
            S["commit"], S["next_deg"], S["next_done"] = S["next_deg"], None, False
            S["rh_at"] = S["rh_lock"] = False
            S["themed"] = plan is not None and forced is None and theme is not None
            S["rh"] = tuple(o for o in theme if o[0] < S["bar_len"]) if S["themed"] else None
            if ending and S["end_bars"] is not None:
                S["end_bars"] += 1
            if has_endings and not open_end and plan is None:
                if S["countdown"] is not None:
                    S["countdown"] -= 1
                elif ending:
                    if S["end_bars"] == T.ENDING_BARS - 3:
                        S["countdown"] = 4
                elif (t == "Bar_5" and n_bars >= bars - 3) or n_bars >= bars + 4:
                    S["countdown"] = 4
                if S["countdown"] is not None:
                    new.append(T.STOI[f"End_{S['countdown']}"])
            if progress:
                cd = S["countdown"]
                progress(n_bars, max(bars, n_bars + (cd - 1 if cd else 0)))
        elif t == "Ending":
            S["end_bars"] = 0
        elif t.startswith("End_"):
            S["countdown"] = int(t[4:])          # (from a plan)
        elif t.startswith("Pos_"):
            _close_onset(S)
            S["last_pos"] = int(t[4:])
            S["min_pitch"] = None
            S["rh_lock"] = False
            S["rh_at"] = bool(S["themed"] and S["rh"] and S["rh"][0][0] == S["last_pos"])
        elif t.startswith("Key_"):
            S["cur_key"] = nxt
            S["key_sig"] = int(t[4:])
        elif t.startswith("Deg_"):
            S["deg_done"], S["need_bass"] = True, (T.tonic(S["key_sig"], S["mode_name"]) + int(t[4:])) % 12
            S["deg_tok"] = nxt
        elif t.startswith("Next_"):
            S["next_done"], S["next_deg"] = True, int(t[5:])
        elif t.startswith("Mode_"):
            S["cur_mode"], S["mode_name"] = nxt, t[5:]
        elif t.startswith("Pitch_"):
            S["any_pitch"] = True
            if melody_only:
                S["prev_mel"] = int(t[6:])
            S["need_bass"] = None
            S["min_pitch"] = int(t[6:]) + 1
            S["pend"] = int(t[6:])
        elif t.startswith("Dur_") and S["pend"] is not None and S["t0"] is not None:
            if melody_only and S["n_bars"] == bars and max(S["last_pos"], 0) + int(t[4:]) >= S["bar_len"]:
                S["closed"] = True
            a = S["t0"] + max(S["last_pos"], 0)
            S["snd"] = S["snd"] + ((a, a + int(t[4:]), S["pend"], S["hand"]),)
            S["on_notes"] = S["on_notes"] + ((S["hand"], S["pend"]),)
            S["sound_end"] = max(S["sound_end"], a + int(t[4:]))
            S["pend"] = None
        elif t in ("L", "R"):
            S["min_pitch"] = None
            S["hand"] = t
            if t == "R" and S["rh_at"]:                  # the given right-hand notes
                queue[:0] = [T.STOI[x] for p, d in S["rh"][0][1] for x in (f"Pitch_{p}", f"Dur_{d}")]
                S["rh"], S["rh_at"], S["rh_lock"] = S["rh"][1:], False, True
        elif t.startswith("Tempo_"):
            S["cur_tempo"] = nxt
        elif nxt in LEVELS:
            S["cur_dyn"] = nxt
        elif t.startswith("Time_"):
            S["cur_time"] = nxt
            n, d = t[5:].split("/")
            S["bar_len"] = T.bar_ticks((int(n), int(d)))
            S["time"] = (int(n), int(d))
        if t.startswith("Bar_"):
            tries = 0                            # a new bar (a redo never comes back here)
            bar_starts.append(len(tokens))
        tokens.extend(new)

        if run.length + len(pending) + len(new) >= block:
            # context full: keep the most recent tokens behind a Key/Time prefix
            keep = tokens[-(block * 3 // 4):]
            run.reset()
            resets += 1
            pending = []
            prefix = [x for x in (S["cur_key"], S["cur_time"], S["cur_tempo"], S["cur_mode"], S["cur_dyn"])
                      if x is not None]
            logits = run(prefix + keep)
        elif queue:
            pending.extend(new)                  # next token is forced too: feed them together
        else:
            logits = run(pending + new)
            pending = []
        if (t.startswith("Bar_") or hdr_open) and not queue:
            hdr_open = False
            # the model is about to write this bar's content: remember where, to redo it
            snap = {"bar": bar_starts[-1], "len": len(tokens), "cache": run.length,
                    "S": dict(S), "logits": logits, "resets": resets}
    return tokens + ([] if open_end else [T.EOS])


def with_next(skel):
    """Per-bar planned headers + Next_ (the following bar's step), as the composer reads them."""
    out = []
    for i, h in enumerate(skel):
        h = list(h)
        if i + 1 < len(skel):
            d = next((T.ITOS[x][4:] for x in skel[i + 1] if T.ITOS[x].startswith("Deg_")), None)
            if d is not None:
                h.append(T.STOI[f"Next_{d}"])
        out.append(h)
    return out


def _for(model, skel):
    """The plan as this model reads it (with Next_ if it knows the look-ahead token)."""
    if skel is None:
        return None
    return with_next(skel) if model.config.vocab_size > T.STOI["Next_11"] else skel


# themes and tunes keep to the rhythm grid (off it, a theme of quintuplets against
# triplets is unreadable as notation). Real pieces leave the grid in 1.4 % of their
# first 8 bars, 4.8 % of openings have such a bar
THEME_GRID = True
# themes: no key struck while still held, no left-hand note held past the end of the next
# bar (otherwise: a left-hand chord held 3-4 bars under other left-hand notes).
# First 8 bars: real pieces strike a held key in 0.15 % of left-hand
# notes, themes without the rule in 0.4 %; 3 % of real openings hold a note that long
THEME_TIDY = True
# bar 8 of a theme / a tune favours long notes (sample's long_last).
# 40 each at strength 0 / 2 / 4, melody note length in bar 8 in beats:
# themes 0.65 / 0.78 / 0.89 (real piano openings 0.76), a note of half a bar or more in
# 35 / 40 / 50 % (real 40 %); tunes 1.14 / 1.19 / 1.30 (real song tunes 1.26), notes under
# a beat 35 / 29 / 16 % (real 39 %). 2 lands on real music for themes; 4 overshoots
THEME_LONG = 2.0
TUNE_LONG = 2.0
THEME_BARS = 8                     # the theme model's opening (theme_train.py)
THEME_TRIES = 5                    # rewrites of a theme with bars lacking a melody
MAX_LEAP = 12                      # a tune never leaps more than an octave
# minor tunes: log-odds bonus for the leading tone (40 minor
# tunes each, bonus 0 / 1 / 2): tunes using it 38 / 57 / 85 % (real song tunes 44 %), resolved
# up to the tonic 69 / 73 / 39 % -- at 2 it crowds the tune and stops resolving
TUNE_LT = 1.0
TUNE_CLOSE = 2.0                   # a tune's bar 8 closes the phrase (sample's close)
TUNE_CENTRE = 71                   # median melody pitch of real piano openings (B4..C5)


def _melody_bars(tokens):
    """How many of a piece's full bars have right-hand notes."""
    notes, meta = T.decode(tokens)
    has = {n["bar"] for n in notes if n["hand"] == "R"}
    return sum(1 for k, b in enumerate(meta["bars"]) if b["label"] != 0 and k in has)


def _one_voice(tune, bar_len):
    """A tune's notes cut to end where the next one starts (a single voice; the sampler
    already keeps onsets after the last note's end, unless that left it no choice)."""
    durs = sorted(int(t[4:]) for t in T.VOCAB if t.startswith("Dur_"))
    out, notes, bar, pos = list(tune), [], -1, 0      # (index of its Dur_ token, start tick)
    for i, t in enumerate(out):
        n = T.ITOS[t]
        if n.startswith("Bar_"):
            bar += 1
        elif n.startswith("Pos_"):
            pos = int(n[4:])
        elif n.startswith("Dur_"):
            notes.append((i, bar * bar_len + pos))
    for (i, a), (_, b) in zip(notes, notes[1:]):
        if a + int(T.ITOS[out[i]][4:]) > b > a:
            out[i] = T.STOI[f"Dur_{max(d for d in durs if d <= b - a)}"]
    return out


# Krumhansl-Kessler key profiles: how typical each pitch class is
KK_MAJ = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
KK_MIN = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]


def _stays_minor(out):
    """A minor tune that sounds minor: its notes (by duration) fit the minor key on its
    tonic better than the relative major (29 % of the melody
    model's minor tunes drift, real song tunes 21 %). True for a major tune."""
    notes, meta = T.decode(list(out) + [T.EOS])
    if (meta.get("mode") or "major") != "minor" or not notes:
        return True
    ton = T.tonic(meta["key"], "minor")
    h = np.zeros(12)
    for n in notes:
        h[(n["pitch"] - ton) % 12] += n["dur"]
    if (h > 0).sum() < 2:
        return True
    return np.corrcoef(h, KK_MIN)[0, 1] > np.corrcoef(np.roll(h, -3), KK_MAJ)[0, 1]


def _tune(melody_model, key, time_sig, tempo, mode, temperature, top_k, seed, cancel=None, close=None,
          pickup=False):
    """An 8-bar tune from the melody model (its bars only, no header): one with notes in
    every bar and starting in the first half of its first bar, up to THEME_TRIES tries
    (the best of them is kept).
    The late start: 28 % of the song-book tunes begin their first full bar
    2+ beats in (the pickup written inside bar 1), and the model learned it; inside a
    piece that leaves the right hand silent for 2-3 beats as the theme enters (sonata
    bars 17 / 57: 8 of 30 pieces each).
    pickup (the Melodies tab; a piece's form needs its tune to start on bar 1): a first
    bar that starts in its second half is a pickup -- it becomes Bar_0 and the model
    writes the 8 full bars after it again, from that pickup."""
    num, den = (int(x) for x in (time_sig or "4/4").split("/"))
    half = num * 4 * T.TPQ // den // 2

    def late(out):
        names = [T.ITOS[t] for t in out]
        b = next((i for i, n in enumerate(names) if n.startswith("Bar_") and n != "Bar_0"), None)
        pos = next((int(n[4:]) for n in names[b + 1:] if n.startswith("Pos_")), 0) if b is not None else 0
        return pos >= half

    best, best_n = None, (-1, False)
    for k in range(THEME_TRIES):
        out = sample(melody_model, THEME_BARS, key, time_sig, temperature, top_k,
                     None if seed is None else seed + 101 * k, cancel=cancel, tempo=tempo, mode=mode,
                     open_end=True, melody_only=True, penalties={k: 0 for k in PENALTIES},
                     close=TUNE_CLOSE if close is None else close,
                     start_pcs=(0, 3 if mode == "minor" else 4, 7),     # 1, 3 or 5 (song tunes: 93 %)
                     lt_bonus=TUNE_LT, grid=THEME_GRID, long_last=TUNE_LONG)
        n = (_melody_bars(out), pickup or not late(out), _stays_minor(out))
        if n > best_n:
            best, best_n = out, n
        if n >= (THEME_BARS, True, True) or (cancel and cancel()):
            break
    tune = _one_voice(best[5 if T.ITOS[best[4]].startswith("Mode_") else 4:], 2 * half)
    if pickup and late(best) and T.ITOS[tune[0]] == "Bar_1":
        nxt = next(i for i in range(1, len(tune)) if T.ITOS[tune[i]].startswith("Bar_"))
        lead = [T.STOI["Bar_0"]] + tune[1:nxt]
        for k in range(THEME_TRIES):                 # (a minor tune: one that stays minor)
            out = sample(melody_model, THEME_BARS + 1, key, time_sig, temperature, top_k,
                         None if seed is None else seed + 7 + 101 * k, cancel=cancel, tempo=tempo, mode=mode,
                         prompt=lead, open_end=True, melody_only=True, penalties={k: 0 for k in PENALTIES},
                         close=TUNE_CLOSE if close is None else close, lt_bonus=TUNE_LT, grid=THEME_GRID, long_last=TUNE_LONG)
            if _stays_minor(out) or (cancel and cancel()):
                break
        tune = _one_voice(out[5 if T.ITOS[out[4]].startswith("Mode_") else 4:], 2 * half)
    # the register of a piano melody: song books have tunes for low voices too (bass
    # clef); moved by whole octaves to centre near TUNE_CENTRE
    ps = sorted(int(T.ITOS[t][6:]) for t in tune if T.ITOS[t].startswith("Pitch_"))
    if ps:
        shift = 12 * round((TUNE_CENTRE - ps[len(ps) // 2]) / 12)
        if shift and T.PITCH_LO <= ps[0] + shift and ps[-1] + shift <= T.PITCH_HI:
            tune = [T.STOI[f"Pitch_{int(T.ITOS[t][6:]) + shift}"] if T.ITOS[t].startswith("Pitch_") else t
                    for t in tune]
    return tune


def _theme_sample(theme, bars, key, time_sig, temperature, top_k, seed, cancel=None, **kw):
    """A theme from the theme model, with a melody (right-hand notes) in every bar: a
    form's returns bring back the right hand, so a theme that leaves it empty (an
    accompaniment-only start) is written again, up to THEME_TRIES times; the one with
    the most melody bars is kept."""
    best, best_n = None, -1
    for k in range(THEME_TRIES):
        out = sample(theme, bars, key, time_sig, temperature, top_k,
                     None if seed is None else seed + 101 * k, cancel=cancel, open_end=True,
                     grid=THEME_GRID, tidy=THEME_TIDY, long_last=THEME_LONG, **kw)
        n = _melody_bars(out)
        if n > best_n:
            best, best_n = out, n
        if n >= bars or (cancel and cancel()):
            break
        kw["progress"] = None                     # the bar counter has shown this theme once
    return best


def compose(model, ender, bars=32, key=None, time_sig=None, temperature=1.0, top_k=None,
            seed=None, progress=None, cancel=None, tempo=None, prompt=None, mode=None,
            harmony=None, harmony_end=None, harmony_temperature=1.15, form=None, diffusion=None,
            theme=None, who=None, penalties=None, melody=None, melody_weight=0.5,
            melody_model=None):
    """
    A piece in up to three steps:
      1. harmony (harmony.py; optional): the harmony model plans the skeleton -- per
         bar its phrase position, key/time changes and bass step -- and the harmony
         cadence model its final 8 bars (countdown, V-I close)
      2. the composer writes bars - 8 bars (open_end), following the skeleton if any
      3. the cadence model (cadence_train.py) reads the end of that and writes the
         final 8 bars (following the skeleton's last 8 bars, if any)
    Arguments as sample(); ender None = the composer writes the ending too.
    form: a harmony.FORMS name (needs the harmony model): fixed length, phrase layout
    and harmonic waypoints.
    diffusion: the diffusion harmony model (harmony_diffusion.py): plans the skeleton
    instead of the left-to-right harmony model (which then only picks the header).
    theme: the theme model (theme_train.py): with a harmony plan and no prompt, it
    writes the opening THEME_BARS bars (following the plan), and the composer goes on
    from there as if they were a user's melody prompt.
    melody: a right-hand melody for the opening bars (melody.to_prompt's bars, or the
    melody model's): the harmony plan follows it (harmonize.py, melody_weight: 0.5
    predicts the real steps of held-out pieces best), and the
    composer accompanies it -- those bars take it as their right hand, the left hand
    is the composer's; after its last note the composer goes on.
    melody_model: the melody model (melody_train.py): with no melody or prompt given,
    it writes the opening tune (and a form's later themes, in their key) before the
    harmony is planned; the tunes are then treated as a given melody.
    who: a dict to fill in with who wrote which bars (counting Bar_ tokens from 0):
    melody (the prompt's bars), theme (bars up to here by the theme model), returns
    (bars whose right hand is a returning theme), cadence (the cadence model's first bar).
    """
    who = {} if who is None else who
    nb = T.ENDING_BARS
    skel = None
    k_prompt = sum(T.ITOS[t].startswith("Bar_") for t in (prompt or []))
    who.update(melody=k_prompt, theme=k_prompt, returns=[], cadence=None)
    mel_starts = [i for i, t in enumerate(melody or []) if T.ITOS[t].startswith("Bar_")]
    k_mel = len(mel_starts)
    if harmony is not None:
        import harmony as H
        if form:
            bars = H.FORMS[form]["bars"]
        import harmonize as HZ

        def mel_fit(tune, k, md, shift=0, at=0):
            bars_ = HZ.from_tokens([T.BOS, T.STOI[f"Key_{k}"], T.STOI[f"Time_{time_sig or '4/4'}"],
                                    T.STOI["Tempo_4"], T.STOI[f"Mode_{md}"]] + list(tune))[0]
            return {at + b: np.roll(v, shift) for b, v in HZ.fit(bars_, md, weight=melody_weight).items()}
        fit, more = {}, {}                    # more: {first bar: tune} of a form's later themes
        if melody_model is not None and not melody and not prompt:
            h0 = H.header(harmony, key, time_sig, tempo, mode, harmony_temperature, seed)
            key, time_sig, tempo, mode = h0["key"], h0["time"], h0["tempo"] or None, h0["mode"]
            melody = _tune(melody_model, key, time_sig, tempo, mode, temperature, top_k, seed, cancel)
            mel_starts = [i for i, t in enumerate(melody) if T.ITOS[t].startswith("Bar_")]
            k_mel = len(mel_starts)
            for s2, kind in (H.FORMS[form].get("themes", []) if form else []):
                shift = 7 if mode != "minor" else 3                  # V / the relative major
                key2 = key + 1 if mode != "minor" else key
                key2 = key2 - 12 if key2 > 7 else key2
                more[s2 - 1] = _tune(melody_model, key2, time_sig, tempo, "major", temperature, top_k,
                                     None if seed is None else seed + 7, cancel)
                if melody_weight:
                    fit.update(mel_fit(more[s2 - 1], key2, "major", shift, s2 - 1))
            who["melody_model"] = True
        body_bars = max(bars - nb, 4, k_prompt, k_mel)
        if melody and key is not None and mode is not None and melody_weight:
            fit.update(mel_fit(melody, key, mode))
        fit = fit or None
        keep = max(k_prompt, k_mel)
        if diffusion is not None:
            import harmony_diffusion as HD
            hdr, skel = HD.plan(diffusion, harmony, body_bars + nb, key, time_sig, tempo, mode,
                                temperature=1.0, seed=seed, keep_bars=keep,
                                form=form if body_bars + nb == bars else None, fit=fit)
        else:
            hdr, skel = H.plan(harmony, harmony_end, body_bars + nb, key, time_sig, tempo, mode,
                               temperature=harmony_temperature, seed=seed, keep_bars=keep,
                               form=form if body_bars + nb == bars else None, fit=fit)
        key, time_sig, tempo, mode = hdr["key"], hdr["time"], hdr["tempo"] or None, hdr["mode"]
        if theme is not None and not prompt and not melody and body_bars > THEME_BARS:
            opening = _theme_sample(theme, THEME_BARS, key, time_sig, temperature, top_k, seed,
                                    progress=(lambda b, n: progress(b, body_bars + nb)) if progress else None,
                                    cancel=cancel, tempo=tempo, mode=mode,
                                    plan=_for(theme, skel)[:THEME_BARS], penalties=penalties)
            if cancel and cancel():
                return opening + [T.EOS]
            n_head = 5 if T.ITOS[opening[4]].startswith("Mode_") else 4
            prompt = opening[n_head:]
            k_prompt = sum(T.ITOS[t].startswith("Bar_") for t in prompt)
            who["theme"] = k_prompt
            if seed is not None:
                seed += 1                                # the composer's own random stream
    # a form's returning themes: the right hand of the source bars (see sample's rh)
    specs = {}
    if form and skel is not None:
        tonic = T.tonic(key, mode or "major")
        for start, src, n_ret, kind in H.FORMS[form].get("returns", []):
            opts = ((0,) if kind == "same" else (7, -5) if kind == "develop"
                    else (-7, 5) if mode != "minor" else (-3, 9))
            minor = tonic if kind == "dominant" and mode == "minor" else None
            if kind == "key":                            # the planner's choice: read it off the plan
                steps = [next((int(T.ITOS[x][4:]) for x in h if T.ITOS[x].startswith("Deg_")), None) for h in skel]
                by, k_min, _, _ = H.picked_key(steps, start - 1, src - 1, mode or "major")
                opts = (by, by - 12)
                minor = (tonic + k_min) % 12 if k_min is not None else None
            block = tuple(src - 1 + k for k in range(n_ret))
            for k in range(n_ret):
                specs[start - 1 + k] = {"src": src - 1 + k, "opts": opts, "minor": minor, "block": block}
    # a given melody: its bars' right hand (the last one open: the composer may go on)
    if melody and not prompt:
        ends = mel_starts[1:] + [len(melody)]
        for i, (a, b) in enumerate(zip(mel_starts, ends)):
            specs[i] = {"fixed": tuple(bar_rh(list(melody), a, b)), "open": i == k_mel - 1}
        who["melody"] = k_mel
    for a0, tune in (more.items() if harmony is not None else []):
        st = [i for i, t in enumerate(tune) if T.ITOS[t].startswith("Bar_")]
        for i, (a, b) in enumerate(zip(st, st[1:] + [len(tune)])):
            specs[a0 + i] = {"fixed": tuple(bar_rh(list(tune), a, b))}
        who.setdefault("themes", []).append((a0, a0 + len(st)))
    who["returns"] = sorted(a for a in specs if a >= max(k_prompt, who["melody"])
                            and not any(x <= a < y for x, y in who.get("themes", [])))
    # a form's later themes (sonata: theme 2, in the dominant / relative major): the
    # composer writes up to the theme, the theme model writes the theme as the opening
    # of a piece in that key (following the plan), and it all becomes the prompt
    if theme is not None and form and skel is not None:
        for s2, kind in H.FORMS[form].get("themes", []):
            a, b = s2 - 1, s2 - 1 + THEME_BARS
            if a in more:
                continue                                 # the melody model's tune
            body_end = max(bars - nb, 4, k_prompt) if ender is not None else bars
            if not (k_prompt <= a and b <= body_end):
                continue
            seq = sample(model, a, key, time_sig, temperature, top_k, seed, cancel=cancel,
                         progress=(lambda b_, n: progress(b_, bars)) if progress else None,
                         tempo=tempo, prompt=prompt, mode=mode, open_end=True,
                         plan=_for(model, skel)[k_prompt:a],
                         rh={x - k_prompt: sp for x, sp in specs.items() if k_prompt <= x < a} or None,
                         penalties=penalties) if a > k_prompt else None
            if cancel and cancel():
                return (seq or []) + [T.EOS]
            if seq is not None:
                prompt = seq[5 if T.ITOS[seq[4]].startswith("Mode_") else 4:]
            # the theme's key: V in major, the relative major in minor
            shift, mode2 = (7, "major") if mode != "minor" else (3, "major")
            key2 = key + 1 if mode != "minor" else key
            key2 = key2 - 12 if key2 > 7 else key2

            def move(x, by):
                n = T.ITOS[x]
                for kind_ in ("Deg_", "Next_"):
                    if n.startswith(kind_):
                        return T.STOI[f"{kind_}{(int(n[len(kind_):]) + by) % 12}"]
                return x
            skel2 = [[move(x, -shift) for x in h] for h in skel]
            th = _theme_sample(theme, THEME_BARS, key2, time_sig, temperature, top_k,
                               None if seed is None else seed + 7, cancel=cancel, tempo=tempo, mode=mode2,
                               plan=_for(theme, skel2)[a:b], penalties=penalties)
            if cancel and cancel():
                return prompt + [T.EOS]
            th = [move(x, shift) for x in th[5 if T.ITOS[th[4]].startswith("Mode_") else 4:]]
            prompt = list(prompt) + th
            k_prompt = sum(T.ITOS[t].startswith("Bar_") for t in prompt)
            who.setdefault("themes", []).append((a, k_prompt))
            if seed is not None:
                seed += 13
        who["returns"] = sorted(x for x in specs if x >= max(k_prompt, who["melody"]))
    if ender is None:
        return sample(model, bars, key, time_sig, temperature, top_k, seed, progress, cancel,
                      tempo=tempo, prompt=prompt, mode=mode,
                      plan=_for(model, skel)[k_prompt:] if skel is not None else None,
                      rh={a - k_prompt: sp for a, sp in specs.items() if a >= k_prompt} or None,
                      penalties=penalties)
    body_bars = max(bars - nb, 4, k_prompt)
    total = body_bars + nb
    who["cadence"] = body_bars
    body = sample(model, body_bars, key, time_sig, temperature, top_k, seed,
                  progress=(lambda b, n: progress(b, total)) if progress else None, cancel=cancel,
                  tempo=tempo, prompt=prompt, mode=mode, open_end=True,
                  plan=_for(model, skel)[k_prompt:body_bars] if skel is not None else None,
                  rh={a - k_prompt: sp for a, sp in specs.items() if k_prompt <= a < body_bars} or None,
                  penalties=penalties)
    if cancel and cancel():
        return body + [T.EOS]
    head = body[:5] if T.ITOS[body[4]].startswith("Mode_") else body[:4]
    bar_idx = [k for k, t in enumerate(body) if T.ITOS[t].startswith("Bar_")]
    # context: as many whole bars of the body as fit, leaving room for the ending
    budget = ender.config.block_size - 1200
    start = next((k for k in bar_idx if len(body) - k <= budget), bar_idx[-1])
    state = {}
    for t in body[:start]:
        name = T.ITOS[t]
        for kind in ("Key_", "Time_", "Tempo_", "Mode_"):
            if name.startswith(kind):
                state[kind] = name[len(kind):]
        if t in LEVELS:
            state["Dyn_"] = t
    ctx = ([state["Dyn_"]] if "Dyn_" in state else []) + body[start:] + [T.STOI["Ending"]]
    has_mode = ender.config.vocab_size > T.STOI["Mode_minor"]
    tempo_k = int(state.get("Tempo_", T.ITOS[head[3]][6:]))
    n_ctx = len(bar_idx) - bar_idx.index(start)
    # returns inside the ending: their source bars are all in the body now
    cache = {}
    rh_end = {a - body_bars: {"fixed": theme_rh(body, bar_idx, sp, cache)}
              for a, sp in sorted(specs.items()) if a >= body_bars}
    rh_end = {k: v for k, v in rh_end.items() if v["fixed"]} or None
    out = sample(ender, nb, int(state["Key_"]), state["Time_"], temperature, top_k,
                 None if seed is None else seed + 1,
                 progress=(lambda b, n: progress(body_bars + max(0, b - n_ctx), total)) if progress else None,
                 cancel=cancel, tempo=tempo_k or None, prompt=ctx,
                 mode=state.get("Mode_") if has_mode else None, ending=True,
                 plan=_for(ender, skel)[body_bars:] if skel is not None else None, rh=rh_end,
                 penalties=penalties)
    tail = out[out.index(T.STOI["Ending"]) + 1:] if T.STOI["Ending"] in out else [T.EOS]
    return body + tail


def save(tokens, stem):
    import render
    os.makedirs(OUT_DIR, exist_ok=True)
    notes, meta = T.decode(tokens)
    T.write_midi(notes, os.path.join(OUT_DIR, stem + ".mid"), meta)
    with open(os.path.join(OUT_DIR, stem + ".musicxml"), "w", encoding="utf8") as f:
        f.write(render.musicxml(tokens, title=stem))
    with open(os.path.join(OUT_DIR, stem + ".txt"), "w", encoding="utf8") as f:
        f.write(" ".join(T.ITOS[i] for i in tokens))
    return [os.path.join(OUT_DIR, stem + ext) for ext in (".mid", ".musicxml", ".txt")]


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("--bars", type=int, default=32)
    ap.add_argument("--n", type=int, default=1, help="number of pieces")
    ap.add_argument("--key", type=int, default=None, help="sharps (+) / flats (-), e.g. -3")
    ap.add_argument("--time", default=None, help="e.g. 3/4")
    ap.add_argument("--tempo", type=int, default=None, help="1..6 = Largo, Adagio, Andante, Moderato, Allegro, Presto")
    ap.add_argument("--mode", choices=["major", "minor"], default=None)
    ap.add_argument("--ender", default=None, help="cadence model checkpoint (cadence_train.py)")
    ap.add_argument("--no_repeat_fix", action="store_true", help="keep bars that copy the bar before")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    model, info = load(args.checkpoint)
    ender = load(args.ender)[0] if args.ender else None
    if args.no_repeat_fix:
        REPEAT_KEEP.clear()
    print(f"loaded {args.checkpoint} (step {info['iter']}, val {info['best_val_loss']:.4f}) on {info['device']}")
    for k in range(args.n):
        seed = (args.seed + k) if args.seed is not None else None
        t0 = time.time()
        toks = compose(model, ender, args.bars, args.key, args.time, args.temperature, args.top_k, seed,
                       tempo=args.tempo, mode=args.mode)
        stem = time.strftime("%Y%m%d-%H%M%S") + f"_{k}"
        files = save(toks, stem)
        notes, meta = T.decode(toks)
        print(f"{stem}: {len(toks)} tokens, {len(notes)} notes, {len(meta['bars'])} bars, "
              f"Key {meta['key']} Time {meta['time']}, {time.time() - t0:.1f}s -> {files[0]}")
