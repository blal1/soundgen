"""Music-writing helpers and modern mixing effects.

Music: `lead_voicing` (rule-based voice leading of a chord progression, compose `voicing="lead"`),
`dice_game` (dice-chosen bars from a table of 11 candidates per bar, compose melody mode `dice`),
`mozart_dice` / `mozart_dice_spec` (the 1787 dice minuet in C, 3/8: real table and 176 measures, compose
melody mode `dice` with `table="mozart"`),
`divvy` / `ddm` (stochastic binary subdivision, compose melody mode `ddm`), `kpa` (in-betweening of two
phrases), `fract` (fractal interpolation of a melody, compose melody mode `fract`).

Sound: `jfxr` sfx (the jfxr engine with its seeded preset generators: pickup, laser, explosion, powerup,
hit, jump, blip).

Effects: `ott` (3-band upward + downward compressor), `transient_shaper`, `ms_eq`, `dereverb`, `denoise`.
"""
from __future__ import annotations

import itertools
import math

import numba
import numpy as np
from scipy.signal import lfilter

from . import filters as F
from .core import DEFAULT_SR, to_mono
from .dsp import split_bands
from .fx import _per_channel, effect
from .retro import RSR, _finish
from .sfx import sfx
from .spectral import istft, stft


# ============================================================================ voice leading
LEAD_PARALLEL = 60.0     # cost of one parallel perfect interval (avoided whenever another voicing exists)
LEAD_COMMON = 2.0        # a common tone not kept in its voice
LEAD_TENDENCY = 10.0     # leading tone that does not rise to the tonic
LEAD_MISSING = 6.0       # chord tone left out
LEAD_SPACING = 3.0       # per semitone of more than an octave between adjacent upper voices
LEAD_OVERLAP = 2.0       # a voice moving past the previous pitch of its neighbour
LEAD_UNISON = 1.5        # two upper voices on one pitch


def _parallels(prev, cur) -> int:
    from .choir import parallel_perfects
    return parallel_perfects(list(prev)[::-1], list(cur)[::-1])      # it takes voices high to low


def _lead_cost(prev, cur, pcs, key_pc):
    have = {round((p - key_pc) % 12, 3) for p in cur}
    cost = LEAD_MISSING * sum(1 for pc in pcs if round(pc % 12, 3) not in have) + LEAD_UNISON * (len(cur) - len(set(cur)))
    for a, b in zip(cur[1:], cur[2:]):
        cost += LEAD_SPACING * max(0.0, b - a - 12)
    if prev is None:
        return cost
    cost += sum(abs(a - b) for a, b in zip(prev, cur))
    cost += LEAD_PARALLEL * _parallels(prev, cur)
    for i, (a, b) in enumerate(zip(prev, cur)):
        pa = (a - key_pc) % 12
        if abs(pa - 11) < 0.5 and any(abs(pc % 12) < 0.5 for pc in pcs) and not 0.5 <= b - a <= 1.5:
            cost += LEAD_TENDENCY
        if any(abs((pa - pc) % 12) < 1e-3 for pc in pcs) and abs(a - b) > 1e-6:
            cost += LEAD_COMMON
        if (i > 0 and b < prev[i - 1] - 1e-6) or (i + 1 < len(cur) and b > prev[i + 1] + 1e-6):
            cost += LEAD_OVERLAP
    return cost


def lead_step(prev, pcs, key_pc: float = 0, lo: float = 48, hi: float = 72, n: int | None = None) -> list[float]:
    """Next voicing of chord `pcs` (offsets from the key, root first) after `prev` (MIDI, low to high, or None):
    root in the bass, no crossing (an inner unison may double a tone), every chord tone present, the smallest total motion, common tones kept,
    the leading tone rising to the tonic, no parallel fifths or octaves, upper voices within an octave."""
    n = len(prev) if prev else (n or max(4, len(pcs)))
    pitches = sorted({key_pc + pc + 12 * o for pc in pcs for o in range(-1, 11) if lo - 1e-6 <= key_pc + pc + 12 * o <= hi + 1e-6})
    basses = [p for p in pitches if abs((p - key_pc - pcs[0]) % 12) < 1e-6 and p <= lo + 14]
    if not basses or len(pitches) < n:
        raise ValueError(f"range {lo}-{hi} too narrow for a {n}-voice chord")
    best, bc = None, math.inf
    for b in basses:
        ups = [p for p in pitches if p > b + 1e-6]
        if prev:                                    # prune: candidates near the previous upper voices
            ups = sorted(ups, key=lambda p: min(abs(p - q) for q in prev[1:]))[:max(n + 4, 8)]
            ups.sort()
        for combo in itertools.combinations_with_replacement(ups, n - 1):      # an inner unison doubles a tone
            cur = (b, *combo)
            c = _lead_cost(prev, cur, pcs, key_pc)
            if prev is None:
                c += (abs(sum(cur[1:]) / (n - 1) - (lo + hi) / 2 - 3) + 0.3 * (cur[0] - lo) + 0.5 * (cur[-1] - cur[1])
                      + 3 * LEAD_UNISON * (n - len(set(cur))))      # first chord: low bass, close distinct upper voices
            if c < bc:
                best, bc = cur, c
    return [round(p, 6) for p in best]


def lead_voicing(progression, key_pc: float = 0, lo: float = 48, hi: float = 72, n: int | None = None) -> list[list[float]]:
    """Voicings (MIDI, low to high) of a list of chords given as pitch-class offsets from the key."""
    out, prev = [], None
    for pcs in progression:
        prev = lead_step(prev, list(pcs), key_pc, lo, hi, n)
        out.append(prev)
    return out


# ============================================================================ stochastic binary subdivision
def divvy(n: int, density: float, res: int, rng) -> list[bool]:
    """Pattern of n slots: slot 0 is struck; the span is halved again with chance density % while longer than res."""
    pat = [False] * n

    def rec(lo, hi):
        pat[lo] = True
        if rng.integers(101) < density and hi - lo > res:
            mid = (lo + hi) >> 1
            rec(lo, mid)
            rec(mid, hi)
    rec(0, n)
    return pat


DDM_SLOTS = 64
# key (or step when |key| <= 12), density %, finest division of the bar, duration in 64ths, velocity 0..127, name
DDM_DRUMS = [(45, 75, 2, 0, 96, "BD"), (52, 75, 4, 0, 96, "SD"), (57, 50, 8, 0, 120, "HHC"), (51, 50, 8, 0, 64, "RIM"),
             (48, 67, 8, 0, 80, "TOM3"), (54, 70, 8, 0, 64, "CLAP"), (55, 75, 8, 0, 64, "COWB"), (59, 50, 16, 0, 80, "HHO"),
             (53, 67, 16, 0, 72, "TOM1")]
DDM_SCAT = [(69, 33, 8, 12, 64, "A4"), (64, 33, 8, 12, 64, "E4"), (1, 60, 16, 28, 64, "up"), (-1, 65, 16, 28, 64, "down"),
            (1, 55, 32, 4, 64, "up"), (-1, 50, 32, 4, 64, "down")]


def ddm(lines, nbars: int, rng, meter: float = 4.0, scale=None, limits=(0, 127), maxrep: int = 2, start: int = 60) -> list[dict]:
    """One instrument at a time from prioritised lines (key or step, density, division, dur, vel, name): each
    line's bar pattern is a `divvy`; at a slot the first line that wants it plays. A key of 12 or less moves
    the current note by that many steps of `scale` (pitch classes) or semitones. A pattern set is kept for
    1..maxrep bars. Events: t, dur in beats, pitch, vel 0..1, name."""
    sc = None if scale is None else {int(round(p)) % 12 for p in scale}
    out, note, last, rpt, pats = [], int(start), None, 0, None
    for bar in range(nbars):
        rpt -= 1
        if rpt < 0:
            pats = [divvy(DDM_SLOTS, d, DDM_SLOTS // r, rng) for _, d, r, *_ in lines]
            rpt = int(rng.integers(maxrep))
        for t in range(DDM_SLOTS):
            for (key, _, _, dur, vel, name), pat in zip(lines, pats):
                if not pat[t]:
                    continue
                if abs(key) > 12:
                    note = int(key)
                elif sc:
                    d = 1 if key > 0 else -1
                    for _ in range(abs(int(key))):
                        note += d
                        while note % 12 not in sc:
                            note += d
                else:
                    note += int(key)
                if not limits[0] <= note <= limits[1]:
                    continue
                tb = (bar * DDM_SLOTS + t) * meter / DDM_SLOTS
                if last and last["pitch"] == note and last["t"] + last["dur"] > tb + 1e-9:
                    last["dur"] = tb - last["t"] + max(dur, 1) * meter / DDM_SLOTS
                    break
                if last and last["t"] + last["dur"] > tb:
                    last["dur"] = tb - last["t"]
                last = {"t": tb, "dur": max(dur, 1) * meter / DDM_SLOTS, "pitch": float(note), "vel": vel / 127.0, "name": name}
                out.append(last)
                break
    return out


# ============================================================================ key phrase animation, fractal interpolation
WHITE = (0, 2, 4, 5, 7, 9, 11)


def _sinterp(b, e, step, steps, scale):
    q = b + (e - b) * step / steps + 0.5
    d = 0.0
    while d < 7.0:
        for i in (int(q + d), int(q - d)):
            if i % 12 in scale:
                return i
        d += 0.5
    return int(q)


def kpa(a: list[dict], b: list[dict], steps: int = 3, len_a: float | None = None, len_b: float | None = None, scale=WHITE) -> list[dict]:
    """Phrase a, then `steps` phrases interpolated from a to b (the last one is b): onsets, ends and velocities
    linearly, pitches linearly then pulled to the nearest note of `scale` (pitch classes). Same note count."""
    if len(a) != len(b):
        raise ValueError("kpa needs two phrases with the same number of notes")
    sc = {int(round(p)) % 12 for p in scale}
    la = len_a if len_a is not None else max(e["t"] + e["dur"] for e in a)
    lb = len_b if len_b is not None else max(e["t"] + e["dur"] for e in b)
    out, t0 = [dict(e) for e in a], la
    for s in range(1, steps + 1):
        f = s / steps
        for x, y in zip(a, b):
            on = x["t"] + (y["t"] - x["t"]) * f
            off = x["t"] + x["dur"] + (y["t"] + y["dur"] - x["t"] - x["dur"]) * f
            out.append({"t": t0 + on, "dur": off - on, "pitch": float(_sinterp(int(round(x["pitch"])), int(round(y["pitch"])), s, steps, sc)),
                        "vel": x["vel"] + (y["vel"] - x["vel"]) * f})
        t0 += la + (lb - la) * f
    return out


def fract(events: list[dict], res: float = 1.0, rug: float = 4.0, seed: int = 1, scale=None) -> list[dict]:
    """Fractal interpolation: between two successive notes farther apart than `res` quarter notes a note is put
    at the midpoint, its pitch the mean of the two plus a reproducible offset of at most +-rug semitones per
    quarter note of the gap (hashed from its time and `seed`), recursively; `scale` (pitch classes) pulls the
    new notes into a scale. Every note then lasts until the next one (the last keeps its length)."""
    ev = sorted((dict(e) for e in events), key=lambda e: e["t"])
    if len(ev) < 2:
        return ev
    sc = None if scale is None else {int(round(p)) % 12 for p in scale}
    R = res * 120

    def interp(on, nn, now, d):
        now += seed
        i = ((now * now) & 0x0FFFFFFF) % 2001
        dmid = (on + nn) / 2.0 + rug * d * (1000 - i) / 120000.0
        imid = int(dmid + 0.5)
        k = 1 if imid <= dmid else -1
        while sc is not None and imid % 12 not in sc:
            imid += k
        return imid

    out = [ev[0]]

    def rec(o, n):
        d = n["w"] - o["w"]
        if d <= R:
            out.append(n)
            return
        w = (o["w"] + n["w"]) // 2
        m = {"w": w, "t": w / 120.0, "dur": 0.0, "pitch": float(interp(int(round(o["pitch"])), int(round(n["pitch"])), w, d)),
             "vel": (o["vel"] + n["vel"]) / 2.0}
        rec(o, m)
        rec(m, n)
    for e in ev:
        e["w"] = int(round(e["t"] * 120))
    for o, n in zip(ev, ev[1:]):
        rec(o, n)
    for a, b in zip(out, out[1:]):
        a["dur"] = b["t"] - a["t"]
    for e in out:
        e.pop("w", None)
    return out


# ============================================================================ dice game
def _dice_bar(tones, scale, rng, meter, grid):
    n = max(1, int(round(meter / grid)))
    on = [i for i, h in enumerate(divvy(n, 60, 1, rng)) if h]
    mid = scale[len(scale) // 2]
    p = min(tones, key=lambda x: abs(x - mid))
    out = []
    for k, s in enumerate(on):
        if k:
            if rng.random() < 0.6:
                j = scale.index(min(scale, key=lambda x: abs(x - p)))
                p = scale[min(len(scale) - 1, max(0, j + int(rng.choice((-1, 1)))))]
            else:
                p = tones[int(rng.integers(len(tones)))]
        end = on[k + 1] if k + 1 < len(on) else n
        out.append((s * grid, (end - s) * grid, float(p)))
    return out


def dice_game(bar_tones, scale, rng, meter: float = 3.0, grid: float = 0.5, columns: int = 11):
    """Table of `columns` candidate bars per bar position (each over that bar's chord tones), one chosen by the
    sum of two dice (2..12 -> column 0..10); the last bar is the same in every column (the cadence, the chord's
    tone nearest the middle of `scale`, held). Returns (events, rolls, table)."""
    scale = sorted(scale)
    mid = scale[len(scale) // 2]
    table = []
    for b, tones in enumerate(bar_tones):
        if b == len(bar_tones) - 1:
            table.append([[(0.0, meter, float(min(tones, key=lambda x: abs(x - mid))))]] * columns)
        else:
            table.append([_dice_bar(tones, scale, rng, meter, grid) for _ in range(columns)])
    rolls = [int(rng.integers(1, 7) + rng.integers(1, 7)) for _ in bar_tones]
    ev = []
    for b, r in enumerate(rolls):
        for t, d, p in table[b][min(columns - 1, r - 2)]:
            ev.append({"t": b * meter + t, "dur": d * 0.95, "pitch": p, "vel": 0.75 if t == 0 else 0.62})
    return ev, rolls, table


# ============================================================================ the 1787 dice minuet (K. 516f)
MOZART_FILE = "mozart_dice.toml"        # soundsynth/presets: the 11 x 16 table and the 176 measures as note facts
MOZART_BPM = 80.0                       # the tempo mark, quarter notes per minute (3/8: an eighth is half a beat)
MOZART_HANDS = ("left", "right")
_MOZART = {}


def mozart_data() -> dict:
    """The dice table (`table`: rows r2..r12 of 16 measure numbers, cadence sets) and the measures
    (`m001`..`m176`: per hand a list of [onset, duration in eighths of the 3/8 bar, MIDI pitch];
    a measure with two endings has the second in left/right and the first in left_1/right_1)."""
    if not _MOZART:
        from pathlib import Path

        from .presets import tomllib
        with open(Path(__file__).with_name("presets") / MOZART_FILE, "rb") as fh:
            d = tomllib.load(fh)
        d.pop("schema", None)
        d.pop("family", None)
        _MOZART.update(d)
    return _MOZART


def mozart_measures(rolls) -> list[int]:
    """Measure numbers (1..176) chosen by the dice sums `rolls` (2..12), output bar i -> column i % 16."""
    t = mozart_data()["table"]
    out = []
    for i, r in enumerate(rolls):
        r = int(r)
        if not 2 <= r <= 12:
            raise ValueError(f"dice sum {r}: 2..12")
        out.append(int(t[f"r{r}"][i % 16]))
    return out


def mozart_dice(rng, bars: int = 16, hand: str = "both", eighth: float = 0.5, transpose: float = 0, repeats: bool = False):
    """The dice minuet: two dice per output bar pick one of 11 measures from the table; `bars` bars (the
    16 of the table, cycled), both hands or one (`hand` left|right|both), an eighth note lasting `eighth`
    time units (0.5 = beats at the quarter-note tempo `MOZART_BPM`), `transpose` semitones. `repeats`
    plays each 8-bar half twice, bar 8 taking its first ending the first time. Returns (events, rolls, measures)."""
    if hand not in ("both", "left", "right"):
        raise ValueError("hand: both|left|right")
    d = mozart_data()
    rolls = [int(rng.integers(1, 7) + rng.integers(1, 7)) for _ in range(int(bars))]
    meas = mozart_measures(rolls)
    plan = []                                           # (bar index into rolls, first ending?)
    if repeats:
        for h0 in range(0, len(rolls), 8):
            half = list(range(h0, min(h0 + 8, len(rolls))))
            plan += [(b, b % 16 == 7) for b in half] + [(b, False) for b in half]
    else:
        plan = [(b, False) for b in range(len(rolls))]
    hands = MOZART_HANDS if hand == "both" else (hand,)
    ev = []
    for k, (b, first) in enumerate(plan):
        m = d[f"m{meas[b]:03d}"]
        for h in hands:
            for on, du, p in (m.get(f"{h}_1", m[h]) if first else m[h]):
                vel = (0.72 if h == "right" else 0.58) + (0.08 if on == 0 else 0.0)
                ev.append({"t": (k * 3 + on) * eighth, "dur": du * eighth * 0.98, "pitch": float(p + transpose), "vel": vel, "hand": h})
    ev.sort(key=lambda e: (e["t"], e["pitch"]))
    return ev, rolls, meas


def mozart_dice_spec(seed: int = 1, inst: str = "piano", bars: int = 16, repeats: bool = False, gain: float = 0.8) -> dict:
    """A render-ready group (tempo `MOZART_BPM`, one `seq` layer per hand on `inst`) of a seeded dice minuet."""
    from .compose import _layers_from_events
    ev = mozart_dice(np.random.default_rng(int(seed)), bars, "both", 0.5, 0, repeats)[0]
    layers = []
    for h in MOZART_HANDS:
        layers += _layers_from_events([e for e in ev if e["hand"] == h], {"inst": inst, "legato": 1.0}, inst)
    return {"type": "group", "bpm": MOZART_BPM, "gain": float(gain), "layers": layers}


# ============================================================================ jfxr
# key: (default, min, max, step); the knobs of jfxr in its own units (s, %, Hz, ms, bits)
JFXR = {
    "attack": (0.0, 0.0, 5.0, 0.01), "sustain": (0.0, 0.0, 5.0, 0.01), "punch": (0.0, 0.0, 100.0, 10.0), "decay": (0.0, 0.0, 5.0, 0.01),
    "tremolo_depth": (0.0, 0.0, 100.0, 1.0), "tremolo_freq": (10.0, 0.0, 1000.0, 1.0),
    "freq": (500.0, 10.0, 10000.0, 100.0), "freq_sweep": (0.0, -10000.0, 10000.0, 100.0), "freq_delta_sweep": (0.0, -10000.0, 10000.0, 100.0),
    "repeat": (0.0, 0.0, 100.0, 0.1), "jump1_onset": (33.0, 0.0, 100.0, 5.0), "jump1": (0.0, -100.0, 100.0, 5.0),
    "jump2_onset": (66.0, 0.0, 100.0, 5.0), "jump2": (0.0, -100.0, 100.0, 5.0),
    "harmonics": (0, 0, 5, 1), "harmonics_falloff": (0.5, 0.0, 1.0, 0.01),
    "vibrato_depth": (0.0, 0.0, 1000.0, 10.0), "vibrato_freq": (10.0, 0.0, 1000.0, 1.0),
    "duty": (50.0, 0.0, 100.0, 5.0), "duty_sweep": (0.0, -100.0, 100.0, 5.0),
    "flanger": (0.0, 0.0, 50.0, 1.0), "flanger_sweep": (0.0, -50.0, 50.0, 1.0),
    "bit_crush": (16, 1, 16, 1), "bit_crush_sweep": (0, -16, 16, 1),
    "lowpass": (22050.0, 0.0, 22050.0, 100.0), "lowpass_sweep": (0.0, -22050.0, 22050.0, 100.0),
    "highpass": (0.0, 0.0, 22050.0, 100.0), "highpass_sweep": (0.0, -22050.0, 22050.0, 100.0),
    "compression": (1.0, 0.0, 5.0, 0.1),
}
_JINT = {"harmonics", "bit_crush", "bit_crush_sweep"}
JFXR_WAVES = ("sine", "triangle", "sawtooth", "square", "tangent", "whistle", "breaker", "whitenoise", "pinknoise", "brownnoise")
_JHELP = {
    "attack": "s to full volume", "sustain": "s held at full volume", "punch": "% extra volume at the start of the sustain, fading out",
    "decay": "s fade to silence", "tremolo_depth": "% volume wobble", "tremolo_freq": "Hz of the volume wobble",
    "freq": "Hz start pitch", "freq_sweep": "Hz added linearly over each repeat cycle", "freq_delta_sweep": "Hz added quadratically",
    "repeat": "Hz the pitch cycle restarts (0 = once)", "jump1_onset": "% of the cycle where jump 1 happens", "jump1": "% pitch jump 1",
    "jump2_onset": "% of the cycle where jump 2 happens", "jump2": "% pitch jump 2", "harmonics": "overtones added 0..5",
    "harmonics_falloff": "each overtone this fraction of the previous", "vibrato_depth": "Hz pitch wobble", "vibrato_freq": "Hz of the pitch wobble",
    "duty": "square: % of the cycle high", "duty_sweep": "square: % duty change per cycle", "flanger": "ms of the self-delay mixed in",
    "flanger_sweep": "ms delay change over the sound", "bit_crush": "bits per sample 1..16", "bit_crush_sweep": "bits change over the sound",
    "lowpass": "Hz one-pole low-pass (22050 = off)", "lowpass_sweep": "Hz low-pass change over the sound", "highpass": "Hz one-pole high-pass (0 = off)",
    "highpass_sweep": "Hz high-pass change over the sound", "compression": "sample magnitude power (<1 lifts the quiet parts)",
}
_TONAL = ["sine", "triangle", "sawtooth", "square", "tangent", "whistle", "breaker"]


class _JR:
    def __init__(self, seed):
        self.r = np.random.default_rng(seed)

    def u(self, a=0.0, b=1.0):
        return a + (b - a) * float(self.r.random())

    def i(self, a, b):
        return int(math.floor(self.u(a, b)))

    def coin(self, p):
        return self.u() < p

    def pick(self, xs):
        return xs[self.i(0, len(xs))]


def _jset(p, k, v):
    _, lo, hi, step = JFXR[k]
    v = min(max(v, lo), hi)
    p[k] = int(round(v)) if k in _JINT else v


def _jrand(p, R, k, lo=None, hi=None):
    _, a, b, step = JFXR[k]
    lo, hi = (a if lo is None else lo), (b if hi is None else hi)
    _jset(p, k, R.i(lo, hi) if k in _JINT else round(R.u(lo, hi) / step) * step)


def jfxr_params(preset="none", seed=0, mutate=0) -> dict:
    """jfxr knobs drawn by its seeded preset generator (pickup|laser|explosion|powerup|hit|jump|blip|none), then
    `mutate` rounds of its mutation (each changed knob +-5 % of its range; enums and booleans flip at 10 %)."""
    p = {k: v[0] for k, v in JFXR.items()} | {"wave": "sine", "interpolate_noise": True}
    R = _JR(seed)
    rnd = lambda k, lo=None, hi=None: _jrand(p, R, k, lo, hi)        # noqa: E731
    flang = lambda q=0.5: (rnd("flanger", 0, 10), rnd("flanger_sweep", -10, 10)) if R.coin(q) else None   # noqa: E731
    punch = lambda: rnd("punch", 0, 100) if R.coin(0.5) else None      # noqa: E731
    if preset in ("pickup", "coin", "jump"):
        p["wave"] = R.pick(["sine", "square", "whistle", "breaker"])
        rnd("duty")
        rnd("duty_sweep")
        rnd("sustain", 0.02, 0.1)
        punch()
        rnd("decay", 0.05, 0.4)
        rnd("freq", 100, 2000)
        if preset == "jump":
            rnd("freq_sweep", 200, 2000)
            flang(0.3)
            if R.coin(0.5):
                rnd("lowpass")
            if R.coin(0.5):
                rnd("highpass")
        else:
            if R.coin(0.7):
                rnd("jump1_onset", 10, 30)
                rnd("jump1", 10, 100)
                if R.coin(0.3):
                    rnd("jump2_onset", 20, 40)
                    rnd("jump2", 10, 100)
            flang()
    elif preset in ("laser", "shoot"):
        p["wave"] = R.pick(_TONAL)
        rnd("duty")
        rnd("duty_sweep")
        rnd("sustain", 0.02, 0.1)
        punch()
        rnd("decay", 0.02, 0.1)
        rnd("freq", 500, 2000)
        rnd("freq_sweep", -200, -2000)
        rnd("freq_delta_sweep", -200, -2000)
        if R.coin(0.5):
            rnd("vibrato_depth", 0, 0.5 * p["freq"])
            rnd("vibrato_freq", 0, 100)
        flang()
    elif preset == "explosion":
        p["wave"] = R.pick(["whitenoise", "pinknoise", "brownnoise"])
        p["interpolate_noise"] = R.u() >= 0.5
        rnd("sustain", 0.05, 0.1)
        punch()
        rnd("decay", 0.3, 0.5)
        rnd("freq", *((10000, 20000) if p["wave"] == "brownnoise" else (1000, 10000)))
        rnd("freq_sweep", -1000, -5000)
        rnd("freq_delta_sweep", -1000, -5000)
        if R.coin(0.5):
            rnd("tremolo_depth", 0, 50)
            rnd("tremolo_freq", 0, 100)
        flang()
        if R.coin(0.5):
            rnd("compression", 0.5, 2.0)
    elif preset == "powerup":
        p["wave"] = R.pick(_TONAL)
        rnd("duty")
        rnd("duty_sweep")
        rnd("sustain", 0.05, 0.2)
        punch()
        rnd("decay", 0.1, 0.4)
        rnd("freq", 500, 2000)
        rnd("freq_sweep", 0, 2000)
        rnd("freq_delta_sweep", 0, 2000)
        if R.coin(0.5):
            rnd("repeat", 0, 20)
        if R.coin(0.5):
            rnd("vibrato_depth")
            rnd("vibrato_freq")
    elif preset in ("hit", "hurt"):
        p["wave"] = R.pick(["sawtooth", "square", "tangent", "whitenoise", "pinknoise", "brownnoise"])
        rnd("sustain", 0.02, 0.1)
        punch()
        rnd("decay", 0.02, 0.1)
        rnd("freq", 500, 1000)
        rnd("freq_sweep", -200, -1000)
        rnd("freq_delta_sweep", -200, -1000)
        flang()
        rnd("lowpass_sweep")
    elif preset in ("blip", "select"):
        p["wave"] = R.pick(_TONAL)
        rnd("duty", 10, 90)
        rnd("sustain", 0.01, 0.07)
        rnd("decay", 0, 0.03)
        rnd("freq", 100, 3000)
        if R.coin(0.5):
            rnd("harmonics")
            rnd("harmonics_falloff")
    elif preset == "none":
        p["sustain"] = 0.2
    else:
        raise ValueError(f"jfxr preset {preset!r}: none|pickup|laser|explosion|powerup|hit|jump|blip")
    for _ in range(int(mutate)):
        for k, (dflt, lo, hi, step) in JFXR.items():
            if k in _JINT:
                _jset(p, k, p[k] + R.i(-1, 1))
            elif p[k] != dflt or R.coin(0.3):
                r = 0.05 * (hi - lo)
                _jset(p, k, round((p[k] + R.u(-r, r)) / step) * step)
        if R.coin(0.1):
            p["interpolate_noise"] = not p["interpolate_noise"]
        if R.coin(0.1):
            p["wave"] = R.pick(list(JFXR_WAVES))
    return p


@numba.njit(cache=True)
def _jfxr_brown(w):
    y = np.empty_like(w)
    z = 0.0
    for j in range(w.shape[0]):
        z = min(1.0, max(-1.0, z + 0.1 * w[j]))
        y[j] = z
    return y


@numba.njit(cache=True)
def _jfxr_filters(x, alp, ahp, lp_on, hp_on):
    y = np.empty_like(x)
    lprev = 0.0
    hin = 0.0
    hout = 0.0
    for i in range(x.shape[0]):
        s = x[i]
        if lp_on:
            s = alp[i] * s + (1.0 - alp[i]) * lprev
            lprev = s
        if hp_on:
            o = s
            s = ahp[i] * (hout - hin + s)
            hin = o
            hout = s
        y[i] = s
    return y


def jfxr_render(p: dict, max_dur: float = 3.0) -> np.ndarray:
    """jfxr synthesis at 44.1 kHz: oscillator (with overtones) -> envelope -> flanger -> bit crush -> low-pass ->
    high-pass -> compression; raw, not normalised."""
    sr = RSR
    dur = p["attack"] + p["sustain"] + p["decay"]
    n = max(1, min(int(math.ceil(sr * dur)), int(sr * max_dur)))
    t = np.arange(n) / sr
    rep = max(p["repeat"], 1.0 / max(dur, 1e-9))
    fr = (t * rep) % 1.0
    f = p["freq"] + fr * p["freq_sweep"] + fr * fr * p["freq_delta_sweep"]
    f = f * np.where(fr > p["jump1_onset"] / 100, 1 + p["jump1"] / 100, 1.0) * np.where(fr > p["jump2_onset"] / 100, 1 + p["jump2"] / 100, 1.0)
    if p["vibrato_depth"]:
        f = f + 1 - p["vibrato_depth"] * (0.5 - 0.5 * np.sin(2 * np.pi * t * p["vibrato_freq"]))
    phi = np.cumsum(np.maximum(f, 0.0)) / sr
    H = int(p["harmonics"])
    amps = p["harmonics_falloff"] ** np.arange(H + 1)
    amps = amps / amps.sum()
    w = p["wave"]
    x = np.zeros(n)
    if w.endswith("noise"):
        k = [np.floor(2 * (h + 1) * phi).astype(np.int64) for h in range(H + 1)]
        draws = np.random.default_rng(0x3CF78BA3).uniform(-1.0, 1.0, int(max(kk[-1] for kk in k)) + 2)
        if w == "pinknoise":
            v = sum(lfilter([c], [1, -a], draws) for a, c in ((0.99886, 0.0555179), (0.99332, 0.0750759), (0.969, 0.153852),
                                                              (0.8665, 0.3104856), (0.55, 0.5329522), (-0.7616, 0.016898)))
            v = (v + 0.5362 * draws + 0.115926 * np.concatenate([[0.0], draws[:-1]])) / 7
        elif w == "brownnoise":
            v = _jfxr_brown(draws)
        else:
            v = draws
        seq = np.concatenate([[0.0], v])               # value 0 before the first draw
    for h in range(H + 1):
        ph = (phi * (h + 1)) % 1.0
        if w == "sine":
            o = np.sin(2 * np.pi * ph)
        elif w == "triangle":
            o = np.where(ph < 0.25, 4 * ph, np.where(ph < 0.75, 2 - 4 * ph, -4 + 4 * ph))
        elif w == "sawtooth":
            o = np.where(ph < 0.5, 2 * ph, -2 + 2 * ph)
        elif w == "square":
            o = np.where(ph < (p["duty"] + fr * p["duty_sweep"]) / 100, 1.0, -1.0)
        elif w == "tangent":
            o = np.clip(0.3 * np.tan(np.pi * ph), -2, 2)
        elif w == "whistle":
            o = 0.75 * np.sin(2 * np.pi * ph) + 0.25 * np.sin(40 * np.pi * ph)
        elif w == "breaker":
            q = (ph + math.sqrt(0.75)) % 1.0
            o = -1 + 2 * np.abs(1 - 2 * q * q)
        else:
            kk = np.minimum(k[h], seq.shape[0] - 1)
            cur, prv = seq[kk], seq[np.maximum(kk - 1, 0)]
            q = (2 * (h + 1) * phi) % 1.0
            o = prv + (cur - prv) * q if p["interpolate_noise"] else cur
        x += amps[h] * o
    a, s, d, pu = p["attack"], p["sustain"], p["decay"], p["punch"]
    if a or pu or d or p["tremolo_depth"]:
        with np.errstate(divide="ignore", invalid="ignore"):
            env = np.where(t < a, t / max(a, 1e-12), np.where(t < a + s, 1 + pu / 100 * (1 - (t - a) / max(s, 1e-12)),
                                                              np.where(t < a + s + d, 1 - (t - a - s) / max(d, 1e-12), 0.0)))
        if p["tremolo_depth"]:
            env = env * (1 - p["tremolo_depth"] / 100 * (0.5 + 0.5 * np.cos(2 * np.pi * t * p["tremolo_freq"])))
        x = x * env
    i = np.arange(n)
    if p["flanger"] or p["flanger_sweep"]:
        B = int(math.ceil(sr * 0.1))
        off = np.clip(np.round((p["flanger"] + i / n * p["flanger_sweep"]) / 1000 * sr).astype(np.int64), 0, B - 1)
        src = i - off
        x = x + np.where(src >= 0, x[np.maximum(src, 0)], 0.0)
    steps = 2.0 ** np.clip(np.round(p["bit_crush"] + i / n * p["bit_crush_sweep"]), 1, 16)
    x = -1 + 2 * np.round((0.5 + 0.5 * x) * steps) / steps
    lp = np.clip(p["lowpass"] + i / n * p["lowpass_sweep"], 0, sr / 2)
    hp = np.clip(p["highpass"] + i / n * p["highpass_sweep"], 0, sr / 2)
    lp_on = not (p["lowpass"] >= sr / 2 and p["lowpass"] + p["lowpass_sweep"] >= sr / 2)
    hp_on = not (p["highpass"] <= 0 and p["highpass"] + p["highpass_sweep"] <= 0)
    if lp_on or hp_on:
        cl = np.cos(lp / sr * np.pi)
        with np.errstate(divide="ignore", invalid="ignore"):
            alp = np.where(cl <= 0, 1.0, 1 - (1 / cl - np.sqrt(np.maximum(1 / cl ** 2 - 1, 0.0))))
            wc = hp / sr * np.pi
            ahp = np.where(np.cos(wc) < 1e-9, 0.0, (1 - np.sin(wc)) / np.cos(wc))
        x = _jfxr_filters(x, np.nan_to_num(alp), np.nan_to_num(ahp), lp_on, hp_on)
    if p["compression"] != 1:
        x = np.sign(x) * np.abs(x) ** p["compression"]
    return x


def _jfxr_decl():
    d = {"preset": ("pickup", "pickup|laser|explosion|powerup|hit|jump|blip|none (aliases coin, shoot, hurt, select): jfxr's seeded generator"),
         "seed": (0, "preset draw and mutation"), "mutate": (0, "rounds of jfxr's mutation after the preset"),
         "wave": (None, "|".join(JFXR_WAVES) + " (default: the preset's)"), "interpolate_noise": (None, "noise waves: linear between noise samples"),
         "level": (0.8, "peak level of the result"), "max_dur": (3.0, "s: longest sound, cut with a fade"),
         "soften": (1.0, "0 = raw .. 1 = top end rounded (12 dB/oct low-pass at 4 kHz)")}
    for k, v in JFXR.items():
        d[k] = (None, f"{_JHELP[k]}; default {v[0]:g} or the preset's")
    return d


@sfx("jfxr", "The jfxr engine (physical units: s, Hz, %, ms) with its seeded preset generators: pickup, laser, explosion, powerup, hit, jump, blip.",
     **_jfxr_decl())
def jfxr(sr=DEFAULT_SR, preset="pickup", seed=0, mutate=0, wave=None, interpolate_noise=None, level=0.8, max_dur=3.0, soften=1.0, **knobs):
    p = jfxr_params(preset, seed, mutate)
    if wave is not None:
        if wave not in JFXR_WAVES:
            raise ValueError(f"jfxr wave {wave!r}: one of {JFXR_WAVES}")
        p["wave"] = wave
    if interpolate_noise is not None:
        p["interpolate_noise"] = bool(interpolate_noise)
    for k, v in knobs.items():
        if k not in JFXR:
            raise ValueError(f"jfxr: unknown parameter {k!r}")
        if v is not None:
            _jset(p, k, float(v))
    x = jfxr_render(p, float(np.clip(max_dur, 0.01, 30.0)))
    dur = p["attack"] + p["sustain"] + p["decay"]
    return _finish(x, sr, level, soften, cut=dur > max_dur)


# ============================================================================ mixing effects
def _db(x):
    return 20.0 * np.log10(np.maximum(x, 1e-12))


def _coef(tau, sr):
    return 1.0 - math.exp(-1.0 / (max(tau, 1e-5) * sr))


def _env(x, sr, attack, release):
    return F.follow(np.ascontiguousarray(np.abs(to_mono(x)), dtype=np.float64), _coef(attack, sr), _coef(release, sr))


# per band, low to high: down threshold dB, down ratio, up threshold dB, up ratio, attack s, release s, output dB
OTT_BANDS = ((-33.8, 66.7, -40.8, 4.17, 0.0478, 0.282, 10.3), (-30.2, 66.7, -41.8, 4.17, 0.0224, 0.282, 5.7),
             (-35.5, 66.7, -40.8, 4.17, 0.0135, 0.132, 10.3))
OTT_SPLIT = (88.3, 2500.0)
OTT_MAX_UP = 30.0        # dB: most an upward stage lifts (keeps silence silent)


@effect("ott", "OTT: three bands (88 Hz, 2.5 kHz) each compressed downward above one threshold and upward below another (the loud get quieter, the quiet louder: dense, bright, 'in your face').",
        depth=(1.0, "wet amount 0..1 against the dry sound"), upward=(1.0, "upward stage amount 0..2"), downward=(1.0, "downward stage amount 0..2"),
        time=(1.0, "scales every attack and release"), out_db=(0.0, "dB after"))
def ott(x, sr=DEFAULT_SR, depth=1.0, upward=1.0, downward=1.0, time=1.0, out_db=0.0):
    x = np.asarray(x, float)
    wet = 0.0
    for b, (td, rd, tu, ru, at, rt, g) in zip(split_bands(x, OTT_SPLIT, sr), OTT_BANDS):
        lv = _db(_env(b, sr, at * time, rt * time))
        down = -np.maximum(lv - td, 0.0) * (1 - 1 / rd) * float(downward)
        up = np.minimum(np.maximum(tu - lv, 0.0) * (1 - 1 / ru) * float(upward), OTT_MAX_UP)
        gain = 10.0 ** ((down + up + g) / 20.0)
        wet = wet + b * (gain[:, None] if x.ndim == 2 else gain)
    return (x * (1 - depth) + wet * depth) * 10.0 ** (out_db / 20.0)


TS_SCALE = 6.0           # dB of detector difference that gives the full attack / sustain gain


@effect("transient_shaper", "Transient shaper: louder or softer attacks and tails, independent of level (fast against slow envelope).",
        attack=(6.0, "dB on the attacks (negative = softer)"), sustain=(0.0, "dB on the tails (negative = drier)"),
        attack_time=(0.02, "s: length of the attack the shaper sees"), release_time=(0.3, "s: length of the tail it sees"))
def transient_shaper(x, sr=DEFAULT_SR, attack=6.0, sustain=0.0, attack_time=0.02, release_time=0.3):
    x = np.asarray(x, float)
    a = _db(_env(x, sr, 0.0005, attack_time * 2.5)) - _db(_env(x, sr, attack_time, attack_time * 2.5))
    s = _db(_env(x, sr, 0.001, release_time)) - _db(_env(x, sr, 0.001, release_time / 15))
    gdb = attack * np.clip(a / TS_SCALE, 0, 1) + sustain * np.clip(s / TS_SCALE, 0, 1)
    g = 10.0 ** (gdb / 20.0)
    return x * (g[:, None] if x.ndim == 2 else g)


@effect("ms_eq", "Mid/side EQ: one filter on the mid (L+R) or the side (L-R) only, e.g. cut side lows, add side air.",
        channel=("side", "mid | side"), kind=("highpass", "peak | lowshelf | highshelf | highpass | lowpass"),
        freq=(150.0, "Hz"), gain=(0.0, "dB (peak, shelves)"), q=(0.707, "width / slope"))
def ms_eq(x, sr=DEFAULT_SR, channel="side", kind="highpass", freq=150.0, gain=0.0, q=0.707):
    if channel not in ("mid", "side"):
        raise ValueError(f"ms_eq channel {channel!r}: mid|side")
    x = np.asarray(x, float)
    eq = lambda s: F.biquad(s, kind, float(freq), sr, float(q), float(gain))        # noqa: E731
    if x.ndim == 1:
        return eq(x) if channel == "mid" else x
    m, s = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    m, s = (eq(m), s) if channel == "mid" else (m, eq(s))
    return np.stack([m + s, m - s], axis=1)


def _frame(sr):
    return 1 << int(round(math.log2(0.046 * sr)))


DR_DELAY = 0.05          # s after which the energy of a frame counts as late reverberation
DR_SMOOTH = 0.9          # recursive smoothing of the power spectrum, per frame (frames are about 11.6 ms apart)


@effect("dereverb", "De-reverb: the late reverberation of each frequency is predicted from the sound some 50 ms earlier decaying at `t60` and subtracted from the spectrum.",
        t60=(1.0, "s: decay time of the room to remove"), amount=(1.5, "0..3 how much of the predicted tail is removed (above 1 = over-subtraction)"),
        floor=(-25.0, "dB: deepest cut of a bin"))
def dereverb(x, sr=DEFAULT_SR, t60=1.0, amount=1.5, floor=-25.0):
    M = _frame(sr)
    R = M // 4
    nd = max(1, int(round(DR_DELAY * sr / R)))
    decay = math.exp(-2 * 3 * math.log(10) / max(t60, 0.05) * nd * R / sr)
    gmin = 10.0 ** (floor / 20.0)

    def one(s):
        X = stft(s, M)
        P = np.abs(X) ** 2
        Ps = lfilter([1 - DR_SMOOTH], [1, -DR_SMOOTH], P, axis=0)
        late = np.zeros_like(Ps)
        late[nd:] = decay * Ps[:-nd]
        g = np.sqrt(np.clip(1 - amount * late / (Ps + 1e-20), gmin ** 2, 1.0))
        return istft(X * g, len(s), M)
    return _per_channel(one, np.asarray(x, float))


DN_ALPHA = 0.98          # decision-directed weight of the previous frame's estimate
DN_MINSTAT = 0.10        # noise from the 10 % quietest frames of each bin when nothing is learned
_DN_BIAS = -math.log(1 - DN_MINSTAT)      # that quantile of an exponential power, as a fraction of its mean


@effect("denoise", "Spectral denoiser: noise spectrum learned from the start of the sound (or from its quietest moments), then a Wiener gain with a decision-directed SNR estimate (little musical noise).",
        learn=(0.0, "s at the start holding only the noise (0 = estimate it from the quietest frames of each frequency)"),
        reduction=(25.0, "dB: most a bin is turned down"), over=(1.0, "noise over-estimate factor (more = cleaner, duller)"))
def denoise(x, sr=DEFAULT_SR, learn=0.0, reduction=25.0, over=1.0):
    M = _frame(sr)
    R = M // 4
    gmin = 10.0 ** (-abs(reduction) / 20.0)

    def one(s):
        X = stft(s, M)
        P = np.abs(X) ** 2
        k = int((learn * sr + M) / R)
        lam = P[:k].mean(axis=0) if learn > 0 and k >= 2 else np.quantile(P, DN_MINSTAT, axis=0) / _DN_BIAS
        lam = np.maximum(over * lam, 1e-20)
        G = np.empty_like(P)
        prev = np.ones(P.shape[1])
        gam_prev = np.ones(P.shape[1])
        for f in range(P.shape[0]):
            gam = P[f] / lam
            xi = DN_ALPHA * prev ** 2 * gam_prev + (1 - DN_ALPHA) * np.maximum(gam - 1, 0)
            prev = np.maximum(xi / (1 + xi), gmin)
            gam_prev = gam
            G[f] = prev
        return istft(X * G, len(s), M)
    return _per_channel(one, np.asarray(x, float))
