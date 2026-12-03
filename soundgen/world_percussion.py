"""World, samba, marching and wooden percussion, registered into the drum REGISTRY, plus a `rudiment` layer
type that plays named snare rudiments (paradiddle, flam, drag, rolls...) on any drum.

Heads are a few membrane modes with a pitch drop and a shaped-noise slap, jingles are clouds of small
metal partials, wooden idiophones are a few fixed modes with a knock."""
from __future__ import annotations

import numpy as np

from . import filters as F
from . import osc as O
from .core import DEFAULT_SR, mix, samples
from .drums import REGISTRY, _dec, drum, render_drum
from .env import perc
from .more_drums import _bend_tone, _metal, _modes, _t, _vel
from .percussion import _hand_drum, _head, _slap
from .spec import SpecError, layer_type


def _fin(y, n, sr, vel, att=0.0005, drive=1.4, gain=0.85):
    """Soft-clip, fade in/out and scale by velocity."""
    return np.tanh(y * drive) * perc(n / sr, att, sr, curve=1.0) * gain * _vel(vel)


def _flat(y, sr, vel, drive, gain):
    """Soft-clip a train of events (no overall decay), with a short fade at both ends."""
    k = min(samples(0.004, sr), len(y) // 2)
    y = np.tanh(y * drive) * gain * _vel(vel)
    y[:k] *= np.linspace(0, 1, k)
    y[-k:] *= np.linspace(1, 0, k)
    return y


def _membrane(sr, vel, f0, modes, ring, slap=(1800, 1.0, 0.005, 0.5), bend=0.08, bend_tau=0.025, seed=1, drive=1.4, gain=0.85):
    """One struck head: modes [(ratio, amp, tau as a multiple of `ring`)], a pitch drop and a noise slap (centre, q, tau, gain)."""
    n = samples(ring * 3 + 0.06, sr)
    y = _head(n, sr, f0, [(r, a, ring * k) for r, a, k in modes], bend=bend, bend_tau=bend_tau, vel=vel)
    if slap:
        y += _slap(n, sr, slap[0], slap[1], slap[2], seed) * slap[3]
    return _fin(y, n, sr, vel, drive=drive, gain=gain)


def _jingles(n, sr, pairs, decay, seed, lo=3500.0, hi=9500.0):
    """`pairs` pairs of small discs: three bright inharmonic partials each, ringing for `decay` s."""
    return _metal(n, sr, np.random.default_rng(seed), lo, hi, max(int(pairs), 1) * 3, decay, corner=9000.0, tau_tilt=0.3)


def _add_at(y, x, at, sr):
    k = int(at * sr)
    if k < len(y):
        m = min(len(x), len(y) - k)
        y[k:k + m] += x[:m]


# India / Punjab -------------------------------------------------------------------------------------------------------

MRIDANGAM_SHELL = (487.0, 646.0, 1055.0, 1184.0, 1410.0)     # Hz, peaks of the wooden shell
HARM = [(1.0, 1.0, 1.0), (2.0, 0.7, 0.8), (3.0, 0.5, 0.6), (4.0, 0.3, 0.5), (5.0, 0.2, 0.4)]   # loaded head: near-harmonic modes


@drum("mridangam", "Mridangam (South Indian two-headed drum): `stroke` din (tonal loaded head, near-harmonic modes), thom (bass head, "
      "bends up), ta (dry slap on the tonal head) or dhin (both). The shell adds its own resonances near 0.5-1.4 kHz.",
      tune=(220, "Hz of the tonal head (tonic)"), stroke=("din", "din|thom|ta|dhin"))
def mridangam(sr=DEFAULT_SR, vel=1.0, tune=220, stroke="din"):
    if stroke not in ("din", "thom", "ta", "dhin"):
        raise ValueError("stroke: din|thom|ta|dhin")
    ring = {"din": 0.35, "thom": 0.3, "ta": 0.05, "dhin": 0.35}[stroke]
    n = samples(ring * 3 + 0.06, sr)
    y = np.zeros(n)
    if stroke in ("din", "ta", "dhin"):
        y += _head(n, sr, tune, [(r, a, ring * k) for r, a, k in HARM], bend=0.01, vel=vel)
    if stroke in ("thom", "dhin"):
        y += 1.2 * _head(n, sr, tune * 0.5, [(1.0, 1.0, ring), (1.5, 0.3, ring * 0.4), (2.0, 0.2, ring * 0.3)], bend=0.2, bend_tau=0.06, vel=vel)
    y += 0.12 * _modes(n, sr, 1.0, [(f, 1.0, 0.03) for f in MRIDANGAM_SHELL], phase_seed=401) * (0.5 + vel)
    y += _slap(n, sr, 2600 if stroke == "ta" else 1500, 1.2, 0.004, 402) * (0.9 if stroke == "ta" else 0.25)
    return _fin(y, n, sr, vel)


@drum("pakhawaj", "Pakhawaj (north Indian barrel drum): `stroke` tin (right head, harmonic ring), ge (bass head with dough, bends up) "
      "or dha (both); deeper and rounder than mridangam.", tune=(160, "Hz of the right head"), stroke=("dha", "dha|tin|ge"))
def pakhawaj(sr=DEFAULT_SR, vel=1.0, tune=160, stroke="dha"):
    if stroke not in ("dha", "tin", "ge"):
        raise ValueError("stroke: dha|tin|ge")
    n = samples(1.0, sr)
    y = np.zeros(n)
    if stroke in ("dha", "tin"):
        y += _head(n, sr, tune, [(r, a, 0.3 * k) for r, a, k in HARM], bend=0.01, vel=vel)
    if stroke in ("dha", "ge"):
        y += 1.3 * _head(n, sr, tune * 0.4, [(1.0, 1.0, 0.45), (1.6, 0.3, 0.15)], bend=0.25, bend_tau=0.1, vel=vel)
    y += _slap(n, sr, 1200, 1.0, 0.006, 403) * 0.3
    return _fin(y, n, sr, vel)


@drum("ghatam", "Ghatam (South Indian clay pot): `stroke` tha (finger on the shell, inharmonic ring) or gumki (palm on the mouth: "
      "Helmholtz bloop whose pitch dips).", tune=(260, "Hz of the mouth (Helmholtz) resonance"), stroke=("tha", "tha|gumki"))
def ghatam(sr=DEFAULT_SR, vel=1.0, tune=260, stroke="tha"):
    n = samples(0.6, sr)
    t = _t(n, sr)
    if stroke == "gumki":
        f = tune * (1 - 0.18 * np.exp(-t / 0.05))
        y = _bend_tone(n, sr, f, [(1.0, 1.0, 0.18), (2.0, 0.1, 0.06)])
        y += _slap(n, sr, 900, 1.0, 0.006, 404) * 0.2
    else:
        y = _modes(n, sr, tune * 3.1, [(1.0, 1.0, 0.09), (2.31, 0.5, 0.05), (4.1, 0.25, 0.03)], phase_seed=405)
        y += 0.3 * _modes(n, sr, tune, [(1.0, 1.0, 0.12)], phase_seed=406)
        y += _slap(n, sr, 2400, 1.0, 0.003, 407) * 0.4
    return _fin(y, n, sr, vel)


@drum("kanjira", "Kanjira (small South Indian frame drum, lizard-skin head, one pair of jingles): `bend` presses the head and raises the pitch "
      "after the hit; `stroke` open or slap.", tune=(420, "Hz"), bend=(0.0, "semitones the pitch rises while pressed"),
      stroke=("open", "open|slap"))
def kanjira(sr=DEFAULT_SR, vel=1.0, tune=420, bend=0.0, stroke="open"):
    n = samples(0.5, sr)
    t = _t(n, sr)
    f = tune * 2 ** (bend * (1 - np.exp(-t / 0.08)) / 12)
    ring = 0.05 if stroke == "slap" else 0.16
    y = _bend_tone(n, sr, f, [(1.0, 1.0, ring), (1.59, 0.4, ring * 0.5), (2.14, 0.2, ring * 0.35)])
    y += _slap(n, sr, 2500, 1.0, 0.004, 408) * (0.8 if stroke == "slap" else 0.3)
    y += 0.35 * _jingles(n, sr, 1, 0.18, 409) * _dec(n, 0.2, sr)
    return _fin(y, n, sr, vel)


@drum("dholak", "Dholak (two-headed barrel drum of north India): `stroke` ge (bass head, `bend` presses it up), na (treble head ring) or "
      "tin (treble head slap).", tune=(190, "Hz of the treble head"), bend=(4.0, "semitones the bass head rises when pressed"),
      stroke=("ge", "ge|na|tin"))
def dholak(sr=DEFAULT_SR, vel=1.0, tune=190, bend=4.0, stroke="ge"):
    n = samples(0.8, sr)
    t = _t(n, sr)
    if stroke == "ge":
        f = tune * 0.45 * 2 ** (bend * (1 - np.exp(-t / 0.12)) / 12)
        y = _bend_tone(n, sr, f, [(1.0, 1.0, 0.3), (1.6, 0.25, 0.1)]) + _slap(n, sr, 500, 0.8, 0.008, 410) * 0.3
    elif stroke == "na":
        y = _head(n, sr, tune, [(1.0, 1.0, 0.25), (2.0, 0.5, 0.15), (3.0, 0.25, 0.1)], bend=0.01, vel=vel) + _slap(n, sr, 2000, 1.2, 0.003, 411) * 0.3
    else:
        y = _head(n, sr, tune * 1.1, [(1.0, 0.7, 0.05)], bend=0.04, vel=vel) + _slap(n, sr, 2200, 1.0, 0.012, 412) * 1.0
    return _fin(y, n, sr, vel)


@drum("dhol", "Dhol (big double-headed bhangra drum): `stroke` dagga (thick stick on the bass head), tilli (thin cane on the high head, a "
      "bright crack) or both.", tune=(85, "Hz of the bass head"), stroke=("both", "both|dagga|tilli"))
def dhol(sr=DEFAULT_SR, vel=1.0, tune=85, stroke="both"):
    n = samples(0.7, sr)
    y = np.zeros(n)
    if stroke in ("both", "dagga"):
        y += _head(n, sr, tune, [(1.0, 1.0, 0.3), (1.59, 0.3, 0.12), (2.14, 0.15, 0.08)], bend=0.15, bend_tau=0.04, vel=vel)
        y += _slap(n, sr, 500, 0.8, 0.01, 413) * 0.35
    if stroke in ("both", "tilli"):
        y += _head(n, sr, tune * 3.4, [(1.0, 0.5, 0.06), (1.59, 0.25, 0.04)], bend=0.03, vel=vel)
        y += _slap(n, sr, 3000, 1.0, 0.004, 414) * 0.8
    return _fin(y, n, sr, vel, drive=1.5)


# Brazil -----------------------------------------------------------------------------------------------------------------

@drum("pandeiro", "Pandeiro (Brazilian tambourine, about 25 cm head, `pairs` jingle pairs): `stroke` open (head tone plus jingles), slap "
      "(sharp crack), thumb (low bump) or jingles (shake only).", tune=(300, "Hz of the head"), pairs=(5, "jingle pairs"),
      stroke=("open", "open|slap|thumb|jingles"))
def pandeiro(sr=DEFAULT_SR, vel=1.0, tune=300, pairs=5, stroke="open"):
    if stroke not in ("open", "slap", "thumb", "jingles"):
        raise ValueError("stroke: open|slap|thumb|jingles")
    n = samples(0.4, sr)
    y = np.zeros(n)
    jg = {"open": 0.5, "slap": 0.6, "thumb": 0.25, "jingles": 1.0}[stroke]
    if stroke == "open":
        y += _head(n, sr, tune, [(1.0, 1.0, 0.1), (1.59, 0.3, 0.05), (2.14, 0.15, 0.03)], bend=0.05, vel=vel)
    elif stroke == "slap":
        y += _head(n, sr, tune * 1.3, [(1.0, 0.5, 0.03)], bend=0.04, vel=vel) + _slap(n, sr, 2800, 1.0, 0.004, 415) * 1.0
    elif stroke == "thumb":
        y += _head(n, sr, tune * 0.55, [(1.0, 1.0, 0.12), (1.59, 0.2, 0.05)], bend=0.12, bend_tau=0.03, vel=vel)
    y += jg * 0.2 * (pairs / 5) ** 0.5 * _jingles(n, sr, pairs, 0.2, 416) * _dec(n, 0.25 if stroke == "jingles" else 0.12, sr)
    return _fin(y, n, sr, vel, att=0.0004)


@drum("repinique", "Repinique (samba lead drum, metal shell, played with a stick and a hand): `stroke` head (open tone) or rim "
      "(stick on the rim, a dry click).", tune=(330, "Hz"), stroke=("head", "head|rim"))
def repinique(sr=DEFAULT_SR, vel=1.0, tune=330, stroke="head"):
    if stroke == "rim":
        n = samples(0.1, sr)
        y = _modes(n, sr, 1500, [(1.0, 1.0, 0.012), (2.3, 0.4, 0.006)], phase_seed=417) + _slap(n, sr, 2400, 1.5, 0.003, 418) * 0.6
        return _fin(y, n, sr, vel, drive=1.2, gain=0.8)
    return _membrane(sr, vel, tune, [(1.0, 1.0, 1.0), (1.59, 0.35, 0.5), (2.14, 0.2, 0.3)], 0.13, slap=(2800, 1.0, 0.004, 0.6), bend=0.06, seed=419)


@drum("caixa", "Caixa (samba snare drum): a tight head with bright wires, short and dry.", tune=(260, "Hz of the head"),
      wires=(0.8, "0..1 snare-wire level"))
def caixa(sr=DEFAULT_SR, vel=1.0, tune=260, wires=0.8):
    return _snare(sr, vel, tune, wires, 5000, 0.07, 420)


@drum("tamborim", "Tamborim (small high samba drum, struck with a stick): a dry, bright 'tick'.", tune=(900, "Hz"))
def tamborim(sr=DEFAULT_SR, vel=1.0, tune=900):
    return _membrane(sr, vel, tune, [(1.0, 1.0, 1.0), (1.59, 0.4, 0.6)], 0.045, slap=(3500, 1.0, 0.003, 0.6), bend=0.04, seed=421)


@drum("atabaque", "Atabaque (tall conical hand drum of capoeira and candomble): open tone or `slap`.", tune=(120, "Hz"),
      slap=(0.0, "0 = open .. 1 = slap"))
def atabaque(sr=DEFAULT_SR, vel=1.0, tune=120, slap=0.0):
    return _hand_drum(sr, vel, tune, slap, 0.3, 422)


@drum("timbal_brasileiro", "Timbal (Brazilian, tall hand drum of Bahian percussion bands, played with the hands and a stick): "
      "deep open tone or `slap`.", tune=(160, "Hz"), slap=(0.0, "0 = open .. 1 = slap"))
def timbal_brasileiro(sr=DEFAULT_SR, vel=1.0, tune=160, slap=0.0):
    return _hand_drum(sr, vel, tune, slap, 0.22, 423)


# Western kit and marching -----------------------------------------------------------------------------------------------

_TOM = [(1.0, 1.0, 1.0), (1.59, 0.35, 0.4), (2.14, 0.2, 0.25)]


def _snare(sr, vel, f0, wires, wire_hz, ring, seed, gain=0.85):
    n = samples(ring * 4 + 0.08, sr)
    y = _head(n, sr, f0, [(1.0, 1.0, ring * 0.7), (1.59, 0.4, ring * 0.4), (2.14, 0.25, ring * 0.25)], bend=0.08, vel=vel)
    y += float(np.clip(wires, 0, 1)) * 6 * F.bandpass(O.white(n, seed=seed + 2), wire_hz, sr, 0.6) * _dec(n, ring * 1.4, sr)
    y += _slap(n, sr, 3000, 1.0, 0.004, seed + 3) * 0.4
    return _fin(y, n, sr, vel, gain=gain)


def _tom(sr, vel, size, ring, seed):
    f0 = 1900.0 / max(float(size), 4.0)
    return _membrane(sr, vel, f0, _TOM, ring, slap=(1500, 0.9, 0.006, 0.4), bend=0.1, bend_tau=0.03, seed=seed)


@drum("rack_tom", "Rack tom: mounted tom, `size` (shell diameter) sets the pitch (12 in about 160 Hz, lower for larger).",
      size=(12.0, "inches"), decay=(0.25, "s ring"))
def rack_tom(sr=DEFAULT_SR, vel=1.0, size=12.0, decay=0.25):
    return _tom(sr, vel, size, decay, 430)


@drum("floor_tom", "Floor tom: big tom on legs, `size` (shell diameter) sets the pitch (16 in about 120 Hz), longer ring.",
      size=(16.0, "inches"), decay=(0.4, "s ring"))
def floor_tom(sr=DEFAULT_SR, vel=1.0, size=16.0, decay=0.4):
    return _tom(sr, vel, size, decay, 431)


@drum("piccolo_snare", "Piccolo snare: shallow, high-tuned snare with a sharp, short crack.", tune=(420, "Hz of the head"),
      wires=(0.8, "0..1 snare-wire level"))
def piccolo_snare(sr=DEFAULT_SR, vel=1.0, tune=420, wires=0.8):
    return _snare(sr, vel, tune, wires, 5500, 0.06, 432)


@drum("brush_snare", "Jazz brush on a snare: `stroke` tap (soft hit) or swish (a circular sweep that rustles at `rate` turns per second).",
      stroke=("swish", "swish|tap"), dur=(0.5, "s of the swish"), rate=(4.0, "turns per second of the swish"))
def brush_snare(sr=DEFAULT_SR, vel=1.0, stroke="swish", dur=0.5, rate=4.0):
    if stroke == "tap":
        n = samples(0.2, sr)
        y = F.bandpass(O.pink(n, seed=433), 2500, sr, 0.6) * _dec(n, 0.045, sr) * 2.0 + O.sine(200, n, sr) * _dec(n, 0.03, sr) * 0.3
        return _fin(y, n, sr, vel, drive=1.0, gain=0.7)
    n = samples(dur + 0.05, sr)
    t = _t(n, sr)
    y = F.bandpass(O.pink(n, seed=434), 3000, sr, 0.5) * (0.6 + 0.4 * np.sin(2 * np.pi * rate * t)) * 2.0
    return _fin(y, n, sr, vel, att=0.05, drive=1.0, gain=0.5)


@drum("rimclick", "Rim click / cross-stick: stick laid across the head and rim, a dry wooden 'tock' (ballads, bossa nova, folk).",
      tune=(1250, "Hz of the click"))
def rimclick(sr=DEFAULT_SR, vel=1.0, tune=1250):
    n = samples(0.15, sr)
    y = _modes(n, sr, tune, [(1.0, 1.0, 0.012), (2.2, 0.5, 0.007), (3.6, 0.2, 0.004)], phase_seed=435)
    y += _head(n, sr, 190, [(1.0, 0.4, 0.04)], bend=0.1, vel=vel) + _slap(n, sr, 2200, 1.5, 0.003, 436) * 0.4
    return _fin(y, n, sr, vel, drive=1.2, gain=0.8)


@drum("jazz_kick", "Jazz bass drum: small (18 in), open and resonant, a round 'boom' with a soft beater.", tune=(75, "Hz"),
      decay=(0.4, "s ring"))
def jazz_kick(sr=DEFAULT_SR, vel=1.0, tune=75, decay=0.4):
    return _membrane(sr, vel, tune, [(1.0, 1.0, 1.0), (1.59, 0.2, 0.3), (2.14, 0.1, 0.2)], decay, slap=(450, 0.8, 0.006, 0.3),
                     bend=0.2, bend_tau=0.03, seed=437, gain=0.9)


@drum("marching_snare", "Marching snare: kevlar head cranked to high tension, very bright and cutting, short ring.",
      tune=(520, "Hz of the head"), wires=(1.0, "0..1 snare-wire level"))
def marching_snare(sr=DEFAULT_SR, vel=1.0, tune=520, wires=1.0):
    return _snare(sr, vel, tune, wires, 6500, 0.05, 438)


@drum("tenor_drums", "Marching tenor drums (quads): `drum` 1 (highest) to 4 (lowest), each a minor third apart.",
      tune=(230, "Hz of drum 1"), drum=(1, "1 high .. 4 low"))
def tenor_drums(sr=DEFAULT_SR, vel=1.0, tune=230, drum=1):
    f0 = tune * 0.84 ** (int(np.clip(drum, 1, 4)) - 1)
    return _membrane(sr, vel, f0, _TOM, 0.12, slap=(3000, 1.0, 0.004, 0.5), bend=0.07, seed=439)


@drum("marching_bass", "Marching bass drum (one of a pitched set): `size` (shell diameter) sets the pitch, short and tight.",
      size=(26.0, "inches (18 .. 36)"), decay=(0.22, "s ring"))
def marching_bass(sr=DEFAULT_SR, vel=1.0, size=26.0, decay=0.22):
    f0 = 1600.0 / max(float(size), 10.0)
    return _membrane(sr, vel, f0, [(1.0, 1.0, 1.0), (1.59, 0.2, 0.4)], decay, slap=(900, 0.8, 0.005, 0.3), bend=0.15, bend_tau=0.03, seed=440, gain=0.9)


# Rudiments ------------------------------------------------------------------------------------------------------------

FLAM_GAP, DRAG_GAP = 0.030, 0.020      # s between a grace note and its main stroke (drag graces are DRAG_GAP apart)
GRACE_VEL = 0.35
# name -> (stroke list of (position in 16ths, accent 0|1, graces before it), length in 16ths); positions of a roll use `roll`
_RUD = {
    "single_stroke_roll": ([(i, int(i % 4 == 0), 0) for i in range(16)], 16),
    "double_stroke_roll": ([(i, int(i % 4 == 0), 0) for i in range(16)], 16),
    "paradiddle": ([(i, int(i in (0, 4)), 0) for i in range(8)], 8),
    "flam": ([(0, 1, 1)], 4),
    "flam_tap": ([(0, 1, 1), (1, 0, 0), (2, 1, 1), (3, 0, 0)], 4),
    "drag": ([(0, 1, 2)], 4),
    "five_stroke_roll": ([(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 1, 0)], 8),
    "seven_stroke_roll": ([(0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0), (4, 0, 0), (5, 0, 0), (6, 1, 0)], 8),
    "nine_stroke_roll": ([(i, int(i == 8), 0) for i in range(9)], 12),
    "buzz_roll": ([], 4),
}
RUDIMENTS = tuple(_RUD)


def rudiment_events(name, bpm=120.0, reps=1, accent=1.0, buzz_rate=40.0):
    """Strokes of a named rudiment as [(time s, velocity)], graces included, at 16th-note spacing of `bpm`; the first sounding stroke is at 0."""
    if name not in _RUD:
        raise SpecError(f"unknown rudiment {name!r}; use one of {', '.join(RUDIMENTS)}")
    strokes, length = _RUD[name]
    step = 60.0 / float(bpm) / 4
    ev = []
    for r in range(max(int(reps), 1)):
        base = r * length * step
        if name == "buzz_roll":
            ev += [(base + k / buzz_rate, 0.5 + 0.5 * (k == 0)) for k in range(int(length * step * buzz_rate))]
            continue
        for pos, acc, g in strokes:
            t0 = base + pos * step
            gap = FLAM_GAP if name != "drag" else DRAG_GAP
            ev += [(t0 - gap * (g - j), GRACE_VEL) for j in range(g)]
            ev.append((t0, (1.0 * accent if acc else 0.6)))
    ev.sort()
    t_min = ev[0][0]
    return [(t - t_min, float(np.clip(v, 0.0, 1.0))) for t, v in ev]


@layer_type("rudiment", "A named snare rudiment (single/double stroke roll, paradiddle, flam, flam_tap, drag, 5/7/9-stroke roll, buzz_roll) "
            "played on any drum: name, kind (drum), params, bpm (default 120), reps, accent.")
def render_rudiment(layer, sr, q):
    kind = layer.get("kind", "marching_snare")
    if kind not in REGISTRY:
        raise SpecError(f"unknown drum {kind!r}")
    params = dict(layer.get("params") or {})
    vel = float(layer.get("vel", 1.0))
    ev = rudiment_events(layer.get("name", "paradiddle"), float(layer.get("bpm", 120.0)), layer.get("reps", 1), float(layer.get("accent", 1.0)))
    cache, parts = {}, []
    for t, v in ev:
        key = round(v, 2)
        if key not in cache:
            cache[key] = render_drum(kind, sr, min(1.0, vel * key), **params)
        parts.append((cache[key], t))
    return mix(parts, sr)


# Wooden and scraped idiophones ----------------------------------------------------------------------------------------

@drum("temple_block", "Temple block (Chinese hollow wooden block): `block` 1 (smallest, about 800 Hz) to 5 (largest, about 200 Hz) of the "
      "set, a hollow 'tok'.", block=(1.0, "1 .. 5"), decay=(0.12, "s"))
def temple_block(sr=DEFAULT_SR, vel=1.0, block=1.0, decay=0.12):
    f0 = 800.0 * 0.7071 ** (float(np.clip(block, 1, 5)) - 1)
    n = samples(decay * 3 + 0.04, sr)
    y = _modes(n, sr, f0, [(1.0, 1.0, decay), (2.4, 0.25, decay * 0.4), (4.1, 0.08, decay * 0.2)], phase_seed=441)
    y += _slap(n, sr, min(f0 * 3, 3000), 1.0, 0.003, 442) * 0.25
    return _fin(y, n, sr, vel, gain=0.8)


@drum("mokugyo", "Mokugyo (wooden fish, a hollow carved block of Buddhist chant and Brazilian percussion): a round, soft 'pok'.",
      tune=(480, "Hz"), decay=(0.15, "s"))
def mokugyo(sr=DEFAULT_SR, vel=1.0, tune=480, decay=0.15):
    n = samples(decay * 3 + 0.04, sr)
    t = _t(n, sr)
    y = _bend_tone(n, sr, tune * (1 + 0.04 * np.exp(-t / 0.01)), [(1.0, 1.0, decay), (2.0, 0.15, decay * 0.3), (3.3, 0.06, decay * 0.15)])
    y += _slap(n, sr, 1800, 1.0, 0.003, 443) * 0.2
    return _fin(y, n, sr, vel, gain=0.8)


@drum("teponaztli", "Teponaztli (Aztec slit drum): two wooden tongues, so two pitches `interval` apart, over a low cavity (Helmholtz) hum; "
      "`tongue` picks which one is struck.", tune=(300, "Hz of the lower tongue"), interval=(3.0, "semitones between the tongues"),
      tongue=("both", "low|high|both"), decay=(0.5, "s"))
def teponaztli(sr=DEFAULT_SR, vel=1.0, tune=300, interval=3.0, tongue="both", decay=0.5):
    n = samples(decay * 2.5 + 0.05, sr)
    y = np.zeros(n)
    for i, f in enumerate((tune, tune * 2 ** (interval / 12))):
        if tongue in ("both", ("low", "high")[i]):
            y += _modes(n, sr, f, [(1.0, 1.0, decay), (2.75, 0.2, decay * 0.3), (5.1, 0.06, decay * 0.1)], phase_seed=444 + i)
    y += 0.25 * _modes(n, sr, tune * 0.5, [(1.0, 1.0, decay * 1.2)], phase_seed=446)
    y += _slap(n, sr, 1500, 1.0, 0.004, 447) * 0.2
    return _fin(y, n, sr, vel, gain=0.8)


@drum("tuned_wood_block", "Tuned wood block: a hardwood block whose `size` (length) sets the pitch, a dry, pitched 'tok' (shorter = higher).",
      size=(10.0, "cm length (4 .. 30)"), decay=(0.06, "s"))
def tuned_wood_block(sr=DEFAULT_SR, vel=1.0, size=10.0, decay=0.06):
    f0 = 1200.0 * 10.0 / float(np.clip(size, 4.0, 30.0))
    n = samples(decay * 3 + 0.03, sr)
    y = _modes(n, sr, f0, [(1.0, 1.0, decay), (2.76, 0.3, decay * 0.4), (5.4, 0.1, decay * 0.2)], phase_seed=448)
    y += _slap(n, sr, min(f0 * 2.5, 4000), 1.0, 0.002, 449) * 0.3
    return _fin(y, n, sr, vel, gain=0.8)


def _scrape(sr, vel, dur, speed, pitch_mm, ring_hz, ring_tau, seed, ridge_vary=0.15):
    """A scraper dragged over ridges `pitch_mm` apart at `speed` m/s: one small ringing tick per ridge, with timing jitter."""
    n = samples(dur + 0.03, sr)
    rng = np.random.default_rng(seed)
    gap = pitch_mm * 1e-3 / max(speed, 1e-3)
    ts = np.arange(0.0, dur, gap)
    ts = ts + rng.normal(0, gap * 0.05, len(ts))
    tick = _modes(samples(ring_tau * 6, sr), sr, ring_hz, [(1.0, 1.0, ring_tau), (1.8, 0.4, ring_tau * 0.6)], phase_seed=seed)
    y = np.zeros(n)
    for t in ts:
        _add_at(y, tick * (1 + ridge_vary * rng.standard_normal()), max(t, 0.0), sr)
    y = F.highpass(y, 600, sr)
    return _flat(y, sr, vel, 1.0, 0.5)


@drum("washboard", "Washboard: a metal-ribbed scrubbing board, `stroke` scrape (a ratchet-like rasp, thimbles dragged over the ridges) or "
      "thimble (one tap on the tin).", stroke=("scrape", "scrape|thimble"), dur=(0.3, "s of the scrape"), speed=(0.45, "m/s of the scraper"))
def washboard(sr=DEFAULT_SR, vel=1.0, stroke="scrape", dur=0.3, speed=0.45):
    if stroke == "thimble":
        n = samples(0.15, sr)
        y = _modes(n, sr, 2400, [(1.0, 1.0, 0.02), (1.7, 0.5, 0.012), (2.6, 0.3, 0.008)], phase_seed=450) + _slap(n, sr, 3500, 1.0, 0.002, 451) * 0.4
        return _fin(y, n, sr, vel, drive=1.2, gain=0.8)
    return _scrape(sr, vel, dur, speed, 3.0, 2800, 0.003, 452)


@drum("frottoir", "Frottoir (zydeco rubboard): a corrugated steel vest scraped with bottle openers, a dense, bright, metallic rasp.",
      dur=(0.3, "s of the scrape"), speed=(0.6, "m/s of the scraper"))
def frottoir(sr=DEFAULT_SR, vel=1.0, dur=0.3, speed=0.6):
    return _scrape(sr, vel, dur, speed, 2.0, 3500, 0.0035, 453)


def _clacks(sr, vel, count, rate, f0, tau, seed, gain):
    """`count` quick clacks at `rate` per second, each a short modal knock with a little level and timing variation."""
    rng = np.random.default_rng(seed)
    one = _modes(samples(tau * 6, sr), sr, f0, [(1.0, 1.0, tau), (2.3, 0.5, tau * 0.6), (3.9, 0.25, tau * 0.4)], phase_seed=seed)
    n = samples((count - 1) / rate + tau * 8 + 0.03, sr)
    y = np.zeros(n)
    for k in range(int(count)):
        _add_at(y, one * rng.uniform(0.7, 1.0), k / rate + abs(rng.normal(0, 0.1 / rate)), sr)
    y += _slap(n, sr, f0 * 2, 1.0, 0.002, seed + 1) * 0.1 * (np.abs(y) > 0.01)
    return _flat(y, sr, vel, 1.2, gain)


@drum("spoons", "Spoons: two metal spoons rattled against the knee and hand, a quick bright rattle of `count` clacks (folk, jug bands).",
      count=(5, "clacks"), rate=(14.0, "clacks per second"))
def spoons(sr=DEFAULT_SR, vel=1.0, count=5, rate=14.0):
    return _clacks(sr, vel, max(int(count), 1), rate, 2600, 0.006, 454, 0.7)


@drum("bones", "Bones: a pair of rib bones clacked in one hand, a dry woody rattle of `count` clacks (minstrel, Irish, Appalachian).",
      count=(5, "clacks"), rate=(16.0, "clacks per second"))
def bones(sr=DEFAULT_SR, vel=1.0, count=5, rate=16.0):
    return _clacks(sr, vel, max(int(count), 1), rate, 1300, 0.008, 456, 0.7)


@drum("cajun_triangle", "Cajun triangle: a large triangle played with a steady 'open' ring and `damped` strokes (Cajun, zydeco, country).",
      stroke=("open", "open|damped"), tune=(1500, "Hz scale (the large cajun triangle is lower than an orchestral one)"))
def cajun_triangle(sr=DEFAULT_SR, vel=1.0, stroke="open", tune=1500):
    return REGISTRY["triangle"]["fn"](sr, vel, open=0.0 if stroke == "damped" else 1.0, tune=tune, dur=1.5)
