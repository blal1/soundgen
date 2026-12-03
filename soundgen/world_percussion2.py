"""World percussion, second lot: two-headed Cuban, Indonesian, Japanese and Korean drums, goblet and frame drums
with their stroke techniques, ocean and spring drums, lamellophones, tuned bars and bamboo, kettle gongs, cowbells and
animal bells, clashed and riveted cymbals, a hi-hat foot splash and tap / flamenco shoes.

Heads are `physics.MembraneDrum` strikes (two heads = two strikes), metal and wood bodies are modal banks struck by a
contact pulse (`friction._struck`), loose parts (snare strings, rivets, bottle caps) chatter while the motion under them
exceeds their gap, and the spring drum rings the modes of a helical spring taken from its dispersion curve."""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import lfilter

from . import filters as F
from .core import DEFAULT_SR, resample, samples
from .drums import drum
from .fdstring import MALLET_HERTZ, _TUNING, bar_t60, hertz_contact_time, spring_dispersion, spring_wire_length
from .friction import _edges, _ring, _struck
from .instruments import _bar_tube, _modes as _partials, _off, instrument
from .more_drums import _modes, _vel
from .percussion import CONGA_RATIOS, _slap
from .physics import MATERIALS, CymbalPlate, MembraneDrum
from .sfx import sfx
from .world_percussion import _jingles

C_AIR = 343.0
BESSEL = (1.0, 1.594, 2.136, 2.296, 2.653, 2.918)          # circular membrane, the low modes


def _choice(v, opts, what):
    if v not in opts:
        raise ValueError(f"{what}: {'|'.join(opts)}")
    return v


def _out(y, sr, vel, gain=0.85, t_out=0.01):
    """DC-free, raised-cosine ends, peak set to gain x velocity."""
    y = _edges(np.asarray(y, float).copy(), sr, 0.0005, t_out)
    return y * (gain * _vel(vel) / (np.max(np.abs(y)) + 1e-12))


def _place(y, x, t, sr, g=1.0):
    k = int(round(t * sr))
    if 0 <= k < len(y):
        m = min(len(x), len(y) - k)
        y[k:k + m] += g * x[:m]


def _env(y, sr, ms=8.0):
    """Smoothed amplitude envelope (one-pole RMS), normalised to its peak."""
    a = math.exp(-1.0 / (ms * 1e-3 * sr))
    e = np.sqrt(np.maximum(lfilter([1.0 - a], [1.0, -a], y * y), 0.0))
    return e / (e.max() + 1e-30)


def _skin(sr, vel, f0, r, stroke="tone", pos=0.4, t60=0.5, dur=0.0, air=0.3, seed=0, ratios=(), bend=0.06, shell="wood"):
    """One stroke on one head of radius r m (circular membrane, strike position 0 centre .. 1 edge), its first mode
    ringing `t60` s; rendered for `dur` s (0 = 1.2 t60)."""
    damping = 6.9078 / max(float(t60), 0.02) * (max(float(r), 0.04) / 0.16) / 2.0
    d = float(dur) if dur > 0 else float(np.clip(1.2 * t60 + 0.05, 0.12, 5.0))
    return MembraneDrum(float(f0), float(r), damping=damping, air_coupling=air, ratios=tuple(ratios), bend=bend,
                        shell=shell).strike(d, velocity=float(np.clip(vel, 0.05, 1.0)), position=pos, stroke=stroke, sr=sr, seed=seed)


def _press(y, sr, semis, tau=0.06):
    """The player presses the head after the stroke: the pitch rises by `semis` with time constant `tau`."""
    t = np.arange(len(y)) / sr
    r = 2.0 ** (semis * (1.0 - np.exp(-t / tau)) / 12.0)
    return np.interp(np.concatenate(([0.0], np.cumsum(r[:-1]))), np.arange(len(y)), y, right=0.0)


def _chatter(y, sr, gap, rate, seed, ticks, t60=0.004, cut=None):
    """A loose part resting on the surface y (snare string, rivet, bottle cap): it is thrown off and lands again,
    at up to `rate` impacts per second, while the envelope of y is above `gap` (0..1 of its peak); the impact rate
    grows as the square root of the excess. Each impact rings the part's own `ticks` modes. Returns (signal, impact times)."""
    e = _env(y, sr)
    drive = np.sqrt(np.clip((e - gap) / max(1.0 - gap, 1e-6), 0.0, 1.0))
    rng = np.random.default_rng(seed)
    hit = rng.random(len(y)) < rate * drive / sr
    x = np.where(hit, e * rng.uniform(0.5, 1.0, len(y)), 0.0)
    f = np.asarray(ticks, float)
    b = _ring(x, f, np.full(len(f), t60), np.ones(len(f)), float(sr))
    if cut:
        b = F.lowpass(b, min(cut, 0.45 * sr), sr)
    return b, np.nonzero(hit)[0] / sr


def _roll(stroke, count, rate, sr, seed=0):
    """`count` alternating finger strokes at `rate` per second, each `stroke(i, vel)`, slightly uneven."""
    rng = np.random.default_rng(seed)
    parts = [(stroke(i, 0.55 + 0.25 * (i % 2) + 0.1 * rng.random()), i / rate + rng.normal(0.0, 0.06 / rate) * (i > 0)) for i in range(count)]
    y = np.zeros(samples(max(t for _, t in parts), sr) + max(len(p) for p, _ in parts))
    for p, t in parts:
        _place(y, p, max(t, 0.0), sr)
    return y


# Cuba ---------------------------------------------------------------------------------------------------------------

BATA = {"iya": (110.0, 0.135, 300.0, 0.075), "itotele": (160.0, 0.115, 400.0, 0.065), "okonkolo": (220.0, 0.095, 520.0, 0.06)}
_HAND = {"open": ("tone", 0.45, 0.55), "slap": ("slap", 0.85, 0.3), "muff": ("tone", 0.25, 0.1), "bass": ("bass", 0.05, 0.45),
         "tap": ("tone", 0.3, 0.25)}           # stroke: (contact, strike position, T60 s of the first mode)


@drum("bata", "Bata (Yoruba / Cuban hourglass drums, a set of three): `kind` iya (mother, largest), itotele (middle) or "
      "okonkolo (smallest); `head` enu (big head: open tone, slap or muffled) or chacha (small head: a dry high crack) or "
      "both at once; the head not struck answers faintly through the body.",
      kind=("iya", "iya|itotele|okonkolo"), head=("enu", "enu|chacha|both"), stroke=("open", "open|slap|muff (enu)"))
def bata(sr=DEFAULT_SR, vel=1.0, kind="iya", head="enu", stroke="open"):
    fe, re_, fc, rc = BATA[_choice(kind, tuple(BATA), "kind")]
    _choice(head, ("enu", "chacha", "both"), "head")
    st, pos, t60 = _HAND[_choice(stroke, ("open", "slap", "muff"), "stroke")]
    enu, cha = head != "chacha", head != "enu"
    y = _skin(sr, vel if enu else 0.15 * vel, fe, re_, st if enu else "tone", pos, t60 if enu else 0.4, 0.8, 0.35, 501) * (1.0 if enu else 0.05)
    y = y + _skin(sr, vel if cha else 0.15 * vel, fc, rc, st if cha else "tone", pos, 0.6 * t60 if cha else 0.25, 0.8, 0.2, 502) * (0.9 if cha else 0.05)
    return _out(y, sr, vel)


TUMBADORA = {"requinto": (360.0, 0.135), "quinto": (300.0, 0.14), "conga": (220.0, 0.149), "tumba": (150.0, 0.159),
             "supertumba": (120.0, 0.178)}


@drum("tumbadora", "Conga family by size: `kind` requinto, quinto (lead), conga, tumba or supertumba (head diameter sets the "
      "pitch); `stroke` open tone, slap, muff (closed, palm left on the head), bass (palm in the centre) or tap (heel / "
      "toe of the hand, soft).", kind=("conga", "requinto|quinto|conga|tumba|supertumba"),
      stroke=("open", "open|slap|muff|bass|tap"))
def tumbadora(sr=DEFAULT_SR, vel=1.0, kind="conga", stroke="open"):
    f, r = TUMBADORA[_choice(kind, tuple(TUMBADORA), "kind")]
    st, pos, t60 = _HAND[_choice(stroke, tuple(_HAND), "stroke")]
    v = vel * (0.45 if stroke == "tap" else 1.0)
    y = _skin(sr, v, f, r, st, pos, t60, 0.0, 0.28, 503, ratios=CONGA_RATIOS)
    return _out(y, sr, v)


@drum("bongo_del_monte", "Bongo del monte (the older, larger country bongos of the Cuban son, tacked heads tuned low by heat): "
      "`head` macho (small) or hembra (large); `stroke` open, slap or muff.", head=("macho", "macho|hembra"),
      stroke=("open", "open|slap|muff"))
def bongo_del_monte(sr=DEFAULT_SR, vel=1.0, head="macho", stroke="open"):
    f, r = {"macho": (300.0, 0.095), "hembra": (210.0, 0.11)}[_choice(head, ("macho", "hembra"), "head")]
    st, pos, t60 = _HAND[_choice(stroke, ("open", "slap", "muff"), "stroke")]
    return _out(_skin(sr, vel, f, r, st, pos, 0.6 * t60, 0.0, 0.18, 504), sr, vel)


# Indonesia, Philippines -----------------------------------------------------------------------------------------------

KENDANG = {"gending": (95.0, 0.16, 260.0, 0.10), "ciblon": (125.0, 0.14, 320.0, 0.09), "ketipung": (190.0, 0.10, 420.0, 0.075)}


@drum("kendang", "Kendang (Javanese / Balinese two-headed barrel drum, played with the hands): `kind` gending (large), ciblon "
      "(middle) or ketipung (small); `stroke` dang (open bass on the big head), dhe (bass, then the heel presses the head: "
      "the pitch rises `bend` semitones), tung (open small head), tak (slap on the small head) or ket (small head muted).",
      kind=("ciblon", "gending|ciblon|ketipung"), stroke=("dang", "dang|dhe|tung|tak|ket"), bend=(3.0, "semitones of the dhe press"))
def kendang(sr=DEFAULT_SR, vel=1.0, kind="ciblon", stroke="dang", bend=3.0):
    fb, rb, fs, rs = KENDANG[_choice(kind, tuple(KENDANG), "kind")]
    _choice(stroke, ("dang", "dhe", "tung", "tak", "ket"), "stroke")
    if stroke in ("dang", "dhe"):
        y = _skin(sr, vel, fb, rb, "tone", 0.3, 0.7, 0.9, 0.45, 505)
        if stroke == "dhe":
            y = _press(y, sr, float(bend))
    else:
        st, pos, t60 = {"tung": ("tone", 0.45, 0.45), "tak": ("slap", 0.85, 0.15), "ket": ("tone", 0.6, 0.08)}[stroke]
        y = _skin(sr, vel, fs, rs, st, pos, t60, 0.0, 0.2, 506)
    return _out(y, sr, vel)


@drum("rebana", "Rebana (Malay / Indonesian frame drum of Islamic devotional music): `stroke` dung (open bass in the "
      "centre), tak (edge tone) or pak (closed slap); `size` head diameter, `jingles` pairs of small cymbals in the frame "
      "(0 = plain rebana).", size=(35.0, "cm head diameter (20 .. 60)"), stroke=("dung", "dung|tak|pak"),
      jingles=(0, "pairs of jingles in the frame"))
def rebana(sr=DEFAULT_SR, vel=1.0, size=35.0, stroke="dung", jingles=0):
    d = float(np.clip(size, 20.0, 60.0))
    f0 = 90.0 * 35.0 / d
    st, pos, t60 = {"dung": ("bass", 0.05, 0.6), "tak": ("tone", 0.88, 0.3), "pak": ("slap", 0.6, 0.1)}[_choice(stroke, ("dung", "tak", "pak"), "stroke")]
    y = _skin(sr, vel, f0 * (1.0 if stroke == "dung" else 2.2), d / 200.0, st, pos, t60, 0.7, 0.4, 507)
    if jingles:
        n = len(y)
        y = y + 0.25 * _jingles(n, sr, int(jingles), 0.18, 508, lo=2800.0, hi=7000.0) * np.exp(-np.arange(n) / (0.12 * sr))
    return _out(y, sr, vel)


KULINTANG = dict(ratios=(1.0, 1.52, 2.23, 3.05), amps=(1.0, 0.12, 0.08, 0.04), t60=(2.6, 1.1, 0.7, 0.45))


@instrument("kulintang", "Kulintang (Mindanao / Sulawesi): a row of eight small bossed kettle gongs laid on a frame, struck "
            "on the boss with light wooden sticks; a clear tone over faint inharmonic modes.", family="mallet",
            span=("G3", "C6"), decay=(1.0, "ring-time scale"), hardness=(0.5, "0 padded .. 1 bare wooden stick"))
def kulintang(freq, dur, sr=DEFAULT_SR, vel=1.0, decay=1.0, hardness=0.5):
    k = KULINTANG
    f = freq * np.array(k["ratios"])
    t60 = np.array(k["t60"]) * float(decay) * (440.0 / freq) ** 0.3
    ring = max(dur, 0.2) + float(t60[0]) * 0.6
    y = _struck(f, t60, np.array(k["amps"]), samples(ring, sr), sr, 2.0 * 0.2 ** float(np.clip(hardness, 0, 1)), amp=1.0)
    y = y * _off(len(y), dur + 0.4 * float(t60[0]), sr, 0.15)
    return _out(y, sr, vel, 0.8, 0.02)


AGUNG = dict(ratios=(1.0, 2.01, 2.93, 4.12, 5.3), amps=(1.0, 0.45, 0.25, 0.12, 0.06), t60=(7.0, 4.0, 2.8, 1.8, 1.1))


@drum("agung", "Agung (Philippine wide-rimmed hanging gong with a deep boss): a soft beater on the boss gives a low hum "
      "whose fundamental beats slowly (`beat` Hz, two nearly equal modes); `stroke` open or muted (a hand on the rim).",
      tune=(95.0, "Hz of the boss note"), beat=(1.2, "Hz of the slow beating of the fundamental"),
      stroke=("open", "open|muted"), dur=(4.0, "s rendered"))
def agung(sr=DEFAULT_SR, vel=1.0, tune=95.0, beat=1.2, stroke="open", dur=4.0):
    a = AGUNG
    m = 0.15 if _choice(stroke, ("open", "muted"), "stroke") == "muted" else 1.0
    f = float(tune) * np.array(a["ratios"])
    f = np.concatenate(([f[0] - 0.5 * float(beat)], f[1:], [f[0] + 0.5 * float(beat)]))     # the pair beats around the note
    g = np.concatenate((a["amps"], [a["amps"][0]]))
    t60 = np.concatenate((a["t60"], [a["t60"][0]])) * m
    n = samples(min(float(dur), 1.5 + 6.0 * m), sr)
    y = _struck(f, t60, g, n, sr, 8.0, amp=1.0)
    y = y + 0.15 * _slap(n, sr, 400.0, 0.8, 0.01, 509)
    return _out(y, sr, vel, 0.85, 0.3)


# Japan, Korea ---------------------------------------------------------------------------------------------------------

WADAIKO = {"shime": (420.0, 0.135, 0.3), "okedo": (130.0, 0.22, 0.9), "nagado": (95.0, 0.24, 1.4),
           "odaiko": (40.0, 0.55, 3.0)}     # head Hz, radius m, T60 s


def _shell_click(sr, vel, f, seed):
    n = samples(0.12, sr)
    y = _modes(n, sr, f, [(1.0, 1.0, 0.014), (2.3, 0.45, 0.007), (3.9, 0.2, 0.004)], phase_seed=seed)
    return y + 0.5 * _slap(n, sr, 2400.0, 1.4, 0.003, seed + 1)


@drum("wadaiko", "Japanese taiko by type: `kind` shime (small, rope-tensioned very tight: high and short), okedo (stave "
      "barrel, rope-tuned), nagado (carved barrel, the classic taiko) or odaiko (huge: a deep, long boom); `stroke` don "
      "(bachi in the centre) or ka (bachi on the rim of the shell).", kind=("nagado", "shime|okedo|nagado|odaiko"),
      stroke=("don", "don|ka"))
def wadaiko(sr=DEFAULT_SR, vel=1.0, kind="nagado", stroke="don"):
    f, r, t60 = WADAIKO[_choice(kind, tuple(WADAIKO), "kind")]
    if _choice(stroke, ("don", "ka"), "stroke") == "ka":
        return _out(_shell_click(sr, vel, 1500.0 * math.sqrt(0.135 / r), 510), sr, vel, 0.75)
    y = _skin(sr, vel, f, r, "slap" if kind == "shime" else "bass", 0.15, t60, 0.0, 0.7 if kind != "shime" else 0.2, 511, bend=0.1)
    return _out(y, sr, vel, 0.9, 0.05)


def bounce_times(bounce, first=0.09, shortest=0.012):
    """Impacts of a stick bouncing on a head: each flight is `bounce` (the restitution) times the one before."""
    e = float(np.clip(bounce, 0.3, 0.95))
    t, gap, ts = 0.0, first, []
    while gap >= shortest and len(ts) < 12:
        ts.append(t)
        t += gap
        gap *= e
    return ts


@drum("janggu","Janggu (Korean hourglass drum): `stroke` gung (left head, round mallet: a deep tone), deok (right head, thin "
      "bamboo stick: a bright crack), deong (both at once) or roll (the stick bounces on the right head, each bounce "
      "sooner and softer by the restitution `bounce`).", stroke=("deong", "gung|deok|deong|roll"),
      bounce=(0.78, "stick restitution in a roll (interval ratio between bounces)"))
def janggu(sr=DEFAULT_SR, vel=1.0, stroke="deong", bounce=0.78):
    _choice(stroke, ("gung", "deok", "deong", "roll"), "stroke")
    gung = lambda v: _skin(sr, v, 110.0, 0.2, "tone", 0.3, 0.9, 1.0, 0.4, 512)
    deok = lambda v: _skin(sr, v, 290.0, 0.19, "slap", 0.55, 0.4, 1.0, 0.2, 513)
    if stroke == "roll":
        ts = bounce_times(bounce)
        y = np.zeros(samples(ts[-1] + 1.0, sr))
        for k, tk in enumerate(ts):
            v = vel * float(np.clip(bounce, 0.3, 0.95)) ** k
            _place(y, deok(max(v, 0.05)) * (v / vel), tk, sr)
        return _out(y, sr, vel)
    y = (gung(vel) if stroke != "deok" else 0.0) + (deok(vel) if stroke != "gung" else 0.0)
    return _out(y, sr, vel)


@drum("buk", "Buk (Korean barrel drum of pungmul and pansori): `stroke` head (stick on the head, a round boom), rim "
      "(stick on the wooden shell: 'ttak') or both.", tune=(95.0, "Hz of the head"), stroke=("head", "head|rim|both"))
def buk(sr=DEFAULT_SR, vel=1.0, tune=95.0, stroke="head"):
    _choice(stroke, ("head", "rim", "both"), "stroke")
    y = np.zeros(samples(1.2, sr))
    if stroke != "rim":
        y = y + _skin(sr, vel, tune, 0.2, "tone", 0.3, 1.0, 1.2, 0.5, 514, bend=0.12)
    if stroke != "head":
        c = _shell_click(sr, vel, 1200.0, 515)
        y[:len(c)] += c * (1.0 if stroke == "rim" else 0.5)
    return _out(y, sr, vel)


# Goblet and frame drums: dum, tek, ka, snap, finger roll ------------------------------------------------------------

STROKES = ("dum", "tek", "ka", "snap", "roll")


def _hand_stroke(sr, vel, f0, r, stroke, seed, shell="wood", body=None):
    """The shared technique of goblet and frame drums: dum (centre, bass), tek (strong-hand finger at the edge: a ringing
    high tone), ka (weak hand, the same place, softer), snap (a finger snapped onto the edge, a closed crack) and roll
    (six strokes alternating ka and tek at 15 per second)."""
    def one(s, v, sd):
        if s == "dum":
            y = _skin(sr, v, f0 * 0.5, r, "bass", 0.05, 0.7, 0.8, 0.5, sd, shell=shell)
            if body is not None:
                fh, t60 = body
                y = y + 0.9 * _struck(np.array([fh]), np.array([t60]), np.ones(1), len(y), sr, 4.0, amp=v)
            return y
        if s == "snap":
            y = _skin(sr, v, f0, r, "slap", 0.7, 0.08, 0.5, 0.1, sd, shell=shell)
            return y + 0.6 * v * _slap(len(y), sr, 3200.0, 1.2, 0.004, sd + 7)
        return _skin(sr, v * (1.0 if s == "tek" else 0.6), f0, r, "rim", 0.93 if s == "tek" else 0.88, 0.3, 0.5, 0.1, sd, shell=shell)

    if stroke == "roll":
        return _roll(lambda i, v: one("tek" if i % 2 else "ka", v * vel, seed + i), 6, 15.0, sr, seed)
    return one(stroke, vel, seed)


def helmholtz_hz(neck_r, neck_len, volume):
    """Air resonance of a body of `volume` m3 behind a neck of radius `neck_r` and length `neck_len` m (end corrections 1.45 r)."""
    area = math.pi * neck_r ** 2
    return C_AIR / (2.0 * math.pi) * math.sqrt(area / (volume * (neck_len + 1.45 * neck_r)))


GOBLET = {"doumbek": dict(tune=330.0, r=0.11, neck=(0.035, 0.12), volume=0.003, shell="metal"),
          "tombak": dict(tune=240.0, r=0.14, neck=(0.04, 0.15), volume=0.005, shell="wood")}


@drum("goblet_drum", "Goblet drum with its full technique: `kind` doumbek (Egyptian / Turkish, metal body) or tombak (Persian "
      "zarb, carved wood); `stroke` dum (centre: the head plus the air resonance of the body behind the neck), tek, ka, "
      "snap (the tombak's pelang) or roll (the tombak's riz).", kind=("doumbek", "doumbek|tombak"), stroke=("dum", "|".join(STROKES)))
def goblet_drum(sr=DEFAULT_SR, vel=1.0, kind="doumbek", stroke="dum"):
    g = GOBLET[_choice(kind, tuple(GOBLET), "kind")]
    fh = helmholtz_hz(g["neck"][0], g["neck"][1], g["volume"])
    y = _hand_stroke(sr, vel, g["tune"], g["r"], _choice(stroke, STROKES, "stroke"), 516, g["shell"], body=(fh, 0.35))
    return _out(y, sr, vel)


def _frame(sr, vel, f0, r, stroke, seed, snare=0.0, pairs=0):
    if stroke == "shake":
        n = samples(0.4, sr)
        y = _jingles(n, sr, pairs, 0.22, seed + 30, lo=2500.0, hi=7500.0) * np.exp(-np.arange(n) / (0.15 * sr))
        return y
    y = _hand_stroke(sr, vel, f0, r, stroke, seed)
    if snare > 0:
        b, _ = _chatter(y, sr, 0.12, 900.0, seed + 20, (1700.0, 2600.0, 3500.0, 4300.0), 0.003)
        y = y + float(snare) * 0.5 * b / (np.max(np.abs(b)) + 1e-12) * np.max(np.abs(y))
    if pairs:
        e = _env(y, sr, 3.0)
        j = _jingles(len(y), sr, pairs, 0.22, seed + 30, lo=2500.0, hi=7500.0)
        y = y + 0.35 * j * np.minimum(1.0, 1.5 * e) * np.max(np.abs(y)) / (np.max(np.abs(j)) + 1e-12)
    return y


@drum("bendir", "Bendir (North African frame drum, 35-40 cm, with gut snare strings across the inside of the head that "
      "buzz while the head moves): `stroke` dum, tek, ka, snap or roll; `snare` buzz level.",
      stroke=("dum", "|".join(STROKES)), snare=(0.8, "0..1 snare-string buzz"))
def bendir(sr=DEFAULT_SR, vel=1.0, stroke="dum", snare=0.8):
    return _out(_frame(sr, vel, 160.0, 0.19, _choice(stroke, STROKES, "stroke"), 520, snare=float(np.clip(snare, 0, 1))), sr, vel)


@drum("tar_drum", "Tar (Arabic / Persian frame drum, 40-50 cm, thin skin, no jingles): a deep dum in the centre, ringing tek and "
      "ka at the edge, snap or finger roll.", stroke=("dum", "|".join(STROKES)), size=(45.0, "cm head diameter"))
def tar_drum(sr=DEFAULT_SR, vel=1.0, stroke="dum", size=45.0):
    d = float(np.clip(size, 30.0, 60.0))
    return _out(_frame(sr, vel, 150.0 * 45.0 / d, d / 200.0, _choice(stroke, STROKES, "stroke"), 530), sr, vel)


@drum("riq", "Riq (Arabic tambourine, about 22 cm, with five pairs of heavy brass double jingles): dum, tek, ka, snap, roll, "
      "or shake (the jingles alone); every stroke sets the jingles off.", stroke=("dum", "|".join(STROKES) + "|shake"),
      pairs=(10, "jingle pairs (five double sets)"))
def riq(sr=DEFAULT_SR, vel=1.0, stroke="dum", pairs=10):
    y = _frame(sr, vel, 420.0, 0.11, _choice(stroke, STROKES + ("shake",), "stroke"), 540, pairs=max(int(pairs), 1))
    return _out(y, sr, vel)


# Effect drums ---------------------------------------------------------------------------------------------------------

BEAD_CONTACTS = 8.0      # contacts per bead per second at full rolling speed


def ocean_beads(dur, tilt, beads, sr, seed):
    """Bead contacts of an ocean drum tilted back and forth `tilt` times per second: the beads roll fastest mid-swing,
    so the contact rate is beads x BEAD_CONTACTS x |sin(2 pi tilt t)|. Returns impulse amplitudes per sample."""
    t = np.arange(samples(dur, sr)) / sr
    lam = float(beads) * BEAD_CONTACTS * np.abs(np.sin(2.0 * np.pi * float(tilt) * t + 0.3))
    rng = np.random.default_rng(seed)
    hit = rng.random(len(t)) < lam / sr
    return np.where(hit, rng.exponential(1.0, len(t)), 0.0)


@drum("ocean_drum", "Ocean drum: a double-headed frame drum with steel beads inside; tilting it rolls the beads across the "
      "head in waves (surf), one swell per swing.", dur=(4.0, "s"), tilt=(0.25, "back-and-forth swings per second"),
      beads=(300, "steel beads"), size=(40.0, "cm head diameter"), seed=(0, "variation"))
def ocean_drum(sr=DEFAULT_SR, vel=1.0, dur=4.0, tilt=0.25, beads=300, size=40.0, seed=0):
    x = ocean_beads(float(np.clip(dur, 0.5, 30.0)), float(np.clip(tilt, 0.05, 3.0)), int(np.clip(beads, 10, 3000)), sr, seed)
    f0 = 85.0 * 40.0 / float(np.clip(size, 20.0, 60.0))
    head = _ring(x, f0 * np.array(BESSEL), np.array([0.5, 0.35, 0.3, 0.25, 0.2, 0.18]), np.array([1.0, 0.6, 0.5, 0.4, 0.3, 0.2]), float(sr))
    tick = _ring(x, np.array([2300.0, 3300.0, 4600.0]), np.full(3, 0.006), np.array([1.0, 0.8, 0.5]), float(sr))
    y = 0.4 * head / (np.max(np.abs(head)) + 1e-12) + tick / (np.max(np.abs(tick)) + 1e-12)
    y = F.lowpass(y, min(7000.0, 0.45 * sr), sr)
    return _out(y, sr, vel, 0.7, 0.05)


def spring_modes(turns, wire_mm, coil_mm):
    """Modes of a helical spring fixed at the drum head and free at the other end: beta_n = (n - 1/2) pi / L along the
    wire, f_n from the dispersion curve of the audio branch (below its cutoff). Returns (f Hz, wire length m, r, R)."""
    r, R = wire_mm * 1e-3, coil_mm * 1e-3
    beta, fb, _, fc = spring_dispersion(r, R)
    L = spring_wire_length(R, turns)
    bn = (np.arange(1, int(L * beta[-1] / math.pi) + 1) - 0.5) * math.pi / L
    f = np.interp(bn, beta, fb)
    return f[(f > 20.0) & (f < 0.97 * fc)], L, r, R


@drum("spring_drum", "Spring drum / thunder drum: a long steel spring hanging from a drum head; flicked or shaken, its "
      "dispersive waves come back as chirps (the lows first, the highs later, the more so near the spring's cutoff) and the "
      "head turns them into rumbling thunder.",
      excite=("shake", "shake|strike"), dur=(3.0, "s of shaking"), turns=(400, "spring turns"),
      wire=(0.25, "wire radius mm"), coil=(4.5, "coil radius mm"), head=(140.0, "Hz of the drum head"),
      decay=(2.5, "spring ring time s"), seed=(0, "variation"))
def spring_drum(sr=DEFAULT_SR, vel=1.0, excite="shake", dur=3.0, turns=400, wire=0.25, coil=4.5, head=140.0, decay=2.5, seed=0):
    f, _, _, _ = spring_modes(float(np.clip(turns, 20, 2000)), float(np.clip(wire, 0.05, 1.0)), float(np.clip(coil, 2.0, 20.0)))
    f = f[f < min(4500.0, 0.42 * sr)]
    t60 = float(np.clip(decay, 0.3, 10.0)) / (1.0 + (f / 1500.0) ** 2)
    g = 1.0 / (1.0 + (f / 1200.0) ** 2)
    d = float(np.clip(dur, 0.1, 20.0))
    n = samples((d if excite == "shake" else 0.0) + 0.5 * float(t60[0]) + 0.3, sr)
    if _choice(excite, ("shake", "strike"), "excite") == "strike":
        y = _struck(f, t60, g, n, sr, 0.3, amp=1.0)
    else:
        rng = np.random.default_rng(seed)
        m = samples(d, sr)
        x = np.zeros(n)
        sway = 0.5 + 0.5 * np.abs(np.sin(2.0 * np.pi * 2.5 * np.arange(m) / sr + rng.uniform(0, 6.3)))
        x[:m] = rng.standard_normal(m) * (rng.random(m) < 250.0 / sr) * sway * np.sin(np.linspace(0, np.pi, m)) ** 0.5
        y = _ring(x, f, t60, g, float(sr))
    hd = _ring(y, float(head) * np.array(BESSEL[:5]), np.array([0.35, 0.25, 0.2, 0.18, 0.15]), np.array([1.0, 0.6, 0.45, 0.35, 0.25]), float(sr))
    y = y / (np.max(np.abs(y)) + 1e-12) + 0.8 * hd / (np.max(np.abs(hd)) + 1e-12)
    return _out(y, sr, vel, 0.85, 0.2)


# Lamellophones ----------------------------------------------------------------------------------------------------------

MBIRA = {"dzavadzimu": dict(over=7.6, buzz=0.5, gourd=0.8, tau=1.6), "nyunga": dict(over=7.0, buzz=0.4, gourd=0.4, tau=1.1),
         "array": dict(over=6.267, buzz=0.0, gourd=0.0, tau=2.4)}


def _resonate(y, sr, f, t60, level):
    """y plus a resonator (gourd, box) at f Hz driven by it, at `level` of y's peak."""
    if level <= 0:
        return y
    w = _ring(y, np.array([float(f)]), np.array([float(t60)]), np.ones(1), float(sr))
    return y + level * w * np.max(np.abs(y)) / (np.max(np.abs(w)) + 1e-12)


@instrument("mbira", "Mbira (Zimbabwe): tapered steel keys whose first overtone sits 6-9 times above the note (inharmonic), "
            "the buzz of bottle caps on the soundboard and an optional deze gourd resonator; `kind` dzavadzimu, nyunga "
            "(smaller, brighter) or array (a modern chromatic array mbira: straight tines, no buzz, longer ring).",
            family="mallet", span=("E2", "F5"), kind=("dzavadzimu", "dzavadzimu|nyunga|array"),
            buzz=(-1.0, "0..1 bottle-cap buzz (-1 = the kind's own)"), gourd=(-1.0, "0..1 deze resonator (-1 = the kind's own)"))
def mbira(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="dzavadzimu", buzz=-1.0, gourd=-1.0):
    k = MBIRA[_choice(kind, tuple(MBIRA), "kind")]
    bz = k["buzz"] if buzz < 0 else float(np.clip(buzz, 0, 1))
    gd = k["gourd"] if gourd < 0 else float(np.clip(gourd, 0, 1))
    tau = k["tau"] * (200.0 / freq) ** 0.3
    ring = max(dur, 0.3) + tau
    n = samples(ring, sr)
    y = _partials(freq, n, sr, [(1.0, 1.0, tau), (k["over"], 0.25 * vel, 0.12 * tau)], corner=3000.0)
    y = y * _off(n, max(dur, 0.3) + 0.5 * tau, sr, 0.2)
    y = _resonate(y, sr, 150.0, 0.12, 0.5 * gd)
    if bz > 0:
        b, _ = _chatter(y, sr, 0.35, 600.0, 550, (2100.0, 2900.0, 3600.0), 0.003, cut=4000.0)
        y = y + 0.18 * bz * b * np.max(np.abs(y)) / (np.max(np.abs(b)) + 1e-12)
    return _out(y, sr, vel, 0.8, 0.02)


def marimbula_box_hz(width=0.5, depth=0.35, height=0.3, hole_r=0.05, wall=0.01):
    """Helmholtz resonance of the marimbula's box (volume w x d x h behind a round sound hole in a wall `wall` thick)."""
    return helmholtz_hz(hole_r, wall, width * depth * height)


@instrument("marimbula", "Marimbula (Caribbean bass lamellophone): wide steel tongues plucked over a plywood box the player "
            "sits on; the box's air resonance (sound hole) carries the low notes, the tongue's inharmonic modes click.",
            family="plucked", span=("C2", "C4"), box=(1.0, "0..2 level of the box resonance"))
def marimbula(freq, dur, sr=DEFAULT_SR, vel=1.0, box=1.0):
    ring = max(dur, 0.3) + 1.2
    n = samples(ring, sr)
    y = _struck(freq * np.array([1.0, 6.267, 17.55]), np.array([2.5, 0.25, 0.06]), np.array([1.0, 0.12, 0.03]), n, sr, 4.0, amp=1.0)
    y = y * _off(n, max(dur, 0.3) + 0.6, sr, 0.2)
    y = _resonate(y, sr, marimbula_box_hz(), 0.25, 0.6 * float(np.clip(box, 0, 2)))
    return _out(y, sr, vel, 0.8, 0.02)


TANK = {"tank": dict(ratios=(1.0, 2.92, 5.4), amps=(1.0, 0.1, 0.03), t60=(4.5, 1.2, 0.3), cavity=120.0),
        "harmonic": dict(ratios=(1.0, 2.0, 3.0), amps=(1.0, 0.2, 0.08), t60=(4.0, 2.0, 0.8), cavity=150.0),
        "small": dict(ratios=(1.0, 3.1, 5.6), amps=(1.0, 0.08, 0.02), t60=(2.0, 0.6, 0.2), cavity=300.0)}


@instrument("tank_drum", "Steel tongue drum variants: `kind` tank (tongues cut in a gas tank, long ring), harmonic (each tongue's "
            "upper modes tuned to the octave and twelfth) or small (a little tongue drum, shorter ring); the shell's air "
            "resonance under it; `mallet` hand (soft finger) or mallet (rubber).", family="mallet", span=("C3", "C6"),
            kind=("tank", "tank|harmonic|small"), mallet=("hand", "hand|mallet"))
def tank_drum(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="tank", mallet="hand"):
    k = TANK[_choice(kind, tuple(TANK), "kind")]
    t60 = np.array(k["t60"]) * (261.6 / freq) ** 0.4
    ring = max(dur, 0.3) + 0.5 * float(t60[0])
    n = samples(ring, sr)
    cm = 3.0 if _choice(mallet, ("hand", "mallet"), "mallet") == "hand" else 0.9
    y = _struck(freq * np.array(k["ratios"]), t60, np.array(k["amps"]), n, sr, cm, amp=1.0)
    y = y * _off(n, max(dur, 0.3) + 0.3 * float(t60[0]), sr, 0.25)
    y = _resonate(y, sr, k["cavity"], 0.15, 0.2)
    return _out(y, sr, vel, 0.8, 0.02)


# Bars, bamboo ---------------------------------------------------------------------------------------------------------

FREE_BAR = (1.0, 2.756, 5.404)
MINERAL = {"lithophone": dict(mat="stone", ratios=FREE_BAR, contact=0.6, tube=0.0),
           "glass_marimba": dict(mat="glass", ratios=(1.0,) + _TUNING["marimba"], contact=2.5, tube=1.0),
           "cristallophone": dict(mat="glass", ratios=FREE_BAR, contact=0.5, tube=0.0)}


def rayleigh_t60(material, f):
    """T60 of a mode at f Hz under Rayleigh damping alpha + beta w^2 of a material of physics.MATERIALS."""
    m = MATERIALS[material]
    w = 2.0 * math.pi * np.asarray(f, float)
    return 6.9078 * 2.0 / (m.damping_alpha + m.damping_beta * w * w)


@instrument("mineral_bar", "Struck stone and glass bars: `kind` lithophone (stone slabs, hard mallet), glass_marimba (glass bars "
            "tuned like a marimba over tube resonators, soft mallets) or cristallophone (small crystal-glass bars, hard "
            "mallet); the ring time of each mode follows the material's damping.", family="mallet", span=("C4", "C7"),
            kind=("lithophone", "lithophone|glass_marimba|cristallophone"), decay=(1.0, "ring-time scale"))
def mineral_bar(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="lithophone", decay=1.0):
    k = MINERAL[_choice(kind, tuple(MINERAL), "kind")]
    f = freq * np.array(k["ratios"])
    t60 = np.minimum(rayleigh_t60(k["mat"], f) * float(decay), 8.0)
    amps = np.array([1.0, 0.25, 0.1]) / (1.0 + (f / 3500.0) ** 2)
    ring = max(dur, 0.2) + 0.4 * float(t60[0])
    n = samples(ring, sr)
    y = _struck(f, t60, amps / amps[0], n, sr, k["contact"], amp=1.0)
    y = y * _off(n, max(dur, 0.2) + 0.25 * float(t60[0]), sr, 0.2)
    if k["tube"]:
        y = _bar_tube(y, freq, sr, k["tube"])
    return _out(y, sr, vel, 0.8, 0.02)


@instrument("gambang", "Gambang (Javanese gamelan xylophone): teak bars over a wooden trough, struck with padded disc mallets, "
            "usually in octaves (`octave` = level of the second mallet an octave up).", family="mallet", span=("C4", "C6"),
            octave=(0.7, "0..1 level of the octave doubling"))
def gambang(freq, dur, sr=DEFAULT_SR, vel=1.0, octave=0.7):
    ring = max(dur, 0.2) + 0.6
    n = samples(ring, sr)
    y = np.zeros(n)
    for fq, lv in ((freq, 1.0), (2.0 * freq, float(np.clip(octave, 0, 1)))):
        if lv > 0:
            f = fq * np.array((1.0,) + _TUNING["xylophone"])
            t60 = np.array([bar_t60("padouk", x) for x in f])
            g = np.array([1.0, 0.2, 0.05]) / (1.0 + (f / 3500.0) ** 2)
            y = y + lv * _struck(f, t60, g / g[0], n, sr, 2.5, amp=1.0)
    y = _resonate(y, sr, 180.0, 0.1, 0.3)
    return _out(y * _off(n, max(dur, 0.2) + 0.3, sr, 0.15), sr, vel, 0.8, 0.02)


def bamboo_tube_length(freq, radius=0.04):
    """Length of a bamboo tube closed at the node that sounds `freq` Hz (quarter wave, open-end correction 0.6 r)."""
    return C_AIR / (4.0 * freq) - 0.6 * radius


@instrument("jegog", "Jegog (Balinese bamboo gamelan): huge bamboo tubes, closed at a node, struck with rubber-tipped mallets; "
            "the air column sings the note with only odd harmonics (3, 5) over a short knock of the wall.",
            family="mallet", span=("C2", "C5"), mallet=(1.0, "0..1 strike speed (shorter rubber contact)"))
def jegog(freq, dur, sr=DEFAULT_SR, vel=1.0, mallet=1.0):
    K, m = MALLET_HERTZ["rubber"]
    tc = hertz_contact_time(K, m, 0.5 + 2.0 * float(np.clip(mallet, 0, 1)) * float(np.clip(vel, 0.1, 1.0))) * 1e3
    t1 = 2.2 * (110.0 / freq) ** 0.3
    ring = max(dur, 0.2) + 0.5 * t1
    n = samples(ring, sr)
    y = _struck(freq * np.array([1.0, 3.0, 5.0]), np.array([t1, 0.4 * t1, 0.2 * t1]), np.array([1.0, 0.12, 0.04]), n, sr, tc, amp=1.0)
    w = _modes(n, sr, 900.0, [(1.0, 1.0, 0.02), (1.7, 0.5, 0.012), (2.6, 0.3, 0.008)], phase_seed=560)
    y = y + 0.04 * w * (0.5 + vel)
    return _out(y * _off(n, max(dur, 0.2) + 0.3 * t1, sr, 0.2), sr, vel, 0.8, 0.02)


ANGKLUNG_TUBES = (1.0, 2.072)          # long tube on the note, short tube about an octave up


@instrument("angklung", "Angklung (Sundanese): two bamboo tubes tuned about an octave apart, rattling in a frame shaken at "
            "`rate` knocks per second for as long as the note is held.", family="mallet", span=("C4", "C6"),
            rate=(8.0, "knocks per second while shaken"), seed=(0, "variation"))
def angklung(freq, dur, sr=DEFAULT_SR, vel=1.0, rate=8.0, seed=0):
    rng = np.random.default_rng(seed)
    rate = float(np.clip(rate, 2.0, 20.0))
    hold = max(float(dur), 0.05)
    t60 = 0.6 * (523.0 / freq) ** 0.3
    one = _struck(freq * np.array(ANGKLUNG_TUBES), np.array([t60, 0.6 * t60]), np.array([1.0, 0.3]), samples(t60, sr), sr, 1.0, amp=1.0)
    y = np.zeros(samples(hold + t60 + 0.05, sr))
    k = 0
    while k / rate < hold:
        _place(y, one, k / rate + (rng.normal(0, 0.04 / rate) if k else 0.0), sr, rng.uniform(0.7, 1.0))
        k += 1
    return _out(y, sr, vel, 0.8, 0.02)


# Cowbells and animal bells ------------------------------------------------------------------------------------------

COWBELL = dict(ratios=(1.0, 1.50, 2.03, 2.55, 3.22), amps=(1.0, 0.5, 0.3, 0.15, 0.08), t60=(1.2, 0.8, 0.6, 0.4, 0.3))


def _cowbell(sr, f0, n, contact, amps=None, t60_scale=1.0):
    c = COWBELL
    a = np.array(c["amps"] if amps is None else amps)
    return _struck(f0 * np.array(c["ratios"]), np.array(c["t60"]) * t60_scale, a, n, sr, contact, amp=1.0)


@instrument("tuned_cowbell", "Tuned cowbells (Almglocken): forged bells tuned chromatically, struck with a stick; the main "
            "partial is the note, the box-bell modes above it are weak.", family="mallet", span=("C4", "C7"),
            decay=(1.0, "ring-time scale"))
def tuned_cowbell(freq, dur, sr=DEFAULT_SR, vel=1.0, decay=1.0):
    t = float(decay) * (523.0 / freq) ** 0.4
    ring = max(dur, 0.2) + 1.2 * t
    n = samples(ring, sr)
    a = np.array([1.0, 0.1, 0.07, 0.03, 0.015]) / (1.0 + (freq * np.array(COWBELL["ratios"]) / 4000.0) ** 2)
    y = _cowbell(sr, freq, n, 0.5, a, t)
    return _out(y * _off(n, max(dur, 0.2) + 0.6 * t, sr, 0.12), sr, vel, 0.8, 0.02)


@drum("cencerro", "Cencerro (Cuban hand cowbell, bongo or mambo bell): `stroke` open (stick on the body), mouth (shaft of the "
      "stick on the open lip: louder, brighter) or muted (fingers inside); `size` sets the pitch.",
      size=(18.0, "cm length (12 bongo bell .. 25 mambo bell)"), stroke=("open", "open|mouth|muted"))
def cencerro(sr=DEFAULT_SR, vel=1.0, size=18.0, stroke="open"):
    f0 = 680.0 * 18.0 / float(np.clip(size, 10.0, 30.0))
    _choice(stroke, ("open", "mouth", "muted"), "stroke")
    amps = np.array(COWBELL["amps"]) * (np.array([1.0, 1.6, 1.8, 2.0, 2.0]) if stroke == "mouth" else 1.0)
    y = _cowbell(sr, f0, samples(0.15 if stroke == "muted" else 0.9, sr), 0.3, amps, 0.1 if stroke == "muted" else 0.7)
    y = y + 0.15 * _slap(len(y), sr, 3000.0, 1.2, 0.002, 570)
    return _out(y, sr, vel, 0.8, 0.02)


def herd_events(bells, dur, activity, walking, seed):
    """Clapper strikes of a grazing herd, [(time s, bell index, strength)]. A grazing animal moves its head at random
    (Poisson, `activity` movements per second): each movement swings the clapper 1-3 times; a walking animal rings on every
    step (two a stride, a stride per 0.9 s)."""
    rng = np.random.default_rng(seed)
    ev = []
    for b in range(int(bells)):
        if rng.random() < walking:
            t = rng.uniform(0.0, 0.45)
            while t < dur:
                ev.append((t, b, rng.uniform(0.6, 1.0)))
                t += 0.45 * (1.0 + rng.normal(0.0, 0.08))
        else:
            t = rng.exponential(1.0 / max(activity, 1e-3))
            while t < dur:
                for k in range(int(rng.integers(1, 4))):
                    ev.append((t + 0.28 * k, b, rng.uniform(0.4, 1.0) * 0.7 ** k))
                t += rng.exponential(1.0 / max(activity, 1e-3))
    return sorted(e for e in ev if e[0] < dur)


@sfx("herd_bells", "Herd bells (sonnailles): a flock or herd grazing, every animal with its own bell at its own pitch and "
     "distance; grazing heads swing the clappers at random, walking animals ring with each step.",
     bells=(12, "animals with a bell"), dur=(10.0, "s"), activity=(0.4, "head movements per second of a grazing animal"),
     walking=(0.2, "0..1 share of animals walking"), spread=(60.0, "m: the herd is spread up to this distance"),
     seed=(0, "variation"))
def herd_bells(sr=DEFAULT_SR, bells=12, dur=10.0, activity=0.4, walking=0.2, spread=60.0, seed=0):
    nb = int(np.clip(bells, 1, 80))
    d = float(np.clip(dur, 1.0, 120.0))
    rng = np.random.default_rng(seed + 1)
    f0 = 380.0 * 4.0 ** rng.random(nb)
    dist = rng.uniform(4.0, max(float(spread), 5.0), nb)
    y = np.zeros(samples(d + 1.5, sr))
    sounds = [_cowbell(sr, f0[b], samples(1.4, sr), 0.4) for b in range(nb)]
    for t, b, s in herd_events(nb, d, float(activity), float(np.clip(walking, 0, 1)), seed):
        _place(y, sounds[b], t, sr, s * 4.0 / dist[b])
    y = F.lowpass(y, min(6000.0, 0.45 * sr), sr)
    return _edges(y / (np.max(np.abs(y)) + 1e-12) * 0.7, sr, 0.005, 0.3)


CROTAL = dict(ratios=(1.0, 1.42, 2.16, 2.9), amps=(1.0, 0.6, 0.35, 0.2), t60=(0.35, 0.25, 0.15, 0.1))
PELLET_GAP = 0.012           # s, mean time between the rebounds of the pellet inside a jolted bell


@sfx("horse_bells", "Horse harness bells: a strap of crotal (sleigh) bells, each pellet thrown about at every hoof beat of a "
     "trot or gallop, with the hooves themselves at `hooves`.", gait=("trot", "trot|gallop"),
     pace=(0.0, "footfalls per minute (0 = the gait's own)"), steps=(16, "hoof beats"), bells=(12, "bells on the strap"),
     hooves=(0.5, "0..1 level of the hoof beats"), ground=("cobblestone", "ground of the hooves (footsteps grounds)"),
     seed=(0, "variation"))
def horse_bells(sr=DEFAULT_SR, gait="trot", pace=0.0, steps=16, bells=12, hooves=0.5, ground="cobblestone", seed=0):
    from .creatures import footsteps, footsteps_plan
    times = footsteps_plan(_choice(gait, ("trot", "gallop"), "gait"), pace, int(steps), 0.5, seed=seed)
    rng = np.random.default_rng(seed + 7)
    c = CROTAL
    nb = int(np.clip(bells, 1, 40))
    ring = [_struck(f * np.array(c["ratios"]), np.array(c["t60"]), np.array(c["amps"]), samples(0.4, sr), sr, 0.1, amp=1.0)
            for f in 1800.0 * 1.8 ** rng.random(nb)]
    y = np.zeros(samples(float(times[-1]) + 0.6, sr))
    for tk in times:
        for b in range(nb):
            t = tk + rng.exponential(0.004)
            for k in range(1 + rng.poisson(1.5)):
                _place(y, ring[b], t, sr, rng.uniform(0.3, 1.0) * 0.6 ** k)
                t += rng.exponential(PELLET_GAP)
    y = F.lowpass(y, min(7000.0, 0.45 * sr), sr)
    y = 0.7 * y / (np.max(np.abs(y)) + 1e-12)
    if hooves > 0:
        h = footsteps(sr, ground=ground, gait=gait, pace=pace, steps=int(steps), shoe="hoof", seed=seed)
        m = max(len(y), len(h))
        y = np.pad(y, (0, m - len(y))) + float(np.clip(hooves, 0, 1)) * np.pad(h, (0, m - len(h)))
    return _edges(y / (np.max(np.abs(y)) + 1e-12) * 0.75, sr, 0.003, 0.05)


# Cymbals ----------------------------------------------------------------------------------------------------------------

CLASH = {"turkish": (0.46, 1.0, "crash", 0.017, 400.0), "bo": (0.32, 1.0, "uniform", 0.03, 400.0),
         "nao": (0.40, 0.8, "uniform", 0.012, 400.0), "xiaobo": (0.20, 1.0, "uniform", 0.01, 150.0)}
# diameter m, thickness mm, thickness profile, dome rise m, peak clash force N


def _vk(sr, vel, size, h, prof, dome, dur, force=400.0, contact=1.0, pos=(0.3, 0.35)):
    from .plates import vk_plate
    return vk_plate(sr, vel, size, h, prof, dome, "ffff", "crash", force, contact, pos, modes=32, dur=dur, bright=0.6)


@drum("clash_cymbals", "Clashed hand cymbals, a pair struck together: `kind` turkish (orchestral crash pair), bo (Chinese, flat "
      "with a large boss), nao (Chinese, wider, smaller boss, deeper) or xiaobo (small Chinese pair); the two plates meet "
      "`flam` ms apart; `stroke` crash (left to ring) or choke (pressed to the chest after the hit).",
      kind=("turkish", "turkish|bo|nao|xiaobo"), stroke=("crash", "crash|choke"), flam=(4.0, "ms between the two plates"),
      dur=(2.0, "s rendered"))
def clash_cymbals(sr=DEFAULT_SR, vel=1.0, kind="turkish", stroke="crash", flam=4.0, dur=2.0):
    size, h, prof, dome, force = CLASH[_choice(kind, tuple(CLASH), "kind")]
    d = float(np.clip(dur, 0.3, 6.0))
    a = _vk(sr, vel, size, h, prof, dome, d, force)
    b = _vk(sr, vel, size * 1.012, h, prof, dome, d, force, pos=(0.32, 0.37))
    fl = float(np.clip(flam, 0.0, 80.0)) * 1e-3
    y = np.zeros(max(len(a), len(b)) + samples(fl + 0.01, sr))
    _place(y, a, 0.0, sr)
    _place(y, b, fl, sr, 0.9)
    if _choice(stroke, ("crash", "choke"), "stroke") == "choke":
        t = np.arange(len(y)) / sr
        y = y * np.where(t < 0.12, 1.0, np.exp(-(t - 0.12) / 0.03))
    return _out(y, sr, vel, 0.8, 0.02)


@drum("sizzle_cymbal", "Sizzle cymbal: a heavy ride with loose rivets in holes near the edge; the rivets chatter on the plate "
      "while it swings hard enough to throw them, a buzz that stops before the ring does.",
      rivets=(6, "rivets"), gap=(0.25, "0..1 swing (of the peak) below which the rivets stay seated"), dur=(3.0, "s rendered"),
      seed=(0, "variation"))
def sizzle_cymbal(sr=DEFAULT_SR, vel=1.0, rivets=6, gap=0.25, dur=3.0, seed=0):
    y = _vk(sr, vel, 0.5, 1.0, "ride", 0.017, float(np.clip(dur, 0.5, 6.0)), 300.0, 0.6, (0.36, 0.4))
    b, _ = _chatter(y, sr, float(np.clip(gap, 0.02, 0.9)), 35.0 * int(np.clip(rivets, 0, 40)), seed + 580,
                    (2900.0, 4100.0, 5600.0), 0.004)
    if np.any(b):
        y = y + 0.6 * b * np.max(np.abs(y)) / (np.max(np.abs(b)) + 1e-12)
    return _out(y, sr, vel, 0.8, 0.05)


@drum("hat_foot_splash", "Hi-hat foot splash: the pedal is stamped and released at once, the top cymbal claps the bottom one "
      "(chick), springs open and rings, then the foot closes it again after `open` s (0 = left open).",
      open=(0.35, "s before the pedal closes again (0 = stays open)"), splash=(0.8, "0..1 how hard the foot stamps"))
def hat_foot_splash(sr=DEFAULT_SR, vel=1.0, open=0.35, splash=0.8):
    v = float(np.clip(vel * (0.4 + 0.6 * splash), 0.05, 1.0))
    t_open = float(open)
    ring = CymbalPlate(245, .68, damping=.85, profile="hihat").strike(max(0.3, (t_open or 1.0) + 0.2), velocity=v, sr=sr, seed=590)
    chick = CymbalPlate(245, .65, damping=1.6, profile="hihat").strike(0.06, velocity=0.6 * v, sr=sr, seed=591)
    t = np.arange(len(ring)) / sr
    lift = np.clip((t - 0.012) / 0.004, 0.0, 1.0)
    if t_open > 0:
        lift = lift * np.where(t < 0.012 + t_open, 1.0, np.exp(-(t - 0.012 - t_open) / 0.006))
    y = ring * lift
    _place(y, chick, 0.0, sr)
    if t_open > 0:
        _place(y, 0.6 * chick, 0.012 + t_open, sr)
    return _out(y, sr, vel, 0.8, 0.01)


# Tap dance and flamenco shoes -------------------------------------------------------------------------------------------

# letter -> (plate: toe|heel|both|none, floor contact ms, floor level, brush ms)
TAP_STROKES = {"t": ("toe", 1.5, 0.5, 0.0), "h": ("heel", 2.5, 0.9, 0.0), "b": ("toe", 3.0, 0.8, 0.0), "s": ("toe", 1.0, 0.2, 45.0),
               "p": ("both", 6.0, 1.2, 0.0), "d": ("heel", 4.0, 1.0, 0.0), "f": ("toe", 3.0, 0.8, 40.0)}
TAP_PATTERNS = {"shuffle": "ss", "flap": "f", "ball_change": "bb", "cramp_roll": "bbhh", "paddle_roll": "dsbh",
                "time_step": "ssh-b-b-", "riff": "tbhd", "golpe": "P", "zapateado": "phth phth Pp--"}
TAP_PLATE = {"toe": (2100.0, 3400.0, 4700.0), "heel": (1500.0, 2500.0, 3600.0)}


def tap_events(steps, bpm):
    """[(time s, letter, accent)] of a steps string (one 16th per character, '-' rest, upper case accented) or a named pattern."""
    s = TAP_PATTERNS.get(str(steps), str(steps))
    step = 60.0 / float(bpm) / 4.0
    ev, i = [], 0
    for ch in s:
        if ch in " |":
            continue
        if ch.lower() in TAP_STROKES:
            ev.append((i * step, ch.lower(), ch.isupper()))
        elif ch not in "-.":
            raise ValueError(f"tap_dance: unknown step {ch!r} (h t b s p d f, '-' rest, or one of {', '.join(TAP_PATTERNS)})")
        i += 1
    return ev


def _tap_one(sr, letter, v, style, floor, rng):
    from .physical import modal as M
    from .physical.footsteps import GROUND_SPECS
    plate, cms, flv, brush = TAP_STROKES[letter]
    fl = GROUND_SPECS[floor]["floor"]
    knock = M.strike(fl["table"], fl["f_scale"] * (0.8 if plate == "heel" else 1.0), cms, 0.4, rng, velocity=v, dur=0.25,
                     d_scale=fl["d_scale"], f0=fl["f0"])
    y = resample(np.asarray(knock, float), M.SR, sr)
    y = flv * y / (np.max(np.abs(y)) + 1e-12)
    n = len(y)
    for p in (("toe", "heel") if plate == "both" else (plate,)):
        if style == "tap":
            f = np.array(TAP_PLATE[p]) * rng.uniform(0.97, 1.03)
            c = _struck(f, np.array([0.06, 0.04, 0.03]), np.array([1.0, 0.6, 0.35]), n, sr, 0.15, amp=1.0)
        else:                      # flamenco: nailed leather sole and stacked heel, a dry crack
            c = _modes(n, sr, 1300.0 if p == "heel" else 1800.0, [(1.0, 1.0, 0.008), (2.2, 0.5, 0.005), (3.7, 0.3, 0.003)],
                       phase_seed=int(rng.integers(1 << 30)))
        y = y + (0.8 if style == "tap" else 1.0) * c / (np.max(np.abs(c)) + 1e-12)
    if brush:                      # the sole scrapes the floor first, the strike lands at the end of the brush
        m = samples(brush * 1e-3, sr)
        sc = F.bandpass(rng.standard_normal(m), 3000.0, sr, 0.7) * np.sin(np.linspace(0, np.pi, m))
        y = np.concatenate((0.5 * v * sc / (np.max(np.abs(sc)) + 1e-12), (1.0 if letter == "f" else 0.35) * y))
    return y


@drum("tap_dance", "Tap dance and flamenco zapateado: `steps` is a sequence, one 16th per letter at `bpm` (h heel, t toe tap, "
      "b ball, s brush, p stamp, d dig, f flap, '-' rest, upper case = accent) or a named pattern (shuffle, flap, "
      "ball_change, cramp_roll, paddle_roll, time_step, riff, golpe, zapateado); a single letter makes it a pattern-layer "
      "voice. `style` tap (metal plates under toe and heel) or flamenco (nailed sole and heel).",
      steps=("t", "letters or a pattern name"), bpm=(120.0, "tempo (16th notes)"), style=("tap", "tap|flamenco"),
      floor=("wood", "wood|hard_floor|stone"), seed=(0, "variation"))
def tap_dance(sr=DEFAULT_SR, vel=1.0, steps="t", bpm=120.0, style="tap", floor="wood", seed=0):
    _choice(style, ("tap", "flamenco"), "style")
    _choice(floor, ("wood", "hard_floor", "stone"), "floor")
    ev = tap_events(steps, float(np.clip(bpm, 30.0, 400.0)))
    if not ev:
        raise ValueError("tap_dance: no step to play")
    rng = np.random.default_rng(seed)
    hits = [(t, _tap_one(sr, c, (1.0 if acc else 0.7) * float(np.clip(vel, 0.05, 1.0)), style, floor, rng), acc) for t, c, acc in ev]
    y = np.zeros(samples(ev[-1][0], sr) + max(len(h) for _, h, _ in hits) + 1)
    for t, h, acc in hits:
        _place(y, h, t, sr, 1.0 if acc else 0.7)
    return _out(y, sr, vel, 0.85, 0.01)
