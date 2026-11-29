"""Everyday and animal gaps: European game birds, wild mammals, dogs and cats by context, stomach noises, stadium crowds,
phone vibration and chimes, console / PC gaming sounds. Reuses the creatures kernels (syrinx, mammal tract, crowd-free helpers)."""
from __future__ import annotations

import math

import numba
import numpy as np
from scipy import signal as _sig

from . import creatures as C
from .core import DEFAULT_SR
from .sfx import sfx

KS = C.KSR                       # kernel rate (48 kHz), resampled by C._fin
TWO_PI = 2.0 * math.pi
C_SOUND = 350.0                  # m/s, vocal tract speed used for formant spacing


# ------------------------------------------------------------------------------------------ helpers
def _rng(seed, salt=0):
    return np.random.default_rng([abs(int(seed)), 9100 + salt])


def _t(dur):
    return np.arange(int(round(dur * KS))) / KS


def _bp(x, fc, q):
    if np.ndim(fc):                       # a sweep
        return C.F.bandpass(x, np.asarray(fc, float), KS, q)
    return C._bpf(x, fc, q)


def _put(buf, x, t, g=1.0):
    C._place(buf, x, t, g)


def _damp(f, tau, dur=None):
    """Damped sine(s): ``f`` scalar or list (equal weights)."""
    t = _t(dur if dur else 8.0 * tau)
    fs = np.atleast_1d(f).astype(float)
    return sum(np.sin(TWO_PI * q * t) for q in fs) / len(fs) * np.exp(-t / tau)


def _gate(n, a=0.01, r=0.02):
    """Raised-cosine edges of a segment of n samples (attack a s, release r s)."""
    e = np.ones(n)
    na, nr = max(2, min(n // 2, int(a * KS))), max(2, min(n // 2, int(r * KS)))
    e[:na] = np.sin(0.5 * np.pi * np.arange(na) / na) ** 2
    e[-nr:] *= np.sin(0.5 * np.pi * np.arange(nr, 0, -1) / nr) ** 2
    return e


@numba.njit(cache=True)
def _follow(x, a_up, a_dn):
    """One-pole follower with its own rise and fall coefficients (a = 1 - exp(-1 / (tau fs)))."""
    y = np.empty_like(x)
    s = 0.0
    for i in range(x.shape[0]):
        a = a_up if x[i] > s else a_dn
        s += a * (x[i] - s)
        y[i] = s
    return y


def _alpha(tau):
    return 1.0 - math.exp(-1.0 / (tau * KS))


def _fin(y, sr, peak=0.7, hp=20.0, fade=4.0):
    return C._fin(y, sr, peak=peak, fade_ms=fade, hp=hp)


def _choice(v, options, what):
    return C._choice(v, options, what)


# ------------------------------------------------------------------------------------------ 1. game birds
_S = C._syl
_BIRD_PRESETS = {
    "song_thrush": dict(tf=(2500, 4500), q=2.5, hp=900, w=1.0, pause=0.12, phrases=[
        _S(0.14, ((0, 2600), (0.45, 4300), (1, 3000)), 0.05, (2, 4)),
        _S(0.09, ((0, 1500), (1, 5200)), 0.04, (2, 4)),
        _S(0.06, ("rand", 1800, 5800), 0.03, (2, 4)),
        _S(0.18, ((0, 3800), (1, 1400)), 0.06, (2, 4))]),
    "skylark": dict(tf=(3000, 6000), q=2.0, hp=1500, w=0.9, pause=0.0, phrases=[
        _S((0.04, 0.08), ("rand", 2000, 8000), 0.008, (45, 60))]),
    "great_tit": dict(tf=(3400, 4600), q=3.0, hp=2000, w=1.0, pause=0.1,
                      phrases=[_S(0.17, ((0, 3500), (1, 4400)), 0.06), _S(0.17, ((0, 4500), (1, 3600)), 0.17)] * 3),
    "chaffinch": dict(tf=(2500, 6500), q=2.5, hp=1500, w=0.9, pause=0.06, phrases=[
        _S(0.05, ((0, 6500), (1, 4800)), 0.03, (10, 12), drift=-0.03),
        _S(0.13, ((0, 3000), (0.5, 6500), (1, 2500)), 0.05)]),
    "golden_oriole": dict(tf=(1000, 3000), q=3.5, hp=700, w=0.7, pause=0.25, phrases=[
        _S(0.25, ((0, 1200), (0.5, 2400), (1, 1500)), 0.18),
        _S(0.3, ((0, 2800), (1, 1500)), 0.25)]),
    "swift": dict(tf=(2500, 6400), q=2.5, hp=2500, w=1.6, noise=0.05, pause=0.3, phrases=[
        _S(0.4, ((0, 4000), (0.6, 6200), (1, 6400)), 0.3, (3, 4))]),
    "barn_swallow": dict(tf=(2500, 6500), q=2.0, hp=1800, w=1.2, pause=0.1, phrases=[
        _S((0.03, 0.07), ("rand", 2500, 6500), 0.02, (14, 20))]),
    "common_buzzard": dict(tf=(2000, 4000), q=3.0, hp=1200, w=2.0, noise=0.12, pause=0.5, phrases=[
        _S(0.85, ((0, 3900), (0.25, 3700), (1, 2000)), 0.25, (1, 2))]),
    "peregrine": dict(tf=(2500, 4200), q=2.5, hp=1500, w=3.0, chaos=0.3, noise=0.25, pause=0.4, phrases=[
        _S(0.05, ((0, 3500), (1, 2800)), 0.061, (16, 16))]),
    "wren": dict(tf=(3000, 8000), q=2.0, hp=2500, w=0.9, pause=0.2, phrases=[
        _S(0.03, ("rand", 3000, 7500), 0.015, (25, 35))]),
}
BIRD_SPECIES = tuple(_BIRD_PRESETS)


def _with_species(species, fn):
    """The syllable-grammar renderer looks species up in its table: make the preset visible for one call."""
    C.BIRDS[species] = _BIRD_PRESETS[species]
    try:
        return fn()
    finally:
        del C.BIRDS[species]


def bird_species_plan(species, seed=0, repeats=1, tempo=1.0):
    """Syllable list (onset t, dur, contour f) of a game-bird preset."""
    _choice(species, _BIRD_PRESETS, "species")
    return _with_species(species, lambda: C.birdsong_plan(species, seed, repeats, 0, tempo, 1.0))


@sfx("bird_species", "European game birds as syllable grammars on the syrinx: song_thrush (phrases repeated 2-4 times), skylark (continuous 2-8 kHz), "
     "great_tit (tea-cher), chaffinch (descending trill and flourish), golden_oriole (fluty), swift (scream 4 to 6.4 kHz), barn_swallow (twitter), "
     "common_buzzard (falling mew), peregrine (kak series about 9 a second), wren (loud trill).",
     species=("song_thrush", " | ".join(BIRD_SPECIES)), repeats=(1, "songs / calls in a row"), tempo=(1.0, "speed scale"),
     pitch=(1.0, "frequency scale"), two_voice=(0.0, "0..1 second syrinx source"), seed=(0, "variation"))
def bird_species(sr=DEFAULT_SR, species="song_thrush", repeats=1, tempo=1.0, pitch=1.0, two_voice=0.0, seed=0):
    _choice(species, _BIRD_PRESETS, "species")
    y = _with_species(species, lambda: C._birdsong(species, seed, int(np.clip(repeats, 1, 20)), 0, float(np.clip(tempo, 0.25, 4.0)),
                                                   float(np.clip(pitch, 0.25, 3.0)), float(np.clip(two_voice, 0.0, 1.0))))
    return _fin(C._lp(y, 9500.0), sr, peak=0.5, hp=60.0, fade=2.0)


# ------------------------------------------------------------------------------------------ 2. wild mammals
def formant_bank(x, df, n_formants=8, bw=0.35):
    """Parallel resonators of a tube closed at the glottis and open at the lips: F_k = (2k - 1) df / 2, spacing df, vtl = c / (2 df)."""
    y = np.zeros(len(x))
    for k in range(1, n_formants + 1):
        fk = (2 * k - 1) * df / 2.0
        y += _bp(x, fk, fk / (bw * df)) / math.sqrt(k)
    return y


MAMMAL_KINDS = ("goat", "coyote", "boar", "red_deer", "squirrel")


def _squirrel(dur, rate, rng):
    y = np.zeros(int(round((dur + 0.1) * KS)))
    n = int(0.014 * KS)
    w = np.sin(np.pi * np.arange(n) / n) ** 2
    t = np.arange(n) / KS
    for i in range(int(dur * rate)):
        fc = rng.uniform(3000, 8000)
        f = fc * (1.08 - 0.16 * np.arange(n) / n)
        p = np.sin(TWO_PI * np.cumsum(f) / KS) + 0.4 * rng.normal(size=n)
        _put(y, p * w * rng.uniform(0.7, 1.0), (i + rng.uniform(-0.05, 0.05)) / rate + 0.02)
    return y


@sfx("wild_mammal", "Wild and farm mammals: goat (nasal bleat, 300-700 Hz with a fast vibrato), coyote (howl 475-590 Hz and high yips), "
     "wild boar (short grunt 100-200 Hz), red_deer (roar, f0 107 Hz, eight formants at the spacing a long lowered larynx gives), "
     "squirrel (3-8 kHz chatter pulses).",
     kind=("goat", " | ".join(MAMMAL_KINDS)), dur=(0.0, "s, 0 = the kind's own"),
     delta_f=(275.0, "red_deer: formant spacing Hz (vocal tract length = 350 / (2 spacing), 250-300 Hz measured)"),
     rate=(15.0, "squirrel: pulses per second (10-20)"), part=("both", "coyote: both | howl | yips"), seed=(0, "variation"))
def wild_mammal(sr=DEFAULT_SR, kind="goat", dur=0.0, delta_f=275.0, rate=15.0, part="both", seed=0):
    k = _choice(kind, MAMMAL_KINDS, "kind")
    rng = _rng(seed, 1)
    if k == "goat":
        d = dur or 1.0
        t = _t(d)
        u = t / d
        f0 = np.interp(u, [0, 0.25, 0.7, 1], [380, 620, 480, 330]) * (1 + 0.05 * np.sin(TWO_PI * 28.0 * t))
        y = C.mammal_call(f0, d, 2, 0.14, formants=0.9, noise=0.08, seed=seed)
        y = y + 0.8 * _bp(y, 900.0, 3.0)
    elif k == "coyote":
        _choice(part, ("both", "howl", "yips"), "part")
        y = np.zeros(int(round(((dur or 3.2) + 0.2) * KS)))
        t0 = 0.05
        if part in ("both", "yips"):
            for i in range(4):
                n = int(0.13 * KS)
                f0 = np.interp(np.arange(n) / n, [0, 1], [700 + 40 * i, 1100 + 60 * i])
                yp = C.mammal_call(f0, 0.13, 4, 0.10, formants=0.7, noise=0.1, seed=seed + i)
                sq = np.sin(TWO_PI * np.cumsum(np.linspace(3500, 7000, len(yp))) / KS) * 0.12
                _put(y, yp + sq[:len(yp)] * _gate(len(yp)), t0 + 0.2 * i)
            t0 += 0.9
        if part in ("both", "howl"):
            d = (dur or 3.2) - (0.9 if part == "both" else 0.0)
            f0 = np.array([475.0, 560.0, 590.0, 560.0, 500.0])
            h = C.mammal_call(f0, d, 2, 0.2, formants=0.6, noise=0.04, seed=seed)
            _put(y, h, t0)
    elif k == "boar":
        d = float(np.clip(dur or 0.3, 0.1, 0.5))
        f0 = np.interp(_t(d) / d, [0, 0.3, 1], [150, 185, 115])
        y = C.mammal_call(f0, d, 4, 0.35, formants=0.8, noise=0.2, seed=seed)
        y = y + 0.15 * _bp(rng.normal(size=len(y)), 500, 1.0) * _gate(len(y))
    elif k == "red_deer":
        d = dur or 2.2
        f0 = np.interp(_t(d) / d, [0, 0.15, 1], [112, 107, 96])
        src = C.mammal_call(f0, d, 4, 0.5, formants=0.0, noise=0.12, seed=seed)
        src = src * (1.0 + 0.3 * rng.normal(size=len(src)))
        y = formant_bank(src, float(np.clip(delta_f, 150.0, 450.0))) + 0.15 * src
    else:
        y = _squirrel(dur or 1.2, float(np.clip(rate, 4.0, 30.0)), rng)
    return _fin(y, sr, hp=30.0 if k != "squirrel" else 800.0)


# ------------------------------------------------------------------------------------------ 3. dogs and cats
DOG_KINDS = ("bark", "growl", "whine", "howl", "pant", "lap")
DOG_CONTEXTS = {"aggressive": (1.0, 0.75, 6), "playful": (0.35, 1.15, 4), "fearful": (0.1, 1.6, 3), "alone": (0.0, 1.35, 4)}


@sfx("dog", "Dog sounds: bark by context (aggressive = low, harsh, fast; playful = mid; fearful and alone = high, tonal, slow), growl, whine, howl, panting, lapping water.",
     kind=("bark", " | ".join(DOG_KINDS)), context=("aggressive", " | ".join(DOG_CONTEXTS) + " (bark)"), size=("medium", "small | medium | large"),
     count=(0, "barks, 0 = the context's own"), dur=(2.0, "s (whine, howl, pant, lap)"), rate=(0.0, "pant / lap events per second, 0 = 4 / 3.5"), seed=(0, "variation"))
def dog(sr=DEFAULT_SR, kind="bark", context="aggressive", size="medium", count=0, dur=2.0, rate=0.0, seed=0):
    k = _choice(kind, DOG_KINDS, "kind")
    rng = _rng(seed, 2)
    if k == "bark":
        ag, mul, cnt = DOG_CONTEXTS[_choice(context, DOG_CONTEXTS, "context")]
        return C.bark(sr=sr, size=size, count=int(count) or cnt, aggression=ag, pitch=C._DOGS[_choice(size, C._DOGS, "size")][0] * mul, seed=seed)
    if k == "growl":
        return C.growl(sr=sr, size=0.5, aggression=0.7, pitch=90.0, dur=dur, seed=seed)
    if k == "howl":
        return C.howl(sr=sr, size=0.6, pitch=520.0, dur=max(dur, 1.5), seed=seed)
    if k == "whine":
        t = _t(dur)
        f0 = np.interp(t / dur, [0, 0.35, 1], [600, 1100, 800]) * (1 + 0.03 * np.sin(TWO_PI * 6.0 * t))
        y = C.mammal_call(f0, dur, 1, 0.08, formants=0.5, noise=0.04, seed=seed)
        return _fin(y, sr)
    y = np.zeros(int(round((dur + 0.3) * KS)))
    if k == "pant":
        r = rate or 4.0
        for i in range(int(dur * r)):
            n = int(0.7 / r * KS)
            x = _bp(rng.normal(size=n), 2500 if i % 2 else 1800, 0.8) * np.sin(np.pi * np.arange(n) / n) ** 2
            _put(y, x, 0.05 + i / r, 1.0 if i % 2 else 0.7)
    else:
        r = rate or 3.5
        for i in range(int(dur * r)):
            tt = (i + rng.uniform(-0.1, 0.1)) / r + 0.05
            n = int(0.05 * KS)
            f = np.linspace(400, 900, n)
            b = np.sin(TWO_PI * np.cumsum(f) / KS) * np.exp(-np.arange(n) / (0.015 * KS))
            _put(y, b + 0.5 * _bp(rng.normal(size=n), 2200, 1.0) * np.exp(-np.arange(n) / (0.01 * KS)), tt, rng.uniform(0.7, 1.0))
    return _fin(y, sr)


CAT_KINDS = ("spit", "kitten", "fight")


@sfx("cat_voice", "Cat sounds absent elsewhere: spit (sharp hiss burst with a pop), kitten (short high mew), fight (rough rising yowl with hisses).",
     kind=("spit", " | ".join(CAT_KINDS)), dur=(2.5, "s (fight)"), seed=(0, "variation"))
def cat_voice(sr=DEFAULT_SR, kind="spit", dur=2.5, seed=0):
    k = _choice(kind, CAT_KINDS, "kind")
    rng = _rng(seed, 3)
    if k == "kitten":
        return C.meow(sr=sr, size=0.6, pitch=700.0, dur=0.45, seed=seed)
    if k == "spit":
        n = int(0.5 * KS)
        t = np.arange(n) / KS
        x = _bp(rng.normal(size=n), 5000, 0.7) * (np.exp(-t / 0.15) + 0.0)
        x[:int(0.004 * KS)] *= np.linspace(0, 1, int(0.004 * KS))
        pop = np.zeros(n)
        pop[:int(0.03 * KS)] = _damp(900, 0.006, 0.03) * 2
        return _fin(x + pop, sr)
    y = np.zeros(int(round((dur + 0.3) * KS)))
    d = dur * 0.55
    t = _t(d)
    f0 = np.interp(t / d, [0, 0.4, 0.8, 1], [380, 700, 950, 600]) * (1 + 0.02 * np.sin(TWO_PI * 5.0 * t))
    _put(y, C.mammal_call(f0, d, 5, 0.09, formants=0.8, noise=0.15, seed=seed), 0.05)
    for i in range(3):
        n = int(rng.uniform(0.2, 0.4) * KS)
        h = _bp(rng.normal(size=n), 4500, 0.7) * np.sin(np.pi * np.arange(n) / n) ** 1.5
        _put(y, h, 0.05 + d * 0.8 + 0.3 * i, 0.5)
    return _fin(y, sr)


# ------------------------------------------------------------------------------------------ 4. stomach
@sfx("stomach", "Stomach gurgling (borborygmi): power bursts at 100-500 Hz with a flutter, groups of ~400 Hz clicks, long 500-1700 Hz sounds, optional ~200 Hz whistling.",
     dur=(4.0, "s"), intensity=(0.6, "0..1 how many events"), whistle=(0.0, "0..1 level of the ~200 Hz whistling"), seed=(0, "variation"))
def stomach(sr=DEFAULT_SR, dur=4.0, intensity=0.6, whistle=0.0, seed=0):
    rng = _rng(seed, 4)
    y = np.zeros(int(round((dur + 0.5) * KS)))
    ev = 1 + int(np.clip(intensity, 0.0, 1.0) * dur * 1.2)
    for i in range(ev):
        t0 = rng.uniform(0.05, max(0.1, dur - 0.9))
        kind = 0 if i == 0 else int(rng.choice(3, p=[0.5, 0.25, 0.25]))
        if kind == 0:
            n = int(rng.uniform(0.3, 0.9) * KS)
            fl = 1.0 + 0.5 * np.sin(TWO_PI * rng.uniform(6, 14) * np.arange(n) / KS)
            x = _bp(rng.normal(size=n), 250, 0.7) * np.sin(np.pi * np.arange(n) / n) ** 2 * fl
            _put(y, x, t0, 1.0)
        elif kind == 1:
            t = t0
            for _ in range(int(rng.integers(2, 6))):
                _put(y, _damp(400.0 * rng.uniform(0.95, 1.05), 0.008), t, rng.uniform(0.25, 0.4))
                t += rng.uniform(0.04, 0.12)
        else:
            n = int(rng.uniform(0.5, 1.2) * KS)
            x = _bp(rng.normal(size=n), rng.uniform(500, 1700), 3.0) * np.sin(np.pi * np.arange(n) / n) ** 2
            _put(y, x, t0, 0.2)
    if whistle > 0:
        n = int(0.7 * KS)
        t = np.arange(n) / KS
        w = np.sin(TWO_PI * np.cumsum(200.0 * (1 + 0.01 * np.sin(TWO_PI * 5 * t))) / KS) + 0.3 * np.sin(TWO_PI * 400.0 * t)
        _put(y, w * np.sin(np.pi * np.arange(n) / n) ** 2, rng.uniform(0.2, max(0.3, dur - 0.8)), 0.4 * whistle)
    import soundsynth.filters as F
    y = F.lowpass(F.highpass(y, 50.0, KS), 1700.0, KS, order=2)
    return _fin(y, sr, hp=30.0)


# ------------------------------------------------------------------------------------------ 5. stadium
def _crowd_tex(n, f0, rng, voices=20):
    t = np.arange(n) / KS
    y = np.zeros(n)
    for _ in range(voices):
        f = f0 * rng.uniform(0.8, 1.25) * (1 + 0.015 * np.sin(TWO_PI * rng.uniform(3, 7) * t + rng.uniform(0, 6.3)))
        y += 2.0 * ((np.cumsum(f) / KS) % 1.0) - 1.0
    y = y / voices + 0.25 * rng.normal(size=n)
    y = _bp(y, 700, 1.0) + 0.7 * _bp(y, 1800, 1.5)
    return y / (np.max(np.abs(y)) + 1e-12)


STADIUM_KINDS = ("chant", "wave", "whistles", "drums")


def _kick(tune, rng):
    t = _t(0.35)
    f = tune * (0.6 + 0.4 * np.exp(-t / 0.03))
    return np.sin(TWO_PI * np.cumsum(f) / KS) * np.exp(-t / 0.1) + 0.2 * _bp(rng.normal(size=len(t)), 1500, 1.0) * np.exp(-t / 0.004)


@sfx("stadium", "Stadium crowd: chant (one shout a beat, call and response between two groups), wave (the roar swelling as the ola passes), whistles (crowd whistling), drums (ultras bass drums and cracks). Mono: the wave moves in time and brightness, not across the stereo field.",
     kind=("chant", " | ".join(STADIUM_KINDS)), bpm=(116.0, "chant / drums tempo 100-130"), bars=(4, "chant / drums bars"),
     dur=(8.0, "s (wave, whistles)"), laps=(1, "wave passes"), density=(10, "whistles"), seed=(0, "variation"))
def stadium(sr=DEFAULT_SR, kind="chant", bpm=116.0, bars=4, dur=8.0, laps=1, density=10, seed=0):
    k = _choice(kind, STADIUM_KINDS, "kind")
    rng = _rng(seed, 5)
    bpm = float(np.clip(bpm, 60.0, 180.0))
    beat = 60.0 / bpm
    bars = int(np.clip(bars, 1, 16))
    if k == "chant":
        n = int((bars * 4 * beat + 0.4) * KS)
        a, b = _crowd_tex(n, 170.0, rng), _crowd_tex(n, 215.0, rng)
        ea, eb = np.zeros(n), np.zeros(n)
        for i in range(bars * 4):
            ln = int(0.6 * beat * KS)
            w = _gate(ln, 0.03, 0.12) * rng.uniform(0.9, 1.0)
            i0 = int(i * beat * KS)
            (ea if (i % 4) < 2 else eb)[i0:i0 + ln] += w[:n - i0]
        y = a * ea + 1.1 * b * eb + 0.04 * _crowd_tex(n, 160.0, rng, 8)
    elif k == "wave":
        dur = float(np.clip(dur, 2.0, 30.0))
        n = int(dur * KS)
        t = np.arange(n) / KS
        laps = int(np.clip(laps, 1, 6))
        env = np.full(n, 0.2)
        for i in range(laps):
            env += np.exp(-0.5 * ((t - (i + 0.5) * dur / laps) / (dur / laps / 6.0)) ** 2)
        x = _crowd_tex(n, 190.0, rng, 28)
        y = (0.5 * C._lp(x, 900.0) + 0.5 * x * np.clip(env - 0.2, 0, 1)) * env
    elif k == "whistles":
        dur = float(np.clip(dur, 1.0, 30.0))
        y = np.zeros(int((dur + 1.2) * KS))
        for _ in range(int(np.clip(density, 1, 80))):
            ln = rng.uniform(0.25, 1.0)
            t = _t(ln)
            f = rng.uniform(2300, 3600) * (1 + 0.06 * np.sin(TWO_PI * rng.uniform(4, 8) * t) + rng.uniform(-0.1, 0.1) * t / ln)
            ph = np.cumsum(f) / KS
            x = (np.sin(TWO_PI * ph) + 0.1 * np.sin(TWO_PI * 2 * ph)) * _gate(len(t), 0.03, 0.05)
            _put(y, x, rng.uniform(0, dur - 0.1), rng.uniform(0.4, 1.0))
    else:
        n = int((bars * 4 * beat + 1.0) * KS)
        y = np.zeros(n)
        for d in range(4):
            tune, jit = 85.0 * rng.uniform(0.92, 1.08), rng.uniform(-0.008, 0.008, 12)
            for bar in range(bars):
                for j, p in enumerate((0, 1, 1.5, 2, 3, 3.5)):
                    _put(y, _kick(tune, rng), (bar * 4 + p) * beat + jit[j % 12] + 0.02, 1.0 if p % 1 == 0 else 0.7)
                for p in (0.75, 2.75):
                    c = _bp(rng.normal(size=int(0.1 * KS)), 2200, 0.8) * np.exp(-np.arange(int(0.1 * KS)) / (0.025 * KS))
                    _put(y, c, (bar * 4 + p) * beat + rng.uniform(-0.008, 0.008) + 0.02, 0.35)
        ir = rng.normal(size=int(0.6 * KS)) * np.exp(-np.arange(int(0.6 * KS)) / (0.2 * KS))
        y = y + 0.25 * _sig.fftconvolve(y, ir / np.sqrt(np.sum(ir ** 2)))[:n]
    return _fin(y, sr, hp=30.0)


# ------------------------------------------------------------------------------------------ 6. phone
def _pulses(pulses, on, off, tail=0.25, lead=0.02):
    n = int((lead + pulses * (on + off) + tail) * KS)
    d = np.zeros(n)
    for i in range(int(pulses)):
        a = int((lead + i * (on + off)) * KS)
        d[a:a + int(on * KS)] = 1.0
    return d


def _erm(d, fmax, up=0.07, dn=0.12):
    """Eccentric-mass motor: speed s follows the drive, frequency = fmax s, force ~ s^2."""
    s = _follow(d, _alpha(up), _alpha(dn))
    ph = TWO_PI * np.cumsum(fmax * s) / KS
    return s, s * s * (np.sin(ph) + 0.3 * np.sin(2 * ph)), ph


@sfx("phone_vibration", "Phone vibration motor buzzing on a table: lra (linear resonant actuator, a sine at its resonance with ring-up and ring-down) or erm (eccentric mass: speed, and so frequency, follows the drive), plus the table rattle.",
     kind=("lra", "lra | erm"), freq=(230.0, "Hz: LRA resonance (typical 230 +-10 %, 50-300) or ERM full-drive speed (100-200)"),
     pulses=(2, "buzzes"), on=(0.3, "s per buzz"), off=(0.15, "s between buzzes"), table=(0.5, "0..1 table rattle"), seed=(0, "variation"))
def phone_vibration(sr=DEFAULT_SR, kind="lra", freq=230.0, pulses=2, on=0.3, off=0.15, table=0.5, seed=0):
    k = _choice(kind, ("lra", "erm"), "kind")
    rng = _rng(seed, 6)
    d = _pulses(int(np.clip(pulses, 1, 8)), float(np.clip(on, 0.03, 2.0)), float(np.clip(off, 0.03, 2.0)))
    nz = rng.normal(size=len(d))
    f = float(np.clip(freq, 40.0, 320.0))
    if k == "lra":
        a = _follow(d, _alpha(0.02), _alpha(0.035))
        ph = TWO_PI * f * np.arange(len(d)) / KS
        x, amp = a * np.sin(ph), a
    else:
        s, x, ph = _erm(d, f)
        amp = s * s
    rattle = _bp(nz, 1800.0, 0.8) * amp * amp * np.maximum(0.0, np.sin(ph + 0.6)) ** 8
    y = x + 0.6 * float(np.clip(table, 0.0, 1.0)) * rattle * 3.0
    return _fin(y, sr, hp=25.0)


CHIMES = ("ding", "rise", "pluck", "pop")


@sfx("phone_chime", "Smartphone notification chimes, generic modern tones (none copies a ringtone): ding (soft bell), rise (two rising notes), pluck (three falling plucks), pop (two soft blips).",
     kind=("ding", " | ".join(CHIMES)), pitch=(988.0, "Hz of the main note"), seed=(0, "variation"))
def phone_chime(sr=DEFAULT_SR, kind="ding", pitch=988.0, seed=0):
    k = _choice(kind, CHIMES, "kind")
    p = float(np.clip(pitch, 200.0, 2500.0))
    y = np.zeros(int(0.9 * KS))

    def note(f, tau, g=1.0, t0=0.0, parts=(1.0, 0.35, 0.1)):
        t = _t(6 * tau)
        x = sum(a * np.sin(TWO_PI * f * (i + 1) * t) for i, a in enumerate(parts)) * np.exp(-t / tau) * np.minimum(1.0, t / 0.003)
        _put(y, x, t0, g)

    if k == "ding":
        note(p, 0.18, parts=(1.0, 0.2, 0.0))
        note(p * 2.0, 0.09, 0.3, parts=(1.0,))
    elif k == "rise":
        note(p, 0.1, parts=(1.0, 0.2))
        note(p * 1.5, 0.2, 0.9, 0.11, parts=(1.0, 0.2))
    elif k == "pluck":
        for i, r in enumerate((1.0, 0.75, 0.5)):
            note(p * r, 0.07, 1.0 - 0.2 * i, 0.09 * i, parts=(1.0, 0.5, 0.2))
    else:
        note(p, 0.03, parts=(1.0,))
        note(p * 1.26, 0.04, 0.8, 0.07, parts=(1.0,))
    return _fin(y[:int(np.argmax(np.cumsum(np.abs(y)) >= np.sum(np.abs(y)) * 0.9999)) + int(0.05 * KS)], sr)


@sfx("touch_tap", "Touchscreen keyboard tap: a very short soft tick with a faint haptic thump.",
     pitch=(1800.0, "Hz of the tick"), thump=(0.4, "0..1 haptic thump"), seed=(0, "variation"))
def touch_tap(sr=DEFAULT_SR, pitch=1800.0, thump=0.4, seed=0):
    rng = _rng(seed, 7)
    t = _t(0.05)
    y = np.sin(TWO_PI * float(np.clip(pitch, 600.0, 4000.0)) * t) * np.exp(-t / 0.003)
    y += 0.5 * _bp(rng.normal(size=len(t)), 4000, 1.0) * np.exp(-t / 0.0015)
    y += float(np.clip(thump, 0.0, 1.0)) * 0.8 * np.sin(TWO_PI * 150.0 * t) * np.exp(-t / 0.012)
    return _fin(y, sr, hp=40.0, fade=1.0)


# ------------------------------------------------------------------------------------------ 7. gaming
GAME_KINDS = ("button", "trigger", "rumble", "cartridge", "power_on", "disc_spin", "tray", "floppy")


def _click(f, tau, rng, g=1.0):
    t = _t(8 * tau)
    return g * (_damp(f, tau) + 0.3 * rng.normal(size=len(t)) * np.exp(-t / (tau * 0.3)))


@sfx("gaming", "Console and PC gaming sounds: button (rubber dome press and release), trigger (travel and stop), rumble (two eccentric-mass motors, ~35 and ~90 Hz), "
     "cartridge (slide, thunk, contact click), power_on (relay and a generic rising chime), disc_spin (CD/DVD spin-up whine), tray (drive tray motor), floppy (head stepping then reading).",
     kind=("button", " | ".join(GAME_KINDS)), heavy=(35.0, "rumble: big motor Hz (20-50)"), light=(90.0, "rumble: small motor Hz (60-100)"),
     rpm=(8000.0, "disc_spin: final speed (rpm), its fundamental is rpm / 60"), steps=(24, "floppy: head steps"), step_ms=(3.0, "floppy: ms per step"),
     read=(0.6, "floppy: s of reading after the seek"), dur=(1.2, "s (rumble, disc_spin)"), seed=(0, "variation"))
def gaming(sr=DEFAULT_SR, kind="button", heavy=35.0, light=90.0, rpm=8000.0, steps=24, step_ms=3.0, read=0.6, dur=1.2, seed=0):
    k = _choice(kind, GAME_KINDS, "kind")
    rng = _rng(seed, 8)
    hp = 25.0
    if k == "button":
        y = np.zeros(int(0.3 * KS))
        _put(y, _click([2200, 3600], 0.003, rng), 0.0)
        _put(y, _damp(180, 0.012), 0.0, 0.8)
        _put(y, _click([2800, 4200], 0.002, rng, 0.6), 0.09)
    elif k == "trigger":
        n = int(0.09 * KS)
        r = np.linspace(0, 1, n)
        slide = _bp(rng.normal(size=n), 1200 + 1500 * r, 1.0) * r
        y = np.zeros(int(0.3 * KS))
        _put(y, slide * 0.6, 0.0)
        _put(y, _click([1500, 2600], 0.004, rng), 0.09)
        _put(y, _damp(140, 0.015), 0.09, 0.7)
        _put(y, 0.2 * _damp(6200, 0.01), 0.1)
    elif k == "rumble":
        dur = float(np.clip(dur, 0.3, 6.0))
        n = int(dur * KS)
        t = np.arange(n) / KS
        dh = ((t > 0.05) & (t < dur * 0.75)).astype(float)
        dl = ((t > dur * 0.25) & (t < dur * 0.85)).astype(float)
        _, xh, _ = _erm(dh, float(np.clip(heavy, 15.0, 60.0)), 0.12, 0.2)
        sl, xl, pl = _erm(dl, float(np.clip(light, 50.0, 130.0)), 0.06, 0.1)
        y = xh + 0.6 * xl + 0.12 * _bp(rng.normal(size=n), 300, 1.0) * np.abs(xh + xl)
        hp = 8.0
    elif k == "cartridge":
        y = np.zeros(int(0.8 * KS))
        n = int(0.28 * KS)
        r = np.linspace(0, 1, n)
        _put(y, _bp(rng.normal(size=n), 1000 + 1500 * r, 1.2) * (0.3 + 0.7 * r) * _gate(n, 0.03, 0.02) * 0.6, 0.02)
        _put(y, _damp([110, 400], 0.02) * 1.5 + 0.4 * rng.normal(size=int(0.16 * KS)) * np.exp(-_t(0.16) / 0.003), 0.31)
        _put(y, _damp(2800, 0.004) * 0.5, 0.36)
    elif k == "power_on":
        y = np.zeros(int(1.0 * KS))
        _put(y, _click([1800, 900], 0.004, rng), 0.0)
        for i, f in enumerate((523.25, 659.25, 783.99, 1046.5)):
            t = _t(0.3)
            x = (np.sin(TWO_PI * f * t) + 0.3 * np.sin(TWO_PI * 2 * f * t)) * np.exp(-t / 0.1) * np.minimum(1, t / 0.004)
            _put(y, x, 0.12 + 0.09 * i, 0.5)
    elif k == "disc_spin":
        dur = float(np.clip(dur, 0.5, 8.0))
        n = int(dur * KS)
        t = np.arange(n) / KS
        r = float(np.clip(rpm, 600.0, 12000.0)) * (1 - np.exp(-t / (dur * 0.3)))
        ph = TWO_PI * np.cumsum(r / 60.0) / KS
        w = (r / np.max(r)) ** 2
        y = sum(np.sin(h * ph) / h for h in range(1, 7)) * w
        y = y + 0.5 * _bp(rng.normal(size=n), 1500, 0.6) * w
        for tt in np.cumsum(rng.exponential(0.12, 12)):
            if tt < dur - 0.05:
                _put(y, _damp(1200, 0.003, 0.02) * 0.4, tt)
        hp = 30.0
    elif k == "tray":
        n = int(0.9 * KS)
        t = np.arange(n) / KS
        s = np.clip(np.minimum(t / 0.15, (0.75 - t) / 0.15), 0, 1)
        ph = TWO_PI * np.cumsum(250 + 450 * s) / KS
        y = (np.sin(ph) + 0.4 * np.sin(2 * ph)) * s * 0.5 + 0.5 * _bp(rng.normal(size=n), 900, 0.8) * s
        y = np.concatenate((y, np.zeros(int(0.2 * KS))))
        _put(y, _damp([160, 600], 0.012) * 1.2, 0.76)
    else:
        step = float(np.clip(step_ms, 2.0, 12.0)) * 1e-3
        ns = int(np.clip(steps, 1, 80))
        y = np.zeros(int((0.05 + ns * step + max(read, 0.0) + 0.2) * KS))
        for i in range(ns):
            m = int(0.01 * KS)
            tick = _damp(1500, 0.0012, 0.01)[:m] + 0.5 * rng.normal(size=m) * np.exp(-np.arange(m) / (0.0008 * KS)) + 0.5 * _damp(220, 0.004, 0.01)[:m]
            _put(y, tick, 0.05 + i * step)
        if read > 0:
            n = int(read * KS)
            t = np.arange(n) / KS
            g = 0.5 + 0.5 * np.sin(TWO_PI * 5.0 * t)
            x = _bp(rng.normal(size=n), 2500, 0.7) * (0.3 + 0.7 * g) * _gate(n, 0.02, 0.05) * 0.3
            _put(y, x + 0.2 * _bp(rng.normal(size=n), 200, 1.0), 0.05 + ns * step)
        hp = 60.0
    return _fin(y, sr, hp=hp)
