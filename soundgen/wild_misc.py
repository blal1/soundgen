"""Reptiles, the sky and space, and the odd weapons.

Lizards (scurry, hiss), the tokay gecko's "to-kay", the iguana's hiss and tail, the alligator's bellow and its water dance;
a meteor (electrophonic crackle heard with the light, the boom long after), a meteorite impact sized by its energy, with
the crater's ejecta; VLF radio (whistlers on the t = D / sqrt(f) law, chorus, sferics and tweeks); designed beds for space
(solar wind, Saturn, Jupiter; Mars and Venus as heard by landers' microphones; Uranus and Neptune as plasma-wave radio); blowgun, boomerang, nunchaku, bolas, harpoon and a ship's black-powder broadside.

What no ear hears directly (a meteor's hiss, radio, the solar wind, planets) is designed, and each description says so.
Kernels at 48 kHz (`foley.P`), finished by `melee._fin`. Sources: ``research/SOURCES.md``. Nothing has been listened to:
see tests/test_wild_misc.py for what was measured.
"""
from __future__ import annotations

import math

import numpy as np

from . import contact as K
from . import creatures as C
from . import fauna as FA
from . import foley as FO
from . import geo as GE
from . import melee as ME
from . import ordnance as OR
from . import wildlife as WL
from .core import DEFAULT_SR
from .fdstring import twang
from .foley import C_AIR, P, _n, _nm
from .matter import _tvbp
from .melee import _fin, _put, whirl
from .physical import ambience as amb
from .physical import modal
from .sfx import REGISTRY, sfx

G = 9.81
TWO_PI = 2.0 * math.pi
_add = FO._put                      # no fades: for grains placed by the hundred


def _rng(seed, salt=0):
    return np.random.default_rng([abs(int(seed)), 9700 + salt])


def _gate(n, a=0.01, r=0.02):
    e = np.ones(n)
    na, nr = max(2, min(n // 2, _n(a))), max(2, min(n // 2, _n(r)))
    e[:na] = np.sin(0.5 * np.pi * np.arange(na) / na) ** 2
    e[-nr:] *= np.cos(0.5 * np.pi * np.arange(1, nr + 1) / nr) ** 2
    return e


def _grain(rng, fc, q, ms):
    """A short band of noise dying in ``ms``."""
    m = _n(4.0 * ms * 1e-3)
    return amb.bp(rng.uniform(-1, 1, m), fc, q) * np.exp(-np.arange(m) / (ms * 1e-3 * P)) * _gate(m, 0.0003, 0.001)


def heard(x, pos, c=C_AIR):
    """A source moving along ``pos`` (n, 2) m, the listener at the origin: what is emitted at t is heard at t + r / c, at 1 / r
    (r held at 1 m or more). Output time 0 = emission of the first sample."""
    r = np.maximum(np.hypot(pos[:, 0], pos[:, 1]), 1.0)
    ta = np.arange(len(x)) / P + r / c
    t = np.arange(int(math.ceil(ta[-1] * P)) + 1) / P
    return np.interp(t, ta, x, left=0.0, right=0.0) / np.interp(t, ta, r)


# =============================================================================================
# REPTILES
# =============================================================================================
LIZARD_KINDS = ("scurry", "hiss", "tokay", "iguana_hiss", "iguana_tail")
LIZARD_GROUNDS = ("leaves", "sand", "rock")
STRIDE_HZ = 12.0                    # sprint stride frequency of a small lizard
# tokay: rattle pulses per s and its length, call period, "to" and "kay" length, the gap between them
TOKAY = dict(rattle_hz=16.0, rattle_s=0.5, period=1.2, to=0.12, gap=0.06, kay=0.22)


def scurry_plan(dur, stride, rng):
    """Footfall times: dashes of 0.25-0.7 s, two footfalls per stride (diagonal pairs), pauses of 0.4-1.2 s."""
    out, t = [], 0.05
    while t < dur - 0.1:
        end = min(t + rng.uniform(0.25, 0.7), dur - 0.05)
        k = t
        while k < end:
            out.append(k)
            k += 1.0 / (2.0 * stride) * (1.0 + 0.06 * rng.standard_normal())
        t = end + rng.uniform(0.4, 1.2)
    return np.array(out)


def tokay_plan(calls):
    """Onsets of the syllables after the rattle: to, kay, to, kay ..."""
    t0 = TOKAY["rattle_s"] + 0.35
    on = []
    for i in range(int(calls)):
        a = t0 + i * TOKAY["period"]
        on += [a, a + TOKAY["to"] + TOKAY["gap"]]
    return np.array(on)


def _footfall(ground, rng, seed):
    if ground == "rock":
        return FA._claw(seed)
    if ground == "sand":
        return _grain(rng, rng.uniform(1200, 2000), 0.8, 4.0)
    y = np.zeros(_n(0.03))                                  # dry leaf crackle: three snaps within 10 ms
    for _ in range(3):
        _add(y, _grain(rng, rng.uniform(2500, 6000), 2.0, rng.uniform(1.0, 2.5)), rng.uniform(0.0, 0.01))
    return y


@sfx("lizard", "Lizards: scurry (a sprint over leaves, sand or rock, two footfalls per stride, in dashes and pauses), hiss (a small "
     "lizard's sharp exhale), tokay (the tokay gecko: a chuckling rattle, then 'to-kay' calls 1.2 s apart, fading), iguana_hiss "
     "(a long forced exhale), iguana_tail (the tail whipped through the air, the slap on its target).",
     kind=("scurry", " | ".join(LIZARD_KINDS)), ground=("leaves", "scurry: " + " | ".join(LIZARD_GROUNDS)),
     stride=(STRIDE_HZ, "scurry: strides per second"), calls=(6, "tokay: to-kay calls, 2..12"), dur=(3.0, "scurry: s"),
     target=("flesh", "iguana_tail: flesh | wood"), seed=(0, "variation"))
def lizard(sr=DEFAULT_SR, kind="scurry", ground="leaves", stride=STRIDE_HZ, calls=6, dur=3.0, target="flesh", seed=0):
    k = C._choice(kind, LIZARD_KINDS, "kind")
    rng = _rng(seed, 1)
    s = int(seed)
    if k == "scurry":
        g = C._choice(ground, LIZARD_GROUNDS, "ground")
        d = float(np.clip(dur, 0.5, 30.0))
        y = np.zeros(_n(d + 0.2))
        for i, t in enumerate(scurry_plan(d, float(np.clip(stride, 3.0, 25.0)), rng)):
            _add(y, _nm(_footfall(g, rng, s + i)), t, rng.uniform(0.5, 1.0))
        return _fin(amb.hip(y, 150.0), sr, 0.6, fade=0.005, tail=0.05)
    if k == "hiss":
        return _fin(_nm(C.hiss(sr=P, kind="cat", size=0.6, dur=0.35, seed=s)), sr, 0.6, fade=0.002, tail=0.05)
    if k == "iguana_hiss":
        return _fin(_nm(C.hiss(sr=P, kind="snake", size=1.4, dur=0.8, seed=s)), sr, 0.6, fade=0.005, tail=0.08)
    if k == "iguana_tail":
        m = _n(0.25)                                        # tip to 10 m/s and back, 3 cm across: tone near 70 Hz, and the swish
        v = 10.0 * np.sin(np.pi * np.arange(m) / m) ** 2 + 0.5
        sw = _nm(modal.aeolian_tone(v, 0.03, m / P, rng, "loq")[:m]) * (v / 10.0) ** 3
        sw = sw + 0.4 * _nm(amb.bp(rng.uniform(-1, 1, m), 900.0, 0.7)) * (v / 10.0) ** 3
        y = np.zeros(m + _n(0.7))
        _put(y, sw, 0.0, 0.5)
        tg = ME._target(target)
        _put(y, ME._hit(tg, "sy_stick", 1.0, FO._TARGET_MS[tg][0], 0.7, rng)[:_n(0.6)], 0.17, 1.0)
        return _fin(y, sr, 0.8, fade=0.005, tail=0.05)
    n = int(np.clip(calls, 2, 12))                          # tokay
    on = tokay_plan(n)
    y = np.zeros(_n(on[-1] + 0.6))
    rt = np.arange(0.05, TOKAY["rattle_s"], 1.0 / TOKAY["rattle_hz"])
    for i, t in enumerate(rt):
        _put(y, WL._voice([(0, 420), (1, 380)], 0.03, complexity=3, tract=0.04, formants=0.6, noise=0.3, seed=s + i), t, 0.35)
    for i, t in enumerate(on):
        g = 1.0 - 0.4 * (i // 2) / max(n - 1, 1)
        pts, d = ([(0, 560), (0.6, 700), (1, 660)], TOKAY["to"]) if i % 2 == 0 else ([(0, 640), (0.3, 610), (1, 430)], TOKAY["kay"])
        _put(y, WL._voice(pts, d, complexity=2, tract=0.04, formants=0.7, noise=0.15, seed=s + 50 + i), t, g)
    return _fin(y, sr, 0.7, fade=0.005, tail=0.05)


BELLOW_F0, BELLOW_S = 30.0, 1.6     # Hz, s
INFRA_HZ = 10.0                     # the infrasonic part of the bellow: it is what makes the water dance


def dance_plan(n_drops, t0, dur, rng):
    """(launch, landing) of drops thrown off the back on the crests of the INFRA_HZ vibration, 0.2-0.6 m/s up."""
    crests = t0 + np.arange(0.0, dur, 1.0 / INFRA_HZ)
    up = crests[rng.integers(0, len(crests), int(n_drops))]
    return up, up + 2.0 * rng.uniform(0.2, 0.6, len(up)) / G


@sfx("alligator", "Alligator bellowing: a bout of long low bellows (glottal pulses near 30 Hz through a long tract) and the water "
     "dance on its back: drops thrown up on each crest of its ~10 Hz infrasound, landing as plinks. The infrasound itself is "
     "not rendered: it is below hearing; only what it does to the water is.",
     bellows=(3, "bellows in the bout, 1..7"), gap=(3.0, "s between bellows (a real bout leaves about 10 s)"),
     size=(1.0, "body scale: bigger = lower"), dance=(1.0, "0..2 water dance (0 = on land)"), seed=(0, "variation"))
def alligator(sr=DEFAULT_SR, bellows=3, gap=3.0, size=1.0, dance=1.0, seed=0):
    rng = _rng(seed, 2)
    s, nb = int(seed), int(np.clip(bellows, 1, 7))
    sz, gp, dn = float(np.clip(size, 0.5, 2.0)), float(np.clip(gap, 0.5, 15.0)), float(np.clip(dance, 0.0, 2.0))
    f0 = BELLOW_F0 / sz
    drops = [_nm(np.asarray(REGISTRY["drip"]["fn"](sr=P, size=0.2 + 0.1 * i, bubbles=4.0, seed=s + i), float)) for i in range(4)] if dn else []
    y = np.zeros(_n(nb * (BELLOW_S + gp) + 1.0))
    for b in range(nb):
        t0 = 0.1 + b * (BELLOW_S + gp)
        v = WL._voice([(0, 0.9 * f0), (0.2, 1.05 * f0), (1, 0.92 * f0)], BELLOW_S, complexity=2, tract=0.6 * sz, formants=0.7, noise=0.1, seed=s + b)
        _put(y, amb.lop(v, 900.0), t0, 1.0)
        if dn:
            for i, (up, down) in enumerate(zip(*dance_plan(60 * dn, t0, BELLOW_S, rng))):
                _add(y, drops[i % 4], down, 0.2 * rng.uniform(0.3, 1.0))
    return _fin(y, sr, 0.8, fade=0.01, tail=0.1)


# =============================================================================================
# METEORS
# =============================================================================================
METEOR_KINDS = ("electrophonic", "hiss", "boom", "bolide")


def meteor_boom_period(diameter, speed, altitude, c=C_AIR):
    """Period in s of the boom of a meteor's line blast at the ground, weak-shock theory: blast radius R0 = M d,
    tau = 2.81 R0 / c x 0.562 (altitude / R0)^(1/4)."""
    r0 = max(float(speed) / c * float(diameter), 1e-3)
    return 2.81 * 0.562 * r0 / c * (float(altitude) / r0) ** 0.25


def boom_relevant(diameter, altitude):
    """A boom reaches the ground only from a body that survives deep: 5 cm or more, below 60 km."""
    return diameter >= 0.05 and altitude <= 60e3


def _light(n):
    """Light curve of the trail: rising, a flare at 80 %, out."""
    u = np.arange(n) / n
    return _nm(u ** 2 * np.sqrt(1.0 - u) + 0.6 * np.exp(-((u - 0.8) / 0.05) ** 2))


def _electrophonic(n, rng):
    """VLF radio turned to sound by things near the listener: pops at up to 80 a second and a sizzle, with the light."""
    L = _light(n)
    y = 0.25 * amb.bp(rng.uniform(-1, 1, n), 3000.0, 0.7) * L
    for t in np.flatnonzero(rng.random(n) < 80.0 * L / P):
        _add(y, _grain(rng, rng.uniform(1500, 5000), 1.0, rng.uniform(0.3, 1.2)), t / P, rng.uniform(0.3, 1.0))
    return y


def _entry_hiss(n, rng):
    """Designed: the screen's hypersonic tear, a falling band of noise over a low roar, swelling with the light."""
    L = _light(n)
    fc = np.geomspace(3000.0, 700.0, n)
    tear = _tvbp(rng.uniform(-1, 1, n), fc, 1.2)
    return (_nm(amb.lop(tear, 4000.0)) + 0.6 * _nm(amb.lop(rng.uniform(-1, 1, n), 150.0))) * L


def _meteor_boom(diameter, speed, altitude, rng):
    tau = float(np.clip(meteor_boom_period(diameter, speed, altitude), 0.005, 2.0))
    b = FO.n_wave(trans_ms=tau * 1e3, height_ms=10.0, reflect=1.0, rise_ms=3.0)
    y = np.zeros(len(b) + _n(3.0))
    y[:len(b)] = b
    for k in range(5):                                      # multipath through the layered air
        _put(y, amb.lop(b, 800.0 / (k + 1)), rng.uniform(0.1, 0.5) * (k + 1), 0.5 / (k + 1))
    return amb.lop(y, 2000.0)


@sfx("meteor", "A meteor: electrophonic (the crackle and sizzle some hear at the same moment as the light: radio turned to sound "
     "near the listener), hiss (DESIGNED: the film convention of a hypersonic tear; no sound travels that fast to the ground), "
     "boom (the line blast at the ground, its period from size, speed and altitude), bolide (all three; the boom only when the "
     "body is 5 cm or more and comes below 60 km).",
     kind=("bolide", " | ".join(METEOR_KINDS)), diameter=(0.3, "m"), speed=(20000.0, "m/s"), altitude=(30000.0, "m of the boom's source"),
     flight=(3.0, "s of light"), gap=(2.0, "bolide: s from the light to the boom; -1 = the real altitude / c (about 90 s at 30 km)"),
     seed=(0, "variation"))
def meteor(sr=DEFAULT_SR, kind="bolide", diameter=0.3, speed=20000.0, altitude=30000.0, flight=3.0, gap=2.0, seed=0):
    k = C._choice(kind, METEOR_KINDS, "kind")
    rng = _rng(seed, 3)
    d, v, h = float(np.clip(diameter, 0.001, 20.0)), float(np.clip(speed, 11000.0, 72000.0)), float(np.clip(altitude, 10e3, 120e3))
    n = _n(float(np.clip(flight, 0.3, 15.0)))
    if k == "boom":
        return _fin(_meteor_boom(d, v, h, rng), sr, 0.8, fade=0.002, tail=0.3)
    if k == "electrophonic":
        return _fin(_electrophonic(n, rng), sr, 0.6, fade=0.01, tail=0.05)
    if k == "hiss":
        return _fin(_entry_hiss(n, rng), sr, 0.7, fade=0.02, tail=0.1)
    y = 0.6 * _nm(_entry_hiss(n, rng)) + 0.5 * _nm(_electrophonic(n, rng))
    if boom_relevant(d, h):
        g = h / C_AIR if gap < 0 else float(np.clip(gap, 0.0, 600.0))
        z = np.zeros(n + _n(g + 4.5))
        z[:n] = y
        _put(z, _nm(_meteor_boom(d, v, h, rng)), n / P + g, 1.0)
        y = z
    return _fin(y, sr, 0.8, fade=0.02, tail=0.3)


def crater_diameter(energy_j):
    """Rim diameter in m of a simple crater from the impact energy in J: 0.019 E^0.29 (about 1.2 km for 4e16 J)."""
    return 0.019 * float(energy_j) ** 0.29


def ejecta_span(diameter):
    """Seconds over which the ejecta land: launched at up to sqrt(g D), at 45 degrees."""
    return math.sqrt(2.0) * math.sqrt(G * diameter) / G


@sfx("meteorite_impact", "A meteorite landing at a distance, by mass and speed: below 2 km/s a thud into the ground; faster, the "
     "impact behaves as an explosion of the same energy (0.5 m v^2 in TNT). Then the crater's ejecta pattering down over "
     "sqrt(2 D / g) s, D = 0.019 E^0.29.",
     mass=(100.0, "kg"), speed=(3000.0, "m/s at the ground (small stones arrive at 100-300 m/s, slowed by the air)"),
     distance=(500.0, "m"), seed=(0, "variation"))
def meteorite_impact(sr=DEFAULT_SR, mass=100.0, speed=3000.0, distance=500.0, seed=0):
    rng = _rng(seed, 4)
    m, v, r = float(np.clip(mass, 0.01, 1e7)), float(np.clip(speed, 20.0, 40000.0)), float(np.clip(distance, 5.0, 20000.0))
    e = 0.5 * m * v * v
    D = crater_diameter(e)
    span = ejecta_span(D)
    y = np.zeros(_n(span + 6.0))
    if v >= 2000.0:
        parts = OR._boom(e / 4.184e6, r, rng, fireball=0.3, ground=True)
        for x, t, g in parts:
            _put(y, x, t, g)
        t0 = parts[0][1]
        pk = float(np.max(np.abs(y))) + 1e-12
    else:
        t0, pk = 0.0, 1.0
        _, f = GE.boulder(min(m, 1e4), min(v, 300.0))
        GE._grain(y, 0.0, max(f, 25.0), 1.0, rng, n=5)
        _put(y, _nm(amb.lop(rng.uniform(-1, 1, _n(0.15)), 120.0)) * np.exp(-np.arange(_n(0.15)) / (0.03 * P)), 0.0, 1.0)
    z = np.zeros(len(y))
    for _ in range(int(np.clip(30.0 * D, 8, 400))):
        size = min(0.03 * D * (rng.pareto(2.0) + 0.2), 2.0)
        vf = math.sqrt(G * D) * rng.uniform(0.3, 1.0)
        lev, f = GE.boulder(2600.0 * size ** 3, vf)
        GE._grain(z, t0 + 0.05 + span * (vf / math.sqrt(G * D)) ** 2, f, lev, rng)
    y = y + amb.lop(z, 3000.0) / (float(np.max(np.abs(z))) + 1e-12) * 0.25 * pk
    return _fin(y, sr, 0.85, fade=0.002, tail=0.3)


# =============================================================================================
# RADIO AND SPACE
# =============================================================================================
VLF_KINDS = ("whistler", "chorus", "sferics", "mix")
WHISTLER_D = 40.0                   # dispersion, s^(1/2)
WHISTLER_BAND = (1000.0, 8000.0)    # Hz
WHISTLER_T0 = 0.2                   # s: the sferic that launches it
TWEEK_FC = 1760.0                   # Hz: cutoff of the earth-ionosphere waveguide, c / 2h for h = 85 km


def whistler_freq(tau, D=WHISTLER_D):
    """Frequency arriving tau s after the lightning: t = D / sqrt(f)."""
    return (D / np.asarray(tau, float)) ** 2


def _whistler(y, t0, D, g, rng, band=WHISTLER_BAND):
    lo, hi = band
    a, b = D / math.sqrt(hi), D / math.sqrt(lo)
    i0, i1 = _n(t0 + a), min(_n(t0 + b), len(y))
    if i1 <= i0:
        return
    tau = np.arange(i0, i1) / P - t0
    ph = TWO_PI * D * D * (1.0 / a - 1.0 / tau)             # integral of (D / tau)^2
    u = (tau - a) / (b - a)
    env = np.sin(np.pi * np.clip(u, 0, 1)) ** 0.7 * (1.0 + 0.2 * rng.standard_normal(len(u)).cumsum() / np.sqrt(len(u)))
    y[i0:i1] += g * np.sin(ph + 0.3 * rng.standard_normal()) * env * _gate(i1 - i0, 0.005, 0.05)


def _sferic(y, t, g, rng):
    """A click from lightning, with its tweek: f(t) = fc / sqrt(1 - (d / ct)^2) after the click, d 1000-3000 km."""
    _add(y, _grain(rng, 4000.0, 0.5, 0.15), t, g)
    dc = rng.uniform(1e6, 3e6) / 3e8
    tt = dc + np.arange(_n(0.04)) / P + 1e-5
    f = TWEEK_FC / np.sqrt(1.0 - (dc / tt) ** 2)
    m = int(np.argmax(f < 0.45 * P))
    f = np.minimum(f, 0.45 * P)
    tw = np.sin(TWO_PI * np.cumsum(f) / P) * np.exp(-(tt - dc) / 0.012) * (np.arange(len(f)) >= m)
    _add(y, tw * _gate(len(tw), 0.0005, 0.005), t, 0.4 * g * rng.uniform(0.2, 1.0))


def chorus_plan(dur, rate, rng):
    """Rising elements: (start, f1, f2, length), f1 1.2-2.5 kHz, rising 4-12 kHz/s for 0.1-0.35 s, kept below 5 kHz."""
    out, t = [], 0.05
    while True:
        t += rng.exponential(1.0 / rate)
        if t > dur - 0.4:
            return out
        f1, k, L = rng.uniform(1200, 2500), rng.uniform(4000, 12000), rng.uniform(0.1, 0.35)
        L = min(L, (5000.0 - f1) / k)
        out.append((t, f1, f1 + k * L, L))


def _chorus(y, dur, rate, rng, g=1.0):
    for t, f1, f2, L in chorus_plan(dur, rate, rng):
        m = _n(L)
        f = np.linspace(f1, f2, m) * (1.0 + 0.004 * rng.standard_normal(m).cumsum() / np.sqrt(m))
        _add(y, np.sin(TWO_PI * np.cumsum(f) / P) * np.sin(np.pi * np.arange(m) / m) ** 2, t, g * rng.uniform(0.4, 1.0))


@sfx("vlf_radio", "Natural VLF radio heard on a receiver (an audio-frequency radio signal, not sound in air): whistler (a falling "
     "tone from 8 to 1 kHz, each frequency arriving D / sqrt(f) s after the lightning, with echoes at 3 D, 5 D), chorus (the "
     "'dawn chorus': rising chirps 1-5 kHz, bird-like), sferics (lightning clicks, each with its tweek ringing down to the "
     "1.76 kHz waveguide cutoff), mix (sferics, a whistler now and then, faint chorus).",
     kind=("whistler", " | ".join(VLF_KINDS)), dispersion=(WHISTLER_D, "s^1/2 (10-100: longer paths are larger)"),
     echoes=(2, "whistler: echoes at 3 D, 5 D ..., 0..4"), rate=(6.0, "chorus elements or sferics per s"), dur=(4.0, "s"),
     seed=(0, "variation"))
def vlf_radio(sr=DEFAULT_SR, kind="whistler", dispersion=WHISTLER_D, echoes=2, rate=6.0, dur=4.0, seed=0):
    k = C._choice(kind, VLF_KINDS, "kind")
    rng = _rng(seed, 5)
    D, d, r = float(np.clip(dispersion, 10.0, 100.0)), float(np.clip(dur, 1.0, 60.0)), float(np.clip(rate, 0.5, 40.0))
    y = np.zeros(_n(d))
    bed = 0.03 * amb.bp(rng.uniform(-1, 1, len(y)), 2500.0, 0.6)
    if k == "whistler":
        _sferic(y, WHISTLER_T0, 1.0, rng)
        for e in range(int(np.clip(echoes, 0, 4)) + 1):
            _whistler(y, WHISTLER_T0, (2 * e + 1) * D, 0.5 ** e, rng)
    elif k == "chorus":
        _chorus(y, d, r, rng)
    elif k == "sferics":
        for t in np.cumsum(rng.exponential(1.0 / r, int(3 * r * d) + 1)):
            if t < d - 0.1:
                _sferic(y, t, rng.uniform(0.2, 1.0), rng)
    else:
        for t in np.cumsum(rng.exponential(1.0 / r, int(3 * r * d) + 1)):
            if t < d - 0.1:
                _sferic(y, t, rng.uniform(0.1, 0.6), rng)
        for t in np.arange(0.3, d - 1.0, 3.0) + rng.uniform(0, 1.0):
            _sferic(y, t, 1.0, rng)
            _whistler(y, t, D * rng.uniform(0.8, 1.2), 0.6, rng)
        _chorus(y, d, 2.0, rng, 0.25)
    return _fin(y + bed, sr, 0.7, fade=0.01, tail=0.05)


SPACE_KINDS = ("solar_wind", "saturn", "jupiter", "mars", "venus", "uranus", "neptune")
KOLMOGOROV = -5.0 / 3.0             # power spectral slope of the solar wind's turbulence


def kolmogorov_noise(n, rng, slope=KOLMOGOROV, f0=40.0):
    """Noise whose power falls as f^slope above f0 (flat below)."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.fft.rfftfreq(n, 1.0 / P), f0)
    return np.fft.irfft(X * (f / f0) ** (slope / 2.0), n)


# Mars at the surface (CO2, ~6 hPa): sound measured by a rover microphone
MARS_C_LOW, MARS_C_HIGH = 237.7, 251.5      # m/s below the ~240 Hz CO2 relaxation / above 2 kHz (mid of 246-257)
MARS_RELAX_HZ = 240.0
MARS_ALPHA = ((3000.0, 0.21), (6000.0, 0.34), (11000.0, 0.43), (15000.0, 0.43))   # band start Hz -> alpha 1/m (amplitude)
MARS_SPREAD = 0.698                         # amplitude ~ r^-0.698 e^(-alpha r)
MARS_QUIET_DB = -20.0                       # the same source heard on Mars against Earth (impedance ~4.76 vs ~415)
MARS_WIND_BREAK = 200.0                     # Hz: slope break of the wind turbulence spectrum (most power under 300 Hz)
MARS_WIND_HIGH = -6.0                       # power slope above the break (design: the measured spectra fall steeply)
MARS_ROTOR = (84.0, 168.0)                  # Hz: the helicopter's blade-passing tone and its harmonic
MARS_ROTOR_DOPPLER = 0.015                  # +-1.5 % pitch swing as it moves
MARS_ROTOR_BEAT = 0.05                      # Hz: beating of the two rotors
MARS_SPARK = (30, 3.0, 300e-6, 3000.0, 15000.0, (6000.0, 12000.0))   # shots per burst, Hz, pulse s, band Hz, dips Hz
# Venus at the surface: the lander microphone's band, its peak, the wind it heard
VENUS_BAND, VENUS_PEAK, VENUS_WIND = (400.0, 2500.0), 1700.0, (0.35, 0.57)
# Plasma-wave receiver audio of the Uranus / Neptune flybys: 28 800 samples/s, 4 bits, automatic gain, packets of
# 1600 samples then a 128-sample gap (the packet flutter at 28800 / 1728 = 16.7 Hz); whistlers 50 Hz - 12 kHz
PWS_RATE, PWS_BITS, PWS_PACKET, PWS_GAP = 28800.0, 4, 1600, 128
PWS_WHISTLER_BAND = (50.0, 12000.0)


def mars_gain(f, r):
    """Amplitude factor of a sound of frequency f (Hz) heard r m away on Mars (1 at 1 m without absorption):
    r^-0.698 e^(-alpha(f) r), alpha by band from 3 kHz (none measured below: 0)."""
    f = np.asarray(f, float)
    a = np.zeros_like(f)
    for lo, al in MARS_ALPHA:
        a = np.where(f >= lo, al, a)
    return max(float(r), 0.1) ** -MARS_SPREAD * np.exp(-a * float(r))


def mars_propagate(x, r):
    """A sound sent r m across the Martian surface: frequency-dependent absorption (`mars_gain`) and the two
    speeds of sound (lows under the relaxation frequency at MARS_C_LOW, highs at MARS_C_HIGH: they arrive first)."""
    r = float(max(r, 0.1))
    lag = _n(r / MARS_C_LOW) + 1
    n = len(x) + lag
    m = 1 << int(math.ceil(math.log2(n)))
    X = np.fft.rfft(x, m)
    f = np.fft.rfftfreq(m, 1.0 / P)
    w = np.clip(np.log2(np.maximum(f, 1.0) / MARS_RELAX_HZ) + 0.5, 0.0, 1.0)     # one-octave crossover
    tau = (1.0 - w) * r / MARS_C_LOW + w * r / MARS_C_HIGH
    return np.fft.irfft(X * mars_gain(f, r) * np.exp(-2j * math.pi * f * tau), m)[:n]


def pws_chain(y):
    """The plasma-wave receiver's audio: band limited to its Nyquist, automatic gain (0.5 s), 4-bit samples held at
    28 800/s, and the packet gaps (128 of every 1728 samples silent, a 16.7 Hz flutter)."""
    from scipy.signal import butter, sosfilt
    y = sosfilt(butter(6, 0.45 * PWS_RATE, fs=P, output="sos"), y)
    env = np.sqrt(amb.lop(amb.lop(y * y, 2.0), 2.0) + 1e-12)
    y = np.clip(0.35 * y / env, -1.0, 1.0)
    k = np.floor(np.arange(len(y)) * PWS_RATE / P).astype(int)        # sample-and-hold at the receiver's rate
    q = 2 ** (PWS_BITS - 1) - 1
    held = np.round(y[np.searchsorted(k, k, side="left")] * q) / q
    held[(k % (PWS_PACKET + PWS_GAP)) >= PWS_PACKET] = 0.0
    return held


@sfx("space_bed", "DESIGNED sonification beds of space, in the manner of the published spacecraft sonifications (data mapped "
     "to sound, nothing heard there): solar_wind (turbulence with the solar wind's f^-5/3 spectrum, gusting, an optional CME "
     "shock front), saturn (its kilometric radio: narrow tones drifting in slow arcs, mapped to 200-1500 Hz), jupiter (its "
     "decametric radio: trains of short falling S-bursts and slow L-burst swells). Sound in air, synthesised from the measured "
     "numbers: mars (the wind's turbulence, mostly under 300 Hz, its slope breaking at 200 Hz; 20 dB quieter than the same "
     "source on Earth; optional helicopter at 84 + 168 Hz and laser-spark bursts, sent across the ground with the two speeds "
     "of sound and the frequency-dependent absorption), venus (lander wind 0.35-0.57 m/s in its microphone's 400-2500 Hz band). "
     "uranus / neptune are NOT air: plasma-wave (radio) signals of the flybys played as audio through the receiver's 4-bit, "
     "packet-gapped chain (16.7 Hz flutter): uranus plasma hiss and chorus, neptune whistlers 50 Hz - 12 kHz.",
     kind=("solar_wind", " | ".join(SPACE_KINDS)), dur=(10.0, "s"), shock=(0.0, "solar_wind: s at which a shock front passes (0 = none)"),
     ingenuity=(False, "mars: the helicopter flying (84 + 168 Hz, Doppler +-1.5 %, two-rotor beat)"),
     laser=(False, "mars: laser-spark bursts (30 shots at 3 Hz, ~300 us pulses 3-15 kHz)"),
     distance=(2.0, "mars: m from the laser target and the helicopter (0.5..50)"),
     seed=(0, "variation"))
def space_bed(sr=DEFAULT_SR, kind="solar_wind", dur=10.0, shock=0.0, ingenuity=False, laser=False, distance=2.0, seed=0):
    k = C._choice(kind, SPACE_KINDS, "kind")
    rng = _rng(seed, 6)
    d = float(np.clip(dur, 2.0, 120.0))
    n = _n(d)
    t = np.arange(n) / P
    slow = lambda hz: C._slow(n, rng, hz)
    if k in ("mars", "venus", "uranus", "neptune"):
        return _planet(k, sr, d, n, t, slow, rng, bool(ingenuity), bool(laser), float(np.clip(distance, 0.5, 50.0)))
    if k == "solar_wind":
        y = _nm(kolmogorov_noise(n, rng)) * np.exp(0.5 * slow(0.3))
        sh = float(shock)
        if 0.0 < sh < d:                                    # a density jump: louder, then relaxing
            y = y * (1.0 + 2.0 * (t >= sh) * np.exp(-np.maximum(t - sh, 0.0) / 3.0))
        return _fin(y, sr, 0.6, fade=0.5, tail=0.5)
    y = np.zeros(n)
    if k == "saturn":
        for i in range(5):
            fc = np.exp(np.log(200.0) + (np.log(1500.0) - np.log(200.0)) * (0.5 + 0.5 * np.sin(TWO_PI * t / rng.uniform(3, 8) + rng.uniform(0, 6.3))))
            f = fc * (1.0 + 0.01 * slow(20.0))
            y += np.sin(TWO_PI * np.cumsum(f) / P) * (0.5 + 0.5 * np.sin(TWO_PI * t / rng.uniform(2, 6) + rng.uniform(0, 6.3))) ** 2
        y = _nm(y) + 0.1 * _nm(amb.bp(rng.uniform(-1, 1, n), 800.0, 0.5))
        return _fin(y, sr, 0.6, fade=0.3, tail=0.3)
    tt = 0.1                                                # jupiter: S-burst trains
    while tt < d - 0.3:
        for j in range(int(rng.integers(5, 25))):
            m = _n(rng.uniform(0.005, 0.02))
            f = rng.uniform(800, 3000) * np.linspace(1.0, 0.8, m)
            _add(y, np.sin(TWO_PI * np.cumsum(f) / P) * np.sin(np.pi * np.arange(m) / m), tt + j * rng.uniform(0.02, 0.06), rng.uniform(0.3, 1.0))
        tt += rng.uniform(0.6, 2.0)
    swell = np.maximum(slow(0.25), 0.0) ** 2
    y = _nm(y) + 0.5 * _nm(amb.bp(rng.uniform(-1, 1, n), 1500.0, 1.5) * swell)
    return _fin(y, sr, 0.6, fade=0.3, tail=0.3)


def mars_wind(n, rng):
    """Martian wind at the microphone: power ~ f^-5/3 from 20 Hz to the break, MARS_WIND_HIGH above it."""
    X = np.fft.rfft(rng.standard_normal(n))
    f = np.maximum(np.fft.rfftfreq(n, 1.0 / P), 20.0)
    pw = (f / 20.0) ** KOLMOGOROV * np.minimum(1.0, (f / MARS_WIND_BREAK) ** (MARS_WIND_HIGH - KOLMOGOROV))
    return np.fft.irfft(X * np.sqrt(pw), n)


def mars_spark(rng):
    """One laser-induced spark: a ~300 us pulse of noise in 3-15 kHz with dips at 6 and 12 kHz."""
    from scipy.signal import butter, iirnotch, lfilter as lf, sosfilt
    _, _, pulse, lo, hi, dips = MARS_SPARK
    m = _n(pulse) + _n(0.002)
    x = rng.standard_normal(m) * (np.arange(m) < _n(pulse))
    x = sosfilt(butter(4, (lo, hi), "bandpass", fs=P, output="sos"), x)
    for fd in dips:
        b, a = iirnotch(fd, 2.0, fs=P)
        x = lf(b, a, x)
    return x


def _planet(k, sr, d, n, t, slow, rng, ingenuity, laser, dist):
    if k == "mars":
        y = _nm(mars_wind(n, rng)) * np.exp(0.6 * slow(0.3))
        ev = np.zeros(n)
        if laser:
            shots, rate = MARS_SPARK[0], MARS_SPARK[1]
            for i in range(shots):
                if 0.5 + i / rate < d - 0.2:
                    _add(ev, mars_spark(rng), 0.5 + i / rate, rng.uniform(0.8, 1.0))
        if ingenuity:
            dop = 1.0 + MARS_ROTOR_DOPPLER * slow(0.1)
            beat = 0.75 + 0.25 * np.cos(TWO_PI * MARS_ROTOR_BEAT * t + rng.uniform(0, 6.3))
            ev += 0.3 * beat * sum(g * np.sin(TWO_PI * np.cumsum(f0 * dop) / P) for f0, g in zip(MARS_ROTOR, (1.0, 0.5)))
        if laser or ingenuity:
            y = 0.5 * y + _nm(mars_propagate(ev, dist))[:n]
        return _fin(y, sr, 0.6 * 10 ** (MARS_QUIET_DB / 20.0), fade=0.3, tail=0.3)
    if k == "venus":
        from scipy.signal import butter, sosfilt
        lo, hi = VENUS_WIND
        u = lo + (hi - lo) * (0.5 + 0.5 * slow(0.2))                     # m/s
        x = rng.standard_normal(n)
        x = sosfilt(butter(2, VENUS_BAND, "bandpass", fs=P, output="sos"), x) + 1.5 * amb.bp(x, VENUS_PEAK, 3.0)
        x = sosfilt(butter(4, VENUS_BAND, "bandpass", fs=P, output="sos"), x)
        return _fin(_nm(x) * (u / hi) ** 2, sr, 0.6, fade=0.3, tail=0.3)        # level ~ dynamic pressure
    y = np.zeros(n)
    if k == "uranus":
        y += amb.bp(rng.standard_normal(n), 1200.0, 0.7) * (0.6 + 0.4 * slow(0.3))
        _chorus(y, d, 1.5, rng, 2.0)
    else:
        y += 0.3 * amb.bp(rng.standard_normal(n), 800.0, 0.5)
        tt = 0.2
        while tt < d - 1.0:
            _sferic(y, tt, 0.5, rng)
            _whistler(y, tt, WHISTLER_D * rng.uniform(0.5, 1.0), 3.0, rng, PWS_WHISTLER_BAND)
            tt += rng.uniform(1.5, 4.0)
    return _fin(pws_chain(y), sr, 0.6, fade=0.3, tail=0.3)


# =============================================================================================
# WEAPONS
# =============================================================================================
@sfx("blowgun", "A blowgun: the puff into the tube (closed at the lips: modes on c/4L) while the dart accelerates out in 2L/v, the "
     "tube ringing open as it leaves, the dart's faint whisper, its landing.",
     length=(1.8, "m of tube"), speed=(60.0, "m/s of the dart"), distance=(10.0, "m to the target (0 = none)"),
     target=("wood", "wood | flesh | armour"), seed=(0, "variation"))
def blowgun(sr=DEFAULT_SR, length=1.8, speed=60.0, distance=10.0, target="wood", seed=0):
    rng = _rng(seed, 7)
    L, u, d = float(np.clip(length, 0.3, 4.0)), float(np.clip(speed, 20.0, 120.0)), float(np.clip(distance, 0.0, 50.0))
    te = 2.0 * L / u
    m = _n(te + 0.03)
    puff = amb.lop(rng.uniform(-1, 1, m), 2500.0) * np.sin(np.pi * np.arange(m) / m) ** 0.5
    y = np.zeros(_n(te + d / u + d / C_AIR + 1.0))
    _put(y, _nm(OR.launch_tube(L, True, puff, 4) + 0.05 * amb.hip(puff, 1000.0)), 0.0, 0.7)
    pop = np.zeros(_n(0.3))
    pop[:_n(0.0004)] = 1.0
    _put(y, _nm(OR.launch_tube(L, False, pop, 4)), te, 0.6)
    _put(y, ME._shaft(u, 0.01, _n(min(max(d / u, 0.1), 0.4)), rng), te, 0.1)
    if d > 0:
        tg = ME._target(target)
        _put(y, ME._hit(tg, "sy_sword1", 2.0, FO._TARGET_MS[tg][0], 0.5, rng)[:_n(0.7)], te + d / u + d / C_AIR, 0.8 / (1.0 + d / 15.0))
    return _fin(y, sr, 0.8, fade=0.003, tail=0.05)


BOOMERANG_ARM, BOOMERANG_THICK = 0.25, 0.008    # m: arm radius, airfoil thickness


def boomerang_path(dur, radius, speed):
    """A circle of ``radius`` through the thrower, flown at ``speed``: out and back in 2 pi R / v."""
    th = speed * np.arange(_n(dur)) / P / radius
    return np.stack([radius * (1.0 - np.cos(th)), radius * np.sin(th)], 1)


def boomerang_radial(t, radius, speed):
    """dr/dt seen by the thrower: v cos(v t / 2R), +v going out, -v coming back."""
    return speed * np.cos(speed * np.asarray(t, float) / (2.0 * radius))


@sfx("boomerang", "A boomerang thrown and caught: the whirr of its arms (Aeolian tone of the airfoil, swelling twice a turn), "
     "flown round a circle through the thrower, so the pitch drops going out and rises coming back; the catch.",
     radius=(12.0, "m of the flight circle"), speed=(25.0, "m/s"), spin=(10.0, "turns per second"), catch=(1, "1 = caught (a clap of the hands)"),
     seed=(0, "variation"))
def boomerang(sr=DEFAULT_SR, radius=12.0, speed=25.0, spin=10.0, catch=1, seed=0):
    rng = _rng(seed, 8)
    R, v, s = float(np.clip(radius, 3.0, 30.0)), float(np.clip(speed, 8.0, 40.0)), float(np.clip(spin, 3.0, 20.0))
    T = TWO_PI * R / v
    x = whirl(v, BOOMERANG_THICK, TWO_PI * 2.0 * s, T, rng, depth=min(0.9, TWO_PI * s * BOOMERANG_ARM / v))
    x = _nm(x) * _gate(len(x), 0.05, 0.05)
    h = heard(x, boomerang_path(T, R, v))
    y = np.zeros(len(h) + _n(0.6))
    _put(y, h, 0.0, 1.0)
    if catch:
        _put(y, _nm(C.handclap(sr=P, cup=0.7, seed=int(seed))), T + 1.0 / C_AIR, 0.5 * float(np.max(np.abs(h))))
    return _fin(y, sr, 0.7, fade=0.01, tail=0.05)


NUNCHAKU_D, NUNCHAKU_R = 0.03, 0.45             # m: stick diameter, radius of its middle from the wrist


@sfx("nunchaku", "Nunchaku spun: the stick's Aeolian whoosh once a turn, the chain's clink at each turn, then stick-on-stick clacks.",
     spin=(5.0, "turns per second"), dur=(2.0, "s of spinning"), clacks=(2, "clacks ending it, 0..6"), seed=(0, "variation"))
def nunchaku(sr=DEFAULT_SR, spin=5.0, dur=2.0, clacks=2, seed=0):
    rng = _rng(seed, 9)
    s, d, nc = float(np.clip(spin, 1.0, 12.0)), float(np.clip(dur, 0.3, 20.0)), int(np.clip(clacks, 0, 6))
    w = whirl(TWO_PI * s * NUNCHAKU_R, NUNCHAKU_D, TWO_PI * s, d, rng, depth=0.35)
    y = np.zeros(_n(d + 0.3 * nc + 0.8))
    _put(y, _nm(w) * _gate(len(w), 0.05, 0.05), 0.0, 0.8)
    link = _nm(FO.chain(sr=P, dur=0.15, pushes=1, weight=0.2, settle=0, seed=int(seed)))
    for t in np.arange(0.5 / s, d, 1.0 / s):
        _add(y, link, t, 0.08 * rng.uniform(0.5, 1.0))
    for i in range(nc):
        c = K.impact(sr=P, material="wood", shape="bar", size=0.3, striker_mass=0.15, hardness=1.0, velocity=6.0, damping=4.0, dur=0.3, seed=int(seed) + i)
        _put(y, _nm(c), d + 0.05 + 0.3 * i, 0.9)
    return _fin(y, sr, 0.8, fade=0.01, tail=0.05)


BOLAS_CORD, BOLAS_LEG = 1.0, 0.04               # m: cord length, radius of what it wraps


def bolas_wrap_times(cord=BOLAS_CORD, leg=BOLAS_LEG, spin=3.0):
    """Turn times of one weight winding round a post of radius ``leg``: each turn shortens the free cord by 2 pi leg, and the
    angular momentum m w r^2 is kept, so a turn at radius r takes (r / cord)^2 of the first (1 / spin)."""
    out, r, t = [], float(cord), 0.0
    while r > TWO_PI * leg:
        t += (r / cord) ** 2 / spin
        out.append(t)
        r -= TWO_PI * leg
    return np.array(out)


@sfx("bolas", "Bolas: three weights whirled overhead (the cords' tone at each turn), released and spinning away, then wrapping a "
     "target: each weight slaps it once a turn, faster and faster as the cord shortens, and the weights knock together.",
     whirl_s=(1.5, "s whirled before the release"), spin=(3.0, "turns per second in flight"), speed=(20.0, "m/s"),
     distance=(15.0, "m to the target"), seed=(0, "variation"))
def bolas(sr=DEFAULT_SR, whirl_s=1.5, spin=3.0, speed=20.0, distance=15.0, seed=0):
    rng = _rng(seed, 10)
    ws, s, u, d = float(np.clip(whirl_s, 0.0, 10.0)), float(np.clip(spin, 1.0, 6.0)), float(np.clip(speed, 5.0, 40.0)), float(np.clip(distance, 3.0, 50.0))
    fl = d / u
    y = np.zeros(_n(ws + fl + d / C_AIR + 2.5))
    if ws > 0:
        _put(y, _nm(whirl(TWO_PI * 1.5 * BOLAS_CORD, 0.005, TWO_PI * 1.5, ws, rng, depth=0.4)) * _gate(_n(ws), 0.2, 0.02), 0.0, 0.6)
    f = whirl(TWO_PI * s * 0.6, 0.005, TWO_PI * s, fl, rng, depth=0.4) + 0.5 * whirl(TWO_PI * s * 0.6, 0.05, TWO_PI * s, fl, rng, depth=0.4)
    _put(y, OR.moving(_nm(f) * _gate(_n(fl), 0.01, 0.05), u, 1.0), ws, 0.5)
    t_hit, g = ws + fl + d / C_AIR, 1.0 / (1.0 + d / 5.0)
    end = t_hit
    for i, cord in enumerate((BOLAS_CORD, 0.9 * BOLAS_CORD, 0.8 * BOLAS_CORD)):
        for t in bolas_wrap_times(cord, BOLAS_LEG, s * BOLAS_CORD / cord) + rng.uniform(0.0, 0.05):
            _put(y, _nm(_grain(rng, 700.0, 1.0, 6.0)), t_hit + t, g * rng.uniform(0.6, 1.0))
            end = max(end, t_hit + t)
    for i in range(2):
        c = K.impact(sr=P, material="stone", shape="bar", size=0.08, striker_mass=0.3, hardness=1.0, velocity=2.0, dur=0.3, seed=int(seed) + i)
        _put(y, _nm(c), end + 0.04 + 0.07 * i, 0.8 * g)
    return _fin(y, sr, 0.8, fade=0.01, tail=0.05)


HARPOON_KINDS = ("gun", "hand")
HARPOON_SPEED = {"gun": 30.0, "hand": 15.0}     # m/s
HARPOON_D = {"gun": 0.007, "hand": 0.025}       # m: shaft diameter


def harpoon_plan(kind, speed, line, distance):
    """Times in s: the line taut (it stops the shaft short) or the hit, whichever first."""
    u = speed or HARPOON_SPEED[kind]
    stop = min(line, distance) / u
    return dict(stop=stop, taut=line < distance, hit=None if line < distance else distance / u)


@sfx("harpoon", "A harpoon: gun (a band speargun: the trigger, the rubbers' twang, the shaft out) or hand (a grunt and the throw); "
     "the line hissing off until it runs out (snapping taut) or the shaft lands: in the water, in flesh or in wood.",
     kind=("gun", " | ".join(HARPOON_KINDS)), speed=(0.0, "m/s, 0 = the kind's (gun 30, hand 15)"), line=(12.0, "m of line"),
     distance=(8.0, "m to the target"), target=("water", "water | flesh | wood"), seed=(0, "variation"))
def harpoon(sr=DEFAULT_SR, kind="gun", speed=0.0, line=12.0, distance=8.0, target="water", seed=0):
    k = C._choice(kind, HARPOON_KINDS, "kind")
    rng = _rng(seed, 11)
    s = int(seed)
    u = float(np.clip(speed, 5.0, 60.0)) if speed > 0 else HARPOON_SPEED[k]
    ln, d = float(np.clip(line, 1.0, 60.0)), float(np.clip(distance, 1.0, 60.0))
    plan = harpoon_plan(k, u, ln, d)
    t0 = 0.05 if k == "gun" else 0.3
    y = np.zeros(_n(t0 + plan["stop"] + d / C_AIR + 1.6))
    if k == "gun":
        _put(y, ME._tick("sy_desklamp", 2.0, 0.4, rng), 0.0, 0.4)
        _put(y, _nm(twang(sr=P, kind="band", freq=90.0, dur=0.6)), t0, 0.8)
    else:
        _put(y, _nm(C.grunt(sr=P, pitch=120.0, effort=0.8, seed=s)), 0.0, 0.5)
    m = _n(plan["stop"])
    _put(y, OR.moving(_nm(ME._shaft(u, HARPOON_D[k], m, rng, slow=0.1)), u, 1.0), t0, 0.4)
    hiss = amb.bp(rng.uniform(-1, 1, m), 2200.0 if k == "gun" else 1200.0, 1.0) * (0.6 + 0.4 * np.abs(C._slow(m, rng, 30.0)))
    _put(y, _nm(hiss) * _gate(m, 0.01, 0.01), t0, 0.25)
    te = t0 + plan["stop"]
    if plan["taut"]:
        _put(y, _nm(twang(sr=P, kind="band", freq=220.0, dur=0.5, amount=0.3)), te, 0.6)
    tg = str(target)
    at, g = te + d / C_AIR, 1.0 / (1.0 + d / 10.0)
    if tg == "water":
        _put(y, _nm(np.asarray(REGISTRY["splash"]["fn"](sr=P, size=0.15, dur=0.8, droplets=4, seed=s), float)), te if plan["taut"] else at, g)
    elif not plan["taut"]:
        tg = ME._target(tg)
        _put(y, ME._hit(tg, "sy_sword1", 1.0, FO._TARGET_MS[tg][1], 0.84, rng)[:_n(0.9)], at, g)
    return _fin(y, sr, 0.8, fade=0.003, tail=0.05)


def broadside_plan(guns, interval, length, distance, seed=0):
    """Guns from bow to stern along ``length`` m, fired one after another; the listener ``distance`` m abeam of the middle.
    Returns (arrival s, range m) of each gun, the first arrival at 0. Each lock adds 6 % of the interval of jitter."""
    rng = _rng(seed, 12)
    x = np.linspace(-length / 2.0, length / 2.0, guns)
    r = np.hypot(distance, x)
    t = (np.arange(guns) + 0.06 * rng.standard_normal(guns)) * interval + r / C_AIR
    return t - t.min(), r


@sfx("broadside", "A sailing warship's black-powder broadside: the guns of one side fired one after another from bow to stern "
     "(`gunshot` kind=cannon, over the water), each at its own range, heard from a distance abeam.",
     guns=(16, "guns on the side, 2..40"), interval=(0.4, "s between guns (0.05 = all at once)"), length=(50.0, "m of the gun deck"),
     distance=(300.0, "m abeam"), echo=(0.1, "0..1 echoes off the shore"), seed=(0, "variation"))
def broadside(sr=DEFAULT_SR, guns=16, interval=0.4, length=50.0, distance=300.0, echo=0.1, seed=0):
    rng = _rng(seed, 13)
    n, iv = int(np.clip(guns, 2, 40)), float(np.clip(interval, 0.05, 3.0))
    L, d = float(np.clip(length, 5.0, 80.0)), float(np.clip(distance, 10.0, 5000.0))
    t, r = broadside_plan(n, iv, L, d, seed)
    one = [FO._gunshot("cannon", rng, 0.0, 0.0, d, float(np.clip(echo, 0.0, 1.0)), "hard", 3.0) for _ in range(3)]
    y = np.zeros(_n(t.max()) + max(len(o) for o in one) + _n(0.2))
    for i in range(n):
        _put(y, one[i % 3], t[i], d / r[i] * rng.uniform(0.85, 1.0))
    return _fin(y, sr, 0.9, fade=0.002, tail=0.3)
