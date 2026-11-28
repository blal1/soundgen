"""Wildlife beyond the everyday set: exotic named birds, night choruses, more mammals, marine life, insects,
animal bells for the farm scenes, and animal movement (wingbeats by mass, paws, claws, swimming, diving).

Reuses the creatures kernels (syllable grammar on the FM syrinx, glottal mammal call, wing pulse, insect buzz,
footstep GRF) and the everyday helpers. Kernels run at 48 kHz and are resampled by ``creatures._fin``.
"""
from __future__ import annotations

import math

import numpy as np

from . import creatures as C
from . import everyday as E
from . import fauna as FA
from .core import DEFAULT_SR
from .sfx import REGISTRY, sfx

KS = C.KSR
TWO_PI = 2.0 * math.pi
_t, _bp, _put, _damp, _gate = E._t, E._bp, E._put, E._damp, E._gate


def _rng(seed, salt=0):
    return np.random.default_rng([abs(int(seed)), 9300 + salt])


def _fin(y, sr, peak=0.7, hp=20.0, fade=4.0):
    return E._fin(y, sr, peak=peak, hp=hp, fade=fade)


def _tone(pts, dur, harm=(1.0, 0.3, 0.1)):
    """Harmonic tone along a contour [(u, Hz)], raised-cosine edges."""
    n = int(round(dur * KS))
    ph = TWO_PI * np.cumsum(C._arc(n, pts)) / KS
    return sum(a * np.sin((k + 1) * ph) for k, a in enumerate(harm)) * _gate(n, 0.01, 0.02)


def _voice(pts, dur, complexity=3, tract=0.2, formants=0.8, noise=0.05, seed=0):
    """Glottal mammal call along a contour [(u, Hz)]."""
    return C.mammal_call(C._arc(256, pts), dur, complexity, tract, formants=formants, noise=noise, seed=seed)


def _train(buf, x, times, gains=None):
    for i, t in enumerate(times):
        _put(buf, x if not callable(x) else x(i), t, 1.0 if gains is None else gains[i])


# ------------------------------------------------------------------------------------------ 1. exotic birds
_S = C._syl
EXOTIC_BIRDS = {
    "parrot": dict(tf=(1500, 3000), q=1.5, hp=400, w=3.0, chaos=0.5, noise=0.3, pause=0.15, phrases=[
        _S(0.25, ((0, 1200), (0.3, 1600), (1, 1000)), 0.15, (1, 3))]),
    "cockatoo": dict(tf=(2000, 4000), q=1.2, hp=600, w=3.5, chaos=0.7, noise=0.4, pause=0.3, phrases=[
        _S(0.5, ((0, 1800), (0.2, 2400), (1, 1500)), 0.3, (1, 2))]),
    "toucan": dict(tf=(700, 1400), q=2.0, hp=250, w=2.5, chaos=0.3, noise=0.15, pause=0.2, phrases=[
        _S(0.09, ((0, 600), (1, 500)), 0.22, (6, 10))]),
    "hummingbird": dict(tf=(5000, 7000), q=2.0, hp=3000, w=1.0, pause=0.2, phrases=[
        _S(0.02, ((0, 7000), (1, 5500)), 0.12, (5, 9))]),
    "peacock": dict(tf=(700, 1400), q=1.8, hp=250, w=3.0, chaos=0.25, noise=0.1, pause=0.4, phrases=[
        _S(0.18, ((0, 600), (1, 900)), 0.05), _S(0.5, ((0, 950), (0.3, 1050), (1, 800)), 0.0)]),
    "flamingo": dict(tf=(800, 1600), q=2.0, hp=300, w=2.8, chaos=0.2, noise=0.1, pause=0.2, phrases=[
        _S(0.15, ((0, 700), (0.4, 850), (1, 650)), (0.1, 0.25), (4, 8))]),
    "penguin": dict(tf=(600, 1400), q=1.5, hp=200, w=3.0, chaos=0.3, noise=0.15, pause=0.1, phrases=[
        _S(0.12, ((0, 400), (1, 450)), 0.08, (2, 4), amp=0.6),
        _S(0.9, ((0, 500), (0.2, 620), (0.8, 600), (1, 420)), 0.2)]),
    "albatross": dict(tf=(700, 1500), q=2.0, hp=250, w=2.6, chaos=0.35, noise=0.2, pause=0.1, phrases=[
        _S(0.25, ((0, 500), (1, 700)), 0.1, (2, 3)), _S(0.7, ((0, 800), (0.5, 950), (1, 600)), 0.0)]),
    "pelican": dict(tf=(300, 700), q=1.5, hp=100, w=3.0, chaos=0.6, noise=0.5, pause=0.2, phrases=[
        _S(0.2, ((0, 180), (1, 150)), (0.2, 0.4), (2, 4))]),
    "crane": dict(tf=(800, 1600), q=1.5, hp=300, w=2.4, chaos=0.1, noise=0.05, pause=0.2, phrases=[
        _S(0.35, ((0, 750), (0.2, 880), (1, 820)), 0.12, (3, 5))]),
    "pheasant": dict(tf=(1200, 2400), q=2.0, hp=500, w=3.0, chaos=0.4, noise=0.25, pause=0.1, phrases=[
        _S(0.22, ((0, 1100), (0.3, 1500), (1, 1200)), 0.08), _S(0.16, ((0, 1300), (1, 1100)), 0.0)]),
    "partridge": dict(tf=(2000, 3500), q=2.0, hp=900, w=2.5, chaos=0.5, noise=0.3, pause=0.3, phrases=[
        _S(0.18, ((0, 2200), (0.5, 3200), (1, 2600)), 0.04), _S(0.08, ((0, 3300), (1, 2800)), 0.0)]),
    "quail": dict(tf=(2500, 3500), q=3.0, hp=1200, w=1.5, pause=0.4, phrases=[
        _S(0.06, ((0, 2800), (1, 3000)), 0.16), _S(0.07, ((0, 2500), (0.5, 3200), (1, 2900)), 0.12, (2, 2))]),
    "turtle_dove": dict(tf=(450, 900), q=3.5, hp=200, w=1.0, pause=0.3, phrases=[
        _S(0.6, ((0, 560), (0.5, 600), (1, 520)), 0.25, (3, 4), am=(22, 0.7))]),
    "eagle": dict(tf=(2500, 3500), q=2.5, hp=1200, w=1.4, chaos=0.1, pause=0.2, phrases=[
        _S(0.18, ((0, 3000), (1, 2600)), 0.06, (2, 3)), _S(0.06, ((0, 3200), (1, 2700)), 0.045, (6, 9), decay=0.95)]),
    "kookaburra": dict(tf=(900, 2000), q=1.5, hp=300, w=2.8, chaos=0.45, noise=0.2, pause=0.0, phrases=[
        _S(0.12, ((0, 500), (1, 700)), 0.1, (3, 4), drift=0.05),
        _S(0.07, ((0, 900), (0.4, 1400), (1, 1000)), 0.04, (8, 12), drift=0.02),
        _S(0.1, ((0, 1000), (1, 700)), 0.08, (3, 5), decay=0.85)]),
    "loon": dict(tf=(700, 1100), q=3.0, hp=250, w=1.1, pause=0.3, phrases=[
        _S(1.2, ((0, 650), (0.25, 1000), (1, 950)), 0.3), _S(1.4, ((0, 980), (0.3, 1150), (1, 1050)), 0.0)]),
    "loon_tremolo": dict(tf=(700, 1100), q=3.0, hp=250, w=1.1, pause=0.3, phrases=[
        _S(1.6, ((0, 900), (0.5, 980), (1, 940)), 0.0, am=(9.0, 0.9))]),
}
SPECIAL_BIRDS = ("stork", "vulture", "lyrebird")
BIRDS = tuple(EXOTIC_BIRDS) + SPECIAL_BIRDS
HUMMINGBIRD_WING_HZ = 50.0          # hovering wingbeat
PARROT_PITCH = 520.0                # Hz of the imitated words
STORK_CLAP_HZ = 12.0                # bill claps per second
TWO_VOICE = {"penguin": 0.6}        # second syrinx source (two harmonic series)


def _sung(species, fn):
    key = "_wl_" + species
    C.BIRDS[key] = EXOTIC_BIRDS[species]
    try:
        return fn(key)
    finally:
        del C.BIRDS[key]


def bird_plan(species, seed=0, repeats=1, tempo=1.0):
    """Syllable list (onset t, dur, contour f) of a syrinx species."""
    C._choice(species, EXOTIC_BIRDS, "species")
    return _sung(species, lambda k: C.birdsong_plan(k, seed, repeats, 0, tempo, 1.0))


def _song(species, seed, repeats=1, tempo=1.0, pitch=1.0):
    tv = TWO_VOICE.get(species, 0.0)
    return _sung(species, lambda k: C._birdsong(k, seed, repeats, 0, tempo, pitch, tv))


def flap_hz(mass):
    """Wingbeat frequency (Hz) of a flapping bird of `mass` kg: 4.8 M^(-1/3)."""
    return 4.8 * float(np.clip(mass, 0.002, 15.0)) ** (-1.0 / 3.0)


def _hum(dur, f0, rng):
    """Hummingbird wing hum: the wingbeat and its harmonics, narrow pulses, a slow warble."""
    n = int(round(dur * KS))
    f = f0 * (1.0 + 0.04 * C._slow(n, rng, 2.0))
    u = np.mod(np.cumsum(f) / KS, 1.0)
    p = 1.0 / (1.0 + (6.0 * np.cos(np.pi * u)) ** 2)
    return C._lp(p - p.mean(), 1200.0) * _gate(n, 0.15, 0.2)


def _stork(rng, claps):
    """Bill clattering: wooden claps at STORK_CLAP_HZ, the throat pouch adds a low thump."""
    y = np.zeros(int((claps / STORK_CLAP_HZ + 0.4) * KS))
    for i in range(claps):
        c = _damp([1100.0 * rng.uniform(0.95, 1.05), 2400.0, 3900.0], 0.004, 0.04) + 0.6 * _damp(300.0, 0.008, 0.04)
        _put(y, c, 0.02 + i / STORK_CLAP_HZ + rng.uniform(-0.004, 0.004), rng.uniform(0.75, 1.0))
    return y


def _vulture(rng):
    """No syrinx muscles: hisses and low grunts."""
    y = np.zeros(int(1.6 * KS))
    n = int(0.6 * KS)
    _put(y, _bp(rng.normal(size=n), 3000.0, 0.6) * np.sin(np.pi * np.arange(n) / n) ** 1.5, 0.02)
    for i in range(3):
        _put(y, _voice([(0, 160), (1, 120)], 0.18, 6, 0.12, noise=0.4, seed=int(rng.integers(1 << 30))), 0.75 + 0.25 * i, 0.6)
    return y


LYRE_MIMIC = (("birdsong", dict(species="crow")), ("bird_species", dict(species="wren")), ("camera_shutter", {}),
              ("kookaburra", {}), ("chainsaw", {}), ("car_alarm", {}), ("birdsong", dict(species="robin")))


def _lyrebird(rng, seed, items=5):
    """Mimicry medley: pieces of other catalog sounds, each cut to under a second, through the syrinx band."""
    pool = [m for m in LYRE_MIMIC if m[0] in REGISTRY or m[0] == "kookaburra"]
    out = []
    for j in range(items):
        name, kw = pool[int(rng.integers(len(pool)))]
        if name == "kookaburra":
            x = _song("kookaburra", seed + j)
        else:
            fn = REGISTRY[name]["fn"]
            x = np.asarray(fn(sr=KS, seed=seed + j, **kw) if "seed" in REGISTRY[name]["params"] else fn(sr=KS, **kw), float)
            x = x.mean(axis=1) if x.ndim == 2 else x
        m = min(len(x), int(rng.uniform(0.6, 0.95) * KS))
        x = C._unit(x[:m]) * _gate(m, 0.01, 0.06)
        out += [C._hp(C._lp(x, 6500.0), 500.0), np.zeros(int(0.15 * KS))]
    return np.concatenate(out)


@sfx("exotic_bird", "Named birds beyond the European set, mostly syllable grammars on the FM syrinx: parrot (squawks, then crude imitated words), "
     "cockatoo (screech), toucan (croaks ~3 a second), hummingbird (wing hum at the 50 Hz wingbeat and 6-7 kHz chips), peacock (may-AW), "
     "flamingo (honks), penguin (bray on two syrinx sources), albatross, pelican (low grunts), crane (bugle), pheasant (crow, then a wing whirr), "
     "partridge (kirr-ik), quail (wet-my-lips), turtle_dove (purr), eagle (chittering whistles), kookaburra (laugh), loon (wail), loon_tremolo, "
     "stork (bill clattering), vulture (hiss and grunts), lyrebird (medley of other catalog sounds).",
     species=("kookaburra", " | ".join(BIRDS)), repeats=(1, "songs / calls in a row"), tempo=(1.0, "speed scale"),
     pitch=(1.0, "frequency scale"), text=("hello", "parrot: the words it imitates ('' = squawks only)"), seed=(0, "variation"))
def exotic_bird(sr=DEFAULT_SR, species="kookaburra", repeats=1, tempo=1.0, pitch=1.0, text="hello", seed=0):
    sp = C._choice(species, BIRDS, "species")
    rng = _rng(seed, 1)
    rep = int(np.clip(repeats, 1, 20))
    if sp == "stork":
        y = np.concatenate([_stork(rng, int(rng.integers(14, 24))) for _ in range(rep)])
    elif sp == "vulture":
        y = np.concatenate([_vulture(rng) for _ in range(rep)])
    elif sp == "lyrebird":
        y = _lyrebird(rng, int(seed), 4 + rep)
    else:
        y = C._unit(_song(sp, seed, rep, float(np.clip(tempo, 0.25, 4.0)), float(np.clip(pitch, 0.25, 3.0))))
        if sp == "hummingbird":
            h = _hum(len(y) / KS + 0.6, HUMMINGBIRD_WING_HZ, rng)
            _put(h, 0.6 * y, 0.3)
            y = h
        elif sp == "pheasant":
            w = np.asarray(C.wings(sr=KS, kind="bird", rate=3.0 * flap_hz(1.2), size=1.5, dur=1.0, seed=seed), float)
            y = np.concatenate((y, 0.5 * C._unit(w)))
        elif sp == "parrot" and str(text).strip():
            from .speech import render_speech
            s = render_speech(str(text), sr=KS, voice="child", pitch=PARROT_PITCH, formant_shift=1.3, rate=1.15, seed=int(seed))
            s = C._unit(_bp(np.asarray(s, float), 2000.0, 0.6))
            y = np.concatenate((y, np.zeros(int(0.25 * KS)), s))
    return _fin(C._lp(y, 9500.0), sr, peak=0.5, hp=60.0, fade=2.0)


# ------------------------------------------------------------------------------------------ 2. night choruses
COQUI = ((0.10, 1150.0), (0.15, 1900.0, 2300.0))      # "co" s, Hz ; "kee" s, Hz from, to
TREE_FROG = dict(carrier=2300.0, call_rate=3.5, call=0.08, pulse=120.0)
NIGHTJAR = dict(carrier=1600.0, rates=(28.0, 40.0), switch=3.0)
CHORUS_KINDS = ("tropical", "coqui", "tree_frog", "toad", "nightjar")


def toad_pulse_rate(temp):
    """Pulses per second of a toad trill at `temp` degC: 2 T."""
    return 2.0 * float(np.clip(temp, 8.0, 32.0))


def _coqui(rng, scale=1.0):
    (d1, f1), (d2, a, b) = COQUI
    x = np.concatenate((_tone([(0, f1 * scale), (1, f1 * scale)], d1, (1.0, 0.15)), np.zeros(int(0.03 * KS)),
                        _tone([(0, a * scale), (1, b * scale)], d2, (1.0, 0.1))))
    return x


def _pulsed(dur, rate, carrier, rng, width=0.35, noise=0.2):
    """Carrier gated by one smooth pulse per period (duty `width`)."""
    n = int(round(dur * KS))
    u = np.mod(np.arange(n) * rate / KS + rng.random(), 1.0)
    g = np.where(u < width, np.sin(np.pi * u / width) ** 2, 0.0)
    c = np.sin(TWO_PI * carrier * np.arange(n) / KS) + noise * _bp(rng.normal(size=n), carrier, 3.0)
    return c * g


def _churr(dur, rng):
    """Nightjar: a churring pulse train that switches between two pulse rates."""
    p = NIGHTJAR
    n = int(round(dur * KS))
    t = np.arange(n) / KS
    r = np.where(np.mod(t + rng.uniform(0, p["switch"]), 2 * p["switch"]) < p["switch"], *p["rates"])
    u = np.mod(np.cumsum(r) / KS, 1.0)
    g = np.sin(np.pi * u) ** 6
    c = np.sin(TWO_PI * p["carrier"] * t * (1 + 0.02 * np.sin(TWO_PI * 0.3 * t))) + 0.4 * _bp(rng.normal(size=n), p["carrier"], 2.0)
    return c * g * _gate(n, 0.2, 0.3)


@sfx("night_chorus", "Night choruses: tropical (coquis, tree frogs, peepers and croakers together), coqui (two-note co-kee, 1.15 then 1.9-2.3 kHz), "
     "tree_frog (calls of ~120 Hz pulses on 2.3 kHz, 3.5 a second), toad (a long trill, pulse rate 2 x degC), nightjar (churring that switches between 28 and 40 pulses a second).",
     kind=("tropical", " | ".join(CHORUS_KINDS)), frogs=(6, "singers"), temp=(20.0, "degC: toad trill pulse rate"),
     dur=(8.0, "s"), seed=(0, "variation"))
def night_chorus(sr=DEFAULT_SR, kind="tropical", frogs=6, temp=20.0, dur=8.0, seed=0):
    k = C._choice(kind, CHORUS_KINDS, "kind")
    rng = _rng(seed, 2)
    dur = float(np.clip(dur, 1.0, 60.0))
    nf = int(np.clip(frogs, 1, 40))
    y = np.zeros(int((dur + 0.5) * KS))

    def place_calls(make, every, gain=1.0):
        t = rng.uniform(0, every)
        while t < dur - 0.3:
            _put(y, make(), t, gain * rng.uniform(0.6, 1.0))
            t += every * rng.uniform(0.7, 1.3)

    for i in range(nf):
        g = 1.0 if i == 0 else rng.uniform(0.2, 0.8)
        sc = rng.uniform(0.95, 1.05) if i else 1.0
        kk = k if k != "tropical" else ("coqui", "tree_frog", "peeper", "croak")[i % 4]
        if kk == "coqui":
            place_calls(lambda: _coqui(rng, sc), rng.uniform(1.5, 3.0), g)
        elif kk == "tree_frog":
            p = TREE_FROG
            place_calls(lambda: _pulsed(p["call"], p["pulse"], p["carrier"] * sc, rng) * _gate(int(round(p["call"] * KS)), 0.005, 0.01),
                        1.0 / p["call_rate"], g)
        elif kk == "peeper":
            place_calls(lambda: _tone([(0, 2800 * sc), (1, 3000 * sc)], 0.12, (1.0, 0.05)), rng.uniform(0.8, 1.3), 0.6 * g)
        elif kk == "croak":
            place_calls(lambda: C._unit(C.V.frog_croak("c", rng)), rng.uniform(2.0, 4.0), 0.5 * g)
        elif kk == "toad":
            d = min(dur - 0.5, rng.uniform(6.0, 12.0)) if i else dur - 0.4
            x = _pulsed(d, toad_pulse_rate(temp) * sc, 1800.0 * sc, rng, 0.5, 0.3) * _gate(int(round(d * KS)), 0.3, 0.3)
            _put(y, x, rng.uniform(0.0, dur - d) if i else 0.1, g)
        else:
            _put(y, _churr(dur - 0.4, rng), 0.1 + 0.05 * i, g)
            if i:
                break
    return _fin(C._lp(y, 7000.0), sr, peak=0.5, hp=150.0)


# ------------------------------------------------------------------------------------------ 3. mammals
GIRAFFE_HUM = (92.0, 35.0, 144.0)     # mean F0, range Hz
KOALA = dict(f0=27.0, vtl=0.22)       # bellow: F0 Hz, apparent vocal tract length m
FOX_WHINE = (320.0, 1210.0)           # F0 range Hz
LEOPARD_STROKE = 0.45                 # s between sawing strokes
HIPPO_HONK = 0.4                      # s between honks
ELK = dict(high=(1200.0, 1800.0, 1000.0), low=150.0)
MAMMALS = ("camel", "llama", "zebra", "giraffe", "rhinoceros", "hippo", "kangaroo", "koala", "panda", "cheetah", "leopard",
           "jackal", "fox", "bison", "moose", "elk", "marmot", "rabbit", "rabbit_thump", "hedgehog")


def _series(n, period, make, jit=0.03, rng=None, decay=1.0, t0=0.05):
    y = np.zeros(int((t0 + n * period + 1.5) * KS))
    for i in range(n):
        _put(y, make(i), t0 + i * period + (rng.uniform(-jit, jit) * period if rng is not None else 0.0), decay ** i)
    return y


@sfx("mammal_species", "Mammals on the glottal call: camel (gurgling grunt), llama (closed-mouth hum), zebra (kwa-ha bray-bark), "
     "giraffe (night hum, F0 ~92 Hz, the audible part only: no infrasound), rhinoceros (snort and grunt), hippo (wheeze then honks, wet and dry), "
     "kangaroo (clucks), koala (bellow, F0 ~27 Hz through a 22 cm tract), panda (bleat), cheetah (bird-like chirps), leopard (sawing strokes), "
     "jackal (rising wails), fox (vixen scream, 0.32-1.21 kHz), bison (rut bellow), moose (cow moan), elk (bugle: a 1-1.8 kHz whistle over a 150 Hz roar), "
     "marmot (alarm whistle), rabbit (distress scream), rabbit_thump (hind-foot thumps), hedgehog (snuffling).",
     species=("giraffe", " | ".join(MAMMALS)), calls=(0, "calls / strokes, 0 = the species' own"), seed=(0, "variation"))
def mammal_species(sr=DEFAULT_SR, species="giraffe", calls=0, seed=0):
    sp = C._choice(species, MAMMALS, "species")
    rng = _rng(seed, 3)
    s = int(seed)
    n = int(np.clip(calls, 0, 40))
    hp = 30.0
    if sp == "camel":
        y = _voice([(0, 90), (0.3, 140), (1, 80)], 1.6, 6, 0.5, noise=0.2, seed=s)
        y = y * (1.0 + 0.6 * np.maximum(0.0, C._slow(len(y), rng, 20.0)))
    elif sp == "llama":
        y = C._lp(_voice([(0, 240), (0.5, 280), (1, 230)], 1.0, 2, 0.3, formants=0.9, seed=s), 1200.0)
    elif sp == "zebra":
        y = _series(n or 6, 0.32, lambda i: _voice([(0, 700), (1, 850)] if i % 2 else [(0, 420), (1, 380)], 0.22, 5, 0.2,
                                                  noise=0.4 if i % 2 else 0.1, seed=s + i), rng=rng, decay=0.92)
    elif sp == "giraffe":
        f, lo, hi = GIRAFFE_HUM
        y = _voice([(0, f * 1.08), (0.5, f), (1, f * 0.92)], 1.2, 2, 0.6, formants=0.7, noise=0.02, seed=s)
        hp = 20.0
    elif sp == "rhinoceros":
        m = int(0.4 * KS)
        snort = _bp(rng.normal(size=m), 900.0, 0.8) * np.sin(np.pi * np.arange(m) / m) ** 2
        y = np.concatenate((snort, np.zeros(int(0.1 * KS)), _voice([(0, 70), (1, 55)], 0.9, 5, 0.45, noise=0.2, seed=s)))
    elif sp == "hippo":
        m = int(0.7 * KS)
        wheeze = _bp(rng.normal(size=m), np.linspace(400, 700, m), 2.0) * np.sin(np.pi * np.arange(m) / m)
        honks = _series(n or 6, HIPPO_HONK, lambda i: _voice([(0, 180), (1, 120)], 0.25, 5, 0.45, noise=0.15, seed=s + i), decay=0.88)
        y = np.concatenate((wheeze, honks))
        y = 0.6 * y + 0.8 * C._lp(y, 400.0)                 # the part that reaches the water and the bank
    elif sp == "kangaroo":
        y = _series(n or 8, 0.2, lambda i: _voice([(0, 160), (1, 130)], 0.06, 4, 0.18, noise=0.3, seed=s + i), rng=rng)
    elif sp == "koala":
        src = np.concatenate([C.mammal_call(np.full(4, KOALA["f0"] * (1.0 if i % 2 == 0 else 1.6)), 0.9 if i % 2 == 0 else 0.5, 3,
                                            0.05, formants=0.0, noise=0.2, seed=s + i) for i in range(2 * (n or 3))])
        y = E.formant_bank(src, 350.0 / (2.0 * KOALA["vtl"]), 6) + 0.1 * src
        hp = 15.0
    elif sp == "panda":
        d = 0.8
        t = _t(d)
        y = C.mammal_call(np.interp(t / d, [0, 0.3, 1], [350, 450, 320]) * (1 + 0.04 * np.sin(TWO_PI * 8.0 * t)), d, 3, 0.15, seed=s)
    elif sp == "cheetah":
        y = _series(n or 3, 0.7, lambda i: _voice([(0, 1000), (0.4, 1400), (1, 1100)], 0.2, 1, 0.12, formants=0.5, seed=s + i), rng=rng)
    elif sp == "leopard":
        y = _series(n or 12, LEOPARD_STROKE, lambda i: _voice([(0, 70), (1, 55)], 0.28 if i % 2 == 0 else 0.18, 6, 0.3,
                                                             noise=0.5, seed=s + i) * (1.0 if i % 2 == 0 else 0.6), decay=0.97)
    elif sp == "jackal":
        y = _series(n or 5, 0.75, lambda i: _voice([(0, 700 + 30 * i), (0.6, 1150), (1, 1050)], 0.6, 2, 0.15, formants=0.6, seed=s + i))
    elif sp == "fox":
        lo, hi = FOX_WHINE
        y = _series(n or 2, 1.4, lambda i: _voice([(0, lo * 1.6), (0.25, hi * 0.95), (1, lo * 1.3)], 0.9, 6, 0.12, noise=0.3, seed=s + i))
    elif sp == "bison":
        y = _voice([(0, 75), (0.3, 90), (1, 60)], 2.0, 5, 0.6, noise=0.2, seed=s)
    elif sp == "moose":
        d = 1.8
        t = _t(d)
        y = C.mammal_call(np.interp(t / d, [0, 0.2, 1], [300, 340, 200]) * (1 + 0.03 * np.sin(TWO_PI * 5.0 * t)), d, 2, 0.4, seed=s)
    elif sp == "elk":
        a, b, c = ELK["high"]
        hi = _tone([(0, a), (0.35, b), (0.8, b * 0.95), (1, c)], 2.0, (1.0, 0.15))
        lo = _voice([(0, ELK["low"]), (1, ELK["low"] * 0.9)], 2.0, 4, 0.5, noise=0.1, seed=s)
        y = 0.8 * C._unit(hi) + 0.5 * C._unit(lo)
    elif sp == "marmot":
        y = _series(n or 3, 0.5, lambda i: _tone([(0, 2400), (1, 2200)], 0.09, (1.0, 0.08)), rng=rng)
        hp = 500.0
    elif sp == "rabbit":
        y = _voice([(0, 1100), (0.3, 1500), (1, 1200)], 0.7, 6, 0.08, noise=0.3, seed=s)
    elif sp == "rabbit_thump":
        y = _series(n or 3, 0.35, lambda i: _damp([70.0, 110.0], 0.03, 0.2) + 0.2 * _bp(rng.normal(size=int(0.2 * KS)), 400, 1.0)
                    * np.exp(-_t(0.2) / 0.01), rng=rng)
        hp = 25.0
    else:
        def sniff(i):
            m = int(rng.uniform(0.05, 0.1) * KS)
            return _bp(rng.normal(size=m), rng.uniform(2500, 4500), 1.2) * np.sin(np.pi * np.arange(m) / m) ** 2
        y = _series(n or 14, 0.19, sniff, jit=0.25, rng=rng)
        _put(y, _voice([(0, 300), (1, 220)], 0.2, 6, 0.06, noise=0.6, seed=s), 0.05 + 0.19 * (n or 14) * 0.6, 0.4)
        hp = 300.0
    return _fin(y, sr, hp=hp)


# ------------------------------------------------------------------------------------------ 4. marine
SEAL_KNOCK_HZ = 1100.0
WALRUS_KNOCK_S = 1.2
SPERM = dict(rate_male=1.17, rate_female=1.95, pulses=(0.35, 1.0, 0.55, 0.3), fc=15000.0)
SHRIMP_BAND = (2000.0, 5000.0)
ORCA = dict(prr=((0, 800), (0.3, 1200), (1, 900)), whistle=((0, 4000), (0.5, 7500), (1, 5500)))
MARINE = ("seal", "sea_lion", "walrus", "orca", "sperm_whale", "snapping_shrimp", "fish_grunt", "fish_drum", "sea_urchin", "fish_school")


def sperm_ipi_ms(length_m):
    """Inter-pulse interval (ms) inside a click of a sperm whale `length_m` long: root of L = 4.833 + 1.453 IPI - 0.001 IPI^2."""
    L = float(np.clip(length_m, 6.0, 18.0))
    return (1.453 - math.sqrt(1.453 ** 2 - 4 * 0.001 * (L - 4.833))) / (2 * 0.001)


def urchin_hz(diameter_m):
    """Resonance (Hz) of a sea urchin test of `diameter_m`: 50 / d."""
    return 50.0 / float(np.clip(diameter_m, 0.02, 0.15))


def _gabor(fc, sigma):
    tt = np.arange(-4 * sigma, 4 * sigma, 1.0 / KS)
    return np.exp(-tt ** 2 / (2 * sigma ** 2)) * np.cos(TWO_PI * fc * tt)


def _sperm_click(ipi, rng):
    c = np.zeros(int((5 * ipi + 0.01) * KS))
    for j, a in enumerate(SPERM["pulses"]):
        _put(c, _gabor(min(SPERM["fc"], 0.4 * KS) * rng.uniform(0.8, 1.0), 6e-5), 0.002 + j * ipi, a)
    return c


@sfx("marine", "Marine life: seal (underwater knocks peaking at 1.1 kHz, then a roar), sea_lion (barks), walrus (knocks 1.2 s apart, then a bell tone), "
     "orca (pulsed call ~0.8-1.2 kHz repetition, then a whistle), sperm_whale (click train: each click several pulses spaced by the inter-pulse "
     "interval that the head length sets), snapping_shrimp (reef crackle, snaps peaking at 2-5 kHz), fish_grunt (drumming muscle on the swim bladder: "
     "the muscle rate is the pitch), fish_drum (knock series), sea_urchin (teeth grazing, test resonance 50 / diameter), fish_school (swishes as the school turns).",
     kind=("sperm_whale", " | ".join(MARINE)), length=(12.0, "sperm_whale: total length m (8-16), sets the inter-pulse interval"),
     rate=(0.0, "events per second, 0 = the kind's own (sperm_whale 1.17 male, shrimp 400 snaps)"),
     muscle=(150.0, "fish_grunt / fish_drum: drumming muscle Hz (100-250)"), diameter=(0.06, "sea_urchin: test diameter m"),
     count=(20, "fish_school: fish"), dur=(4.0, "s"), seed=(0, "variation"))
def marine(sr=DEFAULT_SR, kind="sperm_whale", length=12.0, rate=0.0, muscle=150.0, diameter=0.06, count=20, dur=4.0, seed=0):
    k = C._choice(kind, MARINE, "kind")
    rng = _rng(seed, 4)
    s = int(seed)
    dur = float(np.clip(dur, 3.0 if k in ("seal", "walrus", "orca") else 0.5, 60.0))
    y = np.zeros(int((dur + 1.0) * KS))
    hp = 30.0
    if k == "seal":
        for i in range(int(rng.integers(2, 5))):
            _put(y, _damp(SEAL_KNOCK_HZ, 0.002, 0.02), 0.05 + 0.3 * i, rng.uniform(0.7, 1.0))
        m = int(min(2.0, dur - 1.2) * KS)
        roar = _bp(rng.normal(size=m), 600.0, 0.5) * (1 + 0.5 * C._slow(m, rng, 15.0)) * _gate(m, 0.3, 0.5)
        _put(y, 0.4 * roar, 1.2)
    elif k == "sea_lion":
        r = rate or 2.5
        for i in range(int(dur * r * 0.8)):
            _put(y, _voice([(0, 450), (1, 380)], 0.15, 6, 0.25, noise=0.3, seed=s + i), 0.05 + i / r, rng.uniform(0.7, 1.0))
    elif k == "walrus":
        per = 1.0 / rate if rate else WALRUS_KNOCK_S
        nk = max(1, int((dur - 1.5) / per))
        for i in range(nk):
            _put(y, C._lp(_damp([500.0, 1300.0], 0.003, 0.03) + 0.3 * rng.normal(size=int(0.03 * KS)) * np.exp(-_t(0.03) / 0.002), 6000.0),
                 0.05 + i * per, rng.uniform(0.8, 1.0))
        bell = sum(a * np.sin(TWO_PI * f * _t(1.5)) for f, a in ((400.0, 1.0), (1080.0, 0.4), (1900.0, 0.2))) * np.exp(-_t(1.5) / 0.4)
        _put(y, 0.5 * bell * _gate(len(bell), 0.005, 0.05), 0.05 + nk * per)
    elif k == "orca":
        d = 1.0
        prr = C._arc(int(d * KS), ORCA["prr"])
        u = np.cumsum(prr) / KS
        tick = np.diff(np.floor(u), prepend=0.0) > 0
        x = np.convolve(tick.astype(float), _gabor(6000.0, 8e-5), "same") * _gate(len(u), 0.05, 0.1)
        _put(y, C._unit(x), 0.05)
        _put(y, 0.6 * _tone(ORCA["whistle"], min(1.2, dur - 1.3), (1.0, 0.1)), 1.2)
    elif k == "sperm_whale":
        ipi = sperm_ipi_ms(length) * 1e-3
        r = rate or SPERM["rate_male"]
        t = 0.05
        while t < dur - 0.05:
            _put(y, _sperm_click(ipi, rng), t, rng.uniform(0.8, 1.0))
            t += rng.uniform(0.95, 1.05) / r
    elif k == "snapping_shrimp":
        r = rate or 400.0
        lo, hi = SHRIMP_BAND
        for t in np.sort(rng.uniform(0.0, dur, rng.poisson(r * dur))):
            snap = _gabor(rng.uniform(lo, hi), 1.2e-4)
            _put(y, snap, t, 10 ** rng.uniform(-1.5, 0.0))
        hp = 500.0
    elif k in ("fish_grunt", "fish_drum"):
        fm = float(np.clip(muscle, 50.0, 400.0))
        pulse = _damp(2.0 * fm, 1.0 / (TWO_PI * fm * 0.4), 4.0 / fm)
        r = rate or (1.5 if k == "fish_grunt" else 7.0)
        t = 0.05
        while t < dur - 0.4:
            npl = int(rng.integers(20, 50)) if k == "fish_grunt" else 3
            for j in range(npl):
                _put(y, pulse, t + j / fm, np.sin(np.pi * (j + 0.5) / npl))
            t += 1.0 / r * rng.uniform(0.8, 1.2) + npl / fm
    elif k == "sea_urchin":
        fr = urchin_hz(diameter)
        click = _damp(fr, 5.0 / (math.pi * fr), 0.03)
        t = 0.05
        while t < dur - 0.3:
            for _ in range(int(rng.integers(5, 15))):
                _put(y, click + 0.3 * _bp(rng.normal(size=len(click)), 4000.0, 1.0) * np.exp(-_t(0.03) / 0.001), t, rng.uniform(0.3, 1.0))
                t += rng.exponential(1.0 / 30.0)
            t += rng.uniform(0.2, 0.8)
        hp = 200.0
    else:
        n = len(y)
        turns = np.zeros(n)
        tt = rng.uniform(0.3, 1.5)
        while tt < dur - 0.5:
            turns += np.exp(-0.5 * ((np.arange(n) / KS - tt) / 0.25) ** 2)
            tt += rng.uniform(1.5, 3.5)
        for i in range(int(np.clip(count, 1, 200))):
            u = np.mod(np.arange(n) * rng.uniform(3.0, 8.0) / KS + rng.random(), 1.0)
            y += np.sin(np.pi * u) ** 4 * rng.uniform(0.3, 1.0)
        y = _bp(rng.normal(size=n), 500.0, 0.7) * (0.15 * y / max(1, count) + turns)
    if k in ("seal", "walrus", "orca", "sperm_whale", "fish_grunt", "fish_drum"):
        y = y + 0.1 * _bp(rng.normal(size=len(y)), 200.0, 0.5) * _gate(len(y), 0.3, 0.3)     # sea noise
    return _fin(y, sr, peak=0.7, hp=hp)


# ------------------------------------------------------------------------------------------ 5. insects
WINGBEAT = {"wasp": (160.0, 2400.0), "hornet": (110.0, 1500.0), "bumblebee": (180.0, 1600.0)}   # Hz, body band Hz
LOCUST_HZ = 19.0
DRAGONFLY_HZ = 30.0
BEETLE_HZ = (70.0, 800.0)
TERMITE = dict(knock_hz=25.0, knocks=(3, 6), every=1.0)
BEE_HUM = 230.0
QUEEN_PIPE = 450.0
CICADAS = {          # carrier Hz, resonance Q, timbal pulse rate Hz, pattern
    "green_grocer": (4300.0, 6.0, 230.0, "steady"),
    "okanagana": (7000.0, 5.0, 550.0, "steady"),
    "periodical": (1300.0, 4.0, 200.0, "phrase"),
    "dog_day": (4500.0, 8.0, 200.0, "swell"),
    "mediterranean": (4000.0, 6.0, 300.0, "echemes"),
}
INSECTS = ("wasp", "hornet", "bumblebee", "locust", "dragonfly", "beetle", "termites", "ant_colony", "cicada", "hive")


def _cicada(species, dur, rng):
    fc, q, pr, pat = CICADAS[species]
    n = int(round(dur * KS))
    t = np.arange(n) / KS
    tick = np.diff(np.floor(t * pr * (1.0 + 0.01 * C._slow(n, rng, 1.0)) + rng.random()), prepend=0.0) > 0
    x = _bp(tick.astype(float), fc, q) + _bp(tick.astype(float), fc * 1.4, q) * 0.4
    if pat == "phrase":
        env = np.where(np.mod(t, 2.5) < 1.8, np.sin(np.pi * np.minimum(np.mod(t, 2.5) / 1.8, 1.0)) ** 0.5, 0.0)
    elif pat == "swell":
        env = np.sin(np.pi * t / dur) ** 1.5
    elif pat == "echemes":
        u = np.mod(t * 5.0, 1.0)
        env = np.where(u < 0.5, np.sin(np.pi * u / 0.5) ** 2, 0.0)
    else:
        env = np.ones(n)
    return x * env * _gate(n, 0.1, 0.2)


@sfx("insect_species", "Insects: wasp (160 Hz wings), hornet (110 Hz, lower body band), bumblebee (180 Hz), locust (flight: 19 Hz wingbeat thrum "
     "and a crackle on each downstroke, `count` of them), dragonfly (two wing pairs at 30 Hz, a dry whirr), beetle (70 Hz drone), "
     "termites (soldiers drumming bursts at 25 knocks a second, wood crunching), ant_colony (rustle of feet and stridulation chirps), "
     "cicada (by species: timbal pulse rate through a resonance), hive (colony hum of fanning bees with queen piping).",
     kind=("bumblebee", " | ".join(INSECTS)), species=("green_grocer", "cicada: " + " | ".join(CICADAS)),
     count=(1, "locust: insects in flight; hive / termites / ants: x density"), proximity=(0.7, "wasp / hornet / bumblebee / beetle: 0 far .. 1 at the ear"),
     dur=(3.0, "s"), seed=(0, "variation"))
def insect_species(sr=DEFAULT_SR, kind="bumblebee", species="green_grocer", count=1, proximity=0.7, dur=3.0, seed=0):
    k = C._choice(kind, INSECTS, "kind")
    rng = _rng(seed, 5)
    dur = float(np.clip(dur, 0.5, 60.0))
    if k in WINGBEAT:
        f0, band = WINGBEAT[k]
        return C._buzz("bee", sr, f0, 0.5, 0.5, proximity, band, dur, seed)
    if k == "beetle":
        return C._buzz("fly", sr, BEETLE_HZ[0], 0.3, 0.5, proximity, BEETLE_HZ[1], dur, seed)
    n = int(round(dur * KS))
    y = np.zeros(n + int(0.5 * KS))
    hp = 100.0
    c = int(np.clip(count, 1, 40))
    if k == "locust":
        for i in range(c):
            f = LOCUST_HZ * rng.uniform(0.92, 1.08)
            u = np.mod(np.arange(n) * f / KS + rng.random(), 1.0)
            thrum = C._lp(1.0 / (1.0 + (4.0 * np.cos(np.pi * u)) ** 2) - 0.25, 600.0)
            crack = _bp(rng.normal(size=n), 4500.0, 1.0) * np.exp(-u / 0.03)
            _put(y, (thrum + 0.6 * crack) * rng.uniform(0.4, 1.0), 0.0)
        hp = 12.0
    elif k == "dragonfly":
        for j in range(2):
            w = C.wings(sr=KS, kind="insect", rate=DRAGONFLY_HZ * (1.0 + 0.02 * j), size=1.5, dur=dur, seed=seed + j)
            _put(y, C._unit(np.asarray(w, float)), 0.0, 1.0 - 0.3 * j)
        for t in rng.uniform(0.2, dur - 0.2, int(dur * 0.8)):
            _put(y, 0.3 * _damp([3000.0, 5200.0], 0.002, 0.02), t)
    elif k == "termites":
        p = TERMITE
        for i in range(4 * c):
            t = rng.uniform(0, p["every"])
            while t < dur - 0.3:
                for j in range(int(rng.integers(p["knocks"][0], p["knocks"][1] + 1))):
                    _put(y, _damp([2500.0, 3800.0], 0.0015, 0.015), t + j / p["knock_hz"], rng.uniform(0.3, 1.0))
                t += p["every"] * rng.uniform(0.6, 1.6)
        for t in rng.uniform(0, dur, int(20 * dur * c)):
            _put(y, 0.15 * _bp(rng.normal(size=int(0.004 * KS)), 2000.0, 1.0), t)
        hp = 400.0
    elif k == "ant_colony":
        hits = (rng.random(n) < 300.0 * c / KS) * rng.uniform(0.2, 1.0, n)
        _put(y, C._hp(_bp(hits + 0.02 * rng.normal(size=n), 6000.0, 0.8), 2500.0), 0.0)
        for t in rng.uniform(0.0, dur - 0.3, int(2 * dur * c)):
            m = int(rng.uniform(0.1, 0.25) * KS)
            _put(y, 0.5 * _pulsed(m / KS, 1000.0, 3500.0, rng, 0.2, 0.0) * _gate(m), t)
        hp = 1500.0
    elif k == "cicada":
        y[:n] = _cicada(C._choice(species, CICADAS, "species"), dur, rng)
        hp = 300.0
    else:
        for i in range(12 * c):
            f = BEE_HUM * rng.uniform(0.92, 1.06)
            u = np.mod(np.cumsum(f * (1.0 + 0.02 * C._slow(n, rng, 2.0))) / KS + rng.random(), 1.0)
            y[:n] += (1.0 / (1.0 + (8.0 * np.cos(np.pi * u)) ** 2)) * rng.uniform(0.4, 1.0)
        y = _bp(y, 600.0, 0.5) + 0.3 * _bp(y, 2600.0, 3.0)
        if rng.random() < 0.7:                              # a virgin queen tooting: a few 0.35 s toots in a row
            t0 = rng.uniform(0.3, max(0.4, dur - 3.0))
            toot = 0.15 * float(np.max(np.abs(y))) * _tone([(0, QUEEN_PIPE), (1, QUEEN_PIPE * 0.97)], 0.35, (1.0, 0.3))
            for j in range(int(rng.integers(3, 7))):
                _put(y, toot, t0 + 0.45 * j)
        hp = 80.0
    return _fin(y, sr, peak=0.6, hp=hp)


# ------------------------------------------------------------------------------------------ 6. animal bells
BELLS = {"sheep": (1400.0, 0.25, 60.0), "goat": (1900.0, 0.2, 50.0), "cow": (620.0, 0.45, 600.0)}   # Hz, decay s, animal kg
BELL_MODES = ((1.0, 1.0), (1.58, 0.6), (2.37, 0.35), (3.1, 0.2))
WALK_OF_TROT = 0.7                    # walking stride rate re the trot rate


def bell_strike_rate(mass):
    """Clapper strikes per second of a bell on a walking animal of `mass` kg: two per walking stride."""
    return 2.0 * WALK_OF_TROT * C.stride_pace("trot", mass) / 240.0


@sfx("animal_bell", "Bells on grazing animals: sheep, goat or cow bells (sheet-metal modes), the clapper striking twice per stride on walkers "
     "(stride rate from the animal's mass) and in sparse bursts on grazers.",
     kind=("sheep", " | ".join(BELLS)), animals=(4, "bells"), walk=(0.5, "0..1 share of the animals walking"), dur=(8.0, "s"), seed=(0, "variation"))
def animal_bell(sr=DEFAULT_SR, kind="sheep", animals=4, walk=0.5, dur=8.0, seed=0):
    f0, tau, mass = BELLS[C._choice(kind, BELLS, "kind")]
    rng = _rng(seed, 6)
    dur = float(np.clip(dur, 0.5, 60.0))
    y = np.zeros(int((dur + 4 * tau) * KS))
    for i in range(int(np.clip(animals, 1, 30))):
        f = f0 * rng.uniform(0.85, 1.15)
        tt = _t(4 * tau)
        ring = sum(a * np.sin(TWO_PI * f * r * tt) * np.exp(-tt * r / tau) for r, a in BELL_MODES) * np.minimum(1.0, tt / 0.001)
        g = rng.uniform(0.3, 1.0)
        walking = i < math.ceil(float(np.clip(walk, 0.0, 1.0)) * int(np.clip(animals, 1, 30)) - 1e-9)
        t = rng.uniform(0.0, 1.0)
        while t < dur:
            if walking:
                _put(y, ring, t, g * rng.uniform(0.5, 1.0))
                t += rng.uniform(0.85, 1.15) / bell_strike_rate(mass * rng.uniform(0.8, 1.2))
            else:
                for _ in range(int(rng.integers(1, 4))):
                    _put(y, ring, t, g * rng.uniform(0.2, 0.7))
                    t += rng.uniform(0.08, 0.25)
                t += rng.uniform(1.0, 4.0)
    return _fin(y, sr, peak=0.6, hp=200.0)


# ------------------------------------------------------------------------------------------ 7. movement
MOTION = ("wingbeat", "paws_wood", "claws", "swim", "dive")


def paddle_hz(mass):
    """Paddling strokes per second of a swimming quadruped of `mass` kg: its trot stride rate."""
    return C.stride_pace("trot", mass) / 240.0


@sfx("animal_motion", "Animal movement: wingbeat (flaps at 4.8 M^-1/3 Hz for a bird of M kg, the band lower for bigger wings), paws_wood "
     "(a dog trotting on a wooden floor: soft pads and claw ticks, footfall rate from its mass), claws (scrabbling on a hard floor), "
     "swim (an animal paddling: strokes at its stride rate, water swish and bubbles), dive (a body of that mass entering the water).",
     kind=("wingbeat", " | ".join(MOTION)), mass=(0.0, "kg, 0 = the kind's own (wingbeat 0.4 pigeon, others 25 dog)"),
     dur=(2.0, "s"), seed=(0, "variation"))
def animal_motion(sr=DEFAULT_SR, kind="wingbeat", mass=0.0, dur=2.0, seed=0):
    k = C._choice(kind, MOTION, "kind")
    rng = _rng(seed, 7)
    dur = float(np.clip(dur, 0.3, 30.0))
    if k == "wingbeat":
        m = float(mass) or 0.4
        return C.wings(sr=sr, kind="bird", rate=flap_hz(m), size=(np.clip(m, 0.002, 15.0) / 0.4) ** (1.0 / 3.0), dur=dur, seed=seed)
    m = float(np.clip(mass or 25.0, 1.0, 200.0))
    y = np.zeros(int((dur + 1.0) * KS))
    if k == "paws_wood":
        ioi = 60.0 / C.stride_pace("trot", m)
        for i, t in enumerate(np.arange(0.03, dur, ioi)):
            pad = C._step("wood", i, "trot", ioi, float(np.clip(m / 25.0, 0.3, 4.0)), "barefoot", 0.5, int(seed))
            _put(y, 0.5 * C._unit(pad), t + rng.normal(0.0, 0.01 * ioi))
            _put(y, FA._claw(int(seed) + i) * rng.uniform(0.3, 0.7), t + 0.004 + rng.uniform(0, 0.01))
    elif k == "claws":
        t = 0.03
        while t < dur:
            _put(y, FA._claw(int(seed) + int(t * 1000)), t, rng.uniform(0.3, 1.0))
            t += rng.exponential(1.0 / 14.0)
    elif k == "swim":
        f = paddle_hz(m)
        for i, t in enumerate(np.arange(0.05, dur - 0.2, 1.0 / f)):
            q = int(0.5 / f * KS)
            sw = _bp(rng.normal(size=q), rng.uniform(500, 900), 0.8) * np.sin(np.pi * np.arange(q) / q) ** 2
            _put(y, sw, t, rng.uniform(0.6, 1.0))
            for _ in range(int(rng.integers(1, 3))):
                _put(y, np.asarray(REGISTRY["bubble"]["fn"](sr=KS, freq=float(rng.uniform(500, 1500))), float), t + rng.uniform(0.02, 0.2), 0.3)
    else:
        size = float(np.clip(0.2 * m ** (1.0 / 3.0), 0.05, 2.0))
        x = np.asarray(REGISTRY["splash"]["fn"](sr=KS, size=size, dur=dur, seed=int(seed)), float)
        _put(y, x, 0.0)
    return _fin(y, sr, peak=0.7, hp=30.0)
