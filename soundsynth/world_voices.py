"""World vocal styles, voice qualities and the supporter chant, built on soundsynth.choir (sung phrases) and soundsynth.speech.

* ``world_vocal`` (sfx) kind=
  - ``qawwali``: a lead singer's melismatic call (one vowel over a run of sixteenths in a Kafi-like scale), the
    chorus answering with a syllabic refrain, hand claps on every beat, a harmonium drone and a tabla kaherva.
  - ``call``: a solo call to prayer in style (no text, vowels and syllables): long held notes, melismatic turns, long
    final notes and breaths between phrases on a maqam in true cents (neutral seconds and thirds), rising through the
    phrases, with an echo.
  - ``joik``: a Sami joik: a short anhemitonic pentatonic motif with leaps, repeated with variation; every note
    pulsed by glottal re-articulations at a few per second on vocables (lo, voi, na).
  - ``pygmy``: Aka / BaAka polyphony: three parts on a 12-pulse cycle whose onsets interlock (each sings on its own
    third of the pulses), the women and the men's upper part yodelling (chest on "o", head voice on "i").
  - ``kecak``: Balinese kecak: three groups of men shouting "cak" on interlocking 3+3+2 rotations of an 8-pulse
    cycle, together on every pulse, and a sung "pung" on the strong pulses.
* ``voice_quality`` (instrument): a sung note as a child, an elderly singer (5 Hz tremor, rough, breathy), a hoarse
  (smoker's) voice (rough, breathy, period doubling) or a singer with a cold (nasals sung as oral stops, dull).
  The speaking voices are ``speech`` presets: voice=elderly_male|elderly_female|hoarse|cold.
* ``supporter_chant`` (sfx): stadium supporters: unison (the crowd sings a tune in French, loosely together, over the
  ultras' drums), call_response (a leader shouts a line through a megaphone, the crowd answers), clap (the crowd
  claps x.x.xxx. and shouts on the next bar).
"""
from __future__ import annotations

import math

import numpy as np

from . import choir as C
from . import filters as FL
from . import speech as SP
from .compose import CENTS_SCALES
from .core import DEFAULT_SR
from .creatures import handclap
from .drums import render_drum
from .everyday import stadium
from .fx import apply_chain
from .instruments import instrument, render_note
from .notes import to_hz
from .sfx import sfx
from .vocal_styles import shout_speech


def _midi(note) -> float:
    return 69.0 + 12.0 * math.log2(to_hz(note) / 440.0)


def _put(buf, x, t, sr, g=1.0):
    i = int(round(t * sr))
    if 0 <= i < len(buf):
        m = min(len(x), len(buf) - i)
        buf[i:i + m] += g * np.asarray(x[:m], float)


def _mix(parts: dict, gains: dict) -> np.ndarray:
    n = max(len(p) for p in parts.values())
    y = np.zeros(n)
    for k, p in parts.items():
        y[:len(p)] += gains.get(k, 1.0) * p
    return y


def _mono(y) -> np.ndarray:
    y = np.asarray(y, float)
    return y.mean(axis=1) if y.ndim == 2 else y


def _fin(y, sr, peak=0.8) -> np.ndarray:
    y = FL.highpass(np.asarray(y, float), 40.0, sr)
    m = min(len(y) // 2, int(0.006 * sr))
    w = np.sin(0.5 * np.pi * np.arange(m) / m) ** 2
    y[:m] *= w
    y[-m:] *= w[::-1]
    pk = float(np.max(np.abs(y)))
    return y * (peak / pk) if pk > 0 else y


def _sing(notes, sr, **kw) -> np.ndarray:
    return C.sing_phrase(notes, sr, stereo=False, **kw)


def _echo(y, sr, mix):
    if mix <= 0:
        return y
    return _mono(apply_chain(y, [{"type": "reverb", "mix": float(mix), "size": 0.85, "damp": 0.5}], sr))


def _scale_pitch(scale_cents, tonic_midi, k):
    """Degree k (any integer, octaves wrap) of a scale in cents -> MIDI (fractional)."""
    n = len(scale_cents)
    return tonic_midi + (scale_cents[k % n] + 1200.0 * (k // n)) / 100.0


# ==============================================================================================
# qawwali
# ==============================================================================================
KAFI = (0, 200, 300, 500, 700, 900, 1000)        # raga Kafi-like scale (Dorian), cents
QAWWALI_REFRAIN = ((0.0, 4, 1.0), (1.0, 5, 0.5), (1.5, 4, 0.5), (2.0, 3, 1.0), (3.0, 2, 0.5), (3.5, 1, 0.5),
                   (4.0, 0, 2.0))               # (beat, degree, beats) of the chorus answer
QAWWALI_WORDS = "ma-la-ro ma-la-re ho"          # vocables, one per refrain note
KAHERVA = ("dha", "ge", "na", "ti", "na", "ka", "dhi", "na")    # one bol per half beat
_BOL = {"dha": ("ge", "na"), "ge": ("ge",), "na": ("na",), "ti": ("ke",), "ka": ("ke",), "dhi": ("ge", "na")}


def qawwali_plan(tonic="A3", bpm=96.0, cycles=1, seed=0) -> dict:
    """Lead call (2 bars: a held note, a melisma of 16 sixteenths, a landing note), chorus answer (2 bars)."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 31])
    b = 60.0 / float(np.clip(bpm, 60.0, 160.0))
    T0 = _midi(tonic)
    lead, chorus, calls, resp = [], [], [], []
    t = 0.0
    for _ in range(int(np.clip(cycles, 1, 8))):
        k = 4
        lead.append((t, _scale_pitch(KAFI, T0, k), 2 * b, 1.0))
        for j in range(16):
            k = int(np.clip(k + rng.choice((-1, -1, 1, 1, 2, -2)), 0, 9))
            lead.append((t + (2 + 0.25 * j) * b, _scale_pitch(KAFI, T0, k), 0.25 * b, 0.9))
        lead.append((t + 6 * b, _scale_pitch(KAFI, T0, int(rng.choice((0, 4)))), 2 * b, 1.0))
        calls.append((t, t + 8 * b))
        t += 8 * b
        chorus += [(t + bt * b, _scale_pitch(KAFI, T0, d), du * b * 0.95, 1.0) for bt, d, du in QAWWALI_REFRAIN]
        resp.append((t, t + 8 * b))
        t += 8 * b
    return dict(lead=lead, chorus=chorus, calls=calls, responses=resp, beat=b, end=t,
                claps=[i * b for i in range(int(round(t / b)))])


def qawwali_parts(sr=DEFAULT_SR, tonic="A3", bpm=96.0, cycles=1, seed=0) -> dict:
    P = qawwali_plan(tonic, bpm, cycles, seed)
    b, n = P["beat"], int((P["end"] + 1.0) * sr)
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 32])
    lead = _sing(P["lead"], sr, voice="tenor", lyrics="aa", style="belt", vibrato=25.0, seed=seed)
    words = " ".join([QAWWALI_WORDS] * len(P["responses"]))
    chorus = _sing(P["chorus"], sr, section="men", singers=6, lyrics=words, style="belt", effort=1.15,
                   legato=False, seed=seed + 1)
    claps = np.zeros(n)
    pool = [handclap(sr=sr, cup=float(rng.uniform(0.2, 0.7)), seed=int(seed) * 7 + i) for i in range(6)]
    for tc in P["claps"]:
        for _ in range(4):                             # four clappers
            _put(claps, pool[rng.integers(len(pool))], tc + rng.normal(0, 0.008) + 0.01, sr, rng.uniform(0.6, 1.0))
    harm = np.zeros(n)
    f = to_hz(tonic) / 2
    for t0, _ in P["calls"] + P["responses"]:
        for fr in (f, f * 1.5):
            _put(harm, render_note("harmonium", fr, 8 * b - 0.1, sr, 0.35), t0, sr)
    tabla = np.zeros(n)
    tune = 2.0 * to_hz(tonic)
    for i in range(int(round(P["end"] / (b / 2)))):
        bol = KAHERVA[i % len(KAHERVA)]
        for st in _BOL[bol]:
            _put(tabla, render_drum("tabla", sr, 0.8 if i % 8 == 0 else 0.55, tune=tune, stroke=st), i * b / 2 + 0.01, sr)
    return dict(lead=lead, chorus=chorus, claps=claps, harmonium=harm, tabla=tabla)


# ==============================================================================================
# call (adhan-like melismatic solo on a maqam)
# ==============================================================================================
CALL_SYLLABLES = ("a", "la", "ha", "ya", "a", "la")


def call_plan(tonic="C4", maqam="maqam_rast", phrases=4, seed=0) -> dict:
    """Phrases of held note + melismatic turn + long final note, centred on a rising degree, breaths between."""
    if maqam not in CENTS_SCALES or not maqam.startswith("maqam"):
        raise ValueError(f"maqam must be one of {', '.join(k for k in CENTS_SCALES if k.startswith('maqam'))}")
    sc = CENTS_SCALES[maqam]
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 33])
    T0 = _midi(tonic)
    notes, spans, lyr = [], [], []
    t = 0.2
    for p in range(int(np.clip(phrases, 1, 12))):
        c = (0, 2, 2, 4, 4, 2, 0)[p % 7]
        t0 = t
        seq = [(c, rng.uniform(1.0, 1.5))]
        seq += [(c + d, rng.uniform(0.13, 0.2)) for d in (1, 0, -1, 0, 1, 2, 1, 0)]
        seq.append((max(c - (1 if p % 2 else 0), 0), rng.uniform(1.6, 2.2)))
        for j, (k, d) in enumerate(seq):
            notes.append((t, _scale_pitch(sc, T0, k), d, 1.0 if j in (0, len(seq) - 1) else 0.85))
            lyr.append(CALL_SYLLABLES[p % len(CALL_SYLLABLES)] if j == 0 else "_")
            t += d
        spans.append((t0, t, c))
        t += rng.uniform(1.0, 1.5)
    return dict(notes=notes, lyrics=" ".join(lyr), phrases=spans, end=t, scale=sc, tonic=T0)


# ==============================================================================================
# joik
# ==============================================================================================
PENTA_MINOR = (0, 300, 500, 700, 1000)          # anhemitonic pentatonic, cents
JOIK_VOCABLES = ("lo", "voi", "na", "lu", "lo")


def joik_plan(tonic="D3", pulse=4.5, cycles=3, seed=0) -> dict:
    """A 5-note motif (2 or 3 pulses a note, leaps of up to 3 degrees), repeated with one note varied each time;
    every pulse is a re-articulated note."""
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 34])
    p = 1.0 / float(np.clip(pulse, 2.0, 8.0))
    T0 = _midi(tonic)
    k, motif = 5, []
    for _ in range(5):
        k = int(np.clip(k + rng.choice((-3, -2, -1, 1, 2, 3)), 0, 9))
        motif.append([k, int(rng.choice((2, 3)))])
    motif[-1][0] = int(rng.choice((0, 5)))
    notes, lyr, degs = [], [], []
    t = 0.05
    for c in range(int(np.clip(cycles, 1, 12))):
        if c:
            j = int(rng.integers(0, 4))
            motif[j][0] = int(np.clip(motif[j][0] + rng.choice((-1, 1)), 0, 9))
        for j, (k, npulse) in enumerate(motif):
            for q in range(npulse):
                notes.append((t, _scale_pitch(PENTA_MINOR, T0, k), p, 1.0 if q == 0 else 0.8))
                lyr.append(JOIK_VOCABLES[j] if q == 0 else "_")
                degs.append(k)
                t += p
    return dict(notes=notes, lyrics=" ".join(lyr), degrees=degs, pulse=p, end=t, tonic=T0)


# ==============================================================================================
# Aka / BaAka polyphony
# ==============================================================================================
AKA_PENTA = (0, 200, 400, 700, 900)             # anhemitonic pentatonic, cents
# part: voice, onsets on the 12-pulse cycle, pulses held, degree pairs (alternated: low = chest "o", high = head "i")
AKA_PARTS = {
    "bass": dict(voice="baritone", onsets=(0, 3, 6, 9), hold=2, degs=((0, 3), (2, 0), (3, 1)), lift=-5),
    "women": dict(voice="alto", onsets=(1, 4, 7, 10), hold=2, degs=((5, 8), (6, 9), (4, 8)), lift=0),
    "yodel": dict(voice="tenor", onsets=(2, 5, 8, 11), hold=1, degs=((5, 10), (4, 11), (6, 10)), lift=0),
}


def pygmy_plan(tonic="C3", pulse=0.2, cycles=3, seed=0) -> dict:
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 35])
    p = float(np.clip(pulse, 0.12, 0.4))
    T0 = _midi(tonic)
    out = {}
    for name, a in AKA_PARTS.items():
        notes, lyr = [], []
        for c in range(int(np.clip(cycles, 1, 12))):
            lo, hi = a["degs"][int(rng.integers(len(a["degs"])))]
            for j, on in enumerate(a["onsets"]):
                k = lo if j % 2 == 0 else hi
                notes.append((0.05 + (12 * c + on) * p, _scale_pitch(AKA_PENTA, T0, k) + a["lift"] + 12.0 * (name != "bass"),
                              a["hold"] * p * 0.9, 1.0))
                lyr.append("o" if k == lo else "i")
        out[name] = dict(notes=notes, lyrics=" ".join(lyr))
    return dict(parts=out, pulse=p, end=0.05 + 12 * p * int(np.clip(cycles, 1, 12)))


def pygmy_parts(sr=DEFAULT_SR, tonic="C3", pulse=0.2, cycles=3, seed=0) -> dict:
    P = pygmy_plan(tonic, pulse, cycles, seed)
    return {name: _sing(q["notes"], sr, voice=AKA_PARTS[name]["voice"], singers=2, lyrics=q["lyrics"], style="pop",
                        vibrato=0.0, legato=False, falsetto="break", effort=1.05, seed=seed + 3 * i)
            for i, (name, q) in enumerate(P["parts"].items())}


# ==============================================================================================
# kecak
# ==============================================================================================
KECAK = ((0, 3, 6), (1, 4, 7), (2, 5))          # groups on an 8-pulse cycle: rotations of 3+3+2, all pulses covered
KECAK_F0 = (150.0, 175.0, 130.0)                # each group's shouting pitch, Hz


CAK_LEAD, CAK_LEN = 0.035, 0.09                # s of "c" before the vowel onset (on the pulse), s of vowel + k after


def _cak(sr, f0, seed) -> np.ndarray:
    """One shouted "cak", cut CAK_LEAD before its vowel onset (half the peak level) to CAK_LEN after it."""
    y = np.asarray(SP.render_speech(phonemes="CH AH K", sr=sr, voice="male", pitch=f0, effort=0.9, rate=2.0,
                                    intonation="flat", seed=seed), float)
    k = np.convolve(np.abs(y), np.ones(int(0.005 * sr)) / int(0.005 * sr), "same")
    i = int(np.flatnonzero(k > 0.5 * k.max())[0])
    y = y[max(0, i - int(CAK_LEAD * sr)):i + int(CAK_LEN * sr)].copy()
    m = int(0.02 * sr)
    y[-m:] *= np.cos(0.5 * np.pi * np.arange(m) / m) ** 2
    y[:int(0.002 * sr)] *= np.linspace(0.0, 1.0, int(0.002 * sr))
    return y / (np.max(np.abs(y)) + 1e-12)


def kecak_parts(sr=DEFAULT_SR, pulse=0.15, cycles=4, men=8, pung=True, seed=0) -> dict:
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 36])
    p = float(np.clip(pulse, 0.1, 0.3))
    cyc = int(np.clip(cycles, 1, 16))
    men = int(np.clip(men, 1, 24))
    n = int((0.05 + 8 * p * cyc + 0.6) * sr)
    out = {}
    for g, pat in enumerate(KECAK):
        pool = [_cak(sr, KECAK_F0[g] * rng.uniform(0.92, 1.08), int(seed) * 31 + 4 * g + i) for i in range(4)]
        y = np.zeros(n)
        for c in range(cyc):
            for on in pat:
                for _ in range(men):
                    _put(y, pool[rng.integers(len(pool))], 0.05 - CAK_LEAD + (8 * c + on) * p + rng.normal(0, 0.006), sr,
                         rng.uniform(0.6, 1.0))
        out[f"group{g + 1}"] = y / math.sqrt(men)
    if pung:
        notes = [(0.05 + (8 * c + on) * p, 43.0, 1.6 * p, 1.0) for c in range(cyc) for on in (0, 4)]
        y = _sing(notes, sr, voice="bass", lyrics=" ".join(["pung"] * len(notes)), style="pop", vibrato=0.0,
                  legato=False, seed=seed)
        out["pung"] = np.pad(y, (0, max(0, n - len(y))))[:n]
    return out


# ==============================================================================================
# world_vocal sfx
# ==============================================================================================
WORLD_KINDS = ("qawwali", "call", "joik", "pygmy", "kecak")


@sfx("world_vocal", "World vocal styles: qawwali (melismatic lead, chorus answer, claps, harmonium, tabla), call (a melismatic solo call in "
     "the style of the adhan, no text, on a maqam in true cents, with echo), joik (Sami: pentatonic motif pulsed by glottal "
     "re-articulations), pygmy (Aka polyphony: three interlocking parts on a 12-pulse cycle, yodelled), kecak (Balinese: groups "
     "of men shouting 'cak' on interlocking 3+3+2 patterns).",
     kind=("qawwali", " | ".join(WORLD_KINDS)),
     tonic=("", "tonic note (empty = the style's own: qawwali A3, call C4, joik D3, pygmy C3)"),
     tempo=(0.0, "0 = the style's own; qawwali bpm (96), joik pulses per second (4.5), pygmy / kecak pulse s (0.2 / 0.15)"),
     cycles=(0, "repeats: qawwali call+answer pairs (1), call phrases (4), joik motifs (3), pygmy / kecak cycles (3 / 4); 0 = default"),
     maqam=("maqam_rast", "call: " + "|".join(k for k in CENTS_SCALES if k.startswith("maqam"))),
     echo=(0.3, "call: reverb mix 0..1"),
     instruments=(True, "qawwali: claps, harmonium and tabla under the voices"),
     men=(8, "kecak: men per group"), seed=(0, "variation"))
def world_vocal(sr=DEFAULT_SR, kind="qawwali", tonic="", tempo=0.0, cycles=0, maqam="maqam_rast", echo=0.3,
                instruments=True, men=8, seed=0):
    k = str(kind).lower()
    if k not in WORLD_KINDS:
        raise ValueError(f"kind must be one of {'|'.join(WORLD_KINDS)}, got {kind!r}")
    tn = lambda d: str(tonic) if tonic else d      # noqa: E731
    tp = lambda d: float(tempo) if tempo and float(tempo) > 0 else d      # noqa: E731
    cy = lambda d: int(cycles) if int(cycles) > 0 else d      # noqa: E731
    seed = int(seed)
    if k == "qawwali":
        P = qawwali_parts(sr, tn("A3"), tp(96.0), cy(1), seed)
        if not instruments:
            P = {q: P[q] for q in ("lead", "chorus")}
        y = _mix(P, dict(lead=1.0, chorus=0.8, claps=0.25, harmonium=0.25, tabla=0.35))
    elif k == "call":
        P = call_plan(tn("C4"), str(maqam), cy(4), seed)
        y = _sing(P["notes"], sr, voice="tenor", lyrics=P["lyrics"], style="belt", vibrato=20.0, vib_rate=5.5, seed=seed)
        y = _echo(y, sr, float(np.clip(echo, 0.0, 1.0)))
    elif k == "joik":
        P = joik_plan(tn("D3"), tp(4.5), cy(3), seed)
        y = _sing(P["notes"], sr, voice="baritone", lyrics=P["lyrics"], style="pop", vibrato=0.0, legato=False,
                  effort=1.15, seed=seed)
    elif k == "pygmy":
        y = _mix(pygmy_parts(sr, tn("C3"), tp(0.2), cy(3), seed), {})
    else:
        y = _mix(kecak_parts(sr, tp(0.15), cy(4), men, True, seed), dict(pung=0.5))
    return _fin(y, sr)


# ==============================================================================================
# voice qualities (sung)
# ==============================================================================================
QUALITIES = {
    "child": dict(voice="treble", style="children"),
    "elderly": dict(style="elderly", vib_cycle=True),
    "hoarse": dict(style="hoarse", sub=0.35, effort=1.15),
    "cold": dict(style="classical", bright=0.6),
}


def denasal_syllable(vowel: str, lang: str) -> str:
    """A syllable as raw phonemes with its nasals turned into oral stops (a hum becomes "uh")."""
    if C._special(vowel):
        return "uh" if str(vowel).lower() in C._HUMS else vowel
    return "/" + " ".join(SP.DENASAL.get(q, q) for q in C._phones(str(vowel), lang)) + "/"


@instrument("voice_quality", "Sung note with a voice quality: child (treble voice), elderly (5 Hz tremor, rough, breathy), hoarse "
            "(smoker: rough, breathy, period doubling), cold (nasals sung as oral stops: ma -> ba, dull).",
            family="voice", span=("C3", "C5"),
            quality=("elderly", "|".join(QUALITIES)),
            voice=("auto", "auto (by pitch)|bass|baritone|tenor|alto|mezzo|soprano (child: always treble)"),
            vowel=("ah", "vowel or syllable (ah, la, ma, ...)"), lang=("la", "how a syllable is read: la|en|es|fr|de|it"),
            seed=(0, "which singer / take"))
def voice_quality(freq, dur, sr=DEFAULT_SR, vel=1.0, quality="elderly", voice="auto", vowel="ah", lang="la", seed=0):
    q = str(quality).lower()
    if q not in QUALITIES:
        raise ValueError(f"quality must be one of {'|'.join(QUALITIES)}, got {quality!r}")
    kw = dict(QUALITIES[q])
    kw.setdefault("voice", voice)
    v = denasal_syllable(str(vowel), str(lang)) if q == "cold" else str(vowel)
    return C._note(freq, dur, sr, vel, vowel=v, singers=1, lang=str(lang), seed=int(seed), **kw)


# ==============================================================================================
# supporter chant
# ==============================================================================================
# (beat, semitones above the tonic, beats) of a two-bar tune on "a-llez a-llez a-llez"; the crowd lyric repeats it
SUPPORTER_TUNE = ((0.0, 0, 0.5), (0.5, 4, 1.0), (1.5, 0, 0.5), (2.0, 4, 1.0), (3.0, 7, 0.5), (3.5, 9, 0.5),
                  (4.0, 7, 1.0), (5.0, 4, 1.0), (6.0, 2, 1.0))
SUPPORTER_LYRICS = "a-llez a-llez a-llez o-lé o-lé"
CLAP_BAR = (0.0, 1.0, 2.0, 2.5, 3.0)            # x.x.xxx. in eighths of a 4/4 bar, as beats
CHANT_KINDS = ("unison", "call_response", "clap")


def supporter_plan(kind="unison", bpm=120.0, bars=4) -> dict:
    """Crowd notes, leader calls (call_response) and clap times (clap) in seconds."""
    b = 60.0 / float(np.clip(bpm, 70.0, 180.0))
    bars = int(np.clip(bars, 2, 16)) // 2 * 2
    crowd, calls, claps, shouts = [], [], [], []
    for k in range(bars // 2):
        t0 = 0.1 + 8 * k * b
        if kind == "unison":
            crowd += [(t0 + bt * b, st, du * b * 0.9) for bt, st, du in SUPPORTER_TUNE]
        elif kind == "call_response":
            if k % 2 == 0:
                calls.append((t0, t0 + 8 * b))
            else:
                crowd += [(t0 + bt * b, st, du * b * 0.9) for bt, st, du in SUPPORTER_TUNE]
        else:
            claps += [t0 + bt * b for bt in CLAP_BAR]
            shouts.append(t0 + 4 * b)
    return dict(crowd=crowd, calls=calls, claps=claps, shouts=shouts, beat=b, end=0.1 + 4 * bars * b)


def supporter_parts(sr=DEFAULT_SR, kind="unison", bpm=120.0, bars=4, crowd=12, tonic="A2", call="allez les bleus",
                    drums=True, seed=0) -> dict:
    k = str(kind).lower()
    if k not in CHANT_KINDS:
        raise ValueError(f"kind must be one of {'|'.join(CHANT_KINDS)}, got {kind!r}")
    P = supporter_plan(k, bpm, bars)
    rng = np.random.default_rng([int(seed) & 0x7FFFFFFF, 37])
    n = int((P["end"] + 0.8) * sr)
    T0 = _midi(tonic)
    singers = int(np.clip(crowd, 2, 24))
    sing = lambda notes, lyr: _sing(notes, sr, section="men", singers=singers, lyrics=lyr, lang="fr",    # noqa: E731
                                    style="cossack", mode="shout", legato=False, dynamics=0.85, seed=int(seed))
    out = {}
    if P["crowd"]:
        reps = len(P["crowd"]) // len(SUPPORTER_TUNE)
        y = sing([(t, T0 + 12 + st, d, 1.0) for t, st, d in P["crowd"]], " ".join([SUPPORTER_LYRICS] * reps))
        out["crowd"] = FL.lowpass(y, 3500.0, sr, order=2)
    if P["calls"]:
        lead = np.zeros(n)
        for t0, _ in P["calls"]:
            s = shout_speech(str(call), sr, kind="announcer", lang="fr", seed=int(seed))
            s = FL.bandpass(FL.highpass(np.tanh(2.0 * s), 400.0, sr, order=2), 1500.0, sr, q=0.6)     # megaphone
            _put(lead, s / (np.max(np.abs(s)) + 1e-12), t0, sr)
        out["leader"] = lead
    if P["claps"]:
        cl = np.zeros(n)
        pool = [handclap(sr=sr, cup=float(rng.uniform(0.1, 0.8)), seed=int(seed) * 11 + i) for i in range(8)]
        for tc in P["claps"]:
            for _ in range(3 * singers):
                _put(cl, pool[rng.integers(len(pool))], tc + rng.normal(0, 0.012), sr, rng.uniform(0.4, 1.0))
        out["claps"] = cl / math.sqrt(3 * singers)
        shouts = [(t, T0 + 12 + 7, 0.6 * P["beat"], 1.0) for t in P["shouts"]]
        out["crowd"] = FL.lowpass(sing(shouts, " ".join(["hé"] * len(shouts))), 3500.0, sr, order=2)
    if drums and k != "clap":
        out["drums"] = stadium(sr=sr, kind="drums", bpm=float(np.clip(bpm, 100.0, 130.0)), bars=int(bars), seed=int(seed))
    out["bed"] = stadium(sr=sr, kind="wave", dur=float(np.clip(P["end"] + 0.5, 2.0, 30.0)), laps=1, seed=int(seed) + 1)
    return out


@sfx("supporter_chant", "Stadium supporters' chant: unison (the crowd sings a tune on 'allez allez allez', loosely together, over the ultras' drums), "
     "call_response (a leader shouts a line through a megaphone, the crowd answers with the tune), clap (the crowd claps x.x.xxx. and shouts on the next bar).",
     kind=("unison", " | ".join(CHANT_KINDS)), bpm=(120.0, "tempo 70..180"), bars=(4, "bars, even, 2..16"),
     crowd=(12, "voices rendered, 2..24 (each stands for many)"), tonic=("A2", "the tune's tonic, sung an octave up"),
     call=("allez les bleus", "call_response: what the leader shouts (French)"), drums=(True, "ultras' bass drums under the unison / answer"),
     seed=(0, "variation"))
def supporter_chant(sr=DEFAULT_SR, kind="unison", bpm=120.0, bars=4, crowd=12, tonic="A2", call="allez les bleus", drums=True,
                    seed=0):
    P = supporter_parts(sr, kind, bpm, bars, crowd, tonic, call, bool(drums), seed)
    y = _mix(P, dict(crowd=1.0, leader=0.8, claps=0.9, drums=0.35, bed=0.12))
    return _fin(_echo(y, sr, 0.15), sr)
