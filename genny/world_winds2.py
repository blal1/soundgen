"""World aerophones, second set: natural signal horns (bugle, clairon, trompe de chasse, lur, carnyx) and the calls they
play on their harmonic series; bagpipes of Italy, the Balkans and Brittany (zampogna, gaida, biniou); free reeds (sheng,
hulusi, chromatic harmonica, bass melodica); edge-blown flutes (multi-chamber ocarina, nose flute, siku, quena) and the
siku's hocket between two players."""
from __future__ import annotations

import numpy as np

from . import filters as F
from .acoustic import _air, _blown, _pipe_air
from .core import DEFAULT_SR, mix
from .family_v import _free_reed_raw, free_reed_voice
from .friction import _spectral_peak
from .instruments import _n, instrument, render_note
from .instruments_extra import _horn
from .more_instruments import _wind
from .notes import parse_sequence
from .spec import SpecError, layer_type
from .tubes import reed_cone, reed_tube

RHO_AIR = 1.2
C_AIR = 343.0


def _add(y, d, g):
    k = min(y.shape[0], d.shape[0])
    y[:k] += g * d[:k]
    return y


def _kind(table, kind, what="kind"):
    if kind not in table:
        raise ValueError(f"{what} must be one of {sorted(table)}")
    return table[kind]


# ----------------------------------------------------------------------------- natural signal horns
# kind: (tube fundamental Hz, body peaks (Hz, width, gain), ceiling Hz, attack s, release s, harmonics kept, rattle)
SIGNAL_HORNS = {
    "bugle": (98.00, [(1100, 450, 1.0), (2400, 600, 0.5)], 4500.0, 0.03, 0.08, 10.0, 0.0),        # G bugle, 1.75 m
    "clairon": (116.54, [(1300, 500, 1.0), (2700, 600, 0.6)], 4800.0, 0.025, 0.07, 12.0, 0.0),   # French clairon in Bb
    "trompe": (36.71, [(500, 200, 1.0), (1300, 400, 0.6)], 4200.0, 0.04, 0.15, 10.0, 0.0),       # trompe de chasse in D, 4.545 m
    "lur": (74.6, [(400, 180, 1.2), (900, 300, 0.5)], 3000.0, 0.08, 0.2, 6.0, 0.0),              # bronze-age lur, about 2.3 m
    "carnyx": (92.7, [(700, 350, 0.8), (1600, 500, 0.6)], 4500.0, 0.03, 0.1, 14.0, 0.35)}        # carnyx, 1.85 m, rattling tongue


def natural_harmonic(freq, f0):
    """Number n (2 or more) of the tube's natural harmonic n*f0 nearest `freq`, and its frequency."""
    n = max(2, int(round(float(freq) / f0)))
    return n, n * f0


@instrument("signal_horn", "Valveless signal and hunting horns on the lip-reed waveguide: bugle, clairon, trompe de chasse, lur, carnyx. "
            "`snap` 1 plays the tube's nearest natural harmonic (its 5th and 7th sit 14 and 31 cents flat of equal temperament).",
            family="brass", span=("G3", "G5"), kind=("bugle", "bugle | clairon | trompe | lur | carnyx"),
            snap=(0, "1 = sound the nearest natural harmonic of the tube instead of the written note"),
            pitch=(0.0, "Hz of the tube's fundamental (0 = the kind's: bugle G2, clairon Bb2, trompe D1, lur 75, carnyx 93)"))
def signal_horn(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="bugle", snap=0, pitch=0.0):
    f0, body, top, attack, release, harm, rattle = _kind(SIGNAL_HORNS, kind)
    if snap:
        freq = natural_harmonic(freq, float(pitch) or f0)[1]
    y = _horn(freq, dur, sr, vel, body, top, attack, release, harm)
    if rattle:                    # the carnyx's loose wooden tongue in the boar's-head bell buzzes with the bell's air
        m = y.shape[0]
        y = y + rattle * 4.0 * F.bandpass(_air(m, sr, 1800.0, 1.0, 91), 1800.0, sr, 1.2) * F.lowpass(np.abs(y), 300.0, sr)
    return y * 0.82


# calls on the harmonic series: (harmonic number, beats), 0 = rest; default kind and tempo
CALLS = {
    "taps": ("bugle", 50.0, [(3, .75), (3, .25), (4, 3), (0, 1), (3, .75), (4, .25), (5, 3), (0, 1), (3, .75), (4, .25), (5, 1),
                             (3, .75), (4, .25), (5, 1), (3, .75), (4, .25), (5, 3), (0, 1), (4, .75), (5, .25), (6, 2), (5, .75),
                             (4, .25), (6, 2), (0, 1), (3, .75), (3, .25), (4, 4)]),
    "charge": ("bugle", 120.0, [(3, 1 / 3), (4, 1 / 3), (5, 1 / 3), (6, .75), (5, .25), (6, 1.5), (0, .5),
                                (3, 1 / 3), (4, 1 / 3), (5, 1 / 3), (6, .75), (5, .25), (6, 3)]),
    "reveille": ("clairon", 120.0, [(3, .5), (4, .5), (5, .25), (4, .25), (3, .5), (5, .5), (4, .25), (5, .25), (4, .5),
                                    (5, .5), (4, .25), (5, .25), (6, .5), (5, .5), (4, .25), (3, .25), (4, 2)]),
    "hunt": ("trompe", 100.0, [(8, .5), (10, .25), (12, .75), (10, .25), (8, .5), (12, .5), (16, 1.5), (0, .5),
                               (12, .5), (10, .25), (12, .5), (10, .25), (9, .5), (8, 2)])}


def call_events(call, f0, q):
    """(start s, frequency Hz, length s) of each note of `call` on a tube of fundamental `f0`, q seconds per beat."""
    _, _, notes = _kind(CALLS, call, "call")
    ev, t = [], 0.0
    for h, beats in notes:
        if h:
            ev.append((t, h * f0, beats * q))
        t += beats * q
    return ev


@layer_type("bugle_call", "A signal or hunting call on the natural harmonic series of a valveless horn: call (taps | charge | "
            "reveille | hunt), kind (signal_horn kind, default the call's), pitch (tube fundamental Hz), bpm, vel.")
def render_bugle_call(layer, sr, q):
    call = layer.get("call", "taps")
    if call not in CALLS:
        raise SpecError(f"call must be one of {sorted(CALLS)}")
    kind = layer.get("kind", CALLS[call][0])
    if kind not in SIGNAL_HORNS:
        raise SpecError(f"kind must be one of {sorted(SIGNAL_HORNS)}")
    f0 = float(layer.get("pitch", 0.0)) or SIGNAL_HORNS[kind][0]
    q = 60.0 / float(layer["bpm"]) if "bpm" in layer else (60.0 / CALLS[call][1] if q == 1.0 else q)
    vel = float(layer.get("vel", 0.9))
    return mix([(render_note("signal_horn", f, d * 0.92, sr, vel, kind=kind, pitch=f0), t)
                for t, f, d in call_events(call, f0, q)], sr)


# ----------------------------------------------------------------------------- bagpipes of the world
GAIDA_SWELL_HZ = 0.4     # arm squeeze on the bag, Hz
def _drones(y, dur, sr, vel, parts, gain):
    """Cylindrical single-reed drones (Hz, level) laid under a chanter."""
    for f, a in parts:
        _add(y, reed_tube(f, dur, sr, vel, tongue=0.3), float(gain) * a)
    return y


@instrument("zampogna", "Zampogna: southern Italian bagpipe with two conical double-reed chanters on one stock (the right plays the tune, "
            "the longer left one holds a lower note) and a drone an octave under the tonic.",
            family="wind", span=("G4", "A5"), left=(0.0, "semitones above the tonic of the note the left chanter holds"),
            left_level=(0.35, "0..1 level of the left chanter (0 = right chanter alone)"), drone=(0.6, "0..1 level of the drone"),
            tonic=(392.0, "Hz of the tonic (both chanters' lowest note)"))
def zampogna(freq, dur, sr=DEFAULT_SR, vel=1.0, left=0.0, left_level=0.35, drone=0.6, tonic=392.0):
    y = reed_cone(freq, dur, sr, vel, tongue=0.3)
    if left_level > 0:
        _add(y, reed_cone(tonic * 2 ** (float(left) / 12.0), dur, sr, vel, tongue=0.3, seed=1), float(left_level))
    return _drones(y, dur, sr, vel, [(tonic / 2.0, 0.15)], drone) * 0.9


@instrument("gaida", "Gaida: Balkan bagpipe on a whole goat skin, a cylindrical single-reed chanter over one drone two octaves under the "
            "tonic; the large bag swells slowly under the arm.",
            family="wind", span=("C4", "E5"), drone=(1.0, "0..1 level of the drone"), tonic=(293.66, "Hz of the tonic the drone sits on"),
            bag=(0.3, "0..1 depth of the slow pressure swell of the arm on the bag"))
def gaida(freq, dur, sr=DEFAULT_SR, vel=1.0, drone=1.0, tonic=293.66, bag=0.3):
    y = _drones(reed_tube(freq, dur, sr, vel, tongue=0.3), dur, sr, vel, [(tonic / 4.0, 0.2)], drone)
    t = np.arange(y.size) / sr
    return y * (1.0 - 0.12 * float(np.clip(bag, 0, 1)) * (1 - np.cos(2 * np.pi * GAIDA_SWELL_HZ * t)) / 2) * 0.9


BINIOU_BORE_M = 0.16


@instrument("biniou", "Biniou kozh: small Breton bagpipe, a very high conical double-reed chanter over one drone two octaves under the "
            "tonic; `bombarde` adds the bombarde playing the tune an octave below (the Breton pair).",
            family="wind", span=("A5", "C7"), drone=(0.8, "0..1 level of the drone"), tonic=(932.33, "Hz of the tonic (Bb5)"),
            bombarde=(0.0, "0..1 level of a bombarde an octave under the chanter"))
def biniou(freq, dur, sr=DEFAULT_SR, vel=1.0, drone=0.8, tonic=932.33, bombarde=0.0):
    f1 = 3.0 * C_AIR / (2.0 * BINIOU_BORE_M)                 # first body resonance of the short flared bore
    body = [(f1, 0.35 * f1, 1.2)]
    y = _blown(freq, dur, sr, vel, dict(tilt=1.0, formants=body, corner=3200.0, slope=3.0),
               dict(tilt=0.7, formants=body, corner=4200.0, slope=3.0), attack=0.015, release=0.05, bloom=0.02,
               vib=(5.5, 0.0, 1.0), top=4800.0, end_boost=2.0)
    if bombarde > 0:
        _add(y, reed_cone(freq / 2.0, dur, sr, vel, tongue=0.6, seed=2), 1.2 * float(bombarde))
    return _drones(y, dur, sr, vel, [(tonic / 4.0, 0.1)], drone) * 0.38


# ----------------------------------------------------------------------------- free reeds
def _reed(freq, dur, sr, preset, vel, attack, **over):
    """A free reed without a pipe, retuned by a short pilot: a strongly driven blade sounds sharp of its natural frequency."""
    want = f = float(freq)
    for _ in range(2):
        got = _spectral_peak(_free_reed_raw(f, 0.45, sr, preset, vel, attack, **over)[int(0.1 * sr):], want, sr)
        if got <= 0.0 or abs(np.log2(got / want)) < 0.0015:
            break
        f *= float(np.clip(want / got, 0.9, 1.1))
    return free_reed_voice(f, dur, sr, preset, vel, attack, **over)


def _reed_out(y, freq, dur, sr, vel, lo=1800.0, hi=3200.0):
    y = F.lowpass(y, float(np.clip(6.0 * freq, lo, hi)), sr, order=2)
    t = np.arange(y.size) / sr
    return y * np.minimum(t / 0.004, 1.0) * np.clip((dur + 0.06 - t) / 0.03, 0, 1) * 0.5 * (0.5 + 0.5 * vel)


SHENG_G = 4.0            # blade force gain: the reed speaks in 0.1-0.3 s instead of 0.2-0.6 s
SHENG_CHORDS = {"none": (), "octave": (12,), "fifth": (7,), "fourth": (5,), "fifth_octave": (7, 12)}


@instrument("sheng", "Sheng: Chinese mouth organ, brass free reeds each loaded by a bamboo pipe tuned to it, played in chords "
            "(the melody doubled at the octave, fifth or fourth above); brighter and louder than the sho.",
            family="winds", span=("G3", "G5"), chord=("octave", "none | octave | fifth | fourth | fifth_octave: pipes sounding with the melody"))
def sheng(freq, dur, sr=DEFAULT_SR, vel=1.0, chord="octave"):
    ints = _kind(SHENG_CHORDS, chord, "chord")
    y = free_reed_voice(freq, dur, sr, "sho", vel, attack=0.02, G=SHENG_G)
    for s in ints:
        y = y + 0.45 * free_reed_voice(freq * 2 ** (s / 12.0), dur, sr, "sho", vel, attack=0.02, G=SHENG_G)
    return _reed_out(y / (1 + 0.45 * len(ints)), freq, dur, sr, vel, 2200.0, 3000.0) * 7.5


@instrument("hulusi", "Hulusi: Yunnan gourd pipe, a free reed in a gourd wind chest under a bamboo melody pipe, with a drone pipe beside it; "
            "soft, round, clarinet-like.",
            family="winds", span=("G4", "A5"), drone=(0.3, "0..1 level of the drone pipe"), drone_hz=(392.0, "Hz of the drone pipe"))
def hulusi(freq, dur, sr=DEFAULT_SR, vel=1.0, drone=0.3, drone_hz=392.0):
    y = free_reed_voice(freq, dur, sr, "sho", vel, attack=0.06, tone=3000.0, G=3.0)
    if drone > 0:
        _add(y, free_reed_voice(drone_hz, dur, sr, "sho", vel, attack=0.06, tone=3000.0, G=3.0), float(drone))
    return _reed_out(y, freq, dur, sr, vel, 1200.0, 2200.0) * 3.6


@instrument("chromatic_harmonica", "Chromatic harmonica: valved single reeds; the slide button shifts the air to the reed a semitone up. "
            "`slide_at` presses it during the note (the slide trill of jazz and soul harmonica).",
            family="winds", span=("C4", "C7"), slide_at=(-1.0, "seconds into the note when the slide is pressed (-1 = never)"),
            slide_ms=(12.0, "travel of the slide: both reeds sound while it moves"))
def chromatic_harmonica(freq, dur, sr=DEFAULT_SR, vel=1.0, slide_at=-1.0, slide_ms=12.0):
    y = _reed(freq, dur, sr, "harmonica", vel, 0.02, G=4.0)
    if 0.0 <= slide_at < dur:
        up = _reed(freq * 2 ** (1 / 12.0), dur, sr, "harmonica", vel, 0.005, G=4.0)
        t = np.arange(y.size) / sr
        x = np.clip((t - slide_at) / max(float(slide_ms) / 1000.0, 1e-3), 0.0, 1.0)
        y = np.cos(0.5 * np.pi * x) * y + np.sin(0.5 * np.pi * x) * up[:y.size]
    return _reed_out(y, freq, dur, sr, vel) * 3.2


@instrument("bass_melodica", "Bass melodica: keyboard-blown free reeds, long soft blades in a large plenum, reedy and buzzy an octave and more "
            "under the alto melodica.",
            family="winds", span=("E2", "E4"))
def bass_melodica(freq, dur, sr=DEFAULT_SR, vel=1.0):
    return _reed_out(_reed(freq, dur, sr, "melodica", vel, 0.04, Q=50.0, G=6.0, u0=0.6), freq, dur, sr, vel, 900.0, 2400.0) * 6.4 * (freq / 130.8) ** -0.4


# ----------------------------------------------------------------------------- edge-blown flutes
P_REF = 500.0          # Pa: blowing pressure at which an open flute's spectrum falls as k^-2.4


def jet_tilt(pressure):
    """Spectral slope of an edge tone: a slower jet (lower pressure, u = sqrt(2 p / rho)) drives the upper harmonics less."""
    u, u_ref = np.sqrt(2 * pressure / RHO_AIR), np.sqrt(2 * P_REF / RHO_AIR)
    return float(np.clip(2.4 - 2.4 * np.log2(u / u_ref), 1.0, 5.0))


def _edge_flute(freq, dur, sr, vel, pressure, stopped, breath, chiff, attack, vib, corner, seed):
    tilt = jet_tilt(pressure * (0.6 + 0.4 * vel))
    even = 0.12 if stopped else 1.0
    y = _wind(freq, dur, sr, vel, dict(tilt=tilt + 0.5, even=even, corner=corner, slope=3.0),
              dict(tilt=tilt, even=even, corner=corner * 1.3, slope=3.0), attack=attack, release=0.1, bloom=0.05,
              vib=vib, top=4800.0)
    m = y.shape[0]
    env = F.lowpass(np.abs(y), 30.0, sr) * 1.6
    y = y + _pipe_air(m, sr, freq, np.minimum(env, 1.0), stopped, seed) * float(breath) * 0.8
    t = np.arange(m) / sr
    puff = _air(m, sr, float(np.clip(2.0 * freq, 900.0, 2800.0)), 1.2, seed + 1) * np.exp(-t / 0.04) * np.minimum(t / 0.004, 1.0)
    return (y + float(chiff) * 2.0 * (0.5 + 0.5 * vel) * puff) * 0.55


@instrument("siku", "Siku / antara: Andean pan flute of stopped cane pipes (odd harmonics), blown hard with a breathy, puffed attack "
            "(the soplo); the hocket of its two rows is the siku_hocket layer.",
            family="wind", span=("D4", "E6"), soplo=(1.0, "0..2 breath burst at the attack"), breath=(0.4, "air in the pipe 0..1"),
            seed=(0, "breath noise"))
def siku(freq, dur, sr=DEFAULT_SR, vel=1.0, soplo=1.0, breath=0.4, seed=0):
    return _edge_flute(freq, dur, sr, vel, 700.0, True, breath, 1.5 * float(soplo), 0.04, (5.0, 0.0, 1.0), 2600.0, 120 + 7 * int(seed)) * 0.8


@instrument("quena", "Quena: Andean notched end-blown cane flute, open pipe, bright and breathy with a wide expressive vibrato.",
            family="wind", span=("G4", "B6"), breath=(0.3, "air noise 0..1"), vibrato=(1.0, "0 = steady .. 2 = wide"))
def quena(freq, dur, sr=DEFAULT_SR, vel=1.0, breath=0.3, vibrato=1.0):
    return _edge_flute(freq, dur, sr, vel, 900.0, False, breath, 0.6, 0.03, (6.0, 0.12 * float(vibrato), 0.25), 3200.0, 130) * 0.78


@instrument("nose_flute", "Nose flute (Pacific bamboo, blown from one nostril): the nose drives a slow, weak jet, so a soft, airy, nearly "
            "pure tone with much breath.",
            family="wind", span=("G4", "G6"), breath=(0.7, "air noise 0..1"))
def nose_flute(freq, dur, sr=DEFAULT_SR, vel=1.0, breath=0.7):
    return _edge_flute(freq, dur, sr, vel, 150.0, False, breath, 0.3, 0.09, (4.5, 0.03, 0.4), 1800.0, 140) * 0.85


OCARINA_CHAMBER_SPAN = 12          # semitones each chamber of a multi-chamber ocarina covers, from A4 up


def ocarina_chamber(freq, chambers):
    """Index (0 = largest) of the chamber of a multi-chamber ocarina that plays `freq`."""
    m = 69.0 + 12.0 * np.log2(float(freq) / 440.0)
    return int(np.clip((m - 69.0) // OCARINA_CHAMBER_SPAN, 0, chambers - 1))


def _vessel(freq, dur, sr, vel, chamber, seed):
    """A Helmholtz vessel blown by an edge tone: one resonance, so a nearly pure tone; a smaller chamber (higher) is breathier."""
    n = _n(dur, sr, 0.1)
    y = _wind(freq, dur, sr, vel, dict(tilt=4.5, corner=2400.0, slope=3.0), dict(tilt=3.6, corner=2400.0, slope=3.0),
              attack=0.025, release=0.1, bloom=0.03, vib=(5.2, 0.0, 1.0), top=4000.0)[:n]
    env = np.minimum(F.lowpass(np.abs(y), 30.0, sr) * 1.6, 1.0)
    t = np.arange(y.size) / sr
    air = _air(y.size, sr, min(freq, 2400.0), 5.0, seed) * env * (0.05 + 0.03 * chamber)
    chiff = _air(y.size, sr, float(np.clip(2 * freq, 800, 2200)), 1.5, seed + 1) * np.exp(-t / 0.025) * 0.15
    return (y + air + chiff) * 0.43


@instrument("multi_ocarina", "Double or triple ocarina: one Helmholtz vessel per chamber, each a register (an octave each from A4); "
            "`harmony` sounds a second note on the next chamber at the same time.",
            family="wind", span=("A4", "A6"), chambers=(2, "2 | 3"),
            harmony=(0.0, "semitones of a second note played on another chamber (0 = one note; -3 / -4 = third below)"))
def multi_ocarina(freq, dur, sr=DEFAULT_SR, vel=1.0, chambers=2, harmony=0.0):
    ch = int(np.clip(chambers, 2, 3))
    k = ocarina_chamber(freq, ch)
    y = _vessel(freq, dur, sr, vel, k, 150 + k)
    if harmony:
        f2 = freq * 2 ** (float(harmony) / 12.0)
        k2 = ocarina_chamber(f2, ch)
        k2 = k2 if k2 != k else (k + 1 if k + 1 < ch else k - 1)
        _add(y, _vessel(f2, dur, sr, vel, k2, 160 + k2), 0.7)
    return y


def hocket_rows(pitches):
    """Row (0 = ira, 1 = arca) of each pitch: the scale alternates between the two rows of a siku."""
    order = {p: i % 2 for i, p in enumerate(sorted(set(round(p, 2) for p in pitches)))}
    return [order[round(p, 2)] for p in pitches]


@layer_type("siku_hocket", "A melody shared by the two siku players the way the instrument is split: ira and arca rows alternate through "
            "the scale, so consecutive notes go to different players (own breath, own timing): steps, step, vel, params, jitter (s).")
def render_siku_hocket(layer, sr, q):
    steps = parse_sequence(str(layer.get("steps", "E5 G5 A5 B5 D6 B5 A5 G5")), float(layer.get("step", 0.25)))
    notes, t = [], 0.0
    for st in steps:
        if st["pitches"]:
            notes.append((t, st["pitches"][0], st["dur"] * q, st["vel"]))
        t += st["dur"] * q
    if not notes:
        raise SpecError("siku_hocket: no notes in steps")
    rows = hocket_rows([f for _, f, _, _ in notes])
    rng = np.random.default_rng(int(layer.get("seed", 0)))
    params, vel, jit = dict(layer.get("params") or {}), float(layer.get("vel", 0.9)), float(layer.get("jitter", 0.012))
    parts = [(render_note("siku", f, d, sr, vel * v * (1.0 if r else 0.9), seed=r, **params), max(0.0, s + jit * rng.standard_normal()))
             for (s, f, d, v), r in zip(notes, rows)]
    return mix(parts, sr)
