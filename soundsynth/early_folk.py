"""Early and folk instruments: Renaissance and baroque winds (crumhorn, shawm, sackbut, cornett, serpent, ophicleide),
Tibetan horns (dungchen, dungkar), Nordic and Welsh bowed strings with sympathetic or drone strings (nyckelharpa,
hardingfele, crwth), extended basses (fretless and 5 / 6-string electric, slapped upright), mouth and braced bows and
the monochord, jaw harps by kind (morsing, khomus, kubing), and electric keyboards (Pianet, CP-70-style electric grand,
Rhodes piano bass). Built on the library's reed, lip-reed, bowed-modal, plucked-string, finite-difference and piano kernels."""
from __future__ import annotations

import numpy as np

from . import filters as F
from . import osc as O
from .acoustic import _blown, _body, _brass_hybrid, _pluck_string, pickup_comb, rhodes
from .core import DEFAULT_SR, samples
from .fdstring import fd_string
from .instruments import _kt, _n, instrument
from .instruments_extra import _horn, gourd_freq
from .notes import to_freq
from .tubes import reed_cone, reed_tube
from .world_strings import _sympathetic
from .world_strings2 import _FID, _bank, _bow_note, _bow_params, _end, _register, wood_body

C_AIR = 343.0


def _kind(table, kind, what="kind"):
    if kind not in table:
        raise ValueError(f"{what} must be one of {sorted(table)}")
    return table[kind]


def _add(y, d, g):
    k = min(y.shape[0], d.shape[0])
    y[:k] += g * d[:k]
    return y


def period_pitch(y, sr, f):
    """Pitch (Hz) of y from the autocorrelation peak next to the period of f (what the ear follows over stretched partials)."""
    y = y - y.mean()
    ac = np.fft.irfft(np.abs(np.fft.rfft(y * np.hanning(y.size), 4 * y.size)) ** 2)
    p = sr / f * 4
    lo = int(p * 0.94)
    k = lo + int(np.argmax(ac[lo:int(p * 1.06) + 2]))
    k = k + 0.5 * (ac[k - 1] - ac[k + 1]) / (ac[k - 1] - 2 * ac[k] + ac[k + 1] + 1e-20)
    return sr * 4 / k


def _retuned(render, freq, sr, pilot=0.6):
    """render(f, dur) retuned once by a pilot note: a strongly driven reed or a long horn sounds off its nominal pitch."""
    f = float(freq)
    y = render(f, pilot)
    a = int(0.05 * sr)
    got = period_pitch(y[a:a + min(16384, y.size - a)], sr, f)
    return render(f * float(np.clip(f / got, 0.9, 1.1)), None)


def _pc(freq, ref):
    """Semitones of `freq` above the pitch class of `ref`, 0..11."""
    return int(round(12.0 * np.log2(float(freq) / ref))) % 12


# ----------------------------------------------------------------------------- Renaissance and baroque winds
CRUMHORN_P = 1.15          # mouth pressure / reed closing pressure in the wind cap: the reed beats on every cycle
CRUMHORN_VEL = 0.9         # the lips never touch the reed: the cap fixes its drive whatever the player's dynamic


@instrument("crumhorn", "Crumhorn: a double reed shut in a wind cap over a narrow cylindrical bore curved like a J; the lips never touch "
            "the reed, so it buzzes with the same odd-harmonic timbre at every dynamic and cannot overblow (range a ninth per size; "
            "the span covers the bass to the soprano).",
            family="wind", span=("F2", "D5"), breath=(0.02, "0..0.3 air noise in the cap"))
def crumhorn(freq, dur, sr=DEFAULT_SR, vel=1.0, breath=0.02):
    y = reed_tube(freq, dur, sr, CRUMHORN_VEL, pressure=CRUMHORN_P, embouchure=1.0, breath=float(breath), tongue=0.6, register=0.0)
    return _end(F.lowpass(y, min(3500.0, 0.42 * sr), sr, 0.7, order=2) * 0.7 * (0.75 + 0.25 * min(vel, 1.0)), sr)


SHAWM_P = 1.3              # blown hard: the outdoor loud band
SHAWM_BELL_HZ = 1500.0     # cutoff of the wide flared bell: below it the bell radiates as (f / fc), above it lets everything out


@instrument("shawm", "Shawm: Renaissance outdoor double reed on a conical bore with a wide flared bell, the reed held against a pirouette "
            "(full harmonic series, loud and nasal); `bell` scales how much of the sound leaves through the flared bell.",
            family="wind", span=("D3", "B5"), bell=(1.0, "0..2 share of the bell's radiation (rising to its 1.5 kHz cutoff)"), breath=(0.03, "0..0.3 reed hiss"))
def shawm(freq, dur, sr=DEFAULT_SR, vel=1.0, bell=1.0, breath=0.03):
    y = _retuned(lambda f, d: reed_cone(f, d or dur, sr, vel, cone=1.0, pressure=SHAWM_P, embouchure=1.0, breath=float(breath),
                                        tongue=0.7, bright=2.0), freq, sr)
    b = float(np.clip(bell, 0.0, 2.0))
    y = (b * F.highpass(y, SHAWM_BELL_HZ, sr) + 0.4 * y) / (0.4 + 0.35 * b)
    return _end(F.lowpass(y, min(3000.0, 0.42 * sr), sr, 0.7, order=2) * 0.7, sr)


SACKBUT_BODY = [(480, 180, 1.0), (1200, 350, 0.3)]


@instrument("sackbut", "Sackbut: Renaissance trombone, narrow bore and a small, little-flared bell; the tone opens less with the "
            "dynamic than a modern trombone's (less brassy at forte), blending with voices and cornetts.",
            family="brass", span=("E2", "C5"))
def sackbut(freq, dur, sr=DEFAULT_SR, vel=1.0):
    y = _brass_hybrid(freq, dur, sr, vel, SACKBUT_BODY, 2.6, 2.0, 0.40 + 0.25 * vel, 0.5, top=3000.0, attack=0.05, release=0.1, seed=61)
    return _end(y * 0.66, sr)


CORNETT_FC = 1200.0        # tone-hole lattice cutoff of the six-holed wooden tube


@instrument("cornett", "Cornett (cornetto): a small cup mouthpiece on a curved wooden cone with six finger holes; lip-buzzed like brass "
            "but filtered by the tone-hole lattice like a woodwind, so voice-like and soft-edged.",
            family="brass", span=("A3", "A5"), vibrato=(0.5, "0..2 breath vibrato"))
def cornett(freq, dur, sr=DEFAULT_SR, vel=1.0, vibrato=0.5):
    body = [(900, 350, 0.8)]
    y = _blown(freq, dur, sr, vel, dict(tilt=1.9, formants=body, corner=CORNETT_FC, slope=3.0),
               dict(tilt=1.3, formants=body, corner=1.4 * CORNETT_FC, slope=3.0), attack=0.03, release=0.08, bloom=0.05,
               vib=(5.0, 0.08 * float(vibrato), 0.3), top=4200.0, end_boost=2.0)
    return _end(y * 0.55, sr)


SERPENT_FC = 520.0         # small, widely spaced holes on a wide bore: low tone-hole cutoff
SERPENT_OPEN = {0, 2, 4, 5, 7, 9, 10}    # semitones above C fingered with the holes alone; the rest are lipped or forked, veiled


@instrument("serpent", "Serpent: the bass cornett, a leather-covered snaking wooden cone with six small finger holes and a cup "
            "mouthpiece; dark and foggy, the forked or lipped notes (outside C major and Bb) duller than the open ones.",
            family="brass", span=("C2", "G4"), uneven=(1.0, "0..1 how much the forked and lipped notes are veiled"))
def serpent(freq, dur, sr=DEFAULT_SR, vel=1.0, uneven=1.0):
    veil = 1.0 if _pc(freq, 65.41) in SERPENT_OPEN else 1.0 - 0.45 * float(np.clip(uneven, 0, 1))
    body = [(300, 120, 1.0)]
    y = _blown(freq, dur, sr, vel, dict(tilt=1.8, formants=body, corner=SERPENT_FC * veil, slope=3.0),
               dict(tilt=1.3, formants=body, corner=1.5 * SERPENT_FC * veil, slope=3.0), attack=0.05, release=0.12, bloom=0.08,
               vib=(4.5, 0.03, 0.4), top=2500.0, end_boost=2.0)
    return _end(y * 0.6 * veil ** 0.5, sr)


OPHICLEIDE_C = 65.41       # C2: the closed-key tube's fundamental; its natural harmonics radiate from the bell
OPHICLEIDE_FC = 1100.0     # cutoff of the open key holes


def ophicleide_keyed(freq):
    """True if `freq` is not a natural harmonic of the closed tube (within 40 cents): it needs an open key and radiates there."""
    n = max(1, round(float(freq) / OPHICLEIDE_C))
    return abs(1200.0 * np.log2(float(freq) / (n * OPHICLEIDE_C))) > 40.0


@instrument("ophicleide", "Ophicleide: keyed bugle, a conical brass tube with large keyed side holes; the natural harmonics of the closed "
            "tube speak from the bell (round, brassy), the keyed notes from an open hole (duller, rougher).",
            family="brass", span=("B1", "C5"))
def ophicleide(freq, dur, sr=DEFAULT_SR, vel=1.0):
    keyed = ophicleide_keyed(freq)
    top = OPHICLEIDE_FC * 2.0 if keyed else 3600.0
    body = [(420, 170, 1.2), (1000, 300, 0.4 if keyed else 0.7)]
    y = _brass_hybrid(freq, dur, sr, vel, body, 2.5 if keyed else 2.2, 1.8 if keyed else 1.2, 0.42 + 0.35 * vel, 0.5, top=top,
                      attack=0.05, release=0.1, seed=62)
    return _end(y * 0.66, sr)


# ----------------------------------------------------------------------------- Tibetan horns
DUNGCHEN_L = 3.0           # m, the telescopic copper horn extended
DUNGCHEN_BODY = [(300, 150, 1.0), (700, 250, 0.5)]


def dungchen_harmonic(freq, length=DUNGCHEN_L):
    """Natural tone n (1 = the pedal the monks mostly hold) of a horn `length` m long nearest `freq`, and its frequency."""
    f0 = C_AIR / (2.0 * float(length))
    n = max(1, int(round(float(freq) / f0)))
    return n, n * f0


@instrument("dungchen", "Dungchen: Tibetan telescopic long horn (about 3 m), a very low, raw lip-reed drone with few notes; `snap` 1 "
            "plays the horn's nearest natural tone (1 = the pedal), `growl` the lip roughness that adds the subharmonic.",
            family="brass", span=("A1", "A3"), snap=(0, "1 = sound the nearest natural tone of the horn"),
            length=(3.0, "m of the extended horn (natural tones at n c / 2L)"), growl=(0.3, "0..1 period-doubled lip roughness"))
def dungchen(freq, dur, sr=DEFAULT_SR, vel=1.0, snap=0, length=3.0, growl=0.3):
    if snap:
        freq = dungchen_harmonic(freq, length)[1]
    y = _retuned(lambda f, d: _horn(f, d or dur, sr, vel, DUNGCHEN_BODY, 2500.0, 0.12, 0.25, 8.0), freq, sr)
    g = float(np.clip(growl, 0.0, 1.0))
    if g > 0:                     # the lips close on every other cycle: half the amplitude modulated at f / 2
        t = np.arange(y.size) / sr
        y = y * (1.0 + 0.35 * g * np.sin(np.pi * freq * t)) / (1.0 + 0.35 * g)
    return _end(y * 0.85, sr)


DUNGKAR_BODY = [(650, 280, 1.4)]


@instrument("dungkar", "Dungkar: Tibetan conch trumpet with a metal mouthpiece; monks blow them in pairs a few cents apart, so the long "
            "held tone beats (`pair` cents, 0 = one conch).",
            family="brass", span=("A3", "A4"), pair=(6.0, "cents between the two conchs of the pair (0 = one conch)"))
def dungkar(freq, dur, sr=DEFAULT_SR, vel=1.0, pair=6.0):
    y = _horn(freq, dur, sr, vel, DUNGKAR_BODY, 2400.0, 0.06, 0.12, 6.0)
    if pair:
        _add(y, _horn(freq * 2 ** (float(pair) / 1200.0), dur, sr, vel, DUNGKAR_BODY, 2400.0, 0.07, 0.12, 6.0), 1.0)
        y = y / 2.0
    return _end(y * 1.1, sr)


# ----------------------------------------------------------------------------- bowed strings with sympathetics and drones
NYCKEL = dict(_FID, **wood_body(0.40), open=("C3", "G3", "C4", "A4"), L_open=0.40, bow_dist=0.04, B=3e-5, t60=2.0, top=5000.0)
NYCKEL_DRONE = "G3"
NYCKEL_SYMPATHETIC = tuple(to_freq("C4") * 2 ** (k / 12.0) for k in range(12))
HARDING = dict(_FID, **wood_body(0.33), open=("A3", "D4", "A4", "E5"), L_open=0.33, bow_dist=0.03, B=3e-5, t60=1.6, top=5000.0)
HARDING_SYMPATHETIC = ("B4", "D5", "E5", "F#5", "A5")
CRWTH = dict(_FID, **wood_body(0.33), open=("C4", "D4"), L_open=0.33, bow_dist=0.04, B=3e-5, t60=1.2, top=4500.0)
CRWTH_THUMB = ("G3", "G4")     # the two strings off the fingerboard, plucked by the left thumb


def drone_string(freq, spec):
    """Open string bowed with a stopped note across a flat bridge: the one under the string that plays it (or the next above
    on the lowest string)."""
    opens = sorted(to_freq(o) for o in spec["open"])
    k = max([i for i, o in enumerate(opens) if o <= freq * 1.001], default=0)
    return opens[k - 1] if k > 0 else opens[min(1, len(opens) - 1)]


def _bowed_with(spec, freq, dur, sr, vel, p, drone_hz=None, drone=0.0, octave=0.0):
    y = _bow_note(spec, freq, dur, sr, vel, p, tail=0.5)
    if octave > 0:
        _add(y, _bow_note(spec, 2.0 * freq, dur, sr, vel, p, tail=0.5), octave)
    if drone > 0 and drone_hz:
        _add(y, _bow_note(spec, drone_hz, dur, sr, vel, dict(p, bend=0.0, scoop=0.0, vib=0.0), tail=0.5), drone)
    return y / (1.0 + octave + drone)


_SYM = dict(sympathetic=(0.3, "0..1 level of the sympathetic ring (0 = off)"))


def _nyckelharpa(freq, dur, sr, vel, p):
    y = _bowed_with(NYCKEL, freq, dur, sr, vel, p, to_freq(NYCKEL_DRONE), float(np.clip(p["drone"], 0, 1)))
    return _end(_sympathetic(y, sr, NYCKEL_SYMPATHETIC, float(np.clip(p["sympathetic"], 0, 1))), sr)


def _hardingfele(freq, dur, sr, vel, p):
    y = _bowed_with(HARDING, freq, dur, sr, vel, p, drone_string(freq, HARDING), float(np.clip(p["drone"], 0, 1)))
    return _end(_sympathetic(y, sr, [to_freq(s) for s in HARDING_SYMPATHETIC], float(np.clip(p["sympathetic"], 0, 1))), sr)


def _crwth(freq, dur, sr, vel, p):
    y = _bowed_with(CRWTH, freq, dur, sr, vel, p, drone_string(freq, CRWTH), float(np.clip(p["drone"], 0, 1)),
                    float(np.clip(p["octave"], 0, 1)))
    th = float(np.clip(p["thumb"], 0, 1))
    if th > 0:
        for s in CRWTH_THUMB:
            _add(y, _pluck_string(to_freq(s), dur, sr, vel, material="gut", kind="finger", hardness=0.4, position=0.2, t60=1.5,
                                  tail=0.5, release=0.1, measured=False), 0.35 * th)
    return _end(y, sr)


_register("nyckelharpa", "Nyckelharpa: Swedish keyed fiddle, three melody strings and a drone stopped by wooden tangents on keys (they "
          "ring like frets), with twelve sympathetic strings tuned chromatically that halo every note; `drone` bows the open G with it.",
          "bowed", ("C3", "C6"), _bow_params(wood=True, drone=(0.0, "0..1 level of the open drone string bowed with the note"), **_SYM),
          _nyckelharpa)
_register("hardingfele", "Hardingfele: Hardanger fiddle, four bowed strings tuned A D A E over five sympathetic understrings "
          "(B D E F# A); played with the neighbouring open string as a drone (`drone`).",
          "bowed", ("A3", "A6"), _bow_params(wood=True, drone=(0.4, "0..1 level of the neighbouring open string bowed with the note"),
                                             **_SYM), _hardingfele)
_register("crwth", "Crwth: Welsh bowed lyre, six gut strings in octave pairs over a flat bridge, so the bow sounds the stopped pair "
          "(`octave`) and the other open pair together (`drone`); the left thumb plucks the two G strings off the fingerboard (`thumb`).",
          "bowed", ("C4", "A5"), _bow_params(wood=True, drone=(0.5, "0..1 level of the open pair bowed with the note"),
                                             octave=(0.5, "0..1 level of the upper string of the stopped pair"),
                                             thumb=(0.0, "0..1 thumb pluck of the off-board G pair at the start")), _crwth)


# ----------------------------------------------------------------------------- basses
BASS_OPEN = {4: ("E1", "A1", "D2", "G2"), 5: ("B0", "E1", "A1", "D2", "G2"), 6: ("B0", "E1", "A1", "D2", "G2", "C3")}
BASS_SCALE = {4: 0.864, 5: 0.889, 6: 0.889}       # m: 34" and 35" scales
MWAH_HZ, MWAH_RISE, MWAH_DECAY = 900.0, 0.04, 0.6   # fretless string grazing the fingerboard: nasal bloom after the pluck
FRETLESS_T60 = 0.6         # a fingertip stop instead of a fret: this share of the ring


def _open_string(freq, opens):
    fo = [to_freq(o) for o in opens]
    return max([o for o in fo if o <= freq * 1.001], default=fo[0])


def slide_semitones(n, sr, slide, slide_time, fretted):
    """Pitch offset (semitones) of a slide into the note from `slide` below over `slide_time` s: a smooth glide on a fretless
    neck, stepped fret by fret on a fretted one."""
    t = np.arange(n) / sr
    x = np.clip(t / max(float(slide_time), 1e-3), 0.0, 1.0)
    s = -float(slide) * (1.0 - x)
    return np.ceil(s - 1e-9) if fretted else s


def _warp(y, sr, semis):
    """Play y with a time-varying pitch offset (semitones): read it at rate 2^(s/12)."""
    t = np.arange(y.size, dtype=float)
    return np.interp(np.cumsum(2.0 ** (semis / 12.0)) - 1.0, t, y, right=0.0)


@instrument("electric_bass", "Electric bass guitar, 4, 5 (low B) or 6 strings (low B, high C), fretted or fretless: a fretless note is "
            "stopped by the fingertip (shorter ring), glides continuously when slid and blooms with the nasal 'mwah' of the string "
            "grazing the fingerboard; a fretted slide steps fret by fret.",
            family="bass", span=("B0", "C4"), kind=("fretted", "fretted | fretless"), strings=(4, "4 | 5 | 6"),
            tone=(1700, "pickup tone Hz"), mwah=(0.5, "0..1 fingerboard bloom (fretless only)"),
            slide=(0.0, "semitones the note slides up from (0 = none)"), slide_time=(0.08, "s the slide takes"),
            vib=(0.0, "cents of finger vibrato (5 Hz)"), pickup_pos=(0.0, "pickup comb: its place from the bridge as a part of the open string; 0 = off"))
def electric_bass(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="fretted", strings=4, tone=1700, mwah=0.5, slide=0.0, slide_time=0.08,
                  vib=0.0, pickup_pos=0.0):
    _kind({"fretted": 0, "fretless": 1}, kind)
    ns = int(strings)
    opens = _kind(BASS_OPEN, ns, "strings")
    fretless = kind == "fretless"
    L = BASS_SCALE[ns] * _open_string(freq, opens) / freq
    y = _pluck_string(freq, dur, sr, vel, kind="finger", hardness=0.4, position=0.28, t60=4.0 * (FRETLESS_T60 if fretless else 1.0),
                      tail=0.6, release=0.07, wound="nickel", length=float(np.clip(L, 0.3, 1.2)))
    y = pickup_comb(y, sr, freq, pickup_pos, [to_freq(o) for o in opens])
    if fretless and mwah > 0:
        t = np.arange(y.size) / sr
        g = F.peak(F.highpass(np.tanh(3.0 * y), 300.0, sr), MWAH_HZ, sr, 1.0, 6.0)
        y = y + float(np.clip(mwah, 0, 1)) * 0.5 * g * (1 - np.exp(-t / MWAH_RISE)) * np.exp(-t / MWAH_DECAY)
    semis = np.zeros(y.size)
    if slide:
        semis = semis + slide_semitones(y.size, sr, slide, slide_time, not fretless)
    if vib:
        semis = semis + float(vib) / 100.0 * np.sin(2 * np.pi * 5.0 * np.arange(y.size) / sr)
    if slide or vib:
        y = _warp(y, sr, semis)
    return _end(F.lowpass(np.tanh(1.5 * y) / 0.9, float(tone), sr, 1.0), sr)


UPRIGHT_OPEN = ("E1", "A1", "D2", "G2")
UPRIGHT_SCALE = 1.06       # m, 3/4 double bass
SLAP_CLICK_HZ = 2200.0     # the string snapping onto the fingerboard


def slap_times(dur, slaps):
    """Times (s) of the clicks of a slapped note: the string snap at 0, then `slaps` hand slaps evenly through the note."""
    k = int(slaps)
    return [0.0] + [dur * i / (k + 1) for i in range(1, k + 1)]


def _click(n, sr, vel, seed):
    t = np.arange(n) / sr
    c = F.bandpass(O.white(n, seed=seed), SLAP_CLICK_HZ, sr, 1.5) * np.exp(-t / 0.004)
    thud = np.sin(2 * np.pi * 120.0 * t) * np.exp(-t / 0.012)
    return (c * 3.0 + 0.4 * thud) * (0.4 + 0.6 * vel) * np.minimum(t / 0.0005, 1.0)


@instrument("upright_slap", "Slapped upright bass (rockabilly, jazz slap): the gut string is pulled away and snaps back onto the "
            "fingerboard with a click, then the right hand slaps the strings `slaps` times through the note (double, triple slap).",
            family="bass", span=("E1", "G3"), slaps=(2, "hand slaps after the note (0 = the string snap only)"),
            click=(1.0, "0..2 level of the clicks"))
def upright_slap(freq, dur, sr=DEFAULT_SR, vel=1.0, slaps=2, click=1.0):
    L = UPRIGHT_SCALE * _open_string(freq, UPRIGHT_OPEN) / freq
    y = _pluck_string(freq, dur, sr, vel, material="gut", kind="finger", hardness=0.7, position=0.25, t60=1.2, tail=0.5, release=0.06,
                      length=float(np.clip(L, 0.3, 1.2)), measured=False)
    y = _body(y, sr, [(100, 1.2, 3.0), (210, 1.5, 2.0)], 1400)
    y = y / (np.max(np.abs(y)) + 1e-12) * (0.5 + 0.4 * vel)
    m = samples(0.05, sr)
    for i, ts in enumerate(slap_times(dur, slaps)):
        a = samples(ts, sr)
        if a + m <= y.size:
            y[a:a + m] += float(click) * 0.25 * _click(m, sr, vel * (1.0 if i == 0 else 0.8), 90 + i)
    return _end(F.lowpass(y, min(4000.0, 0.42 * sr), sr, 0.7), sr)


# ----------------------------------------------------------------------------- bows, monochord
MOUTH_Q = 12.0             # the mouth cavity as a resonator over the string: one harmonic at a time stands out
MOUTH_PICKUP = 0.04        # the mouth sits over the end of the string, where every partial reaches it about alike


def _harmonic_track(n, sr, freq, harmonics, dur):
    """Centre (Hz) of the mouth resonance stepping through `harmonics` (numbers over the string's fundamental) evenly over `dur`,
    with 20 ms glides between them."""
    hs = [int(h) for h in str(harmonics).split()] or [3]
    t = np.arange(n) / sr
    k = np.minimum((t / max(dur, 1e-3) * len(hs)).astype(int), len(hs) - 1)
    c = np.asarray(hs, float)[k] * freq
    w = max(1, samples(0.02, sr))
    c = np.convolve(np.pad(c, (w, w), mode="edge"), np.ones(w) / w, mode="same")[w:-w]
    return np.minimum(c, 0.42 * sr)


def _mouth(y, sr, freq, harmonics, dur, leak, gain):
    c = _harmonic_track(y.size, sr, freq, harmonics, dur)
    return leak * y + gain * F.svf(y, "bandpass", c, sr, MOUTH_Q)


@instrument("musical_bow", "Musical bow: one string on a bent stave. `kind` mouth: the stave rests on the open mouth, whose cavity picks one "
            "harmonic at a time (`harmonics`, the melody; the string is struck with a stick); braced: a brace divides the string into two segments a few semitones apart "
            "(`brace`), struck in turn, heard through a gourd (`gourd` opening).",
            family="plucked", span=("E2", "C4"), kind=("mouth", "mouth | braced"),
            harmonics=("3 4 5 6 5 4", "mouth: harmonic numbers the mouth selects through the note"),
            brace=(2.0, "braced: semitones the short segment sounds above the long one"),
            gourd=(0.8, "braced: 0 closed against the chest .. 1 open"))
def musical_bow(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="mouth", harmonics="3 4 5 6 5 4", brace=2.0, gourd=0.8):
    _kind({"mouth": 0, "braced": 1}, kind)
    mouth = kind == "mouth"
    y = fd_string(freq, dur, sr, vel, excitation="strike" if mouth else "pluck", position=0.11 if mouth else 0.08, B=5e-5, t60_lo=3.0,
                  t60_hi=0.8, pickup=MOUTH_PICKUP if mouth else 0.3)
    if mouth:
        y = _mouth(y, sr, freq, harmonics, dur, 0.15, 2.0)
    else:
        f2 = freq * 2 ** (float(brace) / 12.0)
        h = max(dur / 2.0, 0.05)
        z = fd_string(f2, max(dur - h, 0.05), sr, vel * 0.9, excitation="strike", position=0.11, B=5e-5, t60_lo=1.5, t60_hi=0.5, pickup=0.3)
        d = np.zeros(samples(h, sr) + z.size)
        d[samples(h, sr):] = z
        y = np.concatenate((y, np.zeros(max(0, d.size - y.size))))
        y[:d.size] += d
        op = float(np.clip(gourd, 0.0, 1.0))
        y = 0.35 * y + (0.3 + 1.4 * op) * F.svf(y, "bandpass", float(gourd_freq(op)), sr, 3.0)
    return _end(F.lowpass(y, min(4500.0, 0.42 * sr), sr, 0.7) * 0.8, sr)


MONOCHORD_BOX = [(180, 2.5, 4.0), (390, 3.0, 3.0), (800, 3.0, 2.0)]


def monochord_other(freq, bridge):
    """Frequency of the string's other segment when the movable bridge leaves `bridge` of the length to the plucked side."""
    b = float(np.clip(bridge, 0.1, 0.9))
    return float(freq) * b / (1.0 - b)


@instrument("monochord", "Monochord: one long string over a box with a movable bridge; the plucked segment sounds the note and the "
            "segment on the far side of the bridge rings in sympathy where their partials meet (`bridge` sets the ratio: 0.5 the "
            "unison, 2/3 the octave below... the interval demonstrator).",
            family="plucked", span=("C2", "C5"), bridge=(2.0 / 3.0, "0.1..0.9 share of the string on the plucked side"),
            sympathetic=(0.5, "0..1 level of the far segment's ring"))
def monochord(freq, dur, sr=DEFAULT_SR, vel=1.0, bridge=2.0 / 3.0, sympathetic=0.5):
    y = fd_string(freq, dur, sr, vel, excitation="pluck", position=0.15, B=3e-5, t60_lo=5.0, t60_hi=1.0, pickup=0.3)
    y = _body(y, sr, MONOCHORD_BOX, min(4500.0, 0.42 * sr))
    y = y / (np.max(np.abs(y)) + 1e-12) * (0.5 + 0.4 * vel)
    y = _sympathetic(y, sr, [monochord_other(freq, bridge)], float(np.clip(sympathetic, 0, 1)), t60=4.0, partials=4, tail=1.0)
    return _end(y, sr)


# ----------------------------------------------------------------------------- jaw harps
# kind: (lamella decay s, slot clearance as a share of the first swing, plucks per second by default, output lowpass Hz)
JAW_HARPS = {"morsing": (0.8, 0.25, 6.0, 4000.0),       # Carnatic steel harp, struck in rhythm against the teeth
             "khomus": (1.6, 0.15, 0.0, 4500.0),        # Yakut steel harp, one long pluck, high overtone melodies
             "kubing": (0.12, 0.35, 8.0, 2500.0)}       # Philippine bamboo lamella cut in its own frame: short, soft


def lamella_flow(x, gap):
    """Air let through the frame slot: the lamella opens it only while it swings out further than the clearance."""
    return np.maximum(x - gap, 0.0)


def pluck_times(dur, rate):
    if rate <= 0:
        return [0.0]
    return list(np.arange(0.0, max(dur - 0.02, 0.0), 1.0 / float(rate))) or [0.0]


@instrument("mouth_harp", "Jaw harp by kind: a lamella swings through its frame's slot and lets out a pulse of air on each cycle (narrower "
            "and duller as the swing decays); the mouth cavity picks out the overtones (`harmonics`). morsing (South Indian steel, "
            "struck in rhythm), khomus (Yakut steel, long ring), kubing (Philippine bamboo, short soft plucks).",
            family="plucked", span=("C2", "C4"), kind=("morsing", "morsing | khomus | kubing"),
            rate=(-1.0, "plucks per second (-1 = the kind's: morsing 6, khomus one pluck, kubing 8)"),
            harmonics=("4 6 8 6", "harmonic numbers the mouth selects through the note"))
def mouth_harp(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="morsing", rate=-1.0, harmonics="4 6 8 6"):
    tau, gap, r0, top = _kind(JAW_HARPS, kind)
    rate = r0 if rate < 0 else float(rate)
    n = _n(dur, sr, 0.1)
    t = np.arange(n) / sr
    amp = np.zeros(n)
    for ts in pluck_times(dur, rate):
        a = samples(ts, sr)
        amp[a:] = np.maximum(amp[a:], np.exp(-(t[a:] - ts) / tau) * np.minimum((t[a:] - ts) / 0.002, 1.0))
    amp = amp * np.clip((dur + 0.08 - t) / 0.06, 0.0, 1.0)
    x = amp * np.cos(2 * np.pi * freq * t)
    u = lamella_flow(x, gap) + 0.15 * x
    u = F.highpass(np.gradient(u) * sr / (2 * np.pi * freq), 30.0, sr)     # the mouth radiates the flow's rate of change
    y = _mouth(u, sr, freq, harmonics, dur, 0.2, 3.0)
    y = F.lowpass(y, min(top, 0.42 * sr), sr, 0.7, order=2)
    return _end(y / (np.max(np.abs(y)) + 1e-12) * 0.6 * (0.5 + 0.5 * vel), sr)


# ----------------------------------------------------------------------------- electric keys
PIANET_SWING = 0.55        # reed swing (share of the pickup gap) the adhesive pad leaves it with
PIANET_VEL = 0.25          # share of that swing the key speed changes: the pad lets go at the same pull
PIANET_PAD_S = 0.02        # the pad falls back on the reed at key-up
PIANET_MODE2 = 6.267       # second cantilever mode of the clamped reed


@instrument("pianet", "Hohner Pianet: steel reeds lifted by a sticky pad on each key and let go (so the dynamic barely changes the swing), "
            "the pad damping the reed again at key-up; `pickup` N reads the reed electrostatically (lopsided, even harmonics), T "
            "electromagnetically (rounder).",
            family="keys", span=("F2", "F6"), pickup=("N", "N (electrostatic) | T (electromagnetic)"), decay=(1.0, "x the reed's ring"))
def pianet(freq, dur, sr=DEFAULT_SR, vel=1.0, pickup="N", decay=1.0):
    _kind({"N": 0, "T": 1}, pickup, "pickup")
    tau = 1.5 * float(decay) * _kt(freq, 1.0, 0.3)
    n = _n(min(dur, 6.0 * tau), sr, 0.1)
    t = np.arange(n) / sr
    rate = np.where(t < dur, 1.0 / tau, 1.0 / PIANET_PAD_S)
    env = np.exp(-np.cumsum(rate) / sr)
    a = PIANET_SWING * (1.0 - PIANET_VEL + PIANET_VEL * float(np.clip(vel, 0.0, 1.2)))
    w = 2 * np.pi * freq * t
    x = a * env * (np.cos(w) + 0.06 * np.exp(-t / 0.01) * np.cos(PIANET_MODE2 * w) * (PIANET_MODE2 * freq < 0.45 * sr))
    pos = 1.0 / (1.0 - x) if pickup == "N" else x
    y = np.gradient(pos) * sr / (2 * np.pi * freq)
    y = F.lowpass(F.dc_block(y, sr), min(4500.0, 0.42 * sr), sr, 0.7, order=2)
    return _end(y / (np.max(np.abs(y)) + 1e-12) * 0.6 * (0.8 + 0.2 * min(vel, 1.0)), sr)


CP_LOSS = 1.8              # short strings in a portable frame: shorter ring than the grand's
PIEZO_HP = 120.0           # the bridge pickup reads string force, not board radiation: no low air and board modes under this
CP_PRESENCE = (1800.0, 1.0, 5.0)    # Hz, Q, dB of the preamp's bite


@instrument("electric_grand", "Electric grand (Yamaha CP-70 style): real hammered strings in a short frame read by piezo pickups under the "
            "bridge, so bright and close, with a quick ring, a thin bass and a forward mid bite; `chorus` adds the usual detuned double.",
            family="keys", span=("A0", "C8"), bright=(1.3, "felt hardness: 0.5 mellow .. 2 bright"), chorus=(0.0, "0..1 chorus depth"))
def electric_grand(freq, dur, sr=DEFAULT_SR, vel=1.0, bright=1.3, chorus=0.0):
    y = _bank(freq, dur, sr, vel, loss=CP_LOSS, hardness=float(np.clip(bright, 0.3, 3.0)), lid_state="open")
    y = F.highpass(y, PIEZO_HP, sr, order=2)
    y = F.peak(y, CP_PRESENCE[0], sr, CP_PRESENCE[1], CP_PRESENCE[2])
    if chorus > 0:
        t = np.arange(y.size, dtype=float)
        d = (0.007 + 0.002 * np.sin(2 * np.pi * 0.8 * t / sr)) * sr
        y = y + float(np.clip(chorus, 0, 1)) * 0.6 * np.interp(t - d, t, y, left=0.0)
    y = F.lowpass(y, min(5000.0, 0.42 * sr), sr, 0.7, order=2)
    return _end(y / (np.max(np.abs(y)) + 1e-12) * (0.3 + 0.6 * float(np.clip(vel, 0.0, 1.0))), sr)


BASSMAN_CAB = [(100.0, 1.0, 3.0)]     # closed 4x10 cabinet: the bump of its low resonance
BASSMAN_TOP = 2500.0
RHODES_BASS_STRIKE = 57.2 / 156.4   # strike line / tine length at the lowest key (mm / mm)
RHODES_BASS_BELL = 0.6              # the soft bass hammer tips: overtones the hammer excites, x the 73-key's


def rhodes_bass_bell():
    """`bell` of the bass: the soft-tip level moved to the bass strike line, by the second tine mode's shape at the strike
    point (relative to the first) against its value at the 73-key's strike point."""
    from .acoustic import RHODES_STRIKE, _cantilever_shape as s
    def r(x):
        return s(4.6941, x) / s(1.8751, x)
    return RHODES_BASS_BELL * abs(r(RHODES_BASS_STRIKE) / r(RHODES_STRIKE))


@instrument("rhodes_bass", "Rhodes piano bass: the 32 bass tines of a Rhodes (E1-B3) with the pickups set off-axis for a round fundamental, "
            "soft hammer tips striking at 0.37 of the tine (fewer tine overtones than the 73-key), through a bass amp and closed "
            "cabinet (`drive` its tubes).",
            family="bass", span=("E1", "B3"), drive=(0.3, "0..1 amp drive"), decay=(1.0, "x the measured tine sustain"))
def rhodes_bass(freq, dur, sr=DEFAULT_SR, vel=1.0, drive=0.3, decay=1.0):
    y = rhodes(freq, dur, sr, vel, voicing=0.7, bell=rhodes_bass_bell(), decay=decay)
    g = 1.0 + 4.0 * float(np.clip(drive, 0, 1))
    y = np.tanh(g * y) / np.tanh(g)
    y = _body(y, sr, BASSMAN_CAB, min(BASSMAN_TOP, 0.42 * sr))
    return _end(y / (np.max(np.abs(y)) + 1e-12) * (0.55 + 0.4 * min(vel, 1.0)), sr)
