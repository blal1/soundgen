"""World aerophones: folk conical oboes, saxophones by size, brass-band horns, basset horn, flutes (dizi, xiao, fife,
tin whistle, alto and bass flute, traverso), free-reed boxes (bandoneon, concertina, melodeon, bayan) and the uilleann chanter.
Additive voices on the library's wind kernels (`_blown`, `_wind`, `_brass_hybrid`) and the free-reed oscillator."""
from __future__ import annotations
import numpy as np
from . import filters as F
from .acoustic import SAX_LATTICE_HARD, _air, _blown, _brass_hybrid
from .core import DEFAULT_SR
from .family_v import free_reed_voice
from .instruments import _kt, _n, instrument
from .more_instruments import _wind
from .physical.winds import SAX_LATTICE_FC

C_AIR = 343.0
TENOR_LOW_HZ = 103.83                        # Ab2, lowest sounding note of the tenor
ALTO_FC = SAX_LATTICE_FC["tenor"] * 138.59 / TENOR_LOW_HZ        # tone-hole cutoff scales with the size (lowest note)
BARI_FC = SAX_LATTICE_FC["tenor"] * 69.30 / TENOR_LOW_HZ


def _add(y, d, g):
    k = min(y.shape[0], d.shape[0])
    y[:k] += g * d[:k]
    return y


def _drone(f, dur, sr, vel, release):
    s = dict(tilt=1.2, even=0.15, corner=800.0, slope=3.0)
    return _blown(f, dur, sr, vel, s, s, attack=0.1, release=release, bloom=0.1, vib=(5.0, 0.0, 1.0), top=3000.0)


# ----------------------------------------------------------------------------- folk conical oboes
# name: (span, sounding bore length m)
OBOES = {"zurna": (("D4", "D6"), 0.40), "shehnai": (("C4", "C6"), 0.38), "suona": (("A3", "A5"), 0.40),
         "nadaswaram": (("F3", "F5"), 0.70), "gaita": (("C4", "D5"), 0.30)}
DESC = {"zurna": "Zurna: loud Anatolian / Balkan folk oboe, a short conical bore with a flared bell, bright and steady (outdoor weddings, halay).",
        "shehnai": "Shehnai: North Indian conical double reed with a brass bell, nasal and sweet at once (weddings, ceremonial music).",
        "suona": "Suona: Chinese folk oboe with a brass bell, piercing and vocal (processions, weddings, funerals, opera).",
        "nadaswaram": "Nadaswaram: very long South Indian conical oboe, loud and deep for its class (temple music, weddings).",
        "gaita": "Gaita galega: Galician bagpipe, a bright conical chanter over a bass drone (Celtic Spain)."}


def _oboe(name):
    span, L = OBOES[name]
    f1 = 3.0 * C_AIR / (2.0 * L)                 # first body resonance of the flared bore: a shorter bore sits higher
    body = [(f1, 0.35 * f1, 1.2), (2 * f1, 0.35 * f1, 0.7)]
    params = dict(pirouette=(1.0, "0..1 reed carried on a lip disc (no lip damping: brighter, steadier); 0 = reed between the lips"),
                  breath=(0.05, "reed hiss 0..1"))
    if name == "gaita":
        params.update(drone=(1.0, "0..1 level of the drones (ronco two octaves and ronquillo one octave under the tonic)"),
                      tonic=(261.63, "Hz of the tonic the drones sit on"))

    @instrument(name, DESC[name], family="wind", span=span, **params)
    def voice(freq, dur, sr=DEFAULT_SR, vel=1.0, pirouette=1.0, breath=0.05, drone=1.0, tonic=261.63):
        p = float(np.clip(pirouette, 0.0, 1.0))
        c = min(2.0 * f1, 3200.0)
        soft = dict(tilt=1.1 - 0.3 * p, formants=body, corner=c * (0.6 + 0.4 * p), slope=3.0)
        hard = dict(tilt=0.7 - 0.2 * p, formants=body, corner=c * (1.0 + 0.4 * p), slope=3.0)
        y = _blown(freq, dur, sr, vel, soft, hard, attack=0.02, release=0.06, bloom=0.02,
                   vib=(5.5, 0.03 + 0.1 * (1 - p), 0.25), top=5000.0, end_boost=2.0)
        n = y.shape[0]
        y = y + _air(n, sr, 2600, 1.0, 71) * float(breath) * 0.1 * np.minimum(1.0, np.abs(y) * 3)
        if name == "gaita" and drone > 0:
            for div, a in ((2.0, 0.08), (4.0, 0.12)):
                _add(y, _drone(tonic / div, dur, sr, vel, 0.06), float(drone) * a)
        return y * 0.5
    voice.__name__ = name
    return voice


for _k in OBOES:
    globals()[_k] = _oboe(_k)


# ----------------------------------------------------------------------------- saxophones by size
SAXES = {"soprano_sax": (("Ab3", "E6"), SAX_LATTICE_FC["soprano"], "Soprano saxophone (Bb, straight conical tube): bright and reedy, tone holes open the spectrum to about 1.3 kHz."),
         "alto_sax": (("Db3", "Ab5"), ALTO_FC, "Alto saxophone (Eb): the jazz and pop lead, tone-hole cutoff about 1 kHz."),
         "tenor_sax": (("Ab2", "E5"), SAX_LATTICE_FC["tenor"], "Tenor saxophone (Bb): broad, husky, tone-hole cutoff about 760 Hz."),
         "baritone_sax": (("Db2", "Ab4"), BARI_FC, "Baritone saxophone (Eb, 2.1 m sounding length): dark and growly, tone-hole cutoff about 500 Hz.")}


def _sax(name):
    span, fc, desc = SAXES[name]
    s = (fc / ALTO_FC) ** 0.5                     # body resonances follow the size

    @instrument(name, desc, family="wind", span=span, breath=(0.1, "air noise 0..1"), growl=(0.0, "0..1 rasp"))
    def voice(freq, dur, sr=DEFAULT_SR, vel=1.0, breath=0.1, growl=0.0):
        body = [(550 * s, 180 * s, 1.2), (1300 * s, 400 * s, 1.0), (2300 * s, 500 * s, 0.4)]
        y = _blown(freq, dur, sr, vel, dict(tilt=1.5, formants=body, corner=fc, slope=3.0),
                   dict(tilt=0.9, formants=body, corner=fc * SAX_LATTICE_HARD, slope=3.0),
                   attack=0.035, release=0.1, bloom=0.07, vib=(5.0, 0.2, 0.2), scoop=0.5, end_boost=2.0)
        n = y.shape[0]
        if growl > 0:
            y = y * (1 - 0.5 * growl * (1 + np.sin(2 * np.pi * 28 * np.arange(n) / sr)) / 2)
        y = y + _air(n, sr, min(1600.0, 3 * freq), 0.8, 54) * breath * 0.25 * np.minimum(1.0, np.abs(y) * 3 + 0.2)
        return y * 0.6
    voice.__name__ = name
    return voice


for _k in SAXES:
    globals()[_k] = _sax(_k)


# ----------------------------------------------------------------------------- brass band
# name: (span, conical share of the bore 0..1, body, description)
BRASS = {"cornet": (("E3", "Bb5"), 0.45, [(1100, 400, 1.2), (2300, 500, 0.6)], "Cornet: the brass band's soprano, a trumpet with a more conical bore: mellower, rounder, quick (brass bands, jazz, Salvation Army)."),
         "baritone_horn": (("E2", "Bb4"), 0.6, [(500, 200, 1.2), (1400, 400, 0.5)], "Baritone horn: narrower-bore cousin of the euphonium, tenor of the brass band, warm but lighter."),
         "euphonium": (("E2", "Bb4"), 0.8, [(450, 180, 1.2), (1100, 350, 0.5)], "Euphonium: wide conical bore, velvety and dark (brass band, concert band, military band solos)."),
         "sousaphone": (("E1", "Bb3"), 0.9, [(200, 90, 1.4), (600, 200, 0.5)], "Sousaphone: wrap-around tuba with a 660 mm forward bell and an 18 mm bore: huge, round, oompah bass (marching bands, second line).")}


def _brass(name):
    span, c, body, desc = BRASS[name]

    @instrument(name, desc, family="brass", span=span)
    def voice(freq, dur, sr=DEFAULT_SR, vel=1.0):
        y = _brass_hybrid(freq, dur, sr, vel, body, 1.6 + 1.1 * c, 0.75 + 1.0 * c, 0.45 + 0.42 * vel, 0.5,
                          top=5200.0 - 3000.0 * c, attack=0.03 + 0.05 * c, release=0.08 + 0.06 * c, seed=60 + len(name))
        return y * (0.62 + 0.06 * c)
    voice.__name__ = name
    return voice


for _k in BRASS:
    globals()[_k] = _brass(_k)


@instrument("basset_horn", "Basset horn: the alto clarinet in F, a cylinder bore with a bent neck and bell: dark, hollow and woody (Mozart, clarinet choirs).",
            family="wind", span=("F2", "F5"))
def basset_horn(freq, dur, sr=DEFAULT_SR, vel=1.0):
    even = _kt(freq, 0.08, 0.5)
    y = _blown(freq, dur, sr, vel, dict(tilt=1.7, even=even, formants=[(700, 300, 0.6)], corner=1100.0, slope=3.0),
               dict(tilt=1.2, even=even, formants=[(700, 300, 0.6)], corner=1800.0, slope=3.0),
               attack=0.045, release=0.09, bloom=0.06, vib=(5.0, 0.03, 0.3), end_boost=2.0)
    n = y.shape[0]
    return (y + _air(n, sr, min(3 * freq, 1800.0), 1.5, 53) * 0.02 * np.abs(y)) * 0.6


# ----------------------------------------------------------------------------- flutes
def _ornament(n, sr, kind):
    """Pitch excursion (semitones) and amplitude dip of a tin whistle cut (a flick up) or roll (cut and tap)."""
    bend, gap = np.zeros(n), np.ones(n)
    segs = {"cut": [(0.0, 0.025, 2.0)], "roll": [(0.06, 0.085, 2.0), (0.115, 0.14, -2.0)]}[kind]
    for a, b, s in segs:
        i, j = int(a * sr), int(b * sr)
        bend[i:j] = s
        gap[i:i + int(0.004 * sr)] = 0.3
        gap[j:j + int(0.004 * sr)] = 0.3
    k = max(1, int(0.002 * sr))
    return np.convolve(bend, np.ones(k) / k, mode="same")[:n], np.convolve(gap, np.ones(k) / k, mode="same")[:n]


# name: (span, tilt soft, tilt hard, corner soft, corner hard, breath, attack, vibrato depth, description)
FLUTES = {"dizi": (("D4", "D7"), 1.5, 1.0, 2800.0, 3600.0, 0.15, 0.03, 0.08, "Dizi: Chinese side-blown bamboo flute with a dimo membrane over an extra hole: a bright, buzzy rattle laid on the note (Chinese folk, opera, film)."),
          "xiao": (("D4", "D6"), 2.6, 2.0, 1800.0, 2200.0, 0.5, 0.09, 0.06, "Xiao: Chinese end-blown bamboo flute, soft, breathy and hollow (meditative, scholarly music)."),
          "fife": (("D5", "C7"), 1.0, 0.7, 3500.0, 4500.0, 0.12, 0.02, 0.0, "Fife: small high cylindrical flute, shrill and steady (marching, drum corps, revolutionary-war tunes)."),
          "tin_whistle": (("D5", "B6"), 1.8, 1.2, 3000.0, 3800.0, 0.1, 0.025, 0.0, "Tin whistle: six-hole fipple flute with Irish cuts and rolls (Irish and Scottish folk, film scores)."),
          "alto_flute": (("G3", "G6"), 2.2, 1.6, 1500.0, 2200.0, 0.35, 0.07, 0.1, "Alto flute (in G): a fourth under the concert flute, dark, velvety and breathy."),
          "bass_flute": (("C3", "C6"), 2.4, 1.8, 1300.0, 1900.0, 0.45, 0.1, 0.1, "Bass flute (in C): an octave under the concert flute, deep, airy and soft."),
          "traverso": (("D4", "D6"), 2.0, 1.5, 1800.0, 2400.0, 0.2, 0.05, 0.05, "Baroque traverso: one-key wooden flute, soft and veiled, with cross-fingered notes duller than the open ones.")}
_TRAV_OPEN = {0, 2, 4, 5, 7, 9, 10}          # semitones above A of the notes of D major: open fingerings


def _flute(name):
    span, ts, th, cs, ch, b0, att, vd, desc = FLUTES[name]
    params = dict(breath=(b0, "air noise 0..1"))
    if name == "dizi":
        params["dimo"] = (0.6, "0..1 membrane on the extra hole: buzz and bright rattle (0 = membrane off)")
    if name == "tin_whistle":
        params["ornament"] = ("", "'' | cut (a flick up before the note) | roll (cut and tap)")
    if name == "traverso":
        params["uneven"] = (1.0, "0..1 how much the cross-fingered notes are veiled and softer")

    @instrument(name, desc, family="wind", span=span, **params)
    def voice(freq, dur, sr=DEFAULT_SR, vel=1.0, breath=b0, dimo=0.6, ornament="", uneven=1.0):
        rel = 0.1
        n = _n(dur, sr, rel)
        veil = 1.0
        if name == "traverso" and int(round(12 * np.log2(freq / 440.0))) % 12 not in _TRAV_OPEN:
            veil = 1.0 - 0.45 * float(np.clip(uneven, 0, 1))
        body = [(2500.0, 800.0, float(dimo))] if name == "dizi" and dimo > 0 else []
        soft = dict(tilt=ts, corner=cs * veil, slope=3.0, formants=body)
        hard = dict(tilt=th, corner=ch * veil, slope=3.0, formants=body)
        bend = gap = None
        if name == "tin_whistle" and ornament:
            if ornament not in ("cut", "roll"):
                raise ValueError("ornament: '' | cut | roll")
            bend, gap = _ornament(n, sr, ornament)
        y = _wind(freq, dur, sr, vel, soft, hard, attack=att, release=rel, bloom=0.05, vib=(5.2, vd, 0.25), bend=bend,
                  top=4800.0)
        m = y.shape[0]
        y = y + _air(m, sr, min(2.0 * freq, 2800.0), 2.0, 72) * float(breath) * 0.25 * np.minimum(1.0, np.abs(y) * 3 + 0.2)
        if name == "dizi" and dimo > 0:                                    # membrane rattle: noise gated by the tone
            y = y + float(dimo) * 3.0 * F.bandpass(_air(m, sr, 3000, 1.0, 73), 3000.0, sr, 1.0) * F.lowpass(np.abs(y), 400.0, sr)
        if gap is not None:
            y = y * np.pad(gap, (0, max(0, m - len(gap))), constant_values=1.0)[:m]
        return y * 0.5 * veil ** 0.5
    voice.__name__ = name
    return voice


for _k in FLUTES:
    globals()[_k] = _flute(_k)


# ----------------------------------------------------------------------------- free reeds
# push and pull reeds of a bisonoric box are different reeds of different dimensions: pull reeds here are looser and brighter
BELLOWS = {"push": dict(Q=120.0, tone=5000.0), "pull": dict(Q=70.0, tone=7000.0)}
_BELLOWS = ("push", "push | pull: a bisonoric box sounds a different reed set on each bellows direction")


def _reeds(freq, dur, sr, vel, parts, bellows):
    if bellows not in BELLOWS:
        raise ValueError("bellows: push | pull")
    over = BELLOWS[bellows]
    y = sum(g * free_reed_voice(freq * 2 ** (s / 12.0 + c / 1200.0), dur, sr, "accordion", vel, **over) for s, c, g in parts)
    y = F.lowpass(y / sum(g for _, _, g in parts), float(np.clip(6.0 * freq, 1800.0, 3200.0)), sr, order=2)
    t = np.arange(y.size) / sr
    return y * np.minimum(t / 0.004, 1.0) * np.clip((dur + 0.06 - t) / 0.03, 0, 1) * 0.5 * (0.5 + 0.5 * vel)


@instrument("bandoneon", "Bandoneon: bisonoric tango reed box; each voice sounds two reeds an octave apart and the reed set changes with the bellows direction (tango).",
            family="winds", span=("C3", "C6"), bellows=_BELLOWS, octave=(0.45, "0..1 level of the reed an octave above"))
def bandoneon(freq, dur, sr=DEFAULT_SR, vel=1.0, bellows="push", octave=0.45):
    return _reeds(freq, dur, sr, vel, [(0, 0, 1.0), (12, 0, float(octave))] if octave > 0 else [(0, 0, 1.0)], bellows)


@instrument("concertina", "Concertina: small hexagonal reed box, brighter than an accordion (small chambers); anglo is bisonoric, english sounds the same both ways (English and Irish folk, sea shanties).",
            family="winds", span=("G3", "G6"), kind=("anglo", "anglo | english"), bellows=_BELLOWS)
def concertina(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="anglo", bellows="push"):
    if kind not in ("anglo", "english"):
        raise ValueError("kind: anglo | english")
    y = _reeds(freq, dur, sr, vel, [(0, 0, 1.0)], bellows if kind == "anglo" else "push")
    return F.highshelf(y, 1500.0, sr, 4.0)


@instrument("melodeon", "Melodeon: diatonic button accordion in wet musette tuning, three reeds a few cents apart (Cajun, English, Irish, Quebecois dance).",
            family="winds", span=("G3", "G6"), musette=(14.0, "cents between the reeds (wet tuning; 0 = dry)"), bellows=_BELLOWS)
def melodeon(freq, dur, sr=DEFAULT_SR, vel=1.0, musette=14.0, bellows="push"):
    m = float(musette)
    return _reeds(freq, dur, sr, vel, [(0, 0, 1.0), (0, m, 0.7), (0, -0.8 * m, 0.5)] if m else [(0, 0, 1.0)], bellows)


@instrument("bayan", "Bayan: Russian chromatic button accordion, dry tuning with a deep bass reed an octave under (Russian folk, concert accordion).",
            family="winds", span=("C2", "C6"), musette=(0.0, "cents between the reeds (0 = dry)"), bass=(0.35, "0..1 level of the 16-foot reed an octave below"))
def bayan(freq, dur, sr=DEFAULT_SR, vel=1.0, musette=0.0, bass=0.35):
    parts = [(0, 0, 1.0)] + ([(0, float(musette), 0.7)] if musette else []) + ([(-12, 0, float(bass))] if bass > 0 else [])
    return _reeds(freq, dur, sr, vel, parts, "push")


# ----------------------------------------------------------------------------- uilleann pipes
@instrument("uilleann_pipes", "Uilleann pipes chanter: narrow conical double-reed bore (4-5 mm throat, 36-41 cm), sweet and reedy; optional bass drones (Irish).",
            family="wind", span=("D4", "D6"), drones=(0.0, "0..1 level of the three drones (tenor, baritone, bass)"),
            chanter_d=(293.66, "Hz of the chanter's low D, which the drones sit on"))
def uilleann_pipes(freq, dur, sr=DEFAULT_SR, vel=1.0, drones=0.0, chanter_d=293.66):
    body = [(900, 300, 1.0), (2000, 500, 0.5)]
    y = _blown(freq, dur, sr, vel, dict(tilt=1.5, formants=body, corner=2200.0, slope=3.0),
               dict(tilt=1.0, formants=body, corner=3000.0, slope=3.0),
               attack=0.02, release=0.05, bloom=0.025, vib=(5.0, 0.0, 1.0), top=5000.0)
    if drones > 0:
        for div, a in ((2.0, 0.08), (4.0, 0.1), (8.0, 0.12)):
            _add(y, _drone(chanter_d / div, dur, sr, vel, 0.05), float(drones) * a)
    return y * 0.5
