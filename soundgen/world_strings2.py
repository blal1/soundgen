"""World chordophones, second lot: hammered dulcimers with a damper, bowed spike and pear fiddles, viols, East Asian zithers and lutes,
baroque lutes with diapasons, folk zithers with drones and chord bars, harps with pedals and levers, and historical keyboards.

Plucked and struck voices are rows of modal-string data fed to the `world_t` string engine (through `world_strings._make` when the
voice needs nothing more); bowed voices feed its bowed engine, a wooden body being a bank of plate modes over the air mode instead of
a skin. Keyboards drive the grand-piano bank and the harpsichord with the parameters that differ on the smaller instruments.
"""
from __future__ import annotations

import math

import numpy as np

from . import filters as F
from . import presets
from .acoustic import _body
from .core import DEFAULT_SR, mix, samples
from .instruments import REGISTRY, instrument
from .notes import to_freq
from .world_strings import _BASE, _NAMES, _PC, _golpe, _make, _repick, _string_note, _sympathetic, _taraf
from .world_t import _BOW, _CONTOUR, _bowed, _finish_plucked, _plucked


def _end(y, sr):
    """Fade the last 4 ms and pad 6 ms of silence (filters ring past the engine's own fade)."""
    m = min(samples(0.004, sr), y.size // 2)
    y = y.copy()
    y[-m:] *= np.cos(np.linspace(0, np.pi / 2, m)) ** 2
    return np.concatenate((y, np.zeros(samples(0.006, sr))))


def _pick(v, allowed):
    if v not in allowed:
        raise ValueError(f"{v!r}: one of {' | '.join(allowed)}")
    return v


def _contour(p):
    return {k: p[k] for k in _CONTOUR if k in p} or None


def _register(name, desc, family, span, params, fn):
    defaults = {k: v[0] for k, v in params.items()}

    def f(freq, dur, sr=DEFAULT_SR, vel=1.0, **kw):
        return fn(freq, dur, sr, vel, dict(defaults, **kw))
    f.__name__ = name
    instrument(name, desc, family=family, span=span, **params)(f)


# ------------------------------------------------------------------------------------------------ hammered dulcimers
HAMMERED = {
    "yangqin": dict(material="steel", tension=60.0, L_ref=0.55, f_ref=220.0, L_exp=0.5, t60=2.2, contact=0.0005, courses=3, spread=1.5,
                    position=0.12, noise=0.08, body=[(200, 3, 4), (420, 3, 3), (900, 3, 3), (1800, 3, 2)], top=6500.0),
    "cimbalom": dict(material="steel", tension=75.0, L_ref=0.75, f_ref=220.0, L_exp=0.5, t60=3.5, contact=0.0011, courses=4, spread=1.2,
                     position=0.12, noise=0.05, wound_below=146.83, body=[(110, 2.5, 4), (230, 3, 3), (480, 3, 3), (1000, 3, 2)], top=5500.0),
}
DAMPER_S = 0.06              # felt damper bar: time constant of the cut when the pedal is up
CIMBALOM_BASS_COURSES = 3    # wound copper bass courses below `wound_below`, steel treble courses of four above


def hammered_spec(name, freq):
    s = dict(_BASE, **HAMMERED[name])
    if freq < s.get("wound_below", 0.0):
        s["courses"] = CIMBALOM_BASS_COURSES
    return s


def _hammered(name):
    def fn(freq, dur, sr, vel, p):
        s = hammered_spec(name, freq)
        pedal = bool(p.get("pedal", 1))
        rel = DAMPER_S if not pedal else 50.0

        def one(f, d, v):
            return _plucked(f, d, sr, v, s, p["position"], release=rel)[0]
        y = _repick(one, freq, dur, sr, vel, p["tremolo"]) if p["tremolo"] > 0 and dur * p["tremolo"] >= 1.5 else one(freq, dur, vel)
        if pedal and name == "cimbalom":          # dampers off: the octave and fifth strings ring along
            y = _sympathetic(y, sr, [freq / 2, freq * 2 ** (7 / 12), freq * 2], 0.12, t60=2.0, tail=0.5)
        return _finish_plucked(y, sr, s, vel, "", 0.0, None)
    return fn


_HAM = dict(position=(0.12, "strike point, 0.03..0.5 of the sounding length from the bridge"),
            tremolo=(0.0, "alternating-hammer strokes per second on held notes (0 = single stroke; 12-16 = the usual roll)"))
_register("yangqin", "Yangqin: Chinese hammered dulcimer, courses of three steel strings struck with rubber-tipped bamboo beaters, bright "
          "and undamped; `tremolo` is the lunyin roll.", "plucked", ("D3", "D6"), dict(_HAM), _hammered("yangqin"))
_register("cimbalom", "Cimbalom: Hungarian concert hammered dulcimer, steel courses of four over wound bass courses of three, cotton-wrapped "
          "hammers; `pedal` lifts the damper bar (1: the strings ring on and the octave and fifth strings answer; 0: the felt cuts "
          "each note at its end).", "plucked", ("A2", "A6"),
          dict(_HAM, pedal=(1, "1 = damper pedal down (strings ring on), 0 = dampers on the strings (the note stops at its end)")),
          _hammered("cimbalom"))

# ------------------------------------------------------------------------------------------------ bowed fiddles and viols
_WOOD = dict(skin_radius=0.05, skin_tension=400.0, skin_density=0.5, skin_loss=0.2, bridge_r=0.3, skin_gain=-60.0)
VIOL_MODES = ((424, 4, 4.0), (512, 4, 4.0), (724, 4, 3.0), (1097, 4, 3.0), (1157, 4, 2.0), (1254, 4, 2.0))   # treble viol plate modes
VIOL_A0 = 270.0              # air mode of a treble-viol-sized box
VIOL_L = 0.36                # string length of the treble viol the modes belong to


def wood_body(L):
    """Plate modes and air mode of a wooden bowed body whose strings are L long: the treble viol's, scaled as 1 / size."""
    k = VIOL_L / L
    return dict(_WOOD, body=[(f * k, q, g) for f, q, g in VIOL_MODES], cavity=(VIOL_A0 * k, 3.0, 4.0))


_FID = dict(force=1.0, speed=0.3, t60_hi=0.3)
BOWED2 = {
    "rebab": dict(_FID, open=("G3", "D4"), L_open=0.36, bow_dist=0.05, B=3e-5, t60=1.2, skin_radius=0.06, skin_tension=300.0, skin_density=0.5,
                  skin_loss=0.14, bridge_r=0.3, skin_gain=8.0, cavity=(230.0, 3.0, 4.0), top=5000.0),
    "kamancheh": dict(_FID, open=("A3", "E4", "A4", "E5"), L_open=0.33, bow_dist=0.045, B=5e-5, t60=2.0, skin_radius=0.07, skin_tension=500.0,
                      skin_density=0.3, skin_loss=0.1, bridge_r=0.35, skin_gain=9.0, cavity=(300.0, 3.0, 4.0), top=5500.0),
    "kemenche": dict(_FID, **wood_body(0.26), open=("B3", "E4", "A4"), L_open=0.26, bow_dist=0.035, B=3e-5, t60=1.4, top=5000.0),
    "gadulka": dict(_FID, **wood_body(0.30), open=("E4", "A4"), L_open=0.30, bow_dist=0.04, B=3e-5, t60=1.6, top=5000.0),
    "gusle": dict(_FID, open=("D4",), L_open=0.40, bow_dist=0.05, B=1e-5, t60=0.9, t60_hi=0.12, skin_radius=0.08, skin_tension=350.0,
                  skin_density=0.6, skin_loss=0.15, bridge_r=0.3, skin_gain=8.0, cavity=(250.0, 3.0, 4.0), top=4500.0),
    "viol_treble": dict(_FID, **wood_body(0.36), open=("D3", "G3", "C4", "E4", "A4", "D5"), L_open=0.36, bow_dist=0.04, B=2e-5, t60=2.5),
    "viol_tenor": dict(_FID, **wood_body(0.50), open=("G2", "C3", "F3", "A3", "D4", "G4"), L_open=0.50, bow_dist=0.05, B=2e-5, t60=2.5),
    "viol_bass": dict(_FID, **wood_body(0.69), open=("D2", "G2", "C3", "E3", "A3", "D4"), L_open=0.69, bow_dist=0.06, B=2e-5, t60=2.5),
    "violone": dict(_FID, **wood_body(1.0), open=("G1", "C2", "F2", "A2", "D3", "G3"), L_open=1.0, bow_dist=0.08, B=2e-5, t60=2.5),
    "viola_d_amore": dict(_FID, **wood_body(0.37), open=("A2", "D3", "A3", "D4", "F#4", "A4", "D5"), L_open=0.37, bow_dist=0.04, B=2e-5, t60=1.6),
}
for _s in BOWED2.values():
    _s.setdefault("top", 5000.0)
FINGER_T60 = 0.35            # a fingertip stop damps the string to this share of a fret's (or open string's) ring
AMORE_SYMPATHETIC = ("A3", "D4", "A4", "D5", "F#5", "A5", "D6")   # the seven wire strings under the fingerboard


def _bow_note(spec, freq, dur, sr, vel, p, tail=0.3):
    s = dict(spec)
    if "frets" in p and not p["frets"]:
        s["t60"] *= FINGER_T60
    c = {k: p[k] for k in _CONTOUR}
    y = _bowed(freq, dur, sr, vel, s, p["force"], p["speed"], p["bow_dist"] or None, p.get("skin_tension", 1.0), c, tail=tail)
    if "body" in s:
        y = _body(y, sr, s["body"], min(s["top"], 0.42 * sr))
        y = y / max(np.max(np.abs(y)), 1e-12) * 0.8 * (0.5 + 0.5 * min(vel, 1.0))
    return y


def _bowed_fn(key_of, sym=None, tail=0.3):
    def fn(freq, dur, sr, vel, p):
        y = _bow_note(BOWED2[key_of(p)], freq, dur, sr, vel, p, tail=tail)
        if sym is not None:
            freqs = sym(p)
            y = _sympathetic(y, sr, freqs, float(np.clip(p["sympathetic"], 0, 1)))
        return _end(y, sr)
    return fn


def _bow_params(wood=False, **extra):
    b = dict(_BOW, speed=(0.3, _BOW["speed"][1]))
    if wood:
        b.pop("skin_tension")
    return dict(b, **_CONTOUR, **extra)


_SYM = dict(sympathetic=(0.25, "0..1 level of the sympathetic ring (0 = off)"))
_FRETS = dict(frets=(1, "1 = gut frets: a stopped note rings on after the bow like an open string; 0 = fingertip stop (damped)"))
for _n, _d, _sp in (
        ("rebab", "Rebab: Arab spike fiddle, two gut strings over a goatskin belly on a small frame, bowed upright on the knee; nasal and "
                  "reedy, every note can slide.", ("G3", "G5")),
        ("kamancheh", "Kamancheh: Persian spike fiddle, four steel strings over a fish-skin face on a round bowl, turned against the bow; "
                      "bright and singing.", ("A3", "A6")),
        ("gusle", "Gusle: Balkan one-string fiddle, a single string of horsehair over a skin-topped maple bowl, stopped from the side "
                  "without a fingerboard; rough, nasal, quickly fading highs.", ("D4", "B4"))):
    _register(_n, _d, "bowed", _sp, _bow_params(), _bowed_fn(lambda p, n=_n: n))
_register("kemenche", "Kemençe: Black Sea and Turkish pear-shaped fiddle, three strings stopped from the side by the nails, a carved "
          "wooden body (plate modes high for its size); bright and agile.", "bowed", ("B3", "B6"), _bow_params(wood=True),
          _bowed_fn(lambda p: "kemenche"))
_register("gadulka", "Gadulka: Bulgarian pear-shaped fiddle, three bowed strings stopped from the side by the nails over up to ten "
          "sympathetic strings tuned on the scale of `sa` (`taraf` of them) that ring on after the bow.", "bowed", ("E4", "E6"),
          _bow_params(wood=True, sa=(220.0, "Hz, tonic the sympathetic strings are tuned on"),
                      taraf=(8, "number of sympathetic strings (scale degrees up from the tonic)"), **_SYM),
          _bowed_fn(lambda p: "gadulka", sym=lambda p: _taraf(p["sa"], p["taraf"])))
_register("viola_da_gamba", "Viola da gamba: fretted viol of six gut strings in fourths around a third, bowed underhand, a flat-backed "
          "wooden body; quiet, reedy, the stopped notes ring on the frets after the bow; `kind` treble | tenor | bass.", "bowed",
          ("D2", "D5"), _bow_params(wood=True, kind=("bass", "treble | tenor | bass"), **_FRETS),
          _bowed_fn(lambda p: "viol_" + _pick(p["kind"], ("treble", "tenor", "bass")), tail=0.8))
_register("violone", "Violone: the great bass viol in G, six fretted gut strings over a deep wooden body an octave under the bass viol; "
          "the fretted notes ring after the bow.", "bowed", ("G1", "D4"), _bow_params(wood=True, **_FRETS),
          _bowed_fn(lambda p: "violone", tail=0.8))
_register("viola_d_amore", "Viola d'amore: baroque viola with seven bowed gut strings tuned to D major and seven wire strings under the "
          "fingerboard tuned the same, ringing in sympathy (`sympathetic`); silvery and haloed.", "bowed", ("A2", "A5"),
          _bow_params(wood=True, **_SYM), _bowed_fn(lambda p: "viola_d_amore", sym=lambda p: [to_freq(x) for x in AMORE_SYMPATHETIC]))

# ------------------------------------------------------------------------------------------------ East Asian plucked and struck
_make("sanshin", "Sanshin: Okinawan three-string lute, a python-skin face, strings tuned C F C plucked with a horn plectrum on the "
      "index finger; round and twangy, no buzz.", ("C3", "C6"),
      dict(material="nylon", tension=45.0, open=("C3", "F3", "C4"), scale=0.61, t60=1.2, contact=0.0004, noise=0.1, position=0.14,
           body=[(250, 3, 5), (500, 3, 3), (1000, 3, 3)], top=5000.0), dict(bend=1))
_make("gayageum", "Gayageum: Korean twelve-string silk zither on movable bridges, plucked with the fingers; the left hand presses behind the "
      "bridge for vibrato and bends (nonghyeon: `vib`, `bend`).", ("G2", "G5"),
      dict(material="gut", tension=30.0, L_ref=1.0, f_ref=98.0, L_exp=0.4, t60=2.5, contact=0.001, position=0.15, noise=0.05,
           body=[(100, 2.5, 4), (200, 3, 3), (400, 3.5, 2.5), (800, 4, 2)], top=4500.0), dict(bend=1))
_make("dan_tranh", "Đàn tranh: Vietnamese sixteen-string zither, steel strings on movable bridges plucked with metal finger picks, pressed "
      "behind the bridge for bends and vibrato.", ("C3", "D6"),
      dict(material="steel", tension=70.0, L_ref=0.8, f_ref=130.81, L_exp=0.45, t60=3.0, contact=0.0004, position=0.1, noise=0.06,
           body=[(130, 2.5, 4), (260, 3, 3), (520, 3.5, 3), (1000, 4, 2)], top=6000.0), dict(bend=1))
_make("psaltery", "Psaltery: medieval box zither, double courses of steel strings plucked with quills, undamped and bright.", ("C3", "C6"),
      dict(material="steel", tension=50.0, L_ref=0.45, f_ref=220.0, L_exp=0.5, t60=3.5, contact=0.0003, courses=2, spread=2.0, position=0.2,
           body=[(200, 3, 4), (450, 3, 3), (950, 3, 3)], top=6000.0), {})
_make("baroque_guitar", "Baroque guitar: five double gut courses tuned re-entrant (A D G B E with the fourth and fifth courses high), "
      "light and bright with no bass, made for strummed chords.", ("G3", "E5"),
      dict(material="gut", tension=50.0, open=("A3", "D4", "G3", "B3", "E4"), scale=0.68, t60=1.6, contact=0.0006, courses=2, spread=3.0,
           body=[(120, 3, 4), (240, 3, 3), (500, 3, 2)], top=4500.0), {})

PLUCK2 = {
    "biwa": dict(material="gut", tension=45.0, open=("E2", "B2", "E3", "A3"), scale=0.80, t60=1.8, contact=0.0004, noise=0.1, position=0.1,
                 body=[(150, 3, 4), (300, 3, 4), (650, 3, 3)], top=5000.0),
    "geomungo": dict(material="gut", tension=40.0, open=("A#1", "C#2", "D#2", "G#2", "A#2"), scale=1.1, t60=2.0, contact=0.0008, noise=0.08,
                     position=0.1, body=[(90, 2.5, 4), (180, 3, 3), (360, 3.5, 2.5)], top=4000.0),
    "dan_bau": dict(material="steel", tension=40.0, scale=1.0, t60=4.0, t60_hi=0.5, contact=0.0006, noise=0.04, release=0.5,
                    body=[(160, 2.5, 3), (320, 3, 3), (700, 3, 2)], top=5000.0),
}
BAU_PLUCK = 0.06             # pluck point on the whole string, from the bridge, next to the touched node
BAU_MAX_HARMONIC = 8


def bau_harmonic(freq, open_hz):
    """Harmonic of the open string the player touches for `freq` and the lever offset (cents) that closes the gap to it."""
    h = int(np.clip(round(freq / open_hz), 1, BAU_MAX_HARMONIC))
    return h, 1200.0 * math.log2(freq / (h * open_hz))


def _knocked(name, knock_key):
    def fn(freq, dur, sr, vel, p):
        s = dict(_BASE, **PLUCK2[name])
        y = _string_note(s, freq, dur, sr, vel, p["position"], _contour(p), buzz=float(p.get("sawari", 0.0)))
        k = float(np.clip(p[knock_key], 0, 1))
        if k > 0:
            y = y + k * 0.5 * _golpe(y.size, sr, vel) * np.max(np.abs(y))
        return _finish_plucked(y, sr, s, vel, "", 0.0, None)
    return fn


_POS = lambda d: dict(position=(d, "pluck point, 0.03..0.5 of the sounding length from the bridge"))  # noqa: E731
_register("biwa", "Biwa: Japanese short-necked lute, four silk strings over tall frets, the frets and nut cut for sawari so every note "
          "buzzes as it rings (`sawari`); the large bachi plectrum slaps the face (`bachi`).", "plucked", ("E2", "E5"),
          dict(_POS(0.1), sawari=(0.4, "0..1 buzz of the string on the frets and nut"), bachi=(0.3, "0..1 slap of the plectrum on the face"),
               **_CONTOUR), _knocked("biwa", "bachi"))
_register("geomungo", "Geomungo: Korean six-string fretted zither, thick silk strings struck and flicked with a bamboo stick (suldae) that "
          "also hits the leather pad on the board (`stick`); deep, woody and percussive.", "plucked", ("A#1", "A#4"),
          dict(_POS(0.1), stick=(0.5, "0..1 knock of the bamboo stick on the leather pad"), **_CONTOUR), _knocked("geomungo", "stick"))


def _dan_bau(freq, dur, sr, vel, p):
    h, _ = bau_harmonic(freq, p["open"])
    s = dict(_BASE, **PLUCK2["dan_bau"], open=(float(p["open"]),))
    x = (h * BAU_PLUCK) % 1.0              # the touched node keeps only the open string's modes h, 2h, ...: they see the pluck at h x
    y = _string_note(s, freq, dur, sr, vel, max(min(x, 1.0 - x), 0.03), _contour(p))
    return _finish_plucked(y, sr, s, vel, "", 0.0, None)


_register("dan_bau", "Đàn bầu: Vietnamese monochord, one steel string played only in harmonics (the palm touches a node while the pick "
          "plucks beside it) and bent by a flexible lever through a gourd: each note is the nearest harmonic of the open string with "
          "the lever closing the gap; `bend` and `vib` are the lever moving during the note.", "plucked", ("C4", "C6"),
          dict(open=(130.81, "Hz of the open string the harmonics are taken from"), **_CONTOUR), _dan_bau)

# ------------------------------------------------------------------------------------------------ baroque lutes with diapasons
LUTES = {
    "theorbo": dict(material="gut", tension=40.0, open=("A2", "D3", "G3", "B3", "E3", "A3"), scale=0.85, t60=2.2, contact=0.0009, position=0.18,
                    diapasons=("G1", "A1", "B1", "C2", "D2", "E2", "F2", "G2"), long=1.60, body=[(90, 3, 4), (180, 3, 3), (380, 3, 2)], top=3500.0),
    "archlute": dict(material="gut", tension=40.0, open=("G2", "C3", "F3", "A3", "D4", "G4"), scale=0.55, t60=2.0, contact=0.0009, position=0.18,
                     courses=2, spread=2.0, diapasons=("F1", "G1", "A1", "B1", "C2", "D2", "E2", "F2"), long=1.40,
                     body=[(110, 3, 4), (220, 3, 3), (450, 3, 2)], top=3800.0),
}
DIAPASON_T60 = 1.8           # the long unstopped bass strings ring this much longer than the stopped ones


def lute_spec(name, freq):
    """Spec of the string that sounds `freq`: a stopped course, or below the lowest course a long open diapason on the extended neck."""
    s = dict(_BASE, **LUTES[name])
    if freq < min(to_freq(o) for o in s["open"]) * 2 ** (-0.5 / 12):
        s.update(open=s["diapasons"], scale=s["long"], t60=s["t60"] * DIAPASON_T60, courses=1)
    return s


def _lute(name):
    def fn(freq, dur, sr, vel, p):
        s = lute_spec(name, freq)
        return _finish_plucked(_string_note(s, freq, dur, sr, vel, p["position"]), sr, s, vel, "", 0.0, None)
    return fn


_register("theorbo", "Theorbo: baroque bass lute, six stopped gut courses with the two top ones an octave down (re-entrant) and eight long "
          "unstopped diapasons on an extended neck, which ring longer and purer.", "plucked", ("G1", "A4"), _POS(0.18), _lute("theorbo"))
_register("archlute", "Archlute: small-bodied lute in G, six double stopped courses and eight single diapasons on an extended neck.",
          "plucked", ("F1", "G5"), _POS(0.18), _lute("archlute"))

# ------------------------------------------------------------------------------------------------ folk zithers
_CHORDS = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10)}
AUTOHARP = dict(material="steel", wound_below=130.0, tension=60.0, L_ref=0.40, f_ref=261.63, L_exp=0.5, t60=3.0, contact=0.0004, position=0.15, noise=0.03,
                body=[(150, 2.5, 4), (300, 3, 3), (700, 3, 2)], top=5000.0)
MUTED_T60 = 0.04             # a string under the felt of a chord bar


def autoharp_strings(freq, chord, width):
    """(frequency, open?) of every chromatic string strummed from the root up `width` octaves under the bar of `chord`."""
    tones = _CHORDS[chord]
    return [(freq * 2 ** (i / 12), i % 12 in tones) for i in range(int(round(12 * width)) + 1)]


def _autoharp(freq, dur, sr, vel, p):
    if p["chord"] not in _CHORDS:
        raise ValueError(f"autoharp chord {p['chord']!r}: {list(_CHORDS)}")
    s = dict(_BASE, **AUTOHARP)
    parts = []
    for j, (f, open_) in enumerate(autoharp_strings(freq, p["chord"], p["width"])):
        t = j * p["strum"]
        d = max(dur - t, 0.03)
        y = _plucked(f, d, sr, vel if open_ else 0.4 * vel, s, None, t60=None if open_ else MUTED_T60)[0]
        parts.append((y if open_ else 0.3 * y[:samples(d + 0.1, sr)], t))
    return _finish_plucked(mix(parts, sr), sr, s, vel, "", 0.0, None)


_register("autoharp", "Autoharp: chromatic zither strummed across while a chord bar's felts mute every string outside the chord: the open "
          "chord tones ring, the muted strings give a dull tick; `freq` is the root and lowest string of the strum.", "plucked", ("F2", "F4"),
          dict(chord=("maj", "maj | min | 7: the bar pressed"), width=(1.5, "octaves strummed up from the root"),
               strum=(0.012, "s between successive strings of the strum")), _autoharp)

DRONE_ZITHERS = {
    "appalachian_dulcimer": dict(material="steel", tension=50.0, open=("D4",), scale=0.70, t60=2.5, contact=0.0005, courses=2, spread=2.0,
                                 position=0.2, body=[(200, 2.5, 4), (400, 3, 3), (850, 3, 2)], top=5000.0, tonic=146.83),
    "epinette_vosges": dict(material="steel", tension=45.0, open=("C4",), scale=0.55, t60=2.0, contact=0.0004, courses=2, spread=2.0,
                            position=0.18, body=[(260, 3, 4), (520, 3, 3), (1100, 3, 2)], top=5500.0, tonic=130.81),
}


def drone_freqs(tonic):
    """The open drone strings: the tonic and the fifth above it."""
    return (tonic, 1.5 * tonic)


def _drone_zither(name):
    def fn(freq, dur, sr, vel, p):
        s = dict(_BASE, **DRONE_ZITHERS[name])
        parts = [(_plucked(freq, dur, sr, vel, s, p["position"])[0], 0.0)]
        g = float(np.clip(p["drone"], 0, 1))
        if g > 0:
            for j, f in enumerate(drone_freqs(p["tonic"])):
                y = _plucked(f, dur, sr, vel, dict(s, courses=1, open=(f,)), p["position"])[0]
                parts.append((g * y, 0.008 * (j + 1)))
        return _finish_plucked(mix(parts, sr), sr, s, vel, "", 0.0, None)
    return fn


_DRONE = lambda t: dict(_POS(0.2), drone=(0.4, "0..1 level of the open drone strings strummed with every note"),  # noqa: E731
                        tonic=(t, "Hz of the drones (tonic and fifth)"))
_register("appalachian_dulcimer", "Appalachian dulcimer: hourglass fretted zither on the lap, a melody pair noted on diatonic frets and two "
          "open drones (tonic and fifth, DAD) strummed with every note.", "plucked", ("D4", "D6"), _DRONE(146.83), _drone_zither("appalachian_dulcimer"))
_register("epinette_vosges", "Épinette des Vosges: small Lorraine box zither, a melody pair stopped with a wooden noter on diatonic frets and "
          "open drones on the tonic and fifth, strummed with a plectrum.", "plucked", ("C4", "C6"), _DRONE(130.81), _drone_zither("epinette_vosges"))

# ------------------------------------------------------------------------------------------------ harps
_LETTERS = "CDEFGAB"


def harp_set(spec):
    """Pitch classes (semitones from C, may repeat for enharmonics) of the seven string letters set by pedals or levers,
    from a spec of seven notes like "C D Eb F G Ab Bb" (each letter once; b or # after it)."""
    toks = spec.split()
    if len(toks) != 7 or sorted(t[0].upper() for t in toks) != sorted(_LETTERS):
        raise ValueError(f"pedal/lever setting needs the seven letters once each, e.g. 'C D Eb F G A Bb', not {spec!r}")
    out = []
    for t in toks:
        acc = t[1:]
        if acc not in ("", "b", "#"):
            raise ValueError(f"accidental of {t!r} must be b or #")
        out.append((_PC[t[0].upper()] + {"": 0, "b": -1, "#": 1}[acc]) % 12)
    return out


def harp_strings(freq, pcs, n):
    """The `n` strings of a glissando from `freq` (up if n > 0, down if n < 0) on a harp whose letters sound `pcs`: absolute 12-TET
    pitches, one string per letter per octave (enharmonic settings repeat a pitch)."""
    m0 = 69 + 12 * math.log2(freq / 440.0)
    strings = sorted(12 * o + pc for o in range(-1, 11) for pc in pcs)
    if n >= 0:
        sel = [m for m in strings if m >= m0 - 0.5][:n]
    else:
        sel = [m for m in strings if m <= m0 + 0.5][::-1][:-n]
    return [440.0 * 2 ** ((m - 69) / 12) for m in sel]


def _gliss(one, freq, dur, sr, vel, pcs, n, rate):
    fs = harp_strings(freq, pcs, int(n))
    parts = [(one(f, max(dur - j / rate, 0.05), vel), j / rate) for j, f in enumerate(fs)]
    return mix(parts, sr)


HARPS = {
    "lever": dict(material="nylon", tension=60.0, L_ref=0.55, f_ref=261.63, L_exp=0.6, t60=2.5, contact=0.0008, position=0.3, noise=0.04,
                  release=0.6, body=[(180, 3, 4), (380, 3, 3), (800, 3, 2)], top=4500.0),
    "wire": dict(material="steel", tension=70.0, L_ref=0.45, f_ref=261.63, L_exp=0.6, t60=5.0, contact=0.0003, position=0.25, noise=0.05,
                 release=1.0, body=[(200, 3, 4), (420, 3, 3), (900, 3, 2)], top=5000.0),
    "paraguayan": dict(material="nylon", tension=55.0, L_ref=0.60, f_ref=220.0, L_exp=0.6, t60=1.8, contact=0.0003, position=0.25, noise=0.08,
                       release=0.5, body=[(150, 3, 4), (300, 3, 3), (1000, 3, 3)], top=5500.0),
}
_GL = dict(gliss=(0, "strings swept from the note (+ up, - down); 0 = the single note"), rate=(16.0, "strings per second in the glissando"))


def _modal_harp(kind_of, set_of):
    def fn(freq, dur, sr, vel, p):
        s = dict(_BASE, **HARPS[kind_of(p)])

        def one(f, d, v):
            return _plucked(f, d, sr, v, s, p["position"])[0]
        y = _gliss(one, freq, dur, sr, vel, set_of(p), p["gliss"], p["rate"]) if p["gliss"] else one(freq, dur, vel)
        return _finish_plucked(y, sr, s, vel, "", 0.0, None)
    return fn


def _major(key):
    if key not in _PC:
        raise ValueError(f"key {key!r}: one of {list(_NAMES)}")
    return [(_PC[key] + i) % 12 for i in (0, 2, 4, 5, 7, 9, 11)]


_register("celtic_harp", "Celtic harp: lever harp on the knee, nylon strings at light tension plucked with the finger pads (`kind` lever), or "
          "the old wire-strung clàrsach plucked with the nails and ringing long (`kind` wire); `levers` sets the seven letters for a "
          "glissando (`gliss`).", "plucked", ("C2", "C6"),
          dict(_POS(0.3), kind=("lever", "lever | wire"), levers=("C D E F G A B", "the seven letters as set by the levers"), **_GL),
          _modal_harp(lambda p: _pick(p["kind"], ("lever", "wire")), lambda p: harp_set(p["levers"])))
_register("paraguayan_harp", "Paraguayan harp: light diatonic folk harp, nylon strings plucked with the fingernails, bright and dry with "
          "strong basses; glissandos (`gliss`) run on the major scale of `key`.", "plucked", ("C2", "C6"),
          dict(_POS(0.25), key=("C", "tonic of the diatonic tuning"), **_GL), _modal_harp(lambda p: "paraguayan", lambda p: _major(p["key"])))


def _pedal_harp(freq, dur, sr, vel, p):
    harp = REGISTRY["harp"]["fn"]

    def one(f, d, v):
        return harp(f, d, sr, v, position=p["position"])
    if not p["gliss"]:
        return one(freq, dur, vel)
    y = _gliss(one, freq, dur, sr, vel, harp_set(p["pedals"]), p["gliss"], p["rate"])
    return y / max(np.max(np.abs(y)), 1e-12) * 0.8 * (0.35 + 0.65 * vel)


_register("pedal_harp", "Pedal harp: the concert harp with its seven pedals, each setting one letter flat, natural or sharp in every octave; "
          "a glissando (`gliss`) sweeps the strings so the pedal setting is the scale or chord heard (enharmonic settings such as "
          "'C D# Eb F# Gb A B' give a diminished-seventh sweep).", "plucked", ("C1", "C7"),
          dict(_POS(0.38), pedals=("C D E F G A B", "the seven letters as set by the pedals"), **_GL), _pedal_harp)

# ------------------------------------------------------------------------------------------------ keyboards
def _bank(freq, dur, sr, vel, octave_tuned=False, **kw):
    """One key of the grand-piano bank. `octave_tuned`: the string is set where its stretched second partial is 2 f (a hard
    hammer brings the stretched partials forward, and the ear follows them)."""
    from .physical import bank_piano
    if octave_tuned:
        B = bank_piano.string_B(freq, kw.get("string"))[0]
        freq = freq * math.sqrt((1.0 + B) / (1.0 + 4.0 * B))
    y = bank_piano.note(freq, dur, sr, vel, tail=1.0, **kw)
    return y / (np.max(np.abs(y)) + 1e-12) * (0.3 + 0.7 * float(np.clip(vel, 0.0, 1.0)))


UPRIGHT_LOSS = 1.6           # shorter strings on a smaller board: the ring is shorter than the grand's
HALF_BLOW = 0.6              # the upright's soft pedal moves the hammers closer: this share of the hammer speed
FORTE_LOSS = 2.2             # light strings on a wooden frame
FORTE_LEATHER = 2.0          # leather-covered hammers: harder than felt
MODERATOR = 0.35             # the cloth strip between hammers and strings
BRASS = (1.0e11, 8500.0)     # E Pa, density kg/m3
IRON = (2.02e11, 7850.0)
# Anton Walter, Vienna, c. 1790 (FF-g3, a1 = 415 Hz; W. Gamerith collection, Oberschuetzen; measured by K. & S. Wittmayer
# and W. Gamerith; "fortepiano scaling list", nextftp.com/clav4/pdf/fortepiano_scaling.pdf, p. 6): key (MIDI of the
# note name), speaking length m, wire diameter m, wire (r red brass, b brass, i iron) and the list's densities kg/m3.
# Its tensions, T = 4 L^2 f^2 mu, are the list's to 1 % (c2: 9.33 kgf, listed 9.34). Bichords to f1, trichords above.
WALTER_1790 = ((29, 1.735, 0.87e-3, "r"), (36, 1.619, 0.76e-3, "b"), (41, 1.393, 0.68e-3, "i"), (48, 1.070, 0.61e-3, "i"),
               (53, 0.827, 0.54e-3, "i"), (60, 0.555, 0.54e-3, "i"), (65, 0.410, 0.48e-3, "i"), (72, 0.282, 0.44e-3, "i"),
               (77, 0.214, 0.44e-3, "i"), (84, 0.149, 0.41e-3, "i"), (89, 0.115, 0.38e-3, "i"))
WALTER_A1 = 415.0
WIRE = {"r": (BRASS[0], 8769.0), "b": (BRASS[0], 8536.0), "i": (IRON[0], 7769.0)}   # E Pa (brass for red brass), density
# Hamilton upright (new model, key system 763), plain steel strings, keys 31-88 (Fletcher 1964, JASA 36, 203, Table I):
# (diameter cm, speaking length cm) from key 31 (D#3) up. Below key 31 the strings are wound (the bank keeps the grand's).
HAMILTON_KEY0 = 31
HAMILTON_UPRIGHT = ((0.119, 86.1), (0.119, 83.6), (0.119, 81.1), (0.119, 78.5), (0.114, 76.0), (0.114, 73.4), (0.114, 70.8),
                    (0.114, 68.4), (0.109, 65.3), (0.109, 63.2), (0.109, 60.7), (0.109, 58.2), (0.104, 55.8), (0.104, 53.5),
                    (0.104, 51.4), (0.104, 49.4), (0.099, 47.4), (0.099, 45.3), (0.099, 43.6), (0.099, 41.7), (0.094, 40.0),
                    (0.094, 38.1), (0.094, 36.4), (0.094, 34.6), (0.094, 33.0), (0.094, 31.4), (0.094, 29.8), (0.094, 28.3),
                    (0.094, 23.8), (0.094, 22.8), (0.094, 21.9), (0.094, 21.0), (0.094, 20.1), (0.094, 19.1), (0.085, 18.3),
                    (0.085, 17.5), (0.085, 16.7), (0.085, 15.9), (0.085, 15.05), (0.085, 14.35), (0.085, 13.65), (0.085, 12.95),
                    (0.084, 12.25), (0.084, 11.55), (0.084, 10.88), (0.084, 10.24), (0.084, 9.63), (0.084, 9.15), (0.084, 8.60),
                    (0.084, 8.08), (0.079, 7.59), (0.079, 7.13), (0.079, 6.77), (0.079, 6.36), (0.079, 5.97), (0.079, 5.60),
                    (0.079, 5.25), (0.079, 4.90))
STEEL_RHO = 7850.0
SOUNDBOARDS = presets.schema("soundboard", {
    "modes": presets.F(tuple, of=presets.F(float, lo=10.0, hi=5000.0), unit="Hz"), "eta": presets.F(float, lo=1e-4, hi=0.5),
    "spacing": presets.F(float, lo=1.0, hi=500.0, unit="Hz"), "mass": presets.F(float, lo=0.1, hi=100.0, unit="kg"),
    "plate_hz": presets.F(float, lo=100.0, hi=10000.0, unit="Hz")})


def upright_board():
    """The upright's measured soundboard for the piano bank (`bank_piano.note(board=...)`)."""
    return dict(SOUNDBOARDS["upright"])


def forte_string(freq, a1=440.0):
    """The Walter fortepiano's string for the key sounding `freq` at pitch `a1`: speaking length and gauge
    log-interpolated between the measured keys, the wire of the nearest measured key at or below: {"d", "rho", "E",
    "L"} for the piano bank (the tension follows from the pitch played)."""
    midi = 69.0 + 12.0 * math.log2(max(freq, 1.0) * 440.0 / float(a1) / 440.0)
    keys = [r[0] for r in WALTER_1790]
    L = float(np.exp(np.interp(midi, keys, [math.log(r[1]) for r in WALTER_1790])))
    d = float(np.exp(np.interp(midi, keys, [math.log(r[2]) for r in WALTER_1790])))
    wire = WALTER_1790[max(0, int(np.searchsorted(keys, midi + 0.5, side="right")) - 1)][3]
    E, rho = WIRE[wire]
    return {"d": d, "rho": rho, "E": E, "L": L}


def upright_string(freq):
    """The Hamilton upright's plain steel string for the key nearest `freq` ({"d", "rho", "E", "L"} for the piano bank),
    or None in the wound bass (below key 31), where the bank keeps the grand's strings."""
    from .physical.bank_piano import E_STEEL
    k = int(round(49.0 + 12.0 * math.log2(max(freq, 1.0) / 440.0))) - HAMILTON_KEY0
    if k < 0:
        return None
    d, L = HAMILTON_UPRIGHT[min(k, len(HAMILTON_UPRIGHT) - 1)]
    return {"d": d * 1e-2, "rho": STEEL_RHO, "E": E_STEEL, "L": L * 1e-2}


def unison_factor(cents):
    """Trichord tension factor e_p that spreads the outer strings by about +-`cents`."""
    return float(2.0 ** (-abs(cents) / 600.0))


@instrument("upright_piano", "Upright piano: a Hamilton upright's measured plain strings (shorter than the grand's: 86 cm at D#3, 4.9 cm at C8; the wound bass and the hammers are the grand's) on an upright's soundboard (its measured low modes from 81 Hz, "
            "loss factor 0.02, a 9 kg plate with one mode every 19.5 Hz) in a closed case (shorter ring, thin fundamental in the low bass, "
            "darker top); `soft` is the half-blow pedal (the hammers start closer and hit slower), `pedal` the sustain.", family="keys",
            span=("A0", "C8"),
            bright=(1.0, "felt hardness: 0.5 mellow .. 2 bright"), pedal=(0, "1 = sustain pedal down"),
            soft=(0, "1 = half-blow soft pedal (hammer speed down, no una corda)"))
def upright_piano(freq, dur, sr=DEFAULT_SR, vel=1.0, bright=1.0, pedal=0, soft=0):
    v = vel * (HALF_BLOW if soft else 1.0)
    return _bank(freq, dur, sr, v, loss=UPRIGHT_LOSS, hardness=float(np.clip(bright, 0.3, 3.0)), pedal=bool(pedal), lid_state="half",
                 board=upright_board(), string=upright_string(freq))


@instrument("honky_tonk", "Honky-tonk (bar-room) piano: an upright (its measured soundboard) whose unisons have drifted apart, so every "
            "treble note beats (`detune`), with hard worn hammers and a rattly action. A piano just out of tune has its unisons 2-4 cents "
            "apart (the drift measured while tuning); the bar-room sound is wider than that, an effect.", family="keys", span=("A0", "C7"),
            detune=(12.0, "cents the outer strings of each trichord stand from the middle one: 2-4 = just out of tune, "
                          "above = the honky-tonk effect"),
            bright=(1.8, "felt hardness: worn hammers are hard"))
def honky_tonk(freq, dur, sr=DEFAULT_SR, vel=1.0, detune=12.0, bright=1.8):
    ep = unison_factor(detune) if detune > 0.05 else None
    y = _bank(freq, dur, sr, vel, loss=UPRIGHT_LOSS, hardness=float(np.clip(bright, 0.3, 3.0)), tuning_factor=ep, action=1.0, lid_state="half",
              octave_tuned=True, board=upright_board(), string=upright_string(freq))
    return F.lowpass(y, min(5000.0, 0.42 * sr), sr, 0.7, order=2)       # hard felt in a closed case: the top above 5 kHz stays in the box


@instrument("fortepiano", "Fortepiano: the Viennese piano of Mozart's time, F1-F6, strung as Anton Walter's of about 1790 (measured "
            "speaking lengths 1.74 m in the bass to 0.115 m at f3; red brass and brass in the low bass, iron from F2, 0.87 to 0.38 mm: "
            "light, nearly harmonic strings at a tenth of the modern tension), leather-covered hammers: bright attack, quick decay, "
            "a clear knock of the action; `moderator` slides a cloth strip under the hammers.", family="keys", span=("F1", "F6"),
            moderator=(0, "1 = cloth between hammers and strings: soft and veiled"),
            a1=(440.0, "pitch of a1 in Hz (every note moves by a1 / 440): 415 = the Walter's measured pitch, 435 = a restored Viennese piano of 1813"))
def fortepiano(freq, dur, sr=DEFAULT_SR, vel=1.0, moderator=0, a1=440.0):
    h = FORTE_LEATHER * (MODERATOR if moderator else 1.0)
    f = float(freq) * float(np.clip(a1, 380.0, 470.0)) / 440.0
    return _bank(f, dur, sr, vel, loss=FORTE_LOSS, hardness=h, action=1.0, octave_tuned=True, string=forte_string(f, a1))


VIRGINAL_PLUCK = {"muselar": 0.47, "spinett": 0.10}   # pluck point / length: near the middle, or near the left end


@instrument("virginal", "Virginal: rectangular single-strung harpsichord with the strings across the case; the muselar plucks near the middle "
            "(hollow, flute-like, even partials weak), the spinett near the end (nasal, reedy); `kind` muselar | spinett.",
            family="keys", span=("C2", "C6"), kind=("muselar", "muselar | spinett"))
def virginal(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="muselar"):
    if kind not in VIRGINAL_PLUCK:
        raise ValueError(f"virginal kind {kind!r}: {list(VIRGINAL_PLUCK)}")
    return REGISTRY["harpsichord"]["fn"](freq, dur, sr, vel, octave=0.0, soundboard=0.5, stops=1, lid=0.5, pluck=VIRGINAL_PLUCK[kind])


@instrument("spinet", "Spinet (bentside épinette): small wing-shaped harpsichord, one 8-foot string per key at a slant, a small soundboard and "
            "no lid resonance: thinner and drier than the harpsichord.", family="keys", span=("C2", "C6"))
def spinet(freq, dur, sr=DEFAULT_SR, vel=1.0):
    return REGISTRY["harpsichord"]["fn"](freq, dur, sr, vel, octave=0.0, soundboard=0.2, stops=1, lid=0.0)
