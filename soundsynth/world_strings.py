"""World chordophones: Chinese, Russian, Andean and Latin plucked lutes, West African harps, Indian and Central Asian strings, and guitar variants.

One data table (`PL`, a modal-string spec per voice: scale length, open strings, tension, courses, contact, body bank) feeds the modal
string engine of `world_t`; bowed voices (sarangi, esraj) feed its bowed engine. `_sympathetic` is the shared resonator bank for the
drone and sympathetic strings of the Indian instruments.
"""
from __future__ import annotations

import numpy as np

from . import filters as F
from . import osc as O
from .acoustic import GUITAR_CHORDS
from .core import DEFAULT_SR, mix, samples
from .friction import _unit_bank
from .instruments import instrument
from .notes import to_freq
from .world_t import _BOW, _CONTOUR, _bowed, _finish_plucked, _plucked

_BASE = dict(press_side=0.3, t60_hi=0.25, position=0.15, exc="pluck", courses=1, spread=0.0, noise=0.07, release=0.3, ring=("", 0.0), top=5500.0)
_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_PC = {n: i for i, n in enumerate(_NAMES)}
# just-intonation scale degrees of the sympathetic strings (two octaves of a major-like raga scale on the tonic)
_DEG = (1.0, 9 / 8, 5 / 4, 4 / 3, 3 / 2, 5 / 3, 15 / 8)


def _ascending(letters, start=57):
    """Open strings from pitch classes, each the lowest octave not under the previous one (A D G -> A3 D4 G4)."""
    m, out = start - 1, []
    for L in letters.split():
        m = next(k for k in range(m, m + 13) if k % 12 == _PC[L])
        out.append(f"{_NAMES[m % 12]}{m // 12 - 1}")
    return tuple(out)


SAZ_TUNINGS = {"bozuk": "A D G", "duzen": "A D E", "abdal": "A A G", "kayseri": "A E A", "mustezat": "A D F", "misket": "A D F#",
               "ummi": "A A D", "yeksani": "A D A"}

# name: (description, family, span, spec, extras); spec = modal-string data, extras flags the voice gets as parameters
PL = {
    "pipa": ("Pipa: Chinese pear-shaped lute, steel-nylon strings snapped with the nails, bright with its body maximum near 700 Hz; "
             "`tremolo` is the lunzhi roll of rapid re-picks.", ("A2", "D6"),
             dict(wound_below=130.0, material="steel", tension=70.0, open=("A2", "D3", "E3", "A3"), scale=0.67, t60=1.5, contact=0.0003, noise=0.1, position=0.13,
                  body=[(350, 3, 4), (700, 3, 6), (1400, 3, 2)], top=6500.0), dict(tremolo=14.0, bend=1)),
    "ruan": ("Ruan: Chinese moon lute with a round shallow body, double nylon-steel courses, mellow and woody.", ("G2", "C5"),
             dict(wound_below=110.0, material="nylon", tension=50.0, open=("G2", "D3", "G3", "D4"), scale=0.60, t60=1.6, contact=0.0007, courses=2, spread=3.0,
                  position=0.2, body=[(180, 3, 5), (360, 3, 3), (720, 3, 2)], top=4500.0), dict(tremolo=10.0)),
    "liuqin": ("Liuqin: small Chinese willow-leaf lute, four steel strings, light and sweet, high body resonances.", ("G3", "G6"),
               dict(wound_below=200.0, material="steel", tension=60.0, open=("G3", "D4", "G4", "D5"), scale=0.45, t60=1.2, contact=0.0004, noise=0.09,
                    body=[(300, 3, 4), (600, 3, 5), (1100, 3, 2)], top=6000.0), dict(tremolo=12.0)),
    "yueqin": ("Yueqin: Chinese moon guitar, two double steel courses on a round box, short and plunky, body maximum near 500 Hz.", ("G3", "D5"),
               dict(wound_below=200.0, material="steel", tension=60.0, open=("G3", "D4"), scale=0.40, t60=1.0, contact=0.0004, courses=2, spread=4.0,
                    body=[(250, 3, 4), (500, 3, 7)], top=5500.0), {}),
    "balalaika": ("Balalaika prima: triangular Russian lute, strings E E A (two nylon, one steel), 435 mm scale, bright and dry; `tremolo` "
                  "is the fast plectrum tremolo.", ("E4", "E6"),
                  dict(material="nylon", tension=55.0, open=("E4", "A4"), scale=0.435, t60=1.0, contact=0.0005, courses=2, spread=3.0,
                       body=[(220, 3, 3), (450, 3, 4), (900, 3, 3)], top=5500.0), dict(tremolo=14.0)),
    "domra": ("Domra: round-bodied Russian lute, three steel strings in fourths, plectrum tremolo (`tremolo` re-picks per second).", ("E4", "E6"),
              dict(material="steel", tension=55.0, open=("E4", "A4", "D5"), scale=0.42, t60=1.2, contact=0.0006,
                   body=[(190, 3, 4), (380, 3, 3), (760, 3, 2)], top=5500.0), dict(tremolo=14.0)),
    "charango": ("Charango: Andean small lute, five double courses re-entrant (G C E A E), 370 mm scale, bright and jangling.", ("G4", "E6"),
                 dict(material="nylon", tension=40.0, open=("G4", "A4", "C5", "E5"), scale=0.37, t60=1.0, contact=0.0004, courses=2, spread=6.0,
                      noise=0.1, body=[(300, 3, 4), (600, 3, 4), (1200, 3, 3)], top=6000.0), dict(tremolo=10.0)),
    "cuatro": ("Cuatro venezolano: four nylon strings tuned re-entrant (B F# D A), warm and strummed.", ("F#3", "B5"),
               dict(material="nylon", tension=55.0, open=("F#3", "A3", "B3", "D4"), scale=0.55, t60=1.5, contact=0.0008,
                    body=[(200, 3, 4), (400, 3, 3), (800, 3, 2)], top=4500.0), {}),
    "tres": ("Tres cubano: three double steel courses, tuned G C E, bright and percussive (son, montuno).", ("C4", "E6"),
             dict(material="steel", tension=60.0, open=("C4", "E4", "G4"), scale=0.53, t60=1.4, contact=0.0004, courses=2, spread=4.0,
                  body=[(220, 3, 3), (440, 3, 4), (880, 3, 3)], top=6000.0), dict(tremolo=10.0)),
    "cavaquinho": ("Cavaquinho: small four-string Portuguese and Brazilian guitar tuned D G B D, bright and short (samba, choro).", ("D4", "D6"),
                   dict(material="steel", tension=45.0, open=("D4", "G4", "B4", "D5"), scale=0.33, t60=0.9, contact=0.0004,
                        body=[(300, 3, 3), (700, 3, 5)], top=6000.0), {}),
    "timple": ("Timple: Canarian five-string ukulele-sized lute, re-entrant nylon tuning, sweet and sparkling.", ("E4", "E6"),
               dict(material="nylon", tension=40.0, open=("E4", "G4", "A4", "C5", "D5"), scale=0.37, t60=0.9, contact=0.0005,
                    body=[(280, 3, 4), (560, 3, 4)], top=5500.0), {}),
    "kora": ("Kora: West African 21-string harp-lute, nylon strings off a notched bridge, a calabash and cowhide body with a low breathing "
             "cavity mode, buzzy leather rings (`buzz`).", ("D2", "F5"),
             dict(material="nylon", tension=35.0, L_ref=0.65, f_ref=220.0, L_exp=0.5, t60=1.2, contact=0.0007, noise=0.05, position=0.2,
                  body=[(110, 2.5, 7), (220, 3, 3), (440, 3, 3), (900, 3, 2)], top=4500.0), dict(buzz=0.2)),
    "ngoni": ("Ngoni: West African hunter's lute, few gut strings over a small skin-covered body, short and percussive with a rattle.",
              ("A2", "E5"),
              dict(material="nylon", tension=35.0, L_ref=0.55, f_ref=196.0, L_exp=0.5, t60=0.7, contact=0.001, noise=0.12,
                   body=[(150, 3, 4), (300, 3, 5), (600, 3, 2)], top=4500.0), dict(buzz=0.15)),
    "valiha": ("Valiha: Malagasy tube zither, strings around a bamboo tube plucked from both sides, a hollow ringing tone.", ("C3", "C6"),
               dict(material="steel", tension=55.0, L_ref=0.70, f_ref=220.0, L_exp=0.5, t60=2.5, contact=0.0006,
                    body=[(130, 3, 4), (260, 3, 3), (520, 3, 3), (1040, 3, 2)], top=6000.0), {}),
    "veena": ("Veena: Indian plucked lute with a long, curved jawari bridge that buzzes each note, side drone strings tuned to the tonic "
              "`sa` (Hz) ringing in sympathy.", ("C3", "C6"),
              dict(wound_below=135.0, material="steel", tension=60.0, open=("G2", "C3"), scale=0.78, t60=3.0, contact=0.0004, position=0.07, noise=0.08,
                   body=[(160, 3, 4), (320, 3, 3), (640, 3, 2)], top=5500.0), dict(buzz=0.35, sym=(130.81, 3), bend=1)),
    "sarod": ("Sarod: fretless steel-fingerboard lute plucked with a coconut-shell plectrum, notes slide (`bend`, `scoop`), "
              "`taraf` sympathetic strings tuned on the tonic `sa` ring after the note.", ("C3", "G5"),
              dict(material="steel", tension=65.0, open=("C3", "G3"), scale=0.70, t60=3.0, contact=0.0003, position=0.1, noise=0.1,
                   body=[(200, 3, 4), (400, 3, 4), (800, 3, 3)], top=5500.0), dict(sym=(130.81, 11), bend=1)),
    "saz": ("Saz / bağlama: Turkish long-necked lute, three double courses plucked with a plectrum; `tuning` is the düzen "
            "(bozuk, duzen, abdal, kayseri, mustezat, misket, ummi, yeksani).", ("A3", "A5"),
            dict(material="steel", tension=70.0, open=_ascending("A D G"), scale=0.88, t60=1.8, contact=0.0005, courses=2, spread=3.0,
                 body=[(170, 3, 4), (340, 3, 4), (700, 3, 3)], top=5500.0), dict(tuning="bozuk", bend=1)),
    "setar": ("Setar: Persian four-string lute, thin steel strings over a small walnut bowl, quiet and silvery.", ("C3", "C6"),
              dict(wound_below=135.0, material="steel", tension=25.0, open=("C3", "G3", "C4"), scale=0.50, t60=1.2, contact=0.0003,
                   body=[(300, 3, 3), (600, 3, 4)], top=6000.0), {}),
    "tar": ("Tar: Persian double-bowl lute with a skin face, three double steel courses plucked with a brass plectrum, hard and resonant.",
            ("C3", "C6"),
            dict(wound_below=135.0, material="steel", tension=65.0, open=("C3", "G3", "C4"), scale=0.58, t60=1.5, contact=0.0004, courses=2, spread=4.0,
                 body=[(190, 3, 5), (380, 3, 4), (760, 3, 3)], top=5500.0), {}),
    "dutar": ("Dutar: Central Asian two-string long lute tuned in fourths, soft nylon, strummed and picked.", ("A3", "A5"),
              dict(material="nylon", tension=40.0, open=("A3", "D4"), scale=0.65, t60=1.6, contact=0.0008,
                   body=[(180, 3, 4), (360, 3, 3)], top=4500.0), {}),
    "dombra": ("Dombra: Kazakh two-string lute tuned in fourths, pear-shaped body, dry and quickly decaying.", ("D3", "D5"),
               dict(material="nylon", tension=40.0, open=("D3", "G3"), scale=0.58, t60=1.0, contact=0.001,
                    body=[(150, 3, 4), (300, 3, 4)], top=4000.0), {}),
    "komuz": ("Komuz: Kyrgyz three-string fretless lute, gut strings strummed with the nails, hollow and woody.", ("E3", "E5"),
              dict(material="nylon", tension=40.0, open=("E3", "A3", "E4"), scale=0.58, t60=1.0, contact=0.0009,
                   body=[(160, 3, 4), (320, 3, 3)], top=4000.0), {}),
    "guitar_12": ("Twelve-string guitar: octave strings on the four low courses and unison pairs above, shimmering and wide (folk-rock, jangle).",
                  ("E2", "E5"),
                  dict(wound_below=150.0, material="steel", tension=80.0, open=("E2", "A2", "D3", "G3", "B3", "E4"), scale=0.65, t60=3.0, contact=0.0004, noise=0.1,
                       body=[(100, 3, 3), (200, 3, 2), (400, 3, 2)], top=5000.0), dict(octave=0.7)),
    "archtop": ("Archtop jazz guitar: carved top and floating bridge, bright pick attack and short sustain (swing, bebop comping).", ("E2", "E5"),
                dict(wound_below=150.0, material="steel", tension=85.0, open=("E2", "A2", "D3", "G3", "B3", "E4"), scale=0.635, t60=1.5, contact=0.0005, noise=0.12,
                     position=0.2, body=[(100, 3, 4), (210, 3, 3), (1800, 3, 3)], top=3500.0), {}),
    "flamenco_guitar": ("Flamenco guitar: low-action nylon strings, bright and short, with the `golpe` knock of a finger on the top.", ("E2", "E5"),
                        dict(wound_below=150.0, material="nylon", tension=60.0, open=("E2", "A2", "D3", "G3", "B3", "E4"), scale=0.65, t60=1.8, contact=0.0004,
                             noise=0.1, body=[(100, 3, 4), (200, 3, 3), (2000, 3, 2)], top=5000.0), dict(golpe=0.25)),
    "manouche_guitar": ("Gypsy-jazz guitar (Selmer style): big D-hole, steel strings, bright and nasal with a hard attack.", ("E2", "E5"),
                        dict(wound_below=150.0, material="steel", tension=85.0, open=("E2", "A2", "D3", "G3", "B3", "E4"), scale=0.64, t60=2.2, contact=0.0004,
                             noise=0.15, position=0.22, body=[(110, 3, 3), (1000, 2, 4), (2200, 3, 5)], top=4500.0), {}),
}


def _sympathetic(y, sr, freqs, mixv, t60=3.0, partials=3, tail=1.5, rolloff=1.0, top=5000.0, drive=0, corner=1000.0):
    """Bank of tuned resonators (each string with its first `partials` partials, gain k^-rolloff, up to `top` Hz) excited by `y`; a tone on a
    partial rings back at `mixv` times its own amplitude and keeps ringing `t60` after the main note is damped. `drive` > 0 excites the bank
    through that many shelves 1 + s / (2 pi corner) (flat below `corner` Hz, +6 dB/octave each above): a bridge whose admittance
    rises with frequency. Returns y with the
    bank added and `tail` seconds of ring."""
    if mixv <= 0 or len(freqs) == 0:
        return y
    f = np.array([k * x for x in freqs for k in range(1, partials + 1)], float)
    g = np.array([float(k) ** -rolloff for _ in freqs for k in range(1, partials + 1)])
    T = np.array([t60 / np.sqrt(k) for _ in freqs for k in range(1, partials + 1)])
    keep = f < min(0.42 * sr, top)
    f, g, T = f[keep], g[keep], T[keep]
    x = np.concatenate((y, np.zeros(samples(tail, sr))))
    scale = np.sqrt(6.9078 / (t60 * sr)) * np.sqrt(f.size)
    d = x
    for _ in range(int(drive)):
        d = d + np.concatenate(([0.0], np.diff(d))) * (sr / (2.0 * np.pi * corner))   # 1 + s / (2 pi corner)
    out = x + mixv * scale * _unit_bank(d, f, T, g, sr)
    m = samples(0.15, sr)
    out[-m:] *= np.cos(np.linspace(0, np.pi / 2, m)) ** 2
    return out


# the taraf is retuned for each raga to the raga's own notes, from Sa upward (sitarpedia.com "How to tune a sitar";
# Batish, RagaNet 4: 11 strings on Banaras / Miraj / Bombay / Delhi sitars, 13 on Bengal ones); just ratios, komal
# Re 16/15, komal Ga 6/5, tivra Ma 45/32, komal Dha 8/5, komal Ni 9/5
RAGA_TARAF = {
    "bilaval": _DEG,
    "yaman": (1.0, 9 / 8, 5 / 4, 45 / 32, 3 / 2, 5 / 3, 15 / 8),
    "bhairav": (1.0, 16 / 15, 5 / 4, 4 / 3, 3 / 2, 8 / 5, 15 / 8),
    "kafi": (1.0, 9 / 8, 6 / 5, 4 / 3, 3 / 2, 5 / 3, 9 / 5),
    "khamaj": (1.0, 9 / 8, 5 / 4, 4 / 3, 3 / 2, 5 / 3, 9 / 5),
    "bhupali": (1.0, 9 / 8, 5 / 4, 3 / 2, 5 / 3),
}


# sitar taraf bank, set against Weisser & Demoucron (POMA 15, 035006, 2014, Table 2: 13 sitar notes with and without the taraf):
# the taraf raises the centroid / f0 by 9 %, lowers Tristimulus 1 by 8 % and raises T3 by 8 %. Fitted on 13 bilaval notes
# from Sa (3 s, vel 0.8, sympathetic 0.25), centroid / T1 / T3: waveguide +2.5 / -17 / +4 %; fd keeps its old bank
# (no bridge drive: the driven bank stops the sympathy check, a raga note no longer rings twice as long), which darkens.
# ponytail: one bank cannot fit centroid, T1 and T3 together (T1 overshoots, the centroid rise is a quarter of the
# measured); no taraf T60 is published, t60 is the fit's. `scale` multiplies the level.
SITAR_TARAF_BANK = {"waveguide": dict(t60=3.0, partials=12, rolloff=0.25, top=20000.0, drive=2, corner=500.0, scale=0.2),
                    "fd": dict(scale=1.0)}


def _taraf(sa, n, raga="bilaval"):
    if raga not in RAGA_TARAF:
        raise ValueError(f"raga {raga!r}: one of {', '.join(RAGA_TARAF)}")
    d = RAGA_TARAF[raga]
    return [sa * d[i % len(d)] * 2 ** (i // len(d)) for i in range(int(n))]


def _jawari(y, sr, buzz):
    t = np.arange(y.size) / sr
    return y + buzz * F.peak(F.highpass(np.tanh(6.0 * y), 700, sr), 2400, sr, 1.2, 4.0) * (1 - np.exp(-t / 0.05)) * np.exp(-t / 0.9)


def _repick(one, freq, dur, sr, vel, rate):
    """Re-pick a held note `rate` times a second; each pick is cut when the next arrives."""
    step, k = 1.0 / rate, int(dur * rate)
    parts = []
    for i in range(k):
        y = one(freq, step if i < k - 1 else dur - i * step, vel * (1.0 if i % 2 == 0 else 0.8))
        if i < k - 1:
            y = y[:int(1.3 * step * sr)].copy()
            m = int(0.3 * step * sr)
            y[-m:] *= np.cos(np.linspace(0, np.pi / 2, m)) ** 2
        parts.append((y, i * step))
    return mix(parts, sr)


def _string_note(spec, freq, dur, sr, vel, position, contour=None, tremolo=0.0, octave=0.0, buzz=0.0, t60=None):
    def one(f, d, v):
        return _plucked(f, d, sr, v, spec, position, contour, t60=t60)[0]
    if tremolo > 0 and dur * tremolo >= 1.5:
        y = _repick(one, freq, dur, sr, vel, tremolo)
    else:
        y = one(freq, dur, vel)
    if octave > 0:
        y2 = one(2 * freq, dur, vel)
        n = min(y.size, y2.size)
        y = y[:n] + octave * y2[:n]
    return _jawari(y, sr, buzz) if buzz > 0 else y


def _make(name, desc, span, spec, ex):
    spec = dict(_BASE, **spec)
    params = dict(position=(spec["position"], "pluck point, 0.03..0.5 of the sounding length from the bridge"))
    if "tremolo" in ex:
        params["tremolo"] = (0.0, f"re-picks per second on held notes (0 = off; {ex['tremolo']:g} = the usual roll)")
    if "buzz" in ex:
        params["buzz"] = (ex["buzz"], "0..1 buzzing-bridge layer")
    if "octave" in ex:
        params["octave"] = (ex["octave"], "level of the octave strings of the low courses (0 = single strings)")
    if "golpe" in ex:
        params["golpe"] = (ex["golpe"], "0..1 knock of the finger on the top at the start of the note")
    if "sym" in ex:
        params["sa"] = (ex["sym"][0], "Hz, tonic the sympathetic strings are tuned on")
        params["sympathetic"] = (0.25, "0..1 level of the sympathetic ring (0 = off)")
        params["taraf"] = (ex["sym"][1], "number of sympathetic strings (scale degrees up from the tonic over two octaves)")
    if "tuning" in ex:
        params["tuning"] = (ex["tuning"], "|".join(SAZ_TUNINGS))
    if "bend" in ex:
        params.update(_CONTOUR)
    defaults = {k: v[0] for k, v in params.items()}

    def fn(freq, dur, sr=DEFAULT_SR, vel=1.0, **kw):
        p = dict(defaults, **kw)
        s = dict(spec)
        if name == "saz":
            if p["tuning"] not in SAZ_TUNINGS:
                raise ValueError(f"saz tuning {p['tuning']!r}: {list(SAZ_TUNINGS)}")
            s["open"] = _ascending(SAZ_TUNINGS[p["tuning"]])
        octave = float(p.get("octave", 0.0))
        if name == "guitar_12" and freq >= 240.0:       # the two top courses are unison pairs
            s.update(courses=2, spread=5.0)
            octave = 0.0
        contour = {k: p[k] for k in _CONTOUR if k in p} or None
        y = _string_note(s, freq, dur, sr, vel, p["position"], contour, float(p.get("tremolo", 0.0)), octave, float(p.get("buzz", 0.0)))
        if "golpe" in p and p["golpe"] > 0:
            y = y + p["golpe"] * 0.5 * _golpe(y.size, sr, vel) * np.max(np.abs(y))
        if "sa" in p:
            y = _sympathetic(y, sr, _taraf(p["sa"], p["taraf"]), float(np.clip(p["sympathetic"], 0, 1)))
        return _finish_plucked(y, sr, s, vel, "", 0.0, None)
    fn.__name__ = name
    instrument(name, desc, family="plucked", span=span, **params)(fn)


def _golpe(n, sr, vel):
    t = np.arange(n) / sr
    k = F.bandpass(O.white(n, seed=31), 900.0, sr, 1.0) * np.exp(-t / 0.012)
    return (np.sin(2 * np.pi * 105.0 * t) * np.exp(-t / 0.025) + 0.5 * k) * (0.4 + 0.6 * vel)


for _n, (_d, _sp, _spec, _ex) in PL.items():
    _make(_n, _d, _sp, _spec, _ex)

# ------------------------------------------------------------------------------------------------ bowed with sympathetic strings
_SKIN = dict(bridge_r=0.3, skin_loss=0.12, B=4e-5, t60=1.4, t60_hi=0.25, force=1.0, speed=0.3)
BOWED_IN = {
    "sarangi": dict(_SKIN, open=("G3", "C4"), L_open=0.45, bow_dist=0.05, skin_radius=0.05, skin_tension=400.0, skin_density=0.5, skin_gain=8.0,
                    cavity=(200.0, 3.0, 4.0), top=5500.0),
    "esraj": dict(_SKIN, open=("G3", "C4"), L_open=0.55, bow_dist=0.06, skin_radius=0.07, skin_tension=300.0, skin_density=0.5, skin_gain=8.0,
                  cavity=(180.0, 3.0, 4.0), top=5500.0),
}


def _bowed_voice(name, desc, span, ex):
    params = dict(_BOW, **_CONTOUR, sa=(130.81, "Hz, tonic the sympathetic strings are tuned on"),
                  sympathetic=(0.25, "0..1 level of the sympathetic ring (0 = off)"),
                  taraf=(ex, "number of sympathetic strings (scale degrees up from the tonic over two octaves)"))

    def fn(freq, dur, sr=DEFAULT_SR, vel=1.0, force=1.0, speed=0.3, bow_dist=0.0, skin_tension=1.0, sa=130.81, sympathetic=0.25, taraf=ex,
           bend=0.0, bend_at=0.5, bend_time=0.25, scoop=0.0, scoop_time=0.08, vib=0.0, vib_hz=5.5, vib_delay=0.3):
        c = dict(bend=bend, bend_at=bend_at, bend_time=bend_time, scoop=scoop, scoop_time=scoop_time, vib=vib, vib_hz=vib_hz, vib_delay=vib_delay)
        y = _bowed(freq, dur, sr, vel, BOWED_IN[name], force, speed, bow_dist or None, skin_tension, c)
        y = _sympathetic(y, sr, _taraf(sa, taraf), float(np.clip(sympathetic, 0, 1)))
        return y
    fn.__name__ = name
    instrument(name, desc, family="bowed", span=span, **params)(fn)


_bowed_voice("sarangi", "Sarangi: Indian bowed lute played with the nails on gut strings, a skin belly and a crowd of sympathetic strings that "
             "ring on after the bow (`taraf`, tonic `sa`); every note can slide.", ("G3", "G5"), 15)
_bowed_voice("esraj", "Esraj / dilruba: Indian bowed fretted lute, steel strings with a skin-covered resonator, sympathetic strings under the frets "
             "(`taraf`, tonic `sa`); slides and a singing tone.", ("G3", "G5"), 12)


# ------------------------------------------------------------------------------------------------ rasgueado
@instrument("rasgueado", "Flamenco rasgueado: a fan of `fan` strokes of the fingers across the strings of a chord shape on the root, "
            "bright nylon, each stroke a fast strum (crescendo).", family="plucked", span=("E2", "E5"),
            chord=("none", "none | maj | min | power: the shape on the root"), fan=(4, "number of finger strokes"),
            rate=(14.0, "strokes per second"), strum=(0.006, "s between the strings of one stroke"))
def rasgueado(freq, dur, sr=DEFAULT_SR, vel=1.0, chord="none", fan=4, rate=14.0, strum=0.006):
    if chord not in GUITAR_CHORDS:
        raise ValueError(f"rasgueado chord {chord!r}: {list(GUITAR_CHORDS)}")
    spec = dict(_BASE, **PL["flamenco_guitar"][2])
    shape = GUITAR_CHORDS[chord] or (0,)
    fan = max(1, int(fan))
    step = min(1.0 / max(rate, 1.0), max(dur, 0.04) / fan)
    step = max(1, round(step * freq)) / freq          # strokes a whole number of periods apart keep the root's phase
    parts = []
    for s in range(fan):
        v = vel * (0.55 + 0.45 * (s + 1) / fan)
        for j, st in enumerate(shape):
            d = max(dur - s * step - j * strum, 0.03)
            parts.append((_plucked(freq * 2 ** (st / 12), d, sr, v, spec, None, None, t60=0.5)[0], s * step + j * strum))
    y = mix(parts, sr)
    return _finish_plucked(y, sr, spec, vel, "", 0.0, None)
