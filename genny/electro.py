"""Electrophones: classic analog synthesizers, combo and theatre organs, toy and pocket instruments, an LPC talking
toy, guitar pedals and amplifiers, and the bass sounds of trap, dubstep and neurofunk.

Built on the shared filters (ladders, state variable, Korg 35), the band-limited oscillators, the amp tone stack of
`acoustic` and the speech synthesizer; the per-model settings of `vintage_synth` live in presets/vintage_synth.toml.
"""
from __future__ import annotations

import math

import numpy as np

from . import filters as F
from . import osc as O
from . import presets
from .acoustic import TONESTACKS, tonestack
from .core import DEFAULT_SR, mix, resample, samples, silence
from .dsp import oversampled, waveshape
from .env import adsr, apply
from .fx import _per_channel, effect
from .instruments import _n, _off, decay_env, instrument
from .notes import parse_sequence
from .sfx import sfx
from .spec import layer_type
from .synths import _fb_fm, analog_drift, reese

C4 = 261.63


def _lin(x, sr, ms=3.0):
    """Short linear fade in and out (gate edges, buffer ends)."""
    m = min(max(2, samples(ms / 1000.0, sr)), x.shape[0] // 2)
    r = np.linspace(0.0, 1.0, m)
    x = x.copy()
    x[:m] *= r
    x[-m:] *= r[::-1]
    return x


def _norm(y, vel, g=0.5):
    return y / (float(np.max(np.abs(y))) + 1e-12) * g * (0.5 + 0.5 * vel)


# ---------------------------------------------------------------------------------------------- vintage synths
VINTAGE = presets.schema("vintage_synth", {
    "waves": presets.F(tuple, of=presets.F(str, choices=("saw", "pulse", "square", "triangle", "sine")), default=("saw",)),
    "tune": presets.F(tuple, of=presets.F(float, lo=-36.0, hi=36.0), default=(0.0,)),
    "levels": presets.F(tuple, of=presets.F(float, lo=0.0, hi=2.0), default=()),
    "pwm": presets.F(float, lo=0.0, hi=0.45, default=0.0), "pwm_rate": presets.F(float, lo=0.0, hi=20.0, unit="Hz", default=0.8),
    "sub": presets.F(float, lo=0.0, hi=1.0, default=0.0), "noise": presets.F(float, lo=0.0, hi=1.0, default=0.0),
    "ring": presets.F(float, lo=0.0, hi=1.0, default=0.0), "polymod": presets.F(float, lo=0.0, hi=1.0, default=0.0),
    "drift": presets.F(float, lo=0.0, hi=20.0, unit="cents", default=0.0),
    "filter": presets.F(str, choices=("ladder", "ssm", "cem", "ir3109", "svf12", "korg35", "cs80", "diode"), default="ladder"),
    "cutoff": presets.F(float, lo=20.0, hi=12000.0, unit="Hz", default=1000.0), "res": presets.F(float, lo=0.0, hi=1.0, default=0.3),
    "env": presets.F(float, lo=0.0, hi=12000.0, unit="Hz", default=1500.0), "decay": presets.F(float, lo=0.01, hi=10.0, unit="s", default=0.4),
    "fsus": presets.F(float, lo=0.0, hi=1.0, default=0.3), "keytrack": presets.F(float, lo=0.0, hi=1.0, default=0.5),
    "hp": presets.F(float, lo=0.0, hi=2000.0, unit="Hz", default=0.0), "drive": presets.F(float, lo=0.1, hi=10.0, default=1.0),
    "attack": presets.F(float, lo=0.001, hi=5.0, unit="s", default=0.005), "a_decay": presets.F(float, lo=0.01, hi=10.0, unit="s", default=0.4),
    "sustain": presets.F(float, lo=0.0, hi=1.0, default=0.8), "release": presets.F(float, lo=0.005, hi=10.0, unit="s", default=0.15),
    "chorus": presets.F(str, choices=("none", "I", "II", "I+II"), default="none"),
    "layers": presets.F(int, lo=1, hi=2, default=1), "layer_detune": presets.F(float, lo=0.0, hi=50.0, unit="cents", default=0.0),
    "swell": presets.F(float, lo=0.0, hi=2.0, default=0.0), "swell_time": presets.F(float, lo=0.01, hi=5.0, unit="s", default=0.5),
    "glide": presets.F(float, lo=0.0, hi=10.0, unit="s", default=0.0),
    "glide_shape": presets.F(str, choices=("rc", "ota"), default="rc"),
    "glide_down": presets.F(float, lo=0.25, hi=4.0, default=1.0)})

# Portamento. rc: one pole in log frequency, time constant glide / 3 (95 % of any interval in `glide` s).
# ota: slew-limited (the OTA saturates): constant rate 1 / glide octaves per second for large intervals, the same
# exponential end as rc for small ones; OTA_KNEE = rate x time constant, octaves.
OTA_KNEE = 1.0 / 3.0


def glide_track(targets, sr, glide, shape="rc", down=1.0):
    """Pitch track (log2 Hz per sample) that glides towards the piecewise-constant `targets` (log2 Hz per sample),
    starting on targets[0]; `down` multiplies the glide time of falling moves."""
    lf = np.asarray(targets, float)
    if glide <= 0 or lf.size == 0:
        return lf.copy()
    out = np.empty_like(lf)
    edges = np.flatnonzero(np.diff(lf)) + 1
    cur = lf[0]
    for i, j in zip(np.r_[0, edges], np.r_[edges, lf.size]):
        x0 = cur - lf[i]
        tau = glide / 3.0 * (down if x0 > 0 else 1.0)
        k = np.arange(j - i + 1) / sr
        if shape == "ota":
            w = OTA_KNEE
            x = w * np.arcsinh(np.sinh(x0 / w) * np.exp(-k / tau))
        else:
            x = x0 * np.exp(-k / tau)
        out[i:j] = lf[i] + x[:-1]
        cur = lf[i] + x[-1]
    return out

# BBD chorus: LFO Hz, delay range ms (mode I, II, both buttons)
JUNO_CHORUS = {"I": (0.513, 1.66, 5.35), "II": (0.863, 1.66, 5.35), "I+II": (9.75, 3.3, 3.7)}


def bbd_chorus(x, sr, mode="I"):
    """Juno-style BBD chorus folded to mono: two delay taps swept by one triangle LFO in antiphase (the left and right
    BBDs), averaged with the dry signal; the wet path is low-passed like the BBD's clock filter."""
    rate, lo, hi = JUNO_CHORUS[mode]
    n = x.shape[0]
    t = np.arange(n) / sr
    tri = 2.0 * np.abs(2.0 * ((rate * t) % 1.0) - 1.0) - 1.0
    idx = np.arange(n, dtype=float)
    wet = sum(np.interp(idx - (lo + (hi - lo) * (0.5 + 0.5 * s * tri)) * sr / 1000.0, idx, x, left=0.0) for s in (1.0, -1.0)) / 2
    return 0.5 * (x + F.lowpass(wet, min(7000.0, 0.45 * sr), sr, 0.707))


def _pulse_c(f, n, sr, width):
    """Band-limited pulse whose two edges move symmetrically about the cycle's middle: pulse-width modulation changes
    the spectrum without shifting the phase of the harmonics (no pitch wobble)."""
    f = np.broadcast_to(np.asarray(f, float), (n,))
    w = np.broadcast_to(np.asarray(width, float), (n,))
    dt = np.maximum(f / sr, 1e-9)
    t = (O.phase(f, n, sr) - 0.5 + w / 2.0) % 1.0
    return np.where(t < w, 1.0, -1.0) + O._blep(t, dt, f) - O._blep((t + 1.0 - w) % 1.0, dt, f)


def _vcf(x, kind, fc, res, hp, sr):
    """The named filter, cutoff per sample."""
    fc = np.clip(fc, 20.0, 0.42 * sr)
    if kind == "ladder":
        return F.ladder(x, fc, sr, res, "moog") * (1.0 + 4.0 * res) ** 0.5
    if kind == "ssm":
        return F.ladder(x, fc, sr, res, "dangelo", drive=2.0, order=4)
    if kind == "ir3109":
        return F.ladder(x, fc, sr, res, "dangelo", drive=0.7, order=4)
    if kind == "cem":
        return F.ladder(x, fc, sr, res, "levien", drive=1.2) * (1.0 + 4.0 * res) ** 0.5
    if kind == "diode":
        return F.ladder(x, fc * 1.414, sr, res, "diode") * (1.0 + 17.0 * res) ** 0.5
    if kind == "svf12":
        return F.svf(np.tanh(x), "lowpass", fc, sr, q=0.707 + 6.0 * res)
    if kind == "korg35":
        y = F.korg35(x, max(hp, 20.0), sr, res=1.0 + 0.5 * res, sat=1.0, kind="highpass")
        return F.korg35(y, fc, sr, res=1.98 * res, sat=1.5)
    if kind == "cs80":
        y = F.svf(x, "highpass", max(hp, 20.0), sr, q=0.707 + 1.5 * res)
        return F.svf(y, "lowpass", fc, sr, q=0.707 + 3.0 * res)
    raise ValueError(f"unknown filter {kind!r}")


def _vintage_layer(p, freq, n, sr, vel, cents, seed):
    t = np.arange(n) / sr
    waves, tune = list(p["waves"]), list(p["tune"]) + [0.0] * 4
    lv = list(p["levels"]) + [1.0] * 4
    f0 = freq * 2.0 ** (cents / 1200.0)
    oscs = []
    for i, w in enumerate(waves):
        f = np.full(n, f0 * 2.0 ** (tune[i] / 12.0))
        if p["drift"]:
            f = f * analog_drift(n, sr, p["drift"], seed + 31 * i)
        if i == 0 and p["polymod"] and len(oscs) == 0 and len(waves) > 1:
            fb = f0 * 2.0 ** (tune[1] / 12.0)
            f = f * 2.0 ** (p["polymod"] * 2.0 * O.saw(fb, n, sr) / 12.0)        # osc B -> frequency of osc A
        width = 0.5 + p["pwm"] * np.sin(2 * np.pi * p["pwm_rate"] * t) if p["pwm"] else (0.5 if w == "square" else 0.3)
        o = _pulse_c(f, n, sr, width) if w in ("pulse", "square") else O.osc(w, f, n, sr)
        oscs.append(o * lv[i])
    x = sum(oscs)
    if p["ring"] and len(oscs) > 1:
        x = x + 2.0 * p["ring"] * oscs[0] * oscs[1]
    if p["sub"]:
        x = x + p["sub"] * O.square(f0 / 2.0, n, sr)
    if p["noise"]:
        x = x + p["noise"] * O.white(n, seed=seed)
    x = np.tanh(p["drive"] * x / (len(oscs) + p["sub"] + p["noise"]))
    if p["hp"] and p["filter"] not in ("korg35", "cs80"):
        x = F.highpass(x, p["hp"], sr)
    fc = p["cutoff"] * (freq / C4) ** p["keytrack"] + p["env"] * vel * (p["fsus"] + (1 - p["fsus"]) * decay_env(n, p["decay"], sr))
    if p["swell"]:
        fc = fc * (1.0 + p["swell"] * np.clip((t - p["attack"]) / p["swell_time"], 0.0, 1.0) ** 2)
    if p["polymod"] and len(waves) > 1:
        fc = fc * (1.0 + 0.5 * p["polymod"] * O.saw(f0 * 2.0 ** (tune[1] / 12.0), n, sr))
    return _vcf(x, p["filter"], np.minimum(fc, 4200.0), p["res"], p["hp"], sr)


@instrument("vintage_synth", "Classic analog synthesizer by name: Minimoog, Moog modular, Prophet-5, Juno-60/106, Jupiter-8, CS-80, "
            "OB-Xa, ARP 2600, MS-20, EMS VCS3 (oscillators, filter, contour and chorus of each; presets/vintage_synth.toml).",
            family="synth", span=("C2", "C6"),
            model=("minimoog", "minimoog | moog_modular | prophet5 | prophet5_rev3 | juno60 | juno106 | jupiter8 | cs80 | obxa | arp2600 | "
                               "ms20 | vcs3 | tb303 (slide only), or your own vintage_synth preset"),
            cutoff=(0.0, "Hz filter cutoff at rest, 0 = the model's"), res=(-1.0, "0..1 resonance, -1 = the model's"),
            chorus=("", "none | I | II | I+II (Juno BBD chorus), empty = the model's"),
            swell=(-1.0, "0..2 brightness that rises after the attack (CS-80 aftertouch), -1 = the model's"),
            glide=(-1.0, "s portamento time (rc: 95 % of the interval; ota: s per octave), -1 = the model's"),
            glide_shape=("", "rc (constant time) | ota (constant rate, exponential end), empty = the model's"),
            glide_from=(0.0, "Hz the note glides from (the previous note), 0 = no glide"))
def vintage_synth(freq, dur, sr=DEFAULT_SR, vel=1.0, model="minimoog", cutoff=0.0, res=-1.0, chorus="", swell=-1.0,
                  glide=-1.0, glide_shape="", glide_from=0.0):
    p = _vintage_params(model, cutoff, res, chorus, swell, glide, glide_shape)
    notes = [(float(dur), float(glide_from))] * (glide_from > 0) + [(float(dur), float(freq))]
    return _vintage_voice(p, notes, dur, sr, vel, start=1 if glide_from > 0 else 0)


def _vintage_params(model, cutoff=0.0, res=-1.0, chorus="", swell=-1.0, glide=-1.0, glide_shape=""):
    p = presets.get("vintage_synth", model)
    if cutoff:
        p["cutoff"] = float(cutoff)
    if res >= 0:
        p["res"] = float(np.clip(res, 0.0, 1.0))
    if swell >= 0:
        p["swell"] = float(swell)
    if chorus:
        p["chorus"] = str(chorus)
    if glide >= 0:
        p["glide"] = float(glide)
    if glide_shape:
        if glide_shape not in ("rc", "ota"):
            raise ValueError(f"glide_shape {glide_shape!r}: rc or ota")
        p["glide_shape"] = str(glide_shape)
    return p


def _vintage_voice(p, notes, dur, sr, vel, start=0):
    """One gate of `dur` s over the legato notes [(s, Hz)] (no retrigger), the pitch gliding from note to note.
    `start` > 0: the first `start` notes only give the pitch the gate starts from (an instant before it)."""
    n = _n(dur, sr, p["release"])
    freq = notes[start][1]
    seed = int(freq * 16) + 7
    if len(notes) > start + 1 or start:
        lf = np.full(n, math.log2(notes[-1][1]))
        i = 0
        for d_, f_ in notes[start:-1]:
            j = samples(d_, sr)
            lf[i:i + j] = math.log2(f_)
            i += j
        if start:
            lf = np.r_[math.log2(notes[start - 1][1]), lf]
        track = 2.0 ** glide_track(lf, sr, p["glide"], p["glide_shape"], p["glide_down"])
        freq = track[1:] if start else track
    d = p["layer_detune"] / 2.0
    y = sum(_vintage_layer(p, freq, n, sr, vel, c, seed + 101 * i) for i, c in enumerate((-d, d)[:p["layers"]] if p["layers"] > 1 else (0.0,)))
    y = F.lowpass(y, 5000.0, sr, 0.707, order=2)
    env = adsr(dur, p["attack"], p["a_decay"], p["sustain"], p["release"], sr)
    if p["swell"]:
        tt = np.arange(env.shape[0]) / sr
        env = env * (1.0 + 0.25 * p["swell"] * np.clip((tt - p["attack"]) / p["swell_time"], 0.0, 1.0))
    y = apply(F.dc_block(y, sr), env)
    if p["chorus"] != "none":
        y = bbd_chorus(np.concatenate([y, np.zeros(samples(0.006, sr))]), sr, p["chorus"])
    return _norm(y, vel)


@layer_type("vintage_line", "Monophonic vintage_synth line played legato with portamento: consecutive notes share one gate "
            "(no retrigger) and the pitch glides between them; a rest ends the phrase. steps (notes, '-' = rest), step, "
            "model, glide (s, -1 = the model's), glide_shape (rc | ota, empty = the model's), cutoff, res, chorus, swell, vel.")
def render_vintage_line(layer, sr, q):
    steps = layer.get("steps", "C3:1 G3:1")
    steps = parse_sequence(steps, float(layer.get("step", 0.5))) if isinstance(steps, str) else steps
    p = _vintage_params(str(layer.get("model", "minimoog")), float(layer.get("cutoff", 0.0)), float(layer.get("res", -1.0)),
                        str(layer.get("chorus", "")), float(layer.get("swell", -1.0)), float(layer.get("glide", -1.0)),
                        str(layer.get("glide_shape", "")))
    vel = float(layer.get("vel", 1.0))
    phrases, cur, t = [], None, 0.0
    for st in steps:
        d = float(st["dur"]) * q
        if st["pitches"]:
            if cur is None:
                cur = [t, [], vel * float(st.get("vel", 1.0))]
                phrases.append(cur)
            cur[1].append((d, float(st["pitches"][0])))
        else:
            cur = None
        t += d
    if not phrases:
        return silence(max(t, 0.1), sr)
    return mix([(_vintage_voice(p, notes, sum(d for d, _ in notes), sr, v), t0) for t0, notes, v in phrases], sr)


# ---------------------------------------------------------------------------------------------- organs
# kind: default stops (feet), tone (flute | square | reed), vibrato Hz, vibrato semitones, attack s
COMBO = {"farfisa": ("8,4", "reed", 6.5, 0.12, 0.004), "vox": ("16,8,4", "square", 5.5, 0.1, 0.004),
         "theatre": ("16,8,4,2.667,2", "flute", 7.0, 0.05, 0.04)}
THEATRE_TREMULANT = 0.35          # amplitude depth of the tremulant at tremulant = 1


def _organ_tone(kind, f, n, sr):
    if kind == "flute":                                           # stopped pipe: the fundamental and a weak twelfth
        return O.sine(f, n, sr) + 0.08 * O.sine(f * 3.0, n, sr)
    if kind == "square":                                          # divider square, rounded
        return F.lowpass(O.square(f, n, sr), min(float(np.mean(f)) * 6.0, 4000.0), sr, 0.707)
    return F.peak(F.highpass(O.pulse(f, n, sr, 0.3), 300.0, sr), 1800.0, sr, 1.5, 6.0)   # reed tab: bright and nasal


@instrument("combo_organ", "Combo and theatre organs: Farfisa (bright reed tabs, light vibrato), Vox Continental (rounded divider "
            "squares on 16' 8' 4'), Wurlitzer theatre organ (unified tibia ranks with a deep tremulant).",
            family="keys", span=("C2", "C6"),
            kind=("farfisa", "farfisa | vox | theatre"), stops=("", "footages in feet, e.g. '16,8,4,2.667,2' (empty = the kind's)"),
            vibrato=(1.0, "0..2 depth of the vibrato (farfisa, vox) or of the tremulant (theatre)"))
def combo_organ(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="farfisa", stops="", vibrato=1.0):
    if kind not in COMBO:
        raise ValueError("combo_organ kind must be farfisa|vox|theatre")
    st, tone, rate, semis, att = COMBO[kind]
    rel = 0.06 if kind != "theatre" else 0.25
    n = _n(dur, sr, rel)
    t = np.arange(n) / sr
    v = float(np.clip(vibrato, 0.0, 2.0))
    f = freq * 2.0 ** (v * semis * np.sin(2 * np.pi * rate * t) / 12.0)
    y = np.zeros(n)
    for ft in (float(s) for s in (stops or st).split(",") if s.strip()):
        h = 8.0 / ft
        fh = freq * h
        while fh > 4500.0 and fh > freq * 1.01:                   # the top octave folds back
            fh /= 2.0
        y += _organ_tone(tone, f * fh / freq, n, sr) * (1.0 if ft >= 8 else 0.7)
    if kind == "theatre":
        y *= 1.0 - v * THEATRE_TREMULANT * 0.5 * (1.0 + np.sin(2 * np.pi * rate * t))
    y = F.lowpass(y, 5000.0, sr, 0.707, order=2)
    return _norm(apply(y, adsr(dur, att, 0.0, 1.0, rel, sr)), vel)


# ---------------------------------------------------------------------------------------------- pocket instruments
OMNICHORD_CHORDS = {"maj": (0, 4, 7), "min": (0, 3, 7), "7": (0, 4, 7, 10)}


def _plate(freq, n, sr, sustain):
    """One strum-plate note: a divider square through a closing low-pass, a harp-like decay."""
    x = O.square(freq, n, sr)
    fc = np.minimum(freq * (2.0 + 6.0 * decay_env(n, 0.15, sr)), 3500.0)
    return F.lowpass(x, fc, sr, 0.707) * decay_env(n, sustain, sr)


@instrument("omnichord", "Omnichord: the strum plate (a harp of divider squares across the chord the buttons hold); `strum` "
            "sweeps the plate up from the note through the chord.",
            family="plucked", span=("C3", "C6"), chord=("maj", "maj | min | 7: the chord button held"),
            strum=(0, "plate notes swept upward from this one (0 = one note, 12 = a full sweep)"),
            spacing=(0.035, "s between plate notes of a strum"), sustain=(0.6, "s decay time constant of each note"))
def omnichord(freq, dur, sr=DEFAULT_SR, vel=1.0, chord="maj", strum=0, spacing=0.035, sustain=0.6):
    iv = OMNICHORD_CHORDS[chord]
    ring = max(float(dur), 0.05) + 4.0 * sustain
    parts = []
    for i in range(max(1, int(strum))):
        f = freq * 2.0 ** ((iv[i % len(iv)] + 12 * (i // len(iv))) / 12.0)
        if f > 4000.0:
            break
        m = samples(ring, sr)
        parts.append((_plate(f, m, sr, sustain) * _off(m, dur, sr, 0.08) * (0.9 ** i), i * spacing))
    return _norm(_lin(mix(parts, sr), sr, 2.0), vel)


@instrument("stylophone", "Stylophone: a stylus on a printed resistor keyboard, one buzzy narrow-pulse oscillator through a tiny "
            "speaker, hard on/off at contact; `vibrato` is the vibrato switch.",
            family="synth", span=("A2", "E4"), vibrato=(0.0, "0 off .. 1 the vibrato switch (6 Hz, a third of a semitone)"))
def stylophone(freq, dur, sr=DEFAULT_SR, vel=1.0, vibrato=0.0):
    n = samples(max(float(dur), 0.01), sr)
    f = freq * 2.0 ** (float(vibrato) * 0.33 * np.sin(2 * np.pi * 6.0 * np.arange(n) / sr) / 12.0)
    x = O.pulse(f, n, sr, 0.18) + 0.3 * O.saw(f, n, sr)
    x = F.highpass(x, 400.0, sr, 0.707, order=2)                                 # 4 cm speaker
    x = F.peak(F.peak(x, 1200.0, sr, 2.0, 8.0), 2800.0, sr, 2.0, 4.0)
    return _norm(_lin(F.lowpass(x, 4000.0, sr, 0.707, order=2), sr, 2.0), vel)


# preset: pulse width, octave-up level, attack s, decay s, sustain, release s, vibrato semitones, vibrato delay s
VL1 = {"piano": (0.25, 0.0, 0.002, 0.6, 0.0, 0.1, 0.0, 0.0), "fantasy": (0.5, 0.5, 0.002, 1.2, 0.2, 0.6, 0.15, 0.0),
       "violin": (0.33, 0.0, 0.08, 0.3, 0.9, 0.15, 0.2, 0.25), "flute": (0.5, 0.0, 0.05, 0.2, 0.85, 0.1, 0.12, 0.15),
       "guitar": (0.2, 0.2, 0.002, 0.35, 0.0, 0.08, 0.0, 0.0)}


@instrument("casio_vl1", "Casio VL-1 (VL-Tone) pocket keyboard: pulse-wave tone presets piano, fantasy, violin, flute, guitar "
            "through its small speaker (`vl1_rhythm` plays its rhythm box).",
            family="synth", span=("C3", "C6"), preset=("piano", "piano | fantasy | violin | flute | guitar"))
def casio_vl1(freq, dur, sr=DEFAULT_SR, vel=1.0, preset="piano"):
    w, octv, a, d, s, r, vib, vd = VL1[preset]
    n = _n(dur, sr, r)
    t = np.arange(n) / sr
    f = freq * 2.0 ** (vib * np.clip((t - vd) / 0.2, 0.0, 1.0) * np.sin(2 * np.pi * 5.5 * t) / 12.0)
    x = O.pulse(f, n, sr, w) + octv * O.pulse(2.0 * f, n, sr, w)
    x = F.lowpass(F.highpass(x, 250.0, sr), 3800.0, sr, 0.707, order=2)
    return _norm(apply(x, adsr(dur, a, d, s, r, sr)), vel)


# rhythm: 16 steps per bar of "po" (low blip), "pi" (high blip), "sha" (noise); x = hit
VL1_RHYTHMS = {"rock": ("x...x...x...x...", "..x...x...x...x.", "x.x.x.x.x.x.x.x."),
               "march": ("x.......x.......", "....x.......x...", "x...x...x...x..."),
               "waltz": ("x...........", "....x...x...", "x.x.x.x.x.x."),
               "swing": ("x.....x.....", "...x.....x..", "x..x.xx..x.x"),
               "bossanova": ("x..x..x...x..x..", "..x..x...x..x...", "x.x.x.x.x.x.x.x."),
               "samba": ("x..xx..xx..xx..x", "..x...x...x...x.", "xxxxxxxxxxxxxxxx")}


def _vl1_hit(kind, sr, vel):
    m = samples(0.06 if kind == "sha" else 0.09, sr)
    if kind == "sha":
        x = F.highpass(O.white(m, seed=3), 3000.0, sr) * decay_env(m, 0.012, sr)
    else:
        x = O.square(180.0 if kind == "po" else 900.0, m, sr) * decay_env(m, 0.02, sr)
    return _lin(F.lowpass(x, 4000.0, sr), sr, 0.5) * vel


@sfx("vl1_rhythm", "Casio VL-1 rhythm box: the three blips of its rhythm section (po, pi, sha) in its patterns.",
     pattern=("rock", "rock | march | waltz | swing | bossanova | samba"), bpm=(120.0, "tempo"), bars=(2, "bars"))
def vl1_rhythm(sr=DEFAULT_SR, pattern="rock", bpm=120.0, bars=2):
    rows = VL1_RHYTHMS[pattern]
    step = 60.0 / float(bpm) / 4.0
    parts = []
    for b in range(int(max(1, bars))):
        for kind, row, g in zip(("po", "pi", "sha"), rows, (0.9, 0.6, 0.35)):
            parts += [(_vl1_hit(kind, sr, g), (b * len(row) + i) * step) for i, c in enumerate(row) if c == "x"]
    y = mix(parts + [(silence(0.1, sr), int(max(1, bars)) * len(rows[0]) * step)], sr)
    return y / (float(np.max(np.abs(y))) + 1e-12) * 0.7


# ---------------------------------------------------------------------------------------------- LPC talking toy
LPC_SR = 8000
LPC_FRAME = 0.025                  # 40 frames per second
LPC_BITS = (5, 5, 4, 4, 4, 4, 4, 3, 3, 3)     # bits of k1..k10
LPC_ENERGY_DB = 2.0                # energy step (4 bits, 15 levels + silence)


def _chirp(n):
    """Excitation pulse of one period: a short downward chirp (made here, not a stored table)."""
    t = np.arange(40) / LPC_SR
    c = np.sin(2 * np.pi * (3000.0 * t - 25000.0 * t * t)) * np.exp(-t / 0.0012)
    out = np.zeros(n)
    m = min(n, 40)
    out[:m] = (c / np.sqrt(np.sum(c * c)))[:m]
    return out


def lpc_toy(x, pitch_scale=1.0, seed=0):
    """LPC-10 speech coder of a talking toy on a signal already at 8 kHz: 25 ms frames, ten reflection coefficients
    quantised (5, 5, 4 x 5, 3 x 3 bits on the arcsine scale), energy in 2 dB steps, voiced frames excited by a chirp
    per pitch period, unvoiced ones by random +-1, 1/A(z) lattice, 8-bit output."""
    from .physical.analysis import _lattice_synth, _levinson
    N = int(LPC_FRAME * LPC_SR)
    rng = np.random.default_rng(seed)
    nf = int(math.ceil(len(x) / N))
    xp = np.concatenate([x, np.zeros(nf * N + N - len(x))])
    K = np.zeros((nf, 10))
    out = np.zeros(nf * N)
    ph = 0
    for f in range(nf):
        fr = xp[f * N:(f + 2) * N] * np.hanning(2 * N)
        r = np.array([np.dot(fr[:2 * N - k], fr[k:]) for k in range(161)])
        if r[0] < 1e-9:
            continue
        rr = r[:11].copy()
        rr[0] *= 1.0001
        _, k, err = _levinson(rr, 10)
        K[f] = [math.sin(round(math.asin(v) / (math.pi / 2 ** b)) * (math.pi / 2 ** b)) for v, b in zip(k, LPC_BITS)]
        rms = math.sqrt(r[0] / (2 * N) * 2.67)                   # Hann window power 3/8
        e = round(20 * math.log10(rms + 1e-9) / LPC_ENERGY_DB) * LPC_ENERGY_DB
        g = 10 ** (e / 20) * math.sqrt(max(err, 0.0) / r[0]) if e > -60 else 0.0
        lag = 20 + int(np.argmax(r[20:161]))
        if r[lag] / r[0] > 0.35:
            P = max(10, int(round(lag / pitch_scale)))
            exc = np.zeros(N)
            while ph < N:
                exc[ph:] += _chirp(N - ph) * math.sqrt(P)
                ph += P
            ph -= N
        else:
            exc = rng.choice((-1.0, 1.0), N)
        out[f * N:(f + 1) * N] = exc * g
    y = _lattice_synth(out, K, float(N))[:len(x)]
    y = y / (float(np.max(np.abs(y))) + 1e-12)
    return np.round(y * 127.0) / 127.0


@sfx("lpc_speech", "Talking toy (Speak & Spell style): the speech synthesizer re-coded as 40 frames/s of 10-pole LPC at 8 kHz "
     "with chirp pulses, coarse quantisation, 8-bit output and a small speaker.",
     text=("spell", "what it says"), pitch=(110.0, "Hz of the voice"), rate=(0.9, "speaking speed"), lang=("en", "speech language"),
     seed=(0, "variation"))
def lpc_speech(sr=DEFAULT_SR, text="spell", pitch=110.0, rate=0.9, lang="en", seed=0):
    from .speech import render_speech
    v = resample(render_speech(str(text), sr=48000, pitch=float(pitch), rate=float(rate), lang=str(lang), seed=int(seed)), 48000, LPC_SR)
    y = lpc_toy(v, 1.0, int(seed))
    y = F.lowpass(F.highpass(y, 300.0, LPC_SR, 0.707, order=2), 3400.0, LPC_SR, 0.707, order=2)
    y = resample(y, LPC_SR, sr)
    return _lin(y / (float(np.max(np.abs(y))) + 1e-12) * 0.8, sr, 2.0)


# ---------------------------------------------------------------------------------------------- pedals and amps
def _fx_out(x, wet, sr, gain):
    wet = F.dc_block(np.asarray(wet, float), sr)
    m = min(samples(0.002, sr), wet.shape[0] // 2)
    wet[-m:] *= np.linspace(1.0, 0.0, m)
    return wet * gain


@effect("fuzz_face", "Fuzz Face (germanium two-transistor fuzz): very high gain into an asymmetric soft clip, even and odd "
        "harmonics, cleans up as the input drops.",
        fuzz=(0.8, "0..1 the fuzz pot"), bias=(0.3, "0 symmetric .. 0.6 starved, sputtery germanium bias"), level=(0.5, "0..1 output"))
def fuzz_face(x, sr=DEFAULT_SR, fuzz=0.8, bias=0.3, level=0.5):
    g, b = 5.0 + 95.0 * float(np.clip(fuzz, 0, 1)), float(np.clip(bias, 0, 0.6))
    def clip(v):                                  # saturates at +1 and at -(1 - bias): the off-centre transistor
        u = g * v
        return np.where(u >= 0, -np.expm1(-np.maximum(u, 0.0)), (1.0 - b) * np.expm1(np.minimum(u, 0.0) / (1.0 - b)))
    def one(s):
        y = oversampled(clip, F.highpass(s, 80.0, sr), 4)
        return _fx_out(s, F.lowpass(y, 5000.0, sr, 0.707), sr, 1.2 * float(level))
    return _per_channel(one, np.asarray(x, float))


TS_R = (4.7e3, 51e3, 500e3, 51e-12, 47e-9)    # gain-leg resistor, fixed and pot feedback resistors, feedback cap, gain-leg cap
TS_TONE_HZ = 723.0
TS_CLIP = 0.6                                  # diode knee, of full scale


def tube_screamer_linear(drive, sr):
    """(gain at 100 Hz, 1 kHz, 3 kHz) of the small-signal Tube Screamer path, tone at 0.5 (for checks)."""
    out = []
    for f in (100.0, 1000.0, 3000.0):
        n = sr
        s = 1e-4 * np.sin(2 * np.pi * f * np.arange(n) / sr)
        y = tube_screamer(s, sr, drive=drive, tone=0.5, level=1.0)
        out.append(float(np.std(y[n // 2:]) / np.std(s[n // 2:])))
    return tuple(out)


@effect("tube_screamer", "Tube Screamer (TS808 overdrive): the clipping path is high-passed at 720 Hz and soft-clipped by diodes "
        "in the op-amp feedback, then summed with the clean signal: the mid hump; tone low-pass at 723 Hz blended in.",
        drive=(0.5, "0..1 the drive pot (gain 12 .. 118)"), tone=(0.5, "0 dark .. 1 bright"), level=(0.5, "0..1 output"))
def tube_screamer(x, sr=DEFAULT_SR, drive=0.5, tone=0.5, level=0.5):
    r1, r2, rp, cf, c1 = TS_R
    d = float(np.clip(drive, 0, 1))
    G = (r2 + d * rp) / r1
    def one(s):
        v = G * F.onepole(s, "highpass", 1.0 / (2 * math.pi * r1 * c1), sr)
        v = F.onepole(v, "lowpass", min(1.0 / (2 * math.pi * (r2 + d * rp) * cf), 0.45 * sr), sr)
        y = s + TS_CLIP * np.tanh(v / TS_CLIP)
        lp = F.onepole(y, "lowpass", TS_TONE_HZ, sr)
        y = lp + float(np.clip(tone, 0, 1)) * (y - lp)
        return _fx_out(s, y, sr, float(level) / (1.0 + TS_CLIP))
    return _per_channel(one, np.asarray(x, float))


MUFF_TONE = (39e3, 10e-9, 22e3, 3.9e-9)     # low-pass R, C and high-pass R, C of the tone stack


def muff_tone(x, sr, tone=0.5):
    """Big Muff tone stack: a passive low-pass and high-pass blended by the pot, the scoop between them."""
    rl, cl, rh, ch = MUFF_TONE
    lp = F.onepole(x, "lowpass", 1.0 / (2 * math.pi * rl * cl), sr)
    hp = F.onepole(x, "highpass", 1.0 / (2 * math.pi * rh * ch), sr)
    t = float(np.clip(tone, 0, 1))
    return (1.0 - t) * lp + t * hp


@effect("big_muff", "Big Muff Pi fuzz: two cascaded diode-clipping gain stages with low-pass between them (long, smooth "
        "sustain), then the scooped low-pass / high-pass tone stack.",
        sustain=(0.6, "0..1 gain into the first clipping stage"), tone=(0.5, "0 bass .. 0.5 scooped .. 1 treble"), volume=(0.5, "0..1 output"))
def big_muff(x, sr=DEFAULT_SR, sustain=0.6, tone=0.5, volume=0.5):
    def one(s):
        v = F.highpass(s, 100.0, sr) * (5.0 + 120.0 * float(np.clip(sustain, 0, 1)))
        for _ in range(2):
            v = F.lowpass(waveshape(v, "tanh", 1.0, 0.0, 4), 3400.0, sr, 0.707) * 30.0
            v = F.highpass(v, 100.0, sr)
        y = muff_tone(np.tanh(v / 30.0), sr, tone)
        return _fx_out(s, y, sr, 2.0 * float(volume))
    return _per_channel(one, np.asarray(x, float))


# tone stack R1 treble pot, R2 bass pot, R3 mid pot, R4 slope resistor, C1, C2, C3 (the AC30 top boost as the same network)
TONESTACKS.update({k: v for k, v in {"marshall": (220e3, 1e6, 22e3, 33e3, 470e-12, 22e-9, 22e-9),
                                     "mesa": (250e3, 250e3, 10e3, 100e3, 250e-12, 100e-9, 47e-9),
                                     "ac30": (1e6, 1e6, 10e3, 100e3, 50e-12, 22e-9, 22e-9)}.items() if k not in TONESTACKS})
# model: input high-pass Hz, preamp stage gains, tube bias, power-amp bias, cabinet (HP Hz, HP Q, peaks (Hz, Q, dB), LP Hz)
AMPS = {"marshall": (90.0, (10.0, 4.0), 0.25, 0.0, (90.0, 1.2, ((2500.0, 1.5, 4.0),), 4500.0)),
        "ac30": (60.0, (8.0, 3.0), 0.45, 0.3, (110.0, 0.7, ((3000.0, 1.5, 5.0),), 5000.0)),
        "mesa": (200.0, (14.0, 10.0, 6.0, 4.0), 0.2, 0.0, (75.0, 1.3, ((1500.0, 1.2, 3.0), (3200.0, 2.0, 4.0)), 4800.0))}


def cabinet(x, sr, model="marshall"):
    """Guitar speaker cabinet as filters: the low resonance, the cone's presence peaks, the steep top roll-off."""
    hp, q, peaks, lp = AMPS[model][4]
    y = F.highpass(x, hp, sr, q, order=1)
    for f, qq, db in peaks:
        y = F.peak(y, f, sr, qq, db)
    return F.lowpass(y, lp, sr, 0.707, order=2)


@effect("guitar_amp", "Guitar amplifier: Marshall plexi (two stages, EL34 push-pull), Vox AC30 top boost (class A, more even "
        "harmonics), Mesa high gain (four cascaded stages after a tight 200 Hz high-pass), each with its tone stack and cabinet.",
        model=("marshall", "marshall | ac30 | mesa"), gain=(0.5, "0..1 preamp gain"), treble=(0.5, "0..1"), middle=(0.5, "0..1"),
        bass=(0.5, "0..1"), cab=(1, "1 = the model's speaker cabinet, 0 = direct out"), level=(0.5, "0..1 output"))
def guitar_amp(x, sr=DEFAULT_SR, model="marshall", gain=0.5, treble=0.5, middle=0.5, bass=0.5, cab=1, level=0.5):
    if model not in AMPS:
        raise ValueError("guitar_amp model must be marshall|ac30|mesa")
    hp, stages, tb, pb, _ = AMPS[model]
    g = float(np.clip(gain, 0, 1))
    def one(s):
        v = F.highpass(s, hp, sr)
        for i, k in enumerate(stages):
            v = waveshape(v, "tanh", 1.0 + (k - 1.0) * (g if i == 0 else 0.5 + 0.5 * g), tb, 2)
            v = F.lowpass(F.highpass(v, 30.0, sr), min(9000.0, 0.45 * sr), sr)
        v = tonestack(v, sr, treble, middle, bass, model)
        v = waveshape(v / (float(np.max(np.abs(v))) + 1e-9), "tanh", 2.0, pb, 2)
        if cab:
            v = cabinet(v, sr, model)
        return _fx_out(s, v / (float(np.max(np.abs(v))) + 1e-9), sr, 1.2 * float(level))
    return _per_channel(one, np.asarray(x, float))


# ---------------------------------------------------------------------------------------------- bass music
@layer_type("slide808", "808 bass line that glides between consecutive notes (trap slides): steps (notes, '-' = rest), step, "
            "glide (s to reach 95 % of the next note), decay, drive, punch, vel.")
def render_slide808(layer, sr, q):
    steps = parse_sequence(layer.get("steps", "C2:1 G1:1"), float(layer.get("step", 0.5))) if isinstance(layer.get("steps", ""), str) else layer["steps"]
    glide, decay = float(layer.get("glide", 0.08)), float(layer.get("decay", 1.5))
    return slide808(steps, sr, q, glide, decay, float(layer.get("drive", 0.3)), float(layer.get("punch", 0.5)), float(layer.get("vel", 1.0)))


def slide808(steps, sr, q=1.0, glide=0.08, decay=1.5, drive=0.3, punch=0.5, vel=1.0):
    """Consecutive notes form one phrase with no retrigger: the pitch follows a one-pole glide in log frequency
    (time constant glide / 3), the amplitude one decay from the phrase's first note."""
    phrases, cur, t = [], None, 0.0
    for st in steps:
        d = float(st["dur"]) * q
        if st["pitches"]:
            if cur is None:
                cur = [t, []]
                phrases.append(cur)
            cur[1].append((d, float(st["pitches"][0])))
        else:
            cur = None
        t += d
    if not phrases:
        return silence(max(t, 0.1), sr)
    parts = []
    for t0, notes in phrases:
        held = sum(d for d, _ in notes)
        n = samples(min(held + 0.25, held + decay), sr)
        lf = np.full(n, math.log(notes[-1][1]))
        i = 0
        for d, f in notes:
            j = samples(d, sr)
            lf[i:i + j] = math.log(f)
            i += j
        if glide > 0:
            lf = F.onepole(lf - lf[0], "lowpass", 3.0 / (2 * math.pi * glide), sr) + lf[0]
        f = np.exp(lf) * 2 ** (7.0 * punch * decay_env(n, 0.03, sr) / 12)
        g = 1 + 5 * drive
        x = F.lowpass(np.tanh(O.sine(f, n, sr) * g) / np.tanh(g), 1200, sr)
        env = decay_env(n, decay / 2.5, sr) * _off(n, held, sr, 0.06)
        parts.append((_lin(x * env, sr, 2.0) * 0.8 * (0.5 + 0.5 * vel), t0))
    return mix(parts, sr)


FORMANTS_OA = ((570.0, 840.0), (730.0, 1090.0))     # o and a, F1 F2 Hz


@instrument("growl_bass", "Dubstep growl bass: feedback FM whose index and a vowel formant ('o' to 'a') move together at the "
            "wub `rate`, then driven.",
            family="bass", span=("C1", "C3"), rate=(3.0, "Hz wub rate"), index=(3.0, "peak FM index (radians)"),
            fb=(0.6, "operator self-feedback"), drive=(2.0, "1 clean .. 4 crushed"))
def growl_bass(freq, dur, sr=DEFAULT_SR, vel=1.0, rate=3.0, index=3.0, fb=0.6, drive=2.0):
    rel = 0.08
    n = _n(dur, sr, rel)
    t = np.arange(n) / sr
    m = 0.5 - 0.5 * np.cos(2 * np.pi * rate * t)
    fc = np.full(n, float(freq))
    x = _fb_fm(fc, fc, np.ascontiguousarray(float(index) * m), float(np.clip(fb, 0, 1.5)), float(sr))
    (a1, a2), (b1, b2) = FORMANTS_OA
    vow = sum(F.svf(x, "bandpass", lo + (hi - lo) * m, sr, q=4.0) for lo, hi in ((a1, b1), (a2, b2)))
    y = np.tanh(drive * (0.5 * x + 1.5 * vow)) + 0.6 * O.sine(freq, n, sr)
    y = F.lowpass(y, 3000.0, sr, 0.707, order=2)
    return _norm(apply(y, adsr(dur, 0.004, 0.1, 0.9, rel, sr)), vel)


@instrument("neuro_bass", "Neuro bass: a reese (detuned saws) through a swept comb and a moving formant band, the slow "
            "metallic churn of neurofunk.",
            family="bass", span=("C1", "C3"), rate=(0.5, "Hz of the comb and formant movement"), comb=(0.6, "0..1 comb depth"),
            detune=(0.15, "semitones of the reese"))
def neuro_bass(freq, dur, sr=DEFAULT_SR, vel=1.0, rate=0.5, comb=0.6, detune=0.15):
    x = reese(freq, dur, sr, vel, cutoff=1800, detune=detune)
    n = x.shape[0]
    t = np.arange(n) / sr
    s = 0.5 - 0.5 * np.cos(2 * np.pi * rate * t)
    idx = np.arange(n, dtype=float)
    d = (0.6 + 1.0 * s) * sr / 1000.0
    y = x + float(np.clip(comb, 0, 1)) * np.interp(idx - d, idx, x, left=0.0)
    y = y + 1.5 * F.svf(y, "bandpass", 400.0 + 1100.0 * s, sr, q=3.0)
    y = F.lowpass(np.tanh(1.5 * y / (float(np.max(np.abs(y))) + 1e-12)), 3500.0, sr, 0.707, order=2)
    return _norm(_lin(y, sr, 2.0), vel)
