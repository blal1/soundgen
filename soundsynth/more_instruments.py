"""More instruments ported from upstream soundsynth 0.2.0 (more_instruments.py): plucked strings, brass, free reeds and 80s/90s synths. The instruments soundsynth already had keep their own voices."""
from __future__ import annotations
import numpy as np
from . import filters as F
from . import osc as O
from .acoustic import _air, _body
from .core import DEFAULT_SR, mix
from .env import adsr, apply, perc
from .instruments import _cut, _fm_cap, _harmonics, _kt, _modes, _n, _off, _roll, _spectrum, _string, _vibrato, decay_env, instrument



def _settle(n, sr, semis, T=0.06):
    """Pitch offset (semitones) that starts at `semis` and eases to 0 over T seconds (smoothstep)."""
    t = np.arange(n) / sr
    x = np.clip(t / max(T, 1e-3), 0.0, 1.0)
    return semis * (1 - x * x * (3 - 2 * x))



def _warp(y, semis):
    """Re-read a rendered note at a playback rate of 2**(semis/12) per sample (slides and bends)."""
    r = 2 ** (np.asarray(semis, dtype=np.float64) / 12.0)
    pos = np.cumsum(r) - r[0]
    pos = np.minimum(pos, y.shape[0] - 1)
    return np.interp(pos, np.arange(y.shape[0]), y)



def _wind(freq, dur, sr, vel, soft, hard, attack=0.05, release=0.1, bloom=0.06, vib=(5.5, 0.1, 0.2), bend=None,
          sustain=0.9, top=6500.0, vib_ramp=0.3):
    """Sustained harmonic voice (like acoustic._blown) with an optional per-sample `bend` in semitones."""
    n = _n(dur, sr, release)
    f = _vibrato(freq, n, sr, rate=vib[0], depth=vib[1], delay=vib[2], ramp=vib_ramp)
    if bend is not None:
        f = f * 2 ** (bend[:n] / 12.0)
    a0 = _spectrum(freq, sr, top=top, **soft)
    a1 = _spectrum(freq, sr, top=top, **hard)
    K = max(len(a0), len(a1))
    a0 = np.pad(a0, (0, K - len(a0)))
    a1 = np.pad(a1, (0, K - len(a1)))
    t = np.arange(n) / sr
    b = (0.25 + 0.75 * vel) * (1 - np.exp(-t / max(bloom, 1e-3))) * (0.8 + 0.2 * np.exp(-t / 0.6))
    w = 2 * np.pi * O.phase(f, n, sr)
    y = np.zeros(n)
    for k in range(1, K + 1):
        lo, hi = a0[k - 1], a1[k - 1]
        if max(lo, hi) > 1e-4:
            y += (lo + b * (hi - lo)) * np.sin(k * w)
    return apply(y, adsr(dur, attack, 0.15, sustain, release, sr, curve=1.5)) * (0.5 + 0.5 * vel)



def _course(freq, dur, sr, vel, cents=2.0, octave=0.0, delay=0.004, **kw):
    """A course of two strings a few cents apart (plus an optional octave string), plucked together."""
    a = _string(freq, dur, sr, vel, **kw)
    b = _string(freq * 2 ** (cents / 1200), dur, sr, vel, seed=7, **kw)
    parts = [(a, 0.0), (b * 0.8, delay)]
    if octave > 0:
        kw2 = dict(kw)
        kw2["t60"] = kw.get("t60", 2.0) * 0.7
        parts.append((_string(freq * 2, dur, sr, vel, seed=11, **kw2) * octave, delay * 0.5))
    return mix(parts, sr) / (1.8 + octave)



@instrument("bouzouki", "Bouzouki: steel courses with an octave string, bright and jangly; `tremolo` re-picks held notes (Greek, Irish folk).",
            family="plucked", span=("D3", "D6"), tremolo=(0.0, "picks per second on held notes (0 = off)"))
def bouzouki(freq, dur, sr=DEFAULT_SR, vel=1.0, tremolo=0.0):
    def one(d, v):
        return _course(freq, d, sr, v, cents=2.5, octave=0.45, t60=2.0, bright=3600, damp=0.16, pick=0.1, grit=0.25,
                       release=0.06, tail=0.8)
    if tremolo > 0 and dur * tremolo >= 1.5:
        step = 1.0 / tremolo
        y = mix([(one(step, vel * (1.0 if i % 2 == 0 else 0.8)), i * step) for i in range(int(dur * tremolo))], sr)
    else:
        y = one(dur, vel)
    return _body(F.highpass(y, 120, sr), sr, [(420, 1.5, 2.0)], 4200)



@instrument("lute", "Renaissance lute: soft gut courses plucked with the fingertips, round and intimate (medieval, tavern, fantasy towns).",
            family="plucked", span=("G2", "G5"))
def lute(freq, dur, sr=DEFAULT_SR, vel=1.0):
    y = _course(freq, dur, sr, vel, cents=1.5, t60=2.2, bright=2000, damp=0.42, pick=0.3, grit=0.12, release=0.12, tail=1.0)
    return _body(y, sr, [(200, 1.2, 3.0), (450, 1.5, 2.0)], 3000)



@instrument("lap_steel", "Lap steel / pedal steel: electric string sounded with a steel bar that glides into every note (country, Hawaiian, western).",
            family="plucked", span=("E2", "E6"), slide=(2.0, "semitones it glides up into each note (negative = from above)"),
            vibrato=(0.12, "semitones of bar vibrato"))
def lap_steel(freq, dur, sr=DEFAULT_SR, vel=1.0, slide=2.0, vibrato=0.12):
    y = _string(freq, dur, sr, vel, t60=6.0, bright=2800, damp=0.25, pick=0.2, grit=0.1, release=0.15, tail=1.2)
    n = y.shape[0]
    t = np.arange(n) / sr
    semis = _settle(n, sr, -slide, 0.065) + vibrato * np.clip((t - 0.2) / 0.3, 0, 1) * np.sin(2 * np.pi * 5.2 * t)
    y = _warp(y, semis)
    return F.lowpass(F.highpass(y, 80, sr), 2800, sr, 1.1)



@instrument("hammered_dulcimer", "Hammered dulcimer: triple courses struck with light hammers, undamped and shimmering (folk, Appalachian, Christmas, Persian santur).",
            family="plucked", span=("D3", "D6"))
def hammered_dulcimer(freq, dur, sr=DEFAULT_SR, vel=1.0):
    ring = dur + 2.0 * _kt(freq, 1.0, 0.6)       # no dampers: it rings on after the note
    kw = dict(t60=3.0, bright=3300, damp=0.2, pick=0.12, grit=0.2, release=0.6, tail=2.0)
    a = _string(freq, ring, sr, vel, **kw)
    b = _string(freq * 2 ** (1.5 / 1200), ring, sr, vel, seed=5, **kw)
    c = _string(freq * 2 ** (-1.5 / 1200), ring, sr, vel, seed=9, **kw)
    y = mix([(a, 0.0), (b * 0.8, 0.001), (c * 0.7, 0.002)], sr) / 2.2
    n = y.shape[0]
    tick = F.bandpass(O.white(n, seed=92), _cut(freq, 3, 900, 2600), sr, 1.2) * decay_env(n, 0.003, sr) * 0.15 * vel
    return _body(y + tick, sr, [(300, 1.3, 2.0)], 4200)



@instrument("flugelhorn", "Flugelhorn: conical cousin of the trumpet, dark, round and velvety (jazz ballads, mellow fanfares, sunsets).",
            family="brass", span=("E3", "Bb5"))
def flugelhorn(freq, dur, sr=DEFAULT_SR, vel=1.0):
    body = [(900, 300, 1.0), (1800, 500, 0.3)]
    return _wind(freq, dur, sr, vel, dict(tilt=2.5, formants=body, corner=1200.0, slope=3.0),
                 dict(tilt=1.5, formants=body, corner=2000.0, slope=3.0),
                 attack=0.05, release=0.12, bloom=0.08, vib=(5.2, 0.08, 0.3), top=5000.0) * 0.6



@instrument("melodica", "Melodica: keyboard-blown free reed, reedy and a little wheezy (dub, indie, schoolroom, quirky themes).",
            family="wind", span=("F3", "C6"), breath=(0.15, "air noise 0..1"))
def melodica(freq, dur, sr=DEFAULT_SR, vel=1.0, breath=0.15):
    body = [(1200, 400, 1.0), (2300, 500, 0.4)]
    y = _wind(freq, dur, sr, vel, dict(tilt=1.2, formants=body, corner=1800.0, slope=3.0, even=0.8),
              dict(tilt=0.9, formants=body, corner=2500.0, slope=3.0, even=0.8),
              attack=0.025, release=0.06, bloom=0.04, vib=(5.0, 0.0, 0.5), sustain=0.95)
    n = y.shape[0]
    air = _air(n, sr, 1500, 0.8, 102) * breath * 0.08 * np.minimum(1.0, np.abs(y) * 3 + 0.2)
    return (y + air) * 0.55



@instrument("kazoo", "Kazoo: hummed voice buzzing a paper membrane, nasal and silly (comedy, cartoons, party games).",
            family="wind", span=("C4", "C6"))
def kazoo(freq, dur, sr=DEFAULT_SR, vel=1.0):
    rel = 0.06
    n = _n(dur, sr, rel)
    f = _vibrato(freq, n, sr, rate=5.5, depth=0.2, delay=0.15, ramp=0.25) * 2 ** (_settle(n, sr, -0.6, 0.05) / 12)
    amps = _spectrum(freq, sr, tilt=0.9, formants=[(1100, 300, 2.0), (2300, 400, 0.7)], corner=2000.0, slope=3.5, top=5000.0)
    x = _harmonics(f, n, sr, amps)
    t = np.arange(n) / sr
    rasp = 1 + 0.15 * F.lowpass(O.white(n, seed=103), 60, sr) * 6
    x = x * rasp * (1 + 0.04 * np.sin(2 * np.pi * 23 * t))
    return apply(x, adsr(dur, 0.03, 0.05, 0.95, rel, sr)) * 0.55 * (0.6 + 0.4 * vel)



@instrument("steel_tongue", "Steel tongue drum: hand-struck tongues cut in a steel tank, soft round ring with a felt thump (meditation, calm puzzles, cozy).",
            family="mallet", span=("C4", "C6"), decay=(2.5, "seconds"))
def steel_tongue(freq, dur, sr=DEFAULT_SR, vel=1.0, decay=2.5):
    ring = max(dur, decay * _kt(freq, 1.0, 0.7))
    n = _n(ring, sr)
    x = _modes(freq, n, sr, [(1.0, 1.0, ring / 2.5), (2.0, 0.08, ring / 6), (2.92, 0.12 * vel, ring / 9), (5.4, 0.03 * vel, 0.06)],
               corner=2400.0, beat=0.4)
    thump = F.lowpass(O.white(n, seed=104), 400, sr) * decay_env(n, 0.008, sr) * 0.35 * vel
    return (x + thump) * perc(ring, 0.004, sr, curve=1.0) * 0.75 * (0.6 + 0.4 * vel)



@instrument("fm_epiano", "FM electric piano (DX7 'E.Piano 1'): glassy tine ding over a soft round body, lightly chorused (80s ballads, city pop, R&B).",
            family="keys", span=("C2", "C6"), tine=(0.5, "0..1 level of the glassy attack"), decay=(1.6, "seconds"))
def fm_epiano(freq, dur, sr=DEFAULT_SR, vel=1.0, tine=0.5, decay=1.6):
    ring = min(decay * _kt(freq, 1.0, 0.6), dur + 1.0)
    n = _n(ring, sr)
    cap = _fm_cap(freq, 1.0, 2600.0)
    idx = min(0.9 * vel, cap) * decay_env(n, 0.5, sr) + min(0.08, cap)
    body = O.fm(freq, n, sr, ratio=1.0, index=idx)
    body = 0.6 * body + 0.4 * O.fm(freq * 2 ** (2.5 / 1200), n, sr, ratio=1.0, index=idx, phase0=0.3)
    h = max(2, int(round(min(freq * 14, 2400.0) / freq)))
    ding = O.sine(freq * h, n, sr) * decay_env(n, 0.06, sr) * float(_roll(freq * h, 2200.0)) * 0.35 * tine * vel
    env = decay_env(n, ring / 3, sr) * _off(n, dur, sr, 0.1) * perc(ring, 0.002, sr, curve=0.5)
    return (body + ding) * env * (0.4 + 0.6 * vel)



@instrument("moog_bass", "Moog-style bass: saws through a 24 dB ladder filter with a snappy contour and a little drive (funk, synth-pop, prog, 80s).",
            family="bass", span=("C1", "C4"), cutoff=(500, "Hz at rest"), env=(1400, "Hz the contour opens by"),
            res=(0.4, "0..1 resonance"), decay=(0.18, "s contour decay"))
def moog_bass(freq, dur, sr=DEFAULT_SR, vel=1.0, cutoff=500, env=1400, res=0.4, decay=0.18):
    rel = 0.08
    n = _n(dur, sr, rel)
    x = O.saw(freq, n, sr) + 0.7 * O.saw(freq * 2 ** (4 / 1200), n, sr, phase0=0.4) + 0.6 * O.square(freq / 2, n, sr)
    fc = np.minimum(cutoff + env * (0.4 + 0.6 * vel) * decay_env(n, decay, sr), 3000.0)
    x = F.biquad(x / 2.3, "lowpass", fc, sr, q=0.6 + 2.0 * float(np.clip(res, 0, 1)), order=2)
    x = np.tanh(1.6 * x) / 0.92
    return apply(x, adsr(dur, 0.004, 0.25, 0.7, rel, sr)) * 0.55 * (0.5 + 0.5 * vel)



def _pwm_saw(f, n, sr, rate, phase0=0.0):
    """PWM-like saw pair (two saws with a moving phase offset), as in instruments.pwm."""
    ph = 0.5 + 0.35 * np.sin(2 * np.pi * rate * np.arange(n) / sr + phase0)
    t = O.phase(f, n, sr) % 1.0
    fa = np.asarray(f) if not np.isscalar(f) else np.full(n, float(f))
    dt = np.maximum(fa / sr, 1e-9)
    t2 = (t + ph) % 1.0
    return (2 * t - 1 - O._polyblep(t, dt)) - (2 * t2 - 1 - O._polyblep(t2, dt))



@instrument("hoover", "Rave hoover (Alpha Juno 'What the'): detuned PWM saws with a pitch dip on every note (rave, hardcore, gabber, techno stabs).",
            family="synth", span=("C2", "C5"), dip=(3.0, "semitones the pitch dips at the onset"), cutoff=(2600, "Hz"))
def hoover(freq, dur, sr=DEFAULT_SR, vel=1.0, dip=3.0, cutoff=2600):
    rel = 0.25
    n = _n(dur, sr, rel)
    t = np.arange(n) / sr
    k = t / 0.012
    semis = -dip * k * np.exp(1 - k)
    f = freq * 2 ** (semis / 12)
    x = np.zeros(n)
    for i, c in enumerate((-9.0, 0.0, 9.0)):
        x += _pwm_saw(f * 2 ** (c / 1200), n, sr, rate=1.3 + 0.4 * i, phase0=i * 2.1)
    x += 0.8 * O.saw(f / 2, n, sr)
    x = F.lowpass(x / 3.5, max(cutoff * (0.6 + 0.4 * vel), min(freq * 2, 3800.0)), sr, 0.8, order=2)
    return apply(np.tanh(1.3 * x), adsr(dur, 0.006, 0.3, 0.8, rel, sr)) * 0.5 * (0.5 + 0.5 * vel)



@instrument("sync_lead", "Hard-sync lead: a saw slaved to the note whose inner pitch sweeps down, a vocal 'yow' (synth-pop, electro, 80s game themes).",
            family="synth", span=("C3", "C6"), sync=(2.6, "peak slave/master ratio (1 = plain saw .. 4 = screaming)"),
            sweep=(0.25, "s the sync sweep takes to settle"), cutoff=(3000, "Hz"))
def sync_lead(freq, dur, sr=DEFAULT_SR, vel=1.0, sync=2.6, sweep=0.25, cutoff=3000):
    rel = 0.15
    n = _n(dur, sr, rel)
    os_ = 4                                                  # oversample: sync resets alias otherwise
    m = n * os_
    srh = sr * os_
    t = np.arange(m) / srh
    ratio = 1.0 + (max(sync, 1.0) - 1.0) * (0.35 + 0.65 * np.exp(-t / max(sweep, 0.01)))
    master = np.cumsum(np.full(m, freq / srh))
    slave = (master % 1.0) * ratio % 1.0
    x = 2 * slave - 1
    x = F.lowpass(x, min(cutoff, 0.45 * sr), srh, 0.707, order=2)[::os_][:n]
    x = F.lowpass(x - x.mean(), max(cutoff * (0.6 + 0.4 * vel), min(freq * 2, 4000.0)), sr, 0.8)
    return apply(x, adsr(dur, 0.005, 0.2, 0.8, rel, sr)) * 0.45 * (0.5 + 0.5 * vel)



VOWELS = {"a": (730, 1090, 2440), "e": (530, 1840, 2480), "i": (300, 2200, 2900), "o": (570, 840, 2410), "u": (320, 870, 2240)}



@instrument("talkbox", "Talkbox lead: a synth played through a mouth; `vowel` is a vowel or a sequence the note glides through ('ou', 'wa' = 'ua', 'aiu') (funk, G-funk, robot vocals).",
            family="synth", span=("C3", "C6"), vowel=("a", "a|e|i|o|u or a sequence like 'uai' spread over the note"))
def talkbox(freq, dur, sr=DEFAULT_SR, vel=1.0, vowel="a"):
    rel = 0.1
    n = _n(dur, sr, rel)
    seq = [VOWELS[c] for c in str(vowel).lower() if c in VOWELS] or [VOWELS["a"]]
    f = _vibrato(freq, n, sr, rate=5.5, depth=0.08, delay=0.2, ramp=0.3)
    src = O.saw(f, n, sr) * 0.7 + O.pulse(f, n, sr, width=0.3) * 0.3
    t = np.arange(n) / sr
    pos = np.clip(t / max(dur, 0.05), 0, 1) * (len(seq) - 1)
    y = np.zeros(n)
    for k, (g, q) in enumerate(((1.0, 5.0), (0.7, 7.0), (0.25, 9.0))):
        fk = np.interp(pos, np.arange(len(seq)), [v[k] for v in seq])
        y += g * F.biquad(src, "bandpass", np.maximum(fk, freq * 0.9), sr, q=q)
    y = F.lowpass(y + 0.08 * F.lowpass(src, 400, sr), 3400, sr, 0.7)
    return apply(y, adsr(dur, 0.01, 0.1, 0.9, rel, sr)) * 0.9 * (0.5 + 0.5 * vel)



@instrument("house_organ", "90s house organ (Korg M1 'Organ 2'): percussive drawbar stab with a key click (house, garage, eurodance stabs).",
            family="keys", span=("C3", "C6"), perc=(0.6, "0..1 percussive decay of the upper drawbars"))
def house_organ(freq, dur, sr=DEFAULT_SR, vel=1.0, perc=0.6):
    rel = 0.06
    n = _n(dur, sr, rel)
    x = np.zeros(n)
    for h, g in ((1, 1.0), (2, 0.8), (3, 0.55), (4, 0.35), (6, 0.15)):
        fh = freq * h
        while fh > 4200.0 and fh > freq * 1.01:
            fh /= 2
        e = 1.0 if h == 1 else (1 - perc) + perc * decay_env(n, 0.18, sr)
        x += g * float(_roll(fh, 2800.0) / _roll(freq, 2800.0)) * O.sine(fh, n, sr) * e
    click = F.bandpass(O.white(n, seed=105), 2000, sr, 1.0) * decay_env(n, 0.003, sr) * 0.15 * vel
    x = (x / 2.2 + click) * (1 - perc * 0.35 * (1 - decay_env(n, 0.25, sr)))
    return apply(x, adsr(dur, 0.003, 0.0, 1.0, rel, sr)) * 0.7 * (0.6 + 0.4 * vel)
