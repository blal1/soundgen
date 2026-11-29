"""Nature, animal and sci-fi sound effects ported from upstream soundsynth 0.2.0 (nature.py)."""
from __future__ import annotations
import numpy as np
from scipy.signal import fftconvolve
from . import filters as F
from . import osc as O
from .core import DEFAULT_SR, samples
from .notes import to_hz
from .sfx import _round, sfx



def _dec(n, tau, sr):
    return np.exp(-np.arange(n) / (max(tau, 1e-5) * sr))



def _rng(seed, salt):
    return np.random.default_rng(int(seed) * 7919 + salt)



def _place(buf, x, at, sr):
    s = int(round(at * sr))
    if s < 0:
        x, s = x[-s:], 0
    e = min(buf.shape[0], s + x.shape[0])
    if e > s:
        buf[s:e] += x[:e - s]



def _fit(y, level=0.8, sr=DEFAULT_SR, fade=0.004):
    """Peak-normalise and fade the very ends so nothing starts or stops on a step."""
    y = np.asarray(y, dtype=np.float64)
    a = min(samples(0.0005, sr), y.shape[0] // 2)
    r = min(samples(fade, sr), y.shape[0] // 2)
    if a > 1:
        y[:a] *= np.linspace(0, 1, a)
    if r > 1:
        y[-r:] *= np.linspace(1, 0, r)
    return y / (np.max(np.abs(y)) + 1e-9) * level



def _curve(points, n):
    """Breakpoints over normalised time 0..1 -> per-sample array."""
    xs, ys = zip(*points)
    return np.interp(np.linspace(0, 1, n), xs, ys)



def _wander(n, sr, rate, rng):
    """Smooth random motion in -1..1, changing about `rate` times a second."""
    k = max(4, int(n / sr * rate) + 3)
    pts = rng.uniform(-1, 1, k)
    x = np.interp(np.linspace(0, k - 1, n), np.arange(k), pts)
    w = max(1, int(sr / max(rate, 0.1) / 2))
    x = fftconvolve(np.pad(x, w, mode="edge"), np.hanning(2 * w + 1) / np.sum(np.hanning(2 * w + 1)), mode="same")[w:-w]
    return x / (np.max(np.abs(x)) + 1e-9)



def _bp(x, f, sr, bw):
    """Bandpass at f (scalar or per-sample track) with about `bw` Hz bandwidth, 0 dB at the peak."""
    fm = float(np.mean(f))
    return F.biquad(x, "bandpass", f, sr, q=max(0.3, fm / bw))



def _tract(src, formants, sr):
    """Sum of formant bandpasses: [(freq or track, bandwidth, gain), ...]."""
    return sum(g * _bp(src, f, sr, bw) for f, bw, g in formants)



def _voice(f0, n, sr, rough=0.0, seed=0, bright=3500.0, width=None):
    """Harmonic source for animal voices: saw (or pulse) with jitter and shimmer, softened above `bright`."""
    rng = _rng(seed, 11)
    f = O._freq_array(f0, n)
    if rough:
        jit = F.lowpass(rng.standard_normal(n), 35, sr)
        f = f * (1 + 0.045 * rough * jit / (np.std(jit) + 1e-9))
    x = O.saw(f, n, sr) if width is None else O.pulse(f, n, sr, width=width) - (2 * width - 1)
    if rough:
        sh = F.lowpass(rng.standard_normal(n), 70, sr)
        x = x * (1 + 0.35 * rough * sh / (np.std(sh) + 1e-9))
    return F.lowpass(x, bright, sr)



def _bubble(f0, sr, tau, rise=1.0, amp=1.0):
    """One bubble (Minnaert resonance): a sine whose pitch climbs as it decays."""
    n = samples(tau * 7, sr)
    t = np.arange(n) / sr
    f = f0 * (1 + rise * t / (tau * 3))
    return np.sin(2 * np.pi * np.cumsum(f) / sr) * np.exp(-t / tau) * amp



def _scatter(n, sr, rate_per_s, rng, kernel, power=2.0):
    """Poisson-scattered copies of `kernel` (random sign, amplitude^power): rain, crackle, clicks."""
    k = rng.poisson(rate_per_s * n / sr)
    imp = np.zeros(n)
    if k:
        np.add.at(imp, rng.integers(0, n, k), rng.random(k) ** power * rng.choice([-1.0, 1.0], k))
    return fftconvolve(imp, kernel)[:n]



def _arch(n, sr, attack, release):
    env = np.ones(n)
    a, r = min(n, samples(attack, sr)), min(n, samples(release, sr))
    if a > 1:
        env[:a] = np.sin(np.linspace(0, np.pi / 2, a)) ** 2
    if r > 1:
        env[-r:] *= np.cos(np.linspace(0, np.pi / 2, r)) ** 2
    return env



@sfx("water_drip", "One drop falling into still water (cave, leaky pipe): a tiny tick and a rising 'plink'.",
     pitch=(1.0, "0.5 big drop / deep water .. 2 tiny drop"), seed=(0, "variation"))
def water_drip(sr=DEFAULT_SR, pitch=1.0, seed=0):
    rng = _rng(seed, 2)
    f0 = rng.uniform(650, 900) * float(pitch)
    n = samples(0.3, sr)
    y = np.zeros(n)
    _place(y, _bubble(f0, sr, rng.uniform(0.012, 0.018), rise=1.4), 0.002, sr)
    tick = F.lowpass(O.white(samples(0.004, sr), seed=int(seed) + 7), 2500, sr) * _dec(samples(0.004, sr), 0.0006, sr) * 0.3
    _place(y, tick, 0.0, sr)
    return _fit(F.lowpass(y, 5000, sr), 0.8, sr)



@sfx("waves", "Ocean surf on a beach: swell building, the break, then the hissing wash running back (loopable).",
     dur=(8.0, "s"), size=(0.5, "0 lapping lake .. 1 heavy surf"), period=(7.0, "seconds between waves"), seed=(0, "variation"))
def waves(sr=DEFAULT_SR, dur=8.0, size=0.5, period=7.0, seed=0):
    S = float(np.clip(size, 0, 1))
    n = samples(dur, sr)
    t = np.arange(n) / sr
    rng = _rng(seed, 5)
    amp = np.full(n, 0.06)
    cut = np.full(n, 350.0)
    fizz = np.zeros(n)
    t0 = -0.35 * period
    while t0 < dur:
        L = period * rng.uniform(0.85, 1.15)
        u = t - t0
        crash = 0.45 * L
        rise = np.clip(u / crash, 0, 1) ** 2 * (u < crash)
        wash = np.exp(-np.maximum(u - crash, 0) / (0.22 * L)) * (u >= crash) * (u < L * 1.6)
        hit = (0.6 + 0.4 * S) * rng.uniform(0.85, 1.0)
        a = 0.45 * rise + hit * wash
        amp = np.maximum(amp, a)
        cut = np.maximum(cut, 350 + 900 * rise + (900 + 2600 * S) * wash)
        fizz = np.maximum(fizz, np.exp(-np.maximum(u - crash - 0.2, 0) / (0.3 * L)) * (u >= crash + 0.05) * (u < L * 1.6) * hit)
        t0 += L
    body = F.biquad(O.pink(n, seed=int(seed) + 50), "lowpass", cut, sr, q=0.6, order=2) * amp
    hiss = F.lowpass(F.highpass(O.white(n, seed=int(seed) + 51), 2200, sr), 5500, sr)
    hiss *= fizz * (0.6 + 0.4 * np.abs(_wander(n, sr, 25, rng))) * 0.18
    rumble = F.lowpass(O.brown(n, seed=int(seed) + 52, sr=sr), 160, sr) * (0.3 + 0.5 * S) * (0.4 + amp)
    return _fit(body + hiss + rumble, 0.8, sr)



@sfx("wind_howl", "Howling wind: gusts whistling through gaps (narrow moving resonances) over a broad rush (loopable).",
     dur=(4.0, "s"), gust=(0.5, "0 steady breeze .. 1 storm"), seed=(0, "variation"))
def wind_howl(sr=DEFAULT_SR, dur=4.0, gust=0.5, seed=0):
    G = float(np.clip(gust, 0, 1))
    n = samples(dur, sr)
    rng = _rng(seed, 7)
    g = 0.5 + 0.5 * _wander(n, sr, 0.5 + 0.8 * G, rng)
    src = O.pink(n, seed=int(seed) + 70)
    fc = 330 + 650 * g
    howl = F.biquad(src, "bandpass", fc, sr, q=14) * 2.2 + F.biquad(src, "bandpass", fc * 1.52, sr, q=18) * 1.2
    rush = F.biquad(src, "lowpass", 300 + 1500 * g, sr, q=0.6, order=2)
    y = howl * (0.25 + G) * g ** 1.5 + rush * (0.35 + 0.4 * g)
    y *= _arch(n, sr, 0.4, 0.4) if dur > 1.0 else 1.0
    return _fit(F.lowpass(y, 4000, sr), 0.8, sr)



@sfx("crickets", "Night crickets: several chirping at their own rate and pitch, the far ones softer (loopable).",
     dur=(4.0, "s"), count=(4, "crickets"), freq=(2900, "Hz of the nearest (real ones 2.5-5 kHz; kept low so it never stings)"),
     seed=(0, "variation"))
def crickets(sr=DEFAULT_SR, dur=4.0, count=4, freq=2900, seed=0):
    n = samples(dur, sr)
    t = np.arange(n) / sr
    rng = _rng(seed, 8)
    y = np.zeros(n)
    f_near = to_hz(freq)
    for i in range(max(1, int(count))):
        f = f_near * rng.uniform(0.92, 1.08)
        period = rng.uniform(0.45, 0.85)
        pulses = int(rng.integers(3, 5))
        plen, pgap = rng.uniform(0.014, 0.02), rng.uniform(0.028, 0.036)
        gate = np.zeros(n)
        start = rng.uniform(0, period)
        while start < dur:
            for p in range(pulses):
                s = int((start + p * pgap) * sr)
                m = samples(plen, sr)
                if s + m <= n:
                    gate[s:s + m] += np.sin(np.linspace(0, np.pi, m)) ** 2
            start += period * rng.uniform(0.97, 1.03)
        tone = np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) + 0.08 * np.sin(4 * np.pi * f * t)
        amp = 1.0 if i == 0 else rng.uniform(0.25, 0.55)
        y += tone * gate * amp
    y = F.lowpass(y, 4200, sr)
    return _fit(y, 0.6, sr)



def _whistle(f_pts, d, sr, amp=1.0, h2=0.05, seed=0):
    n = samples(d, sr)
    f = _curve(f_pts, n)
    ph = 2 * np.pi * np.cumsum(f) / sr
    env = np.sin(np.linspace(0, np.pi, n)) ** 0.8
    return (np.sin(ph) + h2 * np.sin(2 * ph)) * env * amp



@sfx("birds", "Songbirds: 'song' (varied whistled phrases), 'chirp' (sparrow chips), 'trill' (rapid repeated notes), 'coo' (dove).",
     dur=(4.0, "s"), species=("song", "song|chirp|trill|coo"), seed=(0, "variation"))
def birds(sr=DEFAULT_SR, dur=4.0, species="song", seed=0):
    rng = _rng(seed, 9)
    n = samples(dur, sr)
    y = np.zeros(n)
    sp = str(species).lower()
    if sp == "coo":
        t0 = rng.uniform(0.1, 0.3)
        while t0 < dur - 0.6:
            base = rng.uniform(430, 520)
            for k, (d, rel, g) in enumerate(((0.32, 1.0, 0.6), (0.55, 1.08, 1.0), (0.3, 1.0, 0.7), (0.3, 0.97, 0.6), (0.35, 0.95, 0.55))):
                f = base * rel
                note = _whistle([(0, f * 0.94), (0.25, f), (0.8, f * 0.99), (1, f * 0.9)], d, sr, g, h2=0.18)
                breath = F.bandpass(O.white(note.shape[0], seed=int(seed) + k), f * 2, sr, 3) * np.abs(note) * 0.25
                _place(y, note + breath, t0, sr)
                t0 += d + (0.18 if k == 1 else 0.07)
            t0 += rng.uniform(1.0, 2.0)
        return _fit(F.lowpass(y, 2500, sr), 0.8, sr)
    t0 = rng.uniform(0.05, 0.3)
    while t0 < dur - 0.2:
        if sp == "chirp":
            for _ in range(int(rng.integers(1, 4))):
                d = rng.uniform(0.03, 0.06)
                hi = rng.uniform(2800, 3300)
                _place(y, _whistle([(0, hi), (0.3, hi * 0.95), (1, hi * 0.62)], d, sr, rng.uniform(0.6, 1.0), 0.1), t0, sr)
                t0 += d + rng.uniform(0.04, 0.09)
            t0 += rng.uniform(0.25, 0.9)
        elif sp == "trill":
            f = rng.uniform(2300, 2900)
            rate = rng.uniform(16, 24)
            for k in range(int(rng.uniform(0.7, 1.4) * rate)):
                _place(y, _whistle([(0, f * 1.12), (1, f * 0.9)], 0.6 / rate, sr, 0.7 + 0.3 * np.sin(k / 3)), t0, sr)
                t0 += 1.0 / rate
            t0 += rng.uniform(0.8, 1.6)
        else:
            for _ in range(int(rng.integers(3, 8))):
                d = rng.uniform(0.05, 0.14)
                a, b = rng.uniform(1700, 3200), rng.uniform(1700, 3200)
                shape = rng.integers(0, 3)
                pts = [(0, a), (1, b)] if shape == 0 else [(0, a), (0.5, max(a, b) * 1.12), (1, b)] if shape == 1 else \
                      [(0, a), (0.3, b), (0.6, a), (1, b)]
                _place(y, _whistle(pts, d, sr, rng.uniform(0.5, 1.0)), t0, sr)
                t0 += d + rng.uniform(0.015, 0.06)
            t0 += rng.uniform(0.6, 1.5)
    return _fit(F.lowpass(y, 4200, sr), 0.7, sr)



@sfx("owl", "Owl hoots: 'horned' (deep hoo, hoo-hoo, hooo) or 'tawny' (the wavering hoo-hoooo).",
     kind=("horned", "horned|tawny"), seed=(0, "variation"))
def owl(sr=DEFAULT_SR, kind="horned", seed=0):
    rng = _rng(seed, 12)
    y = np.zeros(samples(2.6, sr))
    if str(kind).lower() == "tawny":
        f = rng.uniform(560, 640)
        d1, d2 = 0.35, 1.3
        n2 = samples(d2, sr)
        u = np.linspace(0, 1, n2)
        f2 = f * (1 + 0.1 * np.clip(u * 6, 0, 1)) * (1 + 0.025 * np.sin(2 * np.pi * 9 * u * d2) * np.clip((u - 0.3) * 3, 0, 1)) * (1 - 0.06 * u ** 3)
        notes = [(_curve([(0, f * 0.93), (0.3, f), (1, f * 0.95)], samples(d1, sr)), 0.05), (f2, 0.05 + d1 + 0.9)]
    else:
        f = rng.uniform(300, 350)
        notes, t0 = [], 0.05
        for d, g in ((0.28, 0.35), (0.13, 0.25), (0.13, 0.4), (0.55, 0.45), (0.3, 0.3)):
            notes.append((_curve([(0, f * 0.95), (0.2, f), (0.8, f * 0.99), (1, f * 0.9)], samples(d, sr)), t0))
            t0 += d + g
    for ftrack, at in notes:
        m = ftrack.shape[0]
        ph = 2 * np.pi * np.cumsum(ftrack) / sr
        tone = np.sin(ph) + 0.12 * np.sin(2 * ph) + 0.04 * np.sin(3 * ph)
        air = F.bandpass(O.white(m, seed=int(seed) + m), float(np.mean(ftrack)) * 2, sr, 2.0) * 0.12
        _place(y, (tone + air) * _arch(m, sr, 0.04, 0.09), at, sr)
    return _fit(F.lowpass(y, 1800, sr), 0.85, sr)



@sfx("insect", "Buzzing insect wandering around the listener: 'bee', 'fly' or 'mosquito' (wingbeat buzz with distance and Doppler).",
     dur=(3.0, "s"), kind=("bee", "bee|fly|mosquito"), seed=(0, "variation"))
def insect(sr=DEFAULT_SR, dur=3.0, kind="bee", seed=0):
    rng = _rng(seed, 13)
    n = samples(dur, sr)
    k = str(kind).lower()
    fb, res, cut = {"bee": (225, (480, 1100), 2600), "fly": (185, (650, 1500), 3000),
                    "mosquito": (540, (1100, 2200), 3600)}.get(k, (225, (480, 1100), 2600))
    d = 0.75 + 0.6 * _wander(n, sr, 0.9, rng)                    # distance in metres, 0.15 .. 1.35
    v = np.gradient(d) * sr
    f = fb * (1 + 0.04 * _wander(n, sr, 3, rng)) / (1 + v / 343.0 * 8)    # Doppler, exaggerated to read at walking pace
    x = _voice(f, n, sr, rough=0.2, seed=int(seed) + 13, bright=cut, width=0.3)
    x = x * 0.5 + _tract(x, [(res[0], 300, 1.0), (res[1], 500, 0.6)], sr)
    x = F.biquad(x, "lowpass", 900 + cut * (0.3 / d.clip(0.3)), sr, q=0.7)
    y = x / d ** 1.3
    return _fit(y * _arch(n, sr, 0.15, 0.15), 0.8, sr)



@sfx("caw", "Crow / raven caw: hoarse, nasal 'kaah' calls.", caws=(3, "how many"), seed=(0, "variation"))
def caw(sr=DEFAULT_SR, caws=3, seed=0):
    rng = _rng(seed, 17)
    parts, t0 = [], 0.0
    for c in range(max(1, int(caws))):
        d = rng.uniform(0.24, 0.32)
        n = samples(d, sr)
        f0 = _curve([(0, 480), (0.2, 560), (1, 420)], n) * rng.uniform(0.92, 1.08)
        src = _voice(f0, n, sr, rough=1.0, seed=int(seed) + 17 + c, bright=4500)
        src *= 1 + 0.6 * np.sin(np.pi * np.cumsum(f0) / sr)            # subharmonic: the rasp
        src += F.lowpass(O.white(n, seed=int(seed) + 170 + c), 4000, sr) * 0.5
        y = _tract(src, [(1100, 250, 1.0), (1700, 300, 0.8), (2600, 400, 0.3)], sr)
        env = _arch(n, sr, 0.015, 0.08) * (1 - 0.35 * np.linspace(0, 1, n))
        parts.append((np.tanh(2.0 * y * env / (np.max(np.abs(y)) + 1e-9)), t0))
        t0 += d + rng.uniform(0.12, 0.25)
    out = np.zeros(samples(t0 + 0.05, sr))
    for x, at in parts:
        _place(out, x, at, sr)
    return _fit(F.lowpass(out, 4200, sr), 0.85, sr)



@sfx("quack", "Duck quack: buzzy nasal 'kwaak' calls.", quacks=(2, "how many"), seed=(0, "variation"))
def quack(sr=DEFAULT_SR, quacks=2, seed=0):
    rng = _rng(seed, 18)
    parts, t0 = [], 0.0
    for q in range(max(1, int(quacks))):
        d = rng.uniform(0.17, 0.22)
        n = samples(d, sr)
        f0 = _curve([(0, 250), (0.3, 270), (1, 215)], n) * rng.uniform(0.94, 1.06)
        src = _voice(f0, n, sr, rough=0.5, seed=int(seed) + 18 + q, bright=4000, width=0.18)
        F1 = _curve([(0, 600), (0.25, 950), (1, 800)], n)
        F2 = _curve([(0, 1000), (0.25, 1600), (1, 1450)], n)
        y = _tract(src, [(F1, 160, 1.0), (F2, 200, 0.9), (2500, 300, 0.3)], sr)
        y = F.notch(y, 1250, sr, 3.0)                                      # the nasal dip
        parts.append((y * _arch(n, sr, 0.008, 0.05), t0))
        t0 += d + rng.uniform(0.08, 0.16)
    out = np.zeros(samples(t0 + 0.05, sr))
    for x, at in parts:
        _place(out, x, at, sr)
    return _fit(F.lowpass(out, 4000, sr), 0.85, sr)



@sfx("airplane", "Aircraft fly-over: 'prop' (piston buzz) or 'jet' (roar + whine), approaching, passing overhead with Doppler, receding.",
     dur=(6.0, "s"), kind=("prop", "prop|jet"), seed=(0, "variation"))
def airplane(sr=DEFAULT_SR, dur=6.0, kind="prop", seed=0):
    rng = _rng(seed, 23)
    n = samples(dur, sr)
    t = np.arange(n) / sr
    jet = str(kind).lower() == "jet"
    h, v = (120.0, 140.0) if jet else (70.0, 60.0)
    x = v * (t - dur * 0.5)
    d = np.sqrt(h * h + x * x)
    vr = v * x / d                                            # receding speed
    dop = 1.0 / (1.0 + vr / 343.0)
    near = h / d
    if jet:
        roar = F.biquad(O.pink(n, seed=int(seed) + 230), "lowpass", 400 + 3600 * near ** 1.5, sr, q=0.6, order=2)
        rumble = F.lowpass(O.brown(n, seed=int(seed) + 231, sr=sr), 200, sr) * 0.8
        whine = np.sin(2 * np.pi * np.cumsum(2100 * dop) / sr) * 0.04 * near ** 2
        y = (roar + rumble + whine) * near ** 1.2
    else:
        f = 92 * dop * (1 + 0.004 * _wander(n, sr, 2, rng))
        eng = _voice(f, n, sr, rough=0.15, seed=int(seed) + 232, bright=2500, width=0.22)
        eng = F.biquad(eng, "lowpass", 600 + 2400 * near ** 1.5, sr, q=0.7)
        wash = F.biquad(O.pink(n, seed=int(seed) + 233), "lowpass", 300 + 1500 * near, sr, q=0.6) * 0.5
        y = (eng + wash) * near ** 1.2
    return _fit(y * _arch(n, sr, 0.3, 0.3), 0.85, sr)



@sfx("charge", "Energy charge-up: a whine climbing in pitch with faster and faster pulsing and growing electric crackle.",
     dur=(1.5, "s"), seed=(0, "variation"))
def charge(sr=DEFAULT_SR, dur=1.5, seed=0):
    rng = _rng(seed, 26)
    n = samples(dur, sr)
    u = np.linspace(0, 1, n)
    f = 170 * 8 ** (u ** 1.4)
    ph = 2 * np.pi * np.cumsum(f) / sr
    tone = np.sin(ph) + 0.25 * O.triangle(f, n, sr)
    trem = 1 - 0.4 * (0.5 + 0.5 * np.sin(2 * np.pi * np.cumsum(5 + 40 * u ** 2) / sr))
    m = samples(0.004, sr)
    kern = F.bandpass(O.white(m, seed=int(seed) + 260), 2200, sr, 1.0) * _dec(m, 0.0007, sr)
    crackle = _scatter(n, sr, 60, rng, kern, 2.0) * u ** 2 * 1.5
    y = (tone * trem * (0.25 + 0.75 * u ** 0.8) + crackle)
    y *= _arch(n, sr, 0.05, 0.03)
    return _fit(F.lowpass(y, 4000, sr), 0.8, sr)



@sfx("forcefield", "Force field / energy barrier hum: mains buzz, slowly beating tones, a shimmering band and stray sparks (loopable).",
     dur=(3.0, "s"), seed=(0, "variation"))
def forcefield(sr=DEFAULT_SR, dur=3.0, seed=0):
    rng = _rng(seed, 27)
    n = samples(dur, sr)
    t = np.arange(n) / sr
    hum = F.lowpass(O.saw(60, n, sr), 420, sr, 1.5) * 0.45
    beat = (np.sin(2 * np.pi * 220 * t) + np.sin(2 * np.pi * 221.4 * t) + 0.5 * np.sin(2 * np.pi * 330.9 * t)) * 0.15
    shimmer = F.bandpass(O.white(n, seed=int(seed) + 270), 1300, sr, 5.0) * (0.6 + 0.4 * np.sin(2 * np.pi * 7 * t)) * 0.35
    m = samples(0.01, sr)
    kern = F.bandpass(O.white(m, seed=int(seed) + 271), 2400, sr, 1.0) * _dec(m, 0.001, sr)
    sparks = _scatter(n, sr, 5, rng, kern, 3.0) * 1.2
    return _fit(F.lowpass(hum + beat + shimmer + sparks, 3500, sr), 0.8, sr)



@sfx("ufo", "Flying saucer hover: the classic warbling sci-fi tone over a low hum.", dur=(3.0, "s"), freq=(480, "Hz"),
     warble=(7.0, "Hz"), seed=(0, "variation"))
def ufo(sr=DEFAULT_SR, dur=3.0, freq=480, warble=7.0, seed=0):
    rng = _rng(seed, 28)
    n = samples(dur, sr)
    t = np.arange(n) / sr
    f = to_hz(freq) * (1 + 0.1 * np.sin(2 * np.pi * float(warble) * t)) * (1 + 0.04 * _wander(n, sr, 0.5, rng))
    ph = 2 * np.pi * np.cumsum(f) / sr
    y = np.sin(ph) + 0.25 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)
    y = y * (0.85 + 0.15 * np.sin(2 * np.pi * 31 * t))
    y += F.lowpass(O.saw(80, n, sr), 300, sr) * 0.35
    return _fit(F.lowpass(y * _arch(n, sr, 0.2, 0.3), 3000, sr), 0.8, sr)



@sfx("computer", "Old mainframe / sci-fi computer thinking: random rounded bleeps, relay ticks and fan hum (seeded).",
     dur=(2.0, "s"), density=(10.0, "bleeps per second"), seed=(0, "variation"))
def computer(sr=DEFAULT_SR, dur=2.0, density=10.0, seed=0):
    rng = _rng(seed, 29)
    n = samples(dur, sr)
    y = F.lowpass(O.pink(n, seed=int(seed) + 290), 300, sr) * 0.08
    notes = [440, 523, 587, 659, 784, 880, 1047, 1175, 1319]
    t0 = rng.exponential(1 / float(density))
    while t0 < dur - 0.05:
        d = rng.choice([0.03, 0.05, 0.08, 0.12])
        f = float(rng.choice(notes))
        m = samples(d, sr)
        b = _round(O.square(f, m, sr), f, sr, harm=4, lo=1500, hi=3000) * _arch(m, sr, 0.003, 0.006) * rng.uniform(0.3, 0.6)
        _place(y, b, t0, sr)
        t0 += d + rng.exponential(1 / float(density))
    m = samples(0.02, sr)
    tick = F.bandpass(O.white(m, seed=int(seed) + 291), 1800, sr, 1.0) * _dec(m, 0.002, sr)
    y += _scatter(n, sr, float(density) / 3, rng, tick, 1.0) * 0.6
    return _fit(F.lowpass(y, 4000, sr), 0.8, sr)
