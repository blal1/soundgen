"""Foley sound effects ported from upstream soundsynth 0.2.0 (foley.py): camera, cards, till, chips, clock, doorbell, footfall, glass, keyboard, phone, wood."""
from __future__ import annotations
import numpy as np
from scipy.signal import lfilter
from . import filters as F
from . import osc as O
from .core import DEFAULT_SR, samples
from .notes import to_hz
from .pinball import _finish, _place, _thump, _tick
from .sfx import sfx



STEEL = (1.0, 2.756, 5.404, 8.933)



def _dec(n, tau, sr):
    return np.exp(-np.arange(n) / (max(tau, 1e-5) * sr))



def _ring(f0, ratios, taus, amps, sr, rng, cap=6000.0, jitter=0.015, n=None):
    """Decaying inharmonic modes (own length = 5 x the longest tau). Partials above `cap` are dropped
    and the ones near it are rolled off, so metal and glass clank without a piercing top. `n` fixes the length."""
    n = n or samples(5 * max(taus) + 0.002, sr)
    t = np.arange(n) / sr
    y = np.zeros(n)
    top = min(cap, sr / 2 - 500)
    for r, tau, a in zip(ratios, taus, amps):
        f = f0 * r * (1 + rng.uniform(-jitter, jitter))
        if f >= top:
            continue
        g = a / (1 + (f / (0.8 * top)) ** 4)
        y += g * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) * np.exp(-t / tau)
    return y



def _grains(n, sr, rng, times, amps, centers, q=1.2, tau=0.0015):
    """Crackle: many tiny noise bursts (paper, gravel, cloth, shuffled cards...). Each grain is white noise
    under an exponential decay, bandpassed at one of `centers` (chosen per grain)."""
    y = np.zeros(n)
    centers = [c for c in centers if c < sr * 0.45] or [sr * 0.3]
    groups = rng.integers(0, len(centers), len(times))
    a = np.exp(-1.0 / (max(tau, 1e-5) * sr))
    for g, c in enumerate(centers):
        imp = np.zeros(n)
        for t, amp, gg in zip(times, amps, groups):
            i = int(t * sr)
            if gg == g and 0 <= i < n:
                imp[i] += amp
        if not imp.any():
            continue
        env = lfilter([1.0], [1.0, -a], imp)
        y += F.bandpass(O.white(n, seed=int(rng.integers(1 << 30))) * env, c, sr, q)
    return y



def _poisson(rng, rate, t0, t1):
    """Random event times at `rate` per second between t0 and t1."""
    k = rng.poisson(max(rate, 0.0) * max(t1 - t0, 0.0))
    return np.sort(rng.uniform(t0, t1, k))



def _noise_env(n, sr, attack, tau):
    t = np.arange(n) / sr
    return np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-np.maximum(t - attack, 0) / max(tau, 1e-4))



def _slow(n, sr, rng, rate):
    """Smooth random control signal 0..1 changing about `rate` times per second."""
    k = max(2, int(n / sr * rate) + 2)
    pts = rng.uniform(0, 1, k)
    return np.interp(np.linspace(0, k - 1, n), np.arange(k), pts)



@sfx("glass_break", "Glass breaking: an impact crack, a burst of shards ringing, then smaller pieces landing and tinkling.",
     size=(0.5, "0 = small glass / bottle .. 1 = big window pane"), seed=(1, "variation"))
def glass_break(sr=DEFAULT_SR, size=0.5, seed=1):
    rng = np.random.default_rng(int(seed))
    size = float(np.clip(size, 0, 1))
    dur = 0.8 + 1.4 * size
    n = samples(dur, sr)
    y = np.zeros(n)
    y += _tick(n, sr, 3200, 0.8, 0.0015, seed=int(seed)) * 1.2
    y += _thump(n, sr, 170 - 60 * size, 0.012 + 0.02 * size, drop=1.0) * (0.3 + 0.5 * size)
    # the burst: shards fly at once and ring briefly
    n_burst = int(25 + 70 * size)
    for _ in range(n_burst):
        at = 0.002 + rng.exponential(0.03 + 0.06 * size)
        f0 = rng.uniform(1400, 4200)
        tau = rng.uniform(0.012, 0.05)
        r = _ring(f0, (1.0, 1.83, 2.93), (tau, tau * 0.6, tau * 0.4), (1.0, 0.5, 0.3), sr, rng, cap=6500)
        _place(y, r * rng.uniform(0.15, 0.6), at, sr)
    # crunch of the break itself
    times = _poisson(rng, 900, 0.0, 0.05 + 0.08 * size)
    y += _grains(n, sr, rng, times, rng.uniform(0.2, 1.0, len(times)), (2600, 3800, 5000), q=1.0, tau=0.001) * 0.6
    # pieces landing on the floor a little later
    for _ in range(int(10 + 30 * size)):
        at = rng.uniform(0.18, 0.35 + 0.6 * size) + rng.exponential(0.08)
        if at > dur - 0.15:
            continue
        f0 = rng.uniform(1800, 4500)
        tau = rng.uniform(0.008, 0.03)
        r = _ring(f0, (1.0, 1.9, 3.1), (tau, tau * 0.6, tau * 0.4), (1.0, 0.4, 0.2), sr, rng, cap=6500)
        r[:samples(0.002, sr)] += O.white(samples(0.002, sr), seed=int(rng.integers(1 << 30))) * 0.3
        _place(y, r * rng.uniform(0.05, 0.3) * (1 - at / dur), at, sr)
    y = F.lowpass(F.highpass(y, 120, sr), 7500, sr)
    return _finish(y, sr, drive=1.2, level=0.85)



@sfx("wood_crack", "Wood snapping: a few fibre crackles, the main crack with a woody knock, then splinters tearing.",
     size=(0.5, "0 = twig .. 1 = thick branch / plank"), seed=(2, "variation"))
def wood_crack(sr=DEFAULT_SR, size=0.5, seed=2):
    rng = np.random.default_rng(int(seed))
    size = float(np.clip(size, 0, 1))
    pre = 0.03 + 0.1 * size
    n = samples(pre + 0.25 + 0.5 * size, sr)
    y = np.zeros(n)
    times = np.sort(rng.uniform(0, pre * 0.9, int(4 + 8 * size)))
    y += _grains(n, sr, rng, times, rng.uniform(0.1, 0.5, len(times)) * np.linspace(0.4, 1, len(times)),
                 (900, 1500, 2400), q=1.5, tau=0.002)
    m = samples(0.2 + 0.2 * size, sr)
    main = _tick(m, sr, 1800 - 700 * size, 0.9, 0.002 + 0.002 * size, seed=int(seed) + 1) * 1.4
    f0 = rng.uniform(380, 650) / (1 + 0.8 * size)
    r = _ring(f0, (1.0, 2.13, 3.7, 5.1), (0.03, 0.015, 0.008, 0.005), (1.0, 0.6, 0.35, 0.2), sr, rng, cap=5000)
    main[:len(r)] += r[:m] * 0.8
    main += _thump(m, sr, 140 - 50 * size, 0.012 + 0.02 * size, drop=0.8) * (0.4 + 0.6 * size)
    _place(y, main, pre, sr)
    tail = _poisson(rng, 40 + 40 * size, pre + 0.01, n / sr - 0.03)
    amps = rng.uniform(0.05, 0.35, len(tail)) * np.exp(-(tail - pre) / (0.08 + 0.15 * size))
    y += _grains(n, sr, rng, tail, amps, (1100, 1900, 2800), q=1.4, tau=0.002)
    return _finish(F.lowpass(y, 6500, sr), sr, drive=1.3)



@sfx("keyboard", "Computer key press: plastic keycap clack, bottom-out thock and the lighter key-up click.",
     key=("normal", "normal|space|enter"), seed=(6, "variation (each seed is a slightly different key)"))
def keyboard(sr=DEFAULT_SR, key="normal", seed=6):
    rng = np.random.default_rng(int(seed))
    big = {"normal": 0.0, "enter": 0.5, "space": 1.0}.get(str(key))
    if big is None:
        raise ValueError("key must be normal|space|enter")
    n = samples(0.2 + 0.05 * big, sr)
    y = np.zeros(n)
    down = _tick(samples(0.04, sr), sr, rng.uniform(2600, 3300) * (1 - 0.3 * big), 1.3, 0.0008, seed=int(seed))
    r = _ring(rng.uniform(1700, 2300) * (1 - 0.4 * big), (1.0, 1.62, 2.35), (0.006, 0.004, 0.003), (0.5, 0.3, 0.2), sr, rng)
    m = max(len(down), len(r))
    hit = np.zeros(m)
    hit[:len(down)] += down
    hit[:len(r)] += r
    hit += _thump(m, sr, 320 - 120 * big, 0.004 + 0.004 * big, drop=0.5) * (0.4 + 0.3 * big)
    _place(y, hit, 0.0, sr)
    if big > 0.7:   # spacebar stabiliser rattle
        _place(y, _tick(samples(0.02, sr), sr, 1700, 1.5, 0.0008, seed=int(seed) + 3) * 0.35, 0.004, sr)
    up_at = rng.uniform(0.075, 0.11) + 0.03 * big
    up = _tick(samples(0.03, sr), sr, rng.uniform(3000, 3600), 1.5, 0.0006, seed=int(seed) + 1) * 0.35
    _place(y, up, up_at, sr)
    return _finish(F.lowpass(F.highpass(y, 100, sr), 4200, sr, order=2), sr, drive=1.1, level=0.7)



@sfx("camera", "Camera shutter: first and second curtain clicks with the mirror slap, optionally the film-advance motor whirr.",
     advance=(1.0, "0 = shutter only .. 1 = motor wind after"), seed=(8, "variation"))
def camera(sr=DEFAULT_SR, advance=1.0, seed=8):
    rng = np.random.default_rng(int(seed))
    n = samples(0.2 + 0.4 * (advance > 0), sr)
    y = np.zeros(n)
    for i, (at, a, f) in enumerate(((0.0, 1.0, 2800), (0.004, 0.7, 260), (0.04, 0.8, 3100), (0.065, 0.6, 230))):
        m = samples(0.04, sr)
        if f > 1000:
            c = _tick(m, sr, f, 1.2, 0.0008, seed=int(seed) + i)
            r = _ring(f * 0.65, (1.0, 1.55, 2.4), (0.006, 0.004, 0.002), (0.5, 0.3, 0.2), sr, rng)
            c[:len(r)] += r[:m]
        else:
            c = _thump(m, sr, f, 0.008, drop=0.8)
        _place(y, c * a, at, sr)
    if advance > 0:
        d = 0.32
        m = samples(d, sr)
        k = np.linspace(0, 1, m)
        f = 210 - 70 * k
        whir = F.bandpass(O.saw(f, m, sr), 900, sr, 0.8) * 0.3
        teeth = F.bandpass(O.white(m, seed=int(seed) + 9), 2200, sr, 1.5) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * np.cumsum(f * 0.35) / sr)))
        env = np.clip(k / 0.08, 0, 1) * np.clip((1 - k) / 0.1, 0, 1)
        _place(y, (whir + teeth * 0.12) * env * advance, 0.12, sr)
        _place(y, _tick(samples(0.03, sr), sr, 2000, 1.2, 0.001, seed=int(seed) + 10) * 0.5 * advance, 0.12 + d, sr)
    return _finish(F.lowpass(F.highpass(y, 80, sr), 7000, sr), sr, drive=1.2, level=0.75)



@sfx("clock_tick", "Mechanical clock: the escapement's tick-tock (brass click over a small wooden case).",
     rate=(1.0, "ticks per second"), dur=(3.0, "s"), seed=(9, "variation"))
def clock_tick(sr=DEFAULT_SR, rate=1.0, dur=3.0, seed=9):
    rng = np.random.default_rng(int(seed))
    n = samples(dur, sr)
    y = np.zeros(n)
    i, t = 0, 0.0
    while t < dur - 0.06:
        tock = i % 2 == 1
        m = samples(0.06, sr)
        c = _tick(m, sr, 2400 if tock else 3000, 1.6, 0.0007, seed=int(seed) + i % 2)
        r = _ring(1500 if tock else 1800, (1.0, 2.31, 3.9), (0.012, 0.007, 0.004), (0.5, 0.25, 0.12), sr,
                  np.random.default_rng(int(seed) + i % 2))
        c[:len(r)] += r[:m]
        c += F.bandpass(O.white(m, seed=int(seed) + 7), 520 if tock else 620, sr, 3.0) * _dec(m, 0.008, sr) * 0.6
        _place(y, c * (1.0 if tock else 0.85) * rng.uniform(0.95, 1.0), t + rng.uniform(0, 0.002), sr)
        i += 1
        t = i / max(float(rate), 0.1)
    return _finish(F.lowpass(y, 7000, sr), sr, drive=1.1, level=0.7)



@sfx("cash_register", "Mechanical cash register: heavy key clunks, the crank ratchet, the bell ring and the drawer sliding out (ka-ching).",
     bell=(1.0, "0..1 bell level"), seed=(13, "variation"))
def cash_register(sr=DEFAULT_SR, bell=1.0, seed=13):
    rng = np.random.default_rng(int(seed))
    n = samples(1.6, sr)
    y = np.zeros(n)
    for i, at in enumerate((0.0, 0.11, 0.21)):
        m = samples(0.12, sr)
        c = _tick(m, sr, 1800, 1.0, 0.0012, seed=int(seed) + i) * 0.6
        r = _ring(rng.uniform(850, 1000), STEEL, (0.02, 0.01, 0.006, 0.004), (0.5, 0.3, 0.15, 0.08), sr, rng)
        c[:len(r)] += r[:m]
        c += _thump(m, sr, 150, 0.02, drop=0.8) * 0.8
        _place(y, c * 0.7, at, sr)
    for k in range(7):   # crank ratchet
        _place(y, _tick(samples(0.02, sr), sr, 2600, 1.6, 0.0007, seed=int(seed) + 10 + k) * 0.35, 0.36 + k * 0.022, sr)
    if bell > 0:
        r = _ring(1320, (1.0, 2.42, 4.1), (0.45, 0.18, 0.07), (1.0, 0.3, 0.1), sr, rng, cap=5500, jitter=0.0)
        r += _ring(1324, (1.0,), (0.4,), (0.6,), sr, rng, jitter=0.0, n=len(r))
        _place(y, r * 0.55 * bell, 0.53, sr)
    m = samples(0.3, sr)
    k = np.linspace(0, 1, m)
    slide = F.bandpass(O.brown(m, seed=int(seed) + 30, sr=sr), 420, sr, 0.9) * np.sin(np.pi * k) * 1.5
    rollers = _grains(m, sr, rng, np.sort(rng.uniform(0, 0.25, 14)), rng.uniform(0.1, 0.3, 14), (1500, 2200), q=1.5, tau=0.001)
    _place(y, slide + rollers, 0.55, sr)
    m = samples(0.25, sr)
    thud = _thump(m, sr, 90, 0.04, drop=0.8)
    box = _ring(300, (1.0, 1.7, 2.9), (0.04, 0.02, 0.01), (0.6, 0.4, 0.2), sr, rng)[:m]
    thud[:len(box)] += box * 0.5
    thud += _tick(m, sr, 1600, 1.0, 0.0015, seed=int(seed) + 40) * 0.5
    _place(y, thud, 0.84, sr)
    return _finish(F.lowpass(y, 6500, sr), sr, drive=1.2, level=0.8)



def _gong_ir(f0, sr, rng, tau=0.45):
    """One small telephone gong (a shallow steel bell): inharmonic modes, each a slightly split doublet so the
    ring beats and shimmers like real, imperfect metal instead of sounding like a tone generator."""
    n = samples(tau * 2.2, sr)
    t = np.arange(n) / sr
    y = np.zeros(n)
    for ratio, amp, k in ((1.0, 1.0, 1.0), (2.32, 0.55, 0.55), (2.98, 0.3, 0.4), (4.11, 0.22, 0.28), (5.36, 0.12, 0.18)):
        f = f0 * ratio
        if f > 5200:
            continue
        split = rng.uniform(1.5, 4.5) * ratio ** 0.5
        ph = rng.uniform(0, 2 * np.pi, 2)
        y += amp * np.exp(-t / (tau * k)) * (np.sin(2 * np.pi * f * t + ph[0]) + 0.7 * np.sin(2 * np.pi * (f + split) * t + ph[1]))
    return y



@sfx("phone_ring", "Old electromechanical telephone bell: a clapper rattling between two small steel gongs ~20 times a second, "
     "each hit a little uneven and damping the gong it touches, in a bakelite case.",
     dur=(2.0, "s of ringing (the gongs ring on after)"), pattern=("single", "single (US: one long ring) | double (UK: brr-brr)"),
     seed=(14, "variation"))
def phone_ring(sr=DEFAULT_SR, dur=2.0, pattern="single", seed=14):
    rng = np.random.default_rng(int(seed))
    if pattern == "double":
        bursts = [(0.0, 0.4), (0.6, 1.0)]
    elif pattern == "single":
        bursts = [(0.0, float(dur))]
    else:
        raise ValueError("pattern must be single|double")
    end = bursts[-1][1]
    n = samples(end + 0.9, sr)
    gongs = (_gong_ir(rng.uniform(880, 920), sr, rng), _gong_ir(rng.uniform(1060, 1110), sr, rng, tau=0.38))
    y = np.zeros(n)
    rattle = np.zeros(n)
    period = 1 / rng.uniform(19.5, 20.5)            # the ringer's AC: one swing = one hit on each gong
    for b0, b1 in bursts:
        hits = []                                     # (time, gong, strength)
        t, k = b0 + rng.uniform(0, 0.004), 0
        while t < b1:
            build = 1 - np.exp(-(t - b0) / 0.05)    # the armature needs a few swings to reach full travel
            hits.append((t, k % 2, (0.35 + 0.65 * build) * rng.uniform(0.7, 1.0)))
            k += 1
            t += period / 2 * (1 + rng.normal(0, 0.06))   # uneven: the clapper bounces, the current wobbles
        for j, (t0, g, a) in enumerate(hits):
            ir = gongs[g]
            s = int(t0 * sr)
            m = min(len(ir), n - s)
            if m <= 0:
                continue
            seg = ir[:m] * a
            # the clapper comes back to this gong one swing later and partly chokes what is still ringing
            nxt = next((h[0] for h in hits[j + 1:] if h[1] == g), None)
            if nxt is not None:
                c = int((nxt - t0) * sr)
                if c < m:
                    seg[c:] *= 0.45
            y[s:s + m] += seg
            tk = _tick(samples(0.008, sr), sr, 2600, 1.4, 0.0006, seed=int(seed) * 31 + j)[:n - s] * 0.25 * a
            y[s:s + len(tk)] += tk
            kn = F.bandpass(O.brown(samples(0.02, sr), seed=int(seed) + j, sr=sr), 450, sr, 1.2)[:n - s] * _dec(samples(0.02, sr), 0.004, sr)[:n - s]
            rattle[s:s + len(kn)] += kn * a          # armature and clapper rod knocking in the frame
    y = y / (np.max(np.abs(y)) + 1e-9) + rattle / (np.max(np.abs(rattle)) + 1e-9) * 0.18
    y = F.peak(F.peak(y, 520, sr, 2.0, 4.0), 1300, sr, 1.5, 2.0)    # the hollow bakelite case
    return _finish(F.lowpass(F.highpass(y, 250, sr), 4800, sr, order=2), sr, drive=1.1, level=0.75)



@sfx("doorbell", "Ding-dong door chime: a soft solenoid plunger striking two tuned chime bars.",
     high=("E5", "first (ding) note or Hz"), low=("C5", "second (dong) note or Hz"), gap=(0.55, "s between them"),
     seed=(15, "variation"))
def doorbell(sr=DEFAULT_SR, high="E5", low="C5", gap=0.55, seed=15):
    rng = np.random.default_rng(int(seed))
    n = samples(float(gap) + 2.2, sr)
    y = np.zeros(n)
    for i, (note, at) in enumerate(((high, 0.0), (low, float(gap)))):
        f = to_hz(note)
        bar = _ring(f, (1.0, 2.76, 5.40), (0.6, 0.15, 0.05), (1.0, 0.18, 0.05), sr, rng, cap=4500, jitter=0.0)
        bar += 0.5 * _ring(f * 1.0015, (1.0,), (0.55,), (1.0,), sr, rng, jitter=0.0, n=len(bar))
        thunk = _thump(samples(0.05, sr), sr, 240, 0.008, drop=0.4) * 0.15
        bar[:len(thunk)] += thunk
        _place(y, bar, at, sr)
    return _finish(F.lowpass(y, 4000, sr), sr, drive=1.0, level=0.7)



def _card_slap(sr, seed, a=1.0):
    m = samples(0.05, sr)
    c = F.bandpass(O.white(m, seed=seed), 1300, sr, 0.7) * _dec(m, 0.005, sr) * 1.5
    c += _thump(m, sr, 220, 0.006, drop=0.4) * 0.3
    return c * a



@sfx("card", "Playing cards: `flip` one over (snap + slap), `deal` one across the table (slide + slap), `shuffle` the deck (riffle + bridge).",
     action=("flip", "flip|deal|shuffle"), seed=(17, "variation"))
def card(sr=DEFAULT_SR, action="flip", seed=17):
    rng = np.random.default_rng(int(seed))
    if action == "flip":
        n = samples(0.18, sr)
        y = _tick(n, sr, 2600, 1.0, 0.0006, seed=int(seed)) * 0.4
        y += F.bandpass(O.white(n, seed=int(seed) + 1), 1900, sr, 0.8) * _noise_env(n, sr, 0.01, 0.025) * 0.5
        _place(y, _card_slap(sr, int(seed) + 2), 0.09, sr)
    elif action == "deal":
        n = samples(0.26, sr)
        k = np.clip(np.arange(n) / sr / 0.15, 0, 1)
        y = F.bandpass(O.white(n, seed=int(seed)), 2600, sr, 0.9) * np.sin(np.pi * k) ** 1.2 * (k < 1) * 0.35
        y *= 1 + 0.3 * (_slow(n, sr, rng, 60) - 0.5)
        _place(y, _card_slap(sr, int(seed) + 2), 0.15, sr)
    elif action == "shuffle":
        n = samples(1.5, sr)
        u = np.sort(rng.beta(1.6, 1.6, 52)) * 0.7
        y = _grains(n, sr, rng, u + 0.02, rng.uniform(0.3, 1.0, 52), (1900, 2600, 3400), q=1.2, tau=0.0008)
        flutter = np.zeros(n)
        seg = samples(0.72, sr)
        flutter[:seg] = F.bandpass(O.white(seg, seed=int(seed) + 3), 2400, sr, 0.8) * np.sin(np.pi * np.linspace(0, 1, seg)) * 0.08
        y += flutter
        b = np.sort(rng.uniform(0.85, 1.05, 32))
        y += _grains(n, sr, rng, b, rng.uniform(0.2, 0.6, 32), (2200, 3000), q=1.2, tau=0.0008)
        for i, at in enumerate((1.18, 1.32)):
            _place(y, _card_slap(sr, int(seed) + 10 + i, 0.7), at, sr)
    else:
        raise ValueError("action must be flip|deal|shuffle")
    return _finish(F.lowpass(F.highpass(y, 150, sr), 5000, sr, order=2), sr, drive=1.1, level=0.7)



def _chip_clack(sr, rng, a, seed):
    m = samples(0.05, sr)
    c = _tick(m, sr, rng.uniform(2600, 3100), 1.8, 0.0007, seed=seed) * 0.6
    r = _ring(rng.uniform(2100, 2500), (1.0, 1.48, 2.1), (0.01, 0.006, 0.004), (0.7, 0.4, 0.2), sr, rng)
    c[:len(r)] += r[:m]
    return c * a



@sfx("chips", "Poker chips: `stack` = chips dropped one by one onto a stack (clay clacks), `toss` = a handful thrown onto the felt.",
     action=("stack", "stack|toss"), count=(6, "chips"), seed=(18, "variation"))
def chips(sr=DEFAULT_SR, action="stack", count=6, seed=18):
    rng = np.random.default_rng(int(seed))
    count = max(1, int(count))
    n = samples(0.4 + 0.08 * count, sr)
    y = np.zeros(n)
    if action == "stack":
        t = 0.0
        for i in range(count):
            _place(y, _chip_clack(sr, rng, rng.uniform(0.7, 1.0), int(seed) + i), t, sr)
            _place(y, _chip_clack(sr, rng, 0.25, int(seed) + 100 + i), t + rng.uniform(0.006, 0.012), sr)
            t += rng.uniform(0.045, 0.075)
    elif action == "toss":
        for i in range(count):
            at = rng.uniform(0, 0.12) + rng.exponential(0.03)
            _place(y, _chip_clack(sr, rng, rng.uniform(0.4, 1.0), int(seed) + i), at, sr)
            _place(y, _chip_clack(sr, rng, rng.uniform(0.15, 0.4), int(seed) + 50 + i), at + rng.uniform(0.02, 0.08), sr)
            felt = F.lowpass(O.white(samples(0.04, sr), seed=int(seed) + 200 + i), 600, sr) * _dec(samples(0.04, sr), 0.008, sr)
            _place(y, felt * 0.6, at, sr)
    else:
        raise ValueError("action must be stack|toss")
    return _finish(F.lowpass(y, 7000, sr), sr, drive=1.1, level=0.75)



SURFACES = ("concrete", "wood", "grass", "gravel", "snow", "metal", "water", "sand")



def _strike(sr, rng, surface, w, a, seed):
    """One foot contact (heel or toe) on a surface; `w` = walker weight 0..1, `a` = contact strength."""
    m = samples(0.35, sr)
    y = np.zeros(m)
    thump_g = (0.35 + 0.8 * w) * a
    if surface == "concrete":
        y += _tick(m, sr, rng.uniform(1700, 2300), 1.2, 0.0014, seed=seed) * 1.1 * a
        y += _thump(m, sr, 95, 0.012 + 0.01 * w, drop=0.8) * thump_g * 0.7
        y += F.bandpass(O.white(m, seed=seed + 1), 1500, sr, 0.7) * _dec(m, 0.015, sr) * 0.25 * a
    elif surface == "wood":
        y += _tick(m, sr, 1500, 1.0, 0.001, seed=seed) * 0.4 * a
        r = _ring(rng.uniform(160, 185), (1.0, 1.52, 2.3, 3.4), (0.04, 0.025, 0.015, 0.01), (0.8, 0.55, 0.35, 0.2), sr, rng)
        y[:len(r)] += r[:m] * a
        y += _thump(m, sr, 110, 0.02, drop=0.6) * thump_g
    elif surface in ("grass", "gravel", "snow", "sand"):
        cfg = {"grass": (45, 0.12, (1500, 2200, 3000), 1.6, 0.002, 280),
               "gravel": (110, 0.15, (1000, 1700, 2500, 3300), 1.8, 0.002, 200),
               "snow": (160, 0.18, (800, 1300, 2000), 3.0, 0.0025, 160),
               "sand": (70, 0.2, (600, 1000, 1600), 1.6, 0.003, 250)}[surface]
        cnt, span, cents, q, tau, lp = cfg
        k = int(cnt * a * (0.7 + 0.6 * w))
        times = np.sort(rng.gamma(1.6, span / 4, k))
        times = times[times < span * 1.3]
        amps = rng.lognormal(-1.0, 0.6, len(times)) * np.exp(-times / span)
        y += _grains(m, sr, rng, times, np.minimum(amps, 1.5), cents, q=q, tau=tau) * a
        y += F.lowpass(O.white(m, seed=seed + 2), lp, sr) * _dec(m, 0.02, sr) * thump_g * 1.2
    elif surface == "metal":
        y += _tick(m, sr, 2500, 1.2, 0.001, seed=seed) * 0.6 * a
        r = _ring(rng.uniform(380, 440), (1.0, 2.3, 3.1, 4.7, 6.2), (0.12, 0.09, 0.07, 0.05, 0.035),
                  (0.6, 0.5, 0.4, 0.3, 0.2), sr, rng)
        y[:len(r)] += r[:m] * 0.5 * a
        y += _thump(m, sr, 90, 0.015, drop=0.8) * thump_g
    elif surface == "water":
        y += _thump(m, sr, 110, 0.015, drop=0.6) * thump_g * 0.8
        y += F.bandpass(O.white(m, seed=seed), 1600, sr, 0.6) * _noise_env(m, sr, 0.006, 0.05) * 0.6 * a
        t = np.arange(m) / sr
        for _ in range(rng.integers(4, 8)):
            at = rng.uniform(0.0, 0.12)
            f = rng.uniform(500, 1300)
            bl = samples(0.05, sr)
            tb = np.arange(bl) / sr
            bub = np.sin(2 * np.pi * np.cumsum(f * (1 + 2.5 * tb / 0.05)) / sr) * np.exp(-tb / 0.012)
            _place(y, bub * rng.uniform(0.1, 0.3) * a, at, sr)
        drips = F.bandpass(O.white(m, seed=seed + 5), 2500, sr, 1.0) * np.exp(-np.maximum(t - 0.08, 0) / 0.1) * (t > 0.05) * 0.05 * a
        y += drips
    else:
        raise ValueError(f"surface must be one of {'|'.join(SURFACES)}")
    return y



@sfx("footfall", "Footsteps on a surface: concrete (hard shoe), wood (hollow boards), grass, gravel, snow (squeaky crunch), metal (grate), water (splash), sand.",
     surface=("concrete", "|".join(SURFACES)), steps=(1, "steps in a walk (alternating feet)"), pace=(0.55, "s between steps"),
     weight=(0.5, "0 = light / barefoot-ish .. 1 = heavy boots"), seed=(27, "variation (each step also varies)"))
def footfall(sr=DEFAULT_SR, surface="concrete", steps=1, pace=0.55, weight=0.5, seed=27):
    if surface not in SURFACES:
        raise ValueError(f"surface must be one of {'|'.join(SURFACES)}")
    rng = np.random.default_rng(int(seed))
    w = float(np.clip(weight, 0, 1))
    steps = max(1, int(steps))
    n = samples((steps - 1) * float(pace) + 0.5, sr)
    y = np.zeros(n)
    for s in range(steps):
        at = s * float(pace) + rng.uniform(-0.015, 0.015) * (s > 0)
        foot = 1.0 if s % 2 == 0 else 0.88
        heel = _strike(sr, rng, surface, w, 1.0, int(seed) * 97 + s * 2)
        toe = _strike(sr, rng, surface, w, 0.45, int(seed) * 97 + s * 2 + 1)
        _place(y, heel * foot * rng.uniform(0.9, 1.0), max(at, 0.0), sr)
        _place(y, toe * foot, max(at, 0.0) + 0.04 + 0.03 * w + rng.uniform(0, 0.015), sr)
    return _finish(F.lowpass(F.highpass(y, 50, sr), 4800, sr, order=2), sr, drive=1.2, level=0.8)
