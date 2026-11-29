"""More drums ported from upstream soundsynth 0.2.0 (more_drums.py): cymbals, 909 kick, rimshot, hand drums, small percussion and textures. agogo, anvil and cabasa keep soundsynth's own voices."""
from __future__ import annotations
import numpy as np
from . import filters as F
from . import osc as O
from .core import DEFAULT_SR, samples
from .drums import _dec, drum
from .env import perc
from .percussion import _head, _slap



def _t(n, sr):
    return np.arange(n) / sr



def _vel(vel):
    return 0.5 + 0.5 * vel



def _metal(n, sr, rng, lo, hi, count, decay, corner=4000.0, tau_tilt=0.6):
    """A cloud of `count` inharmonic partials between lo and hi Hz (log-spread, random phases).
    Higher partials are quieter (rolled off above `corner`) and die faster (`tau_tilt`)."""
    t = _t(n, sr)
    y = np.zeros(n)
    for _ in range(int(count)):
        f = lo * (hi / lo) ** rng.random()
        a = (lo / f) ** 0.3 / (1 + (f / corner) ** 2) * rng.uniform(0.5, 1.0)
        tau = decay * (lo / f) ** tau_tilt * rng.uniform(0.6, 1.2)
        y += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) * np.exp(-t / max(tau, 1e-3))
    return y / np.sqrt(count)



def _modes(n, sr, f0, modes, phase_seed=0):
    """Fixed partials [(ratio, amp, tau), ...] of f0."""
    t = _t(n, sr)
    rng = np.random.default_rng(phase_seed)
    y = np.zeros(n)
    for r, a, tau in modes:
        f = f0 * r
        if f < sr * 0.45:
            y += a * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) * np.exp(-t / tau)
    return y



def _bend_tone(n, sr, f, modes):
    """Modes of a per-sample frequency track f (talking drum, udu, cuica)."""
    ph = np.cumsum(f) / sr
    t = _t(n, sr)
    y = np.zeros(n)
    for r, a, tau in modes:
        y += a * np.sin(2 * np.pi * r * ph) * np.exp(-t / tau)
    return y



def _wash(y, sr, kind, vel, scale, seed):
    """The struck cymbal's high-frequency wash (physics.cymbal_wash, preset `kind`) over the body `y`."""
    from .physics import CYMBAL_PRESETS, cymbal_wash
    return cymbal_wash(y, sr, CYMBAL_PRESETS[kind], vel, scale, np.random.default_rng(seed))


@drum("china", "China cymbal: trashy, gong-like crash with a fast bloom and a short, rough tail (rock and metal accents, fills, punk).",
      decay=(1.1, "s"))
def china(sr=DEFAULT_SR, vel=1.0, decay=1.1):
    n = samples(decay, sr)
    rng = np.random.default_rng(301)
    y = _metal(n, sr, rng, 380, 8000, 80, decay / 2.2, corner=4500.0, tau_tilt=0.5)
    y = np.tanh(y * 3.0)   # the upturned edge rattles: trashy, not pure
    nz = F.bandpass(O.white(n, seed=302), 2600, sr, 0.8) * _dec(n, decay / 6, sr) * 0.35
    nz += F.highpass(O.white(n, seed=356), 3000, sr) * _dec(n, decay / 3.5, sr) * 0.2   # a little sizzle so it reads as a cymbal
    y = F.lowpass(F.peak(y + nz, 1800, sr, 1.0, 4.0), 8000, sr, 0.7)
    y = _wash(y, sr, "china", vel, 1.1 / decay, 357)
    return y * perc(decay, 0.0008, sr, curve=1.0) * 0.4 * _vel(vel)



@drum("splash", "Splash cymbal: small, quick crash that blooms and is gone in half a second (pop and funk accents, fills, stingers).",
      decay=(0.55, "s"))
def splash(sr=DEFAULT_SR, vel=1.0, decay=0.55):
    n = samples(decay, sr)
    rng = np.random.default_rng(303)
    y = _metal(n, sr, rng, 700, 8500, 60, decay / 2.0, corner=5500.0)
    nz = F.lowpass(F.highpass(O.white(n, seed=304), 2500, sr), 7000, sr) * _dec(n, decay / 5, sr) * 0.4
    y = F.lowpass(y * 1.2 + nz, 8000, sr, 0.7)
    y = _wash(y, sr, "crash", vel, 0.55 / decay, 358)
    return y * perc(decay, 0.0008, sr, curve=1.0) * 0.6 * _vel(vel)    # 0.6: the wash is matched in RMS, its noise crest is high on so short a cymbal



@drum("pedal_hat", "Pedal hi-hat: the foot closing the hats (a soft 'chick' on 2 and 4 in jazz, or quarter-note time under a ride).",
      decay=(0.05, "s"))
def pedal_hat(sr=DEFAULT_SR, vel=1.0, decay=0.05):
    n = samples(decay + 0.04, sr)
    rng = np.random.default_rng(305)
    metal = _metal(n, sr, rng, 2000, 6500, 24, decay / 2, corner=4500.0)
    nz = F.bandpass(O.white(n, seed=306), 4200, sr, 0.9)
    y = (metal * 0.6 + nz * 0.5) * _dec(n, decay / 3, sr)
    # two plates meet: a tiny flam
    k = samples(0.004, sr)
    y[k:] += 0.6 * y[:-k]
    thud = O.sine(180, n, sr) * _dec(n, 0.01, sr) * 0.15
    y = F.lowpass(y + thud, 6500, sr, 0.7)
    return y * perc(decay + 0.04, 0.001, sr, curve=1.0) * 0.9 * _vel(vel)



@drum("ride_bell", "Ride bell: the cup of the ride, a clear ringing 'ping' that cuts through (Latin, funk, rock choruses).",
      tune=(720, "Hz of the cup"), decay=(1.4, "s"))
def ride_bell(sr=DEFAULT_SR, vel=1.0, tune=720, decay=1.4):
    n = samples(decay, sr)
    rng = np.random.default_rng(307)
    bell = _modes(n, sr, tune, [(1.0, 1.0, decay / 3), (1.51, 0.5, decay / 4), (2.29, 0.7, decay / 4.5),
                                (3.12, 0.45, decay / 6), (4.07, 0.25, decay / 8), (5.6, 0.12, decay / 12)], phase_seed=308)
    wash = _metal(n, sr, rng, 1500, 6000, 30, decay / 3, corner=4000.0) * 0.35
    tick = F.bandpass(O.white(n, seed=309), 3000, sr, 1.5) * _dec(n, 0.003, sr) * 0.6
    y = F.lowpass(bell / 2 + wash + tick, 6000, sr, 0.7)
    y = _wash(y, sr, "ride_bell", vel, 1.4 / decay, 359)
    return y * perc(decay, 0.0005, sr, curve=1.0) * 0.55 * _vel(vel)



@drum("kick909", "909 kick: punchy pitch-dropping sine with a short click, tighter than kick808 (house, techno, trance four-on-the-floor).",
      tune=(52, "Hz body"), decay=(0.5, "s"), click=(0.6, "0..1 attack click"))
def kick909(sr=DEFAULT_SR, vel=1.0, tune=52, decay=0.5, click=0.6):
    n = samples(decay + 0.05, sr)
    t = _t(n, sr)
    f = tune * (1 + 4.0 * np.exp(-t / 0.018) + 0.5 * np.exp(-t / 0.08))
    body = O.sine(f, n, sr) * _dec(n, decay / 2.6, sr)
    clk = F.lowpass(F.highpass(O.white(n, seed=310), 1200, sr), 5000, sr) * _dec(n, 0.0025, sr) * 0.5 * click
    thump = O.sine(tune * 3.2, n, sr) * _dec(n, 0.008, sr) * 0.3 * click
    y = np.tanh((body + clk + thump) * 1.7)
    return y * perc(decay + 0.05, 0.0005, sr, curve=1.0) * (0.6 + 0.4 * vel)



@drum("rimshot", "Snare rimshot: stick hits head and rim together, a loud cracking snare (rock backbeats, reggae, accents).",
      tune=(190, "Hz head"), decay=(0.22, "s"))
def rimshot(sr=DEFAULT_SR, vel=1.0, tune=190, decay=0.22):
    n = samples(decay + 0.05, sr)
    head = (O.sine(tune * (1 + 0.4 * _dec(n, 0.015, sr)), n, sr) + 0.5 * O.sine(tune * 1.62, n, sr)) * _dec(n, decay / 4, sr)
    crack = _modes(n, sr, 920, [(1.0, 1.0, 0.012), (1.83, 0.6, 0.008), (2.71, 0.4, 0.006)], phase_seed=311)
    crack += F.bandpass(O.white(n, seed=312), 2600, sr, 1.0) * _dec(n, 0.006, sr) * 1.2
    wires = F.lowpass(F.bandpass(O.white(n, seed=313), 3500, sr, 0.6), 7000, sr) * _dec(n, decay / 2.4, sr) * 0.9
    y = np.tanh((head * 0.8 + crack + wires) * 1.6)
    return y * perc(decay + 0.05, 0.0004, sr, curve=1.0) * _vel(vel)



@drum("stomp", "Foot stomp on a wooden stage: low boom and a board knock (folk, gospel, 'stomp-clap' anthems, body percussion).",
      tune=(68, "Hz boom"), decay=(0.3, "s"))
def stomp(sr=DEFAULT_SR, vel=1.0, tune=68, decay=0.3):
    n = samples(decay + 0.05, sr)
    boom = O.sine(tune * (1 + 0.6 * _dec(n, 0.02, sr)), n, sr) * _dec(n, decay / 3, sr)
    board = F.bandpass(O.brown(n, seed=314, sr=sr), 240, sr, 1.2) * _dec(n, 0.05, sr) * 1.5
    knock = F.bandpass(O.white(n, seed=315), 900, sr, 1.0) * _dec(n, 0.008, sr) * 0.5
    y = F.peak(boom + board + knock, 170, sr, 1.5, 4.0)
    return np.tanh(y * 1.8) * perc(decay + 0.05, 0.001, sr, curve=1.0) * (0.6 + 0.4 * vel)



@drum("darbuka", "Darbuka / doumbek (goblet drum): `stroke` dum (deep centre), tek (ringing rim crack) or ka (softer off-hand tek) "
      "(Middle-Eastern, belly dance, Balkan).", tune=(330, "Hz of the rim ring"), stroke=("dum", "dum|tek|ka"))
def darbuka(sr=DEFAULT_SR, vel=1.0, tune=330, stroke="dum"):
    if stroke == "dum":
        n = samples(0.6, sr)
        y = _head(n, sr, tune * 0.31, [(1.0, 1.0, 0.2), (1.59, 0.3, 0.08), (2.3, 0.12, 0.05)], bend=0.12, bend_tau=0.025)
        y += _slap(n, sr, 700, 0.9, 0.006, 316) * 0.3
        return np.tanh(y * 1.6) * perc(0.6, 0.0008, sr, curve=1.0) * _vel(vel)
    soft = stroke == "ka"
    n = samples(0.35, sr)
    # the thin goat/synthetic head on a metal shell: a bright ringing pop at the rim
    ring = _modes(n, sr, tune * 2.6, [(1.0, 1.0, 0.07), (1.47, 0.5, 0.05), (2.02, 0.3, 0.035)], phase_seed=317)
    crack = _slap(n, sr, 3200, 1.2, 0.003, 318) * 1.2
    body = _head(n, sr, tune, [(1.0, 0.5, 0.04)], bend=0.03)
    y = (ring * 0.6 + crack + body) * (0.6 if soft else 1.0)
    y = F.lowpass(y, 6000, sr)
    return np.tanh(y * 1.4) * perc(0.35, 0.0004, sr, curve=1.0) * 0.9 * _vel(vel)



@drum("frame_drum", "Frame drum (bodhran / tar / riq without jingles): `stroke` bass (open boom), tap (finger near the edge) or rim "
      "(wooden frame click) (Celtic, Middle-Eastern, medieval, ritual).", tune=(75, "Hz of the open head"), stroke=("bass", "bass|tap|rim"))
def frame_drum(sr=DEFAULT_SR, vel=1.0, tune=75, stroke="bass"):
    if stroke == "rim":
        n = samples(0.12, sr)
        y = _modes(n, sr, 1250, [(1.0, 1.0, 0.012), (2.4, 0.35, 0.006)], phase_seed=319) + _slap(n, sr, 1800, 2.0, 0.003, 320) * 0.6
        return np.tanh(y * 1.3) * perc(0.12, 0.0004, sr, curve=1.0) * 0.8 * _vel(vel)
    if stroke == "tap":
        n = samples(0.25, sr)
        y = _head(n, sr, tune * 3.1, [(1.0, 1.0, 0.05), (1.59, 0.5, 0.03), (2.14, 0.25, 0.02)], bend=0.04)
        y += _slap(n, sr, 1400, 1.0, 0.005, 321) * 0.6
        return np.tanh(y * 1.4) * perc(0.25, 0.0005, sr, curve=1.0) * 0.85 * _vel(vel)
    n = samples(0.8, sr)
    y = _head(n, sr, tune, [(1.0, 1.0, 0.28), (1.59, 0.35, 0.12), (2.14, 0.2, 0.08), (2.65, 0.1, 0.05)], bend=0.08, bend_tau=0.03)
    y += F.bandpass(O.brown(n, seed=322, sr=sr), 260, sr, 0.8) * _dec(n, 0.04, sr) * 0.8
    return np.tanh(y * 1.6) * perc(0.8, 0.001, sr, curve=1.0) * _vel(vel)



@drum("udu", "Udu (clay pot drum): a round 'bloop' from the side hole whose pitch dips and comes back, with a soft clay tap "
      "(African, world, ambient, water-like grooves).", tune=(140, "Hz"), bend=(0.6, "0..1 depth of the pitch dip"))
def udu(sr=DEFAULT_SR, vel=1.0, tune=140, bend=0.6):
    n = samples(0.7, sr)
    t = _t(n, sr)
    # air pushed through the hole: pitch dips then recovers
    dip = bend * 0.35 * (1 - np.exp(-t / 0.02)) * np.exp(-t / 0.12)
    f = tune * (1 - dip)
    y = _bend_tone(n, sr, f, [(1.0, 1.0, 0.22), (2.0, 0.15, 0.08)])
    tap = _modes(n, sr, 820, [(1.0, 1.0, 0.015), (2.2, 0.4, 0.008)], phase_seed=323) * 0.25 + _slap(n, sr, 1500, 1.2, 0.003, 324) * 0.2
    y = y * perc(0.7, 0.012, sr, curve=1.0) + tap
    return np.tanh(y * 1.3) * _vel(vel)



@drum("talking_drum", "Talking drum: squeezing the strings bends the pitch while it rings, so it speaks (West African, Afrobeat, juju).",
      tune=(190, "Hz at rest"), bend=(5.0, "semitones the pitch moves after the hit (negative = falls)"), decay=(0.45, "s"))
def talking_drum(sr=DEFAULT_SR, vel=1.0, tune=190, bend=5.0, decay=0.45):
    n = samples(decay + 0.1, sr)
    t = _t(n, sr)
    semis = bend * (1 - np.exp(-t / 0.07)) + 0.6 * np.exp(-t / 0.01)   # small strike bump, then the squeeze
    f = tune * 2 ** (semis / 12)
    y = _bend_tone(n, sr, f, [(1.0, 1.0, decay / 2.2), (1.52, 0.35, decay / 4), (2.03, 0.2, decay / 6)])
    stick = _slap(n, sr, 1600, 1.0, 0.004, 325) * 0.5
    return np.tanh((y + stick) * 1.4) * perc(decay + 0.1, 0.0005, sr, curve=1.0) * _vel(vel)



@drum("surdo", "Surdo: big bass drum of samba, `stroke` open (deep boom) or muted (hand-damped thud); low and felt more than heard.",
      tune=(58, "Hz"), stroke=("open", "open|muted"))
def surdo(sr=DEFAULT_SR, vel=1.0, tune=58, stroke="open"):
    muted = stroke == "muted"
    ring = 0.12 if muted else 0.45
    n = samples(ring * 2.5 + 0.05, sr)
    y = _head(n, sr, tune, [(1.0, 1.0, ring), (1.59, 0.25, ring * 0.4), (2.14, 0.1, ring * 0.3)], bend=0.12, bend_tau=0.03)
    beater = F.bandpass(O.white(n, seed=326), 600, sr, 0.8) * _dec(n, 0.006, sr) * 0.35
    y += F.bandpass(O.brown(n, seed=327, sr=sr), 180, sr, 1.0) * _dec(n, 0.03, sr) * 0.6
    return np.tanh((y + beater) * 1.8) * perc(n / sr, 0.001, sr, curve=1.0) * (0.6 + 0.4 * vel)



@drum("cuica", "Cuica: friction drum that squeaks and whoops as the stick is rubbed (samba, carnival, comic 'laughing monkey').",
      tune=(520, "Hz"), slide=(5.0, "semitones the pitch rises mid-stroke (negative = falls)"), dur=(0.2, "s"))
def cuica(sr=DEFAULT_SR, vel=1.0, tune=520, slide=5.0, dur=0.2):
    n = samples(dur + 0.04, sr)
    t = _t(n, sr)
    x = np.clip(t / max(dur, 1e-3), 0, 1)
    f = tune * 2 ** (slide * np.sin(np.pi * x) ** 1.5 / 12) * (1 + 0.004 * np.sin(2 * np.pi * 31 * t))
    ph = 2 * np.pi * np.cumsum(f) / sr
    y = np.zeros(n)
    for k in range(1, 9):
        fk = tune * k
        if fk > 4500:
            break
        y += np.sin(k * ph) * k ** -1.1 / (1 + (fk / 2200) ** 2)
    y = F.peak(y, 1100, sr, 1.5, 6.0)   # the nasal, vocal colour
    rub = 1 + 0.3 * F.lowpass(O.white(n, seed=328), 60, sr) * 4
    env = np.sin(np.pi * x) ** 0.6 * (t < dur + 0.04)
    a = samples(0.012, sr)
    env[:a] *= np.linspace(0, 1, a)
    y = F.lowpass(y * rub * env, 3800, sr)
    return y / (np.max(np.abs(y)) + 1e-9) * 0.75 * _vel(vel)



@drum("maracas", "Maracas: seeds thrown against a gourd shell, a short soft rattle (salsa, cumbia, bossa, folk).",
      dur=(0.07, "s of the shake"))
def maracas(sr=DEFAULT_SR, vel=1.0, dur=0.07):
    n = samples(dur + 0.05, sr)
    rng = np.random.default_rng(333)
    y = np.zeros(n)
    m = samples(dur, sr)
    for _ in range(int(60 * (0.6 + 0.4 * vel))):
        s = int(rng.beta(2, 3) * m)
        k = min(n - s, samples(0.0015, sr))
        y[s:s + k] += rng.uniform(-1, 1, k) * np.exp(-np.arange(k) / (0.0003 * sr)) * rng.uniform(0.3, 1.0)
    y = F.lowpass(F.bandpass(y, 3600, sr, 0.9), 6500, sr)
    y += F.bandpass(O.white(n, seed=334), 3000, sr, 1.0) * perc(n / sr, 0.01, sr, curve=2.5) * 0.15
    return y * 2.2 * _vel(vel)



@drum("castanets", "Castanets: two hardwood shells clacked; `roll` > 1 gives the flamenco ripple (flamenco, Spanish, baroque dance).",
      roll=(1, "clicks (1 = single, 3-5 = roll)"), tune=(2300, "Hz of the shell"))
def castanets(sr=DEFAULT_SR, vel=1.0, roll=1, tune=2300):
    roll = max(1, int(roll))
    gap = 0.028
    n = samples(gap * (roll - 1) + 0.08, sr)
    y = np.zeros(n)
    m = samples(0.06, sr)
    for i in range(roll):
        click = _modes(m, sr, tune * (1 + 0.02 * (i % 2)), [(1.0, 1.0, 0.01), (1.73, 0.4, 0.006)], phase_seed=335 + i)
        click += _slap(m, sr, tune, 2.5, 0.002, 340 + i) * 0.8
        s = samples(i * gap, sr)
        a = 1.0 if i == roll - 1 else 0.6 + 0.1 * i
        y[s:s + m] += click[:n - s] * a
    y = F.lowpass(y, 5500, sr)
    return np.tanh(y * 1.3) * 0.7 * _vel(vel)



@drum("vibraslap", "Vibraslap: a struck wooden ball sets loose metal teeth rattling in a box, a decaying 'brrrr' (westerns, comedy, Latin).",
      dur=(0.9, "s of rattle"))
def vibraslap(sr=DEFAULT_SR, vel=1.0, dur=0.9):
    n = samples(dur + 0.05, sr)
    rng = np.random.default_rng(345)
    y = np.zeros(n)
    m = samples(0.03, sr)
    t = 0.0
    rate = 30.0
    while t < dur:
        s = samples(t, sr)
        amp = np.exp(-t / (dur / 3.5))
        hit = _modes(m, sr, 2400 * rng.uniform(0.95, 1.05), [(1.0, 1.0, 0.006), (1.38, 0.6, 0.005), (1.9, 0.3, 0.004)],
                     phase_seed=int(rng.integers(1 << 30)))
        e = min(n, s + m)
        y[s:e] += hit[:e - s] * amp * rng.uniform(0.6, 1.0)
        t += 1.0 / rate * rng.uniform(0.85, 1.15)
        rate *= 0.985   # the teeth slow down as they settle
    box = F.bandpass(y, 600, sr, 1.5) * 1.5
    y = F.lowpass(y + box, 5500, sr)
    return np.tanh(y * 1.2) * 0.7 * _vel(vel)



@drum("slapstick", "Slapstick / whip: two wooden boards slapped shut, a sharp crack (orchestral whip, comedy hits, western lashes).")
def slapstick(sr=DEFAULT_SR, vel=1.0):
    n = samples(0.15, sr)
    crack = F.bandpass(O.white(n, seed=346), 1700, sr, 0.7) * _dec(n, 0.006, sr) * 1.6
    board = _modes(n, sr, 620, [(1.0, 1.0, 0.025), (2.6, 0.5, 0.012), (4.4, 0.25, 0.008)], phase_seed=347)
    k = samples(0.0025, sr)
    crack[k:] += 0.5 * crack[:-k]   # the two boards meet a hair apart
    y = F.lowpass(crack + board * 0.6, 6500, sr)
    return np.tanh(y * 2.0) * perc(0.15, 0.0003, sr, curve=1.0) * 0.9 * _vel(vel)



@drum("finger_cymbals", "Finger cymbals (zills): two tiny brass cymbals, a sweet ting; `open` 0 is the clacked, damped stroke "
      "(belly dance, Middle-Eastern, temple scenes).", open=(1.0, "0 = clacked .. 1 = ringing"), tune=(2400, "Hz"))
def finger_cymbals(sr=DEFAULT_SR, vel=1.0, open=1.0, tune=2400):
    ring = 0.05 + 1.3 * float(np.clip(open, 0, 1))
    n = samples(ring + 0.05, sr)
    t = _t(n, sr)
    y = np.zeros(n)
    for r, a, k in ((1.0, 1.0, 1.0), (1.0015, 0.8, 1.0), (1.66, 0.4, 0.6), (2.31, 0.2, 0.4)):
        y += a * np.sin(2 * np.pi * tune * r * t + r) * np.exp(-t / (ring * k / 3))
    clack = F.bandpass(O.white(n, seed=348), 3200, sr, 1.5) * _dec(n, 0.003, sr) * (1.5 - float(np.clip(open, 0, 1)))
    y = F.lowpass(y * 0.2 + clack * 0.3, 5500, sr)
    return y * perc(ring + 0.05, 0.0005, sr, curve=1.0) * _vel(vel)



@drum("log_drum", "Log / slit drum: a hollow wooden tongue, warm and marimba-like (tribal, jungle, island, afro-house log bass).",
      tune=(220, "Hz"), decay=(0.4, "s"))
def log_drum(sr=DEFAULT_SR, vel=1.0, tune=220, decay=0.4):
    n = samples(decay + 0.05, sr)
    # the wooden tongue drops a hair in pitch as it settles
    y = _head(n, sr, tune, [(1.0, 1.0, decay / 2.5), (2.75, 0.25 * vel, decay / 8), (5.1, 0.08 * vel, decay / 20)], bend=0.02, bend_tau=0.015)
    knock = F.bandpass(O.white(n, seed=350), min(tune * 4, 2500), sr, 1.0) * _dec(n, 0.004, sr) * 0.3
    y = F.lowpass(y + knock, 4500, sr)
    return np.tanh(y * 1.3) * perc(decay + 0.05, 0.0006, sr, curve=1.0) * 0.85 * _vel(vel)



@drum("rainstick", "Rainstick: pebbles trickling through a cactus tube, a soft falling hiss of tiny clicks (ambient, nature, transitions).",
      dur=(2.0, "s"), density=(350, "grains per second at the peak"), seed=(0, "variation"))
def rainstick(sr=DEFAULT_SR, vel=1.0, dur=2.0, density=350, seed=0):
    n = samples(dur + 0.1, sr)
    rng = np.random.default_rng(353 + int(seed))
    y = np.zeros(n)
    k = samples(0.002, sr)
    count = int(density * dur * 0.6)
    env_t = rng.beta(1.6, 2.6, count) * dur        # the flow swells quickly and thins out slowly
    for s_t in env_t:
        s = int(s_t * sr)
        e = min(n, s + k)
        f = rng.uniform(2200, 5200)
        tt = np.arange(e - s) / sr
        y[s:e] += np.sin(2 * np.pi * f * tt) * np.exp(-tt / 0.0006) * rng.uniform(0.2, 1.0)
    y = F.lowpass(F.highpass(y, 1200, sr), 6000, sr)
    y = y + F.bandpass(y, 900, sr, 1.0) * 0.6
    return y / (np.max(np.abs(y)) + 1e-9) * 0.85 * _vel(vel)



@drum("windchimes", "Wind chimes: a few metal tubes tuned to a pentatonic set, struck at random by the breeze (ambient, porches, magic, calm).",
      dur=(3.0, "s"), density=(4.0, "strikes per second"), tune=(880, "Hz of the lowest tube"), seed=(0, "variation"))
def windchimes(sr=DEFAULT_SR, vel=1.0, dur=3.0, density=4.0, tune=880, seed=0):
    ring = 1.6
    n = samples(dur + ring, sr)
    rng = np.random.default_rng(357 + int(seed))
    tubes = [tune * 2 ** (s / 12) for s in (0, 2, 4, 7, 9, 12)]
    y = np.zeros(n)
    m = samples(ring, sr)
    t = rng.uniform(0, 0.05)
    while t < dur:
        f = tubes[int(rng.integers(len(tubes)))]
        tone = _modes(m, sr, f, [(1.0, 1.0, ring / 3), (2.756, 0.25, ring / 7), (5.404, 0.08, ring / 14)], phase_seed=int(rng.integers(1 << 30)))
        s = samples(t, sr)
        y[s:s + m] += tone[:n - s] * rng.uniform(0.35, 1.0)
        t += rng.exponential(1.0 / max(density, 0.1))
    y = F.lowpass(y, 5000, sr)
    return y * 0.22 * _vel(vel)
