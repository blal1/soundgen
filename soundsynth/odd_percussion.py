"""Odd percussion: a water drum (half calabash floating on trapped air), friction drums (rommelpot, zambomba), roto-toms
tuned by turning the frame, a tabla tarang (a row of tuned tablas played as a melody), the bullroarer and the humming top,
and body percussion (thigh slaps, chest pats, claps, snaps, stomps) played as patterns.

Struck bodies are modal banks hit by a contact pulse (`friction._struck`) or `physics.MembraneDrum` strikes; the friction
drums run the elasto-plastic stick-slip solver of `friction` on the axisymmetric modes of a membrane driven at its centre;
the whirled and spun toys are aeroacoustic tones whose frequency follows the spin (bullroarer: twice the blade's spin,
Doppler-shifted along its orbit; humming top: the Helmholtz resonance of the top's cavity, driven while the slot speed
locks onto it)."""
from __future__ import annotations

import math

import numpy as np

from . import filters as F
from .core import DEFAULT_SR, samples
from .drums import drum
from .drums import REGISTRY as _DRUMS
from .friction import FS, _rub_engine, _struck, _to_sr, _wander
from .instruments import _off, instrument
from .physics import MembraneDrum
from .sfx import sfx
from .world_percussion2 import _choice, _out, _place

C_AIR, RHO_AIR, RHO_WATER, GAMMA_P0 = 343.0, 1.2, 1000.0, 1.4 * 101325.0


def _warp(y, ratio):
    """Read y at a time-varying speed `ratio` (per sample): every frequency is multiplied by it."""
    return np.interp(np.concatenate(([0.0], np.cumsum(ratio[:-1]))), np.arange(len(y)), y, right=0.0)


# ------------------------------------------------------------------------------------------------ water drum
def water_drum_hz(size=0.15, air=1.0, shell=0.3):
    """Bobbing mode of a half calabash of rim radius `size` m floating upside down: the calabash (mass `shell` kg) and the
    water surface under it (a piston of added mass 8/3 rho a^3) on the spring of the trapped air, k = gamma p0 A^2 / V,
    V = `air` x the dome's 2/3 pi a^3. f = sqrt(k / mu) / 2 pi with mu the reduced mass of the two."""
    a = float(size)
    area, vol = math.pi * a * a, float(np.clip(air, 0.05, 1.0)) * 2.0 / 3.0 * math.pi * a ** 3
    m_w = 8.0 / 3.0 * RHO_WATER * a ** 3
    mu = shell * m_w / (shell + m_w)
    return math.sqrt(GAMMA_P0 * area * area / vol / mu) / (2.0 * math.pi)


SHELL_RATIOS = (1.0, 1.62, 2.31, 3.1)      # dome shell modes of the calabash, above its first at CALABASH_HZ * 0.15 / size
CALABASH_HZ = 520.0


@drum("water_drum", "Water drum (West Africa): a half calabash floating upside down in a basin, struck with the hand or a "
      "stick. The note is the calabash bobbing on the air trapped under it: less air (pushed down, water inside) = higher; "
      "the dry shell knock rides on top.",
      size=(0.15, "m, rim radius of the calabash (0.08-0.3)"), air=(1.0, "0.1..1 share of the dome still full of air"),
      shell=(0.3, "kg, calabash mass"), stroke=("hand", "hand|stick"), decay=(0.5, "s, T60 of the bobbing note"))
def water_drum(sr=DEFAULT_SR, vel=1.0, size=0.15, air=1.0, shell=0.3, stroke="hand", decay=0.5):
    _choice(stroke, ("hand", "stick"), "stroke")
    a = float(np.clip(size, 0.08, 0.3))
    f0 = water_drum_hz(a, air, float(np.clip(shell, 0.05, 2.0)))
    fs = CALABASH_HZ * 0.15 / a * np.array(SHELL_RATIOS)
    stick = stroke == "stick"
    freqs = np.concatenate(([f0], fs[fs < 0.4 * sr]))
    t60 = np.concatenate(([float(np.clip(decay, 0.1, 3.0))], np.full(len(freqs) - 1, 0.09)))
    gains = np.concatenate(([1.0], (0.5 if stick else 0.25) * np.array([1.0, 0.6, 0.4, 0.25])[:len(freqs) - 1]))
    y = _struck(freqs, t60, gains, samples(float(t60[0]) * 1.1 + 0.1, sr), sr, 1.0 if stick else 5.0)
    return _out(y, sr, vel, 0.85, 0.03)


# ------------------------------------------------------------------------------------------------ friction drums
J0_RATIOS = (1.0, 2.2954, 3.5985)          # axisymmetric (0, n) membrane modes: the only ones a centre drive reaches
J0_MASS = (0.2695, 0.1158, 0.0737)         # modal mass at the centre / membrane mass, J1(j0n)^2
FRICTION_DRUMS = {   # skin Hz, membrane kg, rod kg, hand speed m/s, grip N, skin damping ratio
    "zambomba": (80.0, 0.03, 0.02, 0.3, 3.0, 0.03),
    "rommelpot": (135.0, 0.012, 0.008, 0.2, 1.5, 0.035),
}


@drum("friction_drum", "Friction drum: a rod (zambomba, Spain) or a stick (rommelpot, Low Countries) fixed to the centre of "
      "a skin over a pot, rubbed lengthwise with a wet hand. Stick-slip on the rod sets the skin's modes going: a "
      "grunting, rumbling drone on every stroke of the hand.",
      kind=("zambomba", "zambomba|rommelpot"), tune=(0.0, "Hz of the skin (0 = the kind's own)"),
      strokes=(4, "hand strokes (up or down)"), rate=(2.5, "strokes a second"), pressure=(1.0, "grip, 0.3..3"), seed=(0, "variation"))
def friction_drum(sr=DEFAULT_SR, vel=1.0, kind="zambomba", tune=0.0, strokes=4, rate=2.5, pressure=1.0, seed=0):
    f0, m, rod, speed, grip, xi = FRICTION_DRUMS[_choice(kind, tuple(FRICTION_DRUMS), "kind")]
    f0 = float(tune) if tune > 0 else f0
    rng = np.random.default_rng(seed)
    k, r = int(np.clip(strokes, 1, 32)), float(np.clip(rate, 0.3, 8.0))
    n = int((k / r + 0.1) * FS)
    t = np.arange(n) / FS
    stroke = np.sin(np.pi * r * t) * (t < k / r)            # the hand goes up and down: the speed reverses each stroke
    v = speed * (0.6 + 0.4 * vel) * stroke * _wander(n, rng, 0.2)
    fn = grip * float(np.clip(pressure, 0.3, 3.0)) * (0.3 + 0.7 * np.abs(stroke))
    freqs = f0 * np.array(J0_RATIOS)
    mob = 1.0 / (m * np.array(J0_MASS) + rod)
    o = _rub_engine(freqs, np.array([xi, 1.3 * xi, 1.6 * xi]), mob, np.array([1.0, 0.3, 0.15]), fn, v, rng, 0.02)
    y = F.lowpass(_to_sr(o["out"], sr), min(4000.0, 0.45 * sr), sr)
    return _out(y, sr, vel, 0.8, 0.03)


# ------------------------------------------------------------------------------------------------ roto-tom, tabla tarang
TURN_TENSION = 1.5     # head tension added per turn of the frame, in units of the tension at turn 0: an octave in two turns


def roto_hz(tune, turn):
    """f = tune sqrt(T / T0): the threaded frame stretches the head, the tension rising linearly with the turns."""
    return float(tune) * np.sqrt(1.0 + TURN_TENSION * np.maximum(turn, -0.6))


@drum("roto_tom", "Roto-tom: a shell-less tom on a threaded frame; turning the drum stretches the head, about an octave "
      "in two turns. `turn` is the frame's position at the hit, `turn_end` where it is turned to while it rings (glide).",
      tune=(180.0, "Hz at turn 0"), turn=(0.0, "turns of the frame at the hit (-0.5..2)"),
      turn_end=(None, "turns at the end of the note (glide); None = no turn"), decay=(0.4, "s"))
def roto_tom(sr=DEFAULT_SR, vel=1.0, tune=180.0, turn=0.0, turn_end=None, decay=0.4):
    a = float(np.clip(turn, -0.5, 2.0))
    f = roto_hz(tune, a)
    d = max(float(decay), 0.08)
    y = MembraneDrum(f, 0.13, damping=1.15 / d, air_coupling=0.1, bend=0.04).strike(
        d + 0.15, velocity=float(np.clip(vel, 0.05, 1.0)), position=0.3, stroke="tone", sr=sr, seed=31)
    if turn_end is not None:
        b = float(np.clip(turn_end, -0.5, 2.0))
        x = np.clip(np.arange(len(y)) / (d * sr), 0.0, 1.0)
        y = _warp(y, roto_hz(tune, a + (b - a) * x) / f)
    return _out(y, sr, vel, 0.85, 0.02)


@instrument("tabla_tarang", "Tabla tarang: a half circle of dayan tablas, each tuned to one note, played as a melody; the "
            "loaded head rings a harmonic series. `stroke` na (rim, ringing), tin (muted ring) or tun (open centre, "
            "fundamental).", family="drum", span=("G3", "G5"), stroke=("na", "na|tin|tun"), decay=(1.0, "ring-time scale"))
def tabla_tarang(freq, dur, sr=DEFAULT_SR, vel=1.0, stroke="na", decay=1.0):
    pos, t60, st = {"na": (0.72, 0.9, "tone"), "tin": (0.6, 0.35, "tone"), "tun": (0.15, 1.3, "bass")}[_choice(stroke, ("na", "tin", "tun"), "stroke")]
    t60 *= float(np.clip(decay, 0.2, 3.0)) * (370.0 / freq) ** 0.3
    ring = max(dur, 0.2) + t60
    y = MembraneDrum(float(freq), 0.16, damping=3.45 / t60, harmonic_loading=1.0, air_coupling=0.0, bend=0.0).strike(
        ring, velocity=float(np.clip(vel, 0.05, 1.0)), position=pos, stroke=st, sr=sr, seed=int(freq) % 997)
    y = F.lowpass(y, 3500.0, sr)
    return _out(y * _off(len(y), max(dur, 0.2) + 0.5 * t60, sr, 0.1), sr, vel, 0.8, 0.02)


# ------------------------------------------------------------------------------------------------ bullroarer, humming top
SPIN_RATIO = 0.4       # tip-speed ratio of an autorotating flat blade: pi f_spin width / airspeed


def bullroarer_hz(orbit=1.5, radius=1.5, width=0.05):
    """Tone of a bullroarer whirled at `orbit` rev/s on a radius m: the blade autorotates at f_s = SPIN_RATIO V / (pi w),
    V = 2 pi radius orbit, and the pressure pattern repeats twice per spin: f = 2 f_s."""
    return 2.0 * SPIN_RATIO * 2.0 * math.pi * radius * orbit / (math.pi * width)


@sfx("bullroarer", "Bullroarer (rhombe): a wooden slat whirled round on a cord. It spins about its own axis as it flies "
     "and roars at twice that spin, rising with the swing speed; the cord twists up until the slat stops and turns the "
     "other way (the roar breaks off and comes back), and the orbit sweeps it to and from the listener (Doppler, loudness).",
     orbit=(1.5, "turns a second of the swing (0.5-4)"), radius=(1.5, "m, cord plus arm (0.5-3)"),
     width=(0.05, "m, slat width (0.02-0.15): narrower = higher"), twist=(1.6, "s between reversals of the spin"),
     distance=(3.0, "m, listener from the centre of the swing, in its plane"), dur=(6.0, "s"), seed=(0, "variation"))
def bullroarer(sr=DEFAULT_SR, orbit=1.5, radius=1.5, width=0.05, twist=1.6, distance=3.0, dur=6.0, seed=0):
    rng = np.random.default_rng(seed)
    fo, R, w = float(np.clip(orbit, 0.5, 4.0)), float(np.clip(radius, 0.5, 3.0)), float(np.clip(width, 0.02, 0.15))
    D = max(float(distance), R + 0.5)
    n = samples(float(np.clip(dur, 0.5, 60.0)), sr)
    t = np.arange(n) / sr
    th = 2.0 * np.pi * fo * t
    r = np.sqrt(D * D + R * R - 2.0 * D * R * np.cos(th))
    doppler = 1.0 / (1.0 + np.gradient(r, 1.0 / sr) / C_AIR)
    spin = np.abs(np.sin(np.pi * t / max(float(twist), 0.3))) ** 0.35 * _wander_sr(n, sr, rng, 0.02)
    f = bullroarer_hz(fo, R, w) * spin * doppler
    ph = 2.0 * np.pi * np.cumsum(f) / sr
    y = sum(np.sin(k * ph + rng.uniform(0, 2 * np.pi)) * k ** -1.5 for k in range(1, 7))
    y = y + 0.3 * F.bandpass(rng.standard_normal(n), 3.0 * bullroarer_hz(fo, R, w), sr, 0.7)
    y = F.lowpass(y * spin ** 2 * (R / r), min(3000.0, 0.45 * sr), sr)
    return _out(y, sr, 1.0, 0.8, 0.05)


def _wander_sr(n, sr, rng, depth, rate=3.0):
    k = max(2, int(n / sr * rate) + 2)
    return 1.0 + depth * np.interp(np.linspace(0, k - 1, n), np.arange(k), rng.uniform(-1, 1, k))


def humming_top_hz(radius=0.06, slots=1, slot=(0.005, 0.03), wall=0.0005):
    """Helmholtz resonance of the top's body (a sphere of `radius` m) through `slots` slots of slot = (w, h) m in a wall:
    f = c / 2 pi sqrt(A / (V L)), A the open area, L = wall + 1.7 sqrt(a / pi) (end corrections) for each slot of area a."""
    a = slot[0] * slot[1]
    vol = 4.0 / 3.0 * math.pi * radius ** 3
    return C_AIR / (2.0 * math.pi) * math.sqrt(slots * a / (vol * (wall + 1.7 * math.sqrt(a / math.pi))))


TOP_LOCK = 2.5          # reduced velocity U / (f L) of the slot at which the grazing flow drives the cavity hardest


@sfx("humming_top", "Humming top (toupie ronflante): a hollow tin top pumped to spin; the air rushing past its slots blows the "
     "body's cavity like a bottle, a hum that swells and fades and drifts down as the top slows, wavering with each turn, "
     "until it stops.",
     radius=(0.06, "m, body radius (0.03-0.12): smaller = higher"), slots=(2, "slots round the body (1-8)"),
     spin=(14.0, "turns a second when pumped (4-30)"), dur=(8.0, "s until it stops"), seed=(0, "variation"))
def humming_top(sr=DEFAULT_SR, radius=0.06, slots=2, spin=14.0, dur=8.0, seed=0):
    rng = np.random.default_rng(seed)
    R, k = float(np.clip(radius, 0.03, 0.12)), int(np.clip(slots, 1, 8))
    T = float(np.clip(dur, 1.0, 60.0))
    n = samples(T + 0.3, sr)
    t = np.arange(n) / sr
    w0, tau = 2.0 * np.pi * float(np.clip(spin, 4.0, 30.0)), 0.6 * T        # air drag tau plus a constant tip friction a
    a = w0 / (tau * (math.exp(T / tau) - 1.0))
    omega = np.maximum((w0 + a * tau) * np.exp(-t / tau) - a * tau, 0.0)
    fh = humming_top_hz(R, k)
    ur = omega * R / (fh * 0.005)                                          # slot reduced velocity
    drive = (omega / w0) ** 2 * np.exp(-0.5 * (np.log(np.maximum(ur, 1e-6) / TOP_LOCK) / 0.6) ** 2)
    f = fh * (1.0 + 0.02 * np.tanh(np.log(np.maximum(ur, 1e-6) / TOP_LOCK)))   # the flow pulls the note a little
    rev = np.cumsum(omega) / sr
    ph = 2.0 * np.pi * np.cumsum(f) / sr
    y = (np.sin(ph) + 0.15 * np.sin(2 * ph + 1.0)) * drive * (1.0 + 0.25 * np.cos(k * rev))
    y = y + 0.5 * F.bandpass(rng.standard_normal(n), fh, sr, 12.0) * drive
    y = y + 0.05 * F.lowpass(rng.standard_normal(n), 300.0, sr) * (omega / w0)      # the point grinding on the floor
    return _out(F.lowpass(y, min(4000.0, 0.45 * sr), sr), sr, 1.0, 0.8, 0.1)


# ------------------------------------------------------------------------------------------------ body percussion
FLESH = {   # body Hz, body Q, skin Hz, contact ms, air-crack level
    "thigh": (180.0, 1.6, 750.0, 4.0, 0.5),
    "chest": (110.0, 3.0, 450.0, 6.0, 0.12),
}
BODY_LETTERS = {"c": "clap", "k": "cupped", "t": "thigh", "h": "chest", "s": "snap", "p": "stomp"}
BODY_PATTERNS = {
    "stomp_clap": "p---p---c-------",
    "hambone": "t-ht-ht-t-ht-h-c",
    "body_roll": "tthhttkcsc-sp-p-",
}


def _flesh(sr, kind, v, rng):
    """A flat hand on soft tissue: the tissue over the bone (or the rib cage over the lungs) rings once, heavily damped
    (T60 = 6.91 Q / (pi f)), the skin smacks higher, and the air squeezed out between hand and skin cracks."""
    fb, q, fsk, cms, crack = FLESH[kind]
    fb *= rng.uniform(0.95, 1.05)
    n = samples(0.25, sr)
    freqs = np.array([fb, 2.3 * fb, fsk])
    t60 = 6.91 * np.array([q, q, 2.0]) / (np.pi * freqs)
    y = _struck(freqs, t60, np.array([1.0, 0.35, 0.3]), n, sr, cms)
    m = samples(0.004, sr)
    c = F.bandpass(rng.standard_normal(m), 2200.0, sr, 0.8) * np.exp(-np.arange(m) / (0.0008 * sr))
    y[:m] += crack * v * c * np.max(np.abs(y)) / (np.max(np.abs(c)) + 1e-12)
    return y


def _body_one(sr, stroke, v, rng):
    if stroke in FLESH:
        y = _flesh(sr, stroke, v, rng)
    elif stroke in ("clap", "cupped"):
        from .creatures import handclap
        y = handclap(sr, cup=0.1 if stroke == "clap" else 0.9, seed=int(rng.integers(1 << 30)))
    else:
        y = _DRUMS[stroke]["fn"](sr, v)
    return y / (np.max(np.abs(y)) + 1e-12)


def body_events(steps, bpm):
    """[(time s, stroke, accent)] of a steps string (one 16th per letter, '-' rest, upper case accented) or a pattern name."""
    s = BODY_PATTERNS.get(str(steps), str(steps))
    step = 60.0 / float(bpm) / 4.0
    ev, i = [], 0
    for ch in s:
        if ch in " |":
            continue
        if ch.lower() in BODY_LETTERS:
            ev.append((i * step, BODY_LETTERS[ch.lower()], ch.isupper()))
        elif ch not in "-.":
            raise ValueError(f"body_percussion: unknown step {ch!r} ({' '.join(BODY_LETTERS)}, '-' rest, or one of {', '.join(BODY_PATTERNS)})")
        i += 1
    return ev


@drum("body_percussion", "Body percussion: thigh slap, chest pat, flat or cupped clap, finger snap and stomp, one `stroke` or a "
      "`steps` sequence, one 16th per letter at `bpm` (c clap, k cupped clap, t thigh, h chest, s snap, p stomp, '-' rest, "
      "upper case = accent) or a named pattern (stomp_clap, hambone, body_roll).",
      stroke=("thigh", "|".join(BODY_LETTERS.values())), steps=("", "letters or a pattern name; empty = one stroke"),
      bpm=(100.0, "tempo (16th notes)"), seed=(0, "variation"))
def body_percussion(sr=DEFAULT_SR, vel=1.0, stroke="thigh", steps="", bpm=100.0, seed=0):
    rng = np.random.default_rng(seed)
    v = float(np.clip(vel, 0.05, 1.0))
    if not steps:
        return _out(_body_one(sr, _choice(stroke, tuple(BODY_LETTERS.values()), "stroke"), v, rng), sr, vel, 0.85, 0.01)
    ev = body_events(steps, float(np.clip(bpm, 30.0, 300.0)))
    if not ev:
        raise ValueError("body_percussion: no stroke to play")
    hits = [(t, _body_one(sr, s, (1.0 if acc else 0.75) * v, rng), acc) for t, s, acc in ev]
    y = np.zeros(samples(ev[-1][0], sr) + max(len(h) for _, h, _ in hits) + 1)
    for t, h, acc in hits:
        _place(y, h, t, sr, 1.0 if acc else 0.75)
    return _out(y, sr, vel, 0.85, 0.01)
