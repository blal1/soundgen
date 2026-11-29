"""Daily life, the city, the weather and the ways of getting about: footwear and mobility aids, small sports, kitchen
machines, street machines, chiming clocks, weather on surfaces, water places, whole biomes and the vehicles the other
modules leave out. Each entry is a compact model built on the catalogue's kernels (contact, matter, foley, engines...).

Sources of every value: research/SOURCES.md, section daily_life. See tests/test_daily_life.py for what is measured.
"""
from __future__ import annotations

import math

import numpy as np

from . import contact as K
from . import filters as Flt
from . import foley as FO
from . import nature as N
from . import scenes as Sc
from .core import DEFAULT_SR
from .foley import P, _fin, _n, _nm, _put
from .household import _env, _fitz, _kind, _piezo, _z
from .instruments import render_note
from .notes import to_hz
from .physical import ambience as amb
from .physical import modal
from .sfx import REGISTRY, sfx

G = 9.81
C_AIR = 343.0


# ============================================================================================= helpers
def _s(name, **kw) -> np.ndarray:
    """A catalogue sfx rendered at the kernel rate, mono, unit peak."""
    return _z(REGISTRY[name]["fn"](sr=P, **kw))


def _rng(seed, salt=0):
    return np.random.default_rng([abs(int(seed)), 7300 + salt])


def _modes(x, freqs, t60, gains=None) -> np.ndarray:
    """Modes driven by x; t60 scalar or one per mode; modes above 0.45 P dropped."""
    f = np.asarray(freqs, float)
    t = np.broadcast_to(np.asarray(t60, float), f.shape)
    g = np.ones(len(f)) if gains is None else np.asarray(gains, float)
    k = f < 0.45 * P
    return modal.render_modes(np.asarray(x, float), modal.Modes(f[k], 6.91 / t[k], g[k], "vdd"))


def _ring(freqs, t60, gains=None, ms=0.3, dur=None) -> np.ndarray:
    """A struck set of modes: a Hann tap of ``ms`` into them."""
    n = _n(dur if dur else 5.0 * float(np.max(t60)))
    x = np.zeros(n)
    m = max(2, _n(ms * 1e-3))
    x[:m] = np.hanning(m)
    return _nm(_modes(x, freqs, t60, gains))


def _burst(rng, ms, lo, hi) -> np.ndarray:
    """A short band of noise, Hann windowed: slaps, puffs, splats."""
    m = max(8, _n(ms * 1e-3))
    return _nm(Flt.bandpass(rng.standard_normal(m), math.sqrt(lo * hi), P, max(0.3, math.sqrt(lo * hi) / (hi - lo))) * np.hanning(m))


def _sum(*parts) -> np.ndarray:
    """(signal, gain) pairs of any lengths, each at unit peak, added from their starts."""
    y = np.zeros(max(len(x) for x, _ in parts))
    for x, g in parts:
        y[:len(x)] += g * _z(x)
    return y


def _phase(f) -> np.ndarray:
    return 2.0 * np.pi * np.cumsum(f) / P


def _lay(n, events) -> np.ndarray:
    """events: (t s, signal, gain), each signal brought to unit peak."""
    y = np.zeros(n)
    for t, x, g in events:
        _put(y, _z(x), t, g)
    return y


def _bed(name, n, **kw) -> np.ndarray:
    """A sustained catalogue sfx fitted to n samples."""
    return _fitz(_s(name, dur=n / P + 0.05, **kw), n)


def _wander(rng, n, fc) -> np.ndarray:
    """Slow noise below fc Hz, zero mean, unit deviation: gusts, swaying."""
    x = amb.lop(amb.lop(rng.standard_normal(n), fc), fc)
    return (x - x.mean()) / (x.std() + 1e-12)


def _smooth(t, a, b) -> np.ndarray:
    u = np.clip((np.asarray(t, float) - a) / max(b - a, 1e-9), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


# ============================================================================================= footwear
FOOTWEAR = ("slippers", "flip_flops", "roller_skates", "crutches", "wheelchair", "stilts")
WALK_PACE = 105.0          # steps per minute
STEP_ONSET = 0.013         # s from the start of a one-step `footsteps` take to its contact
FLIP_HEEL_OFF = 0.35       # share of the gait cycle (two steps) at which the heel rises and the sole slaps back
SKATE_R = 0.029            # m, inline / quad skate wheel
SKATE_WHEELBASE = 0.25     # m between front and rear axle
SLAB = 1.5                 # m between sidewalk joints
WHEEL_R = 0.30             # m, wheelchair drive wheel
CASTER_R = 0.0635          # m, 5-inch caster
PUSH_HZ = 1.0              # rim pushes per second
CRUTCH_CYCLE = 1.2         # s, swing-through gait
CRUTCH_SWING = 0.5         # s from the tips to the foot
STILT_PACE = 70.0          # steps per minute


def flip_flop_times(steps: int, pace: float = WALK_PACE, t0: float = 0.1):
    """(heel strikes, sole slaps): the slap comes when the heel rises, FLIP_HEEL_OFF of the gait cycle after the strike."""
    T = 60.0 / pace
    heel = t0 + T * np.arange(int(steps))
    return heel, heel + FLIP_HEEL_OFF * 2.0 * T


def skate_joint_times(speed: float, dur: float, t0: float = 0.3):
    """Front and rear wheels over each slab joint: pairs SKATE_WHEELBASE / speed apart, one pair every SLAB / speed."""
    front = np.arange(t0, dur - 0.2, SLAB / speed)
    return front, front + SKATE_WHEELBASE / speed


def caster_period(speed: float) -> float:
    """s per turn of the caster: 2 pi r / v."""
    return 2.0 * math.pi * CASTER_R / speed


def _step(ground, shoe, weight, seed) -> np.ndarray:
    y = _s("footsteps", ground=ground, shoe=shoe, steps=1, weight=weight, seed=int(seed))
    return y[_n(STEP_ONSET):]


def _surface(ground) -> str:
    return "wood" if ground in ("wood", "hard_floor") else "concrete"


@sfx("footwear", "Footwear and mobility aids: slippers (soft felt sole, scuffed), flip_flops (heel strike, then the sole slapping back as the heel rises), "
     "roller_skates (wheels rolling, two clicks per sidewalk joint, pushes), crutches (two rubber tips, the swing, one foot), "
     "wheelchair (big wheels, a caster ticking once a turn, hands on the push rims), stilts (wooden pegs, slow and heavy, straps creaking).",
     kind=("slippers", " | ".join(FOOTWEAR)), steps=(6, "steps, pushes or crutch cycles"), speed=(0.0, "m/s for roller_skates and wheelchair (0 = 3.0 and 1.0)"),
     ground=("wood", "a ground of `footsteps` (wood, concrete, stone, marble, gravel...)"), seed=(0, "variation"))
def footwear(sr=DEFAULT_SR, kind="slippers", steps=6, speed=0.0, ground="wood", seed=0):
    k = _kind(kind, FOOTWEAR, "footwear")
    rng, s, st = _rng(seed), int(seed), int(np.clip(steps, 1, 40))
    T = 60.0 / WALK_PACE
    if k in ("slippers", "flip_flops"):
        heel, slap = flip_flop_times(st)
        n = _n(heel[-1] + 1.0)
        ev = []
        for i, t in enumerate(heel):
            if k == "slippers":
                ev.append((t, amb.lop(_step(ground, "barefoot", 0.8, s + i), 1200.0), 1.0))
                ev.append((t - 0.09, amb.lop(_s("cloth", kind="rustle", fabric="cotton", dur=0.12, rate=8.0, weight=0.5, seed=s + i), 4000.0), 0.3))
            else:
                ev.append((t, _step(ground, "barefoot", 0.9, s + i), 1.0))
                sl = _sum((_burst(rng, 2.5, 600.0, 6000.0), 1.0), (_ring([480.0, 1150.0, 2350.0], 0.025, [1.0, 0.6, 0.3]), 0.6))
                ev.append((slap[i], sl, 0.55))
        y = _lay(n, ev)
    elif k == "roller_skates":
        v = float(speed) if speed > 0 else 3.0
        d = 0.3 + st * 0.8 + 0.6
        n = _n(d)
        y = 0.6 * _fitz(K.roll(sr=P, dur=d, speed=v, radius=SKATE_R, roughness=0.6, material="polycarbonate", surface="concrete", surface_size=2.0, seed=s), n)
        y *= _env(n, (0.0, 0.0), (0.3, 1.0), (d - 0.4, 1.0), (d, 0.0))
        front, rear = skate_joint_times(v, d)
        click = _sum((K.impact(sr=P, material="polycarbonate", shape="circ_plate", size=0.06, velocity=1.5, hardness=0.9, modes=8, dur=0.06, seed=s), 1.0), (_ring([95.0, 210.0], 0.04), 0.5))
        ev = [(t, click, 0.8) for t in front] + [(t, click, 0.7) for t in rear]
        ev += [(0.3 + 0.8 * i, K.scrape(sr=P, dur=0.25, speed=1.5, force=0.6, roughness=0.6, material="stone", size=0.5, seed=s + i), 0.25) for i in range(st)]
        y += _lay(n, ev)
    elif k == "crutches":
        n = _n(0.1 + st * CRUTCH_CYCLE + 0.8)
        tip = _z(K.impact(sr=P, material="rubber", shape="bar", size=0.05, velocity=1.5, hardness=0.3, modes=6, dur=0.08, seed=s))
        tube = _z(K.impact(sr=P, material="aluminium", shape="bar", size=1.2, velocity=0.5, modes=10, dur=0.6, seed=s))
        ev = []
        for i in range(st):
            t = 0.1 + i * CRUTCH_CYCLE
            ev += [(t, tip, 0.8), (t + 0.012, tip, 0.7), (t, tube, 0.12), (t + CRUTCH_SWING, _step(ground, "default", 1.0, s + i), 1.0)]
        y = _lay(n, ev)
    elif k == "wheelchair":
        v = float(speed) if speed > 0 else 1.0
        d = 0.2 + st / PUSH_HZ + 0.6
        n = _n(d)
        t = np.arange(n) / P
        surf = _surface(ground)
        wheels = _fitz(K.roll(sr=P, dur=d, speed=v, radius=WHEEL_R, roughness=0.3, material="rubber", surface=surf, surface_size=2.0, seed=s), n)
        caster = _fitz(K.roll(sr=P, dur=d, speed=v, radius=CASTER_R, roughness=0.6, material="plastic", surface=surf, surface_size=1.0, seed=s + 1), n)
        surge = 0.85 + 0.15 * np.cos(2 * np.pi * PUSH_HZ * (t - 0.2))
        e = _env(n, (0.0, 0.0), (0.25, 1.0), (d - 0.3, 1.0), (d, 0.0))
        y = (0.7 * wheels + 0.35 * caster) * surge * e
        tick = _ring([4300.0, 6900.0, 9800.0], 0.01, [1.0, 0.6, 0.4])
        grab = amb.lop(_sum((_burst(rng, 3.0, 300.0, 3000.0), 1.0), (K.impact(sr=P, material="aluminium", shape="bar", size=0.6, velocity=0.6, modes=8, dur=0.3, seed=s), 0.3)), 3000.0)
        y += _lay(n, [(tc, tick, 0.5) for tc in np.arange(0.25, d - 0.3, caster_period(v))]
                  + [(0.2 + i / PUSH_HZ, grab, 0.5) for i in range(st)])
    else:
        Ts = 60.0 / STILT_PACE
        n = _n(0.1 + st * Ts + 0.9)
        peg = _z(K.impact(sr=P, material="wood", shape="bar", size=1.6, velocity=2.0, hardness=0.9, modes=16, dur=0.5, seed=s))
        ev = []
        for i in range(st):
            t = 0.1 + i * Ts
            ev += [(t, peg, 1.0), (t, _step(ground, "boot", 1.4, s + i), 0.6),
                   (t + 0.15, _s("creak", material="leather", force="pull", level=0.6, dur=0.3, seed=s + i), 0.2)]
        y = _lay(n, ev)
    return _fin(y, sr, 0.8, fade=0.005, tail=0.05)


# ============================================================================================= sport
SPORTS = ("ping_pong", "badminton", "punch_bag", "gloves", "fencing", "kick", "trampoline")
TT_E = math.sqrt(0.25 / 0.305)   # table tennis ball dropped from 305 mm rebounds 250 mm (mid of the allowed 240-260)
SHUTTLE_VT = 6.8                 # m/s terminal speed of a feather shuttle
SHUTTLE_V0 = 70.0                # m/s off a clear
SWISH_HZ_PER_MS = 45.0           # swish centre per m/s of shuttle speed
STEEL = (200e9, 7850.0)          # Pa, kg/m3
BLADE = (0.88, 0.004)            # m length, thickness of an epee blade
CANTILEVER = (1.8751, 4.6941, 7.8548, 10.9955)
KICK_T = 0.009                   # s foot-ball contact
FOOT_BALL = ((140.0, 1.0), (470.0, 0.5), (780.0, 0.3), (1150.0, 0.2))     # Hz, gain: ball cavity and shell
TRAMP_K = 5000.0                 # N/m, bed and springs
JUMPER = 60.0                    # kg


def table_bounce_times(height: float = 0.3, seed: int = 0):
    """Dropped ball: first impact at speed sqrt(2 g h), then intervals 2 e v / g shrinking by e each bounce."""
    v0 = math.sqrt(2.0 * G * height)
    t, v = K.bounce_schedule(first_interval=2.0 * TT_E * v0 / G, velocity=v0, factor=TT_E, t_min=0.006, n_max=80, seed=seed)
    return np.asarray(t, float), np.asarray(v, float)


def shuttle_speed(t, v0: float = SHUTTLE_V0) -> np.ndarray:
    """Quadratic drag alone: v = v0 / (1 + v0 g t / vt^2)."""
    return v0 / (1.0 + v0 * G * np.asarray(t, float) / SHUTTLE_VT ** 2)


def cantilever_modes(length: float, thickness: float, fmin: float = 800.0, fmax: float = 14000.0) -> np.ndarray:
    """Bending modes of a blade held at the guard: f = beta^2 / (2 pi L^2) sqrt(E / rho) h / sqrt(12)."""
    c = math.sqrt(STEEL[0] / STEEL[1]) * thickness / math.sqrt(12.0) / (2.0 * math.pi * length ** 2)
    beta = np.array(list(CANTILEVER) + [(2 * i - 1) * math.pi / 2.0 for i in range(5, 80)])
    f = beta ** 2 * c
    return f[(f >= fmin) & (f <= fmax)] if fmin > 0 else f


def half_sine(T: float) -> np.ndarray:
    m = max(4, _n(T))
    return np.sin(np.pi * np.arange(m) / m)


def trampoline_period(height: float) -> float:
    """Flight 2 sqrt(2 h / g) plus half an oscillation on the bed, pi sqrt(m / k)."""
    return 2.0 * math.sqrt(2.0 * height / G) + math.pi * math.sqrt(JUMPER / TRAMP_K)


@sfx("sport_hit", "Small sports: ping_pong (a ball dropped on the table, bounces closing by the restitution), badminton (string bed and the shuttle's swish dying as drag stops it), "
     "punch_bag (heavy bag thuds, chain jingle), gloves (pads: leather slap and air), fencing (blade clash with the blade's bending modes, then a scrape along it), "
     "kick (foot on a football, contact 9 ms), trampoline (landings: bed, springs, frame, at the flight plus bed period).",
     kind=("ping_pong", " | ".join(SPORTS)), height=(0.3, "m: ping_pong drop, trampoline jump (0.8 if left at 0.3)"),
     count=(3, "punches, exchanges, kicks or jumps"), speed=(0.0, "m/s badminton shuttle off the racket (0 = 70)"), seed=(0, "variation"))
def sport_hit(sr=DEFAULT_SR, kind="ping_pong", height=0.3, count=3, speed=0.0, seed=0):
    k = _kind(kind, SPORTS, "sport_hit")
    rng, s, c = _rng(seed, 1), int(seed), int(np.clip(count, 1, 20))
    if k == "ping_pong":
        times, vels = table_bounce_times(float(np.clip(height, 0.05, 2.0)), s)
        n = _n(0.05 + times[-1] + 0.3)
        takes = [_sum((K.impact(sr=P, material="mdf", shape="rect_plate", size=1.2, velocity=1.5, hardness=0.95, striker_mass=0.0027, modes=24, dur=0.12, seed=s + j), 1.0),
                      (_ring([5200.0, 7400.0], 0.01, [1.0, 0.5]), 0.4)) for j in range(3)]
        y = _lay(n, [])
        for i, (t, v) in enumerate(zip(times, vels)):
            _put(y, _z(takes[i % 3]), 0.05 + t, float(v / vels[0]))
    elif k == "badminton":
        v0 = float(speed) if speed > 0 else SHUTTLE_V0
        d = 1.4
        n = _n(d)
        t = np.arange(n) / P
        v = shuttle_speed(np.maximum(t - 0.05, 0.0), v0)
        fc = np.clip(SWISH_HZ_PER_MS * v, 250.0, 7000.0)
        sw = Flt.bandpass(rng.standard_normal(n), fc, P, 1.2) * (v / v0) ** 3 * (t > 0.05)
        hit = _sum((_ring([1050.0, 1720.0, 2600.0], 0.08, [1.0, 0.5, 0.3]), 1.0), (K.impact(sr=P, material="polycarbonate", shape="bar", size=0.67, velocity=2.0, modes=10, dur=0.2, seed=s), 0.5))
        y = 0.5 * _nm(sw) * _smooth(t, 0.05, 0.07)
        _put(y, _z(hit), 0.05, 1.0)
    elif k in ("punch_bag", "gloves"):
        gap = 0.6 if k == "punch_bag" else 0.28
        n = _n(0.1 + c * gap + 1.0)
        ev = []
        for i in range(c):
            t = 0.1 + i * gap
            if k == "punch_bag":
                ev += [(t, FO.thud(sr=P, body="sack", contact_ms=14.0, size=1.6, force=0.9, seed=s + i), 1.0), (t, _burst(rng, 6.0, 200.0, 3000.0), 0.4),
                       (t + 0.04, _s("chain", dur=0.5, pushes=1, weight=0.4, seed=s + i), 0.2)]
            else:
                ev += [(t, FO.thud(sr=P, body="sack", contact_ms=6.0, size=0.6, force=0.8, seed=s + i), 1.0), (t, _burst(rng, 4.0, 400.0, 5000.0), 0.6),
                       (t + 0.002, amb.lop(_burst(rng, 25.0, 60.0, 900.0), 900.0), 0.3)]
        if k == "punch_bag":
            ev.append((0.1 + c * gap, _s("creak", material="leather", force="sway", level=0.5, dur=0.8, seed=s), 0.15))
        y = _lay(n, ev)
    elif k == "fencing":
        a, b = cantilever_modes(*BLADE), cantilever_modes(BLADE[0] - 0.02, BLADE[1])
        ga, gb = 1.0 / np.sqrt(a / a[0]), 1.0 / np.sqrt(b / b[0])
        clash = _sum((_ring(a, 0.8, ga, ms=0.15, dur=1.0), 1.0), (_ring(b, 0.8, gb, ms=0.15, dur=1.0), 1.0))
        n = _n(0.05 + c * 0.6 + 1.0)
        ev = []
        for i in range(c):
            t = 0.05 + i * 0.6
            ev += [(t, clash, 1.0), (t + 0.1, K.scrape(sr=P, dur=0.28, speed=1.5, force=0.5, roughness=0.3, material="steel", size=0.9, seed=s + i), 0.35),
                   (t + 0.42, clash, 0.7)]
        y = _lay(n, ev)
    elif k == "kick":
        n = _n(0.1 + c * 0.9 + 0.5)
        hs = half_sine(KICK_T)
        x = np.zeros(_n(0.3))
        x[:len(hs)] = hs
        f, g = zip(*FOOT_BALL)
        ball = _nm(_modes(x, f, 0.06, g)) + 0.5 * _nm(np.gradient(x))
        ev = []
        for i in range(c):
            t = 0.1 + i * 0.9
            ev += [(t, ball, 1.0), (t, FO.thud(sr=P, body="crate", contact_ms=5.0, size=0.4, force=0.7, seed=s + i), 0.35), (t - 0.08, _burst(rng, 80.0, 1500.0, 6000.0), 0.08)]
        y = _lay(n, ev)
    else:
        h = float(height) if height != 0.3 else 0.8
        T = trampoline_period(float(np.clip(h, 0.1, 3.0)))
        n = _n(0.1 + c * T + 0.8)
        ev = []
        for i in range(c):
            t = 0.1 + i * T
            ev += [(t, FO.thud(sr=P, body="sack", contact_ms=40.0, size=2.0, force=0.9, seed=s + i), 1.0), (t, amb.lop(_burst(rng, 120.0, 40.0, 400.0), 300.0), 0.6),
                   (t + 0.15, _s("creak", material="iron", force="sway", level=0.5, dur=0.25, seed=s + i), 0.12)]
            ev += [(t + 0.02 + 0.03 * j, _s("spring", action="release", tension=0.4 + 0.1 * j, seed=s + 3 * i + j), 0.3) for j in range(3)]
        y = _lay(n, ev)
    return _fin(y, sr, 0.8, fade=0.003, tail=0.05)


# ============================================================================================= kitchen
KITCHEN = ("spin", "fridge_door", "espresso", "toaster", "fryer", "pressure_cooker")
SPIN_RPM = 1200.0          # drum, the measured 20 Hz
SPIN_PULLEY = 14.0         # motor turns per drum turn
CABINET_HZ = 4.5           # suspension resonance the drum passes through
FRY_TAU = 4.0              # s for the frying to fall to 1/e
ROCK_HZ = 2.5              # rocks per second of a weighted valve
VEND_DROP = 0.75           # m fall into the bin
DOOR_OPEN_S = 2.0


def spin_rpm(t, dur: float) -> np.ndarray:
    """Drum speed: a smooth ramp to SPIN_RPM over the first 75 % of the cycle."""
    return SPIN_RPM * _smooth(t, 0.0, 0.75 * dur)


def _pump_pulses(n, f, width, rng) -> np.ndarray:
    """Hann pulses at f Hz (a solenoid piston on half-wave mains)."""
    x = np.zeros(n)
    m = max(4, _n(width))
    for i in (np.arange(0.0, n / P, 1.0 / f) * P).astype(int):
        seg = x[i:i + m]
        seg += np.hanning(m)[:len(seg)] * (1.0 + 0.05 * rng.standard_normal())
    return x


@sfx("kitchen", "Kitchen and laundry machines the `appliance` family leaves out: spin (washing machine spin-up to 1200 rpm: motor whine, drum imbalance, the cabinet rattling through its resonance), "
     "fridge_door (seal letting go, bottles, the door shut and sucked tight), espresso (vibratory pump buzzing at the mains, the cup filling, the steam wand in milk), "
     "toaster (lever down, element ticks, the pop), fryer (basket in hot oil, the sizzle dying as the food dries), pressure_cooker (weighted valve rocking and hissing).",
     kind=("spin", " | ".join(KITCHEN)), mains=(50.0, "Hz: 50 | 60"), dur=(0.0, "s (0 = the kind's own: 12, 4, 14, 6, 10, 8)"), seed=(0, "variation"))
def kitchen(sr=DEFAULT_SR, kind="spin", mains=50.0, dur=0.0, seed=0):
    k = _kind(kind, KITCHEN, "kitchen")
    d = float(dur) if dur > 0 else {"spin": 12.0, "fridge_door": 4.0, "espresso": 14.0, "toaster": 6.0, "fryer": 10.0, "pressure_cooker": 8.0}[k]
    d = float(np.clip(d, 2.0, 120.0))
    m = float(np.clip(mains, 40.0, 70.0))
    rng, s, n = _rng(seed, 2), int(seed), _n(d)
    t = np.arange(n) / P
    if k == "spin":
        fd = spin_rpm(t, d) / 60.0
        pm, pd = _phase(fd * SPIN_PULLEY), _phase(fd)
        whine = sum(np.sin(h * pm) / h for h in (1, 2, 3, 4)) + 0.2 * np.sin(12 * pm)
        whine *= 0.2 + 0.8 * fd / fd[-1]
        unbal = amb.lop(rng.standard_normal(n), 300.0) * (0.5 + 0.5 * np.sin(pd)) ** 2 * np.sqrt(fd / fd[-1])
        rattle = _bed("shake", n, preset="rocks", energy=0.6, rate=30.0) * np.exp(-((fd - CABINET_HZ) / 1.2) ** 2)
        spray = amb.hip(rng.standard_normal(n), 2000.0) * (fd / fd[-1]) ** 2 * np.exp(-t / (0.5 * d))
        y = 0.5 * _nm(whine) + 0.6 * _nm(unbal) + 0.5 * rattle + 0.15 * _nm(spray)
        y *= _env(n, (0.0, 0.0), (0.3, 1.0), (d, 1.0))
    elif k == "fridge_door":
        t1 = 0.2 + DOOR_OPEN_S
        y = _lay(n, [(0.2, FO.thud(sr=P, body="box", contact_ms=20.0, size=1.2, force=0.4, seed=s), 0.6),
                     (0.21, _s("creak", material="leather", force="pull", level=0.4, dur=0.15, seed=s), 0.3),
                     (0.35, _s("shake", preset="mug", energy=0.3, rate=6.0, dur=0.4, seed=s), 0.3),
                     (0.4, _piezo(4000.0, [0.0], 0.003, 0.01), 0.1),
                     (t1 - 0.35, _s("whoosh", dur=0.4, low=150.0, high=900.0), 0.2),
                     (t1, FO.thud(sr=P, body="box", contact_ms=15.0, size=1.2, force=0.8, seed=s + 1), 1.0),
                     (t1 + 0.01, amb.lop(_burst(rng, 60.0, 40.0, 500.0), 400.0), 0.4),
                     (t1 + 0.02, _s("shake", preset="mug", energy=0.5, rate=10.0, dur=0.4, seed=s + 1), 0.35)])
    elif k == "espresso":
        tp, te = 0.3, 0.3 + 0.55 * d
        npump = _n(te - tp)
        tt = np.arange(npump) / P
        pres = 1.0 - np.exp(-tt / 1.5)
        pump = _modes(_pump_pulses(npump, m, 0.004, rng), [180.0, 420.0, 950.0, 2100.0], 0.05, [1.0, 0.7, 0.4, 0.2])
        pump = _nm(pump) * (1.0 - 0.4 * pres) * _env(npump, (0.0, 0.0), (0.05, 1.0), (tt[-1] - 0.1, 1.0), (tt[-1], 0.0))
        nflow = _n(te - tp - 3.0)
        flow = _fitz(_s("pour", dur=nflow / P, flow=0.15, fill_start=0.1, fill_end=0.5, height=0.1, radius=0.04, material="ceramic", seed=s), nflow) * _env(nflow, (0, 0), (0.5, 1), (nflow / P - 0.3, 1), (nflow / P, 0))
        nst = _n(d - te - 0.7)
        steam = _fitz(_s("steam", dur=nst / P, pressure=0.9, orifice=1.5, seed=s), nst) + 0.5 * _fitz(_s("babble", dur=nst / P, flow=0.8, size=0.6, seed=s), nst)
        steam *= _env(nst, (0, 0), (0.1, 1), (nst / P - 0.2, 1), (nst / P, 0))
        y = _lay(n, [(tp, pump, 1.0), (tp + 3.0, flow, 0.3), (te + 0.5, steam, 0.7)])
    elif k == "toaster":
        tpop = d - 1.0
        ticks = np.sort(rng.uniform(0.8, tpop - 0.2, int(2.0 * (tpop - 1.0))))
        tick = _ring([3100.0, 5300.0], 0.02, [1.0, 0.5])
        y = _lay(n, [(0.1, K.scrape(sr=P, dur=0.15, speed=0.8, force=0.5, roughness=0.3, material="steel", size=0.2, seed=s), 0.4),
                     (0.1, _s("spring", action="pull", tension=0.6, seed=s), 0.4),
                     (0.27, _s("solenoid", size=0.2, metal=0.6, seed=s), 0.7)]
                 + [(tk, tick, 0.05) for tk in ticks]
                 + [(tpop, _s("spring", action="release", tension=0.7, seed=s + 1), 0.6),
                    (tpop, _z(K.impact(sr=P, material="steel", shape="rect_plate", size=0.15, velocity=2.0, modes=16, dur=0.3, seed=s)), 1.0),
                    (tpop + 0.12, FO.thud(sr=P, body="crate", contact_ms=8.0, size=0.2, force=0.3, seed=s), 0.25),
                    (tpop + 0.2, FO.thud(sr=P, body="crate", contact_ms=8.0, size=0.2, force=0.2, seed=s + 1), 0.15)])
    elif k == "fryer":
        nz = _n(d - 0.4)
        siz = _fitz(_s("sizzle", dur=nz / P, intensity=0.95, spit=10.0, decay=FRY_TAU, hiss=0.6, seed=s), nz)
        oil = _fitz(_s("boil", dur=nz / P, intensity=0.3, size=0.2, seed=s), nz)
        y = _lay(n, [(0.2, K.impact(sr=P, material="steel", shape="bar", size=0.3, velocity=1.5, modes=12, dur=0.4, seed=s), 0.5),
                     (0.2, _s("shake", preset="coins", energy=0.4, rate=8.0, dur=0.3, seed=s), 0.2)])
        _put(y, siz, 0.4, 1.0)
        _put(y, oil, 0.4, 0.15)
    else:
        f = ROCK_HZ
        hiss = _bed("steam", n, pressure=0.75, orifice=2.0, seed=s)
        rock = np.where(t > 1.5, 0.15 + 0.85 * np.maximum(0.0, np.sin(2 * np.pi * f * (t - 1.5))) ** 2, 0.25 * _smooth(t, 0.0, 1.5))
        y = 0.8 * hiss * rock
        tick = _ring([2900.0, 5200.0, 7600.0], 0.05, [1.0, 0.6, 0.3])
        y += _lay(n, [(tk, tick, 0.25) for tk in np.arange(1.5 + 0.25 / f, d - 0.2, 1.0 / f)])
    return _fin(y, sr, 0.8, fade=0.01, tail=0.1)


# ============================================================================================= city
CITY = ("parking_meter", "vending_machine", "turnstile", "concrete_mixer", "crane", "garbage_truck", "street_sweeper")
MIXER_RPM = 12.0           # drum while mixing
MIXER_BLADES = 2
TURNSTILE_CLICKS = 12      # ratchet teeth over the 120 degrees of one passage
BROOM_RPM = 100.0
BROOM_ROWS = 4             # bristle rows round a gutter broom
ROPE_STRANDS = 6
ROPE_LAY = 7.0             # lay length in rope diameters


def rope_hum_hz(speed: float, diameter: float) -> float:
    """Strands passing a sheave: strands x v / lay."""
    return ROPE_STRANDS * speed / (ROPE_LAY * diameter)


def _rope_hum(v, diameter, rng) -> np.ndarray:
    """A wire rope over sheaves: noise combed by the strand rate, its harmonics falling."""
    f = ROPE_STRANDS * np.asarray(v, float) / (ROPE_LAY * diameter)
    ph = _phase(f)
    y = sum(np.sin(h * ph + rng.uniform(0, 2 * np.pi)) / h ** 1.5 for h in range(1, 7))
    return y * (1.0 + 0.3 * amb.lop(rng.standard_normal(len(f)), 20.0))


def turnstile_clicks(t0: float = 0.8, dur: float = 0.8):
    """Clicks at equal angles, the arm pushed with a sine speed profile: angle(t) = (1 - cos(pi u)) / 2."""
    u = np.arccos(1.0 - 2.0 * (np.arange(1, TURNSTILE_CLICKS + 1) - 0.5) / TURNSTILE_CLICKS) / np.pi
    return t0 + dur * u


@sfx("city_machine", "Street and site machines: parking_meter (keypad beeps, coins, the ticket printer and cutter), vending_machine (beeps, the spiral motor, the can falling 0.75 m into the bin), "
     "turnstile (validator beep, latch, ratchet clicks over 120 degrees, end stop), concrete_mixer (truck drum at 12 rpm: the aggregate surging twice a turn over the diesel), "
     "crane (hoist: warning horn, motor ramp, the rope humming over the sheaves, the steel creaking), garbage_truck (bin lifted, shaken twice, the compactor crushing), "
     "street_sweeper (gutter brooms at 100 rpm, vacuum fan, water spray, diesel).",
     kind=("parking_meter", " | ".join(CITY)), dur=(0.0, "s (0 = the kind's own)"), seed=(0, "variation"))
def city_machine(sr=DEFAULT_SR, kind="parking_meter", dur=0.0, seed=0):
    k = _kind(kind, CITY, "city_machine")
    d = float(dur) if dur > 0 else {"parking_meter": 5.2, "vending_machine": 4.2, "turnstile": 2.4, "concrete_mixer": 12.0, "crane": 8.0, "garbage_truck": 11.5, "street_sweeper": 8.0}[k]
    d = float(np.clip(d, 2.0, 60.0))
    rng, s, n = _rng(seed, 3), int(seed), _n(d)
    t = np.arange(n) / P
    if k == "parking_meter":
        coin = _z(K.impact(sr=P, material="bronze", shape="circ_plate", size=0.024, velocity=1.5, modes=12, dur=0.3, seed=s))
        box = _z(K.impact(sr=P, material="steel", shape="rect_plate", size=0.2, velocity=1.5, modes=16, dur=0.3, seed=s))
        npr = _n(1.6)
        tp = np.arange(npr) / P
        printer = (np.sin(2 * np.pi * 600.0 * tp) + 0.4 * np.sin(2 * np.pi * 1200.0 * tp)) * (0.7 + 0.3 * np.sign(np.sin(2 * np.pi * 75.0 * tp)))
        printer = 0.6 * _nm(printer) + 0.4 * _nm(amb.bp(rng.standard_normal(npr), 3000.0, 0.7))
        printer *= _env(npr, (0, 0), (0.05, 1), (1.55, 1), (1.6, 0))
        y = _lay(n, [(tb, _piezo(2900.0, [0.0], 0.08, 0.1), 0.5) for tb in (0.2, 0.55, 0.9)]
                 + [(tc, coin, 0.6) for tc in (1.4, 1.9)] + [(tc + 0.12, box, 0.4) for tc in (1.4, 1.9)]
                 + [(2.6, printer, 0.35), (4.3, _s("solenoid", size=0.3, metal=0.5, seed=s), 0.6),
                    (4.6, _piezo(2900.0, [0.0], 0.1, 0.12), 0.5), (4.75, _piezo(3600.0, [0.0], 0.15, 0.17), 0.5)])
    elif k == "vending_machine":
        t_on, t_rel = 0.8, 2.8
        h = VEND_DROP
        tl = t_rel + math.sqrt(2.0 * h / G)
        nm_ = _n(t_rel - t_on)
        motor = amb.lop(_fitz(_s("electric_motor", dur=nm_ / P, rpm=3000, load=0.7, seed=s), nm_), 2500.0) * _env(nm_, (0, 0), (0.05, 1), (nm_ / P - 0.03, 1), (nm_ / P, 0))
        can = _sum((K.impact(sr=P, material="steel", shape="rect_plate", size=0.5, velocity=math.sqrt(2 * G * h), modes=24, dur=0.5, seed=s), 1.0),
                   (K.impact(sr=P, material="aluminium", shape="circ_plate", size=0.066, velocity=2.0, modes=12, dur=0.3, seed=s), 0.5))
        hum = sum(np.sin(2 * np.pi * hh * 48.3 * t) / hh for hh in (1, 2, 3))
        y = 0.05 * _nm(hum) + _lay(n, [(0.2, _piezo(2500.0, [0.0, 0.15], 0.08, 0.25), 0.4), (t_on, motor, 0.5), (tl, can, 1.0),
                                       (tl + 0.01, FO.thud(sr=P, body="box", contact_ms=8.0, size=0.6, force=0.6, seed=s), 0.4)])
    elif k == "turnstile":
        click = _ring([2400.0, 4100.0, 6900.0], 0.015, [1.0, 0.6, 0.3])
        y = _lay(n, [(0.2, _piezo(1800.0, [0.0], 0.08, 0.09), 0.4), (0.3, _piezo(2400.0, [0.0], 0.1, 0.11), 0.4),
                     (0.5, _s("solenoid", size=0.6, metal=0.7, seed=s), 0.8)]
                 + [(tc, click, 0.45) for tc in turnstile_clicks()]
                 + [(1.65, _z(K.impact(sr=P, material="steel", shape="bar", size=0.5, velocity=1.5, modes=12, dur=0.4, seed=s)), 0.9),
                    (1.66, FO.thud(sr=P, body="box", contact_ms=10.0, size=0.8, force=0.5, seed=s), 0.5)])
    elif k == "concrete_mixer":
        fs_ = MIXER_BLADES * MIXER_RPM / 60.0
        g = ((1.0 + np.cos(2 * np.pi * fs_ * t)) / 2.0) ** 3
        gravel = _bed("shake", n, preset="gravel", energy=0.8, rate=40.0, seed=s)
        slosh = amb.lop(rng.standard_normal(n), 400.0)
        eng = amb.lop(_bed("diesel_engine", n, kind="diesel_i6_truck", rpm=1100.0, seed=s), 1500.0)
        hyd = _bed("hydraulic_pump", n, rpm=1100.0, seed=s)
        y = 0.8 * gravel * (0.25 + 0.75 * g) + 0.4 * _nm(slosh) * (0.3 + 0.7 * g) + 0.35 * eng + 0.1 * hyd
    elif k == "crane":
        v = 1.0 * _smooth(t, 0.8, 1.8) * (1.0 - _smooth(t, d - 1.5, d - 0.5))
        rope = _rope_hum(v, 0.016, rng) * v
        mot = _bed("electric_motor", n, rpm=1450, load=0.7, seed=s) * (0.2 + 0.8 * v)
        y = 0.5 * _nm(rope) + 0.4 * mot + _lay(n, [(0.1, _piezo(420.0, [0.0, 0.5], 0.3, 0.85), 0.5),
                                                   (2.5, _s("creak", material="iron", force="sway", level=0.6, dur=1.5, seed=s), 0.25),
                                                   (d - 1.0, _z(K.impact(sr=P, material="steel", shape="bar", size=1.5, velocity=1.0, modes=16, dur=1.0, seed=s)), 0.3)])
    elif k == "garbage_truck":
        eng = amb.lop(_bed("diesel_engine", n, kind="diesel_i6_truck", rpm=1200.0, seed=s), 1800.0)
        arm = _s("hydraulic_pump", kind="arm", dur=2.0, seed=s)
        pump = _s("hydraulic_pump", kind="pump", rpm=2200.0, dur=4.0, seed=s)
        bang = _z(K.impact(sr=P, material="plastic", shape="rect_plate", size=0.8, velocity=3.0, modes=24, dur=0.5, seed=s))
        crush = _lay(_n(4.0), [(0.2 + 0.6 * i, _s(("crumple", "crumple", "crumple", "smash")[i % 4], **[{"kind": "can"}, {"kind": "bottle"}, {"kind": "bag"}, {"material": "glass", "size": 0.1}][i % 4], seed=s + i), 0.6) for i in range(6)])
        y = 0.4 * eng + _lay(n, [(1.0, arm, 0.5), (4.0, arm, 0.4), (6.0, pump, 0.5), (6.0, crush, 0.7)]
                             + [(tb, bang, 1.0) for tb in GARBAGE_BANGS] + [(tb + 0.05, _s("crumple", kind="bag", dur=0.4, seed=s + 9), 0.4) for tb in GARBAGE_BANGS]
                             + [(10.0, _z(K.impact(sr=P, material="steel", shape="rect_plate", size=1.0, velocity=1.0, modes=16, dur=0.6, seed=s)), 0.5)])
    else:
        fb = BROOM_RPM / 60.0 * BROOM_ROWS
        broom = amb.bp(rng.standard_normal(n), 3500.0, 0.8) * (0.3 + 0.7 * (0.5 + 0.5 * np.sin(2 * np.pi * fb * t)) ** 2)
        fan = _bed("fan", n, rpm=2600, blades=10, seed=s)
        spray = amb.hip(rng.standard_normal(n), 5000.0)
        eng = amb.lop(_bed("diesel_engine", n, kind="diesel_i4", rpm=1800.0, seed=s), 1500.0)
        y = 0.8 * _nm(broom) + 0.3 * fan + 0.08 * _nm(spray) + 0.4 * eng + 0.3 * _bed("shake", n, preset="fine_gravel", energy=0.4, rate=20.0, seed=s)
    return _fin(y, sr, 0.8, fade=0.05, tail=0.2)


GARBAGE_BANGS = (3.2, 3.7)


# ============================================================================================= clocks
CLOCKS = ("westminster", "cuckoo", "grandfather")
QUARTER_BELLS = ("G#4", "F#4", "E4", "B3")
HOUR_BELL = "E3"
CHANGES = ((1, 2, 3, 4), (3, 1, 2, 4), (3, 2, 1, 3), (1, 3, 2, 4), (4, 2, 1, 3))
QUARTERS = {1: (0,), 2: (1, 2), 3: (3, 4, 0), 4: (1, 2, 3, 4)}
CHANGE_BEATS = (0, 1, 2, 3)      # three crotchets and a held note; a change lasts 6 beats
CUCKOO = ("F#5", "D#5")          # the two pipes, a minor third apart
CALL_S = 1.1
GONG_HZ = 150.0                  # coiled gong fundamental
STRIKE_BEATS = 3.0


def westminster_plan(quarter: int, hour: int = 0, beat: float = 0.6, t0: float = 0.1):
    """(time, note) of the quarter chimes, then the hour strokes on the hour bell when quarter is 4."""
    out = []
    t = t0
    for c in QUARTERS[int(quarter)]:
        out += [(t + b * beat, QUARTER_BELLS[i - 1]) for b, i in zip(CHANGE_BEATS, CHANGES[c])]
        t += 6 * beat
    if int(quarter) == 4:
        t += 2 * beat
        out += [(t + j * STRIKE_BEATS * beat, HOUR_BELL) for j in range(int(hour))]
    return out


def _coil_gong(dur=6.0) -> np.ndarray:
    f = GONG_HZ * np.array(CANTILEVER) ** 2 / CANTILEVER[0] ** 2
    return _ring(f, np.array([8.0, 3.0, 1.5, 0.8]), [1.0, 0.6, 0.3, 0.15], ms=0.5, dur=dur)


def _pipe(note, dur, seed) -> np.ndarray:
    """A stopped wooden pipe on a bellows puff: odd harmonics only (1/k^2), breath noise round the fundamental."""
    f = to_hz(note)
    n = _n(dur)
    t = np.arange(n) / P
    rng = _rng(seed, 8)
    tone = sum(np.sin(2 * np.pi * k * f * t) / k ** 2 for k in (1, 3, 5, 7))
    breath = 0.15 * _nm(amb.bp(rng.standard_normal(n), f, 3.0)) + 0.03 * _nm(amb.hip(rng.standard_normal(n), 2000.0))
    return _nm((_nm(tone) + breath) * _env(n, (0.0, 0.0), (0.03, 1.0), (0.6 * dur, 0.8), (dur, 0.0)))


@sfx("chime_clock", "Chiming clocks: westminster (the five changes of the Westminster quarters on four bells, the hour struck on a fifth), "
     "cuckoo (door, a high and a low stopped pipe per call, one call an hour, a gong wire and the ticking), grandfather (seconds pendulum, Westminster on rods, the hour on a coiled gong).",
     kind=("westminster", " | ".join(CLOCKS)), hour=(3, "hours struck, 0..12"), quarter=(4, "westminster, grandfather: 1 | 2 | 3 | 4 (4 = the hour)"),
     bells=("tubular_bell", "westminster: tubular_bell (rods, a hall clock) | church_bell (a tower)"), beat=(0.0, "s between chime notes (0 = 0.6, 1.0 for church bells)"), seed=(0, "variation"))
def chime_clock(sr=DEFAULT_SR, kind="westminster", hour=3, quarter=4, bells="tubular_bell", beat=0.0, seed=0):
    k = _kind(kind, CLOCKS, "chime_clock")
    s, hr, q = int(seed), int(np.clip(hour, 0, 12)), int(np.clip(quarter, 1, 4))
    if bells not in ("tubular_bell", "church_bell"):
        raise ValueError("bells must be tubular_bell or church_bell")
    if k == "cuckoo":
        hr = max(hr, 1)
        d = 0.5 + hr * CALL_S + 1.5
        n = _n(d)
        hi, lo, gong = _pipe(CUCKOO[0], 0.2, s), _pipe(CUCKOO[1], 0.4, s + 1), _coil_gong(1.5)
        clack = _z(K.impact(sr=P, material="wood", shape="rect_plate", size=0.08, velocity=1.5, modes=12, dur=0.15, seed=s))
        ev = [(0.2, clack, 0.6), (d - 1.2, clack, 0.5)]
        for j in range(hr):
            t = 0.5 + j * CALL_S
            ev += [(t, hi, 0.8), (t + 0.25, lo, 0.8), (t, gong, 0.25)]
        y = 0.25 * _fitz(_s("clock", size="mantle", dur=d, seed=s), n) + _lay(n, ev)
        return _fin(y, sr, 0.8, fade=0.005, tail=0.3)
    name = "tubular_bell" if k == "grandfather" else bells
    b = float(beat) if beat > 0 else (1.0 if name == "church_bell" else 0.6)
    plan = westminster_plan(q, hr if k == "westminster" else 0, b)
    d = plan[-1][0] + (4.0 if name == "church_bell" else 3.0)
    if k == "grandfather" and q == 4:
        strikes = [plan[-1][0] + 3.0 * b + j * 2.0 for j in range(hr)]
        d = (strikes[-1] if strikes else plan[-1][0]) + 4.0
    n = _n(d)
    kw = {"type": "hibbert", "tune": "strike"} if name == "church_bell" else {}
    y = np.zeros(n)
    takes = {}
    for t, note in plan:
        if note not in takes:
            takes[note] = _z(render_note(name, to_hz(note), 3.0 if note != HOUR_BELL else 5.0, sr=P, vel=0.8, **kw))
        _put(y, takes[note], t, 1.0 if note != HOUR_BELL else 1.2)
    if k == "grandfather":
        y = _nm(y) * 0.8 + 0.3 * _fitz(_s("clock", size="grandfather", dur=d, seed=s), n)
        if q == 4:
            g = _coil_gong()
            for t in strikes:
                _put(y, g, t, 0.9)
    return _fin(y, sr, 0.8, fade=0.005, tail=0.5)


# ============================================================================================= weather
WEATHER = ("sleet", "blizzard", "gutter", "tent", "car_roof")
TENT_HZ = 35.0             # flysheet fundamental
TENT_AREA = 4.0            # m2
CAR_AREA = 2.0             # m2 roof
DOWNPIPE = (3.0, 0.08)     # m length, diameter
SALTATION_POWER = 3.0      # snow grain flux ~ u^3


def _mm_h(intensity) -> float:
    lo, hi = N.RAIN_MM_H
    return lo * (hi / lo) ** float(np.clip(intensity, 0.0, 1.0))


def _drops_on(body, n, mm_h, area, pitch, seed) -> np.ndarray:
    """Drop by drop: Marshall-Palmer sizes at terminal speed, each its measured force pulse, through a modal body."""
    t, dmm = amb.rain_drops(n / P, _rng(seed, 4), mm_h, area)
    f = np.zeros(n)
    for ti, di in zip(t, dmm):
        x = N.drop_force(di, float(amb._v_term(di)), pitch=pitch)
        seg = f[int(ti * P):int(ti * P) + len(x)]
        seg += x[:len(seg)]
    return K.modal_bank(f, body, P, 0.5)[0], f


def downpipe_modes(length: float = DOWNPIPE[0], diameter: float = DOWNPIPE[1], count: int = 40) -> np.ndarray:
    """Open-open pipe: n c / (2 (L + 0.8 d))."""
    return np.arange(1, count + 1) * C_AIR / (2.0 * (length + 0.8 * diameter))


def snow_flux(wind: float) -> float:
    """Relative grain flux, wind^3 (10 m/s = 1)."""
    return (max(float(wind), 0.0) / 10.0) ** SALTATION_POWER


@sfx("weather", "Weather the `rain_on` surfaces leave out (tin roof = rain_on surface=toit): sleet (ice pellets ticking among water drops; ice = their share), "
     "blizzard (wind howl and gusts, snow grains hissing with a flux growing as wind^3), gutter (water running in the gutter, drips, the downpipe ringing at its open-pipe modes), "
     "tent (drops on a flysheet, drop by drop, low and soft), car_roof (drops on a steel roof heard from inside).",
     kind=("sleet", " | ".join(WEATHER)), intensity=(0.5, "0..1 (4..40 mm/h)"), wind=(15.0, "m/s, blizzard"), ice=(0.5, "0..1 share of ice pellets, sleet"),
     dur=(6.0, "s"), seed=(0, "variation"))
def weather(sr=DEFAULT_SR, kind="sleet", intensity=0.5, wind=15.0, ice=0.5, dur=6.0, seed=0):
    k = _kind(kind, WEATHER, "weather")
    d = float(np.clip(dur, 1.0, 60.0))
    rng, s, n = _rng(seed, 5), int(seed), _n(d)
    iy = float(np.clip(intensity, 0.0, 1.0))
    if k == "tent":
        b = K._make_body("rect_membrane", "plastic", 2.0, freq=TENT_HZ, modes=80, damping=0.02, seed=s, fmax=8000.0)
        y, f = _drops_on(b, n, _mm_h(iy), TENT_AREA, 40.0, s)
        y = _nm(y) + 0.15 * _nm(amb.hip(f, 2000.0))
    elif k == "car_roof":
        b = K._make_body("rect_plate", "steel", 1.3, modes=200, damping=0.02, seed=s, thickness=0.0008, fmax=12000.0)
        y, _ = _drops_on(b, n, _mm_h(iy), CAR_AREA, 5.0, s)
        y = amb.lop(amb.lop(y, 3500.0), 3500.0)
    elif k == "sleet":
        a = float(np.clip(ice, 0.0, 1.0))
        b = K._make_body("rect_plate", "wood", 2.0, modes=120, seed=s, fmax=12000.0)
        wet, _ = _drops_on(b, n, _mm_h(iy) * (1.0 - a) + 0.1, 2.0, 20.0, s)
        pel = _fitz(K.hail(sr=P, dur=d, rate=(60.0 + 400.0 * iy) * a + 1.0, size=3.0, hardness=1.0, body="rect_plate", material="wood", surface_size=2.0, bright=0.8, seed=s), n)
        y = (1.0 - a) * _nm(wet) + a * _nm(pel)
    elif k == "blizzard":
        u = float(np.clip(wind, 2.0, 40.0))
        gust = np.clip(1.0 + 0.4 * _wander(rng, n, 0.5), 0.2, 1.8)
        howl = _bed("wind_howl", n, gust=0.9, seed=s)
        wire = _bed("gust", n, through="wire", strength=float(np.clip(u / 30.0, 0.2, 1.0)), seed=s)
        grains = amb.lop(amb.hip(rng.standard_normal(n), 2500.0), 9000.0) * math.sqrt(snow_flux(u)) * gust
        y = 0.6 * howl * (u / 15.0) ** 1.5 + 0.3 * wire + 0.08 * grains
    else:
        run = _bed("babble", n, flow=0.3 + 0.5 * iy, size=0.7, seed=s)
        drips = _bed("drops", n, rate=3.0 + 6.0 * iy, size=0.5, seed=s)
        pipe = _modes(amb.lop(rng.standard_normal(n), 3000.0) * (0.6 + 0.4 * _bed("babble", n, flow=0.5, size=1.2, seed=s + 1)), downpipe_modes(), 0.15,
                      1.0 / np.arange(1, 41) ** 0.5)
        y = 0.5 * run + 0.4 * drips + 0.6 * _nm(pipe)
    return _fin(y, sr, 0.8, fade=0.05, tail=0.2)


# ============================================================================================= water places
WATERS = ("spring", "well", "canal", "harbour", "under_ice")
SPRING_R_MM = 1.5
PAWL_TEETH = 12
WINCH_D = 0.25             # m drum of a well winch
ECHO_GAIN = 0.45


def well_times(depth: float):
    """(splash heard, echo spacing) after the bucket is let go: free fall sqrt(2 h / g), the sound back up h / c, echoes 2 h / c."""
    return math.sqrt(2.0 * depth / G) + depth / C_AIR, 2.0 * depth / C_AIR


def flutter(x, delay: float, gain: float = ECHO_GAIN, count: int = 6) -> np.ndarray:
    """Echoes every ``delay`` s, each ``gain`` down and duller."""
    y = np.array(x, float)
    z = np.array(x, float)
    m = _n(delay)
    for i in range(1, count + 1):
        z = amb.lop(z, 6000.0) * gain
        y[i * m:] += z[:len(y) - i * m]
    return y


def through_ice(x, thickness: float) -> np.ndarray:
    """Mass law of the ice sheet into the air: transmission falls 6 dB per octave and as 1 / thickness."""
    return amb.lop(x, 40.0) * (0.05 / max(float(thickness), 0.01))


@sfx("water_place", "Water places: spring (trickle and bubbles welling up from the ground), well (bucket let go, the winch running, the splash after the fall and its echoes up the shaft, wound back up), "
     "canal (still water lapping stone walls, plops echoing between them, a far narrowboat), harbour (mooring lines and fenders creaking at each swell, lapping, a hull knock), "
     "under_ice (water running under a sheet of ice: muffled by its mass law, trapped air gulping, the ice ticking).",
     kind=("spring", " | ".join(WATERS)), depth=(15.0, "m, well"), width=(8.0, "m between canal walls"), swell=(8.0, "s, harbour"), ice=(0.1, "m ice thickness, under_ice"),
     dur=(10.0, "s"), seed=(0, "variation"))
def water_place(sr=DEFAULT_SR, kind="spring", depth=15.0, width=8.0, swell=8.0, ice=0.1, dur=10.0, seed=0):
    k = _kind(kind, WATERS, "water_place")
    d = float(np.clip(dur, 2.0, 60.0))
    rng, s = _rng(seed, 6), int(seed)
    if k == "well":
        h = float(np.clip(depth, 2.0, 80.0))
        tsp, echo = well_times(h)
        t0 = 0.5
        tf = math.sqrt(2.0 * h / G)
        tt = np.arange(0.0, tf, 1e-4)
        ang = 0.5 * G * tt ** 2 / (math.pi * WINCH_D) * PAWL_TEETH
        clicks = t0 + np.interp(np.arange(1, int(ang[-1])), ang, tt)
        d = max(d, t0 + tsp + 6.0)
        n = _n(d)
        click = _ring([2200.0, 3700.0], 0.02, [1.0, 0.5])
        splash = _z(_s("splash", size=0.6, seed=s))
        splash = flutter(np.pad(splash, (0, _n(8 * echo))), echo)
        up = t0 + tsp + 2.0
        crank = [(up + j * 1.0 / PAWL_TEETH * 2.0, click, 0.15) for j in range(int(PAWL_TEETH * (d - up - 0.5) / 2.0))]
        y = _lay(n, [(tc, click, 0.3) for tc in clicks] + [(t0 + tsp, splash, 1.0)] + crank
                 + [(up, _s("creak", material="rope", force="pull", level=0.6, dur=d - up - 0.3, seed=s), 0.3)])
        drip = flutter(np.pad(_bed("drops", _n(d - up - 0.5), rate=6.0, size=0.3, seed=s), (0, _n(4 * echo))), echo, count=3)
        _put(y, drip, up + h / C_AIR, 0.25)
    elif k == "spring":
        n = _n(d)
        y = 0.6 * _bed("babble", n, flow=0.25, size=0.6, seed=s) + 0.5 * _bed("bubbles", n, rate=8.0, size=SPRING_R_MM, spread=0.3, seed=s) \
            + 0.3 * _bed("drops", n, rate=1.5, size=0.3, seed=s)
    elif k == "canal":
        n = _n(d)
        plops = _lay(n, [(tp, _s("splash", size=0.1, seed=s + i), 1.0) for i, tp in enumerate(np.sort(rng.uniform(0.3, d - 1.0, max(1, int(d / 4)))))])
        boat = amb.lop(_bed("diesel_engine", n, rpm=800.0, seed=s), 400.0)
        y = 0.6 * _bed("lap", n, kind="quai", seed=s) * 0.5 + 0.5 * _nm(flutter(plops, 2.0 * float(np.clip(width, 2.0, 40.0)) / C_AIR)) + 0.12 * boat
    elif k == "harbour":
        n = _n(d)
        T = float(np.clip(swell, 3.0, 20.0))
        crest = np.arange(0.6, d - 1.0, T)
        ev = []
        for i, tc in enumerate(crest):
            ev += [(tc, _s("creak", material="rope", force="pull", level=0.85, dur=1.2, seed=s + i), 1.0),
                   (tc + 0.3, _s("squeak", surface="shoe", pressure=0.8, pitch=0.5, dur=0.6, seed=s + i), 0.3),
                   (tc + T / 2.0, FO.thud(sr=P, body="crate", contact_ms=20.0, size=2.0, force=0.4, seed=s + i), 0.25)]
        y = 0.25 * _bed("lap", n, kind="quai", seed=s) + _lay(n, ev)
    else:
        n = _n(d)
        water = _bed("babble", n, flow=0.8, size=1.2, seed=s) + 0.6 * _bed("gurgle", n, rate=1.5, size=0.7, seed=s)
        y = _nm(through_ice(water, float(np.clip(ice, 0.01, 1.0))))
        y += _lay(n, [(tc, _s("ice_crack", thickness=float(np.clip(ice, 0.01, 1.0)), dur=1.0, cracks=1, seed=s + i), 0.15)
                      for i, tc in enumerate(np.sort(rng.uniform(0.5, d - 1.5, max(1, int(d / 5)))))])
    return _fin(y, sr, 0.8, fade=0.05, tail=0.2)


# ============================================================================================= biomes
# The biome scenes are data: soundsynth/presets/biome_scene.toml (scene family), so `scene kind=` reaches them too.
BIOMES = ("savanna", "amazon", "mangrove", "coral_reef", "pack_ice", "boreal_forest", "rice_paddy", "oasis", "high_mountain")


@sfx("biome", "Whole biomes as scenes: savanna, amazon, mangrove, coral_reef, pack_ice, boreal_forest, rice_paddy, oasis, high_mountain; the bed of `scene` with the catalogue's voices "
     "of that place over it (also reachable as scene kind=...).",
     kind=("savanna", " | ".join(BIOMES)), dur=(20.0, "s"), density=(1.0, "x event rate"), loop=(0, "1 = seamless loop"), seed=(0, "variation"))
def biome(sr=DEFAULT_SR, kind="savanna", dur=20.0, density=1.0, loop=0, seed=0):
    k = _kind(kind, BIOMES, "biome")
    return Sc.build(k, sr=sr, dur=float(np.clip(dur, 2.0, 600.0)), seed=int(seed), density=float(density), loop=int(loop))["out"]


# ============================================================================================= vehicles
TRANSPORT = ("hovercraft", "rowing", "gondola", "kayak", "carriage", "combine", "cable_car", "chairlift", "monorail", "maglev", "reentry", "lunar_rover")
SPEEDS = {"hovercraft": 15.0, "rowing": 5.0, "gondola": 1.5, "kayak": 2.5, "carriage": 3.5, "combine": 1.5, "cable_car": 8.0, "chairlift": 2.5, "monorail": 15.0,
          "maglev": 100.0, "reentry": 7800.0, "lunar_rover": 2.5}
STROKES_MIN = {"rowing": 32.0, "gondola": 18.0, "kayak": 64.0}       # strokes per minute (kayak: both blades)
HOVER_PROP = (1800.0, 4)   # rpm, blades
COBBLE = 0.15              # m between cobble joints
THRESH = (900.0, 8)        # rpm, rasp bars of the threshing drum
KNIFE_SPM = 550.0          # cutterbar strokes per minute
WALKER_RPM = 200.0
SHEAVE_GAP = 0.5           # m between sheaves on a tower
SHEAVES = 8
CHAIR_GAP = 12.0           # m between chairs
ROPE_D = 0.04
BEAM_L = 25.0              # m monorail beam span
BOGIE = 1.5                # m between axles
POLE_PITCH = 0.258         # m, long-stator linear motor
AERO_V0 = 100.0            # m/s where the aero hiss is at its reference level
SCALE_H = 7200.0           # m, exponential atmosphere
RHO0 = 1.225
BALLISTIC = 290.0          # kg/m2, m / (Cd A)
ENTRY_GAMMA = 1.5          # degrees below horizontal
ENTRY_H = 120000.0
LRV = (0.818, 80.0)        # m wheel diameter, harmonic drive ratio


def stroke_times(kind: str, dur: float, t0: float = 0.2):
    return np.arange(t0, dur - 0.6, 60.0 / STROKES_MIN[kind])


def cobble_times(speed: float, dur: float, rng):
    """One wheel over cobbles: a joint every COBBLE m, jittered by a quarter of the gap."""
    base = np.arange(0.1, dur - 0.1, COBBLE / speed)
    return np.sort(base + rng.uniform(-0.25, 0.25, len(base)) * COBBLE / speed)


def maglev_hum_hz(speed: float) -> float:
    """Travelling field of the long stator: f = v / (2 tau)."""
    return speed / (2.0 * POLE_PITCH)


def reentry_profile(v0: float = SPEEDS["reentry"], beta: float = BALLISTIC, gamma_deg: float = ENTRY_GAMMA, h0: float = ENTRY_H, dt: float = 0.5):
    """Ballistic entry, constant flight-path angle: dv/dt = -rho v^2 / (2 beta) (gravity left out), dh/dt = -v sin(gamma).
    Returns t, h, v, q = rho v^2 / 2 down to 15 km or Mach 1."""
    sg = math.sin(math.radians(gamma_deg))
    t, h, v = [0.0], [h0], [v0]
    while h[-1] > 15000.0 and v[-1] > 300.0 and len(t) < 200000:
        rho = RHO0 * math.exp(-h[-1] / SCALE_H)
        v.append(v[-1] - rho * v[-1] ** 2 / (2.0 * beta) * dt)
        h.append(h[-1] - v[-1] * sg * dt)
        t.append(t[-1] + dt)
    h, v = np.array(h), np.array(v)
    return np.array(t), h, v, 0.5 * RHO0 * np.exp(-h / SCALE_H) * v ** 2


def peak_q_altitude(beta: float = BALLISTIC, gamma_deg: float = ENTRY_GAMMA) -> float:
    """Closed form of the same entry: q peaks where rho = beta sin(gamma) / H."""
    return SCALE_H * math.log(RHO0 * SCALE_H / (beta * math.sin(math.radians(gamma_deg))))


def lrv_whine_hz(speed: float) -> float:
    """Hub motor: wheel turns v / (pi D) times the harmonic drive ratio."""
    return speed / (math.pi * LRV[0]) * LRV[1]


def _paddle(kind, n, d, rng, s) -> np.ndarray:
    ev = []
    for i, ts in enumerate(stroke_times(kind, d)):
        if kind == "rowing":
            ev += [(ts, _s("splash", size=0.15, seed=s + i), 0.6), (ts, _z(K.impact(sr=P, material="steel", shape="bar", size=0.15, velocity=1.0, modes=8, dur=0.2, seed=s)), 0.35),
                   (ts + 0.7, _z(K.impact(sr=P, material="steel", shape="bar", size=0.15, velocity=0.8, modes=8, dur=0.2, seed=s + 1)), 0.25),
                   (ts + 0.75, K.roll(sr=P, dur=0.9, speed=0.8, radius=0.02, roughness=0.4, material="plastic", surface="aluminium", surface_size=0.8, seed=s + i), 0.2)]
        elif kind == "gondola":
            ev += [(ts, _s("creak", material="wood", force="pull", level=0.7, dur=1.4, seed=s + i), 0.5), (ts + 0.1, _bed("babble", _n(1.5), flow=0.4, size=1.3, seed=s + i), 0.4)]
        else:
            ev += [(ts, _s("splash", size=0.1, seed=s + i), 0.7), (ts + 0.35, _bed("drops", _n(0.5), rate=12.0, size=0.25, seed=s + i), 0.2)]
    return _lay(n, ev)


@sfx("transport", "Vehicles the other modules leave out: hovercraft (ducted props, lift fan, skirt spray), rowing / gondola / kayak (strokes: blade, oarlock or forcola, drips), "
     "carriage (trotting horse, iron-tyred wheels on cobbles, creaking body), combine (threshing drum, cutterbar knife, straw walkers, diesel), "
     "cable_car / chairlift (the rope humming at its strand rate, grips clacking over a tower's sheaves), monorail (rubber tyres, traction whine, beam joints), "
     "maglev (no wheels: the stator field's hum and the aero hiss), reentry (inside a ballistic entry: the roar following the dynamic pressure, structure creaks, thruster pops), "
     "lunar_rover (structure-borne only: hub motor whine, mesh tyres on regolith, the chassis).",
     kind=("hovercraft", " | ".join(TRANSPORT)), speed=(0.0, "m/s (0 = the kind's own)"), dur=(8.0, "s"), seed=(0, "variation"))
def transport(sr=DEFAULT_SR, kind="hovercraft", speed=0.0, dur=8.0, seed=0):
    k = _kind(kind, TRANSPORT, "transport")
    d = float(np.clip(dur, 2.0, 60.0))
    v = float(speed) if speed > 0 else SPEEDS[k]
    rng, s, n = _rng(seed, 7), int(seed), _n(d)
    t = np.arange(n) / P
    if k == "hovercraft":
        prop = _bed("propeller", n, rpm=HOVER_PROP[0], blades=HOVER_PROP[1], seed=s)
        lift = _bed("fan", n, rpm=2000, blades=12, seed=s)
        eng = amb.lop(_bed("diesel_engine", n, kind="diesel_i6_truck", rpm=1800.0, seed=s), 1200.0)
        spray = amb.bp(rng.standard_normal(n), 2500.0, 0.5) * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t) ** 2)
        y = 1.0 * prop + 0.35 * lift + 0.25 * eng + 0.15 * _nm(spray) * min(v / 15.0, 2.0)
    elif k in ("rowing", "gondola", "kayak"):
        y = _paddle(k, n, d, rng, s) + 0.25 * _bed("lap", n, kind="clapot" if k != "gondola" else "quai", seed=s)
    elif k == "carriage":
        hooves = _fitz(_s("footsteps", gait="trot", shoe="hoof", ground="cobblestone", speed=v, steps=int(d * 6), seed=s), n)
        hit = [_sum((K.impact(sr=P, material="wood", shape="bar", size=1.2, velocity=1.0, modes=12, dur=0.2, seed=s + j), 1.0),
                    (K.impact(sr=P, material="steel", shape="bar", size=0.3, velocity=0.6, modes=8, dur=0.2, seed=s + j), 0.4)) for j in range(3)]
        wheels = _lay(n, [(tc, hit[i % 3], 0.3 + 0.2 * rng.random()) for w in range(4) for i, tc in enumerate(cobble_times(v, d, rng))])
        y = 0.8 * hooves + 0.6 * _nm(wheels) + 0.2 * _bed("creak", n, material="iron", force="sway", level=0.5, seed=s) \
            + 0.06 * _bed("shake", n, preset="sleigh_bells", energy=0.3, rate=6.0, seed=s)
    elif k == "combine":
        eng = amb.lop(_bed("diesel_engine", n, kind="diesel_i6_truck", rpm=2100.0, seed=s), 2000.0)
        drum = sum(np.sin(h * _phase(np.full(n, THRESH[0] / 60.0 * THRESH[1])) + h) / h for h in (1, 2, 3)) * (1.0 + 0.3 * amb.lop(rng.standard_normal(n), 10.0))
        knife = _lay(n, [(tc, _ring([1800.0, 3300.0, 5100.0], 0.02, [1.0, 0.6, 0.4]), 0.5) for tc in np.arange(0.05, d - 0.05, 60.0 / KNIFE_SPM)])
        walk = _lay(n, [(tc, FO.thud(sr=P, body="box", contact_ms=12.0, size=1.5, force=0.5, seed=s), 0.4) for tc in np.arange(0.1, d - 0.1, 60.0 / WALKER_RPM)])
        crop = _bed("foliage", n, kind="herbe", seed=s)
        y = 0.5 * eng + 0.25 * _nm(drum) + 0.5 * knife + 0.4 * walk + 0.3 * crop
    elif k in ("cable_car", "chairlift"):
        hum = _rope_hum(np.full(n, v), ROPE_D, rng)
        wind = amb.bp(rng.standard_normal(n), 400.0, 0.5) * np.clip(1.0 + 0.4 * _wander(rng, n, 0.3), 0.2, 1.8)
        clack = _z(K.impact(sr=P, material="steel", shape="circ_plate", size=0.3, velocity=1.5, modes=16, dur=0.3, seed=s))
        if k == "chairlift":
            grips = np.arange(0.5, d - 1.0, CHAIR_GAP / v)
        else:
            grips = np.array([0.3 * d + j * 1.2 / v for j in range(4)])      # the carriage's roller bogies over the tower saddle
        ev = [(g + j * SHEAVE_GAP / v, clack, 0.6) for g in grips for j in range(SHEAVES)]
        y = 0.35 * _nm(hum) + 0.25 * _nm(wind) + _lay(n, ev) + 0.2 * _bed("creak", n, material="iron", force="sway", level=0.5, seed=s)
    elif k == "monorail":
        kmh = v * 3.6
        tyre = amb.lop(_bed("tyre_roll", n, kind="tyre_road", speed=kmh, seed=s), 2500.0)
        drive = _bed("traction_drive", n, speed=kmh, seed=s)
        thump = FO.thud(sr=P, body="box", contact_ms=10.0, size=2.0, force=0.6, seed=s)
        ev = [(tj + a * BOGIE / v, thump, 0.7) for tj in np.arange(0.4, d - 0.4, BEAM_L / v) for a in (0, 1)]
        y = 0.3 * tyre + 0.25 * drive + _lay(n, ev)
    elif k == "maglev":
        f = maglev_hum_hz(v)
        hum = sum(np.sin(2 * np.pi * h * f * t) / h ** 2 for h in (1, 2, 3))
        aero = amb.bp(rng.standard_normal(n), float(np.clip(15.0 * v, 300.0, 6000.0)), 0.4) * (v / AERO_V0) ** 3
        y = 0.6 * _nm(hum) + 0.6 * aero / max(1.0, (v / AERO_V0) ** 3) + 0.05 * _nm(amb.lop(rng.standard_normal(n), 200.0))
        y *= _env(n, (0, 0.3), (0.5 * d, 1.0), (d, 0.3))
    elif k == "reentry":
        tt, h, vv, q = reentry_profile(v)
        u = np.interp(t / d, np.linspace(0, 1, len(q)), q / q.max())
        roar = amb.lop(rng.standard_normal(n), 120.0 + 600.0 * u) * u
        buffet = amb.bp(rng.standard_normal(n), 60.0, 0.7) * u ** 2
        pops = [(tp, _burst(rng, 30.0, 80.0, 1200.0), 0.4) for tp in np.sort(rng.uniform(0.3, d - 0.5, max(2, int(d))))]
        creaks = [(tc, _s("creak", material="iron", force="sway", level=0.7, dur=0.8, seed=s + i), 0.2) for i, tc in enumerate(np.sort(rng.uniform(0.3 * d, 0.8 * d, 3)))]
        y = _nm(roar) + 0.5 * _nm(buffet) + _lay(n, pops + creaks)
    else:
        f = lrv_whine_hz(v)
        whine = sum(np.sin(2 * np.pi * h * f * t) / h for h in (1, 2, 3, 4)) * (1.0 + 0.2 * amb.lop(rng.standard_normal(n), 5.0))
        crunch = amb.lop(_bed("shake", n, preset="fine_gravel", energy=0.6, rate=30.0 * v, seed=s), 1500.0)
        bumps = _lay(n, [(tb, FO.thud(sr=P, body="box", contact_ms=15.0, size=1.0, force=0.5, seed=s + i), 0.6) for i, tb in enumerate(np.sort(rng.uniform(0.3, d - 0.5, int(d))))])
        y = amb.lop(amb.lop(0.4 * _nm(whine) + 0.6 * crunch + bumps, 2000.0), 2000.0)
        y = _modes(y, [38.0, 95.0, 210.0, 450.0], 0.3, [1.0, 0.8, 0.5, 0.3]) * 0.3 + y
    return _fin(y, sr, 0.8, fade=0.05, tail=0.2)
