"""Old industry, hospital machines, toys, fire leftovers and the rubber-tyred metro: foundry, sawmills, printing presses,
the loom, water and wind mills, the hand pump; MRI, CT, ultrasound, defibrillator; spinning top, yo-yo, baby rattle;
embers, gas deflagration, wood stove; Paris-style metro on tyres. Each entry is a compact model built on the
catalogue's kernels (contact, matter, foley, rail, road...), with the rate laws exposed as functions.

Sources of every value: research/SOURCES.md, section industry_misc. See tests/test_industry_misc.py for what is measured.
"""
from __future__ import annotations

import math

import numpy as np

from . import contact as K
from . import foley as FO
from .core import DEFAULT_SR
from .daily_life import (
    _bed,
    _burst,
    _lay,
    _modes,
    _phase,
    _ring,
    _rng,
    _s,
    _smooth,
    _wander,
)
from .foley import CATCH, ENDSTOP, RATCHET, P, _fin, _n, _nm, _put
from .household import _fitz, _kind, _piezo, _z
from .physical import ambience as amb
from .sfx import sfx
from .speech import render_speech

G = 9.81


def _ticks(n, times, parts, rng, gains=None) -> np.ndarray:
    """`_mclick` clusters at ``times``, each with its gain; the shared noise band-passed once per part."""
    nz = amb.hip(rng.uniform(-1.0, 1.0, n), 300.0)
    times = np.atleast_1d(np.asarray(times, float))
    g = np.ones(len(times)) if gains is None else np.asarray(gains, float)
    y = np.zeros(n)
    for f, q, dms in parts:
        band = amb.bp(nz, min(f, 0.45 * P), q)
        m = int((dms + 1.0) * 1e-3 * P) + 1
        dec = FO._sqdec(m, dms)
        for t0, gj in zip(times, g):
            i0 = int(t0 * P)
            k = min(m, n - i0)
            if i0 >= 0 and k > 0:
                y[i0:i0 + k] += gj * band[i0:i0 + k] * dec[:k]
    return y


def _tone(f, harmonics=(1.0,), phase=None) -> np.ndarray:
    """Harmonic series on a time-varying f (array), partials above 0.45 P dropped."""
    ph = _phase(f) if phase is None else phase
    fm = float(np.max(f))
    return sum(g * np.sin((k + 1) * ph) for k, g in enumerate(harmonics) if (k + 1) * fm < 0.45 * P)


# ============================================================================================= industry
INDUSTRY = ("foundry", "band_sawmill", "circular_sawmill", "platen_press", "rotary_press", "loom", "watermill", "windmill", "hand_pump")
POUR_AT = 1.5              # s, ladle tipped
POUR_KG = 30.0             # kg of iron in the mould
POUR_KGS = 6.0             # kg/s from a hand ladle
BAND_V = 45.0              # m/s band-saw blade speed
BAND_PITCH = 0.045         # m tooth pitch
CIRC = (600.0, 48)         # head-saw rpm, teeth
SAW_DROOP = 0.08           # blade speed lost in the cut
CUT = (1.5, 4.0)           # s: log reaches the blade, s in the cut
PLATEN_IPH = 3000.0        # impressions per hour
ROTARY_CPH = 36000.0       # copies per hour, one per cylinder turn
ROTARY_TEETH = 60          # cylinder gear
LOOM_PPM = 180.0           # picks per minute
LOOM_WIDTH = 1.5           # m between shuttle boxes
SHUTTLE_V = 12.0           # m/s
PICK_PHASE = 0.28          # of the crank turn after beat-up
WATERWHEEL = (6.0, 40)     # rpm, buckets
WATER_GEARS = (96, 24, 120, 24)   # pit wheel, wallower, great spur, stone nut
WIND_SAILS = (15.0, 4)     # rpm, sails
WIND_GEARS = (80, 30, 100, 24)    # brake wheel, wallower, great spur, stone nut
DAMSEL = 4                 # knocks of the hopper shoe per stone turn
PUMP_SPM = 50.0            # handle strokes per minute
PUMP_PRIME = 3             # dry strokes before water reaches the spout


def pour_window():
    """Start and end of the pour, s: mass / flow."""
    return POUR_AT, POUR_AT + POUR_KG / POUR_KGS


def tooth_hz(kind: str, droop: float = 0.0) -> float:
    """Tooth passing frequency of the saw, idle (droop 0) or in the cut: band v / pitch, circular rpm teeth / 60."""
    f = BAND_V / BAND_PITCH if kind == "band_sawmill" else CIRC[0] * CIRC[1] / 60.0
    return f * (1.0 - droop)


def loom_times(dur: float, ppm: float = LOOM_PPM):
    """Beat-up, pick and shuttle arrival times: one pick per crank turn, arrival = pick + width / shuttle speed."""
    T = 60.0 / ppm
    beat = np.arange(0.2, dur - 0.5, T)
    pick = beat + PICK_PHASE * T
    return beat, pick, pick + LOOM_WIDTH / SHUTTLE_V


def mill_rates(kind: str, rpm: float = 0.0):
    """(drive rpm, bucket or sail passes /s, first mesh knocks /s, stone rpm, damsel knocks /s)."""
    r = rpm or (WATERWHEEL[0] if kind == "watermill" else WIND_SAILS[0])
    blades = WATERWHEEL[1] if kind == "watermill" else WIND_SAILS[1]
    a, b, c, d = WATER_GEARS if kind == "watermill" else WIND_GEARS
    stone = r * a / b * c / d
    return r, blades * r / 60.0, a * r / 60.0, stone, DAMSEL * stone / 60.0


def pump_strokes(dur: float, spm: float = PUMP_SPM):
    """Start of each cycle, s; the spout gushes in the first half of a cycle once primed."""
    return np.arange(0.3, dur - 0.6, 60.0 / spm)


def _foundry(n, d, rng, s):
    t0, t1 = pour_window()
    t = np.arange(n) / P
    g = _smooth(t, t0, t0 + 0.3) * (1.0 - _smooth(t, t1 - 0.2, t1 + 0.2))
    roar = _bed("flame", n, kind="gas_burner", seed=s)
    blower = _bed("fan", n, rpm=2900, blades=11, seed=s)
    sizzle = _bed("sizzle", n, intensity=0.9, spit=14.0, hiss=0.6, seed=s) * g
    stream = amb.lop(amb.bp(rng.standard_normal(n), 220.0, 0.7) * (1.0 + 0.5 * _wander(rng, n, 6.0)), 900.0) * g
    spat = _ticks(n, np.sort(rng.uniform(t0, t1, int(25 * (t1 - t0)))), CATCH, rng, rng.uniform(0.2, 1.0, int(25 * (t1 - t0))))
    tip = _z(K.impact(sr=P, material="steel", shape="bar", size=0.8, velocity=1.0, modes=10, dur=0.4, seed=s))
    return 0.35 * roar + 0.15 * blower + 0.6 * sizzle + 0.4 * _nm(stream) + 0.25 * _nm(spat) + _lay(n, [(t0 - 0.4, tip, 0.4)])


def _sawmill(k, n, d, rng, s):
    t = np.arange(n) / P
    a, b = CUT[0], min(CUT[0] + CUT[1], d - 1.0)
    cut = _smooth(t, a, a + 0.15) * (1.0 - _smooth(t, b, b + 0.3))
    f = tooth_hz(k) * (1.0 - SAW_DROOP * amb.lop(cut, 3.0))
    whine = _tone(f, (1.0, 0.35, 0.15)) * (0.5 + 0.5 * cut)
    bite = _tone(f, tuple(1.0 / h for h in range(1, 9))) * cut          # teeth striking the wood: rich in harmonics
    scream = _z(K.scrape(sr=P, dur=d, speed=3.0, force=1.0, roughness=0.9, material="wood", size=0.8, seed=s))
    motor = _bed("electric_motor", n, rpm=1480, load=0.5, seed=s)
    carriage = _bed("rumble", n, fmin=30.0, fmax=110.0, seed=s) * (0.3 + 0.7 * cut)
    dog = _z(K.impact(sr=P, material="steel", shape="bar", size=0.6, velocity=2.0, modes=12, dur=0.3, seed=s))
    return 0.4 * whine + 0.3 * _nm(bite) + 0.5 * scream * cut + 0.25 * motor + 0.3 * carriage + _lay(n, [(0.3, dog, 0.6), (a - 0.4, dog, 0.4)])


def _press(k, n, d, rate, rng, s):
    if k == "platen_press":
        T = 3600.0 / (rate or PLATEN_IPH)
        clack = _z(K.impact(sr=P, material="steel", shape="rect_plate", size=0.5, velocity=2.5, modes=16, dur=0.3, seed=s))
        arm = FO.thud(sr=P, body="box", contact_ms=8.0, size=1.2, force=0.6, seed=s)
        ev = []
        for j, tc in enumerate(np.arange(0.2, d - 0.4, T)):
            ev += [(tc, clack, 1.0), (tc + 0.45 * T, arm, 0.4), (tc + 0.6 * T, _burst(rng, 60.0, 1500.0, 5000.0), 0.15)]
        rollers = _bed("roll", n, speed=0.4, radius=0.03, material="rubber", surface="steel", seed=s)
        return _lay(n, ev) + 0.2 * _bed("electric_motor", n, rpm=1400, load=0.4, seed=s) + 0.2 * rollers
    rps = (rate or ROTARY_CPH) / 3600.0
    mesh = _tone(np.full(n, rps * ROTARY_TEETH), (1.0, 0.4, 0.2))
    knife = _ring([900.0, 2100.0, 3400.0], 0.03, [1.0, 0.6, 0.4], ms=0.5)
    folder = _lay(n, [(tc, knife, 0.6) for tc in np.arange(0.1, d - 0.1, 1.0 / rps)])
    web = amb.bp(rng.standard_normal(n), 1800.0, 0.5) * (1.0 + 0.3 * _wander(rng, n, 20.0))
    return 0.3 * _nm(mesh) + folder + 0.3 * _nm(web) + 0.4 * _bed("rumble", n, fmin=40.0, fmax=160.0, seed=s)


def _loom(n, d, rate, rng, s):
    beat, pick, arrive = loom_times(d, rate or LOOM_PPM)
    reed = FO.thud(sr=P, body="box", contact_ms=6.0, size=1.0, force=0.8, seed=s)
    crack = _z(K.impact(sr=P, material="wood", shape="bar", size=0.4, velocity=4.0, hardness=0.9, modes=12, dur=0.15, seed=s))
    box = FO.thud(sr=P, body="box", contact_ms=4.0, size=0.6, force=0.7, seed=s + 1)
    ev = [(t, reed, 0.9) for t in beat] + [(t, crack, 1.0) for t in pick] + [(t, box, 0.7) for t in arrive]
    return _lay(n, ev) + 0.15 * _bed("gears", n, rpm=rate or LOOM_PPM, driver_teeth=20, driven_teeth=40, seed=s)


def _mill(k, n, d, rate, rng, s):
    _, passes, mesh, stone, damsel = mill_rates(k, rate)
    t = np.arange(n) / P
    knock = _z(K.impact(sr=P, material="wood", shape="bar", size=0.5, velocity=1.5, modes=10, dur=0.15, seed=s))
    cogs = _lay(n, [(tc, knock, rng.uniform(0.6, 1.0)) for tc in np.arange(0.05, d - 0.1, 1.0 / mesh)])
    shoe = _lay(n, [(tc, knock, 0.35) for tc in np.arange(0.07, d - 0.1, 1.0 / damsel)])
    grind = amb.lop(_bed("rumble", n, fmin=25.0, fmax=120.0, seed=s), 300.0) * (1.0 + 0.3 * np.sin(2 * np.pi * stone / 60.0 * t))
    grain = amb.bp(rng.standard_normal(n), 2500.0, 0.6) * (0.6 + 0.4 * np.sin(2 * np.pi * stone / 60.0 * t) ** 2)
    pulse = np.sin(np.pi * passes * t) ** 4                     # one swell per bucket or sail
    if k == "watermill":
        drive = amb.bp(rng.standard_normal(n), 600.0, 0.4) * (0.6 + 0.4 * pulse) + 0.5 * _bed("bubbles", n, rate=40.0, size=5.0, seed=s) * pulse
    else:
        drive = amb.bp(rng.standard_normal(n), 350.0, 0.6) * pulse + 0.3 * _bed("wind", n, seed=s)
        drive = drive + 0.3 * _bed("creak", n, material="wood", force="sway", level=0.6, seed=s)
    return 0.6 * _nm(drive) + 0.5 * cogs + 0.2 * shoe + 0.5 * _nm(grind) + 0.1 * _nm(grain)


def _hand_pump(n, d, rate, rng, s):
    T = 60.0 / (rate or PUMP_SPM)
    t = np.arange(n) / P
    starts = pump_strokes(d, rate or PUMP_SPM)
    speed = np.abs(np.sin(2 * np.pi * t / T)) * (t > starts[0]) * (t < starts[-1] + T)
    creak = amb.creak(np.clip(0.35 + 0.6 * speed, 0.0, 1.0) * (speed > 0.05), rng, material="iron", size=1.0)
    valve = _ticks(n, np.concatenate([starts, starts + 0.5 * T]), ENDSTOP, rng)
    wet = np.zeros(n)
    for j, t0 in enumerate(starts):
        if j >= PUMP_PRIME:
            wet += _smooth(t, t0 + 0.05, t0 + 0.12) * (1.0 - _smooth(t, t0 + 0.4 * T, t0 + 0.55 * T))
    gush = (amb.lop(rng.standard_normal(n), 1800.0) + 0.6 * _bed("bubbles", n, rate=80.0, size=4.0, seed=s)) * wet
    gush = _modes(gush, [180.0, 410.0, 690.0], 0.08, [1.0, 0.6, 0.4]) + 0.5 * gush      # into the bucket
    dry = np.zeros(n)
    for t0 in starts[:PUMP_PRIME]:
        _put(dry, _s("air_leak", dur=0.3, pressure=0.3, orifice=3.0, seed=s), t0 + 0.1, 0.5)
    return 0.4 * _nm(creak) + 0.5 * _nm(valve) + 0.8 * _nm(gush) + 0.3 * dry


@sfx("industry", "Old industry (see also `industrial`, `power_tool`, `pump`): foundry (furnace burner and blower, the ladle pour: stream, sizzle and spatter "
     "lasting mass / flow), band_sawmill / circular_sawmill (tooth passing at v / pitch or rpm x teeth / 60, dropping 8 % in the log, "
     "the teeth biting, carriage), platen_press (clack per impression) / rotary_press (cylinder gear mesh, folder knife per copy, the web), "
     "loom (beat-up, picking stick, shuttle landing width / speed later), watermill / windmill (buckets or sails, wooden cogs at teeth x rpm / 60, "
     "millstones and the hopper shoe), hand_pump (iron pivot creak, valve clacks, dry strokes, then a gush per stroke).",
     kind=("foundry", " | ".join(INDUSTRY)), rate=(0.0, "presses: impressions or copies per hour; loom: picks / min; mills: wheel or sail rpm; pump: strokes / min (0 = own)"),
     dur=(8.0, "s"), seed=(0, "variation"))
def industry(sr=DEFAULT_SR, kind="foundry", rate=0.0, dur=8.0, seed=0):
    k = _kind(kind, INDUSTRY, "industry")
    d = float(np.clip(dur, 3.0 if k in ("foundry", "band_sawmill", "circular_sawmill") else 2.0, 60.0))
    if k == "foundry":
        d = max(d, pour_window()[1] + 1.0)
    rng, s, n, r = _rng(seed, 11), int(seed), _n(d), max(float(rate), 0.0)
    if k == "foundry":
        y = _foundry(n, d, rng, s)
    elif k.endswith("sawmill"):
        y = _sawmill(k, n, d, rng, s)
    elif k.endswith("press"):
        y = _press(k, n, d, r, rng, s)
    elif k == "loom":
        y = _loom(n, d, r, rng, s)
    elif k in ("watermill", "windmill"):
        y = _mill(k, n, d, r, rng, s)
    else:
        y = _hand_pump(n, d, r, rng, s)
    return _fin(y, sr, 0.8, fade=0.05, tail=0.2)


# ============================================================================================= medical
MEDICAL_DEVICES = ("mri", "ct_scanner", "ultrasound", "defibrillator")
MRI_SEQ = {          # TR s, lobes per TR as (start of TR fraction, length s, amplitude), echo spacing s of a readout train (0 = none)
    "spin_echo": (0.5, ((0.0, 0.004, 1.0), (0.012, 0.003, 0.6), (0.03, 0.008, 0.8)), 0.0),
    "gradient_echo": (0.008, ((0.0, 0.001, 1.0), (0.3, 0.0015, 0.7), (0.55, 0.002, 0.9)), 0.0),
    "epi": (0.08, ((0.0, 0.002, 0.8),), 0.0005),
    "diffusion": (0.1, ((0.0, 0.02, 1.0), (0.3, 0.02, -1.0)), 0.0005),
}
EPI_LOBES = 64
MRI_MODES = ((600.0, 1400.0, 2300.0, 3100.0), 0.012, (1.0, 0.8, 0.5, 0.3))   # Hz, t60 s, gains of the gradient coil
COLDHEAD_HZ = 1.2          # helium cold-head cycles per second
CT_ROT_S = 0.5             # s per gantry turn
CT_ANODE_RPM = 9000.0
CT_SPIN = (2.5, 2.0)       # s spin-up, s spin-down
US_PROBE = 3.5e6           # Hz
US_C = 1540.0              # m/s in tissue
US_ANGLE = 60.0            # degrees beam to flow
US_V = (0.8, 0.2)          # m/s peak systolic, end diastolic
US_FAN = (2400.0, 7)       # rpm, blades
HEART_BPM = 72.0
DEFIB_CHARGE_S = 5.0       # s to full energy
DEFIB_HZ = (600.0, 3200.0) # converter whine, empty and full


def doppler_hz(v: float, f0: float = US_PROBE, angle: float = US_ANGLE, c: float = US_C) -> float:
    """Doppler shift 2 f0 v cos(angle) / c."""
    return 2.0 * f0 * v * math.cos(math.radians(angle)) / c


def flow_velocity(t, bpm: float = HEART_BPM):
    """Arterial velocity over the cardiac cycle: a systolic peak 0.1 s into the beat, a falling diastolic floor."""
    T = 60.0 / bpm
    ph = np.mod(np.asarray(t, float), T)
    return US_V[1] * (1.0 - 0.4 * ph / T) + (US_V[0] - US_V[1]) * np.exp(-0.5 * ((ph - 0.1) / 0.035) ** 2)


def defib_whine_hz(t, charge: float = DEFIB_CHARGE_S):
    """Constant-power charge: E = P t so V ~ sqrt(t); the converter whine follows V."""
    u = np.sqrt(np.clip(np.asarray(t, float) / charge, 0.0, 1.0))
    return DEFIB_HZ[0] + (DEFIB_HZ[1] - DEFIB_HZ[0]) * u


def mri_gradient(seq: str, n: int, tr: float = 0.0) -> np.ndarray:
    """Gradient current of a sequence: trapezoid lobes per TR (rise a quarter of the lobe), plus an EPI readout train of
    alternating lobes at the echo spacing (fundamental 1 / (2 esp))."""
    TR, lobes, esp = MRI_SEQ[seq]
    TR = tr or TR
    g = np.zeros(n)
    for t0 in np.arange(0.05, n / P - 0.05, TR):
        for frac, ln, a in lobes:
            m = max(4, _n(ln))
            r = max(1, m // 4)
            lobe = np.minimum(1.0, np.minimum(np.arange(m) + 1, m - np.arange(m)) / r) * a
            _put(g, lobe, t0 + frac * TR)
        if esp:
            m = _n(esp)
            tr_ = np.concatenate([np.minimum(1.0, np.minimum(np.arange(m) + 1, m - np.arange(m)) / max(1, m // 6)) * (1 if i % 2 == 0 else -1)
                                  for i in range(EPI_LOBES)])
            _put(g, tr_, t0 + (0.6 if seq == "diffusion" else 0.1) * TR)
    return g


def ct_rotation_hz(t, d: float):
    """Gantry turns per second: smooth spin-up, plateau at 1 / CT_ROT_S, spin-down at the end."""
    return (_smooth(t, 0.3, 0.3 + CT_SPIN[0]) * (1.0 - _smooth(t, d - CT_SPIN[1] - 0.3, d - 0.3))) / CT_ROT_S


def _mri(n, d, seq, rate, rng, s):
    g = mri_gradient(seq, n, 1.0 / rate if rate > 0 else 0.0)
    f, t60, gains = MRI_MODES
    y = _modes(np.diff(g, prepend=0.0), f, t60, gains) + 0.3 * amb.bp(np.diff(g, prepend=0.0), 1000.0, 0.7)
    cold = _lay(n, [(tc, _burst(rng, 120.0, 300.0, 2500.0), 0.08) for tc in np.arange(0.2, d - 0.2, 1.0 / COLDHEAD_HZ)])
    return _nm(y) + cold + 0.02 * _nm(amb.lop(rng.standard_normal(n), 400.0))


def _ct(n, d, rng, s):
    t = np.arange(n) / P
    fr = ct_rotation_hz(t, d)
    ph = _phase(fr)
    load = fr * CT_ROT_S
    bed = (amb.lop(rng.standard_normal(n), 400.0) + 0.5 * amb.bp(rng.standard_normal(n), 1500.0, 0.6)) * load * (1.0 + 0.35 * np.sin(ph))
    anode = _tone(np.full(n, CT_ANODE_RPM / 60.0), (1.0, 0.5, 0.3, 0.2)) * _smooth(t, 0.5, 2.0) * (1.0 - _smooth(t, d - 1.5, d - 0.3))
    fans = _bed("fan", n, rpm=3000, blades=7, seed=s)
    beam = _smooth(t, 0.3 + CT_SPIN[0], 0.5 + CT_SPIN[0]) * (1.0 - _smooth(t, d - CT_SPIN[1] - 0.6, d - CT_SPIN[1] - 0.4))
    hv = _tone(np.full(n, 100.0), (1.0, 0.3)) * beam
    return 0.8 * _nm(bed) + 0.25 * _nm(anode) + 0.25 * fans + 0.1 * hv + _lay(n, [(0.4 + CT_SPIN[0], _piezo(1000.0, [0.0], 0.15, 0.2), 0.3)])


def _ultrasound(n, d, rate, rng, s):
    t = np.arange(n) / P
    v = flow_velocity(t, rate or HEART_BPM)
    fd = doppler_hz(1.0) * v
    band = amb.lop(amb.lop(rng.standard_normal(n), 120.0), 120.0)
    doppler = band * np.cos(_phase(fd)) * (0.3 + v / US_V[0])          # louder at the systolic peak
    fan = _bed("fan", n, rpm=US_FAN[0], blades=US_FAN[1], seed=s)
    keys = [(tk, _piezo(2000.0, [0.0], 0.06, 0.08), 0.15) for tk in (0.2, d - 0.6)]
    clicks = _ticks(n, np.sort(rng.uniform(0.3, d - 0.3, 6)), CATCH, rng)
    return _nm(doppler) + 0.15 * fan + _lay(n, keys) + 0.1 * _nm(clicks)


def _defib(n, d, rng, s):
    t = np.arange(n) / P
    T = DEFIB_CHARGE_S
    on = (t > 0.3) & (t < 0.3 + T)
    f = defib_whine_hz(t - 0.3, T)
    whine = _tone(f, (1.0, 0.25, 0.1)) * on * _smooth(t, 0.3, 0.35)
    ready = [(0.4 + T + 0.5 * j, _piezo(1400.0 if j % 2 == 0 else 1050.0, [0.0], 0.2, 0.25), 0.4) for j in range(4)]
    ev = list(ready)
    voice = amb.bp(_z(render_speech("stand clear", sr=P)), 1500.0, 0.6)        # through the unit's small speaker
    ev.append((0.6 + T + 2.0, voice, 0.6))
    shock = 0.5 + T + 3.6
    ev += [(shock, _z(K.impact(sr=P, material="steel", shape="bar", size=0.05, velocity=3.0, modes=8, dur=0.05, seed=s)), 0.5),
           (shock + 0.005, _burst(rng, 3.0, 200.0, 6000.0), 0.4),
           (shock + 0.02, FO.thud(sr=P, body="box", contact_ms=40.0, size=3.0, force=1.0, seed=s), 1.0)]
    return 0.5 * whine + _lay(n, ev)


@sfx("medical_device", "Hospital imaging and emergency machines (see also `medical`): mri (gradient-coil knocking and buzzing by sequence: spin_echo knocks "
     "once a TR, gradient_echo buzzes at 1 / TR, epi sings at 1 / (2 echo spacing), diffusion thumps; helium cold head), ct_scanner (gantry spin-up, "
     "the whir pulsing once a turn, rotating-anode whine, spin-down), ultrasound (Doppler audio at 2 f0 v cos / c over the heartbeat, cooling fan, "
     "keys), defibrillator (charge whine rising as sqrt(t), ready tones, \"stand clear\", the shock and the body's jolt).",
     kind=("mri", " | ".join(MEDICAL_DEVICES)), sequence=("spin_echo", "mri: " + " | ".join(MRI_SEQ)),
     rate=(0.0, "mri: repetitions per second (1 / TR); ultrasound: heart beats per minute (0 = the kind's own)"),
     dur=(0.0, "s (0 = the kind's own: 6, defibrillator 12)"), seed=(0, "variation"))
def medical_device(sr=DEFAULT_SR, kind="mri", sequence="spin_echo", rate=0.0, dur=0.0, seed=0):
    k = _kind(kind, MEDICAL_DEVICES, "medical_device")
    seq = _kind(sequence, tuple(MRI_SEQ), "mri sequence")
    d = float(dur) if dur > 0 else (DEFIB_CHARGE_S + 7.0 if k == "defibrillator" else 6.0)
    d = float(np.clip(d, DEFIB_CHARGE_S + 5.0 if k == "defibrillator" else (CT_SPIN[0] + CT_SPIN[1] + 1.5 if k == "ct_scanner" else 1.0), 60.0))
    rng, s, n = _rng(seed, 13), int(seed), _n(d)
    if k == "mri":
        y = _mri(n, d, seq, max(float(rate), 0.0), rng, s)
    elif k == "ct_scanner":
        y = _ct(n, d, rng, s)
    elif k == "ultrasound":
        y = _ultrasound(n, d, max(float(rate), 0.0), rng, s)
    else:
        y = _defib(n, d, rng, s)
    return _fin(y, sr, 0.8, fade=0.02, tail=0.1)


# ============================================================================================= toys
TOYS = ("spinning_top", "yo_yo", "baby_rattle")
TOP_F0 = 25.0              # rev/s at launch
TOP_DRAG = (1.5, 0.15)     # rev/s^2 tip friction, 1/s air drag: df/dt = -a - b f
TOP_MASS = (0.03, 0.015, 0.025)   # kg, m from tip to centre of mass, m radius
TOP_SLEEP = 8.0            # rev/s below which it wobbles
YOYO = (0.05, 0.004, 0.028, 1.0, 2.0)   # kg, axle radius m, disc radius m, string m, throw m/s
YOYO_SLEEP = 1.0           # s spinning at the end of the string
RATTLE_HZ = 3.0            # shakes per second (two reversals each)
RATTLE_BEADS = 8
RATTLE_SPREAD = 0.015      # s over which the beads reach the wall
RATTLE_SHELL = ((2100.0, 3400.0, 4600.0), 0.03, (1.0, 0.6, 0.35))


def top_spin(t, f0: float = TOP_F0, a: float = TOP_DRAG[0], b: float = TOP_DRAG[1]):
    """Spin rate rev/s under constant tip friction and linear air drag: (f0 + a/b) e^(-bt) - a/b, floored at 0."""
    return np.maximum((f0 + a / b) * np.exp(-b * np.asarray(t, float)) - a / b, 0.0)


def top_stop_time(f0: float = TOP_F0, a: float = TOP_DRAG[0], b: float = TOP_DRAG[1]) -> float:
    return math.log((f0 + a / b) / (a / b)) / b


def precession_hz(spin_hz):
    """Gyroscopic precession M g l / (I3 w), I3 = m r^2 / 2: faster as the top slows."""
    m, l, r = TOP_MASS
    w = 2.0 * np.pi * np.maximum(np.asarray(spin_hz, float), 0.5)
    return m * G * l / (0.5 * m * r * r * w) / (2.0 * np.pi)


def yoyo_accel() -> float:
    """Unwinding fall: a = g / (1 + I / (m r^2)), solid disc I = m R^2 / 2."""
    _, r, R, _, _ = YOYO
    return G / (1.0 + 0.5 * R * R / (r * r))


def yoyo_fall_time(length: float = YOYO[3], v0: float = YOYO[4]) -> float:
    a = yoyo_accel()
    return (-v0 + math.sqrt(v0 * v0 + 2.0 * a * length)) / a


def rattle_times(dur: float, rate: float = RATTLE_HZ):
    """Wall hits: the beads fly at each reversal of the wrist, twice a shake."""
    return np.arange(0.1, dur - 0.2, 0.5 / rate)


def _top(n, d, rng, s):
    t = np.arange(n) / P
    f = top_spin(t - 0.2) * (t > 0.2)
    T = top_stop_time() + 0.2
    ph = _phase(f)
    run = (f > 0) * _smooth(t, 0.2, 0.3)
    whir = amb.bp(rng.standard_normal(n), 3000.0, 0.7) * (1.0 + 0.6 * np.sin(ph)) * np.sqrt(f / TOP_F0) * run
    hum = _modes(amb.lop(rng.standard_normal(n), 2000.0) * run * f / TOP_F0, [1150.0, 2500.0], 0.05, [1.0, 0.5])
    wob = np.clip((TOP_SLEEP - f) / TOP_SLEEP, 0.0, 1.0) * run
    pr = precession_hz(f)
    hits, tc = [], float(np.argmax(wob > 0.1) / P) if np.any(wob > 0.1) else T
    while tc < min(T, d - 0.3):
        hits.append((tc, float(wob[int(tc * P)])))
        tc += 1.0 / max(float(pr[int(tc * P)]), 1.0)
    tick = _z(K.impact(sr=P, material="wood", shape="bar", size=0.05, velocity=0.6, modes=8, dur=0.05, seed=s))
    rattle = _lay(n, [(tt, tick, 0.2 + 0.8 * w) for tt, w in hits])
    fall = [(T + 0.02 + 0.06 * j * 0.7 ** j, tick, 0.9 * 0.6 ** j) for j in range(5)]
    return 0.5 * _nm(whir) + 0.3 * _nm(hum) + 0.6 * rattle + _lay(n, fall)


def _yoyo(n, d, rng, s):
    t = np.arange(n) / P
    r, v0 = YOYO[1], YOYO[4]
    a, Tf = yoyo_accel(), yoyo_fall_time()
    t0 = 0.2
    v_down = np.where((t > t0) & (t < t0 + Tf), v0 + a * (t - t0), 0.0)
    w_end = (v0 + a * Tf) / r
    sleep = np.where((t >= t0 + Tf) & (t < t0 + Tf + YOYO_SLEEP), w_end * np.exp(-(t - t0 - Tf) / 2.0) * r, 0.0)
    t2 = t0 + Tf + YOYO_SLEEP
    vb = w_end * math.exp(-YOYO_SLEEP / 2.0) * r                 # climbs with what it kept, slowing by the same a
    up_T = min(vb / a, Tf)
    v_up = np.where((t >= t2) & (t < t2 + up_T), vb - a * (t - t2), 0.0)
    v = v_down + v_up
    f = v / (2.0 * math.pi * r)
    zip_ = amb.bp(rng.standard_normal(n), 2200.0, 0.8) * (1.0 + 0.5 * np.sin(_phase(f))) * np.sqrt(v / (v0 + a * Tf))
    spin = amb.bp(rng.standard_normal(n), 900.0, 1.5) * (sleep / (w_end * r)) * (1.0 + 0.4 * np.sin(_phase(sleep / (2 * math.pi * r))))
    jerk = _z(K.impact(sr=P, material="plastic", shape="circ_plate", size=0.06, velocity=1.5, modes=10, dur=0.08, seed=s))
    catch = FO.thud(sr=P, body="box", contact_ms=6.0, size=0.4, force=0.7, seed=s)
    return 0.7 * _nm(zip_) + 0.25 * _nm(spin) + _lay(n, [(t0 + Tf, jerk, 0.6), (t2 + up_T, catch, 0.9)])


def _rattle(n, d, rate, rng, s):
    bead = _z(K.impact(sr=P, material="plastic", shape="circ_plate", size=0.012, velocity=0.8, modes=6, dur=0.03, seed=s))
    ev = []
    for j, th in enumerate(rattle_times(d, rate or RATTLE_HZ)):
        for b in range(RATTLE_BEADS):
            ev.append((th + rng.uniform(0.0, RATTLE_SPREAD), bead, rng.uniform(0.3, 1.0)))
    x = _lay(n, ev)
    f, t60, g = RATTLE_SHELL
    return _modes(x, f, t60, g) + 0.5 * x


@sfx("toy_motion", "Toys in motion (see also `toy`): spinning_top (whir pulsing at the spin rate, which falls as (f0 + a/b) e^(-bt) - a/b; below 8 rev/s "
     "it wobbles, the rim ticking at the precession rate M g l / (I w) that speeds up as it dies; then it falls), yo_yo (string zip at the axle's "
     "turn rate, falling at g / (1 + I / m r^2), the jerk at the bottom, sleeping, the climb and the catch), baby_rattle (beads hitting a "
     "plastic shell at each reversal of the wrist).",
     kind=("spinning_top", " | ".join(TOYS)), rate=(0.0, "baby_rattle: shakes per second (0 = 3)"), dur=(0.0, "s (0 = the kind's own)"), seed=(0, "variation"))
def toy_motion(sr=DEFAULT_SR, kind="spinning_top", rate=0.0, dur=0.0, seed=0):
    k = _kind(kind, TOYS, "toy_motion")
    own = {"spinning_top": top_stop_time() + 1.0, "yo_yo": 0.6 + 2.0 * yoyo_fall_time() + YOYO_SLEEP, "baby_rattle": 2.0}[k]
    d = float(np.clip(dur if dur > 0 else own, 1.0, 30.0))
    rng, s, n = _rng(seed, 17), int(seed), _n(d)
    if k == "spinning_top":
        y = _top(n, d, rng, s)
    elif k == "yo_yo":
        y = _yoyo(n, d, rng, s)
    else:
        y = _rattle(n, d, max(float(rate), 0.0), rng, s)
    return _fin(y, sr, 0.8, fade=0.01, tail=0.1)


# ============================================================================================= fire
COMBUSTION = ("embers", "gas_explosion", "wood_stove")
EMBER_TICKS = (6.0, 8.0)   # ticks per second at the start, s cooling time constant
DEFLAG = (3.0, 7.5, 0.45, 4.0)   # m cloud radius, expansion ratio, m/s laminar burning speed, turbulence factor
VENT = 0.3                 # decay after the flame reaches the walls, in rise times
FLUE = (3.0, 500.0)        # m stovepipe, K gas
STOVE_TAU = 6.0            # s for the stove to warm after the door shuts
STOVE_TICKS = 4.0          # ticks per second at the fastest warming


def ember_rate(t, r0: float = EMBER_TICKS[0], tau: float = EMBER_TICKS[1]):
    """Cooling ticks follow the cooling rate: r0 e^(-t / tau)."""
    return r0 * np.exp(-np.asarray(t, float) / tau)


def _poisson_times(rate, rng):
    """Events of a non-homogeneous Poisson process of per-sample ``rate`` (/s), at P."""
    return np.nonzero(rng.random(len(rate)) < rate / P)[0] / P


def deflagration_rise() -> float:
    """Time for the flame to cross the cloud: R / (sigma S_u turbulence)."""
    R, sig, su, tf = DEFLAG
    return R / (sig * su * tf)


def deflagration_env(t, tau: float | None = None):
    """Radiated pressure of the burnt volume growing as t^3: d2V/dt2 ~ t up to tau, then vented."""
    tau = tau or deflagration_rise()
    t = np.asarray(t, float)
    return np.where(t < 0, 0.0, np.where(t < tau, t / tau, np.exp(-(t - tau) / (VENT * tau))))


def flue_hz(length: float = FLUE[0], temp: float = FLUE[1]) -> float:
    """Quarter-wave resonance of a stovepipe closed at the firebox: c(T) / (4 L), c = 20.05 sqrt(T)."""
    return 20.05 * math.sqrt(temp) / (4.0 * length)


def _embers(n, d, rng, s):
    t = np.arange(n) / P
    at = _poisson_times(ember_rate(t), rng)
    ticks = _ticks(n, at, CATCH, rng, rng.uniform(0.2, 1.0, len(at)))
    pops = _poisson_times(np.full(n, 1.2), rng)
    crack = _ticks(n, pops, RATCHET, rng, rng.uniform(0.3, 1.0, len(pops)))
    hiss = amb.bp(rng.standard_normal(n), 4000.0, 0.5) * (0.5 + 0.3 * _wander(rng, n, 0.5)).clip(0.1)
    glow = amb.lop(rng.standard_normal(n), 150.0) * (0.6 + 0.4 * _wander(rng, n, 0.3)).clip(0.1)
    return 0.6 * _nm(ticks) + 0.3 * _nm(crack) + 0.04 * _nm(hiss) + 0.1 * _nm(glow)


def _gas(n, d, rng, s):
    t = np.arange(n) / P
    t0 = 0.3
    e = deflagration_env(t - t0)
    whump = amb.lop(amb.lop(rng.standard_normal(n), 90.0), 90.0) * e + 1.5 * amb.lop(np.gradient(e) * P * deflagration_rise(), 60.0)
    roar = _bed("flame", n, kind="fireball", seed=s) * _smooth(t, t0, t0 + deflagration_rise()) * (1.0 - _smooth(t, t0 + 1.0, d - 0.2))
    room = _bed("rumble", n, fmin=25.0, fmax=80.0, seed=s) * (t > t0) * np.exp(-np.maximum(t - t0, 0.0) / 1.5)
    return _nm(whump) + 0.35 * roar + 0.3 * room


def stove_temp(t, t_shut: float):
    """Fraction of the stove's warming reached: 1 - e^(-(t - t_shut) / tau) after the door shuts."""
    return np.where(np.asarray(t) > t_shut, 1.0 - np.exp(-(np.asarray(t, float) - t_shut) / STOVE_TAU), 0.0)


def _stove(n, d, rng, s):
    t = np.arange(n) / P
    t_open, t_log, t_shut = 0.4, 1.4, 2.6
    T = stove_temp(t, t_shut)
    f1 = flue_hz()
    draught = (1.0 + 0.3 * _wander(rng, n, 1.5)).clip(0.2) * (0.2 + 0.8 * T)
    roar = _modes(rng.standard_normal(n) * draught, [f1, 3 * f1, 5 * f1, 7 * f1], 0.6, [1.0, 0.5, 0.3, 0.2])
    fire = _bed("fire", n, size=0.3, crackle=6.0, seed=s) * (0.4 + 0.6 * T)
    warm = STOVE_TICKS * np.where(t > t_shut, np.exp(-(t - t_shut) / STOVE_TAU), 0.0)
    at = _poisson_times(warm, rng)
    ticks = _modes(_ticks(n, at, CATCH, rng, rng.uniform(0.3, 1.0, len(at))), [1900.0, 3300.0], 0.15, [1.0, 0.6])
    door = _z(K.impact(sr=P, material="iron", shape="rect_plate", size=0.3, velocity=2.0, modes=16, dur=0.6, seed=s))
    latch = _z(K.impact(sr=P, material="steel", shape="bar", size=0.08, velocity=1.5, modes=8, dur=0.1, seed=s))
    hinge = _s("creak", material="iron", force="pull", level=0.6, dur=0.6, seed=s)
    log = FO.thud(sr=P, body="box", contact_ms=12.0, size=1.0, force=0.8, seed=s)
    ev = [(t_open, latch, 0.5), (t_open + 0.05, hinge, 0.4), (t_log, log, 0.7), (t_shut - 0.5, hinge, 0.4), (t_shut, door, 1.0), (t_shut + 0.1, latch, 0.4)]
    return 0.8 * _nm(roar) + 0.4 * fire + 0.4 * _nm(ticks) + _lay(n, ev)


@sfx("combustion", "Fire leftovers (see also `fire`, `flame`, `explosion`): embers (no flame: cooling ticks thinning as e^(-t / tau), rare pops, coal hiss), "
     "gas_explosion (a deflagration, not a detonation: no crack, a slow whump rising over R / (sigma S_u) as the burnt volume grows, then the fireball roar), "
     "wood_stove (cast-iron door opened, a log in, door shut; the draught roar on the flue's quarter-wave c(T) / 4L, the iron ticking as it warms).",
     kind=("embers", " | ".join(COMBUSTION)), dur=(0.0, "s (0 = the kind's own: 10, explosion 4)"), seed=(0, "variation"))
def combustion(sr=DEFAULT_SR, kind="embers", dur=0.0, seed=0):
    k = _kind(kind, COMBUSTION, "combustion")
    d = float(np.clip(dur if dur > 0 else (4.0 if k == "gas_explosion" else 10.0), 2.0 if k == "gas_explosion" else 4.0, 60.0))
    rng, s, n = _rng(seed, 19), int(seed), _n(d)
    y = _embers(n, d, rng, s) if k == "embers" else _gas(n, d, rng, s) if k == "gas_explosion" else _stove(n, d, rng, s)
    return _fin(y, sr, 0.8, fade=0.02, tail=0.3)


# ============================================================================================= rubber-tyred metro
GUIDE_BAR = 12.0           # m between guide-bar joints
METRO_BOGIE = 2.0          # m axle spacing
GUIDE_TREAD = 0.06         # m tread pitch of the small guide tyres
METRO_KMH = 50.0
SWITCH_AT = 0.6            # of the run, where the safety wheels cross a switch


def guide_joint_times(kmh: float, dur: float, t0: float = 0.2):
    """Guide wheels over the bar joints: (j L + a b) / v, both axles of a bogie."""
    v = max(kmh, 3.0) / 3.6
    j = np.arange(int(dur * v / GUIDE_BAR) + 1) * GUIDE_BAR / v + t0
    return np.sort(np.concatenate([j, j + METRO_BOGIE / v]))


@sfx("rubber_metro", "Metro on rubber tyres (Paris lines 1, 4, 6, 11, 14 style): load tyres rolling on the track girders, horizontal guide wheels on the "
     "lateral bars (a soft thump pair at every bar joint, L / v apart), the traction inverter, the steel safety wheels clacking only over a switch; "
     "no wheel squeal. phase run (steady) | start (pulling away) | stop (braking, then the air).",
     speed=(METRO_KMH, "km/h"), phase=("run", "run | start | stop"), switch=(1, "1 = cross a switch"), dur=(8.0, "s"), seed=(0, "variation"))
def rubber_metro(sr=DEFAULT_SR, speed=METRO_KMH, phase="run", switch=1, dur=8.0, seed=0):
    from .rail import _joints
    ph = _kind(phase, ("run", "start", "stop"), "rubber_metro phase")
    d = float(np.clip(dur, 2.0, 60.0))
    rng, s, n = _rng(seed, 23), int(seed), _n(d)
    t = np.arange(n) / P
    vmax = float(np.clip(speed, 5.0, 90.0))
    prof = {"run": np.ones(n), "start": _smooth(t, 0.0, d), "stop": 1.0 - _smooth(t, 0.0, 0.85 * d)}[ph]
    kmh = np.maximum(vmax * prof, 0.5)
    tyre = amb.lop(_bed("tyre_roll", n, kind="tyre_road", speed=vmax, seed=s), 1800.0) * (kmh / vmax) ** 1.5
    drive = _fitz(_s("traction_drive", speed=float(kmh[0]), speed_end=float(kmh[-1]), dur=d, load=0.2 if ph == "stop" else 0.8, seed=s), n)
    tread = amb.bp(rng.standard_normal(n), 800.0, 1.5) * (1.0 + 0.5 * np.sin(_phase(kmh / 3.6 / GUIDE_TREAD))) * (kmh / vmax)
    thump = FO.thud(sr=P, body="box", contact_ms=12.0, size=1.6, force=0.5, seed=s)
    xs = np.cumsum(kmh / 3.6) / P                                     # distance run
    ev = []
    for j in range(int(xs[-1] / GUIDE_BAR) + 1):
        for off in (0.0, METRO_BOGIE):
            i = np.searchsorted(xs, j * GUIDE_BAR + off + 0.2 * vmax / 3.6)
            if i < n:
                ev.append((i / P, thump, 0.5 * float(prof[i]) + 0.2))
    y = 0.5 * tyre + 0.35 * drive + 0.15 * _nm(tread) + _lay(n, ev)
    if int(switch):
        i0 = int(SWITCH_AT * n)
        clack = _joints(float(kmh[i0]), 1000.0, _n(0.6), rng, wheelbase=METRO_BOGIE)
        _put(y, 0.6 * clack, i0 / P)
    if ph == "stop":
        _put(y, _s("air_leak", dur=1.0, pressure=0.6, orifice=4.0, burst=0.3, seed=s), 0.88 * d, 0.3)
    return _fin(y, sr, 0.8, fade=0.05, tail=0.2)
