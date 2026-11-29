"""Measured data from downloads: the dice minuet's real table and measures, two shipped OpenAIR IRs and the
octave T30 of five more places, and the planets of `space_bed` (Mars, Venus, Uranus, Neptune)."""
import math

import numpy as np
import pytest
from scipy import signal

import soundsynth.mix_tools as MT
import soundsynth.wild_misc as W
from soundsynth import compose as CO
from soundsynth import reverbs as RV
from soundsynth.foley import P


# ------------------------------------------------------------------ dice minuet
def test_table_uses_each_measure_once():
    t = MT.mozart_data()["table"]
    cells = [m for s in range(2, 13) for m in t[f"r{s}"]]
    assert len(cells) == 176 and sorted(cells) == list(range(1, 177))


def test_documented_rolls():
    assert MT.mozart_measures([7])[0] == 104                  # a 7 on bar 1 -> measure 104
    rolls = [7, 4, 4, 4, 5, 11, 2, 5, 5, 10, 4, 2, 2, 2, 2, 10]
    assert MT.mozart_measures(rolls) == [104, 95, 158, 13, 161, 47, 11, 100, 90, 77, 15, 9, 112, 49, 109, 8]


def test_cadence_bars():
    t = MT.mozart_data()["table"]
    assert sorted(t[f"r{s}"][7] for s in range(2, 13)) == sorted(t["cadence_8"]) == [5, 24, 30, 33, 81, 91, 94, 100, 107, 123, 127]
    assert sorted(t[f"r{s}"][15] for s in range(2, 13)) == sorted(t["cadence_16"]) == [8, 14, 78, 79, 83, 93, 111, 131, 151, 170, 172]
    for seed in range(20):
        _, rolls, meas = MT.mozart_dice(np.random.default_rng(seed))
        assert meas[7] in t["cadence_8"] and meas[15] in t["cadence_16"]


def test_every_measure_fills_three_eighths_per_hand():
    d = MT.mozart_data()
    for i in range(1, 177):
        m = d[f"m{i:03d}"]
        for h in [k for k in m if k.startswith(("left", "right"))]:
            ends = [on + du for on, du, _ in m[h]]
            assert ends and max(ends) <= 3 + 1e-9 and min(on for on, _, _ in m[h]) >= 0
    assert all(f"right_1" in d[f"m{i:03d}"] for i in d["table"]["cadence_8"])


def test_seeded_roll_and_events():
    a = MT.mozart_dice(np.random.default_rng(3))
    b = MT.mozart_dice(np.random.default_rng(3))
    assert a[1] == b[1] and a[0] == b[0] and len(a[1]) == 16
    ev = a[0]
    assert max(e["t"] + e["dur"] for e in ev) <= 16 * 1.5 + 1e-9        # 16 bars of 3 eighths, an eighth = 0.5 beat
    assert {e["hand"] for e in ev} == {"left", "right"}
    # C major: the last bar ends on a C chord
    last = [e for e in ev if e["t"] >= 15 * 1.5]
    assert any(int(e["pitch"]) % 12 == 0 for e in last)
    rep = MT.mozart_dice(np.random.default_rng(3), repeats=True)[0]
    assert max(e["t"] + e["dur"] for e in rep) <= 32 * 1.5 + 1e-9


def test_compose_dice_mozart():
    layer = {"type": "compose", "role": "melody", "mode": "dice", "table": "mozart", "key": "C", "meter": 3, "bars": 16, "seed": 5}
    ev = CO.generate(layer)
    assert ev and all(np.isfinite(e["pitch"]) for e in ev)
    assert max(e["t"] for e in ev) < 16 * 3
    right = CO.generate({**layer, "hand": "right"})
    assert 0 < len(right) < len(ev)


def test_spec_renders():
    from soundsynth.spec import render_layer
    sp = MT.mozart_dice_spec(seed=2, bars=2)
    assert sp["bpm"] == 80.0 and len(sp["layers"]) == 2
    y, _ = render_layer(sp, 22050)
    assert np.all(np.isfinite(y)) and np.abs(y).max() > 0.01


# ------------------------------------------------------------------ reverbs
@pytest.mark.parametrize("place", ["jack_lyons_hall", "st_patricks_church"])
@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_shipped_place_reverb(place, sr):
    from soundsynth.multichannel import place_reverb, shipped_ir
    h = shipped_ir(place, sr)
    assert h.ndim == 2 and h.shape[1] == 2 and np.all(np.isfinite(h))
    # broadband decay: T30 from the Schroeder curve near the measured ~1.7-1.9 s mid-band reverberation
    e = np.cumsum((h[:, 0] ** 2 + h[:, 1] ** 2)[::-1])[::-1]
    db = 10 * np.log10(e / e[0] + 1e-30)
    i5, i35 = np.argmax(db < -5), np.argmax(db < -35)
    t30 = 2.0 * (i35 - i5) / sr
    assert 1.0 < t30 < 2.6, t30
    x = np.zeros(sr // 2)
    x[100] = 1.0
    y = place_reverb(x, sr, place=place, mix=0.5)
    assert y.shape[1] == 2 and np.all(np.isfinite(y))


def test_place_t30_targets():
    assert dict(RV.HALL_T60["york_minster"])[1000.0] == 7.65
    assert dict(RV.HALL_T60["st_albans_lady_chapel"])[16000.0] == 0.62
    sr = 22050
    ir = RV.velvet_ir(sr, 1.0, 1.0, t60_bands=RV.HALL_T60["central_hall_york"])
    sos = signal.butter(4, (700, 1400), "bandpass", fs=sr, output="sos")
    b = signal.sosfilt(sos, ir)
    e = np.cumsum((b ** 2)[::-1])[::-1]
    db = 10 * np.log10(e / e[0] + 1e-30)
    t = 2.0 * (np.argmax(db < -35) - np.argmax(db < -5)) / sr
    assert abs(t - 1.12) < 0.25, t
    y = RV.velvet_reverb(np.r_[1.0, np.zeros(1000)], sr, preset="st_andrews_lyddington")
    assert np.all(np.isfinite(y))


# ------------------------------------------------------------------ planets
def band_frac(y, lo, hi, sr=48000):
    f, p = signal.welch(y, sr, nperseg=8192)
    return float(p[(f >= lo) & (f <= hi)].sum() / p.sum())


def R(**kw):
    from soundsynth import sfx as X
    return X.REGISTRY["space_bed"]["fn"](sr=48000, **kw)


def test_mars_attenuation_matches_measured():
    # measured at 8 kHz: -9 dB at 2 m, -40 dB at 8 m
    assert abs(20 * math.log10(W.mars_gain(8000.0, 2.0)) + 9.0) < 2.0
    assert abs(20 * math.log10(W.mars_gain(8000.0, 8.0)) + 40.0) < 5.0


def test_mars_two_speeds_of_sound():
    r = 20.0
    x = np.zeros(4800)
    x[0] = 1.0
    y = W.mars_propagate(x, r)
    lo = signal.sosfiltfilt(signal.butter(4, 80, "lowpass", fs=P, output="sos"), y)
    hi = signal.sosfiltfilt(signal.butter(4, (2000, 2900), "bandpass", fs=P, output="sos"), y)
    tl, th = np.argmax(np.abs(lo)) / P, np.argmax(np.abs(hi)) / P
    assert abs(tl - r / W.MARS_C_LOW) < 0.002 and abs(th - r / W.MARS_C_HIGH) < 0.002 and th < tl


def test_mars_wind_mostly_under_300_hz_and_quiet():
    y = R(kind="mars", dur=6.0)
    assert band_frac(y, 0, 300) > 0.8
    assert np.abs(y).max() < 0.6 * 10 ** (-20 / 20) * 1.01


def test_mars_laser_bursts_at_3_hz():
    y = R(kind="mars", dur=6.0, laser=True, distance=1.0)
    hp = signal.sosfilt(signal.butter(4, 3000, "highpass", fs=48000, output="sos"), y)
    e = np.abs(hp)
    pk, _ = signal.find_peaks(e, height=0.3 * e.max(), distance=int(0.2 * 48000))
    d = np.diff(pk) / 48000
    assert len(pk) >= 12 and abs(np.median(d) - 1 / 3) < 0.01


def test_mars_ingenuity_tones():
    y = R(kind="mars", dur=8.0, ingenuity=True, distance=5.0)
    f, p = signal.welch(y, 48000, nperseg=1 << 16)
    m = (f > 60) & (f < 120)
    assert abs(f[m][np.argmax(p[m])] - 84.0) < 3.0


def test_venus_band():
    y = R(kind="venus", dur=6.0)
    assert band_frac(y, 400, 2500) > 0.85
    f, p = signal.welch(y, 48000, nperseg=8192)
    assert abs(f[np.argmax(p)] - 1700.0) < 250.0


def test_pws_packet_flutter():
    y = W.pws_chain(np.random.default_rng(0).standard_normal(P * 2))
    k = np.floor(np.arange(len(y)) * W.PWS_RATE / P).astype(int)
    gap = (k % (W.PWS_PACKET + W.PWS_GAP)) >= W.PWS_PACKET
    assert np.all(y[gap] == 0) and np.mean(gap) == pytest.approx(128 / 1728, abs=0.003)
    assert W.PWS_RATE / (W.PWS_PACKET + W.PWS_GAP) == pytest.approx(16.7, abs=0.05)
    assert len(np.unique(np.round(y * 7))) <= 15                         # 4-bit samples


def test_neptune_whistlers_band():
    y = R(kind="neptune", dur=10.0)
    assert band_frac(y, 50, 14400) > 0.95 and np.all(np.isfinite(y))
