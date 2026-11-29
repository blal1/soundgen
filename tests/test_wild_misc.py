"""soundsynth.wild_misc: model predictions (whistler dispersion t = D / sqrt(f), chorus band, solar-wind -5/3 slope, boomerang
Doppler symmetry and blade rate, nunchaku turn rate, bolas wrap law, broadside shot count and spacing, blowgun tube modes,
tokay syllables and call period, lizard footfall rate, alligator F0 and water dance, meteor boom period, crater scaling,
harpoon line) and a render-all smoke test.

Run:  uv run --with pytest pytest tests/test_wild_misc.py -q
"""
import numpy as np
import pytest
from scipy import signal

import soundsynth.wild_misc as W
from soundsynth import sfx as X
from soundsynth.foley import C_AIR, P

SR = 48000
NAMES = sorted(k for k, v in X.REGISTRY.items() if v["fn"].__module__ == "soundsynth.wild_misc")


def R(name, sr=SR, **kw):
    return X.REGISTRY[name]["fn"](sr=sr, **kw)


def near(a, b, tol):
    return abs(a - b) <= tol * abs(b)


def peak_hz(y, lo, hi, sr=SR):
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), 8 * len(y)))
    f = np.fft.rfftfreq(8 * len(y), 1 / sr)
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(s[m])])


def env_rate(y, lo, hi, sr=SR):
    e = signal.decimate(np.abs(signal.hilbert(y)), 10)
    e = e - e.mean()
    s = np.abs(np.fft.rfft(e * np.hanning(len(e)), 4 * len(e)))
    f = np.fft.rfftfreq(4 * len(e), 10 / sr)
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(s[m])])


def onsets(y, sr=SR, ms=3.0, thresh=0.3, gap=0.05):
    w = int(sr * ms / 1000)
    e = np.sqrt(np.convolve(y * y, np.ones(w) / w, "same"))
    p, _ = signal.find_peaks(e, height=thresh * e.max(), distance=int(gap * sr))
    return p / sr


def band_frac(y, lo, hi, sr=SR):
    f, p = signal.welch(y, sr, nperseg=8192)
    return float(p[(f >= lo) & (f <= hi)].sum() / p.sum())


# ------------------------------------------------------------------ radio and space
@pytest.mark.parametrize("D", [25.0, 40.0, 70.0])
def test_whistler_follows_dispersion_law(D):
    y = R("vlf_radio", kind="whistler", dispersion=D, echoes=0, dur=0.3 + D / np.sqrt(1000.0))
    f, t, S = signal.stft(y, SR, nperseg=1024, noverlap=1024 - 128)
    est = []
    for j in np.flatnonzero((t > W.WHISTLER_T0 + D / np.sqrt(6000.0)) & (t < W.WHISTLER_T0 + D / np.sqrt(1500.0))):
        m = (f > 800) & (f < 9000)
        fk = f[m][np.argmax(np.abs(S[m, j]))]
        est.append((t[j] - W.WHISTLER_T0) * np.sqrt(fk))
    est = np.array(est)
    assert len(est) > 10
    assert near(np.median(est), D, 0.04)
    assert np.percentile(est, 90) - np.percentile(est, 10) < 0.08 * D
    assert np.allclose(W.whistler_freq(D / np.sqrt(4000.0), D), 4000.0)


def test_whistler_echoes_at_odd_multiples():
    y1 = R("vlf_radio", kind="whistler", dispersion=20.0, echoes=0, dur=3.0)
    y2 = R("vlf_radio", kind="whistler", dispersion=20.0, echoes=1, dur=3.0)
    lo = int((W.WHISTLER_T0 + 3 * 20.0 / np.sqrt(8000.0) + 0.05) * SR)       # after the first whistler ended, inside the 3 D echo
    hi = int((W.WHISTLER_T0 + 3 * 20.0 / np.sqrt(1000.0) - 0.05) * SR)
    assert np.sum(y2[lo:hi] ** 2) > 20 * np.sum(y1[lo:hi] ** 2)


def test_chorus_rises_inside_1_to_5_khz():
    plan = W.chorus_plan(10.0, 6.0, np.random.default_rng(1))
    assert all(f2 > f1 and 1000 <= f1 and f2 <= 5000 + 1e-6 for _, f1, f2, _ in plan)
    assert near(len(plan) / 10.0, 6.0, 0.3)
    assert band_frac(R("vlf_radio", kind="chorus", dur=6.0), 1000, 5200) > 0.85


def test_tweek_rings_above_waveguide_cutoff():
    y = R("vlf_radio", kind="sferics", rate=4.0, dur=6.0)
    assert band_frac(y, 1700, 2600) > band_frac(y, 900, 1600)


def test_solar_wind_spectrum_kolmogorov():
    y = R("space_bed", kind="solar_wind", dur=10.0)
    f, p = signal.welch(y, SR, nperseg=8192)
    m = (f > 200) & (f < 4000)
    slope = np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)[0]
    assert abs(slope - W.KOLMOGOROV) < 0.15


def test_saturn_bed_in_its_mapped_band():
    assert band_frac(R("space_bed", kind="saturn", dur=6.0), 180, 1700) > 0.8


# ------------------------------------------------------------------ meteors
def test_meteor_boom_period_law_and_render():
    tau = W.meteor_boom_period(0.3, 20000.0, 30000.0)
    assert near(W.meteor_boom_period(0.6, 20000.0, 30000.0) / tau, 2 ** 0.75, 1e-9)
    y = R("meteor", kind="boom", diameter=0.3)
    seg = y[:int((tau + 0.3) * SR)]
    assert near((np.argmin(seg) - np.argmax(seg)) / SR, tau, 0.15)


def test_bolide_boom_only_when_relevant():
    big, small = R("meteor", kind="bolide", diameter=0.3, gap=2.0), R("meteor", kind="bolide", diameter=0.01, gap=2.0)
    assert W.boom_relevant(0.3, 30e3) and not W.boom_relevant(0.01, 30e3) and not W.boom_relevant(1.0, 90e3)
    assert len(big) > len(small) + 2 * SR


def test_crater_scaling_and_ejecta_duration():
    assert 1000 < W.crater_diameter(4e16) < 1400
    assert near(W.ejecta_span(20.0) / W.ejecta_span(5.0), 2.0, 1e-9)

    def last_loud(y):
        e = np.sqrt(np.convolve(y * y, np.ones(2400) / 2400, "same"))
        return np.flatnonzero(e > 1e-3 * e.max())[-1] / SR
    assert last_loud(R("meteorite_impact", mass=1e4, distance=300.0)) > last_loud(R("meteorite_impact", mass=10.0, distance=300.0))


# ------------------------------------------------------------------ reptiles
def test_tokay_syllables_and_period():
    calls = 5
    y = R("lizard", kind="tokay", calls=calls)
    on = W.tokay_plan(calls)
    t = onsets(y[int((on[0] - 0.1) * SR):], ms=40.0, thresh=0.2, gap=0.15) + on[0] - 0.1
    assert len(t) == 2 * calls
    assert near(np.median(np.diff(t[::2])), W.TOKAY["period"], 0.03)       # energy peaks: each "to", then its "kay"
    assert np.all((t[::2] - on[::2] > 0) & (t[::2] - on[::2] < W.TOKAY["to"]))


@pytest.mark.parametrize("stride", [8.0, 12.0])
def test_scurry_two_footfalls_per_stride(stride):
    assert near(env_rate(R("lizard", kind="scurry", stride=stride, dur=6.0), 8, 40), 2 * stride, 0.1)


def test_alligator_f0_and_water_dance():
    y = R("alligator", bellows=1, dance=0)
    seg = y[int(0.4 * SR):int(1.4 * SR)]
    seg = seg - seg.mean()
    a = signal.correlate(seg, seg, "full", method="fft")[len(seg) - 1:]
    lags = np.arange(int(SR / 60), int(SR / 18))
    assert near(SR / lags[np.argmax(a[lags])], W.BELLOW_F0, 0.1)
    wet = R("alligator", bellows=1, dance=1.0)
    assert band_frac(wet, 2000, 8000) > 2 * band_frac(y, 2000, 8000)
    up, down = W.dance_plan(50, 1.0, 1.6, np.random.default_rng(0))
    c = (up - 1.0) * W.INFRA_HZ
    assert np.allclose(c, np.round(c), atol=1e-9) and np.all(down > up)               # launched on the infrasound crests


# ------------------------------------------------------------------ weapons
def test_boomerang_doppler_symmetry():
    Rr, v = 12.0, 25.0
    T = 2 * np.pi * Rr / v
    pos = W.boomerang_path(T, Rr, v)
    x = np.sin(2 * np.pi * 1000.0 * np.arange(len(pos)) / P)
    h = W.heard(x, pos)
    ph = np.unwrap(np.angle(signal.hilbert(h)))
    fi = np.gradient(ph) * P / (2 * np.pi)
    meas = []
    for te in (0.3, T - 0.3):
        r = np.hypot(*pos[int(te * P)])
        ta = te + r / C_AIR
        k = slice(int((ta - 0.02) * P), int((ta + 0.02) * P))
        meas.append(np.median(fi[k]))
        vr = W.boomerang_radial(te, Rr, v)
        assert near(meas[-1], 1000.0 / (1.0 + vr / C_AIR), 0.003)
    assert meas[0] < 1000.0 < meas[1]
    assert abs(1000.0 / meas[0] + 1000.0 / meas[1] - 2.0) < 2e-3          # f0 / f = 1 + vr / c: +v out, -v back
    assert abs(W.boomerang_radial(0.7, Rr, v) + W.boomerang_radial(T - 0.7, Rr, v)) < 1e-9


def test_boomerang_whirr_at_blade_rate():
    y = R("boomerang", spin=10.0, catch=0)
    assert near(env_rate(y, 10, 40), 20.0, 0.1)


def test_nunchaku_whoosh_once_a_turn():
    y = R("nunchaku", spin=5.0, dur=3.0, clacks=0)
    assert near(env_rate(y[:3 * SR], 1, 15), 5.0, 0.08)


def test_bolas_wrap_speeds_up():
    t = W.bolas_wrap_times(1.0, 0.04, 3.0)
    d = np.diff(np.concatenate([[0.0], t]))
    r = 1.0 - 2 * np.pi * 0.04 * np.arange(len(t))
    assert len(t) == 3 and np.all(np.diff(d) < 0)
    assert np.allclose(d[1:] / d[:-1], (r[1:] / r[:-1]) ** 2)


@pytest.mark.parametrize("guns,interval", [(8, 0.5), (12, 0.35)])
def test_broadside_count_and_spacing(guns, interval):
    y = R("broadside", guns=guns, interval=interval, distance=300.0, echo=0.0)
    t = onsets(y, ms=20.0, thresh=0.3, gap=0.6 * interval)
    plan, _ = W.broadside_plan(guns, interval, 50.0, 300.0)
    assert len(t) == guns
    assert near(np.median(np.diff(t)), interval, 0.1)
    assert np.allclose(t - t[0], plan, atol=0.03)


def test_blowgun_tube_closed_mode():
    """While the dart is inside (2 L / v) the tube is closed at the lips: the puff's spectrum, over 8 puffs, peaks on c / 4L."""
    for L in (1.2, 2.4):
        te = 2 * L / 30.0
        ps = sum(np.abs(np.fft.rfft(np.hanning(int(te * SR)) * R("blowgun", length=L, speed=30.0, distance=0.0, seed=s)[:int(te * SR)], 1 << 16)) ** 2
                 for s in range(8))
        f = np.fft.rfftfreq(1 << 16, 1 / SR)
        m = (f > 20) & (f < 300)
        assert near(f[m][np.argmax(ps[m])], C_AIR / (4 * L), 0.15)


def test_harpoon_line_ends_at_its_length():
    p = W.harpoon_plan("gun", 30.0, 4.0, 8.0)
    assert p["taut"] and near(p["stop"], 4.0 / 30.0, 1e-9) and p["hit"] is None
    q = W.harpoon_plan("hand", 15.0, 20.0, 9.0)
    assert not q["taut"] and near(q["hit"], 0.6, 1e-9)
    y = R("harpoon", kind="gun", line=20.0, distance=12.0, target="flesh")
    e = np.abs(signal.hilbert(signal.sosfilt(signal.butter(4, [1800, 2600], "band", fs=SR, output="sos"), y)))
    e = np.convolve(e, np.ones(480) / 480, "same")
    late = np.flatnonzero(e[int(0.1 * SR):] > 0.3 * e[int(0.1 * SR):].max())[-1] / SR + 0.1
    assert near(late, 0.05 + 12.0 / 30.0, 0.15)


# ------------------------------------------------------------------ smoke
CASES = ([("lizard", dict(kind=k)) for k in W.LIZARD_KINDS] + [("lizard", dict(kind="scurry", ground=g)) for g in W.LIZARD_GROUNDS]
         + [("alligator", dict(bellows=2, gap=1.0))] + [("meteor", dict(kind=k)) for k in W.METEOR_KINDS]
         + [("meteorite_impact", dict(mass=m, speed=v)) for m, v in ((100.0, 3000.0), (1.0, 150.0))]
         + [("vlf_radio", dict(kind=k, dur=2.0)) for k in W.VLF_KINDS] + [("space_bed", dict(kind=k, dur=3.0)) for k in W.SPACE_KINDS]
         + [("blowgun", {}), ("boomerang", {}), ("nunchaku", {}), ("bolas", {}), ("broadside", dict(guns=4))]
         + [("harpoon", dict(kind=k, target=t)) for k in W.HARPOON_KINDS for t in ("water", "flesh")])


def test_cases_cover_every_entry():
    assert {c[0] for c in CASES} == set(NAMES)


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
@pytest.mark.parametrize("name,kw", CASES, ids=[f"{n}-{'-'.join(str(v) for v in k.values())}" for n, k in CASES])
def test_render_all(name, kw, sr):
    y = R(name, sr=sr, **kw)
    assert y.ndim == 1 and np.all(np.isfinite(y)) and np.abs(y).max() < 1.5
    assert abs(y.mean()) < 0.02 and abs(y[0]) < 0.05 and abs(y[-1]) < 0.05
    assert np.array_equal(y, R(name, sr=sr, **kw))
