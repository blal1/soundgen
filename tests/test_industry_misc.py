"""soundsynth.industry_misc: model predictions (saw tooth passing and droop, loom pick-to-box flight, mill bucket / sail / cog rates,
pump priming, pour window, MRI repetition and EPI line, CT turn rate and anode, Doppler shift, defibrillator sqrt charge,
top spin-down and precession, yo-yo fall, rattle reversals, ember cooling, deflagration rise, flue quarter wave, guide-bar
joints) and a render-all smoke test.

Run:  uv run --with pytest python -m pytest tests/test_industry_misc.py -q
"""
import math

import numpy as np
import pytest
from scipy import signal

import soundsynth.industry_misc as M
from soundsynth import sfx as X

SR = 48000


def R(name, sr=SR, **kw):
    return X.REGISTRY[name]["fn"](sr=sr, **kw)


def seg(y, a, b):
    return y[int(a * SR):int(b * SR)]


def peak_hz(y, lo, hi, sr=SR):
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), 4 * len(y)))
    f = np.fft.rfftfreq(4 * len(y), 1 / sr)
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(s[m])])


def bp(y, lo, hi):
    return signal.sosfilt(signal.butter(4, (lo, hi), "bandpass", fs=SR, output="sos"), y)


def env_rate(y, lo, hi, band=None):
    """Strongest modulation frequency of the envelope (optionally of a band) between lo and hi Hz."""
    if band:
        y = bp(y, *band)
    e = signal.resample_poly(np.abs(y), 1, 100)
    return peak_hz(e - e.mean(), lo, hi, SR / 100)


def rms(x):
    return float(np.sqrt(np.mean(x * x)))


def onsets(y, thresh=0.3, gap=0.03, ms=3.0):
    w = max(1, int(SR * ms / 1000))
    e = np.sqrt(np.convolve(y * y, np.ones(w) / w, "same"))
    p, _ = signal.find_peaks(e, height=thresh * e.max(), distance=int(gap * SR))
    return p / SR


def near(on, t, tol):
    return np.min(np.abs(on - t)) < tol


# ------------------------------------------------------------------ industry
@pytest.mark.parametrize("kind,lo,hi", [("band_sawmill", 800, 1100), ("circular_sawmill", 400, 550)])
def test_saw_tooth_passing_drops_in_the_log(kind, lo, hi):
    assert M.tooth_hz("band_sawmill") == pytest.approx(M.BAND_V / M.BAND_PITCH)
    assert M.tooth_hz("circular_sawmill") == pytest.approx(M.CIRC[0] * M.CIRC[1] / 60.0)
    y = R("industry", kind=kind)
    assert peak_hz(seg(y, 0.3, 1.3), lo, hi) == pytest.approx(M.tooth_hz(kind), rel=0.01)
    assert peak_hz(seg(y, 2.5, 4.5), lo, hi) == pytest.approx(M.tooth_hz(kind, M.SAW_DROOP), rel=0.01)


def test_loom_shuttle_lands_width_over_speed_after_the_pick():
    beat, pick, arrive = M.loom_times(8.0)
    assert np.allclose(arrive - pick, M.LOOM_WIDTH / M.SHUTTLE_V)
    assert np.allclose(np.diff(beat), 60.0 / M.LOOM_PPM)
    on = onsets(R("industry", kind="loom"), 0.2, 0.02)
    assert all(near(on, t, 0.01) for t in np.concatenate([pick, arrive]))


@pytest.mark.parametrize("kind", ["watermill", "windmill"])
def test_mill_buckets_sails_and_cogs(kind):
    rpm, passes, mesh, stone, _ = M.mill_rates(kind)
    a, b, c, d = M.WATER_GEARS if kind == "watermill" else M.WIND_GEARS
    assert stone == pytest.approx(rpm * a / b * c / d)
    y = R("industry", kind=kind)
    assert env_rate(y, 0.5, 6.0, (200, 800)) == pytest.approx(passes, rel=0.05)
    assert env_rate(y, 5.0, 30.0, (300, 3000)) == pytest.approx(mesh, rel=0.03)


def test_hand_pump_gushes_only_once_primed():
    st, T = M.pump_strokes(8.0), 60.0 / M.PUMP_SPM
    y = R("industry", kind="hand_pump")
    dry = rms(bp(seg(y, st[0] + 0.1, st[0] + 0.4 * T), 120, 800))
    wet = rms(bp(seg(y, st[M.PUMP_PRIME] + 0.1, st[M.PUMP_PRIME] + 0.4 * T), 120, 800))
    assert wet > 2.5 * dry


def test_foundry_sizzle_lasts_mass_over_flow():
    a, b = M.pour_window()
    assert b - a == pytest.approx(M.POUR_KG / M.POUR_KGS)
    y = R("industry", kind="foundry")
    assert rms(bp(seg(y, a + 1.0, b - 1.0), 3000, 8000)) > 1.5 * rms(bp(seg(y, b + 0.3, len(y) / SR - 0.3), 3000, 8000))


# ------------------------------------------------------------------ medical
def test_mri_spin_echo_knocks_once_a_tr():
    on = onsets(R("medical_device", kind="mri", sequence="spin_echo"), 0.3, 0.2)
    assert np.allclose(np.diff(on), M.MRI_SEQ["spin_echo"][0], atol=0.002)


def test_mri_gradient_echo_buzz_and_epi_line():
    y = R("medical_device", kind="mri", sequence="gradient_echo")
    assert env_rate(seg(y, 0.5, 5.5), 80, 200) == pytest.approx(1.0 / M.MRI_SEQ["gradient_echo"][0], rel=0.02)
    y = R("medical_device", kind="mri", sequence="epi")
    assert peak_hz(seg(y, 0.5, 5.5), 500, 1600) == pytest.approx(1.0 / (2.0 * M.MRI_SEQ["epi"][2]), rel=0.02)
    y = R("medical_device", kind="mri", sequence="spin_echo", rate=4.0)
    assert np.median(np.diff(onsets(y, 0.3, 0.1))) == pytest.approx(0.25, abs=0.002)


def test_ct_whir_pulses_once_a_turn_and_anode_whine():
    y = R("medical_device", kind="ct_scanner", dur=10.0)
    assert env_rate(seg(y, 3.2, 7.2), 1.0, 4.0, (200, 3000)) == pytest.approx(1.0 / M.CT_ROT_S, rel=0.05)
    assert peak_hz(seg(y, 3.0, 7.0), 120, 200) == pytest.approx(M.CT_ANODE_RPM / 60.0, rel=0.01)


def test_ultrasound_doppler_follows_the_flow():
    assert M.doppler_hz(1.0) == pytest.approx(2 * M.US_PROBE * 0.5 / M.US_C)
    y = R("medical_device", kind="ultrasound")
    T = 60.0 / M.HEART_BPM
    sys_ = np.median([peak_hz(seg(y, k * T + 0.09, k * T + 0.11), 600, 3000) for k in range(1, 5)])
    assert sys_ == pytest.approx(M.doppler_hz(M.US_V[0]), rel=0.06)
    dia = np.median([peak_hz(seg(y, k * T + 0.55, k * T + 0.65), 100, 1000) for k in range(1, 4)])
    assert dia == pytest.approx(M.doppler_hz(float(M.flow_velocity(0.6))), rel=0.15)


def test_defibrillator_whine_rises_as_sqrt_of_time():
    T = M.DEFIB_CHARGE_S
    assert M.defib_whine_hz(T / 4) == pytest.approx(0.5 * sum(M.DEFIB_HZ))
    y = R("medical_device", kind="defibrillator")
    for fr in (0.25, 0.5, 0.9):
        tt = 0.3 + fr * T
        assert peak_hz(seg(y, tt - 0.02, tt + 0.02), 400, 4000) == pytest.approx(float(M.defib_whine_hz(fr * T)), rel=0.02)


# ------------------------------------------------------------------ toys
def test_top_spin_down_law_and_precession():
    t = np.linspace(0, 5, 5001)
    f = M.top_spin(t)
    a, b = M.TOP_DRAG
    assert np.allclose(np.gradient(f, t)[100:-100], -a - b * f[100:-100], rtol=1e-3)
    assert M.top_spin(M.top_stop_time()) == pytest.approx(0.0, abs=1e-9)
    assert M.precession_hz(4.0) == pytest.approx(2.0 * M.precession_hz(8.0))
    y = R("toy_motion", kind="spinning_top")
    assert env_rate(seg(y, 0.6, 1.4), 10, 35, (1500, 5000)) == pytest.approx(float(M.top_spin(0.8)), rel=0.05)


def test_yoyo_fall_time_and_jerk():
    a, Tf = M.yoyo_accel(), M.yoyo_fall_time()
    assert M.YOYO[4] * Tf + 0.5 * a * Tf ** 2 == pytest.approx(M.YOYO[3])
    m, r, Rr = M.YOYO[:3]
    assert a == pytest.approx(9.81 * m * r * r / (m * r * r + 0.5 * m * Rr * Rr))
    assert near(onsets(R("toy_motion", kind="yo_yo"), 0.3, 0.05), 0.2 + Tf, 0.01)


def test_baby_rattle_hits_at_each_reversal():
    on = onsets(R("toy_motion", kind="baby_rattle"), 0.3, 0.06, 5.0)
    assert np.median(np.diff(on)) == pytest.approx(0.5 / M.RATTLE_HZ, rel=0.05)


# ------------------------------------------------------------------ fire
def test_ember_ticks_thin_as_it_cools():
    t = np.arange(M._n(16.0)) / M.P
    at = M._poisson_times(M.ember_rate(t, 600.0, 8.0), np.random.default_rng(1))
    n1, n2 = np.sum(at < 8.0), np.sum(at >= 8.0)
    assert n2 / n1 == pytest.approx(math.exp(-1.0), rel=0.1)
    assert rms(R("combustion", kind="embers")) > 0


def test_gas_explosion_is_a_slow_low_whump():
    tau = M.deflagration_rise()
    assert tau == pytest.approx(M.DEFLAG[0] / (M.DEFLAG[1] * M.DEFLAG[2] * M.DEFLAG[3]))
    y = R("combustion", kind="gas_explosion")
    e = np.convolve(bp(y, 20, 200) ** 2, np.ones(480) / 480, "same")
    assert np.argmax(e) / SR - 0.3 == pytest.approx(tau, rel=0.15)

    def cen(x):
        f, p = signal.welch(x, SR, nperseg=4096)
        return float(np.sum(f * p) / np.sum(p))
    assert cen(seg(y, 0.2, 1.0)) < 0.1 * cen(R("explosion")[: int(0.8 * SR)])


def test_wood_stove_roars_on_the_flue_quarter_wave():
    assert M.flue_hz() == pytest.approx(20.05 * math.sqrt(M.FLUE[1]) / (4 * M.FLUE[0]))
    assert peak_hz(seg(R("combustion", kind="wood_stove"), 5.0, 9.5), 20, 80) == pytest.approx(M.flue_hz(), rel=0.05)


# ------------------------------------------------------------------ metro
def test_rubber_metro_guide_bar_joints():
    jt = M.guide_joint_times(50.0, 8.0)
    assert np.allclose(jt[1::2] - jt[::2], M.METRO_BOGIE / (50.0 / 3.6))
    on = onsets(bp(R("rubber_metro"), 40, 300), 0.3, 0.05, 5.0)
    assert all(near(on, t, 0.03) for t in jt[jt < 7.0])


# ------------------------------------------------------------------ smoke
JOBS = ([("industry", {"kind": k}) for k in M.INDUSTRY] + [("medical_device", {"kind": k}) for k in M.MEDICAL_DEVICES]
        + [("medical_device", {"kind": "mri", "sequence": q}) for q in M.MRI_SEQ] + [("toy_motion", {"kind": k}) for k in M.TOYS]
        + [("combustion", {"kind": k}) for k in M.COMBUSTION] + [("rubber_metro", {"phase": p}) for p in ("run", "start", "stop")])


@pytest.mark.parametrize("name,kw", JOBS, ids=[f"{n}-{'-'.join(map(str, k.values()))}" for n, k in JOBS])
def test_render_all(name, kw):
    for sr in (22050, 44100):
        y = R(name, sr=sr, **kw)
        assert y.ndim == 1 and len(y) > sr and np.all(np.isfinite(y))
        assert 0.1 < np.max(np.abs(y)) < 1.5
        assert abs(y[0]) < 1e-3 and abs(y[-1]) < 1e-3
        assert abs(float(np.mean(y))) < 1e-2


def test_deterministic_and_seeded():
    a, b, c = R("industry", kind="loom", seed=3), R("industry", kind="loom", seed=3), R("industry", kind="loom", seed=4)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
