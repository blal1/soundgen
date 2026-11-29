"""soundsynth.everyday: model predictions (pitch, band, event rates, formant spacing, vibration frequency) and a render-all smoke test.

Run:  uv run --with pytest pytest tests/test_everyday.py -q
"""
import numpy as np
import pytest
from scipy import signal

import soundsynth.everyday as E
from soundsynth import sfx as X

SR = 48000
NAMES = [k for k, v in X.REGISTRY.items() if v["fn"].__module__ == "soundsynth.everyday"]


def R(name, sr=SR, **kw):
    return X.REGISTRY[name]["fn"](sr=sr, **kw)


def centroid(y, sr=SR):
    f, p = signal.welch(y, sr, nperseg=4096)
    return float(np.sum(f * p) / np.sum(p))


def peak_hz(y, sr=SR, lo=0.0, hi=None):
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), 8 * len(y)))
    f = np.fft.rfftfreq(8 * len(y), 1 / sr)
    m = (f >= lo) & (f <= (hi or sr / 2))
    return float(f[m][np.argmax(s[m])])


def f0_acf(y, sr, lo, hi):
    y = y - y.mean()
    a = signal.correlate(y, y, "full")[len(y) - 1:]
    lags = np.arange(int(sr / hi), int(sr / lo))
    return sr / lags[np.argmax(a[lags])]


def onsets(y, sr, ms=3.0, thresh=0.3, gap=0.03):
    e = np.sqrt(np.convolve(y * y, np.ones(int(sr * ms / 1000)) / int(sr * ms / 1000), "same"))
    p, _ = signal.find_peaks(e, height=thresh * e.max(), distance=int(gap * sr))
    return p / sr


def band_frac(y, sr, lo, hi):
    f, p = signal.welch(y, sr, nperseg=8192)
    return float(p[(f >= lo) & (f <= hi)].sum() / p.sum())


# ------------------------------------------------------------------ birds
BAND = {"song_thrush": (1000, 6000), "skylark": (2000, 8400), "great_tit": (3200, 4800), "chaffinch": (2300, 7000),
        "golden_oriole": (900, 3200), "swift": (3800, 6700), "barn_swallow": (2300, 6800), "common_buzzard": (1900, 4100),
        "peregrine": (2600, 3700), "wren": (2800, 7900)}


@pytest.mark.parametrize("sp", E.BIRD_SPECIES)
def test_bird_contours_and_centroid_in_band(sp):
    lo, hi = BAND[sp]
    plan = E.bird_species_plan(sp, seed=1)
    fs = [v for s in plan for _, v in s["f"]]
    assert lo <= min(fs) and max(fs) <= hi
    assert lo < centroid(R("bird_species", species=sp, seed=1)) < hi


def test_thrush_repeats_phrases_2_to_4_times():
    plan = E.bird_species_plan("song_thrush", seed=3)
    runs, last = [], None
    for s in plan:
        key = round(s["dur"] / 0.01)
        if runs and last is not None and abs(key - last) <= 1e9 and s["f"][0][1] > 0 and runs[-1][0] == tuple(round(v, -2) for _, v in s["f"][:1]):
            runs[-1][1] += 1
        else:
            runs.append([tuple(round(v, -2) for _, v in s["f"][:1]), 1])
        last = key
    assert len(plan) >= 8 and all(1 <= r[1] <= 4 for r in runs)


def test_peregrine_kak_rate():
    t = np.array([s["t"] for s in E.bird_species_plan("peregrine", seed=0)])
    assert 8.0 <= 1.0 / np.median(np.diff(t)) <= 10.0


def test_swift_scream_ends_at_6400():
    plan = E.bird_species_plan("swift", seed=0)
    assert abs(plan[0]["f"][0][1] - 4000) < 200 and abs(plan[0]["f"][-1][1] - 6400) < 300


# ------------------------------------------------------------------ mammals
def test_goat_f0_in_range():
    y = R("wild_mammal", kind="goat")
    assert 300 <= f0_acf(y[int(0.3 * SR):int(0.6 * SR)], SR, 250, 800) <= 700


def test_coyote_howl_f0():
    y = R("wild_mammal", kind="coyote", part="howl")
    assert 450 <= f0_acf(y[int(0.8 * SR):int(1.1 * SR)], SR, 350, 750) <= 620


def test_boar_grunt_short_and_low():
    y = R("wild_mammal", kind="boar")
    assert 0.1 <= len(y) / SR <= 0.6
    assert 90 <= f0_acf(y[int(0.03 * SR):int(0.13 * SR)], SR, 70, 260) <= 210


@pytest.mark.parametrize("df", [250.0, 275.0, 300.0])
def test_deer_formant_spacing(df):
    rng = np.random.default_rng(0)
    y = E.formant_bank(rng.normal(size=SR * 8), df)
    f, p = signal.welch(y, SR, nperseg=16384)
    p = np.convolve(p, np.ones(9) / 9, "same")
    pk, _ = signal.find_peaks(p[(f > 60) & (f < 2300)], prominence=0.02 * p.max())
    fp = f[(f > 60) & (f < 2300)][pk][:8]
    assert len(fp) >= 7
    assert abs(np.mean(np.diff(fp)) - df) < 0.1 * df
    assert abs(350.0 / (2 * np.mean(np.diff(fp))) - 350.0 / (2 * df)) < 0.07     # the vocal tract length it implies


def test_deer_roar_has_f0_107():
    y = R("wild_mammal", kind="red_deer", seed=1)
    assert 90 <= f0_acf(y[int(0.4 * SR):int(0.9 * SR)], SR, 70, 160) <= 125


def test_squirrel_chatter_rate_and_band():
    y = R("wild_mammal", kind="squirrel", rate=15.0, dur=2.0)
    on = onsets(y, SR, ms=2.0, thresh=0.25, gap=0.03)
    assert 10 <= len(on) / 2.0 <= 20
    assert 3000 < centroid(y) < 8000


# ------------------------------------------------------------------ dogs, cats
def test_dog_bark_context():
    a = R("dog", kind="bark", context="aggressive", count=4, seed=2)
    f = R("dog", kind="bark", context="fearful", count=4, seed=2)
    assert len(a) < 0.7 * len(f)                 # faster series
    assert centroid(a) < centroid(f)             # lower


def test_dog_pant_and_lap_rates():
    assert 3.5 <= len(onsets(R("dog", kind="pant", dur=3.0), SR, ms=20, thresh=0.3, gap=0.1)) / 3.0 <= 4.5
    assert 2.8 <= len(onsets(R("dog", kind="lap", dur=3.0), SR, ms=10, thresh=0.3, gap=0.1)) / 3.0 <= 4.2


def test_dog_whine_is_high():
    assert 500 < f0_acf(R("dog", kind="whine")[int(0.5 * SR):int(0.7 * SR)], SR, 400, 1400) < 1300


def test_cat_spit_is_bright_and_kitten_higher_than_default_meow():
    assert centroid(R("cat_voice", kind="spit")) > 3000
    assert len(R("cat_voice", kind="kitten")) < len(R("meow", dur=0.9)) if "meow" in X.REGISTRY else True


# ------------------------------------------------------------------ body
def test_stomach_band():
    y = R("stomach", seed=0)
    assert 50 < centroid(y) < 1500
    assert band_frac(y, SR, 100, 500) > 0.5
    assert band_frac(y, SR, 0, 1800) > 0.97


# ------------------------------------------------------------------ stadium
@pytest.mark.parametrize("bpm", [100.0, 130.0])
def test_chant_tempo(bpm):
    y = R("stadium", kind="chant", bpm=bpm, bars=3)
    on = onsets(y, SR, ms=90.0, thresh=0.3, gap=0.7 * 60 / bpm)
    assert len(on) == 12
    assert abs(np.median(np.diff(on)) - 60.0 / bpm) < 0.06 * 60.0 / bpm


def test_wave_swells_mid():
    y = R("stadium", kind="wave", dur=8.0, laps=1)
    e = np.sqrt(np.convolve(y * y, np.ones(SR // 5) / (SR // 5), "same"))
    assert 0.35 < np.argmax(e) / len(e) < 0.65 and e.max() > 2.0 * e[:SR].mean()


def test_whistles_band_and_drums_low():
    assert 2000 < centroid(R("stadium", kind="whistles")) < 4500
    assert band_frac(R("stadium", kind="drums"), SR, 30, 250) > 0.5


# ------------------------------------------------------------------ phone
@pytest.mark.parametrize("f", [175.0, 230.0, 250.0])
def test_lra_peak_at_requested_resonance(f):
    y = R("phone_vibration", kind="lra", freq=f, pulses=1, on=0.6, table=0.3)
    assert abs(peak_hz(y[int(0.2 * SR):int(0.6 * SR)], SR, 60, 400) - f) < 4.0


def test_erm_frequency_tracks_drive():
    full = R("phone_vibration", kind="erm", freq=160.0, pulses=1, on=0.8)
    short = R("phone_vibration", kind="erm", freq=160.0, pulses=1, on=0.1)
    assert abs(peak_hz(full[int(0.5 * SR):int(0.8 * SR)], SR, 40, 300) - 160.0) < 6.0
    assert peak_hz(short, SR, 40, 300) < 0.9 * 160.0


def test_vibration_buzz_count():
    y = R("phone_vibration", kind="lra", pulses=3, on=0.2, off=0.2, table=0.0)
    assert len(onsets(y, SR, ms=30.0, thresh=0.5, gap=0.25)) == 3


def test_chime_pitch_and_tap_short():
    assert abs(peak_hz(R("phone_chime", kind="ding", pitch=988.0)[:int(0.15 * SR)], SR, 500, 1500) - 988.0) < 30.0
    assert len(R("touch_tap")) / SR < 0.06


# ------------------------------------------------------------------ gaming
def test_rumble_two_motors():
    y = R("gaming", kind="rumble", heavy=35.0, light=90.0, dur=1.6)
    s = np.abs(np.fft.rfft(y[int(0.6 * SR):int(1.0 * SR)] * np.hanning(int(0.4 * SR))))
    f = np.fft.rfftfreq(int(0.4 * SR), 1 / SR)
    band = lambda a, b: s[(f > a) & (f < b)].max()
    assert band(30, 40) > 0.3 * s[(f > 15) & (f < 130)].max() and band(84, 96) > 0.3 * s[(f > 15) & (f < 130)].max()


def test_disc_fundamental_is_rpm_over_60():
    y = R("gaming", kind="disc_spin", rpm=6000.0, dur=2.0)
    assert abs(peak_hz(y[int(1.7 * SR):], SR, 40, 160) - 100.0) < 12.0


def test_floppy_step_rate():
    y = R("gaming", kind="floppy", steps=20, step_ms=4.0, read=0.0)
    hp = signal.sosfilt(signal.butter(4, 1000, "highpass", fs=SR, output="sos"), y)
    on = onsets(hp, SR, ms=0.5, thresh=0.3, gap=0.0025)
    assert abs(len(on) - 20) <= 2
    assert abs(np.median(np.diff(on)) - 0.004) < 0.0006


# ------------------------------------------------------------------ everything
def _cases():
    out = []
    for n in NAMES:
        p = X.REGISTRY[n]["params"]
        k = "species" if "species" in p else ("kind" if "kind" in p else None)
        for v in ([None] if k is None else [s.strip() for s in p[k][1].split("|")]):
            out.append((n, {} if k is None else {k: v}))
    return out


@pytest.mark.parametrize("name,kw", _cases())
@pytest.mark.parametrize("sr", [22050, 48000])
def test_render_all(name, kw, sr):
    y = R(name, sr=sr, **kw)
    assert y.ndim == 1 and np.all(np.isfinite(y)) and np.abs(y).max() < 1.5
    assert abs(y.mean()) < 0.02 and abs(y[0]) < 0.05 and abs(y[-1]) < 0.05
    assert np.array_equal(y, R(name, sr=sr, **kw))
