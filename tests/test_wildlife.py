"""soundsynth.wildlife: model predictions (F0, carrier, pulse and stroke rates, click inter-pulse interval, flap rate against mass,
bell strike rate) and a render-all smoke test.

Run:  uv run --with pytest pytest tests/test_wildlife.py -q
"""
import numpy as np
import pytest
from scipy import signal

import soundsynth.creatures as C
import soundsynth.wildlife as W
from soundsynth import sfx as X

SR = 48000
NAMES = sorted(k for k, v in X.REGISTRY.items() if v["fn"].__module__ == "soundsynth.wildlife")


def R(name, sr=SR, **kw):
    return X.REGISTRY[name]["fn"](sr=sr, **kw)


def peak_hz(y, lo, hi, sr=SR):
    s = np.abs(np.fft.rfft(y * np.hanning(len(y))))
    f = np.fft.rfftfreq(len(y), 1 / sr)
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(s[m])])


def f0_acf(y, lo, hi, sr=SR):
    y = y - y.mean()
    a = signal.correlate(y, y, "full", method="fft")[len(y) - 1:]
    lags = np.arange(int(sr / hi), int(sr / lo))
    return sr / lags[np.argmax(a[lags])]


def env_rate(y, lo, hi, sr=SR):
    """Strongest amplitude-modulation frequency in [lo, hi] Hz."""
    e = signal.decimate(np.abs(signal.hilbert(y)), 10)
    e = e - e.mean()
    s = np.abs(np.fft.rfft(e * np.hanning(len(e))))
    f = np.fft.rfftfreq(len(e), 10 / sr)
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(s[m])])


def onsets(y, sr=SR, ms=3.0, thresh=0.3, gap=0.05):
    w = int(sr * ms / 1000)
    e = np.sqrt(np.convolve(y * y, np.ones(w) / w, "same"))
    p, _ = signal.find_peaks(e, height=thresh * e.max(), distance=int(gap * sr))
    return p / sr


def centroid(y, sr=SR):
    f, p = signal.welch(y, sr, nperseg=4096)
    return float(np.sum(f * p) / np.sum(p))


def band_frac(y, lo, hi, sr=SR):
    f, p = signal.welch(y, sr, nperseg=8192)
    return float(p[(f >= lo) & (f <= hi)].sum() / p.sum())


def near(a, b, tol):
    return abs(a / b - 1.0) <= tol


# ------------------------------------------------------------------ birds
BAND = {"parrot": (900, 1800), "cockatoo": (1400, 2600), "toucan": (450, 650), "hummingbird": (5000, 7500), "peacock": (550, 1100),
        "flamingo": (600, 900), "penguin": (380, 650), "albatross": (450, 1000), "pelican": (140, 200), "crane": (700, 950),
        "pheasant": (1000, 1600), "partridge": (2100, 3400), "quail": (2400, 3300), "turtle_dove": (500, 650), "eagle": (2500, 3400),
        "kookaburra": (450, 1700), "loon": (600, 1200), "loon_tremolo": (850, 1050)}


@pytest.mark.parametrize("sp", list(W.EXOTIC_BIRDS))
def test_bird_contours_in_species_band(sp):
    lo, hi = BAND[sp]
    fs = [v for s in W.bird_plan(sp, seed=1) for _, v in s["f"]]
    assert lo <= min(fs) and max(fs) <= hi


def test_bird_rates_and_specials():
    assert near(env_rate(R("exotic_bird", species="toucan"), 1, 8), 3.2, 0.15)                  # croaks ~3 a second
    assert near(env_rate(R("exotic_bird", species="loon_tremolo"), 3, 20), 9.0, 0.1)            # tremolo notes
    assert band_frac(R("exotic_bird", species="loon"), 0, 1600) > 0.9                            # loon energy below 1.6 kHz
    assert near(peak_hz(R("exotic_bird", species="hummingbird"), 20, 300), W.HUMMINGBIRD_WING_HZ, 0.05)
    assert near(env_rate(R("exotic_bird", species="stork"), 4, 30), W.STORK_CLAP_HZ, 0.1)
    words = R("exotic_bird", species="parrot", text="hello there")[-int(0.6 * SR):]
    assert near(f0_acf(words, 250, 1000), W.PARROT_PITCH, 0.2)


def test_flap_rate_scales_with_mass():
    m = np.array([0.003, 0.4, 8.0])
    f = np.array([W.flap_hz(x) for x in m])
    assert np.allclose(np.diff(np.log(f)) / np.diff(np.log(m)), -1.0 / 3.0)
    for x, fx in zip(m, f):
        assert near(env_rate(R("animal_motion", kind="wingbeat", mass=float(x), dur=3.0), 0.5, 80), fx, 0.08)


# ------------------------------------------------------------------ night choruses
def test_coqui_two_notes():
    y = R("night_chorus", kind="coqui", frogs=1, dur=4.0)
    (_, co), (_, a, b) = W.COQUI
    assert near(peak_hz(y, 900, 1500), co, 0.03)
    assert a * 0.97 <= peak_hz(y, 1700, 2600) <= b * 1.03


@pytest.mark.parametrize("temp", [16.0, 24.0])
def test_toad_trill_follows_temperature(temp):
    y = R("night_chorus", kind="toad", frogs=1, temp=temp, dur=4.0)
    assert near(env_rate(y, 10, 80), W.toad_pulse_rate(temp), 0.05)


def test_tree_frog_and_nightjar_rates():
    y = R("night_chorus", kind="tree_frog", frogs=1, dur=4.0)
    assert near(env_rate(y, 1, 8), W.TREE_FROG["call_rate"], 0.15)
    assert near(env_rate(y, 60, 200), W.TREE_FROG["pulse"], 0.05)
    r = env_rate(R("night_chorus", kind="nightjar", frogs=1, dur=12.0), 15, 60)
    assert min(abs(r - q) / q for q in W.NIGHTJAR["rates"]) < 0.05


# ------------------------------------------------------------------ mammals
def test_mammal_f0_and_components():
    f, lo, hi = W.GIRAFFE_HUM
    assert near(f0_acf(R("mammal_species", species="giraffe"), lo, 200), f, 0.08)
    assert near(f0_acf(R("mammal_species", species="koala")[int(0.1 * SR):int(0.8 * SR)], 15, 80), W.KOALA["f0"], 0.08)
    lo, hi = W.FOX_WHINE
    assert lo <= f0_acf(R("mammal_species", species="fox")[:int(0.9 * SR)], 250, 1500) <= hi
    e = R("mammal_species", species="elk")                                                     # biphonation
    assert W.ELK["high"][0] <= peak_hz(e, 800, 2500) <= W.ELK["high"][1]
    assert near(peak_hz(e, 80, 300), W.ELK["low"], 0.1)
    assert 2000 <= peak_hz(R("mammal_species", species="marmot"), 1000, 5000) <= 2500


def test_mammal_stroke_rates():
    assert near(env_rate(R("mammal_species", species="leopard"), 0.5, 5), 1.0 / W.LEOPARD_STROKE, 0.05)
    assert near(env_rate(R("mammal_species", species="hippo")[int(0.8 * SR):], 0.5, 6), 1.0 / W.HIPPO_HONK, 0.05)


# ------------------------------------------------------------------ marine
@pytest.mark.parametrize("length", [9.0, 12.0, 15.0])
def test_sperm_whale_inter_pulse_interval(length):
    ipi = W.sperm_ipi_ms(length)
    assert abs(4.833 + 1.453 * ipi - 0.001 * ipi ** 2 - length) < 1e-9
    y = R("marine", kind="sperm_whale", length=length, dur=3.0)
    i = int(np.argmax(np.abs(y)))
    seg = y[max(0, i - int(0.01 * SR)):i + int(0.03 * SR)]
    assert near(1000.0 / f0_acf(seg, 1000.0 / 9.0, 1000.0 / 1.5), ipi, 0.03)


def test_sperm_ipi_spans_measured_range():
    assert 2.0 <= W.sperm_ipi_ms(8.0) and W.sperm_ipi_ms(14.0) <= 6.6


def test_click_and_knock_spacing():
    t = onsets(R("marine", kind="sperm_whale", dur=8.0), gap=0.3)
    assert near(1.0 / np.median(np.diff(t)), W.SPERM["rate_male"], 0.06)
    t = onsets(R("marine", kind="walrus", dur=8.0)[:int(6.4 * SR)], gap=0.5)
    assert near(np.median(np.diff(t)), W.WALRUS_KNOCK_S, 0.06)


def test_marine_spectra():
    assert near(peak_hz(R("marine", kind="seal")[:int(1.1 * SR)], 300, 5000), W.SEAL_KNOCK_HZ, 0.05)
    lo, hi = W.SHRIMP_BAND
    assert lo <= peak_hz(R("marine", kind="snapping_shrimp"), 500, 20000) <= hi
    for m in (120.0, 220.0):
        assert near(f0_acf(R("marine", kind="fish_grunt", muscle=m), 60, 400), m, 0.03)
    assert near(peak_hz(R("marine", kind="sea_urchin", diameter=0.06), 200, 4000), W.urchin_hz(0.06), 0.08)
    orca = R("marine", kind="orca")[int(0.3 * SR):int(0.6 * SR)]
    lo, hi = min(v for _, v in W.ORCA["prr"]), max(v for _, v in W.ORCA["prr"])
    assert lo <= f0_acf(orca, 400, 2000) <= hi


def test_snapping_shrimp_event_rate():
    t = onsets(R("marine", kind="snapping_shrimp", rate=6.0, dur=10.0, seed=2), ms=1.0, thresh=0.02, gap=0.01)
    assert 30 <= len(t) <= 90


# ------------------------------------------------------------------ insects
def test_insect_wingbeats_and_pulses():
    assert near(f0_acf(R("insect_species", kind="bumblebee", proximity=1.0, dur=2.0), 80, 260), W.WINGBEAT["bumblebee"][0], 0.06)
    assert centroid(R("insect_species", kind="hornet")) < centroid(R("insect_species", kind="wasp"))
    assert near(env_rate(R("insect_species", kind="locust"), 5, 60), W.LOCUST_HZ, 0.1)
    assert near(peak_hz(R("insect_species", kind="hive"), 100, 400), W.BEE_HUM, 0.1)
    t = onsets(R("insect_species", kind="termites", count=1, dur=3.0, seed=4), ms=1.0, thresh=0.25, gap=0.02)
    d = np.diff(t)
    assert near(np.median(d[d < 0.06]), 1.0 / W.TERMITE["knock_hz"], 0.1)


@pytest.mark.parametrize("sp", list(W.CICADAS))
def test_cicada_species_carrier_and_pulse_rate(sp):
    fc, _q, pr, _p = W.CICADAS[sp]
    y = R("insect_species", kind="cicada", species=sp)
    assert near(peak_hz(y, 500, 15000), fc, 0.08)
    assert near(env_rate(y, 100, 800), pr, 0.03)


# ------------------------------------------------------------------ bells, movement, scenes
@pytest.mark.parametrize("kind", list(W.BELLS))
def test_bell_pitch_and_strike_rate(kind):
    f0, _tau, mass = W.BELLS[kind]
    y = R("animal_bell", kind=kind, animals=1, walk=1.0, dur=8.0)
    assert near(peak_hz(y, 200, 4000), f0, 0.15)
    assert near(env_rate(y, 0.5, 6), W.bell_strike_rate(mass), 0.08)


@pytest.mark.parametrize("mass", [8.0, 30.0])
def test_paws_follow_trot_rate(mass):
    y = R("animal_motion", kind="paws_wood", mass=mass, dur=4.0)
    assert near(env_rate(y, 1, 20), C.stride_pace("trot", mass) / 60.0, 0.05)


def test_swim_strokes_and_dive_size():
    t = onsets(R("animal_motion", kind="swim", mass=25.0, dur=4.0), ms=20.0, thresh=0.3, gap=0.2)
    assert near(1.0 / np.median(np.diff(t)), W.paddle_hz(25.0), 0.15)
    assert centroid(R("animal_motion", kind="dive", mass=80.0)) < centroid(R("animal_motion", kind="dive", mass=2.0))


def test_farm_scenes_reuse_animal_voices():
    from soundsynth import scenes as S
    want = {"barnyard": {"chicken", "farm_bird", "pig"}, "cowshed": {"moo", "animal_bell"}, "sheep_flock": {"sheep", "animal_bell"},
            "beehive": {"insect_species", "bee"}}
    for k, names in want.items():
        assert names <= {layer["sfx"] for layer in S.SCENES[k]["layers"]}
    y = S.build("sheep_flock", 22050, dur=3.0, seed=1)["out"]
    assert y.shape == (3 * 22050, 2) and np.all(np.isfinite(y)) and np.abs(y).max() <= 0.9 + 1e-9


# ------------------------------------------------------------------ smoke
CASES = ([("exotic_bird", dict(species=s)) for s in W.BIRDS] + [("night_chorus", dict(kind=k, dur=3.0)) for k in W.CHORUS_KINDS]
         + [("mammal_species", dict(species=s)) for s in W.MAMMALS] + [("marine", dict(kind=k, dur=3.0)) for k in W.MARINE]
         + [("insect_species", dict(kind=k, dur=2.0)) for k in W.INSECTS]
         + [("insect_species", dict(kind="cicada", species=s, dur=2.0)) for s in W.CICADAS]
         + [("animal_bell", dict(kind=k, dur=3.0)) for k in W.BELLS] + [("animal_motion", dict(kind=k, dur=2.0)) for k in W.MOTION])


def test_cases_cover_every_entry():
    assert {c[0] for c in CASES} == set(NAMES)


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
@pytest.mark.parametrize("name,kw", CASES, ids=[f"{n}-{list(k.values())[0]}" + ("-" + k["species"] if "species" in k and "kind" in k else "") for n, k in CASES])
def test_render_all(name, kw, sr):
    y = R(name, sr=sr, **kw)
    assert y.ndim == 1 and np.all(np.isfinite(y)) and np.abs(y).max() < 1.5
    assert abs(y.mean()) < 0.02 and abs(y[0]) < 0.05 and abs(y[-1]) < 0.05
    assert np.array_equal(y, R(name, sr=sr, **kw))
