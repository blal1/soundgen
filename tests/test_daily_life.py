"""soundsynth.daily_life: model predictions (bounce ratio, slap delay, joint spacing, spin-up whine, pump at the mains, chime order,
pipe ratio, strike count, downpipe modes, mass law, echo delay, strand hum, re-entry peak, hub motor whine) and a render-all smoke test.

Run:  uv run --with pytest pytest tests/test_daily_life.py -q
"""
import math

import numpy as np
import pytest
from scipy import signal

import soundsynth.daily_life as D
from soundsynth import sfx as X

SR = 48000


def R(name, sr=SR, **kw):
    return X.REGISTRY[name]["fn"](sr=sr, **kw)


def env(y, sr=SR, ms=3.0):
    w = max(1, int(sr * ms / 1000))
    return np.sqrt(np.convolve(y * y, np.ones(w) / w, "same"))


def onsets(y, sr=SR, thresh=0.3, gap=0.03, ms=3.0):
    e = env(y, sr, ms)
    p, _ = signal.find_peaks(e, height=thresh * e.max(), distance=max(1, int(gap * sr)))
    return p / sr


def peak_hz(y, sr, lo, hi):
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), 4 * len(y)))
    f = np.fft.rfftfreq(4 * len(y), 1 / sr)
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(s[m])])


def centroid(y, sr=SR):
    f, p = signal.welch(y, sr, nperseg=4096)
    return float(np.sum(f * p) / np.sum(p))


def env_rate(y, sr, lo, hi, band=None):
    """Strongest modulation frequency of the envelope (optionally of a band) between lo and hi Hz."""
    if band:
        y = signal.sosfilt(signal.butter(4, band, "bandpass", fs=sr, output="sos"), y)
    e = signal.resample_poly(np.abs(y), 1, 100)
    e = e - e.mean()
    return peak_hz(e, sr / 100, lo, hi)


# ------------------------------------------------------------------ footwear
def test_flip_flop_slap_follows_heel_rise():
    heel, slap = D.flip_flop_times(4)
    assert np.allclose(slap - heel, D.FLIP_HEEL_OFF * 2 * 60 / D.WALK_PACE)
    y = R("footwear", kind="flip_flops", steps=4)
    on = onsets(y, thresh=0.15, gap=0.08)
    for t in slap:
        assert np.min(np.abs(on - t)) < 0.02


def test_roller_skate_joint_pairs():
    front, rear = D.skate_joint_times(3.0, 4.0)
    assert np.allclose(rear - front, D.SKATE_WHEELBASE / 3.0)
    assert np.allclose(np.diff(front), D.SLAB / 3.0)


def test_wheelchair_caster_ticks_once_a_turn():
    assert D.caster_period(1.0) == pytest.approx(2 * math.pi * 0.0635, rel=1e-6)
    y = R("footwear", kind="wheelchair", steps=4, speed=1.0)
    yb = signal.sosfilt(signal.butter(4, (4000, 11000), "bandpass", fs=SR, output="sos"), y)
    assert np.median(np.diff(onsets(yb, thresh=0.3, gap=0.1))) == pytest.approx(D.caster_period(1.0), rel=0.02)


# ------------------------------------------------------------------ sport
def test_ping_pong_intervals_shrink_by_restitution():
    t, v = D.table_bounce_times(0.3)
    d = np.diff(t)
    assert d[0] == pytest.approx(2 * D.TT_E * math.sqrt(2 * 9.81 * 0.3) / 9.81, rel=1e-6)
    assert np.allclose(d[1:6] / d[:5], D.TT_E, rtol=1e-6)
    on = onsets(R("sport_hit", kind="ping_pong"), thresh=0.2, gap=0.05)
    r = np.diff(on)[:5]
    assert np.allclose(r[1:] / r[:-1], D.TT_E, rtol=0.05)


def test_shuttle_speed_halves_at_drag_time():
    th = D.SHUTTLE_VT ** 2 / (9.81 * D.SHUTTLE_V0)
    assert D.shuttle_speed(th) == pytest.approx(D.SHUTTLE_V0 / 2)
    y = R("sport_hit", kind="badminton")
    e = env(y, ms=20)
    assert e[int(0.4 * SR)] > e[int(1.0 * SR)]


def test_blade_cantilever_ratios():
    f = D.cantilever_modes(*D.BLADE, fmin=0)
    assert f[1] / f[0] == pytest.approx(6.267, rel=1e-3)
    assert f[2] / f[0] == pytest.approx(17.547, rel=1e-3)


def test_kick_contact_spectrum_first_null():
    x = np.zeros(SR)
    hs = D.half_sine(D.KICK_T)
    x[:len(hs)] = hs
    s = np.abs(np.fft.rfft(x))
    f = np.fft.rfftfreq(SR, 1 / SR)
    m = (f > 100) & (f < 250)
    assert f[m][np.argmin(s[m])] == pytest.approx(1.5 / D.KICK_T, rel=0.05)


def test_trampoline_landing_period():
    y = R("sport_hit", kind="trampoline", height=1.0, count=4)
    on = onsets(y, thresh=0.4, gap=0.6)
    assert np.median(np.diff(on)) == pytest.approx(D.trampoline_period(1.0), rel=0.03)


# ------------------------------------------------------------------ kitchen
def test_spin_whine_rises_to_drum_speed_times_pulley():
    y = R("kitchen", kind="spin", dur=12.0)
    late = y[int(10 * SR):int(12 * SR) - 4800]
    full = 1200 / 60 * D.SPIN_PULLEY
    assert peak_hz(late, SR, 0.8 * full, 1.2 * full) == pytest.approx(full, rel=0.02)
    early = y[int(2.5 * SR):int(3.0 * SR)]
    f_early = D.spin_rpm(2.75, 12.0) / 60 * D.SPIN_PULLEY
    assert peak_hz(early, SR, 0.5 * f_early, 1.5 * f_early) == pytest.approx(f_early, rel=0.1)


@pytest.mark.parametrize("mains", [50.0, 60.0])
def test_espresso_pump_strokes_at_the_mains(mains):
    y = R("kitchen", kind="espresso", mains=mains)
    seg = y[int(1.0 * SR):int(3.0 * SR)]
    e = env(seg, ms=1.0)
    assert env_rate(seg, SR, 30, 80) == pytest.approx(mains, rel=0.03) or peak_hz(e - e.mean(), SR, 30, 80) == pytest.approx(mains, rel=0.03)


def test_pressure_cooker_rocks_at_its_rate():
    y = R("kitchen", kind="pressure_cooker")
    assert env_rate(y[int(2 * SR):], SR, 1.0, 5.0) == pytest.approx(D.ROCK_HZ, rel=0.05)


def test_toaster_pops_at_the_end():
    y = R("kitchen", kind="toaster", dur=6.0)
    assert np.argmax(np.abs(y)) / SR == pytest.approx(5.0, abs=0.05)


def test_fryer_dies_away():
    y = R("kitchen", kind="fryer")
    e = env(y, ms=200)
    a, b = e[int(1.5 * SR)], e[int((1.5 + D.FRY_TAU) * SR)]
    assert 0.2 < b / a < 0.85


# ------------------------------------------------------------------ city
def test_vending_can_lands_after_free_fall():
    y = R("city_machine", kind="vending_machine")
    t = np.argmax(np.abs(y)) / SR
    assert t == pytest.approx(2.8 + math.sqrt(2 * D.VEND_DROP / 9.81), abs=0.02)


def test_turnstile_ratchet_clicks():
    c = D.turnstile_clicks()
    assert len(c) == D.TURNSTILE_CLICKS and np.all(np.diff(c) > 0)
    y = R("city_machine", kind="turnstile")
    seg = y[int(0.78 * SR):int(1.62 * SR)]
    assert len(onsets(seg, thresh=0.3, gap=0.015, ms=1.0)) == D.TURNSTILE_CLICKS


def test_mixer_surges_twice_a_turn():
    y = R("city_machine", kind="concrete_mixer", dur=15.0)
    assert env_rate(y, SR, 0.2, 1.0) == pytest.approx(D.MIXER_BLADES * D.MIXER_RPM / 60, rel=0.1)


def test_rope_hum_at_strand_rate():
    rng = np.random.default_rng(0)
    y = D._rope_hum(np.full(SR * 2, 2.5), 0.04, rng)
    assert peak_hz(y, SR, 20, 120) == pytest.approx(D.rope_hum_hz(2.5, 0.04), rel=0.01)


def test_sweeper_broom_modulation():
    y = R("city_machine", kind="street_sweeper")
    assert env_rate(y, SR, 3, 12, band=(2500, 5000)) == pytest.approx(D.BROOM_RPM / 60 * D.BROOM_ROWS, rel=0.05)


def test_garbage_truck_two_bin_bangs():
    y = R("city_machine", kind="garbage_truck")
    on = onsets(y[int(3.0 * SR):int(4.0 * SR)], thresh=0.5, gap=0.2) + 3.0
    assert len(on) == 2 and np.allclose(on, D.GARBAGE_BANGS, atol=0.02)


# ------------------------------------------------------------------ clocks
def test_westminster_changes():
    notes = [n for _, n in D.westminster_plan(2)]
    assert notes == ["E4", "G#4", "F#4", "B3", "E4", "F#4", "G#4", "E4"]
    full = D.westminster_plan(4, hour=3)
    assert len(full) == 16 + 3 and [n for _, n in full[-3:]] == ["E3"] * 3
    assert [n for _, n in D.westminster_plan(1)] == ["G#4", "F#4", "E4", "B3"]


def test_westminster_render_onsets():
    y = R("chime_clock", kind="westminster", quarter=1, hour=0)
    on = onsets(y, thresh=0.25, gap=0.5)
    assert np.allclose(on[:4] - on[0], [0, 0.6, 1.2, 1.8], atol=0.03)


def test_cuckoo_pipes_a_minor_third_and_one_call_an_hour():
    hi, lo = D._pipe(D.CUCKOO[0], 0.3, 0), D._pipe(D.CUCKOO[1], 0.3, 0)
    fh, fl = peak_hz(hi, SR, 400, 1200), peak_hz(lo, SR, 400, 1200)
    assert fh / fl == pytest.approx(2 ** (3 / 12), rel=0.005)
    s = np.abs(np.fft.rfft(lo))
    f = np.fft.rfftfreq(len(lo), 1 / SR)
    band = lambda k: s[np.abs(f - k * fl) < 15].max()
    assert band(3) > 10 * band(2)          # stopped pipe: odd harmonics only
    y = R("chime_clock", kind="cuckoo", hour=4)
    on = onsets(y, thresh=0.4, gap=0.8)
    assert len(on[(on > 0.4) & (on < 0.5 + 4 * D.CALL_S)]) == 4


def test_grandfather_strikes_the_hour():
    y = R("chime_clock", kind="grandfather", hour=2, quarter=4)
    plan = D.westminster_plan(4, 0, 0.6)
    t0 = plan[-1][0] + 3 * 0.6
    seg = y[int((t0 - 0.2) * SR):]
    on = onsets(seg, thresh=0.5, gap=1.0)
    assert len(on) == 2 and np.allclose(np.diff(on), 2.0, atol=0.05)


# ------------------------------------------------------------------ weather
def test_downpipe_open_pipe_modes():
    f = D.downpipe_modes()
    assert f[0] == pytest.approx(343 / (2 * (3.0 + 0.064)), rel=1e-6)
    y = R("weather", kind="gutter", dur=6.0)
    fr, p = signal.welch(y, SR, nperseg=1 << 15)
    for k in range(3, 9):
        m = np.abs(fr - f[k - 1]) < 20
        assert fr[m][np.argmax(p[m])] == pytest.approx(f[k - 1], abs=4.0)


def test_rain_surfaces_ordered_by_body():
    tent = centroid(R("weather", kind="tent", dur=4.0))
    car = centroid(R("weather", kind="car_roof", dur=4.0))
    tin = centroid(R("rain_on", surface="toit", model="drops", dur=4.0))
    assert tent < car < tin


def test_sleet_brighter_with_ice():
    assert centroid(R("weather", kind="sleet", ice=0.9, dur=3.0)) > centroid(R("weather", kind="sleet", ice=0.1, dur=3.0))


def test_blizzard_highs_grow_with_wind():
    assert D.snow_flux(20.0) / D.snow_flux(10.0) == pytest.approx(8.0)

    def hi(y):
        f, p = signal.welch(y, SR, nperseg=4096)
        return p[f > 3000].sum() / p.sum()
    assert hi(R("weather", kind="blizzard", wind=30.0, dur=3.0)) > hi(R("weather", kind="blizzard", wind=8.0, dur=3.0))


# ------------------------------------------------------------------ water
def test_well_splash_after_fall_and_sound_travel():
    tsp, echo = D.well_times(20.0)
    assert tsp == pytest.approx(math.sqrt(40 / 9.81) + 20 / 343)
    y = R("water_place", kind="well", depth=20.0)
    seg = y[int((0.5 + tsp - 0.5) * SR):int((0.5 + tsp + 0.5) * SR)]
    e = env(seg, ms=2.0)
    assert np.argmax(e > 0.6 * e.max()) / SR - 0.5 == pytest.approx(0.0, abs=0.02)


def test_flutter_echo_delay():
    x = np.zeros(SR)
    x[100] = 1.0
    y = D.flutter(x, 2 * 8.0 / 343)
    p, _ = signal.find_peaks(np.abs(y), height=0.05)
    assert (p[1] - p[0]) / SR == pytest.approx(2 * 8 / 343, abs=2e-4)


def test_harbour_creaks_with_the_swell():
    y = R("water_place", kind="harbour", swell=6.0, dur=20.0)
    on = onsets(y, thresh=0.5, gap=4.0, ms=50)
    assert np.median(np.diff(on)) == pytest.approx(6.0, rel=0.1)


def test_ice_mass_law_minus_6db_per_octave():
    rng = np.random.default_rng(1)
    x = rng.standard_normal(SR * 4)
    y = D.through_ice(x, 0.1)
    f, px = signal.welch(x, SR, nperseg=8192)
    _, py = signal.welch(y, SR, nperseg=8192)
    h = 10 * np.log10(py / px)
    a, b = np.argmin(np.abs(f - 500)), np.argmin(np.abs(f - 4000))
    assert (h[b] - h[a]) / 3.0 == pytest.approx(-6.0, abs=0.8)
    assert np.mean(D.through_ice(x, 0.2) ** 2) < np.mean(y ** 2)


# ------------------------------------------------------------------ biomes
def test_biomes_registered_as_scenes():
    from soundsynth import scenes
    for k in D.BIOMES:
        assert k in scenes.SCENES
        assert all(L["opt"] or L["sfx"] in X.REGISTRY for L in scenes.SCENES[k]["layers"])
    y = R("scene", kind="savanna", dur=4.0)
    assert y.ndim == 2 and np.isfinite(y).all()


# ------------------------------------------------------------------ transport
def test_kayak_and_rowing_stroke_rates():
    for k in ("kayak", "rowing"):
        assert np.allclose(np.diff(D.stroke_times(k, 10.0)), 60 / D.STROKES_MIN[k])


def test_hovercraft_propeller_blade_rate():
    y = R("transport", kind="hovercraft", dur=4.0)
    bpf = D.HOVER_PROP[0] / 60 * D.HOVER_PROP[1]
    assert peak_hz(y, SR, 0.85 * bpf, 1.15 * bpf) == pytest.approx(bpf, rel=0.02)


def test_combine_cutterbar_clatter():
    y = R("transport", kind="combine", dur=6.0)
    assert env_rate(y, SR, 6, 14, band=(1500, 6000)) == pytest.approx(D.KNIFE_SPM / 60, rel=0.05)


def test_chairlift_sheave_clacks():
    y = R("transport", kind="chairlift", dur=8.0)
    on = onsets(y, thresh=0.5, gap=0.15)
    assert np.median(np.diff(on)[:5]) == pytest.approx(D.SHEAVE_GAP / 2.5, rel=0.05)


def test_monorail_beam_joint_pairs():
    y = R("transport", kind="monorail", dur=6.0)
    d = np.diff(onsets(y, thresh=0.5, gap=0.09))
    assert np.median(d[d < 0.5]) == pytest.approx(D.BOGIE / 15.0, rel=0.1)
    assert np.median(d[d > 0.5]) == pytest.approx(D.BEAM_L / 15.0 - D.BOGIE / 15.0, rel=0.05)


def test_maglev_stator_hum():
    assert D.maglev_hum_hz(100.0) == pytest.approx(100 / (2 * 0.258))
    y = R("transport", kind="maglev", dur=3.0)
    f = D.maglev_hum_hz(100.0)
    assert peak_hz(y, SR, 0.8 * f, 1.2 * f) == pytest.approx(f, rel=0.01)


def test_reentry_peak_q_matches_closed_form():
    t, h, v, q = D.reentry_profile()
    assert h[np.argmax(q)] == pytest.approx(D.peak_q_altitude(), rel=0.03)
    y = R("transport", kind="reentry", dur=8.0)
    e = env(y, ms=200)
    assert np.argmax(e) / SR / 8.0 == pytest.approx(np.argmax(q) / len(q), abs=0.12)


def test_lunar_rover_structure_borne():
    y = R("transport", kind="lunar_rover", dur=4.0)
    f = D.lrv_whine_hz(2.5)
    assert peak_hz(y, SR, 0.85 * f, 1.15 * f) == pytest.approx(f, rel=0.02)
    fr, p = signal.welch(y, SR, nperseg=4096)
    assert p[fr > 4000].sum() / p.sum() < 0.01


# ------------------------------------------------------------------ smoke
FAMILIES = {"footwear": D.FOOTWEAR, "sport_hit": D.SPORTS, "kitchen": D.KITCHEN, "city_machine": D.CITY, "chime_clock": D.CLOCKS,
            "weather": D.WEATHER, "water_place": D.WATERS, "transport": D.TRANSPORT, "biome": tuple(D.BIOMES)}
CASES = [(n, k) for n, ks in FAMILIES.items() for k in ks]


@pytest.mark.parametrize("name,kind", CASES)
def test_render_all(name, kind):
    kw = {"dur": 4.0} if name in ("biome", "transport", "water_place", "weather") else {}
    sr = (22050, 44100, 48000)[hash(kind) % 3]
    y = R(name, sr=sr, kind=kind, **kw)
    m = y if y.ndim == 1 else y.mean(axis=1)
    assert np.isfinite(y).all() and 0.05 < np.abs(y).max() < 1.5
    assert abs(m[0]) < 1e-3 and abs(m[-1]) < 1e-3 and abs(m.mean()) < 0.01
    if name != "biome":
        assert np.array_equal(y, R(name, sr=sr, kind=kind, **kw))
