import numpy as np
import pytest
from scipy.signal import find_peaks, hilbert

from soundsynth import filters as F
from soundsynth import world_percussion2 as W
from soundsynth.drums import REGISTRY as DRUMS, render_drum
from soundsynth.fdstring import spring_echo_time
from soundsynth.instruments import REGISTRY as INSTR, render_note
from soundsynth.notes import midi_to_freq, note_to_midi
from soundsynth.sfx import REGISTRY as SFX, render_sfx

SR = 44100
MOD = "soundsynth.world_percussion2"
DRUM_NAMES = sorted(k for k, e in DRUMS.items() if e["fn"].__module__ == MOD)
INST_NAMES = sorted(k for k, e in INSTR.items() if e["fn"].__module__ == MOD)
SFX_NAMES = sorted(k for k, e in SFX.items() if e["fn"].__module__ == MOD)


def spectrum(y, sr=SR):
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 18))
    return np.fft.rfftfreq(1 << 18, 1 / sr), s


def peak_hz(y, lo, hi, sr=SR):
    f, s = spectrum(y, sr)
    m = (f > lo) & (f < hi)
    return f[m][np.argmax(s[m])]


def band(y, lo, hi, sr=SR):
    f, s = spectrum(y, sr)
    return float(np.sum(s[(f > lo) & (f < hi)] ** 2))


def cents(a, b):
    return 1200 * np.log2(a / b)


def cents_off(y, f0):
    """Autocorrelation pitch error, as tests/test_instruments.py measures it."""
    y = y[int(0.05 * SR):int(0.05 * SR) + 16384]
    y = y - y.mean()
    ac = np.fft.irfft(np.abs(np.fft.rfft(y * np.hanning(len(y)), 4 * len(y))) ** 2)
    p = SR / f0 * 4
    lo = int(p * 0.94)
    k = lo + int(np.argmax(ac[lo:int(p * 1.06) + 2]))
    k = k + 0.5 * (ac[k - 1] - ac[k + 1]) / (ac[k - 1] - 2 * ac[k] + ac[k + 1] + 1e-20)
    return 1200 * np.log2((SR * 4 / k) / f0)


def onsets(y, ms=3.0, height=0.3, gap=0.02, sr=SR):
    e = W._env(y, sr, ms)
    pk, _ = find_peaks(e, height=height, distance=int(gap * sr), prominence=0.15)
    return pk / sr


def last_above(y, level, sr=SR):
    return np.nonzero(W._env(y, sr, 10.0) > level)[0][-1] / sr


def clean(y):
    assert np.all(np.isfinite(y)) and 0.01 < np.max(np.abs(y)) < 1.5
    assert abs(np.mean(y)) < 0.02 and abs(y[0]) < 1e-2 and abs(y[-1]) < 1e-3


def test_names_registered():
    assert len(DRUM_NAMES) == 20 and len(INST_NAMES) == 9 and SFX_NAMES == ["herd_bells", "horse_bells"]


@pytest.mark.parametrize("name", DRUM_NAMES)
@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_render_all_drums(name, sr):
    clean(render_drum(name, sr, 0.9))


@pytest.mark.parametrize("name", SFX_NAMES)
@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_render_all_sfx(name, sr):
    clean(render_sfx(name, sr, **({"dur": 3.0} if name == "herd_bells" else {"steps": 6})))


@pytest.mark.parametrize("name", INST_NAMES)
@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_render_all_instruments(name, sr):
    lo, hi = (note_to_midi(n) for n in INSTR[name]["range"].split("-"))
    for m in (lo, hi):
        y = render_note(name, midi_to_freq(m), 0.4, sr, 0.9)
        assert np.all(np.isfinite(y)) and 0.01 < np.max(np.abs(y)) < 1.5 and abs(y[-1]) < 1e-3


KINDS = {"mbira": ("dzavadzimu", "nyunga", "array"), "tank_drum": ("tank", "harmonic", "small"),
         "mineral_bar": ("lithophone", "glass_marimba", "cristallophone")}


@pytest.mark.parametrize("name", INST_NAMES)
def test_pitched_voices_hit_their_note(name):
    lo, hi = (note_to_midi(n) for n in INSTR[name]["range"].split("-"))
    for kind in KINDS.get(name, (None,)):
        p = {"kind": kind} if kind else {}
        for m in (lo, (lo + hi) // 2, hi):
            f = midi_to_freq(m)
            c = cents_off(render_note(name, f, 0.6, SR, 0.9, **p), f)
            assert abs(c) < 10, (name, kind, m, round(float(c), 1))


# membranophones ----------------------------------------------------------------------------------------------------

def test_bata_heads_and_sizes():
    enu = [peak_hz(render_drum("bata", SR, 1.0, kind=k), 50, 1000) for k in ("iya", "itotele", "okonkolo")]
    cha = [peak_hz(render_drum("bata", SR, 1.0, kind=k, head="chacha"), 150, 2000) for k in ("iya", "itotele", "okonkolo")]
    for k, a, b in zip(("iya", "itotele", "okonkolo"), enu, cha):
        assert abs(cents(a, W.BATA[k][0])) < 15 and abs(cents(b, W.BATA[k][2])) < 15
    assert enu[0] < enu[1] < enu[2]


def test_tumbadora_sizes_and_muff():
    p = [peak_hz(render_drum("tumbadora", SR, 1.0, kind=k), 50, 1000) for k in W.TUMBADORA]
    assert all(a > b for a, b in zip(p, p[1:]))
    assert last_above(render_drum("tumbadora", SR, 1.0, stroke="muff"), 0.01) < 0.5 * last_above(render_drum("tumbadora", SR, 1.0), 0.01)


def test_kendang_press_raises_pitch():
    late = lambda y: y[int(0.3 * SR):int(0.7 * SR)]
    a = peak_hz(late(render_drum("kendang", SR, 1.0, stroke="dang")), 50, 400)
    b = peak_hz(late(render_drum("kendang", SR, 1.0, stroke="dhe", bend=3.0)), 50, 400)
    assert abs(cents(b, a) - 300) < 40
    assert peak_hz(render_drum("kendang", SR, 1.0, stroke="tung"), 150, 1000) > 2 * a


def test_agung_fundamental_beats():
    y = render_drum("agung", SR, 1.0, tune=95.0, beat=1.2)
    assert abs(cents(peak_hz(y, 50, 150), 95.0)) < 15
    e = np.abs(hilbert(F.bandpass(y, 95.0, SR, 20.0)))[int(0.3 * SR):]
    x = np.arange(len(e))
    e = e - np.polyval(np.polyfit(x, e, 2), x)
    f, s = spectrum(e)
    m = (f > 0.3) & (f < 5)
    assert abs(f[m][np.argmax(s[m])] - 1.2) < 0.1
    assert len(render_drum("agung", SR, 1.0, stroke="muted")) < len(y)


def test_wadaiko_kinds_size_pitch_and_ring():
    p = {k: peak_hz(render_drum("wadaiko", SR, 1.0, kind=k), 20, 1000) for k in W.WADAIKO}
    for k, (f, _, _) in W.WADAIKO.items():
        assert abs(cents(p[k], f)) < 20
    ring = [last_above(render_drum("wadaiko", SR, 1.0, kind=k), 0.01) for k in W.WADAIKO]
    assert all(a < b for a, b in zip(ring, ring[1:]))
    assert peak_hz(render_drum("wadaiko", SR, 1.0, stroke="ka"), 300, 5000) > 600


def test_janggu_roll_bounces_shrink_by_restitution():
    d = np.diff(W.bounce_times(0.75))
    assert len(d) >= 5 and np.allclose(d[1:] / d[:-1], 0.75) and abs(d[0] - 0.09) < 1e-9 and d[-1] >= 0.012
    y = render_drum("janggu", SR, 1.0, stroke="roll", bounce=0.75)
    first = W._env(y, SR, 1.0)[:int(0.08 * SR)]
    assert np.argmax(first) < 0.01 * SR and W._env(y, SR, 1.0)[int(0.09 * SR):int(0.1 * SR)].max() > 0.3     # second bounce lands at 90 ms


def test_goblet_dum_carries_the_helmholtz_resonance():
    g = W.GOBLET["tombak"]
    fh = W.helmholtz_hz(*g["neck"], g["volume"])
    assert abs(cents(peak_hz(render_drum("goblet_drum", SR, 1.0, kind="tombak", stroke="dum"), 50, 600), fh)) < 15
    g = W.GOBLET["doumbek"]
    fh = W.helmholtz_hz(*g["neck"], g["volume"])
    y = render_drum("goblet_drum", SR, 1.0, stroke="dum")
    assert abs(cents(peak_hz(y, 0.95 * fh, 1.05 * fh), fh)) < 15
    assert band(y, 0.98 * fh, 1.02 * fh) > 3 * band(y, 0.86 * fh, 0.9 * fh)


@pytest.mark.parametrize("name", ["goblet_drum", "bendir", "tar_drum", "riq"])
def test_stroke_techniques(name):
    dum = render_drum(name, SR, 1.0, stroke="dum")
    tek = render_drum(name, SR, 1.0, stroke="tek")
    snap = render_drum(name, SR, 1.0, stroke="snap")
    assert peak_hz(dum, 40, 3000) < peak_hz(tek, 40, 3000)
    assert last_above(snap, 0.02) < last_above(tek, 0.02) < last_above(dum, 0.02)
    roll = render_drum(name, SR, 1.0, stroke="roll")
    assert 5 <= len(onsets(roll, ms=2.0, height=0.2, gap=0.04)) <= 6


def test_chatter_stops_when_the_swing_falls_below_the_gap():
    t = np.arange(int(2.0 * SR)) / SR
    y = np.sin(2 * np.pi * 200 * t) * np.exp(-t / 0.4)
    _, hits = W._chatter(y, SR, 0.25, 400.0, 1, (3000.0,))
    t_gap = 0.4 * np.log(1 / 0.25)
    assert len(hits) > 50 and t_gap - 0.06 < hits[-1] < t_gap + 0.01
    early = np.sum(hits < 0.1) / 0.1
    assert abs(early - 400.0 * np.sqrt((np.exp(-0.05 / 0.4) - 0.25) / 0.75)) < 80


def test_bendir_snare_and_riq_jingles():
    hi = lambda y: band(y, 1500, 6000) / band(y, 30, 6000)
    assert hi(render_drum("bendir", SR, 1.0, snare=1.0)) > 3 * hi(render_drum("bendir", SR, 1.0, snare=0.0))
    assert hi(render_drum("riq", SR, 1.0, pairs=10)) > 2 * hi(render_drum("tar_drum", SR, 1.0))


def test_ocean_drum_bead_rate_and_swells():
    x = W.ocean_beads(10.0, 0.25, 300, SR, 3)
    expect = 300 * W.BEAD_CONTACTS * 10.0 * 2 / np.pi
    assert abs(np.count_nonzero(x) - expect) < 4 * np.sqrt(expect) + 0.03 * expect
    y = render_drum("ocean_drum", SR, 1.0, dur=8.0, tilt=0.5)
    e = W._env(y, SR, 50.0)[::100]
    e = e - e.mean()
    ac = np.correlate(e, e, "full")[len(e) - 1:]
    k = 200 + np.argmax(ac[200:2000])                     # 441 Hz envelope rate; one swell per half swing = 1 s
    assert abs(k * 100 / SR - 1.0) < 0.06


def test_spring_drum_echoes_follow_the_group_velocity():
    f, L, r, R = W.spring_modes(400, 0.25, 4.5)
    y = render_drum("spring_drum", SR, 1.0, excite="strike", head=60.0)
    meas = []
    for fb in (250.0, 900.0):
        e = np.log(np.abs(hilbert(F.bandpass(y, fb, SR, 8.0)))[:int(2.5 * SR)] + 1e-9)
        x = np.arange(len(e))
        e = e - np.polyval(np.polyfit(x, e, 1), x)
        ac = np.correlate(e, e, "full")[len(e) - 1:]
        k = int(0.05 * SR) + np.argmax(ac[int(0.05 * SR):int(0.8 * SR)])
        pred = float(spring_echo_time(fb, r, R, 400))
        assert abs(k / SR - pred) < 0.04 * pred, (fb, k / SR, pred)
        meas.append(k / SR)
    assert meas[1] > meas[0] * 1.08                       # the lows come back first
    i = np.searchsorted(f, 500.0)
    assert abs(1.0 / (f[i + 1] - f[i]) - spring_echo_time(500.0, r, R, 400)) < 0.005


# idiophones --------------------------------------------------------------------------------------------------------

def test_mbira_overtone_ratio_and_buzz():
    y = render_note("mbira", 200.0, 0.6, SR, 1.0, buzz=0.0)
    assert abs(cents(peak_hz(y[:int(0.1 * SR)], 1000, 2000), 200.0 * W.MBIRA["dzavadzimu"]["over"])) < 15
    hi = lambda y: band(y, 1800, 4500) / band(y, 100, 4500)
    assert hi(render_note("mbira", 200.0, 0.6, SR, 1.0, buzz=1.0)) > 2 * hi(y)


def test_marimbula_box_resonance():
    fh = W.marimbula_box_hz()
    assert 60 < fh < 90
    a = render_note("marimbula", 98.0, 0.6, SR, 1.0, box=0.0)
    b = render_note("marimbula", 98.0, 0.6, SR, 1.0, box=2.0)
    ratio = lambda y: band(y, 0.95 * fh, 1.05 * fh) / band(y, 90, 110)
    assert ratio(b) > 2 * ratio(a)


def test_mineral_bar_rings_as_the_material_damps():
    f0 = 523.25
    for kind, mat in (("lithophone", "stone"), ("cristallophone", "glass")):
        y = render_note("mineral_bar", f0, 3.0, SR, 1.0, kind=kind)
        e = np.abs(hilbert(F.bandpass(y, f0, SR, 30.0)))
        i0, i1 = int(0.2 * SR), int(0.8 * SR)
        t60 = 6.9078 * 0.6 / np.log(e[i0] / e[i1])
        assert abs(t60 / W.rayleigh_t60(mat, f0) - 1) < 0.15, (kind, t60)
    lith = render_note("mineral_bar", f0, 0.6, SR, 1.0)
    assert abs(cents(peak_hz(lith, 1200, 1700), 2.756 * f0)) < 15


def test_jegog_odd_harmonics_and_tube_length():
    y = render_note("jegog", 110.0, 0.6, SR, 1.0)
    assert band(y, 320, 340) > 20 * band(y, 210, 230)
    assert abs(W.bamboo_tube_length(110.0) - 0.756) < 0.01


def test_angklung_knock_rate_and_second_tube():
    y = render_note("angklung", 523.25, 2.0, SR, 1.0, rate=8.0)
    t = onsets(y, ms=2.0, height=0.2, gap=0.06)
    assert 15 <= len(t) <= 17 and abs(np.median(np.diff(t)) - 0.125) < 0.01
    assert abs(cents(peak_hz(y, 900, 1300), 523.25 * W.ANGKLUNG_TUBES[1])) < 15


def test_gambang_octave_doubling():
    on, off = render_note("gambang", 392.0, 0.6, SR, 1.0), render_note("gambang", 392.0, 0.6, SR, 1.0, octave=0.0)
    assert band(on, 770, 800) > 10 * band(off, 770, 800)


def test_kulintang_and_tuned_cowbell_modes():
    y = render_note("kulintang", 440.0, 0.6, SR, 1.0)
    assert abs(cents(peak_hz(y, 600, 750), 440 * W.KULINTANG["ratios"][1])) < 15
    y = render_note("tuned_cowbell", 523.25, 0.6, SR, 1.0)
    assert abs(cents(peak_hz(y, 700, 900), 523.25 * W.COWBELL["ratios"][1])) < 15


def test_cencerro_size_and_strokes():
    p = [peak_hz(render_drum("cencerro", SR, 1.0, size=s), 200, 2000) for s in (12, 18, 25)]
    assert p[0] > p[1] > p[2]
    assert len(render_drum("cencerro", SR, 1.0, stroke="muted")) < len(render_drum("cencerro", SR, 1.0))
    hi = lambda y: band(y, 1500, 5000) / band(y, 200, 5000)
    assert hi(render_drum("cencerro", SR, 1.0, stroke="mouth")) > hi(render_drum("cencerro", SR, 1.0))


def test_herd_events_rate():
    moves = 40 * 0.4 * 60.0                                          # 40 grazers, 0.4 movements/s, 60 s
    assert 1.8 * moves < len(W.herd_events(40, 60.0, 0.4, 0.0, 5)) < 2.2 * moves      # 1-3 swings each, mean 2
    walk = W.herd_events(10, 30.0, 0.4, 1.0, 5)
    assert abs(len(walk) - 10 * 30.0 / 0.45) < 0.05 * 10 * 30.0 / 0.45


def test_horse_bells_jingle_on_the_hoof_beats():
    from soundsynth.creatures import footsteps_plan
    times = footsteps_plan("trot", 0.0, 8, 0.5, seed=2)          # four diagonal pairs, 30 ms apart
    y = render_sfx("horse_bells", SR, steps=8, hooves=0.0, seed=2)
    t = onsets(y, ms=6.0, height=0.25, gap=0.15)
    assert len(t) == 4
    assert max(np.min(np.abs(times - x)) for x in t) < 0.06


def test_clash_cymbals_flam_and_choke():
    y = render_drum("clash_cymbals", SR, 1.0, flam=30.0, dur=1.0)
    z = render_drum("clash_cymbals", SR, 1.0, flam=60.0, dur=1.0)
    corr = lambda a, b: float(np.dot(a, b) / np.sqrt(np.dot(a, a) * np.dot(b, b)))
    before, after = slice(0, int(0.029 * SR)), slice(int(0.032 * SR), int(0.058 * SR))
    assert corr(y[before], z[before]) > 0.999 and corr(y[after], z[after]) < 0.9          # the second plate lands at 30 ms
    c = render_drum("clash_cymbals", SR, 1.0, stroke="choke", dur=1.0)
    assert last_above(c, 0.01) < 0.35 < last_above(y, 0.01)
    big, small = render_drum("clash_cymbals", SR, 1.0, kind="nao", dur=1.0), render_drum("clash_cymbals", SR, 1.0, kind="xiaobo", dur=1.0)
    lo = lambda y: band(y, 30, 800) / band(y, 30, 8000)
    assert lo(big) > lo(small)
    for kind in W.CLASH:                     # the small plates need a lighter clash to stay inside the scheme's range
        for v in (0.1, 0.5, 1.0):
            assert np.all(np.isfinite(render_drum("clash_cymbals", SR, v, kind=kind, dur=0.5))), (kind, v)


def test_sizzle_rivets_buzz_then_stop():
    plain = render_drum("sizzle_cymbal", SR, 1.0, rivets=0)
    sz = render_drum("sizzle_cymbal", SR, 1.0, rivets=8)
    hi = lambda y: band(y[:int(0.6 * SR)], 2500, 7000)
    assert hi(sz) > 1.5 * hi(plain)
    late = slice(int(2.4 * SR), int(2.9 * SR))                        # the swing is under the gap: rivets seated
    assert band(sz[late], 2500, 7000) < 1.3 * band(plain[late], 2500, 7000)


def test_hat_foot_splash_closes():
    y = render_drum("hat_foot_splash", SR, 1.0, open=0.3)
    e = W._env(y, SR, 5.0)
    assert e[int(0.2 * SR)] > 0.05 and e[int(0.42 * SR)] < 0.3 * e[int(0.2 * SR)]
    assert len(render_drum("hat_foot_splash", SR, 1.0, open=0.0)) > len(y)


def test_tap_dance_patterns():
    ev = W.tap_events("cramp_roll", 120)
    assert [c for _, c, _ in ev] == list("bbhh") and np.allclose(np.diff([t for t, _, _ in ev]), 0.125)
    y = render_drum("tap_dance", SR, 1.0, steps="t-t-H-t-", bpm=120)
    t = onsets(y, ms=1.0, height=0.2, gap=0.15)
    assert len(t) == 4 and np.allclose(np.diff(t), 0.25, atol=0.01)
    toe, heel = render_drum("tap_dance", SR, 1.0, steps="t"), render_drum("tap_dance", SR, 1.0, steps="h")
    cen = lambda y: (lambda f, s: np.sum(f * s ** 2) / np.sum(s ** 2))(*spectrum(y))
    assert cen(heel) < cen(toe)
    assert len(render_drum("tap_dance", SR, 1.0, steps="s")) > len(toe)          # a brush scrapes before it lands
    fl = render_drum("tap_dance", SR, 1.0, steps="t", style="flamenco")
    assert band(fl, 1500, 6000) > 0 and not np.allclose(fl[:len(toe)], toe[:len(fl)])
    with pytest.raises(ValueError):
        render_drum("tap_dance", SR, 1.0, steps="tx")
