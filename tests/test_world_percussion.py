import numpy as np
import pytest
from scipy.signal import find_peaks

import soundsynth
from soundsynth import world_percussion as W
from soundsynth.drums import REGISTRY, render_drum
from soundsynth.spec import render_layer

SR = 44100
NAMES = ["mridangam", "pakhawaj", "ghatam", "kanjira", "dholak", "dhol", "pandeiro", "repinique", "caixa", "tamborim", "atabaque",
         "timbal_brasileiro", "rack_tom", "floor_tom", "piccolo_snare", "brush_snare", "rimclick", "jazz_kick", "marching_snare",
         "tenor_drums", "marching_bass", "temple_block", "mokugyo", "teponaztli", "tuned_wood_block", "washboard", "frottoir",
         "spoons", "bones", "cajun_triangle"]


def peak_hz(y, lo=50, hi=5000, sr=SR):
    w = y * np.hanning(len(y))
    s = np.abs(np.fft.rfft(w, 1 << 18))
    f = np.fft.rfftfreq(1 << 18, 1 / sr)
    m = (f > lo) & (f < hi)
    return f[m][np.argmax(s[m])]


def hf_ratio(y, sr=SR, cut=4000):
    s = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    return s[f > cut].sum() / s.sum()


def cents(a, b):
    return 1200 * np.log2(a / b)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_render_all(name, sr):
    y = render_drum(name, sr, 0.9)
    assert np.all(np.isfinite(y)) and 0.01 < np.max(np.abs(y)) < 1.5
    assert abs(np.mean(y)) < 0.02 and abs(y[0]) < 1e-2 and abs(y[-1]) < 1e-3


def test_mridangam_tonal_head_is_harmonic():
    y = render_drum("mridangam", SR, 1.0, tune=220, stroke="din")
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 18))
    f = np.fft.rfftfreq(1 << 18, 1 / SR)
    for k in (1, 2, 3):
        win = (f > 220 * k * 0.97) & (f < 220 * k * 1.03)
        assert abs(cents(f[win][np.argmax(s[win])], 220 * k)) < 25
    assert peak_hz(render_drum("mridangam", SR, 1.0, stroke="thom"), 50, 400) < 150      # bass head far below the tonic


def test_ghatam_mouth_is_helmholtz_pitch():
    y = render_drum("ghatam", SR, 1.0, tune=260, stroke="gumki")
    assert abs(cents(peak_hz(y, 100, 600), 260)) < 150           # dips a little below it at the attack


def test_kanjira_press_raises_pitch_and_has_jingles():
    a = render_drum("kanjira", SR, 1.0, bend=0.0)
    b = render_drum("kanjira", SR, 1.0, bend=6.0)
    late = lambda y: y[int(0.15 * SR):int(0.4 * SR)]
    assert cents(peak_hz(late(b), 200, 900), peak_hz(late(a), 200, 900)) > 200
    assert hf_ratio(a) > 1e-3


def test_pandeiro_jingles_scale_with_pairs_and_stroke():
    few, many = render_drum("pandeiro", SR, 1.0, pairs=2), render_drum("pandeiro", SR, 1.0, pairs=8)
    assert hf_ratio(many) > hf_ratio(few)
    assert hf_ratio(render_drum("pandeiro", SR, 1.0, stroke="jingles")) > 5 * hf_ratio(render_drum("pandeiro", SR, 1.0, stroke="thumb"))


def test_toms_and_bass_drums_fall_with_size():
    for name, sizes in (("rack_tom", (8, 10, 12, 14)), ("floor_tom", (14, 16, 18)), ("marching_bass", (18, 24, 30, 36))):
        p = [peak_hz(render_drum(name, SR, 1.0, size=s), 30, 600) for s in sizes]
        assert all(a > b for a, b in zip(p, p[1:])), (name, p)


def test_tenor_drums_descend():
    p = [peak_hz(render_drum("tenor_drums", SR, 1.0, drum=d), 50, 600) for d in (1, 2, 3, 4)]
    assert all(a > b for a, b in zip(p, p[1:]))


def test_marching_snare_brighter_than_jazz_kick_and_piccolo_higher_than_caixa():
    assert hf_ratio(render_drum("marching_snare", SR, 1.0)) > hf_ratio(render_drum("jazz_kick", SR, 1.0)) * 10
    assert peak_hz(render_drum("piccolo_snare", SR, 1.0, wires=0), 100, 1500) > peak_hz(render_drum("caixa", SR, 1.0, wires=0), 100, 1500)


def test_temple_blocks_span_200_to_800():
    p = [peak_hz(render_drum("temple_block", SR, 1.0, block=b), 100, 1200) for b in range(1, 6)]
    assert all(a > b for a, b in zip(p, p[1:]))
    assert abs(cents(p[0], 800)) < 40 and abs(cents(p[-1], 200)) < 40


def test_tuned_wood_block_size_lowers_pitch():
    p = [peak_hz(render_drum("tuned_wood_block", SR, 1.0, size=s), 300, 4000) for s in (6, 10, 16)]
    assert p[0] > p[1] > p[2]


def test_teponaztli_two_tongues():
    lo = peak_hz(render_drum("teponaztli", SR, 1.0, tongue="low", tune=300, interval=4), 100, 800)
    hi = peak_hz(render_drum("teponaztli", SR, 1.0, tongue="high", tune=300, interval=4), 100, 800)
    assert abs(cents(lo, 300)) < 30 and abs(cents(hi, 300 * 2 ** (4 / 12))) < 30


def test_washboard_ridge_rate():
    y = render_drum("washboard", SR, 1.0, dur=0.3, speed=0.3)          # 3 mm ridges at 0.3 m/s: 100 ticks/s
    env = np.abs(y)
    pk, _ = find_peaks(env, height=0.3 * env.max(), distance=int(0.004 * SR))
    assert 22 <= len(pk) <= 40


@pytest.mark.parametrize("name", ["spoons", "bones"])
def test_clack_count(name):
    y = render_drum(name, SR, 1.0, count=6, rate=12)
    pk, _ = find_peaks(np.abs(y), height=0.25 * np.abs(y).max(), distance=int(0.03 * SR))
    assert len(pk) == 6


def test_cajun_triangle_open_rings_longer():
    o, d = render_drum("cajun_triangle", SR, 1.0), render_drum("cajun_triangle", SR, 1.0, stroke="damped")
    assert len(o) > len(d)


def test_rudiment_event_counts():
    assert len(W.rudiment_events("paradiddle")) == 8
    assert len(W.rudiment_events("paradiddle", reps=3)) == 24
    assert len(W.rudiment_events("single_stroke_roll")) == 16
    assert len(W.rudiment_events("five_stroke_roll")) == 5 and len(W.rudiment_events("seven_stroke_roll")) == 7
    assert len(W.rudiment_events("nine_stroke_roll")) == 9


def test_rudiment_timings():
    ev = W.rudiment_events("paradiddle", bpm=120)
    assert np.allclose(np.diff([t for t, _ in ev]), 60 / 120 / 4)         # 16ths
    ev = W.rudiment_events("flam", bpm=120)
    assert len(ev) == 2 and abs((ev[1][0] - ev[0][0]) - 0.030) < 1e-9 and ev[0][1] < ev[1][1]
    ev = W.rudiment_events("drag")
    assert len(ev) == 3 and ev[0][1] == ev[1][1] < ev[2][1]
    assert len(W.rudiment_events("flam_tap")) == 6
    pb = W.rudiment_events("buzz_roll", bpm=120, buzz_rate=40)
    assert len(pb) == 20 and abs(np.diff([t for t, _ in pb]).mean() - 1 / 40) < 1e-9


def test_rudiment_layer_renders_and_places_strokes():
    layer = {"type": "rudiment", "name": "flam", "kind": "marching_snare", "bpm": 120}
    y, at = render_layer(layer, SR)
    assert at == 0 and np.all(np.isfinite(y))
    one = render_drum("marching_snare", SR, 1.0)
    assert len(y) == len(one) + int(0.030 * SR)
    with pytest.raises(Exception):
        render_layer({"type": "rudiment", "name": "nope"}, SR)
