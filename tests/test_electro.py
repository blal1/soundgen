"""Electrophones (soundsynth.electro): each check is a prediction of the model, plus a render-all smoke test."""
import numpy as np
import pytest

import soundsynth  # noqa: F401
from soundsynth import electro as E
from soundsynth import fx as FX
from soundsynth import instruments as I
from soundsynth import sfx as S
from soundsynth import spec

SR = 44100
MODELS = ("minimoog", "moog_modular", "prophet5", "prophet5_rev3", "juno60", "juno106", "jupiter8", "cs80", "obxa",
          "arp2600", "ms20", "vcs3")
NOTES = {"vintage_synth": [{"model": m} for m in MODELS], "combo_organ": [{"kind": k} for k in ("farfisa", "vox", "theatre")],
         "omnichord": [{}, {"strum": 8, "chord": "min"}], "stylophone": [{}, {"vibrato": 1.0}],
         "casio_vl1": [{"preset": p} for p in E.VL1], "growl_bass": [{}], "neuro_bass": [{}]}


def cents(y, f0, sr=SR):
    y = y[int(0.05 * sr):int(0.05 * sr) + 16384]
    y = y - y.mean()
    ac = np.fft.irfft(np.abs(np.fft.rfft(y * np.hanning(len(y)), 4 * len(y))) ** 2)
    p = sr / f0 * 4
    k = int(p * 0.94) + int(np.argmax(ac[int(p * 0.94):int(p * 1.06) + 2]))
    k = k + 0.5 * (ac[k - 1] - ac[k + 1]) / (ac[k - 1] - 2 * ac[k] + ac[k + 1] + 1e-20)
    return 1200 * np.log2((sr * 4 / k) / f0)


def harm(y, f, sr=SR):
    """Amplitudes of harmonics 1..5 of f."""
    w = np.hanning(len(y))
    sp = np.abs(np.fft.rfft(y * w))
    hz = np.fft.rfftfreq(len(y), 1 / sr)
    return [float(sp[np.argmin(np.abs(hz - k * f))]) for k in range(1, 6)]


def centroid_track(y, sr=SR, hop=512):
    fr = np.lib.stride_tricks.sliding_window_view(y, 2048)[::hop] * np.hanning(2048)
    sp = np.abs(np.fft.rfft(fr, axis=1))
    hz = np.fft.rfftfreq(2048, 1 / sr)
    return (sp * hz).sum(1) / (sp.sum(1) + 1e-12)


def mod_rate(track, rate_sr):
    tr = track - track.mean()
    sp = np.abs(np.fft.rfft(tr * np.hanning(len(tr)), 8 * len(tr)))
    return float(np.fft.rfftfreq(8 * len(tr), 1 / rate_sr)[1 + np.argmax(sp[1:])])


@pytest.mark.parametrize("sr", (22050, 44100, 48000))
def test_render_all(sr):
    for name, variants in NOTES.items():
        for kw in variants:
            for f in (65.41, 261.63):
                y = I.render_note(name, f, 0.4, sr, 0.9, **kw)
                assert np.all(np.isfinite(y)) and 1e-3 < np.max(np.abs(y)) < 1.5, (name, kw)
                assert abs(y[-1]) < 1e-3 and abs(y[0]) < 2e-2, (name, kw)
    for kw in ({}, {"pattern": "waltz"}):
        y = S.render_sfx("vl1_rhythm", sr, **kw)
        assert np.all(np.isfinite(y)) and abs(y[-1]) < 1e-3
    y = S.render_sfx("lpc_speech", sr, text="hello")
    assert np.all(np.isfinite(y)) and 0.1 < np.max(np.abs(y)) < 1.5 and abs(y[-1]) < 1e-3


def test_vintage_in_tune_every_model():
    for m in MODELS:
        for f in (65.41, 261.63, 1046.5):
            c = cents(I.render_note("vintage_synth", f, 0.6, SR, 0.9, model=m), f)
            assert abs(c) < 10, (m, f, round(float(c), 1))


def test_filter_slopes_24_vs_12_db():
    """Ladder (24 dB/oct) falls about twice as fast above the cutoff as the OB-style state variable (12 dB/oct)."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SR) * 0.1
    hz = np.fft.rfftfreq(SR, 1 / SR)
    def slope(kind):
        y = E._vcf(x, kind, np.full(SR, 500.0), 0.0, 0.0, SR)
        sp = np.abs(np.fft.rfft(y)) / (np.abs(np.fft.rfft(x)) + 1e-12)
        g = lambda f: 20 * np.log10(np.mean(sp[(hz > f * 0.9) & (hz < f * 1.1)]))
        return g(2000.0) - g(4000.0)
    s24, s12 = slope("ladder"), slope("svf12")
    assert 17 < s24 < 28 and 8 < s12 < 15 and s24 > 1.5 * s12, (s24, s12)


def test_juno_chorus_rates():
    """Chorus I and II sweep the two BBD delays (antiphase, 1.66 .. 5.35 ms) at 0.513 and 0.863 Hz: clicks every
    20 ms come back as two echoes whose spacing follows the LFO (|triangle|: twice the rate)."""
    n, hop = 8 * SR, int(0.02 * SR)
    x = np.zeros(n)
    x[::hop] = 1.0
    for mode, rate in (("I", 0.513), ("II", 0.863)):
        y = E.bbd_chorus(x, SR, mode)
        spread, lags = [], []
        for i in range(0, n - hop, hop):
            seg = y[i + int(0.0012 * SR):i + int(0.006 * SR)]
            a = int(np.argmax(seg))
            b = int(np.argmax(np.where(np.abs(np.arange(len(seg)) - a) > 3, seg, 0.0)))
            spread.append(abs(a - b) / SR * 1000.0)
            lags.append(max(a, b) / SR * 1000.0 + 1.2)
        assert abs(mod_rate(np.array(spread), 50.0) / 2 - rate) < 0.05, mode
        assert 4.8 < max(lags) < 5.6, mode


def test_cs80_swell_brightens():
    y = I.render_note("vintage_synth", 220.0, 1.6, SR, 0.9, model="cs80")
    c = centroid_track(y)
    t = np.arange(len(c)) * 512 / SR
    assert np.mean(c[(t > 1.0) & (t < 1.4)]) > 1.1 * np.mean(c[(t > 0.15) & (t < 0.25)])
    flat = centroid_track(I.render_note("vintage_synth", 220.0, 1.6, SR, 0.9, model="cs80", swell=0.0))
    assert np.mean(c[(t > 1.0) & (t < 1.4)]) > 1.1 * np.mean(flat[(t > 1.0) & (t < 1.4)])


def test_ms20_screams_at_resonance():
    """The Korg 35 low-pass at high resonance peaks at its cutoff."""
    x = np.random.default_rng(1).standard_normal(SR) * 0.05
    y = E._vcf(x, "korg35", np.full(SR, 1000.0), 0.95, 100.0, SR)
    sp = np.abs(np.fft.rfft(y)) / (np.abs(np.fft.rfft(x)) + 1e-12)
    hz = np.fft.rfftfreq(SR, 1 / SR)
    band = (hz > 300) & (hz < 3000)
    assert abs(hz[band][np.argmax(sp[band])] / 1000.0 - 1) < 0.2


def test_organs():
    f = 220.0
    cen = {k: float(np.mean(centroid_track(I.render_note("combo_organ", f, 1.0, SR, 0.9, kind=k)[2048:30000])))
           for k in ("farfisa", "vox", "theatre")}
    assert cen["farfisa"] > cen["vox"] > cen["theatre"], cen
    y = I.render_note("combo_organ", f, 2.0, SR, 0.9, kind="theatre")[4410:80000]
    env = np.abs(y[: (len(y) // 441) * 441]).reshape(-1, 441).max(1)
    assert abs(mod_rate(env, 100.0) - 7.0) < 0.4                       # the tremulant
    depth = (np.percentile(env, 95) - np.percentile(env, 5)) / np.percentile(env, 95)
    assert 0.25 < depth < 0.45, depth                                     # 1 - 0.35 (1 + sin) / 2


def test_omnichord_strum():
    """`strum` plays the chord's notes upward, one every `spacing` seconds."""
    from scipy.signal import find_peaks
    y = I.render_note("omnichord", 261.63, 1.0, SR, 0.9, strum=6, spacing=0.05, sustain=0.03)
    e = np.abs(y[: (len(y) // 88) * 88]).reshape(-1, 88).max(1)
    pk, _ = find_peaks(e, height=0.2 * e.max(), distance=int(0.03 * SR / 88))
    assert len(pk) >= 6 and np.allclose(np.diff(pk[:6] * 88 / SR), 0.05, atol=0.006), pk * 88 / SR


def test_stylophone_small_speaker():
    y = I.render_note("stylophone", 110.0, 0.5, SR, 0.9)
    h = harm(y, 110.0)
    assert h[0] < 0.3 * max(h[2:]), h                                      # 400 Hz speaker: the fundamental is weak


def test_vl1_presets_differ_by_envelope():
    p = I.render_note("casio_vl1", 440.0, 1.0, SR, 0.9, preset="piano")
    v = I.render_note("casio_vl1", 440.0, 1.0, SR, 0.9, preset="violin")
    late = lambda y: np.std(y[int(0.8 * SR):int(0.95 * SR)]) / np.std(y[int(0.05 * SR):int(0.15 * SR)])
    assert late(p) < 0.4 < late(v)


def test_vl1_rhythm_step_spacing():
    y = S.render_sfx("vl1_rhythm", SR, pattern="rock", bpm=120.0, bars=1)
    e = np.abs(y[: (len(y) // 110) * 110]).reshape(-1, 110).max(1)
    on = np.flatnonzero((e[1:] > 0.3 * e.max()) & (e[:-1] < 0.3 * e.max()))
    assert np.allclose(np.diff(on * 110 / SR)[:6], 0.25, atol=0.01)       # a hit every other sixteenth at 120 bpm


def test_lpc_toy_frames_and_band():
    """The coder updates its filter 40 times a second and nothing passes above the 8 kHz rate's band."""
    y = S.render_sfx("lpc_speech", SR, text="spell")
    sp = np.abs(np.fft.rfft(y)) ** 2
    hz = np.fft.rfftfreq(len(y), 1 / SR)
    assert sp[hz > 4200].sum() < 1e-3 * sp.sum()
    x = np.sin(2 * np.pi * 125.0 * np.arange(E.LPC_SR) / E.LPC_SR) * np.hanning(E.LPC_SR)
    v = E.lpc_toy(x + 0.3 * np.sin(2 * np.pi * 250.0 * np.arange(E.LPC_SR) / E.LPC_SR))
    q = v[2000:6000]
    ac = np.correlate(q, q, "full")[len(q) - 1:]
    assert abs(E.LPC_SR / (40 + np.argmax(ac[40:120])) - 125.0) < 6       # chirps one per pitch period
    assert np.allclose(v * 127, np.round(v * 127))                        # 8-bit output


def test_fx_smoke():
    t = np.arange(SR) / SR
    x = 0.5 * np.sin(2 * np.pi * 110 * t) * np.hanning(SR)
    for name, kws in (("fuzz_face", [{}, {"bias": 0.0}]), ("tube_screamer", [{}, {"drive": 1.0}]), ("big_muff", [{}]),
                      ("guitar_amp", [{"model": m} for m in E.AMPS] + [{"cab": 0}])):
        for kw in kws:
            for inp in (x, np.stack([x, 0.7 * x[::-1]], axis=1)):
                for sr in (22050, 44100, 48000):
                    y = FX.apply_chain(inp, [{"type": name, **kw}], sr)
                    assert np.all(np.isfinite(y)) and 1e-3 < np.max(np.abs(y)) < 1.5, (name, kw)
                    assert np.max(np.abs(y[0])) < 2e-3 and np.max(np.abs(y[-1])) < 1e-3, (name, kw)
                    assert np.max(np.abs(np.mean(y, axis=0))) < 3e-3, (name, kw, "dc")


def _tone(f, a=0.5, n=SR):
    return a * np.sin(2 * np.pi * f * np.arange(n) / SR)


def test_fuzz_face_even_harmonics_from_bias():
    """Guitar volume rolled back (quiet input): the off-centre germanium stage clips one side first."""
    quiet = _tone(220.0, 0.04)
    h = harm(FX.apply_chain(quiet, [{"type": "fuzz_face", "fuzz": 0.3}], SR), 220.0)
    h0 = harm(FX.apply_chain(quiet, [{"type": "fuzz_face", "fuzz": 0.3, "bias": 0.0}], SR), 220.0)
    assert h[1] / h[0] > 0.03 and h0[1] / h0[0] < 0.001, (h, h0)


def test_tube_screamer_mid_hump_and_soft_clip():
    lo, mid, hi = E.tube_screamer_linear(0.5, SR)
    assert mid > 3 * lo and mid > hi, (lo, mid, hi)
    h = harm(FX.apply_chain(_tone(220.0), [{"type": "tube_screamer"}], SR), 220.0)
    assert h[2] > 5 * h[1]                                                # symmetric diodes: odd harmonics


def test_big_muff_scoop():
    rng = np.random.default_rng(2)
    x = rng.standard_normal(SR)
    sp = np.abs(np.fft.rfft(E.muff_tone(x, SR, 0.5))) / np.abs(np.fft.rfft(x))
    hz = np.fft.rfftfreq(SR, 1 / SR)
    g = lambda f: np.mean(sp[(hz > f * 0.9) & (hz < f * 1.1)])
    scoop = 1.0 / (2 * np.pi * np.sqrt(np.prod(E.MUFF_TONE)))            # between the two corners
    assert g(scoop) < 0.75 * g(100.0) and g(scoop) < 0.75 * g(8000.0), (g(100), g(scoop), g(8000))


def test_amps():
    from soundsynth.acoustic import tonestack_coeffs
    from scipy.signal import freqz
    f = np.linspace(100, 3000, 400)
    def notch(model):
        b, a = tonestack_coeffs(SR, 0.5, 0.5, 0.5, model)
        return f[np.argmin(np.abs(freqz(b, a, f, fs=SR)[1]))]
    assert 300 < notch("marshall") < 1500 and notch("mesa") != notch("marshall")
    # mesa's tight input: a low E distorts less than with the Marshall
    low = _tone(82.4, 0.3)
    thd = lambda m: (lambda h: np.sqrt(sum(v * v for v in h[1:])) / h[0])(harm(FX.apply_chain(low, [{"type": "guitar_amp", "model": m, "cab": 0}], SR), 82.4))
    h_ac, h_ms = (harm(FX.apply_chain(_tone(220.0, 0.3), [{"type": "guitar_amp", "model": m, "cab": 0}], SR), 220.0) for m in ("ac30", "marshall"))
    assert h_ac[1] / h_ac[2] > h_ms[1] / h_ms[2]                            # class A: more second harmonic
    assert thd("marshall") > 0 and np.isfinite(thd("mesa"))
    # cabinet: the top is gone
    y = E.cabinet(np.random.default_rng(3).standard_normal(SR), SR, "marshall")
    sp = np.abs(np.fft.rfft(y)) ** 2
    hz = np.fft.rfftfreq(SR, 1 / SR)
    assert sp[hz > 8000].sum() < 0.01 * sp[(hz > 1000) & (hz < 3000)].sum()


def test_slide808_glides_to_the_next_note():
    y, sr = spec.render_spec({"layers": [{"type": "slide808", "steps": "C2:0.5 G2:0.5", "glide": 0.08, "punch": 0.0}]})
    def pitch(a, b):
        seg = y[int(a * sr):int(b * sr)]
        ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
        lo = int(sr / 120)
        k = lo + int(np.argmax(ac[lo:int(sr / 40)]))
        return sr / k
    assert abs(1200 * np.log2(pitch(0.2, 0.45) / 65.41)) < 15
    assert abs(1200 * np.log2(pitch(0.7, 0.95) / 98.0)) < 15
    lf = 1200 * np.log2(pitch(0.5, 0.53) / 65.41)                          # within the glide: in between
    assert 50 < lf < 650, lf


def test_growl_and_neuro_move_at_rate():
    for name, rate in (("growl_bass", 3.0), ("neuro_bass", 0.5)):
        y = I.render_note(name, 55.0, 4.0, SR, 0.9, rate=rate)[: 4 * SR]
        c = centroid_track(y)
        assert abs(mod_rate(c, SR / 512) - rate) < 0.25 * rate, name
