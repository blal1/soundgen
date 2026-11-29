"""Measured winds: the duduk's own reed, the free-reed pitch law and musette beat, the free reed's tracking range."""
import math

import numpy as np
import pytest

from soundsynth import family_v as V
from soundsynth import tubes as T
from soundsynth import world_t as W
from soundsynth.friction import _spectral_peak
from soundsynth.instruments import REGISTRY as INST

SR = 44100


def _harm_db(y, f0, sr, k=7):
    seg = y[int(0.3 * sr):int(0.9 * sr)]
    S = np.abs(np.fft.rfft(seg * np.hanning(seg.size), 1 << 17))
    f = np.fft.rfftfreq(1 << 17, 1.0 / sr)
    h = np.array([S[(f > i * f0 * 0.97) & (f < i * f0 * 1.03)].max() for i in range(1, k + 1)])
    return 20 * np.log10(h / h[0] + 1e-12)


def _cents(y, f, sr, a=0.3, b=0.9):
    return 1200 * math.log2(_spectral_peak(y[int(a * sr):int(b * sr)], f, sr) / f)


def test_duduk_reed_is_the_measured_one():
    r = W.DUDUK_REED
    assert r["omega0"] / (2 * math.pi) == pytest.approx(480.0)
    assert r["omega0"] / (2 * r["sigma0"]) == pytest.approx(3.3)                 # Q, damping term 2 sigma0
    assert r["H0"] == 3e-4
    assert r["Mr"] * r["omega0"] ** 2 / r["Sr"] * r["H0"] == pytest.approx(4500.0)   # closing pressure K H0, Pa
    assert W.BLOWN["duduk"]["reed"] is r


def test_duduk_soft_is_almost_only_the_fundamental():
    for f in (196.0, 261.63, 392.0):
        h = _harm_db(W.duduk(f, 1.0, SR, vel=0.3), f, SR)
        assert np.all(h[1:] < -10.0), (f, np.round(h, 1))                         # every harmonic > 10 dB under H1


def test_duduk_loud_keeps_h2_low_and_h1_on_top():
    for f in (220.0, 261.63):
        h = _harm_db(W.duduk(f, 1.0, SR, vel=1.0), f, SR)
        assert h[1] < -12.0, (f, np.round(h, 1))                                    # H2 about 15 dB down
        assert np.all(h[1:] < -2.0), (f, np.round(h, 1))                            # H1 stays the strongest


@pytest.mark.parametrize("sr", (22050, 48000))
def test_duduk_in_tune_over_its_span(sr):
    assert INST["duduk"]["range"] == "E3-A4"                                     # below the 480 Hz reed resonance
    for f in (164.81, 293.66, 440.0):
        for vel in (0.3, 1.0):
            y = W.duduk(f, 1.0, sr, vel=vel)
            assert np.isfinite(y).all() and abs(float(np.mean(y))) < 0.01
            assert abs(_cents(y, f, sr)) < 15.0, (f, vel)


def test_free_reed_sign_per_preset():
    P = V.FREE_REED_PRESETS
    for name in ("harmonica", "accordion", "melodica"):                          # blown closed: below the blade
        assert P[name]["shift"] < 0 and P[name]["droop"] > 0
    for name in ("sho", "khaen"):                                                 # blown open on a pipe: above
        assert P[name]["shift"] > 0


def test_free_reed_pitch_falls_linearly_with_pressure():
    f = 440.0
    c = [_cents(V.free_reed_voice(f, 0.8, SR, "accordion", vel), f, SR, 0.1, 0.45) for vel in (0.0, 0.5, 1.0)]   # tuned window
    d = V.FREE_REED_PRESETS["accordion"]["droop"]
    exp = [1200 * math.log2(1 - d * (V.FREE_REED_P[0] + V.FREE_REED_P[1] * v - V.FREE_REED_P_REF)) for v in (0.0, 0.5, 1.0)]
    assert c[0] > c[1] > c[2]
    assert np.allclose(c, exp, atol=2.5), (c, exp)
    # -1.5 % per kPa: the organ C3 reed goes from about 133 to 127 Hz between 0.5 and 3.5 kPa
    assert 133.0 * (1 - d * 3.0) == pytest.approx(127.0, abs=0.3)


def test_musette_beat_in_hz_grows_with_pitch():
    assert V.musette_beat(440.0, 4.1) == pytest.approx(4.1)
    assert V.musette_beat(220.0, 4.1) < V.musette_beat(440.0, 4.1) < V.musette_beat(880.0, 4.1)
    a4 = sum(b * 440.0 ** i for i, b in enumerate(V.MUSETTE_BEAT))
    assert a4 == pytest.approx(2.58, abs=0.01)
    # the rendered two-reed beat at A4 is the asked one
    y = INST["accordion_reed"]["fn"](440.0, 3.0, SR, 1.0, musette=4.1, musette_low=0.0)
    from scipy import signal as sg
    b = sg.sosfiltfilt(sg.butter(4, (400.0, 480.0), "bandpass", fs=SR, output="sos"), y)
    env = np.abs(sg.hilbert(b))[int(0.6 * SR):int(2.9 * SR)]
    S = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(env.size), 1 << 18))
    fr = np.fft.rfftfreq(1 << 18, 1.0 / SR)
    m = (fr > 1.0) & (fr < 12.0)
    assert fr[m][np.argmax(S[m])] == pytest.approx(4.1, abs=0.4)


def test_free_reed_refuses_freq_where_pitch_does_not_track():
    for kw in (dict(freq=880.0, kind="+-"), dict(freq=880.0, kind="-+"), dict(freq=220.0, kind="-+", reed="harmonium"),
               dict(freq=0.0, kind="+-", reed="harmonium")):
        with pytest.raises(ValueError):
            T.free_reed(dur=0.2, **kw)


def test_free_reed_tracks_inside_its_range():
    def off(f, kind, reed=None):
        y = T.free_reed(f, 0.8, SR, kind=kind, reed=reed)
        return _cents(y, f if f > 0 else (990.0 if reed else 444.0), SR, 0.4, 0.8)
    for kind, reed, fs in (("+-", None, (330.0, 480.0)), ("-+", None, (330.0, 840.0)), ("-+", "harmonium", (440.0, 1760.0))):
        ref = off(0.0, kind, reed)
        for f in fs:
            assert abs(off(f, kind, reed) - ref) < 30.0, (kind, reed, f)
