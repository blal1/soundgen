"""Cymbal brightness against recorded hits, and the sitar bridge that buzzes instead of damping."""
import numpy as np
import pytest
from scipy.signal import butter, sosfiltfilt

from genny.drums import render_drum


def _onset(y, sr):
    """High-pass 100 Hz, then cut at the first sample within 20 dB of the peak (as the recordings were measured)."""
    y = sosfiltfilt(butter(2, 100.0, btype="high", fs=sr, output="sos"), np.asarray(y, float))
    e = np.abs(y)
    k0 = int(np.argmax(e))
    return y[int(np.argmax(e[:k0 + 1] >= 0.1 * e[k0])):]


def _spec(y, sr, a, b):
    s = y[int(a * sr):int(b * sr)]
    S = np.abs(np.fft.rfft(s * np.hanning(s.size))) ** 2
    return np.fft.rfftfreq(s.size, 1 / sr), S


def _cen(y, sr, a, b):
    f, S = _spec(y, sr, a, b)
    return float(np.sum(f * S) / np.sum(S))


def _share(y, sr, fc, a=0.0, b=0.2):
    f, S = _spec(y, sr, a, b)
    return float(S[f >= fc].sum() / S.sum())


def _t60(y, sr, fc):
    """Octave-band T60 from the slope between -5 and -25 dB re the band's maximum."""
    b = sosfiltfilt(butter(4, [fc / np.sqrt(2), min(fc * np.sqrt(2), 0.49 * sr)], btype="band", fs=sr, output="sos"), y)
    w = int(0.02 * sr)
    L = 10 * np.log10(np.convolve(b * b, np.ones(w) / w, "same") + 1e-30)
    m = int(np.argmax(L))
    i5 = m + int(np.nonzero(L[m:] < L[m] - 5)[0][0])
    i25 = i5 + int(np.nonzero(L[i5:] < L[m] - 25)[0][0])
    t = np.arange(L.size) / sr
    return -60.0 / np.polyfit(t[i5:i25], L[i5:i25], 1)[0]


def _hit(name, sr, **kw):
    y = np.asarray(render_drum(name, sr=sr, vel=1.0, **kw), float)
    assert np.all(np.isfinite(y)) and abs(float(np.mean(y))) < 1e-3, name
    return _onset(y, sr)


@pytest.mark.parametrize("sr", [44100, 48000])
def test_crash_brightness_matches_recorded_crashes(sr):
    # two recorded crashes: centroid 3.6-4.0 kHz at 50-200 ms after 1.3-1.9 kHz in the first 50 ms; 16-23 % above 5 kHz
    y = _hit("crash", sr)
    c0, c1 = _cen(y, sr, 0.0, 0.05), _cen(y, sr, 0.05, 0.2)
    assert 3000 < c1 < 4500 and c0 < c1, (c0, c1)
    assert 0.15 <= _share(y, sr, 5000) <= 0.3
    assert _t60(y, sr, 16000) > 0.5            # recorded 1.0-2.2 s (was 0.04 s)
    assert _t60(y, sr, 1000) > _t60(y, sr, 16000)


@pytest.mark.parametrize("sr", [44100, 48000])
def test_ride_ping_and_hihat_brightness(sr):
    y = _hit("ride", sr)
    assert 4000 < _cen(y, sr, 0.0, 0.05) < 6000          # recorded 5.0-5.1 kHz ping
    assert 2000 < _cen(y, sr, 0.05, 0.2) < 3600          # then 2.5-3.4 kHz
    assert _share(y, sr, 5000) >= 0.15                   # recorded 15-25 %
    for name in ("hihat", "openhat"):                    # recorded 10.4-12.3 kHz
        h = _hit(name, sr)
        assert _cen(h, sr, 0.0, 0.05) > 9000, name
    y = _hit("ride_bell", sr)                            # recorded cup: 2.9-3.4 kHz, 7 % above 5 kHz
    assert 2000 < _cen(y, sr, 0.05, 0.2) < 3600 and _share(y, sr, 5000) < 0.2
    y = _hit("china", sr)                                # recorded china: 1.6-2.1 kHz, 2 % above 5 kHz
    assert 1300 < _cen(y, sr, 0.05, 0.2) < 2600 and _share(y, sr, 5000) < 0.08


def test_cymbals_sane_at_22050_and_soft_hits_darker():
    for name in ("crash", "ride", "hihat", "openhat", "china", "splash", "ride_bell"):
        y = _hit(name, 22050)
        assert 800 < _cen(y, 22050, 0.0, 0.2) < 9000, name
    loud = _onset(render_drum("crash", sr=48000, vel=1.0), 48000)
    soft = _onset(render_drum("crash", sr=48000, vel=0.3), 48000)
    assert _share(soft, 48000, 5000) < 0.5 * _share(loud, 48000, 5000)   # the cascade grows with velocity squared


def test_sitar_bridge_buzzes_and_the_formant_falls():
    from genny.fdstring import sitar_fd
    sr, f0 = 48000, 146.8
    hf, cen = {}, {}
    for buzz in (0.0, 0.45):
        y = sitar_fd(f0, 1.2, sr, 0.9, buzz)
        f, S = _spec(y, sr, 0.3, 1.2)
        hf[buzz] = S[f > 8 * f0].sum() / S.sum()
        cen[buzz] = [_cen(y, sr, a, b) for a, b in ((0.02, 0.15), (0.15, 0.4), (0.8, 1.2))]
    assert hf[0.45] > 3 * hf[0.0], hf                   # the bridge feeds the upper partials, it does not damp them
    assert max(cen[0.45][:2]) > 2 * cen[0.45][2], cen   # and the formant falls through the note
