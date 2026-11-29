"""Portamento of vintage_synth, grace-note timing of the ornament layer, BS.2051 layouts with height (3-D VBAP)
and stereo layers placed as two objects: each check reproduces a measured or standard value."""
import math
import struct

import numpy as np
import pytest

import soundsynth  # noqa: F401
from soundsynth import electro as E
from soundsynth import instruments as I
from soundsynth import multichannel as MC
from soundsynth import presets
from soundsynth import spec as SP

SR = 44100


def _pitch(y, sr, f0):
    """Autocorrelation pitch near f0 (Hz)."""
    y = (y - y.mean()) * np.hanning(len(y))
    ac = np.fft.irfft(np.abs(np.fft.rfft(y, 4 * len(y))) ** 2)
    p = sr / f0 * 4
    lo, hi = int(p * 0.8), int(p * 1.25) + 2
    k = lo + int(np.argmax(ac[lo:hi]))
    k = k + 0.5 * (ac[k - 1] - ac[k + 1]) / (ac[k - 1] - 2 * ac[k] + ac[k + 1] + 1e-20)
    return sr * 4 / k


# ---------------------------------------------------------------------------------------------- glide
def test_tb303_slide_time_constant_22ms():
    """TB-303 slide: an RC of 100 kOhm x 0.22 uF, tau = 22 ms; after tau, 1/e of the interval is left."""
    p = presets.get("vintage_synth", "tb303")
    assert p["glide_shape"] == "rc" and p["glide"] / 3 == pytest.approx(100e3 * 0.22e-6, rel=1e-6)
    n = SR
    lf = np.r_[np.zeros(100), np.ones(n - 100)]
    tr = E.glide_track(lf, SR, p["glide"], "rc")
    left = 1.0 - tr[100 + int(round(0.022 * SR))]
    assert left == pytest.approx(math.exp(-1.0), rel=0.01)
    # constant time: the same fraction is left whatever the interval
    tr2 = E.glide_track(3.0 * lf, SR, p["glide"], "rc")
    assert (3.0 - tr2[100 + int(round(0.022 * SR))]) / 3.0 == pytest.approx(left, rel=1e-9)
    assert 1.0 - tr[100 + int(round(0.066 * SR))] == pytest.approx(0.05, abs=0.002)        # 95 % at glide


def test_ota_glide_constant_rate_then_exponential():
    """Prophet-5 glide: OTA slew, constant rate (1 / glide oct/s) on a large interval, the rc end on a small one."""
    assert presets.get("vintage_synth", "prophet5_rev3")["glide_shape"] == "ota"
    g = 0.5
    lf = np.r_[np.zeros(10), np.full(3 * SR, 3.0)]
    tr = E.glide_track(lf, SR, g, "ota")
    a, b = tr[10 + int(0.2 * SR)], tr[10 + int(0.6 * SR)]
    assert (b - a) / 0.4 == pytest.approx(1.0 / g, rel=0.01)                  # 2 oct/s in the linear part
    small = E.glide_track(np.r_[np.zeros(10), np.full(SR, 1 / 120)], SR, g, "ota")
    rc = E.glide_track(np.r_[np.zeros(10), np.full(SR, 1 / 120)], SR, g, "rc")
    assert np.max(np.abs(small - rc)) < 1e-3 / 120


def test_minimoog_down_slower_than_up():
    """Minimoog glide: falling moves take about 1.6 x the time of rising ones."""
    p = presets.get("vintage_synth", "minimoog")
    assert p["glide_down"] == pytest.approx(1.6)
    up = E.glide_track(np.r_[np.zeros(10), np.ones(SR)], SR, 0.3, p["glide_shape"], p["glide_down"])
    dn = E.glide_track(np.r_[np.ones(10), np.zeros(SR)], SR, 0.3, p["glide_shape"], p["glide_down"])
    t_up = np.argmax(up > 0.95) - 10
    t_dn = np.argmax(dn < 0.05) - 10
    assert t_dn / t_up == pytest.approx(1.6, rel=0.01)


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_vintage_line_glides_to_the_next_note(sr):
    y = E.render_vintage_line({"steps": "C3:1 C4:1", "step": 0.4, "model": "tb303"}, sr, 1.0)
    assert np.all(np.isfinite(y)) and abs(float(np.mean(y))) < 1e-3
    a = _pitch(y[int(0.1 * sr):int(0.35 * sr)], sr, 130.81)
    b = _pitch(y[int(0.55 * sr):int(0.78 * sr)], sr, 261.63)
    assert abs(1200 * math.log2(a / 130.81)) < 10 and abs(1200 * math.log2(b / 261.63)) < 10
    # no retrigger: one gate, the amplitude does not drop to zero at the note change
    env = np.abs(y[int(0.38 * sr):int(0.42 * sr)])
    assert env.max() > 0.1 * np.abs(y).max()


def test_vintage_synth_glide_from():
    y = I.render_note("vintage_synth", 220.0, 0.8, SR, 0.9, model="minimoog", glide=0.3, glide_from=110.0)
    f_late = _pitch(y[int(0.5 * SR):int(0.75 * SR)], SR, 220.0)
    f_early = _pitch(y[int(0.0 * SR):int(0.05 * SR)], SR, 130.0)
    assert abs(1200 * math.log2(f_late / 220.0)) < 15 and f_early < 180.0
    y0 = I.render_note("vintage_synth", 220.0, 0.8, SR, 0.9, model="minimoog")
    assert abs(1200 * math.log2(_pitch(y0[int(0.0 * SR):int(0.05 * SR)], SR, 220.0) / 220.0)) < 25


# ---------------------------------------------------------------------------------------------- ornaments
def test_grace_duration_law():
    """Short grace note: 62 ms in a 2 s bar, + 18 ms per s of bar (less than proportional)."""
    assert MC.grace_time(2.0) == pytest.approx(0.062)
    assert MC.grace_time(3.0) == pytest.approx(0.080)
    assert MC.grace_time(4.0) / 4.0 < MC.grace_time(2.0) / 2.0
    assert 11.7 <= MC.TRILL_RATE <= 16.0


def test_grace_modes():
    ev = MC.ornament_events("grace", 74, 1.0, 76, 77, 72, grace=0.062)               # default: before the beat
    assert ev[0][:3] == (pytest.approx(-0.062), pytest.approx(0.062), 76) and ev[1][:2] == (0.0, 1.0)
    ev = MC.ornament_events("grace", 74, 1.0, 76, 77, 72, grace=0.062, mode="steal_main")
    assert ev[0][:2] == (0.0, pytest.approx(0.062)) and ev[1][0] == pytest.approx(0.062) and ev[1][1] == pytest.approx(0.938)
    old = MC.ornament_events("turn", 74, 1.0, 76, 77, 72)                              # turn and mordent default on the beat
    assert [e[0] for e in old] == pytest.approx([0, MC.GRACE, 2 * MC.GRACE, 3 * MC.GRACE])
    with pytest.raises(SP.SpecError):
        MC.ornament_events("grace", 74, 1.0, 76, 77, 72, mode="nope")


def test_grace_steals_from_previous_note(monkeypatch):
    calls = []
    real = I.render_chord

    def rec(inst, freqs, dur, sr, vel, **kw):
        calls.append((round(69 + 12 * math.log2(freqs[0] / 440.0)), dur))
        return real(inst, freqs, dur, sr, vel, **kw)
    monkeypatch.setattr(I, "render_chord", rec)
    MC.ornament_layer({"inst": "pluck", "steps": "C5:1 D5:1~grace"}, 22050, 1.0)
    assert calls[0] == (72, pytest.approx(1.0 - MC.GRACE)) and calls[1] == (76, pytest.approx(MC.GRACE))
    assert calls[2] == (74, pytest.approx(1.0))
    calls.clear()
    MC.ornament_layer({"inst": "pluck", "steps": "D5:1~grace"}, 22050, 1.0)          # nothing before: on the beat
    assert calls[0] == (76, pytest.approx(MC.GRACE)) and calls[1][1] == pytest.approx(1.0 - MC.GRACE)


# ---------------------------------------------------------------------------------------------- layouts
def test_bs2051_layout_angles_and_masks():
    """BS.2051 systems C, D, I, J (ITU azimuth +left, here +right) and the WAVE SPEAKER_* bits, in bit order."""
    names, az, mask = MC.LAYOUTS["7.1.4"]
    want = {"FL": -30, "FR": 30, "FC": 0, "BL": -135, "BR": 135, "SL": -90, "SR": 90, "TFL": -45, "TFR": 45, "TBL": -135, "TBR": 135}
    assert {n: a for n, a in zip(names, az) if a is not None} == want and mask == 0x2D63F
    assert MC.LAYOUTS["7.1"][1][4:6] == (-135.0, 135.0) and MC.LAYOUTS["7.1"][2] == 0x63F
    assert MC.LAYOUTS["5.1.2"][2] == 0x503F and MC.LAYOUTS["5.1.4"][2] == 0x2D03F
    assert MC.LAYOUTS["5.1.4"][1][6:] == (-30.0, 30.0, -110.0, 110.0)
    for k in ("5.1.2", "5.1.4", "7.1.4"):
        assert bin(MC.LAYOUTS[k][2]).count("1") == len(MC.LAYOUTS[k][0])
        assert set(MC.HEIGHTS[k]) == {0.0, 30.0}


@pytest.mark.parametrize("layout", ["5.1.2", "5.1.4", "7.1.4"])
def test_vbap3_on_speaker_and_unit_power(layout):
    names, az, _ = MC.LAYOUTS[layout]
    for i, (a, e) in enumerate(zip(az, MC.HEIGHTS[layout])):
        if a is None:
            continue
        g = MC.speaker_gains(a, layout, e)
        assert g[i] == pytest.approx(1.0, abs=1e-9) and np.count_nonzero(g > 1e-9) == 1
    rng = np.random.default_rng(1)
    for _ in range(200):
        g = MC.speaker_gains(rng.uniform(-180, 180), layout, rng.uniform(-20, 90))
        assert np.linalg.norm(g) == pytest.approx(1.0) and g.min() >= 0 and g[names.index("LFE")] == 0
    g = MC.speaker_gains(0.0, layout, 90.0)                                  # zenith: shared by the height layer, symmetric
    top = [i for i, h in enumerate(MC.HEIGHTS[layout]) if h > 0]
    assert np.allclose(g[top], g[top[0]]) and np.sum(g[top] ** 2) == pytest.approx(1.0)


def test_height_layout_wav(tmp_path):
    spec = {"layout": "7.1.4", "layers": [{"type": "synth", "inst": "sine", "notes": "A4", "dur": 0.2, "azimuth": 45, "elevation": 30}]}
    p = SP.render_to_file(spec, tmp_path / "x.wav", sr=22050)
    raw = p.read_bytes()
    tag, ch, *_, mask = struct.unpack("<HHIIHHHHI", raw[20:44])
    assert (tag, ch, mask) == (0xFFFE, 12, 0x2D63F)
    y, _ = MC.render_multichannel(spec, 22050)
    rms = np.sqrt(np.mean(y ** 2, axis=0))
    assert int(np.argmax(rms)) == MC.LAYOUTS["7.1.4"][0].index("TFR") and rms[MC.LAYOUTS["7.1.4"][0].index("TFL")] < 1e-9


def test_stereo_layer_two_objects(monkeypatch):
    n = 4000
    s = np.sin(2 * np.pi * 440 * np.arange(n) / 22050)
    monkeypatch.setattr(SP, "render_layer", lambda l, sr, bpm: (np.stack([s, 0.3 * s[::-1]], axis=1), 0.0))
    spec = {"layout": "5.1", "normalize": None, "trim": False, "declick": False, "layers": [{"type": "x", "azimuth": 0}]}
    y, _ = MC.render_multichannel(spec, 22050)
    e = np.sum(y ** 2, axis=0)
    assert e[0] > 0 and e[1] > 0 and e[2] < 1e-12                    # left channel at -30 (FL), right at +30 (FR)
    assert np.allclose(y[:, 0], s / math.sqrt(2))
    y, _ = MC.render_multichannel({**spec, "layers": [{"type": "x", "azimuth": 0, "width": 0}]}, 22050)
    e = np.sum(y ** 2, axis=0)
    assert e[2] > 0 and e[0] < 1e-12 and e[1] < 1e-12                 # width 0: folded to one object
