import numpy as np
import pytest
from scipy.signal import find_peaks

from soundsynth import odd_percussion as O
from soundsynth import world_percussion2 as W
from soundsynth.analysis import brightness, sharpness
from soundsynth.drums import REGISTRY as DRUMS, render_drum
from soundsynth.instruments import REGISTRY as INSTR, render_note
from soundsynth.notes import midi_to_freq, note_to_midi
from soundsynth.sfx import REGISTRY as SFX, render_sfx

SR = 44100
MOD = "soundsynth.odd_percussion"
DRUM_NAMES = sorted(k for k, e in DRUMS.items() if e["fn"].__module__ == MOD)
INST_NAMES = sorted(k for k, e in INSTR.items() if e["fn"].__module__ == MOD)
SFX_NAMES = sorted(k for k, e in SFX.items() if e["fn"].__module__ == MOD)


def peak_hz(y, lo, hi, a=0.0, b=None, sr=SR):
    y = y[int(a * sr):int(b * sr) if b else None]
    s = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 18))
    f = np.fft.rfftfreq(1 << 18, 1 / sr)
    m = (f > lo) & (f < hi)
    return f[m][np.argmax(s[m])]


def centroid(y, sr=SR):
    s = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    return float(np.sum(f * s) / np.sum(s))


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


def rms(y, a, b, sr=SR):
    return float(np.sqrt(np.mean(y[int(a * sr):int(b * sr)] ** 2)))


def test_registered():
    assert DRUM_NAMES == ["body_percussion", "friction_drum", "roto_tom", "water_drum"]
    assert INST_NAMES == ["tabla_tarang"] and SFX_NAMES == ["bullroarer", "humming_top"]


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_render_all(sr):
    outs = [render_drum(n, sr, v) for n in DRUM_NAMES for v in (1.0, 0.2)]
    outs += [render_sfx(n, sr) for n in SFX_NAMES]
    outs += [render_note("tabla_tarang", midi_to_freq(m), d, sr, v) for m in (55, 67, 79) for d, v in ((0.03, 1.0), (1.0, 0.5))]
    for y in outs:
        assert y.ndim == 1 and np.all(np.isfinite(y)) and 1e-4 < np.max(np.abs(y)) < 1.5
        assert abs(y[0]) < 1e-3 and abs(y[-1]) < 1e-3 and abs(y.mean()) < 1e-3


def test_deterministic():
    for n in DRUM_NAMES:
        assert np.array_equal(render_drum(n, SR, 0.8), render_drum(n, SR, 0.8))
    assert np.array_equal(render_sfx("bullroarer", SR, seed=3), render_sfx("bullroarer", SR, seed=3))


def test_water_drum_air_spring():
    """The note is the bobbing mode on the trapped air: f ~ 1/sqrt(V), so a quarter of the air doubles it."""
    for air in (1.0, 0.25):
        f = O.water_drum_hz(0.15, air, 0.3)
        assert abs(peak_hz(render_drum("water_drum", SR, 0.9, air=air), 40, 400) / f - 1) < 0.01
    assert abs(O.water_drum_hz(0.15, 0.25) / O.water_drum_hz(0.15, 1.0) - 2.0) < 1e-9
    assert 60 < O.water_drum_hz() < 150
    hand, stick = (centroid(render_drum("water_drum", SR, 0.9, stroke=s)) for s in ("hand", "stick"))
    assert stick > hand


@pytest.mark.parametrize("kind", ["zambomba", "rommelpot"])
def test_friction_drum_locks_to_skin(kind):
    """Stick-slip on the rod sets the skin's first axisymmetric mode going, once per hand stroke."""
    f0 = O.FRICTION_DRUMS[kind][0]
    y = render_drum("friction_drum", SR, 0.9, kind=kind, strokes=4, rate=2.0)
    assert abs(peak_hz(y, 30, 1000, 0.1, 0.4) / f0 - 1) < 0.05
    pk, _ = find_peaks(W._env(y, SR, 20.0), height=0.3, distance=int(0.25 * SR), prominence=0.2)
    assert len(pk) == 4
    for k in (1, 2, 3):                 # the hand turns round: no sliding, no sound
        assert rms(y, 0.5 * k - 0.02, 0.5 * k + 0.02) < 0.3 * rms(y, 0.5 * k - 0.3, 0.5 * k - 0.2)
    y2 = render_drum("friction_drum", SR, 0.9, kind=kind, tune=2 * f0)
    assert abs(peak_hz(y2, 30, 1000, 0.1, 0.4) / (2 * f0) - 1) < 0.05


def test_roto_tom_turn():
    for turn in (0.0, 1.0, 2.0):
        y = render_drum("roto_tom", SR, 0.9, tune=150.0, turn=turn)
        assert abs(1200 * np.log2(peak_hz(y, 80, 600, 0.05, 0.3) / O.roto_hz(150.0, turn))) < 15
    assert abs(O.roto_hz(150.0, 2.0) / 150.0 - 2.0) < 1e-9            # an octave in two turns
    g = render_drum("roto_tom", SR, 0.9, tune=150.0, turn=0.0, turn_end=2.0, decay=0.6)
    assert peak_hz(g, 80, 600, 0.45, 0.6) > 1.6 * peak_hz(g, 80, 600, 0.0, 0.1)


def test_tabla_tarang_tuning_and_highs():
    lo, hi = (note_to_midi(n) for n in INSTR["tabla_tarang"]["range"].split("-"))
    for m in (lo, (lo + hi) // 2, hi):
        f = midi_to_freq(m)
        y = render_note("tabla_tarang", f, 0.6, SR, 0.9)
        assert abs(cents_off(y, f)) < 10, m
        assert brightness(y, SR)["above_5k"] < 0.03
        pure = sharpness(render_note("sine", f, 0.5, SR, 0.9), SR)
        assert sharpness(y, SR) < max(pure + 1.0, 1.5)
        assert np.max(np.abs(y)) < 4.0 and abs(y[-1]) < 1e-3
    f = midi_to_freq(lo)
    assert abs(cents_off(render_note("tabla_tarang", f, 0.6, SR, 0.9, stroke="tun"), f)) < 10
    na, tin = (render_note("tabla_tarang", 400.0, 0.1, SR, 0.9, stroke=s) for s in ("na", "tin"))
    assert rms(tin, 0.4, 0.6) < 0.6 * rms(na, 0.4, 0.6)              # tin is the muted ring


def test_bullroarer_twice_the_spin():
    for orbit in (1.0, 1.5):
        y = render_sfx("bullroarer", SR, orbit=orbit, twist=1.6)
        f = O.bullroarer_hz(orbit)
        assert all(abs(peak_hz(y, 20, 600, a, a + 0.4) / f - 1) < 0.07 for a in (0.6, 2.2, 3.8))
    assert abs(O.bullroarer_hz(1.5, 1.5, 0.05) - 72.0) < 1e-9
    y = render_sfx("bullroarer", SR, twist=1.6)
    for k in (1, 2):                    # the spin stops and reverses every `twist` seconds: the roar breaks off
        assert rms(y, 1.6 * k - 0.03, 1.6 * k + 0.03) < 0.25 * rms(y, 1.6 * k - 0.8, 1.6 * k - 0.4)


def test_humming_top_helmholtz_and_spin_down():
    f = O.humming_top_hz(0.06, 2)
    y = render_sfx("humming_top", SR, radius=0.06, slots=2, dur=8.0)
    early, late = peak_hz(y, 50, 2000, 0.3, 1.3), peak_hz(y, 50, 2000, 2.5, 3.5)
    assert abs(early / f - 1) < 0.03 and late < early
    assert rms(y, 7.6, 8.0) < 0.05 * rms(y, 0.3, 1.3)
    assert abs(O.humming_top_hz(0.06, 4) / f - np.sqrt(2)) < 1e-9    # twice the open area: sqrt 2 higher
    assert peak_hz(render_sfx("humming_top", SR, radius=0.04), 50, 3000, 0.3, 1.3) > early


def test_body_percussion_pattern_and_colour():
    bpm = 100.0
    ev = O.body_events("hambone", bpm)
    y = render_drum("body_percussion", SR, 0.9, steps="t---h---c---s---", bpm=bpm)
    pk, _ = find_peaks(W._env(y, SR, 3.0), height=0.3, distance=int(0.05 * SR), prominence=0.15)
    assert len(pk) == 4 and np.allclose(pk / SR - pk[0] / SR, np.arange(4) * 0.6, atol=0.01)
    assert len(ev) == 10 and ev[1][1] == "chest"
    c = {s: centroid(render_drum("body_percussion", SR, 0.9, stroke=s)) for s in ("chest", "thigh", "clap", "snap")}
    assert c["chest"] < c["thigh"] < c["clap"] < c["snap"]
    with pytest.raises(ValueError):
        O.body_events("tx", bpm)
