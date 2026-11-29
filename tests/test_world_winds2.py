"""World aerophones (second set): natural-harmonic horns and calls, bagpipes, free reeds, edge-blown flutes."""
import numpy as np

from soundsynth import world_winds2 as W
from soundsynth.analysis import brightness
from soundsynth.instruments import REGISTRY, render_note
from soundsynth.notes import midi_to_freq, note_to_midi
from soundsynth.spec import render_spec

SR = 44100
NAMES = ["signal_horn", "zampogna", "gaida", "biniou", "sheng", "hulusi", "chromatic_harmonica", "bass_melodica",
         "siku", "quena", "nose_flute", "multi_ocarina"]


def note(name, f, dur=0.6, vel=0.9, sr=SR, **kw):
    return render_note(name, f, dur, sr, vel, **kw)


def span(name):
    return [note_to_midi(s) for s in REGISTRY[name]["range"].split("-")]


def cents_off(y, f0, start=0.05):
    """Autocorrelation pitch error, as in tests/test_instruments.py."""
    y = y[int(start * SR):int(start * SR) + 16384]
    y = y - y.mean()
    ac = np.fft.irfft(np.abs(np.fft.rfft(y * np.hanning(len(y)), 4 * len(y))) ** 2)
    p = SR / f0 * 4
    lo = int(p * 0.94)
    k = lo + int(np.argmax(ac[lo:int(p * 1.06) + 2]))
    k = k + 0.5 * (ac[k - 1] - ac[k + 1]) / (ac[k - 1] - 2 * ac[k] + ac[k + 1] + 1e-20)
    return 1200 * np.log2((SR * 4 / k) / f0)


def peak_at(y, f, a=0.1, b=0.55):
    """Spectral magnitude within 3 % of f, relative to the strongest line."""
    y = y[int(a * SR):int(b * SR)]
    sp = np.abs(np.fft.rfft(y * np.hanning(len(y)), 8 * len(y)))
    fr = np.fft.rfftfreq(8 * len(y), 1 / SR)
    return sp[(fr > f * 0.97) & (fr < f * 1.03)].max() / sp.max()


def centroid(y):
    return brightness(y[int(0.1 * SR):], SR)["centroid"]


def test_registered_render_and_contract():
    for n in NAMES:
        lo, hi = span(n)
        for sr in (22050, 44100, 48000):
            y = note(n, midi_to_freq((lo + hi) // 2), 0.3, sr=sr)
            assert np.all(np.isfinite(y)) and 0.01 < np.abs(y).max() < 1.5 and abs(y[-1]) < 1e-3, (n, sr)
    for k in W.SIGNAL_HORNS:
        y = note("signal_horn", 294.0, 0.3, kind=k)
        assert np.all(np.isfinite(y)) and 0.01 < np.abs(y).max() < 1.5, k


def test_in_tune_and_not_piercing():
    for n in NAMES:
        lo, hi = span(n)
        for m in (lo, (lo + hi) // 2, hi):
            f = midi_to_freq(m)
            y = note(n, f)
            assert abs(cents_off(y, f)) < 10, (n, m, round(float(cents_off(y, f)), 1))
            assert brightness(note(n, f, 0.5), SR)["above_5k"] < 0.03, (n, m)


def test_signal_horn_snaps_to_the_natural_series():
    n, f = W.natural_harmonic(330.0, W.SIGNAL_HORNS["bugle"][0])
    assert n == 3 and abs(f - 294.0) < 0.01
    assert abs(cents_off(note("signal_horn", 330.0, snap=1), f)) < 10
    # the 5th harmonic of a G bugle is 13.7 cents under the tempered B4
    assert abs(1200 * np.log2(5 * 98.0 / midi_to_freq(note_to_midi("B4"))) + 13.7) < 0.5
    assert centroid(note("signal_horn", 220.0, kind="lur")) < centroid(note("signal_horn", 220.0, kind="clairon"))


def test_calls_play_only_harmonics():
    for call, (kind, bpm, notes) in W.CALLS.items():
        f0 = W.SIGNAL_HORNS[kind][0]
        ev = W.call_events(call, f0, 60.0 / bpm)
        assert all(abs(f / f0 - round(f / f0)) < 1e-9 and round(f / f0) >= 2 for _, f, _ in ev), call
    ev = W.call_events("taps", 98.0, 1.2)
    assert len(ev) == 24 and {round(f / 98.0) for _, f, _ in ev} == {3, 4, 5, 6}
    y, sr = render_spec({"layers": [{"type": "bugle_call", "call": "taps"}]}, SR)
    total = sum(b for _, b in W.CALLS["taps"][2]) * 60.0 / 50.0
    assert total - 1.0 < y.shape[0] / sr < total + 1.0
    t0, f, d = ev[2]                                             # the first held note, C (harmonic 4)
    assert abs(cents_off(y, 4 * 98.0, start=t0 + 0.1)) < 10
    y, _ = render_spec({"layers": [{"type": "bugle_call", "call": "hunt"}]}, 22050)
    assert np.all(np.isfinite(y)) and np.abs(y).max() > 0.05


def test_bagpipe_chanters_and_drones():
    f = midi_to_freq(note_to_midi("D5"))
    assert peak_at(note("zampogna", f), 392.0) > 4 * peak_at(note("zampogna", f, left_level=0.0), 392.0)
    a = note("gaida", 440.0)
    assert peak_at(a, 293.66 / 4) > 0.02 and peak_at(note("gaida", 440.0, drone=0.0), 293.66 / 4) < 0.005
    y = note("gaida", 293.66, drone=0.0)                          # cylindrical chanter: odd harmonics dominate
    odd = sum(peak_at(y, k * 293.66) ** 2 for k in (1, 3, 5))
    even = sum(peak_at(y, k * 293.66) ** 2 for k in (2, 4, 6))
    assert even < 0.5 * odd
    f = midi_to_freq(note_to_midi("C6"))
    assert peak_at(note("biniou", f, bombarde=0.8), f / 2) > 5 * peak_at(note("biniou", f), f / 2)


def test_free_reeds():
    # the fifth reed (495 Hz) brings its third harmonic, 1485 Hz, which is not in the series of 330 Hz
    assert peak_at(note("sheng", 330.0, chord="fifth"), 1485.0) > 4 * peak_at(note("sheng", 330.0, chord="none"), 1485.0)
    y = note("chromatic_harmonica", 440.0, 1.0, slide_at=0.5)
    assert abs(cents_off(y, 440.0, start=0.1)) < 10
    assert abs(cents_off(y, 440.0 * 2 ** (1 / 12), start=0.6)) < 10
    y = note("bass_melodica", midi_to_freq(note_to_midi("E2")), 1.0)    # a long bass blade still speaks within 0.25 s
    rms = lambda a, b: np.sqrt(np.mean(y[int(a * SR):int(b * SR)] ** 2))
    assert rms(0.2, 0.3) > 0.4 * rms(0.6, 0.8)
    assert peak_at(note("hulusi", 523.25), 392.0) > 3 * peak_at(note("hulusi", 523.25, drone=0.0), 392.0)


def test_edge_flutes():
    assert W.jet_tilt(150.0) > W.jet_tilt(500.0) > W.jet_tilt(900.0)
    f = 659.25
    ratio = lambda y: peak_at(y, 2 * f) / peak_at(y, f)
    assert ratio(note("nose_flute", f)) < ratio(note("quena", f, vibrato=0.0))   # slow nasal jet: fewer harmonics
    y = note("siku", 440.0)                                       # stopped pipe: odd harmonics
    assert peak_at(y, 880.0) < 0.5 * peak_at(y, 1320.0)
    early, late = (np.sqrt(np.mean(note("siku", 440.0, soplo=s)[:int(0.015 * SR)] ** 2)) for s in (1.0, 0.0))
    assert early > 1.3 * late


def test_multi_ocarina():
    assert [W.ocarina_chamber(midi_to_freq(m), 3) for m in (69, 80, 81, 93, 100)] == [0, 0, 1, 2, 2]
    y = note("multi_ocarina", 880.0)
    assert peak_at(y, 1760.0) < 0.1                               # one Helmholtz resonance: nearly pure
    h = note("multi_ocarina", 880.0, harmony=-4)
    assert peak_at(h, 880.0 * 2 ** (-4 / 12)) > 0.3 and peak_at(y, 880.0 * 2 ** (-4 / 12)) < 0.05


def test_siku_hocket_alternates_rows():
    scale = [midi_to_freq(m) for m in (64, 67, 69, 71, 74, 76)]
    assert W.hocket_rows(scale) == [0, 1, 0, 1, 0, 1]
    assert W.hocket_rows(scale + scale[::-1]) == [0, 1, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0]
    y, sr = render_spec({"bpm": 120, "layers": [{"type": "siku_hocket", "steps": "E5 G5 A5 B5 D6 B5 A5 G5", "step": 0.5}]}, SR)
    assert np.all(np.isfinite(y)) and 1.8 < y.shape[0] / sr < 3.5
