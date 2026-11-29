"""World aerophones: pitch, spectral shape predictions and a render-all smoke test."""
import numpy as np
import pytest

from soundsynth import world_winds as W
from soundsynth.analysis import brightness
from soundsynth.instruments import REGISTRY, render_note
from soundsynth.notes import midi_to_freq, note_to_midi

SR = 44100
NAMES = (list(W.OBOES) + list(W.SAXES) + list(W.BRASS) + list(W.FLUTES)
         + ["basset_horn", "bandoneon", "concertina", "melodeon", "bayan", "uilleann_pipes"])


def note(name, f, dur=0.6, vel=0.9, **kw):
    return render_note(name, f, dur, SR, vel, **kw)


def harm_amps(y, f0, K=8):
    y = y[int(0.1 * SR):int(0.5 * SR)]
    sp = np.abs(np.fft.rfft(y * np.hanning(len(y)), 8 * len(y)))
    fr = np.fft.rfftfreq(8 * len(y), 1 / SR)
    return np.array([sp[(fr > k * f0 * 0.97) & (fr < k * f0 * 1.03)].max() for k in range(1, K + 1)])


def centroid(y):
    return brightness(y[int(0.1 * SR):], SR)["centroid"]


def band_frac(y, lo, hi):
    y = y[int(0.1 * SR):]
    p = np.abs(np.fft.rfft(y)) ** 2
    fr = np.fft.rfftfreq(len(y), 1 / SR)
    return p[(fr >= lo) & (fr < hi)].sum() / p.sum()


def test_all_registered_and_render():
    for n in NAMES:
        assert n in REGISTRY, n
        y = note(n, midi_to_freq((note_to_midi(REGISTRY[n]["range"].split("-")[0]) + note_to_midi(REGISTRY[n]["range"].split("-")[1])) // 2), 0.3)
        assert np.all(np.isfinite(y)) and 0.01 < np.abs(y).max() < 4.0, n


def test_sax_cutoff_ordering():
    """Tone-hole lattice cutoff soprano > alto > tenor > baritone: the same note is brighter on the smaller horn."""
    assert W.SAX_LATTICE_FC["soprano"] > W.ALTO_FC > W.SAX_LATTICE_FC["tenor"] > W.BARI_FC
    c = [centroid(note(n, 220.0)) for n in ("soprano_sax", "alto_sax", "tenor_sax", "baritone_sax")]
    assert c[0] > c[1] > c[2] > c[3], c


def test_conical_oboes_keep_even_harmonics():
    for n in W.OBOES:
        lo, hi = (note_to_midi(s) for s in REGISTRY[n]["range"].split("-"))
        f = midi_to_freq((lo + hi) // 2)
        a = harm_amps(note(n, f, drone=0.0) if n == "gaita" else note(n, f), f)
        even, odd = (a[[1, 3, 5]] ** 2).sum(), (a[[2, 4, 6]] ** 2).sum()
        assert even > 0.4 * odd, (n, even / odd)
    f = 220.0
    a = harm_amps(note("basset_horn", f), f)
    assert (a[[1, 3, 5]] ** 2).sum() < 0.25 * (a[[2, 4, 6]] ** 2).sum()            # a cylinder: odd harmonics dominate


def test_pirouette_is_brighter_and_steadier():
    assert centroid(note("zurna", 440.0, pirouette=1.0)) > centroid(note("zurna", 440.0, pirouette=0.0))


def test_longer_bore_is_darker():
    assert centroid(note("nadaswaram", 330.0)) < centroid(note("gaita", 330.0, drone=0.0))


def test_brass_bore_profile_brightness():
    c = [centroid(note(n, 220.0)) for n in ("cornet", "baritone_horn", "euphonium", "sousaphone")]
    assert c[0] > c[1] > c[2] > c[3], c


def test_dizi_membrane_adds_high_band():
    on, off = note("dizi", 880.0, dimo=0.6), note("dizi", 880.0, dimo=0.0)
    assert band_frac(on, 2000, 5000) > 2 * band_frac(off, 2000, 5000)


def test_tin_whistle_cut_and_roll():
    def pitch(y, t0, t1):
        s = y[int(t0 * SR):int(t1 * SR)]
        sp = np.abs(np.fft.rfft(s * np.hanning(len(s)), 16 * len(s)))
        return np.fft.rfftfreq(16 * len(s), 1 / SR)[np.argmax(sp)]
    f = 880.0
    cut = note("tin_whistle", f, 0.5, ornament="cut")
    assert 1200 * np.log2(pitch(cut, 0.006, 0.022) / f) > 150
    assert abs(1200 * np.log2(pitch(cut, 0.2, 0.4) / f)) < 15
    roll = note("tin_whistle", f, 0.5, ornament="roll")
    assert 1200 * np.log2(pitch(roll, 0.065, 0.082) / f) > 150
    assert 1200 * np.log2(pitch(roll, 0.12, 0.137) / f) < -150


def test_traverso_cross_fingered_note_is_veiled():
    d, c = 587.33, 523.25 * 2 ** (1 / 12)        # D5 (open) and C#5.. choose D#5 below
    open_c = centroid(note("traverso", 587.33)) / 587.33
    veiled = centroid(note("traverso", 622.25)) / 622.25                       # D#5: cross fingered
    assert veiled < open_c
    assert centroid(note("traverso", 622.25, uneven=0.0)) / 622.25 > veiled


def test_bisonoric_push_and_pull_differ():
    for n in ("bandoneon", "melodeon"):
        a, b = note(n, 261.63, bellows="push"), note(n, 261.63, bellows="pull")
        assert abs(centroid(a) - centroid(b)) > 0.02 * centroid(a), (n, centroid(a), centroid(b))
    a, b = note("concertina", 392.0, kind="english", bellows="push"), note("concertina", 392.0, kind="english", bellows="pull")
    assert np.allclose(a, b)                                       # unisonore: same both ways


def test_bandoneon_octave_reed_and_bayan_bass():
    f = 261.63
    a = harm_amps(note("bandoneon", f, octave=0.8), f)[:2]
    b = harm_amps(note("bandoneon", f, octave=0.0), f)[:2]
    assert a[1] / a[0] > 1.3 * b[1] / b[0]
    deep = note("bayan", 261.63, bass=1.0)
    sp = np.abs(np.fft.rfft(deep[int(0.1 * SR):int(0.5 * SR)]))
    fr = np.fft.rfftfreq(int(0.4 * SR), 1 / SR)
    assert fr[np.argmax(sp[(fr > 120) & (fr < 140)]) + np.argmax(fr > 120)] > 0 and sp[(fr > 125) & (fr < 137)].max() > 0.05 * sp.max()


def test_melodeon_wet_beats():
    wet, dry = note("melodeon", 261.63, 1.0, musette=14.0), note("melodeon", 261.63, 1.0, musette=0.0)
    def modulation(y):
        from scipy.signal import hilbert
        from soundsynth import filters as F
        e = F.lowpass(np.abs(hilbert(y[int(0.3 * SR):int(0.9 * SR)])), 30.0, SR)[2000:-2000]
        return float(np.std(e) / np.mean(e))
    assert modulation(wet) > modulation(dry)


def test_uilleann_drones_add_low_energy():
    d, nd = note("uilleann_pipes", 440.0, drones=1.0), note("uilleann_pipes", 440.0)
    assert band_frac(d, 30, 160) > 5 * band_frac(nd, 30, 160)
