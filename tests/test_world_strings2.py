"""World chordophones, second lot (soundsynth/world_strings2.py): damper pedal, frets and sympathetic strings, harmonics and lever,
diapasons, chord bars and drones, harp pedal glissandos, detuned unisons, virginal pluck point."""
import numpy as np
from scipy.signal import find_peaks

from soundsynth import instruments as I
from soundsynth.notes import midi_to_freq, note_to_midi
from soundsynth.world_strings2 import (BOWED2, DIAPASON_T60, _bow_note, _bow_params, LUTES, autoharp_strings, bau_harmonic, drone_freqs, hammered_spec, harp_set,
                                  harp_strings, lute_spec, unison_factor, wood_body)

SR = 44100
NAMES = ["yangqin", "cimbalom", "rebab", "kamancheh", "kemenche", "gadulka", "gusle", "biwa", "sanshin", "gayageum", "geomungo", "dan_bau",
         "dan_tranh", "theorbo", "archlute", "baroque_guitar", "viola_da_gamba", "violone", "viola_d_amore", "autoharp",
         "appalachian_dulcimer", "epinette_vosges", "psaltery", "celtic_harp", "pedal_harp", "paraguayan_harp", "upright_piano",
         "honky_tonk", "fortepiano", "virginal", "spinet"]


def _band(y, f, lo, hi, w=0.01):
    seg = y[int(lo * SR):int(hi * SR)]
    seg = seg * np.hanning(seg.size)
    S = np.abs(np.fft.rfft(seg, 1 << 18))
    fr = np.fft.rfftfreq(1 << 18, 1 / SR)
    return float(S[(fr > f * (1 - w)) & (fr < f * (1 + w))].max())


def _energy(y, lo, hi):
    return float(np.sum(y[int(lo * SR):int(hi * SR)] ** 2)) + 1e-30


def _onsets(y, dist=0.04, win=0.004, prom=0.2):
    k = int(win * SR)
    e = np.convolve(np.abs(y), np.ones(k) / k, "same")
    p, _ = find_peaks(e, distance=int(dist * SR), prominence=prom * e.max())
    return p / SR


def _pitch(seg, f0):
    """Spectral peak near f0 (Hz), parabolic."""
    seg = seg * np.hanning(seg.size)
    S = np.abs(np.fft.rfft(seg, 1 << 19))
    fr = np.fft.rfftfreq(1 << 19, 1 / SR)
    m = (fr > f0 * 0.85) & (fr < f0 * 1.2)
    i = np.nonzero(m)[0][np.argmax(S[m])]
    a, b, c = np.log(S[i - 1:i + 2] + 1e-30)
    return fr[i] + 0.5 * (a - c) / (a - 2 * b + c) * (fr[1] - fr[0])


def test_render_all_names_registered():
    for n in NAMES:
        assert n in I.REGISTRY, n
        lo = I.REGISTRY[n]["range"].split("-")[0]
        for sr in (22050, 48000):
            y = I.render_note(n, midi_to_freq(note_to_midi(lo) + 7), 0.3, sr, 0.8)
            assert np.all(np.isfinite(y)) and 1e-3 < np.abs(y).max() < 4.0 and abs(y[0]) < 1e-2 and abs(y[-1]) < 1e-3, n   # the plucked engine's click noise starts on its first sample (~0.2 %)


def test_cimbalom_damper_pedal_cuts_the_note():
    f = 293.66
    up = I.render_note("cimbalom", f, 0.3, SR, 0.9, pedal=1)
    down = I.render_note("cimbalom", f, 0.3, SR, 0.9, pedal=0)
    # felt damper, tau 60 ms: 0.3 s after the end the damped note is more than 40 dB under the ringing one
    assert _energy(up, 0.55, 0.8) > 1e4 * _energy(down, 0.55, 0.8)
    assert hammered_spec("cimbalom", 110.0)["courses"] == 3 and hammered_spec("cimbalom", 440.0)["courses"] == 4


def test_yangqin_tremolo_rate():
    """Alternating hammers at `tremolo` strokes per second, the second hand softer: the envelope carries the rate and half of it."""
    def env_spec(y):
        k = int(0.004 * SR)
        e = np.convolve(np.abs(y[:SR]), np.ones(k) / k, "same")
        E = np.abs(np.fft.rfft(e - e.mean(), 1 << 17))
        fr = np.fft.rfftfreq(1 << 17, 1 / SR)
        return lambda f: E[(fr > f - 0.7) & (fr < f + 0.7)].max() / np.median(E[(fr > 3) & (fr < 40)])
    a = env_spec(I.render_note("yangqin", 440.0, 1.0, SR, 0.9, tremolo=12.0))
    b = env_spec(I.render_note("yangqin", 440.0, 1.0, SR, 0.9))
    assert a(12.0) > 8 and a(6.0) > 8 and a(12.0) > 2 * b(12.0)


def test_gadulka_and_viola_d_amore_sympathetic_ring():
    for name, f in (("gadulka", 440.0), ("viola_d_amore", 293.66)):
        on = I.render_note(name, f, 0.4, SR, 0.9, sympathetic=0.6)
        off = I.render_note(name, f, 0.4, SR, 0.9, sympathetic=0.0)
        assert on.size > off.size + int(1.0 * SR)
        late = _band(on, f, 0.9, 1.6)
        assert late > 0.01 * _band(on, f, 0.05, 0.35), name                 # still ringing a second after the bow


def test_frets_ring_after_the_bow():
    f = 196.0
    fret = I.render_note("viola_da_gamba", f, 0.4, SR, 0.9, frets=1)
    finger = I.render_note("viola_da_gamba", f, 0.4, SR, 0.9, frets=0)
    assert _energy(fret, 0.5, 0.9) > 3 * _energy(finger, 0.5, 0.9)


def test_viol_body_scales_with_size():
    t, b = wood_body(0.36), wood_body(0.69)
    assert t["body"][0][0] == 424 and abs(b["body"][0][0] / 424 - 0.36 / 0.69) < 1e-9
    assert BOWED2["viol_bass"]["cavity"][0] < BOWED2["viol_treble"]["cavity"][0] < BOWED2["kemenche"]["cavity"][0]


def test_gusle_horsehair_loses_its_highs():
    """Horsehair string: high-partial T60 0.12 s against a gut string's 0.3 on the same skin body: a darker bowed spectrum."""
    f = 349.23
    p = {k: v[0] for k, v in _bow_params().items()}
    def centroid(y):
        S = np.abs(np.fft.rfft(y[int(0.2 * SR):int(0.5 * SR)]))
        fr = np.fft.rfftfreq(int(0.3 * SR), 1 / SR)
        return float((S * fr).sum() / S.sum())
    hair = centroid(_bow_note(BOWED2["gusle"], f, 0.6, SR, 0.9, p))
    gut = centroid(_bow_note(dict(BOWED2["gusle"], t60_hi=0.3), f, 0.6, SR, 0.9, p))
    assert BOWED2["gusle"]["t60_hi"] == 0.12 and hair < 0.8 * gut


def test_dan_bau_harmonic_choice_and_lever_bend():
    assert bau_harmonic(392.0, 130.81)[0] == 3 and abs(bau_harmonic(392.0, 130.81)[1]) < 3
    h, c = bau_harmonic(440.0, 130.81)
    assert h == 3 and 190 < c < 205                                        # A4 = third harmonic of C3 with the lever up a tone
    f = 392.0
    y = I.render_note("dan_bau", f, 1.2, SR, 0.9, bend=300.0, bend_at=0.2, bend_time=0.2)
    end = _pitch(y[int(0.8 * SR):int(1.2 * SR)], f * 2 ** 0.25)
    assert abs(1200 * np.log2(end / (f * 2 ** 0.25))) < 10


def test_theorbo_diapasons_are_long_open_strings():
    s = lute_spec("theorbo", 49.0)                                         # G1: a diapason
    assert s["scale"] == LUTES["theorbo"]["long"] and s["courses"] == 1
    assert abs(s["t60"] - LUTES["theorbo"]["t60"] * DIAPASON_T60) < 1e-12
    assert lute_spec("theorbo", 110.0)["scale"] == LUTES["theorbo"]["scale"]


def test_biwa_sawari_and_geomungo_stick():
    f = 164.81
    def hf(y):
        return _energy(np.diff(y), 0.1, 0.5) / _energy(y, 0.1, 0.5)
    assert hf(I.render_note("biwa", f, 0.6, SR, 0.9, sawari=1.0)) > 1.3 * hf(I.render_note("biwa", f, 0.6, SR, 0.9, sawari=0.0))
    def low(y):
        S = np.abs(np.fft.rfft(y[:int(0.04 * SR)] * np.hanning(int(0.04 * SR)), 1 << 14)) ** 2
        fr = np.fft.rfftfreq(1 << 14, 1 / SR)
        return S[(fr > 60) & (fr < 160)].sum() / S.sum()
    g = 220.0
    assert low(I.render_note("geomungo", g, 0.4, SR, 0.9, stick=1.0)) > 2 * low(I.render_note("geomungo", g, 0.4, SR, 0.9, stick=0.0))


def test_autoharp_bar_keeps_chord_tones_and_mutes_the_rest():
    f = 130.81
    s = autoharp_strings(f, "maj", 1.0)
    assert [i for i, (_, o) in enumerate(s) if o] == [0, 4, 7, 12]
    y = I.render_note("autoharp", f, 1.0, SR, 0.9, chord="maj")
    assert _band(y, f * 2 ** (4 / 12), 0.4, 0.9, 0.005) > 10 * _band(y, f * 2 ** (3 / 12), 0.4, 0.9, 0.005)
    m = I.render_note("autoharp", f, 1.0, SR, 0.9, chord="min")
    assert _band(m, f * 2 ** (3 / 12), 0.4, 0.9, 0.005) > 10 * _band(m, f * 2 ** (4 / 12), 0.4, 0.9, 0.005)


def test_drone_zither_drones_follow_the_tonic():
    for name, tonic in (("appalachian_dulcimer", 146.83), ("epinette_vosges", 130.81)):
        f = 2 * tonic * 2 ** (4 / 12)                                     # a melody note a major third above the octave
        a = I.render_note(name, f, 0.8, SR, 0.9, drone=0.6)
        b = I.render_note(name, f, 0.8, SR, 0.9, drone=0.0)
        for d in drone_freqs(tonic):
            assert _band(a, d, 0.2, 0.7) > 10 * _band(b, d, 0.2, 0.7), (name, d)


def test_pedal_settings_set_the_glissando_notes():
    assert harp_set("C D Eb F G Ab Bb") == [0, 2, 3, 5, 7, 8, 10]
    dim = harp_set("C D# Eb F# Gb A B")                                  # D# = Eb and F# = Gb: the sweep doubles them (diminished seventh + B)
    assert sorted(set(dim)) == [0, 3, 6, 9, 11]
    fs = harp_strings(261.63, harp_set("C D E F G A B"), 8)
    assert np.allclose(fs, [midi_to_freq(m) for m in (60, 62, 64, 65, 67, 69, 71, 72)])
    assert np.allclose(harp_strings(261.63, harp_set("C D E F G A B"), -3), [midi_to_freq(m) for m in (60, 59, 57)])
    y = I.render_note("pedal_harp", 261.63, 1.2, SR, 0.9, gliss=8, rate=8.0, pedals="C D Eb F G Ab Bb")
    t = _onsets(y[:int(1.2 * SR)], dist=0.08, win=0.01)
    assert len(t) == 8 and abs(np.median(np.diff(t)) - 0.125) < 0.015
    assert _band(y, midi_to_freq(63), 0.3, 1.1, 0.004) > 5 * _band(y, midi_to_freq(64), 0.3, 1.1, 0.004)


def test_honky_tonk_unisons_beat():
    f = 440.0
    assert abs(600 * np.log2(unison_factor(12.0)) + 12.0) < 1e-9
    def beat(y, lo, hi):
        e = np.abs(y[int(0.2 * SR):int(1.8 * SR)])
        k = int(0.01 * SR)
        e = np.convolve(e, np.ones(k) / k, "same")
        E = np.abs(np.fft.rfft(e - e.mean(), 1 << 17))
        fr = np.fft.rfftfreq(1 << 17, 1 / SR)
        return E[(fr > lo) & (fr < hi)].max() / np.median(E[(fr > 0.5) & (fr < 20)])
    expect = f * (2 ** (12 / 1200) - 1)                                   # outer strings 12 cents from the middle one: ~3 Hz
    a = I.render_note("honky_tonk", f, 2.0, SR, 0.9, detune=12.0)
    b = I.render_note("honky_tonk", f, 2.0, SR, 0.9, detune=0.0)
    assert beat(a, 0.7 * expect, 2.4 * expect) > 1.5 * beat(b, 0.7 * expect, 2.4 * expect)


def test_upright_half_blow_is_softer():
    a = I.render_note("upright_piano", 261.63, 0.5, SR, 0.9)
    b = I.render_note("upright_piano", 261.63, 0.5, SR, 0.9, soft=1)
    assert np.max(np.abs(b)) < 0.85 * np.max(np.abs(a))


def test_virginal_muselar_plucked_near_the_middle_loses_even_partials():
    f = 130.81
    def r2(y):
        return _band(y, 2 * f, 0.05, 0.5) / _band(y, f, 0.05, 0.5)
    assert r2(I.render_note("virginal", f, 0.6, SR, 0.9, kind="muselar")) < 0.5 * r2(I.render_note("virginal", f, 0.6, SR, 0.9, kind="spinett"))
