"""World chordophones (soundsynth/world_strings.py): course detune / octave strings, sympathetic ring, tremolo rate, rasgueado onsets, tunings."""
import numpy as np
from scipy.signal import find_peaks

from soundsynth import instruments as I
from soundsynth.world_strings import PL, SAZ_TUNINGS, _ascending

SR = 44100
NAMES = list(PL) + ["sarangi", "esraj", "rasgueado"]


def _band(y, f, lo, hi):
    """Spectral amplitude near f over the window [lo, hi] s."""
    seg = y[int(lo * SR):int(hi * SR)]
    seg = seg * np.hanning(seg.size)
    S = np.abs(np.fft.rfft(seg, 1 << 18))
    fr = np.fft.rfftfreq(1 << 18, 1 / SR)
    return float(S[(fr > f * 0.99) & (fr < f * 1.01)].max())


def _envelope_peaks(y, dist=0.04, win=0.004):
    k = int(win * SR)
    e = np.convolve(np.abs(y), np.ones(k) / k, "same")
    p, _ = find_peaks(e, distance=int(dist * SR), prominence=0.1 * e.max())
    return p / SR


def test_render_all_names_and_registered():
    for n in NAMES:
        assert n in I.REGISTRY, n
        lo = I.REGISTRY[n]["range"].split("-")[0]
        from soundsynth.notes import note_to_midi, midi_to_freq
        for sr in (22050, 48000):
            y = I.render_note(n, midi_to_freq(note_to_midi(lo) + 7), 0.3, sr, 0.8)
            assert np.all(np.isfinite(y)) and 1e-3 < np.abs(y).max() < 1.5, n


def test_twelve_string_has_octave_energy():
    f = 82.41
    a = I.render_note("guitar_12", f, 0.5, SR, 0.9)
    b = I.render_note("guitar_12", f, 0.5, SR, 0.9, octave=0.0)
    ra = _band(a, 2 * f, 0.05, 0.4) / _band(a, f, 0.05, 0.4)
    rb = _band(b, 2 * f, 0.05, 0.4) / _band(b, f, 0.05, 0.4)
    assert ra > 1.5 * rb, (ra, rb)


def test_course_detune_beats():
    """A double course (charango, 6 cents) beats at 2 f sin(pi * cents / 1200)-ish: the envelope of the sustained note oscillates."""
    f = 440.0
    y = I.render_note("charango", f, 1.0, SR, 0.9)
    seg = y[int(0.1 * SR):int(0.9 * SR)]
    e = np.abs(np.fft.rfft(np.abs(seg) - np.abs(seg).mean(), 1 << 16))
    fr = np.fft.rfftfreq(1 << 16, 1 / SR)
    expect = f * (2 ** (6 / 1200) - 1)             # beat of two strings 6 cents apart
    assert 0.5 < expect < 3.0
    assert e[(fr > 0.5 * expect) & (fr < 2 * expect)].max() > 3 * np.median(e[(fr > 5) & (fr < 40)])


def test_sympathetic_strings_ring_after_the_note_is_damped():
    sa = 146.83
    for name in ("sarod", "veena", "sarangi"):
        on = I.render_note(name, sa, 0.25, SR, 0.9, sa=sa, sympathetic=0.5)
        off = I.render_note(name, sa, 0.25, SR, 0.9, sa=sa, sympathetic=0.0)
        k = min(on.size, off.size)
        assert on.size > off.size
        late_on = _band(on, sa, 1.2, 1.9)
        late_off = _band(off, sa, 1.2, 1.9) if off.size > int(1.9 * SR) else 1e-9
        assert late_on > 10 * late_off + 1e-6, (name, late_on, late_off)


def test_sympathetic_ring_is_tuned_to_the_drone_set():
    sa = 146.83
    y = I.render_note("sarod", 2 * sa, 0.25, SR, 0.9, sa=sa, sympathetic=0.5, taraf=11)
    assert _band(y, 2 * sa, 1.0, 1.8) > 3 * _band(y, 2 * sa * 2 ** (50 / 1200) * 1.0 + 25, 1.0, 1.8)


def test_tremolo_rate():
    for name in ("pipa", "balalaika", "domra"):
        y = I.render_note(name, 440.0, 1.0, SR, 0.9, tremolo=12.0)
        t = _envelope_peaks(y[:int(1.0 * SR)], dist=0.05)
        assert 10 <= len(t) <= 14, (name, len(t))
        assert abs(np.median(np.diff(t)) - 1 / 12) < 0.012, name
    still = _envelope_peaks(I.render_note("pipa", 440.0, 1.0, SR, 0.9)[:SR], dist=0.05)
    assert len(still) <= 2


def test_rasgueado_onset_count():
    for fan in (3, 4, 5):
        y = I.render_note("rasgueado", 110.0, 0.6, SR, 0.9, fan=fan, rate=10.0)
        t = _envelope_peaks(y, dist=0.06, win=0.01)
        assert len(t) == fan, (fan, t)
        assert abs(np.median(np.diff(t)) - 0.1) < 0.02


def test_flamenco_golpe_adds_a_low_knock():
    a = I.render_note("flamenco_guitar", 220.0, 0.5, SR, 0.9, golpe=0.0)
    b = I.render_note("flamenco_guitar", 220.0, 0.5, SR, 0.9, golpe=1.0)
    def low(y):
        S = np.abs(np.fft.rfft(y[:int(0.04 * SR)] * np.hanning(int(0.04 * SR)), 1 << 14)) ** 2
        fr = np.fft.rfftfreq(1 << 14, 1 / SR)
        return S[(fr > 60) & (fr < 160)].sum() / S.sum()
    assert low(b) > 2 * low(a)


def test_saz_tunings_follow_the_duzen_letters():
    assert _ascending(SAZ_TUNINGS["bozuk"]) == ("A3", "D4", "G4")
    assert _ascending(SAZ_TUNINGS["misket"]) == ("A3", "D4", "F#4")
    assert _ascending(SAZ_TUNINGS["abdal"]) == ("A3", "A3", "G4")
    I.render_note("saz", 220.0, 0.3, SR, 0.8, tuning="kayseri")


def test_body_maxima_pipa_over_yueqin_over_guitar():
    """Measured body maxima: pipa near 700 Hz, yueqin near 500 Hz (the body bank peaks there)."""
    def peak(name):
        return max(PL[name][2]["body"], key=lambda b: b[2])[0]
    assert peak("pipa") == 700 and peak("yueqin") == 500
    assert peak("pipa") > peak("yueqin")
