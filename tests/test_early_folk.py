"""Early and folk instruments: Renaissance winds, Tibetan horns, Nordic / Welsh bowed strings, extended basses, bows and
monochord, jaw harps, electric keys."""
import numpy as np

from soundsynth import early_folk as E
from soundsynth.analysis import brightness, sharpness
from soundsynth.instruments import REGISTRY, render_note
from soundsynth.notes import midi_to_freq, note_to_midi, to_freq

SR = 44100
NAMES = ["crumhorn", "shawm", "sackbut", "cornett", "serpent", "ophicleide", "dungchen", "dungkar", "nyckelharpa", "hardingfele",
         "crwth", "electric_bass", "upright_slap", "musical_bow", "monochord", "mouth_harp", "pianet", "electric_grand", "rhodes_bass"]
# wound bass strings: the stiff-string stretch puts the upper partials sharp on the lowest notes and the autocorrelation follows
# them (as for upright_bass / finger_bass in tests/test_instruments.py); the fundamental itself is checked on the spectrum
LOOSE = {"electric_bass", "upright_slap"}


def note(name, f, dur=0.6, vel=0.9, sr=SR, **kw):
    return render_note(name, f, dur, sr, vel, **kw)


def raw(name, f, dur=0.6, vel=0.9, sr=SR, **kw):
    return REGISTRY[name]["fn"](f, dur, sr, vel, **kw)


def span(name):
    return [note_to_midi(s) for s in REGISTRY[name]["range"].split("-")]


def cents_off(y, f0, start=0.05):
    a = int(start * SR)
    return 1200 * np.log2(E.period_pitch(y[a:a + 16384], SR, f0) / f0)


def spec(y, a, b):
    y = y[int(a * SR):int(b * SR)]
    sp = np.abs(np.fft.rfft(y * np.hanning(len(y)), 8 * len(y)))
    return np.fft.rfftfreq(8 * len(y), 1 / SR), sp


def line(y, f, a=0.1, b=0.55):
    """Spectral magnitude within 3 % of f."""
    fr, sp = spec(y, a, b)
    return sp[(fr > f * 0.97) & (fr < f * 1.03)].max()


def peak_at(y, f, a=0.1, b=0.55):
    fr, sp = spec(y, a, b)
    return line(y, f, a, b) / sp.max()


def centroid(y):
    return brightness(y[int(0.1 * SR):], SR)["centroid"]


def test_registered_render_and_contract():
    for n in NAMES:
        assert n in REGISTRY, n
        lo, hi = span(n)
        for sr in (22050, 44100, 48000):
            y = raw(n, midi_to_freq((lo + hi) // 2), 0.3, sr=sr)
            assert np.all(np.isfinite(y)) and 0.01 < np.abs(y).max() < 1.5 and abs(y[-1]) < 1e-3 and abs(y[0]) < 1e-2, (n, sr)
            assert abs(np.mean(y)) < 0.01, (n, sr)
        for m in (lo - 5, hi + 7):                   # out of span, short and long notes, as the registry test renders them
            for dur, vel in ((0.03, 1.0), (1.0, 0.3)):
                y = note(n, midi_to_freq(m), dur, vel)
                assert np.all(np.isfinite(y)) and 1e-4 < np.abs(y).max() < 4.0 and abs(y[-1]) < 1e-3, (n, m, dur)


def test_in_tune_and_not_piercing():
    for n in NAMES:
        lo, hi = span(n)
        for m in (lo, (lo + hi) // 2, hi):
            f = midi_to_freq(m)
            y = note(n, f)
            assert abs(cents_off(y, f)) < (25 if n in LOOSE else 10), (n, m, round(float(cents_off(y, f)), 1))
            y = note(n, f, 0.5)
            assert brightness(y, SR)["above_5k"] < 0.03, (n, m)
            if m <= 96:
                sh, pure = sharpness(y, SR), sharpness(note("sine", f, 0.5), SR)
                assert sh < max(pure + 1.0, 1.5) and sh < 2.4, (n, m, round(sh, 2), round(pure, 2))


def test_bass_fundamentals_exact():
    from soundsynth.friction import _spectral_peak
    for n, m, kw in (("electric_bass", "B0", dict(strings=6)), ("electric_bass", "E1", {}), ("upright_slap", "E1", dict(slaps=0))):
        f = to_freq(m)
        got = _spectral_peak(note(n, f, 1.0, **kw)[int(0.1 * SR):int(0.9 * SR)], f, SR)
        assert abs(1200 * np.log2(got / f)) < 3, (n, m, got)


# ----------------------------------------------------------------------------- winds
def test_crumhorn_cylinder_and_cap():
    f = to_freq("A3")
    y = note("crumhorn", f)
    assert peak_at(y, 3 * f) > 2 * peak_at(y, 2 * f)          # cylindrical bore: odd harmonics lead
    # the cap: the reed's drive does not follow the dynamic, so the timbre barely moves
    assert abs(centroid(raw("crumhorn", f, vel=0.3)) / centroid(raw("crumhorn", f, vel=1.0)) - 1) < 0.03


def test_shawm_is_conical_with_a_radiating_bell():
    f = to_freq("A3")
    s, c = note("shawm", f), note("crumhorn", f)
    assert peak_at(s, 2 * f) > 2 * peak_at(c, 2 * f)          # cone: the even harmonics are back
    assert centroid(raw("shawm", f, bell=1.0)) > 1.15 * centroid(raw("shawm", f, bell=0.0))     # the bell lets the highs out


def test_sackbut_opens_less_than_trombone():
    f = to_freq("F3")
    sp, sf = centroid(raw("sackbut", f, vel=0.3)), centroid(raw("sackbut", f, vel=1.0))
    tp, tf = centroid(raw("trombone", f, vel=0.3)), centroid(raw("trombone", f, vel=1.0))
    assert sf < tf and sf / sp < tf / tp


def test_serpent_forked_notes_veiled():
    for m, veiled in (("C3", False), ("C#3", True)):
        f = to_freq(m)
        r = centroid(raw("serpent", f, uneven=1.0)) / centroid(raw("serpent", f, uneven=0.0))
        assert (r < 0.95) if veiled else abs(r - 1) < 1e-6, (m, r)


def test_ophicleide_keyed_notes():
    assert not E.ophicleide_keyed(to_freq("C3")) and not E.ophicleide_keyed(to_freq("G3")) and E.ophicleide_keyed(to_freq("C#3"))
    assert centroid(raw("ophicleide", to_freq("C#3"))) < centroid(raw("ophicleide", to_freq("C3")))


def test_cornett_tone_hole_cutoff():
    f = to_freq("A4")
    assert centroid(raw("cornett", f)) < centroid(raw("trumpet", f))


# ----------------------------------------------------------------------------- Tibetan horns
def test_dungchen_natural_tones_and_growl():
    n, f = E.dungchen_harmonic(120.0)
    assert n == 2 and abs(f - E.C_AIR / 3.0) < 1e-9
    assert abs(cents_off(note("dungchen", 120.0, snap=1), f)) < 10
    f = to_freq("A2")
    assert peak_at(note("dungchen", f, 1.0, growl=1.0), f / 2) > 3 * peak_at(note("dungchen", f, 1.0, growl=0.0), f / 2)


def test_dungkar_pair_beats():
    f, c = 220.0, 30.0
    y = raw("dungkar", f, 2.5, pair=c)
    env = np.abs(y[int(0.3 * SR):int(2.3 * SR)])
    env = np.convolve(env, np.ones(441) / 441, mode="same")[::441]          # 100 Hz envelope
    sp = np.abs(np.fft.rfft((env - env.mean()) * np.hanning(env.size), 16 * env.size))
    fr = np.fft.rfftfreq(16 * env.size, 0.01)
    beat = fr[1 + np.argmax(sp[1:])]
    assert abs(beat - f * (2 ** (c / 1200) - 1)) < 0.4, beat


# ----------------------------------------------------------------------------- bowed
def test_sympathetic_strings_ring_on():
    # E4 and D5 are among the sympathetic tunings: once the bowed string has died away, they still ring at the note
    for n, f in (("nyckelharpa", to_freq("E4")), ("hardingfele", to_freq("D5"))):
        on, off = raw(n, f, 0.5, sympathetic=1.0, drone=0.0), raw(n, f, 0.5, sympathetic=0.0, drone=0.0)
        late = on[off.size:off.size + int(0.4 * SR)]
        assert np.sqrt(np.mean(late ** 2)) > 0.02 * np.sqrt(np.mean(off ** 2)), n
        fr, sp = spec(on, off.size / SR, off.size / SR + 0.4)
        k = fr[np.argmax(sp)] / f
        assert abs(k - round(k)) < 0.01, (n, k)          # the ring is on the note's own harmonic series


def test_drones_and_crwth_octaves():
    f = to_freq("F#4")                        # stopped on the D string: the open A below is the drone
    d = E.drone_string(f, E.HARDING)
    assert abs(d - to_freq("A3")) < 0.01
    assert line(raw("hardingfele", f, drone=0.8, sympathetic=0.0), d) > 4 * line(raw("hardingfele", f, drone=0.0, sympathetic=0.0), d)
    assert abs(E.drone_string(to_freq("C4"), E.CRWTH) - to_freq("D4")) < 0.01
    f = to_freq("E4")
    assert peak_at(raw("crwth", f, octave=1.0, drone=0.0), 2 * f) > 1.5 * peak_at(raw("crwth", f, octave=0.0, drone=0.0), 2 * f)


# ----------------------------------------------------------------------------- basses
def test_slides_fretless_smooth_fretted_stepped():
    s = E.slide_semitones(SR, SR, 3.0, 0.5, fretted=False)
    k = E.slide_semitones(SR, SR, 3.0, 0.5, fretted=True)
    assert abs(s[int(0.25 * SR)] + 1.5) < 0.01 and set(np.unique(k)) <= {-3.0, -2.0, -1.0, 0.0}
    f = to_freq("A1")
    y = raw("electric_bass", f, 1.0, kind="fretless", slide=3.0, slide_time=0.3)
    early = E.period_pitch(y[int(0.03 * SR):int(0.03 * SR) + 4096], SR, f * 2 ** (-2.5 / 12))
    assert early < f * 2 ** (-1.0 / 12)


def test_fretless_mwah_blooms():
    f = to_freq("A1")
    band = lambda y: line(y, 10 * f, 0.1, 0.3)
    assert band(raw("electric_bass", f, kind="fretless", mwah=1.0)) > 1.5 * band(raw("electric_bass", f, kind="fretless", mwah=0.0))


def test_upright_slap_click_count():
    dur, k = 0.9, 2
    ts = E.slap_times(dur, k)
    assert np.allclose(ts, [0.0, 0.3, 0.6])
    from soundsynth import filters as F
    y = raw("upright_slap", to_freq("A1"), dur, slaps=k)
    e = np.convolve(np.abs(F.highpass(y, 1500.0, SR, order=4)), np.ones(88) / 88, mode="same")
    hits = [i / SR for i in range(1, e.size - 1) if e[i] > 0.3 * e.max() and e[i] == e[max(0, i - 2000):i + 2000].max()]
    assert len(hits) == 3 and np.allclose(hits, ts, atol=0.01), hits


# ----------------------------------------------------------------------------- bows, monochord, jaw harps
def _strongest_harmonic(y, f, a, b, hmax=8):
    return 2 + int(np.argmax([line(y, h * f, a, b) for h in range(2, hmax + 1)]))


def test_mouth_bow_selects_harmonics():
    f, dur = to_freq("A2"), 2.0
    y = raw("musical_bow", f, dur, harmonics="3 5 2 6")
    for i, h in enumerate((3, 5, 2, 6)):
        assert _strongest_harmonic(y, f, i * 0.5 + 0.1, i * 0.5 + 0.45) == h, (i, h)


def test_braced_bow_second_fundamental():
    f, dur = to_freq("A2"), 1.2
    y = raw("musical_bow", f, dur, kind="braced", brace=3.0)
    f2 = f * 2 ** (3 / 12)
    assert line(y, f2, 0.7, 1.1) > 3 * line(y, f2, 0.1, 0.5)


def test_monochord_far_segment_rings():
    assert abs(E.monochord_other(100.0, 2 / 3) - 200.0) < 1e-9
    f = to_freq("C3")
    on, off = raw("monochord", f, 0.5, sympathetic=1.0), raw("monochord", f, 0.5, sympathetic=0.0)
    assert line(on, 2 * f, 0.6, 1.2) > 1.5 * line(off, 2 * f, 0.6, 1.2)


def test_jaw_harps_by_kind():
    f = to_freq("C3")
    assert np.allclose(E.pluck_times(1.0, 4.0), [0, 0.25, 0.5, 0.75])
    late = lambda y: np.sqrt(np.mean(y[int(0.4 * SR):int(0.6 * SR)] ** 2)) / np.sqrt(np.mean(y[int(0.01 * SR):int(0.1 * SR)] ** 2))
    assert late(raw("mouth_harp", f, 0.8, kind="kubing", rate=0)) < 0.3 * late(raw("mouth_harp", f, 0.8, kind="khomus"))
    y = raw("mouth_harp", f, 1.0, kind="khomus", harmonics="5 7")
    assert _strongest_harmonic(y, f, 0.1, 0.45) == 5 and _strongest_harmonic(y, f, 0.6, 0.95) == 7
    # the slot lets air out only beyond the clearance: one pulse per cycle, narrower as the swing decays
    x = np.cos(np.linspace(0, 2 * np.pi, 1000, endpoint=False))
    assert np.mean(E.lamella_flow(x, 0.2) > 0) > np.mean(E.lamella_flow(0.5 * x, 0.2) > 0) > 0


# ----------------------------------------------------------------------------- electric keys
def test_pianet_pickups_and_pad():
    f = to_freq("A3")
    n, t = raw("pianet", f, pickup="N"), raw("pianet", f, pickup="T")
    assert peak_at(n, 2 * f) > 2 * peak_at(t, 2 * f)            # the electrostatic pickup is lopsided
    y = raw("pianet", f, 0.5)
    assert np.abs(y[int(0.58 * SR):]).max() < 0.03 * np.abs(y).max()     # the pad falls back on the reed at key-up (20 ms)


def test_electric_grand_piezo_thin_bass():
    f = to_freq("C2")
    assert peak_at(raw("electric_grand", f), f) < 0.5 * peak_at(raw("upright_piano", f), f)


def test_rhodes_bass_cabinet():
    f = to_freq("E2")
    hi = lambda y: brightness(y[int(0.05 * SR):], SR)["centroid"]
    assert hi(raw("rhodes_bass", f, drive=0.0)) < hi(raw("rhodes", f))
