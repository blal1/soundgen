"""World vocal styles, voice qualities, French interjections and the supporter chant (soundsynth.world_voices)."""
import numpy as np
import pytest
from scipy.signal import hilbert, welch

from soundsynth import choir as C
from soundsynth import filters as FL
from soundsynth import instruments as I
from soundsynth import speech as SP
from soundsynth import world_voices as W
from soundsynth.analysis import brightness, hnr, sharpness, yin
from soundsynth.notes import midi_to_freq, note_to_midi
from soundsynth.sfx import render_sfx

SR = 22050


def _env(y, sr, fc=30.0):
    return FL.lowpass(np.abs(hilbert(y)), fc, sr, order=2)


def _f0_mod(y, sr):
    """(rate Hz, sd cents) of the F0 modulation between 2 and 12 Hz."""
    f = yin(y, sr, 60, 600, hop=0.005)
    f = f[f > 0]
    c = 1200 * np.log2(f / np.median(f))
    c = (c - np.convolve(c, np.ones(40) / 40, "same"))[20:-20]
    sp = np.abs(np.fft.rfft(c * np.hanning(len(c))))
    fr = np.fft.rfftfreq(len(c), 0.005)
    m = (fr > 2) & (fr < 12)
    return float(fr[m][np.argmax(sp[m])]), float(np.std(c))


def _subharmonic_db(y, sr, f0):
    """Level of the half-integer partials re the harmonics (1..5), dB."""
    fr, P = welch(y, sr, nperseg=8192)
    b = lambda f: P[(fr > f - 0.08 * f0) & (fr < f + 0.08 * f0)].max()      # noqa: E731
    return 10 * np.log10(np.mean([b((k + 0.5) * f0) for k in range(1, 6)]) / np.mean([b(k * f0) for k in range(1, 6)]))


def _slots(y, sr, t0, pulse, n, cycles, win=0.08):
    """Energy in the first `win` s of each of the n pulses of a cycle, summed over the cycles."""
    s = np.zeros(n)
    for c in range(cycles):
        for k in range(n):
            t = t0 + (n * c + k) * pulse
            s[k] += np.sum(y[int(t * sr):int((t + win) * sr)] ** 2)
    return s / s.max()


# ---------------------------------------------------------------------------------------------- world styles
def test_call_sings_the_maqam_neutral_third():
    P = W.call_plan(phrases=2)
    assert all(abs(((m - P["tonic"]) * 100) % 1200 - min(P["scale"], key=lambda c: abs(c - ((m - P["tonic"]) * 100) % 1200))) < 1e-6
               for _, m, _, _ in P["notes"])
    y = W.world_vocal(SR, kind="call", cycles=2, echo=0.0)
    t0, _, c = P["phrases"][1]
    assert c == 2
    d = next(n[2] for n in P["notes"] if n[0] == t0)
    f = yin(y[int((t0 + 0.3 * d) * SR):int((t0 + 0.85 * d) * SR)], SR, 100, 800)
    cents = 1200 * np.log2(np.median(f[f > 0]) / midi_to_freq(P["tonic"]))
    assert abs(cents - 350.0) < 15.0, cents                       # rast: neither 300 nor 400


def test_joik_is_pentatonic_and_pulses_at_its_rate():
    P = W.joik_plan(pulse=4.5)
    pcs = {round(((m - P["tonic"]) * 100) % 1200) for _, m, _, _ in P["notes"]}
    assert pcs <= set(W.PENTA_MINOR) and len(pcs) >= 3
    y = W.world_vocal(SR, kind="joik", tempo=4.5)
    e = _env(y, SR)[::50]
    e = e - e.mean()
    sp = np.abs(np.fft.rfft(e * np.hanning(len(e))))
    fr = np.fft.rfftfreq(len(e), 50 / SR)
    m = (fr > 1.5) & (fr < 12)
    assert abs(fr[m][np.argmax(sp[m])] - 4.5) < 0.3


def test_pygmy_parts_interlock_and_yodel():
    P = W.pygmy_plan(cycles=3)
    ons = [{round((t - 0.05) / P["pulse"]) % 12 for t, _, _, _ in q["notes"]} for q in P["parts"].values()]
    assert set().union(*ons) == set(range(12)) and sum(map(len, ons)) == 12        # every pulse, exactly one part
    parts = W.pygmy_parts(SR, cycles=3)
    for name, y in parts.items():
        le = np.log(_env(y, SR, 40) + 1e-4)
        nov = np.maximum(np.diff(le), 0)
        s = np.array([sum(nov[int((0.05 + (12 * c + k) * P["pulse"] - 0.03) * SR):int((0.05 + (12 * c + k) * P["pulse"] + 0.05) * SR)].sum()
                          for c in range(3)) for k in range(12)])
        assert set(np.argsort(s)[::-1][:4]) == set(W.AKA_PARTS[name]["onsets"]), (name, np.round(s / s.max(), 2))
    yod = [m for _, m, _, _ in P["parts"]["yodel"]["notes"]]
    assert min(abs(a - b) for a, b in zip(yod[::2], yod[1::2])) >= 9          # chest-to-head leaps


def test_kecak_groups_interlock_on_every_pulse():
    parts = W.kecak_parts(SR, pulse=0.15, cycles=4, men=6)
    for g, pat in enumerate(W.KECAK):
        s = _slots(parts[f"group{g + 1}"], SR, 0.05, 0.15, 8, 4)
        off = [k for k in range(8) if k not in pat]
        assert min(s[list(pat)]) > 0.5 and max(s[off]) < 0.1, (g, np.round(s, 2))
    assert set().union(*W.KECAK) == set(range(8))


def test_qawwali_call_and_response():
    P = W.qawwali_plan(cycles=1)
    parts = W.qawwali_parts(SR, cycles=1)
    (c0, c1), (r0, r1) = P["calls"][0], P["responses"][0]
    e = lambda y, a, b: np.sum(y[int(a * SR):int(b * SR)] ** 2) / ((b - a) * SR)        # noqa: E731
    assert e(parts["lead"], c0, c1 - 0.3) > 100 * e(parts["lead"], r0 + 0.5, r1)
    assert e(parts["chorus"], r0, r1) > 100 * e(parts["chorus"], c0, c1 - 0.3)
    melisma = [n for n in P["lead"] if abs(n[2] - 0.25 * P["beat"]) < 1e-9]
    assert len(melisma) == 16
    s = _slots(parts["claps"], SR, 0.0, P["beat"], 1, int(P["end"] / P["beat"]), win=0.05)
    assert s[0] == 1.0
    cl = _env(parts["claps"], SR, 200)
    on = np.array([np.argmax(cl[int(t * SR):int((t + P["beat"] * 0.5) * SR)]) / SR for t in P["claps"]])
    assert np.all(on < 0.04)                                     # each clap within 40 ms of its beat


# ---------------------------------------------------------------------------------------------- voice qualities
def _vowel(voice):
    y = SP.render_speech(phonemes="AA", sr=SR, voice=voice, rate=0.15, intonation="flat")
    return y[int(0.25 * len(y)):int(0.75 * len(y))]


def test_elderly_speech_tremor_rough_and_f0():
    for old, young in (("elderly_male", "male"), ("elderly_female", "female")):
        y = _vowel(old)
        rate, _ = _f0_mod(y, SR)
        assert 4.0 <= rate <= 7.0, (old, rate)
        assert hnr(y, SR) < hnr(_vowel(young), SR) - 3.0
    assert SP.VOICES["elderly_male"]["pitch"] > SP.VOICES["male"]["pitch"]
    assert SP.VOICES["elderly_female"]["pitch"] < SP.VOICES["female"]["pitch"]


def test_hoarse_speech_has_subharmonics_low_f0_and_noise():
    y, m = _vowel("hoarse"), _vowel("male")
    assert _subharmonic_db(y, SR, SP.VOICES["hoarse"]["pitch"]) > _subharmonic_db(m, SR, 115.0) + 20.0
    assert hnr(y, SR) < hnr(m, SR) - 6.0 and SP.VOICES["hoarse"]["pitch"] < 100


def _murmur_frames(y, sr):
    """Frames of a nasal murmur: within 8 dB of the loudest frame, spectral centroid under 300 Hz."""
    h = int(0.01 * sr)
    fr = np.fft.rfftfreq(2 * h, 1 / sr)
    L, cen = [], []
    for i in range(0, len(y) - 2 * h, h):
        X = np.abs(np.fft.rfft(y[i:i + 2 * h] * np.hanning(2 * h))) ** 2
        L.append(X.sum())
        cen.append((X * fr).sum() / (X.sum() + 1e-20))
    L = 10 * np.log10(np.array(L) / max(L))
    return int(np.sum((L > -8) & (np.array(cen) < 300)))


def test_cold_turns_nasals_into_stops():
    assert _murmur_frames(SP.render_speech("mama mama", SR, voice="male"), SR) > 15
    # a voiced oral stop keeps a short low voice bar in its closure: "mama" with a cold must look like a real "baba"
    cold = _murmur_frames(SP.render_speech("mama mama", SR, voice="cold"), SR)
    assert cold <= _murmur_frames(SP.render_speech("baba baba", SR, voice="cold"), SR) + 1, cold
    assert W.denasal_syllable("ma", "la") == "/B A/" and W.denasal_syllable("non", "fr") == "/D AO/"


def test_sung_qualities():
    plain = C.voice(196.0, 2.5, SR, 0.9, voice="tenor", vibrato=40.0, vib_rate=5.0)
    old = W.voice_quality(196.0, 2.5, SR, 0.9, quality="elderly", voice="tenor")
    seg = lambda y: y[int(0.3 * SR):int(2.2 * SR)]            # noqa: E731
    rate, sd = _f0_mod(seg(old), SR)
    assert 4.0 <= rate <= 6.0 and sd > 10.0
    assert hnr(seg(old), SR) < hnr(seg(plain), SR) - 2.0      # same tremor depth: the rest is jitter, shimmer, breath
    straight = C.voice(110.0, 2.0, SR, 0.9, voice="bass", vibrato=0.0)
    hoarse = W.voice_quality(110.0, 2.0, SR, 0.9, quality="hoarse", voice="bass")
    seg2 = lambda y: y[int(0.3 * SR):int(1.7 * SR)]           # noqa: E731
    assert _subharmonic_db(seg2(hoarse), SR, 110.0) > _subharmonic_db(seg2(straight), SR, 110.0) + 20.0
    assert hnr(seg2(hoarse), SR) < hnr(seg2(straight), SR) - 6.0
    child = W.voice_quality(392.0, 1.0, SR, 0.9, quality="child")
    adult = C.voice(392.0, 1.0, SR, 0.9, voice="soprano", style="children")
    cen = lambda y: np.sum(np.abs(np.fft.rfft(y)) ** 2 * np.fft.rfftfreq(len(y), 1 / SR)) / np.sum(np.abs(np.fft.rfft(y)) ** 2)  # noqa: E731
    assert cen(child) > cen(adult)                            # shorter tract: formants x 1.16


def test_voice_quality_registry_checks():
    """The per-instrument checks of tests/test_instruments.py, for this module's instrument."""
    e = I.REGISTRY["voice_quality"]
    lo, hi = (note_to_midi(n) for n in e["range"].split("-"))
    for m in (lo, (lo + hi) // 2, hi):
        y = I.render_note("voice_quality", midi_to_freq(m), 0.6, 44100, 0.9)
        x = y[int(0.05 * 44100):int(0.05 * 44100) + 16384]
        x = x - x.mean()
        ac = np.fft.irfft(np.abs(np.fft.rfft(x * np.hanning(len(x)), 4 * len(x))) ** 2)
        p = 44100 / midi_to_freq(m) * 4
        k = int(p * 0.94) + int(np.argmax(ac[int(p * 0.94):int(p * 1.06) + 2]))
        k = k + 0.5 * (ac[k - 1] - ac[k + 1]) / (ac[k - 1] - 2 * ac[k] + ac[k + 1] + 1e-20)
        c = 1200 * np.log2((44100 * 4 / k) / midi_to_freq(m))
        assert abs(c) < 10, (m, c)
        assert brightness(y, 44100)["above_5k"] < 0.03
        pure = sharpness(I.render_note("sine", midi_to_freq(m), 0.5, 44100, 0.9), 44100)
        assert sharpness(y, 44100) < max(pure + 1.0, 1.5)
        assert abs(y[-1]) < 1e-3 and np.max(np.abs(y)) < 4.0
    for q in W.QUALITIES:
        for sr in (22050, 44100, 48000):
            y = W.voice_quality(261.6, 0.4, sr, 0.9, quality=q, vowel="ma")
            assert np.all(np.isfinite(y)) and 1e-3 < np.max(np.abs(y)) < 1.5 and abs(y[-1]) < 1e-3, (q, sr)


# ---------------------------------------------------------------------------------------------- French interjections
@pytest.mark.parametrize("word,ph", [("hop", "AO1 P"), ("aïe", "A1 Y"), ("ouf", "U1 F"), ("oups", "U1 P S"), ("bof", "B AO1 F"),
                                     ("pfff", "P F"), ("chut", "SH YY1 T"), ("miam", "M Y A1 M"), ("beurk", "B OE1 RH K"),
                                     ("ouille", "U1 Y")])
def test_french_interjections_read_right(word, ph):
    assert SP.to_phonemes(word, lang="fr") == ph
    y = SP.render_speech(word, SR, lang="fr")
    assert np.all(np.isfinite(y)) and 0.2 < len(y) / SR < 1.5 and np.max(np.abs(y)) > 0.1


# ---------------------------------------------------------------------------------------------- supporters
def test_supporter_clap_pattern_and_answer():
    P = W.supporter_plan("clap", 120.0, 2)
    parts = W.supporter_parts(SR, "clap", 120.0, 2, crowd=6)
    cl = _env(parts["claps"], SR, 200)
    for tc in P["claps"]:
        assert np.argmax(cl[int((tc - 0.06) * SR):int((tc + 0.1) * SR)]) / SR - 0.06 < 0.04
    beats = (np.array(P["claps"]) - 0.1) / P["beat"]
    assert np.allclose(beats[:5], W.CLAP_BAR)                # x.x.xxx.
    P = W.supporter_plan("call_response", 120.0, 4)
    parts = W.supporter_parts(SR, "call_response", 120.0, 4, crowd=6, drums=False)
    (c0, c1), = P["calls"]
    e = lambda y, a, b: np.sum(y[int(a * SR):int(b * SR)] ** 2) / ((b - a) * SR)        # noqa: E731
    assert e(parts["leader"], c0, c1) > 100 * e(parts["leader"], c1 + 0.2, P["end"])
    assert e(parts["crowd"], c1 + 0.1, P["end"]) > 100 * e(parts["crowd"], c0, c1 - 0.2)


# ---------------------------------------------------------------------------------------------- smoke
@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_render_all(sr):
    small = dict(qawwali=dict(cycles=1), call=dict(cycles=1), joik=dict(cycles=1), pygmy=dict(cycles=1),
                 kecak=dict(cycles=2, men=3))
    for k, kw in small.items():
        if k == "qawwali" and sr != 22050:
            kw["instruments"] = False
        y = render_sfx("world_vocal", sr, kind=k, **kw)
        assert y.ndim == 1 and np.all(np.isfinite(y)) and 0.05 < np.max(np.abs(y)) < 1.5, k
        assert abs(y[0]) < 1e-3 and abs(y[-1]) < 1e-3 and abs(np.mean(y)) < 1e-2, k
    for k in W.CHANT_KINDS:
        y = render_sfx("supporter_chant", sr, kind=k, bars=2, crowd=4)
        assert y.ndim == 1 and np.all(np.isfinite(y)) and 0.05 < np.max(np.abs(y)) < 1.5, k
        assert abs(y[0]) < 1e-3 and abs(y[-1]) < 1e-3, k
    a = render_sfx("world_vocal", sr, kind="joik", cycles=1, seed=3)
    assert np.array_equal(a, render_sfx("world_vocal", sr, kind="joik", cycles=1, seed=3))
