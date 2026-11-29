"""vocal_styles: French prosody (speech_fr / speech._pitch_points_fr), *emphasis*, shouted speech, opera singers and
sung lyrics in fr / de / it."""
import numpy as np
import pytest
from scipy.signal import butter, hilbert, sosfiltfilt

import soundsynth  # noqa: F401
from soundsynth import analysis as A
from soundsynth import choir as C
from soundsynth import speech as SP
from soundsynth import vocal_styles as VS

SR = 22050


def _points(text, lang="fr", **kw):
    p, vs = SP._resolve(dict(lang=lang, **kw))
    ph = [x for x in SP.text_to_phrases(text, lang) if any(w.get("ph") for w in x["words"])]
    segs = SP._build_segments(ph, 1.0, 0.0, lang)
    while segs[-1]["ph"] == "_":
        segs.pop()
    pts = sorted(SP._pitch_points(segs, ph, vs, p["intonation"], float(p["emphasis"])))
    return segs, pts, vs["pitch"]


def _f0_at(pts, t):
    return float(np.interp(t, [a for a, _ in pts], [b for _, b in pts]))


def _end_ratio(text, lang="fr"):
    """F0 at the end of the utterance over F0 at the start of its last accented vowel."""
    segs, pts, base = _points(text, lang)
    last = [s for s in segs if s["ph"] != "_" and SP.PH[s["ph"]]["k"] in SP.VOWELISH and s["st"] >= 1][-1]
    return _f0_at(pts, segs[-1]["e"]) / _f0_at(pts, last["s"] + 0.2 * (last["e"] - last["s"]))


@pytest.mark.parametrize("text, rises", [
    ("Je mange une pomme.", False),
    ("Tu manges une pomme?", True),
    ("Est-ce que tu manges une pomme?", True),
    ("Qu'est-ce que tu manges?", False),
    ("Où est-ce que tu vas?", False),
    ("Pourquoi tu pleures?", False),
])
def test_french_sentence_types(text, rises):
    r = _end_ratio(text)
    assert (r > 1.3) if rises else (r < 0.9), (text, r)


def test_french_wh_word_is_high():
    segs, pts, base = _points("Comment tu t'appelles?")
    first = next(s for s in segs if s["ph"] != "_" and SP.PH[s["ph"]]["k"] in SP.VOWELISH)
    assert _f0_at(pts, first["s"] + 0.3 * (first["e"] - first["s"])) > 1.2 * base


def test_french_rhythmic_groups_rise_and_lengthen():
    text = "Le petit chat de ma voisine dort."
    words = SP.text_to_phrases(text, "fr")[0]["words"]
    assert [w.get("ap_end") for w in words] == [False, False, True, False, False, True, True]   # [le petit chat] [de ma voisine] [dort]
    segs, pts, base = _points(text)
    acc = [s for s in segs if s.get("ap") and s["st"] >= 1 and SP.PH[s["ph"]]["k"] in SP.VOWELISH]
    for s in acc[:-1]:                      # non-final groups: continuation rise on the accented syllable
        assert _f0_at(pts, s["e"]) > 1.08 * _f0_at(pts, s["s"] + 0.2 * (s["e"] - s["s"]))
    flat = [dict(s, ap=False) for s in segs]
    SP._durations(flat, 1.0)
    for s in acc[:-1]:                      # and is lengthened (the phrase-final one has its own, larger, lengthening)
        j = segs.index(s)
        assert s["dur"] > 1.15 * flat[j]["dur"]
    assert _end_ratio(text) < 0.9            # declarative: the last group falls


def test_french_continuation_before_comma():
    segs, pts, base = _points("Quand il pleut, je reste.")
    end0 = max(s["e"] for s in segs if s.get("phrase") == 0)
    assert _f0_at(pts, end0) > 1.2 * base
    assert _f0_at(pts, segs[-1]["e"]) < 0.9 * base


@pytest.mark.parametrize("lang, text, word", [("fr", "Je veux *cette* pomme.", 2), ("en", "I *said* no", 1)])
def test_emphasis_markup(lang, text, word):
    plain = text.replace("*", "")
    segs_e, pts_e, _ = _points(text, lang)
    segs_p, pts_p, _ = _points(plain, lang)

    def peak(segs, pts):
        v = [s for s in segs if s.get("word") == (0, word) and SP.PH[s["ph"]]["k"] in SP.VOWELISH]
        ts = np.linspace(v[0]["s"], v[-1]["e"], 50)
        return max(_f0_at(pts, t) for t in ts), sum(s["dur"] for s in segs if s.get("word") == (0, word))

    (fe, de), (fp, dp) = peak(segs_e, pts_e), peak(segs_p, pts_p)
    assert fe > 1.12 * fp and de > 1.1 * dp
    assert SP.to_phonemes(text, lang) == SP.to_phonemes(plain, lang)   # markup does not change the words


def test_shouted_speech_raises_f0_and_flattens_tilt():
    text = "everybody up now"
    n = SP.render_speech(text, SR)
    f0n, tn = A.periodicity(n, SR, ceiling=800)["f0"], A.spectral_tilt(n, SR)
    for kind, k in VS.SHOUTS.items():
        s = VS.shout_speech(text, SR, kind)
        f0s = A.periodicity(s, SR, ceiling=800)["f0"]
        assert abs(12 * np.log2(f0s / f0n) - 12 * np.log2(k["f0"])) < 3.0, kind      # F0 up by the model's factor
        assert A.spectral_tilt(s, SR) > tn + 1.5, kind                                  # flatter spectrum
        assert len(s) > len(n) * (0.95 * k["slow"] ** 0.8), kind                         # slower syllables


def _f0_track(y, f):
    sos = butter(4, [f * 0.8, f * 1.25], "bandpass", fs=SR, output="sos")
    ph = np.unwrap(np.angle(hilbert(sosfiltfilt(sos, y))))
    return np.diff(ph) * SR / (2 * np.pi)


@pytest.mark.parametrize("kind, freq", [("bass", 110.0), ("tenor", 262.0), ("lyric_soprano", 523.0),
                                        ("coloratura", 1047.0)])
def test_opera_pitch_and_vibrato(kind, freq):
    y = VS.opera_singer(freq, 3.0, SR, 0.9, kind=kind)
    c = 1200 * np.log2(_f0_track(y, freq)[int(0.8 * SR):int(2.6 * SR)] / freq)
    assert abs(np.median(c)) < 10.0
    spec = np.abs(np.fft.rfft((c - c.mean()) * np.hanning(c.size)))
    fr = np.fft.rfftfreq(c.size, 1 / SR)
    m = (fr > 2) & (fr < 12)
    rate = fr[m][np.argmax(spec[m])]
    assert abs(rate - VS.OPERA[kind]["rate"]) < 0.6 and 5.0 < rate < 7.0
    assert 40.0 < np.std(c) * np.sqrt(2) < 110.0          # +- 50..100 cents


def test_singers_formant_on_male_opera_voice():
    def peak_band(y):
        f = np.fft.rfftfreq(y.size, 1 / SR)
        p = np.convolve(np.abs(np.fft.rfft(y)) ** 2, np.ones(301) / 301, "same")
        m = (f > 1800) & (f < 4500)
        return f[m][np.argmax(p[m])], p[(f > 2400) & (f < 3200)].sum() / p[(f > 100) & (f < 5000)].sum()

    f_op, share_op = peak_band(VS.opera_singer(196.0, 1.5, SR, 0.9, kind="baritone"))
    _, share_plain = peak_band(C.voice(196.0, 1.5, SR, 0.9, voice="baritone", ring=0.0, style="pop"))
    assert 2300.0 < f_op < 3200.0 and share_op > 2.0 * share_plain


def test_coloratura_f1_tuned_to_f0():
    # at A5, F1 of "ee" (~300 Hz) sits under F0: tuning lifts it to the pitch, the fundamental gains
    def h1(**kw):
        y = C.sing_phrase([(0.0, 81.0, 1.2, 1.0)], SR, stereo=False, voice="coloratura", lyrics="ee", style="opera",
                          vibrato=0.0, **kw)
        x = y[int(0.4 * SR):int(1.0 * SR)]
        f = np.fft.rfftfreq(x.size, 1 / SR)
        p = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
        return p[np.abs(f - 880.0) < 30].sum() / p[(f > 100) & (f < 5000)].sum()
    assert h1(tuning=True, f1_margin=1.0) > 1.5 * h1(tuning=False)
    F = C.tuned_formants(C.voice_formants("coloratura", "i")["freqs"], 880.0, "coloratura", 1.0)[0]
    assert F[0] >= 880.0 * 2 ** (1 / 12) - 1e-6


@pytest.mark.parametrize("lang, lyrics, expect", [
    ("fr", "Au clair de la lu-ne", {"YY", "AX"}),
    ("fr", "en-fant chan-son", {"AN", "ON"}),
    ("de", "ich lie-be dich nacht", {"CC", "X"}),
    ("it", "Ca-sta di-va gnoc-chi", {"NY"}),
])
def test_lyrics_use_speech_g2p(lang, lyrics, expect):
    syl = C.parse_lyrics(lyrics, lang)
    ph = {p for s in syl for part in ("onset", "nucl", "coda") for p in s[part]}
    assert expect <= ph
    assert all(v in C._VT for s in syl for v in s["nucl"])
    assert syl != C.parse_lyrics(lyrics, "la")


def test_render_all_smoke():
    for sr in (22050, 44100):
        for kind in VS.SHOUTS:
            y = VS.shouted_speech(sr, text="allez *allez*", kind=kind, lang="fr")
            assert np.isfinite(y).all() and np.abs(y).max() < 1.0 and abs(y[0]) < 1e-3 and abs(y[-1]) < 1e-3
        for kind, freq in (("auto", 330.0), ("coloratura", 1200.0), ("bass", 98.0)):
            for lang, v in (("it", "ciel"), ("fr", "coeur"), ("de", "Lie")):
                y = VS.opera_singer(freq, 0.6, sr, 0.8, kind=kind, vowel=v, lang=lang)
                assert np.isfinite(y).all() and np.abs(y).max() < 1.5
    y = C.sing_phrase([(i * 0.3, 67 + i % 3, 0.3, 1.0) for i in range(6)], SR, voice="soprano",
                      lyrics="Au clair de la lu-ne", lang="fr", style="opera")
    assert np.isfinite(y).all()
