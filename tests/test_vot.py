import numpy as np
import pytest

from soundsynth import speech


def _segs(text, lang, prevoice=None):
    return speech._build_segments(speech.text_to_phrases(text, lang), 1.0, 0.0, lang, prevoice)


def _head_after(segs, ph):
    i = next(j for j, s in enumerate(segs) if s["ph"] == ph)
    return segs[i + 1]["head"], segs[i + 1]["head_asp"]


@pytest.mark.parametrize("word,ph,vot", [("па", "P", 0.018), ("та", "T", 0.020), ("ка", "K", 0.038)])
def test_russian_initial_voiceless_short_lag(word, ph, vot):
    head, asp = _head_after(_segs(word, "ru"), ph)
    assert abs(head - vot) < 1e-9 and asp < 1.0


def test_russian_medial_voiceless_vot():
    assert abs(_head_after(_segs("ака", "ru"), "K")[0] - 0.035) < 1e-9
    assert abs(_head_after(_segs("ата", "ru"), "T")[0] - 0.018) < 1e-9


@pytest.mark.parametrize("word,lead", [("ба", 0.070), ("да", 0.075), ("га", 0.078)])
def test_russian_prevoiced_by_default(word, lead):
    s = _segs(word, "ru")
    assert abs(s[0]["lead"] - lead) < 1e-9 and s[0]["dur"] >= lead
    assert "lead" not in _segs(word, "ru", False)[0]


def test_arabic_vot_by_vowel_and_emphatic():
    assert abs(_head_after(_segs("ta", "ar"), "T")[0] - 0.016) < 1e-9
    assert abs(_head_after(_segs("ki", "ar"), "K")[0] - 0.043) < 1e-9
    assert abs(_head_after(_segs("ṭu", "ar"), "TQ")[0] - 0.024) < 1e-9
    assert abs(_head_after(_segs("kataba", "ar"), "T")[0] - 0.017) < 1e-9   # intervocalic
    assert _head_after(_segs("ṭa", "ar"), "TQ")[0] < _head_after(_segs("ti", "ar"), "T")[0]


def test_arabic_prevoicing_and_glottal():
    assert abs(_segs("ba", "ar")[0]["lead"] - 0.093) < 1e-9
    assert abs(_segs("di", "ar")[0]["lead"] - 0.103) < 1e-9
    assert abs(_segs("ḍu", "ar")[0]["lead"] - 0.094) < 1e-9
    s = _segs("saʾala", "ar")
    v = [x for x in s if x.get("glot")]
    assert v and abs(v[0]["head"] - speech.AR_GLOTTAL_VOT) < 1e-9 and v[0]["head_asp"] == 0.0


def test_english_spanish_unchanged():
    assert abs(_head_after(_segs("pa", "en"), "P")[0] - 0.058) < 1e-9
    assert "lead" not in _segs("ba", "es")[0]
    assert abs(_segs("ba", "es", True)[0]["lead"] - 0.138) < 1e-9


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_render_ru_ar_finite(sr):
    for text, lang in (("да, бабушка", "ru"), ("ḍarb ṭālib saʾala", "ar")):
        y = speech.render_speech(text, sr=sr, lang=lang)
        assert np.isfinite(y).all() and np.abs(y).max() > 0
        assert abs(float(np.mean(y))) < 0.01
    a = speech.render_speech("ба", sr=sr, lang="ru")
    b = speech.render_speech("ба", sr=sr, lang="ru", prevoice=False)
    head = int(0.05 * sr)
    assert np.abs(a[:head]).max() > np.abs(b[:head]).max()   # stronger voicing bar before the release
