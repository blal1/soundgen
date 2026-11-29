"""Speech front-ends ja / zh / ar / ru: G2P rules, number words, tones and pitch accent, devoicing, clean renders."""
import numpy as np
import pytest

from soundsynth import speech as S
from soundsynth.speech_ar import number_words_ar
from soundsynth.speech_ja import number_words_ja
from soundsynth.speech_ru import number_words_ru
from soundsynth.speech_zh import contour_pitch, number_words_zh


def ph(text, lang):
    return S.to_phonemes(text, lang)


def words(text, lang):
    return [w for w in S.text_to_phrases(text, lang)[0]["words"] if w.get("ph")]


def f0_at(y, sr, t0, t1):
    """Autocorrelation F0 of y[t0:t1] (s): highest local peak at lags of 70-250 Hz."""
    x = y[int(t0 * sr):int(t1 * sr)]
    x = x - x.mean()
    r = np.correlate(x, x, "full")[len(x) - 1:]
    k = np.arange(int(sr / 250), int(sr / 70))
    k = k[(r[k] > r[k - 1]) & (r[k] >= r[k + 1])]
    return sr / k[np.argmax(r[k])]


# ---------------------------------------------------------------- Japanese
def test_ja_kana_and_romaji_agree():
    assert ph("konnichiwa", "ja") == ph("こんにちは", "ja") == "K O1 N N NY I1 CH I1 W A1"
    assert ph("sushi", "ja") == ph("すし", "ja") == "S S SH I1"
    assert ph("Tōkyō", "ja") == ph("toukyou", "ja") == ph("とうきょう", "ja") == "T O1 O1 K Y O1 O1"   # long = 2 morae
    assert ph("koohii", "ja") == ph("コーヒー", "ja")                                                  # ー repeats the vowel
    assert ph("kyakka", "ja") == ph("きゃっか", "ja")


def test_ja_moraic_n_and_geminates():
    assert ph("shinbun", "ja") == "SH I1 M M B UU1 N N"         # n before b = M, a whole mora (two segments)
    assert ph("ringo", "ja") == "DX I1 NG NG G O1"
    assert ph("kitte", "ja").startswith("K HH T T")             # geminate t
    assert ph("hito", "ja").startswith("CC") and ph("fune", "ja").startswith("F UU1")


def test_ja_devoicing():
    assert ph("desu", "ja") == "D E1 S S"                       # final u after s: the s lasts the mora
    assert ph("kita", "ja") == "K HH T A1"                      # i between k and t: aspiration
    assert ph("kiku", "ja").count("HH") == 1                    # never two devoiced morae in a row
    assert ph("kagi", "ja") == "K A1 G I1"                      # voiced neighbours: no devoicing


def test_ja_pitch_accent():
    assert words("sakura", "ja")[0]["levels"] == ["L", "H", "H"]          # heiban
    assert words("ame", "ja")[0]["levels"] == ["H", "L"]                  # atamadaka (dictionary)
    assert words("テレビ", "ja")[0]["levels"] == ["H", "L", "L"]          # loanword: 3rd mora from the end
    assert words("クリスマス", "ja")[0]["acc"] == 3
    assert words("káta", "ja")[0]["levels"] == ["H", "L"]                 # acute = accented mora
    w = words("ame ga sakura ga", "ja")
    assert w[1]["levels"] == ["L"] and w[3]["levels"] == ["H"]            # particles follow the word before
    assert w[2]["contours"][1][0][1] < w[0]["contours"][0][0][1]          # downstep after the accented word


def test_ja_numbers():
    assert number_words_ja(2025) == ["nisen", "nijuugo"]
    assert number_words_ja(300) == ["sanbyaku"] and number_words_ja(16) == ["juuroku"]
    assert number_words_ja(10000) == ["ichiman"] and number_words_ja(0) == ["zero"]
    assert ph("16", "ja") == ph("juuroku", "ja")


def test_ja_rejects_kanji():
    with pytest.raises(ValueError):
        S.to_phonemes("東京", "ja")


# ---------------------------------------------------------------- Mandarin
def test_zh_pinyin_forms_agree():
    assert ph("ni3hao3", "zh") == ph("nǐhǎo", "zh") == ph("你好", "zh") == "N I1 X AW1"
    assert ph("lv4", "zh") == ph("lǜ", "zh") == ph("lü4", "zh") == "L YY1"
    assert ph("xie4xie5", "zh") == "CC Y EH1 CC Y EH0"          # neutral tone unstressed


def test_zh_initials_and_apical_vowels():
    assert ph("zhi1", "zh") == "CH ER1" and ph("si4", "zh") == "S YI1"   # retroflex / dental apical i
    assert ph("qu4", "zh") == "CH HH YY1"                                # aspirated affricate, u = ü after q
    assert ph("ji1", "zh") == "CH I1" and ph("ci2", "zh") == "TS HH YI1"
    assert ph("bo1", "zh") == "B W O1" and ph("ge4", "zh") == "G UH1"


def test_zh_tone_sandhi():
    w = words("ni3 hao3 yi1 ge4 bu4 shi4 yi1 tian1", "zh")
    assert [x["tones"][0] for x in w] == [2, 3, 2, 4, 2, 4, 4, 1]
    assert [t for x in words("yi1 bai3 yi1 shi2", "zh") for t in x["tones"]] == [4, 3, 1, 2]   # yi in a number


def test_zh_tone_contour_shapes():
    vs = dict(S.VOICES["male"])

    def contour(tone_text):
        phr = S.text_to_phrases(tone_text, "zh")
        segs = S._build_segments(phr, 1.0, 0.0, "zh")
        return [f for _, f in contour_pitch(segs, phr, vs, "statement", 1.0)]
    t1, t2, t3, t4 = (contour(f"ma{k}") for k in (1, 2, 3, 4))
    assert abs(t1[-1] / t1[0] - 1) < 0.05 and t1[0] > vs["pitch"] * 1.2   # high level
    assert t2[-1] > t2[0] * 1.2 and min(t2) < t2[0]                        # rising, slight dip first
    assert min(t3) < t3[0] and t3[-1] > min(t3) * 1.3                      # dipping 214
    assert t4[-1] < t4[0] * 0.65                                           # falling 51
    half = contour("ma3 ma1")[:3]                                          # half third before another syllable
    assert half[-1] <= half[1] < half[0]


def test_zh_tones_in_the_audio():
    for text, rising in (("ma2", True), ("ma4", False)):
        y = S.render_speech(text, 22050, lang="zh", voice="male")
        env = np.abs(y) > 0.1
        idx = np.flatnonzero(env)
        a, b = idx[0] / 22050, idx[-1] / 22050
        d = b - a
        early, late = (f0_at(y, 22050, a + q * d - 0.02, a + q * d + 0.02) for q in (0.25, 0.8))
        assert (late > early * 1.08) if rising else (late < early / 1.2)


def test_zh_numbers_and_hanzi():
    assert number_words_zh(2025) == ["liang3", "qian1", "ling2", "er4", "shi2", "wu3"]
    assert number_words_zh(15) == ["shi2", "wu3"] and number_words_zh(101) == ["yi1", "bai3", "ling2", "yi1"]
    assert number_words_zh(20000) == ["er4", "wan4"]
    assert ph("2", "zh") == ph("er4", "zh")
    with pytest.raises(ValueError):
        S.to_phonemes("猫", "zh")


# ---------------------------------------------------------------- Arabic
def test_ar_romanisation_and_script_agree():
    assert ph("kitāb", "ar") == ph("kitaab", "ar") == ph("كِتَاب", "ar") == "K IR0 T AAR1 B"
    assert ph("ṣabāḥ", "ar") == ph("SabaaH", "ar")                       # ASCII capitals = emphatics / ḥ
    assert ph("الشَّمْسُ", "ar").startswith("AR0 SH SH AR1")             # sun letter: the l assimilates
    assert ph("al shams", "ar").startswith("AR0 SH | SH AR1")


def test_ar_stress():
    assert ph("madrasa", "ar") == "M AR1 D RR AR0 S AR0"                 # antepenult after two light syllables
    assert ph("shukran", "ar").startswith("SH UR1")                      # heavy penult
    assert ph("ṣabāḥ", "ar").endswith("AARQ1 HQ")                        # superheavy final


def test_ar_emphatics_pharyngeals_geminates():
    assert ph("ṭīn", "ar") == "TQ IIRQ1 N" and ph("tīn", "ar") == "T IIR1 N"
    assert S.PH["IIRQ"]["f"][1] < S.PH["IIR"]["f"][1] - 300 and S.PH["ARQ"]["f"][1] < S.PH["AR"]["f"][1] - 300
    assert "HQ" in ph("ḥubb", "ar") and ph("ʿayn", "ar").startswith("AIN") and ph("qalb", "ar").startswith("Q ARQ1")
    assert "T T" in ph("kattaba", "ar") and "RR" in ph("darrasa", "ar")
    assert "_" in ph("suʾāl", "ar")                                      # glottal stop = short break
    short = S.render_speech("kataba", 22050, lang="ar")
    long = S.render_speech("kaataba", 22050, lang="ar")
    assert len(long) > len(short)


def test_ar_unvocalised_script_is_refused():
    with pytest.raises(ValueError):
        S.to_phonemes("كتاب", "ar")


def test_ar_numbers():
    assert number_words_ar(25) == ["khamsa", "wa", "ʿishrūn"]
    assert number_words_ar(11) == ["aḥada", "ʿashar"] and number_words_ar(3000) == ["thalāthat", "ālāf"]
    assert number_words_ar(2) == ["ithnān"] and number_words_ar(200) == ["miʾatān"]
    assert ph("5", "ar") == ph("khamsa", "ar")


# ---------------------------------------------------------------- Russian
def test_ru_reduction_and_stress():
    assert ph("молоко", "ru") == "M AX0 L AQ0 K O1"                      # akanye: ɐ before the stress, ə further
    assert ph("хорошо", "ru") == "X AX0 DX AQ0 SH O1"
    assert ph("часы", "ru") == "CH IH0 S YI1"                            # ikanye after a soft consonant
    assert ph("за́мок", "ru") != ph("замо́к", "ru")                        # stress mark
    assert ph("замо́к", "ru").endswith("O1 K")


def test_ru_palatalisation():
    assert ph("мяч", "ru") == "M Y A1 CH"
    assert ph("хлеб", "ru").startswith("X LY")
    assert ph("жизнь", "ru") == "ZH YI1 Z NY"                            # жи = ɨ, soft final н


def test_ru_voicing():
    assert ph("город", "ru").endswith("T") and ph("хлеб", "ru").endswith("P")      # final devoicing
    assert ph("сделать", "ru").startswith("Z D")                                   # regressive voicing
    assert ph("вокзал", "ru").startswith("V AQ0 G Z")
    assert ph("лодка", "ru").startswith("L O1 T K")                                # regressive devoicing
    assert ph("к дому", "ru").startswith("G D O1") and ph("в Москву", "ru").startswith("V M")


def test_ru_numbers():
    assert number_words_ru(21) == ["двадцать", "один"]
    assert number_words_ru(2000) == ["две", "тысячи"] and number_words_ru(5000) == ["пять", "тысяч"]
    assert number_words_ru(1000) == ["тысяча"] and number_words_ru(1_000_000) == ["один", "миллион"]
    assert ph("21", "ru") == "D V A1 TS AX0 T | AQ0 D I1 N"


# ---------------------------------------------------------------- all
@pytest.mark.parametrize("sr", [22050, 44100])
@pytest.mark.parametrize("lang,text", [
    ("ja", "konnichiwa, watashi wa gakusei desu."), ("ja", "コーヒーをください"),
    ("zh", "ni3 hao3, wo3 shi4 xue2sheng5."), ("zh", "ma1 ma2 ma3 ma4 ma5?"),
    ("ar", "marḥaban, ana ṭālib."), ("ar", "السَّلَامُ عَلَيْكُمْ"), ("ru", "Привет, как дела? Двадцать один!")])
def test_render_is_clean(lang, text, sr):
    y = S.render_speech(text, sr, lang=lang)
    assert np.isfinite(y).all() and 0.1 < np.abs(y).max() <= 1.0
    assert abs(y[0]) < 1e-3 and abs(y[-1]) < 1e-3 and abs(y.mean()) < 0.01


def test_inventory():
    assert S.PH["UU"]["k"] == S.VOW and S.PH["YI"]["k"] == S.VOW and S.PH["AIN"]["k"] == S.GLI
    assert S.PH["HQ"]["k"] == S.ASP and S.PH["Q"]["k"] == S.STOP
    assert S.PH["UU"]["f"][1] > S.PH["U"]["f"][1] + 400                  # unrounded ɯ: much higher F2 than u
