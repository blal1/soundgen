"""Italian speech front-end (lang="it"): rules, stress, geminates, numbers, clean render."""
import numpy as np

from soundsynth import speech as S
from soundsynth.speech_it import number_words_it


def ph(text):
    return S.to_phonemes(text, "it")


def test_rules():
    assert ph("casa") == "K A1 Z A0"                        # penultimate stress, s between vowels = Z
    assert ph("ciao") == "CH A1 O0"                         # c before i = CH, the i is silent
    assert ph("giorno").startswith("JH O1")
    assert ph("chiesa").startswith("K Y E1")                # ch = K
    assert ph("figlio") == "F I1 LY O0" and ph("gnocchi").startswith("NY O1")
    assert ph("scuola").startswith("S K W O1")
    assert ph("pesce") == "P E1 SH E0"                      # sc before e = SH
    assert ph("quando").startswith("K W A1")
    assert ph("cinque").endswith("NG K W E0")


def test_stress_and_accent():
    assert ph("città") == "CH I0 T T A1"                    # accented final vowel
    assert ph("caffè").endswith("EH1")
    assert ph("università").endswith("A1")
    assert ph("amici") == "A0 M I1 CH I0"


def test_geminates_are_longer():
    assert ph("fatto") == "F A1 T T O0" and ph("fato") == "F A1 T O0"
    assert ph("nonno") == "N O1 N N O0"
    short = S.render_speech("fato", 22050, lang="it")
    long = S.render_speech("fatto", 22050, lang="it")
    assert len(long) > len(short)


def test_numbers():
    assert number_words_it(17) == ["diciassette"]
    assert number_words_it(21) == ["ventuno"] and number_words_it(28) == ["ventotto"] and number_words_it(23) == ["ventitré"]
    assert number_words_it(121) == ["centoventuno"] and number_words_it(2025) == ["duemila", "venticinque"]
    assert ph("23").endswith("E1")                          # ventitré: accented final
    assert ph("17") == ph("diciassette")


def test_phonemes():
    assert S.PH["NY"]["k"] == S.NAS and S.PH["LY"]["k"] == S.LIQ and S.PH["DZ"]["k"] == S.AFFR
    assert ph("zero").startswith("DZ")


def test_render_is_clean():
    y = S.render_speech("attenzione, pericolo! diciassette punti.", 22050, lang="it")
    assert np.isfinite(y).all() and 0.1 < np.abs(y).max() <= 1.0
