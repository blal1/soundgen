"""Portuguese speech front-end (lang="pt" Brazilian, "pt-pt" European): rules, nasals, numbers, formants, render."""
import numpy as np

from soundsynth import speech as S
from soundsynth.speech_pt import number_words_pt


def ph(text, lang="pt"):
    return S.to_phonemes(text, lang)


def test_rules():
    assert ph("casa") == "K AP1 Z AQ0"                      # tonic AP, final -a = AQ
    assert ph("filho") == "F IP1 LY UP0" and ph("banho") == "B AP1 NY UP0"      # lh, nh, final -o = u
    assert ph("chave").startswith("SH AP1")
    assert ph("pão") == "P APN1 W" and ph("mãe") == "M APN1 Y"                  # nasal diphthongs
    assert ph("campo") == "K APN1 P UP0" and ph("bom") == "B OPN1" and ph("fim") == "F IPN1"
    assert ph("limões").startswith("L IP0 M OPN1 Y")
    assert ph("cama") == "K AP1 M AQ0"                       # nasal consonant kept before a vowel
    assert ph("brasil").endswith("IP1 W")                   # final l = W (Brazil)
    assert ph("carro").startswith("K AP1 X") and ph("falar").endswith("AP1 DX")


def test_palatalisation_and_variant():
    assert ph("dia").startswith("JH") and ph("tarde") == "T AP1 DX JH IP0"   # t / d before i, final e
    assert ph("noite") == "N OP1 Y CH IP0"
    assert ph("dia", "pt-pt").startswith("D") and ph("noite", "pt-pt") == "N OP1 Y T AX0"
    assert ph("limões", "pt-pt").endswith("SH")             # European final s


def test_stress():
    assert ph("falar").split()[-2] == "AP1"                 # -ar: last syllable
    assert ph("amigo") == "AQ0 M IP1 G UP0"                 # -o: penultimate
    assert ph("coração").endswith("APN1 W") and ph("exame").split()[2] == "AP1"


def test_numbers():
    assert number_words_pt(16) == ["dezesseis"] and number_words_pt(16, "pe") == ["dezasseis"]
    assert number_words_pt(21) == ["vinte", "e", "um"]
    assert number_words_pt(1500) == ["mil", "e", "quinhentos"]
    assert number_words_pt(100) == ["cem"] and number_words_pt(101) == ["cento", "e", "um"]
    assert ph("16") == ph("dezesseis")


def test_formants_match_table():
    assert S.PH["IP"]["f"] == (285, 2198, 2952) and S.PH["EP"]["f"] == (357, 2028, 2719)
    assert S.PH["EHP"]["f"] == (518, 1831, 2572) and S.PH["AP"]["f"] == (683, 1329, 2324)
    assert S.PH["AOP"]["f"] == (532, 927, 2335) and S.PH["OP"]["f"] == (372, 804, 2380)
    assert S.PH["UP"]["f"] == (310, 761, 2309)
    assert all(S.PH[k].get("nasal") for k in ("IPN", "EPN", "APN", "OPN", "UPN"))


def test_render_is_clean():
    for lang in ("pt", "pt-pt"):
        y = S.render_speech("atenção, perigo! dezesseis pontos.", 22050, lang=lang)
        assert np.isfinite(y).all() and 0.1 < np.abs(y).max() <= 1.0
