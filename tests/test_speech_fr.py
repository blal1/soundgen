"""French speech front-end (lang="fr"): spelling rules, exceptions, numbers, elision, liaison, h aspire, and a clean render."""
import numpy as np

from soundsynth import speech as S
from soundsynth.speech_fr import DICT_FR, is_h_aspire, number_words_fr


def ph(text):
    return S.to_phonemes(text, "fr")


def test_rules_and_exceptions():
    assert ph("bonjour") == "B ON0 ZH U1 RH"
    assert ph("grenouille") == "G RH AX0 N U1 Y"
    assert ph("château") == "SH A0 T O1"
    assert ph("question") == "K EH0 S T Y ON1"
    assert ph("femme") == "F A1 M"                       # exception dictionary
    assert ph("ils mangent").endswith("M AN1 ZH")         # silent verb -ent
    assert ph("enfants") == "AN0 F AN1"                   # silent t before plural s


def test_numbers():
    assert number_words_fr(71) == ["soixante", "et", "onze"]
    assert number_words_fr(80) == ["quatre", "vingts"]
    assert number_words_fr(97) == ["quatre", "vingt", "dix", "sept"]
    assert number_words_fr(1980) == ["mille", "neuf", "cent", "quatre", "vingts"]
    assert number_words_fr(200) == ["deux", "cents"]


def test_elision_and_liaison():
    assert ph("les amis") == "L E0 | Z A0 M I1"
    assert ph("on a") == "ON0 | N A1"
    assert ph("c'est un") == "S EH1 | T IN1"
    assert ph("les amis, arrivent").count("Z") == 1     # no liaison across a pause


def test_h_aspire_liaison():
    assert ph("les héros") == "L E0 | E0 RH O1"            # no liaison before an aspirated h
    assert ph("les hamacs") == "L E0 | A0 M A1 K"
    assert ph("les hommes") == "L E0 | Z AO1 M"            # mute h: liaison
    assert ph("les héroïnes").startswith("L E0 | Z E0 RH")  # héroïne keeps it
    assert ph("la honte") == "L A0 | ON1 T"
    assert ph("les onze") == "L E0 | ON1 Z" and ph("les huit") == "L E0 | UY I1 T"
    assert ph("dix huit").endswith("Z UY I1 T")             # dix-huit links
    assert is_h_aspire("hérissons") and is_h_aspire("hautes") and not is_h_aspire("homme") and not is_h_aspire("huile")


def test_other_liaison_rules():
    assert ph("et un ami") == "E0 | IN0 | N A0 M I1"       # nothing after "et", un-ami links
    assert ph("neuf ans") == "N OE1 V | AN1"
    assert ph("bon ami") == "B AO1 | N A0 M I1"
    assert ph("petit ami").count("T") == 2 and "T" not in ph("il est petit à").split("|")[-1]


def test_new_exceptions_and_rules():
    assert ph("fréquemment").endswith("A0 M AN1")
    assert ph("chorus").startswith("K O")
    assert ph("tabac") == "T A0 B A1"
    assert ph("patience") == "P A0 S Y AN1 S" and ph("retient") == "RH AX0 T Y IN1"
    assert len(DICT_FR) > 550


def test_front_rounded_vowels_measured():
    assert S.PH["YY"]["f"] == (300, 1800, 2425)
    assert S.PH["EU"]["f"] == (400, 1450, 2405)
    assert S.PH["OE"]["f"] == (500, 1450, 2440)
    assert S.PH["AN"]["f"] == (650, 1050, 2550) and S.PH["ON"]["nasal"] and S.PH["IN"]["f"] == (580, 1550, 2500)


def test_render_is_clean():
    y = S.render_speech("attention, ennemi en approche !", 22050, lang="fr")
    assert np.isfinite(y).all() and 0.1 < np.abs(y).max() <= 1.0
