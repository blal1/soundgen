"""German speech front-end (lang="de"): rules, stress, numbers, new phonemes, clean render."""
import numpy as np

from soundsynth import speech as S
from soundsynth.speech_de import number_words_de


def ph(text):
    return S.to_phonemes(text, "de")


def test_rules():
    assert ph("Tag") == "T AA1 K"                           # final devoicing, long a
    assert ph("Hund") == "HH UH1 N T"                       # short u before two consonants, final d -> T
    assert ph("ich") == "I1 CC" and ph("Buch") == "B U1 X"  # ich-Laut / ach-Laut
    assert ph("Nacht") == "N A1 X T"
    assert ph("Schule") == "SH U1 L AX0"
    assert ph("spielen").startswith("SH P I1")              # initial sp -> SH P
    assert ph("Stadt").startswith("SH T")
    assert ph("Lehrer") == "L E1 RH AQ0"                    # -er -> AQ, silent h
    assert ph("Zeitung") == "TS AY1 T UH0 NG"               # z = TS, ei = AY, -ung
    assert ph("Bücher") == "B YY1 CC AQ0" and ph("Wörter") == "V OE1 AQ0 T AQ0"
    assert ph("Käse").startswith("K EH1 Z")                 # ä, s between vowels = Z
    assert ph("Deutschland").startswith("D OY1 CH")         # eu = OY, tsch = CH


def test_stress_and_prefix():
    assert ph("Gefahr") == "G AX0 F AA1 AQ0"                # unstressed ge-
    assert ph("Verstehen").startswith("F AQ0 SH T E1")
    assert ph("Nation") == "N A0 T S Y O1 N"                # -tion stressed
    assert ph("Musik").endswith("I1 K")


def test_numbers():
    assert number_words_de(21) == ["einundzwanzig"]
    assert number_words_de(16) == ["sechzehn"] and number_words_de(30) == ["dreißig"]
    assert number_words_de(1234) == ["eintausend", "zweihundertvierunddreißig"]
    assert number_words_de(0) == ["null"]
    assert ph("21") == ph("einundzwanzig")
    assert "A1" in ph("einundzwanzig").split()              # stress on zwan-


def test_phonemes_match_table():
    assert S.PH["YH"]["f"] == (340, 1650, 2350)
    assert S.PH["CC"]["k"] == S.FRIC and "CC" in S.FRIC_SPEC and "TS" in S.FRIC_SPEC
    assert S.PH["AQ"]["k"] == S.VOW


def test_render_is_clean():
    y = S.render_speech("Achtung, Gefahr! Einundzwanzig Punkte.", 22050, lang="de")
    assert np.isfinite(y).all() and 0.1 < np.abs(y).max() <= 1.0


def test_double_consonant_shortens_the_vowel():
    from soundsynth.speech_de import g2p_de
    got = {w: " ".join(p for p, _ in g2p_de(w)) for w in ("Götter", "Butter", "Löffel", "Sonne", "Zimmer", "Vater", "Höhle")}
    assert got == {"Götter": "G OE T AQ", "Butter": "B UH T AQ", "Löffel": "L OE F AX L", "Sonne": "Z AO N AX",
                   "Zimmer": "TS IH M AQ", "Vater": "F AA T AQ", "Höhle": "HH EU L AX"}, got


def test_unstressed_er_before_a_consonant_is_one_vowel():
    got = {w: ph(w).replace("0", "").replace("1", "") for w in ("Götterfunken", "Fensterbank", "Eltern", "Kinderwagen", "Lehrerin")}
    assert got == {"Götterfunken": "G OE T AQ F UH NG K AX N", "Fensterbank": "F EH N S T AQ B A NG K", "Eltern": "EH L T AQ N",
                   "Kinderwagen": "K IH N D AQ V A G AX N", "Lehrerin": "L E RH AX RH IH N"}
