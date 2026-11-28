"""Arabic text front-end for the speech synthesizer (lang="ar"), Modern Standard Arabic read word by word.

Input, either:
  * romanised, ALA-LC style: b t th j ḥ kh d dh r z s sh ṣ ḍ ṭ ẓ ʿ gh f q k l m n h w y ʾ, vowels a i u, long ā ī ū
    (or aa ii uu). ASCII alternatives: capital S D T Z H for ṣ ḍ ṭ ẓ ḥ (so write everything else in lower case),
    ` for ʿ and ' for ʾ. e / o are read a / u;
  * Arabic script WITH its vowel marks (harakat, shadda, sukun, tanwin; long vowels from alif / waw / ya after the
    matching short vowel). A word written without any vowel mark raises a ValueError: there is no lexicon to guess
    its vowels.
Rules: stress on a final superheavy syllable (CVVC, CVCC), else on a heavy penult (CVV, CVC), else the antepenult;
geminates are the consonant twice (rr = trill); the article al- assimilates to a following sun letter (ash-shams);
emphasis: a vowel after an emphatic (ṣ ḍ ṭ ẓ) or before one later in the word, or next to q ḥ ʿ kh gh, is the
pharyngealised variant (F1 up, F2 down). ʾ inside a word is a short glottal break; ʿ is a voiced pharyngeal
approximant (AIN), ḥ a pharyngeal aspirate (HQ), q a uvular stop (Q).
"""
from __future__ import annotations

import re
import unicodedata

# short / long vowels, plain and pharyngealised (emphatic) variants: F1 a little up, F2 down
_V = {"a": ((640, 1550, 2550), (700, 1150, 2500), (105, 50)), "i": ((340, 2100, 2750), (400, 1750, 2600), (95, 45)),
      "u": ((360, 950, 2350), (420, 800, 2350), (95, 45)), "ā": ((700, 1650, 2550), (740, 1150, 2500), (210, 140)),
      "ī": ((300, 2250, 2900), (360, 1850, 2650), (200, 130)), "ū": ((330, 850, 2300), (390, 750, 2300), (200, 130))}
_VNAME = {"a": "AR", "i": "IR", "u": "UR", "ā": "AAR", "ī": "IIR", "ū": "UUR"}
PH_EXTRA: dict[str, dict] = {}
for _k, (_f, _fe, _d) in _V.items():
    PH_EXTRA[_VNAME[_k]] = dict(k="vowel", f=_f, dur=_d)
    PH_EXTRA[_VNAME[_k] + "Q"] = dict(k="vowel", f=_fe, dur=_d)
PH_EXTRA.update({
    "AIN": dict(k="glide", f=(700, 1250, 2450), b=(120, 150, 250), dur=(75, 50), av=0.55),   # ʿ
    "HQ": dict(k="aspirate", v=False, place="glot", dur=(110, 60)),                            # ḥ
    "Q": dict(k="stop", v=False, place="vel", dur=(95, 65)),                                   # q
    "TQ": dict(k="stop", v=False, place="alv", dur=(75, 50), emph=True),                      # ṭ (shorter VOT than t)
    "DQ": dict(k="stop", v=True, place="alv", dur=(75, 50), emph=True),                       # ḍ
})

VOWELS = set(_V)
_CONS = {"b": "B", "t": "T", "th": "TH", "j": "JH", "ḥ": "HQ", "kh": "X", "d": "D", "dh": "DH", "r": "DX", "z": "Z",
         "s": "S", "sh": "SH", "ṣ": "S", "ḍ": "DQ", "ṭ": "TQ", "ẓ": "DH", "ʿ": "AIN", "gh": "RH", "f": "F", "q": "Q",
         "k": "K", "l": "L", "m": "M", "n": "N", "h": "HH", "w": "W", "y": "Y", "ʾ": ""}
EMPHATIC = {"ṣ", "ḍ", "ṭ", "ẓ"}
BACKING = {"q", "ḥ", "ʿ", "kh", "gh"}
SUN = {"t", "th", "d", "dh", "r", "z", "s", "sh", "ṣ", "ḍ", "ṭ", "ẓ", "l", "n"}
CLITICS = {"al", "wa", "fa", "bi", "li"}
HAMZA_BREAK = 0.035   # s of silence for a glottal stop inside a word

_ASCII = str.maketrans({"S": "ṣ", "D": "ḍ", "T": "ṭ", "Z": "ẓ", "H": "ḥ", "`": "ʿ", "ʻ": "ʿ", "'": "ʾ", "ʼ": "ʾ",
                        "ē": "ī", "ō": "ū", "e": "a", "o": "u"})

# Arabic script
_LET = {"ب": "b", "ت": "t", "ث": "th", "ج": "j", "ح": "ḥ", "خ": "kh", "د": "d", "ذ": "dh", "ر": "r", "ز": "z", "س": "s",
        "ش": "sh", "ص": "ṣ", "ض": "ḍ", "ط": "ṭ", "ظ": "ẓ", "ع": "ʿ", "غ": "gh", "ف": "f", "ق": "q", "ك": "k", "ل": "l",
        "م": "m", "ن": "n", "ه": "h", "ء": "ʾ", "أ": "ʾ", "إ": "ʾ", "ؤ": "ʾ", "ئ": "ʾ"}
_HARAKA = {"َ": ["a"], "ِ": ["i"], "ُ": ["u"], "ً": ["a", "n"], "ٍ": ["i", "n"],
           "ٌ": ["u", "n"], "ْ": [], "ٰ": ["ā"]}
_SHADDA = "ّ"
_LONG = {"a": "ā", "i": "ī", "u": "ū"}

TOKEN_RE = re.compile(r"/[^/]*/|\d+|[A-Za-zÀ-ɏḀ-ỿ̀-ͯʿʾʻʼ`'ء-ْٰـ]+|[,.;:!?]")
_PUNCT = str.maketrans({"،": ",", "؟": "?", "؛": ";", "٫": "."})


def prepare(text: str) -> str:
    return text.translate(_PUNCT)


def units_latin(w: str) -> list[str]:
    s = unicodedata.normalize("NFC", w).translate(_ASCII).lower()
    s = s.replace("aa", "ā").replace("ii", "ī").replace("uu", "ū")
    out, i = [], 0
    while i < len(s):
        two = s[i:i + 2]
        if two in _CONS and len(two) == 2:
            out.append(two); i += 2
        elif s[i] in _CONS or s[i] in VOWELS:
            out.append(s[i]); i += 1
        else:
            i += 1
    return out


def units_arabic(w: str) -> list[str]:
    """Vocalised Arabic script -> units (consonants, a i u ā ī ū)."""
    if not any(c in _HARAKA or c == _SHADDA for c in w) and sum(c in _LET or c in "اويىة" for c in w) >= 2:
        raise ValueError(f"lang=ar: {w!r} has no vowel marks (harakat); write it vocalised or romanised")
    out: list[str] = []
    n = len(w)
    for i, c in enumerate(w):
        nx = w[i + 1] if i + 1 < n else ""
        if c in _HARAKA:
            out += _HARAKA[c]
        elif c == _SHADDA:
            j = max((k for k, u in enumerate(out) if u not in VOWELS), default=None)
            if j is not None:
                out.insert(j + 1, out[j])
        elif c == "آ":
            out += ["ʾ", "ā"]
        elif c == "ا":
            if not out:
                out += ["a"] if nx == "ل" else ["ʾ"]
            elif out[-1] == "a":
                out[-1] = "ā"
            elif out[-1] == "n" and len(out) > 1 and out[-2] == "a":
                pass                                    # tanwin -an written with alif
            elif out[-1] not in VOWELS:
                out.append("ā")
        elif c in "وي":
            v = "u" if c == "و" else "i"
            if out and out[-1] == v and nx not in _HARAKA and nx != _SHADDA:
                out[-1] = _LONG[v]
            else:
                out.append("w" if c == "و" else "y")
        elif c == "ى":
            if out and out[-1] == "a":
                out[-1] = "ā"
            else:
                out.append("ā")
        elif c == "ة":
            if nx in _HARAKA:
                out.append("t")
        elif c in _LET:
            out.append(_LET[c])
    if len(out) > 3 and out[0] == "a" and out[1] == "l" and out[2] in SUN and out[2] != "l":   # sun letters
        out = [out[0]] + out[2:] if out[3] == out[2] else [out[0], out[2]] + out[2:]
    return out


def _syllables(u: list[str]) -> list[tuple[int, int, int]]:
    """-> [(vowel index, long, codas)]."""
    vi = [i for i, x in enumerate(u) if x in VOWELS]
    out = []
    for k, i in enumerate(vi):
        nxt = vi[k + 1] if k + 1 < len(vi) else len(u)
        codas = max(0, (nxt - i - 1) - (1 if k + 1 < len(vi) else 0))
        out.append((i, u[i] in "āīū", codas))
    return out


def stressed_vowel(u: list[str]) -> int:
    """Unit index of the stressed vowel (-1 if none)."""
    syl = _syllables(u)
    if not syl:
        return -1
    if len(syl) == 1:
        return syl[0][0]
    _, lg, cd = syl[-1]
    if (lg and cd >= 1) or cd >= 2:
        return syl[-1][0]
    _, lg, cd = syl[-2]
    if lg or cd >= 1 or len(syl) == 2:
        return syl[-2][0]
    return syl[-3][0]


def _emphatic(u: list[str], i: int) -> bool:
    prv = u[i - 1] if i > 0 else ""
    nxt = u[i + 1] if i + 1 < len(u) else ""
    return prv in EMPHATIC or any(x in EMPHATIC for x in u[i + 1:]) or prv in BACKING or nxt in BACKING


def units_to_phonemes(u: list[str], stress: bool = True) -> list[list[tuple[str, int]]]:
    """-> phoneme runs separated by glottal breaks (one run when the word has no inner ʾ)."""
    si = stressed_vowel(u) if stress else -1
    runs: list[list[tuple[str, int]]] = [[]]
    i = 0
    while i < len(u):
        x = u[i]
        if x in VOWELS:
            runs[-1].append((_VNAME[x] + ("Q" if _emphatic(u, i) else ""), 1 if i == si else 0))
        elif x == "ʾ":
            if runs[-1]:
                runs.append([])
        elif x == "r" and i + 1 < len(u) and u[i + 1] == "r":
            runs[-1].append(("RR", 0))
            i += 1
        else:
            p = _CONS[x]
            if x == "r" and (i == 0 or i == len(u) - 1 or u[i - 1] not in VOWELS):
                p = "RR"
            runs[-1].append((p, 0))
        i += 1
    return [r for r in runs if r]


def to_units(tok: str) -> list[str]:
    return units_arabic(tok) if re.search("[ء-ي]", tok) else units_latin(tok)


def word_ar(tok: str, single: bool) -> list[dict]:
    u = to_units(tok)
    clitic = "".join(u) in CLITICS and not single
    runs = units_to_phonemes(u, stress=not clitic)
    out: list[dict] = []
    for k, r in enumerate(runs):
        if k:
            out.append({"pause": HAMZA_BREAK})
        out.append({"ph": r, "letter": False, "units": u, "func": clitic, "glot": k > 0})
    return out


def connect_ar(words: list[dict], link: bool = True) -> None:
    """al + sun letter: the l becomes the next word's first consonant, doubled (al shams -> ash shams)."""
    real = [w for w in words if w.get("ph")]
    for w1, w2 in zip(real, real[1:]):
        if w1.get("units") in (["a", "l"], ["ʾ", "a", "l"]) and w2.get("units") and w2["units"][0] in SUN \
                and w2["units"][0] != "l":
            w1["ph"] = w1["ph"][:-1] + [w2["ph"][0]]


_ONES = "ṣifr wāḥid ithnān thalātha arbaʿa khamsa sitta sabʿa thamāniya tisʿa ʿashara".split()
_TEENS = ["", "aḥada ʿashar", "ithnā ʿashar"] + [x + "ta ʿashar" for x in _ONES[3:10]]
_TENS = ["", "", "ʿishrūn", "thalāthūn", "arbaʿūn", "khamsūn", "sittūn", "sabʿūn", "thamānūn", "tisʿūn"]
_HUND = ["", "miʾa", "miʾatān", "thalāthumiʾa", "arbaʿumiʾa", "khamsumiʾa", "sittumiʾa", "sabʿumiʾa", "thamānimiʾa", "tisʿumiʾa"]


def number_words_ar(n: int) -> list[str]:
    """Cardinals in romanised MSA (masculine, pausal), joined with wa: 25 -> khamsa wa ʿishrūn."""
    def below(m: int) -> list[str]:
        h, r = divmod(m, 100)
        parts = [_HUND[h]] if h else []
        if r:
            if r <= 10:
                parts.append(_ONES[r])
            elif r < 20:
                parts.append(_TEENS[r - 10])
            else:
                t, un = divmod(r, 10)
                parts.append((_ONES[un] + " wa " if un else "") + _TENS[t])
        return " wa ".join(parts).split()

    def big(k: int, one: str, two: str, plural: str) -> list[str]:
        if k == 1:
            return [one]
        if k == 2:
            return [two]
        if k <= 10:
            return [_ONES[k] + "t", plural]
        return below(k) + [one]
    if n == 0:
        return [_ONES[0]]
    out: list[str] = []
    mil, r = divmod(n, 1_000_000)
    k, r = divmod(r, 1000)
    for grp, words in ((mil, ("milyūn", "milyūnān", "malāyīn")), (k, ("alf", "alfān", "ālāf"))):
        if grp:
            out += (["wa"] if out else []) + big(grp, *words)
    if r:
        out += (["wa"] if out else []) + below(r)
    return out


HOOKS = {"tokens": TOKEN_RE, "prepare": prepare}
