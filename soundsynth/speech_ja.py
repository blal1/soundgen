"""Japanese text front-end for the speech synthesizer (lang="ja").

Input: hiragana, katakana or Hepburn romaji (macrons ā ī ū ē ō or doubled vowels for long vowels, n' before a vowel
for the moraic n, an acute on a vowel marks the accented mora: "káta"). Kanji are not read (ValueError).

Mora timing: every mora is its own nucleus at the same weight: long vowels are two vowels, the moraic n is a doubled
nasal (M before p b m, NG before k g, N elsewhere) and a geminate is the consonant twice. Vowels A I UU (unrounded u)
E O; shi chi tsu fu hi = SH I, CH I, TS UU, F UU, CC I; r = tap; ni = NY I.
Devoicing: i / u between voiceless consonants or after one at the end of a word become voiceless: after a stop or an
affricate the vowel is aspiration (HH), after a fricative the fricative lasts the mora (S S).
Pitch accent (Tokyo): a dictionary of accent positions, an acute mark, katakana loanwords on the third mora from the
end, everything else flat (heiban): first mora low, the rest high, the accented mora high and everything after it low;
particles continue the word before them.
"""
from __future__ import annotations

import re
import unicodedata

from .speech_zh import contour_pitch

PH_EXTRA = {"UU": dict(k="vowel", f=(350, 1350, 2350), dur=(125, 55))}   # unrounded ɯ

_KANA = """あa いi うu えe おo かka きki くku けke こko さsa しshi すsu せse そso たta ちchi つtsu てte とto なna にni ぬnu
ねne のno はha ひhi ふfu へhe ほho まma みmi むmu めme もmo やya ゆyu よyo らra りri るru れre ろro わwa をo んn'
がga ぎgi ぐgu げge ごgo ざza じji ずzu ぜze ぞzo だda ぢji づzu でde どdo ばba びbi ぶbu べbe ぼbo ぱpa ぴpi ぷpu ぺpe ぽpo
ゔvu ぁa ぃi ぅu ぇe ぉo ゃya ゅyu ょyo"""
KANA = {x[0]: x[1:] for x in _KANA.split()}
_SMALL_Y = set("ゃゅょ")
_SMALL_V = set("ぁぃぅぇぉ")
H_LEVEL, L_LEVEL = 4.0, 2.5   # Chao-style levels for the shared contour melody: about 3 semitones between H and L

# romaji (long vowels doubled, ou -> oo) -> accented mora (0 = heiban)
ACCENT = dict(x.split(":") for x in """konnichiwa:0 arigatoo:2 sayoonara:4 ohayoo:0 hai:1 iie:2 sumimasen:4 nihon:2
nippon:3 tookyoo:0 kyooto:1 oosaka:0 sakura:0 ame:1 kaze:0 yama:2 watashi:0 anata:2 inochi:1 kokoro:2 sensei:3
gakusei:0 desu:1 masu:1 ichi:2 ni:1 san:0 yon:1 go:1 roku:2 nana:1 hachi:2 kyuu:1 juu:1 hyaku:2 sen:1 man:1 zero:1
rei:1 hajime:0 owari:0 kiken:0 hidari:0 migi:0 ue:0 shita:0 hayaku:1 yukkuri:3 tekii:0 tsugi:2 kachi:2 make:0""".split())
KANA_WORDS = {"こんにちは": "konnichiwa", "こんばんは": "konbanwa"}   # は read wa
PARTICLES = set("wa ga o ni de to mo no e ka ne yo he".split())

_ONSETS = ("ky", "gy", "sh", "ch", "ts", "ny", "hy", "by", "py", "my", "ry", "j", "f", "k", "g", "s", "z", "t", "d",
           "n", "h", "b", "p", "m", "y", "r", "w", "v")
_CONS = {"k": "K", "g": "G", "s": "S", "sh": "SH", "z": "Z", "j": "JH", "t": "T", "ch": "CH", "ts": "TS", "d": "D",
         "n": "N", "h": "HH", "f": "F", "b": "B", "p": "P", "m": "M", "y": "Y", "r": "DX", "w": "W", "v": "B",
         "ky": "K Y", "gy": "G Y", "ny": "NY", "hy": "CC", "by": "B Y", "py": "P Y", "my": "M Y", "ry": "DX Y"}
_VOW = {"a": "A", "i": "I", "u": "UU", "e": "E", "o": "O"}
_VOICELESS = {"K", "S", "SH", "T", "CH", "TS", "HH", "F", "P", "CC"}
_FRIC = {"S", "SH", "F", "HH", "CC"}

TOKEN_RE = re.compile(r"/[^/]*/|\d+|[A-Za-zÀ-ɏ̀-ͯ'ぁ-ヿ一-鿿]+|[,.;:!?]")
_PUNCT = str.maketrans({"、": ",", "。": ".", "？": "?", "！": "!", "，": ",", "「": " ", "」": " ", "・": " "})


def prepare(text: str) -> str:
    return text.translate(_PUNCT)


def kana_to_romaji(s: str) -> str:
    """Hiragana / katakana -> romaji: small ya yu yo and small vowels merge, っ doubles, ー repeats, ん = n'."""
    s = "".join(chr(ord(c) - 0x60) if "ァ" <= c <= "ヶ" else c for c in s)
    out: list[str] = []
    gem = False
    for c in s:
        if c == "っ":
            gem = True
            continue
        if c == "ー":
            if out:
                out.append(out[-1][-1])
            continue
        r = KANA.get(c)
        if r is None:
            raise ValueError(f"lang=ja reads kana or romaji; {c!r} is not kana (kanji are not read)")
        if out and c in _SMALL_Y and out[-1].endswith("i"):
            stem = out[-1][:-1]
            out[-1] = stem + (r[1:] if stem in ("sh", "ch", "j") else r)
            continue
        if out and c in _SMALL_V and out[-1][-1] in "aiueo" and len(out[-1]) > 1:
            out[-1] = out[-1][:-1] + r
            continue
        if out and c in _SMALL_V and out[-1] == "u":
            out[-1] = "w" + r
            continue
        if gem:
            r = ("t" if r.startswith("ch") else r[0]) + r
            gem = False
        out.append(r)
    return "".join(out)


def _morae(w: str) -> tuple[list[tuple[str, str]], int | None]:
    """romaji -> [(onset, vowel | 'N' moraic n | 'Q' geminate)], accented mora (1-based) from an acute mark."""
    w = unicodedata.normalize("NFD", w.lower())
    acc_pos = None
    plain = ""
    for ch in w:
        if ch == "́":
            acc_pos = len(plain)
        elif ch in ("̄", "̂"):
            plain += plain[-1:]                       # ō ô -> oo
        elif not unicodedata.combining(ch):
            plain += ch
    plain = re.sub("c(?!h)", "k", plain.replace("ou", "oo")).replace("l", "r").replace("q", "k").replace("x", "ks")
    morae: list[tuple[str, str]] = []
    acc = None
    i, n = 0, len(plain)
    while i < n:
        if acc_pos is not None and acc is None and i >= acc_pos:
            acc = len(morae)
        c = plain[i]
        if c == "'":
            i += 1
            continue
        if c in _VOW:
            morae.append(("", c))
            i += 1
            continue
        if c == "n" and (i + 1 >= n or plain[i + 1] not in "aiueoy" or plain[i + 1] == "'"):
            morae.append(("", "N"))
            i += 1
            continue
        if i + 1 < n and (plain[i + 1] == c or plain[i:i + 3] == "tch") and c != "n":
            morae.append(("", "Q"))
            i += 1
            continue
        on = next((o for o in _ONSETS if plain.startswith(o, i) and i + len(o) < n and plain[i + len(o)] in _VOW), None)
        if on is None:
            i += 1                                   # stray letter
            continue
        morae.append((on, plain[i + len(on)]))
        i += len(on) + 1
    if acc_pos is not None and acc is None:
        acc = len(morae)
    return morae, acc


def _special(m: tuple[str, str], prev: tuple[str, str] | None) -> bool:
    return m[1] in ("N", "Q") or (prev is not None and m[0] == "" and m[1] == prev[1])


def accent_of(romaji: str, morae, mark: int | None, loan: bool) -> int:
    if mark is not None:
        return mark
    key = romaji.replace("'", "")
    if key in ACCENT:
        return int(ACCENT[key])
    if loan:                                   # loanwords: the third mora from the end (back off a special mora)
        a = max(1, len(morae) - 2)
        while a > 1 and _special(morae[a - 1], morae[a - 2]):
            a -= 1
        return a
    return 0


def _onset_ph(on: str, v: str, first: bool) -> list[str]:
    if not on:
        return []
    c = {("n", "i"): "NY", ("h", "i"): "CC", ("h", "u"): "F"}.get((on, v), "DZ" if on == "z" and first else _CONS[on])
    return c.split()


def g2p_ja(tok: str) -> tuple[list[tuple[str, int]], list[int], int, int]:
    """-> (phonemes, mora index per phoneme (-1 = carries no pitch), accented mora (0 = heiban), number of morae)."""
    if re.search("[一-鿿]", tok):
        raise ValueError(f"lang=ja reads kana or romaji; kanji in {tok!r} are not read")
    kana = bool(re.search("[ぁ-ヿ]", tok))
    rom = KANA_WORDS.get(tok) or (kana_to_romaji(tok) if kana else tok)
    morae, mark = _morae(rom)
    key = re.sub(r"[^a-z']", "", unicodedata.normalize("NFD", rom.lower())).replace("ou", "oo")
    acc = accent_of(key, morae, mark, kana and bool(re.search("[ァ-ヺ]", tok)))
    nm = len(morae)
    ph: list[tuple[str, int]] = []
    syl: list[int] = []
    prev_dev = False
    for j, (on, v) in enumerate(morae):
        nxt = morae[j + 1] if j + 1 < nm else None
        if v == "Q":                                   # geminate: the next onset's closure / friction, doubled
            c = (_onset_ph(nxt[0], nxt[1], False) or ["T"])[0] if nxt else "T"
            ph.append((c, 0)); syl.append(-1)
            continue
        if v == "N":
            nx = nxt[0][:1] if nxt else ""
            nas = "M" if nx in ("p", "b", "m") else "NG" if nx in ("k", "g") else "N"
            ph += [(nas, 0), (nas, 0)]; syl += [j, j]
            prev_dev = False
            continue
        cons = _onset_ph(on, v, j == 0)
        ph += [(c, 0) for c in cons]; syl += [j] * len(cons)
        if nxt is None:
            nxt_voiceless = True
        elif nxt[1] == "Q":
            nxt_voiceless = j + 2 < nm and (_onset_ph(*morae[j + 2], False) or ["A"])[0] in _VOICELESS
        else:
            nxt_voiceless = (_onset_ph(nxt[0], nxt[1], False) or ["A"])[0] in _VOICELESS
        if v in "iu" and cons and cons[-1] in _VOICELESS and nxt_voiceless and not prev_dev and j + 1 != acc:
            ph.append((cons[-1] if cons[-1] in _FRIC else "HH", 0)); syl.append(-1)   # devoiced high vowel
            prev_dev = True
            continue
        prev_dev = False
        ph.append((_VOW[v], 1)); syl.append(j)
    return ph, syl, acc, nm


def levels_for(acc: int, nm: int) -> list[str]:
    """Tokyo melody: heiban L H H ..; accent on mora a: H on 1..a (the first low unless a = 1), L after."""
    if acc == 0:
        return (["L"] + ["H"] * (nm - 1)) if nm > 1 else ["L"]
    return ["H" if (j < acc and (j > 0 or acc == 1)) else "L" for j in range(nm)]


def word_ja(tok: str, single: bool) -> list[dict]:
    rom = {"は": "wa", "へ": "e", "を": "o"}.get(tok) if not single else None
    ph, syl, acc, nm = g2p_ja(rom or tok)
    if not ph:
        return []
    w = {"ph": ph, "letter": False, "syl": syl, "acc": acc, "levels": levels_for(acc, nm)}
    if (rom or tok.lower()) in PARTICLES and not single:
        w["func"] = True
    return [w]


def connect_ja(words: list[dict], link: bool = True) -> None:
    """Particles continue the word before them (high after a flat word, low after an accented one); each accented
    word lowers the register of the words after it (downstep)."""
    prev = None
    for w in words:
        if "levels" not in w:
            continue
        if w.get("func") and prev is not None:
            w["levels"] = ["H" if prev["acc"] == 0 and len(prev["levels"]) > 1 else "L"] * len(w["levels"])
        else:
            prev = w
    step = 0.0
    for w in words:
        if "levels" not in w:
            continue
        w["contours"] = [[(0.0, (H_LEVEL if lv == "H" else L_LEVEL) - step), (1.0, (H_LEVEL if lv == "H" else L_LEVEL) - step)]
                         for lv in w["levels"]]
        if not w.get("func") and w["acc"]:
            step += 0.5


def number_words_ja(n: int) -> list[str]:
    """Japanese number words in romaji, one token per power of ten group: 2025 -> nisen nijuugo."""
    d = ["", "ichi", "ni", "san", "yon", "go", "roku", "nana", "hachi", "kyuu"]
    hyaku = ["", "hyaku", "nihyaku", "sanbyaku", "yonhyaku", "gohyaku", "roppyaku", "nanahyaku", "happyaku", "kyuuhyaku"]
    sen = ["", "sen", "nisen", "sanzen", "yonsen", "gosen", "rokusen", "nanasen", "hassen", "kyuusen"]

    def below(m: int) -> list[str]:
        th, r = divmod(m, 1000)
        h, r = divmod(r, 100)
        t, u = divmod(r, 10)
        out = [x for x in (sen[th], hyaku[h]) if x]
        tail = ("" if t == 0 else ("" if t == 1 else d[t]) + "juu") + d[u]
        return out + ([tail] if tail else [])
    if n == 0:
        return ["zero"]
    out: list[str] = []
    oku, r = divmod(n, 100_000_000)
    man, r = divmod(r, 10_000)
    if oku:
        out += below(oku)[:-1] + [below(oku)[-1] + "oku"]
    if man:
        b = below(man)
        out += b[:-1] + [b[-1] + "man"]
    if r:
        out += below(r)
    return out


HOOKS = {"tokens": TOKEN_RE, "prepare": prepare, "pitch": contour_pitch}
