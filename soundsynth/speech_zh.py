"""Mandarin text front-end for the speech synthesizer (lang="zh").

Input is pinyin, with tone numbers (ni3 hao3, ni3hao3, lv4) or tone marks (nǐ hǎo, lǜ); a syllable without a tone is
neutral (tone 5). Hanzi are read from a tiny built-in table (digits, a few dozen common characters, one reading each);
any other hanzi raises a ValueError asking for pinyin.

Each syllable carries its tone as an F0 contour on the five-level scale (1 low .. 5 high): T1 55, T2 35, T3 214
(half third 21 before another syllable), T4 51, neutral = a short level set by the tone before it. Tone sandhi:
3-3 -> 2-3, yi1 -> yi2 before T4 and yi4 before T1-T3 (not inside a number), bu4 -> bu2 before T4.
Initials: b d g unaspirated (short lag), p t k aspirated, j zh = CH, z = TS, q ch c = the same + aspiration (HH),
x = CC, sh = SH, h = X, r = R; the apical vowel after z c s is YI, after zh ch sh r it is ER; e = UH, ü = YY.
"""
from __future__ import annotations

import re
import unicodedata

_MARKS = {"̄": 1, "́": 2, "̌": 3, "̀": 4}
_INITIALS = ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l", "g", "k", "h", "j", "q", "x", "r", "z", "c", "s")
_FINALS = {
    "a": "A", "o": "O", "e": "UH", "ai": "AY", "ei": "EY", "ao": "AW", "ou": "OW", "an": "A N", "en": "AX N",
    "ang": "AA NG", "eng": "UH NG", "ong": "U NG", "er": "ER", "i": "I", "ia": "Y A", "ie": "Y EH", "iao": "Y AW",
    "iu": "Y OW", "iou": "Y OW", "ian": "Y EH N", "in": "I N", "iang": "Y AA NG", "ing": "I NG", "iong": "Y U NG",
    "u": "U", "ua": "W A", "uo": "W O", "uai": "W AY", "ui": "W EY", "uei": "W EY", "uan": "W A N", "un": "W AX N",
    "uen": "W AX N", "uang": "W AA NG", "ueng": "W UH NG", "v": "YY", "ve": "UY EH", "van": "UY EH N", "vn": "YY N",
}
_INIT_PH = {"b": "B", "p": "P", "m": "M", "f": "F", "d": "D", "t": "T", "n": "N", "l": "L", "g": "G", "k": "K",
            "h": "X", "j": "CH", "q": "CH HH", "x": "CC", "zh": "CH", "ch": "CH HH", "sh": "SH", "r": "R", "z": "TS",
            "c": "TS HH", "s": "S"}
# Chao levels (position in the syllable's voiced part 0..1, level 1..5)
TONES = {1: [(0.0, 5), (1.0, 5)], 2: [(0.0, 3), (0.35, 2.7), (1.0, 5)], 3: [(0.0, 2), (0.5, 1), (1.0, 4)],
         4: [(0.0, 5), (0.15, 5), (1.0, 1)]}
HALF_THIRD = [(0.0, 2), (0.6, 1), (1.0, 1)]
NEUTRAL_AFTER = {1: 2, 2: 3, 3: 4, 4: 1, 5: 2, None: 3}
SEMITONES_PER_LEVEL = 2.2   # five levels span about 9 semitones of a speaker's range
DECLINATION_ST = 1.5        # semitones per second the register sinks through a phrase
QUESTION_ST = 4.0           # semitones the register rises toward the end of a question

_HANZI = dict(x.split(":") for x in """零:ling2 一:yi1 二:er4 三:san1 四:si4 五:wu3 六:liu4 七:qi1 八:ba1 九:jiu3 十:shi2
百:bai3 千:qian1 万:wan4 两:liang3 你:ni3 好:hao3 我:wo3 是:shi4 不:bu4 的:de5 了:le5 吗:ma5 呢:ne5 中:zhong1 国:guo2
人:ren2 大:da4 小:xiao3 谢:xie4 再:zai4 见:jian4 他:ta1 她:ta1 们:men5 有:you3 没:mei2 这:zhe4 那:na4 天:tian1 上:shang4
下:xia4 来:lai2 去:qu4 很:hen3 爱:ai4 吃:chi1 水:shui3 火:huo3 山:shan1 日:ri4 月:yue4 年:nian2 开:kai1 始:shi3
走:zou3 快:kuai4 慢:man4 左:zuo3 右:you4 前:qian2 后:hou4 分:fen1 游:you2 戏:xi4 赢:ying2 输:shu1 危:wei1 险:xian3""".split())
_NUM_SYL = {"ling", "yi", "er", "san", "si", "wu", "liu", "qi", "ba", "jiu", "shi"}

TOKEN_RE = re.compile(r"/[^/]*/|\d+|[a-zA-ZüÀ-ɏ̀-ͯ一-鿿][a-zA-Z0-5ü:'À-ɏ̀-ͯ一-鿿]*|[,.;:!?]")
_PUNCT = str.maketrans({"，": ",", "、": ",", "。": ".", "？": "?", "！": "!", "；": ";", "：": ":"})


def prepare(text: str) -> str:
    return text.translate(_PUNCT)


def _syllable(s: str):
    """'zhong' -> (phoneme string, base) or None if not a pinyin syllable."""
    ini = next((i for i in _INITIALS if s.startswith(i)), "")
    fin = s[len(ini):]
    if not ini and fin[:1] in ("y", "w"):          # y / w spellings
        g, fin = fin[0], fin[1:]
        if g == "y":
            fin = ("v" + fin[1:]) if fin.startswith("u") else fin if fin.startswith("i") else "i" + fin
        else:
            fin = fin if fin.startswith("u") else "u" + fin
    if ini in ("j", "q", "x") and fin.startswith("u"):
        fin = "v" + fin[1:]
    if fin == "o" and ini in ("b", "p", "m", "f"):
        fin = "uo"
    if fin not in _FINALS or (not ini and fin == ""):
        return None
    if fin == "i" and ini in ("z", "c", "s"):
        rhyme = "YI"
    elif fin == "i" and ini in ("zh", "ch", "sh", "r"):
        rhyme = "ER"
    else:
        rhyme = _FINALS[fin]
    return ((_INIT_PH[ini] + " " if ini else "") + rhyme), s


def _split(run: str) -> list[str] | None:
    """Toneless run -> syllables, longest first with backtracking (xian = xian, xi'an keeps the apostrophe)."""
    if not run:
        return []
    for k in range(min(6, len(run)), 0, -1):
        if _syllable(run[:k]):
            rest = _split(run[k:])
            if rest is not None:
                return [run[:k]] + rest
    return None


def parse_pinyin(tok: str) -> list[tuple[str, int]]:
    """'ni3hao3' / 'nǐhǎo' / '你好' -> [('ni', 3), ('hao', 3)]; no tone = neutral (5)."""
    tok = "".join(_HANZI.get(c, c) for c in tok)
    bad = re.findall("[一-鿿]", tok)
    if bad:
        raise ValueError(f"lang=zh reads pinyin (ni3 hao3 / nǐ hǎo); hanzi {''.join(bad)!r} is not in the small built-in table")
    s = unicodedata.normalize("NFD", tok.lower()).replace("ü", "v").replace("u:", "v")
    out: list[tuple[str, int]] = []
    for body, digit in re.findall(r"([^0-5']+)([0-5]?)", s):
        plain, marks = "", []
        for ch in body:
            if ch in _MARKS:
                marks.append((len(plain) - 1, _MARKS[ch]))
            elif not unicodedata.combining(ch):
                plain += ch
        parts = _split(plain)
        if parts is None:
            raise ValueError(f"not pinyin: {body!r}")
        i = 0
        for j, p in enumerate(parts):
            t = next((tt for pos, tt in marks if i <= pos < i + len(p)), None)
            if t is None:
                t = int(digit) if digit and digit != "0" and j == len(parts) - 1 else 5
            out.append((p, t))
            i += len(p)
    return out


def sandhi(sylls: list[str], tones: list[int]) -> list[int]:
    """3-3 -> 2-3, yi and bu before other syllables."""
    t = list(tones)
    for i in range(len(t) - 1):
        if t[i] == 3 and t[i + 1] == 3:
            t[i] = 2
    for i in range(len(t) - 1):
        nx = t[i + 1]
        if sylls[i] == "yi" and tones[i] == 1 and sylls[i + 1] not in _NUM_SYL and nx in (1, 2, 3, 4):
            t[i] = 2 if nx == 4 else 4
        elif sylls[i] == "bu" and tones[i] == 4 and nx == 4:
            t[i] = 2
    return t


_ONES = ["ling2", "yi1", "er4", "san1", "si4", "wu3", "liu4", "qi1", "ba1", "jiu3"]


def number_words_zh(n: int) -> list[str]:
    """Mandarin number words in pinyin (tone numbers), one token per unit: 2025 -> liang3 qian1 ling2 er4 shi2 wu3."""
    def below(m: int, lead: bool) -> list[str]:
        out, zero = [], False
        for val, unit in ((1000, "qian1"), (100, "bai3"), (10, "shi2"), (1, "")):
            d, m = divmod(m, val)
            if d == 0:
                zero = bool(out)
                continue
            if zero:
                out.append("ling2")
                zero = False
            if val == 10 and d == 1 and lead and not out:
                out.append("shi2")                      # 10-19: shi, not yi shi
                continue
            word = "liang3" if d == 2 and val >= 1000 else _ONES[d]
            out += [word] + ([unit] if unit else [])
        return out
    if n == 0:
        return ["ling2"]
    out: list[str] = []
    yi, r = divmod(n, 100_000_000)
    wan, r = divmod(r, 10_000)
    if yi:
        out += below(yi, True) + ["yi4"]
    if wan:
        if out and wan < 1000:
            out.append("ling2")
        out += below(wan, not out) + ["wan4"]
    if r:
        if out and r < 1000:
            out.append("ling2")
        out += below(r, not out)
    return out


def word_zh(tok: str, single: bool) -> list[dict]:
    ph, syl, sylls, tones = [], [], [], []
    for j, (s, t) in enumerate(parse_pinyin(tok)):
        p, _ = _syllable(s)
        for q in p.split():
            ph.append((q, 0 if t == 5 else 1))
            syl.append(j)
        sylls.append(s)
        tones.append(t)
    if not ph:
        return []
    return [{"ph": ph, "letter": False, "syl": syl, "sylls": sylls, "tones": tones}]


def connect_zh(words: list[dict], link: bool = True) -> None:
    """Tone sandhi over the phrase, then each syllable's contour (half third unless phrase-final)."""
    real = [w for w in words if w.get("sylls")]
    sylls = [s for w in real for s in w["sylls"]]
    tones = sandhi(sylls, [t for w in real for t in w["tones"]])
    i, prev = 0, None
    for w in real:
        w["contours"] = []
        for _ in w["sylls"]:
            t = tones[i]
            if t == 5:
                lv = NEUTRAL_AFTER[prev]
                c = [(0.0, lv), (1.0, lv - 0.3)]
            elif t == 3 and i < len(tones) - 1:
                c = HALF_THIRD
            else:
                c = TONES[t]
            w["contours"].append(c)
            prev, i = t, i + 1
        w["tones"] = tones[i - len(w["sylls"]):i]


def contour_pitch(segs, phrases, vs, intonation, emphasis):
    """F0 breakpoints from per-syllable level contours (words carrying 'syl' / 'contours'), on a declining register.
    Words without contours (raw phonemes) are bridged by interpolation; with none at all, the stress-based melody."""
    from . import speech as S
    base = vs["pitch"]
    if intonation == "flat" or vs.get("flat"):
        return [(0.0, base), (segs[-1]["e"] + 1.0, base)]
    spans: dict = {}
    count: dict = {}
    for sg in segs:
        if sg["ph"] == "_":
            continue
        key = sg["word"]
        k = count.get(key, 0)
        count[key] = k + 1
        w = phrases[key[0]]["words"][key[1]]
        if "contours" not in w:
            continue
        j = w["syl"][k]
        if j < 0 or S.PH[sg["ph"]]["k"] not in S.SONORANT | {S.NAS}:
            continue
        sp = spans.setdefault(key + (j,), [sg["s"] + sg.get("head", 0.0), sg["e"], w["contours"][j], key[0]])
        sp[1] = sg["e"]
    if not spans:
        return S._pitch_points(segs, phrases, vs, intonation, emphasis)
    pts = []
    for pi, phr in enumerate(phrases):
        sp = [v for v in spans.values() if v[3] == pi]
        if not sp:
            continue
        ps, pe = sp[0][0], sp[-1][1]
        mode = intonation if intonation != "auto" else {"?": "question", "!": "exclaim"}.get(phr["punct"], "statement")
        rng = SEMITONES_PER_LEVEL * emphasis * (1.3 if mode == "exclaim" else 1.0)
        for s, e, cont, _ in sp:
            for pos, lvl in cont:
                t = s + pos * (e - s)
                x = (t - ps) / max(pe - ps, 1e-3)
                semi = (lvl - 3) * rng - DECLINATION_ST * (t - ps) + (QUESTION_ST * x * x if mode == "question" else 0.0)
                pts.append((t, base * 2.0 ** (semi / 12.0)))
    return pts


HOOKS = {"tokens": TOKEN_RE, "prepare": prepare, "pitch": contour_pitch}
