"""Russian text front-end for the speech synthesizer (lang="ru").

Input: Cyrillic. Stress: a combining acute after the vowel (приве́т), ё, the built-in dictionary, else the
penultimate vowel. Vowel reduction: unstressed о / а = AQ (ɐ) in the syllable before the stress and at the start of the
word, AX (ə) elsewhere; after a soft consonant unstressed е я а = IH (ikanye; word-final я = AX); е и after ж ш ц = YI.
Palatalisation: a soft consonant (before ь е ё и ю я, and ч щ й) is followed by a Y glide before a back vowel;
soft л н are LY NY. Final devoicing and regressive voicing assimilation inside the word and onto a vowelless
preposition (в, к, с); в does not voice what comes before it. A few spelling irregularities: -ого / -его = -ово / -ево,
сегодня, silent letters in вств, стн, здн, лнц, сч = щ.
Phonemes: the shared inventory plus YI (ɨ); р = tap between vowels, trill elsewhere; х = X, ц = TS, щ = SH SH.
"""
from __future__ import annotations

import re
import unicodedata

PH_EXTRA = {"YI": dict(k="vowel", f=(300, 1550, 2400), dur=(130, 55))}   # ɨ (ы), also the Mandarin apical i

ACUTE = "́"
_VOWELS = set("аеёиоуыэюя")
_SOFT_V = set("еёиюя")
_CONS = {"б": "B", "в": "V", "г": "G", "д": "D", "ж": "ZH", "з": "Z", "й": "Y", "к": "K", "л": "L", "м": "M", "н": "N",
         "п": "P", "р": "R", "с": "S", "т": "T", "ф": "F", "х": "X", "ц": "TS", "ч": "CH", "ш": "SH", "щ": "SH"}
_ALWAYS_SOFT, _ALWAYS_HARD = set("чщй"), set("жшц")
_DEVOICE = {"B": "P", "V": "F", "G": "K", "D": "T", "Z": "S", "ZH": "SH"}
_VOICE = {v: k for k, v in _DEVOICE.items()}
_VOICELESS = set(_VOICE) | {"TS", "CH", "X"}
_OBSTRUENT = set(_DEVOICE) | _VOICELESS

# stress dictionary: written with the acute (or ё); looked up without it
_STRESSED = """да́ не́т приве́т спаси́бо пожа́луйста здра́вствуйте свида́ния хорошо́ пло́хо до́брый у́тро ве́чер ночь
оди́н одна́ одно́ два́ две́ три́ четы́ре пя́ть ше́сть се́мь во́семь де́вять де́сять оди́ннадцать двена́дцать трина́дцать
четы́рнадцать пятна́дцать шестна́дцать семна́дцать восемна́дцать девятна́дцать два́дцать три́дцать со́рок пятьдеся́т
шестьдеся́т се́мьдесят во́семьдесят девяно́сто сто́ две́сти три́ста четы́реста пятьсо́т шестьсо́т семьсо́т восемьсо́т
девятьсо́т ты́сяча ты́сячи ты́сяч миллио́н миллио́на миллио́нов но́ль игра́ игро́к у́ровень очки́ жи́знь сме́рть вра́г ого́нь
вода́ внима́ние опа́сность побе́да пораже́ние вре́мя коне́ц нача́ло ста́рт вперёд наза́д нале́во напра́во вве́рх вни́з
бы́стро ме́дленно гото́в москва́ росси́я ру́сский челове́к ма́ма па́па я́ ты́ он она́ оно́ мы́ вы́ они́ э́то что́ кто́
где́ когда́ как зде́сь та́м о́чень хорошо́ сего́дня за́втра вчера́ сейча́с ещё уже́ то́лько мо́жно ну́жно до́ма дом
го́род страна́ мир земля́ не́бо со́лнце звезда́ ве́тер огни́ его́ того́ ничего́ вокза́л часы́ москву́ сло́во раз ура́ стоп иди́ беги́ сто́й пло́хо мно́го ма́ло
говори́ть зна́ю люблю́ спаси́бо извини́те проща́й пока́ слу́шай смотри́ кни́га окно́ молоко́ голова́ де́ло""".split()
DICT_RU = {w.replace(ACUTE, "").replace("ё", "е"): w for w in _STRESSED}
_UNSTRESSED = set("и а но в к с у о об от до на за по из без для не ни же ли бы".split())   # clitics


_NO_V = {"много", "строго", "дорого", "убого", "ого"}


def _marked(w: str) -> str:
    """The dictionary's stressed spelling when the word carries no stress mark of its own."""
    key = w.replace(ACUTE, "").replace("ё", "е")
    return DICT_RU[key] if ACUTE not in w and "ё" not in w and key in DICT_RU else w


def _rewrite(w: str) -> str:
    """Spelling irregularities: -ого / -его and сегодня with в, silent letters in a few clusters."""
    plain = w.replace(ACUTE, "")
    if plain == "сегодня" or (re.search("[ое]го$", plain) and plain not in _NO_V):
        i = w.rfind("г")
        w = w[:i] + "в" + w[i + 1:]
    for a, b in (("вств", "ств"), ("стн", "сн"), ("здн", "зн"), ("лнц", "нц"), ("сч", "щ"), ("зч", "щ"), ("дц", "ц"), ("тц", "ц")):
        w = w.replace(a, b)
    return w


def _stress_index(w: str) -> tuple[str, int]:
    """-> (word without the acute, index of the stressed vowel letter, -1 = none): acute, ё, else the penultimate."""
    base = w.replace(ACUTE, "")
    if ACUTE in w:
        return base, w.index(ACUTE) - 1
    if "ё" in base:
        return base, base.index("ё")
    vows = [i for i, c in enumerate(base) if c in _VOWELS]
    if not vows:
        return base, -1
    return base, vows[-2] if len(vows) >= 2 else vows[0]


def assimilate(ph: list[tuple[str, int]], final: bool = True) -> list[tuple[str, int]]:
    """Final devoicing, then right-to-left voicing assimilation in obstruent clusters (в / sonorants do not trigger)."""
    out = list(ph)
    if final and out and out[-1][0] in _DEVOICE:
        out[-1] = (_DEVOICE[out[-1][0]], out[-1][1])
    for i in range(len(out) - 2, -1, -1):
        p, nx = out[i][0], out[i + 1][0]
        if p not in _OBSTRUENT or nx not in _OBSTRUENT or nx == "V":
            continue
        if nx in _VOICELESS and p in _DEVOICE:            # before a voiceless obstruent
            out[i] = (_DEVOICE[p], out[i][1])
        elif nx in _DEVOICE and p in _VOICE:          # before a voiced one
            out[i] = (_VOICE[p], out[i][1])
    return out


def g2p_ru(word: str, final: bool = True) -> list[tuple[str, int]]:
    w = unicodedata.normalize("NFD", word.lower()).replace("ё", "ё").replace("й", "й")
    base, si = _stress_index(_rewrite(_marked(w)))
    vows = [i for i, c in enumerate(base) if c in _VOWELS]
    pre = max([i for i in vows if i < si], default=None)   # first pretonic vowel
    out: list[tuple[str, int]] = []
    n = len(base)
    soft_prev = False          # last consonant was soft
    after_cons = False
    prev_c = ""
    for i, c in enumerate(base):
        nx = base[i + 1] if i + 1 < n else ""
        if c in "ьъ":
            continue
        if c in _VOWELS:
            iotated = c in "еёюя" and (not after_cons or base[i - 1] in "ьъ" if i else True)
            if iotated:
                out.append(("Y", 0))
            hard_hush = prev_c in _ALWAYS_HARD and after_cons
            st = i == si
            vowel = {"а": "A", "я": "A", "о": "O", "ё": "O", "у": "U", "ю": "U", "ы": "YI", "э": "EH", "е": "E",
                     "и": "I"}[c]
            if hard_hush and c in "еи":
                vowel = "YI" if not st else ("EH" if c == "е" else "YI")
            if not st:
                if c in "оа" and not soft_prev:
                    vowel = "AQ" if (i == pre or i == vows[0] and not after_cons) else "AX"
                elif c in "еяа" or (c == "э"):
                    vowel = "AX" if (c in "яа" and i == n - 1) else ("YI" if hard_hush else "IH")
                elif c in "уюё":
                    vowel = "UH"
                elif c == "и" and not hard_hush:
                    vowel = "IH"
            # a soft consonant before a back vowel: Y glide
            if soft_prev and not iotated and vowel in ("A", "O", "U", "UH", "AX", "AQ") and out[-1][0] not in ("NY", "LY", "Y", "CH", "SH"):
                out.append(("Y", 0))
            out.append((vowel, 1 if st else 0))
            soft_prev, after_cons, prev_c = False, False, ""
            continue
        p = _CONS.get(c)
        if p is None:
            continue
        soft = c in _ALWAYS_SOFT or (nx in _SOFT_V or nx == "ь") and c not in _ALWAYS_HARD
        if c == "р":
            p = "RR" if i == 0 else "DX"
        if soft and c == "л":
            p = "LY"
        if soft and c == "н":
            p = "NY"
        out.append((p, 0))
        if c == "щ":
            out.append(("SH", 0))
        soft_prev, after_cons, prev_c = soft, True, c
    return assimilate(out, final)


def word_ru(tok: str, single: bool) -> list[dict]:
    ph = g2p_ru(tok, final=any(c in _VOWELS for c in tok.lower()))
    if not ph:
        return []
    w = {"ph": ph, "letter": False}
    low = tok.lower().replace(ACUTE, "")
    if low in _UNSTRESSED and not single:
        w["ph"] = [(p, 0) for p, _ in ph]
        w["func"] = True
        w["strong"] = ph
    return [w]


def connect_ru(words: list[dict], link: bool = True) -> None:
    """A vowelless preposition (в к с) joins the next word, voicing assimilated across; a stranded clitic keeps its
    stress."""
    from .speech import PH, VOWELISH
    real = [w for w in words if w.get("ph")]
    for w1, w2 in zip(real, real[1:]):
        if all(PH[p]["k"] not in VOWELISH for p, _ in w1["ph"]):
            w2["ph"] = assimilate(w1["ph"] + w2["ph"], final=True)
            w1["ph"] = []
    real = [w for w in words if w.get("ph")]
    if real and real[-1].get("func"):
        real[-1]["ph"] = real[-1].get("strong", real[-1]["ph"])
        real[-1]["func"] = False


_ONES = "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
_TENS = ["", "", "двадцать", "тридцать", "сорок", "пятьдесят", "шестьдесят", "семьдесят", "восемьдесят", "девяносто"]
_HUND = ["", "сто", "двести", "триста", "четыреста", "пятьсот", "шестьсот", "семьсот", "восемьсот", "девятьсот"]


def _plural(n: int, one: str, few: str, many: str) -> str:
    if n % 10 == 1 and n % 100 != 11:
        return one
    return few if 2 <= n % 10 <= 4 and not 12 <= n % 100 <= 14 else many


def number_words_ru(n: int) -> list[str]:
    """Russian cardinals (masculine; feminine одна / две before тысяча), 0 .. 999 999 999."""
    def below(m: int, fem: bool = False) -> list[str]:
        h, r = divmod(m, 100)
        out = [_HUND[h]] if h else []
        if r >= 20:
            t, r = divmod(r, 10)
            out.append(_TENS[t])
        if r:
            out.append({1: "одна", 2: "две"}.get(r, _ONES[r]) if fem else _ONES[r])
        return out
    if n == 0:
        return ["ноль"]
    out: list[str] = []
    mil, r = divmod(n, 1_000_000)
    k, r = divmod(r, 1000)
    if mil:
        out += below(mil) + [_plural(mil, "миллион", "миллиона", "миллионов")]
    if k:
        out += (below(k, True) if k != 1 else []) + [_plural(k, "тысяча", "тысячи", "тысяч")]
    if r:
        out += below(r)
    return out


TOKEN_RE = re.compile(r"/[^/]*/|\d+|[A-Za-zЀ-ӿ̀-ͯ']+|[,.;:!?]")
HOOKS = {"tokens": TOKEN_RE}
