"""Portuguese text front-end for the speech synthesizer (lang="pt" Brazilian, lang="pt-pt" European).

Spelling rules: stress from accents and the ending (oxytone before -r -l -z -x -i -u -im -um -ão), nasal vowels
(vowel + m / n before a consonant or at the end, tilde vowels, -ão -ões -ãe -em), lh / nh / ch, c / g before e i, qu / gu,
s between vowels = Z, x, r (X word-initial / rr, DX otherwise), final l = W, unstressed final -o -a -e reduced
(u, ɐ, i; European: schwa), Brazilian t / d before i or a final e = CH / JH (European: kept), final s = S
(European SH).
Vowels: tonic IP EP EHP AP AOP OP UP, nasal IPN EPN APN OPN UPN, reduced AQ (ɐ), AX (European ɨ), and the pure A E I O U
are not used.
"""
from __future__ import annotations

import re

from .speech_fr import _parse

VOWEL_PH = {"IP", "EP", "EHP", "AP", "AOP", "OP", "UP", "IPN", "EPN", "APN", "OPN", "UPN", "AQ", "AX"}
_V = set("aeiouáàâãéêíóôõúü")
_ACC = {"á": ("AP", True), "à": ("AP", True), "â": ("AQ", True), "ã": ("APN", True), "é": ("EHP", True), "ê": ("EP", True),
        "í": ("IP", True), "ó": ("AOP", True), "ô": ("OP", True), "õ": ("OPN", True), "ú": ("UP", True)}

_DICT_SRC = """
o U0|a AQ0|os U0 S|as AQ0 S|um UPN1|uma U1 M AQ|de JH I0|do D U0|da D AQ0|dos D U0 S|das D AQ0 S|em EPN1 Y|no N U0|na N AQ0|nos N U0 S|nas N AQ0 S|por P O0 X
com K OPN1|que K I0|e I0|é EHP1|são S APN1 W|foi F OP1 Y|ser S EP1 X|estar I0 S T A1 X|ter T EP1 X|há A1|não N APN1 W|sim S IPN1|mais M AP1 Y S|mas M AP1 S
se S I0|eu EHP1 W|tu T U1|ele EP1 L I|ela EHP1 L AQ|nós N AOP1 S|vocês V O0 S EP1 S|eles EP1 L I S|elas EHP1 L AQ S|meu M EP1 W|seu S EP1 W|minha M IP1 NY AQ
isto IP1 S T U|isso IP1 S U|aquilo A0 K IP1 L U|aqui A0 K IP1|ali A0 L IP1|onde OPN1 JH I|quando K W APN1 N D U|como K OP1 M U|muito M UPN1 Y T U|bem B EPN1 Y
zero Z EHP1 DX U|um UPN1|dois D OP1 Y S|três T DX EP1 S|quatro K W AP1 T DX U|cinco S IPN1 K U|seis S EP1 Y S|sete S EHP1 CH I|oito OP1 Y T U|nove N AOP1 V I
dez D EHP1 S|onze OPN1 Z I|doze D OP1 Z I|treze T DX EP1 Z I|catorze K A0 T OP1 X Z I|quinze K IPN1 Z I|dezesseis D I0 Z I0 S EP1 Y S|dezessete D I0 Z I0 S EHP1 CH I
dezoito D I0 Z OP1 Y T U|dezenove D I0 Z I0 N AOP1 V I|vinte V IPN1 CH I|trinta T DX IPN1 T AQ|quarenta K W A0 DX EPN1 T AQ|cinquenta S IPN0 K W EPN1 T AQ
sessenta S I0 S EPN1 T AQ|setenta S I0 T EPN1 T AQ|oitenta OP0 Y T EPN1 T AQ|noventa N O0 V EPN1 T AQ|cem S EPN1 Y|cento S EPN1 T U|mil M IP1 W
milhão M IP0 LY APN1 W|milhões M IP0 LY OPN1 Y S|ônibus OPN1 N IP0 B U S|obrigado O0 B DX I0 G A1 D U|obrigada O0 B DX I0 G A1 D AQ|olá O0 L A1
atenção A0 T EPN0 S APN1 W|perigo P I0 DX IP1 G U|jogo ZH OP1 G U|jogos ZH OP1 G U S|vida V IP1 D AQ|morte M AOP1 X CH I|fogo F OP1 G U|pronto P DX OPN1 T U
direita JH I0 DX EP1 Y T AQ|esquerda I0 S K EP1 X D AQ|rápido X AP1 P I D U|lento L EPN1 T U|vitória V I0 T AOP1 DX Y AQ|derrota D I0 X AOP1 T AQ|pontos P OPN1 T U S
brasil B DX AP0 Z IP1 W|portugal P O0 X T U0 G AP1 W|tempo T EPN1 P U|homem AOPN1 M EPN0 Y|mulher M U0 LY EHP1 X|criança K DX Y APN1 S AQ
"""
DICT_PT: dict[str, str] = {}
for _line in _DICT_SRC.strip().splitlines():
    for _entry in _line.split("|"):
        _w, _, _p = _entry.strip().partition(" ")
        if _w:
            DICT_PT[_w] = _p.strip()
DICT_PT = {k: re.sub(r"\b([AEIOU])(\d?)\b", r"\1P\2", v) for k, v in DICT_PT.items()}
DICT_PT["homem"] = "AOP1 M EPN0 Y"

FUNC_PT = set("""o a os as de do da dos das em no na nos nas por com que e se um uma ao aos à às para pra pelo pela mas ou meu seu""".split())

LETTERS_PT = {"a": "a", "b": "bê", "c": "cê", "d": "dê", "e": "é", "f": "efe", "g": "gê", "h": "agá", "i": "i",
              "j": "jota", "k": "cá", "l": "ele", "m": "eme", "n": "ene", "o": "ó", "p": "pê", "q": "quê",
              "r": "erre", "s": "esse", "t": "tê", "u": "u", "v": "vê", "w": "dáblio", "x": "xis", "y": "ípsilon",
              "z": "zê"}

_ONES = "zero um dois três quatro cinco seis sete oito nove dez onze doze treze catorze quinze dezesseis dezessete dezoito dezenove".split()
_ONES_PE = {16: "dezasseis", 17: "dezassete", 19: "dezanove", 14: "catorze"}
_TENS = ["", "", "vinte", "trinta", "quarenta", "cinquenta", "sessenta", "setenta", "oitenta", "noventa"]
_HUND = ["", "cento", "duzentos", "trezentos", "quatrocentos", "quinhentos", "seiscentos", "setecentos", "oitocentos", "novecentos"]


def number_words_pt(n: int, variant: str = "br") -> list[str]:
    """Portuguese number words, one token per word (21 -> vinte e um; 1500 -> mil e quinhentos)."""
    ones = list(_ONES)
    if variant == "pe":
        for k, v in _ONES_PE.items():
            ones[k] = v
    if n == 0:
        return ["zero"]

    def below(m: int) -> list[str]:
        h, r = divmod(m, 100)
        out: list[str] = []
        if m == 100:
            return ["cem"]
        if h:
            out.append(_HUND[h])
        if r:
            if h:
                out.append("e")
            if r < 20:
                out.append(ones[r])
            else:
                t, u = divmod(r, 10)
                out.append(_TENS[t])
                if u:
                    out += ["e", ones[u]]
        return out
    out: list[str] = []
    m, r = divmod(n, 1_000_000)
    if m:
        out += (["um", "milhão"] if m == 1 else below(m) + ["milhões"])
        if r:
            out.append("e" if r < 100 or r % 1000 == 0 else "")
    k, r = divmod(r, 1000)
    if k:
        out += ["mil"] if k == 1 else below(k) + ["mil"]
        if r:
            out.append("e" if r < 100 or r % 100 == 0 else "")
    if r:
        out += below(r)
    return [w for w in out if w]


def _g2p(w: str, pe: bool) -> list[tuple[str, int]]:
    n = len(w)

    def at(k: int) -> str:
        return w[k] if 0 <= k < n else ""

    # --- stress: syllable nuclei by vowel groups
    items: list[list] = []  # [ph, is_nucleus, accented, letter]
    i = 0

    def add(p, nuc=False, acc=False, letter=""):
        items.append([p, nuc, acc, letter])

    def soft(k: int) -> bool:
        return at(k) in ("e", "i", "é", "ê", "í")

    while i < n:
        c, nx = w[i], at(i + 1)
        s = w[i:]
        if c in _V:
            if c in "ãõ":
                add(_ACC[c][0], True, True, c)
                i += 1
                continue
            if c in _ACC:
                add(_ACC[c][0], True, True, c)
                i += 1
                continue
            add({"a": "AP", "e": "EP", "i": "IP", "o": "OP", "u": "UP", "ü": "UP"}[c], True, False, c)
            i += 1
            continue
        if s.startswith("ch"):
            add("SH"); i += 2; continue
        if s.startswith("lh"):
            add("LY"); i += 2; continue
        if s.startswith("nh"):
            add("NY"); i += 2; continue
        if s.startswith("qu") and at(i + 2) in ("e", "i", "é", "ê", "í"):
            add("K"); i += 2; continue
        if s.startswith("qu"):
            add("K"); add("W"); i += 2; continue
        if s.startswith("gu") and at(i + 2) in ("e", "i", "é", "ê", "í"):
            add("G"); i += 2; continue
        if c == "q":
            add("K"); i += 1; continue
        if c == "ç":
            add("S"); i += 1; continue
        if s.startswith("sc") and soft(i + 2):
            add("S"); i += 2; continue
        if s.startswith("ss"):
            add("S"); i += 2; continue
        if s.startswith("rr"):
            add("RH" if pe else "X"); i += 2; continue
        if c == "r":
            add(("RH" if pe else "X") if i == 0 or at(i - 1) in "nls" else "DX"); i += 1; continue
        if c == "c":
            add("S" if soft(i + 1) else "K"); i += 1; continue
        if c == "g":
            add("ZH" if soft(i + 1) else "G"); i += 1; continue
        if c == "j":
            add("ZH"); i += 1; continue
        if c == "h":
            i += 1; continue
        if c == "x":
            pv = at(i - 1)
            if i == 0 or (pv in "ei" and at(i - 2) in _V) or pv == "n":
                add("SH")
            elif i == 1 and pv == "e" and at(i + 1) in _V:
                add("Z")
            elif i == 1 and pv == "e":
                add("S")
            elif i == n - 1 or pv in "áéíóú":
                add("K"); add("S")
            else:
                add("SH")
            i += 1; continue
        if c == "s":
            prv, nv = at(i - 1), at(i + 1)
            if i == n - 1:
                add("SH" if pe else "S")
            elif nv in _V and prv in _V:
                add("Z")
            elif nv in _V:
                add("S")
            else:
                add(("ZH" if nv in "bdgvzjlmnr" else "SH") if pe else ("Z" if nv in "bdgvzjlmnr" else "S"))
            i += 1; continue
        if c == "z":
            add("S" if i == n - 1 else "Z"); i += 1; continue
        if c == "l":
            add("W" if (i == n - 1 or at(i + 1) not in _V) and not pe else "L"); i += 1; continue
        if c in "td" and not pe and (at(i + 1) in ("i", "í") or (at(i + 1) == "e" and (i + 2 == n or (i + 3 == n and at(i + 2) == "s")))) \
                and at(i + 1) != "":
            add("CH" if c == "t" else "JH"); i += 1; continue
        if c == "w":
            add("W"); i += 1; continue
        if c == "y":
            add("IP", True, False, "i"); i += 1; continue
        m = {"b": "B", "d": "D", "f": "F", "k": "K", "m": "M", "n": "N", "p": "P", "t": "T", "v": "V"}.get(c)
        if m:
            add(m, False, False, c)
        i += 1
    # --- nasal vowels: V + m/n before a consonant or at the end (the consonant is dropped); final -em -ens end in a glide
    nas = {"AP": "APN", "EP": "EPN", "IP": "IPN", "OP": "OPN", "UP": "UPN", "AQ": "APN", "EHP": "EPN", "AOP": "OPN"}
    out: list[list] = []
    j = 0
    while j < len(items):
        p, nuc, acc, lt = items[j]
        nx1 = items[j + 1] if j + 1 < len(items) else None
        nx2 = items[j + 2] if j + 2 < len(items) else None
        if nuc and p in nas and nx1 and nx1[3] in ("m", "n") and (nx2 is None or not nx2[1]):
            out.append([nas[p], True, acc, lt])
            if nas[p] == "EPN" and (nx2 is None or (nx2[0] == "S" and j + 3 == len(items))):
                out.append(["Y", False, False, ""])
            j += 2
            continue
        out.append([p, nuc, acc, lt])
        j += 1
    items = out
    # --- ão / ões / ãe: the second letter is a glide
    for k, it in enumerate(items[:-1]):
        nxt = items[k + 1]
        if (it[3], nxt[3]) in (("ã", "o"), ("õ", "e"), ("ã", "e")):
            nxt[0], nxt[1] = ("W", False) if nxt[3] == "o" else ("Y", False)
    nv_total = sum(1 for x in items if x[1])
    for k, it in enumerate(items):
        if it[1] and it[0] in ("IP", "UP") and not it[2] and nv_total > 1:
            nxt_v = k + 1 < len(items) and items[k + 1][1]
            prv_v = k > 0 and items[k - 1][1]
            if nxt_v or prv_v:
                it[0], it[1] = ("Y" if it[0] == "IP" else "W"), False
                nv_total -= 1
    nuclei = [k for k, it in enumerate(items) if it[1]]
    stressed = None
    for k in nuclei:
        if items[k][2]:
            stressed = k
    if stressed is None and nuclei:
        if w.endswith(("ão", "ões", "ãos", "ãs", "ã")) or w.endswith(("im", "um", "ins", "uns")):
            stressed = nuclei[-1]
        elif w.endswith(("r", "l", "z", "x", "i", "u", "is", "us")) and not w.endswith(("em", "ens", "am")):
            stressed = nuclei[-1]
        elif len(nuclei) >= 2:
            stressed = nuclei[-2]
        else:
            stressed = nuclei[-1]
    # --- vowel reduction of unstressed vowels
    res: list[tuple[str, int]] = []
    for k, it in enumerate(items):
        p = it[0]
        if it[1] and k != stressed:
            tail = all(not x[1] for x in items[k + 1:])
            after = k > stressed if stressed is not None else False
            fin_cons = all(x[0] in ("S", "SH", "Z", "ZH", "W", "Y", "L", "X", "DX", "M", "N") for x in items[k + 1:])
            if p in ("APN", "EPN", "IPN", "OPN", "UPN"):
                pass
            elif p == "AP":
                p = "AQ"
            elif p == "EP" and ((after and fin_cons) or pe and not it[2]):
                p = "AX" if pe else "IP"
            elif p == "OP" and after and fin_cons:
                p = "UP"
            elif p in ("EHP", "AOP") and not it[2]:
                p = "EP" if p == "EHP" else "OP"
        elif it[1] and p in ("EP", "OP") and not it[2] and k + 1 < len(items) and items[k + 1][0] == "W" and not pe:
            p = "EHP" if p == "EP" else "AOP"                    # papel, sol: open before l
        res.append((p, (1 if k == stressed else 0) if it[1] and p not in ("Y", "W") else 0))
    return res


def g2p_pt(word: str, variant: str = "br") -> list[tuple[str, int]]:
    w = word.lower().replace("’", "'").replace("'", "")
    if w in DICT_PT:
        ph = _parse(DICT_PT[w])
        if variant == "pe":
            ph = [("RH" if p == "X" and k == 0 else p, s) for k, (p, s) in enumerate(ph)]
        return ph
    return _g2p(w, variant == "pe")


def word_pt(tok: str, single: bool, variant: str = "br") -> list[dict]:
    low = tok.lower()
    if len(low) == 1 and low in LETTERS_PT and (single or tok.isupper()):
        return [{"ph": g2p_pt(LETTERS_PT[low], variant), "letter": True}]
    if tok.isupper() and 2 <= len(tok) <= 5 and low not in DICT_PT:
        return [{"ph": g2p_pt(LETTERS_PT.get(ch, ch), variant), "letter": True} for ch in low]
    ph = g2p_pt(low, variant)
    if not ph:
        return []
    w = {"ph": ph, "letter": False}
    if low in FUNC_PT and not single:
        w["ph"] = [(p, 0) for p, _ in ph]
        w["func"] = True
        w["strong"] = ph
    return [w]


def connect_pt(words: list[dict], link: bool = True) -> None:
    """A function word stranded at the end of a phrase keeps its accent."""
    real = [w for w in words if w.get("ph")]
    if real and real[-1].get("func"):
        real[-1]["ph"] = real[-1].get("strong", real[-1]["ph"])
        real[-1]["func"] = False
