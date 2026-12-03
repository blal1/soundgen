"""Italian text front-end for the speech synthesizer (lang="it").

Spelling rules in the style of the Spanish ones: penultimate stress unless an accent or the dictionary says otherwise,
accented final vowels, doubled consonants said twice (longer), c / g before e i (CH / JH), ch / gh, gl(i) = LY, gn = NY,
sc before e i = SH, qu, z = TS (DZ for a few words), s between vowels = Z, h silent, unstressed i / u next to a vowel are
glides, r = tap (DX) or trill after a pause / doubled (RR).
Vowels: A E I O U, open e / o (accent è ò) = EH / AO.
"""
from __future__ import annotations

import re

from .speech_fr import _parse

VOWEL_PH = {"A", "E", "EH", "I", "O", "AO", "U"}
_VOW = set("aeiouàèéìòóù")

_DICT_SRC = """
è EH1|e E0|ed E0 D|o O0|ma M A0|se S E0|di D I0|a A0|da D A0|in I0 N|con K O0 N|su S U0|per P EH0 DX|tra T DX A0|fra F DX A0
il I0 L|lo L O0|la L A0|i I0|gli LY I0|le L E0|un U0 N|uno U1 N O|una U1 N A|che K E0|chi K I1|non N O0 N|mi M I0|ti T I0|si S I0|ci CH I0|vi V I0
del D EH0 L|della D EH1 L L A|dei D EH0 I|al A0 L|alla A1 L L A|nel N EH0 L|nella N EH1 L L A|sul S U0 L|come K O1 M E|più P Y U1|già JH A1|così K O0 Z I1
sì S I1|no N AO1|ho AO1|hai A1 I|ha A1|hanno A1 N N O|sono S O1 N O|sei S EH1 I|è EH1|siamo S Y A1 M O|siete S Y E1 T E|io I1 O|tu T U1|lui L U1 I|lei L EH1 I
noi N O1 I|voi V O1 I|loro L O1 DX O|mio M I1 O|tuo T U1 O|suo S U1 O|nostro N AO1 S T DX O|questo K W E1 S T O|quello K W EH1 L L O|qui K W I1|là L A1|dove D O1 V E
quando K W A1 N D O|perché P EH0 DX K E1|molto M O1 L T O|tutto T U1 T T O|ancora A0 N K O1 DX A|sempre S EH1 M P DX E|mai M A1 I|ora O1 DX A|oggi AO1 JH JH I
zero DZ EH1 DX O|zona DZ AO1 N A|zebra DZ E1 B DX A|mezzo M EH1 DZ DZ O|pranzo P DX A1 N DZ O|romanzo DX O0 M A1 N DZ O|azzurro A0 DZ DZ U1 DX DX O|zanzara DZ A0 N DZ A1 DX A
gioco JH AO1 K O|giochi JH AO1 K I|vita V I1 T A|morte M AO1 DX T E|fuoco F W AO1 K O|acqua A1 K K W A|livello L I0 V EH1 L L O|attenzione A0 T T EH0 N TS Y O1 N E
pericolo P E0 DX I1 K O0 L O|pronto P DX O1 N T O|via V I1 A|fine F I1 N E|nuovo N W AO1 V O|vecchio V EH1 K K Y O|sinistra S I0 N I1 S T DX A|destra D EH1 S T DX A
sopra S O1 P DX A|sotto S O1 T T O|veloce V E0 L O1 CH E|lento L EH1 N T O|vittoria V I0 T T AO1 DX Y A|sconfitta S K O0 N F I1 T T A|punti P U1 N T I|punto P U1 N T O
tempo T EH1 M P O|tempi T EH1 M P I|casa K A1 Z A|mare M A1 DX E|sole S O1 L E|luna L U1 N A|amore A0 M O1 DX E|cuore K W AO1 DX E|uomo W AO1 M O|uomini W AO1 M I0 N I
dio D I1 O|mio M I1 O|due D U1 E|tre T DX EH1|sei S EH1 I|otto AO1 T T O|nove N AO1 V E|dieci D Y EH1 CH I|cento CH EH1 N T O|mille M I1 L L E|mila M I1 L A
undici U1 N D I0 CH I|dodici D O1 D I0 CH I|tredici T DX EH1 D I0 CH I|quattordici K W A0 T T AO1 DX D I0 CH I|quindici K W I1 N D I0 CH I|sedici S EH1 D I0 CH I
diciassette D I0 CH A0 S S EH1 T T E|diciotto D I0 CH AO1 T T O|diciannove D I0 CH A0 N N AO1 V E|venti V EH1 N T I|trenta T DX EH1 N T A|quaranta K W A0 DX A1 N T A
cinquanta CH I0 N K W A1 N T A|sessanta S EH0 S S A1 N T A|settanta S EH0 T T A1 N T A|ottanta AO0 T T A1 N T A|novanta N O0 V A1 N T A|milione M I0 L Y O1 N E
"""
DICT_IT: dict[str, str] = {}
for _line in _DICT_SRC.strip().splitlines():
    for _entry in _line.split("|"):
        _w, _, _p = _entry.strip().partition(" ")
        if _w:
            DICT_IT[_w] = _p.strip()

FUNC_IT = set("""e ed o ma se di a da in con su per tra fra il lo la i gli le un una che non mi ti si ci vi del della dei al alla nel nella
sul come più già così sono è ho hai ha mio tuo suo""".split())

LETTERS_IT = {"a": "a", "b": "bi", "c": "ci", "d": "di", "e": "e", "f": "effe", "g": "gi", "h": "acca", "i": "i",
              "j": "i lunga", "k": "cappa", "l": "elle", "m": "emme", "n": "enne", "o": "o", "p": "pi", "q": "cu",
              "r": "erre", "s": "esse", "t": "ti", "u": "u", "v": "vu", "w": "doppia vu", "x": "ics", "y": "ipsilon",
              "z": "zeta"}

_ONES = "zero uno due tre quattro cinque sei sette otto nove dieci undici dodici tredici quattordici quindici sedici diciassette diciotto diciannove".split()
_TENS = ["", "", "venti", "trenta", "quaranta", "cinquanta", "sessanta", "settanta", "ottanta", "novanta"]
_HUND = ["", "cento", "duecento", "trecento", "quattrocento", "cinquecento", "seicento", "settecento", "ottocento", "novecento"]


def number_words_it(n: int) -> list[str]:
    """Italian number words, one token per group (ventuno, centoventitré; duemila, trecentoventi)."""
    def below(m: int) -> str:
        h, r = divmod(m, 100)
        out = _HUND[h]
        if r < 20:
            return out + (_ONES[r] if r else "")
        t, u = divmod(r, 10)
        ten = _TENS[t]
        if u in (1, 8):
            ten = ten[:-1]
        unit = {0: "", 3: "tré"}.get(u, _ONES[u])
        return out + ten + unit
    if n == 0:
        return ["zero"]
    out: list[str] = []
    m, r = divmod(n, 1_000_000)
    if m:
        out += ["un", "milione"] if m == 1 else [below(m) if m < 1000 else str(m), "milioni"]
    k, r = divmod(r, 1000)
    if k:
        out.append("mille" if k == 1 else below(k) + "mila")
    if r:
        out.append(below(r))
    return out


def _g2p(w: str) -> list[tuple[str, int]]:
    """Spelling -> phonemes with stress marks."""
    n = len(w)
    items: list[list] = []  # [phone, is_vowel, accented]
    i = 0

    def at(k: int) -> str:
        return w[k] if 0 <= k < n else ""

    def add(p, v=False, acc=False):
        items.append([p, v, acc])

    def soft(k: int) -> bool:
        return at(k) in ("e", "i", "è", "é", "ì")

    while i < n:
        c, nx = w[i], at(i + 1)
        s = w[i:]
        if c in _VOW:
            m = {"à": "A", "è": "EH", "é": "E", "ì": "I", "ò": "AO", "ó": "O", "ù": "U"}.get(c, c.upper())
            add(m, True, c in "àèéìòóù"); i += 1; continue
        if s.startswith("cch") or s.startswith("cc") and not soft(i + 2):
            add("K"); add("K"); i += 3 if s.startswith("cch") else 2; continue
        if s.startswith("cc") and soft(i + 2):
            add("T"); add("CH"); i += 2
            if at(i) == "i" and at(i + 1) in _VOW:
                i += 1
            continue
        if s.startswith("ch"):
            add("K"); i += 2; continue
        if c == "c":
            if soft(i + 1):
                add("CH"); i += 1
                if at(i) == "i" and at(i + 1) in _VOW:
                    i += 1
                continue
            add("K"); i += 1; continue
        if s.startswith("ggh"):
            add("G"); add("G"); i += 3; continue
        if s.startswith("gg") and soft(i + 2):
            add("D"); add("JH"); i += 2
            if at(i) == "i" and at(i + 1) in _VOW:
                i += 1
            continue
        if s.startswith("gg"):
            add("G"); add("G"); i += 2; continue
        if s.startswith("gh"):
            add("G"); i += 2; continue
        if s.startswith("gl") and at(i + 2) == "i":
            add("LY"); i += 3
            if at(i) not in _VOW:
                add("I", True, False)             # gli, glielo: the vowel stays
            continue
        if s.startswith("gn"):
            add("NY"); i += 2; continue
        if c == "g":
            if soft(i + 1):
                add("JH"); i += 1
                if at(i) == "i" and at(i + 1) in _VOW:
                    i += 1
                continue
            add("G"); i += 1; continue
        if s.startswith("sch"):
            add("S"); add("K"); i += 3; continue
        if s.startswith("sc") and soft(i + 2):
            add("SH"); i += 2
            if at(i) == "i" and at(i + 1) in _VOW:
                i += 1
            continue
        if s.startswith("qu"):
            add("K"); add("W"); i += 2; continue
        if c == "q":
            add("K"); i += 1; continue
        if c == "z":
            add("TS"); i += 1
            if at(i) == "z":
                add("TS"); i += 1
            continue
        if c == "s":
            prv, nv = at(i - 1), at(i + 1)
            if nx == "s":
                add("S"); add("S"); i += 2; continue
            voiced = (prv in _VOW and nv in _VOW) or nv in ("b", "d", "g", "l", "m", "n", "r", "v")
            add("Z" if voiced and i > 0 or (nv in ("b", "d", "g", "l", "m", "n", "r", "v") and i == 0) else "S"); i += 1; continue
        if c == "r":
            if nx == "r":
                add("RR"); i += 2; continue
            add("RR" if i == 0 or at(i - 1) in "nls" else "DX"); i += 1; continue
        if c == "n" and ((nx in ("c", "g") and not soft(i + 2)) or nx == "q"):
            add("NG"); i += 1; continue
        if c == "h":
            i += 1; continue
        if c == "j":
            add("Y"); i += 1; continue
        if c == "x":
            add("K"); add("S"); i += 1; continue
        if c in "kbdfpt" and nx == c:
            add(c.upper()); add(c.upper()); i += 2; continue
        if c in "lmnv" and nx == c:
            add(c.upper()); add(c.upper()); i += 2; continue
        if c == "y":
            add("I", True, False); i += 1; continue
        if c == "w":
            add("V"); i += 1; continue
        m = {"b": "B", "d": "D", "f": "F", "k": "K", "l": "L", "m": "M", "n": "N", "p": "P", "t": "T", "v": "V"}.get(c)
        if m:
            add(m)
        i += 1
    # glides: unaccented i / u next to another vowel
    nv_total = sum(1 for x in items if x[1])
    for j, it in enumerate(items):
        if it[1] and it[0] in ("I", "U") and not it[2] and nv_total > 1:
            nxt_v = j + 1 < len(items) and items[j + 1][1]
            prv_v = j > 0 and items[j - 1][1]
            if nxt_v or prv_v:
                it[0] = "Y" if it[0] == "I" else "W"
                it[1] = False
                nv_total -= 1
    nuclei = [j for j, it in enumerate(items) if it[1]]
    stressed = None
    for j in nuclei:
        if items[j][2]:
            stressed = j
    if stressed is None and nuclei:
        ends_vowel = items[-1][1] or items[-1][0] in ("Y", "W")
        stressed = nuclei[-2] if len(nuclei) >= 2 and ends_vowel else nuclei[-1]   # consonant-final loan words: last
    return [(it[0], (1 if j == stressed else 0) if it[1] else 0) for j, it in enumerate(items)]


def g2p_it(word: str) -> list[tuple[str, int]]:
    w = word.lower().replace("’", "'").replace("'", "")
    if w in DICT_IT:
        return _parse(DICT_IT[w])
    return _g2p(w)


def word_it(tok: str, single: bool) -> list[dict]:
    low = tok.lower()
    if len(low) == 1 and low in LETTERS_IT and (single or tok.isupper()):
        return [{"ph": g2p_it(x), "letter": True} for x in LETTERS_IT[low].split()]
    if tok.isupper() and 2 <= len(tok) <= 5 and low not in DICT_IT:
        out = []
        for ch in low:
            out += [{"ph": g2p_it(x), "letter": True} for x in LETTERS_IT.get(ch, ch).split()]
        return out
    ph = g2p_it(low)
    if not ph:
        return []
    w = {"ph": ph, "letter": False}
    if low in FUNC_IT and not single:
        w["ph"] = [(p, 0) for p, _ in ph]
        w["func"] = True
        w["strong"] = ph
    return [w]


def connect_it(words: list[dict], link: bool = True) -> None:
    """A function word stranded at the end of a phrase keeps its accent."""
    real = [w for w in words if w.get("ph")]
    if real and real[-1].get("func"):
        real[-1]["ph"] = real[-1].get("strong", real[-1]["ph"])
        real[-1]["func"] = False
