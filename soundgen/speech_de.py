"""German text front-end for the speech synthesizer (lang="de").

Text -> (phoneme, stress) lists, the same shape the other front-ends produce:
  * DICT_DE: function words, short / long exceptions, foreign words; numbers are compounds of NUM_DE atoms;
  * g2p_de: spelling rules: final devoicing, ich- / ach-Laut (CC / X), umlauts, vowel length from the consonants
    that follow, -er -> AQ, -en -> AX N, initial sp / st -> SH P / SH T, sch, tsch, z / tz = TS, w = V, v = F,
    ie / ei / eu / au, coda r -> AQ; stress on the stem (first syllable, after the unstressed prefixes be- ge- ver-
    zer- ent- emp- er-, on -ieren / -ion / -tät / -ei / -ik).
Phonemes: the shared inventory plus CC (ç), YH (ʏ), AQ (ɐ), TS (ts); long a = AA, short a = A; tense / lax pairs
I IH, E EH, O AO, U UH, YY YH, EU OE.
"""
from __future__ import annotations

import re

from .speech_fr import _parse

VOWEL_PH = {"A", "AA", "E", "EH", "I", "IH", "O", "AO", "U", "UH", "YY", "YH", "EU", "OE", "AX", "AQ", "AY", "AW", "OY"}

LETTERS_DE = {
    "a": "AA1", "b": "B E1", "c": "T S E1", "d": "D E1", "e": "E1", "f": "EH1 F", "g": "G E1", "h": "HH AA1",
    "i": "I1", "j": "Y AO1 T", "k": "K AA1", "l": "EH1 L", "m": "EH1 M", "n": "EH1 N", "o": "O1", "p": "P E1",
    "q": "K U1", "r": "EH1 RH", "s": "EH1 S", "t": "T E1", "u": "U1", "v": "F AW1", "w": "V E1",
    "x": "I1 K S", "y": "YH1 P S I0 L O0 N", "z": "T S EH1 T",
}

# atoms of the number words (written together: einundzwanzig)
_NUM_SRC = """null N UH L|ein AY N|eins AY N S|eine AY N AX|zwei TS V AY|drei D RH AY|vier F I AQ|fünf F YH N F|sechs Z EH K S|sieben Z I B AX N
acht A X T|neun N OY N|zehn TS E N|elf EH L F|zwölf TS V OE L F|dreizehn D RH AY TS E N|sech Z EH CC|sieb Z I P|zwanzig TS V A N TS IH CC
dreißig D RH AY S IH CC|vierzig F I AQ TS IH CC|fünfzig F YH N F TS IH CC|sechzig Z EH CC TS IH CC|siebzig Z I P TS IH CC
achtzig A X T TS IH CC|neunzig N OY N TS IH CC|hundert HH UH N D AQ T|tausend T AW Z AX N T|und UH N T"""
NUM_DE: dict[str, str] = {}
for _e in _NUM_SRC.replace("\n", "|").split("|"):
    _w, _, _p = _e.strip().partition(" ")
    if _w:
        NUM_DE[_w] = _p
_NUM_RE = re.compile("^(?:" + "|".join(sorted(NUM_DE, key=len, reverse=True)) + ")+$")

_DICT_SRC = """
million M I0 L Y O1 N|millionen M I0 L Y O1 N AX N|berlin B EH0 AQ L I1 N|der D E1 AQ|die D I1|das D A1 S|den D E1 N|dem D E1 M|des D EH1 S|ein AY1 N|eine AY1 N AX|einen AY1 N AX N|einem AY1 N AX M|einer AY1 N AQ
und UH1 N T|oder O1 D AQ|aber AA1 B AQ|nicht N I1 CC T|ist I1 S T|bin B I1 N|bist B I1 S T|sind Z I1 N T|war V AA1 AQ|hat HH A1 T|haben HH AA1 B AX N
ich I1 CC|du D U1|er E1 AQ|sie Z I1|es EH1 S|wir V I1 AQ|ihr I1 AQ|mit M I1 T|von F O1 N|zu TS U1|in I1 N|im I1 M|an A1 N|auf AW1 F|aus AW1 S
für F YY1 AQ|bei B AY1|nach N AA1 X|vor F O1 AQ|über YY1 B AQ|um UH1 M|ab A1 P|als A1 L S|wie V I1|was V A1 S|wo V O1|wer V E1 AQ|wenn V EH1 N
dass D A1 S|auch AW1 X|noch N O1 X|nur N U1 AQ|schon SH O1 N|sehr Z E1 AQ|ja Y AA1|nein N AY1 N|hier HH I1 AQ|da D AA1|mein M AY1 N|dein D AY1 N
mich M I1 CC|dich D I1 CC|sich Z I1 CC|mir M I1 AQ|dir D I1 AQ|uns UH1 N S|euch OY1 CC|man M A1 N|doch D O1 X|so Z O1|im I1 M|zum TS UH1 M|zur TS U1 AQ
vom F O1 M|beim B AY1 M|ins I1 N S|aufs AW1 F S|fürs F YY1 AQ S
mir M I1 AQ|gut G U1 T|haus HH AW1 S|buch B U1 X|tuch T U1 X|kuchen K U1 X AX N|spiel SH P I1 L|spieler SH P I1 L AQ|start SH T A1 AQ T
ziel TS I1 L|zeit TS AY1 T|level L EH1 V AX L|punkte P UH1 N K T AX|punkt P UH1 N K T|leben L E1 B AX N|tod T O1 T|feuer F OY1 AQ|achtung A1 X T UH0 N G
gefahr G AX0 F AA1 AQ|warnung V A1 AQ N UH0 N G|los L O1 S|bereit B AX0 R AY1 T|fertig F EH1 AQ T IH0 CC|ende EH1 N D AX|neu N OY1|alt A1 L T
links L I1 N K S|rechts RH EH1 CC T S|oben O1 B AX N|unten UH1 N T AX N|hoch HH O1 X|schnell SH N EH1 L|langsam L A1 N G Z AA0 M|spiel SH P I1 L
sieg Z I1 K|welt V EH1 L T|wasser V A1 S AQ|gestern G EH1 S T AQ N|besser B EH1 S AQ|bessere B EH1 S AX RH AX|tag T AA1 K|tage T AA1 G AX|weg V E1 K|krieg K RH I1 K|jahr Y AA1 AQ|jahre Y AA1 RH AX|herr HH EH1 AQ
frau F RH AW1|mann M A1 N|kind K I1 N T|kinder K I1 N D AQ|mutter M UH1 T AQ|vater F AA1 T AQ|bruder B RH U1 D AQ|schwester SH V EH1 S T AQ
computer K O0 M P Y U1 T AQ|handy HH EH1 N D I|internet I1 N T AQ N EH0 T|team T I1 M|ok O0 K E1|chor K O1 AQ|christ K RH I1 S T|chaos K A1 O0 S
china CC I1 N A|auto AW1 T O|name N AA1 M AX|nase N AA1 Z AX|rose RH O1 Z AX|vase V AA1 Z AX|musik M U0 Z I1 K|politik P O0 L I0 T I1 K|technik T EH1 CC N I0 K
sport SH P O1 AQ T|stadt SH T A1 T|straße SH T RH AA1 S AX|schule SH U1 L AX|freund F RH OY1 N T|freunde F RH OY1 N D AX|danke D A1 N K AX|bitte B I1 T AX
hallo HH A0 L O1|tschüss CH YH1 S|guten G U1 T AX N|morgen M O1 AQ G AX N|abend AA1 B AX N T|nacht N A1 X T|gute G U1 T AX|zwei TS V AY1|drei D RH AY1
"""
DICT_DE: dict[str, str] = {}
for _line in _DICT_SRC.strip().splitlines():
    for _entry in _line.split("|"):
        _w, _, _p = _entry.strip().partition(" ")
        if _w:
            DICT_DE[_w] = _p.strip()

FUNC_DE = set("""der die das den dem des ein eine einen einem einer und oder aber ist bin bist sind war hat ich du er sie es wir ihr mit von
zu in im an auf aus für bei nach vor um ab als wie was wo wenn dass auch noch nur schon so zum zur vom beim ins aufs fürs mein dein
mich dich sich mir dir uns man doch""".split())

_V = set("aeiouäöüy")
_UNSTRESSED_PREFIX = ("be", "ge", "ver", "zer", "ent", "emp", "er")
_STRESS_SUFFIX = ("ieren", "ion", "tät", "ei", "ik", "ur", "ine", "ell", "ant", "ismus", "ist")
_SHORT_CLUSTER = ("ck", "tz", "sch", "ng", "ss")


def number_words_de(n: int) -> list[str]:
    """German number words: one compound token per group (einundzwanzig; eintausend, zweihundertvierunddreißig)."""
    def below(m: int) -> str:
        if m == 0:
            return ""
        h, r = divmod(m, 100)
        out = ""
        if h:
            out = ("ein" if h == 1 else below_unit(h)) + "hundert"
        if r:
            out += below100(r)
        return out

    def below_unit(u: int) -> str:
        return ["", "ein", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun"][u]

    def below100(r: int) -> str:
        if r < 10:
            return "eins" if r == 1 else below_unit(r)
        if r == 10:
            return "zehn"
        if r == 11:
            return "elf"
        if r == 12:
            return "zwölf"
        if r < 20:
            return {13: "dreizehn", 16: "sechzehn", 17: "siebzehn"}.get(r, below_unit(r - 10) + "zehn")
        t, u = divmod(r, 10)
        ten = ["", "", "zwanzig", "dreißig", "vierzig", "fünfzig", "sechzig", "siebzig", "achtzig", "neunzig"][t]
        return ten if u == 0 else below_unit(u) + "und" + ten

    if n == 0:
        return ["null"]
    out: list[str] = []
    m, r = divmod(n, 1_000_000)
    if m:
        out += (["eine", "Million"] if m == 1 else [below(m), "Millionen"])
    k, r = divmod(r, 1000)
    if k:
        out.append(("ein" if k == 1 else below(k).replace("eins", "ein")) + "tausend")
    if r:
        out.append(below(r).replace("einsund", "einund") if r % 100 != 1 or r < 100 else below(r))
    out = [("ein" if w == "eins" and len(out) > 1 else w) for w in out]
    return [w if w in ("Million", "Millionen") else w.lower() for w in out]


def _num_compound(w: str) -> list[tuple[str, int]] | None:
    """Compound of number atoms: the stress is on the tens after 'und', else on the first atom (zweihundert)."""
    if not _NUM_RE.match(w) or w in DICT_DE or w in NUM_DE:
        return None
    atoms = re.findall("|".join(sorted(NUM_DE, key=len, reverse=True)), w)
    pos = max((i for i, a in enumerate(atoms) if i and atoms[i - 1] == "und"), default=0)
    out: list[tuple[str, int]] = []
    for i, a in enumerate(atoms):
        ph = _parse(NUM_DE[a])
        vows = [j for j, (p, _) in enumerate(ph) if p in VOWEL_PH]
        keep = vows[0] if vows else -1
        out += [(p, 1 if (i == pos and j == keep) else 0) for j, (p, _) in enumerate(ph)]
    return out


_NO_PREFIX = ("erde", "ernst", "erst", "berlin", "bern", "berg", "gerade", "gener", "german", "gerät", "geist", "gelb", "gemein")


def _syllable_split_prefix(w: str) -> int:
    """Number of letters of an unstressed prefix (be- ge- ver- ...), 0 if none."""
    if w.startswith(_NO_PREFIX):
        return 0
    for p in sorted(_UNSTRESSED_PREFIX, key=len, reverse=True):
        if w.startswith(p) and len(w) > len(p) + 2 and (w[len(p)] in "bcdfghjklmnpqrstvwxz" or p in ("er", "ent")):
            if p == "ge" and w[2:4] in ("ni", "no"):
                continue
            return len(p)
    return 0


def _units(w: str) -> list[tuple[str, str]]:
    """Letters -> units (kind 'v' vowel or 'c' consonant, text)."""
    out: list[tuple[str, str]] = []
    i, n = 0, len(w)
    while i < n:
        s = w[i:]
        if s.startswith(("tsch", "sch", "chs", "ch", "ck", "ph", "pf", "qu", "ng", "nk", "tz", "th", "dt", "ss")):
            for t in ("tsch", "sch", "chs", "ch", "ck", "ph", "pf", "qu", "ng", "nk", "tz", "th", "dt", "ss"):
                if s.startswith(t):
                    out.append(("c", t)); i += len(t); break
            continue
        if s[:2] in ("ie", "ei", "ey", "ai", "au", "eu", "äu", "oi", "aa", "ee", "oo", "ui"):
            out.append(("v", s[:2])); i += 2; continue
        if w[i] in _V:
            out.append(("v", w[i])); i += 1; continue
        if w[i] == "ß":
            out.append(("c", "ß")); i += 1; continue
        if i + 1 < n and w[i] == w[i + 1] and w[i] not in _V:
            out.append(("c", w[i] * 2)); i += 2; continue
        out.append(("c", w[i])); i += 1
    return out


def g2p_de(word: str) -> list[tuple[str, int]]:
    w = word.lower().replace("’", "'")
    if w in DICT_DE:
        return _parse(DICT_DE[w])
    nc = _num_compound(w)
    if nc:
        return nc
    w = re.sub(r"[^a-zäöüyß]", "", w).replace("tion", "tsjon")
    if not w:
        return []
    u = _units(w)
    n = len(u)
    pref = _syllable_split_prefix(w)
    # nuclei and stress
    nuc = [i for i, (k, _) in enumerate(u) if k == "v"]
    if not nuc:
        nuc = []
    offs, pos = [], 0
    for _, t in u:
        offs.append(pos); pos += len(t)
    stressed = nuc[0] if nuc else -1
    if pref:
        stressed = next((i for i in nuc if offs[i] >= pref), stressed)
    if w.endswith("tsjon") and len(nuc) > 1:
        stressed = nuc[-1]
    for suf in ("ieren", "ierte", "iert", "tät", "ismus"):
        if w.endswith(suf) and len(nuc) > 1:
            stressed = next(i for i in nuc if offs[i] >= len(w) - len(suf) - (1 if suf == "ismus" else 0) - (1 if suf.startswith("ier") else 0))
            break
    else:
        if w.endswith(("ei", "ik")) and len(nuc) > 1 and not w.endswith(("rei", "ikei")) or w.endswith("ei") and len(nuc) > 1:
            stressed = nuc[-1]
    out: list[tuple[str, int]] = []

    def cons_after(i: int) -> list[str]:
        k = []
        j = i + 1
        while j < n and u[j][0] == "c":
            k.append(u[j][1]); j += 1
        return k

    def vowel(i: int) -> str | None:
        t = u[i][1]
        st = i == stressed
        aft = cons_after(i)
        nxt_vowel = i + 1 < n and u[i + 1][0] == "v"
        silent_h = bool(aft) and aft[0] == "h" and (len(aft) == 1 or u[i + 2][0] == "c") and not nxt_vowel
        weight = 0
        for c in (aft[1:] if silent_h else aft):
            weight += 2 if c in _SHORT_CLUSTER or (len(c) == 2 and c[0] == c[1]) or (c == "ch" and t not in ("u", "ü")) else 1
        long = silent_h or t in ("ie", "aa", "ee", "oo") or (st and weight <= 1)
        if t == "ei" or t == "ey" or t == "ai":
            return "AY"
        if t == "au":
            return "AW"
        if t in ("eu", "äu"):
            return "OY"
        if t == "ui":
            return "UH"
        if t in ("ie",):
            return "I"
        if not st:
            # unstressed: schwa for e, lax otherwise
            if t == "e" or t == "ee":
                return "AX"
            long = False
        base = t[0]
        tbl = {"a": ("AA", "A"), "e": ("E", "EH"), "i": ("I", "IH"), "o": ("O", "AO"), "u": ("U", "UH"),
               "ä": ("EH", "EH"), "ö": ("EU", "OE"), "ü": ("YY", "YH"), "y": ("YY", "YH")}
        return tbl[base][0 if long else 1]

    for i, (k, t) in enumerate(u):
        j0 = i - 1
        while j0 >= 0 and u[j0][1] == "h":
            j0 -= 1
        prev_v = j0 >= 0 and u[j0][0] == "v"
        nxt = u[i + 1] if i + 1 < n else ("", "")
        nxt2 = u[i + 2] if i + 2 < n else ("", "")
        word_end = i == n - 1
        if k == "v":
            ph = vowel(i)
            if ph is None:
                continue
            # final -er, and unstressed -er before a consonant (Götterfunken, Eltern, gestern): ɐ
            if t == "e" and nxt[1] == "r" and (i + 2 >= n or offs[i] + 2 == pref or u[i + 2][0] == "c") and i != stressed:
                out.append(("AQ", 0)); u[i + 1] = ("x", "r"); continue
            out.append((ph, 1 if i == stressed else 0)); continue
        if k == "x":
            continue
        # consonants
        at_start = i == 0
        after_v = prev_v
        before_v = nxt[0] == "v"
        if t == "tsch":
            out.append(("CH", 0)); continue
        if t == "sch":
            out.append(("SH", 0)); continue
        if t == "chs":
            out += [("K", 0), ("S", 0)]; continue
        if t == "ch":
            pv = u[i - 1][1] if i > 0 else ""
            if pv and pv[-1] in "aou" or pv in ("au",):
                out.append(("X", 0))
            elif at_start and nxt[1] in ("a", "o", "u", "r", "l"):
                out.append(("K", 0))
            else:
                out.append(("CC", 0))
            continue
        if t in ("ck",):
            out.append(("K", 0)); continue
        if t in ("ph",):
            out.append(("F", 0)); continue
        if t == "pf":
            out += [("P", 0), ("F", 0)]; continue
        if t == "qu":
            out += [("K", 0), ("V", 0)]; continue
        if t == "ng":
            out.append(("NG", 0)); continue
        if t == "nk":
            out += [("NG", 0), ("K", 0)]; continue
        if t in ("tz",):
            out.append(("TS", 0)); continue
        if t in ("th", "dt"):
            out.append(("T", 0)); continue
        if t in ("ss", "ß"):
            out.append(("S", 0)); continue
        if t == "c":
            out.append(("TS" if nxt[1] in ("e", "i", "ä") else "K", 0)); continue
        if t == "h":
            if not after_v and before_v:
                out.append(("HH", 0))
            continue
        if t == "s":
            if nxt[1] in ("p", "t") and (at_start or i == pref_cons_index(u, pref)):
                out.append(("SH", 0)); continue
            out.append(("Z" if before_v else "S", 0)); continue
        if t == "z":
            out.append(("TS", 0)); continue
        if t == "w":
            out.append(("V", 0)); continue
        if t == "v":
            out.append(("F" if at_start or not before_v else "V", 0)); continue
        if t == "j":
            out.append(("Y", 0)); continue
        if t == "x":
            out += [("K", 0), ("S", 0)]; continue
        if t == "q":
            out.append(("K", 0)); continue
        if t == "r" or t == "rr":
            if before_v:
                out.append(("RH", 0))
            elif after_v:
                out.append(("AQ", 0))
            else:
                out.append(("RH", 0))
            continue
        if t in ("b", "d", "g", "bb", "dd", "gg"):
            b = t[0]
            devoice = word_end or (nxt[0] == "c" and nxt[1] not in ("l", "r") and not before_v)
            m = {"b": ("B", "P"), "d": ("D", "T"), "g": ("G", "K")}[b]
            out.append((m[1 if devoice else 0], 0)); continue
        if t == "k" or t == "kk":
            out.append(("K", 0)); continue
        simple = {"f": "F", "l": "L", "m": "M", "n": "N", "p": "P", "t": "T", "y": "Y"}
        c = t[0]
        if c in simple:
            out.append((simple[c], 0))
    out = _post(out, w)
    return out


def pref_cons_index(u, pref):
    """Index of the unit starting right after an unstressed prefix (sp / st there is also [ʃp] / [ʃt])."""
    if not pref:
        return -1
    n = 0
    for i, (_, t) in enumerate(u):
        if n == pref:
            return i
        n += len(t)
    return -1


def _post(ph: list[tuple[str, int]], w: str) -> list[tuple[str, int]]:
    """Endings: -en -> AX N, -el -> AX L, -em -> AX M, -ig -> IH CC, final -e AX."""
    out = list(ph)
    # unstressed -en / -el / -em / -es / -et / -ern with a lax or schwa vowel: reduce to schwa
    for j in range(len(out) - 1):
        p, st = out[j]
        if p in ("EH", "AX") and st == 0 and j + 1 < len(out) and out[j + 1][0] in ("N", "L", "M", "S", "T") and \
                all(q[0] not in VOWEL_PH for q in out[j + 2:]):
            out[j] = ("AX", 0)
    for j in range(1, len(out) - 1):
        if out[j][0] == "K" and out[j + 1][0] == "K" and out[j - 1][0] in ("IH", "I"):
            out[j] = ("CC", 0)
    if w.endswith("ig") and len(out) > 2 and out[-1][0] == "K" and out[-2][0] in ("IH", "I") and out[-2][1] == 0:
        out[-1] = ("CC", 0)
        out[-2] = ("IH", 0)
    if w.endswith("lich") and out[-1][0] == "CC":
        pass
    return out


def word_de(tok: str, single: bool) -> list[dict]:
    low = tok.lower()
    if len(low) == 1 and low.isalpha() and low in LETTERS_DE and (single or tok.isupper()):
        return [{"ph": _parse(LETTERS_DE[low]), "letter": True}]
    if tok.isupper() and 2 <= len(tok) <= 5 and low not in DICT_DE and not any(c in "AEIOU" for c in tok[1:2]) and \
            not re.search("[AEIOUÄÖÜ]", tok):
        return [{"ph": _parse(LETTERS_DE[ch]), "letter": True} for ch in low if ch in LETTERS_DE]
    ph = g2p_de(low)
    if not ph:
        return []
    w = {"ph": ph, "letter": False}
    if low in FUNC_DE and not single:
        w["ph"] = [(p, 0) for p, _ in ph]
        w["func"] = True
        w["strong"] = ph
    return [w]


def connect_de(words: list[dict], link: bool = True) -> None:
    """A function word stranded at the end of a phrase keeps its accent."""
    real = [w for w in words if w.get("ph")]
    if real and real[-1].get("func"):
        real[-1]["ph"] = real[-1].get("strong", real[-1]["ph"])
        real[-1]["func"] = False
