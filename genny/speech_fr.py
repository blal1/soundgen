"""French text front-end for the speech synthesizer (lang="fr").

Text -> (phoneme, stress) lists, the same shape the English and Spanish front-ends produce:
  * DICT_FR: words the spelling rules get wrong (irregular words, pronounced final consonants, numbers);
  * g2p_fr: spelling rules (nasal vowels, silent final letters and -ent / -es, eau / ou / oi / eu, ill, gn,
    c / g before e i y, s between vowels, -tion, schwa), the accent on the last full vowel of the word;
  * FUNC_FR: unstressed function words; LIAISON_FR: words whose silent final consonant is said before a vowel
    (les amis = L E Z A M I, c'est un = S EH T IN, on a = ON N A).
Phonemes: the shared inventory plus the French vowels YY (u of "lune"), EU (deux), OE (peur), the nasal
vowels AN (an/en), ON (on), IN (in/un), the glide UY (huit) and RH (uvular r).
"""
from __future__ import annotations

import re

VOWELS = set("aeiouyàâäéèêëîïôöùûüœæ")
VOWEL_PH = {"A", "E", "EH", "I", "O", "AO", "U", "YY", "EU", "OE", "AX", "AN", "ON", "IN"}

LETTERS_FR = {
    "a": "A1", "b": "B E1", "c": "S E1", "d": "D E1", "e": "EU1", "f": "EH1 F", "g": "ZH E1", "h": "A1 SH",
    "i": "I1", "j": "ZH I1", "k": "K A1", "l": "EH1 L", "m": "EH1 M", "n": "EH1 N", "o": "O1", "p": "P E1",
    "q": "K YY1", "r": "EH1 RH", "s": "EH1 S", "t": "T E1", "u": "YY1", "v": "V E1",
    "w": "D U1 B L AX0 V E1", "x": "I1 K S", "y": "I0 G RH EH1 K", "z": "Z EH1 D",
}

# word PHONEMES (stress digit on vowels); "|" separates entries
_DICT_FR_SRC = """
le L AX1|de D AX1|je ZH AX1|me M AX1|te T AX1|se S AX1|ne N AX1|que K AX1|ce S AX1|les L E1|des D E1|mes M E1
tes T E1|ses S E1|ces S E1|et E1|est EH1|es EH1|eu YY1|eux EU1|y I1|a A1|à A1|où U1|ou U1|au O1|aux O1
il I1 L|ils I1 L|elle EH1 L|elles EH1 L|on ON1|en AN1|un IN1|une YY1 N|nous N U1|vous V U1|dans D AN1
sans S AN1|avec A0 V EH1 K|pour P U1 RH|par P A1 RH|sur S YY1 RH|chez SH E1|mais M EH1|plus P L YY1
tous T U1 S|fils F I1 S|bus B YY1 S|bonus B O0 N YY1 S|virus V I0 RH YY1 S|ours U1 RH S|os AO1 S|boss B AO1 S
mer M EH1 RH|fer F EH1 RH|cher SH EH1 RH|hier Y EH1 RH|fier F Y EH1 RH|hiver I0 V EH1 RH|enfer AN0 F EH1 RH
super S YY0 P EH1 RH|laser L A0 Z EH1 RH|amer A0 M EH1 RH|ver V EH1 RH|vers V EH1 RH
femme F A1 M|femmes F A1 M|ennemi EH0 N M I1|ennemis EH0 N M I1|ville V I1 L|villes V I1 L|mille M I1 L
tranquille T RH AN0 K I1 L|monsieur M AX0 S Y EU1|madame M A0 D A1 M|oui W I1|second S AX0 G ON1
seconde S AX0 G ON1 D|aujourd'hui O0 ZH U0 RH D UY0 I1|pays P EH0 I1|examen EH0 G Z A0 M IN1
album A0 L B AO1 M|maximum M A0 K S I0 M AO1 M|minimum M I0 N I0 M AO1 M|zombie Z ON0 B I1|écho E0 K O1
chaos K A0 O1|technique T EH0 K N I1 K|orchestre AO0 RH K EH1 S T RH|chorale K AO0 RH A1 L
gens ZH AN1|temps T AN1|doigt D W A1|oignon AO0 N Y ON1|vient V Y IN1|tient T Y IN1|revient RH AX0 V Y IN1
devient D AX0 V Y IN1|bien B Y IN1|rien RH Y IN1|chien SH Y IN1|août U1 T|sept S EH1 T|huit UY I1 T
six S I1 S|dix D I1 S|vingt V IN1|vingts V IN1|vingt+ V IN1 T|cent S AN1|cents S AN1|neuf N OE1 F
cinq S IN1 K|deux D EU1|trois T RH W A1|quatre K A1 T RH|onze ON1 Z|douze D U1 Z|treize T RH EH1 Z
quatorze K A0 T AO1 RH Z|quinze K IN1 Z|seize S EH1 Z|zéro Z E0 RH O1|million M I0 L Y ON1
millions M I0 L Y ON1|soixante S W A0 S AN1 T|trente T RH AN1 T|quarante K A0 RH AN1 T
cinquante S IN0 K AN1 T|jeu ZH EU1|jeux ZH EU1|niveau N I0 V O1|vie V I1|gagné G A0 N Y E1|perdu P EH0 RH D YY1
fin F IN1|faim F IN1|bonjour B ON0 ZH U1 RH|bonsoir B ON0 S W A1 RH|merci M EH0 RH S I1|pied P Y E1
clef K L E1|clé K L E1|sud S YY1 D|ouest W EH1 S T|est-ce EH1 S|club K L OE1 B|net N EH1 T|but B YY1 T
fait F EH1|faits F EH1|août U1|œil OE1 Y|yeux Y EU1|oeil OE1 Y|sœur S OE1 RH|soeur S OE1 RH|cœur K OE1 RH
coeur K OE1 RH|œuf OE1 F|oeuf OE1 F|monstre M ON1 S T RH|dragon D RH A0 G ON1|tchao T SH A1 O0
"""
DICT_FR: dict[str, str] = {}
for _line in _DICT_FR_SRC.strip().splitlines():
    for _entry in _line.split("|"):
        _w, _, _p = _entry.strip().partition(" ")
        if _w:
            DICT_FR[_w] = _p.strip()
# extra irregular words: no stress digit = accent on the last full vowel
_EXTRA_FR_SRC = """
messieurs M EH S Y EU|mademoiselle M A D M W A Z EH L|mesdames M EH D A M|mesdemoiselles M EH D M W A Z EH L|bonhomme B AO N AO M|gentilhomme ZH AN T I Y AO M
ciel S Y EH L|miel M Y EH L|fiel F Y EH L|ciels S Y EH L|poêle P W A L|moelle M W A L|poil P W A L|poids P W A|paysage P EH I Z A ZH|paysan P EH I Z AN
abbaye A B EH I|ennui AN N UY I|ennuyer AN N UY I Y E|emmener AN M AX N E|emmêler AN M EH L E|ennoblir AN N O B L I RH|solennel S O L A N EH L|solennelle S O L A N EH L
fermement F EH RH M A M AN|nouveau N U V O|nouvel N U V EH L|beau B O|bel B EH L|vieux V Y EU|vieil V Y EH Y|fou F U|fol F AO L|mou M U|mol M AO L|hélas E L A S
cerf S EH RH|nerf N EH RH|chef SH EH F|bref B RH EH F|cerfs S EH RH|nerfs N EH RH|boeuf B OE F|boeufs B EU|œufs EU|oeufs EU|bœuf B OE F|bœufs B EU|neufs N OE F
secondaire S AX G ON D EH RH|seconder S AX G ON D E|ananas A N A N A|tennis T EH N I S|express EH K S P RH EH S|stress S T RH EH S|gars G A|corps K AO RH|plomb P L ON
legs L EH G|lacs L A K|mœurs M OE RH S|moeurs M OE RH S|tabac T A B A|estomac EH S T O M A|porc P AO RH|croc K RH O|marc M A RH|clerc K L EH RH|donc D ON K|coq K AO K
ski S K I|skis S K I|short SH AO RH T|sandwich S AN D W I SH|week W I K|football F U T B O L|jean ZH I N|jeans ZH I N S|parking P A RH K I N G|camping K AN P I N G|shopping SH AO P I N G
marketing M A RH K EH T I N G|jogging ZH AO G I N G|email I M EH L|mail M EH L|wifi W I F I|internet IN T EH RH N EH T|web W EH B|weekend W I K EH N D|ok O K EH|bravo B RH A V O
exact EH G Z A K T|exacte EH G Z A K T|direct D I RH EH K T|directe D I RH EH K T|correct K AO RH EH K T|correcte K AO RH EH K T|respect RH EH S P EH|suspect S YY S P EH|aspect A S P EH
intact IN T A K T|contact K ON T A K T|tact T A K T|pact P A K T|strict S T RH I K T|district D I S T RH I K T|abrupt A B RH YY P T|concept K ON S EH P T|prompt P RH ON|sceptique S EH P T I K
cet S EH T|cette S EH T|cap K A P|stop S T AO P|top T AO P|flop F L AO P|pop P AO P|clip K L I P|trip T RH I P|slip S L I P|hop AO P|shop SH AO P|jeep ZH I P|handicap AN D I K A P|laptop L A P T AO P
step S T EH P|ketchup K EH T SH AX P|lord L AO RH D|nord N AO RH|stand S T AN D|raid RH EH D|pad P A D|alfred A L F RH EH D|david D A V I D|madrid M A D RH I D
gaz G A Z|fez F EH Z|quiz K W I Z|jazz ZH A Z|blitz B L I T S|riz RH I|nez N E|assez A S E|index IN D EH K S|phénix F E N I K S|lynx L IN K S|latex L A T EH K S|silex S I L EH K S|box B AO K S|fax F A K S
mars M A RH S|maïs M A I S|lys L I S|sens S AN S|cactus K A K T YY S|lapsus L A P S YY S|focus F O K YY S|autobus O T O B YY S|gratis G RH A T I S|métis M E T I S|oasis O A Z I S
jadis ZH A D I S|as A S|atlas A T L A S|iris I RH I S|bis B I S|jésus ZH E Z YY|vénus V E N YY S|thomas T O M A|alors A L AO RH|hamster A M S T EH RH|éther E T EH RH|cancer K AN S EH RH
révolver RH E V AO L V EH RH|poker P O K EH RH|joker ZH O K EH RH|leader L I D EU RH|cutter K OE T EU RH|starter S T A RH T EU RH|sweater S W I T EU RH|bulldozer B U L D O Z EU RH
deuxième D EU Z Y EH M|sixième S I Z Y EH M|dixième D I Z Y EH M|neuvième N OE V Y EH M|septième S EH T Y EH M|huitième UY I T Y EH M|onzième ON Z Y EH M|cinquième S IN K Y EH M|vingtième V IN T Y EH M
centième S AN T Y EH M|millième M I L Y EH M|premier P RH AX M Y E|première P RH AX M Y EH RH|dernier D EH RH N Y E|dernière D EH RH N Y EH RH|milliard M I L Y A RH|milliards M I L Y A RH|billion B I L Y ON
village V I L A ZH|villa V I L A|civil S I V I L|civile S I V I L|fil F I L|outil U T I|persil P EH RH S I|subtil S YY B T I L|gentil ZH AN T I|exil EH G Z I L|avril A V RH I L|lille L I L
camille K A M I Y|achille A SH I L|bacille B A S I L|distille D I S T I L|oscille O S I L|vacille V A S I L|scintille S IN T I Y|pupille P YY P I Y|imbécile IN B E S I L|tranquillement T RH AN K I L M AN
chorus K O RH YY S|choeur K OE RH|chœur K OE RH|choeurs K OE RH|chœurs K OE RH|chlore K L AO RH|chrome K RH O M|chrétien K RH E T Y IN|chrétienne K RH E T Y EH N|christ K RH I S T|christophe K RH I S T AO F|chrysanthème K RH I Z AN T EH M
chronique K RH O N I K|chronomètre K RH O N O M EH T RH|chronologie K RH O N O L O ZH I|archéologie A RH K E O L O ZH I|archange A RH K AN ZH|psychologie P S I K O L O ZH I|psychique P S I SH I K
orchidée AO RH K I D E|choral K O RH A L|chrono K RH O N O|anarchie A N A RH SH I|monarchie M O N A RH SH I|catéchisme K A T E SH I S M|arachide A RH A SH I D|archaïque A RH K A I K|eucharistie EU K A RH I S T I|technologie T EH K N O L O ZH I
inertie I N EH RH S I|démocratie D E M O K RH A S I|aristocratie A RH I S T O K RH A S I|bureaucratie B YY RH O K RH A S I|diplomatie D I P L O M A S I|minutie M I N YY S I|péripétie P E RH I P E S I|prophétie P RH O F E S I|suprématie S YY P RH E M A S I
amitié A M I T Y E|pitié P I T Y E|moitié M W A T Y E|ambitieux AN B I S Y EU|ambitieuse AN B I S Y EU Z|ambition AN B I S Y ON|patient P A S Y AN|patiente P A S Y AN T|patience P A S Y AN S|impatient IN P A S Y AN|quotient K O S Y AN
client K L I Y AN|cliente K L I Y AN T|orient O RH Y AN|ingrédient IN G RH E D Y AN|expédient EH K S P E D Y AN|conscient K ON S Y AN|science S Y AN S|conscience K ON S Y AN S|essentiel EH S AN S Y EH L|spatial S P A S Y A L|initial I N I S Y A L
stagnant S T A G N AN|stagner S T A G N E|diagnostic D Y A G N O S T I K|gnome G N O M|gnou G N U|agnostique A G N O S T I K|ignition I G N I S Y ON|magnum M A G N AO M|gnocchi N Y AO K I
aquarium A K W A RH Y AO M|équateur E K W A T EU RH|équation E K W A S Y ON|square S K W A RH|quartz K W A RH T S|quasi K A Z I|quatuor K W A T YY O RH|aquatique A K W A T I K|équestre E K W EH S T RH|squale S K W A L|quark K W A RH K|quad K W A D
forum F O RH AO M|rhum RH AO M|médium M E D Y AO M|podium P O D Y AO M|stadium S T A D Y AO M|muséum M YY Z E AO M|référendum RH E F E RH IN D AO M|quantum K W AN T AO M|sérum S E RH AO M|premium P RH E M Y AO M|opium O P Y AO M
géranium ZH E RH A N Y AO M|uranium YY RH A N Y AO M|sodium S O D Y AO M|calcium K A L S Y AO M|magnésium M A N Y E Z Y AO M|potassium P O T A S Y AO M|aluminium A L YY M I N Y AO M|pyjama P I ZH A M A|pensum P IN S AO M
pizza P I D Z A|pizzeria P I D Z E RH Y A|kiwi K I W I|bridge B RH I D ZH|yacht Y AO T|yaourt Y A U RH T|yoga Y O G A|yogourt Y O G U RH T|yo-yo Y O Y O|yéti Y E T I|yen Y EH N|yiddish Y I D I SH|yankee Y AN K I|yourte Y U RH T|yucca Y YY K A
wagon V A G ON|whisky W I S K I|western W EH S T EH RH N|watt W A T|wallon V A L ON|walkman W O K M A N|zoo Z O O|zen Z EH N|zapper Z A P E|zapping Z A P I N G
lundi L IN D I|mardi M A RH D I|mercredi M EH RH K RH AX D I|jeudi ZH EU D I|vendredi V AN D RH AX D I|samedi S A M D I|dimanche D I M AN SH
janvier ZH AN V Y E|février F E V RH Y E|mai M EH|juin ZH UY IN|juillet ZH UY I Y EH|septembre S EH P T AN B RH|octobre AO K T O B RH|novembre N O V AN B RH|décembre D E S AN B RH
printemps P RH IN T AN|été E T E|automne O T AO N|automnal O T O N A L|condamner K ON D A N E|damner D A N E|indemne IN D EH M N|calomnie K A L AO M N I|solennité S O L A N I T E
poisson P W A S ON|poison P W A Z ON|désert D E Z EH RH|dessert D EH S EH RH|désastre D E Z A S T RH|rasoir RH A Z W A RH|chaise SH EH Z|fraise F RH EH Z|français F RH AN S EH|anglais AN G L EH|japonais ZH A P O N EH|chinois SH I N W A|danois D A N W A
solde S AO L D|alcool A L K AO L|alcools A L K AO L|coïncidence K O IN S I D AN S|aéroport A E RH O P AO RH|aéro A E RH O|héros E RH O|héroïne E RH O I N|héroïque E RH O I K|héroïsme E RH O I S M
montre M ON T RH|compte K ON T|comte K ON T|conte K ON T|dompter D ON T E|exempt EH G Z AN|exemple EH G Z AN P L|exemplaire EH G Z AN P L EH RH
exercice EH G Z EH RH S I S|exister EH G Z I S T E|existe EH G Z I S T|exode EH G Z O D|exotique EH G Z O T I K|exagérer EH G Z A ZH E RH E|exaspérer EH G Z A S P E RH E|exhaler EH G Z A L E|exhiber EH G Z I B E|exécuter EH G Z E K YY T E
excellent EH K S EH L AN|excellence EH K S EH L AN S|excès EH K S EH|excuse EH K S K YY Z|excuser EH K S K YY Z E|expert EH K S P EH RH|extra EH K S T RH A|extrême EH K S T RH EH M|taxi T A K S I|texte T EH K S T|sexe S EH K S|boxe B AO K S|fixe F I K S|maxi M A K S I|luxe L YY K S|axe A K S
entretien AN T RH AX T Y IN|soutien S U T Y IN|maintien M IN T Y IN|lien L Y IN|tandem T AN D EH M|item I T EH M|requiem RH E K W I EH M|opus O P YY S|sinus S I N YY S|cirrus S I RH YY S|rhinocéros RH I N O S E RH O S
aïe A Y|aie A Y|oups U P S|chut SH YY T|miam M Y A M
"""
for _line in _EXTRA_FR_SRC.strip().splitlines():
    for _entry in _line.split("|"):
        _w, _, _p = _entry.strip().partition(" ")
        if _w and _w not in DICT_FR:
            _t = _p.split()
            _last = max((j for j, x in enumerate(_t) if x in VOWEL_PH and x != "AX"), default=-1)
            DICT_FR[_w] = " ".join(f"{x}1" if j == _last else x for j, x in enumerate(_t))


# aspirated h and other disjunctive initials: no liaison and no elision before them
_H_BASE = """hâbleur hache haddock hagard haie haillon haine haïr haïssable hâle hâler haleter hall halle hallebarde halo halte
hamac hameau hamster hanap hanche handball handicap handicaper hangar hanneton hanse hanter happening happer hara-kiri
harangue haras harasser harceler hardes hardi harem hareng hargne haricot haridelle harnais harpe harpie harpon hasard
haschich hâte hauban haut havane hâve havre havresac hayon heaume héler hennir héraut hère hérisser hernie héron herse
hêtre heurt hibou hic hideux hile hippie hisser hobby hobereau hocher hockey hold-up holding homard home hongre hongrois
honnir honte hoquet horde horion hors hotte houblon houe houille houle houlette houppe houppelande houspiller housse houx
hublot huche huer huguenot hulotte humer hune huppe hure hurler hussard hutte hamburger hampe heurter hideur hiérarchie
huard huron husky hérisson hurlement hululer hanté hâbler hasch hamburgers handicapé hall héros hautain hautement hauteur
hérauts huit onze oui ouistiti ouate ouais ouragan yacht yaourt yoga yogourt yéti yen yiddish yankee yourte yucca yuan yo-yo
york yougoslave youpi youtube week-end""".split()
H_ASPIRE: set[str] = set()
for _h in _H_BASE:
    H_ASPIRE.add(_h)
    if _h.endswith("er") and len(_h) > 4 and _h[0] in "hy":
        for _s in ("e", "es", "ent", "é", "ée", "és", "ées", "ez", "ons", "ant", "era", "erai", "ait", "ais"):
            H_ASPIRE.add(_h[:-2] + _s)
H_PREFIX = ("huit", "onz", "ouist")       # huitième, huitaine, onzième...
_AFTER_NUM = {"dix", "vingt", "vingt+", "soixante", "trente", "quarante", "cinquante", "quatre"}   # dix-huit: liaison made


def is_h_aspire(w: str) -> bool:
    """h aspiré or another word that blocks liaison and elision, also in its plural / feminine / suffixed forms."""
    w = w.lower().replace("’", "'")
    if w in H_ASPIRE or w.startswith(H_PREFIX):
        return True
    cuts = [w[:-1]] if w.endswith(("s", "x", "e")) else []
    cuts += [w[:-2]] if w.endswith("es") else []
    return len(w) > 3 and any(c in H_ASPIRE for c in cuts)

# unstressed words that lean on the next one (articles, clitics, prepositions, conjunctions, possessives)
FUNC_FR = set("""le la les l de du des d un une au aux à en et ou mais ni que qu qui ne n se s ce c je j me m te t
il ils elle elles on nous vous leur leurs mon ma mes ton ta tes son sa ses notre votre nos vos cet cette ces y
dans sur sous par pour avec sans chez est""".split())

# words whose silent final consonant is said before a vowel; the letter gives the consonant
LIAISON_FR = set("""les des mes tes ses ces nos vos leurs aux un deux trois six dix nous vous ils elles on en dans
chez sans sous très plus moins tout quand dont est c'est sont ont mon ton son aucun petit petits grand grands gros
bon bien rien vingt vingts cent cents""".split())
# adjectives that liaise only before the noun they modify (after a determiner, an adverb or at the start)
_ADJ_LIAISON = {"petit", "petits", "grand", "grands", "gros", "bon", "aucun", "bien", "rien"}
_DET = set("""un une le la les des mes tes ses ces mon ton son ma ta sa notre votre leur nos vos leurs ce cet cette quel quelle tout tous
très si trop plus moins fort aussi assez pas ne""".split())
_NO_LIAISON_AFTER = {"et"}                  # never after et
_DENASAL = {"bon": "AO", "mon": "AO", "ton": "AO", "son": "AO"}          # bon ami = B AO N A M I
_V_FOR_F = {"ans", "an", "heures", "heure", "hommes", "homme", "enfants", "amis", "ami", "œufs"}   # neuf ans = N OE V A N
_LIAISON_PH = {"s": "Z", "x": "Z", "z": "Z", "t": "T", "d": "T", "n": "N"}

# -ent words that are not a silent verb ending
_TIEN_VERB = re.compile(r"tien(t|s|ne|nes|nent|nt)$")      # retient, soutiens: t, not s
_AN_TIENT = {"patient", "patients", "impatient", "quotient"}
_ENT_KEEP = set("""client orient ingrédient expédient conscient efficient quotient souvent content accident argent présent parent talent serpent urgent client patient agent absent
récent différent excellent évident intelligent prudent violent président continent innocent comment moment vent
dent cent lent sent ent régiment équivalent adolescent""".split())

_ONES_FR = ("zéro un deux trois quatre cinq six sept huit neuf dix onze douze treize quatorze quinze seize").split()
_TENS_FR = ["", "dix", "vingt", "trente", "quarante", "cinquante", "soixante", "soixante", "quatre", "quatre"]


def number_words_fr(n: int) -> list[str]:
    """French number words, one token per word ('vingt+' = vingt with its t said: vingt-deux)."""
    if n < 17:
        return [_ONES_FR[n]]
    if n < 20:
        return ["dix", _ONES_FR[n - 10]]
    if n < 100:
        t, u = divmod(n, 10)
        if t in (7, 9):                       # soixante-dix.., quatre-vingt-dix..
            head = ["soixante"] if t == 7 else ["quatre", "vingt"]
            rest = number_words_fr(10 + u)
            return head + (["et"] if t == 7 and u == 1 else []) + rest
        if t == 8:
            return ["quatre", "vingts"] if u == 0 else ["quatre", "vingt"] + number_words_fr(u)
        head = ["vingt+" if t == 2 and u else _TENS_FR[t]]
        if u == 0:
            return [_TENS_FR[t]]
        return head + (["et"] if u == 1 else []) + [_ONES_FR[u]]
    if n < 1000:
        h, r = divmod(n, 100)
        head = (["cent"] if h == 1 else [_ONES_FR[h], "cents" if r == 0 else "cent"])
        return head + (number_words_fr(r) if r else [])
    if n < 1_000_000:
        k, r = divmod(n, 1000)
        return ([] if k == 1 else number_words_fr(k)) + ["mille"] + (number_words_fr(r) if r else [])
    m, r = divmod(n, 1_000_000)
    return number_words_fr(m) + ["million" if m == 1 else "millions"] + (number_words_fr(r) if r else [])


def _parse(s: str) -> list[tuple[str, int]]:
    return [(re.sub(r"\d", "", t), int(t[-1]) if t[-1].isdigit() else 0) for t in s.split()]


def _v(c: str) -> bool:
    return c in VOWELS


def _nasal(w: str, j: int) -> bool:
    """The n/m at w[j] closes a nasal vowel: not followed by a vowel or by another n/m."""
    return j < len(w) and w[j] in "nm" and (j + 1 >= len(w) or (not _v(w[j + 1]) and w[j + 1] not in "nmh"))


def _rules(w: str) -> list[str]:
    """Spelling rules for one word (no apostrophe), returns phonemes without stress."""
    n = len(w)
    if w.endswith("emment") and n > 6:                  # fréquemment, évidemment: [amɑ̃]
        return _rules(w[:-6] + "e") + ["A", "M", "AN"]
    out: list[str] = []
    mono = sum(1 for k, c in enumerate(w) if _v(c) and (k == 0 or not _v(w[k - 1]))) <= 1
    # silent endings: verb -ent, plural / feminine -es, mute final e
    end = n
    if n > 4 and w.endswith("ent") and not w.endswith("ment") and w not in _ENT_KEEP and not w.endswith(("vient", "tient")):
        end = n - 3
    elif not mono and w.endswith("es"):
        end = n - 2
    elif not mono and w.endswith("e") and n > 1:
        end = n - 1
    # a silent final consonant stays silent before a plural s / x (enfants, attends, corps)
    fin = n - 2 if n > 2 and w[-1] in "sx" and not _v(w[-2]) else n - 1
    i = 0

    def at(k: int) -> str:
        return w[k] if 0 <= k < n else ""

    while i < end:
        c, s = w[i], w[i:end]
        # ---- vowels
        if s.startswith("eau"):
            out.append("O"); i += 3; continue
        if s.startswith(("aim", "ain", "eim", "ein")) and _nasal(w, i + 2) and i + 3 <= end:
            out.append("IN"); i += 3; continue
        if s.startswith("oin") and _nasal(w, i + 2):
            out += ["W", "IN"]; i += 3; continue
        if s.startswith("ien") and _nasal(w, i + 2) and i > 0:
            rest = w[i + 3:end] if end > i + 3 else ""
            an = rest in ("c", "ce", "ces", "t", "ts") and not (at(i - 1) in "vt" and w not in _AN_TIENT)
            out += ["Y", "AN" if an else "IN"]; i += 3
            if an and rest[:1] == "t":
                i = end
            continue
        if s.startswith(("aill", "eill", "ouill", "euill", "ueill")):
            k = s.index("ill")
            out += {"a": ["A"], "e": ["EH"], "ou": ["U"], "eu": ["OE"], "ue": ["OE"]}[s[:k]]
            out.append("Y"); i += k + 3; continue
        if s in ("ail", "eil") or w[i:] in ("ail", "eil", "aille", "eille"):
            out += (["A"] if c == "a" else ["EH"]) + ["Y"]; i = end; continue
        if s in ("euil", "ueil") or w[i:] in ("euil", "ueil", "euille", "ueille"):
            out += ["OE", "Y"]; i = end; continue
        if s.startswith(("oi", "oî")):
            out += ["W", "A"]
            if at(i + 2) == "y":
                out.append("Y"); i += 1
            i += 2; continue
        if s.startswith("oy") and _v(at(i + 2)):
            out += ["W", "A", "Y"]; i += 2; continue
        if s.startswith(("ou", "où", "oû")):
            out.append("W" if _v(at(i + 2)) and at(i + 2) not in "e" else "U"); i += 2; continue
        if s.startswith(("œu", "oeu", "eu", "eû")):
            k = i + (3 if s.startswith("oeu") else 2)
            rest = w[k:end]
            out.append("EU" if rest in ("", "s", "x", "t") or w[k:] in ("se", "ses", "te", "tes", "x") else "OE")
            i = k; continue
        if c == "œ":
            out.append("OE"); i += 1; continue
        if s.startswith("au"):
            out.append("O"); i += 2; continue
        if s.startswith("ill") and i > 0 and not _v(at(i - 1)):
            out += ["I", "Y"]; i += 3; continue
        if s.startswith(("ai", "aî", "ei")):
            out.append("EH"); i += 2; continue
        if s.startswith("ay"):
            out += ["EH", "Y"] if _v(at(i + 2)) else ["EH", "I"]; i += 2; continue
        if c in "ae" and _nasal(w, i + 1) and i + 1 < end:
            if c == "e" and at(i - 1) == "i" and out and out[-1] in ("I", "Y"):
                out[-1] = "Y"
                out.append("IN")
            else:
                out.append("AN")
            i += 2; continue
        if c == "o" and _nasal(w, i + 1) and i + 1 < end:
            out.append("ON"); i += 2; continue
        if c in "iyu" and _nasal(w, i + 1) and i + 1 < end:
            out.append("IN"); i += 2; continue
        if s.startswith("ui") or s.startswith("uy"):
            out += ["UY", "I"]; i += 2; continue
        if c in "aàâä":
            out.append("A"); i += 1; continue
        if c in "éë" or (c == "e" and w[i:] in ("er", "ez", "ers", "erz") and not mono) or (c == "e" and w[i:] == "ez"):
            out.append("E"); i += 1 if c != "e" else 2; continue
        if c in "èê":
            out.append("EH"); i += 1; continue
        if c in "iîïy":
            if _v(at(i + 1)) and at(i + 1) != "e" or (at(i + 1) == "e" and i + 1 < end - 1):
                out.append("Y" if i > 0 or c == "y" else "I")
            else:
                out.append("I")
            i += 1; continue
        if c in "ôö":
            out.append("O"); i += 1; continue
        if c == "o":
            nx = at(i + 1)
            if i + 1 >= end or nx in "" or (i + 2 >= n and nx in "tsxpd") or w[i + 1:] in ("se", "ses", "ts"):
                out.append("O")
            elif nx and not _v(nx):
                out.append("AO")
            else:
                out.append("O")
            i += 1; continue
        if c in "uùûü":
            out.append("YY"); i += 1; continue
        if c == "e":
            if mono and i + 1 >= end:              # le, de, que
                out.append("AX"); i += 1; continue
            if w[i:] == "et":
                out.append("EH"); i = n; continue
            if at(i + 1) == "x":
                out += ["EH", "G", "Z"] if _v(at(i + 2)) else ["EH", "K", "S"]; i += 2; continue
            c1, c2 = at(i + 1), at(i + 2)
            closed = (c1 and not _v(c1) and (i + 2 >= end and c1 not in "sxtzdgp")) or \
                     (c1 and c2 and not _v(c1) and not _v(c2) and not (c2 in "rl" and c1 in "bcdfgkptv") and c1 != "h")
            out.append("EH" if closed or (c1 == c2 and c1 and not _v(c1)) else "AX")
            i += 1; continue
        # ---- consonants
        if c == "h":
            i += 1; continue
        if s.startswith("ch"):
            out.append("SH"); i += 2; continue
        if s.startswith("ph"):
            out.append("F"); i += 2; continue
        if s.startswith("th"):
            out.append("T"); i += 2; continue
        if s.startswith("gn"):
            out += ["N", "Y"]; i += 2; continue
        if s.startswith("qu"):
            out.append("K"); i += 2; continue
        if s.startswith("gu") and at(i + 2) in ("e", "i", "y", "é", "è", "ê"):
            out.append("G"); i += 2; continue
        if c == "g":
            if at(i + 1) == "e" and at(i + 2) in ("a", "o", "u", "â", "ô"):
                out.append("ZH"); i += 2; continue
            if n > 1 and i >= fin:
                i += 1; continue
            out.append("ZH" if at(i + 1) in ("e", "i", "y", "é", "è", "ê", "î") else "G"); i += 1; continue
        if c == "ç":
            out.append("S"); i += 1; continue
        if c == "c":
            nx = at(i + 1)
            if nx == "c":
                out += ["K", "S"] if at(i + 2) in ("e", "i", "y", "é", "è") else ["K"]; i += 2; continue
            if i == n - 1 and at(i - 1) == "n":          # blanc, banc
                i += 1; continue
            out.append("S" if nx in ("e", "i", "y", "é", "è", "ê", "î") else "K"); i += 1; continue
        if c == "s":
            if at(i + 1) == "s":
                out.append("S"); i += 2; continue
            if s.startswith("sc") and at(i + 2) in ("e", "i", "y", "é", "è"):
                out.append("S"); i += 2; continue
            if i == n - 1 and n > 1:
                i += 1; continue
            out.append("Z" if i > 0 and _v(at(i - 1)) and _v(at(i + 1)) else "S"); i += 1; continue
        if c == "t":
            if (w[i:i + 4] in ("tion", "tien", "tiel", "tial") or w[i:i + 5] in ("tieux", "tieus", "tiair"))                     and at(i - 1) != "s" and i > 0 and not (w[i:i + 4] == "tien" and _TIEN_VERB.search(w) and w not in _AN_TIENT):
                out.append("S"); i += 1; continue
            if at(i + 1) == "t":
                i += 1; continue
            if n > 1 and i >= fin:
                i += 1; continue
            out.append("T"); i += 1; continue
        if c == "x":
            if n > 1 and i >= fin:
                i += 1; continue
            out += ["K", "S"]; i += 1; continue
        if c in "dpz" and n > 1 and i >= fin:
            i += 1; continue
        if c == "r":
            out.append("RH"); i += 2 if at(i + 1) == "r" else 1; continue
        if c == "j":
            out.append("ZH"); i += 1; continue
        if c in "bdfklmnpvwz" and at(i + 1) == c:
            i += 1; continue
        simple = {"b": "B", "d": "D", "f": "F", "k": "K", "l": "L", "m": "M", "n": "N", "p": "P", "v": "V", "w": "W",
                  "z": "Z", "q": "K"}
        if c in simple:
            out.append(simple[c])
        i += 1
    return out


_ELIDED = {"l": ["L"], "d": ["D"], "j": ["ZH"], "m": ["M"], "n": ["N"], "s": ["S"], "t": ["T"], "c": ["S"],
           "qu": ["K"], "jusqu": ["ZH", "YY", "S", "K"], "lorsqu": ["L", "AO", "RH", "S", "K"],
           "puisqu": ["P", "UY", "I", "S", "K"], "quoiqu": ["K", "W", "A", "K"]}


def _stress(ph: list[str]) -> list[tuple[str, int]]:
    """French accent: the last full (non-schwa) vowel of the word."""
    vows = [j for j, p in enumerate(ph) if p in VOWEL_PH and p != "AX"]
    last = vows[-1] if vows else -1
    return [(p, 1 if j == last else 0) for j, p in enumerate(ph)]


def g2p_fr(word: str) -> list[tuple[str, int]]:
    w = word.lower().replace("’", "'")
    if w in DICT_FR:
        return _parse(DICT_FR[w])
    parts = w.split("'")
    ph: list[str] = []
    for k, part in enumerate(parts):
        if not part:
            continue
        if k < len(parts) - 1 and part in _ELIDED:
            ph += _ELIDED[part]
        elif part in DICT_FR:
            ph += [p for p, _ in _parse(DICT_FR[part])]
        else:
            ph += _rules(part)
    return _stress(ph)


def word_fr(tok: str, single: bool) -> list[dict]:
    low = tok.lower().replace("’", "'")
    if len(low) == 1 and low.isalpha() and low in LETTERS_FR and (single or tok.isupper()) and low not in ("a", "y"):
        return [{"ph": _parse(LETTERS_FR[low]), "letter": True}]
    if tok.isupper() and 2 <= len(tok) <= 5 and low not in DICT_FR:
        return [{"ph": _parse(LETTERS_FR[ch]), "letter": True} for ch in low if ch in LETTERS_FR]
    ph = g2p_fr(low)
    if not ph:
        return []
    w = {"ph": ph, "letter": False, "tok": low, "hasp": is_h_aspire(low)}
    if low in FUNC_FR and not single:
        w["ph"] = [(p, 0) for p, _ in ph]
        w["func"] = True
        w["strong"] = ph
    if low in LIAISON_FR and low[-1] in _LIAISON_PH:
        w["liaison"] = _LIAISON_PH[low[-1]]
    return [w]


PRENOMINAL_FR = set("""petit petite petits petites grand grande grands grandes gros grosse bon bonne bons bonnes beau bel belle
beaux belles jeune jeunes vieux vieil vieille vieilles joli jolie jolis jolies mauvais mauvaise nouveau nouvel nouvelle
premier première dernier dernière autre autres même mêmes très trop si plus moins""".split())
WH_FR = set("""qui que quoi où quand comment pourquoi combien quel quelle quels quelles lequel laquelle lesquels
lesquelles""".split())
_WH_PREP = {"à", "de", "pour", "avec", "par", "sur", "chez", "en", "dans", "depuis", "vers", "contre"}


def is_wh_question(toks: list[str]) -> bool:
    """A question opened by a wh-word (after at most one preposition): it falls. Otherwise (est-ce que, inversion,
    plain statement order) it is a yes/no question and rises."""
    toks = [t for t in toks if t]
    if toks and toks[0] in _WH_PREP:
        toks = toks[1:]
    return bool(toks) and (toks[0] in WH_FR or toks[0].startswith("qu'"))


def connect_fr(words: list[dict], link: bool = True) -> None:
    """Running-speech French: liaison before a vowel (never before an aspirated h, onze, oui, after et, adjectives away from
    their noun), neuf -> V before ans / heures, bon ami denasalised; a function word stranded at the end keeps its accent."""
    real = [w for w in words if w.get("ph")]
    if real and real[-1].get("func"):
        real[-1]["ph"] = real[-1].get("strong", real[-1]["ph"])
        real[-1]["func"] = False
    for k, w in enumerate(real):      # rhythmic groups: clitics + content word; a prenominal adjective joins its noun
        nxt = real[k + 1] if k + 1 < len(real) else None
        w["ap_end"] = nxt is None or not (w.get("func") or w.get("tok") == "tu"
                                           or (w.get("tok") in PRENOMINAL_FR and not nxt.get("func")))
    if not link:
        return
    for k, (w, nxt) in enumerate(zip(words, words[1:])):     # adjacent only: never across a pause
        if not nxt.get("ph") or nxt.get("letter") or w.get("letter"):
            continue
        tok, ntok = w.get("tok", ""), nxt.get("tok", "")
        first = nxt["ph"][0][0]
        if tok == "neuf" and ntok in _V_FOR_F and first in VOWEL_PH and w["ph"][-1][0] == "F":
            w["ph"] = w["ph"][:-1] + [("V", 0)]
            continue
        if not w.get("liaison"):
            continue
        dix_huit = tok in ("dix", "vingt+") and ntok == "huit"
        if nxt.get("hasp") and not dix_huit:
            continue
        if first not in VOWEL_PH and not dix_huit:
            continue
        if tok in _NO_LIAISON_AFTER:
            continue
        if tok in _ADJ_LIAISON:
            prev = words[k - 1] if k else None
            if prev is not None and prev.get("tok") not in _DET:
                continue
        if tok in _DENASAL and w["ph"][-1][0] == "ON":
            w["ph"] = w["ph"][:-1] + [(_DENASAL[tok], w["ph"][-1][1])]
        nxt["ph"] = [(w["liaison"], 0)] + list(nxt["ph"])
