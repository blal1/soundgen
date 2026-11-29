# Speech in Japanese, Mandarin, Arabic, Russian (`soundsynth/speech_ja.py`, `speech_zh.py`, `speech_ar.py`, `speech_ru.py`)

**Japanese (`lang="ja"`)** — write kana (ひらがな, カタカナ) or Hepburn romaji; kanji are not read. Long vowels: ā ō,
aa oo or ou; n' separates the moraic n from a vowel; an acute on a vowel marks the accented mora (káta). Every mora is
timed alike (long vowels, the moraic n and the first half of a geminate each take a mora). Pitch accent follows the
Tokyo pattern: built-in accents for common words and numbers, katakana loanwords on the third mora from the end, other
words flat (low first mora, then high); particles (wa ga o ni de to mo no e ka ne yo) continue the word before them,
and each accented word lowers the register of what follows. i and u between voiceless consonants (or after one at the
end of a word, desu) are devoiced. Numbers are read in romaji (2025 = nisen nijuugo).

**Mandarin (`lang="zh"`)** — write pinyin with tone numbers (ni3 hao3, lv4) or tone marks (nǐ hǎo, lǜ); a syllable
without a tone is neutral. A small table reads digits and ~70 common hanzi (one reading each); other characters raise
an error. Each syllable's tone is an F0 contour (T1 high level, T2 rising, T3 low dipping, a half third before another
syllable, T4 falling, neutral short and set by the previous tone) over a gently falling register (raised at the end of
a question). Sandhi: 3-3 -> 2-3, yi and bu change before the next tone. b d g are unaspirated, p t k q ch c aspirated.
`emphasis` scales the tone range; `intonation="flat"` and the robot voices drop the tones.

**Arabic (`lang="ar"`)** — Modern Standard Arabic, word by word. Romanised: ALA-LC letters (th kh dh sh gh, ṣ ḍ ṭ ẓ
ḥ ʿ ʾ, ā ī ū) or the ASCII forms S D T Z H (so other letters in lower case), ` for ʿ and ' for ʾ, doubled vowels for
long ones. Arabic script must carry its vowel marks (harakat, shadda, sukun, tanwin); an unvocalised word raises an
error. Stress follows syllable weight; vowels next to the emphatics ṣ ḍ ṭ ẓ (and before one later in the word), or next
to q ḥ ʿ kh gh, are pharyngealised (darker, lower F2). The article assimilates to sun letters (ash-shams). Numbers are
read in romanised MSA (25 = khamsa wa ʿishrūn).

**Russian (`lang="ru"`)** — Cyrillic. Mark the stress with a combining acute after the vowel (за́мок / замо́к) or ё;
otherwise a built-in dictionary of common words and all number words, else the penultimate vowel. Unstressed о / а
reduce (ɐ before the stress, ə elsewhere), е я after soft consonants become ɪ; consonants before е ё и ю я ь are soft;
final obstruents devoice and clusters agree in voicing (сделать = зд, вокзал = гз); в / к / с join the next word.
