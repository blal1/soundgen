# Shouted speech, opera, sung lyrics, French intonation (`soundsynth/vocal_styles.py`)

**French intonation (`say` with `lang: "fr"`).** The sentence is cut into rhythmic groups (clitic words + the content
word they lean on; a pre-nominal adjective such as *petit* joins its noun). Each group ends on its last full
syllable, which is longer and rises (continuation); the last group of a statement falls, a yes/no question ends
in a high rise (whether asked by intonation, inversion or *est-ce que*), a question opened by a wh-word (*qui,
que, quoi, où, quand, comment, pourquoi, combien, quel…*, also *qu'est-ce que*) starts high and falls. A phrase
before a comma ends with a large continuation rise. `intonation` and `emphasis` work as for English.

**Emphasis markup.** Put a word between asterisks, `"I *said* no"`, `"Je veux *cette* pomme"`: its accent is
higher (about 5 semitones x `emphasis`) and longer, and the accents after it are flattened. In French the peak
falls on the word's first syllable (accent d'insistance) and its first consonant is lengthened.

**`shouted_speech`** (sfx). `{"type": "sfx", "kind": "shouted_speech", "text": "touchdown", "kind": ...}` — the
parameter is `kind=shout|announcer|sergeant`, with `text`, `voice` (male|female|child), `lang`, `seed`. The voice
is driven past loud: F0 about an octave up (x2 shout, x1.8 announcer, x1.7 sergeant), F1 raised with the effort,
a flatter spectrum, pressed phonation (sergeant most), slower syllables (announcer most), exclamatory contour.
Python: `soundsynth.vocal_styles.shout_speech(text, sr, kind, voice, lang, **speech_params)`.

**`opera_singer`** (instrument, E2-F6). `kind` auto (by pitch) | bass | baritone | tenor | mezzo | lyric_soprano |
coloratura; `vowel` a vowel or a syllable read in `lang` (it, fr, de, la, en, es); `vibrato` +-cents and
`vib_rate` Hz (default per voice: 65-85 cents, 5.5-6.3 Hz). Men have the singer's formant (energy peak near
2.5-3 kHz); sopranos tune F1 just above the sung pitch on high notes. For phrases with lyrics use a `sing` layer
with `"style": "opera"`, `"voice": "coloratura"` (or soprano, tenor...), `"lang": "fr"` and, for fast runs,
`"coloratura": true`.

**Sung lyrics in French, German, Italian.** `sing`, `satb`, `voice`, `vocal_choir` accept `lang: "fr" | "de" | "it"`;
the words go through the speech G2P of that language (nasal and front rounded vowels, ich/ach-Laut, gn / gli...).
Hyphens split syllables; a French mute e is sung when its syllable is written (`lu-ne`).
