# Hammered, bowed, Asian, baroque, folk strings, harps, early keyboards (`soundsynth/world_strings2.py`)

(docs/world_strings2.md)

**Hammered dulcimers.** `yangqin`: Chinese hammered dulcimer, courses of three steel strings, bright rubber-tipped beaters, no damper;
`tremolo` = strokes per second of the lunyin roll (alternating hands, the second softer). `cimbalom`: Hungarian concert dulcimer,
courses of four steel strings, wound bass courses of three, cotton hammers; `pedal=1` (default) the damper bar is lifted, the strings ring
on and the octave and fifth strings answer; `pedal=0` the felt cuts each note at its end (60 ms). Both take `position` (strike point).

**Bowed fiddles.** All use the bowed modal string of `world_t` (Bilbao bow) with `force`, `speed`, `bow_dist` and the pitch contour
(`bend`, `scoop`, `vib`...). `rebab`, `kamancheh` and `gusle` stand on a skin (its modes follow `skin_tension`); `kemenche`, `gadulka` and
the viols have wooden bodies: a bank of plate modes over the air mode, the treble viol's measured plate modes scaled to the body size.
`gusle` has a single horsehair string whose upper partials die fast (darker, rougher). `gadulka` has `taraf` sympathetic strings on the
scale of `sa` that keep ringing after the bow (`sympathetic` level).

**Viols.** `viola_da_gamba` (`kind` treble | tenor | bass, default bass), `violone` (G violone): fretted; with `frets=1` a stopped note rings
after the bow like an open string, `frets=0` a fingertip stop damps it. `viola_d_amore`: unfretted, seven wire strings in D major under the
fingerboard ring in sympathy (`sympathetic`).

**East Asian strings.** `biwa`: four silk strings over tall frets with sawari, every note buzzes (`sawari`), the bachi slaps the face
(`bachi`). `sanshin`: Okinawan three-string skin lute (C F C). `gayageum`, `dan_tranh`: bridge zithers (silk, steel) with left-hand presses
(`bend`, `vib`). `geomungo`: six thick silk strings struck with a bamboo stick that also knocks the leather pad (`stick`). `dan_bau`: one
steel string sounded only in harmonics; each note is the nearest harmonic (2..8) of the `open` string, the lever closing the gap, and
`bend`/`vib` move the lever during the note; the touched node keeps only the modes h, 2h... so the pluck point the note sees is h times the
real one (hollower high harmonics).

**Baroque plucked.** `theorbo` (re-entrant stopped courses, eight diapasons down to G1 on a 1.6 m neck), `archlute` (small body, double
courses, diapasons down to F1): notes under the lowest stopped course sound on a long open diapason, which rings 1.8 times longer.
`baroque_guitar`: five double gut courses tuned re-entrant (no bass).

**Folk zithers.** `autoharp`: `freq` is the chord root; the strum (`strum` s per string, `width` octaves) crosses every chromatic string,
those under the bar of `chord` (maj | min | 7) are muted by felt (a dull tick), the chord tones ring. `appalachian_dulcimer`,
`epinette_vosges`: the melody pair plus two open drones on `tonic` and its fifth strummed with every note (`drone` level). `psaltery`:
quill-plucked double steel courses, undamped.

**Harps.** `celtic_harp` (`kind` lever = nylon at light tension, or wire = the brass-strung clàrsach plucked with the nails, ringing long),
`paraguayan_harp` (bright, nail-plucked, diatonic in `key`), `pedal_harp` (the concert `harp` model). All take `gliss` (strings swept
from the note, negative = down) and `rate` (strings per second); the swept strings follow `levers` / `key` / `pedals`: seven notes, each
letter once, e.g. "C D Eb F G Ab Bb"; enharmonic pedal settings ("C D# Eb F# Gb A B") give the harpist's chord glissandos.

**Keyboards.** `upright_piano`: the grand-piano bank on a shorter ring and a half-closed case; `soft` is the half-blow pedal (slower
hammer, quieter and darker), `pedal` the sustain. `honky_tonk`: the unisons of each trichord `detune` cents apart (beating), hard worn
hammers, rattly action, tuned on the octave. `fortepiano`: leather-covered hammers, light fast-decaying strings, action knock, tuned on the
octave; `moderator` puts cloth under the hammers. `virginal`: single 8-foot harpsichord string plucked near the middle (`kind` muselar:
hollow, weak even partials) or near the end (spinett: nasal). `spinet`: single 8-foot string, small soundboard, no lid resonance.
