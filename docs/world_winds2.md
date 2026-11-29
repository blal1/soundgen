# Signal horns, bagpipes, free reeds, Andean flutes (`soundsynth/world_winds2.py`)

(proposed `docs/world_winds.md` section "Second set", or a new `docs/world_winds2.md`)

**Natural horns.** `signal_horn` is a valveless horn on the lip-reed waveguide of `traditional_horn`. `kind` picks the tube:
`bugle` (G, 98 Hz fundamental), `clairon` (Bb, 116.5 Hz), `trompe` (trompe de chasse in D, 4.5 m, 36.7 Hz, played high in
its series), `lur` (bronze-age, mellow, 75 Hz) and `carnyx` (raw, with the buzz of the loose tongue in its boar's-head bell).
It plays the written note; `snap=1` replaces it with the tube's nearest natural harmonic, so the 5th and 7th harmonics come
out 14 and 31 cents flat as on the real instrument. `pitch` overrides the tube fundamental (a bugle in Bb: 116.5).

**Calls.** The `bugle_call` layer plays a call written in harmonic numbers, so it uses only notes the tube can sound:
`taps`, `charge`, `reveille` (in the style of the call) and `hunt` (a trompe fanfare on harmonics 8-16). `kind` and
`pitch` change the horn, `bpm` the tempo (each call has its own; the spec's bpm is used when set).
`{"type": "bugle_call", "call": "taps", "kind": "bugle"}`.

**Bagpipes.** `zampogna`: two conical double-reed chanters (the right plays the note, the left holds `tonic` + `left`
semitones at `left_level`) over a drone an octave under the tonic. `gaida`: a cylindrical single-reed chanter (odd
harmonics) over one drone two octaves down; `bag` sets the slow pressure swell of the arm on the goat skin. `biniou`: the
very high Breton chanter (A5-C7) over one drone; `bombarde` adds the bombarde an octave below, the Breton pair.

**Free reeds.** All four run the free-reed blade model of `harmonica_reed`. `sheng`: pipe-loaded reeds played in
parallel harmony (`chord` octave by default, or fifth, fourth, fifth_octave, none). `hulusi`: soft pipe reed with a
drone pipe (`drone`, `drone_hz`). `chromatic_harmonica`: `slide_at` presses the slide during the note, which crossfades
to the reed a semitone up over `slide_ms`. `bass_melodica`: long soft reeds, E2-E4.

**Edge-blown flutes.** `siku`, `quena` and `nose_flute` share an edge-tone voice whose harmonic slope follows the jet
speed sqrt(2p/rho): the hard-blown quena (open pipe, wide vibrato) is the brightest, the nose flute (about 150 Pa from the
nostril) nearly pure and airy. `siku` is a stopped pipe (odd harmonics) with a breath burst at the attack (`soplo`).
`multi_ocarina` is a double or triple ocarina: each chamber is a Helmholtz vessel covering an octave from A4, and
`harmony` sounds a second note on another chamber. The `siku_hocket` layer takes a melody (`steps`, as in `seq`) and
splits it between the two players the way the siku's rows alternate through the scale, each with its own breath and timing.
