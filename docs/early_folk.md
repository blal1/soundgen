# Early, folk and electric-key instruments (`soundsynth/early_folk.py`)

### early_folk: early and folk instruments, extended basses, bows, jaw harps, electric keys

**crumhorn** (F2-D5): a double reed in a wind cap over a narrow cylinder (`reed_tube` driven hard). Odd harmonics lead; the lips never
touch the reed, so the timbre does not change with velocity, only the level. `breath` air noise.

**shawm** (D3-B5): conical double reed (`reed_cone`, high pressure, pirouette) radiated through a flared bell whose output rises as
f / fc up to its 1.5 kHz cutoff; `bell` 0..2 scales that share. Full harmonic series, loud.

**sackbut** (E2-C5): Renaissance trombone: narrow bore, small bell; darker than `trombone` at forte, its tone opens less with the dynamic.

**cornett** (A3-A5): lip-buzzed wooden cone with six holes: brass attack, woodwind tone-hole cutoff (1.2 kHz). `vibrato`.

**serpent** (C2-G4): bass cornett, low cutoff (520 Hz); notes outside C major + Bb are forked or lipped and veiled (`uneven` 0..1).

**ophicleide** (B1-C5): keyed bugle; the natural harmonics of the closed C2 tube speak from the bell, every other note from an open
key, duller (`ophicleide_keyed(f)` says which).

**dungchen** (A1-A3): Tibetan long horn on the lip-reed waveguide, retuned by a pilot so the low tones sit in tune. `snap` 1 plays the
nearest natural tone n c / 2L of a horn `length` m long (n = 1, the pedal, allowed); `growl` 0..1 modulates every other cycle (a
subharmonic at f / 2).

**dungkar** (A3-A4): Tibetan conch trumpet; `pair` cents between the two conchs blown together (beats at f (2^(c/1200) - 1) Hz).

**nyckelharpa** (C3-C6), **hardingfele** (A3-A6), **crwth** (C4-A5): bowed-modal strings on wooden bodies with the `force`, `speed`,
`bow_dist` and pitch-contour parameters of the other bowed voices. Nyckelharpa: tangent-stopped strings that ring, 12 chromatic
sympathetic strings (`sympathetic` 0..1), `drone` the open G bowed along. Hardingfele: A D A E over five understrings B D E F# A,
`drone` the neighbouring open string (double stop). Crwth: flat bridge, so the bow sounds the stopped octave pair (`octave`) and the
other open pair (`drone`); `thumb` plucks the two G strings off the board.

**electric_bass** (B0-C4): `strings` 4 | 5 | 6 (low B, high C, 35" scale for 5 and 6); `kind` fretless: fingertip stop (shorter ring),
`mwah` the nasal bloom of the string on the fingerboard, `slide` semitones the note slides up from over `slide_time` (continuous;
fretted: fret by fret); `vib` cents of finger vibrato; `tone`, `pickup_pos` as `finger_bass`.

**upright_slap** (E1-G3): slapped gut upright: the snap of the string on the fingerboard at the start, then `slaps` hand slaps spread
through the note (`slap_times`); `click` their level.

**musical_bow** (E2-C4): `kind` mouth: the mouth over the stave selects one harmonic at a time; `harmonics` "3 4 5 6 5 4" are stepped
evenly through the note (the melody). `kind` braced: a brace divides the string, the second segment (`brace` semitones up) is struck
halfway through the note, through a gourd (`gourd` opening, as `berimbau`).

**monochord** (C2-C5): plucked long string over a box; the segment beyond the movable bridge (`bridge` = share on the plucked side;
its pitch is f b / (1 - b)) rings in sympathy (`sympathetic`).

**mouth_harp** (C2-C4): jaw harp by `kind`: morsing (steel, struck 6 times a second), khomus (steel, one long pluck), kubing (bamboo,
short plucks 8 a second); `rate` overrides the plucks per second; the lamella opens the slot once per cycle (narrower as it
decays) and the mouth picks out the `harmonics` in turn.

**pianet** (F2-F6): Hohner Pianet: reeds lifted and let go by sticky pads (velocity changes the swing little), damped by the pad at
key-up; `pickup` N electrostatic (lopsided, even harmonics) or T electromagnetic (rounder); `decay`.

**electric_grand** (A0-C8): CP-70-style electric grand: the piano bank with short-frame losses, read by a piezo at the bridge (thin
bass under 120 Hz, mid bite at 1.8 kHz); `bright` felt hardness, `chorus` 0..1.

**rhodes_bass** (E1-B3): the Rhodes Piano Bass: `rhodes` tines with the pickups off-axis, through a closed bass cabinet; `drive`, `decay`.
