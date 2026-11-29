# World drums, tuned idiophones, bells and cymbals (`soundsynth/world_percussion2.py`)

**bata** — Yoruba/Cuban double-headed batá. `kind` iya (largest), itotele, okonkolo; `head` enu (large, open tones) or chacha (small, high slaps); `stroke` open|slap|muff (or `head=both`). The idle head rings faintly in sympathy.

**tumbadora** — conga family on one model; `kind` requinto, quinto, conga, tumba, supertumba (pitch falls with size); `stroke` open|slap|muff|bass|tap. **bongo_del_monte** — older, lower, tack-headed bongó: `head` macho|hembra, `stroke`.

**kendang** — Sundanese/Javanese barrel drum; `kind` gending|ciblon|ketipung; `stroke` dang|dhe (heel pressed into the head: pitch rises by `bend` semitones)|tung|tak|ket. **rebana** — frame drum, `size`, `stroke` dung|tak|pak, optional `jingles`.

**agung** — big Philippine bossed gong: `tune` Hz, `beat` Hz (the slow wah of two near-equal modes), `stroke` open|muted. **kulintang** (instrument, G3–C6) — row of small bossed gongs, `decay`, `hardness`.

**wadaiko** — Japanese taiko: `kind` shime (small, rope-tensioned, high), okedo, nagado, odaiko (huge, 40 Hz, long ring); `stroke` don (head) or ka (rim). **janggu** — Korean hourglass drum: `stroke` gung (deep left head), deok (stick, right head), deong (both), roll (bouncing stick, each flight `bounce` times the previous). **buk** — Korean barrel drum, `tune`, `stroke` head|rim|both.

**goblet_drum / bendir / tar_drum / riq** — shared hand-drum stroke vocabulary `stroke=dum|tek|ka|snap|roll`. goblet_drum `kind` doumbek (metal) or tombak/zarb (wood); the dum adds the body's Helmholtz resonance. bendir has `snare` strings that buzz while the head swings wider than their gap. tar_drum is the plain frame drum (`size`). riq has `pairs` of jingles.

**ocean_drum** — beads rolling over a frame drum head as it is tilted: `tilt` swings/s (one swell per half swing), `beads`, `size`, `dur`. **spring_drum** — thunder drum: a long spring on a drumhead; echoes come back as dispersive chirps, lows first. `excite` shake|strike, `turns`, `wire`, `coil` (mm), `head` Hz.

**mbira** (E2–F5) — `kind` dzavadzimu, nyunga, array (array mbira); `buzz` (bottle-cap rattles), `gourd` resonator. **marimbula** (C2–C4) — bass lamellophone box, `box` = strength of the box resonance (~74 Hz). **tank_drum** (C3–C6) — steel tongue drum, `kind` tank|harmonic|small, `mallet`. **mineral_bar** (C4–C7) — `kind` lithophone (stone), glass_marimba (glass bars, marimba tuning, tube resonators), cristallophone (glass); decay follows the material damping. **gambang** (C4–C6) — Javanese wooden xylophone, played in octaves (`octave` level). **jegog** (C2–C5) — Balinese giant bamboo tubes (closed tube: odd harmonics). **angklung** (C4–C6) — shaken bamboo frame: two tubes (octave + a bit), `rate` knocks/s. **tuned_cowbell** (C4–C7) — chromatic cowbells, `decay`.

**cencerro** — hand-held cowbell, `size` cm, `stroke` open|muted|mouth. **herd_bells** (sfx) — a grazing or walking herd wearing bells: `bells`, `activity` movements/s per animal, `walking` 0..1, `dur`. **horse_bells** (sfx) — harness crotal bells jolted on every hoof beat: `gait` trot|gallop, `steps`, `bells`, `hooves` level.

**clash_cymbals** — hand cymbal pair: `kind` turkish|bo|nao|xiaobo, `flam` ms between the plates, `stroke` crash|choke. **sizzle_cymbal** — ride with `rivets` that chatter while the plate swings wider than `gap`. **hat_foot_splash** — hi-hat opened and closed by the foot: `open` s before re-closing, `splash` level.

**tap_dance** — tap shoes or flamenco zapateado as one hit or a sequence: `steps` is a pattern name (shuffle, flap, ball_change, cramp_roll, paddle_roll, time_step, riff, golpe, zapateado) or a letter string (t toe, h heel, b ball, s brush, p planta, d dig, f flap, `-` rest; capital = accent); `bpm` (sixteenth notes), `style` tap|flamenco, `floor`. The default single stroke works as a pattern-layer voice.
