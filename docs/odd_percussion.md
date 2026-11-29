# Water, friction and spinning percussion, body music (`soundsynth/odd_percussion.py`)

**water_drum** — West African water drum: a half calabash floating upside down in a basin. The note is the calabash bobbing on the spring of the air trapped under it (`water_drum_hz(size, air, shell)`); `air` 0.1..1 is the share of the dome still full of air (push it down, water comes in, the note rises: a quarter of the air doubles it). `size` rim radius m, `shell` kg, `stroke` hand (soft thump) or stick (more shell knock), `decay` s.

**friction_drum** — Zambomba (Spain, a cane rod through the skin) or rommelpot (Low Countries, a stick on a bladder): rubbed lengthwise with a wet hand, the rod sticks and slips and drives the skin's axisymmetric modes; each up or down `strokes` of the hand at `rate` per second gives a growl, silent where the hand turns round. `tune` Hz of the skin (0 = the kind's own), `pressure` grip.

**roto_tom** — Shell-less tom on a threaded frame. `turn` (turns of the frame at the hit) stretches the head: `roto_hz(tune, turn) = tune sqrt(1 + 1.5 turn)`, an octave in two turns; `turn_end` turns it while it rings (glide).

**tabla_tarang** — Instrument: a row of dayan tablas, each tuned to one note, played as a melody (span G3-G5). The loaded head rings a harmonic series in tune. `stroke` na (rim, ringing), tin (muted), tun (open centre, mostly the fundamental); `decay` scales the ring.

**bullroarer** — The rhombe: a slat whirled on a cord at `orbit` rev/s on `radius` m. It autorotates and roars at twice its spin (`bullroarer_hz`, ~70 Hz for 1.5 rev/s on 1.5 m, 5 cm wide); narrower `width` or faster swing = higher. The cord twists until the slat stops and reverses every `twist` s (the roar breaks off), and the orbit sweeps it to and from a listener `distance` m away (Doppler, loudness).

**humming_top** — Toupie ronflante: a tin top pumped to `spin` rev/s. The air past its `slots` blows the body cavity (Helmholtz, `humming_top_hz(radius, slots)`); the hum swells where the slot speed locks onto the cavity, drifts slightly down and fades as the top slows, wavering at the slot rate, and stops after `dur` s.

**body_percussion** — Thigh slap, chest pat, flat clap, cupped clap, finger snap and stomp. One `stroke`, or `steps`: one 16th per letter at `bpm` (c clap, k cupped, t thigh, h chest, s snap, p stomp, '-' rest, upper case = accent), or a pattern name: stomp_clap, hambone, body_roll. Slaps and pats are flesh models (a heavily damped tissue resonance, skin smack, an air crack); claps, snaps and stomps reuse `handclap`, `snap`, `stomp`.
