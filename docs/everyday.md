# Everyday, animals and gaming sfx (`soundsynth/everyday.py`)

- `bird_species`: game birds built on the syllable-grammar syrinx of `birdsong` (the presets are made visible to it for the duration of one call, so `birdsong species=` is unchanged). `repeats` songs in a row, `tempo`, `pitch` scale, `two_voice` second source. Python helper `soundsynth.everyday.bird_species_plan(species, seed)` lists the syllables.
- `wild_mammal`: `goat` nasal bleat with 28 Hz vibrato; `coyote` yips (700-1260 Hz plus a 3.5-7 kHz squeak) then a 475-590 Hz howl (`part` picks one); `boar` 0.1-0.5 s grunt (`dur`); `red_deer` roar at f0 about 107 Hz through eight formants F_k = (2k-1) delta_f / 2, so the vocal tract length is 350 / (2 delta_f) (275 Hz = 0.64 m); `squirrel` 14 ms pulses at `rate` per second, 3-8 kHz.
- `dog`: `bark` takes `context`: aggressive (low, harsh, fast series), playful, fearful and alone (high, tonal, slower); `growl`, `howl` reuse the creature kernels scaled to a dog; `whine`, `pant` (4/s), `lap` (3.5/s) are new.
- `cat_voice`: `spit`, `kitten` (the `meow` kernel at kitten size), `fight`. Plain hiss/meow/purr are `hiss`, `meow`, `purr`.
- `stomach`: random events (power bursts 100-500 Hz, ~400 Hz click groups, long 500-1700 Hz sounds), `whistle` adds a ~200 Hz whistling.
- `stadium`: `chant` one shout per beat at `bpm`, two groups answering every two beats; `wave` the roar swelling and brightening as the wave passes (`laps` passes; mono, no stereo sweep); `whistles` (`density`); `drums` ultras bass drums and cracks with a stadium tail.
- `phone_vibration`: `lra` is a sine at `freq` with ring-up/down; `erm` has speed (hence frequency) following the drive; `table` is the rattle. `phone_chime` generic tones, `touch_tap` keyboard tick.
- `gaming`: see the kind list; `rumble` two ERM motors (`heavy`, `light` Hz), `disc_spin` fundamental `rpm`/60, `floppy` `steps` at `step_ms` then `read` seconds.
