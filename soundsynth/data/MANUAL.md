# soundsynth manual

`soundsynth` synthesizes game sounds (instruments, drums, sound effects, speech, effects chains) into `.wav` files from
JSON specs. It is deterministic and has no external audio dependencies. **This manual explains how to combine
things; the tool itself is the catalog**: `soundsynth catalog` for an overview, `soundsynth list <what> [filter]` for
descriptions, ranges and params, `soundsynth list --json` for everything. Unknown names and params are rejected with the
allowed list, so a wrong guess is cheap to fix.

## Two ways to talk to soundsynth

1. **Quick one-shots** on the command line (`synth`, `seq`, `drum`, `sfx`, `say`, `fx`).
2. **JSON specs** via `soundsynth render` — the main interface for anything layered or for batches. Prefer this when making more than one sound.

### One-shots

```
soundsynth synth <inst> "<notes>" [--dur S] [--vel 0..1] [--strum S] [-p k=v ...] [--fx NAME:k=v,k=v ...] -o out.wav
soundsynth seq   <inst> "<steps>" [--step S] [--legato F] [--gap S] [--transpose N] [--bpm N] [-p ...] [--fx ...] -o out.wav
soundsynth drum  <kind> [-p k=v ...] [--fx ...] -o out.wav
soundsynth sfx   <kind> [-p k=v ...] [--level -18|match|-23lufs] [--fx ...] -o out.wav   # --level: dBFS RMS, LUFS or the per-sfx table (see "Layer objects")
soundsynth say   "<text>" [--phonemes] [--show] [-p k=v ...] [--fx ...] -o out.wav   # speech (see "Speech")
soundsynth fx    in.wav --fx NAME[:k=v,...] [--fx ...] -o out.wav      # process an existing file
soundsynth render spec.json [more.json ...] [--out-dir DIR] [--quiet]   # or:  soundsynth render --json '{...}'   or:  ... | soundsynth render -
soundsynth list [instruments|drums|sfx|fx|speech|phonemes|words|waves|scales|chords|presets] [FILTER] [--json]   # instruments: family + register; FILTER = substring, e.g. `soundsynth list sfx water`
soundsynth catalog [--json]       # compact overview: every name, by family (no params)
soundsynth manual [TOPIC|all]     # this file without the catalog (soundsynth/data/MANUAL.md); `soundsynth manual speech` = one section
soundsynth styles [NAME]          # music styles; with a name, prints that style's worked loop spec
soundsynth info file.wav ...      # duration, peak/rms, loudness, sharpness, energy above 5 kHz (--json, with `overs`)
soundsynth play file.wav ...      # audition through the system player
soundsynth eval ref.wav a.wav b.wav -o test   # webMUSHRA listening test (config + audio) rating a, b against ref
soundsynth example                # prints a full example spec
soundsynth presets list [family] | show <family> <name> | check [file] | path    # TOML presets (see "Presets")
```

Examples:

```
soundsynth sfx beep -p freq=880 -p dur=0.1 -o ui/beep.wav
soundsynth sfx proximity -p rate=8 -p dur=1 -o ui/wall_close.wav
soundsynth synth bell "C6" --dur 0.3 -p ratio=5.04 --fx reverb:mix=0.3 -o notif/ding.wav
soundsynth seq brass "C4:0.15 E4:0.15 G4:0.15 C5:0.6" --fx reverb:mix=0.25,size=0.7 -o win/fanfare.wav
soundsynth seq violin "D5:.5 E5:.5 F#5:1 A5:2" --bpm 100 --fx reverb:mix=0.2 -o tune.wav
soundsynth drum kick -p tune=48 -p decay=0.6 -o drums/kick.wav
soundsynth fx voice.wav --fx telephone --fx reverb:mix=0.1 -o voice_radio.wav
```

## Pitch notation

Two kinds of pitch input:

- **Frequency parameters** (`freq`, `freq2` on sfx such as `tone`/`beep`/`alarm`, speech `pitch`): **a number is always Hz** — `"freq": 55` is a 55 Hz hum. `"110hz"`, `"110"` and a note name (`"A2"`) also work.
- **Notes** (`notes` in synth layers, `steps` in seq layers, `soundsynth synth`/`seq` arguments): `C4`, `F#3`, `Bb2`, a MIDI number `60`, or Hz `440hz` / `440.0`. Here a bare integer 0–127 is a MIDI note (musical context); write Hz with the suffix.

Multiple notes: `"C4 E4 G4"` or `"C4,E4,G4"`. Named chord: `"C4:maj"` (chords: `soundsynth list chords` → maj min dim aug sus2 sus4 maj7 min7 dom7 add9 power maj9 min9 oct).

## Step notation (melodies / stingers)

Whitespace-separated tokens for `seq`:

| token | meaning |
|---|---|
| `C5` | note with default step duration (`--step`, default 0.25 s) |
| `C5:0.12` | note lasting 0.12 s |
| `[C5,E5,G5]:0.5` | chord for 0.5 s |
| `C5:maj:0.5` | named chord for 0.5 s |
| `-:0.1` | rest for 0.1 s |
| `C5:0.2@0.6` | velocity 0.6 (softer, usually darker) |
| `\|` | bar line, ignored (readability) |

Instruments add their own release/ring after each note, so notes overlap naturally. `legato` < 1 shortens the sounding part of each step (staccato); `gap` adds silence between steps. With a tempo (`"bpm"`, see "Music") the durations are beats instead of seconds.

## JSON spec format

```jsonc
{
  "out": "sounds/win/fanfare_01.wav",   // output path (relative to --out-dir if given)
  "sr": 44100,                          // optional
  "duration": 1.5,                      // optional hard length (pads or cuts)
  "layers": [ ...layer objects... ],    // mixed together on one timeline
  "fx": [ {"type": "reverb", "mix": 0.2}, {"type": "compressor"} ],   // master chain, in order
  "bpm": 120,                           // optional tempo: musical times in the layers are then beats (see "Music")
  "normalize": -1.0,                    // peak dB after fx; null to skip
  "max_loudness": -6.0,                 // ear-weighted ceiling applied after normalize; null to disable
  "loudness": "streaming",              // optional: master to integrated LUFS instead (replaces normalize + max_loudness):
                                        //   "streaming" -14, "broadcast" -23 (EBU R128), "console" -23, "mobile" -18, "apple_tv" -24, "itunes" -16.2, "kids" -28, or a number
  "true_peak": -1.0,                    // dBTP ceiling used with "loudness"; absent = -1, or -2 for a target above -14 LUFS
  "headroom_only": false,               // with "loudness": one plain gain, min(target - loudness, ceiling - true peak), never a knee
  "dither": null,                       // export dither: "tpdf" (or gauss, shaped, fweighted, lipshitz) at the output word length; null = plain truncation
  "dither_seed": 0,                     // fixed dither seed: the same spec gives the same file
  "gain": 1.0,
  "ui_level": null,                     // true, a dB offset or "hover": levels short UI sounds (50 ms, force 0.75, peak -1 dB)
  "presets": "my_presets/",             // optional folder or file (or a list of them) of TOML presets, registered before the spec renders
  "trim": true,                         // drop silent tail
  "declick": true,
  "loop": false,                        // true or crossfade seconds: seamless loop; "fold": musical loop (see "Music")
  "variants": 6, "vary": {"pitch": [0.95, 1.05], "gain": [0.8, 1.0]}   // N files out_01.wav ... for random playback; every "seed" in the spec + 0, 1, 2 ... (pitch = playback rate, length follows; gain linear)
}
```

### Layer objects

Common keys for every layer: `"at"` (start seconds, default 0), `"gain"` (linear, default 1), `"fx"` (effects chain applied to just this layer), `"repeat"` + `"every"` (repeat the layer N times every X seconds), `"priority"` (number: while a higher-priority layer sounds, this one drops 3 dB per step, 12 at most), `"duck_band"` ([lo, hi] Hz or true = 500-4000: the priority duck only cuts that band, a notch instead of a level drop).

```jsonc
{"type": "synth", "inst": "bell", "notes": "C5 E5 G5", "dur": 0.4, "vel": 0.8, "strum": 0.03, "params": {"ratio": 3.5}}
{"type": "seq",   "inst": "pluck", "steps": "C4:0.1 E4:0.1 G4:0.3", "step": 0.25, "legato": 1.0, "gap": 0, "transpose": 0, "vel": 1, "params": {}}
{"type": "seq",   "inst": "piano", "steps": [{"note": "C4", "dur": 0.2}, {"notes": ["E4", "G4"], "dur": 0.4, "vel": 0.7}, {"note": "-", "dur": 0.1}]}
{"type": "drum",  "kind": "kick", "vel": 1.0, "params": {"tune": 50}}
{"type": "pattern", "kind": "hihat", "steps": "x-x-xXx-", "step": 0.125}      // x hit, X accent, o ghost; or "hits": [0, 0.5, 0.75]
{"type": "sfx",   "kind": "whoosh", "params": {"dur": 0.4, "direction": "down"}, "level": -18}   // optional layer key `level` (= param `out_level`): dBFS RMS of the loudest 400 ms, "-23lufs", or "match" (fixed per-sfx gain from `_sfx_levels.py`); a level layer is not normalised to -1 dB unless the spec says `normalize`. `level` inside `params` is the own parameter of firearm, minigun, bullet_impact, bullet_pass, scrape... (not the same thing)
{"type": "speech", "text": "fuel low", "params": {"voice": "female"}}          // spoken words (see "Speech")
{"type": "file",  "path": "existing.wav"}                                      // import a sample
{"type": "silence", "dur": 0.5}
{"type": "group", "layers": [ ... ], "fx": [ ... ]}                              // sub-mix with its own fx
```

`params` must only contain keys the instrument/drum/sfx/speech declares (see `soundsynth list --json`). Anything else is an error.

### Batches

```jsonc
{
  "out_dir": "sounds/notifications",     // prefixed to each relative "out"
  "fx": [{"type": "compressor"}],         // defaults inherited by sounds that don't set their own (also sr, normalize, max_loudness, bpm)
  "sounds": [ { ...spec... }, { ...spec... } ]
}
```
A top-level JSON array of specs also works. `soundsynth render batch.json` renders all, reports `N rendered, M failed`, and continues past errors unless `--strict`.

## Catalog

Never guess names: ask the installed tool.

```
soundsynth catalog                     # instrument families, drums, sfx, effects: names only, always current
soundsynth list instruments [filter]   # each with family, register (`range`), description, params and defaults
soundsynth list drums|sfx|fx [filter]  # e.g. `soundsynth list sfx water`, `soundsynth list fx reverb`
soundsynth list speech|phonemes|words|waves|scales|chords
soundsynth list --json                 # the full catalog, machine-readable
soundsynth styles [name]               # worked music loops per style
```

## Instruments: register, brightness, loudness

The instruments are voiced so they do not pierce. Brightness is set in Hz, not in harmonics: upper partials roll off above about 3 kHz, FM clang is capped by the note and filters key-track with a ceiling. A voice is rich in its low register and gets purer as it climbs, like a real instrument, so a melodic layer rarely needs a `lowpass` to be bearable. What is left to you:

- **Write in the instrument's register.** The catalog gives a `range` for each (`piano` A0-C7, `upright_bass` E1-G3, `glockenspiel` G5-C8). Bass lines E1-G3, chords and pads C3-C5, melodies C4-C6. Above C6 use the voices made for it (`glockenspiel`, `celesta`, `music_box`, `glass`, `xylophone`, `whistle`) and keep them soft (`vel` 0.5-0.7, low `gain`): a clean tone at 2-4 kHz is where the ear is most sensitive.
- **Brightness controls**: `vel` (softer = darker on most voices), `bright` (`piano`, `bell`, `brass`, `chip`, `clav`, `synth_pluck` have their own; every other instrument takes a generic `bright` 0..1 and `warmth` 0..1, 0.5 = as voiced, a +-9 dB shelf at 2.5 kHz / 300 Hz; also `onset_lag` in ms: the upper partials enter late, 5-20 for a brassy or bowed speech), `cutoff` (`lead`, `pad`, `soft_lead`, `warm_pad`, `bass`, `acid`, `reese`), `tone` (`electric_guitar`, `finger_bass`, `dist_guitar`, `hihat`). Anything else: a `highshelf` (+3 dB at 3000 for air) or `lowpass` in the layer `fx`.
- **Raw building blocks are not tamed**: the `synth` instrument and the `tone` sfx give exactly the wave and cutoff you ask for. Keep `cutoff` at or below about 4x the note (and under 3500) unless harshness is the point. The tonal sfx (`beep`, `blip`, `coin`, `powerup`, `laser`, `jump`, `alarm`...) round their square/saw waves themselves.
- **Levels are matched**: at the same `gain` and `vel` every instrument is about as loud as a kick or snare, so `gain` is the mix (see "Music"). High notes are trimmed 1.5 dB per octave above C5.
- **Loudness ceiling**: after peak normalisation, a sound that is still louder *to the ear* than `"max_loudness"` (default -6, ear-weighted dB) is turned down to it. Only held tones in the 1-5 kHz range ever reach it (a full-scale 3 kHz tone is 8 dB over); drums, noise, bass and short blips never do. `"max_loudness": null` on a spec or batch disables it.
- **Check without ears**: `soundsynth info file.wav` prints `loud` (K-weighted level of the loudest 0.4 s), `ear` (ear-weighted level of the loudest 0.2 s: what the ceiling limits), `sharp` (sharpness in acum) and `above5k` (share of energy above 5 kHz), then `crest`, `tp` (true peak), `lat` (log10 attack time in s) and `flux` (median spectral variation: ~1e-6 struck, 2e-4 to 1e-3 bowed/blown/pad, 0.1 noise); `--json` also has `tilt` (spectral slope in dB/octave, 100 Hz-4 kHz; commercial mixes average -5). For anything with a pitch: `sharp` up to about 1.6 is soft, 1.6-2.0 bright, above 2.0 it bites (a pure tone already reads 1.0 at C6 and 1.5 at C7); `above5k` over 3 % is harsh. Hats, cymbals and shakers are 2.5-3.5 by nature: keep them quiet instead.

## Music (tempo, loops, styles)

Set `"bpm"` on a spec (or on a batch, a group or one layer) and every musical time in it is in **beats** instead of seconds: `at`, `dur`, the durations in `steps`, `step`, `gap`, `hits`, `every`. Performance and sound-design times (`strum`, instrument/sfx `params`, fx times, `tail`, `duration`) stay in seconds.

```jsonc
{
  "out": "funk_loop.wav", "bpm": 104,
  "beats": 16,                // hard length: 4 bars of 4/4
  "tail": 1.5,                // seconds of ring-out kept after the last beat (ignored with "loop": "fold")
  "layers": [
    {"type": "seq", "inst": "slap_bass", "step": 1, "steps": "E2:.5 -:.25 E2:.25 -:.25 G2:.25 A2:.5 -:.5 E3:.25 -:.25 D3:.5 E3:.5 | E2:1 -:1 G2:1 A2:1", "gain": 0.9},
    {"type": "seq", "inst": "clav", "step": 1, "steps": "-:.5 [G3,B3,D4]:.25 -:1.25 [A3,C#4,E4]:.25 -:1.75", "gain": 0.45, "at": 8},
    {"type": "pattern", "kind": "kick",  "steps": "X--x------X--x--", "bars": 4, "gain": 0.7},
    {"type": "pattern", "kind": "snare", "steps": "----X--o-o--X--o", "bars": 4, "gain": 0.55},
    {"type": "pattern", "kind": "hihat", "steps": "x-x-x-x-x-x-x-xx", "bars": 4, "gain": 0.25, "swing": 0.15}
  ],
  "fx": [{"type": "reverb", "mix": 0.14, "size": 0.45}, {"type": "compressor", "threshold": -16, "ratio": 2.5}]
}
```

- **`steps` for notes**: durations are beats (`C4:1` a quarter, `:.5` an eighth, `:.25` a sixteenth, `:.3333` a triplet eighth); a token without a duration lasts `step` beats (default 0.25, so set `"step": 1` for quarter-note lines). `|` is a bar line and is ignored. One-shot: `soundsynth seq sax "C4:1 E4:.5 G4:1.5" --bpm 96`.
- **`pattern` for drums**: `steps` is a grid, by default sixteenths with a tempo (`"step": 0.25` beats; `0.3333` for triplets, `0.125` for 32nd rolls). `x` = hit, `X` = accent (1.4x), `o` = ghost note (0.4x), anything else = rest; spaces and `|` are ignored. `"bars": N` plays the written pattern N times. `"swing": 0..0.6` delays every other step by that fraction of a step (0.15 lazy, 0.33 shuffle; or write true triplets with `"step": 0.3333`).
- **Length and loops**: `"beats"` fixes the length. `"loop": "fold"` makes a sample-exact musical loop: whatever rings past the last beat (release tails, reverb) is laid back over the start, which is what the next repetition would sound like, so the file loops with no gap, click or missing tail. (`"loop": true` is the crossfade loop for drones and engines, not for music.)
- **Mix by `gain`** (instruments are level-matched): kick 1.0, snare/clap 0.6-0.85, hats/shaker/ride 0.25-0.4, crash 0.3-0.5, bass 0.8-0.9, chords and pads 0.35-0.5, arpeggios 0.3-0.4, lead 0.6-0.8, counter-melody 0.4-0.5. A `distortion` on a layer brings it to full scale: drop that layer to 0.25-0.35. Master: a small `reverb` (mix 0.12-0.25) and a gentle `compressor` (threshold -16, ratio 2.5), `normalize` -2.
- **Per-note samples for a game's own sequencer**: render one file per reference pitch every 6-12 semitones (the engine re-pitches by a few semitones), all with the same spec apart from the note. Do not bake LFOs, tremolo or detuned pairs into them (re-pitching changes their speed: a wobble that drifts against the beat); add movement at runtime or keep it very slow.

**Style palette.** `styles.json` (next to the skill's `SKILL.md`; in the repo `examples/library/styles.json`, written by `examples/build_styles.py`) holds a complete 4-8 bar loop for each of these, a dozen lines each: find `"out": "<style>.wav"` and read that entry before writing your own.

| style | bpm | drums | bass | harmony | lead and colour |
|---|---|---|---|---|---|
| `lofi` | 70-85 | soft `kick`, `snap` + `brush` backbeat, dark `hihat`, swing 0.18 | `upright_bass` | `epiano` 9th chords | `felt_piano`, `vinyl` sfx bed, master `lowpass` 5000 |
| `jazz_swing` | 120-180 | `ride` in triplets, `hihat` on 2 and 4, `brush` | walking `upright_bass` | sparse `piano` stabs | `trumpet` (`mute`), `sax`, `vibraphone` |
| `bossa_nova` | 120-140 | `rim` bossa clave, `shaker` 16ths, soft `kick` | `upright_bass` root-fifth | `guitar` syncopated chords | `flute` |
| `blues_shuffle` | 90-120 | triplet grid: `kick`, `snare`, `hihat` | walking `finger_bass` | `electric_guitar` boogie 5th-6th | `harmonica` |
| `soul_ballad` | 60-80 | `kick`, `snap`, quiet `hihat` | `finger_bass` | `wurli`, `strings` pad | `sax` |
| `funk` | 95-115 | syncopated `kick`, ghosted `snare`, 16th `hihat` | `slap_bass` | `clav`, `muted_guitar` scratch | `brass` stabs |
| `disco` | 115-125 | four-on-the-floor, off-beat `openhat`, `clap` | octave `finger_bass` | `string_machine`, `clav` chick | `violin` line |
| `reggae` | 70-80 | one drop: `kick` + `rim` on beat 3, swung `hihat` | spacious `finger_bass` (`tone` 1100) | `organ` + `muted_guitar` off-beat skank | `trombone` |
| `latin_salsa` | 90-100 | `clave` 2-3, `conga` tumbao, `cowbell`, `timbale`, `guiro` | anticipated `upright_bass` | `piano` montuno | `trumpet` |
| `reggaeton` | 90-98 | dembow: `kick` every beat, `snare808` on "a" of 1 and "and" of 2 | `bass808` | `warm_pad` | `marimba` hook |
| `rock` | 110-150 | `kick`/`snare` backbeat, 8th `hihat`, `crash` | `finger_bass` eighths | `electric_guitar` power chords + `distortion` fx | `dist_guitar` |
| `metal` | 150-190 | 16th double `kick`, half-time `snare` | `finger_bass` + light `distortion` | `electric_guitar` gallops + `distortion` drive 16 | |
| `pop` | 100-120 | `kick`, `clap`, 8th `hihat` | `finger_bass` | `piano` chords | `soft_lead`, `synth_pluck` arp |
| `synthwave` | 90-110 | four-on-the-floor, `snare808` with reverb, `tom` fills | `bass` eighths | `string_machine` | `lead` + chorus, `synth_pluck` arp with delay |
| `house` | 120-128 | four-on-the-floor, `clap`, off-beat `openhat` | off-beat `fm_bass` | `piano` stabs, `warm_pad` | |
| `acid_techno` | 128-136 | four-on-the-floor, off-beat `hihat`, `clap`, `rim` | `acid` 16ths, accents by `@vel` | | |
| `drum_and_bass` | 165-175 | two-step `kick`, `snare` on 2 and 4 with ghosts | long `reese` notes | `glass_pad` | `bell` stabs with delay |
| `trap` | 130-150 | half-time `clap` on 3, `hihat` 16ths with 32nd rolls | long `bass808` | `warm_pad` | dark sparse `bell` (`bright` 0.6) |
| `chiptune` | 130-160 | bitcrushed `kick`/`snare`, short `hihat` | `chiptri` | fast `chip` arpeggio (`width` 0.125) | `chip` (`width` 0.25) |
| `atari_vcs` | 120-150 | `tia` `noise` (AUDC 8) hits | `tia` `bass` | — | `tia` `lead` (keep both voices on notes their grids share) |
| `orchestral_heroic` | 90-120 | `timpani`, `taiko`, `crash` accents | `cello` | `strings` chords | `french_horn` theme, `trumpet` answer, `harp` gliss |
| `baroque` | 90-110 | none | `cello` walking line | `harpsichord` broken chords | `oboe`, `violin` |
| `ragtime` | 90-105 | none | `piano` left-hand stride | | `piano` syncopated right hand |
| `lullaby` | 70-90 (3/4) | none | | `celesta` broken chords, `glass_pad` | `music_box` |
| `spooky` | 80-100 | `timpani` | | `church_organ` diminished chords, `celesta` ostinato | `theremin`, `tubular_bell` |
| `christmas` | 100-120 | `sleigh` eighths | `upright_bass` | `strings`, `french_horn` | `glockenspiel`, `tubular_bell` |
| `celtic_jig` | 110-125 (6/8) | `djembe` as bodhran | | `harp` chords | `violin` fiddle (`attack` 0.025), `whistle` |
| `bluegrass` | 110-130 | none (the `mandolin` chop is the snare) | `upright_bass` on 1 and 3 | `steel_guitar` boom-chick | `banjo` roll, `violin` |
| `polka_oompah` | 110-125 | `kick`, `snare` off-beats, `crash` | `tuba` | `accordion` off-beats | `clarinet` |
| `tango` | 110-125 | none | `upright_bass` | staccato `accordion`, `piano` | `violin` (`vibrato` 1.4) |
| `andean` | 90-110 | low `taiko` as bombo, `shaker` | `guitar` bass notes | `guitar`, `mandolin` (`tremolo` 12) | `pan_flute` |
| `middle_eastern` | 90-105 | `djembe` bass/slap (dum-tek), `tambourine` | | `strings` drone, `pluck` riff | `oboe` in Hijaz (D Eb F# G A Bb C) |
| `indian_raga` | 80-100 | `tabla` ge/na/ke | | `sitar` drone (root + fifth) | `sitar` |
| `japanese` | 70-90 | sparse `taiko`, `woodblock` | | `koto` arpeggios in the In scale (D Eb G A Bb) | `pan_flute` (`breath` 0.5) |
| `gamelan` | 90-100 | `gong` on the cycle | `handpan` | interlocking `gamelan` patterns | `gamelan` core melody |
| `ambient` | 50-70 | none | | `warm_pad`, `glass_pad` | `handpan`, `singing_bowl`, reverb mix 0.4 |

**P1 music additions.**

- Music P1 (compose.py): `a4` (concert pitch Hz, 415 / 432 / 442; compose-family layers and arrangement, default 440 bit-identical); `tuning` also accepts pelog_gamelan|pelog_9edo|pelog_solo|slendro_gamelan|slendro_5edo|slendro_solo; scales maqam_rast|bayati|saba|sikah|hijaz|nahawand, rast_aeu, pelog_*, slendro_* (cents, `CENTS_SCALES`); progression chords accept b/# degrees and 7b9 7#9 7#11 13 m7b5 (or ø) dim7 6 m6 6/9 7sus4 (`QUALITIES`, also as `C4:7b9` note chords); styles musette, flamenco, samba, country, boom_bap, dubstep, trance, afrobeat, military_march (45 total).
- Layer `midi` (midi_in.py): {"type":"midi","file":"x.mid","channels":{"1":"piano","3":{"inst":"strings","params":{}}},"drum_channel":10,"transpose":0,"speed":1,"a4":440,"max_seconds":null}; GM program -> instrument by family, channel 10 -> GM drum map; `read_midi(path|bytes)`.
- export.py: `write_audio(path, y, sr, bits)` and `render_to_file(spec)` choose .wav / .flac / .ogg / .opus / .mp3 by extension (soundfile); `soundsynth synth|seq|drum|sfx|say ... -o x.flac` and `soundsynth batch` use it.

**P2 additions (2026-11-27).**

- `world_winds2`: `signal_horn` (kind=bugle|clairon|trompe|lur|carnyx, snap=0/1 nearest natural harmonic, pitch=tube f0 Hz), `zampogna` (left, left_level, drone, tonic), `gaida` (drone, tonic, bag), `biniou` (drone, tonic, bombarde), `sheng` (chord=none|octave|fifth|fourth|fifth_octave), `hulusi` (drone, drone_hz), `chromatic_harmonica` (slide_at s, slide_ms), `bass_melodica`, `siku` (soplo, breath, seed), `quena` (breath, vibrato), `nose_flute` (breath), `multi_ocarina` (chambers=2|3, harmony semitones); layers `bugle_call` (call=taps|charge|reveille|hunt, kind, pitch, bpm, vel) and `siku_hocket` (steps, step, vel, params, jitter, seed).
- `world_strings2`: instruments `yangqin`, `cimbalom` (position, tremolo; cimbalom `pedal` 1 ring / 0 damped), `rebab`, `kamancheh`, `gusle`
  (bow params force/speed/bow_dist/skin_tension + contour bend/scoop/vib), `kemenche`, `gadulka` (sa, taraf, sympathetic), `viola_da_gamba`
  (kind treble|tenor|bass, frets), `violone` (frets), `viola_d_amore` (sympathetic), `biwa` (sawari, bachi), `geomungo` (stick), `dan_bau`
  (open; bend/vib = the lever), `sanshin`, `gayageum`, `dan_tranh` (bend/vib), `psaltery`, `baroque_guitar`, `theorbo`, `archlute`
  (position), `autoharp` (chord maj|min|7, width, strum), `appalachian_dulcimer`, `epinette_vosges` (drone, tonic), `celtic_harp`
  (kind lever|wire, levers, gliss, rate), `paraguayan_harp` (key, gliss, rate), `pedal_harp` (pedals "C D Eb F G Ab Bb", gliss, rate),
  `upright_piano` (bright, pedal, soft = half-blow), `honky_tonk` (detune cents, bright), `fortepiano` (moderator), `virginal`
  (kind muselar|spinett), `spinet`.
- world_percussion2 (P2 world membranophones/idiophones): drums `bata` (kind iya|itotele|okonkolo, head enu|chacha|both, stroke open|slap|muff), `tumbadora` (kind requinto|quinto|conga|tumba|supertumba, stroke), `bongo_del_monte` (head, stroke), `kendang` (kind gending|ciblon|ketipung, stroke dang|dhe|tung|tak|ket, bend), `rebana` (size, stroke dung|tak|pak, jingles), `agung` (tune, beat, stroke open|muted), `wadaiko` (kind shime|okedo|nagado|odaiko, stroke don|ka), `janggu` (stroke gung|deok|deong|roll, bounce), `buk` (tune, stroke head|rim|both), `goblet_drum` (kind doumbek|tombak, stroke dum|tek|ka|snap|roll), `bendir` (stroke, snare), `tar_drum` (stroke, size), `riq` (stroke, pairs), `ocean_drum` (dur, tilt, beads), `spring_drum` (excite shake|strike, turns, wire, coil, head), `cencerro` (size, stroke open|muted|mouth), `clash_cymbals` (kind turkish|bo|nao|xiaobo, stroke crash|choke, flam), `sizzle_cymbal` (rivets, gap), `hat_foot_splash` (open, splash), `tap_dance` (steps pattern string or name, bpm, style tap|flamenco, floor); instruments `kulintang`, `mbira` (kind dzavadzimu|nyunga|array, buzz, gourd), `marimbula` (box), `tank_drum` (kind tank|harmonic|small, mallet), `mineral_bar` (kind lithophone|glass_marimba|cristallophone), `gambang` (octave), `jegog`, `angklung` (rate), `tuned_cowbell`; sfx `herd_bells` (bells, activity, walking), `horse_bells` (gait, steps, bells, hooves). Helpers: helmholtz_hz, spring_modes, rayleigh_t60, bamboo_tube_length, bounce_times, ocean_beads, herd_events, tap_events, _chatter (loose-part contact above a gap).
- `electro`: `vintage_synth` (model=minimoog|moog_modular|prophet5|prophet5_rev3|juno60|juno106|jupiter8|cs80|obxa|arp2600|ms20|vcs3 or a `vintage_synth` preset; cutoff, res, chorus none|I|II|I+II, swell), `combo_organ` (kind=farfisa|vox|theatre, stops, vibrato), `omnichord` (chord maj|min|7, strum, spacing, sustain), `stylophone` (vibrato), `casio_vl1` (preset=piano|fantasy|violin|flute|guitar), `growl_bass` (rate, index, fb, drive), `neuro_bass` (rate, comb, detune); sfx `vl1_rhythm` (pattern rock|march|waltz|swing|bossanova|samba, bpm, bars), `lpc_speech` (text, pitch, rate, lang, seed); effects `fuzz_face` (fuzz, bias, level), `tube_screamer` (drive, tone, level), `big_muff` (sustain, tone, volume), `guitar_amp` (model=marshall|ac30|mesa, gain, treble, middle, bass, cab, level); layer `slide808` (steps, step, glide, decay, drive, punch, vel). Preset family `vintage_synth` (presets/vintage_synth.toml). `electric_guitar amp=` now also takes marshall|mesa|ac30.
- `wildlife.py`: `exotic_bird` (species= parrot (text= imitated words) | cockatoo | toucan | hummingbird | peacock | flamingo | penguin | albatross | pelican | crane | pheasant | partridge | quail | turtle_dove | eagle | kookaburra | loon | loon_tremolo | stork | vulture | lyrebird; repeats, tempo, pitch, seed), `night_chorus` (kind= tropical | coqui | tree_frog | toad | nightjar; frogs, temp, dur), `mammal_species` (species= camel | llama | zebra | giraffe | rhinoceros | hippo | kangaroo | koala | panda | cheetah | leopard | jackal | fox | bison | moose | elk | marmot | rabbit | rabbit_thump | hedgehog; calls), `marine` (kind= seal | sea_lion | walrus | orca | sperm_whale | snapping_shrimp | fish_grunt | fish_drum | sea_urchin | fish_school; length (sperm whale m), rate, muscle, diameter, count, dur), `insect_species` (kind= wasp | hornet | bumblebee | locust | dragonfly | beetle | termites | ant_colony | cicada | hive; species= green_grocer | okanagana | periodical | dog_day | mediterranean for cicada; count, proximity, dur), `animal_bell` (kind= sheep | goat | cow; animals, walk, dur), `animal_motion` (kind= wingbeat | paws_wood | claws | swim | dive; mass kg, dur). Scenes `scene kind=barnyard | cowshed | sheep_flock | beehive` (preset file `presets/farm_scene.toml`).
- daily_life: `footwear` kind=slippers|flip_flops|roller_skates|crutches|wheelchair|stilts (steps, speed, ground); `sport_hit` kind=ping_pong|badminton|punch_bag|gloves|fencing|kick|trampoline (height, count, speed);
  `kitchen` kind=spin|fridge_door|espresso|toaster|fryer|pressure_cooker (mains, dur); `city_machine` kind=parking_meter|vending_machine|turnstile|concrete_mixer|crane|garbage_truck|street_sweeper;
  `chime_clock` kind=westminster|cuckoo|grandfather (hour, quarter, bells=tubular_bell|church_bell, beat); `weather` kind=sleet|blizzard|gutter|tent|car_roof (intensity, wind, ice);
  `water_place` kind=spring|well|canal|harbour|under_ice (depth, width, swell, ice); `biome` kind=savanna|amazon|mangrove|coral_reef|pack_ice|boreal_forest|rice_paddy|oasis|high_mountain (also `scene kind=`);
  `transport` kind=hovercraft|rowing|gondola|kayak|carriage|combine|cable_car|chairlift|monorail|maglev|reentry|lunar_rover (speed).
- `shouted_speech` (sfx): `text`, `kind` shout|announcer|sergeant, `voice` male|female|child, `lang`, `seed` — speech at shouting effort (F0 x1.7-2, flatter tilt, pressed, slower, exclamatory). Python: `vocal_styles.shout_speech(text, sr, kind, voice, lang, **speech_params)`.
- `opera_singer` (instrument, E2-F6): `kind` auto|bass|baritone|tenor|mezzo|lyric_soprano|coloratura, `vowel` (syllable), `lang` it|fr|de|la|en|es, `vibrato` (+-cents), `vib_rate`, `seed`.
- `sing` / `satb` layers, `voice`, `vocal_choir`: `lang` now also fr|de|it (speech_fr / speech_de / speech_it G2P); `voice: "coloratura"`; `style: "opera"`.
- speech (all `say` layers): `*word*` marks emphasis (raised accent, longer, later accents compressed); lang=fr has French intonation (rhythmic groups, continuation rises, est-ce que / wh questions).
- spec `layout`: 5.1 | 7.1 | ambix1 | ambix2 | ambix3 | binaural (stereo = unchanged default); per top-level layer `azimuth` (deg, 0 ahead, +90 right), `elevation`, `lfe` (0..1). CLI `soundsynth render --layout 5.1`. multichannel.render_multichannel / render_to_file / write_wav_ext / speaker_gains / ambix_gains.
- layer `ornament`: inst, orn (none|trill|mordent|appoggiatura|turn|gliss|cut|roll|gamaka|bend), steps with per-note `~orn` ("A4:1~trill") or step dicts {"orn"}, key, scale, tuning, rate, span, bend, transpose, params.
- effect `binaural_hrtf`: az, el, hrtf (kemar|parametric|path). Measured MIT KEMAR set shipped (soundsynth/data/hrtf_mit_kemar.npz).
- effect `place_reverb`: place (york_minster, st_albans_lady_chapel, hamilton_mausoleum, elveden_marble_hall, maes_howe, newgrange, creswell_crags, gill_heads_mine, bottle_dungeon, trollers_gill, koli_forest, tyndall_bruce_monument, terrys_typing_room, genesis_live_room), mix, ir_dir (else $SOUNDSYNTH_IR_DIR, else ~/.soundsynth/ir), ir (any wav).
- compose: `tuning` meantone | werckmeister3 | vallotti | kirnberger3 | young (optionally ":D" = tuned on D; follows the layer `key`), edo19 / edo24 / edo31 / edo53 (any edoN 5..72); scales shruti22, raga_yaman / bilawal / bhairav / todi / darbari / bhairavi / kafi / khamaj. scale_offsets(scale, tuning, key).
- compose: `meter` "7/8", "9/8", "5/4", "11/8" (Balkan 2+2+3+2+2), aksak_9_8, lesnoto, kopanitsa, tintal, rupak, jhaptal, bell_12_8; `groups` "2+2+3" overrides the grouping (shared by arrangement parts). meter_info(meter, groups).

**P3 additions (2026-11-27).**

- `early_folk`: `crumhorn` (breath), `shawm` (bell, breath), `sackbut`, `cornett` (vibrato), `serpent` (uneven), `ophicleide`, `dungchen` (snap, length, growl), `dungkar` (pair), `nyckelharpa` / `hardingfele` / `crwth` (bow params + contour, sympathetic, drone; crwth octave, thumb), `electric_bass` (kind fretted|fretless, strings 4|5|6, tone, mwah, slide, slide_time, vib, pickup_pos), `upright_slap` (slaps, click), `musical_bow` (kind mouth|braced, harmonics, brace, gourd), `monochord` (bridge, sympathetic), `mouth_harp` (kind morsing|khomus|kubing, rate, harmonics), `pianet` (pickup N|T, decay), `electric_grand` (bright, chorus), `rhodes_bass` (drive, decay).
- `odd_percussion`: drums `water_drum` (size, air, shell, stroke hand|stick, decay; `water_drum_hz`), `friction_drum` (kind zambomba|rommelpot, tune, strokes, rate, pressure, seed), `roto_tom` (tune, turn, turn_end glide, decay; `roto_hz`), `body_percussion` (stroke thigh|chest|clap|cupped|snap|stomp, steps letters c k t h s p / patterns stomp_clap hambone body_roll, bpm, seed; `body_events`); instrument `tabla_tarang` (span G3-G5, stroke na|tin|tun, decay); sfx `bullroarer` (orbit, radius, width, twist, distance, dur, seed; `bullroarer_hz`), `humming_top` (radius, slots, spin, dur, seed; `humming_top_hz`).
- `world_voices`: `world_vocal` (sfx, kind=qawwali|call|joik|pygmy|kecak; tonic, tempo, cycles, maqam (call), echo, instruments (qawwali), men (kecak), seed), `voice_quality` (instrument, quality=child|elderly|hoarse|cold, voice, vowel, lang, seed), `supporter_chant` (sfx, kind=unison|call_response|clap; bpm, bars, crowd, tonic, call, drums, seed). Speech presets `voice=elderly_male|elderly_female|hoarse|cold`; choir styles `elderly`, `hoarse`. Plans / parts helpers: `qawwali_plan/parts`, `call_plan`, `joik_plan`, `pygmy_plan/parts`, `kecak_parts`, `supporter_plan/parts`.
- `industry_misc`: `industry kind=foundry|band_sawmill|circular_sawmill|platen_press|rotary_press|loom|watermill|windmill|hand_pump rate= dur= seed=` (rate: impressions or copies/h, picks/min, wheel or sail rpm, strokes/min); `medical_device kind=mri|ct_scanner|ultrasound|defibrillator sequence=spin_echo|gradient_echo|epi|diffusion rate= dur= seed=` (rate: MRI 1/TR, ultrasound bpm); `toy_motion kind=spinning_top|yo_yo|baby_rattle rate= dur= seed=`; `combustion kind=embers|gas_explosion|wood_stove dur= seed=`; `rubber_metro speed= phase=run|start|stop switch=0|1 dur= seed=`. Laws exposed: `tooth_hz`, `loom_times`, `mill_rates`, `pump_strokes`, `pour_window`, `mri_gradient`, `doppler_hz`, `defib_whine_hz`, `top_spin`, `precession_hz`, `yoyo_fall_time`, `deflagration_env`, `flue_hz`, `guide_joint_times`.
- `wild_misc`: `lizard` (kind=scurry|hiss|tokay|iguana_hiss|iguana_tail, ground=leaves|sand|rock, stride, calls, dur, target), `alligator` (bellows, gap, size, dance), `meteor` (kind=electrophonic|hiss|boom|bolide, diameter, speed, altitude, flight, gap; hiss DESIGNED), `meteorite_impact` (mass, speed, distance), `vlf_radio` (kind=whistler|chorus|sferics|mix, dispersion, echoes, rate, dur), `space_bed` (DESIGNED: kind=solar_wind|saturn|jupiter, dur, shock), `blowgun` (length, speed, distance, target), `boomerang` (radius, speed, spin, catch), `nunchaku` (spin, dur, clacks), `bolas` (whirl_s, spin, speed, distance), `harpoon` (kind=gun|hand, speed, line, distance, target=water|flesh|wood), `broadside` (guns, interval, length, distance, echo). Helpers: `heard` (source along a 2-D path, Doppler + 1/r), `whistler_freq`, `chorus_plan`, `meteor_boom_period`, `crater_diameter`, `ejecta_span`, `boomerang_path/radial`, `bolas_wrap_times`, `broadside_plan`, `harpoon_plan`, `tokay_plan`, `scurry_plan`, `dance_plan`, `kolmogorov_noise`.
- `mix_tools`: sfx `jfxr` (preset pickup|laser|explosion|powerup|hit|jump|blip|none, seed, mutate, wave, every jfxr knob in its own units: attack/sustain/decay s, freq/freq_sweep Hz, jump1/jump2 %, duty %, flanger ms, bit_crush, lowpass/highpass Hz, compression, level, soften); fx `ott` (depth, upward, downward, time, out_db), `transient_shaper` (attack dB, sustain dB, attack_time, release_time), `ms_eq` (channel mid|side, kind, freq, gain, q), `dereverb` (t60, amount, floor), `denoise` (learn, reduction, over); helpers `lead_step`/`lead_voicing`, `divvy`, `ddm` (+ `DDM_DRUMS`, `DDM_SCAT`), `kpa`, `fract`, `dice_game`, `jfxr_params`, `jfxr_render`.
- compose: chords/pad `voicing="close"|"lead"` (lead = rule-based 4-voice leading); melody modes `dice` (dice-chosen bars), `ddm` (stochastic binary subdivision, `lines` overrides the scat table), `fract` (fractal fill of a per-bar contour, `res` beats, `ruggedness`).

**Measured-data round (2026-11-28).**

- speech: `prevoice` now tri-state, default None = on for lang=ru|ar, off elsewhere (es unchanged: True gives 138/110/108 ms).
- speech: lang=ru stops: unaspirated short-lag VOT (initial 18/20/38 ms, medial 18/18/35 ms), b d g prevoiced 70/75/78 ms utterance-initially.
- speech: lang=ar stops: VOT by following vowel a/u/i (word-initial) or medial value, b d ḍ prevoiced; new phonemes TQ (ṭ) and DQ (ḍ) (pharyngealised, `emph=True` in PH, shorter VOT than T); vowel after an inner hamza starts 12.5 ms after the release (no aspiration).
- speech tables: RU_VOT, RU_LEAD, AR_VOT, AR_LEAD, AR_GLOTTAL_VOT, LANG_STOP_ASP, PREVOICE_LANGS, helper _lang_stop; VOT_LANGUAGES["russian"], VOT_SENTENCES["arabic_palestinian"|"arabic_najdi"].
- `upright_piano` / `honky_tonk`: the bank's soundboard is the measured upright board (`presets/soundboard.toml [upright]`: 10 modes 81-303 Hz, eta 0.02, one mode every 19.5 Hz to 1.1 kHz, 9 kg, bridge conductance n/(4M)).
- `honky_tonk` `detune` help: 2-4 cents = just out of tune; above = the honky-tonk effect.
- `fortepiano`: span F1-F6; strung as Anton Walter c. 1790 (`world_strings2.WALTER_1790`: measured speaking length, gauge and wire per key, red brass / brass / iron from F2); param `a1` (440; 415 = the Walter's pitch, 435 = restored 1813 Viennese pitch). `forte_string(freq, a1=440)` returns {d, rho, E, L}.
- `bank_piano.note(board=..., string=...)`: `board` = {modes, eta, spacing, mass, plate_hz} (modal soundboard + plate conductance); `string` = {d, rho, E} plain wire whose B replaces the Steinway's. Helpers `bank_piano.modal_board`, `board_conductance`, `string_B`.
- `rhodes_bass`: bell moved to the bass strike line (0.37 of the tine): `early_folk.rhodes_bass_bell()`.
- `banjo`: one definition only; open G strings from `presets/banjo_tuning.toml`; new params `tuning` ("open_g" | "generic") and `head_tension` (1.0; head modes x sqrt); span D3-C7; 632 Hz Q 2.1 bridge formant + 3 head modes Q 100. Helpers `banjo_string`, `banjo_head_modes`, `banjo_formant`, `banjo_tuning`.
- compose: arp mode `forward_roll` (arp layer and compose arp role; `drone` key on the arp layer, default 67); `arrangement` gives the banjo arp part `mode="forward_roll"` (bluegrass), overridable via `parts={"arp": {"mode": ...}}`.
- `_pluck_string(radius=None)`: wire radius pass-through.
- `vintage_synth`: new params `glide` (-1 = model's; s), `glide_shape` (rc | ota, empty = model's), `glide_from` (Hz the note glides from, 0 = none); new model `tb303` (slide only: saw + diode ladder, glide 0.066 rc). Preset fields `glide`, `glide_shape`, `glide_down` in presets/vintage_synth.toml.
- layer `vintage_line` (soundsynth/electro.py): monophonic legato vintage_synth line with portamento: steps, step, model, glide, glide_shape, cutoff, res, chorus, swell, vel; consecutive notes share one gate, a rest ends the phrase.
- `electro.glide_track(targets, sr, glide, shape, down)`; `electro.OTA_KNEE`.
- layer `ornament`: new ornament `grace`; keys `grace_mode` (steal_prev | steal_main, empty = steal_prev for grace, steal_main for the others) and `bar` (bar length in time units, 0 = 2 s reference); `multichannel.grace_time(bar)`, GRACE_C60, GRACE_BETA, GRACE_BAR, GRACE_MODES.
- multichannel layouts `5.1.2`, `5.1.4`, `7.1.4` (3-D VBAP, height masks); `speaker_gains(az, layout, elevation=0)`; `HEIGHTS`; layer key `width` (alias `spread`, degrees, default 60; 0 = fold to mono) for stereo layers.
- `physical.space.vbap3_gains(azimuth, elevation, triplet)`.
- mix_tools: `mozart_data()`, `mozart_measures(rolls)`, `mozart_dice(rng, bars=16, hand="both", eighth=0.5, transpose=0, repeats=False)` -> (events, rolls, measures), `mozart_dice_spec(seed=1, inst="piano", bars=16, repeats=False, gain=0.8)` -> render-ready group (bpm 80, one seq per hand). Data: soundsynth/presets/mozart_dice.toml (family `mozart_dice`, read directly, no schema).
- compose melody mode `dice`: new layer keys `table` ("own" default | "mozart": the real 1787 table and measures, one table bar per compose bar, an eighth = meter/3 beats, transposed to the key) and `hand` (both | left | right, mozart only).
- effect `place_reverb`: places `jack_lyons_hall`, `st_patricks_church` shipped (soundsynth/data/openair_irs.npz), no download; `multichannel.SHIPPED_PLACES`, `shipped_ir(place, sr)`.
- effect `velvet_reverb` `preset`: + york_minster | st_albans_lady_chapel | innocent_railway_tunnel | st_andrews_lyddington | central_hall_york (measured octave T30 as band T60 targets; `reverbs.PLACE_T30`).
- sfx `space_bed`: kinds + mars | venus | uranus | neptune; new params `ingenuity=(False, ...)`, `laser=(False, ...)`, `distance=(2.0, "mars: m ...")`. Helpers `wild_misc.mars_gain(f, r)`, `mars_propagate(x, r)`, `mars_wind(n, rng)`, `mars_spark(rng)`, `pws_chain(y)`; `_whistler` takes an optional `band`.
- `world_t.DUDUK_REED`: the duduk's own reed for `tubes._reed_voice(reed=...)` (480 Hz, Q 3.3, H0 0.3 mm, closing 4.5 kPa). `BLOWN["duduk"]` gains `reed`, `pressure` (0.7). `_blown` reed branch: up to 3 pilots, bore asked 0.8..1.25 x the note.
- `tubes._reed_preset` accepts a dict of REED keys (an instrument's own reed).
- `family_v.free_reed_voice` / `_free_reed_raw`: pitch law freq (1 - droop (P - FREE_REED_P_REF)), P = 0.2 + 0.8 vel kPa; blade natural frequency = note / (1 + shift); first blade mode retuned by pilots (all presets now). New: `FREE_REED_P`, `FREE_REED_P_REF`, `MUSETTE_BEAT`, `musette_beat(f, at_a4)`, `FREE_REED_TOP`, internal `_free_reed_run`. Removed: `FREE_REED_SHIFT`, preset field `cents`.
- presets/free_reed.toml: new fields `shift` (sounding / natural - 1), `droop` (1/kPa); `cents` removed.
- `accordion_reed`: `musette=(4.1, "Hz the sharp reed beats against the in-tune reed at A4; grows with pitch (0 = none). Real accordions 0.5..7")`, `musette_low=(3.7, "Hz the flat third reed beats at A4 (0 = none)")`.
- `tubes.FREE_REED_TRACK`, `tubes.FREE_REED_HARMONIUM_TRACK`: `free_reed(freq=...)` raises ValueError outside them, and for reed="harmonium" with kind="+-" (it never speaks).
- physics.cymbal_wash(y, rate, pre, velocity=1.0, scale=1.0, rng=None, top=None): adds a cymbal's high-frequency energy cascade (octave noise bands 1 kHz..20 kHz, per-band measured T60, build-up `rise`, level ∝ velocity²) to a body signal. Used by CymbalPlate and more_drums china/splash/ride_bell.
- physics.CYMBAL_PRESETS: preset family `cymbal` (soundsynth/presets/cymbal.toml: crash, ride, hihat, china, ride_bell; fields t60_1k, t60_4k, t60_8k, t60_16k, damping, wash, rise, tilt).
- physics.CYMBAL_TOP_HZ = 20000.
- fdstring.SITAR_BRIDGE = (position, depth): the sitar_fd bridge.
- No new user-facing drum/instrument parameters.

### Open object export, 9.1.6, taraf, plate cymbals, fortepiano lengths
- spec `layout`: `9.1.6` (BS.2051 system H subset as named by IAMF 2.0: mains ±30, wides ±60, sides ±90, backs ±135, tops ±45 / ±90 / ±135 at 30°; channels FL FR FC LFE BL BR FLw FRw SL SR TFL TFR TBL TBR TSL TSR, channel mask 0) and `adm`: one track per object (a stereo layer = two objects) in a RIFF/BW64 .wav with ADM metadata (ITU-R BS.2076-2 `axml`, BS.2088 `chna`), static polar positions (ADM azimuth = -soundsynth azimuth), layer `name` names the object; `lfe` sends are not exported; non-.wav outputs refused. multichannel.adm_xml / chna_chunk / write_adm / read_adm. An `.iamf` output (export.render_to_file) writes an AOM IAMF IA Sequence: LPCM (ipcm, little endian, 24 bits default; 16/32/44.1/48/96 kHz only), 1024-sample frames with end trim, one Audio Element (channel-based: stereo, 5.1, 5.1.2, 5.1.4, 7.1, 7.1.4, 9.1.6 = expanded layout 8, profile base-enhanced; scene-based ambisonics mono for ambix1..3), one Mix Presentation (ungated BS.1770 loudness + digital peak); binaural / adm refused. soundsynth.iamf.write_iamf / iamf_bytes / read_iamf.
- `sitar`: params `sympathetic` (0.25, taraf level), `sa` (138.59 Hz), `raga` (bilaval | yaman | bhairav | kafi | khamaj | bhupali), `taraf` (13 strings); both models. world_strings.RAGA_TARAF; `_taraf(sa, n, raga="bilaval")`.
- `vk_cymbal`, `plate_crash`: the measured HF cascade (physics.cymbal_wash) added over the plate (plates.VK_CYMBAL_WASH, PLATE_CRASH_WASH). **Default sound changed** (brighter).
- physical.bank_piano: `string` may carry `L` (m) and `mh` (kg): with `L` the wire's length, mass and pitch tension set the string; the hammer mass, felt stiffness and hysteresis scale with the string mass (Steinway ratio) unless `mh` is given.
- `upright_piano`, `honky_tonk`: plain strings from world_strings2.HAMILTON_UPRIGHT (Fletcher 1964 Table I, keys 31-88); `upright_string(freq)` (None in the wound bass).

## Speech (spoken letters, numbers, short words)

A built-in Klatt-style formant synthesizer (no models, no downloads; `effort` raises F1 and flattens the spectral tilt, `diplophonia` alternates the periods) for short spoken cues: letter names, numbers, and short game words/phrases ("fuel low", "level up", "game over"). English by default; Spanish with `lang=es`, French with `lang=fr`.

```
soundsynth say "G" -o say/g.wav
soundsynth say "fuel low" -p voice=female -o say/fuel_low.wav
soundsynth say "G" -p lang=es -o say/g_es.wav                      # "ge" /xe/
soundsynth say "level up!" --show -o say/level_up.wav               # --show prints the phonemes it used
soundsynth say "JH IY1" --phonemes -o say/g_raw.wav                 # raw ARPAbet
```

Layer (all common layer keys work: `at`, `gain`, `fx`, `repeat`/`every`):

```jsonc
{"type": "speech", "text": "fuel low", "params": {"voice": "female", "rate": 1.1}}
{"type": "speech", "text": "S", "params": {"lang": "es"}}          // "ese"
{"type": "speech", "phonemes": "F Y UW1 AH0 L | L OW1"}            // raw ARPAbet, "|" = word break, "_" = short pause
{"type": "speech", "text": "go /G OW1/ now"}                       // /slashes/ inside text = raw phonemes
```

Params (`soundsynth list speech`):

| param | default | meaning |
|---|---|---|
| `voice` | `male` | `male`, `female`, `child`, `whisper` (unvoiced); robots/creatures: `robot` (monotone + ring-mod), `android` (clean, snapped pitch, faint ring + chorus), `synth` (vocoder-style saw carrier, semitone-snapped), `bad_robot` (bit-crushed, stutters/dropouts/pitch hiccups), `evil_robot` (very low, octave-down sub, slow ring, overdrive), `monster` (huge tract, growl, distortion), `giant` (big slow natural), `alien` (tiny tract, high, warbling ring), `ghost` (swimming whisper) |
| `pitch` | from voice | base F0 in Hz or a note name (male 115, female 205, child 280, robot 100, evil_robot 62, monster 58, alien 240); every preset still takes `pitch`/`formant_shift`/`rate` overrides |
| `rate` | 1.0 | speed multiplier |
| `formant_shift` | from voice | vocal-tract size: 0.85 = big/deep, 1.16 female, 1.28 child |
| `breath` | from voice | breathiness 0..1 |
| `vibrato` | 0 | depth in semitones |
| `intonation` | `auto` | `statement` (falling), `question` (rising), `exclaim`, `flat`; `auto` follows a final `?`/`!` |
| `emphasis` | 1.0 | pitch-accent strength |
| `lang` | `en` | `en`, `es` or `fr` |
| `gap` | 0 | extra seconds between words (countdowns, spelling) |
| `locus` | `class` | `class` or `place`: labial stops follow the vowel's F2 almost fully (slope 0.95) and velar onsets may fall to 750 Hz before back vowels |
| `seed` | 0 | tiny jitter/noise variation between takes |

Text handling: a lone letter (or an all-caps token of 2–5 letters not in the dictionary, e.g. `GPS`) is spoken as letter names; digits become number words (`21` → "twenty one"; Spanish "veintiuno"); `,` `.` `!` `?` split phrases with a pause. English words come from a built-in dictionary (`soundsynth list words`: numbers, letters and ~250 common game words — go, ready, level, up, fuel, low, bomb, shield, magnet, turbo, time, game, over, perfect, combo, bonus, score, win, lose, danger, warning, coin, lap, left, right...) with a rough letter-to-sound fallback for anything else — check odd words with `--show` and pass phonemes if it guesses wrong. Spanish uses spelling rules (Castilian: `z`/`ce`/`ci` = TH, `j`/`ge` = X, `r` tap / `rr` trill, stress from accents and the penultimate rule), so any Spanish word works. English words missing from the built-in dictionary are looked up in the bundled CMU Pronouncing Dictionary before the letter-to-sound fallback. French (`soundsynth/speech_fr.py`) uses spelling rules (nasal vowels `an/en/on/in/un`, silent final letters and `-ent`/`-es`, `eau/ou/oi/eu`, `ill`, `gn`, soft `c`/`g`, `s` between vowels, `-tion`, schwa, accent on the last full vowel), an exception dictionary (numbers, `est`, `femme`, `ville`, `monsieur`, pronounced finals...), French numbers (`97` → "quatre-vingt-dix-sept"), elision (`l'`, `c'est`, `qu'`) and liaison (`les amis` → L E Z A M I, `on a`, `c'est un`): `soundsynth say "attention, ennemi en approche" -p lang=fr`.

Phonemes (`soundsynth list phonemes`), ARPAbet with stress digit on vowels (1 primary, 2 secondary, 0 unstressed):
- vowels `IY IH EH AE AA AO UH UW AH AX IX ER AXR`, diphthongs `EY AY OY AW OW`, Spanish pure vowels `A E I O U`, French `YY` (lune) `EU` (deux) `OE` (peur) `EH`, nasal vowels `AN ON IN`, glide `UY` (huit), uvular `RH`
- stops `P B T D K G`, fricatives `F V TH DH S Z SH ZH HH X` (X = Spanish jota), affricates `CH JH`
- nasals `M N NG`, liquids/glides `L R W Y`, flap/tap `DX`, trill `RR`

Tips:
- Output is dry mono; `normalize: -3` is a good level. A touch of `reverb` (mix 0.08–0.15, size 0.3) makes it sit in a mix; `telephone` (+ `distortion` light) = radio/announcer; `voice: robot`/`android`/`synth` = computer, `bad_robot` = broken machine, `evil_robot`/`monster` = villain/boss, `alien`/`ghost` = otherworldly (character voices are mono and dry — add fx on top); `pitch` + `formant_shift` 0.85 = giant/boss voice.
- Keep utterances short (1–4 words). It is intelligible but clearly synthetic; single letters and numbers are the strongest, long sentences the weakest.
- Weakest sounds: `TH`/`DH`/`F`/`V` (quiet, easily confused), `NG`, and the letter-to-sound fallback for unknown English words.

## Pinball / mechanical foley

Real machines are mechanism, not music: build them from these instead of `bell`/`glass`/`marimba` (tonal mallets make a table sound like a bell tree). Each is a short noise transient + inharmonic steel modes that die in tens of ms + a wooden-cabinet thump.

- `solenoid` — any coil or relay: `size` 0 (relay/switch tick) .. 1 (big coil), `metal` ring, `thump` cabinet thud, `bounce` armature rebound (the "ka-chak"). Use size 0 for menu ticks and switch hits.
- `flipper` (`force`, `buzz` AC coil hum), `pop_bumper` (`tone` 0.6..1.6 tells bumpers apart), `slingshot` (`tone`), `knocker` (the replay/extra-ball BANG; `size`, `rattle`).
- `steel_ball` — ball impact, `surface` metal (rail/post clank) | wood (tock) | rubber (thup) | plastic (target/ramp clack), `force` 0..1.
- `ball_roll` — steel ball on a wooden playfield, `speed` 0..1; loop it with `"loop": 0.3`.
- `spinner` — one flap tick per pass (`spins` > 1 = a decelerating whirr); `spring` — plunger, `action` pull (creak tick) | release (rod slam + boing), `tension`.
- Solid-state sound board (80s pinball/arcade speaker): `chirp` sfx (pitch sweep with `warble` LFO, `steps` for stepped bip-bips, `bits` DAC grit) and the `board` instrument (gritty pulse with a pitch blip on every note) for score blips and jingles; `chiptri` makes the bass. Recipe: foley layer + one short `chirp`/`board` blip = a scoring hit (e.g. `pop_bumper` + square `chirp` 980→330 Hz 0.07 s `bits` 5 at gain 0.3).

## Design recipes (what tends to sound right)

- **UI / notification**: short (0.1–0.6 s), C5–C6 (up to C7 only with `glass`/`celesta`/`glockenspiel`/`music_box` at `vel` ≤ 0.7), `bell`/`glass`/`marimba`/`kalimba`/`celesta`, a small `reverb` (mix 0.15–0.3, size 0.3–0.5). Two rising notes = positive, two falling = negative. Keep `normalize` at -1 to -3 dB. Build a UI set from small variations of one or two sources, in the key of the menu music, one tone per action; keep loud UI out of the 2-4 kHz piercing zone and away from phone ringtones.
- **Wall proximity / radar**: `sfx proximity` with `rate` 2 (far) → 12 (close); or a `beep` layer with `repeat`/`every`.
- **Stingers**: `seq` 3–6 notes, 0.08–0.15 s each, ending on a longer note or chord; layer a `pad`/`strings` chord underneath at `gain` 0.4–0.6; master `reverb` mix 0.2–0.35. For a flavour, borrow the lead and harmony instruments of a style from the palette in "Music" (`koto` + `pan_flute`, `banjo` + `violin`, `harpsichord` + `oboe`...).
- **Win / fanfare**: `brass`, `trumpet` or `lead` arpeggio up a major triad ending on the octave chord, `french_horn`/`strings` underneath; add `crash`, `timpani` or `taiko` at `at: 0`; `chip`+`bitcrush` for retro.
- **Game over**: descending minor line (`piano`, `felt_piano`, `cello`, `chip`, `organ`), slow `pad`/`warm_pad` minor chord, `powerdown` sfx, `taiko`/`kick808`/`gong`; darken with `lowpass` 1500–3000 or `muffle`; long `reverb` (size 0.8).
- **Impacts**: `hit`/`punch`/`explosion` + `kick` layer for weight; `distortion` for crunch; `lowpass` sweep for distance. For physics impacts render soft / medium / hard sets (velocity bands, e.g. under 15 %, 15-40 %, over 40 % of the maximum) rather than one file scaled by the engine; more than 4 hits within 0.3 s → one "many" file.
- **Layering rule of thumb**: 2–4 layers; one body (low), one transient (click/noise), one tail (reverb/pad). Sum gains ≈ 1–1.5, normalize handles the rest.
- **Dialogue over a mix**: give the voice layer a higher `priority` than music and sfx (each step ducks lower layers by 3 dB, 12 dB at most; engines typically drop SFX and music to 0.2, -14 dB, while dialogue plays), or add `"duck_band": [500, 4000]` on the music and effects layers to notch the speech band instead of lowering everything. High-pass voices at 100-150 Hz (male) or 150-200 Hz (female).
- **Ambience beds**: a stereo bed, never true silence (room tone at least), plus mono one-shots of the recognisable details (an owl, a dog, a door) for the engine to scatter (e.g. every 3-8 s); layer far / mid / close. Never one long loop with a recognisable event in it: render about 6 `loop` files of 2-8 s (~30 s in all) for random playback. Layers of co-prime lengths (7, 9, 11 s) repeat only after their least common multiple; never stack identical copies 1-35 ms apart (comb filtering). Distant rumbles can go at 11-22 kHz (`sr`), crickets and other high sounds need 44.1 kHz.
- **Variations**: footsteps, impacts, creatures, debris: render a set with `"variants"` (4-8 files) for the engine to shuffle without repeating the last one. Keep `vary.pitch` subtle (0.95-1.05, at most 0.8-1.1) and vary gain more than pitch for creatures and footsteps; weapons tiny or none; dialogue never. UI, pickups and other "information" sounds stay identical. Render explosion body, debris and tail as separate sets (N sets recombine into 2^N − 1 mixes); fragments under 0.4 s chained at random (radio crackle, fire, robot beeps) make long beds from a few files. Without `"variants"`, change `vel`, `transpose`, `params.decay`, effect `mix` or `seed` by hand and name files by intent (`ui_confirm_soft.wav`).
- **Weapons**: firing interval = 60 / RPM (600-1,200 RPM: 0.05-0.1 s). Held fire: a short dry shot retriggered by the engine plus a separate release tail; above ~1,500 RPM a seamless `loop` plus a tail. Sharper crack on the first shot of a burst. Render a distance set (dry, medium, distant, echo) with `distance` rather than low-passing one file.
- **Character and surface sets**: a character needs dodge, double jump, light / heavy land, footstep, death, pain small / medium / large, gib; footsteps and impacts per surface (stone, dirt, foliage, glass, water deep / shallow, metal, snow, wood, sand, energy, flesh).
- **Adaptive music**: escalate fast (transition `quantize: "beat"`, a stinger masked by the action), calm down slowly (`"bar"`, through an outro state; crossfades 1-2 s in, up to 5 s out). 4-8 bar loops with a few varying parts last for minutes. Add a "bored" state that fades to silence after a few minutes without events. `first: true` for loops that fold their tail. Keep stems short (a long stem delays a remix until it restarts). Pitched stingers fit only their chord; percussive ones fit anything.
- **Chip music**: lead on one pulse, harmony on the other, bass on triangle (NES) or wave (Game Boy), drums on noise; chords as fast `arp`; echo = the lead repeated a few frames later, quieter, on the second pulse; boss loops 1-2 sections of 8-10 bars, overworld longer; transitions by a 1-2 bar rising scale. On `tia` keep both voices on notes their grids share.

## Typical agent workflow

1. `soundsynth list --json` once, cache it.
2. Write one batch JSON per folder/category with descriptive `out` names.
3. `soundsynth render batch.json --quiet`; read the `N rendered, M failed` line and fix any `ERROR in spec #i` lines.
4. `soundsynth info` on outputs if you need to verify durations/levels. `soundsynth play` to audition (blocks until done).

## Vehicle engines (`car_engine`)

`{"type": "sfx", "kind": "car_engine", "params": {"rpm": 3000, "load": 0.6}}` is a physically-modelled combustion engine: per-cylinder firing pulses (4-stroke, fixed per-cylinder strength = the lope), exhaust pipe comb + body resonances + muffler lowpass that opens with `load`, a low exhaust burble and intake breath modulated by the firing. Params: `rpm` (crank speed), `cylinders` (4), `load` 0..1 (throttle: brighter, more intake), `rough` 0..1 (uneven firing, jitter, misfires), `pipe` (exhaust delay s, longer = throatier), `body` 0..1, `bright` 0..1 (0 = road car from the cabin, nothing above ~2.5 kHz; raise for an open sporty exhaust with combustion rasp), `seed` (engine character), `dur`. `model`: `classic` (default), `ptr` (pulse train and resonators: pulse exponent ν 0.9, envelope α 7.6-11.5 and β 1.15-2.3 /rad with `load`, per-cycle jitter sd 2/720 of a cycle, `inharm` 0..1 a Gaussian bump of detuned partials up to ±8 %), `pd003` (the four-cylinder Pd engine003 patch: 1/(1+x²) pulses, two cross-fed paths, four 50 ms guides). Keep `bright` at 0 for the player's own car: sharp/raspy engine timbres read as piercing and "too loud" long before their level is.

- **Engine bank for a player car:** render 4–6 loops at fixed rpm (e.g. 1100, 2000, 3000, 4200, 5600; `"loop": 0.3`, `duration` 3.3) and at runtime equal-power crossfade the two nearest, each played at `rate = rpm / renderedRpm`. One sample pitched across the whole range sounds like a tape speeding up. Export batch: a 300 rpm/s run-up from max(1000, 1.3 × idle) to the limiter − 100, free revs, then 5 s loops (50 ms crossfade) every 500 rpm with throttle min(1, 0.25 + 0.75 rpm / limit), e.g. `car_engine(rpm=r, load=min(1, .25 + .75 * r / 7500), dur=5)` for r = 1000, 1500 ... 7000.
- **Ignition / stall:** chain short `car_engine` layers — cranking is `rpm` 220–300 with `rough` 0.9 and a starter-motor `synth` saw with tremolo; a catch is a burst at 2300–2600 then settling to idle; a stall is 1100 → 700 → 420 with fades.
- The generic `engine` sfx is a simple saw hum; prefer `car_engine` for anything the player drives.

## Loops (for runtime engines that loop a sample)

Set `"loop": true` (or `"loop": 0.08` for a custom crossfade in seconds) at the top level of a spec. The last `crossfade` seconds are blended into the start with an equal-power crossfade and cut off, so playing the file with `loop=true` in a game engine has no click or gap. `trim`/`declick` are skipped for loop specs (they would break the seam). Use a `duration` long enough to hide the repetition (2–6 s for drones, wind, engines). The same thing is available as an effect: `{"type": "loop", "crossfade": 0.05}`. For music use `"loop": "fold"` with `"bpm"` + `"beats"` instead (see "Music"): the ring-out is folded onto the start and the length is exact.

## Presets (TOML)

The tables behind many sounds (weapons, cartridges, cases, engines, vehicles, scenes, doors, horns, ships...) are TOML files, not code: `soundsynth/presets/<family>.toml`, schema `soundsynth.preset/1`, one `[name]` table per preset, `extends = "other"` to inherit and override a few fields. `docs/presets.md` has the format and the families; `soundsynth presets list` shows them, `soundsynth presets show <family> <name>` the resolved fields, `soundsynth presets check` validates a file (errors name the file, the table and the key).

- **Sources and precedence**, later wins: the shipped files (`soundsynth/presets/`), the user folder (`%APPDATA%/soundsynth/presets` on Windows, `~/.config/soundsynth/presets` elsewhere, `SOUNDSYNTH_PRESETS_USER` to move it), the folders of `SOUNDSYNTH_PRESETS`, then `presets.register(path)` and the `"presets"` key of a spec. A preset never changes a sound unless it is selected. `soundsynth presets path` lists the sources.
- **Inline dict**: a selector that takes a name also takes a dict: `"weapon": {"extends": "ar15", "barrel": 0.4}`, `two_stroke kind={"extends": "mx125", "rpm": 12000.0}`.
- **Adding an object is a TOML, not code**: a new weapon, cartridge, cartridge case (`case`, `case_dim`, `case_of`), engine layout, tracked vehicle, scene (`layers = [...]`), horn, door, ship... goes in a TOML file of its family. The family `patch` defines a whole sound under a new name: `[tram]` with `sfx = "rail"` (or `instrument =`, `drum =`), optional `desc`, and `params = {...}` for the parent's parameters; `soundsynth sfx tram`, `soundsynth render` and `soundsynth synth` resolve it, and `soundsynth list --json` says `"origin": "patch"`.
- **Rule for changes**: when you add a table of values, put it in a preset family instead of a Python dict; `examples/preset_freeze.py` checks that the migrated tables render bit for bit as before.
