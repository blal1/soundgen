# Voice leading, dice game, Langston, jfxr, mixing effects (`soundsynth/mix_tools.py`)

### mix_tools (new page or section in compose.md / dsp.md)
**`voicing: "lead"`** (compose, roles chords and pad). Each chord becomes four voices: the root in the bass, the
upper voices chosen among the chord tones so that every tone is present, no voices cross, adjacent upper voices
stay within an octave, common tones stay in their voice, the leading tone rises to the tonic and no two voices move
in parallel fifths or octaves (nor the outer voices into a hidden fifth/octave by leaps), and, under those rules,
the voices move as little as possible. `voicing: "close"` (default) keeps the nearest close-position inversion.
`soundsynth.mix_tools.lead_voicing(chords, key_pc, lo, hi)` gives the voicings of a list of pitch-class chords.

**Melody mode `dice`**: every bar position gets a table of 11 generated bars over that bar's chord; the sum of two
dice (2..12) picks one; the last bar of the section is the same in every column (the cadence). With `meter: 3`,
`bars: 16`, `sections: "A B"` and a progression such as `"I V I IV I ii V V V I IV I ii I V I"` it plays like an
18th-century dice minuet. The historical 176-measure table is not included. `mix_tools.dice_game` returns the
events, the rolls and the whole table.

**Melody mode `ddm`**: stochastic binary subdivision: each line (key or step, density %, finest division, duration
in 64ths, velocity) halves the bar at random down to its division; at each slot the first line that wants it plays.
Default lines: a scat melody (two anchor notes, step up / step down at two speeds) in the key's scale and the part's
range; `lines: [[key, density, division, dur64, vel, name], ...]` replaces it. `mix_tools.ddm(mix_tools.DDM_DRUMS, ...)`
gives the drum example (bass drum on every downbeat by priority).

**Melody mode `fract`**: a random-walk contour of one note per bar is filled in by fractal interpolation: each gap
longer than `res` beats (0.5) gets a midpoint note at the mean pitch plus a reproducible offset of at most
`ruggedness` semitones per beat of the gap (2), recursively, pulled into the scale. `mix_tools.kpa(a, b, steps)`
in-betweens two phrases of equal note count.

**`jfxr`** (sfx): the jfxr generator. `preset` pickup|laser|explosion|powerup|hit|jump|blip draws the knobs with
`seed` like jfxr's buttons; `mutate` rounds of its mutation; any knob can be set in jfxr's units (attack, sustain,
decay in s; punch, tremolo_depth, jump1/2, duty in %; freq, sweeps, vibrato, filters in Hz; flanger in ms;
bit_crush bits; compression power). `level` peak, `soften` rounds the top end. Unlike `sfxr`, the knobs are physical.

**`ott`**: three bands (88 Hz, 2.5 kHz), each compressed downward above a threshold (about -30..-35 dB, ratio
66:1) and upward below another (about -41 dB, ratio 4.2:1), then raised 6-10 dB: loud parts down, quiet parts up,
dense and bright. `depth` wet amount, `upward`/`downward` scale each stage, `time` scales attack/release.

**`transient_shaper`**: `attack` dB added to (or removed from) the attacks, `sustain` dB on the tails, whatever the
level. `attack_time` / `release_time` set how long the attack and the tail it acts on are.

**`ms_eq`**: one filter (`kind` peak|lowshelf|highshelf|highpass|lowpass, `freq`, `gain`, `q`) on the mid or the side
only; the other is left bit for bit. Typical: `{"type": "ms_eq", "channel": "side", "kind": "highpass", "freq": 150}`
(mono lows).

**`dereverb`**: removes the late reverberation of a recording: for each frequency, what the sound was about 50 ms
earlier, decayed at `t60`, is predicted as reverb and subtracted (`amount` 1.5, at most `floor` -25 dB per bin).
Set `t60` to the room's decay time.

**`denoise`**: learns the noise spectrum from the first `learn` seconds (or, with 0, from the quietest moments of
each frequency) and applies a Wiener gain with a smoothed SNR estimate (little musical noise); `reduction` limits
the cut, `over` > 1 removes more. `spectral_gate mode=subtract` remains the plain spectral subtraction.
