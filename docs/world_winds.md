# World winds, saxophones, brass band, free reeds (`soundsynth/world_winds.py`)

Folk oboes (`zurna`, `shehnai`, `suona`, `nadaswaram`, `gaita`): conical double-reed voices, loud and steady, with every harmonic present (no odd dominance). The first body resonance follows the bore length (3c/2L), so the long nadaswaram is darker than the short gaita. `pirouette` (1 = reed on a lip disc, no lip damping, brighter and steadier; 0 = reed between the lips, softer with a vibrato), `breath` (reed hiss). `gaita` adds `drone` (level) and `tonic` (Hz) for the ronco and ronquillo.

Saxophones `soprano_sax`, `alto_sax`, `tenor_sax`, `baritone_sax`: the spectrum rolls off at the tone-hole lattice cutoff (about 1340, 1015, 760, 507 Hz, rising 1.5 x with velocity) and the body resonances scale with the size; spans are sounding pitch. `breath`, `growl` as in `sax`.

Brass band: `cornet`, `baritone_horn`, `euphonium`, `sousaphone`. The conical share of the bore sets the brightness (cornet brightest, sousaphone darkest) and the attack time. `basset_horn`: clarinet-family voice in F, sounding F2-F5.

Flutes: `dizi` (`dimo` 0..1 membrane: an extra resonance near 2.5 kHz and a buzz gated by the tone), `xiao` (end-blown, breathy), `fife` (high, shrill), `tin_whistle` (`ornament` = cut or roll: a flick up to the note above, and cut then tap below), `alto_flute`, `bass_flute`, `traverso` (cross-fingered notes outside D major are duller and quieter, `uneven` 0..1).

Free reeds (on the free-reed oscillator of `accordion_reed`): `bandoneon` (`bellows` push|pull selects a different reed set; each voice has a second reed an octave above, `octave`), `concertina` (`kind` anglo, bisonoric, or english, the same both ways; brighter), `melodeon` (`musette` cents of the wet tuning, `bellows`), `bayan` (dry, `bass` level of the reed an octave below). `uilleann_pipes`: narrow conical chanter in D, `drones` 0..1 adds three drones on `chanter_d`.
