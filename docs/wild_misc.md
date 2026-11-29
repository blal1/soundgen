# Reptiles, meteors, VLF radio, space beds, old weapons (`soundsynth/wild_misc.py`)

**lizard** — small reptiles. `kind=scurry`: a sprint in dashes of 0.25-0.7 s and pauses, two footfalls per stride (`stride`
strides/s, 12 by default) on `ground` = leaves (dry crackle), sand (soft) or rock (claw ticks). `hiss`: a small lizard's sharp
exhale. `tokay`: the tokay gecko, a chuckling rattle then `calls` "to-kay" calls 1.2 s apart, fading. `iguana_hiss`: long
forced exhale. `iguana_tail`: the tail whipped (Aeolian tone of a 3 cm tail at up to 10 m/s, a swish) and its slap on `target`.

**alligator** — a bellowing bout: `bellows` bellows of 1.6 s, `gap` s apart (a real bout leaves ~10 s), glottal pulses near
30 Hz / `size` through a long tract. `dance` sets the water dance: drops thrown off the back on the crests of the ~10 Hz
infrasound and landing as plinks. The infrasound is below hearing and is not rendered as a tone.

**meteor** — `electrophonic`: the crackle and sizzle some observers hear at the same moment as the light (radio turned into
sound by objects near them). `hiss`: DESIGNED, the film convention of a hypersonic tear (nothing travels to the ground that
fast). `boom`: the line blast at the ground, an N-wave of period 2.81·0.562 R0/c (altitude/R0)^1/4, R0 = Mach × diameter,
with multipath rumble. `bolide`: all of it; the boom only for a body of 5 cm or more coming below 60 km, `gap` s after the
light (default 2 s; -1 = the true altitude/c, ~90 s from 30 km).

**meteorite_impact** — a stone of `mass` kg at `speed` m/s, `distance` m away. Below 2 km/s a thud into the ground; faster,
an explosion of the same energy (½mv² as TNT, `ordnance` blast + ground wave). The crater (D = 0.019 E^0.29 m) throws ejecta
that land over sqrt(2D/g) s.

**vlf_radio** — what a VLF receiver plays (radio, not sound in air). `whistler`: a lightning click then a tone falling from 8
to 1 kHz, frequency f arriving D/√f s later (`dispersion` D, 10-100 s^½), `echoes` at 3D, 5D... `chorus`: rising chirps
1-5 kHz, `rate` per second, the "dawn chorus". `sferics`: lightning clicks, each with a tweek ringing down to the 1.76 kHz
earth-ionosphere cutoff. `mix`: all together.

**space_bed** — DESIGNED sonification beds (data mapped to sound, as in published spacecraft sonifications; nothing is heard
in space). `solar_wind`: noise with the solar wind's f^-5/3 turbulence spectrum, gusting; `shock` s puts a shock front.
`saturn`: narrow tones drifting in slow arcs (its kilometric radio, mapped to 200-1500 Hz). `jupiter`: trains of short
falling S-bursts and slow L-burst swells (its decametric radio).

**blowgun** — the puff into a `length` m tube closed at the lips (modes on c/4L) while the dart accelerates out in 2L/v, the
tube ringing open as it leaves, a faint whisper, the dart landing `distance` m away on `target`.

**boomerang** — thrown round a circle of `radius` m through the thrower at `speed` m/s, spinning `spin` turns/s: the whirr
swells twice a turn (two arms), the pitch drops going out and rises coming back (Doppler, symmetric in v), `catch` claps.

**nunchaku** — `spin` turns/s for `dur` s: a stick's whoosh and the chain's clink once a turn, then `clacks` stick-on-stick.

**bolas** — whirled overhead `whirl_s` s, released at `speed` m/s spinning `spin` turns/s, wrapping a target `distance` m
away: each weight slaps once per turn, each turn (r/L)² as long as the first, then the weights knock together.

**harpoon** — `kind=gun` (band speargun: trigger, rubbers' twang) or `hand` (a grunt and the throw); the shaft at `speed`
(30 / 15 m/s), the line hissing off; if `line` < `distance` it snaps taut and the shaft falls short, else it lands in
`target` (water splash, flesh, wood).

**broadside** — a sailing warship's side fired gun after gun from bow to stern (`guns`, `interval` s, a `length` m gun deck),
each a black-powder cannon (`gunshot kind=cannon`) over the water at its own range, heard `distance` m abeam.
