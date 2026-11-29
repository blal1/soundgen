# Industry, medical devices, toys, fire, rubber-tyred metro (`soundsynth/industry_misc.py`)

(`docs/industry_misc.md`, or a row in the "Modules without a page" table: "Old industry, imaging and emergency machines, toys in motion, embers / gas deflagration / wood stove, rubber-tyred metro")

**industry** `kind=`
- `foundry`: furnace burner and blower; at 1.5 s the ladle tips and pours for mass / flow (30 kg at 6 kg/s = 5 s): the metal stream, the mould sizzling and spattering, then only the furnace.
- `band_sawmill` / `circular_sawmill`: the blade whines at its tooth passing frequency (band: speed / pitch = 1000 Hz; circular: rpm x teeth / 60 = 480 Hz); when the log reaches the blade (1.5 s, for 4 s) the pitch drops 8 % under load, the teeth bite (harmonic-rich), the wood screams and the carriage rumbles.
- `platen_press`: a clack per impression (`rate` impressions/hour, 3000), the gripper arm, the sheet puff, ink rollers. `rotary_press`: cylinder gear mesh (60 teeth x turns/s), the folder knife once per copy (`rate` copies/hour, 36000), paper web noise.
- `loom`: each crank turn the reed beats up, the picking stick cracks, and the shuttle lands in the opposite box width / speed later (1.5 m at 12 m/s = 125 ms). `rate` picks per minute (180).
- `watermill` / `windmill`: water swelling at each bucket (40 buckets x 6 rpm = 4 /s) or a swoosh at each sail (4 x 15 rpm = 1 /s); wooden cogs knocking at teeth x rpm / 60 (9.6 or 20 /s); the millstone grinding at its geared-up rate and the hopper shoe knocked 4 times a stone turn. `rate` = wheel or sail rpm.
- `hand_pump`: iron pivot creaking with the handle, the leather valves clacking at each reversal; the first 3 strokes are dry (air sucking), then each stroke gushes into a bucket. `rate` strokes per minute (50).
See also `industrial` (press, power hammer, factory), `power_tool`, `pump kind=puits`.

**medical_device** `kind=`
- `mri`: the gradient coils knock and buzz with the pulse sequence (`sequence=`): `spin_echo` a knock cluster once per TR (0.5 s), `gradient_echo` a buzz at 1/TR (125 Hz), `epi` a tone at 1 / (2 echo spacing) (1 kHz) per slice, `diffusion` heavy thumps then an EPI readout. `rate` overrides 1/TR. The helium cold head chirps in the background.
- `ct_scanner`: gantry spinning up, whir pulsing once per turn (0.5 s), rotating-anode whine (150 Hz), fans, a beep when the beam goes on, spin-down.
- `ultrasound`: Doppler audio (the noise band sits at 2 f0 v cos(angle) / c: 1.8 kHz at the 0.8 m/s systolic peak, a few hundred Hz in diastole), cooling fan, keys and trackball clicks. `rate` = heart beats per minute.
- `defibrillator`: charge whine rising as sqrt(t) (constant-power charge, 600 Hz to 3.2 kHz in 5 s), ready tones, "stand clear" through the small speaker, the relay, the discharge snap and the body's jolt.
See also `medical` (EKG, ventilator, monitor alarms).

**toy_motion** `kind=`
- `spinning_top`: whir pulsing at the spin rate, which falls as (f0 + a/b) e^(-bt) - a/b (25 rev/s, stops after 8.4 s); below 8 rev/s it wobbles and its rim ticks at the precession rate M g l / (I w), which speeds up as it dies; then it falls over.
- `yo_yo`: thrown at 2 m/s, it falls at g / (1 + I / m r^2) along 1 m of string, the string zipping at the axle's turn rate; the jerk at the bottom, sleeping 1 s, the climb and the catch in the palm.
- `baby_rattle`: beads thrown against a plastic shell at each reversal of the wrist (`rate` shakes per second, 3).

**combustion** `kind=`
- `embers`: no flame: cooling ticks that thin out as e^(-t / 8 s), rare pops, a faint coal hiss.
- `gas_explosion`: a deflagration, not a high explosive: no crack, a low whump that rises over R / (sigma S_u turbulence) (0.22 s for a 3 m methane cloud) as the burnt volume grows, then the fireball roar and the room rumble. For windows breaking use `explosion windows=`.
- `wood_stove`: the cast-iron door is opened (latch, hinge), a log goes in, the door shuts; the draught roar grows on the stovepipe's quarter-wave c(T) / 4L (37 Hz for 3 m at 500 K) and the iron ticks as it warms.

**rubber_metro**: metro on rubber tyres (Paris lines 1, 4, 6, 11, 14 style): load tyres rolling on the track girders, guide wheels on the lateral bars with a soft thump pair at each bar joint (12 m / v, the bogie's axles 2 m apart), the traction inverter whine, the steel safety wheels clacking once over a switch (`switch=1`), no curve squeal. `speed` km/h (50), `phase` run | start | stop (stop ends with the brake air).
