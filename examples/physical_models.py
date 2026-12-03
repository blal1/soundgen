"""Small examples of the Soundgen 0.3 physical API."""
from pathlib import Path
import soundgen
from soundgen.core import write_wav

OUT = Path("out_physical")

write_wav(OUT / "string.wav", soundgen.StringInstrument(body="guitar").pluck(220, 2.0))
write_wav(OUT / "piano.wav", soundgen.Piano().note(261.63, 3.0, velocity=.8))
write_wav(OUT / "maraca.wav", soundgen.ParticleMaterial("Maraca").shake(2.0))
write_wav(OUT / "bubbles.wav", soundgen.BubblePopulation(rate=80).render(3.0))
write_wav(OUT / "voice.wav", soundgen.VocalTract().phonate(120, 1.5))
write_wav(OUT / "bird.wav", soundgen.BirdSyrinx().call((650, 657), 1.5))
write_wav(OUT / "rain.wav", soundgen.Environment(seed=7).rain(4.0, intensity=.8))
