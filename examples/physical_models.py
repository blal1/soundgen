"""Small examples of the Soundsynth 0.3 physical API."""
from pathlib import Path
import soundsynth
from soundsynth.core import write_wav

OUT = Path("out_physical")

write_wav(OUT / "string.wav", soundsynth.StringInstrument(body="guitar").pluck(220, 2.0))
write_wav(OUT / "piano.wav", soundsynth.Piano().note(261.63, 3.0, velocity=.8))
write_wav(OUT / "maraca.wav", soundsynth.ParticleMaterial("Maraca").shake(2.0))
write_wav(OUT / "bubbles.wav", soundsynth.BubblePopulation(rate=80).render(3.0))
write_wav(OUT / "voice.wav", soundsynth.VocalTract().phonate(120, 1.5))
write_wav(OUT / "bird.wav", soundsynth.BirdSyrinx().call((650, 657), 1.5))
write_wav(OUT / "rain.wav", soundsynth.Environment(seed=7).rain(4.0, intensity=.8))
