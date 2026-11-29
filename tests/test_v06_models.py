import numpy as np
import soundsynth


def _ok(x):
    x=np.asarray(x)
    assert x.size > 100
    assert np.isfinite(x).all()
    assert np.max(np.abs(x)) > 1e-8


def test_tuned_percussion_and_plucks():
    _ok(soundsynth.TunedPercussion('marimba').note(440, .25, sr=22050))
    _ok(soundsynth.TunedPercussion('bell').note(440, .25, sr=22050))
    _ok(soundsynth.PluckedString('guitar').note(220, .25, sr=22050))
    _ok(soundsynth.PluckedString('mandolin').note(330, .25, sr=22050))


def test_engine_and_pour():
    eng=soundsynth.CombustionEngine(cylinders=4, rpm=1800)
    assert abs(eng.firing_rate_hz-60.0) < 1e-9
    _ok(eng.render(.25, sr=22050))
    _ok(soundsynth.Environment(seed=4).pour(.25, sr=22050, flow=.8, fill=.2))
