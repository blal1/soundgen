"""Measured data in the upright / honky-tonk / fortepiano, the Rhodes bass and the banjo: board modes, Viennese wire,
the bass strike line, the banjo's strings and head, and the forward roll."""
import math
from pathlib import Path

import numpy as np
from scipy.signal import freqz

from genny import compose as C
from genny import instruments as I
from genny.physical import bank_piano
from genny.physical.piano_data import steinway_B

SR = 44100
BOARD_MODES = (81.0, 114.0, 134.0, 159.0, 177.0, 205.0, 253.0, 274.0, 295.0, 303.0)


def _poles(a1, a2, sr):
    """Frequency (Hz) and decay rate (1/s) of each two-pole section."""
    r = np.sqrt(a2)
    f = np.arccos(np.clip(-a1 / (2.0 * r), -1.0, 1.0)) * sr / (2.0 * np.pi)
    return f, -np.log(r) * sr


def test_upright_board_is_the_measured_one():
    from genny.world_strings2 import upright_board
    b = upright_board()
    assert tuple(b["modes"]) == BOARD_MODES and b["eta"] == 0.02 and b["mass"] == 9.0
    a1, a2, d0, d1 = bank_piano.modal_board(SR, b["modes"], b["eta"], b["spacing"], b["plate_hz"])
    f, sig = _poles(a1, a2, SR)
    assert np.allclose(f[:10], BOARD_MODES, atol=0.05)
    q = np.pi * f[:10] / sig[:10]                       # Q = pi f / sigma = 1 / eta
    assert np.allclose(q, 50.0, rtol=1e-3)
    plate = f[(f > 303.0) & (f < b["plate_hz"])]
    assert np.allclose(np.diff(plate), 19.5, atol=1e-6)  # one mode every 19.5 Hz up to the plate limit
    # the summed response peaks at the first measured modes
    w = np.linspace(60.0, 160.0, 4001)
    H = sum(freqz([d0[k], d1[k]], [1.0, a1[k], a2[k]], worN=w, fs=SR)[1] for k in range(a1.size))
    m = np.abs(H)
    pk = w[1:-1][(m[1:-1] > m[:-2]) & (m[1:-1] > m[2:])]
    for f0 in (81.0, 114.0, 134.0, 159.0):
        assert np.min(np.abs(pk - f0)) < 2.0
    # mean conductance n / (4 M): an impedance near 10^3 kg/s, as measured at the bridge from 100 Hz to 1 kHz
    assert 500.0 < 1.0 / bank_piano.board_conductance(b) < 1500.0


def test_upright_and_honky_use_the_board():
    a = I.render_note("upright_piano", 65.41, 0.3, 22050, 0.8)
    assert np.isfinite(a).all() and np.max(np.abs(a)) > 0.01
    d = I.REGISTRY["honky_tonk"]["params"]["detune"][1]
    assert "2-4" in d and "2-4 cents" in I.REGISTRY["honky_tonk"]["desc"]


def test_fortepiano_viennese_wire():
    from genny.world_strings2 import BRASS, IRON, forte_string
    assert I.REGISTRY["fortepiano"]["range"] == "F1-F6"
    lo, hi = forte_string(43.65), forte_string(1396.9)
    assert math.isclose(lo["d"], 0.90e-3, rel_tol=1e-3) and (lo["E"], lo["rho"]) == BRASS
    assert math.isclose(hi["d"], 0.36e-3, rel_tol=1e-3) and (hi["E"], hi["rho"]) == IRON
    B, T = bank_piano.string_B(1396.9, hi)
    L = bank_piano._row(89.0)["L"]
    S = math.pi * hi["d"] ** 2 / 4.0
    assert math.isclose(T, 4.0 * L ** 2 * 1396.9 ** 2 * IRON[1] * S, rel_tol=1e-4)
    assert math.isclose(B, math.pi ** 3 * IRON[0] * hi["d"] ** 4 / (64.0 * T * L ** 2), rel_tol=1e-4)
    assert B < 0.25 * steinway_B(89.0)                  # thin wire: far less stiff than the modern treble
    assert math.isclose(bank_piano.string_B(1396.9)[0], steinway_B(89.0), rel_tol=1e-3)


def test_fortepiano_a435():
    y = I.render_note("fortepiano", 440.0, 0.6, SR, 0.8, a1=435.0)
    seg = y[int(0.1 * SR):int(0.5 * SR)] * np.hanning(int(0.4 * SR))
    S = np.abs(np.fft.rfft(seg, 1 << 19))
    fr = np.fft.rfftfreq(1 << 19, 1 / SR)
    band = (fr > 400) & (fr < 470)
    f0 = fr[band][np.argmax(S[band])]
    assert abs(1200.0 * math.log2(f0 / 435.0)) < 10.0


def test_rhodes_bass_strike_line():
    from genny.acoustic import _cantilever_shape as s
    from genny.early_folk import RHODES_BASS_STRIKE, rhodes_bass_bell
    assert I.REGISTRY["rhodes_bass"]["range"] == "E1-B3"
    assert abs(RHODES_BASS_STRIKE - 0.37) < 0.01
    ratio = (s(4.6941, 0.3657) / s(1.8751, 0.3657)) / (s(4.6941, 0.3) / s(1.8751, 0.3))
    assert math.isclose(rhodes_bass_bell(), 0.6 * ratio, rel_tol=1e-3) and rhodes_bass_bell() < 0.6


def test_banjo_strings_match_measured_tensions():
    from genny.acoustic import STEEL_RHO, banjo_string, banjo_tuning
    t = banjo_tuning("open_g")
    assert tuple(t["freq"]) == (293.7, 246.9, 196.0, 146.8, 392.0)
    for i in (0, 1, 2, 4):                               # plain strings: T = (2 L f)^2 rho pi r^2 within 3 % of the table
        r = t["diameter_mm"][i] * 5e-4
        T = (2.0 * t["length_m"][i] * t["freq"][i]) ** 2 * STEEL_RHO * math.pi * r * r
        assert abs(T / (t["tension_kg"][i] * 9.80665) - 1.0) < 0.03
    k, L, r = banjo_string(146.8)                        # the wound 4th string plays as the wire of its mass
    assert k == 4 and r < t["diameter_mm"][3] * 5e-4
    assert banjo_string(392.0)[:2] == (5, 0.5)           # g4: the short drone string
    k, L, r = banjo_string(440.0)                        # a4: 1st string stopped at L 293.7 / 440
    assert k == 1 and math.isclose(L, 0.67 * 293.7 / 440.0)


def test_banjo_head_modes_and_formant():
    from genny.acoustic import banjo_formant, banjo_head_modes
    f01 = banjo_head_modes()[0]
    assert abs(f01 - 380.0) < 5.0                        # 2.405 / (pi d) sqrt(T / sigma)
    slack = banjo_head_modes(0.74 ** 2)
    assert np.allclose(np.array(slack) / np.array(banjo_head_modes()), 0.74)
    fc, q = banjo_formant()
    assert 500.0 < fc < 800.0 and q < 3.0
    assert banjo_formant(0.5)[0] < fc < banjo_formant(1.5)[0]
    for sr in (22050, 48000):
        y = I.render_note("banjo", 196.0, 0.4, sr, 0.9, head_tension=0.55)
        assert np.isfinite(y).all() and abs(float(np.mean(y))) < 1e-3


def test_one_banjo_and_shamisen_uses_it():
    import genny.acoustic as A
    import genny.instruments_extra as X
    src = Path(A.__file__).read_text(encoding="utf-8")
    assert src.count('@instrument("banjo"') == 1
    assert X.banjo is A.banjo and "head_tension" in I.REGISTRY["banjo"]["params"]


def test_forward_roll():
    ev = C.generate({"type": "arp", "inst": "banjo", "chords": "G3:maj", "mode": "forward_roll", "rate": 0.5, "beats": 4})
    assert [e["pitch"] for e in ev] == [55.0, 59.0, 67.0] * 2 + [55.0, 59.0]   # strings 3-2-5-3-2-5-3-2
    assert np.allclose(np.diff([e["t"] for e in ev]), 0.5)
    L = C.arrange({"type": "arrangement", "style": "bluegrass", "bars": 1, "seed": 0})
    arp = [p for p in L["layers"] if p.get("name") == "arp"][0]
    assert arp["mode"] == "forward_roll"
    p = [e["pitch"] for e in C.generate(arp, L["bpm"])][:8]
    assert p[2] == p[5] and p[0] == p[3] == p[6] and p[1] == p[4] == p[7]
