import numpy as np
import pytest

import soundsynth  # noqa: F401
from soundsynth import compose as C
from soundsynth import multichannel as MC
from soundsynth import spec as SP

# reference temperament tables, cents of C C# D Eb E F F# G G# A Bb B
TABLES = {
    "meantone": [0, 76.0, 193.2, 310.3, 386.3, 503.4, 579.5, 696.6, 772.6, 889.7, 1006.8, 1082.9],
    "werckmeister3": [0, 90.2, 192.2, 294.1, 390.2, 498.0, 588.3, 696.1, 792.2, 888.3, 996.1, 1092.2],
    "vallotti": [0, 94.1, 196.1, 298.0, 392.2, 502.0, 592.2, 698.0, 796.1, 894.1, 1000.0, 1090.2],
    "kirnberger3": [0, 90.2, 193.2, 294.1, 386.3, 498.0, 590.2, 696.6, 792.2, 889.7, 996.1, 1088.3],
    "young": [0, 90.2, 196.1, 294.1, 392.2, 498.0, 588.3, 698.0, 792.2, 894.1, 996.1, 1090.2],
}


@pytest.mark.parametrize("name", sorted(TABLES))
def test_temperament_tables(name):
    assert np.allclose(C.TEMPERAMENTS[name], TABLES[name], atol=0.06)
    chrom = list(range(12))
    assert np.allclose(np.array(C.scale_offsets(chrom, name)) * 100, TABLES[name], atol=0.06)


def test_temperament_key_and_root():
    t = C.TEMPERAMENTS["meantone"]
    d_major = np.array(C.scale_offsets("major", "meantone", key=2)) * 100        # played in D on a C-tuned keyboard
    assert np.allclose(d_major, [(t[(2 + s) % 12] - t[2]) % 1200 for s in (0, 2, 4, 5, 7, 9, 11)], atol=1e-3)
    assert np.allclose(np.array(C.scale_offsets("major", "meantone:D", key=2)) * 100,
                       np.array(C.scale_offsets("major", "meantone", key=0)) * 100)      # tuned on D = C major colours
    assert C.scale_offsets("major", "werckmeister3", key=0) != C.scale_offsets("major", "werckmeister3", key=6)


@pytest.mark.parametrize("n,third,fifth", [(19, 378.95, 694.74), (31, 387.10, 696.77), (53, 384.91, 701.89), (24, 400.0, 700.0)])
def test_edo(n, third, fifth):
    o = np.array(C.scale_offsets("major", f"edo{n}")) * 100
    assert o[2] == pytest.approx(third, abs=0.01) and o[4] == pytest.approx(fifth, abs=0.01)
    assert np.allclose(np.round(o * n / 1200), o * n / 1200, atol=1e-9)
    q = np.array(C.scale_offsets("maqam_rast", "edo24")) * 100                    # quarter tones survive 24-EDO
    assert 350.0 in np.round(q, 6)


def test_shrutis_and_ragas():
    assert len(C.SHRUTI22) == 22 and len(C.scale_offsets("shruti22")) == 22
    assert np.allclose(np.array(C.scale_offsets("raga_bhairav")) * 100, [0, 90.22, 386.31, 498.04, 701.96, 792.18, 1088.27], atol=0.01)
    ev = C.generate({"type": "compose", "role": "melody", "scale": "raga_yaman", "bars": 2, "seed": 3}, 90)
    pcs = {round((e["pitch"]) % 12, 4) for e in ev}
    assert pcs <= {round(o, 4) for o in C.scale_offsets("raga_yaman")}


def test_aksak_accents():
    mi = C.meter_info("aksak_9_8")
    assert mi.beats == 4.5 and sorted(mi.accents) == [0.0, 1.0, 2.0, 3.0]
    assert sorted(C.meter_info("7/8").accents) == [0.0, 1.0, 2.0]
    assert sorted(C.meter_info("11/8").accents) == [0.0, 1.0, 2.0, 3.5, 4.5]
    assert sorted(C.meter_info("5/4").accents) == [0.0, 3.0]
    assert sorted(C.meter_info("9/8").accents) == [0.0, 1.5, 3.0]                  # compound 9/8 by default
    assert sorted(C.meter_info(3.5, "3+2+2").accents) == [0.0, 1.5, 2.5]
    assert C.meter_info(4).accents is None                                         # plain meters unchanged
    ev = C.generate({"type": "compose", "role": "drums", "meter": "aksak_9_8", "bars": 2, "seed": 1}, 120)
    kicks = sorted({round(e["t"] % 4.5, 6) for e in ev if e["drum"] == "kick"})
    assert kicks == [0.0, 1.0, 2.0, 3.0]
    assert max(e["t"] for e in ev) < 9.0


def test_tala_theka():
    mi = C.meter_info("tintal")
    assert mi.beats == 16 and mi.accents == {0.0: 1.0, 4.0: 0.8, 8.0: 0.45, 12.0: 0.8}
    ev = C.generate({"type": "compose", "role": "drums", "meter": "tintal", "bars": 1}, 120)
    ge = sorted(e["t"] for e in ev if e["drum"] == "tabla:stroke=ge")
    assert not [t for t in ge if 8 <= t < 13]                                     # khali: no bass drum on matras 9-13
    assert len([e for e in ev if e["drum"] == "tabla:stroke=na"]) == 16
    assert C.meter_info("rupak").beats == 7 and C.meter_info("jhaptal").beats == 10
    ev = C.generate({"type": "compose", "role": "melody", "meter": "jhaptal", "bars": 2, "seed": 2}, 120)
    assert ev and max(e["t"] for e in ev) < 20


def test_bell_12_8_polyrhythm():
    ev = C.generate({"type": "compose", "role": "drums", "meter": "bell_12_8", "bars": 1}, 120)
    pos = lambda d: sorted(round(e["t"] / 0.5, 6) for e in ev if e["drum"] == d)
    assert pos("agogo") == [0, 2, 4, 5, 7, 9, 11]
    assert pos("kick") == [0, 3, 6, 9] and len(pos("shaker")) <= 6                  # 4 feet against 6 (hats thin out)


def test_arrangement_meter_passes():
    a = C.arrange({"type": "arrangement", "style": "pop", "meter": "7/8", "bars": 2, "seed": 0}, 120)
    assert a["meter"] == 3.5 and all(p["meter"] == "7/8" for p in a["layers"])


def test_trill_and_ornament_counts():
    up, up2, lo = 71, 72, 67
    ev = MC.ornament_events("trill", 69, 1.0, up, up2, lo)
    assert len(ev) == 13 and ev[0][2] == 69 and ev[-1][2] == 69 and ev[1][2] == 71
    assert [e[2] for e in MC.ornament_events("mordent", 69, 1.0, up, up2, lo)] == [69, 67, 69]
    assert [e[2] for e in MC.ornament_events("turn", 69, 1.0, up, up2, lo)] == [71, 69, 67, 69]
    a = MC.ornament_events("appoggiatura", 69, 1.0, up, up2, lo)
    assert a[0][2] == 71 and a[1][0] == pytest.approx(0.5)
    r = MC.ornament_events("roll", 69, 0.9, up, up2, lo)
    assert [e[2] for e in r] == [69, 72, 69, 67, 69] and r[3][0] == pytest.approx(0.6)
    c = MC.ornament_events("cut", 69, 0.5, up, up2, lo)
    assert c[0][1] == pytest.approx(0.03) and c[0][2] == 72
    pool = [60, 62, 64, 65, 67, 69, 71, 72]
    g = MC.ornament_events("gliss", 72, 1.0, 74, 76, 71, pool, span=7)
    assert [e[2] for e in g] == [60, 62, 64, 65, 67, 69, 71, 72] and g[-1][0] == pytest.approx(0.3)


def _f0(y, sr, t0, t1):
    seg = y[int(t0 * sr):int(t1 * sr)]
    seg = seg if seg.ndim == 1 else seg.mean(axis=1)
    s = np.abs(np.fft.rfft(seg * np.hanning(seg.size), 1 << 18))
    f = np.fft.rfftfreq(1 << 18, 1 / sr)
    return f[np.argmax(s * (f > 100) * (f < 2000))]


def test_bend_and_gamaka_pitch():
    sr = 44100
    y = SP.render_layer({"type": "ornament", "inst": "sine", "orn": "bend", "bend": 1.0, "steps": "A4:0.8"}, sr)[0]
    assert 1200 * np.log2(_f0(y, sr, 0.0, 0.03) / 440) == pytest.approx(-100, abs=15)       # starts a semitone flat
    assert 1200 * np.log2(_f0(y, sr, 0.3, 0.7) / 440) == pytest.approx(0, abs=5)
    y = SP.render_layer({"type": "ornament", "inst": "sine", "orn": "gamaka", "steps": "A4:1.0"}, sr)[0]
    assert 1200 * np.log2(_f0(y, sr, 0.0, 0.02) / 440) > 120                                 # from the upper neighbour B4
    assert 1200 * np.log2(_f0(y, sr, 0.75, 0.95) / 440) == pytest.approx(0, abs=5)


def test_per_note_markup():
    steps = MC._orn_steps({"steps": "A4:0.5 | B4:0.5~trill C5:1~gamaka"})
    assert [s["orn"] for s in steps] == [None, "trill", "gamaka"] and steps[2]["dur"] == 1.0
    y = SP.render_layer({"type": "ornament", "inst": "flute", "steps": [{"note": "D5", "dur": 0.5, "orn": "turn"}, "E5:0.5~cut"],
                         "key": "D", "scale": "major"}, 22050)[0]
    assert np.isfinite(y).all() and y.shape[0] > 0.9 * 22050
