import numpy as np
import pytest
from scipy.signal import fftconvolve

from soundsynth import mix_tools as mt
from soundsynth.compose import _pitches, generate, parse_progression, scale_offsets
from soundsynth.dsp import split_bands
from soundsynth.fx import REGISTRY as FX
from soundsynth.sfx import REGISTRY as SFX

PROG = "I vi IV V I ii V I IV I V vi"


def _parallel_perfects(prev, cur):
    n = 0
    for i in range(len(cur)):
        for j in range(i + 1, len(cur)):
            a, b = prev[j] - prev[i], cur[j] - cur[i]
            if cur[i] != prev[i] and (cur[i] - prev[i]) * (cur[j] - prev[j]) > 0 and round(a) % 12 in (0, 7) and round(a) % 12 == round(b) % 12:
                n += 1
    return n


def _motion(vs):
    return sum(sum(abs(a - b) for a, b in zip(p, q)) for p, q in zip(vs, vs[1:]))


def test_lead_voicing_rules():
    offs = scale_offsets("major")
    chords = [c["pcs"] for c in parse_progression(PROG, offs)]
    vs = mt.lead_voicing(chords, 0, 48, 72)
    for v, pcs in zip(vs, chords):
        assert v[0] < v[1] and all(a <= b for a, b in zip(v, v[1:]))     # no crossing
        assert round(v[0]) % 12 == round(pcs[0]) % 12                     # root in the bass
        assert {round(p) % 12 for p in v} == {round(p) % 12 for p in pcs}  # complete chord
        assert all(b - a <= 12 for a, b in zip(v[1:], v[2:]))             # upper voices within an octave
        assert 48 <= v[0] and v[-1] <= 72
    assert all(_parallel_perfects(p, q) == 0 for p, q in zip(vs, vs[1:]))
    root_pos = [[48 + pcs[0] + d for d in (0, 4 if (pcs[1] - pcs[0]) % 12 == 4 else 3, 7, 12)] for pcs in chords]
    assert _motion(vs) < 0.6 * _motion(root_pos)
    for p, q, pcs in zip(vs, vs[1:], chords[1:]):                       # leading tone up to the tonic
        if 0 in [round(x) % 12 for x in pcs]:
            for a, b in zip(p, q):
                if round(a) % 12 == 11 and a != p[0]:
                    assert b - a == 1
    i, vi = vs[0], vs[1]                                                # I -> vi keeps C and E in their voices
    assert sum(1 for a, b in zip(i[1:], vi[1:]) if a == b and round(a) % 12 in (0, 4)) == 2


def test_compose_voicing_lead():
    lay = {"type": "compose", "role": "chords", "bars": 8, "progression": PROG.split()[:8], "seed": 3, "voicing": "lead"}
    lay["progression"] = " ".join(lay["progression"])
    ev = generate(lay)
    by_bar = {}
    for e in ev:
        by_bar.setdefault(round(e["t"] // 4), set()).add(e["pitch"])
    want = mt.lead_voicing([c["pcs"] for c in parse_progression(lay["progression"], scale_offsets("major"))], 0, 48, 72)
    assert [sorted(by_bar[b]) for b in sorted(by_bar)] == [sorted(set(v)) for v in want]
    close = generate({**lay, "voicing": "close"})
    assert sorted({e["pitch"] for e in close}) != sorted({e["pitch"] for e in ev})


def test_divvy_and_ddm():
    rng = np.random.default_rng(0)
    assert mt.divvy(64, 0, 1, rng) == [True] + [False] * 63
    assert all(mt.divvy(64, 101, 1, rng))
    pat = mt.divvy(64, 101, 8, rng)                                    # finest division 64 / 8 slots
    assert [i for i, h in enumerate(pat) if h] == list(range(0, 64, 8))
    ev = mt.ddm(mt.DDM_DRUMS, 6, np.random.default_rng(5))
    for bar in range(6):                                               # every line wants the downbeat: the first wins
        assert any(e["t"] == bar * 4.0 and e["name"] == "BD" for e in ev)
    assert all(abs(e["t"] * 16 - round(e["t"] * 16)) < 1e-9 for e in ev)
    scat = mt.ddm(mt.DDM_SCAT, 8, np.random.default_rng(2), scale=(0, 2, 4, 7, 9), limits=(48, 84))
    assert scat and all(48 <= e["pitch"] <= 84 for e in scat)
    assert all(int(e["pitch"]) % 12 in (0, 2, 4, 7, 9) for e in scat if e["name"] in ("up", "down"))
    assert all(a["t"] + a["dur"] <= b["t"] + 1e-9 for a, b in zip(scat, scat[1:]))     # one note at a time


def test_fract_bound_and_kpa():
    mel = [{"t": float(4 * i), "dur": 4.0, "pitch": float(p), "vel": 0.7} for i, p in enumerate([60, 67, 64, 72])]
    for res, rug in ((1.0, 4.0), (0.5, 2.0)):
        f = mt.fract(mel, res, rug, 92062)
        assert len(f) == 1 + 3 * int(4 / res)                              # every gap halved down to res
        assert all(abs(b["t"] - a["t"] - res) < 1e-9 for a, b in zip(f, f[1:]))
        for a, b in zip(mel, mel[1:]):                                     # first midpoint: mean +- rug per quarter of the gap
            m = next(e["pitch"] for e in f if abs(e["t"] - (a["t"] + 2)) < 1e-9)
            assert abs(m - (a["pitch"] + b["pitch"]) / 2) <= rug * 4 + 1
        assert f == mt.fract(mel, res, rug, 92062)
    assert all(int(e["pitch"]) % 12 in mt.WHITE for e in mt.fract(mel, 0.25, 4.0, 7, mt.WHITE))
    a = [{"t": i * 0.5, "dur": 0.5, "pitch": float(p), "vel": 0.6} for i, p in enumerate([60, 64, 67, 72])]
    b = [{"t": i * 0.5, "dur": 0.5, "pitch": float(p), "vel": 0.9} for i, p in enumerate([77, 74, 71, 62])]
    k = mt.kpa(a, b, 3)
    assert len(k) == 16 and [e["pitch"] for e in k[-4:]] == [77, 74, 71, 62]
    assert all(int(e["pitch"]) % 12 in mt.WHITE for e in k) and k[4]["t"] == 2.0


def test_dice_game():
    sc = _pitches(0, [0, 2, 4, 5, 7, 9, 11], 60, 84)
    bars = [[60, 64, 67], [67, 71, 74], [60, 64, 67], [65, 69, 72], [67, 71, 74], [60, 64, 67]] * 2 + [[67, 71, 74], [60, 64, 67]]
    ev, rolls, table = mt.dice_game(bars, sc, np.random.default_rng(4), meter=3.0)
    assert len(table) == 14 and all(len(c) == 11 for c in table)
    assert all(2 <= r <= 12 for r in rolls)
    assert all(c == table[-1][0] for c in table[-1])                     # the cadence bar is fixed
    for b, r in enumerate(rolls):
        cell = table[b][r - 2]
        got = [(e["t"] - 3 * b, e["pitch"]) for e in ev if 3 * b <= e["t"] < 3 * b + 3]
        assert got == [(t, p) for t, _, p in cell]
        assert cell[0][2] in bars[b]                                     # downbeat on a chord tone
    assert len({tuple(map(tuple, c)) for c in table[0]}) > 5            # the columns differ


@pytest.mark.parametrize("mode", ["dice", "ddm", "fract"])
def test_compose_melody_modes(mode):
    lay = {"type": "compose", "role": "melody", "bars": 8, "seed": 2, "key": "D", "scale": "major", "mode": mode}
    ev = generate(lay)
    pcs = {(2 + o) % 12 for o in (0, 2, 4, 5, 7, 9, 11)}
    assert len(ev) >= 8 and all(60 <= e["pitch"] <= 84 for e in ev)
    assert all(round(e["pitch"]) % 12 in pcs for e in ev)
    assert ev == generate(lay)


def _pitch(y, sr):
    z = np.where(np.diff(np.signbit(y)))[0]
    return (len(z) - 1) / 2 / ((z[-1] - z[0]) / sr)


def test_jfxr_engine():
    for sr in (22050, 44100, 48000):
        y = mt.jfxr(sr=sr, preset="none", wave="sine", freq=440, soften=0)
        n = len(y)
        assert abs(1200 * np.log2(_pitch(y[n // 10: -n // 10], sr) / 440)) < 10
    p = mt.jfxr_params("laser", 3)
    assert p["freq_sweep"] < 0 and 0.02 <= p["sustain"] <= 0.1 and 500 <= p["freq"] <= 2000
    x = mt.jfxr_render({**p, "wave": "sine", "vibrato_depth": 0.0, "flanger": 0.0, "flanger_sweep": 0.0})
    q = len(x) // 4
    assert _pitch(x[:q], 44100) > 1.2 * _pitch(x[q:2 * q], 44100)          # a laser falls
    p = {**mt.jfxr_params("none"), "jump1": 100.0, "jump1_onset": 50.0, "sustain": 0.4}
    x = mt.jfxr_render(p)
    h = len(x) // 2
    assert abs(_pitch(x[h + 500:], 44100) / _pitch(x[:h - 500], 44100) - 2.0) < 0.02
    for name in ("pickup", "jump"):
        q = mt.jfxr_params(name, 9)
        assert q["wave"] in ("sine", "square", "whistle", "breaker") and 0.05 <= q["decay"] <= 0.4
    assert mt.jfxr_params("explosion", 1)["wave"].endswith("noise")


def test_jfxr_render_all():
    for preset in ("pickup", "laser", "explosion", "powerup", "hit", "jump", "blip", "none"):
        for seed in range(4):
            for sr in (22050, 44100, 48000):
                y = mt.jfxr(sr=sr, preset=preset, seed=seed, mutate=seed % 2)
                assert np.all(np.isfinite(y)) and 0 < np.max(np.abs(y)) <= 0.81
                assert abs(y[0]) < 1e-3 and abs(y[-1]) < 1e-3 and abs(np.mean(y)) < 0.02
    assert "jfxr" in SFX and np.array_equal(mt.jfxr(preset="hit", seed=5), mt.jfxr(preset="hit", seed=5))


SR = 44100
T = np.arange(2 * SR) / SR


def _rms_db(v):
    return 20 * np.log10(np.sqrt(np.mean(v[SR // 2:] ** 2)) + 1e-12)


def test_ott_bands():
    lo = 10 ** (-50 / 20) * np.sin(2 * np.pi * 50 * T)
    hi = 10 ** (-6 / 20) * np.sin(2 * np.pi * 5000 * T)
    x = lo + hi
    y = mt.ott(x, SR)
    bi, bo = split_bands(x, mt.OTT_SPLIT, SR), split_bands(y, mt.OTT_SPLIT, SR)
    assert _rms_db(bo[0]) - _rms_db(bi[0]) > 10                          # quiet band lifted
    assert _rms_db(bo[2]) - _rms_db(bi[2]) < -6                          # loud band pulled down
    assert np.allclose(mt.ott(x, SR, depth=0.0), x)
    assert mt.ott(np.stack([x, x], 1), SR).shape == (len(x), 2)


def _hits():
    x = np.zeros(2 * SR)
    tt = np.arange(SR // 2) / SR
    for k in range(4):
        x[k * SR // 2:(k + 1) * SR // 2] += np.sin(2 * np.pi * 200 * tt) * np.exp(-tt / 0.12) * np.minimum(1, tt / 0.001)
    return x


def _attack_ratio(v):
    i = [k * SR // 2 for k in range(4)]
    return sum(np.sum(v[a:a + int(0.02 * SR)] ** 2) for a in i) / sum(np.sum(v[a:a + SR // 2] ** 2) for a in i)


def test_transient_shaper():
    x = _hits()
    r0 = _attack_ratio(x)
    assert _attack_ratio(mt.transient_shaper(x, SR, attack=12)) > 1.5 * r0
    assert _attack_ratio(mt.transient_shaper(x, SR, attack=-12)) < 0.5 * r0
    assert _attack_ratio(mt.transient_shaper(x, SR, attack=0, sustain=12)) < 0.5 * r0
    assert np.allclose(mt.transient_shaper(x, SR, attack=0, sustain=0), x)


def test_ms_eq_other_channel_untouched():
    st = np.random.default_rng(0).standard_normal((SR, 2)) * 0.1
    for ch, other in (("side", lambda v: v[:, 0] + v[:, 1]), ("mid", lambda v: v[:, 0] - v[:, 1])):
        o = mt.ms_eq(st, SR, channel=ch, kind="highpass", freq=400)
        assert np.max(np.abs(other(o) - other(st))) < 1e-12
        assert np.max(np.abs(o - st)) > 0.01
    o = mt.ms_eq(st, SR, channel="side", kind="peak", freq=1000, gain=6.0)
    assert np.max(np.abs((o[:, 0] + o[:, 1]) - (st[:, 0] + st[:, 1]))) < 1e-12


def test_denoise_raises_snr():
    rng = np.random.default_rng(1)
    clean = 0.3 * np.sin(2 * np.pi * 440 * T) * (T > 0.4)
    noisy = clean + 0.3 / np.sqrt(2) * rng.standard_normal(len(T))
    snr = lambda v: 10 * np.log10(np.sum(clean ** 2) / np.sum((v - clean) ** 2))     # noqa: E731
    assert snr(mt.denoise(noisy, SR)) > snr(noisy) + 12
    assert snr(mt.denoise(noisy, SR, learn=0.3)) > snr(noisy) + 12
    assert mt.denoise(np.stack([noisy, noisy], 1), 22050).shape == (len(T), 2)


def _t60(v):
    e = np.cumsum((v ** 2)[::-1])[::-1]
    L = 10 * np.log10(e / e[0] + 1e-30)
    return 3 * (np.argmax(L < -25) - np.argmax(L < -5)) / SR


def test_dereverb_shortens_decay():
    rng = np.random.default_rng(1)
    t = np.arange(2 * SR) / SR
    ir = rng.standard_normal(len(t)) * np.exp(-3 * np.log(10) * t / 1.2)
    burst = np.zeros(3 * SR)
    burst[:int(0.03 * SR)] = rng.standard_normal(int(0.03 * SR))
    wet = fftconvolve(burst, ir)[:len(burst)]
    assert abs(_t60(wet) - 1.2) < 0.1
    assert _t60(mt.dereverb(wet, SR, t60=1.2)) < 0.6 * _t60(wet)


def test_fx_registered_and_rates():
    x = _hits()[:SR // 2] * 0.5
    for name in ("ott", "transient_shaper", "ms_eq", "dereverb", "denoise"):
        assert name in FX
        for sr in (22050, 44100, 48000):
            y = FX[name]["fn"](x, sr)
            assert y.shape == x.shape and np.all(np.isfinite(y)) and np.max(np.abs(y)) < 4
            y2 = FX[name]["fn"](np.stack([x, x], 1), sr)
            assert y2.shape == (len(x), 2)
