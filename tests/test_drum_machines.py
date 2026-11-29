"""soundsynth.drum_machines: 909 voices against their circuit numbers, sampled cymbals, kits."""
import numpy as np
import pytest
from scipy.signal import find_peaks, hilbert

import soundsynth  # noqa: F401  (loads every module)
from soundsynth import drum_machines as DM
from soundsynth import spec
from soundsynth.drums import REGISTRY as R

SR = 44100
MACHINES = ("tr909_", "linn_", "cr78_", "tr707_", "tr727_", "tr606_")
NAMES = sorted(k for k in R if k.startswith(MACHINES))


def test_catalog_complete():
    need = ("tr909_snare tr909_tom_lo tr909_tom_mid tr909_tom_hi tr909_rim tr909_clap tr909_hat tr909_open_hat tr909_crash tr909_ride "
            "linn_kick linn_snare linn_sidestick linn_clap linn_cowbell linn_tambourine linn_cabasa linn_hat linn_open_hat linn_tom linn_conga "
            "cr78_kick cr78_snare cr78_rim cr78_hat cr78_cowbell cr78_guiro cr78_maracas cr78_clave cr78_bongo cr78_conga "
            "tr707_kick tr707_snare tr707_tom tr707_rim tr707_cowbell tr707_clap tr707_tambourine tr707_hat tr707_open_hat tr707_crash tr707_ride "
            "tr727_bongo tr727_conga tr727_timbales tr727_agogo tr727_cabasa tr727_maracas tr727_whistle tr727_star_chime tr727_quijada "
            "tr606_kick tr606_snare tr606_tom tr606_hat tr606_open_hat tr606_cymbal").split()
    assert not set(need) - set(NAMES)


@pytest.mark.parametrize("sr", [22050, 44100, 48000])
def test_render_all_smoke(sr):
    for k in NAMES:
        y = R[k]["fn"](sr, 1.0)
        assert np.isfinite(y).all() and 0.05 < np.abs(y).max() < 1.5, k
        assert abs(y[0]) < 0.05 and abs(y[-1]) < 0.02 and abs(y.mean()) < 0.05, k
        assert np.array_equal(y, R[k]["fn"](sr, 1.0)), k           # deterministic


def test_snare_pitch_drop_about_20_ms():
    """VCO-1 alone (tone 0, no snappy): the fall is ~95 % done at 20 ms and the pitch starts 1.7x above the tuned value."""
    y = R["tr909_snare"]["fn"](SR, 1.0, tune=185.0, tone=0.0, snappy=0.0, decay=0.3)
    f = np.diff(np.unwrap(np.angle(hilbert(y)))) * SR / (2 * np.pi)
    f0 = f[int(0.0015 * SR):int(0.004 * SR)].mean()
    f20 = f[int(0.019 * SR):int(0.023 * SR)].mean()
    f_end = f[int(0.06 * SR):int(0.09 * SR)].mean()
    assert f_end == pytest.approx(185.0, rel=0.04)
    assert f0 > 1.45 * f_end
    assert (f20 - f_end) / (f0 - f_end) < 0.12                 # 95 % of the fall at 20 ms (exp(-3) = 5 %)
    assert (f[int(0.007 * SR)] - f_end) / (f0 - f_end) == pytest.approx(np.exp(-(0.007 - 0.0027) / DM.SNARE_DROP_TAU), abs=0.12)


def test_snare_snappy_adds_noise_and_accent_triples():
    dry = R["tr909_snare"]["fn"](SR, 1.0, snappy=0.0)
    wet = R["tr909_snare"]["fn"](SR, 1.0, snappy=1.0)
    hf = lambda y: np.abs(np.fft.rfft(y, 1 << 15))[int(4000 / SR * (1 << 15)):].sum()
    assert hf(wet) > 3 * hf(dry)
    a0, a1 = (np.abs(R[k]["fn"](SR, 1.0, accent=a)).max() for k, a in (("tr909_snare", 0.0), ("tr909_snare", 1.0)))
    assert a1 / a0 == pytest.approx(3.0, rel=0.05)


def test_toms_ordered_low_mid_high():
    pk = []
    for k in ("tr909_tom_lo", "tr909_tom_mid", "tr909_tom_hi"):
        y = R[k]["fn"](SR, 1.0)
        x = np.abs(np.fft.rfft(y[int(0.08 * SR):], 1 << 16))
        pk.append(np.fft.rfftfreq(1 << 16, 1 / SR)[np.argmax(x)])
    assert pk[0] < pk[1] < pk[2]
    assert pk[0] == pytest.approx(96, rel=0.08) and pk[2] == pytest.approx(220, rel=0.08)
    y = R["tr909_tom_lo"]["fn"](SR, 1.0, decay=0.4)                 # decay: the envelope falls with the requested time
    env = np.abs(hilbert(y))
    assert env[int(0.3 * SR)] < 0.2 * env[int(0.03 * SR)]


def test_clap_four_bursts_nine_ms_last_longest():
    y = np.abs(R["tr909_clap"]["fn"](SR, 1.0, decay=0.25))
    m = lambda a, b: y[int(a * SR):int(b * SR)].mean()
    sp = DM.CLAP_SPACING
    for i in range(1, DM.CLAP_BURSTS):                              # a burst starts at i * spacing: the level jumps there
        t = i * sp
        assert m(t + 0.0003, t + 0.0015) > 2.5 * m(t - 0.0025, t - 0.0005)
    n_on = sum(m(i * sp + 0.0003, i * sp + 0.0015) > 2.5 * m(i * sp + 0.0055, i * sp + 0.0085) for i in range(3))
    assert n_on == 3                                                # bursts 1-3 are gone before the next one
    t3 = 3 * sp
    assert m(t3 + 0.006, t3 + 0.009) > 4 * m(sp + 0.006, sp + 0.009)  # the last one rings on
    assert m(t3 + 0.03, t3 + 0.06) > 0.1 * m(t3 + 0.0003, t3 + 0.0015)


def test_rim_is_short_and_clipped():
    y = R["tr909_rim"]["fn"](SR, 1.0)
    assert len(y) / SR < 0.1
    e = np.abs(y)
    assert e[int(0.03 * SR):].max() < 0.5 * e.max()


def test_909_cymbals_six_bit_30khz_and_lowpass():
    for k in ("tr909_hat", "tr909_open_hat", "tr909_crash", "tr909_ride"):
        y = R[k]["fn"](48000, 1.0, lp=0.0)                         # no output pole: the raw DAC steps
        assert len(np.unique(y)) <= 64, k                         # 6 bits = 64 codes
        assert len(np.unique(y)) >= 25, k
        step = np.diff(np.unique(y)).min()
        assert np.allclose(np.unique(y) / step, np.round(np.unique(y) / step), atol=1e-6), k
    y = R["tr909_hat"]["fn"](48000, 1.0, lp=0.0)
    y24 = R["tr909_hat"]["fn"](48000, 1.0, lp=0.0, rate=48000.0)
    same = lambda a: np.mean(a[:2000] == np.roll(a, 1)[:2000])
    assert same(y) > same(y24) + 0.15                              # held samples: 30 kHz on a 48 kHz grid repeat 3 of 8
    lpf = R["tr909_hat"]["fn"](48000, 1.0)
    hf = lambda a: np.abs(np.fft.rfft(a))[int(14000 / 48000 * len(a)):].sum()
    assert hf(lpf) < 0.4 * hf(y)
    assert R["tr909_open_hat"]["fn"](SR, 1.0).shape[0] > 3 * R["tr909_hat"]["fn"](SR, 1.0).shape[0]


def test_sampled_voices_are_8_bit_and_tune_is_replay_rate():
    y = R["linn_tom"]["fn"](SR, 1.0, cutoff=0.0)
    assert len(np.unique(y[200:-400])) <= 256                      # the edge ramps aside
    a, b = (R["linn_tom"]["fn"](SR, 1.0, tune=t) for t in (1.0, 2.0))
    assert len(a) == pytest.approx(2 * len(b), rel=0.02)           # twice the rate: half the length, an octave up
    fa, fb = (np.fft.rfftfreq(1 << 16, 1 / SR)[np.argmax(np.abs(np.fft.rfft(x[:int(0.15 * SR)], 1 << 16)))] for x in (a, b))
    assert fb / fa == pytest.approx(2.0, rel=0.1)


def test_analog_cr78_and_606_voices():
    hi, lo = R["cr78_clave"]["fn"](SR, 1.0), R["cr78_bongo"]["fn"](SR, 1.0)
    fr = np.fft.rfftfreq(1 << 15, 1 / SR)
    assert fr[np.argmax(np.abs(np.fft.rfft(hi, 1 << 15)))] == pytest.approx(2500, rel=0.03)
    assert fr[np.argmax(np.abs(np.fft.rfft(lo[int(0.03 * SR):], 1 << 15)))] < 400
    assert len(R["tr606_open_hat"]["fn"](SR, 1.0)) > 3 * len(R["tr606_hat"]["fn"](SR, 1.0))


def test_kits_resolve():
    for kit in ("909", "linn", "cr78", "707", "606", "rock", "acoustic_jazz", "brush_jazz"):
        for role in DM.KIT_ROLES:
            name, params = DM.kit_drum(kit, role)
            assert name in R, (kit, role, name)
            assert set(params) <= set(R[name]["params"]), (kit, role, params)
    assert DM.kit_drum("909", "snare") == ("tr909_snare", {})
    assert DM.kit_drum("linn", "tom_lo") == ("linn_tom", {"tune": 0.7})
    assert DM.kit_drum("linn", "tom_lo", {"decay": 0.2}) == ("linn_tom", {"tune": 0.7, "decay": 0.2})
    assert DM.kit_drum("909", "kick909") == ("kick909", {})                # not a role: unchanged
    assert DM.kit_drum("606", "clap") == ("clap", {})                      # the kit has none: the drum of that name
    t = [DM.kit_drum("909", r)[0] for r in ("tom_lo", "tom_mid", "tom_hi")]
    assert len(set(t)) == 3


def test_kit_in_a_layer():
    lay = {"type": "pattern", "kit": "909", "kind": "snare", "hits": [0.0, 0.25]}
    y = spec.render_layers([lay], SR, 120)
    ref = spec.render_layers([{"type": "pattern", "kind": "tr909_snare", "hits": [0.0, 0.25]}], SR, 120)
    assert np.array_equal(y, ref)
    y2 = spec.render_layers([{"type": "drum", "kit": "707", "kind": "tom_hi"}], SR, 120)
    assert np.array_equal(y2, spec.render_layers([{"type": "drum", "kind": "tr707_tom", "params": {"tune": 1.2}}], SR, 120))
    y3 = spec.render_layers([{"type": "pattern", "kit": {"extends": "909", "snare": "tr909_rim"}, "kind": "snare", "hits": [0.0]}], SR, 120)
    assert np.array_equal(y3, spec.render_layers([{"type": "pattern", "kind": "tr909_rim", "hits": [0.0]}], SR, 120))
