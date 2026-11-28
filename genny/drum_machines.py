"""Drum-machine voices (909 snare, toms, rim, clap and sampled cymbals; sampled-era linn / 707 / 727 kits; analog cr78 / 606) and named drum kits."""
from __future__ import annotations
import zlib
import numpy as np
from . import filters as F
from . import osc as O
from . import presets
from .core import DEFAULT_SR, samples
from .drums import drum
from .more_drums import _metal, _vel

# ---------------------------------------------------------------------------------------------- shared helpers
SNARE_DROP_MS = 20.0                       # the trigger's pitch fall of the 909 snare VCOs lasts about this long
SNARE_DROP_TAU = SNARE_DROP_MS * 1e-3 / 3  # three time constants: 95 % of the fall is done at SNARE_DROP_MS
CLAP_BURSTS, CLAP_SPACING = 4, 0.009       # hand clap: bursts and their spacing (s)
CYM_BITS, CYM_RATE, CYM_LP = 6, 30000.0, 10000.0   # 909 cymbal ROM: word length, sample rate, output pole
ACCENT_GAIN = 2.0                          # full accent adds this much to the gain: 1 + 2 = about 3x amplitude


def _e(t, tau):
    return np.exp(-t / max(tau, 1e-4))


def _pk(y):
    return y / (np.abs(y).max() + 1e-12)


def _lp(y, fc, sr, order=2):
    return F.lowpass(y, min(fc, 0.45 * sr), sr, 0.707, order) if fc > 0 else y


def _edge(y, sr):
    """Short ramp in (a trigger starts from zero) and 4 ms ramp out."""
    n = len(y)
    a, b = min(max(1, int(2e-4 * sr)), n // 4), min(int(4e-3 * sr), n // 4)
    y = y.copy()
    y[:a] *= np.linspace(0, 1, a, endpoint=False)
    y[n - b:] *= np.linspace(1, 0, b)
    return y


def _hold(y, sr, rate):
    """Zero-order hold at `rate` Hz (a DAC clocked below the output rate)."""
    if rate >= sr:
        return y
    k = np.round(np.floor(np.arange(len(y)) * rate / sr) * sr / rate).astype(int)
    return y[np.minimum(k, len(y) - 1)]


def _quant(y, bits):
    """Two's-complement word: 2**bits codes over [-1, 1)."""
    m = 2.0 ** (bits - 1)
    return np.clip(np.round(y * m), -m, m - 1) / m


def _play(y, ratio):
    """Replay a stored sample at `ratio` times its rate (pitch and speed together)."""
    m = max(8, int((len(y) - 1) / ratio))
    return np.interp(np.arange(m) * ratio, np.arange(len(y)), y)


def _vco(f, sr):
    """Triangle core through a diode shaper: close to a sine, starts at zero."""
    ph = np.cumsum(f) / sr
    tri = 1 - 4 * np.abs(((ph + 0.25) % 1.0) - 0.5)
    return np.sin(0.5 * np.pi * tri) + 0.03 * tri


def _acc(accent):
    return 1.0 + ACCENT_GAIN * float(np.clip(accent, 0, 1))


def _voice(name, desc, **params):
    """Register a drum whose kernel is `kernel(sr, vel, **params)`; defaults come from the declared params."""
    def deco(kernel):
        dflt = {k: v[0] for k, v in params.items()}

        def fn(sr=DEFAULT_SR, vel=1.0, **kw):
            return kernel(sr, vel, **{**dflt, **kw})
        fn.__name__, fn.__doc__ = name, kernel.__doc__
        return drum(name, desc, **params)(fn)
    return deco


_AC = (0.0, "0..1 accent: up to about 3x the amplitude and a deeper pitch drop")

# ---------------------------------------------------------------------------------------------- TR-909 analog voices


@_voice("tr909_snare", "909 snare: two triangle-to-sine oscillators (the second about a fifth above the first) that fall in pitch for about 20 ms after the trigger, plus snappy noise (high-passed on a medium envelope, low-passed on a faster one).",
        tune=(185.0, "Hz of VCO-1 once the drop is over"), tone=(0.5, "0..1 level of VCO-2 and the high-pass corner of the noise"),
        snappy=(0.5, "0..1 noise level"), decay=(0.2, "s"), accent=_AC)
def tr909_snare(sr, vel, tune, tone, snappy, decay, accent):
    n = samples(1.3 * decay + 0.03, sr)
    t = np.arange(n) / sr
    drop = 0.7 * (1 + 0.5 * accent)
    f = tune * (1 + drop * _e(t, SNARE_DROP_TAU))
    tonal = (_vco(f, sr) + tone * 0.8 * _vco(f * 1.47, sr)) * _e(t, decay / 3.5)
    hi = F.highpass(O.white(n, seed=909), 1200 + 2400 * tone, sr) * _e(t, decay * 0.45)
    lo = F.lowpass(O.white(n, seed=910), 5000, sr) * _e(t, decay * 0.2) * 0.5
    y = tonal + 1.4 * snappy * (hi + lo)
    return _edge(_pk(y) * 0.5 * _acc(accent) * _vel(vel), sr)


def _tom909(name, f0, decay):
    @_voice(name, f"909 {name[6:].replace('_', ' ')} tom: three triangle-to-sine oscillators with a pitch drop, an exponential decay and a short noise click.",
            tune=(f0, "Hz after the pitch drop"), decay=(decay, "s"), drop=(1.0, "pitch drop depth (1 = starts an octave up)"),
            accent=_AC)
    def tom(sr, vel, tune, decay, drop, accent):
        n = samples(decay + 0.03, sr)
        t = np.arange(n) / sr
        f = tune * (1 + drop * (1 + 0.5 * accent) * _e(t, 0.03))
        y = sum(a * _vco(f * r, sr) * _e(t, decay / (3.0 + i)) for i, (r, a) in enumerate(((1.0, 1.0), (1.5, 0.35), (2.2, 0.15))))
        y = y + 0.3 * F.bandpass(O.white(n, seed=911), 1500, sr, 1.0) * _e(t, 0.004)
        return _edge(_pk(y) * 0.6 * _acc(accent) * _vel(vel), sr)
    return tom


for _nm, _f, _d in (("tr909_tom_lo", 96.0, 0.38), ("tr909_tom_mid", 148.0, 0.32), ("tr909_tom_hi", 220.0, 0.28)):
    _tom909(_nm, _f, _d)


@_voice("tr909_rim", "909 rimshot: an impulse rings three resonant band-passes, is hard clipped and high-passed: a hard, short, hollow crack.",
        tune=(1.0, "scale of the three resonances (500, 1000, 1800 Hz)"), decay=(0.06, "s"), accent=_AC)
def tr909_rim(sr, vel, tune, decay, accent):
    n = samples(decay + 0.01, sr)
    t = np.arange(n) / sr
    imp = np.zeros(n)
    imp[: max(2, int(2e-4 * sr))] = 1.0
    y = sum(g * F.bandpass(imp, fc * tune, sr, 8.0) for fc, g in ((500, 1.0), (1000, 0.8), (1800, 0.6)))
    y = np.clip(3.0 * _pk(y), -1, 1)
    y = F.highpass(y, 300, sr) * _e(t, decay / 4)
    return _edge(_pk(y) * 0.5 * _acc(accent) * _vel(vel), sr)


@_voice("tr909_clap", "909 hand clap: noise through a ~1 kHz band-pass, four bursts about 9 ms apart, the last one the longest.",
        tune=(960.0, "Hz band-pass centre"), decay=(0.25, "s of the last burst"), spacing=(CLAP_SPACING, "s between bursts"), accent=_AC)
def tr909_clap(sr, vel, tune, decay, spacing, accent):
    n = samples(CLAP_BURSTS * spacing + decay + 0.02, sr)
    t = np.arange(n) / sr
    env = np.zeros(n)
    for i in range(CLAP_BURSTS):
        d = t - i * spacing
        tau = decay / 4 if i == CLAP_BURSTS - 1 else 0.0025
        env += np.where(d >= 0, np.minimum(1.0, d / 3e-4) * _e(d, tau), 0.0)
    y = F.highpass(F.bandpass(O.white(n, seed=912), tune, sr, 1.2), 500, sr) * env
    return _edge(_pk(y) * 0.6 * _acc(accent) * _vel(vel), sr)


def _cym909(sr, vel, lo, hi, count, decay, tune, lp, bits, rate, accent, seed):
    """A metallic cymbal sampled the way the 909 ROMs were: enveloped, held at `rate`, cut to `bits` bits, then low-passed."""
    n = samples(decay + 0.02, sr)
    t = np.arange(n) / sr
    y = _metal(n, sr, np.random.default_rng(seed), lo * tune, min(hi * tune, 0.45 * sr), count, decay * 2)
    y = y * _e(t, decay / 4) * np.clip(1 - t / (n / sr), 0, 1) * np.minimum(1.0, t / 3e-4)
    y = _quant(_hold(_pk(y) * 0.97, sr, rate), int(bits))
    return _lp(y, lp, sr) * 0.5 * _acc(accent) * _vel(vel)


def _cym_reg(name, desc, lo, hi, count, decay, seed):
    @_voice(name, desc, tune=(1.0, "partial scale (the clock pot)"), decay=(decay, "s (the VCA / address decay)"),
            lp=(CYM_LP, "Hz output low-pass, 0 = off"), bits=(CYM_BITS, "bits of the sample word"),
            rate=(CYM_RATE, "Hz sample rate"), accent=_AC)
    def cym(sr, vel, tune, decay, lp, bits, rate, accent):
        return _cym909(sr, vel, lo, hi, count, decay, tune, lp, bits, rate, accent, seed)
    return cym


_cym_reg("tr909_hat", "909 closed hat: a 6-bit, 30 kHz sampled metallic cymbal, short.", 2500, 9000, 40, 0.06, 601)
_cym_reg("tr909_open_hat", "909 open hat: the same 6-bit sampled hat with a long decay.", 2500, 9000, 40, 0.4, 601)
_cym_reg("tr909_crash", "909 crash: a 6-bit, 30 kHz sampled crash, low and wide.", 400, 9000, 60, 1.1, 602)
_cym_reg("tr909_ride", "909 ride: a 6-bit, 30 kHz sampled ride, tighter and higher than the crash.", 800, 8000, 45, 1.1, 603)

# ---------------------------------------------------------------------------------------------- shared raw kernels
# kernel(t, sr, rng, d, k, **kw) -> raw wave; d = decay (s), k = pitch scale (1 for sampled voices, which replay at `tune`)


def _nz(rng, t):
    return O.white(len(t), seed=int(rng.integers(1_000_000)))


def _kick(t, sr, rng, d, k, f=55, drop=1.5, tau=0.02, click=0.4):
    y = np.sin(2 * np.pi * np.cumsum(k * f * (1 + drop * _e(t, tau))) / sr) * _e(t, d / 4)
    return y + click * F.bandpass(_nz(rng, t), 3000, sr, 1.0) * _e(t, 0.003)


def _snare(t, sr, rng, d, k, f=190, nf=3500, tone=0.7, drop=0.4):
    fr = k * f * (1 + drop * _e(t, 0.01))
    y = tone * (np.sin(2 * np.pi * np.cumsum(fr) / sr) + 0.6 * np.sin(2 * np.pi * np.cumsum(fr * 1.6) / sr)) * _e(t, d / 5)
    return y + F.bandpass(_nz(rng, t), nf * k, sr, 0.7) * _e(t, d / 3.5)


def _stick(t, sr, rng, d, k, f=1700):
    y = (np.sin(2 * np.pi * f * k * t) + 0.5 * np.sin(2 * np.pi * f * 1.45 * k * t)) * _e(t, d / 5)
    return y + 0.5 * F.bandpass(_nz(rng, t), 3000, sr, 1.0) * _e(t, 0.002)


def _clap(t, sr, rng, d, k, f=1200, bursts=3, gap=0.010):
    env = sum(np.where(t >= i * gap, _e(t - i * gap, d / 4 if i == bursts - 1 else 0.004), 0.0) for i in range(bursts))
    return F.bandpass(_nz(rng, t), f * k, sr, 1.5) * env


def _hat(t, sr, rng, d, k, lo=5000, hi=12000, count=24):
    return _metal(len(t), sr, rng, lo * k, min(hi * k, 0.45 * sr), count, d * 2) * _e(t, d / 3)


def _cow(t, sr, rng, d, k, f1=540, f2=800):
    y = np.tanh(2.5 * (np.sin(2 * np.pi * f1 * k * t) + np.sin(2 * np.pi * f2 * k * t)))
    return F.bandpass(y, 700 * k, sr, 1.0) * (0.3 + 0.7 * _e(t, d / 8)) * _e(t, d / 3)


def _tamb(t, sr, rng, d, k):
    y = _metal(len(t), sr, rng, 3500 * k, min(10000 * k, 0.45 * sr), 20, d * 2) + 0.4 * F.highpass(_nz(rng, t), 5000, sr)
    return y * (_e(t, d / 4) + 0.6 * np.where(t >= 0.02, _e(t - 0.02, d / 4), 0.0))


def _cabasa(t, sr, rng, d, k):
    env = _e(t, d / 5) + 0.7 * np.where(t >= 0.012, _e(t - 0.012, d / 5), 0.0)
    return F.bandpass(_nz(rng, t), 6500 * k, sr, 1.0) * env


def _tom(t, sr, rng, d, k, f=110, drop=0.6, tau=0.04, click=0.2):
    y = np.sin(2 * np.pi * np.cumsum(k * f * (1 + drop * _e(t, tau))) / sr) * _e(t, d / 4)
    return y + click * F.bandpass(_nz(rng, t), 1500, sr, 1.0) * _e(t, 0.004)


def _conga(t, sr, rng, d, k, f=330, drop=0.15, tau=0.01):
    y = np.sin(2 * np.pi * np.cumsum(k * f * (1 + drop * _e(t, tau))) / sr) * _e(t, d / 4)
    y += 0.3 * np.sin(2 * np.pi * 1.5 * f * k * t) * _e(t, d / 8)
    return y + 0.25 * F.bandpass(_nz(rng, t), 2500, sr, 1.0) * _e(t, 0.005)


def _guiro(t, sr, rng, d, k):
    am = 0.5 + 0.5 * ((t * 28.0) % 1.0)
    return F.bandpass(_nz(rng, t), 2800 * k, sr, 2.0) * am * np.where(t < d * 0.6, 1.0, _e(t - d * 0.6, d / 8))


def _maracas(t, sr, rng, d, k):
    return F.bandpass(_nz(rng, t), 5500 * k, sr, 1.0) * (1 - _e(t, 0.006)) * _e(t, d / 3)


def _clave(t, sr, rng, d, k, f=2500):
    return np.sin(2 * np.pi * f * k * t) * _e(t, d / 5)


def _timbales(t, sr, rng, d, k, f=520):
    y = np.sin(2 * np.pi * np.cumsum(k * f * (1 + 0.1 * _e(t, 0.01))) / sr) * _e(t, d / 4)
    y += 0.5 * np.sin(2 * np.pi * 2.3 * f * k * t) * _e(t, d / 6)
    return y + 0.4 * F.highpass(_nz(rng, t), 4000, sr) * _e(t, 0.006)


def _agogo(t, sr, rng, d, k, f=700):
    return (np.sin(2 * np.pi * f * k * t) + 0.8 * np.sin(2 * np.pi * 1.504 * f * k * t)) * _e(t, d / 4)


def _whistle(t, sr, rng, d, k, f=2600):
    fr = k * f * (1 + 0.01 * np.sin(2 * np.pi * 6 * t))
    y = np.sin(2 * np.pi * np.cumsum(fr) / sr) + 0.15 * F.bandpass(_nz(rng, t), f * k, sr, 4.0)
    return y * np.minimum(1.0, t / 0.02) * _e(t, d / 3)


def _chime(t, sr, rng, d, k, f=3300):
    y = np.zeros_like(t)
    for i, r in enumerate((1.0, 1.26, 1.5, 1.89, 2.25, 2.7, 3.2, 3.7)):
        ti = i * 0.012
        y += np.where(t >= ti, np.sin(2 * np.pi * min(f * r * k, 0.45 * sr) * t) * _e(t - ti, d / 4), 0.0) / (1 + 0.15 * i)
    return y


def _quijada(t, sr, rng, d, k):
    rattle = F.bandpass(_nz(rng, t), 3000, sr, 1.5) * (0.5 + 0.5 * np.sign(np.sin(2 * np.pi * 90 * t))) * _e(t, d / 3)
    return rattle + F.bandpass(_nz(rng, t), 1200, sr, 1.0) * _e(t, 0.008)


def _cym(t, sr, rng, d, k, lo=3000, hi=10000, count=40):
    return _metal(len(t), sr, rng, lo * k, min(hi * k, 0.45 * sr), count, d * 2) * _e(t, d / 4)


# ---------------------------------------------------------------------------------------------- machine families
def _add(machine, name, desc, kern, dec, kw=None, sampled=None):
    """Register `<machine>_<name>`. sampled=(bits, rate, cutoff): a stored sample replayed at `tune`, held, cut to
    `bits` bits and low-passed; sampled=None: an analog voice whose `tune` scales its frequencies."""
    full, kw = f"{machine}_{name}", dict(kw or {})
    seed = zlib.crc32(full.encode()) % 100000
    params = dict(tune=(1.0, "pitch scale" + (" (replay-rate ratio)" if sampled else "")), decay=(dec, "s"))
    if sampled:
        params.update(bits=(sampled[0], "bits of the stored sample"), rate=(sampled[1], "Hz sample rate of the DAC clock"),
                      cutoff=(sampled[2], "Hz output low-pass"))

    def kernel(sr, vel, tune, decay, bits=0, rate=0.0, cutoff=0.0):
        n = samples(decay + 0.02, sr)
        t = np.arange(n) / sr
        rng = np.random.default_rng(seed)
        if sampled:
            y = _play(_pk(kern(t, sr, rng, decay, 1.0, **kw)), tune)
            y = _lp(_quant(_hold(y, sr, rate), int(bits)), cutoff, sr)
        else:
            y = _pk(kern(t, sr, rng, decay, tune, **kw))
        return _edge(y, sr) * 0.7 * _vel(vel)
    _voice(full, desc, **params)(kernel)


_LINN = (8, 28000.0, 9000.0)       # the sampled-era character: 8 bits, ~28 kHz, a voltage-controlled low-pass
for _n, _desc, _k, _d, _kw, _s in (
        ("kick", "kick, with the low-pass closing on the tail", _kick, 0.35, dict(f=52, drop=1.2, tau=0.025, click=0.5), (8, 28000.0, 4000.0)),
        ("snare", "snare: body tone and bright noise", _snare, 0.25, {}, _LINN),
        ("sidestick", "side stick (a rim click)", _stick, 0.06, {}, _LINN),
        ("clap", "hand claps, three bursts then a tail", _clap, 0.25, {}, _LINN),
        ("cowbell", "cowbell, two clipped tones", _cow, 0.3, {}, _LINN),
        ("tambourine", "tambourine, jingles and a double hit", _tamb, 0.25, {}, _LINN),
        ("cabasa", "cabasa, a short scraped noise", _cabasa, 0.1, {}, _LINN),
        ("hat", "closed hat", _hat, 0.06, {}, _LINN),
        ("open_hat", "open hat", _hat, 0.4, {}, _LINN),
        ("tom", "tom: `tune` sets the replay rate (one sample, many pitches)", _tom, 0.4, {}, (8, 28000.0, 5000.0)),
        ("conga", "conga: `tune` sets the replay rate", _conga, 0.3, {}, (8, 28000.0, 5000.0))):
    _add("linn", _n, f"Linn-style {_desc} (8-bit, ~28 kHz, low-passed).", _k, _d, _kw, _s)

for _n, _desc, _k, _d, _kw in (
        ("kick", "kick, a decaying sine with a short fall", _kick, 0.3, dict(f=58, drop=0.4, tau=0.012, click=0.1)),
        ("snare", "snare, a sine and band-passed noise", _snare, 0.2, dict(f=210, tone=0.5)),
        ("rim", "rim click", _stick, 0.04, dict(f=1500)),
        ("hat", "hat, high-passed metallic noise", _hat, 0.07, dict(lo=6000, hi=11000, count=12)),
        ("cowbell", "cowbell, two band-passed tones", _cow, 0.25, dict(f1=560, f2=830)),
        ("guiro", "guiro, a scraped band-passed noise", _guiro, 0.25, {}),
        ("maracas", "maracas, soft-attack noise", _maracas, 0.1, {}),
        ("clave", "clave, a short ringing sine", _clave, 0.08, {}),
        ("bongo", "bongo, a decaying sine with a fall", _tom, 0.15, dict(f=330, drop=0.2, tau=0.01, click=0.1)),
        ("conga", "conga, a decaying sine with a fall", _tom, 0.2, dict(f=230, drop=0.2, tau=0.01, click=0.1))):
    _add("cr78", _n, f"CR-78-style {_desc} (analog, no sampling).", _k, _d, _kw)

for _n, _desc, _k, _d, _kw in (
        ("kick", "kick", _kick, 0.3, dict(f=50, drop=1.0, tau=0.02, click=0.5)),
        ("snare", "snare", _snare, 0.22, dict(f=200, nf=4000)),
        ("tom", "tom (`tune` is the replay-rate ratio)", _tom, 0.35, dict(f=120)),
        ("rim", "rim shot", _stick, 0.05, {}),
        ("cowbell", "cowbell", _cow, 0.3, {}),
        ("clap", "hand clap", _clap, 0.25, dict(f=1300)),
        ("tambourine", "tambourine", _tamb, 0.25, {}),
        ("hat", "closed hat", _hat, 0.05, {}),
        ("open_hat", "open hat", _hat, 0.35, {}),
        ("crash", "crash cymbal", _cym, 1.2, dict(lo=500, hi=10000, count=50)),
        ("ride", "ride cymbal", _cym, 1.0, dict(lo=900, hi=9000, count=40))):
    _add("tr707", _n, f"707-style {_desc} (8-bit, ~25 kHz sampled).", _k, _d, _kw, (8, 25000.0, 9000.0))

for _n, _desc, _k, _d, _kw in (
        ("bongo", "bongo", _tom, 0.15, dict(f=330, drop=0.2, tau=0.01, click=0.15)),
        ("conga", "conga", _conga, 0.3, {}),
        ("timbales", "timbales", _timbales, 0.3, {}),
        ("agogo", "agogo bell", _agogo, 0.35, {}),
        ("cabasa", "cabasa", _cabasa, 0.1, {}),
        ("maracas", "maracas", _maracas, 0.1, {}),
        ("whistle", "samba whistle", _whistle, 0.25, {}),
        ("star_chime", "star chime (a quick glissando of high bells)", _chime, 0.8, {}),
        ("quijada", "quijada (jawbone) rattle", _quijada, 0.25, {})):
    _add("tr727", _n, f"727-style {_desc} (Latin machine, 8-bit sampled).", _k, _d, _kw, (8, 25000.0, 9000.0))

for _n, _desc, _k, _d, _kw in (
        ("kick", "kick", _kick, 0.3, dict(f=60, drop=0.8, tau=0.02, click=0.2)),
        ("snare", "snare", _snare, 0.18, dict(f=230, nf=5000, tone=0.5)),
        ("tom", "tom", _tom, 0.3, dict(f=130, drop=0.4, tau=0.03)),
        ("hat", "closed hat, a few square oscillators", _hat, 0.05, dict(lo=5000, hi=11000, count=8)),
        ("open_hat", "open hat", _hat, 0.3, dict(lo=5000, hi=11000, count=8)),
        ("cymbal", "cymbal", _cym, 0.9, dict(lo=2000, hi=11000, count=10))):
    _add("tr606", _n, f"606-style {_desc} (analog).", _k, _d, _kw)

# ---------------------------------------------------------------------------------------------- named kits
KIT_ROLES = ("kick", "snare", "hat", "open_hat", "tom_lo", "tom_mid", "tom_hi", "crash", "ride", "clap", "rim",
             "cowbell", "tambourine", "cabasa", "conga")
KITS = presets.schema("drum_kit", {r: presets.F(str, default="") for r in KIT_ROLES})


def kit_drum(kit, role, params=None):
    """Resolve `role` (kick, snare, hat, tom_lo...) of a named kit (`909`, `linn`, `cr78`, `707`, `606`, `rock`, `acoustic_jazz`,
    `brush_jazz`, or your own `drum_kit` preset) into (drum name, params). A role the kit leaves empty, or a name that is not
    a role, is returned unchanged. A kit entry is `name` or `name:param=value,...`; `params` win over the entry's."""
    kit = presets.resolve("drum_kit", kit)
    spec = kit.get(role, "") if role in KIT_ROLES else ""
    name, _, txt = (spec or role).partition(":")
    out = {}
    for kv in filter(None, txt.split(",")):
        a, _, b = kv.partition("=")
        try:
            out[a] = float(b)
        except ValueError:
            out[a] = b
    out.update(params or {})
    return name, out
