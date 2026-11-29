"""IAMF (AOMedia Immersive Audio Model and Formats) writer: a standalone IA Sequence (.iamf, a stream of OBUs) carrying
soundsynth's loudspeaker layouts as one channel-based Audio Element, or AmbiX as one scene-based Audio Element, coded as
LPCM (codec_id "ipcm") with one Mix Presentation. Syntax from the IAMF specification
(https://aomediacodec.github.io/iamf/): OBU header 3.2, IA Sequence Header 3.4, Codec Config 3.5 and the ipcm
DecoderConfig, Audio Element 3.6 (Scalable Channel Layout Config, one layer; Ambisonics mono mode), Mix Presentation
3.7, Audio Frame OBUs with implicit substream ids (obu_type 6 + id)."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# soundsynth layout -> (loudspeaker_layout, expanded_loudspeaker_layout or None, mix-presentation sound_system,
#                  coupled pairs in substream order, mono channels in substream order)   (spec 3.6.1, 3.6.2.3, 3.7.5)
# IAMF names: 5.1ch L/C/R/Ls/Rs/LFE; 7.1ch L/C/R/Lss/Rss/Lrs/Rrs/LFE; 9.1.6ch FLc(+-30)/FC/FRc/FL(+-60)/FR/SiL/SiR/
# BL/BR/TpFL/TpFR/TpSiL/TpSiR/TpBL/TpBR/LFE1: soundsynth's FL/FR (+-30) are the 9.1.6 FLc/FRc, its FLw/FRw the FL/FR.
CHANNEL_LAYOUTS = {
    "stereo": (1, None, 0, (("L", "R"),), ()),
    "5.1": (2, None, 1, (("FL", "FR"), ("BL", "BR")), ("FC", "LFE")),
    "5.1.2": (3, None, 2, (("FL", "FR"), ("BL", "BR"), ("TFL", "TFR")), ("FC", "LFE")),
    "5.1.4": (4, None, 3, (("FL", "FR"), ("BL", "BR"), ("TFL", "TFR"), ("TBL", "TBR")), ("FC", "LFE")),
    "7.1": (5, None, 8, (("FL", "FR"), ("SL", "SR"), ("BL", "BR")), ("FC", "LFE")),
    "7.1.4": (7, None, 9, (("FL", "FR"), ("SL", "SR"), ("BL", "BR"), ("TFL", "TFR"), ("TBL", "TBR")), ("FC", "LFE")),
    "9.1.6": (15, 8, 13, (("FL", "FR"), ("FLw", "FRw"), ("SL", "SR"), ("BL", "BR"), ("TFL", "TFR"), ("TSL", "TSR"),
                          ("TBL", "TBR")), ("FC", "LFE")),
}
SAMPLE_RATES = (16000, 32000, 44100, 48000, 96000)      # the ipcm DecoderConfig allows these
FRAME = 1024                                             # samples per Audio Frame OBU
OBU_CODEC_CONFIG, OBU_AUDIO_ELEMENT, OBU_MIX_PRESENTATION, OBU_TEMPORAL_DELIMITER, OBU_SEQUENCE_HEADER = 0, 1, 2, 4, 31
OBU_AUDIO_FRAME_ID0 = 6


def leb128(n: int) -> bytes:
    n, out = int(n), bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _q78(db: float) -> bytes:
    return int(np.clip(round(db * 256.0), -32768, 32767)).to_bytes(2, "big", signed=True)


def _string(s: str) -> bytes:
    return s.encode("utf-8")[:127] + b"\0"


def obu(obu_type: int, payload: bytes, trim_end: int = 0, trim_start: int = 0) -> bytes:
    """One OBU: header (type, redundant 0, trimming flag for audio frames, no extension), leb128 size, payload."""
    trim = obu_type >= 5 and obu_type < 24 and (trim_end or trim_start)
    head = bytes([(obu_type << 3) | (0x02 if trim else 0)])
    body = (leb128(trim_end) + leb128(trim_start) if trim else b"") + payload
    return head + leb128(len(body)) + body


def _pcm(x: np.ndarray, bits: int, dither, seed: int) -> np.ndarray:
    """Integer samples (as core.write_wav: tpdf dither at 16 bits by default, digital silence stays silent)."""
    x = np.clip(np.asarray(x, float), -1.0, 1.0)
    S = float(2 ** (bits - 1))
    if dither == "auto":
        dither = "tpdf" if bits == 16 else None
    if dither not in (None, False, "", "none"):
        from .dsp import quantize
        ints = np.clip(np.round(quantize(x, bits=bits, dither=dither, seed=seed) * S), -S, S - 1)
        ints[x == 0.0] = 0.0
    else:
        ints = np.trunc(x * (S - 1))
    return ints.astype(np.int64)


def _frame_bytes(ints: np.ndarray, bits: int) -> bytes:
    """Little-endian PCM of one mono or interleaved stereo frame (rows = samples)."""
    a = np.ascontiguousarray(ints.reshape(-1)).astype("<i4")
    return a.view("<u1").reshape(-1, 4)[:, : bits // 8].tobytes()


def _loudness(y: np.ndarray, sr: int, names) -> float:
    """Ungated BS.1770 programme loudness of the channels (LFE out, surround and rear at +1.5 dB), LKFS.
    ponytail: no 400 ms gating, so quiet passages pull it down; a measured loudness only labels the mix."""
    from .analysis import _k_weight
    w = {n: (1.41 if n in ("BL", "BR", "SL", "SR", "Ls", "Rs") else 1.0) for n in names}
    p = sum(w[n] * float(np.mean(_k_weight(y[:, i], sr) ** 2)) for i, n in enumerate(names) if n != "LFE")
    return -0.691 + 10.0 * math.log10(p + 1e-12)


def iamf_bytes(y, sr: int, layout: str, bits: int = 24, dither="auto", seed: int = 0, title: str = "soundsynth") -> bytes:
    """The IA Sequence of `y` (frames x channels in soundsynth's channel order for `layout`: a key of CHANNEL_LAYOUTS, or
    ambix1..ambix3 in ACN / SN3D)."""
    from .multichannel import LAYOUTS, _ambix_order
    y = np.asarray(y, float)
    y = y[:, None] if y.ndim == 1 else y
    if sr not in SAMPLE_RATES:
        raise ValueError(f"IAMF LPCM sample rate {sr}: one of {SAMPLE_RATES}")
    if bits not in (16, 24, 32):
        raise ValueError("bits: 16, 24 or 32")
    order = _ambix_order(layout) if layout.startswith("ambix") else 0
    if order:
        C = (order + 1) ** 2
        names = [f"ACN{i}" for i in range(C)]
        groups = [(i,) for i in range(C)]                     # mono mode: one substream per ACN channel
        element = (bytes([1 << 5]) + leb128(0) + leb128(C) + b"".join(leb128(i) for i in range(C)) + leb128(0)
                   + leb128(0) + bytes([C, C]) + bytes(range(C)))   # ambisonics_mode MONO, channel_mapping identity
        sound_system, profile = 0, 0                          # loudness measured on a stereo rendering
    elif layout in CHANNEL_LAYOUTS:
        ll, ell, sound_system, pairs, monos = CHANNEL_LAYOUTS[layout]
        names = ["L", "R"] if layout == "stereo" else list(LAYOUTS[layout][0])
        groups = [tuple(names.index(c) for c in p) for p in pairs] + [(names.index(c),) for c in monos]
        n = len(groups)
        cfg = bytes([1 << 5, ll << 4, n, len(pairs)]) + (bytes([ell]) if ell is not None else b"")
        element = bytes([0]) + leb128(0) + leb128(n) + b"".join(leb128(i) for i in range(n)) + leb128(0) + cfg
        profile = 2 if ell is not None else 0                 # expanded layouts came with IAMF 1.1 (base-enhanced)
    else:
        raise ValueError(f"IAMF layout {layout!r}: one of {', '.join(CHANNEL_LAYOUTS)}, ambix1..ambix3")
    if y.shape[1] != len(names):
        raise ValueError(f"layout {layout} has {len(names)} channels, the signal {y.shape[1]}")
    if len(groups) > 18:
        raise ValueError("at most 18 substreams with implicit ids")
    audio_element_id = 1
    element = leb128(audio_element_id) + element
    header = obu(OBU_SEQUENCE_HEADER, b"iamf" + bytes([profile, profile]))
    codec = obu(OBU_CODEC_CONFIG, leb128(0) + b"ipcm" + leb128(FRAME) + (0).to_bytes(2, "big", signed=True)
                + bytes([1, bits]) + int(sr).to_bytes(4, "big"))   # little-endian samples
    peak = float(np.max(np.abs(y), initial=0.0))
    loud = _loudness(y, sr, names) if not order else _loudness(y[:, :1], sr, ["C"])
    mix_gain = lambda pid: leb128(pid) + leb128(sr) + bytes([0x80]) + _q78(0.0)  # mode 1: no param blocks, 0 dB
    rendering = bytes([0]) + leb128(1) + leb128(0)          # loudspeaker defaults; extension = num_parameters 0
    mix = (leb128(1) + leb128(1) + _string("en-us") + _string(title) + leb128(1) + leb128(1) + leb128(audio_element_id)
           + _string(title) + rendering + mix_gain(100) + mix_gain(101) + leb128(1)
           + bytes([(2 << 6) | (sound_system << 2)]) + bytes([0]) + _q78(loud) + _q78(20 * math.log10(peak + 1e-12))
           + bytes([0]))                                      # one layout, LoudnessInfo integrated + digital peak; no tags
    out = bytearray(header + codec + obu(OBU_AUDIO_ELEMENT, element) + obu(OBU_MIX_PRESENTATION, mix))
    ints = _pcm(y, bits, dither, seed)
    n = ints.shape[0]
    nfr = max(1, -(-n // FRAME))
    ints = np.vstack([ints, np.zeros((nfr * FRAME - n, ints.shape[1]), np.int64)])
    for k in range(nfr):
        out += obu(OBU_TEMPORAL_DELIMITER, b"")
        trim = nfr * FRAME - n if k == nfr - 1 else 0
        for sid, g in enumerate(groups):
            out += obu(OBU_AUDIO_FRAME_ID0 + sid, _frame_bytes(ints[k * FRAME:(k + 1) * FRAME, list(g)], bits), trim_end=trim)
    return bytes(out)


def write_iamf(path, y, sr: int, layout: str, bits: int = 24, **kw) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(iamf_bytes(y, sr, layout, bits=bits, **kw))
    return path


def read_iamf(path) -> list:
    """The OBUs of an IA Sequence: [(obu_type, flags, payload bytes)] (trimming fields left in the payload)."""
    b, i, out = Path(path).read_bytes(), 0, []
    while i < len(b):
        h = b[i]
        i += 1
        size = shift = 0
        while True:
            c = b[i]
            i += 1
            size |= (c & 0x7F) << shift
            shift += 7
            if not c & 0x80:
                break
        out.append((h >> 3, h & 7, b[i:i + size]))
        i += size
    return out
