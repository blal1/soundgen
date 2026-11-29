"""Multichannel and spatial output, ornaments, a measured default HRTF and real-place convolution reverbs.

* `layout` on a spec: "5.1" / "7.1" / "5.1.2" / "5.1.4" / "7.1.4" / "9.1.6" (WAV with WAVE_FORMAT_EXTENSIBLE and its
  channel mask; the height layouts pan by 3-D VBAP), "adm" (open object-based export: a BW64 file, ITU-R BS.2088,
  carrying one track per object and its ADM metadata, ITU-R BS.2076, in `axml` and `chna` chunks; any ADM renderer,
  e.g. the EBU reference `ear` (BS.2127), renders it to any BS.2051 layout), "ambix1".."ambix3" (AmbiX: ACN channel order, SN3D normalisation),
  "binaural" (each layer through the measured HRTF), "stereo" (the ordinary renderer, unchanged). Every top-level layer
  is placed by its own `azimuth` (degrees, 0 ahead, +90 right, 180 behind), `elevation` (degrees up), `width` (degrees
  between the two objects of a stereo layer) and `lfe` (0..1 send to the LFE channel). `render_multichannel`,
  `render_to_file`.
* layer `ornament`: a melody with trills, mordents, appoggiaturas, turns, harp glissandi, Irish cuts / rolls,
  gamaka and blues bends, on any instrument.
* effect `binaural_hrtf`: a mono source at a fixed direction through the measured KEMAR HRTF (soundsynth/data).
* effect `place_reverb`: convolution with a measured impulse response of a real place (OpenAIR files the user
  downloads; see `PLACES`).
"""
from __future__ import annotations

import math
import os
import re
import struct
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy import special
from scipy.signal import fftconvolve, sosfilt, butter

from . import instruments as I
from . import notes as N
from . import spec as SP
from .core import DEFAULT_SR, declick, mix, normalize, pad_to, samples, silence, to_mono, trim_tail, write_wav
from .fx import effect
from .physical.space import vbap_gains
from .spec import SpecError, layer_type

# ============================================================================ loudspeaker layouts
# channel names in WAV order (the order of the mask bits), nominal azimuth of each (degrees, +right: the standard's
# +left angles negated; None = LFE), WAVE_FORMAT_EXTENSIBLE mask. HEIGHTS: elevation of each channel (degrees up) of
# the layouts with a height layer, rendered by 3-D VBAP; the others pan on their horizontal ring.
_TOP = {"TFL": 0x1000, "TFR": 0x4000, "TBL": 0x8000, "TBR": 0x20000}      # SPEAKER_TOP_FRONT_LEFT .. TOP_BACK_RIGHT
LAYOUTS = {
    "5.1": (("FL", "FR", "FC", "LFE", "BL", "BR"), (-30.0, 30.0, 0.0, None, -110.0, 110.0), 0x3F),
    "7.1": (("FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR"), (-30.0, 30.0, 0.0, None, -135.0, 135.0, -90.0, 90.0), 0x63F),
    "5.1.2": (("FL", "FR", "FC", "LFE", "BL", "BR", "TFL", "TFR"), (-30.0, 30.0, 0.0, None, -110.0, 110.0, -30.0, 30.0),
              0x3F | _TOP["TFL"] | _TOP["TFR"]),
    "5.1.4": (("FL", "FR", "FC", "LFE", "BL", "BR", "TFL", "TFR", "TBL", "TBR"),
              (-30.0, 30.0, 0.0, None, -110.0, 110.0, -30.0, 30.0, -110.0, 110.0), 0x3F | sum(_TOP.values())),
    "7.1.4": (("FL", "FR", "FC", "LFE", "BL", "BR", "SL", "SR", "TFL", "TFR", "TBL", "TBR"),
              (-30.0, 30.0, 0.0, None, -135.0, 135.0, -90.0, 90.0, -45.0, 45.0, -135.0, 135.0), 0x63F | sum(_TOP.values())),
}
# 9.1.6: the subset of BS.2051 system H (9+10+3) that IAMF 2.0 names 9.1.6 (FLc/FC/FRc/FL/FR/SiL/SiR/BL/BR/TpFL/TpFR/
# TpSiL/TpSiR/TpBL/TpBR/LFE1): mains M+-030 (FLc/FRc), wides M+-060 (FL/FR), sides M+-090, backs M+-135, tops U+-045,
# U+-090, U+-135 at 30 degrees up. WAVEFORMATEXTENSIBLE has no bit for a top-side speaker nor for a wide, so the mask
# is 0 (no speaker assignment) and the channels follow the WAV order of the other layouts: FL FR FC LFE BL BR, then the
# wides FLw FRw, sides SL SR, tops TFL TFR TBL TBR TSL TSR.
LAYOUTS["9.1.6"] = (("FL", "FR", "FC", "LFE", "BL", "BR", "FLw", "FRw", "SL", "SR", "TFL", "TFR", "TBL", "TBR", "TSL", "TSR"),
                    (-30.0, 30.0, 0.0, None, -135.0, 135.0, -60.0, 60.0, -90.0, 90.0, -45.0, 45.0, -135.0, 135.0, -90.0, 90.0), 0)
HEIGHTS = {"5.1.2": (0.0,) * 6 + (30.0,) * 2, "5.1.4": (0.0,) * 6 + (30.0,) * 4, "7.1.4": (0.0,) * 8 + (30.0,) * 4,
           "9.1.6": (0.0,) * 10 + (30.0,) * 6}
LFE_HZ = 120.0           # LFE channel low-pass
STEREO_WIDTH = 60.0      # degrees between the two objects of a stereo layer (a +-30 pair)
_GUID_PCM = bytes.fromhex("0100000000001000800000aa00389b71")


@lru_cache(maxsize=None)
def _triplets(layout: str) -> tuple:
    """Triangulation of the layout's loudspeakers: the convex hull of their directions plus two virtual speakers, straight
    below (index -1, dropped) and straight above (index -2, shared equally by the height layer). Triplets of indices."""
    from scipy.spatial import ConvexHull
    from .physical.space import _unit
    az, el = LAYOUTS[layout][1], HEIGHTS[layout]
    idx = [i for i, a in enumerate(az) if a is not None]
    pts = np.array([_unit(az[i], el[i]) for i in idx] + [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    ids = idx + [-1, -2]
    return tuple(tuple(ids[k] for k in s) for s in ConvexHull(pts).simplices)


def _speaker_gains_3d(azimuth: float, elevation: float, layout: str) -> np.ndarray:
    from .physical.space import vbap3_gains
    names, az, _ = LAYOUTS[layout]
    el = HEIGHTS[layout]
    e = min(90.0, max(0.0, float(elevation)))            # no lower layer: a source below the horizon goes on the ring
    pos = lambda i: (az[i], el[i]) if i >= 0 else (0.0, -90.0 if i == -1 else 90.0)
    best = None
    for tri in _triplets(layout):
        gt = vbap3_gains(float(azimuth), e, [pos(i) for i in tri])
        if gt.min() >= -1e-9 and (best is None or gt.min() > best[1].min()):
            best = (tri, gt)
    g = np.zeros(len(names))
    top = [i for i, h in enumerate(el) if h > 0]
    for i, v in zip(*best):
        if i >= 0:
            g[i] += max(float(v), 0.0)
        elif i == -2:
            g[top] += max(float(v), 0.0) / math.sqrt(len(top))
    return g / max(float(np.linalg.norm(g)), 1e-12)


def speaker_gains(azimuth: float, layout: str = "5.1", elevation: float = 0.0) -> np.ndarray:
    """Loudspeaker gains (one per channel, LFE 0), unit power: 3-D VBAP over the loudspeaker triplets of a layout with
    a height layer (`HEIGHTS`), else pairwise 2-D VBAP on the horizontal ring (elevation ignored)."""
    if layout in HEIGHTS:
        return _speaker_gains_3d(azimuth, elevation, layout)
    names, az, _ = LAYOUTS[layout]
    ring = sorted((a, i) for i, a in enumerate(az) if a is not None)
    g = np.zeros(len(names))
    x = float(azimuth)
    for a, i in ring:
        if abs((x - a + 180.0) % 360.0 - 180.0) < 1e-9:          # on a speaker
            g[i] = 1.0
            return g
    for k in range(len(ring)):
        (a0, i0), (a1, i1) = ring[k], ring[(k + 1) % len(ring)]
        if (x - a0) % 360.0 <= (a1 - a0) % 360.0:
            g[[i0, i1]] = np.abs(vbap_gains(x, (a0, a1)))
            return g / np.linalg.norm(g)
    raise AssertionError("unreachable: the ring covers 360 degrees")


def ambix_gains(azimuth: float, elevation: float = 0.0, order: int = 1) -> np.ndarray:
    """Real spherical harmonics, ACN order, SN3D (W = 1), no Condon-Shortley phase: the AmbiX encoding gains of a
    plane wave from (azimuth +right, elevation up). (order + 1)^2 values."""
    phi, th = -math.radians(azimuth), math.radians(elevation)     # ambisonic azimuth is counter-clockwise
    out = np.zeros((order + 1) ** 2)
    for n in range(order + 1):
        for m in range(-n, n + 1):
            am = abs(m)
            norm = math.sqrt((2.0 - (m == 0)) * math.factorial(n - am) / math.factorial(n + am))
            p = (-1) ** am * special.lpmv(am, n, math.sin(th))
            out[n * n + n + m] = norm * p * (math.cos(m * phi) if m >= 0 else math.sin(am * phi))
    return out


def _ambix_order(layout: str) -> int | None:
    m = re.fullmatch(r"ambix([123])", str(layout))
    return int(m.group(1)) if m else None


def channel_mask(layout: str) -> int:
    return LAYOUTS[layout][2] if layout in LAYOUTS else 0


def write_wav_ext(path, y, sr: int, bits: int = 16, mask: int = 0, **kw) -> Path:
    """`core.write_wav` (same quantisation and dither), then the header rewritten as WAVE_FORMAT_EXTENSIBLE with
    `mask` (speaker positions; 0 for ambisonics)."""
    path = write_wav(path, y, sr, bits=bits, **kw)
    raw = path.read_bytes()
    i = raw.find(b"data", 12)
    n = struct.unpack("<I", raw[i + 4:i + 8])[0]
    ch, ba = int(y.shape[1]), int(y.shape[1]) * bits // 8
    fmt = struct.pack("<HHIIHHHHI", 0xFFFE, ch, int(sr), int(sr) * ba, ba, bits, 22, bits, mask) + _GUID_PCM
    body = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", n) + raw[i + 8:i + 8 + n]
    body += b"\0" * (n % 2)
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


# ============================================================================ open object-based export (ADM in BW64)
ADM_VERSION = "ITU-R_BS.2076-2"


def _adm_ids(n: int) -> list:
    if not 0 < n <= 0xFFF:
        raise ValueError(f"ADM export: 1 to 4095 objects, not {n}")
    return [f"{0x1000 + i + 1:04X}" for i in range(n)]


def adm_xml(objects, title: str = "soundsynth") -> bytes:
    """ADM metadata (ITU-R BS.2076-2) of static objects [(name, azimuth, elevation)], azimuth in soundsynth's sense (+right)
    written in the ADM's (+left). Object i is audioObject AO_1xxx -> audioPackFormat AP_00031xxx (type Objects) ->
    audioChannelFormat AC_00031xxx with one static audioBlockFormat (polar, distance 1), carried by audioTrackUID
    ATU_0000000i -> audioTrackFormat AT_00031xxx_01 -> audioStreamFormat AS_00031xxx (PCM)."""
    from xml.sax.saxutils import quoteattr
    ids = _adm_ids(len(objects))
    L = ['<?xml version="1.0" encoding="UTF-8"?>',
         '<ebuCoreMain xmlns="urn:ebu:metadata-schema:ebuCore_2014" xmlns:dc="http://purl.org/dc/elements/1.1/">',
         f'<coreMetadata><format><audioFormatExtended version="{ADM_VERSION}">',
         f'<audioProgramme audioProgrammeID="APR_1001" audioProgrammeName={quoteattr(title)}>',
         '<audioContentIDRef>ACO_1001</audioContentIDRef></audioProgramme>',
         f'<audioContent audioContentID="ACO_1001" audioContentName={quoteattr(title)}>']
    L += [f"<audioObjectIDRef>AO_{h}</audioObjectIDRef>" for h in ids]
    L.append("</audioContent>")
    for i, ((name, az, el), h) in enumerate(zip(objects, ids)):
        nm = quoteattr(str(name))
        a = -((float(az) + 180.0) % 360.0 - 180.0)             # +right -> +left
        e = float(np.clip(el, -90.0, 90.0))
        u = f"ATU_{i + 1:08X}"
        L += [f'<audioObject audioObjectID="AO_{h}" audioObjectName={nm}>',
              f"<audioPackFormatIDRef>AP_0003{h}</audioPackFormatIDRef><audioTrackUIDRef>{u}</audioTrackUIDRef></audioObject>",
              f'<audioPackFormat audioPackFormatID="AP_0003{h}" audioPackFormatName={nm} typeLabel="0003" typeDefinition="Objects">',
              f"<audioChannelFormatIDRef>AC_0003{h}</audioChannelFormatIDRef></audioPackFormat>",
              f'<audioChannelFormat audioChannelFormatID="AC_0003{h}" audioChannelFormatName={nm} typeLabel="0003" typeDefinition="Objects">',
              f'<audioBlockFormat audioBlockFormatID="AB_0003{h}_00000001">',
              f'<position coordinate="azimuth">{a:.4f}</position><position coordinate="elevation">{e:.4f}</position>'
              '<position coordinate="distance">1.0</position></audioBlockFormat></audioChannelFormat>',
              f'<audioStreamFormat audioStreamFormatID="AS_0003{h}" audioStreamFormatName={nm} formatLabel="0001" formatDefinition="PCM">',
              f"<audioChannelFormatIDRef>AC_0003{h}</audioChannelFormatIDRef><audioPackFormatIDRef>AP_0003{h}</audioPackFormatIDRef>"
              f"<audioTrackFormatIDRef>AT_0003{h}_01</audioTrackFormatIDRef></audioStreamFormat>",
              f'<audioTrackFormat audioTrackFormatID="AT_0003{h}_01" audioTrackFormatName={nm} formatLabel="0001" formatDefinition="PCM">',
              f"<audioStreamFormatIDRef>AS_0003{h}</audioStreamFormatIDRef></audioTrackFormat>",
              f'<audioTrackUID UID="{u}"><audioTrackFormatIDRef>AT_0003{h}_01</audioTrackFormatIDRef>'
              f"<audioPackFormatIDRef>AP_0003{h}</audioPackFormatIDRef></audioTrackUID>"]
    L.append("</audioFormatExtended></format></coreMetadata></ebuCoreMain>")
    return "\n".join(L).encode("utf-8")


def chna_chunk(n: int) -> bytes:
    """`chna` (ITU-R BS.2088): numTracks, numUIDs, then per track: trackIndex (1-based), audioTrackUID (12 bytes),
    audioTrackFormatID (14), audioPackFormatID (11), one pad byte (the layout of the EBU `ear` reader)."""
    body = struct.pack("<HH", n, n) + b"".join(
        struct.pack("<H12s14s11sx", i + 1, f"ATU_{i + 1:08X}".encode(), f"AT_0003{h}_01".encode(), f"AP_0003{h}".encode())
        for i, h in enumerate(_adm_ids(n)))
    return b"chna" + struct.pack("<I", len(body)) + body


def write_adm(path, y, sr: int, objects, bits: int = 24, title: str = "soundsynth", **kw) -> Path:
    """One track per object (the columns of `y`) and its ADM metadata: `core.write_wav` quantisation and dither, then
    the file rebuilt as RIFF/WAVE (BS.2088 keeps RIFF below 4 GiB): fmt (PCM) + chna + axml + data."""
    y = np.asarray(y, float)
    y = y[:, None] if y.ndim == 1 else y
    if y.shape[1] != len(objects):
        raise ValueError(f"ADM export: {y.shape[1]} tracks for {len(objects)} objects")
    path = write_wav(path, y, sr, bits=bits, **kw)
    raw = path.read_bytes()
    i = raw.find(b"data", 12)
    n = struct.unpack("<I", raw[i + 4:i + 8])[0]
    ch, ba = y.shape[1], y.shape[1] * bits // 8
    fmt = struct.pack("<HHIIHH", 1, ch, int(sr), int(sr) * ba, ba, bits)
    axml = adm_xml(objects, title)
    body = (b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + chna_chunk(ch)
            + b"axml" + struct.pack("<I", len(axml)) + axml + b"\0" * (len(axml) % 2)
            + b"data" + struct.pack("<I", n) + raw[i + 8:i + 8 + n] + b"\0" * (n % 2))
    if len(body) + 8 >= 1 << 32:
        raise ValueError("ADM export above 4 GiB needs a BW64 ds64 chunk: shorten the render")
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return path


def read_adm(path) -> dict:
    """{'sr', 'channels', 'bits', 'chna': [(track, uid, track_format, pack_format)], 'axml': bytes, 'data': (offset,
    size)} of a RIFF / BW64 WAVE file with ADM chunks."""
    raw = Path(path).read_bytes()
    if raw[:4] not in (b"RIFF", b"BW64", b"RF64") or raw[8:12] != b"WAVE":
        raise ValueError(f"{path}: not a RIFF / BW64 WAVE file")
    out, i = {}, 12
    while i + 8 <= len(raw):
        cid, size = raw[i:i + 4], struct.unpack("<I", raw[i + 4:i + 8])[0]
        d = raw[i + 8:i + 8 + size]
        if cid == b"fmt ":
            _, out["channels"], out["sr"], _, _, out["bits"] = struct.unpack("<HHIIHH", d[:16])
        elif cid == b"chna":
            nu = struct.unpack("<H", d[2:4])[0]
            out["chna"] = [(t, u.decode(), f.decode().rstrip("\0"), p.decode().rstrip("\0"))
                           for t, u, f, p in (struct.unpack("<H12s14s11sx", d[4 + 40 * k:44 + 40 * k]) for k in range(nu))]
        elif cid == b"axml":
            out["axml"] = d.rstrip(b"\0")
        elif cid == b"data":
            out["data"] = (i + 8, size)
        i += 8 + size + (size % 2)
    return out


# ============================================================================ measured HRTF (MIT KEMAR)
@lru_cache(maxsize=1)
def kemar_hrtf() -> dict:
    """The MIT KEMAR set (normal pinna, 710 directions, 44.1 kHz) shipped in soundsynth/data, in the `family_v.load_hrir`
    format: {'hrir' (M, N, 2), 'az' (+right), 'el', 'sr'}."""
    d = np.load(Path(__file__).parent / "data" / "hrtf_mit_kemar.npz")
    h = d["hrir"].astype(np.float64) * float(d["scale"])
    return dict(hrir=np.transpose(h, (0, 2, 1)), az=(-d["az"].astype(float) + 180.0) % 360.0 - 180.0,
                el=d["el"].astype(float), sr=int(d["sr"]))


def _hrtf(name):
    from .family_v import load_hrir
    name = str(name or "kemar")
    return None if name == "parametric" else kemar_hrtf() if name == "kemar" else load_hrir(name)


@effect("binaural_hrtf", "A mono source at a fixed direction heard through a measured HRTF (MIT KEMAR by default). Stereo.",
        az=(30.0, "azimuth, degrees (0 ahead, +90 right, 180 behind)"), el=(0.0, "elevation, degrees (-40..90 measured)"),
        hrtf=("kemar", "kemar | parametric | path of a .sofa (h5py) or stereo .wav HRIR"))
def binaural_hrtf(x, sr=DEFAULT_SR, az=30.0, el=0.0, hrtf="kemar"):
    from .family_v import binaural_path
    db = _hrtf(hrtf)
    if db is not None:                                     # copy: binaural_path caches unit vectors in the dict
        db = dict(db)
    return binaural_path(x, sr, float(az), float(el), 1.0, db)


# ============================================================================ spatial render
def _place(mono, layer, layout, sr, az=None, lfe_src=None):
    """One object at `az` (default: the layer's `azimuth`); the LFE send is taken from `lfe_src` (default `mono`)."""
    az = float(layer.get("azimuth", 0.0)) if az is None else float(az)
    el = float(layer.get("elevation", 0.0))
    if layout == "binaural":
        return binaural_hrtf(mono, sr, az, el, layer.get("hrtf", "kemar"))
    o = _ambix_order(layout)
    if o:
        return mono[:, None] * ambix_gains(az, el, o)[None, :]
    y = mono[:, None] * speaker_gains(az, layout, el)[None, :]
    lfe = float(layer.get("lfe", 0.0))
    if lfe > 0:
        src = mono if lfe_src is None else lfe_src
        y[:, LAYOUTS[layout][0].index("LFE")] += lfe * sosfilt(butter(4, LFE_HZ, fs=sr, output="sos"), src)
    return y


def _place_layer(y, layer, layout, sr):
    """A stereo layer (two different channels) becomes two objects at azimuth -+ width / 2 (left channel to the left),
    each at -3 dB; a mono layer, or `width` 0, is folded to one object."""
    y = np.asarray(y, float)
    w = float(layer.get("width", layer.get("spread", STEREO_WIDTH)))
    if y.ndim == 2 and y.shape[1] == 2 and w > 0 and not np.allclose(y[:, 0], y[:, 1]):
        az = float(layer.get("azimuth", 0.0))
        k = 1.0 / math.sqrt(2.0)
        left = _place(k * y[:, 0], layer, layout, sr, az - w / 2, lfe_src=to_mono(y))
        return left + _place(k * y[:, 1], {**layer, "lfe": 0.0}, layout, sr, az + w / 2)
    return _place(to_mono(y), layer, layout, sr)


def render_multichannel(spec: dict, sr: int | None = None) -> tuple[np.ndarray, int]:
    """Render a spec with `layout` (5.1, 7.1, 5.1.2, 5.1.4, 7.1.4, ambix1..3, binaural): each top-level layer is
    rendered by `spec` and placed by its `azimuth` / `elevation` / `lfe`; a stereo layer as two objects `width`
    degrees apart (default 60; 0 = folded to mono), a mono one as one object. Length (`duration`, `beats` + `bpm`, `tail`),
    trim, declick, `normalize` (peak dB over all channels, default -1) and `gain` as in `spec.render_spec`.
    A top-level `fx` chain is refused (the effects are mono/stereo): put effects on the layers."""
    y, sr, _ = _render(spec, sr)
    return y, sr


def _objects(y, layer):
    """[(signal, azimuth, elevation)] of one rendered layer, split as `_place_layer` places it."""
    y = np.asarray(y, float)
    az, el = float(layer.get("azimuth", 0.0)), float(layer.get("elevation", 0.0))
    w = float(layer.get("width", layer.get("spread", STEREO_WIDTH)))
    if y.ndim == 2 and y.shape[1] == 2 and w > 0 and not np.allclose(y[:, 0], y[:, 1]):
        k = 1.0 / math.sqrt(2.0)
        return [(k * y[:, 0], az - w / 2, el), (k * y[:, 1], az + w / 2, el)]
    return [(to_mono(y), az, el)]


def _render(spec: dict, sr=None):
    """(y, sr, objects): the placed signal; for layout "adm" one column per object and objects = [(name, azimuth,
    elevation)] (the layers' `lfe` sends are not exported: an ADM renderer derives its own), else objects = None."""
    sr = int(sr or spec.get("sr", DEFAULT_SR))
    layout = str(spec.get("layout", "5.1"))
    if layout not in LAYOUTS and layout not in ("binaural", "adm") and not _ambix_order(layout):
        raise SpecError(f"layout {layout!r}: stereo, binaural, adm, {', '.join(LAYOUTS)}, ambix1, ambix2 or ambix3")
    if spec.get("fx"):
        raise SpecError("a multichannel spec cannot take a top-level fx chain: put the effects on its layers")
    layers = spec.get("layers") or ([spec] if "type" in spec else [])
    if not layers:
        raise SpecError("spec needs a 'layers' list")
    bpm = spec.get("bpm")
    parts, objs = [], None
    if layout == "adm":
        objs = []
        for i, l in enumerate(layers):
            y, at = SP.render_layer(l, sr, bpm)
            ob = _objects(y, l)
            name = str(l.get("name") or l.get("inst") or l.get("type") or f"layer {i + 1}")
            for j, (x, az, el) in enumerate(ob):
                objs.append((f"{name} {'LR'[j]}" if len(ob) == 2 else name, az, el))
                parts.append((x, at, len(objs) - 1))
        y = np.zeros((max(int(round(at * sr)) + x.shape[0] for x, at, _ in parts), len(objs)))
        for x, at, c in parts:
            s = int(round(at * sr))
            y[s:s + x.shape[0], c] += x
    else:
        for l in layers:
            y, at = SP.render_layer(l, sr, bpm)
            parts.append((_place_layer(y, l, layout, sr), at))
        y = np.zeros((max(int(round(at * sr)) + p.shape[0] for p, at in parts), parts[0][0].shape[1]))
        for p, at in parts:
            s = int(round(at * sr))
            y[s:s + p.shape[0]] += p
    length = spec.get("duration")
    if spec.get("beats") and bpm:
        length = float(spec["beats"]) * 60.0 / float(bpm) + float(spec.get("tail", 0.0))
    if length:
        n = samples(float(length), sr)
        y = y[:n] if y.shape[0] > n else pad_to(y, n)
    if spec.get("trim", True) and not length:
        y = trim_tail(y, sr=sr)
    if spec.get("declick", True):
        y = declick(y, sr)
    lvl = spec.get("normalize", -1.0)
    if lvl is not None and lvl is not False:
        y = normalize(y, float(lvl))
    return np.clip(y * float(spec.get("gain", 1.0)), -1.0, 1.0), sr, objs


def render_to_file(spec: dict, out=None, out_dir=None, sr=None) -> Path:
    y, sr, objs = _render(spec, sr)
    path = Path(out or spec.get("out") or "out.wav")
    if out_dir and not path.is_absolute():
        path = Path(out_dir) / path
    bits = int(spec.get("bits", 16))
    kw = dict(dither=spec.get("dither", "auto"), seed=int(spec.get("dither_seed", 0)))
    if spec.get("layout") == "binaural":
        return write_wav(path, y, sr, bits=bits, **kw)
    if objs is not None:
        return write_adm(path, y, sr, objs, bits=bits, title=str(spec.get("title") or path.stem), **kw)
    return write_wav_ext(path, y, sr, bits=bits, mask=channel_mask(spec.get("layout")), **kw)


# ============================================================================ ornaments
ORNAMENTS = ("none", "trill", "mordent", "appoggiatura", "turn", "gliss", "cut", "roll", "gamaka", "bend", "grace")
TRILL_RATE = 12.0        # notes per second: a virtuoso ceiling (fast pianists' scales reach 11.7 to 16), not a relaxed trill
GRACE_C60 = 0.062        # s: a short grace note in a 2 s bar (tempo 60, 2/4)
GRACE_BETA = 0.018       # s of grace per s of bar: grace notes lengthen less than in proportion to the bar
GRACE_BAR = 2.0          # s: the reference bar of GRACE_C60
GRACE_MODES = ("steal_prev", "steal_main")


def grace_time(bar: float = GRACE_BAR) -> float:
    """Duration of a short grace note (s) in a bar of `bar` seconds: c60 + beta (bar - 2)."""
    return max(0.01, GRACE_C60 + GRACE_BETA * (float(bar) - GRACE_BAR))


GRACE = grace_time()     # s: grace, mordent and turn notes at the reference bar
CUT = 0.03               # s: Irish cut and tap
GAMAKA_HZ = 6.0          # oscillation rate of the gamaka
BEND_TIME = 0.12         # s: blues bend rise


def _neighbours(midi, scale_pcs, kpc):
    from .compose import _pitches
    pool = _pitches(kpc, scale_pcs, 0, 127)
    up = [p for p in pool if p > midi + 1e-6]
    dn = [p for p in pool if p < midi - 1e-6]
    return (up[0] if up else midi + 2, up[1] if len(up) > 1 else midi + 4, dn[-1] if dn else midi - 2, pool)


def _graces(notes, midi, d, g, mode, vel_main=0.9):
    """Grace notes [(midi, vel)] of `g` s each, then the main note: on the beat taking the main note's time
    (steal_main), or before the beat taking the previous note's (steal_prev, negative onsets)."""
    k = len(notes)
    if mode == "steal_prev":
        return [((i - k) * g, g, p, v, None) for i, (p, v) in enumerate(notes)] + [(0.0, d, midi, vel_main, None)]
    return [(i * g, g, p, v, None) for i, (p, v) in enumerate(notes)] + [(k * g, d - k * g, midi, vel_main, None)]


def ornament_events(orn: str, midi: float, d: float, up: float, up2: float, lo: float, pool=(), rate=TRILL_RATE,
                    span: int = 7, bend: float = 1.0, grace: float = GRACE, mode: str = ""):
    """One written note (MIDI `midi`, `d` seconds) -> [(t, dur, midi, vel scale, cents curve or None)].
    `up` / `lo` = scale neighbours, `up2` the note two steps up (the cut), `pool` the scale's pitches (glissando),
    `grace` the grace-note duration (s), `mode` where grace, mordent and turn take their time (steal_prev |
    steal_main; empty = steal_prev for a grace note, steal_main for the others)."""
    if orn in (None, "none", ""):
        return [(0.0, d, midi, 1.0, None)]
    mode = mode or ("steal_prev" if orn == "grace" else "steal_main")
    if mode not in GRACE_MODES:
        raise SpecError(f"grace_mode {mode!r}: one of {', '.join(GRACE_MODES)}")
    if orn == "trill":
        n = max(3, int(round(d * rate)) | 1)                     # odd: starts and ends on the written note
        return [(i * d / n, d / n, up if i % 2 else midi, 0.85 if i % 2 else 1.0, None) for i in range(n)]
    if orn == "grace":
        return _graces([(up, 0.8)], midi, d, min(grace, d / 3), mode, 1.0)
    if orn == "mordent":
        return _graces([(midi, 1.0), (lo, 0.8)], midi, d, min(grace, d / 4), mode)
    if orn == "appoggiatura":
        return [(0.0, d / 2, up, 1.0, None), (d / 2, d / 2, midi, 0.7, None)]
    if orn == "turn":
        g = grace if d >= 6 * grace else d / 4
        return _graces([(up, 1.0), (midi, 0.85), (lo, 0.85)], midi, d, g, mode)
    if orn == "gliss":
        run = [p for p in pool if p < midi - 1e-6][-int(span):] or [midi - 12]
        tg = min(0.3, d / 2)
        k = len(run)
        return [(i * tg / k, 2 * tg / k, p, 0.5, None) for i, p in enumerate(run)] + [(tg, d - tg, midi, 1.0, None)]
    if orn == "cut":
        c = min(CUT, d / 3)
        return [(0.0, c, up2, 0.6, None), (c, d - c, midi, 1.0, None)]
    if orn == "roll":
        s, c = d / 3, min(CUT, d / 9)
        return [(0.0, s, midi, 1.0, None), (s, c, up2, 0.6, None), (s + c, s - c, midi, 0.85, None),
                (2 * s, c, lo, 0.6, None), (2 * s + c, s - c, midi, 0.85, None)]
    if orn == "gamaka":
        depth, settle = (up - midi) * 100.0, 0.7 * d
        return [(0.0, d, midi, 1.0, lambda t: depth * 0.5 * (1 + np.cos(2 * np.pi * GAMAKA_HZ * t)) * np.clip(1 - t / settle, 0, 1))]
    if orn == "bend":
        depth = float(bend) * 100.0
        return [(0.0, d, midi, 1.0, lambda t: -depth * (1 - np.clip(t / BEND_TIME, 0, 1) ** 2 * (3 - 2 * np.clip(t / BEND_TIME, 0, 1))))]
    raise SpecError(f"ornament {orn!r}: one of {', '.join(ORNAMENTS)}")


def bend_pitch(y, sr, cents_fn):
    """Varispeed read of a rendered note so its pitch follows `cents_fn(t)` (cents vs the rendered pitch)."""
    y = np.asarray(y, float)
    t = np.arange(y.shape[0]) / sr
    pos = np.concatenate([[0.0], np.cumsum(2.0 ** (cents_fn(t) / 1200.0))[:-1]])
    pos = pos[pos <= y.shape[0] - 1]
    if y.ndim == 1:
        return np.interp(pos, np.arange(y.shape[0]), y)
    return np.stack([np.interp(pos, np.arange(y.shape[0]), y[:, c]) for c in range(y.shape[1])], axis=1)


def _orn_steps(layer):
    steps = layer.get("steps", layer.get("notes", "C5:0.5 D5:0.5"))
    dd = float(layer.get("step", 0.25))
    if not isinstance(steps, str):
        out = []
        for s in steps:
            if isinstance(s, str):
                out += _orn_steps({"steps": s, "step": dd})
            else:
                p = s.get("notes", s.get("note", "-"))
                out.append({"pitches": N.parse_pitch_list(p) if p not in ("-", None, []) else [], "dur": float(s.get("dur", dd)),
                            "vel": float(s.get("vel", 1.0)), "orn": s.get("orn")})
        return out
    out = []
    for tok in steps.split():
        if tok == "|":
            continue
        tok, _, orn = tok.partition("~")
        st = N.parse_sequence(tok, dd)[0]
        out.append({**st, "orn": orn or None})
    return out


@layer_type("ornament")
def ornament_layer(layer: dict, sr: int, q: float) -> np.ndarray:
    """A melody whose notes carry ornaments: ``{"type": "ornament", "inst": "flute", "orn": "trill",
    "steps": "G5:1 A5:1~mordent B5:2~gamaka"}``; ``~name`` after a step (or "orn" in a step dict) overrides the
    layer's `orn` for that note. Neighbour notes come from `key` / `scale` (C major by default; any compose scale or
    tuning). trill (alternation with the upper neighbour at `rate` notes/s, odd count), mordent (note, lower, note),
    appoggiatura (upper neighbour for half the value), turn (upper, note, lower, note), gliss (a harp run of `span`
    scale notes up to the note, each left ringing), cut (a 30 ms grace two steps up), roll (note, cut, note, tap, note
    in three equal parts), gamaka (pitch oscillating down from the upper neighbour at 6 Hz, settling on the note),
    bend (blues bend up from `bend` semitones below over 120 ms), grace (a short upper grace note). Grace, mordent and
    turn notes last `grace_time(bar)`: `bar` = bar length in the layer's time units (0 = the 2 s reference);
    `grace_mode` steal_prev (before the beat, shortening the previous note) | steal_main (on the beat, shortening the
    main note); empty = steal_prev for grace, steal_main for the others. Chords take only the time of the step."""
    from .compose import _key_pc, scale_offsets
    inst = layer.get("inst", "flute")
    params = dict(layer.get("params") or {})
    kpc = _key_pc(layer.get("key", "C"))
    pcs = scale_offsets(layer.get("scale", "major"), layer.get("tuning", "equal"), kpc)
    vel0 = float(layer.get("vel", 1.0))
    rate = float(np.clip(layer.get("rate", TRILL_RATE), 2.0, 30.0))
    span, bend = int(layer.get("span", 7)), float(layer.get("bend", 1.0))
    tr = float(layer.get("transpose", 0.0))
    bar = float(layer.get("bar", 0.0)) * q
    g = grace_time(bar) if bar > 0 else GRACE
    mode = str(layer.get("grace_mode", "") or "")
    notes, t = [], 0.0                   # [onset, [events], vel, freqs of a chord or None]
    for st in _orn_steps(layer):
        d = float(st["dur"]) * q
        orn = st.get("orn") or layer.get("orn", "none")
        v = vel0 * float(st.get("vel", 1.0))
        if len(st["pitches"]) == 1:
            midi = 69 + 12 * math.log2(st["pitches"][0] / 440.0) + tr
            up, up2, lo, pool = _neighbours(midi, pcs, kpc)
            ev = ornament_events(orn, midi, d, up, up2, lo, pool, rate, span, bend, g, mode)
            lead = -min(e[0] for e in ev)
            prev = notes[-1] if notes and notes[-1][3] is None and abs(notes[-1][0] + sum(notes[-1][1][-1][:2]) - t) < 1e-9 else None
            if lead > 1e-12 and (prev is None or lead > 0.5 * prev[1][-1][1]):
                ev, lead = ornament_events(orn, midi, d, up, up2, lo, pool, rate, span, bend, g, "steal_main"), 0.0
            if lead > 1e-12:                                     # the grace notes take the end of the previous note
                t0, dur = prev[1][-1][:2]
                prev[1][-1] = (t0, dur - lead) + tuple(prev[1][-1][2:])
            notes.append([t, ev, v, None])
        elif st["pitches"]:
            notes.append([t, [(0.0, d)], v, [f * 2 ** (tr / 12) for f in st["pitches"]]])
        t += d
    parts = []
    for t1, ev, v, chord in notes:
        if chord is not None:
            parts.append((I.render_chord(inst, chord, ev[0][1], sr, v, **params), t1))
            continue
        for t0, dur, p, vs, curve in ev:
            y = I.render_chord(inst, [N.midi_to_freq(p)], dur * (1.15 if curve else 1.0), sr, min(1.0, v * vs), **params)
            parts.append((bend_pitch(y, sr, curve) if curve else y, t1 + t0))
    return mix(parts, sr) if parts else silence(t or 0.1, sr)


# ============================================================================ real places (measured IRs)
# OpenAIR (Audio Lab, University of York), CC BY 4.0, attribution "www.openairlib.net". Not shipped: download
# https://webfiles.york.ac.uk/OPENAIR/IRs/<slug>/<slug>.zip and unzip into the IR folder (`ir_dir`, else the
# SOUNDSYNTH_IR_DIR environment variable, else ~/.soundsynth/ir), keeping <slug>/<format>/<file>.
PLACES = {
    "york_minster": ("york-minster", "stereo/minster1_000_ortf_48k.wav"),
    "st_albans_lady_chapel": ("lady-chapel-st-albans-cathedral", "b-format/stalbans_a_wxyz.wav"),
    "hamilton_mausoleum": ("hamilton-mausoleum", "stereo/hm2_000_ortf_48k.wav"),
    "elveden_marble_hall": ("elveden-hall-suffolk-england", "stereo/1a_marble_hall.wav"),
    "maes_howe": ("maes-howe", "stereo/mh3_000_ortf_48k.wav"),
    "newgrange": ("newgrange", "b-format/newgrange_s1r1.wav"),
    "creswell_crags": ("creswell-crags", "b-format/1_s_mainlevel_r_mainlevel.wav"),
    "gill_heads_mine": ("gill-heads-mine", "b-format/mine_site1_1way_bformat.wav"),
    "bottle_dungeon": ("falkland-palace-bottle-dungeon", "b-format/bottledungeon1_sf_edited.wav"),
    "trollers_gill": ("trollers-gill", "b-format/dales_site1_1way_bformat.wav"),
    "koli_forest": ("koli-national-park-winter", "b-format/koli_snow_site1_1way_bformat.wav"),
    "tyndall_bruce_monument": ("tyndall-bruce-monument", "stereo/tyndall_bruce_ortf.wav"),
    "terrys_typing_room": ("terrys-typing-room", "stereo/terrys_typing_ortf.wav"),
    "genesis_live_room": ("genesis-6-studio-live-room-drum-set", "b-format/snare_ir.wav"),
}


def place_ir_path(place: str, ir_dir: str = "") -> Path:
    if place not in PLACES:
        raise SpecError(f"place {place!r}: one of {sorted(PLACES)}")
    slug, rel = PLACES[place]
    root = Path(ir_dir or os.environ.get("SOUNDSYNTH_IR_DIR") or Path.home() / ".soundsynth" / "ir").expanduser()
    p = root / slug / rel
    if not p.is_file():
        raise FileNotFoundError(f"{p} not found: download https://webfiles.york.ac.uk/OPENAIR/IRs/{slug}/{slug}.zip "
                                f"(OpenAIR, CC BY 4.0, credit www.openairlib.net) and unzip it into {root}")
    return p


def read_ir(path, sr: int) -> np.ndarray:
    """An impulse response as (n, 2) at `sr`: stereo as is, mono doubled, B-format (W X Y Z, FuMa) decoded to two
    virtual cardioids at +-60 degrees."""
    from scipy.io import wavfile
    from .core import resample
    fs, h = wavfile.read(str(path))
    h = h.astype(np.float64) / (float(np.iinfo(h.dtype).max) if h.dtype.kind == "i" else 1.0)
    h = h[:, None] if h.ndim == 1 else h
    if h.shape[1] >= 4:
        w, x, yy = h[:, 0] * math.sqrt(2.0), h[:, 1], h[:, 2]
        c, s = math.cos(math.radians(60)), math.sin(math.radians(60))
        h = 0.5 * np.stack([w + c * x + s * yy, w + c * x - s * yy], axis=1)
    elif h.shape[1] == 1:
        h = np.repeat(h, 2, axis=1)
    h = resample(h[:, :2], int(fs), sr)
    return h / math.sqrt(max(float(np.sum(h ** 2)) / 2.0, 1e-20))


# Two OpenAIR IRs shipped in soundsynth/data/openair_irs.npz (CC BY 4.0, credits in THIRD_PARTY_NOTICES): 48 kHz,
# stereo, float16, trimmed at -60 dB. jack_lyons_hall: concert hall, conductor's position 3 m from the source,
# B-format decoded to two cardioids at +-90 degrees (L, R = (sqrt2 W +- Y) / 2); st_patricks_church: ORTF pair.
SHIPPED_PLACES = ("jack_lyons_hall", "st_patricks_church")
SHIPPED_IR_FILE = Path(__file__).with_name("data") / "openair_irs.npz"


@lru_cache(maxsize=8)
def shipped_ir(place: str, sr: int) -> np.ndarray:
    """A shipped place IR as (n, 2) float64 at `sr`, unit energy per channel like `read_ir`."""
    from .core import resample
    if place not in SHIPPED_PLACES:
        raise SpecError(f"shipped place {place!r}: one of {SHIPPED_PLACES}")
    with np.load(SHIPPED_IR_FILE) as z:
        h, fs = z[place].astype(np.float64), int(z["sr"])
    h = resample(h, fs, sr) if fs != sr else h
    return h / math.sqrt(max(float(np.sum(h ** 2)) / 2.0, 1e-20))


@effect("place_reverb", "Convolution with the measured impulse response of a real place (OpenAIR, CC BY 4.0: York Minster, "
        "a mausoleum, caves, a mine...). jack_lyons_hall (concert hall) and st_patricks_church ship with soundsynth; the other "
        "IR files are downloaded by the user; see multichannel.PLACES. Stereo.",
        place=("york_minster", "|".join((*PLACES, *SHIPPED_PLACES))), mix=(0.35, "wet amount 0..1"),
        ir_dir=("", "folder holding the unzipped OpenAIR sets (default: $SOUNDSYNTH_IR_DIR, else ~/.soundsynth/ir)"),
        ir=("", "or the path of any .wav IR (mono, stereo or B-format)"))
def place_reverb(x, sr=DEFAULT_SR, place="york_minster", mix=0.35, ir_dir="", ir=""):
    h = shipped_ir(place, int(sr)) if place in SHIPPED_PLACES and not ir else read_ir(ir or place_ir_path(place, ir_dir), sr)
    m = to_mono(np.asarray(x, float))
    wet = np.stack([fftconvolve(m, h[:, 0]), fftconvolve(m, h[:, 1])], axis=1)
    dry = np.asarray(x, float)
    dry = np.repeat(dry[:, None], 2, axis=1) if dry.ndim == 1 else dry[:, :2]
    k = float(np.clip(mix, 0.0, 1.0))
    return pad_to(dry, wet.shape[0]) * (1 - k) + wet * k
