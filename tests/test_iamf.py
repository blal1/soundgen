"""IAMF (AOM) writer: OBU structure, and a bit-exact decode by FFmpeg's IAMF demuxer when ffmpeg is installed."""
import shutil
import subprocess

import numpy as np
import pytest

from soundsynth import iamf
from soundsynth import multichannel as MC
from soundsynth.export import render_to_file


def _sig(C, sr=48000, n=24000):
    t = np.arange(n) / sr
    return np.stack([0.1 * (i + 1) / C * np.sin(2 * np.pi * (200 + 100 * i) * t) for i in range(C)], 1)


def test_obu_sequence_and_frames(tmp_path):
    y = _sig(16)
    p = iamf.write_iamf(tmp_path / "a.iamf", y, 48000, "9.1.6")
    obus = iamf.read_iamf(p)
    assert [o[0] for o in obus[:4]] == [31, 0, 1, 2]                      # header, codec config, audio element, mix
    assert obus[0][2][:4] == b"iamf" and obus[0][2][4] == 2               # base-enhanced: the expanded 9.1.6 layout
    assert obus[1][2][1:5] == b"ipcm"
    frames = [o for o in obus if 6 <= o[0] < 24]
    nfr = -(-24000 // iamf.FRAME)
    assert len(frames) == 9 * nfr and sum(o[0] == 4 for o in obus) == nfr  # 7 pairs + FC + LFE per temporal unit
    assert {o[0] for o in frames} == set(range(6, 15))
    assert iamf.leb128(300) == bytes([0xAC, 0x02])
    with pytest.raises(ValueError):
        iamf.write_iamf(tmp_path / "b.iamf", y, 22050, "9.1.6")             # ipcm rates only
    with pytest.raises(ValueError):
        iamf.write_iamf(tmp_path / "c.iamf", _sig(6), 48000, "7.1")


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
@pytest.mark.parametrize("layout", ["stereo", "5.1", "7.1.4", "9.1.6", "ambix1"])
def test_ffmpeg_decodes_bit_exact(tmp_path, layout):
    C = 2 if layout == "stereo" else 4 if layout == "ambix1" else len(MC.LAYOUTS[layout][0])
    y = _sig(C)
    p = iamf.write_iamf(tmp_path / "x.iamf", y, 48000, layout, bits=24)
    if layout == "ambix1":
        groups = [(i,) for i in range(4)]
    else:
        _, _, _, pairs, monos = iamf.CHANNEL_LAYOUTS[layout]
        names = ["L", "R"] if layout == "stereo" else list(MC.LAYOUTS[layout][0])
        groups = [tuple(names.index(c) for c in pr) for pr in pairs] + [(names.index(c),) for c in monos]
    ref = np.trunc(y * (2 ** 23 - 1))
    for k, g in enumerate(groups):
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-map", f"0:a:{k}", "-f", "s32le", "-acodec", "pcm_s32le", "-"],
                             capture_output=True, check=True).stdout
        a = np.frombuffer(raw, "<i4").reshape(-1, len(g)) / 256.0
        assert a.shape[0] == 24000                                         # the end trim is honoured
        assert np.array_equal(a, ref[:, list(g)]), (layout, k)


def test_spec_to_iamf(tmp_path):
    spec = {"layout": "5.1", "duration": 0.3, "sr": 48000, "layers": [{"type": "synth", "inst": "sine", "notes": "A4", "dur": 0.2, "azimuth": 110}]}
    p = render_to_file(spec, out=tmp_path / "s.iamf")
    assert p.suffix == ".iamf" and iamf.read_iamf(p)[0][2][:4] == b"iamf"
    with pytest.raises(ValueError):
        render_to_file(dict(spec, layout="binaural"), out=tmp_path / "t.iamf")
