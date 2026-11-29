import math
import struct

import numpy as np
import pytest

import soundsynth  # noqa: F401
from soundsynth import multichannel as MC
from soundsynth import spec as SP
from soundsynth.fx import REGISTRY as FXR

SPEC = {"layers": [{"type": "synth", "inst": "sine", "notes": "A4", "dur": 0.3, "azimuth": 30},
                   {"type": "drum", "kind": "kick", "azimuth": -110, "lfe": 0.5}]}


def _fmt(path):
    raw = path.read_bytes()
    assert raw[:4] == b"RIFF" and raw[8:12] == b"WAVE" and raw[12:16] == b"fmt "
    tag, ch, sr, _, ba, bits, cb, valid, mask = struct.unpack("<HHIIHHHHI", raw[20:44])
    return dict(tag=tag, ch=ch, sr=sr, ba=ba, bits=bits, cb=cb, mask=mask, guid=raw[44:60], size=struct.unpack("<I", raw[4:8])[0],
                total=len(raw))


@pytest.mark.parametrize("layout,ch,mask", [("5.1", 6, 0x3F), ("7.1", 8, 0x63F), ("ambix1", 4, 0), ("ambix3", 16, 0)])
def test_wav_header(tmp_path, layout, ch, mask):
    p = SP.render_to_file({**SPEC, "layout": layout}, tmp_path / "x.wav", sr=22050)
    h = _fmt(p)
    assert (h["tag"], h["ch"], h["mask"], h["cb"], h["bits"], h["sr"]) == (0xFFFE, ch, mask, 22, 16, 22050)
    assert h["guid"][:2] == b"\x01\x00" and h["size"] == h["total"] - 8
    from scipy.io import wavfile
    sr, y = wavfile.read(str(p))
    assert y.shape[1] == ch and np.abs(y).max() > 1000


def test_speaker_gains():
    g = MC.speaker_gains(30.0, "5.1")
    assert g[1] == pytest.approx(1.0) and np.count_nonzero(g) == 1          # on the FR speaker
    g = MC.speaker_gains(15.0, "5.1")                                      # between FC and FR, equal power
    assert g[2] == pytest.approx(g[1]) and np.linalg.norm(g) == pytest.approx(1.0) and g[3] == 0
    g = MC.speaker_gains(180.0, "5.1")                                     # behind: BL and BR
    assert g[4] == pytest.approx(g[5]) and g[[0, 1, 2]].max() == 0
    g = MC.speaker_gains(-90.0, "7.1")
    assert g[6] == pytest.approx(1.0)


def test_ambix_gains_known_directions():
    # ACN: W Y Z X; +right azimuth, so a source at the left (-90) has Y = +1
    assert np.allclose(MC.ambix_gains(0, 0, 1), [1, 0, 0, 1], atol=1e-12)
    assert np.allclose(MC.ambix_gains(-90, 0, 1), [1, 1, 0, 0], atol=1e-12)
    assert np.allclose(MC.ambix_gains(0, 90, 1), [1, 0, 1, 0], atol=1e-12)
    az, el = -40.0, 25.0                                                    # order 2 closed forms (SN3D)
    p, t = math.radians(-az), math.radians(el)
    want = [math.sqrt(3) / 2 * math.cos(t) ** 2 * math.sin(2 * p), math.sqrt(3) / 2 * math.sin(2 * t) * math.sin(p),
            (3 * math.sin(t) ** 2 - 1) / 2, math.sqrt(3) / 2 * math.sin(2 * t) * math.cos(p), math.sqrt(3) / 2 * math.cos(t) ** 2 * math.cos(2 * p)]
    assert np.allclose(MC.ambix_gains(az, el, 2)[4:9], want, atol=1e-12)
    g3 = MC.ambix_gains(az, el, 3)
    assert g3.size == 16 and g3[9] == pytest.approx(math.sqrt(5 / 8) * math.cos(t) ** 3 * math.sin(3 * p))
    # SN3D: each order's energy sums to 1 for any direction
    for n in range(4):
        assert np.sum(g3[n * n:(n + 1) ** 2] ** 2) == pytest.approx(1.0)


def test_ambisonic_render_direction():
    y, sr = MC.render_multichannel({"layout": "ambix1", "layers": [{"type": "synth", "inst": "sine", "notes": "A4", "dur": 0.2, "azimuth": 90}]}, 22050)
    w, yy, z, x = (np.sqrt(np.mean(y[:, i] ** 2)) for i in range(4))
    assert yy / w == pytest.approx(1.0, abs=1e-6) and x / w < 1e-6 and z / w < 1e-6     # sign: right = -Y
    assert np.dot(y[:, 0], y[:, 1]) < 0


def test_lfe_lowpassed():
    y, sr = MC.render_multichannel({**SPEC, "layout": "5.1"}, 44100)
    lfe = y[:, 3]
    s = np.abs(np.fft.rfft(lfe))
    f = np.fft.rfftfreq(lfe.size, 1 / sr)
    assert s[f > 1000].max() < 0.01 * s.max()


def test_stereo_unchanged():
    a, _ = SP.render_spec(dict(SPEC), 22050)
    b, _ = SP.render_spec({**SPEC, "layout": "stereo"}, 22050)
    assert a.shape == b.shape and np.array_equal(a, b)


def test_binaural_kemar():
    db = MC.kemar_hrtf()
    assert db["hrir"].shape[0] == 710 and db["hrir"].shape[2] == 2 and db["sr"] == 44100
    y = FXR["binaural_hrtf"]["fn"](np.r_[1.0, np.zeros(2000)], 44100, az=90.0, el=0.0)
    assert y.ndim == 2 and np.sum(y[:, 1] ** 2) > 4 * np.sum(y[:, 0] ** 2)               # right ear louder
    assert np.argmax(np.abs(y[:, 1])) < np.argmax(np.abs(y[:, 0]))                       # and earlier
    y, _ = MC.render_multichannel({"layout": "binaural", "layers": [{"type": "drum", "kind": "snare", "azimuth": -60}]}, 44100)
    assert y.shape[1] == 2 and np.sum(y[:, 0] ** 2) > np.sum(y[:, 1] ** 2)


def test_place_reverb_loader(tmp_path):
    with pytest.raises(FileNotFoundError, match="webfiles.york.ac.uk/OPENAIR/IRs/york-minster"):
        MC.place_ir_path("york_minster", str(tmp_path))
    slug, rel = MC.PLACES["newgrange"]
    p = tmp_path / slug / rel
    p.parent.mkdir(parents=True)
    rng = np.random.default_rng(0)
    h = (rng.standard_normal((4800, 4)) * np.exp(-np.arange(4800) / 800)[:, None] * 8000).astype(np.int16)   # fake B-format
    from scipy.io import wavfile
    wavfile.write(str(p), 48000, h)
    x = np.zeros(2205)
    x[0] = 1.0
    y = FXR["place_reverb"]["fn"](x, 22050, place="newgrange", mix=1.0, ir_dir=str(tmp_path))
    assert y.shape == (2205 + 2205 - 1, 2) and np.isfinite(y).all() and np.abs(y).max() > 0


def test_ornament_layer_renders():
    for orn in MC.ORNAMENTS:
        y = SP.render_layer({"type": "ornament", "inst": "flute", "orn": orn, "steps": "A4:0.6"}, 22050)[0]
        assert np.isfinite(y).all() and 0 < np.abs(y).max() < 1.5, orn
