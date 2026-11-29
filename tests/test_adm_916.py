"""9.1.6 layout (BS.2051 system H subset, IAMF 2.0) and the open ADM / BW64 object export."""
import xml.etree.ElementTree as ET

import numpy as np

from soundsynth import multichannel as MC

NS = {"a": "urn:ebu:metadata-schema:ebuCore_2014"}


def test_916_layout_vbap():
    names, az, mask = MC.LAYOUTS["9.1.6"]
    assert len(names) == 16 and mask == 0 and len(MC.HEIGHTS["9.1.6"]) == 16
    for a, e, ch in ((-60.0, 0.0, "FLw"), (90.0, 0.0, "SR"), (-90.0, 30.0, "TSL"), (135.0, 30.0, "TBR")):
        g = MC.speaker_gains(a, "9.1.6", e)
        assert abs(np.linalg.norm(g) - 1) < 1e-9 and g[names.index("LFE")] == 0.0
        assert names[int(np.argmax(g))] == ch and g.max() > 0.99, (a, e, ch, g)


def test_adm_bw64_roundtrip(tmp_path):
    spec = {"layout": "adm", "duration": 0.4, "bits": 24, "title": "test", "sr": 48000, "dither": "none",
            "layers": [{"type": "synth", "inst": "sine", "notes": "A4", "dur": 0.3, "azimuth": 30.0, "elevation": 20.0, "name": "a"},
                       {"type": "drum", "kind": "snare", "azimuth": -110.0, "at": 0.1}]}
    path = MC.render_to_file(spec, out=tmp_path / "o.wav")
    d = MC.read_adm(path)
    assert d["channels"] == 2 and d["bits"] == 24 and d["sr"] == 48000
    off, size = d["data"]
    assert size == 2 * 3 * int(0.4 * 48000)
    assert [c[0] for c in d["chna"]] == [1, 2]
    assert d["chna"][0] == (1, "ATU_00000001", "AT_00031001_01", "AP_00031001")
    root = ET.fromstring(d["axml"])
    afe = root.find("a:coreMetadata/a:format/a:audioFormatExtended", NS)
    assert afe.get("version") == "ITU-R_BS.2076-2"
    ids = {e.get(k) for e in afe.iter() for k in e.attrib if k.endswith("ID") or k == "UID"}
    refs = {e.text for e in afe.iter() if e.tag.endswith("IDRef") or e.tag.endswith("UIDRef")}
    assert refs <= ids, refs - ids                                        # every reference resolves
    for _, uid, tf, pf in d["chna"]:
        assert {uid, tf, pf} <= ids
    cf = afe.findall("a:audioChannelFormat", NS)
    pos = [{p.get("coordinate"): float(p.text) for p in c.iter("{%s}position" % NS["a"])} for c in cf]
    assert pos[0] == {"azimuth": -30.0, "elevation": 20.0, "distance": 1.0}  # ADM azimuth is +left
    assert pos[1]["azimuth"] == 110.0
    assert [c.get("typeDefinition") for c in cf] == ["Objects", "Objects"]
    raw = path.read_bytes()[off:off + size]
    y = np.frombuffer(b"".join(raw[i:i + 3] + (b"\xff" if raw[i + 2] & 0x80 else b"\0") for i in range(0, len(raw), 3)), "<i4")
    y = y.reshape(-1, 2)
    assert np.all(y[: int(0.09 * 48000), 1] == 0) and np.any(y[: int(0.09 * 48000), 0] != 0)   # the noise starts at 0.1 s


def test_adm_stereo_layer_two_objects():
    y, sr, objs = MC._render({"layout": "adm", "duration": 0.2,
                              "layers": [{"type": "synth", "inst": "sine", "notes": "C4", "dur": 0.2, "pan": -0.5, "azimuth": 0.0, "width": 40}]})
    assert y.shape[1] in (1, 2) and len(objs) == y.shape[1]
    if y.shape[1] == 2:
        assert [o[1] for o in objs] == [-20.0, 20.0]
