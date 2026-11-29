"""P1 music additions: concert pitch a4, measured pelog / slendro and maqam cents, altered chords, MIDI import,
FLAC export, and the nine new styles.

Run:  uv run --with pytest --with soundfile pytest tests/test_music_p1.py -q
"""
import math
from pathlib import Path

import numpy as np
import pytest

import soundsynth  # noqa: F401  (registers every module)
from soundsynth import compose as C
from soundsynth import notes as N
from soundsynth import spec as SP
from soundsynth.midi_in import GM_DRUMS, midi_layers, read_midi

NEW = ["musette", "flamenco", "samba", "country", "boom_bap", "dubstep", "trance", "afrobeat", "military_march"]


def _freqs(layer):
    sp = C.to_spec(layer, 120)
    out = []
    for g in sp["layers"]:
        for l in g.get("layers", []):
            if l["type"] == "seq":
                for s in l["steps"]:
                    out += [N.to_freq(t) for t in (s.get("notes") or [s["note"]]) if t != "-"]
    return out


def test_a4_shifts_pitch_only_when_set():
    base = {"type": "compose", "role": "melody", "key": "A", "bars": 2, "seed": 3, "inst": "piano"}
    f0, f1, f2 = _freqs(base), _freqs(dict(base, a4=440)), _freqs(dict(base, a4=432))
    assert f0 == f1 and C.to_spec(base, 120) == C.to_spec(dict(base, a4=440), 120)     # default untouched
    assert len(f0) == len(f2) and all(abs(b / a - 432 / 440) < 1e-4 for a, b in zip(f0, f2))
    with pytest.raises(SP.SpecError):
        C.to_spec(dict(base, a4=40), 120)
    a = {"type": "arrangement", "style": "pop", "bars": 2, "seed": 1, "a4": 415}
    assert C.arrange(a, 100)["layers"][0]["a4"] == 415


def test_pelog_slendro_maqam_cents():
    off = C.scale_offsets("pelog", "pelog_gamelan")
    assert [round(o * 100) for o in off] == [0, 124, 256, 668, 788]
    off = C.scale_offsets("slendro", "slendro_5edo")
    assert [round(o * 100) for o in off] == [0, 240, 480, 720, 960]
    assert C.scale_offsets("pelog", "equal") == C.scale_offsets("pelog")
    assert [round(o * 100) for o in C.scale_offsets("maqam_rast")] == [0, 200, 350, 500, 700, 900, 1050]
    assert round(C.scale_offsets("maqam_sikah")[1] * 100) == 150
    assert abs(C.scale_offsets("rast_aeu")[1] * 100 - 9 * 22.64) < 1
    with pytest.raises(SP.SpecError):
        C.scale_offsets("major", "nope")
    ev = C.generate({"type": "compose", "role": "melody", "scale": "maqam_rast", "bars": 2, "seed": 1})
    assert any(abs(e["pitch"] - round(e["pitch"])) > 0.3 for e in ev)                  # quarter tones really played
    ev = C.generate({"type": "compose", "role": "melody", "scale": "pelog", "tuning": "pelog_solo", "bars": 2, "seed": 1})
    assert ev


def test_altered_chords():
    offs = C.scale_offsets("major")
    pc = lambda t: C.parse_progression(t, offs)[0]["pcs"]
    assert pc("V7b9") == [7, 11, 2, 5, 8] and pc("V7#9")[-1] == 10 and pc("V7#11")[-1] == 1
    assert pc("V13") == [7, 11, 2, 5, 9, 4] and pc("iiø") == [2, 5, 8, 0]
    assert pc("viidim7") == [11, 2, 5, 8] and pc("I6") == [0, 4, 7, 9] and pc("ivm6")[:3] == [5, 8, 0]
    assert pc("I6/9") == [0, 4, 7, 9, 2] and pc("V7sus4") == [7, 0, 2, 5]
    assert pc("bVII") == [10, 2, 5]
    ev =C.generate({"type": "compose", "role": "chords", "progression": "ii7 V7b9 I6/9", "bars": 3, "seed": 1})
    assert ev
    assert N.CHORDS["7b9"] == [0, 4, 7, 10, 13] and len(N.parse_pitch_list("C4:13")) == 6


def _midi_events():
    return [{"t": 0, "dur": 1, "pitch": 60, "vel": 0.8}, {"t": 1, "dur": 0.5, "pitch": 64, "vel": 0.5},
            {"t": 2, "dur": 2, "pitch": 67, "vel": 1.0}, {"t": 2, "dur": 2, "pitch": 72, "vel": 1.0}]


def test_midi_round_trip(tmp_path):
    p = tmp_path / "a.mid"
    C.write_midi(_midi_events(), p, bpm=90, ppq=480)
    m = read_midi(p)
    assert m["ppq"] == 480 and m["format"] == 0 and m["tempos"] == [(0, 666667)]
    got = sorted((round(n["t"] * 90 / 60, 3), round(n["dur"] * 90 / 60, 3), n["pitch"]) for n in m["notes"])
    want = sorted((e["t"], e["dur"], e["pitch"]) for e in _midi_events())
    assert got == want
    assert abs(m["notes"][0]["vel"] - 102 / 127) < 1e-9
    assert read_midi(p.read_bytes())["notes"] == m["notes"]


def test_midi_tempo_map_running_status_drums():
    # hand-built format 1: tempo 120 then 60 bpm at beat 1, running status note-ons, GM drum on channel 10
    trk1 = (b"\x00\x90\x3c\x64" + b"\x60\x3e\x64" + b"\x60\x80\x3c\x00" + b"\x00\x3e\x00"            # running status: 2nd on, then offs
            + b"\x00\x99\x24\x7f" + b"\x00\xff\x2f\x00")
    hdr = b"MThd" + (6).to_bytes(4, "big") + (1).to_bytes(2, "big") + (2).to_bytes(2, "big") + (96).to_bytes(2, "big")
    trk0 = b"\x00\xff\x51\x03\x07\xa1\x20" + b"\x60\xff\x51\x03\x0f\x42\x40" + b"\x00\xff\x2f\x00"       # ppq 96: beat 1 = tick 96
    data = hdr + b"MTrk" + len(trk0).to_bytes(4, "big") + trk0 + b"MTrk" + len(trk1).to_bytes(4, "big") + trk1
    m = read_midi(data)
    n = sorted(m["notes"], key=lambda x: (x["ch"], x["pitch"]))
    assert m["format"] == 1 and len(m["tempos"]) == 2
    mel = [x for x in n if x["ch"] == 0]
    assert [x["pitch"] for x in mel] == [60, 62] and abs(mel[0]["t"]) < 1e-9
    assert abs(mel[0]["dur"] - 1.5) < 1e-6 and abs(mel[1]["t"] - 0.5) < 1e-6        # beat 1 at 120 bpm, then 60 bpm
    assert abs(mel[1]["dur"] - 1.0) < 1e-6
    assert any(x["ch"] == 9 and x["pitch"] == 36 for x in n) and GM_DRUMS[36] == "kick"


def test_midi_layer_renders(tmp_path):
    p = tmp_path / "b.mid"
    C.write_midi(_midi_events(), p, bpm=120)
    lay = midi_layers({"type": "midi", "file": str(p), "channels": {"1": "marimba"}})
    assert all(l["type"] == "seq" and l["inst"] == "marimba" for l in lay)
    assert N.to_freq(lay[0]["steps"][0]["note"]) == pytest.approx(N.midi_to_freq(60))
    y, _ = SP.render_layer({"type": "midi", "file": str(p), "channels": {"1": "marimba"}, "transpose": 2}, 22050, None)
    assert np.all(np.isfinite(y)) and np.max(np.abs(y)) > 1e-3 and y.shape[0] >= 22050 * 1.9
    # drums on channel 10
    ev = [{"t": 0, "dur": 0.1, "pitch": 36, "vel": 1.0}, {"t": 1, "dur": 0.1, "pitch": 38, "vel": 1.0}]
    q = tmp_path / "d.mid"
    C.write_midi(ev, q, bpm=120, channel=9)
    kinds = sorted(l["kind"] for l in midi_layers({"file": str(q)}))
    assert kinds == ["kick", "snare"]
    y, _ = SP.render_layer({"type": "midi", "file": str(q)}, 22050, None)
    assert np.max(np.abs(y)) > 1e-3


def test_flac_export_round_trip(tmp_path):
    sf = pytest.importorskip("soundfile")
    from soundsynth import export as EX
    from soundsynth.core import read_wav
    sr = 22050
    y = 0.5 * np.sin(2 * np.pi * 440 * np.arange(sr) / sr)
    p = EX.write_audio(tmp_path / "t.flac", y, sr)
    back, sr2 = read_wav(p)
    assert sr2 == sr and back.shape == y.shape and np.max(np.abs(back - y)) < 2.0 / 32768
    assert sf.info(str(p)).format == "FLAC"
    p = EX.render_to_file({"layers": [{"type": "synth", "inst": "sine", "notes": "A4", "dur": 0.2}], "sr": sr, "out": "x.flac"}, out_dir=tmp_path)
    assert p.suffix == ".flac" and sf.info(str(p)).samplerate == sr
    w = EX.write_audio(tmp_path / "t.wav", y, sr)
    assert w.read_bytes()[:4] == b"RIFF"
    with pytest.raises(ValueError):
        EX.write_audio(tmp_path / "t.xyz", y, sr)


def test_flac_missing_soundfile_message(tmp_path, monkeypatch):
    import sys
    from soundsynth import export as EX
    monkeypatch.setitem(sys.modules, "soundfile", None)
    with pytest.raises(RuntimeError, match="soundfile"):
        EX.write_audio(tmp_path / "t.flac", np.zeros(10), 22050)


@pytest.mark.parametrize("name", NEW)
def test_new_styles_render(name):
    st = C.STYLES[name]
    a = C.arrange({"type": "arrangement", "style": name, "bars": 2, "seed": 2}, None)
    assert st.bpm[0] <= a["bpm"] <= st.bpm[1]
    y, _ = SP.render_layer({"type": "arrangement", "style": name, "bars": 2, "seed": 2, "tail": 0.2}, 22050, None)
    assert np.all(np.isfinite(y)) and 1e-3 < np.max(np.abs(y)) <= 1.0 + 1e-9
    lib = Path(__file__).resolve().parents[1] / "examples" / "library" / "styles.json"
    assert (lib.parent.parent.parent / "soundsynth" / "data" / "styles.json").read_bytes() == lib.read_bytes()


def test_new_styles_json_render():
    from soundsynth.docs import styles
    for name in NEW:
        sp = dict(styles()[name])
        sp["beats"] = 4
        y, sr = SP.render_spec(sp, 22050)
        assert np.all(np.isfinite(y)) and np.max(np.abs(y)) > 1e-3, name
