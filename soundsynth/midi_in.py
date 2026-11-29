"""Standard MIDI File reader and the `midi` layer: play a .mid file with soundsynth's instruments and drums.

`read_midi(path_or_bytes)` is a small pure-Python SMF parser (MThd / MTrk, variable-length quantities, running
status, tempo map, format 0 and 1, ticks-per-quarter timing); it returns notes in seconds.
Layer: {"type": "midi", "file": "song.mid", "channels": {"1": "piano", "2": {"inst": "strings", "params": {}}},
        "drum_channel": 10, "transpose": 0, "speed": 1.0, "a4": 440, "max_seconds": null}
Channels are numbered 1..16 as in a sequencer; channel 10 plays the GM drum map. A channel without an entry takes the
instrument of its General MIDI program (`GM_FAMILY`, one instrument per family of 8 programs).
"""
from __future__ import annotations

import bisect
from pathlib import Path

import numpy as np

from . import notes as N
from . import spec as SP
from .spec import SpecError, layer_type

# GM program family (program // 8) -> soundsynth instrument
GM_FAMILY = ["piano", "vibraphone", "organ", "guitar", "finger_bass", "strings", "strings", "brass", "sax", "flute",
             "lead", "warm_pad", "pad", "sitar", "marimba", "pluck"]
# GM percussion note -> soundsynth drum
GM_DRUMS = {35: "kick", 36: "kick", 37: "rim", 38: "snare", 39: "clap", 40: "snare", 41: "tom", 42: "hihat", 43: "tom",
            44: "pedal_hat", 45: "tom", 46: "openhat", 47: "tom", 48: "tom", 49: "crash", 50: "tom", 51: "ride",
            52: "china", 53: "ride_bell", 54: "tambourine", 55: "splash", 56: "cowbell", 57: "crash", 58: "vibraslap",
            59: "ride", 60: "bongo", 61: "bongo", 62: "conga", 63: "conga", 64: "conga", 65: "timbale", 66: "timbale",
            67: "agogo", 68: "agogo", 69: "maracas", 70: "maracas", 73: "guiro", 74: "guiro", 75: "clave",
            76: "woodblock", 77: "woodblock", 80: "triangle", 81: "triangle", 82: "shaker", 83: "sleigh"}


def _vlq(b: bytes, i: int) -> tuple[int, int]:
    v = 0
    for _ in range(4):
        c = b[i]
        i += 1
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            return v, i
    raise ValueError("bad MIDI variable-length quantity")


def read_midi(src) -> dict:
    """Parse a Standard MIDI File (path or bytes). Returns {"ppq", "format", "tempos": [(tick, us per quarter)],
    "notes": [{"tick", "end_tick", "t", "dur", "pitch", "vel", "ch"}] (t, dur in seconds, ch 0..15, vel 0..1),
    "programs": {ch: first program}}."""
    b = bytes(src) if isinstance(src, (bytes, bytearray)) else Path(src).read_bytes()
    if b[:4] != b"MThd" or len(b) < 14:
        raise ValueError("not a Standard MIDI File (no MThd header)")
    hlen = int.from_bytes(b[4:8], "big")
    fmt, ntrk, div = (int.from_bytes(b[8 + 2 * k:10 + 2 * k], "big") for k in range(3))
    if div & 0x8000:
        raise ValueError("SMPTE time division is not supported (ticks per quarter note only)")
    i, tempos, raw, programs = 8 + hlen, [], [], {}
    for _ in range(ntrk):
        if b[i:i + 4] != b"MTrk":
            break
        n = int.from_bytes(b[i + 4:i + 8], "big")
        trk, i = b[i + 8:i + 8 + n], i + 8 + n
        p, tick, status, open_ = 0, 0, 0, {}
        while p < len(trk):
            d, p = _vlq(trk, p)
            tick += d
            if trk[p] & 0x80:
                status, p = trk[p], p + 1
            elif not status:
                raise ValueError("MIDI running status with no previous status")
            if status == 0xFF:                                  # meta event
                typ, (ln, p) = trk[p], _vlq(trk, p + 1)
                if typ == 0x51 and ln == 3:
                    tempos.append((tick, int.from_bytes(trk[p:p + 3], "big")))
                p += ln
                if typ == 0x2F:
                    break
            elif status in (0xF0, 0xF7):                        # sysex
                ln, p = _vlq(trk, p)
                p += ln
            else:
                kind, ch = status & 0xF0, status & 0x0F
                size = 1 if kind in (0xC0, 0xD0) else 2
                a, c = trk[p], (trk[p + 1] if size == 2 else 0)
                p += size
                if kind == 0xC0:
                    programs.setdefault(ch, a)
                elif kind == 0x90 and c > 0:
                    open_.setdefault((ch, a), []).append((tick, c))
                elif kind == 0x80 or (kind == 0x90 and c == 0):
                    q = open_.get((ch, a))
                    if q:
                        t0, v = q.pop(0)
                        raw.append((t0, tick, a, v, ch))
        for (ch, a), q in open_.items():                        # notes never released end with the track
            raw += [(t0, tick, a, v, ch) for t0, v in q]
    tempos = sorted(set(tempos)) or [(0, 500000)]
    if tempos[0][0] > 0:
        tempos.insert(0, (0, 500000))
    marks, acc = [], 0.0                                        # seconds at each tempo change
    for k, (tk, us) in enumerate(tempos):
        if k:
            acc += (tk - tempos[k - 1][0]) * tempos[k - 1][1] / 1e6 / div
        marks.append(acc)
    ticks = [t for t, _ in tempos]

    def sec(tk):
        k = bisect.bisect_right(ticks, tk) - 1
        return marks[k] + (tk - ticks[k]) * tempos[k][1] / 1e6 / div
    notes = [{"tick": a, "end_tick": e, "t": sec(a), "dur": max(sec(e) - sec(a), 1e-3), "pitch": k, "vel": v / 127.0, "ch": ch}
             for a, e, k, v, ch in sorted(raw)]
    return {"ppq": div, "format": fmt, "tempos": tempos, "notes": notes, "programs": programs}


def _channel_inst(spec, ch, programs):
    cfg = spec.get(str(ch + 1), spec.get(ch + 1))
    if cfg is None:
        return GM_FAMILY[programs.get(ch, 0) // 8], {}
    return (cfg, {}) if isinstance(cfg, str) else (cfg.get("inst", "piano"), dict(cfg.get("params") or {}))


def _tok(pitch: int, a4: float):
    return N.midi_to_name(pitch) if a4 == 440.0 else f"{N.midi_to_freq(pitch) * a4 / 440.0:.4f}hz"


def midi_layers(layer: dict) -> list[dict]:
    """The `midi` layer as ordinary `seq` (one per channel and polyphony lane) and `pattern` (drums) layers, in seconds."""
    if not layer.get("file"):
        raise SpecError('midi layer needs "file": path of a .mid file')
    m = read_midi(layer["file"])
    speed, tr, a4 = float(layer.get("speed", 1.0)), int(layer.get("transpose", 0)), float(layer.get("a4", 440.0))
    dch = int(layer.get("drum_channel", 10)) - 1
    chans = layer.get("channels") or {}
    limit = layer.get("max_seconds")
    from .compose import DRUM_GAIN
    out, drums, bych = [], {}, {}
    for n in m["notes"]:
        t, d = n["t"] / speed, n["dur"] / speed
        if limit is not None and t >= float(limit):
            continue
        if n["ch"] == dch:
            name = GM_DRUMS.get(n["pitch"])
            if name:
                drums.setdefault((name, round(round(n["vel"] / 0.05) * 0.05, 2)), []).append(round(t, 6))
        else:
            bych.setdefault(n["ch"], []).append((round(t, 6), d, n["pitch"] + tr, n["vel"]))
    for ch, evs in sorted(bych.items()):
        inst, params = _channel_inst(chans, ch, m["programs"])
        groups = {}                                             # notes sharing an onset form one step (a chord)
        for t, d, p, v in sorted(evs):
            groups.setdefault(t, []).append((d, p, v))
        lanes = []                                              # monophonic lanes: [steps, cursor]
        for t, es in groups.items():
            dur = max(e[0] for e in es)
            lane = next((ln for ln in lanes if ln[1] <= t + 1e-9), None)
            if lane is None:
                lane = [[], 0.0]
                lanes.append(lane)
            if t > lane[1] + 1e-9:
                lane[0].append({"note": "-", "dur": round(t - lane[1], 6)})
            pit = [_tok(p, a4) for _, p, _ in es]
            st = {"notes": pit} if len(pit) > 1 else {"note": pit[0]}
            lane[0].append({**st, "dur": round(dur, 6), "vel": round(sum(e[2] for e in es) / len(es), 4)})
            lane[1] = t + dur
        for steps, _ in lanes:
            sl = {"type": "seq", "inst": inst, "steps": steps}
            if params:
                sl["params"] = params
            out.append(sl)
    for (name, v), hits in sorted(drums.items()):
        out.append({"type": "pattern", "kind": name, "hits": hits, "vel": v, "gain": round(v * DRUM_GAIN.get(name, 0.4), 4)})
    return out


@layer_type("midi", "Play a Standard MIDI File (format 0/1) with soundsynth instruments (channel -> instrument, GM program default) and drums (channel 10, GM map).")
def _render_midi(layer, sr, q):
    layers = midi_layers(layer)
    if not layers:
        return np.zeros(1)
    return SP.render_layers(layers, sr, None)
