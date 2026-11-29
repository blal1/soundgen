"""Vocal styles built on soundsynth.speech and soundsynth.choir.

* ``shouted_speech`` (sfx): speech at shouting effort - stadium announcer, drill sergeant, plain shout. The
  conversational voice is driven past "loud": F0 about an octave up, F1 up with the effort, a flatter source
  spectrum (less tilt, effort shelf), pressed phonation (small open quotient, low H1-H2), slower syllables and an
  exclamatory contour.
* ``opera_singer`` (instrument): a trained solo voice - coloratura / lyric soprano, mezzo, tenor, baritone, bass -
  singing a vowel or a syllable in Italian, French, German, Latin, English or Spanish (speech G2P per language),
  operatic vibrato, F1 tuned to F0 at high pitch, the singer's formant on the male voices.
"""
from __future__ import annotations

import math

import numpy as np

from . import choir as C
from . import speech as SP
from .core import DEFAULT_SR
from .instruments import instrument
from .sfx import sfx

# ----------------------------------------------------------------------------------------------
# Shouted speech
# ----------------------------------------------------------------------------------------------
# kind: f0 = F0 re the conversational voice, slow = syllable lengthening (1 / rate), tl = source tilt in dB down at
# 3 kHz, h1h2 = H1-H2 dB (low = pressed), emph = pitch-accent strength
SHOUTS = {
    "shout": dict(f0=2.0, slow=1.25, tl=0.5, h1h2=-1.0, emph=1.3),
    "announcer": dict(f0=1.8, slow=1.45, tl=0.5, h1h2=0.0, emph=1.7),
    "sergeant": dict(f0=1.7, slow=1.05, tl=0.3, h1h2=-2.5, emph=1.0),
}
SHOUT_EFFORT = 0.9      # speech's loudest effort row: its F0 rise is part of the factor above, its F1 / shelf apply


def shout_speech(text: str, sr: int = DEFAULT_SR, kind: str = "shout", voice: str = "male", lang: str = "en",
                 seed: int = 0, **params) -> np.ndarray:
    """``text`` shouted (see SHOUTS); extra keywords go to ``speech.render_speech``."""
    if kind not in SHOUTS:
        raise ValueError(f"kind must be one of {'|'.join(SHOUTS)}, got {kind!r}")
    k = SHOUTS[kind]
    v = SP.VOICES[str(voice).lower()]
    g = 0 if v["pitch"] >= SP.FEMALE_F0 else 1
    loud = SP.EFFORT_F0[g][2] / SP.EFFORT_F0[g][1]      # F0 ratio the effort row already applies
    params.setdefault("intonation", "exclaim")
    return SP.render_speech(text, sr, voice=voice, lang=lang, seed=seed, effort=SHOUT_EFFORT,
                            pitch=v["pitch"] * k["f0"] / loud, rate=1.0 / k["slow"], tilt_db=k["tl"],
                            h1h2=k["h1h2"], emphasis=k["emph"], **params)


@sfx("shouted_speech", "Shouted speech: stadium announcer, drill sergeant or a plain shout (F0 up an octave, flatter spectrum, pressed voice, slower syllables).",
     text=("everybody up", "what is shouted (any lang; *word* = emphasised)"),
     kind=("shout", " | ".join(SHOUTS)), voice=("male", "male|female|child"),
     lang=("en", "en|es|fr|de|it|pt|ja|zh|ar|ru"), seed=(0, "variation"))
def shouted_speech(sr=DEFAULT_SR, text="everybody up", kind="shout", voice="male", lang="en", seed=0):
    y = shout_speech(str(text), sr, str(kind), str(voice), str(lang), int(seed))
    return y * 0.9


# ----------------------------------------------------------------------------------------------
# Opera singers
# ----------------------------------------------------------------------------------------------
# kind: choir voice type, lowest MIDI note for kind="auto", vibrato (+- cents, Hz), singer's-formant amount,
# F1 margin above F0 (semitones) when F1 is tuned to the pitch
OPERA = {
    "bass": dict(voice="bass", lo=0, vib=85.0, rate=5.5, ring=1.15, f1=0.0),
    "baritone": dict(voice="baritone", lo=50, vib=80.0, rate=5.7, ring=1.15, f1=0.0),
    "tenor": dict(voice="tenor", lo=55, vib=75.0, rate=6.0, ring=1.15, f1=0.0),
    "mezzo": dict(voice="mezzo", lo=62, vib=80.0, rate=5.8, ring=0.7, f1=1.0),
    "lyric_soprano": dict(voice="soprano", lo=67, vib=75.0, rate=6.0, ring=0.6, f1=1.0),
    "coloratura": dict(voice="coloratura", lo=79, vib=65.0, rate=6.3, ring=0.5, f1=1.0),
}


def opera_kind(kind: str, midi: float) -> str:
    if kind == "auto":
        return [k for k, o in OPERA.items() if midi >= o["lo"]][-1]
    if kind not in OPERA:
        raise ValueError(f"kind must be auto|{'|'.join(OPERA)}, got {kind!r}")
    return kind


@instrument("opera_singer", "Opera soloist (coloratura / lyric soprano, mezzo, tenor, baritone, bass): operatic vibrato, F1 tuned to high notes, singer's formant; sings a syllable in it, fr, de, la, en, es.",
            family="voice", span=("E2", "F6"),
            kind=("auto", "auto (by pitch)|" + "|".join(OPERA)),
            vowel=("ah", "vowel or syllable (a, o, la, ciel, Lie, ...), read in `lang`; /T AA/ = raw phonemes"),
            lang=("it", "it|fr|de|la|en|es"),
            vibrato=(-1.0, "vibrato extent +- cents (-1 = the voice's own, 65..85)"),
            vib_rate=(-1.0, "vibrato rate Hz (-1 = the voice's own, 5.5..6.3)"),
            seed=(0, "which singer / take"))
def opera_singer(freq, dur, sr=DEFAULT_SR, vel=1.0, kind="auto", vowel="ah", lang="it", vibrato=-1.0, vib_rate=-1.0,
                 seed=0):
    o = OPERA[opera_kind(str(kind), 69.0 + 12.0 * math.log2(max(float(freq), 20.0) / 440.0))]
    return C._note(freq, dur, sr, vel, vowel=str(vowel), voice=o["voice"], singers=1, style="opera", lang=str(lang),
                   vibrato=o["vib"] if vibrato < 0 else float(vibrato),
                   vib_rate=o["rate"] if vib_rate < 0 else float(vib_rate),
                   ring=o["ring"], f1_margin=o["f1"], seed=int(seed))
