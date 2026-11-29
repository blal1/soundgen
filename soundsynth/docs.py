"""The manual printed by `soundsynth manual`, and the style cookbook printed by `soundsynth styles`.

`data/MANUAL.md` is generated from the repo's AGENTS.md by `build_manual` (run `python examples/sync_manual.py`
after editing AGENTS.md; a test fails while they differ). It drops the repo setup and the hand-written catalog
overview: the catalog comes from the tool itself (`soundsynth catalog`, `soundsynth list`), so it is never out of date.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"
DROP = ("Setup / invocation", "Catalog overview", "Extended catalog", "Changing soundsynth's code",
        "Keeping the documents up to date")
# always printed by `soundsynth manual`; the rest are topics (`soundsynth manual music`)
CORE = ("Two ways to talk to soundsynth", "Pitch notation", "Step notation", "JSON spec format", "Catalog",
        "Instruments: register, brightness, loudness", "Design recipes", "Typical agent workflow")

INTRO = """# soundsynth manual

`soundsynth` synthesizes game sounds (instruments, drums, sound effects, speech, effects chains) into `.wav` files from
JSON specs. It is deterministic and has no external audio dependencies. **This manual explains how to combine
things; the tool itself is the catalog**: `soundsynth catalog` for an overview, `soundsynth list <what> [filter]` for
descriptions, ranges and params, `soundsynth list --json` for everything. Unknown names and params are rejected with the
allowed list, so a wrong guess is cheap to fix.
"""

CATALOG = """## Catalog

Never guess names: ask the installed tool.

```
soundsynth catalog                     # instrument families, drums, sfx, effects: names only, always current
soundsynth list instruments [filter]   # each with family, register (`range`), description, params and defaults
soundsynth list drums|sfx|fx [filter]  # e.g. `soundsynth list sfx water`, `soundsynth list fx reverb`
soundsynth list speech|phonemes|words|waves|scales|chords
soundsynth list --json                 # the full catalog, machine-readable
soundsynth styles [name]               # worked music loops per style
```
"""


def _sections(text: str) -> list[tuple[str, str]]:
    parts = re.split(r"(?m)^## ", text)
    out = [("", parts[0])]
    for p in parts[1:]:
        title, _, _ = p.partition("\n")
        out.append((title.strip(), "## " + p))
    return out


def build_manual(agents_md: str) -> str:
    body = []
    for title, text in _sections(agents_md)[1:]:
        if title.startswith(DROP):
            if title.startswith("Catalog overview"):
                body.append(CATALOG)
            continue
        body.append(text.rstrip() + "\n")
    return INTRO + "\n" + "\n".join(body)


def manual(topic: str | None = None) -> str:
    text = (DATA / "MANUAL.md").read_text(encoding="utf-8")
    secs = _sections(text)
    if topic in ("all", "full"):
        return text
    if topic:
        hits = [t for title, t in secs[1:] if _slug(title) == topic.lower()]           # exact topic word first
        hits = hits or [t for title, t in secs[1:] if topic.lower() in title.lower()]
        if not hits:
            raise ValueError(f"no manual topic {topic!r}; topics: " + ", ".join(t for t, _ in secs[1:]))
        return "\n".join(hits)
    core = [t for title, t in secs[1:] if title.startswith(CORE)]
    extra = [title for title, _ in secs[1:] if not title.startswith(CORE)]
    more = "## More topics\n\n" + "\n".join(f"- `soundsynth manual {_slug(t)}`: {t}" for t in extra) + "\n\n`soundsynth manual all` prints everything.\n"
    return secs[0][1] + "\n" + "\n".join(core) + "\n" + more


def _slug(title: str) -> str:
    return re.sub(r"[^a-z]+", " ", title.lower()).split()[0]


def styles() -> dict:
    d = json.loads((DATA / "styles.json").read_text(encoding="utf-8"))
    return {Path(x["out"]).stem: x for x in d["sounds"]}
