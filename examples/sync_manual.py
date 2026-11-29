"""Regenerate soundsynth/data/MANUAL.md (printed by `soundsynth manual`) from AGENTS.md. Run after editing AGENTS.md.

    python examples/sync_manual.py
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from soundsynth.docs import DATA, build_manual  # noqa: E402

text = build_manual((ROOT / "AGENTS.md").read_text(encoding="utf-8"))
(DATA / "MANUAL.md").write_text(text, encoding="utf-8")
print(f"wrote {(DATA / 'MANUAL.md').relative_to(ROOT)} ({len(text)} chars)")
