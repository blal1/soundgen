"""`soundsynth manual` / `catalog` / `styles` / `list <filter>`: the skill relies on these instead of a hard-coded catalog."""
import json
import subprocess
import sys
from pathlib import Path

from soundsynth.docs import DATA, build_manual, manual, styles

ROOT = Path(__file__).resolve().parent.parent


def run(*args):
    r = subprocess.run([sys.executable, "-m", "soundsynth.cli", *args], capture_output=True, text=True, encoding="utf-8", cwd=ROOT)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_manual_in_sync_with_agents_md():
    want = build_manual((ROOT / "AGENTS.md").read_text(encoding="utf-8"))
    assert (DATA / "MANUAL.md").read_text(encoding="utf-8") == want, "run: python examples/sync_manual.py"


def test_manual_has_no_catalog_and_has_topics():
    core = manual()
    assert "Catalog overview" not in manual("all")
    assert "## JSON spec format" in core and "## More topics" in core and "## Speech" not in core
    for topic in ("music", "speech", "pinball", "vehicle", "loops", "presets"):
        assert manual(topic).startswith("## "), topic
    assert manual("loops").count("\n## ") == 0          # exact topic, not every title containing "loops"


def test_catalog_lists_every_registry_entry():
    from soundsynth import drums as D, fx as FX, instruments as I, sfx as S
    cat = json.loads(run("catalog", "--json"))
    inst = {n for names in next(v for k, v in cat.items() if k.startswith("instruments")).values() for n in names}
    assert inst == set(I.REGISTRY)
    assert set(cat["drums"]) == set(D.REGISTRY) and set(cat["sfx"]) == set(S.REGISTRY) and set(cat["fx"]) == set(FX.REGISTRY)
    assert set(cat["music"]["styles"]) == set(styles())


def test_list_filter_and_styles():
    out = json.loads(run("list", "sfx", "water", "--json"))
    assert "water_drip" in out and "laser" not in out
    spec = json.loads(run("styles", "lofi"))
    assert spec["bpm"] and spec["layers"]
    assert "manual" in run("--help")
