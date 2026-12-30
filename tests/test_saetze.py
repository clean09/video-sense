from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import saetze


def run_uebernehmen(tmp_dir: Path, lines: list[str] | None):
    projekt = tmp_dir / "proj"
    ab = projekt / "ab"
    ab.mkdir(parents=True, exist_ok=True)
    if lines is not None:
        (ab / "entscheidungen.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    old_projekt, old_ab = saetze.PROJEKT, saetze.AB
    try:
        saetze.PROJEKT = projekt
        saetze.AB = ab
        saetze.uebernehmen()
    finally:
        saetze.PROJEKT = old_projekt
        saetze.AB = old_ab

    return json.loads((projekt / "profil" / "beispiele.json").read_text(encoding="utf-8"))


def test_all():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)

        # 1. Choice a and choice b give the matching sentence
        out = run_uebernehmen(tmp / "c1", [
            json.dumps({"modus": "satz", "wahl": "a", "text_a": "Calm drift", "text_b": "Sharp snap"}),
            json.dumps({"modus": "satz", "wahl": "b", "text_a": "Slow tide", "text_b": "Sudden spark"}),
        ])
        assert out == ["Calm drift", "Sudden spark"], out

        # 2. "zurueck": true takes back the last choice
        out = run_uebernehmen(tmp / "c2", [
            json.dumps({"modus": "satz", "wahl": "a", "text_a": "First", "text_b": "Alt 1"}),
            json.dumps({"modus": "satz", "wahl": "b", "text_a": "Alt 2", "text_b": "Second"}),
            json.dumps({"modus": "satz", "zurueck": True}),
        ])
        assert out == ["First"], out

        # 3. Other modus and invalid JSON lines are skipped
        out = run_uebernehmen(tmp / "c3", [
            "not valid json {{{",
            json.dumps({"modus": "farbe", "wahl": "a", "text_a": "Ignored", "text_b": "Also ignored"}),
            json.dumps({"modus": "satz", "wahl": "a", "text_a": "Kept", "text_b": "Other"}),
        ])
        assert out == ["Kept"], out

        # 4. Same sentence chosen twice appears once
        out = run_uebernehmen(tmp / "c4", [
            json.dumps({"modus": "satz", "wahl": "a", "text_a": "Repeat me", "text_b": "X"}),
            json.dumps({"modus": "satz", "wahl": "b", "text_a": "Y", "text_b": "Repeat me"}),
        ])
        assert out == ["Repeat me"], out

        # 5. Missing entscheidungen.jsonl gives an empty list
        out = run_uebernehmen(tmp / "c5", None)
        assert out == [], out

    print("ALL 5 CASES PASSED")


if __name__ == "__main__":
    test_all()