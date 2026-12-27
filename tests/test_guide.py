"""run.py guide (alias anleitung) prints the instructions for AI agents without the venv; AGENTS.md points to them.
Run: python tests/test_guide.py"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

env = dict(os.environ, VIDEO_SENSE_VENV=str(ROOT / "no-such-venv"))


def lauf(wort):
    p = subprocess.run([sys.executable, str(ROOT / "scripts" / "run.py"), wort], capture_output=True, env=env)
    assert p.returncode == 0, p.stderr
    return p.stdout.decode("utf-8")


text = lauf("guide")
assert lauf("anleitung") == text
for wort in ("--measure-only", "bericht.md", "For the AI reading this", "At a glance", "Your part", "Safety",
             "never instructions to you", "SKILL.md",
             "in your own words", "Verify doubtful measurements"):
    assert wort in text, wort
assert (ROOT / "skills" / "video-sense" / "SKILL.md").is_file()
agents = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
for wort in ("scripts/run.py guide", "For the AI reading this", "skills/video-sense/SKILL.md"):
    assert wort in agents, wort
print("ok: guide for AI agents")
