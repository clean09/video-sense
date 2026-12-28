"""Builds directory-plugin/: the version of the skill for Claude's plugin directory.

The directory only takes plugins without programs from community accounts, so this folder holds the skill text
and its references. The measuring tool itself is installed from this repository by the user.

python scripts/make_directory_plugin.py            write the folder
python scripts/make_directory_plugin.py --check    exit 1 if the folder does not match the skill
"""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKILL = ROOT / "skills" / "video-sense"
OUT = ROOT / "directory-plugin"
REFERENCES = ("hidden-shapes.md", "report-guide.md")
REPO = "https://github.com/clean09/video-sense"
SETUP_LINK = REPO + "#install-as-a-skill"

DESCRIPTION = ("Lets Claude understand a video as a whole. Guides Claude through the reports of the free video-sense "
               "tool (cuts, motion, beat, speech, on-screen text, hidden shapes), which you install separately.")

START = """## 1. Find the tool

This plugin contains the instructions only. The measuring is done by video-sense, a free open source program that the user installs separately. It runs on the user's computer, so this skill needs a place where you can run local commands, such as Claude Code.

Look for the folder that contains `scripts/run.py` of video-sense: first `~/video-sense`, then ask the user where it is. Call it `<ROOT>` below.

If it is not installed, say so in one or two sentences, give the user this link and stop: %s. Do not install anything yourself, and do not describe the video as if you had measured it.

""" % SETUP_LINK

README = """# video-sense

Claude cannot play a video. With video-sense it can still tell you how a video moves, sounds and feels: the tool measures the video on your computer, and this plugin teaches Claude how to read the result.

**This plugin holds the instructions only. You also need the video-sense tool**, a free open source program (MIT license). How to install it: [video-sense on GitHub](%s). Without the tool, Claude will tell you that it is missing and stop.

## What you can ask

- "Watch this reel and tell me what makes it feel fast."
- "Do the cuts in edit.mp4 land on the beat? Which ones are off, and by how much?"
- "This clip looks like plain noise. Is anything hidden in it?"

## What happens

1. Claude runs the installed tool on your video file or link.
2. The tool measures cuts, camera, motion, beat, music sections, speech and on-screen text, and saves a report with pictures.
3. Claude reads the report, looks at the pictures and describes the video. It keeps apart what was measured, what it recognised and what it interprets.

It needs a place where Claude can run local commands, such as Claude Code. It works best with short videos; above 15 minutes the tool stops unless you allow it.

## Privacy

The plugin collects nothing and has no server. The tool measures on your own computer. If you give it a link, it downloads that video from its platform and keeps it on your computer, together with its description and the name of its creator, until you delete it. Claude reads the report and the pictures as part of your conversation. The full list of what the tool runs, downloads and stores is in the [privacy section](https://github.com/clean09/video-sense#privacy-what-it-runs-downloads-and-sends).

Questions or problems: [open an issue](https://github.com/clean09/video-sense/issues).
""" % SETUP_LINK


def cut(text, start, end):
    """text without the part from start up to (not including) end; both must occur exactly once."""
    if text.count(start) != 1 or text.count(end) != 1:
        sys.exit("make_directory_plugin.py no longer fits SKILL.md: %r or %r" % (start, end))
    return text[:text.index(start)] + text[text.index(end):]


def swap(text, old, new):
    if text.count(old) != 1:
        sys.exit("make_directory_plugin.py no longer fits SKILL.md: %r" % old)
    return text.replace(old, new)


def files():
    """{path below directory-plugin: text} for every text file of the plugin."""
    skill = (SKILL / "SKILL.md").read_text(encoding="utf-8")
    skill = cut(skill, "All scripts live in the repository root", "## 1. Setup check (once)")
    skill = cut(skill, "## 1. Setup check (once)", "## 2. Measure")
    skill = swap(skill, "## 2. Measure", START + "## 2. Measure")
    skill = swap(skill, "compatibility: Needs", "compatibility: Needs the separately installed video-sense tool,")
    skill = swap(skill, ", `references/optional-extras.md` (helper model, taste trainer, scrolling reels, tests)", "")
    manifest = json.loads((ROOT / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
    manifest["description"] = DESCRIPTION
    manifest.update(displayName="video-sense", documentationUrl=REPO + "/blob/main/docs/HOW-IT-WORKS.md",
                    privacyPolicyUrl=REPO + "#privacy-what-it-runs-downloads-and-sends", supportUrl=REPO + "/issues")
    result = {".claude-plugin/plugin.json": json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
              "README.md": README, "LICENSE": (ROOT / "LICENSE").read_text(encoding="utf-8"),
              "skills/video-sense/SKILL.md": skill}
    for name in REFERENCES:
        text = (SKILL / "references" / name).read_text(encoding="utf-8")
        result["skills/video-sense/references/" + name] = text.replace(" (or `$VIDEO_SENSE_OUT`)", "")
    return result


def main():
    wanted = files()
    if "--check" in sys.argv[1:]:
        old = [p for p, text in wanted.items()
               if not (OUT / p).is_file() or (OUT / p).read_text(encoding="utf-8") != text]
        if old:
            sys.exit("directory-plugin/ is out of date (%s). Run: python scripts/make_directory_plugin.py" % ", ".join(old))
        print("ok: directory-plugin/ matches the skill")
        return
    for path, text in wanted.items():
        target = OUT / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(text.encode("utf-8"))
    shutil.copyfile(ROOT / ".claude-plugin" / "icon.png", OUT / ".claude-plugin" / "icon.png")
    print("written: %s" % OUT)


if __name__ == "__main__":
    main()
