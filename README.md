# video-sense

Tools that let a language model (here: Claude) understand a video **as a whole** instead of frame by frame: flow, motion, pacing, cut rhythm, sound and mood. The program measures the facts and prepares images; the interpretation is left to the model.

Code comments and the program's output are in German.

## What you get

A timeline of a generated 12-second test clip: four scenes with hard cuts, the motion curve and the loudness with the detected beat. The agent reads this together with frame strips and the written report.

![Timeline of a generated test clip](docs/example-timeline.png)

Text hidden in noise: every single frame is only noise, the word exists only in which pixels flicker. The flicker map makes it readable.

![A single noise frame next to the flicker map showing the hidden word](docs/example-hidden-shape.png)

All example images are made from videos that `scripts/make_examples.py` generates itself; rebuild them with `.venv/bin/python scripts/make_examples.py` (Windows: `.venv\Scripts\python scripts\make_examples.py`).

## Install as a skill

video-sense ships as an [Agent Skill](https://agentskills.io) (`skills/video-sense/SKILL.md`), so an AI coding agent can measure and describe videos for you. Prerequisites: Python 3.9+, `ffmpeg` (required), `yt-dlp` (only for links), optionally Ollama with `lfm3-omni`.

**Claude Code (plugin, recommended)**

```
/plugin marketplace add clean09/video-sense
/plugin install video-sense@video-sense
```

**Claude Code (manual)**: clone the whole repository (the skill uses the scripts next to it) and link or copy the skill folder:

```
git clone https://github.com/clean09/video-sense ~/video-sense
ln -s ~/video-sense/skills/video-sense ~/.claude/skills/video-sense      # personal skill (all projects)
# or: .claude/skills/video-sense inside a project; Windows: mklink /D or copy the folder
```

If you copy instead of link, keep the repository where it is and tell the agent its path; the skill finds the scripts at `<skill folder>/../..`.

**Other tools** that read the open SKILL.md format: clone the repository and link or copy `skills/video-sense` into the tool's skills folder. `~/.agents/skills/` is read by OpenAI Codex, GitHub Copilot and Cursor alike, so that is the simplest choice. Tool-specific folders, as documented on 22 Dec 2026:

| Tool | Project | Personal |
|---|---|---|
| OpenAI Codex ([docs](https://learn.chatgpt.com/docs/build-skills)) | `.agents/skills/` (from the working directory up to the repo root) | `~/.agents/skills/` |
| GitHub Copilot ([docs](https://docs.github.com/en/copilot/concepts/customizations/agent-skills)) | `.github/skills/`, `.claude/skills/` or `.agents/skills/` | `~/.copilot/skills/` or `~/.agents/skills/` |
| Cursor ([docs](https://cursor.com/docs/skills)) | `.agents/skills/` or `.cursor/skills/` | `~/.agents/skills/` or `~/.cursor/skills/` |

**Setup (once, any of the routes)**

```
python scripts/setup.py          # Windows: py scripts\setup.py   (or scripts\setup.ps1; macOS/Linux: sh scripts/setup.sh)
python scripts/run.py <video file or link> --nur-anker
```

`setup.py` creates `.venv`, installs `requirements.txt` and checks for ffmpeg, yt-dlp and Ollama. `run.py` is the single command on every OS; extra modes: `run.py bewegung ...` (hidden shapes), `run.py echt ...`, `run.py test`. Set `VIDEO_SENSE_OUT` to change the output folder.

## What it measures

- **Cuts and rhythm:** scenes, cut intervals, a motion curve as the video's "pulse" (`anker.py`, `erleben.py`)
- **Sound:** tempo (BPM), cuts on the beat, audio measurements, transcript with word timestamps (faster-whisper), and optionally a rough listening description from a local model in Ollama (`klang.py`)
- **Music** (`musik.py`, on by default when the video has sound): song sections with times, loudest section, loudness course, key (always with its uncertainty), mood and vocal share, taken from the analysis core of [Hoerbild](https://github.com/clean09/hoerbild) (`hoerbild/`, MIT, no new dependencies, about 5 to 20 s extra per video). It is then compared with the picture: cuts and motion per section, how many cuts sit within about one beat of a section boundary versus what chance gives (cuts shifted around the video, as in `tonbild.py`), and whether the motion peak falls into the loudest section. It only states what it measured: without a gap to chance the report says "no clear relation", with fewer than 6 cuts or 3 sections "too little data". If the sound is mostly speech or noise (transcript covers half the video, no clear pulse), the music statements are marked unreliable and the comparison is skipped.
- **Images to look at:** timeline, frame strips per scene, frames around every cut, motion trails
- **Hidden shapes** (`bewegungsbild.py`): text or images that exist only in the motion or flicker of noise and cannot be seen in any single frame. Maps for motion direction, steadiness and flicker; a verdict based on a split-half test (do both halves of the video show the same thing?) and a visibility check (is the area invisible in a single frame?).

## Usage

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python erleben.py <video file or link> --nur-anker
```

The output folder then contains `bericht.md` (report) and `zeitachse.png` (timeline). Local names retain Unicode letters. If a report folder belongs to another source path, a short path hash separates the new report. Use `--ausgabe` to choose a folder explicitly. TikTok and Instagram links are downloaded with `yt-dlp` (must be on the PATH); `ffmpeg` is required as well.

Use `--measure-only` (`--nur-anker`) to skip the video model, or `--question` (`--frage`) to ask it a question. Choose the output folder with `--out` (`--ausgabe`).

Options: `--no-speech` / `--ohne-sprache` (skip transcript), `--no-listening` / `--ohne-klang` (skip listening model), `--no-hidden` / `--ohne-verborgen` (skip hidden-shape search), `--no-music` / `--ohne-musik` (skip music analysis and the picture-sound comparison), `--erlaube-lang` / `--allow-long` (analyse videos longer than 15 minutes anyway), `--song "Title - Artist"`.

Hidden shapes on their own: `python bewegungsbild.py <video> <folder> [--ausschnitt x,y,w,h] [--von s] [--bis s] [--verlauf]`

**Web interface:** `.venv\Scripts\python ui/server.py [--port 8765] [--no-browser]` opens a local page at `http://127.0.0.1:8765`. Paste a TikTok, Instagram or YouTube link or drop a video file anywhere on the page, choose *Fast* (skips the hidden-shape search) or *Thorough*, and follow the progress; the timeline, the overview picture, the report and the frame strips appear when they are ready. *Copy for Claude* copies the path to `bericht.md`. Earlier runs are listed and can be deleted (through `aufraeumen.py`). Standard library only; the server listens on 127.0.0.1 only, uploads land in `<output>/_eingang/`.

## A or B

The `ab/` folder contains a small program that learns taste: two short clips play side by side and you pick the better one. Instructions in [`ab/README.md`](ab/README.md) (English) and [`ab/LIESMICH.md`](ab/LIESMICH.md) (German). Decisions, clips and source videos are not part of the repository.

## Tests

```
.venv\Scripts\python tests\test_anker.py
.venv\Scripts\python tests\test_musik.py
.venv\Scripts\python tests\test_bewegungsbild.py
.venv\Scripts\python tests\test_wechselbild.py
.venv\Scripts\python tests\test_wandern.py
.venv\Scripts\python tests\test_stufen.py
```

The noise tests generate their own videos. Measured scores (overlap of the found shape with the true shape, intersection over union): solid shapes 0.88 to 0.99; text reliable from about 60 px letter height, 0.66 to 0.81 at 30 px; lines thinner than 10 px around 0.6 when hidden by motion; flicker in alternating phase is lost when the recording has fewer frames per second than the flicker. No false alarms on 37 ordinary short videos.

## Limitations

- Developed on Windows. Needs Python 3.9+; CI runs 3.9 on Linux, 3.11 on macOS and 3.12 on Windows.
- The helper model (without `--nur-anker`) and the A-or-B embeddings additionally need OpenVINO or PyTorch and download models.
- The program cannot really listen: music is only known as tempo, loudness, sections and a rough category.
- Music analysis limits: section boundaries are accurate to about one beat, so a cut counts as "on a boundary" within one beat plus 0.1 s (0.25 to 0.75 s), and chance is computed with the same window. Key and chords are rough estimates and unreliable on clips under 30 s, over speech or over percussion. Mood is estimated from sound alone. Only the first 5 minutes of the sound are analysed. Switch it off with `--ohne-musik` (`--no-music`).

## Contribute

First pull request? You are welcome here. The [good first issues](https://github.com/clean09/video-sense/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) are small and say exactly what is wrong and when it is done. Most of them need no GPU and no AI model. Leave a comment on the issue first, then follow [CONTRIBUTING.md](CONTRIBUTING.md).

Thanks to everyone who has made video-sense better:

<a href="https://github.com/clean09/video-sense/graphs/contributors"><img src="https://contrib.rocks/image?repo=clean09/video-sense" alt="Contributors"></a>

More projects with beginner tasks: [playlist-mixer-spotify](https://github.com/clean09/playlist-mixer-spotify) (JavaScript), [Hörbild](https://github.com/clean09/hoerbild) (Python, music) and [loopscope](https://github.com/clean09/loopscope) (JavaScript, visuals).

License: MIT
