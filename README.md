# video-sense

**video-sense measures a video's rhythm, cuts, motion and music, so that an AI agent, or a human, can understand the video as a whole instead of frame by frame.**

**[How it works](docs/HOW-IT-WORKS.md)**, in one picture and plain words:

![How video-sense reads a video: a cache check, eight measuring lanes on one timeline, images and a report, then the AI recognises the rest itself](docs/how-it-works.svg)

![The 12-second demo clip at a glance: one frame every half second, and below it the time slice with hard cuts and a pulsing circle](docs/example-overview.png)

*A generated 12-second clip at a glance. Top: one frame every 0.5 s, a red edge marks the first frame after a cut. Bottom: the middle column of every frame side by side. The frame grid makes the circle look still; the time slice shows it pulsing twice a second, on the beat.*

Three lines from the report on that clip (parts of the report are still German):

```text
- Schnitte: 3, Rhythmus **mittel** (Szene im Mittel 3.0 s, kuerzeste 3.0 s, laengste 3.0 s)
- Musik: etwa 117.5 BPM, 100 % der Schnitte sitzen auf dem Beat. Wird zum Ende hin lauter.
- Bewegung und Lautstaerke: **kein klarer Zusammenhang** (Korrelation -0.65, z = -2.11 gegen verschobene Kurve)
```

In English: 3 cuts, medium pace; about 118 BPM, every cut on the beat, getting louder towards the end; no clear link between motion and loudness.

The program measures the facts and prepares images; the interpretation is left to the model (here: Claude). Code and output are being translated from German to English file by file.

## What you get

A timeline of a generated 12-second test clip: four scenes with hard cuts, the motion curve and the loudness with the detected beat. The agent reads this together with frame strips and the written report.

![Timeline of a generated test clip](docs/example-timeline.png)

Text hidden in noise: every single frame is only noise, the word exists only in which pixels flicker. The flicker map makes it readable.

![A single noise frame next to the flicker map showing the hidden word](docs/example-hidden-shape.png)

All example images are made from videos that `scripts/make_examples.py` generates itself; rebuild them with `.venv/bin/python scripts/make_examples.py` (Windows: `.venv\Scripts\python scripts\make_examples.py`).

## How it compares

There are good tools for letting an agent watch a video, and for many jobs one of them is the better choice. State of 27 Dec 2026, based on each project's README; stars as shown on GitHub.

| Project | Stars | What it does well | Pick it when |
|---|---|---|---|
| [bradautomates/claude-video](https://github.com/bradautomates/claude-video) | 24.5k | Frames at scene changes plus transcript, native captions first, frame budget levels, optional Gemini engine that takes picture and sound | you want to know what is shown and said, with little setup |
| [jordanrendric/claude-video-vision](https://github.com/jordanrendric/claude-video-vision) | 1.7k | MCP server: measures first with ffmpeg filters (cuts, silence, motion level, loudness), then fetches frames where needed; cloud or local audio backends | you want the agent to zoom in step by step |
| [oxbshw/watch-skill](https://github.com/oxbshw/watch-skill) | 714 | Indexes a source once for follow-up questions, OCR, MCP, CLI and REST | you will ask many questions about the same recordings |
| [guimatheus92/mcp-video-analyzer](https://github.com/guimatheus92/mcp-video-analyzer) | 159 | MCP and CLI, platform captions or Whisper, OCR, batch processing, caching | you process many videos or need on-screen text |
| **video-sense** | | Motion curve, tempo and cuts on the beat, music sections and drops, cuts and picture-sound hits compared with chance, on-screen text with proof pictures, hidden shapes in noise, whole-video overview and time slice | you care how a video moves and sounds: edits, reels, motion design |

Where video-sense is weaker today:

- **Long videos:** it is built for short ones. The picture is measured in sections, but sound and on-screen text still take much time and memory on long videos.
- **No MCP server**, and parts of the report are still in German.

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

**Agents without skill support:** `python scripts/run.py guide` prints the short instructions; [`AGENTS.md`](AGENTS.md) points to them.

**Setup (once, any of the routes)**

```
python scripts/setup.py          # Windows: py scripts\setup.py   (or scripts\setup.ps1; macOS/Linux: sh scripts/setup.sh)
python scripts/run.py <video file or link> --nur-anker
```

`setup.py` creates `.venv`, installs `requirements.txt` and checks for ffmpeg, yt-dlp and Ollama. `run.py` is the single command on every OS; extra modes: `run.py batch <folder> [options]` (analyse every video in a folder, then one overview of all), `run.py show <output folder> <time|from-to>` (look at one place again), `run.py hidden ...` (hidden shapes), `run.py real ...`, `run.py test`, `run.py clean` (output folders). Set `VIDEO_SENSE_OUT` to change the output folder.

**Then just ask.** Three prompts to try:

- "Watch this reel and tell me what makes it feel fast: <file or link>"
- "Do the cuts in edit.mp4 land on the beat? Which ones are off, and by how much?"
- "This clip looks like plain noise. Is anything hidden in it?"

Export cuts and beats of a finished analysis as a CSV table (columns `type`, `seconds`, `frame`):

```
python scripts/export.py <output folder> --format csv
```

Export the scene cut list as a CMX3600 EDL for Premiere Pro and DaVinci Resolve:

```
python scripts/export.py <output folder> --format edl
```

In DaVinci Resolve (tested with Studio 21.1.2 on Windows), set the project frame rate to match the source and import the source video into the Media Pool; its start timecode must match the EDL (00:00:00:00).
On the Edit page, choose **File → Import → Timeline…**, select `schnitte.edl`, disable **Automatically set project settings**, and match the EDL frame rate (non-drop-frame, including 29.97 fps).
Check that the imported timeline starts at 00:00:00:00 and that the cuts match the source; in the tested version, the zero-based EDL imported at zero even with Resolve’s default 01:00:00:00 start.

## What it measures

- **Cuts and rhythm:** scenes, cut intervals, a motion curve as the video's "pulse" (`anker.py`, `erleben.py`)
- **Sound:** tempo (BPM), cuts on the beat, audio measurements, transcript with word timestamps (faster-whisper), and optionally a rough listening description from a local model in Ollama (`klang.py`)
- **Music** (`musik.py`, on by default when the video has sound): song sections with times, loudest section, loudness course, key (always with its uncertainty), mood and vocal share, taken from the analysis core of [Hoerbild](https://github.com/clean09/hoerbild) (`hoerbild/`, MIT, no new dependencies, about 5 to 20 s extra per video). It is then compared with the picture: cuts and motion per section, how many cuts sit within about one beat of a section boundary versus what chance gives (cuts shifted around the video, as in `tonbild.py`), and whether the motion peak falls into the loudest section. It only states what it measured: without a gap to chance the report says "no clear link", with fewer than 6 cuts or 3 sections "not enough data". If the sound is mostly speech or noise (transcript covers half the video, no clear pulse), the music statements are marked unreliable and the comparison is skipped.
- **Images to look at:** timeline, frame strips per scene, frames around every cut, motion trails
- **Hidden shapes** (`bewegungsbild.py`): text or images that exist only in the motion or flicker of noise and cannot be seen in any single frame. Maps for motion direction, steadiness and flicker; a verdict based on a split-half test (do both halves of the video show the same thing?) and a visibility check (is the area invisible in a single frame?).
- **Motion timing** (`motion.py`, on by default): offset of every cut, motion peak and motion stop to the nearest beat, and frame cadence at full frame rate (held frames, animation on 2s/3s, flash frames, jumps in motion energy). The report shows the key lines, `motion.md` the full tables.
- **Platform subtitles:** for links, subtitles the platform offers (English, German, original language) are fetched in the same `yt-dlp` call as the video and listed with times under "Platform subtitles", next to Whisper's transcript
- **On-screen text** (`textbild.py`, needs the optional `requirements-ocr.txt`): titles, burned-in subtitles and typography with time, position, a guess whether it is an overlay or part of the scene, and a proof picture for each. Without RapidOCR the run prints a note and goes on.

## Usage

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python erleben.py <video file or link> --nur-anker
```

The output folder then contains `bericht.md` (report) and `zeitachse.png` (timeline). Local names retain Unicode letters. If a report folder belongs to another source path, a short path hash separates the new report. Use `--ausgabe` to choose a folder explicitly. TikTok and Instagram links are downloaded with `yt-dlp` (must be on the PATH); `ffmpeg` is required as well.

Use `--measure-only` (`--nur-anker`) to skip the video model, or `--question` (`--frage`) to ask it a question. Choose the output folder with `--out` (`--ausgabe`).

Options: `--no-speech` / `--ohne-sprache` (skip transcript), `--no-listening` / `--ohne-klang` (skip listening model), `--no-hidden` / `--ohne-verborgen` (skip hidden-shape search), `--no-motion` / `--ohne-motion` (skip beat timing and frame cadence, `motion.md`), `--no-music` / `--ohne-musik` (skip music analysis and the picture-sound comparison), `--no-text` / `--ohne-text` (do not read on-screen text), `--erlaube-lang` / `--allow-long` (analyse videos longer than 6 hours anyway), `--song "Title - Artist"`, `--fresh` / `--neu` (measure again instead of reusing the cache).

A second run on the same video (same file content or same link) with the same measuring options reuses the measurement in the output folder (`cache.json`) and only writes the report again; it prints `cache: reused <folder>`. Changed code in a measuring module also measures again. A run in which a part failed (speech, music, listening model, motion timing, on-screen text, hidden-shape search) is not cached, so the next run tries it again.

Hidden shapes on their own: `python bewegungsbild.py <video> <folder> [--ausschnitt x,y,w,h] [--von s] [--bis s] [--verlauf]`

**Look at one place again:** `python scripts/run.py show <output folder> 12:00-12:30` takes pictures from the original video and writes a contact sheet with time stamps (at most 1.2 megapixels) into `<output folder>/zeige/`, and prints what was measured in that range: cuts, camera, motion, sound, music, spoken words and on-screen text. A single time (`show <output folder> 1:23`) gives one large picture. Options: `--breite N` (width of a picture), `--bilder N`, `--video <file>` if the video was moved. `--text` reads the on-screen text of exactly that place again from the video (needs RapidOCR).

**Many videos:** `python scripts/run.py batch <folder>` ends with `uebersicht.md` (one row per video: length, cuts per minute, tempo, key, speech, on-screen text, mood and colours, what stands out) and `uebersicht.jpg` (one tile per video) in `<output base>/uebersicht-<folder name>-<id>/`, so an AI can compare them from two files.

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
```

These are just a few of them. CI runs the full suite on every pull request; the complete list is in [`.github/workflows/test.yml`](.github/workflows/test.yml). `test_stufen.py` is the one exception: it is slow, does not run on GitHub, and is meant to be run locally.

The noise tests generate their own videos. Measured scores (overlap of the found shape with the true shape, intersection over union): solid shapes 0.88 to 0.99; text reliable from about 60 px letter height, 0.66 to 0.81 at 30 px; lines thinner than 10 px around 0.6 when hidden by motion; flicker in alternating phase is lost when the recording has fewer frames per second than the flicker. No false alarms on 37 ordinary short videos.

## Limitations

- Developed on Windows. Needs Python 3.9+; CI runs 3.9 on Linux, 3.11 on macOS and 3.12 on Windows.
- The helper model (without `--nur-anker`) and the A-or-B embeddings additionally need OpenVINO or PyTorch and download models.
- The program cannot really listen: music is only known as tempo, loudness, sections and a rough category.
- Music analysis limits: section boundaries are accurate to about one beat, so a cut counts as "on a boundary" within one beat plus 0.1 s (0.25 to 0.75 s), and chance is computed with the same window. Key and chords are rough estimates and unreliable on clips under 30 s, over speech or over percussion. Mood is estimated from sound alone. Only the first 5 minutes of the sound are analysed. Switch it off with `--ohne-musik` (`--no-music`).

## Privacy: what it runs, downloads and sends

video-sense has no server, no account and no telemetry. Videos are measured on your computer, and the project never receives any data.

- **Runs:** its own Python scripts, `ffmpeg`/`ffprobe`, and `yt-dlp` for links. No hooks, nothing in the background.
- **Installs:** `setup.py` creates a virtual environment and installs `requirements.txt` from PyPI, once, when you or your agent start it.
- **Downloads:** the speech model (about 460 MB, from Hugging Face, on the first run with speech), and the models of the optional extras if you switch those on. If you give a link, `yt-dlp` fetches that video, its description and its subtitles from the platform. Only analyse videos you are allowed to download.
- **Sends:** nothing, with one optional exception: if Ollama is running with the listening model, up to 60 seconds of the sound go to `http://localhost:11434`, which is your own computer unless you set `OLLAMA_URL` to another one. `--no-listening` switches this off.
- **Stores:** reports, pictures and downloaded videos in the output folder on your computer until you delete them (`run.py clean`). For links this includes what the platform states about the video, such as its title, description and the name of its creator.
- **Your AI agent** reads the report and the pictures. What happens to them there is covered by the privacy policy of that agent, not by video-sense.

Questions or problems: [open an issue](https://github.com/clean09/video-sense/issues). Security: see [SECURITY.md](SECURITY.md).

## Contribute

First pull request? You are welcome here. The [good first issues](https://github.com/clean09/video-sense/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) are small and say exactly what is wrong and when it is done. Most of them need no GPU and no AI model. Leave a comment on the issue first, then follow [CONTRIBUTING.md](CONTRIBUTING.md).

Thanks to everyone who has made video-sense better:

<a href="https://github.com/clean09/video-sense/graphs/contributors"><img src="https://contrib.rocks/image?repo=clean09/video-sense" alt="Contributors"></a>

More projects with beginner tasks: [playlist-mixer-spotify](https://github.com/clean09/playlist-mixer-spotify) (JavaScript), [Hörbild](https://github.com/clean09/hoerbild) (Python, music) and [loopscope](https://github.com/clean09/loopscope) (JavaScript, visuals).

License: MIT
