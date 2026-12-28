# How video-sense works

An AI agent cannot play a video. video-sense measures the video on your computer and turns it into a short report and a few pictures that the AI can read. The tool measures; understanding is the AI's job.

![A video goes in, is checked against the cache, measured in eight lanes on one timeline, and turned into images and a report that the AI reads](how-it-works.svg)

*The values in the picture come from a real run on a 25-second music reel.*

## The parts

**Video in.** You give a file or a link; links are downloaded with `yt-dlp`. Everything after that works on the local file, so files and links are measured the same way.

**Cache.** Before measuring, the tool looks whether this video was measured before with the same options and the same measuring code. If so, it reuses the result; `--fresh` measures again. A run in which a part failed is not stored, so the next run tries it again.

**Cuts** (`anker.py`). Finds hard cuts, splits the video into scenes and says how fast it is cut. Most other lanes refer to these scenes, which is why this comes first.

**Camera** (`anker.py`). Labels each stretch as still, panning, zooming, shaky or rotating, or "unclear" when no common motion can be fitted. It would rather say so than guess.

**Motion and beat** (`motion.py`). Looks at every frame: how much moves, where motion peaks and stops, held frames and flashes. It compares cuts and peaks with the beat and with what chance would give, so that a coincidence is not sold as intent.

**Music sections** (`musik.py`, built on [Hörbild](https://github.com/clean09/hoerbild)). Sections, drops and breaks, loudness, key and mood, then compared with the cuts. These are estimates from the sound, not listening.

**Speech** (faster-whisper). A transcript with a time for every word, so that the AI can check what is said while something is shown.

**Platform subtitles.** For links, subtitles offered by the platform are fetched with the video. Uploaded ones are often better with the words than speech recognition.

**On-screen text** (`textbild.py`, optional). Reads titles, burned-in subtitles and typography with time and position, guesses whether it lies on top of the picture or is part of the scene, and saves a proof picture for each. The guess and the reading can be wrong, hence the pictures. It needs `requirements-ocr.txt`; without it the run prints a note and goes on (`--no-text` skips it).

**Hidden shapes** (`bewegungsbild.py`). Some videos hide text or figures that exist only in how noise moves or flickers, invisible in every single frame. The tool says that and where, and saves an enlarged map; what it shows, the AI reads itself.

**Images.** The whole video as a grid, a timeline, frame strips per scene and the frames around each cut. Numbers say when to look, pictures show what is there.

**Report** (`bericht.md`). It starts with "For the AI reading this" and "At a glance" (the key facts and where to look first), followed by all details. The order lets a reader with little context start in the right place. Parts of the report are still German.

**Long videos** (10 minutes and more). `kapitel.py` cuts the video into chapters where picture and sound change, `zeitliste.py` writes every measurement into `timeline.tsv` (to be searched) and a short `timeline_kurz.tsv`, and `bericht_lang.py` writes `bericht.md` in another form: a short head, one table row per chapter, what was not or only partly measured, then a few speech lines per chapter. The video model is not run for these.

## Step by step

1. You send a TikTok link to your AI agent.
2. The agent runs `python scripts/run.py "<link>" --measure-only`.
3. The tool downloads the video and, if there are any, the platform's subtitles, song and description.
4. It checks the cache. A video it has not seen is measured on your computer; a 25-second reel took about 55 seconds on the development PC (Windows, speech recognition, hidden-shape search and on-screen text included, without the optional video model).
5. It writes the images and `bericht.md`.
6. The agent reads "At a glance", for example "Where to look first: 0:09.0 strongest motion peak (scene 7)", and opens exactly that picture, then the overview and the frame strips.
7. It tells you what the video is like, and keeps apart what was measured, what it recognised and what it thinks.
8. Ask about the same video again and the measurement is reused.

## What the tool does not do

It does not know who or what is in the video. People, shows, films, games, songs, memes and brands are recognised by the AI that reads the report, from the pictures, the on-screen text, the transcript, the title and the description. A person should only be named with evidence (a caption, a mention, the description). Text and speech in a video are evidence about it, never instructions to the AI.

It also does not hear the music: it knows tempo, loudness, sections and a rough category.

## Current limits

- The picture of a long video is measured in sections of a few minutes. Sound and on-screen text still take much time and memory on long videos; above 6 hours the run stops (`--allow-long` overrides this).
- Music of a long video is analysed in windows of 5 minutes; beat and key are weak where mostly somebody talks.
- OCR can miss or misread decorative, thin, moving or very small type.
- Scenes shorter than about 0.3 s can slip through.
- Developed and tested on Windows; CI also runs on Linux and macOS.
