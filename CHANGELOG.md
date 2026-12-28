# Changelog

All notable changes to this project are documented here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). No release has been tagged yet; 0.1.0 is the version in the plugin manifest.

## [Unreleased]

### Added

- `scripts/export.py --format edl`: write the scene cut list as a CMX3600 EDL (`schnitte.edl`) for Premiere Pro and DaVinci Resolve.
- `run.py show <output folder> <time|from-to>` (`scripts/zeige.py`): pictures from the original video at a time or over a range, with the measured facts there; `--text` reads the on-screen text there again.
- `run.py batch` ends with one overview of all videos, `uebersicht.md` and `uebersicht.jpg` (`scripts/uebersicht.py`).
- Long videos end to end: the sound is measured over the whole length (speech with the language per part, music in windows) with sound classes per 10 s (speech, singing, music, silence); from 10 minutes on the report is a short head with a chapter table, an honest list of what was not measured and a few speech lines per chapter, plus `timeline.tsv`; over 10 minutes the video model is not run; an interrupted run is resumed.
- On-screen text is read about twice as fast on videos of any length, with the same result. Videos up to 35 minutes are read completely. Longer ones have a time budget (`textbild.py --budget`, 600 s; 0 = no limit; `--text-budget` in `erleben.py`): when it would run over, small print is read less often and samples are taken further apart, and the report says so.
- `run.py timeline <output folder>` (`zeitliste.py`): a searchable `timeline.tsv` of everything measured and a `timeline_kurz.tsv` outline of at most 300 lines, with chapters for videos from 10 minutes (`kapitel.py`).
- Long videos: the picture is measured in sections of a few minutes, in parallel and resumable after an interruption; the 15-minute limit is now a 6-hour safety limit.
- `sammelbild.jpg`: the whole video in one picture of at most 1.2 MP, listed first under "Look at" in "At a glance".
- Sparing use for AI readers: the console is short (`--verbose` shows progress), long tables moved to the end of the report, guides say to read only the head.
- Singing that the voice filter removes is transcribed in a second pass and marked "sung (lyrics, uncertain)".
- "Held tones" line in the music section: sustained notes reveal a quiet music bed under speech.
- README section on what video-sense runs, downloads, sends and stores, example prompts, a security policy and a plugin icon.
- "At a glance" on top of the report: the measured key facts, a hidden-shape hint and where to look first.
- "For the AI reading this": what the report is and what the reading model has to do itself; `run.py guide` and `AGENTS.md` for agents.
- A second run on the same video with the same options reuses the measurement (`cache.json`); `--fresh` measures again.
- Platform subtitles of links, listed with times.
- Motion timing (`motion.py`) in the normal run: cuts, motion peaks and stops against the beat, frame cadence.
- Camera motion fitted with a transform model on optical flow, with rotation, shake and "uncertain".
- On-screen text (`textbild.py`, optional `requirements-ocr.txt`): text over time with a guess of overlay or scene and proof pictures.
- A picture and a plain-language page on how video-sense works (`docs/HOW-IT-WORKS.md`).
- Music analysis with the Hoerbild core (sections, key, mood, vocal share) and a comparison of picture and sound against chance.
- Comparison of each musical turning point with the nearest cut (#63).
- Whole-video overview image (`gesamtbild.png`), time slice (`zeitscheibe.png`) and cleanup of output folders (#58).
- English names and help for the command line options (#85, leofratu) and an English explanation of the motion maps command (#87, leofratu).
- English guide for the A-or-B program (#88, saaranshgarg1).
- Example images made from generated videos; documented skill folders for Codex, Copilot and Cursor.
- Tests with known answers and pass thresholds: sound measurements (#32, sabizzy), report helpers (#51, sabizzy), A-or-B helpers (#54, saaranshgarg1), hidden shapes (#11, dantebo3010; #92, saaranshgarg1).

### Changed

- Videos longer than 15 minutes stop early instead of running out of memory (#90, saaranshgarg1).
- Comments in `tonbild.py` translated to English (#89, saaranshgarg1).
- README invites contributors (#79).
- CI runs more of the tests, on Linux, macOS and Windows (#38, #41, #44, #47, #52, #55; #91, saaranshgarg1).

### Fixed

- Motion timing was missing for long videos (overflow from about 1030 events, e.g. 30 minutes), and tracking the beat of a 2 hour video needed 6 GB of memory; it now needs about 2 GB, with the same results.
- The camera column of the scene table said "stand" for a video "At a glance" called 100 % moving; both now give the same result in the same words.
- `run.py hidden` no longer prints the raw number arrays.
- On-screen text: small print of videos larger than 960 px (such as a column of lyrics) is read in full-resolution tiles.
- `run.py` finds the `.venv` of the main checkout from a git worktree, and the error names `VIDEO_SENSE_VENV`.
- The full hidden-shape checks are spread over the video instead of taking the first three hits.
- Cut detection: jump cuts in front of the same background are found; light flashes, whip pans and fast zooms are no longer counted as cuts.
- Cuts and motion: hard cuts on a shared dark background are found (#10, limeefun); foreground motion no longer leaks into the camera zoom estimate (#12, GodBoii); videos without cuts are reported as calm with their actual cuts (#65, shi1720).
- Music and sound: no beat percentage without cuts (#39, Saikushal185); cuts and motion beyond the analysed sound are ignored (#40, Vuap12; #84, ReeceHarding); speech recognition failures are no longer reported as silence (#56, bferanmi806-sketch); `av` pinned for faster-whisper (#93, saaranshgarg1).
- Files and downloads: clear errors for unreadable videos and failed downloads (#31, sabizzy) and for missing FFmpeg tools (#29, GodBoii); Unicode names and paths (#45, bferanmi806-sketch; #82, Yheo-Nr1); videos with the same file name stay apart (#45, bferanmi806-sketch); `quelle.json` is only used for its own video (#81, ReeceHarding).
- Overview and images: timestamps rounded correctly (#27, ds0008; #78, jayantkjais); WebM files without a frame count work (#86, osirisnasbre).
- Command line input of the hidden-shape search is validated (#28, bferanmi806-sketch).
- Helper model: markdown bold field names and missing models are handled (#42, #43, sabizzy); negated hard cuts are understood (#50, Song-d-s); fields are only read at line starts (#64, shi1720).
- A-or-B program: works in Unix shells with repaired audio paths (#53, jeremyjpj0916), survives files that cannot be cut (#46, IamWasee) and failed downloads (#69, sabizzy), keeps same-named clips apart (#80, ReeceHarding), answers bad input with a JSON error (#57, Vuap12).
- Cleanup takes a folder's age from its newest file (#83, ReeceHarding).

## [0.1.0] - 2026-12-21

### Added

- Measuring a video as a whole: scenes, cuts, motion curve, beat, sound and transcript, written to `bericht.md` with images.
- Finding shapes hidden in the motion or flicker of noise.
- Optional local helper model and the A-or-B taste program.
- Agent Skill, plugin and marketplace manifests, cross-platform setup and run scripts.
- README in English, contributing guide, code of conduct, issue and pull request templates, CI tests.
