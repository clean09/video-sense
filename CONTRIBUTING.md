# Contributing to video-sense

Thanks for helping! Small, focused pull requests are the most welcome kind. You don't need to know anything about video processing to start.

Never made a pull request before? That's fine. Pick an issue labeled [`good first issue`](../../issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22), say "I'd like to do this" in a comment, and follow the steps below.

## Good ways to start

- **Translate output to English.** The reports and console messages are in German. Translating one script's messages is a self-contained task.
- **Translate comments and docstrings** in one file.
- **Add a test** for a measurement that is not covered yet (the noise tests in `tests/` show how to build a synthetic video with a known answer).
- **Fix a bug** you ran into. Please open an issue first if the fix is large.
- **Make it run on macOS or Linux.** It is developed on Windows; reports and fixes for other systems are very welcome.

## Set up

You need Python 3.9+ and `ffmpeg` on your PATH (`yt-dlp` only if you want to analyse links).

```bash
git clone https://github.com/<your-name>/video-sense.git   # your fork
cd video-sense
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

## Run the tests

The tests generate their own videos, so you need no test files. A few to start with:

```bash
python tests/test_anker.py
python tests/test_musik.py
python tests/test_bewegungsbild.py
python tests/test_wechselbild.py
python tests/test_wandern.py
```

That is only a small part of the suite. The full list that runs on every pull request is in [`.github/workflows/test.yml`](.github/workflows/test.yml), so check there instead of trusting a list in this file. The noise tests (`test_bewegungsbild.py`, `test_wechselbild.py`, `test_wandern.py`) check their scores against thresholds and fail when a score drops below them.

One exception: `test_stufen.py` is too slow for GitHub runners and does not run there. Please run it locally if you change `bewegungsbild.py`.

## Where things are

| File | What it does |
| --- | --- |
| `erleben.py` | Entry point: runs all steps and writes `bericht.md` |
| `anker.py` | Scenes, cuts, motion curve, beat, timeline image |
| `klang.py`, `tonbild.py` | Audio measurements and the optional listening model |
| `musik.py`, `hoerbild/` | Music analysis (sections, key, mood) and its comparison with cuts and motion; `hoerbild/` is the analysis core of [Hoerbild](https://github.com/clean09/hoerbild) |
| `bewegungsbild.py` | Finds shapes hidden in the motion or flicker of noise |
| `strom.py`, `saetze.py` | Optional helper model that describes scenes |
| `ab/` | The "A or B" taste-learning app |

## Rules for pull requests

- One topic per pull request. Keep unrelated cleanups for a separate one.
- Run the tests before you push.
- **Never commit videos, frames or audio from other people's content**, and no personal data (your decisions in `ab/`, screen recordings, `profil/`). The `.gitignore` already covers the usual folders.
- No API keys or tokens in code. Local endpoints (for example Ollama on `localhost`) are fine.
- German or English comments are both fine; new code may use English.

By contributing you agree that your contribution is licensed under the [MIT License](LICENSE).
