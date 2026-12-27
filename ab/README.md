# A or B – learn your taste

Two clips play side by side. You press left or right. From many decisions the computer learns what grabs you.

Run the commands from the project root. In the examples, `python` stands for `.venv/Scripts/python.exe` on Windows or `.venv/bin/python` on macOS and Linux.

## 1. Cutting clips

```
python ab/clips_schneiden.py <video | folder | link>
```

- Cuts 3-second clips from each video, preferably around hard cuts.
- Links are downloaded with yt-dlp to `ab/quellen/`.
- Calling it several times is fine: only new clips are added.
- Different videos with the same file name get their own clips. This is recognized by the file content (`inhalt` in `clips.json`): a newly exported file also counts as a new video. Clips from older runs without `inhalt` belong to the first video with that name processed afterwards.
- Options: `--pro-video <n>` (at most this many clips per video, default 6) and `--laenge <seconds>` (clip length from 2 to 4, default 3.0).
- Output: `ab/clips/` and `ab/clips.json`.

## 2. Computing vectors

```
python ab/einbetten.py
```

Computes a vector (motion and style) for each new clip with V-JEPA 2. On the processor this takes about half a minute per clip. The first time, the model is downloaded (1.3 GB, to `ab/modelle/`).

## 3. Playing

```
python ab/server.py
```

Then open in the browser: http://127.0.0.1:8765/ (it does not open by itself). Stop with Ctrl+C.

| Key | Meaning |
|---|---|
| Left arrow | left clip wins |
| Right arrow | right clip wins |
| Down arrow | both equal |
| Space | pause / resume (videos and timing) |
| M | sound on / off (remembered) |
| Backspace | undo last decision |
| Esc | back to start |

Everything also works by click or tap. A round has 30 pairs by default.

**Sentence vs sentence:** one clip plays, with two descriptions below it. You choose the one that fits better. This needs the file `ab/saetze.json`. An example is in `ab/saetze.beispiel.json`. Without the file, the mode shows a hint.

**New:**

- **Sound:** `python ab/ton_einfuegen.py` creates versions with original sound in `ab/clips_ton/` for clips from `ab/quellen/fremd/` (`ab/clips/` stays unchanged). The server automatically serves the sound version. In clip vs clip, A and B play in turn once each; hovering over a clip (or keyboard focus) starts it immediately. If the browser refuses sound, it plays muted and "Ton einschalten" appears.
- **Pause:** space bar or the button at the top. Paused time does not count in `antwortzeit_ms`.
- **Mixed:** recommended on the start screen. Clip and sentence rounds alternate randomly (never more than three of the same mode in a row). Already decided sentence pairs and already shown clip pairs do not come back. The run ends only when nothing new is left; at the top is the counter "n decided", and Esc leaves it at any time. The lines in `entscheidungen.jsonl` stay as before (`modus` is `clip` or `satz`), plus `"lauf": "gemischt"`.
- **Server:** `--port <number>` (default 8765) and `--entscheidungen <file>` (default `ab/entscheidungen.jsonl`), for example for testing.

Every decision is written immediately to `ab/entscheidungen.jsonl`. Undo deletes nothing; a line with `"zurueck": true` is added.

## 4. Learning taste

```
python ab/geschmack.py trainieren        # needs 40 or more decisions if possible
python ab/geschmack.py rangliste         # clips sorted by value
python ab/geschmack.py bewerten <clip-id or file.mp4>
python ab/geschmack.py naechste_paare 30 # which pairs make sense next
```

`trainieren` shows the hit rate on pairs the model has never seen. 50 % would be guessing. The higher it is, the better it knows you. The server picks new pairs where the model is still unsure.

All commands also accept `--entscheidungen <file>`, `--vektoren <file>` and `--modell-datei <file>` (for tests).

## Test

```
python ab/tests/test_geschmack.py
```

Uses only made-up decisions in a temp folder, not your real ones.
