# Hidden shapes in noise (bewegungsbild.py)

Some videos show only noise, grain or a uniform pattern in every single frame, while a word or shape appears in the motion or flicker (points inside move differently from outside). The report runs a check automatically (section "Versteckte Formen", hint at the top in "At a glance"; skip with `--ohne-verborgen`).

## Which image to open

In `bewegungsbilder/szene_XX/` (six longest scenes):
1. `bewegungsbild.png`: mean motion direction per pixel as colour. Always look when the strip shows only noise. `bewegung_x.png` shows the same as grey values, often sharper.
2. Nothing visible: `stetigkeit.png` (shape moves steadily, outside flickers new noise) and `zeitfenster.png` (six short windows side by side; for shapes that travel or change).
3. Flicker instead of motion (pixels switch on and off, nothing travels): `wechselrate.png`, `wechseltakt.png`, `wechselzwei.png`.
4. The report's verdict "hidden shape likely" appears only if the map agrees in both halves of the video (reliability >= 0.9) and the area is not visible in a single frame. "possible hidden structure" marks a borderline case (reliable map, one single-frame check only just fails). Either way the first line of "At a glance" names the area and the seconds: open `versteckt_ausschnitt.png` there (left the map cut to the area and enlarged, right the same window of a normal frame) and read for yourself what it shows; the tool only says that and where something is. Otherwise the section says "No hidden shape found". The tool finds the noise area itself via graininess.

## Manual runs

```
python <ROOT>/scripts/run.py hidden <video> <outdir> [--ausschnitt x,y,w,h] [--von s] [--bis s]
python <ROOT>/scripts/run.py hidden <video> <outdir> --verlauf        # up to 16 short windows (0.2 s) side by side: top motion, bottom flicker; use when the shape itself moves, rotates or grows
python <ROOT>/scripts/run.py real <video> <outdir> <from> <to> [x,y,w,h] [--verlauf]   # tries all maps and picks one by split-half test (reliability >= 0.5)
```

## Measured performance (generated test videos)

Solid shapes 0.88-0.99 IoU for every motion pattern; thin lines ~0.67; moving shapes 0.89-0.96 (very fast, 200 px/s: 0.81-0.87); several and crossing shapes, compression up to crf 40, scaling, colour noise, background video and weak signal (down to 15 % matching points) 0.85-0.99. Limits: text reliable from ~60 px letter height (30 px: 0.66 motion, 0.81 flicker); lines under 10 px 0.58-0.62; alternating-phase flicker lost when the recording has fewer fps than the flicker (0.20); two false alarms without a shape (heavily compressed motion, moving background). On six real YouTube videos: four hidden images found, one dot-field experiment without a hidden shape, one stereogram (depth, not motion) not detectable. Not detectable: a shape whose inside and outside flicker identically. Untested on a real screen recording with flicker mode.
