"""zeitliste.py: the searchable timeline and its outline, also through "run.py timeline"."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import run  # noqa: E402
import zeitliste  # noqa: E402


def anker(duration=1200):
    """A cut every 2 s, speech every 30 s, silence from 100 s to 115 s."""
    level = [0.5] * (duration * 10)
    level[1000:1150] = [0.0] * 150
    cuts = [float(t) for t in range(2, duration, 2)]
    speech = [{"start": float(t), "ende": t + 4.0, "text": "these are the words said at %d" % t}
              for t in range(10, duration - 10, 30)]
    return {"video": {"dauer": float(duration)}, "schnitte": cuts, "szenen": [], "pro_szene": [],
            "bewegung": {"hz": 10, "energie": [0.3] * (duration * 10), "kamera": [
                {"start": 20.0, "ende": 23.0, "art": "schwenk", "richtung": "links"},
                {"start": 40.0, "ende": 45.0, "art": "stand", "richtung": None}]},
            "ton": {"beats": [k * 0.5 for k in range(duration * 2)], "lautstaerke": {"hz": 10, "wert": level},
                    "sprache": speech, "sprache_sprache": "en", "woerter": [],
                    "musik": {"dauer_s": 300.0, "tempo_bpm": 120.0, "tonart": {"name": "A minor"},
                              "abschnitte": [{"start": 0.0, "ende": 300.0, "label": "A", "rolle": "Intro"}],
                              "ereignisse": [{"zeit_s": 100.0, "typ": "Stille", "beschreibung": "pause"}]}}}


def text_event(start, end, text, confidence=1.0):
    return {"start": start, "end": end, "text": text, "confidence": confidence}


def rows(path):
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.split("\t") for line in lines if not line.startswith("#")]


class Timeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.folder = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)

    def save(self, name, data):
        (self.folder / name).write_text(json.dumps(data), encoding="utf-8")

    def test_everything_measured_is_in_the_list(self):
        data = anker()
        self.save("anker.json", data)
        self.save("motion.json", {"cadence": {"stills": [{"start_s": 50.0, "duration_s": 3.0}],
                                              "flashes": [{"time_s": 60.0, "frames": 1, "kind": "white"}]}})
        self.save("text.json", {"events": [text_event(5, 9, "HELLO WORLD"), text_event(12, 20, "Hello world"),
                                           text_event(30, 30.4, "blink"), text_event(31, 40, "unsure", 0.5)]})
        self.save("cache.json", {"hidden_info": [{"stage": "likely", "scene": 3, "from_s": 70.0, "to_s": 75.0,
                                                  "area": [1, 2, 3, 4], "image": None}]})
        zeitliste.write(self.folder)
        lines = rows(self.folder / "timeline.tsv")
        self.assertTrue(all(len(line) == 5 and len(line[3]) <= 300 for line in lines))
        self.assertEqual([float(x[1]) for x in lines], sorted(float(x[1]) for x in lines))
        kinds = {x[2] for x in lines}
        self.assertTrue({"KAPITEL", "MINUTE", "SCHNITT", "SPRACHE", "LEISE", "TAKT", "MUSIK", "KAMERA", "STILL",
                         "BLITZ", "TEXT", "FORM"} <= kinds, kinds)
        self.assertEqual([float(x[1]) for x in lines if x[2] == "SCHNITT"], data["schnitte"])
        self.assertEqual(sum(x[2] == "SPRACHE" for x in lines), len(data["ton"]["sprache"]))
        self.assertIn("silent until 115.0 (15.0 s)", [x[3] for x in lines if x[2] == "LEISE"])
        self.assertEqual([x[3] for x in lines if x[2] == "TEXT"], ['"HELLO WORLD" until 20.0'])
        self.assertIn("likely until 75.0", next(x[3] for x in lines if x[2] == "FORM"))
        self.assertTrue(any("analysis ends here" in x[3] for x in lines if x[2] == "MUSIK"))
        # the time column can be searched by its beginning
        self.assertTrue(all(600 <= float(x[1]) < 960 for x in lines if x[0][:4] == "00:1" and x[0][4] in "012345"))
        self.assertEqual(zeitliste.clock(3599.999), "01:00:00.00")

    def test_outline_of_two_hours_stays_short(self):
        data = anker(7200)
        data["ton"]["beats"] = [t for k in range(360) for t in
                                [k * 20 + j * 0.5 for j in range(20)] + [k * 20 + 10 + j * 0.4 for j in range(25)]]
        self.save("anker.json", data)
        self.save("cache.json", {"hidden_info": [{"from_s": 7000.0, "to_s": 7010.0}]})
        events, short, chapters = zeitliste.write(self.folder)
        text = (self.folder / "timeline_kurz.tsv").read_text(encoding="utf-8")
        self.assertLessEqual(len(text.splitlines()), 300)
        self.assertGreater(len(events), 3000)
        self.assertEqual(sum(x[1] == "KAPITEL" for x in short), len(chapters))
        self.assertTrue(any(x[1] == "FORM" for x in short))
        self.assertTrue(any(x[1] == "SPRACHE" for x in short))
        self.assertTrue(any(x[1] == "PEGEL" for x in short))      # hundreds of tempo changes push out neither
        self.assertTrue(any(x[1] == "MUSIK" for x in short))
        self.assertGreater(max(float(x[1]) for x in rows(self.folder / "timeline_kurz.tsv") if x[2] == "TAKT"), 6000)

    def test_outline_keeps_speech_of_a_language_without_spaces(self):
        data = anker()
        for segment in data["ton"]["sprache"]:
            segment["text"] = "これは日本語の文章です。"
        self.save("anker.json", data)
        _, short, chapters = zeitliste.write(self.folder)
        self.assertEqual(sum(x[1] == "SPRACHE" for x in short), zeitliste.SPEECH_PER_PART * len(chapters))

    def test_long_speech_is_split_without_losing_words(self):
        words = [{"start": float(t), "ende": t + 0.5, "wort": " word%d" % t} for t in list(range(10, 20)) + list(range(40, 120))]
        segment = {"start": 10.0, "ende": 120.0, "text": "".join(w["wort"] for w in words)}
        parts = zeitliste.speech_events({"ton": {"sprache": [segment], "woerter": words}})
        self.assertEqual(parts[1][0], 40.0)                      # the pause of 20 s starts a new line
        self.assertTrue(all(len(p[2]) <= 300 for p in parts))
        said = " ".join(p[2] for p in parts)
        self.assertTrue(all("word%d" % t in said for t in (10, 19, 40, 119)))

    def test_only_anker_and_a_silent_video(self):
        self.save("anker.json", {"video": {"dauer": 8.0}, "schnitte": [2.0], "ton": None})
        events, short, chapters = zeitliste.write(self.folder)
        self.assertEqual(chapters, [])
        self.assertEqual({e[1] for e in events}, {"MINUTE", "SCHNITT"})

    def test_command_line(self):
        self.save("anker.json", anker())
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        script, args = run.resolve(["timeline", str(self.folder)])          # python scripts/run.py timeline <folder>
        self.assertEqual(script, ROOT / "zeitliste.py")
        done = subprocess.run([sys.executable, str(script)] + args, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn(b"TIMELINE:", done.stdout)
        done = subprocess.run([sys.executable, str(ROOT / "zeitliste.py"), str(self.folder / "nothing")], env=env,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.assertEqual(done.returncode, 1)
        self.assertIn(b"anker.json", done.stderr)


if __name__ == "__main__":
    unittest.main()
