"""Export cuts and beats as CSV, and scenes as a CMX3600 EDL, from made-up measurements."""
import contextlib
import csv
import io
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import export  # noqa: E402


def schreibe(ordner, daten):
    (Path(ordner) / "anker.json").write_text(json.dumps(daten), encoding="utf-8")


def lese(pfad):
    with open(pfad, encoding="utf-8", newline="") as fh:
        return list(csv.reader(fh))


def szenen(*grenzen):
    """Scenes from consecutive boundaries in seconds: szenen(0, 1.2, 3) -> two scenes."""
    return [{"nr": i + 1, "start": a, "ende": b, "dauer": round(b - a, 3)}
            for i, (a, b) in enumerate(zip(grenzen, grenzen[1:]))]


def edl_text(ordner):
    return Path(export.exportiere(ordner, "edl")).read_text(encoding="utf-8")


def edl_ereignisse(text):
    """Parse CMX3600 event lines into (src_in, src_out, rec_in, rec_out)."""
    zeilen = []
    for line in text.splitlines():
        m = re.match(
            r"^(\d{3})  AX       V     C        "
            r"(\d{2}:\d{2}:\d{2}:\d{2}) (\d{2}:\d{2}:\d{2}:\d{2}) "
            r"(\d{2}:\d{2}:\d{2}:\d{2}) (\d{2}:\d{2}:\d{2}:\d{2})$",
            line,
        )
        if m:
            zeilen.append(m.group(2, 3, 4, 5))
    return zeilen


class ExportTest(unittest.TestCase):
    def test_cuts_and_beats_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25}, "schnitte": [2.0, 0.5],
                           "ton": {"beats": [0.5, 1.2, 2.0]}})
            ziel = export.exportiere(tmp, "csv")
            self.assertEqual(lese(ziel), [
                ["type", "seconds", "frame"],
                ["cut", "0.5", "12"],
                ["beat", "0.5", "12"],
                ["beat", "1.2", "30"],
                ["cut", "2.0", "50"],
                ["beat", "2.0", "50"],
            ])

    def test_no_sound(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 30}, "schnitte": [1.0], "ton": None})
            ziel = export.exportiere(tmp)
            self.assertEqual(lese(ziel), [["type", "seconds", "frame"], ["cut", "1.0", "30"]])

    def test_no_cuts(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25}, "schnitte": [], "ton": {"beats": [0.4]}})
            ziel = export.exportiere(tmp)
            self.assertEqual(lese(ziel), [["type", "seconds", "frame"], ["beat", "0.4", "10"]])

    def test_missing_file_gives_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SystemExit) as cm:
                export.exportiere(tmp)
            self.assertIn("anker.json", str(cm.exception))

    def test_broken_file_gives_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "anker.json").write_text("{not json", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                export.exportiere(tmp)
            self.assertIn("anker.json", str(cm.exception))


class ExportWriteErrorTest(unittest.TestCase):
    def test_unwritable_output_gives_message(self):
        for fmt, name in (("csv", "ereignisse.csv"), ("edl", "schnitte.edl")):
            with self.subTest(fmt=fmt), tempfile.TemporaryDirectory() as tmp:
                schreibe(tmp, {"video": {"fps": 25}, "szenen": szenen(0, 1)})
                # A directory blocks file creation even when running as root.
                (Path(tmp) / name).mkdir()
                result = subprocess.run(
                    [sys.executable, str(ROOT / "scripts" / "export.py"), tmp, "--format", fmt],
                    capture_output=True, text=True,
                )
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("Could not write", result.stderr)
                self.assertIn(name, result.stderr)
                self.assertNotIn("Traceback", result.stderr)


class ExportEdlTest(unittest.TestCase):
    def test_edl_25fps_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25}, "szenen": szenen(0.0, 1.2, 3.0, 4.04)})
            name = Path(tmp).name
            self.assertEqual(edl_text(tmp), (
                "TITLE: %s\n"
                "FCM: NON-DROP FRAME\n"
                "\n"
                "001  AX       V     C        00:00:00:00 00:00:01:05 00:00:00:00 00:00:01:05\n"
                "002  AX       V     C        00:00:01:05 00:00:03:00 00:00:01:05 00:00:03:00\n"
                "003  AX       V     C        00:00:03:00 00:00:04:01 00:00:03:00 00:00:04:01\n"
            ) % name)
            self.assertEqual(Path(tmp, "schnitte.edl").read_text(encoding="utf-8"), edl_text(tmp))

    def test_edl_2997fps_exact(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 29.97}, "szenen": szenen(0.0, 1.0, 2.5, 10.0)})
            name = Path(tmp).name
            self.assertEqual(edl_text(tmp), (
                "TITLE: %s\n"
                "FCM: NON-DROP FRAME\n"
                "\n"
                "001  AX       V     C        00:00:00:00 00:00:01:00 00:00:00:00 00:00:01:00\n"
                "002  AX       V     C        00:00:01:00 00:00:02:15 00:00:01:00 00:00:02:15\n"
                "003  AX       V     C        00:00:02:15 00:00:10:00 00:00:02:15 00:00:10:00\n"
            ) % name)

    def test_edl_2398fps_maps_rounded_ntsc_rate(self):
        # Stored 23.98 is 23.976 rounded to two decimals. 25 s * 23.98 = 599.5 -> frame 600,
        # but 25 s * 24000/1001 = 599.400... -> frame 599 = 00:00:24:23 at a 24-frame base.
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 23.98}, "szenen": szenen(0.0, 1.0, 25.0)})
            name = Path(tmp).name
            self.assertEqual(edl_text(tmp), (
                "TITLE: %s\n"
                "FCM: NON-DROP FRAME\n"
                "\n"
                "001  AX       V     C        00:00:00:00 00:00:01:00 00:00:00:00 00:00:01:00\n"
                "002  AX       V     C        00:00:01:00 00:00:24:23 00:00:01:00 00:00:24:23\n"
            ) % name)

    def test_edl_5994fps_maps_rounded_ntsc_rate(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 59.94}, "szenen": szenen(0.0, 1.0, 2.0)})
            name = Path(tmp).name
            self.assertEqual(edl_text(tmp), (
                "TITLE: %s\n"
                "FCM: NON-DROP FRAME\n"
                "\n"
                "001  AX       V     C        00:00:00:00 00:00:01:00 00:00:00:00 00:00:01:00\n"
                "002  AX       V     C        00:00:01:00 00:00:02:00 00:00:01:00 00:00:02:00\n"
            ) % name)

    def test_edl_events_are_contiguous(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Scene 1 ends at 1.221 (frame 31 at 25 fps) while scene 2 starts at 1.219
            # (frame 30). Converting each boundary once from the scene starts keeps
            # event 1's end equal to event 2's start.
            schreibe(tmp, {"video": {"fps": 25}, "szenen": [
                {"nr": 1, "start": 0.0, "ende": 1.221},
                {"nr": 2, "start": 1.219, "ende": 2.5},
                {"nr": 3, "start": 2.5, "ende": 4.0},
            ]})
            events = edl_ereignisse(edl_text(tmp))
            self.assertEqual(len(events), 3)
            for prev, nxt in zip(events, events[1:]):
                self.assertEqual(prev[1], nxt[0])
                self.assertEqual(prev[3], nxt[2])
            self.assertEqual(events[0][0], "00:00:00:00")
            self.assertEqual(events[-1][1], "00:00:04:00")

    def test_edl_cli_writes_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25}, "szenen": szenen(0.0, 2.0)})
            out = subprocess.check_output(
                [sys.executable, str(ROOT / "scripts" / "export.py"), tmp, "--format", "edl"],
                text=True,
            )
            self.assertEqual(Path(out.strip()).name, "schnitte.edl")
            self.assertTrue(Path(tmp, "schnitte.edl").is_file())

    def test_edl_frame_field_is_limited_to_two_digits(self):
        for fps in (119.88, 120):
            with self.subTest(fps=fps), tempfile.TemporaryDirectory() as tmp:
                schreibe(tmp, {"video": {"fps": fps}, "szenen": szenen(0, 0.9, 2), "schnitte": [0.9]})
                with self.assertRaises(SystemExit) as error:
                    export.exportiere(tmp, "edl")
                self.assertIn(str(fps), str(error.exception))
                self.assertIn("--format csv", str(error.exception))
                self.assertFalse(Path(tmp, "schnitte.edl").exists())
                self.assertTrue(Path(export.exportiere(tmp, "csv")).is_file())

        for fps, expected in ((60, "00:00:00:54"), (100, "00:00:00:90")):
            with self.subTest(fps=fps), tempfile.TemporaryDirectory() as tmp:
                schreibe(tmp, {"video": {"fps": fps}, "szenen": szenen(0, 0.9, 2)})
                self.assertEqual(edl_ereignisse(edl_text(tmp))[0][1], expected)

    def test_edl_missing_scenes_gives_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25}, "schnitte": [1.0]})
            with self.assertRaises(SystemExit) as cm:
                export.exportiere(tmp, "edl")
            self.assertIn("scene", str(cm.exception).lower())

    def test_edl_missing_fps_gives_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {}, "szenen": szenen(0.0, 1.0)})
            with self.assertRaises(SystemExit) as cm:
                export.exportiere(tmp, "edl")
            self.assertIn("fps", str(cm.exception).lower())

    def test_csv_still_works_without_scenes(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25}, "schnitte": [1.0], "ton": {"beats": []}})
            ziel = export.exportiere(tmp, "csv")
            self.assertEqual(lese(ziel), [["type", "seconds", "frame"], ["cut", "1.0", "25"]])

    def test_csv_unchanged_when_video_path_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25, "pfad": "/videos/clip.mp4"},
                           "schnitte": [1.0], "ton": {"beats": []}})
            ziel = export.exportiere(tmp, "csv")
            self.assertEqual(lese(ziel), [["type", "seconds", "frame"], ["cut", "1.0", "25"]])
            self.assertFalse(Path(tmp, "schnitte.edl").exists())

    def test_edl_from_clip_name_posix_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25, "pfad": "/home/me/videos/holiday.mp4"},
                           "szenen": szenen(0.0, 1.2, 3.0)})
            name = Path(tmp).name
            text = edl_text(tmp)
            self.assertEqual(text, (
                "TITLE: %s\n"
                "FCM: NON-DROP FRAME\n"
                "\n"
                "001  AX       V     C        00:00:00:00 00:00:01:05 00:00:00:00 00:00:01:05\n"
                "* FROM CLIP NAME: holiday.mp4\n"
                "002  AX       V     C        00:00:01:05 00:00:03:00 00:00:01:05 00:00:03:00\n"
                "* FROM CLIP NAME: holiday.mp4\n"
            ) % name)
            self.assertNotIn("/home/me/videos/", text)

    def test_edl_from_clip_name_windows_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25, "pfad": r"C:\Users\me\Videos\holiday.mp4"},
                           "szenen": szenen(0.0, 1.2, 3.0)})
            text = edl_text(tmp)
            self.assertEqual(text.count("* FROM CLIP NAME: holiday.mp4"), 2)
            self.assertNotIn(r"C:\Users\me\Videos", text)
            self.assertNotIn("C:/Users/me/Videos", text)
            lines = text.splitlines()
            event_idx = [i for i, line in enumerate(lines) if re.match(r"^\d{3}  AX ", line)]
            self.assertEqual(len(event_idx), 2)
            for i in event_idx:
                self.assertEqual(lines[i + 1], "* FROM CLIP NAME: holiday.mp4")

    def test_edl_from_clip_name_after_each_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25, "pfad": "clip.mp4"},
                           "szenen": szenen(0.0, 1.0, 2.0, 3.0)})
            lines = edl_text(tmp).splitlines()
            event_idx = [i for i, line in enumerate(lines) if re.match(r"^\d{3}  AX ", line)]
            self.assertEqual(len(event_idx), 3)
            for i in event_idx:
                self.assertEqual(lines[i + 1], "* FROM CLIP NAME: clip.mp4")

    def test_edl_from_clip_name_replaces_line_breaks_posix(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25, "pfad": "/home/me/videos/holi\nday.mp4"},
                           "szenen": szenen(0.0, 1.2, 3.0)})
            text = edl_text(tmp)
            self.assertEqual(text.count("* FROM CLIP NAME: holi day.mp4"), 2)
            self.assertNotIn("holi\nday.mp4", text)
            lines = text.splitlines()
            event_idx = [i for i, line in enumerate(lines) if re.match(r"^\d{3}  AX ", line)]
            self.assertEqual(len(event_idx), 2)
            for i in event_idx:
                self.assertEqual(lines[i + 1], "* FROM CLIP NAME: holi day.mp4")
                self.assertNotIn("\n", lines[i + 1])

    def test_edl_from_clip_name_replaces_line_breaks_windows(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25, "pfad": "C:\\Users\\me\\Videos\\holi\nday.mp4"},
                           "szenen": szenen(0.0, 1.2, 3.0)})
            text = edl_text(tmp)
            self.assertEqual(text.count("* FROM CLIP NAME: holi day.mp4"), 2)
            self.assertNotIn("holi\nday.mp4", text)
            self.assertNotIn("C:\\Users\\me\\Videos", text)
            lines = text.splitlines()
            event_idx = [i for i, line in enumerate(lines) if re.match(r"^\d{3}  AX ", line)]
            self.assertEqual(len(event_idx), 2)
            for i in event_idx:
                self.assertEqual(lines[i + 1], "* FROM CLIP NAME: holi day.mp4")

    def test_edl_omits_clip_name_when_path_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25}, "szenen": szenen(0.0, 1.0, 2.0)})
            text = edl_text(tmp)
            self.assertNotIn("FROM CLIP NAME", text)
            self.assertEqual(len(edl_ereignisse(text)), 2)

    def test_edl_omits_clip_name_when_path_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            schreibe(tmp, {"video": {"fps": 25, "pfad": ""}, "szenen": szenen(0.0, 1.0)})
            text = edl_text(tmp)
            self.assertNotIn("FROM CLIP NAME", text)
            self.assertEqual(len(edl_ereignisse(text)), 1)

    def test_german_keys_only_in_lies_messungen(self):
        quelle = (ROOT / "scripts" / "export.py").read_text(encoding="utf-8")
        helper = quelle.split("def lies_messungen", 1)[1].split("\ndef ", 1)[0]
        rest = quelle.replace(helper, "")
        for key in ('"szenen"', '"schnitte"', '"start"', '"ende"', '"video"', '"fps"',
                    '"ton"', '"beats"', '"pfad"'):
            self.assertIn(key, helper)
            self.assertNotIn(key, rest)

    def test_csv_frame_numbers_match_edl_at_ntsc_rates(self):
        # The stored rates are rounded to two decimals. CSV must use the exact
        # NTSC rate like the EDL, or the two exports drift apart over an hour.
        cases = (
            (23.98, 24, 86290, "00:59:55:10"),
            (29.97, 30, 107862, "00:59:55:12"),
            (59.94, 60, 215724, "00:59:55:24"),
            (25, 25, 89975, "00:59:59:00"),
            (30, 30, 107970, "00:59:59:00"),
        )
        for fps, basis, expected_frame, expected_tc in cases:
            with self.subTest(fps=fps), tempfile.TemporaryDirectory() as tmp:
                schreibe(tmp, {"video": {"fps": fps}, "schnitte": [3599.0],
                               "szenen": szenen(0.0, 3599.0)})
                rows = lese(export.exportiere(tmp, "csv"))
                self.assertEqual(rows, [["type", "seconds", "frame"], ["cut", "3599.0", str(expected_frame)]])
                event = edl_ereignisse(edl_text(tmp))[0]
                self.assertEqual(event[1], expected_tc)
                hh, mm, ss, ff = (int(part) for part in event[1].split(":"))
                edl_frame = ((hh * 3600 + mm * 60 + ss) * basis) + ff
                self.assertEqual(edl_frame, int(rows[1][2]))


if __name__ == "__main__":
    unittest.main()
