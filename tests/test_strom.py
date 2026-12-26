"""Model answers split into clean fields, with or without markdown bold."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import strom  # noqa: E402

GANZES = ["BOGEN", "WENDEPUNKTE", "STIMMUNG", "HANDSCHRIFT", "ANTWORT"]


class GanzesSchnitteTest(unittest.TestCase):
    def test_ganzes_prompt_zaehlt_schnitte_statt_szenen(self):
        for schnitte in ([], [2.2]):
            with self.subTest(schnitte=schnitte), tempfile.TemporaryDirectory() as tmp:
                ordner = Path(tmp)
                anker = {
                    "video": {"dauer": 8, "breite": 320, "hoehe": 240},
                    "szenen": [],
                    "schnitte": schnitte,
                    "schnittrhythmus": {"anzahl": len(schnitte) + 1, "einschaetzung": "ruhig"},
                }
                (ordner / "anker.json").write_text(json.dumps(anker), encoding="utf-8")
                pipe = Mock()
                pipe.generate.return_value = SimpleNamespace(texts=["BOGEN: Test."])
                modelle = {
                    "openvino": SimpleNamespace(Tensor=lambda frames: frames),
                    "openvino_genai": SimpleNamespace(
                        VLMPipeline=Mock(return_value=pipe), VideoMetadata=SimpleNamespace,
                    ),
                }
                with (
                    patch.dict(sys.modules, modelle),
                    patch.object(strom, "lies_frames", return_value=[0]),
                    patch.object(strom, "PROFIL", ordner / "profil.md"),
                    patch.object(strom, "BEISPIELE", ordner / "beispiele.json"),
                ):
                    strom.erlebe("test.mp4", ordner, log=lambda _: None)

                prompt = pipe.generate.call_args.args[0]
                self.assertIn(f"Gemessen: {len(schnitte)} Schnitte, Schnittrhythmus ruhig", prompt)


class ZerlegeTest(unittest.TestCase):
    def test_inline_field_names_are_part_of_their_sentence(self):
        aus = strom.zerlege(
            "PASSIERT: Die Grundidee: ein Kreis waechst.\n"
            "Eine Kamerabewegung: langsam nach links.\n"
            "  **BEWEGUNG**: Schwenk.\n"
            "  **IDEE:** Kontrast."
        )
        self.assertEqual(
            aus["passiert"],
            "Die Grundidee: ein Kreis waechst. Eine Kamerabewegung: langsam nach links.",
        )
        self.assertEqual(aus["bewegung"], "Schwenk.")
        self.assertEqual(aus["idee"], "Kontrast.")

    def test_inline_field_without_its_own_line_stays_missing(self):
        aus = strom.zerlege("PASSIERT: Die Grundidee: ein Kreis waechst.")
        self.assertEqual(aus["idee"], "")

    def test_plain_field_names(self):
        aus = strom.zerlege(
            "PASSIERT: A ball rolls.\nBEWEGUNG: To the right.\nGEFUEHL: Calm.")
        self.assertEqual(aus["passiert"], "A ball rolls.")
        self.assertEqual(aus["bewegung"], "To the right.")
        self.assertEqual(aus["gefuehl"], "Calm.")
        self.assertEqual(aus["erinnert"], "")
        self.assertEqual(aus["idee"], "")

    def test_bold_with_colon_inside(self):
        aus = strom.zerlege(
            "**PASSIERT:** A ball rolls.\n**BEWEGUNG:** To the right.\n**GEFUEHL:** Calm.")
        self.assertEqual(aus["passiert"], "A ball rolls.")
        self.assertEqual(aus["bewegung"], "To the right.")
        self.assertEqual(aus["gefuehl"], "Calm.")

    def test_bold_with_colon_outside(self):
        aus = strom.zerlege(
            "**PASSIERT**: A ball rolls.\n**BEWEGUNG**: To the right.")
        self.assertEqual(aus["passiert"], "A ball rolls.")
        self.assertEqual(aus["bewegung"], "To the right.")

    def test_no_fields_keeps_whole_answer(self):
        aus = strom.zerlege("Just a sentence without fields.")
        self.assertEqual(aus["passiert"], "Just a sentence without fields.")


class ZerlegeGanzesTest(unittest.TestCase):
    def test_answer_is_read_from_its_own_line(self):
        aus = strom.zerlege_felder(
            "BOGEN: Alles fuehrt zur Antwort: ein Logo.\nANTWORT: Ja.", GANZES
        )
        self.assertEqual(aus["bogen"], "Alles fuehrt zur Antwort: ein Logo.")
        self.assertEqual(aus["antwort"], "Ja.")

    def test_plain_field_names(self):
        aus = strom.zerlege_felder(
            "BOGEN: It builds up.\nSTIMMUNG: Quiet.\nANTWORT: Yes.", GANZES)
        self.assertEqual(aus["bogen"], "It builds up.")
        self.assertEqual(aus["stimmung"], "Quiet.")
        self.assertEqual(aus["antwort"], "Yes.")
        self.assertEqual(aus["wendepunkte"], "")

    def test_bold_with_colon_inside(self):
        aus = strom.zerlege_felder(
            "**BOGEN:** It builds up.\n**STIMMUNG:** Quiet.", GANZES)
        self.assertEqual(aus["bogen"], "It builds up.")
        self.assertEqual(aus["stimmung"], "Quiet.")

    def test_bold_with_colon_outside(self):
        aus = strom.zerlege_felder(
            "**BOGEN**: It builds up.\n**STIMMUNG**: Quiet.", GANZES)
        self.assertEqual(aus["bogen"], "It builds up.")
        self.assertEqual(aus["stimmung"], "Quiet.")


class WiderspruecheSchnittTest(unittest.TestCase):
    NO_CUT_SENTENCES = [
        "Kein Schnitt.",
        "Kein harter Schnitt, die Kamera ruht.",
        "Ohne harten Schnitt.",
        "Ohne einen Schnitt laeuft es weiter.",
    ]

    def test_no_cut_phrases_without_measured_cut(self):
        for text in self.NO_CUT_SENTENCES:
            with self.subTest(text=text):
                self.assertEqual(
                    strom.widersprueche({"passiert": text, "bewegung": ""}, {}),
                    [],
                )

    def test_no_cut_phrases_with_measured_cut(self):
        for text in self.NO_CUT_SENTENCES:
            with self.subTest(text=text):
                self.assertEqual(
                    strom.widersprueche(
                        {"passiert": text, "bewegung": ""},
                        {"schnitte": [1.0]},
                    ),
                    ["Modell sagt 'kein Schnitt', gemessen sind 1."],
                )

    def test_hard_cut_without_measured_cut_still_warns(self):
        self.assertEqual(
            strom.widersprueche(
                {"passiert": "Ein harter Schnitt auf das Gesicht.", "bewegung": ""},
                {},
            ),
            ["Modell nennt einen Schnitt, gemessen ist keiner in diesem Clip."],
        )


class BaueClipsTest(unittest.TestCase):
    def test_no_cut_inside_10_seconds(self):
        anker = {"video": {"dauer": 10}, "szenen": [{"ende": 10}]}
        self.assertEqual(
            strom.baue_clips(anker),
            [(0.0, 3.0), (3.0, 6.0), (6.0, 10)],
        )

    def test_cut_at_2_8_seconds(self):
        anker = {"video": {"dauer": 8}, "szenen": [{"ende": 2.8}, {"ende": 8}]}
        self.assertEqual(
            strom.baue_clips(anker),
            [(0.0, 2.8), (2.8, 5.8), (5.8, 8)],
        )

    def test_short_video_under_one_second(self):
        anker = {"video": {"dauer": 0.8}, "szenen": [{"ende": 0.8}]}
        self.assertEqual(strom.baue_clips(anker), [(0.0, 0.8)])

    def test_general_rules_for_several_lengths(self):
        for dauer in [0.8, 2.5, 5.0, 6.5, 10.0, 12.3, 25.0]:
            with self.subTest(dauer=dauer):
                clips = strom.baue_clips(
                    {"video": {"dauer": dauer}, "szenen": [{"ende": dauer}]}
                )
                self.assertEqual(clips[0][0], 0.0)
                self.assertEqual(clips[-1][1], dauer)
                for start, ende in clips:
                    self.assertLess(start, ende)
                    self.assertEqual(round(start, 3), start)
                    self.assertEqual(round(ende, 3), ende)
                for (_, ende), (start, _) in zip(clips, clips[1:]):
                    self.assertEqual(ende, start)


class ZielgroesseTest(unittest.TestCase):
    def test_landscape(self):
        self.assertEqual(strom.zielgroesse(1920, 1080, 448), (448, 252))

    def test_extreme_aspect_ratio_keeps_minimum_height(self):
        self.assertEqual(strom.zielgroesse(4000, 2, 448), (448, 2))


class StufeTest(unittest.TestCase):
    WERTE = list(range(10))
    WORTE = ["first", "second", "third"]

    def test_three_words(self):
        self.assertEqual(strom.stufe(0, self.WERTE, self.WORTE), "first")
        self.assertEqual(strom.stufe(4.5, self.WERTE, self.WORTE), "second")
        self.assertEqual(strom.stufe(9, self.WERTE, self.WORTE), "third")

    def test_none_or_empty_returns_none(self):
        self.assertIsNone(strom.stufe(None, self.WERTE, self.WORTE))
        self.assertIsNone(strom.stufe(1, [], self.WORTE))


class MittelImFensterTest(unittest.TestCase):
    def test_average_inside_window(self):
        self.assertEqual(strom.mittel_im_fenster([1, 2, 3, 4], 2, 0, 1), 1.5)

    def test_window_after_end_returns_none(self):
        self.assertIsNone(strom.mittel_im_fenster([1, 2, 3, 4], 2, 5, 6))


class FaktenFuerClipAudioTest(unittest.TestCase):
    def _anker(self, lautstaerke, beats=None, tempo=None, hz=10):
        ton = {"lautstaerke": {"wert": lautstaerke, "hz": hz}, "beats": beats or []}
        if tempo is not None:
            ton["tempo_bpm"] = tempo
        return {
            "video": {"dauer": 10, "breite": 320, "hoehe": 240},
            "szenen": [{"start": 0, "ende": 10, "dauer": 10}],
            "schnitte": [],
            "pro_szene": [{"verlauf": "ruhig", "kamera": "static"}],
            "bewegung": {"energie": [0.0] * len(lautstaerke), "hz": hz},
            "ton": ton,
        }

    def test_all_zero_loudness_is_silent(self):
        anker = self._anker([0, 0, 0, 0, 0])
        text, _ = strom.fakten_fuer_clip(anker, 0, 0.5)
        self.assertIn("Audio: silent.", text)
        self.assertNotRegex(text.lower(), r"loudness (very quiet|quiet|medium|loud|very loud)")

    def test_loud_sound_without_beats_is_not_silent(self):
        anker = self._anker([0.8] * 10)
        text, _ = strom.fakten_fuer_clip(anker, 0, 1.0)
        self.assertNotIn("silent", text.lower())
        self.assertRegex(text.lower(), r"loudness (very quiet|quiet|medium|loud|very loud)")
        self.assertNotIn("beats", text.lower())

    def test_loud_sound_with_beats_reports_beats(self):
        anker = self._anker([0.8] * 10, beats=[0.1, 0.6], tempo=120)
        text, _ = strom.fakten_fuer_clip(anker, 0, 1.0)
        self.assertNotIn("silent", text.lower())
        self.assertRegex(text.lower(), r"loudness (very quiet|quiet|medium|loud|very loud)")
        self.assertIn("2 beats at about 120 BPM", text)


if __name__ == "__main__":
    unittest.main()
