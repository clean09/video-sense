"""Synthetic motion and loudness curves for anker.py."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from anker import klassifiziere_verlauf, verlauf_satz  # noqa: E402


class VerlaufTests(unittest.TestCase):
    def test_klassifiziere_verlauf(self):
        cases = [
            ([], "ruhig"),
            ([0.02] * 20, "ruhig"),
            ([0.3] * 20, "gleichmaessig"),
            (np.linspace(0.05, 0.5, 20), "anschwellend"),
            (np.linspace(0.5, 0.05, 20), "abklingend"),
            ([0.5, 0.5] + [0] * 18, "stoss_dann_ruhe"),
            ([0.5] * 5 + [0.4, 0.3, 0.2, 0.15, 0.12, 0.11] + [0] * 9,
             "bewegung_dann_stillstand"),
            ([0.5, 0.05] * 10, "unruhig"),
        ]
        for curve, expected in cases:
            with self.subTest(expected=expected, samples=len(curve)):
                self.assertEqual(klassifiziere_verlauf(curve), expected)

    def test_verlauf_satz(self):
        cases = [
            ([0, 0, 0], "Praktisch kein Ton."),
            ([0.05, 0.05, 0.05], "Sehr leise durchgehend."),
            ([0.1, 0.2, 0.4], "Wird zum Ende hin lauter."),
            ([0.4, 0.2, 0.1], "Beginnt laut und wird zum Ende hin leiser."),
            ([0.1, 0.4, 0.1], "Hoehepunkt in der Mitte."),
            ([0.3, 0.3, 0.3], "Gleichbleibende Lautstaerke."),
            ([0.4, 0.1, 0.4], "Schwankende Lautstaerke."),
        ]
        for curve, expected in cases:
            with self.subTest(curve=curve):
                self.assertEqual(verlauf_satz(curve), expected)


if __name__ == "__main__":
    unittest.main()
