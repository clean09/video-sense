"""A missing Ollama model (HTTP 404) tells the user how to pull it.

No Ollama and no librosa needed: urlopen is patched, and a stub librosa
stands in because gehoert() only uses it to resample (not needed at 16 kHz).
"""
import contextlib
import io
import sys
import types
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.modules.setdefault("librosa", types.ModuleType("librosa"))

import klang  # noqa: E402

TON = np.sin(np.arange(16000) / 5)


class GehoertFehlerTest(unittest.TestCase):
    def rufe_auf(self, fehler):
        err = io.StringIO()
        with mock.patch.object(klang, "HOER_MODELL", "does-not-exist"), \
                mock.patch.object(urllib.request, "urlopen", side_effect=fehler), \
                contextlib.redirect_stderr(err):
            ergebnis = klang.gehoert(TON, 16000)
        return ergebnis, err.getvalue()

    def test_404_names_the_model_and_the_pull_command(self):
        fehler = urllib.error.HTTPError(
            "http://localhost:11434/v1/chat/completions", 404, "Not Found", None, None)
        ergebnis, meldung = self.rufe_auf(fehler)
        self.assertEqual(ergebnis, (None, None))
        self.assertIn("does-not-exist", meldung)
        self.assertIn("ollama pull does-not-exist", meldung)
        self.assertNotIn("nicht erreichbar", meldung)

    def test_connection_error_message_is_unchanged(self):
        fehler = urllib.error.URLError("Connection refused")
        ergebnis, meldung = self.rufe_auf(fehler)
        self.assertEqual(ergebnis, (None, None))
        self.assertIn("Hoer-Modell nicht erreichbar", meldung)
        self.assertNotIn("ollama pull", meldung)


if __name__ == "__main__":
    unittest.main()
