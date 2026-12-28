# -*- coding: utf-8 -*-
"""Regression test for anker.sonde() UTF-8 decoding on Windows."""
import json
import os
import sys
import types
import unittest
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Allow running this unit test in minimal environments without cv2/numpy installed.
if "numpy" not in sys.modules:
    try:
        import numpy  # noqa: F401
    except ImportError:
        sys.modules["numpy"] = types.ModuleType("numpy")

if "cv2" not in sys.modules:
    try:
        import cv2  # noqa: F401
    except ImportError:
        _cv2_stub = types.ModuleType("cv2")
        _cv2_stub.IMREAD_COLOR = 1
        sys.modules["cv2"] = _cv2_stub

import anker  # noqa: E402


class TestSondeEncoding(unittest.TestCase):
    def test_sonde_passes_utf8_encoding_and_replace_errors(self):
        payload = json.dumps({
            "streams": [
                {"codec_type": "video", "avg_frame_rate": "30/1"},
                {"codec_type": "audio"},
            ],
            "format": {
                "filename": "Árbol.mp4",
                "duration": "8.0",
                "tags": {"title": "Ídolo"},
            },
        })

        captured_kwargs = {}

        def fake_run(cmd, **kwargs):
            captured_kwargs.update(kwargs)
            return types.SimpleNamespace(stdout=payload, returncode=0)

        with patch.object(anker.subprocess, "run", side_effect=fake_run):
            info = anker.sonde("Árbol.mp4")

        self.assertEqual(captured_kwargs.get("encoding"), "utf-8")
        self.assertEqual(captured_kwargs.get("errors"), "replace")
        self.assertEqual(info, {"fps": 30.0, "dauer": 8.0, "hat_ton": True})


if __name__ == "__main__":
    unittest.main()
