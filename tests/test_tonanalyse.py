# -*- coding: utf-8 -*-
"""Sound over the whole length (tonanalyse.py): beats and tempo across windows, music windows, speech pieces,
and the block-wise measurements against librosa. Synthetic signals only: no model, no network."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import anker
import klang
import musik
import tonanalyse
from hoerbild import psychoacoustics as pa

SR = 22050


def clicks(bpm, seconds):
    """Short 1 kHz bursts on every beat; returns (signal, click times)."""
    y = np.zeros(int(seconds * SR), np.float32)
    t = np.arange(int(0.02 * SR)) / SR
    burst = (0.8 * np.sin(2 * np.pi * 1000 * t) * np.exp(-t * 200)).astype(np.float32)
    times = np.arange(0.25, seconds - 0.1, 60.0 / bpm)
    for x in times:
        i = int(round(x * SR))
        y[i:i + len(burst)] += burst
    return y, times


def sound(y, **kw):
    with tempfile.TemporaryDirectory() as tmp:
        wav = str(Path(tmp) / "a.wav")
        sf.write(wav, y, SR, subtype="PCM_16")
        kw.setdefault("musik", False)
        kw.setdefault("klang", False)
        return tonanalyse.analysiere_ton(wav, [], len(y) / SR, False, **kw)


class BeatTest(unittest.TestCase):
    def test_phase_holds_across_three_boundaries(self):
        y, times = clicks(120, 160)
        windows = [(0, 40), (40, 80), (80, 120), (120, 160)]
        beats = np.array(sound(y, stuecke=windows)["beats"])
        offset = beats - times[np.argmin(np.abs(beats[:, None] - times[None, :]), axis=1)]
        for edge in (40, 80, 120):
            near = np.abs(beats - edge) < 3
            self.assertEqual(int(near.sum()), 12, edge)                  # none lost, none doubled
            self.assertLessEqual(np.abs(offset[near] - np.median(offset)).max(), 0.0201, edge)
            self.assertLessEqual(np.abs(np.diff(beats[near]) - 0.5).max(), 0.0301, edge)

    def test_two_tempi_stay_apart(self):
        y = np.concatenate([clicks(90, 60)[0], clicks(140, 60)[0]])
        r = sound(y, stuecke=[(0, 60), (60, 120)])
        for entry, bpm in zip(r["abschnitte"], (90, 140)):
            self.assertLess(abs(entry["tempo_bpm"] - bpm) / bpm, 0.03, entry)
        self.assertTrue(np.all(np.diff(r["beats"]) > 0.3))

    def test_join_picks_a_shared_beat_and_cuts_without_one(self):
        a, b = np.arange(0.0, 70, 0.5), np.arange(50.0, 100, 0.5) + 0.01
        joined = tonanalyse.fuege_beats(a, b, 60.0)
        self.assertEqual(len(joined), 200)
        self.assertTrue(np.all(np.abs(np.diff(joined) - 0.5) < 0.02))
        joined = tonanalyse.fuege_beats(np.arange(0.0, 70, 1.0), np.arange(50.2, 100, 0.43), 60.0)
        self.assertTrue(np.all(np.diff(joined) > 0.25))


class SameAsBeforeTest(unittest.TestCase):
    """One window gives the same result as anker.analysiere_ton."""

    def test_short_track(self):
        y = clicks(100, 20)[0]
        new = sound(y)
        with tempfile.TemporaryDirectory() as tmp:
            wav = str(Path(tmp) / "a.wav")
            sf.write(wav, y, SR, subtype="PCM_16")
            old = anker.analysiere_ton(wav, [], 20.0, False, None, klang=False, musik=False)
        for key in ("tempo_bpm", "beats", "lautstaerke", "energie_verlauf", "klang"):
            self.assertEqual(new[key], old[key], key)
        self.assertEqual(set(old) | {"abschnitte"}, set(new))

    def test_silence_and_short_input(self):
        r = sound(np.zeros(SR * 90, np.float32), stuecke=[(0, 30), (30, 60), (60, 90)])
        self.assertEqual((r["beats"], r["tempo_bpm"], r["klang"], len(r["abschnitte"])), ([], None, None, 3))
        self.assertIsNone(sound(np.zeros(SR // 10, np.float32)))
        noise = (np.random.RandomState(0).randn(SR * 30) * 0.0004).astype(np.float32)     # peak below STUMM_SCHWELLE
        with patch.object(klang, "beschreibe", return_value=None) as describe:
            sound(noise, klang=True)
        self.assertIsNone(describe.call_args[0][2])                     # no sound events out of the noise floor

    def test_block_measurements(self):
        y = (np.random.RandomState(0).randn(SR * 7) * 0.1).astype(np.float32)
        self.assertTrue(np.array_equal(tonanalyse.lautstaerke_rms(y, 2205),
                                       librosa.feature.rms(y=y, frame_length=2048, hop_length=2205)[0]))
        with patch.object(klang, "BLOCK", 40):
            blocks = np.concatenate(list(klang._spektren(y)), axis=1)
        whole = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
        np.testing.assert_allclose(blocks, whole, rtol=1e-5, atol=1e-5)

    def test_hpss_like_librosa(self):
        D = librosa.stft(clicks(120, 5)[0] + (np.random.RandomState(1).randn(SR * 5) * 0.01).astype(np.float32))
        D[:, :20] = 0
        for margin in (1.0, 3.0):
            for got, want in zip(pa.hpss(D, margin=margin), librosa.decompose.hpss(D, margin=margin)):
                np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


class MusicWindowTest(unittest.TestCase):
    def test_windows_cover_long_tracks(self):
        self.assertEqual(musik.fenster(350), [(0.0, 350.0)])
        self.assertEqual(musik.fenster(700), [(0.0, 300.0), (300.0, 600.0), (600.0, 700.0)])

    def test_every_window_is_measured_and_keeps_its_time(self):
        t = np.arange(SR * 30) / SR
        chords = [sum(np.sin(2 * np.pi * f * t) for f in fs) / 4 for fs in ((220, 261.6, 329.6), (349.2, 440, 523.3))]
        y = (np.concatenate(chords) + np.concatenate([clicks(120, 30)[0]] * 2)).astype(np.float32)
        r = sound(y, musik=True, stuecke=[(0, 30), (30, 60)])
        m = r["musik"]
        self.assertEqual([(x["start"], x["ende"]) for x in m["fenster"]], [(0.0, 30.0), (30.0, 60.0)])
        self.assertEqual((m["dauer_s"], len(m["energie"]["lautheit_dbfs"])), (60.0, 60))
        self.assertTrue(any(a["start"] >= 30 for a in m["abschnitte"]))
        self.assertTrue(all(a["tonart"] and a["gehaltene_toene"] > 0.5 for a in r["abschnitte"]))
        self.assertNotIn("Only the first", "\n".join(musik.bericht_zeilen(m)))


def measured(*spans, roles=None):
    """A window result of musik.messe() with sections at the given (start, end, dB)."""
    return {"zuverlaessig": True, "gruende_unzuverlaessig": [], "tempo_bpm": 120.0, "pulsklarheit": 0.5,
            "abschnitte": [{"nr": i + 1, "start": a, "ende": e, "label": "A", "rolle": (roles or {}).get(i),
                            "pegel_db": db, "stimmung": None} for i, (a, e, db) in enumerate(spans)],
            "energie": {"aufloesung_s": 1.0, "lautheit_dbfs": [-20.0] * int(spans[-1][1])},
            "tonart": {"name": "C major", "korrelation": 0.8, "sicher": True, "sicherheit": "high"},
            "stimmung": {"stimmung": None}, "gesang": None, "ereignisse": [],
            "gehaltene_toene": {"anteil": 0.0, "ab_s": None}}


class SeamTest(unittest.TestCase):
    def test_a_window_seam_is_no_section_change(self):
        a = measured((0, 100, -20), (100, 300, -10), roles={1: "Outro"})
        b = measured((0, 50, -20), (50, 300, -20), roles={0: "Intro"})
        m, _ = musik.zusammen([(0, 300, a), (300, 600, b)])
        self.assertEqual([(x["nr"], x["start"], x["ende"]) for x in m["abschnitte"]],
                         [(1, 0, 100), (2, 100, 350), (3, 350, 600)])
        self.assertIsNone(m["abschnitte"][1]["rolle"])          # "Outro" of the longer half was the window end
        self.assertTrue(-12 < m["abschnitte"][1]["pegel_db"] < -10)
        self.assertEqual([p["zeit_s"] for p in musik.wendepunkte(m, [300.0], 600.0)["punkte"]], [100.0, 350.0])

    def test_after_a_left_out_window_no_change_is_claimed(self):
        a = measured((0, 100, -20), (100, 300, -10))
        m, _ = musik.zusammen([(0, 300, a), (300, 600, None), (600, 900, a)])
        self.assertEqual([x["start"] for x in m["abschnitte"]], [0, 100, 600, 700])
        cuts = [50.0 * i for i in range(1, 18)]
        v = musik.vergleiche(m, cuts, None, 10, 900.0)
        self.assertEqual(v["grenzen"]["grenzen"], 2)
        self.assertEqual([p["zeit_s"] for p in v["wendepunkte"]["punkte"]], [100.0, 700.0])


class FailedWindowTest(unittest.TestCase):
    def test_a_failed_window_is_measured_again_alone(self):
        calls = []

        def messe(wav, sprache, von, bis, schnell):
            calls.append(von)
            if calls.count(300) == 1 and von == 300:
                return None, "music analysis failed (MemoryError)"
            return measured((0, 300, -20)), None

        with patch.object(musik, "messe", messe):
            m, note = musik.messe_fenster("x.wav", [(0, 300), (300, 600)], arbeiter=1)
        self.assertEqual((calls, note, len(m["fenster"])), ([0, 300, 300], None, 2))

    def test_a_window_that_keeps_failing_gives_no_partial_result(self):
        with patch.object(musik, "messe", lambda *a: (None, "music analysis failed (MemoryError)")):
            self.assertEqual(musik.messe_fenster("x.wav", [(0, 300), (300, 600)], arbeiter=1),
                             (None, "music analysis failed (MemoryError)"))


def segment(text, start=0.0):
    words = [SimpleNamespace(word=" " + w, start=start + i * 0.4, end=start + i * 0.4 + 0.3, probability=0.9)
             for i, w in enumerate(text.split())]
    return SimpleNamespace(text=text, start=start, end=start + len(words) * 0.4, words=words, avg_logprob=-0.3,
                           compression_ratio=1.4, no_speech_prob=0.1)


class Model:
    def __init__(self):
        self.calls = []

    def transcribe(self, audio, vad_filter, **kw):
        self.calls.append((len(audio) / 16000.0, vad_filter))
        return iter([segment("we will stand tall and face it", 1.0)]), SimpleNamespace(language="de")


class SpeechTest(unittest.TestCase):
    def test_pieces_cover_everything_and_cut_in_a_pause(self):
        audio = np.random.RandomState(0).randn(16000 * 1500).astype(np.float32)
        audio[16000 * 590:16000 * 592] = 0
        pieces = tonanalyse.sprech_teile(audio)
        self.assertEqual((pieces[0][0], pieces[-1][1]), (0, len(audio)))
        self.assertTrue(all(a[1] == b[0] for a, b in zip(pieces, pieces[1:])))
        self.assertTrue(590 <= pieces[0][1] / 16000 <= 592)

    def test_times_and_language_of_pieces(self):
        model = Model()
        with patch.dict(anker._WHISPER, {"m": model}, clear=True), patch.object(tonanalyse, "TEIL_S", 30.0), \
                patch.dict(sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=object)}):
            liste, woerter = tonanalyse.erste_runde(np.zeros(16000 * 80, np.float32), False)
        self.assertEqual(len(liste), len(model.calls))
        self.assertGreater(liste[1]["start"], 1.0)
        self.assertEqual({w["sprache"] for w in woerter}, {"de"})

    def test_second_pass_only_on_windows_with_voice_or_music(self):
        model = Model()
        windows = [(0, 30), (30, 60)]
        heard = [{"gesang_anteil": None, "gehaltene_anteil": 0.0, "zuverlaessig": False},
                 {"gesang_anteil": 0.4}]
        with patch.dict(anker._WHISPER, {"m": model}, clear=True), patch.dict(
                sys.modules, {"faster_whisper": SimpleNamespace(WhisperModel=object)}):
            liste, woerter = tonanalyse.gesang_runde(np.zeros(16000 * 60, np.float32), [], [], windows, heard)
            talk = [{"start": i, "ende": i + 0.2, "wort": "a"} for i in range(3)]
            self.assertEqual(tonanalyse.gesang_runde(None, ["x"], talk, windows, heard), (["x"], talk))
        self.assertEqual(model.calls, [(30.0, False)])
        self.assertEqual((liste[0]["start"], liste[0]["gesungen"], len(woerter)), (31.0, True, 7))


if __name__ == "__main__":
    unittest.main()
