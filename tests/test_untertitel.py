"""Platform subtitles: WebVTT/SRT become a time list, the report shows them, and one yt-dlp call
fetches video, metadata and subtitles.  Run: python tests/test_untertitel.py"""
import json
import sys
import tempfile
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import erleben  # noqa: E402

# Uploaded subtitles: header, NOTE, cue ids, styling tags, entities, hour-less times.
EIGENE = """\ufeffWEBVTT
Kind: captions
Language: en

NOTE a comment
that spans two lines

1
00:00:01.200 --> 00:00:03.400 align:start position:0%
<v Anna>Hello &amp; welcome</v>

2
00:04.000 --> 00:05.5
<i>second</i> line
and a third
"""
liste = erleben.lies_untertitel(EIGENE)
assert liste == [
    {"start": 1.2, "ende": 3.4, "text": "Hello & welcome"},
    {"start": 4.0, "ende": 5.5, "text": "second line"},
    {"start": 4.0, "ende": 5.5, "text": "and a third"},
], liste

# Automatic captions roll: each cue repeats the line before and carries word timings.
ROLLEND = """WEBVTT

00:00:00.000 --> 00:00:02.000
we<00:00:00.500><c> go</c><00:00:01.000><c> now</c>

00:00:02.000 --> 00:00:02.010
we go now

00:00:02.010 --> 00:00:04.000
we go now
over<00:00:02.500><c> the</c><00:00:03.000><c> hill</c>
"""
assert [e["text"] for e in erleben.lies_untertitel(ROLLEND)] == ["we go now", "over the hill"]

# SRT uses a comma before the milliseconds; Windows line ends; broken cues are skipped.
SRT = "1\r\n00:00:01,000 --> 00:00:02,000\r\nOne\r\n\r\n2\r\nbroken --> line\r\nNo\r\n\r\n3\r\n01:00:00,250 --> 01:00:01,000\r\nLate\r\n"
assert erleben.lies_untertitel(SRT) == [{"start": 1.0, "ende": 2.0, "text": "One"},
                                        {"start": 3600.25, "ende": 3601.0, "text": "Late"}]
assert erleben.lies_untertitel("WEBVTT\n") == []

# yt-dlp metadata tells uploaded from automatic subtitles.
assert erleben.untertitel_art({
    "subtitles": {"en": [{}]},
    "requested_subtitles": {"en": {"ext": "vtt"}, "de": {"ext": "vtt"}, "en-orig": {"ext": "vtt"}},
}) == {"en": "uploaded", "de": "automatic", "en-orig": "automatic"}
assert erleben.untertitel_art({"subtitles": {"eng-US": [{}]},
                               "requested_subtitles": {"eng-US": {"name": "English (ASR)"}}}) == {"eng-US": "automatic"}

ANKER = {"video": {"dauer": 6, "breite": 64, "hoehe": 48, "fps": 25}, "schnitte": [], "szenen": [],
         "schnittrhythmus": {}, "ton": {"woerter": [{"wort": "hallo", "start": 1.3, "ende": 1.6}]}}

with tempfile.TemporaryDirectory() as t:
    t = str(Path(t).resolve())  # tempfile may give a short or symlinked path
    ordner = Path(t)
    # One download call writes video, metadata and subtitles; hole_angaben reads the metadata file.
    info = {"webpage_url": "https://example.com/v", "extractor_key": "Example", "uploader": "anna",
            "track": "Song", "subtitles": {"en": [{}]},
            "requested_subtitles": {"en": {"ext": "vtt"}, "de": {"ext": "vtt"}}}
    aufrufe = []

    def yt_dlp(befehl, **kw):
        aufrufe.append(befehl)
        ziel = Path(befehl[befehl.index("-o") + 1]).parent
        (ziel / "quelle.mp4").write_bytes(b"video")
        (ziel / "quelle.info.json").write_text(json.dumps(info), encoding="utf-8")
        (ziel / "quelle.en.vtt").write_text(EIGENE, encoding="utf-8")
        (ziel / "quelle.de.vtt").write_text("WEBVTT\n\n00:00:01.000 --> 00:00:02.000\nHallo\n", encoding="utf-8")

    erleben.ANGABEN.clear()
    with mock.patch.object(erleben.shutil, "which", return_value="yt-dlp"), \
            mock.patch.object(erleben.subprocess, "run", side_effect=yt_dlp):
        video, aus = erleben.hole_video("https://example.com/v", ordner)
    assert len(aufrufe) == 1, aufrufe
    befehl = aufrufe[0]
    for teil in ("--write-info-json", "--write-subs", "--write-auto-subs", "--sub-langs", "-i"):
        assert teil in befehl, (teil, befehl)
    assert video.name == "quelle.mp4", video
    assert not (aus / "quelle.info.json").exists(), "large metadata file not removed"
    gespeichert = json.loads((aus / "quelle.json").read_text(encoding="utf-8"))
    assert gespeichert["song"] == "Song" and gespeichert["untertitel"] == {"en": "uploaded", "de": "automatic"}
    assert [s for s, _ in erleben.untertitel_dateien(aus)] == ["de", "en"]

    # The report prefers uploaded subtitles, names their source and mentions the others.
    bericht = erleben.schreibe_bericht(video, aus, ANKER, None, None).read_text(encoding="utf-8")
    assert "## Platform subtitles" in bericht, bericht
    teil = bericht.split("## Platform subtitles", 1)[1]
    assert "Language `en`, uploaded by the creator" in teil, teil
    assert '- 0:01.2  "Hello & welcome"  (1.20-3.40 s)' in teil, teil
    assert "Also available: de" in teil, teil
    assert "Whisper's transcript" in teil and "## Text mit Zeiten" in bericht

    # Without uploaded ones, the automatic captions are shown and labelled as such.
    erleben.ANGABEN["untertitel"] = {"en": "automatic", "de": "automatic"}
    (aus / "quelle.en.vtt").unlink()
    ohne = dict(ANKER, ton=None)
    teil = erleben.schreibe_bericht(video, aus, ohne, None, None).read_text(encoding="utf-8")
    assert "Language `de`, generated automatically by the platform" in teil, teil
    assert "No Whisper transcript in this run" in teil, teil

    # No subtitle files: no section.
    (aus / "quelle.de.vtt").unlink()
    assert "Platform subtitles" not in erleben.schreibe_bericht(video, aus, ANKER, None, None).read_text(encoding="utf-8")
    erleben.ANGABEN.clear()

print("ok: platform subtitles")
