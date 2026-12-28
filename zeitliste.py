"""One searchable list of everything that was measured, sorted by time.

python zeitliste.py <output folder of a run>     (or: python scripts/run.py timeline <output folder>)

Reads anker.json and, where they exist, motion.json, text.json and cache.json (hidden shapes); what is missing is
left out. Writes into the same folder:

- timeline.tsv        every event, one line each: time, seconds, kind, value, picture. Made to be searched.
- timeline_kurz.tsv   the outline, at most 300 lines: chapters, hidden shapes, some speech of each
                      chapter, long silences, the loudest moment of each chapter, music and tempo changes.
"""
import json
import re
import statistics
import sys
from difflib import SequenceMatcher
from pathlib import Path

import kapitel

MAX_VALUE = 300             # characters per line
MAX_SHORT_LINES = 300       # timeline_kurz.tsv, header included
SPEECH_GAP_S = 3.0          # a pause inside a speech segment that starts a new line
TEXT_GAP_S = 10.0           # the same words again within this time belong to the same line
TEXT_MIN_S = 1.5            # shorter or less certain readings are mostly noise from moving pictures
TEXT_MIN_CONFIDENCE = 0.9
LONG_SILENCE_S = 10.0
NO_SPACES = re.compile("[\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u9fff\uf900-\ufaff]")
HEADER = "# zeit\tsek\tart\twert\tbild\n"
NOTE = ("# Search this file (grep), do not read it whole. sek = seconds, bild = picture in this folder. "
        "MINUTE sums up one minute; level (loudness) and motion are 0-1, cuts/min counts hard cuts. change = difference of picture and sound around a cut (1x = typical; "
        "a new part of the video usually stands out). Speech and on-screen text are read by a model and can "
        "be wrong.\n")


def clock(seconds):
    cs = int(round(seconds * 100))
    return "%02d:%02d:%02d.%02d" % (cs // 360000, cs // 6000 % 60, cs // 100 % 60, cs % 100)


def event(t, kind, value, picture=""):
    return (float(t), kind, " ".join(str(value).split())[:MAX_VALUE], picture)


def load(folder):
    """(anker, motion, text, hidden shapes) of an output folder; all but anker may be empty."""
    folder = Path(folder)

    def read(name):
        try:
            return json.loads((folder / name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    anker = read("anker.json")
    if not anker or "video" not in anker:
        raise FileNotFoundError("no readable anker.json in %s" % folder)
    return anker, read("motion.json"), read("text.json"), (read("cache.json") or {}).get("hidden_info") or []


def _picture(folder, *names):
    for name in names:
        if folder is not None and (Path(folder) / name).is_file():
            return name
    return ""


def cut_events(anker, folder=None):
    cuts = anker.get("schnitte") or []
    ends = list(cuts[1:]) + [anker["video"]["dauer"]]
    change = kapitel.cut_change(anker)
    return [event(t, "SCHNITT", "cut %d, next cut after %.1f s, change %.1fx" % (nr, end - t, change[nr - 1]),
                  _picture(folder, "uebergaenge/schnitt_%02d.jpg" % nr, "streifen/szene_%02d.jpg" % (nr + 1)))
            for nr, (t, end) in enumerate(zip(cuts, ends), 1)]


def _speech_parts(segment, words):
    """(start, end, text) pieces of one segment: split at long pauses and before a line gets too long."""
    inside = [w for w in words if segment["start"] - 0.05 <= w["start"] < segment["ende"]]
    text = segment["text"].strip()
    gaps = any(b["start"] - a["ende"] > SPEECH_GAP_S for a, b in zip(inside, inside[1:]))
    if not gaps and len(text) <= MAX_VALUE - 40:
        return [(segment["start"], segment["ende"], text)]
    if not inside:                                      # no word times: cut the text at spaces
        parts, rest = [], text
        while rest:
            cut = rest.rfind(" ", 0, MAX_VALUE - 40) if len(rest) > MAX_VALUE - 40 else len(rest)
            cut = cut if cut > 0 else MAX_VALUE - 40
            parts.append((segment["start"], segment["ende"], rest[:cut].strip()))
            rest = rest[cut:].strip()
        return parts
    groups = [[inside[0]]]
    for before, word in zip(inside, inside[1:]):
        length = sum(len(w["wort"].strip()) + 1 for w in groups[-1])
        if word["start"] - before["ende"] > SPEECH_GAP_S or length + len(word["wort"]) > MAX_VALUE - 40:
            groups.append([])
        groups[-1].append(word)
    return [(g[0]["start"], g[-1]["ende"], " ".join(w["wort"].strip() for w in g)) for g in groups]


def speech_events(anker):
    ton = anker.get("ton") or {}
    words = ton.get("woerter") or []
    events = []
    for s in ton.get("sprache") or []:
        kind = "GESANG" if s.get("gesungen") else "SPRACHE"
        language = s.get("sprache") or ton.get("sprache_sprache") or "?"
        for start, end, text in _speech_parts(s, words):
            events.append(event(start, kind, 'until %.1f [%s] "%s"' % (end, language, text)))
    return events


def silences(anker, min_s=2.0):
    """[(start, end)] where the sound track is (nearly) silent."""
    loud = (anker.get("ton") or {}).get("lautstaerke") or {}
    values, hz = loud.get("wert") or [], loud.get("hz") or 10
    found, start = [], None
    for i, v in enumerate(list(values) + [1.0]):
        if v < kapitel.SILENT:
            start = i if start is None else start
        elif start is not None:
            if (i - start) / hz >= min_s:
                found.append((start / hz, i / hz))
            start = None
    return found


def sound_events(anker):
    ton = anker.get("ton") or {}
    events = [event(a, "LEISE", "silent until %.1f (%.1f s)" % (b, b - a)) for a, b in silences(anker)]
    beats, last = ton.get("beats") or [], None
    for k in range(int(anker["video"]["dauer"] // 10) + 1):        # tempo per 10 s, only its changes
        inside = [b for b in beats if k * 10 <= b < k * 10 + 10]
        if len(inside) < 6:
            continue
        bpm = 60 / statistics.median(b - a for a, b in zip(inside, inside[1:]))
        if last is None or abs(bpm - last) / last > 0.08:
            events.append(event(inside[0], "TAKT", "about %.0f bpm (beat tracker, can be half or double)" % bpm))
            last = bpm
    music = ton.get("musik") or {}
    key = (music.get("tonart") or {}).get("name")
    for part in music.get("abschnitte") or []:
        events.append(event(part["start"], "MUSIK", "part %s %s until %.1f, %s dB, %s" % (
            part.get("label", ""), part.get("rolle", ""), part.get("ende", 0), part.get("pegel_db"),
            part.get("stimmung", ""))))
    for e in music.get("ereignisse") or []:
        events.append(event(e["zeit_s"], "MUSIK", "%s: %s" % (e.get("typ", ""), e.get("beschreibung", ""))))
    analysed = music.get("dauer_s")
    if analysed:
        if key:
            span = "first %.0f s" % analysed if analysed < anker["video"]["dauer"] - 1 else "whole track"
            events.append(event(0, "MUSIK", "key %s, about %s bpm (%s)" % (
                key, round(music.get("tempo_bpm") or 0), span)))
        if analysed < anker["video"]["dauer"] - 1:
            events.append(event(analysed, "MUSIK", "music analysis ends here: no MUSIK lines after %.0f s" % analysed))
    return events


def picture_events(anker, motion=None):
    move = anker.get("bewegung") or {}
    energy, hz = move.get("energie") or [], move.get("hz") or 10
    events = []
    for i in range(0, len(energy), 10 * hz):                        # strongest moment of every 10 s
        part = energy[i:i + 10 * hz]
        top = max(part)
        if top >= 0.85:
            events.append(event((i + part.index(top)) / hz, "BEWEGUNG", "motion peak %.2f (0-1)" % top))
    joined = []
    for k in move.get("kamera") or []:
        what = (k["art"], k.get("richtung"))
        if joined and joined[-1][2] == what and k["start"] - joined[-1][1] < 0.15:
            joined[-1][1] = k["ende"]
        else:
            joined.append([k["start"], k["ende"], what])
    cadence = (motion or {}).get("cadence") or {}
    for start, end, (art, direction) in joined:
        if art not in ("stand", "uncertain") and end - start >= 1:
            events.append(event(start, "KAMERA", "%s %s until %.1f" % (art, direction or "", end)))
        elif art == "stand" and end - start >= 2 and motion is None:
            events.append(event(start, "STILL", "picture stands until %.1f (%.1f s)" % (end, end - start)))
    for s in cadence.get("stills") or []:
        if s["duration_s"] >= 2:
            events.append(event(s["start_s"], "STILL", "picture stands until %.1f (%.1f s)" % (
                s["start_s"] + s["duration_s"], s["duration_s"])))
    for f in cadence.get("flashes") or []:
        events.append(event(f["time_s"], "BLITZ", "%s, %d frame(s)" % (f.get("kind", "flash"), f.get("frames", 1))))
    return events


def text_events(text):
    """On-screen text once per appearance: unsure and very short readings and half-read pieces of a longer line
    are left out, the same words read again shortly after are joined, and texts that appear within the same
    second share a line."""
    found = []                                                      # [start, end, wording, shown, picture]
    latest = {}
    for e in sorted((text or {}).get("events") or [], key=lambda e: e["start"]):
        wording = " ".join(re.findall(r"\w+", e["text"].lower()))
        if e.get("confidence", 1.0) < TEXT_MIN_CONFIDENCE or e["end"] - e["start"] < TEXT_MIN_S or len(wording) < 3:
            continue
        same = latest.get(wording)
        if same is None:
            for other in reversed(found[-40:]):
                if e["start"] - other[1] <= TEXT_GAP_S and SequenceMatcher(None, wording, other[2]).ratio() >= 0.85:
                    same = other
                    break
        if same is not None and e["start"] - same[1] <= TEXT_GAP_S:
            same[1] = max(same[1], e["end"])
            continue
        found.append([e["start"], e["end"], wording, e["text"], e.get("proof_image") or ""])
        latest[wording] = found[-1]
    lines = []                                                      # [start, end, text, picture]
    for i, (start, end, wording, shown, picture) in enumerate(found):
        if any(len(o[2]) > len(wording) and wording in o[2] and o[0] <= start + 0.5 and o[1] >= end - 0.5
               for o in found[max(0, i - 40):i + 40]):
            continue
        quoted = '"%s"' % " ".join(shown.split())
        last = lines[-1] if lines else None
        if last and start - last[0] <= 1.0 and len(last[2]) + len(quoted) <= MAX_VALUE - 20:
            last[1], last[2] = max(last[1], end), last[2] + " " + quoted
        else:
            lines.append([start, end, quoted, picture])
    return [event(start, "TEXT", "%s until %.1f" % (shown, end), picture) for start, end, shown, picture in lines]


def shape_events(shapes, folder=None):
    events = []
    for s in shapes:
        picture = ""
        if s.get("image") and folder is not None:
            try:
                picture = Path(s["image"]).resolve().relative_to(Path(folder).resolve()).as_posix()
            except (ValueError, OSError):
                picture = s["image"]
        events.append(event(s["from_s"], "FORM", "hidden shape %s until %.1f, scene %s, area x,y,w,h = %s" % (
            s.get("stage", "possible"), s["to_s"], s.get("scene"), s.get("area")), picture))
    return events


def _summary(anker, a, b):
    """Cuts per minute, level, motion and share of speech between a and b seconds, as far as measured."""
    ton = anker.get("ton") or {}
    loud = ton.get("lautstaerke") or {}
    move = anker.get("bewegung") or {}
    parts = ["cuts/min %.0f" % (60 * sum(a <= t < b for t in anker.get("schnitte") or []) / max(1.0, b - a))]
    for label, data, hz in (("level", loud.get("wert"), loud.get("hz")),
                            ("motion", move.get("energie"), move.get("hz"))):
        part = (data or [])[int(a * (hz or 1)):int(b * (hz or 1))]
        if part:
            parts.append("%s %.2f" % (label, sum(part) / len(part)))
    if ton.get("sprache_aktiv", bool(ton.get("sprache"))) and b > a:
        talk = sum(max(0.0, min(b, s["ende"]) - max(a, s["start"]))
                   for s in ton.get("sprache") or [] if not s.get("gesungen"))
        parts.append("speech %.0f %%" % (100 * min(1.0, talk / (b - a))))
    return ", ".join(parts)


def chapter_events(anker, chapters):
    return [event(c["start"], "KAPITEL", "chapter %d until %s (%.0f s): %s; %s" % (
        c["nr"], clock(c["ende"])[:8], c["ende"] - c["start"], _summary(anker, c["start"], c["ende"]),
        c["grund"])) for c in chapters]


def minute_events(anker):
    """One line per minute: answers "how many cuts, how loud" without counting lines."""
    duration = anker["video"]["dauer"]
    events = []
    for a in range(0, int(duration), 60):
        b = min(duration, a + 60)
        events.append(event(a, "MINUTE", "until %.1f, %s" % (b, _summary(anker, a, b))))
    return events


def class_events(anker):
    """Sound classes (geraeusche.py), one line per stretch with the same classes."""
    stretches = []                                                  # [start, end, classes]
    for w in anker.get("geraeusche") or []:
        names = "+".join(sorted(n for n, _ in w["klassen"]))
        if stretches and stretches[-1][2] == names and w["start"] - stretches[-1][1] < 0.01:
            stretches[-1][1] = w["ende"]
        else:
            stretches.append([w["start"], w["ende"], names])
    return [event(a, "GERAEUSCH", "%s until %.1f" % (names, b)) for a, b, names in stretches if names]


def events_of(anker, motion=None, text=None, shapes=(), folder=None, chapters=None):
    chapters = kapitel.finde(anker) if chapters is None else chapters
    events = (chapter_events(anker, chapters) + minute_events(anker) + cut_events(anker, folder) + speech_events(anker)
              + sound_events(anker) + picture_events(anker, motion) + text_events(text)
              + shape_events(shapes, folder) + class_events(anker))
    return sorted(events, key=lambda e: (e[0], e[1] != "KAPITEL", e[1], e[2]))


def _spread(items, count):
    """`count` items spread evenly over the list."""
    if len(items) <= count:
        return items
    return [items[int((i + 0.5) * len(items) / count)] for i in range(max(0, count))]


def _says_something(value):
    """More than a single word in a speech line; scripts without spaces are counted by character."""
    said = value.partition('"')[2].rstrip('"')
    return len(said.split()) >= 2 or len(NO_SPACES.findall(said)) >= 4


SPEECH_PER_PART, MUSIC_LINES = 4, 80      # in the outline
MUSIC_LINES_TALK, TALK_SHARE = 12, 0.15   # fewer music lines where this share of the video is speech
SHORT_NOTE = ("# Outline; timeline.tsv has every event, pictures and end times at the same times: grep there. "
              "Speech is read by a model and can be wrong.\n")


def music_running(anker, t):
    """False where key, parts or tempo at time t would describe speech or noise: the 5 min window is marked
    unreliable, or the sound classes hear no music there. Not measured counts as music."""
    ton = anker.get("ton") or {}
    part = next((p for p in ton.get("abschnitte") or [] if p["start"] <= t < p["ende"]), None)
    if (part or ton.get("musik") or {}).get("musik_zuverlaessig" if part else "zuverlaessig") is False:
        return False
    windows = anker.get("geraeusche")
    if windows is None:
        return True
    return any(w["start"] <= t < w["ende"] and any(n in ("music", "singing") for n, _ in w["klassen"])
               for w in windows)


def _talk_share(anker):
    ton = anker.get("ton") or {}
    words = ton.get("woerter") or []
    said = sum(end - start for s in ton.get("sprache") or [] if not s.get("gesungen")
               for start, end, _ in _speech_parts(s, words))
    return said / max(1.0, anker["video"]["dauer"])


def _shortened(anker, e):
    """An event of the outline without what timeline.tsv already says at the same time."""
    t, kind, value, picture = e
    if kind in ("SPRACHE", "GESANG"):
        value = re.sub(r"^until [\d.]+ ", "", value)
        main = (anker.get("ton") or {}).get("sprache_sprache") or "?"
        value = value.replace("[%s] " % main, "", 1) if value.startswith("[%s] " % main) else value
    elif kind == "KAPITEL":
        value = value.partition(" (")[0]
    elif kind == "PEGEL":
        value = value.replace("loudest moment of this part, ", "loudest here, ").partition(" (")[0]
    elif kind == "TAKT":
        value = value.partition(" (")[0]
    return (t, kind, value, picture if kind == "FORM" else "")


def outline(anker, events, chapters, limit=MAX_SHORT_LINES - 2):
    """The events of timeline_kurz.tsv, at most `limit`: whole kinds in this order, the last one that no
    longer fits is thinned out evenly."""
    duration = anker["video"]["dauer"]
    spans = [(c["start"], c["ende"]) for c in chapters] or [(a, min(duration, a + 300))
                                                           for a in range(0, max(1, int(duration)), 300)]
    speech_starts, loudest = [], []
    loud = (anker.get("ton") or {}).get("lautstaerke") or {}
    for a, b in spans:
        inside = [e for e in events if a <= e[0] < b]
        spoken = [e for e in inside if e[1] in ("SPRACHE", "GESANG")]
        worth = [e for e in spoken if _says_something(e[2])]
        if worth:       # the first one, then some spread over the rest of the part
            speech_starts += [worth[0]] + _spread(worth[1:], SPEECH_PER_PART - 1)
        elif spoken:
            speech_starts.append(spoken[0])
        hz = loud.get("hz") or 10
        part = (loud.get("wert") or [])[int(a * hz):int(b * hz)]
        if part:
            loudest.append(event(a + part.index(max(part)) / hz, "PEGEL", "loudest moment of this part, %.2f "
                               "(1 = loudest of the video)" % max(part)))
    long_silences = [event(a, "LEISE", "silent until %.1f (%.1f s)" % (b, b - a))
                     for a, b in silences(anker, LONG_SILENCE_S)]
    chosen = []
    for group in ([e for e in events if e[1] == "KAPITEL"], [e for e in events if e[1] == "FORM"],
                  speech_starts, long_silences, loudest,
                  _spread([e for e in events if e[1] == "MUSIK" and music_running(anker, e[0])],
                          MUSIC_LINES_TALK if _talk_share(anker) >= TALK_SHARE else MUSIC_LINES),
                  # tempo changes last: there can be hundreds
                  [e for e in events if e[1] == "TAKT" and music_running(anker, e[0])]):
        chosen += _spread(group, limit - len(chosen))
    return sorted(chosen, key=lambda e: (e[0], e[1] != "KAPITEL", e[1], e[2]))


def table(events, note=NOTE):
    return HEADER + note + "".join("%s\t%.2f\t%s\t%s\t%s\n" % (clock(t), t, kind, value, picture)
                                   for t, kind, value, picture in events)


def short_table(anker, events):
    """The outline: whole seconds and short values, every line costs the reader tokens."""
    return HEADER + SHORT_NOTE + "".join("%s\t%d\t%s\t%s\t%s\n" % (clock(t)[:8], t, kind, value, picture)
                                         for t, kind, value, picture in (_shortened(anker, e) for e in events))


def write(folder, **measured):
    """Writes timeline.tsv and timeline_kurz.tsv; returns (all events, events of the outline, chapters).
    measured: motion=, text=, shapes= of this run, used instead of what lies in the folder."""
    anker, motion, text, shapes = load(folder)
    motion, text = measured.get("motion", motion), measured.get("text", text)
    shapes = measured.get("shapes", shapes)
    chapters = kapitel.finde(anker)
    events = events_of(anker, motion, text, shapes, folder, chapters)
    short = outline(anker, events, chapters)
    (Path(folder) / "timeline.tsv").write_bytes(table(events).encode("utf-8"))
    (Path(folder) / "timeline_kurz.tsv").write_bytes(short_table(anker, short).encode("utf-8"))
    return events, short, chapters


def main(argv):
    if len(argv) != 1 or argv[0] in ("-h", "--help"):
        print(__doc__)
        return 0 if argv[:1] in (["-h"], ["--help"]) else 2
    try:
        events, short, chapters = write(argv[0])
    except (OSError, KeyError, TypeError, ValueError) as e:
        print("Error: could not build the timeline: %s" % e, file=sys.stderr)
        return 1
    folder = Path(argv[0]).resolve()
    print("TIMELINE: %s (%d lines, search it)" % (folder / "timeline.tsv", len(events) + 2))
    print("OUTLINE: %s (%d lines, %d chapters)" % (folder / "timeline_kurz.tsv", len(short) + 2, len(chapters)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
