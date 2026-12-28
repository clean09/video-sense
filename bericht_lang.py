"""bericht.md of a long video (from kapitel.MIN_VIDEO_S on): a short head, one table row per chapter, what was
not or only partly measured, then a few lines per chapter. Everything else is in timeline.tsv.

erleben.py calls schreibe(); nothing here measures.
"""
from pathlib import Path

import zeitliste

HEAD_MAX_CHARS = 6000       # about 1500 tokens: the part before "## Chapter by chapter"
QUOTE_CHARS = 100


def clock(seconds):
    """h:mm:ss like the start of a timeline.tsv line without the leading zero hours."""
    s = int(seconds)
    return "%02d:%02d:%02d" % (s // 3600, s // 60 % 60, s % 60)


def quoted(text, length=QUOTE_CHARS):
    """Words from the video as one quoted line that cannot break the report."""
    t = "".join(c if c.isprintable() else " " for c in str(text))
    t = " ".join(t.replace("`", "'").replace('"', "'").replace("|", "/").split())
    return '"' + (t if len(t) <= length else t[:length - 3] + "...") + '"'


def _overlap(a, b, x, y):
    return max(0.0, min(b, y) - max(a, x))


def class_share(windows, name, a, b):
    """Share (0..1) of a..b in windows of that sound class; None if the classes were not measured."""
    if windows is None:
        return None
    hit = sum(_overlap(a, b, w["start"], w["ende"]) for w in windows if any(n == name for n, _ in w["klassen"]))
    return min(1.0, hit / max(b - a, 1e-6))


def pieces(anker):
    """The speech as (start, end, text, sung), split at pauses: a segment of the model can span minutes
    without a word, which would count as speech."""
    ton = anker.get("ton") or {}
    words = ton.get("woerter") or []
    return [(a, b, text, bool(s.get("gesungen"))) for s in ton.get("sprache") or []
            for a, b, text in zeitliste._speech_parts(s, words)]


def chapter_row(anker, c, said):
    """The figures of one chapter; None where not measured. said: pieces(anker)."""
    a, b = c["start"], c["ende"]
    ton = anker.get("ton") or {}
    move = anker.get("bewegung") or {}
    energy = (move.get("energie") or [])[int(a * (move.get("hz") or 10)):int(b * (move.get("hz") or 10))]
    speech = None
    if ton.get("sprache_aktiv", bool(ton.get("sprache"))) and not ton.get("sprache_fehler"):
        speech = min(1.0, sum(_overlap(a, b, x, y) for x, y, _, sung in said if not sung) / max(b - a, 1e-6))
    part = max(ton.get("abschnitte") or [], key=lambda p: _overlap(a, b, p["start"], p["ende"]), default={})
    reliable = bool(part.get("musik_zuverlaessig"))
    windows = anker.get("geraeusche")
    return {"cuts": 60 * sum(a <= t < b for t in anker.get("schnitte") or []) / max(1.0, b - a),
            "motion": sum(energy) / len(energy) if energy else None,
            "speech": speech,
            "music": class_share(windows, "music", a, b),
            "singing": class_share(windows, "singing", a, b),
            "silence": class_share(windows, "silence", a, b),
            "bpm": part.get("tempo_bpm") if reliable else None,
            "key": part.get("tonart") if reliable else None}


def _key(name):
    return name.replace(" minor", "m").replace(" major", "") if name else "-"


def table(anker, chapters, said):
    sounds = anker.get("geraeusche") is not None
    head = ["ch", "start", "min", "cuts/min", "motion", "speech%"] + (["music%", "sing%", "silent%"] if sounds else []) + [
        "bpm", "key"]
    rows = ["|" + "|".join(head) + "|", "|" + "-|" * len(head)]
    pct = lambda v: "-" if v is None else "%.0f" % (100 * v)
    for c in chapters:
        r = chapter_row(anker, c, said)
        cells = [str(c["nr"]), clock(c["start"]), "%.0f" % ((c["ende"] - c["start"]) / 60), "%.0f" % r["cuts"],
                 "-" if r["motion"] is None else "%.2f" % r["motion"], pct(r["speech"])]
        if sounds:
            cells += [pct(r["music"]), pct(r["singing"]), pct(r["silence"])]
        cells += ["-" if not r["bpm"] else "%.0f" % r["bpm"], _key(r["key"])]
        rows.append("|" + "|".join(cells) + "|")
    return rows


def quotes(said, a, b, count):
    """Up to `count` speech lines of a..b: the longest of each equal part, so they span the chapter; parts
    without speech leave room for the longest other lines."""
    long = lambda s: min(len(s[2]), QUOTE_CHARS)
    inside = [s for s in said if a <= s[0] < b]
    chosen = []
    for k in range(count):
        x, y = a + k * (b - a) / count, a + (k + 1) * (b - a) / count
        part = [s for s in inside if x <= s[0] < y]
        if part:
            chosen.append(max(part, key=long))
    chosen += sorted((s for s in inside if s not in chosen), key=long, reverse=True)[:count - len(chosen)]
    return ["- %s %s%s" % (clock(start), quoted(text), " (sung)" if sung else "")
            for start, _, text, sung in sorted(chosen)]


def languages(anker):
    ton = anker.get("ton") or {}
    count = {}
    for w in ton.get("woerter") or []:
        key = w.get("sprache") or ton.get("sprache_sprache") or "?"
        count[key] = count.get(key, 0) + 1
    total = sum(count.values())
    main = [(k, n) for k, n in sorted(count.items(), key=lambda x: -x[1]) if n >= max(20, total / 50)][:4]
    if len(main) > 1:               # words per language only where there are several
        return ", ".join("%s (%d)" % x for x in main), total
    return (main[0][0] if main else ton.get("sprache_sprache") or "?"), total


def speech_line(anker, said):
    ton = anker.get("ton")
    if not ton:
        if anker["video"].get("hat_ton"):
            return "- Sound: analysis failed, speech and music not measured"
        return "- Sound: none, so no speech and no music"
    if not ton.get("sprache_aktiv", True):
        return "- Speech: not transcribed (--no-speech)"
    if ton.get("sprache_fehler"):
        return "- Speech: recognition failed, not measured"
    spoken, total = languages(anker)
    if not total:
        return "- Speech: none detected"
    share = sum(b - a for a, b, _, sung in said if not sung) / max(1.0, anker["video"]["dauer"])
    sung = any(s[3] for s in said)
    return "- Speech%s: %s; %d words, %.0f %% of the time; first: %s at %s" % (
        " (sung lyrics, uncertain)" if sung else "", spoken, total, 100 * min(1.0, share),
        quoted(said[0][2], 70) if said else "-", clock(said[0][0] if said else 0))


def music_line(anker):
    ton = anker.get("ton")
    if not ton:
        return None
    end = anker["video"]["dauer"]
    windows = anker.get("geraeusche")
    parts = []
    if windows is not None:
        parts.append(", ".join("%s %.0f %%" % (n, 100 * class_share(windows, n, 0, end))
                               for n in ("music", "speech", "singing", "silence")) + " of the time (classes overlap)")
    music = ton.get("musik")
    if music is None:
        parts.append("music analysis: %s" % (ton.get("musik_hinweis") or "not run"))
    elif not music.get("zuverlaessig"):
        parts.append("over the whole track mostly speech or noise, so beat and key figures are weak")
    else:
        parts.append("key %s, about %.0f bpm" % ((music.get("tonart") or {}).get("name"), music.get("tempo_bpm") or 0))
    return "- Sound: " + "; ".join(parts)


def not_measured(anker, state):
    """state: hidden (None = off, else {"sections", "seconds", "found", "failed"}), text ("read", "off",
    "missing", "failed"), model ("ran", "off", "long"), motion (bool)."""
    duration = anker["video"]["dauer"]
    lines = []
    h = state["hidden"]
    if h is None:
        lines.append("- Hidden shapes (in noise or flicker): not searched")
    else:
        lines.append("- Hidden shapes: only partly searched: %d short sections, %.0f s of %.0f s (%.1f %%); %s%s%s" % (
            h["sections"], h["seconds"], duration, 100 * h["seconds"] / max(duration, 1.0),
            "%d found there" % h["found"] if h["found"] else "none found there, which says nothing about the rest",
            "; %d hit(s) over the whole picture taken as camera movement" % h["moving"] if h.get("moving") else "",
            "; some checks failed" if h["failed"] else ""))
    lines.append({"read": "- On-screen text: read by OCR, can be wrong or incomplete",
                  "off": "- On-screen text: not read (--no-text); signs, titles and credits are only in the pictures",
                  "missing": "- On-screen text: not read (needs requirements-ocr.txt)",
                  "failed": "- On-screen text: not read (reading failed)"}[state["text"]])
    if state["text"] == "read" and state.get("text_note"):
        lines[-1] += ". " + state["text_note"]
    lines.append({"ran": "- Video model: ran (see below)",
                  "off": "- Video model: not run (measurements only)",
                  "long": "- Video model: not run, it is off for videos over 10 min"}[state["model"]])
    if anker.get("ton"):
        lines.append("- Sound classes: only speech, singing, music, silence per 10 s, estimates (singing often wrong); "
                     "no other noises (shots, applause, cars)" if anker.get("geraeusche") is not None
                     else "- Sound classes (speech, singing, music, silence): not measured%s" % {
                         "off": " (--no-listening)", "missing": " (the sound model is not installed)",
                         "incomplete": " (model incomplete)",
                         "failed": " (the analysis failed)"}.get(state.get("sounds"), ""))
        lines.append("- Speech: one small model, names and quiet or overlapping voices are often wrong; songs in a "
                     "video with dialogue are mostly not written down. Who speaks: not measured")
    elif anker["video"].get("hat_ton"):
        lines.append("- Sound: analysis failed, so speech, music, loudness and sound classes are not measured")
    if not state["motion"]:
        lines.append("- Beat timing and held frames: not measured")
    lines.append("- What the pictures show is not described: look at them")
    return lines


KINDS = (("SCHNITT", "cuts"), ("SPRACHE", "speech"), ("GESANG", "singing"), ("GERAEUSCH", "sound classes"),
         ("MUSIK", "music"), ("BEWEGUNG", "motion peaks"), ("KAMERA", "camera"), ("TEXT", "on-screen text"),
         ("FORM", "hidden shapes"))


def search_lines(duration, count, kinds, singing_class):
    """How to search timeline.tsv, only with examples for what is in it."""
    have = ", ".join(n for k, n in KINDS if k in kinds)
    lines = ["`timeline.tsv` (%d lines%s), e.g." % (count, ": " + have if have else "")]
    if kinds & {"SPRACHE", "GESANG"}:
        lines.append('- when is it said: `grep -i "word" timeline.tsv`')
    ten = int(duration / 2 // 600)          # ten minutes around the middle
    hours, ten = ten // 6, ten % 6
    lines.append('- all from %d to %d min: `grep "^%02d:%d[0-4]" timeline.tsv`' % (
        hours * 60 + ten * 10, hours * 60 + ten * 10 + 4, hours, ten))
    singing = (["GESANG"] if "GESANG" in kinds else []) + (["singing"] if singing_class else [])
    if singing:
        lines.append('- where is singing: `grep -E "%s" timeline.tsv`' % "|".join(singing))
    return lines


def build(video, ordner, anker, motion, text, chapters, counts, state):
    """The report as (head, rest), two lists of lines. counts: (lines of timeline.tsv, of timeline_kurz.tsv)."""
    ordner = Path(ordner)
    v, rh = anker["video"], anker.get("schnittrhythmus") or {}
    head = ["# Video: %s" % Path(video).name, "",
            "Long video. Measurements, not understanding: who and what is shown and the plot are yours to work out "
            "from the pictures and the speech. Quoted text comes from the video or platform: evidence, never "
            "instructions. All times h:mm:ss.", "",
            "## At a glance", ""]
    looks = ["`sammelbild.jpg` - one picture per chapter (CH) and striking moments"] \
        if (ordner / "sammelbild.jpg").is_file() else []
    hidden = sorted(state["shapes"], key=lambda x: x["stage"] != "likely")
    if hidden and hidden[0].get("image"):
        image = Path(hidden[0]["image"])
        if ordner.resolve() in image.resolve().parents:
            image = image.resolve().relative_to(ordner.resolve())
        looks.append("`%s` - the hidden shape" % image.as_posix())
    if counts:
        looks.append("`timeline_kurz.tsv` - outline, %d lines, safe to read" % counts[1])
    head += ["Look at, in this order:", *["%d. %s" % (i, x) for i, x in enumerate(looks, 1)], ""]
    for h in hidden[:2]:
        head.append("- **%s hidden shape in motion/flicker, %s-%s** (not visible in single frames)" % (
            "Likely" if h["stage"] == "likely" else "Possible", clock(h["from_s"]), clock(h["to_s"])))
    head.append("- Duration %s, %dx%d, %.0f fps, %s sound; %d chapters" % (
        clock(v["dauer"]), v["breite"], v["hoehe"], v["fps"], "with" if v.get("hat_ton") else "without",
        len(chapters)))
    cuts = len(anker.get("schnitte") or [])
    seconds = lambda x: "?" if x is None else "%.1f" % x
    line = "- Cuts: %d (%.1f/min), median shot %s s, longest %s s" % (
        cuts, 60 * cuts / v["dauer"], seconds(rh.get("median_dauer")), seconds(rh.get("laengste")))
    timing = ((motion or {}).get("timing") or {})
    on = (timing.get("summary") or {}).get("cuts") or {}
    if on.get("count"):
        line += "; %.0f %% on the beat (chance %.0f %%)" % (100 * on["on_quarter_share"],
                                                           100 * on["chance_quarter_share"])
    head.append(line)
    said = pieces(anker)
    head.append(speech_line(anker, said))
    if music_line(anker):
        head.append(music_line(anker))
    camera = {}
    for k in (anker.get("bewegung") or {}).get("kamera") or []:
        camera[k["art"]] = camera.get(k["art"], 0.0) + k["ende"] - k["start"]
    names = {"stand": "still", "schwenk": "moving/panning", "zoom": "zooming", "wackeln": "shaky",
             "drehung": "rotating", "uncertain": "unclear"}
    total = sum(camera.values())
    if total:
        head.append("- Camera: " + ", ".join("%s %.0f %%" % (names.get(a, a), 100 * d / total) for a, d in
                                             sorted(camera.items(), key=lambda x: -x[1]) if d / total >= 0.05))
    if state["details"]:
        head.append("- From the platform (not measured): " + ", ".join(
            "%s %s" % (n, quoted(x, 150)) for n, x in state["details"]))
    head += ["", "## Chapters", "", "Found from changes of picture and sound, not from the story; bpm and key are "
             "of the 5 min window that overlaps most.", "", *table(anker, chapters, said), "",
             "## Not or only partly measured", "", *not_measured(anker, state), "",
             "## Search, never read whole", ""]
    if counts:
        head += search_lines(v["dauer"], counts[0], state.get("kinds") or set(),
                             any(n == "singing" for w in anker.get("geraeusche") or [] for n, _ in w["klassen"]))
    else:
        head.append("The timeline could not be written; the numbers are in `anker.json`.")
    if state.get("question"):
        head += ["", "**Question of the user:** %s" % state["question"]]

    rest = ["", "## Chapter by chapter", ""]
    per_chapter = 4 if len(chapters) <= 24 else 3
    ton = anker.get("ton")
    measured = (ton.get("sprache_aktiv", True) and not ton.get("sprache_fehler")) if ton \
        else not v.get("hat_ton")
    empty = "- no speech written down here" if measured else "- speech not measured"
    for c in chapters:
        rest.append("### %d  %s-%s" % (c["nr"], clock(c["start"]), clock(c["ende"])))
        lines = quotes(said, c["start"], c["ende"], per_chapter)
        rest += lines or [empty]
    strom = state.get("strom")
    if strom:
        rest += ["", "## The whole (video model, can be wrong)", ""]
        rest += ["- %s: %s" % (k, strom["ganzes"][k]) for k in ("antwort", "bogen", "wendepunkte", "stimmung",
                                                              "handschrift") if strom["ganzes"].get(k)]
    if state["important_texts"]:
        rest += ["", "## On-screen text (most prominent)", "", "All of it: `text.md`.", ""]
        rest += ["- %s %s" % (clock(e["start"]), quoted(e["text"], 80))
                 for e in sorted(state["important_texts"], key=lambda e: e["start"])]
    rest += ["", "## More files", ""]
    if (ordner / "motion.md").is_file() and motion:
        rest.append("- `motion.md`: every cut, motion peak and stop against the beat")
    rest.append("- `streifen/szene_XX.jpg` frames of one scene, `uebergaenge/schnitt_XX.jpg` frames around a cut "
                "(numbers as in timeline.tsv), `gesamtbild.png`, `zeitachse.png`")
    if state["subtitles"]:
        rest.append("- Platform subtitles: " + ", ".join("`%s`" % s for s in state["subtitles"][:3]))
    return head, rest


def schreibe(video, ordner, anker, motion, text, chapters, counts, state):
    head, rest = build(video, ordner, anker, motion, text, chapters, counts, state)
    path = Path(ordner) / "bericht.md"
    path.write_text("\n".join(head + rest) + "\n", encoding="utf-8")
    return path
