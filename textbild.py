"""Read on-screen text (titles, burned-in subtitles, typography) and list it over time.

    python textbild.py <video> <outdir> [--fps 3]

Writes text.json and text.md. Optional module: needs RapidOCR (requirements-ocr.txt).
If <outdir>/anker.json exists, one extra frame is read right after every cut.
"""
import argparse
import json
import os
import re
import sys
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import cv2
import numpy as np

INSTALL = "python -m pip install -r requirements-ocr.txt"
NOTE = ("OCR can misread, miss or split text, especially decorative, thin, moving or "
        "partly hidden type; very small print is left out. The pictures are authoritative.")
# Long side of the frame given to OCR. 720 px lost thin titles in real reels.
OCR_SIDE = 960
MIN_SCORE = 0.6
# A frame counts as unchanged (previous result is reused) below this share of changed pixels.
UNCHANGED = 0.0015
# Lines lower than this share of the long side (menus of screen recordings, fine print) are
# not recognised: they cost most of the time and drown the text a viewer actually reads.
MIN_HEIGHT = 0.015
# text.md is meant to be read by a model; text.json always holds every event.
MD_ROWS = 120


def load_engine():
    """Return a RapidOCR engine, or None if the optional packages are missing."""
    try:
        import onnxruntime  # noqa: F401  (rapidocr does not depend on it itself)
        from rapidocr import RapidOCR
    except ImportError:
        return None
    return RapidOCR(params={
        "Global.log_level": "error",
        # The default upscales the SHORT side to 736 px, which doubles the runtime.
        "Det.limit_type": "max",
        "Det.limit_side_len": OCR_SIDE,
        "EngineConfig.onnxruntime.intra_op_num_threads": min(6, os.cpu_count() or 1),
    })


def read_cuts(outdir):
    try:
        data = json.loads((Path(outdir) / "anker.json").read_text(encoding="utf-8"))
        return sorted(float(t) for t in data["schnitte"])
    except (OSError, ValueError, KeyError, TypeError):
        return []


def crop_line(frame, quad):
    """Cut a detected line out of the frame and straighten it."""
    width = int(max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[2] - quad[3])))
    height = int(max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2])))
    width, height = max(width, 1), max(height, 1)
    target = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
    matrix = cv2.getPerspectiveTransform(np.float32(quad), target)
    return cv2.warpPerspective(frame, matrix, (width, height), flags=cv2.INTER_CUBIC,
                               borderMode=cv2.BORDER_REPLICATE)


def reuse(cache, gray, rect):
    """The earlier reading of a line that sits at the same place with the same pixels."""
    for entry in cache:
        x0, y0, x1, y1 = entry["rect"]
        if max(abs(a - b) for a, b in zip(rect, entry["rect"])) > 3:
            continue
        difference = cv2.absdiff(gray[y0:y1, x0:x1], entry["patch"])
        if difference.mean() < 6 and np.mean(difference > 40) < 0.01:
            return entry
    return None


def recognise(engine, frame, cache):
    """All text lines of one frame as dicts with relative box [x0, y0, x1, y1].

    cache holds the lines of the frame read before; it is replaced in place. Recognition
    is by far the slowest step, so unchanged lines are not recognised again.
    """
    height, width = frame.shape[:2]
    boxes = engine(frame, use_det=True, use_cls=False, use_rec=False).boxes
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    found, entries = [], []
    for quad in [] if boxes is None else np.float32(boxes):
        x0, y0 = np.clip(quad.min(axis=0), 0, (width, height)).astype(int)
        x1, y1 = np.clip(np.ceil(quad.max(axis=0)), 0, (width, height)).astype(int)
        if x1 <= x0 or y1 <= y0 or y1 - y0 < MIN_HEIGHT * max(width, height):
            continue
        rect = (int(x0), int(y0), int(x1), int(y1))
        entry = reuse(cache, gray, rect)
        if entry is None:
            result = engine(crop_line(frame, quad), use_det=False, use_cls=False, use_rec=True)
            read = result.txts is not None and len(result.txts) > 0
            entry = {"rect": rect, "patch": gray[y0:y1, x0:x1].copy(),
                     "text": " ".join(result.txts[0].split()) if read else "",
                     "score": float(result.scores[0]) if read else 0.0}
        entries.append(entry)
        # Single characters are almost always texture mistaken for text.
        if entry["score"] < MIN_SCORE or len(normalise(entry["text"])) < 2:
            continue
        found.append({"text": entry["text"], "score": entry["score"],
                      "box": [float(x0 / width), float(y0 / height),
                              float(x1 / width), float(y1 / height)],
                      "contrast": float(gray[y0:y1, x0:x1].std())})
    cache[:] = entries
    return found


def sample_video(video, engine, fps, cuts):
    """Read the video once, front to back. Returns (samples, duration, ocr_calls).

    samples is a list of (time, detections).
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video}")
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < video_fps < 1000:
        video_fps = 30.0
    pending_cuts = list(cuts)
    samples, previous_small, detections, cache = [], None, [], []
    index, calls, time, next_sample = 0, 0, -1.0, 0.0
    while cap.grab():
        stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        # Some containers report no usable timestamps: fall back to the frame count.
        time = stamp if stamp > time else max(index / video_fps, time + 1.0 / video_fps)
        index += 1
        half_frame = 0.5 / video_fps
        due = time >= next_sample - half_frame
        # One frame later than the cut, so that a blended cut frame is not the one read.
        after_cut = False
        while pending_cuts and time >= pending_cuts[0] + 1.0 / video_fps - half_frame:
            pending_cuts.pop(0)
            after_cut = True
        if not (due or after_cut):
            continue
        while next_sample - half_frame <= time:
            next_sample += 1.0 / fps
        ok, frame = cap.retrieve()
        if not ok:
            continue
        scale = min(1.0, OCR_SIDE / max(frame.shape[:2]))
        if scale < 1.0:
            frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=1 / 3, fy=1 / 3,
                           interpolation=cv2.INTER_AREA)
        if (previous_small is None or small.shape != previous_small.shape
                or np.mean(cv2.absdiff(small, previous_small) > 24) >= UNCHANGED):
            detections = recognise(engine, frame, cache)
            previous_small = small
            calls += 1
        samples.append((time, detections))
    cap.release()
    if not samples:
        raise ValueError(f"no frames in video: {video}")
    return samples, time + 1.0 / video_fps, calls


def normalise(text):
    return re.sub(r"[\W_]+", "", text.lower())


def words_of(text):
    """The text without a leading speaker label such as "[NAME]:".

    Every subtitle of one speaker starts with it, so it must not make two lines alike.
    """
    return normalise(re.sub(r"^\s*\[[^\]]*\]\s*:?", "", text)) or normalise(text)


def similarity(a, b):
    return SequenceMatcher(None, a, b, autojunk=False).ratio()


def overlap(a, b):
    """Shared area relative to the smaller box (a growing line contains its old box)."""
    width = min(a[2], b[2]) - max(a[0], b[0])
    height = min(a[3], b[3]) - max(a[1], b[1])
    if width <= 0 or height <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return width * height / max(smaller, 1e-9)


def match_value(old, new):
    """How well a detection continues an earlier one. 0 means it does not."""
    a, b = words_of(old["text"]), words_of(new["text"])
    same = similarity(a, b)
    over = overlap(old["box"], new["box"])
    grows = len(b) > len(a) >= 2 and similarity(a, b[:len(a)]) >= 0.9
    if over >= 0.3 and (same >= 0.6 or grows):
        return max(same, 0.8 if grows else 0.0) + over
    # Moving text: nearly identical words, not too far from where they were.
    dx = (new["box"][0] + new["box"][2] - old["box"][0] - old["box"][2]) / 2
    dy = (new["box"][1] + new["box"][3] - old["box"][1] - old["box"][3]) / 2
    if same >= 0.8 and len(a) >= 3 and dx * dx + dy * dy <= 0.3 ** 2:
        return same
    return 0.0


def build_tracks(samples):
    """Merge detections over time. Each track is a list of (sample_index, detection)."""
    tracks, active = [], []
    for i, (_, detections) in enumerate(samples):
        # One missed sample is tolerated (OCR flickers); two end the track.
        active = [t for t in active if i - t[-1][0] <= 2]
        pairs = sorted(((match_value(t[-1][1], d), n, m) for n, t in enumerate(active)
                        for m, d in enumerate(detections)), reverse=True)
        used_tracks, used = set(), set()
        for value, n, m in pairs:
            if value > 0 and n not in used_tracks and m not in used:
                active[n].append((i, detections[m]))
                used_tracks.add(n)
                used.add(m)
        for m, detection in enumerate(detections):
            if m not in used:
                track = [(i, detection)]
                tracks.append(track)
                active.append(track)
    return tracks


def moves(first, last):
    """Both opposite edges shifted the same way (a line that only grows does not count)."""
    for low, high in ((0, 2), (1, 3)):
        a, b = last[low] - first[low], last[high] - first[high]
        if a * b > 0 and min(abs(a), abs(b)) > 0.04:
            return True
    return False


def appearance(observations, at_video_start):
    """How the text shows up: only what the samples support, otherwise "unknown"."""
    if len(observations) < 2:
        return "unknown"
    texts = [o["text"] for o in observations]
    boxes = [o["box"] for o in observations]
    # Steps in which the line got longer while keeping its beginning.
    char_steps = word_steps = 0
    for a, b in zip(texts, texts[1:]):
        na, nb = words_of(a), words_of(b)
        if len(nb) >= len(na) + 2 and similarity(na, nb[:len(na)]) >= 0.9:
            char_steps += 1
            word_steps += len(b.split()) > len(a.split())
    if word_steps >= 2:
        return "word by word"
    if char_steps >= 2:
        return "builds up"
    if moves(boxes[0], boxes[-1]):
        return "moves"
    if at_video_start or char_steps:
        return "unknown"
    contrast = [o["contrast"] for o in observations]
    settled = float(np.median(contrast[min(2, len(contrast) - 1):]))
    still = all(overlap(boxes[0], box) > 0.8 for box in boxes[1:3])
    if len(contrast) >= 3 and still and contrast[0] < 0.7 * settled \
            and contrast[0] < contrast[1] <= contrast[2] * 1.05:
        return "fades in"
    first, second = normalise(texts[0]), normalise(texts[1])
    if still and similarity(first, second) >= 0.9 and contrast[0] >= 0.85 * settled:
        return "at once"
    return "unknown"


def events_from(samples, duration):
    events = []
    for track in build_tracks(samples):
        first, last = track[0][0], track[-1][0]
        observations = [o for _, o in track]
        counts = Counter(o["text"] for o in observations)
        longest = max(len(normalise(o["text"])) for o in observations)
        # Among the (nearly) complete readings take the most frequent, then the surest.
        best = max((o for o in observations if len(normalise(o["text"])) >= 0.85 * longest),
                   key=lambda o: (counts[o["text"]], o["score"]))
        confidence = float(np.mean([o["score"] for o in observations]))
        # A single weak sighting and very short unsure readings are usually noise.
        length = len(normalise(best["text"]))
        if (len(track) == 1 and (confidence < 0.8 or length < 4)) or (length < 4 and confidence < 0.9):
            continue
        # The change happened somewhere between two samples: take the middle.
        start = (samples[first - 1][0] + samples[first][0]) / 2 if first else 0.0
        end = ((samples[last][0] + samples[last + 1][0]) / 2
               if last + 1 < len(samples) else duration)
        event = {"start": round(start, 2), "end": round(end, 2), "text": best["text"],
                 "box": [round(v, 3) for v in best["box"]],
                 "appears": appearance(observations, first == 0),
                 "confidence": round(confidence, 2), "samples": len(track)}
        if moves(observations[0]["box"], observations[-1]["box"]):
            event["box_start"] = [round(v, 3) for v in observations[0]["box"]]
            event["box_end"] = [round(v, 3) for v in observations[-1]["box"]]
        events.append(event)
    events.sort(key=lambda e: (e["start"], e["box"][1], e["box"][0]))
    return events


def position(box):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    row = "top" if y < 1 / 3 else "bottom" if y > 2 / 3 else "middle"
    column = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "center"
    return f"{row} {column}"


def markdown(data):
    lines = ["# On-screen text", "", NOTE, "",
             f"Video length {data['duration']:.1f} s, sampled {data['fps']:g} times per second "
             f"(times are accurate to about {0.5 / data['fps']:.1f} s or worse). "
             "Box = x0,y0,x1,y1 as fractions of the frame (0,0 = top left).", ""]
    if not data["events"]:
        return "\n".join(lines + ["No text found.", ""])
    lines += ["| Time (s) | Position | Box | Appears | Conf. | Text |",
              "|---|---|---|---|---|---|"]
    shown = data["events"]
    if len(shown) > MD_ROWS:
        # Keep what a viewer notices most: large text that stays.
        def weight(e):
            return (e["box"][3] - e["box"][1]) * min(e["end"] - e["start"], 4.0) * e["confidence"]

        keep = {id(e) for e in sorted(shown, key=weight, reverse=True)[:MD_ROWS]}
        shown = [e for e in shown if id(e) in keep]
        lines[-4:-4] = [f"Dense text (screen recording?): the {MD_ROWS} most prominent of "
                        f"{len(data['events'])} events are listed, all are in text.json.", ""]
    for e in shown:
        where, box = position(e["box"]), ",".join(f"{v:.2f}" for v in e["box"])
        if "box_end" in e:
            where = f"{position(e['box_start'])} -> {position(e['box_end'])}"
            box = " -> ".join(",".join(f"{v:.2f}" for v in e[key])
                              for key in ("box_start", "box_end"))
        text = e["text"].replace("|", "\\|")
        lines.append(f"| {e['start']:.1f}-{e['end']:.1f} | {where} | {box} | {e['appears']} "
                     f"| {e['confidence']:.2f} | {text} |")
    return "\n".join(lines + [""])


def textbild(video, outdir, fps=3.0, engine=None):
    """Write text.json and text.md. Returns the data, or None without RapidOCR."""
    if not fps > 0:
        raise ValueError("fps must be positive")
    engine = engine or load_engine()
    if engine is None:
        return None
    outdir = Path(outdir)
    samples, duration, calls = sample_video(video, engine, fps, read_cuts(outdir))
    data = {"note": NOTE, "duration": round(duration, 2), "fps": fps,
            "frames_sampled": len(samples), "ocr_calls": calls,
            "events": events_from(samples, duration)}
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "text.json").write_text(json.dumps(data, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    (outdir / "text.md").write_text(markdown(data), encoding="utf-8")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description="List on-screen text of a video over time.")
    parser.add_argument("video")
    parser.add_argument("outdir")
    parser.add_argument("--fps", type=float, default=3.0, help="OCR samples per second")
    args = parser.parse_args(argv)
    if not args.fps > 0:
        parser.error("--fps must be positive")
    try:
        data = textbild(args.video, args.outdir, args.fps)
    except ValueError as error:
        print(f"textbild: {error}", file=sys.stderr)
        return 1
    if data is None:
        print("textbild: skipped, on-screen text reading needs RapidOCR (optional).\n"
              f"Install with: {INSTALL}")
        return 0
    print(f"textbild: {len(data['events'])} text events, {data['ocr_calls']} OCR calls "
          f"-> {Path(args.outdir) / 'text.md'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
