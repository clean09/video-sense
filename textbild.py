"""Read on-screen text (titles, burned-in subtitles, typography) and list it over time.

    python textbild.py <video> <outdir> [--fps 3] [--budget SECONDS]

Writes text.json, text.md, proof pictures (text_belege/) and a contact sheet of them
(text_uebersicht.jpg). Optional module: needs RapidOCR (requirements-ocr.txt).
If <outdir>/anker.json exists, one extra frame is read right after every cut.

Every text gets a measured guess of its layer: "overlay" (title, subtitle, typography put
on top of the picture), "scene" (sign, poster, screen, clothing) or "unknown".
"""
import argparse
import json
import os
import re
import sys
import threading
import time as clock
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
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
# A source larger than OCR_SIDE is shrunk before detection, which loses small print such as a
# column of lyrics. When a frame shows lettering close to the limit, tiles of the original are
# read at full resolution and lines down to SMALL_HEIGHT are added.
SMALL_TRIGGER, SMALL_HEIGHT, SMALL_MAX = 0.02, 0.009, 0.03
# Screen recordings show dozens of small menu lines per frame; those stay out (and would cost
# minutes), so the tiles are only read in frames with at most this many detected lines.
SMALL_MAX_LINES = 10
TILE_OVERLAP = 200
# Videos up to LONG_S are read completely. Longer ones may take BUDGET_S. When that would run
# over, small print is read only every SMALL_EVERY seconds (and after cuts), the lines found
# last are kept in between, and the rest of the video is sampled further apart (at least every
# MAX_EVERY seconds); text.json says which ranges ("coarse").
LONG_S = 2100.0
BUDGET_S = 600.0
MAX_EVERY = 30.0
SMALL_EVERY = 2.0
# Share of the budget for reading; the rest is left for the proof pictures.
SAMPLING_SHARE = 0.75
# Should the reading share run out early, the rest of the video is spread evenly over this share
# of the budget (taken from the proof pictures) instead of being sampled every MAX_EVERY seconds.
OVERRUN_SHARE = 0.1
# Frames detected at the same time. Each needs about 100 MB while it runs (measured, 12 cores).
DETECT_AT_ONCE = 2
# Samples before the speed of this machine is trusted.
PACE_AFTER = 60
# Further apart than this, "fades in" and "at once" cannot be told from the samples.
FINE_STEP = 0.5
# text.md is meant to be read by a model; text.json always holds every event.
MD_ROWS = 120
LAYER_NOTE = ("Layer is a measured guess. Check the proof image: the box marks exactly where "
              "the text is.")
PROOF_DIR, OVERVIEW = "text_belege", "text_uebersicht.jpg"
PROOF_SIDE, CELL_SIDE = 640, 256
# The contact sheet is only a glance; every text has its own proof picture anyway.
MAX_CELLS = 40
# Space between the lettering and the outline drawn around it (pixels of the proof picture).
BOX_PAD = 5
# BGR: turquoise, orange, magenta.
COLOURS = {"overlay": (208, 224, 64), "scene": (0, 140, 255), "unknown": (255, 0, 255)}
# Motion is measured with optical flow on a small picture between a sampled frame and the
# frame about FLOW_GAP seconds later.
FLOW_SIDE, FLOW_GAP = 480, 0.1
# Background shift (pixels of the small picture) from which it counts as moving.
FLOW_MOVING = 1.2
# Degrees between upper and lower edge of a line from which it counts as seen at an angle.
PERSPECTIVE = 7


def load_engine(threads=None):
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
        "EngineConfig.onnxruntime.intra_op_num_threads": threads or min(6, os.cpu_count() or 1),
    })


def parallel_plan(cores):
    """(workers, threads of each): many narrow engines read far faster than one wide one."""
    if cores < 4:
        return 1, max(cores, 1)
    return min(6, cores // 2), 2


def stop_spinning(stage):
    """Threads of one engine must not busy-wait while the other engines need the cores.

    RapidOCR has no setting for it, so the session is opened again. Only speed is at stake:
    with another version of RapidOCR the session simply stays as it is.
    """
    try:
        from onnxruntime import InferenceSession
        session = stage.session.session
        options = session.get_session_options()
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        stage.session.session = InferenceSession(session._model_path, options,
                                                 providers=session.get_providers())
    except (ImportError, AttributeError):
        pass


class Engines:
    """One engine for detecting and one for recognising, each used by many threads at once.

    Two, because RapidOCR keeps the settings of a call on the object itself.
    """

    def __init__(self, threads, det_threads):
        self.det, self.rec = load_engine(det_threads), load_engine(threads)
        for engine, load, stage in ((self.det, "_load_det_model", "text_det"),
                                    (self.rec, "_load_rec_model", "text_rec")):
            if hasattr(engine, load):
                getattr(engine, load)()
                stop_spinning(getattr(engine, stage))

    def __call__(self, image, **kwargs):
        return (self.det if kwargs.get("use_det", True) else self.rec)(image, **kwargs)


def detect(engine, frame):
    return engine(frame, use_det=True, use_cls=False, use_rec=False).boxes


def extent(quad, width, height):
    """The upright rectangle (x0, y0, x1, y1) around a detected line, inside the frame."""
    x0, y0 = np.clip(quad.min(axis=0), 0, (width, height)).astype(int)
    x1, y1 = np.clip(np.ceil(quad.max(axis=0)), 0, (width, height)).astype(int)
    return int(x0), int(y0), int(x1), int(y1)


def cut_tiles(frame):
    """Overlapping pieces of the full-resolution frame as (left, top, picture)."""
    height, width = frame.shape[:2]
    return [(left, top, frame[top:top + OCR_SIDE, left:left + OCR_SIDE])
            for top in tile_starts(height) for left in tile_starts(width)]


def detect_frame(engine, frame, original, read_tiles=True):
    """All detecting one sample needs: (boxes, boxes of each tile or None, small print?).

    original is the unshrunk frame, or None if the frame was not shrunk. The last value says
    whether the frame shows lettering small enough to read the tiles.
    """
    boxes = detect(engine, frame)
    if original is None or boxes is None:
        return boxes, None, False
    height, width = frame.shape[:2]
    heights = []
    for quad in np.float32(boxes):
        _, y0, _, y1 = extent(quad, width, height)
        heights.append((y1 - y0) / max(width, height))
    if len(heights) > SMALL_MAX_LINES or not any(h < SMALL_TRIGGER for h in heights):
        return boxes, None, False
    if not read_tiles:
        return boxes, None, True
    return boxes, [detect(engine, tile) for _, _, tile in cut_tiles(original)], True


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


def envelope_angle(columns, rows, height):
    """Slope (degrees) of one edge of the lettering, or None if it is not a straight line."""
    step = max(1, len(columns) // 60)
    x, y = columns[::step].astype(float), rows[::step].astype(float)
    i, j = np.triu_indices(len(x), 1)
    far = x[j] - x[i] > (x[-1] - x[0]) / 4
    if far.sum() < 20:
        return None
    slope = np.median((y[j] - y[i])[far] / (x[j] - x[i])[far])
    rest = y - slope * x
    if np.mean(np.abs(rest - np.median(rest)) <= 0.1 * height) < 0.6:
        return None
    return float(np.degrees(np.arctan(slope)))


def convergence(crop):
    """Degrees between the upper and lower edge of the lettering (perspective).

    The detector only returns rotated rectangles, so this is measured in the pixels.
    0 if the line is too short or the edges are not clear enough to tell.
    """
    height, width = crop.shape[:2]
    if height < 12 or width < 3 * height:
        return 0.0
    ink = cv2.threshold(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), 0, 1,
                        cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
    # The lettering is the class that is rare along the border.
    if np.concatenate((ink[0], ink[-1], ink[:, 0], ink[:, -1])).mean() > 0.5:
        ink = 1 - ink
    columns = np.flatnonzero(ink.any(axis=0))
    if len(columns) < 2 * height:
        return 0.0
    top = envelope_angle(columns, ink.argmax(axis=0)[columns], height)
    bottom = envelope_angle(columns, height - 1 - ink[::-1].argmax(axis=0)[columns], height)
    return 0.0 if top is None or bottom is None else abs(top - bottom)


def flow_picture(frame):
    scale = min(1.0, FLOW_SIDE / max(frame.shape[:2]))
    return cv2.cvtColor(cv2.resize(frame, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)


def box_shift(before, after, rect, reach):
    """Where the content of a box went: (dx, dy), or None if it cannot be found again."""
    x0, y0, x1, y1 = rect
    height, width = before.shape
    left, top = max(x0 - reach, 0), max(y0 - reach, 0)
    patch = before[y0:y1, x0:x1]
    window = after[top:min(y1 + reach, height), left:min(x1 + reach, width)]
    if min(patch.shape) < 4 or patch.std() < 8:
        return None
    scores = cv2.matchTemplate(window, patch, cv2.TM_CCOEFF_NORMED)
    _, best, _, (x, y) = cv2.minMaxLoc(scores)
    if not best >= 0.7:
        return None

    def peak(values, i):
        """Position of the maximum between the pixels (parabola through three values)."""
        if not 0 < i < len(values) - 1:
            return float(i)
        a, b, c = values[i - 1:i + 2]
        return i + (0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c else 0.0)

    return np.array((left + peak(scores[y], x) - x0, top + peak(scores[:, x], y) - y0))


def measure_motion(before, after, detections, flow_engine):
    """Set detection["motion"] to "fixed" (stands still while its surroundings move) or
    "with background"; leave it unset if neither can be told.

    The background shift comes from optical flow around the box; the text itself is searched
    again as a patch, because flow smears thin lettering into its surroundings.
    """
    if min(before.shape) < 48 or cv2.absdiff(before, after).mean() > 40:
        return
    flow = flow_engine.calc(before, after, None)
    background = cv2.magnitude(cv2.Sobel(before, cv2.CV_32F, 1, 0),
                               cv2.Sobel(before, cv2.CV_32F, 0, 1)) > 80
    height, width = before.shape
    rects = [(np.array(d["box"]) * (width, height, width, height)).astype(int)
             for d in detections]
    for x0, y0, x1, y1 in rects:
        background[y0:y1 + 1, x0:x1 + 1] = False
    for detection, rect in zip(detections, rects):
        x0, y0, x1, y1 = rect
        pad = max(y1 - y0, 12)
        around = (slice(max(y0 - pad, 0), y1 + pad), slice(max(x0 - pad, 0), x1 + pad))
        outside = flow[around][background[around]]
        # A background needs texture on two sides; a single neighbour (a logo) is not one.
        sides = (background[max(y0 - pad, 0):y0, x0:x1], background[y1 + 1:y1 + pad, x0:x1],
                 background[y0:y1, max(x0 - pad, 0):x0], background[y0:y1, x1 + 1:x1 + pad])
        if len(outside) < 40 or sum(int(side.sum()) >= 10 for side in sides) < 2:
            continue
        shift = np.median(outside, axis=0)
        speed = float(np.linalg.norm(shift))
        if speed < FLOW_MOVING:
            continue
        own = box_shift(before, after, rect, int(speed) + 6)
        if own is None:
            continue
        if np.linalg.norm(own) < 0.35 * speed:
            detection["motion"] = "fixed"
        elif np.linalg.norm(own - shift) < 0.35 * speed:
            detection["motion"] = "with background"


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


def recognise(engine, frame, cache, min_height=MIN_HEIGHT, boxes=None,
              readers=None):
    """All text lines of one frame as dicts with relative box [x0, y0, x1, y1].

    cache holds the lines of the frame read before; it is replaced in place. Recognition
    by far the slowest step, so unchanged lines are not recognised again.
    min_height is relative to the long side; boxes are those of detect() if already there.
    """
    height, width = frame.shape[:2]
    if boxes is None:
        boxes = detect(engine, frame)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    lines = []
    for quad in [] if boxes is None else np.float32(boxes):
        x0, y0, x1, y1 = extent(quad, width, height)
        if x1 <= x0 or y1 <= y0 or y1 - y0 < min_height * max(width, height):
            continue
        rect = (x0, y0, x1, y1)
        entry, crop, reading = reuse(cache, gray, rect), None, None
        if entry is None:
            crop = crop_line(frame, quad)
            if readers:
                reading = readers.submit(engine, crop, use_det=False, use_cls=False,
                                         use_rec=True)
        lines.append((quad, rect, entry, crop, reading))
    found, entries = [], []
    for quad, rect, entry, crop, reading in lines:
        x0, y0, x1, y1 = rect
        if entry is None:
            result = (reading.result() if reading
                      else engine(crop, use_det=False, use_cls=False, use_rec=True))
            read = result.txts is not None and len(result.txts) > 0
            entry = {"rect": rect, "patch": gray[y0:y1, x0:x1].copy(),
                     "text": " ".join(result.txts[0].split()) if read else "",
                     "score": float(result.scores[0]) if read else 0.0,
                     "converge": convergence(crop)}
        entries.append(entry)
        # Single characters are almost always texture mistaken for text.
        if entry["score"] < MIN_SCORE or len(normalise(entry["text"])) < 2:
            continue
        found.append({"text": entry["text"], "score": entry["score"],
                      "box": [float(x0 / width), float(y0 / height),
                              float(x1 / width), float(y1 / height)],
                      "contrast": float(gray[y0:y1, x0:x1].std()),
                      "quad": [[float(x / width), float(y / height)] for x, y in quad],
                      "tilt": float(np.degrees(np.arctan2(*(quad[1] - quad[0])[::-1]))),
                      "converge": entry["converge"]})
    cache[:] = entries
    return found


def tile_starts(length, size=OCR_SIDE, overlap=TILE_OVERLAP):
    """Left (or top) edges of overlapping tiles that cover length; the last one ends at length."""
    if length <= size:
        return [0]
    count = 1 + -(-(length - size) // (size - overlap))
    return [round(i * (length - size) / (count - 1)) for i in range(count)]


def small_print(engine, frame, caches, found, boxes=None,
                readers=None):
    """Lines of the full-resolution frame that the shrunk picture did not give (small print).

    caches holds one recognition cache per tile; found are the lines already read, boxes the
    detected boxes of each tile if already there.
    """
    height, width = frame.shape[:2]
    long_side = max(width, height)
    added = []
    for n, (left, top, tile) in enumerate(cut_tiles(frame)):
        th, tw = tile.shape[:2]
        for d in recognise(engine, tile, caches.setdefault((left, top), []),
                           min_height=SMALL_HEIGHT * long_side / max(tw, th),
                           boxes=None if boxes is None else boxes[n],
                           readers=readers):
            box = [(left + d["box"][0] * tw) / width, (top + d["box"][1] * th) / height,
                   (left + d["box"][2] * tw) / width, (top + d["box"][3] * th) / height]
            if (box[3] - box[1]) * height > SMALL_MAX * long_side:
                continue
            d["quad"] = [[(left + x * tw) / width, (top + y * th) / height] for x, y in d["quad"]]
            d["box"] = box
            same = [o for o in found + added if overlap(o["box"], box) > 0.5]
            if not same:
                added.append(d)
            elif (all(o in added for o in same)
                  and len(d["text"]) > max(len(o["text"]) for o in same)):
                # The same line cut by the edge of the neighbouring tile: keep the longer piece.
                added = [o for o in added if o not in same] + [d]
    return added


def video_length(cap, video_fps):
    """Length in seconds as the container states it; 0 if it does not."""
    frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    return frames / video_fps if 0 < frames < 1e9 else 0.0


def pace(step, elapsed, samples, left_s, budget_s, length_s):
    """Seconds between two samples so that the rest of the video fits into the budget."""
    if samples < PACE_AFTER or left_s <= 0:
        return step
    left_budget = max(budget_s * SAMPLING_SHARE - elapsed,
                      budget_s * OVERRUN_SHARE * left_s / max(length_s, left_s))
    needed = elapsed / samples * left_s / left_budget
    return min(max(step, needed), max(step, MAX_EVERY))


def note_step(coarse, start, every, step):
    """Keep the ranges of the video that are sampled further apart than asked for."""
    if every <= step * 1.01:
        return
    last = coarse[-1] if coarse else None
    if last and start - last["end"] <= 2 * every and 0.75 < every / last["every_s"] < 1.33:
        last["end"] = round(start + every, 1)
    else:
        coarse.append({"start": round(start, 1), "end": round(start + every, 1),
                       "every_s": round(every, 1)})


def sample_video(video, engine, fps, cuts, workers=1, budget_s=None, coarse=None, thinned=None):
    """Read the video once, front to back. Returns (samples, duration, ocr_calls).

    samples is a list of (time, detections). budget_s None means BUDGET_S for videos longer
    than LONG_S and no limit otherwise. coarse collects the ranges that were sampled further
    apart than 1/fps because the budget ran short, thinned the time from which small print was
    read less often.
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video}")
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < video_fps < 1000:
        video_fps = 30.0
    length = video_length(cap, video_fps)
    if budget_s is None:
        budget_s = BUDGET_S if length > LONG_S else 0.0
    # small_known: small_found belongs to the shot and lettering on screen now.
    small_every, small_known, small_found, small_time = 0.0, False, [], -1e9
    new_shot = False
    thinned = [] if thinned is None else thinned
    wanted = 1.0 / fps
    step, started = wanted, clock.monotonic()
    coarse = [] if coarse is None else coarse
    pending_cuts = list(cuts)
    samples, previous_small, detections, cache = [], None, [], []
    tile_caches = {}
    flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    gap, waiting = max(1, round(FLOW_GAP * video_fps)), None
    index, calls, time, next_sample, last_read = 0, 0, -1.0, 0.0, -1e9
    # Frames that are being detected but not yet put together, oldest first.
    detectors = min(DETECT_AT_ONCE, workers)
    queue, ahead = deque(), 2 * detectors
    # Times of the frames with lettering small enough for the tiles.
    small_times = []

    def finish(item):
        nonlocal detections, small_found, small_known
        if item["cut"]:
            small_found, small_known = [], False
        if item["found"] is not None:
            boxes, tiles, small = item["found"].result()
            if small:
                small_times.append(item["time"])
            detections = recognise(engine, item["frame"], cache,
                                   boxes=[] if boxes is None else boxes,
                                   readers=readers)
            if small and tiles is None and not small_known:
                # New shot or small print just appeared: nothing to keep, read the tiles now.
                tiles = list(pool.map(lambda t: detect(engine, t[2]),
                                      cut_tiles(item["original"])))
            if tiles is not None:
                small_found = small_print(engine, item["original"], tile_caches, detections,
                                          boxes=[[] if t is None else t for t in tiles],
                                          readers=readers)
                detections = detections + small_found
            elif small:
                detections = detections + [d for d in small_found if all(
                    overlap(o["box"], d["box"]) <= 0.5 for o in detections)]
            else:
                small_found = []
            small_known = small
        thumb = item["thumb"]
        copies = [dict(d, thumb=thumb) for d in detections]
        samples.append((item["time"], copies))
        if copies and item["after"] is not None:
            measure_motion(item["before"], item["after"], copies, flow_engine)

    # Detecting runs ahead of the decoding; the lines of one frame are recognised side by side.
    # A single worker does both in turn: one engine must not do two things at once.
    with ThreadPoolExecutor(max_workers=detectors) as pool, \
            ThreadPoolExecutor(max_workers=workers) as others:
        readers = pool if workers == 1 else others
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
            if after_cut:
                waiting = None  # no motion measurement across a cut
                # Sampled further apart, a cut just after a sample is not worth another one.
                new_shot = True
                after_cut = step <= wanted or time - last_read >= step / 2
            partner = waiting is not None and index >= waiting[0]
            if not (due or after_cut or partner):
                continue
            ok, frame = cap.retrieve()
            if not ok:
                continue
            if partner:
                waiting[1]["after"] = flow_picture(frame)
                waiting = None
            if not (due or after_cut):
                continue
            if budget_s:
                step = pace(wanted, clock.monotonic() - started, len(samples), length - time,
                            budget_s, length)
                note_step(coarse, time, step, wanted)
                if step > wanted * 1.01 and not small_every:
                    small_every = SMALL_EVERY
                    thinned.append(round(time, 1))
            while next_sample - half_frame <= time:
                next_sample += step
            last_read = time
            original = frame
            scale = min(1.0, OCR_SIDE / max(frame.shape[:2]))
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), None, fx=1 / 3,
                               fy=1 / 3, interpolation=cv2.INTER_AREA)
            item = {"time": time, "found": None, "cut": False, "frame": None, "original": None,
                    "after": None, "before": flow_picture(frame),
                    "thumb": cv2.resize(small, (32, 32), interpolation=cv2.INTER_AREA)}
            if (previous_small is None or small.shape != previous_small.shape
                    or np.mean(cv2.absdiff(small, previous_small) > 24) >= UNCHANGED):
                original = original if scale < 1.0 else None
                read_tiles = time - small_time >= small_every - half_frame
                if read_tiles:
                    small_time = time
                item.update(found=pool.submit(detect_frame, engine, frame, original, read_tiles),
                            frame=frame, original=original, cut=new_shot)
                new_shot = False
                previous_small = small
                calls += 1
            queue.append(item)
            waiting = (index + gap, item)
            while len(queue) > ahead:
                finish(queue.popleft())
        while queue:
            finish(queue.popleft())
    cap.release()
    if not samples:
        raise ValueError(f"no frames in video: {video}")
    end = time + 1.0 / video_fps
    if thinned and not any(t >= thinned[0] - 0.05 for t in small_times):
        thinned.clear()  # no small print from then on: nothing was read less often
    for part in coarse:
        part["end"] = min(part["end"], round(end, 1))
    return samples, end, calls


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
        # The proof picture: a sample with the (nearly) complete text, closest to the middle.
        middle = (start + end) / 2
        index, shown = min(((i, o) for i, o in track
                            if len(normalise(o["text"])) >= 0.85 * longest),
                           key=lambda pair: abs(samples[pair[0]][0] - middle))
        event = {"start": round(start, 2), "end": round(end, 2), "text": best["text"],
                 "box": [round(v, 3) for v in shown["box"]],
                 "frame_time_s": round(samples[index][0], 3),
                 "_track": [(samples[i][0], o) for i, o in track],
                 "appears": appearance(observations, first == 0),
                 "confidence": round(confidence, 2), "samples": len(track)}
        if "quad" in shown:
            event["quad"] = [[round(v, 3) for v in point] for point in shown["quad"]]
        if moves(observations[0]["box"], observations[-1]["box"]):
            event["box_start"] = [round(v, 3) for v in observations[0]["box"]]
            event["box_end"] = [round(v, 3) for v in observations[-1]["box"]]
        events.append(event)
    events.sort(key=lambda e: (e["start"], e["box"][1], e["box"][0]))
    return events


def forget_fine_detail(events, coarse):
    """Samples far apart cannot tell how a text came in."""
    for part in coarse:
        for event in events:
            if (part["every_s"] > FINE_STEP and event["appears"] in ("fades in", "at once")
                    and part["start"] - part["every_s"] <= event["start"] <= part["end"]):
                event["appears"] = "unknown"


def in_subtitle_zone(box):
    return (box[1] + box[3]) / 2 > 0.8 and 0.35 < (box[0] + box[2]) / 2 < 0.65


def usual_lane(events):
    """Events in the line where this video keeps putting text (usually the subtitles)."""
    if not events:
        return set()
    # Vectorised: a long video has tens of thousands of events, each compared with each.
    # The sums are written in this order so that values exactly on a limit round as before.
    x0, y0, x1, y1 = np.array([e["box"] for e in events], float).T
    height = y1 - y0

    def same_line(i):
        return ((np.abs(y0[i] + y1[i] - y0 - y1) / 2 <= 0.025)
                & (np.abs(height[i] - height) <= 0.25 * np.maximum(height[i], height))
                & (np.abs(x0[i] + x1[i] - x0 - x1) / 2 <= 0.08))

    sizes = [int(same_line(i).sum()) for i in range(len(events))]
    # The largest lane with enough different wordings; the first one among equally large.
    for i in sorted(range(len(events)), key=lambda i: -sizes[i]):
        lane = [events[j] for j in np.flatnonzero(same_line(i))]
        if len({words_of(e["text"]) for e in lane}) >= 4:
            return {id(e) for e in lane}
    return set()


def crosses_cut(track, cut):
    """The same text stays at the same place while the picture behind it is replaced."""
    before = [o for t, o in track if t < cut]
    after = [o for t, o in track if t > cut + 0.02]
    if not before or not after or "thumb" not in before[-1]:
        return False
    a, b = before[-1], after[0]
    return (overlap(a["box"], b["box"]) > 0.85
            and cv2.absdiff(a["thumb"], b["thumb"]).mean() > 20)


def judge(event, cuts, lane):
    """Layer of one event from the measurements: (layer, confidence, reasons)."""
    track = event["_track"]
    observations = [o for _, o in track]
    evidence = []  # (weight, reason); positive speaks for overlay, negative for scene

    motion = Counter(o["motion"] for o in observations if "motion" in o)
    fixed, carried = motion["fixed"], motion["with background"]
    if fixed != carried:
        weight = 2.0 if abs(fixed - carried) >= 2 else 1.0
        evidence.append((weight, "stays put while the background moves") if fixed > carried
                        else (-weight, "moves together with the background"))

    if any(event["start"] + 0.2 < c < event["end"] - 0.2 and crosses_cut(track, c)
           for c in cuts):
        evidence.append((2.0, "stays unchanged across a cut"))
    elif any(abs(event["end"] - c) <= 0.25 for c in cuts):
        evidence.append((-0.5, "disappears at a cut (weak hint)"))

    converge = float(np.median([o.get("converge", 0.0) for o in observations]))
    tilts = [abs(o["tilt"]) for o in observations if "tilt" in o]
    tilt = float(np.median(tilts)) if tilts else None
    if converge > PERSPECTIVE:
        evidence.append((-2.0, "lettering is distorted in perspective"))
    elif tilt is not None and tilt > 4:
        evidence.append((-1.0, "lettering is tilted"))

    if event["appears"] == "word by word":
        evidence.append((1.5, "appears word by word"))
    elif event["appears"] == "builds up":
        evidence.append((1.5, "builds up letter by letter"))
    elif event["appears"] == "fades in":
        evidence.append((1.0, "fades in"))
    if id(event) in lane:
        evidence.append((1.5, "in the line where this video keeps putting text"))
    if in_subtitle_zone(event["box"]):
        evidence.append((0.5, "in the usual subtitle zone (weak hint)"))
    if tilt is not None and tilt < 1.5 and not any(w <= -1 for w, _ in evidence):
        evidence.append((0.25, "level and undistorted (weak hint)"))

    score = sum(w for w, _ in evidence)
    for_scene = -sum(w for w, _ in evidence if w <= -1)
    for_overlay = sum(w for w, _ in evidence if w >= 1)
    reasons = [r for _, r in evidence]
    if lane and id(event) not in lane:
        reasons.append("not where the text of this video usually is")
    if min(for_scene, for_overlay) >= 1.5:
        return "unknown", 0.0, reasons + ["measurements contradict each other"]
    if abs(score) < 1.5:
        return "unknown", 0.0, reasons or ["nothing measurable"]
    # Moving with the background and being tilted also happens to animated typography, where
    # the whole composition moves. Only perspective tells that the text is part of the world.
    if score < 0 and converge <= PERSPECTIVE:
        return "unknown", 0.0, reasons + ["no perspective: could also be animated typography"]
    confidence = 0.45 + 0.1 * abs(score) - 0.1 * min(for_scene, for_overlay)
    return ("overlay" if score > 0 else "scene"), round(min(0.9, confidence), 2), reasons


def add_layers(events, cuts):
    lane = usual_lane(events)
    for number, event in enumerate(events, 1):
        layer, confidence, reasons = judge(event, cuts, lane)
        event.update(id=number, layer=layer, layer_confidence=confidence,
                     layer_reasons=reasons)
    for event in events:
        del event["_track"]


def save_jpg(path, picture, quality=70):
    # cv2.imwrite fails silently on paths with umlauts or other non-ASCII characters.
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f"cannot encode picture: {path}")
    path.write_bytes(data.tobytes())


def shrink(picture, side):
    scale = min(1.0, side / max(picture.shape[:2]))
    return cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def padded(quad):
    """The corners (top left, top right, bottom right, bottom left) moved outwards."""
    across, down = quad[1] - quad[0], quad[3] - quad[0]
    across = across / max(np.linalg.norm(across), 1e-9)
    down = down / max(np.linalg.norm(down), 1e-9)
    signs = ((-1, -1), (1, -1), (1, 1), (-1, 1))
    return np.int32(np.round([p + BOX_PAD * (x * across + y * down)
                              for p, (x, y) in zip(quad, signs)]))


def label_place(rect, w, h, taken, width, height):
    """Top left corner for a number next to its box that covers as little text as possible."""
    x0, y0, x1, y1 = rect
    places = [(x0, y0 - h - 2), (x0, y1 + 3), (x0 - w - 3, y0), (x1 + 3, y0),
              (x1 - w, y0 - h - 2), (x1 - w, y1 + 3)]
    places = [(int(np.clip(x, 0, max(width - w, 0))), int(np.clip(y, 0, max(height - h, 0))))
              for x, y in places]

    def covered(place):
        x, y = place
        return sum(max(min(x + w, c) - max(x, a), 0) * max(min(y + h, d) - max(y, b), 0)
                   for a, b, c, d in taken)

    return min(places, key=covered)


def mark(frame, events):
    """The frame with the box of each event and its number."""
    picture = frame.copy()
    height, width = picture.shape[:2]
    quads = [padded(np.array(e["quad"]) * (width, height)) for e in events]
    # A dark rim keeps the coloured outline visible on any background.
    for event, quad in zip(events, quads):
        cv2.polylines(picture, [quad], True, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.polylines(picture, [quad], True, COLOURS[event["layer"]], 2, cv2.LINE_AA)
    rects = [(*quad.min(axis=0), *quad.max(axis=0)) for quad in quads]
    taken = list(rects)
    for event, rect in zip(events, rects):
        label = str(event["id"])
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        w, h = w + 6, h + 8
        x, y = label_place(rect, w, h, taken, width, height)
        taken.append((x, y, x + w, y + h))
        cv2.rectangle(picture, (x, y), (x + w, y + h), COLOURS[event["layer"]], -1)
        cv2.putText(picture, label, (x + 3, y + h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0), 2, cv2.LINE_AA)
    return picture


def prominence(event):
    """Large text that stays is what a viewer notices most."""
    return ((event["box"][3] - event["box"][1]) * min(event["end"] - event["start"], 4.0)
            * event["confidence"])


def overview(cells):
    """Grid of the marked frames; cells is a list of (picture, caption)."""
    cell_h = max(p.shape[0] for p, _ in cells)
    cell_w = max(max(p.shape[1] for p, _ in cells), 190)
    columns = min(len(cells), max(3, CELL_SIDE * 5 // cell_w))
    rows = (len(cells) + columns - 1) // columns
    sheet = np.full((rows * (cell_h + 24), columns * (cell_w + 6), 3), 24, np.uint8)
    for n, (picture, caption) in enumerate(cells):
        x, y = n % columns * (cell_w + 6), n // columns * (cell_h + 24)
        sheet[y:y + picture.shape[0], x:x + picture.shape[1]] = picture
        cv2.putText(sheet, caption, (x + 3, y + cell_h + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (235, 235, 235), 1, cv2.LINE_AA)
    return sheet


def write_proofs(video, outdir, events):
    """Second pass over the video: one marked picture per moment, covering every event."""
    folder = outdir / PROOF_DIR
    # Pictures of an earlier run would no longer belong to their numbers.
    for old in folder.glob("*.jpg"):
        if re.fullmatch(r"(\d{3,}|t\d+\.\d+)\.jpg", old.name):
            old.unlink()
    (outdir / OVERVIEW).unlink(missing_ok=True)
    pending = sorted((e for e in events if "quad" in e), key=lambda e: e["frame_time_s"])
    if not pending:
        return
    folder.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < video_fps < 1000:
        video_fps = 30.0
    index, time, cells = 0, -1.0, []
    while pending and cap.grab():
        # Same clock as in sample_video, so the very frame that was read is found again.
        stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        time = stamp if stamp > time else max(index / video_fps, time + 1.0 / video_fps)
        index += 1
        due = time + 0.5 / video_fps
        if pending[0]["frame_time_s"] > due:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        frame = shrink(frame, PROOF_SIDE)
        while pending and pending[0]["frame_time_s"] <= due:
            moment = pending[0]["frame_time_s"]
            group = [e for e in pending if e["frame_time_s"] == moment]
            del pending[:len(group)]
            picture = mark(frame, group)
            name = f"t{moment:08.3f}.jpg"
            save_jpg(folder / name, picture)
            for event in group:
                event["proof_image"] = f"{PROOF_DIR}/{name}"
            caption = " ".join(f"#{e['id']}" for e in group)
            cells.append((max(map(prominence, group)), moment, shrink(picture, CELL_SIDE),
                          f"{moment:.1f}s {caption}"))
    cap.release()
    if cells:
        best = sorted(cells, key=lambda c: c[0], reverse=True)[:MAX_CELLS]
        save_jpg(outdir / OVERVIEW,
                 overview([cell[2:] for cell in sorted(best, key=lambda c: c[1])]))


def position(box):
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    row = "top" if y < 1 / 3 else "bottom" if y > 2 / 3 else "middle"
    column = "left" if x < 1 / 3 else "right" if x > 2 / 3 else "center"
    return f"{row} {column}"


def reading_note(data, ranges=6):
    """One sentence on what the time budget left unread, or "" if everything was read."""
    def clock_time(seconds):
        minutes, seconds = divmod(int(round(seconds)), 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes}:{seconds:02d}"

    parts = []
    coarse = data.get("coarse") or []
    if coarse:
        by_length = sorted(coarse, key=lambda c: c["start"] - c["end"])
        widest = sorted(by_length[:ranges], key=lambda c: c["start"])
        rest = by_length[ranges:]
        named = ", ".join(f"{clock_time(c['start'])}-{clock_time(c['end'])} every "
                          f"{c['every_s']:g} s" for c in widest)
        more = ""
        if rest:
            low, high = min(c["every_s"] for c in rest), max(c["every_s"] for c in rest)
            steps = f"{low:g} s" if low == high else f"{low:g}-{high:g} s"
            more = (f" and {len(rest)} shorter range{'s' if len(rest) > 1 else ''} between "
                    f"{clock_time(min(c['start'] for c in rest))} and "
                    f"{clock_time(max(c['end'] for c in rest))} (every {steps})")
        parts.append(f"sampled further apart in {named}{more}, so text shown for less than that "
                     "step can be missing there")
    if data.get("small_print_every_s"):
        since = clock_time(data.get("small_print_thinned_from_s", 0))
        parts.append(f"small print read only every {data['small_print_every_s']:g} s "
                     f"from {since} on")
    return f"Time budget reached, text was not read continuously: {'; '.join(parts)}." if parts else ""


def markdown(data):
    lines = ["# On-screen text", "", LAYER_NOTE, "", NOTE, "",
             f"Video length {data['duration']:.1f} s, sampled {data['fps']:g} times per second "
             f"(times are accurate to about {0.5 / data['fps']:.1f} s or worse). "
             "Box = x0,y0,x1,y1 as fractions of the frame (0,0 = top left). Layer: overlay = "
             "put on top of the picture, scene = part of the filmed or drawn world (sign, "
             "poster, screen, clothing). The number after it is the confidence of that guess "
             "(reasons: layer_reasons in text.json); OCR is how surely the letters were read. "
             f"Proof pictures are in {PROOF_DIR}/ (one per moment, boxes numbered like #), an "
             f"overview in {OVERVIEW}.", ""]
    if reading_note(data):
        lines += [reading_note(data), ""]
    if not data["events"]:
        return "\n".join(lines + ["No text found.", ""])
    lines += ["| # | Time (s) | Position | Box | Appears | OCR | Layer | Proof | Text |",
              "|---|---|---|---|---|---|---|---|---|"]
    shown = data["events"]
    if len(shown) > MD_ROWS:
        # Keep what a viewer notices most: large text that stays.
        keep = {id(e) for e in sorted(shown, key=prominence, reverse=True)[:MD_ROWS]}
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
        proof = e.get("proof_image", "-").rsplit("/", 1)[-1]
        layer = e["layer"]
        if layer != "unknown":
            layer += f" {e['layer_confidence']:.2f}"
        if "not where the text of this video usually is" in e["layer_reasons"]:
            layer += ", unusual place"
        lines.append(f"| {e['id']} | {e['start']:.1f}-{e['end']:.1f} | {where} | {box} "
                     f"| {e['appears']} | {e['confidence']:.2f} | {layer} | {proof} "
                     f"| {text} |")
    return "\n".join(lines + [""])


def textbild(video, outdir, fps=3.0, engine=None, budget_s=None):
    """Write text.json, text.md and the proof pictures. Returns the data, or None without RapidOCR.

    budget_s is the time the reading may take (0: no limit, every sample and all small print
    are read; None: BUDGET_S for videos longer than LONG_S, else no limit); see LONG_S above.
    A passed engine is used by one thread only.
    """
    if not fps > 0:
        raise ValueError("fps must be positive")
    if budget_s is not None and not budget_s >= 0:
        raise ValueError("budget must be 0 (no limit) or positive")
    workers = 1
    if engine is None:
        if load_engine() is None:          # RapidOCR is missing
            return None
        cores = os.cpu_count() or 1
        workers, threads = parallel_plan(cores)
        engine = Engines(threads, threads if workers == 1 else min(8, cores // DETECT_AT_ONCE))
    outdir = Path(outdir)
    cuts = read_cuts(outdir)
    coarse, thinned = [], []
    samples, duration, calls = sample_video(video, engine, fps, cuts, workers, budget_s, coarse,
                                            thinned)
    data = {"note": NOTE, "duration": round(duration, 2), "fps": fps,
            "frames_sampled": len(samples), "ocr_calls": calls,
            "events": events_from(samples, duration)}
    if coarse:
        data["coarse"] = coarse
        forget_fine_detail(data["events"], coarse)
    if thinned:
        data["small_print_every_s"] = SMALL_EVERY
        data["small_print_thinned_from_s"] = thinned[0]
    add_layers(data["events"], cuts)
    outdir.mkdir(parents=True, exist_ok=True)
    write_proofs(video, outdir, data["events"])
    (outdir / "text.json").write_text(json.dumps(data, ensure_ascii=False, indent=1),
                                      encoding="utf-8")
    (outdir / "text.md").write_text(markdown(data), encoding="utf-8")
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description="List on-screen text of a video over time.")
    parser.add_argument("video")
    parser.add_argument("outdir")
    parser.add_argument("--fps", type=float, default=3.0, help="OCR samples per second")
    parser.add_argument("--budget", type=float,
                        help=f"seconds the reading may take (0: no limit; default: {BUDGET_S:g} "
                             f"for videos over {LONG_S / 60:g} min, else no limit)")
    args = parser.parse_args(argv)
    if not args.fps > 0:
        parser.error("--fps must be positive")
    if args.budget is not None and not args.budget >= 0:
        parser.error("--budget must be 0 (no limit) or positive")
    try:
        data = textbild(args.video, args.outdir, args.fps, budget_s=args.budget)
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
