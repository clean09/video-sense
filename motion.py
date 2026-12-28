# -*- coding: utf-8 -*-
"""motion.py - two measurements for editors and motion designers.

1. Timing to the beat: offset of every cut, motion peak and motion stop to the
   nearest beat (ms and frames), and whether it sits on the 1/4 or 1/8 grid.
2. Frame cadence at full fps: held frames (animation "on 2s/3s", still
   stretches), 1-2 frame flashes, sudden jumps in motion energy.

All times come from the timestamp of each decoded frame, so variable frame
rate video (phones, screen recordings, platform downloads) is timed correctly.

Usage:   python motion.py <video> <outdir>
Writes:  <outdir>/motion.json and <outdir>/motion.md

If <outdir>/anker.json (written by anker.py) belongs to the same video, its
cuts and beats are used. Otherwise beats come from librosa and cuts from a
simple frame-difference measure.
"""
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

from scripts.setup import ffmpeg_problem

SIDE = 128                  # frames are squeezed to SIDE x SIDE gray (aspect is irrelevant here)
BLOCKS = 16                 # BLOCKS x BLOCKS cells for the "did anything change" test
HELD_MAX = 1.5              # a frame is held if no cell changed by more than this (0..255)
ON_BEAT_S = 0.05            # "on the grid" tolerance: this or one frame, whichever is larger
STILL_S = 0.5               # held stretches from this length are listed
AUDIO_SR = 22050
BLOCK = 2048                # spectrum frames worked on at once: memory must not grow with the length
MAX_ROWS = 40               # table rows per list in motion.md
FLASH_S = 0.25              # an insert that stays longer than this is not a flash
SPREAD_S = 0.2              # a longer gap between two frames means the picture stood still


# ----------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------
def probe(video):
    """fps, nominal fps and whether there is an audio stream."""
    p = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", video],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=60)
    streams = json.loads(p.stdout or "{}").get("streams", [])

    def rate(text):
        try:
            a, b = text.split("/")
            return float(a) / float(b)
        except (AttributeError, ValueError, ZeroDivisionError):
            return 0.0

    pictures = [s for s in streams if s.get("codec_type") == "video"
                and not s.get("disposition", {}).get("attached_pic")]
    if not pictures:
        raise RuntimeError("No video stream found: " + video)
    fps = rate(pictures[0].get("avg_frame_rate"))
    nominal = rate(pictures[0].get("r_frame_rate"))
    if not 1 <= fps <= 480:
        fps = nominal if 1 <= nominal <= 480 else 25.0
    return {"fps": fps, "nominal_fps": nominal, "index": pictures[0].get("index", 0),
            "has_audio": any(s.get("codec_type") == "audio" for s in streams)}


def read_frames(video, stream_index=0):
    """One sequential decode. Returns per-frame statistics; frames are not kept.

    Every frame of the file comes out exactly once (no filling up to a constant
    rate), and "times" holds its timestamp in seconds from the start of the file
    (None if ffmpeg reports no usable timestamps).

    d1/d2/d3: mean absolute difference to the frame 1, 2, 3 before.
    cell:     largest cell difference to the previous frame.
    hist:     histogram difference to the previous frame (0..1).
    """
    # -fps_mode needs ffmpeg 5.1, older versions call it -vsync.
    for passthrough in ("-fps_mode", "-vsync"):
        cmd = ["ffmpeg", "-hide_banner", "-nostats", "-v", "info", "-nostdin", "-i", video,
               "-map", "0:%d" % stream_index,
               "-vf", "showinfo=checksum=0,scale=%d:%d:flags=area,format=gray" % (SIDE, SIDE),
               passthrough, "passthrough", "-f", "rawvideo", "-"]
        # The log goes to a file: a second pipe could fill up and stall ffmpeg.
        with tempfile.TemporaryFile() as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)
            stats = _frame_stats(proc.stdout)
            proc.stdout.close()
            proc.wait()
            log.seek(0)
            text = log.read().decode("utf-8", "replace")
        if stats["d1"] or "fps_mode" not in text:
            break
    if not stats["d1"]:
        raise RuntimeError("No readable frames in: " + video)
    result = {k: np.array(v, dtype=np.float64) for k, v in stats.items()}
    result["times"] = frame_times(text, len(stats["d1"]))
    return result


def frame_times(log, n):
    """Timestamps (s) of the n decoded frames from the showinfo log, or None."""
    base = re.search(r"Parsed_showinfo.*config in time_base: (\d+)/(\d+)", log)
    stamps = re.findall(r"Parsed_showinfo.*? n: *\d+ +pts: *(-?\d+|NOPTS)", log)
    if not base or len(stamps) != n or "NOPTS" in stamps:
        return None
    times = np.array(stamps, dtype=np.float64) * int(base.group(1)) / int(base.group(2))
    return times if n < 2 or np.all(np.diff(times) > 0) else None


def timeline(times, n, fps):
    """(times, step, duration, variable): step is the usual time one frame is shown.

    At a constant rate the timestamps are evened out (containers round them).
    """
    if times is None:
        times = np.arange(n) / fps
    if n < 2:
        return times, 1.0 / fps, float(times[0]) + 1.0 / fps, False
    mean = float(times[-1] - times[0]) / (n - 1)
    even = times[0] + np.arange(n) * mean
    if np.max(np.abs(times - even)) <= 0.5 * mean:
        return even, mean, float(even[-1]) + mean, False
    step = float(np.median(np.diff(times)))
    last = float(np.median(np.diff(times)[-9:]))     # how long the last frame is shown: like those before it
    return times, step, float(times[-1]) + last, True


def motion_grid(e, held, times, step):
    """Energy and held flags on an even time grid of `step` seconds.

    Returns (energy, held, frame index of every slot). A change between two
    frames that lie further apart than usual is shared out over that time, so
    that a lower frame rate does not look like faster motion. After a gap longer
    than SPREAD_S the picture counts as still. At a constant rate nothing changes.
    """
    n = len(e)
    slots = int(round((times[-1] - times[0]) / step)) + 1
    grid = times[0] + np.arange(slots) * step
    frame = np.minimum(np.searchsorted(times, grid - step / 2), n - 1)
    gap = np.concatenate([[step], np.diff(times)])
    long = gap > max(SPREAD_S, 1.5 * step)
    scale = np.where(long, 1.0, np.minimum(step / gap, 4.0))
    waiting = long[frame] & (times[frame] - grid > step / 2)
    return np.where(waiting, 0.0, (e * scale)[frame]), held[frame] | waiting, frame


def still_stretches(held, times, step, duration):
    """(start, end, frames) of stretches without a visible change, at least STILL_S long.

    Counts repeated frames as well as a single frame that stays on screen.
    """
    spans = []
    ends = np.append(times[1:], duration)
    for i in range(len(held)):
        start = times[i] if held[i] else times[i] + step
        if ends[i] - start <= step / 2:
            continue
        if spans and start - spans[-1][1] <= step / 2:
            spans[-1][1] = ends[i]
            spans[-1][2] += 1
        else:
            spans.append([start, ends[i], 1])
    return [(a, b, k) for a, b, k in spans if b - a >= STILL_S - step / 2]


def _frame_stats(pipe):
    out = {k: [] for k in ("d1", "d2", "d3", "cell", "hist", "bright")}
    recent = []
    old_hist = None
    size = SIDE * SIDE
    while True:
        raw = pipe.read(size)
        if len(raw) < size:
            break
        frame = np.frombuffer(raw, np.uint8).reshape(SIDE, SIDE)
        hist = np.bincount(frame.ravel() >> 4, minlength=16) / size
        for back in (1, 2, 3):
            if len(recent) >= back:
                diff = cv2.absdiff(frame, recent[-back])
                out["d%d" % back].append(cv2.mean(diff)[0])
                if back == 1:
                    cells = cv2.resize(diff.astype(np.float32), (BLOCKS, BLOCKS), interpolation=cv2.INTER_AREA)
                    out["cell"].append(float(cells.max()))
            else:
                out["d%d" % back].append(0.0)
                if back == 1:
                    out["cell"].append(0.0)
        out["hist"].append(0.0 if old_hist is None else 0.5 * float(np.abs(hist - old_hist).sum()))
        out["bright"].append(cv2.mean(frame)[0])
        old_hist = hist
        recent = (recent + [frame])[-3:]
    return out


def read_audio(video):
    """Mono samples starting at video time zero, or None."""
    p = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-i", video, "-vn", "-af", "aresample=async=1:first_pts=0",
                        "-ac", "1", "-ar", str(AUDIO_SR), "-f", "f32le", "-"], capture_output=True, timeout=600)
    if p.returncode != 0 or len(p.stdout) < AUDIO_SR:
        return None
    return np.frombuffer(p.stdout, np.float32, count=len(p.stdout) // 4)     # no second copy of a long track


# ----------------------------------------------------------------------------
# Cuts, flashes, cadence
# ----------------------------------------------------------------------------
def find_flashes(s):
    """Inserts of 1-2 frames that differ strongly, or are much brighter, than both sides."""
    n = len(s["d1"])
    found = []
    i = 1
    while i < n - 1:
        hit = None
        for length in (1, 2):
            after = i + length                  # first frame after the insert
            if after >= n:
                break
            times = s.get("times")
            if times is not None and times[after] - times[i] > FLASH_S:
                break
            enter, leave = s["d1"][i], s["d1"][after]
            across = s["d%d" % (length + 1)][after]
            returns = min(enter, leave) >= 20 and across < 0.4 * min(enter, leave)
            inside = s["bright"][i:after]
            bright = inside.min() - max(s["bright"][i - 1], s["bright"][after]) >= 50
            if returns or bright:
                hit = {"frame": i, "length": length, "kind": "bright" if bright else "insert",
                       "returns": bool(returns)}
                break
        if hit:
            found.append(hit)
            i += hit["length"] + 1
        else:
            i += 1
    return found


def find_cuts(s, fps, flashes):
    """Simple cut measure; index = first frame of the new shot."""
    d = s["d1"]
    n = len(d)
    skip = set()
    for f in flashes:
        if f["returns"]:                        # same picture before and after: not a cut
            skip.update((f["frame"], f["frame"] + f["length"]))
    candidates = []
    for i in range(1, n):
        if i in skip:
            continue
        around = np.concatenate([d[max(1, i - 8):i], d[i + 1:i + 9]])
        ref = float(np.median(around)) if len(around) else 0.0
        if d[i] >= max(12.0, 3.0 * ref + 4.0) and (s["hist"][i] >= 0.10 or d[i] >= 30.0):
            candidates.append(i)
    times = s.get("times")
    if times is None:
        times = np.arange(n) / fps
    chosen = []
    for i in sorted(candidates, key=lambda k: -d[k]):
        if all(abs(times[i] - times[j]) >= 0.15 - 1e-6 for j in chosen):
            chosen.append(i)
    return sorted(chosen)


def held_runs(held):
    """(start, length) of every run of held frames."""
    runs = []
    i = 0
    while i < len(held):
        if held[i]:
            j = i
            while j < len(held) and held[j]:
                j += 1
            runs.append((i, j - i))
            i = j
        else:
            i += 1
    return runs


def find_cadence(held, fps, breaks, times=None):
    """Stretches where the picture changes exactly every k-th frame (k = 2, 3, 4)."""
    changes = [i for i in range(len(held)) if not held[i]]
    steps = [b - a for a, b in zip(changes, changes[1:])]
    if times is None:
        times = np.arange(len(held)) / fps
    found = []
    i = 0
    while i < len(steps):
        k = steps[i]
        j = i
        while j < len(steps) and steps[j] == k and changes[j + 1] not in breaks:
            j += 1
        if k in (2, 3, 4) and j - i >= 4:
            first, last, after = changes[i], changes[j], changes[j] + k
            end = times[after] if after < len(times) else times[-1] + (after - len(times) + 1) / fps
            found.append({"start_s": round(float(times[first]), 3), "end_s": round(float(end), 3), "on": k,
                          "new_pictures_per_s": round(float((j - i) / (times[last] - times[first])), 2),
                          "pictures": j - i + 1})
        i = max(j, i + 1)
    return found


def energy_curve(s, cuts, flashes):
    """Mean frame difference with cut and flash jumps replaced by their neighbours."""
    e = s["d1"].copy()
    bad = np.zeros(len(e), bool)
    bad[0] = True
    bad[[c for c in cuts if c < len(e)]] = True
    for f in flashes:
        bad[f["frame"]:f["frame"] + f["length"] + 1] = True
    if bad.all():
        return np.zeros(len(e))
    idx = np.arange(len(e))
    e[bad] = np.interp(idx[bad], idx[~bad], e[~bad])
    return e


def motion_events(e, held, fps, cuts):
    """Frame indices of clear motion peaks and of motion stops."""
    from scipy.signal import find_peaks
    n = len(e)
    width = max(3, int(round(0.15 * fps)) | 1)
    smooth = np.convolve(np.pad(e, width // 2, mode="edge"), np.ones(width) / width, mode="valid")
    spread = float(np.percentile(smooth, 95) - np.percentile(smooth, 10))
    peaks, _ = find_peaks(smooth, prominence=max(1.0, 0.35 * spread), distance=max(1, int(round(0.25 * fps))))
    peaks = [int(p) for p in peaks if all(abs(p - c) > 2 for c in cuts)]

    w = max(3, int(round(0.25 * fps)))
    stops = []
    for j in range(1, n - w):
        # j is the last change: the picture reaches its final state at j / fps.
        if held[j] or not held[j + 1:j + w + 1].all():
            continue
        if any(j - w < c <= j + w for c in cuts):
            continue
        if e[max(1, j - 2 * w):j + 1].max() >= 1.5:
            stops.append(j)
    return peaks, stops


def speed_changes(e, held, fps, cuts):
    """Sudden jumps of the mean motion energy inside one shot.

    Both sides must keep moving (no hold longer than 3 frames), so that a plain
    start or stop of motion is not reported as a tempo change.
    """
    w = max(4, int(round(0.5 * fps)))
    total = np.concatenate([[0.0], np.cumsum(e)])
    edges = [1] + [c for c in cuts if 1 < c < len(e)] + [len(e)]
    candidates = []
    for a, b in zip(edges, edges[1:]):
        for i in range(a + w, b - w + 1):
            before = (total[i] - total[i - w]) / w
            after = (total[i + w] - total[i]) / w
            if min(before, after) < 0.5 or max(before, after) < 1.5:
                continue
            if any(length > 3 for part in (held[i - w:i], held[i:i + w]) for _, length in held_runs(part)):
                continue
            ratio = after / before
            if ratio >= 2.5 or ratio <= 0.4:
                candidates.append((abs(math.log(ratio)), i, ratio))
    chosen = []
    for _, i, ratio in sorted(candidates, reverse=True):
        if all(abs(i - j) >= w for j, _ in chosen):
            chosen.append((i, ratio))
    return [{"time_s": round(i / fps, 3), "factor": round(float(r), 2)} for i, r in sorted(chosen)]


# ----------------------------------------------------------------------------
# Beats
# ----------------------------------------------------------------------------
def onset_envelope(samples):
    """librosa.onset.onset_strength(y=samples), with the spectrum computed block by block."""
    import librosa
    size, hop = 2048, 512
    y = np.pad(samples, size // 2)              # what center=True does
    frames = 1 + (len(y) - size) // hop
    mel = None
    for a in range(0, frames, BLOCK):
        b = min(a + BLOCK, frames)
        part = librosa.feature.melspectrogram(y=y[a * hop:(b - 1) * hop + size], sr=AUDIO_SR, n_fft=size,
                                              hop_length=hop, center=False)
        if mel is None:
            mel = np.empty((part.shape[0], frames), part.dtype)
        mel[:, a:b] = part
    return librosa.onset.onset_strength(S=librosa.power_to_db(mel), sr=AUDIO_SR)


def tempo_of(envelope):
    """The tempo beat_track would estimate itself, without holding the whole tempogram."""
    import librosa
    win = int(librosa.time_to_frames(8.0, sr=AUDIO_SR, hop_length=512))      # librosa's ac_size
    padded = np.pad(envelope, win // 2, mode="linear_ramp", end_values=0)
    total = 0.0
    for a in range(0, len(envelope), BLOCK):
        b = min(a + BLOCK, len(envelope))
        total = total + librosa.feature.tempogram(onset_envelope=padded[a:b + win - 1], sr=AUDIO_SR,
                                                  win_length=win, center=False).sum(axis=1)
    return librosa.feature.tempo(tg=(total / len(envelope))[:, None], sr=AUDIO_SR)


def librosa_beats(samples):
    import librosa
    envelope = onset_envelope(samples)
    if not envelope.any():
        return np.array([])
    _, beats = librosa.beat.beat_track(onset_envelope=envelope, sr=AUDIO_SR, bpm=tempo_of(envelope), units="time")
    return np.asarray(beats, dtype=np.float64)


def beat_shift(samples, beats):
    """One common correction (s) that moves the tracked beats onto the audio attacks.

    librosa places beats on 23 ms frames and tends to report them slightly late
    (about 20 ms on click tracks). Returns 0 if no shift stands out.
    """
    if samples is None or len(beats) < 4:
        return 0.0
    hop = 128
    frames = (len(samples) - 1) // hop
    if frames < 10:
        return 0.0
    power = np.empty(frames)
    for a in range(0, frames, BLOCK):
        b = min(a + BLOCK, frames)
        high = np.diff(samples[a * hop:b * hop + 1].astype(np.float64))
        power[a:b] = (high.reshape(b - a, hop) ** 2).mean(axis=1)
    level = np.log1p(1000.0 * np.sqrt(power))
    rise = np.maximum(np.diff(level), 0.0)
    rise = np.convolve(rise, [0.25, 0.5, 1.0, 0.5, 0.25], mode="same")
    times = (np.arange(1, frames) + 0.5) * hop / AUDIO_SR
    shifts = np.arange(-0.060, 0.0401, 0.002)
    score = np.array([np.interp(beats + d, times, rise).mean() for d in shifts])
    best = int(np.argmax(score))
    if score[best] <= 0 or score[best] < 2.0 * float(np.median(score)):
        return 0.0
    return float(shifts[best])


def binomial_tail(hits, n, p):
    """Probability of at least `hits` successes by chance."""
    if not n:
        return None
    from scipy.stats import binom              # summing math.comb overflows from about n = 1030 (long videos)
    return float(binom.sf(hits - 1, n, p))


def beat_grid(beats):
    """Beat period and the 1/8 positions between the beats (and half a beat past both ends)."""
    period = float(np.median(np.diff(beats)))
    halves = np.concatenate([[beats[0] - period / 2], (beats[:-1] + beats[1:]) / 2, [beats[-1] + period / 2]])
    return period, halves


def time_events(events, beats, fps):
    """events: [(kind, time, frame)]. Adds offsets and grid position; returns (rows, outside)."""
    period, halves = beat_grid(beats)
    tol = max(ON_BEAT_S, 1.0 / fps)
    rows, outside = [], 0
    for kind, t, frame in sorted(events, key=lambda x: x[1]):
        if not beats[0] - period / 4 <= t <= beats[-1] + period / 4:
            outside += 1
            continue
        offset = float(t - beats[np.argmin(np.abs(beats - t))])
        if abs(offset) <= tol + 1e-9:
            grid = "1/4"
        elif np.min(np.abs(halves - t)) <= tol + 1e-9:
            grid = "1/8"
        else:
            grid = None
        rows.append({"kind": kind, "time_s": round(t, 3), "frame": int(frame),
                     "offset_ms": int(round(offset * 1000)), "offset_frames": round(offset * fps, 1), "grid": grid})
    return rows, outside


def chance_shares(beats, fps):
    """Share of the timeline that lies on the 1/4 grid and on the 1/8 grid (which includes 1/4)."""
    period, halves = beat_grid(beats)
    tol = max(ON_BEAT_S, 1.0 / fps)
    t = np.arange(beats[0] - period / 4, beats[-1] + period / 4, 0.002)

    def near(points):
        i = np.clip(np.searchsorted(points, t), 1, len(points) - 1)
        return np.minimum(np.abs(t - points[i - 1]), np.abs(points[i] - t)) <= tol

    on4 = near(beats)
    return float(on4.mean()), float((on4 | near(halves)).mean())


def summarize(rows, chance4, chance8, period, fps):
    n = len(rows)
    if not n:
        return {"count": 0}
    offsets = np.array([r["offset_ms"] for r in rows], float)
    on4 = sum(r["grid"] == "1/4" for r in rows)
    on8 = sum(r["grid"] is not None for r in rows)
    # Early/late: only events that clearly belong to a beat (closer than a quarter period).
    close = offsets[np.abs(offsets) <= period * 1000 / 4]
    tendency, median_close = "too few events near a beat", None
    if len(close):
        median_close = float(np.median(close))
    if len(close) >= 5:
        early, late = int((close < 0).sum()), int((close > 0).sum())
        majority, signs = max(early, late), early + late
        p = min(1.0, 2.0 * binomial_tail(majority, signs, 0.5)) if signs else 1.0
        if p < 0.05 and abs(median_close) >= 500.0 / fps:
            tendency = "early" if median_close < 0 else "late"
        else:
            tendency = "no systematic tendency measured"
    return {"count": n, "median_offset_ms": int(round(float(np.median(offsets)))),
            "median_abs_offset_ms": int(round(float(np.median(np.abs(offsets))))),
            "on_quarter": on4, "on_quarter_share": round(on4 / n, 3), "chance_quarter_share": round(chance4, 3),
            "p_quarter": round(binomial_tail(on4, n, chance4), 4),
            "on_eighth_grid": on8, "on_eighth_grid_share": round(on8 / n, 3), "chance_eighth_share": round(chance8, 3),
            "p_eighth": round(binomial_tail(on8, n, chance8), 4),
            "events_near_beat": int(len(close)),
            "median_offset_near_beat_ms": None if median_close is None else int(round(median_close)),
            "tendency": tendency}


# ----------------------------------------------------------------------------
# Putting it together
# ----------------------------------------------------------------------------
def load_anker(outdir, frames, fps):
    """anker.json of the same video, or None (with the reason)."""
    path = os.path.join(outdir, "anker.json")
    if not os.path.isfile(path):
        return None, None
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        # anker.py counts frames at one constant rate (also for variable rate video).
        rate = float(data["video"].get("fps") or fps)
        if abs(float(data["video"]["dauer"]) - frames / rate) > 0.5:
            return None, "anker.json ignored: its duration does not match this video"
        return data, None
    except (OSError, ValueError, KeyError, TypeError):
        return None, "anker.json ignored: not readable"


def analyse(video, outdir):
    started = time.time()
    if not os.path.isfile(video):
        raise FileNotFoundError("Video file not found: %s" % video)
    info = probe(video)
    fps = info["fps"]
    os.makedirs(outdir, exist_ok=True)

    # Decode in a second thread: ffmpeg works while librosa imports and tracks.
    box = {}

    def decode():
        try:
            box["stats"] = read_frames(video, info["index"])
        except Exception as exc:  # re-raised in the main thread
            box["error"] = exc

    worker = threading.Thread(target=decode)
    worker.start()
    notes = []
    samples = read_audio(video) if info["has_audio"] else None
    early_beats = None
    if samples is not None and not os.path.isfile(os.path.join(outdir, "anker.json")):
        early_beats = librosa_beats(samples)
    worker.join()
    if "error" in box:
        raise box["error"]
    s = box["stats"]
    n = len(s["d1"])
    if s["times"] is None:
        notes.append("No usable frame timestamps: times are frame index / average fps and may drift.")
    times, step, duration, variable = timeline(s["times"], n, fps)
    s["times"] = times
    average_fps = n / (duration - times[0])
    fps = 1.0 / step                # usual rate; equals the average at a constant rate
    if variable:
        notes.append("Variable frame rate (average %.2f, usually %.2f fps): times are taken from each frame's "
                     "timestamp, \"offset frames\" counts frames of the usual rate, and \"on 2s\" counts the "
                     "frames stored in the file." % (average_fps, fps))

    anker, problem = load_anker(outdir, n, info["fps"])
    if problem:
        notes.append(problem)
    flashes = find_flashes(s)
    if anker is not None and isinstance(anker.get("schnitte"), list):
        rate = float(anker["video"].get("fps") or info["fps"])      # turns its times back into frame numbers
        cuts = sorted({c for c in (int(round(float(t) * rate)) for t in anker["schnitte"]) if 0 < c < n})
        cut_source = "anker.json"
    else:
        cuts = find_cuts(s, fps, flashes)
        cut_source = "frame difference (motion.py)"

    beats = np.array(((anker or {}).get("ton") or {}).get("beats") or [], float)
    beat_source = "anker.json"
    if len(beats) < 4:
        beat_source = "librosa (motion.py)"
        if early_beats is None and samples is not None:
            early_beats = librosa_beats(samples)
        beats = early_beats if early_beats is not None else np.array([])
    shift = beat_shift(samples, beats)

    held = s["cell"] < HELD_MAX
    held[0] = False
    e, still, frame_of = motion_grid(energy_curve(s, cuts, flashes), held, times, step)
    grid_cuts = [int(round((times[c] - times[0]) / step)) for c in cuts]
    peaks, stops = motion_events(e, still, fps, grid_cuts)
    events = [("cut", float(times[c]), c) for c in cuts]
    events += [(kind, float(times[0] + k * step), int(frame_of[k]))
               for kind, found in (("motion peak", peaks), ("motion stop", stops)) for k in found]

    timing = None
    if len(beats) >= 4:
        beats = beats + shift
        period, _ = beat_grid(beats)
        rows, outside = time_events(events, beats, fps)
        chance4, chance8 = chance_shares(beats, fps)
        timing = {
            "beat_source": beat_source, "beats": len(beats), "tempo_bpm": round(60.0 / period, 1),
            "beat_interval_std_ms": int(round(float(np.std(np.diff(beats))) * 1000)),
            "beat_shift_ms": int(round(shift * 1000)),
            "tolerance_ms": int(round(max(ON_BEAT_S, 1.0 / fps) * 1000)),
            "events_outside_beat_range": outside, "events": rows,
            "summary": {name: summarize([r for r in rows if kind is None or r["kind"] == kind],
                                        chance4, chance8, period, fps)
                        for name, kind in (("all", None), ("cuts", "cut"), ("motion_peaks", "motion peak"),
                                           ("motion_stops", "motion stop"))},
        }
    else:
        notes.append("No usable beat (no audio or fewer than 4 beats): beat timing was not measured.")

    changes_of_speed = [{"time_s": round(float(times[0]) + x["time_s"], 3), "factor": x["factor"]}
                        for x in speed_changes(e, still, fps, grid_cuts)]
    result = {
        "video": {"file": os.path.basename(video), "fps": round(float(average_fps), 3), "frames": n,
                  "duration_s": round(duration, 3), "variable_frame_rate": variable},
        "cuts": {"source": cut_source, "frames": cuts},
        "timing": timing,
        "cadence": {
            "held_frames": int(held.sum()), "held_share": round(float(held.mean()), 3),
            "stepped": find_cadence(held, fps, set(cuts), times),
            "stills": [{"start_s": round(float(a), 3), "duration_s": round(float(b - a), 3), "frames": k}
                       for a, b, k in still_stretches(held, times, step, duration)],
            "flashes": [{"time_s": round(float(times[f["frame"]]), 3), "frame": f["frame"], "frames": f["length"],
                         "kind": f["kind"]} for f in flashes],
            "speed_changes": changes_of_speed,
        },
        "notes": notes,
    }
    result["runtime_s"] = round(time.time() - started, 2)
    with open(os.path.join(outdir, "motion.json"), "w", encoding="utf-8") as fh:
        json.dump(result, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(outdir, "motion.md"), "w", encoding="utf-8") as fh:
        fh.write(report(result))
    return result


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------
def _table(head, rows):
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows[:MAX_ROWS]]
    if len(rows) > MAX_ROWS:
        lines.append("")
        lines.append("%d more rows in motion.json." % (len(rows) - MAX_ROWS))
    return lines


def report(result):
    v, t, c = result["video"], result["timing"], result["cadence"]
    out = ["## Motion timing", "",
           "%s: %d frames, %.3f fps, %.2f s. Cuts: %d (%s)." % (
               v["file"], v["frames"], v["fps"], v["duration_s"], len(result["cuts"]["frames"]),
               result["cuts"]["source"]), ""]
    out += ["- %s" % n for n in result["notes"]] + ([""] if result["notes"] else [])

    out += ["### Timing to the beat", ""]
    if t is None:
        out += ["Not measured (see note above).", ""]
    else:
        out += ["Beats: %d from %s, about %.1f BPM (interval spread %d ms, common shift %+d ms to the audio attacks). "
                "A beat is counted as 1/4. Positive offset = after the beat. \"On the grid\" = within %d ms."
                % (t["beats"], t["beat_source"], t["tempo_bpm"], t["beat_interval_std_ms"], t["beat_shift_ms"],
                   t["tolerance_ms"]),
                "The beat tracker can be wrong (half or double tempo, off-beat phase); then these numbers are too.", ""]
        rows = []
        for key, label in (("all", "all events"), ("cuts", "cuts"), ("motion_peaks", "motion peaks"),
                           ("motion_stops", "motion stops")):
            m = t["summary"][key]
            if not m["count"]:
                continue
            rows.append([label, m["count"], "%+d ms" % m["median_offset_ms"],
                         "%d%% (chance %d%%, p=%.3f)" % (round(100 * m["on_quarter_share"]),
                                                         round(100 * m["chance_quarter_share"]), m["p_quarter"]),
                         "%d%% (chance %d%%, p=%.3f)" % (round(100 * m["on_eighth_grid_share"]),
                                                         round(100 * m["chance_eighth_share"]), m["p_eighth"]),
                         m["tendency"]])
        if rows:
            out += _table(["events", "n", "median offset", "on the beat (1/4)", "on the 1/8 grid", "early/late"], rows)
            out += ["", "Chance = share of the timeline that counts as on the grid. p = probability of at least "
                        "this many hits for randomly placed events; with few events it says little, and it is not "
                        "corrected for testing several rows.", ""]
            out += _table(["time", "event", "offset ms", "offset frames", "grid"],
                          [["%.3f" % r["time_s"], r["kind"], "%+d" % r["offset_ms"], "%+.1f" % r["offset_frames"],
                            r["grid"] or "-"] for r in t["events"]])
        else:
            out += ["No cuts, motion peaks or stops within the beat range."]
        if t["events_outside_beat_range"]:
            out += ["", "%d events lie before the first or after the last beat and are left out."
                    % t["events_outside_beat_range"]]
        out += [""]

    out += ["### Frame cadence", "",
            "Held frames (no visible change to the previous one): %d of %d (%d%%)."
            % (c["held_frames"], v["frames"], round(100 * c["held_share"])), ""]
    if c["stepped"]:
        out += ["New picture only every k-th frame (\"on 2s/3s/4s\"):", ""]
        out += _table(["from", "to", "on", "new pictures/s"],
                      [["%.3f" % x["start_s"], "%.3f" % x["end_s"], "%ds" % x["on"], x["new_pictures_per_s"]]
                       for x in c["stepped"]]) + [""]
    else:
        out += ["No regular on-2s/3s/4s stretch found.", ""]
    if c["stills"]:
        out += ["Still stretches from %.1f s (freeze frame or a static picture, not told apart):" % STILL_S, ""]
        out += _table(["from", "length"], [["%.3f" % x["start_s"], "%.2f s" % x["duration_s"]] for x in c["stills"]])
        out += [""]
    if c["flashes"]:
        out += ["Flash frames (1-2 frames much brighter than or different from both sides):", ""]
        out += _table(["time", "frames", "kind"],
                      [["%.3f" % x["time_s"], x["frames"], x["kind"]] for x in c["flashes"]]) + [""]
    else:
        out += ["No flash frames found.", ""]
    if c["speed_changes"]:
        out += ["Jumps in motion energy within a shot (a speed ramp does this, but so does an element entering or "
                "leaving; check the frames):", ""]
        out += _table(["time", "energy after / before"],
                      [["%.3f" % x["time_s"], "x%.2f" % x["factor"]] for x in c["speed_changes"]]) + [""]
    else:
        out += ["No sudden jump in motion energy found.", ""]
    out += ["Limits: measured on a 128x128 gray copy, so very small or very slow changes can count as held, and "
            "film grain or heavy compression noise can hide held frames."]
    return "\n".join(out) + "\n"


def main(argv):
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):      # file names the console encoding cannot show must not stop us
            stream.reconfigure(errors="backslashreplace")
    if len(argv) != 3 or argv[1].startswith("--"):
        print("Usage: python motion.py <video> <outdir>", file=sys.stderr)
        return 2
    problem = ffmpeg_problem()
    if problem:
        print(problem, file=sys.stderr)
        return 1
    try:
        d = analyse(argv[1], argv[2])
    except Exception as exc:
        print("Error: %s" % exc, file=sys.stderr)
        return 1
    print("Done in %.2f s -> %s" % (d["runtime_s"], os.path.join(argv[2], "motion.md")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
