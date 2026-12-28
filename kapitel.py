"""Chapters for long videos: where the picture and the sound change for good.

finde(anker) -> [{"nr", "start", "ende", "grund"}], empty below 10 minutes.
cut_change(anker) -> per cut, how much picture and sound differ around it (1.0 = a typical cut).

Every cut and every end of a silence is a possible boundary. It scores high when the time before and after it
differ in loudness, speech, silence, motion, cut rate, brightness and colours. Two window sizes: the short one puts the boundary on the right cut, the long one keeps
out changes that do not last. Chapters are 2 to 15 minutes long. Needs only the standard library and numpy.
"""
import numpy as np

MIN_VIDEO_S = 600.0         # shorter videos have no chapters
MIN_CHAPTER_S = 120.0
MAX_CHAPTER_S = 900.0
ONE_PER_S = 180.0           # at most one chapter per this many seconds on average
WINDOWS_S = (10, 60)
CUT_WINDOW_S = (3,)
SILENT = 0.005              # loudness (0..1, relative to the loudest moment) below this is silence
NAMES = ("loudness", "speech", "silence", "motion", "cut rate", "brightness", "saturation", "colours")


def _per_second(hz, values, n):
    out = np.zeros(n)
    for s in range(n):
        part = values[s * hz:(s + 1) * hz]
        out[s] = float(np.mean(part)) if len(part) else (out[s - 1] if s else 0.0)
    return out


def features(anker):
    """One value per second for each of the NAMES: {name: array (n,) or (n, k)}."""
    n = max(1, int(np.ceil(anker["video"]["dauer"])))
    out = {}
    ton = anker.get("ton") or {}
    loud = ton.get("lautstaerke") or {}
    if loud.get("wert"):
        level = _per_second(int(loud["hz"]), np.asarray(loud["wert"], float), n)
        out["loudness"] = np.sqrt(level)
        out["silence"] = (level < SILENT).astype(float)
    if ton.get("sprache") is not None and ton.get("sprache_aktiv", True):
        speech = np.zeros(n)
        for s in ton["sprache"]:
            speech[int(s["start"]):int(np.ceil(s["ende"]))] = 1.0
        out["speech"] = speech
    move = anker.get("bewegung") or {}
    if move.get("energie"):
        out["motion"] = _per_second(int(move["hz"]), np.asarray(move["energie"], float), n)
    cuts = np.zeros(n)
    for t in anker.get("schnitte") or []:
        cuts[min(n - 1, int(t))] += 1.0
    out["cut rate"] = cuts
    scenes = {s["nr"]: s for s in anker.get("pro_szene") or []}
    light, sat, colour = np.zeros(n), np.zeros(n), np.zeros((n, 64))
    for scene in anker.get("szenen") or []:
        look = scenes.get(scene["nr"])
        if not look:
            continue
        a, b = int(round(scene["start"])), max(int(round(scene["start"])) + 1, int(round(scene["ende"])))
        light[a:b], sat[a:b] = look.get("helligkeit", 0.0), look.get("saettigung", 0.0)
        bins = np.zeros(64)
        for rank, code in enumerate(look.get("palette") or []):         # main colour first
            r, g, bl = (int(code[i:i + 2], 16) >> 6 for i in (1, 3, 5))
            bins[r * 16 + g * 4 + bl] += 5 - rank
        colour[a:b] = bins / max(1.0, bins.sum())
    if scenes:
        out["brightness"], out["saturation"], out["colours"] = light, sat, colour
    return out


def _mean_windows(values, at, width):
    """Mean of the `width` seconds before and after each position in `at`."""
    total = np.concatenate([np.zeros((1,) + values.shape[1:]), np.cumsum(values, axis=0, dtype=float)])
    lo, hi = np.maximum(at - width, 0), np.minimum(at + width, len(values))
    size = (slice(None),) + (None,) * (values.ndim - 1)
    before = (total[at] - total[lo]) / np.maximum(at - lo, 1)[size]
    after = (total[hi] - total[at]) / np.maximum(hi - at, 1)[size]
    return before, after


def novelty(feats, times, windows=WINDOWS_S):
    """(score per time, contribution per time and name). Each name weighs the same: its difference across the
    boundary divided by the typical difference of that name in this video."""
    n = len(next(iter(feats.values())))
    at = np.clip(np.round(times).astype(int), 1, max(1, n - 1))
    every = np.arange(1, max(2, n))
    parts = np.zeros((len(times), len(NAMES)))
    for width in windows:
        for k, name in enumerate(NAMES):
            values = feats.get(name)
            if values is None:
                continue

            def distance(where, values=values, name=name, width=width):
                a, b = _mean_windows(values, where, width)
                if name == "colours":
                    return np.abs(a - b).sum(axis=1) / 2
                return np.abs(a - b)

            typical = float(np.mean(distance(every)))
            if typical > 1e-9:
                parts[:, k] += np.minimum(distance(at) / typical, 4.0)
    return parts.sum(axis=1), parts


def _candidates(anker, feats, duration):
    times = [float(t) for t in anker.get("schnitte") or []]
    silent = feats.get("silence")
    if silent is not None:
        times += [float(s) for s in range(1, len(silent)) if silent[s - 1] and not silent[s]]
    if len(times) < duration / 30:          # a long take: also every 10 s
        times += list(np.arange(10.0, duration, 10.0))
    return np.array(sorted({round(t, 3) for t in times if 0 < t < duration}))


def cut_change(anker):
    """One value per entry of anker["schnitte"]: the difference of the seconds before and after, relative to
    the median cut. A new part of a video usually stands out against the cuts around it."""
    cuts = np.asarray(anker.get("schnitte") or [], float)
    if not len(cuts):
        return []
    score, _ = novelty(features(anker), cuts, CUT_WINDOW_S)
    typical = float(np.median(score)) or 1.0
    return [round(float(x) / typical, 1) for x in score]


def finde(anker):
    """Chapters of the video (see the module text)."""
    duration = float(anker["video"]["dauer"])
    if duration < MIN_VIDEO_S:
        return []
    feats = features(anker)
    times = _candidates(anker, feats, duration)
    real = len(times)
    grid = [t for t in np.arange(10.0, duration, 10.0) if np.abs(times - t).min() > 10]
    times = np.concatenate([times, grid])   # the grid only serves to split long parts without cuts or silence
    score, parts = novelty(feats, times)
    order = np.argsort(-score, kind="stable")
    chosen = []

    def free(t):
        return (MIN_CHAPTER_S <= t <= duration - MIN_CHAPTER_S
                and all(abs(t - times[i]) >= MIN_CHAPTER_S for i in chosen))

    wanted = int(duration // ONE_PER_S) - 1
    floor = float(np.median(score[:real]))
    for i in order:
        if len(chosen) >= wanted or score[i] <= floor:
            break
        if i < real and free(times[i]):
            chosen.append(i)
    while True:                             # split what is still longer than 15 minutes
        edges = [0.0] + sorted(times[i] for i in chosen) + [duration]
        long = [(a, b) for a, b in zip(edges, edges[1:]) if b - a > MAX_CHAPTER_S]
        if not long:
            break
        a, b = long[0]
        inside = [i for i in order if a + MIN_CHAPTER_S <= times[i] <= b - MIN_CHAPTER_S]
        clear = [i for i in inside if score[i] > floor]
        even = a + (b - a) / np.ceil((b - a) / MAX_CHAPTER_S)       # no clear change: parts of similar length
        chosen.append(clear[0] if clear else min(inside, key=lambda i: (abs(times[i] - even), i >= real)))
    chosen.sort(key=lambda i: times[i])
    edges = [0.0] + [float(times[i]) for i in chosen] + [duration]
    reasons = ["start of the video"]
    for i in chosen:
        best = [NAMES[k] for k in np.argsort(-parts[i])[:3] if parts[i][k] > 0]
        reasons.append("change of " + ", ".join(best) if best else "no clear change (split a long part)")
    return [{"nr": k + 1, "start": round(a, 2), "ende": round(b, 2), "grund": reasons[k]}
            for k, (a, b) in enumerate(zip(edges, edges[1:]))]
