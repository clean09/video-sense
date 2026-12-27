"""motion.py: timing to a click beat and frame cadence on generated videos of known truth.  Run: python tests/test_motion.py"""
import json
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import motion

FPS = 30
SIZE = 128
BEAT_FRAMES = 15                # 120 BPM at 30 fps
errors = []


def pruefe(ok, text):
    print(("ok      " if ok else "FAILED  ") + text)
    if not ok:
        errors.append(text)


def write_video(path, frames, click_times=None):
    """Gray frames to mp4, with a click track if click times are given."""
    cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "%dx%d" % (SIZE, SIZE),
           "-r", str(FPS), "-i", "-"]
    if click_times is not None:
        sr = 22050
        y = np.zeros(int(len(frames) / FPS * sr))
        k = np.arange(600)
        click = 0.8 * np.sin(2 * np.pi * 1000 * k / sr + np.pi / 2) * np.exp(-k / 100)
        for t in click_times:
            i = int(round(t * sr))
            part = click[:len(y) - i]
            y[i:i + len(part)] += part
        wav = str(path) + ".wav"
        with wave.open(wav, "wb") as fh:
            fh.setnchannels(1)
            fh.setsampwidth(2)
            fh.setframerate(sr)
            fh.writeframes((y * 32000).astype("<i2").tobytes())
        cmd += ["-i", wav, "-c:a", "aac"]
    cmd += ["-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, input=np.stack(frames).tobytes(), check=True)


def shots(cut_frames, n):
    """A picture that changes completely at each cut frame and is still in between."""
    rng = np.random.default_rng(1)
    edges = [0] + list(cut_frames) + [n]
    frames = []
    for k, (a, b) in enumerate(zip(edges, edges[1:])):
        cells = rng.integers(0, 90, (8, 8)) + (130 if k % 2 else 0)
        picture = np.kron(cells, np.ones((16, 16))).astype(np.uint8)
        frames += [picture] * (b - a)
    return frames


def box(x, y=50):
    picture = np.full((SIZE, SIZE), 30, np.uint8)
    picture[y:y + 30, x:x + 30] = 230
    return picture


def cadence_video():
    """Known truth at 30 fps; a box moves back and forth.

    0-89     on 2s
    90-134   still (45 frames)
    135-194  slow, 1 px per frame
    195-254  fast, 6 px per frame (speed change at 195); the box lands at frame 254
    255-299  still, with one white frame at 270 and a 2-frame insert at 285
    """
    def bounce(p):
        p %= 160
        return p if p <= 80 else 160 - p

    frames, position = [], 0
    for i in range(300):
        if i < 90:
            if i % 2 == 0 and i:
                position += 6
        elif 135 <= i < 195:
            position += 1
        elif 195 <= i < 255:
            position += 6
        frames.append(box(bounce(position)))
    frames[270] = np.full((SIZE, SIZE), 250, np.uint8)
    other = np.full((SIZE, SIZE), 30, np.uint8)
    other[:64] = 140
    frames[285] = frames[286] = other
    return frames


def write_vfr(tmp):
    """90 different pictures in 4 s: 60 at 30 fps, then 30 at 15 fps; cuts at 1.0 s and 3.0 s.

    Then one picture that stays for 1.5 s and a last one: a gap without repeated frames.
    """
    times = [i / 30 for i in range(60)] + [2 + i / 15 for i in range(30)] + [5.5]
    frames = []
    for i, t in enumerate(times):
        picture = np.full((SIZE, SIZE), 200 if 1 <= t < 3 else 30, np.uint8)
        picture[20 + 60 * (i % 2):50 + 60 * (i % 2), (i * 7) % 90:(i * 7) % 90 + 30] = 110
        frames.append(picture)
    video = tmp / "vfr.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", "%dx%d" % (SIZE, SIZE),
                    "-r", "30", "-i", "-",
                    "-vf", "settb=1/30000,setpts='if(lt(N,60),N/30,if(lt(N,90),2+(N-60)/15,5.5))/TB'",
                    "-fps_mode", "passthrough", "-enc_time_base", "1/30000", "-video_track_timescale", "30000",
                    "-c:v", "mpeg4", "-q:v", "2", "-pix_fmt", "yuv420p", str(video)],
                   input=np.stack(frames).tobytes(), check=True)
    return video, np.array(times)


start = time.time()
with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    n = 16 * FPS
    clicks = np.arange(BEAT_FRAMES, n - 5, BEAT_FRAMES) / FPS

    # --- cuts on, between and beside the beat
    on = [60, 90, 120, 150, 180]
    eighth = [218, 247]             # 8 ms / 17 ms beside the half beats at frames 217.5 and 247.5
    off = [304, 364]                # 4 frames after a beat
    cuts = on + eighth + off
    video = tmp / "mixed.mp4"
    write_video(video, shots(cuts, n), clicks)
    d = motion.analyse(str(video), str(tmp / "mixed"))
    t = d["timing"]
    pruefe(d["video"]["frames"] == n, "all frames read (%d)" % d["video"]["frames"])
    pruefe(d["cuts"]["frames"] == cuts, "cuts found: %s" % d["cuts"]["frames"])
    pruefe(t is not None and abs(t["tempo_bpm"] - 120) < 3, "tempo 120 BPM")
    rows = {r["frame"]: r for r in t["events"] if r["kind"] == "cut"}
    pruefe(all(rows[f]["grid"] == "1/4" and abs(rows[f]["offset_ms"]) <= 12 for f in on),
           "cuts on the beat: %s" % [rows[f]["offset_ms"] for f in on])
    pruefe(all(rows[f]["grid"] == "1/8" for f in eighth), "cuts on the 1/8 grid: %s" % [rows[f]["grid"] for f in eighth])
    pruefe(all(rows[f]["grid"] is None and abs(rows[f]["offset_frames"] - 4) <= 0.6 for f in off),
           "cuts beside the beat: %s frames" % [rows[f]["offset_frames"] for f in off])
    m = t["summary"]["cuts"]
    pruefe(m["on_quarter"] == len(on) and m["on_eighth_grid"] == len(on) + len(eighth), "summary counts")
    pruefe(0 < m["chance_quarter_share"] < m["chance_eighth_share"] < 1, "chance shares reported")
    text = (tmp / "mixed" / "motion.md").read_text(encoding="utf-8")
    pruefe("## Motion timing" in text and "chance" in text, "motion.md written")

    # --- systematically late: every cut 3 frames after its beat
    late = [BEAT_FRAMES * k + 3 for k in range(2, 30, 3)]
    video = tmp / "late.mp4"
    write_video(video, shots(late, n), clicks)
    m = motion.analyse(str(video), str(tmp / "late"))["timing"]["summary"]["cuts"]
    pruefe(m["tendency"] == "late" and abs(m["median_offset_ms"] - 100) <= 12,
           "late cuts: %s, median %s ms" % (m["tendency"], m["median_offset_ms"]))

    # --- anker.json is used when it belongs to the video
    anker = {"video": {"dauer": 16.0}, "schnitte": [2.0, 4.0], "ton": {"beats": [round(float(c), 2) for c in clicks]}}
    (tmp / "late" / "anker.json").write_text(json.dumps(anker), encoding="utf-8")
    d = motion.analyse(str(video), str(tmp / "late"))
    pruefe(d["cuts"] == {"source": "anker.json", "frames": [60, 120]} and d["timing"]["beat_source"] == "anker.json",
           "cuts and beats taken from anker.json")
    anker["video"]["dauer"] = 99.0
    (tmp / "late" / "anker.json").write_text(json.dumps(anker), encoding="utf-8")
    d = motion.analyse(str(video), str(tmp / "late"))
    pruefe(d["cuts"]["frames"] == late and d["timing"]["beat_source"].startswith("librosa") and d["notes"],
           "anker.json of another video is ignored")

    # --- cadence, flashes, speed change, motion stop (no audio), via the command line
    video = tmp / "cadence.mp4"
    write_video(video, cadence_video())
    code = motion.main(["motion.py", str(video), str(tmp / "Müller 東京")])
    pruefe(code == 0, "command line works")
    d = json.loads((tmp / "Müller 東京" / "motion.json").read_text(encoding="utf-8"))
    c = d["cadence"]
    pruefe(d["timing"] is None and d["notes"], "no audio: no beat timing, with a note")
    on2 = [x for x in c["stepped"] if x["on"] == 2]
    pruefe(len(c["stepped"]) == 1 and len(on2) == 1 and on2[0]["start_s"] < 0.1 and abs(on2[0]["end_s"] - 3.0) < 0.15,
           "animation on 2s: %s" % c["stepped"])
    pruefe(any(abs(x["start_s"] - 3.0) < 0.15 and abs(x["duration_s"] - 1.5) < 0.15 for x in c["stills"]),
           "still stretch of 1.5 s: %s" % c["stills"])
    pruefe([(f["frame"], f["frames"], f["kind"]) for f in c["flashes"]] == [(270, 1, "bright"), (285, 2, "insert")],
           "flash and insert: %s" % c["flashes"])
    pruefe([(round(x["time_s"], 1), x["factor"] > 3) for x in c["speed_changes"]] == [(6.5, True)],
           "only the speed change at 6.5 s, not the starts and stops: %s" % c["speed_changes"])
    s = motion.read_frames(str(video))
    cuts = motion.find_cuts(s, FPS, motion.find_flashes(s))
    held = s["cell"] < motion.HELD_MAX
    _, stops = motion.motion_events(motion.energy_curve(s, cuts, motion.find_flashes(s)), held, FPS, cuts)
    pruefe(254 in stops, "motion stop at frame 254: %s" % stops)

    # --- variable frame rate: real timestamps, no filled-in duplicates
    (tmp / "pictures").mkdir()
    video, times = write_vfr(tmp / "pictures")
    d = motion.analyse(str(video), str(tmp / "vfr"))
    v, c = d["video"], d["cadence"]
    pruefe(v["frames"] == len(times) and v["variable_frame_rate"] and abs(v["duration_s"] - times[-1] - 1 / 30) < 0.05,
           "variable rate: %d frames, %.3f s" % (v["frames"], v["duration_s"]))
    pruefe(np.max(np.abs(motion.read_frames(str(video))["times"] - times)) < 0.002, "frame timestamps")
    pruefe(d["cuts"]["frames"] == [30, 75], "cuts at frames 30 and 75: %s" % d["cuts"]["frames"])
    pruefe(not c["stepped"] and not c["speed_changes"] and not c["flashes"],
           "no made-up holds, speed change or flash: %s %s %s" % (c["stepped"], c["speed_changes"], c["flashes"]))
    pruefe(len(c["stills"]) == 1 and abs(c["stills"][0]["start_s"] - (times[-2] + 1 / 30)) < 0.05
           and abs(c["stills"][0]["start_s"] + c["stills"][0]["duration_s"] - 5.5) < 0.05,
           "the long frame is a still stretch: %s" % c["stills"])
    anker = {"video": {"dauer": round(len(times) / 22.5, 2), "fps": 22.5},       # one constant rate, as anker.py
             "schnitte": [round(30 / 22.5, 3), round(75 / 22.5, 3)], "ton": {}}
    (tmp / "vfr" / "anker.json").write_text(json.dumps(anker), encoding="utf-8")
    d = motion.analyse(str(video), str(tmp / "vfr"))
    pruefe(d["cuts"] == {"source": "anker.json", "frames": [30, 75]}, "anker.json of a variable rate video: %s" % d["cuts"])

    pruefe(motion.main(["motion.py", str(tmp / "missing.mp4"), str(tmp / "x")]) == 1, "missing file: exit code 1")

print("runtime %.1f s" % (time.time() - start))
if errors:
    print("motion: %d checks FAILED" % len(errors))
    sys.exit(1)
print("motion: all checks passed")
