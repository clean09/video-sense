"""Worker processes end when the main process is killed. Run: python tests/test_waisen.py (about 20 s)"""
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import bildanalyse  # noqa: E402
import musik  # noqa: E402
import stuecke  # noqa: E402


def work(path):
    # One file per worker: on Windows two processes appending to one file at once can lose a line.
    with open("%s.w%d" % (path, os.getpid()), "w", encoding="utf-8") as f:
        f.write("%d\n" % os.getpid())
    time.sleep(60)


def parent(path, kind):
    """The process that gets killed: a pool with the initializer of the image or the music analysis."""
    import multiprocessing
    start = {"image": bildanalyse._arbeiter_start, "music": stuecke.beende_mit_eltern}[kind]
    with open(path + ".parent", "w", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    with ProcessPoolExecutor(2, mp_context=multiprocessing.get_context("spawn"), initializer=start) as pool:
        list(pool.map(work, [path, path]))


def alive(pid):
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except ProcessLookupError:
            return False
    out = subprocess.run(["tasklist", "/NH", "/FI", "PID eq %d" % pid], capture_output=True)
    return str(pid).encode() in out.stdout


def wait_for(condition, seconds):
    end = time.time() + seconds
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.2)
    return condition()


@unittest.skipIf(os.name == "nt" and not shutil.which("tasklist"), "tasklist missing")
class Orphans(unittest.TestCase):
    def test_workers_end_with_a_killed_parent(self):
        for kind in ("image", "music"):
            with self.subTest(kind), tempfile.TemporaryDirectory() as t:
                path = os.path.join(t, "pids")

                def pids():
                    return [int(f.name.rsplit(".w", 1)[1]) for f in Path(t).glob("pids.w*")]

                proc = subprocess.Popen([sys.executable, __file__, "parent", path, kind])
                workers = []
                try:
                    self.assertTrue(wait_for(lambda: len(pids()) == 2, 60), "workers did not start")
                    workers = pids()
                    # not proc.kill(): in a Windows venv proc is only the launcher
                    os.kill(int(Path(path + ".parent").read_text()), getattr(signal, "SIGKILL", signal.SIGTERM))
                    proc.wait(10)
                    self.assertTrue(wait_for(lambda: not any(map(alive, workers)), 5), "workers still running")
                finally:
                    proc.kill()
                    proc.wait()
                    for pid in workers:
                        if alive(pid):
                            os.kill(pid, signal.SIGTERM)

    def test_music_pool_has_the_initializer(self):
        seen = []

        def pool(*args, **kw):
            seen.append(kw.get("initializer"))
            raise OSError("no processes")

        with patch("concurrent.futures.ProcessPoolExecutor", pool), \
                patch.object(musik, "messe", return_value=(None, "music analysis failed (x)")):
            musik.messe_fenster("x.wav", [(0, 1), (1, 2)], arbeiter=2)
        self.assertEqual(seen, [stuecke.beende_mit_eltern])

    def test_nothing_happens_without_a_parent(self):
        import threading
        before = threading.active_count()
        stuecke.beende_mit_eltern()
        self.assertEqual(threading.active_count(), before)


if __name__ == "__main__":
    if sys.argv[1:2] == ["parent"]:
        parent(*sys.argv[2:])
    else:
        unittest.main()
