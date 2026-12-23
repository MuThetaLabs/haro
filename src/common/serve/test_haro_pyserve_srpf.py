"""serve/test_haro_pyserve_srpf.py - Unit tests for Haro py_serve HTTP-level SRPF scheduler
(HARO_PYSERVE_SRPF, continuous prompt-length ordering, starvation aging cap, burst micro-coalesce, no GPU).
"""
from __future__ import annotations

import collections
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.server import HaroEngine  # noqa: E402


def _mock_engine(n: int = 16) -> HaroEngine:
    e = HaroEngine("missing-executable", [], lazy=True)
    e.batch = n
    e.slot_busy = [False] * n
    e.slot_claims, e.slot_releasing, e._orphan_seen = set(), set(), {}
    e.slot_cv = threading.Condition()
    e.waiting, e.admitting, e.wait_lens, e.ctl_epoch = 0, 0, [], 0
    e.par_counters = {"queued": 0, "queue_wait_s": 0.0, "srpf_reorders": 0, "srpf_aged_promotions": 0}
    e.srpf_reorders = 0
    e.srpf_aged_promotions = 0
    e._srpf_logged = True  # silence stdout during unit tests
    e.arrivals = collections.deque(maxlen=64)
    e.ctl = threading.Lock()
    e.gen = 1
    e.up = True
    e.alive = lambda: e.up
    return e


class HaroPyServeSrpfTest(unittest.TestCase):
    def setUp(self):
        self.e = _mock_engine(16)
        self.order: list[str] = []
        self.cancels: list[threading.Event] = []
        self.lock = threading.Lock()

    def tearDown(self):
        for c in self.cancels:
            c.set()

    def _spawn(self, name: str, plen: int, hold_s: float = 0.03, new: bool = True):
        c = threading.Event()
        self.cancels.append(c)

        def go():
            gen = self.e._take_control(c, plen, new=new)
            try:
                while True:
                    next(gen)
            except StopIteration as st:
                if st.value:
                    with self.lock:
                        self.order.append(name)
                    time.sleep(hold_s)
                    self.e.ctl.release()

        t = threading.Thread(target=go, daemon=True)
        t.start()
        return t

    def _wait_until(self, cond, timeout_s: float = 5.0):
        end = time.monotonic() + timeout_s
        while time.monotonic() < end and not cond():
            time.sleep(0.005)
        self.assertTrue(cond())

    def test_srpf_orders_mixed_prompts_strictly_shortest_first(self):
        with (
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", True),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_MAX_WAIT_S", 30.0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_AGING_TOK_S", 10.0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_COALESCE_MS", 0.0),
        ):
            self.assertTrue(self.e.ctl.acquire(timeout=1.0))
            for name, plen in [
                ("long_8k", 8192),
                ("med_4k", 4096),
                ("short_128", 128),
                ("med_1k", 1024),
                ("short_256", 256),
            ]:
                self._spawn(name, plen)
                time.sleep(0.01)
            self._wait_until(lambda: self.e.waiting == 5)
            self.e.ctl.release()
            self._wait_until(lambda: len(self.order) == 5)
        self.assertEqual(self.order, ["short_128", "short_256", "med_1k", "med_4k", "long_8k"])
        self.assertGreaterEqual(self.e.srpf_reorders, 1)

    def test_srpf_starvation_aging_cap_promotes_aged_long_prompt(self):
        with (
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", True),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_MAX_WAIT_S", 0.15),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_AGING_TOK_S", 1.0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_COALESCE_MS", 0.0),
        ):
            self.assertTrue(self.e.ctl.acquire(timeout=1.0))
            self._spawn("long_aged", 65536)
            self._wait_until(lambda: self.e.waiting == 1)
            time.sleep(0.22)  # exceeds HARO_PYSERVE_SRPF_MAX_WAIT_S=0.15
            self._spawn("short_fresh", 128)
            self._wait_until(lambda: self.e.waiting == 2)
            self.e.ctl.release()
            self._wait_until(lambda: len(self.order) == 2)
        self.assertEqual(self.order, ["long_aged", "short_fresh"])
        self.assertGreaterEqual(self.e.srpf_aged_promotions, 1)

    def test_srpf_idle_micro_coalesce_promotes_simultaneous_short_burst(self):
        with (
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", True),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_MAX_WAIT_S", 30.0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_AGING_TOK_S", 10.0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_COALESCE_MS", 60.0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_LONG_TOK", 512),
        ):
            # Control lock is IDLE: long prompt arrives 10 ms BEFORE short prompt in a burst.
            self._spawn("long_first", 8192, hold_s=0.05)
            time.sleep(0.01)
            self._spawn("short_second", 128, hold_s=0.02)
            self._wait_until(lambda: len(self.order) == 2)
        self.assertEqual(self.order, ["short_second", "long_first"])

    def test_srpf_off_allows_fifo_immediate_grab(self):
        with (
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", False),
        ):
            self._spawn("long_first", 8192, hold_s=0.08)
            time.sleep(0.01)
            self._spawn("short_second", 128, hold_s=0.02)
            self._wait_until(lambda: len(self.order) == 2)
        self.assertEqual(self.order, ["long_first", "short_second"])


if __name__ == "__main__":
    unittest.main()
