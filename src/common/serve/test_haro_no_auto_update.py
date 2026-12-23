#!/usr/bin/env python3
"""Haro never updates itself.

Checks, with every outbound connection, name lookup and child process blocked and recorded:
  1. no update feed address is built in (haro_cli.update_cmd.DEFAULT_FEED and default_feed() are empty);
  2. the Python packages and launchers carry no update-feed or release-download address;
  3. haro_control.feed.fetch refuses every source (web address or local folder) before it opens anything;
  4. `haro update --check` and `haro components update` refuse at once, touching neither the network nor a child process;
  5. the launcher's daily update check never starts (no thread, no attempt file);
  6. no update signing key is trusted (an update could not be verified even if one were read).

Run (CPU only, offline):  python src/common/serve/test_haro_no_auto_update.py
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

COMMON = Path(os.environ.get("HARO_TEST_SRC_COMMON") or Path(__file__).resolve().parents[1])   # src/common
REPO = COMMON.parents[1]
for _p in (str(COMMON / "tools"), str(COMMON)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

#: A web address that serves an update feed or a release download (GitHub release assets, the GitHub releases API).
UPDATE_URL_RE = re.compile(r"https?://[^\s\"'<>)]*(?:releases/(?:latest/)?download/|api\.github\.com/repos/[^\s\"'<>)]+/releases"
                           r"|[\w.-]*-feed[\w.-]*\.json)")
SCANNED_SUFFIXES = {".py", ".json", ".sh", ".ps1", ".cmd", ".bat", ".toml", ".cfg", ".ini", ".txt", ".js", ".html", ""}


class Blocked(AssertionError):
    """An outbound connection, name lookup or child process was attempted."""


class NoEgress:
    """Record and refuse every outbound connection, name lookup and child process while active."""

    def __init__(self) -> None:
        self.attempts: list[tuple[str, str]] = []

    def _refuse(self, kind: str, what) -> None:
        self.attempts.append((kind, repr(what)[:200]))
        raise Blocked(f"{kind}: {what!r}")

    def __enter__(self) -> "NoEgress":
        self._saved = (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo,
                       subprocess.Popen.__init__)
        me = self
        socket.socket.connect = lambda sock, address, *a, **k: me._refuse("connect", address)
        socket.socket.connect_ex = lambda sock, address, *a, **k: me._refuse("connect", address)
        socket.create_connection = lambda address, *a, **k: me._refuse("create_connection", address)
        socket.getaddrinfo = lambda host, *a, **k: me._refuse("getaddrinfo", host)

        def no_child(popen, args, *a, **k):
            me._refuse("subprocess", args)
        subprocess.Popen.__init__ = no_child
        return self

    def __exit__(self, *exc) -> bool:
        (socket.socket.connect, socket.socket.connect_ex, socket.create_connection, socket.getaddrinfo,
         subprocess.Popen.__init__) = self._saved
        return False


def update_parser() -> argparse.ArgumentParser:
    from haro_cli import update_cmd
    ap = argparse.ArgumentParser(prog="haro")
    sp = ap.add_subparsers(dest="command")
    comp = sp.add_parser("components")
    csp = comp.add_subparsers(dest="components_command")
    update_cmd.add_parsers(sp, csp)
    return ap


class NoAutoUpdate(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.env = dict(os.environ)
        self.addCleanup(lambda: (os.environ.clear(), os.environ.update(self.env)))
        for k in list(os.environ):
            if k.startswith("HARO_UPDATE"):
                del os.environ[k]
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

    def test_no_feed_address_built_in(self) -> None:
        from haro_cli import update_cmd
        self.assertEqual(update_cmd.DEFAULT_FEED, "")
        self.assertEqual(update_cmd.default_feed(), "")

    def test_no_update_address_in_the_tree(self) -> None:
        hits = []
        for top in (COMMON, REPO / "bin"):
            if not top.is_dir():
                continue
            for p in sorted(top.rglob("*")):
                if not p.is_file() or p.suffix.lower() not in SCANNED_SUFFIXES or p.resolve() == Path(__file__).resolve():
                    continue
                try:
                    text = p.read_text(encoding="utf-8", errors="replace")
                except OSError:
                    continue
                hits += [f"{p.relative_to(REPO)}: {m.group(0)}" for m in UPDATE_URL_RE.finditer(text)]
        self.assertEqual(hits, [], "update feed or release-download addresses: " + "; ".join(hits[:10]))

    def test_feed_fetch_refuses_every_source(self) -> None:
        from haro_control import feed
        self.assertTrue(getattr(feed, "UPDATES_OFF", ""), "haro_control.feed.UPDATES_OFF is missing or empty")
        folder = Path(self.tmp.name) / "feed"
        folder.mkdir()
        trusted = {"0123456789abcdef": bytes(32)}
        with NoEgress() as net:
            for source in ("https://example.invalid/updates/haro-feed.json", "http://127.0.0.1:9/haro-feed.json",
                           str(folder)):
                with self.assertRaises(feed.FeedError) as cm:
                    feed.fetch(source, trusted, timeout=1)
                self.assertIn("turned off", str(cm.exception))
        self.assertEqual(net.attempts, [])

    def _run_update(self, argv: list[str]) -> tuple[int, str, list]:
        from haro_cli import update_cmd
        a = update_parser().parse_args(argv)
        out, err = io.StringIO(), io.StringIO()
        with NoEgress() as net, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            try:
                rc = update_cmd.run(a)
            except Blocked:
                rc = -1
        return rc, out.getvalue() + err.getvalue(), net.attempts

    def test_update_command_refuses_without_network(self) -> None:
        comp = str(Path(self.tmp.name) / "components")
        for argv in (["update", "--check", "--output", "json", "--components-dir", comp],
                     ["update", "--output", "json", "--components-dir", comp, "--feed",
                      "https://example.invalid/haro-feed.json"],
                     ["components", "update", "--output", "json", "--components-dir", comp]):
            rc, text, attempts = self._run_update(argv)
            self.assertEqual(attempts, [], f"{argv}: {attempts}")
            self.assertNotEqual(rc, 0, f"{argv}: {text}")
            self.assertIn("turned off", text, f"{argv}: {text}")
            body = json.loads(text.strip().splitlines()[-1])
            self.assertFalse(body["ok"])

    def test_daily_check_never_starts(self) -> None:
        from haro_control import engine_update
        called = []
        root = Path(self.tmp.name) / "components"
        root.mkdir()
        before = {t.ident for t in threading.enumerate()}
        with NoEgress() as net:
            t = engine_update.start_daily_check(on_done=lambda: called.append(1), root=root)
            if t is not None:
                t.join(10)
        self.assertIsNone(t)
        self.assertEqual({t.ident for t in threading.enumerate()} - before, set())
        self.assertEqual(called, [])
        self.assertEqual(net.attempts, [])
        self.assertEqual(sorted(p.name for p in root.rglob("*")), [])

    def test_no_update_key_is_trusted(self) -> None:
        from haro_control import signing
        self.assertEqual(signing.load_trusted_keys(environ={}), {})
        keys = json.loads((COMMON / "haro_control" / "update_keys.json").read_text(encoding="utf-8"))
        self.assertEqual(keys.get("keys"), [])
        self.assertFalse(keys.get("app_minisign_public"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
