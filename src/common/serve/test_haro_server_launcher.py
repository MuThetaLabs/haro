#!/usr/bin/env python3
"""bin/haro-server starts the same HTTP server command on both backends.

  CUDA:  bin/haro-server --port N ...  ->  $PYTHON -m serve.server --engine haro --port N ...  (PYTHONPATH = src/common, src/common/tools)
  Metal: bin/haro-server --port N ...  ->  $HARO_SERVER_BIN --port N ...                          (the native server)
  Port 8080 is added when no --port is given.

The engine and the server never start: PYTHON and HARO_SERVER_BIN point at a stand-in that records its arguments.
Run (CPU only, offline):  python src/common/serve/test_haro_server_launcher.py
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(os.environ.get("HARO_TEST_REPO") or Path(__file__).resolve().parents[3])
LAUNCHER = REPO / "bin" / "haro-server"
LAUNCHER_CMD = REPO / "bin" / "haro-server.cmd"
SH = shutil.which("sh")

RECORDER = """#!/bin/sh
out=${HARO_TEST_RECORD:?}
: > "$out"
for a in "$@"; do printf '%s\\n' "$a" >> "$out"; done
printf 'PYTHONPATH=%s\\n' "${PYTHONPATH:-}" >> "$out"
exit 0
"""
RECORDER_CMD = "@echo off\r\n>\"%HARO_TEST_RECORD%\" echo %*\r\n>>\"%HARO_TEST_RECORD%\" echo PYTHONPATH=%PYTHONPATH%\r\nexit /b 0\r\n"


@unittest.skipUnless(SH, "no POSIX sh on this machine")
class LauncherSh(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="haro-launcher-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.rec = self.tmp / "record.txt"
        self.fake = self.tmp / "fake-program"
        self.fake.write_text(RECORDER, encoding="utf-8", newline="\n")
        self.fake.chmod(0o755)

    def run_launcher(self, args: list[str], **env: str) -> tuple[int, list[str], str]:
        e = {k: v for k, v in os.environ.items() if not k.startswith("HARO_")}
        e.update({"HARO_TEST_RECORD": str(self.rec), "CUDA_VISIBLE_DEVICES": "-1"}, **env)
        p = subprocess.run([SH, str(LAUNCHER), *args], env=e, capture_output=True, text=True, timeout=60)
        lines = self.rec.read_text(encoding="utf-8").splitlines() if self.rec.exists() else []
        return p.returncode, lines, p.stderr

    def test_launcher_exists(self) -> None:
        self.assertTrue(LAUNCHER.is_file(), LAUNCHER)
        self.assertTrue(LAUNCHER.read_bytes().startswith(b"#!/bin/sh\n"))
        self.assertNotIn(b"\r\n", LAUNCHER.read_bytes())

    def test_cuda_default_port(self) -> None:
        rc, got, err = self.run_launcher(["--config", "engine.json"], HARO_BACKEND="cuda", PYTHON=str(self.fake))
        self.assertEqual(rc, 0, err)
        self.assertEqual(got[:7], ["-m", "serve.server", "--engine", "haro", "--port", "8080", "--config"])
        pp = got[-1].split("=", 1)[1].replace("\\", "/")
        self.assertIn("src/common", pp)
        self.assertIn("src/common/tools", pp)

    def test_cuda_port_given(self) -> None:
        for args in (["--port", "9000"], ["--port=9001"]):
            rc, got, err = self.run_launcher(args + ["--host", "0.0.0.0"], HARO_BACKEND="cuda", PYTHON=str(self.fake))
            self.assertEqual(rc, 0, err)
            self.assertEqual(got[:4], ["-m", "serve.server", "--engine", "haro"])
            self.assertEqual(got[4:-1], args + ["--host", "0.0.0.0"])

    def test_metal_same_command(self) -> None:
        rc, got, err = self.run_launcher(["-m", "model.gguf"], HARO_BACKEND="metal", HARO_SERVER_BIN=str(self.fake))
        self.assertEqual(rc, 0, err)
        self.assertEqual(got[:-1], ["--port", "8080", "-m", "model.gguf"])
        rc, got, err = self.run_launcher(["--port", "8081"], HARO_BACKEND="metal", HARO_SERVER_BIN=str(self.fake))
        self.assertEqual((rc, got[:-1]), (0, ["--port", "8081"]))

    def test_metal_missing_binary(self) -> None:
        rc, got, err = self.run_launcher(["--port", "8080"], HARO_BACKEND="metal",
                                         HARO_SERVER_BIN=str(self.tmp / "missing"))
        self.assertEqual(rc, 2)
        self.assertIn("build_metal_macos.sh", err)
        self.assertEqual(got, [])

    def test_unknown_backend(self) -> None:
        rc, got, err = self.run_launcher([], HARO_BACKEND="rocm", PYTHON=str(self.fake))
        self.assertEqual(rc, 2)
        self.assertIn("cuda or metal", err)


@unittest.skipUnless(os.name == "nt", "the .cmd launcher runs on Windows")
class LauncherCmd(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="haro-launcher-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.rec = self.tmp / "record.txt"
        self.fake = self.tmp / "fake-python.cmd"
        self.fake.write_bytes(RECORDER_CMD.encode("ascii"))

    def run_cmd(self, args: list[str]) -> tuple[int, str]:
        e = {k: v for k, v in os.environ.items() if not k.startswith("HARO_")}
        e.update({"HARO_TEST_RECORD": str(self.rec), "PYTHON": str(self.fake), "CUDA_VISIBLE_DEVICES": "-1"})
        p = subprocess.run(["cmd", "/d", "/c", str(LAUNCHER_CMD), *args], env=e, capture_output=True, text=True,
                           timeout=60)
        return p.returncode, self.rec.read_text(encoding="utf-8", errors="replace") if self.rec.exists() else ""

    def test_cmd_line_endings(self) -> None:
        data = LAUNCHER_CMD.read_bytes()
        self.assertEqual(data.count(b"\n"), data.count(b"\r\n"))

    def test_cmd_default_port(self) -> None:
        rc, text = self.run_cmd(["--config", "engine.json"])
        self.assertEqual(rc, 0, text)
        first = text.splitlines()[0].split()
        self.assertEqual(first, ["-m", "serve.server", "--engine", "haro", "--port", "8080", "--config", "engine.json"])
        self.assertIn("src\\common\\tools", text)

    def test_cmd_port_given(self) -> None:
        rc, text = self.run_cmd(["--port", "9000"])
        self.assertEqual(rc, 0, text)
        self.assertEqual(text.splitlines()[0].split(), ["-m", "serve.server", "--engine", "haro", "--port", "9000"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
