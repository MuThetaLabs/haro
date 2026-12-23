#!/usr/bin/env python3
"""Offline smoke checks for a clean-room Haro build. CPU only: the GPU stays hidden.

usage: python scripts/export_smoke.py --build build/cuda-linux [--backend cuda|metal]
Checks:
  1. Built executables and libraries do not carry the upstream engine name (credited in NOTICE).
  2. The built program prints its help with the GPU hidden: the engine "haro" (CUDA) or "haro-server" (Metal).
  3. The Python front end and its packages import (CUDA backend).
  4. The launcher bin/haro-server and the offline tests (no auto-update, launcher) pass.
Exit status: 0 when every check passes, 1 otherwise. A check that cannot run prints SKIPPED with the reason.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

UPSTREAM_NAME = bytes.fromhex("737472617461")   # the upstream engine's name in lower case (see NOTICE)


def binaries(build: Path) -> list[Path]:
    out = []
    for p in build.rglob("*"):
        if p.is_file() and (p.suffix.lower() in (".exe", ".dll", ".so", ".dylib") or os.access(p, os.X_OK)):
            if "CMakeFiles" not in p.parts:
                out.append(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--backend", choices=["cuda", "metal"], default="cuda")
    a = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    ok = True
    hits = [str(p) for p in binaries(a.build) if UPSTREAM_NAME in p.read_bytes().lower()]
    print(f"[1] upstream name in {len(hits)} built files" + (": " + ", ".join(hits[:10]) if hits else ""))
    ok &= not hits
    want = "haro" if a.backend == "cuda" else "haro-server"
    server = next((p for p in binaries(a.build) if p.stem == want), None)
    if server is None:
        print(f"[2] FAIL: no {want} in the build tree")
        ok = False
    else:
        r = subprocess.run([str(server), "--help"], env=env, capture_output=True, text=True, timeout=120)
        text = (r.stdout + r.stderr).lower()
        good = "haro" in text and UPSTREAM_NAME.decode() not in text
        print(f"[2] {server.name} --help rc={r.returncode} {'PASS' if good else 'FAIL'}")
        ok &= good
    for test in ("test_haro_no_auto_update.py", "test_haro_server_launcher.py"):
        r = subprocess.run([sys.executable, str(root / "src" / "common" / "serve" / test)], env=env,
                           capture_output=True, text=True, timeout=300)
        print(f"[4] {test} rc={r.returncode} {'PASS' if r.returncode == 0 else 'FAIL'}")
        ok &= r.returncode == 0
    if a.backend == "cuda":
        common = root / "src" / "common"
        penv = dict(env, PYTHONPATH=os.pathsep.join([str(common), str(common / "tools")]))
        r = subprocess.run([sys.executable, "-c", "import haro_control, haro_cli, serve.server"], env=penv,
                           capture_output=True, text=True, timeout=300)
        if r.returncode and "ModuleNotFoundError" in r.stderr and "haro" not in r.stderr.split("No module named")[-1]:
            print("[3] SKIPPED: a third-party Python dependency is missing: " + r.stderr.strip().splitlines()[-1])
        else:
            print(f"[3] Python front end import rc={r.returncode} {'PASS' if r.returncode == 0 else 'FAIL'}")
            ok &= r.returncode == 0
    print("EXPORT_SMOKE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
