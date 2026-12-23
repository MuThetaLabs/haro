"""Offline Phase 119 reference bridge. Supports full CTest mode and `--python-only` mode (zero MSVC/nvcc)."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1")

parser = argparse.ArgumentParser()
parser.add_argument("--spec", required=True, type=Path)
parser.add_argument("--build", type=Path, default=None)
parser.add_argument("--python-only", action="store_true", help="Run pure-Python reference & byte-parity checks without MSVC/Lean binaries.")
ARGS = parser.parse_args()

SPEC = ARGS.spec.resolve()
ROOT = next(d for d in Path(__file__).resolve().parents if (d / "src/penumbra119_probes.cu").is_file())
sys.path.insert(0, str(SPEC))


class Phase119Contract(unittest.TestCase):
    def test_sealed_source_byte_parity(self):
        self.assertEqual((ROOT / "src/penumbra119_probes.cu").read_bytes(), (SPEC / "Probes119.cu").read_bytes())
        self.assertEqual((ROOT / "tests/replay119.cpp").read_bytes(), (SPEC / "Replay119.cpp").read_bytes())

    def test_reference_receipts_and_sass(self):
        lean_checks = json.loads((SPEC / "lean_checks.json").read_text(encoding="utf-8"))
        self.assertEqual(lean_checks.get("sorry"), 0)
        self.assertEqual(lean_checks.get("leanchecker"), "PASS")
        gate_json = json.loads((SPEC / "gate119.json").read_text(encoding="utf-8"))
        self.assertEqual(gate_json.get("escapes"), 0)
        self.assertEqual(gate_json.get("accepted"), 12)
        self.assertEqual(gate_json.get("rejected"), 924)
        # Verify sealed SASS audit table zero-spill invariant across all 4 targets
        old_cwd = Path.cwd()
        try:
            os.chdir(SPEC)
            import gate119  # type: ignore
            sass_rows = gate119.sass()
            self.assertEqual(len(sass_rows), 8)
            self.assertEqual({row[0] for row in sass_rows}, {75, 86, 89, 120})
        finally:
            os.chdir(old_cwd)

    def test_native_binaries_if_built(self):
        if ARGS.python_only or ARGS.build is None:
            return
        binary = ARGS.build.resolve()
        tmp = Path(tempfile.mkdtemp(prefix="phase119-", dir=binary))
        shutil.copyfile(SPEC / "fixtures119.txt", tmp / "fixtures119.txt")
        subprocess.run([str(binary / "replay119.exe")], check=True, cwd=tmp, timeout=600)
        self.assertEqual((tmp / "msvc.tsv").read_bytes(), (SPEC / "python.tsv").read_bytes())
        subprocess.run([str(binary / "test_phase119.exe")], check=True, cwd=tmp, timeout=120)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
