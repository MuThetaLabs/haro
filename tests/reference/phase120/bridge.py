"""Offline Phase 120 reference bridge. Supports full CTest mode and `--python-only` mode (zero MSVC/nvcc)."""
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
ROOT = next(d for d in Path(__file__).resolve().parents if (d / "src/mih_basis120_probes.cu").is_file())
sys.path.insert(0, str(SPEC))


class Phase120Contract(unittest.TestCase):
    def test_sealed_source_byte_parity(self):
        self.assertEqual((ROOT / "src/mih_basis120_probes.cu").read_bytes(), (SPEC / "Probes120.cu").read_bytes())
        self.assertEqual((ROOT / "tests/replay120.cpp").read_bytes(), (SPEC / "Replay120.cpp").read_bytes())

    def test_reference_receipts_and_gate(self):
        lean_checks = json.loads((SPEC / "lean_checks.json").read_text(encoding="utf-8"))
        self.assertEqual(lean_checks.get("sorry"), 0)
        self.assertEqual(lean_checks.get("leanchecker"), "PASS")
        gate_json = json.loads((SPEC / "gate120.json").read_text(encoding="utf-8"))
        self.assertEqual(gate_json.get("escaped"), 0)
        self.assertEqual(gate_json.get("accepted"), 20)
        self.assertEqual(gate_json.get("rejected"), 1200)
        # Verify sealed SASS audit & cost/control acceptance in pure Python
        old_cwd = Path.cwd()
        try:
            os.chdir(SPEC)
            import cuda120  # type: ignore
            import gate120  # type: ignore
            sas = cuda120.audit()
            self.assertEqual(len(sas), 24)
            self.assertEqual({int(r["arch"]) for r in sas}, {75, 86, 89, 120})
            for r in sas:
                self.assertLessEqual(int(r["reg"]), 32)
                for k in ("stack", "spill_load", "spill_store", "LDL", "STL", "local"):
                    self.assertEqual(int(r[k]), 0)
            self.assertTrue(gate120.accept(gate120.control(89, 4)))
            self.assertFalse(gate120.accept(dict(gate120.control(89, 4), scale=31744)))
        finally:
            os.chdir(old_cwd)

    def test_native_binaries_if_built(self):
        if ARGS.python_only or ARGS.build is None:
            return
        binary = ARGS.build.resolve()
        tmp = Path(tempfile.mkdtemp(prefix="phase120-", dir=binary))
        shutil.copyfile(SPEC / "fixtures120.txt", tmp / "fixtures120.txt")
        subprocess.run([str(binary / "replay120.exe")], check=True, cwd=tmp, timeout=600)
        self.assertEqual((tmp / "msvc.tsv").read_bytes(), (SPEC / "python.tsv").read_bytes())
        subprocess.run([str(binary / "test_phase120.exe")], check=True, cwd=tmp, timeout=120)


if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
