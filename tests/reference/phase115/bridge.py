"""Offline replay of the independent arithmetic contract. No device access."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_115_THREADS="1")
parser = argparse.ArgumentParser()
parser.add_argument("--spec", required=True, type=Path)
parser.add_argument("--build", required=True, type=Path)
opts = parser.parse_args()
spec = opts.spec.resolve()
binary = opts.build.resolve()
tmp = Path(tempfile.mkdtemp(prefix="phase115-", dir=binary))
sys.path.insert(0, str(spec))
import base115 as base
base.T = tmp
import parity115 as parity
import gate115 as gate
import cuda115 as cuda
base.B = tmp
os.environ.update(TEMP=str(tmp), TMP=str(tmp), LEAN_115_THREADS="1", LEAN_PATH=str(tmp))
os.chdir(tmp)
for file in ("P115Theorems.lean", "Replay115.lean", "fixtures115.txt", "mount115.csv", "branch115.csv", "sketch115.hex", "sass_audit.csv"):
    shutil.copyfile(spec/file, tmp/file)
for sm in (75, 86, 89, 120):
    for ext in ("log", "res", "sass"):
        name = f"sm_{sm}.{ext}"
        own = binary.parent/"cuda115"/name
        stage = binary/("memory_swarm_probes_sm"+name[3:])
        shutil.copyfile(stage if stage.is_file() else own, tmp/name)


def run(*args):
    subprocess.run(list(map(str, args)), cwd=tmp, check=True, timeout=480)


class Contract(unittest.TestCase):
    def test_replay(self):
        rows = parity.fixtures()
        self.assertEqual(len(rows), 28137)
        self.assertEqual("".join(" ".join(map(str, k))+"\n" for k in rows).encode(),
                         Path("fixtures115.txt").read_bytes())
        data = "".join(f"{i}\t{k[0]}\t{v}\n" for i, (k, v) in enumerate(rows.items())).encode()
        self.assertEqual(len(data), 344449)
        self.assertEqual(data, (spec/"python.tsv").read_bytes())
        run(binary/"replay115.exe")
        self.assertEqual(data, Path("msvc.tsv").read_bytes())
        lean = spec.parent/"lean-4.36.0-windows/bin/lean.exe"
        run(lean, "-j1", "-o", "P115Theorems.olean", "P115Theorems.lean")
        run(lean, "-j1", "--run", "Replay115.lean")
        self.assertEqual(data, Path("lean.tsv").read_bytes())
        print("PARITY_OK 28137 rows, 344449 bytes per backend")

    def test_gate(self):
        gate.main()
        summary = json.loads(Path("gate115.json").read_text())
        self.assertEqual(summary, json.loads((spec/"gate115.json").read_text()))
        self.assertEqual([summary[k] for k in ("positive", "invalid", "rejected", "escaped")],
                         [101, 2542, 2542, 0])

    def test_resources(self):
        rows = cuda.audit()
        self.assertEqual(len(rows), 28)

    def test_native(self):
        run(binary/"test_phase115.exe")

    def test_packets_and_ranking(self):
        import rag115 as rag
        import bus115 as bus
        import struct
        result = rag.checkAPI()
        self.assertEqual((result["selected"], result["permutations"]), (609, 32))
        self.assertEqual(Path("selected115.csv").read_bytes(), (spec/"selected115.csv").read_bytes())
        rows = rag.readcsv("selected115.csv")
        with Path("selected.in").open("w", encoding="ascii") as out:
            for row in rows:
                print((int(row["doc"]) << 16) | int(row["page"]), file=out)
        with Path("frames.in").open("wb") as out:
            for p in (1, 2, 3):
                for cross in (False, True):
                    route = bus.route(cross)
                    data = bus.frame(p, route)
                    rows = bus.validate(data, route, p, data)
                    out.write(data)
                    for row in rows:
                        out.write(struct.pack("<%dH" % len(row), *row))
        run(binary/"test_phase115.exe", "vectors")

    def test_ledger(self):
        import swarm115
        self.assertEqual(swarm115.run()["freed_entries"], 2491)
        self.assertEqual(Path("branch115.csv").read_bytes(), (spec/"branch115.csv").read_bytes())

    def test_causal_repair(self):
        import rag115
        self.assertEqual(rag115.cold()["after_diff"], 0)

    def test_http_contract(self):
        import importlib.util
        path = Path(__file__).resolve()
        script = (path.parents[2] if path.name == "bridge.py" else path.parent/"tests")/"test_memory_swarm.py"
        info = importlib.util.spec_from_file_location("memory_api_tests", script)
        suite = importlib.util.module_from_spec(info)
        info.loader.exec_module(suite)
        result = unittest.defaultTestLoader.loadTestsFromModule(suite).run(unittest.TestResult())
        self.assertTrue(result.wasSuccessful(), result.errors + result.failures)
        self.assertEqual(result.testsRun, 6)
        import ctx115
        from serve.memory_swarm import root_layout
        for medium in (0, 1):
            for n in (65536, 262144, 1048576, 2097152, 4194304):
                self.assertEqual(root_layout(5, 7, 13, n, (2, 3, 1, 5, 6)+(1,)*7, medium),
                                 ctx115.root((13, 5, 7, n), medium))
        self.assertEqual(ctx115.pointer_test()["private_checks"], 1024)

if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
