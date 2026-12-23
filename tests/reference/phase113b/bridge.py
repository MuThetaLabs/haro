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
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_113b_THREADS="1")
parser = argparse.ArgumentParser()
parser.add_argument("--spec", required=True, type=Path)
parser.add_argument("--build", required=True, type=Path)
opts = parser.parse_args()
spec = opts.spec.resolve()
binary = opts.build.resolve()
tmp = Path(tempfile.mkdtemp(prefix="phase113b-", dir=binary))
sys.path.insert(0, str(spec))
import base113b as base
base.T = tmp
import parity113b as parity
import gate113b as gate
import cuda113b as cuda
base.B = tmp
os.environ.update(TEMP=str(tmp), TMP=str(tmp), LEAN_113b_THREADS="1", LEAN_PATH=str(tmp))
os.chdir(tmp)
for file in ("P113BTheorems.lean", "Replay113B.lean", "fixtures113B.txt", "scan113b.csv", "docs113b.csv", "hit113b.csv"):
    shutil.copyfile(spec/file, tmp/file)
for sm in (75, 86, 89, 120):
    for ext in ("log", "res", "sass"):
        name = f"sm_{sm}.{ext}"
        own = binary.parent/"cuda113b"/name
        stage = binary/("cold_prefill_probes_sm"+name[3:])
        shutil.copyfile(stage if stage.is_file() else own, tmp/name)


def run(*args):
    subprocess.run(list(map(str, args)), cwd=tmp, check=True, timeout=480)


class Contract(unittest.TestCase):
    def test_replay(self):
        rows = parity.fixtures()
        self.assertEqual(len(rows), 31121)
        self.assertEqual("".join(" ".join(map(str, k))+"\n" for k in rows).encode(),
                         Path("fixtures113B.txt").read_bytes())
        data = "".join(f"{i}\t{k[0]}\t{v}\n" for i, (k, v) in enumerate(rows.items())).encode()
        self.assertEqual(len(data), 384813)
        self.assertEqual(data, (spec/"python.tsv").read_bytes())
        run(binary/"replay113b.exe")
        self.assertEqual(data, Path("msvc.tsv").read_bytes())
        lean = spec.parent/"lean-4.36.0-windows/bin/lean.exe"
        run(lean, "-j1", "-o", "P113BTheorems.olean", "P113BTheorems.lean")
        run(lean, "-j1", "--run", "Replay113B.lean")
        self.assertEqual(data, Path("lean.tsv").read_bytes())
        print("PARITY_OK 31121 rows, 384813 bytes per backend")

    def test_gate(self):
        gate.tests()
        summary = json.loads(Path("gate113b.json").read_text())
        self.assertEqual(summary, json.loads((spec/"gate113b.json").read_text()))
        self.assertEqual([summary[k] for k in ("positive", "invalid", "rejected", "escaped")],
                         [138, 1757, 1757, 0])

    def test_resources(self):
        rows = cuda.audit()
        self.assertEqual(len(rows), 32)

    def test_native(self):
        run(binary/"test_phase113b.exe")

    def test_bpe(self):
        import stream113b as stream
        samples = stream.text_fixtures()
        encode, _, _ = stream.tokenizer(samples)
        with Path("prefixes.in").open("w", encoding="ascii") as f:
            for text in samples:
                raw = text.encode()
                print(len(raw), *raw, file=f)
                for i in range(len(raw)+1):
                    try:
                        complete = raw[:i].decode()
                    except UnicodeDecodeError:
                        print(-1, file=f)
                    else:
                        ids = encode(complete)
                        print(len(ids), *ids, file=f)
        run(binary/"test_phase113b.exe", "splits")
        stream.run()
        self.assertEqual(Path("stream113b.csv").read_bytes(), (spec/"stream113b.csv").read_bytes())

    def test_pool(self):
        import pool113b
        pool113b.run()
        self.assertEqual(Path("pool113b.csv").read_bytes(), (spec/"pool113b.csv").read_bytes())

        with Path("pool.in").open("w", encoding="ascii") as out:
            for row in pool113b.readcsv("pool113b.csv"):
                seed, variant = int(row["seed"]), int(row["kind"])
                rng = pool113b.random.Random(seed)
                gold = pool113b.extend([seed+2, 130, 19, 7, 26, 4], 512)
                print(row["rounds"], file=out)
                for j in range(6, len(gold), 8):
                    for _ in range(3):
                        if variant == 2:
                            print(rng.randrange(len(gold[j:j+32])+1), file=out)
        run(binary/"test_phase113b.exe", "pool")

    def test_scans(self):
        import model113b
        import jacobi113b
        model113b.main()
        jacobi113b.main()
        for table in ("jacobi113b.csv", "docs113b.csv", "scan113b.csv"):
            self.assertEqual(Path(table).read_bytes(), (spec/table).read_bytes())

if __name__ == "__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
