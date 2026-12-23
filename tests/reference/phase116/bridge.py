"""Single-process CPU bridge to the independent Phase 116 oracle and compile logs."""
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
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1")
parser = argparse.ArgumentParser()
parser.add_argument("--spec", required=True, type=Path)
parser.add_argument("--build", required=True, type=Path)
opts = parser.parse_args()
spec, binary = opts.spec.resolve(), opts.build.resolve()
tmp = Path(tempfile.mkdtemp(prefix="phase116-", dir=binary))
root = next(d for d in Path(__file__).resolve().parents if (d/"src/skill_sleep_probes.cu").is_file())
sys.path.insert(0, str(spec))
import base116 as base
base.T = tmp
import parity116 as parity
import gate116 as gate
import cuda116 as cuda
import memory116 as memory
import history116 as history
import journal116 as journal
import skills116 as skills
base.B = tmp
os.environ.update(TEMP=str(tmp), TMP=str(tmp), LEAN_NUM_THREADS="1", LEAN_PATH=str(tmp))
os.chdir(tmp)
for file in ("P116Theorems.lean", "Replay116.lean", "Core116.lean", "lean_checks.json", "replay.log",
             "axioms.log", "build.log", "rejections.log", "recipes116.json", "sass_audit.csv",
             "breakeven116.csv", "limits116.csv", "fixtures116.txt"):
    shutil.copyfile(spec/file, tmp/file)
shutil.copyfile(root/"src/skill_sleep_probes.cu", tmp/"Probes116.cu")
for sm in (75,86,89,120):
    for ext in ("log","res","sass"):
        name = f"sm_{sm}.{ext}"
        own = binary.parent/"cuda116"/name
        stage = binary/("skill_sleep_probes_sm"+name[3:])
        shutil.copyfile(stage if stage.is_file() else own, tmp/name)


def run(*args):
    subprocess.run(list(map(str,args)),cwd=tmp,check=True,timeout=480)


class Contract(unittest.TestCase):
    def test_replay_and_evidence(self):
        rows = parity.fixtures()
        self.assertEqual(len(rows),51251)
        self.assertEqual("".join(" ".join(map(str,k))+"\n" for k in rows).encode(),
                         Path("fixtures116.txt").read_bytes())
        data = "".join(f"{i}\t{k[0]}\t{v}\n" for i,(k,v) in enumerate(rows.items())).encode()
        self.assertEqual(len(data),702331)
        self.assertEqual(data,(spec/"python.tsv").read_bytes())
        Path("python.tsv").write_bytes(data)
        run(binary/"replay116.exe")
        self.assertEqual(data,Path("msvc.tsv").read_bytes())
        lean = spec.parent/"lean-4.36.0-windows/bin/lean.exe"
        run(lean,"-j1","-o","P116Theorems.olean","P116Theorems.lean")
        run(lean,"-j1","--run","Replay116.lean")
        self.assertEqual(data,Path("lean.tsv").read_bytes())
        print("PARITY_OK 51251 rows, 702331 bytes per backend")
        with open("requests116.txt","w",encoding="ascii") as f, open("oracle116.txt","wb") as oracle:
            for op,x,a,b,c in skills.trials():
                print(skills.OPS.index(op),a,b,c,len(x),x[:64].ljust(64,bytes(1)).hex(),file=f)
                oracle.write((str(skills.reference(op,x,a,b,c))+"\n").encode())
        run(binary/"test_phase116.exe","vectors")
        gate.evidence()
        print("Lowering and native 8956/8956")

    def test_gate(self):
        result = gate.exercise()
        self.assertEqual(result, json.loads((spec/"gate116.json").read_text()))
        self.assertEqual([result[k] for k in ("controls","invalid","rejected","escaped")],[238,1169,1169,0])
        print("GATE_OK controls 238 faults 1169")

    def test_resources(self):
        rows = cuda.audit()
        self.assertEqual(len(rows),20)
        self.assertLessEqual(max(r["reg"] for r in rows),12)

    def test_native(self):
        run(binary/"test_phase116.exe")

    def test_geometry(self):
        self.assertEqual(memory.maximum(100000000,4000000000),8192)
        self.assertEqual(memory.maximum(100000000,2000000000),4191)
        self.assertEqual(memory.gpu(),592444032)

    def test_history(self):
        self.assertEqual(history.trace(),json.loads((spec/"history116.json").read_text()))

    def test_moments(self):
        self.assertEqual(memory.trials()["exact_comparisons"],1536)

    def test_journal(self):
        self.assertEqual(journal.controls(),json.loads((spec/"journal116.json").read_text()))


if __name__=="__main__":
    unittest.main(argv=[sys.argv[0]], verbosity=2)
