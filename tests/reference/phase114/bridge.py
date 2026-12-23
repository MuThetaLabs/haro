"""Replay the independent public arithmetic contract. CPU only, no model inputs."""
import argparse
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1")
parser=argparse.ArgumentParser()
parser.add_argument("--spec",required=True,type=Path)
parser.add_argument("--build",required=True,type=Path)
opts=parser.parse_args()
spec=opts.spec.resolve()
binary=opts.build.resolve()
tmp=Path(tempfile.mkdtemp(prefix="planes-",dir=binary))
sys.path.insert(0,str(spec))
import base114
base114.T=tmp
import parity114 as parity
import gate114 as gate
import planes114 as ref
import paging114 as paging
base114.B=tmp
os.environ.update(TEMP=str(tmp),TMP=str(tmp),LEAN_NUM_THREADS="1",LEAN_PATH=str(tmp))
os.chdir(tmp)
for file in ("P114Theorems.lean","Replay114.lean","fixtures114.txt","traffic114.csv",
             "resident114.csv","experts114.csv","coupled114.csv","independent114.csv"):
    shutil.copyfile(spec/file,tmp/file)
for sm in (75,86,89,120):
    for ext in ("log","res","sass"):
        name=f"sm_{sm}.{ext}"
        own=binary.parent/"cuda114"/name
        stage=binary/("progressive_probes_"+name)
        shutil.copyfile(stage if stage.is_file() else own,tmp/name)

def run(*args):
    subprocess.run([str(a) for a in args],cwd=tmp,check=True,timeout=480)

class Contract(unittest.TestCase):
    def test_replay(self):
        rows=parity.fixtures()
        self.assertEqual(len(rows),39259)
        self.assertEqual("".join(" ".join(map(str,k))+"\n" for k in rows).encode(),Path("fixtures114.txt").read_bytes())
        data="".join(f"{i}\t{k[0]}\t{v}\n" for i,(k,v) in enumerate(rows.items())).encode()
        self.assertEqual(len(data),564215)
        self.assertEqual(data,(spec/"python.tsv").read_bytes())
        run(binary/"replay114.exe")
        self.assertEqual(data,Path("msvc.tsv").read_bytes())
        lean=spec.parent/"lean-4.36.0-windows/bin/lean.exe"
        run(lean,"-j1","-o","P114Theorems.olean","P114Theorems.lean")
        run(lean,"-j1","--run","Replay114.lean")
        self.assertEqual(data,Path("lean.tsv").read_bytes())
        print("PARITY_OK 39259 rows, 564215 bytes per backend")
    def test_planes(self):
        rng=random.Random(331)
        expected=bytearray()
        with open("native.in","wb") as fp:
            for mode in (0,1):
                expected.extend(ref.header(ref.BLOCKS,mode))
                for _ in range(1024):
                    scale=rng.randrange(1,0x7c00)
                    cols=[ref.join(rng.randrange(16),rng.randrange(4),rng.randrange(16 if mode else 4),mode) for _ in range(64)]
                    records=[(ref.pack(v,k),scale) for v,k in zip(zip(*cols),(4,6,8))]
                    for packed,h in records:fp.write(h.to_bytes(2,"little")+packed)
                    expected.extend(b"".join(ref.write_block(records,mode)))
        run(binary/"vectors114.exe")
        self.assertEqual(Path("planes.out").read_bytes(),bytes(expected))
    def test_verifier(self):
        gate.tests()
        summary=json.loads(Path("gate114.json").read_text())
        self.assertEqual([summary[k] for k in ("positive","invalid","rejected","escaped")],[166,1707,1707,0])
    def test_resources(self):
        self.assertEqual(len(gate.resources()),32)
        self.assertEqual(paging.HEAD_BUDGET,1585152)
    def test_traffic(self):
        self.assertEqual(317718528*1000//(66*983040*8),612)
        self.assertEqual(round(100*(1-317718528/(66*983040*8)),3),38.788)
    def test_native(self):
        run(binary/"test_phase114.exe")

if __name__=="__main__":
    unittest.main(argv=[sys.argv[0]],verbosity=2)
