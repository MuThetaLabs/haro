"""Offline reproduction from read-only reference sources. Write only in the build tree."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1")
args=argparse.ArgumentParser()
args.add_argument('--spec',required=True,type=Path)
args.add_argument('--build',required=True,type=Path)
a=args.parse_args()
spec,binary=a.spec.resolve(),a.build.resolve()
tmp=Path(tempfile.mkdtemp(prefix='phase117-',dir=binary))
root=next(d for d in Path(__file__).resolve().parents if (d/'src/scaleshift_probes.cu').is_file())
sys.path.insert(0,str(spec))
import base117 as base
import feedback117 as feedback
import parity117 as parity
import gate117 as gate
import cuda117 as cu
base.B=tmp
os.chdir(tmp)
os.environ.update(TEMP=str(tmp),TMP=str(tmp),LEAN_NUM_THREADS='1',LEAN_PATH=str(tmp))
for f in ('P117Theorems.lean','Replay117.lean','fixtures117.txt','selected117.csv'):
    shutil.copyfile(spec/f,tmp/f)
for sm in (75,86,89,120):
    for ext in ('log','res','sass'):
        name=f'sm_{sm}.{ext}'
        stage=binary/('scaleshift_probes_sm'+name[3:])
        own=binary.parent/'cuda117'/name
        shutil.copyfile(stage if stage.is_file() else own,tmp/name)

def run(*params):
    return subprocess.run(list(map(str,params)),check=True,cwd=tmp,timeout=600,stdout=subprocess.PIPE).stdout

class Contract(unittest.TestCase):
    def test_three_way(self):
        rows=parity.fixtures()
        self.assertEqual(len(rows),42205)
        self.assertEqual(''.join(' '.join(map(str,k))+'\n' for k in rows).encode(),Path('fixtures117.txt').read_bytes())
        data=''.join(f'{i}\t{k[0]}\t{v}\n' for i,(k,v) in enumerate(rows.items())).encode()
        self.assertEqual(len(data),519480)
        self.assertTrue(data==(spec/'python.tsv').read_bytes())
        (tmp/'python.tsv').write_bytes(data)
        run(binary/'replay117.exe')
        lean=spec.parent/'lean-4.36.0-windows/bin/lean.exe'
        run(lean,'-j1','-o','P117Theorems.olean','P117Theorems.lean')
        run(lean,'-j1','--run','Replay117.lean')
        for file in ('lean.tsv','msvc.tsv'):
            self.assertTrue(data==Path(file).read_bytes(),file)
        print('PARITY_OK 42205 rows, 519480 bytes per backend')

    def test_reference_evidence(self):
        old=Path.cwd()
        try:
            os.chdir(spec)
            gate.evidence()
        finally:
            os.chdir(old)

    def test_gate(self):
        result=gate.exercise()
        self.assertEqual(result,json.loads((spec/'gate117.json').read_text()))
        self.assertEqual([result[k] for k in ('controls','invalid','rejected','escaped')],[237,2058,2058,0])
        print('GATE_OK controls 237 faults 2058')

    def test_boundaries(self):
        data=feedback.experiment()
        self.assertEqual(data,json.loads((spec/'feedback117.json').read_text()))
        self.assertEqual(data['comparisons'],294912)
        self.assertEqual(Path('feedback117.csv').read_bytes(),(spec/'feedback117.csv').read_bytes())
        print('T8_OK 294912 state and token comparisons')

    def test_native(self):
        data=run(binary/'test_phase117.exe').decode()
        self.assertIn('294912 committed checks',data)
        print(data.strip())

    def test_compiler(self):
        self.assertEqual((root/'src/scaleshift_probes.cu').read_bytes(),(spec/'Probes117.cu').read_bytes())
        records=cu.audit()
        self.assertEqual(len(records),24)
        for row in records:
            gate.resource(dict(row,store=row['spill_store'],load=row['spill_load']))
        self.assertEqual({r['arch'] for r in records},{75,86,89,120})

if __name__=='__main__':
    unittest.main(argv=[sys.argv[0]],verbosity=2)
