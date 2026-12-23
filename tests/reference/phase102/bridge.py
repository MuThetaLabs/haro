"""Run the original Phase 102 gate and compare it to independent C++ execution."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import runpy
import struct
import subprocess
import sys
import unittest

sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def table(path):
    with path.open(newline="",encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def run_lines(option,rows):
    data="".join(" ".join(map(str,r))+"\n" for r in rows)
    return subprocess.check_output([EXE,option],input=data,text=True,cwd=CFG.out,timeout=60).splitlines()


class OfficialTests(unittest.TestCase):
    def test_cli_check(self):
        output=subprocess.check_output([sys.executable,"-X","utf8","-B",str(CFG.spec/"gate102.py"),
                        "--check",str(CFG.spec/"control102.json")],cwd=CFG.out,timeout=60)
        self.assertIn(b"PASS offline fixture only",output)

    def test_cli_self_test(self):
        argv=sys.argv
        try:
            sys.argv=["gate102.py","--self-test"]
            runpy.run_path(str(CFG.spec/"gate102.py"),run_name="__main__")
        finally:
            sys.argv=argv
        result=read(CFG.out/"gate102_checks.json")
        self.assertEqual(result,read(CFG.spec/"gate102_checks.json"))
        self.assertEqual((result["valid"],result["rejected"],result["invalid"],
                          result["accepted_invalid"]),(360,422,422,0))
        for name in ("valid102.csv","mutations102.csv"):
            self.assertEqual(table(CFG.spec/name),table(CFG.out/name))
        self.assertEqual(read(CFG.spec/"control102.json"),read(CFG.out/"control102.json"))

    def test_placement_decisions(self):
        import gate102
        cases=table(CFG.spec/"valid102.csv")
        requests=[]
        for row in cases:
            cfg={k:int(v) for k,v in row.items() if k!="action"}
            data=gate102.plan(cfg)["cutover"]
            x=[data[k] for k in ("cap","used","next","future_bytes","evacuate")]
            requests.append(x+[int(data["pinned_ok"])])
        self.assertEqual(len(requests),360)
        self.assertEqual(run_lines("--actions",requests),[r["action"] for r in cases])

    def test_reference_schedules(self):
        import state102
        state102.run()
        self.assertEqual(read(CFG.spec/"state102.json"),read(CFG.out/"state102.json"))
        for name in ("moves102.csv","leases102.csv"):
            self.assertEqual(table(CFG.spec/name),table(CFG.out/name))

    def test_watermark_history(self):
        import pressure102
        pressure102.run()
        self.assertEqual(read(CFG.spec/"pressure102.json"),read(CFG.out/"pressure102.json"))
        self.assertEqual(table(CFG.spec/"break_even102.csv"),table(CFG.out/"break_even102.csv"))


class PlanningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=table(CFG.spec/"memory102.csv")
        cls.panels=run_lines("--memory",[(r["sm"],r["N"],r["slots"],r["T"],
                             int(r["route"]=="Splat"),r["common_cells"]) for r in cls.rows])

    def test_all_byte_columns(self):
        self.assertEqual(len(self.rows),480)
        self.assertEqual(len(self.panels),len(self.rows))
        for i,(r,line) in enumerate(zip(self.rows,self.panels)):
            self.assertEqual(list(r.values())[6:-1],line.split()[:18],i)

    def test_crossovers(self):
        observed={}
        for r,line in zip(self.rows,self.panels):
            if r["T"]=="8" and r["route"]=="full" and r["common_cells"]=="0":
                observed[r["sm"],r["N"],r["slots"]]=line.split()[18:]
        self.assertEqual(len(observed),36)
        for r in table(CFG.spec/"break_even102.csv"):
            want=[r[x] for x in ("plain_scratch_B","prefix_for_positive","prefix_to_beat_plain",
                                  "prefix_if_overlapping")]
            self.assertEqual(observed[r["sm"],r["N"],r["C"]],want)
        self.assertEqual(observed["86","2097152","3"],["4525312","692","2460","2460"])


class SelectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.proc=subprocess.Popen([EXE,"--rank"],stdin=subprocess.PIPE,stdout=subprocess.PIPE,cwd=CFG.out)

    @classmethod
    def tearDownClass(cls):
        cls.proc.stdin.close()
        extra=cls.proc.stdout.read(1)
        cls.proc.stdout.close()
        if cls.proc.wait(timeout=30) or extra:
            raise RuntimeError("unexpected rank bridge termination")

    def query(self,w,n):
        self.assertEqual(w.size,n//4+1)
        self.proc.stdin.write(struct.pack("<I",n))
        self.proc.stdin.write(w.astype("<u4",copy=False).tobytes())
        self.proc.stdin.flush()
        k,=struct.unpack("<I",self.proc.stdout.read(4))
        self.assertLessEqual(k,2051)
        return np.frombuffer(self.proc.stdout.read(4*k),dtype="<u4")

    def compare(self,w,n):
        import radix102
        y=self.query(w,n)
        self.assertEqual(len(y),min(n,2051))
        self.assertTrue(np.all(y[1:]>y[:-1]))
        self.assertTrue(np.array_equal(y,radix102.oracle(w,n)),n)
        return len(y)

    def test_ties_boundaries(self):
        for n in (1,2,3,4,7,2048,2050,2051,2052,2053,2054,2055,86015,86016,86017):
            for v in (0,0x80000000,1,0x80000001,0x3f800000,0xff7fffff):
                self.compare(np.full(n//4+1,v,dtype="<u4"),n)

    def test_all_lengths_and_tails(self):
        import radix102
        rng=np.random.default_rng(102)
        words=ids=0
        for exponent in range(16,23):
            for residue in range(4):
                n=2**exponent-residue
                count=n//4+1
                mixed=np.resize(np.array([0,2**31,1,2**31+1,0x7f7fffff,0xff7fffff],"<u4"),count)
                normal=rng.standard_normal(count,dtype=np.float32).view("<u4")
                tied=rng.integers(0,9,count).astype("<f4").view("<u4")
                tied[-1]=0x4e6e6b28
                for v in (mixed,normal,tied,np.zeros(count,"<u4")):
                    ids+=self.compare(v,n)
                    words+=count
                if exponent<=18 or n==4194304:
                    self.assertTrue(np.array_equal(radix102.radix(tied,n,True),self.query(tied,n)))
        self.assertGreaterEqual(words,100000)
        print(f"64K..4M independent numeric oracle words={words} ids={ids} diffs=0")

    def test_partial_equal_key_quota(self):
        for n in range(2052,2069):
            words=np.zeros(n//4+1,dtype="<u4")
            words[-1]=0x7f7fffff
            result=self.query(words,n)
            r=n%4
            want=np.r_[np.arange(2051-r),np.arange(n-r,n)]
            self.assertTrue(np.array_equal(result,want))

    def test_invalid_scores_even_on_dead_rows(self):
        for n in (1,2053,65536,4194304):
            for j in (0,1,n//8,n//4):
                for bad in (0xff800000,0x7f800000,0x7fc00000,0xff800001):
                    w=np.zeros(n//4+1,dtype="<u4")
                    w[min(n//4,j)]=bad
                    self.assertEqual(len(self.query(w,n)),0)

    def test_phase_controls(self):
        import gate102
        for k in range(4):
            fixture=gate102.plan(dict(c=2,s=0,sm=86,test=1,k=k,depth=262144))["selection"]
            self.assertEqual(self.query(np.array(fixture["words"],"<u4"),fixture["N"]).tolist(),
                             fixture["ids"])


class AssemblyTests(unittest.TestCase):
    def setUp(self):
        if not CFG.sass:
            self.skipTest("compiler evidence needs --sass")

    def test_twelve_entries(self):
        import audit_cuda
        checked=audit_cuda.audit(CFG.out)
        self.assertEqual(checked,read(HERE/"sass_compile_audit.json"))
        self.assertEqual(len(checked["kernels"]),12)
        for r in checked["kernels"]:
            if r["kernel"]=="h102_scores":
                self.assertEqual((r["FFMA"],r["FMUL"]),(12,4))

    def test_bad_evidence(self):
        import audit_cuda as a
        stem=CFG.out/"qsa_radix_topk_sm86"
        log,sass,res=[stem.with_suffix(x).read_text() for x in (".log",".sass",".res")]
        args=(86,a.KERNELS["qsa_radix_topk"])
        for op in ("LDL.64","STL","LDLXYZ","LD.LOCAL"):
            with self.assertRaises(RuntimeError):
                a.parse(*args,log,sass.replace("EXIT",op+"; EXIT"),res)
        with self.assertRaises(RuntimeError):
            a.parse(*args,log.replace("0 bytes spill loads","4 bytes spill loads"),sass,res)
        with self.assertRaises(RuntimeError):
            a.parse(*args,re.sub(r"Used \d+ registers","Used 65 registers",log),sass,
                    re.sub(r"REG:\d+","REG:65",res))
        with self.assertRaises(RuntimeError):
            a.parse(*args,log,sass.replace("FFMA","FADD"),res)
        with self.assertRaises(RuntimeError):
            a.parse(75,args[1],log,sass,res)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--spec",type=Path,required=True)
    ap.add_argument("--sass",action="store_true")
    CFG=ap.parse_args()
    CFG.out=CFG.out.resolve(strict=True)
    CFG.spec=CFG.spec.resolve(strict=True)
    if CFG.out.is_relative_to(ROOT) or CFG.out.is_relative_to(CFG.spec):
        ap.error("use separate scratch space")
    EXE=str(CFG.out/("test_phase102_modules.exe" if os.name=="nt" else "test_phase102_modules"))
    sys.path[:0]=[str(CFG.spec),str(HERE)]
    # Imported readers keep their original B. Only the reference output
    # functions in base102 write files. Direct them to scratch before use.
    import base102,gate102,state102,pressure102
    base102.B=CFG.out
    if gate102.B!=CFG.spec or state102.B!=CFG.spec:
        raise RuntimeError("unexpected reference directory")
    unittest.main(argv=[sys.argv[0]],verbosity=2)
