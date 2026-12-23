"""Run with -B and a separate --bin tree. No device discovery or model load."""
import argparse
import csv
import inspect
import json
import os
from fractions import Fraction
from pathlib import Path
import re
import struct
import subprocess
import sys
import unittest

os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DEPTHS = (262144, 1048576, 2097152, 4194304)
AP = argparse.ArgumentParser()
AP.add_argument("--bin", required=True, type=Path)
AP.add_argument("--spec", type=Path, help="external read-only Phase 100 reference")
AP.add_argument("--ptxas", action="store_true")
ARGS = None


def host(program, *args):
    exe = ARGS.bin / (program + (".exe" if os.name == "nt" else ""))
    return subprocess.check_output([str(exe), *args], cwd=ARGS.bin, text=True,
                                   encoding="utf8", timeout=100)


def records(program):
    return [json.loads(s) for s in host(program, "--bridge").splitlines()]


def expected_bytes(row):
    n = row["N"]
    tree = row["mode"] == "tree"
    p, u = (n-576)//64, ((n-576)//64+15)//16
    root = ((1152*u+255)//256)*256 if tree else 0
    leaf = (864*p+255)//256*256
    return struct.pack("<8sII6Q2I12I9Q64x", b"HAROW100", 1, 256, 17, 7, n,
                       64+64*p, p, u, 942, 18455, 2048, 40, 16, 2, 256, 32,
                       128, 4, 64, 512, 128 if tree else 0, 48, 66158848,
                       1181952, root, leaf, 36864, row["full_B"], row["disk_full_B"],
                       101, 52)


def independent_route(row, layer):
    # Reconstruct the full resident fixture independently of the C++ reader.
    tree = row["mode"]=="tree"
    p,u = row["pages"],row["superpages"]
    stride=(p*864+255)//256*256
    base=(row["initial_B"]+(layer//4)*stride if tree else
          66158848+(layer//4)*(1181952+stride)+1181952)
    heads=[]
    scores={}
    for head in range(2):
        roots=[u-1]+[(i+layer+65*head)%(u-1) for i in range(127)] if tree else []
        heads.append(roots)
        for parent in roots if tree else range(u):
            for page in range(16*parent,min(16*(parent+1),p)):
                byte=1+((base+(head*p+page)*432)//4096)%251
                score=1000 if page==p-1 else (byte+page+layer)%37
                scores.setdefault(score,[]).append(page)
    # Stable score buckets, first appearance wins a tie, then ascending IDs.
    ids=set()
    for score in sorted(scores,reverse=True):
        for page in scores[score]:
            ids.add(page)
            if len(ids)==48:
                return heads,sorted(ids)
    raise ValueError("insufficient reference candidates")


class Bridge(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.warm = records("test_harow100")
        cls.cold = records("test_cold_start_verify")
        with (ROOT / "tests/layout100.csv").open(encoding="utf8", newline="") as f:
            cls.table = {(int(r["N"]), r["mode"]): r for r in csv.DictReader(f)}

    def test_all_16_transports(self):
        self.assertEqual(len(self.warm), 16)
        self.assertEqual({(r["N"], r["mode"], r["medium"]) for r in self.warm},
                         {(n, t, m) for n in DEPTHS for t in ("tree","flat")
                          for m in ("host","nvme")})

    def test_complete_wire_header(self):
        for r in self.warm:
            self.assertEqual(bytes.fromhex(r["header"]), expected_bytes(r))

    def test_all_byte_columns(self):
        self.assertEqual(len(self.table), 8)
        for r in self.warm:
            ref = self.table[r["N"], r["mode"]]
            for k in ("pages","superpages","initial_B","disk_initial_B","total_B",
                      "disk_total_B","full_B","disk_full_B","resident_start_B"):
                self.assertEqual(r[k], int(ref[k]), k)
            self.assertEqual(10*r["pages"]*36864, int(ref["cold_B"]))
            self.assertEqual(10*48*36864, int(ref["picked_B"]))
            self.assertEqual(r["total_B"]-r["initial_B"]-int(ref["picked_B"]), int(ref["leaves_B"]))
            self.assertEqual(Fraction(r["total_B"],r["full_B"]), Fraction(ref["fraction"]))

    def test_measured_traffic(self):
        for r in self.warm:
            self.assertEqual(len(r["rows"]), 10)
            self.assertEqual(r["dma_B"], r["total_B"])
            self.assertEqual(r["disk_B"], r["disk_total_B"] if r["medium"]=="nvme" else 0)
            for layer in r["rows"]:
                self.assertEqual(len(layer["ids"]), 48)
                self.assertEqual(sorted(set(layer["ids"])), layer["ids"])
                self.assertEqual(layer["ids"][-1], r["pages"]-1)
                for head in layer["roots"]:
                    self.assertEqual(len(set(head)), 128 if r["mode"]=="tree" else 0)
                    if head:
                        self.assertEqual(head[0], r["superpages"]-1)

    def test_four_million_tree(self):
        row = next(r for r in self.warm if r["N"]==4194304 and r["mode"]=="tree"
                   and r["medium"]=="nvme")
        self.assertEqual(row["initial_B"], 125164288)
        self.assertEqual(row["initial_B"]-256-65863680-294912, 59005440)
        self.assertEqual((row["dma_B"],row["full_B"]), (160553728,24847191808))
        self.assertEqual((row["disk_B"],row["disk_full_B"]), (163831808,24952127488))
        self.assertEqual(round(100*row["dma_B"]/row["full_B"],8),0.64616448)

    def test_fifty_match_lengths(self):
        self.assertEqual(len(self.cold),50)
        self.assertEqual({(r["N"],r["A"]) for r in self.cold},
                         {(n,a) for n in (16,32) for a in range(n+1)})
        for r in self.cold:
            y = [(5*i+9)%71 for i in range(r["N"]+1)]
            self.assertEqual(r["release"],y[:r["A"]+1])
            self.assertEqual(r["committed_state"],r["A"])
            self.assertEqual(r["correction"],y[r["A"]])
            self.assertEqual(r["stream_pos"]-r["target_pos"],r["A"]+1)

    def test_host_corruptions(self):
        for name, flag in (("test_harow100","max_ulp=0"),("test_cold_start_verify","max_word_diff=0")):
            line = host(name)
            self.assertIn(flag,line)
            self.assertGreaterEqual(int(re.search(r"negative=(\d+)",line)[1]),50)
            print(line.strip())

    def test_cuda_compilation(self):
        if not ARGS.ptxas:
            self.skipTest("no compiler logs requested")
        for sm in (86,89):
            text = (ARGS.bin / f"sm{sm}.log").read_text("utf8",errors="replace")
            self.assertEqual(text.count(f"for 'sm_{sm}'"),2)
            self.assertIn("scatter_recent_words",text)
            self.assertIn("gather_page_words",text)
            self.assertEqual(text.count("0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"),2)
            self.assertNotRegex(text,r"(?i)(?:fatal|error|warning)\s*:")

    def reference(self):
        if not ARGS.spec:
            self.skipTest("external formal reference omitted")
        import base100, model100, gate100
        for module in (base100,model100,gate100):
            self.assertEqual(Path(inspect.getfile(module)).resolve().parent,ARGS.spec)
        return base100,model100,gate100

    def test_independent_full_routes(self):
        self.routes={}
        for row in self.warm:
            for i, z in enumerate(row["rows"]):
                key=(row["N"],row["mode"],i)
                if key not in self.routes:
                    self.routes[key]=independent_route(row,4*i+3)
                self.assertEqual((z["roots"],z["ids"]),self.routes[key])

    def test_original_model(self):
        _, model, _ = self.reference()
        for (n,mode), expected in self.table.items():
            actual=model.layout(n,int(mode=="tree"))
            self.assertEqual({k:str(v) for k,v in actual.items()},expected)

    def test_original_warm_verifier(self):
        _, _, gate = self.reference()
        reference={}
        for r in self.warm:
            # Supply the measured bytes and selected IDs to a synthetic schedule.
            # The event timestamps and SM labels are reference fixtures.
            w=gate.control(86,r["N"],4,int(r["mode"]=="tree"),r["medium"],16,8)["warm"]
            w.update(summary_B=r["initial_B"],full_B=r["full_B"],disk_full_B=r["disk_full_B"],
                     dma_B=r["dma_B"],disk_B=r["disk_B"],pages=r["pages"])
            for z,obs in zip(w["layers"],r["rows"]):
                key=(r["N"],r["mode"],z["layer"])
                if key not in reference:
                    reference[key]=independent_route(r,z["layer"])
                parents,pages=reference[key]
                z.update(roots=obs["roots"],reference_roots=parents,
                         ids=obs["ids"],reference_ids=pages)
            gate.verify_warm(w,86)
            w["dma_B"]-=1
            with self.assertRaises(ValueError):
                gate.verify_warm(w,86)

    def test_original_scout_verifier(self):
        _, _, gate = self.reference()
        for r in self.cold:
            s=gate.control(89,262144,4,1,"host",r["N"],r["A"])["scout"]
            s.update({k:v for k,v in r.items() if k!="A"})
            s["target"]=[(5*i+9)%71 for i in range(r["N"]+1)]
            gate.verify_scout(s)
            s["release"][-1]^=1
            with self.assertRaises(ValueError):
                gate.verify_scout(s)

    def test_original_mutation_suite(self):
        base, _, gate = self.reference()
        # Only redirect the reference's output directory. Read the fixed
        # drift fixture in its original directory with bytecode disabled.
        original, cwd=base.B,Path.cwd()
        try:
            base.B=ARGS.bin
            os.chdir(ARGS.spec)
            gate.selftest()
        finally:
            base.B=original
            os.chdir(cwd)
        ref=json.loads((ARGS.spec/"gate100_checks.json").read_text("utf8"))
        got=json.loads((ARGS.bin/"gate100_checks.json").read_text("utf8"))
        self.assertEqual(got,ref)
        self.assertEqual((got["positive_controls"],got["rejected"],got["bad_accepted"]),(41,473,0))


if __name__=="__main__":
    ARGS=AP.parse_args()
    ARGS.bin=ARGS.bin.resolve(strict=True)
    if ARGS.bin.is_relative_to(ROOT):
        AP.error("use a separate scratch directory")
    if ARGS.spec:
        ARGS.spec=ARGS.spec.resolve(strict=True)
        if ARGS.bin.is_relative_to(ARGS.spec):
            AP.error("reference must stay read-only")
        sys.path.insert(0,str(ARGS.spec))
    unittest.main(argv=[sys.argv[0]],verbosity=2)
