"""CPU cross-checks against the original Phase 103 reference directory."""
import argparse
import csv
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def rows(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def output(*args):
    return subprocess.check_output(args, cwd=OUT, text=True, timeout=90).splitlines()


def fields(lines, key):
    return [line.split()[1:] for line in lines if line.startswith(key+" ")]


def numbers(lines, prefix):
    line, = [line for line in lines if line.startswith(prefix+" ")]
    return {k: int(v) for k, v in re.findall(r"([a-z_]+)=(\d+)", line)}


class HostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = output(EXE, "--trace")
        cls.tables = output(EXE, "--tables")
        cls.memory = {tuple(map(int,x[:4])): tuple(map(int,x[4:]))
                      for x in fields(cls.tables, "memory")}
        (OUT/"host103_trace.txt").write_text("\n".join(cls.records)+"\n", encoding="utf8")
        (OUT/"host103_tables.txt").write_text("\n".join(cls.tables)+"\n", encoding="utf8")

    def test_restore_traces(self):
        reference = [list(r.values()) for r in rows(SPEC/"bridge103.csv")]
        self.assertEqual(fields(self.records, "restore"), reference)
        self.assertEqual(len(reference), 8)
        info = numbers(self.records, "MSVC_HOST_OK")
        self.assertEqual((info["pages"], info["raw_bytes"]), (3840, 141557760))

    def test_negative_guards(self):
        info = numbers(self.records, "MSVC_HOST_OK")
        self.assertGreaterEqual(info["cartridge_rejections"], 200)
        self.assertGreaterEqual(info["bank_rejections"], 200)
        self.assertEqual(info["negatives"], info["cartridge_rejections"]+info["bank_rejections"])
        print("CPU", info)

    def test_all_owner_traces(self):
        reference = [list(r.values()) for r in rows(SPEC/"owner103.csv")]
        self.assertEqual(len(reference), 1024)
        self.assertEqual(fields(self.records, "owner"), reference)
        self.assertEqual(numbers(self.records, "bank"), dict(cycles=1024, premature_unloads_blocked=6144,
                                                            idle=256, busy=768, final_epoch=2049))

    def test_wire_against_gate(self):
        entries = fields(self.tables, "wire")
        self.assertEqual(len(entries), 84)
        seen = set()
        for n, depth, disk, idx, header in entries:
            key = tuple(map(int,(n, depth, disk, idx)))
            self.assertNotIn(key,seen)
            seen.add(key)
            self.assertEqual(header, gate103.chain(*key[:3])[key[3]]["wire"])
            raw = bytes.fromhex(header)
            self.assertEqual(len(raw),256)
            self.assertEqual(raw[184:], bytes(72))

    def test_full_matrix(self):
        refs = rows(SPEC/"memory103.csv")
        self.assertEqual(len(self.memory), 144)
        self.assertEqual(len(refs), 144)
        for r in refs:
            key = tuple(int(r[k]) for k in ("sm","N","K","tip"))
            cols = ("separate_host_B","shared_host_B","host_save_B",
                    "separate_nvme_B","shared_nvme_B","nvme_save_B",
                    "private_working_B","vram_save_B","device_limit_B")
            self.assertEqual(self.memory[key], tuple(int(r[k]) for k in cols), key)

    def test_fixed_budget(self):
        for sm in (75,86,89,120):
            data = self.memory[sm,1048576,8,1048576]
            self.assertEqual(data[:3],(50141886464,8117784576,42024101888))
            self.assertEqual(data[5:8],(41997774848,2172573696,0))

    def test_separate_costs(self):
        for (_,n,k,tip), (ah,bh,dh,ad,bd,dd,live,delta,_) in self.memory.items():
            b, t = base103.layout(n), base103.layout(tip)
            self.assertEqual((ah-bh,ad-bd), (dh,dd))
            self.assertEqual(dh,(k-1)*b["cold"]-b["hostMeta"]-256*(k+1))
            self.assertEqual(dd,(k-1)*b["cold"]-b["diskMeta"]-4096*(k+1))
            self.assertEqual((live,delta),(k*t["expanded"],0))
            if k==1:
                self.assertLess(max(dh,dd),0)


class OriginalGateTests(unittest.TestCase):
    def test_canonical_control(self):
        lines = output(sys.executable, "-X", "utf8", "-B", str(SPEC/"gate103.py"),
                       "--check", str(SPEC/"control103.json"))
        self.assertIn("PASS offline fixture only", lines)

    def test_original_selftest(self):
        # All writes in the original selftest are through base103.put().
        self.assertEqual(base103.B, OUT)
        gate103.selftest()
        checks = read(OUT/"gate103_checks.json")
        self.assertEqual(checks, read(SPEC/"gate103_checks.json"))
        self.assertEqual((checks["controls"],checks["invalid"],checks["rejected"]), (1536,601,601))
        self.assertEqual((checks["zero_window"],checks["one_window"]),(384,1152))
        self.assertEqual(rows(OUT/"valid103.csv"), rows(SPEC/"valid103.csv"))
        self.assertEqual(rows(OUT/"invalid103.csv"), rows(SPEC/"invalid103.csv"))
        self.assertEqual(read(OUT/"control103.json"), read(SPEC/"control103.json"))

    def test_gate_rejects_publication_authority(self):
        case = gate103.make(262144,8,1,4,86,2)
        case["policy"]["launch"] = True
        with self.assertRaises(ValueError):
            gate103.check(gate103.encode(case))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    SPEC = args.spec.resolve(strict=True)
    OUT = args.out.resolve(strict=True)
    if OUT.is_relative_to(SPEC) or OUT.is_relative_to(ROOT):
        parser.error("use a separate scratch directory")
    EXE = str(OUT/("test_phase103_modules.exe" if os.name=="nt" else "test_phase103_modules"))
    sys.path.insert(0,str(SPEC))
    import base103, gate103
    if base103.B!=SPEC or gate103.B!=SPEC:
        raise RuntimeError("unexpected gate location")
    base103.B=OUT
    unittest.main(argv=[sys.argv[0]],verbosity=2)
