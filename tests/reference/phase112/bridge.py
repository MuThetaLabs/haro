# SPDX-License-Identifier: Apache-2.0
"""Regenerate the independent rows in a disposable host build directory."""
from pathlib import Path
import argparse
import contextlib
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1", LEAN_NUM_THREADS="1")
ROOT = next(x for x in Path(__file__).resolve().parents if (x/"tools/lean_mode.py").is_file())
sys.path.insert(0, str(ROOT/"tools"))
import lean_mode as tool

def read(name):
    return json.loads((WORK/name).read_text(encoding="utf8"))

def run(*args):
    proc = subprocess.run(args, cwd=WORK, capture_output=True, timeout=350)
    if proc.returncode:
        raise RuntimeError((proc.stdout+proc.stderr).decode("utf8", "replace")[-800:])
    return proc.stdout

def initialize():
    global WORK, SPEC, HOST, LEAN, DLL, gate, lp, rows, state, tool_config
    p = argparse.ArgumentParser()
    p.add_argument("--build", type=Path, required=True)
    p.add_argument("--spec", type=Path, required=True)
    opts = p.parse_args()
    HOST, SPEC = opts.build.resolve(strict=True), opts.spec.resolve(strict=True)
    if any(HOST.is_relative_to(src) for src in (ROOT,SPEC)):
        raise ValueError("use out-of-source build")
    WORK = Path(tempfile.mkdtemp(dir=HOST, prefix="proof-replay-"))
    os.chdir(WORK)
    LEAN = SPEC.parent/"lean-4.36.0-windows"
    DLL = HOST/"haro_lean_host.dll"
    tool_config = ROOT/"tests/lean112.json"
    sys.path.insert(0, str(SPEC))
    import base112
    base112.B = WORK
    import tools112
    tools112.K = LEAN/"bin"
    os.environ.update(LEAN_PATH=str(WORK), LEAN_SYSROOT=str(LEAN), LEAN_NUM_THREADS="1",
                      TEMP=str(WORK), TMP=str(WORK))
    import gate112 as gate, l2p112 as lp, state112 as state, parity112, oracle112
    if "4.36.0" not in run(LEAN/"bin/lean.exe", "--version").decode():
        raise ValueError("compiler")
    for f in ("memory112.csv","reserve112.csv","times112.csv","P112Theorems.lean","Replay112.lean"):
        shutil.copyfile(SPEC/f, WORK/f)
    with contextlib.redirect_stdout(io.StringIO()):
        lp.metrics()
        state.stress()
        oracle112.attempt(["constructor","exact h","omega","omega"])
        gate.check_kernel()
        gate.tests()
    rows = parity112.fixtures()
    (WORK/"fixtures112.txt").write_bytes("".join(" ".join(map(str,k))+"\n" for k in rows).encode())
    (WORK/"python.tsv").write_bytes("".join(
        f"{j}\t{k[0]}\t{v}\n" for j,(k,v) in enumerate(rows.items())).encode())
    run(HOST/"replay112.exe")
    run(LEAN/"bin/lean.exe","-j1","-M1050","-o","P112Theorems.olean","P112Theorems.lean")
    run(LEAN/"bin/lean.exe","-j1","-M1050","--run","Replay112.lean")

class Bridge(unittest.TestCase):
    def test_all_bytes(self):
        self.assertEqual(len(rows),57868)
        expected=(WORK/"python.tsv").read_bytes()
        self.assertEqual(len(expected),771706)
        self.assertTrue((WORK/"fixtures112.txt").read_bytes()==(SPEC/"fixtures112.txt").read_bytes())
        for name in ("lean.tsv","msvc.tsv","python.tsv"):
            self.assertTrue((WORK/name).read_bytes()==expected==(SPEC/name).read_bytes(),name)
        self.assertEqual(sum(k[0]==4 for k in rows),12282)
        self.assertEqual(read("machine112.json")["total_sequences"],12282)

    def test_oracle_and_gate(self):
        g=read("gate_checks.json")
        self.assertEqual((g["valid"],g["mutated"],g["rejected"],g["false_accept"]),(240,1189,1189,0))
        self.assertEqual(g,json.loads((SPEC/"gate_checks.json").read_text("utf8")))
        self.assertTrue(read("oracle112.json")["accepted"])
        self.assertIn("replaying Witness112",(WORK/"gate_replay.log").read_text("utf8"))

    def test_compilation(self):
        for i in range(16384):
            fields=[lp.digits(i)]
            wire=tool.encode(fields)
            self.assertEqual(wire.encode(),lp.wire(fields))
            self.assertEqual(tool.decode(wire),(tuple(fields[0]),))
        for i in range(16384,17576):
            with self.assertRaises(ValueError):
                tool.decode("L2P1"+lp.chunk(i).decode()+"!")
        example=lp.samples(64)
        self.assertEqual(tool.encode(example).encode(),(SPEC/"example112.l2p1").read_bytes())
        self.assertEqual((WORK/"tokens112.csv").read_bytes(),(SPEC/"tokens112.csv").read_bytes())

    def test_prompt_cost(self):
        count=lp.tokenizer()
        rules=lp.samples(64)
        prose=lp.prose(rules)
        wire=tool.encode(rules)
        self.assertEqual([count(x) for x in (prose,wire,lp.LEGEND+wire)],[2131,102,264])
        for n in (1,2,3,4,5,6,64):
            fields=lp.samples(n)
            plain=lp.prose(fields)
            rendered=tool.choose_prompt(fields,plain,lp.LEGEND,str,count,understands=True)
            self.assertEqual(rendered,plain if n<6 else lp.LEGEND+tool.encode(fields))
        self.assertEqual(tool.choose_prompt(rules,prose,lp.LEGEND,str,count),prose)
        self.assertEqual(tool.choose_prompt(rules,prose,lp.LEGEND,str,count,installed=True,understands=True),wire)

    def test_rollback(self):
        z=read("rollback112.json")
        self.assertEqual((z["trials"],z["fence_rejections"],z["field_controls"]),(30,60,840))
        self.assertEqual(state.charge(262144,0,0,0)["slab"],88275456)

    def test_hks1_abi(self):
        import tools112
        shutil.copyfile(SPEC/"ABI112.cpp",WORK/"ABI112.cpp")
        tree = ROOT if (ROOT/"include/haro/core/continuation_contract.hpp").is_file() else tools112.ST
        tools112.msvc("ABI112", "/O1", "/I"+str(tree/"include"),
                      "/I"+str(tree/"src/cuda/src/kernels/cuda"))
        checked = run(WORK/"ABI112.exe").decode("ascii").splitlines()
        self.assertEqual(checked,[f"{n},{s},{state.hks(spill=s)}" for n in state.CONTEXT for s in (0,1)])

    def test_admission(self):
        plan = tool_config.read_text("utf8")
        self.assertEqual(tool.admission(tool_config)["device_undo"],89565696)
        for key,bad in [('prefix',1),('sequential',1),('private',False),('format','UNKNOWN'),
                        ('max_tokens',4096),('host_undo',0),('device_undo',88275456),
                        ('schema','arbitrary'),('f16_downconv',1),('extra',True)]:
            f=WORK/"untrusted.json"
            f.write_text(json.dumps({**json.loads(plan),key:bad}),encoding="utf8")
            with self.assertRaises(ValueError):
                tool.admission(f)

    def test_service_pin(self):
        for s in ("","sorry","admit","axiom x : False","exact h\nend W112","native_decide",
                  "omega --","   omega","omega\u200b","omega\x00","run_tac"):
            with self.assertRaises(ValueError):
                tool.theorem([s])
        self.assertEqual(tool.theorem(["constructor","omega","omega"]),(SPEC/"Witness112.lean").read_text("utf8"))
        for fields in ([],[[0,0,0,3,0]],[[0,2,1,0,0]],[[0,0,0,2,0]]):
            with self.assertRaises(ValueError):
                tool.authorize(fields,tool.encode(fields))
        with self.assertRaises(ValueError):
            tool.authorize(tool.PIN,tool.encode(tool.PIN[::-1]))

    def test_mode(self):
        data=b"".join((json.dumps(dict(tactic=t,raw_tokens=n))+"\n").encode()
                   for t,n in [("constructor",2),("exact h",3),("omega",2),("omega",2)])
        call=[sys.executable,"-B",ROOT/"tools/lean_mode.py","--lean-mode","--library",DLL,
              "--lean-root",LEAN,"--scratch",WORK]
        env=dict(os.environ,HARO_V12_PLAN=str(tool_config))
        r=subprocess.run(call,capture_output=True,cwd=WORK,env=env,input=data,timeout=180,check=True)
        obj=json.loads(r.stdout)
        self.assertEqual(obj["proof"],["constructor","omega","omega"])
        self.assertEqual([s["outcome"] for s in obj["trace"]],[1,0,1,2])
        self.assertEqual([s["grant"] for s in obj["trace"]],[384,512,512,384])
        self.assertEqual(obj["trace"][-1]["remaining"],131063)
        env.pop("HARO_V12_PLAN")
        r=subprocess.run(call,capture_output=True,cwd=WORK,env=env,input=data,timeout=20)
        self.assertEqual(r.returncode,2)
        self.assertFalse(json.loads(r.stdout)["accepted"])

    def test_rejected_text_stays_private(self):
        cfg=tool.admission(tool_config)
        lib=tool.library(DLL)
        bad=b'{"tactic":"sorry","raw_tokens":2}\n'
        r=tool.session(cfg,lib,LEAN,WORK,io.BytesIO(bad*33))
        self.assertEqual(r["proof"],[])
        self.assertEqual(len(r["trace"]),32)
        self.assertEqual(r["trace"][-1]["remaining"],131072-32*384)
        self.assertNotIn("sorry",json.dumps(r))
        for frame in (b'{"raw_tokens":385}',b'{"raw_tokens":false}',b'{}',
                      b'{"raw_tokens":1,"raw_tokens":1}',b'{"raw_tokens":0}'):
            with self.assertRaises(ValueError):
                tool.session(cfg,lib,LEAN,WORK,io.BytesIO(frame+b"\n"))

if __name__ == "__main__":
    initialize()
    print("Phase 112 replay", WORK, flush=True)
    unittest.main(argv=[sys.argv[0]],verbosity=2)
