"""Check the separate MSVC host trace against the read-only Phase 104 oracle."""
import argparse
import csv
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                  MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"src/common"))
from serve.slot_class_router import Bounds, EXP, PROD, Refused, SlotClassRouter


def read(file):
    return json.loads(file.read_text(encoding="utf-8-sig"))


def rows(file):
    with file.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def run(*args):
    return subprocess.check_output(args,cwd=OUT,text=True,timeout=90)


def structured(prefix):
    return [x.split()[1:] for x in TRACE if x.startswith(prefix+" ")]


def tokens(plan):
    return tuple(int(v)*1024 for v in plan.split("_"))


class Host(unittest.TestCase):
    def test_guard_count(self):
        line, = structured("MSVC_HOST_OK")
        counts={k:int(v) for k,v in re.findall(r"(\w+)=(\d+)"," ".join(line))}
        self.assertGreaterEqual(counts["negatives"],150)
        self.assertGreater(counts["checks"],counts["negatives"])
        print("MSVC", counts)

    def test_arena_exact(self):
        actual={row[0]:row for row in structured("arena")}
        expected={r["tokens"]:list(r.values()) for r in rows(SPEC/"arena104.csv")}
        self.assertEqual(len(actual),5)
        self.assertEqual(actual,expected)

    def test_all_layouts(self):
        data=structured("layout")
        self.assertEqual(len(data),960)
        got={tuple(x[:3]):tuple(map(int,x[3:])) for x in data}
        self.assertEqual(len(got),960)
        for r in rows(SPEC/"memory104.csv"):
            key=(r["sm"],r["plan"],r["placement"])
            keys=("allocation_count","usable_B","mixed_vram_B","uniform_vram_B","mixed_ram_B",
                  "uniform_ram_B","startup_pinned_B","uniform_startup_pinned_B")
            self.assertEqual(got[key],tuple(int(r[k]) for k in keys),key)
            size=tokens(r["plan"])
            diff=len(size)*size[0]-sum(size)
            mapped=key[2]=="host"
            _,_,v,v0,h,h0,p,p0=got[key]
            self.assertEqual(v0-v,(135 if mapped else 5895)*diff)
            self.assertEqual(h0-h,5760*diff if mapped else 0)
            self.assertEqual(p0-p,5760*diff)
            if key[1]=="256_128_128_128":
                self.assertEqual((v0-v,h0-h,p0-p),
                                 (53084160,2264924160,2264924160) if mapped else (2318008320,0,2264924160))

    def test_admission_sets(self):
        groups={"1":set(),"0":set()}
        for sm,plan,loc,dest,pending,ok in structured("admit"):
            profile="_".join(map(str,tokens(plan)))
            item=(sm,profile,loc,dest,pending)
            self.assertNotIn(item,groups[ok])
            groups[ok].add(item)
        for ok,name,total in (("1","valid104.csv",6650),("0","overbudget104.csv",166)):
            self.assertEqual(len(groups[ok]),total)
            refs={tuple(r[k] for k in ("sm","profile","loc","dest","pending")) for r in rows(SPEC/name)}
            self.assertEqual(groups[ok],refs)

    def test_per_layer_addresses_and_qsa_words(self):
        # Use two independent indexing schemes. The candidate uses physical
        # addresses from the C++ owner. The control uses the uniform slot pitch.
        groups={}
        for plan,*nums in structured("vector"):
            groups.setdefault(plan,[]).append(tuple(map(int,nums)))
        self.assertEqual(len(groups),6)
        count=sentinels=words=changed=0
        for ref in rows(SPEC/"ops104.csv"):
            plan=ref["plan"]
            ns=tokens(plan)
            data=groups[plan]
            self.assertEqual(len(data),int(ref["raw_vectors"]))
            raw,control,addresses,protected={},{},{},{}
            for i,row,page,t,virtual,physical in data:
                pitch=ns[i]//64
                base=sum(ns[:i])*5760
                self.assertEqual(virtual,base+((row*pitch+page)*64+t)*144)
                self.assertNotIn(physical,raw)
                pos=(i*40+row)*ns[0]//64+page
                key=(pos,t)
                self.assertNotIn(key,control)
                values=sim104.qrow(i*223+row*1771+page*103+t*37)
                raw[physical]=control[key]=values
                addresses[i,row,page,t]=physical
                if i==0:
                    protected[physical]=values
                count+=1
            spans=sorted(raw)
            self.assertTrue(all(a+144<=b for a,b in zip(spans,spans[1:])))
            for i,row,page,t,virtual,physical in reversed(data):
                if i:
                    key=((i*40+row)*(ns[0]//64)+page,t)
                    raw[physical]=control[key]=sim104.qrow(i*37+virtual//144+23)
            self.assertTrue(all(raw[p]==value for p,value in protected.items()))
            sentinels+=len(protected)
            for i,n in enumerate(ns):
                p=n//64
                for q in range(10):
                    row=4*q+q%2
                    query=[((a*7+13*q+i)%31-15)/64 for a in range(256)]
                    a,b=[],[]
                    for j,t in ((0,0),(1,63),((p-9)//2,63),(p-10,0)):
                        a.append([raw[addresses[i,r,j,t]] for r in (row,row+2)])
                        b.append([control[(i*40+r)*(ns[0]//64)+j,t] for r in (row,row+2)])
                    self.assertEqual(a,b)
                    reference=sim104.attend(query,b)
                    self.assertEqual(sim104.attend(query,a),reference)
                    words+=len(reference)//4
                    a[1][1]=sim104.qrow(i+q*43)
                    if a==b:
                        a[1][1]=sim104.qrow(i+q*43+1)
                    self.assertNotEqual(sim104.attend(query,a),reference)
                    changed+=1
        self.assertEqual((count,sentinels,words,changed),(7200,2400,46080,180))
        print("QSA vectors",count,"protected",sentinels,"exact FP32 words",words,"changed controls",changed)


class Routing(unittest.TestCase):
    def test_class_truth_table(self):
        roles={"token1":"worker","token2":"operator","token3":"tester","token4":"none"}
        r=SlotClassRouter([262144,131072],roles.get)
        for alias,token,fields in itertools.product(("default","coordinator","subagent","bad",""),
                    roles,([], [PROD], [EXP], [EXP,PROD],[""],[None],["bad"])):
            def chosen():
                return r.classify(token,[("X-Haro-Slot-Class",x) for x in fields],alias)
            try:
                expected=gate104.route(fields,alias,roles[token])
            except ValueError:
                with self.assertRaises(Refused):
                    chosen()
            else:
                self.assertEqual(chosen(),expected)

    def test_all_control_routes(self):
        # The server chooses the first eligible free slot. Check the class and
        # requested length for every eligible destination from the formal gate.
        seen=0
        auth={"cred-p":"operator","cred-e":"worker"}.get
        for row in rows(SPEC/"valid104.csv"):
            ns=tuple(map(int,row["profile"].split("_")))
            j=int(row["dest"])
            r=SlotClassRouter(ns,auth,micro=min(ns)<131072,clock=lambda:0)
            self.assertTrue(r.observe(Bounds(1000,1000,333,7000,0,True,1)))
            kind=EXP if j else PROD
            alias="default"
            headers=[("X-Haro-Slot-Class",kind)]
            if int(row["pending"]):
                headers=[]
                alias="subagent" if j else "coordinator"
            cap=model104.outcap(ns[j])
            ticket=r.submit("cred-e" if j else "cred-p",headers,alias,
                            expanded_input=ns[j]-cap-2,max_tokens=cap)
            self.assertEqual(ticket.role,kind)
            lease=r.dispatch()
            self.assertTrue(lease.slot>0 if j else lease.slot==0)
            self.assertEqual(lease.ticket.max_tokens,cap)
            seen+=1
        self.assertEqual(seen,6650)


class OriginalGate(unittest.TestCase):
    def test_original_control(self):
        text=run(sys.executable,"-X","utf8","-B",str(SPEC/"gate104.py"),
                 "--check",str(SPEC/"control104.json"))
        self.assertIn("OFFLINE_CONTROL_PASS",text)

    def test_original_gate(self):
        self.assertEqual(base104.B,OUT)
        gate104.test()
        data=read(OUT/"gate104_checks.json")
        self.assertEqual(data,read(SPEC/"gate104_checks.json"))
        self.assertEqual([data[k] for k in ("valid","mutants","rejected","extra_overbudget_rejected",
                                           "extra_pin_rejected","invalid_json_extra")],
                         [6650,768,768,166,8,3])
        self.assertEqual(read(OUT/"control104.json"),read(SPEC/"control104.json"))
        for name in ("valid104.csv","invalid104.csv","overbudget104.csv","startup104.csv"):
            self.assertEqual(rows(OUT/name),rows(SPEC/name))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--spec",type=Path,required=True)
    args=ap.parse_args()
    OUT=args.out.resolve(strict=True)
    SPEC=args.spec.resolve(strict=True)
    if OUT.is_relative_to(ROOT) or OUT.is_relative_to(SPEC):
        ap.error("use separate scratch space")
    sys.path.insert(0,str(SPEC))
    import base104, model104, sim104, gate104
    if base104.B!=SPEC or gate104.B!=SPEC:
        raise RuntimeError("unexpected reference directory")
    # gate104 loads the reference CSV before this change. All reference writes
    # pass through base104.put, which now targets only the scratch directory.
    base104.B=OUT
    exe=OUT/("test_asymmetric_slots.exe" if os.name=="nt" else "test_asymmetric_slots")
    result=run(str(exe),"--trace")
    (OUT/"host104_trace.txt").write_text(result,encoding="utf-8")
    TRACE=result.splitlines()
    unittest.main(argv=[sys.argv[0]],verbosity=2)
