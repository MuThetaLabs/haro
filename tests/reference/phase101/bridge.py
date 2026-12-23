"""CPU-only cross-checks against the unmodified Phase 101 Python reference."""
import argparse
from contextlib import contextmanager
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
os.environ.update(CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def executable(name):
    return str(CFG.out/(name+(".exe" if os.name=="nt" else "")))


@contextmanager
def wire_pipe():
    with subprocess.Popen([executable("test_harotap1"),"--bridge"],cwd=CFG.out,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        try:
            yield proc
            proc.stdin.close()
            if proc.stdout.read(1) or proc.wait(timeout=20):
                raise RuntimeError("invalid pipe termination")
        except BaseException:
            if proc.poll() is None:
                proc.kill()
            raise


def raw_request(proc,n,bits,chunks):
    proc.stdin.write(struct.pack("<QI",n,bits))
    for x in chunks:
        proc.stdin.write(x.astype("<f4",copy=False).tobytes())
    proc.stdin.flush()


def series():
    rng=np.random.default_rng(199)
    for start in range(0,2047,16):
        x=rng.standard_normal((min(16,2047-start),5,2048),dtype=np.float32)
        x[:,1]*=np.float32(3)
        x[:,2,0]=10
        x[:,4]=0
        yield x


def expected(x,bits):
    if bits==32:
        return x.tobytes(),x
    if bits==16:
        u=x.view("<u4")
        packed=((u+32767+((u>>16)&1))>>16).astype("<u2")
        return packed.tobytes(),(packed.astype("<u4")<<16).view("<f4")
    peaks=np.max(np.abs(x),axis=-1,keepdims=True)
    scales=np.where(peaks==0,1,peaks/np.float32(127)).astype("<f4")
    q=np.clip(np.rint(x/scales),-127,127).astype("i1")
    return b"".join(s.tobytes()+codes.tobytes() for s,codes in zip(scales,q)),q.astype("<f4")*scales


class WireTests(unittest.TestCase):
    def test_reference_mutations(self):
        import wire101
        wire101.main()
        rows=read(CFG.out/"wire101.json")
        self.assertEqual(rows,read(CFG.spec/"wire101.json"))
        self.assertEqual(sum(r["rejected"] for r in rows),783)

    def test_zero_buffers(self):
        import base101,wire101
        with wire_pipe() as proc:
            for b in (8,16,32):
                for n in (0,1,15,16,17,63,64,65):
                    x=np.zeros((n,5,2048),dtype="<f4")
                    raw_request(proc,n,b,[x])
                    data=proc.stdout.read(base101.pad(256+base101.taps(n,b)))
                    self.assertTrue(wire101.verify(data,n,b))
                    self.assertTrue(data==wire101.make(n,b))
                    self.assertTrue(proc.stdout.read(x.nbytes)==x.tobytes())

    def test_ties_and_signed_zero(self):
        import wire101,base101
        x=np.zeros((2,5,2048),dtype="<f4")
        x[0,0,:10]=[-127,-126.5,-3.5,-2.5,-1.5,-.5,.5,1.5,2.5,3.5]
        x[0,1,:8]=np.array([0,0x80000000,0x3f808000,0x3f818000,0xbf808000,
                            0xbf818000,0x7fff,0x18000],dtype="<u4").view("<f4")
        with wire_pipe() as proc:
            for b in (8,16,32):
                raw_request(proc,2,b,[x])
                raw,y=expected(x,b)
                image=wire101.head(2,b)+raw
                image+=bytes(base101.pad(len(image))-len(image))
                self.assertTrue(proc.stdout.read(len(image))==image)
                self.assertTrue(proc.stdout.read(x.nbytes)==y.tobytes())

    def full_window(self,bits):
        # Stream a complete wrapped sidecar without keeping two 80 MiB buffers.
        import wire101,base101
        n=65536
        total=0
        with wire_pipe() as proc:
            raw_request(proc,n,bits,series())
            self.assertEqual(proc.stdout.read(256),wire101.head(n,bits))
            for x in series():
                body,_=expected(x,bits)
                self.assertTrue(proc.stdout.read(len(body))==body,f"body at {total}")
                total+=len(body)
            self.assertEqual(total,base101.taps(n,bits))
            transfer=base101.pad(256+total)
            pad=transfer-256-total
            self.assertEqual(proc.stdout.read(pad),bytes(pad))
            peak=0.
            nz=0
            err=0.
            count=0
            for x in series():
                _,y=expected(x,bits)
                out=proc.stdout.read(x.nbytes)
                self.assertTrue(out==y.tobytes(),f"decoded word {count}")
                count+=x.size
                nz+=int(np.count_nonzero(x.view("<u4")!=y.view("<u4")))
                peak=max(peak,float(np.max(abs(x-y))))
                err+=float(np.sum((x-y)**2,dtype=np.float64))
        self.assertEqual(count,20961280)
        if bits==32:
            self.assertEqual((nz,peak,transfer),(0,0.,83845376))
        else:
            row=dict(bits=bits,site_count=count,body=total,transfer=transfer,changed=nz,
                     peak_abs=peak,rms=(err/count)**.5)
            self.assertIn(row,read(CFG.spec/"sim101.json")["tap"])
        print(f"HAROTAP1 encoding={bits} bytes={transfer} sites={count} wire_diffs=0 decode_diffs=0")

    def test_full_int8(self):
        self.full_window(8)

    def test_full_bf16(self):
        self.full_window(16)

    def test_full_fp32(self):
        self.full_window(32)


class ProgressTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        blob=subprocess.check_output([executable("test_progressive_commit"),"--bridge"],
                                     timeout=90,cwd=CFG.out)
        cls.rows=[json.loads(line) for line in blob.splitlines()]
        if len(cls.rows)!=2304:
            raise RuntimeError("wrong trace count")

    def test_every_checkpoint(self):
        import sim101
        rows=self.rows[:768]
        expected_rows=[sim101.paired(seed,a,z) for seed in range(16)
                       for a in range(8) for z in (1,2,4,7,8,32)]
        for i,(r,ref) in enumerate(zip(rows,expected_rows)):
            self.assertEqual(r,ref,i)
        self.assertEqual(sim101.replay(),read(CFG.spec/"sim101.json")["commit"])
        self.assertEqual(sum(r["marks"] for r in rows),2496)

    def test_restored_planes_at_every_mark(self):
        import sim101
        # Replay from scratch using the reference recurrent transition. Compare
        # the pre-pending state to the actual words at the publication boundary.
        blob=subprocess.check_output([executable("test_progressive_commit"),"--states"],
                                     timeout=90,cwd=CFG.out)
        rows=iter(blob.splitlines())
        count=0
        for trace in self.rows[:768]:
            seed,a,stop=(trace[k] for k in ("seed","match","stop"))
            n=trace["commit"]
            ref=sim101.step(sim101.initial(),42)
            out,_=sim101.target(ref,n,seed)
            s=sim101.initial()
            conv=[[11+j,19+j,23+j] for j in range(30)]
            ring=[41+j for j in range(10)]
            log=[42]*6
            aux=[19,7]
            for i,tok in enumerate([42]+out[:-1],start=1):
                s=sim101.step(s,tok)
                pos=65536+i
                conv=[v[1:]+[x+tok] for v,x in zip(conv,s[0])]
                ring=[(old*11+tok+j)%65521 for j,old in enumerate(ring)]
                log=[(old*7+tok+3*j)%65521 for j,old in enumerate(log)]
                aux=[aux[-1],pos+tok]
            gdn,kv,hist,t=s
            self.assertEqual(t,n)
            fields=gdn+[x for layer in conv for x in layer]+kv+[pos]*10
            fields.extend(x for value in ring for x in (value,pos%64))
            fields.extend(hist)
            fields.extend(aux)
            fields.extend([seed,n,(991*seed+17*n*n+233*n)%193 if seed else 0])
            fields.extend(x for j in range(5) for x in (pos%2048,tok,gdn[5*j]))
            fields.extend(x for tail in log for x in (pos,tail))
            for k in range(n):
                meta=[seed,a,stop,k,n-1,k,pos,74,0,65536+n]
                self.assertEqual(json.loads(next(rows)),meta+fields+out,(seed,a,stop,k))
                count+=1
        self.assertIsNone(next(rows,None))
        self.assertEqual(count,2496)

    def test_every_branch(self):
        import branches101
        rows=self.rows[768:]
        oracle=(branches101.run(seed,a,b,z) for seed in range(16)
                for a in range(8) for b in (1,2,3,4) for z in (1,4,8))
        for i,(r,ref) in enumerate(zip(rows,oracle)):
            self.assertEqual(r,ref,i)
        self.assertEqual(sum(r["rows"] for r in rows),16128)
        self.assertEqual(sum(r["diffs"] for r in rows),0)

    def test_membership_and_siblings(self):
        for r in self.rows[768:]:
            for i,mask in enumerate(r["ancestry"]):
                chain=0
                j=i
                while j>=0:
                    self.assertLessEqual(j,i)
                    self.assertEqual(chain&(1<<j),0)
                    chain|=1<<j
                    j=r["parent"][j]
                self.assertEqual(chain,mask)
                self.assertEqual(mask.bit_count(),1+r["depth"][i])
                self.assertEqual(i,mask.bit_length()-1)


class GateTests(unittest.TestCase):
    def test_official_self_test(self):
        # Use the original CLI. base101.put is redirected to the scratch path only.
        argv=sys.argv
        try:
            sys.argv=["gate101.py","--self-test"]
            runpy.run_path(str(CFG.spec/"gate101.py"),run_name="__main__")
        finally:
            sys.argv=argv
        result=read(CFG.out/"gate101_checks.json")
        self.assertEqual(result,read(CFG.spec/"gate101_checks.json"))
        self.assertEqual([result[x] for x in ("valid","invalid","rejected","accepted_invalid")],
                         [161,411,411,0])
        self.assertEqual(read(CFG.out/"control101.json"),read(CFG.spec/"control101.json"))

    def test_supplied_control(self):
        output=subprocess.check_output([sys.executable,"-X","utf8","-B",str(CFG.spec/"gate101.py"),
                       "--check",str(CFG.spec/"control101.json")],cwd=CFG.out,timeout=60)
        self.assertIn(b"PASS offline control only",output)

    def test_compiler_evidence(self):
        if not CFG.sass:
            self.skipTest("provide compiler outputs and --sass")
        import audit_cuda as audit
        record=audit.audit(CFG.out)
        self.assertEqual(record,read(HERE/"sass_compile_audit.json"))
        self.assertEqual(len(record["kernels"]),12)

    def test_bad_compiler_evidence(self):
        if not CFG.sass:
            self.skipTest("provide compiler outputs and --sass")
        import audit_cuda as audit
        stem=CFG.out/"harotap1_unpack_sm75"
        log,sass,res=[stem.with_suffix(s).read_text() for s in (".log",".sass",".res")]
        args=(75,audit.KERNELS["harotap1_unpack"])
        for opcode in ("LDL","STL"):
            with self.assertRaises(RuntimeError):
                audit.parse(*args,log,sass.replace("EXIT",opcode+".64; EXIT"),res)
        with self.assertRaises(RuntimeError):
            audit.parse(*args,log.replace("0 bytes spill loads","4 bytes spill loads"),sass,res)
        with self.assertRaises(RuntimeError):
            audit.parse(*args,re.sub(r"Used \d+ registers","Used 65 registers",log),sass,
                        re.sub(r"REG:\d+","REG:65",res))
        with self.assertRaises(RuntimeError):
            audit.parse(86,args[1],log,sass,res)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--spec",type=Path,required=True)
    ap.add_argument("--sass",action="store_true")
    CFG=ap.parse_args()
    CFG.out=CFG.out.resolve(strict=True)
    CFG.spec=CFG.spec.resolve(strict=True)
    if CFG.out.is_relative_to(ROOT) or CFG.out.is_relative_to(CFG.spec):
        ap.error("provide an isolated scratch directory")
    sys.path[:0]=[str(CFG.spec),str(HERE)]
    import base101
    base101.B=CFG.out
    unittest.main(argv=[sys.argv[0]],verbosity=2)
