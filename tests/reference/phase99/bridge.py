"""Independent fixture bridge. Run with -B and a separate output directory."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import unittest

sys.dont_write_bytecode=True
os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
                  OPENBLAS_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
Q=1<<26
CFG=None


def run(name,*args):
    path=CFG.out/("test_"+name+(".exe" if os.name=="nt" else ""))
    return subprocess.check_output([str(path),*map(str,args)],cwd=CFG.out,
                                   encoding="utf8",timeout=90)


def replay(cases):
    req=CFG.out/"vectors.in"
    ans=CFG.out/"vectors.out"
    with req.open("wb") as stream:
        for frames,b in cases:
            n=len(frames)
            stream.write(struct.pack("<III",n,b,(1<<n)-1))
            for row in frames:
                stream.write(struct.pack("<128f",*(x/Q for x in row)))
    run("mih_audio_v1","--replay",req,ans)
    with ans.open("rb") as stream:
        for frames,_ in cases:
            head=stream.read(32)
            size=struct.unpack_from("<I",head,28)[0]
            if not 48<=size<=5232:
                raise ValueError("record extent")
            wire=head+stream.read(size-32)
            data=stream.read(256*len(frames))
            yield wire,struct.unpack("<%dH"%(len(frames)*128),data)
        if stream.read(1):
            raise ValueError("trailing bytes")


def references(test):
    if CFG.spec is None:
        test.skipTest("external reference omitted")
    import base99,audio99,gate99,video99
    for mod in (base99,audio99,gate99,video99):
        test.assertEqual(Path(mod.__file__).resolve().parent,CFG.spec)
    return base99,audio99,gate99,video99


def bf_value(w):
    return struct.unpack("<f",struct.pack("<I",w<<16))[0]


def random_cases():
    seed=random.Random(99271)
    silence=[int(bf_value(48932)*Q)]*128
    for bits in (2,3,4,10):
        for n in range(1,33):
            frames=[silence if j%5==2 else [seed.randint(-2*Q,2*Q)//16*16 for _ in range(128)]
                    for j in range(n)]
            yield frames,bits
        for row in ([0]*128,silence,[Q]*128,[1,-1]*64,
                    [2*Q if (0xb4d3>>(i%16))&1 else -2*Q for i in range(128)]):
            yield [row,row,silence,row],bits


def decode_lanes(wire):
    # Independent emulation of the 16-lane XOR shuffle and Q26 grid.
    _,_,_,b,_,_,t,_,_,quiet,s,_,_=struct.unpack_from("<4sBBBBIHHHHIII",wire)
    mask=int.from_bytes(wire[32:48],"little")
    pred=[quiet]*128
    start=48+s
    active=0
    for j in range(t):
        if not mask&(1<<j):
            pred=[quiet]*128
        else:
            w=struct.unpack_from("<H",wire,48+2*active)[0]
            a=int(bf_value(w)*Q)
            packed=int.from_bytes(wire[start:start+16*b],"little")
            z=[packed>>(b*i)&((1<<b)-1) for i in range(128)]
            if b==10:
                diff=[a*(x-512) for x in z]
            else:
                lanes=[2*x-(1<<b)+1+(z[i-1]&1 if i%16 else 1) for i,x in enumerate(z)]
                for step in (1,2,4,8):
                    lanes=[lanes[i^step]+(-x if i&step else x) for i,x in enumerate(lanes)]
                diff=[(a//16)*x*(-1 if 0xb4d3>>(i%16)&1 else 1) for i,x in enumerate(lanes)]
            import audio99
            pred=[audio99.word(int(bf_value(x)*Q)+y) for x,y in zip(pred,diff)]
            active+=1
            start+=16*b
        yield from pred


class Checks(unittest.TestCase):
    def test_host(self):
        for name,marker in (("mih_audio_v1","MHA1_OK"),("nvdec_patch_reader","NV12_OK")):
            line=run(name)
            print(line.strip(),flush=True)
            self.assertIn(marker,line)
            self.assertGreaterEqual(int(re.search(r"negative=(\d+)",line)[1]),100)

    def test_colors(self):
        _,_,_,video=references(self)
        counts=[0,0]
        for line in run("nvdec_patch_reader","--colors").splitlines():
            kind,*values=line.split()
            nums=list(map(int,values))
            if kind=="N":
                self.assertEqual(nums[1],video.norm(nums[0]))
                counts[0]+=1
            else:
                self.assertEqual(kind,"C")
                self.assertEqual(nums[4:],video.color(*nums[:4]))
                self.assertEqual(nums[4:],list(video.independent(*nums[:4])))
                counts[1]+=1
        self.assertEqual(counts,[256,2400])

    def test_metal_integer_and_unorm_model(self):
        # Scalar counterpart of the Metal quotient. This cannot certify a
        # real texture view, its normalized reads, or MSL compiler lowering.
        def quotient(value,den):
            num=255*value+den//2
            result=0
            for bit in (128,64,32,16,8,4,2,1):
                candidate=result|bit
                if num>=candidate*den:
                    result=candidate
            return result
        def f32(x):
            return struct.unpack("<f",struct.pack("<f",x))[0]
        for k in range(256):
            self.assertEqual(round(f32(f32(k/255)*255)),k)
        for line in run("nvdec_patch_reader","--colors").splitlines():
            if not line.startswith("C "):
                continue
            m,y,u,v,*expected=map(int,line.split()[1:])
            r,b=(2990,1140) if m==601 else (2126,722)
            g=10000-r-b
            den=219*224*10000*g
            center=224*10000*g*(y-16)
            red=438*(10000-r)*(v-128)
            blue=438*(10000-b)*(u-128)
            self.assertEqual([quotient(x,den) for x in
                              (center+red*g,center-r*red-b*blue,center+blue*g)],expected)

    def test_convolution_window_and_bank_layout(self):
        # Independent ordered input-index comparison. Device FMA is not run.
        bank=lambda i:i^((i>>5)&1)
        self.assertEqual(len({bank(i) for i in range(128)}),128)
        full=[[128*t+i+1 for i in range(128)] for t in range(69)]
        none=[0]*128
        def swizzle(row):
            return [row[bank(i)] for i in range(128)]
        for shift in (0,1):
            for size in (1,2,3,8,16,32):
                halo=[none,none]
                next_u=0
                for start in range(0,len(full),size):
                    a=full[start:start+size]
                    tile=halo+[swizzle(x) for x in a]
                    n=len(a)
                    lo=(start+shift)//2
                    hi=(start+n+shift+int(start+n==len(full)))//2
                    self.assertEqual(lo,next_u)
                    for u in range(lo,hi):
                        for v in range(64):
                            for j in range(9):
                                t=2*u-1+j%3-shift
                                f=2*v-1+j//3
                                ref=full[t][f] if 0<=t<len(full) and 0<=f<128 else 0
                                idx=2*u-start+1-shift+j%3
                                got=tile[idx][bank(f)] if 0<=idx<n+2 and 0<=f<128 else 0
                                self.assertEqual(ref,got)
                        next_u+=1
                    halo=tile[n:n+2]
                self.assertEqual(next_u,(len(full)+shift+1)//2)

    def test_all_budgets(self):
        references(self)
        with (CFG.spec/"audio_budget99.csv").open(encoding="utf8",newline="") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),2240)
        for r in rows:
            n,b=int(r["active"]),int(r["bits"])
            self.assertEqual(48+16*((2*n+15)//16)+16*b*n,int(r["bytes"]))

    def test_generated_wire_and_lanes(self):
        _,a,_,_=references(self)
        cases=list(random_cases())
        for seq,((src,b),(raw,words)) in enumerate(zip(cases,replay(cases),strict=True)):
            expected,rec,_,_=a.pack(src,b,seq)
            self.assertTrue(expected==raw,f"packet mismatch {seq}")
            self.assertEqual(rec,a.unpack(raw,seq))
            self.assertTrue([int(bf_value(w)*Q) for w in words]==[x for row in rec for x in row])
            self.assertTrue(tuple(decode_lanes(raw))==words)
        self.assertEqual(len(cases),148)

    def test_mel_corpus(self):
        base,a,_,_=references(self)
        raw=(CFG.spec/"mel99.f32").read_bytes()
        grid=[int(base.val(base.bf(x))*Q) for (x,) in struct.iter_unpack("<f",raw)]
        self.assertEqual(len(grid),256000)
        clip=[grid[j::2000] for j in range(2000)]
        quiet=[a.SIL]*128
        scenes={"R52":clip,"silent":[quiet]*32,
                "bursts":[clip[j] if j%8==0 else quiet for j in range(128)],
                "edges":[[2*Q if (j*i+i+j)%3==0 else -2*Q for i in range(128)] for j in range(32)]}
        with (CFG.spec/"audio99.csv").open(encoding="utf8",newline="") as f:
            refs=list(csv.DictReader(f))
        cases=[]
        for r in refs:
            data=scenes[r["scene"]]
            t,b=int(r["frames_per_packet"]),int(r["bits"])
            cases.extend((data[k:k+t],b) for k in range(0,len(data),t))
        results=iter(replay(cases))
        seq=0
        stats=[]
        for r in refs:
            size=sse=signal=worst=changed=active=upper=0
            b,t=int(r["bits"]),int(r["frames_per_packet"])
            data=scenes[r["scene"]]
            for offset in range(0,len(data),t):
                src=data[offset:offset+t]
                pkt,words=next(results)
                expected,rec,codes,limits=a.pack(src,b,seq)
                self.assertTrue(pkt==expected,f"wire mismatch at {seq}")
                active+=len(codes)
                size+=len(pkt)
                seq+=1
                unpacked=a.unpack(pkt,seq-1)
                self.assertEqual(unpacked,rec)
                decoded=[int(bf_value(w)*Q) for w in words]
                self.assertTrue(decoded==[x for row in unpacked for x in row],f"decoder mismatch at {seq-1}")
                upper+=sum(128*x*x for x in limits)
                for x,y in zip((v for row in src for v in row),decoded,strict=True):
                    delta=abs(x-y)
                    worst=max(delta,worst)
                    sse+=delta*delta
                    signal+=x*x
                    changed+=int(x!=y)
            actual=dict(wire_B=size,active=active,error_Q52=sse,signal_Q52=signal,
                        max_error_Q26=worst,mismatch_words=changed,upper_Q52=upper)
            for name,value in actual.items():
                self.assertEqual(value,int(r[name]),name)
            db="exact" if not sse else str(round(10*math.log10(signal/sse),6))
            self.assertEqual(db,r["sqnr_db"])
            stats.append(dict(scene=r["scene"],bits=b,frames=t,sqnr_db=db,**actual))
        self.assertIsNone(next(results,None))
        self.assertEqual((len(stats),seq),(20,4276))
        (CFG.out/"mel_parity.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
        print("MEL_PARITY",seq,"packets",sum(len(x)*128 for x,_ in cases),"words",flush=True)

    def test_gate99(self):
        base,_,g,_=references(self)
        prev=base.B
        try:
            base.B=CFG.out
            g.trials()
        finally:
            base.B=prev
        data=json.loads((CFG.out/"gate99_checks.json").read_text())
        self.assertEqual(data,json.loads((CFG.spec/"gate99_checks.json").read_text()))
        self.assertEqual([data[k] for k in ("positives","rejected","escaped")],[29,523,0])
        for name in (CFG.spec,CFG.out):
            p=json.loads((name/"control99.json").read_text(),object_pairs_hook=g.pairs)
            g.validate(p,True)
            with self.assertRaises(ValueError):
                g.validate(p,False)

    def test_architectures(self):
        if not CFG.sass:
            self.skipTest("compiler output not selected")
        sys.path.insert(0,str(HERE))
        import audit_cuda
        data=audit_cuda.audit(CFG.out)
        self.assertEqual(len(data["kernels"]),20)
        self.assertEqual(data,json.loads((HERE/"sass_compile_audit.json").read_text()))
        self.assertLessEqual(max(k["regs"] for k in data["kernels"]),64)

    def test_sass_negative_controls(self):
        if not CFG.sass:
            self.skipTest("compiler output not selected")
        sys.path.insert(0,str(HERE))
        import audit_cuda as audit
        stem=CFG.out/"mih_audio_v1_sm75"
        log,sass,res=[stem.with_suffix(s).read_text() for s in (".log",".sass",".res")]
        args=(75,audit.KERNELS["mih_audio_v1"])
        for opcode in ("LDL","STL"):
            with self.assertRaises(RuntimeError):
                audit.parse(*args,log,sass.replace("EXIT",opcode+".64; EXIT"),res)
        with self.assertRaises(RuntimeError):
            audit.parse(*args,log.replace("0 bytes spill loads","4 bytes spill loads"),sass,res)
        with self.assertRaises(RuntimeError):
            audit.parse(*args,re.sub(r"Used \d+ registers","Used 65 registers",log),sass,
                        re.sub(r"REG:\d+","REG:65",res))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--spec",type=Path)
    parser.add_argument("--sass",action="store_true")
    CFG=parser.parse_args()
    CFG.out=CFG.out.resolve(strict=True)
    if CFG.out.is_relative_to(ROOT):
        parser.error("write fixture outputs in isolated scratch")
    if CFG.spec:
        CFG.spec=CFG.spec.resolve(strict=True)
        if CFG.out.is_relative_to(CFG.spec):
            parser.error("the reference directory is read only")
        sys.path.insert(0,str(CFG.spec))
    unittest.main(argv=[sys.argv[0]],verbosity=2)
