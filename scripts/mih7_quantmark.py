"""Bounded full-vocabulary QuantMark comparison. No model files are opened."""
import argparse
import json
import math
import struct
import io
from pathlib import Path
import numpy as np

V = 248320
HEAD = struct.Struct("<8s4I")
KEY = struct.Struct("<7I")
MODES = {"fast_core": 1, "full_standard": 2}

def check(ok, message):
    if not ok:
        raise ValueError(message)

def read(f, n):
    data = f.read(n)
    check(len(data) == n, "short frame or missing footer")
    return data

def tape_keys(file):
    for line in file:
        for s in line.split():
            yield s

def kl_rows(p, q):
    def norm(x):
        check(np.isfinite(x).all(), "nonfinite logit")
        a = x.astype(np.float64)
        a -= a.max(axis=1, keepdims=True)
        a -= np.log(np.exp(a).sum(axis=1, keepdims=True))
        return a
    lp, lq = norm(p), norm(q)
    return np.maximum(0., (np.exp(lp)*(lp-lq)).sum(axis=1))

def score(tape, teacher, student, chunk=8):
    check(1 <= chunk <= 256, "invalid chunk")
    keys = tape_keys(tape)
    check(next(keys, "") == "HAROLOG1", "tape magic")
    mode, count = next(keys), int(next(keys))
    check(mode in MODES and 0 < count <= 100_000_000, "bad ledger")
    for f in (teacher, student):
        check(HEAD.unpack(read(f, HEAD.size)) == (b"HAROLOG1", V, count, MODES[mode], 0), "wrong run header")
    p, q = (np.empty((chunk, V), dtype="<f4") for _ in range(2))
    totals, correction, counts = [0.]*10, [0.]*10, [0]*10
    ids, first, top, prev = [], None, 0, None
    for row in range(count):
        key = tuple(int(next(keys)) for _ in range(7))
        doc, rid, pos, tok, target, domain, use = key
        check(row == rid and 0 <= tok < V and 0 <= target < V and 0 <= domain < 10 and use in (0,1), "invalid key")
        if prev and doc == prev[0]:
            check(pos == prev[2]+1 and tok == prev[4] and domain == prev[5], "gap or target shift")
        else:
            check(pos == 0 and doc == (prev[0]+1 if prev else 0), "wrong document")
        prev = key
        for f, buf in ((teacher,p),(student,q)):
            check(KEY.unpack(read(f, KEY.size)) == key, "mismatched prediction key")
            if use:
                buf[len(ids)] = np.frombuffer(read(f, 4*V), dtype="<f4")
        if use:
            ids.append(key)
        if ids and (len(ids) == chunk or row+1 == count):
            a,b = p[:len(ids)],q[:len(ids)]
            values = kl_rows(a,b)
            for j, value in enumerate(values):
                d = ids[j][5]
                delta = float(value) - correction[d]
                new = totals[d]+delta
                correction[d] = (new-totals[d])-delta
                totals[d] = new
                counts[d] += 1
                top += int(a[j].argmax() == b[j].argmax())
                if first is None and not np.array_equal(a[j],b[j]):
                    col = int(np.flatnonzero(a[j] != b[j])[0])
                    first = [ids[j][1], col, float(a[j,col]), float(b[j,col])]
            ids.clear()
    check(next(keys,None) is None and all(counts), "extra keys or missing domain")
    for f in (teacher,student):
        check(read(f,8) == b"HAROEND1" and not f.read(1), "missing footer or trailing data")
    means = [x/n for x,n in zip(totals,counts)]
    macro = math.fsum(means)/10
    return dict(mode=mode,rows=count,scored=sum(counts),per_domain=counts,mean_kl=means,
                macro_kl=macro,score=100*math.exp(-macro),argmax_equal=top,first_logit_difference=first)

def self_test():
    # Identical top 256, equal tail mass, different tail distributions.
    p = np.full(V,0.7/256,dtype="<f4")
    q = p.copy()
    n = (V-256)//2
    p[256:256+n],p[256+n:] = 0.15/n,0.15/n
    q[256:256+n],q[256+n:] = 0.015/n,0.285/n
    p,q = np.log(p),np.log(q)
    check(np.array_equal(p[:256],q[:256]) and q[256:].max()<q[0], "top mismatch")
    for mode in MODES:
        ledger = ["HAROLOG1",mode,"11"]
        a,b = io.BytesIO(),io.BytesIO()
        for f in a,b:
            f.write(HEAD.pack(b"HAROLOG1",V,11,MODES[mode],0))
        for i in range(11):
            d=max(i-1,0)
            key=(d,i,int(i==1),2,2,d,int(i!=0))
            ledger.extend(map(str,key))
            for f,x in ((a,p),(b,q)):
                f.write(KEY.pack(*key))
                if i:
                    f.write(x.tobytes())
        for f in a,b:
            f.write(b"HAROEND1")
        a,b=a.getvalue(),b.getvalue()
        def run(other,chunk):
            return score(io.StringIO(" ".join(ledger)),io.BytesIO(a),io.BytesIO(other),chunk)
        s=run(b,1)
        check(s==run(b,10) and abs(s["macro_kl"]+0.15*math.log(0.19))<2e-7,"full tail KL")
        z=run(a,3)
        check(z["macro_kl"]==0 and z["argmax_equal"]==10 and z["first_logit_difference"] is None,"self")
        for bad in (b[:-1],b+b"!",b[:24]+b"\xff"+b[25:],b[:80]+struct.pack("<f",math.nan)+b[84:]):
            try:
                run(bad,2)
            except ValueError:
                continue
            raise AssertionError("accepted invalid log")
        print(mode,"PASS self=0 argmax=10/10 tail_KL=%.12g"%s["macro_kl"])

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--self-test",action="store_true")
    parser.add_argument("--manifest",type=Path)
    parser.add_argument("--chunk",type=int,default=8)
    args=parser.parse_args()
    if args.self_test:
        self_test()
        return
    check(args.manifest is not None,"provide run manifest")
    manifest=json.loads(args.manifest.read_text(encoding="utf8"))
    fields=("protocol","scorer_revision","teacher_revision","student_revision","dataset","tokenizer",
            "ple","roster","mask","kv","attention","arithmetic","commit_order")
    check(all(manifest.get(k) for k in fields),"missing pinned run metadata")
    backend=manifest["backend"]
    check(backend in ("native_runtime","dequant_ref_only"),"backend")
    check(manifest["teacher_backend"]==manifest["student_backend"]==backend,"backend mismatch")
    def path(k):
        return args.manifest.parent/manifest[k]
    with path("tape").open(encoding="ascii") as tape, path("teacher").open("rb") as t, path("student").open("rb") as s:
        result=score(tape,t,s,args.chunk)
    check(result["mode"]==manifest["protocol"],"protocol mismatch")
    print(json.dumps(dict(run=manifest,result=result),allow_nan=False))

if __name__=="__main__":
    main()
