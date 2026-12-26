#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Strict one-request-at-a-time transport for the local QuantMark v1.0 teacher."""
import argparse
from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any

for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'

VOCAB = 248320
TOP = 64
N = 72743


def need(ok, message='frame mismatch'):
    if not ok:
        raise ValueError(message)


def uint(s):
    need(re.fullmatch(r'[0-9]+', s))
    return int(s)


def prob(s):
    need(re.fullmatch(r'-?[0-9]+(?:\.[0-9]+)?(?:[eE][+-]?[0-9]+)?', s))
    v = float(s)
    need(math.isfinite(v) and v <= 0)
    return v


def parse_record(line, pos, target):
    f = line.split('\t')
    need(len(f) == TOP + 8 and uint(f[0]) == pos and uint(f[1]) == target and 0 <= target < VOCAB)
    lp, top1, mx = prob(f[2]), uint(f[3]), prob(f[4])
    need(top1 < VOCAB and uint(f[5]) == int(top1 == target) and lp <= mx + 1e-6)
    for x in f[6:8]:
        if x.lower() not in ('nan', '-nan', 'nan(ind)', '-nan(ind)'):
            prob(x)
    support = {}
    previous = 0.
    for j, item in enumerate(f[8:]):
        token, s = item.split(':')
        tid, score = uint(token), prob(s)
        need(tid < VOCAB and tid not in support and score <= previous)
        if not j:
            need(abs(score-mx) <= 1e-6)
        support[tid] = previous = score
    need(abs(support.get(top1, previous)-mx) <= 1e-6)
    need(abs(support[target]-lp) <= 1e-6 if target in support else lp <= previous + 1e-6)
    support.setdefault(target, lp)
    need(sum(math.exp(v-5e-7) for v in support.values()) <= 1.+1.e-10)
    return top1, support


def decode(frame, data, done):
    i, seq, mask, a, b = frame
    fields = done.split()
    need(len(fields) >= 6 and fields[0] == 'DONE' and uint(fields[1]) == b-a+1
         and uint(fields[2]) == a+1 and fields[5] == 'length')
    need(data.endswith(b'\n'))
    rows = data[:-1].split(b'\n')
    need(len(rows) == b-a+1)
    for pos, raw in enumerate(rows, a):
        try:
            rec = parse_record(raw.removesuffix(b'\r').decode('ascii'), pos, seq[pos+1])
        except (ValueError, OverflowError) as exc:
            raise ValueError(f'bad frame ordinal={i} pos={pos}') from exc
        if mask[pos]:
            yield rec


def load_release(folder, frozen):
    import numpy as np
    def read(name):
        return np.load(folder / (name+'.npy'), mmap_mode='r', allow_pickle=False)
    tokens, mask = read('public_tokens'), read('public_mask')
    meta = json.loads((folder/'public_rows.json').read_text())
    ids, lp, tail = (read('teacher_'+s) for s in ('topk_ids','topk_logprobs','tail_mass'))
    need(tokens.shape == (70,2048) and mask.shape == (70,2047) and len(meta) == 70)
    need(tokens.dtype.kind in 'iu' and np.all((tokens>=0)&(tokens<VOCAB)))
    need(mask.dtype.kind in 'bui' and np.isin(mask, [0,1]).all() and mask.sum()==N)
    mask = mask.astype(bool)
    doc, domains, spans, plan = set(), Counter(), 0, []
    for i, item in enumerate(meta):
        uid = item.get(frozen['document_key'])
        d = item['domain']
        need(uid is not None and str(uid).strip() and uid not in doc and d in frozen['domains'])
        doc.add(uid)
        loc = np.flatnonzero(mask[i])
        need(loc.size>0)
        a, b = int(loc[0]), int(loc[-1])
        plan.append((i,tokens[i].tolist(),mask[i],a,b))
        domains[d] += len(loc)
        spans += b-a+1
    need(spans == 75647 and spans-N == 2904 and len(domains)==10 and dict(domains)==frozen['domains'])
    need(ids.shape == lp.shape and ids.shape in ((N,20),(70,2047,20)) and tail.shape == ids.shape[:-1])
    need(ids.dtype.kind in 'iu' and lp.dtype.kind == tail.dtype.kind == 'f')
    if ids.ndim==3:
        ids, lp, tail = ids[mask], lp[mask], tail[mask]
    need(np.all((ids>=0)&(ids<VOCAB)) and np.all(np.diff(np.sort(ids,axis=1).astype('i8'),axis=1)>0))
    need(np.isfinite(lp).all() and np.max(lp)<=0 and np.all(lp[:,1:]<=lp[:,:-1]))
    need(np.isfinite(tail).all() and np.all((tail>=0)&(tail<=1)))
    return plan,meta,ids,lp,tail


def _log_and_mass_bounds(logprobs: Any, *, min_radius: float = 0.0) -> tuple[Any, Any, Any, Any]:
    """Verbatim from kindlingai/quantmark quant/kl_eval/teacher_pack.py (+ optional %.6f serialization half-ULP)."""
    import numpy as np  # type: ignore
    raw = np.asarray(logprobs)
    lp = np.asarray(raw, dtype=np.float64)
    if np.any(np.isnan(lp) | (lp > 0)):
        raise ValueError("Invalid top-K log probability")
    radius = np.zeros_like(lp)
    if raw.dtype.kind == "f":
        finite = np.isfinite(lp)
        radius[finite] = np.maximum(float(min_radius), np.finfo(raw.dtype).eps * np.maximum(1.0, np.abs(lp[finite])))
    lp_lo = lp - radius
    lp_hi = np.minimum(0.0, lp + radius)
    lo, hi = np.exp(lp_lo), np.exp(lp_hi)
    if np.any(lo.sum(axis=-1) > 1.0 + 1e-12):
        raise ValueError("Top-K probabilities exceed unit mass")
    return lp_lo, lp_hi, lo, hi


def compute_topk_kl_with_tail(teacher_topk_logprobs: Any, student_topk_logprobs: Any, teacher_tail_mass: Any, *, known_mask: Any = None) -> Any:
    """Verbatim FP64 lower-bound KL from kindlingai/quantmark quant/kl_eval/teacher_pack.py lines 95-148."""
    import numpy as np  # type: ignore
    t, s = np.asarray(teacher_topk_logprobs), np.asarray(student_topk_logprobs)
    tail = np.asarray(teacher_tail_mass)
    if not t.ndim or t.shape != s.shape or tail.shape != t.shape[:-1]:
        raise ValueError("Top-K logprob or tail shape mismatch")
    known = np.ones(t.shape, bool) if known_mask is None else np.asarray(known_mask)
    if known.shape != t.shape or known.dtype != bool:
        raise ValueError("Invalid known_mask")
    lp_t_lo, lp_t_hi, p_lo, p_hi = _log_and_mass_bounds(t)
    lp_s_lo, lp_s_hi, q_lo, q_hi = _log_and_mass_bounds(np.where(known, s, -np.inf), min_radius=5e-7)
    tol = max(1e-12, float(np.finfo(tail.dtype).eps) if tail.dtype.kind == "f" else 0.0)
    if np.any(~np.isfinite(tail) | (tail < 0) | (tail > 1)) or np.any(tail + p_lo.sum(-1) > 1.0 + tol) or np.any(tail + p_hi.sum(-1) < 1.0 - tol):
        raise ValueError("Inconsistent teacher tail mass")

    t_above = known & (lp_t_lo > lp_s_hi)
    t_below = known & (lp_t_hi < lp_s_lo)
    p_k = np.where(t_above, p_lo, np.where(t_below, p_hi, 0.0))
    q_k = np.where(t_above, q_hi, np.where(t_below, q_lo, 0.0))
    lp_p_k = np.where(t_above, lp_t_lo, np.where(t_below, lp_t_hi, 0.0))
    lp_q_k = np.where(t_above, lp_s_hi, np.where(t_below, lp_s_lo, 0.0))
    act_k = p_k > 0
    terms_k = np.array(q_k - p_k, dtype=np.float64, copy=True)
    if np.any(act_k):
        terms_k[act_k] += p_k[act_k] * (lp_p_k[act_k] - lp_q_k[act_k])

    p_lo_k = np.where(known, p_lo, 0.0)
    p_hi_k = np.where(known, p_hi, 0.0)
    q_lo_k = np.where(known, q_lo, 0.0)
    q_hi_k = np.where(known, q_hi, 0.0)
    pr_lo = np.maximum(0.0, 1.0 - p_hi_k.sum(axis=-1))
    pr_hi = np.maximum(0.0, 1.0 - p_lo_k.sum(axis=-1))
    qr_lo = np.maximum(0.0, 1.0 - q_hi_k.sum(axis=-1))
    qr_hi = np.maximum(0.0, 1.0 - q_lo_k.sum(axis=-1))
    pr = np.where(pr_lo > qr_hi, pr_lo, np.where(pr_hi < qr_lo, pr_hi, 0.0))
    qr = np.where(pr_lo > qr_hi, qr_hi, np.where(pr_hi < qr_lo, qr_lo, 0.0))
    act_r = pr > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        safe_pr = np.where(act_r, pr, 1.0)
        safe_qr = np.where(act_r, qr, 1.0)
        terms_r = np.where(act_r, (qr - pr) + pr * (np.log(safe_pr) - np.log(safe_qr)), qr - pr)
    return np.maximum(0.0, terms_k.sum(axis=-1) + terms_r)


def execute(args):
    import numpy as np
    frozen = json.loads(args.manifest.read_text())
    plan, meta, ids, lp, tail = load_release(args.teacher_dir, frozen)
    out = args.work.resolve()
    out.mkdir(exist_ok=False)
    arm = 'approx' if args.approx else 'FP32'
    follow, lp_file = out/'follow.txt', out/'positions.tsv'
    follow.write_text(''.join(','.join(map(str,seq[a+1:b+2]))+'\n' for _,seq,_,a,b in plan), newline='\n')
    env = {k:v for k,v in os.environ.items() if not k.startswith('HARO_')}
    env.update(HARO_FOLLOW=str(follow),HARO_FOLLOW_LOGPOS=str(lp_file),HARO_LOGPOS_TOPK='64',
               HARO_MIH5_V2='1',HARO_VERIFY_ALL_RESIDENT='1',HARO_PREFILL_CPU_SHARE='0',
               HARO_WINDOW_WARM='0',HARO_VXDF_TREE_MAX='0')
    with args.overlay.open('rb') as overlay:
        mih6 = overlay.read(4) == b'MIH6'
    if mih6:
        env.pop('HARO_MIH5_V2')
        env['HARO_MIH6_APPROX' if args.approx else 'HARO_MIH6_FP32'] = '1'
    elif args.approx:
        env.update(HARO_MIH5_V3_APPROX='1',HARO_MIH5_V3_MMA_DECODE='1',HARO_MIH5_V4_FAST_K16='1',
                   HARO_MIH5_V4_FAST_RANK='1',HARO_MIH5_V4_ASYNC='1',HARO_MIH5_V4_TC8='1',HARO_MIH5_V42_SCALE='0')
    cli=[args.server,'--serve','--pack',args.pack,'--native',args.trunk,'--ple-gguf',args.ple,
         '--ple-io','ram','--mih-overlay',args.overlay,'--mih-tier','base','--prefill','1024',
         '--greedy','--short-read','0','--suffix-draft','0','--lookup-chain','0','--lookup-max-t','0','--kv','fp16',
         '--max-context','262144','--max-new','131072','--conversation-cache-mib','0','--prompt-cache','0',
         '--eos-ids','999999999','--spec','8','--draft-vxdf',args.draft]
    student = np.full((N,20),-np.inf)
    hits = np.zeros(N,bool)
    start, offset, seen = time.monotonic(), 0, 0
    counts = []
    with (out/'frames.jsonl').open('x') as journal, (out/'stderr.log').open('x') as log, subprocess.Popen(cli, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=log, env=env, bufsize=0) as p:
        try:
            os.set_blocking(p.stdout.fileno(),False)
            pending = bytearray()
            def receive():
                while time.monotonic()-start < args.timeout:
                    if b'\n' in pending:
                        until = pending.index(10)+1
                        line = pending[:until].decode('ascii').strip()
                        del pending[:until]
                        need(not line.startswith('ERR') and 'nonfinite' not in line)
                        return line
                    buf = p.stdout.read(65536)
                    if buf is None:
                        time.sleep(.002)
                        continue
                    need(buf and len(pending)<1048576,'unexpected EOF')
                    pending.extend(buf)
                raise TimeoutError('missing frame')
            need(receive().startswith('READY '))
            for frame in plan:
                i, seq, mask, a, b = frame
                need(not pending and (lp_file.stat().st_size if lp_file.exists() else 0) == offset)
                prompt = ','.join(map(str,seq[:a+1]))
                cmd = f'GEN {b-a+1} temperature=0 seed=0 {prompt}\n'.encode('ascii')
                need(i == len(counts))
                journal.write(json.dumps(dict(run=out.name, arm=arm, ordinal=i, prompt=a+1,
                                               follow=b-a+1, start=offset))+'\n')
                journal.flush()
                need(p.stdin.write(cmd)==len(cmd))
                while True:
                    reply=receive()
                    if reply.startswith('DONE '):
                        break
                    need(reply.startswith(('T ','TAKT ','INFO ')),'unsolicited response')
                end=lp_file.stat().st_size
                need(offset<end<=offset+8388608)
                with lp_file.open('rb') as f:
                    f.seek(offset)
                    raw=f.read(end-offset)
                need(len(raw)==end-offset and lp_file.stat().st_size==end)
                before=seen
                for top1,support in decode(frame,raw,reply):
                    hits[seen] = top1 == ids[seen,0]
                    for j,k in enumerate(ids[seen]):
                        student[seen,j]=support.get(int(k),-np.inf)
                    seen+=1
                need(seen-before==int(mask.sum()))
                journal.write(json.dumps(dict(ordinal=i, end=end, scored=seen-before))+'\n')
                journal.flush()
                counts.append((meta[i]['domain'],before,seen))
                offset=end
            need(not pending and p.stdin.write(b'QUIT\n')==5)
            need(p.wait(timeout=max(.1,args.timeout-(time.monotonic()-start)))==0)
            need(not p.stdout.read() and lp_file.stat().st_size==offset and seen==N and len(counts)==70)
        except BaseException as exc:
            if p.poll() is None:
                p.kill()
            match = re.fullmatch(r'bad frame ordinal=\d+ pos=(\d+)', str(exc))
            failure = dict(ordinal=len(counts), seen=seen, verdict='FIX',
                           position=int(match[1]) if match else None)
            (out/'failed.json').write_text(json.dumps(failure))
            raise
    known=np.isfinite(student)
    kl=compute_topk_kl_with_tail(lp,student,tail.astype(np.float64),known_mask=known)
    need(np.isfinite(kl).all())
    results={}
    for name,n in frozen['domains'].items():
        rows=[np.arange(lo,hi) for d,lo,hi in counts if d==name]
        ix=np.concatenate(rows)
        need(len(ix)==n)
        results[name]=dict(tokens=n,kl=float(kl[ix].mean()),top1=float(hits[ix].mean()),
                           coverage=float(known[ix].mean()),tail=float(tail[ix].mean()))
    macro=sum(d['kl'] for d in results.values())/10
    fid=100*math.exp(-macro)
    result=dict(frames=len(counts),raw=75647,masked=2904,scored=seen,per_domain=results,
                macro_kl_lower_bound=macro,fidelity_upper_bound=fid,passes_numeric_screen=macro<.094 and fid>91,
                mode=arm, full_vocab='NOT_RUN', verdict='FIX',
                documents=[dict(ordinal=i, domain=d, tokens=hi-lo, kl=float(kl[lo:hi].mean()))
                           for i,(d,lo,hi) in enumerate(counts)])
    (out/'score.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps(result))


def self_test():
    def row(pos,tgt):
        return ('\t'.join([str(pos),str(tgt),'-6.0','0','-6.0',str(int(tgt==0)),'nan','-6.0']+
                          [str(j)+':-6.0' for j in range(64)])+'\n').encode()
    good=[row(1,2),row(2,3),row(3,4)]
    done='DONE 3 2 1 1 length'
    n=0
    for i in range(2):
        frame=(i,[0,1,2,3,4],[0,1,0,1],1,3)
        data=b''.join(good)
        need(len(list(decode(frame,data,done)))==2)
        faults=[(data[:-1],done),(data,done.replace('3 2','3 3')),(data,'ERR'),(data+good[-1],done),
                (data.replace(b'63:',b'62:'),done),(data.replace(b'-6.0',b'inf'),done),
                (data.replace(b'1:-6.0',b'1:-7.0'),done),(data.replace(b'63:-6.0',b'63:nan'),done),
                (data.replace(b'0:-6.0',b'0:-5.0'),done),(data.replace(b'63:',b'248320:'),done)]
        faults += [(data, done.replace('length',v)) for v in ('nonfinite','cancel','error','stop')]
        faults += [(data, 'DONE 4 2 1 1 length'),(data,done.replace('DONE','BDONE')),
                   (data.replace(b'63:-6.0',b'63:-5.0'),done),
                   (data.replace(b'\tnan\t',b'\tinf\t'),done)]
        for j in range(3):
            for change in ([],[good[j]]*2,[row(j+2,j+2)],[row(j+1,j+3)],
                           [good[j].replace(b'-6.0',b'nan',1)]):
                faults.append((b''.join(good[:j]+change+good[j+1:]),done))
        for blob,verb in faults:
            try:
                list(decode(frame,blob,verb))
            except ValueError:
                n+=1
            else:
                raise AssertionError('accepted invalid frame')
    print('ordered parser: 2 frames,', n, 'rejected mutations')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--self-test',action='store_true')
    p.add_argument('--approx',action='store_true')
    for arg in ('manifest','teacher-dir','work','server','pack','trunk','ple','overlay','draft'):
        p.add_argument('--'+arg,type=Path)
    p.add_argument('--timeout',type=float,default=1800)
    options=p.parse_args()
    if options.self_test:
        self_test()
    else:
        os.umask(0o077)
        execute(options)
