# SPDX-License-Identifier: Apache-2.0
"""CPU models and isolated server helpers. No device runtime or engine import."""
import ast
import ctypes
import json
import math
from pathlib import Path
import random
import struct
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
CUDA = ROOT/"src/cuda/src"
WEB = ROOT/"src/common/serve/server.py"
KERNEL = (CUDA/"kv/haro_cow_shared_attn.cu").read_text(encoding="utf8")
SPLAT = (CUDA/"kernels/cuda/haro_splat_kv.cu").read_text(encoding="utf8")
VERIFY = (CUDA/"core/verify.cpp").read_text(encoding="utf8")
GEN = (CUDA/"program/generate.cpp").read_text(encoding="utf8")
PAGED = (CUDA/"kv/haro_cow_paged.cuh").read_text(encoding="utf8")
S = WEB.read_text(encoding="utf-8-sig")
M = ast.parse(S)
funcs = [x for x in ast.walk(M) if isinstance(x, ast.FunctionDef) and
         x.name in {"_splat_reserve_mib", "_splat_cow_info", "_update_info"}]
assert len(funcs) == 3
api = {}
exec(compile(ast.Module(body=funcs, type_ignores=[]),str(WEB),"exec"),api)
metrics = {"max_abs_diff": 0., "numerical_groups": 0, "output_components": 0,
           "shared_vectors": 0, "independent_shared_reads": 0}
D = 256
NS = 64

def f(x):
    return ctypes.c_float(x).value

def qsa(cell, n, table, nslots):
    if not 0 <= cell < n or cell//4 >= len(table):
        return None
    slot=table[cell//4]
    return (slot, cell%4) if 0 <= slot < nslots else None

def cold(phys, limit, local, per, cap):
    if not (0 <= phys < limit and 0 <= local < per):
        return None
    idx=phys*per+local
    return idx if idx < cap else None

def admissible(on, ids, end, shapes=True, device=True, tree=False, slots=True):
    return (on and slots and not tree and shapes and device and 2 <= len(ids) <= 4
            and len(set(ids)) == len(ids) and end >= 256)

def certified(origins, ends, lcp, sink, width):
    if len(set(origins)) != 1 or 0 in origins:
        return 0
    return max(0,(min([lcp]+ends)-sink)//width)

def plan(selections, shared, capacities):
    result={}
    for branch, row in enumerate(selections):
        if len(row)>128 or len(row)!=len(set(row)):
            raise ValueError("selection")
        for pg in row:
            if not 0 <= pg < capacities[branch]:
                raise ValueError("page")
            owner=0 if pg<shared else branch
            result.setdefault((pg%NS,owner,pg),set()).add(branch)
    return result

def observe(items, span, uid):
    # Count once per selected page even if both planes hit host chunks.
    total=host=0
    for page in items:
        if page<0 or page>=span:
            return None
        ids=[uid[i] for i in (page,page+span)]
        if not all(ids):
            return None
        host+=int(any(i&1 for i in ids))
        total+=1
    return host if total else None

def decode(block, bits, unsigned=False):
    raw=block[2:]
    scale=struct.unpack("<e",block[:2])[0]
    if bits==4:
        return [f((((raw[j%16]>>(4*(j//16)))&15)-(0 if unsigned else 8))*scale) for j in range(32)]
    return [f((sum(((raw[j//8+4*k]>>(j%8))&1)<<k for k in range(3))-3.5)*scale)
            for j in range(32)]

def vector(rng, variance=False):
    return [f(rng.uniform(0.,1.25) if variance else rng.uniform(-.75,.75)) for _ in range(D)]

def sample(rng,i):
    return vector(rng),vector(rng),vector(rng,True) if i%3 else None,f((i%5)-2.)

def score(q,item):
    k,_,var,lw=item
    terms=[]
    for lane in range(32):
        d=(lane//4)*32+(lane%4)*4
        dot=mgf=0.
        for i in (0,1,2,3,16,17,18,19):
            x=q[d+i]
            dot=f(dot+x*k[d+i])
            if var is not None:
                mgf=f(mgf+f(x*x/512)*var[d+i])
        terms.append((dot,mgf))
    for stride in [16,8,4,2,1]:
        terms=[(f(a+c),f(b+d)) for (a,b),(c,d) in zip(terms,terms[stride:])]
    dot,mgf=terms[0]
    return f(f(dot/16 + min(6.,max(0.,mgf))) + lw)

def independent(q, data):
    # Separate contiguous-vector two-pass implementation. Round logits, weights,
    # normalization and accumulation to FP32. No grouped code or split reduction.
    z=[]
    for k,_,var,lw in data:
        dot=f(math.fsum(a*b for a,b in zip(q,k)))
        adjust=0 if var is None else f(math.fsum(a*a*b for a,b in zip(q,var))/512)
        z.append(f(dot/16+min(6.,max(0.,adjust))+lw))
    hi=max(z)
    w=[f(math.exp(v-hi)) for v in z]
    denom=f(math.fsum(w))
    out=[0.]*D
    for ww,(_,v,_,_) in zip(w,data):
        out=[f(a+ww*x) for a,x in zip(out,v)]
    return [f(v/denom) for v in out]

def push(part, q, item):
    x=score(q,item)
    old,den,acc=part
    hi=max(old,x)
    a,b=f(math.exp(f(old-hi))),f(math.exp(f(x-hi)))
    return hi,f(den*a+b),[f(t*a+f(b*v)) for t,v in zip(acc,item[1])]

def reduce_rows(parts):
    mx=max(item[0] for item in parts.values())
    den=0.
    acc=[0.]*D
    for s in sorted(parts):
        peak,mass,vec=parts[s]
        weight=f(math.exp(f(peak-mx)))
        den=f(den+mass*weight)
        acc=[f(v+weight*u) for v,u in zip(acc,vec)]
    return [f(v/den) for v in acc]

def compare(test, q, events, inputs):
    a=[{} for _ in q]
    empty=(-math.inf,0.,[0.]*D)
    for split,rows,item in events:
        for b in rows:
            a[b][split]=push(a[b].get(split,empty),q[b],item)
    for b,query in enumerate(q):
        gold=independent(query,inputs[b])
        got=reduce_rows(a[b])
        delta=max(abs(x-y) for x,y in zip(gold,got))
        test.assertTrue(all(math.isfinite(v) for v in got))
        test.assertLessEqual(delta,1e-6)
        metrics["max_abs_diff"]=max(metrics["max_abs_diff"],delta)
        metrics["output_components"]+=D
    metrics["numerical_groups"]+=1

class CowReference(unittest.TestCase):
    def test_dense_grouped_online_merge(self):
        for m in (2,3,4):
            r=random.Random(46976+m)
            q=[vector(r) for _ in range(m)]
            shared=[sample(r,i) for i in range(131)]
            tails=[[sample(r,i) for i in range(5*b+3)] for b in range(m)]
            hot=[[(vector(r),vector(r),None,0.) for _ in range(b+1)] for b in range(m)]
            events=[(i%NS,range(m),x) for i,x in enumerate(shared)]
            metrics["shared_vectors"]+=len(shared)
            metrics["independent_shared_reads"]+=len(shared)*m
            for b in range(m):
                events.extend((j%NS,[b],v) for j,v in enumerate(tails[b]))
                events.extend((j%NS,[b],v) for j,v in enumerate(hot[b]))
            compare(self,q,events,[hot[b]+shared+tails[b] for b in range(m)])

    def test_selected_union_and_branch_masks(self):
        r=random.Random(7)
        sels=[[3,0,70],[0,64,70],[64,0,3,70],[3,70]]
        grouped=plan(sels,66,[80]*4)
        self.assertEqual(grouped[(0,0,0)],{0,1,2})
        self.assertEqual(grouped[(0,0,64)],{1,2})
        self.assertEqual(len([k for k in grouped if k[2]==70]),4)
        events=[]
        pages={}
        for (split,owner,pg),mask in grouped.items():
            items=[(vector(r),vector(r),None,0.) for _ in range(64)]
            pages[owner,pg]=items
            events.extend((split,mask,x) for x in items)
            if pg<66:
                metrics["shared_vectors"]+=64
                metrics["independent_shared_reads"]+=len(mask)*64
        queries=[vector(r) for _ in sels]
        inputs=[[x for pg in row for x in pages[0 if pg<66 else b,pg]] for b,row in enumerate(sels)]
        compare(self,queries,events,inputs)

    def test_large_log_weight_and_tilt_clamp(self):
        r=random.Random(23)
        v=vector(r)
        a=([0.]*D,v,[100.]*D,1000.)
        b=([0.]*D,vector(r),None,1005.)
        self.assertEqual(score([1.]*D,a),1006.)
        compare(self,[[1.]*D,[0.]*D],[(0,[0,1],a),(0,[0,1],b)],[[a,b],[a,b]])

    def test_lane_coverage(self):
        d=[32*(l//4)+4*(l%4)+(i&3)+16*(i>>2) for l in range(32) for i in range(8)]
        self.assertEqual(sorted(d),list(range(256)))

    def test_q3_bitplanes(self):
        u=[(j*5+3)&7 for j in range(32)]
        raw=b''.join(sum(((z>>k)&1)<<j for j,z in enumerate(u)).to_bytes(4,'little') for k in range(3))
        self.assertEqual(decode(struct.pack("<e",.25)+raw,3),[(v-3.5)*.25 for v in u])

    def test_q4_and_unsigned_variance(self):
        v=struct.pack("<e",.125)+bytes(i+((15-i)<<4) for i in range(16))
        want=list(range(16))+list(range(15,-1,-1))
        self.assertEqual(decode(v,4),[(x-8)*.125 for x in want])
        self.assertEqual(decode(v,4,True),[x*.125 for x in want])

    def test_cell_and_slot_guards(self):
        for n in [1,3,4,63,64,65,65536,131072,262144,524288,1048576,4194304]:
            table=[1]*((n+3)//4)
            self.assertIsNone(qsa(-1,n,table,2))
            self.assertIsNone(qsa(n,n,table,2))
            self.assertIsNone(qsa(2147483647,n,table,2))
            self.assertEqual(qsa(n-1,n,table,2),(1,(n-1)%4))
            for bad in (-1,2,2147483647):
                table[-1]=bad
                self.assertIsNone(qsa(n-1,n,table,2))
            table.pop()
            self.assertIsNone(qsa(n-1,n,table,2))
        for expr in ('cell<lim.max_cells','cell/page<lim.n_pages','raw<lim.num_slots','b.num_slots<=0'):
            self.assertIn(expr,PAGED)

    def test_chunk_and_local_guards(self):
        for n in [1,2,1024,65536]:
            for per in [1,64,256]:
                cap=n*per
                self.assertEqual(cold(n-1,n,per-1,per,cap),cap-1)
                for pair in ((-1,0),(n,0),(2147483647,0),(0,-1),(0,per)):
                    self.assertIsNone(cold(pair[0],n,pair[1],per,cap))
                self.assertIsNone(cold(n-1,n,per-1,per,cap-1))
        self.assertIn('phys_chunk < pool_chunks',KERNEL)
        self.assertIn('i >= capacity',KERNEL)

    def test_selection_rejection(self):
        for row in [[-1],[9],[0,0],list(range(129))]:
            with self.assertRaises(ValueError):plan([row],8,[9])

    def test_default_off_and_scratch(self):
        self.assertFalse(admissible(False,[0,1],46976))
        self.assertIn('bool cow_shared_attn = false;',GEN)
        self.assertIn('splat_any && tc_cow_ && batch_rec_ && !tree_rec_',VERIFY)
        self.assertIn('if (casc == 0 && !did_coalesce)',VERIFY)
        self.assertIn('if (casc == 0 && haro::kernels::haro_splat_kv_cow_on()',VERIFY)
        self.assertNotIn('cudaMalloc',KERNEL)
        self.assertNotIn('__expf(',KERNEL.split('// r7f2.')[1])
        self.assertEqual([((n+255)//256)*256 for n in [16,16+24]],[256,256])
        for h in (16,24):
            self.assertLessEqual(h*NS*258+2*129,h*96*258+256)
        self.assertIn('constexpr int kNS = 64;',KERNEL)

    def test_fallback_limits(self):
        for ids in [[1],[2,2],[1,2,3,4,5]]:
            self.assertFalse(admissible(True,ids,46976))
        for kw in [dict(tree=True),dict(shapes=False),dict(device=False),dict(slots=False)]:
            self.assertFalse(admissible(True,[1,2],46976,**kw))
        self.assertTrue(admissible(True,[1,2,3,4],256))
        self.assertFalse(admissible(True,[1,2],255))

    def test_copy_certificate_and_reuse(self):
        self.assertEqual(certified([2,2],[50000,9000],46976,64,4096),2)
        self.assertEqual(certified([2,3],[50000,50000],46976,64,4096),0)
        self.assertEqual(certified([0,0],[50000,50000],46976,64,4096),0)
        self.assertEqual(certified([2,2],[50000,50000],4159,64,4096),0)
        self.assertIn('splat_cow_limit(rows, S)',(ROOT/'include/haro/core/verify.hpp').read_text(encoding='utf8'))
        self.assertIn('dst.cow_until=std::min(src.cow_until,src.host_cold_end)',SPLAT)

    def test_backing_and_unknown(self):
        self.assertEqual(observe([0,1],2,[2,4,6,8]),0)
        self.assertEqual(observe([0,1],2,[2,3,6,9]),1)
        self.assertEqual(observe([0,1],2,[3,5,6,9]),2)
        self.assertIsNone(observe([1],2,[2,0,4,8]))
        self.assertIsNone(observe([],1,[2,2]))
        self.assertIsNone(observe([2],2,[2,4,6,8]))

    def test_status_raw_info(self):
        obj=SimpleNamespace(info={})
        info=api['_splat_cow_info']
        self.assertIsNone(info(obj.info)['host_lookups'])
        api['_update_info'](obj,'INFO cow_shared_attn_calls=16 splat_cow_shared_attn_calls=7')
        api['_update_info'](obj,'INFO host_lookups=0 host_lookups_valid=1 splat_page_selections=58')
        self.assertEqual(info(obj.info)['host_lookups'],0)
        self.assertEqual(info(obj.info)['splat_cow_shared_attn_calls'],7)
        for v,valid,t,expected in [(2,1,5,2),(2,0,5,None),(0,1,0,None),(-1,1,3,None),(8,1,4,None)]:
            api['_update_info'](obj,f'INFO host_lookups={v} host_lookups_valid={valid} splat_page_selections={t}')
            self.assertEqual(info(obj.info)['host_lookups'],expected)
        self.assertIn('"engine_release": "v13-unified-r7f2"',S)

    def test_reserve_parser(self):
        parse=api['_splat_reserve_mib']
        for v in ('256','512','1536','2048','4096','2147483647'):
            self.assertEqual(parse(v),v)
        for v in ('','255','1.4','-512','+512',' 512','0x100','2147483648','99999999999','１２３４'):
            with self.assertRaises(ValueError):parse(v)
        self.assertIn('if (r7f2_reserve_mib>=256) return r7f2_reserve_mib;',SPLAT)
        self.assertIn('int splat_vram_reserve_mib = -1;',GEN)
        self.assertIn('HARO_SPLAT_PAGES_VRAM_RESERVE_MIB',GEN)

    def test_paged_subgroup_boundary(self):
        import re
        h=(ROOT/'include/haro/kernels/qsa_decode_attn.hpp').read_text(encoding='utf8')
        limit=int(re.search(r'kQsaCowMaxGroup\s*=\s*(\d+)',h)[1])
        self.assertEqual(limit,16)
        def check(rows):
            parts = [rows[i:i+limit] for i in range(0,len(rows),limit)]
            return rows[0]!=rows[-1],sum(g[0]!=g[-1] for g in parts if len(g)>1)
        self.assertEqual(check([0]*limit+[1]*limit),(True,0))
        self.assertEqual(check([0]*8+[1]*8),(True,1))
        self.assertIn('decision.cross_groups+=int(brow_[t0]!=brow_[t0+m-1]);',VERIFY)
        for k in ['brow_window_diff','cross_groups','paged_attempts','paged_hits','splat_branches']:
            self.assertIn(k+'=%d',VERIFY)

    def test_diagnostic_once(self):
        self.assertEqual(VERIFY.count('haro r7f2 cow dispatch:'),1)
        for k in ['splat_any','batch_rec_','tree_rec_','m_cow_shared_end_nonnull','brow_diff',
                  'cow_paged256_called','cow_paged256_rc','splat_cow_called','splat_cow_rc']:
            self.assertIn(k+'=%d',VERIFY)
        self.assertIn('printed.test_and_set(std::memory_order_relaxed)',VERIFY)
        self.assertIn('explain_cow=tc_cow_ && te-tb>=2',VERIFY)
        self.assertIn('std::fflush(stderr)',VERIFY)


def require_compiler_evidence(log):
    """Later build gate. Require both kernel variants and the reduction."""
    import re
    sections=re.split(r'Function properties for\s+',log)[1:]
    kernels={}
    for body in sections:
        name=body.splitlines()[0]
        if 'haro_splat_cow_shared_attn' not in name and 'cow_merge' not in name:
            continue
        values=re.search(r'(\d+) bytes spill stores,\s*(\d+) bytes spill loads',body)
        if not values or int(values[1]) or int(values[2]):
            raise RuntimeError("missing or nonzero ptxas spill evidence for "+name)
        kernels[name]=True
    if sum("haro_splat_cow_shared_attn" in s for s in kernels)<2 or not any("cow_merge" in s for s in kernels):
        raise RuntimeError("missing Splat CTA variants or merge")
    return len(kernels)


class FrozenFallbackPolicy(unittest.TestCase):
    """Independent CPU examples for the three RC1 corrections."""
    policy = (ROOT/"include/haro/kernels/haro_splat_cow_policy.hpp").read_text(encoding="utf8")
    coda = (CUDA/"kernels/cuda/haro_coda.cuh").read_text(encoding="utf8")

    @staticmethod
    def keys(streams, page, shared=8192, sink=64, device_pages=128, max_pages=128):
        labels = {}
        result = []
        for i,(origin,until,cold) in enumerate(streams):
            labels.setdefault(origin,i+1)
            end = sink + 64*(page+1)
            allowed = (origin and 0 <= page < min(device_pages,max_pages) and
                       end <= min(shared,until,cold))
            tag = labels[origin] if allowed else (0x80000000 | i)
            result.append((tag,page))
        return result

    def test_private_and_full_width_origins(self):
        a,b = (1 << 62) | 17, (1 << 61) | 17
        streams = [(v,8192,8192) for v in [0,0,a,b,a,0]]
        keys = self.keys(streams,0)
        self.assertEqual([x[0] for x in keys],[0x80000000,0x80000001,3,4,3,0x80000005])
        self.assertEqual(len(set(keys)),5)
        self.assertEqual(len(set(self.keys([(0,8192,8192)]*32,0))),32)
        self.assertNotIn("cr.origin_gen = 0u;",VERIFY)
        self.assertIn("splat_policy::origin_tag(cruns, n_cruns - 1)",VERIFY)
        self.assertIn("prev->cow_origin == st->cow_origin",self.policy)
        self.assertIn("tag == runs[i].origin_gen ? tag : splat_policy::private_tag(i)",SPLAT)

    def test_complete_pages_only(self):
        base = (6,8192,8192)
        for end in (0,64,127,128,129,4095,4096,4097):
            for pg in (-1,0,1,61,62,63,64):
                for runs,shared in [([base,(6,end,8192)],8192),([base,(6,8192,end)],8192),([base,base],end)]:
                    x,y = self.keys(runs,pg,shared)
                    self.assertEqual(x==y,0 <= pg < max(0,end-64)//64)
        for limits in [dict(device_pages=1),dict(max_pages=1),dict(shared=0)]:
            self.assertEqual(len(set(self.keys([base,base],1,**limits))),2)
        self.assertIn("min(p.stream_cert_pages[s_id], min((cow_shared_end - sink_len) / 64, n_cold))",SPLAT)
        self.assertIn("splat_policy::page_tag(s_id, p.stream_origin_gen[s_id], pg, shared_pages)",SPLAT)

    def test_cascade_all_runs_or_private(self):
        def accepts(runs,shared=4096):
            return (len(runs)>=2 and shared>=4096 and
                    all(origin and origin==runs[0][0] and min(until,cold)>=4096 for origin,until,cold in runs))
        a = (7,4096,4096)
        self.assertTrue(accepts([a,a]))
        self.assertFalse(accepts([a,a],4095))
        for bad in ((0,4096,4096),(7+(1<<32),4096,4096),(7,4095,8192),(7,8192,4095)):
            for i in range(3):
                rows = [a]*3
                rows[i] = bad
                self.assertFalse(accepts(rows))
        self.assertIn("splat_policy::cascade_member(sx.splat, leader, batch_cow_shared_end_)",VERIFY)
        self.assertIn("!cascade_uncertified && haro::kernels::haro_cross_stream_coalesce_on()",VERIFY)
        self.assertIn("if (!splat_policy::cascade_member(st, L0, shared_end)) return 0;",SPLAT)
        self.assertEqual(SPLAT.count("p < 0 || p >= T.cert_pages || u.pid == nullptr"),2)
        self.assertEqual(SPLAT.count("return a != 0 && L0.pid["),2)

    def test_graph_cannot_replay_old_certificate(self):
        # Same slots and positions, but a reset, a fresh fork or a shorter cold copy.
        a = (4,8192,8192)
        for other in [(0,8192,8192),(5,8192,8192),(4,4096,8192),(4,8192,4096)]:
            self.assertNotEqual(self.keys([a,a],63),self.keys([a,other],63))
        header = (ROOT/"include/haro/core/verify.hpp").read_text(encoding="utf8")
        self.assertIn("append_splat_fallback_key(k, rows, S,",header)
        key = VERIFY.split("void Verifier::append_splat_fallback_key",1)[1].split("int Verifier::splat_cow_limit",1)[0]
        for tok in ("other.cow_origin == st.cow_origin", "key.push_back(pages)", "splat_policy::cascade_member"):
            self.assertIn(tok,key)

    @staticmethod
    def simulate(free, reserve, pending=280, device=0, host=0, chunk=2*1048576):
        # Replay actual chunk grants one at a time instead of using the closed form.
        for _ in range(pending):
            if free - chunk >= reserve*1048576:
                device += 1
                free -= chunk
            else:
                host += 1
        return device,host,host>0 and host>=device

    def test_single_reserve_and_real_demand(self):
        self.assertNotIn("HARO_SPLAT_PAGES_VRAM_RESERVE_MIB",self.coda)
        for marker in ("G.reserve_mib = pages_after_overlay_reserve_mib();",
                       "demand.reserve_mib = pool.effective_reserve_mib();", "demand.chunk_bytes = pool.a.G;",
                       "splat_policy::capacity(fr, G.effective_reserve_mib(), a.G)",
                       "std::count(store->map.begin(), store->map.end(), &pool.zero)"):
            self.assertIn(marker,SPLAT)
        self.assertIn("demand.projected_host(free_b)",self.coda)
        self.assertIn("demand.half_on_host(host_chunks)",self.coda)
        self.assertNotIn("const double est_pages",self.coda)
        chunk = 2*1048576
        def demand(ctx,heads,page_bytes,layers):
            used = ((ctx+63)//64)*heads*2*page_bytes
            return layers*((used+chunk-1)//chunk)
        self.assertEqual(demand(131072,2,7168,10),280)
        self.assertEqual(demand(131072,2,9216,10),360)
        self.assertEqual(demand(131073,2,7168,10),290)
        self.assertEqual(demand(64,2,7168,10),10)
        free = 6536*1048576//10
        self.assertEqual(self.simulate(free,2048),(0,280,True))
        self.assertEqual(self.simulate(free,256),(198,82,False))
        self.assertEqual(self.simulate(free,512),(70,210,True))
        self.assertEqual(self.simulate(free,256,60,150,70),(210,70,False))

    def test_whole_chunk_threshold_and_partial_room(self):
        mib = 1048576
        free = 6536*mib//10
        for r in range(256,660):
            device,host,on = self.simulate(free,r)
            self.assertEqual(device,max(0,free-r*mib)//(2*mib))
            self.assertEqual(on,r>=372)
            if r in (372,373):
                self.assertEqual((device,host),(140,140))
                self.assertGreater(free-r*mib,280*mib)
        for n in (1,2,7,140,279,280):
            boundary = (256+2*n)*mib
            self.assertEqual(self.simulate(boundary,256,n),(n,0,False))
            self.assertEqual(self.simulate(boundary-1,256,n)[:2],(n-1,1))
        self.assertEqual(self.simulate(256*mib,256,0),(0,0,False))


class FutureBuildGate(unittest.TestCase):
    def test_missing_and_nonzero_spills_refused(self):
        lines=''.join('ptxas info : Function properties for '+name+'\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n'
                      for name in ('haro_splat_cow_shared_attn_0','haro_splat_cow_shared_attn_1','cow_merge'))
        self.assertEqual(require_compiler_evidence(lines),3)
        for invalid in ('',lines.replace('0 bytes spill loads','4 bytes spill loads',1),
                        lines.replace("cow_merge","other"),lines.replace("spill stores","")):
            with self.assertRaises(RuntimeError):require_compiler_evidence(invalid)


if __name__=="__main__":
    import sys
    if len(sys.argv)==3 and sys.argv[1]=="--ptxas-log":
        print("Checked Splat kernels",require_compiler_evidence(Path(sys.argv[2]).read_text(encoding="utf8")))
        raise SystemExit(0)
    outcome=unittest.main(verbosity=2,exit=False)
    print(json.dumps(metrics,sort_keys=True))
    raise SystemExit(0 if outcome.result.wasSuccessful() else 1)
