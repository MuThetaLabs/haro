"""Server boundary tests. Uses an in-process authorization stub only."""
import json
from pathlib import Path
import sys
import unittest
from dataclasses import replace

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from serve.slot_class_router import Bounds, EXP, PROD, Lease, Refused, SlotClassRouter

NAME="X-Haro-Slot-Class"
CAPS=(262144,131072,131072,131072)
ON={"HARO_ASYMMETRIC_SLOTS":"1"}
BOUND=Bounds(1000,1000,333,7000,0,True,50000)
AUTH={"one":"operator","two":"worker","three":"tester"}.get


def create(caps=CAPS, **settings):
    return SlotClassRouter.from_env(caps,AUTH,environ=ON,clock=lambda:100,**settings)


def send(r,role=EXP,**overrides):
    args=dict(credential="three", fields=[(NAME,role)], expanded_input=128,
              max_tokens=131072 if role==PROD else 65536)
    args.update(overrides)
    return r.submit(**args)


class RouterTests(unittest.TestCase):
    def setUp(self):
        self.r=create(queue_enabled=True)
        self.assertTrue(self.r.observe(BOUND))

    def denied(self,status,fn,*args,**kwargs):
        with self.assertRaises(Refused) as e:
            fn(*args,**kwargs)
        self.assertEqual(e.exception.status,status)

    def test_switches(self):
        for env in ({},{"HARO_ASYMMETRIC_SLOTS":"0"}):
            self.assertIsNone(SlotClassRouter.from_env(CAPS,AUTH,environ=env))
        for val in ("True","yes"," 1","01",1,True,None):
            self.denied(503,SlotClassRouter.from_env,CAPS,AUTH,
                        environ={"HARO_ASYMMETRIC_SLOTS":val})
        self.assertEqual(create().handle_queue("GET","/v1/queue","one")[0],404)

    def test_unauthenticated_before_parse(self):
        class Trap:
            def __iter__(self):
                raise AssertionError("parsed first")
        self.denied(401,self.r.classify,"operator",Trap(),object())
        self.denied(401,self.r.submit,"no",Trap(),None,expanded_input="bad",max_tokens=-1)
        self.denied(401,self.r.queue_json,None)
        def fail(_):
            raise RuntimeError("forbidden sentinel")
        r=SlotClassRouter(CAPS,fail)
        self.denied(401,r.classify,"one",[])
        self.assertIsNone(self.r.dispatch())

    def test_backend_only(self):
        for k in ("X-Role","Authorization","X-Haro-Trusted-Role","X-Request-Id","X-Model",
                  "X-Haro-User","X-Forwarded-Role","Role","Credential","Model"):
            for value in ("operator","coordinator",PROD):
                fields=[(k,value),(NAME,PROD)]
                self.denied(403,self.r.classify,"two",fields)
                self.denied(401,self.r.classify,"missing",fields)
        self.denied(403,self.r.classify,"two",[],"coordinator")
        self.denied(403,self.r.classify,"one",[])
        self.denied(403,self.r.classify,"one",[(NAME,EXP)])
        self.assertEqual(self.r.classify("three",[]),EXP)

    def test_header_grammar(self):
        self.assertEqual(self.r.classify("one",[(NAME.upper(),PROD)]),PROD)
        self.assertEqual(self.r.classify("two",[(NAME.lower().encode(),EXP.encode())]),EXP)
        for x in (None,True,[],{},1,"","prod","RESERVED_prod"," RESERVED_PROD",
                  PROD+" ",EXP+"\n",PROD+"\x00",PROD+","+EXP,EXP+","+EXP,b"\xff","ＲESERVED_PROD"):
            self.denied(400,self.r.classify,"three",[(NAME,x)])
        for key in ("",NAME+" ",NAME+"\n",NAME+":","é",None,True):
            self.denied(400,self.r.classify,"three",[(key,PROD)])
        for raw in ({NAME:PROD},[None],[(NAME,)],[(NAME,EXP,"")],None):
            self.denied(400,self.r.classify,"three",raw)

    def test_repeated_fields(self):
        for x in (NAME.upper(),NAME.lower(),NAME.encode()):
            for y in (NAME,NAME.lower(),NAME.upper()):
                for v in (PROD,EXP):
                    for w in (PROD,EXP):
                        self.denied(400,self.r.classify,"three",[(x,v),("X", "x"),(y,w)])

    def test_aliases(self):
        for alias,role in (("coordinator",PROD),("subagent",EXP)):
            self.assertEqual(self.r.classify("three",[],alias),role)
            self.assertEqual(self.r.classify("three",[(NAME,role)],alias),role)
            self.denied(400,self.r.classify,"three",[(NAME,EXP if role==PROD else PROD)],alias)
        for alias in ("","admin","Default","coordinator ","coordinator,subagent",
                      False,1,None,[],{}):
            self.denied(400,self.r.classify,"three",[],alias)

    def test_profile_validation(self):
        for caps in ((),(True,),(0,),(65536,),(131072.0,),(262144,65536),
                     (131072,262144),(131072,)*5):
            self.denied(400,create,caps)
        self.denied(400,create,micro="on")
        self.denied(400,create,queue_enabled=1)

    def test_independent_bounds(self):
        r=create(queue_limit=1)
        r.observe(BOUND)
        a=send(r)
        self.denied(429,send,r)
        p=send(r,PROD)
        self.denied(429,send,r,PROD)
        self.assertIs(r.dispatch().ticket,p)
        self.assertIs(r.dispatch().ticket,a)
        self.assertIsNone(r.dispatch())

    def test_no_borrow(self):
        r=self.r
        for _ in range(4):
            send(r)
        for i in range(1,4):
            self.assertEqual(r.dispatch().slot,i)
        self.assertIsNone(r.dispatch())
        send(r,PROD)
        p=r.dispatch()
        self.assertEqual(p.slot,0)
        send(r,PROD)
        self.assertIsNone(r.dispatch())
        r.complete(p,terminal=True)
        self.assertEqual(r.dispatch().slot,0)

    def test_priority_and_disjoint_queues(self):
        r=self.r
        first=send(r)
        t=send(r,PROD)
        self.assertIsNone(r.dispatch(production_ready=True))
        p=r.dispatch()
        self.assertIs(p.ticket,t)
        second=send(r,PROD)
        self.assertIsNone(r.dispatch())
        r.complete(p,terminal=True)
        self.assertIs(r.dispatch().ticket,second)
        self.assertIs(r.dispatch().ticket,first)

    def test_solo_and_agent_floor(self):
        for n,floor in ((131072,65536),(262144,131072),(524288,131072)):
            r=create((n,))
            self.denied(503,send,r)
            self.denied(413,send,r,PROD,max_tokens=floor-1)
            self.denied(413,send,r,PROD,max_tokens=floor,expanded_input=n-floor-1)
            t=send(r,PROD,max_tokens=floor,expanded_input=n-floor-2)
            self.assertEqual(r.dispatch().ticket.max_tokens,t.max_tokens)
        self.denied(413,send,self.r,max_tokens=65535)
        self.denied(413,send,self.r,expanded_input=65535)
        self.denied(413,send,self.r,max_tokens=131072)
        for k in ("expanded_input","max_tokens"):
            for value in (1.0,None,-1,True,2**64,"65536",[]):
                self.denied(400,send,self.r,**{k:value})

    def test_matching_micro_only(self):
        r=create((524288,32768,131072,65536),micro=True)
        r.observe(BOUND)
        send(r,max_tokens=65536)
        send(r,max_tokens=16384)
        send(r,max_tokens=32768)
        self.assertEqual([r.dispatch().slot for _ in range(3)],[2,1,3])

    def test_disconnect_requires_fence(self):
        t=send(self.r)
        l=self.r.dispatch()
        self.assertFalse(self.r.disconnect(t))
        self.denied(409,self.r.complete,l,terminal=False)
        self.denied(409,self.r.complete,l,terminal=1)
        self.denied(409,self.r.complete,Lease(t,l.slot),terminal=True)
        self.assertTrue(json.loads(self.r.queue_json("one"))["slots"][1]["busy"])
        self.r.complete(l,terminal=True)
        send(self.r)
        self.r.dispatch()
        self.denied(409,self.r.complete,l,terminal=True)
        self.denied(409,self.r.disconnect,t)
        another=send(self.r)
        self.assertTrue(self.r.disconnect(another))

    def test_latency_gate_and_drain(self):
        for k,value in (("blocking_us",1001),("jitter_us",334),("production_us",7001),
                        ("wait_us",1001),("production_us",0),("measured",False),
                        ("contention",1),("wait_us",True),("expires_us",100)):
            r=create()
            self.denied(503,send,r)
            r.observe(BOUND)
            send(r)
            live=r.dispatch()
            pending=send(r)
            p=send(r,PROD)
            self.assertFalse(r.observe(replace(BOUND,**{k:value})))
            self.assertEqual(r.drain_rejected(),(pending,))
            self.assertIs(r.dispatch().ticket,p)
            self.assertFalse(r.observe(BOUND))
            self.denied(503,send,r)
            r.complete(live,terminal=True)

    def test_clock_expiry(self):
        now=[0]
        r=SlotClassRouter(CAPS,AUTH,clock=lambda:now[0])
        r.observe(BOUND)
        t=send(r)
        now[0]=BOUND.expires_us
        self.assertIsNone(r.dispatch())
        self.assertEqual(r.drain_rejected(),(t,))
        self.assertFalse(r.observe(replace(BOUND,expires_us=100000)))

    def test_queue_endpoint(self):
        for verb,path,token,want in (("GET","/v1/queue","bad",401),("POST","/v1/queue","one",404),
                                     ("GET","/v1/queue?x=1","two",404),("GET","/v1/queue","two",200)):
            status,headers,body=self.r.handle_queue(verb,path,token)
            self.assertEqual(status,want)
            self.assertEqual(headers["Cache-Control"],"no-store")
            if status!=200:
                self.assertEqual(body,b"{}")

    def test_opaque_occupancy(self):
        # Exhaust all 16 masks. Fields change while occupancy stays constant.
        for mask in range(16):
            baseline=None
            for sample in range(12):
                r=create(queue_enabled=True)
                r.observe(BOUND)
                sentinel=f"opaque-{mask}-{sample}-text"
                fields=[(key,sentinel) for key in
                        ("X-Request-Id","X-User","X-Tool","X-Attachment","X-Prompt","X-Model")]
                leases=[]
                if mask&1:
                    send(r,PROD,fields=fields+[(NAME,PROD)],alias="coordinator" if sample%2 else "default")
                    leases.append(r.dispatch())
                for _ in range(3):
                    send(r,fields=fields,alias="subagent" if sample%2 else "default",expanded_input=sample+1)
                    leases.append(r.dispatch())
                for l in leases:
                    if not mask&(1<<l.slot):
                        r.complete(l,terminal=True)
                body=r.queue_json("three")
                self.assertNotIn(sentinel.encode(),body)
                expected={"slots":[dict(id=i,busy=bool(mask&(1<<i))) for i in range(4)]}
                self.assertEqual(body,json.dumps(expected,separators=(",",":")).encode())
                if baseline is None:
                    baseline=body
                self.assertEqual(body,baseline)


if __name__=="__main__":
    unittest.main(verbosity=2)
