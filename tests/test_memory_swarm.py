"""Host-only tests for the authenticated page service."""
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"src/common" if (root/"src/common/serve").is_dir() else root))
from serve.memory_swarm import attach, Document, Memory, strict, root_layout


class Service(unittest.TestCase):
    def setUp(self):
        self.users = {0:(4, 2, 3), 1:(4, 1, 4), 2:(7, 2, 3)}
        self.key = tuple(range(1, 14))
        self.inputs = {(4,i): Document(i, (i,)*65536, (((0,)*16,(0,)*16),)*1015, self.key,
                                        *root_layout(i,2,4,65536,self.key,0))
                       for i in (1, 2)}
        self.m = Memory(self.users.get, lambda:self.key,
                        lambda u,i:self.inputs.get((u[0],i)), 1,2,3,262144)
        self.encode = dict(source=1,version=1,format="hctx.1",layout="q4.fp32.v1",
                           length=65536, logical_pages=1015, extent=1015*368640,index_schema=1)
        self.mount = dict(items=[dict(id=1,version=1)],q=[1]*16,mode="selected_exact",limit=262144)

    def call(self, op, data, user=0):
        return self.m.call(user, "/v1/memory/"+op, data)

    def view(self, i, mode="selected_exact"):
        self.call("encode",dict(self.encode,source=i))
        return self.call("mount",dict(self.mount,items=[dict(id=i,version=1)],mode=mode))["handle"]

    def tape(self, handles, user=0, ids=(11,12), limit=262144):
        return self.m.resolve(user,handles,ids,131072,limit)

    def test_order(self):
        h, g = self.view(2), self.view(1)
        self.assertEqual(self.m.catalog(0), [(1,1,65536),(2,1,65536)])
        self.assertEqual(self.m.catalog(2), [])
        self.assertEqual(self.tape([h,g]), self.tape([g,h]))
        self.assertEqual(self.tape([h,g]), [1]*448+[2]*448+[11,12])
        self.assertRaises(ValueError,self.tape,[g,g])
        self.assertRaises(ValueError,self.tape,[g],ids=(1,)*131072)
        self.assertRaises(ValueError,self.tape,[g],limit=65536)
        self.assertRaises(ValueError,self.m.resolve,0,[g],[],4096,262144)

    def test_authority(self):
        h = self.view(1)
        for which in (None,1,2,3):
            self.assertRaises(ValueError,self.tape,[h],user=which)
        self.assertRaises(ValueError,self.m.release,1,h)
        self.assertRaises(ValueError,self.call,"mount",self.mount,2)
        self.users[0] = (4,2,4)
        self.assertRaises(ValueError,self.tape,[h])
        self.users[0] = (4,2,3)
        self.inputs.clear()
        self.assertRaises(ValueError,self.tape,[h])
        self.assertEqual(self.m.catalog(0),[])

    def test_modes(self):
        h, g = self.view(1,"advisory"), self.view(2)
        self.assertEqual(self.tape([h]),[11,12])
        self.assertRaises(ValueError,self.tape,[h,g])
        self.m.release(0,h)
        self.assertRaises(ValueError,self.tape,[h])
        self.key += (82,)
        self.assertRaises(ValueError,self.tape,[g])

    def test_sealed_backing(self):
        from dataclasses import replace
        doc = self.inputs[4,1]
        for index in range(256):
            damaged = bytearray(doc.sidecar)
            damaged[index] ^= 1
            self.inputs[4,1] = replace(doc, sidecar=bytes(damaged))
            self.assertRaises(ValueError,self.call,"encode",self.encode)
        self.inputs[4,1] = replace(doc, sealed_bytes=doc.sealed_bytes-1)
        self.assertRaises(ValueError,self.call,"encode",self.encode)
        self.assertEqual(self.m.catalog(0), [])

    def test_strict(self):
        for raw in ['{"i":1,"i":2}','{"a":NaN}','[Infinity]','[-1e500]']:
            self.assertRaises(ValueError,strict,raw)
        for field in self.encode:
            self.assertRaises(ValueError,self.call,"encode",dict(self.encode,**{field:True}))
        self.assertRaises(ValueError,self.call,"encode",dict(self.encode,path="/"))
        self.view(1)
        for query in [[1]*15, [1]*17, [True]*16, [128]*16, [1.0]*16]:
            self.assertRaises(ValueError,self.call,"mount",dict(self.mount,q=query))

    def test_opt_in(self):
        file=Path(tempfile.mkdtemp())/"plan.json"
        svc=SimpleNamespace(api_key=True,memory_owner=self.m)
        plan=dict(format="MEMORY115",owner=1,epoch=2,revision=3,prefix=262144,max_tokens=131072,
                  bf16=True,private=True,replay=True,fenced=True,f16_downconv=0,swap=0,driver_paging=0)
        with patch.dict(os.environ,HARO_V12_PLAN=str(file),HARO_MEMORY_SWARM="0"):
            self.assertIsNone(attach(svc))
            os.environ["HARO_MEMORY_SWARM"]="1"
            file.write_text(json.dumps(plan),encoding="utf8")
            self.assertIs(attach(svc),self.m)
            for key in plan:
                file.write_text(json.dumps(dict(plan,**{key:None})),encoding="utf8")
                self.assertRaises(ValueError,attach,svc)

if __name__=="__main__":
    unittest.main()
