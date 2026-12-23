"""In-process HTTP handler dispatch. No sockets, model paths or hardware backends."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/"src/common"))
from serve import server
from serve.memory_swarm import Document, Memory, root_layout


class Routes(unittest.TestCase):
    def setUp(self):
        tok = server.ByteTokenizer()
        self.engine = server.MockEngine(tok, "ok", max_context=262144)
        template = server.ChatTemplate(Path(server.__file__).parent/"chat_template.jinja")
        svc = server.Service(self.engine, tok, template, model_name="fixture")
        svc.api_key = "fixture"
        key = server.matched_key("fixture", svc.api_key)
        self.assertIsNotNone(key)
        registry = tuple(range(1,13))
        doc = Document(1, (71,)*65536, (((0,)*16,(0,)*16),)*1015, registry,
                       *root_layout(1,2,1,65536,registry,0))
        svc.memory_owner = Memory(lambda k:(1,1,2) if k == key else None, lambda:registry,
                                  lambda who,i:doc if i == 1 else None, 1,2,3,262144)
        self.svc = svc
        file = Path(tempfile.mkdtemp())/"plan.json"
        plan = dict(format="MEMORY115", owner=1, epoch=2, revision=3, prefix=262144,
                    max_tokens=131072, bf16=True, private=True, replay=True,
                    fenced=True, f16_downconv=0, swap=0, driver_paging=0)
        file.write_text(json.dumps(plan), encoding="utf8")
        with patch.dict(os.environ, HARO_MEMORY_SWARM="1", HARO_V12_PLAN=str(file)):
            self.handler = server.make_handler(svc)
        self.encode = dict(source=1, version=1, format="hctx.1", layout="q4.fp32.v1",
                           length=65536, logical_pages=1015, extent=1015*368640, index_schema=1)

    def send(self, path, data=None, auth=True):
        h = self.handler.__new__(self.handler)
        h.path = "/v1/"+path
        h.headers = {"Authorization":"Bearer fixture"} if auth else {}
        h.client_address = ("127.0.0.1", 0)
        h._body = lambda:json.dumps(data).encode() if isinstance(data,dict) else data
        h._foreign_page = lambda **kw:False
        h._watch_client = lambda event:None
        response = []
        h._json = lambda code, obj, **kw:response.append((code,obj))
        (h.do_GET if data is None else h.do_POST)()
        self.assertEqual(len(response),1)
        return response[0]

    def test_routes(self):
        self.assertEqual(self.send("memory/catalog",auth=False)[0],401)
        self.assertEqual(self.send("memory/encode",self.encode),(200,dict(id=1,version=1)))
        self.assertEqual(self.send("memory/catalog"),(200,[(1,1,65536)]))
        code, view = self.send("memory/mount",dict(items=[dict(id=1,version=1)],
                                 limit=262144,mode="selected_exact",q=[1]*16))
        self.assertEqual(code,200)
        self.assertEqual(view["offsets"],[[1,64+64*j] for j in range(7)])
        self.assertEqual(self.send("memory/mount",b'{"q":0,"q":1}')[0],400)
        for path,body in [("chat/completions",dict(messages=[dict(role="user",content="Hello")])),
                          ("responses",dict(input="Hello"))]:
            code,obj = self.send(path,dict(body,max_tokens=131072) if path.startswith("chat")
                                 else dict(body,max_output_tokens=131072))
            self.assertEqual(code,200,obj)
            raw = self.engine.last_prompt[:]
            self.assertTrue(raw)
            code,obj = self.send(path,dict(body,memory_mounts=[view["handle"]],max_tokens=131072))
            self.assertEqual(code,200,obj)
            self.assertEqual(self.engine.last_prompt,[71]*448+raw)
            self.assertEqual(self.send(path,dict(body,memory_mounts=[99],max_tokens=131072))[0],400)

    def test_off(self):
        with patch.dict(os.environ, HARO_MEMORY_SWARM="0"):
            self.handler = server.make_handler(self.svc)
        self.assertEqual(self.send("memory/catalog")[0],404)
        self.assertEqual(self.send("memory/encode",self.encode)[0],404)
        self.assertEqual(self.send("responses",dict(input="Hello",memory_mounts=[1]))[0],400)

if __name__ == "__main__":
    unittest.main()
