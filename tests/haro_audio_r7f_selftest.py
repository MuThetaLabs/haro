# SPDX-License-Identifier: Apache-2.0
"""Run with python -B. No engine import, process creation, device or checkpoint access."""
import ast
import base64
import cmath
import io
import math
from pathlib import Path
import struct
import sys
from types import SimpleNamespace
import unittest
import wave

ROOT = Path(__file__).resolve().parents[1]
SRV = ROOT / "src/common/serve"
sys.path.insert(0, str(SRV))
import haro_r7f_audio as api

SERVER = (SRV / "server.py").read_text("utf-8-sig")
NATIVE = (ROOT / "src/cuda/src/audio/haro_audio_mel.cu").read_text("utf8")
HEADER = (ROOT / "include/haro/audio/audio_ring.hpp").read_text("utf8")
ENGINE = (ROOT / "src/cuda/src/program/generate.cpp").read_text("utf8")


def wav(n, rate=16000, channels=1):
    b = io.BytesIO()
    with wave.open(b, "wb") as w:
        w.setparams((channels, 2, rate, n, "NONE", "NONE"))
        w.writeframes(b"\x00\x02" * n * channels)
    return b.getvalue()


def b64(x):
    return base64.b64encode(x).decode("ascii")


def fft(x):
    if len(x) == 1:
        return x
    a, b = fft(x[::2]), fft(x[1::2])
    v = [s*cmath.exp(-2j*math.pi*k/len(x)) for k, s in enumerate(b)]
    return [p+q for p, q in zip(a, v)] + [p-q for p, q in zip(a, v)]


class Audio(unittest.TestCase):
    def test_fft_and_slaney(self):
        for key, val in [("N_FFT",400), ("FFT_SIZE",512), ("N_FREQ",257), ("HOP",160), ("N_MELS",128)]:
            self.assertIn(f"#define HARO_{key} {val}\n", NATIVE)
        self.assertIn("win=400, fft=512, bins=257, hop=160, mel=128, width=1280", HEADER)
        self.assertIn("tau*i/win", HEADER)
        self.assertIn("z*2/(f[i+2]-f[i])", HEADER)
        hann = [0.5-0.5*math.cos(math.tau*i/400) for i in range(400)]
        self.assertEqual((hann[0], hann[200]), (0, 1))
        self.assertAlmostEqual(sum(hann), 200)
        x = [math.sin(math.tau*i*17/512)*w for i,w in enumerate(hann)] + [0.]*112
        f = fft(x)[:257]
        slow = [sum(y*cmath.exp(-2j*math.pi*k*i/512) for i,y in enumerate(x)) for k in range(257)]
        self.assertLess(max(abs(a-b) for a,b in zip(f, slow)), 1e-9)
        step = math.log(6.4)/27
        points = [(15+math.log(8)/step)*i/129 for i in range(130)]
        hz = [m*(200/3) if m < 15 else 1000*math.exp((m-15)*step) for m in points]
        self.assertAlmostEqual(hz[-1], 8000)
        mel = []
        for lo, mid, hi in zip(hz, hz[1:], hz[2:]):
            fb = [2*max(0, min((k*31.25-lo)/(mid-lo),(hi-k*31.25)/(hi-mid)))/(hi-lo)
                  for k in range(257)]
            nz = [k for k,xk in enumerate(fb) if xk]
            if nz:
                self.assertEqual(nz, list(range(nz[0],nz[-1]+1)))
            dense = sum(v*abs(y)**2 for v,y in zip(fb,f))
            self.assertEqual(dense, sum(fb[k]*abs(f[k])**2 for k in nz))
            mel.append(math.log10(max(dense, 1e-10)))
        norm = [(max(m,max(mel)-8)+4)/4 for m in mel]
        self.assertEqual(len(norm),128)
        self.assertLessEqual(max(norm)-min(norm),2.00000001)

    def test_stride_and_ends(self):
        self.assertIn("ot_load * 2 + kh - 1", NATIVE)
        self.assertIn("1+(samples-win)/hop", HEADER)
        self.assertIn("int down(int t) { return (t+1)/2;", HEADER)
        self.assertEqual(NATIVE.count("haro_mha1_conv1d_gelu_tc_cuda<<<"),2)
        for n,nf,t1,t2 in [(400,1,1,1),(559,1,1,1),(560,2,1,1),(1040,5,3,2),
                            (15999,98,49,25),(16000,98,49,25),(480000,2998,1499,750)]:
            self.assertEqual(1+(n+112-512)//160,nf)
            self.assertEqual(len(range(0,nf,2)),t1)
            self.assertEqual(len(range(0,t1,2)),t2)
            self.assertEqual(api.shape("pcm16",b64(bytes(n*2))),t2)
            self.assertEqual(api.shape("wav",b64(wav(n))),t2)
        for rate in (8000,22050,44100,48000):
            self.assertEqual(api.shape("wav",b64(wav(rate, rate))),25)

    def test_reject_bad_bytes(self):
        for fmt, raw in [("pcm16",bytes(798)),("pcm16",bytes(801)),("pcm16",bytes(960002)),
                         ("wav",wav(400)[:-1]),("wav",wav(400, channels=2)),("wav",wav(900,4000)),
                         ("wav",b"junk"),("mha1",bytes(48)),("mp3",bytes(904))]:
            with self.subTest(fmt=fmt, size=len(raw)), self.assertRaises(ValueError):
                api.shape(fmt,b64(raw))
        for bad in ("", "AAAA\n", "AB==", b64(bytes(802))+" 1", None):
            with self.assertRaises(ValueError):
                api.shape("pcm16",bad)

    def test_multipart_and_routes(self):
        raw = wav(16000)
        parts = [(b"model",b"a"),(b"language",b"en"),(b"response_format",b"json"),(b"file",raw)]
        body = b"".join(b'--xx\r\nContent-Disposition: form-data; name="'+k+b'"\r\n\r\n'+v+b'\r\n'
                        for k,v in parts)+b"--xx--\r\n"
        route, omni = api.ROUTES
        req = api.request(route,"multipart/form-data; boundary=xx",body,"a")
        self.assertEqual(req["max_tokens"],131072)
        self.assertEqual(api.extract(req,route)[1:], (25,"wav",b64(raw)))
        self.assertEqual(api.extract(api.request(route,"audio/wav",raw,"a"),route)[1:],(25,"wav",b64(raw)))
        self.assertEqual(api.extract(api.request(omni,"audio/pcm",bytes(800),"a"),omni)[1],1)
        with self.assertRaises(ValueError):
            api.request(omni,"audio/pcm; rate=48000",bytes(800),"a")
        h=bytearray(48)
        h[:8]=b"MHA1\x01\x01\x04\x01"
        struct.pack_into("<HHHH",h,12,32,0,16,48932)
        struct.pack_into("<I",h,28,48)
        self.assertEqual(api.extract(api.request(omni,"audio/mha1",bytes(h),"a"),omni)[1:3],(8,"mha1"))
        h[8]=1
        with self.assertRaises(ValueError):
            api.shape("mha1",b64(h))
        full={"choices":[{"message":{"content":"Ok"}}]}
        self.assertEqual(api.response(full,route),{"text":"Ok"})
        self.assertIs(api.response(full,None),full)

    def test_wire(self):
        tok=SimpleNamespace(encode=lambda s,parse_special=False: list(map(ord,s)))
        req=api.request(api.ROUTES[0],"audio/wav",wav(16000),"a")
        req["messages"][0]["content"].insert(0,{"type":"image_url","image_url":{"url":"a"}})
        block=api.extract(req)
        self.assertEqual(req["messages"][0]["content"][0]["type"],"image_url")
        seq=tok.encode(block[0])
        cancel=SimpleNamespace(_r7audio=block)
        for bad in ([1,2],seq,seq+seq+[10]):
            with self.assertRaises(ValueError):
                api.splice(tok,bad,cancel)
        self.assertEqual(api.splice(tok,[1,2]+seq+[3],cancel),[1,2]+[0]*25+[3])
        for head in ("GENI 131072 -","BGENI 1 131072 tmp.emb"):
            wire=api.decorate(head,cancel)
            self.assertEqual(wire,head.replace("GENI","GENM")+" 2:25:wav:"+block[3])
        self.assertEqual(SERVER.count("_r7audio.decorate(head, cancel)"),3)
        self.assertIn('line.rfind("BGENM ",0)',ENGINE)
        self.assertIn("int64_t(audio_pos)+audio_count>=n",ENGINE)
        with self.assertRaises(ValueError):
            api.decorate("GEN 8",cancel)

    def test_disabled(self):
        for h in ("GEN 131072","BGEN 0 131072","GENI 1 vision.bin"):
            self.assertEqual(api.decorate(h,None),h)
        self.assertIsNone(api.extract({"messages":[{"role":"user","content":"hello"}]}))
        # Execute the actual service readiness branch, isolated from all device code.
        tree = ast.parse(SERVER)
        method = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=="_openai")
        guard = next(n for n in method.body if isinstance(n,ast.If) and "native_audio_ready" in ast.unparse(n.test))
        body = ast.parse("def check(native_audio):\n    pass\n")
        body.body[0].body=[guard]
        env={"self":SimpleNamespace(_json=lambda status,x:(status,x)),
             "_r7audio":api,"svc":SimpleNamespace(engine=SimpleNamespace(info={}))}
        exec(compile(body,"<readiness>","exec"),env)
        self.assertEqual(env["check"](True),(503,api.ERROR))
        self.assertIsNone(env["check"](False))
        env["svc"].engine.info["native_audio_ready"]=1
        self.assertIsNone(env["check"](True))

    def test_request_isolation(self):
        req=api.request(api.ROUTES[0],"audio/pcm",bytes(802),"a")
        req["messages"][0]["content"]*=2
        req["messages"][0]["content"][2]=dict(req["messages"][0]["content"][0])
        with self.assertRaises(ValueError):
            api.extract(req)
        for name in ("haro_prefix","memory_mounts","haro_mcp"):
            req=api.request(api.ROUTES[0],"audio/pcm",bytes(802),"a")
            req[name]=True
            with self.assertRaises(ValueError):
                api.extract(req)


if __name__=="__main__":
    unittest.main(verbosity=2)
