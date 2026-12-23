"""serve/test_typing_ui_and_attachments.py - CPU-only unit tests for Haro v1.1 Option A:
Live Typing Stream UI + Attachment & Image Pre-Prefill (zero GPU, zero hashing).

Covers:
  1. GET & POST /v1/typing/status default OFF, HARO_TYPING_MODE env resolution, and API-key auth
  2. event="attach" text file immediate pre-prefill (bypass debounce) + 0 rollback on trailing question edits
  3. event="attach" image pre-encode -> exact data_url cache hit on /v1/chat/completions
     (vision.encode called exactly once, image_cache_hits == 1, bounded LRU max 8, reset clears cache, zero hashlib)
  4. Non-blocking engine-busy skip (ok=True, busy=True, prefilled=False, zero stall)
  5. chunk_align (2048-tok) alignment preservation
  6. Web UI userText(m) files-before-text prefix order & dormant probe check under Node
"""
from __future__ import annotations

import contextlib
import http.client
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve import server, typing_branch  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402
from serve.typing_branch import TypingBranchController  # noqa: E402

WEB_DIR = Path(__file__).resolve().parent / "web"
SAMPLE_PNG_DATA_URL = (
    "data:image/png;base64,"
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def _http(port: int, method: str, path: str, body: dict | None = None,
          headers: dict[str, str] | None = None, timeout: float = 15.0) -> tuple[int, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        return resp.status, (json.loads(data.decode("utf-8")) if data else {})
    finally:
        conn.close()


class _RecordingMockEngine(MockEngine):
    """CPU-only MockEngine that records prefill_only calls and normal generations."""

    def __init__(self, tok, script="ok, done."):
        super().__init__(tok, script)
        self.prefill_calls: list[list[int]] = []
        self.reused = 0

    def alive(self) -> bool:
        return True

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        if prefill_only:
            self.prefill_calls.append(list(ids))
            self.last_prompt = list(ids)
            return
        yield from super().generate(ids, max_new, sampling, cancel, embeddings=embeddings, prefill_only=False)


class _FakeVision:
    """CPU-only fake vision sidecar writing tiny real .sve files and counting encode() calls."""

    def __init__(self, tmp_dir: Path, tokens_per_img: int = 8):
        self.dir = tmp_dir
        self.tokens_per_img = tokens_per_img
        self.encode_calls: list[str] = []
        self.lock = threading.Lock()

    def alive(self) -> bool:
        return True

    @contextlib.contextmanager
    def batch(self):
        yield

    def encode(self, source: str, keep=()):
        with self.lock:
            idx = len(self.encode_calls)
            self.encode_calls.append(source)
            p = self.dir / f"fakeimg{idx:04d}00000000.sve"
            p.write_bytes(b"\x00" * 64)
            return (p, self.tokens_per_img)


class TypingUiAndAttachmentsTest(unittest.TestCase):
    def _start_http(self, *, typing_mode: str = "off", poll_ms: int = 200, chunk_align: int = 0,
                    api_key: str | None = None, with_vision: bool = False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        tok = ByteTokenizer()
        eng = _RecordingMockEngine(tok, "ok, done.")
        vis = _FakeVision(Path(tmp.name)) if with_vision else None
        tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
        svc = Service(eng, tok, tpl, model_name="test-typing-model", vision=vis)
        if api_key:
            svc.api_key = api_key
        svc.attach_typing_controller(mode=typing_mode, poll_ms=poll_ms, dll_path=None, chunk_align=chunk_align)
        httpd = serve(svc, port=0)
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        return httpd.server_address[1], svc, eng, vis

    def test_typing_status_get_and_post_default_off_env_and_auth(self):
        # Env fallback check: default OFF, HARO_TYPING_MODE=read enables, explicit CLI overrides env
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertEqual(server._resolve_typing_mode(None), "off")
            self.assertEqual(server._resolve_typing_mode("read"), "read")
        with mock.patch.dict(os.environ, {"HARO_TYPING_MODE": "read"}, clear=True):
            self.assertEqual(server._resolve_typing_mode(None), "read")
            self.assertEqual(server._resolve_typing_mode("off"), "off")
        with mock.patch.dict(os.environ, {"HARO_TYPING_MODE": "0"}, clear=True):
            self.assertEqual(server._resolve_typing_mode(None), "off")

        # HTTP GET & POST /v1/typing/status default OFF + API-key auth enforcement
        port, _, _, _ = self._start_http(typing_mode="off", api_key="typing-secret")
        for method in ("GET", "POST"):
            code_unauth, _ = _http(port, method, "/v1/typing/status", body={} if method == "POST" else None)
            self.assertEqual(code_unauth, 401)
            code_bad, _ = _http(port, method, "/v1/typing/status",
                                body={} if method == "POST" else None,
                                headers={"Authorization": "Bearer wrong"})
            self.assertEqual(code_bad, 401)
            code_ok, data = _http(port, method, "/v1/typing/status",
                                  body={} if method == "POST" else None,
                                  headers={"Authorization": "Bearer typing-secret"})
            self.assertEqual(code_ok, 200, (method, data))
            self.assertFalse(data["enabled"])
            self.assertEqual(data["mode"], "off")
            self.assertFalse(data["private_draft_enabled"])
            self.assertEqual(data["images_preencoded"], 0)
            self.assertEqual(data["image_cache_hits"], 0)

        code_upd_unauth, _ = _http(port, "POST", "/v1/typing/update", body={"event": "attach"})
        self.assertEqual(code_upd_unauth, 401)
        code_upd_ok, upd = _http(port, "POST", "/v1/typing/update",
                                 body={"event": "attach"}, headers={"x-api-key": "typing-secret"})
        self.assertEqual(code_upd_ok, 200)
        self.assertFalse(upd["enabled"])
        self.assertFalse(upd["prefilled"])

    def test_attach_text_file_immediate_prefill_and_zero_rollback_on_trailing_edits(self):
        port, svc, eng, _ = self._start_http(typing_mode="read", poll_ms=200, chunk_align=64)
        file_prefix = "File: report.txt\n```\n" + ("alpha beta gamma delta\n" * 12) + "```"

        # 1. event="attach" with elapsed_ms=0 bypasses 200ms debounce and immediately pre-prefills aligned chunks
        code, r1 = _http(port, "POST", "/v1/typing/update", body={
            "session_id": "chat-1",
            "event": "attach",
            "elapsed_ms": 0,
            "messages": [{"role": "user", "content": file_prefix}],
            "partial": True,
        })
        self.assertEqual(code, 200, r1)
        self.assertTrue(r1["ok"])
        self.assertTrue(r1["prefilled"])
        self.assertEqual(r1["decision"], "Read")
        self.assertEqual(r1["prefilled_tokens"] % 64, 0)
        self.assertGreaterEqual(r1["prefilled_tokens"], 256)
        self.assertEqual(len(eng.prefill_calls), 1)
        self.assertEqual(len(eng.prefill_calls[0]), r1["prefilled_tokens"] + 1)

        # 2. User types a trailing question after the immutable file prefix
        code, r2 = _http(port, "POST", "/v1/typing/update", body={
            "session_id": "chat-1",
            "event": "type",
            "elapsed_ms": 200,
            "messages": [{"role": "user", "content": file_prefix + "\n\nSummarize section 1"}],
            "partial": True,
        })
        self.assertEqual(code, 200, r2)
        self.assertTrue(r2["ok"])

        # 3. User backspaces & rewrites trailing question (event="edit"): ZERO rollback on document prefix!
        code, r3 = _http(port, "POST", "/v1/typing/update", body={
            "session_id": "chat-1",
            "event": "edit",
            "elapsed_ms": 200,
            "messages": [{"role": "user", "content": file_prefix + "\n\nList bugs"}],
            "partial": True,
        })
        self.assertEqual(code, 200, r3)
        self.assertFalse(r3.get("rolled_back", False))
        _, st = _http(port, "GET", "/v1/typing/status")
        sess = st["sessions"]["chat-1"]
        self.assertEqual(sess["rollbacks"], 0)
        self.assertGreaterEqual(sess["prefilled_tokens"], 256)
        self.assertGreaterEqual(sess["reads_launched"], 1)

        # 4. Mid-prefix edit inside the file itself DOES trigger rollback
        mutated_prefix = "File: report.txt\n```\nMUTATED_HEADER\n" + ("alpha beta gamma delta\n" * 12) + "```"
        code, r4 = _http(port, "POST", "/v1/typing/update", body={
            "session_id": "chat-1",
            "event": "edit",
            "elapsed_ms": 200,
            "messages": [{"role": "user", "content": mutated_prefix + "\n\nList bugs"}],
            "partial": True,
        })
        self.assertEqual(code, 200, r4)
        self.assertEqual(r4["decision"], "Cancel")
        self.assertTrue(r4["rolled_back"])
        _, st_after = _http(port, "GET", "/v1/typing/status")
        self.assertEqual(st_after["sessions"]["chat-1"]["rollbacks"], 1)

    def test_attach_image_preencode_cache_hit_on_chat_completions_and_lru_reset(self):
        # Verify zero hashlib in typing_branch.py (strict zero-hashing rule)
        tb_src = Path(typing_branch.__file__).read_text(encoding="utf-8")
        self.assertNotIn("hashlib", tb_src)

        port, svc, eng, vis = self._start_http(typing_mode="read", poll_ms=200, chunk_align=2048, with_vision=True)

        # 1. Attach image -> pre-encodes once into bounded OrderedDict LRU
        code, r1 = _http(port, "POST", "/v1/typing/update", body={
            "session_id": "img-chat",
            "event": "attach",
            "elapsed_ms": 0,
            "messages": [],
            "images": [SAMPLE_PNG_DATA_URL],
            "partial": True,
        })
        self.assertEqual(code, 200, r1)
        self.assertTrue(r1["ok"])
        self.assertEqual(r1["images_ready"], 1)
        self.assertEqual(r1["images_preencoded_now"], 1)
        self.assertEqual(len(vis.encode_calls), 1)

        # Re-attaching same image does NOT re-encode
        code, r1b = _http(port, "POST", "/v1/typing/update", body={
            "session_id": "img-chat",
            "event": "attach",
            "elapsed_ms": 0,
            "messages": [],
            "images": [SAMPLE_PNG_DATA_URL],
            "partial": True,
        })
        self.assertEqual(code, 200, r1b)
        self.assertEqual(r1b["images_ready"], 1)
        self.assertEqual(r1b["images_preencoded_now"], 0)
        self.assertEqual(len(vis.encode_calls), 1)

        # 2. Normal /v1/chat/completions with exact same data_url hits pre-encode cache (0 extra vision.encode!)
        code_chat, chat = _http(port, "POST", "/v1/chat/completions", body={
            "model": "test-typing-model",
            "max_tokens": 32,
            "reasoning_effort": "none",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "What is in this image?"},
                    {"type": "image_url", "image_url": {"url": SAMPLE_PNG_DATA_URL}},
                ],
            }],
        })
        self.assertEqual(code_chat, 200, chat)
        self.assertEqual(chat["choices"][0]["message"]["content"], "ok, done.")
        self.assertEqual(len(vis.encode_calls), 1, "vision.encode must be called exactly once total")

        # Verify status telemetry
        code_st, st = _http(port, "GET", "/v1/typing/status")
        self.assertEqual(code_st, 200, st)
        self.assertEqual(st["images_preencoded"], 1)
        self.assertEqual(st["image_cache_hits"], 1)
        self.assertGreaterEqual(st["vision_preencode_ms_total"], 0.0)
        self.assertEqual(st["chunk_align"], 2048)

        # 3. Verify bounded LRU max 8 entries
        for i in range(10):
            url_i = f"data:image/png;base64,FAKE{i:04d}"
            _http(port, "POST", "/v1/typing/update", body={
                "session_id": "img-chat",
                "event": "attach",
                "images": [url_i],
            })
        _, st_lru = _http(port, "GET", "/v1/typing/status")
        self.assertLessEqual(st_lru["image_cache_entries"], 8)
        self.assertEqual(st_lru["image_cache_max"], 8)

        # 4. event="reset" clears session & image cache
        code_rst, rst = _http(port, "POST", "/v1/typing/update", body={
            "session_id": "img-chat",
            "event": "reset",
        })
        self.assertEqual(code_rst, 200, rst)
        self.assertTrue(rst["reset"])
        _, st_cleared = _http(port, "GET", "/v1/typing/status")
        self.assertEqual(st_cleared["image_cache_entries"], 0)
        self.assertNotIn("img-chat", st_cleared["sessions"])

    def test_nonblocking_engine_busy_skip_zero_stall(self):
        port, svc, eng, vis = self._start_http(typing_mode="read", poll_ms=200, chunk_align=64, with_vision=True)
        # Hold svc.fifo to simulate an active chat request on the GPU
        self.assertTrue(svc.fifo.acquire(blocking=False))
        try:
            t0 = time.perf_counter()
            code, resp = _http(port, "POST", "/v1/typing/update", body={
                "session_id": "busy-chat",
                "event": "attach",
                "elapsed_ms": 0,
                "messages": [{"role": "user", "content": "x" * 400}],
                "images": [SAMPLE_PNG_DATA_URL],
            })
            elapsed_s = time.perf_counter() - t0
        finally:
            svc.fifo.release()

        self.assertEqual(code, 200, resp)
        self.assertTrue(resp["ok"])
        self.assertTrue(resp["busy"])
        self.assertFalse(resp["prefilled"])
        self.assertLess(elapsed_s, 1.0, "busy typing update must return immediately without stalling")
        self.assertEqual(len(eng.prefill_calls), 0)
        self.assertEqual(len(vis.encode_calls), 0)

    def test_chunk_align_2048_alignment_preservation(self):
        calls: list[list[int]] = []

        def fake_prefill(ids):
            calls.append(list(ids))
            return {"ok": True, "reused": 0}

        ctrl = TypingBranchController(mode="read", poll_ms=200, prefill_fn=fake_prefill, chunk_align=2048)

        # Below 1 full chunk (< 2049 tokens): must wait, zero unaligned prefill
        r0 = ctrl.handle_update({"session_id": "a1", "event": "attach", "token_ids": list(range(1500))})
        self.assertTrue(r0["ok"])
        self.assertFalse(r0["prefilled"])
        self.assertTrue(r0["aligned_wait"])
        self.assertEqual(len(calls), 0)

        # 4500 tokens -> exact 2 chunks = 4096 committed (4097 sent)
        r1 = ctrl.handle_update({"session_id": "a1", "event": "attach", "token_ids": list(range(4500))})
        self.assertTrue(r1["prefilled"])
        self.assertEqual(r1["prefilled_tokens"], 4096)
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(calls[0]), 4097)

        # 5000 tokens (still only 2 full chunks) -> aligned_wait, zero extra prefill
        r2 = ctrl.handle_update({"session_id": "a1", "event": "type", "elapsed_ms": 200, "token_ids": list(range(5000))})
        self.assertFalse(r2["prefilled"])
        self.assertTrue(r2["aligned_wait"])
        self.assertEqual(len(calls), 1)

        # 6500 tokens -> exact 3 chunks = 6144 committed (6145 sent)
        r3 = ctrl.handle_update({"session_id": "a1", "event": "type", "elapsed_ms": 200, "token_ids": list(range(6500))})
        self.assertTrue(r3["prefilled"])
        self.assertEqual(r3["prefilled_tokens"], 6144)
        self.assertEqual(len(calls), 2)
        self.assertEqual(len(calls[1]), 6145)

    @unittest.skipUnless(shutil.which("node"), "node is not installed")
    def test_web_ui_usertext_prefix_order_and_controls(self):
        app_src = (WEB_DIR / "app.js").read_text(encoding="utf-8")
        idx_src = (WEB_DIR / "index.html").read_text(encoding="utf-8")
        self.assertIn('id="typing-pill"', idx_src)
        self.assertIn('id="s-typing"', idx_src)
        self.assertIn("v1/typing/status", app_src)
        self.assertIn("v1/typing/update", app_src)

        # Extract exact fileBlock + userText from app.js and verify files come BEFORE typed text
        start = app_src.index("function fileBlock(")
        end = app_src.index("function renderAttachments(", start)
        snippet = app_src[start:end]
        js = (
            snippet
            + "\nconst out = userText({text: 'Explain this file', files: [{name: 'a.py', text: 'print(1)'}, {name: 'b.md', text: 'hi'}]});\n"
            + "const onlyFile = userText({text: '', files: [{name: 'a.py', text: 'x'}]});\n"
            + "const onlyText = userText({text: 'hello', files: []});\n"
            + "console.log(JSON.stringify({out, onlyFile, onlyText}));\n"
        )
        res = subprocess.run(["node", "-e", js], capture_output=True, text=True, timeout=15)
        self.assertEqual(res.returncode, 0, res.stderr)
        got = json.loads(res.stdout)
        self.assertTrue(got["out"].startswith("File: a.py\n"), got["out"])
        self.assertLess(got["out"].index("File: a.py"), got["out"].index("File: b.md"))
        self.assertLess(got["out"].index("File: b.md"), got["out"].index("Explain this file"))
        self.assertTrue(got["out"].endswith("Explain this file"))
        self.assertEqual(got["onlyText"], "hello")
        self.assertTrue(got["onlyFile"].startswith("File: a.py\n"))


if __name__ == "__main__":
    unittest.main()
