"""serve/test_queue_status_endpoint.py - Opt-in GET /v1/queue (HARO_QUEUE_STATUS_ENDPOINT=1)
endpoint tests (100% CPU-only, zero GPU).

Covers:
  1. Default-OFF behavior (404 on /v1/queue and /queue; OpenAI & Anthropic POST unchanged)
  2. Enabled idle 200 payload, /queue alias, fixed_slots vs pingpong_hotswap mode toggle
  3. Full max_concurrency=2 with hotswap_enabled=False and 3 live queued HTTP requests
     (POST /v1/chat/completions + POST /v1/messages, X-Request-Id + auto-generated ID),
     verifying exact admission order in /v1/queue matches actual engine admission order
  4. ?request_id=<id> lookup (found and not-found) preserving total queued_count
  5. Ordering modes: srpf (including starvation aging), short_first, and fifo
  6. API-key auth enforcement (401 missing/wrong vs 200 Bearer and x-api-key)
  7. Zero prompt-text leakage across raw JSON responses and strict key allowlists
  8. Single-slot (batch=0) FIFO fallback
"""
from __future__ import annotations

import collections
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve import server  # noqa: E402
from serve.server import ByteTokenizer, HaroEngine, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

# Lightweight CPU-only fake batch engine speaking the real HaroEngine protocol
# (READY / BGEN / BADM / BT / BDONE / BSTOP / QUIT). Any prompt containing
# "HOLD_GATE" stays decoding in its slot until the gate file appears on disk,
# letting tests inspect live queued HTTP requests deterministically with zero flakiness.
FAKE_GATED_BATCH_ENGINE = r'''import os, queue, sys, threading, time
args = sys.argv[1:]
slots = int(args[args.index("--batch") + 1]) if "--batch" in args else 2
gate_file = args[args.index("--gate-file") + 1] if "--gate-file" in args else ""
admit_log = args[args.index("--admit-log") + 1] if "--admit-log" in args else ""
STEP = 0.015

lines, stop = queue.Queue(), threading.Event()
def reader():
    for raw in sys.stdin:
        raw = raw.strip()
        if raw == "STOP":
            stop.set()
        else:
            lines.put(raw)
    lines.put(None)
threading.Thread(target=reader, daemon=True).start()

print(f"INFO engine=0.2.0 batch_slots={slots}", flush=True)
print("READY 8192 stop", flush=True)

active = {}   # slot -> [remaining_tokens, produced, hold_on_gate]
REPLY = list(b"ok, done.") + [257]

def log_admit(tag):
    if admit_log:
        with open(admit_log, "a", encoding="utf-8") as fh:
            fh.write(f"{tag}\n")
            fh.flush()

def step_window():
    released = (not gate_file) or os.path.exists(gate_file)
    for b in sorted(list(active)):
        rem, produced, hold = active[b]
        if hold and not released and produced >= 2:
            continue
        t = rem.pop(0) if rem else 257
        produced += 1
        print(f"BT {b} {t}", flush=True)
        if t == 257:
            print(f"BDONE {b} {produced} stop 1.0", flush=True)
            del active[b]
        else:
            active[b] = [rem, produced, hold]

while True:
    try:
        line = lines.get(timeout=STEP if active else None)
    except queue.Empty:
        line = ""
    if line is None or line == "QUIT":
        break
    if line.startswith("BHOLD "):
        continue
    if line.startswith("BSTOP "):
        b = int(line.split()[1])
        if b in active:
            _, produced, _ = active.pop(b)
            print(f"BDONE {b} {produced} cancel 1.0", flush=True)
        continue
    if line.startswith("GEN "):
        f = line.split()
        ids = [int(x) for x in f[-1].split(",") if x]
        raw_bytes = bytes(x & 255 for x in ids)
        hold = b"HOLD_GATE" in raw_bytes
        log_admit(f"GEN:{len(ids)}")
        print(f"PP {len(ids)} {len(ids)}", flush=True)
        out = 0
        for t in REPLY:
            if stop.is_set():
                break
            print(f"T {t}", flush=True)
            out += 1
            if hold and out >= 2:
                while not stop.is_set() and gate_file and not os.path.exists(gate_file):
                    time.sleep(0.01)
                if stop.is_set():
                    break
            time.sleep(0.005)
        fin = "stop" if out and REPLY[out - 1] == 257 else ("cancel" if stop.is_set() else "length")
        stop.clear()
        print(f"DONE {out} {len(ids)} 1.0 1.0 {fin} 0 0 0", flush=True)
        continue
    if line.startswith("BGEN "):
        f = line.split()
        slot = int(f[1])
        ids = [int(x) for x in f[-1].split(",") if x]
        raw_bytes = bytes(x & 255 for x in ids)
        hold = b"HOLD_GATE" in raw_bytes
        tag_marker = ""
        for part in raw_bytes.decode("latin-1", errors="ignore").split():
            if part.startswith("TAG="):
                tag_marker = part[4:]
                break
        log_admit(f"BGEN:{slot}:{len(ids)}:{tag_marker}")
        print(f"PP {len(ids)} {len(ids)}", flush=True)
        t0 = REPLY[0]
        print(f"T {t0}", flush=True)
        print(f"DONE 1 {len(ids)} 1.0 1.0 length 0 0 0", flush=True)
        print(f"BADM {slot} 1", flush=True)
        active[slot] = [list(REPLY[1:]), 1, hold]
        continue
    if active:
        step_window()
'''


def _http_req(port: int, method: str, path: str, body: dict | None = None,
              headers: dict[str, str] | None = None, timeout: float = 30.0) -> tuple[int, bytes, dict]:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        req_headers = dict(headers or {})
        payload = None
        if body is not None:
            payload = json.dumps(body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=payload, headers=req_headers)
        resp = conn.getresponse()
        raw = resp.read()
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
        except ValueError:
            parsed = {}
        return resp.status, raw, parsed
    finally:
        conn.close()


class _BatchedHttpCase(unittest.TestCase):
    """Spins up a real HaroEngine(batch=2) + Service + HTTP server backed by FAKE_GATED_BATCH_ENGINE."""

    def start_server(self, batch: int = 2, api_key: str | None = None):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        tdir = Path(self.tmp.name)
        script = tdir / "fake_engine.py"
        script.write_text(FAKE_GATED_BATCH_ENGINE, encoding="utf-8")
        self.gate_file = tdir / "release.gate"
        self.admit_log = tdir / "admit.log"
        real_popen = server.subprocess.Popen
        extra = [
            "--batch", str(batch),
            "--gate-file", str(self.gate_file),
            "--admit-log", str(self.admit_log),
        ]
        with mock.patch.object(
            server.subprocess, "Popen",
            lambda cmd, **kw: real_popen([sys.executable, str(script), *cmd[1:]], **kw),
        ):
            self.engine = HaroEngine("haro", extra)
        self.addCleanup(self.engine.unload)
        tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
        self.svc = Service(
            self.engine,
            ByteTokenizer(),
            tpl,
            model_name="test-haro-queue",
        )
        if api_key:
            self.svc.api_key = api_key
        self.svc.requested_slots = batch
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)

    def release_gate(self):
        self.gate_file.write_text("go\n", encoding="utf-8")

    def wait_until(self, predicate, timeout_s: float = 10.0, msg: str = "condition timed out"):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.02)
        self.assertTrue(predicate(), msg)


class QueueStatusDefaultOffTest(_BatchedHttpCase):
    def test_default_off_returns_404_and_preserves_openai_and_anthropic(self):
        self.start_server(batch=2)
        self.release_gate()
        for val in (None, "", "0", "false", "off"):
            env = {k: v for k, v in os.environ.items() if k != "HARO_QUEUE_STATUS_ENDPOINT"}
            if val is not None:
                env["HARO_QUEUE_STATUS_ENDPOINT"] = val
            with mock.patch.dict(os.environ, env, clear=True):
                for route in ("/v1/queue", "/queue", "/v1/queue?request_id=abc"):
                    code, _, data = _http_req(self.port, "GET", route)
                    self.assertEqual(code, 404, (val, route, data))
                    self.assertEqual(data, {"error": {"message": "not found"}})

        # OpenAI /v1/chat/completions and Anthropic /v1/messages remain 100% compatible
        with mock.patch.dict(os.environ, {"HARO_QUEUE_STATUS_ENDPOINT": "0"}):
            code_oai, _, oai = _http_req(
                self.port, "POST", "/v1/chat/completions",
                body={"model": "test-haro-queue", "messages": [{"role": "user", "content": "hello openai"}],
                      "max_tokens": 32, "reasoning_effort": "none"},
                headers={"X-Request-Id": "oai-off-1"},
            )
            self.assertEqual(code_oai, 200, oai)
            self.assertEqual(oai["choices"][0]["message"]["content"], "ok, done.")

            code_ant, _, ant = _http_req(
                self.port, "POST", "/v1/messages",
                body={"model": "test-haro-queue", "max_tokens": 32,
                      "thinking": {"type": "disabled"},
                      "messages": [{"role": "user", "content": "hello anthropic"}]},
                headers={"X-Request-Id": "ant-off-1", "anthropic-version": "2023-06-01"},
            )
            self.assertEqual(code_ant, 200, ant)
            self.assertEqual(ant["type"], "message")
            self.assertEqual(ant["content"][0]["text"], "ok, done.")


class QueueStatusEnabledIdleAndModeTest(_BatchedHttpCase):
    def test_enabled_idle_fixed_slots_and_queue_alias_and_hotswap_toggle(self):
        self.start_server(batch=2)
        with (
            mock.patch.dict(os.environ, {"HARO_QUEUE_STATUS_ENDPOINT": "1", "HARO_VV_PINGPONG": "0"}),
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", True),
        ):
            for route in ("/v1/queue", "/queue"):
                code, _, data = _http_req(self.port, "GET", route)
                self.assertEqual(code, 200, (route, data))
                self.assertTrue(data["enabled"])
                self.assertEqual(data["mode"], "fixed_slots")
                self.assertFalse(data["hotswap_enabled"])
                self.assertEqual(data["max_concurrency"], 2)
                self.assertEqual(data["active_slots"], 0)
                self.assertEqual(data["free_slots"], 2)
                self.assertEqual(data["queued_count"], 0)
                self.assertEqual(data["ordering"], "srpf")
                self.assertEqual(data["queue"], [])
                self.assertEqual(data["slots"], [
                    {"id": 0, "state": "idle", "prompt_tokens": 0, "elapsed_s": 0.0},
                    {"id": 1, "state": "idle", "prompt_tokens": 0, "elapsed_s": 0.0},
                ])

        with mock.patch.dict(os.environ, {"HARO_QUEUE_STATUS_ENDPOINT": "1", "HARO_VV_PINGPONG": "1"}):
            code, _, data = _http_req(self.port, "GET", "/v1/queue")
            self.assertEqual(code, 200, data)
            self.assertEqual(data["mode"], "pingpong_hotswap")
            self.assertTrue(data["hotswap_enabled"])


class QueueStatusAuthTest(_BatchedHttpCase):
    def test_api_key_auth_enforced_when_enabled_and_404_when_disabled(self):
        self.start_server(batch=2, api_key="secret-queue-key")

        # When disabled, still returns 404 (not leaking endpoint existence)
        with mock.patch.dict(os.environ, {"HARO_QUEUE_STATUS_ENDPOINT": "0"}):
            code, _, _ = _http_req(self.port, "GET", "/v1/queue")
            self.assertEqual(code, 404)

        with mock.patch.dict(os.environ, {"HARO_QUEUE_STATUS_ENDPOINT": "1", "HARO_VV_PINGPONG": "0"}):
            for route in ("/v1/queue", "/queue"):
                # Missing key -> 401
                code, _, data = _http_req(self.port, "GET", route)
                self.assertEqual(code, 401, (route, data))
                # Wrong key -> 401
                code, _, data = _http_req(self.port, "GET", route,
                                          headers={"Authorization": "Bearer wrong-key"})
                self.assertEqual(code, 401, (route, data))
                # Bearer key -> 200
                code, _, data = _http_req(self.port, "GET", route,
                                          headers={"Authorization": "Bearer secret-queue-key"})
                self.assertEqual(code, 200, (route, data))
                self.assertTrue(data["enabled"])
                # x-api-key -> 200
                code, _, data = _http_req(self.port, "GET", route,
                                          headers={"x-api-key": "secret-queue-key"})
                self.assertEqual(code, 200, (route, data))
                self.assertTrue(data["enabled"])


class QueueStatusFullSlotsLiveHttpTest(_BatchedHttpCase):
    def test_full_slots_three_queued_srpf_order_lookup_privacy_and_completion(self):
        self.start_server(batch=2)
        secret_a = "SENSITIVE_ALPHA_PROMPT_9f2a1b"
        secret_b = "SENSITIVE_BETA_ANTHROPIC_7c4e8d"
        secret_c = "SENSITIVE_GAMMA_SHORT_3a9d0f"
        results: dict[str, tuple[int, dict]] = {}
        errors: list[tuple[str, Exception]] = []
        threads: list[threading.Thread] = []

        def launch_post(name: str, route: str, content: str, req_id: str | None = None):
            def run():
                try:
                    hdrs = {"X-Request-Id": req_id} if req_id is not None else {}
                    if route == "/v1/messages":
                        hdrs["anthropic-version"] = "2023-06-01"
                    body = {"model": "test-haro-queue", "max_tokens": 32,
                            "messages": [{"role": "user", "content": content}]}
                    if route == "/v1/chat/completions":
                        body["reasoning_effort"] = "none"
                    elif route == "/v1/messages":
                        body["thinking"] = {"type": "disabled"}
                    code, _, parsed = _http_req(self.port, "POST", route, body=body, headers=hdrs, timeout=30.0)
                    results[name] = (code, parsed)
                except Exception as exc:  # noqa: BLE001
                    errors.append((name, exc))
            t = threading.Thread(target=run, daemon=True)
            t.start()
            threads.append(t)

        with (
            mock.patch.dict(os.environ, {"HARO_QUEUE_STATUS_ENDPOINT": "1", "HARO_VV_PINGPONG": "0"}),
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", True),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_MAX_WAIT_S", 60.0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_AGING_TOK_S", 5.0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_COALESCE_MS", 0.0),
            mock.patch.object(server, "HARO_BATCH_DRAIN", True),
        ):
            self.engine.haro_drain = True
            # 1. Occupy both slots (batch=2) with gated requests
            launch_post("active0", "/v1/chat/completions", "HOLD_GATE TAG=active0 " + ("x" * 60), "req-active-0")
            launch_post("active1", "/v1/chat/completions", "HOLD_GATE TAG=active1 " + ("y" * 60), "req-active-1")
            self.wait_until(
                lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("active_slots") == 2,
                timeout_s=10.0,
                msg="expected both batch slots to become active",
            )

            # 2. Enqueue 3 waiting requests (long OpenAI, medium Anthropic, short OpenAI with auto-ID)
            launch_post("long", "/v1/chat/completions",
                        f"TAG=long {secret_a} " + ("longword " * 140), "req-long-1")
            self.wait_until(
                lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("queued_count") == 1,
                timeout_s=5.0,
                msg="expected 1st waiter queued",
            )
            time.sleep(0.03)

            launch_post("med", "/v1/messages",
                        f"TAG=med {secret_b} " + ("medword " * 45), "req-med-2")
            self.wait_until(
                lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("queued_count") == 2,
                timeout_s=5.0,
                msg="expected 2nd waiter queued",
            )
            time.sleep(0.03)

            launch_post("short_auto", "/v1/chat/completions",
                        f"TAG=short {secret_c} hi", None)
            self.wait_until(
                lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("queued_count") == 3,
                timeout_s=5.0,
                msg="expected 3rd waiter queued",
            )

            # 3. Inspect full GET /v1/queue response
            code, raw_bytes, snap = _http_req(self.port, "GET", "/v1/queue")
            self.assertEqual(code, 200, snap)
            self.assertTrue(snap["enabled"])
            self.assertEqual(snap["mode"], "fixed_slots")
            self.assertFalse(snap["hotswap_enabled"])
            self.assertEqual(snap["max_concurrency"], 2)
            self.assertEqual(snap["active_slots"], 2)
            self.assertEqual(snap["free_slots"], 0)
            self.assertEqual(snap["queued_count"], 3)
            self.assertEqual(snap["ordering"], "srpf")

            # Strict slot schema
            self.assertEqual(len(snap["slots"]), 2)
            for idx, sl in enumerate(snap["slots"]):
                self.assertEqual(set(sl.keys()), {"id", "state", "prompt_tokens", "elapsed_s"})
                self.assertEqual(sl["id"], idx)
                self.assertIn(sl["state"], ("reading", "decoding", "busy"))
                self.assertGreater(sl["prompt_tokens"], 0)
                self.assertGreaterEqual(sl["elapsed_s"], 0.0)

            # Strict queue schema and SRPF ordering: short_auto (pos 1) -> req-med-2 (pos 2) -> req-long-1 (pos 3)
            q = snap["queue"]
            self.assertEqual(len(q), 3)
            self.assertEqual([item["position"] for item in q], [1, 2, 3])
            for item in q:
                self.assertEqual(set(item.keys()), {"position", "request_id", "prompt_tokens", "wait_s"})
                self.assertIsInstance(item["request_id"], str)
                self.assertTrue(len(item["request_id"]) >= 4)
                self.assertGreater(item["prompt_tokens"], 0)
                self.assertGreaterEqual(item["wait_s"], 0.0)

            auto_rid = q[0]["request_id"]
            self.assertNotIn(auto_rid, ("req-long-1", "req-med-2", "req-active-0", "req-active-1"))
            self.assertEqual(q[1]["request_id"], "req-med-2")
            self.assertEqual(q[2]["request_id"], "req-long-1")
            self.assertLess(q[0]["prompt_tokens"], q[1]["prompt_tokens"])
            self.assertLess(q[1]["prompt_tokens"], q[2]["prompt_tokens"])

            # Zero prompt-text leakage across raw JSON response bytes
            raw_text = raw_bytes.decode("utf-8")
            for sentinel in (secret_a, secret_b, secret_c, "HOLD_GATE", "longword", "medword"):
                self.assertNotIn(sentinel, raw_text)

            # 4. ?request_id= lookup: found (custom & auto-generated) and not-found
            code_f, raw_f, found = _http_req(self.port, "GET", "/v1/queue?request_id=req-med-2")
            self.assertEqual(code_f, 200, found)
            self.assertTrue(found["found"])
            self.assertEqual(found["request_id"], "req-med-2")
            self.assertEqual(found["position"], 2)
            self.assertEqual(found["queued_count"], 3)
            self.assertEqual(found["entry"]["request_id"], "req-med-2")
            self.assertEqual(found["entry"]["position"], 2)
            self.assertEqual(found["queue"], [found["entry"]])
            self.assertNotIn(secret_b, raw_f.decode("utf-8"))

            code_a, _, found_auto = _http_req(self.port, "GET", f"/v1/queue?request_id={auto_rid}")
            self.assertEqual(code_a, 200, found_auto)
            self.assertTrue(found_auto["found"])
            self.assertEqual(found_auto["position"], 1)
            self.assertEqual(found_auto["queued_count"], 3)

            code_m, _, missing = _http_req(self.port, "GET", "/v1/queue?request_id=nonexistent-id")
            self.assertEqual(code_m, 200, missing)
            self.assertFalse(missing["found"])
            self.assertEqual(missing["request_id"], "nonexistent-id")
            self.assertIsNone(missing["position"])
            self.assertIsNone(missing["entry"])
            self.assertEqual(missing["queue"], [])
            self.assertEqual(missing["queued_count"], 3)

            # 5. Release slots: all 5 HTTP requests complete with valid OpenAI / Anthropic payloads
            self.release_gate()
            for t in threads:
                t.join(timeout=20.0)
                self.assertFalse(t.is_alive(), "HTTP request thread did not finish after slot release")

            self.assertEqual(errors, [])
            self.assertEqual(len(results), 5)
            for name in ("active0", "active1", "long", "short_auto"):
                st_code, payload = results[name]
                self.assertEqual(st_code, 200, (name, payload))
                self.assertEqual(payload["choices"][0]["message"]["content"], "ok, done.")
            st_ant, payload_ant = results["med"]
            self.assertEqual(st_ant, 200, payload_ant)
            self.assertEqual(payload_ant["type"], "message")
            self.assertEqual(payload_ant["content"][0]["text"], "ok, done.")

            # Verify engine admitted queued requests in exact /v1/queue SRPF order: short -> med -> long
            admit_lines = self.admit_log.read_text(encoding="utf-8").splitlines()
            queued_tags = [line.rsplit(":", 1)[-1] for line in admit_lines if not line.endswith(("active0", "active1"))]
            self.assertEqual(queued_tags, ["short", "med", "long"], admit_lines)

            # Verify queue drains cleanly back to idle
            self.wait_until(
                lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("active_slots") == 0,
                timeout_s=5.0,
            )
            _, _, after = _http_req(self.port, "GET", "/v1/queue")
            self.assertEqual(after["active_slots"], 0)
            self.assertEqual(after["free_slots"], 2)
            self.assertEqual(after["queued_count"], 0)
            self.assertEqual(after["queue"], [])

    def test_live_http_fifo_mode_matches_reported_and_actual_admission_order(self):
        self.start_server(batch=2)
        results: dict[str, tuple[int, dict]] = {}
        errors: list[tuple[str, Exception]] = []
        threads: list[threading.Thread] = []

        def launch(name: str, content: str, req_id: str):
            def run():
                try:
                    body = {"model": "test-haro-queue", "max_tokens": 32, "reasoning_effort": "none",
                            "messages": [{"role": "user", "content": content}]}
                    code, _, parsed = _http_req(self.port, "POST", "/v1/chat/completions",
                                                body=body, headers={"X-Request-Id": req_id}, timeout=30.0)
                    results[name] = (code, parsed)
                except Exception as exc:  # noqa: BLE001
                    errors.append((name, exc))
            t = threading.Thread(target=run, daemon=True)
            t.start()
            threads.append(t)

        with (
            mock.patch.dict(os.environ, {"HARO_QUEUE_STATUS_ENDPOINT": "1", "HARO_VV_PINGPONG": "0"}),
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", False),
            mock.patch.object(server, "HARO_BATCH_DRAIN", True),
        ):
            self.engine.haro_drain = True
            launch("a0", "HOLD_GATE TAG=a0 " + ("a" * 50), "fifo-a0")
            launch("a1", "HOLD_GATE TAG=a1 " + ("b" * 50), "fifo-a1")
            self.wait_until(lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("active_slots") == 2)

            launch("first_long", "TAG=first_long " + ("word " * 120), "fifo-1")
            self.wait_until(lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("queued_count") == 1)
            time.sleep(0.03)
            launch("second_short", "TAG=second_short hi", "fifo-2")
            self.wait_until(lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("queued_count") == 2)
            time.sleep(0.03)
            launch("third_med", "TAG=third_med " + ("mid " * 40), "fifo-3")
            self.wait_until(lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("queued_count") == 3)

            _, _, snap = _http_req(self.port, "GET", "/v1/queue")
            self.assertEqual(snap["ordering"], "fifo")
            self.assertEqual([x["request_id"] for x in snap["queue"]], ["fifo-1", "fifo-2", "fifo-3"])
            self.assertEqual([x["position"] for x in snap["queue"]], [1, 2, 3])

            self.release_gate()
            for t in threads:
                t.join(timeout=20.0)
                self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(all(code == 200 for code, _ in results.values()))

            admit_lines = self.admit_log.read_text(encoding="utf-8").splitlines()
            queued_tags = [line.rsplit(":", 1)[-1] for line in admit_lines if not line.endswith(("a0", "a1"))]
            self.assertEqual(queued_tags, ["first_long", "second_short", "third_med"], admit_lines)

    def test_live_http_short_first_mode_matches_reported_and_actual_admission_order(self):
        self.start_server(batch=2)
        results: dict[str, tuple[int, dict]] = {}
        errors: list[tuple[str, Exception]] = []
        threads: list[threading.Thread] = []

        def launch(name: str, content: str, req_id: str):
            def run():
                try:
                    body = {"model": "test-haro-queue", "max_tokens": 32, "reasoning_effort": "none",
                            "messages": [{"role": "user", "content": content}]}
                    code, _, parsed = _http_req(self.port, "POST", "/v1/chat/completions",
                                                body=body, headers={"X-Request-Id": req_id}, timeout=30.0)
                    results[name] = (code, parsed)
                except Exception as exc:  # noqa: BLE001
                    errors.append((name, exc))
            t = threading.Thread(target=run, daemon=True)
            t.start()
            threads.append(t)

        with (
            mock.patch.dict(os.environ, {"HARO_QUEUE_STATUS_ENDPOINT": "1", "HARO_VV_PINGPONG": "0"}),
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 200),
            mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0),
            mock.patch.object(server, "HARO_BATCH_DRAIN", True),
        ):
            self.engine.haro_drain = True
            launch("a0", "HOLD_GATE TAG=a0 " + ("a" * 50), "sf-a0")
            launch("a1", "HOLD_GATE TAG=a1 " + ("b" * 50), "sf-a1")
            self.wait_until(lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("active_slots") == 2)

            # Long1 (>200 tok), Long2 (>200 tok, shorter than Long1), Short (<=200 tok)
            # short_first puts Short first, then Long1 before Long2 (FIFO among long bucket)
            launch("long1", "TAG=long1 " + ("alpha " * 120), "sf-long1")
            self.wait_until(lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("queued_count") == 1)
            time.sleep(0.03)
            launch("long2", "TAG=long2 " + ("beta " * 60), "sf-long2")
            self.wait_until(lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("queued_count") == 2)
            time.sleep(0.03)
            launch("short", "TAG=short ok", "sf-short")
            self.wait_until(lambda: _http_req(self.port, "GET", "/v1/queue")[2].get("queued_count") == 3)

            _, _, snap = _http_req(self.port, "GET", "/v1/queue")
            self.assertEqual(snap["ordering"], "short_first")
            self.assertEqual([x["request_id"] for x in snap["queue"]], ["sf-short", "sf-long1", "sf-long2"])
            self.assertEqual([x["position"] for x in snap["queue"]], [1, 2, 3])

            self.release_gate()
            for t in threads:
                t.join(timeout=20.0)
                self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            self.assertTrue(all(code == 200 for code, _ in results.values()))

            admit_lines = self.admit_log.read_text(encoding="utf-8").splitlines()
            queued_tags = [line.rsplit(":", 1)[-1] for line in admit_lines if not line.endswith(("a0", "a1"))]
            self.assertEqual(queued_tags, ["short", "long1", "long2"], admit_lines)


class QueueStatusOrderingModesUnitTest(unittest.TestCase):
    """Deterministic unit verification of srpf, short_first, fifo, aging cap, and batch=0 fallback."""

    def _make_batched_service(self, n: int = 2) -> tuple[HaroEngine, Service]:
        e = HaroEngine("missing-executable", [], lazy=True)
        e.batch = n
        e.slot_busy = [True] * n
        e.slot_live = [
            {"slot": b, "request_id": f"active-{b}", "state": "decoding",
             "prompt_tokens": 100 + b, "started": time.time() - (2.0 + b)}
            for b in range(n)
        ]
        e.slot_claims, e.slot_releasing, e._orphan_seen = set(range(n)), set(), {}
        e.slot_cv = threading.Condition()
        e.waiting, e.admitting, e.wait_lens, e.slot_waiters, e.ctl_epoch = 0, 3, [], [], 0
        e.arrivals = collections.deque(maxlen=64)
        e.ctl = threading.Lock()
        e.gen = 1
        e.alive = lambda: True
        tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
        svc = Service(e, ByteTokenizer(), tpl, model_name="unit-model")
        svc.requested_slots = n
        return e, svc

    def test_ordering_modes_srpf_short_first_fifo_and_aging(self):
        e, svc = self._make_batched_service(2)
        now = time.monotonic()
        c1, c2, c3 = threading.Event(), threading.Event(), threading.Event()
        # Arrived in order: r_long (8000 tok), r_med (1200 tok), r_short (200 tok)
        e.slot_waiters = [
            [8000, now - 1.5, True, None, c1, "r-long"],
            [1200, now - 1.0, True, None, c2, "r-med"],
            [200, now - 0.5, True, None, c3, "r-short"],
        ]

        # 1. SRPF (default): r-short -> r-med -> r-long
        with (
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", True),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_MAX_WAIT_S", 12.0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_AGING_TOK_S", 50.0),
        ):
            snap = svc.queue_status()
            self.assertEqual(snap["ordering"], "srpf")
            self.assertEqual([x["request_id"] for x in snap["queue"]], ["r-short", "r-med", "r-long"])
            self.assertEqual([x["position"] for x in snap["queue"]], [1, 2, 3])

        # 2. SRPF starvation aging cap: r-long waited 1.5s >= max_wait=1.2s -> promoted to pos 1
        with (
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", True),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_MAX_WAIT_S", 1.2),
            mock.patch.object(server, "HARO_PYSERVE_SRPF_AGING_TOK_S", 50.0),
        ):
            snap = svc.queue_status()
            self.assertEqual(snap["ordering"], "srpf")
            self.assertEqual([x["request_id"] for x in snap["queue"]], ["r-long", "r-short", "r-med"])

        # 3. Legacy short_first (threshold=500): r-short first, then long ones in FIFO arrival order (r-long, r-med)
        with (
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 500),
            mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0),
        ):
            snap = svc.queue_status()
            self.assertEqual(snap["ordering"], "short_first")
            self.assertEqual([x["request_id"] for x in snap["queue"]], ["r-short", "r-long", "r-med"])

        # 4. FIFO (both SRPF and short_first off): strict arrival order r-long -> r-med -> r-short
        with (
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", False),
        ):
            snap = svc.queue_status()
            self.assertEqual(snap["ordering"], "fifo")
            self.assertEqual([x["request_id"] for x in snap["queue"]], ["r-long", "r-med", "r-short"])

        # 5. Cancelled waiters are omitted and duplicate entries across wait_lens + slot_waiters are deduped
        e.wait_lens = [[1200, now - 1.0, True, "SECRET_NEVER_SHOWN", c2, "r-med"]]
        c3.set()
        with (
            mock.patch.object(server, "ADMIT_SHORT_FIRST", 0),
            mock.patch.object(server, "HARO_PYSERVE_SRPF", False),
        ):
            snap = svc.queue_status()
            self.assertEqual(snap["queued_count"], 2)
            self.assertEqual([x["request_id"] for x in snap["queue"]], ["r-long", "r-med"])
            self.assertNotIn("SECRET_NEVER_SHOWN", json.dumps(snap))

    def test_single_slot_batch_zero_fifo_fallback(self):
        tok = ByteTokenizer()
        tpl = ChatTemplate(Path(__file__).parent / "chat_template.jinja")
        svc = Service(MockEngine(tok, "ok, done."), tok, tpl, model_name="mock-fifo")
        now = time.time()
        with svc.status_lock:
            svc.status.update(busy=True, prompt_tokens=256, started=now - 3.0, first_token=now - 1.0)
            svc.terminal_requests["req-active"] = {
                "id": "req-active", "state": "admitted", "queued_at": now - 4.0,
                "admitted_at": now - 3.0, "prompt_tokens": 256,
            }
            svc.terminal_requests["req-q2"] = {
                "id": "req-q2", "state": "queued", "queued_at": now - 0.5,
                "admitted_at": None, "prompt_tokens": 64,
            }
            svc.terminal_requests["req-q1"] = {
                "id": "req-q1", "state": "queued", "queued_at": now - 1.5,
                "admitted_at": None, "prompt_tokens": 512,
            }
        snap = svc.queue_status()
        self.assertTrue(snap["enabled"])
        self.assertEqual(snap["max_concurrency"], 1)
        self.assertEqual(snap["active_slots"], 1)
        self.assertEqual(snap["free_slots"], 0)
        self.assertEqual(snap["queued_count"], 2)
        self.assertEqual(snap["ordering"], "fifo")
        self.assertEqual(snap["slots"][0]["state"], "decoding")
        self.assertEqual(snap["slots"][0]["prompt_tokens"], 256)
        self.assertEqual([x["request_id"] for x in snap["queue"]], ["req-q1", "req-q2"])
        self.assertEqual([x["position"] for x in snap["queue"]], [1, 2])


if __name__ == "__main__":
    unittest.main()
