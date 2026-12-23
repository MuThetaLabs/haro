"""HTTP to BGEN boundary checks with a CPU-only line protocol peer."""

import http.client
import json
import os
import threading
import time
import unittest
from types import SimpleNamespace
from unittest import mock

from serve import server
from serve import test_queue_status_endpoint as harness
from serve.slot_admission import SlotAdmission
from serve.slot_class_router import EXP, PROD, Bounds, Refused

SWITCH = "HARO_ASYMMETRIC_SLOTS"
HEADER = "X-Haro-Slot-Class"
CHAT = "/v1/chat/completions"
ROLES = {"lane0": "operator", "lane1": "worker", "probe": "tester"}


def envelope():
    return Bounds(250, 500, 200, 6000, 0, True, time.monotonic_ns() // 1000 + 60_000_000)


def setup_policy(svc):
    svc.slot_roles = dict(ROLES)
    svc.slot_capacities = (262144, 131072)
    svc.api_key = ["key-" + name for name in ROLES] + ["unassigned"]
    policies = server.api_key_limits_of({"key-" + n: {"name": n} for n in ROLES}, 2)
    svc.key_limits = server.KeyLimits(policies, lambda: 2)


class Configuration(unittest.TestCase):
    def test_unset_or_zero_is_transparent(self):
        for env in ({}, {SWITCH: "0"}):
            with mock.patch.dict(os.environ, env, clear=True):
                svc = SimpleNamespace()
                self.assertIsNone(SlotAdmission.attach(svc, queue_enabled=True))
                self.assertFalse(vars(svc))

    def test_invalid_switch_is_fatal(self):
        for value in ("yes", "", "2", " 1"):
            with mock.patch.dict(os.environ, {SWITCH: value}), self.assertRaises(ValueError):
                SlotAdmission.attach(SimpleNamespace(), queue_enabled=False)

    def test_no_auth_no_capacity_no_grants(self):
        with mock.patch.dict(os.environ, {SWITCH: "1"}):
            for prop, value in (("api_key", []), ("slot_roles", {}), ("slot_roles", {"unknown": "operator"}),
                                ("slot_roles", {"lane0": "admin"}), ("slot_capacities", None)):
                svc = SimpleNamespace(engine=SimpleNamespace())
                setup_policy(svc)
                setattr(svc, prop, value)
                with self.assertRaises(ValueError):
                    SlotAdmission.attach(svc, queue_enabled=False)

    def test_terminal_fence_and_wrong_owner(self):
        with mock.patch.dict(os.environ, {SWITCH: "1"}):
            engine = SimpleNamespace(batch=2, max_context=262144, slot_cv=threading.Condition(),
                                     slot_busy=[False, False], generate_batched=lambda: None)
            svc = SimpleNamespace(engine=engine)
            setup_policy(svc)
            owner = SlotAdmission.attach(svc, queue_enabled=True)
            self.assertIs(owner, SlotAdmission.attach(svc, queue_enabled=True))
            token = SimpleNamespace(_haro_key="key-lane0", _haro_slot_class=PROD)
            owner.claim(token, 4, 131072)
            self.assertEqual(owner.assigned(token, 4, 131072), 0)
            owner.claim(token, 5, 131072)
            with self.assertRaises(Refused):
                owner.assigned(SimpleNamespace(), 4, 131072)
            token._haro_preslot = 1
            with self.assertRaises(Refused):
                owner.assigned(token, 4, 131072)
            engine.slot_busy[0] = True
            owner.finish(token)
            self.assertTrue(owner.snapshot("key-lane0")["slots"][0]["busy"])
            with self.assertRaises(Refused):
                owner.claim(token, 4, 131072)
            engine.slot_busy[0] = False
            self.assertFalse(owner.snapshot("key-lane0")["slots"][0]["busy"])
            with self.assertRaises(Refused):
                owner.assigned(token, 4, 131072)
            engine.batch = 1
            with self.assertRaises(Refused):
                owner.claim(token, 4, 131072)


class RoutedHTTP(harness._BatchedHttpCase):
    def start(self, *, queue=True, bounds=True, enabled=True):
        env = mock.patch.dict(os.environ, {
            SWITCH: "1" if enabled else "0",
            "HARO_QUEUE_STATUS_ENDPOINT": "1" if queue else "0",
        })
        env.start()
        self.addCleanup(env.stop)

        def configured(svc, **kw):
            setup_policy(svc)
            svc.strict_model = True
            # No device telemetry in this CPU protocol test.
            svc.start_telemetry = lambda: None
            return server.serve(svc, **kw)

        peer = harness.FAKE_GATED_BATCH_ENGINE.replace("READY 8192", "READY 262144")
        peer = peer.replace("batch_slots={slots}", "batch_slots={slots} slot_read=1")
        with mock.patch.object(harness, "FAKE_GATED_BATCH_ENGINE", peer), \
                mock.patch.object(harness, "serve", configured):
            self.start_server()
        if bounds and enabled:
            self.assertTrue(self.svc.slot_admission.observe(envelope()))

    def body(self, model="test-haro-queue", limit=131072, text="hello"):
        return {"model": model, "messages": [{"role": "user", "content": text}],
                "reasoning_effort": "none", "max_tokens": limit}

    def post(self, key="key-lane0", slot=PROD, *, model="test-haro-queue", limit=131072,
             text="hello", route=CHAT, extra=None):
        headers = {"X-Request-Id": "forbidden-correlation"}
        if key:
            headers["Authorization"] = "Bearer " + key
        if slot:
            headers[HEADER] = slot
        headers.update(extra or {})
        body = self.body(model, limit, text)
        if route == "/v1/messages":
            body.pop("reasoning_effort")
            body["thinking"] = {"type": "disabled"}
        if route == "/v1/responses":
            body = dict(model=model, max_output_tokens=limit, input=text)
        return harness._http_req(self.port, "POST", route, body, headers=headers)

    def admissions(self):
        if not self.admit_log.exists():
            return []
        return [line.split(":")[:2] for line in self.admit_log.read_text().splitlines()]

    def test_disabled_legacy_route(self):
        self.start(enabled=False)
        self.assertFalse(hasattr(self.svc, "slot_admission"))
        self.assertEqual(self.post(slot="ignored")[0], 200)
        self.assertIn("queued_count", harness._http_req(
            self.port, "GET", "/v1/queue", headers={"x-api-key": "key-probe"})[2])

    def test_queue_is_independently_disabled(self):
        self.start(queue=False)
        for path in ("/v1/queue", "/queue"):
            self.assertEqual(harness._http_req(self.port, "GET", path)[0], 404)

    def test_header_and_unauthorized_inputs_never_reach_engine(self):
        self.start()
        for key, role, model, want in (
            (None, "wrong", "subagent", 401),
            ("unassigned", PROD, "coordinator", 401),
            ("key-lane1", PROD, "coordinator", 403),
            ("key-lane0", EXP, "subagent", 403),
            ("key-lane1", "unsupported", "subagent", 400),
            ("key-probe", PROD, "subagent", 400),
            ("key-probe", EXP, "unknown", 400),
            ("key-lane0", None, "test-haro-queue", 403),
            ("key-probe", PROD + "," + EXP, "coordinator", 400),
        ):
            self.assertEqual(self.post(key, role, model=model)[0], want)
        self.assertEqual(self.post(extra={"x-api-key": "key-lane1"})[0], 401)
        self.assertEqual(self.post(route="/completion")[0], 403)
        self.assertEqual(self.post(route="/slots/0?action=restore")[0], 403)
        self.assertFalse(self.admissions())

    def test_duplicate_raw_header(self):
        self.start()
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        self.addCleanup(c.close)
        data = json.dumps(self.body()).encode()
        c.putrequest("POST", CHAT)
        c.putheader("Authorization", "Bearer key-probe")
        c.putheader(HEADER, PROD)
        c.putheader(HEADER.lower(), PROD)
        c.putheader("Content-Length", str(len(data)))
        c.endheaders(data)
        self.assertEqual(c.getresponse().status, 400)
        self.assertFalse(self.admissions())

    def test_slot_specific_output_and_expanded_prompt(self):
        self.start()
        self.assertEqual(self.post(limit=131071)[0], 413)
        self.assertEqual(self.post("key-lane1", EXP, limit=65535)[0], 413)
        self.assertEqual(self.post("key-lane1", EXP, limit=131072)[0], 413)
        self.assertEqual(self.post("key-lane1", EXP, limit=65536, text="z" * 65535)[0], 413)
        self.assertFalse(self.admissions())

    def test_only_measured_bounds_admit_experiments(self):
        self.start(bounds=False)
        self.assertEqual(self.post("key-lane1", EXP, limit=65536)[0], 503)
        self.assertEqual(self.post()[0], 200)
        self.assertEqual(self.admissions(), [["BGEN", "0"]])

    def test_pinned_bgen_all_protocols_and_aliases(self):
        self.start()
        for route in (CHAT, "/v1/messages", "/v1/responses"):
            status, _, response = self.post("key-lane1", None, route=route, model="subagent", limit=65536)
            self.assertEqual(status, 200, response)
            status, _, response = self.post("key-lane0", None, route=route, model="coordinator")
            self.assertEqual(status, 200, response)
        self.assertEqual(self.admissions(), [["BGEN", "1"], ["BGEN", "0"]] * 3)

    def test_opaque_occupancy_and_no_slot_borrowing(self):
        self.start()
        self.assertEqual(harness._http_req(self.port, "GET", "/v1/queue")[0], 401)
        replies = []
        waiting = threading.Thread(target=lambda: replies.append(
            self.post("key-lane1", EXP, limit=65536, text="HOLD_GATE secret-prompt")))
        waiting.start()
        try:
            self.wait_until(lambda: self.admissions() == [["BGEN", "1"]])
            for path in ("/queue", "/v1/queue?request_id=forbidden-correlation"):
                status, raw, data = harness._http_req(self.port, "GET", path,
                                                      headers={"x-api-key": "key-probe"})
                self.assertEqual(status, 200)
                self.assertEqual(data, {"slots": [{"id": 0, "busy": False}, {"id": 1, "busy": True}]})
                for forbidden in (b"forbidden-correlation", b"secret-prompt", b"key-lane", b"HOLD_GATE"):
                    self.assertNotIn(forbidden, raw)
            self.assertEqual(self.post("key-probe", EXP, limit=65536)[0], 429)
            self.assertEqual(self.post()[0], 200)
            self.assertEqual(self.admissions(), [["BGEN", "1"], ["BGEN", "0"]])
        finally:
            self.release_gate()
            waiting.join(12)
        self.assertFalse(waiting.is_alive())
        self.assertEqual(replies[0][0], 200)
        self.wait_until(lambda: not any(s["busy"] for s in self.svc.slot_admission.snapshot(
            "key-probe")["slots"]))
