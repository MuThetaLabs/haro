"""Per-effort thinking budgets for Qwen4 / non-Inkling thinking models (mock engine, CPU-only).

Verifies that `reasoning_effort` (`none`/`off`, `minimal`, `low`, `medium`, `high`, `xhigh`/`max`)
populates `req["haro_effort"]` and applies `DEFAULT_EFFORT_THINKING_BUDGETS` through Haro's existing
graceful close-think mechanism without altering omitted-effort benchmarks, Inkling budgets, or
explicit per-request / server-config overrides.

    CUDA_VISIBLE_DEVICES=-1 python -m unittest serve.test_reasoning_effort_budgets -v
"""
from __future__ import annotations

import json
import os
import sys
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from serve.frontend import ChatTemplate, anthropic_to_messages, openai_to_messages  # noqa: E402
from serve.server import (  # noqa: E402
    DEFAULT_EFFORT_THINKING_BUDGETS,
    IM_END,
    INKLING_BUDGET_BY_EFFORT,
    ByteTokenizer,
    Service,
    _normalize_effort_word,
    parse_effort_thinking_budgets,
    serve,
)

MSG = [{"role": "user", "content": "Solve 21 * 2."}]
TEMPLATE = ROOT / "serve" / "chat_template.jinja"


class QwenThinkingEngine:
    """Mock Qwen-style `<think>...</think>` engine that emits a long thought on pass 1 and answers
    immediately after Haro's graceful `</think>` wrap-up on pass 2."""

    batch = 0
    can_hold = False
    can_hold_batch = False
    max_context = 131072

    def __init__(self, tok: ByteTokenizer, thought: str, answer: str = "Final answer: 42."):
        self.tok = tok
        self.thought = thought
        self.answer = answer
        self.end = tok.encode(IM_END, parse_special=True)
        self.passes: list[dict] = []
        self.last_prompt: list[int] = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        self.last_prompt = list(ids)
        if prefill_only:
            return
        prompt_text = self.tok.decode(self.last_prompt)
        if prompt_text.rstrip().endswith("</think>"):
            out = self.tok.encode(self.answer) + self.end
        else:
            out = self.tok.encode(self.thought + "\n</think>\n\n" + self.answer) + self.end
        row = {"prompt": len(ids), "sent": 0, "finish": "length"}
        self.passes.append(row)
        for t in out:
            if row["sent"] >= max_new:
                break
            if cancel.is_set():
                row["finish"] = "cancel"
                return
            row["sent"] += 1
            if t in self.end:
                row["finish"] = "stop"
                yield t
                return
            yield t


class EffortBudgetParserTests(unittest.TestCase):
    def test_defaults_and_normalization(self):
        self.assertEqual(
            DEFAULT_EFFORT_THINKING_BUDGETS,
            {"none": 0, "minimal": 512, "low": 1536, "medium": 4096, "high": 16384, "xhigh": 0},
        )
        for raw, want in (
            ("none", "none"),
            ("off", "none"),
            ("disabled", "none"),
            ("no_think", "none"),
            ("FALSE", "none"),
            (False, "none"),
            ("minimal", "minimal"),
            (" low ", "low"),
            ("MEDIUM", "medium"),
            ("high", "high"),
            ("xhigh", "xhigh"),
            ("max", "xhigh"),
            ("MAXIMUM", "xhigh"),
            ("", None),
            (None, None),
            (True, None),
            ("unknown", None),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(_normalize_effort_word(raw), want)

    def test_parse_effort_thinking_budgets_env_and_dict(self):
        parsed = parse_effort_thinking_budgets("minimal=256, low=1024, high=8192, max=0")
        self.assertEqual(parsed["minimal"], 256)
        self.assertEqual(parsed["low"], 1024)
        self.assertEqual(parsed["medium"], 4096)
        self.assertEqual(parsed["high"], 8192)
        self.assertEqual(parsed["xhigh"], 0)

        parsed_dict = parse_effort_thinking_budgets({"low": 900, "xhigh": 24000, "medium": 3000.0})
        self.assertEqual(parsed_dict["low"], 900)
        self.assertEqual(parsed_dict["medium"], 3000)
        self.assertEqual(parsed_dict["xhigh"], 24000)

    def test_parse_effort_thinking_budgets_rejects_bad_inputs(self):
        for bad in (
            "low",
            "bogus=500",
            "low=-1",
            "low=abc",
            {"low": True},
            {"low": 12.5},
            {"low": -10},
            {"huge": 100},
            123,
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    parse_effort_thinking_budgets(bad)


class EffortBudgetUnitTests(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = QwenThinkingEngine(self.tok, "step " * 120)
        self.svc = Service(self.engine, self.tok, ChatTemplate(TEMPLATE))
        self.assertFalse(self.svc.inkling)

    def _prepare_openai(self, body: dict):
        req = self.svc.with_shared(dict(body), "openai")
        messages, tools, kw = openai_to_messages(req)
        ids, thinking, max_new = self.svc.prepare(messages, tools, kw, 4096, req=req)
        return req, ids, thinking, max_new

    def test_omitted_reasoning_effort_is_uncapped_zero_regression(self):
        req, _, thinking, _ = self._prepare_openai({"messages": MSG})
        self.assertTrue(thinking)
        self.assertNotIn("haro_effort", req)
        self.assertIsNone(self.svc.reasoning_budget(req))

        # Direct prepare() with empty kwargs and no effort in req
        req2 = {"messages": MSG}
        _, thinking2, _ = self.svc.prepare(MSG, None, {}, 4096, req=req2)
        self.assertTrue(thinking2)
        self.assertNotIn("haro_effort", req2)
        self.assertIsNone(self.svc.reasoning_budget(req2))

    def test_none_and_off_disable_thinking(self):
        for body in (
            {"messages": MSG, "reasoning_effort": "none"},
            {"messages": MSG, "reasoning_effort": "off"},
            {"messages": MSG, "reasoning_effort": False},
            {"messages": MSG, "chat_template_kwargs": {"enable_thinking": False}},
            {"messages": MSG, "reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": False}},
        ):
            with self.subTest(body=body):
                req, ids, thinking, _ = self._prepare_openai(body)
                self.assertFalse(thinking)
                self.assertEqual(req.get("haro_effort"), "none")
                self.assertIsNone(self.svc.reasoning_budget(req))
                self.assertTrue(self.tok.decode(ids).rstrip().endswith("</think>"))

    def test_per_effort_default_budgets_openai_and_kwargs(self):
        expected = [
            ("minimal", 512),
            ("low", 1536),
            ("LOW", 1536),
            ("medium", 4096),
            ("high", 16384),
            ("xhigh", None),
            ("max", None),
        ]
        for level, want in expected:
            with self.subTest(form="reasoning_effort", level=level):
                req, _, thinking, _ = self._prepare_openai({"messages": MSG, "reasoning_effort": level})
                self.assertEqual(self.svc.reasoning_budget(req), want)
                if level.lower() != "minimal":
                    self.assertTrue(thinking)
            with self.subTest(form="reasoning.effort", level=level):
                req, _, _, _ = self._prepare_openai({"messages": MSG, "reasoning": {"effort": level}})
                self.assertEqual(self.svc.reasoning_budget(req), want)
            with self.subTest(form="chat_template_kwargs", level=level):
                req, _, _, _ = self._prepare_openai({"messages": MSG, "chat_template_kwargs": {"reasoning_effort": level}})
                self.assertEqual(self.svc.reasoning_budget(req), want)

    def test_minimal_direct_prepare_budget_512(self):
        req = {"reasoning_effort": "minimal"}
        _, thinking, _ = self.svc.prepare(MSG, None, {}, 4096, req=req)
        self.assertTrue(thinking)
        self.assertEqual(req["haro_effort"], "minimal")
        self.assertEqual(self.svc.reasoning_budget(req), 512)

    def test_anthropic_output_config_and_disabled(self):
        for level, want in (("low", 1536), ("medium", 4096), ("high", 16384), ("max", None)):
            with self.subTest(level=level):
                req = {"messages": MSG, "max_tokens": 4096, "output_config": {"effort": level}}
                messages, tools, kw = anthropic_to_messages(req, self.svc.anthropic_think_unasked)
                _, thinking, _ = self.svc.prepare(messages, tools, kw, 4096, req=req)
                self.assertTrue(thinking)
                self.assertEqual(self.svc.reasoning_budget(req), want)

        req_off = {
            "messages": MSG,
            "max_tokens": 4096,
            "output_config": {"effort": "high"},
            "thinking": {"type": "disabled"},
        }
        messages, tools, kw = anthropic_to_messages(req_off, self.svc.anthropic_think_unasked)
        _, thinking, _ = self.svc.prepare(messages, tools, kw, 4096, req=req_off)
        self.assertFalse(thinking)
        self.assertEqual(req_off["haro_effort"], "none")
        self.assertIsNone(self.svc.reasoning_budget(req_off))

    def test_explicit_request_budget_and_server_config_precedence(self):
        # (1) Per-request explicit budget (all 4 aliases, including 0 = uncapped) beats effort default.
        for key, val, want in (
            ("reasoning_budget_tokens", 0, None),
            ("reasoning_budget_tokens", 700, 700),
            ("thinking_budget", 900, 900),
            ("thinking_budget", 0, None),
            ("thinking_token_budget", 1234, 1234),
            ("thinking_budget_tokens", 2048, 2048),
        ):
            with self.subTest(key=key, val=val):
                req, _, _, _ = self._prepare_openai({"messages": MSG, "reasoning_effort": "low", key: val})
                self.assertEqual(req["haro_effort"], "low")
                self.assertEqual(self.svc.reasoning_budget(req), want)

        # (2) Server config reasoning_budget_configured=True beats effort default (positive AND 0 = uncapped).
        self.svc.reasoning_budget_configured = True
        self.svc.reasoning_budget_tokens = 2500
        req_cfg, _, _, _ = self._prepare_openai({"messages": MSG, "reasoning_effort": "low"})
        self.assertEqual(self.svc.reasoning_budget(req_cfg), 2500)

        self.svc.reasoning_budget_tokens = 0
        req_cfg0, _, _, _ = self._prepare_openai({"messages": MSG, "reasoning_effort": "low"})
        self.assertIsNone(self.svc.reasoning_budget(req_cfg0))

        # Per-request still beats server config.
        req_override, _, _, _ = self._prepare_openai(
            {"messages": MSG, "reasoning_effort": "low", "thinking_budget": 333}
        )
        self.assertEqual(self.svc.reasoning_budget(req_override), 333)

    def test_env_var_override_haro_reasoning_effort_budgets(self):
        with mock.patch.dict(
            os.environ,
            {"HARO_REASONING_EFFORT_BUDGETS": "minimal=256,low=888,medium=2222,high=0,xhigh=9999"},
            clear=False,
        ):
            for level, want in (
                ("minimal", 256),
                ("low", 888),
                ("medium", 2222),
                ("high", None),
                ("xhigh", 9999),
                ("max", 9999),
            ):
                with self.subTest(level=level):
                    req, _, _, _ = self._prepare_openai({"messages": MSG, "reasoning_effort": level})
                    self.assertEqual(self.svc.reasoning_budget(req), want)

    def test_config_effort_default_populates_budget(self):
        self.svc.config_effort = "medium"
        req, _, thinking, _ = self._prepare_openai({"messages": MSG})
        self.assertTrue(thinking)
        self.assertEqual(req["haro_effort"], "medium")
        self.assertEqual(self.svc.reasoning_budget(req), 4096)

    def test_inkling_existing_behavior_unchanged(self):
        eng = QwenThinkingEngine(self.tok, "thought")
        svc_ink = Service(eng, self.tok, ChatTemplate(TEMPLATE))
        svc_ink.inkling = True
        with mock.patch.dict(os.environ, {"HARO_REASONING_EFFORT_BUDGETS": "low=777,medium=888,high=999"}, clear=False):
            self.assertEqual(svc_ink.reasoning_budget({"haro_effort": "low"}), INKLING_BUDGET_BY_EFFORT["low"])
            self.assertEqual(svc_ink.reasoning_budget({"haro_effort": "medium"}), INKLING_BUDGET_BY_EFFORT["medium"])
            self.assertEqual(svc_ink.reasoning_budget({"haro_effort": "high"}), INKLING_BUDGET_BY_EFFORT["high"])
            self.assertEqual(svc_ink.reasoning_budget({"haro_effort": "none"}), INKLING_BUDGET_BY_EFFORT["none"])
            self.assertIsNone(svc_ink.reasoning_budget({"haro_effort": "low", "reasoning_budget_tokens": 0}))
            self.assertEqual(
                svc_ink.reasoning_budget(
                    {"haro_effort": "high", "reasoning_budget_tokens": 31999, "haro_default_thinking_budget": True}
                ),
                INKLING_BUDGET_BY_EFFORT["high"],
            )


class EffortBudgetEndToEndHTTPTests(unittest.TestCase):
    """End-to-end HTTP checks across /v1/chat/completions, /v1/messages, and /v1/responses
    confirming graceful `</think>` wrap-up fires ONLY when a bounded effort budget is active."""

    THOUGHT = "Let me check every detail carefully step by step. " * 25  # ~1250 bytes/tokens

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = QwenThinkingEngine(cls.tok, cls.THOUGHT, answer="Final answer: 42.")
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(TEMPLATE))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.config_effort = None
        self.svc.shared = {}
        self.svc.reasoning_budget_configured = False
        self.svc.reasoning_budget_tokens = 0
        self.svc.effort_thinking_budgets = dict(DEFAULT_EFFORT_THINKING_BUDGETS)
        self.engine.passes.clear()

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            self.assertEqual(resp.status, 200)
            return json.loads(resp.read().decode())

    def test_openai_end_to_end_effort_close_think_and_overrides(self):
        with mock.patch.dict(os.environ, {"HARO_REASONING_EFFORT_BUDGETS": "low=60,medium=180,xhigh=0"}, clear=False):
            # 1) Omitted reasoning_effort -> uncapped, single pass (zero regression).
            self.engine.passes.clear()
            out_omitted = self._post("/v1/chat/completions", {"messages": MSG, "max_tokens": 131072})
            self.assertEqual(len(self.engine.passes), 1)
            self.assertEqual(out_omitted["choices"][0]["message"]["content"], "Final answer: 42.")
            self.assertEqual(out_omitted["choices"][0]["finish_reason"], "stop")

            # 2) reasoning_effort="low" -> cut at ~60 tokens via graceful close-think (2 passes).
            self.engine.passes.clear()
            out_low = self._post(
                "/v1/chat/completions",
                {"messages": MSG, "max_tokens": 131072, "reasoning_effort": "low"},
            )
            self.assertEqual(len(self.engine.passes), 2)
            self.assertLess(self.engine.passes[0]["sent"], 100)
            self.assertEqual(out_low["choices"][0]["message"]["content"], "Final answer: 42.")
            self.assertEqual(out_low["choices"][0]["finish_reason"], "stop")

            # 3) reasoning_effort="xhigh" -> uncapped (1 pass).
            self.engine.passes.clear()
            out_xhigh = self._post(
                "/v1/chat/completions",
                {"messages": MSG, "max_tokens": 131072, "reasoning_effort": "xhigh"},
            )
            self.assertEqual(len(self.engine.passes), 1)
            self.assertEqual(out_xhigh["choices"][0]["message"]["content"], "Final answer: 42.")

            # 4) Explicit reasoning_budget_tokens=0 overrides low effort -> uncapped (1 pass).
            self.engine.passes.clear()
            out_uncap = self._post(
                "/v1/chat/completions",
                {
                    "messages": MSG,
                    "max_tokens": 131072,
                    "reasoning_effort": "low",
                    "reasoning_budget_tokens": 0,
                },
            )
            self.assertEqual(len(self.engine.passes), 1)
            self.assertEqual(out_uncap["choices"][0]["message"]["content"], "Final answer: 42.")

            # 5) Explicit thinking_budget=25 overrides low effort (cut earlier than 60).
            self.engine.passes.clear()
            out_custom = self._post(
                "/v1/chat/completions",
                {
                    "messages": MSG,
                    "max_tokens": 131072,
                    "reasoning_effort": "low",
                    "thinking_budget": 25,
                },
            )
            self.assertEqual(len(self.engine.passes), 2)
            self.assertLess(self.engine.passes[0]["sent"], 50)
            self.assertEqual(out_custom["choices"][0]["message"]["content"], "Final answer: 42.")

    def test_anthropic_and_responses_end_to_end_effort_close_think(self):
        with mock.patch.dict(os.environ, {"HARO_REASONING_EFFORT_BUDGETS": "low=60,xhigh=0"}, clear=False):
            # Anthropic /v1/messages with output_config.effort="low" -> 2 passes.
            self.engine.passes.clear()
            out_anth = self._post(
                "/v1/messages",
                {"messages": MSG, "max_tokens": 131072, "output_config": {"effort": "low"}},
            )
            self.assertEqual(len(self.engine.passes), 2)
            self.assertLess(self.engine.passes[0]["sent"], 100)
            texts = [b["text"] for b in out_anth["content"] if b.get("type") == "text"]
            self.assertEqual("".join(texts), "Final answer: 42.")

            # Responses /v1/responses with reasoning.effort="low" -> 2 passes.
            self.engine.passes.clear()
            out_resp = self._post(
                "/v1/responses",
                {"input": "Solve 21 * 2.", "max_output_tokens": 131072, "reasoning": {"effort": "low"}},
            )
            self.assertEqual(len(self.engine.passes), 2)
            self.assertLess(self.engine.passes[0]["sent"], 100)
            self.assertEqual(out_resp["status"], "completed")

            # Responses /v1/responses with omitted reasoning -> 1 pass (zero regression).
            self.engine.passes.clear()
            out_resp_omitted = self._post(
                "/v1/responses",
                {"input": "Solve 21 * 2.", "max_output_tokens": 131072},
            )
            self.assertEqual(len(self.engine.passes), 1)
            self.assertEqual(out_resp_omitted["status"], "completed")


if __name__ == "__main__":
    unittest.main()
