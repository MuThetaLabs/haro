"""Tests for preserving exact token boundaries at EOS."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

from serve.history import resume, remember


class TestHistoryRetention(unittest.TestCase):
    def setUp(self) -> None:
        pieces = [b"h", b"i", b"hi", b"<end>", b"<end>", b"\xc3", b"\xa9", b"\xc3\xa9"]
        self.tok = SimpleNamespace(token_types=[1, 1, 1, 3, 1, 1, 1, 1], token_bytes=pieces.__getitem__)
        self.svc = SimpleNamespace(tok=self.tok, engine=SimpleNamespace(batch=2), template=object(), stop_ids={3})

    def _followup(self, prompt, generated, encoded, txt="hi", store=True):
        remember(self.svc, [8, 9], generated + [3], None, True)
        remember(self.svc, [99], [0, 1, 3], None, True)
        messages = [{"role": "user"}, {"role": "assistant", "content": txt}, {"role": "user"}]
        ids = prompt + encoded + [3, 11, 12]
        return resume(self.svc, ids, messages, store)

    def test_restores_equal_bytes_ascii_and_utf8(self):
        self.assertEqual(self._followup([8, 9], [0, 1], [2]), [8, 9, 0, 1, 3, 11, 12])
        self.assertEqual(self._followup([8, 9], [5, 6], [7], "\u00e9"), [8, 9, 5, 6, 3, 11, 12])

    def test_guards_store_false_text_mismatch_prompt_mismatch_and_special_tokens(self):
        self.assertEqual(self._followup([8, 9], [0, 1], [2], store=False), [8, 9, 2, 3, 11, 12])
        self.assertEqual(self._followup([8, 9], [0, 1], [2], "hi "), [8, 9, 2, 3, 11, 12])
        self.assertEqual(self._followup([8, 9], [0, 1], [0], "h"), [8, 9, 0, 3, 11, 12])
        self.assertEqual(self._followup([7, 9], [0, 1], [2]), [7, 9, 2, 3, 11, 12])
        self.assertEqual(self._followup([8, 9], [3], [4], "<end>"), [8, 9, 4, 3, 11, 12])
        self.assertEqual(self._followup([8, 9], [2], [2]), [8, 9, 2, 3, 11, 12])


    def test_session_tokenizer_template_and_epoch(self):
        msg = [{"role": "user"}, {"role": "assistant", "content": "hi"}, {"role": "user"}]
        canonical = [8, 9, 2, 3, 11]
        remember(self.svc, [8, 9], [0, 1, 3], 7, True)
        self.assertEqual(resume(self.svc, canonical, msg, True, owner=7), [8, 9, 0, 1, 3, 11])
        self.assertIs(resume(self.svc, canonical, msg, True, owner=4), canonical)
        for field in ("tok", "template", "engine"):
            old = getattr(self.svc, field)
            setattr(self.svc, field, object())
            self.assertIs(resume(self.svc, canonical, msg, True, owner=7), canonical)
            setattr(self.svc, field, old)
        no_eos = canonical[:3] + [4, 11]
        self.assertIs(resume(self.svc, no_eos, msg, True, owner=7), no_eos)
        self.svc.engine.batch = 1
        remember(self.svc, [8, 9], [0, 1, 3], 7, False)
        self.assertIs(resume(self.svc, canonical, msg, True, owner=7), canonical)

    def test_negative_and_out_of_range_ids(self):
        for ids in ([-1], [32]):
            self.assertEqual(self._followup([8, 9], ids, [2]), [8, 9, 2, 3, 11, 12])
