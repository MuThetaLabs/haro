# SPDX-License-Identifier: Apache-2.0
"""Bugen Zhao's token provenance invariant. The source of truth is the sampled
sequence, including syntax hidden by the chat API. Never re-tokenize the reply.
"""
from types import SimpleNamespace
import threading

import pytest

from serve.frontend import OutputParser
from serve.server import Detokenizer, LPLines, LogprobEntries

TOOLS = [{"type": "function", "function": {"name": "lookup", "parameters": {
    "type": "object", "properties": {"key": {"type": "string"}}}}}]
PARTS = [
    ("syntax", "<think>"),
    ("reasoning", "é€🌊e\u0301 echo"),
    ("syntax", "</think>\n\n"),
    ("content", "é€🌊e\u0301 echo"),
    ("tool", "<tool_call>\n<function=lookup>\n<parameter=key>\né€🌊e\u0301 echo\n"
             "</parameter>\n</function>\n</tool_call>"),
]
SOURCE = "".join(text for _, text in PARTS).encode()


class Tokenizer:
    def __init__(self, pieces):
        self.sampled = [4000 + i * 17 for i in range(len(pieces))]
        self.vocab = dict(zip(self.sampled, pieces))
        self.reads = []

    def token_bytes(self, token):
        self.reads.append(token)
        return self.vocab[token]

    def encode(self, text):
        raise AssertionError("retokenization loses identity")


def verify(pieces, stride):
    """Exercise real LP lines, incremental detokenization, reasoning and tool parsers."""
    tok = Tokenizer(pieces)
    owner = threading.Event()
    eng = SimpleNamespace(lp_lines=LPLines(owner))
    lp = LogprobEntries(SimpleNamespace(tok=tok, stop_ids={2}), owner=owner)
    detok = Detokenizer(tok)
    parser = OutputParser(thinking=True, tools=[t["function"] for t in TOOLS], stream_tools=True)
    delivered, events, entries, ids, completion = "", [], [], [], []
    for i, token in enumerate(tok.sampled):
        eng.lp_lines.append((token, f"LP {-i-1}.0\n"))
        fragment = detok.push(token)
        completion.append(fragment)
        delivered += fragment
        # Thinking is selected by the template. Strip only its exact opening
        # delimiter, even if a token also carries the start of the reasoning.
        if len(delivered) >= 7:
            start = max(7, len(delivered)-len(fragment))
            events.extend(parser.feed(delivered[start:]))
        if (i + 1) % stride == 0 or i + 1 == len(pieces):
            start = len(tok.reads)
            entries.extend(lp.take(eng))
            ids.extend(tok.reads[start:])
    events.extend(parser.finish())
    assert not detok.pending()
    assert delivered.encode() == SOURCE
    assert ids == tok.sampled
    assert [e["token"] for e in entries] == completion
    assert len(entries) == len(pieces)
    assert [e["logprob"] for e in entries] == [-i-1 for i in range(len(pieces))]
    assert "".join(e.text for e in events if e.kind == "reasoning") == PARTS[1][1]
    assert "".join(e.text for e in events if e.kind == "content") == PARTS[3][1], [(e.kind, e.text) for e in events]
    calls = [e.call for e in events if e.kind == "tool_call"]
    assert [(c.name, c.arguments) for c in calls] == [("lookup", {"key": PARTS[1][1]})]
    # Project the single ledger onto parser intervals. One token can span
    # several intervals but has only one probability. Identical text occurs
    # three times. Matching by substring would not establish attribution.
    offset, spans = 0, []
    for token, piece, entry in zip(ids, pieces, entries):
        end = offset + len(piece)
        assert piece == bytes(entry["bytes"]) == SOURCE[offset:end]
        spans.append((token, offset, end))
        offset = end
    assert offset == len(SOURCE)
    recovered = []
    cursor = 0
    for _, text in PARTS:
        end = cursor + len(text.encode())
        segments = [(token, max(cursor, a), min(end, b)) for token, a, b in spans if b > cursor and a < end]
        assert b"".join(SOURCE[a:b] for _, a, b in segments) == text.encode()
        recovered.extend(t for t, a, b in segments for _ in range(a, b))
        cursor = end
    assert recovered == [t for t in tok.sampled for _ in tok.vocab[t]]
    eng.lp_lines.append((2, "LP -1.0\n"))
    assert lp.take(eng) == [] and not eng.lp_lines


@pytest.mark.parametrize("stride", [1, 2, 7, 1024])
def test_split_codepoints_and_repeated_content(stride):
    verify([bytes([v]) for v in SOURCE], stride)


def test_every_byte_boundary():
    for i in range(1, len(SOURCE)):
        verify([SOURCE[:i], SOURCE[i:]], 2)


def test_one_token_spans_all_channels():
    verify([SOURCE], 1)


def test_owner_and_visible_spelling():
    tok = Tokenizer([bytes([v]) for v in "🌊🌊".encode()])
    owner = threading.Event()
    eng = SimpleNamespace(lp_lines=LPLines(owner))
    lp = LogprobEntries(SimpleNamespace(tok=tok, stop_ids=set()), owner=owner)
    for i, t in enumerate(tok.sampled):
        eng.lp_lines.append((t, f"LP {-i-1}.0\n"))
    eng.lp_lines, mine = LPLines(threading.Event()), eng.lp_lines
    eng.lp_lines.append((tok.sampled[0], "LP -99.0\n"))
    assert not lp.take(eng)
    owner._haro_lp_lines = mine
    for i in (0, 4):
        group = lp.spell(eng, "🌊")
        assert [e["logprob"] for e in group] == [-i-j-1 for j in range(4)]
        assert [e["token"] for e in group] == ["", "", "", "🌊"]
        assert b"".join(bytes(e["bytes"]) for e in group) == "🌊".encode()
    assert tok.reads == tok.sampled and len(eng.lp_lines) == 1 and not lp.pending
