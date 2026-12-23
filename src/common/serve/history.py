"""Keep a service's generated token boundaries for an unchanged text reply."""
from __future__ import annotations


def remember(service, ids, raw_ids, owner, eligible):
    capacity = max(1, int(getattr(service.engine, "batch", 0) or 0))
    old = () if capacity == 1 else getattr(service, "_haro_replies", ())
    if not eligible or len(raw_ids) < 2 or raw_ids[-1] not in service.stop_ids:
        service._haro_replies = old
        return
    # Keep actual references, so object-ID recycling cannot validate a stale model.
    item = (service.engine, service.tok, service.template, owner,
            (list(ids), list(raw_ids[:-1]), raw_ids[-1]))
    service._haro_replies = ((item,) + old)[:capacity]


def resume(service, canonical, messages, store, *, owner=None):
    entries = getattr(service, "_haro_replies", ())
    if not entries or not store or len(messages) < 3 or messages[-1].get("role") != "user":
        return canonical
    previous = messages[-2]
    if (previous.get("role") != "assistant" or not isinstance(previous.get("content"), str)
            or previous.get("tool_calls") or previous.get("reasoning_content")):
        return canonical
    for engine, tok, template, key, state in entries:
        if (engine is not service.engine or tok is not service.tok or template is not service.template
                or key != owner or state[2] not in service.stop_ids):
            continue
        result = match(tok, state, canonical, previous)
        if result is not None:
            return result
    return canonical


def match(tk, state, canonical, previous):
    prompt, reply, eos = state
    n = len(prompt)
    if len(canonical) <= n or canonical[:n] != prompt:
        return None
    try:
        end = canonical.index(eos, n)
        segment = canonical[n:end]
        if segment == reply:
            return canonical
        types = getattr(tk, "token_types", None)
        if types is None or not segment or not reply or not 0 <= eos < len(types):
            return None
        if any(i == eos or not 0 <= i < len(types) or types[i] in (3, 4)
               for seq in (reply, segment) for i in seq):
            return None
        raw = b"".join(map(tk.token_bytes, reply))
        rendered = b"".join(map(tk.token_bytes, segment))
        if raw and raw == rendered == previous["content"].encode("utf-8"):
            return prompt + reply + canonical[end:]
    except (ValueError, TypeError, IndexError, AttributeError, KeyError, UnicodeError):
        return None
    return None
