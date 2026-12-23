#!/usr/bin/env python3
"""omni_trimodal_vad.py - RI-359 / RI-458 Unified Tri-Modal LOP3.LUT VAD & Text Arbiter.

Drop-in upgrade module compatible with `haro-v12-4machine-omni-demo-kit-r2-hf3/serve/`.
Strictly default-OFF (`HARO_TRIMODAL_VAD=0`, `0 B` default-OFF memory).
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Any

# Exact 4-byte m_tri_vad_ bitplane constants matching haro_trimodal_vad.hpp
AUDIO_SPEECH_ACTIVE = 1 << 0
AUDIO_EOT_READY = 1 << 1
AUDIO_BARGE_IN = 1 << 2
AUDIO_ECHO_SUPPRESS = 1 << 3
AUDIO_CONF_SHIFT = 4

VIS_FRAME_CHANGED = 1 << 8
VIS_ALERT_WAKE = 1 << 9
VIS_ANCHOR_DUE = 1 << 10
VIS_BURST_MOTION = 1 << 11
VIS_DENSITY_SHIFT = 12

TEXT_TYPING_BURST = 1 << 16
TEXT_CLAUSE_PAUSE = 1 << 17
TEXT_PREDRAFT_READY = 1 << 18
TEXT_BACKSPACE_CANCEL = 1 << 19
TEXT_PASTE_DIRECT = 1 << 20
TEXT_TOOL_STREAM_CHUNK = 1 << 21
TEXT_SUBMIT_ENTER = 1 << 22
TEXT_USER_EDIT_BARGE_IN = 1 << 23

EPOCH_SHIFT = 24
EPOCH_MASK = 0xFF000000
DEFAULT_BARGE_IN_MASK = (
    AUDIO_BARGE_IN | VIS_ALERT_WAKE | TEXT_SUBMIT_ENTER | TEXT_USER_EDIT_BARGE_IN
)
U32_MASK = 0xFFFFFFFF

ALLOWED_C_PP = {
    "#include", "#define", "#undef", "#if", "#ifdef", "#ifndef",
    "#else", "#elif", "#endif", "#pragma", "#error", "#warning", "#line",
}
REQUIRED_CUDA_TOKENS = (
    "lop3.b32",
    "0x28",
    "0xE8",
    "0xF8",
    "__popc",
    "__ballot_sync",
    "haro_ri359_visual_vad_lop3_kernel",
    "haro_ri359_trimodal_arbiter_check_device",
)

_CLAUSE_END_RE = re.compile(r"[,;:\)\]\}\n]\s*$")
_PRESUBMIT_END_RE = re.compile(r"[\.\?!]\s*$|```\s*$")


# ---------------------------------------------------------------------------
# Bit-Exact Python Mirrors of CUDA LOP3.LUT Primitives
# ---------------------------------------------------------------------------
def lop3_xor_mask(c: int, p: int, noise: int) -> int:
    """Bit-exact mirror of PTX `lop3.b32` 0x28 on (c, p, ~noise): (c ^ p) & ~noise."""
    return ((c ^ p) & (~noise)) & U32_MASK


def lop3_majority3(a: int, b: int, c: int) -> int:
    """Bit-exact mirror of PTX `lop3.b32` 0xE8: (a & b) | (b & c) | (a & c)."""
    return ((a & b) | (b & c) | (a & c)) & U32_MASK


def lop3_sticky_hyst(prev: int, wake: int, keep: int) -> int:
    """Bit-exact mirror of PTX `lop3.b32` 0xF8 on (wake, prev, keep): (prev & keep) | wake."""
    return ((prev & keep) | wake) & U32_MASK


def pack_tri_vad_word(audio_byte: int, visual_byte: int, text_byte: int, turn_epoch: int) -> int:
    return (
        (audio_byte & 0xFF)
        | ((visual_byte & 0xFF) << 8)
        | ((text_byte & 0xFF) << 16)
        | ((turn_epoch & 0xFF) << EPOCH_SHIFT)
    ) & U32_MASK


def tri_vad_epoch(tri_word: int) -> int:
    return (tri_word & EPOCH_MASK) >> EPOCH_SHIFT


def lop3_arbiter_bargein(tri_word: int, policy_mask: int, active_epoch: int) -> int:
    stale = 1 if tri_vad_epoch(tri_word) != (active_epoch & 0xFF) else 0
    hit = 1 if (tri_word & (policy_mask & 0x00FFFFFF)) != 0 else 0
    return stale | hit


def audit_cuda_source_static(src: str) -> dict[str, Any]:
    bad_hash_lines: list[tuple[int, str]] = []
    for lineno, raw in enumerate(src.splitlines(), start=1):
        s = raw.lstrip()
        if s.startswith("#"):
            parts = s[1:].lstrip().split()
            token = f"#{parts[0]}" if parts else "#"
            if token not in ALLOWED_C_PP:
                bad_hash_lines.append((lineno, s[:80]))
    if bad_hash_lines:
        raise ValueError(f"Illegal non-C preprocessor '#' lines: {bad_hash_lines}")
    missing = [t for t in REQUIRED_CUDA_TOKENS if t not in src]
    if missing:
        raise ValueError(f"Missing required CUDA tokens: {missing}")
    return {"ok": True, "bad_hash_lines": 0, "required_tokens": len(REQUIRED_CUDA_TOKENS)}


def is_trimodal_vad_enabled() -> bool:
    return os.environ.get("HARO_TRIMODAL_VAD", "0").strip() in ("1", "true", "TRUE", "yes")


def _longest_common_prefix_len(a: str, b: str) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i] == b[i]:
        i += 1
    return i


# ---------------------------------------------------------------------------
# Adaptive Text VAD (RI-248 + RI-256 + RI-322)
# ---------------------------------------------------------------------------
@dataclass
class TextVadState:
    text: str = ""
    last_event_ms: float = 0.0
    key_ewma_ms: float = 95.0
    committed_prefix: str = ""
    active_predraft_slots: int = 0
    leaked_slots: int = 0
    prefill_count: int = 0
    cancel_count: int = 0
    predraft_count: int = 0
    last_action: str = "Wait"
    text_bits: int = 0


class TextVadController:
    """Adaptive Text VAD replacing fixed 200 ms debounce with Wait/Read/Draft/DirectPaste/Cancel/Submit."""

    def __init__(self, *, enable_predraft: bool = False, ewma_alpha: float = 0.3, paste_chars_threshold: int = 24) -> None:
        self.enable_predraft = bool(enable_predraft)
        self.ewma_alpha = float(ewma_alpha)
        self.paste_chars_threshold = int(paste_chars_threshold)
        self.st = TextVadState()

    def adaptive_clause_pause_ms(self) -> float:
        return max(150.0, 1.8 * self.st.key_ewma_ms)

    def _update_ewma(self, now_ms: float) -> None:
        if self.st.last_event_ms > 0.0:
            dt = max(10.0, min(600.0, now_ms - self.st.last_event_ms))
            a = self.ewma_alpha
            self.st.key_ewma_ms = a * dt + (1.0 - a) * self.st.key_ewma_ms
        self.st.last_event_ms = now_ms

    def on_tool_stream_chunk(self, chunk: str, now_ms: float) -> dict[str, Any]:
        self.st.text += chunk
        self.st.last_event_ms = now_ms
        self.st.prefill_count += 1
        self.st.last_action = "Read"
        self.st.text_bits = (TEXT_TOOL_STREAM_CHUNK >> 16)
        return {"action": "Read", "reason": "tool_stream_chunk", "text_byte": self.st.text_bits, "lcp_len": len(self.st.text)}

    def on_input(self, new_text: str, now_ms: float, *, is_paste: bool = False, submit: bool = False) -> dict[str, Any]:
        old_text = self.st.text
        delta_len = len(new_text) - len(old_text)
        lcp = _longest_common_prefix_len(old_text, new_text)

        if submit:
            self.st.text = new_text
            self.st.committed_prefix = new_text
            self.st.active_predraft_slots = 0
            self.st.last_event_ms = now_ms
            self.st.last_action = "Submit"
            self.st.text_bits = (TEXT_SUBMIT_ENTER >> 16)
            return {"action": "Submit", "text_byte": self.st.text_bits, "lcp_len": lcp, "active_predraft_slots": 0}

        if is_paste or delta_len >= self.paste_chars_threshold:
            self.st.text = new_text
            self.st.committed_prefix = new_text
            self.st.prefill_count += 1
            self.st.last_event_ms = now_ms
            self.st.last_action = "DirectPaste"
            self.st.text_bits = (TEXT_PASTE_DIRECT >> 16)
            return {"action": "DirectPaste", "text_byte": self.st.text_bits, "lcp_len": lcp, "active_predraft_slots": self.st.active_predraft_slots}

        # Backspace or mid-prefix edit invalidating active predraft / committed prefix
        if delta_len < 0 or lcp < len(self.st.committed_prefix):
            had_predraft = self.st.active_predraft_slots > 0
            self.st.active_predraft_slots = 0  # O(1) CoW fork rollback, 0 leaked slots
            self.st.committed_prefix = new_text[:lcp]
            self.st.text = new_text
            self.st.cancel_count += 1
            self._update_ewma(now_ms)
            self.st.last_action = "Cancel"
            bits = (TEXT_BACKSPACE_CANCEL | TEXT_USER_EDIT_BARGE_IN) >> 16
            self.st.text_bits = bits
            return {
                "action": "Cancel",
                "text_byte": bits,
                "lcp_len": lcp,
                "rolled_back_predraft": had_predraft,
                "active_predraft_slots": 0,
                "leaked_slots": self.st.leaked_slots,
            }

        # Normal forward typing keystroke
        self._update_ewma(now_ms)
        self.st.text = new_text
        self.st.last_action = "Wait"
        self.st.text_bits = (TEXT_TYPING_BURST >> 16)
        return {"action": "Wait", "text_byte": self.st.text_bits, "lcp_len": lcp, "active_predraft_slots": self.st.active_predraft_slots}

    def on_idle_tick(self, now_ms: float) -> dict[str, Any]:
        if not self.st.text:
            return {"action": "Wait", "text_byte": 0, "lcp_len": 0}
        idle_ms = max(0.0, now_ms - self.st.last_event_ms)
        clause_thresh = self.adaptive_clause_pause_ms()

        # High-confidence pre-submit punctuation/code-close pause -> opt-in Draft CoW fork
        if self.enable_predraft and idle_ms >= 420.0 and _PRESUBMIT_END_RE.search(self.st.text):
            if self.st.active_predraft_slots == 0:
                self.st.active_predraft_slots = 1
                self.st.predraft_count += 1
                self.st.committed_prefix = self.st.text
            self.st.last_action = "Draft"
            self.st.text_bits = ((TEXT_PREDRAFT_READY | TEXT_CLAUSE_PAUSE) >> 16)
            return {
                "action": "Draft",
                "text_byte": self.st.text_bits,
                "idle_ms": round(idle_ms, 2),
                "active_predraft_slots": self.st.active_predraft_slots,
            }

        # Clause boundary or adaptive inter-keystroke pause -> Read (pre-prefill)
        if idle_ms >= clause_thresh and (
            _CLAUSE_END_RE.search(self.st.text)
            or _PRESUBMIT_END_RE.search(self.st.text)
            or len(self.st.text) > len(self.st.committed_prefix)
        ):
            self.st.committed_prefix = self.st.text
            self.st.prefill_count += 1
            self.st.last_action = "Read"
            self.st.text_bits = (TEXT_CLAUSE_PAUSE >> 16)
            return {
                "action": "Read",
                "text_byte": self.st.text_bits,
                "idle_ms": round(idle_ms, 2),
                "clause_thresh_ms": round(clause_thresh, 2),
            }

        return {"action": "Wait", "text_byte": self.st.text_bits, "idle_ms": round(idle_ms, 2)}


# ---------------------------------------------------------------------------
# Unified Tri-Modal Arbiter (Audio + Visual + Text -> 32-bit m_tri_vad_)
# ---------------------------------------------------------------------------
@dataclass
class TriModalVadArbiter:
    policy_mask: int = DEFAULT_BARGE_IN_MASK
    turn_epoch: int = 0
    audio_byte: int = 0
    visual_byte: int = 0
    text_byte: int = 0
    history_words: list[int] = field(default_factory=list)

    def m_tri_vad(self) -> int:
        return pack_tri_vad_word(self.audio_byte, self.visual_byte, self.text_byte, self.turn_epoch)

    def advance_epoch(self) -> int:
        self.turn_epoch = (self.turn_epoch + 1) & 0xFF
        return self.turn_epoch

    def update_audio(
        self,
        *,
        speech_active: bool = False,
        eot_ready: bool = False,
        barge_in: bool = False,
        echo_suppress: bool = False,
        confidence_4b: int = 0,
    ) -> dict[str, Any]:
        b = (
            (1 if speech_active else 0)
            | (2 if eot_ready else 0)
            | (4 if barge_in else 0)
            | (8 if echo_suppress else 0)
            | ((max(0, min(15, int(confidence_4b))) & 0xF) << 4)
        )
        self.audio_byte = b
        return self._evaluate_event("audio", barge_in_flag=barge_in)

    def update_visual(
        self,
        *,
        frame_changed: bool = False,
        alert_wake: bool = False,
        anchor_due: bool = False,
        burst_motion: bool = False,
        density_4b: int = 0,
    ) -> dict[str, Any]:
        b = (
            (1 if frame_changed else 0)
            | (2 if alert_wake else 0)
            | (4 if anchor_due else 0)
            | (8 if burst_motion else 0)
            | ((max(0, min(15, int(density_4b))) & 0xF) << 4)
        )
        self.visual_byte = b
        return self._evaluate_event("visual", barge_in_flag=alert_wake)

    def update_text(self, text_byte: int) -> dict[str, Any]:
        self.text_byte = int(text_byte) & 0xFF
        barge = bool(
            (self.text_byte << 16) & (TEXT_SUBMIT_ENTER | TEXT_USER_EDIT_BARGE_IN)
        )
        return self._evaluate_event("text", barge_in_flag=barge)

    def _evaluate_event(self, source: str, *, barge_in_flag: bool) -> dict[str, Any]:
        prev_epoch = self.turn_epoch
        word = self.m_tri_vad()
        self.history_words.append(word)
        fired = bool(lop3_arbiter_bargein(word, self.policy_mask, prev_epoch))
        if fired and barge_in_flag:
            self.advance_epoch()
            word = self.m_tri_vad()
        return {
            "source": source,
            "barge_in": fired,
            "m_tri_vad": word,
            "prev_epoch": prev_epoch,
            "turn_epoch": self.turn_epoch,
        }

    def check_callback_epoch(self, callback_epoch: int) -> bool:
        """Return True iff callback belongs to current active turnEpoch (rejects stale ghosts)."""
        return (int(callback_epoch) & 0xFF) == (self.turn_epoch & 0xFF)
