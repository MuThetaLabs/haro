"""Phase 60 (RI-248) Prefill-While-Typing & Attachment/Image Pre-Prefill Controller for Haro v1.1.

Backed by the Lean-4-certified C++17 haro_typing_branch.h policy (via haro_typing_branch.dll when present).
- Flag-gated OFF by default (`mode="off"`).
- Supported live modes: `"off"`, `"read"` (private draft strictly OFF: `draft_ms=0`).
- Debounce poll interval configurable (`200` ms / `250` ms).
- `event="attach"` immediately pre-prefills completed `chunk_align` chunks of `[history + files]`
  and pre-encodes attached/pasted images into a bounded per-service OrderedDict LRU (max 8 entries,
  keyed directly by exact `data_url` string equality — zero hashing).
- Mid-prefix edit triggers `Bank::revise()` rollback to exact verified checkpoint <= LCP;
  trailing-question edits after the prefilled prefix incur zero rollbacks.
- Paste / voice events bypass speculative prefill with zero wasted launches.
"""
from __future__ import annotations

from collections import OrderedDict
import ctypes
import threading
import time
from pathlib import Path
from typing import Any, Callable

DECISION_NAMES = {0: "Wait", 1: "Read", 2: "Draft", 3: "Submit", 4: "DirectPaste", 5: "Cancel"}


class _TypingDll:
    def __init__(self, dll_path: Path | None):
        self.lib = None
        self.dll_path = str(dll_path) if dll_path else None
        if dll_path and dll_path.is_file():
            lib = ctypes.CDLL(str(dll_path))
            lib.haro_typing_selftest.restype = ctypes.c_int
            lib.haro_typing_choose.argtypes = [
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_uint64, ctypes.c_uint64, ctypes.c_uint64,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.haro_typing_choose.restype = ctypes.c_int
            lib.haro_typing_common_ids.argtypes = [
                ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64,
            ]
            lib.haro_typing_common_ids.restype = ctypes.c_uint64
            lib.haro_typing_bank_create.argtypes = [ctypes.c_uint64] * 8
            lib.haro_typing_bank_create.restype = ctypes.c_void_p
            lib.haro_typing_bank_destroy.argtypes = [ctypes.c_void_p]
            lib.haro_typing_bank_destroy.restype = None
            lib.haro_typing_bank_advance.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.haro_typing_bank_advance.restype = ctypes.c_int
            lib.haro_typing_bank_revise.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64,
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_uint64),
            ]
            lib.haro_typing_bank_revise.restype = ctypes.c_int
            if lib.haro_typing_selftest() != 0:
                raise RuntimeError(f"haro_typing_branch.dll selftest failed: {dll_path}")
            self.lib = lib

    def choose(self, poll_ms: int, elapsed_ms: int, idle_ms: int, pending_tokens: int,
               submit: bool, paste: bool, voice: bool, changed: bool) -> int:
        if self.lib is not None:
            return int(self.lib.haro_typing_choose(
                poll_ms, 0, 0, elapsed_ms, idle_ms, pending_tokens,
                int(submit), int(paste), int(voice), int(changed), 0,
            ))
        if voice:
            return 5
        if submit:
            return 3
        if paste:
            return 4
        if changed:
            return 5
        if poll_ms <= 0 or poll_ms > 60000:
            return 0
        if pending_tokens > 0 and elapsed_ms >= poll_ms:
            return 1
        return 0


class _SessionState:
    def __init__(self, dll: _TypingDll, session_num: int, stride: int = 64, tail: int = 4):
        self.dll = dll
        self.stride = stride
        self.bank = None
        if dll.lib is not None:
            self.bank = dll.lib.haro_typing_bank_create(1, session_num, 1, 1, stride, tail, 0, 0)
        self.prefilled_ids: list[int] = []
        self.marks: list[int] = [0]
        self.reads_launched = 0
        self.cancels = 0
        self.rollbacks = 0
        self.pastes_bypassed = 0
        self.prefill_ms_total = 0.0
        self.images_ready = 0
        self.last_lcp = 0
        self.last_anchor = 0
        self.last_decision = "Wait"

    def close(self):
        if self.bank and self.dll.lib is not None:
            self.dll.lib.haro_typing_bank_destroy(self.bank)
            self.bank = None

    def lcp(self, new_ids: list[int]) -> int:
        m = min(len(self.prefilled_ids), len(new_ids))
        i = 0
        while i < m and self.prefilled_ids[i] == new_ids[i]:
            i += 1
        return i

    def revise(self, new_ids: list[int]) -> dict[str, int]:
        if self.bank and self.dll.lib is not None:
            arr = (ctypes.c_int64 * len(new_ids))(*new_ids)
            lcp = ctypes.c_uint64(0)
            anc = ctypes.c_uint64(0)
            rep = ctypes.c_uint64(0)
            add = ctypes.c_uint64(0)
            snap = ctypes.c_uint64(0)
            rc = self.dll.lib.haro_typing_bank_revise(
                self.bank, arr, len(new_ids),
                ctypes.byref(lcp), ctypes.byref(anc), ctypes.byref(rep), ctypes.byref(add), ctypes.byref(snap),
            )
            if rc == 0:
                self.prefilled_ids = self.prefilled_ids[: int(anc.value)]
                self.last_lcp = int(lcp.value)
                self.last_anchor = int(anc.value)
                return {
                    "lcp": int(lcp.value),
                    "anchor": int(anc.value),
                    "replay": int(rep.value),
                    "added": int(add.value),
                    "snapshot": int(snap.value),
                }
        lcp_v = self.lcp(new_ids)
        anc_v = max((m for m in self.marks if m <= lcp_v), default=0)
        self.marks = [m for m in self.marks if m <= anc_v] or [0]
        self.prefilled_ids = self.prefilled_ids[:anc_v]
        self.last_lcp = lcp_v
        self.last_anchor = anc_v
        return {"lcp": lcp_v, "anchor": anc_v, "replay": len(new_ids) - anc_v, "added": len(new_ids) - lcp_v, "snapshot": anc_v}

    def advance(self, ids: list[int]) -> None:
        if self.bank and self.dll.lib is not None:
            arr = (ctypes.c_int64 * len(ids))(*ids)
            proc = ctypes.c_uint64(0)
            cnt = ctypes.c_uint64(0)
            self.dll.lib.haro_typing_bank_advance(self.bank, arr, len(ids), ctypes.byref(proc), ctypes.byref(cnt))
        self.prefilled_ids = list(ids)
        if len(ids) not in self.marks:
            self.marks.append(len(ids))
        self.last_lcp = len(ids)
        self.last_anchor = len(ids)


class TypingBranchController:
    """Thread-safe RI-248 prefill-while-typing & attachment/image pre-encode controller (private draft strictly OFF)."""

    def __init__(
        self,
        mode: str = "off",
        poll_ms: int = 200,
        dll_path: Path | None = None,
        tokenize_fn: Callable[[dict], list[int]] | None = None,
        prefill_fn: Callable[[list[int]], dict[str, Any]] | None = None,
        chunk_align: int = 0,
        vision_encode_fn: Callable[[str], dict[str, Any]] | None = None,
        image_cache_max: int = 8,
    ):
        if mode not in ("off", "read"):
            raise ValueError(f"unsupported typing mode {mode!r} (only 'off' and 'read' allowed; private draft disabled)")
        self.mode = mode
        self.poll_ms = int(poll_ms)
        self.draft_ms = 0  # RI-248: private draft strictly OFF
        self.chunk_align = max(0, int(chunk_align))
        self.dll = _TypingDll(dll_path)
        self.tokenize_fn = tokenize_fn
        self.prefill_fn = prefill_fn
        self.vision_encode_fn = vision_encode_fn
        self.image_cache_max = max(1, int(image_cache_max))
        self._lock = threading.Lock()
        self._op_lock = threading.Lock()
        self._sessions: dict[str, _SessionState] = {}
        self._next_sid = 1
        # Exact data_url -> (encoded_result, path_existed_on_insert). Bounded LRU, zero hashing.
        self._img_cache: OrderedDict[str, tuple[Any, bool]] = OrderedDict()
        self.images_preencoded = 0
        self.image_cache_hits = 0
        self.vision_preencode_ms_total = 0.0

    def _get_session_locked(self, sid: str) -> _SessionState:
        st = self._sessions.get(sid)
        if st is None:
            st = _SessionState(self.dll, self._next_sid, stride=64, tail=4)
            self._next_sid += 1
            self._sessions[sid] = st
        return st

    def get_cached_image(self, data_url: str) -> Any | None:
        """Exact data_url lookup for normal chat requests; increments image_cache_hits on hit."""
        if not isinstance(data_url, str) or not data_url.startswith("data:"):
            return None
        with self._lock:
            entry = self._img_cache.get(data_url)
            if entry is None:
                return None
            val, existed_on_insert = entry
            if existed_on_insert and isinstance(val, tuple) and val and isinstance(val[0], Path):
                if not val[0].is_file():
                    self._img_cache.pop(data_url, None)
                    return None
            self._img_cache.move_to_end(data_url)
            self.image_cache_hits += 1
            return val

    def _put_cached_image(self, data_url: str, encoded: Any) -> None:
        existed = isinstance(encoded, tuple) and bool(encoded) and isinstance(encoded[0], Path) and encoded[0].is_file()
        with self._lock:
            self._img_cache[data_url] = (encoded, existed)
            self._img_cache.move_to_end(data_url)
            while len(self._img_cache) > self.image_cache_max:
                self._img_cache.popitem(last=False)

    def _has_cached_image(self, data_url: str) -> bool:
        with self._lock:
            entry = self._img_cache.get(data_url)
            if entry is None:
                return False
            val, existed_on_insert = entry
            if existed_on_insert and isinstance(val, tuple) and val and isinstance(val[0], Path) and not val[0].is_file():
                self._img_cache.pop(data_url, None)
                return False
            self._img_cache.move_to_end(data_url)
            return True

    def clear_image_cache(self) -> None:
        with self._lock:
            self._img_cache.clear()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.mode == "read",
                "mode": self.mode,
                "poll_ms": self.poll_ms,
                "chunk_align": self.chunk_align,
                "private_draft_enabled": False,
                "dll_loaded": self.dll.lib is not None,
                "dll_path": self.dll.dll_path,
                "images_preencoded": self.images_preencoded,
                "image_cache_hits": self.image_cache_hits,
                "image_cache_entries": len(self._img_cache),
                "image_cache_max": self.image_cache_max,
                "vision_preencode_ms_total": round(self.vision_preencode_ms_total, 2),
                "sessions": {
                    sid: {
                        "prefilled_tokens": len(st.prefilled_ids),
                        "images_ready": st.images_ready,
                        "reads_launched": st.reads_launched,
                        "cancels": st.cancels,
                        "rollbacks": st.rollbacks,
                        "pastes_bypassed": st.pastes_bypassed,
                        "last_lcp": st.last_lcp,
                        "last_anchor": st.last_anchor,
                        "last_decision": st.last_decision,
                        "prefill_ms_total": round(st.prefill_ms_total, 2),
                    }
                    for sid, st in self._sessions.items()
                },
            }

    def handle_update(self, req: dict[str, Any]) -> dict[str, Any]:
        sid = str(req.get("session_id") or "default")
        event = str(req.get("event") or "type").lower()
        poll_ms = int(req.get("poll_ms") or self.poll_ms)
        elapsed_ms = int(req.get("elapsed_ms") or 0)
        idle_ms = int(req.get("idle_ms") or elapsed_ms)

        if self.mode != "read":
            return {"ok": True, "enabled": False, "mode": self.mode, "decision": "Wait", "prefilled": False}

        if event == "reset":
            with self._lock:
                st = self._sessions.pop(sid, None)
                if st is not None:
                    st.close()
                self._img_cache.clear()
            return {
                "ok": True, "enabled": True, "session_id": sid, "decision": "Cancel",
                "reset": True, "prefilled": False, "prefilled_tokens": 0, "images_ready": 0,
            }

        if not self._op_lock.acquire(blocking=False):
            with self._lock:
                st_now = self._sessions.get(sid)
                pf_toks = len(st_now.prefilled_ids) if st_now else 0
                img_rdy = st_now.images_ready if st_now else 0
            return {
                "ok": True, "busy": True, "enabled": True, "session_id": sid,
                "decision": "Wait", "prefilled": False,
                "prefilled_tokens": pf_toks, "images_ready": img_rdy,
            }

        try:
            # 1. Optional image pre-encode on attach (exact data_url LRU, non-blocking)
            raw_imgs = req.get("images")
            images: list[str] = []
            if isinstance(raw_imgs, list):
                seen_imgs: set[str] = set()
                for item in raw_imgs:
                    if isinstance(item, str) and item.startswith("data:") and item not in seen_imgs:
                        seen_imgs.add(item)
                        images.append(item)

            newly_encoded = 0
            img_busy = False
            img_error = None
            if images and self.vision_encode_fn is not None and event in ("attach", "type"):
                for url in images:
                    if self._has_cached_image(url):
                        continue
                    t0 = time.perf_counter()
                    vres = self.vision_encode_fn(url)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    if vres.get("busy"):
                        img_busy = True
                        break
                    if vres.get("ok") and "encoded" in vres:
                        self._put_cached_image(url, vres["encoded"])
                        with self._lock:
                            self.images_preencoded += 1
                            self.vision_preencode_ms_total += dt_ms
                        newly_encoded += 1
                    else:
                        img_error = vres.get("error") or "vision pre-encode failed"
                        break

            images_ready = sum(1 for u in images if self._has_cached_image(u))

            # 2. Tokenize draft / [history + files + draft] if supplied
            ids: list[int] = []
            has_text_payload = ("token_ids" in req) or ("messages" in req) or ("text" in req)
            if "token_ids" in req and isinstance(req["token_ids"], list):
                ids = [int(x) for x in req["token_ids"]]
            elif has_text_payload and self.tokenize_fn is not None:
                ids = list(self.tokenize_fn(req))
            elif not images and self.tokenize_fn is None:
                return {"ok": False, "error": "no tokenizer configured"}

            with self._lock:
                st = self._get_session_locked(sid)
                st.images_ready = images_ready

                if not ids:
                    if img_busy and newly_encoded == 0:
                        return {
                            "ok": True, "busy": True, "session_id": sid, "decision": "Wait",
                            "poll_ms": poll_ms, "prefilled": False,
                            "prefilled_tokens": len(st.prefilled_ids),
                            "images_ready": images_ready,
                            "images_preencoded_now": newly_encoded,
                        }
                    st.last_decision = "Read" if newly_encoded > 0 else "Wait"
                    return {
                        "ok": True, "session_id": sid, "decision": st.last_decision,
                        "poll_ms": poll_ms, "prefilled": False,
                        "prefilled_tokens": len(st.prefilled_ids),
                        "images_ready": images_ready,
                        "images_preencoded_now": newly_encoded,
                        "vision_error": img_error,
                    }

                lcp_len = st.lcp(ids)
                is_mid_edit = lcp_len < len(st.prefilled_ids)
                is_attach = (event == "attach")

                if is_attach and is_mid_edit:
                    # Attachment set changed inside the previously prefilled prefix: revise first,
                    # then allow immediate re-prefill of the updated prefix.
                    st.revise(ids)
                    st.rollbacks += 1
                    lcp_len = st.lcp(ids)
                    is_mid_edit = False

                pending = max(0, len(ids) - len(st.prefilled_ids)) if not is_mid_edit else len(ids) - lcp_len

                submit = (event == "submit")
                paste = (event == "paste")
                voice = (event == "voice")
                # Only treat as rollback when the prefilled prefix itself diverged; edits to
                # trailing text after the prefilled chunk incur zero rollbacks.
                changed = is_mid_edit
                eff_elapsed = max(elapsed_ms, poll_ms) if is_attach else elapsed_ms
                eff_idle = max(idle_ms, poll_ms) if is_attach else idle_ms

                dec_code = self.dll.choose(
                    poll_ms=poll_ms,
                    elapsed_ms=eff_elapsed,
                    idle_ms=eff_idle,
                    pending_tokens=pending,
                    submit=submit,
                    paste=paste,
                    voice=voice,
                    changed=changed,
                )
                dec = DECISION_NAMES.get(dec_code, "Wait")
                st.last_decision = dec

                if dec == "DirectPaste":
                    st.pastes_bypassed += 1
                    rev = st.revise(ids)
                    return {
                        "ok": True, "session_id": sid, "decision": dec, "poll_ms": poll_ms,
                        "prefilled": False, "wasted_launch": False, "revision": rev,
                        "prefilled_tokens": len(st.prefilled_ids),
                        "images_ready": images_ready,
                        "images_preencoded_now": newly_encoded,
                    }

                if dec == "Cancel":
                    st.cancels += 1
                    rev = st.revise(ids)
                    if is_mid_edit:
                        st.rollbacks += 1
                    return {
                        "ok": True, "session_id": sid, "decision": dec, "poll_ms": poll_ms,
                        "prefilled": False, "rolled_back": is_mid_edit, "revision": rev,
                        "prefilled_tokens": len(st.prefilled_ids),
                        "images_ready": images_ready,
                        "images_preencoded_now": newly_encoded,
                    }

                if dec == "Read" and len(ids) >= 2 and self.prefill_fn is not None:
                    # Phase 60 haro_typing_branch.h: advance strictly on completed prefill chunk boundaries
                    # so incremental prefill executes the exact same GEMM/Seal-TQT chunks as cold prefill
                    # (generate.cpp prefill=1 commits len(send)-1 tokens).
                    send_ids = ids
                    commit_ids = ids
                    ca = int(req.get("chunk_align", self.chunk_align) or 0)
                    if ca > 0:
                        aligned = ((len(ids) - 1) // ca) * ca
                        if aligned <= len(st.prefilled_ids):
                            return {
                                "ok": True, "session_id": sid, "decision": "Wait", "poll_ms": poll_ms,
                                "prefilled": False, "aligned_wait": True, "chunk_align": ca,
                                "prefilled_tokens": len(st.prefilled_ids),
                                "images_ready": images_ready,
                                "images_preencoded_now": newly_encoded,
                                "busy": img_busy if img_busy else False,
                            }
                        send_ids = ids[:aligned + 1]
                        commit_ids = ids[:aligned]
                else:
                    return {
                        "ok": True, "session_id": sid, "decision": dec, "poll_ms": poll_ms,
                        "prefilled": False, "pending_tokens": pending,
                        "prefilled_tokens": len(st.prefilled_ids),
                        "images_ready": images_ready,
                        "images_preencoded_now": newly_encoded,
                        "busy": img_busy if img_busy else False,
                    }

            # Execute engine prefill outside self._lock so GET/POST /v1/typing/status never stalls
            t0 = time.perf_counter()
            pf = self.prefill_fn(send_ids)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if pf.get("busy"):
                with self._lock:
                    st_now = self._sessions.get(sid)
                    pf_toks = len(st_now.prefilled_ids) if st_now else 0
                return {
                    "ok": True, "busy": True, "session_id": sid, "decision": "Wait",
                    "poll_ms": poll_ms, "prefilled": False,
                    "prefilled_tokens": pf_toks,
                    "images_ready": images_ready,
                    "images_preencoded_now": newly_encoded,
                }
            with self._lock:
                st = self._get_session_locked(sid)
                if pf.get("ok"):
                    st.advance(commit_ids)
                    st.reads_launched += 1
                    st.prefill_ms_total += dt_ms
                pf_toks = len(st.prefilled_ids)
            return {
                "ok": bool(pf.get("ok")),
                "session_id": sid,
                "decision": dec,
                "poll_ms": poll_ms,
                "prefilled": bool(pf.get("ok")),
                "prefilled_tokens": pf_toks,
                "prefill_ms": round(dt_ms, 2),
                "engine_reused": pf.get("reused", 0),
                "chunk_align": ca,
                "images_ready": images_ready,
                "images_preencoded_now": newly_encoded,
                "error": pf.get("error"),
            }
        finally:
            self._op_lock.release()
