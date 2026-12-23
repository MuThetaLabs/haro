"""Haro v13 r5 opt-in runtime upgrades:
  - Upgrade 2: Proven C>1 auto-defaults (strictly opt-in: --haro-auto-c-defaults 1 / HARO_AUTO_C_DEFAULTS=1).
  - Upgrade 3: Capped adaptive concurrency admission controller (--haro-adaptive-cap N / HARO_ADAPTIVE_CAP_MAX=N).
  - Upgrade 4: Micro-batched SSE writer, bounded gzip/zstd request decompression, and /v1/haro/tokens validator.

All features default to OFF (zero behavior or performance change when disabled).
"""
from __future__ import annotations

import contextlib
import gzip
import io
import os
import threading
import time
from typing import Any, Callable

try:
    import zstandard as _zstd  # type: ignore
except ImportError:  # pragma: no cover - optional runtime dependency
    _zstd = None


def _has_flag(args: list[str], flag: str) -> bool:
    return flag in args


def _get_flag_int(args: list[str], flag: str, default: int = 0) -> int:
    for i, tok in enumerate(args):
        if tok == flag and i + 1 < len(args):
            try:
                return int(args[i + 1])
            except (TypeError, ValueError):
                return default
    return default


def _set_flag(args: list[str], flag: str, value: str) -> list[str]:
    out: list[str] = []
    skip = False
    replaced = False
    for tok in args:
        if skip:
            skip = False
            continue
        if tok == flag:
            skip = True
            if not replaced:
                out.extend([flag, str(value)])
                replaced = True
            continue
        out.append(tok)
    if not replaced:
        out.extend([flag, str(value)])
    return out


def _env_int(env: dict[str, str], key: str, default: int = 0) -> int:
    raw = str(env.get(key, "")).strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(env: dict[str, str], key: str, default: bool = False) -> bool:
    raw = str(env.get(key, "")).strip().lower()
    if not raw:
        return default
    return raw in ("1", "true", "yes", "on")


def resolve_effective_c(cfg: dict[str, Any], args: list[str], cli_parallel: int | None = None) -> int:
    """Resolve effective configured concurrency C (>= 1)."""
    if cli_parallel is not None and int(cli_parallel) >= 1:
        return int(cli_parallel)
    par = cfg.get("parallel")
    if isinstance(par, int) and not isinstance(par, bool) and par >= 1:
        return int(par)
    for flag in ("--batch", "--parallel"):
        val = _get_flag_int(args, flag, 0)
        if val >= 1:
            return val
    return 1


def resolve_max_context(cfg: dict[str, Any], args: list[str]) -> int:
    mc = _get_flag_int(args, "--max-context", 0)
    if mc > 0:
        return mc
    raw = cfg.get("max_context")
    if isinstance(raw, int) and not isinstance(raw, bool) and raw > 0:
        return int(raw)
    return 0


def apply_auto_c_defaults(
    cfg: dict[str, Any],
    env: dict[str, str],
    args: list[str],
    *,
    enabled: bool | None = None,
    cli_parallel: int | None = None,
) -> tuple[dict[str, str], list[str], dict[str, Any]]:
    """Apply empirically proven C>1 / C==1 defaults when opted in.

    Default-OFF: when `enabled` is False (or None and neither cfg nor env enables it),
    returns shallow copies unchanged with `auto_c_defaults_applied=False`.
    """
    new_env = dict(env)
    new_args = list(args)
    if enabled is None:
        enabled = bool(cfg.get("haro_auto_c_defaults")) or _env_bool(new_env, "HARO_AUTO_C_DEFAULTS", False)
    eff_c = resolve_effective_c(cfg, new_args, cli_parallel=cli_parallel)
    max_ctx = resolve_max_context(cfg, new_args)
    existing_unbound = _get_flag_int(new_args, "--haro-unbound-splat-ctx", 0) or _env_int(new_env, "HARO_UNBOUND_SPLAT_CTX", 0)

    if not enabled:
        return new_env, new_args, {
            "auto_c_defaults_applied": False,
            "profile": "off",
            "effective_c": eff_c,
            "max_context": max_ctx,
            "unbound_splat_ctx": existing_unbound,
            "env_overrides": {},
        }

    overrides: dict[str, str] = {}
    if eff_c > 1:
        profile = "multi_stream"
        overrides["HARO_SPLAT_PAGES_VRAM"] = "0"
        overrides["HARO_SPLAT_COW_PAGES"] = "1"
        overrides["HARO_CASCADE_QSA"] = "1"
        overrides["HARO_BATCH_SPLAT_LANES"] = "1"
        overrides["HARO_BATCH_SLOT_RUNS"] = "1"
        overrides["HARO_BATCH_PREFILL_POLICY"] = "interleave"
        overrides["HARO_SUFFIX_AIMD"] = "off"
        if not _has_flag(new_args, "--host-kv-coda"):
            new_args = _set_flag(new_args, "--host-kv-coda", "auto")
        if not _has_flag(new_args, "--l2-evict-first"):
            new_args = _set_flag(new_args, "--l2-evict-first", "1")
        if max_ctx <= 266240:
            overrides["HARO_GDN_STATE_Q8"] = "1"
            overrides["HARO_GDN_STATE_BF16"] = "0"
        else:
            # >= 512K keeps BF16 GDN state to preserve 100% needle recall.
            overrides["HARO_GDN_STATE_Q8"] = "0"
            overrides["HARO_GDN_STATE_BF16"] = "1"
        # Haro v13 r6: r138 vs r139 proved PREFETCH=1 + WIDEM_64=1 doubled CoDA PCIe cut
        # (4.92x -> 10.34x) at C>=8; keep OFF on 2<=C<8 and keep SLOT_STATE_MIH=0 always.
        if eff_c >= 8:
            overrides["HARO_SPLAT_PREFETCH"] = "1"
            overrides["HARO_MIH_WIDEM_64"] = "1"
            cur_prefill = _get_flag_int(new_args, "--prefill", 0)
            if cur_prefill <= 0 or cur_prefill > 512:
                new_args = _set_flag(new_args, "--prefill", "512")
        else:
            overrides["HARO_SPLAT_PREFETCH"] = "0"
            overrides["HARO_MIH_WIDEM_64"] = "0"
        overrides["HARO_SLOT_STATE_MIH"] = "0"
        if "HARO_CROSS_STREAM_COALESCE" not in new_env:
            overrides["HARO_CROSS_STREAM_COALESCE"] = "0"
        if eff_c >= 16:
            cur_res = _get_flag_int(new_args, "--vram-reserve-mib", 0)
            if cur_res < 1024:
                new_args = _set_flag(new_args, "--vram-reserve-mib", "1024")
        target_unbound = 32768
    else:
        profile = "solo_turbo"
        overrides["HARO_GDN_STATE_Q8"] = "0"
        overrides["HARO_GDN_STATE_BF16"] = "1"
        target_unbound = 65536

    for k, v in overrides.items():
        new_env[k] = v

    if existing_unbound <= 0:
        new_env["HARO_UNBOUND_SPLAT_CTX"] = str(target_unbound)
        new_args = _set_flag(new_args, "--haro-unbound-splat-ctx", str(target_unbound))
        effective_unbound = target_unbound
    else:
        effective_unbound = existing_unbound

    return new_env, new_args, {
        "auto_c_defaults_applied": True,
        "profile": profile,
        "effective_c": eff_c,
        "max_context": max_ctx,
        "unbound_splat_ctx": effective_unbound,
        "env_overrides": dict(overrides),
    }


def recommend_safe_cap(vram_gb: float | None, max_context: int = 0) -> int:
    """Empirical safe concurrency cliff cap for adaptive admission control."""
    if vram_gb is not None and vram_gb <= 18.0:
        return 8
    if vram_gb is None or vram_gb <= 26.0:
        if max_context >= 1_000_000:
            return 4
        if max_context >= 500_000:
            return 8
        return 24
    if max_context >= 1_000_000:
        return 8
    if max_context >= 500_000:
        return 16
    return 32


class AdaptiveConcurrencyController:
    """Thread-safe bounded admission semaphore/queue for HTTP inference routes.

    Default-OFF when `cap_max <= 0` (`enabled=False`), acting as a zero-overhead no-op.
    """

    def __init__(self, cap_max: int = 0) -> None:
        self.cap_max = max(0, int(cap_max))
        self._cond = threading.Condition()
        self._active = 0
        self._queued = 0
        self._peak_active = 0
        self._total_admitted = 0
        self._total_queued_events = 0
        self._total_timeouts = 0

    @property
    def enabled(self) -> bool:
        return self.cap_max > 0

    def acquire(self, timeout: float | None = None) -> bool:
        if not self.enabled:
            return True
        deadline = (time.monotonic() + float(timeout)) if timeout is not None else None
        with self._cond:
            waited = False
            while self._active >= self.cap_max:
                if not waited:
                    self._queued += 1
                    self._total_queued_events += 1
                    waited = True
                if deadline is not None:
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        self._queued -= 1
                        self._total_timeouts += 1
                        return False
                    self._cond.wait(timeout=rem)
                else:
                    self._cond.wait()
            if waited:
                self._queued -= 1
            self._active += 1
            self._total_admitted += 1
            if self._active > self._peak_active:
                self._peak_active = self._active
            return True

    def release(self) -> None:
        if not self.enabled:
            return
        with self._cond:
            if self._active > 0:
                self._active -= 1
            self._cond.notify_all()

    @contextlib.contextmanager
    def slot(self, timeout: float | None = None):
        ok = self.acquire(timeout=timeout)
        if not ok:
            raise TimeoutError("adaptive concurrency wait timed out")
        try:
            yield
        finally:
            self.release()

    def status(self) -> dict[str, Any]:
        with self._cond:
            active = self._active
            queued = self._queued
            return {
                "adaptive_concurrency_enabled": self.enabled,
                "adaptive_cap_max": self.cap_max,
                "active_streams": active,
                "queued_streams": queued,
                "solo_turbo_active": bool(active == 1 and queued == 0),
                "peak_active_streams": self._peak_active,
                "total_admitted": self._total_admitted,
                "total_queued_events": self._total_queued_events,
                "total_timeouts": self._total_timeouts,
            }


class SseMicroBatcher:
    """Opt-in SSE chunk coalescer (default batch_tokens=0 = immediate token-by-token parity).

    Flushes whenever `count >= batch_tokens`, elapsed time since first buffered event >= `max_delay_s`
    (default 50 ms), or `flush()`/`finish()` is called (e.g. finish_reason, usage, keep-alive, [DONE]).
    """

    def __init__(
        self,
        write_fn: Callable[[bytes], Any],
        flush_fn: Callable[[], Any],
        *,
        batch_tokens: int = 0,
        max_delay_s: float = 0.050,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._write = write_fn
        self._flush = flush_fn
        self.batch_tokens = max(0, int(batch_tokens))
        self.max_delay_s = max(0.001, float(max_delay_s))
        self._clock = clock
        self._buf: list[bytes] = []
        self._first_ts: float | None = None
        self.write_calls = 0
        self.flush_calls = 0
        self.events_seen = 0

    def emit(self, payload: bytes, *, force_flush: bool = False) -> None:
        self.events_seen += 1
        if self.batch_tokens <= 0:
            self._write(payload)
            self._flush()
            self.write_calls += 1
            self.flush_calls += 1
            return
        now = self._clock()
        if self._first_ts is None:
            self._first_ts = now
        self._buf.append(payload)
        if force_flush or len(self._buf) >= self.batch_tokens or (now - self._first_ts) >= self.max_delay_s:
            self.flush()

    def flush(self) -> None:
        if not self._buf:
            return
        blob = b"".join(self._buf)
        self._buf.clear()
        self._first_ts = None
        self._write(blob)
        self._flush()
        self.write_calls += 1
        self.flush_calls += 1

    def finish(self) -> None:
        self.flush()


class UnsupportedEncodingError(ValueError):
    """Raised when Content-Encoding is unsupported or optional decoder is missing."""


def zstd_available() -> bool:
    return _zstd is not None


def decompress_request_body(raw: bytes, content_encoding: str | None, max_bytes: int) -> bytes:
    """Decompress gzip or zstd HTTP request body with bounded output cap against zip bombs."""
    enc = (content_encoding or "").strip().lower()
    if not enc or enc == "identity":
        return raw
    cap = max(1, int(max_bytes))
    if enc in ("gzip", "x-gzip"):
        try:
            with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gf:
                out = gf.read(cap + 1)
        except OSError as exc:
            raise ValueError(f"invalid gzip request body: {exc}") from exc
        if len(out) > cap:
            raise ValueError(f"decompressed gzip body exceeds {cap} byte limit")
        return out
    if enc == "zstd":
        if _zstd is None:
            raise UnsupportedEncodingError(
                "Content-Encoding: zstd requested but optional 'zstandard' package is not installed"
            )
        try:
            dctx = _zstd.ZstdDecompressor()
            out = dctx.decompress(raw, max_output_size=cap + 1)
        except Exception as exc:
            raise ValueError(f"invalid zstd request body: {exc}") from exc
        if len(out) > cap:
            raise ValueError(f"decompressed zstd body exceeds {cap} byte limit")
        return out
    raise UnsupportedEncodingError(f"unsupported Content-Encoding: {enc!r}")


def validate_tokens_request(
    req: Any,
    *,
    max_context: int | None = None,
    n_vocab: int | None = None,
    default_max_tokens: int = 131072,
) -> tuple[list[int], int, dict[str, Any]]:
    """Validate POST /v1/haro/tokens payload carrying pre-tokenized int32 token_ids."""
    if not isinstance(req, dict):
        raise ValueError("request body must be a JSON object")
    raw_ids = req.get("token_ids")
    if not isinstance(raw_ids, list) or len(raw_ids) == 0:
        raise ValueError("'token_ids' must be a non-empty list of integers")
    ids: list[int] = []
    for idx, val in enumerate(raw_ids):
        if isinstance(val, bool) or not isinstance(val, int):
            raise ValueError(f"token_ids[{idx}] must be an integer, got {type(val).__name__}")
        if val < 0 or val > 0x7FFFFFFF:
            raise ValueError(f"token_ids[{idx}]={val} out of int32 non-negative range")
        if n_vocab is not None and val >= n_vocab:
            raise ValueError(f"token_ids[{idx}]={val} exceeds vocabulary size {n_vocab}")
        ids.append(val)
    if max_context is not None and max_context > 0 and len(ids) >= max_context:
        raise ValueError(f"prompt token_ids length {len(ids)} >= max_context {max_context}")
    raw_cap = req.get("max_completion_tokens")
    if raw_cap is None:
        raw_cap = req.get("max_tokens")
    if raw_cap is None or raw_cap == 0 or raw_cap == -1:
        max_new = int(default_max_tokens)
    else:
        if isinstance(raw_cap, bool) or not isinstance(raw_cap, int) or raw_cap < 1:
            raise ValueError("'max_tokens' must be a positive integer (or omitted/0 for default)")
        max_new = int(raw_cap)
    if max_context is not None and max_context > 0:
        room = max(1, int(max_context) - len(ids))
        max_new = min(max_new, room)
    norm_req = dict(req)
    norm_req.setdefault("model", "haro")
    return ids, max_new, norm_req
