#pragma once
// (laptop-haro-): which path a part [a, b) of a prompt is read through - the verify windows (the decode
// kernels, S tokens at a time) or the batched prefill.  The two paths give different floating-point results for the
// same tokens, so two arms that are compared token for token must make the same choice for the same part.
//
// root cause (runs\laptop-haro- -convcache-live-r2, gate L5): HARO_CKPT_REREAD turned the windows off for
// EVERY part of EVERY request (`no_short`).  A cold request's assistant header (4 tokens after the turn boundary) and a
// next turn's new message (31 tokens) were read batched in the reread arm and through the windows in the cache arm, so
// the reference differed from the cache on all 6 requests - including the cold first request, which restores nothing.
// The restored checkpoint itself was exact: the cache arm's restored branch (req3) equals the off arm's cold read of the
// same prompt at 32K, 64K and 256K (top-20 logprobs and answers identical).
//
// one rule for every arm.  A part is read through the windows when it is at most --short-read tokens long (the
// caller still refuses them for picture rows), with or without HARO_CKPT_REREAD.  The re-read's prefix [0, reread_to)
// is a part of its own (a cut), so it gets the choice the read that saved the checkpoint made for the same part, and
// every part after the checkpoint gets the choice a restored read makes.  HARO_CKPT_REREAD now changes one thing
// only: [0, reread_to) is read again instead of restored.
#include <cstdint>

namespace haro::program {

// true: read [a, b) through the verify windows.  short_read: the request's --short-read (0 = never).
inline bool prompt_part_windows_ok(int64_t a, int64_t b, int64_t short_read) {
    return b > a && b - a <= short_read;
}

// 's rule, kept for the host test's root-cause check only (the engine no longer calls it).
inline bool prompt_part_windows_ok_r16(int64_t a, int64_t b, int64_t short_read, bool ckpt_reread_env) {
    return !ckpt_reread_env && b - a <= short_read;
}

}  // namespace haro::program
