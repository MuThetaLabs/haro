#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read MIH1 and GGUF directories only. Report the actual pair before selecting a CUDA path."""
import argparse
import collections
import json
import re
import struct
from pathlib import Path

TYPES = {0: "F32", 1: "F16", 8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
         16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 20: "IQ4_NL", 22: "IQ2_S", 30: "BF16"}
BLOCK_BYTES = {0: (1, 4), 1: (1, 2), 8: (32, 34), 12: (256, 144),
               13: (256, 176), 14: (256, 210), 30: (1, 2)}


def require(cond, message):
    if not cond:
        raise ValueError(message)


def pro_directory(path):
    size = path.stat().st_size
    with path.open("rb", buffering=0) as f:
        h = struct.unpack("<4s15I12Q", f.read(160))
        require(h[:3] == (b"MIH1", 1, 512) and h[4:15] ==
                (6, 0, 0, 0, 40, 256, 2048, 512, 128, 64, 3), "unexpected Pro base layout")
        require(h[16:22] == (size, 512, 2560, 3072, 12582912000, 1228800)
                and h[19] + h[20] == size, "invalid base extent")
        require(h[22:] == (0, 409600, 819200, 393216, 802816, 1212416), "unexpected code/scale offsets")
        f.seek(h[17])
        for i in range(h[8]):
            entry = struct.unpack("<IIQQ4Qff", f.read(64))
            require(entry[:4] == (i, 256, 3072 + i * 314572800, 314572800), f"bad layer {i}")
    return dict(file=path.name, flags=h[3], kv=h[4], code_kind=h[5], layers=h[8], experts=h[9],
                slab_bytes=h[20], expert_bytes=h[21], codes=h[22:25], scales=h[25:28])


def trunk_directory(path):
    # Bound metadata work even on corrupt files. Do not map or inspect tensor payloads.
    size = path.stat().st_size
    limit = min(size, 256 << 20)
    with path.open("rb") as f:
        def number(fmt):
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        def skip(tag, count=1):
            widths = (1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8)
            require(tag < len(widths) and count <= limit, "invalid metadata length")
            if tag == 9:
                require(count == 1, "nested arrays unsupported")
                subtype, n = number("<I"), number("<Q")
                require(subtype != 9, "nested arrays unsupported")
                skip(subtype, n)
            elif tag == 8:
                for _ in range(count):
                    n = number("<Q")
                    require(n <= limit - f.tell(), "oversize metadata string")
                    f.seek(n, 1)
            else:
                f.seek(widths[tag] * count, 1)
            require(f.tell() <= limit, "metadata beyond limit")

        magic, version, nt, nk = struct.unpack("<4sIQQ", f.read(24))
        require((magic, version) == (b"GGUF", 3) and max(nt, nk) < 1000000, "unsupported GGUF")
        for _ in range(nk):
            skip(8)
            skip(number("<I"))
        groups = collections.Counter()
        head = None
        for _ in range(nt):
            n = number("<Q")
            require(0 < n <= 4096, "invalid tensor name length")
            name = f.read(n).decode("utf-8")
            ndim = number("<I")
            require(0 < ndim <= 4, "invalid rank")
            dims = tuple(number("<Q") for _ in range(ndim))
            tag, off = number("<I"), number("<Q")
            kind = TYPES.get(tag, f"type_{tag}")
            require(f.tell() <= limit and off < size, "bad directory or tensor offset")
            groups[(re.sub(r"^blk\.\d+\.", "", name), dims, kind)] += 1
            if name == "output.weight":
                require(head is None and dims == (2048, 248320), "missing geometry or duplicate head")
                require(tag in BLOCK_BYTES, f"unrecognized output type {tag}")
                block, stride = BLOCK_BYTES[tag]
                head = dict(type=kind, shape=dims, bytes=dims[0] // block * dims[1] * stride)
                head_off = off
        require(head is not None and f.tell() + head_off + head["bytes"] <= size, "invalid output extent")
    return dict(file=path.name, count=nt, output=head, projections=[
        dict(name=name, shape=shape, type=kind, count=n)
        for (name, shape, kind), n in sorted(groups.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mih", type=Path, required=True)
    parser.add_argument("--native", type=Path, required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(dict(overlay=pro_directory(args.mih), trunk=trunk_directory(args.native),
                              raw_int4_row_scale_compatible=False), indent=2))
    except (ValueError, OSError, struct.error) as exc:
        parser.error(str(exc))
