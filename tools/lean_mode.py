# SPDX-License-Identifier: Apache-2.0
"""Offline, single-request Haro proof adapter. All paths are service-side."""
import argparse
import ctypes as C
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

LIMIT = 131072
OPS = ("constructor", "omega", "rfl", "exact h", "assumption", "decide")
PIN = ((0, 0, 9, 0, 0), (0, 0, 10, 0, 0), (0, 0, 11, 0, 0))
BOUNDS = (0, 1, 2, 3, 4, 7, 8, 16, 32, 64, 128, 256, 512, 2048, 65536, 131072)


def require(test, reason):
    if not test:
        raise ValueError(reason)


def encode(fields):
    require(type(fields) in (tuple, list) and len(fields) <= 4096, "field count")
    out = ["L2P1"]
    for row in fields:
        require(type(row) in (tuple, list) and len(row) == 5, "rule")
        require(all(type(x) is int and 0 <= x < m
                    for x, m in zip(row, (4, 16, 16, 4, 4))), "field domain")
        t, a, b, i, f = row
        n = t*4096 + a*256 + b*16 + i*4 + f
        out.extend(chr(97 + n//q % 26) for q in (676, 26, 1))
    return "".join(out) + "!"


def decode(packet):
    require(type(packet) is str and 5 <= len(packet) <= 12293 and
            packet[:4] == "L2P1" and packet[-1] == "!" and len(packet)%3 == 2, "frame")
    rows = []
    for i in range(4, len(packet)-1, 3):
        rank = 0
        for digit in packet[i:i+3]:
            require("a" <= digit <= "z", "alphabet")
            rank = 26*rank + ord(digit)-97
        require(rank < 16384, "unknown triple")
        rows.append((rank >> 12, rank >> 8 & 15, rank >> 4 & 15, rank >> 2 & 3, rank & 3))
    require(encode(rows) == packet, "canonical")
    return tuple(rows)


def authorize(fields, packet):
    require(fields and encode(fields) == packet, "pin")
    rows = decode(packet)
    for _, lo, hi, kind, _ in rows:
        a, b = BOUNDS[lo], BOUNDS[hi]
        require(a <= b and (not kind or (b > 0 if kind == 3 else a < b or a % 2 == kind-1)),
                "vacuous predicate")
    return rows


def choose_prompt(fields, prose, legend, render, count, *, installed=False, understands=False):
    """Price complete rendered messages. Never infer decoder competence from size."""
    plain = render(prose)
    if not understands:
        return plain
    wire = encode(fields)
    authorize(fields, wire)
    short = render(("" if installed else legend) + wire)
    return short if count(short) < count(plain) else plain


def unique(pairs):
    obj = dict(pairs)
    require(len(obj) == len(pairs), "duplicate field")
    return obj


def admission(path):
    data = Path(path).read_bytes()
    require(len(data) <= 1024, "plan size")
    doc = json.loads(data.decode("ascii"), object_pairs_hook=unique)
    expected = dict(format="LEAN112", schema="NAT64", prefix=262144, max_tokens=LIMIT,
                    device_undo=89565696, host_undo=545024, sequential=True,
                    private=True, f16_downconv=0)
    require(type(doc) is dict and doc.keys() == expected.keys() and
            all(type(doc[k]) is type(v) and (doc[k] == v if k != "prefix" else
                doc[k] in (65536, 131072, 262144, 524288, 1048576))
                for k, v in expected.items()), "unsupported private proof plan")
    return doc


def theorem(script):
    require(1 <= len(script) <= 32 and all(t in OPS for t in script), "tactic grammar")
    lo, a, b = (BOUNDS[x[2]] for x in authorize(PIN, encode(PIN)))
    lines = ["import Init", "set_option autoImplicit false", "set_option warningAsError true",
             "set_option maxHeartbeats 200000", "namespace W112",
             f"theorem bound (x : Nat) (h : x ≤ {lo}) : x ≤ {a} ∧ x ≤ {b} := by"]
    for i, t in enumerate(script):
        lines.extend([f'  trace "S{i}"', "  trace_state", "  "+t])
    lines.extend(['  all_goals trace "OPEN112"', '  done', '#print axioms bound', 'end W112'])
    return "\n".join(lines) + "\n"


def verify(root, scratch, script):
    """No candidate filesystem paths, source fragments, arbitrary imports or stale objects."""
    name = "Witness112"
    ext = ".exe" if os.name == "nt" else ""
    lean = root / "bin" / ("lean"+ext)
    checker = root / "bin" / ("leanchecker"+ext)
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        work = Path(tmp)
        env = {k:os.environ[k] for k in ("SystemRoot", "WINDIR") if k in os.environ}
        env.update(LEAN_PATH=tmp, LEAN_SYSROOT=str(root), LEAN_NUM_THREADS="1",
                   CUDA_VISIBLE_DEVICES="-1", TEMP=tmp, TMP=tmp, TMPDIR=tmp, HOME=tmp,
                   PATH=str(lean.parent))
        def invoke(*args):
            proc = subprocess.run(args, cwd=work, env=env, stdin=subprocess.DEVNULL,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  timeout=45, check=False)
            require(len(proc.stdout) <= 65536, "oversized diagnostic")
            return proc.returncode, proc.stdout.decode("utf8").replace("\r", "")
        rc, version = invoke(lean, "--version")
        require(not rc and re.search(r"version 4\.36\.0(?:[, )]|$)", version), "Lean version")
        src = name+".lean"
        (work/src).write_bytes(theorem(script).encode("utf8"))
        args = (lean, "-j1", "-M800", src)
        rc, text = invoke(*args)
        opened = sum(x.strip() == "OPEN112" for x in text.splitlines())
        if rc:
            if (rc == 1 and 0 < opened <= 2 and text.count("error:") == 1
                    and "unsolved goals" in text and "warning:" not in text):
                return 1, opened
            return 0, 0
        axioms = re.findall(r"^'W112\.bound' depends on axioms: \[([^\]]+)\]$", text, re.M)
        require(not opened and "error:" not in text and "warning:" not in text and
                len(axioms) == 1 and set(axioms[0].split(", ")) <=
                {"propext", "Classical.choice", "Quot.sound"}, "unverified closure")
        obj = name+".olean"
        require(not (work/obj).exists(), "stale object")
        rc, log = invoke(lean, "-j1", "-M800", "-o", obj, src)
        require(not rc and log == text and (work/obj).is_file(), "fresh build")
        rc, log = invoke(checker, "-v", name)
        require(not rc and "replaying "+name in log and "error:" not in log and
                "warning:" not in log, "kernel replay")
        return 2, 0


def library(path):
    lib = C.CDLL(str(path.resolve(strict=True)))
    u, p, s = C.c_uint64, C.c_void_p, C.c_char_p
    lib.lean112_open.argtypes = (u, u, u, s)
    lib.lean112_open.restype = p
    lib.lean112_mark.argtypes = (p,)
    lib.lean112_mark.restype = u
    lib.lean112_decide.argtypes = (p, s, u, C.c_int, C.c_uint)
    lib.lean112_decide.restype = C.c_int
    lib.lean112_release.argtypes = (p,)
    lib.lean112_release.restype = None
    return lib


def session(config, lib, root, scratch, stream):
    # The sampler supplies the inclusive raw count, including hidden/rejected IDs.
    req = lib.lean112_open(config["prefix"], config["device_undo"], config["host_undo"],
                           encode(PIN).encode("ascii"))
    require(req, "native admission")
    remaining, goals, script, trace = LIMIT, 1, [], []
    try:
        while remaining and goals and len(trace) < 32:
            line = stream.readline(4098)
            if not line:
                break
            grant = lib.lean112_mark(req)
            require(grant == min(remaining, 4096, 256+128*goals), "allowance")
            require(line.endswith(b"\n") and len(line) <= 4097, "unknown frame boundary")
            payload = json.loads(line.decode("utf8"), object_pairs_hook=unique)
            require(type(payload) is dict and type(payload.get("raw_tokens")) is int and
                    0 < payload["raw_tokens"] <= grant, "unknown or invalid sample count")
            tactic = payload.get("tactic")
            known = payload.keys() == {"tactic", "raw_tokens"} and tactic in OPS
            charge = payload["raw_tokens"] if known else grant
            outcome, left = verify(root, scratch, script+[tactic]) if known else (0, 0)
            actual = lib.lean112_decide(req, tactic.encode("ascii") if known else b"",
                                        charge, outcome, left)
            require(actual == outcome, "native rejection")
            remaining -= charge
            if actual:
                script.append(tactic)
                goals = left
            trace.append(dict(grant=grant, charge=charge, remaining=remaining,
                              goals=goals, outcome=actual))
            if actual == 2:
                return dict(accepted=True, proof=script, trace=trace)
        return dict(accepted=False, proof=[], trace=trace)
    finally:
        lib.lean112_release(req)


def main():
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--lean-mode", action="store_true", required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--lean-root", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    cfg = admission(os.environ["HARO_V12_PLAN"])
    result = session(cfg, library(args.library), args.lean_root.resolve(strict=True),
                     args.scratch.resolve(strict=True), sys.stdin.buffer)
    print(json.dumps(result))
    return 0 if result["accepted"] else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError, RecursionError):
        print('{"accepted":false,"proof":[],"aborted":true}')
        sys.exit(2)
