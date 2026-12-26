#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Read an offline ptxas log and cuobjdump listing. Never load a device."""
import argparse
import json
import math
import re
from pathlib import Path

# Match the longer name first. A kernel must appear in both independent inputs.
GROUPS = ("q8_tile_exact16", "q8_tile", "pack_x", "v095k3run",
          "v095_kv6_exactILb1E", "v095_kv6_exactILb0E", "gdn_rec_kh_kernelILb1E",
          "gdn_chunk_prep_kernelILb1E", "gdn_chunk_scan_kernelILb1E", "gdn_tree_log_kernel", "tree_stage",
          "self_input_kernel", "self_group_kernel", "self_top1_plan_kernel",
          "self_cache_kernelILb0E", "self_cache_kernelILb1E", "self_combine_kernel",
          "splat_pr_stage_prefill_spill_kernel",
          "splat_pr_gather_pcie_kernel")
GROUPS += ("mih1_compact_silu",) + tuple(
    f"mih1_compact_{op}ILi{bits}E" for op in ("gu", "down") for bits in (4, 5, 6))
INT = {"q8_tile_exact16", "q8_tile", "v095k3run"}
HALF = {"v095_kv6_exactILb1E", "v095_kv6_exactILb0E"}
SPILL = re.compile(r"(\d+) bytes spill stores,\s*(\d+) bytes spill loads")
LOCAL = re.compile(r"\b(?:LDL|STL)(?=[.\s;]|$)")
IDENT = re.compile(r"Function\s*:\s*(\S+)")
ENTRY = re.compile(r"""(?:Compiling entry function|Function properties for)\s+['"]?([^'"\s]+)""")
WARN = re.compile(r"""in function\s+['"]([^'"]+)""")
# Only the pre-existing prefill/fused specialization from moe_fused_iq.cu.
OLD = re.compile(r"(?:4haro7prefill5fused\w*13native_kernelIL[iuj]42E|"
                 r"haro::prefill::fused::.*\bnative_kernel<42[,>])")


def family(name):
    return next((g for g in GROUPS if g in name), None)


def check(build, listing):
    counters, found, tensor, symbols = set(), set(), set(), set()
    errors, legacy = [], []
    name, arch = "", False
    records = functions = instructions = locals_ = 0

    def issue(sym, why):
        if sym and not family(sym) and "v095" not in sym and OLD.search(sym):
            legacy.append({"symbol": sym, "record": why})
        else:
            errors.append((sym or "<unattributed>") + " " + why)

    for line in build:
        if re.search(r"\bsm_86\b", line):
            arch = True
        if "Compiling entry function" in line and re.search(r"\bsm_(?!86\b)\d+", line):
            errors.append("wrong build architecture")
        if re.search(r"(?:ptxas|nvcc)\s+(?:fatal|error)\b", line, re.I):
            errors.append(line.strip())
        entry = ENTRY.search(line)
        if entry:
            name = entry[1]
        if "registers are spilled" in line.lower():
            m = WARN.search(line)
            issue(m[1] if m else "", line.strip())
            # Some ptxas versions append byte counts to the warning. Those
            # belong to the quoted symbol, never the pending properties block.
            continue
        m = SPILL.search(line)
        if m:
            records += 1
            if name:
                counters.add(name)
            if any(map(int, m.groups())):
                issue(name, line.strip())
            name = ""  # never carry a prior exception into an unattributed record
        elif "bytes spill" in line:
            errors.append("unparsed spill counter " + line.strip())
    if not arch or not records:
        errors.append("missing sm_86 build or spill counters")

    sm86, name, group = False, "", None
    for line in listing:
        a = re.search(r"(?:arch\s*=\s*|code for )(sm_\w+)", line)
        if a:
            name, group = "", None
            if a[1] == "sm_86":
                sm86 = True
            else:
                errors.append("wrong SASS architecture " + a[1])
        m = IDENT.search(line)
        if m:
            functions += 1
            name = m[1]
            group = family(name)
        if not re.search(r"/\*[0-9a-fA-F]+\*/", line):
            continue
        instructions += 1
        if group:
            found.add(group)
            symbols.add(name)
            if (group in INT and re.search(r"\bIMMA[.\s]", line)) or (
                    group in HALF and re.search(r"\bHMMA[.\s]", line)):
                tensor.add(name)
        if LOCAL.search(line):
            old = len(errors)
            issue(name, line.strip())
            locals_ += len(errors) - old
    missing = sorted(set(GROUPS) - found)
    absent = sorted(symbols - counters)
    no_code = sorted(s for s in counters-symbols if family(s))
    no_tensor = sorted(s for s in symbols-tensor if family(s) in INT | HALF)
    ok = sm86 and not (errors or missing or absent or no_code or no_tensor)
    return ok, {"sm86": sm86, "ptxas_records": records, "functions": functions,
                "instructions": instructions, "ldl_stl": locals_, "legacy_spills": legacy,
                "phase_symbols": len(symbols), "families": sorted(found), "missing_kernels": missing,
                "missing_ptxas": absent, "missing_sass": no_code, "missing_tensor_ops": no_tensor,
                "errors": errors}


# Itanium spellings from NVCC. Each GU and Down variant needs independent
# compiler counters and machine instructions. Do not count incidental LOP3s
# (AND/OR/XOR) as a bit selector. Operand permutations may permute the LUT.
M5_PROJECT = ({f"mih5_projectILb{d}ELi{m}ELb0EE" for d in (0, 1) for m in (1, 4, 8, 16)} |
              {f"mih5_projectILb0ELi{m}ELb1EE" for m in (8, 16)})
M5_EXPECT = M5_PROJECT | {"mih5_prepareILb0ELb0EE", "mih5_prepareILb1ELb0EE",
                         "mih5_prepareILb0ELb1EE", "mih5_gate", "mih5_wide_map"}
M5_PROJECT |= {s.replace("mih5_", "mih5_compact_") for s in M5_PROJECT}
M5_EXPECT |= {s.replace("mih5_", "mih5_compact_") for s in M5_EXPECT if s != "mih5_wide_map"}
# Count both last-arrival modes and both prefill down tiles independently.
# Limits are physical registers per thread and static bytes per block.
M5_V2 = {
    "mih5_v2_prepare": (48, 21*1024),
    "mih5_v2_guILb0EE": (64, 22*1024),
    "mih5_v2_guILb1EE": (64, 22*1024),
    "mih5_v2_prepare_down": (64, 22*1024),
    "mih5_v2_down": (64, 6*1024),
    "mih5_v2_prefill_gu": (64, 32*1024),
    "mih5_v2_prefill_downILi2EE": (48, 6*1024),
    "mih5_v2_prefill_downILi8EE": (64, 22*1024),
}
M5_V2_PROJECT = {s for s in M5_V2 if "prepare" not in s}
M5_PROJECT |= M5_V2_PROJECT
M5_EXPECT |= set(M5_V2)
M5_V3 = {
    "mih5_v3_prepare": (64, 12*1024),
    "mih5_v3_activate": (64, 12*1024),
    "mih5_v3_probe": (64, 12*1024),
}
M5_TC, M5_H2 = set(), set()
for mode, regs, kib in ((2, 48, 12), (8, 56, 12), (10, 56, 12), (16, 64, 16)):
    for down in (0, 1):
        label = f"mih5_v3_projectILi{mode}ELb{down}EE"
        M5_V3[label] = regs, kib*1024
        if mode != 2:
            M5_TC.add(label)
        if mode in (2, 10):
            M5_H2.add(label)
M5_V3_MUX = M5_TC | M5_H2 | {"mih5_v3_probe"}
M5_LITERAL = M5_V2_PROJECT | M5_V3_MUX
M5_BUDGET = dict(M5_V2, **M5_V3)
M5_EXPECT |= set(M5_V3)
M5_PROJECT |= M5_V3_MUX
M5_V4 = {"mih5_v4_prepare": (64, 10240), "mih5_v4_activate": (64, 4096),
         "mih5_v4_basis_probe": (64, 10240)}
M5_FAST, M5_ASYNC = set(), set()
for down in (0, 1):
    M5_V4[f"mih5_v4_rank_onlyILb{down}EE"] = 64, 16384
    for q, size in ((8, 18560), (16, 26752), (32, 27264)):
        for pipeline in (0, 1):
            label = f"mih5_v4_projectILi{q}ELb{down}ELb{pipeline}EE"
            M5_V4[label] = 64, size
            M5_FAST.add(label)
            if pipeline:
                M5_ASYNC.add(label)
M5_COMPACT = {}
for q, slots, size in ((8, 2, 14464), (8, 1, 11552), (16, 1, 14784)):
    for down in (0, 1):
        for pipeline in (0, 1):
            label = f"mih5_v4_compactILi{q}ELi{slots}ELb{down}ELb{pipeline}EE"
            M5_V4[label] = 64, size
            M5_COMPACT[label] = size
            M5_FAST.add(label)
            if pipeline:
                M5_ASYNC.add(label)
M5_V4_MUX = M5_FAST | {s for s in M5_V4 if "rank_only" in s}
M5_TC |= M5_V4_MUX
M5_LITERAL |= M5_V4_MUX
M5_PROJECT |= M5_V4_MUX
M5_BUDGET.update(M5_V4)
M5_EXPECT.update(M5_V4)
M5_LABELS = sorted(M5_EXPECT, key=len, reverse=True)
M5_MUX = re.compile(r"\bLOP3\.LUT\b[^;]*?\b0x(?:e4|ca|d8|ac|b8|e2)\b", re.I)


def check_mih5(build, listing, arch="sm_86", ptx=None, baseline=None):
    """Audit only the MIH5 runtime in a single-architecture linked image."""
    def kind(s):
        return next((g for g in M5_LABELS if g in s), None)

    def scope(sym):
        # The other translation unit has lookalikes in haro::kernels::mih.
        return "4haro7kernels4mih5" in sym and "mih5_" in sym

    def budget(label):
        regs, smem = M5_BUDGET[label]
        if arch == "sm_120" and label in M5_V3 and label in M5_TC:
            regs = 64
        return regs, smem

    ldsm, ldgsts, prmt = set(), set(), set()
    fast_label = None
    in_unpack = False
    sgxt = []
    compiled, counters, code, mux = set(), set(), set(), set()
    errors, targets, images = [], set(), set()
    resources, sass_e4 = {}, set()
    hmma, packed = set(), set()
    current = ""
    name = ""
    for line in build:
        if re.search(r"(?:ptxas|nvcc)\s+(?:fatal|error)\b", line, re.I):
            errors.append(line.strip())
        match = ENTRY.search(line)
        if match:
            current = name = match[1]
            if scope(name):
                compiled.add(name)
                targets.update(re.findall(r"\bsm_\w+", line))
        if scope(current) and "Used " in line:
            label = kind(current)
            regs = re.search(r"Used\s+(\d+)\s+registers", line)
            smem = re.search(r"(\d+)\s+bytes smem", line)
            if label not in M5_EXPECT or not regs or (label in M5_BUDGET and not smem):
                errors.append("incomplete MIH5 resources " + current)
            else:
                used = int(regs[1]), int(smem[1]) if smem else 0
                resources[current] = used
                if label in M5_COMPACT and used[1] != M5_COMPACT[label]:
                    errors.append(f"{label} expected exactly {M5_COMPACT[label]} bytes smem, got {used[1]}")
                if not 0 < used[0] <= 64:
                    errors.append(f"{label} outside 1..64 registers: {used[0]}")
                if label in M5_BUDGET and any(n <= 0 or n > limit for n, limit in zip(used, budget(label))):
                    errors.append(f"{label} register/smem budget {used} exceeds {budget(label)}")
        if scope(current) and re.search(r"\b[1-9]\d* bytes (?:stack frame|lmem)", line):
            errors.append("MIH5 local storage " + current)
        if "registers are spilled" in line.lower():
            match = WARN.search(line)
            if not match or scope(match[1]):
                errors.append(line.strip())
            continue
        if "bytes spill" in line:
            if not name or scope(name):
                record = SPILL.search(line)
                if not name or not record or any(map(int, record.groups())):
                    errors.append(name + " " + line.strip())
                if name:
                    counters.add(name)
            name = ""

    name = ""
    local = 0
    for line in listing:
        match = re.search(r"(?:arch\s*=\s*|code for )(sm_\w+)", line)
        if match:
            images.add(match[1])
            name = ""
        match = IDENT.search(line)
        if match:
            name = match[1]
            fast_label = kind(name) if scope(name) else None
            in_unpack = False
        if not scope(name) or not re.search(r"/\*[0-9a-fA-F]+\*/", line):
            continue
        code.add(name)
        if fast_label in M5_FAST:
            if re.search(r"\bLDSM\b", line):
                ldsm.add(name)
            if re.search(r"\bLDGSTS\b", line):
                ldgsts.add(name)
            if re.search(r"\bPRMT\b", line):
                prmt.add(name)
            # The rank epilogue can legitimately sign-extend coefficients.
            # Only reject extracts in an unpack-to-MMA region.
            if M5_MUX.search(line) or re.search(r"\b(?:PRMT|LDSM)\b", line):
                in_unpack = True
            if in_unpack and re.search(r"\bSGXT\b", line):
                sgxt.append(name + " " + line.strip())
            if re.search(r"\bHMMA\b", line):
                in_unpack = False
        if re.search(r"\bHMMA\.16816\.F32\b", line):
            hmma.add(name)
        if re.search(r"\b(?:HFMA2|HMUL2)\b", line):
            packed.add(name)
        if LOCAL.search(line):
            local += 1
            errors.append(name + " " + line.strip())
        if M5_MUX.search(line):
            mux.add(name)
            if re.search(r"\bLOP3\.LUT\b[^;]*?\b0xe4\b", line, re.I):
                sass_e4.add(name)

    if targets != {arch} or images != {arch}:
        errors.append(f"expected {arch}, ptxas={sorted(targets)}, SASS={sorted(images)}")
    errors.extend("dynamic SGXT in K16 " + item for item in sgxt)
    for sym in code:
        if kind(sym) in M5_FAST:
            if sym not in ldsm:
                errors.append("missing LDSM " + sym)
            if sym not in prmt:
                errors.append("missing PRMT " + sym)
            if kind(sym) in M5_ASYNC and sym not in ldgsts:
                errors.append("missing LDGSTS " + sym)
        if kind(sym) in M5_TC and sym not in hmma:
            errors.append("missing HMMA.16816.F32 " + sym)
        if kind(sym) in M5_H2 and sym not in packed:
            errors.append("missing packed half arithmetic " + sym)
        if sym not in resources:
            errors.append("missing MIH5 resource record " + sym)
    # SASS can permute operands. The optional matching PTX must still
    # contain the exact immediate in every v2/v3/v4 projection entry.
    literal = set()
    if ptx is None:
        if any(kind(sym) in M5_V4 for sym in code):
            errors.append("v4 requires the matching --mih5-ptx file")
        for sym in code - sass_e4:
            if kind(sym) in M5_LITERAL:
                errors.append("need matching --mih5-ptx for permuted SASS mux " + sym)
    else:
        entry = None
        ptx_targets = set()
        for line in ptx:
            line = line.split("//", 1)[0]
            ptx_targets.update(re.findall(r"\.target\s+(sm_\w+)", line))
            m = re.search(r"\.entry\s+([^\s(]+)", line)
            if m:
                entry = kind(m[1]) if scope(m[1]) else None
            if entry in M5_LITERAL and re.search(r"\blop3\.b32\b[^;]*,\s*0xe4\s*;", line, re.I):
                literal.add(entry)
            if line.startswith("}"):
                entry = None
        if ptx_targets != {arch}:
            errors.append("missing or wrong PTX target " + str(sorted(ptx_targets)))
        if literal != M5_LITERAL:
            errors.append("missing PTX 0xe4 in " + str(sorted(M5_LITERAL - literal)))
    for sym in (compiled | code):
        if "mih5_v4_" in sym and kind(sym) not in M5_V4:
            errors.append("unbudgeted v4 entry " + sym)
        if "mih5_v3_" in sym and kind(sym) not in M5_V3:
            errors.append("unbudgeted v3 entry " + sym)
    missing = sorted(M5_EXPECT - {kind(s) for s in code})
    absent = sorted((compiled | code) - counters)
    no_code = sorted(compiled - code)
    no_mux = sorted(s for s in code - mux if kind(s) in M5_PROJECT)
    comparison = {}
    if baseline is not None:
        # Compiler TU hashes need not match. The full specialization label,
        # architecture, register and static shared allocation must match.
        old = {}
        entries = set()
        prev = None
        for line in baseline:
            hit = ENTRY.search(line)
            if hit:
                prev = kind(hit[1]) if scope(hit[1]) else None
                if prev and "Compiling entry function" in line:
                    if f"'{arch}'" not in line or prev in entries:
                        errors.append("wrong or duplicate baseline architecture " + prev)
                    entries.add(prev)
            if prev and "Used " in line:
                reg = re.search(r"Used\s+(\d+)\s+registers", line)
                mem = re.search(r"(\d+)\s+bytes smem", line)
                if prev in old or not reg or (prev in M5_BUDGET and not mem):
                    errors.append("bad baseline resource record " + prev)
                else:
                    old[prev] = int(reg[1]), int(mem[1]) if mem else 0
                prev = None
        new = {kind(sym): pair for sym, pair in resources.items()}
        if (len(M5_EXPECT) != 77 or len(resources) != 77 or len(code) != 77 or
                entries != M5_EXPECT or set(new) != M5_EXPECT or set(old) != M5_EXPECT or ptx is None):
            errors.append("strict v4.2 comparison needs 77 matched entries and PTX")
        for key in sorted(set(old) & set(new)):
            before, after = old[key], new[key]
            comparison[key] = (before, after)
            if after[0] > before[0] or after[1] != before[1]:
                errors.append(f"{key} v4.1 register growth or SMEM change {before} -> {after}")
    ok = not (errors or missing or absent or no_code or no_mux)
    return ok, {"arch": arch, "kernels": len(code), "ldl_stl": local,
                "v41_comparison": comparison,
                "max_registers": max((r[0] for r in resources.values()), default=0),
            "compact_registers_smem": {k:v for k,v in resources.items() if kind(k) in M5_COMPACT},
            "v4_registers_smem": {k: v for k, v in resources.items() if "mih5_v4_" in k},
                "v4_ldsm": sorted(ldsm), "v4_ldgsts": sorted(ldgsts), "v4_prmt": sorted(prmt),
                "v4_hmma": sorted(s for s in hmma if kind(s) in M5_V4),
                "v4_k16_sgxt": sgxt,
                "v4_ptx_e4": sorted(literal & M5_V4_MUX) if ptx is not None else "NOT_RUN",
                "v3_hmma": sorted(s for s in hmma if kind(s) in M5_V3), "v3_half2": sorted(packed),
                "v3_registers_smem": {k: v for k, v in resources.items() if "mih5_v3_" in k},
                "v3_ptx_e4": sorted(literal & M5_V3_MUX) if ptx is not None else "NOT_RUN",
                "v2_ptx_e4": sorted(literal & M5_V2_PROJECT) if ptx is not None else "NOT_RUN",
                "v2_registers_smem": {k: v for k, v in resources.items() if "mih5_v2_" in k},
                "mux_kernels": sorted(mux), "missing_mux": no_mux,
                "missing_kernels": missing, "missing_ptxas": absent,
                "missing_sass": no_code, "errors": errors}


NUMERIC_MODES = ("v3_tc8", "v3_thin", "v3_hybrid", "v3_pf_tc16",
                 "v4_tc8", "v4_pf_tc16", "v4_pf_tc32", "v4_batch8", "v4_batch16")
V41_ROWS = {"v41_batch48": (31,32,33,39,40,47,48), "v41_batch64": (49,63,64),
            "v41_compact_q8": (), "v41_compact_q8_s1": (), "v41_compact_pf_tc16": (),
            "v41_compact_batch48": (31,32,33,39,40,47,48)}
NUMBER = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[Ee][+-]?[0-9]+)?"
ROW = re.compile(r"(v(?:[34]|41)_\w+) K=(8|16) indices=2048 rank=64 coordinates=([1-9]\d*) nonfinite=0 "
                 rf"max_abs_half_ref=({NUMBER}) max_abs_fp32_v2=({NUMBER})")


def numeric_checks(lines):
    seen = set()
    for raw in lines:
        if not raw.strip():
            continue
        match = ROW.fullmatch(raw.strip())
        if not match or (match[1] not in NUMERIC_MODES and match[1] not in V41_ROWS):
            raise ValueError("malformed MIH5 numeric gate: " + raw.strip())
        mode, k, coords, half, ref = match.groups()
        expected = sum(V41_ROWS.get(mode) or (1, 2, 3, 6, 8, 9, 12, 16, 17, 24, 32))
        if "_pf_" in mode:
            expected += 193 + 1024
        if (mode, k) in seen or int(coords) != expected*8*2048:
            raise ValueError("duplicate or incomplete MIH5 measurements")
        if not float(half) < 1e-4 or not math.isfinite(float(ref)):
            raise ValueError("MIH5 numeric threshold")
        seen.add((mode, k))
    old = {(name,k) for name in NUMERIC_MODES for k in ("8","16")}
    new = {(name,k) for name in V41_ROWS for k in ("8","16")}
    if seen not in (old,new,old | new):
        raise ValueError("missing MIH5 measurements")
    return len(seen)


def self_test_mih5():
    seen = 0
    for arch in ("sm_86", "sm_89", "sm_120"):
        log, asm, ptx = [], ["arch = " + arch], [".target " + arch]
        positions = []
        for label in sorted(M5_EXPECT):
            sym = "_ZN4haro7kernels4mih512_GLOBAL__N_1" + str(len(label.split("I")[0])) + label + "v"
            log.extend([f"ptxas info : Compiling entry function '{sym}' for '{arch}'",
                        "ptxas info : Function properties for " + sym,
                        " 0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads"])
            if label in M5_BUDGET:
                log.append(f"ptxas info : Used 42 registers, {M5_COMPACT.get(label,4096)} bytes smem")
            else:
                log.append("ptxas info : Used 42 registers, 472 bytes cmem[0]")
            if label in M5_LITERAL:
                ptx.extend([".visible .entry " + sym + "()", "lop3.b32 r0, r1, r2, r3, 0xe4;", "}"])
            op = "LOP3.LUT R0, R1, R2, R3, 0xe4, !PT" if label in M5_PROJECT else "MOV R0, R1"
            asm.extend(["Function : " + sym, f"/*0010*/ {op} ;"])
            positions.append(len(asm))
            if label in M5_FAST:
                asm.extend(["/*0014*/ PRMT R3,R2,0x4440,RZ ;","/*0018*/ LDSM.16.M88.4 R4,[R9] ;"])
            if label in M5_ASYNC:
                asm.append("/*001c*/ LDGSTS.E.BYPASS.128 [R4], [R6.64] ;")
            if label in M5_TC:
                asm.append("/*0020*/ HMMA.16816.F32 R0, R4, R8, R0 ;")
            if label in M5_H2:
                asm.append("/*0030*/ HFMA2 R0, R1, R2, R3 ;")

        def expect(b, s, expected, text=ptx):
            nonlocal seen
            seen += 1
            ok, why = check_mih5(b, s, arch, text)
            if ok != expected:
                raise RuntimeError(f"MIH5 parser fixture {seen} failed {why}")

        expect(log, asm, True)
        for prev, expected in [(log, True), (log[4:], False),
                               ([s.replace("42 registers", "41 registers") for s in log], False),
                               ([s.replace("4096 bytes smem", "4080 bytes smem") for s in log], False),
                               ([s.replace(arch, "sm_75") for s in log], False)]:
            seen += 1
            if check_mih5(log, asm, arch, ptx, prev)[0] != expected:
                raise RuntimeError(f"v4.2 baseline fixture {seen} failed")
        for size in set(M5_COMPACT.values()):
            for delta in (-16,16):
                expect([x.replace(f"{size} bytes smem",f"{size+delta} bytes smem") for x in log], asm, False)
        expect(log, asm+["Function : _ZN4haro7kernels3mih20mih5_grp_down_kernel","/*0010*/ LDL.64 R0,[R1] ;"], True)
        for i, line in enumerate(asm):
            if "PRMT " in line:
                expect(log, asm[:i]+["/*0013*/ SGXT.U32 R3,R7,R8 ;"]+asm[i:], False)
        for opcode in ("HMMA.16816.F32", "HFMA2", "LDSM.", "LDGSTS.", "PRMT "):
            for i, line in enumerate(asm):
                if opcode in line:
                    expect(log, asm[:i]+asm[i+1:], False)
        expect(log, [x.replace("HFMA2", "HMUL2") for x in asm], True)
        for i, line in enumerate(log):
            if "Compiling entry" in line:
                bad = log.copy()
                bad[i+3] = bad[i+3].replace("42 registers", "65 registers")
                expect(bad, asm, False)
                bad[i+3] = log[i+3]
                bad[i+2] = bad[i+2].replace("0 bytes stack", "8 bytes stack")
                expect(bad, asm, False)
        expect(log, asm + ["arch = sm_75"], False)
        expect(log[:-1], asm, False)
        expect(log, asm[:-2], False)
        expect(log, [x.replace("0xe4", "0x96") for x in asm], False)
        expect(log, [x.replace("LOP3.LUT", "MOV") for x in asm], False)
        expect(log + [f"ptxas warning : Registers are spilled to local memory in function '{sym}'"], asm, False)
        expect(log, asm, False, [s.replace("0xe4", "0xca") for s in ptx])
        expect(log, asm, False, ptx[:-3])
        expect(log, asm, False, [".target sm_75"] + ptx[1:])
        expect(log, asm, False, None)
        swapped = [x.replace("0xe4", "0xca") for x in asm]
        expect(log, swapped, False, None)
        expect(log, swapped, True, ptx)
        expect([s.replace("42 registers", "65 registers") for s in log], asm, False)
        expect([s.replace("4096 bytes", "32769 bytes") for s in log], asm, False)
        expect([s for s in log if "Used" not in s], asm, False)
        for j, off in enumerate(i for i,x in enumerate(log) if "bytes spill" in x):
            bad = log.copy()
            bad[off] = "0 bytes spill stores, 8 bytes spill loads"
            expect(bad, asm, False)
            for op in ("LDL", "STL"):
                i = positions[j]
                expect(log, asm[:i] + [f"/*0020*/ {op}.64 R2, [R3] ;"] + asm[i:], False)
    rows = [f"{mode} K={k} indices=2048 rank=64 coordinates={(130+(1217 if '_pf_' in mode else 0))*16384} "
            "nonfinite=0 max_abs_half_ref=1.2e-7 max_abs_fp32_v2=0.002"
            for mode in NUMERIC_MODES for k in (8,16)]
    extra = [f"{mode} K={k} indices=2048 rank=64 coordinates={n*16384} "
             "nonfinite=0 max_abs_half_ref=1.2e-7 max_abs_fp32_v2=0.002"
             for mode,n in zip(V41_ROWS,(270,176,130,130,1347,270)) for k in (8,16)]
    assert numeric_checks(rows)==18 and numeric_checks(extra)==12 and numeric_checks(rows+extra)==30
    seen += 3
    for bad in (extra[:-1], rows+extra[-1:], extra*2, rows[:-1], rows + rows[:1], *([rows[0].replace(a,b)]+rows[1:] for a,b in
            (("nonfinite=0","nonfinite=1"), ("1.2e-7","1e-4"), ("1.2e-7","NaN"),
             ("0.002","Inf"), ("0.002","1e999"), ("rank=64","rank=63"), ("K=8","K=9")))):
        try:
            numeric_checks(bad)
        except ValueError:
            seen += 1
        else:
            raise RuntimeError("accepted invalid numeric receipt")
    print(f"{seen} MIH5 parser fixtures passed. No device code examined.")


def self_test():
    def props(sym, n=0):
        return ["ptxas info : Function properties for " + sym,
                f"  0 bytes stack frame, {n} bytes spill stores, 0 bytes spill loads"]

    log, asm = ["target sm_86"], ["arch = sm_86"]
    for g in GROUPS:
        op = "IMMA" if g in INT else "HMMA" if g in HALF else "MOV"
        log += props("_Z"+g)
        asm.extend(["Function : _Z"+g, f"/*0010*/ {op}.16832 R4, R8, R12, R16 ;"])
    seen = 0

    def expect(b, s, expected, count=0):
        nonlocal seen
        seen += 1
        ok, evidence = check(b, s)
        if ok != expected or len(evidence["legacy_spills"]) != count:
            raise RuntimeError(f"parser fixture {seen} failed {evidence}")

    legacy = "_ZN4haro7prefill5fused12_GLOBAL__N_113native_kernelILi42ELb1EEv"
    local = "/*0030*/ STL.64 [R8], R2 ;"
    warning = f"ptxas warning : Registers are spilled to local memory in function '{legacy}'"
    expect(log, asm, True)
    expect([], asm, False)
    expect(log, [], False)
    expect(log, asm[:-2], False)
    expect(log[:-2], asm, False)
    expect(log, asm+["arch = sm_89"], False)
    expect(log+props(legacy, 8)+[warning], asm+["Function : "+legacy, local], True, 3)
    inline = warning + ", 8 bytes spill stores, 4 bytes spill loads"
    expect(log+[inline]+props(legacy, 8), asm, True, 2)
    expect(log+[inline.replace(legacy, "_Zq8_tile")], asm, False)
    expect(log+[props("_Zq8_tile")[0],inline,props("_Zq8_tile",4)[1]], asm, False, 1)
    expect(log+props(legacy, 8)+["0 bytes spill stores, 4 bytes spill loads"], asm, False, 1)
    expect(log+props(legacy.replace("42E", "41E"), 4), asm, False)
    expect(log+props("_Znative_kernelILi42E", 4), asm, False)
    expect(log+["ptxas fatal : failed"], asm, False)
    expect(log+[warning.replace(legacy, "_Zq8_tile")], asm, False)
    expect(log, [x.replace("IMMA", "MOV") for x in asm], False)
    expect(log, [x.replace("HMMA", "MOV") for x in asm], False)
    for g in GROUPS:
        expect(log+props("_Z"+g, 4), asm, False)
        for op in ("LDL", "STL"):
            expect(log, asm+["Function : _Z"+g, local.replace("STL", op)], False)
    print(f"{seen} parser fixtures passed. No device code examined.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("build", type=Path, nargs="?")
    p.add_argument("sass", type=Path, nargs="?")
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--mih5", action="store_true", help="require baseline, compact, v2, v3 and v4 kernels")
    p.add_argument("--mih5-check-log", type=Path, help="check all 18 ordered-output numeric records")
    p.add_argument("--mih5-baseline", type=Path, help="require all 77 matched v4.1 register and SMEM budgets")
    p.add_argument("--mih5-ptx", type=Path, help="also check literal 0xe4 in emitted v2/v3/v4 PTX")
    p.add_argument("--arch", choices=("sm_86", "sm_89", "sm_120"), default="sm_86")
    a = p.parse_args()
    if a.mih5_baseline and not (a.mih5 and a.mih5_ptx):
        p.error("--mih5-baseline requires --mih5 and --mih5-ptx")
    if a.mih5_ptx and not a.mih5:
        p.error("--mih5-ptx requires --mih5")
    if not a.mih5 and a.arch != "sm_86":
        p.error("--arch other than sm_86 requires --mih5")
    if a.self_test:
        self_test_mih5() if a.mih5 else self_test()
        return 0
    if a.mih5_check_log:
        if not a.mih5:
            p.error("--mih5-check-log requires --mih5")
        try:
            with a.mih5_check_log.open() as check_log:
                count = numeric_checks(check_log)
        except ValueError as exc:
            p.error(str(exc))
        if not a.build and not a.sass:
            print(json.dumps({"pass": True, "records": count}))
            return 0
    if not a.build or not a.sass:
        p.error("supply build.log and server.sass")
    with a.build.open(errors="replace") as b, a.sass.open(errors="replace") as s:
        if a.mih5_ptx:
            with a.mih5_ptx.open(errors="replace") as pt:
                prev = a.mih5_baseline.read_text(errors="replace").splitlines() if a.mih5_baseline else None
                ok, evidence = check_mih5(b, s, a.arch, pt, prev)
        else:
            ok, evidence = check_mih5(b, s, a.arch) if a.mih5 else check(b, s)
    print(json.dumps({"pass": ok, "evidence": evidence}))
    return int(not ok)


if __name__ == "__main__":
    raise SystemExit(main())
