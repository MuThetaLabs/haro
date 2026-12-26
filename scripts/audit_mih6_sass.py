"""Check final linked MIH6 code, optionally compare instruction bytes to an offline build."""
import argparse
import json
import re
from pathlib import Path


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def functions(path, family):
    data = Path(path).read_text(encoding="utf-8", errors="replace")
    if "\x00" in data[:200]:
        data = Path(path).read_text(encoding="utf-16")
    result = {}
    for part in re.split(r"Function\s*:\s*", data)[1:]:
        name = part.split()[0]
        if family not in name:
            continue
        check(name not in result, "use one architecture per dump")
        words = re.findall(r"/\*\s*0x([0-9a-fA-F]{16})\s*\*/", part)
        check(len(words) and len(words) % 2 == 0, f"missing instruction bytes {name}")
        result[name] = (part, words)
    return result


def label(symbol):
    plan = re.search(r"mih6_ri556_planILi([34])ELb0ELb1E", symbol)
    if plan:
        return "tile_plan" + plan[1]
    tile = re.search(r"mih6_tile_projectILi([067])ELb([01])ELb([01])E", symbol)
    if tile:
        check(tile[1]=="0" or tile[3]=="0", "unexpected dense paired variant")
        variant = ("pair" if tile[3]=="1" else "solo") if tile[1]=="0" else "mix"+tile[1]
        return "tile_" + variant + ("_down" if tile[2]=="1" else "_gu")
    if "mih6_forest_copy" in symbol:return "forest_copy"
    if "mih6_forest_stamp" in symbol:
        return "forest_stamp"
    if re.search(r"mih6_ri556_planILi[34]ELb1E",symbol):
        return "forest_plan" + ("4" if "ILi4E" in symbol else "3")
    if re.search(r"mih6_ri556_workILi16ELb1ELi[67]ELb1E",symbol):
        return "forest_worker" + ("7" if "ELi7E" in symbol else "6")
    if re.search(r"mih6_(?:ri556_plan|resolve|select|plan|gather)ILi4E", symbol):
        return "ultra_" + label(symbol.replace("ILi4E","ILi3E",1))
    if "mih6_ri556_plan" in symbol:
        return "ri556_plan"
    variant = re.search(r"mih6_ri556_workILi(2|8|16)ELb([01])E", symbol)
    if variant:
        return ("ultra_" if "ELi7E" in symbol else "") + ("ri556_segment" if variant[2]=="1" else "ri556_dispatch") + "_q" + variant[1]
    m = re.search(r"mih6_(sparse|dense)ILi([3-7])E(?:Li(8|16)E)?(?:Lb([01])E)?", symbol)
    if m:
        return ("partial_" if m[4]=="1" else "") + f"{m[1]}_k{m[2]}" + (f"_q{m[3]}" if m[3] else "")
    return re.search(r"mih6_(plan|rotate|fold|resolve|select|wave_rotate|coverage|gather)", symbol)[1]


def audit(log, sass, baseline=None, family="mih6", require_partial=False, require_fused=False, require_ultra=False, require_tile=False):
    code = functions(sass, family)
    base = functions(baseline, family) if baseline else None
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    props = re.findall(r"Function properties for (\S+)\s+(\d+) bytes stack frame, "
                       r"(\d+) bytes spill stores, (\d+) bytes spill loads\s+"
                       r"ptxas info\s*:\s*Used (\d+) registers", text)
    stats = {}
    for name, stack, stores, loads, regs in props:
        if family not in name:
            continue
        check(name not in stats, f"duplicate ptxas function {name}")
        stats[name] = list(map(int, (regs, stack, stores, loads)))
    original = {"plan","rotate","fold"} | {f"{mode}_k{k}{q}" for k in range(3,7)
        for mode,q in (("sparse",""),("dense","_q8"),("dense","_q16"))}
    staged = {"resolve","select","wave_rotate","coverage","gather"} | {"partial_"+key for key in original if "_k" in key}
    if family=="mih6":
        expected = original | staged if len(code) != 15 or require_partial else original
        fused = {"ri556_plan"} | {f"ri556_{mode}_q{q}" for mode in ("segment","dispatch") for q in (2,8,16)}
        if require_fused or any("ri556" in key for key in code):
            expected |= fused
        if require_ultra or any("ultra_" in label(key) for key in code):
            expected |= {"ultra_"+key for key in fused | {"plan","resolve","gather","select"}}
            expected |= {key.replace("_k6","_k7") for key in original | staged if "_k6" in key}
        baseline557=expected.copy()
        if any("forest_stamp" in key or label(key).startswith("forest_") for key in code):
            expected |= {"forest_copy","forest_stamp","forest_plan3","forest_plan4","forest_worker6","forest_worker7"}
        baseline_w3=expected.copy()
        if require_tile or any("mih6_tile_project" in name for name in code):
            check(len(baseline_w3)==62, "missing Wave 3 controls")
            expected |= {"tile_plan3","tile_plan4"} | {f"tile_{v}_{d}" for v in ("solo","pair","mix6","mix7")
                                                     for d in ("gu","down")}
        check({label(name) for name in code} == expected, "incomplete MIH6 specialization set")
    check(len(code) == (len(expected) if family == "mih6" else 77) and code.keys() == stats.keys(),
          "missing entry, unrecognized ptxas format or mismatched symbols")
    if base is not None:
        if family == "mih6":
            required = original | staged if require_fused or len(base)!=15 else original
            if len(base)==39 or require_ultra:
                required |= fused
            if len(base)==56:
                required=baseline557
            if require_tile:
                check(len(base) in (62,72), "require complete Wave 3 or 2b baseline")
            if len(base)==62:
                required=baseline_w3
            if len(base)==72:
                required=expected
            check(len(base)==len(required) and {label(k) for k in base}==required, "incomplete decode baseline")
            base={label(k):v for k,v in base.items()}
        else:
            check(code.keys()==base.keys(), "different baseline entry set")
    rows = {}
    for name, (body, words) in code.items():
        key = label(name) if family == "mih6" else name
        if base is not None and key in base:
            check(words == base[key][1], f"instruction change {key}")
        check(key not in rows, f"duplicate specialization {key}")
        ldl, stl = (len(re.findall(r"\b" + op + r"\b", body)) for op in ("LDL", "STL"))
        entry = stats[name] + [ldl, stl]
        check(0 < entry[0] <= 64 and not any(entry[1:]), f"resource failure {key} {entry}")
        if key.removeprefix("partial_").startswith("dense"):
            check("HMMA.16816.F32" in body and "LDGSTS" in body, f"missing tensor/async code {key}")
        if key.removeprefix("partial_").startswith(("dense", "sparse")):
            check("LOP3.LUT" in body and "HADD2" in body, f"missing mixer {key}")
        if key.removeprefix("ultra_").startswith(("ri556_dispatch", "ri556_segment")):
            width = int(key.split("_q")[1])
            check("LOP3.LUT" in body and "HADD2" in body, f"missing fused mixer {key}")
            if width>2:
                check("HMMA.16816.F32" in body and "LDGSTS" in body, f"missing tensor/async code {key}")
            stats_line = text.split("Function properties for "+name,1)[1].split("Used ",1)[1].splitlines()[0]
            limits = {2:4800,8:28160,16:48640} if key.startswith("ultra_") else {2:4736,8:27136,16:47616}
            check(f"{limits[width]} bytes smem" in stats_line, f"shared bound {key}")
        if key.startswith("forest_worker"):
            check(all(s in body for s in ("HMMA.16816.F32","LDGSTS","LOP3.LUT","HADD2")),f"forest arithmetic {key}")
            smem=48640 if key.endswith("7") else 47616
            check(f"{smem} bytes smem" in text.split("Function properties for "+name,1)[1].split("Used ",1)[1].splitlines()[0],f"forest smem {key}")
        if key.startswith("tile_"):
            line = text.split("Function properties for "+name,1)[1].split("Used ",1)[1].splitlines()[0]
            shared = re.search(r"(\d+) bytes smem", line)
            size = int(shared[1]) if shared else 0
            if key.startswith("tile_plan"):
                check(size==1028, f"planner shared size {key}")
            else:
                check("LOP3.LUT" in body and "HADD2" in body and "SHFL" in body, f"tile arithmetic {key}")
                if key.startswith("tile_mix"):
                    check("HMMA.16816.F32" in body and "LDGSTS" in body, f"tile tensor/async {key}")
                    check(size==(13440 if "mix6" in key else 13952), f"tile shared size {key}")
                else:
                    check(not size and "BAR.SYNC" not in body, f"sparse staging or barrier {key}")
        rows[key] = entry
    return {"kernels": len(rows), "max_regs": max(v[0] for v in rows.values()),
            "baseline_equal": base is not None, "fields": "regs stack stores loads LDL STL", "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log")
    parser.add_argument("sass")
    parser.add_argument("--baseline")
    parser.add_argument("--require-tile",action="store_true")
    parser.add_argument("--require-ultra",action="store_true")
    parser.add_argument("--require-fused",action="store_true")
    parser.add_argument("--require-partial",action="store_true")
    parser.add_argument("--family", choices=["mih5", "mih6"], default="mih6")
    print(json.dumps(audit(**vars(parser.parse_args())), sort_keys=True))
