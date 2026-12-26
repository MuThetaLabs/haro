"""Audit the linked MIH7 entry points against the matching ptxas log."""
import json
import re
import sys
from pathlib import Path
from audit_mih6_sass import check, functions

def audit(log, sass):
    text = Path(log).read_text(encoding="utf-8", errors="replace")
    if "\0" in text[:200]:
        text = Path(log).read_text(encoding="utf-16")
    code = functions(sass, "mih7")
    props = re.findall(r"Function properties for (\S+)\s+(\d+) bytes stack frame, "
                       r"(\d+) bytes spill stores, (\d+) bytes spill loads\s+"
                       r"ptxas info\s*:\s*Used (\d+) registers([^\n]*)", text)
    result = {}
    seen = set()
    for symbol, stack, stores, loads, regs, tail in props:
        if "mih7" not in symbol:
            continue
        check(symbol in code and symbol not in seen, symbol)
        seen.add(symbol)
        body = code[symbol][0]
        base = re.search(r"mih7_(plan|grid|activate|fold|matrix|rotate|inverse|plain|stage|scatter|lookup|norm|mix|silu|gates)", symbol)[1]
        bits = re.findall(r"Lb([01])E", symbol)
        name = base + "".join(bits)
        sm = re.search(r"(\d+) bytes smem", tail)
        smem = int(sm[1]) if sm else 0
        local = [len(re.findall(r"\b"+op+r"\b", body)) for op in ("LDL","STL")]
        resources = [int(regs), smem, int(stack), int(stores), int(loads)] + local
        check(name not in result and 0 < int(regs) <= 64 and smem <= 14464 and
              not any(resources[2:]), (name, resources))
        if bits:
            check("HADD2" in body and "LOP3.LUT" in body, name)
            check(("HMMA.16816.F32" in body) == (bits[-1]=="1"), name)
        # Analytical limits, separate from measured device occupancy.
        cap = lambda kb: min(12, 65536//(128*((int(regs)+7)//8*8)), kb*1024//(1024+(smem+255)//256*256))
        result[name] = resources + [cap(64),cap(100)]
    expected = {"plan","activate","fold","inverse","rotate","matrix0","matrix1","grid00","grid01","grid10","grid11","plain","stage","scatter","lookup","norm","mix","silu","gates"}
    check(code.keys()==seen and result.keys()==expected, list(result))
    return dict(kernels=len(result),fields="regs smem stack stores loads LDL STL CTA64 CTA100",rows=result)

if __name__ == "__main__":
    print(json.dumps(audit(*sys.argv[1:]),sort_keys=True))
