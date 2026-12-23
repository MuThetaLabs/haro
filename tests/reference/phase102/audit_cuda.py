"""Offline compiler and disassembler audit. No driver API or device query."""
from pathlib import Path
import argparse
import json
import os
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ARCH=(75,86,89,120)
KERNELS={"qsa_radix_topk":["h102_flat","h102_scores","h102_radix"]}


def need(condition,what):
    if not condition:
        raise RuntimeError(what)


def run(log,*command):
    with log.open("wb") as fp:
        res=subprocess.run([str(x) for x in command],cwd=log.parent,stdout=fp,
                           stderr=subprocess.STDOUT,timeout=120,check=False)
    txt=log.read_text(encoding="utf8",errors="replace")
    if res.returncode:
        print(txt[-1500:])
        raise RuntimeError(log.name)
    return txt


def parse(sm,names,log,sass,res):
    resources={fn:tuple(map(int,nums)) for fn,*nums in re.findall(
        r"Function\s+(\w+):\s+REG:(\d+) STACK:(\d+) SHARED:(\d+) LOCAL:(\d+)",res)}
    entries={fn:tuple(map(int,nums)) for fn,*nums in re.findall(
        r"Function properties for (\w+)\s+(\d+) bytes stack frame, (\d+) bytes spill stores, "
        r"(\d+) bytes spill loads.*?Used (\d+) registers",log,re.S)}
    blocks=dict(re.findall(r"Function\s*:\s*(\w+)(.*?)(?=\s*Function\s*:|\Z)",sass,re.S))
    need(set(entries)==set(resources)==set(blocks)==set(names),"incomplete kernel list")
    need(set(re.findall(r"for 'sm_(\d+)'",log))=={str(sm)} and
         re.search(r"\bsm_"+str(sm)+r"\b",sass),"mismatched architecture")
    out=[]
    for fn in names:
        stack,stores,loads,regs=entries[fn]
        reg_check,stack_check,shared,local=resources[fn]
        ldl,stl=[len(re.findall(r"\b"+op+r"\b",blocks[fn])) for op in ("LDL","STL")]
        opcodes=re.findall(r"(?m)^\s*/\*[a-fA-F0-9]+\*/\s*(?:@!?[\w.]+\s+)?([A-Z][A-Z0-9_.]*)",blocks[fn])
        other=sum(bool(re.match(r"(?:LDL|STL)|.*\.(?:LOCAL|LCL)\b",op)) for op in opcodes)-ldl-stl
        need(len(opcodes)>3 and other>=0,"SASS instruction parse")
        fma=sum(op.split(".")[0]=="FFMA" for op in opcodes)
        mult=sum(op.split(".")[0]=="FMUL" for op in opcodes)
        if fn=="h102_scores":
            need((fma,mult)==(12,4),"dot expression changed")
        need("EXIT" in blocks[fn] and 0<regs==reg_check<=64 and
             not any([stack,stack_check,stores,loads,local,ldl,stl,other]),f"resource gate {sm} {fn}")
        out.append(dict(sm=sm,kernel=fn,regs=regs,shared_B=shared,stack_B=stack,local_B=local,
                        spill_load_B=loads,spill_store_B=stores,LDL=ldl,STL=stl,local_other=other,FFMA=fma,FMUL=mult))
    return out


def audit(out,sdk=None,tools=None):
    if sdk:
        nvcc=sdk/"bin/nvcc.exe"
        dump=tools/"cuobjdump.exe"
        os.environ["PATH"]=os.pathsep.join([str(tools),str(nvcc.parent),os.environ["PATH"]])
        run(out/"version.log",nvcc,"--version")
    version=re.search(r"release [\d.]+, V[\d.]+",(out/"version.log").read_text())[0]
    rows=[]
    for sm in ARCH:
        for module,names in KERNELS.items():
            stem=out/f"{module}_sm{sm}"
            logs=[stem.with_suffix(x) for x in (".log",".sass",".res")]
            if sdk:
                obj=stem.with_suffix(".obj")
                run(logs[0],nvcc,"-c","--use-local-env","--threads","1",f"-arch=sm_{sm}",
                    "-std=c++17","--ftz=false","-Xptxas=-v,-warn-spills","-Xcompiler=/EHsc,/MT,/O2,/MP1",
                    "-I",ROOT/"include","-I",sdk/"include","-I",sdk/"include/cccl",
                    ROOT/f"src/{module}.cu","-o",obj)
                run(logs[1],dump,"--dump-sass",obj)
                run(logs[2],dump,"--dump-resource-usage",obj)
            data=parse(sm,names,*(x.read_text(encoding="utf8",errors="replace") for x in logs))
            rows.extend(data)
            print(sm,module,"regs",[r["regs"] for r in data],"spills=0 LDL=0 STL=0",flush=True)
    return dict(format=1,mode="compile_only",gpu_calls=0,compiler=version,arches=list(ARCH),
                nvcc="-c -std=c++17 --ftz=false -Xptxas=-v,-warn-spills",disassembly="cuobjdump --dump-sass",
                register_limit=64,kernels=rows,binaries_hashed=False)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--sdk",type=Path)
    ap.add_argument("--tools",type=Path)
    args=ap.parse_args()
    need(bool(args.sdk)==bool(args.tools),"specify toolkit and disassembler together")
    outdir=args.out.resolve(strict=True)
    need(not outdir.is_relative_to(ROOT),"use scratch for compiler output")
    os.environ.update(CUDA_VISIBLE_DEVICES="-1",OMP_NUM_THREADS="1")
    stats=audit(outdir,args.sdk,args.tools)
    if args.sdk:
        (outdir/"sass_compile_audit.json").write_text(json.dumps(stats,indent=2)+"\n",encoding="utf8")
    else:
        need(stats==json.loads((HERE/"sass_compile_audit.json").read_text()),"compiler report changed")
    print("SASS_OK",len(stats["kernels"]))
