"""Offline native object generation and SASS inspection. No CUDA runtime calls."""
from pathlib import Path
import argparse
import json
import os
import re
import subprocess

ROOT = Path(__file__).resolve().parents[4]


def check(ok, label):
    if not ok:
        raise RuntimeError(label)


def audit(arch, log, sass, resources):
    entries = re.findall(r"Compiling entry function '([^']+)' for 'sm_(\d+)'", log)
    frames = re.findall(r'(\d+) bytes stack frame,\s*(\d+) bytes spill stores,\s*(\d+) bytes spill loads', log)
    registers = re.findall(r'Used (\d+) registers', log)
    check(len(entries) == len(frames) == len(registers) == 1, 'missing kernel evidence')
    name, sm = entries[0]
    check('scatter_initial_110' in name and int(sm) == arch and name in sass and name in resources, 'architecture or function')
    check(re.search(r'code for sm_'+str(arch)+r'\b', sass) and 'LDG' in sass and 'STG' in sass, 'incomplete disassembly')
    stack, stores, loads = map(int, frames[0])
    ldl, stl = [len(re.findall(r'\b'+op+r'\b', sass)) for op in ('LDL', 'STL')]
    check(not any((stack, stores, loads, ldl, stl)), 'local traffic')
    check(0 < int(registers[0]) <= 64 and re.search(r'\bSTACK:0\b', resources)
          and re.search(r'\bLOCAL:0\b', resources) and f'arch = sm_{arch}' in resources
          and re.search(r'\bREG:'+registers[0]+r'\b',resources), 'resource limit')
    return dict(sm=arch, registers=int(registers[0]), stack=stack, spill_stores=stores,
                spill_loads=loads, LDL=ldl, STL=stl)


def main():
    p = argparse.ArgumentParser()
    for name in ('sdk', 'tools', 'out', 'report'):
        p.add_argument('--'+name, type=Path, required=True)
    a = p.parse_args()
    check(os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU-only environment required')
    a.out.mkdir(exist_ok=True, parents=True)
    nvcc = a.sdk / 'bin/nvcc.exe'
    cu = a.tools / 'cuobjdump.exe'
    os.environ['PATH'] = os.pathsep.join([str(cu.parent), str(nvcc.parent), os.environ['PATH']])
    os.environ['TEMP'] = os.environ['TMP'] = str(a.out.resolve())

    def run(name, *args):
        r = subprocess.run(list(map(str, args)), cwd=a.out, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        text = r.stdout.decode('utf8', 'replace')
        (a.out / name).write_text(text, encoding='utf8')
        check(r.returncode == 0, name+' '+text[-600:])
        return text

    rows = []
    for sm in (75, 86, 89, 120):
        prefix = 'sm_'+str(sm)
        args = [nvcc, '--threads', '1', '--use-local-env', '-arch='+prefix, '-std=c++17',
                '-Xcompiler=/EHsc,/MT,/O2,/MP1', '-I', ROOT/'include', '-I', a.sdk/'include',
                '-I', a.sdk/'include/cccl', '--ptxas-options=-v', ROOT/'src/pipelined_harow100.cu']
        obj = prefix+'.obj'
        log = run(prefix+'.log', *args, '-c', '-o', obj)
        # Inspect the image embedded in the native object.
        binary = obj
        sass = run(prefix+'.sass', cu, '--dump-sass', binary)
        res = run(prefix+'.res', cu, '--dump-resource-usage', binary)
        rows.append(audit(sm, log, sass, res))
        print(rows[-1], flush=True)
    a.report.write_text(json.dumps(dict(compile_only=True, gpu_calls=0, weights_hashed=False,
        binaries_hashed=False, caches_hashed=False, kernel='scatter_initial_110', arches=rows),
        indent=2)+'\n', encoding='utf8')


if __name__ == '__main__':
    main()
