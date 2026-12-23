"""Run from a host build. All generated cases, reports and replays stay out of the specification."""
import argparse
import contextlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parent
os.environ.update(CUDA_VISIBLE_DEVICES='-1', PYTHONDONTWRITEBYTECODE='1', OMP_NUM_THREADS='1',
                  OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', LEAN_NUM_THREADS='1')
sys.dont_write_bytecode = True


def command(*cmd):
    return subprocess.run([str(a) for a in cmd], cwd=WORK, capture_output=True,
                          text=True, encoding='utf8', errors='replace', check=True).stdout


def initialize():
    global WORK, SPEC, HOST, gate, shared, output, rows, cases
    p = argparse.ArgumentParser()
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--spec', type=Path, required=True)
    args = p.parse_args()
    HOST, SPEC = args.build.resolve(), args.spec.resolve()
    WORK = HOST/'phase111-replay'
    if any(WORK.is_relative_to(src) for src in (ROOT, SPEC)):
        raise ValueError('use a separate scratch directory')
    WORK.mkdir(exist_ok=True)
    os.chdir(WORK)
    sys.path.insert(0, str(SPEC))
    import base111
    # Path constants point at the original read-only evidence. Redirect only
    # the destination used by the original put(), dump() and table() functions.
    base111.B = WORK
    import gate111 as gate, shared111 as shared, parity111
    lean_dir = SPEC.parent/'lean-4.36.0-windows'
    os.environ.update(LEAN_PATH=str(SPEC), LEAN_SYSROOT=str(lean_dir), LEAN_NUM_THREADS='1',
                      TEMP=str(WORK), TMP=str(WORK))
    for name in [f'{key}111.csv' for key in ('capacity','prefetch','passes','token','device','joint','images','trace')]:
        shutil.copyfile(SPEC/name, WORK/name)
    rows = parity111.fixtures()
    cases = ''.join(' '.join(map(str, key))+'\n' for key in rows).encode()
    (WORK/'fixtures111.txt').write_bytes(cases)
    (WORK/'python.tsv').write_bytes(''.join(
        f'{i}\t{key[0]}\t{n}\n' for i, (key, n) in enumerate(rows.items())).encode())
    with contextlib.redirect_stdout(io.StringIO()):
        parity111.actual()
    output = command(HOST/'replay111.exe').strip()
    command(lean_dir/'bin/lean.exe', '-j1', '-M1050', '--run', SPEC/'Replay111.lean')


class Bridge(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(len(rows), 53091)
        self.assertTrue(cases == (SPEC/'fixtures111.txt').read_bytes())
        expected = (WORK/'python.tsv').read_bytes()
        for f in (WORK/'msvc.tsv', WORK/'lean.tsv', SPEC/'python.tsv'):
            self.assertTrue(expected == f.read_bytes(), f.name)

    def test_timeline(self):
        expected = (WORK/'python_events.txt').read_bytes()
        self.assertEqual(len(expected.splitlines()), 2000)
        self.assertEqual(len({x.split()[0] for x in expected.splitlines()}), 40)
        for f in (WORK/'msvc_events.txt', WORK/'lean_events.txt', SPEC/'python_events.txt'):
            self.assertTrue(expected == f.read_bytes(), f.name)
        self.assertEqual((WORK/'python.tsv').stat().st_size+len(expected), 829444)
        self.assertEqual(len(expected.splitlines())+len(rows), 55091)

    def test_reference_reduction(self):
        self.assertEqual(output, '53091 scalar cases, schedule replay done')
        self.assertTrue((WORK/'tasks111.txt').read_bytes() == (SPEC/'tasks111.txt').read_bytes())

    def test_gate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            gate.tests()
        results = json.loads((WORK/'gate_checks.json').read_text(encoding='utf8'))
        self.assertEqual([results[k] for k in ('accepted','mutated','rejected','false_accept')],
                         [164,616,616,0])
        self.assertTrue(gate.verify(gate.parse(SPEC/'positive111.json')))

    def test_directory(self):
        views = [shared.geom(n) for n in (262144,1048576,2097152,4194304)]
        self.assertEqual(sum(shared.pages(g) for g in views), 12160)
        self.assertEqual(views[-1]['arena'], 132972544)
        self.assertEqual(views[-1]['through'], 163831808)

    def test_metadata(self):
        data = shared.make_metadata()
        self.assertTrue(shared.parse(data, shared.K4))
        for pos in [0, 16, 32, 128, 511]+[512+64*i for i in range(40)]:
            wrong = bytearray(data)
            wrong[pos] ^= 1
            with self.assertRaises(ValueError):
                shared.parse(wrong, shared.K4)
        for n in (shared.K4+1, shared.K4-1):
            with self.assertRaises(ValueError):
                shared.parse(data, n)

    def test_sass_evidence(self):
        a = json.loads((ROOT/'sass_compile_audit.json').read_text(encoding='utf8'))
        self.assertTrue(a['compile_only'] and a['gpu_calls']==0)
        self.assertEqual([x['sm'] for x in a['arches']], [75,86,89,120])
        for x in a['arches']:
            self.assertTrue(0 < x['registers'] <= 64)
            self.assertFalse(any(x[k] for k in ('stack','spill_stores','spill_loads','LDL','STL')))


if __name__ == '__main__':
    initialize()
    result = unittest.main(argv=[sys.argv[0]], exit=False, verbosity=2)
    if not result.result.wasSuccessful():
        raise SystemExit(1)
    print('PARITY_OK rows=55091 arithmetic=53091 events=2000 traces=40 bytes=829444')
    print('GATE_OK controls=164/164 rejections=616/616 false_accept=0')
    print('REFERENCE_OK descriptors=12160 metadata_only=True')
