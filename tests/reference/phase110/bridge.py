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
    global WORK, SPEC, HOST, gate, pipeline, output, rows, cases
    p = argparse.ArgumentParser()
    p.add_argument('--build', type=Path, required=True)
    p.add_argument('--spec', type=Path, required=True)
    args = p.parse_args()
    HOST, SPEC = args.build.resolve(), args.spec.resolve()
    WORK = HOST/'phase110-replay'
    if any(WORK.is_relative_to(src) for src in (ROOT, SPEC)):
        raise ValueError('use a separate scratch directory')
    WORK.mkdir(exist_ok=True)
    os.chdir(WORK)
    sys.path.insert(0, str(SPEC))
    import base110
    # Path constants point at the original read-only evidence. Redirect only
    # the destination used by the original put(), dump() and table() functions.
    base110.B = WORK
    import gate110 as gate, pipeline110 as pipeline, parity110
    lean_dir = SPEC.parent/'lean-4.36.0-windows'
    os.environ.update(LEAN_PATH=str(SPEC), LEAN_SYSROOT=str(lean_dir), LEAN_NUM_THREADS='1',
                      TEMP=str(WORK), TMP=str(WORK))
    for name in ['mac110.json', 'admission110.csv']:
        shutil.copyfile(SPEC/name, WORK/name)
    rows = parity110.fixtures()
    cases = ''.join(' '.join(map(str, key))+'\n' for key in rows).encode()
    (WORK/'fixtures110.txt').write_bytes(cases)
    (WORK/'python.tsv').write_bytes(''.join(
        f'{i}\t{key[0]}\t{n}\n' for i, (key, n) in enumerate(rows.items())).encode())
    with contextlib.redirect_stdout(io.StringIO()):
        pipeline.main()
    output = command(HOST/'replay110.exe').strip()
    command(lean_dir/'bin/lean.exe', '-j1', '-M1050', '--run', SPEC/'Replay110.lean')


class Bridge(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(len(rows), 29759)
        self.assertTrue(cases == (SPEC/'fixtures110.txt').read_bytes())
        expected = (WORK/'python.tsv').read_bytes()
        for f in (WORK/'msvc.tsv', WORK/'lean.tsv', SPEC/'python.tsv'):
            self.assertTrue(expected == f.read_bytes(), f.name)

    def test_timeline(self):
        expected = (WORK/'events110.txt').read_bytes()
        self.assertEqual(len(expected.splitlines()), 1832)
        self.assertEqual(len({x.split()[0] for x in expected.splitlines()}), 64)
        for f in (WORK/'msvc_events.txt', WORK/'lean_events.txt', SPEC/'events110.txt'):
            self.assertTrue(expected == f.read_bytes(), f.name)
        self.assertEqual((WORK/'python.tsv').stat().st_size+len(expected), 590206)
        self.assertEqual(len(expected.splitlines())+len(rows), 31591)

    def test_reference_reduction(self):
        self.assertEqual(output, '5120 3944 245760')

    def test_gate(self):
        with contextlib.redirect_stdout(io.StringIO()):
            gate.selftest()
        results = json.loads((WORK/'gate_checks.json').read_text(encoding='utf8'))
        self.assertEqual([results[k] for k in ('accepted','mutated','rejected','false_accept')],
                         [89,545,545,0])
        self.assertTrue(gate.verify(gate.load_packet(SPEC/'positive110.json')))

    def test_contract_goals(self):
        for route, ns, jobs, limit in [('causal',27700946,35,30000000), ('sealed',23802008,25,25000000)]:
            events = pipeline.run(pipeline.jobs(4194304, route, 7000000000, 24000000000, 250000))
            self.assertEqual(len(events), jobs)
            self.assertEqual(events[-1]['ce'], ns)
            self.assertLessEqual(ns, limit)
            self.assertEqual(sum(x['disk'] for x in events), 163831808)
            self.assertEqual(sum(x['dma'] for x in events), 160553728)
            self.assertEqual([x['layer'] for x in events if x['kind'] in ('page','both')],
                             list(range(3,40,4)))
            anchor = gate.measurements()['r70'][-1]
            rates = tuple(pipeline.nsec(anchor['qd32_'+k+'_ms']) for k in ('initial','demand','h2d'))
            slow = pipeline.run(pipeline.jobs(4194304, route, 0, 0, 250000, rates))
            self.assertGreater(slow[-1]['ce'], limit)

    def test_sass_parser_rejects_faults(self):
        sys.path.insert(0, str(ROOT/'tools'))
        from compile_only import audit
        log = ("Compiling entry function 'scatter_initial_110' for 'sm_120'\n"
               "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\nUsed 14 registers")
        sass = "code for sm_120 scatter_initial_110 LDG STG"
        res = "arch = sm_120 scatter_initial_110 REG:14 STACK:0 LOCAL:0"
        self.assertEqual(audit(120, log, sass, res)['registers'], 14)
        for token in ('stack frame', 'spill loads', 'spill stores'):
            with self.assertRaises(RuntimeError):
                audit(120, log.replace('0 bytes '+token,'4 bytes '+token), sass, res)
        for token in ('LDL', 'STL'):
            with self.assertRaises(RuntimeError):
                audit(120, log, sass+' '+token+'.64', res)
        for token in ('STACK:0', 'LOCAL:0', 'REG:14', 'sm_120'):
            with self.assertRaises(RuntimeError):
                audit(120, log, sass, res.replace(token, ''))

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
    print('PARITY_OK rows=31591 arithmetic=29759 events=1832 traces=64 bytes=590206')
    print('GATE_OK controls=89/89 rejections=545/545 false_accept=0')
    print('REFERENCE_OK words=5120/5120 negative_diffs=3944 stale_rejected=245760')
