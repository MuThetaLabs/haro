# SPDX-License-Identifier: Apache-2.0
"""Run the original reference gates and independently compare native output bytes."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest


def configure():
    parser = argparse.ArgumentParser()
    for name in ('build', 'spec'):
        parser.add_argument('--'+name, required=True, type=Path)
    args = parser.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '-1':
        raise RuntimeError('CPU-only verification requires CUDA_VISIBLE_DEVICES=-1')
    return args.spec.resolve(strict=True), args.build.resolve(strict=True)


def run(exe, *args):
    subprocess.run([str(exe), *args], cwd=work, check=True, timeout=300)


class Phase113A(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Keep the reference scripts and reports read-only. Their globals
        # normally point to the reference directory, including on import.
        for arch in (75, 86, 89, 120):
            for ext in ('log', 'res', 'sass'):
                name = f'sm_{arch}.{ext}'
                shutil.copyfile(spec/name, work/name)
        for name in ('P113ATheorems.lean', 'Replay113A.lean'):
            shutil.copyfile(spec/name, work/name)
        co.checks()
        st.tests()
        vi.tests()

    def test_original_fixtures(self):
        for name in ('wire113a.csv', 'vision113a.csv', 'ring_controls.csv'):
            self.assertTrue((spec/name).read_bytes() == (work/name).read_bytes(), name)

    def test_reference_gate(self):
        gate.test()
        result = json.loads((work/'gate113a.json').read_text('utf8'))
        self.assertEqual([result[k] for k in ('positive', 'faults', 'rejected', 'escaped')],
                         [167, 1992, 1992, 0])
        self.assertEqual(result['status'], 'PASS')

    def test_replay(self):
        rows = parity.fixtures()
        self.assertEqual(len(rows), 49656)
        self.assertEqual({k[0] for k in rows}, set(range(23)))
        body = ''.join(' '.join(map(str,k))+'\n' for k in rows).encode('ascii')
        self.assertTrue(body == (spec/'fixtures113A.txt').read_bytes())
        (work/'fixtures113A.txt').write_bytes(body)
        py = ''.join(f'{j}\t{k[0]}\t{v}\n' for j,(k,v) in enumerate(rows.items())).encode('ascii')
        (work/'python.tsv').write_bytes(py)
        run(build/'replay113a.exe')
        run(lean, '-j1', '-M1050', '-o', 'P113ATheorems.olean', 'P113ATheorems.lean')
        run(lean, '-j1', '-M1050', '--run', 'Replay113A.lean')
        for folder in (spec, work):
            for name in ('python.tsv', 'lean.tsv', 'msvc.tsv'):
                data = (folder/name).read_bytes()
                self.assertTrue(data == py, name+' byte mismatch')
        print(f'{len(rows)} rows, {len(py)} bytes per replay, zero differences')

    def packets(self, records, expected):
        (work/'packets.in').write_bytes(records)
        run(build/'packets113a.exe')
        actual = (work/'packets.out').read_bytes()
        self.assertEqual(len(expected), len(actual))
        self.assertTrue(expected == actual, 'packet stream differs')

    def test_page_wire_decode_and_fp32(self):
        source, expected = bytearray(), bytearray()
        frames = words = raw_bytes = 0
        for row in base.readcsv('wire113a.csv'):
            b, w, mode = [int(row[k]) for k in ('bits','fixture_span_bits','mode')]
            n = 64 if b == 16 else 2048
            raw = bytearray(co.synth(b,n,w))
            if b != 16:
                for i,value in enumerate((0,1,3,511,1023,1024,1025,31743)):
                    struct.pack_into('<H',raw,i*co.group_bytes(b),value)
            elif mode == 2:
                for i,value in enumerate((0,1,127,128,0x7f7f,0x8001,0x80ff,0xff7f)):
                    struct.pack_into('<H',raw,2*i,value)
            packet = co.encode(bytes(raw),b,(4,1,1),mode==2)
            self.assertEqual(packet[5],mode)
            decoded = co.decode(packet,b,(4,1,1,n),mode==2)
            if mode != 2:
                self.assertEqual(raw,decoded)
            result = expansion.reference(b,decoded) if mode else decoded
            source.extend(struct.pack('<II',b,mode)+raw)
            expected.extend(packet+decoded+result)
            frames += 1
            if mode:
                words += len(result)//4
            else:
                raw_bytes += len(result)
        self.packets(source,expected)
        reference = json.loads((spec/'expansion113a.json').read_text('utf8'))
        self.assertEqual([frames,words,raw_bytes],[reference[x] for x in ('frames','words','raw_bytes')])
        print(f'{frames} pages, {words} FP32 words, {raw_bytes} raw bytes')

    def test_client_protocol(self):
        source, expected = bytearray(), bytearray()
        for codec in (18,7):
            def add(ids, slot, why):
                expected.extend(st.frame(ids,codec,slot,why,13,9,0))
                source.extend(struct.pack('<8I',0,codec,slot,13,9,0,why,len(ids)))
                source.extend(struct.pack('<%dI'%len(ids),*ids))
            for slot in range(32):
                add(list(range(slot+1)),slot,0)
                add([],slot,4)
                add([127,128,16383,16384,st.V-1],slot,1)
            for lo in range(0,st.V,st.LIMIT):
                ids = list(range(lo,min(st.V,lo+st.LIMIT)))
                add(ids,0,3 if len(ids)==st.LIMIT else 1)
        self.packets(source,expected)


if __name__ == '__main__':
    spec, build = configure()
    work = Path(tempfile.mkdtemp(prefix='phase113a-',dir=build))
    sys.path.insert(0,str(spec))
    import base113a as base
    base.B = base.T = work
    os.chdir(work)
    import tools113a as tools
    tools.K = spec.parent/'lean-4.36.0-windows/bin'
    lean = tools.K/'lean.exe'
    os.environ.update(LEAN_SYSROOT=str(tools.K.parent), LEAN_PATH=str(work),
                      TEMP=str(work), TMP=str(work), LEAN_NUM_THREADS='1')
    import codec113a as co
    import stream113a as st
    import vision113a as vi
    import gate113a as gate
    import parity113a as parity
    import expansion113a as expansion
    unittest.main(argv=[sys.argv[0]],verbosity=2)
