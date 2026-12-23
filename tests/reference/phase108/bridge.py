# SPDX-License-Identifier: Apache-2.0
"""Replay the external two-frame Q26 controls through both released API paths."""
import argparse
import csv
import json
import math
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path


def grid(word):
    exponent = (word >> 7) & 255
    if not (word & 32767):
        return 0
    if not 101 <= exponent <= 132:
        raise ValueError("nonfinite or out of grid")
    scaled = ((128 + (word & 127)) << exponent)
    if scaled & ((1 << 108) - 1):
        raise ValueError("fractional Q26 unit")
    if (scaled >> 108) > (32 << 26):
        raise ValueError("scale exceeds MHA1 maximum")
    return (-1 if word & 32768 else 1) * (scaled >> 108)


def payload(symbols, bits):
    if len(symbols) != 128 or any(not 0 <= s < (1 << bits) for s in symbols):
        raise ValueError("symbol range")
    return sum(n << (bits * i) for i, n in enumerate(symbols)).to_bytes(16 * bits, "little")


class ScaleSearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        exe = cfg.out / ("test_mih_audio_search.exe" if os.name == "nt" else "test_mih_audio_search")
        path = cfg.spec / "samples108.txt"
        samples = [tuple(map(int, row.split())) for row in path.read_text().splitlines()]
        if len(samples) != 2000 or any(len(row) != 128 for row in samples):
            raise ValueError("source extent")
        cls.power = sum(x*x for row in samples for x in row)
        with tempfile.TemporaryDirectory(dir=cfg.out) as td:
            out = Path(td) / "replay.dat"
            pr = subprocess.run([exe, "--replay", path, out], check=True, timeout=120,
                                text=True, stdout=subprocess.PIPE, cwd=td)
            cls.ns = [int(v) for v in pr.stdout.split()]
            blob = memoryview(out.read_bytes())
        cls.records = []
        offset = 0
        for index in range(2000):
            packet, bits = index//2, (4, 10)[index%2]
            size = 64 + 32*bits
            frames = samples[2*packet] + samples[2*packet+1]
            pair = []
            for _ in range(2):
                raw = bytes(blob[offset:offset+size])
                words = struct.unpack_from("<256H", blob, offset+size)
                decoded = tuple(map(grid, words))
                if max(map(abs,decoded)) > (2 << 26):
                    raise ValueError("decoded Mel out of range")
                err = [abs(x-y) for x, y in zip(frames, decoded, strict=True)]
                pair.append((raw, decoded, sum(z*z for z in err), max(err)))
                offset += size+512
            cls.records.append((packet,bits,*pair))
        if offset != len(blob):
            raise ValueError("unexpected replay bytes")

    def test_wire_and_decoder(self):
        traces = (cfg.spec/"audio_trace108.txt").read_text().splitlines()
        words = (cfg.spec/"decoded108.txt").read_text().splitlines()
        self.assertEqual((len(traces),len(words)), (2000,4000))
        count = 0
        for i, (pkt,bits,prior,chosen) in enumerate(self.records):
            number,width,winner,sse,peak,*seq = map(int,traces[i].split())
            self.assertEqual((number,width,sse,peak,len(seq)),(pkt,bits,chosen[2],prior[3],258))
            raw = chosen[0]
            self.assertEqual(len(raw),64+32*bits)
            self.assertEqual(prior[0][:48],raw[:48])
            self.assertEqual(raw[52:64],bytes(12))
            if winner == 0:
                self.assertEqual(prior[0],raw)
            codes = b""
            for j in range(2):
                scale,*symbols = seq[129*j:129*(j+1)]
                self.assertEqual(grid(struct.unpack_from("<H",raw,48+2*j)[0]),scale)
                codes += payload(symbols,bits)
                self.assertEqual(chosen[1][128*j:128*(j+1)],tuple(map(int,words[2*i+j].split())))
                count += 128
            self.assertEqual(codes,raw[64:])
        self.assertEqual(count,512000)

    def test_packet_bounds(self):
        with (cfg.spec/"audio108.csv").open(encoding="utf-8-sig",newline="") as stream:
            for meta,(pkt,bits,a,b) in zip(csv.DictReader(stream),self.records,strict=True):
                self.assertEqual(tuple(int(meta[k]) for k in
                    ("packet","bits","before","after","old_max","new_max","bytes")),
                    (pkt,bits,a[2],b[2],a[3],b[3],len(a[0])))
                self.assertLessEqual(b[2],a[2])
                self.assertLessEqual(b[3],a[3])

    def test_rate_and_gain(self):
        measured = []
        expected = json.loads((cfg.spec/"audio108.json").read_text())
        self.assertEqual(len(expected),2)
        self.assertEqual(len(self.ns),4)
        for i,bits in enumerate((4,10)):
            rows = [(a,b) for _,k,a,b in self.records if k == bits]
            old = sum(a[2] for a,b in rows)
            new = sum(b[2] for a,b in rows)
            self.assertGreater(old**20,10*new**20)
            stats = dict(bits=bits,decoded_words=256*len(rows),decoder_word_diffs=0,signal=self.power,
                         before=old,after=new,before_db=round(10*math.log10(self.power/old),6),
                         after_db=round(10*math.log10(self.power/new),6),
                         gain_db=round(10*math.log10(old/new),6),half_db=True,
                         improved=sum(b[2]<a[2] for a,b in rows),wire=sum(len(b[0]) for _,b in rows),
                         old_max=max(a[3] for a,_ in rows),new_max=max(b[3] for _,b in rows))
            self.assertEqual(stats,expected[i])
            measured.append(dict(stats,baseline_ns=self.ns[2*i],search_ns=self.ns[2*i+1]))
        self.assertTrue(all(n>0 for n in self.ns))
        ScaleSearch.measured = measured

    def test_grid_rejects_corruption(self):
        for x in (1,0x7f80,0xff80,0x7fc0,0x4230):
            with self.assertRaises(ValueError):
                grid(x)
        with self.assertRaises(ValueError):
            payload([16]*128,4)
        with self.assertRaises(ValueError):
            payload([1]*127,10)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out",type=Path,required=True)
    ap.add_argument("--spec",type=Path,required=True)
    cfg = ap.parse_args()
    cfg.out=cfg.out.resolve()
    cfg.spec=cfg.spec.resolve()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(ScaleSearch))
    if not result.wasSuccessful():
        raise SystemExit(1)
    receipt = dict(packets=2000,checked_words=512000,decoder_word_diffs=0,
                   encoder_wall_ns=ScaleSearch.ns,order=["original4","search4","original10","search10"],
                   results=ScaleSearch.measured)
    (cfg.out/"audio108-replay.json").write_text(json.dumps(receipt,indent=2)+"\n",encoding="utf-8")
    print("MHA1_SEARCH_OK",receipt["checked_words"],"words",ScaleSearch.ns)
