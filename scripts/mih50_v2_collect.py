#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run calibration and dual packing locally on one Linux host. No upload."""
import argparse
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import struct
import subprocess
import sys
import time

SIZES = (9678789632, 7665523712)
PANEL = 5410652160
COUNTS = [12288] * 10 + [8192]


def require(ok, why):
    if not ok:
        raise ValueError(why)


def atom(x):
    require(isinstance(x, str) and re.fullmatch(r'[A-Za-z0-9_./+:-]{1,200}', x)
            and x not in ('-', 'unknown', 'main', 'latest'), 'invalid provenance')
    return x


def vision(path, n):
    require(not re.search(r'\s', str(path)) and path.is_file(), 'GENI path')
    count = 0
    with path.open('rb') as f:
        while True:
            head = f.read(20)
            if not head:
                break
            magic, rows, nx, ny, width = struct.unpack('<5i', head)
            require(magic == 0x31455653 and 0 < rows <= n - count
                    and nx > 0 and ny > 0 and rows == nx * ny and width == 2048, 'SVE1 dimensions')
            for _ in range(rows):
                require(all(map(math.isfinite, struct.unpack('<2048f', f.read(8192)))), 'bad SVE1 row')
            count += rows
    return count


def prepare(plan, source, run):
    require(plan['version'] == 2 and plan['split'] == 'disjoint-calibration' and
            all(plan[key] is True for key in ('deduplicated', 'evaluation_excluded', 'licensed_or_generated')),
            'calibration attestation missing')
    # Accept pinned snapshot directories or immutable provenance beside the input.
    tag = source / 'SOURCE_REVISION'
    if tag.is_file():
        revision = tag.read_text().strip()
    elif plan.get('source_evidence'):
        receipt = json.loads(Path(plan['source_evidence']).read_text())
        require(Path(receipt['root']).resolve(strict=True) == source, 'wrong source root')
        revision = receipt['revision']
    else:
        require(re.fullmatch(r'[0-9a-fA-F]{40,64}', source.name), 'missing source revision evidence')
        revision = source.name
    require(plan['source_revision'] == revision, 'source revision')
    vf = json.loads(Path(plan['vision_evidence']).read_text())
    require(vf['encoder_dtype'] == vf['projector_dtype'] == 'BF16'
            and vf['native'] is True and vf['downconverted'] is False, 'native Vision BF16 required')
    metadata = ' '.join(atom(plan[k]) for k in ('source_revision', 'tokenizer', 'teacher', 'toolchain'))
    lines = ['M5RUN2 ' + run, source.as_posix(), metadata + ' BF16 BF16 disjoint-calibration']
    seen, sequences, counts, requests = set(), set(), [0] * 11, []
    last = 0
    for i, doc in enumerate(plan['documents']):
        d, name, ids = doc['domain'], atom(doc['document']), tuple(doc['ids'])
        require(doc['ordinal'] == i and type(d) is int and last <= d <= 10 and name not in seen
                and 0 < len(ids) == doc['rows'] <= COUNTS[d] - counts[d] and
                all(type(j) is int and 0 <= j < 248320 for j in ids), 'document order, row or ID')
        last = d
        seen.add(name)
        counts[d] += len(ids)
        visual = ids.count(248056)
        image = ''
        if d == 10:
            image = str(Path(doc['sve1']).resolve(strict=True))
            require(ids[-1] != 248056 and visual > 0 and vision(Path(image), len(ids)) == visual, 'image row mismatch')
        else:
            require(not visual and 'sve1' not in doc, 'unexpected vision rows')
        require((ids, image) not in sequences, 'duplicate document')
        sequences.add((ids, image))
        lines.append(f"{i} {d} {len(ids)} {visual} {name} {atom(doc['revision'])}")
        # Calibration consumes every input, then exits the request without decoding.
        requests.append((('GENI 1 ' + image + ' ' if image else 'GEN 1 ') + ','.join(map(str, ids)),
                         f'CALIB_DONE {len(ids)} {visual}'))
    require(counts == COUNTS, 'incorrect domain totals')
    return '\n'.join(lines) + '\n', requests


def check_ram(root):
    info = {x[0].rstrip(':'): int(x[1]) * 1024 for x in
            (l.split() for l in Path('/proc/meminfo').read_text().splitlines())}
    require(info['SwapTotal'] == 0 and info['MemAvailable'] >= PANEL + (10 << 30),
            'need swap disabled and anonymous panel headroom')
    require(shutil.disk_usage(root).free >= sum(SIZES) + 1007288320 + (1 << 30), 'disk headroom')


def run(args):
    import fcntl
    os.umask(0o077)
    root = args.work.resolve()
    source = args.source.resolve(strict=True)
    run_id = secrets.token_hex(16)
    plan = json.loads(args.plan.read_text())
    text, requests = prepare(plan, source, run_id)
    require(str(args.teacher.resolve(strict=True)) == str(Path(plan['teacher_overlay']).resolve(strict=True)),
            'teacher overlay mismatch')
    root.mkdir(exist_ok=False)
    (root/'trajectory.json').write_text(json.dumps(dict(
        run=run_id, source=str(source), revision=plan['source_revision'], trunk=str(args.trunk),
        pack=str(args.pack.resolve(strict=True)), ple=str(args.ple.resolve(strict=True)),
        overlay=str(args.teacher.resolve(strict=True)), teacher=plan['teacher'], tokenizer=plan['tokenizer'],
        toolchain=plan['toolchain'], vision_evidence=plan['vision_evidence']), indent=2)+'\n')
    check_ram(root)
    manifest = root / 'input.tsv'
    manifest.write_text(text)
    stats, outputs = root / 'stats', root / 'packs'
    pro, balanced = (outputs / ('Mih50-v2-' + name + '.mih') for name in ('Pro', 'Balanced'))
    env = {k: v for k, v in os.environ.items() if not k.startswith('HARO_')}
    env.update(OMP_NUM_THREADS='1', HARO_MIH5_CALIB_MANIFEST=str(manifest))
    server = [args.server, '--serve', '--greedy', '--spec', '2', '--pack', args.pack,
              '--native', args.trunk, '--ple-gguf', args.ple, '--mih-overlay', args.teacher,
              '--mih-tier', 'base', '--vision', '--kv', 'q4_0', '--splat-kv', 'off',
              '--max-context', '262144', '--max-new', '131072', '--prefill', '1024',
              '--short-read', '0', '--prompt-cache', '0', '--conversation-cache-mib', '0',
              '--suffix-draft', '0', '--lookup-chain', '0', '--lookup-max-t', '0']
    fd = os.memfd_create('mih50-panel-'+run_id, os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    try:
        os.ftruncate(fd, PANEL)
        collect = dict(env, HARO_MIH5_CALIB_V2=str(stats), HARO_MIH5_CALIB_SOURCE=str(source),
                       HARO_MIH5_CALIB_PANEL_FD=str(fd), HARO_MIH5_CALIB_RUN_ID=run_id,
                       HARO_WINDOW_WARM='0', HARO_PREFILL_CPU_SHARE='0', HARO_PREFILL_LAYER_MAJOR='0')
        start = time.monotonic()
        with (root/'capture.log').open('x') as log, subprocess.Popen(server, env=collect,
                pass_fds=(fd,), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True) as p:
            try:
                def receive():
                    line = p.stdout.readline()
                    require(line.endswith('\n'), 'EOF from calibration process')
                    return line.rstrip('\r\n')
                require(receive().startswith('READY '), 'server startup')
                for ordinal, (request, reply) in enumerate(requests + [('CALIB_END', 'CALIB_COMPLETE 131072 40')]):
                    print(request, file=p.stdin, flush=True)
                    require(receive() == reply, 'calibration failure at ordinal '+str(ordinal))
                p.stdin.close()
                require(not p.stdout.read() and p.wait() == 0, 'incomplete collector exit')
            except BaseException:
                if p.poll() is None:
                    p.kill()
                raise
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK |
                    fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SEAL)
        a = time.monotonic() - start
        require((stats/'manifest.tsv').read_bytes() == manifest.read_bytes() and
                all((stats/f'layer_{l:02}_stats.bin').stat().st_size == 25182208 for l in range(40)),
                'incomplete sidecars')
        require(prepare(plan, source, run_id)[0] == text, 'calibration input changed')
        start = time.monotonic()
        cmd = [args.packer, '--v2-both', '1', '--safetensors', source, '--calib', stats, '--panel-fd', str(fd),
               '--run-id', run_id, '--k-clusters', '8', '--expected-tokens', '131072', '--hout-mode', 'scaleinv',
               '--out', pro, '--out-balanced', balanced]
        with (root/'encode.log').open('x') as log:
            subprocess.run(cmd, pass_fds=(fd,), env=env, check=True, stdout=log, stderr=log)
        b = time.monotonic() - start
    finally:
        os.close(fd)
    for pack, size in zip((pro, balanced), SIZES):
        require(pack.stat().st_size == size, 'wire length')
        subprocess.run([args.packer, '--validate', pack], env=env, check=True)
    report = dict(run=run_id, objective='routed_delta_v2', tokens=sum(COUNTS), pilot=16384, bytes=SIZES,
                  setup_and_capture_s=a, encode_and_validate_s=b, target_seconds_each=600, verdict='FIX')
    (root/'packing.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('server', 'packer', 'source', 'plan', 'work', 'pack', 'ple', 'teacher'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--trunk', required=True)
    run(parser.parse_args())
