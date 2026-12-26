#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Collect one private Linux pilot and publish one validated three-pack generation."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import threading
import time

from mih50_v2_collect import COUNTS, PANEL, prepare, require

SIZES = (9678789632, 7665523712, 6657121280)
UNITS = (40960, 30720, 25591)
NAMES = ('Pro', 'Balanced', 'Lite')
SLABS = 34688614400
FIELDS = ('allocation', 'gsq_sweeps', 'layer_weight', 'traffic_pct', 'subspace',
          'edge_floor', 'min_b', 'seed', 'max_seconds', 'max_device_gib')


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('server', 'packer', 'source', 'plan', 'work', 'pack', 'ple', 'teacher'):
        p.add_argument('--'+key, required=True, type=Path)
    p.add_argument('--trunk', required=True)
    p.add_argument('--allocation', choices=('fixed', 'global'), default='global')
    p.add_argument('--gsq-sweeps', type=int, choices=(0, 1, 2), default=2)
    p.add_argument('--layer-weight', choices=('unit', 'energy-q12'), default='unit')
    p.add_argument('--traffic-pct', type=int, default=105)
    p.add_argument('--subspace', choices=('frozen',), default='frozen')
    p.add_argument('--edge-floor', type=int, choices=(0, 1), default=0)
    p.add_argument('--min-b', type=int, choices=(2, 3, 4, 5), default=2)
    p.add_argument('--seed', type=int, choices=(0,), default=0)
    p.add_argument('--max-seconds', type=int, default=900)
    p.add_argument('--max-device-gib', type=int, default=88)
    args = p.parse_args()
    require(0 <= args.max_seconds <= 900 and 0 <= args.max_device_gib <= 88 and
            0 <= args.traffic_pct <= 1000, 'invalid resource or traffic policy')
    return args


def check_ram(root):
    info = {x[0].rstrip(':'): int(x[1])*1024 for x in
            (s.split() for s in Path('/proc/meminfo').read_text().splitlines())}
    require(info['SwapTotal'] == 0 and info['MemAvailable'] >= PANEL + SLABS + (10 << 30),
            'need swap disabled and room for the sealed panel, all slabs and one active layer')
    require(shutil.disk_usage(root).free >= sum(SIZES) + 1007288320 + (1 << 30), 'disk headroom')


def swap_io():
    return [int(x.split()[1]) for x in Path('/proc/vmstat').read_text().splitlines()
            if x.startswith(('pswpin ', 'pswpout '))]


def gates(elapsed, peak, args, swap):
    require(not args.max_seconds or elapsed <= args.max_seconds, 'collector elapsed limit')
    require(not args.max_device_gib or peak <= args.max_device_gib << 30, 'device peak limit')
    require(swap == [0, 0], 'swap changed')


def sample():
    # This command runs only inside a live Linux collection, never during pack validation.
    query = ('memory.used,clocks.sm,clocks.mem,power.draw,temperature.gpu,'
             'ecc.errors.uncorrected.volatile.total,ecc.errors.corrected.volatile.total')
    def smi(name):
        return subprocess.check_output(['nvidia-smi', name, '--format=csv,noheader,nounits'],
                                       text=True, timeout=5).strip().splitlines()
    lines = smi('--query-gpu='+query)
    require(len(lines) == 1, 'one dedicated GPU required')
    data = [float(x.strip()) for x in lines[0].split(',')]
    pids = [int(x) for x in smi('--query-compute-apps=pid')]
    return data, pids


class Meter:
    def __init__(self, root, start, args):
        self.root, self.start, self.args = root, start, args
        self.initial, self.peak, self.swap = None, 0, swap_io()
        self.rss, self.read, self.written = 0, 0, 0
        self.error = None
        self.record('begin')

    def record(self, stage, pid=None):
        data, pids = sample()
        require(all(p == pid for p in pids), 'other workload or residual context')
        if self.initial is None:
            self.initial = data
        require(data[5:] == self.initial[5:], 'ECC delta')
        gpu = int(data[0]*(1 << 20))
        self.peak = max(self.peak, gpu)
        current = swap_io()
        require(len(current) == len(self.swap) == 2, 'missing swap counters')
        gates(time.monotonic()-self.start, self.peak, self.args,
              [x-y for x, y in zip(current, self.swap)])
        if pid:
            try:
                proc = Path('/proc') / str(pid)
                for line in (proc/'status').read_text().splitlines():
                    if line.startswith('VmHWM:'):
                        self.rss = max(self.rss, int(line.split()[1])*1024)
                io = dict(x.split(': ') for x in (proc/'io').read_text().splitlines())
                self.read = max(self.read, int(io['read_bytes']))
                self.written = max(self.written, int(io['write_bytes']))
            except (FileNotFoundError, ProcessLookupError):
                pass
        with (self.root/'resources.jsonl').open('a') as f:
            print(json.dumps(dict(stage=stage, elapsed=time.monotonic()-self.start,
                    device_mib=data[0], sm_mhz=data[1], mem_mhz=data[2], watts=data[3],
                    temp_c=data[4], ecc=data[5:], available=shutil.disk_usage(self.root).free,
                    rss=self.rss, read_bytes=self.read, write_bytes=self.written)), file=f)
        if stage == 'end':
            require(data[0] <= self.initial[0], 'residual device allocation')

    def supervise(self, proc, stage, interact=None):
        done = threading.Event()

        def watch():
            try:
                while not done.wait(1):
                    self.record(stage, proc.pid)
            except BaseException as exc:
                self.error = exc
                if proc.poll() is None:
                    proc.kill()

        thread = threading.Thread(target=watch)
        thread.start()
        try:
            if interact:
                interact(proc)
            require(proc.wait() == 0, stage+' failed')
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            done.set()
            thread.join()
            if self.error:
                raise self.error
        self.record(stage+'-end')


def dialogue(p, requests):
    def receive():
        line = p.stdout.readline()
        require(line.endswith('\n'), 'EOF from calibration process')
        return line.rstrip('\r\n')
    require(receive().startswith('READY '), 'server startup')
    for ordinal, (req, reply) in enumerate(requests + [('CALIB_END', 'CALIB_COMPLETE 131072 40')]):
        print(req, file=p.stdin, flush=True)
        require(receive() == reply, 'calibration failure at ordinal '+str(ordinal))
    p.stdin.close()
    require(not p.stdout.read(), 'unexpected server output')


def publish(src, dest):
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.renameat2(-100, os.fsencode(src), -100, os.fsencode(dest), 1):
        raise OSError(ctypes.get_errno(), 'cannot exclusively publish generation')
    parent = os.open(dest.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(parent)
    finally:
        os.close(parent)


def run(args):
    import fcntl
    start = time.monotonic()
    os.umask(0o077)
    root = args.work.resolve()
    source = args.source.resolve(strict=True)
    run_id = secrets.token_hex(16)
    plan = json.loads(args.plan.read_text())
    text, requests = prepare(plan, source, run_id)
    require(args.teacher.resolve(strict=True) == Path(plan['teacher_overlay']).resolve(strict=True),
            'teacher overlay mismatch')
    root.mkdir(mode=0o700, exist_ok=False)
    (root/'trajectory.json').write_text(json.dumps(dict(
        run=run_id, source=str(source), revision=plan['source_revision'], trunk=str(args.trunk),
        pack=str(args.pack.resolve(strict=True)), ple=str(args.ple.resolve(strict=True)),
        overlay=str(args.teacher.resolve(strict=True)), teacher=plan['teacher'], tokenizer=plan['tokenizer'],
        toolchain=plan['toolchain'], vision_evidence=plan['vision_evidence']), indent=2)+'\n')
    check_ram(root)
    meter = Meter(root, start, args)
    manifest = root/'input.tsv'
    manifest.write_text(text)
    stats, pending = root/'stats', root/('.checked-'+run_id)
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
        with (root/'capture.log').open('x') as log, subprocess.Popen(
                server, env=collect, pass_fds=(fd,), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=log, text=True) as proc:
            meter.supervise(proc, 'capture', lambda p: dialogue(p, requests))
        seals = fcntl.F_SEAL_GROW | fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_WRITE | fcntl.F_SEAL_SEAL
        fcntl.fcntl(fd, fcntl.F_ADD_SEALS, seals)
        require(fcntl.fcntl(fd, fcntl.F_GET_SEALS) & seals == seals, 'panel seals')
        capture = time.monotonic()-start
        require((stats/'manifest.tsv').read_bytes() == manifest.read_bytes() and
                all((stats/f'layer_{l:02}_stats.bin').stat().st_size == 25182208 for l in range(40)),
                'incomplete sidecars')
        require(json.loads(args.plan.read_text()) == plan and prepare(plan, source, run_id)[0] == text,
                'calibration input changed')
        cmd = [args.packer, '--v3-all', '1', '--safetensors', source, '--calib', stats, '--panel-fd', str(fd),
               '--run-id', run_id, '--k-clusters', '8', '--expected-tokens', '131072', '--hout-mode', 'scaleinv',
               '--out-dir', pending]
        for key in FIELDS:
            cmd.extend(('--'+key.replace('_', '-'), str(getattr(args, key))))
        with (root/'encode.log').open('x') as log, subprocess.Popen(
                cmd, pass_fds=(fd,), env=env, stdout=log, stderr=log) as proc:
            meter.supervise(proc, 'encode')
    finally:
        os.close(fd)
    fit = json.loads((pending/'fit.json').read_text())
    require(fit['run'] == run_id and [p['units'] for p in fit['plans']] == list(UNITS)
            and [p['bytes'] for p in fit['plans']] == list(SIZES), 'generation mismatch')
    require(fit['sweeps'] == args.gsq_sweeps and fit['traffic_pct'] == args.traffic_pct and
            fit['global'] == (args.allocation == 'global') and fit['energy_q12'] == (args.layer_weight == 'energy-q12')
            and fit['edge_floor'] == args.edge_floor and fit['min_b'] == args.min_b, 'policy mismatch')
    for name, size in zip(NAMES, SIZES):
        pack = pending/('Mih50-v3-'+name+'.mih')
        require(pack.stat().st_size == size, 'wire length')
        with subprocess.Popen([args.packer, '--validate', pack], env=env) as proc:
            meter.supervise(proc, 'validate-'+name)
    meter.record('end')
    publish(pending, root/'packs')
    elapsed = time.monotonic()-start
    if args.max_seconds and elapsed > args.max_seconds:
        publish(root/'packs', pending)
        raise ValueError('publication exceeded deadline')
    report = dict(run=run_id, objective='routed_delta_v3', tokens=sum(COUNTS), pilot=16384, bytes=SIZES,
                  setup_and_capture_s=capture, encode_and_validate_s=elapsed-capture, total_s=elapsed,
                  peak_device_bytes=meter.peak, peak_rss_bytes=meter.rss, swap_delta=0,
                  options={k: getattr(args, k) for k in FIELDS}, verdict='FIX')
    (root/'packing.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report))


if __name__ == '__main__':
    run(arguments())
