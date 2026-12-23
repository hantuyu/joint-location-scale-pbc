# -*- coding: utf-8 -*-
"""Run-scheme r1.1: one process per repetition with auditable run status.

Numerical protocol v1 is unchanged.  r1.1 adds:
  - completed / failed_process / incomplete_output / version_mismatch
  - start/end code+config hashes
  - process-tree peak RSS and CPU time
  - explicit --retry-failed; originals archived as .attemptN
No wall-clock timeout is imposed.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime

import psutil

PY = sys.executable
CODE = '_protocol_ext_v1.py'
CONFIG = '_protocol_ext_config.json'
DEP_FILES = ('_simdgp_frozen_v1.py', 'simdgp.py', 'jmlik.py', 'jmlik_mv.py', 'jmfit.py',
             '_sim_reps.py', '_init_data.py', '_boxobj.py',
             '_diag_stage.py', '_pilot_kcr.py')


def sha(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()


def deps_sha():
    return {p: sha(p) if os.path.exists(p) else None for p in DEP_FILES}


def parse_reps(s):
    out = []
    for part in s.split(','):
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-')
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def read_manifest(path):
    recs = []
    if os.path.exists(path):
        for line in open(path, encoding='utf-8'):
            try:
                recs.append(json.loads(line))
            except Exception:
                pass
    return recs


def valid_output(path, rep):
    if not os.path.exists(path):
        return False, 'missing'
    txt = open(path, encoding='utf-8').read().strip()
    if not txt:
        return False, 'empty'
    try:
        rec = json.loads(txt.splitlines()[-1])
    except Exception as e:
        return False, 'parse_error:%s' % e
    if int(rec.get('rep', -1)) != rep:
        return False, 'rep_mismatch'
    sr = str(rec.get('stop_reason', ''))
    if sr.startswith('process_exit'):
        return False, 'process_exit_record'
    if sr == 'top_level_exception' or rec.get('error'):
        return False, 'top_level_exception'
    return True, 'ok'


def tree_stats(proc):
    rss = cpu = 0.0
    try:
        procs = [proc] + proc.children(recursive=True)
    except Exception:
        procs = [proc]
    for p in procs:
        try:
            rss += p.memory_info().rss / 1024.0 ** 2
            ct = p.cpu_times()
            cpu += ct.user + ct.system
        except Exception:
            pass
    return rss, cpu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scen', choices=('S1_N500', 'S2_N500', 'S3_N500', 'S2_N200', 'S2_N800'), required=True)
    ap.add_argument('--backend', choices=('lap', 'mv'), required=True)
    ap.add_argument('--reps', required=True)
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--outdir', default='_protocol_ext_20261219')
    ap.add_argument('--resume', action='store_true')
    ap.add_argument('--retry-failed', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    manifest = os.path.join(a.outdir, '%s_manifest.jsonl' % a.tag)
    prior = read_manifest(manifest)
    latest = {}
    attempts = {}
    for r in prior:
        rep = int(r['rep'])
        latest[rep] = r
        attempts[rep] = max(attempts.get(rep, 0), int(r.get('attempt', 1)))
    reps = parse_reps(a.reps)
    todo = []
    for rep in reps:
        st = latest.get(rep, {}).get('run_status')
        if a.resume and st == 'completed':
            continue
        if st in ('failed_process', 'incomplete_output', 'version_mismatch') and not a.retry_failed:
            print('rep %d blocked: %s (use --retry-failed)' % (rep, st), flush=True)
            continue
        todo.append(rep)
    frozen = json.load(open(CONFIG, encoding='utf-8')) if os.path.exists(CONFIG) else {}
    blas = {k: os.environ.get(k) for k in
            ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
             'VECLIB_MAXIMUM_THREADS')}
    running = {}

    def start(rep):
        att = attempts.get(rep, 0) + 1
        attempts[rep] = att
        out = os.path.join(a.outdir, '%s_rep%d.jsonl' % (a.tag, rep))
        if os.path.exists(out):
            os.replace(out, out + '.attempt%d' % att)
        log = os.path.join(a.outdir, '%s_rep%d.log' % (a.tag, rep))
        fh = open(log, 'w', encoding='utf-8')
        h0, c0 = sha(CODE), sha(CONFIG) if os.path.exists(CONFIG) else None
        d0 = deps_sha()
        cmd = [PY, '-u', CODE, '--scen', a.scen, '--backend', a.backend,
               '--reps', str(rep), '--out', out]
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        running[rep] = dict(p=p, fh=fh, out=out, log=log, t0=time.time(),
                            start_iso=datetime.now().isoformat(timespec='seconds'),
                            h0=h0, c0=c0, d0=d0, peak=0.0, cpu=0.0, att=att)

    while todo or running:
        while todo and len(running) < a.jobs:
            start(todo.pop(0))
        time.sleep(2.0)
        for rep in list(running):
            r = running[rep]
            p = r['p']
            if p.poll() is None:
                try:
                    rss, cpu = tree_stats(psutil.Process(p.pid))
                    r['peak'] = max(r['peak'], rss)
                    r['cpu'] = max(r['cpu'], cpu)
                except Exception:
                    pass
                continue
            code = p.returncode
            r['fh'].close()
            wall = time.time() - r['t0']
            h1 = sha(CODE)
            c1 = sha(CONFIG) if os.path.exists(CONFIG) else None
            d1 = deps_sha()
            ok, why = valid_output(r['out'], rep)
            if not ok:
                rec = dict(rep=rep, scen=a.scen, backend=a.backend,
                           protocol='v1-20261203', extension_protocol='ext-20261219', candidates={},
                           stop_reason='process_exit_%d' % code,
                           error='child exit %d; output %s' % (code, why))
                with open(r['out'], 'w', encoding='utf-8') as fh:
                    fh.write(json.dumps(rec, ensure_ascii=False) + '\n')
            version_ok = (r['h0'] == h1 and r['c0'] == c1
                          and (not frozen.get('code_sha256') or
                               r['h0'] == frozen['code_sha256']))
            if not version_ok:
                status = 'version_mismatch'
            elif code != 0 or not ok:
                status = 'failed_process' if code != 0 else 'incomplete_output'
            else:
                status = 'completed'
            manifest_rec = dict(
                rep=rep, scen=a.scen, backend=a.backend, attempt=r['att'],
                run_status=status, exit_code=int(code), wall_sec=wall,
                cpu_time_sec=r['cpu'], peak_rss_mb=r['peak'],
                start_time=r['start_iso'],
                end_time=datetime.now().isoformat(timespec='seconds'),
                output=r['out'], log=r['log'],
                code_sha256_start=r['h0'], code_sha256_end=h1,
                config_sha256_start=r['c0'], config_sha256_end=c1,
                dependency_sha256_start=r['d0'], dependency_sha256_end=d1,
                dependencies_unchanged=bool(r['d0'] == d1),
                version_match=version_ok,
                frozen_code_sha256=frozen.get('code_sha256'),
                long_running=bool(wall > 3600),
                extreme_runtime=bool(wall > 10800),
                manual_check=bool(wall > 21600),
                jobs=a.jobs, blas_env=blas)
            with open(manifest, 'a', encoding='utf-8') as fh:
                fh.write(json.dumps(manifest_rec, ensure_ascii=False) + '\n')
            latest[rep] = manifest_rec
            print('rep %d %s exit %d wall %.1fs peak %.0fMB' %
                  (rep, status, code, wall, r['peak']), flush=True)
            del running[rep]


if __name__ == '__main__':
    main()
