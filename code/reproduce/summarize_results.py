"""Recompute archived simulation summaries; never performs fitting.

Usage: python summarize_results.py INPUT.zip OUTPUT_DIRECTORY
Requires numpy and scipy. Accepts legacy JSON NaN fields but writes strict JSON.
"""
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import beta

Z95 = 1.959963984540054
ORDER = ['S1_N500', 'S2_N500', 'S3_N500', 'S2_N200', 'S2_N800', 'VW40']


def read_rows(blob):
    return [json.loads(s) for s in blob.decode('utf-8-sig').splitlines() if s.strip()]


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'))


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def cp(k, n):
    if not n:
        return None, None
    return (0.0 if k == 0 else float(beta.ppf(.025, k, n-k+1)),
            1.0 if k == n else float(beta.ppf(.975, k+1, n-k)))


def save_csv(path, rows):
    if not rows:
        return
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(source, destination):
    dest = Path(destination)
    dest.mkdir(parents=True, exist_ok=True)
    errors = []
    checks = Counter()
    manifests = []
    with ZipFile(source) as z:
        names = set(z.namelist())
        inventory = json.loads(z.read('inventory.json'))
        main_blob = z.read('ext_results/all_endpoints_500.jsonl')
        main_rows = read_rows(main_blob)
        c1_manifest = json.loads(z.read('C1_VW40_R50_20261219/C1_R50_manifest.json'))
        c1_rows = read_rows(z.read('C1_VW40_R50_20261219/C1_all_R50.jsonl'))
        if digest(main_blob) != inventory['all_endpoints_sha256']:
            errors.append('Main merged SHA256 mismatch')
        for key in ['lap', 'mv', 'all']:
            item = c1_manifest[key]
            blob = z.read('C1_VW40_R50_20261219/' + item['file'])
            if digest(blob) != item['sha256']:
                errors.append('C1 SHA256 mismatch: '+key)
        merged = {(r['scen'], r['backend'], r['rep']): canonical(r) for r in main_rows}
        if len(merged) != len(main_rows):
            errors.append('Duplicate main endpoint keys')
        code_hash = digest(z.read('code/_protocol_ext_v1.py'))
        config_hash = digest(z.read('code/_protocol_ext_config.json'))
        for group in inventory['main_extension']['groups']:
            manifest_name = f'ext_results/{group}/{group}_manifest.jsonl'
            mm = read_rows(z.read(manifest_name))
            manifests.extend(mm)
            if len(mm) != 50 or {m['rep'] for m in mm} != set(range(1, 51)):
                errors.append('Manifest repetitions not 1-50: '+group)
            for m in mm:
                checks['manifest_records'] += 1
                if m.get('run_status') != 'completed' or m.get('exit_code') != 0:
                    errors.append('Execution not completed: '+str((group, m['rep'])))
                for stage in ['start', 'end']:
                    if m.get('code_sha256_'+stage) != code_hash:
                        errors.append('Code hash mismatch: '+str((group, m['rep'], stage)))
                    if m.get('config_sha256_'+stage) != config_hash:
                        errors.append('Config hash mismatch: '+str((group, m['rep'], stage)))
                    for dep, expected in m.get('dependency_sha256_'+stage, {}).items():
                        checks['dependency_hash_comparisons'] += 1
                        if 'code/'+dep not in names or digest(z.read('code/'+dep)) != expected:
                            errors.append('Dependency hash mismatch: '+str((group, m['rep'], stage, dep)))
                rep_name = f'ext_results/{group}/{group}_rep{m["rep"]}.jsonl'
                log_name = rep_name[:-6]+'.log'
                if rep_name not in names or log_name not in names:
                    errors.append('Missing repetition file or log: '+rep_name)
                    continue
                rr = read_rows(z.read(rep_name))
                if len(rr) != 1:
                    errors.append('Repetition file does not contain one endpoint: '+rep_name)
                    continue
                r = rr[0]
                key = (r['scen'], r['backend'], r['rep'])
                if key != (m['scen'], m['backend'], m['rep']) or canonical(r) != merged.get(key):
                    errors.append('Merged/per-rep/manifest mismatch: '+rep_name)
                checks['per_rep_endpoint_matches'] += 1
        for backend in ['lap', 'mv']:
            separate = read_rows(z.read('C1_VW40_R50_20261219/'+c1_manifest[backend]['file']))
            combined = [r for r in c1_rows if r['backend'] == backend]
            if {canonical(r) for r in separate} != {canonical(r) for r in combined}:
                errors.append('C1 separate/combined records differ: '+backend)
    rows = main_rows+c1_rows
    groups = defaultdict(list)
    for r in rows:
        groups[(r['scen'], r['backend'])].append(r)
    endpoints = []
    for r in rows:
        key = (r['scen'], r['backend'], r['rep'])
        c = r.get('candidates', {}).get(r.get('selected'), {})
        a = c.get('alpha_sigD', [None])[0]
        pv = bool(c.get('point_valid'))
        iv = bool(c.get('interval_valid'))
        recomputed_pv = (c.get('hb') is False and finite(c.get('ll'))
                         and finite(c.get('endpoint_gain_recomputed'))
                         and c['endpoint_gain_recomputed'] <= .05)
        recomputed_iv = (recomputed_pv and c.get('rank') == 71
                         and finite(c.get('cond')) and c['cond'] <= 1e9
                         and finite(c.get('se_alpha')) and c['se_alpha'] > 0)
        if pv != recomputed_pv or iv != recomputed_iv:
            errors.append('Recorded/recomputed validity mismatch: '+str(key))
        if pv and not finite(a):
            errors.append('Nonfinite accepted target: '+str(key))
        if r['scen'] != 'VW40':
            n = int(r['scen'].split('_N')[1])
            if r.get('n_subjects') != n or r.get('data_summary', {}).get('N') != n:
                errors.append('Sample-size metadata mismatch: '+str(key))
        endpoints.append(dict(scenario=r['scen'], method=r['backend'], rep=r['rep'],
                              point_valid=pv, interval_valid=iv, alpha=a,
                              se=c.get('se_alpha'), selected=r.get('selected'),
                              selected_status=r.get('selected_status'), boundary=c.get('hb'),
                              gain=c.get('endpoint_gain_recomputed'), rank=c.get('rank'),
                              condition_number=c.get('cond')))
    for (scen, backend), rr in groups.items():
        if len(rr) != 50 or {r['rep'] for r in rr} != set(range(1, 51)):
            errors.append('Group repetitions not 1-50: '+str((scen, backend)))
    for scen in ORDER[:-1]:
        lap = {r['rep']: r for r in groups[(scen, 'lap')]}
        mv = {r['rep']: r for r in groups[(scen, 'mv')]}
        for rep in range(1, 51):
            if canonical(lap[rep]['data_meta']) != canonical(mv[rep]['data_meta']):
                errors.append('Paired data metadata differ: '+str((scen, rep)))
    summaries = []
    secondary = []
    null = []
    for scen in ORDER:
        for method in ['lap', 'mv']:
            rr = groups[(scen, method)]
            pp = [r['candidates'][r['selected']] for r in rr]
            pp = [c for c in pp if c.get('point_valid')]
            cc = [c for c in pp if c.get('interval_valid')]
            truth = 0.0 if scen == 'S3_N500' else .3
            a = np.array([c['alpha_sigD'][0] for c in pp])
            ac = np.array([c['alpha_sigD'][0] for c in cc])
            se = np.array([c['se_alpha'] for c in cc])
            k = int(np.sum((ac-Z95*se <= truth) & (truth <= ac+Z95*se)))
            n, m = len(a), len(ac)
            lo, hi = cp(k, m)
            ese = float(np.std(a, ddof=1))
            ese_ci = float(np.std(ac, ddof=1))
            ase = float(np.mean(se))
            rmse = float(np.sqrt(np.mean((a-truth)**2)))
            summaries.append(dict(scenario=scen, N=500 if scen=='VW40' else int(scen.split('_N')[1]),
                                  method=method, R=50, n_est=n, m_CI=m, truth=truth,
                                  mean=float(np.mean(a)), Bias=float(np.mean(a)-truth), RMSE=rmse,
                                  ESE=ese, ASE_valid_CI=ase, ESE_valid_CI=ese_ci,
                                  ASE_over_ESE_same_CI_set=ase/ese_ci,
                                  MCSE_Bias=ese/math.sqrt(n), coverage_count=k,
                                  coverage_pct=100*k/m, coverage_CP_low_pct=100*lo,
                                  coverage_CP_high_pct=100*hi, failure_count=50-n,
                                  failure_pct=100*(50-n)/50, point_valid_CI_unavailable=n-m))
            if scen=='S3_N500':
                positive=int(np.sum(ac-Z95*se>0)); negative=int(np.sum(ac+Z95*se<0))
                fp=positive+negative; fl,fh=cp(fp,m)
                null.append(dict(method=method, m_CI=m, positive_FP=positive, negative_FP=negative,
                                 two_sided_FP=fp,two_sided_FP_pct=100*fp/m,
                                 CP_low_pct=100*fl,CP_high_pct=100*fh))
            for component in [1,2,3]:
                tr=truth if component==1 else [.3,.25,.35][component-1]
                av=np.array([c['alpha_sigD'][component-1] for c in pp])
                secondary.append(dict(scenario=scen,method=method,component=component,n_est=n,
                                      truth=tr,mean=float(av.mean()),Bias=float(av.mean()-tr),
                                      RMSE=float(np.sqrt(np.mean((av-tr)**2)))))
    paired=[]
    for scen in ORDER:
        by={b:{e['rep']:e for e in endpoints if e['scenario']==scen and e['method']==b}
            for b in ['lap','mv']}
        same=[rep for rep in range(1,51) if by['lap'][rep]['point_valid'] and by['mv'][rep]['point_valid']]
        truth=0 if scen=='S3_N500' else .3
        dif=np.array([by['mv'][r]['alpha']-by['lap'][r]['alpha'] for r in same])
        da=np.array([abs(by['mv'][r]['alpha']-truth)-abs(by['lap'][r]['alpha']-truth) for r in same])
        paired.append(dict(scenario=scen,n_common=len(same),mean_estimate_difference_MV_minus_LAP=float(dif.mean()),
                           MCSE_mean_estimate_difference=float(dif.std(ddof=1)/np.sqrt(len(same))),
                           mean_absolute_error_difference_MV_minus_LAP=float(da.mean()),
                           MCSE_absolute_error_difference=float(da.std(ddof=1)/np.sqrt(len(same)))))
    realized=[]
    for scen in ORDER[:-1]:
        rr=groups[(scen,'lap')]
        ss=[r['data_summary'] for r in rr]
        realized.append(dict(scenario=scen,N=ss[0]['N'],R=50,
                             mean_visits=float(np.mean([s['visits_mean'] for s in ss])),
                             mean_effective_marker1=float(np.mean([s['effective_measurements_mean_by_marker'][0] for s in ss])),
                             mean_effective_marker2=float(np.mean([s['effective_measurements_mean_by_marker'][1] for s in ss])),
                             mean_effective_marker3=float(np.mean([s['effective_measurements_mean_by_marker'][2] for s in ss])),
                             mean_death_proportion=float(np.mean([s['death_proportion'] for s in ss])),
                             mean_transplant_proportion=float(np.mean([s['transplant_proportion'] for s in ss])),
                             mean_missing_proportion=float(np.mean([s['missing_proportion_overall'] for s in ss]))))
    for name, values in [('primary_metrics.csv',summaries),('secondary_alpha_bias_rmse.csv',secondary),
                         ('paired_comparisons.csv',paired),('null_effect_FP.csv',null),
                         ('realized_data_summary.csv',realized),('endpoint_validity.csv',endpoints)]:
        save_csv(dest/name,values)
    audit=dict(input_archive=Path(source).name,main_records=len(main_rows),C1_records=len(c1_rows),
               unique_endpoint_keys=len({(r['scen'],r['backend'],r['rep']) for r in rows}),
               main_merged_sha256=digest(main_blob),checks=dict(checks),errors=errors,
               point_valid=sum(e['point_valid'] for e in endpoints),
               interval_valid=sum(e['interval_valid'] for e in endpoints),
               C1_metadata_limit='No per-repetition N/data_meta fields or original execution manifests; N=500 supported by archived code/config and representative reconstruction.',
               old312_limit='Frozen generator replays old-seed N=312 records; original historical raw patient data are not included for bytewise comparison.')
    (dest/'audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False))
    (dest/'summary.json').write_text(json.dumps(dict(primary=summaries,null=null,paired=paired,realized=realized),ensure_ascii=False,indent=2,allow_nan=False))
    print(json.dumps(audit,ensure_ascii=False,indent=2))
    if errors:
        raise SystemExit('Audit errors require review')


if __name__=='__main__':
    main(sys.argv[1],sys.argv[2])
