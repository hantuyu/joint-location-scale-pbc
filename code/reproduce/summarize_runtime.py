"""Summarize archived process times, including every submitted replication."""
from pathlib import Path
import argparse, csv, json, zipfile, math
from statistics import median, quantiles
p=argparse.ArgumentParser()
p.add_argument('archive',type=Path)
p.add_argument('--out',type=Path,default=Path('runtime_summary.csv'))
args=p.parse_args()
with zipfile.ZipFile(args.archive) as z:
    manifest={}
    for n in z.namelist():
        if n.startswith('ext_results/') and n.endswith('_manifest.jsonl'):
            for line in z.read(n).splitlines():
                v=json.loads(line)
                key=v['scen'],v['backend'],v['rep']
                assert key not in manifest
                assert v['run_status']=='completed' and v['attempt']==1
                assert v['exit_code']==0 and v['version_match'] and v['dependencies_unchanged']
                assert all(math.isfinite(v[k]) and v[k]>0 for k in ('wall_sec','cpu_time_sec'))
                manifest[key]=v
    endpoint={}
    for line in z.read('ext_results/all_endpoints_500.jsonl').splitlines():
        v=json.loads(line)
        key=v['scen'],v['backend'],v['rep']
        assert key not in endpoint
        endpoint[key]=v
    assert set(manifest)==set(endpoint) and len(manifest)==500
def summary(xs):
    q=quantiles(xs,n=4,method='inclusive')
    return {'q1':q[0],'median':q[1],'q3':q[2]}
rows=[]
for s in ['S1_N500','S2_N500','S3_N500','S2_N200','S2_N800']:
    ratio=summary([manifest[s,'mv',i]['cpu_time_sec']/manifest[s,'lap',i]['cpu_time_sec'] for i in range(1,51)])
    for b in ['lap','mv']:
        keys=[(s,b,i) for i in range(1,51)]
        times=[manifest[k] for k in keys]
        row=dict(scenario=s,method=b,N=endpoint[keys[0]]['n_subjects'],R=len(times),valid_points=sum(bool(endpoint[k]['candidates'].get(endpoint[k].get('selected'),{}).get('point_valid')) for k in keys))
        for field,label in [('wall_sec','wall_min'),('cpu_time_sec','sampled_cpu_min')]:
            row.update({label+'_'+stat:val for stat,val in summary([v[field]/60 for v in times]).items()})
            row[label+'_max']=max(v[field]/60 for v in times)
        row.update({'paired_mv_over_lap_cpu_'+stat:val for stat,val in ratio.items()})
        rows.append(row)
with args.out.open('w',newline='',encoding='utf-8') as f:
    writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print('Wrote',args.out,'from',len(manifest),'records.')
