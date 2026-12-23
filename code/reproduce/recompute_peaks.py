from pathlib import Path
import json,numpy as np,csv,hashlib,re
import sys
p=Path(sys.argv[1])
out=Path(sys.argv[2]);out.mkdir(exist_ok=True)
def peak(x,y):
 i=int(np.argmax(y)); assert 0<i<len(x)-1
 xx=np.asarray(x[i-1:i+2]); yy=np.asarray(y[i-1:i+2])
 a,b,c=np.polyfit(xx-xx[1],yy-yy[1],2)
 v=xx[1]-b/(2*a)
 assert a<0 and xx[0]<v<xx[-1]
 return dict(peak=float(v),curvature=float(2*a),index=i)
rec=[];changes=[]
for f in sorted((p/'curves').glob('base_*.json')):
 if '.partial.' in f.name:continue
 d=json.loads(f.read_text()); assert d['status']=='completed'
 dc=d['data_check'];assert dc['N']==dc['n_i_len']==dc['unique_rid']==500
 x=[r['s']for r in d['rows']]; pk={k:peak(x,[r[k]for r in d['rows']])for k in ['lap','mv','is_mean']}
 for k in pk:
  old=d['peaks'][k]['peak'];new=pk[k]['peak']
  if abs(old-new)>1e-8:changes.append(dict(au=d['au'],rep=d['rep'],method=k,old=old,new=new))
 r=dict(au=d['au'],rep=d['rep'],s_lap=pk['lap']['peak'],s_mv=pk['mv']['peak'],s_is=pk['is_mean']['peak'],curv=pk['is_mean']['curvature'])
 r['lap_disp']=r['s_lap']-r['s_is'];r['mv_disp']=r['s_mv']-r['s_is'];r['paired_abs']=abs(r['mv_disp'])-abs(r['lap_disp'])
 assert r['paired_abs']<0
 rec.append(r)
bt=chr(96)
for line in (p/'COMPLETION_MANIFEST.md').read_text().splitlines():
 if 'sha256' in line:
  ss=line.split(bt);f,h=ss[1],ss[3]
  assert hashlib.sha256((p/f).read_bytes()).hexdigest()==h,f
tasks=list((p/'recheck/tasks').glob('*.json'))
print('recheck files',len(tasks))
assert len(tasks)==80
task_records=[json.loads(f.read_text())for f in tasks]
keys={(t['rep'],t['seed'],t['s'])for t in task_records}
expected={(rep,seed,s)for rep in [3,5]for seed in range(101,109)for s in [.5,.75,1,1.25,1.5]}
assert keys==expected
recheck=json.loads((p/'logs/recheck_summary.json').read_text())
for t in task_records:
 assert t['status']=='completed' and t['M']==8192
 sm=next(r for r in recheck if r['rep']==t['rep'])
 assert abs(sm['values'][t['seed']-101][sm['grid'].index(t['s'])]-t['is5'])<1e-10
assert len(rec)==10
dense=[r for r in rec if r['au']==.5]
a=max(dense,key=lambda r:r['curv']);med=np.median([r['mv_disp']for r in dense]);b=min([r for r in dense if r!=a],key=lambda r:abs(r['mv_disp']-med))
assert {a['rep'],b['rep']}=={3,5}
checks=json.loads((p/'logs/recheck_summary.json').read_text())
for r in checks:
 V=np.array(r['values']);x=r['grid']
 new=peak(x,V.mean(0))['peak'];jk=np.array([peak(x,np.delete(V,i,axis=0).mean(0))['peak']for i in range(8)])
 mcse=float(np.sqrt(7/8*((jk-jk.mean())**2).sum()))
 assert abs(new-r['new_peak'])<1e-10 and abs(mcse-r['mcse'])<1e-10
 assert abs(new-r['old_peak'])+2.365*mcse<=r['tolerance']
summary={}
for au in [.1,.5]:
 rr=[r for r in rec if r['au']==au]
 sm={k:[float(np.mean([r[k]for r in rr])),float(np.std([r[k]for r in rr],ddof=1))]for k in ['s_lap','s_mv','s_is','lap_disp','mv_disp','paired_abs']}
 sm['ratio_of_means']=sm['mv_disp'][0]/sm['lap_disp'][0]
 sm['mean_ratio']=float(np.mean([r['mv_disp']/r['lap_disp']for r in rr]))
 summary[str(au)]=sm
print(json.dumps(dict(changes=changes,summary=summary),indent=2))
audit=dict(changes=changes,summary=summary,per_dataset=rec,recheck_selection_unchanged=[3,5],recheck_numeric_verified=True,original_manifest_hashes_verified=True,all_80_task_records_match_recheck_arrays=True,scope='Recompute three-point quadratic vertices using actual grid coordinates. Raw likelihood evaluations unchanged.')
(out/'audit.json').write_text(json.dumps(audit,indent=2))
with (out/'per_dataset_corrected.csv').open('w')as f:
 w=csv.DictWriter(f,fieldnames=rec[0]);w.writeheader();w.writerows(rec)
