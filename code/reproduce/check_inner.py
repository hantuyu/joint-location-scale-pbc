"""Exploratory serial timing only; no fitting or changes to archived results."""
import json, time, os, platform, zipfile, hashlib, tempfile, sys, argparse
from pathlib import Path
parser=argparse.ArgumentParser()
parser.add_argument("archive",type=Path)
parser.add_argument("--out",type=Path,default=Path("inner_timing_exploratory.json"))
args=parser.parse_args()
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
z=zipfile.ZipFile(args.archive)
work=tempfile.TemporaryDirectory()
for name in z.namelist():
    if name.startswith("code/") and name.endswith((".py",".json")):
        (Path(work.name)/Path(name).name).write_bytes(z.read(name))
sys.path.insert(0,work.name)
import numpy as np
import scipy
import _protocol_ext_v1 as pr
import jmlik as jl, jmlik_mv as mv
eps={(x['scen'],x['rep'],x['backend']):x for x in map(json.loads,z.read('ext_results/all_endpoints_500.jsonl').splitlines())}
rows=[]
for scen in ('S1_N500','S2_N500'):
    for r in range(1,6):
        D,sp,cfg,_,meta=pr.build_ext(r,scen)
        assert D['N']==500 and sp.K==3 and sp.Q==8
        for backend in ('lap','mv'):
            assert meta['data_summary']==eps[scen,r,backend]['data_summary'],(scen,r,backend,'summary mismatch')
        p=jl.unpack(pr.init_params(D,sp),sp)
        # Each call starts from zero random effects, using the same population parameters.
        for j in range(3):
            methods=[('lap',jl),('mv',mv)] if (r+j)%2 else [('mv',mv),('lap',jl)]
            for backend,m in methods:
                start=time.perf_counter(); cpu=time.process_time()
                val,b,dg=m.laplace_all(D,p,sp,b0=None)
                elapsed=time.perf_counter()-start; cpu_elapsed=time.process_time()-cpu
                assert np.isfinite(val).all()
                rows.append(dict(scenario=scen,rep=r,trial=j+1,method=backend,wall_sec=elapsed,cpu_sec=cpu_elapsed,iterations=int(dg['iters']),line_search_calls=int(dg['ls_calls']),max_grad=float(np.max(dg['gnorm'])),n_grad_gt_1e4=int(np.sum(dg['gnorm']>1e-4)),loglik=float(val.sum())))
        print(scen,r,'complete',flush=True)
def read(p):
    try:return Path(p).read_text()
    except:return None
cpuinfo=read('/proc/cpuinfo')
model=next((l.split(':',1)[1].strip() for l in (cpuinfo or '').splitlines() if l.startswith('model name')),None)
metadata=dict(platform=platform.platform(),cpu_model=model,cpu_quota=read('/sys/fs/cgroup/cpu.max'),numpy=np.__version__,scipy=scipy.__version__,env={k:os.environ.get(k) for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},archive_sha256=hashlib.sha256(Path(z.filename).read_bytes()).hexdigest())
args.out.write_text(json.dumps(dict(metadata=metadata,records=rows),indent=2))
print(metadata,flush=True)
for scen in ('S1_N500','S2_N500'):
    for backend in ('lap','mv'):
        a=[x for x in rows if x['scenario']==scen and x['method']==backend]
        md=np.array([np.median([x['wall_sec'] for x in a if x['rep']==i]) for i in range(1,6)])
        print(scen, backend,'per dataset inner evaluation median (IQR)',np.quantile(md,[.25,.5,.75]).round(3),'max g', max(x['max_grad'] for x in a),'n runs with grad>1e-4',sum(x['n_grad_gt_1e4']>0 for x in a),'worst count',max(x['n_grad_gt_1e4'] for x in a),'iters',np.median([x['iterations'] for x in a]),flush=True)
