"""Descriptive analysis of available Wald intervals. Run after summarize_results.py.
Usage: python interval_directions.py [directory containing endpoint_validity.csv]
"""
import csv, json, statistics, math, sys
from pathlib import Path
from collections import defaultdict
dest=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent/'results'
valid=defaultdict(dict)
with (dest/'endpoint_validity.csv').open(encoding='utf-8-sig') as f:
 for row in csv.DictReader(f):
  if row['interval_valid']!='True':continue
  scen=row['scenario']
  true=0.0 if scen=='S3_N500' else 0.30
  a=float(row['alpha'])
  w=1.959963984540054*float(row['se'])
  g=valid[scen,row['method']]
  rep=int(row['rep'])
  assert rep not in g and w>0 and math.isfinite(a+w)
  g[rep]=1 if a-w>true else (-1 if a+w<true else 0)
counts=[]
for (scen,method),g in valid.items():
 counts.append(dict(scenario=scen,method=method,valid=len(g),below=sum(v==-1 for v in g.values()),covered=sum(v==0 for v in g.values()),above=sum(v==1 for v in g.values())))
lap=valid['S3_N500','lap']
mv=valid['S3_N500','mv']
common=sorted(lap.keys()&mv.keys())
dif=[abs(mv[i])-abs(lap[i]) for i in common]
paired=dict(n=len(common),LAP_only=dif.count(-1),Marg_v_only=dif.count(1),both=sum(bool(lap[i] and mv[i]) for i in common),neither=sum(not(lap[i] or mv[i]) for i in common),difference_pp=100*statistics.mean(dif),MCSE_pp=100*statistics.stdev(dif)/math.sqrt(len(dif)))
(dest/'interval_directions.json').write_text(json.dumps(dict(interval_counts=counts,paired_null=paired),indent=2)+'\n')
print(paired)
