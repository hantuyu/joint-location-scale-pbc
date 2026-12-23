from pathlib import Path
import numpy as np,json,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
import sys
p=Path(sys.argv[1])
audit=json.loads(Path(sys.argv[2]).read_text())
plt.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'cm','font.size':8,'axes.labelsize':8,'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.7,'savefig.pad_inches':0})
fig,axs=plt.subplots(1,2,figsize=(6.8,2.75),sharey=True)
# Symmetric outer margins keep the inter-panel gap at the figure midpoint.
fig.subplots_adjust(left=.081,right=.919,top=.9,bottom=.26,wspace=.12)
assert np.isclose((axs[0].get_position().x1+axs[1].get_position().x0)/2,.5)
assert np.isclose(axs[0].get_position().width,axs[1].get_position().width)
styles=[('lap','#0072B2','-','o','LAP'),('mv','#D55E00','--','s','Marg-v'),('is_mean','#009E73',':','^','IS reference')]
handles=[]
for ax,au,letter,name in zip(axs,[.1,.5],['a','b'],['Sparse','Dense']):
 ds=[json.loads((p/'curves'/f'base_au{round(au*100):03d}_rep{rep}.json').read_text())for rep in range(1,6)]
 xs=np.array([r['s']for r in ds[0]['rows']]);i1=list(xs).index(1)
 for key,col,ls,mk,lab in styles:
  ys=np.array([[r[key]for r in d['rows']]for d in ds]);ys-=ys[:,i1,None]
  faint=tuple(.25*v+.75 for v in to_rgb(col))
  for y in ys:ax.plot(xs,y,color=faint,lw=.55)
  h,=ax.plot(xs,ys.mean(0),ls=ls,marker=mk,color=col,ms=3.0,mfc='white',mew=.65,lw=1,label=lab)
  if au==.1:handles.append(h)
  if key!='is_mean':
   avg=audit['summary'][str(au)]['s_'+key][0];y=7.0
   ax.plot(avg,y,'v',color=col,mfc='white',ms=4,mew=.8)
 ax.axvline(1,color='.5',lw=.6,ls='--');ax.axhline(0,color='.6',lw=.5)
 ax.set(xlabel='$s$',xlim=(-.03,3.03),ylim=(-57,10))
 ax.text(0,1.06,f'({letter}) {name}',transform=ax.transAxes,fontsize=8)
 ax.grid(axis='y',color='.92',lw=.4)
 ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Relative log-likelihood')
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.001),ncol=3,frameon=False,fontsize=8,handlelength=2.5)
stem=Path(sys.argv[3])
for ext in ['eps','pdf']:fig.savefig(stem.with_suffix('.'+ext))
plt.close(fig)
