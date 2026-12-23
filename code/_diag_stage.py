# -*- coding: utf-8 -*-
"""Stagewise data-only start: fit M3d (diagonal v block), expand to M3k,
then refit full.  Diagnostic only; does not touch production archives."""
import argparse
import json
import time

import numpy as np

import jmfit as jf
import jmlik as jl
import jmlik_mv as jmv
from _sim_reps import build, start_fit, fit_polish_restart, box_hit, acc_gain
from _init_data import init_params
from _boxobj import BoxObjective, widths


def ull(D, sp, v, lik=jmv):
    o = jf.Objective(D, sp, safe=False, warm=True, lik=lik)
    o.scale = None
    o.preset_scale(v, mode='forward', how='auto')
    return -float(o.f(o.to_w(v)))


def fit_one(D, sp, vinit, lik=jmv, maxiter=200, w=None):
    vs, ll_s, _ = start_fit(jf, lik, D, sp, vinit, box_w=w)
    r = None
    for att in range(3):
        obj = BoxObjective(D, sp, lik=lik, safe=True, warm=True)
        obj.set_box(vinit, w=w)
        vstart = vs if att == 0 else jf._jitter(vs, 20261203, att)
        try:
            r = jf.fit(D, sp, vstart, maxiter=maxiter, gtol=1e-4,
                       method='BFGS', gmode='forward', gh=1e-7,
                       lik=lik, obj=obj, verbose=False)
            break
        except Exception:
            r = None
    if r is None:
        return None
    r = fit_polish_restart(jf, D, sp, lik, vinit, r, maxiter, box_w=w)
    return r


def make_w(sp, wide):
    w = widths(sp, 8.0)
    if wide:
        sl = sp.slices['L']
        for t, (i, j) in enumerate(sp.L_idx):
            if i == j:
                w[sl.start + t] = 8.0
    return w


def box_metrics(v, v0, sp, w):
    d = np.abs(np.asarray(v, float) - np.asarray(v0, float)) / np.asarray(w, float)
    j = int(np.argmax(d))
    nm = '?'
    for k, sl in sp.slices.items():
        if sl.start <= j < sl.stop:
            nm = '%s[%d]' % (k, j - sl.start)
            break
    return bool(d[j] >= 1.0 - 0.5 / w[j]), nm, float(d[j] * w[j])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rep', type=int, required=True)
    ap.add_argument('--backend', choices=('lap', 'mv'), default='mv')
    ap.add_argument('--aU', type=float, default=0.50,
                    help='S2=0.50, S1=0.10')
    ap.add_argument('--stage-model', choices=('M3d', 'M3b'), default='M3d')
    ap.add_argument('--width', choices=('std', 'wide'), default='std')
    ap.add_argument('--maxiter', type=int, default=200)
    ap.add_argument('--out', default=None)
    ap.add_argument('--save-v', default=None)
    a = ap.parse_args()
    lik = jmv if a.backend == 'mv' else jl
    t0 = time.time()

    D, sp, cfg, _ = build('s2', 312, a.rep, au=0.70, model='M3k',
                          aU=a.aU, asigT=0.0, fix_asigT=True)
    D2 = D
    kw = dict(omega=True, ip=True, alpha_O=True, io=True, io_ks=(2,),
              fix_kappa_CR=float(cfg['kappa_CR']), fix_alpha_sigT=0.0)
    if a.stage_model == 'M3d':
        kw['diag_v'] = True
    else:
        kw['block_cov'] = True
    spd = jl.Spec(**kw)
    wide = (a.width == 'wide')
    wd = make_w(spd, wide)
    wf = make_w(sp, wide)
    v0d = init_params(D, spd)
    rd = fit_one(D, spd, v0d, lik, a.maxiter, w=wd)
    rec = dict(rep=a.rep, backend=a.backend, width=a.width,
               stage_model=a.stage_model,
               sec_stage=time.time() - t0)
    if rd is None:
        rec['stage_fail'] = True
        print(json.dumps(rec, indent=2, default=float))
        return
    hbs, tops, dss = box_metrics(rd['vhat'], v0d, spd, wd)
    rec.update(ll_stage=rd['loglik'], ginf_stage=rd.get('grad_inf'),
               nit_stage=rd.get('nit'), hb_stage=hbs,
               top_stage=tops, disp_stage=dss)

    p = jl.unpack(rd['vhat'], spd)
    Sg = np.asarray(p['Sigma'])
    p['L'] = np.linalg.cholesky(Sg)
    vstart_full = jl.pack(p, sp)
    v0 = init_params(D2, sp)
    rec['ll_mapped'] = ull(D2, sp, vstart_full, lik)
    rec['dmap'] = float(np.max(np.abs(vstart_full - v0) / widths(sp)))

    rf = fit_one(D2, sp, vstart_full, lik, a.maxiter, w=wf)
    if rf is None:
        rec['full_fail'] = True
    else:
        v = rf['vhat']
        hb, top, dd = box_metrics(v, v0, sp, wf)
        acc_ll, acc_g, acc_gain_ = acc_gain(jf, D2, sp, lik, v)
        rec.update(ll_full=ull(D2, sp, v, lik), acc_ll=acc_ll,
                   acc_g=acc_g, acc_gain=acc_gain_,
                   ll_obj=rf.get('loglik'), ginf=rf.get('grad_inf'),
                   gain=rf.get('gain_pred'), nit=rf.get('nit'),
                   nfev=rf.get('nfev'), hb=hb, top_final=top, dbox=dd,
                   alpha_sigD=np.asarray(jl.unpack(v, sp)['alpha_sigD']).tolist(),
                   sec_total=time.time() - t0)
        if a.save_v:
            np.savez(a.save_v, v=v, v_start_full=vstart_full,
                     v0=v0, w=wf)
    print(json.dumps(rec, ensure_ascii=False, indent=2, default=float))
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            json.dump(rec, f, ensure_ascii=False, indent=2, default=float)


if __name__ == '__main__':
    main()
