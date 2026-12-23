# -*- coding: utf-8 -*-
"""Protocol v1 numerical runner for VW40 scenario (S1 settings + Corr(v_ik, omega_ik)=0.40).

Stages:
  A standard box + data start
  B wide box + data start
  C M3d -> M3k + wide box
  D M3b -> M3k + wide box
  E polish is explicit inside fit_candidate, with pre/post recorded
  F audit at the endpoint; early stop only when point+interval valid

Truth values are never used.  One JSON per repetition/backend.
"""
import argparse
import json
import time

import numpy as np

import jmfit as jf
import jmlik as jl
import jmlik_mv as jmv
from _sim_reps import (acc_gain, start_fit, fit_polish_restart,
                       _freedim, MODELS)


def build_vw(rep, N=500):
    import _simdgp_vw as sg
    from _pilot_kcr import seed_of
    import jmlik as jl
    cfg = sg.scen_config('S2VW40', N=N, seed=seed_of(rep))
    cfg['a_U'] = 0.10
    cfg['alpha_sigT'] = 0.0
    D = jl.prep_flat(sg.simulate(cfg))
    kw = dict(MODELS['M3k'])
    kw['io_ks'] = (2,)
    kw['fix_kappa_CR'] = float(cfg['kappa_CR'])
    kw['fix_alpha_sigT'] = 0.0
    return D, jl.Spec(**kw), cfg, jl
from _init_data import init_params
from _boxobj import BoxObjective, widths
from _diag_stage import make_w, box_metrics


def unpen_ll(D, sp, v, lik):
    o = jf.Objective(D, sp, safe=False, warm=True, lik=lik)
    o.scale = None
    o.preset_scale(v, mode='forward', how='auto')
    return -float(o.f(o.to_w(v)))


def fit_candidate(D, sp, vinit, lik, maxiter, w):
    """One fixed protocol candidate; polish is explicit, not hidden."""
    vs, _, _ = start_fit(jf, lik, D, sp, vinit, box_w=w)
    r0 = None
    for att in range(2):
        obj = BoxObjective(D, sp, lik=lik, safe=True, warm=True)
        obj.set_box(vinit, w=w)
        vstart = vs if att == 0 else jf._jitter(vs, 20261203, att, frac=0.15)
        try:
            r0 = jf.fit(D, sp, vstart, maxiter=maxiter, gtol=1e-4,
                        method='BFGS', gmode='forward', gh=1e-7,
                        lik=lik, obj=obj, verbose=False)
            break
        except Exception:
            r0 = None
    if r0 is None:
        return None, None
    pre = dict(pre_polish_ll=unpen_ll(D, sp, r0['vhat'], lik),
               optimizer_grad_inf=r0.get('grad_inf'),
               optimizer_gain_pred=r0.get('gain_pred'),
               nit=r0.get('nit'), nfev=r0.get('nfev'))
    r1 = fit_polish_restart(jf, D, sp, lik, vinit, r0, maxiter, box_w=w)
    return r1, pre


def audit(D, sp, lik, v, v0, w, mod):
    ll, g, gain = acc_gain(jf, D, sp, lik, v)
    hb, top, dd = box_metrics(v, v0, sp, w)
    rec = dict(ll=float(ll),
               endpoint_score_recomputed=float(g),
               endpoint_score_field='inf_norm',
               endpoint_gain_recomputed=float(gain),
               hb=hb, top=top, dbox=dd,
               alpha_sigD=np.asarray(mod.unpack(v, sp)['alpha_sigD']).tolist())
    try:
        o = jf.Objective(D, sp, safe=False, warm=True, lik=lik)
        o.scale = None
        o.preset_scale(v, mode='forward', how='auto')
        S, _ = o.scores(o.to_w(v))
        names, C, rank, cond, ok = jf.nat_cov(lik, sp, v, S)
        se = dict(zip(names, np.sqrt(np.diag(C))))
        se_a = float(se.get('alpha_sigD[0]', se.get('alpha_sigD', np.nan)))
        rec.update(rank=int(rank), cond=float(cond), natok=bool(ok),
                   se_alpha=se_a,
                   interval_valid=bool(not hb and rank == _freedim(sp)
                                       and np.isfinite(cond) and cond <= 1e9
                                       and np.isfinite(se_a) and se_a > 0))
    except Exception as e:
        rec.update(rank=-1, cond=np.nan, natok=False, se_alpha=np.nan,
                   interval_valid=False,
                   err='%s: %s' % (type(e).__name__, str(e)[:100]))
    rec['point_valid'] = bool(not hb and np.isfinite(ll)
                              and np.isfinite(gain) and gain <= 0.05)
    rec['interval_valid'] = bool(rec['point_valid']
                                 and rec.get('interval_valid', False))
    return rec


def stage_spec(cfg, kind):
    kw = dict(omega=True, ip=True, alpha_O=True, io=True, io_ks=(2,),
              fix_kappa_CR=float(cfg['kappa_CR']), fix_alpha_sigT=0.0)
    if kind == 'M3d':
        kw['diag_v'] = True
    else:
        kw['block_cov'] = True
    return jl.Spec(**kw)


def run_rep(rep, scen, backend, maxiter=200):
    lik = jmv if backend == 'mv' else jl
    D, sp, cfg, mod = build_vw(rep, N=500)
    v0 = init_params(D, sp)
    ws = widths(sp)
    ww = make_w(sp, True)
    out = dict(rep=rep, scen=scen, backend=backend, candidates={},
               protocol='vw40-20261218')

    def add(label, r, pre, v, center, w, t0):
        rec = audit(D, sp, lik, v, center, w, mod)
        rec.update(pre_polish=pre,
                   optimizer_gain_pred=r.get('gain_pred'),
                   nfev=r.get('nfev'), nit=r.get('nit'),
                   sec=time.time() - t0)
        out['candidates'][label] = rec
        return rec

    def fail(label, msg, t0):
        out['candidates'][label] = dict(
            err=msg, point_valid=False, interval_valid=False, hb=None,
            sec=time.time() - t0, stop_reason='fit_failed_' + label)
        return out['candidates'][label]

    for label, mode in (('A_std_data', 'data_std'),
                        ('B_wide_data', 'data_wide'),
                        ('C_M3d', 'M3d'), ('D_M3b', 'M3b')):
        t0 = time.time()
        if mode == 'data_std':
            r, pre = fit_candidate(D, sp, v0, lik, maxiter, ws)
            if r is not None:
                add(label, r, pre, r['vhat'], v0, ws, t0)
            else:
                fail(label, 'fit_candidate returned None', t0)
        elif mode == 'data_wide':
            r, pre = fit_candidate(D, sp, v0, lik, maxiter, ww)
            if r is not None:
                add(label, r, pre, r['vhat'], v0, ww, t0)
            else:
                fail(label, 'fit_candidate returned None', t0)
        else:
            spd = stage_spec(cfg, mode)
            wd = make_w(spd, True)
            rd, _ = fit_candidate(D, spd, init_params(D, spd), lik, maxiter, wd)
            if rd is None:
                fail(label, 'stage fit failed', t0)
            else:
                p = jl.unpack(rd['vhat'], spd)
                p['L'] = np.linalg.cholesky(np.asarray(p['Sigma']))
                vstart = jl.pack(p, sp)
                rf, pre = fit_candidate(D, sp, vstart, lik, maxiter, ww)
                if rf is None:
                    fail(label, 'full fit failed', t0)
                else:
                    rec = add(label, rf, pre, rf['vhat'], v0, ww, t0)
                    rec['stage_ll'] = float(rd['loglik'])
        c = out['candidates'].get(label, {})
        if c.get('point_valid') and c.get('interval_valid'):
            out['stop_reason'] = 'early_stop_' + label
            break
    out.setdefault('stop_reason', 'exhausted')

    # candidate-level gaps and target spread
    cands = [(k, c) for k, c in out['candidates'].items() if 'll' in c]
    if cands:
        best_ll = max(c['ll'] for _, c in cands)
        for k, c in cands:
            c['obj_gap'] = float(best_ll - c['ll'])
        a1 = [c['alpha_sigD'][0] for _, c in cands
              if c.get('alpha_sigD')]
        if len(a1) >= 2:
            spread = float(max(a1) - min(a1))
            out['alpha_spread'] = spread
            out['alpha_stable'] = bool(np.isfinite(spread) and spread <= 0.10)
        else:
            out['alpha_spread'] = np.nan
            out['alpha_stable'] = None
            out['alpha_stable_note'] = 'less_than_two_candidates'
    else:
        out['alpha_spread'] = np.nan
        out['alpha_stable'] = None

    qualified = [(k, c) for k, c in cands
                 if c.get('point_valid') and c.get('interval_valid')]
    point_ok = [(k, c) for k, c in cands if c.get('point_valid')]
    nohb = [(k, c) for k, c in cands if not c.get('hb', True)]
    pool = qualified or point_ok or nohb or cands
    if pool:
        k, c = max(pool, key=lambda kc: kc[1]['ll'])
        out['selected'] = k
        out['selected_ll'] = c['ll']
        out['selected_alpha'] = c['alpha_sigD']
        out['selected_status'] = ('qualified' if qualified else
                                  'point_only' if point_ok else
                                  'no_hb' if nohb else 'all_failed')
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scen', choices=('VW40',), required=True)
    ap.add_argument('--backend', choices=('lap', 'mv'), required=True)
    ap.add_argument('--reps', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--maxiter', type=int, default=200)
    ap.add_argument('--resume', action='store_true')
    a = ap.parse_args()
    reps = []
    for part in a.reps.split(','):
        if '-' in part:
            lo, hi = part.split('-')
            reps.extend(range(int(lo), int(hi) + 1))
        else:
            reps.append(int(part))
    done = set()
    if a.resume:
        try:
            for line in open(a.out, encoding='utf-8'):
                try:
                    done.add(int(json.loads(line)['rep']))
                except Exception:
                    pass
        except FileNotFoundError:
            pass
    mode = 'a' if a.resume else 'w'
    with open(a.out, mode, encoding='utf-8') as f:
        for rep in reps:
            if rep in done:
                print('rep', rep, 'already done', flush=True)
                continue
            try:
                rec = run_rep(rep, a.scen, a.backend, a.maxiter)
            except Exception as e:
                rec = dict(rep=rep, scen=a.scen, backend=a.backend,
                           protocol='vw40-20261218', candidates={},
                           stop_reason='top_level_exception',
                           error='%s: %s' % (type(e).__name__, str(e)[:300]))
            f.write(json.dumps(rec, ensure_ascii=False, default=float) + '\n')
            f.flush()
            print('rep', rep, 'stop', rec.get('stop_reason'),
                  'selected', rec.get('selected'),
                  rec.get('selected_status'), rec.get('selected_ll'),
                  flush=True)


if __name__ == '__main__':
    main()
