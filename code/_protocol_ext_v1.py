# -*- coding: utf-8 -*-
"""Protocol v1 numerical sequence with 312+188 extension / S2 N200,N800 fresh data (ext-20261219).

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
from _sim_reps import (build, acc_gain, start_fit, fit_polish_restart,
                       _freedim, MODELS)
import _simdgp_frozen_v1 as sg_frozen
from _pilot_kcr import seed_of
from _init_data import init_params
from _boxobj import BoxObjective, widths
from _diag_stage import make_w, box_metrics



_EXT_SPECS = {
    'S1_N500': dict(base='S1', mode='extend', N=500, aU=0.10, asigD=(0.30, 0.25, 0.35)),
    'S2_N500': dict(base='S2', mode='extend', N=500, aU=0.50, asigD=(0.30, 0.25, 0.35)),
    'S3_N500': dict(base='S3', mode='extend', N=500, aU=0.10, asigD=(0.00, 0.25, 0.35)),
    'S2_N200': dict(base='S2', mode='fresh', N=200, aU=0.50, asigD=(0.30, 0.25, 0.35)),
    'S2_N800': dict(base='S2', mode='fresh', N=800, aU=0.50, asigD=(0.30, 0.25, 0.35)),
}
_SCEN_OFFSET = {'S1_N500': 1, 'S2_N500': 2, 'S3_N500': 3}


def _base_cfg(N, seed, aU, asigD):
    cfg = sg_frozen.scen_config('S2', N=N, seed=seed)
    cfg['a_U'] = float(aU)
    cfg['alpha_sigD'] = np.asarray(asigD, dtype=float)
    cfg['alpha_sigT'] = 0.0
    return cfg


def merge_recs(r1, r2):
    """Merge two individual-level simulated records into one, remapping ids."""
    n1 = len(r1['tau']); n2 = len(r2['tau'])
    out = {}
    for k in ('tau', 'delta', 'Ccens', 'A', 'B', 'C', 'u0', 'v', 'zeta', 'omega',
              'bO', 'c', 'z', 'x', 'trt', 'age'):
        out[k] = np.concatenate([np.asarray(r1[k]), np.asarray(r2[k])], axis=0)
    out['visits'] = [list(x) for x in r1['visits']] + [list(x) for x in r2['visits']]
    out['vlab'] = [list(x) for x in r1['vlab']] + [list(x) for x in r2['vlab']]
    out['id'] = np.concatenate([np.asarray(r1['id'], dtype=int),
                                np.asarray(r2['id'], dtype=int) + n1])
    for k in ('t', 'theta_obs', 'y', 'yobs', 'R', 'sigma2'):
        out[k] = np.concatenate([np.asarray(r1[k]), np.asarray(r2[k])], axis=0)
    cfg = dict(r1.get('true', {}))
    cfg['N'] = n1 + n2
    out['true'] = cfg
    return out


def _data_summary(rec):
    true = rec.get('true', {})
    N = int(len(rec['tau'])); K = int(true.get('K', 3))
    n_i = np.asarray([len(w) for w in rec['visits']], dtype=float)
    R = np.asarray(rec['R'], dtype=float)
    delta = np.asarray(rec['delta'], dtype=int)
    row_stats = dict(
        N=N, K=K, n_rows=int(len(rec['t'])),
        visits_total=int(n_i.sum()),
        visits_mean=float(n_i.mean()) if N else float('nan'),
        visits_median=float(np.median(n_i)) if N else float('nan'),
        visits_min=int(n_i.min()) if N else 0,
        visits_max=int(n_i.max()) if N else 0,
        effective_measurements_by_marker=[float(x) for x in R.sum(axis=0)],
        effective_measurements_mean_by_marker=[float(x / N) for x in R.sum(axis=0)] if N else [],
        effective_measurements_total=int(R.sum()),
        missing_proportion_overall=float(1.0 - R.mean()) if R.size else float('nan'),
        missing_proportion_by_marker=[float(1.0 - x) for x in R.mean(axis=0)] if R.size else [],
        death=int((delta == 1).sum()), transplant=int((delta == 2).sum()),
        censored=int((delta == 0).sum()),
        death_proportion=float((delta == 1).mean()) if N else float('nan'),
        transplant_proportion=float((delta == 2).mean()) if N else float('nan'),
        censoring_proportion=float((delta == 0).mean()) if N else float('nan'),
    )
    return row_stats


def _truth_covariance(cfg):
    K = int(cfg.get('K', 3))
    sd_v = np.asarray(cfg['sd_v'], dtype=float)
    delta = np.asarray(cfg['delta'], dtype=float)
    S = np.zeros((2 * K + 1, 2 * K + 1))
    S[0, 0] = 1.0
    S[1:K + 1, 1:K + 1] = np.diag(sd_v ** 2)
    S[K + 1:, K + 1:] = np.diag(delta ** 2)
    for k in range(K):
        S[0, 1 + k] = S[1 + k, 0] = float(cfg.get('rho_v', 0.0)) * sd_v[k]
    return S.tolist()


def build_ext(rep, scen):
    spec = _EXT_SPECS[scen]
    base = spec['base']; N = int(spec['N'])
    asigD = spec['asigD']; aU = spec['aU']
    meta = dict(rep=int(rep), scen=scen, base=base, mode=spec['mode'], N=N,
                K=3, data_protocol='ext-20261219',
                generation='frozen_simdgp_v1')
    if spec['mode'] == 'extend':
        n_old = 312; n_new = N - n_old
        seed_old = int(seed_of(rep))
        seed_new = int(900000000 + 100003 * int(rep) + _SCEN_OFFSET[scen] * 1000003)
        cfg_old = _base_cfg(n_old, seed_old, aU, asigD)
        rec_old = sg_frozen.simulate(cfg_old)
        cfg_new = _base_cfg(n_new, seed_new, aU, asigD)
        rec_new = sg_frozen.simulate(cfg_new)
        rec = merge_recs(rec_old, rec_new)
        cfg = dict(rec['true'])
        cfg.update(scenario=scen, N=N, seed=seed_old, alpha_sigD=np.asarray(asigD, float),
                   alpha_O=float(cfg_old['alpha_O']), a_U=float(aU), alpha_sigT=0.0)
        meta.update(batch='old312_plus_new188', old_N=int(n_old), new_N=int(n_new),
                    seed_old=seed_old, seed_new=seed_new,
                    old_batch='replayed_from_frozen_simdgp_v1',
                    new_batch='independent_rng_188')
    else:
        seed = int(seed_of(rep))
        cfg = _base_cfg(N, seed, aU, asigD)
        rec = sg_frozen.simulate(cfg)
        cfg = dict(rec['true'])
        cfg.update(scenario=scen, N=N, seed=seed, alpha_sigD=np.asarray(asigD, float),
                   alpha_O=float(cfg['alpha_O']), a_U=float(aU), alpha_sigT=0.0)
        meta.update(batch='fresh_single_batch', seed=seed, seed_old=None, seed_new=None)
    meta['truth'] = dict(alpha_sigD=[float(x) for x in asigD], alpha_O=float(cfg['alpha_O']),
                         a_U=float(aU), alpha_sigT=0.0, kappa_CR=float(cfg['kappa_CR']),
                         rho_v=float(cfg['rho_v']), sd_v=[float(x) for x in cfg['sd_v']],
                         delta=[float(x) for x in cfg['delta']],
                         lam=[float(x) for x in cfg.get('lam', np.zeros(3))],
                         Sigma_b=_truth_covariance(cfg))
    meta['data_summary'] = _data_summary(rec)
    D = jl.prep_flat(rec)
    kw = dict(MODELS['M3k'])
    kw['io_ks'] = (2,)
    kw['fix_kappa_CR'] = float(cfg['kappa_CR'])
    kw['fix_alpha_sigT'] = 0.0
    sp = jl.Spec(**kw)
    return D, sp, cfg, jl, meta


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
        p_all = jf.flatten_params(mod.unpack(v, sp))
        se_clean = {}
        ci_clean = {}
        for _nm, _val in p_all.items():
            _sev = se.get(_nm, np.nan)
            _sev = float(_sev) if np.isfinite(_sev) and _sev > 0 else None
            se_clean[_nm] = _sev
            ci_clean[_nm] = ([float(_val - 1.959963984540054 * _sev),
                              float(_val + 1.959963984540054 * _sev)] if _sev is not None else None)
        rec.update(rank=int(rank), cond=float(cond), natok=bool(ok),
                   se_alpha=se_a,
                   params={k: float(vv) for k, vv in p_all.items()},
                   se_params=se_clean,
                   ci_params=ci_clean,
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
    D, sp, cfg, mod, meta = build_ext(rep, scen)
    v0 = init_params(D, sp)
    ws = widths(sp)
    ww = make_w(sp, True)
    out = dict(rep=rep, scen=scen, backend=backend, candidates={},
               protocol='v1-20261203', extension_protocol='ext-20261219',
               n_subjects=int(cfg['N']), n_markers=int(cfg['K']),
               data_meta=meta, data_summary=meta.get('data_summary', {}))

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
    ap.add_argument('--scen', choices=('S1_N500', 'S2_N500', 'S3_N500', 'S2_N200', 'S2_N800'), required=True)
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
                           protocol='v1-20261203', extension_protocol='ext-20261219', candidates={},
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
