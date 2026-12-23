# -*- coding: utf-8 -*-
"""判定实验: alpha_sigma 的偏倚是不是 kappa_CR 撞边界造成的。

诊断 (2026-10-26):
  S1 (n_i=5.7) 30 次 -> a_sigD = (1.00, 0.69, 0.83), 真值 (0.30, 0.25, 0.35)
  S1D/S1E (n_i=10-12) 各 3 次 -> a_sigD 减半, 但 6 次里 5 次 kappa_CR = 0

风险随机截距是 alpha_theta*u0 + sum_k a_sigk*omega_k + c, 三项都是时不变的
个体效应, 只有"omega 由纵向数据测出"这一件事能把它们分开。一旦 kappa_CR
被压到边界 0, c 被关掉, 剩下的个体异质性就只能由 a_sigma 吸收 —— 偏倚是
这么来的。

而经验部分本来就不估 kappa_CR (PBC 上剖面似然全距 0.86 nat, jmlik.Spec
的注释里有记录), 固定为 0.25。故模拟研究用不固定的估计器, 与论文实际
使用的那一个**不是同一个估计器**。

本脚本在 S1 上并排跑两臂, 唯一差别是 kappa_CR 估或不估:
  arm 'free'  Spec(omega=True)
  arm 'fix'   Spec(omega=True, fix_kappa_CR=<truth>)

若 'fix' 下 a_sigma 的偏倚消失 -> 弱识别是 kappa_CR 的边界拉出来的, 不是
alpha_sigma 本身的结构性问题, 主表可以直接用论文实际使用的估计器。

用法:
  python -u _pilot_kcr.py --nrep 8 --nproc 8
  python -u _pilot_kcr.py --nrep 8 --asig 1.0,0.6,0.8      # 重标定真值
  python -u _pilot_kcr.py --nrep 8 --au 0.70                # 加密访视 (S1D)
"""
import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

BASE = os.path.dirname(os.path.abspath(__file__))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

N_MAX = 600
GAIN_TOL = 1e-2
PLATEAU_TOL = 5e-2


def seed_of(rep, seed0=20261007):
    """与 run_sim.py:303 逐字一致 (scen[1]='1' -> ord('1')=49)."""
    return int(seed0) + 100003 * int(rep) + ord('1') * 1000003


def build(rep, N, asig, au, kcr, asigT=None, athT=None, sdv=None):
    import simdgp as sg

    seed = seed_of(rep)
    # 模拟端至少 N_MAX 个人, 再按 N 抽样。N > N_MAX 时必须放大模拟规模:
    # 原来写死 N_MAX 会让 N=624 与 N=1248 拿到**同一份 600 人数据** (N 阶梯
    # 在 600 以上失效, 两份结果逐位相同)。N <= N_MAX 时仍走原路径, 逐位不变。
    cfg = sg.s1_config(N=max(N_MAX, int(N)), seed=seed)
    cfg['scenario'] = 'S1P'
    if sdv is not None:
        # sd_v 是 v_ik 的标准差向量; rho_v 是 corr(u0, v_k)。设 sdv=0 且
        # rho_v=0 即"数据里没有 v", 但估计端仍保留 v 的 K 维 —— 用来判断
        # Laplace 误差有多少来自这 3 个只进测量方程的维。
        cfg['sd_v'] = np.full(3, float(sdv))
        cfg['rho_v'] = 0.0
    if asig is not None:
        cfg['alpha_sigD'] = np.asarray(asig, float)
    if asigT is not None:
        cfg['alpha_sigT'] = float(asigT)
    if athT is not None:
        cfg['alpha_thetaT'] = float(athT)
    if kcr is not None:
        cfg['kappa_CR'] = float(kcr)
    if au is not None:
        cfg['a_U'] = float(au)
    rec = sg.simulate(cfg)
    if N < cfg['N']:
        perm = np.random.default_rng(seed ^ 0x5EED1A55).permutation(cfg['N'])
        rec = sg.subset_rec(rec, perm[:N])
        cfg = rec['true']
    return rec, cfg


def worker(job):
    import jmlik as jl
    import jmfit as jf

    rep, arm, N, asig, au, kcr, fix, asigT, athT = job
    t0 = time.time()
    rec, cfg = build(rep, N, asig, au, kcr, asigT=asigT, athT=athT)
    D = jl.prep_flat(rec)
    sp = jl.Spec(omega=True, fix_kappa_CR=(float(kcr) if fix else None))
    v0 = jl.params_from_truth(cfg, sp)
    obj = jf.Objective(D, sp, safe=True)
    v = v0.copy()
    ll_prev, out = -np.inf, None
    for st in range(3):
        out = jf.fit(D, sp, v, maxiter=100, gtol=1e-4, verbose=False,
                     obj=obj, method='BFGS')
        v = out['vhat']
        gp = float(out.get('gain_pred', np.nan))
        if out['grad_inf'] <= 1e-4 or (st >= 1 and np.isfinite(gp)
                                       and gp < GAIN_TOL):
            break
        if st >= 1 and out['loglik'] - ll_prev < PLATEAU_TOL:
            break
        ll_prev = out['loglik']
    # BHHH 标准误
    S, _ = obj.scores(obj.to_w(v))
    se, _, _ = jf.se_bhhh(S)
    p = jl.unpack(v, sp)
    S_ = sp.slices
    res = dict(rep=rep, arm=arm, sec=time.time() - t0,
               ll=float(out['loglik']), conv=bool(out['grad_inf'] <= 1e-3),
               asD=p['alpha_sigD'].copy(), asT=float(p['alpha_sigT']),
               ath=p['alpha_theta'].copy(),
               kcr=float(p['kappa_CR']),
               se_asD=se[S_['alpha_sigD']].copy())
    if not fix:
        res['se_kcr'] = float(se[S_['kappa_CR'].start])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--nrep', type=int, default=8)
    ap.add_argument('--nproc', type=int, default=8)
    ap.add_argument('--N', type=int, default=312)
    ap.add_argument('--asig', default=None,
                    help='覆盖 alpha_sigD 真值, 逗号分隔; 默认用 s1_config 的')
    ap.add_argument('--au', type=float, default=None,
                    help='覆盖非计划访视强度 a_U (0.10 原始, 0.35/0.70 加密)')
    ap.add_argument('--kcr', type=float, default=0.25, help='两臂共用的 kappa_CR 真值')
    ap.add_argument('--asigT', type=float, default=None,
                    help='覆盖移植侧 alpha_sigmaT 真值 (默认 0.20)')
    ap.add_argument('--athT', type=float, default=None,
                    help='覆盖移植侧 alpha_thetaT 真值 (默认 0.70)')
    a = ap.parse_args()
    asig = None if a.asig is None else [float(x) for x in a.asig.split(',')]
    tT = 0.20 if a.asigT is None else float(a.asigT)

    jobs = []
    for rep in range(a.nrep):
        jobs.append((rep, 'free', a.N, asig, a.au, a.kcr, False, a.asigT, a.athT))
        jobs.append((rep, 'fix', a.N, asig, a.au, a.kcr, True, a.asigT, a.athT))
    print(f'  {len(jobs)} 次拟合, {a.nproc} 进程   a_sig={asig or "默认"}'
          f'  a_sigT={tT}  a_U={a.au or "默认"}  kappa_CR={a.kcr}', flush=True)

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=a.nproc) as ex:
        res = list(ex.map(worker, jobs))
    print(f'  总用时 {time.time()-t0:.0f}s\n')

    truth = np.array(asig) if asig else np.array([0.30, 0.25, 0.35])
    for arm in ('free', 'fix'):
        R = [r for r in res if r['arm'] == arm]
        A = np.array([r['asD'] for r in R])
        SE = np.array([r['se_asD'] for r in R])
        K = np.array([r['kcr'] for r in R])
        print(f'=== arm {arm}  (n={len(R)}, 中位 {np.median([r["sec"] for r in R]):.0f}s, '
              f'收敛 {sum(r["conv"] for r in R)}/{len(R)}) ===')
        for k in range(3):
            print(f'  a_sigD[{k}]  真值 {truth[k]:.2f}  均值 {A[:,k].mean():.3f}  '
                  f'bias {A[:,k].mean()-truth[k]:+.3f}  ESE {A[:,k].std(ddof=1):.3f}  '
                  f'ASE {SE[:,k].mean():.3f}  bias/ESE {(A[:,k].mean()-truth[k])/max(A[:,k].std(ddof=1),1e-9):+.2f}')
        print(f'  alpha_theta  真值 (0.90, 0.70)  均值 ({np.mean([r["ath"][0] for r in R]):.3f}, '
              f'{np.mean([r["ath"][1] for r in R]):.3f})')
        print(f'  kappa_CR     真值 {a.kcr}  均值 {K.mean():.4f}  '
              f'[{"固定" if arm=="fix" else "估"}]')
        print(f'  a_sigT       真值 {tT:.2f}  均值 {np.mean([r["asT"] for r in R]):.3f}\n')


if __name__ == '__main__':
    main()
