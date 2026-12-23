# -*- coding: utf-8 -*-
"""正式重复的初值规则 (方案 §9): 只读 D 的观测部分, 不读真值 cfg。

规则是**预先固定**的, 全部由矩估计给出:

P1 (纵向)
  - 每个标志物先做合并 OLS y ~ 1 + t, 再把残差按个体拆成
    个体内方差 w_k (残差平方和 / 自由度) 与个体间截距方差 bvar_k、
    斜率方差 vvar_k (扣掉抽样方差)。
  - 模型里 theta 的尺度被 L[0,0]=1 钉死 (Var(u0)=1), 故
        b_k = sqrt(bvar_k),  tau0_k = log(w_k),  Var(v_k) = vvar_k.
  - omega_k 的尺度取个体内 log 残差方差的跨个体标准差 (下限 0.05)。

P4 (竞争风险)
  - 每个原因做 Weibull 图回归: log(-log S_hat(t)) = k log t - k log eta,
    S_hat 为把另一原因当删失的 KM 估计, 只在 S_hat∈[0.02,0.98] 上取点。

P3a/P3b
  - 协议分量沿用"每个协议点放行一次访视"的换算, 非计划强度取固定默认
    0.15 次/年 (预先固定, 不从数据估); pi0_k = logit(观测记录率)。

关联参数 (alpha_theta / alpha_sigma / gamma / alpha_O / gamma_O) 一律从 0 起,
即"无信息性"起步 —— 这是分析者在数据上默认会用的起点。

用法:
  python -u _init_data.py --dgp s2 --aU 0.10 --rep 4     # 自检, 打印 ll
"""
import argparse

import numpy as np

K_ = None


def _km(tau, d):
    """单原因 KM 估计。返回 (times, S_hat) 在事件时刻上。"""
    o = np.argsort(tau)
    t, e = np.asarray(tau, float)[o], np.asarray(d, float)[o]
    n = t.size
    at_risk = n - np.arange(n)
    # 事件时刻上合并同刻
    s, surv = 1.0, []
    out_t, out_s = [], []
    for i in range(n):
        if e[i] > 0:
            s *= (1.0 - e[i] / at_risk[i])
        if i + 1 < n and t[i + 1] == t[i]:
            continue
        out_t.append(t[i]); out_s.append(s)
    return np.asarray(out_t), np.asarray(out_s)


def _weibull_init(tau, d, kappa0=1.0, eta0=None):
    """Weibull 图回归取 (kappa, eta)。失败则退回固定值。"""
    t, s = _km(tau, d)
    m = (s > 0.02) & (s < 0.98) & (t > 0)
    if m.sum() < 3:
        return kappa0, (float(eta0) if eta0 else float(np.mean(tau)))
    x = np.log(t[m])
    y = np.log(-np.log(s[m]))
    A = np.column_stack([np.ones_like(x), x])
    c = np.linalg.lstsq(A, y, rcond=None)[0]
    k = float(c[1])
    if not np.isfinite(k) or k <= 0.05:
        k = kappa0
    eta = float(np.exp(-c[0] / k))
    if not np.isfinite(eta) or eta <= 0:
        eta = float(np.mean(tau))
    return k, eta


def init_params(D, sp, a_U0=0.15):
    K, N, S = sp.K, int(D['N']), sp.slices
    v = np.zeros(sp.pdim)
    y, R, t, rid = D['y'], D['R'], D['t'], D['rid']

    mu = np.zeros(K)
    slop = np.zeros(K)
    wvar = np.zeros(K)
    bvar = np.zeros(K)
    vvar = np.zeros(K)
    omsd = np.zeros(K)
    rec = np.zeros(K)

    for k in range(K):
        m = R[:, k] > 0
        n_k = m.sum()
        rec[k] = m.mean()
        yk, tk, ik = y[m, k], t[m], rid[m]
        mu[k] = yk.mean()
        X = np.column_stack([np.ones(n_k), tk])
        c = np.linalg.lstsq(X, yk, rcond=None)[0]
        slop[k] = c[1]

        n_i = np.bincount(ik, minlength=N).astype(float)
        sy = np.bincount(ik, weights=yk, minlength=N)
        st_ = np.bincount(ik, weights=tk, minlength=N)
        st2 = np.bincount(ik, weights=tk ** 2, minlength=N)
        sty = np.bincount(ik, weights=tk * yk, minlength=N)
        syy = np.bincount(ik, weights=yk ** 2, minlength=N)
        ok = n_i >= 3
        den = n_i * st2 - st_ ** 2
        good = ok & (den > 1e-8)
        with np.errstate(invalid='ignore', divide='ignore'):
            sl_i = np.where(good, (n_i * sty - st_ * sy) / np.where(good, den, 1), np.nan)
            ic_i = (sy - sl_i * st_) / np.where(n_i > 0, n_i, 1)
            sse_i = np.where(ok, syy - 2 * ic_i * sy - 2 * sl_i * sty
                             + n_i * ic_i ** 2 + 2 * ic_i * sl_i * st_
                             + sl_i ** 2 * st2, np.nan)
        df = np.maximum(n_i - 2, 1)
        wvar[k] = np.nansum(np.where(ok, sse_i, 0.0)) / max(np.sum(df[ok]), 1.0)
        wvar[k] = max(wvar[k], 1e-8)

        # 个体间: 扣掉抽样方差
        bvar[k] = max(np.nanvar(ic_i[ok]) - wvar[k] * np.mean(1.0 / n_i[ok]), 1e-10)
        vvar[k] = max(np.nanvar(sl_i[good]) - wvar[k] / max(np.mean(den[good] / n_i[good] / n_i[good]), 1e-10),
                      1e-10)
        # 个体内 log 方差的跨个体离散
        msr = np.where(ok, sse_i / df, np.nan)
        lg = np.log(np.maximum(msr[ok], 1e-12))
        omsd[k] = max(float(np.nanstd(lg, ddof=1)) if lg.size > 2 else 0.0, 0.05)

    b = np.sqrt(bvar)
    b = np.maximum(b, 1e-3)
    # b_1 走 exp (符号约定), 其余自由
    v[S['b']][0] = np.log(b[0])
    v[S['b']][1:] = b[1:]
    v[S['b00']] = mu[0] / b[0]
    v[S['a']] = mu[1:] - b[1:] * v[S['b00']]
    v[S['b10']] = slop[0] / b[0]                     # 参照标志物的斜率定 b10
    v[S['b01']] = 0.0
    v[S['b11']] = 0.0
    v[S['b20']] = 0.0
    v[S['tau0']] = np.log(wvar)
    v[S['tau1']] = 0.0

    # L: 对角 = 各随机效应的 sd, 交叉元 0
    L = np.zeros(sp.Q0)
    L[0] = 1.0
    L[list(sp.i_v)] = np.sqrt(vvar)
    L[list(sp.i_om)] = omsd
    for t_, (i, j) in enumerate(sp.L_idx):
        v[S['L']][t_] = np.log(max(L[i], 1e-4)) if i == j else 0.0

    # 关联: 无信息性起步
    v[S['alpha_theta']] = 0.0
    if sp.omega:
        v[S['alpha_sigD']] = 0.0
        v[S['alpha_sigT']] = 0.0
    v[S['gamma']] = 0.0
    v[S['kappa_CR']] = 0.0

    # P4 基线: Weibull 图回归
    for r in range(2):
        kk, ee = _weibull_init(D['tau'], D['d'][:, r])
        v[S['kappa']][r] = np.log(kk)
        v[S['eta']][r] = np.log(ee)

    if sp.has_bO:
        v[S['log_sigma_O']] = np.log(0.7)
    if sp.ip:
        sig_S = 30.0 / 365.25
        v[S['log_sigma_S']] = np.log(sig_S)
        v[S['log_a_S']] = np.log(1.0 / (sig_S * np.sqrt(2 * np.pi)))
        v[S['log_a_U']] = np.log(a_U0)
        v[S['b_U']] = 0.0
        v[S['gamma_O']] = 0.0
        if sp.alpha_O:
            v[S['alpha_O']] = 0.0
    if sp.io:
        p = np.clip(rec[list(sp.io_ks)], 1e-4, 1 - 1e-4)
        v[S['pi0']] = np.log(p / (1 - p))
        v[S['pi1']] = 0.0
    return v


if __name__ == '__main__':
    import jmlik as jl
    import jmfit as jf
    from _sim_reps import build

    ap = argparse.ArgumentParser()
    ap.add_argument('--dgp', default='s2')
    ap.add_argument('--N', type=int, default=312)
    ap.add_argument('--aU', type=float, default=0.10)
    ap.add_argument('--asigD1', type=float, default=None)
    ap.add_argument('--rep', type=int, default=4)
    ap.add_argument('--model', default='M3k')
    a = ap.parse_args()

    D, sp, cfg, mod = build(a.dgp, a.N, a.rep, 0.70, a.model, a.asigD1, a.aU)
    vd = init_params(D, sp)
    vt = jl.params_from_truth(cfg, sp)
    obj = jf.Objective(D, sp, lik=jl, safe=False, warm=True)

    def ll_of(v):
        obj.scale = None
        obj.preset_scale(v, mode='forward', how='auto')
        try:
            return -float(obj.f(obj.to_w(v)))
        except Exception as e:
            return np.nan

    print('数据初值 ll=%.2f   真值 ll=%.2f' % (ll_of(vd), ll_of(vt)))
    for nm, sl in sp.slices.items():
        d = np.max(np.abs(vd[sl] - vt[sl])) if sl.stop > sl.start else 0.0
        print('  %-14s 数据 %-28s 真值 %-28s |差|%.3f'
              % (nm, np.round(vd[sl], 3), np.round(vt[sl], 3), d))
