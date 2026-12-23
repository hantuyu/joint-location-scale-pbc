# -*- coding: utf-8 -*-
"""路线 Y: 把随机斜率 v 精确积掉之后的 Laplace 边际似然。

它为什么存在 (2026-10-26 实测):
  P1 的残差项是 (y - a - b*theta - v_k t)^2 / exp(omega),  v 与 omega 之间有
  **交叉项** (v 乘 t, 再整个除以 exp(omega))。于是联合对数似然在 (v, omega)
  上严重非二次, Laplace 把 v 维的曲率估错, 误差沿 omega 的边际传进 alpha_sigma。
  真值处的剖面 (余参数全固定):
      7 维 Laplace 峰在 s = 1.50, 重要性抽样 (近似精确) 与 4 维 Laplace
      都峰在 s = 1.00。
  偏倚是 alpha_sigma 的 2~5 倍, 且不随 N 消失 (它是 psi 的函数, 不是抽样噪声)。

数学:
  w = (u0, omega_1..omega_K),  Sigma = p['Sigma'] (仍是 (1+2K)x(1+2K) 全自由,
  参数个数不变; v 的先验协方差仍要估, 它决定 T S T'):
      A = Sigma[v,w] Sigma[w,w]^{-1}
      S = Sigma[v,v] - Sigma[v,w] Sigma[w,w]^{-1} Sigma[w,v]   (与 w 无关)
      v | w ~ N(A w, S)
  给定 (u0, omega), P1 的条件似然是 y 的高斯:
      y | v ~ N(m0 + u0*b_k + C_omega*omega,  diag(var) + T S T')
      T[(j,k), k'] = t_j 1{k'=k}
  对 v 精确积分 -> 仍是高斯, **没有引入任何新近似**。
  T S T' 用特征分解写成 (T G)(T G)' (S 半正定也可能奇异, 不能 Cholesky),
  再用矩阵行列式引理把 |C| 与 C^{-1} 收成 K x K 的小矩阵, 每个个体 O(n K^2)。

实现方式 (不改 jmlik 的积分块维度):
  b 仍是 (N, Q) 的 7 列, 但 v 那 K 列被"钉"在 0 —— 先验换成
      p(w) = N(0, Sigma_w,w)  x  prod_k N(0, 1/PREC_V)。
  v 方向上的梯度恒为 0 (P1 边际不含 v、P4 不含 v、P3 不含 v, 只剩先验项),
  所以牛顿步长恒为 0, b_v 精确停在 0。log|−H| 里多出的 K*log(PREC_V) 与
  先验归一化里多出的 +K*log(PREC_V) 精确抵消, 于是 laplace_all 返回的仍是
  真正的 (1+K) 维 Laplace 值 (连 0.5*Q*log(2pi) 的维数项都对), 可以直接与
  jmlik / m2lik 的边缘似然放在一张 AIC 表里。

与 jmlik 的关系:
  jmlik.terms_vec(D, b, p, sp, skip_p1=True) 给出 P4 + P3 (它们都不含 v),
  本模块补上 P1 的精确边际。默认路径完全不受影响。

用法:
  import jmlik_mv as jmv
  obj = jmfit.Objective(D, sp, lik=jmv)     # jmfit 会调用 lik.* 里的四个名字
  jmv.marginal_loglik(D, p, sp)             # 与 jmlik.marginal_loglik 同接口

自检:
  python -u jmlik_mv_selftest.py
"""
import numpy as np

import jmlik as jl

LOG2PI = np.log(2.0 * np.pi)

# v 的"钉住"精度。b_v 的梯度恒为 0, 所以这个数**不**影响众点位置; 它只影响
# jmlik._negdef 里的 eps = rel_eps * max(1, |最大负特征值|) = 1e-6 * PREC_V。
# 取 100 -> eps = 1e-4, 对量级 ~1 的正常曲率没有影响。不能取 1e8: 那样 eps
# 会被抬到 100, 把真正平坦 (曲率 < 100) 的方向整根翻掉, log|−H| 就错了。
PREC_V = 100.0

# 直接复用 jmlik 的参数化与工具函数: 参数向量、Spec、Sigma 的构造一个字都不改。
unpack = jl.unpack
_negdef = jl._negdef
_box = jl._box


# ================================================================ 观测展开
def _flat(D):
    """把 R==1 的格子摊平成一维, 记下 (个体, 时点, 标志物, 响应)。

    D['R'] 是 (n_visit, K) 的 0/1; 用 nonzero 得到的行是**按个体连续**的
    (rid 单调不减), 所以每个个体的观测落在 st[i]:st[i+1] 一段里。
    不缓存 (也**不往 D 里塞键**): 整个展开只有几微秒, 而 D 被十几个脚本共享,
    多一个键会让"逐位不变"的回归失去保障。
    """
    jj, kk = np.nonzero(D['R'] > 0.5)
    sid = D['rid'][jj]
    cnt = np.bincount(sid, minlength=D['N'])
    return dict(sid=sid, t=D['t'][jj], k=kk, y=D['y'][jj, kk],
                cnt=cnt, st=np.concatenate([[0], np.cumsum(cnt)]))


def _cond_v(p, sp):
    """v | w 的均值映射 A (K x (1+K)) 与条件协方差 S (K x K, 半正定)。"""
    iw = [sp.i_u0] + list(sp.i_om)
    iv = list(sp.i_v)
    S = p['Sigma']
    Sww = S[np.ix_(iw, iw)]
    Svw = S[np.ix_(iv, iw)]
    A = Svw @ np.linalg.inv(Sww)
    C = S[np.ix_(iv, iv)] - A @ Svw.T
    return A, 0.5 * (C + C.T)


# ================================================================ P1 的精确边际
def p1_marg(D, p, sp, u0, om):
    """p1_marg_loop 的按个体批量版本, 语义逐位相同。

    循环版对 312 个个体要跑 40 余次小 numpy 调用 (每次 ~10 µs 的解释器开销),
    实测占 jmlik_mv 单次似然的 97%。这里把它们换成 (nb, nmax) 的批量运算,
    再把个体按访视数分桶 (见 _buckets) 控制补齐浪费, 解释器开销从 O(N) 降到
    O(桶数)。密访视 DGP 上单次似然从 3.97 s 降到 0.67 s。
    """
    K, N = sp.K, D['N']
    F_ = _flat(D)
    kk, to, sid = F_['k'], F_['t'], F_['sid']
    A, S = _cond_v(p, sp)
    lam, U = np.linalg.eigh(S)
    G = U * np.sqrt(np.clip(lam, 0.0, None))[None, :]        # S = G G'
    LOG2PI = np.log(2.0 * np.pi)

    A0 = p['b00'] + D['x'] @ p['b01']
    B_ = p['b10'] + D['x'] @ p['b11']
    th0 = A0[sid] + B_[sid] * to + p['b20'] * to ** 2
    dlt = p['delta'][kk] if sp.delta_fe else 0.0
    d2 = p['delta2'][kk] if sp.delta2_fe else 0.0
    m0 = p['a'][kk] + p['b'][kk] * th0 + dlt * to + d2 * to ** 2
    sz = D['z'] @ p['tau1'][list(sp.w_rows)]
    lv0 = p['tau0'][kk] + sz[sid, kk] + to * p['tau1'][2][kk]
    bk = p['b'][kk]

    cnt = np.asarray(F_['cnt'], dtype=int)
    flat = dict(k=kk, t=to, y=F_['y'], m0=m0, bk=bk, lv=lv0)

    ll = np.zeros(N)
    gu = np.zeros(N)
    gom = np.zeros((N, K))
    H = np.zeros((N, 1 + K, 1 + K))
    for idx in _buckets(cnt):
        sub = _gather(flat, F_['st'], idx, cnt)
        R = _marg_kernel(A, G, K, LOG2PI, u0[idx], om[idx], **sub)
        ll[idx], gu[idx], gom[idx], H[idx] = R
    return ll, gu, gom, H


def _buckets(cnt, gmax=128, ratio=1.5):
    """按访视数把个体分桶, 使桶内 nmax 不超过 min(n) 的 ratio 倍。

    全体共用一个 nmax 时, 少数长序列 (n 到 47 甚至上百) 会把所有短序列一起
    补齐, 补齐位上的 n x n 运算是纯浪费 —— 实测密访视 DGP 上比逐个体循环还慢。
    排序后分桶则把浪费压到 ratio 倍以内。
    """
    order = np.argsort(cnt, kind='stable')
    out, a, n = [], 0, len(order)
    while a < n:
        nmin = max(int(cnt[order[a]]), 1)
        b = a + 1
        while (b < n and b - a < gmax
               and cnt[order[b]] <= ratio * nmin):
            b += 1
        out.append(order[a:b])
        a = b
    return out


def _gather(flat, st, idx, cnt):
    """把 idx 这些个体的扁平行取出来, 补成 (len(idx), nmax) 的数组。"""
    nmax = int(cnt[idx].max())
    nb = len(idx)
    mask = np.arange(nmax)[None, :] < cnt[idx][:, None]
    sel = np.concatenate([np.arange(st[i], st[i] + cnt[i]) for i in idx])
    out = {'mask': mask}
    for key, v in flat.items():
        if key == 'k':
            a = np.zeros((nb, nmax), dtype=int)
        else:
            a = np.zeros((nb, nmax), dtype=float)
        a[mask] = v[sel]
        out[key] = a
    return out


def _marg_kernel(A, G, K, LOG2PI, u0, om, mask, k, t, y, m0, bk, lv):
    """单个桶上的批量 P1 边际 (见 p1_marg 的数学说明)。"""
    nb, nmax = mask.shape
    ar = np.arange(nmax)
    om_p = np.take_along_axis(om, k, axis=1)                 # (nb,nmax)
    var = np.exp(lv + om_p)
    var[~mask] = 1.0                                         # 无效位: log 0, 1/var 有限
    A_k = A[k]                                               # (nb,nmax,1+K)
    Cw = t[:, :, None] * A_k[:, :, 1:]                       # (nb,nmax,K)
    cu = bk + t * A_k[:, :, 0]                               # (nb,nmax)
    cu[~mask] = 0.0
    r = y - (m0 + cu * u0[:, None] + np.einsum('njk,nk->nj', Cw, om))
    r[~mask] = 0.0

    Fm = t[:, :, None] * G[k]                                # (nb,nmax,K)
    Hm = Fm / var[:, :, None]                                # Dv^{-1} T G
    M = np.eye(K)[None] + np.einsum('njk,njl->nkl', Hm, Fm)
    Mi = np.linalg.inv(M)
    t1 = np.einsum('njk,nj->nk', Hm, r)
    t2 = np.einsum('nab,nb->na', Mi, t1)
    ldC = np.log(var).sum(axis=1) + np.linalg.slogdet(M)[1]
    q = (r * r / var).sum(axis=1) - (t1 * t2).sum(axis=1)
    ll = -0.5 * mask.sum(axis=1) * LOG2PI - 0.5 * ldC - 0.5 * q
    u = r / var - np.einsum('njk,nk->nj', Hm, t2)            # C^{-1} r

    tmp = Hm @ Mi                                            # (nb,nmax,K)
    Wm = -tmp @ np.transpose(Hm, (0, 2, 1))
    Wm[:, ar, ar] += 1.0 / var
    Wd = np.diagonal(Wm, axis1=1, axis2=2).copy()            # diag(C^{-1})

    has = mask[:, :, None] & (k[:, :, None] == np.arange(K)[None, None, :])
    zs = var[:, :, None] * u[:, :, None] * has               # D_l u
    vs = var[:, :, None] * has                               # D_l 1
    # Gw 只用到 [cu, Cw, zs] 三组 (vs 那组只进 Gw2), 故这里不拼 vs:
    # 列 0 = cu, 1..K = Cw, 1+K..2K = zs。
    P_ = np.concatenate([cu[:, :, None], Cw, zs], axis=2)
    Gw = np.transpose(P_, (0, 2, 1)) @ Wm @ P_               # (nb,1+2K,1+2K)
    Gw2 = np.transpose(vs, (0, 2, 1)) @ (Wm * Wm) @ vs       # (nb,K,K)

    ss = np.einsum('njk,nj->nk', zs, u)                      # z_l' u
    tau = np.einsum('njk,nj->nk', vs, Wd)                    # v_l' diag(C^{-1})

    gu = (cu * u).sum(axis=1)
    gom = (0.5 * (zs * u[:, :, None]).sum(axis=1)
           - 0.5 * (vs * Wd[:, :, None]).sum(axis=1)
           + np.einsum('njk,nj->nk', Cw, u))

    H = np.zeros((nb, 1 + K, 1 + K))
    H[:, 0, 0] = -Gw[:, 0, 0]
    H[:, 0, 1:] = -Gw[:, 0, 1:1 + K] - Gw[:, 0, 1 + K:]
    H[:, 1:, 0] = H[:, 0, 1:]
    Hs = (-Gw[:, 1 + K:, 1 + K:] - Gw[:, 1 + K:, 1:1 + K]
          - Gw[:, 1:1 + K, 1 + K:] - Gw[:, 1:1 + K, 1:1 + K]
          + 0.5 * Gw2)
    for l in range(K):
        Hs[:, l, l] += 0.5 * ss[:, l] - 0.5 * tau[:, l]
    H[:, 1:, 1:] = Hs
    return ll, gu, gom, H


def p1_marg_loop(D, p, sp, u0, om):
    """逐个体的参考实现, 只用于交叉验证 p1_marg (不计速度)。"""
    """对 v 精确积掉之后的 P1 对数似然及其对 w=(u0, omega) 的一、二阶导。

    返回
        ll  (N,)            每个个体的 P1 边际对数似然
        gu  (N,)            d/d u0
        gom (N, K)          d/d omega_k
        H   (N, 1+K, 1+K)   d^2, 第 0 维是 u0, 第 1..K 维是 omega
    """
    K, N = sp.K, D['N']
    F_ = _flat(D)
    st, sid, kk, to = F_['st'], F_['sid'], F_['k'], F_['t']
    A, S = _cond_v(p, sp)
    lam, U = np.linalg.eigh(S)
    G = U * np.sqrt(np.clip(lam, 0.0, None))[None, :]        # S = G G'

    A0 = p['b00'] + D['x'] @ p['b01']
    B_ = p['b10'] + D['x'] @ p['b11']
    th0 = A0[sid] + B_[sid] * to + p['b20'] * to ** 2
    dlt = p['delta'][kk] if sp.delta_fe else 0.0
    d2 = p['delta2'][kk] if sp.delta2_fe else 0.0
    m0 = p['a'][kk] + p['b'][kk] * th0 + dlt * to + d2 * to ** 2
    sz = D['z'] @ p['tau1'][list(sp.w_rows)]
    lv0 = p['tau0'][kk] + sz[sid, kk] + to * p['tau1'][2][kk]
    bk = p['b'][kk]

    ll = np.zeros(N)
    gu = np.zeros(N)
    gom = np.zeros((N, K))
    H = np.zeros((N, 1 + K, 1 + K))

    for i in range(N):
        lo, hi = int(st[i]), int(st[i + 1])
        if hi <= lo:
            continue
        n = hi - lo
        ki = kk[lo:hi]
        ti = to[lo:hi]
        var = np.exp(lv0[lo:hi] + om[i][ki])
        Cw = ti[:, None] * A[ki, 1:]                          # (n,K) d mean/d omega
        # v|w 的均值是 A w, 它**也**含 u0 那一列, 所以观测均值对 u0 的系数是
        # b_k + t_j A[k,0], 不是 b_k。漏掉 t_j A[k,0] 会让整条 P1 边际偏。
        cu = bk[lo:hi] + ti * A[ki, 0]
        r = F_['y'][lo:hi] - (m0[lo:hi] + cu * u0[i] + Cw @ om[i])
        Fm = ti[:, None] * G[ki, :]                           # (n,K) = T G
        Hm = Fm / var[:, None]                                # Dv^{-1} T G
        M = np.eye(K) + Hm.T @ Fm                             # I_K + F'Dv^{-1}F
        Mi = np.linalg.inv(M)
        t1 = Hm.T @ r
        t2 = Mi @ t1
        ldC = np.sum(np.log(var)) + np.linalg.slogdet(M)[1]
        q = np.sum(r * r / var) - t1 @ t2                     # r' C^{-1} r
        ll[i] = -0.5 * n * LOG2PI - 0.5 * ldC - 0.5 * q
        u = r / var - Hm @ t2                                 # C^{-1} r

        # 显式的小矩阵 W = C^{-1} (n 只有几十, 摊平一遍比逐向量走引理更快,
        # 更重要的是下面的 tr(W D_b W D_a) 需要 W **逐元素平方**, 那是低秩
        # 因子给不出来的)。
        Wm = -Hm @ (Mi @ Hm.T)
        Wm[np.diag_indices_from(Wm)] += 1.0 / var
        Wd = np.diag(Wm).copy()

        zs = [var * u * (ki == l) for l in range(K)]
        vs = [var * (ki == l) for l in range(K)]
        cols = [cu] + [Cw[:, l] for l in range(K)] + zs + vs
        P_ = np.column_stack(cols)
        Gw = P_.T @ (Wm @ P_)               # Gw[a,b] = col_a' C^{-1} col_b
        Vs = np.column_stack(vs)
        # tr(W D_m W D_l) = sum_{j in m, j' in l} var_j var_j' W_{jj'}^2
        #                 = v_m' (W o W) v_l   —— 是 W 的**Hadamard 平方**,
        # 不是 v_m' W v_l (那会少乘一个 W, 差 n_l 倍)。
        Gw2 = Vs.T @ ((Wm * Wm) @ Vs)

        # 一阶导
        gu[i] = cu @ u
        for l in range(K):
            ml = (ki == l)
            gom[i, l] = (0.5 * np.sum(var[ml] * (u[ml] ** 2 - Wd[ml]))
                         + Cw[:, l] @ u)

        # 二阶导。记号: z_l = D_l u, v_l = D_l 1 (D_l = diag(var) 只留标志物 l)
        #   d2/dw_l dw_m = -z_l' C^{-1} z_m - z_l' C^{-1} Cw_m
        #                  + 0.5 dl_m (z_l'u) + 0.5 (v_l' C^{-1} v_m)
        #                  - 0.5 dl_m (v_l' diag(C^{-1}))
        #                  - Cw_l' C^{-1} z_m - Cw_l' C^{-1} Cw_m
        H[i, 0, 0] = -Gw[0, 0]
        for l in range(K):
            H[i, 0, 1 + l] = H[i, 1 + l, 0] = -Gw[0, 1 + l] - Gw[0, 1 + K + l]
        for l in range(K):
            il = 1 + l
            for m in range(K):
                im = 1 + m
                dl = 1.0 if l == m else 0.0
                ss = zs[l] @ u                # z_l' u = 0.5 项的分子
                tau = vs[l] @ Wd              # v_l' diag(C^{-1})
                H[i, il, im] = (
                    -Gw[1 + K + l, 1 + K + m]          # -z_l' W z_m
                    - Gw[1 + K + l, 1 + m]             # -z_l' W Cw_m
                    + 0.5 * dl * ss
                    + 0.5 * Gw2[l, m]                  # +tr(W D_l W D_m)/2
                    - 0.5 * dl * tau
                    - Gw[1 + l, 1 + K + m]             # -Cw_l' W z_m
                    - Gw[1 + l, 1 + m])                # -Cw_l' W Cw_m
    return ll, gu, gom, H


# ================================================================ 三个 to-term
def terms_vec(D, b, p, sp, skip_p1=False):
    """与 jmlik.terms_vec 同接口, 但 P1 是**对 v 积分之后**的精确边际。

    b 的 v 列在本模块里没有意义 (被钉在 0), 传什么都行。
    """
    ll0, g0, H0 = jl.terms_vec(D, b, p, sp, skip_p1=True)
    if skip_p1:
        return ll0, g0, H0
    ll1, gu, gom, H1 = p1_marg(D, p, sp, b[:, sp.i_u0], b[:, sp.i_om])
    g0[:, sp.i_u0] += gu
    for k in range(sp.K):
        g0[:, sp.i_om[k]] += gom[:, k]
    iw = [sp.i_u0] + list(sp.i_om)
    for a in range(1 + sp.K):
        for c in range(1 + sp.K):
            H0[:, iw[a], iw[c]] += H1[:, a, c]
    return ll0 + ll1, g0, H0


def _logprior_vec(b, p, sp):
    """w 上的先验 N(0, Sigma_ww) x v 的钉住先验, 加 b^O。"""
    iw = [sp.i_u0] + list(sp.i_om)
    iv = list(sp.i_v)
    Sww = p['Sigma'][np.ix_(iw, iw)]
    Sww_inv = np.linalg.inv(Sww)
    _, ld = np.linalg.slogdet(Sww)
    quad = np.einsum('si,ij,sj->s', b[:, iw], Sww_inv, b[:, iw])
    lp = -0.5 * len(iw) * LOG2PI - 0.5 * ld - 0.5 * quad
    g = np.zeros_like(b)
    g[:, iw] = -b[:, iw] @ Sww_inv
    # 钉住 v: 每个坐标 N(0, 1/PREC_V)。归一化常数与 laplace_all 里 log|−H|
    # 多出来的 K*log(PREC_V) 精确抵消, 剩下的正好是 Q -> Q-K 的维数项。
    lp = lp + 0.5 * sp.K * (np.log(PREC_V) - LOG2PI) \
        - 0.5 * PREC_V * np.sum(b[:, iv] ** 2, axis=1)
    g[:, iv] = -PREC_V * b[:, iv]
    if sp.has_bO:
        s2 = p['sigma_O'] ** 2
        lp = lp - 0.5 * np.log(2 * np.pi * s2) - 0.5 * b[:, sp.i_bO] ** 2 / s2
        g[:, sp.i_bO] = -b[:, sp.i_bO] / s2
    return lp, g


def _prior_hess(p, sp):
    """先验在 b 上的 Hessian (jmfit.Objective 也按这个名字取)。"""
    Si = np.zeros((sp.Q, sp.Q))
    iw = [sp.i_u0] + list(sp.i_om)
    Sww_inv = np.linalg.inv(p['Sigma'][np.ix_(iw, iw)])
    for a, ia in enumerate(iw):
        for c, ic in enumerate(iw):
            Si[ia, ic] = -Sww_inv[a, c]
    for k in sp.i_v:
        Si[k, k] = -PREC_V
    if sp.has_bO:
        Si[sp.i_bO, sp.i_bO] = -1.0 / p['sigma_O'] ** 2
    return Si


# ================================================================ Laplace
def laplace_all(D, p, sp, iters=30, tol=1e-6, b0=None, ls_rounds=25, verbose=False):
    """与 jmlik.laplace_all 同语义; 只是 v 维被钉住, 等价于 (1+K) 维 Laplace。"""
    N, Q = D['N'], sp.Q
    box = _box(p, sp)
    iv = list(sp.i_v)
    b = np.zeros((N, Q)) if b0 is None else np.array(b0, dtype=float)
    b[:, iv] = 0.0
    Si = _prior_hess(p, sp)

    def post(bb):
        ll_, g_, H_ = terms_vec(D, bb, p, sp)
        lp_, gp_ = _logprior_vec(bb, p, sp)
        return ll_ + lp_, g_ + gp_, H_ + Si[None, :, :]

    cur, tg, TH = post(b)
    it, ls_total = 0, 0
    for it in range(iters):
        if np.all(np.max(np.abs(tg), axis=1) < tol):
            break
        Hs, _, _ = _negdef(TH, sp)
        step = np.linalg.solve(Hs, tg[..., None])[..., 0]
        step[:, iv] = 0.0            # v 方向梯度恒 0, 显式钉死以防数值渗漏
        scl = np.maximum(1.0, np.max(np.abs(step), axis=1) / 2.0)
        step = step / scl[:, None]
        alpha = np.ones(N)
        done = np.zeros(N, dtype=bool)
        tot_prev = cur.sum()
        for _r in range(ls_rounds):
            if done.all():
                break
            cand = np.clip(b - alpha[:, None] * step, -box[None, :], box[None, :])
            c_new, g_new, H_new = post(cand)
            ok = done | (c_new >= cur)
            b = np.where(ok[:, None], cand, b)
            cur = np.where(ok, c_new, cur)
            tg = np.where(ok[:, None], g_new, tg)
            TH = np.where(ok[:, None, None], H_new, TH)
            done |= ok
            alpha[~ok] *= 0.5
            alpha[done] = 0.0
            ls_total += 1
        if cur.sum() - tot_prev < 1e-8 * N:
            break
        if not done.any():
            break
    cur, tg, TH = post(b)
    gn = np.max(np.abs(tg), axis=1)
    Hs, flipped, wc = _negdef(TH, sp)
    ld = np.sum(np.log(-wc), axis=1)
    val = cur + 0.5 * Q * np.log(2 * np.pi) - 0.5 * ld
    diag = dict(iters=it, gnorm=gn, nflip=(flipped > 0).astype(int),
                max_abs_b=np.max(np.abs(b), axis=1), ls_calls=ls_total)
    if verbose:
        print(f"    [laplace_all/mv] {it} 步, 线搜索 {ls_total} 次, "
              f"|grad| 中位 {np.median(gn):.2e}, 未收敛 {int((gn > 1e-4).sum())}/{N}")
    return val, b, diag


def marginal_loglik(D, p, sp, detailed=False, b0=None):
    """全数据边缘对数似然 (所有个体求和)。"""
    val, b, dg = laplace_all(D, p, sp, b0=b0)
    if detailed:
        return float(val.sum()), b, dg
    return float(val.sum())
