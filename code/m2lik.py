# -*- coding: utf-8 -*-
"""M2 边缘似然 (Palma JM-WIV 对照档, 见 检验框架.md §19.10.1).

M2 = 保留 theta + omega (location-scale), **不含过程三** (观测过程).

逐个体似然, 条件在 b_i = (u_i0, u_i1, omega_i1..omega_iK) 上四过程只剩两个:
  P1: y_ijk = a_k + b_k theta_i(t_ij) + eps,   Var(eps) = exp(w_i(t)' tau_k + omega_ik)
  P4: lambda_ir(t) = lambda_0r(t) exp{ gamma_r'z_i + alpha_th_r theta_i(t)
                                       + sum_k alpha_sig_rk omega_ik + c_i }

c_i 的 frailty 边际化(§19.8): 令 kappa = kappa_CR,
  c_raw ~ Gamma(shape=1/kappa, scale=kappa),  c = c_raw - s0(kappa)
  s0(k) = -log(1-k)/k  —— 与生成端 `center_frailty` 完全一致, 使 E[e^c] = 1,
  否则估计出的 eta_D/eta_T 会与真值差一个常数因子 (hazard 整体乘常数),
  模型本身不受影响, 但真值不可直接对比。

  **注意 Z = e^c 不是 Gamma 变量** (它是对数伽马), 因此
      ∫ e^{d c} e^{-e^c A} p(c) dc
  **没有闭式解**。早期版本误把 Z 当成 Gamma(1/kappa, rate e^{s0}/kappa) 并用了
  Clayton-Cuzick 的闭式, 该分布的 E[Z] = kappa e^{-s0} ≠ 1, 在真值处系统性低估
  累积风险的惩罚 (kappa=0.25 时只罚 0.316 A 而非 A), 使 alpha_theta 的剖面峰从
  0.78 抬到 1.19 (偏移 +0.42)。现改为在 c 上做**广义 Gauss-Laguerre 精确积分**:
      c_raw = kappa * x,  x ~ Gamma(1/kappa, 1)  =>
      E[h(c)] = ∫ h(kappa x - s0) x^{a-1} e^{-x}/Γ(a) dx,  a = 1/kappa
  用 Golub-Welsch 取 x^ 节点, 权重归一 (和 1)。这是**无近似的** (除节点数外),
  且 c 的积分与 b 的积分完全解耦 —— 后者仍走 5 维 Laplace。

  记 d_i = 1{有事件} (竞争风险下至多一个),
      dl_i = sum_r d_ir [log lambda_0r(tau_i) + eta_ir(tau_i)]   (不含 c)
      A_i  = ∫_0^{tau_i} sum_r lambda_0r(u) e^{eta_ir(u)} du
  则 log L4_i = dl_i + log sum_j w_j exp{ d_i c_j - e^{c_j} A_i }。

b_i 的 5 维积分用 Laplace (m2 的最小实现; §19.8 退路 B 的升级版见 m2fit).
`is_subject` 给独立的**重要性抽样参考值**, 用来验证 Laplace 的精度.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss

# ---------------------------------------------------------------- 参数布局
Q_BLOCK = 5                                  # (u0, u1, w1, w2, w3)
K_ = 3                                       # 标志物数
D_SCALE = 3                                  # 尺度设计阵列数 = [治疗组, 年龄, t]

_SPEC = [('b00', 1), ('b01', 2), ('b10', 1), ('b11', 2), ('b20', 1), ('b21', 2),
         ('a', K_ - 1), ('b', K_),
         ('tau0', K_), ('tau1', D_SCALE * K_),
         ('L', Q_BLOCK * (Q_BLOCK + 1) // 2 - 1),      # 下三角 15 项, 去掉固定的 L[0,0]
         ('alpha_theta', 2), ('alpha_sigma', 2 * K_),
         ('gamma', 2 * 2), ('kappa', 2), ('eta', 2), ('kappa_CR', 1)]

_SLICES, _n = {}, 0
for _nm, _sz in _SPEC:
    _SLICES[_nm] = slice(_n, _n + _sz)
    _n += _sz
P_DIM = _n                                                    # 57

# L 的平坦索引顺序 (行主序, 跳过 (0,0))
_L_IDX = [(i, j) for i in range(Q_BLOCK) for j in range(i + 1)
          if not (i == 0 and j == 0)]
_DIAG_POS = [t for t, (i, j) in enumerate(_L_IDX) if i == j]

# Gauss-Legendre 节点 (累积风险积分). 被积函数 exp(alpha_th * theta(u)) 在 [0, tau]
# 上光滑, 32 点足够到 1e-12 量级.
_GLX, _GLW = leggauss(32)
_NG = _GLX.size

# frailty 积分的广义 Gauss-Laguerre 节点数. 被积函数 exp(-e^c A) 在 c 上光滑,
# 40 点对 a = 1/kappa_CR ∈ [1, ~1e3] 已达机器精度 (见 _gl_laguerre 的说明)。
_NF = 40
_FR_MIN = 1e-4          # kappa_CR 低于此值时 frailty 方差 < 1e-4, 直接用确定性极限 c≡0


def _gl_laguerre(n, a):
    """权重 x^{a-1} e^{-x} 在 (0, inf) 上的 Gauss-Laguerre 节点与**归一化**权重。

    Golub-Welsch: 广义 Laguerre 的三对角 Jacobi 矩阵
        diag_k = 2k + (a-1) + 1,   offdiag_k = sqrt(k (k + a - 1)),  k = 1..n-1
    节点 = 特征值, 权重 = Γ(a) * (首个特征向量分量)^2; 因我们随后要除以 Γ(a),
    直接用 (v_0j)^2, 其和为 1。

    大 a 时矩阵元 ~O(a), eigh 的绝对误差 ~1e-16*a, 相对误差仍 ~1e-16, 但
    kappa*x = x/a 会因此丢若干有效位。a > 1e3 的计算区已由 _FR_MIN 截断。
    """
    al = a - 1.0
    k = np.arange(n, dtype=float)
    d = 2.0 * k + al + 1.0
    e = np.sqrt(k[1:] * (k[1:] + al))
    J = np.diag(d) + np.diag(e, 1) + np.diag(e, -1)
    x, V = np.linalg.eigh(J)
    return x, V[0] ** 2


def _frailty_nodes(kappa_CR, s0):
    """返回 (c_j, w_j): c = kappa*x - s0 的节点与归一化权重 (和为 1)。

    kappa_CR 极小时 frailty 退化, 直接返回单点 (c=0, w=1), 误差 O(kappa_CR)。
    """
    if kappa_CR < _FR_MIN:
        return np.zeros(1), np.ones(1)
    x, w = _gl_laguerre(_NF, 1.0 / kappa_CR)
    return kappa_CR * x - s0, w


# ---------------------------------------------------------------- 打包 / 解包
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def unpack(v):
    """无约束向量 -> 参数字典 (含导出的 Sigma / Sigma^{-1})."""
    v = np.asarray(v, dtype=float)
    g = lambda nm: v[_SLICES[nm]]
    p = {}
    p['b00'] = g('b00')[0]
    p['b01'] = g('b01')
    p['b10'] = g('b10')[0]
    p['b11'] = g('b11')
    p['b20'] = g('b20')[0]
    p['b21'] = g('b21')
    # a_1 = 0 (参照标志物). b_1 > 0 符号约定 -> exp 变换.
    p['a'] = np.concatenate([[0.0], g('a')])
    bb = np.array(g('b'), dtype=float)
    bb[0] = np.exp(bb[0])
    p['b'] = bb
    p['tau0'] = g('tau0')
    p['tau1'] = g('tau1').reshape(D_SCALE, K_)
    p['alpha_theta'] = g('alpha_theta')                       # [D, T]
    p['alpha_sigma'] = g('alpha_sigma').reshape(2, K_)        # [D, T] x K
    p['gamma'] = g('gamma').reshape(2, 2)                     # [D, T] x 2
    p['kappa'] = np.exp(g('kappa'))
    p['eta'] = np.exp(g('eta'))
    p['kappa_CR'] = 0.999 * _sigmoid(g('kappa_CR')[0])        # 需 < 1 才能取 s0

    L = np.zeros((Q_BLOCK, Q_BLOCK))
    L[0, 0] = 1.0                                             # Var(u_i0) = 1 识别约束
    for t, (i, j) in enumerate(_L_IDX):
        L[i, j] = np.exp(g('L')[t]) if i == j else g('L')[t]
    p['L'] = L
    p['Sigma'] = L @ L.T
    p['Sigma_inv'] = np.linalg.inv(p['Sigma'])
    p['s0'] = -np.log1p(-p['kappa_CR']) / p['kappa_CR']       # E[e^c]=1 的中心化
    return p


def pack(p):
    """参数字典 -> 无约束向量 (unpack 的逆)."""
    v = np.zeros(P_DIM)
    v[_SLICES['b00']] = p['b00']
    v[_SLICES['b01']] = p['b01']
    v[_SLICES['b10']] = p['b10']
    v[_SLICES['b11']] = p['b11']
    v[_SLICES['b20']] = p['b20']
    v[_SLICES['b21']] = p['b21']
    v[_SLICES['a']] = np.asarray(p['a'])[1:]
    bb = np.array(p['b'], dtype=float)
    bb[0] = np.log(bb[0])
    v[_SLICES['b']] = bb
    v[_SLICES['tau0']] = p['tau0']
    v[_SLICES['tau1']] = np.asarray(p['tau1']).ravel()
    v[_SLICES['alpha_theta']] = p['alpha_theta']
    v[_SLICES['alpha_sigma']] = np.asarray(p['alpha_sigma']).ravel()
    v[_SLICES['gamma']] = np.asarray(p['gamma']).ravel()
    v[_SLICES['kappa']] = np.log(p['kappa'])
    v[_SLICES['eta']] = np.log(p['eta'])
    kc = p['kappa_CR'] / 0.999
    v[_SLICES['kappa_CR']] = np.log(kc / (1.0 - kc))
    L = np.asarray(p['L'])
    for t, (i, j) in enumerate(_L_IDX):
        v[_SLICES['L']][t] = np.log(L[i, j]) if i == j else L[i, j]
    return v


def sigma_from_truth(cfg):
    """由生成端参数推出 b_i 的真值协方差 (K=3).

    生成端: u0 = z1;  u1 = sd_u1(rho_u z1 + sqrt(1-rho_u^2) z2);
            omega_ik = lam_k*zeta + eta_ik,  zeta = c1*z1 + sqrt(1-c1^2)*z3
      => Cov(u0, u1) = sd_u1*rho_u
         Cov(u0, omega_k) = lam_k * c1
         Cov(u1, omega_k) = lam_k * c1 * sd_u1 * rho_u
         Cov(omega_k, omega_l) = lam_k*lam_l * Var(zeta) = lam_k*lam_l  (k != l)
         Var(omega_k) = lam_k^2 + delta_k^2
    """
    lam = np.asarray(cfg['lam'], dtype=float)
    dlt = np.asarray(cfg['delta'], dtype=float)
    sd_u1, rho_u = float(cfg['sd_u1']), float(cfg['rho_u'])
    s_shared = lam / np.sqrt(lam ** 2 + dlt ** 2)
    cr = float(cfg.get('collin_r', 0.0))
    c1 = 0.0 if cr == 0.0 else cr / float(np.abs(s_shared).max())
    S = np.zeros((Q_BLOCK, Q_BLOCK))
    S[0, 0] = 1.0
    S[0, 1] = S[1, 0] = sd_u1 * rho_u
    S[1, 1] = sd_u1 ** 2
    for k in range(K_):
        S[0, 2 + k] = S[2 + k, 0] = lam[k] * c1
        S[1, 2 + k] = S[2 + k, 1] = lam[k] * c1 * sd_u1 * rho_u
        S[2 + k, 2 + k] = lam[k] ** 2 + dlt[k] ** 2
        for l in range(K_):
            if l != k:
                S[2 + k, 2 + l] = lam[k] * lam[l]
    return S


def params_from_truth(cfg):
    """由生成端 cfg 构造真值参数向量 (供似然在真值处评估 / 作优化初值)."""
    p = dict(
        b00=cfg['b00'], b01=np.asarray(cfg['b01']), b10=cfg['b10'],
        b11=np.asarray(cfg['b11']), b20=cfg['b20'], b21=np.asarray(cfg['b21']),
        a=np.asarray(cfg['a']), b=np.asarray(cfg['b']),
        tau0=np.asarray(cfg['tau0']), tau1=np.asarray(cfg['tau1']),
        alpha_theta=np.array([cfg['alpha_thetaD'], cfg['alpha_thetaT']]),
        alpha_sigma=np.vstack([cfg['alpha_sigD'], cfg['alpha_sigT']]),
        gamma=np.vstack([cfg['gamD'], cfg['gamT']]),
        kappa=np.array([cfg['kappa_D'], cfg['kappa_T']]),
        eta=np.array([cfg['eta_D'], cfg['eta_T']]),
        kappa_CR=float(cfg['kappa_CR']),
        L=np.linalg.cholesky(sigma_from_truth(cfg)),
    )
    return pack(p)


# ---------------------------------------------------------------- 数据预处理
def prep(rec):
    """把 simulate 的 rec 切成逐个体的小字典 (M2 只用到 tau/delta 与纵向记录)."""
    N, K = int(rec['N']) if 'N' in rec else len(rec['tau']), rec['omega'].shape[1]
    n_i = np.array([len(v) for v in rec['visits']])
    starts = np.concatenate([[0], np.cumsum(n_i)[:-1]])
    out = []
    x, z, tau, delta = rec['x'], rec['z'], rec['tau'], rec['delta']
    t_all, yobs, R = rec['t'], rec['yobs'], rec['R']
    # 未记录处 yobs 是 nan; 后面用 R 乘做掩码, 而 0*nan = nan 会污染整条梯度,
    # 故此处先把 nan 归零 —— 掩码之外的值不参与似然, 取值本身无意义。
    y_flat = np.nan_to_num(yobs, nan=0.0)
    for i in range(N):
        sl = slice(starts[i], starts[i] + n_i[i])
        out.append(dict(
            x=x[i], z=z[i], tau=float(tau[i]),
            d=np.array([float(delta[i] == 1), float(delta[i] == 2)]),
            t=t_all[sl], y=y_flat[sl], R=R[sl]))
    return out


# ---------------------------------------------------------------- 核心: 给定 b 的 log 似然 + 梯度 + Hessian
def _terms(sd, b, p):
    """在 b (S, Q) 上同时算 logL 与其对 b 的一阶/二阶导.

    返回 (loglik (S,), grad (S,Q), hess (S,Q,Q))。P1 与 P4 条件独立于 b 相加。
    """
    S = b.shape[0]
    u0, u1, om = b[:, 0], b[:, 1], b[:, 2:]                  # (S,) (S,) (S,K)
    x, z = sd['x'], sd['z']
    cA = p['b00'] + x @ p['b01']
    cB = p['b10'] + x @ p['b11']
    cC = p['b20'] + x @ p['b21']                             # C 无随机效应
    A_ = cA + u0                                             # (S,)
    B_ = cB + u1                                             # (S,)
    t, y, R = sd['t'], sd['y'], sd['R']                      # (n,) (n,K) (n,K)
    n = t.size

    # ---- P1: 位置 + 尺度
    th = A_[:, None] + B_[:, None] * t[None, :] + cC * (t ** 2)[None, :]   # (S,n)
    # 尺度线性预测子: w_i(t)=(z_i, t) 的行级设计, 系数 tau1 (D_SCALE x K)
    sz = z @ p['tau1'][:2]                                   # (K,)
    st = p['tau1'][2]                                        # (K,)
    logvar = (p['tau0'][None, None, :] + (sz[None, :] + st[None, :] * t[:, None])[None, :, :]
              + om[:, None, :])                              # (S,n,K)
    var = np.exp(logvar)
    e = y[None, :, :] - (p['a'][None, None, :] + p['b'][None, None, :] * th[:, :, None])
    Rm = R[None, :, :]
    q1 = Rm * e ** 2 / var                                   # (S,n,K)
    logL1 = np.sum(Rm * (-0.5 * np.log(2 * np.pi) - 0.5 * logvar - 0.5 * e ** 2 / var),
                   axis=(1, 2))

    # ---- P4: 竞争风险 + 对数伽马 frailty (c 上精确 Gauss-Laguerre)
    kap, eta = p['kappa'], p['eta']                          # (2,)
    # 累积风险: A_i = int_0^tau sum_r lambda_0r(u) exp(eta_ir(u)) du
    # 同时需要 m=0,1,2 阶节点矩 (u0/u1 的二阶导需要), 一次性算
    uu = 0.5 * sd['tau'] * (_GLX + 1.0)                      # (NG,) 映射到 [0,tau]
    ww = 0.5 * sd['tau'] * _GLW                              # (NG,)
    thg = A_[:, None] + B_[:, None] * uu[None, :] + cC * (uu ** 2)[None, :]   # (S,NG)
    l0 = (kap / eta)[:, None] * (np.maximum(uu, 1e-12) / eta[:, None]) ** (kap[:, None] - 1.0)
    Ir = np.zeros((S, 2, 3))                                 # (S, r, m)
    for r in range(2):
        lin = (z @ p['gamma'][r] + p['alpha_theta'][r] * thg
               + (om @ p['alpha_sigma'][r])[:, None])        # (S,NG)
        mx = lin.max(axis=1, keepdims=True)
        wgt = ww[None, :] * l0[r][None, :] * np.exp(lin - mx)
        for m in range(3):
            Ir[:, r, m] = np.exp(mx[:, 0]) * np.sum(wgt * (uu ** m)[None, :], axis=1)
    Aint = Ir[:, :, 0].sum(axis=1)                           # (S,) = sum_r A_ir

    # 事件时刻的线性预测子
    thr = A_ + B_ * sd['tau'] + cC * sd['tau'] ** 2           # (S,)
    dl = np.zeros(S)                                          # 不含 c 的事件项
    g_th = np.zeros(S)                                        # sum_r d_ir * alpha_th_r
    g_sg = np.broadcast_to((sd['d'] @ p['alpha_sigma'])[None, :], (S, K_))
    l0_tau = (kap / eta) * (np.maximum(sd['tau'], 1e-12) / eta) ** (kap - 1.0)   # (2,)
    for r in range(2):
        lin_tau = z @ p['gamma'][r] + p['alpha_theta'][r] * thr + om @ p['alpha_sigma'][r]
        dl += sd['d'][r] * (np.log(l0_tau[r]) + lin_tau)
        g_th += sd['d'][r] * p['alpha_theta'][r]

    # c 的边际化: log sum_j w_j exp(d_i c_j - e^{c_j} A_i)
    # r1 = -(∂/∂A) logS, r2 = (∂²/∂A²) logS + r1² (均为对 A_i 的泛函导数)
    cj, wj = _frailty_nodes(p['kappa_CR'], p['s0'])           # (J,) (J,)
    ecj = np.exp(cj)
    dsum = float(sd['d'].sum())                               # 单个体的 d ∈ {0,1,2}
    M = dsum * cj[None, :] - ecj[None, :] * Aint[:, None]     # (S,J)
    mx = M.max(axis=1, keepdims=True)
    ew = wj[None, :] * np.exp(M - mx)
    Ssum = ew.sum(axis=1)
    logS = mx[:, 0] + np.log(Ssum)
    r1 = (ew * ecj[None, :]).sum(axis=1) / Ssum
    r2 = (ew * ecj[None, :] ** 2).sum(axis=1) / Ssum
    logL4 = dl + logS

    # ---- 对 b 的导数
    grad = np.zeros((S, Q_BLOCK))
    hess = np.zeros((S, Q_BLOCK, Q_BLOCK))

    b_ = p['b'][None, None, :]                                # (1,1,K)
    q1s = q1.sum(axis=2)                                      # (S,n)  sum_k R e^2/var
    # d logL1 / d u0 = sum_jk R e b_k / var
    eu = (Rm * e / var)                                       # (S,n,K)
    g_u0 = (eu * b_).sum(axis=(1, 2))
    g_u1 = (eu * b_ * t[None, :, None]).sum(axis=(1, 2))
    g_om = (Rm * (-0.5 + 0.5 * e ** 2 / var)).sum(axis=1)     # (S,K)
    grad[:, 0] += g_u0
    grad[:, 1] += g_u1
    grad[:, 2:] += g_om

    b2 = (b_ ** 2)                                            # (1,1,K)
    h_u0u0 = -(Rm * b2 / var).sum(axis=(1, 2))
    h_u0u1 = -(Rm * b2 * t[None, :, None] / var).sum(axis=(1, 2))
    h_u1u1 = -(Rm * b2 * (t ** 2)[None, :, None] / var).sum(axis=(1, 2))
    h_u0om = -(Rm * e * b_ / var).sum(axis=1)                 # (S,K)
    h_u1om = -(Rm * e * b_ * t[None, :, None] / var).sum(axis=1)
    h_omom = -(0.5 * Rm * e ** 2 / var).sum(axis=1)           # (S,K) 对角
    hess[:, 0, 0] += h_u0u0
    hess[:, 0, 1] += h_u0u1
    hess[:, 1, 0] += h_u0u1
    hess[:, 1, 1] += h_u1u1
    for k in range(K_):
        hess[:, 0, 2 + k] += h_u0om[:, k]
        hess[:, 2 + k, 0] += h_u0om[:, k]
        hess[:, 1, 2 + k] += h_u1om[:, k]
        hess[:, 2 + k, 1] += h_u1om[:, k]
        hess[:, 2 + k, 2 + k] += h_omom[:, k]

    # P4 部分: 记 Ag = ∂A/∂b, Ah = ∂²A/∂b∂b  (m=0,1 节点矩)
    Ag = np.zeros((S, Q_BLOCK))
    Ah = np.zeros((S, Q_BLOCK, Q_BLOCK))
    a_th, a_sg = p['alpha_theta'], p['alpha_sigma']           # (2,), (2,K)
    m0, m1 = Ir[:, :, 0], Ir[:, :, 1]                          # (S,2)
    Ag[:, 0] = (a_th * m0).sum(axis=1)
    Ag[:, 1] = (a_th * m1).sum(axis=1)
    Ag[:, 2:] = (a_sg * m0[:, :, None]).sum(axis=1)            # (S,K)
    Ah[:, 0, 0] = (a_th ** 2 * m0).sum(axis=1)
    Ah[:, 0, 1] = (a_th ** 2 * m1).sum(axis=1)
    Ah[:, 1, 0] = Ah[:, 0, 1]
    Ah[:, 1, 1] = (a_th ** 2 * Ir[:, :, 2]).sum(axis=1)
    for k in range(K_):
        Ah[:, 0, 2 + k] = (a_th * a_sg[:, k] * m0).sum(axis=1)
        Ah[:, 2 + k, 0] = Ah[:, 0, 2 + k]
        Ah[:, 1, 2 + k] = (a_th * a_sg[:, k] * m1).sum(axis=1)
        Ah[:, 2 + k, 1] = Ah[:, 1, 2 + k]
        for l in range(K_):
            Ah[:, 2 + k, 2 + l] = (a_sg[:, k] * a_sg[:, l] * m0).sum(axis=1)

    # grad_b logL4 = ∂dl/∂b - r1 * ∂A/∂b            (∂dl/∂b 含 alpha_sigma 那一项!)
    # hess       = -r1 * ∂²A/∂b∂b + (r2 - r1²) * (∂A/∂b)(∂A/∂b)'
    # 注意 (r2 - r1²) 恒 ≥ 0 (它是 e^{c} 在倾斜测度下的方差), 即 P4 的 Hessian
    # 天然含一个**秩 1 正项** —— 这正是 _negdef 需要平移的根源。
    grad[:, 0] += g_th - r1 * Ag[:, 0]
    grad[:, 1] += g_th * sd['tau'] - r1 * Ag[:, 1]
    grad[:, 2:] += g_sg - r1[:, None] * Ag[:, 2:]
    v1 = r2 - r1 ** 2
    for a_ in range(Q_BLOCK):
        for b_2 in range(Q_BLOCK):
            hess[:, a_, b_2] += (-r1 * Ah[:, a_, b_2]
                                 + v1 * Ag[:, a_] * Ag[:, b_2])
    return logL1 + logL4, grad, hess


def _logprior(b, p):
    """log phi_Q(b; 0, Sigma) 及其对 b 的梯度/Hessian (Hessian 为 -Sigma^{-1})."""
    Si, Sg = p['Sigma_inv'], p['Sigma']
    _, ld = np.linalg.slogdet(Sg)
    quad = np.einsum('si,ij,sj->s', b, Si, b)
    lp = -0.5 * Q_BLOCK * np.log(2 * np.pi) - 0.5 * ld - 0.5 * quad
    g = -b @ Si
    return lp, g, -Si


# ---------------------------------------------------------------- Laplace 边缘
def _nsd_split(M, floor=1e-8):
    """把对称矩阵按特征分解成 -M = U diag(d) U', 并把 d 夹到 >= floor。

    返回 (logdet(-M) 的近似, (-M)^{-1})。Laplace 要求 Hessian 在众数处负定;
    数值上偶有微小正特征值 (未完全收敛或极端个体), 夹一下即可继续, 但会记账。
    """
    M = 0.5 * (M + M.T)
    d, U = np.linalg.eigh(-M)
    nd = int(np.sum(d < floor))
    d = np.maximum(d, floor)
    return float(np.sum(np.log(d))), (U / d) @ U.T, nd


def _logpost(sd, b, p):
    ll, g, H = _terms(sd, b, p)
    lp, gp, Hp = _logprior(b, p)
    return ll[0] + lp[0], g[0] + gp[0], H[0] + Hp


def _box(p):
    """b 的逐坐标盒约束 |b_j| <= sqrt(CAP_Q * Sigma_jj)。

    先验下 chi2_5 > CAP_Q 的概率约 1e-40, 故盒外的点对积分无贡献 —— 这不是模型改动,
    而是把牛顿/回溯的试探点挡在数值溢出区之外: omega 过负会让 exp(logvar) 下溢为 0,
    紧接着 e^2/var 变 inf/nan, 整条梯度被污染 (优化器的线搜索会因此崩掉)。
    """
    return np.sqrt(CAP_Q * np.diag(p['Sigma']))


def laplace_subject(sd, p, iters=120, tol=1e-9, b0=None):
    """逐个体 Laplace: log ∫ L(b) phi(b) db ≈ logpost(b̂) + (Q/2)log(2π) - 0.5 log|H|.

    P4 的 Hessian 含一个**秩 1 正**的项 (见 _terms 注释), 故 tot_H 未必处处负定;
    此处每步先把 tot_H 强制拉成负定, 再取牛顿方向 —— 否则方向不是上升方向,
    回溯会把步长砍到 0, 迭代停在非驻点 (进而给出非 PD 的协方差)。
    牛顿仍失败时退回梯度上升。
    """
    bx = _box(p)
    b = (np.zeros((1, Q_BLOCK)) if b0 is None
         else np.asarray(b0, dtype=float).reshape(1, Q_BLOCK).copy())
    info = dict(iters=0, gnorm=np.nan, clipped=0, fallback=False)
    cur, tot_g, tot_H = _logpost(sd, b, p)
    for it in range(iters):
        info['iters'] = it
        info['gnorm'] = float(np.max(np.abs(tot_g)))
        if info['gnorm'] < tol:
            break
        Hreg = np.array(tot_H)
        w = np.linalg.eigvalsh(0.5 * (Hreg + Hreg.T))
        if w[-1] > -1e-8:                                  # 拉成负定
            Hreg = Hreg - (w[-1] + 1e-6) * np.eye(Q_BLOCK)
        try:
            step = np.linalg.solve(Hreg, tot_g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(Hreg, tot_g, rcond=None)[0]
        step = step / max(1.0, np.max(np.abs(step)) / 2.0)  # 步长上限 (等比缩放, 保方向)
        best = None
        alpha = 1.0
        for _ls in range(40):                              # 牛顿 + 回溯
            cand = np.clip(b - alpha * step, -bx, bx)
            c_new, g_new, H_new = _logpost(sd, cand, p)
            if c_new >= cur:
                best = (cand, c_new, g_new, H_new)
                break
            alpha *= 0.5
        if best is None:                                   # 梯度上升兜底
            info['fallback'] = True
            alpha = 1.0
            for _ls in range(40):
                cand = np.clip(b + alpha * tot_g, -bx, bx)
                c_new, g_new, H_new = _logpost(sd, cand, p)
                if c_new >= cur:
                    best = (cand, c_new, g_new, H_new)
                    break
                alpha *= 0.5
        if best is None:
            break
        b, cur, tot_g, tot_H = best
    ldet, _, nclip = _nsd_split(tot_H)
    info['clipped'] = nclip
    info['bhat'] = b[0]
    val = float(cur + 0.5 * Q_BLOCK * np.log(2 * np.pi) - 0.5 * ldet)
    return val, b[0], info


def marginal_loglik(sds, p, detailed=False):
    """M2 全程 5 维 Laplace 边缘对数似然 (对所有个体求和)."""
    tot, per = 0.0, []
    for sd in sds:
        v, _, _ = laplace_subject(sd, p)
        tot += v
        if detailed:
            per.append(v)
    return (tot, per) if detailed else tot


def fit_diag(sds, p):
    """汇总 Laplace 的收敛诊断 (拟合前必看: 非收敛会伪装成"偏倚")."""
    it, gn, cl, fb = [], [], 0, 0
    for sd in sds:
        _, _, info = laplace_subject(sd, p)
        it.append(info['iters'])
        gn.append(info['gnorm'])
        cl += info['clipped']
        fb += int(info['fallback'])
    return dict(iters=np.array(it), gnorm=np.array(gn), clipped=cl, fallback=fb)


# ================================================================ 向量化路径
# 逐个体 Python 循环在 N=500 时约 0.22 s/个体 => 单次似然 110 s, 做不动优化。
# 下面把所有个体并成一维 (N, Q) 同时迭代牛顿, 行级量用 reduceat 按个体求和。
# 逐个体版 `_terms` 保留为**参照实现**, 专门用来交叉验证向量化版。
CAP_Q = 200.0        # 允许的 Mahalanobis 上界 (先验下 chi2_5 > 200 的概率 ~1e-40)
IS_BAD = []          # 重要性抽样中被剔除的非有限权重点数 (每次 is_subject 追加一条)


def prep_flat(rec):
    """扁平化的数据集: 行级数组 + 个体段边界, 供向量化似然使用。"""
    N = len(rec['tau'])
    K = rec['omega'].shape[1]
    n_i = np.array([len(v) for v in rec['visits']])
    starts = np.concatenate([[0], np.cumsum(n_i)[:-1]]).astype(int)
    rid = np.repeat(np.arange(N), n_i)
    tau = np.asarray(rec['tau'], dtype=float)
    uu = 0.5 * tau[:, None] * (_GLX[None, :] + 1.0)          # (N,NG)
    ww = 0.5 * tau[:, None] * _GLW[None, :]                  # (N,NG)
    d = np.column_stack([(rec['delta'] == 1).astype(float),
                         (rec['delta'] == 2).astype(float)])
    return dict(N=N, K=K, rid=rid, starts=starts, n_i=n_i,
                t=np.asarray(rec['t'], dtype=float),
                y=np.nan_to_num(rec['yobs'], nan=0.0),
                R=np.asarray(rec['R'], dtype=float),
                x=np.asarray(rec['x'], dtype=float),
                z=np.asarray(rec['z'], dtype=float),
                tau=tau, d=d, uu=uu, ww=ww)


def _terms_vec(D, b, p):
    """向量化 _terms: b (N,Q) -> loglik (N,), grad (N,Q), hess (N,Q,Q)."""
    N, K = D['N'], D['K']
    u0, u1, om = b[:, 0], b[:, 1], b[:, 2:]
    A_ = p['b00'] + D['x'] @ p['b01'] + u0
    B_ = p['b10'] + D['x'] @ p['b11'] + u1
    C_ = p['b20'] + D['x'] @ p['b21']
    rid, t, y, R = D['rid'], D['t'], D['y'], D['R']
    st_i = D['starts']

    # ---- P1
    th = A_[rid] + B_[rid] * t + C_[rid] * t ** 2
    sz = D['z'] @ p['tau1'][:2]                              # (N,K)
    st = p['tau1'][2]
    logvar = p['tau0'][None, :] + sz[rid] + t[:, None] * st[None, :] + om[rid]
    var = np.exp(logvar)
    e = y - (p['a'][None, :] + p['b'][None, :] * th[:, None])   # (n,K)
    l1 = R * (-0.5 * np.log(2 * np.pi) - 0.5 * logvar - 0.5 * e ** 2 / var)
    logL1 = np.add.reduceat(l1.sum(axis=1), st_i)

    # ---- P4
    kap, eta = p['kappa'], p['eta']
    uu, ww = D['uu'], D['ww']                                # (N,NG)
    thg = A_[:, None] + B_[:, None] * uu + C_[:, None] * uu ** 2
    l0 = ((kap[None, :, None] / eta[None, :, None])
          * (np.maximum(uu[:, None, :], 1e-12) / eta[None, :, None])
          ** (kap[None, :, None] - 1.0))                     # (N,2,NG)
    Ir = np.zeros((N, 2, 3))
    for r in range(2):
        lin = ((D['z'] @ p['gamma'][r])[:, None] + p['alpha_theta'][r] * thg
               + (om @ p['alpha_sigma'][r])[:, None])
        mx = lin.max(axis=1, keepdims=True)
        wgt = ww * l0[:, r, :] * np.exp(lin - mx)
        for m in range(3):
            Ir[:, r, m] = np.exp(mx[:, 0]) * (wgt * uu ** m).sum(axis=1)
    Aint = Ir[:, :, 0].sum(axis=1)
    dv = D['d'].sum(axis=1)
    thr = A_ + B_ * D['tau'] + C_ * D['tau'] ** 2
    l0_tau = (kap[None, :] / eta[None, :]) * (np.maximum(D['tau'], 1e-12)[:, None]
                                              / eta[None, :]) ** (kap[None, :] - 1.0)
    dl = np.zeros(N)
    g_th = np.zeros(N)
    g_sg = np.zeros((N, K))
    for r in range(2):
        lin_tau = (D['z'] @ p['gamma'][r] + p['alpha_theta'][r] * thr
                   + om @ p['alpha_sigma'][r])
        dl += D['d'][:, r] * (np.log(l0_tau[:, r]) + lin_tau)
        g_th += D['d'][:, r] * p['alpha_theta'][r]
        g_sg += D['d'][:, r][:, None] * p['alpha_sigma'][r][None, :]

    cj, wj = _frailty_nodes(p['kappa_CR'], p['s0'])
    ecj = np.exp(cj)
    M = dv[:, None] * cj[None, :] - ecj[None, :] * Aint[:, None]
    mx = M.max(axis=1, keepdims=True)
    ew = wj[None, :] * np.exp(M - mx)
    Ssum = ew.sum(axis=1)
    logS = mx[:, 0] + np.log(Ssum)
    r1 = (ew * ecj[None, :]).sum(axis=1) / Ssum
    r2 = (ew * ecj[None, :] ** 2).sum(axis=1) / Ssum
    logL4 = dl + logS

    # ---- 对 b 的导数
    grad = np.zeros((N, Q_BLOCK))
    hess = np.zeros((N, Q_BLOCK, Q_BLOCK))
    bl = p['b'][None, :]                                     # (1,K)
    eu = R * e / var                                         # (n,K)
    grad[:, 0] = np.add.reduceat((eu * bl).sum(axis=1), st_i)
    grad[:, 1] = np.add.reduceat((eu * bl * t[:, None]).sum(axis=1), st_i)
    grad[:, 2:] = np.add.reduceat(R * (-0.5 + 0.5 * e ** 2 / var), st_i, axis=0)
    b2 = bl ** 2
    hess[:, 0, 0] = -np.add.reduceat((R * b2 / var).sum(axis=1), st_i)
    h_u0u1 = -np.add.reduceat((R * b2 * t[:, None] / var).sum(axis=1), st_i)
    hess[:, 0, 1] = h_u0u1
    hess[:, 1, 0] = h_u0u1
    hess[:, 1, 1] = -np.add.reduceat((R * b2 * (t ** 2)[:, None] / var).sum(axis=1), st_i)
    h_u0om = -np.add.reduceat(R * e * bl / var, st_i, axis=0)          # (N,K)
    h_u1om = -np.add.reduceat(R * e * bl * t[:, None] / var, st_i, axis=0)
    h_omom = -np.add.reduceat(0.5 * R * e ** 2 / var, st_i, axis=0)
    for k in range(K):
        hess[:, 0, 2 + k] = h_u0om[:, k]
        hess[:, 2 + k, 0] = h_u0om[:, k]
        hess[:, 1, 2 + k] = h_u1om[:, k]
        hess[:, 2 + k, 1] = h_u1om[:, k]
        hess[:, 2 + k, 2 + k] = h_omom[:, k]

    a_th, a_sg = p['alpha_theta'], p['alpha_sigma']
    m0, m1, m2 = Ir[:, :, 0], Ir[:, :, 1], Ir[:, :, 2]
    Ag = np.zeros((N, Q_BLOCK))
    Ah = np.zeros((N, Q_BLOCK, Q_BLOCK))
    Ag[:, 0] = (a_th * m0).sum(axis=1)
    Ag[:, 1] = (a_th * m1).sum(axis=1)
    Ag[:, 2:] = (a_sg * m0[:, :, None]).sum(axis=1)
    Ah[:, 0, 0] = (a_th ** 2 * m0).sum(axis=1)
    Ah[:, 0, 1] = Ah[:, 1, 0] = (a_th ** 2 * m1).sum(axis=1)
    Ah[:, 1, 1] = (a_th ** 2 * m2).sum(axis=1)
    for k in range(K):
        Ah[:, 0, 2 + k] = Ah[:, 2 + k, 0] = (a_th * a_sg[:, k] * m0).sum(axis=1)
        Ah[:, 1, 2 + k] = Ah[:, 2 + k, 1] = (a_th * a_sg[:, k] * m1).sum(axis=1)
        for l in range(K):
            Ah[:, 2 + k, 2 + l] = (a_sg[:, k] * a_sg[:, l] * m0).sum(axis=1)

    grad[:, 0] += g_th - r1 * Ag[:, 0]
    grad[:, 1] += g_th * D['tau'] - r1 * Ag[:, 1]
    grad[:, 2:] += g_sg - r1[:, None] * Ag[:, 2:]
    v1 = r2 - r1 ** 2
    for a_ in range(Q_BLOCK):
        for b_2 in range(Q_BLOCK):
            hess[:, a_, b_2] += (-r1 * Ah[:, a_, b_2]
                                 + v1 * Ag[:, a_] * Ag[:, b_2])
    return logL1 + logL4, grad, hess


def _logprior_vec(b, p):
    Sg = p['Sigma']
    _, ld = np.linalg.slogdet(Sg)
    quad = np.einsum('si,ij,sj->s', b, p['Sigma_inv'], b)
    lp = -0.5 * Q_BLOCK * np.log(2 * np.pi) - 0.5 * ld - 0.5 * quad
    return lp, -b @ p['Sigma_inv']


def _negdef(TH):
    """把批量 Hessian 逐个强制负定 (P4 的 Hessian 含秩 1 正项), 返回 (TH_shifted, shift)。"""
    w = np.linalg.eigvalsh(0.5 * (TH + np.transpose(TH, (0, 2, 1))))
    shift = np.maximum(w[:, -1] + 1e-8, 0.0)
    return TH - shift[:, None, None] * np.eye(Q_BLOCK)[None, :, :], shift


def laplace_all(D, p, iters=30, tol=1e-6, b0=None, ls_rounds=25, verbose=False):
    """向量化 Laplace: 所有个体的牛顿迭代并排跑。返回 (per-subject log 边缘, b_hat, diag)。

    两处数值护栏, 都是"把试探点挡在溢出区之外", 不是模型改动:
      (1) **盒约束** |b_j| <= sqrt(CAP_Q * Sigma_jj): 先验下 chi2_5 > CAP_Q 的概率 ~1e-40,
          故盒外点对积分无贡献; 但 omega 过负会让 exp(logvar) 下溢为 0, 接着 e^2/var
          变 inf/nan, 污染整条梯度。
      (2) **向量化回溯线搜索**: P4 的 Hessian 含秩 1 正项 => 目标非凹, 纯牛顿会震荡。
          只有上一步没上升的个体才减半步长, 故绝大多数个体一轮就接受, 开销接近无。

    b0 可传上一轮参数下的 b_hat 做热启动 —— 优化循环里这是最大的省时项
    (热启动后通常 2-3 步收敛, 冷启动需 10 余步)。
    """
    N = D['N']
    box = _box(p)
    b = np.zeros((N, Q_BLOCK)) if b0 is None else np.array(b0, dtype=float)
    Si = -p['Sigma_inv'][None, :, :]

    def post(bb):
        ll_, g_, H_ = _terms_vec(D, bb, p)
        lp_, gp_ = _logprior_vec(bb, p)
        return ll_ + lp_, g_ + gp_, H_ + Si

    cur, tg, TH = post(b)
    it = 0
    ls_total = 0
    for it in range(iters):
        if np.all(np.max(np.abs(tg), axis=1) < tol):
            break
        Hs, _ = _negdef(TH)
        step = np.linalg.solve(Hs, tg[..., None])[..., 0]
        # 步长上限必须**等比缩放**, 不能逐坐标 clip: Hs 负定时 -step 是严格上升方向
        # (方向导数 = -tg' Hs^{-1} tg > 0), 逐坐标截断会改变向量朝向, 使截断后的步
        # 不再是上升方向 —— 实测这会让一批个体的线搜索永远找不到上升, b_hat 卡在初值。
        scl = np.maximum(1.0, np.max(np.abs(step), axis=1) / 2.0)
        step = step / scl[:, None]
        alpha = np.ones(N)
        done = np.zeros(N, dtype=bool)
        tot_prev = cur.sum()
        for _r in range(ls_rounds):
            if done.all():
                break
            # 整批求值 (子集求值需给 _terms_vec 加行级筛选, 不值当);
            # 已收敛者的 alpha 已置 0 -> cand 与 b 逐位相同 -> 恒被接受, 不受影响。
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
        if cur.sum() - tot_prev < 1e-8 * N:                    # 整轮无实质增益 -> 停
            break
        if not done.any():                                     # 全线无法上升 -> 停
            break
    cur, tg, TH = post(b)
    gn = np.max(np.abs(tg), axis=1)
    Hs, shift = _negdef(TH)
    ld = np.linalg.slogdet(-Hs)[1]                             # 已在负定矩阵上取值
    val = cur + 0.5 * Q_BLOCK * np.log(2 * np.pi) - 0.5 * ld
    diag = dict(iters=it, gnorm=gn, nshift=(shift > 0).astype(int),
                max_abs_b=np.max(np.abs(b), axis=1), ls_calls=ls_total)
    if verbose:
        print(f"    [laplace_all] {it} 步, 线搜索调用 {ls_total} 次, "
              f"|grad| 中位 {np.median(gn):.2e}, 未收敛 {int((gn > 1e-4).sum())}/{N}")
    return val, b, diag


# ---------------------------------------------------------------- 重要性抽样参考
def is_subject(sd, p, S=40000, nu=6.0, rng=None, burn_iters=60):
    """独立参照: 以 Laplace 众数为中心的多变量 t 重要性抽样, 估 ∫ L phi db。

    用途**仅是验证 Laplace 的精度**, 不进入拟合主循环 (慢且带 MC 噪声)。
    """
    rng = np.random.default_rng(0) if rng is None else rng
    _, bhat, _ = laplace_subject(sd, p, iters=burn_iters)
    _, tot_g, tot_H = _logpost(sd, bhat.reshape(1, -1), p)
    _, Scale, _ = _nsd_split(tot_H)          # = (-H)^{-1}, 特征值已夹正
    Scale = 0.5 * (Scale + Scale.T)
    Lc = np.linalg.cholesky(Scale)
    z = rng.standard_normal((S, Q_BLOCK))
    gchi = rng.chisquare(nu, S)
    b = bhat[None, :] + (z @ Lc.T) / np.sqrt(gchi / nu)[:, None]
    # 与 laplace_subject 同一盒约束: t_6 重尾, 极端抽样点会让 exp(logvar) 下溢 / exp(alpha_th*theta) 上溢。
    # 盒外点对积分的贡献 ~1e-40 量级, 剔除不改变结果, 却能避免 inf/nan 污染 logsumexp。
    b = np.clip(b, -_box(p)[None, :], _box(p)[None, :])

    llS, _, _ = _terms(sd, b, p)
    lpS, _, _ = _logprior(b, p)
    # proposal: t_nu(bhat, Scale)
    from math import lgamma
    d = b - bhat[None, :]
    m = np.einsum('si,ij,sj->s', d, np.linalg.inv(Scale), d)
    _, ldS = np.linalg.slogdet(Scale)
    lq = (lgamma((nu + Q_BLOCK) / 2) - lgamma(nu / 2) - 0.5 * Q_BLOCK * np.log(nu * np.pi)
          - 0.5 * ldS - 0.5 * (nu + Q_BLOCK) * np.log1p(m / nu))
    lw = llS + lpS - lq
    # t_6 尾巴重, 偶有抽样点落在 exp 溢出区 (P4 的 exp(alpha_th*theta) 可到 1e22 再乘节点权重)。
    # 这些点权重本就趋 0, 但 inf/nan 会污染 logsumexp, 故直接判为 -inf 剔除。
    n_bad = int(np.sum(~np.isfinite(lw)))
    if n_bad:
        IS_BAD.append(n_bad)
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    mx = lw.max()
    if not np.isfinite(mx):
        raise RuntimeError("重要性抽样全部权重非有限: Laplace 众点或 Scale 有问题")
    return float(mx + np.log(np.mean(np.exp(lw - mx))))
