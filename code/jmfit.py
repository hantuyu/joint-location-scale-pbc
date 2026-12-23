# -*- coding: utf-8 -*-
"""M1/M3 (jmlik) 与 M2 (m2lik_palma) 的 Laplace 极大似然、标准误与批量重复。

优化器: scipy BFGS (或 L-BFGS-B), 外层梯度用**隐函数微分** (包络定理 +
logdet 总导数), 只有函数求值走 Laplace。每个试探点以上一步的 b_hat 热启动
—— 这是主要省时项 (热启动后内层牛顿通常 2-3 步收敛, 冷启动十余步)。

    参数        N=312 单次 parts / grad(central) / grad(forward,h=1e-7)
    M1 P=66     0.5s  /  1.0s  /  0.3s
    M2 P=97     3.9s  /  8.9s  /  3.5s
    M3 P=76     3.9s  /  9.6s  /  ~3s

前向差分的绝对误差约为 max|g| 的 1e-4 量级 (h=1e-7), 对 BFGS 无可见影响;
需要高精度核对时用 gmode='central'。

标准误: BHHH (scores 外积)  I = sum_i s_i s_i',  s_i = ∂(个体 i 的边缘 loglik)/∂v
再经 delta 方法 (nat_cov) 变换到自然参数。BHHH 在有限样本下可能低估;
正文报覆盖率时应在部分重复上用 se_numhess 核对同量级。
"""
import time

import numpy as np

import jmlik as jm

try:
    from scipy.optimize import minimize
    _HAS_SCIPY = True
except ImportError:                                          # pragma: no cover
    _HAS_SCIPY = False

__all__ = ['Objective', 'fit', 'polish', 'se_bhhh', 'se_numhess', 'run_reps',
           'summarize', 'SEED0', 'CONV_GRAD_TOL', 'MAX_RESTART']

SEED0 = 20261007          # seed = SEED0 + rep; 模型档与场景**都不进种子**

# ---------------------------------------------------------------- 收敛判定
# 判定口径 (见 模拟研究_正文.md §3): 一个重复算"收敛", 需同时满足
#   (a) L-BFGS-B 自报 success;
#   (b) v 空间梯度无穷范数 <= CONV_GRAD_TOL (w 空间已预条件, 故看 v 空间);
#   (c) vhat 全为有限值。
# 不收敛的重复**不丢弃**: 计入分母并单独报比例, 同时给出剔除前后的汇总。
CONV_GRAD_TOL = 1e-3
MAX_RESTART = 2           # 初次不收敛时, 最多再以抖动初值重启几次

# --------------------------------------------------------------- 兜底热启动
# 问题 (2026-10-07 定位): Objective.parts 默认用 self.b_cache 热启动内层
# Laplace 牛顿法。但**内层牛顿不是全局收敛的** —— 从远处起点出发会落进坏盆地,
# 实测在同一 vhat 处: b0=0 得 -12952.05 (gnorm 8.5e-07), b0=b_cold+5 得
# -1564121 (gnorm 9.1e+05), b0~N(0,3) 得 -1.18e8 (gnorm 4.0e+08)。
# 于是 f() 评的东西随优化路径漂移, 而 grad() 用固定 b0 —— 两者不是同一个函数,
# 症状就是 |grad_v|inf 高达 7.2e+03 却报 "相对函数下降达标"。
#
# 兜底: 热启动解出来若 gnorm 仍然很大, 判定为掉进坏盆地, 改冷启动重解一遍,
# 取两者中更优的一个。坏盆地的 gnorm 实测 >= 2.5e+02, 好解 ~1e-06, 阈值取
# 1e-2 有四个数量级的余量, 不会误伤正常收敛的个体。
# 默认 safe=False 保持原行为, 使模拟研究 (R=500) 的已有结果**逐位不变**。
FALLBACK_GNORM = 1e-2


def _prior_hess(p, sp):
    """随机效应先验在 b 上的 Hessian (块对角: -Sigma^{-1}, -1/sigma_O^2)。"""
    Si = np.zeros((sp.Q, sp.Q))
    Si[:sp.Q0, :sp.Q0] = -p['Sigma_inv']
    if sp.has_bO:
        Si[sp.i_bO, sp.i_bO] = -1.0 / p['sigma_O'] ** 2
    return Si


# ================================================================ 目标函数
class Objective:
    """-总对数似然。缓存 b_hat 供下一步热启动。

    支持对角预条件: 内部以 w 为优化变量, v = scale * w。各参数灵敏度相差几个
    量级 (tau0/tau1 的 |grad| 可到 1e2 而 b20 只有 1e-2), 不缩放时 L-BFGS-B
    的 gtol 判据被最陡的那个坐标绑架, 60 次迭代也停不下来。取
    scale_j = 1/max(|grad_j(v0)|, 1e-8) 使初始梯度 L∞ 归一到 O(1)。

    safe=True 时给热启动加兜底 (见文件头 FALLBACK_GNORM): 热启动若落进坏盆地
    就冷启动重解并取更优者, 使 f 与 grad 评的是同一个良定义函数。应用研究用
    safe=True; 默认 False 以保持模拟研究的已有结果逐位不变。
    """

    def __init__(self, D, sp, scale=None, safe=False, warm=True, lik=None):
        self.D, self.sp = D, sp
        self.lik = jm if lik is None else lik
        # 先验 Hessian 也须走 lik: jmlik_mv 把 v 钉在 0, 其先验 Hessian 在 v 那几行
        # 是 -PREC_V 而不是 -Sigma^{-1}。lik 未提供该钩子时用本模块的。
        self._ph = getattr(self.lik, '_prior_hess', _prior_hess)
        self.scale = None if scale is None else np.asarray(scale, dtype=float)
        self.safe = bool(safe)
        # warm=False: 每次求值都从 b=0 冷启动, 目标函数成为 v 的**良定义函数**。
        # 代价约 0.7 s/次似然 (warm 约 0.05 s)。safe 的 gnorm 兜底只能抓住
        # "没收敛到驻点"的坏解; 内层牛顿有**多个都收敛的局部模式**, 彼此可差
        # 13 个对数似然单位, gnorm 判据看不见 —— 只有去掉热启动才能根除。
        self.warm = bool(warm)
        self.b_cache = None
        self._v_cache = None
        # 外层梯度差分模式。central 成本 2P 次 terms_vec, forward 只需 P 次。
        # 实测 forward+h=1e-7 的绝对误差约为 max|g| 的 1e-4 量级, 对 BFGS
        # 的方向没有可见影响, 而成本降到 1/2~1/3 (P=97 时 8.9s -> 3.5s)。
        # scores() 仍用中心差分, 标准误不受影响。
        self.gmode = 'central'
        self.gh = 1e-5
        self.nfev = 0
        self.n_fallback = 0
        self.t_eval = 0.0
        # 2026-11-03: 记录"求值过程中见到的最好可行点"。内层牛顿在个别 psi 上
        # 会发散到 nan, 使 _negdef 的 eigh 抛 LinAlgError; scipy 的 BFGS 不保留
        # 途中点, 整个拟合就此报废 (实测 rep1/4/20 的 LAP 都在 ll 已经爬到 19
        # 之后炸掉)。有了这个记录, 调用方可以回退到最好的可行点继续收尾。
        self.best_w = None
        self.best_ll = -np.inf

    def to_v(self, w):
        w = np.asarray(w, dtype=float)
        return w if self.scale is None else w * self.scale

    def to_w(self, v):
        v = np.asarray(v, dtype=float)
        return v if self.scale is None else v / self.scale

    # ---- 原始量 (以 v 为自变量)
    def parts(self, v, b0='auto'):
        if isinstance(b0, str):            # 'auto' -> 用缓存; 数组则直接用
            b0 = self.b_cache
        if not self.warm:
            b0 = None                      # 确定性冷启动: 目标函数只依赖 v
        t0 = time.time()
        p = self.lik.unpack(v, self.sp)
        try:
            val, b, diag = self.lik.laplace_all(self.D, p, self.sp, b0=b0)
        except Exception:
            # 热启动的内层牛顿在坏盆地里会让 _negdef 的 eigh 抛 LinAlgError。
            # safe 的兜底原来只看"收敛了但收敛到坏点", 看不到"根本没跑完"。
            # 这里补上: safe 时改为冷启动重解, 让 f 在任何起点上都有定义
            # (剖面似然逐网格点重优化时必需, 否则 BFGS 第一步就被炸掉)。
            if not (self.safe and b0 is not None):
                raise
            val, b, diag = self.lik.laplace_all(self.D, p, self.sp, b0=None)
            self.n_fallback += 1
        if self.safe and b0 is not None and _bad_solve(diag, val):
            # 热启动掉进坏盆地 -> 冷启动重解, 取更优者 (能量化时才换)
            val2, b2, diag2 = self.lik.laplace_all(self.D, p, self.sp, b0=None)
            if not _bad_solve(diag2, val2) and (
                    not np.all(np.isfinite(val)) or val2.sum() > val.sum()):
                val, b, diag = val2, b2, diag2
            self.n_fallback += 1
        self.nfev += 1
        self.t_eval += time.time() - t0
        s = float(val.sum()) if np.all(np.isfinite(val)) else np.nan
        if np.isfinite(s) and s > self.best_ll:
            self.best_ll, self.best_w = s, np.array(v, dtype=float)
        return val, b, diag

    # ---- 优化变量是 w
    def f(self, w):
        v = self.to_v(w)
        val, b, _ = self.parts(v)
        self.b_cache = b
        self._v_cache = v
        return -float(val.sum())

    # ---------------------------------------------------------------- 包络梯度
    def _mode_state(self, v):
        """返回 (p, b_hat, Hc, Hinv, wc): 当前 v 下的内层模式与负定化 Hessian。"""
        if getattr(self, '_v_cache', None) is None or not np.array_equal(v, self._v_cache):
            val, b, _ = self.parts(v)
            self.b_cache = b
            self._v_cache = v
        b = self.b_cache
        p = self.lik.unpack(v, self.sp)
        _, _, H = self.lik.terms_vec(self.D, b, p, self.sp)
        Hp = H + self._ph(p, self.sp)[None, :, :]
        Hc, _, wc = self.lik._negdef(Hp, self.sp)
        Hinv = np.linalg.inv(Hc)
        return p, b, Hc, Hinv, wc

    def _cond_terms(self, v, b):
        """固定 b 的条件对数后验、其对 psi 的值、以及后验 Hessian。"""
        p = self.lik.unpack(v, self.sp)
        ll, _, H = self.lik.terms_vec(self.D, b, p, self.sp)
        lp, _ = self.lik._logprior_vec(b, p, self.sp)
        Hp = H + self._ph(p, self.sp)[None, :, :]
        Hc, _, _ = self.lik._negdef(Hp, self.sp)
        return ll + lp, Hc

    def _dH_db(self, p, b, eps=1e-4):
        """dH/db 张量 (N,Q,Q,Q): T[:,q,i,j] = ∂H_ij/∂b_q, 固定 psi。

        只需 2Q 次 terms_vec, 与参数维数 P 无关。
        """
        Q = self.sp.Q
        T = np.empty((self.D['N'], Q, Q, Q))
        for q in range(Q):
            bp = b.copy(); bp[:, q] += eps
            bm = b.copy(); bm[:, q] -= eps
            _, _, Hp = self.lik.terms_vec(self.D, bp, p, self.sp)
            _, _, Hm = self.lik.terms_vec(self.D, bm, p, self.sp)
            T[:, q, :, :] = (Hp - Hm) / (2.0 * eps)
        return T

    def _grad_exact(self, v, b, Hc, Hinv, h=1e-5, mode='central'):
        """Laplace 边缘梯度: 隐函数微分 + logdet 的总导数。

        val_i(psi) = cur_i(bhat,psi) + c - 0.5 log|−H_i(bhat,psi)|.
        在模式处 ∂cur/∂b = 0 (包络), 但 H 通过 bhat 依赖 psi:
            dbhat/dpsi = -H^{-1} ∂g/∂psi,
            dH/dpsi    = ∂H/∂psi + Σ_q (∂H/∂b_q)(dbhat_q/dpsi).
        于是 d val = ∂cur/∂psi - 0.5 tr(H^{-1} dH/dpsi)。
        ∂H/∂psi 与 ∂g/∂psi 用固定 b 的中心差分 (每次两次 terms_vec);
        ∂H/∂b_q 只算一次 (2Q 次 terms_vec)。
        """
        sp = self.sp
        T = self._dH_db(self._p_cache, b)
        g = np.zeros(v.size)

        def side(vv):
            pp = self.lik.unpack(vv, sp)
            ll_, gb_, H_ = self.lik.terms_vec(self.D, b, pp, sp)
            lp_, gpr_ = self.lik._logprior_vec(b, pp, sp)
            return ll_ + lp_, gb_ + gpr_, H_ + self._ph(pp, sp)[None]

        if mode == 'forward':
            c0, g0_, H0 = side(v)
            c0 = c0.sum()
        for j in range(v.size):
            hj = h * max(1.0, abs(v[j]))
            vp = v.copy(); vp[j] += hj
            cp, gp_, Hp = side(vp)
            if mode == 'central':
                vm = v.copy(); vm[j] -= hj
                cm, gm_, Hm = side(vm)
                dcur = (cp.sum() - cm.sum()) / (2.0 * hj)
                dg = (gp_ - gm_) / (2.0 * hj)
                dHpsi = (Hp - Hm) / (2.0 * hj)
            else:
                dcur = (cp.sum() - c0) / hj
                dg = (gp_ - g0_) / hj
                dHpsi = (Hp - H0) / hj
            db = -np.linalg.solve(Hc, dg[..., None])[..., 0]
            dH = dHpsi + np.einsum('nqij,nq->nij', T, db)
            tr = np.einsum('nij,nji->n', Hinv, dH).sum()
            g[j] = dcur - 0.5 * tr
        return g

    def grad(self, w, h=None, mode=None):
        """Laplace 边缘似然对 psi 的梯度 (精确到内层模式的隐函数微分)。

        每个参数 2 次 terms_vec (中心差分) 或 1 次 (前向), 加一次性 2Q 次
        terms_vec, 总计约 (2 或 1)P+2Q 次 O(n Q^2)。h/mode 缺省取
        self.gh/self.gmode, 使 `minimize(jac=obj.grad)` 直接用优化设定。
        """
        h = self.gh if h is None else h
        mode = self.gmode if mode is None else mode
        v = self.to_v(w)
        p, b, Hc, Hinv, _ = self._mode_state(v)
        self._p_cache = p
        g = self._grad_exact(v, b, Hc, Hinv, h=h, mode=mode)
        self.b_cache = b
        g = -g                                   # -loglik 的梯度 (v 空间)
        return g if self.scale is None else g * self.scale

    def grad_fd(self, w, h=1e-5, mode='central'):
        """旧的有限差分梯度 (每个参数重解内层模式); 仅用于校验 `grad`。"""
        v = self.to_v(w)
        b0 = self.b_cache
        g = np.zeros(v.size)
        f0 = None
        if mode == 'forward':
            f0 = float(self.parts(v, b0=b0)[0].sum())
        for j in range(v.size):
            hj = h * max(1.0, abs(v[j]))
            vp = v.copy(); vp[j] += hj
            sp_ = float(self.parts(vp, b0=b0)[0].sum())
            if mode == 'central':
                vm = v.copy(); vm[j] -= hj
                sm_ = float(self.parts(vm, b0=b0)[0].sum())
                g[j] = (sp_ - sm_) / (2.0 * hj)
            else:
                g[j] = (sp_ - f0) / hj
        self.b_cache = b0
        g = -g                                   # -loglik 的梯度 (v 空间)
        return g if self.scale is None else g * self.scale

    # ---- 逐个体 scores (在 v 空间, 顺带给出 v 空间梯度)
    def scores(self, w, h=1e-5):
        """返回 (S (N,P), grad_v (P,))。S 的第 i 行是个体 i 的 score。

        与 grad 同一批扰动, 故调用它比单独调 grad 不贵, 却多出整个信息矩阵。
        """
        v = self.to_v(w)
        p, b, Hc, Hinv, _ = self._mode_state(v)
        T = self._dH_db(p, b)
        sp = self.sp

        def side(vv):
            pp = self.lik.unpack(vv, sp)
            ll_, gb_, H_ = self.lik.terms_vec(self.D, b, pp, sp)
            lp_, gpr_ = self.lik._logprior_vec(b, pp, sp)
            return ll_ + lp_, gb_ + gpr_, H_ + self._ph(pp, sp)[None]

        S = np.zeros((self.D['N'], v.size))
        for j in range(v.size):
            hj = h * max(1.0, abs(v[j]))
            vp = v.copy(); vp[j] += hj
            vm = v.copy(); vm[j] -= hj
            cp, gp_, Hp = side(vp)
            cm, gm_, Hm = side(vm)
            dcur = (cp - cm) / (2.0 * hj)
            dg = (gp_ - gm_) / (2.0 * hj)
            dHpsi = (Hp - Hm) / (2.0 * hj)
            db = -np.linalg.solve(Hc, dg[..., None])[..., 0]
            dH = dHpsi + np.einsum('nqij,nq->nij', T, db)
            tr = np.einsum('nij,nji->n', Hinv, dH)
            S[:, j] = dcur - 0.5 * tr
        self.b_cache = b
        return S, S.sum(axis=0)

    # ---- 由初始点定预条件尺度
    def preset_scale(self, v0, mode='forward', how='auto', rel=0.1, floor=1e-2):
        """v = scale * w 的对角预条件.

        how='grad': scale_j = 1/max(|g_j|, 1). 纯梯度归一. 对 **极平坦** 的
                    方向 (如 M2 的 L 元素, |g_j| ~ 1e-2) 会给出上百的步长,
                    第一次试探就冲出可行域 —— 旧实现 floor=1e-8 的故障源.
        how='rel' : scale_j = rel*max(|v_j|, floor). 首步只做 rel 比例的相对
                    移动, 与参数量级无关, 对 M2 这种 93 维、曲率跨 6 个数量级
                    的问题最稳.
        how='auto': 两者取小. 既不让平坦方向迈大步, 也不让陡峭方向 (beta2
                    等, |g|~1e4) 的步长超过梯度归一后的值. 默认.

        **2026-11-02 修正 —— 零初值坐标不吃相对分支.** 相对分支 rel*|v0| 是
        "首步只走当前值的 rel 倍", 它假定 v0 是该坐标尺度的一个合理代表。
        对 v0 ≈ 0 的坐标 (L 的自由元、delta、b20 都从 0 或近 0 起步) 这个假设
        不成立: max(|v0|, floor) 退化成 floor, 步长被钉死在 rel*floor = 1e-3,
        **与该坐标的曲率和梯度完全无关**。PBC 的 Marg-v 就是被这一条卡住的:
        最大的 5 个 |dL/dv| (29.6 / 11.4 / 5.49 / 5.11 / 4.87) 全部落在
        v0 < 1e-2 的坐标上, 换算到 w 空间只剩 0.66 以下 (多数 ~3e-3),
        L-BFGS-B 在 900 次迭代上限内始终没把这些方向推动起来。
        故对 |v0| < floor 的坐标**只取梯度归一分支**: 首步在 v 空间迈约 1 个
        单位, 之后由 BFGS 的逆 Hessian 近似接管。其余坐标与旧规则逐位一致。
        """
        self.scale = None
        g = self.grad(self.to_w(v0), mode=mode)
        v0 = np.asarray(v0, dtype=float)
        if how == 'grad':
            self.scale = 1.0 / np.maximum(np.abs(g), 1.0)
        elif how == 'rel':
            self.scale = rel * np.maximum(np.abs(v0), floor)
        elif how == 'auto':
            sg = 1.0 / np.maximum(np.abs(g), 1e-8)
            rel_s = rel * np.maximum(np.abs(v0), floor)
            rel_s = np.where(np.abs(v0) < floor, np.inf, rel_s)
            self.scale = np.minimum(sg, rel_s)
        else:
            raise ValueError(f"how 只能是 'grad'/'rel'/'auto', 收到 {how!r}")
        return self.scale


# ================================================================ 拟合
def _bad_solve(diag, val):
    """内层 Laplace 是否掉进了坏盆地 (判据见文件头 FALLBACK_GNORM)。"""
    gn = np.asarray(diag['gnorm'], dtype=float)
    if not np.all(np.isfinite(val)) or not np.all(np.isfinite(gn)):
        return True
    return bool(gn.size and np.max(gn) > FALLBACK_GNORM)


def fit(D, sp, v0, maxiter=300, gtol=1e-4, mode='central', verbose=True,
        obj=None, prescale=True, pscale='auto', maxcor=10, ftol=1e-12,
        method='L-BFGS-B', gmode='forward', gh=1e-7,
        progress=False, progress_every=1, lik=None, bounds=None):
    """从 v0 出发做拟牛顿优化 (对角预条件后)。

    method: 'BFGS' (默认用于模拟) 或 'L-BFGS-B'。L-BFGS-B 的 ftol 判据在
    陡峭/平坦混合面上会过早终止 (实测 ftol=1e-12 仍会), BFGS 更稳。
    gmode/gh: 外层梯度的差分模式与步长。forward+h=1e-7 把梯度成本降到
    1/2~1/3, 绝对误差约 max|g| 的 1e-4; 需要高精度核对时改 gmode='central'。

    progress=True 时每 progress_every 个外层迭代打一行
    (迭代号 / loglik / |grad_w|inf / 累计秒), 供长跑观察进度。
    代价: 每行多一次 f 求值。
    """
    if not _HAS_SCIPY:
        raise RuntimeError("需要 scipy.optimize.minimize")
    obj = Objective(D, sp, lik=lik) if obj is None else obj
    obj.gmode, obj.gh = gmode, gh
    v0 = np.asarray(v0, dtype=float)
    if prescale:
        # **2026-11-02**: 预条件的梯度改用中心差分。前向差分默认步长 gh=1e-7,
        # 对 |v|~1e-3 的坐标 hj=1e-7 已经落到**数值积分的噪声地板之下**:
        # PBC 的 Marg-v 终点上 idx 6 (b20, v=0.005) 的前向导数是 +30.2,
        # 而同一点的中心差分(个体 score)是 −3.62, 差 8 倍且直接决定 scale。
        # 预条件每次拟合只做一次, 中心差分多一倍似然求值, 占比可忽略
        # (M3 的 P=77: 154 次 vs 300 次迭代 × 78 次 ≈ 0.7%)。
        obj.preset_scale(v0, mode='central', how=pscale)   # 代价 2 次梯度
    w0 = obj.to_w(v0)
    # 原生盒约束 (2026-11-05): bounds 是 **v 空间** 的 (lo, hi), 这里换算到
    # 预条件后的 w 空间。与罚函数相比, 投影步不会在边界附近扭曲 Hessian,
    # 也不会让终点梯度带上 2*pen*d 这一项 —— 终点就是**受约束的** MLE,
    # 可直接用原目标验收 (方案 §5.1)。只有 L-BFGS-B 支持。
    _bnd = None
    if bounds is not None:
        sc = obj.scale if obj.scale is not None else 1.0
        lo = np.asarray(bounds[0], float) / sc
        hi = np.asarray(bounds[1], float) / sc
        _bnd = list(zip(lo, hi))
        w0 = np.clip(w0, lo, hi)
    t0 = time.time()
    f0 = obj.f(w0)
    ctr = [0]

    def _cb(wk):
        # 只算 f (1 次似然); 不算 grad —— 那会多花一整次梯度, 冷启动下是
        # 数分钟的量级, 得不偿失。终点的 |grad| 由 fit 收尾时给出。
        ctr[0] += 1
        if ctr[0] % progress_every:
            return
        print(f"      [{ctr[0]:>4} 迭代] loglik {-obj.f(wk):>14.4f}   "
              f"{time.time()-t0:>7.0f}s", flush=True)

    if method == 'L-BFGS-B':
        _opt = dict(maxiter=maxiter, gtol=gtol, ftol=ftol,
                    maxcor=int(maxcor), maxfun=200000)
    else:                     # BFGS: 稠密逆 Hessian, 无 maxcor/ftol
        _opt = dict(maxiter=maxiter, gtol=gtol)
    if _bnd is not None and method != 'L-BFGS-B':
        raise ValueError("bounds 只对 method='L-BFGS-B' 有效")
    res = minimize(obj.f, w0, jac=obj.grad, method=method, bounds=_bnd,
                   callback=(_cb if progress else None), options=_opt)
    vhat = obj.to_v(res.x)
    val, b, diag = obj.parts(vhat)
    obj.b_cache = b
    sec = time.time() - t0
    # 收尾梯度用中心差分: 前向差分 h=1e-7 的绝对误差在 max|g| 的 1e-4 量级,
    # 换算到 w 空间就是一个 ~1e-2 的噪声地板 —— 用它判 gtol=1e-3 永远为假。
    gw = obj.grad(res.x, mode='central', h=1e-5)  # w 空间 (预条件后应 ~O(1))
    gv = gw if obj.scale is None else gw / obj.scale
    # BFGS 自带逆 Hessian 近似: Newton decrement 0.5 g'Hinv g 是该点还能
    # 提升的 ll 的一阶预测, 比 |g| 更能说明"是否真的到顶"——曲率大的方向上
    # |g| 可以很大而可提升量只有 1e-2 (rep12 的 b[1]: |g|=177, gain=0.08)。
    Hi = getattr(res, 'hess_inv', None)
    try:
        gain_pred = float(0.5 * gw @ (Hi @ gw))
        step_inf = float(np.max(np.abs(Hi @ gw)))
    except Exception:
        gain_pred, step_inf = np.nan, np.nan
    out = dict(vhat=vhat, loglik=float(val.sum()), f_start=float(f0),
               b_hat=b, diag=diag, loscale=obj.scale,
               success=bool(res.success), message=str(res.message),
               nit=int(res.nit), nfev=obj.nfev, sec=sec,
               n_fallback=obj.n_fallback, safe=obj.safe,
               grad_inf=float(np.max(np.abs(gw))),
               grad_inf_v=float(np.max(np.abs(gv))),
               gain_pred=gain_pred, step_inf=step_inf)
    if verbose:
        extra = (f", 冷启动兜底 {obj.n_fallback} 次" if obj.safe else "")
        print(f"    [fit {sp!r}] {res.nit} 迭代, {obj.nfev} 次似然, "
              f"{sec:.0f}s, loglik {f0:.1f} -> {out['loglik']:.1f}, "
              f"|grad_w|inf {out['grad_inf']:.2e} "
              f"(v 空间 {out['grad_inf_v']:.2e}), 上升 {out['loglik']-f0:+.2f}"
              f"{extra}")
    return out


# ================================================================ 精修
def polish(obj, v, niter=25, ridge=1e-6, maxstep=5.0, tol=1e-3,
           verbose=False, gtol=None, dtol=1e-8):
    """BHHH (Fisher scoring) 精修: 用个体 score 外积阵当外层拟牛顿阵。

    动机 (2026-10-18): BFGS 在 76-97 维、曲率跨 6 个数量级的面上反复报
    "Desired error not necessarily achieved due to precision loss", 每段
    约 30 次迭代即停, 续跑也仅在原地打转 —— 闸门 20 次 M1 无一达到
    |g_w|inf <= 1e-3。I = S'S 是 Laplace 边缘似然的信息阵, 在真值附近与
    -Hessian 同阶, 用它做步长可在少数迭代内到位; 平坦方向 (如 alpha_sigma
    的对比方向) 特征值小, 步长自然被压住, 正是需要的。

    gtol/dtol (**2026-11-02 加, 默认值与旧行为一致**): `gtol` 给了就以
    "w 空间 |g|inf <= gtol" 作为**达标**停止条件 —— 因为外层梯度是差分算的,
    追 |Δll| < 1e-8 已低于差分的数值精度, 没有意义; `dtol` 是原来的
    |Δll| 下限。两者都不给时行为与之前逐位相同。

    返回 dict(vhat, loglik, nit, ginf, ok)。
    """
    v = np.asarray(v, dtype=float)
    scale = obj.scale if obj.scale is not None else np.ones(v.size)
    f_old = -obj.f(obj.to_w(v))                    # obj.f 返回 -ll
    nit = 0
    ginf = np.inf
    for _ in range(niter):
        S, g = obj.scores(obj.to_w(v))
        ginf = float(np.max(np.abs(g * scale)))       # w 空间的 |g|inf
        if gtol is not None and ginf <= gtol:
            break                                     # 已达梯度验收目标
        I = S.T @ S
        lam = ridge * float(np.trace(I)) / v.size
        try:
            step = np.linalg.solve(I + lam * np.eye(v.size), g)
        except np.linalg.LinAlgError:
            break
        sw = step / scale
        mx = float(np.max(np.abs(sw)))
        if mx > maxstep:
            step *= maxstep / mx
        a = 1.0
        vn = fn = None
        for _ls in range(30):
            vn = v + a * step
            fn = -obj.f(obj.to_w(vn))
            if np.isfinite(fn) and fn > f_old + 1e-4 * a * float(g @ step):
                break
            vn = None
            a *= 0.5
        if vn is None:
            break
        moved = float(np.max(np.abs((vn - v) / scale)))
        v, dv = vn, fn - f_old
        f_old = fn
        nit += 1
        if verbose:
            print('      [polish %2d] ll %.4f  Δll %+.3e  |g_w| %.2e  move %.2e'
                  % (nit, f_old, dv, ginf, moved), flush=True)
        if moved < tol or abs(dv) < dtol:
            break
    # 收尾: 以 v 处的模式与梯度为准。梯度用 scores 的中心差分 (h=1e-5), 与
    # 循环内同一口径; 不能用 obj.grad 的前向差分, 其噪声地板在 1e-2 量级。
    val, b, diag = obj.parts(v)
    obj.b_cache = b
    S, gv = obj.scores(obj.to_w(v))
    gw = gv * (obj.scale if obj.scale is not None else 1.0)   # -> w 空间
    ginf_out = float(np.max(np.abs(gw)))
    return dict(vhat=v, loglik=float(val.sum()), nit=nit, b_hat=b, diag=diag,
                ginf=ginf_out, ok=bool(np.isfinite(f_old)),
                g_sat=bool(gtol is not None and ginf_out <= gtol))


# ================================================================ 标准误
def se_bhhh(Samples, pdim=None):
    """BHHH: I = S'S, 返回 (se, I, 失败标记)。S 为 (N,P) 的 scores。"""
    S = np.asarray(Samples, dtype=float)
    I = S.T @ S
    try:
        se = np.sqrt(np.diag(np.linalg.inv(I)))
    except np.linalg.LinAlgError:
        se = np.full(S.shape[1], np.nan)
        return se, I, True
    bad = int(np.sum(np.diag(I) <= 0))
    return se, I, bool(bad)


def flatten_params(p, skip=('L', 'Sigma_inv')):
    """自然参数字典 -> {名字: 标量}。summ_sim 与 delta 方法共用同一套命名。"""
    out = {}
    for k, v in p.items():
        if k in skip:
            continue
        a = np.asarray(v, dtype=float)
        if a.ndim == 0:
            out[k] = float(a)
        elif a.ndim == 1:
            for j, x in enumerate(a):
                out['%s[%d]' % (k, j)] = float(x)
        elif a.ndim == 2:
            for i in range(a.shape[0]):
                # alpha_sigma 的第 1 行是移植侧约束 alpha_sT1=...=alpha_sTK 的
                # 复制 (unpack 里 np.full(K, alpha_sT)), 只保留一列, 否则汇总表
                # 会出现 K 行完全相同的参数。
                js = [0] if (k == 'alpha_sigma' and i > 0) else range(a.shape[1])
                for j in js:
                    out['%s[%d,%d]' % (k, i, j)] = float(a[i, j])
        else:
            out[k] = float(a.ravel()[0])
    return out


def lin_comb_se(names, C, pairs):
    """自然参数协方差阵 C 上的线性组合 SE。

    pairs: [(label, [(name, coef), ...]), ...]。缺失的名字跳过。
    用于 alpha_sigma 的派生量: 均值方向 = 共享尺度因子 zeta 的系数,
    对比方向 = 标志物特异的偏离 (见 模拟研究设计 §5.1)。
    """
    idx = {n: i for i, n in enumerate(names)}
    out = []
    for label, terms in pairs:
        c = np.zeros(len(names))
        got = False
        for nm, co in terms:
            j = idx.get(nm)
            if j is not None:
                c[j] = co
                got = True
        out.append((label, float(np.sqrt(max(c @ C @ c, 0.0))) if got
                    else float('nan')))
    return out


DERIVED_ALPHA = [
    ('asD_mean', [('alpha_sigma[0,0]', 1 / 3.0), ('alpha_sigma[0,1]', 1 / 3.0),
                  ('alpha_sigma[0,2]', 1 / 3.0)]),
    ('asD_c12', [('alpha_sigma[0,0]', 1.0), ('alpha_sigma[0,1]', -1.0)]),
    ('asD_c23', [('alpha_sigma[0,1]', 1.0), ('alpha_sigma[0,2]', -1.0)]),
    ('asT', [('alpha_sigma[1,0]', 1.0)]),
]


def nat_cov(lik, sp, v, S, h=1e-5):
    """v 空间 BHHH -> 自然参数的 delta-method 协方差。

    返回 (names, cov, rank, cond_r, ok)。S 为 (N,P) 的个体 score (对 v)。
    信息阵按特征值截断求逆: 未识别方向 (score 恒 0) 的特征值不参与,
    其对应的自然参数 SE 返回 inf/nan, 由汇总端丢弃。
    """
    S = np.asarray(S, dtype=float)
    if not np.all(np.isfinite(S)):
        return [], None, 0, np.inf, False
    I = S.T @ S
    w, V = np.linalg.eigh(I)
    mx = float(w[-1]) if w.size else 0.0
    keep = w > max(mx * 1e-10, 0.0)
    rank = int(keep.sum())
    if rank == 0 or mx <= 0:
        return [], None, 0, np.inf, False
    Vi = (V[:, keep] / w[keep]) @ V[:, keep].T
    cond_r = float(w[keep][-1] / w[keep][0])

    p0 = flatten_params(lik.unpack(v, sp))
    names = [k for k, x in p0.items() if np.isfinite(x)]
    J = np.zeros((len(names), v.size))
    for j in range(v.size):
        hj = h * max(1.0, abs(v[j]))
        vp = v.copy(); vp[j] += hj
        vm = v.copy(); vm[j] -= hj
        fp = flatten_params(lik.unpack(vp, sp))
        fm = flatten_params(lik.unpack(vm, sp))
        for i, nm in enumerate(names):
            a, b = fp.get(nm, np.nan), fm.get(nm, np.nan)
            J[i, j] = (a - b) / (2.0 * hj)
    bad = ~np.isfinite(J).all(1)
    C = J @ Vi @ J.T
    C[bad, :] = np.nan
    C[:, bad] = np.nan
    return names, C, rank, cond_r, True


def se_numhess(obj, v, h=None):
    """数值 Hessian 的观测信息 -> SE。**贵** (2*P*(P+1)/2 次似然), 仅用于核对。

    BHHH 在有限样本下会低估 SE, 而覆盖率是本文的性能度量之一, 故正文表格
    用的 SE 不能只信 BHHH —— 至少在一部分重复上用本函数核对同量级。
    """
    v = np.asarray(v, dtype=float)
    P = v.size
    if h is None:
        h = 1e-4
    b0 = obj.b_cache
    f = lambda vv: float(obj.parts(vv, b0=b0)[0].sum())
    H = np.zeros((P, P))
    hv = h * np.maximum(1.0, np.abs(v))
    for i in range(P):
        for j in range(i, P):
            vpp, vpm, vmp, vmm = (v.copy() for _ in range(4))
            vpp[i] += hv[i]; vpp[j] += hv[j]
            vpm[i] += hv[i]; vpm[j] -= hv[j]
            vmp[i] -= hv[i]; vmp[j] += hv[j]
            vmm[i] -= hv[i]; vmm[j] -= hv[j]
            H[i, j] = H[j, i] = (f(vpp) - f(vpm) - f(vmp) + f(vmm)) / \
                (4.0 * hv[i] * hv[j])
    obj.b_cache = b0
    I = -H
    try:
        se = np.sqrt(np.diag(np.linalg.inv(I)))
    except np.linalg.LinAlgError:
        se = np.full(P, np.nan)
    return se, I


# ================================================================ 批量重复
def converged(out):
    """(a)(b)(c) 三条同时满足才算收敛。见文件头 CONV_GRAD_TOL。"""
    return bool(out.get('success')
                and np.all(np.isfinite(out['vhat']))
                and out.get('grad_inf_v', np.inf) <= CONV_GRAD_TOL)


def _jitter(v0, seed, attempt, frac=0.15):
    """抖动初值以跳出坏驻点。按坐标各自灵敏度缩放 (近零坐标给绝对下限,
    否则 v0 里那些真值为 0 的坐标永远不动)。"""
    rng = np.random.default_rng(seed * 7919 + attempt)
    v0 = np.asarray(v0, float)
    return v0 + frac * np.maximum(np.abs(v0), 0.25) * rng.standard_normal(v0.size)


def _one_rep(args):
    """一次重复: 生成 -> 拟合(必要时抖动重启) -> 在解处取 scores -> BHHH 的 SE。

    **不收敛的重复照常返回**, 只是带上 converged=False / n_restart / message,
    由 summarize 决定是计入分母还是剔除。生成阶段一旦抛错则返回 None,
    由 run_reps 过滤 —— 一个坏样本不该带走整个 Pool。
    """
    rep, sp, cfg_fn, N, kw, fit_kw = args
    import simdgp as sg
    seed = SEED0 + rep                                   # 模型档/场景不进种子
    try:
        cfg = cfg_fn(N=N, seed=seed, **kw)
        rec = sg.simulate(cfg, seed=seed)
        D = jm.prep_flat(rec)
        v0 = jm.params_from_truth(cfg, sp)
        obj = Objective(D, sp)
        out, n_restart = None, 0
        for attempt in range(MAX_RESTART + 1):
            v_init = v0 if attempt == 0 else _jitter(v0, seed, attempt)
            n_restart = attempt              # attempt>0 即已重启过几次
            try:
                out = fit(D, sp, v_init, verbose=False, obj=obj, **fit_kw)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                continue
            if converged(out):
                break
        S, _ = obj.scores(obj.to_w(out['vhat']))         # scores 与梯度同批扰动
        se, I, bad = se_bhhh(S)
    except Exception as e:                               # 生成/预处理失败
        return dict(rep=rep, seed=seed, ok=False, converged=False,
                    error=f"{type(e).__name__}: {str(e)[:120]}")
    return dict(rep=rep, seed=seed, ok=True, loglik=out['loglik'], vhat=out['vhat'],
                se=se, scores=S, v_truth=v0,
                success=out['success'], converged=converged(out),
                n_restart=n_restart, message=str(out['message']),
                nit=out['nit'], sec=out['sec'], nfev=out['nfev'],
                grad_inf=out['grad_inf'], grad_inf_v=out['grad_inf_v'],
                scale=out['loscale'], se_bad=bad)


def run_reps(sp, cfg_fn, reps, N=500, n_jobs=1, kw=None, verbose=True,
             fit_kw=None):
    """按 rep 并行跑。seed = SEED0 + rep (见 场景与模型框架.md §3.1)。

    注意: n_jobs > 1 用 multiprocessing.Pool; 每档每场景独立, 故并行无副作用。
    **Windows 下调用方必须放在 if __name__ == '__main__' 之内** (spawn 语义)。
    """
    kw = kw or {}
    fit_kw = fit_kw or {}
    jobs = [(r, sp, cfg_fn, N, kw, fit_kw) for r in reps]
    t0 = time.time()
    if n_jobs == 1:
        res = [_one_rep(a) for a in jobs]
    else:
        import multiprocessing as mp
        with mp.Pool(n_jobs) as pool:
            res = []
            for i, r in enumerate(pool.imap_unordered(_one_rep, jobs)):
                res.append(r)
                if verbose:
                    print(f"    {i+1}/{len(jobs)} 完成", flush=True)
    res.sort(key=lambda d: d['rep'])
    if verbose:
        n_bad = sum(1 for d in res if not d.get('ok', True))
        n_conv = sum(1 for d in res if d.get('converged'))
        print(f"    {len(res)} 次重复, 用时 {time.time()-t0:.0f}s; "
              f"收敛 {n_conv} ({n_conv/max(len(res),1):.1%}), "
              f"不收敛 {len(res)-n_conv-n_bad}, 出错 {n_bad}")
    return res


# ================================================================ 汇总
def summarize(res, sp=None):
    """把重复结果汇成表 1/表 2 的四量。**不丢弃任何重复。**

    返回 dict:
      n_total     总重复数 (含不收敛、出错)
      n_conv      收敛数;  n_bad 出错数
      conv_rate   收敛比例 (报告用)
      cols        {'all': {...}, 'converged': {...}} —— 两套口径并置,
                  正文"剔除不收敛重复前后的结果"分别取这两列
    每套 cols 下: name -> (truth, est, bias, ase, ese, cp, var_ratio)
    """
    ok = [d for d in res if d.get('ok', True)]
    conv = [d for d in ok if d.get('converged')]
    out = dict(n_total=len(res), n_ok=len(ok), n_conv=len(conv),
               n_bad=len(res) - len(ok),
               n_restart=sum(d.get('n_restart', 0) for d in ok),
               conv_rate=len(conv) / max(len(res), 1),
               cols={})
    if sp is None or not ok:
        return out
    V = np.array([d['vhat'] for d in ok])
    SE = np.array([d['se'] for d in ok])
    T = np.array([d['v_truth'] for d in ok])
    is_c = np.array([d.get('converged', False) for d in ok])
    for tag, mask in (('all', np.ones(len(ok), bool)), ('converged', is_c)):
        if mask.sum() == 0:
            continue
        Vm, SEm, Tm = V[mask], SE[mask], T[mask]
        est, truth = Vm.mean(0), Tm.mean(0)
        ase = SEm.mean(0)
        ese = Vm.std(0, ddof=1) if mask.sum() > 1 else np.full(Vm.shape[1], np.nan)
        lo = Vm - 1.959964 * SEm
        hi = Vm + 1.959964 * SEm
        cp = ((lo <= Tm) & (Tm <= hi)).mean(0) * 100.0
        cols = {}
        for nm, sl in sp.slices.items():
            for j in range(sl.start, sl.stop):
                cols[(nm, j - sl.start)] = dict(
                    name=nm, idx=j - sl.start, truth=truth[j], est=est[j],
                    bias=est[j] - truth[j], ase=ase[j], ese=ese[j],
                    cp=cp[j], var_ratio=ese[j] ** 2 / max(ase[j] ** 2, 1e-300))
        out['cols'][tag] = cols
    return out
