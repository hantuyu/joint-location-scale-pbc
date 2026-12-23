# -*- coding: utf-8 -*-
r"""带盒约束惩罚的 Objective 子类 (2026-11-05)。

**为什么需要。** S3/rep4 上 BFGS 在第 180 次迭代附近把基线风险的 Weibull
尺度 `eta = exp(v)` 推到 0 附近, `(u/eta)**(kappa-1)` 溢出成 inf,
`log(l0_tau)` 得到 -inf, 内层 Hessian 变 nan, `_negdef` 的 eigh 抛
"Eigenvalues did not converge", 整只拟合作废 (319 s 之后)。

**做法。** 在 v 空间给每个坐标加一个区间 $[v_0-8,\;v_0+8]$, 越界部分加
二次惩罚 $10^3\sum d_j^2$ ($d_j$ 为越界量)。$e^8\approx3\times10^3$ 对任何
对数尺度参数都足够宽松, 只在数值上会毁掉似然的方向上起作用。惩罚项连续可导,
$f$ 与 `grad` 都加上它, 优化器的判据仍是同一个良定义函数。

**公平性。** LAP / Marg-v / 对照模型用同一个盒子宽度与同一个惩罚系数。
"""
import numpy as np

import jmfit as jf

W = 8.0
PEN = 1e3

# 逐坐标半宽 (2026-11-05, 方案 §9)。均匀 ±8 对 logit 类坐标太宽: 记录率
# 99.87% 的标志物上 pi0 的 MLE 贴近单调边界, 它会一路走到盒边并把整只拟合
# 判成失败 (试跑 S4/rep10: pi0[0] 走到 14.4, ll 只涨 0.0013)。
# 按参数的**尺度含义**给宽度, 是预先固定的规则, 与数据无关:
#   logit 尺度 (pi0/pi1)      ±3   -> P 不出 (0.05, 0.95) 的邻域之外太远
#   对数方差/尺度             ±4   -> 方差比 e^8 ≈ 3e3
#   关联参数                  ±5   -> HR 比 e^5 ≈ 150
#   其余 (固定效应/形状尺度)  ±8
_W_TABLE = (('pi0', 3.0), ('pi1', 3.0),
            ('tau0', 4.0), ('log_sigma_O', 4.0), ('log_a_S', 4.0),
            ('log_sigma_S', 4.0), ('log_a_U', 4.0),
            ('alpha_theta', 5.0), ('alpha_sigD', 5.0), ('alpha_sigT', 5.0),
            ('alpha_O', 5.0), ('gamma', 5.0), ('gamma_O', 5.0))


def widths(sp, default=W):
    """逐坐标搜索半宽 (v 空间)。与 §9 的表一一对应。"""
    w = np.full(int(sp.pdim), float(default))
    for nm, val in _W_TABLE:
        sl = sp.slices.get(nm)
        if sl is not None and sl.stop > sl.start:
            w[sl] = val
    sl = sp.slices.get('L')
    if sl is not None:
        # L 只缩对角元 (对数尺度), 交叉元保持 ±8
        Lidx = sp.L_idx
        for t_, (i, j) in enumerate(Lidx):
            if i == j:
                w[sl.start + t_] = 4.0
    # 被钉住的坐标 (fix_kappa_CR / fix_alpha_sigT) 是零 score 列, parameter
    # 不进似然 —— 对它们的任何位移都无意义, 也不该被判成"顶到盒边"。给一个
    # 实际上不生效的宽度即可 (惩罚项永不触发, box_hit 的比值 ≈ 0)。
    for nm, fx in (('kappa_CR', getattr(sp, 'fix_kappa_CR', None)),
                   ('alpha_sigT', getattr(sp, 'fix_alpha_sigT', None)),
                   ('alpha_sigD', getattr(sp, 'fix_alpha_sigD', None))):
        if fx is None:
            continue
        sl = sp.slices.get(nm)
        if sl is not None and sl.stop > sl.start:
            w[sl] = 1e9
    return w


class BoxObjective(jf.Objective):
    def __init__(self, *a, width=W, pen=PEN, **kw):
        super().__init__(*a, **kw)
        self.width, self.pen = float(width), float(pen)
        self.box = None

    def set_box(self, v0, w=None):
        v0 = np.asarray(v0, dtype=float)
        if w is None:
            w = widths(self.sp, self.width)
        w = np.asarray(w, dtype=float)
        self.box = (v0 - w, v0 + w)
        return self

    def _dv(self, w):
        if self.box is None:
            return None
        v = self.to_v(w)
        lo, hi = self.box
        return np.maximum(lo - v, 0.0) - np.maximum(v - hi, 0.0)

    def f(self, w):
        try:
            base = super().f(w)
        except Exception:
            base = 1e12
        d = self._dv(w)
        if d is None:
            return base
        return base + self.pen * float(d @ d)

    def grad(self, w, **kw):
        try:
            g = super().grad(w, **kw)
        except Exception:
            g = np.zeros_like(np.asarray(w, dtype=float))
        d = self._dv(w)
        if d is None:
            return g
        gw = 2.0 * self.pen * d
        if self.scale is not None:
            gw = gw * self.scale
        return g + gw
