# -*- coding: utf-8 -*-
"""三档模型的 Laplace 边缘似然 (M1 / M3)。M2 在 m2lik_palma.py。

档位由 Spec 的四个开关决定 (模拟研究设计_S1-S4.md §3.3):

    档    omega  ip(2a)  alpha_O  io(2b)   Q0   Q    P
    M1     ✓      ✗        —        ✗       7    7    63
    M3     ✓      ✓        ✓        ✓       7    8    77

Q0 = (u0, v_1..v_K, omega_1..omega_K) 块维, 走 Laplace, 先验 N(0, Sigma);
Q  = Q0 + 1{b^O 存在}, b^O 也走 Laplace 但先验独立 N(0, sigma_O^2).
M2 (Palma 2026) 的结构不同 (标志物特异 MELSM、无共享 theta、Q=9, P=93),
不经过本模块, 见 m2lik_palma.py。

验收脚本 `jmlik_selftest.py`: pack/unpack 往返、真值处内层全收敛、
解析梯度/Hessian 对有限差分、以及 2a 似然的独立数值复核。

--------------------------------------------------------------------------
_NOTE_BO: 为什么 b^O 进 Laplace 块 (与 §1.5 的字面不同)

§1.5 要求 b^O 与 c 一样"在 Laplace 块外积掉"。按字面实现, 代价是每个 c 节点
组合上**再跑一遍完整 Laplace 求解**, 即单次似然 × N_bO。实测 laplace_all 热启动
后 133 ms/次, 取 N_bO=12 即 1.6 s/次; M5/M3/M4 有 60+ 个固定参数, 一次 BFGS
拟合按 2000 次求值计约 53 min, 乘 R=500 是 18 天/格 —— 在做 R=500 的模拟研究
时不可行。

故 b^O 进 Laplace 块, 估计端的先验取 N(0, sigma_O^2)(这正是 §1.5 说的
Gauss–Hermite 所对应的分布族: Hermite 是正态的求积, Laguerre 才是 Gamma 的)。
代价是阶梯表的"数值积分维"从 5 变 6。

族差已于 2026-10-07 消除: 生成端 b^O 也改成**不平移的 N(0, kappa_O)**
(simdgp.py 的 cfg['bo_family']='normal'), 与式 (6) 的字面写法和估计端一致。
代价是 E[e^{b^O}] = e^{kappa_O/2} != 1, 故生成端在 lamU 上乘了
BO_RATE_CORR = e^{-kappa_O/2} 折回; **估计端 a_U 的真值必须取折回后的有效值**
—— 见 params_from_truth。cfg['bo_family']='gamma' 可切回旧的中心化 Gamma 作族差
敏感性对照, 此时 BO_RATE_CORR = 1。

--------------------------------------------------------------------------
2a (ip): 访视强度基线取**参数形式、与生成端同族** (2026-10-07 实现)

lambda_S(u; g*) = a_S exp{-0.5 ((u - g*)/sigma_S)^2}     # 方案分量: 高斯核
lambda_U(u)     = a_U exp{-b_U u}                        # 非计划分量: 指数衰减

(a_S, sigma_S, a_U, b_U) 四个标量入待估参数; gamma_O 一组, 两分量共用
(生成端 gamS/gamU 分开, S1 均为 0, 故合并不引入实际误设)。

似然是 gap-time 强度似然 (见 _visits_loglik): 每个完整间隔贡献密度项
log lambda^V(g) 与生存项, 末段(删失)只贡献生存项。两个分量的累积风险都可解析:
方案分量用 erf 闭式, 非计划分量在 alpha_O == 0 时用 (1-e^{-b_U g})/b_U 闭式、
alpha_O != 0 时对 u 作 16 点 Gauss-Legendre (theta 沿间隔变化)。

--------------------------------------------------------------------------
2b (io) 的 io_ks: 哪些标志物带记录子模型 (2026-10-07 加)

默认 io_ks = 全部 K 个 (模拟研究里三标志物的记录过程都生成、都估计)。

PBC 应用中胆红素与凝血酶原时间在全部 1945 次访视上**零缺失**, 即
R_ijk == 1 恒成立, 式子里的 pi0_k/pi1_k/pi2_k 完全分离、完全不可识别。
最低改动方案是 `Spec(..., io=True, io_ks=[2])`: 只让血小板携带记录子模型。

**不能只把 pi 置零**: b^O 也进线性预报子, pi == 0 时 logit P(R=1) = b^O != 0,
P(R=1) 仍不等于 1。必须把零缺失标志物**整列移出 P3-2b 的似然与导数**——
R == 1 时该列的对数似然贡献恒为 0, 移出不改似然值, 只去掉不可识别的参数。
参数总数随之从 9 个 pi 降到 3 个。

验收: io_ks 取默认 (全 K) 时, M2IO/M5 必须与加此开关前**逐位一致**。
"""
import numpy as np
from scipy.special import erf

from m2lik import (K_, D_SCALE, _GLX, _GLW, _NG, _gl_laguerre, _frailty_nodes,
                   CAP_Q, prep_flat as _prep_flat_m2)

__all__ = ['Spec', 'M1', 'M3', 'lay', 'unpack', 'pack',
           'prep_flat', 'marginal_loglik', 'laplace_all', 'terms_vec',
           'params_from_truth', 'fit_diag']


# ================================================================ 档位开关
class Spec:
    """一档的开关与参数布局。slices/pdim/L_idx 由开关推出, 与真实档位无硬编码。

    K      标志物数 (3)
    nx     theta 轨迹的协变量数 (x = 治疗组, 年龄 -> 2)
    nz     结局/观测模型协变量数 (z = 治疗组, 年龄 -> 2)
    omega  P2: 是否纳入 omega_ik
    ip     P3-2a: 是否纳入访视强度
    alpha_O  2a 的 theta 通道 (只有 ip=True 时有意义)
    io     P3-2b: 是否纳入记录指示

    nx/nz 分开是为了让 x 与 z 能取不同的列 (如 z 加基线分期而 x 不加)。
    默认相等且为 2, 与拆分之前的布局逐位一致。
    """

    def __init__(self, omega=True, ip=False, alpha_O=False, io=False, K=K_, nz=2,
                 io_ks=None, nx=2, w_rows=(0, 1), diag_v=False, delta_fe=False,
                 delta2_fe=False, delta_ks=None, cr_mean1=False,
                 block_cov=False, fix_kappa_CR=None, fix_alpha_sigT=None,
                 fix_alpha_sigD=None):
        if alpha_O and not ip:
            raise ValueError("alpha_O 只在 ip=True 时有意义")
        # delta_fe: 是否给测量方程加**标志物特异的固定线性漂移**
        #     y_ijk = a_k + b_k theta_i(t) + (delta_k + v_ik) t + eps
        # 其中 delta_1 = 0 (参照标志物)。
        # 动机 (2026-10-25): 原模型把 y_k 的均值斜率**硬性**约束为 b_k * beta_10,
        # 即三个标志物的均值斜率必须与载荷成比例。PBC 实测 within-person 斜率
        # 折算出的 beta_10 分别为 0.170 / 0.216 / 0.444, 相差 2.6 倍 —— 这条约束
        # 直接违背, 参数只能靠把 b_k 拉到畸值来"分摊"矛盾 (b_1 -> 0 的退化解
        # 或 b_3 = -32 的畸解), 并留下可观测的均值偏差 (胆红素 0.58)。
        # delta_k 让均值斜率变成 b_k beta_10 + delta_k, 保留"共同严重度轨迹"由
        # b_k beta_10 承担的解释, 同时放开比例约束。
        # 生成端 (simdgp) 没有 delta, 等价于真值 delta_k == 0, 故**全部模拟场景
        # 的数据与真值参数逐位不变**; 它是经验分析专用的扩展, 模拟研究仍用
        # delta_fe=False 的原模型 (否则会评估一个未在 DGP 里的参数)。
        self.delta_fe = bool(delta_fe)
        if self.delta_fe and K < 2:
            raise ValueError("delta_fe 至少要 2 个标志物 (delta_1 固定为 0)")
        # delta_ks: **哪些标志物带自由漂移**。默认 1..K-1 (参照标志物 k=0 固定)。
        # 2026-10-25 的 PBC 拟合显示 delta_3 (血小板) 的信息阵特征值为 0, SE 是
        # 估计值的 4.6 倍, 只贡献 1.0 个对数似然单位 —— 用 delta_ks=(1,) 把它固定
        # 在 0, 参数降到 71 且信息阵满秩。
        if self.delta_fe:
            self.delta_ks = (tuple(range(1, K)) if delta_ks is None
                             else tuple(int(k) for k in delta_ks))
            if not self.delta_ks or any(k < 1 or k >= K
                                        for k in self.delta_ks):
                raise ValueError(f"delta_ks 越界: {self.delta_ks} (K={K})")
            if len(set(self.delta_ks)) != len(self.delta_ks):
                raise ValueError(f"delta_ks 有重复: {self.delta_ks}")
        else:
            if delta_ks is not None:
                raise ValueError("给了 delta_ks 但 delta_fe=False")
            self.delta_ks = ()
        # delta2_fe: 再加一项标志物特异的固定**二次**漂移 delta2_k t^2
        # (delta2_1 = 0)。动机 (2026-10-25): 加线性 delta_k t 之后, 胆红素的
        # 边际残差按 t 分箱仍是 -0.11 / -0.21 / -0.78 / -1.62, 随时间是**加速**
        # 的 —— 这是二次型失配, 线性项吸收不了。共享 beta_20 把三个标志物的
        # 曲率锁成 b_k*beta_20 的比例, 而数据要的形状并不成这个比例。
        # 同样只在经验端使用; 生成端没有该项, 真值为 0。
        self.delta2_fe = bool(delta2_fe)
        if self.delta2_fe and K < 2:
            raise ValueError("delta2_fe 至少要 2 个标志物 (delta2_1 固定为 0)")
        # diag_v: 是否把 v 块约束成**边际**对角 (跨标志物 Cov(v_k,v_k')=0)。
        # 生成端 (simdgp) 的 v_ik 本来就是跨标志物独立的, 而估计端 L 除 L[0,0]
        # 外全自由, 于是跨标志物的 v 协方差成为"第二个容器", 可以在任意 t>0 上
        # 替代 b_k b_k' Var(theta(t)) —— 经验数据据此退化 (b_1 -> 0)。
        #
        # **2026-10-26 修正**: 旧实现只把 Cholesky 因子 L 的 v 块内非对角元置零,
        # 但 Sigma = L L' 仍给出 Sigma_{v_k,v_k'} = L_{k,0} L_{k',0}
        # = Cov(u0,v_k) Cov(u0,v_k') != 0 (实测 Corr = 0.109 / -0.069 / -0.017)。
        # 即它约束的是"给定 u0 与 omega 时的**条件**独立", 不是边际独立,
        # 与正文 §2.5 (ii) 的说法不符。现改为块因子参数化:
        #     F = 0; F[k,k] = sqrt(Var(v_k)); F[0,k] = a_k / ||(1,a)||;
        #            F[omega_j, m] 自由 (m 为 v、u0 或更早的 omega);
        #            F[omega_j, omega_j] = sqrt 因子对角元;
        #     Sigma = F F'.
        # 于是 Var(u0) = sum_j F[0,j]^2 = 1 自动成立, v 的各行只有对角元
        # (行正交) 故 Sigma_{v_k,v_k'} 严格为 0, 且 F F' 保证正定。
        # 自由元仍是 K + K + [K+j+1 逐行] = 24 (K=3), 与旧实现数目相同。
        self.diag_v = bool(diag_v)
        # cr_mean1: P4 伽马 frailty 的 s0(标签)取值方式。
        # W = exp(c), c = kappa*x - s0, x ~ Gamma(1/kappa, 1), 故
        # kappa*x ~ Gamma(1/kappa, kappa) —— 与 simdgp 生成端 (line 270) 同族。
        # 关键事实: (eta_r -> eta_r*m_r, s0 -> s0 - kappa_r*log m_r) 是**精确**的
        # 似然不变变换 (2026-10-25 在 PBC 解上固定 b 实测, 差 0.0)。即 s0 只是
        # 基线尺度 eta 的标签, 必须按约定钉死才谈得上识别。
        #   legacy (默认): s0 = -log(1-kappa)/kappa, 使 E[W] = 1 —— 标准约定,
        #                  与 simdgp 的 center_frailty=True 一致。
        #   mean1        : s0 = -(1+1/kappa)*log(1-kappa), 此时 E[W] = 1-kappa。
        #                  **不是**归一化, 只是换一条 s0(kappa) 曲线; 它把 BHHH
        #                  信息阵在该方向的最小特征值从 3.4e-4 抬到 1.5e-2
        #                  (秩 70 -> 71), 但似然面本身不变 —— eta 的 SE 仍是估计
        #                  值的 3.4 倍, 说明 frailty 方差在 PBC 上本来就弱识别。
        #                  保留此开关只为做该诊断, 正式结果用 legacy。
        self.cr_mean1 = bool(cr_mean1)
        # block_cov: 把 P1 的 (u_i0, v_i1..iK) 与 P2 的 (omega_i1..iK) 约束成
        # **分块对角** —— 即 Cov(u, omega) = 0, 与正文式 (traj)/(omega) 的分开
        # 写法一致, 也与生成端 (simdgp: omega 独立于 u0/v) 一致。
        # 默认 False 保持既有档位逐位不变; 打开后 L 的自由元减少 K*(K+1)/2 个
        # (K=3 时 12 个: (u0,omega) 3 个 + (v,omega) 9 个)。
        # 动机 (2026-10-25): 全联合协方差让 Cov(v_k,omega_k') 成为 alpha_sigma
        # 之外的第二条"波动→风险"通道, 在 P 已偏高时与 alpha_sigma 共线,
        # 是经验拟合信息阵近奇异的主要来源。
        if block_cov and not omega:
            raise ValueError("block_cov 只在 omega=True 时有意义")
        self.block_cov = bool(block_cov)
        # fix_kappa_CR: 把 P4 的 frailty 方差固定在给定值 (自然尺度, 需在 (0,0.999))。
        # 坐标仍留在参数向量里 (布局不变), 但 unpack 忽略它 -> 该维恒零梯度。
        # 依据 (2026-10-25): PBC 上 kappa_CR 的剖面似然在 [0.2, 0.95] 上全距只有
        # 0.86 个对数似然单位 —— 完全不可识别, 必须预设并做敏感性分析。
        if fix_kappa_CR is not None and not (0.0 < float(fix_kappa_CR) < 0.999):
            raise ValueError(f"fix_kappa_CR 需在 (0, 0.999), 收到 {fix_kappa_CR}")
        self.fix_kappa_CR = (None if fix_kappa_CR is None
                             else float(fix_kappa_CR))
        # fix_alpha_sigT: 把移植侧波动关联钉在给定值 (2026-11-05)。
        # 依据: 正式方案 S3/S4 只有约 23 例移植, 联合似然在 alpha_sigT 上
        # **单调** (配合 gamma_T 下行、kappa_T 上行可把少数移植事件拟合到任意好),
        # 试跑中 S3/S4 的触边率约 40%, 任何有限盒只把触边点挪个位置。故四个
        # 主场景的生成端与估计端统一取 0, 该约束在正文声明; 真值非零的设定留作
        # 敏感性场景。
        # 与 fix_kappa_CR 同一实现: 坐标留在参数向量里, unpack 忽略 -> 恒零梯度,
        # 使 M3k / M3c 的布局与参数个数逐位不变。
        self.fix_alpha_sigT = (None if fix_alpha_sigT is None
                               else float(fix_alpha_sigT))
        # fix_alpha_sigD: 把**死亡侧**的标志物波动关联全部钉在给定值
        # (2026-11-07, 应用研究的"基准模型"对照: alpha_sigma = 0)。
        # 与 fix_alpha_sigT 同一实现: 坐标留在参数向量里, unpack 忽略 ->
        # 恒零梯度, 使任何档位的布局与参数个数逐位不变。取 float 时 K 个
        # 分量都赋该值; 取 None 时照常估计。
        self.fix_alpha_sigD = (None if fix_alpha_sigD is None
                               else float(fix_alpha_sigD))
        self.omega, self.ip, self.alpha_O, self.io = omega, ip, alpha_O, io
        self.K, self.nz, self.nx = K, nz, nx
        # w_rows: 尺度模型 tau1 的哪些行与 z 的列配对。tau1 的行恒为
        # (治疗组, 年龄, t) 的固定行序; 默认 (0,1) = z 的前两列 (治疗组, 年龄)。
        # z 去掉治疗组列后取 (1,) —— 只留年龄行, 与 z 的单列配对。
        self.w_rows = tuple(int(i) for i in w_rows)
        # io_ks: **哪些标志物带记录子模型**。默认全部 K 个 (模拟研究用)。
        # PBC 应用中胆红素/凝血酶原时间零缺失 -> R_ijk == 1 恒成立, pi 完全
        # 不可识别, 故只让血小板 (k=2) 携带: Spec(..., io=True, io_ks=[2])。
        # 注意不能只把 pi 置零了事 —— b^O 也在线性预报子里, pi=0 时
        # logit P(R=1) = b^O != 0, P(R=1) 仍不等于 1。必须把零缺失标志物
        # **整列移出 P3-2b 的似然与导数** (R==1 时该列贡献恒为 0, 移出不改
        # 似然值, 只去掉不可识别的参数)。
        if io_ks is None:
            io_ks = tuple(range(K))
        else:
            if not io:
                raise ValueError("给了 io_ks 但 io=False")
            io_ks = tuple(int(k) for k in io_ks)
            if not io_ks or min(io_ks) < 0 or max(io_ks) >= K:
                raise ValueError(f"io_ks 越界: {io_ks} (K={K})")
            if len(set(io_ks)) != len(io_ks):
                raise ValueError(f"io_ks 有重复: {io_ks}")
        self.io_ks = io_ks
        self.n_io = len(io_ks)
        # Laplace 块: u0, v_1..v_K, [omega_1..K], [b^O]
        # v_ik 是标志物特异的水平-斜率扰动, 只进 P1 测量方程; 无 u_i1。
        # b^O 在 2a 与 2b 之间共享 (式 6 与式 7), 故任一启用就要建这一维。
        self.Q0 = (K + 1) + (K if omega else 0)
        self.has_bO = bool(ip or io)
        self.Q = self.Q0 + (1 if self.has_bO else 0)
        self.i_u0 = 0
        self.i_v = list(range(1, K + 1))
        self.i_om = list(range(K + 1, K + 1 + K)) if omega else []
        self.i_bO = self.Q0 if self.has_bO else None
        # 先定 L_idx, _layout 里 L 的自由元个数直接由它给出 (diag_v / block_cov
        # 都只删项、不加项, 故计数不必再各自重算)。
        self._L_idx()
        self._layout()

    def _layout(self):
        K = self.K
        # 顺序**逐字对齐 m2lik._SPEC**, 使 omega=True 时的前 57 维可与 m2lik
        # 的向量互换 —— 这是通用化的验收条件 (逐位回归测试)。
        # **例外 (2026-10-24)**: tau1 只放行 1 行 = 年龄; 第 0 行(治疗组)固定为 0,
        # 不进参数向量。理由: 治疗(D-青霉胺)对生存的效应已被 Mayo 试验否定,
        # 且不存在"治疗影响个体内波动"的先验假设; 把它留在方差模型里只多 3 个
        # 冗余参数 (K=3), 在 P 已偏高、H 近奇异的现状下是纯负担。
        # 治疗组仍保留在 P1 (b01) 与 P4 (gamma) 中, 对均值与风险作调整。
        # 生成端 simdgp 的 tau1 仍为 (D_SCALE, K), 第 0 行真值恒 0 ——
        # 删掉的系数本来就是 0, 故生成的 S1--S4 数据逐位不变。
        spec = [('b00', 1), ('b01', self.nx), ('b10', 1), ('b11', self.nx),
                ('b20', 1), ('a', K - 1), ('b', K),
                ('tau0', K), ('tau1', (D_SCALE - 1) * K),
                # L 的自由项数直接取 _L_idx 的长度 (已扣掉 L[0,0] 与 diag_v /
                # block_cov 删掉的项)。K=3, omega=True: 全联合 27; diag_v 24;
                # block_cov 15; 两者同时 12。
                ('L', len(self.L_idx))]
        spec += [('alpha_theta', 2)]
        if self.omega:
            # 死亡侧标志物特异 (K 个); 移植侧施加共同约束 (1 个标量)。
            spec += [('alpha_sigD', K), ('alpha_sigT', 1)]
        spec += [('gamma', 2 * self.nz), ('kappa', 2), ('eta', 2), ('kappa_CR', 1)]
        if self.ip:
            # 2a (式 6) 的基线取参数形式、与生成端同族 (见文件头):
            #   lambda_S(u; g*) = a_S exp{-0.5((u-g*)/sigma_S)^2}
            #   lambda_U(u)     = a_U exp{-b_U u}
            # gamma_O 一组, 两分量共用 (生成端 gamS/gamU 分开, S1 均为 0)。
            # 旧版这里的 ('kappa_O_base', 0) 零长占位已删 —— 合并 gamma 后
            # 基线里没有 kappa。
            spec += [('gamma_O', self.nz), ('log_a_S', 1), ('log_sigma_S', 1),
                     ('log_a_U', 1), ('b_U', 1), ('log_sigma_O', 1)]
        elif self.has_bO:
            spec += [('log_sigma_O', 1)]                     # 仅 2b: b^O 无 2a 可依
        if self.alpha_O:
            spec += [('alpha_O', 1)]
        if self.io:
            # 只对 io_ks 里的标志物估 pi; 其余记录概率恒为 1, 不进似然。
            # 记录模型: logit P(R=1) = pi0_k + pi1_k theta + b^O (无 (tau-t) 项)。
            spec += [('pi0', self.n_io), ('pi1', self.n_io)]
        if self.delta_fe:
            # 放在**最后**, 使 delta_fe=False 的既有档位参数布局逐位不变
            # (与 m2lik 的 57 维回归对拍仍然成立)。参照标志物固定 0。
            spec += [('delta', len(self.delta_ks))]
        if self.delta2_fe:
            spec += [('delta2', K - 1)]
        sl, n = {}, 0
        for nm, sz in spec:
            sl[nm] = slice(n, n + sz)
            n += sz
        self.slices, self.pdim = sl, n

    def _L_idx(self):
        """L 块的自由元清单。(i, j) 用**自然坐标**标注语义, 两种参数化共用。

        diag_v=False (默认, 模拟研究): (i,j) 就是 L 的位置, L 下三角,
            L[0,0]=1 作尺度锚, 对角元在对数尺度上参数化。
        diag_v=True (PBC 经验分析): 换成块因子 F (Sigma = F F'), (i,j) 的含义为
              (k, k)        k∈v        -> sqrt(Var(v_k)), 对数尺度参数化
              (i_u0, k)     k∈v        -> u0 行的自由元 a_k (归一化之前)
              (om_j, m)     m 为 v、u0 或更早的 omega -> F[om_j, m]
              (om_j, om_j)             -> F 的 omega 对角元, 对数尺度
        block_cov=True: 去掉 omega 与其他块之间的全部交叉元。两种参数化下
            (diag_v=False 删 L 的交叉元, diag_v=True 删 F 的交叉列) 都**精确**
            给出 Cov((u0,v), omega) = 0。
        """
        Q0 = self.Q0
        vs = set(self.i_v)
        om = set(self.i_om)
        if not self.diag_v:
            idx = [(i, j) for i in range(Q0) for j in range(i + 1)
                   if not (i == 0 and j == 0)]
        else:
            idx = [(k, k) for k in self.i_v]               # v 的方差
            idx += [(self.i_u0, k) for k in self.i_v]      # u0 行的 a_k
            prev = []
            for j in self.i_om:
                for m in list(self.i_v) + [self.i_u0] + prev:
                    idx.append((j, m))
                idx.append((j, j))
                prev.append(j)
        if self.block_cov:
            idx = [(i, j) for i, j in idx if (i in om) == (j in om)]
        self.L_idx = idx

    def __repr__(self):
        f = lambda b: '✓' if b else '✗'
        return (f"Spec(omega={f(self.omega)} ip={f(self.ip)} "
                f"alpha_O={f(self.alpha_O)} io={f(self.io)}) "
                f"Q0={self.Q0} Q={self.Q} P_DIM={self.pdim}")


# 新阶梯只有两档用本模块的 θ 结构:
#   M1 = 纵向 + 尺度 + 竞争风险 (无观测过程)
#   M3 = full model (纵向 + 尺度 + 访视强度 + 记录模型 + 竞争风险)
# M2 是 Palma 2026 的标志物特异 MELSM, 无共享 θ, 由独立的 m2lik_palma.py 实现。
M1 = Spec(omega=True)
M3 = Spec(omega=True, ip=True, alpha_O=True, io=True)


# ================================================================ 打包 / 解包
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def lay(sp):
    """返回 (slices, pdim) —— 供外部按名取参数用。"""
    return sp.slices, sp.pdim


def unpack(v, sp):
    """无约束向量 -> 参数字典 (含导出的 Sigma / Sigma^{-1})."""
    v = np.asarray(v, dtype=float)
    S = sp.slices
    g = lambda nm: v[S[nm]]
    p = {}
    p['b00'], p['b01'] = g('b00')[0], g('b01')
    p['b10'], p['b11'] = g('b10')[0], g('b11')
    p['b20'] = g('b20')[0]
    # a_1 = 0 (参照标志物). b_1 > 0 符号约定 -> exp 变换.
    p['a'] = np.concatenate([[0.0], g('a')])
    bb = np.array(g('b'), dtype=float)
    bb[0] = np.exp(bb[0])
    p['b'] = bb
    p['tau0'] = g('tau0')
    # tau1 第 0 行(治疗组)固定为 0, 不估 (理由见 _layout)。仍返回完整的
    # (D_SCALE, K) 矩阵, 使 terms_vec 的 `p['tau1'][:2]` 与下游脚本的
    # `p['tau1'][2]` 口径逐字不变。
    p['tau1'] = np.vstack([np.zeros((1, sp.K)),
                           g('tau1').reshape(D_SCALE - 1, sp.K)])
    p['alpha_theta'] = g('alpha_theta')
    p['gamma'] = g('gamma').reshape(2, sp.nz)
    p['kappa'] = np.exp(g('kappa'))
    p['eta'] = np.exp(g('eta'))
    p['kappa_CR'] = (0.999 * _sigmoid(g('kappa_CR')[0])
                     if sp.fix_kappa_CR is None else sp.fix_kappa_CR)  # 需 < 1 取 s0
    if sp.cr_mean1:
        # E[W]=1 归一化: E[e^{kappa x}] = (1-kappa)^{-(1+1/kappa)}
        p['s0'] = -(1.0 + 1.0 / p['kappa_CR']) * np.log1p(-p['kappa_CR'])
    else:
        p['s0'] = -np.log1p(-p['kappa_CR']) / p['kappa_CR']

    if sp.omega:
        # 内部仍组装成 2xK, 便于 P4 逐 r 取行; 移植行由标量 alpha_sigT 复制。
        p['alpha_sigD'] = (g('alpha_sigD') if sp.fix_alpha_sigD is None
                           else np.full(sp.K, sp.fix_alpha_sigD))
        p['alpha_sigT'] = (g('alpha_sigT')[0] if sp.fix_alpha_sigT is None
                           else sp.fix_alpha_sigT)
        p['alpha_sigma'] = np.vstack([p['alpha_sigD'],
                                      np.full(sp.K, p['alpha_sigT'])])
    # Sigma: (u0, v_1..v_K[, omega_1..K]) 块。
    #   diag_v=False: Sigma = L L', L 下三角, L[0,0]=1 是尺度锚 (Var(u0)=1);
    #   diag_v=True : Sigma = F F', F 为块因子 (见 Spec._L_idx 的注释),
    #                 尺度锚由 u0 行归一化自动满足, v 的行正交使 v 块严格对角。
    gL = g('L')
    if sp.diag_v:
        Q0 = sp.Q0
        F = np.zeros((Q0, Q0))
        a_ = []
        for t, (i, j) in enumerate(sp.L_idx):
            if i == j:
                F[i, i] = np.exp(gL[t])                     # sqrt(方差), 对角
            elif i == sp.i_u0:
                a_.append((j, gL[t]))                       # u0 行的自由元
            else:
                F[i, j] = gL[t]
        # u0 行归一化: F[0, 0] = 1/||(1, a)||, F[0, k] = a_k/||(1, a)||
        a_ = np.array([val for _, val in a_])
        nrm = np.sqrt(1.0 + float(a_ @ a_))
        F[sp.i_u0, sp.i_u0] = 1.0 / nrm
        for t, (i, j) in enumerate(sp.L_idx):
            if i == sp.i_u0 and i != j:
                F[sp.i_u0, j] = gL[t] / nrm
        p['L'] = F
        p['Sigma'] = F @ F.T
    else:
        L = np.zeros((sp.Q0, sp.Q0))
        L[0, 0] = 1.0                                        # Var(u_i0) = 1
        for t, (i, j) in enumerate(sp.L_idx):
            L[i, j] = np.exp(gL[t]) if i == j else gL[t]
        p['L'] = L
        p['Sigma'] = L @ L.T
    p['Sigma_inv'] = np.linalg.inv(p['Sigma'])

    if sp.has_bO:
        p['sigma_O'] = np.exp(g('log_sigma_O')[0])
    if sp.ip:
        p['gamma_O'] = g('gamma_O')
        # 基线三参数 exp 变换保证正 (erf 闭式与强度合法性都要求 > 0);
        # b_U 不设约束: 强度可随间隔升。
        p['a_S'] = np.exp(g('log_a_S')[0])
        p['sigma_S'] = np.exp(g('log_sigma_S')[0])
        p['a_U'] = np.exp(g('log_a_U')[0])
        p['b_U'] = g('b_U')[0]
        p['alpha_O'] = g('alpha_O')[0] if sp.alpha_O else 0.0
    if sp.io:
        p['pi0'], p['pi1'] = g('pi0'), g('pi1')
    if sp.delta_fe:
        # 参照标志物 (k=0) 与 delta_ks 之外的标志物漂移都固定为 0。
        p['delta'] = np.zeros(sp.K)
        p['delta'][list(sp.delta_ks)] = g('delta')
    if sp.delta2_fe:
        p['delta2'] = np.concatenate([[0.0], g('delta2')])
    return p


def _diagv_lblock(sp, Sg):
    """diag_v=True 时把 Sigma 反解成 L 块的自由元 (unpack 的逆映射).

    对应关系 (见 Spec._L_idx 的注释): F[0,k] = a_k/||(1,a)||,
    F[k,k] = sqrt(Var(v_k)), F[om_j, m] 为 (omega_j, m) 的因子元。
    给定 Sigma 后逐项解出:
      Cov(u0, v_k)   = F[0,k] F[k,k]                     -> F[0,k]
      Cov(om_j, v_m) = F[om_j,m] F[m,m]                  -> F[om_j,m]
      Cov(om_j, om_l)= sum_{q<=l} F[om_j,q] F[om_l,q]    -> 前代
    u0 行最终以 a_k = F[0,k]/F[0,0] 输出; 对角元取 log。
    """
    Q0, i0 = sp.Q0, sp.i_u0
    vs, om = list(sp.i_v), list(sp.i_om)
    TINY = 1e-12
    F = np.zeros((Q0, Q0))
    for k in vs:
        F[k, k] = np.sqrt(max(Sg[k, k], TINY))
    # u0 行: Var(u0) = sum_k F[0,k]^2 + F[0,0]^2 = 1
    f0 = np.array([Sg[i0, k] / F[k, k] for k in vs])
    s = float(f0 @ f0)
    if s >= 1.0:            # 输入不可行 (相关阵非正定): 缩到边界内侧
        f0 *= np.sqrt(0.999 / s)
        s = 0.999
    for t, k in enumerate(vs):
        F[i0, k] = f0[t]
    F[i0, i0] = np.sqrt(1.0 - s)
    # omega 行: 列次序 = v, u0, 更早的 omega
    order = vs + [i0]
    for j in om:
        for mm, m in enumerate(order):
            num = Sg[j, m] - float(F[j, order[:mm]] @ F[m, order[:mm]])
            F[j, m] = num / F[m, m]
        resid = Sg[j, j] - float(F[j, order] @ F[j, order])
        F[j, j] = np.sqrt(max(resid, TINY))
        order.append(j)
    out = np.empty(len(sp.L_idx))
    for t, (i, j) in enumerate(sp.L_idx):
        if i == j:
            out[t] = np.log(F[i, i])
        elif i == i0:
            out[t] = F[i0, j] / F[i0, i0]      # a_k
        else:
            out[t] = F[i, j]
    return out


def pack(p, sp):
    """参数字典 -> 无约束向量 (unpack 的逆)."""
    v = np.zeros(sp.pdim)
    S = sp.slices
    v[S['b00']], v[S['b01']] = p['b00'], p['b01']
    v[S['b10']], v[S['b11']] = p['b10'], p['b11']
    v[S['b20']] = p['b20']
    v[S['a']] = np.asarray(p['a'])[1:]
    bb = np.array(p['b'], dtype=float)
    bb[0] = np.log(bb[0])
    v[S['b']] = bb
    v[S['tau0']] = p['tau0']
    # tau1 的第 0 行(治疗组)固定为 0, 不进参数向量 (见 _layout)。
    # 同时接受 (D_SCALE, K) 的完整矩阵与 (D_SCALE-1, K) 的已裁剪矩阵。
    t1 = np.asarray(p['tau1'], dtype=float)
    if t1.shape[0] == D_SCALE:
        if np.any(t1[0] != 0.0):
            raise ValueError('tau1 第 0 行(治疗组)已固定为 0, 但传入非零值; '
                             '治疗不再进入残差尺度模型')
        t1 = t1[1:]
    v[S['tau1']] = t1.ravel()
    v[S['alpha_theta']] = p['alpha_theta']
    v[S['gamma']] = np.asarray(p['gamma']).ravel()
    v[S['kappa']] = np.log(p['kappa'])
    v[S['eta']] = np.log(p['eta'])
    kc = p['kappa_CR'] / 0.999
    v[S['kappa_CR']] = np.log(kc / (1.0 - kc))
    if sp.omega:
        a_sig = np.asarray(p['alpha_sigma'])
        v[S['alpha_sigD']] = a_sig[0]
        v[S['alpha_sigT']] = a_sig[1, 0]
    if sp.diag_v:
        Sg = p['Sigma'] if 'Sigma' in p else np.asarray(p['L']) @ np.asarray(p['L']).T
        v[S['L']] = _diagv_lblock(sp, Sg)
    else:
        L = np.asarray(p['L'])
        for t, (i, j) in enumerate(sp.L_idx):
            v[S['L']][t] = np.log(L[i, j]) if i == j else L[i, j]
    if sp.has_bO:
        v[S['log_sigma_O']] = np.log(p['sigma_O'])
    if sp.ip:
        v[S['gamma_O']] = p['gamma_O']
        v[S['log_a_S']] = np.log(p['a_S'])
        v[S['log_sigma_S']] = np.log(p['sigma_S'])
        v[S['log_a_U']] = np.log(p['a_U'])
        v[S['b_U']] = p['b_U']
        if sp.alpha_O:
            v[S['alpha_O']] = p['alpha_O']
    if sp.io:
        v[S['pi0']], v[S['pi1']] = p['pi0'], p['pi1']
    if sp.delta_fe:
        # 生成端没有 delta, 缺省视为 0 (真值), 故 params_from_truth 不必传。
        d = np.asarray(p.get('delta', np.zeros(sp.K)), dtype=float)
        v[S['delta']] = d[list(sp.delta_ks)]
    if sp.delta2_fe:
        d2 = np.asarray(p.get('delta2', np.zeros(sp.K)), dtype=float)
        if d2.shape[0] == sp.K:
            d2 = d2[1:]
        v[S['delta2']] = d2
    return v


def _sigma_truth(cfg):
    """生成端 (u0, v_1..v_K, omega_1..K) 的真实协方差矩阵。

    顺序必须与 Spec.i_v / Spec.i_om 一致: 0 = u0, 1..K = v, K+1..2K = omega。
    """
    K = int(cfg['K'])
    sd_v = np.asarray(cfg['sd_v'], dtype=float)
    rho_v = float(cfg['rho_v'])
    lam = np.asarray(cfg['lam'], dtype=float)
    delta = np.asarray(cfg['delta'], dtype=float)
    Sg = np.zeros((2 * K + 1, 2 * K + 1))
    Sg[0, 0] = 1.0
    Sg[np.arange(1, K + 1), np.arange(1, K + 1)] = sd_v ** 2
    Sg[0, 1:K + 1] = Sg[1:K + 1, 0] = rho_v * sd_v
    # omega = lam*zeta + eta, zeta 方差 1, eta 方差 delta^2, 两者独立;
    # 2026-10-18 起 lam=0 (取消跨标志物共享因子), 故 omega 块 = diag(delta^2)。
    Sg[K + 1:, K + 1:] = np.outer(lam, lam) + np.diag(delta ** 2)
    # u0/v 与 omega 的交叉块: 2026-10-31 起可非零 (cfg['rho_uw'])。
    # 原设全零使 theta 与 omega 独立 —— 那样由 theta 驱动的访视不携带 omega
    # 的信息, 观测过程对 alpha_sigma 在数学上无害, S2-S4 的 M1/M3 差异恒为零。
    # PBC 实测 corr = 0.61/0.68/0.26 (Lambda = 240.4, p = 1.4e-44), 故
    # 场景 S1C-S4C 取 rho_uw = (0.60, 0.60, 0.30)。
    rho_uw = np.asarray(cfg.get('rho_uw', np.zeros(K)), dtype=float)
    Sg[0, K + 1:] = Sg[K + 1:, 0] = rho_uw * delta
    return Sg


def params_from_truth(cfg, sp):
    """由生成端 cfg 构造估计端的真值参数向量。

    生成端与估计端不逐字相同的地方 (有意的):
      - Sigma: 生成端 omega 的协方差由 cfg['lam']/cfg['delta'] 给出 (2026-10-18
        起 lam=0, 即 diag(delta^2)), 估计端是自由 Q0xQ0。这里取**生成端的
        真实协方差**做初值/对照, 不是让模型去猜真结构。
      - b^O: 生成端与估计端都取 N(0, kappa_O), 二阶矩对齐。
    """
    K = sp.K
    p = dict(
        b00=cfg['b00'], b01=np.asarray(cfg['b01']), b10=cfg['b10'],
        b11=np.asarray(cfg['b11']), b20=cfg['b20'],
        a=np.asarray(cfg['a']), b=np.asarray(cfg['b']),
        tau0=np.asarray(cfg['tau0']), tau1=np.asarray(cfg['tau1']),
        alpha_theta=np.array([cfg['alpha_thetaD'], cfg['alpha_thetaT']]),
        gamma=np.vstack([cfg['gamD'], cfg['gamT']]),
        kappa=np.array([cfg['kappa_D'], cfg['kappa_T']]),
        eta=np.array([cfg['eta_D'], cfg['eta_T']]),
        kappa_CR=float(cfg['kappa_CR']),
    )
    if sp.omega:
        p['alpha_sigma'] = np.vstack([
            np.asarray(cfg['alpha_sigD']),
            np.full(K, float(cfg['alpha_sigT']))])
    if sp.has_bO:
        p['sigma_O'] = np.sqrt(float(cfg['kappa_O']))
    if sp.ip:
        # gamma_O 一组两分量共用: 生成端 gamS/gamU 分开, 这里取 gamS。
        # S1 两者均为 0, 故合并不引入实际误设; 若某场景使二者不同, 须在正文
        # 声明估计端施加了 gamma_S = gamma_U 的约束。
        p['gamma_O'] = np.asarray(cfg['gamS'], dtype=float)
        p['a_S'] = float(cfg['a_S'])
        p['sigma_S'] = float(cfg['sd_S'])
        # a_U 必须取**折回后**的有效常数: 生成端 b^O 为不平移正态, 故 lamU 上
        # 乘了 BO_RATE_CORR = exp(-kappa_O/2) (simdgp.py)。漏这一项会让
        # a_U 的真值整体偏 e^{+kappa_O/2} = 1.284。
        if str(cfg.get('bo_family', 'normal')).lower() == 'normal':
            _corr = float(np.exp(-0.5 * float(cfg['kappa_O'])))
        else:
            _corr = 1.0
        p['a_U'] = float(cfg['a_U']) * _corr
        p['b_U'] = float(cfg['b_U'])
        p['alpha_O'] = float(cfg['alpha_O']) if sp.alpha_O else 0.0
    if sp.io:
        ks = list(sp.io_ks)
        p['pi0'] = np.asarray(cfg['pi0'])[ks]
        p['pi1'] = np.asarray(cfg['pi1'])[ks]
    Sg = _sigma_truth(cfg)
    if not sp.omega:
        Sg = Sg[:K + 1, :K + 1]
    p['L'] = np.linalg.cholesky(Sg)
    return pack(p, sp)


# ================================================================ 数据预处理
def _gap_table(rec):
    """构造访视过程的 gap 表 (2a 的似然用)。

    个体 i 的访视序列 t_i1 < ... < t_i,n_i, 其中 t_i1 = 0 是**基线访视**,
    不是随机到达的。段 j 起于 t_ij、长为 g_ij = t_i,j+1 - t_ij, 由访视终止;
    末段起于 t_i,n_i、长为 tau_i - t_i,n_i, 是**删失段**, 只贡献生存因子。

    每段还要它的 g* (该段起点到下一个待服务方案点的日历间隔)。rec/D 都没存
    sidx, 但给定 visits 与 schedule 它是**确定性**的, 故按生成端规则重放
    (simdgp.py:354,392-395): 基线访视消耗 sched[0], 初值 sidx = 1; 此后每次
    访视消耗掉它所服务的方案点, k = sidx + 1; while k < nS and sched[k] <= t: k++。

    注意 simdgp 是 `k = sidx + 1` 起跳(即认为该次访视服务了 sched[sidx]),
    即使访视早于 sched[sidx] 也照此消耗 —— 重放必须逐字对齐, 否则 g* 会错位。
    """
    from simdgp import protocol_gap, SCHEDULE as _SCHEDULE
    sched = np.asarray(rec['true'].get('schedule', _SCHEDULE), dtype=float)
    nS = sched.size
    N = len(rec['tau'])
    tau = np.asarray(rec['tau'], dtype=float)
    gap, gid, tprev, gsv, ev = [], [], [], [], []
    for i in range(N):
        tv = np.asarray(rec['visits'][i], dtype=float)
        n_i = tv.size
        sidx = 1                                   # 基线访视已消耗 sched[0]
        for j in range(n_i):
            gstar = float(protocol_gap(tv[j], sidx, sched))
            if j + 1 < n_i:
                g, e_ = float(tv[j + 1] - tv[j]), 1.0
            else:
                g, e_ = float(tau[i] - tv[j]), 0.0
                if g <= 0.0:
                    continue                       # 末次访视在 tau 之后: 无删失段
            gap.append(g); gid.append(i); tprev.append(float(tv[j]))
            gsv.append(gstar); ev.append(e_)
            if j + 1 < n_i:
                k = sidx + 1
                while k < nS and sched[k] <= tv[j + 1]:
                    k += 1
                sidx = k
    return dict(gap=np.asarray(gap, dtype=float),
                gap_gid=np.asarray(gid, dtype=int),
                gap_tprev=np.asarray(tprev, dtype=float),
                gap_gsv=np.asarray(gsv, dtype=float),
                gap_ev=np.asarray(ev, dtype=float))


def prep_flat(rec):
    """沿用 m2lik 的扁平化; 额外存行级 tau (供 2b) 与 gap 表 (供 2a)。"""
    D = _prep_flat_m2(rec)
    D['taus'] = D['tau'][D['rid']]                           # 行级 tau, 供 (tau - t)
    D.update(_gap_table(rec))
    return D


# ================================================================ 2a 访视强度
_GL16X, _GL16W = np.polynomial.legendre.leggauss(16)

# P4 里 exp(lin) 的指数上限。见 terms_vec 的 2026-11-02 数值加固注: 合法区域
# (lin 为个位数) 逐位不变, 只拦住坏内层模式下的溢出。100 对应强度 e^100, 任何
# 有意义的参数点上都不会触及。
_LOG_CAP = 100.0


def _exp_decay_int(a_U, b_U, g):
    """a_U * int_0^g exp(-b_U u) du, 在 b_U -> 0 处取极限, 数值稳定。

    (1 - e^{-b_U g})/b_U 在 b_U -> 0 时是 0/0; 用 -expm1(-b_U g)/b_U 保精度,
    并在 |b_U| 极小时直接退化为 a_U * g。
    """
    if abs(b_U) < 1e-8:
        return a_U * g
    return a_U * (-np.expm1(-b_U * g)) / b_U


def _visits_loglik(D, p, sp, A_, B_, C_, b):
    """式 (6) 的访视强度 gap-time 似然: 逐段算, 再按个体求和。

    段 j (起点 t_j, 长 g_j, 方案间隔 g*_j, 终止标志 ev_j):
        完整段 (ev=1)  log lambda^V(g_j) - int_0^{g_j} lambda^V du
        删失段 (ev=0)                    - int_0^{g_j} lambda^V du
    其中
        lambda^V(u) = e^{gamma_O'z} [ lambda_S(u; g*)
                       + lambda_U(u) exp{alpha_O theta_i(t_j+u) + b^O} ]
        lambda_S(u; g*) = a_S exp{-0.5 ((u-g*)/sigma_S)^2}
        lambda_U(u)     = a_U exp{-b_U u}

    方案分量的累积风险**闭式**:
        int_0^g lambda_S = a_S sigma_S sqrt(pi/2) [ erf((g-g*)/(sigma_S sqrt2))
                                                    + erf(g*/(sigma_S sqrt2)) ]
    (g* 已用尽时 protocol_gap 返回 -1e9, 该式自动给出 0, 无需特判。)
    非计划分量在 alpha_O == 0 时也是闭式; 否则对 u 作 16 点 Gauss-Legendre,
    因为 theta_i(t_j+u) 沿间隔变化。

    theta 只含 u0 (无 u_i1): theta = A + B t + C t^2, A 含 u0, B/C 为固定效应。
    v_ik 不进 theta, omega 也不进访视强度, 故本块只填 (u0, b^O) 两个坐标。

    返回 (ll (N,), grad (N,Q), hess (N,Q,Q))。
    """
    N, Q = D['N'], sp.Q
    i0, i_bO = sp.i_u0, sp.i_bO
    gap, gid = D['gap'], D['gap_gid']
    if gap.size == 0:                                        # 理论不可达, 防御性
        return np.zeros(N), np.zeros((N, Q)), np.zeros((N, Q, Q))
    tprev, gsv, ev = D['gap_tprev'], D['gap_gsv'], D['gap_ev']
    a_S, s_S = p['a_S'], p['sigma_S']
    a_U, b_U, a_O = p['a_U'], p['b_U'], p['alpha_O']
    eg = np.exp(D['z'][gid] @ p['gamma_O'])                  # (n_gaps,) e^{gamma_O'z}
    eb = np.exp(b[gid, i_bO])                                # (n_gaps,) e^{b^O}

    # ---- 方案分量: 密度项与累积风险都闭式
    r2 = s_S * np.sqrt(2.0)
    lam_S_raw = a_S * np.exp(-0.5 * ((gap - gsv) / s_S) ** 2)
    IS_raw = (a_S * s_S * np.sqrt(np.pi / 2.0)
              * (erf((gap - gsv) / r2) + erf(gsv / r2)))
    lam_S = eg * lam_S_raw
    IS = eg * IS_raw

    # ---- 非计划分量
    tq_g = tprev + gap
    th_g = A_[gid] + B_[gid] * tq_g + C_ * tq_g ** 2         # theta_i(t_j + g_j)
    if a_O == 0.0:
        lam_U0 = a_U * np.exp(-b_U * gap)
        IU0 = _exp_decay_int(a_U, b_U, gap)
        dIU0_du0 = np.zeros_like(gap)
        d2IU0_du0 = np.zeros_like(gap)
    else:
        U = tprev[:, None] + 0.5 * gap[:, None] * (_GL16X[None, :] + 1.0)
        thq = A_[gid][:, None] + B_[gid][:, None] * U + C_ * U ** 2
        # lambda_U 的衰减项用**段内相对时间** s = U - tprev, 与密度项
        # a_U exp(-b_U * gap) 必须同口径。用绝对时间 U 是错的: 它会让积分
        # 在靠后的段上被 e^{-b_U tprev} 压掉, 于是 a_U 可以任意放大,
        # 似然被系统性抬高 (b_U = 0 真值处看不出来, 因为两者都等于 1)。
        Srel = U - tprev[:, None]
        wgt = (0.5 * gap[:, None] * _GL16W[None, :] * a_U
               * np.exp(-b_U * Srel) * np.exp(a_O * thq))     # (n_gaps, 16)
        IU0 = wgt.sum(axis=1)
        # d theta / d u0 = 1, 故 dIU/d u0 = a_O * IU
        dIU0_du0 = (wgt * a_O).sum(axis=1)
        d2IU0_du0 = (wgt * a_O ** 2).sum(axis=1)
        lam_U0 = a_U * np.exp(-b_U * gap) * np.exp(a_O * th_g)
    lam_U = eg * eb * lam_U0
    IU = eg * eb * IU0

    # ---- 逐段组装
    f = np.maximum(lam_S + lam_U, 1e-300)
    evm = (ev > 0.5)
    logf = np.where(evm, np.log(f), 0.0)
    # 一阶: d/dbO = lam_U/f (密度) - IU (生存); d/du0 = a_O x 同形
    g_bO = np.where(evm, lam_U / f, 0.0) - IU
    g_u0 = np.where(evm, a_O * lam_U / f, 0.0) - a_O * IU
    # 二阶: 密度部分 = a_O^{i+j} lam_U lam_S / f^2 (theta 线性 -> 无额外项)
    w = np.where(evm, lam_U * lam_S / f ** 2, 0.0)
    h_bb = np.bincount(gid, weights=w, minlength=N) - np.bincount(gid, weights=IU, minlength=N)
    h_0b = (np.bincount(gid, weights=a_O * w, minlength=N)
            - a_O * np.bincount(gid, weights=IU, minlength=N))
    h_00 = (np.bincount(gid, weights=a_O ** 2 * w, minlength=N)
            - a_O ** 2 * np.bincount(gid, weights=IU, minlength=N))

    # 生存因子 -int_0^g lambda^V 对**所有**段都要减 (删失段只有它)。
    ll = (np.bincount(gid, weights=logf, minlength=N)
          - np.bincount(gid, weights=IS + IU, minlength=N))
    grad = np.zeros((N, Q))
    grad[:, i0] = np.bincount(gid, weights=g_u0, minlength=N)
    grad[:, i_bO] = np.bincount(gid, weights=g_bO, minlength=N)
    hess = np.zeros((N, Q, Q))
    hess[:, i0, i0] = h_00
    hess[:, i0, i_bO] = hess[:, i_bO, i0] = h_0b
    hess[:, i_bO, i_bO] = h_bb
    return ll, grad, hess


# ================================================================ 核心似然
def terms_vec(D, b, p, sp, skip_p1=False):
    """向量化: b (N,Q) -> loglik (N,), grad (N,Q), hess (N,Q,Q)。

    P1 与 P4 的条件独立性在给定 b 下成立, 故直接相加。2b 只经 theta 与 b^O
    与 P1 耦合 —— 它在给定 b 下也是条件独立的, 同样相加。2a (访视强度) 同理:
    给定 b 与观测到的终点 tau, 访视时点与 P1/P4 条件独立, 故一并相加。

    skip_p1=True 时**不计 P1** (ll/grad/hess 里 P1 部分全为 0), 供
    jmlik_mv 把 v 精确积掉后自己填 P1。默认 False, 行为逐位不变。
    """
    N, K, Q = D['N'], sp.K, sp.Q
    i_bO = sp.i_bO
    u0 = b[:, sp.i_u0]
    v = b[:, sp.i_v]                                         # (N, K)
    om = b[:, sp.i_om] if sp.omega else None
    bO = b[:, i_bO] if i_bO is not None else None

    # theta 只含 u0; 斜率与曲率均为固定效应 (无 u_i1、无 beta_21)。
    A_ = p['b00'] + D['x'] @ p['b01'] + u0
    B_ = p['b10'] + D['x'] @ p['b11']
    C_ = p['b20']
    rid, t, y, R = D['rid'], D['t'], D['y'], D['R']
    st_i = D['starts']

    # ---- P1: 位置 + 尺度 (v_ik 只乘 t, 不进 theta)
    th = A_[rid] + B_[rid] * t + C_ * t ** 2                 # (n,)
    if D['z'].shape[1] != len(sp.w_rows):
        raise ValueError(f"z 有 {D['z'].shape[1]} 列, 但 Spec.w_rows = "
                         f"{sp.w_rows} 只有 {len(sp.w_rows)} 项")
    if skip_p1:
        logL1 = 0.0
    else:
        sz = D['z'] @ p['tau1'][list(sp.w_rows)]             # (N,K)
        st = p['tau1'][2]
        logvar = p['tau0'][None, :] + sz[rid] + t[:, None] * st[None, :]
        if sp.omega:
            logvar = logvar + om[rid]
        var = np.exp(logvar)
        # delta_k: 标志物特异的固定线性漂移 (delta_fe=True 时才有; delta_1 = 0),
        # 只进均值、不进 theta, 故不改任何 Hessian 的**结构**, 只改 e 的取值。
        dlt = p['delta'][None, :] if sp.delta_fe else 0.0
        d2 = p['delta2'][None, :] if sp.delta2_fe else 0.0
        e = y - (p['a'][None, :] + p['b'][None, :] * th[:, None]
                 + (v[rid, :] + dlt) * t[:, None] + d2 * (t ** 2)[:, None])
        l1 = R * (-0.5 * np.log(2 * np.pi) - 0.5 * logvar - 0.5 * e ** 2 / var)
        logL1 = np.add.reduceat(l1.sum(axis=1), st_i)

    # ---- P4: 竞争风险 + 对数伽马 frailty (c 上精确 Gauss-Laguerre)
    kap, eta = p['kappa'], p['eta']
    uu, ww = D['uu'], D['ww']
    thg = A_[:, None] + B_[:, None] * uu + C_ * uu ** 2
    l0 = ((kap[None, :, None] / eta[None, :, None])
          * (np.maximum(uu[:, None, :], 1e-12) / eta[None, :, None])
          ** (kap[None, :, None] - 1.0))
    Ir = np.zeros((N, 2, 3))
    for r in range(2):
        lin = (D['z'] @ p['gamma'][r])[:, None] + p['alpha_theta'][r] * thg
        if sp.omega:
            lin = lin + (om @ p['alpha_sigma'][r])[:, None]
        mx = lin.max(axis=1, keepdims=True)
        wgt = ww * l0[:, r, :] * np.exp(lin - mx)
        for m in range(3):
            # (**2026-11-02 数值加固**) mx 在坏内层模式上可以很大 (b^O / theta
            # 被推到极端值)。不夹住的话 exp(mx) 溢出成 inf -> Aint = inf ->
            # M = -inf -> M - mx = nan, 整块后验变 nan, `_negdef` 的 eigh 抛
            # "Eigenvalues did not converge" (实测 S1/rep4、rep20 就是这样整只
            # 作废)。夹到 _LOG_CAP = 100: 合法区域 (mx 是个位数)**逐位不变**,
            # 极端点则退化为有限但极大的 Ir —— 该点的似然本来就接近 0。
            Ir[:, r, m] = (np.exp(np.minimum(mx[:, 0], _LOG_CAP))
                            * (wgt * uu ** m).sum(axis=1))
    Aint = Ir[:, :, 0].sum(axis=1)
    dv = D['d'].sum(axis=1)
    thr = A_ + B_ * D['tau'] + C_ * D['tau'] ** 2
    l0_tau = (kap[None, :] / eta[None, :]) * (np.maximum(D['tau'], 1e-12)[:, None]
                                              / eta[None, :]) ** (kap[None, :] - 1.0)
    dl = np.zeros(N)
    g_th = np.zeros(N)
    g_sg = np.zeros((N, K)) if sp.omega else None
    for r in range(2):
        lin_tau = D['z'] @ p['gamma'][r] + p['alpha_theta'][r] * thr
        if sp.omega:
            lin_tau = lin_tau + om @ p['alpha_sigma'][r]
        dl += D['d'][:, r] * (np.log(l0_tau[:, r]) + lin_tau)
        g_th += D['d'][:, r] * p['alpha_theta'][r]
        if sp.omega:
            g_sg += D['d'][:, r][:, None] * p['alpha_sigma'][r][None, :]

    # 2026-11-03: 原实现对 exp(c_j) 直接取幂再加权:
    #     r2 = sum_j w_j e^{M_j - mx} e^{2c_j} / Ssum
    # 高阶 Laguerre 的尾部节点 c_j 很大, e^{2c_j} 先溢出成 inf, 而对应的
    # w_j e^{M_j-mx} 已下溢成 0 —— 0*inf = nan, 一路传进 _negdef 的 eigh,
    # 报 "Eigenvalues did not converge"。这不是"高阶节点让曲率更病态", 是纯
    # 浮点溢出。改在对数域做加权求和, 并给 A e^{c} 也留出溢出余量。
    cf = D.get('c_fix') if isinstance(D, dict) else None
    if cf is not None:
        # **oracle 对照专用** (2026-11-04): frailty c 视为**已知** (= simdgp 生成
        # 的真实 c), 不再做 Gauss-Laguerre 积分。此时
        #   log ∫ e^{M} dP(c)  ->  dv*c_i - e^{c_i}*Aint      (单点, 权重 1)
        # 于是 P4 是**条件**似然, 不含对 c 的积分误差。只影响似然值; 因为 oracle
        # 里 b 与 c 都固定, terms_vec 的 b 导数不会被调用。
        ci = np.asarray(cf, float)
        assert ci.shape == (N,), \
            'c_fix 长度 %d != N %d' % (ci.size, N)
        eci = np.exp(ci)
        r1 = eci
        r2 = eci * eci
        logL4 = dl + dv * ci - eci * Aint
    if cf is None:
        cj, wj = _frailty_nodes(p['kappa_CR'], p['s0'])
        logw = np.log(wj)
        with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
            # log(A e^{c_j}) = c_j + log A; A = 0 时这一项是 0 (log -> -inf)
            u = (cj[None, :]
                 + np.log(np.maximum(np.asarray(Aint, float), 0.0))[:, None])
            # 夹到 700 只为避免 inf-inf; 该项一旦这么大, 它在下面的指数里已被压到 0
            Ae = np.exp(np.minimum(u, 700.0))
            # 注意: 变量名不能叫 t —— 函数开头 `t = D['t']` 是观测时点, 被遮蔽
            # 会让后面的 add.reduceat 用错数组 (2026-11-03 实测 IndexError)。用 tq。
            tq = logw[None, :] + dv[:, None] * cj[None, :] - Ae  # log(w_j e^{M_j})
            mx = tq.max(axis=1, keepdims=True)
            mx = np.where(np.isfinite(mx), mx, 0.0)
            s0 = np.exp(tq - mx).sum(axis=1)                   # tq-mx <= 0, 不溢出
            s1 = np.exp(np.minimum(tq + cj[None, :] - mx, 700.0)).sum(axis=1)
            s2 = np.exp(np.minimum(tq + 2.0 * cj[None, :] - mx, 700.0)).sum(axis=1)
        # 与旧式一致的 1e-300 下限: 合法区域 (Ssum 为 O(1)) 数值不变, 极端点
        # 退化为"似然近 0"。r1/r2 仍是同一组矩 (E[e^c]、E[e^{2c}])。
        Ssum = np.maximum(s0, 1e-300)
        logS = mx[:, 0] + np.log(Ssum)
        r1 = s1 / Ssum
        r2 = s2 / Ssum
        logL4 = dl + logS

    # ---- P3-2b: 记录指示  logit P(R=1) = pi0_k + pi1_k theta + b^O
    # 只对 sp.io_ks 里的标志物建似然 (默认全部 K 个)。零缺失标志物 R == 1
    # 恒成立, 其对数似然贡献恒为 0, 整列移出不改似然值, 但去掉不可识别的 pi。
    if sp.io:
        R3 = R[:, sp.io_ks]                                  # (n, n_io)
        linR = (p['pi0'][None, :] + p['pi1'][None, :] * th[:, None]
                + bO[rid][:, None])
        pR = _sigmoid(linR)
        pR = np.clip(pR, 1e-12, 1 - 1e-12)
        l3 = R3 * np.log(pR) + (1.0 - R3) * np.log(1.0 - pR)
        logL3 = np.add.reduceat(l3.sum(axis=1), st_i)
        wR = R3 - pR                                         # (n,n_io) d/d(linR)
        pw = pR * (1.0 - pR)                                 # (n,n_io)
    else:
        logL3 = 0.0

    # ---- P3-2a: 访视强度 gap-time 似然 (式 6)
    # 只经 b^O (非线性, 在 exp 内) 与 theta(u0) 与 P1/P4 耦合; 给定 b 下
    # 与 P1/P4/P3-2b 条件独立, 故同样直接相加。omega 与 v 不经访视强度。
    if sp.ip:
        logL2a, g2a, h2a = _visits_loglik(D, p, sp, A_, B_, C_, b)
    else:
        logL2a = 0.0

    # ---- 对 b 的导数
    grad = np.zeros((N, Q))
    hess = np.zeros((N, Q, Q))
    i0 = sp.i_u0
    if not skip_p1:
        bl = p['b'][None, :]                                 # (1,K)
        eu = R * e / var                                     # (n,K)
        grad[:, i0] = np.add.reduceat((eu * bl).sum(axis=1), st_i)
        # v_ik 只影响第 k 个标志物的测量方程: d/dv_k = sum_j R_jk e_jk t_j / var_jk
        for k in range(K):
            grad[:, sp.i_v[k]] = np.add.reduceat(eu[:, k] * t, st_i)
        if sp.omega:
            for k in range(K):
                grad[:, sp.i_om[k]] = np.add.reduceat(
                    R[:, k] * (-0.5 + 0.5 * e[:, k] ** 2 / var[:, k]), st_i)
        b2 = bl ** 2
        hess[:, i0, i0] = -np.add.reduceat((R * b2 / var).sum(axis=1), st_i)
        # u0-v_k 交叉项; v_k 只与自己的标志物有关, 故 v_j-v_k (j!=k) 为 0。
        for k in range(K):
            ik = sp.i_v[k]
            h_0v = -np.add.reduceat(R[:, k] * bl[0, k] * t / var[:, k], st_i)
            hess[:, i0, ik] = hess[:, ik, i0] = h_0v
            hess[:, ik, ik] = -np.add.reduceat(R[:, k] * t ** 2 / var[:, k], st_i)
        if sp.omega:
            for k in range(K):
                ik = sp.i_om[k]
                h_u0om = -np.add.reduceat(
                    R[:, k] * e[:, k] * bl[0, k] / var[:, k], st_i)
                h_vom = -np.add.reduceat(R[:, k] * e[:, k] * t / var[:, k], st_i)
                hess[:, i0, ik] = hess[:, ik, i0] = h_u0om
                hess[:, sp.i_v[k], ik] = hess[:, ik, sp.i_v[k]] = h_vom
                hess[:, ik, ik] = -np.add.reduceat(
                    0.5 * R[:, k] * e[:, k] ** 2 / var[:, k], st_i)

    # ---- 2b 的导数 (只经 theta 与 b^O; theta 只含 u0)
    if sp.io:
        a_i = (wR * p['pi1'][None, :]).sum(axis=1)           # d/d theta, 行级
        grad[:, i0] += np.add.reduceat(a_i, st_i)
        grad[:, i_bO] += np.add.reduceat(wR.sum(axis=1), st_i)   # += : 2a 也贡献此坐标
        c_i = (pw * p['pi1'][None, :] ** 2).sum(axis=1)      # -d^2/d theta^2
        c_b = (pw * p['pi1'][None, :]).sum(axis=1)           # -d^2/d theta db^O
        c_o = pw.sum(axis=1)                                 # -d^2/d b^O^2
        S00 = -np.add.reduceat(c_i, st_i)
        S0b = -np.add.reduceat(c_b, st_i)
        Sbb = -np.add.reduceat(c_o, st_i)
        hess[:, i0, i0] += S00
        hess[:, i0, i_bO] += S0b
        hess[:, i_bO, i0] += S0b
        hess[:, i_bO, i_bO] += Sbb

    # ---- P4 的 b 导数 (theta 只含 u0; v 不进 P4)
    a_th = p['alpha_theta']
    m0 = Ir[:, :, 0]
    Ag = np.zeros((N, Q))
    Ah = np.zeros((N, Q, Q))
    Ag[:, i0] = (a_th * m0).sum(axis=1)
    if sp.omega:
        a_sg = p['alpha_sigma']
        for k in range(K):
            Ag[:, sp.i_om[k]] = (a_sg[:, k] * m0).sum(axis=1)
    Ah[:, i0, i0] = (a_th ** 2 * m0).sum(axis=1)
    if sp.omega:
        a_sg = p['alpha_sigma']
        for k in range(K):
            ik = sp.i_om[k]
            Ah[:, i0, ik] = Ah[:, ik, i0] = (a_th * a_sg[:, k] * m0).sum(axis=1)
            for l in range(K):
                il = sp.i_om[l]
                Ah[:, ik, il] = (a_sg[:, k] * a_sg[:, l] * m0).sum(axis=1)

    grad[:, i0] += g_th - r1 * Ag[:, i0]
    if sp.omega:
        for k in range(K):
            grad[:, sp.i_om[k]] += g_sg[:, k] - r1 * Ag[:, sp.i_om[k]]
    v1 = r2 - r1 ** 2
    for a_ in range(Q):
        for b_2 in range(Q):
            hess[:, a_, b_2] += (-r1 * Ah[:, a_, b_2]
                                 + v1 * Ag[:, a_] * Ag[:, b_2])
    # P4 不含 b^O: Ag/Ah 在 i_bO 上恒 0, 上面两行的贡献也就是 0
    if sp.ip:
        grad += g2a
        hess += h2a
    return logL1 + logL4 + logL3 + logL2a, grad, hess


def _logprior_vec(b, p, sp):
    """N(0, Sigma) (u,omega 块) x N(0, sigma_O^2) (b^O), 相互独立。"""
    Q0 = sp.Q0
    Sg = p['Sigma']
    _, ld = np.linalg.slogdet(Sg)
    quad = np.einsum('si,ij,sj->s', b[:, :Q0], p['Sigma_inv'], b[:, :Q0])
    lp = -0.5 * Q0 * np.log(2 * np.pi) - 0.5 * ld - 0.5 * quad
    g = np.zeros_like(b)
    g[:, :Q0] = -b[:, :Q0] @ p['Sigma_inv']
    if sp.has_bO:
        s2 = p['sigma_O'] ** 2
        lp = lp - 0.5 * np.log(2 * np.pi * s2) - 0.5 * b[:, sp.i_bO] ** 2 / s2
        g[:, sp.i_bO] = -b[:, sp.i_bO] / s2
    return lp, g


def _negdef(TH, sp, rel_eps=1e-6):
    """把批量 Hessian 逐个强制负定, 返回 (负定化矩阵, 被翻转的正特征值)。

    为什么不能只做平移: P1 的 -0.5 e^2 / sigma^2 对 (v, log sigma^2) 不是联合
    凹的, 后验 Hessian 在初值附近可能确实带正特征值; 而不同标志物的
    sigma^2 相差两个数量级 (tau0 = -2.10 / -5.32 / -3.54), 平移后最大特征值
    只到 -1e-8 会让 solve 的条件数超过 1e12, 数值上等于奇异 (实测报
    LinAlgError)。这里改成**逐特征值裁剪**: 负特征值原样保留, 正特征值
    翻到 -eps, eps 按该个体特征值的量级取相对值。负定情形下不做任何改动,
    Laplace 的 logdet 仍是真实 Hessian 的 logdet。

    注意不能直接用 m2lik._negdef —— 它内部写死 np.eye(Q_BLOCK), Q_BLOCK 是
    m2lik 的模块全局 (=5), 维度不对。
    """
    Q = sp.Q
    Hs = 0.5 * (TH + np.transpose(TH, (0, 2, 1)))
    w, V = np.linalg.eigh(Hs)
    scale = np.maximum(1.0, np.abs(w[:, 0]))
    eps = rel_eps * scale
    wc = np.minimum(w, -eps[:, None])
    flipped = np.maximum(w[:, -1], 0.0)
    Hc = (V * wc[:, None, :]) @ np.transpose(V, (0, 2, 1))
    return Hc, flipped, wc


def _box(p, sp):
    """b 的逐坐标盒约束。b^O 用 sigma_O 定尺度。"""
    d = np.concatenate([np.diag(p['Sigma']),
                        [p['sigma_O'] ** 2] if sp.has_bO else []])
    return np.sqrt(CAP_Q * d)


def laplace_all(D, p, sp, iters=30, tol=1e-6, b0=None, ls_rounds=25, verbose=False):
    """向量化 Laplace: 所有个体的牛顿迭代并排跑。语义与 m2lik.laplace_all 相同。"""
    N, Q = D['N'], sp.Q
    box = _box(p, sp)
    b = np.zeros((N, Q)) if b0 is None else np.array(b0, dtype=float)
    Si = np.zeros((Q, Q))
    Si[:sp.Q0, :sp.Q0] = -p['Sigma_inv']
    if sp.has_bO:
        Si[sp.i_bO, sp.i_bO] = -1.0 / p['sigma_O'] ** 2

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
        print(f"    [laplace_all] {it} 步, 线搜索 {ls_total} 次, "
              f"|grad| 中位 {np.median(gn):.2e}, 未收敛 {int((gn > 1e-4).sum())}/{N}")
    return val, b, diag


def marginal_loglik(D, p, sp, detailed=False, b0=None):
    """全数据边缘对数似然 (所有个体求和)。"""
    val, b, diag = laplace_all(D, p, sp, b0=b0)
    if detailed:
        return float(val.sum()), b, diag
    return float(val.sum())


def fit_diag(D, p, sp):
    _, _, diag = laplace_all(D, p, sp)
    return diag
