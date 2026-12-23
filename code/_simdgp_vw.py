# -*- coding: utf-8 -*-
"""
四过程共享随机效应联合模型 —— 数据生成器
规格来源: 检验框架.md §19.3-19.7, §19.11, §20.3

P1 纵向位置与测量: theta_i(t) = b00 + x'b01 + u_i0 + (b10 + x'b11)t + b20 t^2
   y_ijk = a_k + b_k theta_i(t_ij) + v_ik t_ij + eps_ijk
   (u_i0, v_i1, ..., v_iK)' ~ N(0, Sigma_u), 无 u_i1, 无 beta_21
P2 纵向尺度 (个体波动 omega_ik = lam_k*zeta_i + eta_ik)
P3 观测过程 (双分量 gap-time 强度 + 观测指示 R)
P4 竞争风险终止事件 (死亡 D / 移植 T); 移植侧 alpha_sigmaT 为标量

只生成模拟数据, 不读 PBC。
"""
import numpy as np

# ---------------------------------------------------------------- 方案网格
# PBC 原始方案: 6 个月、1 年, 之后每年 (检验框架.md §20.1-20.2)
SCHEDULE = np.array([0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                     9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0])


def _make_schedule(gaps):
    """由相邻间隔序列拼出方案网格 (起点 0)。"""
    return np.concatenate([[0.0], np.cumsum(np.asarray(gaps, dtype=float))])


# S3 稀疏纵向用的采样密度档位: 同一随访长度下, 网格由密到疏。
# 两端为端点档: semiannual 是超密集上端, quinquennial 是稀疏下端,
# baseline 是退化下端 —— 方案网格只剩基线一次, 之后全靠非计划访视驱动。
SCHEDULES = {
    'semiannual': np.arange(0.0, 16.0, 0.5),                    # 每半年 (32 点)
    'pbc': SCHEDULE,                                            # 0, 0.5, 1, 2, 3, ... (17 点)
    'annual': np.arange(0.0, 16.0, 1.0),                        # 年度 (16 点)
    'biennial': np.arange(0.0, 16.0, 2.0),                      # 两年一次 (8 点)
    'triennial': np.arange(0.0, 16.0, 3.0),                     # 三年一次 (6 点)
    'quinquennial': np.arange(0.0, 16.0, 5.0),                  # 五年一次 (4 点)
    'baseline': np.array([0.0]),                                # 退化: 仅基线
}


def protocol_gap(t, sidx, sched=SCHEDULE):
    """返回到**下一个待服务方案点**的剩余间隔 g*_ij。

    以日历点为锚(非以上次访视为锚), 使偏离自校正、不累积;
    且每次访视消耗掉它所服务的方案点, 避免"早到 → 同一方案点再访一次"。
    sidx 为下一个待服务方案点的索引 (0-based); 已用尽时返回大数。
    """
    t = np.asarray(t, dtype=float)
    sidx = np.asarray(sidx, dtype=int)
    ok = sidx < len(sched)
    cand = sched[np.clip(sidx, 0, len(sched) - 1)] - t
    return np.where(ok, cand, -1e9)


# ---------------------------------------------------------------- 配置
def s1_config(N=312, seed=20261007):
    """S1 基准场景: 非信息观测 (alpha_O = 0, pi_1k = 0), K = 3, corr(theta,omega) = 0
    其余按临床可解释量级设定。N 默认取主表样本量 312。"""
    return dict(
        scenario='S1', N=N, seed=seed, K=3,

        # ---- P1 潜严重度 theta_i(t) = (A_i) + (B_i) t + (C_i) t^2
        # A_i = b00 + x'b01 + u_i0,  B_i = b10 + x'b11,  C_i = b20
        b00=0.00, b01=np.array([-0.30, 0.15]),      # x_i = [治疗组, 年龄(标准化)]
        b10=0.20, b11=np.array([-0.05, 0.00]),
        b20=0.010,
        # (u_i0, v_i1, ..., v_iK)' ~ N(0, Sigma_u), Var(u_i0) = 1 (识别约束)。
        # v_ik 是标志物特异的水平-斜率扰动, 只进 P1 的测量方程, 不进 theta。
        # sd(v_ik) = |b_k| * 0.15; corr(u_i0, v_ik) = 0.30; 不同标志物的 v_ik 独立。
        sd_v=np.array([0.1275, 0.0150, 0.0375]),
        rho_v=0.30,

        # ---- P1 测量: y_ijk = a_k + b_k theta_i(t) + v_ik t + eps
        #      Var(eps) = exp(w_i(t)' tau_k + omega_ik),  w_i(t) = (治疗组, 年龄, t)
        a=np.array([0.00, 2.35, 5.35]),             # a_1 = 0 (参照标志物 = 胆红素)
        b=np.array([0.85, 0.10, -0.25]),            # b_1 > 0 符号约定
        tau0=np.array([-2.10, -5.32, -3.54]),       # log sigma_k^2 的截距
        # 尺度协变量效应 (D x K), 行序 = [治疗组, 年龄, t]。S1 全部取 0。
        # 末行 tau^t_k 是与 Palma JM-WIV 对齐所必需的一项 (见 检验框架.md §19.10.1):
        # 他的尺度子模型是 log(sigma) = b0 + b1*t + b^sigma_i。本文若无 t 行,
        # M2 就严格嵌套于他的模型之下, "结构等价"不成立。
        # 取 0 时 s2 逐位不变, 故 S1-S4 已核验数值不受此项新增影响。
        tau1=np.zeros((3, 3)),

        # ---- P2 波动: omega_ik = lam_k zeta_i + eta_ik
        # 2026-10-18 **取消单因子**: lam=0, 三个 omega_ik 相互独立, 边缘方差
        # 保持 0.6125 不变 (delta^2 = 0.6125)。
        # 理由 (用户 2026-10-18 决定): (a) 单因子只是生成端的便利假设, 方法
        # 章节的 P2 与估计端都不含它 (估计端 Sigma_omega 是自由协方差, 对角
        # 是其特例), 去掉不改模型; (b) 它在有限样本下制造识别混叠 —— 修复
        # subset 对齐后的实测, corr(omega_k,omega_j) 真值 0.20 时估计端把它
        # 抬到 0.5-0.75, alpha_sigma 被高估 2.5-4 倍且 kappa_CR 塌到 0
        # (N=312/600, S1/M1); (c) 它不承载论文论点。
        # 若需"相关结构"的敏感性对照, 放 SI, 不进主设计。
        lam=np.array([0.0, 0.0, 0.0]),
        delta=np.array([0.782624, 0.782624, 0.782624]),   # sqrt(0.6125)
        # corr(u_i0, omega_ik) —— 潜严重度与残差波动尺度的相关。
        # 2026-10-31: 原设 0, 使观测过程对 alpha_sigma **在数学上无害**
        # (theta 与 omega 独立 => 由 theta 驱动的访视不携带 omega 的信息,
        # S2-S4 的 M1 与 M3 因此给出同一个估计)。PBC 实测该相关显著非零:
        # 0.61 / 0.68 / 0.26, 似然比 Lambda = 240.4, p = 1.4e-44。
        # 默认仍取 0, 旧归档逐位可复现; scen_config(..., correlated=True)
        # 取 PBC 量级 (0.60, 0.60, 0.30), 供 S1C-S4C 使用。
        rho_uw=np.array([0.0, 0.0, 0.0]),
        rho_vw=np.zeros(3),   # Corr(v_ik, omega_ik), same marker

        # ---- P3 观测过程
        # lambda_V(g) = lamS(g-g*) exp(gS'z) + lamU(g) exp(gU'z + alpha_O theta(t_prev+g) + b^O)
        # a_S 与 sd_S 之积 = 方案点核质量, 到访概率 1-exp(-mass) = 0.88
        # 取值来自以 §20.2 结构目标为损失的网格搜索 (_sweep_s1.py)
        a_S=18.00, sd_S=0.035,                      # 方案分量: 峰值在下一方案点
        a_U=0.10, b_U=0.00,                         # 非计划访视分量: 常数强度
        gamS=np.array([0.00, 0.00]),
        gamU=np.array([0.00, 0.00]),
        alpha_O=0.00,                               # S1: 非信息访视
        kappa_O=0.50,                               # b^O ~ N(0, kappa_O)
        # logit P(R=1) = pi0k + pi1k theta + b^O
        # 注意: pi0 定义在**中心化后**的 b^O 尺度上 (见下方 center_frailty)。
        pi0=np.array([7.00, 7.00, 2.00]),           # 胆红素/凝血酶原几乎总记录; 血小板约 13% 缺失
        pi1=np.array([0.00, 0.00, 0.00]),           # S1: 非信息 (theta 通道)
        # 值依赖记录: 记录 logit 里加 pi2k * (y_ijk - mu_ijk)/sigma_ijk。
        # 这是唯一会**截断个体内残差分布**的通道 (theta/omega/b^O 都是个体内
        # 常数, 按它们选只是个体层面加权, 不改变每人的残差抽样)。
        pi2=np.array([0.00, 0.00, 0.00]),           # 默认 0: 旧归档逐位不变

        # ---- P4 竞争风险
        # eta 已按中心化后的尺度重新标定 (原先被 E[e^c]=3.16 放大了 3.16 倍)
        kappa_D=1.50, eta_D=22.00,                  # Weibull 死亡
        kappa_T=1.20, eta_T=75.00,                  # Weibull 移植
        gamD=np.array([0.10, 0.25]), gamT=np.array([0.05, 0.20]),
        alpha_thetaD=0.90, alpha_thetaT=0.70,
        alpha_sigD=np.array([0.30, 0.25, 0.35]),
        # 移植侧约束: alpha_sigmaT1 = ... = alpha_sigmaTK = alpha_sigmaT (标量)
        alpha_sigT=0.20,
        kappa_CR=0.25,                              # c ~ Gamma(1/k, k), 均值1, 方差k

        # ---- 生成控制
        schedule=SCHEDULE, schedule_key='pbc',
        center_frailty=True,
        Cmin=3.0, Cmax=15.0, Tmax=16.0, NG=1500, Gmax=6.0, max_visits=80,
    )


def scen_config(scenario='S1', N=312, seed=20261007):
    """S1--S4 的 2x2 场景开关 (模拟研究设计_S1-S4.md §2.3)。

        S1: alpha_O = 0.00, pi1 = [0, 0, 0]   非信息 (基准)
        S2: alpha_O = 0.50, pi1 = [0, 0, 0]   仅访视信息
        S3: alpha_O = 0.50, pi1 = [0, 0, 1]   访视与记录均信息
        S4: alpha_O = 0.00, pi1 = [0, 0, 1]   仅记录信息

    只改这两个开关, 其余真值逐项与 s1_config 相同。

    配对性: simulate() 的抽取顺序是 协变量 -> (u0, v, zeta, omega, b^O, c) ->
    事件时间 -> 访视, 前两段与 alpha_O/pi1 无关, 故同一 seed 下四个场景的
    潜轨迹 theta、随机效应与真实事件时间**逐位相同**, 差别只存在于观测过程。
    这正是"同一份数据、只换观测"的配对比较所要求的。
    """
    sw = {'S1': (0.00, (0.0, 0.0, 0.0)),
          'S2': (0.50, (0.0, 0.0, 0.0)),
          'S3': (0.50, (0.0, 0.0, 1.0)),
          'S4': (0.00, (0.0, 0.0, 1.0))}
    # S5--S7: 指示性检测阶梯。标志物 3 代表"按指征才开"的化验 (血氨一类):
    # 值偏离越大越可能被查, 基线记录率也低。坐标是**值依赖强度** pi2,
    # 缺失率只是它的副产品 —— 只抬高缺失率而不依赖实测值属于 MAR, 不产生偏倚。
    # (pi0_3, pi2_3) -> 缺失率约 47% / 49% / 72%
    stair = {'S5': (0.0, 0.30), 'S6': (0.0, 0.60), 'S7': (-1.2, 0.30)}
    scenario_in = str(scenario).upper()
    vw40 = scenario_in.endswith('VW40')
    s = scenario_in[:-4] if vw40 else scenario_in
    # 后缀 C = theta 与 omega 相关 (PBC 实测量级)。S1C-S7C 与对应无后缀档的
    # 差别只有 rho_uw 一项; 不带 C 时 rho_uw = 0, 与旧归档逐位一致。
    corr = s.endswith('C') and (s[:-1] in sw or s[:-1] in stair)
    base = s[:-1] if corr else s
    if base not in sw and base not in stair:
        raise ValueError('未知场景 %r, 只支持 S1--S4 与 S5--S7 (可加后缀 C)'
                         % (scenario,))
    a_O, pi1 = sw[base] if base in sw else (0.0, (0.0, 0.0, 0.0))
    cfg = s1_config(N=N, seed=seed)
    cfg['scenario'] = scenario_in
    cfg['alpha_O'] = float(a_O)
    cfg['pi1'] = np.array(pi1, dtype=float)
    if base in stair:
        _pi0_3, _pi2_3 = stair[base]
        cfg['pi0'] = np.array([7.0, 7.0, _pi0_3])
        cfg['pi2'] = np.array([0.0, 0.0, _pi2_3])
        cfg['pi2_mode'] = 'abs'
        cfg['pi2_s0'] = np.array([1.0, 1.0, 0.1866])
    if corr:
        # 硬约束: u0 方差为 1, 而它与 v_1..v_K (rho_v = 0.3) 及 omega_1..K
        # 的相关系数必须满足 sum(rho^2) <= 1, 否则协方差阵非正定。
        # rho_v 已占 3 * 0.09 = 0.27, 留给 omega 的只有 0.73; PBC 实测的
        # (0.61, 0.68, 0.26) 平方和为 0.902, 加进去直接 Cholesky 失败。
        # 故按 sqrt(0.73/0.902) ≈ 0.90 等比缩放到 (0.55, 0.61, 0.23),
        # 再留 5% 余量取 (0.53, 0.58, 0.22): 平方和 0.666, Schur 余量 0.064。
        # 比例与排序 (k2 > k1 >> k3) 与实测一致, 只是量级受硬约束压低。
        cfg['rho_uw'] = np.array([0.53, 0.58, 0.22])
    if vw40:
        cfg['rho_vw'] = np.full(int(cfg['K']), 0.40)
    return cfg


def s1d_config(N=312, seed=20261007):
    """S1D = S1 + 加密访视 (**仅诊断用, 不进正文主表**)。

    动机 (2026-10-20): S1 下每人 n_i 均值 5.78 (N=312, 种子 seed_of(0)),
    而外层要对 7 维随机效应做 Laplace 积分 —— 每个随机效应只摊到 0.8 条
    观测。实测近似误差 22 nats 且随参数变化, 精确似然在 alpha_sigma 上是
    一条平台脊。
    这里**只改非计划访视强度 a_U (0.10 -> 0.70)**, 把 n_i 提到 14.15
    (2026-10-27 实测; 旧注释写 10--11 是错的), 其余参数逐项不变, 用来
    检验"信息量是不是唯一杠杆"。
    a_U 在 S1 里不承载任何论点, 提高它不改变任何估计目标。
    注意: 该档 n_i 最大已达 max_visits=80 的上限, 若将来启用访视强度模型
    (ip=True), 截断必须加校正; 现行 M1/M2/M3 不含 2a, 不受影响。
    """
    cfg = s1_config(N=N, seed=seed)
    cfg['scenario'] = 'S1D'
    cfg['a_U'] = 0.70
    return cfg


def s1e_config(N=312, seed=20261007):
    """S1E = S1 + 中等密度访视 (a_U=0.35, n_i 均值 9.07, 介于 S1 与 S1D 之间)。

    与 S1D (a_U=0.70) 一起用来标定"最低可行密度": 若 S1E 能保住
    alpha_theta 无偏、alpha_sigmaD 的均值在 1.5 倍以内, 就用这一档重写
    S1--S4; 否则再往上调。**仅诊断用, 未定稿前不进主表。**
    """
    cfg = s1_config(N=N, seed=seed)
    cfg['scenario'] = 'S1E'
    cfg['a_U'] = 0.35
    return cfg


def s2_config(N=312, seed=20261007):
    """S2 信息性访视 (IP 通道)。

    与 S1 只差 alpha_O = 0.50: 非计划访视的瞬时强度依赖当前严重度 theta。
    记录指示保持非信息 (pi1 = 0)。M1/M2 都不建访视过程, 故预期二者在 S2 下偏,
    M3 无偏。
    """
    cfg = s1_config(N=N, seed=seed)
    cfg.update(scenario='S2', alpha_O=0.50)
    return cfg


def s3_config(N=312, seed=20261007):
    """S3 双重信息性: 信息性访视 + 信息性记录。

    alpha_O = 0.50 且 pi1 = (0, 0, 1.00)。这是 2x2 设计里偏倚最大的格子;
    M1/M2 同时忽略两条观测通道, M3 全建。预期 M1/M2 偏倚最大、M3 无偏。
    """
    cfg = s1_config(N=N, seed=seed)
    cfg.update(scenario='S3', alpha_O=0.50,
               pi1=np.array([0.00, 0.00, 1.00]))
    return cfg


def s4_config(N=312, seed=20261007):
    """S4 信息性记录 (IO 通道)。

    与 S1 只差 pi1 = (0, 0, 1.00): 标志物是否被记录依赖当前严重度 theta。
    访视过程保持非信息 (alpha_O = 0)。M1/M2 不建记录模型, 预期偏; M3 无偏。
    信息性集中在血小板 (标志物 3), 与 PBC 的缺失结构一致。
    """
    cfg = s1_config(N=N, seed=seed)
    cfg.update(scenario='S4', pi1=np.array([0.00, 0.00, 1.00]))
    return cfg


# ---------------------------------------------------------------- 工具
def _cumtrapz(y, x, axis=-1):
    """累积梯形积分 (np.trapezoid 在旧版无 cumulative 参数, 自写)"""
    d = np.diff(x)
    shape = list(y.shape)
    shape[axis] = 1
    d = d.reshape([-1 if i == axis else 1 for i in range(y.ndim)])
    inc = 0.5 * (y[..., 1:] + y[..., :-1]) * d
    out = np.concatenate([np.zeros(shape), np.cumsum(inc, axis=axis)], axis=axis)
    return out


def _weibull_haz(t, kappa, eta):
    """lambda_0(t) = (kappa/eta) (t/eta)^(kappa-1)"""
    t = np.maximum(t, 1e-12)
    return (kappa / eta) * (t / eta) ** (kappa - 1.0)


# ---------------------------------------------------------------- 主生成器
def simulate(cfg, seed=None):
    rng = np.random.default_rng(cfg['seed'] if seed is None else seed)
    N, K = cfg['N'], cfg['K']

    # ---------- 协变量
    trt = rng.integers(0, 2, N).astype(float)
    age = rng.normal(0.0, 1.0, N)
    x = np.column_stack([trt, age])          # 作用于 theta
    z = np.column_stack([trt, age])          # 作用于观测与事件

    # ---------- 随机效应 (P1)
    # (u_i0, v_i1, ..., v_iK)' ~ N(0, Sigma_u), 其中
    #   Var(u_i0) = 1,  sd(v_ik) = sd_v[k],  corr(u_i0, v_ik) = rho_v,
    #   不同标志物的 v_ik 相互独立。
    # 用 Cholesky 精确生成, 使真值协方差矩阵就是 Sig_u (而不是近似)。
    Sig_u = np.eye(K + 1)
    Sig_u[1:, 1:] = np.diag(cfg['sd_v'] ** 2)
    Sig_u[0, 1:] = Sig_u[1:, 0] = cfg['rho_v'] * cfg['sd_v']
    rho_uw = np.asarray(cfg.get('rho_uw', np.zeros(K)), dtype=float)
    rho_vw = np.asarray(cfg.get('rho_vw', np.zeros(K)), dtype=float)
    _dl = np.asarray(cfg['delta'], dtype=float)
    if np.any(rho_uw != 0.0) or np.any(rho_vw != 0.0):
        # theta 与 omega 相关: 按 PBC 实测的 corr(u_i0, omega_ik) 联合生成。
        # 交叉块 rho_uw * delta 使 corr(u0, omega_k) = rho_uw_k 精确成立
        # (Var u0 = 1, sd omega_k = delta_k)。此支与下面的独立支**互斥**,
        # rho_uw 全零时仍走原路径, 旧归档逐位可复现。
        Sig_b = np.zeros((2 * K + 1, 2 * K + 1))
        Sig_b[:K + 1, :K + 1] = Sig_u
        Sig_b[K + 1:, K + 1:] = (np.outer(cfg['lam'], cfg['lam'])
                                 + np.diag(_dl ** 2))
        Sig_b[0, K + 1:] = Sig_b[K + 1:, 0] = rho_uw * _dl
        for _k in range(K):
            _cvw = rho_vw[_k] * cfg['sd_v'][_k] * _dl[_k]
            Sig_b[1 + _k, K + 1 + _k] = _cvw
            Sig_b[K + 1 + _k, 1 + _k] = _cvw
        # 给出可读的报错, 而不是让 Cholesky 抛裸 LinAlgError。
        if np.linalg.eigvalsh(Sig_b)[0] <= 0.0:
            raise ValueError(
                '协方差阵非正定: rho_uw=%s rho_vw=%s min_eig=%.6g'
                % (rho_uw, rho_vw, float(np.linalg.eigvalsh(Sig_b)[0])))
        wb = rng.normal(0.0, 1.0, size=(N, 2 * K + 1)) \
            @ np.linalg.cholesky(Sig_b).T
        u0, v, omega = wb[:, 0], wb[:, 1:K + 1], wb[:, K + 1:]
        # zeta 只用来记账 (omega = lam*zeta + eta, eta ~ N(0, diag(delta^2)))。
        # 联合抽取把 lam*zeta 与 eta 合并进了 omega 块, 但 lam'omega/lam'lam
        # 恰好还原 zeta: 因为二者在这个块里是精确可分的。lam=0 (现行配置)
        # 时 omega 就是 eta, zeta 无定义, 记 0。
        _lam = np.asarray(cfg['lam'], dtype=float)
        _ll = float(_lam @ _lam)
        zeta = (omega @ _lam / _ll) if _ll > 0.0 else np.zeros(N)
    else:
        uvec = rng.normal(0.0, 1.0, size=(N, K + 1)) \
            @ np.linalg.cholesky(Sig_u).T
        u0 = uvec[:, 0]
        v = uvec[:, 1:]
        # P2 共享因子 zeta 与 P1 的 (u0, v) 独立。
        # zeta 恒抽取, 使 rng 流在 S1-S4 之间对齐 —— 同一 seed 下
        # x/u0/v/bO/c 逐位相同, 场景差异只来自 alpha_O 与 pi1, 便于配对比较。
        zeta = rng.normal(0, 1, N)
        eta = rng.normal(0.0, _dl[None, :], size=(N, K))
        omega = cfg['lam'][None, :] * zeta[:, None] + eta
    # 两个脆弱因子的**分布族不同, 这是有意的**:
    #
    # b^O —— 式 (6) 的访视强度里它在 exp() 内, 式 (7) 的记录 logit 里它线性出现。
    #   论文式 (6) 声明 b^O ~ N(0, sigma_O^2) 即均值零, 故取**不平移的正态**。
    #   代价: E[e^{b^O}] = e^{kappa_O/2} != 1, 计划外分量会被整体抬高;
    #   故在 lamU 处乘 BO_RATE_CORR = e^{-kappa_O/2} 折回, 使 a_U 的
    #   "总体平均计划外强度"含义与访视数维持原样。
    #   cfg['bo_family'] = 'gamma' 可切回旧的中心化 Gamma, 供族差敏感性对照。
    #
    # c —— 式 (8) 的竞争风险里它在 exp() 内, 而估计端 (jmlik P4) 用的是
    #   对数伽马 frailty 的**精确** Gauss-Laguerre 积分, 故生成端保持中心化
    #   Gamma, 使 E[e^c] = 1、Var(c) = kappa_CR, 与估计端同族。
    bO_family = str(cfg.get('bo_family', 'normal')).lower()
    if bO_family == 'gamma':
        bO_raw = rng.gamma(1.0 / cfg['kappa_O'], cfg['kappa_O'], N)
        if cfg.get('center_frailty', True):
            bO = bO_raw - (-np.log1p(-cfg['kappa_O']) / cfg['kappa_O'])
        else:
            bO = bO_raw
        BO_RATE_CORR = 1.0
    elif bO_family == 'normal':
        bO = rng.normal(0.0, np.sqrt(cfg['kappa_O']), N)
        BO_RATE_CORR = float(np.exp(-0.5 * cfg['kappa_O']))
    else:
        raise ValueError(
            f"cfg['bo_family'] 只能是 'normal' 或 'gamma', 收到 {bO_family!r}")

    c_raw = rng.gamma(1.0 / cfg['kappa_CR'], cfg['kappa_CR'], N)
    if cfg.get('center_frailty', True):
        c = c_raw - (-np.log1p(-cfg['kappa_CR']) / cfg['kappa_CR'])
    else:
        c = c_raw

    # ---------- theta_i(t) 系数 (无 u_i1、无 beta_21; 斜率只由固定效应给出)
    A = cfg['b00'] + x @ cfg['b01'] + u0
    B = cfg['b10'] + x @ cfg['b11']
    C = np.full(N, float(cfg['b20']))

    def theta(t):
        t = np.asarray(t, dtype=float)
        return A[:, None] + B[:, None] * t[None, :] + C[:, None] * t[None, :] ** 2

    # ---------- P4 竞争风险: 网格累积风险 + 反演
    tg = np.linspace(0.0, cfg['Tmax'], cfg['NG'] + 1)
    th_g = theta(tg)                                          # (N, NG+1)
    cums, Ts = {}, {}
    # 移植侧施加 alpha_sigmaT1 = ... = alpha_sigmaTK = alpha_sigmaT 的约束,
    # 故波动项是标量 alpha_sigT 乘以 sum_k omega_ik, 而不是逐标志物的内积。
    sig_term = {
        'D': omega @ cfg['alpha_sigD'],
        'T': cfg['alpha_sigT'] * omega.sum(axis=1),
    }
    for r, (kap, et, gam, a_th) in {
        'D': (cfg['kappa_D'], cfg['eta_D'], cfg['gamD'],
              cfg['alpha_thetaD']),
        'T': (cfg['kappa_T'], cfg['eta_T'], cfg['gamT'],
              cfg['alpha_thetaT']),
    }.items():
        lp = (z @ gam)[:, None] + a_th * th_g + (sig_term[r] + c)[:, None]
        lam = _weibull_haz(tg, kap, et)[None, :] * np.exp(lp)
        cums[r] = _cumtrapz(lam, tg, axis=1)
        U = rng.uniform(0, 1, N)
        H = -np.log1p(-U)
        jr = np.clip((cums[r] < H[:, None]).sum(axis=1), 1, len(tg) - 1)
        ar = np.arange(N)
        den = np.maximum(cums[r][ar, jr] - cums[r][ar, jr - 1], 1e-300)
        frac = np.clip((H - cums[r][ar, jr - 1]) / den, 0.0, 1.0)
        Ts[r] = tg[jr - 1] + frac * (tg[jr] - tg[jr - 1])

    # 行政删失: 入组有先后、研究在固定日历日截止, 故删失时间集中在随访后期。
    # 若用 U(0, Cmax) 会使大量预后良好的个体被早期截断, 造成"删失组 tau 短于
    # 死亡组"的反向结构 (PBC 中删失组 tau 明显更长)。
    Ccens = rng.uniform(cfg['Cmin'], cfg['Cmax'], N)
    stacked = np.vstack([Ts['D'], Ts['T'], Ccens])
    tau = stacked.min(axis=0)
    delta = np.where(stacked.argmin(axis=0) == 0, 1,
                     np.where(stacked.argmin(axis=0) == 1, 2, 0))  # 1=死亡 2=移植 0=删失

    # ---------- P3 访视过程: 双分量 gap-time 强度, 逐段反演
    #
    # **窗口续接 (2026-11-02 修)**。旧版每个 gap 只积分 [0, Gmax]=[0,6] 年,
    # 窗口内没触发就把该个体永久判为"此后不再访视"——可删失段 gap 最长 11.84
    # 年, 57 段 / 128 人年从未被生成, 却被似然计入。似然于是看到"11 年没有
    # 访视", 只能靠把 λ_U 压低、b_U 推正来解释 (b_U 真值 0, 被估成 0.21–0.24)。
    #
    # 正解不是加大网格, 而是**把阈值带过窗口边界**——在累计强度尺度上做时间
    # 变换: 每次真实访视抽一次 E~Exp(1), 分窗口累计 H(u)=∫λ, H(u) ≥ E 才触发。
    # 窗口边界只推进积分位点 seg, **不**改 tprev、**不**消耗 sidx, gap 仍从
    # 最后一次真实访视起算。注意无记忆性作用在 H 上而不是原始时间上, 所以
    # 必须携带剩余阈值 resid = E - H, 不能对剩余等待时间重抽指数。
    # 网格必须**全局等距**: np.linspace(0, Gmax, NG) 的步长是 Gmax/(NG-1),
    # 换个 Gmax 步长就变, 窗口接缝两侧的梯形分段不同, 窗口不变性就不是精确的。
    # 这里固定步长 dstep, 窗口长度 win=(NG-1)*dstep, 于是所有接缝都落在同一个
    # 全局网格上, 分窗口累计与一次性累计逐位相加相等。
    # (**2026-11-02 修正**) 这里**不能**复用 cfg['NG'] —— 那是轨迹网格的点数
    # (第 387 行 tg = linspace(0,Tmax,NG+1)=1500 点), 与访视积分的窗口无关。
    # 早先写成 cfg.get('NG', ...) 时, NG 恒为 1500, 于是 win = 1499*dstep
    # 与 Gmax 完全脱钩: 窗口不变性测试换 Gmax 其实什么都没换, 是空验收。
    # 现用独立键 NG_visit, 缺省由 Gmax/dstep 推出; dstep 取 6/1499 使
    # Gmax=6 时恰好是旧的 [0,6] 上 1500 点网格 (分辨率不变)。
    dstep = float(cfg.get('dstep', 6.0 / 1499.0))
    NG = int(cfg.get('NG_visit', int(round(cfg['Gmax'] / dstep)) + 1))
    Gg = np.arange(NG) * dstep
    win = float(Gg[-1])
    tprev = np.zeros(N)
    seg = np.zeros(N)                                         # 当前 gap 内已积分到的位点
    sidx = np.ones(N, dtype=int)                              # 下一个待服务的方案点
    visits = [[0.0] for _ in range(N)]                        # t_i1 = 0 基线访视
    vlab = [[0] for _ in range(N)]                            # 0=基线 1=方案分量 2=非计划分量
    # _E_pool: 测试钩子。给了就从预生成的阈值里按 (个体, 第几次) 顺序取,
    # 使结果与窗口长度无关, 供 _dgp_window_check.py 做窗口不变性验收。
    _pool = cfg.get('_E_pool')
    _cnt = np.zeros(N, dtype=int)

    def _draw(rows_):
        if _pool is None:
            return rng.exponential(1.0, rows_.size)
        out = np.empty(rows_.size)
        for m_, i_ in enumerate(rows_):
            i_ = int(i_)
            out[m_] = _pool[i_, _cnt[i_]]
            _cnt[i_] += 1
        return out

    resid = _draw(np.arange(N))                               # 剩余阈值 E - H
    zS = np.exp(z @ cfg['gamS'])          # 乘法因子, 直接乘在 lamS 上
    # zU 必须是**线性预测子**而非 exp: 下面 rateU 里已经整体取了 exp,
    # 若此处先取 exp 再进 exp, gamU=0 时每个个体的非计划强度会被乘上
    # e = 2.718 (2026-11-02 定位: 非计划访视多出 2.6 倍, M3 的 a_U 被估成
    # 0.2157 而非 0.0779 —— 那是这个 bug 的回声, 不是似然的偏倚)。
    zU = z @ cfg['gamU']
    sched = cfg.get('schedule', SCHEDULE)
    nS = len(sched)
    active = tau > 1e-6
    n_win = int(np.ceil(cfg['Tmax'] / win)) + 2               # 每个 gap 最多几个窗口

    for _ in range(cfg['max_visits'] * n_win):
        rows = np.where(active)[0]
        if rows.size == 0:
            break
        gapend = tau[rows] - tprev[rows]
        s0 = seg[rows]
        gsv = protocol_gap(tprev[rows], sidx[rows], sched)
        U = s0[:, None] + Gg[None, :]                         # 距上次真实访视的绝对 gap
        Tq = tprev[rows][:, None] + U
        thq = A[rows][:, None] + B[rows][:, None] * Tq + C[rows][:, None] * Tq ** 2
        lamS = cfg['a_S'] * np.exp(-0.5 * ((U - gsv[:, None]) / cfg['sd_S']) ** 2)
        # BO_RATE_CORR: b^O 取均值零正态时 E[e^{b^O}] = e^{kappa_O/2}, 见上方注释。
        # U 已是 (n, NG) 的逐行 gap 表 (窗口续接后每行起点不同), 故不能再加
        # [None, :] —— 那会多出一根轴, 把 rate 变成 (1, n, NG)。
        lamU = (cfg['a_U'] * BO_RATE_CORR * np.exp(-cfg['b_U'] * U)
                * np.ones((rows.size, 1)))
        rateS = lamS * zS[rows][:, None]
        rateU = lamU * np.exp((zU[rows] + bO[rows])[:, None] + cfg['alpha_O'] * thq)
        rate = rateS + rateU
        rate = np.where(U <= gapend[:, None], rate, 0.0)
        cumV = _cumtrapz(rate, Gg, axis=1)                    # 本窗口内的 **增量**
        E = resid[rows]
        fired = cumV[:, -1] > E                               # 下一次访视落在本窗口内
        for m in np.where(fired)[0]:
            i = int(rows[m])
            j = int(np.clip(np.searchsorted(cumV[m], E[m]), 1, NG - 1))
            den = cumV[m, j] - cumV[m, j - 1]
            # frac 必须夹到 [0,1]: 强度在 gap 末端被置 0 后 cumV 会走平, 相邻
            # 两点的差 den 可能极小, 不夹会外推出 tau 之外 (旧版实测越界 1.4e-3 年)。
            frac = (E[m] - cumV[m, j - 1]) / den if den > 0 else 0.0
            frac = min(max(frac, 0.0), 1.0)
            ufire = s0[m] + Gg[j - 1] + frac * (Gg[j] - Gg[j - 1])
            ufire = min(ufire, float(gapend[m]))
            tnew = tprev[i] + ufire
            visits[i].append(float(tnew))
            # 分量归属: 在触发点上比较两个分量的瞬时强度 (方案 vs 非计划)
            vlab[i].append(1 if rateS[m, j] >= rateU[m, j] else 2)
            tprev[i] = tnew
            seg[i] = 0.0
            resid[i] = _draw(np.array([i]))[0]                # 下一个 gap 的新阈值
            k = sidx[i] + 1                                   # 消耗掉本次服务的方案点
            while k < nS and sched[k] <= tnew:
                k += 1
            sidx[i] = k
        # 未触发的患者: 扣掉本窗口累计的 H, 积分位点前进一个窗口。若已走到 tau
        # 仍没触发, 该个体的访视过程终止 —— 阈值不可重抽, 否则同一窗口被反复
        # 提供, 访视数被系统性放大。
        active = np.zeros(N, dtype=bool)
        for m in range(rows.size):
            i = int(rows[m])
            if fired[m]:
                active[i] = ((len(visits[i]) < cfg['max_visits'])
                             and (tau[i] - tprev[i]) > 1e-6)
            else:
                resid[i] -= cumV[m, -1]
                seg[i] = s0[m] + win
                active[i] = seg[i] < gapend[m] - 1e-12

    # ---------- 组装纵向观测 + 记录指示
    rec = dict(
        tau=tau, delta=delta, Ccens=Ccens,
        A=A, B=B, C=C, u0=u0, v=v, zeta=zeta, omega=omega, bO=bO, c=c,
        z=z, x=x, trt=trt, age=age, visits=visits, vlab=vlab,
        true=cfg,
    )
    id_ = np.repeat(np.arange(N), [len(w) for w in visits])
    t_ = np.concatenate(visits)
    th_ = A[id_] + B[id_] * t_ + C[id_] * t_ ** 2
    # 尺度设计阵按行级组装: w_i(t) = (z_i, t_ij)。列数须与 tau1 行数一致, 故显式断言 ——
    # 将来给 tau1 加行若忘了同步这里, 应当直接炸, 而不是静默按错误的维度做矩阵乘。
    Ws = np.column_stack([z[id_], t_])
    assert Ws.shape[1] == np.asarray(cfg['tau1']).shape[0], (
        f"尺度设计阵列数 {Ws.shape[1]} 与 tau1 行数 "
        f"{np.asarray(cfg['tau1']).shape[0]} 不一致")
    s2 = np.exp((Ws @ cfg['tau1']).reshape(-1, K) + cfg['tau0'][None, :] + omega[id_])
    # P1 测量: 标志物特异的 v_ik 只乘 t_ij, 不进入 theta; 三个标志物共享同一 theta。
    y = (cfg['a'][None, :] + cfg['b'][None, :] * th_[:, None]
         + v[id_, :] * t_[:, None]
         + rng.normal(0, 1, (t_.size, K)) * np.sqrt(s2))

    # P3-2b 记录模型:
    #   logit P(R=1) = pi0k + pi1k theta + pi2k z_ijk + b^O   (无 (tau-t)、无 omega 项)
    # z_ijk 是**当前实测值**的标准化残差。pi2=0 时该项恒为 0.0, 浮点逐位不变。
    _mu = (cfg['a'][None, :] + cfg['b'][None, :] * th_[:, None]
           + v[id_, :] * t_[:, None])
    _pi2 = np.asarray(cfg.get('pi2', np.zeros(K)), dtype=float)
    _z = (y - _mu) / np.sqrt(s2)
    _mode = cfg.get('pi2_mode', 'lin')
    if _mode == 'sq':
        # 对称通道: 标准化残差偏离越远越可能被记录, 只动方差不动均值
        _z = _z ** 2 - 1.0
    elif _mode == 'thr':
        # 临床阈值式: |偏差| 超过约 2 个参照 SD 才明显加测 (最像"超标复查")
        _s0 = np.asarray(cfg.get('pi2_s0', np.ones(K)), dtype=float)
        _z = np.abs(y - _mu) / _s0[None, :] - 2.0
    elif _mode == 'abs':
        # 绝对尺度通道: 临床看的是**原始化验值**, 不是它相对本人波动的倍数。
        # 故用 e^2/s0^2 (固定参照), 不同患者的截断程度因此不同 —— 这才是
        # 会改变个体间排序、从而偏倚 alpha_sigma 的通道。
        _s0 = np.asarray(cfg.get('pi2_s0', np.ones(K)), dtype=float)
        _e = y - _mu
        _z = _e ** 2 / _s0[None, :] ** 2 - 1.0
    logit = (cfg['pi0'][None, :] + cfg['pi1'][None, :] * th_[:, None]
             + bO[id_, None] + _pi2[None, :] * _z)
    R = (rng.uniform(0, 1, (t_.size, K)) < 1.0 / (1.0 + np.exp(-logit))).astype(float)
    yobs = np.where(R > 0, y, np.nan)

    rec.update(id=id_, t=t_, theta_obs=th_, y=y, yobs=yobs, R=R, sigma2=s2)
    return rec


# ---------------------------------------------------------------- 嵌套子样本
def subset_rec(rec, idx):
    """从 `simulate()` 的 rec 取子样本 (个体层面切片, 行级数组同步过滤)。

    事件过程、访视过程、纵向观测都在个体内独立生成 (见 simulate 的
    `_cumtrapz`/逐段反演都按个体并行), 故个体切片不改变生成机制。
    设计见 模拟研究设计_S1-S4.md §4.3: N_max=600 生成一次, 三个 N 共享个体。
    """
    idx = np.asarray(idx, dtype=int)
    # **必须排序**: 行级数组按掩码 `m` 过滤后保持**旧 id 升序**, 而
    # m2lik._prep_flat 用 `np.repeat(arange(N), n_i)` 重建 rid, 它假设行按
    # **新 id 升序**。若 idx 不是升序 (= permutation 的随机前 n 个), 两者错位:
    # 个体级的 x/z/tau/uu 会被接到别人的观测上。实测后果是真值处对数似然
    # 比 MLE 低 407 个单位、内层众数与真值随机效应的相关系数 ≈ 0、alpha_sigma
    # 偏 -0.4 以上 (2026-10-18 定位)。排序不改变子样本的构成, 只恢复对齐。
    idx = np.sort(idx)
    n = idx.size
    out = dict(rec)
    for k in ('tau', 'delta', 'Ccens', 'A', 'B', 'C', 'u0', 'v', 'zeta',
              'omega', 'bO', 'c', 'z', 'x', 'trt', 'age'):
        if k in rec:
            out[k] = np.asarray(rec[k])[idx]
    out['visits'] = [list(rec['visits'][i]) for i in idx]
    out['vlab'] = [list(rec['vlab'][i]) for i in idx]

    old_id = np.asarray(rec['id'])
    m = np.isin(old_id, idx)
    remap = -np.ones(int(old_id.max()) + 1, dtype=int)
    remap[idx] = np.arange(n)
    out['id'] = remap[old_id[m]]
    for k in ('t', 'theta_obs', 'y', 'yobs', 'R', 'sigma2'):
        if k in rec:
            out[k] = np.asarray(rec[k])[m]
    cfg2 = dict(rec['true'])
    cfg2['N'] = n
    out['true'] = cfg2
    return out


# ---------------------------------------------------------------- 真值与落盘
# 真值里要落进 manifest 的量 (偏倚计算与跨模型换算都要用到)
_TRUTH_KEYS = ('b00', 'b01', 'b10', 'b11', 'b20', 'sd_v', 'rho_v',
               'a', 'b', 'tau0', 'tau1', 'lam', 'delta',
               'alpha_thetaD', 'alpha_thetaT', 'alpha_sigD', 'alpha_sigT',
               'alpha_O', 'pi0', 'pi1',
               'bo_family',
               'kappa_O', 'kappa_CR', 'kappa_D', 'eta_D', 'kappa_T', 'eta_T',
               'gamD', 'gamT', 'gamS', 'gamU', 'a_S', 'sd_S', 'a_U', 'b_U',
               'Cmin', 'Cmax')


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


def export_dataset(outdir, rec, cfg, tag):
    """落盘单个模拟数据集, 返回 manifest 条目 (不写 manifest 文件, 由驱动汇总)。

    tag 形如 'S3_N312_r007', 由调用方保证唯一。
    """
    import os
    os.makedirs(outdir, exist_ok=True)
    n_i = np.array([len(w) for w in rec['visits']])
    fn = f"sim_{tag}.npz"
    np.savez_compressed(
        os.path.join(outdir, fn),
        id=rec['id'], t=rec['t'], y=rec['y'], yobs=rec['yobs'], R=rec['R'],
        theta=rec['theta_obs'], sigma2=rec['sigma2'], n_i=n_i,
        vlab=np.concatenate([np.asarray(x) for x in rec['vlab']]),
        tau=rec['tau'], delta=rec['delta'], Ccens=rec['Ccens'],
        u0=rec['u0'], v=rec['v'], zeta=rec['zeta'], omega=rec['omega'],
        bO=rec['bO'], c=rec['c'], x=rec['x'], z=rec['z'],
        trt=rec['trt'], age=rec['age'], N=cfg['N'], K=cfg['K'])
    return dict(
        file=fn, tag=tag, scenario=cfg['scenario'], seed=int(cfg['seed']),
        N=int(cfg['N']), K=int(cfg['K']), n_rows=int(rec['t'].size),
        n_events=int(np.sum(rec['delta'] > 0)),
        record_rate=float(rec['R'].mean()),
        truth={kk: _jsonable(cfg[kk]) for kk in _TRUTH_KEYS if kk in cfg})


# ---------------------------------------------------------------- 设计校验
def design_check(rec, cfg):
    import collections
    N, K = cfg['N'], cfg['K']
    visits = rec['visits']
    n = np.array([len(v) for v in visits])
    tau = rec['tau']
    out = []
    P = out.append

    P("=" * 78)
    P(f"设计校验  scenario={cfg['scenario']}  N={N}  K={K}  seed={cfg['seed']}")
    P("=" * 78)

    # --- 终点
    cnt = collections.Counter(rec['delta'])
    P(f"\n[终点]  死亡 {cnt[1]} ({cnt[1]/N:.1%})  移植 {cnt[2]} ({cnt[2]/N:.1%})  "
      f"删失 {cnt[0]} ({cnt[0]/N:.1%})")
    P(f"        tau  中位 {np.median(tau):.2f} 年   死亡组 {np.median(tau[rec['delta']==1]):.2f}   "
      f"移植组 {np.median(tau[rec['delta']==2]) if cnt[2] else float('nan'):.2f}   "
      f"删失组 {np.median(tau[rec['delta']==0]):.2f}")

    # --- 访视数
    P(f"\n[访视]  n_i 中位 {np.median(n):.0f}  均值 {n.mean():.2f}  "
      f"范围 [{n.min()}, {n.max()}]   总观测 {n.sum()}")
    qs = np.percentile(n, [10, 25, 50, 75, 90])
    P(f"        P10 {qs[0]:.0f}   P25 {qs[1]:.0f}   P50 {qs[2]:.0f}   "
      f"P75 {qs[3]:.0f}   P90 {qs[4]:.0f}")
    # 可辨识下限: omega_ik 是个体**内**残差方差, 至少 2 次观测才有样本内变异;
    # 只有 1 次观测的个体对 alpha_sigma 贡献不出任何信息, 只能靠模型借力。
    P(f"        可辨识下限: n_i=1 占 {np.mean(n <= 1):.1%}   n_i<=2 占 {np.mean(n <= 2):.1%}   "
      f"n_i<=3 占 {np.mean(n <= 3):.1%}")
    # n_prot 与 n_i 同尺度: 二者都含 t=0 的基线访视
    sched = cfg.get('schedule', SCHEDULE)
    nprot = np.array([(sched <= tau[i]).sum() for i in range(N)])
    P(f"        方案应有访视数 n_prot 中位 {np.median(nprot):.0f}   "
      f"n_i < n_prot 的比例 {np.mean(n < nprot):.1%}   n_i > n_prot 的比例 {np.mean(n > nprot):.1%}")

    # --- gap 结构 (方案网格核验; 名义间隔由该场景的方案网格自身给出)
    # 只有一个方案点的档 (S3 'baseline') 没有名义间隔可比, 整块跳过。
    g = np.concatenate([np.diff(v) for v in visits if len(v) > 1] or [np.zeros(0)])
    if g.size and sched.size > 1:
        P(f"\n[gap]   段数 {g.size}   中位 {np.median(g):.3f} 年 ({np.median(g)*365:.0f} 天)")
        nom = np.unique(np.round(np.diff(sched), 6))
        nom = nom[nom > 0]
        hits = [(q, np.mean(np.abs(g - q) < 30 / 365)) for q in nom]
        P("        落在名义间隔±30d:  " + "   ".join(f"{q:.2f}y={h:.1%}" for q, h in hits)
          + f"   合计 {sum(h for _, h in hits):.1%}")
        offdev = np.min(np.abs(g[:, None] - nom[None, :]), axis=1)
        P(f"        偏离任何方案点 > 2 月: {np.mean(offdev > 2 / 12):.1%}")
        if cfg.get('schedule_key') == 'pbc':
            P("        (PBC 目标: 183d 25.2% / 365d 45.6% / 合计 70.8% / 偏离 27.6%)")
    # 分量归属用生成端的真值标签, 不用 "离方案点 >30d" 那种代理 ——
    # 后者把 "U 分量访视" 与 "错过时点的方案访视" 混为一谈。
    # 这是 S3 的隐性共变量: a_U 固定时, 网格变稀使非计划访视的**绝对数**几乎不变,
    # 其**占比**却随 n_i 下降而上升, 故 "密度" 与 "非计划占比" 在 S3 里被同时改动。
    lab = np.concatenate([np.asarray(x) for x in rec['vlab']] or [np.zeros(0)])
    if lab.size:
        P(f"        非计划访视占比: {np.mean(lab == 2):.1%}   "
          f"(PBC 实测 9.5~10.2%)   计划 {np.mean(lab == 1):.1%}   基线 {np.mean(lab == 0):.1%}")

    # --- 终末空白期
    r = tau - np.array([v[-1] for v in visits])
    P(f"\n[终末空白] r_i 中位 {np.median(r):.2f} 年   (PBC 目标 0.68)")
    P(f"        死亡组 {np.median(r[rec['delta']==1]):.2f} (PBC 0.31)   "
      f"删失组 {np.median(r[rec['delta']==0]):.2f} (PBC 1.58)")

    # --- 记录指示 (末次访视缺失率, 核心结构)
    R, id_ = rec['R'], rec['id']
    t_ = rec['t']
    off = np.concatenate([[0], np.cumsum([len(v) for v in visits])[:-1]])
    lastidx = np.array([len(v) - 1 for v in visits])
    idx_in_row = np.arange(t_.size) - off[id_]
    is_last = idx_in_row == lastidx[id_]
    P(f"\n[记录指示] 总体缺失 {np.mean(R == 0):.1%}")
    P("        末次访视缺失率:  " + "  ".join(
        f"标志物{k+1}={np.mean(R[is_last, k] == 0):.1%}" for k in range(K))
      + "   (PBC 结构: 胆红素/凝血酶原 0%, 血小板 33%)")
    P(f"        非末次缺失率:    " + "  ".join(
        f"标志物{k+1}={np.mean(R[~is_last, k] == 0):.1%}" for k in range(K)))

    # --- IO 信息性: 记录指示对 theta 的依赖 (S3/S4 的核心机制)
    th_ = rec['theta_obs']
    P(f"\n[IO 信息性] pi1 = {np.round(cfg['pi1'], 3)}")
    for k in range(K):
        rk = R[:, k]
        if rk.min() == rk.max():                     # 该标志物从未缺失, 无信息性可言
            P(f"        标志物{k+1}: 记录率 {rk.mean():.1%} (无变异)")
            continue
        c = np.corrcoef(rk, th_)[0, 1]
        sel = np.nanmean(rec['y'][rk > 0, k]) - np.mean(rec['y'][:, k])
        P(f"        标志物{k+1}: 记录率 {rk.mean():.1%}   corr(R,theta) = {c:+.3f}   "
          f"观测 y 相对总体均值的选择偏移 {sel:+.3f}")
    comp = R.mean(axis=1)                            # 每行(访视×标志物)的记录完整度
    P(f"        完整度 vs theta:  corr = {np.corrcoef(comp, th_)[0,1]:+.3f}")

    # --- IP 信息性: 访视过程对 theta 的依赖 (S2/S3 的核心机制)
    lab = np.concatenate([np.asarray(x) for x in rec['vlab']] or [np.zeros(0)])
    th_mean = np.array([th_[rec['id'] == i].mean() for i in range(N)])
    P(f"\n[IP 信息性] alpha_O = {cfg['alpha_O']:.2f}")
    P(f"        corr(n_i, mean theta_i) = {np.corrcoef(n, th_mean)[0,1]:+.3f}")
    if np.any(lab == 2):
        P(f"        非计划访视 theta 均值 - 计划访视 = "
          f"{th_[lab == 2].mean() - th_[lab == 1].mean():+.3f}")
        P(f"        非计划访视占比 {np.mean(lab == 2):.1%}")
    else:
        P("        无非计划访视 (lab==2 为空)")

    # --- 相关性结构 (对照 §20.4 iii)
    rho_n_tau = np.corrcoef(n, tau)[0, 1]
    rho_n_del = np.corrcoef(n, (rec['delta'] > 0).astype(float))[0, 1]
    rho_int_del = np.corrcoef(n / np.maximum(tau, 1e-6), (rec['delta'] > 0).astype(float))[0, 1]
    P(f"\n[相关结构]  crude n_i vs tau        rho = {rho_n_tau:+.3f}  (PBC +0.722)")
    P(f"        crude n_i vs 事件        rho = {rho_n_del:+.3f}  (PBC -0.276)")
    P(f"        观测强度 n_i/tau vs 事件  rho = {rho_int_del:+.3f}  (PBC +0.520)")

    # --- 波动结构
    om = rec['omega']
    P(f"\n[波动]  sd(omega_k) = {np.round(om.std(axis=0), 3)}   "
      f"共享占比 lam^2/(lam^2+delta^2) = {np.round(cfg['lam']**2/(cfg['lam']**2+cfg['delta']**2), 3)}")
    P(f"        corr(omega1,omega2) = {np.corrcoef(om.T)[0,1]:+.3f}   "
      f"corr(omega1,omega3) = {np.corrcoef(om.T)[0,2]:+.3f}   "
      f"corr(omega2,omega3) = {np.corrcoef(om.T)[1,2]:+.3f}")

    # --- P1 随机效应结构: (u0, v) 的真值协方差是否被生成器复现
    u0_, v_ = rec['u0'], rec['v']
    P(f"\n[P1 随机效应] sd(v_k) 实测 {np.round(v_.std(axis=0), 3)}   "
      f"真值 {np.round(cfg['sd_v'], 3)}")
    P(f"        corr(u0, v_k) 实测 "
      f"{np.round([np.corrcoef(u0_, v_[:, k])[0, 1] for k in range(K)], 3)}   "
      f"真值 {cfg['rho_v']:.2f}")
    cross = [np.corrcoef(v_[:, j], v_[:, k])[0, 1]
             for j in range(K) for k in range(j + 1, K)]
    P(f"        corr(v_j, v_k) 实测 {np.round(cross, 3)}   真值 0 (不同标志物独立)")
    rc = [np.corrcoef(u0_, om[:, k])[0, 1] for k in range(K)]
    P(f"        corr(u0, omega_k) 实测 {np.round(rc, 3)}   真值 0 (P1 与 P2 独立)")

    P("\n" + "=" * 78)
    return "\n".join(out), rec


if __name__ == "__main__":
    import sys, io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    # 2x2 场景 (alpha_O x pi1), 默认 N=312 主表样本量。
    jobs = [s1_config(), s2_config(), s3_config(), s4_config()]
    for cfg in jobs:
        rec = simulate(cfg)
        txt, _ = design_check(rec, cfg)
        print(txt)
        print()
    print("落盘: export_dataset(outdir, rec, cfg, tag)")
