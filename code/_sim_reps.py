# -*- coding: utf-8 -*-
"""逐重复的配对拟合: 同一数据集上 Lap-7 与 Marg-v 各拟一次。

配对 (paired) 是这里的要点: 两个后端的差别只在**同一个数据集**内部有意义,
跨数据集的均值差会被重复间的抽样波动淹没 (alpha_sigma 的 SE ~0.3, 而我们
要分辨的偏差是 0.3 量级)。

用法:
  python -u _sim_reps.py --dgp pilot --N 500 --reps 1-20 --jobs 4
  python -u _sim_reps.py --dgp s1    --N 500 --reps 1-8  --jobs 4
  python -u _sim_reps.py --dgp s1    --N 500 --reps 0-2  --model M3 --tag _M3

--model 只在 s1 上生效 (pilot 档自带 fix_kappa_CR, 是早期的 K 固定实验)。
默认 m1 = Spec(omega=True), 与既有归档逐位一致; M3 = 正文完整档
(2a 访视强度 + 2b 记录指示 + alpha_O), P=77 Q=8。

产出:
  _reps_<dgp>.npz     每个重复的 vhat、诊断量、真值
  _reps_<dgp>.txt     追加写的可读汇总
"""
import argparse
import os
import time

import numpy as np

def _parse_reps(s):
    """`--reps` 支持段与单点混写: "1-60"、"1,3,5"、"26,27,31,32,34-51"。

    2026-11-07: S4 分段跑之后, 补跑必须是"实际缺号"的集合, 不能再假定连续。
    """
    out = []
    for part in str(s).split(','):
        part = part.strip()
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-')
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


BACKENDS = ('lap', 'mv')
ASIG = ['alpha_sigma[0,0]', 'alpha_sigma[0,1]', 'alpha_sigma[0,2]',
        'alpha_sigma[1,0]']
# 覆盖率要用 SE; 顺序与 ASIG 一一对应 (flatten_params 的 alpha_sigma 就是
# nat_cov 的 alpha_sigD / alpha_sigT)。alpha_theta 两项只作辅助。
SE_NAMES = ('alpha_sigD[0]', 'alpha_sigD[1]', 'alpha_sigD[2]',
            'alpha_sigT[0]', 'alpha_theta[0]', 'alpha_theta[1]')


def _se_block(jf, lik, D, sp, v, tag):
    """BHHH 自然参数标准误 + 信息阵诊断 (2026-11-05 加)。

    方案 §4 的覆盖率与"成功构造区间的比例"都需要它。失败不抛错, 只记 nan,
    由汇总脚本按"区间构造失败"单独计数。
    """
    try:
        obj = jf.Objective(D, sp, safe=False, warm=True, lik=lik)
        obj.preset_scale(v, mode='forward', how='auto')
        S, _ = obj.scores(obj.to_w(v))
        names, C, rank, cond, ok = jf.nat_cov(lik, sp, v, S)
        se = dict(zip(names, np.sqrt(np.diag(C))))
        if getattr(sp, 'fix_alpha_sigT', None) is not None:
            # 固定的坐标是零 score 列, delta 法会给 SE=0 —— 那是假区间。
            # 该参数在受限模型里没有被估计, 区间一律记 nan (逐出覆盖率分母)。
            for nm in ('alpha_sigT', 'alpha_sigT[0]'):
                se[nm] = np.nan

        def look(k):
            # 标量参数在 nat_cov 里的名字可能不带 [0] 后缀, 两种都试
            if k in se:
                return se[k]
            base = k.split('[')[0]
            return se.get(base, np.nan)
        return {'se_' + tag: np.array([look(k) for k in SE_NAMES]),
                'rank_' + tag: int(rank), 'cond_' + tag: float(cond),
                'natok_' + tag: bool(ok), 'freedim_' + tag: _freedim(sp)}
    except Exception:
        return {'se_' + tag: np.full(len(SE_NAMES), np.nan),
                'rank_' + tag: -1, 'cond_' + tag: np.nan, 'natok_' + tag: False,
                'freedim_' + tag: _freedim(sp)}


def _freedim(sp):
    """自由参数个数 = pdim 减去被钉住的坐标 (零 score 列)。"""
    n = int(sp.pdim)
    if getattr(sp, 'fix_kappa_CR', None) is not None:
        n -= 1
    if getattr(sp, 'fix_alpha_sigT', None) is not None:
        n -= 1
    return n


# ---- 拟合协议 (2026-11-05): 盒约束 + BHHH 起步, 三个拟合共用 -------------
# 诊断见 `模拟研究_正式方案_20261105.md` §6.2: 旧协议在 S3/S4 上让 BFGS 在
# 初值处即因针尖坐标 (b20, 局部曲率 1.5e6) 的行搜索失败而停住 (nit=0), 或
# 漂到移植侧关联参数的单调似然边界 (alpha_sigT -> 39, ll -> +1411) 后崩掉。
from _boxobj import BoxObjective   # noqa: E402


def start_fit(jf, lik, D, sp, v0, niter=40, maxstep=5.0, gtol=1e-2, box_w=None):
    """盒约束下的 BHHH 起步。返回 (v_start, ll_start, 诊断 dict)。

    盒 = v0 ± 8 (见 `_boxobj`), 对三个拟合逐位相同。BHHH 用信息阵 I=S'S 作
    步长, 在 77 维、曲率跨 6 个量级的面上比 BFGS 的 H0=I 稳得多; 实测 S3/rep4
    153 s 把 ll 从 -242.95 抬到 -195.03, 而 polish1d 花 209 s 只到 -217.29。
    """
    ob = BoxObjective(D, sp, lik=lik, safe=False, warm=True)
    ob.scale = None
    ob.set_box(v0, w=box_w)
    try:
        ll0 = -ob.f(v0)
    except Exception:
        ll0 = np.nan
    try:
        r = jf.polish(ob, v0, niter=niter, maxstep=maxstep, gtol=gtol)
        return r['vhat'], float(r['loglik']), dict(ll0=ll0, ginf0=float(r['ginf']),
                                                  sat=bool(r['g_sat']))
    except Exception:
        return v0, float(ll0), dict(ll0=ll0, ginf0=np.nan, sat=False)


def box_hit(v, v0, sp, width=8.0, margin=0.5):
    """终点是否顶到盒子边界 (顶到 = 单调似然/不可识别, 该坐标的估计不可用)。

    2026-11-05: 宽度改为**逐坐标** (§9), 与 `BoxObjective.set_box` 一致。
    """
    from _boxobj import widths
    W_ = widths(sp, width)
    d = np.abs(np.asarray(v, float) - np.asarray(v0, float)) / W_
    j = int(np.argmax(d))
    return bool(d[j] >= 1.0 - margin / W_[j]), int(j), float(d[j] * W_[j])


def acc_gain(jf, D, sp, lik, v):
    """无惩罚目标上的 (ll, |g_w|inf, gain), 与 `_accept.endpoint` 同一口径。"""
    try:
        obj = jf.Objective(D, sp, safe=False, warm=True, lik=lik)
        obj.scale = None
        obj.preset_scale(v, mode='forward', how='auto')
        w = obj.to_w(v)
        ll = -float(obj.f(w))
        S, g = obj.scores(w)
        S = np.asarray(S, float)
        sc = obj.scale if obj.scale is not None else np.ones_like(np.asarray(v))
        gw = np.asarray(g, float) * sc
        Sw = S * sc
        Ip = np.linalg.pinv(Sw.T @ Sw, rcond=1e-10)
        return ll, float(np.abs(gw).max()), float(0.5 * gw @ Ip @ gw)
    except Exception:
        return np.nan, np.nan, np.inf


def fit_polish_restart(jf, D, sp, lik, v0, r, maxiter, rounds=1, niter=10,
                       gain_thr=0.05, pmaxiter=50, budget=900.0, box_w=None):
    """BFGS 提前返回后接 BHHH 打分 + 再 BFGS, 直到无惩罚 gain <= 阈值。

    2026-11-05 发现: 一部分重复的 BFGS 在 nit=3--21 就交回 (success=False),
    而**无惩罚**目标上还有 15--120 nat 可提升。单纯从终点重开 BFGS 走不动,
    因为 H0=I 在这类针尖坐标上仍会立刻 line-search 失败; 换成以个体 score
    外积阵 S'S 为步长的 Fisher scoring (`jf.polish`) 一步就抬 235 nat,
    再接 BFGS 即到 gain=0。这正是 PBC 拟合用的做法。
    三个拟合走同一段代码, 公平性不受影响; gain 已达标时不产生额外开销。
    """
    v = np.asarray(r['vhat'], float)
    ll, _, gain = acc_gain(jf, D, sp, lik, v)
    t0 = time.time()
    for _ in range(rounds):
        if not np.isfinite(gain) or gain <= gain_thr:
            break
        # **硬上限 (2026-11-06)**: 不加限制时, 对照模型的救援在 24 路满载下
        # 单个拟合跑了 24000 s (BHHH 20 步 + BFGS 200 迭代各两轮)。救援只是
        # 搜索手段, 性价比必须封顶: 每轮 BFGS 至多 50 次迭代、BHHH 至多 10 步,
        # 整段救援最多 900 s 墙钟; 超时就保留当时最好的点。
        if time.time() - t0 > budget:
            break
        try:
            ob = BoxObjective(D, sp, lik=lik, safe=True, warm=True)
            ob.set_box(v0, w=box_w)
            ob.scale = None
            ob.preset_scale(v, mode='forward', how='auto')
            pr = jf.polish(ob, v, niter=niter, maxstep=5.0, verbose=False)
            ob2 = BoxObjective(D, sp, lik=lik, safe=True, warm=True)
            ob2.set_box(v0, w=box_w)
            r2 = jf.fit(D, sp, np.asarray(pr['vhat'], float),
                        maxiter=min(int(maxiter), pmaxiter), gtol=1e-4,
                        method='BFGS', gmode='forward', gh=1e-7, lik=lik,
                        obj=ob2, verbose=False)
        except Exception:
            break
        v2 = np.asarray(r2['vhat'], float)
        ll2, _, gain2 = acc_gain(jf, D, sp, lik, v2)
        if not np.isfinite(ll2) or ll2 <= ll + 1e-8:
            break
        r2['polish_rounds'] = r.get('polish_rounds', 0) + 1
        r, v, ll, gain = r2, v2, ll2, gain2
    return r

# s1 下可选的估计档。M1 = 基本 (只 P1+P2+P4), M3 = 正文完整档 (再加 2a+2b)。
# M3d = M3 + diag_v, 即把 Sigma 的 v 块约束成边际对角 —— 与 PBC 经验分析所用
# 的 make_spec(diag_v=True) 逐项对齐。S1 的 DGP 里 v_ik 本来就跨标志物独立,
# 故这个约束为真, 只是把 12 个真值为 0 的协方差从估计里去掉。
MODELS = {'m1': dict(omega=True),
          'm1k': dict(omega=True),          # 同 m1, 但 kappa_CR 钉在真值 (build 里填)
          'M3': dict(omega=True, ip=True, alpha_O=True, io=True),
          'M3d': dict(omega=True, ip=True, alpha_O=True, io=True, diag_v=True),
          # 正式方案 (2026-11-05) 的两档, 均把 kappa_CR 钉在真值 (=0.25, 与
          # PBC 的 fix_kappa_CR 同口径), Sigma_b 自由 (不分块对角)。
          'M3k': dict(omega=True, ip=True, alpha_O=True, io=True),
          # 对照: 关闭式 (6) 的 alpha_O 通道, 其余与 M3k 相同。
          'M3c': dict(omega=True, ip=True, alpha_O=False, io=True),
          'M2': dict(palma=True)}           # Palma 2026 的 JM-WIV, 另一套似然


def build(dgp, N, rep, au=0.70, model='m1', asigD1=None, aU=None,
          asigT=0.0, fix_asigT=True):
    """返回 (D, sp, cfg, mod): mod 是 lik 模块 (jmlik 或 m2lik_palma)。

    M2 不是 jmlik 的简化档, 而是另一套纵向参数化 (标志物各自的 b0+b1 t+b2 t^2
    + u + w t, 尺度 s0+s1 t+v), 所以它自带 unpack/params_from_truth。
    """
    import jmlik as jl
    if dgp == 'pilot':
        from _pilot_kcr import build as build_pilot
        rec, cfg = build_pilot(rep, N, [1.0, 0.6, 0.8], au, 0.10)
        D = jl.prep_flat(rec)
        sp = jl.Spec(omega=True, fix_kappa_CR=0.10)
        return D, sp, cfg, jl
    from simdgp import scen_config, simulate
    from _pilot_kcr import seed_of
    cfg = scen_config(dgp.upper(), N=N, seed=seed_of(rep))
    if aU is not None:
        # 密度档: 非计划访视强度 a_U (S1 的默认值是 0.10)。
        cfg['a_U'] = float(aU)
    if asigD1 is not None:
        # 正式方案 S4: 只把 alpha_sigma,D,1 由 0.30 拨到 0, 其余真值不动。
        cfg['alpha_sigD'] = np.array([float(asigD1), cfg['alpha_sigD'][1],
                                      cfg['alpha_sigD'][2]])
    # 移植侧波动关联 (2026-11-05)。四个主场景的生成端统一取 0: 只有约 23 例
    # 移植, 该参数在似然上单调不可估, 试跑触边率约 40%。真值非零的原设定
    # (0.20) 留作敏感性场景, 检验"真有关联却被固定为 0"对死亡侧估计的影响。
    cfg['alpha_sigT'] = float(asigT)
    D = jl.prep_flat(simulate(cfg))
    if model == 'M2':
        import m2lik_palma as m2
        return D, m2.M2, cfg, m2
    kw = dict(MODELS[model])
    if kw.get('io'):
        # 记录子模型只对标志物 3 估计 (2026-11-05 用户决定)。
        # 标志物 1、2 的记录率 99.91% (生成端 pi0=7.0), 每个重复只有 1--2 个
        # 缺失点, P3b 的水平参数是单调的, 试跑中触边率 60--80% 且几乎全部落在
        # 这两个标志物的 pi0/pi1 上。标志物 3 (血小板) 缺失率约 12.8%, 可估,
        # 且与 PBC 经验分析的 io_ks=[2] 同口径。
        # 注意: 这是**只控制哪些标志物进入 P3b**, 标志物 1、2 的实际缺失掩码
        # 保留, 已记录的访视仍进纵向似然、缺失处仍按缺失处理。
        kw['io_ks'] = (2,)
    if model in ('m1k', 'M3k', 'M3c'):
        # kappa_CR 在 S1 上与其他参数共线, 剖面虽尖但联合估计会滑到边界
        # (_kcr_profile.py 的诊断)。钉在真值, 与经验分析的 fix_kappa_CR 同口径。
        kw['fix_kappa_CR'] = float(cfg['kappa_CR'])
        if fix_asigT:
            kw['fix_alpha_sigT'] = 0.0
    return D, jl.Spec(**kw), cfg, jl


def one(job):
    rep, dgp, N, au, maxiter, model = job[:6]
    asigD1 = job[6] if len(job) > 6 else None
    control = bool(job[7]) if len(job) > 7 else False
    aU = job[8] if len(job) > 8 else None
    asigT = job[9] if len(job) > 9 else 0.0
    fix_asigT = bool(job[10]) if len(job) > 10 else True
    init = job[11] if len(job) > 11 else 'data'
    import jmlik as jl
    import jmlik_mv as jmv
    import jmfit as jf
    from _init_data import init_params

    t0 = time.time()
    try:
        D, sp, cfg, mod = build(dgp, N, rep, au, model, asigD1, aU,
                                asigT, fix_asigT)
    except Exception as e:
        return dict(rep=rep, ok=False, err='%s: %s' % (type(e).__name__, e))
    # 真值与初值分开取 (2026-11-05, 方案 §9): 正式重复用**只读数据**的初值
    # (_init_data.init_params), 真值初值只留给故障诊断 (--init truth)。
    vt = mod.params_from_truth(cfg, sp)
    truth = jf.flatten_params(mod.unpack(vt, sp))
    v0 = init_params(D, sp) if init == 'data' else vt
    out = dict(rep=rep, ok=True, truth=np.array([truth.get(k, np.nan) for k in ASIG]),
               truth_all=truth, sec=0.0, nfev=0, ginf=0.0)
    # M2 只有一条路 (m2lik_palma), 没有 v 边际化后端。
    pairs = (('m2', mod),) if model == 'M2' else tuple(zip(BACKENDS, (jl, jmv)))
    for tag, lik in pairs:
        t = time.time()
        # **2026-11-02**: 优化途中 P4 的 exp(mx) (jmlik.py:859) 可能溢出, 使
        # M = dv*cj - ecj*Aint 变成 -inf, M - mx 变成 nan, Hessian 里出现 nan,
        # _negdef 的 eigh 抛 "Eigenvalues did not converge"。实测 S1/rep3 就这样
        # 整只失败。第一次照旧用原初值 (既有归档逐位不变); 失败后**换抖动初值
        # 并开 safe 兜底**重试至多 2 次, 仍失败才判 ok=False。
        r, obj, last, att_used = None, None, None, 0
        # **2026-11-05 协议**: 盒约束 (±8) 下的 BHHH 起步, 再用同一个盒子做
        # BFGS。v0 处的 BFGS 在针尖坐标上根本走不动 (nit=0), 短步 BHHH 则
        # 153 s 抬 48 nat。三个拟合逐位同一套。
        vs0, ll_s, d0 = start_fit(jf, lik, D, sp, v0)
        out['ll0_' + tag] = d0['ll0']
        out['lls_' + tag] = ll_s
        out['sats_' + tag] = d0['sat']
        for att in range(3):
            obj = BoxObjective(D, sp, lik=lik, safe=True, warm=True)
            obj.set_box(v0)
            v_start = (vs0 if att == 0
                       else jf._jitter(vs0, 20261102 + rep, att, frac=0.15))
            try:
                r = jf.fit(D, sp, v_start, maxiter=maxiter, gtol=1e-4,
                           method='BFGS', gmode='forward', gh=1e-7, lik=lik,
                           obj=obj, verbose=False)
                att_used = att
                break
            except Exception as e:
                last = e
        if r is None:
            out['ok'] = False
            out['err'] = '%s: %s' % (type(last).__name__, str(last)[:140])
            return out
        # 提前返回时接 BHHH 打分, 见 fit_polish_restart 的说明
        r = fit_polish_restart(jf, D, sp, lik, v0, r, maxiter)
        if r.get('polish_rounds'):
            out['rst_' + tag] = int(r['polish_rounds'])
        if att_used > 0:
            out['retry_' + tag] = att_used
        try:
            fp = jf.flatten_params(mod.unpack(r['vhat'], sp))
            out['v_' + tag] = r['vhat']
            out['e_' + tag] = np.array([fp.get(k, np.nan) for k in ASIG])
            out['p_' + tag] = fp          # 全参数表, 供 --full 汇总
            out['nfev_' + tag] = r['nfev']
            out['ginf_' + tag] = r['grad_inf']
            # v 空间的同一量: 方案 §5 的失败规则写的是 |g_w|inf, 但设计上的
            # 量化口径 v 空间更可比 (尺度由 preset_scale 决定), 两个都存。
            out['ginv_' + tag] = r.get('grad_inf_v', np.nan)
            out['step_' + tag] = r.get('step_inf', np.nan)
            out['ll_' + tag] = r['loglik']
            # |g| 大不等于没到顶: 曲率大的方向上 |g| 可以很大而可提升量只有
            # 1e-2。gain_pred = 0.5 g'Hinv g 是"还能提升多少 ll"的一阶预测,
            # 判收敛要看它 (配合 success)。
            out['gain_' + tag] = r.get('gain_pred', np.nan)
            out['nit_' + tag] = r.get('nit', -1)
            out['succ_' + tag] = bool(r.get('success', False))
            hb, ib, db = box_hit(r['vhat'], v0, sp)
            out['hbox_' + tag] = hb
            out['ibox_' + tag] = ib
            out['dbox_' + tag] = db
            # 覆盖率要 SE; 与 sec_ 一起计时, 便于核算"区间构造"的成本。
            out.update(_se_block(jf, lik, D, sp, r['vhat'], tag))
            # 该档是否固定了 alpha_sigT (汇总端据此把它逐出区间判定与覆盖率)
            out['fxa_' + tag] = bool(
                getattr(sp, 'fix_alpha_sigT', None) is not None)
        except Exception as e:
            out['ok'] = False
            out['err'] = '%s: %s' % (type(e).__name__, str(e)[:140])
            return out
        out['sec_' + tag] = time.time() - t
    # ---- 正式方案的第 3 种拟合: 关闭 alpha_O 的对照模型 + Marg-v
    # (2026-11-05) 与第 2 种在同一份数据上配对, 回答"显式建模信息性访视值多少"。
    if control and model in ('M3k', 'M3c'):
        t = time.time()
        kwc = dict(MODELS['M3c'], fix_kappa_CR=float(cfg['kappa_CR']),
                   io_ks=(2,))
        if fix_asigT:
            kwc['fix_alpha_sigT'] = 0.0
        sp_c = jl.Spec(**kwc)
        v0c = (init_params(D, sp_c) if init == 'data'
               else jl.params_from_truth(cfg, sp_c))
        r = None
        vs0c, ll_sc, d0c = start_fit(jf, jmv, D, sp_c, v0c)
        out['ll0_ctl'] = d0c['ll0']
        out['lls_ctl'] = ll_sc
        out['sats_ctl'] = d0c['sat']
        for att in range(3):
            vs = (vs0c if att == 0
                  else jf._jitter(vs0c.copy(), 20261105 + rep, att, frac=0.15))
            obc = BoxObjective(D, sp_c, lik=jmv, safe=True, warm=True)
            obc.set_box(v0c)
            try:
                r = jf.fit(D, sp_c, vs, maxiter=maxiter, gtol=1e-4,
                           method='BFGS', gmode='forward', gh=1e-7, lik=jmv,
                           obj=obc, verbose=False)
                break
            except Exception:
                r = None
        if r is None:
            out['ok'] = False
            out['err'] = '对照模型 (M3c) 拟合失败'
            return out
        r = fit_polish_restart(jf, D, sp_c, jmv, v0c, r, maxiter)
        if r.get('polish_rounds'):
            out['rst_ctl'] = int(r['polish_rounds'])
        fp = jf.flatten_params(jl.unpack(r['vhat'], sp_c))
        out['v_ctl'] = r['vhat']
        out['e_ctl'] = np.array([fp.get(k, np.nan) for k in ASIG])
        out['p_ctl'] = fp
        out['nfev_ctl'] = r['nfev']
        out['ginf_ctl'] = r['grad_inf']
        out['ginv_ctl'] = r.get('grad_inf_v', np.nan)
        out['step_ctl'] = r.get('step_inf', np.nan)
        out['ll_ctl'] = r['loglik']
        out['gain_ctl'] = r.get('gain_pred', np.nan)
        out['nit_ctl'] = r.get('nit', -1)
        out['succ_ctl'] = bool(r.get('success', False))
        hb, ib, db = box_hit(r['vhat'], v0c, sp_c)
        out['hbox_ctl'] = hb
        out['ibox_ctl'] = ib
        out['dbox_ctl'] = db
        out.update(_se_block(jf, jmv, D, sp_c, r['vhat'], 'ctl'))
        out['fxa_ctl'] = bool(
            getattr(sp_c, 'fix_alpha_sigT', None) is not None)
        out['sec_ctl'] = time.time() - t
    out['sec'] = time.time() - t0
    return out


def _dump(stem, res):
    """把已完成的结果写成 npz (2026-11-05: 每完成一个重复就写一次)。"""
    keys = set()
    for r in res:
        keys |= set(r.keys())
    # 'rep' 必须落盘: 验收脚本要按重复号重建同一份数据 (2026-11-05)。
    np.savez(stem + '.npz', allow_pickle=True,
             **{k: np.array([r.get(k) for r in res])
                for k in sorted(keys - {'ok', 'err'})})


def _tags(ok):
    """归档里实际存在的后端标签: 通常是 ('lap','mv'), M2 只有 ('m2',)。"""
    return tuple(t for t in ('lap', 'mv', 'm2') if ok and ('e_' + t) in ok[0])


def fmt_full(res, tags=None):
    """全固定参数表: 真值 / 各后端的均值与偏差 / 配对差 (第一个减第二个) 的 t 值。

    配对 t 是本设计的关键统计量: 两后端跑在**同一份数据**上, 差值把重复间的
    抽样波动消掉, 因此 R=20 就足以判定"谁偏、偏多少"。
    """
    ok = [r for r in res if r['ok']]
    tags = tags or _tags(ok)
    if len(ok) < 2:
        return ''
    keys = sorted(ok[0]['truth_all'])
    tr = ok[0]['truth_all']
    T = np.array([tr.get(k, np.nan) for k in keys])
    M = {t: np.array([[r['p_' + t].get(k, np.nan) for k in keys] for r in ok])
         for t in tags}
    R = len(ok)
    tt = np.full(len(keys), np.nan)
    if len(tags) >= 2:
        Dd = M[tags[0]] - M[tags[1]]
        sd = Dd.std(axis=0, ddof=1)
        tt = np.where(sd > 1e-12, Dd.mean(axis=0) / (sd / np.sqrt(R)), np.nan)
    head = '  %-20s %9s' % ('参数', '真值')
    for t in tags:
        head += ' %9s %9s' % (t + '均值', t + '偏差')
    head += ' %7s %8s' % ('配对t', 'R')
    lines = ['', head]
    for j, k in enumerate(keys):
        ln = '  %-20s %9.4f' % (k, T[j])
        for t in tags:
            ln += ' %9.4f %+9.4f' % (np.nanmean(M[t][:, j]),
                                     np.nanmean(M[t][:, j]) - T[j])
        ln += ' %7.2f %8d' % (tt[j], R)
        lines.append(ln)
    return '\n'.join(lines)


def fmt(res, dgp, full=False):
    ok = [r for r in res if r['ok']]
    tags = _tags(ok)
    lines = ['', 'dgp=%s  reps=%d' % (dgp, len(res))]
    lines.append('  %3s %8s | %s'
                 % ('rep', ' '.join('sec_' + t for t in tags),
                    ' | '.join(' '.join('%-6s%d' % (t.upper(), i)
                                        for i in range(len(ASIG)))
                               for t in tags)))
    for r in res:
        if not r['ok']:
            lines.append('  %3d  失败: %s' % (r['rep'], r.get('err', '')))
            continue
        lines.append('  %3d %8s | %s'
                     % (r['rep'], ' '.join('%8.0f' % r.get('sec_' + t, np.nan)
                                           for t in tags),
                        ' | '.join(' '.join('%8.3f' % x for x in r['e_' + t])
                                   for t in tags)))
    if len(ok) > 1:
        tr = ok[0]['truth']
        lines.append('')
        head = '  %-8s %8s' % ('', '真值')
        for t in tags:
            head += ' %8s %8s %8s' % (t + '均值', t + '偏差', t + '/前')
        lines.append(head)
        for j in range(len(ASIG)):
            mv = {t: np.nanmean([r['e_' + t][j] for r in ok]) for t in tags}
            base = mv[tags[0]] - tr[j] if tags else np.nan
            ln = '  %-8s %8.3f' % (ASIG[j], tr[j])
            for t in tags:
                bl = mv[t] - tr[j]
                ln += ' %8.3f %+8.3f %8.2f' % (
                    mv[t], bl, (bl / base) if abs(base) > 1e-12 else np.nan)
            lines.append(ln)
        for lab, key, agg in (('均值 |g_w|inf', 'ginf_', np.mean),
                              ('中位 gain_pred', 'gain_', np.median),
                              ('均值 nfev', 'nfev_', np.mean)):
            lines.append('  %-14s %s' % (lab, '   '.join(
                '%s %.3g' % (t.upper(), agg([r.get(key + t, np.nan) for r in ok]))
                for t in tags)))
        lines.append('  %-14s %s' % ('收敛 (success) ', '   '.join(
            '%s %d/%d' % (t.upper(), sum(bool(r.get('succ_' + t)) for r in ok),
                          len(ok)) for t in tags)))
    if full:
        lines.append(fmt_full(res, tags))
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dgp', default='pilot',
                    choices=('s1', 's2', 's3', 's4',
                             's1c', 's2c', 's3c', 's4c',
                             's5c', 's6c', 's7c', 'pilot'),
                    help='s1-s4 为 2x2 场景开关 (alpha_O, pi1), 其余真值不变;'
                         ' 加 c 后缀 = theta 与 omega 相关 (rho_uw != 0)')
    ap.add_argument('--model', default='m1', choices=tuple(MODELS),
                    help='s1 的估计档; m1 为默认 (与既有归档一致)')
    ap.add_argument('--N', type=int, default=500)
    ap.add_argument('--au', type=float, default=0.70, help='非计划访视强度 (密度档)')
    ap.add_argument('--reps', default='1-8',
                    help='重复号, 支持段与单点混写: "1-60"、"1,3,5"、'
                         '"26,27,31,32,34-51"')
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--tag', default='', help='输出文件名后缀, 区分密度/样本量档')
    ap.add_argument('--maxiter', type=int, default=200,
                    help='BFGS 迭代上限。稀疏档 Lap-7 在 200 处撞顶而未收敛,'
                         ' 解不变但 |g| 报成 54; 报数时应取 400')
    ap.add_argument('--full', action='store_true', help='打印全参数表与配对 t')
    ap.add_argument('--asigD1', type=float, default=None,
                    help='把 alpha_sigma,D,1 的真值改成这个数 (正式方案 S4 用 0)')
    ap.add_argument('--control', action='store_true',
                    help='再加上"关闭 alpha_O 的对照模型 + Marg-v"这第三种拟合')
    ap.add_argument('--aU', type=float, default=None,
                    help='覆盖非计划访视强度 a_U (密度档; S1 默认 0.10)')
    ap.add_argument('--asigT', type=float, default=0.0,
                    help='移植侧波动关联的真值 (2026-11-05 起主场景为 0; '
                         '敏感性场景用 0.20 即原设定)')
    ap.add_argument('--free-asigT', action='store_true',
                    help='估计端不固定 alpha_sigT (默认固定为 0, 见方案 §9.3)')
    ap.add_argument('--init', default='data', choices=('data', 'truth'),
                    help='初值规则: data = _init_data 的纯数据矩估计 (正式重复);'
                         ' truth = 真值初值 (仅故障诊断)')
    a = ap.parse_args()
    if a.control and a.model not in ('M3k', 'M3c'):
        # 2026-11-06 教训: 正式批第一次启动漏了 --model M3k, 默认走 m1,
        # `--control` 被静默忽略, 8 小时算出一批 P=63 的错误归档。
        raise SystemExit('--control 只在 model ∈ {M3k, M3c} 时生效, 当前 model=%s'
                         % a.model)
    reps = _parse_reps(a.reps)

    # 每个 worker 单线程 BLAS: 24 核上开 10 个进程时, 默认的多线程 BLAS
    # 会互相抢核, 总吞吐反而下降。
    for v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ.setdefault(v, '1')

    jobs = [(r, a.dgp, a.N, a.au, a.maxiter, a.model, a.asigD1, a.control, a.aU,
             a.asigT, not a.free_asigT, a.init)
            for r in reps]
    if a.model != 'm1' and not a.tag:
        # 防止 M3 覆盖 m1 的既有归档
        a.tag = '_' + a.model
    stem = '_reps_%s%s' % (a.dgp, a.tag)
    t0 = time.time()
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.Pool(a.jobs) as pool:
            res = []
            for k, r in enumerate(pool.imap_unordered(one, jobs), 1):
                res.append(r)
                _dump(stem, res)     # 增量落盘: 长跑中途崩掉不丢已完成的部分
                print('  完成 %d/%d  rep=%d  %.0fs'
                      % (k, len(jobs), r['rep'], time.time() - t0), flush=True)
    else:
        res = []
        for k, j in enumerate(jobs, 1):
            r = one(j)
            res.append(r)
            _dump(stem, res)
            print('  完成 %d/%d  rep=%d  %.0fs'
                  % (k, len(jobs), r['rep'], time.time() - t0), flush=True)
    res.sort(key=lambda r: r['rep'])

    if a.model != 'm1' and not a.tag:
        # 防止 M3 覆盖 m1 的既有归档
        a.tag = '_' + a.model
    txt = fmt(res, '%s/%s au=%.2f N=%d' % (a.dgp, a.model, a.au, a.N), full=a.full)
    print(txt)
    with open(stem + '.txt', 'a', encoding='utf-8') as f:
        f.write(txt + '\n')
    _dump(stem, res)
    print('\n总用时 %.0f s' % (time.time() - t0))
    # ASCII 完成标记: 等待任务只认 exit code + 本行 + 归档核对, 不再 grep 中文
    print('[DONE] npz=%s.npz reps=%d jobs=%d sec=%.0f'
          % (stem, len(res), a.jobs, time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
