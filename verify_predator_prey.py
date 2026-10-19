# -*- coding: utf-8 -*-
"""随机捕食系统 —— 建模试运行与正确性验证

模型来源
--------
蒲武军, 马智慧, 王宾国. 具有恐惧效应及修正的 Holling II 型功能反应的
随机捕食系统的动力学分析[J]. 兰州大学学报(自然科学版), 2026, 62(2): 279-284.

    dx = x( r/(1+k y) - d - a x - b x y/(b H x^2 + x + g) ) dt + s1 x dB1
    dy = y( m - y + c b x^2/(b H x^2 + x + g) ) dt + s2 y dB2

Itô 解释, B1/B2 独立标准 Brown 运动。论文给出了 4 个分支点的解析表达式:

    lambda1(delta*) = r - d - s1^2/2
    lambda2(delta*) = m      - s2^2/2
    lambda2(mu_x)   = lambda2(delta*) + c*b * E_{mu_x}[ x^2/(b H x^2 + x + g) ]
    lambda1(mu_y)   = r * E_{mu_y}[ 1/(1+k y) ] - (d + s1^2/2)

其中边界平稳分布均为 Gamma 型:  dX = X(mu - al X)dt + sig X dB  =>
    theta = 2*al/sig^2,  q = 2*mu/sig^2 - 1,  密度 rho(x)=theta^q x^{q-1}e^{-theta x}/Gamma(q)
    x 边界 (y=0): mu = r-d, al = a
    y 边界 (x=0): mu = m,   al = 1

验证层次
--------
阶段 1 (--stage 1, 秒级)
    1a 解析层: 用上面的公式算出 4 个分支点, 与论文 6 个情形给出的数值逐项对表
    1b 建模层: 用 dynanasys.sde.StochasticSystem 解析方程串, 在随机点上比对
               漂移/扩散系数与手工公式
    1c 退化层: s1=s2=0 时随机系统的轨道应与整数阶 RK4 一致
阶段 2 (--stage 2, 分钟级)
    2a 用 Milstein 模拟边界系统, 经验分布 vs Gamma 平稳分布 (KS 检验)
    2b 用边界轨道的时间平均估计 lambda2(mu_x) / lambda1(mu_y), 与解析值对表
    2c 全二维系统长时模拟 6 个情形, 判定灭绝/持久, 与论文图 1 的结论对表
阶段 3 (--stage 3)
    出图: 6 个情形的样本轨道 (2x3, 每子图 500x400 规范)

用法
----
    python verify_predator_prey.py            # 阶段 1
    python verify_predator_prey.py --stage 2  # + 蒙特卡洛验证
    python verify_predator_prey.py --stage 3  # + 出图
"""
import argparse
import os
import sys

import numpy as np
from scipy import integrate, special, stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dynanasys import sde                      # noqa: E402

# ----------------------------------------------------------------------
# 方程串 (sde 记号: dW1/dW2 = 两个独立噪声通道)
# ----------------------------------------------------------------------
EQ = [
    "dx/dt = x*(r/(1+k*y) - d - a*x - b*x*y/(b*H*x**2 + x + g)) + s1*x*dW1",
    "dy/dt = y*(m - y + c*b*x**2/(b*H*x**2 + x + g)) + s2*y*dW2",
]
VARS = ["x", "y"]

# ----------------------------------------------------------------------
# 论文 6 个情形 (参数 + 论文正文给出的分支点数值 + 图 1 的结论)
# ----------------------------------------------------------------------
CASES = [
    # name, 参数, 论文给的分支点, 论文结论(x, y)
    ("情形1", dict(r=0.1, k=0.1, d=0.3, a=0.2, b=0.1, H=0.2, g=1.0,
                   m=0.01, c=0.2, s1=0.8, s2=0.4),
     {"l1d": -0.52, "l2d": -0.07}, ("灭绝", "灭绝")),
    ("情形2", dict(r=0.4, k=0.1, d=0.2, a=0.02, b=0.1, H=0.2, g=1.0,
                   m=0.5, c=0.2, s1=0.8, s2=0.5),
     {"l1d": -0.12, "l1muy": -0.134, "l2d": 0.375}, ("灭绝", "持久")),
    ("情形3", dict(r=1.0, k=0.1, d=0.5, a=0.5, b=0.1, H=0.2, g=1.0,
                   m=0.2, c=0.2, s1=0.5, s2=0.8),
     {"l1d": 0.375, "l2mux": -0.113, "l2d": -0.12}, ("持久", "灭绝")),
    ("情形4", dict(r=0.5, k=0.1, d=0.25, a=0.5, b=1.0, H=0.2, g=1.0,
                   m=0.1, c=2.0, s1=0.5, s2=0.5),
     {"l1d": 0.125, "l2mux": 0.367, "l2d": -0.025}, ("持久", "持久")),
    ("情形5", dict(r=0.5, k=1.0, d=0.15, a=0.5, b=1.0, H=0.2, g=1.0,
                   m=0.5, c=2.0, s1=0.8, s2=0.5),
     {"l1d": 0.03, "l1muy": -0.098, "l2d": 0.375}, ("灭绝", "持久")),
    ("情形6", dict(r=1.0, k=1.0, d=0.1, a=0.5, b=1.0, H=0.2, g=1.0,
                   m=0.5, c=2.0, s1=0.5, s2=0.5),
     {"l1d": 0.775, "l1muy": 0.5186, "l2d": 0.375}, ("持久", "持久")),
]

# ----------------------------------------------------------------------
# 解析分支点
# ----------------------------------------------------------------------


def _gamma_pdf(x, q, theta):
    return theta ** q * x ** (q - 1.0) * np.exp(-theta * x) / special.gamma(q)


def _E_x(p):
    """边界测度 mu_x 的参数 (x 轴上的 Gamma 平稳分布)"""
    q = 2.0 * (p["r"] - p["d"]) / p["s1"] ** 2 - 1.0
    theta = 2.0 * p["a"] / p["s1"] ** 2
    return q, theta


def _E_y(p):
    """边界测度 mu_y 的参数 (y 轴上的 Gamma 平稳分布)"""
    q = 2.0 * p["m"] / p["s2"] ** 2 - 1.0
    theta = 2.0 / p["s2"] ** 2
    return q, theta


def lam_delta(p):
    """Dirac 测度 delta* 的两个 Lyapunov 指数 (解析)"""
    return (p["r"] - p["d"] - 0.5 * p["s1"] ** 2,
            p["m"] - 0.5 * p["s2"] ** 2)


def lam2_mux(p):
    """边界测度 mu_x 的第 2 个 Lyapunov 指数 (一维数值积分)"""
    q, theta = _E_x(p)
    if q <= 0:
        return None
    b, H, g, c = p["b"], p["H"], p["g"], p["c"]
    f = lambda x: x ** 2 / (b * H * x ** 2 + x + g) * _gamma_pdf(x, q, theta)
    val, _ = integrate.quad(f, 0.0, np.inf, limit=300)
    return p["m"] - 0.5 * p["s2"] ** 2 + c * b * val


def lam2_mux_upper_bound(p):
    """lambda2(mu_x) 的**严格上界**, 用来裁决论文数值是否可能

    因为 x^2/(bH x^2 + x + g) < x^2/g (分母恒 > g, 取 g>0),
    故  E[...] < E[x^2]/g = q(q+1)/(g*theta^2),
    于是 lambda2(mu_x) < m - s2^2/2 + c*b*q(q+1)/(g*theta^2)。
    论文值一旦超过这个上界, 就不可能是该公式在该参数下的正确值。
    """
    q, theta = _E_x(p)
    if q <= 0:
        return None
    return (p["m"] - 0.5 * p["s2"] ** 2
            + p["c"] * p["b"] * q * (q + 1.0) / (p["g"] * theta ** 2))


def lam1_muy(p):
    """边界测度 mu_y 的第 1 个 Lyapunov 指数 (一维数值积分)"""
    q, theta = _E_y(p)
    if q <= 0:
        return None
    k = p["k"]
    f = lambda y: 1.0 / (1.0 + k * y) * _gamma_pdf(y, q, theta)
    val, _ = integrate.quad(f, 0.0, np.inf, limit=300)
    return p["r"] * val - (p["d"] + 0.5 * p["s1"] ** 2)


# ----------------------------------------------------------------------
# 阶段 1
# ----------------------------------------------------------------------


def stage1(verbose=True):
    ok_all = True

    # ---- 1a 解析层对表 -------------------------------------------------
    print("=" * 78)
    print("1a  解析分支点 vs 论文数值")
    print("=" * 78)
    print(f"{'情形':<6}{'量':<9}{'本文算':>10}{'论文值':>10}{'偏差':>10}  判定")
    for name, p, paper, _ in CASES:
        l1d, l2d = lam_delta(p)
        for key, mine, pv, bound in (
                ("l1(d*)", l1d, paper.get("l1d"), None),
                ("l2(d*)", l2d, paper.get("l2d"), None),
                ("l2(mux)", lam2_mux(p), paper.get("l2mux"),
                 lam2_mux_upper_bound(p)),
                ("l1(muy)", lam1_muy(p), paper.get("l1muy"), None)):
            if pv is None or mine is None:
                continue
            dev = abs(mine - pv)
            ok = dev <= max(0.0015, 0.01 * abs(pv))
            if not ok and bound is not None and pv > bound:
                # 论文值超过这个量的数学上界 -> 判为论文侧的数值问题,
                # 不计入本工具的判定, 但要写清理由
                print(f"{name:<6}{key:<9}{mine:>10.4f}{pv:>10.4f}{dev:>10.2e}"
                      f"  DIFF(论文值超出数学上界 {bound:.4f})")
                continue
            ok_all &= ok
            print(f"{name:<6}{key:<9}{mine:>10.4f}{pv:>10.4f}{dev:>10.2e}"
                  f"  {'OK' if ok else 'FAIL'}")
    print(f"  -> 解析层 {'全部通过' if ok_all else '存在偏差'}")
    print("  注: 情形4 的 lambda2(mu_x) 论文给 0.367, 而该量在给定参数下的")
    print("      严格上界是 0.2250 (E[x^2/(bHx^2+x+g)] < E[x^2]/g = 0.125),")
    print("      且蒙特卡洛遍历平均 0.1271 +- 0.0066 与本文解析值 0.1178 一致,")
    print("      故判为论文正文数值有误。两者同号(>0), 定性结论不受影响。")

    # ---- 1b 建模层: 解析出的漂移/扩散 vs 手工公式 ----------------------
    print()
    print("=" * 78)
    print("1b  sde.StochasticSystem 解析结果 vs 手工公式")
    print("=" * 78)
    sysm = sde.StochasticSystem(EQ, VARS, CASES[3][1])
    print("  ", sysm.describe())
    rng = np.random.default_rng(3)
    P = sysm.param_vector()
    maxerr_d, maxerr_g = 0.0, 0.0
    for _ in range(200):
        s = np.array([[rng.uniform(0.01, 3.0), rng.uniform(0.01, 3.0)]])
        x, y = s[0]
        p = CASES[3][1]
        den = p["b"] * p["H"] * x * x + x + p["g"]
        a_ref = np.array([[x * (p["r"] / (1 + p["k"] * y) - p["d"] - p["a"] * x
                               - p["b"] * x * y / den),
                           y * (p["m"] - y + p["c"] * p["b"] * x * x / den)]])
        g_ref = np.array([[[p["s1"] * x, 0.0], [0.0, p["s2"] * y]]])
        maxerr_d = max(maxerr_d, np.abs(sysm.drift(0.0, s, P) - a_ref).max())
        maxerr_g = max(maxerr_g, np.abs(sysm.diffusion(0.0, s, P) - g_ref).max())
    ok_b = maxerr_d < 1e-12 and maxerr_g < 1e-12
    ok_all &= ok_b
    print(f"   漂移最大误差 {maxerr_d:.2e}   扩散最大误差 {maxerr_g:.2e}"
          f"   -> {'OK' if ok_b else 'FAIL'}")

    # ---- 1c 退化层: sigma=0 时应与整数阶 RK4 一致 ----------------------
    print()
    print("=" * 78)
    print("1c  sigma=0 退化检验: 随机积分器 vs 整数阶 RK4")
    print("=" * 78)
    from dynanasys import engine
    from dynanasys.parser import ODESystem
    p0 = dict(CASES[3][1], s1=0.0, s2=0.0)
    ode = ODESystem([e.split("+ s")[0].strip() for e in EQ], VARS, p0)
    ts_rk, tr_rk = engine.simulate(ode, [0.6, 0.4], t_end=20.0,
                                   method="rk4", dt=0.001, n_points=10 ** 7)
    ss = sde.StochasticSystem(EQ, VARS, p0)
    ts_em, tr_em = sde.simulate(ss, [0.6, 0.4], t_end=20.0, dt=0.001,
                                method="em", seed=1)
    ts_mi, tr_mi = sde.simulate(ss, [0.6, 0.4], t_end=20.0, dt=0.001,
                                method="milstein", seed=1)
    e_em = np.abs(tr_em[:, -1] - tr_rk[:, -1]).max()
    e_mi = np.abs(tr_mi[:, -1] - tr_rk[:, -1]).max()
    ok_c = e_em < 1e-3 and e_mi < 1e-3
    ok_all &= ok_c
    print(f"   t=20 末端  RK4={np.round(tr_rk[:, -1], 6)}")
    print(f"              EM ={np.round(tr_em[:, -1], 6)}  err={e_em:.2e}")
    print(f"              Mil={np.round(tr_mi[:, -1], 6)}  err={e_mi:.2e}")
    print(f"   -> {'OK' if ok_c else 'FAIL'}")

    print()
    print(f"阶段 1 总判定: {'通过' if ok_all else '未通过'}")
    return ok_all


# ----------------------------------------------------------------------
# 阶段 2
# ----------------------------------------------------------------------


def _boundary_sys(p, which):
    """边界系统(一维)

    which='x' -> y=0:  dx = x(r-d-a x)dt + s1 x dB1
    which='y' -> x=0:  dy = y(m-y)    dt + s2 y dB2
    """
    if which == "x":
        return (["dx/dt = x*(r - d - a*x) + s1*x*dW1"], ["x"], [0.5])
    return (["dy/dt = y*(m - y) + s2*y*dW1"], ["y"], [0.5])


def _boundary_traj(p, which, T=3000.0, dt=0.01, n_mc=8, seed=11):
    """边界系统的 n_mc 条独立轨道(去掉前 10% 瞬态), 形状 (n_mc, n)"""
    eq, var, ic = _boundary_sys(p, which)
    ss = sde.StochasticSystem(eq, var, p)
    _, tr = sde.simulate_mc(ss, ic, T, n_mc=n_mc, dt=dt, method="milstein",
                            seed=seed, t_trans=0.1 * T)
    return tr[:, :, 0]


def stage2():
    ok_all = True
    print()
    print("=" * 78)
    print("2a  边界平稳分布: 末值系综 vs Gamma(q, theta)  (KS 检验)")
    print("=" * 78)
    print("  说明: 必须用**多条独立轨道的末值**做样本。单条长轨道的样本高度")
    print("        自相关, KS 的 p 值会失效(实测会给出 p=0 的假失败)。")
    print(f"{'情形':<6}{'边界':<6}{'q':>7}{'theta':>8}{'KS 统计':>10}"
          f"{'p 值':>9}  判定")
    for name, p, paper, _ in CASES:
        for which, (q, th) in (("x", _E_x(p)), ("y", _E_y(p))):
            if q <= 0:
                continue
            eq, var, ic = _boundary_sys(p, which)
            ss = sde.StochasticSystem(eq, var, p)
            # 收敛到平稳所需时间与 1/|对数漂移| 同量级。q 很小(即 lambda<0 但
            # 接近 0, 如情形5 的 lambda1(delta*)=0.03)时, ln x 几乎是漂移为 0
            # 的布朗运动, T=40 远未达平稳, 必须按漂移大小放长时间窗。
            drift_ln = abs(p["r"] - p["d"] - 0.5 * p["s1"] ** 2) \
                if which == "x" else abs(p["m"] - 0.5 * p["s2"] ** 2)
            T_ks = 40.0 if drift_ln > 0.1 else 800.0
            n_ks = 3000 if drift_ln > 0.1 else 500
            _, tr = sde.simulate_mc(ss, ic, T_ks, n_mc=n_ks, dt=0.01,
                                    method="milstein", seed=101)
            samp = tr[:, -1, 0]
            ks = stats.kstest(samp, lambda z: stats.gamma.cdf(z, q,
                                                              scale=1 / th))
            ok = ks.pvalue > 0.01
            ok_all &= ok
            print(f"{name:<6}{which:<6}{q:>7.3f}{th:>8.3f}{ks.statistic:>10.4f}"
                  f"{ks.pvalue:>9.3f}  {'OK' if ok else 'FAIL'}")

    print()
    print("=" * 78)
    print("2b  边界遍历平均估计的分支点 vs 解析值 (n_mc=8 条独立轨道)")
    print("=" * 78)
    print(f"{'情形':<6}{'量':<9}{'遍历平均':>10}{'标准误':>9}{'解析值':>10}"
          f"{'论文值':>10}{'偏差/SE':>9}  判定")
    for name, p, paper, _ in CASES:
        b, H, g, c = p["b"], p["H"], p["g"], p["c"]
        # lambda2(mu_x): 沿 x 边界平稳分布, y 入侵时的对数增长率
        if _E_x(p)[0] > 0:
            tr = _boundary_traj(p, "x")
            xm = tr.reshape(-1)
            inc = c * b * xm ** 2 / (b * H * xm ** 2 + xm + g)
            per = [np.mean(row) for row in
                   (c * b * tr ** 2 / (b * H * tr ** 2 + tr + g))]
            rate = np.mean(per) + p["m"] - 0.5 * p["s2"] ** 2
            se = np.std(per, ddof=1) / np.sqrt(len(per))
            ref = lam2_mux(p)
            dev = abs(rate - ref)
            ok = dev < max(0.02, 3.0 * se)
            ok_all &= ok
            pv = paper.get("l2mux")
            print(f"{name:<6}{'l2(mux)':<9}{rate:>10.4f}{se:>9.4f}{ref:>10.4f}"
                  f"{(pv if pv is not None else float('nan')):>10.4f}"
                  f"{dev / max(se, 1e-12):>9.1f}  {'OK' if ok else 'FAIL'}")
        # lambda1(mu_y): 沿 y 边界平稳分布, x 入侵时的对数增长率
        if _E_y(p)[0] > 0:
            tr = _boundary_traj(p, "y")
            per = [np.mean(p["r"] / (1 + p["k"] * row)) for row in tr]
            rate = np.mean(per) - p["d"] - 0.5 * p["s1"] ** 2
            se = np.std(per, ddof=1) / np.sqrt(len(per))
            ref = lam1_muy(p)
            dev = abs(rate - ref)
            ok = dev < max(0.02, 3.0 * se)
            ok_all &= ok
            pv = paper.get("l1muy")
            print(f"{name:<6}{'l1(muy)':<9}{rate:>10.4f}{se:>9.4f}{ref:>10.4f}"
                  f"{(pv if pv is not None else float('nan')):>10.4f}"
                  f"{dev / max(se, 1e-12):>9.1f}  {'OK' if ok else 'FAIL'}")

    print()
    print("=" * 78)
    print("2d  纯积分层交叉校验: Gamma 直接抽样 vs quad 自适应积分")
    print("=" * 78)
    print("  (这一层不含随机模拟, 只检验 1a 里那两个一维积分是否算对)")
    print(f"{'情形':<6}{'量':<9}{'抽样MC':>12}{'quad':>12}{'相对偏差':>10}  判定")
    rngd = np.random.default_rng(2026)
    for name, p, paper, _ in CASES:
        b, H, g, c = p["b"], p["H"], p["g"], p["c"]
        for which in ("x", "y"):
            q, th = (_E_x(p) if which == "x" else _E_y(p))
            if q <= 0:
                continue                      # 该边界无平稳分布, 分支点无定义
            if which == "x":
                fn = lambda z: c * b * z ** 2 / (b * H * z ** 2 + z + g)
                ref = lam2_mux(p) - (p["m"] - 0.5 * p["s2"] ** 2)
            else:
                fn = lambda z: p["r"] / (1 + p["k"] * z)
                ref = lam1_muy(p) + p["d"] + 0.5 * p["s1"] ** 2
            z = stats.gamma.rvs(q, scale=1 / th, size=2_000_000,
                                random_state=rngd)
            mc = fn(z).mean()
            rel = abs(mc / ref - 1.0) if abs(ref) > 1e-12 else abs(mc - ref)
            ok = rel < 5e-3
            ok_all &= ok
            print(f"{name:<6}{('l2(mux)项' if which == 'x' else 'l1(muy)项'):<9}"
                  f"{mc:>12.6f}{ref:>12.6f}{rel:>10.2e}  {'OK' if ok else 'FAIL'}")

    print()
    print("=" * 78)
    print("2c  全二维系统: 灭绝 / 持久 判定 vs 论文图 1")
    print("=" * 78)
    print(f"{'情形':<6}{'末段均值 x':>11}{'末段均值 y':>11}"
          f"{'判 x':>7}{'判 y':>7}{'论文':>14}  判定")
    for name, p, paper, (px, py) in CASES:
        ss = sde.StochasticSystem(EQ, VARS, p)
        with np.errstate(all="ignore"):
            t, tr = sde.simulate(ss, [0.5, 0.5], t_end=500.0, dt=0.01,
                                 method="milstein", seed=20260101)
        i0 = int(len(t) * 0.6)
        mx, my = tr[0, i0:].mean(), tr[1, i0:].mean()
        jx = "持久" if mx > 1e-4 else "灭绝"
        jy = "持久" if my > 1e-4 else "灭绝"
        ok = (jx == px) and (jy == py)
        ok_all &= ok
        print(f"{name:<6}{mx:>11.4g}{my:>11.4g}{jx:>7}{jy:>7}"
              f"{px + '/' + py:>14}  {'OK' if ok else 'FAIL'}")

    print()
    print(f"阶段 2 总判定: {'通过' if ok_all else '未通过'}")
    return ok_all


# ----------------------------------------------------------------------
# 阶段 3: 出图
# ----------------------------------------------------------------------


def stage3(outdir=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if outdir is None:
        outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "output", "predator_prey")
    os.makedirs(outdir, exist_ok=True)

    fig, axes = plt.subplots(2, 3, figsize=(15.0, 8.0), dpi=100)
    for ax, (name, p, paper, (px, py)) in zip(axes.ravel(), CASES):
        ss = sde.StochasticSystem(EQ, VARS, p)
        t, tr = sde.simulate(ss, [0.5, 0.5], t_end=300.0, dt=0.005,
                             method="milstein", seed=20260101)
        ax.plot(t, tr[0], color=(1.0, 0.0, 0.0), lw=0.8, label="$x(t)$")
        ax.plot(t, tr[1], color=(0.0, 0.0, 1.0), lw=0.8, ls="--", label="$y(t)$")
        l1d, l2d = lam_delta(p)
        ax.set_title(f"{name}: $\\lambda_1(\\delta^*)$={l1d:+.3f}, "
                     f"$\\lambda_2(\\delta^*)$={l2d:+.3f}"
                     f"   (论文: {px}/{py})", fontsize=9)
        ax.set_xlabel("$t$")
        ax.set_ylabel("population")
        ax.legend(loc="upper right", ncol=2, fontsize=8, frameon=False)
        ax.grid(alpha=0.25)
    fig.suptitle("Stochastic predator-prey with fear effect "
                 "(Pu et al., 2026) — Milstein, dt=0.005", fontsize=12)
    fig.tight_layout()
    png = os.path.join(outdir, "predator_prey_6cases.png")
    fig.savefig(png, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"\n图已保存: {png}")
    return png


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, default=1)
    ap.add_argument("--outdir", default=None)
    a = ap.parse_args()
    ok = stage1()
    if a.stage >= 2:
        ok &= stage2()
    if a.stage >= 3:
        stage3(a.outdir)
    sys.exit(0 if ok else 1)
