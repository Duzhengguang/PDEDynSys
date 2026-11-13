# -*- coding: utf-8 -*-
"""A1 · FDE 严格延续 的数值可靠性验证（分数阶 SIRS 系统）

验证目标
--------
1. **解析真值校验**：用论文给出的 Jacobian 特征根，手算 α* = 2|arg λ|/π，
   与论文报告的 α* = 0.952 对照，确认我们对 Matignon 判据的理解无误。
2. **内核自洽**：dynanaSys 的 fdecont 沿 μ 延拓平衡点分支，逐点算 α*(μ)，
   在论文参数点 (β=1.5, μ=0.15) 处应复现 α* ≈ 0.952。
3. **独立性交叉校验**：用朴素的"二分搜索 + 平衡点求解"独立算出 α*(μ)，
   与延续法的结果逐点比对（两条完全不同的代码路径）。
4. **分数阶积分一致性**：α* 两侧的稳定性预言，与 Caputo-PECE 数值积分
   观察到的收敛/失稳行为一致。

被验证系统（分数阶 SIRS，饱和传染率 + 部分免疫率）:
    D^a S = r*S*(1-S) - b*S*I/(mu+S) - d*S + (1-th)*c*I
    D^a I = b*S*I/(mu+S) - (a+c+d)*I
    D^a R = th*c*I - d*R
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

sys.path.insert(0, r"D:\DZG\dynanasys2.0\dynsys11")

from dynanasys import fdecont
from dynanasys.parser import ODESystem

# ----------------------------------------------------------------------
# 论文参数（通化师院/北华大学学报《一类具有部分免疫率的分数阶SIRS
# 传染病模型的稳定性分析》，杜争光、蒲武军）
# ----------------------------------------------------------------------
PAPER = dict(r=1.2, beta=1.5, mu=0.15, c=0.4, d=0.12, a=0.12, theta=0.6)
ALPHA_PAPER = 0.952
# 论文打印的 E2 是**四舍五入值**(0.112,0.22,0.44), 精确值由牛顿法求得;
# 用精确值作延续初值, 否则牛顿校正会先"拉回"分支再走。
E2_PAPER = (0.112, 0.22, 0.44)
E2_EXACT = (0.11162791, 0.22001082, 0.44002163)
J_PAPER = np.array([[0.089, -0.48, 0.0],
                    [0.723, 0.0, 0.0],
                    [0.0, 0.24, -0.12]])
LAMBDA_PAPER = np.array([0.044 + 0.588j, 0.044 - 0.588j, -0.12])


def build_system(beta=None, mu=None, alpha=None):
    """按论文方程建立分数阶系统

    ⚠️ 阶数必须在**构造时**用 alpha= 传入: fengine.is_integer() 判断的是
    system.is_fractional 属性, 事后改 system.orders 不会生效(会静默走
    整数阶分支)。这一点很容易踩。
    """
    p = dict(PAPER)
    if beta is not None:
        p["beta"] = beta
    if mu is not None:
        p["mu"] = mu
    eqs = [
        "dS/dt = r*S*(1-S) - beta*S*I/(mu+S) - d*S + (1-theta)*c*I",
        "dI/dt = beta*S*I/(mu+S) - (a+c+d)*I",
        "dR/dt = theta*c*I - d*R",
    ]
    names = ["S", "I", "R"]
    sys_ = ODESystem(eqs, names, p, alpha=alpha)
    return sys_, p


def exact_equilibria(sys_, p, guess=E2_PAPER, mu=None):
    """牛顿法求正平衡点(现算, 不硬编码)"""
    x = np.array(guess, float)
    for _ in range(80):
        fx = _f_vec(sys_, p, x, mu)
        if np.max(np.abs(fx)) < 1e-15:
            break
        Jm = _jac(sys_, p, x, mu)
        try:
            dx = np.linalg.solve(Jm, -fx)
        except np.linalg.LinAlgError:
            break
        x = x + dx
    return x


def _f_vec(sys_, p, x, mu=None):
    """system.f 返回 (n,1), 必须 ravel 成 (n,)"""
    names = list(sys_.param_names)
    P = [p[k] for k in names]
    if mu is not None:
        P[names.index("mu")] = mu
    return np.asarray(sys_.f(0.0, np.asarray(x, float), P)).ravel()


def _jac(sys_, p, x, mu=None):
    names = list(sys_.param_names)
    P = [p[k] for k in names]
    if mu is not None:
        P[names.index("mu")] = mu
    return np.asarray(sys_.jacobian(0.0, np.asarray(x, float), P)[0])


def alpha_star_of_matrix(J):
    """由 Jacobian 算临界阶数 α* = min_j 2|arg λ_j|/π

    实特征值(|arg λ| = 0) 给出 α* = 0，对 0<α≤1 意味着"实特征值方向
    不产生失稳边界"；复特征值给出真正的分数阶 Hopf 边界。
    """
    vals = np.linalg.eigvals(J)
    cand = []
    for lam in vals:
        if abs(lam.imag) < 1e-12:
            continue                      # 实特征值 -> arg = 0 -> 不构成边界
        ang = abs(np.angle(lam))
        cand.append(2.0 * ang / np.pi)
    if not cand:
        return 0.0, vals
    return float(min(cand)), vals


RESULTS = []


def check(name):
    """注册一个检查项的装饰器"""
    def deco(fn):
        RESULTS.append((name, fn))
        return fn
    return deco


# ----------------------------------------------------------------------
@check("① 解析真值：论文 Jacobian 的 α* 是否等于论文报告的 0.952")
def t1():
    astar, vals = alpha_star_of_matrix(J_PAPER)
    # 论文自己给的特征根
    astar2, _ = alpha_star_of_matrix(np.diag(LAMBDA_PAPER))
    if abs(astar - ALPHA_PAPER) > 2e-3:
        raise AssertionError(
            f"由论文 Jacobian 算得 α*={astar:.4f}, 与论文 {ALPHA_PAPER} 不符")
    if abs(astar2 - ALPHA_PAPER) > 2e-3:
        raise AssertionError(
            f"由论文特征根算得 α*={astar2:.4f}, 与论文 {ALPHA_PAPER} 不符")
    # 再用解析式手算一次
    ang = math.atan2(0.588, 0.044)
    manual = 2.0 * ang / math.pi
    if abs(manual - ALPHA_PAPER) > 2e-3:
        raise AssertionError(f"手算 α*={manual:.4f} 与论文不符")
    return (f"α* = {astar:.4f} (论文 {ALPHA_PAPER}); "
            f"手算 arg λ=atan2(0.588,0.044)={math.degrees(ang):.2f}°")


# ----------------------------------------------------------------------
@check("② 平衡点验证：论文 E2 是舍入值，精确平衡点应满足 f=0")
def t2():
    sys_, p = build_system()
    # 论文打印值只是四舍五入, 残差 ~2.7e-4
    r_paper = float(np.max(np.abs(_f_vec(sys_, p, E2_PAPER))))
    if r_paper > 1e-3:
        raise AssertionError(f"论文 E2 残差异常大: {r_paper:.3e}")
    # 现算精确平衡点(牛顿法), 残差应达机器精度
    x_ex = exact_equilibria(sys_, p)
    r_exact = float(np.max(np.abs(_f_vec(sys_, p, x_ex))))
    if r_exact > 1e-13:
        raise AssertionError(f"精确 E2 残差 {r_exact:.2e} 未达机器精度")
    # 与硬编码的 E2_EXACT 一致
    if np.max(np.abs(x_ex - np.array(E2_EXACT))) > 1e-6:
        raise AssertionError(
            f"现算 E2={x_ex} 与硬编码 {E2_EXACT} 不一致")
    # 用精确 E2 算 Jacobian, 应与论文的 J 逐元素吻合(差 ~2e-4 = 舍入)
    Jm = _jac(sys_, p, x_ex)
    dmax = float(np.max(np.abs(Jm - J_PAPER)))
    if dmax > 1e-3:
        raise AssertionError(f"精确 Jacobian 与论文差 {dmax:.2e} 过大")
    # 特征根应对上论文
    astar, _ = alpha_star_of_matrix(Jm)
    if abs(astar - ALPHA_PAPER) > 2e-3:
        raise AssertionError(f"α*={astar:.4f} 与论文 {ALPHA_PAPER} 不符")
    return (f"论文打印值残差 {r_paper:.2e}(舍入所致); 现算精确值 "
            f"({x_ex[0]:.8f}, {x_ex[1]:.8f}, {x_ex[2]:.8f}) 残差 {r_exact:.1e}; "
            f"J 与论文差 {dmax:.1e}; α*={astar:.4f}")


# ----------------------------------------------------------------------
@check("③ 内核复现：fdecont 在论文参数点的 α* 是否 ≈ 0.952")
def t3():
    sys_, p = build_system()
    x_ex = exact_equilibria(sys_, p)
    res = fdecont.continue_branch(
        sys_, "mu", mu_start=0.1505, mu_end=0.1495,
        guess=list(x_ex),
        alpha=ALPHA_PAPER, direction=-1, ds0=0.004, max_points=40)
    pts = res["points"]
    if len(pts) < 2:
        raise AssertionError(f"延拓点数过少: {len(pts)}")
    best = min(pts, key=lambda q: abs(q["mu"] - 0.15))
    astar = best["alpha_star"]
    if astar is None or abs(astar - ALPHA_PAPER) > 5e-3:
        raise AssertionError(
            f"延续器在 μ={best['mu']:.5f} 算得 α*={astar}, "
            f"论文值 {ALPHA_PAPER}, 超出容差")
    # α 分岔点: α*(μ) = α 的点, 论文即由此得出 α*=0.952
    across = res.get("across") or []
    note = ""
    if across:
        a0 = across[0]
        if abs(a0["alpha_star"] - ALPHA_PAPER) > 1e-6:
            raise AssertionError(
                f"α 分岔点处 α*={a0['alpha_star']}, 应等于 α={ALPHA_PAPER}")
        note = (f"; α 分岔点 μ={a0['mu']:.6f} 处 α*={a0['alpha_star']:.9f}"
                f" (=α, 与论文一致)")
    return (f"μ={best['mu']:.5f} 处 α*={astar:.4f} (论文 {ALPHA_PAPER}); "
            f"延拓 {len(pts)} 点{note}")


# ----------------------------------------------------------------------
@check("④ 独立交叉校验：牛顿法独立算的 α*(μ) 与延续法逐点一致")
def t4():
    sys_, p = build_system()
    x_ex = exact_equilibria(sys_, p)

    res = fdecont.continue_branch(
        sys_, "mu", mu_start=0.140, mu_end=0.160,
        guess=list(x_ex),
        alpha=ALPHA_PAPER, direction=1, ds0=0.0015, max_points=200)
    pts = res["points"]
    if len(pts) < 5:
        raise AssertionError(f"延拓点数过少: {len(pts)}")
    maxdiff = 0.0
    n_cmp = 0
    for q in pts:
        mu = q["mu"]
        if abs(mu - 0.15) > 0.006:
            continue
        x_bf = exact_equilibria(sys_, p, guess=x_ex, mu=mu)
        astar_bf, _ = alpha_star_of_matrix(_jac(sys_, p, x_bf, mu))
        maxdiff = max(maxdiff, abs(astar_bf - q["alpha_star"]))
        n_cmp += 1
    if n_cmp < 3:
        mus = [round(q["mu"], 5) for q in pts]
        raise AssertionError(
            f"可比对的点太少: {n_cmp} (延拓点 μ 分布 {mus})")
    if maxdiff > 2e-3:
        raise AssertionError(
            f"独立法与延续法 α* 最大偏差 {maxdiff:.2e} 超容差")
    return f"比对 {n_cmp} 个延拓点, α* 最大偏差 {maxdiff:.2e}"


# ----------------------------------------------------------------------
@check("⑤ 分数阶积分一致性：α* 两侧的稳定性预言与数值积分行为相符")
def t5():
    from dynanasys import fengine

    def simulate(alpha, T=600.0):
        # 阶数必须在构造时传入(见 build_system 的注释)
        s, _p = build_system(alpha=alpha)
        assert not fengine.is_integer(s), "阶数未生效, 会静默走整数阶分支"
        ts, traj = fengine.simulate(s, list(E2_EXACT), t_end=T,
                                    n_points=6000)
        return ts, traj

    res = {}
    for alpha in (0.90, 0.99):
        _ts, y = simulate(alpha)
        tail = y[:, -int(y.shape[1] * 0.25):]
        res[alpha] = float(np.max(np.ptp(tail, axis=1)))
    # α=0.90 尾段振幅应很小(趋于平衡点), α=0.99 应明显更大
    if res[0.90] > 0.05:
        raise AssertionError(
            f"α=0.90 (<α*) 应稳定, 尾段振幅却达 {res[0.90]:.4f}")
    if res[0.99] <= res[0.90] * 1.5:
        raise AssertionError(
            f"α=0.99 (>α*) 应失稳, 尾段振幅 {res[0.99]:.4f} "
            f"未明显大于 α=0.90 的 {res[0.90]:.4f}")
    return (f"α=0.90 尾段振幅 {res[0.90]:.5f} (稳定), "
            f"α=0.99 尾段振幅 {res[0.99]:.4f} (失稳)")


# ----------------------------------------------------------------------
def main():
    print("=" * 74)
    print("A1 · FDE 严格延续 —— 分数阶 SIRS 系统数值可靠性验证")
    print("=" * 74)
    npass = 0
    for name, fn in RESULTS:
        try:
            detail = fn()
            print(f"[PASS] {name}")
            print(f"       {detail}")
            npass += 1
        except Exception as exc:
            print(f"[FAIL] {name}")
            print(f"       {type(exc).__name__}: {exc}")
    total = len(RESULTS)
    print("-" * 74)
    print(f"结果: {npass}/{total}")
    return 0 if npass == total else 1


if __name__ == "__main__":
    sys.exit(main())
