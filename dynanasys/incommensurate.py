# -*- coding: utf-8 -*-
"""非同阶(incommensurate)分数阶系统的稳定性判据与混沌必要条件

理论依据
--------
Tavazoei & Haeri, Physica D 237 (2008) 2628-2637, "Chaotic attractors in
incommensurate fractional order systems", 定理 2 (Deng-Li-Lu 判据):

    系统  D^{α_i} x_i = f_i(x),  i=1..n,  各 α_i = v_i/u_i 为 (0,1] 内有理数,
    M = lcm(u_1,...,u_n),  J = ∂f/∂x|_{x*}.

    特征方程  det[ diag(λ^{M α_i}) - J ] = 0
    平衡点渐近稳定  ⟺  全部根 λ 满足 |arg λ| > π/(2M).

定义 **IMFOS** (Instability Measure of equilibrium points in Fractional Order Systems):

    IMFOS = π/(2M) - min_i |arg λ_i|

    IMFOS >= 0  ⟺  该平衡点不稳定  ⟺  混沌的**必要**条件满足(可能有混沌);
    IMFOS <  0  ⟺  该平衡点渐近稳定  ⟺  不可能有混沌(至少吸引域内不可能).

注意: IMFOS 只是必要条件, 不是充分条件。论文 5.2 节给出反例: Chen 系统在
(α1,α2,α3)=(1,1,0.6) 时 IMFOS=+0.0039>0, 但数值仿真未观察到混沌。

数值方法(等价增广矩阵, 避开高次多项式求根)
------------------------------------------
记 m_i = M α_i (整数)。论文特征方程 det(diag(λ^{m_i})−J)=0 是次数
Σ m_i 的多项式, np.roots 在 20 次以上数值不稳。改用 companion 增广矩阵:
把每个状态 x_i 展开成 m_i 级链, 构造 N=Σ m_i 维矩阵 A_aug 使

    λ z_{i,1} = z_{i,2}, ..., λ z_{i,m_i-1} = z_{i,m_i}
    λ z_{i,m_i} = Σ_j J_ij z_{j,1}

逐次代入链内关系即得 λ^{m_i} z_{i,1} = Σ_j J_ij z_{j,1}, 故
det(λ I − A_aug) = 0 与论文 det(diag(λ^{m_i})−J)=0 **同根**。
于是直接取 eigvals(A_aug) 的 |arg|, 阈值 θ=π/(2M), 判据自洽。

已用论文 5 个完整特征多项式交叉校验: IMFOS 逐项对齐论文 4 位小数,
特征值域 max|λ_aug − λ_poly| ≈ 5e−6 (误差来自 np.roots 求高次根本身)。

同阶退化: 全阶相同 α 且分母 ≤ max_den 时, A_aug 是原系统的 M 重扩展,
判据与 fractional.critical_alpha 的 Matignon 结论一致。若 α 无理或
分母 > max_den, 有理逼近引入误差, 应改用 fractional 的精确判据。

实现
----
augmented_matrix(J, ms) 构造 Σm_i 维实矩阵; 特征值用 numpy.linalg.eigvals;
IMFOS 用 θ - min|arg μ| 计算, 其中 θ = π/(2M), 判稳阈值 = θ。

有理化: Fraction(float).limit_denominator(max_den) 提取各阶有理逼近,
M = lcm(分母), m_i = M α_i。max_den 默认 100, 超限或 M 过大时返回警告。

同阶退化: 若无理数近似导致 M 很大, 会退化精度; 对同阶系统建议直接用
fractional.fractional_stability / critical_alpha (Matignon 精确)。
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np

__all__ = [
    "rational_orders", "augmented_matrix", "incommensurate_stability",
    "imfos_scan", "critical_order",
]


def _lcm(a, b):
    return abs(a * b) // math.gcd(a, b) if a and b else 0


def rational_orders(orders, max_den=100, tol=1e-9):
    """把各方程阶数有理化, 返回 (M, ms, fracs, warn)

    orders : 各方程阶数 (dim,), 0 < α_i <= 1 (本模块也支持 1 < α_i <= 2)
    max_den: 分母上限 (用户拍板 100), 超限则警告
    tol    : 有理逼近误差上限

    返回
    ----
    M     : 所有分母的最小公倍数
    ms    : list[int], m_i = M * α_i (展开链长)
    fracs : list[Fraction], 各阶的有理逼近
    warn  : str 或 None, 警告文字 (分母逼近误差过大 / M 过大)
    """
    av = np.atleast_1d(np.asarray(orders, dtype=float)).ravel()
    if av.size == 0:
        raise ValueError("orders 为空")
    if np.any(~np.isfinite(av)) or np.any(av <= 0) or np.any(av > 2):
        raise ValueError("阶数须为 (0, 2] 内有限数")

    fracs = []
    max_err = 0.0
    for a in av:
        fr = Fraction(float(a)).limit_denominator(int(max_den))
        err = abs(float(fr) - float(a))
        max_err = max(max_err, err)
        fracs.append(fr)

    M = 1
    for fr in fracs:
        M = _lcm(M, fr.denominator)
    # m_i = M α_i 基于**有理化后的值**计算, 必为精确整数;
    # 原浮点与有理近似的偏差由下面的 warn 提示, 不作为异常抛出
    # (critical_order 的连续网格值必然带这种偏差, 抛错会中断扫描)。
    ms = [int(round(M * float(fr))) for fr in fracs]
    for fr, m in zip(fracs, ms):
        exact = fr.numerator * (M // fr.denominator)
        if m != exact:
            raise ValueError(f"内部错误: m_i={m} != 精确值 {exact}")

    warn = None
    if max_err > tol:
        warn = (f"阶数有理逼近最大误差 {max_err:.2e} > {tol:.0e}; "
                f"IMFOS 结果基于分母 ≤ {max_den} 的近似阶数")
    N = sum(ms)
    if N > 600:
        extra = (f"增广矩阵维数 N={N} 较大, 特征值计算可能较慢; " if warn else
                 f"增广矩阵维数 N={N} 较大, 特征值计算可能较慢。")
        warn = (warn + extra) if warn else extra
    return M, ms, fracs, warn


def augmented_matrix(J, ms):
    """构造非同阶系统的增广矩阵 A_aug (Σ m_i 维)

    J : (n, n) 平衡点处的 Jacobian
    ms: 每个状态的链长 m_i = M α_i

    构造 (按变量分块, 每块 m_i 维):
        链内: A[k, k+1] = 1,  k = 0..m_i-2
        末行: A[m_i-1, :] = J[i, :]  (末级导数 = Σ_j J_ij x_j)

    该矩阵在 q = 1/M 同阶系统下与 det(diag(λ^{m_i})-J)=0 等价。
    """
    J = np.asarray(J, dtype=float)
    n = J.shape[0]
    ms = [int(m) for m in ms]
    if len(ms) != n:
        raise ValueError(f"J 为 {n} 维, ms 长度为 {len(ms)}")
    if any(m < 1 for m in ms):
        raise ValueError("链长 m_i 须 >= 1")

    N = int(sum(ms))
    A = np.zeros((N, N), dtype=float)
    # 各变量的链起始偏移: offs[i] = Σ_{l<i} m_l
    offs = []
    off = 0
    for m in ms:
        offs.append(off)
        off += m
    for i, m in enumerate(ms):
        # 链内: D^{1/M} z_{i,k} = z_{i,k+1}
        for k in range(m - 1):
            A[offs[i] + k, offs[i] + k + 1] = 1.0
        # 末级: D^{1/M} z_{i,m_i} = Σ_j J_ij x_j = Σ_j J_ij z_{j,1}
        # 注意 z_{j,1} 在增广向量中的位置是 offs[j], 不是 j!
        for j in range(n):
            A[offs[i] + m - 1, offs[j]] = J[i, j]
    return A


def incommensurate_stability(J, orders, max_den=100):
    """非同阶平衡点稳定性 + IMFOS 判据

    返回 dict:
        M        : 分母 lcm
        ms       : 各状态链长
        margin   : π/(2M) (稳定扇区阈值, 弧度)
        angles   : 增广矩阵全部特征值的 |arg| (弧度)
        min_angle: min |arg|
        imfos    : margin - min_angle
        stable   : bool, 渐近稳定 (min_angle > margin)
        eigvals  : 增广矩阵特征值
        warn     : 警告文字或 None
    """
    M, ms, fracs, warn = rational_orders(orders, max_den=max_den)
    A = augmented_matrix(J, ms)
    ev = np.linalg.eigvals(A)
    ang = np.abs(np.angle(ev))
    margin = math.pi / (2.0 * M)
    min_ang = float(np.min(ang)) if ang.size else float("nan")
    imfos = float(margin - min_ang)
    return {
        "M": M,
        "ms": ms,
        "fracs": fracs,
        "margin": margin,
        "angles": ang,
        "min_angle": min_ang,
        "imfos": imfos,
        "stable": bool(min_ang > margin),
        "eigvals": ev,
        "warn": warn,
    }


def chaos_possible(imfos, tol=1e-12):
    """由 IMFOS 判定混沌必要条件是否满足

    返回 (possible: bool, text: str)
        True  -> 平衡点不稳定, 混沌必要条件满足(可能, 非充分)
        False -> 平衡点渐近稳定, 吸引域内不可能有混沌
    """
    if imfos >= -tol:
        return True, ("IMFOS >= 0: 平衡点不稳定, 混沌**必要**条件满足 "
                      "(可能观察到混沌, 但非充分)")
    return False, ("IMFOS < 0: 平衡点渐近稳定, "
                   "吸引域内不可能有混沌")


def imfos_at(system, orders, point, max_den=100):
    """从 system + 平衡点坐标一步算 IMFOS 结果 (供 GUI/engine 调用)"""
    J = np.asarray(system.jacobian(0.0, np.asarray(point, dtype=float)[None, :])[0],
                   dtype=float)
    return incommensurate_stability(J, orders, max_den=max_den)


def critical_order(J, orders, idx, lo=0.01, hi=1.0, max_den=100,
                   n_grid=None):
    """固定其余各阶, 扫第 idx 阶求 IMFOS=0 的临界阶数

    注意: 扫阶时 M=lcm 会随有理近似跳变, 临界值是分母 ≤ max_den 的
    网格近似, 不是解析精确值。返回最接近 IMFOS=0 的 (阶数, IMFOS, 整组结果)。

    J : 固定平衡点处的 Jacobian (假设对阶数不敏感 —— 平衡点条件与 α 无关)
    orders : 基准阶数组, 第 idx 项会被扫描
    idx : 被扫的变量下标 (0-based)
    lo, hi : 扫描区间
    n_grid : 网格点数, 默认 100*max_den? 实际用 200 固定值(分母 100 网格)
    """
    base = list(np.asarray(orders, dtype=float).ravel())
    n_grid = int(n_grid) if n_grid else 200
    grid = np.linspace(lo, hi, n_grid)
    imfos_vals = np.empty(n_grid, dtype=float)
    results = []
    for k, val in enumerate(grid):
        trial = base.copy()
        trial[idx] = float(val)
        res = incommensurate_stability(J, trial, max_den=max_den)
        imfos_vals[k] = res["imfos"]
        results.append(res)

    # 找相邻异号区间, 线性插值定位零点
    best_k, best_val = None, None
    for k in range(n_grid - 1):
        a, b = imfos_vals[k], imfos_vals[k + 1]
        if a == 0.0:
            best_k, best_val = k, grid[k]
            break
        if a * b < 0.0:
            t = a / (a - b)
            best_val = float(grid[k] + t * (grid[k + 1] - grid[k]))
            best_k = k
            break
    if best_k is None:
        k = int(np.argmin(np.abs(imfos_vals)))
        best_k, best_val = k, float(grid[k])

    return {
        "idx": int(idx),
        "lo": float(lo),
        "hi": float(hi),
        "orders": base,
        "critical": best_val,
        "imfos": float(imfos_vals[best_k]),
        "imfos_grid": imfos_vals,
        "order_grid": grid,
        "result": results[best_k],
        "crossed": any(imfos_vals[k] * imfos_vals[k + 1] < 0.0
                       for k in range(n_grid - 1)),
    }
