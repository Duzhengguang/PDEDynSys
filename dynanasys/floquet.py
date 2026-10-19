# -*- coding: utf-8 -*-
"""周期轨线性稳定性: 单值性矩阵 (monodromy) 与 Floquet 乘子.

给定 dx/dt = f(t, x, *args)、周期轨上一点 x0 与周期 T:

  1. 增广状态 (x, Phi) 积分一个完整周期, dPhi/dt = J(x(t)) @ Phi, Phi(0)=I,
     得到**单值性矩阵** Phi(T, 0);
  2. Phi 的特征值即 **Floquet 乘子** mu_i, 必有一个约等于 1 的平凡乘子
     (沿轨方向), 其余 n-1 个决定周期轨稳定性;
  3. 非平凡乘子的穿越方式指示分岔类型:
       穿 -1 (实轴)      -> 倍周期 (period-doubling)
       穿 +1 (实轴)      -> 鞍结 (saddle-node)
       共轭复根穿单位圆  -> Neimark-Sacker (拟周期)

本模块**不改动 engine.py**, 独立实现, 可对任意 callable f 工作.
"""
from __future__ import annotations

import numpy as np


def fd_jacobian(f, t, x, args=(), eps=1e-7):
    """有限差分 Jacobi 矩阵 (f 无解析 Jacobi 时使用)."""
    x = np.asarray(x, dtype=float)
    n = x.size
    f0 = np.asarray(f(t, x, *args), dtype=float)
    J = np.empty((n, n), dtype=float)
    for j in range(n):
        step = eps * max(1.0, abs(float(x[j])))
        xp = x.copy()
        xp[j] += step
        J[:, j] = (np.asarray(f(t, xp, *args), dtype=float) - f0) / step
    return J


def system_fjac(system, params=None):
    """把 parser.ODESystem 适配成标量 callable (f, jac).

    返回 f(t, x) -> (n,) 与 jac(t, x) -> (n, n); 用系统自带的解析 Jacobi,
    比有限差分更快更准.
    """
    if params is None:
        params = [system.params[p] for p in system.param_names]
    P = np.asarray(params, dtype=float).reshape(1, -1)

    def f(t, x):
        s = np.asarray(x, dtype=float).reshape(1, -1)
        return np.asarray(system.f(t, s, P)[0], dtype=float)

    def jac(t, x):
        s = np.asarray(x, dtype=float).reshape(1, -1)
        return np.asarray(system.jacobian(t, s, P)[0], dtype=float)

    return f, jac


def monodromy(f, x0, T, args=(), jac=None, rtol=1e-11, atol=1e-13,
              max_step=None, t0=0.0, method="DOP853"):
    """沿周期轨积分一个完整周期, 返回 (Phi(T,t0), sol)."""
    from scipy.integrate import solve_ivp
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    if jac is None:
        def jac_fn(t, x):
            return fd_jacobian(f, t, x, args)
    else:
        def jac_fn(t, x):
            return np.asarray(jac(t, x, *args), dtype=float)

    def rhs(t, y):
        x = y[:n]
        Phi = y[n:].reshape(n, n)
        dx = np.asarray(f(t, x, *args), dtype=float)
        dPhi = jac_fn(t, x) @ Phi
        return np.concatenate([dx, dPhi.ravel()])

    y0 = np.concatenate([x0, np.eye(n).ravel()])
    opts = {"rtol": rtol, "atol": atol, "method": method}
    if max_step is not None:
        opts["max_step"] = float(max_step)
    sol = solve_ivp(rhs, (float(t0), float(t0) + float(T)), y0, **opts)
    if not sol.success:
        raise RuntimeError(f"monodromy 积分失败: {sol.message}")
    Phi = sol.y[:, -1][n:].reshape(n, n)
    return Phi, sol


def refine_periodic_orbit(f, x0, T, plane_index=0, plane_val=0.0, args=(),
                          jac=None, n_iter=40, tol=1e-11, rtol=1e-12,
                          atol=1e-14, t0=0.0, max_step=None, tspan_factor=2.0):
    """Newton 打靶精修周期轨 (x0, T).

    未知量 z = [x0 (n), T]; 方程组
        phi_T(x0) - x0 = 0            (n 个)
        x0[plane_index] - plane_val = 0   (相位/截面约束)
    Jacobi 用单值性矩阵与切向量解析给出:
        J = [[Phi(T,0) - I,  f(x_T)],
             [e_k^T,          0    ]]
    返回 (x0, T, info), info 含 converged / n_iter / residual.
    """
    x0 = np.asarray(x0, dtype=float).copy()
    n = x0.size
    x0[plane_index] = plane_val
    T0 = float(T)
    T = T0
    Tmin, Tmax = T0 / tspan_factor, T0 * tspan_factor
    conv, res, it = False, np.inf, 0

    def _res(xv, Tv):
        Phi, sol = monodromy(f, xv, Tv, args=args, jac=jac, rtol=rtol,
                             atol=atol, t0=t0, max_step=max_step)
        xT = sol.y[:n, -1]
        F = np.empty(n + 1)
        F[:n] = xT - xv
        F[n] = xv[plane_index] - plane_val
        return float(np.max(np.abs(F))), F, Phi, xT

    res, F, Phi, xT = _res(x0, T)
    for it in range(int(n_iter)):
        if res < tol:
            conv = True
            break
        fx = np.asarray(f(t0 + T, xT, *args), dtype=float)
        J = np.zeros((n + 1, n + 1))
        J[:n, :n] = Phi - np.eye(n)
        J[:n, n] = fx
        J[n, plane_index] = 1.0
        try:
            dz = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            break
        # 回溯线搜索: 逐步阻尼, 保证残差单调下降 (对周期>1 的不稳初值尤其必要)
        improved = False
        for damp in (1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125):
            xn = x0 + damp * dz[:n]
            Tn = T + damp * dz[n]
            if not (Tmin <= Tn <= Tmax):
                continue
            xn[plane_index] = plane_val
            try:
                rn, Fn, Phin, xTn = _res(xn, Tn)
            except Exception:
                continue
            if rn < res:
                x0, T, F, Phi, xT, res = xn, Tn, Fn, Phin, xTn, rn
                improved = True
                break
        if not improved:
            break
    return x0, T, {"converged": conv, "n_iter": it + 1, "residual": res}


def analyze_periodic_orbit(f, x0_guess, T_guess, plane_index=0, plane_val=0.0,
                           args=(), jac=None, refine=True, **kw):
    """一体流程: (可选精修) -> Floquet 乘子.

    返回 floquet_multipliers 的结果 dict, 额外含 refined / x0 / T / shoot.
    """
    x0, T, shoot = np.asarray(x0_guess, float), float(T_guess), None
    if refine:
        x0, T, shoot = refine_periodic_orbit(
            f, x0, T, plane_index=plane_index, plane_val=plane_val,
            args=args, jac=jac)
    res = floquet_multipliers(f, x0, T, args=args, jac=jac, **kw)
    res.update({"x0": x0, "T": T, "shoot": shoot})
    return res


def floquet_multipliers(f, x0, T, args=(), jac=None, rtol=1e-11, atol=1e-13,
                        max_step=None, t0=0.0, tol_imag=1e-6):
    """周期轨的 Floquet 乘子.

    参数
    ----
    f : callable(t, x, *args) -> (n,)
    x0 : (n,)  周期轨上一点
    T : float  周期
    jac : callable(t, x, *args) -> (n,n), 可选; 不给则有限差分

    返回 dict
    --------
    mus        : (n,) 复数组, 按 |mu| 降序
    nontrivial : (n-1,) 非平凡乘子 (已剔除最接近 1 的平凡乘子)
    Phi        : (n,n) 单值性矩阵
    trivial    : 被剔除的平凡乘子 (应≈1)
    stable     : 线性稳定?
    btype      : 倾向的分岔类型
    max_abs    : 非平凡乘子最大模
    lead       : 模最大的非平凡乘子 (复数)
    x_end      : 积分终点状态 (应≈x0)
    """
    Phi, sol = monodromy(f, x0, T, args=args, jac=jac, rtol=rtol,
                         atol=atol, max_step=max_step, t0=t0)
    mus = np.linalg.eigvals(Phi)
    mus = mus[np.argsort(-np.abs(mus))]
    itriv = int(np.argmin(np.abs(mus - 1.0)))
    trivial = mus[itriv]
    nontrivial = np.delete(mus, itriv)
    absn = np.abs(nontrivial)
    stable = bool(absn.size and np.all(absn < 1.0))

    btype, lead, max_abs = "none", 1.0 + 0j, float("nan")
    if absn.size:
        max_abs = float(np.max(absn))
        lead = nontrivial[int(np.argmax(absn))]
        real = nontrivial[np.abs(nontrivial.imag) < tol_imag * max(1.0, max_abs)]
        if max_abs > 1.0:
            if real.size and np.min(real.real) < -1.0:
                btype = "period-doubling"
            elif real.size and np.max(real.real) > 1.0:
                btype = "saddle-node"
            else:
                btype = "Neimark-Sacker"
    return {
        "mus": mus, "nontrivial": nontrivial, "Phi": Phi, "trivial": trivial,
        "stable": stable, "btype": btype, "lead": lead, "max_abs": max_abs,
        "x_end": sol.y[: Phi.shape[0], -1], "sol": sol,
    }
