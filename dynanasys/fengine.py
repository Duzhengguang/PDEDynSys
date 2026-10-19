# -*- coding: utf-8 -*-
"""分数阶数值引擎: Caputo-PECE 积分 / α 分岔 / 分数阶稳定性 / α=1 的 LE 与截面

与第一代(整数阶)的分工
----------------------
* **α = 1**: 一切照旧。时序图、相图、庞加莱截面、Lyapunov 指数谱全部走
  第一代已验证的 RK4 + Benettin 代码(含 Numba 加速), 结果与原程序一致。
* **0 < α < 1**: 时序图 / 相平面 / 相轨线 / 平衡点 / 雅可比 / 特征多项式 /
  特征根 / α 分岔 由本模块提供; 其中只有**积分器**被替换成 Caputo PECE
  (右端与 Jacobian 完全复用第一代代码, 因为分数阶只改左端导数)。

积分器: 预测-校正 PECE (Caputo, 乘积积分 + 线性插值)
---------------------------------------------------
    yp = y₀ + Σ_j W_j f_j + b(1)·f_n                (预测: 末段 f 冻结)
    y  = y₀ + Σ_j W_j f_j + b(1)·f(t_{n+1}, yp)     (校正: 梯形)
    f_{n+1} = f(t_{n+1}, y)                          (再求值, 存入历史)

权重 W 由 fractional.pece_weight_table 给出, α=1 时精确退化为复合隐式梯形法。
采用"绝对形式"每步从 y₀ 重算(不做增量累加), 这是 Caputo 积分形式的要求。

性能
----
PECE 每步要用到全部历史, 单条轨道代价 O(n²·dim)。因此:
  * 单条轨迹默认上限 max_steps=20000 步, 超出自动放大步长并在报告中说明;
  * α 分岔按 α 值**批量**积分(不同 α 的权重不同, 但右端可一次向量化求值),
    代价 ~ N·dim·n², 请先用小步数试跑。
"""
from __future__ import annotations

import numpy as np

from . import engine                      # 整数阶引擎(α=1 时复用)
from . import fractional as F

# 分岔扫描时"把 α 当扫描参数"的写法
ALPHA_KEYS = {"alpha", "α", "ALPHA", "__alpha__", "order", "阶数"}


def is_alpha_name(name):
    """扫描参数名是否指阶数 α"""
    return str(name or "").strip() in ALPHA_KEYS


def is_integer(system):
    """系统是否为整数阶(所有方程 α=1)"""
    return not getattr(system, "is_fractional", False)


def orders_of(system, alpha=None):
    """返回 (N, dim) 形式的阶数数组; alpha 给定时覆盖系统阶数"""
    dim = system.dim
    base = np.asarray(getattr(system, "orders", [1.0] * dim), dtype=float)
    if alpha is not None:
        base = np.full(dim, float(alpha))
    return np.broadcast_to(base, (1, dim)).copy()


# ======================================================================
# Caputo PECE 批量积分器
# ======================================================================
def pece_batch(rhs, y0, alphas, h, n_steps, token=None, on_step=None,
               progress_label="PECE"):
    """多系统(可各有不同阶数)同步做 Caputo PECE 积分

    Parameters
    ----------
    rhs : callable(t, Y) -> (N, dim)
        右端函数, 支持批量; t 为当前时刻。
    y0 : (N, dim)
        初值(各分量即 y₀, Caputo 的常数平移已含在其中)。
    alphas : (N,) 或 (N, dim)
        阶数。(N,) 表示同阶系统(每个系统一个 α); (N, dim) 表示每个方程
        可有各自的阶数(非同阶系统)。
    h : float   步长
    n_steps : int  步数
    on_step : callable(ns, Y_prev, Y_new) 可选, 每步结束回调(用于截面采样)

    Returns
    -------
    (n_steps+1, N, dim) 轨迹
    """
    Y0 = np.atleast_2d(np.asarray(y0, dtype=float))
    N, dim = Y0.shape
    av = np.asarray(alphas, dtype=float)
    if av.ndim == 1:
        av = np.broadcast_to(av[:, None], (N, dim))     # 同阶 -> (N, dim)
    if av.shape != (N, dim):
        raise ValueError(f"阶数形状 {av.shape} 与 (N,dim)=({N},{dim}) 不符")
    for a in np.unique(av):
        F.check_alpha(a)
    per_eq = bool(np.ptp(av) > 1e-12)      # 是否非同阶(需要逐分量权重)

    L = int(n_steps) + 3
    if per_eq:
        A_tab, B_tab = F.pece_weight_tables(av.ravel(), L - 1, h)
        A3 = A_tab.reshape(N, dim, L).transpose(0, 2, 1)     # (N, L, dim)
        B3 = B_tab.reshape(N, dim, L).transpose(0, 2, 1)
        tail = B3[:, 1, :]                                    # (N, dim)
    else:
        A2, B2 = F.pece_weight_tables(av[:, 0], L - 1, h)     # (N, L)
        A3, B3 = A2, B2
        tail = B2[:, 1][:, None]                              # (N, 1)

    Fh = np.empty((N, n_steps + 2, dim), dtype=float)          # f 历史
    Yout = np.empty((n_steps + 1, N, dim), dtype=float)
    Y = Y0.copy()
    Yout[0] = Y0
    Fh[:, 0, :] = np.asarray(rhs(0.0, Y), dtype=float)

    Wb_head = np.zeros((N, 1, dim)) if per_eq else np.zeros((N, 1))
    for ns in range(int(n_steps)):
        # 权重: 下标 j (0..ns) 对应 f_j, 系数 W[j] = a(ns+1-j) + b(ns+2-j)
        #   j = 0 只有 a 项(b 作用于 f_{j+1}, 故 b 的下标从 j=1 起)
        if per_eq:
            Wa = A3[:, 1:ns + 2, :][:, ::-1, :]                # (N, ns+1, dim)
            Wb = np.concatenate(
                (Wb_head, B3[:, 2:ns + 2, :][:, ::-1, :]), axis=1)
            W = Wa + Wb
            S = np.einsum("nld,nld->nd", W, Fh[:, :ns + 1, :])
        else:
            Wa = A2[:, 1:ns + 2][:, ::-1]                      # (N, ns+1)
            Wb = np.concatenate(
                (np.zeros((N, 1)), B2[:, 2:ns + 2][:, ::-1]), axis=1)
            W = Wa + Wb
            S = np.matmul(W[:, None, :], Fh[:, :ns + 1, :])[:, 0, :]

        fn = Fh[:, ns, :]
        yp = Y0 + S + tail * fn                                # 预测
        fn1p = np.asarray(rhs((ns + 1) * h, yp), dtype=float)  # 求值
        Ynew = Y0 + S + tail * fn1p                            # 校正
        if not np.all(np.isfinite(Ynew)):
            Ynew = np.where(np.isfinite(Ynew), Ynew, 0.0)
        Yout[ns + 1] = Ynew
        Fh[:, ns + 1, :] = np.asarray(rhs((ns + 1) * h, Ynew), dtype=float)
        Y = Ynew
        if on_step is not None:
            on_step(ns, Yout[ns], Ynew)
        if token is not None and ns % 200 == 0:
            token.check()
            token.report((ns + 1) / max(n_steps, 1), progress_label)

    return Yout


# ======================================================================
# 1. 单条轨迹(时序图 / 相平面 / 相轨线)
# ======================================================================
# 最近一次分数阶积分的实际参数(步长/步数/是否被上限截断), 供运行报告显示
LAST_INFO = {}


def choose_step(dt, t_end, max_steps=20000):
    """确定步长: 显式 dt 优先; 否则按 max_steps 反推, 保证步数不爆"""
    if dt:
        return float(dt)
    t_end = float(t_end)
    if t_end <= 0:
        return 1e-3
    return max(t_end / float(max_steps), 1e-4)


def simulate(system, ic, t_end, n_points=8000, dt=None, max_steps=20000,
             token=None):
    """分数阶轨迹积分, 返回 (t, traj), traj 形如 (dim, n_points)

    α=1 时直接转交整数阶引擎(走 RK4/Numba);
    α<1 用 Caputo PECE。点数超过 n_points 时均匀下采样。

    实际步长与步数写入模块级 LAST_INFO(供运行报告显示)。
    """
    ic = engine._as_ic(ic, system.dim)
    if is_integer(system):
        LAST_INFO.clear()
        return engine.simulate(system, ic, t_end, n_points)

    h_req = float(dt) if dt else 0.0
    h = choose_step(dt, t_end, max_steps)
    n_step = max(int(round(float(t_end) / h)), 1)
    clamped = False
    if n_step > max_steps:                     # 兜底: 绝不越过硬上限
        h = float(t_end) / max_steps
        n_step = max_steps
        clamped = True
    LAST_INFO.clear()
    LAST_INFO.update(alpha=float(getattr(system, "alpha", 1.0)),
                     orders=list(system.orders), dt=h, n_steps=n_step,
                     dt_requested=(h_req or None), clamped=clamped)

    def rhs(t, Y):
        return system.f(t, Y, None)

    Y = pece_batch(rhs, ic[None, :], orders_of(system), h, n_step,
                   token=token, progress_label="分数阶积分")
    traj = Y[:, 0, :]                          # (n_step+1, dim)
    ts_full = np.arange(n_step + 1) * h
    M = traj.shape[0]
    if M > int(n_points):
        idx = np.linspace(0, M - 1, int(n_points)).round().astype(int)
        traj = traj[idx]
        ts = ts_full[idx]
    else:
        ts = ts_full
    return ts, traj.T


# ======================================================================
# 2. α 作为分岔参数
# ======================================================================
def alpha_bifurcation(system, a_start, a_end, n_steps,
                      ic=(0.95, 0.95, 0.0), t_trans=40.0, t_win=80.0,
                      dt=0.02, plane_var=None, plane_val=0.0,
                      direction="up", record_var=None, token=None,
                      max_steps=12000):
    """把阶数 α 本身当作分岔参数: 横轴 α, 纵轴截面记录量

    做法: N = n_steps+1 个 α 值**同步**积分(右端一次向量化求值, 权重各不相同),
    丢掉瞬态后记录轨迹穿越超平面时的 record_var。

    代价 ~ N·dim·n²  (n = (t_trans+t_win)/dt), 故用 max_steps 限制单条轨道
    步数: 超出时自动放大步长。请先用小步数试跑。
    """
    dim = system.dim
    pv = dim - 1 if plane_var is None else engine._var_index(system, plane_var)
    rv = 0 if record_var is None else engine._var_index(system, record_var)
    ic0 = engine._as_ic(ic, dim)

    values = np.linspace(float(a_start), float(a_end), int(n_steps) + 1)
    for v in values:
        F.check_alpha(v)
    N = len(values)
    h = float(dt) if dt else 0.02
    total_t = float(t_trans) + float(t_win)
    n_total = max(int(round(total_t / h)), 1)
    clamped = False
    if n_total > max_steps:                    # 步数上限 -> 自动放大步长
        h = total_t / max_steps
        n_total = max_steps
        clamped = True
    n_trans = max(int(round(float(t_trans) / h)), 0)
    LAST_INFO.clear()
    LAST_INFO.update(alpha="α 扫描", orders=list(values), dt=h,
                     n_steps=int(n_total), dt_requested=(float(dt) or None),
                     clamped=clamped, n_alpha=int(N))

    # 阶数: 每个"系统"一个 α(同阶系统) -> 直接传 (N,) 触发同阶快速路径
    av = values

    def rhs(t, Y):
        return system.f(t, Y, None)

    xs, ys = [], []

    def on_step(ns, Yprev, Ynew):
        if ns < n_trans:                       # 瞬态段不采样
            return
        a = Yprev[:, pv] - plane_val
        b = Ynew[:, pv] - plane_val
        if direction == "up":
            m = (a <= 0) & (b > 0)
        elif direction == "down":
            m = (a >= 0) & (b < 0)
        else:
            m = a * b <= 0
        m &= (a != b)
        if m.any():
            frac = a[m] / (a[m] - b[m])
            xs.append(av[m])
            ys.append(Yprev[m, rv] + frac * (Ynew[m, rv] - Yprev[m, rv]))

    pece_batch(rhs, np.tile(ic0, (N, 1)), av, h, n_total,
               token=token, on_step=on_step, progress_label="α 分岔扫描")

    xs = np.concatenate(xs) if xs else np.array([])
    ys = np.concatenate(ys) if ys else np.array([])
    info = {
        "mode": "alpha-scan(batch PECE)",
        "n_points": int(xs.size),
        "method": "poincare",
        "method_fallback": False,
        "n_steps": int(N),
        "scan_param": "α",
        "plane": f"{system.variables[pv]} = {plane_val:g}",
        "record": system.variables[rv],
        "dt": h,
        "t_trans": float(t_trans),
        "t_win": float(t_win),
    }
    if xs.size:
        info["y_range"] = (float(ys.min()), float(ys.max()))
    return xs, ys, info


# ======================================================================
# 2b. 普通参数(a/b/c/d...)作为分岔参数(分数阶系统)
# ======================================================================
def param_bifurcation(system, scan_param, p_start, p_end, n_steps,
                      ic=(0.95, 0.95, 0.0), t_trans=100.0, t_win=300.0,
                      dt=0.02, plane_var=None, plane_val=0.0,
                      direction="up", record_var=None, token=None,
                      ic_multi=None, mode="fixed", method="poincare",
                      max_steps=12000):
    """分数阶系统的普通参数(非 α)分岔: 横轴=扫描参数, 纵轴=截面记录量。

    与 engine.bifurcation 的批量路径**同构**: 用 pece_batch 把 N 个参数值
    同步积分, 参数通过 per-row 参数矩阵 P 注入右端(而非写死 system.params 单值),
    丢掉瞬态后按截面/局部极大采样。唯一区别是积分器换成 Caputo PECE。

    α=1 系统不会走到这里(由 engine.bifurcation 的 is_fractional 分流判定);
    本函数假定 system.is_fractional 为 True, 即 0<α<1 的真分数阶。

    mode   : 'fixed'(默认, 向量化批量) | 'continuation'(串行, 上一参数终态
             作下一参数初值, 仅用第一组初值)
    method : 'poincare'(默认) | 'max'(局部极大值法); poincare 无穿越点自动回退 max
    ic_multi: 多初值组, 每组各扫一遍全区间并分组返回(同 engine.bifurcation)
    """
    dim = system.dim
    pv = dim - 1 if plane_var is None else engine._var_index(system, plane_var)
    rv = 0 if record_var is None else engine._var_index(system, record_var)
    ic0 = engine._as_ic(ic, dim)
    values = np.linspace(float(p_start), float(p_end), int(n_steps) + 1)
    N = len(values)

    if ic_multi is not None:
        groups = [np.asarray(engine._as_ic(g, dim), dtype=float) for g in ic_multi]
        groups = groups if groups else [ic0]
    else:
        groups = [ic0]
    multi = len(groups) > 1

    if mode == "continuation":
        xs, ys, info = _param_bifurcation_continuation(
            system, scan_param, values, groups, dim, pv, rv,
            t_trans, t_win, dt, plane_val, direction, token, max_steps)
        return xs, ys, info

    # ---------------- 固定模式: 向量化 PECE 批量 ----------------
    P0, col = engine._param_matrix(system, scan_param, values)
    if multi:
        P = np.tile(P0, (len(groups), 1))
        Y0 = np.empty((N * len(groups), dim), dtype=float)
        for gi, g in enumerate(groups):
            Y0[gi * N:(gi + 1) * N] = g
    else:
        P = P0
        Y0 = np.tile(ic0, (N, 1))
    M = Y0.shape[0]

    h = float(dt) if dt else 0.02
    total_t = float(t_trans) + float(t_win)
    n_total = max(int(round(total_t / h)), 1)
    clamped = False
    if n_total > max_steps:                       # 步数上限 -> 放大步长
        h = total_t / max_steps
        n_total = max_steps
        clamped = True
    n_trans = max(int(round(float(t_trans) / h)), 0)
    LAST_INFO.clear()
    LAST_INFO.update(alpha=float(getattr(system, "alpha", 1.0)),
                     orders=list(system.orders), dt=h, n_steps=int(n_total),
                     dt_requested=(float(dt) or None), clamped=clamped,
                     scan_param=scan_param)

    # 阶数: 每个"系统"的阶数即 system.orders(广播成 (M, dim))
    av = np.broadcast_to(np.asarray(system.orders, dtype=float), (M, dim))

    def rhs(t, Y):
        return system.f(t, Y, P)

    def _run(mth):
        bx, by, bg = [], [], []
        state = {"prev": None}

        def on_step(ns, Yprev, Ynew):
            prev2 = state["prev"]
            state["prev"] = Yprev
            if ns < n_trans:
                return
            if mth == "max":
                if prev2 is not None:
                    m = ((prev2[:, rv] < Yprev[:, rv]) &
                         (Yprev[:, rv] >= Ynew[:, rv]))
                    if m.any():
                        bx.append(P[m, col]); by.append(Yprev[m, rv])
                        bg.append(np.nonzero(m)[0] // N)
            else:
                a = Yprev[:, pv] - plane_val
                b = Ynew[:, pv] - plane_val
                if direction == "up":
                    m = (a <= 0) & (b > 0)
                elif direction == "down":
                    m = (a >= 0) & (b < 0)
                else:
                    m = a * b <= 0
                m &= (a != b)
                if m.any():
                    frac = a[m] / (a[m] - b[m])
                    bx.append(P[m, col])
                    by.append(Yprev[m, rv] + frac * (Ynew[m, rv] - Yprev[m, rv]))
                    bg.append(np.nonzero(m)[0] // N)

        pece_batch(rhs, Y0, av, h, n_total, token=token, on_step=on_step,
                   progress_label="分数阶参数分岔")
        return bx, by, bg

    bx, by, bg = _run(method)
    fallback = False
    if method == "poincare" and not bx:           # 无穿越点 -> 自动回退局部极大
        fallback = True
        bx, by, bg = _run("max")

    xs = np.concatenate(bx) if bx else np.array([])
    ys = np.concatenate(by) if by else np.array([])
    gb = np.concatenate(bg) if bg else np.array([], dtype=int)
    if multi:
        gx, gy = [], []
        for gi in range(len(groups)):
            sel = (gb == gi)
            gx.append(xs[sel]); gy.append(ys[sel])
        out_xs, out_ys = gx, gy
    else:
        out_xs, out_ys = xs, ys

    n_pts = (int(sum(int(v.size) for v in out_xs))
             if multi else int(out_xs.size))
    info = {
        "mode": "fixed(batch PECE)",
        "n_points": n_pts,
        "method": "max" if fallback else method,
        "method_fallback": fallback,
        "n_steps": int(N),
        "scan_param": scan_param,
        "plane": f"{system.variables[pv]} = {plane_val:g}",
        "record": system.variables[rv],
        "n_groups": len(groups),
        "ic_groups": [g.tolist() for g in groups] if multi else None,
    }
    if n_pts:
        if multi:
            flat = (np.concatenate([g for g in out_ys if g.size])
                    if any(g.size for g in out_ys) else np.array([]))
            if flat.size:
                info["y_range"] = (float(flat.min()), float(flat.max()))
                info["y_range_per_group"] = [
                    (float(g.min()), float(g.max())) if g.size else None
                    for g in out_ys]
        else:
            info["y_range"] = (float(out_ys.min()), float(out_ys.max()))
    return out_xs, out_ys, info


def _param_bifurcation_continuation(system, scan_param, values, groups, dim,
                                    pv, rv, t_trans, t_win, dt, plane_val,
                                    direction, token, max_steps):
    """分数阶接续法分岔(串行): 上一参数终态作下一参数初值。仅用第一组初值。"""
    xs, ys = [], []
    g0 = groups[0]
    prev = np.array(g0, dtype=float)
    saved = dict(system.params)                   # 快照, 结束后还原
    try:
        for k, c in enumerate(values):
            if token:
                token.check()
                token.report(k / len(values), f"{scan_param}={c:.4f}")
            system.params[scan_param] = float(c)
            # 瞬态段
            _, tr1 = simulate(system, prev, t_trans, dt=dt, max_steps=max_steps)
            prev = tr1[:, -1].copy()
            # 采样窗(保留全分辨率供截面判定)
            h = choose_step(dt, t_win, max_steps)
            nw = max(int(round(float(t_win) / h)), 1)
            _, tr2 = simulate(system, prev, t_win, dt=dt,
                              n_points=nw + 1, max_steps=max_steps)
            traj = tr2                               # (dim, nw+1)
            seq = traj[pv] - plane_val
            rec = traj[rv]
            a = seq[:-1]; b = seq[1:]
            if direction == "up":
                m = (a <= 0) & (b > 0)
            elif direction == "down":
                m = (a >= 0) & (b < 0)
            else:
                m = a * b <= 0
            m &= (a != b)
            if m.any():
                frac = a[m] / (a[m] - b[m])
                xs.append(np.full(int(m.sum()), float(c)))
                ys.append(rec[:-1][m] + frac * (rec[1:][m] - rec[:-1][m]))
            prev = traj[:, -1].copy()
    finally:
        system.params.clear()
        system.params.update(saved)
    xs = np.concatenate(xs) if xs else np.array([])
    ys = np.concatenate(ys) if ys else np.array([])
    info = {
        "mode": "continuation(serial PECE)",
        "n_points": int(xs.size),
        "method": "poincare",
        "method_fallback": False,
        "n_steps": len(values),
        "scan_param": scan_param,
        "plane": f"{system.variables[pv]} = {plane_val:g}",
        "record": system.variables[rv],
        "n_groups": len(groups),
        "ic_groups_dropped": (len(groups) - 1) if len(groups) > 1 else 0,
    }
    if xs.size:
        info["y_range"] = (float(ys.min()), float(ys.max()))
    return xs, ys, info


# ======================================================================
# 3. α = 1: 最大 Lyapunov 指数 与 庞加莱截面
# ======================================================================
def max_lyapunov_alpha1(system, ic=(0.95, 0.95, 0.0), t_trans=80.0,
                        t_win=300.0, dt=0.005, token=None):
    """α=1 时的最大 Lyapunov 指数(Benettin + 连续 QR, 复用第一代内核)

    返回 (lambda_max, spectrum)
    """
    if not is_integer(system):
        raise ValueError(
            "分数阶 (0<α<1) 的最大 Lyapunov 指数需要在 Grünwald-Letnikov "
            "离散的增广映射上求解变分方程 D^αδ = Jδ, 与整数阶算法不同; "
            "本程序按约定只在 α=1 时给出 Lyapunov 指数。请先把阶数设为 1。")
    _, le = engine.lyapunov_spectrum(system, None, ic=ic, t_trans=t_trans,
                                     t_win=t_win, dt=dt, token=token)
    le = np.asarray(le, dtype=float).ravel()
    return float(le[0]), le


def poincare_section(system, ic, t_trans=100.0, t_win=300.0, dt=0.005,
                     plane_var=None, plane_val=0.0, direction="up",
                     record_var=None, token=None):
    """庞加莱截面(任意 α 均可; α=1 时走第一代 RK4 内核)

    返回 (vals, info), 与 engine.poincare_section 完全一致。
    """
    return engine.poincare_section(
        system, ic, t_trans=t_trans, t_win=t_win, dt=dt,
        plane_var=plane_var, plane_val=plane_val, direction=direction,
        record_var=record_var, token=token)


# ======================================================================
# 4. 分数阶平衡点: 雅可比 / 特征多项式 / 特征根 / Matignon 判据
# ======================================================================
def charpoly_coeffs(J):
    """特征多项式系数(最高次在前), 实矩阵自动取实部"""
    return np.real_if_close(np.poly(np.asarray(J, dtype=float)), tol=1000).real


def fractional_equilibria(system, alpha=None):
    """平衡点 + 整数阶分类 + 分数阶(Matignon)判据 + 临界阶数 + 特征多项式

    返回 list[dict], 每项含:
        point, eigs, type(整数阶), ftype(分数阶), fdetail, alpha_star, poly
    """
    base = engine.equilibria(system)
    a = float(alpha) if alpha is not None else float(getattr(system, "alpha", 1.0))
    for e in base:
        ev = np.atleast_1d(np.asarray(e["eigs"], dtype=complex))
        if system.commensurate:
            ft, detail = F.fractional_stability(ev, a)
            a_star, _ = F.critical_alpha(ev)
        else:
            ft, detail = "非同阶系统(判据不适用)", ""
            a_star, _ = F.critical_alpha(ev)
        e["ftype"] = ft
        e["fdetail"] = detail
        e["alpha_star"] = a_star
        e["alpha"] = a
        try:
            J = system.jacobian(0.0, np.asarray(e["point"])[None, :])[0]
            e["poly"] = charpoly_coeffs(J)
        except Exception:
            e["poly"] = None
    return base


def format_fractional_equilibria(eqs, alpha=None):
    """把 fractional_equilibria 的结果格式化为报告文本"""
    if not eqs:
        return "[平衡点] 未找到实平衡点"
    a = float(alpha) if alpha is not None else float(eqs[0].get("alpha", 1.0))
    lines = [f"[平衡点] 共 {len(eqs)} 个 (分数阶判据 α={a:g}):"]
    for n, e in enumerate(eqs):
        lines.append("    (" + ", ".join(f"{v:g}" for v in e["point"]) +
                     f")  整数阶类型: {e['type']}")
        if e.get("free"):
            lines.append("        [非孤立] 沿 " + ", ".join(e["free"]) +
                         " 方向连续 —— 该方向上的点都是平衡点")
        lines.append("        特征值: " +
                     ", ".join(f"{complex(z):.4f}" for z in
                               np.atleast_1d(e["eigs"])))
        if e.get("ftype"):
            lines.append(f"        分数阶(α={a:g}): {e['ftype']}"
                         + (f" —— {e['fdetail']}" if e.get("fdetail") else ""))
        if e.get("alpha_star") is not None:
            lines.append(f"        临界阶数 α* = {e['alpha_star']:.4f}"
                         f"  (α < α* 时该点渐近稳定)")
    return "\n".join(lines)


# ======================================================================
# 5. 自检: 用解析解标定 PECE
# ======================================================================
def selftest_pece(alpha=0.75, h=0.01, t_end=1.0):
    """D^α x = −t, x(0)=0 的解析解 x = −t^{α+1}/Γ(α+2)

    该问题初值相容(f(0)=0), 解光滑, PECE 应达到机器精度级。
    返回 (max_abs_err, n_steps)
    """
    import sympy as sp
    from .parser import ODESystem

    sysm = ODESystem([f"D^{alpha:g} x = -t"], variables=["x"], params={},
                     alpha=alpha)

    def rhs(t, Y):
        return -np.full(Y.shape[0], float(t))

    n = int(round(t_end / h))
    Y = pece_batch(rhs, np.zeros((1, 1)), np.array([alpha]), h, n)
    num = Y[:, 0, 0]
    t = np.arange(n + 1) * h
    exact = -(t ** (alpha + 1.0)) / float(sp.gamma(alpha + 2.0))
    return float(np.max(np.abs(num - exact))), n
