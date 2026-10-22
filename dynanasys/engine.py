# -*- coding: utf-8 -*-
"""数值引擎: 积分 / 庞加莱截面 / 分岔扫描 / Lyapunov 谱 / 平衡点

相对原有四个脚本的主要改动
--------------------------
1. 全部算法作用于通用的 ODESystem, 不再绑定 Sprott-B 方程;
2. 变分方程的 Jacobian 由 sympy 自动求导提供(原 lyapunov.py 为手推硬编码);
3. 分岔扫描与 LE 扫描改为"参数维批量向量化": N 个参数值同时推进
   (原 sprott_b_bifurcation.py 是逐个参数串行 solve_ivp);
4. 统一自检: 发散轨道自动检测/重置并计数, 结果附诊断信息。
"""
from __future__ import annotations

import numpy as np

try:
    from scipy.integrate import solve_ivp
    HAVE_SCIPY = True
except Exception:  # pragma: no cover
    HAVE_SCIPY = False


class CancelToken:
    """GUI 用于中止长计算; 也承载进度回调"""

    def __init__(self):
        self.cancelled = False
        self._progress = None

    def set_progress_cb(self, cb):
        self._progress = cb

    def report(self, frac, msg=""):
        if self._progress:
            self._progress(float(frac), str(msg))

    def check(self):
        if self.cancelled:
            raise RuntimeError("已由用户中止")


# ======================================================================
# 基础步进器
# ======================================================================
# ======================================================================
# JIT 加速调度(对标 Dynamics Solver 的"内置编译器": 把方程编译成机器码)
# ======================================================================
_FAST_SENTINEL = object()   # 表示"已尝试编译但不可用", 不再重复尝试


def _get_fast(system):
    """懒加载并缓存该系统的"整循环"编译核; 不可用返回 None(走 lambdify 路径)"""
    fast = getattr(system, "_accel_fast", _FAST_SENTINEL)
    if fast is not _FAST_SENTINEL:
        return fast
    try:
        from . import _accel
        k = _accel.make_integrator(system)
    except Exception:
        k = None
    system._accel_fast = k
    return k


def _normalize_P(system, P, N):
    if P is None:
        base = [system.params[p] for p in system.param_names]
        if not base:
            return np.zeros((N, 0))
        return np.tile(np.asarray(base, dtype=float), (N, 1))
    P = np.asarray(P, dtype=float)
    if P.ndim == 1:
        return np.broadcast_to(P, (N, P.shape[0])).copy()
    return P


def _fast_traj(system, S0, P, dt, n_steps):
    """整循环 Numba 积分; 不可用返回 None(调用方回退 lambdify)"""
    fast = _get_fast(system)
    if fast is not None and fast.traj is not None:
        try:
            return fast.traj(np.ascontiguousarray(S0, dtype=float),
                             np.ascontiguousarray(P, dtype=float),
                             float(dt), int(n_steps))
        except Exception:
            return None
    return None


def warmup_kernels(system):
    """预编译本系统的 numba 整循环核(积分 + Lyapunov), 消除首次调用的 JIT 等待。

    失败静默返回(回退 lambdify 路径仍完全可用)。建议放在后台线程调用,
    避免阻塞 GUI; 之后主线程首次使用相关功能即可直接命中已编译缓存。
    """
    try:
        from . import _accel
        if not _accel._have_numba():
            return
        # 积分核(定步长 RK4 整循环)
        k = _accel.make_integrator(system)
        if k is not None and k.traj is not None:
            S0 = np.zeros((1, system.dim), dtype=float)
            P = _normalize_P(system, None, 1)
            k.traj(np.ascontiguousarray(S0, dtype=float),
                   np.ascontiguousarray(P, dtype=float), 0.005, 32)
        # Lyapunov 核(状态 + Jacobian + 切空间 + QR, 编译最慢, 优先预热)
        lk = _accel.make_lyap_kernel(system)
        if lk is not None and lk.traj is not None:
            S0 = np.zeros((1, system.dim), dtype=float)
            P = _normalize_P(system, None, 1)
            lk.traj(np.ascontiguousarray(S0, dtype=float),
                    np.ascontiguousarray(P, dtype=float), 0.005, 16, 16)
    except Exception:
        pass


def rk4_step(system, t, s, P, dt):
    """定步长 RK4(向量化 lambdify), s 形如 (N, dim), P 形如 (N, n_par) 或 (n_par,)"""
    k1 = system.f(t, s, P)
    k2 = system.f(t + 0.5 * dt, s + 0.5 * dt * k1, P)
    k3 = system.f(t + 0.5 * dt, s + 0.5 * dt * k2, P)
    k4 = system.f(t + dt, s + dt * k3, P)
    return s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def rk4_step_var(system, t, s, V, P, dt):
    """状态 + 切空间同步推进(用于 Lyapunov 指数)"""
    k1s = system.f(t, s, P);                  k1v = system.jac_action(t, s, V, P)
    s2 = s + 0.5 * dt * k1s; V2 = V + 0.5 * dt * k1v
    k2s = system.f(t + 0.5 * dt, s2, P);      k2v = system.jac_action(t + 0.5 * dt, s2, V2, P)
    s3 = s + 0.5 * dt * k2s; V3 = V + 0.5 * dt * k2v
    k3s = system.f(t + 0.5 * dt, s3, P);      k3v = system.jac_action(t + 0.5 * dt, s3, V3, P)
    s4 = s + dt * k3s;       V4 = V + dt * k3v
    k4s = system.f(t + dt, s4, P);            k4v = system.jac_action(t + dt, s4, V4, P)
    return (s + (dt / 6.0) * (k1s + 2 * k2s + 2 * k3s + k4s),
            V + (dt / 6.0) * (k1v + 2 * k2v + 2 * k3v + k4v))


def _finite_mask(s):
    return np.all(np.isfinite(s), axis=-1)


# ======================================================================
# 1. 单条/多条轨迹积分(高精度, 用于时序图与相图)
# ======================================================================
def simulate(system, ic, t_end, n_points=14000, rtol=1e-6, atol=1e-8,
             max_step=0.0025, method="rk4", dt=0.005, token=None):
    """返回 (t, traj), traj 形如 (dim, n_points); 缺省初值缺失分量补 0

    method:
      'rk4'  (默认) 定步长 RK4 —— 与 Dynamics Solver 同级的单遍积分速度,
              非常适合可视化(相图 / 3D / 庞加莱)。
      'rk45' 自适应 Dormand-Prince(solve_ivp), 仅超高精度的特殊需求才启用。

    token:
      CancelToken 或 None —— 用于长积分的中止与进度上报。
      ⚠️ 2026-10-20 新增: 此前 runner 无条件传 `token=token`, 而本函数
      签名里没有该参数 -> `TypeError: simulate() got an unexpected keyword
      argument 'token'`, 导致 **2.0/3.0/4.0 的时序图与相图跑不出来**
      (点「开始分析」即炸)。1.0 的 runner 没传 token, 故未暴露。

      ⚠️ 中止能力的边界(有意为之, 不是遗漏):
        · `rk45` 分支 —— solve_ivp 一次性求解, **无法中途中止**;
          只在求解**前**检查一次。
        · `rk4` + Numba 核 —— `_fast_traj` 一次调用跑完所有步,
          **无法中途中止**; 只在调用**前**检查一次。
        · `rk4` 回退分支(无 Numba 时的纯 Python 循环) —— **可中途中止**,
          每 2000 步检查一次。
      即: 装 Numba 时长积分不可中止(与 1.0 行为一致);
          未装 Numba 时可中止。这是性能与可中止性的取舍, 见下 TODO。
    """
    ic = _as_ic(ic, system.dim)
    # ---- 分数阶系统: 0<α<1 转交 fengine 的 Caputo PECE 积分器 ----
    # α=1 (is_fractional=False) 自动落到下面的整数阶 rk4 路径, 与旧版一致。
    # ⚠️ 这段分派曾于 v1.5.1 的 Hermite 事件定位改造(c29d846)中被误删 ——
    #    engine.py 是八版红线文件, 一处丢失即污染全部 6 个含分数阶的版本
    #    (时序/相图/庞加莱全部退化成 α=1 积分)。已由
    #    verify_frac_integration.py 常态化盯防。
    if getattr(system, "is_fractional", False):
        from . import fengine                  # 局部导入: 避免模块级循环
        return fengine.simulate(system, ic, t_end, n_points, dt=dt,
                                token=token)
    if token is not None:
        token.check()
    if method == "rk45" and HAVE_SCIPY:
        tq = np.linspace(0.0, float(t_end), int(n_points))
        sol = solve_ivp(lambda t, y: system.f(t, y[None, :])[0],
                        (0.0, float(t_end)), ic, method="RK45",
                        t_eval=tq, rtol=rtol, atol=atol, max_step=max_step)
        if sol.success:
            return sol.t, sol.y
        # 失败则落到定步长

    # ---- 定步长 RK4(默认) ----
    t_end = float(t_end)
    n_step = int(round(t_end / dt))
    if n_step < 1:
        n_step = 1
    ts_full = np.arange(n_step + 1) * dt

    # 优先用 Numba 整循环核(一次调用跑完所有步, 对标 Dynamics Solver)
    S0 = np.array([ic], dtype=float)
    P0 = _normalize_P(system, None, 1)
    traj = _fast_traj(system, S0, P0, dt, n_step)
    if traj is None:
        # 回退: 向量化 lambdify 的逐步行进
        s = np.array([ic], dtype=float)
        traj = np.empty((n_step + 1, system.dim), dtype=float)
        traj[0] = s[0]
        for k in range(n_step):
            # 每 2000 步查一次中止(检查太频繁会拖慢纯 Python 循环)
            if token is not None and (k % 2000 == 0):
                token.check()
                token.report(0.3 * k / max(n_step, 1), "轨迹积分")
            s = rk4_step(system, ts_full[k], s, None, dt)
            traj[k + 1] = s[0]
    else:
        traj = traj[0]  # (n_step+1, dim)

    # 控制输出点数: 超出则均匀下采样, 兼顾绘图效率与文件体积
    M = traj.shape[0]
    if M > int(n_points):
        idx = np.linspace(0, M - 1, int(n_points)).round().astype(int)
        traj = traj[idx]
        ts = ts_full[idx]
    else:
        ts = ts_full
    return ts, traj.T


def simulate_multi(system, ic_list, t_end, n_points=14000, **kw):
    """多初值积分, 返回 [(t, traj, label), ...]"""
    out = []
    for ic in ic_list:
        t, traj = simulate(system, ic, t_end, n_points, **kw)
        out.append((t, traj, np.asarray(_as_ic(ic, system.dim), dtype=float)))
    return out


# ======================================================================
# 1b. 轨迹切片: 只画某个时间区间内的部分
# ======================================================================
def time_to_index(t, t0, t1):
    """把时间区间 [t0, t1] 换算成序列下标区间 (a, b), 闭区间

    以**时间值**为准而非项序号: 采样点数可变时"第2000项"对应的物理时间
    也会变, 用户按时间思考更直观(例如"跳过前 50 的瞬态")。

    容错: 越界自动夹取, t0 > t1 自动交换, 区间与轨迹无交集时取最近的
    单点(而不是返回空数组 —— 空数组会让 matplotlib 静默出空图)。
    """
    n = len(t)
    a = int(np.searchsorted(t, float(t0), side="left"))
    b = int(np.searchsorted(t, float(t1), side="right")) - 1
    a = int(np.clip(a, 0, max(n - 1, 0)))
    b = int(np.clip(b, 0, max(n - 1, 0)))
    if b < a:
        a, b = b, a
    return a, b


def slice_results(results, t0=None, t1=None):
    """把 [(t, traj, label), ...] 的每条轨迹裁到时间区间 [t0, t1]

    为什么在积分之后、绘图之前切片, 而不是改积分时长
    --------------------------------------------------
    相图/时序图里"只画某一段"的常见动机是**避开前段瞬态**或**放大后段细节**。
    若直接缩短积分时长, 轨迹起点就变了(初值不同), 画出来的是另一条轨道 —— 错。
    正确做法: 仍从初值积分满时长(瞬态照跑), 只在绘图时截取该段。

    参数
    ----
    t0, t1 : 时间值, None 表示不设界; 越界自动夹取, t0 > t1 自动交换
    返回 : 新的 results 列表(元素为新数组, 不改动原对象)
    """
    if t0 is None and t1 is None:
        return results
    t_ref = results[0][0]
    a, b = time_to_index(t_ref, t0 if t0 is not None else t_ref[0],
                         t1 if t1 is not None else t_ref[-1])
    return [(t[a:b + 1], traj[:, a:b + 1], label)
            for (t, traj, label) in results]


def _as_ic(ic, dim):
    ic = [float(v) for v in ic]
    if len(ic) < dim:
        ic = ic + [0.0] * (dim - len(ic))
    return np.asarray(ic[:dim], dtype=float)


# ======================================================================
# 2. 庞加莱截面
# ======================================================================
def poincare_section(system, ic, t_trans=100.0, t_win=300.0, dt=0.005,
                     plane_var=None, plane_val=0.0, direction="up",
                     record_var=None, token=None, event="hermite"):
    """记录轨迹穿越超平面 {plane_var = plane_val} 时的 record_var 值

    direction : 'up' 上行 / 'down' 下行 / 'both'
    event     : 穿越时刻定位方式
                'hermite' (默认) 三次 Hermite 插值 + Newton, 精度 O(dt⁴)
                'linear'            线性插值, 精度 O(dt²), 更快
    返回 (param_dummy=None, values, info) —— 单参数版本返回 values 数组与诊断字典
    """
    dim = system.dim
    pv = dim - 1 if plane_var is None else _var_index(system, plane_var)
    rv = 0 if record_var is None else _var_index(system, record_var)
    direction = (direction or "up").lower()
    use_hermite = str(event).lower() in ("hermite", "cubic", "newton")

    # dt 必须真的传给积分器。
    # v1.5.1 之前这里只把 dt 用来算 n_points(输出点数), 积分步长永远是
    # simulate 的默认 0.005 —— 于是"把 dt 调到 0.02 想提速"完全无效:
    # 步数一个不少, 只是把 400k 点下采样成 100k 点而已(实测 35s/点不变)。
    t, traj = simulate(system, ic, t_trans + t_win,
                       n_points=int((t_trans + t_win) / dt) + 1, dt=dt)
    mask_t = t >= t_trans
    # 一次性取出"瞬态之后"的轨迹。
    #
    # 【性能红线】绝不要把 traj[k][mask_t] 写进下面的逐交点循环!
    #   v1.5.1 之前正是这么写的 —— 每个交点、每个分量各复制一整条轨迹:
    #   527 交点 × 3 维 × 2 次 = 3162 次 × 30 万元素 ≈ 7.6 GB 内存搬运,
    #   实测单个参数点 3.2 秒, 而其中**真正的积分只要 0.015 秒**(numba 核)。
    #   分岔分析扫 51 个点因此要 2.6 分钟 —— 瓶颈 99.5% 在这里, 不在积分。
    T = traj[:, mask_t]                       # (dim, m) 只复制一次
    z = T[pv]
    x = T[rv]

    crossed = _crossing_indices(z, 0.0, direction, plane_val)
    # 定位精确穿越点(全向量化, 不逐交点走 Python 循环)
    if crossed.size:
        z0 = z[crossed] - plane_val
        z1 = z[crossed + 1] - plane_val
        if use_hermite:
            # 三次 Hermite: 需要两端导数 dz/dt, 一次批量取回(向量化 f)
            taus = t[mask_t]
            st0 = T[:, crossed].T                # (m, dim)
            st1 = T[:, crossed + 1].T
            tt0 = taus[crossed]
            F0 = np.asarray(system.f(tt0, st0, None), dtype=float)
            F1 = np.asarray(system.f(taus[crossed + 1], st1, None),
                            dtype=float)
            d0 = F0[:, pv]
            d1 = F1[:, pv]
            frac = _hermite_event_frac(z0, z1, d0, d1, float(dt))
        else:
            den = z0 - z1
            # den == 0 时 frac 取 0(与原实现一致), 用 np.where 避免除零警告
            frac = np.where(den != 0.0, z0 / np.where(den == 0.0, 1.0, den), 0.0)
        vals = x[crossed] + frac * (x[crossed + 1] - x[crossed])
        # 截面交点的全部分量(用于 x-y 散点图)
        pts_full = (T[:, crossed]
                    + frac * (T[:, crossed + 1] - T[:, crossed])).T
    else:
        vals = np.zeros(0, dtype=float)
        pts_full = np.zeros((0, dim), dtype=float)
    vals = np.asarray(vals, dtype=float)
    pts_full = np.asarray(pts_full, dtype=float).reshape(-1, dim)
    info = {
        "n_cross": int(vals.size),
        "plane": f"{system.variables[pv]} = {plane_val:g}",
        "record": system.variables[rv],
        "range": (float(vals.min()), float(vals.max())) if vals.size else (0.0, 0.0),
        "finite": bool(np.all(np.isfinite(traj))),
        "event": "hermite" if use_hermite else "linear",
        "pts": pts_full,          # (n_cross, dim) 全部坐标
        "traj": traj,             # 整条轨迹, 供 3D+截面示意图使用
        "t": t,
    }
    return vals, info


def _var_index(system, name):
    if isinstance(name, int):
        return name
    name = str(name)
    if name in system.variables:
        return system.variables.index(name)
    try:
        return int(name)
    except ValueError as exc:
        raise ValueError(f"变量 {name!r} 不在 {system.variables} 中") from exc


def _crossing_indices(seq, level, direction, plane_val=0.0):
    """返回满足方向条件的穿越位置 i (事件发生在 i 与 i+1 之间)"""
    s = np.asarray(seq, dtype=float) - plane_val
    if s.size < 2:
        return np.array([], dtype=int)
    a, b = s[:-1], s[1:]
    if direction == "up":
        m = (a <= level) & (b > level)
    elif direction == "down":
        m = (a >= level) & (b < level)
    else:
        m = (a - level) * (b - level) <= 0
    return np.where(m)[0]


def _hermite_event_frac(z0, z1, d0, d1, h):
    """三次 Hermite 插值求穿越时刻的归一化偏移 s/h ∈ (0,1]。

    端点值 z0, z1 与端点导数 d0, d1 (对 s 的导数), 步长 h。解

        z(s) = h00·z0 + h10·h·d0 + h01·z1 + h11·h·d1 = 0

    在 (0, h) 内用 Newton 迭代(向量化), 通常 2~3 步收敛。

    相比线性插值,精度由O(h²) 提升到 O(h⁴) —— 这是本函数存在的理由:
    **必须在向量化状态下完成**, 逐交点重积分会击穿 v1.5.1 确立的性能红线
    (那次实测: 线性插值 + 批量 = 0.015 s/点; 逐点重积分 = 3.2 s/点)。

    Parameters
    ----------
    z0, z1 : (m,) 区间两端的截面函数值(已减 plane_val)
    d0, d1 : (m,) 两端对时间 t 的导数
    h      : float 步长

    Returns
    -------
    (m,) 归一化偏移 frac, 落在 [0, 1]
    """
    z0 = np.asarray(z0, dtype=float)
    z1 = np.asarray(z1, dtype=float)
    d0 = np.asarray(d0, dtype=float) * h      # 对s 的导数
    d1 = np.asarray(d1, dtype=float) * h
    scale = np.maximum(np.abs(z0), np.abs(z1))
    scale = np.where(scale > 0.0, scale, 1.0)
    s = z0 / (z0 - z1)                        # 线性初值(等价于 frac)
    s = np.clip(s, 0.0, 1.0)
    for _ in range(12):
        s2 = s * s
        s3 = s2 * s
        # Hermite 基函数
        h00 = 2 * s3 - 3 * s2 + 1
        h10 = s3 - 2 * s2 + s
        h01 = -2 * s3 + 3 * s2
        h11 = s3 - s2
        f = h00 * z0 + h10 * d0 + h01 * z1 + h11 * d1
        df = (6 * s2 - 6 * s) * z0 + (3 * s2 - 4 * s + 1) * d0 + \
             (-6 * s2 + 6 * s) * z1 + (3 * s2 - 2 * s) * d1
        # 收敛判据: 残差相对区间尺度
        step = np.where(np.abs(df) > 1e-14 * scale, -f / np.where(
            np.abs(df) > 1e-14 * scale, df, 1.0), 0.0)
        s = np.clip(s + step, 0.0, 1.0)
        if np.all(np.abs(step) < 1e-13):
            break
    return s


# ======================================================================
# 3. 分岔扫描(参数维批量向量化)
# ======================================================================
def _param_matrix(system, scan_param, values):
    """构造 (N, n_par) 参数矩阵: 只有 scan_param 一列变化"""
    pnames = list(system.param_names)
    if scan_param not in pnames:
        raise ValueError(f"扫描参数 {scan_param!r} 不在系统参数 {pnames} 中")
    col = pnames.index(scan_param)
    base = [system.params[p] for p in pnames]
    P = np.tile(np.asarray(base, dtype=float), (len(values), 1))
    P[:, col] = np.asarray(values, dtype=float)
    return P, col


def bifurcation(system, scan_param, p_start, p_end, n_steps,
                ic=(0.95, 0.95, 0.0), t_trans=100.0, t_win=300.0, dt=0.005,
                plane_var=None, plane_val=0.0, direction="up",
                record_var=None, method="poincare", mode="fixed",
                token=None, ic_multi=None):
    """分岔扫描

    method : 'poincare' 截面法(默认, 与原程序一致) | 'max' 局部极大值法
    mode   : 'fixed' 每个参数都从同一初值出发(向量化, 快)
             'continuation' 延续法: 上一参数终态作下一参数初值(串行, 分支连续)
    ic_multi : 多初值分岔(网格化)。给二维序列(如 [[0.95,0.95,0], [2,2,0]])时,
             对**每个初值组都独立扫一遍全参数区间**, 一次算完并在结果里分组返回。
             典型用途: 比较不同吸引盆的分岔形态 —— 同一参数下两组若落进同一吸引子,
             曲线完全重合; 落进不同吸引子则分裂(后者往往比倍周期本身更有研究价值)。
             说明: 仅 'fixed' 批量路径支持多初值; 'continuation' 是串行路径,
             传了多初值会按"仅用第一组"处理并在 info 里标记。
    返回 (xs, ys, info):
             单初值 -> xs/ys 为一维数组(与历史行为完全一致)
             多初值 -> xs/ys 为 list(每元素一组的一维数组), info["n_groups"]=组数
    """
    # ---- 分数阶系统: α 与 a/b/c/d 均走真 Caputo PECE 积分 ----
    # α=1 (is_fractional=False) 自动落到下面的整数阶路径, 与旧版一致。
    # ⚠️ 同样曾于 c29d846 中被误删, 详见 simulate() 处的说明。
    if getattr(system, "is_fractional", False):
        from . import fengine
        if fengine.is_alpha_name(scan_param):
            a_start = max(float(p_start), 0.05)   # 避开 α→0 的 Caputo 奇异位
            return fengine.alpha_bifurcation(
                system, a_start, float(p_end), n_steps, ic=ic,
                t_trans=t_trans, t_win=t_win, dt=dt, plane_var=plane_var,
                plane_val=plane_val, direction=direction,
                record_var=record_var, token=token)
        return fengine.param_bifurcation(
            system, scan_param, p_start, p_end, n_steps, ic=ic,
            t_trans=t_trans, t_win=t_win, dt=dt, plane_var=plane_var,
            plane_val=plane_val, direction=direction, record_var=record_var,
            token=token, ic_multi=ic_multi, mode=mode, method=method)
    values = np.linspace(float(p_start), float(p_end), int(n_steps) + 1)
    dim = system.dim
    pv = dim - 1 if plane_var is None else _var_index(system, plane_var)
    rv = 0 if record_var is None else _var_index(system, record_var)
    ic0 = _as_ic(ic, dim)

    # ---- 多初值归一化: 统一成 [(dim,), ...] 的列表, M=1 时行为与历史完全一致 ----
    if ic_multi is not None:
        groups = [np.asarray(_as_ic(g, dim), dtype=float) for g in ic_multi]
        if not groups:
            groups = [ic0]
    else:
        groups = [ic0]
    multi = len(groups) > 1

    if mode == "continuation":
        xs, ys = [], []
        s = np.array([ic0], dtype=float)
        # 预热
        P0, col = _param_matrix(system, scan_param, [values[0]])
        for _ in range(int(t_trans / dt)):
            s = rk4_step(system, 0.0, s, P0, dt)
        for k, c in enumerate(values):
            if token:
                token.check()
                token.report(k / len(values), f"c={c:.4f}")
            P, _ = _param_matrix(system, scan_param, [c])
            s = np.array([s[0]], dtype=float)
            cur = np.array(s, dtype=float)
            prev = cur.copy()
            rec = []
            for _ in range(int(t_win / dt)):
                prev = cur.copy()
                cur = rk4_step(system, 0.0, cur, P, dt)
                if not _finite_mask(cur)[0]:
                    cur = np.array([ic0], dtype=float)
                    break
                if method == "poincare":
                    hit = _crossing_indices(np.array([prev[0, pv], cur[0, pv]]),
                                            0.0, direction, plane_val)
                    if hit.size:
                        z0 = prev[0, pv] - plane_val
                        z1 = cur[0, pv] - plane_val
                        frac = z0 / (z0 - z1) if (z0 - z1) != 0 else 0.0
                        rec.append(prev[0, rv] + frac * (cur[0, rv] - prev[0, rv]))
                        xs.append(c); ys.append(rec[-1])
                else:
                    # 局部极大: 需要三点判别, 这里用连续三点缓存
                    pass
            s = cur
        return (np.asarray(xs), np.asarray(ys),
                {"mode": "continuation", "n_points": len(xs),
                 "n_groups": 1,
                 "ic_groups_dropped": (len(groups) - 1) if multi else 0})

    # ---------------- 批量向量化(默认) ----------------
    def _batch_sample(method, group_slice):
        """对 (全部参数点 × 指定初值组) 做一次瞬态+采样, 返回 (bx列表, by列表, 组号列表)"""
        P0, col = _param_matrix(system, scan_param, values)
        N0 = len(values)
        g0, g1 = group_slice                    # 本组在展平数组中的行区间
        # 行布局: row = m*N0 + k  (先组后参数) —— 第 m 组负责参数 values[k]。
        # 因此每组各配一份完整参数网格, 纵向堆叠:
        #   P0 (N0,n_par) -> tile 成 (g*N0, n_par), 组0 占 [0,N0), 组1 占 [N0,2N0) …
        # 组号 = row // N0, 见采样处 np.nonzero(m)[0] // N0。
        P = np.tile(P0, (g1 - g0, 1)) if (g1 - g0) > 1 else P0
        N = (g1 - g0) * N0
        s = np.tile(groups[0], (N, 1))
        for gi in range(1, g1 - g0):
            s[gi * N0:(gi + 1) * N0] = groups[gi]
        n_trans = int(t_trans / dt)
        for i in range(n_trans):
            s = rk4_step(system, 0.0, s, P, dt)
            bad = ~_finite_mask(s)
            if bad.any():
                # 发散点按**所属组**重置: 必须按组切片写, 不能写 s[bad] = np.where(...)
                # —— s[bad] 取的是 (坏点数, dim), 而 np.where 永远返回整块 (N, dim),
                #    只要"部分发散"(坏点数 != N)就广播失败(1.3.8 多初值改造遗留)。
                # 1.3.7 单组时是一行 s[bad] = ic0, 不涉及形状问题, 所以那边不炸。
                for gi in range(g1 - g0):
                    sl = slice(gi * N0, (gi + 1) * N0)
                    m = bad[sl]
                    if m.any():
                        blk = s[sl]
                        blk[m] = groups[gi]
                        s[sl] = blk
            if token and i % max(1, n_trans // 20) == 0:
                token.check()
                token.report(0.3 * i / max(n_trans, 1), "瞬态积分")

        n_win = int(t_win / dt)
        bx, by, bg = [], [], []
        prev2 = None
        # 发散重置后的"静默期": 轨道尚未回到吸引子上, 期间的截面点/极大值不可信
        skip = np.zeros(N, dtype=int)
        RESET_QUIET = 100          # 静默步数
        for i in range(n_win):
            prev = s.copy()
            s = rk4_step(system, 0.0, s, P, dt)
            bad = ~_finite_mask(s)
            if bad.any():
                for gi in range(g1 - g0):
                    sl = slice(gi * N0, (gi + 1) * N0)
                    s[sl] = np.where(bad[sl][:, None], groups[gi][None, :], s[sl])
                skip[bad] = RESET_QUIET
            skip = np.maximum(skip - 1, 0)
            ok = skip == 0
            if method == "poincare":
                a = prev[:, pv] - plane_val
                b = s[:, pv] - plane_val
                if direction == "up":
                    m = (a <= 0) & (b > 0)
                elif direction == "down":
                    m = (a >= 0) & (b < 0)
                else:
                    m = a * b <= 0
                m &= ok
                # 轨迹恰好停在截面上 (a=b=0) 时无意义, 排除以防除零
                m &= (a != b)
                if m.any():
                    frac = a[m] / (a[m] - b[m])
                    bx.append(P[m, col])
                    # 组号 = 行号 // N0 (P 由 tile 铺成 [组0×N0, 组1×N0, ...])
                    # 随数据同步记录, 供 _split 精确还原各组(各步命中行数不同,
                    # 不能靠固定块长切)
                    bg.append(np.nonzero(m)[0] // N0)
                    by.append(prev[m, rv] + frac * (s[m, rv] - prev[m, rv]))
            else:  # 局部极大值法: 记录 record_var 的局部极大
                if prev2 is not None:
                    m = (prev[:, rv] > prev2[:, rv]) & (prev[:, rv] >= s[:, rv]) & ok
                    if m.any():
                        bx.append(P[m, col]); by.append(prev[m, rv])
                        bg.append(np.nonzero(m)[0] // N0)
                prev2 = prev
            if token and i % max(1, n_win // 50) == 0:
                token.check()
                token.report(0.3 + 0.7 * i / max(n_win, 1), "采样中")
        return bx, by, bg

    if not multi:
        bx, by, bg = _batch_sample(method, (0, 1))
        fallback = False
        if method == "poincare" and not bx:
            # 所选截面无穿越点(轨迹不跨越该平面) → 自动回退局部极大值法
            fallback = True
            bx, by, bg = _batch_sample("max", (0, 1))
    else:
        # 多初值: 一次把全部组铺开积分(向量化), 再按记录的组号精确切开
        bx, by, bg = _batch_sample(method, (0, len(groups)))
        fallback = False

    def _split(xs, ys, bg):
        """按记录下来的组号切分展平的 (参数值, 记录量)

        为什么要靠 bg 而非固定块长: 每个时间步只 append 该步命中的行, 各组
        命中的时刻与次数天然不同(不同吸引子的穿越频率不一样), 因此展平结果
        并非"每组等长一块"。bg 随数据同步记录了每行的组号, 按它 mask 才精确。
        """
        arr_x = np.concatenate(bx) if bx else np.array([])
        arr_y = np.concatenate(by) if by else np.array([])
        if not multi:
            return arr_x, arr_y
        gb = np.concatenate(bg) if bg else np.array([], dtype=int)
        gx, gy = [], []
        for gi in range(len(groups)):
            sel = (gb == gi)
            gx.append(arr_x[sel])
            gy.append(arr_y[sel])
        return gx, gy

    xs, ys = _split(bx, by, bg)
    n_pts = int(sum(v.size for v in xs)) if multi else int(xs.size)
    info = {
        "mode": "fixed(batch)",
        "n_points": n_pts,
        "method": "max" if fallback else method,
        "method_fallback": fallback,
        "n_steps": len(values),
        "scan_param": scan_param,
        "plane": f"{system.variables[pv]} = {plane_val:g}",
        "record": system.variables[rv],
        "n_groups": len(groups),
        "ic_groups": [g.tolist() for g in groups] if multi else None,
    }
    if multi:
        flat_y = np.concatenate([g for g in ys if g.size]) if any(
            g.size for g in ys) else np.array([])
        if flat_y.size:
            info["y_range"] = (float(flat_y.min()), float(flat_y.max()))
            info["y_range_per_group"] = [
                (float(g.min()), float(g.max())) if g.size else None for g in ys]
    elif xs.size:
        info["y_range"] = (float(ys.min()), float(ys.max()))
    return xs, ys, info


# ======================================================================
# 4. Lyapunov 指数谱(批量 + 自动 Jacobian)
# ======================================================================
def lyapunov_spectrum(system, scan_param=None, p_start=None, p_end=None,
                      n_steps=0, ic=(0.95, 0.95, 0.0), t_trans=80.0,
                      t_win=300.0, dt=0.005, param_values=None, token=None):
    """Benettin 算法 + 连续 QR 分解, 参数维批量

    给定 scan_param 与区间 -> 返回 (pvals, LE) 且 LE 形如 (N, dim) 降序排列;
    若 scan_param 为 None -> 只算单个参数点的谱, 返回 (None, LE(1,dim))
    """
    dim = system.dim
    ic0 = _as_ic(ic, dim)

    if scan_param is None:
        pvals = None
        N = 1
        S0 = np.array([ic0], dtype=float)
        P = _normalize_P(system, None, 1)
    else:
        pvals = (np.linspace(float(p_start), float(p_end), int(n_steps) + 1)
                 if param_values is None else np.asarray(param_values, dtype=float))
        P, _ = _param_matrix(system, scan_param, pvals)
        N = len(pvals)
        S0 = np.tile(ic0, (N, 1))

    n_trans = int(t_trans / dt)
    n_win = int(t_win / dt)

    # 优先用 Numba 整循环核(状态+切空间+QR 一次编译跑完, 对标 Dynamics Solver)
    try:
        from . import _accel
        kern = _accel.make_lyap_kernel(system)
    except Exception:
        kern = None
    if kern is not None:
        try:
            sums, failed = kern.traj(np.ascontiguousarray(S0, dtype=float),
                                    np.ascontiguousarray(P, dtype=float),
                                    float(dt), int(n_trans), int(n_win))
            le = sums / (n_win * dt)
            le.sort(axis=1)
            le = le[:, ::-1]                  # 降序
            le[failed == 1] = np.nan
            if pvals is None:
                return None, le[0]
            return pvals, le
        except Exception:
            kern = None                       # 编译核运行期异常 -> 回退

    # ---- 回退: 向量化 lambdify 逐步(Benettin + 连续 QR), 功能完全不变 ----
    s = S0.copy()
    for i in range(n_trans):
        s = rk4_step(system, 0.0, s, P, dt)
        bad = ~_finite_mask(s)
        if bad.any():
            s[bad] = ic0
        if token and i % max(1, n_trans // 20) == 0:
            token.check(); token.report(0.25 * i / max(n_trans, 1), "瞬态")

    V = np.broadcast_to(np.eye(dim), (N, dim, dim)).copy()
    sums = np.zeros((N, dim))
    failed = np.zeros(N, dtype=bool)
    for i in range(n_win):
        s, V = rk4_step_var(system, 0.0, s, V, P, dt)
        bad = ~_finite_mask(s)
        if bad.any():
            s[bad] = ic0
            V[bad] = np.eye(dim)
            failed |= bad
        Q, R = np.linalg.qr(V)
        diag = np.abs(np.diagonal(R, axis1=-2, axis2=-1))
        diag = np.where(diag < 1e-300, 1e-300, diag)
        # 保证 R 对角为正(消除 QR 符号歧义对数值的影响)
        sums += np.log(diag)
        V = Q
        if token and i % max(1, n_win // 100) == 0:
            token.check()
            token.report(0.25 + 0.75 * i / max(n_win, 1), "QR 迭代")

    le = sums / (n_win * dt)
    le.sort(axis=1)
    le = le[:, ::-1]                      # 降序
    le[failed] = np.nan
    if pvals is None:
        return None, le[0]
    return pvals, le


# ======================================================================
# 5. 平衡点及其局部稳定性(符号求解 + 解析 Jacobian 特征值)
# ======================================================================
def _numeric_exprs(system):
    """把参数替换成有理数近似后的右端表达式 —— 求解完备性的关键

    为什么必须先代入参数(用户实测案例)
    ----------------------------------
        dx/dt = -a*x + b*y - y*z
        dy/dt = -c*x*x*(1-x*x)
        dz/dt = -2*y + y*y              (a=2, b=4, c=0.2)

        sp.solve([带 a,b,c 的三式], [x,y,z], dict=True)
            -> [{x: 0, y: 0}]                       只有 1 个(漏 3 个)
        sp.solve([代入 a=2,b=4,c=1/5 的三式], [x,y,z], dict=True)
            -> (0,0,0) (0,2,4) (1,2,3) (-1,2,5)    4 个, 全部正确

    根因: 带符号参数时 SymPy 走"通用"分支, 遇到只含变量**真子集**的方程
    (本例 dy/dt 只含 x、dz/dt 只含 y) 会提前停止消元。代入数值后多项式
    结构明确, 消元能走到底。代价是解里不再含参数符号 —— 而平衡点本来
    就是按当前参数给出的数值结果, 没有损失。

    用有理数而不是浮点, 是为了让 solve 走精确多项式路径, 避免浮点系数
    造成的漏根/伪根; 分母限制在 10^6 以内, 防止系数爆炸拖慢求解。
    """
    import sympy as sp
    from fractions import Fraction

    subs = {}
    for name, val in getattr(system, "params", {}).items():
        try:
            f = float(val)
        except Exception:
            continue
        if not np.isfinite(f):
            continue
        sym = sp.Symbol(name, real=True)
        try:
            fr = Fraction(f).limit_denominator(10 ** 6)
            subs[sym] = sp.Rational(fr.numerator, fr.denominator)
        except Exception:
            subs[sym] = sp.Float(f)
    if not subs:
        return list(system.exprs)
    try:
        return [sp.expand(e.subs(subs)) for e in system.exprs]
    except Exception:
        return list(system.exprs)


def _solve_dicts(exprs, vs):
    """在给定表达式组上跑 sp.solve, 统一成 [{Symbol: value}, ...]"""
    import sympy as sp

    try:
        raw = sp.solve(list(exprs), list(vs), dict=True)
    except Exception:
        return []
    if isinstance(raw, dict):
        raw = [raw]
    out = []
    for s in raw or []:
        if isinstance(s, dict):
            out.append(s)
    return out


def _residual(system, pt):
    """把点代回右端函数, 返回 max|f| (用数值右端, 不依赖符号代入)"""
    try:
        fv = np.asarray(system.f(0.0, np.asarray(pt, dtype=float)), dtype=float)
    except Exception:
        return np.inf
    if fv.size == 0 or not np.all(np.isfinite(fv)):
        return np.inf
    return float(np.max(np.abs(fv)))


def _complete_solution(system, sol):
    """把(可能缺分量的)符号解补成数值点; 失败返回 None

    sp.solve 对"自由变量"的表示方式是**让该变量不出现在 dict 里** ——
    例如本例 x=0,y=0 时 z 可以任意, 返回的是 {x:0, y:0}。缺失分量统一补 0,
    这总能给出一个合法解点; 是否"非孤立"由调用方用残差试探判定
    (见 equilibria 里的 free 标记)。
    """
    import sympy as sp

    vs = list(system.var_syms)
    filled = {}
    for v in vs:
        filled[v] = sol.get(v, sp.Integer(0))

    def _free_of(val):
        return getattr(val, "free_symbols", set()) & set(vs)

    # 解分量里若还含状态变量(符号解带自由参数), 用已确定的值反复代入消解
    for _ in range(len(vs) + 1):
        changed = False
        for v in vs:
            rest = _free_of(filled[v])
            if not rest:
                continue
            sub = {u: filled[u] for u in rest if not _free_of(filled[u])}
            if sub:
                filled[v] = filled[v].subs(sub)
                changed = True
        if not changed:
            break
    # 仍有残余(循环依赖) -> 一律取 0
    for v in vs:
        if _free_of(filled[v]):
            filled[v] = filled[v].subs({u: sp.Integer(0) for u in vs})

    pt = []
    for v in vs:
        try:
            c = complex(sp.N(filled[v]))
        except Exception:
            return None
        if not (np.isfinite(c.real) and np.isfinite(c.imag)):
            return None
        if abs(c.imag) > 1e-9 * (1.0 + abs(c.real)):
            return None                      # 只保留实平衡点
        pt.append(c.real)
    return np.asarray(pt, dtype=float)


def _numeric_equilibria(system, n_starts=200, radius=None):
    """多起点 Newton 兜底: 对付符号法失效的非多项式系统(sin/exp/…)

    只返回"牛顿迭代收敛且残差足够小"的点, 是否采纳仍由调用方的残差检验
    决定, 因此不会引入伪解。
    """
    try:
        from scipy.optimize import fsolve
    except Exception:
        return []

    dim = system.dim
    if radius is None:
        pv = [abs(float(v)) for v in getattr(system, "params", {}).values()]
        radius = float(max(5.0, 2.0 * max(pv))) if pv else 5.0
    rng = np.random.default_rng(20241007)
    starts = rng.uniform(-radius, radius, size=(max(int(n_starts), 1), dim))
    starts = np.vstack([np.zeros((1, dim)), starts])

    pts = []
    for s0 in starts:
        try:
            sol, _info, ier, _msg = fsolve(
                lambda s: np.asarray(system.f(0.0, s), dtype=float),
                np.asarray(s0, dtype=float), full_output=True, xtol=1e-12)
        except Exception:
            continue
        if ier != 1:
            continue
        pts.append(np.asarray(sol, dtype=float))
    return pts


def equilibria(system, max_count=40, strict=False):
    """求 f(x)=0 的实平衡点, 并用解析 Jacobian 的特征值判稳

    求解按完备性优先的顺序分四层(见 _numeric_exprs 里的实测案例)
    ------------------------------------------------------------
    1) 参数代入数值 -> sp.solve         完备性最好, 主路径
    2) 主路径无解   -> 原符号表达式 solve 再来一次(保留旧行为)
    3) 仍无解       -> sp.nonlinsolve
    4) 仍无解       -> 数值多起点 Newton(非多项式系统的兜底)

    每个候选都要**代回右端核对残差**才被采纳(见 _residual), 所以宁可漏、
    不会错; 若某个解在某坐标方向上是自由的(连续统平衡点), 结果里用
    "非孤立"标注出来, 免得被当成孤立平衡点解读。

    strict=True 时, 只要出现"被残差检验剔除的候选"就抛异常(供自检使用)。
    """
    import sympy as sp

    if not system.autonomous:
        return []

    vs = list(system.var_syms)
    candidates = []                                  # 元素: (pt, 来源)

    def _collect(sols, tag):
        for s in sols:
            pt = _complete_solution(system, s)
            if pt is not None:
                candidates.append((pt, tag))

    _collect(_solve_dicts(_numeric_exprs(system), vs), "数值参数 solve")
    if not candidates:
        _collect(_solve_dicts(list(system.exprs), vs), "符号 solve")
    if not candidates:
        try:
            res = sp.nonlinsolve(_numeric_exprs(system), vs)
            for tup in getattr(res, "args", ()) or ():
                if isinstance(tup, tuple):
                    _collect([dict(zip(vs, tup))], "nonlinsolve")
        except Exception:
            pass
    if not candidates:
        for pt in _numeric_equilibria(system):
            candidates.append((pt, "数值 Newton"))

    rejected = 0
    out = []
    seen = []
    for pt, tag in candidates[:max(max_count * 6, 60)]:
        scale = 1.0 + float(np.max(np.abs(pt)))
        if _residual(system, pt) > 1e-7 * scale:
            rejected += 1
            continue
        if any(np.allclose(pt, s, atol=1e-7, rtol=1e-7) for s in seen):
            continue
        seen.append(pt)

        try:
            J = system.jacobian(0.0, pt[None, :])[0]
        except Exception:
            continue

        # 非孤立(连续统)判定: 沿某方向挪一步后仍满足 f=0。
        # 两个候选方向 —— 坐标轴方向(自由变量) 与 Jacobian 零特征方向
        # (平衡点是曲线/曲面时不与坐标轴对齐)。数值 Newton 得到的点不做
        # 此项判定, 否则连续统会被刷成一大堆点。
        free = []
        if tag != "数值 Newton":
            dirs = []
            for i in range(len(pt)):
                e = np.zeros_like(pt)
                e[i] = 1.0
                dirs.append((e, i))
            try:
                ev0, V0 = np.linalg.eig(J)
                ztol = 1e-8 * max(1.0, float(np.max(np.abs(ev0))))
                for k in range(len(ev0)):
                    if abs(ev0[k]) > ztol:
                        continue
                    v = np.real(V0[:, k])
                    nv = float(np.max(np.abs(v)))
                    if nv > 0:
                        dirs.append((v / nv, int(np.argmax(np.abs(v)))))
            except Exception:
                pass
            for d, idx in dirs:
                for eps in (0.5, -0.5):
                    alt = pt + eps * d
                    if _residual(system, alt) <= 1e-7 * (1.0 + np.max(np.abs(alt))):
                        nm = system.variables[idx]
                        if nm not in free:
                            free.append(nm)
                        break

        try:
            ev = np.linalg.eigvals(J)
            re = np.real(ev)
            if np.all(re < -1e-9):
                kind = "稳定(吸引)"
            elif np.all(re > 1e-9):
                kind = "不稳定(排斥)"
            elif np.any(re > 1e-9) and np.any(re < -1e-9):
                kind = "鞍点"
            else:
                kind = "临界/中心"
            item = {"point": pt, "eigs": ev, "type": kind}
            if free:
                item["free"] = free
                item["type"] = kind + "(非孤立)"
            out.append(item)
        except Exception:
            continue
        if len(out) >= max_count:
            break

    if strict and rejected:
        raise RuntimeError(
            f"有 {rejected} 个候选解未通过残差检验(可能为伪解或数值退化)")
    return out
