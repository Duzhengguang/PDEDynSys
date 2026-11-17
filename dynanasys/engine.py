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
             max_step=0.0025, method="rk4", dt=0.005, token=None,
             predictor="trapezoid"):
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
                                token=token, predictor=predictor)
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


def slice_results_each(results, windows):
    """逐轨迹独立切片: windows[i] 指定第 i 条轨迹自己的时间窗

    为什么需要"逐初值点"的窗口(「特殊设置」页签)
    ------------------------------------
    多初值叠绘时若所有轨迹共用一个全局时间窗, 稳态段会被同一条周期轨
    反复描画(几十个周期), 虚线/点划的空白被后续遍次填满 -> 线型失效,
    看上去"几条曲线是同样的线型"。给每条轨迹一个独立窗口后, 每条只画
    自己有信息量的那一段(通常是螺旋进入周期轨的瞬态 + 少量稳态),
    既避免过度绘制, 又让各条曲线的形态差异显现出来。

    与 slice_results 的关系: 后者对所有轨迹用**同一个**窗(全局), 本函数
    对每条轨迹用**各自的**窗, 两者可叠加使用(先全局后逐点)。

    参数
    ----
    windows : [(t0, t1) 或 None, ...], 长度与 results 相同
        元素为 None  -> 该条不做额外切片(保留原样)
        元素为 (t0, t1) -> 按时间值裁剪(越界自动夹取, t0>t1 自动交换)
    返回 : 新的 results 列表(元素为新数组, 不改动原对象)
    """
    if not windows:
        return results
    out = []
    for k, (t, traj, label) in enumerate(results):
        w = windows[k] if k < len(windows) else None
        if w is None:
            out.append((t, traj, label))
            continue
        t0, t1 = w
        a, b = time_to_index(t,
                             t[0] if t0 is None else t0,
                             t[-1] if t1 is None else t1)
        out.append((t[a:b + 1], traj[:, a:b + 1], label))
    return out


def estimate_period(t, traj, var=0):
    """由轨迹某一分量的相邻极大值间隔中位数估计周期

    用途(「特殊设置」页签): "只画 N 个周期"要把周期数换算成时间窗。守恒系统与
    极限环系统的周期**随振幅变化**(非线性振子的等时性只在谐振附近近似
    成立), 所以不能用一个全局周期, 必须逐条轨迹各自估计。

    参数
    ----
    t : (n,) 时间序列
    traj : (dim, n) 轨迹矩阵
    var : 用哪个分量估计(默认第 0 个)
    返回 : 周期(正浮点)或 None(点数太少 / 无明显振荡)
    """
    y = np.asarray(traj, dtype=float)[int(var)]
    tt = np.asarray(t, dtype=float)
    n = min(y.size, tt.size)
    if n < 16:
        return None
    y = y[:n]; tt = tt[:n]
    if not np.all(np.isfinite(y)):
        return None
    y = y - y.mean()
    if not np.any(y):
        return None
    # ---- 主: 自相关法(对噪声稳健, 也能分辨"没有振荡"的单调信号) ----
    P = _autocorr_period(tt, y)
    if P:
        return P
    # ---- 兜底: 相邻极大值间隔的中位数 ----
    return _peak_period(tt, y)


def _peak_period(t, y):
    """相邻极大值间隔的中位数估周期(兜底用)

    至少要 3 个极大值(2 个间隔)才认, 否则可能是单个噪声毛刺。
    """
    idx = np.nonzero((y[1:-1] > y[:-2]) & (y[1:-1] >= y[2:]))[0] + 1
    if idx.size < 3:
        return None
    gaps = np.diff(t[idx])
    gaps = gaps[gaps > 0]
    if gaps.size < 2:
        return None
    return float(np.median(gaps))


def crossing_period(t, y, level=None):
    """相邻**同向穿越**某电平的时间间隔中位数 -> 周期

    停止方式「相邻穿越间隔」用。取向上穿越(过电平后由下往上), 只认同向,
    以免把一次上下往返算成半个周期。电平缺省取信号自身的均值。

    相比自相关法, 这是**事件型**的周期估计: 对非正弦的周期振荡(极限环、
    混沌带)更可靠, 也不受窗口长度影响。
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    n = min(y.size, t.size)
    if n < 16:
        return None
    y = y[:n]; t = t[:n]
    if not np.all(np.isfinite(y)):
        return None
    if level is None:
        level = float(np.mean(y))
    above = y > level
    # 向上穿越: 上一采样点在下、当前采样点在上
    cross = np.nonzero((~above[:-1]) & above[1:])[0] + 1
    if cross.size < 2:
        return None
    gaps = np.diff(t[cross])
    gaps = gaps[gaps > 0]
    if gaps.size < 1:
        return None
    return float(np.median(gaps))


def detect_convergence(t, y, tol=0.01, win_frac=0.125):
    """检测轨迹"收敛到周期轨"的时刻 -> t_conv (未收敛则 None)

    判据(「特殊设置」页签 停止方式「收敛即停」)
    -----------------------------------
    把记录分成若干窗, 逐窗算振幅(max-min)与均值。设最后一窗的振幅为
    A_end, 从后往前找**第一个**振幅与 A_end 的相对差 > tol 的窗, 它的结束
    时刻之前即认为已稳定 —— 之后再进入的不稳定段(极限环上的收敛过程)
    不再计入。

    tol  : 相对容差(默认 1%), 越小判为收敛越晚
    返回 : 收敛时刻(浮点)或 None(始终没稳定)
    """
    y = np.asarray(y, dtype=float)
    t = np.asarray(t, dtype=float)
    n = min(y.size, t.size)
    if n < 32:
        return None
    y = y[:n]; t = t[:n]
    if not np.all(np.isfinite(y)):
        return None
    nwin = max(4, int(round(1.0 / max(win_frac, 1e-6))))
    if nwin > n // 8:
        nwin = max(4, n // 8)
    w = n // nwin
    if w < 4:
        return None
    amps = np.empty(nwin)
    for k in range(nwin):
        seg = y[k * w:(k + 1) * w]
        amps[k] = float(seg.max() - seg.min())
    a_end = amps[-1]
    if not np.isfinite(a_end) or a_end <= 0:
        return None
    rel = np.abs(amps - a_end) / a_end
    bad = np.nonzero(rel > tol)[0]
    if bad.size == 0:
        return float(t[0])                 # 一开始就稳定
    k_bad = int(bad[-1])                   # 最后一个"还没稳定"的窗
    idx = min((k_bad + 1) * w, n - 1)
    return float(t[idx])


def _autocorr_period(t, y):
    """自相关法估周期: 第一个过零点之后的**第一个内部极大值**对应的滞后

    * 为什么用自相关: 随机系统(SDE)的轨迹带噪声, 逐点找极大值会被噪声
      造出的伪峰带偏; 自相关对噪声不敏感, 是这类估计的标准做法。
    * 为什么要求"内部"极大值: 单调信号(斜坡/漂移)的自相关是单调衰减的,
      其"最大值"落在区间端点上, 那是边界效应不是周期 —— 必须排除,
      否则会给单调信号编出一个假的周期。
    * 用 FFT 做互相关(O(n log n)), 避免 np.correlate 的 O(n^2) 在长记录上卡死。
    """
    n = y.size
    if n < 16:
        return None
    size = 1
    while size < 2 * n:
        size <<= 1
    f = np.fft.rfft(y, size)
    ac = np.fft.irfft(f * np.conjugate(f))[:n]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    neg = np.nonzero(ac < 0)[0]
    if neg.size == 0:
        return None
    start = int(neg[0]) + 1
    if start + 2 >= n:
        return None
    # 取该区间的**全局最大**(周期信号的首个完整相关峰), 而不是"第一个
    # 内部极大值" —— 后者会被噪声涟漪造出的小峰骗走(实测带噪正弦就栽在
    # 这里: 第一个内部峰落在 lag=3, 而真周期在 lag=628)。
    seg = ac[start:n - 1]
    i = start + int(np.argmax(seg))
    # 必须是内部极大值(排除端点效应), 相关强度要够, 周期不应超过记录一半
    if i <= 0 or i >= n - 1:
        return None
    if not (ac[i] >= ac[i - 1] and ac[i] > ac[i + 1]):
        return None
    if ac[i] <= 0.1:
        return None
    if i >= n // 2:
        return None
    dt = float(np.median(np.diff(t))) if n > 1 else 0.0
    if dt <= 0:
        return None
    return i * dt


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
                     record_var=None, token=None, event="hermite",
                     predictor="trapezoid"):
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
                       n_points=int((t_trans + t_win) / dt) + 1, dt=dt,
                       predictor=predictor)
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


def _equilibrium_sections(system, scan_param, values, pv):
    """方案 A 辅助: 对每个扫描参数值, 求该参数下所有**实**平衡点, 返回它们在
    plane 轴(pv)上的坐标。

    返回 (len(values), Smax) 数组; 某个值若无/不足实平衡点, 对应列填 NaN —
    向量化穿越时 NaN 不命中等价于忽略该截面。

    用途: 把庞加莱截面卡在平衡点坐标上(泛化用户 Maple 的 panj=a·sqrt(1+b/c)
    技巧), 使收敛到固定点的参数区间也能被采到, 修复分岔图"收敛段空白"。
    """
    vs = list(system.var_syms)
    Smax = 8
    sec = np.full((len(values), Smax), np.nan)
    orig = system.params.get(scan_param)
    try:
        for k, c in enumerate(values):
            try:
                system.params[scan_param] = float(c)
            except Exception:
                continue
            exprs = _numeric_exprs(system)
            sols = _solve_dicts(exprs, vs)
            j = 0
            for sol in sols:
                pt = _complete_solution(system, sol)
                if pt is None:
                    continue
                try:
                    ptf = np.asarray(pt, dtype=float)
                except Exception:
                    continue
                if not np.all(np.isfinite(ptf)):
                    continue
                if _residual(system, ptf) > 1e-7 * (1.0 + np.max(np.abs(ptf))):
                    continue
                if j < Smax:
                    sec[k, j] = ptf[pv]
                    j += 1
    finally:
        if orig is None:
            system.params.pop(scan_param, None)
        else:
            system.params[scan_param] = orig
    return sec


def _newton_from(system, x0, xtol=1e-12):
    """单起点 Newton 求平衡点: 从指定初值出发, 收敛且残差合格返回解点,
    否则返回 None(调用方保留旧初值, 下一参数再试)。"""
    try:
        from scipy.optimize import fsolve
        # ⚠ system.f 支持批量输入, 一维 x 也会返回 (1,dim) —— 必须 ravel 成
        # 与 x0 同形状的一维数组, 否则 fsolve 判 ier!=1 全部失败
        # (多起点兜底 _numeric_equilibria 的 lambda 同样有此问题, 已一并修)。
        sol, _info, ier, _msg = fsolve(
            lambda s: np.asarray(system.f(0.0, s), dtype=float).ravel(),
            np.asarray(x0, dtype=float), full_output=True, xtol=xtol)
    except Exception:
        return None
    if ier != 1:
        return None
    pt = np.asarray(sol, dtype=float)
    if not np.all(np.isfinite(pt)):
        return None
    if _residual(system, pt) > 1e-7 * (1.0 + float(np.max(np.abs(pt)))):
        return None
    return pt


def _eigen_events(bx, be, values, dim):
    """分支数组上的失稳事件检测: 实特征值过零(鞍结/叉式)、共轭对过零(Hopf)"""
    import numpy as _np
    N = len(values)
    events = []
    for j in range(bx.shape[1]):
        for k in range(1, N):
            e0 = be[k - 1, j]
            e1 = be[k, j]
            if not (_np.all(_np.isfinite(e0)) and _np.all(_np.isfinite(e1))):
                continue
            scale = 1e-6 * (1.0 + max(float(_np.max(_np.abs(e0))),
                                      float(_np.max(_np.abs(e1)))))
            # 实特征值过零 -> 鞍结 / 叉式
            for a in range(dim):
                if (abs(e0[a].imag) < scale and abs(e1[a].imag) < scale
                        and _sign_cross(e0[a].real, e1[a].real)):
                    events.append({"p": _event_p(values, k, e0[a].real,
                                                 e1[a].real),
                                   "kind": "saddle-node", "branch": j,
                                   "lam": complex(e1[a])})
            # 共轭对过零 -> Hopf
            for a in range(dim):
                for b in range(a + 1, dim):
                    if (abs(e0[a] - _np.conj(e0[b])) < 10 * scale
                            and abs(e1[a] - _np.conj(e1[b])) < 10 * scale
                            and _sign_cross(e0[a].real, e1[a].real)):
                        events.append({"p": _event_p(values, k, e0[a].real,
                                                     e1[a].real),
                                       "kind": "hopf", "branch": j,
                                       "lam": complex(e1[a])})
    return events


def _eigen_spectrum_manual(system, scan_param, values, x_guesses,
                           dim, token=None):
    """手动模式: 每组初值沿参数 Newton 追踪一条分支, 要几支给几支。

    初值延续策略: 第一个参数从用户初值出发; 之后用上一参数的解作初值;
    某参数处 Newton 失败则该行 NaN(旧起点保留, 下一参数再试)。
    """
    N = len(values)
    G = []
    for j, g in enumerate(x_guesses):
        gv = np.asarray(g, dtype=float).ravel()
        if gv.size != dim:
            raise ValueError(
                f"第 {j + 1} 组平衡点初值维度为 {gv.size}, 应为 {dim}")
        G.append(gv)
    bx = np.full((N, len(G), dim), np.nan)
    be = np.full((N, len(G), dim), np.nan, dtype=complex)
    last = [g.copy() for g in G]
    orig = system.params.get(scan_param)
    try:
        for k, c in enumerate(values):
            if token:
                token.check()
                token.report(0.9 * k / max(N, 1), "平衡点特征值(手动)")
            try:
                system.params[scan_param] = float(c)
            except Exception:
                continue
            for j in range(len(G)):
                pt = _newton_from(system, last[j])
                if pt is None:
                    continue                     # 该行留 NaN, 下一参数再试
                bx[k, j] = pt
                last[j] = pt
                try:
                    J = system.jacobian(0.0, pt[None, :])[0]
                except Exception:
                    continue
                if not np.all(np.isfinite(J)):
                    continue
                ev = np.linalg.eigvals(np.asarray(J, dtype=float))
                ev = ev[np.lexsort((ev.imag, ev.real))]
                be[k, j] = ev
    finally:
        if orig is None:
            system.params.pop(scan_param, None)
        else:
            system.params[scan_param] = orig
    branches = [{"x": bx[:, j, :], "eig": be[:, j, :]}
                for j in range(len(G))]
    return {"pvals": values, "branches": branches,
            "events": _eigen_events(bx, be, values, dim),
            "n_eq_max": len(G), "mode": "manual",
            "x_guesses": [g.tolist() for g in G]}


def equilibrium_eigen_spectrum(system, scan_param, p_start, p_end, n_steps,
                               token=None, max_branches=12, x_guesses=None):
    """平衡点特征值谱(第一层): 逐参数求全部**实**平衡点, 计算解析 Jacobian 的
    特征值, 沿参数做分支延续, 并检测特征值穿越虚轴的失稳事件。

    事件判据(对每条分支相邻两个采样点):
      实特征值 Re(λ) 变号           -> "saddle-node" (鞍结/叉式, 视对称性而定)
      共轭对 Re(λ) 变号             -> "hopf"
      事件参数值由 Re(λ) 线性插值精化

    x_guesses : 手动分支模式(可选)。给 [(dim,) 初值, ...] 时每组初值沿参数
                Newton 追踪一条分支(见 _eigen_spectrum_manual), 要几支给几支;
                None/空 = 自动模式, 求出全部实平衡点并自动分支。

    返回 dict:
      pvals    : (N,) 参数值
      branches : list[dict] 每条分支
                 x   : (N, dim) 平衡点坐标(分支不存在处 NaN)
                 eig : (N, dim) complex 特征值(同上; 按 (Re, Im) 排序,
                       共轭对与实数互换处排序跳变属正常现象)
      events   : list[dict] p / kind / branch(分支序号) / lam(临界特征值)
      n_eq_max : 扫描区间内同时存在的实平衡点数峰值
      mode     : "auto" | "manual"
    """
    if not system.autonomous:
        raise ValueError("非自治系统没有平衡点特征值谱")
    if scan_param not in list(system.param_names):
        raise ValueError(f"扫描参数 {scan_param!r} 不在系统参数 "
                         f"{list(system.param_names)} 中")
    values = np.linspace(float(p_start), float(p_end), int(n_steps) + 1)
    dim = system.dim
    vs = list(system.var_syms)

    if x_guesses is not None and len(x_guesses) > 0:
        return _eigen_spectrum_manual(system, scan_param, values,
                                      x_guesses, dim, token=token)

    orig = system.params.get(scan_param)
    pts_per_p = []                       # 每个参数值: [(pt, eig), ...]
    try:
        for k, c in enumerate(values):
            if token:
                token.check()
                token.report(0.9 * k / max(len(values), 1), "平衡点特征值")
            try:
                system.params[scan_param] = float(c)
            except Exception:
                pts_per_p.append([])
                continue
            exprs = _numeric_exprs(system)
            row = []
            seen = []
            for sol in _solve_dicts(exprs, vs):
                pt = _complete_solution(system, sol)
                if pt is None:
                    continue
                try:
                    ptf = np.asarray(pt, dtype=float)
                except Exception:
                    continue
                if not np.all(np.isfinite(ptf)):
                    continue
                if _residual(system, ptf) > 1e-7 * (1.0 + np.max(np.abs(ptf))):
                    continue
                if any(np.allclose(ptf, s, atol=1e-7, rtol=1e-7) for s in seen):
                    continue
                seen.append(ptf)
                try:
                    J = system.jacobian(0.0, ptf[None, :])[0]
                except Exception:
                    continue
                if not np.all(np.isfinite(J)):
                    continue
                ev = np.linalg.eigvals(np.asarray(J, dtype=float))
                ev = ev[np.lexsort((ev.imag, ev.real))]
                row.append((ptf, ev))
            row.sort(key=lambda t: tuple(t[0]))
            pts_per_p.append(row)
    finally:
        if orig is None:
            system.params.pop(scan_param, None)
        else:
            system.params[scan_param] = orig

    N = len(values)
    M = min(max((len(r) for r in pts_per_p), default=0), max_branches)
    M = max(M, 1)
    bx = np.full((N, M, dim), np.nan)
    be = np.full((N, M, dim), np.nan, dtype=complex)
    slot_used = [False] * M
    last_j = {}     # 槽位 -> (最后有效点的 k, 坐标)
    vel_j = {}      # 槽位 -> 每步漂移速度(用于线性外推; 不足两点则无)

    for k, row in enumerate(pts_per_p):
        if k == 0:
            for i, (pt, ev) in enumerate(row[:M]):
                bx[k, i] = pt
                be[k, i] = ev
                slot_used[i] = True
                last_j[i] = (0, np.asarray(pt, dtype=float))
            continue
        # 各支预测位置: 最后有效点 + 线性外推(可跨越孤立缺口)
        preds = {}
        for j in range(M):
            if j not in last_j:
                continue
            k0, x0 = last_j[j]
            v = vel_j.get(j)
            preds[j] = (x0 + v * (k - k0)) if v is not None else x0
        pairs = []
        for j, xp in preds.items():
            dp = abs(float(values[k] - values[last_j[j][0]]))
            # 半径随参数步长自适应: 粗网格下相邻参数间平衡点位移更大
            cap = (0.25 + 2.0 * dp) * (1.0 + float(np.linalg.norm(xp)))
            for i, (pt, _ev) in enumerate(row):
                d = float(np.linalg.norm(np.asarray(pt) - xp))
                if d <= cap:
                    pairs.append((d, j, i))
        pairs.sort()
        used_prev, used_new = set(), set()
        for _d, j, i in pairs:
            if j in used_prev or i in used_new:
                continue
            used_prev.add(j)
            used_new.add(i)
            pt, ev = row[i]
            k0, x0 = last_j[j]
            vel_j[j] = (np.asarray(pt, dtype=float) - x0) / (k - k0)
            last_j[j] = (k, np.asarray(pt, dtype=float))
            bx[k, j] = pt
            be[k, j] = ev
        for i, (pt, ev) in enumerate(row):
            if i in used_new:
                continue
            for j in range(M):                    # 新分支 -> 从未用过的槽位
                if not slot_used[j]:
                    slot_used[j] = True
                    bx[k, j] = pt
                    be[k, j] = ev
                    last_j[j] = (k, np.asarray(pt, dtype=float))
                    vel_j.pop(j, None)
                    used_new.add(i)
                    break

    branches = [{"x": bx[:, j, :], "eig": be[:, j, :]} for j in range(M)
                if slot_used[j]]
    return {"pvals": values, "branches": branches,
            "events": _eigen_events(bx, be, values, dim),
            "n_eq_max": max((len(r) for r in pts_per_p), default=0),
            "mode": "auto"}


def _sign_cross(r0, r1):
    """Re(λ) 在相邻两采样间穿越 0: 严格变号, 或恰好落在网格点上 (=0)。
    用 <= 而非严格 <0: 否则穿越点恰在采样值上时(如步长 0.01 的 μ=0)
    两个相邻对的乘积都是 0, 事件被整体漏掉。"""
    return (r0 < 0.0 <= r1) or (r1 < 0.0 <= r0)


def _event_p(values, k, r0, r1):
    """特征值实部在 [k-1, k] 两采样间线性变号 -> 插值出事件参数值"""
    denom = r0 - r1
    frac = 0.0 if abs(denom) < 1e-300 else r0 / denom
    frac = min(max(frac, 0.0), 1.0)
    return float(values[k - 1] + frac * (values[k] - values[k - 1]))


def format_eigen_spectrum_report(spec, pname):
    """平衡点特征值谱扫描 -> 文本报告"""
    pvals = np.asarray(spec["pvals"], dtype=float)
    kind_cn = {"saddle-node": "鞍结/叉式 (实λ过零)",
               "hopf": "Hopf (共轭对过零)"}
    lines = [f"平衡点特征值谱: 参数 {pname} ∈ [{pvals[0]:.6g}, "
             f"{pvals[-1]:.6g}], {len(pvals)} 点"]
    if spec.get("mode") == "manual":
        gs = spec.get("x_guesses", [])
        lines.append(f"模式: 手动指定 {len(gs)} 支 (按初值顺序: "
                     + "; ".join("(" + ", ".join(f"{v:.6g}" for v in g)
                                 + ")" for g in gs) + ")")
    else:
        lines.append("模式: 自动求全部实平衡点")
    lines.append(f"同时存在的实平衡点数峰值: {spec['n_eq_max']}")
    lines.append("")
    if spec["events"]:
        lines.append("失稳事件 (特征值穿越虚轴):")
        for ev in sorted(spec["events"], key=lambda e: e["p"]):
            lam = ev["lam"]
            sgn = "+" if lam.imag >= 0 else "-"
            lines.append(
                f"  [{kind_cn.get(ev['kind'], ev['kind'])}] "
                f"{pname} ≈ {ev['p']:.6g}  分支 {ev['branch'] + 1}, "
                f"λ ≈ {lam.real:.4g} {sgn} {abs(lam.imag):.4g}i")
    else:
        lines.append("扫描区间内未检测到特征值穿越虚轴 (各分支全程稳定/不稳定)")
    lines.append("")
    for j, br in enumerate(spec["branches"]):
        x = br["x"]
        fin = np.all(np.isfinite(x), axis=1)
        if not fin.any():
            continue
        k0 = int(np.argmax(fin))
        k1 = len(pvals) - 1 - int(np.argmax(fin[::-1]))
        seg = f"分支 {j + 1}: {pname} ∈ [{pvals[k0]:.6g}, {pvals[k1]:.6g}]"
        if fin[k1]:
            seg += (", 区间末端平衡点 x ≈ ("
                    + ", ".join(f"{v:.4g}" for v in x[k1]) + ")")
        lines.append(seg)
    return "\n".join(lines)


def imfos_scan(system, scan_param, p_start, p_end, n_steps,
               orders=None, max_den=100, token=None):
    """非同阶系统的 IMFOS 扫描 (Deng-Li-Lu / Tavazoei-Haeri 2008)

    对参数 scan_param 的每个取值:
      1. 若是系统参数名 -> 改该参数, 重新求平衡点; 各方程阶数固定为 orders
      2. 若是某阶数下标 (int) -> 固定系统参数, 只改该方程阶数, 平衡点不变
                                 (Caputo 平衡点条件 f(x*)=0 与 α 无关)
    每个点求全部实平衡点, 对每支算 IMFOS = π/(2M) − min|arg λ|。

    返回 dict:
      pvals   : (N,) 扫描参数值
      imfos   : (N, Smax) 每支平衡点的 IMFOS (无解填 NaN)
      M       : (N,) 每点的分母 lcm (随有理近似跳变)
      n_eq_max: 同时存在的实平衡点数峰值
      branches: 每支的 IMFOS 有限段起止下标
      zero_cross: [(p, branch)] IMFOS 过零点 (混沌可能性边界, 网格近似)

    注意: 过零点是分母 ≤ max_den 的网格近似, 不是解析精确临界值。
    """
    from . import incommensurate as _inc

    pvals = np.linspace(float(p_start), float(p_end), int(n_steps))
    base_orders = list(orders) if orders is not None else list(
        getattr(system, "orders", [1.0] * system.dim))
    is_order_scan = isinstance(scan_param, int)
    if not is_order_scan and scan_param not in getattr(system, "param_names", {}):
        raise ValueError(f"扫描参数 {scan_param!r} 不在系统参数中")
    N = len(pvals)
    Smax = 0
    imfos_rows = []
    M_rows = []

    vs = list(system.var_syms)
    orig_param = None if is_order_scan else system.params.get(scan_param)
    try:
        for k, val in enumerate(pvals):
            if token is not None and hasattr(token, "report"):
                token.report(0.9 * k / max(N, 1), "IMFOS 扫描")
            orders_k = base_orders.copy()
            if is_order_scan:
                # 扫阶: 系统参数保持原值, 只更新对应方程的阶数。
                # Caputo 平衡点条件 f(x*)=0 与 α 无关, 故无需重算平衡点。
                if not 0 <= scan_param < len(orders_k):
                    raise ValueError(
                        f"扫描阶数下标 {scan_param} 越界, 应为 0..{len(orders_k)-1}")
                orders_k[scan_param] = float(val)
            else:
                # 扫系统参数: 临时改参数并重算符号表达式
                system.params[scan_param] = float(val)
            exprs = _numeric_exprs(system)
            pts = []
            seen = []
            for sol in _solve_dicts(exprs, vs):
                pt = _complete_solution(system, sol)
                if pt is None:
                    continue
                try:
                    ptf = np.asarray(pt, dtype=float)
                except Exception:
                    continue
                if not np.all(np.isfinite(ptf)):
                    continue
                if _residual(system, ptf) > 1e-7 * (1.0 + np.max(np.abs(ptf))):
                    continue
                if any(np.allclose(ptf, s, atol=1e-7, rtol=1e-7) for s in seen):
                    continue
                seen.append(ptf)
                pts.append(ptf)
            Smax = max(Smax, len(pts))
            row = []
            for pt in pts:
                try:
                    J = np.asarray(system.jacobian(0.0, pt[None, :])[0], dtype=float)
                    r = _inc.incommensurate_stability(J, orders_k, max_den=max_den)
                    row.append(r["imfos"])
                    M_rows.append(r["M"])
                except Exception:
                    row.append(float("nan"))
                    M_rows.append(0)
            imfos_rows.append(row)
    finally:
        if not is_order_scan and orig_param is not None:
            system.params[scan_param] = orig_param

    imfos = np.full((N, Smax), np.nan, dtype=float)
    for k, row in enumerate(imfos_rows):
        imfos[k, :len(row)] = row
    # M 随有理近似逐点/逐支跳变, 用 (N,Smax) 数组完整保留
    M_arr = np.zeros((N, Smax), dtype=int)
    idx = 0
    for k, row in enumerate(imfos_rows):
        for j in range(len(row)):
            if idx < len(M_rows):
                M_arr[k, j] = M_rows[idx]
            idx += 1

    # 每支有限段与过零点
    branches = []
    zero_cross = []
    for j in range(Smax):
        fin = np.isfinite(imfos[:, j])
        if not fin.any():
            branches.append({"index": j, "k0": None, "k1": None})
            continue
        k0 = int(np.argmax(fin))
        k1 = N - 1 - int(np.argmax(fin[::-1]))
        branches.append({"index": j, "k0": k0, "k1": k1})
        for k in range(k0, k1):
            a, b = imfos[k, j], imfos[k + 1, j]
            if np.isfinite(a) and np.isfinite(b) and a * b < 0.0:
                t = a / (a - b)
                pc = float(pvals[k] + t * (pvals[k + 1] - pvals[k]))
                zero_cross.append({"p": pc, "branch": j, "from": float(a), "to": float(b)})

    return {
        "pname": scan_param,
        "pvals": pvals,
        "imfos": imfos,
        "M": M_arr,
        "n_eq_max": Smax,
        "branches": branches,
        "zero_cross": zero_cross,
        "orders": base_orders,
        "max_den": max_den,
        "is_order_scan": is_order_scan,
    }


def format_imfos_scan_report(spec):
    """IMFOS 扫描 -> 文本报告"""
    pvals = np.asarray(spec["pvals"], dtype=float)
    pname = spec["pname"]
    pname_s = f"第 {pname + 1} 方程阶数 α" if spec["is_order_scan"] else str(pname)
    lines = [f"非同阶 IMFOS 扫描: {pname_s} ∈ [{pvals[0]:.6g}, {pvals[-1]:.6g}], "
             f"{len(pvals)} 点",
             f"阶数 α = ({', '.join(f'{o:g}' for o in spec['orders'])}), "
             f"分母上限 {spec['max_den']}",
             "判据: IMFOS ≥ 0 平衡点不稳定(可能混沌, 非充分); <0 稳定(无混沌)",
             ""]
    if spec["zero_cross"]:
        lines.append(f"IMFOS 过零点 (混沌可能性边界, 网格近似) 共 "
                     f"{len(spec['zero_cross'])} 处:")
        for z in sorted(spec["zero_cross"], key=lambda e: e["p"]):
            lines.append(f"  {pname_s} ≈ {z['p']:.6g}  分支 {z['branch'] + 1}, "
                         f"IMFOS {z['from']:+.5f} → {z['to']:+.5f}")
    else:
        lines.append("扫描区间内 IMFOS 未过零 (各分支全程稳定或全程不稳定)")
    lines.append("")
    lines.append("注: 扫阶时 M=lcm(分母)会随有理近似跳变, 过零点是网格近似。")
    return "\n".join(lines)



def _sec_index(system, pv):
    """截面坐标 = 除第 pv 维以外各分量的下标(顺序保持原样)"""
    return [i for i in range(system.dim) if i != pv]


def _sec_to_state(system, cvec, pv, level):
    """截面坐标 (dim-1,) -> 全状态 (dim,), 截面分量强制取 level"""
    x = np.empty(system.dim, dtype=float)
    x[_sec_index(system, pv)] = np.asarray(cvec, dtype=float).ravel()
    x[pv] = float(level)
    return x


def _state_to_sec(system, x, pv):
    """全状态 (dim,) -> 截面坐标 (dim-1,)"""
    return np.asarray([x[i] for i in _sec_index(system, pv)], dtype=float)


def _poincare_map_multi(system, X, P, pv, level, direction, dt, t_max):
    """N 条轨道(都从截面上出发)**各自**推进到下一次穿越, 返回 (Y, T, ok)。

    Y : (N, dim) 落点(强制贴回截面, 消除插值残差)
    T : (N,)     飞行时间(该轨道的首次返回时间)
    ok: (N,)     bool, False = 超过 t_max 仍未返回 / 发散
    起点 t=0 处就在截面上, 因此第一步不判穿越(否则会立刻假返回)。
    穿越时刻用三次 Hermite(值+端点导数)求根, 落点逐分量 Hermite 插值。
    """
    dim = system.dim
    Xc = np.array(X, dtype=float)
    N = Xc.shape[0]
    PP = _normalize_P(system, P, N)
    lvl = float(level)
    out = np.full((N, dim), np.nan)
    tfly = np.full(N, np.nan)
    done = np.zeros(N, dtype=bool)
    t_el = np.zeros(N)
    z_prev = Xc[:, pv] - lvl
    n_max = max(int(np.ceil(float(t_max) / dt)), 2)
    first = True
    for _ in range(n_max):
        k1 = np.asarray(system.f(0.0, Xc, PP), dtype=float)
        k2 = np.asarray(system.f(0.0, Xc + 0.5 * dt * k1, PP), dtype=float)
        k3 = np.asarray(system.f(0.0, Xc + 0.5 * dt * k2, PP), dtype=float)
        k4 = np.asarray(system.f(0.0, Xc + dt * k3, PP), dtype=float)
        Xn = Xc + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        bad = ~np.all(np.isfinite(Xn), axis=1)
        if bad.any():                       # 发散轨道冻结, 最终记 ok=False
            Xn[bad] = Xc[bad]
        kk = np.asarray(system.f(0.0, Xn, PP), dtype=float)
        kk[bad] = 0.0
        z_new = Xn[:, pv] - lvl
        cross = np.zeros(N, dtype=bool)
        if not first:
            if direction == "up":
                cross = (z_prev <= 0.0) & (z_new > 0.0)
            elif direction == "down":
                cross = (z_prev >= 0.0) & (z_new < 0.0)
            else:
                cross = (z_prev * z_new <= 0.0) & (z_prev != z_new)
            cross &= ~done
        first = False
        if cross.any():
            ii = np.where(cross)[0]
            s = np.asarray(_hermite_event_frac(z_prev[ii], z_new[ii],
                                               k1[ii, pv], kk[ii, pv],
                                               float(dt)), dtype=float)
            s = np.clip(np.where(np.isfinite(s), s, 0.0), 0.0, 1.0)
            s2 = s * s
            s3 = s2 * s
            h00 = 2.0 * s3 - 3.0 * s2 + 1.0
            h10 = s3 - 2.0 * s2 + s
            h01 = -2.0 * s3 + 3.0 * s2
            h11 = s3 - s2
            Y = (h00[:, None] * Xc[ii] + h10[:, None] * (dt * k1[ii])
                 + h01[:, None] * Xn[ii] + h11[:, None] * (dt * kk[ii]))
            Y[:, pv] = lvl
            out[ii] = Y
            tfly[ii] = t_el[ii] + s * dt
            done[ii] = True
        if done.all():
            break
        Xc = np.where(done[:, None], Xc, Xn)
        z_prev = np.where(done, z_prev, z_new)
        t_el = np.where(done, t_el, t_el + dt)
    return out, tfly, done


def _floquet_jac(system, c, pv, level, direction, dt, t_max, h_rel=1e-6):
    """在截面坐标 c 处求 Poincaré 映射值 P(c) 与 Jacobian J(截面内中心差分)

    返回 (P(c), J, T) 或 None(参考轨道未返回 / 某扰动轨道失败)。
    扰动只加在截面坐标上(第 pv 分量固定为 level), 因此 J 天然是
    (dim-1)×(dim-1), 已排除沿流向的平凡乘子 +1。
    """
    n = system.dim - 1
    c = np.asarray(c, dtype=float).ravel()
    hs = h_rel * (1.0 + np.abs(c))
    mats = [c]
    for i in range(n):
        d = np.zeros(n)
        d[i] = hs[i]
        mats.append(c + d)
        mats.append(c - d)
    X = np.array([_sec_to_state(system, m, pv, level) for m in mats])
    Y, T, ok = _poincare_map_multi(system, X, None, pv, level, direction,
                                   dt, t_max)
    if not ok[0]:
        return None
    J = np.empty((n, n))
    for i in range(n):
        if not (ok[1 + 2 * i] and ok[2 + 2 * i]):
            return None
        J[:, i] = (_state_to_sec(system, Y[1 + 2 * i], pv)
                   - _state_to_sec(system, Y[2 + 2 * i], pv)) / (2.0 * hs[i])
    if not np.all(np.isfinite(J)):
        return None
    return _state_to_sec(system, Y[0], pv), J, float(T[0])


def _floquet_fixed_point(system, c0, pv, level, direction, dt, t_max,
                         tol=1e-9, max_iter=20, token=None):
    """Newton 打靶求 Poincaré 映射的不动点(即 周期-1 轨道), 带阻尼线搜索。

    返回 {"c", "T", "res", "J", "it"} 或 None。
    """
    n = system.dim - 1
    c = np.asarray(c0, dtype=float).ravel().copy()
    best = None
    for it in range(max_iter):
        if token:
            token.check()
        r = _floquet_jac(system, c, pv, level, direction, dt, t_max)
        if r is None:
            break
        y, J, T = r
        g = y - c
        gn = float(np.linalg.norm(g))
        if best is None or gn < best[0]:
            best = (gn, c.copy(), T, J)
        if gn <= tol * (1.0 + float(np.linalg.norm(c))):
            return {"c": c, "T": T, "res": gn, "J": J, "it": it}
        try:
            dc = np.linalg.solve(J - np.eye(n), -g)
        except np.linalg.LinAlgError:
            dc = np.linalg.lstsq(J - np.eye(n), -g, rcond=None)[0]
        if not np.all(np.isfinite(dc)):
            break
        lam = 1.0
        moved = False
        for _ in range(4):                  # 阻尼: 残差必须真的下降
            cc = c + lam * dc
            Y, _T2, ok = _poincare_map_multi(
                system, _sec_to_state(system, cc, pv, level)[None, :],
                None, pv, level, direction, dt, t_max)
            if ok[0]:
                g2 = _state_to_sec(system, Y[0], pv) - cc
                if float(np.linalg.norm(g2)) < gn:
                    c = cc
                    moved = True
                    break
            lam *= 0.5
        if not moved:
            break
    if best is not None:
        gn, cb, Tb, Jb = best
        if gn <= 1e-6 * (1.0 + float(np.linalg.norm(cb))):
            return {"c": cb, "T": Tb, "res": gn, "J": Jb, "it": -1}
    return None


def _section_seed(system, ic, pv, level, direction, t_trans, dt):
    """长时间积分后取**最后**一个截面落点作初值(适合已收敛的稳定周期轨道)"""
    ic = _as_ic(ic, system.dim)
    npts = max(int(float(t_trans) / dt) + 1, 4)
    _t, traj = simulate(system, ic, float(t_trans), n_points=npts, dt=dt)
    z = np.asarray(traj[pv], dtype=float) - float(level)
    idx = _crossing_indices(z, 0.0, direction, 0.0)
    if not idx.size:
        return None
    i = int(idx[-1])
    den = z[i] - z[i + 1]
    frac = float(z[i] / den) if den != 0.0 else 0.0
    x = np.asarray(traj[:, i] + frac * (traj[:, i + 1] - traj[:, i]),
                   dtype=float)
    x[pv] = float(level)
    return x


def _floquet_events(branches, values, n_mul):
    """乘子穿越单位圆 -> 失稳事件

    相邻参数点上把乘子做最近邻配对(保证延续性), 再判 |λ| 是否跨 1:
      |λ| 跨 1 且穿点接近 -1 -> "flip"(倍周期)
      |λ| 跨 1 且穿点接近 +1 -> "cycle-fold"(周期轨道鞍结)
      |λ| 跨 1 且穿点为复对 -> "neimark-sacker"(环面/准周期)
    事件参数值由 |λ| 线性插值精化。
    """
    events = []
    for j, br in enumerate(branches):
        E = br["eig"]
        for k in range(1, len(values)):
            e0, e1 = E[k - 1], E[k]
            if not (np.all(np.isfinite(e0)) and np.all(np.isfinite(e1))):
                continue
            used = [False] * n_mul
            for a in range(n_mul):
                pick, pd = None, None
                for b in range(n_mul):
                    if used[b]:
                        continue
                    d = float(abs(e1[a] - e0[b]))
                    if pd is None or d < pd:
                        pick, pd = b, d
                if pick is None:
                    continue
                used[pick] = True
                b0, b1 = e0[pick], e1[a]
                m0, m1 = float(abs(b0)), float(abs(b1))
                if (m0 - 1.0) * (m1 - 1.0) > 0.0 or m0 == m1:
                    continue
                t = (1.0 - m0) / (m1 - m0)
                p = float(values[k - 1] + t * (values[k] - values[k - 1]))
                rel_im = abs(b1.imag) / max(m1, 1e-12)
                if rel_im > 0.25:
                    kind = "neimark-sacker"
                elif b1.real < 0.0:
                    kind = "flip"
                else:
                    kind = "cycle-fold"
                events.append({"p": p, "kind": kind, "branch": j,
                               "lam": complex(b1)})
    return events


def _floquet_warmup(system, c0, pv, level, direction, dt, t_max,
                    n_iter=60, tol=1e-4):
    """打靶预热: 沿映射迭代把初值带到吸引周期轨道附近。

    Newton 打靶只保证局部收敛; 远处初值(或截面方向不匹配)时先沿映射
    迭代若干次, 稳定轨道会自动被吸到不动点邻域。不稳定轨道不会被吸到,
    此时调用方应回退用原始初值直接 Newton。
    """
    c = np.asarray(c0, dtype=float).ravel().copy()
    prev = c
    for _ in range(n_iter):
        Y, _T, ok = _poincare_map_multi(
            system, _sec_to_state(system, c, pv, level)[None, :],
            None, pv, level, direction, dt, t_max)
        if not ok[0]:
            return c
        c = _state_to_sec(system, Y[0], pv)
        if float(np.linalg.norm(c - prev)) < tol * (1.0 + float(np.linalg.norm(c))):
            return c
        prev = c
    return c

def _floquet_is_equilibrium(system, c, pv, level, eq_tol=1e-6):
    """截面不动点 c 是否为平衡点(鬼解): 全状态速度场范数 ≈ 0"""
    xs = _sec_to_state(system, c, pv, level)[None, :]
    PP = _normalize_P(system, None, 1)
    fv = np.asarray(system.f(0.0, xs, PP), dtype=float).ravel()
    return float(np.linalg.norm(fv)) <= eq_tol * (1.0 + float(np.linalg.norm(xs)))

def _floquet_avoid_equilibrium(system, ceq, cinit, pv, level, direction,
                               dt, t_max, tol, eq_tol):
    """已知 ceq 是平衡点(鬼不动点), 尝试若干离开平衡点的初值, 预热后打靶,
    返回首个非平衡点不动点 dict, 否则 None。

    平衡点本身会被 Poincaré 映射原样送回, 预热无法脱离; 必须在截面内沿各轴
    方向扰动一个非零点, 让轨道先落到真实极限环上再 Newton。
    """
    n = system.dim - 1
    cands = []
    if cinit is not None:
        cands.append(np.asarray(cinit, dtype=float).ravel())
    base = np.asarray(ceq, dtype=float).ravel()
    for mag in (0.1, 0.5):
        for i in range(n):
            e = np.zeros(n)
            e[i] = mag
            cands.append(base + e)
            cands.append(base - e)
    for c in cands:
        cw = _floquet_warmup(system, c, pv, level, direction, dt, t_max)
        fp = _floquet_fixed_point(system, cw, pv, level, direction, dt, t_max,
                                  tol=tol)
        if fp is None:
            continue
        if not _floquet_is_equilibrium(system, fp["c"], pv, level, eq_tol):
            return fp
    return None


def _proper_divisors(m):
    """m 的所有真因子 (1 <= d < m, d|m)"""
    return [d for d in range(1, m) if m % d == 0]


def _poincare_map_k(system, c, pv, level, direction, dt, t_max, m):
    """迭代 Poincaré 截面映射 m 次, 返回 P^m(c) 的截面坐标与累计飞行时间。

    m=1 等价于单次 _poincare_map_multi; m>1 用于定位 period-m 周期轨道
    (满足 P^m(c)=c 的解)。每次迭代从落点继续, first 重置避免假返回。
    起点 t=0 在截面上, 因此每段第一步不判穿越。
    """
    x = _sec_to_state(system, c, pv, level)[None, :]
    total = 0.0
    for _ in range(int(m)):
        Y, T, ok = _poincare_map_multi(system, x, None, pv, level, direction,
                                       dt, t_max)
        if not ok[0]:
            return None, None
        total += float(T[0])
        x = Y                      # Y 已是 (N, dim), 直接作为下一轮输入
    return _state_to_sec(system, Y[0], pv), total


def _poincare_map_k_multi(system, C, pv, level, direction, dt, t_max, m):
    """N 个截面起点**一起**迭代 P^m(m 段批量推进), 返回 (Ysec, T, ok)。

    Ysec: (N, dim-1) 各起点的 P^m 落点(截面坐标)
    T   : (N,)       各起点累计飞行时间
    ok  : (N,)       bool, False = 某段超时未返回 / 发散(该起点冻结)
    每段内部就是一次 _poincare_map_multi 批量飞行(段内代价 = 最慢者),
    把原来 5×m 次单轨串行飞行压成 m 次批量飞行 —— 级联打靶提速 ~5×。
    """
    C = np.atleast_2d(np.asarray(C, dtype=float))
    N = C.shape[0]
    X = np.array([_sec_to_state(system, c, pv, level) for c in C])
    total = np.zeros(N)
    ok = np.ones(N, dtype=bool)
    for _ in range(int(m)):
        Y, T, okk = _poincare_map_multi(system, X, None, pv, level,
                                        direction, dt, t_max)
        ok &= okk
        X = np.where(ok[:, None], Y, X)          # 失败者冻结在原处
        total = np.where(ok, total + np.nan_to_num(T), total)
    Ysec = np.array([_state_to_sec(system, x, pv) for x in X])
    return Ysec, total, ok


def _floquet_jac_k(system, c, pv, level, direction, dt, t_max, m, h_rel=1e-6):
    """黑箱求 P^m 在截面坐标 c 处的值与 Jacobian(中心差分, 批量推进)。

    仅用于 P^m(c)=c 的 Newton 求根方向(以及变分 Jacobian 失败时的回退);
    真实 Floquet 乘子由 _floquet_monodromy 计算(λ 而非 λ^m)。
    参考 + 2n 条扰动共 2n+1 个起点**一次批量**飞 m 段(原为 5×m 次单轨串行)。
    """
    n = system.dim - 1
    c = np.asarray(c, dtype=float).ravel()
    hs = h_rel * (1.0 + np.abs(c))
    mats = [c]
    for i in range(n):
        d = np.zeros(n)
        d[i] = hs[i]
        mats.append(c + d)
        mats.append(c - d)
    Y, T, ok = _poincare_map_k_multi(system, np.array(mats), pv, level,
                                     direction, dt, t_max, m)
    if not ok[0] or not np.all(np.isfinite(Y[0])):
        return None
    J = np.empty((n, n))
    for i in range(n):
        if not (ok[1 + 2 * i] and ok[2 + 2 * i]):
            return None
        J[:, i] = (Y[1 + 2 * i] - Y[2 + 2 * i]) / (2.0 * hs[i])
    if not np.all(np.isfinite(J)):
        return None
    return Y[0], J, float(T[0])


def _floquet_map_var(system, c, pv, level, direction, dt, t_max, m):
    """变分方程求 P^m 的值与 Jacobian: 状态 s 与变分矩阵 V 一起 RK4 推进,
    穿越 m 次截面(每段与 _poincare_map_multi 相同的 Hermite 三次插值定位)。

    每次穿越处 V 用同一 Hermite 基插值到穿越时刻, 再左乘投影阵
    Q = I − f·nᵀ/(nᵀf) (n = e_pv, f = 穿越点向量场), 使 V 始终把截面切空间
    映到切空间。返回 (c_next (n,), J (n,n) 截面 Jacobian, T 累计飞行时间)
    或 None。J = V[非 pv 行][:, 非 pv 列] —— 一次飞行同时给出残差与 Jacobian,
    取代 FD 的 5×m 条轨迹。乘子仍由 _floquet_monodromy 单独计算(口径不变)。
    """
    dim = system.dim
    sec_idx = _sec_index(system, pv)
    s = _sec_to_state(system, c, pv, level)
    V = np.eye(dim)
    lvl = float(level)
    total = 0.0
    n_max = max(int(np.ceil(float(t_max) / dt)), 2)
    first = True
    z_prev = s[pv] - lvl
    cnt = 0
    for _ in range(n_max):
        # RK4: [s; V] 联合推进 (V' = J(s)·V)
        f1 = np.asarray(system.f(0.0, s, None), dtype=float).ravel()
        J1 = np.asarray(system.jac_action(0.0, s, V[None], None),
                        dtype=float)[0]
        s2 = s + 0.5 * dt * f1
        V2 = V + 0.5 * dt * J1
        f2 = np.asarray(system.f(0.0, s2, None), dtype=float).ravel()
        J2 = np.asarray(system.jac_action(0.0, s2, V2[None], None),
                        dtype=float)[0]
        s3 = s + 0.5 * dt * f2
        V3 = V + 0.5 * dt * J2
        f3 = np.asarray(system.f(0.0, s3, None), dtype=float).ravel()
        J3 = np.asarray(system.jac_action(0.0, s3, V3[None], None),
                        dtype=float)[0]
        s4 = s + dt * f3
        V4 = V + dt * J3
        f4 = np.asarray(system.f(0.0, s4, None), dtype=float).ravel()
        J4 = np.asarray(system.jac_action(0.0, s4, V4[None], None),
                        dtype=float)[0]
        sn = s + (dt / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4)
        Vn = V + (dt / 6.0) * (J1 + 2.0 * J2 + 2.0 * J3 + J4)
        if not (np.all(np.isfinite(sn)) and np.all(np.isfinite(Vn))):
            return None
        z_new = sn[pv] - lvl
        cross = False
        if not first:
            if direction == "up":
                cross = (z_prev <= 0.0) and (z_new > 0.0)
            elif direction == "down":
                cross = (z_prev >= 0.0) and (z_new < 0.0)
            else:
                cross = (z_prev * z_new <= 0.0) and (z_prev != z_new)
        if cross:
            # 端点导数取步骤末端 sn(与 _poincare_map_multi 的 kk 一致)
            ff = np.asarray(system.f(0.0, sn, None), dtype=float).ravel()
            JVn = np.asarray(system.jac_action(0.0, sn, Vn[None], None),
                             dtype=float)[0]
            frac = np.asarray(_hermite_event_frac(z_prev, z_new,
                                                  f1[pv], ff[pv], float(dt)),
                              dtype=float)
            frac = float(np.clip(frac if np.isfinite(frac) else 0.0, 0.0, 1.0))
            sf2 = frac * frac
            sf3 = sf2 * frac
            h00 = 2.0 * sf3 - 3.0 * sf2 + 1.0
            h10 = sf3 - 2.0 * sf2 + frac
            h01 = -2.0 * sf3 + 3.0 * sf2
            h11 = sf3 - sf2
            xc = h00 * s + h10 * (dt * f1) + h01 * sn + h11 * (dt * ff)
            Vc = h00 * V + h10 * (dt * J1) + h01 * Vn + h11 * (dt * JVn)
            xc[pv] = lvl
            g = np.asarray(system.f(0.0, xc, None), dtype=float).ravel()
            gz = float(g[pv])
            if not np.isfinite(gz) or abs(gz) < 1e-14:
                return None
            e_pv = np.zeros(dim)
            e_pv[pv] = 1.0
            Q = np.eye(dim) - np.outer(g, e_pv) / gz
            Vc = Q @ Vc
            total += frac * dt
            s, V = xc, Vc
            cnt += 1
            if cnt >= int(m):
                keep = [i for i in range(dim) if i != pv]
                J = V[np.ix_(keep, keep)]
                if not np.all(np.isfinite(J)):
                    return None
                return _state_to_sec(system, s, pv), J, total
            z_prev = s[pv] - lvl
            first = True
            continue
        s, V = sn, Vn
        z_prev = z_new
        total += dt
        first = False
    return None


def _floquet_fixed_point_k(system, m, c0, pv, level, direction, dt, t_max,
                           tol=1e-9, max_iter=20, token=None):
    """Newton 打靶求 P^m 的不动点(即 period-m 轨道), 带阻尼线搜索。

    返回 {"c","T","res","J","it"} (J 为 P^m 的 Jacobian, 用于求根方向);
    真实 Floquet 乘子须另行由单步 _floquet_jac 计算。
    """
    n = system.dim - 1
    c = np.asarray(c0, dtype=float).ravel().copy()
    best = None
    for it in range(max_iter):
        if token:
            token.check()
        # 优先批量中心差分(实测比变分快 ~2×: jac_action 每步代价高),
        # FD 失败(病态/未返回)时回退变分方程 —— 一次飞行给出残差+Jacobian
        r = _floquet_jac_k(system, c, pv, level, direction, dt, t_max, m)
        if r is None:
            r = _floquet_map_var(system, c, pv, level, direction, dt, t_max, m)
        if r is None:
            break
        y, J, T = r
        g = y - c
        gn = float(np.linalg.norm(g))
        if best is None or gn < best[0]:
            best = (gn, c.copy(), T)
        if gn <= tol * (1.0 + float(np.linalg.norm(c))):
            return {"c": c, "T": T, "res": gn, "J": J, "it": it}
        try:
            dc = np.linalg.solve(J - np.eye(n), -g)
        except np.linalg.LinAlgError:
            dc = np.linalg.lstsq(J - np.eye(n), -g, rcond=None)[0]
        if not np.all(np.isfinite(dc)):
            break
        lam = 1.0
        moved = False
        for _ in range(4):
            cc = c + lam * dc
            y2, T2 = _poincare_map_k(system, cc, pv, level, direction, dt,
                                     t_max, m)
            if y2 is not None:
                g2 = y2 - cc
                if float(np.linalg.norm(g2)) < gn:
                    c = cc
                    moved = True
                    break
            lam *= 0.5
        if not moved:
            break
    if best is not None:
        gn, cb, Tb = best
        if gn <= 1e-6 * (1.0 + float(np.linalg.norm(cb))):
            rb = _floquet_jac_k(system, cb, pv, level, direction, dt, t_max, m)
            Jb = rb[1] if rb is not None else np.eye(n)
            return {"c": cb, "T": Tb, "res": gn, "J": Jb, "it": -1}
    return None


def _floquet_monodromy(system, c_full, T, dt):
    """变分方程 [s'; V'] = [f(s); J(s)@V] 积分一个基本周期, 返回 (dim-1,) 个
    真实 Floquet 乘子(去掉平凡 +1)。

    period-m 轨道的乘子不能由单步映射 Jacobian 直接取得(它不映射切空间到自身),
    也不能由 P^m 的 Jacobian 取 m 次根(有分支/符号歧义且出生点 μ=1 与 flip 点
    混淆)。单周期 monodromy 状态转移矩阵 Φ(T) 的特征值即 λ 本身, 干净无歧义。
    c_full: 轨道上某点(全状态); T: 基本周期(= 飞行时间/m)。
    """
    dim = system.dim
    s = np.array(c_full, dtype=float).ravel().copy()
    V = np.eye(dim)[None, :, :]              # (1, dim, dim) 批处理形态
    n = max(int(round(float(T) / dt)), 2)
    h = float(T) / n
    for _ in range(n):
        JS = np.asarray(system.f(0.0, s, None), dtype=float).ravel()
        JV = np.asarray(system.jac_action(0.0, s, V, None), dtype=float)
        s2 = s + 0.5 * h * JS
        V2 = V + 0.5 * h * JV
        JS2 = np.asarray(system.f(0.0, s2, None), dtype=float).ravel()
        JV2 = np.asarray(system.jac_action(0.0, s2, V2, None), dtype=float)
        s3 = s + 0.5 * h * JS2
        V3 = V + 0.5 * h * JV2
        JS3 = np.asarray(system.f(0.0, s3, None), dtype=float).ravel()
        JV3 = np.asarray(system.jac_action(0.0, s3, V3, None), dtype=float)
        s4 = s + h * JS3
        V4 = V + h * JV3
        JS4 = np.asarray(system.f(0.0, s4, None), dtype=float).ravel()
        JV4 = np.asarray(system.jac_action(0.0, s4, V4, None), dtype=float)
        s = s + (h / 6.0) * (JS + 2.0 * JS2 + 2.0 * JS3 + JS4)
        V = V + (h / 6.0) * (JV + 2.0 * JV2 + 2.0 * JV3 + JV4)
    ev = np.linalg.eigvals(V[0])
    idx = int(np.argmin(np.abs(ev - 1.0)))   # 去掉平凡乘子(沿流向 +1)
    mul = np.delete(ev, idx)
    return mul[np.lexsort((mul.imag, mul.real))]


def _shoot_period_m(system, m, c0, divisors, pv, level, direction, dt, t_max,
                    tol=1e-9, eq_tol=1e-6, token=None, warmup_base=True):
    """定位 period-m 周期轨道的不动点并给出真实 Floquet 乘子。

      - Newton 用 P^m 求根; 收敛后用单步 _floquet_jac 算乘子(乘子是单步映射
        特征值, 而非 P^m 的 λ^m)。
      - 平衡点半解防护(平衡点是任意 P^m 的不动点)。
      - 低周期排除: 若对某真因子 d|m 有 P^d(c)≈c, 说明实为 period-d 轨道,
        丢弃并重扰动初值。
    返回 {"c","T","res","J","it","eig"} 或 None; T 已除以 m(基本周期)。
    """
    n = system.dim - 1
    base = np.asarray(c0, dtype=float).ravel().copy()
    cands = [base.copy()]
    for mag in (0.02, 0.1, 0.5):
        for i in range(n):
            e = np.zeros(n)
            e[i] = mag
            cands.append(base + e)
            cands.append(base - e)
    for ci, c in enumerate(cands):
        # 预热: 迭代 P^m 把初值带到吸引 period-m 轨道附近(不稳定支不被吸)。
        # 带提前退出: 位移收敛到容差 / 连续 3 次不再收缩(含发散)即停,
        # 避免固定 40 次全空转 —— 原先预热占级联扫描约六成耗时。
        # 延续追踪时(base=上一参数点的解, 已在轨道附近)跳过 base 预热。
        cw = c.copy()
        if not (ci == 0 and not warmup_base):
            prev_n = np.inf
            stall = 0
            for _ in range(40):
                y, _T = _poincare_map_k(system, cw, pv, level, direction, dt,
                                        t_max, m)
                if y is None:
                    break
                step = float(np.linalg.norm(y - cw))
                cw = y
                if step <= 1e-6 * (1.0 + float(np.linalg.norm(cw))):
                    break
                if step >= prev_n * 0.999:
                    stall += 1
                    if stall >= 3:
                        break
                else:
                    stall = 0
                prev_n = step
        fp = _floquet_fixed_point_k(system, m, cw, pv, level, direction, dt,
                                    t_max, tol=tol, token=token)
        if fp is None:
            continue
        if _floquet_is_equilibrium(system, fp["c"], pv, level, eq_tol):
            continue
        # 低周期排除
        excl = False
        for d in divisors:
            yd, _ = _poincare_map_k(system, fp["c"], pv, level, direction, dt,
                                    t_max, d)
            if yd is None:
                excl = True
                break
            if float(np.linalg.norm(yd - fp["c"])) <= 1e-4 * (
                    1.0 + float(np.linalg.norm(fp["c"]))):
                excl = True
                break
        if excl:
            continue
        # 真实 Floquet 乘子: monodromy (变分方程) 积分满整个轨道周期 fp["T"]
        # (= P^m 总飞行时间; period-m 轨道须绕 m 圈才回到自身, 否则 Φ 不映射到自身)。
        full = _sec_to_state(system, fp["c"], pv, level)
        ev = _floquet_monodromy(system, full, fp["T"], dt)
        if ev is None or not np.all(np.isfinite(ev)):
            continue
        fp["eig"] = ev
        fp["T"] = fp["T"] / float(m)     # 存基本周期
        return fp
    return None


def _floquet_track_k(system, m, seed_c, pvals, scan_param, j0, j1, pv, level,
                     direction, dt, t_max, tol, token):
    """延续追踪一条 period-m 分支, 参数点索引 [j0, j1]; 全长度数组(区间外 NaN)。

    返回 branch dict (order/parent/j0 由调用方补)。
    """
    N = len(pvals)
    dim = system.dim
    n_mul = dim - 1
    bx = np.full((N, dim), np.nan)
    be = np.full((N, n_mul), np.nan, dtype=complex)
    bT = np.full(N, np.nan)
    bR = np.full(N, np.nan)
    divisors = _proper_divisors(m)
    cur = None
    orig = system.params.get(scan_param)
    try:
        for j in range(j0, j1 + 1):
            if token:
                token.check()
            try:
                system.params[scan_param] = float(pvals[j])
            except Exception:
                continue
            guess = cur if cur is not None else \
                np.asarray(seed_c, dtype=float).ravel().copy()
            fp = _shoot_period_m(system, m, guess, divisors, pv, level,
                                 direction, dt, t_max, tol=tol, token=token,
                                 warmup_base=cur is None)
            if fp is None:
                continue
            cur = fp["c"]
            bx[j] = _sec_to_state(system, fp["c"], pv, level)
            bT[j] = fp["T"]
            bR[j] = fp["res"]
            be[j] = fp["eig"]
    finally:
        if orig is None:
            system.params.pop(scan_param, None)
        else:
            system.params[scan_param] = orig
    return {"x": bx, "eig": be, "period": bT, "res": bR}


def _floquet_cascade_spawn(system, parent_branch, flip_event, pvals,
                           scan_param, n_mul, pv, level, direction, dt, t_max,
                           tol, token, max_order, cascade_offset,
                           branches_out, offset, parent_idx):
    """父支 flip 后派生 period-2m 支, 并递归派生更高阶。

    在 flip 点之后 cascade_offset 个参数步处取父支轨道点作 seed, 追踪
    period-2m 支到扫描终点; 若子支再 flip 则继续派生, 直到 order>max_order
    或抵达混沌(分支切换失败)。parent_idx 为父支在**全局** branches 列表中的索引
    (offset = 原始分支数, 派生支拼接在其后, 故派生支全局索引 = offset + 局部索引)。
    """
    m = parent_branch.get("order", 1)
    new_m = 2 * m
    if new_m > max_order:
        return
    p_star = flip_event["p"]
    j_star = int(np.argmin(np.abs(pvals - p_star)))
    j0 = min(j_star + int(cascade_offset), len(pvals) - 1)
    if j0 >= len(pvals):
        return
    x0 = parent_branch["x"][j0]
    if not np.all(np.isfinite(x0)):
        return
    seed = _state_to_sec(system, x0, pv)
    child = _floquet_track_k(system, new_m, seed, pvals, scan_param, j0,
                             len(pvals) - 1, pv, level, direction, dt, t_max,
                             tol, token)
    if not np.any(np.isfinite(child["eig"])):
        return
    child["order"] = new_m
    child["parent"] = parent_idx
    child["j0"] = j0
    branches_out.append(child)
    child_global = offset + len(branches_out) - 1   # 派生支的全局索引
    child_events = _floquet_events([child], pvals, n_mul)
    for ev in child_events:
        if ev["kind"] == "flip":
            _floquet_cascade_spawn(system, child, ev, pvals, scan_param,
                                   n_mul, pv, level, direction, dt, t_max, tol,
                                   token, max_order, cascade_offset,
                                   branches_out, offset, child_global)


def floquet_spectrum(system, scan_param, p_start, p_end, n_steps,
                     plane_var=None, plane_val=0.0, direction="up",
                     x0=None, dt=0.01, t_max=100.0, t_trans=200.0,
                     tol=1e-9, token=None, track_cascade=False,
                     max_order=16, cascade_offset=2):
    """周期轨道的 Floquet 乘子追踪(第二层): 逐参数 Newton 打靶求 Poincaré
    映射的不动点(周期-1 轨道), 算截面映射 Jacobian 的特征值(乘子), 沿参数
    延续并检测乘子穿越单位圆 |λ|=1 的事件。

    plane_var / plane_val / direction : 截面 {plane_var = plane_val} 与穿越方向
    x0      : 初值。None -> 先积分 t_trans 取最后截面落点(要求轨道已收敛);
              (dim,) 全状态 -> 单支;  [(dim,), ...] -> 多支(多条共存周期轨道)
    dt      : 定步长 RK4 步长(穿越处 Hermite 精化, 精度 ~O(dt^4))
    t_max   : 单次返回的飞行时间上限(超过即判该参数点失败)
    tol     : Newton 不动点残差容差(相对)
    track_cascade : True -> 检测到 flip 后自动派生更高阶周期支(period-2/4/8…),
                    沿新生支继续追踪并在其 flip 处递归派生(倍周期级联); 抵达
                    order>max_order 或混沌(分支切换失败)自停。
    max_order     : 级联追踪的最高周期阶(> 此值不再派生)
    cascade_offset: flip 点之后隔多少参数步才开始派生(给新生周期轨道留出幅值)

    返回 dict:
      pvals    : (N,) 参数值
      branches : list[dict]
                 x      : (N, dim) 轨道上的截面点(失败处 NaN)
                 eig    : (N, n_mul) complex 乘子(按 (Re, Im) 排序)
                 period : (N,) 周期(飞行时间, 失败处 NaN)
                 res    : (N,) Newton 残差
                 order  : 周期阶(1=period-1, 2=period-2, …)
                 parent : 派生来源分支索引(-1=原始支)
                 j0     : 该支第一个有效参数点索引(派生支在 flip 前为 NaN)
      events   : list[dict] p / kind(flip|cycle-fold|neimark-sacker) / branch / lam
      n_mul    : 乘子个数(= dim - 1)
      section  : dict(var / val / direction / label)
    """
    if not system.autonomous:
        raise ValueError("非自治系统没有周期轨道的乘子谱")
    if scan_param not in list(system.param_names):
        raise ValueError(f"扫描参数 {scan_param!r} 不在系统参数 "
                         f"{list(system.param_names)} 中")
    dim = system.dim
    if dim < 2:
        raise ValueError("1 维系统不存在周期轨道, 无法做乘子追踪")
    pv = dim - 1 if plane_var is None else _var_index(system, plane_var)
    direction = (direction or "up").lower()
    if direction not in ("up", "down", "both"):
        direction = "up"
    values = np.linspace(float(p_start), float(p_end), int(n_steps) + 1)
    n_mul = dim - 1

    # ---- 初值分组 ----
    if x0 is None:
        groups = [None]
    else:
        arr = np.asarray(x0, dtype=float)
        if arr.ndim == 1:
            groups = [arr.ravel()]
        elif arr.ndim == 2:
            groups = [r.ravel() for r in arr]
        else:
            raise ValueError("初值 x0 应为 (dim,) 或多组 (k, dim)")
        for g in groups:
            if g.size != dim:
                raise ValueError(
                    f"周期轨道初值维度为 {g.size}, 应为 {dim}")

    N = len(values)
    G = len(groups)
    bx = np.full((N, G, dim), np.nan)
    be = np.full((N, G, n_mul), np.nan, dtype=complex)
    bT = np.full((N, G), np.nan)
    bR = np.full((N, G), np.nan)
    cur = [None] * G                     # 各支当前的不动点(截面坐标)
    init_c = [None] * G                  # 各支原始初值(失败后回退重播)
    real_cnt = [0] * G                   # 收敛到真实(非平衡点)周期轨道的点数
    ghost_cnt = [0] * G                  # 误判为平衡点的点数
    eq_tol = 1e-6                        # 平衡点半解判定阈值                     # 各支当前的不动点(截面坐标)

    orig = system.params.get(scan_param)
    try:
        for k, c in enumerate(values):
            if token:
                token.check()
                token.report(0.9 * k / max(N, 1), "Floquet 乘子追踪")
            try:
                system.params[scan_param] = float(c)
            except Exception:
                continue
            for j in range(G):
                if k == 0:
                    if groups[j] is None:
                        seed = _section_seed(system, np.zeros(dim) + 0.1,
                                             pv, plane_val, direction,
                                             t_trans, dt)
                        if seed is None:
                            init_c[j] = None
                            continue
                        init_c[j] = _state_to_sec(system, seed, pv)
                        c0 = init_c[j]
                    else:
                        init_c[j] = _state_to_sec(system, groups[j], pv)
                        c0 = init_c[j]
                else:
                    # 上次失败使 cur[j] 为 None -> 回退原始初值重播, 避免整支永久 NaN
                    c0 = cur[j] if cur[j] is not None else init_c[j]
                    if c0 is None:
                        continue
                fp = _floquet_fixed_point(system, c0, pv, plane_val,
                                          direction, dt, t_max, tol=tol,
                                          token=token)
                if fp is None and k == 0 and groups[j] is not None:
                    # 首参数手动初值 Newton 失败 -> 打靶预热后再试
                    # (稳定轨道会被吸到不动点邻域; 不稳定轨道保持 NaN)
                    cw = _floquet_warmup(system, c0, pv, plane_val,
                                         direction, dt, t_max)
                    fp = _floquet_fixed_point(system, cw, pv, plane_val,
                                              direction, dt, t_max, tol=tol,
                                              token=token)
                if fp is None:
                    continue                 # 该点留 NaN, 下个参数用原始初值重播
                # --- 平衡点半解防护: 不动点恰好是平衡点(截面含平衡点) ---
                if _floquet_is_equilibrium(system, fp["c"], pv, plane_val,
                                           eq_tol):
                    ghost_cnt[j] += 1
                    fp = _floquet_avoid_equilibrium(
                        system, fp["c"], init_c[j], pv, plane_val,
                        direction, dt, t_max, tol, eq_tol)
                    if fp is None:
                        # 扰动后仍找不到非平衡点周期轨道, 该点留 NaN
                        continue
                real_cnt[j] += 1
                cur[j] = fp["c"]
                bx[k, j] = _sec_to_state(system, fp["c"], pv, plane_val)
                bT[k, j] = fp["T"]
                bR[k, j] = fp["res"]
                ev = np.linalg.eigvals(fp["J"])
                ev = ev[np.lexsort((ev.imag, ev.real))]
                be[k, j] = ev
    finally:
        if orig is None:
            system.params.pop(scan_param, None)
        else:
            system.params[scan_param] = orig

    warnings = []
    for j in range(G):
        if ghost_cnt[j] > 0:
            warnings.append(
                f"分支 {j + 1}: 检测到平衡点半解(不动点恰好是平衡点, 因截面平面"
                f"包含它)。已尝试扰动初值重打靶; 若该参数区间本应有极限环却仍缺失, "
                f"请把截面值离开平衡点(例如 z=0 -> z=0.05)。")
    branches = [{"x": bx[:, j, :], "eig": be[:, j, :],
                 "period": bT[:, j], "res": bR[:, j],
                 "order": 1, "parent": -1, "j0": 0} for j in range(G)]
    if track_cascade:
        spawned = []
        base_events = _floquet_events(branches, values, n_mul)
        for ev in base_events:
            if ev["kind"] == "flip":
                _floquet_cascade_spawn(
                    system, branches[ev["branch"]], ev, values, scan_param,
                    n_mul, pv, plane_val, direction, dt, t_max, tol, token,
                    max_order, cascade_offset, spawned, len(branches),
                    ev["branch"])
        branches = branches + spawned
    return {"pvals": values, "branches": branches, "n_mul": n_mul,
            "events": _floquet_events(branches, values, n_mul),
            "section": {"var": system.variables[pv], "val": float(plane_val),
                        "direction": direction,
                        "label": f"{system.variables[pv]} = {float(plane_val):g}"},
            "mode": "manual" if x0 is not None else "auto",
            "x_guesses": None if x0 is None else
            [np.asarray(g, dtype=float).ravel().tolist() for g in groups],
            "warnings": warnings}


def format_floquet_report(spec, pname):
    """Floquet 乘子追踪 -> 文本报告"""
    pvals = np.asarray(spec["pvals"], dtype=float)
    sec = spec.get("section", {})
    kind_cn = {"flip": "倍周期 flip (λ 过 -1)",
               "cycle-fold": "周期鞍结 (λ 过 +1)",
               "neimark-sacker": "环面 Neimark-Sacker (复对穿出)"}
    dir_cn = {"up": "上行", "down": "下行", "both": "双向"}
    lines = [f"周期轨道 Floquet 乘子追踪: 参数 {pname} ∈ "
             f"[{pvals[0]:.6g}, {pvals[-1]:.6g}], {len(pvals)} 点",
             f"截面: {sec.get('label', '?')} "
             f"({dir_cn.get(sec.get('direction'), '?')}), "
             f"乘子个数 {spec['n_mul']} (= dim-1, 已排除平凡 +1)",
             f"判据: 全部 |λ| < 1 -> 稳定; 某 |λ| 穿越 1 -> 失稳"]
    if spec.get("mode") == "manual":
        gs = spec.get("x_guesses") or []
        lines.append(f"模式: 手动指定 {len(gs)} 支 (初值 "
                     + "; ".join("(" + ", ".join(f"{v:.6g}" for v in g)
                                 + ")" for g in gs) + ")")
    else:
        lines.append("模式: 自动(积分末态取初值)")
    if spec.get("warnings"):
        lines.append("")
        lines.append("注意 (平衡点半解防护):")
        for w in spec["warnings"]:
            lines.append(f"  {w}")
    lines.append("")
    if spec["events"]:
        lines.append("失稳事件 (乘子穿越单位圆):")
        for ev in sorted(spec["events"], key=lambda e: e["p"]):
            lam = ev["lam"]
            sgn = "+" if lam.imag >= 0 else "-"
            br_ref = spec["branches"][ev["branch"]]
            parent = br_ref.get("parent", -1)
            derived = f"  (由分支 {parent + 1} 派生)" if parent >= 0 else ""
            lines.append(f"  [{kind_cn.get(ev['kind'], ev['kind'])}] "
                         f"{pname} ≈ {ev['p']:.6g}  分支 {ev['branch'] + 1}, "
                         f"λ ≈ {lam.real:.4g} {sgn} {abs(lam.imag):.4g}i "
                         f"(|λ| = {abs(lam):.4g}){derived}")
    else:
        lines.append("扫描区间内未检测到乘子穿越单位圆")
    lines.append("")
    for j, br in enumerate(spec["branches"]):
        x = br["x"]
        fin = np.all(np.isfinite(x), axis=1)
        if not fin.any():
            lines.append(f"分支 {j + 1}: 全程未收敛到周期轨道")
            continue
        order = br.get("order", 1)
        ord_lbl = "" if order == 1 else f" (period-{order})"
        m = np.abs(br["eig"])
        m_max = np.array([np.nanmax(m[k]) if np.any(np.isfinite(m[k]))
                          else np.nan for k in range(len(pvals))])
        stable = m_max < 1.0
        # 稳定参数区间(连续段)
        segs = []
        k = 0
        while k < len(pvals):
            if stable[k]:
                k0 = k
                while k + 1 < len(pvals) and stable[k + 1]:
                    k += 1
                segs.append((pvals[k0], pvals[k]))
            k += 1
        T = br["period"][np.isfinite(br["period"])]
        seg = f"分支 {j + 1}{ord_lbl}: 周期 T ∈ [{T.min():.6g}, {T.max():.6g}]" if T.size \
            else f"分支 {j + 1}{ord_lbl}:"
        lines.append(seg)
        if segs:
            lines.append("  稳定区间 (全部 |λ|<1): "
                         + ", ".join(f"[{a:.6g}, {b:.6g}]" for a, b in segs))
        else:
            lines.append("  稳定区间: 无 (全程失稳)")
        kk = int(np.argmax(np.where(np.isfinite(m_max), m_max, -1)))
        lines.append(f"  |λ|max 峰值 ≈ {m_max[kk]:.4g} @ {pname} = "
                     f"{pvals[kk]:.6g}")
    return "\n".join(lines)


def bifurcation(system, scan_param, p_start, p_end, n_steps,
                ic=(0.95, 0.95, 0.0), t_trans=100.0, t_win=300.0, dt=0.005,
                plane_var=None, plane_val=0.0, direction="up",
                record_var=None, method="poincare", mode="fixed",
                use_eq_section=False, token=None, ic_multi=None,
                max_steps=12000):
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
                record_var=record_var, token=token, max_steps=max_steps)
        return fengine.param_bifurcation(
            system, scan_param, p_start, p_end, n_steps, ic=ic,
            t_trans=t_trans, t_win=t_win, dt=dt, plane_var=plane_var,
            plane_val=plane_val, direction=direction, record_var=record_var,
            token=token, ic_multi=ic_multi, mode=mode, method=method,
            max_steps=max_steps)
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
            # 方案 A: 截面值 = plane_val + 各实平衡点 pv 坐标(选中时启用)
            if use_eq_section and method == "poincare":
                secvals = [plane_val] + [v for v in
                    _equilibrium_sections(system, scan_param, [c], pv)[0]
                    if np.isfinite(v)]
            else:
                secvals = [plane_val]
            for _ in range(int(t_win / dt)):
                prev = cur.copy()
                cur = rk4_step(system, 0.0, cur, P, dt)
                if not _finite_mask(cur)[0]:
                    cur = np.array([ic0], dtype=float)
                    break
                if method == "poincare":
                    for sv in secvals:
                        hit = _crossing_indices(
                            np.array([prev[0, pv], cur[0, pv]]),
                            0.0, direction, sv)
                        if hit.size:
                            z0 = prev[0, pv] - sv
                            z1 = cur[0, pv] - sv
                            frac = z0 / (z0 - z1) if (z0 - z1) != 0 else 0.0
                            rec.append(prev[0, rv] + frac * (cur[0, rv] - prev[0, rv]))
                            xs.append(c); ys.append(rec[-1])
                else:
                    # 局部极大法: 此处不展开(与历史行为一致)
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
        # 方案 A: 预计算每个参数值的截面值集合 = plane_val + 各实平衡点 pv 坐标。
        # 选中时启用: 把庞加莱截面卡在平衡点坐标上, 使收敛到固定点的参数区间
        # 也能被采到(泛化用户 Maple 的 panj=a·sqrt(1+b/c) 技巧)。
        if use_eq_section and method == "poincare":
            eq_sec = _equilibrium_sections(system, scan_param, values, pv)  # (N0, Smax)
            base = np.full((N, 1), float(plane_val))
            sec_for_row = eq_sec[np.arange(N) % N0]          # (N, Smax)
            plane_use = np.concatenate([base, sec_for_row], axis=1)  # (N, 1+Smax)
        else:
            plane_use = np.full((N, 1), float(plane_val))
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
                A = prev[:, pv][:, None] - plane_use      # (N, S)
                B = s[:, pv][:, None] - plane_use
                if direction == "up":
                    m = (A <= 0) & (B > 0)
                elif direction == "down":
                    m = (A >= 0) & (B < 0)
                else:
                    m = A * B <= 0
                m &= ok[:, None]
                # 轨迹恰好停在截面上 (A==B) 无意义; NaN 截面行方向条件已为 False
                m &= (A != B)
                if m.any():
                    rows = np.nonzero(m)[0]
                    frac = A[m] / (A[m] - B[m])
                    bx.append(P[rows, col])
                    # 组号 = 行号 // N0 (P 由 tile 铺成 [组0×N0, 组1×N0, ...])
                    bg.append(rows // N0)
                    by.append(prev[rows, rv] + frac * (s[rows, rv] - prev[rows, rv]))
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
                      t_win=300.0, dt=0.005, param_values=None, token=None,
                      phi_delayed=False):
    """Benettin 算法 + 连续 QR 分解, 参数维批量

    给定 scan_param 与区间 -> 返回 (pvals, LE) 且 LE 形如 (N, dim) 降序排列;
    若 scan_param 为 None -> 只算单个参数点的谱, 返回 (None, LE(1,dim))。
    分数阶系统转交 fengine; phi_delayed=True 时用「瞬态不推变分」口径
    (变分方程 Φ 在 t_trans 以 I 重起步), 仅分数阶分支生效, 整数阶忽略。
    """

    if getattr(system, "is_fractional", False):
        from . import fengine
        return fengine.lyapunov_spectrum(
            system, scan_param, p_start, p_end, n_steps, ic, t_trans,
            t_win, dt, param_values, token, phi_delayed=phi_delayed)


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
# 4b. Lyapunov 谱收敛检验(随采样时长 T) —— 评审人要求的可复现证据
# ======================================================================
def average_divergence(system, ic, t_trans, t_win, dt, P=None):
    """轨道平均散度 ⟨∇·F⟩(在采样窗 [t_trans, t_trans+t_win] 上)。

    用于 Liouville 恒等式检验: 连续系统有 Σλᵢ = ⟨∇·F⟩。
    """
    if P is None:
        P = [system.params[p] for p in system.param_names]
    Pv = np.asarray([float(v) for v in P], dtype=float).reshape(1, -1)
    t_end = float(t_trans) + float(t_win)
    t, traj = simulate(system, ic, t_end,
                       n_points=int(t_end / dt) + 1, dt=dt)
    mask = t >= float(t_trans)
    pts = traj[:, mask].T
    if pts.shape[0] == 0:
        return float("nan")
    J = np.asarray(system.jacobian(0.0, pts, Pv), dtype=float)
    return float(np.einsum("kii->k", J).mean())


def lyapunov_convergence(system, t_wins, ic=(0.95, 0.95, 0.0),
                         t_trans=80.0, dt=0.005, P=None, token=None):
    """在多个采样时长 t_wins 下各算一次 Lyapunov 谱, 返回收敛性数据。

    参数
    ----
    t_wins : iterable[float]  采样时长序列, 如 [100, 200, 400, 800]
    ic, t_trans, dt : 与 lyapunov_spectrum 同义
    P : 参数向量(默认取 system.params)

    返回
    ----
    list[dict], 每个元素:
        t_win, le(降序谱, 失败为 None), sum_le, avg_div, liouville_err
    """
    dim = system.dim
    is_frac = bool(getattr(system, "is_fractional", False))
    ic0 = _as_ic(ic, dim)
    if P is None:
        P = [system.params[p] for p in system.param_names]
    t_wins = [float(v) for v in t_wins]
    n = len(t_wins)
    out = []
    for i, tw in enumerate(t_wins):
        if token is not None:
            token.check()
            token.report(i / max(n, 1), f"收敛点 {i + 1}/{n} (T_win={tw:g})")
        rec = {"t_win": tw, "le": None, "sum_le": None,
               "avg_div": None, "liouville_err": None}
        try:
            _, le = lyapunov_spectrum(system, ic=ic0, t_trans=t_trans,
                                      t_win=tw, dt=dt, token=token)
        except Exception:
            le = None
        if le is not None and not np.any(np.isnan(le)):
            le = np.asarray(le, dtype=float)
            rec["le"] = le
            rec["sum_le"] = float(le.sum())
            if is_frac:
                # 分数阶: 收缩方向按 t^(−α) 代数衰减, ΣL = ⟨∇·F⟩ 不成立;
                # average_divergence 走整数阶 RK4 轨迹, 对分数阶无意义。
                rec["avg_div"] = float("nan")
                rec["liouville_err"] = float("nan")
            else:
                try:
                    rec["avg_div"] = average_divergence(
                        system, ic0, t_trans, tw, dt, P)
                    rec["liouville_err"] = rec["sum_le"] - rec["avg_div"]
                except Exception:
                    rec["avg_div"] = float("nan")
                    rec["liouville_err"] = float("nan")
        out.append(rec)
    return out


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
                lambda s: np.asarray(system.f(0.0, s),
                                     dtype=float).ravel(),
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
