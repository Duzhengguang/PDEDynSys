# -*- coding: utf-8 -*-
"""扩展分析: 功率谱 / 吸引子盆 / 双参数扫描 / 分形维

本模块是 v1.1 的增量, 不改动 engine.py 的既有 7 项分析, 只在其外部
追加四类"诊断/扩展"能力。全部算法对任意2~4 维自治或非自治方程组通用。

数值约定(与 engine.py 一致)
--------------------------
* 积分: 定步长 RK4(dt 默认 0.005), 批量向量化(一次推进 N 条轨道);
* 发散: 每次迭代检查有限性, 非有限则重置到初值并计数(fail计数随 info 返回);
* 自检判据一律用**解析已知量**标定(见 run_gui.py 中 check_* 函数),
  绝不用"跑通即通过"式判据。
"""
from __future__ import annotations

import os
# 多进程分块计算吸引子盆时, 在子进程内把 numpy/BLAS 线程限制为 1,
# 避免与多进程并行过订(仅当本进程是 basin 计算子进程时置位, 主进程不受影响)。
if os.environ.get("DYNANASYS_WORKER") == "1":
    for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
               "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(_v, "1")

import numpy as np

from . import engine

__all__ = ["power_spectrum", "basin_of_attraction", "scan2d",
           "box_dimension", "josephson"]


# ======================================================================
# 0. 通用: 批量定步长积分, 只保留末态(供吸引子盆等大 N 场景)
# ======================================================================
def _advance_slice(system, S0, P, n_all, dt, reset_on_fail=True,
                  overflow_guard=1e30, token=None):
    """单进程核心: 在 S0(N,dim) 上跑 n_all 步定步长 RK4, 返回 (s, fails)。

    与 engine.simulate 的区别: 后者存全轨迹供绘图, 这里只求终态,
    用于 N 可达数万的初值网格(吸引子盆)。溢出防护逻辑同 _advance_to_end。
    """
    S0 = np.asarray(S0, dtype=float)
    N, dim = S0.shape
    s = S0.copy()
    fails = np.zeros(N, dtype=np.int64)
    for i in range(n_all):
        with np.errstate(over="ignore", invalid="ignore"):
            s = engine.rk4_step(system, 0.0, s, P, dt)
            over = ~np.isfinite(s) | (np.abs(s) > overflow_guard)
            if over.any():
                fails += over.any(axis=1)
                if reset_on_fail:
                    s[over] = S0[over]
        if token and n_all > 0 and i % max(1, n_all // 40) == 0:
            token.check()
            token.report(0.5 + 0.5 * (i / n_all), "吸引子盆积分")
    return s, int(fails.sum())


def _basin_spec(system):
    """可序列化的系统描述, 供多进程子进程重建(避开 lambdified 函数不可 pickle)。

    用 str(expr) 串化方程再经公开构造器重建, 已验证与原系统 f 行为逐点一致(偏差 0)。
    """
    return ([str(e) for e in system.exprs],
            list(system.variables),
            {p: float(system.params[p]) for p in system.param_names})


def _mp_advance_worker(spec, S0c, Pc, n_all, dt, reset_on_fail, guard):
    """多进程 worker: 用 spec 重建系统, 在网格切片上跑核心积分。"""
    from .parser import ODESystem
    sys = ODESystem(spec[0], spec[1], params=spec[2])
    return _advance_slice(sys, S0c, Pc, n_all, dt, reset_on_fail, guard)


def _mp_enabled():
    """是否启用多进程分块(仅在非冻结版且多核时)。"""
    if getattr(__import__("sys"), "frozen", False):
        return False
    if os.environ.get("DYNANASYS_NO_MP") == "1":
        return False
    try:
        import multiprocessing as mp
        return mp.cpu_count() >= 2
    except Exception:
        return False


def _advance_to_end_mp(system, S0, P, n_all, dt, reset_on_fail, overflow_guard,
                       token=None):
    """多进程分块: 按 CPU 核数切分网格点, 每子进程跑现有向量化积分(已限线程)。

    numpy 的逐元素 RHS 本身是单线程的, 故进程级并行可吃满核数,
    预期约 core 数倍加速; 任何异常(含 spawn/pickle)都交由调用方回退单进程。
    """
    import sys as _sys
    from concurrent.futures import ProcessPoolExecutor
    S0 = np.ascontiguousarray(S0, dtype=float)
    P = np.ascontiguousarray(P, dtype=float)
    N = S0.shape[0]
    n_workers = min(max(2, os.cpu_count() or 2), max(2, N // 8000), 16)
    chunks = [c for c in np.array_split(np.arange(N), n_workers) if len(c) > 0]
    spec = _basin_spec(system)
    # 子进程内限制 numpy 线程, 避免与多进程过订(主进程 numpy 不受影响)
    os.environ["DYNANASYS_WORKER"] = "1"
    try:
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            futs = [ex.submit(_mp_advance_worker, spec, S0[c], P[c],
                              n_all, dt, reset_on_fail, overflow_guard)
                    for c in chunks]
            parts, fails, done = [], 0, 0
            for fut in futs:
                sc, fc = fut.result()
                parts.append(sc)
                fails += fc
                done += 1
                if token:
                    token.report(0.5 + 0.5 * (done / len(futs)),
                                 "吸引子盆并行积分")
    finally:
        os.environ.pop("DYNANASYS_WORKER", None)
    return np.concatenate(parts, axis=0), int(fails)


def _advance_to_end(system, S0, P, t_trans, dt, t_end, token=None,
                    reset_on_fail=True, overflow_guard=1e30, parallel=None):
    """定步长 RK4 推进, 返回末态 (N, dim) —— 不存中间轨迹, 内存 O(N*dim)

    与 engine.simulate 的区别: 后者存全轨迹供绘图, 这里只求终态,
    用于 N 可达数万的初值网格(吸引子盆)。

    ⚠ 溢出防护(实测必需, 且阈值不能随意放宽)
    ------------------------------------------
    强非线性方程(如双稳态 Duffing 的 x^3)在初值偏大时指数发散。
    初版把 overflow_guard 设成 1e150, 结果**失效**: x^3 在 |x|>1e103 就已
    溢出成 inf, inf 参与后续运算又变 nan, 重置判据虽能捕获, 但重置回的是
    初值 S0 —— 而 S0 本身就可能落在发散区, 于是轨道反复发散-重置,
    实测终态出现 x ≈ 4e120 的污染值, 分盆标签完全错乱
    (x=−1 的井里出现 x=+1.69 的像元)。

    现在的做法:
      * overflow_guard = 1e30 —— 远低于 float64 的立方溢出点 1e103,
        保证 f(s) 的量级仍在安全范围内, 不会先溢出再补救;
      * 重置回**初值**是安全的, 因为初值由用户给定, 量级正常。

    并行: 当 N >= 12000 且本机多核(非冻结版)时, 自动切分网格点用多进程
    跑现有向量化积分(约 core 数倍加速); parallel=False 强制单进程,
    parallel=True 强制多进程(仍受 frozen / DYNANASYS_NO_MP 限制)。
    """
    S0 = np.asarray(S0, dtype=float)
    N, dim = S0.shape
    n_all = int(round((float(t_trans) + float(t_end)) / dt))
    if n_all <= 0:
        return S0.copy(), 0
    use_mp = (parallel is True) or (parallel is None and _mp_enabled()
                                    and N >= 12000)
    if use_mp:
        try:
            return _advance_to_end_mp(system, S0, P, n_all, dt,
                                     reset_on_fail, overflow_guard, token)
        except Exception:
            pass  # 任意异常 -> 回退单进程(功能不变)
    # ---- 单进程路径(原逻辑) ----
    return _advance_slice(system, S0, P, n_all, dt, reset_on_fail,
                         overflow_guard, token)


# ======================================================================
# 1. 功率谱 (FFT + Hann窗)
# ======================================================================
def power_spectrum(x, dt=0.005, window="hann", detrend=True,
                   xlabel="Frequency"):
    """单边幅值谱

    返回 dict:
      f        : (n_freq,) 频率轴, 0 ~ 1/(2 dt)
      amp      : (n_freq,) 单边幅值 A_k = 2|FFT_k| / sum(w), DC/Nyquist 不加倍
      psd      : (n_freq,) 功率谱密度(仅 amp 经窗增益归一, 不做幅值平方)
      info     : 诊断信息

    归一化约定(便于与解析幅值直接比对)
    ------------------------------------
    对 x(t) = A*cos(2*pi*f0*t), 单边幅值谱在 f0 处的峰值恰为 A,
    与窗口无关(Hann 窗除以窗增益 sum(w))。这一约定已用解析多正弦标定。

    window: 'hann' | 'boxcar' | None; detrend=True 时先去均值
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size < 8:
        raise ValueError("信号过短, 无法做功率谱(至少 8 点)")
    finite = np.isfinite(x)
    n_bad = int((~finite).sum())
    if n_bad:
        x = x[finite]                     # 非有限段直接剔除(积分发散时)
    if detrend:
        x = x - x.mean()
    n = x.size
    if window in (None, "none", "boxcar"):
        w = np.ones(n)
    elif window == "hann":
        w = np.hanning(n)
    else:
        raise ValueError(f"未知窗函数: {window}")
    wsum = float(w.sum())
    if wsum <= 0:
        w = np.ones(n)
        wsum = float(n)

    X = np.fft.rfft(x * w)
    amp = np.abs(X) / wsum
    # 单边: 除直流与 Nyquist 外全部乘 2
    if n > 2:
        amp[1:-1] *= 2.0
    f = np.fft.rfftfreq(n, d=float(dt))
    info = {
        "n": int(n), "dt": float(dt), "window": window,
        "df": float(f[1] - f[0]) if f.size > 1 else 0.0,
        "f_max": float(f[-1]), "dropped_nonfinite": n_bad,
        "rms": float(np.sqrt(np.mean(x ** 2))),
    }
    return {"f": f, "amp": amp, "psd": amp, "info": info}


def dominant_peaks(spec, n_peaks=3, min_sep_bins=8):
    """从功率谱提取 n_peaks 个主峰频率(局部极大 + 最小间隔)

    用途: 给定理论主频(如受迫 Duffing 的 omega)做数值自检。
    """
    amp = np.asarray(spec["amp"], dtype=float)
    f = np.asarray(spec["f"], dtype=float)
    if amp.size < 3:
        return np.array([])
    # 端点不参与(直流与Nyquist 常被窗函数压低/混淆)
    inner = amp[1:-1]
    is_peak = np.zeros(amp.shape, dtype=bool)
    is_peak[1:-1] = (inner > amp[:-2]) & (inner >= amp[2:])
    idx = np.flatnonzero(is_peak)
    if idx.size == 0:
        idx = np.array([int(np.argmax(amp))])
    order = idx[np.argsort(amp[idx])[::-1]]
    sep = max(1, int(min_sep_bins))
    picked = []
    for i in order:
        if all(abs(int(i) - int(j)) >= sep for j in picked):
            picked.append(int(i))
        if len(picked) >= int(n_peaks):
            break
    return f[np.array(picked, dtype=int)] if picked else np.array([])


# ======================================================================
# 2. 吸引子盆
# ======================================================================
def basin_of_attraction(system, plane_vars=(0, 1), x_range=(-3.0, 3.0),
                        y_range=(-3.0, 3.0), n_x=180, n_y=180,
                        ic=None, dt=0.01, t_trans=15.0, t_end=45.0,
                        equilibria=None, settle_tol=None, token=None,
                        parallel=None):
    """初值网格 -> 终态最近平衡点 的着色矩阵

    返回 dict:
      X, Y   : (n_x,), (n_y,) 网格坐标轴(注意 X 对应行方向)
      basin  : (n_y, n_x) 整数, 0..K-1 归属平衡点序号; K=标签外
      counts : 各吸引子所占网格点数
      finals : (N, dim) 终态
      dists  : (N, K) 终态到各平衡点的距离
      info   : 诊断

    判据(可解释、无隐藏参数)
    ------------------------
    终态到最近平衡点的距离 <= settle_tol 判为"收敛到该平衡点";
    否则归入 K=标签外(通常是周期轨道/混沌吸引子上的相轨)。
    settle_tol 缺省时按网格尺度自动定: 0.5 * 网格步长 —— 既不漏也不粘连。

    说明: 大多数有耗散的物理系统终态并不停在平衡点(停在周期轨道),
    所以"K=标签外"往往是主吸引子; 这不是缺陷, 恰恰是分盆图要表达的内容。
    """
    dim = system.dim
    ic = np.asarray(ic if ic is not None else [0.0] * dim, dtype=float)
    if ic.size < dim:
        ic = np.concatenate([ic, np.zeros(dim - ic.size)])
    ic = ic[:dim]

    xs = np.linspace(float(x_range[0]), float(x_range[1]), int(n_x))
    ys = np.linspace(float(y_range[0]), float(y_range[1]), int(n_y))
    gx, gy = np.meshgrid(xs, ys)                    # (n_y, n_x)
    S0 = np.tile(ic, (gx.size, 1))
    S0[:, plane_vars[0]] = gx.ravel()
    S0[:, plane_vars[1]] = gy.ravel()

    step_x = abs(xs[1] - xs[0]) if xs.size > 1 else 1.0
    step_y = abs(ys[1] - ys[0]) if ys.size > 1 else 1.0
    if settle_tol is None:
        settle_tol = 0.5 * min(step_x, step_y)

    P = engine._normalize_P(system, None, S0.shape[0])
    finals, n_fail = _advance_to_end(system, S0, P, t_trans, dt, t_end,
                                      token=token, parallel=parallel)

    if equilibria is None:
        try:
            equilibria = engine.equilibria(system)
        except Exception:
            equilibria = []
    E = []
    for e in equilibria:
        pt = np.asarray(e.get("point", e), dtype=float).ravel()
        if pt.size == dim:
            E.append(pt[:dim])
    E = np.array(E, dtype=float) if E else np.zeros((0, dim))

    if E.shape[0] == 0:
        basin = np.full(gx.shape, 0, dtype=int)
        dists = np.zeros((S0.shape[0], 0))
    else:
        dists = np.linalg.norm(finals[:, None, :] - E[None, :, :], axis=2)
        basin = np.argmin(dists, axis=1).reshape(gx.shape).astype(int)
        basin = np.where(dists.min(axis=1).reshape(gx.shape) <= settle_tol,
                         basin, E.shape[0])        # 标签外

    K = int(basin.max()) + 1
    counts = [int((basin == k).sum()) for k in range(K)]
    info = {
        "n_x": int(n_x), "n_y": int(n_y), "n_cells": int(basin.size),
        "plane": [system.variables[plane_vars[0]], system.variables[plane_vars[1]]],
        "x_range": (float(xs[0]), float(xs[-1])),
        "y_range": (float(ys[0]), float(ys[-1])),
        "settle_tol": float(settle_tol),
        "n_equilibria": int(E.shape[0]),
        "n_fail": int(n_fail),
        "t_trans": float(t_trans), "t_end": float(t_end), "dt": float(dt),
        "labels": ["no matching equilibrium"] + [
            f"E{k}: ({', '.join(f'{system.variables[i]}={E[k, i]:.3f}' for i in range(dim))})"
            for k in range(E.shape[0])],
    }
    return {"X": xs, "Y": ys, "basin": basin, "counts": counts,
            "finals": finals, "dists": dists, "equilibria": E, "info": info}


# ======================================================================
# 3. 双参数扫描 (参数平面)
# ======================================================================
def scan2d(system, p1, v1, p2, v2, metric="le1", n1=40, n2=40,
           ic=(0.0, 0.0, 0.0), t_trans=40.0, t_win=80.0, dt=0.01,
           record_var=None, plane_var=None, plane_val=0.0,
           direction="up", token=None, chunk=64):
    """p1×p2 参数网格, 每点算一个标量指标

    metric:
      'le1'    最大 Lyapunov 指数(混沌判据λ₁>0), 批量 Benettin
      'record' 截面/极值法记录的 record_var 均值(分岔带)
    返回 dict: V1, V2 (轴), Z (n2, n1) 指标场, info
    """
    if p1 not in system.param_names:
        raise ValueError(f"参数 '{p1}' 不在系统参数表 {system.param_names} 中")
    if p2 not in system.param_names:
        raise ValueError(f"参数 '{p2}' 不在系统参数表 {system.param_names} 中")
    a1 = np.linspace(float(v1[0]), float(v1[1]), int(n1))
    a2 = np.linspace(float(v2[0]), float(v2[1]), int(n2))
    Z = np.full((int(n2), int(n1)), np.nan)

    names = list(system.param_names)
    i1, i2 = names.index(p1), names.index(p2)
    base = np.array([system.params[p] for p in names], dtype=float)

    total = int(n2) * int(n1)
    done = 0
    if metric == "le1":
        # 按行成批, 每批 chunk 行 -> 每批 chunk*n1 个参数点一次性推进
        for j0 in range(0, int(n2), int(chunk)):
            j1 = min(j0 + int(chunk), int(n2))
            block = []
            for j in range(j0, j1):
                for i in range(int(n1)):
                    p = base.copy()
                    p[i1] = a1[i]
                    p[i2] = a2[j]
                    block.append(p)
            P = np.array(block, dtype=float)
            le = _le_batch(system, P, ic, t_trans, t_win, dt, token)
            for r, j in enumerate(range(j0, j1)):
                Z[j, :] = le[r * int(n1):(r + 1) * int(n1), 0]
            done += (j1 - j0) * int(n1)
            if token:
                token.report(0.9 * done / total,
                             f"参数平面扫描 {done}/{total}")
    elif metric == "record":
        # 截面/极值法在每个参数点记录 record_var, 取均值作为该点的标量指标
        names_v = list(system.variables)
        pv = (len(names_v) - 1 if plane_var is None
              else (names_v.index(plane_var) if isinstance(plane_var, str)
                    else int(plane_var)))
        rv = (0 if not record_var else
              (names_v.index(record_var) if isinstance(record_var, str)
               else int(record_var)))
        ic0 = engine._as_ic(ic, system.dim)
        method = "max" if plane_var is None else "poincare"
        for j in range(int(n2)):
            Pb = np.tile(base, (int(n1), 1))
            Pb[:, i1] = a1
            Pb[:, i2] = a2[j]
            # 瞬态
            s = np.tile(ic0, (int(n1), 1))
            for _ in range(int(t_trans / dt)):
                s = engine.rk4_step(system, 0.0, s, Pb, dt)
                bad = ~engine._finite_mask(s)
                if bad.any():
                    s[bad] = ic0
            # 采样窗
            acc = np.zeros(int(n1))
            cnt = np.zeros(int(n1))
            prev = s.copy()
            prev2 = None
            for _ in range(int(t_win / dt)):
                s = engine.rk4_step(system, 0.0, s, Pb, dt)
                bad = ~engine._finite_mask(s)
                if bad.any():
                    s[bad] = ic0
                    prev2 = None
                if method == "poincare":
                    # 逐行向量化判定穿越(不能用 engine._crossing_indices,
                    # 那个函数只接受单条一维序列)
                    a = prev[:, pv] - plane_val
                    b = s[:, pv] - plane_val
                    if direction == "up":
                        m = (a <= 0.0) & (b > 0.0)
                    elif direction == "down":
                        m = (a >= 0.0) & (b < 0.0)
                    else:
                        m = (a * b) <= 0.0
                    idx = np.flatnonzero(m)
                    if idx.size:
                        # 线性插值到平面处
                        frac = np.where(b[idx] - a[idx] != 0.0,
                                        a[idx] / (a[idx] - b[idx]), 0.0)
                        acc[idx] += prev[idx, rv] + frac * (s[idx, rv] - prev[idx, rv])
                        cnt[idx] += 1
                else:
                    if prev2 is not None:
                        m = (prev[:, rv] > prev2[:, rv]) & (prev[:, rv] >= s[:, rv])
                        acc[m] += prev[m, rv]
                        cnt[m] += 1
                    prev2 = prev
                prev = s.copy()
            good = cnt > 0
            if good.any():
                Z[j, good] = acc[good] / cnt[good]
            done += int(n1)
            if token:
                token.report(0.9 * done / total, f"参数平面扫描 {done}/{total}")
    else:
        raise ValueError(f"未知指标: {metric}")

    info = {
        "metric": metric, "p1": p1, "p2": p2,
        "range1": (float(a1[0]), float(a1[-1])),
        "range2": (float(a2[0]), float(a2[-1])),
        "n1": int(n1), "n2": int(n2),
        "n_valid": int(np.isfinite(Z).sum()), "n_total": total,
        "T_trans": float(t_trans), "T_win": float(t_win), "dt": float(dt),
    }
    if metric == "le1":
        z = Z[np.isfinite(Z)]
        if z.size:
            info["le1_range"] = (float(z.min()), float(z.max()))
            info["n_chaos"] = int(np.nansum(Z > 1e-3))
    return {"V1": a1, "V2": a2, "Z": Z, "info": info}


def _le_batch(system, P, ic, t_trans, t_win, dt, token=None):
    """对显式给定的参数矩阵 P (N, n_par) 批量求 LE 谱, 返回 (N, dim)

    engine.lyapunov_spectrum 只支持"单个扫描参数变化", 本函数通过把
    其内部批量化流程独立出来, 支持任意两参数(或任意 N 个不同参数向量)。
    """
    N, dim = P.shape[0], system.dim
    ic0 = engine._as_ic(ic, dim)
    S0 = np.tile(ic0, (N, 1))
    n_tr = int(t_trans / dt)
    n_win = int(t_win / dt)

    kern = None
    try:
        from . import _accel
        kern = _accel.make_lyap_kernel(system)
    except Exception:
        kern = None
    if kern is not None:
        try:
            sums, failed = kern.traj(np.ascontiguousarray(S0, dtype=float),
                                     np.ascontiguousarray(P, dtype=float),
                                     float(dt), int(n_tr), int(n_win))
            le = sums / (n_win * dt)
            le.sort(axis=1)
            return le[:, ::-1]
        except Exception:
            pass                    # 编译核运行期异常 -> 落到下方向量化路径

    s = S0.copy()
    for _ in range(n_tr):
        s = engine.rk4_step(system, 0.0, s, P, dt)
        bad = ~engine._finite_mask(s)
        if bad.any():
            s[bad] = ic0
    V = np.broadcast_to(np.eye(dim), (N, dim, dim)).copy()
    sums = np.zeros((N, dim))
    for _ in range(n_win):
        s, V = engine.rk4_step_var(system, 0.0, s, V, P, dt)
        bad = ~engine._finite_mask(s)
        if bad.any():
            s[bad] = ic0
            V[bad] = np.eye(dim)
        Q, R = np.linalg.qr(V)
        diag = np.abs(np.diagonal(R, axis1=-2, axis2=-1))
        diag = np.where(diag < 1e-300, 1e-300, diag)
        sums += np.log(diag)
        V = Q
    le = sums / (n_win * dt)
    le.sort(axis=1)
    return le[:, ::-1]


# ======================================================================
# 4. 分形维 (盒计数法)
# ======================================================================
def box_dimension(pts, n_sizes=14, min_boxes=8, sat_frac=0.35):
    """盒计数维 D = lim logN(eps) / log(1/eps)

    pts : (N, d) 点集(会按各坐标 min-max 归一化到 [0,1]^d)
    返回 dict: eps, N, slope, info

    标定基准(已逐一实测核对, 见 verify_extra.py)
      直线 D=1, 圆周 D=1, 正方形 D=2, 圆盘 D=2,
      Sierpinski 三角垫(顶点法构造)D = log3/log2 ≈ 1.585

    ⚠ 两个必须做对的地方(都是实测踩出来的)
    ------------------------------------------
    1) **尺度取 2 的幂**。用 np.geomspace + np.round 生成"任意"尺度时,
       相邻 eps 过于接近, log-log 回归被病态尺度主导, 实测直线只能得 0.78、
       圆盘 0.85、Sierpinski 0.48, 且每次运行结果还在漂移。
    2) **剔除"点数饱和"的尺度**。有限点集存在分辨率下限: eps 小于点集平均
       间距后, N(eps) 不再随 eps 减小而增长, 而是饱和在总点数附近。
       实测 2000 点直线在 eps<7e-4 时 N 恒为 2000;把这些尺度计入拟合会
       把斜率压平。sat_frac 控制剔除阈值: 只保留 N(eps) <= sat_frac*N(eps_max)
       的尺度段。
    """
    P = np.asarray(pts, dtype=float)
    P = P[np.all(np.isfinite(P), axis=1)]
    if P.shape[0] < 16:
        raise ValueError(f"点集过小({P.shape[0]} 点), 至少需 16 点")
    d = P.shape[1]
    lo = P.min(axis=0)
    hi = P.max(axis=0)
    span = np.where(hi - lo > 0, hi - lo, 1.0)
    Q = np.clip((P - lo) / span, 0.0, 1.0)

    # 尺度: 2 的幂, 从 1/2 到 1/2^(n_sizes-1)
    k_max = max(int(n_sizes) - 1, 4)
    ks = np.arange(1, k_max + 1)
    eps_all = 2.0 ** (-ks)                      # 0.5, 0.25, ...
    eps_list, cnt_list = [], []
    for eps in eps_all:
        nb = np.full(d, 2 ** int(round(float(np.log2(1.0 / eps)))), dtype=np.int64)
        idx = np.clip((Q / eps).astype(np.int64), 0, None)
        idx = np.minimum(idx, nb - 1)
        # 占用盒数 = 不同多索引的个数。注意: 不能用 ravel_multi_index,
        # 因为高维(d>=5)时各维 bin 数的乘积会超出 int64 上限
        # ("array size defined by dims is larger than the maximum possible size")。
        # np.unique(axis=0) 直接对 (N,d) 索引逐行去重, 与维数无关。
        cnt = int(np.unique(idx, axis=0).shape[0])
        eps_list.append(float(eps))
        cnt_list.append(float(cnt))

    eps_arr = np.asarray(eps_list)               # 降序: 0.5 -> 最小
    cnt_arr = np.asarray(cnt_list)
    # 只保留未饱和段: N 不超过最大 N 的 sat_frac 倍, 且 N 至少 min_boxes
    n_max = float(cnt_arr.max())
    keep = (cnt_arr >= min_boxes) & (cnt_arr <= sat_frac * n_max)
    if keep.sum() < 3:
        # 退化: 点集太小或过于均匀, 放宽到"至少 3 个尺度"
        keep = cnt_arr >= min(min_boxes, max(1, cnt_arr.size // 3))
    if keep.sum() < 3:
        raise ValueError("有效尺度不足(点集可能退化), 无法估计盒维")
    eps_k, cnt_k = eps_arr[keep], cnt_arr[keep]

    slope, _ = np.polyfit(np.log(1.0 / eps_k), np.log(cnt_k), 1)
    info = {
        "n_points": int(P.shape[0]), "dim": int(d),
        "n_scales": int(keep.sum()), "n_scales_total": int(eps_arr.size),
        "n_dropped": int((~keep).sum()),
        "eps_range": (float(eps_k.min()), float(eps_k.max())),
        "N_range": (float(cnt_k.min()), float(cnt_k.max())),
        "N_max": n_max, "sat_frac": float(sat_frac),
    }
    return {"eps": eps_k, "N": cnt_k, "slope": float(slope), "info": info}


def sierpinski(n_iter=8):
    """Sierpinski 三角垫点集(标定盒维用)

    标准顶点法构造: 每层保留 3 个子三角形 -> 自相似比1/2, 复制数 3
    故盒维 D = log3/log2 ≈ 1.58496。
    (注: log8/log3≈1.89 是另一种构造, 不适用于这里的顶点法三角形。)
    """
    P = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, np.sqrt(3) / 2]])
    for _ in range(int(n_iter)):
        P = np.vstack([P,
                       P * 0.5,
                       P * 0.5 + np.array([0.5, 0.0]),
                       P * 0.5 + np.array([0.25, np.sqrt(3) / 4])])
    return P


# ======================================================================
# 5. 标定用解析系统
# ======================================================================
def josephson(I=1.0, a=1.0):
    """Josephson结(欠阻尼电流驱动): dx/dt = y, dy/dt = a*sin(x) - b*y - I

    返回可直接喂 parser 的方程组与参数字典。
    解析相变: 临界电流 Ic = 4a/(pi*a) = 4/pi≈1.2732 —— 取 b=0 的无阻尼极限。
      * I < Ic : 平衡点(0 附近, 周期摆)吸引, 盆=单块
      * I > Ic : 旋转周期轨道, 终态不停在平衡点
    用作吸引子盆与双参数扫描的定量标定基准。
    """
    eqs = ["dx/dt = y", "dy/dt = a*sin(x) - b*y - I"]
    pars = {"a": 1.0, "b": 0.35, "I": float(I)}
    ics = [0.0, 0.0]
    return eqs, pars, ics, 4.0 * 1.0 / np.pi