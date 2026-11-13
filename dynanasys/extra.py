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
           "basin_stability_scan", "format_basin_stability_report",
           "box_dimension", "josephson"]


# ======================================================================
# 0. 通用: 批量定步长积分, 只保留末态(供吸引子盆等大 N 场景)
# ======================================================================
def _advance_slice(system, S0, P, n_all, dt, reset_on_fail=True,
                  overflow_guard=1e30, window_len=0, token=None,
                  window_stride=1, per_row=False):
    """单进程核心: 在 S0(N,dim) 上跑 n_all 步推进, 返回 (s, fails, win)。

    与 engine.simulate 的区别: 后者存全轨迹供绘图, 这里只求终态,
    用于 N 可达数万的初值网格(吸引子盆)。溢出防护逻辑同 _advance_to_end。

    积分器分派:
      * 分数阶系统(is_fractional) -> fengine.pece_batch_final
        (Caputo PECE, 单系统共享权重表, 只存末态+窗口; 记忆项 O(n²),
         多进程会成倍复制历史内存, 由 _advance_to_end 强制单进程);
      * 整数阶 -> 定步长 RK4。

    win: 末态窗口 (window_len, N, dim); window_len<=0 时为 None。
    仅末段 window_len*window_stride 步内每隔 window_stride 步写一次窗口
    (窗口跨度 = window_len*window_stride*dt, 内存 = window_len/1 份 O(N*dim)),
    win[window_len-1] 恒为末态。供吸引子盆"非平衡点"分类(极限环/混沌)
    做 Poincaré 截面穿越统计——CV 判据不需要逐步分辨率, 步距换内存。
    """
    S0 = np.asarray(S0, dtype=float)
    N, dim = S0.shape
    if getattr(system, "is_fractional", False):
        from .fengine import pece_batch_final

        def _rhs(t, Y):
            return system.f(t, Y, P)

        return pece_batch_final(_rhs, S0,
                                np.asarray(system.orders, dtype=float),
                                dt, n_all, window_len=window_len,
                                window_stride=window_stride,
                                overflow_guard=overflow_guard,
                                reset_on_fail=reset_on_fail, token=token,
                                per_row=per_row)
    # ---- 整数阶(α=1): 原 RK4 路径 ----
    s = S0.copy()
    fails = np.zeros(N, dtype=np.int64)
    W = int(window_len) if window_len and window_len > 0 else 0
    stride = max(1, int(window_stride)) if W > 0 else 1
    win = np.empty((W, N, dim), dtype=float) if W > 0 else None
    start_win = max(0, n_all - W * stride)
    for i in range(n_all):
        with np.errstate(over="ignore", invalid="ignore"):
            s = engine.rk4_step(system, 0.0, s, P, dt)
            over = ~np.isfinite(s) | (np.abs(s) > overflow_guard)
            if over.any():
                fails += over.any(axis=1)
                if reset_on_fail:
                    s[over] = S0[over]
        if W > 0:
            j = i + 1 - start_win          # 进入窗口区后的步数(含本步)
            if j > 0 and j % stride == 0:
                win[j // stride - 1] = s   # 末位 win[W-1] 恰为末态
        if token and n_all > 0 and i % max(1, n_all // 40) == 0:
            token.check()
            token.report(0.5 + 0.5 * (i / n_all), "吸引子盆积分")
    # per_row=True 时返回每行的发散(溢出重置)次数 —— 盆地测度扫描用它把
    # "曾溢出"的样本标为 divergent(窗口里看不到溢出值: 重置发生在存窗之前)
    return (s, fails if per_row else int(fails.sum()), win)


def _basin_spec(system):
    """可序列化的系统描述, 供多进程子进程重建(避开 lambdified 函数不可 pickle)。

    用 str(expr) 串化方程再经公开构造器重建, 已验证与原系统 f 行为逐点一致(偏差 0)。
    """
    return ([str(e) for e in system.exprs],
            list(system.variables),
            {p: float(system.params[p]) for p in system.param_names})


def _mp_advance_worker(spec, S0c, Pc, n_all, dt, reset_on_fail, guard,
                       window_len=0, window_stride=1):
    """多进程 worker: 用 spec 重建系统, 在网格切片上跑核心积分。

    fails 恒按每行返回(数组), 主进程按需求和/拼接。"""
    from .parser import ODESystem
    sys = ODESystem(spec[0], spec[1], params=spec[2])
    return _advance_slice(sys, S0c, Pc, n_all, dt, reset_on_fail, guard,
                          window_len, window_stride=window_stride,
                          per_row=True)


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
                       token=None, window_len=0, window_stride=1,
                       per_row=False):
    """多进程分块: 按 CPU 核数切分网格点, 每子进程跑现有向量化积分(已限线程)。

    numpy 的逐元素 RHS 本身是单线程的, 故进程级并行可吃满核数,
    预期约 core 数倍加速; 任何异常(含 spawn/pickle)都交由调用方回退单进程。
    返回 (s, fails, win): win 为末态窗口 (W, N, dim) 或 None。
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
                              n_all, dt, reset_on_fail, overflow_guard,
                              window_len, window_stride)
                    for c in chunks]
            parts, wins, fails, done = [], [], [], 0
            for fut in futs:
                sc, fc, wc = fut.result()
                parts.append(sc)
                if wc is not None:
                    wins.append(wc)
                fails.append(np.asarray(fc))
                done += 1
                if token:
                    token.report(0.5 + 0.5 * (done / len(futs)),
                                 "吸引子盆并行积分")
    finally:
        os.environ.pop("DYNANASYS_WORKER", None)
    s = np.concatenate(parts, axis=0)
    win = np.concatenate(wins, axis=1) if wins else None
    fvec = np.concatenate(fails) if fails else np.zeros(s.shape[0], dtype=np.int64)
    return s, (fvec if per_row else int(fvec.sum())), win


def _advance_to_end(system, S0, P, t_trans, dt, t_end, token=None,
                    reset_on_fail=True, overflow_guard=1e30, parallel=None,
                    window_len=0, window_stride=1, per_row=False):
    """定步长推进, 返回 (末态, fails, win) —— 不存中间轨迹, 内存 O(N*dim)

    末态窗口 win 为最后 window_len*window_stride 步内每隔 window_stride 步的
    状态 (window_len, N, dim); window_len<=0 时 None。
    与 engine.simulate 的区别: 后者存全轨迹供绘图, 这里只求终态(+末态窗口),
    用于 N 可达数万的初值网格(吸引子盆)。

    积分器: 分数阶系统(is_fractional)走 Caputo PECE(fengine.pece_batch_final,
    记忆项 O(n²)), 整数阶走 RK4。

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
    ⚠ 分数阶强制单进程: PECE 历史内存 O(N·n·dim), 多进程按核数成倍复制,
    极易 OOM; 且 PECE 本身已是批量 gemv, 进程级并行收益有限。
    """
    S0 = np.asarray(S0, dtype=float)
    N, dim = S0.shape
    n_all = int(round((float(t_trans) + float(t_end)) / dt))
    if n_all <= 0:
        return S0.copy(), 0, None
    use_mp = ((parallel is True)
              or (parallel is None and _mp_enabled() and N >= 12000))
    if getattr(system, "is_fractional", False):
        use_mp = False            # 分数阶 PECE: 历史内存大, 强制单进程
    if use_mp:
        try:
            return _advance_to_end_mp(system, S0, P, n_all, dt,
                                     reset_on_fail, overflow_guard, token,
                                     window_len, window_stride, per_row)
        except Exception:
            pass  # 任意异常 -> 回退单进程(功能不变)
    # ---- 单进程路径(原逻辑) ----
    return _advance_slice(system, S0, P, n_all, dt, reset_on_fail,
                         overflow_guard, window_len, token,
                         window_stride=window_stride, per_row=per_row)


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
def _classify_non_equilibrium(win, dim, plane_vars, section_val=None,
                             period_cv=0.05, min_cross=3):
    """末态窗口 Poincaré 截面分类: 把"非平衡点"初值细分为 极限环/混沌/未定。

    返回 labels (N,) int: 1=极限环, 2=混沌, 0=未定(保留原标签外)。
    判定: 截面变量向上穿越 section_val 的相邻间隔(步数)与穿越时记录值,
          若两者变异系数(CV)均 < period_cv -> 周期(极限环); 否则穿越数>=min_cross
          但不规则 -> 混沌; 穿越不足 -> 未定。
    section_val=None 时自适应取截面变量全窗口中位数(保证约半数穿越, 避免吸引子
          不跨 0 时截面失效)。
    注: 仅用末态窗口的统计特征, 不依赖具体系统, 属纯启发式(方案 A)。
    """
    N = win.shape[1]
    out = np.zeros(N, dtype=int)
    if win is None or N == 0:
        return out
    cand = [i for i in range(dim) if i not in plane_vars]
    sv = cand[0] if cand else plane_vars[1]      # 截面变量(横截于显示平面)
    rv = next(i for i in range(dim) if i != sv) # 记录变量
    seq = win[:, :, sv]                          # (W, N)
    rec = win[:, :, rv]                          # (W, N)
    if section_val is None:
        section_val = float(np.median(seq))       # 自适应截面(约半数穿越)
    a = seq[:-1]; b = seq[1:]
    cross = (a <= section_val) & (b > section_val)   # (W-1, N) 向上穿越
    for j in range(N):
        ci = np.flatnonzero(cross[:, j])
        if ci.size < min_cross:
            continue
        inter = np.diff(ci).astype(float)
        cv = inter.std() / (inter.mean() + 1e-12)
        recs = rec[ci, j]
        rcv = recs.std() / (np.abs(recs.mean()) + 1e-12)
        if cv < period_cv and rcv < period_cv:
            out[j] = 1      # 极限环(周期)
        else:
            out[j] = 2      # 混沌
    return out


def basin_of_attraction(system, plane_vars=(0, 1), x_range=(-3.0, 3.0),
                        y_range=(-3.0, 3.0), n_x=180, n_y=180,
                        ic=None, dt=0.01, t_trans=15.0, t_end=45.0,
                        equilibria=None, settle_tol=None, token=None,
                        parallel=None, window_len=0, classify_non_eq=True,
                        period_cv=0.05, window_stride=1):
    """初值网格 -> 终态最近平衡点 的着色矩阵

    返回 dict:
      X, Y   : (n_x,), (n_y,) 网格坐标轴(注意 X 对应行方向)
      basin  : (n_y, n_x) 整数标签; 布局见下"标签槽位"
      counts : 各标签所占网格点数(按标签值索引)
      finals : (N, dim) 终态
      dists  : (N, K) 终态到各平衡点的距离
      info   : 诊断(含 classify_non_eq / lim_label / chaos_label / outside_label)

    标签槽位(方案 A 固定布局)
    ------------------------
    0..5   平衡点 E0..E5(最多 6 个; M>6 时新两类顺延不冲突)
    6      极限环(末态窗口 Poincaré 截面周期判定, 仅 window_len>0 时启用)
    7      混沌(截面穿越不规则)
    标签外  未收敛到平衡点且未判明类型(灰), 占位 = M(M<6 时)或 chaos+1(M>=6)

    判据(可解释、无隐藏参数)
    ------------------------
    终态到最近平衡点的距离 <= settle_tol 判为"收敛到该平衡点";
    否则进分支2: 按末态窗口截面穿越规律细分为 极限环/混沌/标签外。
    settle_tol 缺省时按网格尺度自动定: 0.5 * 网格步长 —— 既不漏也不粘连。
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
    finals, n_fail, finals_win = _advance_to_end(system, S0, P, t_trans, dt, t_end,
                                      token=token, parallel=parallel,
                                      window_len=window_len,
                                      window_stride=window_stride)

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

    # ---- 分支2: 非平衡点细分(极限环/混沌) —— 方案 A, 固定标签槽位 ----
    # 布局: 0..5 固定预留给平衡点 E0..E5(最多 6 个), 6=极限环, 7=混沌;
    # 平衡点数 M>6 时两类顺延(lim=max(6,M), chaos=lim+1), 保证不冲突。
    # "标签外/未定"(未收敛到平衡点且未判明类型)保持旧占位 M(灰);
    # 仅当 M>=6 时顺延到 chaos+1, 避免与极限环槽位重叠。
    M = E.shape[0]
    lim_lab = max(6, M)
    chaos_lab = lim_lab + 1
    outside_lab = M if M < 6 else chaos_lab + 1
    info_extra = {"classify_non_eq": False, "outside_label": int(M)}
    if window_len > 0 and finals_win is not None and classify_non_eq:
        neq = _classify_non_equilibrium(finals_win, dim, plane_vars,
                                        section_val=None, period_cv=period_cv,
                                        min_cross=3)
        flat = basin.ravel()
        mask = (flat == M)                     # 旧"标签外"占位
        lab = neq[mask]
        flat[mask] = np.where(lab == 1, lim_lab,
                       np.where(lab == 2, chaos_lab, outside_lab))
        basin = flat.reshape(gx.shape)
        info_extra = {"classify_non_eq": True,
                      "lim_label": int(lim_lab), "chaos_label": int(chaos_lab),
                      "outside_label": int(outside_lab)}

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
        "window_len": int(window_len),
    }
    info.update(info_extra)
    return {"X": xs, "Y": ys, "basin": basin, "counts": counts,
            "finals": finals, "dists": dists, "equilibria": E,
            "window": finals_win, "info": info}


# ======================================================================
# 2b. 盆地测度扫描 S_B(p) —— 参数轴上逐点撒随机初值, 统计各吸引子盆地占比
# ======================================================================
def _bs_cluster_periodic(mu, mask, tol):
    """把周期轨道的末态窗口均值做贪心聚类(只对周期轨使用)

    为什么只对周期轨做: 周期轨道在一周期内的均值是**不随时间漂移的常数**,
    同一轨道不同样本的均值几乎完全重合(实测差异 < 1e-6), 不同轨道(如
    镜像对称的两支)相距远大于此, 因此可以干净分离; 混沌轨道没有这个
    性质(窗口均值随起点漂移), 强行聚类只会把同一个吸引子切碎, 故混沌
    保持"一类", 不做分离。

    返回 (lab, cents): lab=-1 表示该样本不在 mask 内; cents 形如 (n_c, dim)。
    """
    idx = np.flatnonzero(mask)
    lab = np.full(mu.shape[0], -1, dtype=int)
    cents = []
    for i in idx:
        if cents:
            d = np.linalg.norm(np.asarray(cents, dtype=float) - mu[i], axis=1)
            j = int(np.argmin(d))
            if d[j] <= tol:
                lab[i] = j
                continue
        cents.append(mu[i])
        lab[i] = len(cents) - 1
    c = np.asarray(cents, dtype=float) if cents else np.zeros((0, mu.shape[1]))
    return lab, c


def _bs_bad_mask(finals, win, S0):
    """发散/溢出样本掩码(这些样本的终态无意义, 归入"发散"列)

    _advance_slice 的溢出防护会把状态重置回初值, 所以只看末态会漏掉
    发散点: 末态恰好等于初值。故优先用末态窗口的幅值判(窗口里必然留下
    爆炸时的巨大值); 没有窗口时退回"末态与初值逐位相同"判据。
    """
    finals = np.asarray(finals, dtype=float)
    bad = (~np.isfinite(finals)).any(axis=1) | (np.abs(finals).max(axis=1) > 1e8)
    if win is not None:
        with np.errstate(invalid="ignore"):
            bad |= np.nanmax(np.abs(np.where(np.isfinite(win), win, 0.0)),
                             axis=(0, 2)) > 1e8
    else:
        bad |= np.all(finals == np.asarray(S0, dtype=float), axis=1)
    return bad


def basin_stability_scan(system, scan_param, p_start, p_end, n_param=40,
                         box=None, plane_vars=(0, 1), n_samples=300,
                         ic=None, dt=0.01, t_trans=20.0, t_end=120.0,
                         settle_tol=None, window_len=1000, window_stride=20,
                         classify_non_eq=True, period_cv=0.05, min_cross=3,
                         seed=0, frac_eps=0.02, merge_tol=None,
                         equilibria=None, token=None, mem_mb=96.0,
                         parallel=None):
    """盆地测度扫描: 参数轴上每个取值撒 N 个随机初值, 统计各吸引子的盆地占比

    这就是 basin stability S_B(p)(Menck et al. 2013 的口径): 吸引子 k 的
    S_B = 落到它的初值比例。与 basin_of_attraction(单参数、网格着色)互补:
    这里沿参数轴给曲线, 直接看"盆地突变"发生在哪个参数值。

    做法(每一步都可解释, 无隐藏参数)
    --------------------------------
    1) 初值样本 S 在盒子里按各维独立均匀抽 N 个, **整个参数扫描共用同一
       批初值**(固定样本 -> 各参数点的占比可直接比较, 抽样噪声不随参数抖动);
    2) 全部 (n_param × N) 条轨道一次性向量化积分(按内存上限自动分块),
       只留末态与末态窗口; 某维上下界相等即固定该维(相当于 basin 的"其余维取初值");
    3) 终态距某平衡点 <= settle_tol 判为收敛到该平衡点, 平衡点按坐标字典序
       编号 E0..Ek(降生/消失时编号会顺延, 见报告);
    4) 其余样本按末态窗口的 Poincaré 截面规律细分周期轨/混沌(与吸引子盆
       同一套判据 _classify_non_equilibrium);
    5) 周期轨再按窗口均值分离成 LC1/LC2...(镜像共存的两支周期轨会分开);
       混沌合并为一类; 溢出/发散单独一列。

    返回 dict
    --------
      param      : 参数名
      values     : (n_param,) 参数取值
      frac       : (n_param, K) 各列盆地占比(每行和 = 1)
      counts     : (n_param, K) 各列样本数
      labels     : 长度 K 的列名(E0.., LC1.., chaos, unclassified, divergent)
      eq_coords  : (n_param, Mmax, dim) 各参数点平衡点坐标(NaN 补齐)
      n_att      : (n_param,) 吸引力子个数(占比 >= frac_eps 的平衡点/周期/混沌列)
      entropy    : (n_param,) 盆地测度熵 H = -Σ f ln f (nat)
      events     : [(p, 列名, "出现"/"消失")] 占比跨过 frac_eps 的参数点
      info       : 诊断(采样盒/判据/窗口/失败数/列槽位等)

    ⚠ 口径提醒: 同类的多个共存吸引子(例如两支镜像混沌)在混沌列里会合并,
      只有周期轨按均值分开; 需要看空间分布请配吸引子盆图。
    """
    dim = system.dim
    if scan_param not in system.param_names:
        raise ValueError(f"未知参数 {scan_param!r}; 可选 {list(system.param_names)}")
    n_param = int(n_param)
    n_samples = int(n_samples)
    if n_param < 2:
        raise ValueError("参数点数至少为 2")
    if n_samples < 2:
        raise ValueError("每点样本数至少为 2")

    ps = np.linspace(float(p_start), float(p_end), n_param)

    # ---- 采样盒: 每维一对 (lo, hi); lo == hi 表示该维固定 ----
    if box is None:
        box = [(-2.0, 2.0)] * dim
    box = [(float(b[0]), float(b[1])) for b in box]
    if len(box) != dim:
        raise ValueError(f"采样盒需给出 {dim} 对上下界(当前 {len(box)} 对)")
    box = [(min(lo, hi), max(lo, hi)) for lo, hi in box]
    diag = float(np.linalg.norm([hi - lo for lo, hi in box])) or 1.0
    if settle_tol is None:
        settle_tol = 1e-3 * max(1.0, diag)     # 相对盒尺度的收敛判据
    if merge_tol is None:
        merge_tol = 0.05 * max(1.0, diag)      # 周期轨均值聚类容差

    # 平面变量合法性(dim<2 时无法做截面分类, 非平衡点一律记 unclassified)
    plane_vars = tuple(int(v) for v in plane_vars)
    if (len(plane_vars) < 2 or any(v < 0 or v >= dim for v in plane_vars)
            or plane_vars[0] == plane_vars[1]):
        plane_vars = (0, min(1, dim - 1))
    do_classify = bool(classify_non_eq) and dim >= 2

    rng = np.random.default_rng(int(seed))
    base = np.empty((n_samples, dim), dtype=float)
    for i, (lo, hi) in enumerate(box):
        base[:, i] = lo if hi == lo else rng.uniform(lo, hi, n_samples)
    S0 = np.tile(base, (n_param, 1))            # 固定样本, 各参数点共用

    # ---- 各参数点的平衡点, 并沿参数"接续"编号(保证 E0/E1/... 是同一支) ----
    # 只按坐标排序编号是不够的: 新分支诞生时坐标可能小于已有分支(如 Lorenz
    # 的 C± 出现在原点两侧), 排序会让原点从 E0 挪到 E1, 曲线被错接。这里改为
    # 相邻参数点之间按距离做贪心接续, 新出现者追加新编号, 消失者保留编号。
    orig = float(system.params[scan_param])
    Es_raw = []
    try:
        for p in ps:
            system.params[scan_param] = float(p)
            if equilibria is None:
                try:
                    eq = engine.equilibria(system)
                except Exception:
                    eq = []
            else:
                eq = list(equilibria)
            pts = []
            for e in eq:
                pt = np.asarray(e.get("point", e) if isinstance(e, dict) else e,
                                dtype=float).ravel()
                if pt.size == dim and np.all(np.isfinite(pt)):
                    pts.append(pt[:dim])
            A = np.asarray(pts, dtype=float).reshape(-1, dim)
            if A.shape[0] > 1:                  # 去重(容差 1e-6 * 盒尺度)
                keep = []
                for r in A:
                    if not keep or min(np.linalg.norm(r - q) for q in keep) > 1e-6 * diag:
                        keep.append(r)
                A = np.asarray(keep, dtype=float)
            Es_raw.append(A)
    finally:
        system.params[scan_param] = orig

    tol_branch = 0.25 * max(1.0, diag)
    slot_last = []                    # 每支最近一次出现的坐标
    slot_hist = []                    # 每参数点: [(slot, coords)]
    for A in Es_raw:
        used, assign = set(), []
        if slot_last and A.shape[0]:
            ref = np.asarray(slot_last, dtype=float)
            D = np.linalg.norm(A[:, None, :] - ref[None, :, :], axis=2)
            for _ in range(min(A.shape[0], ref.shape[0])):
                Dm = np.where(np.isin(np.arange(ref.shape[0]), list(used))
                              | ~np.isfinite(D), np.inf, D)
                i, j = np.unravel_index(int(np.argmin(Dm)), D.shape)
                if not np.isfinite(Dm[i, j]) or Dm[i, j] > tol_branch:
                    break
                assign.append((i, j))
                used.add(j)
                D[i, :] = np.inf
                D[:, j] = np.inf
        mp = {i: j for i, j in assign}
        for i in range(A.shape[0]):
            if i not in mp:
                slot_last.append(A[i].copy())
                mp[i] = len(slot_last) - 1
            else:
                slot_last[mp[i]] = A[i].copy()
        slot_hist.append(mp)

    Mmax = len(slot_last)
    eq_coords = np.full((n_param, Mmax, dim), np.nan)
    for ip, A in enumerate(Es_raw):
        for i in range(A.shape[0]):
            eq_coords[ip, slot_hist[ip][i], :] = A[i]

    # ---- 批量积分(按窗口内存上限自动分块) ----
    W = int(window_len) if (window_len and window_len > 0 and do_classify) else 0
    n_all = max(1, int(round((float(t_trans) + float(t_end)) / float(dt))))
    stride = max(1, int(window_stride)) if W else 1
    if W and W * stride > n_all:                # 窗口不能超出积分总步数
        stride = max(1, n_all // W)
    Prow = np.array([system.params[k] for k in system.param_names], dtype=float)
    P = np.tile(Prow, (n_param * n_samples, 1))
    P[:, system.param_names.index(scan_param)] = np.repeat(ps, n_samples)

    per_row = max(1, W * dim * 8 * n_samples) if W else 1
    budget = max(1.0, float(mem_mb)) * 2 ** 20
    step_p = max(1, int(budget // per_row)) if W else n_param

    per_p = [None] * n_param
    n_fail = 0
    for c0 in range(0, n_param, step_p):
        c1 = min(n_param, c0 + step_p)
        if token:
            token.check()
            token.report(0.05 + 0.85 * (c0 / n_param), "盆地测度扫描积分")
        S = S0[c0 * n_samples:c1 * n_samples]
        Pc = P[c0 * n_samples:c1 * n_samples]
        f_all, fv, w_all = _advance_to_end(
            system, S, Pc, t_trans, dt, t_end, token=token, parallel=parallel,
            window_len=W, window_stride=stride, per_row=True)
        n_fail += int(np.sum(fv))
        bad_all = _bs_bad_mask(f_all, w_all, S) | (np.asarray(fv) > 0)
        for k, ip in enumerate(range(c0, c1)):
            sl = slice(k * n_samples, (k + 1) * n_samples)
            fp = f_all[sl]
            wp = w_all[:, sl, :] if w_all is not None else None
            bad = bad_all[sl]
            E = eq_coords[ip]                  # (Mmax, dim), NaN = 该参数点无此支

            # (a) 平衡点归属
            eq_idx = np.full(n_samples, -1, dtype=int)
            if Mmax:
                d = np.linalg.norm(fp[:, None, :] - E[None, :, :], axis=2)
                d = np.where(np.isfinite(d), d, np.inf)
                mn = d.min(axis=1)
                nn = np.argmin(d, axis=1)
                hit = (mn <= settle_tol) & ~bad
                eq_idx[hit] = nn[hit]

            # (b) 非平衡点细分
            rest = eq_idx < 0
            typ = np.zeros(n_samples, dtype=int)
            if rest.any() and wp is not None and do_classify:
                typ = _classify_non_equilibrium(wp, dim, plane_vars, None,
                                                period_cv, min_cross)
                typ[~rest] = 0
            per_mask = rest & (typ == 1) & ~bad
            chaos_mask = rest & (typ == 2) & ~bad
            # 发散/溢出样本: 判出的类型不可信, 一律进 divergent 列
            # (cols 初始化即 div_slot, 这里只需保证不进其他列)
            und_mask = rest & (typ == 0) & ~bad

            # (c) 周期轨按窗口均值分离(镜像共存的两支会分成两个列)
            lc_lab = np.full(n_samples, -1, dtype=int)
            lc_c = np.zeros((0, dim))
            if per_mask.any() and wp is not None:
                mu = wp.mean(axis=0)
                lc_lab, lc_c = _bs_cluster_periodic(mu, per_mask, merge_tol)

            eq_idx[bad] = -1
            per_p[ip] = {"eq": eq_idx, "lc": lc_lab, "lc_c": lc_c,
                         "chaos": chaos_mask, "und": und_mask, "bad": bad}

    # ---- 跨参数把周期轨聚类连成"轨道"(列名 LC1/LC2/... 沿参数稳定) ----
    tol_cross = 0.10 * max(1.0, diag)
    tracks = []                                  # 每项: {"cent": ...}
    lc_track = np.full((n_param, n_samples), -1, dtype=int)
    for ip in range(n_param):
        rec = per_p[ip]
        lab, C = rec["lc"], rec["lc_c"]
        mapping = {}
        for j in range(C.shape[0]):
            if tracks:
                d = np.array([np.linalg.norm(t["cent"] - C[j]) for t in tracks])
                k = int(np.argmin(d))
                if d[k] <= tol_cross:
                    mapping[j] = k
                    tracks[k]["cent"] = C[j].copy()   # 跟踪漂移
                    continue
            tracks.append({"cent": C[j].copy()})
            mapping[j] = len(tracks) - 1
        mask = lab >= 0
        if mask.any():
            lc_track[ip, mask] = np.array([mapping[j] for j in lab[mask]])

    # ---- 列布局: 0..Mmax-1 平衡点 | LC1.. | chaos | unclassified | divergent ----
    n_track = len(tracks)
    lc0 = Mmax
    chaos_slot = Mmax + n_track
    und_slot = chaos_slot + 1
    div_slot = und_slot + 1
    K = div_slot + 1
    labels = ([f"E{k}" for k in range(Mmax)]
              + [f"LC{t + 1}" for t in range(n_track)]
              + ["chaos", "unclassified", "divergent"])

    cols = np.full((n_param, n_samples), div_slot, dtype=int)
    for ip in range(n_param):
        rec = per_p[ip]
        eq = rec["eq"]
        m = eq >= 0
        if m.any():
            cols[ip, m] = eq[m]
        m = lc_track[ip] >= 0
        if m.any():
            cols[ip, m] = lc0 + lc_track[ip, m]
        cols[ip, rec["chaos"]] = chaos_slot
        cols[ip, rec["und"]] = und_slot

    frac = np.zeros((n_param, K))
    counts = np.zeros((n_param, K), dtype=int)
    for ip in range(n_param):
        c = np.bincount(cols[ip], minlength=K)[:K]
        counts[ip] = c
        frac[ip] = c / float(n_samples)

    # ---- 汇总: 吸引子个数 / 盆地熵 / 事件 ----
    eps = max(0.0, float(frac_eps))
    n_att = (frac[:, :und_slot] >= eps).sum(axis=1)
    nz = np.where(frac > 0, frac, 1.0)
    entropy = -(frac * np.log(nz)).sum(axis=1)

    events = []
    for k in range(K):
        pres = frac[:, k] >= eps
        for i in range(1, n_param):
            if pres[i] != pres[i - 1]:
                p_mid = 0.5 * (ps[i] + ps[i - 1])
                events.append((float(p_mid), labels[k],
                               "出现" if pres[i] else "消失"))

    info = {
        "param": scan_param, "n_param": n_param, "n_samples": n_samples,
        "seed": int(seed), "box": box, "plane": list(plane_vars),
        "x_range": box[:], "settle_tol": float(settle_tol),
        "merge_tol": float(merge_tol), "dt": float(dt),
        "t_trans": float(t_trans), "t_end": float(t_end),
        "window_len": int(W), "window_stride": int(stride),
        "window_span": float(W * stride * dt),
        "classify_non_eq": bool(do_classify and W > 0),
        "period_cv": float(period_cv), "min_cross": int(min_cross),
        "n_fail": int(n_fail), "frac_eps": float(eps),
        "n_equilibria_max": int(Mmax), "n_lc_tracks": int(n_track),
        "lc_slot0": int(lc0), "chaos_slot": int(chaos_slot),
        "und_slot": int(und_slot), "div_slot": int(div_slot),
        "K": int(K),
    }
    if token:
        token.report(1.0, "盆地测度扫描完成")
    return {"param": scan_param, "values": ps, "frac": frac, "counts": counts,
            "labels": labels, "eq_coords": eq_coords, "n_att": n_att,
            "entropy": entropy, "events": events, "info": info,
            "lc_centroids": np.asarray([t["cent"] for t in tracks], dtype=float)
            if tracks else np.zeros((0, dim))}


def format_basin_stability_report(spec, param_name=None):
    """盆地测度扫描结果 -> 文本报告"""
    info = spec["info"]
    pn = param_name or spec.get("param") or info.get("param", "p")
    ps = np.asarray(spec["values"], dtype=float)
    frac = np.asarray(spec["frac"], dtype=float)
    labels = spec["labels"]
    K = len(labels)
    lines = [f"[盆地测度扫描] S_B({pn}) —— {pn} ∈ [{ps[0]:.4g}, {ps[-1]:.4g}], "
             f"{ps.size} 点, 每点 {info['n_samples']} 样本 (种子 {info['seed']})"]
    _bx = ", ".join(f"{hi - lo:.3g}" for lo, hi in info["box"])
    lines.append("采样盒: 各维独立均匀, 宽度 " + _bx
                 + " (上下界相等的维视为固定)")
    lines.append(f"积分: dt={info['dt']:g}, 瞬态 {info['t_trans']:g}, "
                 f"采样 {info['t_end']:g}; 收敛判据 距平衡点 ≤ "
                 f"{info['settle_tol']:.3g}")
    if info["classify_non_eq"]:
        lines.append(f"非平衡点分类: 末态窗口 {info['window_len']}×"
                     f"{info['window_stride']} (跨度 {info['window_span']:.3g}), "
                     f"CV<{info['period_cv']:g}; 周期轨按窗口均值分离"
                     f"(容差 {info['merge_tol']:.3g})")
    else:
        lines.append("非平衡点分类: 关闭(未收敛者统一计入 unclassified)")

    # 列说明(平衡点取中间参数的坐标作代表)
    imid = int(ps.size // 2)
    E = np.asarray(spec["eq_coords"], dtype=float)
    names = []
    for k in range(K):
        if k < info["n_equilibria_max"]:
            pt = E[imid, k]
            txt = ("(" + ", ".join(f"{v:.3g}" for v in pt) + ")") \
                if np.all(np.isfinite(pt)) else "(该参数点无此支)"
            names.append(f"{labels[k]}{txt}")
        elif k < info["n_equilibria_max"] + info["n_lc_tracks"]:
            t = k - info["n_equilibria_max"]
            C = np.asarray(spec["lc_centroids"], dtype=float)
            txt = ("(均值 " + ", ".join(f"{v:.3g}" for v in C[t]) + ")") \
                if t < C.shape[0] else ""
            names.append(f"{labels[k]}{txt}")
        else:
            names.append(labels[k])
    lines.append("列: " + " | ".join(names))

    # 数值表
    cw = max(11, max(len(lb) for lb in labels) + 1)
    head = f"{pn:>8s}" + "".join(f"{lb:>{cw}s}" for lb in labels) + \
           f"{'N_att':>7s}{'H':>8s}"
    lines.append("")
    lines.append(head)
    lines.append("-" * len(head))
    show = list(range(ps.size)) if ps.size <= 25 else \
        list(range(0, ps.size, max(1, ps.size // 24)))
    if show[-1] != ps.size - 1:
        show.append(ps.size - 1)
    for i in show:
        row = f"{ps[i]:>8.4g}" + "".join(f"{frac[i, k]:>{cw}.3f}" for k in range(K))
        row += f"{int(spec['n_att'][i]):>7d}{spec['entropy'][i]:>8.3f}"
        lines.append(row)
    if len(show) < ps.size:
        lines.append(f"(共 {ps.size} 点, 上表等距抽取 {len(show)} 点)")

    # 事件
    ev = spec.get("events") or []
    if ev:
        lines.append("")
        lines.append(f"占比跨过 {info['frac_eps']:g} 的事件(参数区间中点; 危机/分岔候选):")
        for p_mid, name, kind in ev:
            lines.append(f"  {pn} ≈ {p_mid:.4g}: {name} 盆地{kind}")
    else:
        lines.append("")
        lines.append(f"无占比跨过 {info['frac_eps']:g} 的事件(该区间内吸引子个数不变)")

    # 最大跳变(哪一列在相邻参数点之间变化最剧烈 = 盆地突变位置)
    if frac.shape[0] > 1:
        D = np.abs(np.diff(frac, axis=0))
        j, k = np.unravel_index(int(np.argmax(D)), D.shape)
        lines.append(f"最大单步跳变: {labels[k]} 由 {frac[j, k]:.3f} 变到 "
                     f"{frac[j + 1, k]:.3f} (Δ={D[j, k]:.3f}), 位于 {pn} ∈ "
                     f"[{ps[j]:.4g}, {ps[j + 1]:.4g}]")

    lines.append("")
    lines.append(f"发散/溢出样本合计 {info['n_fail']} 次重试; "
                 f"抽样噪声 ±{1.0 / np.sqrt(max(2, info['n_samples'])):.3f} (1σ)")
    lines.append("注: 同类的多个共存吸引子(如两支镜像混沌)合并为一列; "
                 "周期轨按末态窗口均值分开; 空间分布请看吸引子盆图。")
    lines.append("    若某段的 fractional 混沌疑似长瞬态(秩序边缘常见), "
                 "把采样时长加长再算一遍即可分辨。")
    return "\n".join(lines)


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