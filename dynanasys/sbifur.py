# -*- coding: utf-8 -*-
"""随机分岔分析 (A2) —— DynAnaSys 3.0 / 4.0

在随机动力系统内核 (sde.py) 之上提供两类随机分岔的定量判据：

1. **D-bifurcation（动态分岔）**
   最大（对数）Lyapunov 指数 λ₁ 随参数变号的位置。
       λ₁ < 0  -> 几乎必然指数稳定；
       λ₁ > 0  -> 随机不稳定（噪声驱动的指数发散）。
   在参数轴上用 **Illinois 假位法** 精确定位 λ₁(p*) = 0，替代粗糙的抽样扫描。
   先用粗扫描找变号区间（自动选 bracket），再在该区间上细化。

2. **P-bifurcation（现象学分岔）**
   不变测度（稳态密度）的形状随参数发生突变：例如由双峰变单峰、
   或方差/偏度跃变。通过对参数轴扫描不变测度的统计量
   （方差 / 偏度 / 双峰指示），检测统计量曲线的不连续点。
   典型例子是噪声诱导 P-bifurcation：双势阱系统在弱噪声下双峰、
   强噪声下单峰。

依赖：``dynanasys.sde`` 的 ``StochasticSystem`` / ``lyapunov_exponent`` /
``simulate_mc`` / ``equilibria``。

判读注意
--------
* D-bifurcation 的 λ₁ 是**随机** Lyapunov 指数（几乎必然收敛），与确定性
  Routh–Hurwitz 判据不同；噪声会改变 λ₁，因此 λ₁(p)=0 的根位置一般
  与无噪声情形不同。
* P-bifurcation 不要求 λ₁ 变号，二者刻画不同机制，应联合使用。
"""
from __future__ import annotations

import numpy as np


# ======================================================================
# 基础：在给定参数处评估 λ₁ 与不变测度统计量
# ======================================================================
def _param_vector(sysm, param, value):
    """构造第 param 个参数被覆盖为 value 的完整参数向量。"""
    return sysm.param_vector({param: float(value)})


def lyapunov_at(sysm, param, value, ic, t_trans=100.0, t_win=400.0,
                dt=0.01, method="em", seed=20260101, n_mc=1):
    """在参数 param = value 处评估最大 Lyapunov 指数 λ₁。

    返回 float（n_mc==1 时）或 (lam, lams)。
    """
    from .sde import lyapunov_exponent
    P = _param_vector(sysm, param, value)
    lam, _lams, _info = lyapunov_exponent(
        sysm, ic, t_trans=t_trans, t_win=t_win, dt=dt,
        method=method, seed=seed, n_mc=n_mc, P=P)
    return float(lam)


def lyapunov_vs_param(sysm, param, lo, hi, n=40, ic=None,
                      t_trans=100.0, t_win=400.0, dt=0.01, method="em",
                      seed=20260101, n_mc=1):
    """扫描 λ₁ 随参数 param 的曲线。

    返回 dict(p, lam, n, param, lo, hi)。
    """
    if ic is None:
        ic = np.zeros(sysm.dim)
    vals = np.linspace(float(lo), float(hi), int(n) + 1)
    lam = np.empty(vals.size)
    for k, v in enumerate(vals):
        try:
            lam[k] = float(lyapunov_at(sysm, param, v, ic, t_trans=t_trans,
                                       t_win=t_win, dt=dt, method=method,
                                       seed=int(seed) + 131 * k, n_mc=n_mc))
        except Exception:
            lam[k] = np.nan
    return {"param": param, "p": vals, "lam": lam, "n": int(n),
            "lo": float(lo), "hi": float(hi)}


# ======================================================================
# D-bifurcation：λ₁(p) = 0 的 Illinois 假位法定位
# ======================================================================
def _illinois(f, a, b, fa, fb, tol=1e-4, maxit=60):
    """Illinois 假位法求根（对重根有加速修正）。

    返回 (root, n_iter) 或 (None, 0)（若区间内不变号）。
    """
    if fa * fb > 0:
        return None, 0
    if abs(fa) < abs(fb):
        a, b, fa, fb = b, a, fb, fa
    for _ in range(maxit):
        if b - a <= tol or fb == 0:
            return float(b), _
        x = b - fb * (b - a) / (fb - fa)
        # 评估新点（捕获数值异常）
        try:
            fx = float(f(x))
        except Exception:
            return None, 0
        if fa * fx < 0:               # 根在 [a, x]
            a, fa = x, fx
        else:                          # 根在 [x, b]，Illinois 折半另一侧
            b, fb = x, fx
            fa *= 0.5
        if abs(fb) <= 1e-12 or (b - a) <= tol:
            return float(b), _
    return float(b), maxit


def D_bifurcation(sysm, param, lo, hi, ic=None, n_scan=24,
                  t_trans=100.0, t_win=400.0, dt=0.01, method="em",
                  seed=20260101, n_mc=1, tol=1e-3, maxit=80):
    """定位随机 D-bifurcation：λ₁(p*) = 0 的参数值。

    先用 n_scan 点粗扫描找变号区间（bracket），再用 Illinois 细化。

    返回 dict：
      found          bool
      p_star         float | None
      bracket        (lo, hi) 变号区间
      scan_p / scan_lam  粗扫描曲线（供绘图）
      n_iter         Illinois 迭代次数
      note           str
    """
    if ic is None:
        ic = np.zeros(sysm.dim)
    vals = np.linspace(float(lo), float(hi), int(n_scan) + 1)
    lam = np.array([
        float(lyapunov_at(sysm, param, v, ic, t_trans=t_trans, t_win=t_win,
                          dt=dt, method=method,
                          seed=int(seed) + 131 * k, n_mc=n_mc))
        for k, v in enumerate(vals)
    ])

    out = {"param": param, "found": False, "p_star": None,
           "bracket": None, "scan_p": vals, "scan_lam": lam,
           "n_iter": 0, "note": "区间内 λ₁ 未变号，未检出 D-bifurcation"}

    # 找第一个变号区间（允许 NaN 跳过）
    for i in range(vals.size - 1):
        a, b = vals[i], vals[i + 1]
        fa, fb = lam[i], lam[i + 1]
        if not (np.isfinite(fa) and np.isfinite(fb)):
            continue
        if fa * fb <= 0:
            # 精化
            def g(p):
                return float(lyapunov_at(sysm, param, p, ic, t_trans=t_trans,
                                         t_win=t_win, dt=dt, method=method,
                                         seed=int(seed), n_mc=n_mc))
            root, nit = _illinois(g, a, b, fa, fb, tol=tol, maxit=maxit)
            out.update(found=True, p_star=root, bracket=(float(a), float(b)),
                       n_iter=nit,
                       note="已定位 λ₁ 变号点（Illinois 细化）")
            return out
    return out


# ======================================================================
# P-bifurcation：不变测度统计量的参数扫描
# ======================================================================
def invariant_statistic(sysm, param, value, stat="var", ic=None, n_mc=4000,
                        t_trans=200.0, t_win=300.0, dt=0.01, method="em",
                        seed=20260101, record_var=0, nbins=60):
    """在参数 param = value 处，用 Monte Carlo 系综估计不变测度的统计量。

    stat 可选：
      "var"     —— 稳态方差（边缘矩）
      "mean"    —— 稳态均值
      "skew"    —— 偏度（三阶中心矩 / 标准差³）
      "kurt"    —— 峰度（超额峰度，减 3）
      "bimodal" —— 双峰指示（∈[0,1]，高=双峰，0=单峰）

    返回 float（stat != "bimodal"）或 (score, hist, edges)。
    """
    from .sde import simulate_mc
    if ic is None:
        ic = np.zeros(sysm.dim)
    P = _param_vector(sysm, param, value)
    _, trajs = simulate_mc(sysm, ic, t_trans + t_win, n_mc=int(n_mc), dt=dt,
                           method=method, seed=seed, P=P, store_every=10 ** 9)
    rv = record_var if isinstance(record_var, int) else \
        sysm.variables.index(str(record_var))
    ensemble = trajs[:, -1, rv].astype(float)          # 终态系综
    ensemble = ensemble[np.isfinite(ensemble)]
    if ensemble.size < 50:
        return 0.0

    if stat == "mean":
        return float(np.mean(ensemble))
    if stat == "var":
        return float(np.var(ensemble, ddof=1))
    if stat == "skew":
        return float(_skew(ensemble))
    if stat == "kurt":
        return float(_kurt(ensemble))
    if stat == "bimodal":
        return _bimodality(ensemble, nbins=nbins)
    raise ValueError(f"未知 stat={stat!r}")


def _skew(x):
    m = np.mean(x)
    s = np.std(x, ddof=1)
    if s <= 0:
        return 0.0
    return float(np.mean(((x - m) / s) ** 3))


def _kurt(x):
    m = np.mean(x)
    s = np.std(x, ddof=1)
    if s <= 0:
        return 0.0
    return float(np.mean(((x - m) / s) ** 4) - 3.0)


def _bimodality(x, nbins=60):
    """双峰指示 ∈[0,1]：在平滑直方图上找两主峰之间的最深谷。

    0 = 单峰；接近 1 = 明显的双峰（谷深相对主峰）。

    鲁棒性处理：
      * 先做 5 点均匀平滑，抑制计数噪声（宽而平的分布若不做平滑，
        相邻 bin 的随机起伏会被误判为「峰-谷-峰」给出虚高的分数）；
      * 要求两主峰相隔 >= 5 个 bin，避免把同一主峰两侧的噪声当成双峰。
    """
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if x.size < 50:
        return 0.0
    lo, hi = float(x.min()), float(x.max())
    if hi - lo <= 0:
        return 0.0
    hist, _ = np.histogram(x, bins=int(nbins), range=(lo, hi))
    if hist.sum() == 0:
        return 0.0
    hist = hist.astype(float) / hist.sum()
    # 5 点均匀平滑（mode="same"，边缘不外推）
    sm = np.convolve(hist, np.ones(5) / 5.0, mode="same")
    maxima = [i for i in range(1, sm.size - 1)
              if sm[i] > sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] > 0]
    if len(maxima) < 2:
        return 0.0
    maxima.sort(key=lambda i: sm[i], reverse=True)
    # 取相隔 >= 5 bins 的最高两峰
    best = None
    for i in maxima:
        for j in maxima:
            if i < j and j - i >= 5:
                best = (i, j)
                break
        if best:
            break
    if best is None:
        return 0.0
    i1, i2 = best
    valley = float(sm[i1:i2 + 1].min())
    peak_min = min(sm[i1], sm[i2])
    if peak_min <= 0:
        return 0.0
    return float((peak_min - valley) / peak_min)


def P_bifurcation(sysm, param, lo, hi, n=30, stat="bimodal", ic=None,
                  n_mc=4000, t_trans=200.0, t_win=300.0, dt=0.01,
                  method="em", seed=20260101, record_var=0, nbins=60,
                  bimodal_thresh=0.15):
    """扫描不变测度统计量，检测 P-bifurcation（形状突变）。

    对单峰/双峰统计量，所谓 P-bifurcation 即双峰指示跌破（或跃过）
    阈值的位置——典型的是噪声诱导的「双峰→单峰」转变。

    返回 dict：
      param, p, stat_vals, n, stat, record
      candidates  —— 检测到的突变参数列表
      note
    """
    if ic is None:
        ic = np.zeros(sysm.dim)
    rv = record_var if isinstance(record_var, int) else \
        sysm.variables.index(str(record_var))
    vals = np.linspace(float(lo), float(hi), int(n) + 1)
    svals = np.empty(vals.size)
    for k, v in enumerate(vals):
        try:
            r = invariant_statistic(sysm, param, v, stat=stat, ic=ic,
                                    n_mc=int(n_mc), t_trans=t_trans,
                                    t_win=t_win, dt=dt, method=method,
                                    seed=int(seed) + 911 * k,
                                    record_var=rv, nbins=nbins)
            svals[k] = float(r)
        except Exception:
            svals[k] = np.nan

    out = {"param": param, "p": vals, "stat_vals": svals, "n": int(n),
           "stat": stat, "record": sysm.variables[rv], "candidates": []}

    if stat == "bimodal":
        mask = np.isfinite(svals)
        if mask.sum() >= 2:
            # 找双峰指示首次跌破阈值的参数（双峰→单峰转变）
            cross = np.nonzero((svals[:-1] >= bimodal_thresh)
                               & (svals[1:] < bimodal_thresh))[0]
            if cross.size:
                i = int(cross[0])
                # 线性插值到阈值
                a, b = vals[i], vals[i + 1]
                sa, sb = svals[i], svals[i + 1]
                pc = a + (bimodal_thresh - sa) * (b - a) / (sb - sa) \
                    if sb != sa else a
                out["candidates"].append(float(pc))
                out["note"] = (f"检出双峰→单峰 P-bifurcation，约在 "
                              f"{pc:.4g}")
            else:
                out["note"] = "扫描区间内未检出双峰→单峰转变"
    else:
        # 对均值/方差类统计量，检测曲线斜率的局部突变（不连续）
        mask = np.isfinite(svals)
        if mask.sum() >= 3:
            dp = np.diff(vals[mask])
            ds = np.diff(svals[mask])
            slope = np.abs(ds / dp)
            med = np.median(slope)
            hi = np.where(slope > 3.0 * med + 1e-12)[0]
            cand = []
            for h in hi:
                cand.append(float(0.5 * (vals[mask][h] + vals[mask][h + 1])))
            out["candidates"] = cand
            out["note"] = (f"检出 {len(cand)} 处统计量跃变" if cand
                          else "扫描区间内未检出明显跃变")
    return out


# ======================================================================
# 报告
# ======================================================================
def format_report(sysm, d_res=None, p_res=None):
    """把 D/P-bifurcation 结果汇总为中文报告文本。"""
    lines = ["=== A2 · 随机分岔分析 ===", "-" * 58]
    if d_res is not None:
        lines.append("【D-bifurcation · λ₁ 变号】")
        if d_res["found"]:
            lines.append(f"  参数 {d_res['param']} ≈ {d_res['p_star']:.6g} 处"
                         f" λ₁ 由负变正（或反之）。")
            b = d_res["bracket"]
            if b:
                lines.append(f"  变号区间: [{b[0]:.4g}, {b[1]:.4g}]，"
                             f"Illinois 迭代 {d_res['n_iter']} 次。")
        else:
            lines.append("  扫描区间内 λ₁ 未变号，未检出 D-bifurcation。")
        lam = d_res.get("scan_lam")
        if lam is not None and np.isfinite(lam).any():
            lines.append(f"  λ₁ 扫描范围: "
                         f"[{np.nanmin(lam):.4g}, {np.nanmax(lam):.4g}]。")
    if p_res is not None:
        lines.append("【P-bifurcation · 不变测度形状突变】")
        lines.append(f"  统计量: {p_res['stat']}（记录变量 "
                     f"{p_res['record']}）")
        if p_res["candidates"]:
            cs = ", ".join(f"{c:.4g}" for c in p_res["candidates"])
            lines.append(f"  检出突变参数: {cs}")
        else:
            lines.append("  扫描区间内未检出明显形状突变。")
    return "\n".join(lines)


__all__ = [
    "lyapunov_at", "lyapunov_vs_param", "D_bifurcation",
    "invariant_statistic", "P_bifurcation", "format_report",
]
