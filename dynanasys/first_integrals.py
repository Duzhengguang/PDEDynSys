# -*- coding: utf-8 -*-
"""首次积分解析探测（守恒 / 近守恒系统）

本模块为「守恒系统」页签提供**解析层**结论，与 conservative.py 的数值层
（λ₁ 场 / 庞加莱截面 / 返回映射）互补。两部分能力：

A. 通用精确探测 —— polynomial_first_integral_probe()
   在 degree <= D 的多项式空间精确求解 ∇P·F ≡ 0。参数先用 Rational 代入，
   再用 sympy 精确有理秩求零空间。若零空间只有常数，则该次数内**不存在
   非平凡多项式首次积分**。以 a=0（可积极限）为正对照：零空间维数随
   D 增长，证明该探测不是恒返回「无解」。

B. 结构化近积分 —— canonical_near_integral()
   对守恒族
       x' = a z,   y' = b x(1-x^2) - c z,   z' = -d y(1-y^2)
   有精确近积分
       H = d(y^2/2 - y^4/4) - c z^2/2 + b x(1-x^2) z
       dH/dt = a b (1 - 3 x^2) z^2
   a=0 时 H 是精确首次积分（系统可积）；a≠0 时 a 即近可积扰动强度。
   系数 A,B,C,D 由**当前系统的 F 结构**提取（不依赖参数命名），再用
   sympy 对 ∇H·F 与该目标式做恒等验证，并做逐点数值比较；系统不属于
   该族时明确返回 matched=False，不误报。

   推论（写入报告）：x = ±1/sqrt(3) 为零漂移面；z=0 截面上 dH/dt ≡ 0；
   有界轨道必满足长期平均 <(1-3x^2)z^2> -> 0。

C. 漂移量统计 —— h_drift_from_pts() / otsu_separation()
   把 H 在相邻庞加莱截面点上的变化量 ΔH_n 做成可证伪的「规则/混沌」
   分离指标，供 a 参数细扫使用，避免靠目视判断。

依赖：sympy / numpy；system 只需提供 exprs / var_syms / params（parser.ODESystem）。
"""

from __future__ import annotations

import itertools

import numpy as np
import sympy as sp


# ======================================================================
# 0. 内部工具
# ======================================================================
def _rational(v):
    """把浮点数精确化为 Rational(3.3 -> 33/10)，保证后续 rank 是精确秩。"""
    try:
        return sp.Rational(str(float(v)))
    except Exception:
        return sp.nsimplify(v)


def _numeric_field(system):
    """返回 (F, vs)：代入参数数值后的符号右端与变量符号列表。"""
    vs = [sp.Symbol(str(v), real=True) for v in system.var_syms]
    params = getattr(system, "params", {}) or {}
    F = []
    for e in system.exprs:
        e = sp.sympify(e)
        sub = {s: _rational(params[str(s)]) for s in e.free_symbols
               if str(s) in params}
        F.append(sp.expand(e.subs(sub)))
    return F, vs


def _monomials(vs, degree):
    """次数 <= degree 的全部单项式及其指数元组（按总次数升序，顺序稳定）。"""
    exps = [e for e in itertools.product(range(degree + 1), repeat=len(vs))
            if sum(e) <= degree]
    exps.sort(key=lambda e: (sum(e), e))
    mons = [sp.prod(v ** k for v, k in zip(vs, e)) for e in exps]
    return mons, exps


def _lie_matrix(F, vs, degree):
    """构造 Liouville 算子 L(P)=∇P·F 在多项式基下的系数矩阵。

    返回 (M, mons, keys)；M 为 sympy 精确矩阵，列 = 基单项式，
    行 = L(P) 中出现的目标单项式。M 的零空间即首次积分空间。
    右端含非多项式函数（sin/exp...）时返回 None。
    """
    mons, _ = _monomials(vs, degree)
    cols, keys = [], set()
    for m in mons:
        L = sp.expand(sum(sp.diff(m, v) * f for v, f in zip(vs, F)))
        try:
            p = sp.Poly(L, *vs)
        except Exception:
            return None, mons, []
        col = {e: sp.nsimplify(co) for e, co in zip(p.monoms(), p.coeffs())}
        cols.append(col)
        keys.update(col)
    keys = sorted(keys)
    idx = {e: i for i, e in enumerate(keys)}
    M = sp.zeros(len(keys), len(mons))
    for j, col in enumerate(cols):
        for e, co in col.items():
            M[idx[e], j] = co
    return M, mons, keys


def _is_constant(P, vs):
    """多项式是否为常数（不含任何状态变量）。"""
    try:
        return set(sp.sympify(P).free_symbols).isdisjoint(set(vs))
    except Exception:
        return False


# ======================================================================
# A. 通用精确探测：degree <= D 的多项式首次积分
# ======================================================================
def polynomial_first_integral_probe(system, max_degree=6, exact=True,
                                    control=True, control_param="a"):
    """探测 degree <= max_degree 的多项式首次积分 ∇P·F ≡ 0。

    exact=True  -> sympy 精确有理秩（默认，可作为严格断言）
    exact=False -> 浮点 SVD（快，用于大次数快速筛查，结论标注为数值）
    control     -> 额外跑一次 a=0（control_param）的正对照：可积极限下
                   必须出现非平凡首次积分，否则说明探测方法本身失效。
                   用代理对象改写参数副本，不污染传入的 system。

    返回字典：
        supported       : 右端是否为多项式（否则无法用本法）
        degree          : 探测次数上界
        n_monomials     : 基维数
        n_equations     : 系数方程数
        rank, nullity   : 精确秩 / 零空间维数
        has_nontrivial  : 是否存在非常数首次积分
        basis           : 零空间基（多项式字符串，最多 8 条）
        method          : 'sympy-exact-rank' / 'numpy-svd'
        control_param / control_nullity / control_ok
    """
    F, vs = _numeric_field(system)
    M, mons, keys = _lie_matrix(F, vs, max_degree)
    if M is None:
        return {"supported": False, "degree": max_degree,
                "n_monomials": len(mons), "n_equations": 0,
                "rank": None, "nullity": None, "has_nontrivial": None,
                "basis": [], "method": "n/a", "control_param": control_param,
                "control_nullity": None, "control_ok": None,
                "note": "右端含非多项式函数，待定系数法不适用"}
    n = len(mons)
    basis = []
    has_nontrivial = None
    if exact:
        rank = int(M.rank())
        nullity = int(n - rank)
        method = "sympy-exact-rank"
        has_nontrivial = False
        if nullity:
            for v in M.nullspace():
                P = sp.expand(sum(v[i] * mons[i] for i in range(n)))
                # 必须在 sympify 回字符串之前判定（real=True 的符号与
                # sympify 生成的新 Symbol 不相等，会误判为常数）
                if not _is_constant(P, vs):
                    has_nontrivial = True
                basis.append(sp.sstr(sp.simplify(P)))
    else:
        Mn = np.asarray(M.tolist(), dtype=float)
        s = np.linalg.svd(Mn, compute_uv=False)
        tol = s[0] * max(Mn.shape) * np.finfo(float).eps * 10
        rank = int((s > tol).sum())
        nullity = int(n - rank)
        method = "numpy-svd"
        has_nontrivial = nullity > 1
    result = {"supported": True, "degree": max_degree,
              "n_monomials": n, "n_equations": len(keys),
              "rank": rank, "nullity": nullity,
              "has_nontrivial": bool(has_nontrivial),
              "basis": basis[:8], "method": method, "note": "",
              "control_param": control_param,
              "control_nullity": None, "control_ok": None}
    # ---- 正对照：可积极限 a=0 必须能找到非平凡首次积分 ----
    if control and control_param in getattr(system, "params", {}):
        class _Proxy:
            pass
        proxy = _Proxy()
        proxy.exprs = system.exprs
        proxy.var_syms = system.var_syms
        proxy.params = dict(system.params, **{control_param: 0.0})
        Mc, monc, _ = _lie_matrix(*_numeric_field(proxy), max_degree)
        if Mc is not None:
            nc = len(monc)
            nullc = nc - (int(Mc.rank()) if exact else
                          int((np.linalg.svd(np.asarray(Mc.tolist(),
                                                        dtype=float),
                                            compute_uv=False) > 1e-10).sum()))
            result["control_nullity"] = int(nullc)
            result["control_ok"] = bool(nullc > 1)
    return result


# ======================================================================
# B. 结构化近积分 H（该守恒族）
# ======================================================================
def canonical_near_integral(system, n_samples=20000, seed=20261110):
    """验证当前系统是否属于守恒族，并给出精确近积分 H 与 dH/dt。

    A,B,C,D 从 F 结构提取（不依赖参数名）：
        A = ∂F₀/∂z,  B = ∂F₁/∂x|_{0},  C = -∂F₁/∂z,  D = -∂F₂/∂y|_{0}
    H = D(y²/2 - y⁴/4) - C z²/2 + B x(1-x²) z
    恒等检验: ∇H·F - A*B*(1-3x²)z² == 0

    返回字典含 matched / H_str / dH_str / symbolic_residual /
    max_pointwise_error / coeffs / H_expr / dH_expr / vars。
    """
    F, vs = _numeric_field(system)
    out = {"matched": False, "H_str": "", "dH_str": "",
           "symbolic_residual": "", "max_pointwise_error": None,
           "coeffs": {}, "H_expr": None, "dH_expr": None, "vars": vs,
           "note": ""}
    if len(vs) != 3:
        out["note"] = "近积分闭合式仅适用于 3 维守恒族"
        return out
    X, Y, Z = vs
    try:
        A = sp.simplify(sp.diff(F[0], Z))
        B = sp.simplify(sp.diff(F[1], X).subs({X: 0, Y: 0, Z: 0}))
        C = sp.simplify(-sp.diff(F[1], Z))
        D = sp.simplify(-sp.diff(F[2], Y).subs({X: 0, Y: 0, Z: 0}))
        for q in (A, B, C, D):
            if not q.free_symbols.isdisjoint(set(vs)):
                raise ValueError("F 结构不是常系数线性/三次形式")
        H = sp.expand(D * (Y ** 2 / 2 - Y ** 4 / 4) - C * Z ** 2 / 2
                      + B * X * (1 - X ** 2) * Z)
        dH = sp.expand(sum(sp.diff(H, v) * f for v, f in zip(vs, F)))
        target = sp.expand(A * B * (1 - 3 * X ** 2) * Z ** 2)
        res = sp.simplify(dH - target)
    except Exception as exc:
        out["note"] = "结构提取失败: %s" % exc
        return out
    out.update({
        "H_expr": H, "dH_expr": dH, "vars": vs,
        "coeffs": {k: float(v) for k, v in
                   zip(("A", "B", "C", "D"), (A, B, C, D))},
        "H_str": sp.sstr(H),
        "dH_str": sp.sstr(sp.factor(dH)),
        "symbolic_residual": sp.sstr(res),
    })
    if res != 0:
        out["note"] = ("∇H·F 与目标漂移律不恒等，当前系统不属于该守恒族；"
                       "通用多项式探测结论仍然有效")
        return out
    out["matched"] = True
    # 逐点数值验证：刻意走两条独立路径，避免「同一表达式自比较」得到
    # 虚假的 0 残差。
    #   lhs = ∇H(符号微分后 lambdify) · F(system.f 软件实际数值右端)
    #   rhs = A*B*(1-3x²)z²(独立解析式 lambdify)
    if n_samples:
        try:
            fg = sp.lambdify(vs, [sp.diff(H, v) for v in vs], "numpy")
            ft = sp.lambdify(vs, target, "numpy")
            rng = np.random.default_rng(seed)
            P = rng.uniform(-2.0, 2.0, (int(n_samples), 3))
            Fn = np.asarray(system.f(0.0, P, None), dtype=float)
            G = np.column_stack([np.broadcast_to(np.asarray(g, dtype=float),
                                                 (P.shape[0],))
                                 for g in fg(P[:, 0], P[:, 1], P[:, 2])])
            lhs = np.sum(G * Fn, axis=1)
            rhs = np.broadcast_to(np.asarray(ft(P[:, 0], P[:, 1], P[:, 2]),
                                             dtype=float), (P.shape[0],))
            out["max_pointwise_error"] = float(np.max(np.abs(lhs - rhs)))
        except Exception:
            out["max_pointwise_error"] = None
    return out


def near_integral_value(system, states, near=None):
    """计算 H 在状态数组 states(N,3) 上的值（不重做符号验证）。"""
    if near is None:
        near = canonical_near_integral(system, n_samples=0)
    if not near.get("matched"):
        return None
    H = near["H_expr"]
    vs = near["vars"]
    fH = sp.lambdify(vs, H, "numpy")
    S = np.asarray(states, dtype=float)
    return np.asarray(fH(S[:, 0], S[:, 1], S[:, 2]), dtype=float)


# ======================================================================
# C. 漂移量统计（细扫用可证伪指标）
# ======================================================================
def otsu_separation(v, nbins=64):
    """对一维样本做 Otsu 二分，返回 (threshold, sep, frac_low)。

    sep = 类间方差 / 总方差 ∈ [0,1]，越大表示分布越明显双峰。
    用于量化「规则岛(ΔH≈0) + 混沌海(ΔH 大)」的共存程度，
    避免用目视判断参数区。
    """
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 8:
        return 0.0, 0.0, 0.0
    lo, hi = np.percentile(v, [1.0, 99.0])
    if hi <= lo:
        return lo, 0.0, 0.0
    w = np.clip(v, lo, hi)
    hist, edges = np.histogram(w, bins=nbins, range=(lo, hi))
    centers = (edges[:-1] + edges[1:]) / 2
    p = hist.astype(float) / hist.sum()
    omega = np.cumsum(p)
    mu = np.cumsum(p * centers)
    mu_t = mu[-1]
    denom = omega * (1 - omega)
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b = np.where(denom > 0, (mu_t * omega - mu) ** 2 / denom, 0.0)
    k = int(np.nanargmax(sigma_b))
    total_var = float(np.var(w)) or 1.0
    sep = float(sigma_b[k] / total_var)
    thr = float(edges[k + 1])
    return thr, max(0.0, min(sep, 1.0)), float(np.mean(v <= thr))


def h_drift_from_pts(system, pts, near=None):
    """由庞加莱截面点序列 pts(N,3) 统计近积分 H 的逐次漂移 ΔH_n。

    截面上 z = plane_val（本族默认 0），H|_{z=0} = d(y²/2 - y⁴/4)，
    故 ΔH_n 只依赖相邻截面点的 y 值，计算代价极低。

    返回字典: n, h_min, h_max, drift_median, drift_rms, drift_p90,
              otsu_threshold, separation, frac_low (规则成分占比)。
    """
    empty = {"n": 0, "h_min": None, "h_max": None, "drift_median": None,
             "drift_rms": None, "drift_p90": None, "otsu_threshold": None,
             "separation": None, "frac_low": None}
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] < 3:
        return empty
    hv = near_integral_value(system, pts, near=near)
    if hv is None or not np.all(np.isfinite(hv)):
        return empty
    dh = np.abs(np.diff(hv))
    thr, sep, frac_low = otsu_separation(np.log10(dh + 1e-16))
    return {"n": int(dh.size), "h_min": float(hv.min()),
            "h_max": float(hv.max()),
            "drift_median": float(np.median(dh)),
            "drift_rms": float(np.sqrt(np.mean(dh ** 2))),
            "drift_p90": float(np.percentile(dh, 90)),
            "otsu_threshold": thr, "separation": sep,
            "frac_low": frac_low}


# ======================================================================
# D. 报告文本
# ======================================================================
def format_integral_report(probe, near, a_value=None):
    """把解析探测结果格式化为 GUI 结果文本框内容。"""
    lines = ["=== 首次积分解析探测 (sympy 精确有理秩) ==="]
    if not probe.get("supported", False):
        lines.append("  右端非多项式，待定系数法不适用。")
    else:
        lines.append("  多项式基 degree <= %d: %d 项, 系数方程 %d 条"
                     % (probe["degree"], probe["n_monomials"],
                        probe["n_equations"]))
        lines.append("  rank = %d, nullity = %d  [%s]"
                     % (probe["rank"], probe["nullity"], probe["method"]))
        if probe["has_nontrivial"]:
            lines.append("  ⇒ 存在非平凡多项式首次积分:")
            for b in probe["basis"][:4]:
                lines.append("      P = " + b)
        else:
            lines.append("  ⇒ degree <= %d 内无非平凡多项式首次积分"
                         "（零空间仅常数）" % probe["degree"])
        cn = probe.get("control_nullity")
        cp = probe.get("control_param", "a")
        if cn is not None:
            lines.append("  正对照 (临时把 %s 置 0, 不改系统): "
                         "nullity = %d (>1 ⇒ 方法有效)"
                         % (cp, cn))
            lines.append("  结论可信度: %s" % ("PASS — 可积极限确实能找到"
                                          "非平凡首次积分"
                                          if probe.get("control_ok")
                                          else "FAIL — 正对照未复现，"
                                               "本方法结果不可用"))
    lines.append("")
    lines.append("=== 结构化近积分 H / 漂移律 ===")
    if not near.get("matched"):
        lines.append("  当前系统不属于该守恒族，未给出闭合式。"
                     + near.get("note", ""))
        return "\n".join(lines)
    co = near["coeffs"]
    lines.append("  A=%.4g, B=%.4g, C=%.4g, D=%.4g (由 F 结构提取)"
                 % (co["A"], co["B"], co["C"], co["D"]))
    lines.append("  H      = " + near["H_str"])
    lines.append("  dH/dt  = " + near["dH_str"])
    lines.append("  符号恒等残差 = %s" % near["symbolic_residual"])
    e = near["max_pointwise_error"]
    if e is not None:
        lines.append("  逐点数值最大残差 = %.3e (2 万随机点)" % e)
    if a_value is not None:
        if abs(float(a_value)) < 1e-14:
            lines.append("  a = 0: H 为精确首次积分，系统可积（全规则）")
        else:
            lines.append("  a = %g ≠ 0: H 为近积分，a 是近可积扰动强度"
                         % float(a_value))
    lines.append("  零漂移面: x = ±1/sqrt(3) = ±%.6f; "
                 "z=0 截面上 dH/dt ≡ 0" % (1.0 / np.sqrt(3.0)))
    lines.append("  推论: 小 a ⇒ H 慢漂移 ⇒ KAM 岛可长期存活; "
                 "有界轨道满足 <(1-3x²)z²> → 0")
    return "\n".join(lines)
