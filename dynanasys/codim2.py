# -*- coding: utf-8 -*-
"""余维-2 分岔检测（A4 增强）

对给定的(参数 p1, p2)二维网格, 在每个网格点求解平衡点、计算 Jacobian 特征值,
并据此分类与定位余维-2 点:

  * cusp     —— 鞍结(折)曲线上 '折' 正规型二次系数 a ≈ 0 的点;
  * BT       —— Takens–Bogdanov: 平衡点为二重零特征值且具有 Jordan 块;
  * GH/Bautin —— 广义 Hopf: Hopf 点上 l1 ≈ 0 (Hopf 正规型一阶 Lyapunov 系数变号)。

算法为网格扫描式(非曲线跟踪), 适合做快速定位; 定位到的候选点可再用
Keller 延拓(A1)精细追踪。Hopf l1 与折叠正规型二阶项依赖 normalform。
"""
from __future__ import annotations

import numpy as np

from . import normalform as _nf


# ----------------------------------------------------------------------
# 在给定参数值下求平衡点 + Jacobian(矩阵) + 真实 Jacobian 可调用对象
# ----------------------------------------------------------------------
def _fjac_at(system, p1, p2, v1, v2, guess):
    """在 (p1=v1, p2=v2) 处求平衡点, 返回 (x0, J_matrix, jac_callable)。

    失败返回 (None, None, None)。
    """
    from . import floquet
    names = system.param_names
    if p1 not in system.params or p2 not in system.params:
        return None, None, None
    P = [system.params[p] for p in names]
    P[names.index(p1)] = float(v1)
    P[names.index(p2)] = float(v2)
    f, jac = floquet.system_fjac(system, P)
    x0 = _nf.find_equilibrium(f, jac, guess)
    if x0 is None:
        return None, None, None
    J = np.asarray(jac(0.0, x0), dtype=float)
    return x0, J, jac


# ----------------------------------------------------------------------
# 单点分类
# ----------------------------------------------------------------------
def classify_point(f, J, x0, jac_real=None, eps=1e-5, tol_zero=1e-7):
    """对单个平衡点(及其 Jacobian)做余维-2 候选分类。

    返回 dict: {'kind': ..., 可能含 'l1'(Hopf) / 'a'(折叠系数) / 'bt'(bool)}。
    jac_real 为真实 Jacobian 可调用对象(用于 Hopf l1 的高阶项); 缺省退化为常量。
    """
    n = J.shape[0]
    ev = np.linalg.eigvals(J)
    re, im = np.real(ev), np.imag(ev)
    scale = max(1.0, np.abs(ev).max())
    tol = tol_zero * scale
    # 纯虚对(Hopf): 实部≈0 且 虚部明显非零 —— 必须在"实二重零"之前判定,
    # 否则线性中心(如广义 Hopf 退化点)的 ±i 会被误判为二重零(BT)。
    hopf_idx = [k for k in range(n)
                if abs(re[k]) < tol and abs(im[k]) > 1e-4 * scale]
    # 实零特征值(实部≈0 且 虚部≈0)
    rzero_idx = [k for k in range(n)
                 if abs(re[k]) < tol and abs(im[k]) < 1e-7 * scale]
    n_hopf = len(hopf_idx)
    n_rzero = len(rzero_idx)

    out = {"kind": "eq"}
    # Hopf 对优先
    if n_hopf >= 2:
        jr = jac_real if jac_real is not None else (lambda t, x: J)
        l1 = _nf.hopf_first_lyapunov_coefficient(f, jr, x0)
        out = {"kind": "hopf", "l1": l1}
        return out

    # 二重(及以上)实零特征值 -> BT 候选(Takens–Bogdanov)
    if n_rzero >= 2:
        null = _nullspace(J, tol=tol_zero * scale + 1e-10)
        jordan = False
        if null.shape[1] >= 2:
            # 几何重数 2: 检查是否仍有 Jordan 块
            for i in range(null.shape[1]):
                Jv = J @ null[:, i]
                proj = null @ (null.T @ Jv)
                if np.linalg.norm(Jv - proj) > 1e-6 * max(1.0, np.linalg.norm(Jv)):
                    jordan = True
                    break
        else:
            # 几何重数 < 代数重数 -> 必有 Jordan 块
            jordan = True
        out = {"kind": "bt", "bt": jordan, "n_zero": n_rzero}
        return out

    # 单实零特征值 -> 折(鞍结), 算折叠正规型二次系数 a
    if n_rzero == 1:
        a = _fold_coefficient(jac_real, J, x0, eps) if jac_real is not None else None
        out = {"kind": "fold", "a": a}
        return out

    return out


def _nullspace(A, tol=1e-10):
    u, s, vh = np.linalg.svd(A)
    rank = int(np.sum(s > tol * s[0])) if s[0] > 0 else 0
    null = vh[rank:].T  # 右零空间
    return null


def _fold_coefficient(jac, J, x0, eps=1e-5):
    """折(鞍结)正规型一维方程的二次系数 a = ½ wᵀ Hess(f)(v,v)。

    v 为 J 的零空间方向, w 为左零空间方向, 归一 wᵀv = 1。cusp 当 a ≈ 0。
    jac 为真实 Jacobian 可调用对象(用于对其有限差分出 Hessian); 缺省无法计算。
    """
    if jac is None:
        return None
    from .normalform import _hess_at
    n = J.shape[0]
    null = _nullspace(J)
    if null.shape[1] == 0:
        return None
    v = null[:, 0]
    nullL = _nullspace(J.T)
    if nullL.shape[1] == 0:
        return None
    w = nullL[:, 0]
    c = np.vdot(w, v)
    if abs(c) < 1e-12:
        return None
    w = w / c  # 归一 wᵀv = 1

    H = _hess_at(jac, x0, n, eps)          # H[j,k,l] = ∂²f_j / (∂x_k ∂x_l)
    g = np.einsum("jkl,k,l->j", H, v, v)
    a = 0.5 * float(np.real(np.vdot(w, g)))
    return a


# ----------------------------------------------------------------------
# 二维网格扫描
# ----------------------------------------------------------------------
def scan_codim2(system, p1, p2, p1_vals, p2_vals, guess, eps=1e-5):
    """对 (p1,p2) 网格扫描, 返回结构化结果 dict。

    结果含:
      'cls'  : shape (len(p2), len(p1)) 的分类字符串数组
      'l1'   : l1 (Hopf 点) 或 nan
      'a'    : 折叠系数 a (折点) 或 nan
      'cusp' : [(p1,p2)] 候选 (折且 |a|≈0)
      'gh'   : [(p1,p2,l1)] 候选 (Hopf 且 |l1|≈0)
      'bt'   : [(p1,p2)] 候选 (二重零 + Jordan 块)
    """
    p1v = np.asarray(p1_vals, float)
    p2v = np.asarray(p2_vals, float)
    ny, nx = len(p2v), len(p1v)
    cls = np.empty((ny, nx), dtype=object)
    l1g = np.full((ny, nx), np.nan)
    ag = np.full((ny, nx), np.nan)
    cusp, gh, bt = [], [], []
    tol_l1, tol_a = 1e-3, 1e-3
    for j, v2 in enumerate(p2v):
        for i, v1 in enumerate(p1v):
            x0, J, jr = _fjac_at(system, p1, p2, v1, v2, guess)
            if x0 is None:
                cls[j, i] = "none"
                continue
            f = _fjac_at_f(system, p1, p2, v1, v2)
            info = classify_point(f, J, x0, jr, eps)
            k = info["kind"]
            cls[j, i] = k
            if k == "hopf":
                l1g[j, i] = info["l1"] if info["l1"] is not None else np.nan
                if info["l1"] is not None and abs(info["l1"]) < tol_l1:
                    gh.append((float(v1), float(v2), float(info["l1"])))
            elif k == "fold":
                ag[j, i] = info["a"] if info["a"] is not None else np.nan
                if info["a"] is not None and abs(info["a"]) < tol_a:
                    cusp.append((float(v1), float(v2)))
            elif k == "bt":
                if info.get("bt"):
                    bt.append((float(v1), float(v2)))
    return {
        "p1": p1, "p2": p2, "p1_vals": p1v, "p2_vals": p2v,
        "cls": cls, "l1": l1g, "a": ag,
        "cusp": cusp, "gh": gh, "bt": bt,
    }


def _fjac_at_f(system, p1, p2, v1, v2):
    """返回锁定参数后的 f（供 classify_point 计算 Hessian）。"""
    from . import floquet
    names = system.param_names
    P = [system.params[p] for p in names]
    P[names.index(p1)] = float(v1)
    P[names.index(p2)] = float(v2)
    f, _ = floquet.system_fjac(system, P)
    return f


# ----------------------------------------------------------------------
# 报告文本化
# ----------------------------------------------------------------------
def report(scan):
    """把 scan_codim2 结果转成中文报告字符串。"""
    lines = ["=== 余维-2 分岔扫描 (cusp / Takens–Bogdanov / 广义 Hopf) ===",
             f"参数网格: {scan['p1']} × {scan['p2']}  "
             f"({len(scan['p1_vals'])}×{len(scan['p2_vals'])})",
             "-" * 54]
    if scan["cusp"]:
        lines.append(f"· cusp 候选(折且 a≈0): {len(scan['cusp'])} 处")
        for c in scan["cusp"][:8]:
            lines.append(f"    ({c[0]:.4f}, {c[1]:.4f})")
    else:
        lines.append("· cusp 候选: 无 (网格内未检测到折曲线上 a≈0)")
    if scan["gh"]:
        lines.append(f"· 广义 Hopf(Bautin)候选(l1≈0): {len(scan['gh'])} 处")
        for g in scan["gh"][:8]:
            lines.append(f"    ({g[0]:.4f}, {g[1]:.4f})  l1={g[2]:+.4f}")
    else:
        lines.append("· 广义 Hopf 候选: 无 (网格内 Hopf 点 l1 均不接近 0)")
    if scan["bt"]:
        lines.append(f"· Takens–Bogdanov 候选(二重零+Jordan块): {len(scan['bt'])} 处")
        for b in scan["bt"][:8]:
            lines.append(f"    ({b[0]:.4f}, {b[1]:.4f})")
    else:
        lines.append("· Takens–Bogdanov 候选: 无")
    from collections import Counter
    cnt = Counter(scan["cls"].ravel())
    lines.append("-" * 54)
    lines.append("网格点分类统计: " + ", ".join(f"{k}={v}" for k, v in cnt.items()))
    return "\n".join(lines)


__all__ = ["classify_point", "scan_codim2", "report", "_fold_coefficient"]
