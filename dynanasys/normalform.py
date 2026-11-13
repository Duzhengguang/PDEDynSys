# -*- coding: utf-8 -*-
"""正规型系数与分岔分类（A3 增强）

本模块补齐引擎②(bifpoint) 只"按特征值签名分类"而缺"定量正规型系数"的短板:

  * Hopf 一阶 Lyapunov 系数 l1  —— 判定超临界(l1<0, 稳定极限环) / 亚临界(l1>0)。
  * 中心流形约化 + 有限差分求高阶导数, 对任意维(2–6D)系统通用。
  * 平衡点 / 周期轨分岔的类型标签接口(薄封装, 复用已有判据)。

算法: Kuznetsov《Elements of Applied Bifurcation Theory》(3rd ed.) 公式 (5.10):

    l1 = 1/(2 w0) * Re{ <p, C(q,q,qbar)>
                      - 2 <p, B(q, A0^-1 B(q,qbar))>
                      + <p, B(qbar, (2i w0 I - A0)^-1 B(q,q))> }

【约定要点 —— 全部经解析真值标定, 勿轻改】
 1) q 为 A0 在 λ=+i·w0 的**右**特征向量, 归一化 <q,q>=1 (即 |q|=1)。
    注意 l1 的数值依赖 q 的归一化: 复幅 y=<q,w> 满足 r=sqrt(2)|y|,
    故"极坐标三次系数 s"对应 Kuznetsov 归一化下 l1=2s (见 verify_normalform.py)。
 2) p 是**伴随向量**: A0^T p = λ_bar·p (配对**共轭**特征值), 归一化 <p,q>=1。
    若误配对 λ, 则实矩阵共轭对情形下 <p,q> 精确为 0(斜对称/中心)或数值爆炸。
 3) 内积 <p,v> := Σ conj(p_j)·v_j —— 对**第一个参数共轭线性**、
    对第二个参数线性, 即 numpy 的 np.vdot(v, p)。用 np.vdot(p,v) 会差一个相位。
 4) B、C 用**原始导数**张量收缩:
      B(u,v) = Σ_jkl H[j,k,l] u_k v_l        (H=二阶导, 无 1/2!)
      C(u,v,w) = Σ_jklm T[j,k,l,m] u_k v_l w_m (T=三阶导, 无 1/6!)
    Taylor 展开 f=Ax+1/2 B(x,x)+1/6 C(x,x,x)+... 里的阶乘因子不可重复计入,
    否则 l1 量级会差 2~6 倍。
"""
from __future__ import annotations

import numpy as np
import sympy as sp


# ======================================================================
# Kuznetsov 内积与特征向量
# ======================================================================
def _ip(p, v):
    """Kuznetsov 内积 <p,v> = Σ conj(p_j)·v_j = np.vdot(v, p)。

    对 p 共轭线性、对 v 线性。**注意参数顺序**: 直接写 np.vdot(p,v) 会引入
    一个共轭, 使 l1 符号/相位出错。
    """
    return np.vdot(v, p)


def _right_eigenvector(J, lam):
    """返回 A 在 lam 处的右特征向量 q, 归一化 <q,q>=1 (|q|=1)。

    先用 np.linalg.eig 取全部特征向量, 再挑 lam 对应的那一个并归一。
    """
    ev, evec = np.linalg.eig(np.asarray(J, dtype=float))
    k = int(np.argmin(np.abs(ev - lam)))
    q = np.asarray(evec[:, k], dtype=complex)
    nrm = np.sqrt(np.vdot(q, q).real)
    if nrm <= 0:
        return None
    return q / nrm


def _adjoint_vector(J, lam):
    """返回伴随向量 p, 满足 J^T·p = conj(lam)·p (Kuznetsov 的左/伴随特征向量)。

    用 SVD 求 (J^T - conj(lam)·I) 的零空间。
    注意 np.linalg.svd 返回 A=U·S·Vh, **A 的零空间由 V 的列张成**,
    而 V = conj(Vh.T)。取 Vh 的行会得到共轭(λ_bar)对应的向量 —— 对实矩阵
    的共轭特征值对而言正好等于 q, 代入公式将得到完全错误的 l1。
    """
    n = np.asarray(J).shape[0]
    A = (np.asarray(J, dtype=complex).T - np.conj(lam) * np.eye(n)).astype(complex)
    U, S, Vh = np.linalg.svd(A)
    s0 = S[0] if S[0] > 0 else 1.0
    null_mask = S <= 1e-12 * s0
    if not np.any(null_mask):
        return None
    V = np.conj(Vh.T)              # ← 零空间在 V 的列上
    return V[:, null_mask][:, 0].astype(complex)


# ======================================================================
# 向量场泰勒导数（有限差分）：J(解析) → H(二阶) → T(三阶)
# ======================================================================
def _hess_at(jac, x, n, eps):
    """在 x 处由解析 Jacobi 有限差分出二阶张量 H[j,k,l] = ∂²g_j/(∂x_k∂x_l)。"""
    H = np.zeros((n, n, n))
    for l in range(n):
        step = eps * max(1.0, abs(float(x[l])))
        xp, xm = x.copy(), x.copy()
        xp[l] += step
        xm[l] -= step
        Jp = np.asarray(jac(0.0, xp), dtype=float)
        Jm = np.asarray(jac(0.0, xm), dtype=float)
        H[:, :, l] = (Jp - Jm) / (2.0 * step)
    return H


def taylor_derivatives(f, jac, x0, eps=1e-5):
    """返回在平衡点 x0 处的 J (n,n)、H (n,n,n)、T (n,n,n,n) —— 均为**原始导数**。

    f, jac 为 callable(t, x) -> (n,) / (n,n)，在 Hopf 点参数下求值。
    H/T 由对解析 Jacobi 的中心差分得到（比直接差 f 更准）。
    """
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    J0 = np.asarray(jac(0.0, x0), dtype=float)
    H = _hess_at(jac, x0, n, eps)
    T = np.zeros((n, n, n, n))
    for m in range(n):
        step = eps * max(1.0, abs(float(x0[m])))
        xp, xm = x0.copy(), x0.copy()
        xp[m] += step
        xm[m] -= step
        Hp = _hess_at(jac, xp, n, eps)
        Hm = _hess_at(jac, xm, n, eps)
        T[:, :, :, m] = (Hp - Hm) / (2.0 * step)
    return J0, H, T


# ======================================================================
# 多线性型（原始导数收缩, 不含 1/2! 与 1/3!）
# ======================================================================
def _B(H, u, v):
    """二阶多线性型向量: B_j = Σ_{k,l} H[j,k,l] u_k v_l （原始二阶导数）。"""
    return np.einsum("jkl,k,l->j", H, u, v)


def _C(T, u, v, w):
    """三阶多线性型向量: C_j = Σ_{k,l,m} T[j,k,l,m] u_k v_l w_m （原始三阶导数）。

    Kuznetsov 的 Taylor 展开 f = Ax + ½B(x,x) + (1/6)C(x,x,x) + … 中的
    ½ 与 1/6 已计入展开式, 故 B/C 本身**不再**除以阶乘。
    """
    return np.einsum("jklm,k,l,m->j", T, u, v, w)


# ======================================================================
# 奇异线性方程组求解（带规范条件 <p,h>=0）
# ======================================================================
def _solve_gauge(A, b, p, q):
    """解 A h = b，A 可能奇异(零空间由 q 张成)；投影 b 到 A 值域并令 <p,h>=0。

    使用 Kuznetsov 内积 <p,·> = _ip。调用方须已保证 <p,q>=1。
    """
    b = np.asarray(b, dtype=complex).copy()
    c = _ip(p, b)                    # 投影掉左零空间(由 p 张成)方向的分量
    b = b - c * q                     # 投影到值域
    h, *_ = np.linalg.lstsq(A, b, rcond=None)
    a = _ip(p, h)                     # 去掉沿 q 的自由度(规范)
    h = h - a * q
    return h


# ======================================================================
# Hopf 一阶 Lyapunov 系数
# ======================================================================
def _pick_hopf_eigenvalue(J0, rtol=1e-3):
    """从 J0 的特征值中挑出 Hopf 对 λ=+i·w0（取虚部为正的那一个）。

    返回 (lam, omega0)；非 Hopf 返回 (None, None)。
    """
    ev = np.linalg.eigvals(np.asarray(J0, dtype=float))
    re, im = np.real(ev), np.imag(ev)
    scale = max(1.0, float(np.abs(ev).max()))
    ok = np.abs(re) < rtol * scale
    if not np.any(ok):
        return None, None
    cand = np.where(ok)[0]
    # 虚部为正、且 |虚部| 最大者
    k = int(cand[np.argmax(im[cand])])
    lam = ev[k]
    if abs(lam.imag) <= 1e-8:
        return None, None
    return lam, abs(lam.imag)


def _l1_from_tensors(J0, H, T):
    """Kuznetsov(2004) 公式 (5.10): 由原始导数张量 J0/H/T 计算 Hopf 第一 Lyapunov 系数。

    复用 _pick_hopf_eigenvalue / _right_eigenvector / _adjoint_vector / _B / _C /
    _solve_gauge / _ip。sympy 解析版与有限差分版共用此核心, 保证两路结果一致。
    返回 l1(float) 或 None(非 Hopf / 退化)。
    """
    J0 = np.asarray(J0, dtype=float)
    n = J0.shape[0]
    lam, omega0 = _pick_hopf_eigenvalue(J0)
    if lam is None:
        return None

    q = _right_eigenvector(J0, lam)          # 归一化 <q,q>=1
    if q is None:
        return None
    p = _adjoint_vector(J0, lam)             # 伴随向量, 配对 conj(lam)
    if p is None:
        return None
    pn = _ip(p, q)
    if abs(pn) < 1e-12:                      # <p,q>=0 → 退化(真实病态)
        return None
    p = p / pn                               # 归一化 <p,q>=1

    qbar = np.conj(q)
    B0 = _B(H, q, qbar)          # B(q, qbar)
    B1 = _B(H, q, q)             # B(q, q)
    C0 = _C(T, q, q, qbar)       # C(q, q, qbar)

    # Kuznetsov (2004) 公式 (5.10)
    h1 = np.linalg.solve(J0, B0)                       # A0^-1 B(q, qbar)
    A2 = 2j * omega0 * np.eye(n) - J0
    h2 = _solve_gauge(A2, B1, p, q)                     # (2i w0 I - A0)^-1 B(q,q)

    bracket = (_ip(p, C0)
               - 2.0 * _ip(p, _B(H, q, h1))
               + _ip(p, _B(H, qbar, h2)))
    l1 = float(np.real(bracket) / (2.0 * omega0))
    return l1


def hopf_first_lyapunov_coefficient(f, jac, x0, eps=1e-5):
    """数值计算 Hopf 点的 l1（Kuznetsov 归一化, 有限差分求导）。

    参数
    ----
    f, jac : callable(t, x) -> (n,) / (n,n)，在 Hopf 点参数下求值
    x0     : (n,) 平衡点（Hopf 点处的不动点）

    返回
    ----
    l1 : float  或 None（若 x0 处无 Hopf 特征对 / p 与 q 正交退化）
    """
    x0 = np.asarray(x0, dtype=float)
    J0, H, T = taylor_derivatives(f, jac, x0, eps)
    return _l1_from_tensors(J0, H, T)


def classify_hopf(l1):
    """由 l1 判定临界性（Kuznetsov 约定：l1<0 超临界稳定极限环；l1>0 亚临界）。"""
    if l1 is None:
        return None
    return "supercritical" if l1 < 0 else "subcritical"


# ======================================================================
# 类型标签接口（薄封装，复用已有签名判据）
# ======================================================================
EQ_KIND_CN = {
    "hopf": "Hopf 分岔",
    "fold-eq": "平衡点鞍结/叉形分岔",
}


def classify_equilibrium_bifurcation(eigs):
    """由平衡点 Jacobian 特征值判定分岔类型（候选）。"""
    ev = np.asarray(eigs, dtype=complex)
    i = int(np.argmax(np.real(ev)))
    lam = ev[i]
    if abs(lam.imag) > 1e-8 * max(1.0, abs(lam)):
        return "hopf"
    return "fold-eq"


def classify_cycle_bifurcation(nontrivial, tol_imag=1e-6):
    """由 Floquet 乘子判定周期轨分岔类型（候选），复用 floquet 的判据逻辑。"""
    nt = np.asarray(nontrivial, dtype=complex)
    if nt.size == 0:
        return "none"
    a = np.abs(nt)
    i = int(np.argmax(a))
    mu = nt[i]
    if abs(mu.imag) < tol_imag * max(1.0, abs(mu)):
        return "period-doubling" if mu.real < 0 else "saddle-node"
    return "Neimark-Sacker"


# ======================================================================
# 从 parser.ODESystem 便捷计算（封装 system_fjac）
# ======================================================================
def hopf_l1_from_system(system, x0, pname, pval):
    """给定系统、平衡点 x0、参数名与 Hopf 点参数值，返回 (l1, criticality)。

    复用 floquet.system_fjac 把 ODESystem 适配成 (f, jac)，参数锁定在 Hopf 点。
    """
    from . import floquet
    P = [system.params[p] for p in system.param_names]
    k = system.param_names.index(pname)
    P[k] = float(pval)
    f, jac = floquet.system_fjac(system, P)
    l1 = hopf_first_lyapunov_coefficient(f, jac, x0)
    return l1, classify_hopf(l1)


# ======================================================================
# sympy 解析求导版（与有限差分版并存, 优先使用）
# ======================================================================
def _sympy_subs_dict(system, x0, P, tval=0.0):
    """构造 sympy 求值替换表: 状态变量→x0, 参数→P(按 param_names), 时间→tval。"""
    x0 = np.asarray(x0, dtype=float)
    subs = {v: float(x0[i]) for i, v in enumerate(system.var_syms)}
    subs[system.time_symbol] = float(tval)
    for nm in system.param_names:
        subs[sp.Symbol(nm, real=True)] = float(P[system.param_names.index(nm)])
    return subs


def hopf_l1_sympy(system, x0, pname, pval):
    """用 sympy 解析求二阶/三阶原始导数, 计算 Hopf 第一 Lyapunov 系数。

    利用 parser.ODESystem 自带的 sympy 表达式(system.exprs)与状态符号
    (system.var_syms) 直接解析微分, 比有限差分更精确。落在整数阶骨架(α=1)上,
    与 dynsys11 现有「Lyapunov 仅在 α=1 有定义」约定一致。

    参数
    ----
    system : ODESystem
    x0     : (n,) 平衡点 (Hopf 点处的不动点)
    pname  : str   扫描参数名
    pval   : float Hopf 点处的参数值

    返回
    ----
    l1 : float 或 None (x0 处非 Hopf / 退化)
    """
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    if pname not in system.param_names:
        raise ValueError(f"{pname!r} 不在系统参数 {system.param_names} 中")
    P = [system.params[p] for p in system.param_names]
    P[system.param_names.index(pname)] = float(pval)
    J0 = np.asarray(
        system.jacobian(0.0, x0.reshape(1, -1),
                        np.asarray(P).reshape(1, -1))[0], dtype=float)
    subs = _sympy_subs_dict(system, x0, P)
    H = np.zeros((n, n, n))
    for j in range(n):
        for k in range(n):
            for l in range(n):
                H[j, k, l] = float(
                    system.exprs[j].diff(system.var_syms[k])
                    .diff(system.var_syms[l]).subs(subs).evalf())
    T = np.zeros((n, n, n, n))
    for j in range(n):
        for k in range(n):
            for l in range(n):
                for m in range(n):
                    T[j, k, l, m] = float(
                        system.exprs[j].diff(system.var_syms[k])
                        .diff(system.var_syms[l]).diff(system.var_syms[m])
                        .subs(subs).evalf())
    return _l1_from_tensors(J0, H, T)


def hopf_l1_at(system, x0, pname, pval, method="sympy"):
    """在已知 (x0, pval) 处算 l1 与临界性（手动给点模式）。

    返回结构化 dict: found / is_hopf / at / x0 / omega0 / lambda / l1 /
    criticality / method / reason
    """
    x0 = np.asarray(x0, dtype=float)
    if pname not in system.param_names:
        return {"found": False,
                "reason": f"{pname!r} 不在系统参数 {system.param_names} 中"}
    P = [system.params[p] for p in system.param_names]
    P[system.param_names.index(pname)] = float(pval)
    J0 = np.asarray(
        system.jacobian(0.0, x0.reshape(1, -1),
                        np.asarray(P).reshape(1, -1))[0], dtype=float)
    lam, omega0 = _pick_hopf_eigenvalue(J0)
    if lam is None:
        return {"found": True, "is_hopf": False, "l1": None,
                "criticality": None, "omega0": None, "at": float(pval),
                "x0": x0,
                "reason": "该点 Jacobian 无纯虚特征值对, 非 Hopf 点",
                "eigs": np.linalg.eigvals(J0)}
    l1, used = None, None
    if method in ("sympy", "auto"):
        try:
            l1 = hopf_l1_sympy(system, x0, pname, float(pval))
            used = "sympy"
        except Exception:
            l1 = None
    if l1 is None:
        try:
            l1, _ = hopf_l1_from_system(system, x0, pname, float(pval))
            used = "finite-diff"
        except Exception:
            used = None
    return {"found": True, "is_hopf": True, "at": float(pval), "x0": x0,
            "omega0": omega0, "lambda": lam, "l1": l1,
            "criticality": classify_hopf(l1), "method": used}


def hopf_analysis(system, pname, pa, pb, x_guess, method="sympy", tol=1e-10):
    """自动定位 Hopf 点并算 l1（自动定位模式）。

    先用 bifpoint.locate_hopf 在 [pa, pb] 内定位不动点失稳点, 校验确为 Hopf
    (复共轭对), 再算 l1 与临界性。hopf_l1_at 失败时 sympy→有限差分回退。
    """
    from . import bifpoint
    res = bifpoint.locate_hopf(system, pname, pa, pb, x_guess, tol=tol)
    if not res.get("found"):
        return {"found": False,
                "reason": res.get("reason", "locate_hopf 未定位")}
    if res.get("btype") != "hopf":
        return {"found": True, "is_hopf": False, "at": res["at"],
                "x0": np.asarray(res["x"]), "l1": None, "criticality": None,
                "omega0": None, "btype": res.get("btype"),
                "reason": "定位到的是鞍结/叉形分岔(实部过零为实根), 非 Hopf"}
    out = hopf_l1_at(system, np.asarray(res["x"], dtype=float), pname,
                     res["at"], method=method)
    out["found"] = True
    out["btype"] = "hopf"
    return out


def format_hopf_report(res, system=None, pname=""):
    """把 hopf_analysis / hopf_l1_at 的结果排成文本报告。"""
    L = []
    L.append("=" * 60)
    L.append("第一 Lyapunov 系数 (Hopf 超临界 / 亚临界判定)")
    L.append("=" * 60)
    if not res.get("found"):
        L.append(f"未定位 / 失败: {res.get('reason', '未知原因')}")
        return "\n".join(L)
    if not res.get("is_hopf"):
        L.append(f"判定结果: 非 Hopf 分岔 ({res.get('btype', '?')})")
        L.append(f"  说明: {res.get('reason', '')}")
        L.append(f"  分岔点参数 {pname} = {res.get('at', float('nan')):g}")
        return "\n".join(L)
    l1 = res.get("l1")
    crit = res.get("criticality")
    crit_cn = {"supercritical": "超临界 (稳定极限环, l1<0)",
               "subcritical": "亚临界 (不稳定极限环, l1>0)"}.get(
        crit, "无法判定 (l1 计算失败)")
    L.append("分岔类型: Hopf")
    L.append(f"分岔点参数 {pname} = {res.get('at', float('nan')):g}")
    x0 = res.get("x0")
    if x0 is not None:
        L.append("平衡点 x0 = [" +
                 ", ".join(f"{v:+.6f}" for v in np.asarray(x0)) + "]")
    w0 = res.get("omega0")
    if w0 is not None:
        L.append(f"角频率 ω0 = {w0:.6f}   (频率 f0 = {w0 / (2 * np.pi):.6f} Hz)")
    lam = res.get("lambda")
    if lam is not None:
        L.append(f"特征对 λ = {lam.real:+.6e}{lam.imag:+.6e}j")
    L.append("")
    if l1 is not None:
        L.append(f"第一 Lyapunov 系数 l1 = {l1:+.6e}")
        L.append(f"判定: {crit_cn}")
    else:
        L.append("第一 Lyapunov 系数 l1 计算失败 (退化或求导异常)")
    m = res.get("method")
    if m:
        L.append(f"导数算法: {m}")
    return "\n".join(L)


def find_equilibrium(f, jac, guess, tol=1e-10, maxit=200):
    """牛顿法求 f(x)=0 的实平衡点（f,jac 为 callable(t,x)）；失败返回 None。"""
    x = np.asarray(guess, dtype=float).copy()
    for _ in range(maxit):
        fx = np.asarray(f(0.0, x), dtype=float)
        if np.linalg.norm(fx, np.inf) < tol:
            return x
        Jx = np.asarray(jac(0.0, x), dtype=float)
        try:
            dx = np.linalg.solve(Jx, -fx)
        except np.linalg.LinAlgError:
            return None
        # 步长限制, 提升远离坏初值时的鲁棒性
        step = 1.0
        while step > 1e-12:
            xn = x + step * dx
            fn = np.asarray(f(0.0, xn), dtype=float)
            if np.linalg.norm(fn, np.inf) < np.linalg.norm(fx, np.inf):
                x = xn
                break
            step *= 0.5
        else:
            return None
    return x


def find_equilibrium_at(system, pname, pval, guess):
    """在指定参数值下求系统平衡点（牛顿法）；返回 (x0, ok)。"""
    from . import floquet
    P = [system.params[p] for p in system.param_names]
    k = system.param_names.index(pname)
    P[k] = float(pval)
    f, jac = floquet.system_fjac(system, P)
    x0 = find_equilibrium(f, jac, guess)
    return x0, (x0 is not None)


# ======================================================================
# 第一 Lyapunov 系数谱 l1(p)
# ======================================================================
def _l1_from_tensors_pair(J0, H, T, lam):
    """广义 Kuznetsov 公式: 给定延拓复特征对 lam(取 Im>0 的一支), 不要求 Re=0。

    Hopf 点处 lam = i·ω0, 退化为标准公式 _l1_from_tensors; 沿平衡点分支
    延拓时 Re(lam) ≠ 0 仍有定义, 用于绘制 l1(p) 谱曲线(过零即 Hopf 候选)。
    Im(lam) → 0(实特征对/鞍结方向)时公式奇异, 返回 None, 调用方须先检查。
    """
    J0 = np.asarray(J0, dtype=float)
    n = J0.shape[0]
    lam = complex(lam)
    omega0 = lam.imag
    if omega0 <= 1e-9 * max(1.0, float(abs(lam))):
        return None
    q = _right_eigenvector(J0, lam)              # 归一化 <q,q>=1
    if q is None:
        return None
    p = _adjoint_vector(J0, lam)                 # 伴随向量, 配对 conj(lam)
    if p is None:
        return None
    pn = _ip(p, q)
    if abs(pn) < 1e-12:                          # <p,q>=0 → 退化(真实病态)
        return None
    p = p / pn                                   # 归一化 <p,q>=1

    qbar = np.conj(q)
    B0 = _B(H, q, qbar)          # B(q, qbar)
    B1 = _B(H, q, q)             # B(q, q)
    C0 = _C(T, q, q, qbar)       # C(q, q, qbar)

    h1 = np.linalg.solve(J0, B0)                       # A0^-1 B(q, qbar)
    A2 = 2.0 * lam * np.eye(n) - J0                    # (2λ I - A0), Hopf 处=2iω0 I-A0
    h2 = _solve_gauge(A2, B1, p, q)

    bracket = (_ip(p, C0)
               - 2.0 * _ip(p, _B(H, q, h1))
               + _ip(p, _B(H, qbar, h2)))
    return float(np.real(bracket) / (2.0 * omega0))


def _l1_spec_sympy_factory(system):
    """预解析二/三阶导数张量的 sympy 表达式并 lambdify(只做一次)。

    返回 (fH, fT) —— 调用形式 fH(t, x..., p...) -> 嵌套列表; 失败返回 (None, None)。
    """
    try:
        import sympy as _sp
        p_syms = [_sp.Symbol(nm, real=True) for nm in system.param_names]
        args = [system.time_symbol] + list(system.var_syms) + p_syms
        n = len(system.var_syms)
        H_e = [[[system.exprs[j].diff(system.var_syms[k])
                 .diff(system.var_syms[l])
                 for l in range(n)] for k in range(n)]
               for j in range(n)]
        T_e = [[[[system.exprs[j].diff(system.var_syms[k])
                  .diff(system.var_syms[l]).diff(system.var_syms[m])
                  for m in range(n)] for l in range(n)]
                for k in range(n)] for j in range(n)]
        fH = _sp.lambdify(args, H_e, modules="numpy")
        fT = _sp.lambdify(args, T_e, modules="numpy")
        return fH, fT
    except Exception:
        return None, None


def l1_spectrum(system, pname, p_start, p_end, n_points=41, x0=None,
                method="sympy", token=None):
    """沿参数扫描第一 Lyapunov 系数谱 l1(p)。

    对每个参数点:
      1. Newton 解平衡点 x*(p)(上一点暖启动, 首点用 x0; 失败再试零/一向量);
      2. 取延拓复特征对(与上一点特征值最近的一支, 取 Im>0);
      3. 广义 Kuznetsov 公式算 l1(p) —— 非 Hopf 点也有定义, 曲线连续;
         l1 过零且 Re(λ) 变号处即 Hopf 分岔候选(线性插值定位)。
    method="sympy" 时求导张量只做一次符号微分并 lambdify, 逐点代值求值;
    任一点 sympy 求值失败自动回退有限差分(taylor_derivatives)。

    返回 dict:
      pvals  : (N,) 参数值
      l1     : (N,)  失败处 NaN
      xs     : (N, dim) 平衡点(失败处 NaN)
      lam    : (N,) complex 延拓特征对(失败处 NaN)
      hopf   : list[dict] p / l1 / criticality
      method : "sympy" | "finite-diff" | "mixed"
      warnings : list[str]
    """
    if pname not in system.param_names:
        raise ValueError(f"{pname!r} 不在系统参数 {system.param_names} 中")
    n_points = int(n_points)
    if n_points < 2:
        raise ValueError("谱点数至少为 2")
    dim = system.dim
    k_idx = system.param_names.index(pname)
    pvals = np.linspace(float(p_start), float(p_end), n_points)

    from . import floquet
    fH = fT = None
    if method in ("sympy", "auto"):
        fH, fT = _l1_spec_sympy_factory(system)

    xs = np.full((n_points, dim), np.nan)
    l1s = np.full(n_points, np.nan)
    lams = np.full(n_points, np.nan, dtype=complex)
    used_fd = False
    used_sympy = False
    n_eq_fail = 0
    n_sing = 0
    warm = np.zeros(dim) if x0 is None else np.asarray(x0, float).copy()

    for ip, pv in enumerate(pvals):
        if token is not None:
            token.report((ip + 1) / n_points, f"l1 谱 {ip + 1}/{n_points}")
            token.check()
        P = [system.params[q] for q in system.param_names]
        P[k_idx] = float(pv)
        f, jac = floquet.system_fjac(system, P)
        # 1) 平衡点(暖启动, 失败换初值再试)
        xst = find_equilibrium(f, jac, warm, tol=1e-10)
        if xst is None and (x0 is not None or np.any(warm)):
            xst = find_equilibrium(f, jac, np.zeros(dim))
        if xst is None:
            xst = find_equilibrium(f, jac, np.ones(dim))
        if xst is None:
            n_eq_fail += 1
            continue
        xs[ip] = xst
        warm = xst
        # 2) J0 与延拓特征对
        J0 = np.asarray(
            system.jacobian(0.0, xst.reshape(1, -1),
                            np.asarray(P).reshape(1, -1))[0], dtype=float)
        ev = np.linalg.eigvals(J0)
        scale = max(1.0, float(np.abs(ev).max()))
        if np.all(~(np.abs(ev.imag) > 1e-9 * scale)):
            n_sing += 1
            continue                      # 无复特征对: 曲线留空但暖启动保留
        if np.all(np.isnan(lams[:ip + 1])) or np.isnan(lams[max(ip - 1, 0)]):
            cand = np.where(np.abs(ev.imag) > 1e-9 * scale)[0]
            lam = ev[cand[np.argmax(np.abs(ev.imag[cand]))]]
        else:
            j = int(np.argmin(np.abs(ev - lams[ip - 1])))
            lam = ev[j]
        if lam.imag < 0:
            lam = np.conj(lam)
        lams[ip] = lam
        # 3) H/T 与 l1
        H = T = None
        if fH is not None:
            try:
                vals = [0.0] + [float(v) for v in xst] + [float(q) for q in P]
                H = np.asarray(fH(*vals), dtype=float)
                T = np.asarray(fT(*vals), dtype=float)
                used_sympy = True
            except Exception:
                H = T = None
        if H is None or T is None or H.shape != (dim,) * 3:
            _, H, T = taylor_derivatives(f, jac, xst)
            used_fd = True
        v = _l1_from_tensors_pair(J0, H, T, lam)
        if v is None:
            n_sing += 1
            continue
        l1s[ip] = v

    # Hopf 候选: 相邻有限点 Re(lam) 变号且两侧 Im>0, 线性插值
    # (过零恰落在采样点上也覆盖: r=0 直接取该点; 连续两段各报一次再去重)
    hopf = []
    for ip in range(n_points - 1):
        if not (np.isfinite(lams[ip].real) and np.isfinite(lams[ip + 1].real)):
            continue
        if lams[ip].imag <= 0 or lams[ip + 1].imag <= 0:
            continue
        r0, r1 = lams[ip].real, lams[ip + 1].real
        cross = None
        if r0 == 0.0:
            cross = (pvals[ip], 0.0)
        elif r1 == 0.0:
            cross = (pvals[ip + 1], 1.0)
        elif (r0 > 0) != (r1 > 0):
            w = -r0 / (r1 - r0)
            cross = (pvals[ip] + w * (pvals[ip + 1] - pvals[ip]), w)
        if cross is None:
            continue
        p_star, w = cross
        if hopf and abs(p_star - hopf[-1]["p"]) <= 1e-9 * max(1.0, abs(p_star)):
            continue
        idx = ip if w == 0.0 else (ip + 1 if w == 1.0 else None)
        if idx is not None and np.isfinite(l1s[idx]):
            l1_star = float(l1s[idx])
        else:
            v0, v1 = l1s[ip], l1s[ip + 1]
            l1_star = (v0 + w * (v1 - v0)
                       if (np.isfinite(v0) and np.isfinite(v1)) else np.nan)
        hopf.append({"p": float(p_star),
                     "l1": (None if not np.isfinite(l1_star)
                            else float(l1_star)),
                     "criticality": classify_hopf(l1_star)})

    method_used = ("sympy" if used_sympy and not used_fd else
                   "finite-diff" if used_fd and not used_sympy else "mixed")
    warnings = []
    if n_eq_fail:
        warnings.append(f"{n_eq_fail} 个参数点未收敛到平衡点(曲线留空)")
    if n_sing:
        warnings.append(f"{n_sing} 个参数点无复特征对或公式奇异(l1 留空)")
    return {"pvals": pvals, "l1": l1s, "xs": xs, "lam": lams,
            "hopf": hopf, "method": method_used, "warnings": warnings}


def format_l1_spectrum_report(spec, pname=None):
    """l1 谱文本报告: 方法/符号区间/Hopf 候选/告警。"""
    pname = pname or "p"
    lines = ["=" * 46,
             f"第一 Lyapunov 系数谱 l1({pname})",
             "=" * 46]
    pvals = spec["pvals"]
    l1 = spec["l1"]
    lam = spec["lam"]
    lines.append(f"区间: {pname} ∈ [{pvals[0]:.6g}, {pvals[-1]:.6g}], "
                 f"{len(pvals)} 点, 求导: {spec['method']}")
    fin = np.isfinite(l1)
    if fin.any():
        lines.append(f"l1 范围: [{np.nanmin(l1):.4g}, {np.nanmax(l1):.4g}]")
        # 符号区间
        def _segs(mask):
            out, k = [], 0
            while k < len(mask):
                if mask[k]:
                    k0 = k
                    while k + 1 < len(mask) and mask[k + 1]:
                        k += 1
                    out.append((pvals[k0], pvals[k]))
                k += 1
            return out
        neg = _segs(fin & (l1 < 0))
        pos = _segs(fin & (l1 > 0))
        if neg:
            lines.append("l1 < 0 (超临界环侧): "
                         + ", ".join(f"[{a:.6g}, {b:.6g}]" for a, b in neg))
        if pos:
            lines.append("l1 > 0 (亚临界环侧): "
                         + ", ".join(f"[{a:.6g}, {b:.6g}]" for a, b in pos))
    else:
        lines.append("全程无有效 l1 值")
    lines.append("")
    if spec["hopf"]:
        lines.append("Hopf 候选 (l1 过零 & Re λ 变号):")
        for h in spec["hopf"]:
            cr = {"supercritical": "超临界", "subcritical": "亚临界",
                  None: "l1 未定"}.get(h["criticality"], h["criticality"])
            lv = "未定" if h["l1"] is None else f"{h['l1']:.4g}"
            lines.append(f"  {pname} ≈ {h['p']:.6g}   l1 ≈ {lv}   → {cr}")
    else:
        lines.append("区间内未检测到 l1 过零(无 Hopf 候选)")
    if spec["warnings"]:
        lines.append("")
        lines.append("注意:")
        for w in spec["warnings"]:
            lines.append(f"  - {w}")
    lines.append("")
    lines.append("注: l1 沿延拓复特征对定义(非 Hopf 点亦有值), "
                 "Im λ → 0 处公式奇异留空; 过零点为 Hopf 分岔候选,")
    lines.append("    可用模式 A 在该点附近精确定位并复核。")
    return "\n".join(lines)


__all__ = [
    "taylor_derivatives", "hopf_first_lyapunov_coefficient", "classify_hopf",
    "classify_equilibrium_bifurcation", "classify_cycle_bifurcation",
    "hopf_l1_from_system", "find_equilibrium", "find_equilibrium_at",
    "hopf_l1_sympy", "hopf_l1_at", "hopf_analysis", "format_hopf_report",
    "_l1_from_tensors", "_sympy_subs_dict",
    "l1_spectrum", "format_l1_spectrum_report",
]
