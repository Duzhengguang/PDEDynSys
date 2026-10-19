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


def hopf_first_lyapunov_coefficient(f, jac, x0, eps=1e-5):
    """数值计算 Hopf 点的 l1（Kuznetsov 归一化）。

    参数
    ----
    f, jac : callable(t, x) -> (n,) / (n,n)，在 Hopf 点参数下求值
    x0     : (n,) 平衡点（Hopf 点处的不动点）

    返回
    ----
    l1 : float  或 None（若 x0 处无 Hopf 特征对 / p 与 q 正交退化）
    """
    x0 = np.asarray(x0, dtype=float)
    n = x0.size
    J0, H, T = taylor_derivatives(f, jac, x0, eps)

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


__all__ = [
    "taylor_derivatives", "hopf_first_lyapunov_coefficient", "classify_hopf",
    "classify_equilibrium_bifurcation", "classify_cycle_bifurcation",
    "hopf_l1_from_system", "find_equilibrium", "find_equilibrium_at",
]
