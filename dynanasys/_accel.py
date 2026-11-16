# -*- coding: utf-8 -*-
"""Numba JIT 加速: 把"整条积分循环"编译成机器码。

对标 Dynamics Solver 的核心思想 —— 它把用户方程连同积分器一起编译成可高速
执行的原生代码, 而不是在 Python 层逐步调度。这里我们用 Numba 做等价的事:
由 sympy 表达式生成右端函数源码, 再把它嵌进一个 *完整的定步长 RK4 时间循环*
并 JIT 编译; 这样一次 njit 调用就跑完整个积分(几万步), Python 层只在最外层
调用一次, 彻底消除"每步调用 njit 核"的调度开销。

鲁棒性:
  * 若 numba 不可用 / 编译失败 / 方程含 numba 不支持的函数, make_integrator
    返回 None, 引擎自动回退到 sympy-lambdify 的向量化路径(功能完全不变);
  * 同一组方程只编译一次(按方程文本缓存), 后续调用直接复用已编译机器码。
"""
from __future__ import annotations

import numpy as np

_CACHE = {}
_LYAP_CACHE = {}
_HAVE_NUMBA = None


def _have_numba():
    """惰性探测 numba 是否可用(不在模块导入时触发 numba 的昂贵导入)。

    关键: 吸引子盆的多进程 worker 只走 lambdify 路径, 根本用不到 numba;
    若顶层就 import numba, 每个子进程都会白白付出 ~2s 的导入代价。
    """
    global _HAVE_NUMBA
    if _HAVE_NUMBA is None:
        try:
            import numba  # noqa: F401
            _HAVE_NUMBA = True
        except Exception:
            _HAVE_NUMBA = False
    return _HAVE_NUMBA


def _numba_symbols():
    """惰性导入 numba 并返回 (njit, prange); 不可用由调用方捕获。"""
    from numba import njit, prange
    return njit, prange


def _make_f_vec_source(system, dim, npar):
    """生成 *原地写入* 的 _f_vec(s, Pn, out) 源码(零分配, 避免逐步内存开销)。

    s 为 (dim,) 状态数组, Pn 为 (npar,) 参数数组, out 为 (dim,) 输出数组。
    用唯一占位符号 V0..V{n-1} / Q0..Q{m-1} 替换原变量/参数名, 避免和 sin/exp
    等数学函数名发生子串误替换; 之后再做字符串替换映射到 s[i] / Pn[j]。
    """
    from sympy import Symbol
    from sympy.printing.lambdarepr import lambdarepr
    vs = list(system.variables)
    ps = list(system.param_names)
    vmap = {v: i for i, v in enumerate(vs)}
    pmap = {p: j for j, p in enumerate(ps)}

    def _remap(s):
        if not isinstance(s, Symbol):
            return s
        if s.name in vmap:
            return Symbol("V%d" % vmap[s.name])
        if s.name in pmap:
            return Symbol("Q%d" % pmap[s.name])
        return s

    lines = ["@njit(fastmath=True)", "def _f_vec(s, Pn, out):"]
    for i, e in enumerate(system.exprs):
        e2 = e.replace(lambda s: isinstance(s, Symbol), _remap)
        lines.append("    out[%d] = %s" % (i, lambdarepr(e2)))
    src = "\n".join(lines)

    repl = {}
    for i in range(dim):
        repl["V%d" % i] = "s[%d]" % i
    for j in range(npar):
        repl["Q%d" % j] = "Pn[%d]" % j
    for k, v in repl.items():
        src = src.replace(k, v)
    return src


def _make_kernel_source(system, dim, npar):
    f_src = _make_f_vec_source(system, dim, npar)
    return (
        "import numpy as np\n"
        "import math\n"
        "from math import sin, cos, tan, asin, acos, atan, atan2\n"
        "from math import sinh, cosh, tanh, exp, log, sqrt, floor, ceil, fabs, fmod\n"
        "def Abs(x): return math.fabs(x)\n"
        "def sign(x): return (1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0))\n"
        "def Max(a, b): return math.fmax(a, b)\n"
        "def Min(a, b): return math.fmin(a, b)\n"
        "def Heaviside(x): return (1.0 if x > 0.0 else 0.0)\n"
        "pi = 3.141592653589793\n"
        "E = 2.718281828459045\n"
        + f_src + "\n"
        "@njit(parallel=True, fastmath=True)\n"
        "def _rk4_traj(S0, P, dt, n_steps):\n"
        "    N = S0.shape[0]\n"
        "    out = np.empty((N, n_steps + 1, %d))\n" % dim +
        "    for n in prange(N):\n"
        "        s = np.empty(%d); k1 = np.empty(%d); k2 = np.empty(%d)\n" % (dim, dim, dim) +
        "        k3 = np.empty(%d); k4 = np.empty(%d); s2 = np.empty(%d)\n" % (dim, dim, dim) +
        "        s3 = np.empty(%d); s4 = np.empty(%d)\n" % (dim, dim) +
        "        for i in range(%d):\n" % dim +
        "            s[i] = S0[n, i]\n"
        "            out[n, 0, i] = s[i]\n"
        "        Pn = P[n]\n"
        "        for k in range(1, n_steps + 1):\n"
        "            _f_vec(s, Pn, k1)\n"
        "            for i in range(%d):\n" % dim +
        "                s2[i] = s[i] + 0.5 * dt * k1[i]\n"
        "            _f_vec(s2, Pn, k2)\n"
        "            for i in range(%d):\n" % dim +
        "                s3[i] = s[i] + 0.5 * dt * k2[i]\n"
        "            _f_vec(s3, Pn, k3)\n"
        "            for i in range(%d):\n" % dim +
        "                s4[i] = s[i] + dt * k3[i]\n"
        "            _f_vec(s4, Pn, k4)\n"
        "            for i in range(%d):\n" % dim +
        "                s[i] = s[i] + (dt / 6.0) * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])\n"
        "                out[n, k, i] = s[i]\n"
        "    return out\n"
    )


def make_integrator(system):
    """为给定系统编译"整循环"RK4 核; 失败返回 None(引擎自动回退 lambdify)"""
    if not _have_numba():
        return None
    key = (tuple(str(e) for e in system.exprs), tuple(system.param_names))
    if key in _CACHE:
        return _CACHE[key]

    kernel = None
    try:
        dim = system.dim
        npar = len(system.param_names)
        njit, prange = _numba_symbols()
        src = _make_kernel_source(system, dim, npar)
        ns = {"njit": njit, "prange": prange, "np": np, "math": __import__("math")}
        exec(src, ns)
        kernel = _Kernel(traj=ns["_rk4_traj"])
    except Exception:
        kernel = None

    _CACHE[key] = kernel
    return kernel


class _Kernel:
    """编译后的整循环积分核"""

    __slots__ = ("traj",)

    def __init__(self, traj):
        self.traj = traj            # (S0[N,dim], P[N,npar], dt, n_steps) -> (N, n+1, dim)


# ======================================================================
# Lyapunov 谱专用"整循环"核: 状态方程 + Jacobian + 切空间同步 RK4 + 连续
# QR(Modified Gram-Schmidt) 全部嵌进一个 njit 函数, 一次调用跑完瞬态+窗口。
# 对标 Dynamics Solver 的做法 —— 不在 Python 层逐步调度 Jacobian 与 QR。
# 数学函数头(与 make_integrator 共用同一套命名空间约定)
# ======================================================================
_HEADER = (
    "import numpy as np\n"
    "import math\n"
    "from math import sin, cos, tan, asin, acos, atan, atan2\n"
    "from math import sinh, cosh, tanh, exp, log, sqrt, floor, ceil, fabs, fmod\n"
    "def Abs(x): return math.fabs(x)\n"
    "def sign(x): return (1.0 if x > 0.0 else (-1.0 if x < 0.0 else 0.0))\n"
    "def Max(a, b): return math.fmax(a, b)\n"
    "def Min(a, b): return math.fmin(a, b)\n"
    "def Heaviside(x): return (1.0 if x > 0.0 else 0.0)\n"
    "pi = 3.141592653589793\n"
    "E = 2.718281828459045\n"
)


def _make_j_vec_source(system, dim, npar):
    """生成 *原地写入* 的 _j_vec(s, Pn, J) 源码(J 为 (dim,dim) 行优先)。

    元素 J[i,j] = ∂f_i / ∂x_j, 由 sympy 解析 Jacobian(system._jac_expr)生成。
    按符号名替换(与 _make_f_vec_source 同一机制), 避免 Symbol 带 real 假设
    造成的对象相等 subs 失效。
    """
    from sympy import Symbol
    from sympy.printing.lambdarepr import lambdarepr
    vs = list(system.variables)
    ps = list(system.param_names)
    vmap = {v: i for i, v in enumerate(vs)}
    pmap = {p: j for j, p in enumerate(ps)}

    def _remap(s):
        if not isinstance(s, Symbol):
            return s
        if s.name in vmap:
            return Symbol("V%d" % vmap[s.name])
        if s.name in pmap:
            return Symbol("Q%d" % pmap[s.name])
        return s

    Jm = system._jac_expr
    lines = ["@njit(fastmath=True)", "def _j_vec(s, Pn, J):"]
    for i in range(dim):
        for j in range(dim):
            e2 = Jm[i, j].replace(lambda s: isinstance(s, Symbol), _remap)
            lines.append("    J[%d, %d] = %s" % (i, j, lambdarepr(e2)))
    src = "\n".join(lines)
    repl = {}
    for i in range(dim):
        repl["V%d" % i] = "s[%d]" % i
    for j in range(npar):
        repl["Q%d" % j] = "Pn[%d]" % j
    for k, v in repl.items():
        src = src.replace(k, v)
    return src


# 整循环 Lyapunov 核: 一次调用跑完 瞬态 + 窗口(Benettin + 连续 QR)
_LYAP_KERNEL = """\
@njit(fastmath=True)
def _mmul(A, B, C):
    d = A.shape[0]
    for i in range(d):
        for j in range(d):
            acc = 0.0
            for k in range(d):
                acc += A[i, k] * B[k, j]
            C[i, j] = acc


@njit(parallel=True, fastmath=False)
def _lyap_traj(S0, P, dt, n_trans, n_win):
    N = S0.shape[0]
    dim = S0.shape[1]
    sums = np.zeros((N, dim))
    failed = np.zeros((N,), dtype=np.int64)
    for n in prange(N):
        s = np.empty(dim)
        s0 = np.empty(dim)
        for i in range(dim):
            s[i] = S0[n, i]
            s0[i] = S0[n, i]
        Pn = P[n]
        ks1 = np.empty(dim); ks2 = np.empty(dim); ks3 = np.empty(dim); ks4 = np.empty(dim)
        s2 = np.empty(dim); s3 = np.empty(dim); s4 = np.empty(dim)
        kt1 = np.empty((dim, dim)); kt2 = np.empty((dim, dim))
        kt3 = np.empty((dim, dim)); kt4 = np.empty((dim, dim))
        V = np.empty((dim, dim)); V2 = np.empty((dim, dim))
        V3 = np.empty((dim, dim)); V4 = np.empty((dim, dim))
        TA = np.empty((dim, dim)); TB = np.empty((dim, dim))
        TC = np.empty((dim, dim)); TD = np.empty((dim, dim))
        # ---- 瞬态(仅状态) ----
        for k in range(n_trans):
            _f_vec(s, Pn, ks1)
            for i in range(dim):
                s2[i] = s[i] + 0.5 * dt * ks1[i]
            _f_vec(s2, Pn, ks2)
            for i in range(dim):
                s3[i] = s[i] + 0.5 * dt * ks2[i]
            _f_vec(s3, Pn, ks3)
            for i in range(dim):
                s4[i] = s[i] + dt * ks3[i]
            _f_vec(s4, Pn, ks4)
            for i in range(dim):
                s[i] = s[i] + (dt / 6.0) * (ks1[i] + 2.0 * ks2[i] + 2.0 * ks3[i] + ks4[i])
            ok = True
            for i in range(dim):
                if s[i] != s[i]:
                    ok = False
            if not ok:
                for i in range(dim):
                    s[i] = s0[i]
        # ---- 切空间初始化为单位阵 ----
        for i in range(dim):
            for j in range(dim):
                V[i, j] = 1.0 if i == j else 0.0
        # ---- Benettin + 连续 QR(Modified Gram-Schmidt) ----
        for k in range(n_win):
            _f_vec(s, Pn, ks1)
            _j_vec(s, Pn, kt1)
            _mmul(kt1, V, TA)
            for i in range(dim):
                s2[i] = s[i] + 0.5 * dt * ks1[i]
            for i in range(dim):
                for j in range(dim):
                    V2[i, j] = V[i, j] + 0.5 * dt * TA[i, j]
            _f_vec(s2, Pn, ks2)
            _j_vec(s2, Pn, kt2)
            _mmul(kt2, V2, TB)
            for i in range(dim):
                s3[i] = s[i] + 0.5 * dt * ks2[i]
            for i in range(dim):
                for j in range(dim):
                    V3[i, j] = V[i, j] + 0.5 * dt * TB[i, j]
            _f_vec(s3, Pn, ks3)
            _j_vec(s3, Pn, kt3)
            _mmul(kt3, V3, TC)
            for i in range(dim):
                s4[i] = s[i] + dt * ks3[i]
            for i in range(dim):
                for j in range(dim):
                    V4[i, j] = V[i, j] + dt * TC[i, j]
            _f_vec(s4, Pn, ks4)
            _j_vec(s4, Pn, kt4)
            _mmul(kt4, V4, TD)
            for i in range(dim):
                s[i] = s[i] + (dt / 6.0) * (ks1[i] + 2.0 * ks2[i] + 2.0 * ks3[i] + ks4[i])
            for i in range(dim):
                for j in range(dim):
                    V[i, j] = V[i, j] + (dt / 6.0) * (TA[i, j] + 2.0 * TB[i, j] + 2.0 * TC[i, j] + TD[i, j])
            # Gram-Schmidt 正交化 -> Q, 累计 log(对角)
            for j in range(dim):
                nrm = 0.0
                for i in range(dim):
                    nrm += V[i, j] * V[i, j]
                nrm = sqrt(nrm)
                if nrm < 1e-300:
                    nrm = 1e-300
                sums[n, j] += log(nrm)
                for i in range(dim):
                    V[i, j] = V[i, j] / nrm
                for c in range(j + 1, dim):
                    dot = 0.0
                    for i in range(dim):
                        dot += V[i, j] * V[i, c]
                    for i in range(dim):
                        V[i, c] = V[i, c] - dot * V[i, j]
            ok = True
            for i in range(dim):
                if s[i] != s[i]:
                    ok = False
            if not ok:
                for i in range(dim):
                    s[i] = s0[i]
                for i in range(dim):
                    for j in range(dim):
                        V[i, j] = 1.0 if i == j else 0.0
                failed[n] = 1
    return sums, failed
"""


_LYAP_CACHE = {}


class _LyapKernel:
    """编译后的 Lyapunov 整循环核"""

    __slots__ = ("traj",)

    def __init__(self, traj):
        # (S0[N,dim], P[N,npar], dt, n_trans, n_win) -> (sums[N,dim], failed[N])
        self.traj = traj


def make_lyap_kernel(system):
    """为给定系统编译 Lyapunov 整循环核; 失败返回 None(引擎回退 lambdify)"""
    if not _have_numba():
        return None
    key = (tuple(str(e) for e in system.exprs), tuple(system.param_names))
    if key in _LYAP_CACHE:
        return _LYAP_CACHE[key]

    kernel = None
    try:
        dim = system.dim
        npar = len(system.param_names)
        njit, prange = _numba_symbols()
        src = (_HEADER
               + _make_f_vec_source(system, dim, npar) + "\n"
               + _make_j_vec_source(system, dim, npar) + "\n"
               + _LYAP_KERNEL)
        ns = {"njit": njit, "prange": prange, "np": np, "math": __import__("math")}
        exec(src, ns)
        kernel = _LyapKernel(traj=ns["_lyap_traj"])
    except Exception:
        kernel = None

    _LYAP_CACHE[key] = kernel
    return kernel


# ======================================================================
# 分数阶 Lyapunov 谱整循环核
# ----------------------------------------------------------------------
# 与 fengine._lyap_batch_frac 数学同构: 状态 x 全记忆 Caputo PECE、
# 切空间 Phi 分段重启 Benettin QR。区别是把 n_total 步的 Python 循环、
# 每步 (N, n) 权重临时数组与 4 次右端调用编译进一个 njit 核, 并用
# prange 按扫描点多核并行。权重只传 (N, n) 的 A2/C 表, 核内直接索引,
# 不构造每步 W 数组 —— 这是消除 O(N*n^2) 内存流量的关键。
#
# 严格复刻 fengine 的两处既有口径:
#   * jacobian 收 (N, dim*dim) 的 yp_phi 时只取展平后的前 dim 个分量;
#   * 段边界 QR 取 |diag(R)| 累加, 段首基线重置为 Q 并清空该段历史。
# ======================================================================
_LYAP_FRAC_KERNEL = """\
@njit(fastmath=True)
def _mmul_frac(A, B, C):
    d = A.shape[0]
    for i in range(d):
        for j in range(d):
            acc = 0.0
            for k in range(d):
                acc += A[i, k] * B[k, j]
            C[i, j] = acc


@njit(fastmath=True)
def _inv_upper(R, M, dim):
    # R 上三角, 解 R @ M = I (M 亦上三角), 按列回代。
    # 手写而不用 np.linalg.inv: 避免每次 QR 的 LAPACK 调用与奇异时的 inf。
    for i in range(dim):
        for j in range(dim):
            M[i, j] = 0.0
    for j in range(dim):
        for i in range(j, -1, -1):
            acc = 1.0 if i == j else 0.0
            for k in range(i + 1, j + 1):
                acc -= R[i, k] * M[k, j]
            r = R[i, i]
            if abs(r) < 1.0e-150:
                M[i, j] = 0.0
            else:
                M[i, j] = acc / r


@njit(fastmath=True)
def _right_mul_hist(Gh, M, T, upto, dim):
    # Gh[0..upto, :, :] 整体右乘 M (历史同步重标度)。
    for j in range(upto + 1):
        for i in range(dim):
            for c in range(dim):
                acc = 0.0
                for k in range(dim):
                    acc += Gh[j, i, k] * M[k, c]
                T[i, c] = acc
        for i in range(dim):
            for c in range(dim):
                Gh[j, i, c] = T[i, c]


@njit(parallel=True, fastmath=False)
def _lyap_frac_traj(S0, P, A2, C, tail, dt, n_trans, n_win, qr_every, delayed):
    N = S0.shape[0]
    dim = S0.shape[1]
    n_total = n_trans + n_win
    dd = dim * dim
    sums = np.zeros((N, dim))
    wtime = np.zeros(N)
    for n in prange(N):
        x0 = np.empty(dim)
        for i in range(dim):
            x0[i] = S0[n, i]
        Pn = P[n]
        Xh = np.zeros((n_total + 2, dim))
        if delayed == 1:
            # D 口径(瞬态不推变分): 只需窗口局部历史 g[j] = J(x_{n_trans+j})·Φ_j
            GhL = np.zeros((n_win + 2, dim, dim))
        else:
            Gh = np.zeros((n_total + 2, dim, dim))
        D0 = np.eye(dim)
        Sx = np.zeros(dim)
        Sphi = np.zeros(dd)
        fn = np.empty(dim)
        yp = np.empty(dim)
        fyp = np.empty(dim)
        xnew = np.empty(dim)
        ypp = np.empty(dd)
        fpp = np.empty(dd)
        Phinew = np.empty(dd)
        Jm = np.empty((dim, dim))
        JV = np.empty((dim, dim))
        Phi = np.empty((dim, dim))
        M = np.empty((dim, dim))
        T = np.empty((dim, dim))
        tl = tail[n]
        # f_0 = f(x0);  g_0 = J(x0) @ I = J(x0)
        for i in range(dim):
            yp[i] = x0[i]
        _f_vec(yp, Pn, fn)
        for i in range(dim):
            Xh[0, i] = fn[i]
        _j_vec(yp, Pn, Jm)
        if delayed == 1:
            if n_trans == 0:
                # g[0] = J(x_0)·I (n_trans=0 时 D ≡ P)
                for i in range(dim):
                    for j in range(dim):
                        GhL[0, i, j] = Jm[i, j]
        else:
            for i in range(dim):
                for j in range(dim):
                    Gh[0, i, j] = Jm[i, j]
        last = 0
        last_k = 0
        for ns in range(n_total):
            nsp1 = ns + 1
            # ---- 状态 x: 全历史 PECE 卷积 (两种口径相同) ----
            for d in range(dim):
                Sx[d] = 0.0
            for c in range(dd):
                Sphi[c] = 0.0
            if delayed == 1:
                for j in range(nsp1):
                    if j == 0:
                        w = A2[n, nsp1]
                    else:
                        w = C[n, nsp1 - j]
                    for d in range(dim):
                        Sx[d] += w * Xh[j, d]
            else:
                for j in range(nsp1):
                    if j == 0:
                        w = A2[n, nsp1]
                    else:
                        w = C[n, nsp1 - j]
                    for d in range(dim):
                        Sx[d] += w * Xh[j, d]
                    for i in range(dim):
                        for c in range(dim):
                            Sphi[i * dim + c] += w * Gh[j, i, c]
            for d in range(dim):
                yp[d] = x0[d] + Sx[d] + tl * Xh[ns, d]
            _f_vec(yp, Pn, fyp)
            for d in range(dim):
                v = x0[d] + Sx[d] + tl * fyp[d]
                xnew[d] = v if math.isfinite(v) else x0[d]
            _f_vec(xnew, Pn, fn)
            for d in range(dim):
                Xh[nsp1, d] = fn[d]
            # ---- 切空间 Phi ----
            if delayed == 1:
                if nsp1 <= n_trans:
                    if nsp1 == n_trans:
                        # g[0] = J(x(t_trans))·I: 局部递推历史首项, 使 D 口径
                        # 严格等价于从 t_trans 重启 P 递推
                        _j_vec(xnew, Pn, Jm)
                        for i in range(dim):
                            for j in range(dim):
                                GhL[0, i, j] = Jm[i, j]
                    continue          # 瞬态段不推变分方程
                kp1 = nsp1 - n_trans
                # 局部卷积: 权重只依赖步数差(均匀网格平移不变)
                for j in range(kp1):
                    if j == 0:
                        w = A2[n, kp1]
                    else:
                        w = C[n, kp1 - j]
                    for i in range(dim):
                        for c in range(dim):
                            Sphi[i * dim + c] += w * GhL[j, i, c]
                for c in range(dd):
                    ypp[c] = D0[c // dim, c % dim] + Sphi[c] + tl * GhL[kp1 - 1, c // dim, c % dim]
                _j_vec(yp, Pn, Jm)             # 状态预测值 yp_x 处求 J
                for i in range(dim):
                    for j in range(dim):
                        Phi[i, j] = ypp[i * dim + j]
                _mmul_frac(Jm, Phi, JV)
                for i in range(dim):
                    for j in range(dim):
                        fpp[i * dim + j] = JV[i, j]
                for c in range(dd):
                    Phinew[c] = D0[c // dim, c % dim] + Sphi[c] + tl * fpp[c]
                for i in range(dim):
                    for j in range(dim):
                        Phi[i, j] = Phinew[i * dim + j]
                _j_vec(xnew, Pn, Jm)
                _mmul_frac(Jm, Phi, JV)
                for i in range(dim):
                    for j in range(dim):
                        GhL[kp1, i, j] = JV[i, j]
                # ---- QR 度量 + 历史同步重标度 (窗口内全额计分) ----
                mx = 0.0
                for c in range(dd):
                    av = abs(Phinew[c])
                    if av > mx:
                        mx = av
                if (kp1 % qr_every == 0) or (kp1 == n_win) or (mx > 1.0e100):
                    for i in range(dim):
                        for j in range(dim):
                            Phi[i, j] = Phinew[i * dim + j]
                    Q, R = np.linalg.qr(Phi)
                    dvec = np.empty(dim)
                    for j in range(dim):
                        v = abs(R[j, j])
                        dvec[j] = v if v > 1.0e-300 else 1.0e-300
                    for j in range(dim):
                        sums[n, j] += log(dvec[j])
                    wtime[n] += (kp1 - last_k) * dt
                    _inv_upper(R, M, dim)
                    _mmul_frac(D0, M, JV)
                    for i in range(dim):
                        for j in range(dim):
                            D0[i, j] = JV[i, j]
                    _right_mul_hist(GhL, M, T, kp1, dim)
                    last_k = kp1
            else:
                # ---- P 口径: 同一套全历史权重 ----
                for c in range(dd):
                    ypp[c] = D0[c // dim, c % dim] + Sphi[c] + tl * Gh[ns, c // dim, c % dim]
                _j_vec(yp, Pn, Jm)                 # 状态预测值 yp_x 处求 J (修正点)
                for i in range(dim):
                    for j in range(dim):
                        Phi[i, j] = ypp[i * dim + j]
                _mmul_frac(Jm, Phi, JV)
                for i in range(dim):
                    for j in range(dim):
                        fpp[i * dim + j] = JV[i, j]
                for c in range(dd):
                    Phinew[c] = D0[c // dim, c % dim] + Sphi[c] + tl * fpp[c]
                for i in range(dim):
                    for j in range(dim):
                        Phi[i, j] = Phinew[i * dim + j]
                _j_vec(xnew, Pn, Jm)
                _mmul_frac(Jm, Phi, JV)
                for i in range(dim):
                    for j in range(dim):
                        Gh[nsp1, i, j] = JV[i, j]
                # ---- QR 度量 + 历史同步重标度 ----
                mx = 0.0
                for c in range(dd):
                    av = abs(Phinew[c])
                    if av > mx:
                        mx = av
                if (nsp1 % qr_every == 0) or (nsp1 == n_total) or (mx > 1.0e100):
                    for i in range(dim):
                        for j in range(dim):
                            Phi[i, j] = Phinew[i * dim + j]
                    Q, R = np.linalg.qr(Phi)
                    dvec = np.empty(dim)
                    for j in range(dim):
                        v = abs(R[j, j])
                        dvec[j] = v if v > 1.0e-300 else 1.0e-300
                    win_steps = nsp1 - max(last, n_trans)
                    if win_steps < 0:
                        win_steps = 0
                    wf = win_steps / max(1, nsp1 - last)
                    if wf > 1.0:
                        wf = 1.0
                    for j in range(dim):
                        sums[n, j] += wf * log(dvec[j])
                    wtime[n] += win_steps * dt
                    _inv_upper(R, M, dim)
                    _mmul_frac(D0, M, JV)
                    for i in range(dim):
                        for j in range(dim):
                            D0[i, j] = JV[i, j]
                    _right_mul_hist(Gh, M, T, nsp1, dim)
                    last = nsp1
    return sums, wtime
"""


_LYAP_FRAC_CACHE = {}


class _LyapFracKernel:
    """编译后的分数阶 Lyapunov 整循环核"""

    __slots__ = ("traj",)

    def __init__(self, traj):
        # (S0[N,dim], P[N,npar], A2[N,Lw], C[N,Lw-1], tail[N], dt,
        #  n_trans, n_win, qr_every, delayed) -> (sums[N,dim], wtime[N])
        # delayed: 0=P 口径(Φ 从 t=0 起步, 瞬态不计分); 1=D 口径(瞬态不推变分,
        #          Φ 在 t_trans 以 I 局部重起步, 窗口内全额计分)
        self.traj = traj


def make_lyap_frac_kernel(system):
    """为给定系统编译分数阶 LE 整循环核; 不可用/失败返回 None(引擎回退 NumPy 路径)"""
    if not _have_numba():
        return None
    key = (tuple(str(e) for e in system.exprs), tuple(system.param_names))
    if key in _LYAP_FRAC_CACHE:
        return _LYAP_FRAC_CACHE[key]

    kernel = None
    try:
        dim = system.dim
        npar = len(system.param_names)
        njit, prange = _numba_symbols()
        src = (_HEADER
               + _make_f_vec_source(system, dim, npar) + "\n"
               + _make_j_vec_source(system, dim, npar) + "\n"
               + _LYAP_FRAC_KERNEL)
        ns = {"njit": njit, "prange": prange, "np": np, "math": __import__("math")}
        exec(src, ns)
        kernel = _LyapFracKernel(traj=ns["_lyap_frac_traj"])
    except Exception:
        kernel = None

    _LYAP_FRAC_CACHE[key] = kernel
    return kernel
