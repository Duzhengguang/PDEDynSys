# -*- coding: utf-8 -*-
"""B5 · 离散时滞微分方程 (DDE): 方法步积分 + 平衡点分支延拓 + 时滞 Hopf

系统形式(自治, 单个离散时滞):

        ẋ(t) = f(x(t), x(t-τ), μ),     x ∈ Rⁿ,  τ > 0

时滞量在输入里用 `~` 后缀标记: `x~` 表示 x(t-τ), `y~` 表示 y(t-τ)。
方程其余部分与整数阶 ODE 完全一致(同一套函数白名单/参数扫描规则)。

与分数阶记忆的区别(为什么不能复用 fengine)
------------------------------------------
分数阶 Caputo 导数的"记忆"是分布在整个历史区间上的加权积分, 数值方案
(PECE)围绕内存核设计; 而 DDE 只依赖 t-τ 这一个时刻, 平衡点条件、
稳定性判据、数值方案全都不同。本模块独立实现, 不与 fengine 混用。

三块内容
--------
1. **平衡点分支**(与 τ 无关): 常值解要求 f(x*, x*, μ) = 0 —— 把时滞变量
   x~ 换回 x 就得到一条普通 ODE, 其平衡点分支就是 DDE 的平衡点分支。
   沿该分支的延拓(折点 / 分支点)直接复用 A1 的 fdecont 伪弧长延拓器。

2. **稳定性(特征方程)**: 线性化

        A = ∂f/∂x(t),   B = ∂f/∂x(t-τ)

   后得到(无限维)特征方程

        det( A + B e^{-λτ} - λI ) = 0                    (根有无穷多个)

   渐近稳定 ⟺ 全部根 Re λ < 0。两套求根手段:

   * **unstable_count** —— 闭合围线辐角原理。围线取右半圆
     {Re λ > 0, |λ| < R}, R = ‖A‖∞+‖B‖∞+1: 由 λ = A + B e^{-λτ} 直接放缩
     知 |λ| ≤ ‖A‖∞+‖B‖∞(Re λ ≥ 0 时 e^{-λτ} 的模 ≤ 1), 故**全部失稳根
     必在该围线内**。沿围线(虚轴段 + 圆弧段)密集采样 g(λ)=det M(λ) 的
     相角, 累计增量即得框内根数; g 是整函数, 采样足够密时结果精确。
     代价只是几百次小矩阵 det, 适合沿分支逐点调用。
   * **char_roots** —— 矩形框内**定位**根: 辐角原理递归四分含根子框,
     再用牛顿精化(λ ← λ - 1/tr(M⁻¹M'), M' = -τB e^{-λτ} - I; 用到
     g'/g = tr(M⁻¹M'), 不显式求 det, 也无溢出问题)。用于按需给出根表。

3. **时滞 Hopf**(DDE-BIFTOOL 意义的分岔): 一对复根穿越虚轴 λ = iω,
   在 (μ, ω) 上牛顿求解复方程

        H(μ, ω) = det( A(μ) + B(μ) e^{-iωτ} - iωI ) = 0

   (复方程 = 2 个实方程, 2 个实未知量, 恰定)。这与 ODE Hopf 完全不同:
   ODE Hopf 是 det(A - iωI) = 0 对单个 μ 成立的孤立事件, 而时滞 Hopf
   的 (μ, ω) 曲线可以扫出一片区域, 同一 μ 上可以出现多次 Hopf(不同根对)。

   **fdecont 报出的 ODE Hopf 对 DDE 不成立**: fdecont 沿分支监控的是
   ODE Jacobian J 的复特征对实部, 而 DDE 的稳定性由特征方程决定, 两者
   没有蕴含关系。因此 continue_dde 的回报只保留 fdecont 的折点/分支点
   (平衡点条件与 τ 无关, 这两类严格成立), 剔除此类 Hopf 条目。

积分器(方法步, method of steps)
--------------------------------
统一网格 h, 每步 RK4; 时滞项 x(t-τ) 由**已算出**的网格值做三次 Hermite
插值(用网格点上的 x 与 f), 插值误差 O(h⁴) 与 RK4 匹配, 整体四阶。
步长取 h ≤ τ, 保证任一阶段的时滞采样时刻都落在已算区间内; τ 不必是 h
的整数倍。t ≤ t0 的历史由 hist(常数或 callable)给出。

已知边界
--------
* 只处理**单个**离散时滞 τ(全系统同一个 τ); 多时滞/分布时滞不在范围。
* 时滞 Hopf 的法向(Normal form / 第一 Lyapunov 系数)需要无限维中心流形
  与伴随特征函数, 不在本模块范围; 报告给出的是**穿越方向** dσ/dμ
  (失稳根数对 μ 的差商), 足以判断参数增大是否失稳。
* 极限环分支(时滞 Hopf 之后的小振幅周期轨)不带延拓, 可用时滞积分直接
  看相图。
"""
from __future__ import annotations

import re

import numpy as np
import sympy as sp

from . import parser as _parser
from .parser import ODESystem, EquationParseError, split_equation_ex

__all__ = ["DDESystem", "char_roots", "unstable_count", "integrate_dde",
           "continue_dde", "report", "stability_report", "dde_figures"]


# ----------------------------------------------------------------------
# 输入解析
# ----------------------------------------------------------------------
_DELAY_RE = re.compile(r"([A-Za-z_]\w*)~")
_HIST_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*\(\s*0\s*\)\s*=\s*(.+)$")
_ASSIGN_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*=\s*(.+)$")
_DERIV_LHS_RE = re.compile(r"['.\u2032/]")


def _strip_comment(line):
    i = line.find("#")
    return line if i < 0 else line[:i]


def parse_dde_text(text):
    """把 DDE 文本规格拆成 (方程行, 去时滞记号后的方程行, tau, 参数, 历史)

    行类型:
        dx/dt = r*x*(1 - x~)     方程(时滞量写 x~)
        tau = 1.0                 时滞量
        r = 2.0                   参数赋值
        x(0) = 0.5                历史初值(常数)
    其余行忽略。返回 (eqs, eqs_ode, tau, params, hist)
    """
    eqs, eqs_ode, params, hist = [], [], {}, {}
    tau = None
    for raw in str(text).splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        m = _HIST_RE.match(line)
        if m:
            hist[m.group(1)] = float(m.group(2))
            continue
        m = _ASSIGN_RE.match(line)
        if m and not _DERIV_LHS_RE.search(m.group(1)):
            name, val = m.group(1), m.group(2).strip()
            if name == "tau":
                tau = float(val)
            else:
                try:
                    params[name] = float(val)
                except ValueError as exc:
                    raise EquationParseError(
                        f"参数赋值无法解析: {line!r} ({exc})") from exc
            continue
        eqs.append(line)
        eqs_ode.append(_DELAY_RE.sub(r"\1", line))
    if not eqs:
        raise EquationParseError("没有检测到任何 DDE 方程(时滞量请用 x~ 记法)")
    if tau is None:
        tau = 1.0
    if tau <= 0:
        raise EquationParseError("tau 必须为正数")
    return eqs, eqs_ode, float(tau), params, hist


class DDESystem:
    """单个离散时滞的自治 DDE 数值封装

    Parameters
    ----------
    text : str | None
        DDE 文本规格(见 parse_dde_text); 与下面几个参数二选一。
    equations : list[str] | None
        方程行, 时滞量写 `x~`。
    tau : float
        时滞量(全系统同一个)。
    params : dict[str, float] | None
        参数取值。
    variables : list[str] | None
        状态变量名; 缺省用 x, y, z, w 的前 n 个。
    hist : dict[str, float] | None
        t ≤ 0 的历史初值(常数); 缺省 0。
    """

    def __init__(self, text=None, equations=None, tau=1.0, params=None,
                 variables=None, hist=None):
        if text is not None:
            equations, eqs_ode, tau, params, hist = parse_dde_text(text)
        else:
            eqs_ode = [_DELAY_RE.sub(r"\1", e) for e in (equations or [])]
            if not eqs_ode:
                raise EquationParseError("没有检测到任何 DDE 方程")
        self.tau = float(tau)
        params = dict(params or {})
        hist = dict(hist or {})

        # ---- 方程左右端(原始行保留 ~ , 去记号行用于平衡点 ODE) ----
        raw_d = [split_equation_ex(e) for e in equations]
        raw_d = [r for r in raw_d if r is not None and r[1]]
        n_dim = len(raw_d)
        if variables is None:
            variables = ["x", "y", "z", "w"][:n_dim]
        self.dim = n_dim
        self.variables = [str(v) for v in variables]

        # ---- 符号: 当前态 v 与时滞态 v_d ----
        self.time_symbol = sp.Symbol(_parser.TIME_SYMBOL, real=True)
        self.var_syms = [sp.Symbol(v, real=True) for v in self.variables]
        self.delay_syms = [sp.Symbol(v + "_d", real=True)
                           for v in self.variables]

        # ---- 右端解析: x~ -> x_d, 沿用 ODE 的白名单/参数预扫描 ----
        rhs_list = [_DELAY_RE.sub(r"\1_d", r[1]) for r in raw_d]
        scan_names = list(self.variables) + [v + "_d" for v in
                                             self.variables]
        user_syms, kw_hits = _parser.scan_user_symbols(rhs_list, scan_names)
        if kw_hits:
            raise EquationParseError(
                "参数名不能是 Python 保留字: " + ", ".join(sorted(kw_hits)))
        local = dict(_parser._ALLOWED_FUNCS)
        local.update(_parser._ALLOWED_CONSTS)
        local[_parser.TIME_SYMBOL] = self.time_symbol
        for v, s in zip(self.variables, self.var_syms):
            local[v] = s
        for v, s in zip(self.variables, self.delay_syms):
            local[v + "_d"] = s
        local.update(user_syms)

        exprs = []
        for i, rhs in enumerate(rhs_list):
            try:
                exprs.append(sp.sympify(rhs, locals=local))
            except Exception as exc:
                raise EquationParseError(
                    f"方程 {i+1} 无法解析: {rhs!r} ({exc})") from exc
        # exprs_d: 含 v 与 v_d(时滞场);  exprs: 平衡点场(v_d -> v)
        self.exprs_d = exprs
        self.exprs = [e.subs({d: v for d, v in
                              zip(self.delay_syms, self.var_syms)})
                      for e in exprs]

        # ---- 参数表(时滞表达式里的自由符号; tau 若显式出现也在内) ----
        free = set()
        for e in exprs:
            free |= {str(s) for s in e.free_symbols}
        names = set(self.variables) | {v + "_d" for v in self.variables}
        par_names = sorted(free - names - {_parser.TIME_SYMBOL})
        self.param_names = par_names
        missing = [p for p in par_names if p not in params]
        if missing:
            raise EquationParseError(
                "以下参数未给取值: " + ", ".join(missing) +
                f"  (请在规格里补一行, 例如 {missing[0]}=1.0)")
        self.params = {p: float(params[p]) for p in par_names}

        # ---- 历史初值 ----
        self.hist = {v: float(hist.get(v, 0.0)) for v in self.variables}

        # ---- 平衡点系统: 时滞变量换回当前变量后的普通 ODE ----
        #      (平衡点条件 f(x,x,μ)=0 与 τ 无关, 这是 A1 延拓器能复用的依据)
        self.eq_system = ODESystem(
            eqs_ode, variables=list(self.variables),
            params={**self.params, "tau": self.tau})

        # ---- f / A / B 数值化 ----
        args = ([self.time_symbol] + list(self.var_syms) +
                list(self.delay_syms) +
                [sp.Symbol(p, real=True) for p in self.param_names])
        Jx = sp.Matrix(self.dim, self.dim,
                       lambda i, j: sp.diff(exprs[i], self.var_syms[j]))
        Jd = sp.Matrix(self.dim, self.dim,
                       lambda i, j: sp.diff(exprs[i], self.delay_syms[j]))
        try:
            self._fD = sp.lambdify(args, exprs, modules="numpy")
            self._AD = sp.lambdify(args, Jx.tolist(), modules="numpy")
            self._BD = sp.lambdify(args, Jd.tolist(), modules="numpy")
        except Exception as exc:                       # pragma: no cover
            raise EquationParseError(
                f"生成数值函数失败: {exc}") from exc

    # ------------------------------------------------------------------
    def describe(self):
        eqs = " ; ".join(f"d{v}/dt={e}" for v, e in
                         zip(self.variables, self.exprs_d))
        pars = ", ".join(f"{p}={self.params[p]:g}" for p in self.param_names)
        return (f"DDE: {self.dim} 维, τ={self.tau:g}\n"
                f"  方程: {eqs}\n  参数: {pars or '(无)'}")

    def _P(self, P):
        if P is None:
            return [self.params[p] for p in self.param_names]
        return [float(v) for v in P]

    def P_with(self, pname, pval):
        """把参数 pname 临时改成 pval 后的参数向量(其余取当前值)"""
        return [float(pval) if p == pname else self.params[p]
                for p in self.param_names]

    # ------------------------------------------------------------------
    def f_delayed(self, t, x, xd, P=None):
        """时滞向量场 f(t, x(t), x(t-τ)); x/xd 形如 (dim,) -> (dim,)"""
        x = np.atleast_1d(np.asarray(x, dtype=float))
        xd = np.atleast_1d(np.asarray(xd, dtype=float))
        argv = ([float(t)] + list(x) + list(xd) + self._P(P))
        return np.asarray(self._fD(*argv), dtype=float)

    def jac_AB(self, x, P=None):
        """在点 x 处返回 (A, B): A=∂f/∂x(t), B=∂f/∂x(t-τ)"""
        x = np.atleast_1d(np.asarray(x, float))
        argv = [0.0] + list(x) + list(x) + self._P(P)
        A = np.asarray(self._AD(*argv), dtype=float).reshape(self.dim,
                                                             self.dim)
        B = np.asarray(self._BD(*argv), dtype=float).reshape(self.dim,
                                                             self.dim)
        return A, B

    # ------------------------------------------------------------------
    def stability(self, x, P=None):
        """返回 (失稳根个数, 是否稳定, 是否临界)"""
        A, B = self.jac_AB(x, P)
        return unstable_count(A, B, self.tau)

    def roots_at(self, x, P=None, **kw):
        """特征方程根表(按 Re 降序)"""
        return char_roots(*self.jac_AB(x, P), self.tau, **kw)

    def history_fn(self):
        """把常数历史包成 callable(t) -> (dim,)"""
        x0 = np.asarray([self.hist[v] for v in self.variables], float)
        return lambda t: x0.copy()

    def integrate(self, t1, x0=None, h=0.01, hist=None):
        """方法步积分到 t1; 返回 (ts, X)  X 形如 (J+1, dim)"""
        if x0 is None:
            x0 = np.asarray([self.hist[v] for v in self.variables], float)
        return integrate_dde(self.f_delayed, self.tau, 0.0, float(t1),
                             np.asarray(x0, float), hist=hist, h=h)


# ----------------------------------------------------------------------
# 特征方程: 批量相角工具
# ----------------------------------------------------------------------
def _phase_batch(Ms):
    """ stacked det 的相角; 按行最大模做正缩放(保相位, 防溢出)

    Ms: (..., n, n) complex -> (...,) 相角。|det| 极小(轮廓上有根)的样本
    用相邻样本线性插值补上, 避免 unwrap 被单个坏点带偏。
    """
    Ms = np.asarray(Ms, dtype=complex)
    rn = np.max(np.abs(Ms), axis=-1, keepdims=True)
    rn = np.where(rn > 0.0, rn, 1.0)
    d = np.linalg.det(Ms / rn)
    ph = np.angle(d)
    bad = ~np.isfinite(ph) | (np.abs(d) < 1e-10)
    if np.any(bad):
        good = np.where(~bad)[0]
        if good.size >= 2:
            ph[bad] = np.interp(np.where(bad)[0], good, ph[good])
        else:
            ph[bad] = 0.0
    return ph


def _char_mats(A, B, tau, z):
    """z: (N,) 复 -> M(λ_k) stacked (N, n, n)"""
    n = A.shape[0]
    I = np.eye(n, dtype=complex)
    E = np.exp(-np.asarray(z, dtype=complex) * tau)
    return (A[None, :, :] + E[:, None, None] * B[None, :, :]
            - np.asarray(z, dtype=complex)[:, None, None] * I[None, :, :])


def _rho(A, B):
    """围线半径用的范数: ‖A‖∞ + ‖B‖∞, 其中 ‖·‖∞ 是 **induced 无穷范数(最大行和)**。

    文件头与 unstable_count 的完备性论证都依赖这个 bound:
    Re λ ≥ 0 时 |λ| ≤ ‖A‖∞ + ‖B‖∞, 故全部失稳根必在围线内。
    注意**不是**逐元素最大 ‖·‖_max —— 逐元素最大 ≤ 最大行和, 用它做半径
    会让围线偏小, dim≥2 时失稳根可能漏在围线外 ⇒ unstable_count 少算 ⇒
    把『不稳定』误判成『稳定』。
    """
    return float(max(np.abs(A).sum(axis=1).max(),
                      np.abs(B).sum(axis=1).max()))


def unstable_count(A, B, tau):
    """右半平面内特征根个数(闭合围线辐角原理, 精确)

    围线: 右半圆 {Re λ > 0, |λ| < R}, R = ρ+1, ρ = max(‖A‖∞, ‖B‖∞)。
    由 |λ| ≤ ‖A‖∞ + ‖B‖∞(Re λ ≥ 0) 知全部失稳根都在围线内, 故计数完备。
    返回 (count, critical): critical=True 表示虚轴上疑似有根(|det| 极小),
    即系统处在稳定性边界上。
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    n = A.shape[0]
    rho = _rho(A, B)
    R = rho + 1.0
    n_ax = int(max(300, 8 * rho * tau))
    n_ar = int(max(120, 3 * rho * tau))
    # 逆时针闭合围线: 圆弧 θ:-π/2 -> π/2, 再虚轴 y:+R -> -R
    th = np.linspace(-0.5 * np.pi, 0.5 * np.pi, n_ar)
    arc = R * np.exp(1j * th)
    ax = 1j * np.linspace(R, -R, n_ax)
    z = np.concatenate([arc, ax])
    ph = _phase_batch(_char_mats(A, B, tau, z))
    ph = np.unwrap(ph)
    total = float(ph[-1] - ph[0])
    cnt = int(round(total / (2.0 * np.pi)))
    # 虚轴上 |det M(iω)| 的精化最小值(判临界: 轴上有根即处于稳定性边界)
    _w_best, d_min = axis_min_det(A, B, tau, omega_max=R)
    crit = bool(d_min < 1e-5)
    return max(cnt, 0), crit


# ----------------------------------------------------------------------
# 特征方程: 矩形框内定位根(辐角原理隔离 + 牛顿精化)
# ----------------------------------------------------------------------
def _box_default(A, B):
    rho = _rho(A, B)
    r = rho + 1.0
    return (-(r + 1.0), 1.0, -r, r)


def _winding(A, B, tau, box, n_side=240):
    """矩形框上的相角增量(圈数) —— 框内根数(辐角原理)"""
    re_lo, re_hi, im_lo, im_hi = box
    e0 = re_lo + 1j * np.linspace(im_lo, im_hi, n_side)
    e1 = np.linspace(re_lo, re_hi, n_side) + 1j * im_hi
    e2 = re_hi + 1j * np.linspace(im_hi, im_lo, n_side)
    e3 = np.linspace(re_hi, re_lo, n_side) + 1j * im_lo
    z = np.concatenate([e0, e1, e2, e3])
    ph = np.unwrap(_phase_batch(_char_mats(A, B, tau, z)))
    return float(ph[-1] - ph[0]) / (2.0 * np.pi)


def _newton_char(A, B, tau, lam0, maxit=80):
    """牛顿精化特征根; 用到 g'/g = tr(M^{-1}M'), 不显式算 det"""
    n = A.shape[0]
    I = np.eye(n, dtype=complex)
    lam = complex(lam0)
    for _ in range(maxit):
        E = np.exp(-lam * tau)
        M = A + B * E - lam * I
        Mp = -tau * B * E - I
        try:
            X = np.linalg.solve(M, Mp)
        except np.linalg.LinAlgError:
            return None
        r = complex(np.trace(X))
        if r == 0:
            return None
        lam_new = lam - 1.0 / r
        if not (np.isfinite(lam_new.real) and np.isfinite(lam_new.imag)):
            return None
        done = abs(lam_new - lam) <= 1e-13 * (1.0 + abs(lam_new))
        lam = lam_new
        if done:
            break
    # 残差核对: |det M| 相对矩阵量级
    try:
        d = abs(np.linalg.det(_char_det(A, B, tau, lam)))
    except np.linalg.LinAlgError:
        return None
    scale = max(1.0, float(np.abs(A).max() + np.abs(B).max())) ** n
    return lam if d <= 1e-7 * scale else None


def _char_det(A, B, tau, lam):
    n = A.shape[0]
    return A + B * np.exp(-lam * tau) - lam * np.eye(n, dtype=complex)


def _isolate(A, B, tau, box, depth=0, max_depth=14, min_diag=1e-6):
    """递归四分含根子框; 返回中心点列表"""
    w = _winding(A, B, tau, box)
    if abs(w) < 0.5:
        return []
    re_lo, re_hi, im_lo, im_hi = box
    diag = max(re_hi - re_lo, im_hi - im_lo)
    if diag <= min_diag or depth >= max_depth:
        return [0.5 * (re_lo + re_hi) + 1j * 0.5 * (im_lo + im_hi)]
    rc, ic = 0.5 * (re_lo + re_hi), 0.5 * (im_lo + im_hi)
    out = []
    for rlo, rhi in ((re_lo, rc), (rc, re_hi)):
        for ilo, ihi in ((im_lo, ic), (ic, im_hi)):
            out += _isolate(A, B, tau, (rlo, rhi, ilo, ihi),
                            depth + 1, max_depth, min_diag)
    return out


def char_roots(A, B, tau, box=None, max_roots=64):
    """特征方程 det(A + B e^{-λτ} - λI) = 0 在稳定相关框内的根(Re 降序)

    框缺省 [-(ρ+2), 1] × [-(ρ+1), ρ+1], ρ = max(‖A‖∞, ‖B‖∞); 由
    |λ| ≤ ‖A‖∞ + ‖B‖∞ 知该框必含全部失稳根。隔离精度 min_diag=1e-6,
    相距更近的根会被并成一个(牛顿从框中心出发, 对该类整函数收敛域很大)。
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if box is None:
        box = _box_default(A, B)
    roots = []
    for c in _isolate(A, B, tau, box):
        r = _newton_char(A, B, tau, c)
        if r is None:
            continue
        if all(abs(r - q) > 1e-7 * (1.0 + abs(q)) for q in roots):
            roots.append(r)
        if len(roots) >= max_roots:
            break
    roots.sort(key=lambda z: -z.real)
    return np.asarray(roots, dtype=complex)


def axis_min_det(A, B, tau, omega_max=None, n=400, refine=True):
    """虚轴上 |det M(iω)| 的最小点 —— 给时滞 Hopf 的 ω 初值

    返回 (omega_best, 归一化最小值)。Hopf 点上特征根恰在虚轴上, 故
    |det M(iω)| 在该处取局部极小; 这一扫描同时提供了牛顿的优良初值。
    粗扫之后对最小点做有界 Brent 精化(光滑标量函数), 使临界判定可用。
    """
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if omega_max is None:
        omega_max = _rho(A, B) + 1.0
    om = np.linspace(0.0, float(omega_max), int(n))
    scale = max(1.0, float(np.abs(A).max() + np.abs(B).max())
                + float(omega_max)) ** A.shape[0]
    d = np.abs(np.linalg.det(_char_mats(A, B, tau, 1j * om))) / scale
    k = int(np.argmin(d))
    if refine and 0 < k < n - 1:
        from scipy.optimize import minimize_scalar

        def phi(w):
            return float(np.abs(np.linalg.det(
                _char_mats(A, B, tau, 1j * np.array([w])))[0]) / scale) ** 2

        lo, hi = om[max(0, k - 2)], om[min(n - 1, k + 2)]
        try:
            r = minimize_scalar(phi, bounds=(lo, hi), method="bounded",
                                options={"xatol": 1e-13})
            if r.success and r.fun <= d[k] ** 2:
                return float(r.x), float(np.sqrt(max(r.fun, 0.0)))
        except Exception:
            pass
    return float(om[k]), float(d[k])


# ----------------------------------------------------------------------
# 方法步积分
# ----------------------------------------------------------------------
def _hermite(th, x0, f0, x1, f1, h):
    """三次 Hermite 插值(用网格点上的 x 与 f), 误差 O(h⁴)"""
    t2 = th * th
    t3 = t2 * th
    h00 = 2 * t3 - 3 * t2 + 1
    h10 = t3 - 2 * t2 + th
    h01 = -2 * t3 + 3 * t2
    h11 = t3 - t2
    return h00 * x0 + h10 * h * f0 + h01 * x1 + h11 * h * f1


def integrate_dde(f, tau, t0, t1, x0, hist=None, h=0.01):
    """方法步积分 DDE ẋ = f(t, x, x(t-τ))

    Parameters
    ----------
    f : callable(t, x, xd) -> (dim,)
    tau : float   时滞量(>0)
    t0, t1 : float  积分区间(t1 > t0)
    x0 : (dim,)   t0 时刻状态
    hist : callable(t)->(dim,) 或 (dim,) 常数; t ≤ t0 的历史
    h : float    目标步长; 实际步长会缩到 min(h, τ), 保证时滞采样时刻
                 落在已算区间内

    Returns
    -------
    (ts, X): ts 形如 (J+1,), X 形如 (J+1, dim)
    """
    tau = float(tau)
    if tau <= 0:
        raise ValueError("tau 必须为正")
    t0, t1 = float(t0), float(t1)
    if not t1 > t0:
        raise ValueError("需要 t1 > t0")
    x0 = np.asarray(x0, dtype=float)
    dim = x0.size
    if hist is None:
        hist = x0.copy()
    hist_fn = hist if callable(hist) else (lambda t: np.asarray(hist,
                                                                float))

    h = min(float(h), tau)
    J = max(int(np.ceil((t1 - t0) / h)), 1)
    h = (t1 - t0) / J
    ts = t0 + h * np.arange(J + 1)
    X = np.empty((J + 1, dim))
    F = np.empty((J + 1, dim))
    X[0] = x0

    def delayed(t):
        if t <= t0 + 1e-12 * max(1.0, abs(t0)):
            return np.asarray(hist_fn(t), dtype=float)
        s = (t - t0) / h
        k = int(np.floor(s))
        if k >= J:
            k, s = J - 1, float(J)
        elif k < 0:
            k = 0
        return _hermite(s - k, X[k], F[k], X[k + 1], F[k + 1], h)

    for j in range(J + 1):
        t = ts[j]
        F[j] = np.asarray(f(t, X[j], delayed(t - tau)), dtype=float)
        if j == J:
            break
        k1 = F[j]
        k2 = np.asarray(f(t + 0.5 * h, X[j] + 0.5 * h * k1,
                          delayed(t + 0.5 * h - tau)), dtype=float)
        k3 = np.asarray(f(t + 0.5 * h, X[j] + 0.5 * h * k2,
                          delayed(t + 0.5 * h - tau)), dtype=float)
        k4 = np.asarray(f(t + h, X[j] + h * k3,
                          delayed(t + h - tau)), dtype=float)
        X[j + 1] = X[j] + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return ts, X


# ----------------------------------------------------------------------
# 时滞 Hopf: 在 (μ, ω) 上牛顿求解 det(A(μ)+B(μ)e^{-iωτ}-iωI) = 0
# ----------------------------------------------------------------------
def hopf_newton(A_of, B_of, tau, mu0, w0, tol=1e-12, maxit=80):
    """求时滞 Hopf 点 (μ, ω)

    A_of(mu), B_of(mu) -> (dim, dim) 沿平衡点分支取值。
    ∂A/∂μ, ∂B/∂μ 用中心差分(步长 1e-6(1+|μ|)); 特征方程本身对 (μ, ω)
    的导数解析给出。
    返回 dict(mu, omega, H, ok) 或 None(不收敛)。
    """
    mu, w = float(mu0), float(w0)
    for _ in range(maxit):
        A = np.asarray(A_of(mu), dtype=float)
        B = np.asarray(B_of(mu), dtype=float)
        dm = 1e-6 * (1.0 + abs(mu))
        Am = (np.asarray(A_of(mu + dm), float) -
              np.asarray(A_of(mu - dm), float)) / (2 * dm)
        Bm = (np.asarray(B_of(mu + dm), float) -
              np.asarray(B_of(mu - dm), float)) / (2 * dm)
        n = A.shape[0]
        I = np.eye(n, dtype=complex)
        E = np.exp(-1j * w * tau)
        M = A.astype(complex) + B.astype(complex) * E - 1j * w * I
        try:
            H = complex(np.linalg.det(M))
            X1 = np.linalg.solve(M, Am.astype(complex) +
                                 Bm.astype(complex) * E)
            X2 = np.linalg.solve(M, -1j * tau * B.astype(complex) * E
                                 - 1j * I)
        except np.linalg.LinAlgError:
            return None
        # g'/g = tr(M^{-1} M');  真正的导数是 g' = g * tr(M^{-1} M')
        dHdmu = H * complex(np.trace(X1))
        dHdw = H * complex(np.trace(X2))
        Jr = np.array([[dHdmu.real, dHdw.real],
                       [dHdmu.imag, dHdw.imag]])
        detJ = Jr[0, 0] * Jr[1, 1] - Jr[0, 1] * Jr[1, 0]
        if abs(detJ) < 1e-300:
            return None
        dz = np.linalg.solve(Jr, np.array([-H.real, -H.imag]))
        mu_new, w_new = mu + dz[0], w + dz[1]
        if not (np.isfinite(mu_new) and np.isfinite(w_new)):
            return None
        done = (abs(dz[0]) <= tol * (1.0 + abs(mu)) and
                abs(dz[1]) <= tol * (1.0 + abs(w)))
        mu, w = mu_new, w_new
        if done:
            break
    # 收敛核对
    A = np.asarray(A_of(mu), dtype=float)
    B = np.asarray(B_of(mu), dtype=float)
    I = np.eye(A.shape[0], dtype=complex)
    M = (A.astype(complex) + B.astype(complex) * np.exp(-1j * w * tau)
         - 1j * w * I)
    try:
        H = abs(np.linalg.det(M))
    except np.linalg.LinAlgError:
        return None
    scale = max(1.0, float(np.abs(M).max())) ** A.shape[0]
    return {"mu": float(mu), "omega": float(w), "H": float(H),
            "ok": bool(H <= 1e-8 * scale)}


# ----------------------------------------------------------------------
# 平衡点分支延拓(复用 A1 伪弧长延拓器) + 时滞 Hopf 后处理
# ----------------------------------------------------------------------
def continue_dde(sys, pname, mu_start, mu_end, guess, ds0=0.05, ds_max=0.5,
                 max_points=400, should_stop=None):
    """沿 DDE 平衡点分支延拓, 并定位时滞 Hopf

    Returns
    -------
    dict: 在 fdecont.continue_branch 的键之外另加
        "tau"             时滞量
        "dhopfs"          时滞 Hopf 列表 [{mu, omega, direction, note}]
        "stability"       每点 {mu, x, n_unstable, stable, critical}
        "dropped_ode_hopf" 被剔除的 fdecont ODE-Hopf 个数(对 DDE 不成立)
    """
    from . import fdecont

    if pname not in sys.eq_system.params:
        raise EquationParseError(
            f"参数 '{pname}' 不在系统参数表 "
            f"{sys.eq_system.param_names} 中")
    res = fdecont.continue_branch(sys.eq_system, pname, mu_start, mu_end,
                                  guess, ds0=ds0, ds_max=ds_max,
                                  max_points=max_points,
                                  should_stop=should_stop)
    pts = res["points"]
    tau = sys.tau

    # ---- 每点: 右半平面特征根个数(精确, 快) ----
    stab = []
    for pt in pts:
        A, B = sys.jac_AB(pt["x"], sys.P_with(pname, pt["mu"]))
        cnt, crit = unstable_count(A, B, tau)
        stab.append({"mu": float(pt["mu"]), "x": pt["x"],
                     "n_unstable": int(cnt), "stable": cnt == 0,
                     "critical": bool(crit)})

    # ---- 失稳根数变化 -> 括号 -> (μ, ω) 牛顿 ----
    from .normalform import find_equilibrium_at as _feq_at

    def x_of(mu, guess):
        """括号内任意 μ 处的平衡点: 牛顿精解(失败退线性插值)

        线性插值在折点附近/大步长时误差 O(Δμ²), 会污染 Hopf 定位精度;
        平衡点方程 f(x,x,μ)=0 与 τ 无关, 直接牛顿即可。
        """
        try:
            xs, ok = _feq_at(sys.eq_system, pname, mu, guess)
            if ok:
                return np.asarray(xs, dtype=float)
        except Exception:
            pass
        return None

    dhopfs = []
    for i in range(len(stab) - 1):
        a, b = stab[i], stab[i + 1]
        if a["n_unstable"] == b["n_unstable"]:
            continue
        span = max(1e-300, b["mu"] - a["mu"])

        def x_lin(mu, a=a, b=b, span=span):
            f = (mu - a["mu"]) / span
            return a["x"] + f * (b["x"] - a["x"])

        def x_at(mu, a=a, b=b):
            xs = x_of(mu, b["x"])
            return x_lin(mu) if xs is None else xs

        def A_of(mu):
            return sys.jac_AB(x_at(mu), sys.P_with(pname, mu))[0]

        def B_of(mu):
            return sys.jac_AB(x_at(mu), sys.P_with(pname, mu))[1]

        mu0 = 0.5 * (a["mu"] + b["mu"])
        # ω 初值: 括号中点处虚轴上 |det M(iω)| 的最小点
        A0, B0 = sys.jac_AB(x_at(mu0), sys.P_with(pname, mu0))
        w0, _d = axis_min_det(A0, B0, tau)
        sol = hopf_newton(A_of, B_of, tau, mu0, w0)
        if sol is None or not sol["ok"]:
            continue
        # ω≈0 的"穿越"是稳态分岔(折点/分支点), 已由 fdecont 覆盖, 不算 Hopf
        if sol["omega"] <= 1e-7 * (1.0 + _rho(
                *sys.jac_AB(x_at(sol["mu"]), sys.P_with(pname, sol["mu"])))):
            continue
        # 穿越方向: 失稳根数对 μ 的差商
        d = 1e-4 * (1.0 + abs(sol["mu"]))
        c_lo, _ = unstable_count(
            *sys.jac_AB(x_at(sol["mu"] - d),
                        sys.P_with(pname, sol["mu"] - d)), tau)
        c_hi, _ = unstable_count(
            *sys.jac_AB(x_at(sol["mu"] + d),
                        sys.P_with(pname, sol["mu"] + d)), tau)
        direction = int(np.sign(c_hi - c_lo))
        dhopfs.append({"mu": sol["mu"], "omega": sol["omega"],
                       "direction": direction,
                       "note": ("μ 增大失稳" if direction > 0 else
                                "μ 增大稳定" if direction < 0 else
                                "方向未定")})
    res["tau"] = tau
    res["dhopfs"] = dhopfs
    res["stability"] = stab
    # fdecont 的 ODE-Hopf 对 DDE 不成立(稳定性由特征方程决定), 剔除
    res["dropped_ode_hopf"] = len(res.get("hopfs", []))
    res["hopfs"] = []
    return res


# ----------------------------------------------------------------------
# 报告与图件
# ----------------------------------------------------------------------
def report(res, sys=None):
    """continue_dde 结果的文本报告"""
    L = []
    tau = res.get("tau")
    L.append("=" * 66)
    L.append("DDE 平衡点分支延拓" + (f" (τ = {tau:g})" if tau else ""))
    L.append("=" * 66)
    pts = res["points"]
    if not pts:
        L.append("(无驻点)")
        return "\n".join(L)
    mus = [p["mu"] for p in pts]
    L.append(f"驻点 {len(pts)} 个, μ ∈ [{min(mus):.6g}, {max(mus):.6g}], "
             f"停止原因: {res.get('stop_reason', '?')}")
    L.append("")
    L.append("-- 折点 / 分支点(平衡点条件与 τ 无关, 严格成立) --")
    folds = res.get("folds", [])
    brs = res.get("branches", [])
    if not folds and not brs:
        L.append("  未检测到")
    for f in folds:
        L.append(f"  折点   μ = {f['mu']:.10g}   x* = "
                 + np.array2string(np.asarray(f["x"], float),
                                   precision=6, suppress_small=True))
    for b in brs:
        L.append(f"  分支点 μ = {b['mu']:.10g}")
    L.append("")
    L.append("-- 时滞 Hopf(特征方程根对穿越虚轴) --")
    if res.get("dropped_ode_hopf"):
        L.append(f"  (已剔除 {res['dropped_ode_hopf']} 个 fdecont ODE-Hopf"
                 f" 条目: DDE 稳定性由特征方程决定, ODE Jacobian 复特征对"
                 f" 实部穿越不构成判据)")
    if not res.get("dhopfs"):
        L.append("  未检测到")
    for h in res.get("dhopfs", []):
        L.append(f"  μ = {h['mu']:.10g},  ω = {h['omega']:.10g}"
                 f"  (τ={tau:g}, {h['note']})")
    L.append("")
    L.append("-- 沿分支稳定性(右半平面特征根个数) --")
    stab = res.get("stability", [])
    step = max(1, len(stab) // 12)
    show = list(range(0, len(stab), step))
    if show and show[-1] != len(stab) - 1:
        show.append(len(stab) - 1)
    for i in show:
        s = stab[i]
        L.append(f"  μ = {s['mu']:+11.6g}   失稳根数 = {s['n_unstable']}"
                 f"   {'稳定' if s['stable'] else '失稳'}"
                 f"{'  (临界)' if s['critical'] else ''}")
    return "\n".join(L)


def stability_report(sys, x, P=None, max_show=12):
    """单点特征根表 + 稳定判据"""
    cnt, crit = sys.stability(x, P)
    L = [f"特征方程(τ = {sys.tau:g}):"]
    L.append(f"  右半平面根数 = {cnt}  ->  "
             + ("渐近稳定" if cnt == 0 else "不稳定")
             + ("  (虚轴上疑似有根, 处于稳定性边界)" if crit else ""))
    if cnt > 0:
        roots = sys.roots_at(x, P)
        for r in roots[:max_show]:
            L.append(f"    λ = {r.real:+.10g} {r.imag:+.10g}i")
        if len(roots) > max_show:
            L.append(f"    …(其余 {len(roots)-max_show} 个按 Re 降序更靠左)")
    L.append("(判据: 全部根 Re λ < 0; 围线半径由 |λ| ≤ ‖A‖∞+‖B‖∞ 保证含"
             "全部失稳根, 计数精确)")
    return "\n".join(L)


def dde_figures(ts, X, var_names):
    """时滞积分的时间序列图(沿用全局绘图样式, 500×400)"""
    from . import plotting as _pl
    results = [(np.asarray(ts), np.asarray(X).T, "x(t)")]
    return _pl.plot_time_series(results, list(var_names))
