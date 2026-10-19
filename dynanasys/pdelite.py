# -*- coding: utf-8 -*-
"""B6 · PDE-lite(线法): 1D PDE 空间离散 -> 大型 ODE, 复用现有内核

思路(线法, method of lines)
---------------------------
把 1D PDE

        u_t = F(u, u_x, u_xx, x; μ),     x ∈ [a, b]

在空间上用有限差分(2 阶或 4 阶中心)离散, 边界条件(Dirichlet / Neumann /
周期)折进差分格式, 得到**大型常微分方程组**

        ẇ = G(w, μ),     w ∈ R^{K·n_var}

之后**完全复用**既有整数阶内核:
    * 时间积分   -> engine.simulate / rk4_step(批量 lambdify 路径)
    * 平衡点     -> normalform.find_equilibrium(阻尼牛顿)
    * 特征值/稳定性 -> Jacobian 的 numpy 特征值
    * 分岔延拓   -> fdecont.continue_branch(A1 伪弧长延拓器)

即"不重写 PDE 求解器": 本模块只负责把 PDE 变成一个满足
parser.ODESystem 接口的数值对象(.f/.jacobian/.exprs/.params/...),
其余分析全部走老路。

输入规格(每行一类, # 起头为注释)
--------------------------------
    domain: 0, 1                空间区间 [a, b]
    N: 40                       空间区间数(节点 N+1 个)
    bc: dirichlet               边界类型: dirichlet | neumann | periodic
    order: 2                    空间差分阶: 2 或 4(neumann 仅支持 2)
    param: D = 0.1, r = 1.5     参数赋值(可多行)
    init: u = 0.5*sin(pi*x)     初始剖面(可多行, 每变量一条)
    bc_left: u = 0              左端 Dirichlet 值 / Neumann 通量
    bc_right: u = 0             右端(缺省与 bc_left 相同)
    bc: u = 0                   两端同值的简写
    eq: u_t = D*u_xx + r*u*(1-u)   方程(可多行, 每变量一条)

方程右端可用的记号: 变量名 u(当前节点值)、u_x、u_xx(空间一/二阶导数)、
x(节点坐标)、参数名、以及 parser 白名单里的数学函数。

离散细节
--------
* Dirichlet: 未知量为内部节点 i = 1..N-1, 边界值代入格式(折点处用 2 阶)。
* Neumann: 未知量为全部节点, 用鬼点 u_{-1} = u_1 - 2h·g_L,
  u_{N+1} = u_{N-1} + 2h·g_R(2 阶), 因此边界上的 u_x 恰等于通量 g。
* 周期: 未知量为全部 N 个节点, 格式环绕(u_{-1}=u_{N-1}, u_N=u_0)。
* order=4 时内部用 4 阶中心格式, 边界附近(点数不够)自动退回 2 阶。

已知边界
--------
* 只做 1D; 谱方法(FFT/Chebyshev)未实现, 有限差分已覆盖路线图所述的
  "降级为大型 ODE, 复用积分/分岔/LE 内核"这一核心目标。
* Jacobian 在未知量 ≤ 160 时用符号微分(精确), 更大时自动改数值差分
  (向量化, 每次 K+1 次右端调用)。
* 平衡点求解用 damped Newton(单起点); 多平衡点请换初值多跑几次。
"""
from __future__ import annotations

import re

import numpy as np
import sympy as sp

from . import parser as _parser
from .parser import EquationParseError

__all__ = ["MOLSystem", "parse_pde_text", "equilibrium_newton",
           "continue_branch", "report", "figures"]

# ----------------------------------------------------------------------
# 文本规格解析
# ----------------------------------------------------------------------
_EQ_RE = re.compile(r"^\s*(?:d\s*([A-Za-z_]\w*)\s*/\s*dt|([A-Za-z_]\w*)\s*_t)\s*=\s*(.+)$")
_KEY_RE = re.compile(r"^\s*([A-Za-z_]\w*)\s*:\s*(.+)$")
_PARAM_SPLIT = re.compile(r"[,;]")


def _strip_comment(line):
    i = line.find("#")
    return line if i < 0 else line[:i]


def parse_pde_text(text):
    """PDE 文本规格 -> dict"""
    spec = {"domain": (0.0, 1.0), "N": 40, "bc": "dirichlet",
            "order": 2, "params": {}, "init": {}, "eqs": [],
            "bc_left": {}, "bc_right": {}}
    for raw in str(text).splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        m = _EQ_RE.match(line)
        if m:
            var = m.group(1) or m.group(2)
            spec["eqs"].append((var, m.group(3).strip()))
            continue
        m = _KEY_RE.match(line)
        if not m:
            raise EquationParseError(f"无法解析的行: {line!r}")
        key, val = m.group(1), m.group(2).strip()
        if key == "domain":
            parts = [p for p in re.split(r"[,;\s]+", val) if p]
            if len(parts) != 2:
                raise EquationParseError(
                    f"domain 需要两个数(a, b): {line!r}")
            spec["domain"] = (float(parts[0]), float(parts[1]))
        elif key == "N":
            spec["N"] = int(float(val))
        elif key == "order":
            spec["order"] = int(float(val))
        elif key == "bc":
            kind = val.strip().lower()
            if kind not in ("dirichlet", "neumann", "periodic"):
                raise EquationParseError(
                    "bc 只支持 dirichlet / neumann / periodic")
            spec["bc"] = kind
        elif key == "eq":
            m2 = _EQ_RE.match(val)
            if not m2:
                raise EquationParseError(
                    f"eq 行格式错(应为 u_t = ... 或 du/dt = ...): {line!r}")
            spec["eqs"].append((m2.group(1) or m2.group(2),
                                m2.group(3).strip()))
        elif key == "param":
            for item in _PARAM_SPLIT.split(val):
                item = item.strip()
                if not item:
                    continue
                if "=" not in item:
                    raise EquationParseError(f"参数赋值格式错: {item!r}")
                k, v = item.split("=", 1)
                spec["params"][k.strip()] = float(v.strip())
        elif key == "init":
            if "=" not in val:
                raise EquationParseError(f"init 格式错: {line!r}")
            k, v = val.split("=", 1)
            spec["init"][k.strip()] = v.strip()
        elif key in ("bc_left", "bc_right", "bcval"):
            if "=" not in val:
                raise EquationParseError(f"{key} 格式错: {line!r}")
            k, v = val.split("=", 1)
            spec[key if key != "bcval" else "bc_left"][k.strip()] = v.strip()
            if key == "bcval":
                spec["bc_right"][k.strip()] = v.strip()
        else:
            raise EquationParseError(f"未知的规格键: {key!r}")
    if not spec["eqs"]:
        raise EquationParseError("没有检测到任何方程(eq: 行)")
    if spec["N"] < 3:
        raise EquationParseError("N(区间数)至少为 3")
    if spec["bc"] != "neumann" and spec["order"] not in (2, 4):
        raise EquationParseError("order 只支持 2 或 4")
    if spec["bc"] == "neumann" and spec["order"] != 2:
        spec["order"] = 2          # Neumann 只实现 2 阶鬼点格式
    a, b = spec["domain"]
    if not b > a:
        raise EquationParseError("domain 需要 b > a")
    return spec


# ----------------------------------------------------------------------
# 有限差分格式
# ----------------------------------------------------------------------
# 内部节点的中心差分权(相对下标 -> 系数)
_FD = {
    (1, 2): {-1: -1.0 / 2, 1: 1.0 / 2},
    (1, 4): {-2: 1.0 / 12, -1: -8.0 / 12, 1: 8.0 / 12, 2: -1.0 / 12},
    (2, 2): {-1: 1.0, 0: -2.0, 1: 1.0},
    (2, 4): {-2: -1.0 / 12, -1: 16.0 / 12, 0: -30.0 / 12,
             1: 16.0 / 12, 2: -1.0 / 12},
}


class _Stencil:
    """单个变量在单个节点上的导数格式

    terms: [(unknown_index, coefficient)], const: 边界值/通量贡献(符号式)
    """

    __slots__ = ("terms", "const")

    def __init__(self, terms, const):
        self.terms = terms
        self.const = const


class MOLSystem:
    """线法降维后的"大型 ODE"封装(满足 parser.ODESystem 接口)

    状态布局: 变量主序, w = [u 的 K 个未知量, v 的 K 个未知量, ...]
    """

    # 明确关掉 Numba 整循环核: 大型系统的符号源码编译不现实,
    # 引擎会自动回退到向量化 lambdify 的 RK4(见 engine._get_fast)
    _accel_fast = None

    def __init__(self, text=None, spec=None):
        spec = parse_pde_text(text) if text is not None else dict(spec or {})
        self.spec = spec
        self.bc = spec["bc"]
        self.order = int(spec["order"])
        a, b = spec["domain"]
        self.a, self.b = float(a), float(b)
        self.M = int(spec["N"])                 # 区间数
        self.h = (self.b - self.a) / self.M
        self.grid = self.a + self.h * np.arange(self.M + 1)

        # ---- 变量表 ----
        self.variables_pde = []
        for v, _rhs in spec["eqs"]:
            if v not in self.variables_pde:
                self.variables_pde.append(v)
        self.n_vars = len(self.variables_pde)

        # ---- 未知量编号 ----
        #   dirichlet: 内部节点 1..M-1           -> M-1 个
        #   neumann  : 全部节点 0..M             -> M+1 个
        #   periodic : 节点 0..M-1(M 与 0 同一)  -> M   个
        if self.bc == "dirichlet":
            self.K = self.M - 1                  # 内部节点
        elif self.bc == "neumann":
            self.K = self.M + 1                  # 全部节点
        else:
            self.K = self.M                      # 周期(不含重复点)

        # ---- 符号: 节点值 v_j ----
        self.time_symbol = sp.Symbol(_parser.TIME_SYMBOL, real=True)
        self.node_syms = {v: [sp.Symbol(f"{v}_{j}", real=True)
                              for j in range(self.K)]
                          for v in self.variables_pde}
        self.var_syms = [s for v in self.variables_pde
                         for s in self.node_syms[v]]
        self.variables = [f"{v}_{j}" for v in self.variables_pde
                          for j in range(self.K)]
        self.dim = self.K * self.n_vars

        # ---- 右端表达式解析 ----
        rhs_list = [rhs for _v, rhs in spec["eqs"]]
        deriv_names = []
        for v in self.variables_pde:
            deriv_names += [f"{v}_x", f"{v}_xx"]
        scan_names = list(self.variables_pde) + deriv_names + ["x"]
        user_syms, kw_hits = _parser.scan_user_symbols(rhs_list, scan_names)
        if kw_hits:
            raise EquationParseError(
                "参数名不能是 Python 保留字: " + ", ".join(sorted(kw_hits)))
        local = dict(_parser._ALLOWED_FUNCS)
        local.update(_parser._ALLOWED_CONSTS)
        local["x"] = sp.Symbol("x", real=True)
        for v in self.variables_pde:
            local[v] = sp.Symbol(f"__{v}", real=True)
            local[f"{v}_x"] = sp.Symbol(f"__{v}_x", real=True)
            local[f"{v}_xx"] = sp.Symbol(f"__{v}_xx", real=True)
        local.update(user_syms)

        parsed = []
        for i, rhs in enumerate(rhs_list):
            try:
                parsed.append(sp.sympify(rhs, locals=local))
            except Exception as exc:
                raise EquationParseError(
                    f"方程 {i+1} 无法解析: {rhs!r} ({exc})") from exc

        # ---- 参数表 ----
        free = set()
        for e in parsed:
            free |= {str(s) for s in e.free_symbols}
        node_names = set(self.variables)
        par_names = sorted(free - node_names - {"x"} -
                           {f"__{v}" for v in self.variables_pde} -
                           {f"__{v}_x" for v in self.variables_pde} -
                           {f"__{v}_xx" for v in self.variables_pde})
        self.param_names = par_names
        missing = [p for p in par_names if p not in spec["params"]]
        if missing:
            raise EquationParseError(
                "以下参数未给取值: " + ", ".join(missing) +
                f"  (请在规格里补一行, 例如 {missing[0]}=1.0)")
        self.params = {p: float(spec["params"][p]) for p in par_names}

        # ---- 边界值 / 通量(符号式, 可含参数) ----
        self._bc_val = {}
        for v in self.variables_pde:
            for side, key in (("L", "bc_left"), ("R", "bc_right")):
                txt = spec[key].get(v)
                if txt is None and side == "R":
                    txt = spec["bc_left"].get(v, "0")
                if txt is None:
                    txt = "0"
                try:
                    self._bc_val[(v, side)] = sp.sympify(
                        txt, locals={**local, "x": sp.Float(
                            self.a if side == "L" else self.b)})
                except Exception as exc:
                    raise EquationParseError(
                        f"边界值无法解析: {v}({side}) = {txt!r} "
                        f"({exc})") from exc

        # ---- 逐节点组装: 每个方程在**同一节点**上取所有变量的值/导数 ----
        self.exprs = []
        parsed_vars = [v for v, _ in spec["eqs"]]
        for v, expr in zip(parsed_vars, parsed):
            for j in range(self.K):
                gi = self._global_node(j)
                subs = {sp.Symbol("x", real=True): sp.Float(self.grid[gi])}
                for w in self.variables_pde:
                    subs[sp.Symbol(f"__{w}", real=True)] = \
                        self.node_syms[w][j]
                    subs[sp.Symbol(f"__{w}_x", real=True)] = \
                        self._deriv_expr(w, gi, 1)
                    subs[sp.Symbol(f"__{w}_xx", real=True)] = \
                        self._deriv_expr(w, gi, 2)
                self.exprs.append(expr.subs(subs))

        # ---- 数值化 ----
        args = ([self.time_symbol] + list(self.var_syms) +
                [sp.Symbol(p, real=True) for p in self.param_names])
        try:
            self._F = sp.lambdify(args, self.exprs, modules="numpy")
        except Exception as exc:
            raise EquationParseError(f"生成数值右端失败: {exc}") from exc
        self._J = None
        if self.dim <= 160:
            try:
                jac = sp.Matrix(self.dim, self.dim,
                                lambda i, j: sp.diff(self.exprs[i],
                                                     self.var_syms[j]))
                self._J = sp.lambdify(args, jac.tolist(), modules="numpy")
            except Exception:
                self._J = None

    # ------------------------------------------------------------------
    def _node_offset(self, v):
        return self.variables_pde.index(v) * self.K

    def _global_node(self, j):
        """未知量 j -> 全局节点号"""
        return j + 1 if self.bc == "dirichlet" else j

    def _deriv_expr(self, v, gi, order):
        """变量 v 在全局节点 gi 处的 order 阶导数(符号表达式)"""
        syms = self.node_syms[v]
        h = self.h
        if self.bc == "periodic":
            terms, const = [], 0.0
            for off, c in _FD[(order, self.order)].items():
                idx = (gi + off) % self.M
                terms.append((idx, c / h ** order))
            return sum(c * syms[i] for i, c in terms) + const
        if self.bc == "neumann":
            gL = self._bc_val[(v, "L")]
            gR = self._bc_val[(v, "R")]
            terms, const = [], 0.0
            for off, c in _FD[(order, self.order)].items():
                g = gi + off
                cc = c / h ** order
                if g < 0:                      # 鬼点: u_{-1} = u_1 - 2h gL
                    terms.append((1, cc))
                    const = const - 2 * h * cc * gL
                elif g > self.M:               # 鬼点: u_{M+1} = u_{M-1} + 2h gR
                    terms.append((self.M - 1, cc))
                    const = const + 2 * h * cc * gR
                else:
                    terms.append((g, cc))
            return sum(c * syms[i] for i, c in terms) + const
        # ---- Dirichlet: 边界节点值代入 ----
        terms, const = [], 0.0
        # 4 阶格式需要 gi±2 都落在内部未知节点 [1, M-1]
        wide = (self.order == 4 and 3 <= gi <= self.M - 3)
        weights = _FD[(order, 4)] if wide else _FD[(order, 2)]
        for off, c in weights.items():
            g = gi + off
            cc = c / h ** order
            if g <= 0 or g >= self.M:
                val = self._bc_val[(v, "L")] if g <= 0 else \
                    self._bc_val[(v, "R")]
                const = const + cc * val
            else:
                terms.append((g - 1, cc))
        return sum(c * syms[i] for i, c in terms) + const

    # ------------------------------------------------------------------
    def describe(self):
        eqs = " ; ".join(f"{v}_t = {rhs}" for v, rhs in self.spec["eqs"])
        pars = ", ".join(f"{p}={self.params[p]:g}" for p in self.param_names)
        return (f"PDE-lite: {self.n_vars} 变量 × {self.K} 未知点 = "
                f"{self.dim} 维 ODE\n"
                f"  区间 [{self.a:g}, {self.b:g}], h = {self.h:.6g}, "
                f"bc = {self.bc}, 差分阶 = {self.order}\n"
                f"  方程: {eqs}\n  参数: {pars or '(无)'}")

    def P_with(self, pname, pval):
        return [float(pval) if p == pname else self.params[p]
                for p in self.param_names]

    # ------------------------------------------------------------------
    def f(self, t, s, P=None):
        """右端(批量): s 形如 (dim,) 或 (N, dim)"""
        s = np.atleast_2d(np.asarray(s, dtype=float))
        N = s.shape[0]
        if P is None:
            Pv = [self.params[p] for p in self.param_names]
        else:
            Pv = np.atleast_2d(np.asarray(P, dtype=float))
            if Pv.shape[0] == 1 and N > 1:
                Pv = np.broadcast_to(Pv, (N, Pv.shape[1]))
            Pv = [Pv[:, k] for k in range(Pv.shape[1])]
        argv = [float(t)] + [s[:, k] for k in range(self.dim)] + list(Pv)
        raw = self._F(*argv)
        out = np.empty((N, self.dim), dtype=float)
        for i in range(self.dim):
            out[:, i] = np.broadcast_to(np.asarray(raw[i], dtype=float), (N,))
        return out if np.ndim(s) > 1 else out[0]

    def jacobian(self, t, s, P=None):
        """Jacobian, 返回 (N, dim, dim); 大系统自动走数值差分"""
        s = np.atleast_2d(np.asarray(s, dtype=float))
        N = s.shape[0]
        if P is None:
            Pv = [self.params[p] for p in self.param_names]
        else:
            Pv = np.atleast_2d(np.asarray(P, dtype=float))
            if Pv.shape[0] == 1 and N > 1:
                Pv = np.broadcast_to(Pv, (N, Pv.shape[1]))
            Pv = [Pv[:, k] for k in range(Pv.shape[1])]
        if self._J is not None:
            argv = [float(t)] + [s[:, k] for k in range(self.dim)] + list(Pv)
            raw = self._J(*argv)
            Jm = np.empty((N, self.dim, self.dim), dtype=float)
            for i in range(self.dim):
                for j in range(self.dim):
                    Jm[:, i, j] = np.broadcast_to(
                        np.asarray(raw[i][j], dtype=float), (N,))
            return Jm
        # ---- 数值差分(向量化) ----
        base = self.f(t, s, P)
        Jm = np.empty((N, self.dim, self.dim), dtype=float)
        for j in range(self.dim):
            eps = 1e-7 * np.maximum(1.0, np.abs(s[:, j]))
            sp_ = s.copy()
            sp_[:, j] += eps
            Jm[:, :, j] = (self.f(t, sp_, P) - base) / eps[:, None]
        return Jm

    def jac_action(self, t, s, V, P=None):
        Jm = self.jacobian(t, s, P)
        return np.einsum("nij,njk->nik", Jm, V)

    # ------------------------------------------------------------------
    def profile(self, s, var=None):
        """把状态向量还原成全场节点剖面 (n_vars, M+1)(含边界值)"""
        s = np.asarray(s, dtype=float).ravel()
        out = np.zeros((self.n_vars, self.M + 1))
        for iv, v in enumerate(self.variables_pde):
            seg = s[iv * self.K:(iv + 1) * self.K]
            if self.bc == "dirichlet":
                out[iv, 1:self.M] = seg
                out[iv, 0] = float(self._bc_num(v, "L"))
                out[iv, self.M] = float(self._bc_num(v, "R"))
            elif self.bc == "neumann":
                out[iv, :] = seg
            else:
                out[iv, :self.M] = seg
                out[iv, self.M] = seg[0]
        return out

    def _bc_num(self, v, side):
        e = self._bc_val[(v, side)]
        if not e.free_symbols:
            return float(e)
        # 含参数: 代入当前参数值
        subs = {sp.Symbol(p, real=True): self.params[p]
                for p in self.param_names}
        return float(e.subs(subs))

    def initial_state(self):
        """按 init 行生成初始状态向量(缺省 0)"""
        w = np.zeros(self.dim)
        for iv, v in enumerate(self.variables_pde):
            txt = self.spec["init"].get(v, "0")
            try:
                e = sp.sympify(txt, locals={
                    **_parser._ALLOWED_FUNCS, **_parser._ALLOWED_CONSTS,
                    "x": sp.Symbol("x", real=True),
                    **{p: sp.Symbol(p, real=True)
                       for p in self.param_names}})
            except Exception as exc:
                raise EquationParseError(
                    f"init({v}) 无法解析: {txt!r} ({exc})") from exc
            fn = sp.lambdify(sp.Symbol("x", real=True), e, modules="numpy")
            for j in range(self.K):
                w[iv * self.K + j] = float(fn(self.grid[self._global_node(j)]))
        return w


# ----------------------------------------------------------------------
# 分析入口(全部复用既有内核)
# ----------------------------------------------------------------------
def _fj(sys, P=None):
    from . import floquet
    return floquet.system_fjac(sys, P)


def _damped_newton(sys, guess, tol=1e-11, maxit=300):
    """带线搜索的阻尼牛顿: ‖f‖∞ 单调下降, 刚性问题比裸牛顿稳健得多"""
    f, jac = _fj(sys)
    x = np.asarray(guess, dtype=float).copy()
    for _ in range(maxit):
        fx = np.asarray(f(0.0, x), dtype=float)
        nrm = float(np.linalg.norm(fx, np.inf))
        if not np.isfinite(nrm):
            return None
        if nrm < tol:
            return x
        try:
            dx = np.linalg.solve(np.asarray(jac(0.0, x), dtype=float), -fx)
        except np.linalg.LinAlgError:
            # Jacobian 奇异(如纯 Neumann 拉普拉斯的零模): 用最小二乘解,
            # 相容系统仍能沿值域方向下降(零模分量不动, 不影响稳态)
            try:
                dx = np.linalg.lstsq(np.asarray(jac(0.0, x), dtype=float),
                                     -fx, rcond=None)[0]
            except np.linalg.LinAlgError:
                return None
        if not np.all(np.isfinite(dx)):
            return None
        alpha = 1.0
        for _ in range(60):
            xn = x + alpha * dx
            fn = np.asarray(f(0.0, xn), dtype=float)
            if np.all(np.isfinite(fn)) and \
                    float(np.linalg.norm(fn, np.inf)) < nrm:
                x = xn
                break
            alpha *= 0.5
        else:
            return None                      # 无法下降
    return None


def equilibrium_newton(sys, guess=None, tol=1e-11, maxit=300,
                       flow_fallback=True):
    """求平衡点: 阻尼牛顿; 失败时用 PDE 流预热再牛顿(耗散系统很有效)

    guess 缺省用 init 剖面。返回 None 表示未收敛(残差 > tol)。
    """
    if guess is None:
        guess = sys.initial_state()
    x = _damped_newton(sys, guess, tol=tol, maxit=maxit)
    if x is not None:
        return x
    if not flow_fallback:
        return None
    # ---- 兜底: 沿 PDE 流推进到稳态附近, 再牛顿 ----
    # 显式 RK4 的稳定性要求 dt ≲ 2.8/|λ_max|, |λ_max| ≈ 4D/h²
    Dm = max([abs(float(sys.params[p])) for p in sys.param_names] or [1.0])
    dt = 0.35 * sys.h ** 2 / max(Dm, 1e-6)
    try:
        _t, tr = engine.simulate(sys, np.asarray(guess, dtype=float),
                                 t_end=200.0, n_points=40, dt=dt)
        warm = np.asarray(tr)[:, -1]
    except Exception:
        return None
    x = _damped_newton(sys, warm, tol=tol, maxit=maxit)
    if x is None:
        return None
    f, _jac = _fj(sys)
    if float(np.max(np.abs(f(0.0, x)))) > 1e-8:
        return None
    return x


def continue_branch(sys, pname, mu_start, mu_end, guess, **kw):
    """平衡点分支延拓(直接用 A1 的 fdecont 伪弧长延拓器)"""
    from . import fdecont
    if pname not in sys.params:
        raise EquationParseError(
            f"参数 '{pname}' 不在参数表 {sys.param_names} 中")
    return fdecont.continue_branch(sys, pname, mu_start, mu_end, guess, **kw)


def equilibrium_report(sys, x):
    """平衡点的稳定性报告"""
    J = np.asarray(sys.jacobian(0.0, np.asarray(x, float))[0], dtype=float)
    ev = np.linalg.eigvals(J)
    lead = ev[np.argmax(ev.real)]
    L = ["平衡点稳定性(线法 Jacobian 特征值):"]
    L.append(f"  未知量 {sys.dim} 个, 前导特征值 λ = "
             f"{lead.real:+.6g}{lead.imag:+.6g}i")
    n_un = int(np.sum(ev.real > 1e-10))
    L.append(f"  右半平面特征值 {n_un} 个 -> "
             + ("渐近稳定" if n_un == 0 else "不稳定"))
    return "\n".join(L), ev


def report(res):
    """分支延拓报告(直接复用 A1 的 fdecont.report)

    注: 折点/分支点在**离散层**判定, 随 N 增大收敛到真 PDE 的分岔参数。
    """
    from . import fdecont
    return fdecont.report(res)


def figures(sys, ts, traj, steady=None, n_show=5):
    """PDE 演化的图件: 代表节点时序 + 空间剖面

    ts: (n,), traj: (dim, n)(engine.simulate 的返回朝向);
    steady: 稳态状态向量(可选, 画在剖面图上)
    """
    from . import plotting as _pl
    st = _pl.style_kwarg(None)
    figs = []
    traj = np.asarray(traj)
    if traj.shape[0] != sys.dim:            # 容错: 传成 (n, dim) 也认
        traj = traj.T
    # ---- 代表节点的时序 ----
    idx = np.linspace(0, sys.K - 1, min(n_show, sys.K)).astype(int)
    fig, ax = _pl.new_fig(style=st)
    for i, j in enumerate(idx):
        c, ls, lw, mk = st.series_props(i)
        ax.plot(ts, traj[j], color=c, ls=ls, lw=lw,
                marker=mk, markersize=st.marker_size if mk else None,
                label=f"{sys.variables_pde[0]}"
                      f"(x={sys.grid[sys._global_node(j)]:.3g})")
    ax.set_xlabel(r"$t$")
    ax.set_ylabel(rf"${sys.variables_pde[0]}$")
    _pl.top_legend(ax, style=st)
    _pl.style_axes(ax, style=st, fig_kind="time")
    figs.append(("时序(代表节点)", fig))
    # ---- 空间剖面 ----
    profs, labels = [], []
    n_t = len(ts)
    for frac in (0.0, 0.25, 0.5, 1.0):
        k = min(n_t - 1, int(frac * (n_t - 1)))
        profs.append(sys.profile(traj[:, k])[0])
        labels.append(f"t = {ts[k]:.4g}")
    if steady is not None:
        profs.append(sys.profile(np.asarray(steady, float))[0])
        labels.append("稳态")
    fig2, ax2 = _pl.new_fig(style=st)
    for i, (p, lab) in enumerate(zip(profs, labels)):
        c, ls, lw, mk = st.series_props(i)
        ax2.plot(sys.grid, p, color=c, ls=ls, lw=lw,
                 marker=mk, markersize=st.marker_size if mk else None,
                 label=lab)
    ax2.set_xlabel(r"$x$")
    ax2.set_ylabel(rf"${sys.variables_pde[0]}(x)$")
    _pl.top_legend(ax2, style=st)
    _pl.style_axes(ax2, style=st, fig_kind="time")
    figs.append(("空间剖面", fig2))
    return figs
