# -*- coding: utf-8 -*-
"""方程解析核心: 用户输入的字符串方程 -> 向量化数值右端函数 + 解析 Jacobian

设计要点
--------
1. 支持 2~4 维常微分方程组, 自治/非自治(含 t)均可。
2. 右端函数与 Jacobian 均由 sympy 符号推导后 lambdify 生成:
   Jacobian 不再手推(原 lyapunov.py 的 jac_action 是硬编码的),
   因此任意方程都能直接算 Lyapunov 谱与平衡点稳定性。
3. 全部函数支持"批量"形状: 状态 s 形如 (N, dim), 参数 P 形如 (N, n_par),
   一次调用同时推进 N 条轨道(不同参数或不同初值), 这是分岔扫描提速的关键。
4. **分数阶扩展**: 左端可写 D^0.9 x / Dx^0.9 / dx/dt^0.9 / x^(0.9) 等,
   从中提取阶数 α; 也可用 alpha= 或 orders= 直接指定。右端仍是普通代数式,
   因此右端数值化与 Jacobian 完全复用整数阶代码, 只需替换积分器 ——
   这是"分数阶只改左端"这一事实带来的最大好处。
"""
from __future__ import annotations

import re

import numpy as np
import sympy as sp

TIME_SYMBOL = "t"

# 允许出现在用户方程中的函数名白名单(避免 lambdify 注入任意对象)
_ALLOWED_FUNCS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh,
    "exp": sp.exp, "log": sp.log, "ln": sp.log,
    "sqrt": sp.sqrt, "abs": sp.Abs, "sign": sp.sign,
    "atan": sp.atan, "asin": sp.asin, "acos": sp.acos,
    "atan2": sp.atan2, "floor": sp.floor, "ceil": sp.ceiling,
    "heaviside": sp.Heaviside, "max": sp.Max, "min": sp.Min,
}
_ALLOWED_CONSTS = {"pi": sp.pi, "E": sp.E, "e": sp.E}

# 左端导数记号的识别: dx/dt  x'  xdot  dx
_LHS_RE = re.compile(r"^\s*(?:d\s*([A-Za-z_]\w*)\s*/\s*dt|([A-Za-z_]\w*)\s*['\u2032]|([A-Za-z_]\w*)\s*\.)\s*$")

# ----------------------------------------------------------------------
# 分数阶左端记号: 阶数写在左端
# ----------------------------------------------------------------------
# 一个"数值"可以是 0.9 / 9/10 / 1 三种写法
_NUM = r"\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?"

# (正则, 是否有第二个阶数) —— 依次尝试, 越特殊的越靠前
_FRAC_LHS_RES = [
    # d^0.9 x / dt^0.9        D^0.9(x)/dt^0.9
    re.compile(r"^[dD]\s*\^\s*(?P<a>" + _NUM + r")\s*\(?\s*(?P<v>[A-Za-z_]\w*)\s*\)?"
               r"\s*/\s*dt\s*\^\s*(?P<b>" + _NUM + r")$"),
    # dx/dt^0.9               d x / dt^0.9
    re.compile(r"^[dD]\s*\(?\s*(?P<v>[A-Za-z_]\w*)\s*\)?\s*/\s*dt\s*\^\s*(?P<a>" + _NUM + r")$"),
    # D^0.9 x                 D^0.9(x)
    re.compile(r"^[dD]\s*\^\s*(?P<a>" + _NUM + r")\s*\(?\s*(?P<v>[A-Za-z_]\w*)\s*\)?$"),
    # Dx^0.9                  D(x)^0.9
    re.compile(r"^[dD]\s*\(?\s*(?P<v>[A-Za-z_]\w*)\s*\)?\s*\^\s*(?P<a>" + _NUM + r")$"),
    # x^(0.9)  x[0.9]  x{0.9}
    re.compile(r"^(?P<v>[A-Za-z_]\w*)\s*\^\s*[\(\[\{]\s*(?P<a>" + _NUM + r")\s*[\)\]\}]$"),
]


def _num_to_float(text):
    """把 '0.9' / '9/10' / ' 3/4 ' 之类写成 float; 失败返回 None"""
    if text is None:
        return None
    s = str(text).strip()
    if not s:
        return None
    if "/" in s:
        try:
            p, q = s.split("/", 1)
            return float(p.strip()) / float(q.strip())
        except (ValueError, ZeroDivisionError):
            return None
    try:
        return float(s)
    except ValueError:
        return None


_IDENT_RE = re.compile(r"[A-Za-z_]\w*")

# Python 关键字不能作参数名(eval 会直接语法错误), 需提前拦截并给出改名建议
_PY_KEYWORDS = {
    "and", "as", "assert", "break", "class", "continue", "def", "del",
    "elif", "else", "except", "False", "finally", "for", "from", "global",
    "if", "import", "in", "is", "lambda", "None", "nonlocal", "not", "or",
    "pass", "raise", "return", "True", "try", "while", "with", "yield",
}


def scan_user_symbols(rhs_list, var_names):
    """预扫描右端表达式中的标识符, 把"参数"与"函数"区分开。

    必要性
    ------
    参数名是在解析之后才从 free_symbols 反推的, 而解析时 sympy 会按自己的
    命名空间解释标识符: gamma 变成 Gamma 函数、beta 变成 Beta 函数、
    N 变成数值求值、S 变成 sympify, 于是 `gamma*x` 直接抛 TypeError。
    用户在自定义方程里用这类名字作参数是很常见的。

    规则
    ----
    * 标识符后紧跟 '('  -> 函数调用, 保留白名单语义;
    * 其余既非状态变量、非时间 t、非数学常量(pi/E/e)的标识符
      -> 一律预绑定为实数符号, 使其被当作参数。
    """
    syms = {}
    keyword_hits = set()
    var_names = set(var_names)
    for rhs in rhs_list:
        for m in _IDENT_RE.finditer(rhs):
            name = m.group(0)
            if rhs[m.end():m.end() + 1] == "(":
                continue                       # 函数调用
            if name in var_names or name == TIME_SYMBOL:
                continue
            if name in _ALLOWED_CONSTS:        # pi / E / e 保留常数语义
                continue
            if name in _PY_KEYWORDS:
                keyword_hits.add(name)
                continue
            syms[name] = sp.Symbol(name, real=True)
    return syms, keyword_hits


class EquationParseError(ValueError):
    """方程解析失败(语法错误/未知符号/维度不符)"""


def split_equation_ex(line: str):
    """把一行拆成 (左端变量名或 None, 右端表达式字符串, 阶数或 None)

    整数阶写法(阶数为 None, 由调用方按 α=1 处理):
        dx/dt = a*y*z        -> ("x", "a*y*z", None)
        x' = a*y*z           -> ("x", "a*y*z", None)
        x. = a*y*z           -> ("x", "a*y*z", None)

    分数阶写法(阶数从左端提取):
        D^0.9 x = a*y*z      -> ("x", "a*y*z", 0.9)
        Dx^0.9 = a*y*z       -> ("x", "a*y*z", 0.9)
        dx/dt^0.9 = a*y*z    -> ("x", "a*y*z", 0.9)
        d^0.9x/dt^0.9 = ...  -> ("x", "a*y*z", 0.9)
        x^(0.9) = a*y*z      -> ("x", "a*y*z", 0.9)
        D^9/10 x = ...       -> ("x", "a*y*z", 0.9)

    裸右端:
        a*y*z                -> (None, "a*y*z", None)
    """
    s = line.strip()
    if not s or s.startswith("#"):
        return None
    if "=" not in s:
        return None, s, None
    lhs, rhs = s.split("=", 1)
    lhs = lhs.strip()
    rhs = rhs.strip()

    # ---- 分数阶: 左端带阶数 ----
    for rx in _FRAC_LHS_RES:
        m = rx.match(lhs)
        if m:
            order = _num_to_float(m.group("a"))
            order2 = _num_to_float(m.groupdict().get("b"))
            if order2:                    # d^α x / dt^β: 以左端(被导数)的 α 为准
                order = order2 if order is None else order
            return m.group("v"), rhs, order

    # ---- 整数阶 ----
    m = _LHS_RE.match(lhs)
    if m:
        name = m.group(1) or m.group(2) or m.group(3)
        return name, rhs, None
    # 左端不是导数记号: 只可能是 x = ... 这种"变量=表达式"的误写, 直接按右端处理
    return None, rhs, None


def split_equation(line: str):
    """split_equation_ex 的两元版本(保持旧接口): (变量名或 None, 右端)"""
    got = split_equation_ex(line)
    return None if got is None else (got[0], got[1])


def scan_parameters(equations, variables=None):
    """只扫描方程中出现的参数名, 不要求给出取值(供界面先生成输入框)"""
    raw = [split_equation(e) for e in equations if str(e).strip()]
    raw = [r for r in raw if r is not None and r[1]]
    if not raw:
        return []
    n_dim = len(raw)
    variables = list(variables or ["x", "y", "z", "w"][:n_dim])
    var_names = set(variables)

    local = dict(_ALLOWED_FUNCS)
    local.update(_ALLOWED_CONSTS)
    local[TIME_SYMBOL] = sp.Symbol(TIME_SYMBOL, real=True)
    for v in variables:
        local[v] = sp.Symbol(v, real=True)
    # 与 ODESystem 一致: 先按"参数"绑定, 避免 gamma/beta 等被当成 sympy 内置函数
    local.update(scan_user_symbols([r[1] for r in raw], var_names)[0])

    free = set()
    for _, rhs in raw:
        try:
            expr = sp.sympify(rhs, locals=local)
        except Exception:
            continue
        free |= {str(s) for s in expr.free_symbols}
    return sorted(free - var_names - {TIME_SYMBOL})


# 界面「阶数 α」输入框里的分隔符: 半角/全角逗号、分号、顿号、空白均可
_ORDER_SEP_RE = re.compile(r"[,;\uFF0C\uFF1B\u3001\s]+")


def parse_orders_text(text, n_dim=None):
    """解析界面「阶数 α」输入框的文本 -> ODESystem 的阶数关键字实参

    支持三种写法(单个阶数也可写成分数, 如 ``9/10``):

        ""                 -> {}              不覆盖方程左端写出的阶数
        "0.9"              -> {"alpha": 0.9}  各方程同阶
        "0.9,0.92,0.93"    -> {"orders": [...]}  按方程顺序逐方程给阶数(非同阶)

    返回 ``{}`` 有两种含义: 输入为空, 或所有阶数都等于 1 —— 二者都不覆盖
    方程左端写出的阶数(与旧版语义一致, 不会把 ``D^0.9`` 降级成整数阶)。

    多值且个数与 ``n_dim`` 不符时抛 EquationParseError, 而不是像
    ``orders="0.9,abc"`` 那样静默丢弃非法项再广播成统一阶数。
    """
    s = str(text or "").strip()
    if not s:
        return {}
    toks = [t for t in _ORDER_SEP_RE.split(s) if t]
    if not toks:
        return {}
    vals = []
    for k, tok in enumerate(toks, 1):
        v = _num_to_float(tok)
        if v is None:                       # 兼容 1e-1 这类科学计数法
            try:
                v = float(tok)
            except ValueError:
                v = None
        if v is None or not np.isfinite(v):
            raise EquationParseError(
                f"阶数 α 的第 {k} 项 '{tok}' 不是合法数值"
                f"（多个阶数用逗号分隔，如 0.9,0.92,0.93）")
        vals.append(float(v))
    if len(vals) > 1 and n_dim is not None and len(vals) != int(n_dim):
        raise EquationParseError(
            f"阶数个数({len(vals)}) 与方程个数({n_dim}) 不一致"
            f"；请按方程顺序逐个给出 {n_dim} 个值")
    from .fractional import check_alpha      # 局部导入: 避免模块级循环
    checked = []
    for v in vals:
        try:
            checked.append(check_alpha(v))
        except ValueError as exc:            # 越界/非正 -> 统一成解析错误
            raise EquationParseError(str(exc))
    vals = checked
    if all(abs(v - 1.0) < 1e-12 for v in vals):
        return {}
    if len(vals) == 1:
        return {"alpha": vals[0]}
    return {"orders": vals}


def _resolve_orders(raw3, n_dim, orders=None, alpha=None):
    """确定每个方程的阶数 α_i

    优先级: orders= 显式列表  >  alpha= 统一阶数  >  左端写出的阶数  >  1.0
    """
    from .fractional import check_alpha          # 局部导入: 避免模块级循环

    lhs_orders = [r[2] for r in raw3]
    if orders is not None:
        if isinstance(orders, str):
            vals = [_num_to_float(x) for x in orders.replace(";", ",").split(",")]
        else:
            vals = list(orders)
        vals = [v for v in vals if v is not None]
        if len(vals) == 1 and n_dim > 1:
            vals = vals * n_dim
        if len(vals) != n_dim:
            raise EquationParseError(
                f"阶数个数({len(vals)}) 与方程个数({n_dim}) 不一致")
    elif alpha is not None:
        av = _num_to_float(alpha)
        if av is None:
            raise EquationParseError(f"阶数 α 无法识别: {alpha!r}")
        vals = [av] * n_dim
    else:
        vals = [(o if o is not None else 1.0) for o in lhs_orders]

    return [check_alpha(v) for v in vals]


class ODESystem:
    """一个常微分(或分数阶)系统的数值化封装

    Parameters
    ----------
    equations : list[str]
        每行一个方程, 如 ["dx/dt = a*y*z", "dy/dt = b*(x-y)+c*x*z", "dz/dt = d*(1-x*y)"]
        分数阶可写左端阶数: ["D^0.9 x = a*y*z", "D^0.9 y = ...", "D^0.9 z = ..."]
    variables : list[str] | None
        状态变量名, 顺序即维度顺序; 缺省时用 x, y, z, w 的前 n 个
    params : dict[str, float]
        参数取值
    orders : list[float] | str | None
        每个方程的阶数; 优先级高于左端写出的阶数
    alpha : float | None
        统一阶数(所有方程同阶); 与 orders 二选一
    """

    def __init__(self, equations, variables=None, params=None,
                 orders=None, alpha=None):
        raw3 = [split_equation_ex(e) for e in equations if str(e).strip()]
        raw3 = [r for r in raw3 if r is not None and r[1]]
        raw = [(r[0], r[1]) for r in raw3]
        if not raw:
            raise EquationParseError("没有检测到任何方程")

        n_dim = len(raw)
        if variables is None:
            variables = ["x", "y", "z", "w"][:n_dim]
        else:
            variables = [str(v).strip() for v in variables]
        if len(variables) != n_dim:
            raise EquationParseError(
                f"变量个数({len(variables)}) 与方程个数({n_dim}) 不一致")

        self.dim = n_dim
        self.variables = variables
        self.time_symbol = sp.Symbol(TIME_SYMBOL, real=True)
        self.var_syms = [sp.Symbol(v, real=True) for v in variables]

        # ---- 阶数 α (整数阶时全为 1.0) ----
        self.orders = _resolve_orders(raw3, n_dim, orders, alpha)
        self.is_fractional = any(abs(o - 1.0) > 1e-12 for o in self.orders)
        # 同阶(commensurate)系统: 各方程阶数相同, Matignon 判据才严格适用
        self.commensurate = bool(max(self.orders) - min(self.orders) < 1e-12)
        self.alpha = float(self.orders[0] if self.commensurate
                           else min(self.orders))

        # ---- 预扫描: 让 gamma/beta/delta/N/S 这类名字按"参数"而非 sympy 内置解释 ----
        user_syms, kw_hits = scan_user_symbols([r[1] for r in raw], variables)
        if kw_hits:
            raise EquationParseError(
                "参数名不能是 Python 保留字: " + ", ".join(sorted(kw_hits)) +
                "  (建议改名为 " + ", ".join(k + "1" for k in sorted(kw_hits)) + ")")

        # ---- 解析右端 ----
        local = dict(_ALLOWED_FUNCS)
        local.update(_ALLOWED_CONSTS)
        local[TIME_SYMBOL] = self.time_symbol
        for v, sym in zip(variables, self.var_syms):
            local[v] = sym
        local.update(user_syms)

        exprs = []
        for idx, (lhs_name, rhs_str) in enumerate(raw):
            if lhs_name is not None and lhs_name not in variables:
                raise EquationParseError(
                    f"方程 {idx+1} 的左端变量 '{lhs_name}' 不在变量表 {variables} 中")
            try:
                exprs.append(sp.sympify(rhs_str, locals=local))
            except Exception as exc:  # sympify 的异常类型不统一
                raise EquationParseError(
                    f"方程 {idx+1} 无法解析: {rhs_str!r}  ({exc})") from exc
        self.exprs = exprs

        # ---- 自由符号 -> 参数 ----
        var_names = set(variables)
        free = set()
        for e in exprs:
            free |= {str(s) for s in e.free_symbols}
        par_names = sorted(free - var_names - {TIME_SYMBOL})
        self.param_names = par_names

        # ---- 参数取值 ----
        params = dict(params or {})
        missing = [p for p in par_names if p not in params]
        if missing:
            raise EquationParseError(
                "以下参数未给取值: " + ", ".join(missing) +
                "  (请在参数表中补充, 例如 " + f"{missing[0]}=1.0)")
        self.params = {p: float(params[p]) for p in par_names}

        # ---- 是否非自治 ----
        self.autonomous = not any(TIME_SYMBOL in {str(s) for s in e.free_symbols}
                                  for e in exprs)

        self._build_numeric()

    # ------------------------------------------------------------------
    def _build_numeric(self):
        args = [self.time_symbol] + self.var_syms + [sp.Symbol(p, real=True)
                                                     for p in self.param_names]
        try:
            self._f = sp.lambdify(args, self.exprs, modules="numpy")
            jac = sp.Matrix(self.dim, self.dim,
                            lambda i, j: sp.diff(self.exprs[i], self.var_syms[j]))
            self._jac_expr = jac
            self._J = sp.lambdify(args, jac.tolist(), modules="numpy")
        except Exception as exc:
            raise EquationParseError(
                f"生成数值函数失败(方程中可能含不支持的函数/分段表达式): {exc}") from exc

    # ------------------------------------------------------------------
    def param_vector(self, overrides=None):
        """按 self.param_names 顺序返回参数向量; overrides 可临时改写某参数"""
        vals = [self.params[p] for p in self.param_names]
        if overrides:
            vals = [float(overrides.get(p, v)) if p in overrides else v
                    for p, v in zip(self.param_names, vals)]
        return vals

    def f(self, t, s, P=None):
        """右端函数, 支持批量。

        t : 标量时间
        s : (dim,) 或 (N, dim)
        P : None / (n_par,) / (N, n_par)
        返回与 s 同形状的数组
        """
        s = np.atleast_2d(np.asarray(s, dtype=float))
        N = s.shape[0]
        if P is None:
            Pv = [self.params[p] for p in self.param_names]
        else:
            Pv = np.atleast_2d(np.asarray(P, dtype=float))
            if Pv.shape[0] == 1 and N > 1:
                Pv = np.broadcast_to(Pv, (N, Pv.shape[1]))
            Pv = [Pv[:, k] for k in range(Pv.shape[1])]

        argv = [t] + [s[:, k] for k in range(self.dim)] + list(Pv)
        raw = self._f(*argv)
        out = np.empty((N, self.dim), dtype=float)
        for i in range(self.dim):
            out[:, i] = np.broadcast_to(np.asarray(raw[i], dtype=float), (N,))
        return out if N > 1 or np.ndim(s) > 1 else out[0]

    def jacobian(self, t, s, P=None):
        """解析 Jacobian, 返回 (N, dim, dim)"""
        s = np.atleast_2d(np.asarray(s, dtype=float))
        N = s.shape[0]
        if P is None:
            Pv = [self.params[p] for p in self.param_names]
        else:
            Pv = np.atleast_2d(np.asarray(P, dtype=float))
            if Pv.shape[0] == 1 and N > 1:
                Pv = np.broadcast_to(Pv, (N, Pv.shape[1]))
            Pv = [Pv[:, k] for k in range(Pv.shape[1])]

        argv = [t] + [s[:, k] for k in range(self.dim)] + list(Pv)
        raw = self._J(*argv)          # list of lists
        Jm = np.empty((N, self.dim, self.dim), dtype=float)
        for i in range(self.dim):
            for j in range(self.dim):
                Jm[:, i, j] = np.broadcast_to(np.asarray(raw[i][j], dtype=float), (N,))
        return Jm

    def jac_action(self, t, s, V, P=None):
        """变分方程右端: V' = J(s) @ V,  V 形如 (N, dim, dim)"""
        Jm = self.jacobian(t, s, P)
        return np.einsum("nij,njk->nik", Jm, V)

    # ------------------------------------------------------------------
    def describe(self):
        lines = []
        for v, e, a in zip(self.variables, self.exprs, self.orders):
            if abs(a - 1.0) < 1e-12:
                lines.append(f"d{v}/dt = {sp.sstr(e)}")
            else:
                lines.append(f"D^{a:g} {v} = {sp.sstr(e)}")
        if self.param_names:
            lines.append("参数: " + ", ".join(
                f"{p}={self.params[p]:g}" for p in self.param_names))
        kind = "自治" if self.autonomous else "非自治(显式含 t)"
        if self.is_fractional:
            if self.commensurate:
                kind += f"; 分数阶(Caputo, α={self.alpha:g})"
            else:
                kind += ("; 分数阶(非同阶, α = "
                         + ", ".join(f"{o:g}" for o in self.orders) + ")")
        else:
            kind += "; 整数阶"
        lines.append("类型: " + kind)
        return "\n".join(lines)
