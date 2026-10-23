# -*- coding: utf-8 -*-
"""通用计算（Python 交互计算台）引擎

为 GUI「通用计算」页提供:

  * ``PySession``  —— 持久的命名空间, 多次运行之间变量/导入互相可见;
  * ``run_code``   —— 在**后台线程**里安全执行用户代码, 捕获
                      stdout / stderr / 未捕获异常 / 新产生的 matplotlib 图;
  * ``TEMPLATE``   —— 侧栏按钮对应的代码模板（与按钮名功能一致）;
  * ``button_state`` —— 各按钮对应第三方库在本机的可用性, 用于置灰与提示。

设计要点
--------
1. **图形不另开窗口**: 执行前记录 ``plt.get_fignums()``, 执行后把新增的
   Figure 对象摘出来 (``plt.close`` 只销毁 manager, Figure 本身仍存活),
   交回主线程嵌入既有的「分析结果」区。
2. **不污染全局样式**: 用户代码若调用 ``plt.style.use`` / ``rcParams`` 会
   改到全应用的绘图风格, 故执行前保存 rcParams, 执行后还原。
3. **异常安全**: 捕获 ``BaseException`` 之外的普通异常并格式化 traceback;
   ``SystemExit`` 也要拦下, 否则用户一行 ``exit()`` 会关掉整个程序。
4. **可中断**: ``PySession`` 持有一个中断标志, 供长循环协作式检查。
"""
from __future__ import annotations

import io
import contextlib
import importlib
import traceback
import ast

import numpy as np


MAX_CAPTURE = 200_000        # stdout/stderr 捕获上限（字符），防止刷屏卡死界面


class _NullStdin:
    """喂给用户 ``input()`` 的空流: 立刻抛 EOF, 免得后台线程永久阻塞。"""

    def readline(self, *a):
        raise EOFError("通用计算台不支持交互式 input()")

    def read(self, *a):
        return ""

    def __iter__(self):
        return iter(())


def _redirect_stdin():
    """contextlib 无 redirect_stdin, 这里用 patch 手工实现。"""
    import sys

    class _Ctx:
        def __enter__(self):
            self._old = sys.stdin
            sys.stdin = _NullStdin()
            return self

        def __exit__(self, *exc):
            sys.stdin = self._old
            return False
    return _Ctx()


# ======================================================================
# 懒加载命名空间
# ======================================================================
class _LazyNS(dict):
    """预置库的**懒加载**命名空间。

    动机: 启动 GUI 时若急切 import scipy/sympy/matplotlib, 实测要 ~1.7 s
    (Python 3.14.4), 明显拖慢主界面启动。而用户多数时候只是用 numpy,
    未必碰得上 sympy。故此处不真 import, 只登记 "名字 -> 模块" 映射,
    等脚本里**第一次用到**该名字时 (dict.__missing__) 才 import 并缓存。

    exec 的全局查找支持 dict 子类, 因此 `sp` / `plt` 之类在用户脚本里
    照常直接可用, 但不点不用就不付导入代价。
    """

    def __init__(self, extra=None):
        super().__init__()
        self._lazy_map = {
            "scipy": "scipy",
            "sympy": "sympy", "sp": "sympy",
            "plt": "matplotlib.pyplot",
            "matplotlib": "matplotlib", "mpl": "matplotlib",
            "integrate": "scipy.integrate",
            "linalg": "scipy.linalg",
            "optimize": "scipy.optimize",
            "signal": "scipy.signal",
            "sparse": "scipy.sparse",
        }
        if extra:
            self.update(extra)

    def __missing__(self, key):
        mod_name = self._lazy_map.get(key)
        if mod_name is None:
            raise KeyError(key)
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            # 缺库: 不缓存, 下次再试(用户可能中途 pip install)
            raise KeyError(key) from None
        self[key] = mod
        return mod


# ======================================================================
# 会话（持久命名空间）
# ======================================================================
class PySession:
    """通用计算台的持久命名空间。

    预置常用科学计算库到命名空间, 用户代码可直接 ``numpy.array(...)``;
    同时也提供 ``plt``(matplotlib.pyplot) / ``sp``(sympy) 等短别名。
    每次运行后新增的变量/导入都会保留, 与交互式解释器一致。

    **导入是懒的**: 只有脚本里真正用到某个名字时才 import 对应模块,
    这样启动主界面不会因为预载 scipy/sympy 而变慢。
    """

    def __init__(self):
        self.interrupted = False
        self._prev_backend = None
        self._reset_bootstrap()

    # ---------------- 启动（不触发重导入） ----------------
    def _reset_bootstrap(self):
        """建立命名空间。**只登记不导入**, 导入推迟到实际使用。"""
        self.ns = _LazyNS({
            "__name__": "__dynanasys_console__",
            "__builtins__": __builtins__,
            "np": np, "numpy": np,
            "pi": np.pi, "e": np.e,
            "inf": np.inf, "nan": np.nan,
            "console": self,
        })

    def reset(self):
        """清空命名空间并重新登记预置库(不触发重导入)。"""
        self._reset_bootstrap()

    def warmup(self):
        """切到 Agg 后端并预载绘图库。仅在**首次真正运行**脚本时调用。"""
        if self._prev_backend is None:
            self._prev_backend = _use_agg_backend()

    # ---------------- 中断 ----------------
    def request_stop(self):
        self.interrupted = True

    def clear_stop(self):
        self.interrupted = False

    def check_interrupt(self):
        """供用户长循环协作式检查: ``while not console.stopped: ...``"""
        return self.interrupted


# ======================================================================
# 执行
# ======================================================================
def _ensure_cjk_font():
    """让 matplotlib 能正确渲染**中文**(修豆腐块/乱码)。

    实测结论(2026-10-18, 用户报"通用计算页签的图有乱码")：
    matplotlib 的 font.serif / font.sans-serif **不是逐字回退** —— 它只解析出
    **第一个能命中的字体**并用它渲染整串文本。所以"把中文字体追加到链尾"完全
    无济于事: 首选的 Times New Roman / DejaVu Sans 一旦命中就再往后不找, 中文
    直接渲染成方框(测试确认: 链尾有 SimSun 时 findfont 仍返回 times.ttf)。

    正确做法: 把**含汉字**的字体放到**链首**。SimSun / Microsoft YaHei 等同时含
    汉字与拉丁字母, 中英文都能正常显示; 且 SimSun 是标准宋体, 与本项目
    「绘图设置」页默认的 serif 观感一致。

    仅在通用计算会话 warmup 时调用, 不影响程序内既有绘图路径。
    """
    import matplotlib as _mpl
    try:
        from matplotlib import font_manager as _fm
        names = {f.name for f in _fm.fontManager.ttflist}
    except Exception:
        return

    def _first_available(cands):
        for c in cands:
            if c in names:
                return c
        return None

    # serif 用宋体系(与项目默认 serif 观感一致), sans-serif 用雅黑/黑体系
    pairs = (("serif", ["SimSun", "NSimSun", "FangSong", "KaiTi"]),
             ("sans-serif", ["Microsoft YaHei", "SimHei", "SimSun",
                             "NSimSun"]))
    for key, cands in pairs:
        cjk = _first_available(cands)
        if not cjk:
            continue
        cur = list(_mpl.rcParams.get(f"font.{key}", []) or [])
        # 中文字体置首; 其余原有字体顺延其后
        _mpl.rcParams[f"font.{key}"] = [cjk] + [f for f in cur if f != cjk]


def _use_agg_backend():
    """把 pyplot 切到 Agg 后端并返回原后端名。

    必须做这一层: pyplot 在**首次新建图时**才解析 GUI 后端, 若那时解析到
    TkAgg 而环境无 tkinter(无头 CI / 精简环境), ``plt.plot()`` 就会直接
    抛 ModuleNotFoundError, 用户的图根本产不出来。强制 Agg 后, 图由
    Agg 画布渲染, 再摘出来交给 GUI 的 TkAgg 画布显示 —— 两边互不干扰。
    """
    import matplotlib
    import matplotlib.pyplot as plt
    prev = matplotlib.get_backend()
    try:
        matplotlib.use("Agg", force=True)
    except Exception:
        return prev
    try:
        plt.switch_backend("Agg")
    except Exception:
        pass
    _ensure_cjk_font()
    return prev


def _patch_show():
    """把 ``plt.show()`` 变成空操作 —— 用户的图由本模块摘走后并入「分析结果」区,
    不应再弹独立窗口。返回原始函数以便还原。

    同时兜住"无 tkinter 环境"(如无头 CI): 那种情况下 ``plt.show()`` 会因
    找不到 GUI 后端而抛 ModuleNotFoundError, 应静默跳过而非中断整段脚本。
    """
    import matplotlib.pyplot as plt
    orig = plt.show

    def _quiet_show(*a, **k):
        try:
            return orig(*a, **k)
        except Exception:
            # 含 ModuleNotFoundError: tkinter —— 无显示环境, 图仍会被摘走
            return None

    plt.show = _quiet_show
    return orig


def _take_new_figures(before):
    """摘出执行期间新产生的 pyplot 图, 返回 [(title, Figure), ...]。

    ``plt.close(fig)`` 只销毁 FigureManager, Figure 对象本身仍可用,
    之后可重新挂到 TkAgg 画布上显示。
    """
    import matplotlib.pyplot as plt
    out = []
    try:
        nums = plt.get_fignums()
    except Exception:
        return out
    for n in nums:
        if n in before:
            continue
        try:
            fig = plt.figure(n)
        except Exception:
            continue
        # 图名: 优先 suptitle, 其次任一 axes 的 title, 再退回"通用计算 N"
        title = ""
        try:
            st = fig._suptitle
            if st is not None:
                title = (st.get_text() or "").strip()
        except Exception:
            title = ""
        if not title:
            try:
                for ax in fig.axes:
                    t = ax.get_title()
                    if t and t.strip():
                        title = t.strip()
                        break
            except Exception:
                pass
        if not title:
            title = f"通用计算 {fig.number}"
        out.append((title, fig))
        try:
            plt.close(fig)
        except Exception:
            pass
    return out


def _split_last_expr(code):
    """REPL 式回显(试点功能)的前置切分。

    若整段代码的**顶层**最后一条语句是「表达式」(非赋值/import/def/class/
    if/for/while/with/try 等), 返回 (前导代码 ast.Module|None, 末条表达式
    ast.Expression); 否则返回 None, 调用方按普通 exec 处理。

    - 空代码或纯注释 -> None。
    - 多行表达式/续行由 ast 自然解析为单条 Expr, 无需特殊处理。
    - 语法不完整(用户正写到一半) -> None, 交回普通 exec 让它照常报 SyntaxError。
    """
    try:
        tree = ast.parse(code, "<通用计算>", "exec")
    except SyntaxError:
        return None
    body = getattr(tree, "body", None)
    if not body:
        return None
    last = body[-1]
    if not isinstance(last, ast.Expr):
        return None
    pre = body[:-1]
    pre_mod = ast.Module(body=pre, type_ignores=[]) if pre else None
    if pre_mod is not None:
        ast.fix_missing_locations(pre_mod)
    expr_ast = ast.Expression(last.value)
    ast.fix_missing_locations(expr_ast)
    return (pre_mod, expr_ast)


def run_code(session, code, ns=None):
    """执行一段代码, 返回结果 dict。

    返回
    ----
    {
      'stdout': str, 'stderr': str, 'ok': bool,
      'error': str | None,          # 格式化后的异常文本
      'figs': [(title, Figure), ...],
      'interrupted': bool,
      'vars': int,                  # 命名空间内用户变量数(供参考)
    }
    """
    # 首次真正运行时才切 Agg / 载入绘图栈(避免拖慢 GUI 启动)
    session.warmup()
    import matplotlib
    import matplotlib.pyplot as plt

    session.clear_stop()
    namespace = session.ns if ns is None else ns

    out = io.StringIO()
    err = io.StringIO()

    # 保存全局绘图参数, 执行后还原(防止用户 style 改动污染全应用)
    try:
        rc_backup = dict(matplotlib.rcParams)
    except Exception:
        rc_backup = None

    before = set(plt.get_fignums())
    result = {"stdout": "", "stderr": "", "ok": True, "error": None,
              "figs": [], "interrupted": False, "vars": 0}
    orig_show = _patch_show()

    try:
        # 用户可能写了交互式 input(); 给一个会立刻 EOF 的 stdin,
        # 免得后台线程永久阻塞在 input 上。
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            with _redirect_stdin():
                # —— REPL 式回显(试点功能) ——
                # 若整段代码的顶层最后一条语句是「表达式」(非赋值/import/
                # def 等), 则把它单独 eval 并把结果打印出来(仿 IDLE/CPython
                # REPL: 表达式值非 None 才回显, 故 print(...)/plt.show() 不会
                # 刷垃圾)。其余语句照常 exec, 命名空间共用, 变量跨运行可见。
                _split = _split_last_expr(code)
                if _split is not None:
                    _pre_mod, _expr_ast = _split
                    if _pre_mod is not None:
                        exec(compile(_pre_mod, "<通用计算>", "exec"), namespace)
                    _val = eval(compile(_expr_ast, "<通用计算>", "eval"), namespace)
                    if _val is not None:
                        print(repr(_val))
                else:
                    exec(compile(code, "<通用计算>", "exec"), namespace)

    except SystemExit as exc:                      # 用户写了 exit()/quit()
        result["interrupted"] = True
        if exc.code not in (None, 0):
            result["ok"] = False
            result["error"] = f"脚本调用了 exit(): {exc.code}"
    except BaseException:                          # 含 KeyboardInterrupt
        result["ok"] = False
        result["error"] = traceback.format_exc(limit=6)
    finally:
        try:
            plt.show = orig_show
        except Exception:
            pass
        if rc_backup is not None:
            try:
                matplotlib.rcParams.update(rc_backup)
            except Exception:
                pass

    result["figs"] = _take_new_figures(before)
    result["interrupted"] = result["interrupted"] or session.interrupted
    result["stdout"] = out.getvalue()[:MAX_CAPTURE]
    result["stderr"] = err.getvalue()[:MAX_CAPTURE]
    result["vars"] = len([k for k in namespace
                          if not k.startswith("_")])
    return result


# ======================================================================
# 侧栏按钮 —— 模板与按钮名功能一致
# ======================================================================
def _t(text):
    return text.strip("\n")


# 每个条目: (按钮名, 库探测模块名 or None, 模板, 简短说明)
_BUTTONS = [
    ("solve_lyap", "scipy.linalg",
     _t("""
# ---- Lyapunov 方程求解  A·X + X·B = Q  ----
import numpy as np
from scipy.linalg import solve_lyapunov

A = np.array([[-1.0,  2.0],
              [-2.0, -1.0]])
B = np.array([[-1.0,  2.0],
              [-2.0, -1.0]])
Q = np.eye(2)

X = solve_lyapunov(A, Q)          # A X + X A^T = Q
print("X =\\n", X)

# 连续 Lyapunov 方程  A X + X A^T - Q = 0
print("residual =", np.linalg.norm(A @ X + X @ A.T - Q))
"""), "解 Lyapunov 方程 A·X + X·Bᵀ=Q（scipy）"),

    ("odeint", "scipy.integrate",
     _t("""
# ---- odeint: 定步长积分常微分方程组 ----
import numpy as np
from scipy.integrate import odeint

def f(y, t, p):
    x, z = y
    a, b = p
    return [a*x - x*z, -b*z + x*z]

p = [1.0, 3.0]
y0 = [1.0, 0.1]
t = np.linspace(0, 20, 2001)
y = odeint(f, y0, t, args=(p,))

plt.plot(t, y[:, 0], label="x(t)")
plt.plot(t, y[:, 1], label="z(t)")
plt.xlabel("t"); plt.ylabel("state"); plt.legend(); plt.grid(True)
plt.suptitle("odeint example")
plt.show()
"""), "定步长 ODE 积分（scipy odeint）"),

    ("ode", "scipy.integrate",
     _t("""
# ---- ode: 逐积分器接口, 支持事件与 stiff 方法 ----
import numpy as np
from scipy.integrate import ode

def f(t, y):
    return -y + np.sin(t)

solver = ode(f).set_integrator("vode", method="bdf")
solver.set_initial_value([1.0], 0.0)

t_out, y_out = [], []
while solver.successful() and solver.t < 10.0:
    t_out.append(solver.t)
    y_out.append(solver.integrate(solver.t + 0.05)[0])

plt.plot(t_out, y_out, lw=1.5)
plt.xlabel("t"); plt.ylabel("y"); plt.grid(True)
plt.suptitle("scipy ode (bdf)")
plt.show()
"""), "逐积分器接口，支持 stiff 方法与事件（scipy ode）"),

    ("dsolve", "sympy",
     _t("""
# ---- dsolve: 符号求解常微分方程 ----
import numpy as np
import sympy as sp

x = sp.Function("x")
t = sp.Symbol("t")
eq = sp.Eq(sp.diff(x(t), t), -x(t) + sp.cos(t))
sol = sp.dsolve(eq, x(t))
print("general solution :", sp.simplify(sol))

# 带初值求解: dsolve 的 ics 参数返回一个 Eq(左, 右) 等式, 右端才是解
sol_ivp = sp.dsolve(eq, x(t), ics={x(0): 0.0})
print("with IC x(0)=0   :", sp.simplify(sol_ivp))

y = sp.simplify(sol_ivp.rhs)          # 取等式右端
tt = np.linspace(0, 10, 400)
plt.plot(tt, sp.lambdify(t, y, "numpy")(tt), lw=1.5)
plt.xlabel("t"); plt.ylabel("x(t)"); plt.grid(True)
plt.suptitle("sympy dsolve")
plt.show()
"""), "符号求解 ODE（sympy dsolve）"),

    ("solve_bvp", "scipy.integrate",
     _t("""
# ---- solve_bvp: 两点边值问题 ----
import numpy as np
from scipy.integrate import solve_bvp

def fun(x, y):
    # y'' = -y 的边值形式  y' = z, z' = -y
    return np.vstack((y[1], -y[0]))

def bc(ya, yb):
    # y(0)=0, y(1)=1
    return np.array([ya[0], yb[0] - 1.0])

x = np.linspace(0, 1, 100)
y = np.vstack((np.sin(np.pi*x), np.pi*np.cos(np.pi*x)))

sol = solve_bvp(fun, bc, x, y, tol=1e-8, max_nodes=20000)
print("status =", sol.status, "  nodes =", sol.x.size)
print("max residual =", np.max(np.abs(sol.rms_residuals)))

xe = np.linspace(0, 1, 300)
plt.plot(sol.sol(xe)[0], label="solve_bvp")
plt.plot(xe, np.sin(np.pi*xe), "--", label="exact")
plt.xlabel("x"); plt.legend(); plt.grid(True)
plt.suptitle("solve_bvp")
plt.show()
"""), "两点边值问题（scipy solve_bvp）"),

    ("jitcdde", "jitcdde",
     _t("""
# ---- jitcdde: DDE 求解器（需 pip install jitcdde）----
# 未安装时给出替代方案：方法-of-steps 定步长积分
import numpy as np

try:
    from jitcdde import jitcdde, y, t, dde  # noqa: F401
    print("jitcdde 可用")
except ImportError:
    print("jitcdde 未安装，改用方法-of-steps 自积分：")

def f(t, y, ylag):
    return -y + 0.5 * ylag          # dy/dt = -y(t) + 0.5 y(t-1)

tau, h, T = 1.0, 0.01, 40.0
hist = lambda t: np.exp(-t)        # t<0 的历史
n = int(T/h)
tt = np.empty(n+1); Y = np.empty(n+1)
tt[0], Y[0] = 0.0, hist(0.0)
def delayed(tq):
    k = int(round(tq/h))
    return Y[k] if k >= 0 else hist(tq)
for i in range(n):
    t0 = i*h
    Y[i+1] = Y[i] + h*f(t0, Y[i], delayed(t0-tau))

plt.plot(tt, Y, lw=1.2)
plt.xlabel("t"); plt.ylabel("y(t)"); plt.grid(True)
plt.suptitle("DDE via method of steps")
plt.show()
"""), "时滞微分方程（jitcdde；未装则用 method-of-steps）"),

    ("pydelay", "pydelay",
     _t("""
# ---- pydelay: 离散时滞 DDE 求解（需 pip install pydelay）----
import numpy as np

try:
    import pydelay as dde
    print("pydelay 可用")
except ImportError:
    print("pydelay 未安装，改用 scipy 的 method-of-steps 自行积分：")

def rhs(t, x, xlag):
    return np.array([-x[0] + 0.3*xlag[0], -x[1] + 0.3*xlag[1]])

tau, h, T = 0.8, 0.005, 30.0
hist = lambda t: np.array([np.exp(-t), np.exp(-2*t)])
m = int(round(tau/h))
n = int(T/h)
Y = np.zeros((n+1, 2))
Y[0] = hist(0.0)
for i in range(n):
    k = i - m
    Y[i+1] = Y[i] + h*rhs(i*h, Y[i], Y[k] if k >= 0 else hist(i*h-tau))

plt.plot(Y[:, 0], lw=1.2)
plt.xlabel("step"); plt.ylabel("x1"); plt.grid(True)
plt.suptitle("DDE (method of steps)")
plt.show()
"""), "离散时滞 DDE（pydelay；未装则自行积分）"),

    ("pdesolve", None,
     _t("""
# ---- pdesolve: 一维 PDE 求解（隐式有限差分 / 三对角带状求解）----
# 抛物型: u_t = nu * u_xx, 两端 Dirichlet 边界 u(0,t)=u(L,t)=0
import numpy as np
from scipy.linalg import solve_banded

nu, L, T = 0.05, 1.0, 0.5
Nx, Nt = 201, 2000
dx = L/(Nx-1)
dt = T/(Nt-1)
x = np.linspace(0.0, L, Nx)
r = nu*dt/dx**2                       # 扩散数

# 三对角系数带（隐式格式: (I - r*Dxx) u^{n+1} = u^n）
ab = np.zeros((3, Nx))
ab[1, :] = 1.0 + 2.0*r                # 主对角
ab[0, 1:] = -r                         # 上对角
ab[2, :-1] = -r                        # 下对角

u = np.sin(np.pi*x/L)                  # 初值(自带零边界)
hist = np.empty((Nt, Nx)); hist[0] = u

for n in range(Nt-1):
    b = u.copy()
    b[0] = b[-1] = 0.0                 # 施加 Dirichlet 边界
    u = solve_banded((1, 1), ab, b)
    hist[n+1] = u

plt.imshow(hist, aspect="auto", origin="lower",
           extent=[0.0, L, 0.0, T], cmap="inferno")
plt.colorbar(label="u(x,t)")
plt.xlabel("x"); plt.ylabel("t")
plt.suptitle("pdesolve: 1D heat equation (implicit FD)")
plt.show()
"""), "一维 PDE 求解（隐式有限差分）"),

    ("FEniCS", "fenics",
     _t("""
# ---- FEniCS: 有限元 PDE 求解（需安装 FEniCS）----
import numpy as np

try:
    import fenics as fem
    print("FEniCS 可用")
    mesh = fem.UnitSquareMesh(32, 32)
    V = fem.FunctionSpace(mesh, "CG", 1)
    u = fem.TrialFunction(V); v = fem.TestFunction(V)
    f = fem.Constant(mesh, 1.0)
    a = fem.inner(fem.grad(u), fem.grad(v))*fem.dx
    L = f*v*fem.dx
    uh = fem.Function(V)
    fem.solve(a == fem.LagrangeMultiplier(V), L, uh,
              solver_params=dict(solver="petsc4py"))
except ImportError:
    print("FEniCS 未安装，改用同题的 5 点差分格式：")
    import scipy.linalg as sla
    N = 64; h = 1.0/N
    A = (np.diag(-2*np.ones(N)) + np.diag(np.ones(N-1), 1)
         + np.diag(np.ones(N-1), -1))/h**2
    b = np.ones(N)
    u = sla.solve(A, b)
    x = np.linspace(0, 1, N)
    plt.plot(x, u, lw=1.2)
    plt.xlabel("x"); plt.ylabel("u"); plt.grid(True)
    plt.suptitle("-u'' = 1  (5-point FD)")
    plt.show()
"""), "有限元 PDE 求解（FEniCS；未装则差分）"),

    ("Firedrake", "firedrake",
     _t("""
# ---- Firedrake: 有限元 PDE 求解（需安装 Firedrake）----
try:
    from firedrake import *
    mesh = UnitSquareMesh(32, 32)
    V = FunctionSpace(mesh, "CG", 1)
    u = TrialFunction(V); v = TestFunction(V)
    f = Function(V).assign(1.0)
    a = inner(grad(u), grad(v))*dx
    L = f*v*dx
    uh = Function(V)
    solve(a == L, uh, bcs=[])
    print("Firedrake solve done")
except ImportError:
    print("Firedrake 未安装（需 conda install firedrake），"
          "可改用 FEniCS 或有限差分。")
"""), "有限元 PDE（Firedrake，需 conda 安装）"),

    ("Dedalus", "dedalus",
     _t("""
# ---- Dedalus: 谱方法 PDE 求解（需安装 dedalus）----
import numpy as np

try:
    import dedalus.core as dc
    nx, ny = 64, 32
    Lx, Ly = 8.0, 2.0
    grid = dc.CartesianGrid([nx, ny], [Lx, Ly], dtype=np.float64)
    x, y = grid.grids
    fields = dc.Fields(grid, dtype=np.float64)
    theta = fields.create("theta")
    theta.data = 0.01*np.cos(2*np.pi*x/Lx)*np.exp(-((y-1.0)/0.2)**2)
    print("Dedalus 场已初始化, max|theta| =", np.abs(theta.data).max())
except ImportError:
    print("Dedalus 未安装（需 conda install dedalus）；"
          "此处给出等价的谱方法(FFT)热方程演示：")
    Nx, Ny, T = 128, 64, 0.5
    Lx = 2*np.pi
    x = np.linspace(0, Lx, Nx, endpoint=False)
    y = np.linspace(0, 1, Ny)
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = np.sin(X)*np.exp(-((Y-0.5)**2)/0.05)      # 初始扰动
    uhat = np.fft.fft2(u)
    kx = np.fft.fftfreq(Nx, d=Lx/Nx)*2*np.pi
    ky = np.fft.fftfreq(Ny, d=1.0/Ny)*2*np.pi
    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    nsteps, dt = 400, T/400
    for _ in range(nsteps):
        uhat = uhat*np.exp(-0.05*(KX**2+KY**2)*dt)   # 热方程的每步演化
        u = np.real(np.fft.ifft2(uhat))
    plt.imshow(u.T, origin="lower", aspect="auto",
               extent=[0, Lx, 0, 1], cmap="viridis")
    plt.colorbar(label="u(x,y)")
    plt.xlabel("x"); plt.ylabel("y")
    plt.suptitle("spectral heat equation (FFT)")
    plt.show()
"""), "谱方法 PDE（Dedalus，需 conda 安装）"),

    ("Clawpack", "clawpack",
     _t("""
# ---- Clawpack: 守恒律 hyperbolic PDE（需安装 Clawpack）----
try:
    import clawpack
    print("Clawpack", getattr(clawpack, "__version__", "?"), "可用")
except ImportError:
    print("Clawpack 未安装（pip install clawpack）。")
    # 无依赖的等价演示：线性对流方程的迎风格式
    import numpy as np
    u0 = lambda x: np.exp(-50*(x-0.3)**2)
    Nx, T = 400, 1.0
    dx = 1.0/Nx; dt = 0.4*dx
    x = np.arange(Nx)*dx
    u = u0(x); U = [u.copy()]
    for _ in range(int(T/dt)):
        u = u - dt*(np.roll(u, -1) - u)/dx      # 一阶迎风
        U.append(u.copy())
    plt.plot(x, U[0], label="t=0"); plt.plot(x, U[-1], label=f"t={T}")
    plt.xlabel("x"); plt.legend(); plt.grid(True)
    plt.suptitle("1D advection (upwind)")
    plt.show()
"""), "守恒律 hyperbolic PDE（Clawpack；未装则迎风格式）"),

    ("sdcint", "sdeint",
     _t("""
# ---- sdcint: SDE 数值积分（Euler-Maruyama / 需 sdeint 则用其算法）----
import numpy as np

def euler_maruyama(f, g, y0, tgrid, rng=None):
    rng = rng or np.random.default_rng(0)
    y = np.array(y0, float); dt = tgrid[1]-tgrid[0]; sq = np.sqrt(dt)
    out = [y.copy()]
    for t in tgrid[1:]:
        y = y + f(t, y)*dt + g(t, y)*sq*rng.standard_normal(len(y))
        out.append(y.copy())
    return np.array(out)

# dX = a X dt + sigma X dW   (几何布朗运动)
mu, sigma = 0.1, 0.3
f = lambda t, y: mu*y
g = lambda t, y: sigma*y
tg = np.linspace(0, 5, 5001)
paths = np.array([euler_maruyama(f, g, [1.0], tg)[1:, 0] for _ in range(200)])

for k in range(20):                       # 前 20 条样本路径
    plt.plot(tg[1:], paths[k], color="C0", alpha=0.35, lw=0.8)
plt.plot(tg[1:], paths.mean(axis=0), "k", lw=1.6, label="mean of 200 paths")
plt.xlabel("t"); plt.ylabel("X(t)"); plt.legend(); plt.grid(True)
plt.suptitle("Euler-Maruyama SDE")
plt.show()
"""), "随机微分方程 SDE 积分（Euler–Maruyama）"),

    ("torchsde", "torchsde",
     _t("""
# ---- torchsde: GPU/自动微分 SDE（需 pip install torch torchsde）----
try:
    import torch, torchsde
    print("torch", torch.__version__, " torchsde", torchsde.__version__)
except ImportError:
    print("torch / torchsde 未安装；此处用 numpy 给等价实现：")
    import numpy as np
    rng = np.random.default_rng(1)
    dt, n = 0.001, 20000
    mu, sigma = 0.05, 0.4
    X = np.empty(n+1); X[0] = 1.0
    for i in range(n):
        X[i+1] = X[i] + mu*X[i]*dt + sigma*X[i]*np.sqrt(dt)*rng.standard_normal()
    plt.plot(np.arange(n+1)*dt, X, lw=0.7)
    plt.xlabel("t"); plt.ylabel("X"); plt.grid(True)
    plt.suptitle("SDE sample path")
    plt.show()
"""), "深度学习 SDE 求解（torchsde；未装则 numpy）"),

    ("complex_ode", None,
     _t("""
# ---- complex_ode: 复 ODE（非线性薛定谔式）----
# i*psi_t + (1/2)*psi_xx + |psi|^2 psi = 0
import numpy as np
from scipy.integrate import solve_ivp

L = 20.0; Nx = 256; dx = L/Nx
x = np.linspace(-L/2, L/2, Nx)
psi0 = 0.5*np.exp(-x**2/4).astype(complex)

def rhs(t, psi):
    d2 = (np.roll(psi,-1) - 2*psi + np.roll(psi,1))/dx**2
    return -1j*(0.5*d2 + np.abs(psi)**2*psi)

sol = solve_ivp(rhs, (0, 1.0), psi0, method="RK45",
                rtol=1e-8, atol=1e-10, dense_output=True)
tt = np.linspace(0, 1.0, 200)

plt.figure(figsize=(8, 3))
for k in range(len(tt)):
    s = sol.sol(tt[k])
    plt.clf()
    plt.imshow(np.abs(s).reshape(1, -1), aspect="auto",
               extent=[x[0], x[-1], 0, 1], cmap="magma")
    plt.title(f"|psi(x,t)|   t = {tt[k]:.2f}")
plt.xlabel("x"); plt.suptitle("Nonlinear Schrodinger")
plt.show()
"""), "复值 ODE（非线性薛定谔方程）"),

    ("laplace_transform", "sympy",
     _t("""
# ---- laplace_transform: 拉普拉斯变换与反演 ----
import sympy as sp
from sympy.integrals.transforms import laplace_transform, inverse_laplace_transform

t, s = sp.symbols("t s", positive=True)

f = sp.exp(-2*t) + sp.sin(3*t)
F = sp.simplify(laplace_transform(f, t, s, noconds=True))
print("f(t) =", f)
print("F(s) =", F)
print("inv  =", sp.simplify(inverse_laplace_transform(F, s, t, noconds=True)))

# 解线性 ODE: y' + y = 1
y = sp.Function("y")
sol = sp.dsolve(sp.Eq(sp.diff(y(t), t) + y(t), 1), ics={y(0): 0})
print("ODE solution:", sp.simplify(sol))
"""), "拉普拉斯变换与反演（sympy）"),

    ("rosolve", None,
     _t("""
# ---- rosolve: Rosenbrock / Runge-Kutta 求解 stiff ODE ----
# 这里用显式 RK45 对比隐式 Rosenbrock 型单步, 观察刚性问题
import numpy as np

def rosys2(t, y, A):
    # 两步 Rosenbrock 型 (ROS2) 近似: 求解 y' = A y
    k1 = A @ y
    I = np.eye(len(y))
    k2 = np.linalg.solve(I - 0.5*0.1*A, A @ (y + 0.5*0.1*k1))
    return y + 0.1*(k1 + k2)

eps = 1e-3
A = np.array([[-1/eps, 1/eps], [0, -1/eps]])   # 刚性问题
y = np.array([1.0, 1.0])
h = 1e-4
tt = np.arange(0, 5, h)
Y = [y.copy()]
for t in tt[:-1]:
    y = rosys2(t, y, A)
    Y.append(y.copy())
Y = np.array(Y)

plt.semilogy(tt, np.abs(Y[:, 0]), lw=1.2, label="Rosenbrock (ROS2)")
plt.xlabel("t"); plt.ylabel("|y1|"); plt.grid(True); plt.legend()
plt.suptitle("Stiff ODE: Rosenbrock-type stepper")
plt.show()
"""), "刚性问题求解（Rosenbrock 型单步）"),
]


def button_defs():
    """返回按钮定义列表 [(name, module, template, tip), ...]。"""
    return list(_BUTTONS)


def button_state():
    """返回 {按钮名: (是否可用, 说明)}，用于按钮置灰与 tooltip 提示。"""
    out = {}
    for name, mod, _tpl, tip in _BUTTONS:
        if mod is None:
            out[name] = (True, tip + "（纯 Python/内置库实现）")
            continue
        try:
            importlib.import_module(mod)
            out[name] = (True, tip)
        except Exception:
            out[name] = (False, tip + f"（未安装 {mod}，模板内已给替代实现）")
    return out


__all__ = ["PySession", "run_code", "button_defs", "button_state"]
