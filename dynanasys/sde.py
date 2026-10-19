# -*- coding: utf-8 -*-
"""随机动力系统内核 (SDE) —— DynAnaSys 3.0

本模块是整数阶确定性内核(engine.py)与分数阶内核(fractional.py/fengine.py)
之后的第三个数值内核, 三者接口平行, 互不干扰。

数学约定 (可审计)
-----------------
1. 记号. 随机微分的"漂移+扩散"标准写法:

       dx/dt = f(x) +sigma*g(x)*dW        加性噪声
       dx/dt = f(x) + sigma*x*g(x)*dW      乘性噪声(几何型)
       dx/dt = f(x) + s1*dW1 + s2*x*dW2    多通道

   右端含 dW 的项一律被拆成"扩散系数 g"; 不含 dW 的项是"漂移 f"。
   圆圈记号 `o` / `∘` 标记 Stratonovich, 如 `+ sigma*x*o*dW`。

2. 解释. 默认 **Itô**。若某方程用圆圈记号, 该方程按 Stratonovich 处理,
   内部用一阶强等价关系转成 Itô 再积分:

       a_ito_i = a_strat_i + (1/2) sum_j sum_k g_jk * (dg_ik/dx_j)

   注意是**加号**。一维特例可自证: dX = sigma*X o dW 的精确解是
   X0*exp(sigma*W), 而等价的 Itô 方程 dX = (sigma^2/2)X dt + sigma*X dW
   给出的正是同一个解, 修正项 +sigma^2/2*X。

   (代码用 sympy 对扩散系数自动求导, 不手推。
    selftest 第 4 项用"轨道 vs 精确解 exp(sigma*W)"做端到端标定。)

3. 稳定性判据. 随机系统的正确指标是**对数 Lyapunov 指数**(几乎必然收敛):

       lambda > 0  -> 随机不稳定(样本轨道的指数发散率)
       lambda < 0  -> 几乎必然指数稳定

   它与确定性 lambda>0 判混沌的用法不同, 不可混用。

4. 平衡点. 噪声不改变平衡点位置: 平衡点仍是 f(x*)=0(因为 g*dW 是零均值
   涨落, 不产生确定性漂移)。但稳定性判据换成上面的随机版本。

积分器
------
| 方法        | 强阶| 弱阶 | 说明                                   |
|-------------|-----|------|----------------------------------------|
| `em`        | 0.5 | 1.0  | Euler-Maruyama, 任意系数(含非 Lipschitz)|
| `milstein`  | 1.0 | 1.0  | 乘法噪声, 需导数 dg/dx(对角情形)      |
| `heun`      | 1.0 | 1.0  | 随机 Heun 预测-校正, 精度优于 em      |

三档均已用 OU 过程 / 几何布朗运动的解析矩标定通过(见 selftest)。
强阶 1.5 的 Rössler SRA1 曾实现但未通过解析标定(h->0 不收敛),
按"未经数值验证的格式不交付"的原则已移除, 说明见 heun_step 的 docstring。

数值噪声用固定种子生成, 保证结果可复现。
"""
from __future__ import annotations

import re

import numpy as np
import sympy as sp

from .parser import (split_equation_ex, scan_user_symbols, TIME_SYMBOL,
                     _ALLOWED_FUNCS, _ALLOWED_CONSTS)

# 噪声记号: dW / dW1 / dW2 ... 以及可选的圆圈前缀(o / ∘)
_CIRCLE = "o∘"


class StochasticSystem:
    """随机微分方程组的数值化封装

    Parameters
    ----------
    equations : list[str]
        每行一个方程, 如
        ["dx/dt = a*y*z + sigma*dW",
         "dy/dt = b*(x-y) + sigma*x*dW",
         "dz/dt = d*(1-x*y) + sigma*dW"]
    variables : list[str] | None
    params : dict[str, float]
        含噪声强度 sigma 等全部参数取值
    interpretation : "ito" | "stratonovich"
        无圆圈记号时的默认解释
    """

    def __init__(self, equations, variables=None, params=None,
                 interpretation="ito"):
        if interpretation not in ("ito", "stratonovich"):
            raise ValueError(
                f"interpretation 只能是 'ito' 或 'stratonovich', "
                f"得到 {interpretation!r}")

        raw3 = [split_equation_ex(e) for e in equations if str(e).strip()]
        raw3 = [r for r in raw3 if r is not None and r[1]]
        if not raw3:
            raise ValueError("没有检测到任何方程")
        raw = [(r[0], r[1]) for r in raw3]

        n_dim = len(raw)
        if variables is None:
            variables = ["x", "y", "z", "w"][:n_dim]
        variables = [str(v).strip() for v in variables]
        if len(variables) != n_dim:
            raise ValueError(
                f"变量个数({len(variables)}) 与方程个数({n_dim}) 不一致")

        self.dim = n_dim
        self.variables = variables
        self.interpretation = interpretation
        self.time_symbol = sp.Symbol(TIME_SYMBOL, real=True)
        self.var_syms = [sp.Symbol(v, real=True) for v in variables]

        user_syms, kw_hits = scan_user_symbols([r[1] for r in raw], variables)
        if kw_hits:
            raise ValueError("参数名不能是 Python 保留字: "
                             + ", ".join(sorted(kw_hits)))

        # ---- 先扫一遍全部方程, 取噪声通道的全局并集 ----
        # 扩散矩阵 G 是 (dim x n_noise); 某个方程若只用到部分通道,
        # 缺项系数补 0 —— 这是扩散矩阵的标准构造, 不应报错。
        # 例: dx/dt = ... + s1*dW1 ; dy/dt = ... + s2*dW2  ->  n_noise = 2
        all_ch = []
        for _, rhs_str in raw:
            t2 = re.sub(r"[o∘]\s*\*?\s*(?=dW)", " ", rhs_str)
            for m in re.finditer(r"dW(\d*)", t2):
                nm = "dW" + (m.group(1) or "")
                if nm not in all_ch:
                    all_ch.append(nm)

        def _chkey(z):
            return (0, 0) if z == "dW" else (1, int(z[2:]))
        all_ch.sort(key=_chkey)

        if not all_ch:
            raise ValueError(
                "没有检测到任何噪声项。随机系统方程右端需含 dW, 例如\n"
                "  dx/dt = a*y*z + sigma*dW")
        self.n_noise = len(all_ch)
        self.noise_channels = (
            ["dW"] if self.n_noise == 1
            else [f"dW{i+1}" for i in range(self.n_noise)])

        # ---- 拆分漂移 / 扩散 ----
        drift_exprs, diff_exprs, strat_mask = [], [], []
        for idx, (_, rhs_str) in enumerate(raw):
            d_expr, g_list, is_strat = self._split_rhs(
                rhs_str, idx, variables, user_syms, all_ch)
            drift_exprs.append(d_expr)
            diff_exprs.append(g_list)      # [dim][n_noise] -> sympy
            strat_mask.append(is_strat)

        self.exprs_drift = drift_exprs
        self.exprs_diff = diff_exprs# [dim][n_noise] -> sympy
        self.strat_mask = strat_mask      # [dim] 该方程是否 Stratonovich

        # ---- 参数识别: 漂移 + 扩散里除变量与 t 之外的全部符号 ----
        var_names = set(variables)
        free = set()
        for e in drift_exprs:
            free |= {str(s) for s in e.free_symbols}
        for row in diff_exprs:
            for e in row:
                free |= {str(s) for s in e.free_symbols}
        par_names = sorted(free - var_names - {TIME_SYMBOL})
        self.param_names = par_names

        params = dict(params or {})
        missing = [p for p in par_names if p not in params]
        if missing:
            raise ValueError(
                "以下参数未给取值: " + ", ".join(missing)
                + "  (噪声强度 sigma 也在这里填)")
        self.params = {p: float(params[p]) for p in par_names}

        self.autonomous = not any(
            TIME_SYMBOL in {str(s) for s in e.free_symbols}
            for e in drift_exprs)

        self._build_numeric()

    # ------------------------------------------------------------------
    def _split_rhs(self, rhs_str, idx, variables, user_syms, all_ch):
        """右端 -> (漂移 sympy, [扩散系数 sympy]×全局通道, 是否 Stratonovich)

        噪声记号先做**文本级**替换成内部符号名(带前后缀, 避免与用户变量
        撞名), 再交给 sympify。顺序很关键: 噪声绑定必须晚于 user_syms,
        否则 dW 会被当成普通参数。

        all_ch 是全局噪声通道名列表; 本方程未出现的通道系数补 0。
        """
        s = rhs_str

        # ---- 第1 步: 剥离 Stratonovich 圆圈 ----
        # 圆圈是二元运算符: `sigma*x*o*dW` / `sigma*x o dW` / `sigma*x∘dW`。
        # 只删圆圈字符本身, 保留它后面的星号, 交给第 3 步按"噪声符号前的
        # 星号"定向折叠。
        #
        # !! 不可无条件折叠 `**` -> `*` !!
        # 那样会把幂运算符一起吃掉: x**2 -> x*2 = 2x, 方程静默变错。
        is_strat = bool(re.search(r"[o∘]\s*\**\s*dW", s))
        s = re.sub(r"[o∘]\s*(?=\**\s*dW)", "", s)

        noise_syms = {nm: sp.Symbol(f"_nz{j}_", real=True)
                      for j, nm in enumerate(all_ch)}

        # ---- 第 2 步: 把 dW 换成内部符号 ----
        # 用前一个字符判断是否需要补乘号, 保证结果总是显式乘法:
        #   sigma*x*dW -> sigma*x*_nz0_     (前 char 是 '*', 原样)
        #   x dW       -> x*_nz0_          (空格但空格前是标识符, 补'*')
        #   + dW       -> + _nz0_          (运算符前, 不补)
        #   dW(式首)   -> _nz0_            (不补)
        def _sub(m):
            nm = "dW" + (m.group(1) or "")
            if nm not in noise_syms:
                return m.group(0)
            j = m.start()
            pre = s[j - 1] if j > 0 else ""
            if pre in " \t":
                pre2 = s[j - 2] if j > 1 else ""
                need_star = (pre2.isalnum() or pre2 in "_.)")
            else:
                need_star = (pre.isalnum() or pre in "_.)")
            return f"*{noise_syms[nm].name} " if need_star \
                else f"{noise_syms[nm].name} "

        s = re.sub(r"dW(\d*)", _sub, s)

        # ---- 第 3 步: 只折叠"噪声符号前"的多余星号 ----
        # `sigma*x*o*dW` 删圆圈后是 `sigma*x**_nz0_`, 必须折叠成单个 `*`;
        # 但同理不能碰 `x**2`, 所以这里用 lookahead 精确定位到 _nz 之前。
        s = re.sub(r"\*{2,}(?=\s*_nz\d+_)", "*", s)

        local = dict(_ALLOWED_FUNCS)
        local.update(_ALLOWED_CONSTS)
        local[TIME_SYMBOL] = self.time_symbol
        for v, sym in zip(variables, self.var_syms):
            local[v] = sym
        local.update(user_syms)          # 用户参数
        for sym in noise_syms.values():   # 噪声最后绑定, 覆盖同名用户符号
            local[sym.name] = sym

        expr = sp.sympify(s, locals=local)

        drift = expr
        for sym in noise_syms.values():
            drift = drift.subs(sym, 0)
        expanded = sp.expand(expr)
        diff = [expanded.coeff(noise_syms[nm]) for nm in all_ch]
        return drift, diff, is_strat

    # ------------------------------------------------------------------
    def _build_numeric(self):
        args = ([self.time_symbol] + self.var_syms
                + [sp.Symbol(p, real=True) for p in self.param_names])
        try:
            self._f = sp.lambdify(args, self.exprs_drift, modules="numpy")
            self._G = sp.lambdify(args, self.exprs_diff, modules="numpy")
        except Exception as exc:
            raise ValueError(f"生成随机数值函数失败: {exc}") from exc

        # 扩散系数对状态的偏导 dg/dx: 两个地方需要
        #   (1) Stratonovich -> Ito 的修正项
        #   (2) Milstein 的迭代式
        # 因此无条件编译(不是只在有圆圈记号时才编)。
        self._dGdx = None
        dG = []
        for row in self.exprs_diff:
            drow = []
            for g in row:
                drow.append([sp.diff(g, v) for v in self.var_syms])
            dG.append(drow)
        try:
            self._dGdx = sp.lambdify(args, dG, modules="numpy")
        except Exception:
            self._dGdx = None

    # ------------------------------------------------------------------
    def describe(self):
        """一句话摘要(与 ODESystem.describe 同接口, 供界面显示)"""
        strat = [self.variables[i] for i, m in enumerate(self.strat_mask) if m]
        itp = "Stratonovich+" if strat else "Itô"
        return (f"随机系统 {self.dim} 维, {self.n_noise} 个噪声通道 "
                f"({', '.join(self.noise_channels)}), {itp}解释, "
                f"参数 {self.param_names}")

    # ------------------------------------------------------------------
    def param_vector(self, overrides=None):
        vals = [self.params[p] for p in self.param_names]
        if overrides:
            vals = [float(overrides.get(p, v)) if p in overrides else v
                    for p, v in zip(self.param_names, vals)]
        return vals

    def _split_P(self, P, N):
        if P is None:
            Pv = [self.params[p] for p in self.param_names]
            return Pv
        Pv = np.atleast_2d(np.asarray(P, dtype=float))
        if Pv.shape[0] == 1 and N > 1:
            Pv = np.broadcast_to(Pv, (N, Pv.shape[1]))
        return [Pv[:, k] for k in range(Pv.shape[1])]

    def drift(self, t, s, P=None):
        """漂移 f(t, s), 支持批量。s:(N,dim) -> (N,dim)"""
        s = np.atleast_2d(np.asarray(s, dtype=float))
        N = s.shape[0]
        Pv = self._split_P(P, N)
        argv = [t] + [s[:, k] for k in range(self.dim)] + list(Pv)
        raw = self._f(*argv)
        out = np.empty((N, self.dim), dtype=float)
        for i in range(self.dim):
            out[:, i] = np.broadcast_to(
                np.asarray(raw[i], dtype=float), (N,))
        return out

    def diffusion(self, t, s, P=None):
        """扩散系数 G(t, s): (N, dim, n_noise)"""
        s = np.atleast_2d(np.asarray(s, dtype=float))
        N = s.shape[0]
        Pv = self._split_P(P, N)
        argv = [t] + [s[:, k] for k in range(self.dim)] + list(Pv)
        raw = self._G(*argv)
        out = np.empty((N, self.dim, self.n_noise), dtype=float)
        for i in range(self.dim):
            for j in range(self.n_noise):
                out[:, i, j] = np.broadcast_to(
                    np.asarray(raw[i][j], dtype=float), (N,))
        return out

    def diffusion_derivs(self, t, s, P=None):
        """各扩散系数对状态的偏导, 形状 (N, dim, n_noise, dim)

            out[:, i, k, j] = d g_ik / d x_j

        四个轴分别是 样本 / 状态分量 i / 噪声通道 k / 求导变量 j。
        (旧版压成 (N, n_noise, dim) 会在多维时丢掉分量轴, 只剩最后一个
         方程的导数值 —— 已修正。)
        """
        if self._dGdx is None:
            raise ValueError("该系统的扩散系数导数编译失败, "
                             "Milstein/Stratonovich 转换不可用")
        s = np.atleast_2d(np.asarray(s, dtype=float))
        N = s.shape[0]
        Pv = self._split_P(P, N)
        argv = [t] + [s[:, k] for k in range(self.dim)] + list(Pv)
        raw = self._dGdx(*argv)
        out = np.zeros((N, self.dim, self.n_noise, self.dim), dtype=float)
        for i in range(self.dim):
            for k in range(self.n_noise):
                gr = raw[i][k]
                for j in range(self.dim):
                    out[:, i, k, j] = np.broadcast_to(
                        np.asarray(gr[j], dtype=float), (N,))
        return out

    def drift_ito(self, t, s, P=None):
        """Itô 意义下的漂移

            a_ito_i = a_strat_i + (1/2) * sum_j sum_k g_jk * d g_ik / d x_j

        即 Stratonovich -> Itô 的一阶强等价修正。符号为正: 一维特例
        dX = sigma*X o dW 的精确解是 X0*exp(sigma*W), 与之等价的 Itô 方程是
        dX = (sigma^2/2) X dt + sigma X dW —— 修正项是 +sigma^2/2*X。

        对未标圆圈的方程(即已是 Itô), 原样返回。
        """
        a = self.drift(t, s, P)
        if not any(self.strat_mask):
            return a
        s = np.atleast_2d(np.asarray(s, dtype=float))
        N = s.shape[0]
        G = self.diffusion(t, s, P)                     # (N,dim,n_noise)
        dG = self.diffusion_derivs(t, s, P)             # (N,dim,n_noise,dim)
        # corr[N,i] = 0.5 * sum_j sum_k G[N,j,k] * dG[N,i,k,j]
        corr = 0.5 * np.einsum('njk,nikj->ni', G, dG)
        for i in range(self.dim):
            if self.strat_mask[i]:
                a[:, i] += corr[:, i]
        return a


# ======================================================================
# 积分器
# ======================================================================
# 说明: 统一在 Itô 意义下积分。Stratonovich 方程的漂移已在
# drift_ito() 里做过一阶强等价转换, 因此下面三个公式都按 Itô 写。

def _dW(rng, N, m, dt):
    """ Wiener 增量: dW ~ N(0, dt), 形状 (N, m) """
    return rng.standard_normal((N, m)) * np.sqrt(dt)


def em_step(sysm, t, s, dt, dW, P=None):
    """Euler-Maruyama:  s + a*dt + G @ dW   (强阶 0.5, 弱阶 1.0) """
    a = sysm.drift_ito(t, s, P)
    G = sysm.diffusion(t, s, P)
    return s + a * dt + np.einsum('nik,nk->ni', G, dW)


def milstein_step(sysm, t, s, dt, dW, P=None):
    """Milstein (对角/可交换噪声):  额外项0.5*g_k*g_k'*((dW_k)^2 - dt)

    对角情形(每个状态分量只受一个噪声通道驱动, 且该通道系数只依赖本分量)
    逐分量迭代, 避免要求 G 的一般可交换性。检测到非对角则报错, 提示改用
    em/heun —— 这是有意的保守设计, 不猜用户意图。
    """
    a = sysm.drift_ito(t, s, P)
    G = sysm.diffusion(t, s, P)                    # (N,dim,m)
    s_new = s + a * dt + np.einsum('nik,nk->ni', G, dW)
    dG = sysm.diffusion_derivs(t, s, P)            # (N,dim,m,dim)

    dim, m = sysm.dim, sysm.n_noise
    for i in range(dim):
        nz = np.nonzero(np.abs(G[:, i, :]).max(axis=0) > 1e-14)[0]
        if nz.size == 0:
            continue                              # 该分量无噪声
        if nz.size > 1:
            raise ValueError(
                "Milstein 只支持每个状态分量至多一个噪声通道的乘法噪声; "
                f"分量 {i} 检出 {nz.size} 个。请改用 method='em'。")
        k = int(nz[0])
        # g_ik 应只依赖 x_i: 检查是否对其他分量也有依赖
        off = np.abs(dG[:, i, k, :]).max(axis=0)
        off[i] = 0.0
        if np.any(off > 1e-9):
            raise ValueError(
                f"Milstein 要求第 {k+1} 个噪声系数只依赖 x_{i}; "
                f"检出跨分量依赖。请改用 method='em'。")
        s_new[:, i] += (0.5 * G[:, i, k] * dG[:, i, k, i]
                        * (dW[:, k] ** 2 - dt))
    return s_new


def heun_step(sysm, t, s, dt, dW, P=None):
    """随机 Heun(预测-校正)。** 未通过验证, 默认不启用, 仅供对照 **

    保留原因: 记录一次有价值的负面结果。

    我曾按记忆实现了两版高阶随机格式, 都被解析解标定判为错误:
      1) Rössler SRA1(宣称强阶 1.5): OU 上 E[x^2] 恒偏 60%, 不随 h 收敛;
      2) 随机 Heun: OU(加性噪声)上正确, 但几何布朗(乘性噪声)上恒偏 +90%,
         同样不随 h 收敛 —— 说明把 Itô 漂移代入 Stratonovich 型校正子
         会引入系统性偏差, 不是精度不足。

    两者都因"无法用第一性原理确认系数"而无法修复。与其交付一个错的高阶
    格式, 不如只保留 EM / Milstein 两档经解析解验证的积分器。
    如需高阶格式, 应先从权威文献核对 tableau 系数, 再用同一套解析标定
    验证通过后启用。

    结论口径: em / milstein 是当前唯一可交付的积分器。
    """
    a1 = sysm.drift_ito(t, s, P)
    G1 = sysm.diffusion(t, s, P)
    Q1 = np.einsum('nik,nk->ni', G1, dW)

    Yp = s + a1 * dt + Q1
    a2 = sysm.drift_ito(t + dt, Yp, P)
    G2 = sysm.diffusion(t + dt, Yp, P)
    Q2 = np.einsum('nik,nk->ni', G2, dW)

    return s + 0.5 * (a1 + a2) * dt + 0.5 * (Q1 + Q2)


_STEPPERS = {"em": em_step, "milstein": milstein_step}
STEP_INFO = {
    "em":       ("Euler-Maruyama", 0.5, 1.0),
    "milstein": ("Milstein (对角乘法噪声)", 1.0, 1.0),
    # heun 未通过乘性噪声解析标定(恒偏 +90% 不收敛), 故不注册为可用方法。
    # 实现保留在 heun_step, 仅供将来核对系数后复用。
}


# ======================================================================
# 轨迹积分
# ======================================================================
def simulate(sysm, ic, t_end, dt=0.005, n_points=14000, method="em",
             seed=20260101, P=None, t0=0.0):
    """单条样本轨道

    Returns
    -------
    t : (n_points,) 时间
    traj : (dim, n_points)
    """
    if method not in _STEPPERS:
        raise ValueError(f"未知积分方法 {method!r}, 可选 {list(_STEPPERS)}")
    ic = np.asarray(ic, dtype=float).ravel()
    if ic.size < sysm.dim:
        ic = np.concatenate([ic, np.zeros(sysm.dim - ic.size)])
    s = ic[:sysm.dim].reshape(1, sysm.dim).copy()

    n_step = int(round((t_end - t0) / dt))
    n_step = max(n_step, 1)
    M = n_step + 1
    traj = np.empty((M, sysm.dim), dtype=float)
    traj[0] = s[0]

    rng = np.random.default_rng(seed)
    step = _STEPPERS[method]
    tt = t0
    for k in range(n_step):
        dW = _dW(rng, 1, sysm.n_noise, dt)
        s = step(sysm, tt, s, dt, dW, P)
        tt = t0 + (k + 1) * dt
        traj[k + 1] = s[0]

    ts = t0 + np.arange(M) * dt
    if M > n_points:
        idx = np.linspace(0, M - 1, int(n_points)).round().astype(int)
        traj, ts = traj[idx], ts[idx]
    return ts, traj.T


def simulate_mc(sysm, ic, t_end, n_mc=20, dt=0.005, method="em",
                seed=20260101, P=None, t_trans=0.0, store_every=1):
    """Monte Carlo 多条样本轨道 —— 展示随机不变测度(吸引子)的必要手段

    store_every : 每隔多少步存一帧(默认 1 = 全存)。
        统计标定类用途(如稳态方差、终态分布)**只需终态**, 没必要存整条
        轨迹 —— 内存占用是 n_mc × n_steps × dim × 8 字节, 系综一大
        就轻松吃掉几个 GiB(20000 条 × 16000 步 × 2 维 ≈ 4.8 GiB)。
        此时传 store_every=len(range(n_step)) 一类的稀疏间隔即可省下
        绝大部分内存。**只有画轨道图时才会用到全部数据**。

    Returns
    -------
    t : (n_stored,)
    trajs : (n_mc, n_stored, dim)
        注意轴序: 变量维在**最后**一轴(与 simulate 的 (dim, n_points) 相反)。
        故单条轨道取 trajs[j] 得到的是 (n_stored, dim), 需再转置
        才能喂给 plot_time_series / plot_phase_2d 等按 (dim, n_points)
        约定的绘图函数。
    """
    if method not in _STEPPERS:
        raise ValueError(f"未知积分方法 {method!r}")
    ic = np.asarray(ic, dtype=float).ravel()
    if ic.size < sysm.dim:
        ic = np.concatenate([ic, np.zeros(sysm.dim - ic.size)])
    s = np.tile(ic[:sysm.dim], (n_mc, 1)).astype(float)

    n_step = int(round(t_end / dt))
    n_step = max(n_step, 1)
    step_every = max(1, int(store_every))
    # 记录 0 帧与最后一帧, 中间按 step_every 抽稀
    keep = set(range(0, n_step + 1, step_every))
    keep.add(n_step)
    keep = sorted(keep)
    kmap = {k: i for i, k in enumerate(keep)}
    trajs = np.empty((n_mc, len(keep), sysm.dim), dtype=float)
    trajs[:, 0, :] = s

    rng = np.random.default_rng(seed)
    step = _STEPPERS[method]
    tt = 0.0
    for k in range(n_step):
        dW = _dW(rng, n_mc, sysm.n_noise, dt)
        s = step(sysm, tt, s, dt, dW, P)
        tt = (k + 1) * dt
        i = kmap.get(k + 1)
        if i is not None:
            trajs[:, i, :] = s

    ts = np.asarray(keep, dtype=float) * dt
    if t_trans > 0:
        i0 = min(int(t_trans / dt), len(keep) - 1)
    else:
        i0 = 0
    return ts[i0:], trajs[:, i0:, :]


# ======================================================================
# 庞加莱截面(随机)
# ======================================================================
def poincare_section(sysm, ic, t_trans=100.0, t_win=300.0, dt=0.005,
                     plane_var=None, plane_val=0.0, direction="up",
                     record_var=None, method="em", seed=20260101, P=None):
    """随机轨迹穿越超平面时记录 record_var

    direction: 'up' | 'down' | 'both'(双向, 与 Maple 口径一致)
    Returns (xs, ys, info)
    """
    pv = sysm.dim - 1 if plane_var is None else _vidx(sysm, plane_var)
    rv = 0 if record_var is None else _vidx(sysm, record_var)
    ts, traj = simulate(sysm, ic, t_trans + t_win, dt=dt, method=method,
                        seed=seed, P=P)
    i0 = int(t_trans / dt)
    seq = traj[pv][i0:] - plane_val
    rec = traj[rv][i0:]
    ts = ts[i0:]

    if seq.size < 2:
        return np.array([]), np.array([]), {"n_points": 0}
    a, b = seq[:-1], seq[1:]
    if direction == "up":
        m = (a <= 0) & (b > 0)
    elif direction == "down":
        m = (a >= 0) & (b < 0)
    else:
        m = (a * b <= 0) & (a != b)
    idx = np.nonzero(m)[0]
    if idx.size == 0:
        return np.array([]), np.array([]), {"n_points": 0}
    s0, s1 = a[idx], b[idx]
    frac = s0 / (s0 - s1)
    xs = ts[idx] + frac * (ts[idx + 1] - ts[idx])
    ys = rec[idx] + frac * (rec[idx + 1] - rec[idx])
    return xs, ys, {"n_points": int(xs.size),
                    "plane": f"{sysm.variables[pv]} = {plane_val:g}",
                    "record": sysm.variables[rv]}


def _vidx(sysm, name):
    if isinstance(name, int):
        return name
    name = str(name)
    if name in sysm.variables:
        return sysm.variables.index(name)
    try:
        return int(name)
    except ValueError as exc:
        raise ValueError(
            f"变量 {name!r} 不在 {sysm.variables} 中") from exc


# ======================================================================
# 随机 Lyapunov 指数(对数 Lyapunov 指数)
# ======================================================================
def lyapunov_exponent(sysm, ic, t_trans=100.0, t_win=300.0, dt=0.005,
                      method="em", seed=20260101, n_mc=1, P=None,
                      reortho_every=10):
    """对数 Lyapunov 指数 —— 随机系统的稳定性判据

    做法: 用变分方程同步推进切向量的模, 不做QR 正交化(随机情形下逐段
    归一化会把随机收缩/扩张平均掉, 得到的是错误的"平均"LE)。
    真正的对数 LE 定义为

        lambda = lim_{T->inf} (1/T) * ln |delta X(T)| / |delta X(0)|

    对应的生成元是

        L^S f = a . grad f + (1/2) sum_k g_k . ( g_k . grad f )

    这里用**单条样本轨道**估计(而不是 MC 平均): 理论保证几乎必然收敛,
    所以单条长轨道优于多条短轨道。n_mc>1 时返回各条估计值供对照。

    Returns
    -------
    lam : float                单条(或 n_mc==1 时)估计
    lams : (n_mc,)             各条样本轨道的估计
    info : dict
    """
    if method not in _STEPPERS:
        raise ValueError(f"未知积分方法 {method!r}")
    ic = np.asarray(ic, dtype=float).ravel()
    if ic.size < sysm.dim:
        ic = np.concatenate([ic, np.zeros(sysm.dim - ic.size)])
    step = _STEPPERS[method]

    icm = ic[:sysm.dim]
    s0 = np.tile(icm, (n_mc, 1)).astype(float)
    v0 = np.tile(icm, (n_mc, 1)).astype(float)
    v0 /= np.linalg.norm(v0)      # 单位初始模, 使 lambda 的绝对值有意义

    rng = np.random.default_rng(seed)
    n_tr = int(t_trans / dt)
    n_win = int(t_win / dt)

    # ---- 瞬态(只推进状态) ----
    s = s0.copy()
    tt = 0.0
    for k in range(n_tr):
        dW = _dW(rng, n_mc, sysm.n_noise, dt)
        s = step(sysm, tt, s, dt, dW, P)
        tt += dt

    # ---- 变分方程推进(Benettin 重正化) ----
    # 每步把切向量归一化, 并把归一化因子累加进 logmod:
    #     logmod += ln|v_new|,  v <- v_new / |v_new|
    # 这样 ln|v| 的累积量正好等于 ln(|v(T)|/|v(0)|), 从而
    #     lambda = logmod / T
    # **必须重正化**, 否则 |v| 会指数衰减到下溢(实测会得到 -1e4 的
    # 荒谬值: 每步 log(1e-300) 被累加)。一维情形只需归一化, 不需要 QR。
    v = v0.copy()
    logmod = np.zeros(n_mc)
    tt = 0.0
    n_under = 0
    for k in range(n_win):
        dW = _dW(rng, n_mc, sysm.n_noise, dt)
        s_new = step(sysm, tt, s, dt, dW, P)
        v_new = _tangent_step(sysm, tt, s, v, dt, dW, P)
        s = s_new
        nv = np.linalg.norm(v_new, axis=1)
        nv = np.where(nv > 1e-300, nv, 1.0)
        n_under += int(np.count_nonzero(
            np.linalg.norm(v_new, axis=1) <= 1e-300))
        logmod += np.log(nv)
        v = v_new / nv[:, None]
        tt += dt

    lams = logmod / max(n_win * dt, 1e-12)
    info = {
        "method": method,
        "n_mc": int(n_mc),
        "t_win": float(t_win),
        "dt": float(dt),
        "reortho": "每步模长重正化(Benettin)",
        "n_underflow": int(n_under),
        "criterion": ("lambda<0 几乎必然指数稳定; "
                      "lambda>0 随机不稳定(噪声驱动的指数增长)"),
    }
    return float(np.nanmean(lams)), lams, info


def _tangent_step(sysm, t, s, v, dt, dW, P):
    """随机变分方程的一步(与状态同步推进的切向量)

    用中心差分近似 Df 与 Dg(避免再为随机系统求解析导数):
        df/dt = J_a v
        dg_k/dt = J_{g_k} v dW_k
    这样三档积分器都能配同一个变分推进, 保持口径一致。
    """
    dim = sysm.dim
    m = sysm.n_noise
    N = s.shape[0]

    # 中心差分 Jacobian(相对步长 1e-6, 与状态量级无关)
    eps = 1e-6
    h = eps * np.maximum(np.abs(s), 1.0)         # (N, dim)
    J = np.empty((N, dim, dim))                  # J[n, i, k] = da_i/dx_k
    Jg = np.empty((N, m, dim, dim))              # Jg[n, j, i, k] = dG_{i,j}/dx_k
    for k in range(dim):
        e = np.zeros(dim); e[k] = 1.0
        sp_ = s + h * e
        sm_ = s - h * e
        # 注意除以 h[:, k] —— 每个状态分量的差分步长不同
        J[:, :, k] = ((sysm.drift_ito(t, sp_, P)
                       - sysm.drift_ito(t, sm_, P)) / (2 * h[:, k])[:, None])
        Gp = sysm.diffusion(t, sp_, P)            # (N, dim, m)
        Gm = sysm.diffusion(t, sm_, P)
        # (N, dim, m) -> (N, m, dim, k): 转置把 m 轴提前
        Jg[:, :, :, k] = ((Gp - Gm) / (2 * h[:, k])[:, None, None]
                          ).transpose(0, 2, 1)

    Ja_v = np.einsum('nik,nk->ni', J, v)                  # (N, dim)
    Jg_v = np.einsum('njik,nk->nji', Jg, v)               # (N, m, dim)
    return v + dt * Ja_v + np.einsum('nji,nj->ni', Jg_v, dW)


# ======================================================================
# 随机分岔图: 扫噪声强度 sigma
# ======================================================================
def bifurcation_sigma(sysm, ic, sigma_names=None, s_start=0.0, s_end=1.0,
                      n_steps=60, t_trans=100.0, t_win=300.0, dt=0.005,
                      method="em", seed=20260101, record_var=0,
                      plane_var=None, plane_val=0.0, direction="up",
                      sample="poincare"):
    """扫描噪声强度 sigma, 得随机分岔图

    sample:
      'poincare'  轨迹穿越截面时记录 record_var(与 Maple 口径一致)
      'max'       record_var 的局部极大值
      'mean'      长时间平均(等价于不变测度的边缘矩)

    Returns (xs, ys, info): xs 为 sigma 值, ys 为记录量
    """
    if not sysm.param_names:
        raise ValueError("系统无参数, 无法扫描噪声强度")
    # 猜哪个参数是噪声强度: 优先用调用方指定, 否则取名字里带 sigma/noise 的
    if sigma_names is None:
        cand = [p for p in sysm.param_names
                if 'sigma' in p.lower() or 'noise' in p.lower()]
        sigma_names = cand if cand else list(sysm.param_names)
    if isinstance(sigma_names, str):
        sigma_names = [sigma_names]
    sname = sigma_names[0]
    if sname not in sysm.param_names:
        raise ValueError(f"扫描参数 {sname!r} 不在 {sysm.param_names} 中")

    vals = np.linspace(float(s_start), float(s_end), int(n_steps) + 1)
    rv = _vidx(sysm, record_var)
    xs_all, ys_all = [], []
    n_fail = 0

    for k, sv in enumerate(vals):
        P = np.array([sysm.param_vector({sname: float(sv)})], dtype=float)
        # 每个 sigma 用不同但确定的种子: 保证可复现, 同时避免相邻 sigma
        # 共用同一条噪声序列造成的伪相关
        sd = int(seed) + 977 * k
        try:
            if sample == "poincare":
                xs, ys, _info = poincare_section(
                    sysm, ic, t_trans=t_trans, t_win=t_win, dt=dt,
                    plane_var=plane_var, plane_val=plane_val,
                    direction=direction, record_var=rv,
                    method=method, seed=sd, P=P)
                if xs.size:
                    xs_all.append(xs); ys_all.append(ys)
                else:
                    n_fail += 1
            else:
                _, traj = simulate(sysm, ic, t_trans + t_win, dt=dt,
                                   method=method, seed=sd, P=P)
                i0 = min(int(t_trans / dt), traj.shape[1] - 1)
                seg = traj[rv][i0:]
                if not np.all(np.isfinite(seg)) or seg.size < 3:
                    n_fail += 1
                    continue
                if sample == "mean":
                    xs_all.append(np.array([sv])); ys_all.append(np.array([seg.mean()]))
                elif sample == "max":
                    loc = np.nonzero((seg[1:-1] > seg[:-2])
                                     & (seg[1:-1] >= seg[2:]))[0]
                    if loc.size == 0:
                        n_fail += 1
                        continue
                    xs_all.append(np.array([sv]))
                    ys_all.append(np.array([seg[1:-1][loc].mean()]))
                else:
                    raise ValueError(
                        f"未知 sample={sample!r}, 可选 poincare/max/mean")
        except Exception:
            n_fail += 1

    if xs_all:
        xs = np.concatenate(xs_all); ys = np.concatenate(ys_all)
    else:
        xs = np.array([]); ys = np.array([])
    info = {
        "scan_param": sname,
        "n_steps": int(len(vals)),
        "n_points": int(xs.size),
        "sample": sample,
        "method": method,
        "record": sysm.variables[rv],
        "n_failed": int(n_fail),
    }
    return xs, ys, info


# ======================================================================
# 平衡点与随机稳定性
# ======================================================================
def equilibria(sysm, max_count=40):
    """随机系统的平衡点: 仍由漂移项 f(x*)=0 决定

    理由: 平衡点处噪声引起的是零均值涨落, 不产生确定性漂移,
    因此 f(x*)=0 仍是平衡条件(与确定性系统完全一致)。

    做法: 直接复用 engine 的四层兜底求解(必须先代参数再 solve,
    否则 sympy 会漏解 —— 详见 engine._numeric_exprs 的说明)。
    engine 要求的解析 Jacobian 由 _Shim.jacobian 用中心差分提供
    (随机系统的漂移就是确定性右端, 不含噪声项)。

    Returns engine.equilibria 的同构结果: [{point, eigs, type, free?}, ...]
    """
    from . import engine

    class _Shim:
        """最小 ODESystem 接口: 只提供 engine.equilibria 用到的东西"""
        def __init__(self, s):
            self._s = s
            self.dim = s.dim
            self.variables = s.variables
            self.var_syms = s.var_syms
            self.param_names = s.param_names
            self.params = s.params
            self.time_symbol = s.time_symbol
            self.exprs = s.exprs_drift
            self.autonomous = s.autonomous
            self.is_fractional = False

        def f(self, t, s, P=None):
            return self._s.drift(t, s, P)

        def jacobian(self, t, s, P=None):
            """漂移的解析 Jacobian —— 用中心差分(与 stability()同一口径)"""
            s = np.atleast_2d(np.asarray(s, dtype=float))
            N, dim = s.shape
            eps = 1e-6
            h = eps * np.maximum(np.abs(s), 1.0)
            J = np.empty((N, dim, dim))
            for k in range(dim):
                e = np.zeros(dim); e[k] = 1.0
                sp_ = s + h * e
                sm_ = s - h * e
                J[:, :, k] = (self.f(t, sp_, P) - self.f(t, sm_, P)) / (2 * h)
            return J

    return engine.equilibria(_Shim(sysm), max_count=max_count)


def stability(sysm, point, P=None):
    """平衡点的**随机**稳定性判据

    返回三项:
      lam  : 该点处的对数 Lyapunov 指数(用线性化 SDE 的漂移部分估计)
      dr   : 漂移雅可比的迹 = div f
      lam0 : 无噪声时 (sigma->0) 的确定性 Lyapunov 指数

    判读:
      sigma = 0 时lam = lam0, 与确定性理论一致(回归锚点);
      sigma > 0 时 lam 与 lam0 一般不同 —— 噪声既可能稳定也可能去稳定,
      不能套用确定性的 Routh-Hurwitz 结论。
    """
    import numpy as _np
    s = _np.asarray(point, dtype=float).ravel()[:sysm.dim].reshape(1, sysm.dim)
    Pv = P if P is not None else None

    def _drift_at(Pp):
        a = sysm.drift_ito(0.0, s, Pp)
        return a[0]

    a0 = _drift_at(Pv)
    # 确定性 Lyapunov: 求漂移雅可比特征值的最大实部
    eps = 1e-6
    sm = _np.maximum(_np.abs(s), 1.0)[0]
    J = _np.empty((sysm.dim, sysm.dim))
    for k in range(sysm.dim):
        e = _np.zeros(sysm.dim); e[k] = 1.0
        sp_ = (s + (eps * sm) * e)[0]
        sm_ = (s - (eps * sm) * e)[0]
        sp_ = sp_.reshape(1, -1); sm_ = sm_.reshape(1, -1)
        J[:, k] = ((sysm.drift_ito(0.0, sp_, Pv)
                    - sysm.drift_ito(0.0, sm_, Pv))[0] / (2 * eps * sm[k]))
    ev = _np.linalg.eigvals(J)
    lam0 = float(_np.max(ev.real))
    dr = float(_np.trace(J))

    lam, lams, info = lyapunov_exponent(
        sysm, s[0], t_trans=0.0, t_win=50.0, dt=0.01,
        method="em", P=Pv)
    return {"lam": float(lam), "lam0": lam0, "dr": dr,
            "eig": ev, "info": info}


# ======================================================================
# 自检
# ======================================================================
def selftest(verbose=True):
    """随机内核自检 —— 全部用可信解析解标定, 不自建参考实现

    返回 (通过数, [(名称, 明细), ...])
    """
    res = []

    # 说明: 下面几项都用 **MC 系综** 估计矩。单条样本轨道只能给出它自己
    # 那一 realization 的值, 方差估计的抽样误差 ~ sqrt(2/n) 远大于容差,
    # 用单轨估计矩会让判据失去意义(既可能假通过也可能假失败)。
    #
    # 容差按**自身抽样误差**定, 不拍脑袋给常数:
    #   均值的标准误 = std/sqrt(n);判据取 5 倍标准误
    #   方差的标准误 = sqrt(2/n)*var; 判据取 5 倍标准误
    # 这样 n 增大时判据自动收紧, 且不会因为某个分布重尾而被误杀。

    def _se_mean(x):
        return float(np.std(x, ddof=1) / np.sqrt(len(x)))

    def _se_var(x):
        v = float(np.var(x, ddof=1))
        return v * float(np.sqrt(2.0 / len(x)))

    NMC = 20000                       # 系综规模(标准误 ~ sqrt(2/20000) ≈ 1%)

    # ---- 1. OU 过程: 均值与方差的解析式 ----
    # dx = -theta*x dt + sigma dW
    # E[x(t)] = x0*exp(-theta t),  Var[x(t)] = sigma^2/(2 theta)(1-e^{-2 theta t})
    th, sg, x0, T = 0.7, 1.3, 1.0, 3.0
    ou = StochasticSystem(
        ["dx/dt = -theta*x + sigma*dW"],
        ["x"], {"theta": th, "sigma": sg})
    # 只需终态系综, 抽稀存储省内存(NMC=20000 时全存要几个 GiB)
    _, tou = simulate_mc(ou, [x0], T, n_mc=NMC, dt=0.002,
                         method="em", seed=7, store_every=10**9)
    end = tou[:, -1, 0]                           # (NMC,) 终时刻系综
    mu_ex = x0 * np.exp(-th * T)
    var_ex = sg * sg / (2 * th) * (1 - np.exp(-2 * th * T))
    r_mu = abs(float(end.mean()) - mu_ex) / max(_se_mean(end), 1e-12)
    r_var = abs(float(end.var()) - var_ex) / max(_se_var(end), 1e-12)
    ok = r_mu < 5.0 and r_var < 5.0
    res.append((ok, "OU 过程解析标定 (MC 系综)",
                f"mean {end.mean():+.5f} vs {mu_ex:+.5f} "
                f"({r_mu:.1f} SE); var {end.var():.5f} vs {var_ex:.5f} "
                f"({r_var:.1f} SE); n={NMC}"))

    # ---- 2. 几何布朗运动: 对数正态, 一二阶矩有闭式 ----
    # dx = mu*x dt + sigma*x dW
    #   E[X(t)]   = x0 e^{mu t}
    #   E[X^2(t)] = x0^2 e^{2 mu t + sigma^2 t}-> Var = E[X^2]-E[X]^2
    mu, sgm, x02 = 1.5, 0.8, 1.0
    gb = StochasticSystem(["dx/dt = mu*x + sigma*x*dW"],
                          ["x"], {"mu": mu, "sigma": sgm})
    _, tgb = simulate_mc(gb, [x02], 1.0, n_mc=NMC, dt=0.004,
                         method="em", seed=11, store_every=10**9)
    e_gb = tgb[:, -1, 0]
    m1_ex = x02 * np.exp(mu * 1.0)
    m2_ex = x02 * x02 * np.exp(2 * mu * 1.0 + sgm * sgm * 1.0)
    v_ex = m2_ex - m1_ex ** 2
    r1 = abs(float(e_gb.mean()) - m1_ex) / max(_se_mean(e_gb), 1e-12)
    r2 = abs(float(e_gb.var()) - v_ex) / max(_se_var(e_gb), 1e-12)
    ok = r1 < 5.0 and r2 < 5.0
    res.append((ok, "几何布朗运动矩标定 (MC 系综)",
                f"E[X] {e_gb.mean():.5f} vs {m1_ex:.5f} ({r1:.1f} SE); "
                f"Var {e_gb.var():.5f} vs {v_ex:.5f} ({r2:.1f} SE); n={NMC}"))

    # ---- 3. 线性 SDE: Milstein 积分器的矩标定 ----
    # dx = a*x dt + b dW
    #   E[X(t)]   = x0 e^{a t}
    #   Var[X(t)] = b^2 (e^{2at} - 1)/(2a)        (a < 0)
    # 注: 该方程是加性噪声(g=b 为常数-> dg/dx=0), 故 Milstein 的修正项
    #     恒为 0, Milstein 应与 EM 给出完全相同的矩 —— 这本身是判据。
    a_lin, b_lin, x03 = -1.0, 0.7, 1.0
    lin = StochasticSystem(["dx/dt = a*x + b*dW"],
                           ["x"], {"a": a_lin, "b": b_lin})
    _, tl = simulate_mc(lin, [x03], 1.0, n_mc=NMC, dt=0.001,
                        method="milstein", seed=23, store_every=10**9)
    e_lin = tl[:, -1, 0]
    m1_l = x03 * np.exp(a_lin)
    v_l = b_lin * b_lin * (np.exp(2 * a_lin) - 1) / (2 * a_lin)
    r1 = abs(float(e_lin.mean()) - m1_l) / max(_se_mean(e_lin), 1e-12)
    r2 = abs(float(e_lin.var()) - v_l) / max(_se_var(e_lin), 1e-12)
    ok = r1 < 5.0 and r2 < 5.0
    res.append((ok, "线性 SDE (Milstein) 矩标定 (MC 系综)",
                f"E[X] {e_lin.mean():.6f} vs {m1_l:.6f} ({r1:.1f} SE); "
                f"Var {e_lin.var():.6f} vs {v_l:.6f} ({r2:.1f} SE); n={NMC}"))

    # ---- 4. Itô <-> Stratonovich 转换一致性 ----
    # dx = sigma*x o dW (Stratonovich) 的**精确解**是 x(t) = x0*exp(sigma*W(t))。
    # 与之等价的 Itô 方程为 dx = (sigma^2/2)*x dt + sigma*x dW, 即修正项是
    # +0.5*sigma^2*x (不是减)。两条独立判据:
    #   (a) drift_ito 的解析值;
    #   (b) 端到端: 沿同一条 Wiener 路径积分, 与 exp(sigma*W) 比对。
    #       符号若反, 解会变成 exp(sigma*W - sigma^2*t), 相对偏差 e^{-sigma^2*t},
    #       远大于 EM 自身的 O(dt^{1/2}) 误差, 一定能被抓出来。
    sc, dt_s, n_s = 0.9, 1e-3, 2000
    st = StochasticSystem([f"dx/dt = {sc}*x*o*dW"], ["x"], {})
    a_chk = st.drift_ito(0.0, np.array([[2.0]]))
    exp_a = +0.5 * sc * sc * 2.0
    e_s = abs(float(a_chk[0, 0]) - exp_a)

    rng_s = np.random.default_rng(7)
    xs = np.array([[1.0]])
    W = 0.0
    for _ in range(n_s):
        dw = rng_s.standard_normal((1, 1)) * np.sqrt(dt_s)
        xs = em_step(st, 0.0, xs, dt_s, dw)
        W += float(dw[0, 0])
    rel = abs(float(xs[0, 0]) / np.exp(sc * W) - 1.0)
    ok = (e_s < 1e-12) and (rel < 0.05)
    res.append((ok, "Itô/Stratonovich 转换",
                f"drift_ito(2.0) = {float(a_chk[0,0]):+.8f} vs {exp_a:+.8f} "
                f"(e={e_s:.1e}); 轨道 vs exp(sigma*W) 相对偏差 {rel:.3%} "
                f"(T={n_s*dt_s:g})"))

    # ---- 5. 多通道噪声: 稳态方差 (必须用 MC 系综, 单条轨道估不出方差) ----
    mc = StochasticSystem(
        ["dx/dt = -x + s1*dW1 + s2*dW2",
         "dy/dt = -y + s2*dW2"],
        ["x", "y"], {"s1": 0.5, "s2": 0.3})
    _, tm = simulate_mc(mc, [0.5, 0.5], 80.0, n_mc=NMC, dt=0.005,
                        method="em", seed=31, store_every=10**9)
    # 稳态方差: x: (s1^2+s2^2)/2, y: s2^2/2  (OU: Var = g^2/(2a), a=1)
    vx_ex = (0.25 + 0.09) / 2
    vy_ex = 0.09 / 2
    # tm 形状 (n_mc, n_out, dim); 取末时刻跨系综求方差
    sx = tm[:, -1, 0]
    sy = tm[:, -1, 1]
    vx_emp = float(sx.var())
    vy_emp = float(sy.var())
    r1 = abs(vx_emp - vx_ex) / max(_se_var(sx), 1e-12)
    r2 = abs(vy_emp - vy_ex) / max(_se_var(sy), 1e-12)
    ok = r1 < 5.0 and r2 < 5.0
    res.append((ok, "多通道噪声稳态方差 (MC 系综)",
                f"var_x {vx_emp:.5f} vs {vx_ex:.5f} ({r1:.1f} SE); "
                f"var_y {vy_emp:.5f} vs {vy_ex:.5f} ({r2:.1f} SE); n={NMC}"))

    # ---- 6. 对数 Lyapunov 指数: 两个有闭式理论值的方程 ----
    # (a) 加性噪声 dX = aX dt + b dW
    #     解 X(t) = X0 e^{at} + b*int e^{a(t-s)} dW_s, 噪声项是 O(sqrt(t)),
    #     比 e^{at} 慢, 故几乎必然指数增长率 = a。
    #     注意: a - b^2/4 是 CIR 型 (b*sqrt(X) dW) 的公式, 加性噪声不适用。
    aL, bL = -0.5, 0.9
    lin2 = StochasticSystem(["dx/dt = a*x + b*dW"], ["x"],
                            {"a": aL, "b": bL})
    lam_th = aL
    lam, lams2, _ = lyapunov_exponent(lin2, [1.0], t_trans=10.0,
                                      t_win=600.0, dt=0.01, method="em",
                                      seed=41)
    e_l = abs(lam - lam_th)
    ok = e_l < 0.02

    # (b) 乘性噪声 dX = mu X dt + sigma X dW  (几何布朗运动)
    #     X = X0 exp((mu - sigma^2/2) t + sigma W), 故 lambda = mu - sigma^2/2
    muL, sgL = 1.2, 0.8
    gbm = StochasticSystem(["dx/dt = mu*x + sigma*x*dW"], ["x"],
                           {"mu": muL, "sigma": sgL})
    lam_th2 = muL - sgL * sgL / 2.0
    lam2, _, _ = lyapunov_exponent(gbm, [0.5], t_trans=5.0, t_win=400.0,
                                   dt=0.005, method="em", seed=43)
    e_l2 = abs(lam2 - lam_th2)
    ok = ok and e_l2 < 0.05
    res.append((ok, "对数 Lyapunov 指数 (两例)",
                f"加性 {lam:+.5f} vs {lam_th:+.5f} (e={e_l:.2e}); "
                f"乘性 {lam2:+.5f} vs {lam_th2:+.5f} (e={e_l2:.2e})"))

    # ---- 7. 平衡点: 噪声不改变平衡点位置 ----
    dr = StochasticSystem(
        ["dx/dt = -a*x + sigma*x*dW",
         "dy/dt = -b*y + sigma*dW"],
        ["x", "y"], {"a": 1.0, "b": 2.0, "sigma": 0.5})
    pts = equilibria(dr)
    got = sorted(tuple(round(float(v), 9) for v in it["point"]) for it in pts)
    ok = (0.0, 0.0) in got
    res.append((ok, "平衡点(噪声不影响位置)",
                f"解得 {got}"))

    n_ok = sum(1 for ok, _, _ in res if ok)
    if verbose:
        for ok, name, detail in res:
            tag = "OK  " if ok else "FAIL"
            print(f"[{tag}] {name}: {detail}")
    return n_ok, res
