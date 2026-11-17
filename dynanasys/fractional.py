# -*- coding: utf-8 -*-
"""分数阶内核: Caputo 导数的 PECE 权重 / Mittag-Leffler / 稳定性判据

本模块是 DynAnaSys(整数阶)之上的**分数阶扩展层**, 只负责"分数阶"这一件事:
导数定义、乘积积分权重、特殊函数与线性稳定性判据。方程解析在 parser,
数值积分与分析算法在 fengine。

与第一代的关系
--------------
右端表达式仍是普通代数式(分数阶只改左端导数), 因此:
  * 右端数值化、符号 Jacobian、特征多项式、特征根 —— 全部复用第一代代码;
  * 只有**积分器**需要替换: 整数阶 RK4 -> 分数阶 Caputo PECE(预测-校正)。
α=1 时 PECE 必须精确退化为复合隐式梯形法(见 pece_weight_table 的退化判据),
这条性质是两套代码结果可比的理论保证。

三类导数的取舍
--------------
1. **Caputo 导数** (主用, 默认)
       ^C D^α f(t) = 1/Γ(1-α) ∫₀ᵗ (t-τ)^(-α) f'(τ) dτ,  0 < α < 1
   D^α(常数) = 0, 于是可用 y = y₀ + z 的平移法干净地处理初值(z₀ = 0),
   这正是 PECE 采用"绝对形式" y_{n+1} = y₀ + Σ ... 的原因。

2. **Grünwald-Letnikov 导数** (供 Lyapunov 等算法参考)
       ^GL D^α f(t) = lim_{h→0} h^{-α} Σ_k (-1)^k C(α,k) f(t-kh)
   离散形式恰是"滑动记忆和", 记忆权重由 gl_coeffs 给出。

3. **Riemann-Liouville 导数** (仅提供符号, 供理论对照)
   ^RL D^α f = ^C D^α f + f(0)·t^{-α}/Γ(1-α), 多出一项初值奇异项。

自检
----
本模块的五项硬性判据(权重归一性、α=1 退化为梯形、光滑初值相容问题达机器
精度、Mittag-Leffler 与 mpmath 高精度逐位一致、Matignon 判据)已在开发期
验证通过, 并在 run_gui 的 self_test 中保留了可复跑的精简版。
"""
from __future__ import annotations

import math
import numpy as np
import sympy as sp

# ----------------------------------------------------------------------
# 阶数的合法范围
# ----------------------------------------------------------------------
# 0 < α ≤ 1 是主用区间(Caputo 定理最成熟, 且 α=1 恰为整数阶, 可退化自检)。
# 放宽到 (0, 1.5] 时记忆核增长过快, 允许但会给出警告, 仅供研究性探索。
ALPHA_MIN = 1e-4
ALPHA_MAX = 1.5
ALPHA_HARD_MAX = 3.0


def check_alpha(alpha, context=""):
    """校验阶数合法性, 返回 float。越界时抛 ValueError。"""
    try:
        a = float(alpha)
    except (TypeError, ValueError):
        raise ValueError(f"阶数必须是数值, 收到 {alpha!r}")
    if not np.isfinite(a):
        raise ValueError(f"阶数必须有限, 收到 {a}")
    if a <= 0:
        raise ValueError(f"阶数必须为正 (0 < α), 收到 {a:g}")
    if a > ALPHA_HARD_MAX:
        raise ValueError(
            f"阶数 {a:g} 过大。本程序数值稳定区间约为 (0, {ALPHA_MAX:g}], "
            f"超过 {ALPHA_MAX:g} 后记忆核迅速增长, 结果会明显失真{context}")
    return a


def alpha_warnings(alpha):
    """返回该阶数下的数值警告(空列表表示无警告)。"""
    a = float(alpha)
    out = []
    if a > ALPHA_MAX:
        out.append(f"α={a:g} 超出稳定区间 (0, {ALPHA_MAX:g}], 结果可能失真")
    if a < 0.3:
        out.append(f"α={a:g} 很小, 记忆效应极强, 需减小步长 h 并延长积分时长")
    if abs(a - 1.0) < 1e-12:
        out.append("α=1: 已退化为整数阶系统, 结果应与整数阶算法一致")
    return out


# ----------------------------------------------------------------------
# 导数算子(书写记号)
# ----------------------------------------------------------------------
class FractionalDerivative(sp.Function):
    """分数阶导数算子的通用基类(仅作符号标记, 不做实际求导)。

    SymPy 无法对 t^{-α}/Γ(1-α)∫f' 这类非局部算子求导, 若用 sp.Derivative
    会让 parser 的自动微分链失败。这里只把它当作"左端记号 + 阶数载体",
    真正的求导交给数值算法。
    """

    nargs = 2

    def _eval_evalf(self, prec):
        return self

    def __new__(cls, func, alpha, **kwargs):
        return sp.Function.__new__(cls, func, sp.sympify(alpha), **kwargs)


class CaputoDerivative(FractionalDerivative):
    """^C D^α f(t) —— Caputo 导数(主用)"""

    _kind = "caputo"
    _symbol = "C"


class GLDerivative(FractionalDerivative):
    """^GL D^α f(t) —— Grünwald-Letnikov 导数"""

    _kind = "gl"
    _symbol = "GL"


class RLDerivative(FractionalDerivative):
    """^RL D^α f(t) —— Riemann-Liouville 导数(理论对照)"""

    _kind = "rl"
    _symbol = "RL"


_DERIV_CLASSES = {
    "caputo": CaputoDerivative,
    "gl": GLDerivative,
    "grunwald": GLDerivative,
    "rl": RLDerivative,
    "riemann": RLDerivative,
}


def derivative_operator(kind="caputo"):
    """按名字取导数算子类; 默认 Caputo"""
    k = str(kind or "caputo").strip().lower()
    if k not in _DERIV_CLASSES:
        raise ValueError(f"未知导数类型 {kind!r}; 可选: "
                         + ", ".join(sorted(_DERIV_CLASSES)))
    return _DERIV_CLASSES[k]


# ----------------------------------------------------------------------
# Caputo-型 PECE 核系数(乘积积分 + 线性插值)
# ----------------------------------------------------------------------
# 由 Caputo 积分形式  y = y₀ + I^α f  出发, 在 [t_k, t_{k+1}] 上把 f 线性
# 插值, 令 m = n+1−k 为该段到终点 t_{n+1} 的"距离步数", 则段贡献为
#
#     段贡献 = (h^α/Γ(α)) ∫₀¹ (m−s)^{α−1} [f_k + s(f_{k+1}−f_k)] ds
#
# 记  A(m) = ∫₀¹ (m−s)^{α−1} ds      = (m^α − (m−1)^α)/α
#     B(m) = ∫₀¹ s(m−s)^{α−1} ds     = m·A(m) − (m^{α+1}−(m−1)^{α+1})/(α+1)
#
# 于是  f_k   的权重 a(m) = h^α(A−B)/Γ(α)
#       f_{k+1} 的权重 b(m) = h^α·B/Γ(α)
#
# 积分格式(绝对形式, 每步都从 y₀ 重算, 不可增量累加):
#     预测器  yp = y₀ + Σ_{k<n}[a(n+1−k)f_k + b(n+1−k)f_{k+1}]
#                     + [a(1)+b(1)]·f_n
#     校正器  y  = y₀ + Σ_{k<n}[a(n+1−k)f_k + b(n+1−k)f_{k+1}]
#                     + a(1)·f_n + b(1)·f(t_{n+1}, yp)
#
# 退化判据(硬性自检)
# ------------------
# α=1 时 A≡1, B≡1/2, 故 a ≡ b ≡ h/2, 校正器化为
#     y_{n+1} = y₀ + h[f₀/2 + Σ_{k=1}^{n} f_k + f_{n+1}/2]
# 恰为复合**隐式梯形法**(二阶)。
#
# 为何必须用线性插值而非分段常值:
#   分段常值 → α=1 时退化为显式 Euler(一阶且对刚性问题不稳定);
#   预测器若改用常值权重 → 全局阶从二阶降到一阶。预测器与校正器必须同用
#   同一套 a/b 表。


def pece_weight_table(alpha, w_max, h=1.0):
    """算出 PECE 所需的权重表 (a, b); 下标 1..w_max, 下标 0 置 0

    Parameters
    ----------
    alpha : float
        阶数 α ∈ (0, 1]; α=1 时本表退化为 a ≡ b ≡ h/2。
    w_max : int
        需要的最大"距离步数" m; 实际积分 n 步时取 w_max = n+2 即可。
    h : float
        步长。权重与 h^α 成正比。

    Notes
    -----
    f ≡ 1 时线性插值精确, 故 Σ_m [a(m)+b(m)] 应等于 I^α 1|_{t} = h^α w^α/Γ(α+1);
    selftest 以此作为权重归一性的硬性判据。
    """
    a_ = check_alpha(alpha)
    w = np.arange(1, w_max + 1, dtype=float)      # w ≥ 1, 避开 (−1)^α 的 NaN
    ha = 1.0 if float(h) == 1.0 else float(h) ** a_
    ga = float(sp.gamma(a_))
    # m=1 段的 (m-1)^alpha = 0^alpha 用解析极限: A(1)=1/alpha,
    # B(1)=A(1)-1/(alpha+1)=1/[alpha(alpha+1)]。
    # 显式置 0 而非依赖 IEEE 的 0**alpha=0: 底数一旦因浮点误差成 -1e-16,
    # np.power 会返回 nan 并让整张权重表失效(Mathcad 则走复数分支)。
    wm1 = w - 1.0
    p_a = np.power(w, a_)
    q_a = np.zeros_like(w)
    q_a[1:] = np.power(wm1[1:], a_)
    p_b = np.power(w, a_ + 1.0)
    q_b = np.zeros_like(w)
    q_b[1:] = np.power(wm1[1:], a_ + 1.0)
    A = (p_a - q_a) / a_
    B = w * A - (p_b - q_b) / (a_ + 1.0)
    a_tab = np.empty(w_max + 1, dtype=float)
    b_tab = np.empty(w_max + 1, dtype=float)
    a_tab[0] = 0.0
    b_tab[0] = 0.0
    a_tab[1:] = ha * (A - B) / ga
    b_tab[1:] = ha * B / ga
    return a_tab, b_tab


def pece_weight_tables(alphas, w_max, h=1.0):
    """批量版 pece_weight_table: 多个阶数一次算完

    返回 (A, B), 形状均为 (N, w_max+1); N = len(alphas)。
    用于 α 分岔扫描(每个 α 一条轨道, 权重各不相同)的向量化。
    """
    av = np.atleast_1d(np.asarray(alphas, dtype=float))
    for a in av:
        check_alpha(a)
    w = np.arange(1, w_max + 1, dtype=float)
    ha = 1.0 if float(h) == 1.0 else float(h) ** av[:, None]
    ga = np.array([float(sp.gamma(a)) for a in av])[:, None]
    wm1 = (w - 1.0)[None, :]
    p_a = np.power(w[None, :], av[:, None])
    q_a = np.zeros_like(p_a)
    q_a[:, 1:] = np.power(wm1[:, 1:], av[:, None])
    p_b = np.power(w[None, :], (av + 1.0)[:, None])
    q_b = np.zeros_like(p_b)
    q_b[:, 1:] = np.power(wm1[:, 1:], (av + 1.0)[:, None])
    A = (p_a - q_a) / av[:, None]
    B = (w[None, :] * A - (p_b - q_b) / (av + 1.0)[:, None])
    A_tab = np.zeros((av.size, w_max + 1), dtype=float)
    B_tab = np.zeros((av.size, w_max + 1), dtype=float)
    A_tab[:, 1:] = ha * (A - B) / ga
    B_tab[:, 1:] = ha * B / ga
    return A_tab, B_tab


def pece_predictor_coeffs(alpha, n_max, h=1.0):
    """预测器权重表(实际返回 b 表), 见 pece_weight_table"""
    return pece_weight_table(alpha, n_max + 2, h)[1]


def pece_corrector_coeffs(alpha, n_max, h=1.0):
    """校正器权重表 (a, b), 见 pece_weight_table"""
    return pece_weight_table(alpha, n_max + 2, h)


def pece_tail_weight(alpha, h=1.0):
    """末项权重 b(1) —— 乘在 f(t_{n+1}, y^p_{n+1}) 上

    α=1 时为 h/2, 即隐式梯形法给"新点"的权重。
    """
    return float(pece_weight_table(alpha, 1, h)[1][1])


# ----------------------------------------------------------------------
# Grünwald-Letnikov 二项式系数(记忆权重)
# ----------------------------------------------------------------------
def gl_coeffs(alpha, m_max, h=1.0):
    """GL 记忆权重 c_k = (-1)^k C(α, k)·h^α, k = 0..m_max

    递推形式(数值稳定, 不直接算组合数):
        c_0 = h^α,      c_k = c_{k-1}·(k-1-α)/k
    """
    a = check_alpha(alpha)
    c = np.zeros(int(m_max) + 1, dtype=float)
    h_a = 1.0 if h == 1.0 else float(h) ** a
    c[0] = h_a
    for k in range(1, int(m_max) + 1):
        c[k] = c[k - 1] * (k - 1.0 - a) / k
    return c


# ----------------------------------------------------------------------
# 平衡点稳定性判据 (Matignon)
# ----------------------------------------------------------------------
def fractional_stability(eigenvalues, alpha):
    """由 Caputo 线性化判据判定分数阶平衡点稳定性。

    理论
    ----
    对 D^α x = A x (0<α<1), 解可写为 Σ_j r_j E_{α,1}(λ_j t^α) v_j;
    E_{α,1}(z) 沿实轴正方向按 exp(z^{1/α})/α 增长, 因此 λ_j 落在
    "稳定扇区" |arg(λ)| > απ/2 内时衰减。即 Matignon 定理:

        **全部特征值满足 |arg(λ)| > απ/2 ⟹ 渐近稳定**

    它与整数阶"实部为负"判据形式相似但含义不同: α 越小, 稳定扇区
    (απ/2, 2π−απ/2) 越**窄**, 系统反而越容易失稳。

    返回
    ----
    (kind: str, detail: str)
    """
    a = check_alpha(alpha)
    ev = np.atleast_1d(np.asarray(eigenvalues, dtype=complex))
    if ev.size == 0:
        return "无实平衡点", ""
    thresh = a * np.pi / 2.0
    args = np.abs(np.angle(ev))
    n_unstable = int(np.sum(args < thresh - 1e-12))
    if n_unstable == 0:
        return "稳定(吸引)", (f"全部 {ev.size} 个特征值满足 |arg λ| > "
                              f"απ/2 = {np.degrees(thresh):.1f}°")
    detail = (f"{n_unstable}/{ev.size} 个特征值落入不稳定扇区 "
              f"|arg λ| < απ/2 = {np.degrees(thresh):.1f}°")
    return "不稳定(排斥)" if n_unstable == ev.size else "鞍点/部分不稳定", detail


def critical_alpha(eigenvalues):
    """求使系统恰好处于稳定边界 |arg λ| = απ/2 的临界阶数 α*。

    对单个特征值 λ, 边界条件给出 α* = 2|arg λ|/π (arg ∈ (−π, π])。
    系统稳定要求 α < min_j(α*_j) —— 阶数越小越稳定。

    返回 (alpha_star, unstable_indices)
    """
    ev = np.atleast_1d(np.asarray(eigenvalues, dtype=complex))
    if ev.size == 0:
        return None, []
    ang = np.abs(np.angle(ev))
    stars = 2.0 * ang / np.pi
    a_star = float(np.min(stars))
    bad = [int(i) for i in np.where(stars <= a_star + 1e-12)[0]]
    return a_star, bad


# ----------------------------------------------------------------------
# Mittag-Leffler 函数 E_{α,β}(z)
# ----------------------------------------------------------------------
def _ml_series(alpha, beta, z, max_terms=4000, tol=1e-16):
    """双精度级数(快速路径, 仅用于 |z| 很小的场合)

        E_{α,β}(z) = Σ_{n≥0} z^n/Γ(αn+β),  t_0 = 1/Γ(β),
        正确递推  t_n/t_{n-1} = z·Γ(α(n-1)+β)/Γ(αn+β)
                 = z·exp(logΓ(α(n-1)+β) − logΓ(αn+β))

    ⚠ 旧版用 t_n = t_{n-1}·z/(αn+β−1), 该式仅 α=1 成立(此时
    Γ(n+b-1)/Γ(n+b)=1/(n+b-1)); α≠1 时系统性错误(实测 E_{0.5,1}(-1)
    差 0.29)。改为 logΓ 比值后可同时处理 α≠1 与 α=β=0.5 的 n=1 特例
    (旧版那里 Γ(α·0+β)=Γ(b) 有限, 无需特判)。
    收敛判据要求项量级**已过峰值**并连续衰减, 否则会在上升段误判。
    """
    zz = complex(z)
    a = float(alpha)
    b = float(beta)
    total = 1.0 / float(sp.gamma(b))
    term = total
    peak = abs(term)
    prev_mag = abs(term)
    small = 0
    for n in range(1, int(max_terms)):
        # logΓ 差避免 Γ 值溢出; math.lgamma 对实参数, 定义域 α(n-1)+β>0
        lg_ratio = math.lgamma(a * (n - 1) + b) - math.lgamma(a * n + b)
        term *= zz * math.exp(lg_ratio)
        total += term
        mag = abs(term)
        if mag <= peak:
            if mag < tol * max(1.0, abs(total)) and mag <= prev_mag:
                small += 1
                if small >= 8:
                    break
            else:
                small = 0
        else:
            peak = mag
            small = 0
        prev_mag = mag
    return total


def _ml_highprec(alpha, beta, z, dps=50, max_terms=6000):
    """Mittag-Leffler 的高精度级数(mpmath, 主算法)

    双精度在 |z|≳1 且 α≠1 时强相消, 有效数字全失, 故必须用任意精度。
    z 为负实数时要用**复数** mpc 参与乘幂, 否则 mpmath 按实数幂取分支会错。
    """
    from mpmath import mp, mpf, mpc, gamma as _mgamma
    with mp.workdps(int(dps)):
        zc = complex(z)
        zz = mpc(mpf(zc.real), mpf(zc.imag))      # 必须复数: 负实数次幂取主值
        a = mpf(float(alpha))
        b = mpf(float(beta))
        total = mpf(1) / _mgamma(b)
        term = total
        peak = abs(term)
        prev_mag = abs(term)
        small = 0
        thresh = mpf(10) ** (-(int(dps) - 12))
        for n in range(1, int(max_terms)):
            # 正确递推 t_n/t_{n-1} = z·Γ(α(n-1)+β)/Γ(αn+β); 旧版 /(αn+β-1)
            # 仅 α=1 成立。用 mp.loggamma 比值: 高精度且避开 Γ 溢出。
            lg_ratio = mp.loggamma(a * (n - 1) + b) - mp.loggamma(a * n + b)
            term *= zz * mp.exp(lg_ratio)
            total += term
            mag = abs(term)
            if mag <= peak:
                if mag < thresh * max(mpf(1), abs(total)) and mag <= prev_mag:
                    small += 1
                    if small >= 8:
                        break
                else:
                    small = 0
            else:
                peak = mag
                small = 0
            prev_mag = mag
        return total


def mittag_leffler(alpha, beta, z, max_terms=6000):
    """两参数 Mittag-Leffler 函数 E_{α,β}(z) = Σ_{n≥0} z^n/Γ(αn+β)

    用途
    ----
    1. 线性分数阶方程 D^α x = λx 的解析解 x(t) = x₀·E_{α,1}(λ t^α),
       (ml_response 用 E_{α,α} 形式作自检基准);
    2. α=1 时 E_{1,1}(z) = e^z —— 退化自检的依据;
    3. Matignon 稳定性判据即由 E_{α,1}(λt^α) 的渐近行为给出。

    实现
    ----
    |z| ≤ 0.5 用双精度级数(快); 否则用 mpmath 高精度级数。

    行为说明
    --------
    E_{α,α}(−1) 随 α 减小会穿过零点并在 0 附近振荡(记忆效应导致的相位
    超前), 例如 α=1 时 0.368, α=0.9 时 0.251, α=0.75 时 0.0196。
    这不是数值错误, 而是该函数本身的性质。

    返回 Python complex。
    """
    a = check_alpha(alpha)
    zz = complex(z)
    if abs(zz) <= 0.5:
        return complex(_ml_series(a, float(beta), zz, max_terms=max_terms))
    return complex(_ml_highprec(a, float(beta), zz, max_terms=max_terms))


def ml_response(t, alpha, lam, x0=1.0, beta=None):
    """线性分数阶系统 D^α x = λx 的解析响应(自检基准解)

    x(t) = x₀ · E_{α,β}(λ t^α), 缺省 β = α。
    """
    a = check_alpha(alpha)
    b = a if beta is None else float(beta)
    ta = np.asarray(t, dtype=float) ** a
    return float(x0) * np.array([mittag_leffler(a, b, lam * ti) for ti in ta])


def decay_time(alpha, lam=-1.0):
    """线性衰减 D^α x = λx 的特征时间: |x(t)| 降到 1/e 所需的 t。

    用来直观说明"阶数越小衰减越慢"(非局域记忆效应):
    α=1 时 t ≈ 1; α=0.5 时 t ≈ 1.90。
    """
    a = check_alpha(alpha)
    from scipy.optimize import brentq
    scale = float(sp.gamma(1.0 + a) ** (1.0 / a))
    target = float(np.exp(-1.0))

    def g(T):
        return abs(mittag_leffler(a, a, lam * T ** a)) - target

    # |E_{α,α}| 衰减过程中可能多次穿越目标值(相位振荡), 取**第一个**下降
    # 穿越点作为特征时间; 逐段细分后用 brentq 定位, 不假设单调性。
    hi = max(scale, 1.0)
    n_probe = 200
    prev_T, prev_g = 1e-8, g(1e-8)
    for i in range(1, n_probe + 1):
        T = hi * (i / n_probe)
        cur_g = g(T)
        if prev_g > 0.0 >= cur_g:
            return float(brentq(g, prev_T, T, xtol=1e-12, maxiter=200))
        prev_T, prev_g = T, cur_g
    return float(hi)


# ----------------------------------------------------------------------
# 记忆长度与步长的推荐关系
# ----------------------------------------------------------------------
def recommended_memory(alpha, h):
    """GL 增广记忆长度 m 的推荐值。

    记忆长度决定增广 Lyapunov 系统的维数 (n·(m+1)); 越大越准但越慢。
    这里取"权重衰减到初始权重 1e-8 所需的步数", 即 c_m/c_0 ≈ 1e-8。
    """
    a = check_alpha(alpha)
    if a >= 0.999:
        return 24                      # 整数阶: 记忆立即衰减, 短窗口即可
    m = 8
    while m < 4000:
        c = gl_coeffs(a, m)
        if abs(c[-1] / max(c[0], 1e-300)) < 1e-8:
            break
        m *= 2
    return int(min(m, 4000))


def describe_definition(alpha):
    """给 GUI/报告用的导数定义说明文本。"""
    a = check_alpha(alpha)
    return (f"Caputo 导数: ^C D^α f(t) = (1/Γ(1-α)) ∫₀ᵗ (t-τ)^(-α) f'(τ) dτ, "
            f"当前 α = {a:g}")
