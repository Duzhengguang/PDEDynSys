# -*- coding: utf-8 -*-
"""A1 · FDE 严格延续（α 分岔预测–校正延续）

对**同阶 Caputo 分数阶**自治系统

        D^α x = f(x, μ),      0 < α ≤ 1,   x ∈ Rⁿ

沿参数 μ 对平衡点分支做严格延拓，并给出 α 分岔结构。这是对"几何采样式
α 扫描"的替代：不再是在 α 网格上逐点积分看形态，而是沿分支解析地定出
稳定边界，再对用户的 α 反解分岔参数值。

理论要点（为什么可以这么做）
--------------------------
1. **平衡点条件与 α 无关**。常值解要求 ^C D^α x ≡ 0，即 f(x*, μ) = 0 ——
   与整数阶完全相同。因此 (μ, x*) 空间里的平衡点分支 Γ 就是整数阶那条
   分支，α 只通过**稳定性**进入分析。这也是本模块能沿用整数阶伪弧长
   延拓的理论依据。

2. **稳定性判据（Matignon）**：x* 渐近稳定 ⟺ J = ∂f/∂x|_{x*} 的全部特征值
   满足 |arg λ_j| > απ/2。等价写成

        α < α*(μ) := min_j 2|arg λ_j| / π

   α 越小稳定扇区越窄、系统越容易失稳，所以 α*(μ) 是 (μ, α) 平面上的
   **分岔曲线**；对固定 α，分岔参数值就是 α*(μ) = α 的点。

3. 分支上可严格定位的四类点：
   * **折点 fold** —— 实特征值穿越 0：det J 变号**且**分支在 μ 上折返
     （切向量的 μ 分量 τ_μ 变号）。折点位置与 α 无关（该处 α*→0）。
   * **分支点 branch point** —— det J 变号但分支不折返（τ_μ 不变号），
     即另有一支分支在此相交，带边 Jacobian 奇异。
   * **Hopf 点（α*=1）** —— 一对复特征值穿越虚轴 ⟺ Re λ = 0 ⟺ α*(μ)=1，
     分数阶结论退化为整数阶 Hopf，可继续用 normalform 算 l1 判超/亚临界。
   * **α 分岔点** —— α*(μ) = α（用户阶数）。复特征值情形即"分数阶 Hopf"：
     α<1 时边界 |arg λ| = απ/2 < π/2 要求 Re λ > 0，故失稳**早于**整数阶
     Hopf 点；实特征值情形 α*∈{0,2}，对 0<α≤1 只可能由折点/分支点贡献。

算法
----
Keller 伪弧长延拓。未知量 y = (x, μ) ∈ R^{n+1}，方程组

        f(x, μ) = 0                     (n 个)
        τ·(y − y_prev) − ds = 0         (1 个，弧长约束)

τ 为上一驻点的单位切向量，即 [f_x | f_μ] ∈ R^{n×(n+1)} 的零空间向量
（SVD 取最小奇异值对应的右奇异向量，并按连续性定向）。带边 Jacobian

        B = [ f_x   f_μ ]
            [ τ_x   τ_μ ]

在正则点非奇异；**折点处 B 仍非奇异**（这正是伪弧长能越过折点的原因），
分支点处 B 奇异 —— 两类奇异性据此区分。

分岔点定位：在相邻两驻点的弧长括号上用 Illinois 假位法（带二分回退）
求各测试函数的零点 —— fold→τ_μ，branch→slogdet(J) 的带符号对数，
Hopf→复特征对的最大实部，α 分岔→α*(μ) − α。

已知边界
--------
* 只做**平衡点分支**。分数阶极限环分支的严格延拓需要带记忆的周期轨 BVP
  求解器（分数阶打靶 + Floquet 乘子），不在本模块范围；α=1 时退化为整数阶，
  可用 bifpoint 的引擎②（Newton 打靶 + Floquet 乘子）处理。
* Matignon 判据对**同阶（commensurate）**系统严格成立；非同阶系统会给出
  警告，此时 α* 仅作参考。
"""
from __future__ import annotations

import numpy as np

from . import fractional as _frac

__all__ = ["BranchContinuation", "continue_branch", "report", "branch_figures"]


# ----------------------------------------------------------------------
# 只开放一个参数的向量场访问器
# ----------------------------------------------------------------------
def _make_field(system, pname):
    """构造只开放 pname 一个参数的向量场访问器。

    Returns
    -------
    (f_of, jac_of, fmu_of, exact_dmu)
        f_of(x, mu)   -> (n,)
        jac_of(x, mu) -> (n, n)   解析 Jacobian
        fmu_of(x, mu) -> (n,)     ∂f/∂μ（符号求导；失败则中心差分）
        exact_dmu     : bool      ∂f/∂μ 是否为解析式
    """
    import sympy as sp

    if pname not in system.params:
        raise ValueError(f"参数 {pname!r} 不在系统参数表中")
    names = list(system.param_names)
    k = names.index(pname)
    base = [float(system.params[p]) for p in names]

    exact = True
    try:
        args = [system.time_symbol] + list(system.var_syms) + \
               [sp.Symbol(p, real=True) for p in names]
        dmu_exprs = [sp.diff(e, sp.Symbol(pname, real=True)) for e in system.exprs]
        fmu_fun = sp.lambdify(args, dmu_exprs, modules="numpy")
    except Exception:
        exact = False
        fmu_fun = None

    def _P(mu):
        P = list(base)
        P[k] = float(mu)
        return P

    def f_of(x, mu):
        return np.asarray(
            system.f(0.0, np.asarray(x, dtype=float), _P(mu)),
            dtype=float).ravel()

    def jac_of(x, mu):
        # system.jacobian 返回 (N, dim, dim); 单点取 [0]
        return np.asarray(
            system.jacobian(0.0, np.asarray(x, dtype=float), _P(mu))[0],
            dtype=float)

    if exact:
        def fmu_of(x, mu):
            argv = [0.0] + list(np.asarray(x, dtype=float)) + list(_P(mu))
            return np.atleast_1d(np.asarray(fmu_fun(*argv), dtype=float)).ravel()
    else:
        def fmu_of(x, mu):
            h = 1e-6 * max(1.0, abs(float(mu)))
            return (f_of(x, mu + h) - f_of(x, mu - h)) / (2.0 * h)

    return f_of, jac_of, fmu_of, exact


# ----------------------------------------------------------------------
# 延拓器
# ----------------------------------------------------------------------
class BranchContinuation:
    """Keller 伪弧长延拓器（内部使用；外部请调 continue_branch）"""

    def __init__(self, system, pname, alpha=None, tol=1e-11,
                 ds_min=1e-10, ds_max=0.5, max_points=400,
                 should_stop=None):
        self.system = system
        self.pname = pname
        self.tol = float(tol)
        self.ds_min = float(ds_min)
        self.ds_max = float(ds_max)
        self.max_points = int(max_points)
        self.should_stop = should_stop
        self.f_of, self.jac_of, self.fmu_of, self.exact_dmu = \
            _make_field(system, pname)
        self.n = int(system.dim)
        self.alpha_sys = float(getattr(system, "alpha", 1.0))
        self.alpha = float(alpha) if alpha is not None else self.alpha_sys
        self.commensurate = bool(getattr(system, "commensurate", True))

    # ---------------- 基本构件 ----------------
    def _A(self, x, mu):
        """[ f_x | f_μ ] ∈ R^{n×(n+1)}"""
        return np.hstack([self.jac_of(x, mu),
                          self.fmu_of(x, mu).reshape(-1, 1)])

    def _tangent(self, x, mu, ref=None):
        """零空间单位切向量; ref 给定时按连续性(ref·v>0)定向"""
        _u, _s, vh = np.linalg.svd(self._A(x, mu))
        v = vh[-1].copy()
        if ref is not None and float(np.dot(v, ref)) < 0.0:
            v = -v
        return v

    def _orient_start(self, tau, direction):
        """起点切向量定向: 优先让 μ 分量指向 direction"""
        want = float(np.sign(direction)) or 1.0
        scale = max(1.0, float(np.max(np.abs(tau))))
        if abs(tau[-1]) > 1e-9 * scale:
            if tau[-1] * want < 0.0:
                tau *= -1.0
        else:
            k = int(np.argmax(np.abs(tau)))
            if tau[k] * want < 0.0:
                tau *= -1.0

    def _new_point(self, s, x, mu, tau):
        """组装一个驻点及其全部诊断量"""
        fx = self.jac_of(x, mu)
        ev = np.linalg.eigvals(fx)
        ang = np.abs(np.angle(ev))
        stars = 2.0 * ang / np.pi
        crit = int(np.argmin(stars))
        # 复特征对的最大实部(Hopf 测试函数); 只取虚部>0 的那个, 避免共轭重复
        pos = [k for k in range(ev.size)
               if ev[k].imag > 1e-9 * max(1.0, abs(ev[k]))]
        maxre = max((float(ev[k].real) for k in pos), default=-np.inf)
        det_sign, det_log = np.linalg.slogdet(fx)
        B = np.vstack([self._A(x, mu), tau.reshape(1, -1)])
        sv = np.linalg.svd(B, compute_uv=False)
        sing = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.0
        kind, detail = _frac.fractional_stability(ev, self.alpha)
        x = np.asarray(x, dtype=float)
        return {
            "s": float(s), "mu": float(mu), "x": x.copy(),
            "y": np.concatenate([x, [float(mu)]]),
            "tau": np.asarray(tau, dtype=float).copy(),
            "ev": ev, "alpha_star": float(stars[crit]), "crit": crit,
            "maxre_cplx": float(maxre),
            "det_sign": int(det_sign), "det_log": float(det_log),
            "sing": sing, "stable": kind, "stable_detail": detail,
        }

    def _solve_eq(self, x_guess, mu, tol=None, maxit=80):
        """阻尼牛顿求 f(x, mu)=0; 奇异 J 时退到最小二乘步"""
        tol = self.tol if tol is None else float(tol)
        x = np.asarray(x_guess, dtype=float).copy()
        for _ in range(maxit):
            fv = self.f_of(x, mu)
            nf = float(np.linalg.norm(fv, np.inf))
            if nf < tol:
                return x
            J = self.jac_of(x, mu)
            try:
                dx = np.linalg.solve(J, -fv)
            except np.linalg.LinAlgError:
                dx = np.linalg.lstsq(J, -fv, rcond=None)[0]
            step = 1.0
            for _ in range(30):
                xn = x + step * dx
                if np.all(np.isfinite(xn)) and \
                        float(np.linalg.norm(self.f_of(xn, mu), np.inf)) < nf:
                    x = xn
                    break
                step *= 0.5
            else:
                return None
        return x

    def _correct(self, y_pred, y_ref, tau, ds, maxit=30):
        """带边牛顿校正; 返回 (y, 迭代次数) 或 (None, 迭代次数)"""
        n = self.n
        y = np.asarray(y_pred, dtype=float).copy()
        for it in range(1, maxit + 1):
            x, mu = y[:n], float(y[-1])
            fv = self.f_of(x, mu)
            nf = float(np.linalg.norm(fv, np.inf))
            g = float(np.dot(tau, y - y_ref) - ds)
            if nf < self.tol and abs(g) < self.tol:
                return y, it
            B = np.vstack([self._A(x, mu), tau.reshape(1, -1)])
            try:
                dy = np.linalg.solve(B, -np.concatenate([fv, [g]]))
            except np.linalg.LinAlgError:
                return None, it
            step, ok = 1.0, False
            for _ in range(24):
                yn = y + step * dy
                if not np.all(np.isfinite(yn)):
                    step *= 0.5
                    continue
                nfn = float(np.linalg.norm(self.f_of(yn[:n], float(yn[-1])),
                                           np.inf))
                if nfn < nf or nf < self.tol:
                    y, ok = yn, True
                    break
                step *= 0.5
            if not ok:
                # 牛顿步不再下降: 已接近解则接受, 否则判失败
                return (y, it) if nf < 1e3 * self.tol else (None, it)
        return None, maxit

    def _point_at_s(self, pt_ref, s_target):
        """取弧长 s_target 处的分支点(自 pt_ref 预测后校正)"""
        ds = float(s_target) - pt_ref["s"]
        if abs(ds) < 1e-15:
            return pt_ref
        y_pred = pt_ref["y"] + ds * pt_ref["tau"]
        out = self._correct(y_pred, pt_ref["y"], pt_ref["tau"], ds)
        if out is None or out[0] is None:
            return None
        y = out[0]
        tau = self._tangent(y[:self.n], float(y[-1]), pt_ref["tau"])
        return self._new_point(float(s_target), y[:self.n], float(y[-1]), tau)

    # ---------------- 主流程 ----------------
    def run(self, mu_start, mu_end, guess, direction=1, ds0=0.05):
        mu_start, mu_end = float(mu_start), float(mu_end)
        # 区间决定方向: mu_end 在 mu_start 哪一侧就往哪边走(避免"方向与区间
        # 矛盾导致第一步即终止"的坑)。仅当 mu_end == mu_start 时听 direction。
        auto_dir = 1.0 if mu_end > mu_start else (-1.0 if mu_end < mu_start
                                                  else float(np.sign(direction) or 1.0))
        direction = auto_dir
        x0 = self._solve_eq(guess, mu_start)
        if x0 is None:
            raise ValueError(
                f"在 μ={mu_start:g} 处牛顿法未收敛到平衡点，请调整『平衡点初值』")
        tau = self._tangent(x0, mu_start, None)
        self._orient_start(tau, direction)
        first = self._new_point(0.0, x0, mu_start, tau)
        pts = [first]
        y_ref, tau_ref, s = first["y"], first["tau"], 0.0
        ds = float(ds0)
        reason = ""
        n_retry = 0
        while len(pts) < self.max_points:
            if self.should_stop is not None and self.should_stop():
                reason = "用户中止"
                break
            out = self._correct(y_ref + ds * tau_ref, y_ref, tau_ref, ds)
            if out[0] is None:
                n_retry += 1
                ds *= 0.5
                if ds < self.ds_min or n_retry > 60:
                    reason = ("校正失败（步长已缩至下限）" if ds < self.ds_min
                              else "连续校正失败")
                    break
                continue
            y_new, iters = out
            n_retry = 0
            x_new, mu_new = y_new[:self.n], float(y_new[-1])
            if (not np.all(np.isfinite(y_new))
                    or float(np.max(np.abs(x_new))) > 1e8
                    or abs(mu_new) > 1e8):
                reason = "分支逸出（状态或参数无界）"
                break
            tau_new = self._tangent(x_new, mu_new, tau_ref)
            s_new = s + ds
            pts.append(self._new_point(s_new, x_new, mu_new, tau_new))
            if iters <= 3:
                ds = min(ds * 1.6, self.ds_max)
            elif iters > 10:
                ds = max(ds * 0.5, self.ds_min)
            if (direction > 0 and mu_new >= mu_end) or \
                    (direction < 0 and mu_new <= mu_end):
                reason = f"到达参数终点 μ = {mu_end:g}"
                break
            y_ref, tau_ref, s = y_new, tau_new, s_new
        else:
            reason = f"达到最大驻点数 {self.max_points}"

        folds, brs, hopfs, across = self._detect(pts)
        return {
            "pname": self.pname, "alpha": self.alpha,
            "alpha_sys": self.alpha_sys,
            "commensurate": self.commensurate,
            "exact_dmu": self.exact_dmu,
            "mu_start": mu_start, "mu_end": mu_end,
            "direction": direction, "points": pts,
            "folds": folds, "branches": brs, "hopfs": hopfs,
            "across": across, "stop_reason": reason,
            "n_retry": n_retry,
        }

    # ---------------- 分岔点定位 ----------------
    def _refine(self, lo, hi, test, tol=1e-11, maxit=90):
        """Illinois 假位法(+二分回退)在弧长括号上定位 test(pt)=0"""
        s_lo, s_hi = lo["s"], hi["s"]
        v_lo, v_hi = float(test(lo)), float(test(hi))
        if not (np.isfinite(v_lo) and np.isfinite(v_hi)):
            return None
        if v_lo == 0.0:
            return lo
        if v_hi == 0.0:
            return hi
        if v_lo * v_hi > 0.0:
            return None
        pt_lo, pt_hi = lo, hi
        for _ in range(maxit):
            denom = v_lo - v_hi
            s_mid = (s_lo + (s_hi - s_lo) * v_lo / denom) if denom != 0 \
                else 0.5 * (s_lo + s_hi)
            if s_hi > s_lo:
                s_mid = min(max(s_mid, s_lo + 1e-13 * (s_hi - s_lo)),
                            s_hi - 1e-13 * (s_hi - s_lo))
            pt = self._point_at_s(pt_lo, s_mid)
            if pt is None:                      # 校正失败 -> 退回二分
                s_mid = 0.5 * (s_lo + s_hi)
                pt = self._point_at_s(pt_lo, s_mid)
                if pt is None:
                    return pt_lo if abs(v_lo) <= abs(v_hi) else pt_hi
            v_mid = float(test(pt))
            if v_mid == 0.0 or abs(s_hi - s_lo) <= tol * max(1.0, abs(s_mid)):
                return pt
            if v_lo * v_mid < 0.0:
                s_hi, v_hi, pt_hi = s_mid, v_mid, pt
                v_lo *= 0.5                     # Illinois: 保留端减半
            else:
                s_lo, v_lo, pt_lo = s_mid, v_mid, pt
                v_hi *= 0.5
        return pt_lo if abs(v_lo) <= abs(v_hi) else pt_hi

    def _fold_coefficient(self, pt, eps=1e-5):
        """折点正规型二次系数 a = ½ wᵀ Hess(f)(v,v)。

        v 取延拓切向量的状态分量 —— 折点处 τ_μ = 0, 由 f_x τ_x + f_μ τ_μ = 0
        知 τ_x 恰为 J 的零向量, 比在 J≈0 处重算零空间更稳; w 为 J 的左零向量,
        按 wᵀv = 1 归一。

        **定向约定**: v 的首个非零分量取正。a 的符号随状态坐标的翻转而变
        (物理不变量是 |a|), 取此约定后 a 恰好等于该点沿状态坐标展开的二次
        项系数(ẋ = a ξ² + …, ξ = x−x*), 与直接 Taylor 展开一致, 便于核对。

        零空间判据用**相对尺度**容差 tol = 1e-8·max(1, |J|max)。codim2._nullspace
        用 s > tol·s[0] 的纯相对判据, 在 n=1(只有一个奇异值且其自身≈0)或折点处
        J≈0 时会漏判, 故此处自建(公式与 codim2._fold_coefficient 一致)。
        """
        from .normalform import _hess_at
        x, mu, n = pt["x"], pt["mu"], self.n
        J = self.jac_of(x, mu)
        v = np.asarray(pt["tau"][:n], dtype=float)
        nv = float(np.linalg.norm(v))
        if nv < 1e-8:
            return None
        v = v / nv
        k = int(np.argmax(np.abs(v)))          # 定向约定: 首个非零分量为正
        if v[k] < 0.0:
            v = -v
        tol = 1e-8 * max(1.0, float(np.abs(J).max()))
        s = np.linalg.svd(J, compute_uv=False)
        if int(np.sum(s > tol)) >= n:          # J 非奇异 -> 不是折点
            return None
        s2 = np.linalg.svd(J.T, compute_uv=False)
        _u, _s, vh = np.linalg.svd(J.T)
        rankL = int(np.sum(s2 > tol))
        if rankL >= n:
            return None
        w = vh[rankL:].T[:, 0]
        c = complex(np.vdot(w, v))
        if abs(c) < 1e-12:
            return None
        w = w / c
        H = _hess_at(lambda t, xx: self.jac_of(xx, mu), x, n, eps)
        g = np.einsum("jkl,k,l->j", H, v, v)
        return 0.5 * float(np.real(np.vdot(w, g)))

    def _fold_info(self, pt):
        return {"mu": pt["mu"], "x": pt["x"].copy(), "s": pt["s"],
                "ev": pt["ev"], "a": self._fold_coefficient(pt)}

    def _hopf_info(self, pt):
        x, mu = pt["x"], pt["mu"]
        ev = pt["ev"]
        pos = [k for k in range(ev.size)
               if ev[k].imag > 1e-9 * max(1.0, abs(ev[k]))]
        k = max(pos, key=lambda i: ev[i].real) if pos else int(np.argmax(ev.real))
        omega = abs(float(ev[k].imag))
        l1, crit = None, None
        try:
            from . import normalform as _nf
            l1, crit = _nf.hopf_l1_from_system(self.system, x, self.pname, mu)
        except Exception:
            l1, crit = None, None
        return {"mu": mu, "x": x.copy(), "s": pt["s"], "ev": ev,
                "alpha_star": pt["alpha_star"],
                "omega": omega, "l1": l1, "criticality": crit}

    def _across_info(self, pt, alpha_user):
        x, mu = pt["x"], pt["mu"]
        ev = pt["ev"]
        k = pt["crit"]
        lam = complex(ev[k])
        osc = abs(lam.imag) > 1e-9 * max(1.0, abs(lam))
        return {"mu": mu, "x": x.copy(), "s": pt["s"], "ev": ev,
                "alpha_star": pt["alpha_star"], "oscillatory": bool(osc),
                "omega": abs(float(lam.imag)), "re_lam": float(lam.real),
                "alpha_user": float(alpha_user)}

    def _detect(self, pts, alpha_user=None):
        """沿驻点序列找四类分岔点并逐个用 Illinois 求精"""
        alpha_user = self.alpha if alpha_user is None else float(alpha_user)
        folds, brs, hopfs, across = [], [], [], []
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            ta, tb = a["tau"][-1], b["tau"][-1]
            # --- 折点: τ_μ 变号 ---
            if ta * tb < 0.0:
                pt = self._refine(a, b, lambda p: p["tau"][-1])
                if pt is not None:
                    folds.append(self._fold_info(pt))
            # --- 分支点: det 变号但分支不折返 ---
            if a["det_sign"] * b["det_sign"] < 0.0 and ta * tb >= 0.0:
                pt = self._refine(a, b,
                                  lambda p: p["det_sign"] * p["det_log"])
                if pt is not None:
                    brs.append({"mu": pt["mu"], "x": pt["x"].copy(),
                                "s": pt["s"], "ev": pt["ev"]})
            # --- Hopf(α*=1): 复对最大实部变号 ---
            if np.isfinite(a["maxre_cplx"]) and np.isfinite(b["maxre_cplx"]) \
                    and a["maxre_cplx"] * b["maxre_cplx"] < 0.0:
                pt = self._refine(a, b, lambda p: p["maxre_cplx"])
                if pt is not None:
                    hopfs.append(self._hopf_info(pt))
            # --- α 分岔点: α*(μ) 穿越用户阶数 ---
            da, db = a["alpha_star"] - alpha_user, b["alpha_star"] - alpha_user
            if da * db < 0.0:
                pt = self._refine(a, b,
                                  lambda p: p["alpha_star"] - alpha_user)
                if pt is not None:
                    across.append(self._across_info(pt, alpha_user))
        return folds, brs, hopfs, across


# ----------------------------------------------------------------------
# 对外入口
# ----------------------------------------------------------------------
def continue_branch(system, pname, mu_start, mu_end, guess,
                    alpha=None, direction=1, ds0=0.05, ds_max=0.5,
                    max_points=400, tol=1e-11, should_stop=None):
    """沿参数 pname 严格延拓平衡点分支并定位分岔点。

    Parameters
    ----------
    system : ODESystem
    pname : str           延续参数名
    mu_start, mu_end : float
        起始 / 终止参数值。延拓从 mu_start 出发、**朝 mu_end 一侧**前进，
        越过 mu_end 即停（中途遇到折点会自然折返，属预期行为）。
        方向由区间自动决定，无需（也不应）与 direction 相抵触。
    guess : sequence      起始平衡点初值（dim 个分量）
    alpha : float | None  分析用阶数；None 取系统自身阶数
    direction : ±1        +1 向 μ 增大方向起步
    ds0, ds_max : float   初始 / 最大弧长步长
    max_points : int      驻点上限
    should_stop : callable | None   返回 True 时中止

    Returns
    -------
    dict，见模块 docstring；用 report() 出文本，branch_figures() 出图。
    """
    cont = BranchContinuation(system, pname, alpha=alpha, tol=tol,
                              ds_max=ds_max, max_points=max_points,
                              should_stop=should_stop)
    return cont.run(mu_start, mu_end, guess, direction=direction, ds0=ds0)


# ----------------------------------------------------------------------
# 报告
# ----------------------------------------------------------------------
def _ev_str(ev):
    return ", ".join(f"{v.real:+.6f}{v.imag:+.6f}j" for v in ev)


def report(res, system=None):
    """把 continue_branch 结果转成中文报告文本"""
    pts = res["points"]
    a_user = res["alpha"]
    L = []
    L.append("=== A1 · FDE 严格延续 (Keller 伪弧长 + 牛顿校正) ===")
    if system is not None:
        L.append(f"系统: {system.dim} 维, 变量 {list(system.variables)}")
    L.append(f"延续参数: {res['pname']}   分析阶数 α = {a_user:g}"
             + ("" if res["commensurate"] else "   (非同阶, α* 仅作参考)"))
    L.append(f"区间: μ ∈ [{res['mu_start']:g}, {res['mu_end']:g}]   "
             f"方向 {'+1(μ 增)' if res['direction'] > 0 else '-1(μ 减)'}")
    L.append(f"驻点 {len(pts)} 个; ∂f/∂μ "
             f"{'解析求导' if res['exact_dmu'] else '中心差分'}")
    L.append(f"终止原因: {res['stop_reason']}")
    L.append("-" * 66)
    L.append("理论: Caputo 平衡点条件 f(x*,μ)=0 与 α 无关 → 分支同整数阶;")
    L.append("      稳定性(Matignon) ⟺ α < α*(μ) = min_j 2|arg λ_j|/π")
    if pts:
        p0, p1 = pts[0], pts[-1]
        L.append("-" * 66)
        L.append(f"起点  μ={p0['mu']:.10g}  x*=({', '.join(f'{v:.6g}' for v in p0['x'])})")
        L.append(f"      λ: {_ev_str(p0['ev'])}")
        L.append(f"      α*={p0['alpha_star']:.6g}  当前 α 下: {p0['stable']}")
        L.append(f"终点  μ={p1['mu']:.10g}  x*=({', '.join(f'{v:.6g}' for v in p1['x'])})")
        L.append(f"      α*={p1['alpha_star']:.6g}  当前 α 下: {p1['stable']}")
    L.append("-" * 66)

    # 折点
    if res["folds"]:
        L.append(f"[折点 fold]  检出 {len(res['folds'])} 处 (分支在 μ 上折返)")
        for e in res["folds"]:
            a_txt = f"{e['a']:+.6g}" if e["a"] is not None else "n/a"
            L.append(f"   μ = {e['mu']:.10g}   x*=({', '.join(f'{v:.6g}' for v in e['x'])})")
            L.append(f"   λ: {_ev_str(e['ev'])}   折叠系数 a = {a_txt}")
    else:
        L.append("[折点 fold]  区间内未检出")

    # 分支点
    if res["branches"]:
        L.append(f"[分支点 branch]  检出 {len(res['branches'])} 处 "
                 f"(det J 变号且分支不折返 → 有另一支在此相交)")
        for e in res["branches"]:
            L.append(f"   μ = {e['mu']:.10g}   x*=({', '.join(f'{v:.6g}' for v in e['x'])})")
    else:
        L.append("[分支点 branch]  区间内未检出")

    # Hopf(α*=1)
    if res["hopfs"]:
        L.append(f"[Hopf 点 (α*=1)]  检出 {len(res['hopfs'])} 处 "
                 f"(复特征对穿越虚轴, 退化到整数阶 Hopf)")
        for e in res["hopfs"]:
            l1 = "n/a" if e["l1"] is None else f"{e['l1']:+.8f}"
            crit = "" if e["criticality"] is None else f" ({e['criticality']})"
            L.append(f"   μ = {e['mu']:.10g}   ω = {e['omega']:.6g}   l1 = {l1}{crit}")
    else:
        L.append("[Hopf 点 (α*=1)]  区间内未检出")

    # α 分岔点
    if res["across"]:
        L.append(f"[α 分岔点]  α*(μ) = {a_user:g} 处检出 {len(res['across'])} 处")
        for e in res["across"]:
            if e["oscillatory"]:
                kind = (f"振荡型(分数阶 Hopf): ω={e['omega']:.6g}, "
                        f"Re λ={e['re_lam']:+.6g}")
                if e["re_lam"] > 0:
                    kind += "  → Re λ>0, 失稳早于整数阶 Hopf 点"
            else:
                kind = f"静态型: 临界特征值为实数 (Re λ={e['re_lam']:+.6g})"
            L.append(f"   μ = {e['mu']:.10g}   x*=({', '.join(f'{v:.6g}' for v in e['x'])})")
            L.append(f"   {kind}")
    else:
        L.append(f"[α 分岔点]  α*(μ) 在本区间不穿越 α = {a_user:g}")

    # 稳定段
    L.append("-" * 66)
    # 分支折返后 μ 会重复取值, 故稳定段按**延拓顺序(弧长)**分段, 不用 μ 区间
    flags = [p["alpha_star"] > a_user + 1e-12 for p in pts]
    n_stable = sum(flags)
    L.append(f"当前 α = {a_user:g} 下: {n_stable}/{len(pts)} 个驻点满足 "
             f"α*(μ) > α (Matignon 稳定)")
    if n_stable:
        gap = (pts[1]["s"] - pts[0]["s"]) if len(pts) > 1 else 1.0
        segs, cur = [], []
        for i, ok in enumerate(flags):
            if ok:
                if cur and (pts[i]["s"] - pts[cur[-1]]["s"]) > 1.5 * gap:
                    segs.append(cur)
                    cur = []
                cur.append(i)
            elif cur:
                segs.append(cur)
                cur = []
        if cur:
            segs.append(cur)
        for sg in segs:
            mus = [pts[i]["mu"] for i in sg]
            L.append(f"   稳定段(延拓序 #{sg[0] + 1}–#{sg[-1] + 1}): "
                     f"μ ∈ [{min(mus):.6g}, {max(mus):.6g}]")
    L.append("-" * 66)
    L.append("注: 只延拓**平衡点分支**; 分数阶极限环分支需带记忆的周期轨 BVP")
    L.append("    求解器, 不在本模块范围 (α=1 时可用『分岔分析』引擎②)。")
    return "\n".join(L)


# ----------------------------------------------------------------------
# 出图
# ----------------------------------------------------------------------
def branch_figures(res, pname=None, alpha=None, max_comp=3):
    """两张图: ① 分支图(状态分量 vs μ) ② α*(μ) 稳定边界曲线

    用 matplotlib Figure(非 pyplot), 可在后台线程安全创建。
    图内文字一律英文(项目规范)。
    """
    from dynanasys import plotting

    pname = pname or res["pname"]
    alpha = res["alpha"] if alpha is None else float(alpha)
    pts = res["points"]
    figs = []
    if len(pts) < 2:
        fig, ax = plotting.new_fig()
        ax.text(0.5, 0.5, "branch too short to plot", ha="center",
                va="center", transform=ax.transAxes)
        figs.append(("A1 branch (too short)", fig))
        return figs

    mu = np.array([p["mu"] for p in pts])
    X = np.array([p["x"] for p in pts])          # (N, n)

    # --- 图1: 分支图 ---
    fig, ax = plotting.new_fig()
    order = np.argsort(-np.ptp(X, axis=0))[:max_comp]
    colors = ["#1f77b4", "#d62728", "#2ca02c"]
    for j, k in enumerate(order):
        ax.plot(mu, X[:, k], "-", color=colors[j % 3], linewidth=1.2,
                label=f"$x_{k + 1}$")
    # 分岔点标注(用事件自身的状态分量 —— 分支折返后 μ 非单调, 不能对 μ 插值)
    def mark(items, mk, color, label):
        if not items:
            return
        ax.plot([e["mu"] for e in items],
                [e["x"][order[0]] for e in items], mk,
                color=color, markersize=7, markerfacecolor="none",
                markeredgewidth=1.5, label=label, zorder=5)
    mark(res["folds"], "v", "#d62728", "fold")
    mark(res["branches"], "s", "#9467bd", "branch point")
    mark(res["hopfs"], "^", "#2ca02c", "Hopf ($\\alpha^*=1$)")
    mark(res["across"], "o", "#ff7f0e", f"$\\alpha$-bif ($\\alpha^*={alpha:g}$)")
    ax.set_xlabel(f"Parameter ${pname}$")
    ax.set_ylabel("State component")
    ax.set_title("Equilibrium branch continuation (pseudo-arclength)")
    plotting.top_legend(ax, ncol=3, fontsize=7)
    figs.append(("A1 平衡点分支延拓图", fig))

    # --- 图2: α*(μ) 稳定边界 ---
    astar = np.array([p["alpha_star"] for p in pts])
    fig2, ax2 = plotting.new_fig()
    top = min(2.0, max(1.05, float(np.nanmax(astar)) * 1.05))
    ax2.axhspan(0.0, 1.0, color="#e8f4e8", zorder=0)
    ax2.plot(mu, astar, "-", color="#1f77b4", linewidth=1.4,
             label=r"$\alpha^*(\mu)=\min_j\,2|\arg\lambda_j|/\pi$")
    ax2.axhline(alpha, color="#d62728", linestyle="--", linewidth=1.2,
                label=f"$\\alpha={alpha:g}$")
    ax2.axhline(1.0, color="#888888", linestyle=":", linewidth=1.0)
    ax2.text(mu[0], 1.0, " integer-order Hopf", color="#666666",
             fontsize=7, va="bottom")
    for items, mk, color, label in (
            (res["hopfs"], "^", "#2ca02c", "Hopf ($\\alpha^*=1$)"),
            (res["across"], "o", "#ff7f0e", f"$\\alpha$-bif")):
        if items:
            ax2.plot([e["mu"] for e in items],
                     [e["alpha_star"] for e in items], mk, color=color,
                     markersize=8, markerfacecolor="none", markeredgewidth=1.6,
                     label=label, zorder=5)
    ax2.set_ylim(0.0, top)
    ax2.set_xlabel(f"Parameter ${pname}$")
    ax2.set_ylabel(r"Critical order $\alpha^*$")
    ax2.set_title(r"FDE stability boundary $\alpha^*(\mu)$")
    plotting.top_legend(ax2, ncol=2, fontsize=7)
    figs.append(("A1 α* 稳定边界曲线", fig2))
    return figs
