# -*- coding: utf-8 -*-
"""平衡点分支的伪弧长延拓（Keller 算法, 整数阶）

对自治整数阶系统

        ẋ = f(x, μ),      x ∈ Rⁿ,   μ ∈ R

沿参数 μ 对**平衡点分支** Γ = {(μ, x*) : f(x*, μ) = 0} 做严格延拓，
并沿分支定位四类局部分岔点。

为什么需要延拓（而不是扫描）
----------------------------
网格扫描 (bifscan.scan_periods) 是在 μ 网格上逐点求平衡点，它有两个
本质局限：

1. **盲区**：折点附近平衡点成对出现（一个稳定一个不稳定），若网格点
   恰好落在两支之间的空隙，该参数值会被整段跳过；
2. **跳变**：分支在 μ 上折返时，扫描得到的 μ(x) 曲线是断开的，无法
   连成完整分支，也就无法判断"这是同一支的两个片段"。

伪弧长法以**弧长 s** 而非 μ 为步进参数，因此天然可以越过折点。

算法
----
未知量 y = (x, μ) ∈ R^{n+1}，求解增广方程组

        f(x, μ) = 0                     (n 个)
        τ·(y − y_prev) − ds = 0         (1 个, 弧长约束)

τ 为上一驻点的单位切向量，即 [f_x | f_μ] ∈ R^{n×(n+1)} 的零空间向量
（SVD 取最小奇异值对应的右奇异向量，并按连续性定向）。带边 Jacobian

        B = [ f_x   f_μ ]
            [ τ_x   τ_μ ]

在正则点非奇异；**折点处 B 仍非奇异** —— 这正是伪弧长能越过折点的
原因（自然参数法 μ 作为步进参数时此处 Jacobian 奇异）。
分支点处 B 奇异 —— 两类奇异性据此区分。

每步流程：预测（沿切向量外推）→ 带边牛顿校正 → 步长自适应
（校正 ≤3 步则放大 1.6 倍，>10 步则折半）。

分岔点定位
----------
在相邻两驻点的弧长括号上用 Illinois 假位法（带二分回退）求各测试函数
的零点：

======================  =========================  ====================
 分岔类型               测试函数                     判据
======================  =========================  ====================
 fold（折点）            τ_μ                         切向量 μ 分量变号
 branch point（分支点）  det J 的带符号对数            det 变号但 τ_μ 不变号
 Hopf                   复特征对的最大实部           Re λ 变号
 zero-eig（零特征值）    最小 |Re λ|（实特征值）      实特征值穿越 0
======================  =========================  ====================

折点另计算正规型二次系数 a = ½ wᵀH(v,v)（判断折点类型 saddle-node
vs transcritical 的辅助信息）；Hopf 点调用 normalform 算一阶 Lyapunov
系数 l1 判定超临界/亚临界。

已知边界
--------
* 只做**平衡点分支**。极限环分支的严格延拓需要周期轨 BVP 求解器
  （打靶 + Floquet 乘子），不在本模块范围；周期轨的数值定位见
  bifpoint.locate_cycle_bifurcation（网格 + Newton 校正，非延拓）。
* 只延拓单个参数；多参数延拓需改增广维数。
"""
from __future__ import annotations

import numpy as np

__all__ = ["BranchContinuation", "continue_branch", "report", "branch_figures"]


# ----------------------------------------------------------------------
# 稳定性分类（整数阶经典判据, 不用分数阶 Matignon）
# ----------------------------------------------------------------------
def _classify(ev, tol=1e-9):
    """按特征值分类平衡点稳定性。

    Returns
    -------
    (kind, detail)
        kind ∈ {"stable", "saddle", "unstable", "center", "nonhyperbolic"}
    """
    ev = np.asarray(ev, dtype=complex)
    if ev.size == 0:
        return "nonhyperbolic", "无特征值"
    re = ev.real
    im = np.abs(ev.imag)
    scale = max(1.0, float(np.max(np.abs(ev))))
    th = tol * scale
    if np.any(np.abs(re) < th):
        return "nonhyperbolic", "存在零实部特征值"
    if np.all(re < -th):
        return "stable", "全部特征值实部 < 0"
    if np.all(re > th):
        return "unstable", "全部特征值实部 > 0（源点）"
    # 有正有负 => 鞍点
    n_pos = int(np.sum(re > th))
    n_neg = int(np.sum(re < -th))
    if im.max() > th:
        return "saddle", f"{n_pos} 个正实部 / {n_neg} 个负实部（含复对）"
    return "saddle", f"{n_pos} 个正 / {n_neg} 个负"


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

    def __init__(self, system, pname, tol=1e-11,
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
        re = ev.real
        scale = max(1.0, float(np.max(np.abs(ev))))
        th = 1e-9 * scale
        # 复特征对的最大实部(Hopf 测试函数); 只取虚部>0 的那个, 避免共轭重复
        pos = [k for k in range(ev.size)
               if ev[k].imag > 1e-9 * max(1.0, abs(ev[k]))]
        maxre = max((float(ev[k].real) for k in pos), default=-np.inf)
        # 实特征值中最接近虚轴者(零特征值测试函数)
        real_idx = [k for k in range(ev.size)
                    if abs(ev[k].imag) <= 1e-9 * max(1.0, abs(ev[k]))]
        min_abs_re = min((abs(float(ev[k].real)) for k in real_idx),
                         default=np.inf)
        sign_min_re = (np.sign(float(ev[real_idx[0]].real))
                       if real_idx and min_abs_re > 0 else 1.0)
        det_sign, det_log = np.linalg.slogdet(fx)
        B = np.vstack([self._A(x, mu), tau.reshape(1, -1)])
        sv = np.linalg.svd(B, compute_uv=False)
        sing = float(sv[-1] / sv[0]) if sv[0] > 0 else 0.0
        kind, detail = _classify(ev)
        x = np.asarray(x, dtype=float)
        return {
            "s": float(s), "mu": float(mu), "x": x.copy(),
            "y": np.concatenate([x, [float(mu)]]),
            "tau": np.asarray(tau, dtype=float).copy(),
            "ev": ev, "maxre": float(np.max(re)),
            "maxre_cplx": float(maxre),
            "min_abs_re": float(min_abs_re),
            "zero_sign": float(sign_min_re),
            "det_sign": int(det_sign), "det_log": float(det_log),
            "sing": sing, "stable": kind, "stable_detail": detail,
        }

    def _solve_eq(self, x_guess, mu, tol=None, maxit=80):
        """阻尼牛顿求 f(x, mu)=0; 奇异 J 时退到最小两乘步"""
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

        folds, brs, hopfs, zeros = self._detect(pts)
        return {
            "pname": self.pname,
            "exact_dmu": self.exact_dmu,
            "mu_start": mu_start, "mu_end": mu_end,
            "direction": direction, "points": pts,
            "folds": folds, "branches": brs, "hopfs": hopfs,
            "zeros": zeros, "stop_reason": reason,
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

        定向约定: v 的首个非零分量取正(物理不变量是 |a|)。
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
        _u, _s, vh = np.linalg.svd(J.T)
        s2 = np.linalg.svd(J.T, compute_uv=False)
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
                "omega": omega, "l1": l1, "criticality": crit}

    def _zero_info(self, pt):
        """零特征值点(非 Hopf, 即一维零特征根穿越)"""
        ev = pt["ev"]
        k = int(np.argmin(np.abs(ev.real)))
        return {"mu": pt["mu"], "x": pt["x"].copy(), "s": pt["s"],
                "ev": ev, "lam": complex(ev[k])}

    def _detect(self, pts):
        """沿驻点序列找四类分岔点并逐个用 Illinois 求精"""
        folds, brs, hopfs, zeros = [], [], [], []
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
            # --- Hopf: 复对最大实部变号 ---
            if np.isfinite(a["maxre_cplx"]) and np.isfinite(b["maxre_cplx"]) \
                    and a["maxre_cplx"] * b["maxre_cplx"] < 0.0:
                pt = self._refine(a, b, lambda p: p["maxre_cplx"])
                if pt is not None:
                    hopfs.append(self._hopf_info(pt))
            # --- 零特征值: 实特征值穿越 0 (带符号以区分穿越方向) ---
            if np.isfinite(a["min_abs_re"]) and np.isfinite(b["min_abs_re"]):
                za = a["zero_sign"] * (a["min_abs_re"] - 0.0)
                zb = b["zero_sign"] * (b["min_abs_re"] - 0.0)
                if za * zb < 0.0:
                    pt = self._refine(
                        a, b, lambda p: p["zero_sign"] * (p["min_abs_re"] - 0.0))
                    if pt is not None:
                        zeros.append(self._zero_info(pt))
        return folds, brs, hopfs, zeros


# ----------------------------------------------------------------------
# 对外入口
# ----------------------------------------------------------------------
def continue_branch(system, pname, mu_start, mu_end, guess,
                    direction=1, ds0=0.05, ds_max=0.5,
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
    direction : ±1        +1 向 μ 增大方向起步
    ds0, ds_max : float   初始 / 最大弧长步长
    max_points : int      驻点上限
    should_stop : callable | None   返回 True 时中止

    Returns
    -------
    dict，见模块 docstring；用 report() 出文本，branch_figures() 出图。

    Examples
    --------
    >>> import sys; sys.path.insert(0, r"D:/DZG/dynanasys1.0/dynsys10")
    >>> from dynanasys.parser import ODESystem
    >>> from dynanasys.cont import continue_branch, report
    >>> s = ODESystem(["dx/dt = a - x**3 + x",
    ...                "dy/dt = -y"],
    ...               ["x", "y"], {"a": 1.0})
    >>> res = continue_branch(s, "a", -1.0, -0.5, [1.0, 0.0])
    >>> len(res["folds"]) >= 1
    True
    """
    cont = BranchContinuation(system, pname, tol=tol,
                              ds_max=ds_max, max_points=max_points,
                              should_stop=should_stop)
    return cont.run(mu_start, mu_end, guess, direction=direction, ds0=ds0)


# ----------------------------------------------------------------------
# 报告
# ----------------------------------------------------------------------
_KIND_CN = {
    "stable": "渐近稳定（汇）", "saddle": "鞍点", "unstable": "不稳定（源）",
    "center": "中心", "nonhyperbolic": "非双曲",
}


def _ev_str(ev):
    return ", ".join(f"{v.real:+.6g}{v.imag:+.6g}j" for v in ev)


def report(res, system=None):
    """把 continue_branch 结果转成中文报告文本"""
    pts = res["points"]
    pname = res["pname"]
    L = []
    L.append("=" * 68)
    L.append("平衡点分支伪弧长延拓报告")
    L.append("=" * 68)
    L.append(f"延拓参数μ : {pname}")
    L.append(f"参数区间     : {res['mu_start']:g} → {res['mu_end']:g}"
             f"  (方向 {res['direction']:+g})")
    L.append(f"驻点数: {len(pts)}   终止原因: {res['stop_reason']}")
    L.append(f"∂f/∂μ       : {'解析' if res['exact_dmu'] else '中心差分'}")
    if res["n_retry"]:
        L.append(f"校正重试     : {res['n_retry']} 次")

    # ---- 分岔点汇总 ----
    n_f, n_b, n_h, n_z = (len(res["folds"]), len(res["branches"]),
                          len(res["hopfs"]), len(res["zeros"]))
    L.append("")
    L.append(f"检出分岔点:折点 {n_f} · 分支点 {n_b} · "
             f"周期点 {n_h} · 零特征值点 {n_z}")
    L.append("-" * 68)

    if res["folds"]:
        L.append("")
        L.append("【折点 fold】(τ_μ = 0, 分支在 μ 上折返)")
        for i, f in enumerate(res["folds"], 1):
            L.append(f"  {i}. μ = {f['mu']:.10g}   x = {_fmt_x(f['x'])}")
            a = f["a"]
            L.append(f"     二次系数 a = {'—' if a is None else f'{a:+.6g}'}"
                     f"   特征值 {_ev_str(f['ev'])}")

    if res["branches"]:
        L.append("")
        L.append("【分支点 branch point】(det J 变号但 τ_μ 不变号)")
        for i, b in enumerate(res["branches"], 1):
            L.append(f"  {i}. μ = {b['mu']:.10g}   x = {_fmt_x(b['x'])}")
            L.append(f"     特征值 {_ev_str(b['ev'])}")

    if res["hopfs"]:
        L.append("")
        L.append("【周期点 Hopf】(复特征对穿越虚轴)")
        for i, h in enumerate(res["hopfs"], 1):
            crit = {"super": "超临界", "sub": "亚临界"}.get(h["criticality"], "—")
            l1s = "—" if h["l1"] is None else f"{h['l1']:+.6g}"
            L.append(f"  {i}. μ = {h['mu']:.10g}   x = {_fmt_x(h['x'])}")
            L.append(f"     频率 ω = {h['omega']:.6g}   l1 = {l1s}   {crit}")
            L.append(f"     特征值 {_ev_str(h['ev'])}")

    if res["zeros"]:
        L.append("")
        L.append("【零特征值点】(实特征值穿越 0, 非 Hopf)")
        for i, z in enumerate(res["zeros"], 1):
            L.append(f"  {i}. μ = {z['mu']:.10g}   x = {_fmt_x(z['x'])}")
            L.append(f"     λ ≈ {z['lam']:.6g}")

    # ---- 稳定性分布 ----
    L.append("")
    L.append("-" * 68)
    L.append("驻点稳定性分布")
    from collections import Counter
    cnt = Counter(p["stable"] for p in pts)
    for k, c in cnt.most_common():
        L.append(f"  {_KIND_CN.get(k, k):<16} : {c} 个驻点")

    # ---- 分支折返信息 ----
    mus = [p["mu"] for p in pts]
    if max(mus) - min(mus) > 0:
        L.append("")
        L.append(f"分支μ 覆盖范围: [{min(mus):.6g}, {max(mus):.6g}]")
    L.append("=" * 68)
    return "\n".join(L)


def _fmt_x(x, width=68):
    s = "(" + ", ".join(f"{v:+.6g}" for v in np.asarray(x).ravel()) + ")"
    return s[:width]


# ----------------------------------------------------------------------
# 出图
# ----------------------------------------------------------------------
def branch_figures(res, pname=None, max_comp=3):
    """画分支图: μ-x 分岔图(每分量一张) + 最大实部 / τ_μ 诊断图

    Returns
    -------
    list[(标题, Figure)]
    """
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt

    pname = pname or res["pname"]
    pts = res["points"]
    n = len(pts[0]["x"])
    mus = np.array([p["mu"] for p in pts])
    X = np.array([p["x"] for p in pts])

    def _marks(ax):
        """在各分岔类型上打标记"""
        style = [
            ("folds",    "s", "#d62728", "fold"),
            ("branches", "^", "#9467bd", "branch pt"),
            ("hopfs",    "o", "#2ca02c", "Hopf"),
            ("zeros",    "D", "#ff7f0e", "zero eig"),
        ]
        used = set()
        for key, mk, col, lab in style:
            arr = res.get(key) or []
            if not arr:
                continue
            ax.axvline([0], color="none")        # 保持图例顺序稳定
            ax.plot([d["mu"] for d in arr], [0] * len(arr), mk,
                    color=col, markersize=8, linestyle="none", label=lab)
            used.add(lab)

    figs = []

    # ---- 分岔图 μ vs x分量 ----
    for i in range(min(n, max_comp)):
        fig, ax = plt.subplots(figsize=(6.4, 4.2))
        ax.plot(mus, X[:, i], "-", color="#1f77b4", linewidth=1.4)
        _marks(ax)
        ax.set_xlabel(rf"$\mu$ ({pname})", fontsize=11)
        ax.set_ylabel(rf"$x_{i + 1}$", fontsize=11)
        ax.set_title(f"Equilibrium branch: $\\mu$ vs $x_{{{i + 1}}}$",
                     fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right", fontsize=9, framealpha=0.9)
        figs.append((f"延拓分支 μ-{pname} x{i+1}", fig))

    # ---- 稳定性诊断: 最大实部 ----
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(mus, [p["maxre"] for p in pts], "-",
            color="#1f77b4", linewidth=1.4, label=r"$\max_k \mathrm{Re}\lambda_k$")
    ax.axhline(0.0, color="#333", linewidth=0.9, linestyle="--")
    _marks(ax)
    ax.set_xlabel(rf"$\mu$ ({pname})", fontsize=11)
    ax.set_ylabel(r"$\max \mathrm{Re}\lambda$", fontsize=11)
    ax.set_title("Stability along branch", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    figs.append(("延拓 分支稳定性 maxRe", fig))

    # ---- 切向量 μ 分量(折点判据) ----
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    taus = [p["tau"][-1] for p in pts]
    ax.plot(mus, taus, "-", color="#7f7f7f", linewidth=1.2,
            label=r"$\tau_\mu$")
    ax.axhline(0.0, color="#333", linewidth=0.9, linestyle="--")
    ax.set_xlabel(rf"$\mu$ ({pname})", fontsize=11)
    ax.set_ylabel(r"$\tau_\mu$", fontsize=11)
    ax.set_title("Tangent parameter component (fold test)", fontsize=12)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=9, framealpha=0.9)
    figs.append(("延拓切向量 τ_μ", fig))

    return figs
