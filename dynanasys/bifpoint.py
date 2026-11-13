# -*- coding: utf-8 -*-
"""分岔分析 · 引擎②：把「分岔点在哪个区间之间」收敛成一个数，并给出分岔类型

引擎①(bifscan) 只能说"分岔点落在 [p1, p2] 之间"，分辨率受扫描步数限制。
引擎②把这个区间收敛成一个数值，并回答"是什么类型的分岔"。

两类分岔走两条完全不同的路
--------------------------
A. 不动点 → 周期轨（Hopf / 鞍结）
   不动点 x*(p) 用 Newton 迭代沿参数延拓，判据

        g(p) = max Re λ( J(x*(p)) )

   g 过零即失稳。过零的是**共轭复根** → Hopf（超临界则生出稳定极限环）；
   过零的是**实根** → 鞍结 / 叉形（不动点消失，轨迹跳到别的吸引子）。
   只解代数方程 + 算特征值，不积分，又快又准。

B. 周期 n → 周期 m（倍周期 / 鞍结 / Neimark-Sacker）
   1. 从庞加莱截面取周期轨初值猜测 (x0, T)：x0 = 最后一次穿越的**完整状态**，
      T = n × 相邻穿越的平均时间间隔；
   2. Newton 打靶精修（floquet.refine_periodic_orbit），解
          phi_T(x0) − x0 = 0   (n 个)
          x0[k] − 截面值 = 0   (相位约束)
      Jacobi 由单值性矩阵解析给出；带回溯线搜索，否则周期>1 会直接发散；
   3. 单值性矩阵的特征值 = Floquet 乘子 μ_i（必有一个 ≈1 的平凡乘子）；
   4. 沿参数**自然延拓**（上一点的解当下一点的初值），追踪
          g(p) = |μ_lead(p)| − 1
      的过零点，即分岔点。

   判据：μ_lead 穿 −1（实轴）= 倍周期；穿 +1 = 鞍结；
        共轭复根穿单位圆 = Neimark-Sacker（拟周期）。

为什么不直接对扫描出的"吸引子上的点"算乘子
------------------------------------------
吸引子上的点只是**渐近**在周期轨上，不是精确周期轨。μ 对 x0 与 T 极敏感，
未精修时平凡乘子会偏离 1 一大截，非平凡乘子更是完全没有意义。
Newton 打靶是绕不过去的一步 —— 这也是引擎②唯一的新算法。

本模块不修改 engine.py / floquet.py，只是它们的上层编排。
"""
from __future__ import annotations

import numpy as np

from . import engine
from . import floquet
from . import bifscan

__all__ = [
    "orbit_guess", "branch_at", "track_branch",
    "equilibrium_guess", "eq_branch", "locate_hopf",
    "locate_cycle_bifurcation", "analyze_transitions",
    "format_bifurcation_report",
    "BTYPE_CN",
]

BTYPE_CN = {
    "period-doubling": "倍周期分岔 (flip)",
    "saddle-node": "鞍结分岔 (fold)",
    "Neimark-Sacker": "Neimark-Sacker (拟周期)",
    "hopf": "Hopf 分岔",
    "fold-eq": "平衡点鞍结/叉形分岔",
    "none": "未分岔",
}


# ======================================================================
# 通用小工具
# ======================================================================
def _params_at(system, pname, value):
    """返回把 pname 换成 value 之后的参数向量"""
    pnames = list(system.param_names)
    if pname not in pnames:
        raise ValueError(f"{pname!r} 不在系统参数 {pnames} 中")
    k = pnames.index(pname)
    q = [system.params[p] for p in pnames]
    q[k] = float(value)
    return q


def _plane_index(system, plane_var):
    if isinstance(plane_var, int):
        return int(plane_var)
    s = str(plane_var)
    if s in system.variables:
        return system.variables.index(s)
    return int(s)


# ======================================================================
# B. 周期轨分支
# ======================================================================
def orbit_guess(system, ic, plane_var="z", plane_val=0.0, direction="up",
                t_trans=500.0, t_win=1500.0, dt=0.005, period=1):
    """从庞加莱截面提取周期轨初值猜测 (x0, T)

    x0 = 最后一次满足方向条件的穿越点的**完整状态**（n 维，不只是记录分量）；
    T  = period × 后段相邻穿越的平均时间间隔。

    period 是引擎①判出的周期数：截面上的"相邻两次穿越"间隔其实是
    T/n，所以完整周期要乘回去 —— 少了这一步，周期 2 的轨会按周期 1 去打靶，
    必然发散（调试时在这里栽过：T 一直是 5.75 而不是 11.53）。
    """
    # dt 必须传下去, 否则积分恒用 simulate 的默认 0.005(与 engine.poincare_section
    # 同一个坑, v1.5.1 一并修)。
    t, traj = engine.simulate(system, ic, t_trans + t_win,
                              n_points=int((t_trans + t_win) / dt) + 1,
                              dt=dt)
    pv = _plane_index(system, plane_var)
    i0 = int(np.searchsorted(t, t_trans))
    seq = traj[pv, i0:] - float(plane_val)
    if seq.size < 3:
        return None
    if direction == "up":
        m = (seq[:-1] <= 0) & (seq[1:] > 0)
    elif direction == "down":
        m = (seq[:-1] >= 0) & (seq[1:] < 0)
    else:
        m = (seq[:-1] * seq[1:]) <= 0
    idx = np.nonzero(m)[0]
    if idx.size < 3:
        return None

    def state_at(i):
        z0, z1 = seq[i], seq[i + 1]
        fr = -z0 / (z1 - z0) if (z1 - z0) != 0 else 0.0
        st = traj[:, i0 + i] + fr * (traj[:, i0 + i + 1] - traj[:, i0 + i])
        tt = t[i0 + i] + fr * (t[i0 + i + 1] - t[i0 + i])
        return st, tt

    x0, _ = state_at(int(idx[-1]))
    # 用最靠近末尾的若干个穿越来估间隔（线性插值到精确穿越时刻更准）
    tt = np.array([state_at(int(i))[1] for i in idx])
    dts = np.diff(tt)
    k = min(len(dts), 20)
    dT = float(np.mean(dts[-k:]))
    if not np.isfinite(dT) or dT <= 0:
        return None
    return np.asarray(x0, dtype=float), dT * max(1, int(period))


def branch_at(system, pname, value, plane_var="z", plane_val=0.0,
              direction="up", ic=None, t_trans=500.0, t_win=1500.0,
              dt=0.005, period=1, guess=None):
    """在单个参数值上: Newton 打靶精修周期轨 + Floquet 乘子

    guess=(x0, T) 给定时用它作初值（延拓），否则从截面重新提取。
    返回 dict，含 ok / p / x0 / T / mus / lead / max_abs / btype 等。
    """
    bifscan.check_integer_order(system)
    P = _params_at(system, pname, value)
    f, jac = floquet.system_fjac(system, P)
    k = _plane_index(system, plane_var)

    if guess is None:
        # ★ 关键(v1.5.1 修复): orbit_guess 是用 **system 本身** 积分的,
        #   而 _params_at() 只是**返回**新参数向量, 并不改写 system.params ——
        #   若不在这里临时把参数设成 value, 初值就是在"别的参数值"的吸引子上
        #   取出来的。后果很隐蔽:
        #     * 目标值离 system 当前值近时碰巧能收敛(所以这个 bug 藏了很久);
        #     * 稍远就发散(实测 dt=0.01 时 4 个里挂 3 个);
        #     * 最糟的是会**收敛到错误的周期** —— target=2.0 时收敛到
        #       T=1.501996 的伪解, 而正确解是 T=2.868640。这是静默错答案。
        #   同步参数后: 4 个目标值在 dt=0.005 / 0.01 下全部收敛,
        #   残差 ≤2e-15, 且 T 值与 dt 无关。
        _old = system.params.get(pname)
        system.params[pname] = float(value)
        try:
            og = orbit_guess(system, ic, plane_var, plane_val, direction,
                             t_trans, t_win, dt, period)
        except Exception as exc:
            return {"ok": False, "p": float(value),
                    "reason": f"周期轨初值提取异常: {exc}"}
        finally:
            if _old is not None:
                system.params[pname] = _old
        if og is None:
            return {"ok": False, "p": float(value),
                    "reason": "截面穿越点不足，无法给出周期轨初值"}
        x0g, Tg = og
    else:
        x0g, Tg = guess

    try:
        res = floquet.analyze_periodic_orbit(
            f, x0g, Tg, plane_index=k, plane_val=float(plane_val), jac=jac)
    except RuntimeError as exc:
        # 用户中止要原样往上抛, 不能被当成"打靶失败"吞掉
        if "中止" in str(exc):
            raise
        return {"ok": False, "p": float(value), "reason": str(exc)}
    except Exception as exc:
        return {"ok": False, "p": float(value), "reason": str(exc)}

    sh = res.get("shoot") or {}
    return {
        "ok": bool(sh.get("converged", False)),
        "p": float(value),
        "x0": np.asarray(res["x0"], dtype=float),
        "T": float(res["T"]),
        "residual": float(sh.get("residual", float("nan"))),
        "n_iter": int(sh.get("n_iter", 0)),
        "mus": np.asarray(res["mus"]),
        "nontrivial": np.asarray(res["nontrivial"]),
        "trivial": complex(res["trivial"]),
        "lead": complex(res["lead"]),
        "max_abs": float(res["max_abs"]),
        "btype": res["btype"],
        "stable": bool(res["stable"]),
        "period": int(period),
    }


def track_branch(system, pname, p_values, plane_var="z", plane_val=0.0,
                 direction="up", ic=None, t_trans=500.0, t_win=1500.0,
                 dt=0.005, period=1, guess=None, token=None):
    """沿参数列表做自然延拓（上一点的解当下一点的初值）"""
    out = []
    g = guess
    for v in p_values:
        if token is not None:
            token.check()
        it = branch_at(system, pname, v, plane_var, plane_val, direction,
                       ic, t_trans, t_win, dt, period, guess=g)
        if it["ok"]:
            g = (it["x0"], it["T"])
        out.append(it)
    return out


def locate_cycle_bifurcation(system, pname, pa, pb, plane_var="z",
                             plane_val=0.0, direction="up", ic=None,
                             t_trans=500.0, t_win=1500.0, dt=0.005,
                             period=1, n_scan=5, tol=1e-8, max_iter=40,
                             token=None):
    """在 [pa, pb] 内定位周期轨分岔点

    三步:
      1. 在 pa 处从截面取初值，打靶得到该分支上的一点;
      2. **步进延拓**到 pb（每步用上一点的解当初值）—— 直接从 pa 跳到
         pb 时 Newton 可能收敛到别的分支或干脆发散, 步进能贴住同一条支;
      3. 在 g(p) = |μ_lead| − 1 变号的那一步内做**割线 + 二分**收敛。

    返回 dict: found / at / btype / lead / T / x0 / history
    """
    a = branch_at(system, pname, pa, plane_var, plane_val, direction,
                  ic, t_trans, t_win, dt, period)
    if not a["ok"]:
        return {"found": False, "reason": f"p={pa:g} 处打靶失败: "
                                          f"{a.get('reason', '')}"}

    def _g(it):
        return it["max_abs"] - 1.0

    hist = [a]
    grid = np.linspace(float(pa), float(pb), max(2, int(n_scan) + 1))[1:]
    ga = _g(a)
    lo, hi, glo, ghi = None, None, None, None
    for v in grid:
        if token is not None:
            token.check()
        it = branch_at(system, pname, v, plane_var, plane_val, direction,
                       ic, t_trans, t_win, dt, period,
                       guess=(hist[-1]["x0"], hist[-1]["T"]))
        hist.append(it)
        if not it["ok"]:
            break
        gv = _g(it)
        if ga * gv <= 0:
            # 夹住了: hist[-2] 与 hist[-1] 异号
            lo, hi = hist[-2], it
            glo, ghi = _g(hist[-2]), gv
            break

    if lo is None:
        last = hist[-1]
        if not last.get("ok"):
            return {"found": False,
                    "reason": f"延拓到 p={last.get('p', float('nan')):g} "
                              f"处打靶失败: {last.get('reason', '')}",
                    "history": hist}
        return {"found": False,
                "reason": f"g=|μ|−1 全程同号 ({ga:+.4e} → {_g(last):+.4e})，"
                          f"该分支在此区间内未穿越单位圆", "history": hist}

    if glo > ghi:                      # 统一成 glo<0<=ghi
        lo, hi, glo, ghi = hi, lo, ghi, glo
    mid = None
    for _ in range(int(max_iter)):
        if abs(hi["p"] - lo["p"]) <= tol:
            break
        if token is not None:
            token.check()
        # 割线步（g 关于 p 近似线性，收敛快）；落在区间外则退回二分
        if abs(ghi - glo) > 1e-300:
            pm = lo["p"] - glo * (hi["p"] - lo["p"]) / (ghi - glo)
        else:
            pm = 0.5 * (lo["p"] + hi["p"])
        if not (min(lo["p"], hi["p"]) + 1e-12
                < pm < max(lo["p"], hi["p"]) - 1e-12):
            pm = 0.5 * (lo["p"] + hi["p"])
        # 初值: 从同号的那一侧延拓（那一侧的解与它更接近）
        src = lo if glo * (pm - lo["p"]) >= 0 else hi
        mid = branch_at(system, pname, pm, plane_var, plane_val, direction,
                        ic, t_trans, t_win, dt, period,
                        guess=(src["x0"], src["T"]))
        hist.append(mid)
        if not mid["ok"]:
            # 打靶失败: 退一步改用二分中点
            pm = 0.5 * (lo["p"] + hi["p"])
            mid = branch_at(system, pname, pm, plane_var, plane_val,
                            direction, ic, t_trans, t_win, dt, period,
                            guess=(src["x0"], src["T"]))
            hist.append(mid)
            if not mid["ok"]:
                break
        gm = _g(mid)
        if gm < 0:
            lo, glo = mid, gm
        else:
            hi, ghi = mid, gm

    if mid is None or not mid["ok"]:
        return {"found": False, "reason": "迭代中打靶失败", "history": hist}
    # 诚实性检查(v1.5.1): 分岔点的定义就是 |μ_lead| = 1。
    # 若迭代退出时 |μ|−1 仍显著非零, 说明延拓途中**分支跳了**(典型: 从周期 2
    # 跳到周期 4), 两端"变号"是假象 —— 实测出现过给出 μ=+1.464 却标成
    # "鞍结分岔"的情况。宁可报未定位, 也不要拿一个假分岔点糊弄人。
    if abs(_g(mid)) > 1e-3:
        return {"found": False,
                "reason": f"迭代结束时 |μ|−1 = {_g(mid):+.3e} ≠ 0，"
                          f"该分支未真正穿越单位圆（可能是延拓中跳了分支）",
                "history": hist}
    # 用穿越那一刻的乘子判类型
    bt = _classify_crossing(mid)
    return {"found": True, "at": float(mid["p"]),
            "btype": bt, "lead": mid["lead"], "mus": mid["nontrivial"],
            "T": mid["T"], "x0": mid["x0"], "residual": mid["residual"],
            "period": period, "history": hist,
            "bracket": (float(min(lo["p"], hi["p"])),
                        float(max(lo["p"], hi["p"])))}


def _classify_crossing(it):
    """按穿越单位圆的方式判分岔类型"""
    nt = np.asarray(it["nontrivial"])
    if nt.size == 0:
        return "none"
    a = np.abs(nt)
    i = int(np.argmax(a))
    mu = nt[i]
    if abs(mu.imag) < 1e-6 * max(1.0, abs(mu)):
        return "period-doubling" if mu.real < 0 else "saddle-node"
    return "Neimark-Sacker"


# ======================================================================
# A. 不动点分支（Hopf / 鞍结）
# ======================================================================
def _newton_eq(f, jac, x0, n_iter=80, tol=1e-13):
    """解 f(0, x) = 0（带阻尼的 Newton）"""
    x = np.asarray(x0, dtype=float).copy()
    res = np.inf
    for _ in range(int(n_iter)):
        F = np.asarray(f(0.0, x), dtype=float)
        res = float(np.max(np.abs(F)))
        if res < tol:
            break
        try:
            J = np.asarray(jac(0.0, x), dtype=float)
            dx = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            try:
                dx = np.linalg.lstsq(J, -F, rcond=None)[0]
            except Exception:
                break
        ok = False
        for damp in (1.0, 0.5, 0.25, 0.1):
            xn = x + damp * dx
            rn = float(np.max(np.abs(np.asarray(f(0.0, xn), dtype=float))))
            if rn < res:
                x, res = xn, rn
                ok = True
                break
        if not ok:
            break
    return x, res


def equilibrium_guess(system, ic, t_trans=500.0, t_win=1500.0, dt=0.005):
    """取轨迹末端作为不动点初值（轨迹已收敛到不动点时才有效）"""
    t, traj = engine.simulate(system, ic, t_trans + t_win,
                              n_points=int((t_trans + t_win) / dt) + 1)
    return np.asarray(traj[:, -1], dtype=float)


def eq_branch(system, pname, p_values, x_guess, token=None):
    """沿参数延拓不动点，返回 [(p, x*, max Re λ, eigs), ...]"""
    out = []
    xg = np.asarray(x_guess, dtype=float)
    for v in p_values:
        if token is not None:
            token.check()
        P = _params_at(system, pname, v)
        f, jac = floquet.system_fjac(system, P)
        x, res = _newton_eq(f, jac, xg)
        if not np.isfinite(res) or res > 1e-8 * (1.0 + float(np.max(np.abs(x)))):
            out.append({"ok": False, "p": float(v), "reason": "Newton 不收敛"})
            continue
        try:
            ev = np.linalg.eigvals(np.asarray(jac(0.0, x), dtype=float))
        except Exception as exc:
            out.append({"ok": False, "p": float(v), "reason": str(exc)})
            continue
        xg = x
        out.append({"ok": True, "p": float(v), "x": x,
                    "eigs": ev, "max_re": float(np.max(np.real(ev))),
                    "residual": res})
    return out


def locate_hopf(system, pname, pa, pb, x_guess, tol=1e-10, max_iter=60,
                token=None):
    """在 [pa, pb] 内定位不动点失稳点（Hopf / 鞍结）

    判据 g(p) = max Re λ(J(x*(p)))，二分 + 割线收敛。
    用**过零那一对特征值的虚部**区分 Hopf（复根）与鞍结（实根）。
    """
    def _at(v, xg):
        P = _params_at(system, pname, v)
        f, jac = floquet.system_fjac(system, P)
        x, res = _newton_eq(f, jac, xg)
        if not np.isfinite(res) or res > 1e-8 * (1.0 + float(np.max(np.abs(x)))):
            return None
        ev = np.linalg.eigvals(np.asarray(jac(0.0, x), dtype=float))
        return {"p": float(v), "x": x, "eigs": ev,
                "max_re": float(np.max(np.real(ev)))}

    # 步进延拓: 每步用上一步的不动点当初值, 贴住同一条分支
    a = _at(pa, x_guess)
    if a is None:
        return {"found": False, "reason": f"p={pa:g} 处不动点 Newton 失败"}
    ga = a["max_re"]
    lo, hi, glo, ghi = None, None, None, None
    prev, gprev = a, ga
    for v in np.linspace(float(pa), float(pb), 7)[1:]:
        if token is not None:
            token.check()
        it = _at(v, prev["x"])
        if it is None:
            break
        gv = it["max_re"]
        if gprev * gv <= 0:
            lo, hi, glo, ghi = prev, it, gprev, gv
            break
        prev, gprev = it, gv

    if lo is None:
        return {"found": False,
                "reason": f"max Re λ 全程同号 ({ga:+.4e} → {gprev:+.4e})，"
                          f"不动点在此区间内未失稳"}

    if glo > ghi:                      # 统一成 glo<0<=ghi
        lo, hi, glo, ghi = hi, lo, ghi, glo
    mid = None
    for _ in range(int(max_iter)):
        if abs(hi["p"] - lo["p"]) <= tol:
            break
        if token is not None:
            token.check()
        if abs(ghi - glo) > 1e-300:
            pm = lo["p"] - glo * (hi["p"] - lo["p"]) / (ghi - glo)
        else:
            pm = 0.5 * (lo["p"] + hi["p"])
        if not (min(lo["p"], hi["p"]) < pm < max(lo["p"], hi["p"])):
            pm = 0.5 * (lo["p"] + hi["p"])
        m = _at(pm, lo["x"] if abs(pm - lo["p"]) <= abs(pm - hi["p"])
                else hi["x"])
        if m is None:
            pm = 0.5 * (lo["p"] + hi["p"])
            m = _at(pm, lo["x"])
            if m is None:
                break
        if m["max_re"] < 0:
            lo, glo = m, m["max_re"]
        else:
            hi, ghi = m, m["max_re"]
        mid = m

    if mid is None:
        return {"found": False, "reason": "迭代中不动点 Newton 失败"}
    ev = mid["eigs"]
    i = int(np.argmax(np.real(ev)))
    lam = ev[i]
    hopf = abs(lam.imag) > 1e-8 * max(1.0, abs(lam))
    return {"found": True, "at": float(mid["p"]),
            "btype": "hopf" if hopf else "fold-eq",
            "lambda": complex(lam), "eigs": ev, "x": mid["x"],
            "bracket": (float(min(lo["p"], hi["p"])),
                        float(max(lo["p"], hi["p"])))}


# ======================================================================
# 编排: 对扫描出的每个分岔点逐个精修
# ======================================================================
def analyze_transitions(scan, system, ic, t_trans=500.0, t_win=1500.0,
                        dt=0.005, only_sharp=True, token=None):
    """对 bifscan.scan_periods 给出的每个分岔点做精确定位

    scan["bif_points"] 每项需含 at / from_n / to_n / from_lo / from_hi /
    to_lo / to_hi（见 bifscan.scan_periods）。
    """
    bifscan.check_integer_order(system)
    pname = scan["pname"]
    plane = scan.get("plane")
    pval = scan.get("plane_val", 0.0)
    direction = scan.get("direction", "up")
    out = []

    for b in scan["bif_points"]:
        if token is not None:
            token.check()
        if only_sharp and not b.get("sharp"):
            out.append({"skip": True, "rough": b["at"],
                        "from_n": b["from_n"], "to_n": b["to_n"],
                        "reason": "单点段，粗略定位可信度低，已跳过"})
            continue

        pa = 0.5 * (b.get("from_lo", b["lo"]) + b.get("from_hi", b["lo"]))
        pb = 0.5 * (b.get("to_lo", b["hi"]) + b.get("to_hi", b["hi"]))

        # 单个分岔点失败不能拖垮整批：两条路都各自兜住异常，
        # 结果里记下原因，剩下的继续算完。
        if b["from_n"] == bifscan.STABLE_FP:
            # 不动点 → 周期轨: 走 A 路（不动点特征值）
            r = None
            try:
                # 与 branch_at 同理: equilibrium_guess 用 system 积分,
                # 必须先把参数设到 pa(不动点段的中点), 否则初值来自别的参数点。
                _old = system.params.get(pname)
                system.params[pname] = float(pa)
                try:
                    xg = equilibrium_guess(system, ic, t_trans, t_win, dt)
                finally:
                    if _old is not None:
                        system.params[pname] = _old
                r = locate_hopf(system, pname, pa, pb, xg, token=token)
            except RuntimeError:
                raise                      # 用户中止: 直接往外抛
            except Exception as exc:
                r = {"found": False, "reason": f"不动点延拓异常: {exc}"}
            r.update({"rough": b["at"], "from_n": b["from_n"],
                      "to_n": b["to_n"], "kind": "eq"})
            out.append(r)
            continue

        if b["from_n"] >= 1:
            # 周期 n → 周期 m: 走 B 路（打靶 + Floquet）
            try:
                r = locate_cycle_bifurcation(
                    system, pname, pa, pb, plane_var=plane, plane_val=pval,
                    direction=direction, ic=ic, t_trans=t_trans,
                    t_win=t_win, dt=dt, period=int(b["from_n"]),
                    token=token)
            except RuntimeError:
                raise                      # 用户中止: 直接往外抛
            except Exception as exc:
                r = {"found": False, "reason": f"周期轨打靶异常: {exc}"}
            r.update({"rough": b["at"], "from_n": b["from_n"],
                      "to_n": b["to_n"], "kind": "cycle"})
            out.append(r)
            continue

        out.append({"skip": True, "rough": b["at"],
                    "from_n": b["from_n"], "to_n": b["to_n"],
                    "reason": "起点不是周期轨也不是不动点"
                              f"（{bifscan.label(b['from_n'])}），无法处理"})
    return out


# ======================================================================
# 报告
# ======================================================================
def format_bifurcation_report(items, pname, rough_list=None):
    """把 analyze_transitions 的结果排成文本"""
    L = []
    L.append("")
    L.append("=" * 66)
    L.append(f"精确分岔点 · 引擎②（Newton 打靶 + Floquet 乘子 / 不动点特征值）")
    L.append("=" * 66)
    L.append(f"{'粗糙定位':>10}  {'精确值':>12}   {'分岔类型':<24}判据")
    L.append("-" * 66)
    nok = 0
    for r in items:
        if r.get("skip") or not r.get("found"):
            r0 = r.get("rough", float("nan"))
            why = r.get("reason", "")
            L.append(f"{r0:>10.4f}  {'—':>12}   {'(未定位)':<24}{why[:40]}")
            continue
        nok += 1
        bt = BTYPE_CN.get(r.get("btype"), r.get("btype", ""))
        rough = r.get("rough", float("nan"))
        extra = ""
        if r.get("kind") == "cycle":
            mu = r.get("lead")
            absn = np.abs(r.get("mus", np.array([])))
            extra = (f"μ={mu.real:+.6f}{mu.imag:+.6f}j  "
                     f"|μ|=[{', '.join(f'{v:.6f}' for v in absn)}]  "
                     f"T={r.get('T', float('nan')):.6f}")
        else:
            lam = r.get("lambda")
            extra = (f"λ={lam.real:+.6e}{lam.imag:+.6e}j  "
                     f"x*=[{', '.join(f'{v:+.4f}' for v in r.get('x', []))}]")
        L.append(f"{rough:>10.4f}  {r['at']:>12.6f}   {bt:<24}{extra}")
    L.append("-" * 66)
    L.append(f"共 {len(items)} 个候选分岔点，成功定位 {nok} 个。")
    return "\n".join(L)
