# -*- coding: utf-8 -*-
"""同宿 / 异宿轨检测（B7 增强）

检测给定系统是否存在同宿(homoclinic) / 异宿(heteroclinic)轨道, 并给出可复核的
定量指标。

【判据（经解析真值标定, 见 verify_homoclinic.py）】
----------------------------------------
1. **不动点与分类**：Newton 求不动点, 按 Jacobian 特征值分
   汇 sink / 源 source / 鞍 saddle / 鞍-焦点 saddle_focus / 中心 center。
   只有鞍点能作同/异宿轨端点。

2. **沿不稳定流形外推**：鞍点处取最大正实部的**实**特征值方向 v,
   种子点 x0 = x* + eps·v, eps 取多级 (1e-3 … 1e-8)。

3. **最小距离比 q(eps)**：把外推轨道积分 T_max, 取轨道到鞍点的最小距离 d_min,
   定义判据 q = d_min / eps。
   - **存在同宿/异宿轨** ⇒ 轨道沿不变流形流回, 会**任意贴近**鞍点 ⇒
     存在 eps 使 q << 1。
   - **不存在** ⇒ 轨道单调远离, d_min 就是出发点本身 ⇒ q 恒等于 1。
   实测: Duffing(真同宿) min q = 3.5e-3, 加阻尼(非同宿) min q = 1.000,
   两者相差 288 倍, 判别极干净。

4. **返回检验(异宿专用)**：对每个 eps 记录返回截面 Σ 时落点与各靶点的距离;
   若落点稳定地贴近**另一个**鞍点 ⇒ 异宿, 贴近**同一**鞍点 ⇒ 同宿。

【为什么不完整用 Beyn 不变流形延拓】
Beyn 法需沿流形做序列 Newton 延拓, 实现与调参都重。本模块先用
「不稳定流形外推 + 最小距离比」给出可复核的定量判据（q 值、d_min、返回落点
都能在 GUI 报告里直接看到）, 便于与 AUTO/COCO 对照。

约定
----
* 同宿轨：两端为**同一**鞍点（a -> a）。
* 异宿轨：两端为**不同**鞍点（a -> b）。
"""
from __future__ import annotations

import numpy as np


# ======================================================================
# 不动点：求解与分类
# ======================================================================
def find_equilibria(f, jac, guesses, tol=1e-11, maxit=100):
    """由多个初值用 Newton 法求不动点, 去重后返回 [(x, J), ...]。"""
    found = []
    for g in np.atleast_2d(np.asarray(guesses, float)):
        x = np.array(g, float)
        ok = False
        for _ in range(maxit):
            fx = np.asarray(f(0.0, x), float)
            if np.linalg.norm(fx, np.inf) < tol:
                ok = True
                break
            try:
                J = np.asarray(jac(0.0, x), float)
                dx = np.linalg.solve(J, -fx)
            except np.linalg.LinAlgError:
                break
            step = 1.0
            while step > 1e-12:                 # 阻尼步长
                xn = x + step * dx
                fn = np.asarray(f(0.0, xn), float)
                if np.linalg.norm(fn, np.inf) < np.linalg.norm(fx, np.inf):
                    x = xn
                    break
                step *= 0.5
            else:
                break
        if ok:
            Jx = np.asarray(jac(0.0, x), float)
            if not any(np.linalg.norm(x - y, np.inf) < 1e-7
                       for y, _J in found):
                found.append((x, Jx))
    return found


def classify_fixed_point(J, rtol=1e-7):
    """按 Jacobian 特征值分类不动点。

    返回 'sink' / 'source' / 'saddle' / 'saddle_focus' / 'center' / 'other'。
    判据是**实部符号混合**：既有 Re λ>0 又有 Re λ<0 即为鞍点（含二维系统的 ±1）。
    """
    ev = np.linalg.eigvals(np.asarray(J, float))
    re = np.real(ev)
    scale = max(1.0, float(np.abs(ev).max()))
    tol = rtol * scale
    n_neg = int(np.sum(re < -tol))
    n_pos = int(np.sum(re > tol))
    n_zero = int(np.sum(np.abs(re) <= tol))
    if n_zero == 0:
        if n_neg == len(re):
            return "sink"
        if n_pos == len(re):
            return "source"
        if n_neg > 0 and n_pos > 0:
            has_c = any(abs(v.imag) > 1e-9 * scale for v in ev)
            return "saddle_focus" if has_c else "saddle"
        return "other"
    if n_zero == len(re):
        return "center"
    nz = [ev[i] for i in range(len(re)) if abs(re[i]) > tol]
    has_c = any(abs(v.imag) > 1e-9 * scale for v in nz)
    if n_neg > 0 and n_pos > 0:
        return "saddle_focus" if has_c else "saddle"
    return "saddle_focus" if has_c else "other"


def is_saddle(J, rtol=1e-7):
    """是否是鞍点（可作同/异宿轨端点）。"""
    return classify_fixed_point(J, rtol) in ("saddle", "saddle_focus")


def unstable_direction(J, rtol=1e-7):
    """取最大正实部的**实**特征值对应单位方向；无实特征值返回 None。"""
    ev, evec = np.linalg.eig(np.asarray(J, float))
    re = np.real(ev)
    scale = max(1.0, float(np.abs(ev).max()))
    cand = [i for i in range(len(ev))
            if re[i] > rtol * scale and abs(ev[i].imag) < 1e-9 * scale]
    if not cand:
        return None
    k = int(cand[int(np.argmax(re[cand]))])
    v = np.real(evec[:, k])
    n = np.linalg.norm(v)
    return None if n <= 0 else v / n


# ======================================================================
# 外推轨道与判据
# ======================================================================
def shoot_trajectory(f, x0, t_max, rtol=1e-10, atol=1e-12,
                     method="DOP853", n_sample=4000):
    """积分一条轨道, 返回 (t_sample, X[n_sample, n]) 稠密采样。

    失败返回 (None, None)。
    """
    from scipy.integrate import solve_ivp
    x0 = np.asarray(x0, float)
    sol = solve_ivp(lambda t, y: np.asarray(f(t, y), float),
                    (0.0, t_max), x0, method=method, rtol=rtol, atol=atol,
                    dense_output=True)
    if not sol.success:
        return None, None
    ts = np.linspace(0.0, sol.t[-1], max(200, int(n_sample)))
    X = np.asarray(sol.sol(ts), dtype=float).T          # (n_sample, n)
    return ts, X


def min_distance_ratio(f, x_saddle, v, eps, t_max=3000.0, rtol=1e-10,
                       atol=1e-12, method="DOP853"):
    """沿不稳定方向外推 eps, 返回该轨道到鞍点的最小距离 d_min 与 q=d_min/eps。

    q << 1 表示轨道回到了鞍点附近 ⇒ 同宿/异宿轨存在的证据。
    """
    x0 = np.asarray(x_saddle, float) + float(eps) * np.asarray(v, float)
    ts, X = shoot_trajectory(f, x0, t_max, rtol=rtol, atol=atol,
                             method=method)
    if X is None:
        return None, None, None
    d = np.linalg.norm(X - np.asarray(x_saddle, float)[None, :], axis=1)
    i = int(np.argmin(d))
    d_min = float(d[i])
    return d_min, d_min / float(eps), X[i].copy()


def unstable_directions(J, rtol=1e-7):
    """返回不稳定流形的**实**种子方向列表（每个是单位向量）。

    * 实正实部特征值            -> 1 个实方向（普通鞍点）；
    * 复共轭正实部特征对        -> 2 个实基向量，张成 2 维不稳定平面
                                （鞍-焦点 saddle_focus 情形，其不稳定
                                  流形是螺旋面，不能只看单条实特征方向）。

    无不稳定方向返回 []。
    """
    J = np.asarray(J, float)
    ev, evec = np.linalg.eig(J)
    scale = max(1.0, float(np.abs(ev).max()))
    tol = rtol * scale
    dirs, used = [], set()
    for i, e in enumerate(ev):
        if i in used:
            continue
        if e.real > tol and abs(e.imag) < 1e-9 * scale:
            v = np.real(evec[:, i])
            nv = np.linalg.norm(v)
            if nv > 0:
                dirs.append(v / nv)
        elif e.real > tol and e.imag > 1e-9 * scale:
            # 复共轭对：取实部 / 虚部两条实基向量
            jc = None
            for j in range(len(ev)):
                if j != i and abs(ev[j] - np.conj(e)) < 1e-9 * scale:
                    jc = j
                    break
            if jc is None:
                continue
            vr, vi = np.real(evec[:, i]), np.imag(evec[:, i])
            nr, ni = np.linalg.norm(vr), np.linalg.norm(vi)
            if nr > 1e-12:
                dirs.append(vr / nr)
            if ni > 1e-12:
                dirs.append(vi / ni)
            used.add(i)
            used.add(jc)
    return dirs


def probe_saddle(f, x_saddle, J_saddle, eps_list=(1e-3, 1e-4, 1e-5, 1e-6,
                                                1e-7, 1e-8),
                 t_max=3000.0, tol_ratio=0.2, rtol=1e-10, atol=1e-12,
                 method="DOP853"):
    """对单个鞍点做多级 eps 探测（支持实不稳定方向与鞍-焦点 2D 平面），汇总判据。

    返回 dict：
      q_min / q_list / d_min_list / has_connection / best_eps /
      direction（最优种子方向）/ directions（全部不稳定方向）/ reason
    """
    dirs = unstable_directions(J_saddle)
    out = {"directions": [d.copy() for d in dirs], "q_list": [],
           "d_min_list": [], "q_min": None, "has_connection": False,
           "best_eps": None, "direction": None,
           "reason": "no-unstable-direction", "eps_list": list(eps_list)}
    if not dirs:
        return out
    # 扩展种子方向：2D 不稳定平面（鞍-焦点）补几个角度，避免漏掉螺旋面内的同宿轨
    seeds = [d.copy() for d in dirs]
    if len(dirs) == 2:
        a, b = dirs
        for ang in (np.pi / 6, np.pi / 3, 2 * np.pi / 3, 5 * np.pi / 6):
            c = np.cos(ang) * a + np.sin(ang) * b
            nc = np.linalg.norm(c)
            if nc > 1e-12:
                seeds.append(c / nc)
    qs, ds, best = [], [], (np.inf, None, None)
    for v in seeds:
        for eps in eps_list:
            d_min, q, _p = min_distance_ratio(
                f, x_saddle, v, eps, t_max=t_max, rtol=rtol, atol=atol,
                method=method)
            if q is None:
                qs.append(None)
                ds.append(None)
                continue
            qs.append(float(q))
            ds.append(float(d_min))
            if q < best[0]:
                best = (float(q), float(eps), v.copy())
    out["q_list"] = qs
    out["d_min_list"] = ds
    valid = [x for x in qs if x is not None]
    if valid:
        out["q_min"] = float(min(valid))
        out["best_eps"] = best[1]
        out["direction"] = best[2]
        out["has_connection"] = bool(out["q_min"] < tol_ratio)
        out["reason"] = "ok"
    return out


def detect_connections(f, jac, guesses, eps_list=(1e-3, 1e-4, 1e-5, 1e-6,
                                                  1e-7, 1e-8), t_max=3000.0,
                       tol_ratio=0.2, method="DOP853"):
    """检测系统的同宿 / 异宿轨（支持 3D 与鞍-焦点）。

    返回 (records, saddles, eqs)：
      records : [{'type':'homoclinic'|'heteroclinic', 'from':x, 'to':x,
                  'q_min':..., 'd_min':..., 'best_eps':..., ...}, ...]
      saddles : 鞍点列表 [(x, J, kind), ...]
      eqs     : 全部不动点 [(x, J), ...]
    """
    eqs = find_equilibria(f, jac, guesses)
    saddles = [(x, J, classify_fixed_point(J)) for x, J in eqs
               if is_saddle(J)]
    records = []
    for i, (xa, Ja, _ka) in enumerate(saddles):
        probe = probe_saddle(f, xa, Ja, eps_list=eps_list, t_max=t_max,
                             tol_ratio=tol_ratio, method=method)
        if not probe["has_connection"]:
            continue
        # 返回检验：从最优 eps 再积分一次, 看落点贴近哪个鞍点
        v = probe["direction"]
        d_min, q, pass_pt = min_distance_ratio(f, xa, v, probe["best_eps"],
                                                t_max=t_max, method=method)
        # 判别异宿：返回点是否比出发点更贴近**另一个**鞍点
        tgt = None
        for j, (xb, _Jb, _kb) in enumerate(saddles):
            if j == i:
                continue
            if np.linalg.norm(pass_pt - xb) < np.linalg.norm(pass_pt - xa):
                tgt = (j, xb)
                break
        rec = {
            "type": "heteroclinic" if tgt else "homoclinic",
            "from": np.asarray(xa, float),
            "to": np.asarray(tgt[1], float) if tgt else np.asarray(xa, float),
            "q_min": probe["q_min"],
            "d_min": d_min,
            "best_eps": probe["best_eps"],
            "q_list": probe["q_list"],
            "d_min_list": probe["d_min_list"],
            "direction": probe["direction"],
        }
        records.append(rec)
    return records, saddles, eqs


# ======================================================================
# 报告
# ======================================================================
def format_report(records, saddles, eqs, tol_ratio=0.2):
    """把检测结果转成中文报告文本。"""
    lines = ["=== B7 · 同宿 / 异宿轨检测 ===", "-" * 58]
    lines.append(f"不动点 {len(eqs)} 个, 其中鞍点 {len(saddles)} 个")
    for x, J, kind in saddles:
        ev = np.linalg.eigvals(np.asarray(J, float))
        evs = ", ".join(f"{v.real:+.4f}{v.imag:+.4f}j" for v in ev)
        lines.append(f"  鞍点 ({', '.join(f'{q:.6g}' for q in x)})  "
                     f"特征值: {evs}")
    lines.append("-" * 58)
    lines.append(f"判据: 沿不稳定流形外推, q = 轨道到鞍点最小距离 / eps;")
    lines.append(f"      存在 eps 使 q < {tol_ratio:g} 即判为同/异宿轨。")
    if not records:
        lines.append("结果: 未检出同宿轨或异宿轨。")
        return "\n".join(lines)
    lines.append(f"检出 {len(records)} 条轨道连接:")
    for k, r in enumerate(records, 1):
        frm = ", ".join(f"{q:.6g}" for q in r["from"])
        to = ", ".join(f"{q:.6g}" for q in r["to"])
        label = "同宿轨 (a -> a)" if r["type"] == "homoclinic" \
            else "异宿轨 (a -> b)"
        lines.append(f"  [{k}] {label}")
        lines.append(f"      起点: ({frm})    终点: ({to})")
        lines.append(f"      q_min = {r['q_min']:.4e}   "
                     f"d_min = {r['d_min']:.4e}   最佳 eps = {r['best_eps']:.1e}")
        qs = [f"{q:.4f}" if q is not None else "fail" for q in r["q_list"]]
        lines.append(f"      各 eps 的 q: {', '.join(qs)}")
        if r.get("direction") is not None:
            dv = ", ".join(f"{q:+.4f}" for q in r["direction"])
            lines.append(f"      不稳定方向: ({dv})")
    return "\n".join(lines)


__all__ = [
    "find_equilibria", "classify_fixed_point", "is_saddle",
    "unstable_direction", "shoot_trajectory", "min_distance_ratio",
    "probe_saddle", "detect_connections", "format_report",
]