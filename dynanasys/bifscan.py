# -*- coding: utf-8 -*-
"""分岔分析 · 引擎①：参数扫描 → 周期区间表（几何法）

问题
----
给定系统 dx/dt = f(x; p) 与一个扫描参数 p，回答：

  1. p 在哪些区间上系统是 稳定不动点 / 周期 1 / 周期 2 / 周期 3 / … / 混沌？
  2. p 大约等于多少时发生分岔（周期 n → 周期 m）？

方法（纯几何，不动用 Floquet）
------------------------------
对扫描网格上的每个 p：

  A. 用 engine.poincare_section 取**全部**截面交点 pts，形状 (n_cross, dim)。
  B. 判"轨迹活性"：取轨迹后 25% 的标准差，若 ≈ 0 说明已收敛到不动点，
     记为 -1（稳定不动点），而不是周期 1。
     这一步不可省：收敛前的瞬态残余振荡会在截面上留下几十个交点，
     光看交点数会把"稳定不动点"误判成"周期 1"。
  C. 数值溢出（inf/nan）记为 -2（发散）。
  D. 对交点做**单连接聚类**（并查集），簇数 = 周期数 n。
     原理：周期 n 轨与截面恰交于 n 个不同点。
     簇数超过 pmax_cut 则记为 0（混沌 / 高周期）。
  E. 相邻同类扫描点合并成区间段；段的边界中点即"粗略分岔点"。

关于容差
--------
聚类容差 tol = tol_rel × L，其中

    L = max( 吸引子在截面上的跨度 ptp(pts), 初值量级 max|ic| )

**必须用外部参考尺度**。若只用 ptp(pts)，当吸引子退化成一个点
（周期 1 或稳定不动点）时 ptp → 1e-5，容差随之塌缩，数值毛刺会被
当成不同交点，周期 1 会被误判成周期几十 —— 这是本模块调试中踩过的
最大的坑。掺入初值量级后 L 恒为 O(1)，容差稳定。

窄段自适应精修
--------------
只含 ≤1 个扫描点的段（"单点伪影"）通常是过渡带收敛不足造成的。
用成倍加长的瞬态/采样时长重算这些点再合并，伪影自动消失。

本模块**不修改** engine.py，只是它的上层封装。
引擎②（Newton 打靶 + Floquet 乘子）见 floquet.py。
"""
from __future__ import annotations

import time

import numpy as np

from . import engine


def _backend():
    """当前积分内核: 'numba'(JIT 整循环) 还是 'lambdify'(逐步 Python 回退)

    两者数值一致, 但速度差约三个数量级 —— numba 核 40 万步只要 15 ms,
    回退路径同样步数要 35 s。结果里标明它, 用户才知道该不该调大 dt。
    """
    try:
        from . import _accel
        return "numba" if _accel._have_numba() else "lambdify"
    except Exception:
        return "unknown"

__all__ = [
    "ref_scale", "cluster_period", "period_at", "merge_intervals",
    "scan_periods", "label", "format_scan_report",
    "check_integer_order", "order_note",
    "STABLE_FP", "DIVERGED", "CHAOTIC",
]


# ----------------------------------------------------------------------
# 阶数守卫: 分数阶系统不能用经典 Floquet 理论
# ----------------------------------------------------------------------
ORDER_ERR = (
    "分岔分析只适用于**整数阶**系统：\n"
    "  引擎① 的庞加莱映射、引擎② 的单值性矩阵 Φ(T,0)（dΦ/dt = J(x(t))·Φ）\n"
    "  都是整数阶 ODE 的周期轨理论。Caputo 分数阶系统（α<1）具有记忆效应，\n"
    "  其解算子不是单参数流，不存在半群性质 φ_{{t+s}} = φ_t ∘ φ_s，\n"
    "  因此没有对应的经典单值性矩阵与 Floquet 乘子。\n"
    "  强行套用会算出**看似收敛但物理上错误**的周期 T 与乘子 μ。\n"
    "  当前系统阶数 α = {alpha:g}（{orders}）。\n"
    "  请把阶数设为 1 后再做分岔分析；若要以 α 为分岔参数，请用分数阶的\n"
    "  fengine.alpha_bifurcation()。"
)


def order_note(system):
    """返回系统阶数的简短说明; 整数阶返回空串。"""
    if not getattr(system, "is_fractional", False):
        return ""
    orders = getattr(system, "orders", None) or []
    txt = ", ".join(f"{o:g}" for o in orders)
    return f"α = {getattr(system, 'alpha', 1.0):g}（{txt}）"


def check_integer_order(system):
    """分数阶系统直接抛错, 避免给出错误的分岔点与 Floquet 乘子。

    这是**诚实性守卫**, 不是限制: 与其返回一个能收敛到 6 位小数、
    但理论根基不成立的漂亮数字, 不如明确拒绝。
    """
    if getattr(system, "is_fractional", False):
        orders = getattr(system, "orders", None) or []
        txt = ", ".join(f"{o:g}" for o in orders) or "—"
        raise RuntimeError(ORDER_ERR.format(
            alpha=getattr(system, "alpha", 1.0), orders=txt))

# ---- 周期数的特殊取值（与真实周期 n ≥ 1 区分开）----
STABLE_FP = -1      # 稳定不动点（轨迹尾部静止）
DIVERGED = -2       # 数值溢出
CHAOTIC = 0         # 混沌 / 高周期（簇数超过上限）
# 截面交点不足 —— 2026-10-28 新增，与 STABLE_FP 彻底分开。
#
# 【为什么必须分开】此前 STABLE_FP = -1，而 cluster_period 在交点不足时
# 也返回 -1；label() 先匹配 STABLE_FP，于是"截面交点不足"这一分支
# **永远显示不出来**。后果不是"标签不好看"，而是**结论完全错误**：
# Rössler 系统在平面 z=0 上根本不可达（z 恒 > 0.18），扫描 b∈[1.5,4.5]
# 全部显示"稳定不动点"，真相却是"截面选错、零交点"。用户拿到一份
# 看起来正常、实则全错的周期区间表。
#
# 新常量取 -4（避开 -1/-2/0），并让 label()/bifpoint 都能区分。
INSUFFICIENT = -4   # 截面交点不足（无法判定周期；≠ 稳定不动点）
# 轨道逃逸（振幅持续增长，物理上无界）—— 2026-10-28 新增。
#
# 与 DIVERGED 的区别: DIVERGED 是**数值**溢出(出现 inf/nan)，本项是
# **物理**无界(轨道振幅单调增长但数值仍有限)。两者都不是周期轨，
# 但含义不同：前者该换算法，后者该换参数区间。
ESCAPING = -3      # 轨道逃逸（振幅持续增长）
# 判据阈值（由基准算例标定，见模块文档"判据的标定"）
ESCAPE_DECAY = 3.0  # 采样窗内 末段std/前段std 超过它 → 判逃逸
DISPERSE_RATIO = 0.1  # 最大簇点数/总点数 低于它 → 点云弥散 → 判混沌


# ======================================================================
# 基本构件
# ======================================================================
def ref_scale(pts, ic=None):
    """聚类参考尺度 L

    取"吸引子跨度"与"初值量级"的较大者，保证吸引子退化成一点时
    容差不会随之塌缩（见模块文档"关于容差"）。
    """
    P = np.asarray(pts, dtype=float)
    L_att = float(np.max(np.ptp(P, axis=0))) if len(P) else 0.0
    if ic is None:
        L_ic = 1.0
    else:
        L_ic = float(np.max(np.abs(np.asarray(ic, dtype=float))))
        L_ic = L_ic if L_ic > 0 else 1.0
    return max(L_att, L_ic, 1e-12)


def _section_dims(pts, plane_var=None, plane_val=0.0, record_var=None):
    """挑出"在截面上真正有区分力"的坐标维度

    动机
    ----
    pts 是穿越瞬间的**完整状态向量**。但庞加莱截面是超平面 {var = plane_val},
    穿越点上该维恒等于 plane_val —— 它**没有任何区分力**。

    更麻烦的是: 某些系统里某个坐标会**单调漂移**(如自治化的受迫系统
    dz/dt = omega, z 每周期走完一整圈, 跨度 395.8)。若把它算进参考尺度,
    L 被撑大 → 容差 tol = 1e-3·L = 0.396, 而点云真实弥散只有 3.3e-5 →
    容差比弥散尺度大 4 个量级 → 周期点被误判为"不同点" → 真 period-1
    被判成混沌(实测: 受迫 Duffing 交点 y 跨度 3.3e-5、间隔恒为 6.285=2pi/omega,
    响应完全锁定, 却是 period-1)。

    做法: 剔除(1)截面变量所在维 (2)数值上单调漂移的维。
    剩下的是真正携带周期信息的坐标。
    """
    P = np.asarray(pts, dtype=float)
    if P.ndim != 2 or P.shape[1] == 0:
        return None, []
    dim = P.shape[1]
    drop = set()
    if plane_var is not None:
        for j in range(dim):
            col = P[:, j]
            if np.ptp(col) <= 1e-12 * max(1.0, abs(plane_val)) and \
                    abs(float(np.mean(col)) - plane_val) <= \
                    1e-6 * max(1.0, abs(plane_val)):
                drop.add(j)          # 该维恒等于截面值 → 无区分力
    # 单调漂移维(相位坐标): 该维随时间**线性**增长, 携带的是"相位"而非"状态"。
    # 判据: 单调(近乎无回退) + 相邻步长几乎恒定 + 整体跨度显著。
    # 实测(受迫 Duffing 自治化 dz/dt=omega): z 每步 +0.005, 跨度 395.8,
    # 与相邻差中位数之比 = 63 → 命中; 而 y(记录维) 跨度 3.3e-5 → 不命中。
    if dim > 1:
        for j in range(dim):
            if j in drop:
                continue
            col = P[:, j]
            d = np.diff(col)
            if len(d) < 4:
                continue
            span = float(np.ptp(col))
            if span <= 0:
                continue
            med = float(np.median(np.abs(d)))
            if med <= 0:
                continue
            # 单调性: 几乎不回退
            back = float(np.mean(d * np.sign(np.median(d)) < 0))
            # 步长恒定性: 相邻步长的离散度小
            jit = float(np.std(np.abs(d))) / med
            if back < 0.02 and jit < 0.2 and span > 1e-9:
                drop.add(j)
    keep = [j for j in range(dim) if j not in drop]
    if not keep:
        keep = list(range(dim))
    return P[:, keep], keep


def cluster_period(pts, ic=None, tol_rel=1e-3, pmax_cut=40, discard=0.4,
                   plane_var=None, plane_val=0.0, record_var=None):
    """对庞加莱截面交点判周期数

    原理
    ----
    周期 n 轨与截面恰交于 n 个点, 且这 n 个点**被反复访问**（每周期一次）。
    瞬态残留的交点则**只被访问一两次**。

    于是周期数 = "被访问次数显著高于瞬态水平"的簇数。
    判据（两步, 均可被基准算例证伪）:

      1. **滞后匹配**（主判据）: 找最小 n 使 P_{i+n} ≈ P_i 对几乎所有 i 成立。
         这是周期性的**直接定义**, 比"数簇"更稳 —— 后者对容差极敏感,
         且瞬态残留簇会把它顶高（旧实现把真周期 2 判成 1, 见模块文档）。
      2. **复现度过滤**（辅判据, 只在滞后匹配失败时兜底）:
         簇的访问次数 >= max(2, 5%·M) 才算"真簇"。

    Parameters
    ----------
    pts : (M, dim) 截面交点（按时间先后排列）
    ic : 初值，仅用于算参考尺度
    tol_rel : 相对容差（× 参考尺度 L）
    pmax_cut : 簇数超过它就判为混沌（返回 0）
    discard : 丢弃前段比例（瞬态交点）

    Returns
    -------
    (period, meta)
        period : 周期数 n≥1；INSUFFICIENT=交点不足；CHAOTIC=弥散/高周期
    """
    P = np.asarray(pts, dtype=float)
    M = len(P)
    if M < 6:
        return INSUFFICIENT, {"n_cross": M, "reason": "交点不足"}
    # 只用截面上有区分力的坐标参与判周期(剔除截面维与单调漂移维)
    Pk, keep = _section_dims(P, plane_var, plane_val, record_var)
    L = ref_scale(Pk, ic)
    tol = tol_rel * L

    # ---- 主判据: 滞后匹配 ----
    # 丢掉最前面一段（瞬态），再找最小 n 使 P_{i+n} ≈ P_i。
    # 注意: 只丢**前段**, 绝不丢后段 —— 旧实现在点数不足时退到
    # P[len//2:], 那一刀可能把整簇劈开, 真周期 2 因此被判成 1。
    start = int(M * 0.2)
    Q = Pk[start:]
    m = len(Q)
    if m >= 4:
        for n in range(1, min(pmax_cut, m // 2) + 1):
            d = np.linalg.norm(Q[n:] - Q[:-n], axis=1)
            frac = float(np.mean(d < tol))
            if frac >= 0.9:
                return n, {"n_cross": M, "L": L, "tol": tol,
                           "method": "lag", "match_frac": frac,
                           "dims": keep}
        lag_best = frac
    else:
        lag_best = 0.0

    # ---- 辅判据: 聚类 + 「簇 id 序列」周期性核验 ----
    # 走到这里说明主判据(原始坐标滞后匹配)在 n≤pmax_cut 内没找到周期。
    # 这里要同时解决两件事:
    #   (1) 真周期轨(n 个孤立点被反复访问) → 仍要能认出来;
    #   (2) 混沌吸引子被松散容差压成少数假簇 → 绝不能报成低周期。
    # 关键: 先单连接聚类得到每个交点的簇 id, 再把「簇 id 序列」当离散时间
    #       序列做滞后匹配。真周期轨的簇 id 严格循环 (c_{i+n}=c_i), 混沌的
    #       id 序列是随机的 —— 即便只有 2~4 个簇, 也过不了 frac≥0.9 的循环
    #       核验。这样容差再松也不会把混沌误判成周期 2/3/4
    #       (实测 a=4.267: 旧实现 tol=2e-3 报周期4/2, 新实现恒判混沌)。
    npt = M
    parent = list(range(npt))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(npt):
        di = Pk[i + 1:] - Pk[i]
        close = np.nonzero(np.linalg.norm(di, axis=1) < tol)[0] + (i + 1)
        for j in close:
            ri, rj = find(i), find(int(j))
            if ri != rj:
                parent[rj] = ri

    # 紧凑映射根节点 → 簇 id
    roots = {}
    cids = np.empty(npt, dtype=int)
    for i in range(npt):
        r = find(i)
        if r not in roots:
            roots[r] = len(roots)
        cids[i] = roots[r]
    ncl = len(roots)

    if ncl > pmax_cut:
        # 簇数超过上限 → 点云高度弥散, 判混沌/高周期
        return CHAOTIC, {"n_cross": M, "L": L, "tol": tol, "method": "cluster",
                         "clusters": ncl, "lag_frac": lag_best, "dims": keep}

    # 簇 id 序列滞后核验 (对容差不敏感)
    C = cids[start:]
    mc = len(C)
    id_frac = 0.0
    if mc >= 4:
        for n in range(1, min(pmax_cut, mc // 2) + 1):
            frac = float(np.mean(C[n:] == C[:-n]))
            if frac >= 0.9:
                return n, {"n_cross": M, "L": L, "tol": tol, "method": "idlag",
                           "match_frac": frac, "clusters": ncl,
                           "lag_frac": lag_best, "dims": keep}
            id_frac = frac

    # 兜底: 簇数少且彼此**孤立**(簇间距 ≫ 簇内半径) → 视为周期 ncl。
    # 兜住"分组式"点云(各簇等频访问但非严格交替)的真实周期;
    # 同时因要求"孤立", 混沌被松散容差压成的少数**密堆**簇仍判混沌。
    if ncl >= 2:
        centers = np.array([Pk[cids == k].mean(axis=0)
                            for k in range(ncl)])
        radii = np.array([float(np.linalg.norm(
            Pk[cids == k] - centers[k], axis=1).max()) for k in range(ncl)])
        maxr = radii.max() if radii.size else 0.0
        if maxr > 0:
            dd = []
            for i in range(ncl):
                for j in range(i + 1, ncl):
                    dd.append(float(np.linalg.norm(centers[i] - centers[j])))
            mind = min(dd) if dd else 0.0
            if mind > 10.0 * maxr:
                return ncl, {"n_cross": M, "L": L, "tol": tol,
                             "method": "cluster", "clusters": ncl,
                             "id_frac": id_frac, "lag_frac": lag_best,
                             "dims": keep}

    # 没有任何循环结构、也不满足孤立多簇 → 混沌 / 高周期 (绝不报成低周期)
    return CHAOTIC, {"n_cross": M, "L": L, "tol": tol, "method": "cluster",
                     "clusters": ncl, "id_frac": id_frac,
                     "lag_frac": lag_best, "dims": keep}


def check_section_reachable(system, pname, value, plane_var, plane_val,
                            direction="up", ic=None,
                            t_trans=500.0, t_win=1500.0, dt=0.005):
    """预检: 该截面在这条轨道上**能不能被穿越**

    动机
    ----
    旧实现里, 截面不可达 (零交点) 会一路走成 "稳定不动点" ——
    因为 STABLE_FP 与"交点不足"共用 -1 (见常量区注释)。
    实测: Rössler 系统 z 恒 > 0.18, 平面 z=0 根本不可达,
    扫 b∈[1.5,4.5] 全部显示"稳定不动点", 真相是零交点。
    用户拿到的是一份**看起来正常、实则全错**的周期区间表。

    做法: 沿轨道看平面变量的取值范围是否覆盖 plane_val。
    不覆盖 → 明确报告"截面不可达", 提示改截面或改方向。

    Returns
    -------
    (ok: bool, info: dict)
        info 含 reachable / plane_range / suggest
    """
    if plane_var is None:
        plane_var = system.variables[-1]
    try:
        pv = list(system.variables).index(plane_var)
    except ValueError:
        return True, {"reason": "截面变量名无效, 跳过预检"}
    old = system.params.get(pname)
    if old is not None:
        system.params[pname] = float(value)
    try:
        tt, tr = engine.simulate(
            system, ic, t_trans + t_win,
            n_points=int((t_trans + t_win) / dt) + 1, dt=dt)
    finally:
        if old is not None:
            system.params[pname] = old
    if tr is None or tr.shape[1] == 0:
        return True, {"reason": "积分无输出, 跳过预检"}
    z = tr[pv]
    if not np.all(np.isfinite(z)):
        return True, {"reason": "轨迹非有限, 跳过预检"}
    lo, hi = float(np.min(z)), float(np.max(z))
    # 方向"up"要求平面值在轨迹下方, "down"要求在上方
    if direction == "up":
        ok = lo <= plane_val < hi
    elif direction == "down":
        ok = lo < plane_val <= hi
    else:
        ok = lo <= plane_val <= hi
    info = {"reachable": bool(ok), "plane_range": (lo, hi),
            "plane_val": float(plane_val), "plane_var": plane_var}
    if not ok:
        side = "下方" if plane_val < lo else "上方"
        info["suggest"] = (
            f"轨道上 {plane_var} ∈ [{lo:.4g}, {hi:.4g}], 截面值 {plane_val:g} "
            f"恒在轨迹{side}, 不可能被穿越 —— 请改截面变量/截面值/穿越方向")
    return bool(ok), info


def period_at(system, pname, value, plane_var=None, plane_val=0.0,
              direction="up", record_var=None, ic=None,
              t_trans=500.0, t_win=1500.0, dt=0.005,
              tol_rel=1e-3, pmax_cut=40, discard=0.4,
              still_rel=1e-6):
    """在单个参数值上判定周期数（会自动改 system.params 并还原）

    判定顺序（每一步都可被基准算例证伪，见模块文档"判据的标定"）:

      1. 数值溢出(inf/nan)      → DIVERGED
      2. 采样窗内振幅持续增长   → ESCAPING（物理无界，非周期轨）
      3. 采样窗内振幅衰减到极小 → STABLE_FP（收敛到不动点）
      4. 交点数不足             → INSUFFICIENT（**不是**稳定不动点）
      5. 否则                   → 周期数 n / CHAOTIC
    """
    old = system.params[pname]
    system.params[pname] = float(value)
    try:
        _vals, info = engine.poincare_section(
            system, ic=ic, t_trans=t_trans, t_win=t_win, dt=dt,
            plane_var=plane_var, plane_val=plane_val,
            direction=direction, record_var=record_var)

        if not info.get("finite", True):
            return DIVERGED, {"n_cross": int(info.get("n_cross", 0))}

        pts = info["pts"]
        L = ref_scale(pts, ic)

        # --- 轨迹活性判据（见模块文档 B）---
        tt, tr = info.get("t"), info.get("traj")
        std = None
        decay = None
        if tt is not None and tr is not None and len(tt) > 8:
            k = int(len(tt) * 0.75)
            std = float(np.max(tr[:, k:].std(axis=1)))
            # 逃逸判据: 采样窗内 末段振幅 / 前段振幅。
            # 收敛到不动点时该比值 → 0; 周期轨/混沌 → 1; 逃逸 → >1。
            # （标定: VdP 0.99992 / Lorenz 0.992 / GDuffing 逃逸 28.0）
            m = tt >= t_trans
            if np.count_nonzero(m) >= 32:
                T = tr[:, m]
                nq = T.shape[1] // 4
                s_mid = float(np.max(T[:, -3 * nq:-2 * nq].std(axis=1)))
                s_tail = float(np.max(T[:, -nq:].std(axis=1)))
                decay = s_tail / max(s_mid, 1e-300)
                if decay > ESCAPE_DECAY:
                    return ESCAPING, {"n_cross": len(pts), "std": std,
                                      "L": L, "decay": decay}
            if std < still_rel * L:
                return STABLE_FP, {"n_cross": len(pts), "std": std, "L": L,
                                   "decay": decay}

        n, meta = cluster_period(pts, ic=ic, tol_rel=tol_rel,
                                 pmax_cut=pmax_cut, discard=discard,
                                 plane_var=plane_var, plane_val=plane_val,
                                 record_var=record_var)
        meta["std"] = std
        meta["decay"] = decay
        return n, meta
    finally:
        system.params[pname] = old


def merge_intervals(results):
    """把 [(value, period, meta), ...] 按相邻同类合并成区间段

    返回 [{"lo", "hi", "n", "count"}, ...]
    """
    segs = []
    cur_n, lo, prev, cnt = None, None, None, 0
    for v, n, _m in results:
        if n != cur_n:
            if cur_n is not None:
                segs.append({"lo": lo, "hi": prev, "n": cur_n, "count": cnt})
            cur_n, lo, cnt = n, v, 0
        prev = v
        cnt += 1
    if cur_n is not None:
        segs.append({"lo": lo, "hi": prev, "n": cur_n, "count": cnt})
    return segs


def fixed_point_at(system, pname, value, ic, t_trans=500.0, t_win=1500.0,
                   dt=0.005, tol=1e-13):
    """在参数 p=value 处, 求轨迹收敛到的不动点及其 Jacobian 特征值

    用于给「稳定不动点」区间填区间表最后一列: 那里没有周期轨、
    也就没有 Floquet 乘子，等价的"离分岔点还有多远"的指标是
    **平衡点 Jacobian 的最大特征值实部 max Re λ**:
        max Re λ < 0  稳定(越负越稳)
        max Re λ = 0  临界( Hopf: 共轭复根过零 / 鞍结: 实根过零 )
        max Re λ > 0  失稳

    做法: 积分到轨迹末点作初值 → Newton 解 f(x)=0 → 算 J(x*) 的特征值。
    Newton 不收敛就返回 None(表里显示 —), 绝不猜。

    注意: 会临时改 system.params[pname] 并还原。
    """
    old = system.params[pname]
    system.params[pname] = float(value)
    try:
        _t, traj = engine.simulate(
            system, ic, t_trans + t_win,
            n_points=int((t_trans + t_win) / dt) + 1, dt=dt)
        x = np.array(traj[:, -1], dtype=float)
        P = np.asarray([system.params[q] for q in system.param_names],
                       dtype=float).reshape(1, -1)

        def _F(v):
            return np.asarray(system.f(0.0, v.reshape(1, -1), P)[0],
                              dtype=float)

        def _J(v):
            return np.asarray(system.jacobian(0.0, v.reshape(1, -1), P)[0],
                              dtype=float)

        ok = False
        for _ in range(80):
            F = _F(x)
            if not np.all(np.isfinite(F)):
                return None
            try:
                dx = np.linalg.solve(_J(x), -F)
            except np.linalg.LinAlgError:
                return None
            x = x + dx
            if np.max(np.abs(dx)) < tol:
                ok = True
                break
        F = _F(x)
        if not ok or not np.all(np.isfinite(x)) \
                or np.max(np.abs(F)) > 1e-8 * (1.0 + float(np.max(np.abs(x)))):
            return None
        ev = np.linalg.eigvals(_J(x))
        return {"x": x, "eigs": ev, "max_re": float(np.max(np.real(ev)))}
    except Exception:
        return None
    finally:
        system.params[pname] = old


def seg_floquet(system, pname, seg, plane_var=None, plane_val=0.0,
                direction="up", ic=None, t_trans=500.0, t_win=1500.0,
                dt=0.005):
    """在区间的中点处, 算该区间的稳定性指标

    - 周期段 (周期数 ≥ 1): 非平凡 **Floquet 乘子**的模 |μ|
      走引擎② 的 branch_at(截面取初值 → Newton 打靶 → 单值性矩阵特征值),
      所以**每个区间约 1 秒量级** —— 不想付这个代价就关掉(GUI 里
      「区间表附算 Floquet 乘子」勾选框, 对应 scan_periods 的 with_floquet)。
      读法: |μ| < 1 稳定；= 1 临界(分岔点)；> 1 失稳。

    - 稳定不动点段: 平衡点 Jacobian 的 **max Re λ**(见 fixed_point_at)
      读法: < 0 稳定；= 0 临界(Hopf / 鞍结)；> 0 失稳。

    - 发散 / 混沌段: 无定义, 返回 None(表里显示 —)。

    返回 dict 一定带 "kind": "cycle" | "fp", 供报告分列显示。
    """
    n = int(seg.get("n", -1))
    lo, hi = float(seg["lo"]), float(seg["hi"])
    pm = lo if abs(hi - lo) < 1e-12 else 0.5 * (lo + hi)

    if n == STABLE_FP:
        r = fixed_point_at(system, pname, pm, ic, t_trans, t_win, dt)
        if r is None:
            return {"kind": "fp", "at": pm, "ok": False,
                    "reason": "不动点 Newton 未收敛"}
        r.update({"kind": "fp", "at": pm, "ok": True})
        return r

    if n < 1:
        return None
    try:
        # 延迟导入: bifpoint 在顶层 import 了 bifscan, 反向顶层 import 会成环
        from . import bifpoint
        b = bifpoint.branch_at(system, pname, pm, plane_var=plane_var,
                               plane_val=plane_val, direction=direction,
                               ic=ic, t_trans=t_trans, t_win=t_win, dt=dt,
                               period=n)
    except Exception as exc:
        return {"kind": "cycle", "at": pm, "ok": False,
                "reason": str(exc)[:48]}
    if not b.get("ok"):
        return {"kind": "cycle", "at": pm, "ok": False,
                "reason": str(b.get("reason", "打靶失败"))[:48]}
    # 乘子是复数(可能成共轭对), 必须先按 complex 取模再转 float。
    # 写成 asarray(..., dtype=float) 会把虚部**静默丢掉**, 复数乘子的模就错了。
    nt = np.abs(np.asarray(b["nontrivial"], dtype=complex))
    return {"kind": "cycle", "at": pm, "ok": True, "T": float(b["T"]),
            "mus": [float(v) for v in sorted(nt, reverse=True)],
            "residual": float(b.get("residual", float("nan")))}


def label(n):
    """周期数的中文名"""
    if n == STABLE_FP:
        return "稳定不动点"
    if n == DIVERGED:
        return "发散(数值溢出)"
    if n == ESCAPING:
        return "轨道逃逸(振幅增长)"
    if n == INSUFFICIENT:
        return "截面交点不足"
    if n == CHAOTIC:
        return "混沌 / 高周期"
    return f"周期 {n}"


# ======================================================================
# 扫描主流程
# ======================================================================
def scan_periods(system, pname, p0, p1, nsteps=50,
                 plane_var=None, plane_val=0.0, direction="up",
                 record_var=None, ic=None,
                 base=(500.0, 1500.0, 0.005),
                 fine=None, refine_passes=2,
                 tol_rel=1e-3, pmax_cut=40, discard=0.4,
                 with_floquet=False, token=None):
    """扫描参数区间，返回周期区间表

    Parameters
    ----------
    p0, p1, nsteps : 扫描范围与**段数**（实际点数 = nsteps + 1）
    base : (t_trans, t_win, dt) 粗扫用的积分设置
    fine : 窄段精修用的设置；None 则用 base 的 2.4×/2× 时长
    refine_passes : 精修轮数（0 = 不精修）
    with_floquet : 是否顺带给每个周期区间算 Floquet 乘子（走引擎② 的
        branch_at，每个区间约 1 秒；关掉则区间表该列显示 —）
    token : engine.CancelToken，用于中止与进度回报

    Returns
    -------
    dict:
      values      : list[float]        扫描网格
      periods     : list[int]          每个网格点的周期数
      meta        : list[dict]          诊断信息
      results     : list[(v, n, meta)]
      segments    : list[{lo,hi,n,count}]
      bif_points  : list[{at, from_n, to_n, lo, hi}]
      refined     : list[float]         被精修过的参数值
      pname, plane, plane_val, direction, record
    """
    check_integer_order(system)
    if pname not in system.param_names:
        raise ValueError(
            f"扫描参数 {pname!r} 不在系统参数 {list(system.param_names)} 中")

    # 归一化截面/记录变量, 与 engine.poincare_section 的内部约定一致
    # (末变量为截面, 首变量为记录)。不归一化的话 None 会被原样存进
    # scan["plane"]/["record"], 引擎① 照样能跑(因为它内部会兜底),
    # 但引擎② 读出来做 _plane_index(None) 就炸在 int('None') ——
    # 报错信息还完全看不出跟"没指定截面"有关。这类哑火必须堵在源头。
    if plane_var is None:
        plane_var = system.variables[-1]
    if record_var is None:
        record_var = system.variables[0]

    bt, bw, bd = base
    if fine is None:
        fine = (bt * 2.4, bw * 2.0, bd)
    ft, fw, fd = fine

    values = np.linspace(float(p0), float(p1), int(nsteps) + 1)
    res = []
    done = 0
    total = len(values)
    t_start = time.perf_counter()

    # ---- 截面可达性预检（先做一次, 整段扫描共用）----
    # 在扫描前就告诉用户"这个截面根本穿不到", 而不是扫完给一张全错的表。
    section_check = None
    try:
        ok_sec, sec_info = check_section_reachable(
            system, pname, values[0], plane_var, plane_val, direction,
            ic=ic, t_trans=bt, t_win=bw, dt=bd)
        section_check = dict(sec_info)
        section_check["ok"] = bool(ok_sec)
    except Exception as exc:            # 预检失败不应阻断扫描
        section_check = {"ok": True, "reason": f"预检异常: {exc}"}

    for v in values:
        if token is not None:
            token.check()
        n, m = period_at(system, pname, v, plane_var, plane_val, direction,
                         record_var, ic, bt, bw, bd,
                         tol_rel=tol_rel, pmax_cut=pmax_cut, discard=discard)
        res.append((float(v), n, m))
        done += 1
        if token is not None:
            token.report(0.85 * done / total,
                         f"粗扫 {done}/{total}  ({label(n)})")

    # ---- 窄段自适应精修 ----
    refined = []
    for _p in range(int(refine_passes)):
        if token is not None:
            token.check()
        segs = merge_intervals(res)
        narrow = []
        for s in segs:
            if s["count"] <= 1:
                narrow.append(s)
        if not narrow:
            break
        idx = {i for i, (v, _n, _m) in enumerate(res)
               for s in narrow if s["lo"] <= v <= s["hi"]}
        for i in sorted(idx):
            if token is not None:
                token.check()
            v = res[i][0]
            n, m = period_at(system, pname, v, plane_var, plane_val,
                             direction, record_var, ic, ft, fw, fd,
                             tol_rel=tol_rel, pmax_cut=pmax_cut,
                             discard=discard)
            res[i] = (v, n, m)
            refined.append(v)
        if token is not None:
            token.report(0.85 + 0.15 * (_p + 1) / int(refine_passes),
                         f"精修第 {_p + 1} 轮（{len(idx)} 个窄段点）")

    segments = merge_intervals(res)

    # ---- 各区间的 Floquet 乘子（可选）----
    # 单个区间失败不能拖垮整批: 记在 segment["floquet"] 里, 表里显示原因。
    if with_floquet:
        nseg = max(len(segments), 1)
        for _i, s in enumerate(segments):
            if token is not None:
                token.check()
                token.report(0.90 + 0.09 * (_i + 1) / nseg,
                             f"Floquet 乘子 {_i + 1}/{len(segments)}")
            s["floquet"] = seg_floquet(system, pname, s, plane_var, plane_val,
                                       direction, ic, bt, bw, bd)

    bif = []
    for a, b in zip(segments, segments[1:]):
        bif.append({
            "at": 0.5 * (a["hi"] + b["lo"]),
            "from_n": a["n"], "to_n": b["n"],
            "lo": a["hi"], "hi": b["lo"],
            # 两侧区间的完整端点 —— 引擎②要从"from 段的中点"出发做延拓，
            # 只有 lo/hi（夹住分岔点的那两个点）是不够的。
            "from_lo": a["lo"], "from_hi": a["hi"],
            "to_lo": b["lo"], "to_hi": b["hi"],
            "sharp": (a["count"] > 1 and b["count"] > 1),
        })
    if token is not None:
        token.report(1.0, "扫描完成")

    return {
        "values": [r[0] for r in res],
        "periods": [r[1] for r in res],
        "meta": [r[2] for r in res],
        "results": res,
        "segments": segments,
        "bif_points": bif,
        "refined": refined,
        "pname": pname,
        "plane": plane_var, "plane_val": plane_val,
        "direction": direction, "record": record_var,
        "elapsed": time.perf_counter() - t_start,
        "section_check": section_check,
        # 放在最后取: _have_numba() 会惰性 import numba(约 1~2 s),
        # 此时积分早已跑过, 内核必然已加载, 不会再额外付出导入代价。
        "backend": _backend(),
    }


# ======================================================================
# 文本报告
# ======================================================================
def _fmt(v):
    return f"{v:.4f}"


def _pad(s, width):
    """按**显示宽度**右补空格

    结果框是等宽字体(Consolas), 汉字占 2 列而 len() 只算 1,
    直接用 f"{s:<20}" 会让含汉字的行错位。
    """
    w = sum(2 if ord(ch) > 0x2E7F else 1 for ch in str(s))
    return str(s) + " " * max(0, int(width) - w)


def format_scan_report(scan, title=None):
    """把 scan_periods 的结果排成可读文本（供 GUI 结果框 / 复制）"""
    p = scan["pname"]
    L = []
    L.append("=" * 66)
    L.append(title or f"分岔分析 · 引擎①：扫描参数 {p} 的周期区间")
    L.append("=" * 66)
    plane = scan.get("plane")
    L.append(f"扫描参数 {p} ∈ [{_fmt(scan['values'][0])}, "
             f"{_fmt(scan['values'][-1])}]   共 {len(scan['values'])} 点")
    L.append(f"截面 {plane} = {scan.get('plane_val', 0.0):g}   "
             f"穿越方向 {scan.get('direction')}   "
             f"记录变量 {scan.get('record')}")
    L.append("")

    # ---- 截面可达性预检: 不可达时**先报警**, 别让用户看一张全错的表 ----
    sc = scan.get("section_check")
    if sc and not sc.get("ok", True):
        L.append("⚠ 截面不可达 —— 本次扫描的周期判定结果不可信")
        L.append(f"  {sc.get('suggest', '')}")
        L.append("  (该问题会让所有参数点都显示为「截面交点不足」, "
                 "而不是真实的周期结构)")
        L.append("")
    elif sc and sc.get("plane_range") is not None:
        lo, hi = sc["plane_range"]
        L.append(f"  截面可达性检查: {sc.get('plane_var')} ∈ "
                 f"[{lo:.4g}, {hi:.4g}] 覆盖截面值 ✓")
        L.append("")

    L.append("【周期区间表】")
    L.append(f"  {_pad('参数区间', 24)}{_pad('状态', 16)}"
             f"{_pad('点数', 6)}稳定性 |μ| / Re λ")
    L.append("  " + "-" * 66)
    for s in scan["segments"]:
        if abs(s["hi"] - s["lo"]) < 1e-12:
            rng = f"{_fmt(s['lo'])} (单点)"
        else:
            rng = f"[{_fmt(s['lo'])}, {_fmt(s['hi'])}]"
        fq = s.get("floquet")
        if fq is None:
            mu = "—"
        elif not fq.get("ok"):
            mu = "(未算出)"
        elif fq.get("kind") == "fp":
            # 稳定不动点: 没有周期轨, 也就没有 Floquet 乘子;
            # 等价的"离分岔多远"指标是平衡点 Jacobian 的 max Re λ。
            mu = f"Re λ = {fq['max_re']:+.4f}"
        else:
            mu = ", ".join(f"{v:.4f}" for v in fq["mus"])
        L.append(f"  {_pad(p + ' ∈ ' + rng, 24)}"
                 f"{_pad(label(s['n']), 16)}"
                 f"{_pad(s['count'], 6)}{mu}")
    L.append("")
    if any(s.get("floquet") for s in scan["segments"]):
        L.append("  末列 = 该区间中点处的稳定性指标（越接近临界值越靠近分岔点）:")
        L.append("  · 周期轨: |μ| = 非平凡 Floquet 乘子之模（Newton 打靶 + 单值性矩阵）")
        L.append("    < 1 稳定 · = 1 临界(倍周期/鞍结/N-S) · > 1 失稳")
        L.append("  · 稳定不动点: Re λ = 平衡点 Jacobian 最大特征值实部")
        L.append("    < 0 稳定 · = 0 临界(Hopf: 共轭复根过零 / 鞍结: 实根过零) · > 0 失稳")
        L.append("")

    L.append("【分岔点】（相邻区间的中点，粗略定位；"
             "标记 ★ 的两侧区间均已含 ≥2 个扫描点，可信度较高）")
    if not scan["bif_points"]:
        L.append("  （全区间状态一致，未检测到分岔）")
    for b in scan["bif_points"]:
        mark = "★" if b["sharp"] else " "
        arrow = f"{label(b['from_n'])} → {label(b['to_n'])}"
        L.append(f" {mark} {p} ≈ {_fmt(b['at']):<10} "
                 f"(介于 {_fmt(b['lo'])} ~ {_fmt(b['hi'])})   {arrow}")
    L.append("")

    if scan["refined"]:
        L.append(f"注：{len(scan['refined'])} 个单点段参数值已用更长的"
                 f"瞬态/采样时长重算（自适应精修）。")

    el = scan.get("elapsed")
    if el is not None:
        L.append(f"耗时 {el:.2f} s（{len(scan['values'])} 个扫描点，"
                 f"约 {el / max(len(scan['values']), 1) * 1000:.0f} ms/点）")

    if scan.get("backend") == "lambdify":
        L.append("⚠ 未启用 Numba 加速内核，积分走 sympy-lambdify 回退路径"
                 "（同一步数约慢 1000 倍）。\n"
                 "   建议：把「步长 dt」调到 0.01~0.02，或先减少步数试跑。")

    L.append("提示：本表是**几何法**的粗略结果。要得到分岔点的精确数值与"
             "分岔类型（倍周期 / 鞍结 / Neimark-Sacker），请用引擎②"
             "（Newton 打靶 + Floquet 乘子）。")
    return "\n".join(L)
