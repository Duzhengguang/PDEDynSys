# -*- coding: utf-8 -*-
"""守恒系统分析（混沌海 + KAM 岛屿 / 守恒性校验）

设计目标
--------
为「守恒系统」页签（位于「同宿/异宿轨检测」之后）提供统一后端。
守恒/近守恒系统（散度 ≡ 0）没有耗散吸引子，混沌必以**混沌海**（相空间中
正测度、被混沌轨道遍历填充的连通区）形式出现，并与 KAM 岛屿/周期岛共存。

核心能力
--------
1. **守恒性校验**：轨道平均散度 ⟨∇·F⟩ ≈ 0（Liouville 恒等式 Σλᵢ = ⟨∇·F⟩）。
2. **混沌海 + 岛屿**：在庞加莱截面铺 (nx, ny) 网格，逐初值用 Benettin 算法算
   最大 Lyapunov 指数 λ₁。守恒 3D 流的谱：混沌海 = (+, 0, −)，岛屿/周期 =
   (0, 0, 0)。故 λ₁ > 0 → 混沌海，λ₁ ≈ 0 → KAM 岛屿。
3. **庞加莱截面肖像**：长轨迹截面散点，再现"海 + 岛"结构（调用 engine）。

复用：engine.average_divergence / engine.lyapunov_spectrum / engine.poincare_section，
      _accel.make_lyap_kernel（批量 Benettin 核，Numba）。
"""

from __future__ import annotations

import numpy as np

from . import engine


# ======================================================================
# 1. 批量 Benettin 最大 Lyapunov 指数（截面 λ₁ 场的核心）
# ======================================================================
def _batched_lyap(system, S0, dt, n_trans, n_win):
    """对一批初值 S0(N,dim) 同时算 Lyapunov 谱 (降序)。

    优先用 Numba 整循环核（一次编译跑完所有初值，最快）；
    缺 Numba 时退化为**批量 numpy Benettin**（复用 engine.rk4_step /
    rk4_step_var 的向量化 lambdify + 批量 QR），不依赖 numba，
    也比逐点循环快得多。
    返回 (le[N,dim], failed[N])。
    """
    N, dim = S0.shape
    # ---- 优先: Numba 整循环核 ----
    try:
        from . import _accel
        kern = _accel.make_lyap_kernel(system)
        P = engine._normalize_P(system, None, N)
        sums, failed = kern.traj(np.ascontiguousarray(S0, dtype=float),
                                 np.ascontiguousarray(P, dtype=float),
                                 float(dt), int(n_trans), int(n_win))
        le = sums / (n_win * dt)
        le.sort(axis=1)
        le = le[:, ::-1]                       # 降序
        return le, np.asarray(failed, dtype=bool)
    except Exception:
        pass
    # ---- 回退: 批量 numpy Benettin（无 Numba 时使用） ----
    s = S0.copy()
    P = engine._normalize_P(system, None, N)
    for _ in range(n_trans):
        s = engine.rk4_step(system, 0.0, s, P, dt)
    V = np.broadcast_to(np.eye(dim), (N, dim, dim)).copy()
    sums = np.zeros((N, dim))
    failed = np.zeros(N, dtype=bool)
    eye = np.eye(dim)
    for _ in range(n_win):
        s, V = engine.rk4_step_var(system, 0.0, s, V, P, dt)
        bad = ~engine._finite_mask(s)
        if bad.any():
            s[bad] = S0[bad]
            V[bad] = eye
            failed |= bad
        Q, R = np.linalg.qr(V)                # 批量 QR: (N,dim,dim)
        diag = np.abs(np.diagonal(R, axis1=-2, axis2=-1))
        diag = np.where(diag < 1e-300, 1e-300, diag)
        sums += np.log(diag)
        V = Q
    le = sums / (n_win * dt)
    le.sort(axis=1)
    le = le[:, ::-1]
    le[failed] = np.nan
    return le, failed


# ======================================================================
# 2. 截面 λ₁ 网格场（混沌海 / 岛屿分类的主图）
# ======================================================================
def section_lambda1_field(system, plane_var=None, plane_val=0.0,
                          direction="up", bounds=(-2.0, 2.0, -2.0, 2.0),
                          nx=20, ny=20, t_trans=120.0, t_win=400.0,
                          dt=0.005, progress_cb=None):
    """在截面 (plane_var = plane_val) 上铺 (nx, ny) 网格，逐点算最大 LE λ₁。

    截面坐标系 = 除 plane_var 外的两个状态变量 (u, v)。
    对每个网格点 (u, v) 构造初值（plane_var = plane_val），调用批量 Benettin
    取 λ₁ = max(LE)。分块推进并回调 progress_cb(frac, txt) 以便 GUI 显示进度。

    参数
    ----
    plane_var : 截面法向变量名（如 'z'）；None 取最后一维。
    plane_val : 截面位置（默认 0.0）。
    bounds    : (u_min, u_max, v_min, v_max) 截面坐标范围。
    nx, ny    : 网格分辨率。
    t_trans, t_win, dt : Benettin 积分参数（瞬态时长 / 采样时长 / 步长）。
    progress_cb : 可选回调 progress_cb(frac, text)。

    返回字典
    --------
    X, Y   : (ny, nx) 网格坐标 (u, v)
    L1     : (ny, nx) 该点 λ₁；失败/发散填 np.nan
    valid  : (ny, nx) bool，该点是否得到有效 λ₁
    plane, uv_names : 元信息
    """
    dim = system.dim
    if dim < 3:
        raise ValueError("混沌海分析需要 >= 3 维系统（体积保持才能出海）")
    pv = (dim - 1) if plane_var is None else engine._var_index(system, plane_var)
    uv = [i for i in range(dim) if i != pv]
    u_name, v_name = system.variables[uv[0]], system.variables[uv[1]]
    u0, u1, v0, v1 = bounds
    us = np.linspace(u0, u1, nx)
    vs = np.linspace(v0, v1, ny)
    X, Y = np.meshgrid(us, vs)
    uu = X.ravel()
    vv = Y.ravel()

    S0 = np.zeros((nx * ny, dim))
    S0[:, pv] = plane_val
    S0[:, uv[0]] = uu
    S0[:, uv[1]] = vv

    n_trans = int(round(t_trans / dt))
    n_win = int(round(t_win / dt))
    L1 = np.full((ny, nx), np.nan)
    valid = np.zeros((ny, nx), dtype=bool)
    n_chunk = max(1, ny // 10)
    for r0 in range(0, ny, n_chunk):
        r1 = min(r0 + n_chunk, ny)
        sl = slice(r0 * nx, r1 * nx)
        le, failed = _batched_lyap(system, S0[sl], dt, n_trans, n_win)
        fmat = np.asarray(failed, dtype=bool).reshape(r1 - r0, nx)
        lmat = le[:, 0].reshape(r1 - r0, nx)
        # 发散轨迹会产生异常大的 λ₁, 判为无效（混沌海 λ₁ 通常为 O(0.01~1)）
        finite_ok = np.isfinite(lmat) & (np.abs(lmat) < 50.0)
        L1[r0:r1] = lmat
        valid[r0:r1] = (~fmat) & finite_ok
        if progress_cb:
            progress_cb(r1 / ny, f"λ₁ 场 {r1}/{ny} 行")

    return {
        "X": X, "Y": Y, "L1": L1, "valid": valid,
        "plane": f"{system.variables[pv]}={plane_val:g}",
        "uv_names": (u_name, v_name),
        "bounds": bounds, "nx": nx, "ny": ny,
    }


# ======================================================================
# 3. 守恒性诊断（散度 / Liouville 恒等式 / 单点分类）
# ======================================================================
def conservative_diagnostics(system, ic, t_trans=120.0, t_win=400.0,
                             dt=0.005):
    """对单个初值做守恒系统诊断。

    返回字典:
        divergence     : ⟨∇·F⟩ 轨道平均散度（应 ≈ 0）
        le_spectrum    : (dim,) 降序 Lyapunov 谱
        sum_le         : Σλᵢ
        liouville_err  : Σλᵢ − ⟨∇·F⟩（应 ≈ 0）
        lambda1        : 最大 LE
        is_conservative: |divergence| 与 |liouville_err| 是否都小
        cls            : 'chaotic_sea' / 'regular'
    """
    div = engine.average_divergence(system, ic, t_trans, t_win, dt)
    _, le = engine.lyapunov_spectrum(system, ic=ic, t_trans=t_trans,
                                     t_win=t_win, dt=dt)
    if le is None or np.any(np.isnan(le)):
        return {"divergence": div, "le_spectrum": le, "sum_le": float("nan"),
                "liouville_err": float("nan"), "lambda1": float("nan"),
                "is_conservative": False, "cls": "unknown"}
    sum_le = float(np.nansum(le))
    lam1 = float(np.nanmax(le))
    liouville_err = sum_le - div
    is_cons = (abs(div) < 1e-2) and (abs(liouville_err) < 1e-2)
    cls = "chaotic_sea" if lam1 > 1e-3 else "regular"
    return {"divergence": div, "le_spectrum": le, "sum_le": sum_le,
            "liouville_err": liouville_err, "lambda1": lam1,
            "is_conservative": is_cons, "cls": cls}


def format_conservative_report(diag, system=None, label=""):
    """把 conservative_diagnostics 的结果格式化为可读报告（供 GUI 文本框）。"""
    le = diag.get("le_spectrum")
    if le is None or np.any(np.isnan(le)):
        return f"[{label}] 未能得到有效 Lyapunov 谱（轨道可能发散）。"
    le_str = ", ".join(f"{v:+.4f}" for v in le)
    cls_cn = "混沌海 (chaotic sea)" if diag["cls"] == "chaotic_sea" else \
        "规则 / KAM 岛屿 (regular)"
    lines = []
    if label:
        lines.append(f"=== 初值 {label} ===")
    lines.append(f"  ⟨∇·F⟩ 平均散度      : {diag['divergence']:+.3e}")
    lines.append(f"  Lyapunov 谱 (降序)  : [{le_str}]")
    lines.append(f"  Σλᵢ                 : {diag['sum_le']:+.3e}")
    lines.append(f"  Liouville 误差       : {diag['liouville_err']:+.3e}")
    lines.append(f"  λ₁ (最大)           : {diag['lambda1']:+.4f}")
    lines.append(f"  守恒判定 (|散度|,|Σλ|≈0): "
                 f"{'是' if diag['is_conservative'] else '否'}")
    lines.append(f"  动力学分类           : {cls_cn}")
    return "\n".join(lines)


# ======================================================================
# 4. 庞加莱返回映射 x_n vs x_{n+1}（KAM 岛屿 / 混沌海最直观的判据图）
# ======================================================================
def return_map_from_pts(pts, system, track_var="x", escape=4.0):
    """从庞加莱截面交点数组 pts(N,dim) 构造返回映射 (x_n, x_{n+1}) 配对。

    这是用户手绘图采用的约定：每次 z=0 穿越记一个 track_var 坐标，把连续两次
    穿越的该坐标配对成散点。守恒系统若呈 KAM 岛屿，配对点会沿一条闭合不变曲线
    （如双叶环）排布；若呈混沌海，则散布成弥散云。

    track_var : 配对所用变量名（默认 'x'）；不在变量表内时退化为第 0 维。
    escape    : 坐标绝对值超过该阈值的点视为逃逸伪迹，剔除。
    返回 (M,2) 数组；点不足 2 个时返回空 (0,2)。
    """
    if pts is None or pts.shape[0] < 2:
        return np.zeros((0, 2))
    if track_var in system.variables:
        xidx = system.variables.index(track_var)
    else:
        xidx = 0
    x = pts[:, xidx]
    keep = np.isfinite(x) & (np.abs(x) < escape)
    x = x[keep]
    if x.size < 2:
        return np.zeros((0, 2))
    return np.column_stack([x[:-1], x[1:]])


def return_map(system, ic, t_trans=100.0, t_win=300.0, dt=0.005,
               plane_var=None, plane_val=0.0, direction="up",
               track_var="x", escape=4.0):
    """对单个初值计算返回映射。封装 engine.poincare_section + return_map_from_pts。"""
    _, info = engine.poincare_section(
        system, ic, t_trans=t_trans, t_win=t_win, dt=dt,
        plane_var=plane_var, plane_val=plane_val, direction=direction,
        record_var=None)
    pts = info.get("pts", np.zeros((0, system.dim)))
    return return_map_from_pts(pts, system, track_var, escape)


def return_map_grid(system, plane_var=None, plane_val=0.0, direction="up",
                    bounds=(-1.4, 1.4, -1.4, 1.4), ng=12,
                    t_trans=120.0, t_win=350.0, dt=0.008,
                    track_var="x", escape=2.0, cap=9000):
    """在截面铺 ng×ng 初值网格，逐点算返回映射并合并。

    单条轨迹的返回映射往往只反映它自身（混沌海=弥散带、岛屿=闭曲线），
    要稳定复现「海 + 岛」整体结构，需对截面做**密集初值网格采样**——
    这正是用户手绘图（x_n vs x_{n+1} 双叶闭曲线 + 散点海）的标准画法。

    返回合并后的 (M,2) 数组；点过多时按 cap 随机下采样。
    """
    dim = system.dim
    pv = (dim - 1) if plane_var is None else engine._var_index(system, plane_var)
    uv = [i for i in range(dim) if i != pv]
    u0, u1, v0, v1 = bounds
    us = np.linspace(u0, u1, ng)
    vs = np.linspace(v0, v1, ng)
    UU, VV = np.meshgrid(us, vs)
    fu = UU.ravel()
    fv = VV.ravel()
    allp = []
    rng = np.random.RandomState(0)
    for i in range(fu.size):
        ic = np.zeros(dim)
        ic[pv] = plane_val
        ic[uv[0]] = float(fu[i])
        ic[uv[1]] = float(fv[i])
        try:
            _, info = engine.poincare_section(
                system, tuple(ic), t_trans=t_trans, t_win=t_win, dt=dt,
                plane_var=plane_var, plane_val=plane_val, direction=direction,
                record_var=None)
        except Exception:
            continue
        pts = info.get("pts", np.zeros((0, dim)))
        rm = return_map_from_pts(pts, system, track_var, escape)
        if rm.shape[0]:
            allp.append(rm)
        if sum(p.shape[0] for p in allp) > cap:
            break
    if not allp:
        return np.zeros((0, 2))
    PX = np.vstack(allp)
    if PX.shape[0] > cap:
        PX = PX[rng.choice(PX.shape[0], cap, replace=False)]
    return PX


# ======================================================================
# 5. 黏滞 / 停留时间染色（coarse-grained residence time）
# ======================================================================
# 判据定义（可复算、可证伪，不依赖目视）：
#   对截面铺 ng×ng 初值网格，逐条轨道记录所有 z=plane_val 上穿点及其
#   精确时刻 t_n。给第 n 个交点赋权 w_n = t_n - t_{n-1}（该次返回所经历
#   的物理飞行时间；首点用该轨 Δt 中位数），再把 (u,v) 投到 bins×bins
#   粗网格累加权重，得驻留时间场 R(i,j)。
#   R 大 ⇒ 轨道在该区域反复/长时间逗留 ⇒ 黏滞（cantori / KAM 岛边界）。
#   之所以用 Δt 加权而非单纯计点：规则轨道与混沌轨道的截面穿越频率不同，
#   计点会系统性偏向高频短周期轨道；加权后 R 才是「物理时间」分布。
#   另给单轨「同一 bin 内连续驻留的最长游程」L_max（次数与时长两种口径），
#   直接对应 sticky 轨道被困在岛边的现象。
# ======================================================================
def section_crossings(system, ic, plane_var=None, plane_val=0.0,
                      direction="up", t_trans=60.0, t_win=300.0,
                      dt=0.008, escape=4.0):
    """返回单条轨道的 (pts, times)：截面交点点全坐标与穿越时刻。

    与 engine.poincare_section 的区别：额外给出**穿越时刻**（后者只给 pts），
    用于计算相邻返回的飞行时间 Δt_n。事件用线性插值定位（精度 O(dt²)，
    对粗网格驻留统计足够）；n_points 取满以免 simulate 下采样打乱时间轴。
    """
    dim = system.dim
    pv = (dim - 1) if plane_var is None else engine._var_index(system, plane_var)
    total = float(t_trans) + float(t_win)
    t, traj = engine.simulate(system, ic, total,
                              n_points=int(total / dt) + 2, dt=dt)
    T = np.asarray(traj, dtype=float)
    if T.ndim != 2:
        return np.zeros((0, dim)), np.zeros(0)
    if T.shape[0] != dim:                     # 兼容 (n, dim) 形态
        T = T.T
    m = t >= float(t_trans)
    T, tt = T[:, m], np.asarray(t, dtype=float)[m]
    if T.shape[1] < 2:
        return np.zeros((0, dim)), np.zeros(0)
    idx = engine._crossing_indices(T[pv], 0.0, direction, plane_val)
    if idx.size == 0:
        return np.zeros((0, dim)), np.zeros(0)
    # 发散轨迹会产生 inf/nan，插值时静默忽略（后面用 isfinite 过滤），
    # 避免向用户终端刷 RuntimeWarning。
    with np.errstate(invalid="ignore", over="ignore", divide="ignore"):
        z0 = T[pv][idx] - plane_val
        z1 = T[pv][idx + 1] - plane_val
        den = z0 - z1
        frac = np.where(np.abs(den) > 1e-300,
                        z0 / np.where(np.abs(den) > 1e-300, den, 1.0), 0.0)
        pts = (T[:, idx] + frac * (T[:, idx + 1] - T[:, idx])).T
        tm = tt[idx] + frac * (tt[idx + 1] - tt[idx])
    ok = np.all(np.isfinite(pts), axis=1) & (np.max(np.abs(pts), axis=1)
                                             < escape)
    return pts[ok], tm[ok]


def residence_field(system, bounds=(-1.5, 1.5, -1.5, 1.5),
                    plane_var=None, plane_val=0.0, direction="up",
                    ng=10, bins=48, t_trans=60.0, t_win=250.0,
                    dt=0.01, escape=4.0, progress_cb=None, cap=200000):
    """截面驻留时间场：见本节顶部判据定义。

    返回 dict:
        R        : (bins, bins) 累计驻留时间（R[i,j] 对应 u bin i, v bin j）
        eu, ev   : 网格边界数组
        pts, w   : 全部采样交点 (M,dim) 与其 Δt 权重
        n_traj, n_cross, runs_max, runs_max_time : 黏滞游程统计
        stats    : 对比度 / 分位数 / Gini 等标量
    """
    dim = system.dim
    pv = (dim - 1) if plane_var is None else engine._var_index(system, plane_var)
    uv = [i for i in range(dim) if i != pv]
    u0, u1, v0, v1 = [float(v) for v in bounds]
    us = np.linspace(u0, u1, ng)
    vs = np.linspace(v0, v1, ng)
    UU, VV = np.meshgrid(us, vs)
    fu, fv = UU.ravel(), VV.ravel()
    all_pts, all_w, runs, runs_t = [], [], [], []
    groups = []                       # 每条轨道在拼接数组中的 (start, end)
    cursor = 0
    rng = np.random.default_rng(0)
    n_cross = 0
    for k in range(fu.size):
        ic = np.zeros(dim)
        ic[pv] = plane_val
        ic[uv[0]] = float(fu[k])
        ic[uv[1]] = float(fv[k])
        try:
            pts, tm = section_crossings(
                system, tuple(ic), plane_var=plane_var,
                plane_val=plane_val, direction=direction,
                t_trans=t_trans, t_win=t_win, dt=dt, escape=escape)
        except Exception:
            continue
        if pts.shape[0] < 2:
            continue
        dt_n = np.diff(tm)
        dt_n = dt_n[np.isfinite(dt_n) & (dt_n > 0)]
        if dt_n.size == 0:
            continue
        w = np.empty(pts.shape[0])
        w[0] = float(np.median(dt_n))
        w[1:] = dt_n[:pts.shape[0] - 1] if dt_n.size >= pts.shape[0] - 1 \
            else np.concatenate([dt_n, np.full(pts.shape[0] - 1 - dt_n.size,
                                               float(np.median(dt_n)))])
        all_pts.append(pts)
        all_w.append(w)
        groups.append((cursor, cursor + pts.shape[0]))
        cursor += pts.shape[0]
        n_cross += pts.shape[0]
        # 单轨最长「同一粗网格 bin 内连续驻留」游程
        iu = np.clip(((pts[:, uv[0]] - u0) / (u1 - u0) * bins).astype(int),
                     0, bins - 1)
        iv = np.clip(((pts[:, uv[1]] - v0) / (v1 - v0) * bins).astype(int),
                     0, bins - 1)
        bid = iu * bins + iv
        change = np.concatenate([[True], bid[1:] != bid[:-1], [True]])
        starts = np.where(change)[0]
        lens = np.diff(starts)
        if lens.size:
            j = int(np.argmax(lens))
            runs.append(int(lens[j]))
            runs_t.append(float(np.sum(w[starts[j]:starts[j + 1]])))
        if n_cross > cap:
            break
        if progress_cb and (k % max(1, fu.size // 20) == 0):
            progress_cb((k + 1) / fu.size, "驻留时间场 %d/%d" %
                        (k + 1, fu.size))
    if not all_pts:
        R = np.zeros((bins, bins))
        P = np.zeros((0, dim))
        W = np.zeros(0)
    else:
        P = np.vstack(all_pts)
        W = np.concatenate(all_w)
        R = np.histogram2d(P[:, uv[0]], P[:, uv[1]],
                           bins=(bins, bins),
                           range=((u0, u1), (v0, v1)), weights=W)[0]
    nz = R[R > 0]
    if nz.size:
        srt = np.sort(nz)
        gini = float((2 * np.sum(np.arange(1, srt.size + 1) * srt)
                      / (srt.size * np.sum(srt)) - (srt.size + 1) / srt.size))
        stats = {
            "total_time": float(R.sum()),
            "occupied_bins": int(nz.size),
            "occupancy": float(nz.size / R.size),
            "median": float(np.median(nz)),
            "p90": float(np.percentile(nz, 90)),
            "p99": float(np.percentile(nz, 99)),
            "max": float(nz.max()),
            "contrast_p90_p50": float(np.percentile(nz, 90) /
                                      max(np.median(nz), 1e-12)),
            "gini": gini,
        }
    else:
        stats = {"total_time": 0.0, "occupied_bins": 0, "occupancy": 0.0,
                 "median": 0.0, "p90": 0.0, "p99": 0.0, "max": 0.0,
                 "contrast_p90_p50": 0.0, "gini": 0.0}
    return {"R": R, "eu": np.linspace(u0, u1, bins + 1),
            "ev": np.linspace(v0, v1, bins + 1), "bounds": bounds,
            "uv": uv, "pts": P, "w": W, "bins": bins, "groups": groups,
            "n_traj": int(fu.size), "n_cross": int(n_cross),
            "runs_max": runs, "runs_max_time": runs_t,
            "stats": stats}


def residence_at(field, u, v):
    """查询任意截面点 (u,v) 所在粗网格的累计驻留时间（用于给散点上色）。

    落在统计范围之外的点返回 NaN —— 那是「无数据」，不能当成 0（低黏滞）。
    """
    if field is None or not field.get("R").size:
        return None
    bins = int(field["bins"])
    u0, u1, v0, v1 = field["bounds"]
    fu = np.nan_to_num((np.asarray(u, float) - u0) / (u1 - u0) * bins,
                       nan=-1.0)
    fv = np.nan_to_num((np.asarray(v, float) - v0) / (v1 - v0) * bins,
                       nan=-1.0)
    inside = (fu >= 0) & (fu < bins) & (fv >= 0) & (fv < bins)
    iu = np.clip(fu.astype(int), 0, bins - 1)
    iv = np.clip(fv.astype(int), 0, bins - 1)
    out = np.asarray(field["R"][iu, iv], dtype=float).copy()
    out[~inside] = np.nan
    return out


def format_residence_report(field):
    """驻留时间场统计报告（GUI 结果文本框）。"""
    s = field["stats"]
    runs = np.asarray(field["runs_max"], dtype=float)
    runs_t = np.asarray(field["runs_max_time"], dtype=float)
    lines = ["=== 黏滞 / 停留时间场 (coarse-grained residence) ===",
             "  定义: 每条轨道的截面交点按返回间隔 Δt_n 加权, "
             "累加到 %dx%d 粗网格" % (field["bins"], field["bins"]),
             "  采样轨道 %d 条, 有效截面交点 %d 个"
             % (field["n_traj"], field["n_cross"]),
             "  累计驻留时间 %.2f, 占用网格 %.1f%% (%d/%d)"
             % (s["total_time"], s["occupancy"] * 100,
                s["occupied_bins"], field["R"].size),
             "  R 分位数: 中位 %.3g / p90 %.3g / p99 %.3g / 最大 %.3g"
             % (s["median"], s["p90"], s["p99"], s["max"]),
             "  黏滞对比度 p90/中位 = %.2f;  Gini = %.3f"
             % (s["contrast_p90_p50"], s["gini"])]
    if runs.size:
        lines.append("  单轨最长连续驻留游程: 中位 %.0f 次 / p90 %.0f 次; "
                     "对应时长中位 %.3g / p90 %.3g"
                     % (np.median(runs), np.percentile(runs, 90),
                        np.median(runs_t), np.percentile(runs_t, 90)))
    lines.append("  解读: 高值区 = 轨道反复/长时间逗留 ⇒ cantori / KAM 岛边界黏滞; "
                 "低值区 = 混沌海快速遍历")
    return "\n".join(lines)


