# -*- coding: utf-8 -*-
"""探针：守恒系统「混沌海 + KAM 岛屿」验证（dynsys10 单版 MVP）

系统（来自 example/01dufvan_b4shouheng.ode）:
    dx/dt = a*z
    dy/dt = b*x*(1-x^2) - c*z
    dz/dt = -d*y*(1-y*y)
参数 b=2, c=3.3, d=1；初值 (0.9, -0.9, 0.00)。

本探针演示三种 regime（由耦合参数 a 控制混沌性）：
  * 纯混沌海   a=0.5   —— 有界区域内 λ₁ 全为正，无大 KAM 岛屿；
  * 近对角细带 a=0.4   —— 返回映射为双分支细带 + 散点云（不是闭合 KAM 环）；
  * 海+KAM岛屿 a=0.002 —— 细扫确认的 λ₁≈0 规则岛 + 混沌海共存区。
  （依据 scan_sea_island_fine.csv：λ₁≈0 的岛只出现在 a<=0.02。）

对每个 regime 做四件事：
  (1) 守恒性诊断：⟨∇·F⟩ ≈ 0 ?  Σλᵢ ≈ 0 (Liouville) ?
  (2) 首次积分 H 解析探测（精确秩 + 近积分漂移律）；
  (3) 截面 λ₁ 网格场 + 庞加莱截面散点 (x,y) + 返回映射 (x_n, x_{n+1})；
  (4) 可选 --sticky：第 2 张散点图按 coarse-grained 驻留时间染色。

输出：每个 regime 三张独立 PNG（编号 1/2/3）：
  1_Section_lambda1_field / 2_Poincare_section_scatter / 3_Poincare_return_map
即 01dufvan_b4shouheng_a0.4_1_*.png 等，另附控制台摘要。
可用 --a 0.4 只跑单个 a；默认三种都跑。
"""
import os
import sys
import time
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings("ignore")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dynanasys import engine, conservative, parser, first_integrals as fi  # noqa: E402

# --------------------------- 系统定义 ---------------------------
EQ = [
    "dx/dt = a*z",
    "dy/dt = b*x*(1-x^2) - c*z",
    "dz/dt = -d*y*(1-y*y)",
]
BASE_PARAMS = {"a": 0.5, "b": 2.0, "c": 3.3, "d": 1.0}
IC = (0.9, -0.9, 0.00)
DT = 0.005
T_TRANS = 120.0
T_WIN = 300.0


def run_regime(a, bounds, nxy=18, sticky=False):
    """对给定 a 跑一组: 诊断 + 首次积分 + λ₁ 场 + 庞加莱散点 + 返回映射。

    返回 (figs, lines)，figs 为三张独立图（λ₁场 / 散点 / 返回映射）。
    sticky=True 时第 2 张散点图改用驻留时间场网格轨道并上色。
    """
    t0 = time.time()
    params = dict(BASE_PARAMS, a=a)
    sys_obj = parser.ODESystem(EQ, params=params)
    lines = []
    lines.append(f"########## regime a = {a} ##########")
    lines.append(f"[系统] 变量={sys_obj.variables} 参数={sys_obj.params}")
    lines.append(f"[系统] 散度 ≡ 0 (体积保持) -> 若有混沌必为混沌海")

    # (1) 守恒性诊断（单点）
    diag = conservative.conservative_diagnostics(
        sys_obj, IC, t_trans=T_TRANS, t_win=T_WIN, dt=DT)
    if diag["cls"] == "unknown":
        diag = conservative.conservative_diagnostics(
            sys_obj, (IC[0] + 0.05, IC[1] - 0.05, IC[2]),
            t_trans=T_TRANS, t_win=T_WIN, dt=DT)
    lines.append("--- (1) 守恒性诊断 ---")
    lines.append(conservative.format_conservative_report(diag, label="IC"))

    # (1b) 首次积分 H 解析探测（精确秩 + 近积分漂移律）
    lines.append("--- (1b) 首次积分解析探测 ---")
    lines.append(fi.format_integral_report(
        fi.polynomial_first_integral_probe(sys_obj, 6, exact=True,
                                           control=True),
        fi.canonical_near_integral(sys_obj, n_samples=20000),
        a_value=a))

    # (2) 截面 λ₁ 网格场 (z=0)
    lines.append(f"--- (2) 截面 λ₁ 网格场 (z=0, 网格 {nxy}x{nxy}) ---")
    field = conservative.section_lambda1_field(
        sys_obj, plane_var="z", plane_val=0.0, direction="up",
        bounds=bounds, nx=nxy, ny=nxy,
        t_trans=T_TRANS, t_win=T_WIN, dt=DT)
    L1 = field["L1"]
    valid = field["valid"]
    lv = L1[valid]
    if lv.size:
        # 有限时间 Benettin 对规则轨道的 λ₁ 下限约 1/t_win，用 1e-3
        # 会把 KAM 岛全判成海。与 scan_sea_island_fine.py 统一为主判据
        # 0.02 + 四档阈值敏感性。
        thrs = (0.002, 0.01, 0.02, 0.05)
        lines.append(f"    有效网格点: {valid.sum()}/{valid.size}")
        lines.append(f"    λ₁ 范围: [{lv.min():+.4f}, {lv.max():+.4f}]")
        lines.append("    岛屿占比(阈值 0.002/0.01/0.02/0.05): "
                     + "/".join(f"{np.mean(lv <= t)*100:.1f}%"
                                for t in thrs))
        lines.append(f"    混沌海占比(主判据 λ₁>0.02): "
                     f"{(1 - np.mean(lv <= 0.02))*100:.1f}%")
    else:
        lines.append("    无有效网格点(轨迹大多发散/逃逸)")

    # (3) 庞加莱截面散点 (x,y) + 返回映射 (x_n, x_{n+1}, 密集初值网格)
    ics = [
        (0.9, -0.9, 0.0), (0.3, 0.3, 0.0), (-0.6, 0.8, 0.0),
        (1.2, -0.4, 0.0), (-1.0, -1.0, 0.0), (0.0, 1.4, 0.0),
    ]
    scatter = {}
    lines.append("--- (3) 庞加莱截面散点 + 返回映射 ---")
    for ic in ics:
        _, info = engine.poincare_section(
            sys_obj, ic, t_trans=100.0, t_win=300.0, dt=DT,
            plane_var="z", plane_val=0.0, direction="up", record_var=None)
        pts = info.get("pts", np.zeros((0, 3)))
        n_cross = int(pts.shape[0])
        n_in = 0
        if n_cross:
            xy = pts[:, :2]
            keep = np.all(np.abs(xy) < 4.0, axis=1)
            xy = xy[keep]
            n_in = int(xy.shape[0])
            if n_in:
                scatter[ic] = xy
        lines.append(f"    ic={ic} -> 截面交点 {n_cross} 个 (有界内点 {n_in})")
    # 返回映射用密集初值网格, 稳定复现"海+岛"(用户手绘双叶环)
    return_pts = conservative.return_map_grid(
        sys_obj, plane_var="z", plane_val=0.0, direction="up", bounds=bounds,
        ng=12, t_trans=120.0, t_win=350.0, dt=0.008, track_var="x",
        escape=2.0, cap=9000)
    lines.append(f"    返回映射点 (x_n,x_n+1): {return_pts.shape[0]} 个")

    # --------------------------- 绘图：三张独立图 ---------------------------
    figs = []

    # 1. Section lambda1 field
    fig, ax = plt.subplots(1, 1, figsize=(6.0, 4.5), dpi=110)
    L1m = np.ma.masked_invalid(L1)
    vmax = float(np.nanmax(np.abs(L1m))) or 1.0
    im = ax.pcolormesh(field["X"], field["Y"], L1m,
                       cmap=matplotlib.colormaps["jet"],
                       vmin=-vmax, vmax=vmax, shading="auto")
    fig.colorbar(im, ax=ax, label=r"$\lambda_1$ (max LE)")
    if valid.any():
        try:
            ax.contour(field["X"], field["Y"], L1m, levels=[0.0],
                       colors="white", linewidths=1.2, linestyles="--")
        except Exception:
            pass
    ax.set_xlabel(field["uv_names"][0]); ax.set_ylabel(field["uv_names"][1])
    ax.set_title("Section lambda1 field (red=sea, blue=island)")
    fig.tight_layout()
    figs.append(("1_Section_lambda1_field", fig))

    # 2. Poincare section scatter —— 两轴按实际数据自动缩放
    fig, ax = plt.subplots(1, 1, figsize=(6.0, 4.5), dpi=110)
    chunks = []
    residence = None
    if sticky:
        residence = conservative.residence_field(
            sys_obj, bounds=bounds, plane_var="z", plane_val=0.0,
            direction="up", ng=10, bins=32, t_trans=60.0,
            t_win=240.0, dt=0.008, escape=4.0)
        lines.append("--- (4) 黏滞 / 停留时间场 ---")
        lines.append(conservative.format_residence_report(residence))
        P0 = residence["pts"]
        uv = residence["uv"]
        u, v = P0[:, uv[0]], P0[:, uv[1]]
        r = conservative.residence_at(residence, u, v)
        ok = np.isfinite(r) & (r > 0)
        if ok.any():
            sc = ax.scatter(u[ok], v[ok], s=4, c=np.log1p(r[ok]),
                            cmap=matplotlib.colormaps["inferno"], alpha=0.8)
            fig.colorbar(sc, ax=ax, label="log(1 + residence time)")
            chunks.append(np.column_stack([u[ok], v[ok]]))
            ax.set_title("Poincare section scatter - residence (z=0)")
    if not chunks:
        for ic, p in scatter.items():
            ax.scatter(p[:, 0], p[:, 1], s=2, alpha=0.5)
            chunks.append(p[:, :2])
        ax.set_title("Poincare section scatter (z=0)")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    if chunks:
        P = np.vstack(chunks)
        for setter, lo, hi in (
            (ax.set_xlim, float(P[:, 0].min()), float(P[:, 0].max())),
            (ax.set_ylim, float(P[:, 1].min()), float(P[:, 1].max())),
        ):
            span = max(hi - lo, 1e-9)
            setter(lo - 0.05 * span, hi + 0.05 * span)
        lines.append("    散点自适应范围: x∈[%.3g, %.3g], y∈[%.3g, %.3g]"
                     % (P[:, 0].min(), P[:, 0].max(),
                        P[:, 1].min(), P[:, 1].max()))
    fig.tight_layout()
    figs.append(("2_Poincare_section_scatter", fig))

    # 3. Poincare return map
    fig, ax = plt.subplots(1, 1, figsize=(6.0, 4.5), dpi=110)
    if return_pts.shape[0]:
        ax.scatter(return_pts[:, 0], return_pts[:, 1], s=2,
                   alpha=0.4, color="#6a0dad")
    m = 1.6
    ax.plot([-m, m], [-m, m], "k--", lw=0.6)
    ax.set_xlabel("x_n"); ax.set_ylabel("x_{n+1}")
    ax.set_title("Poincare return map (x_n vs x_{n+1})")
    ax.set_xlim(-m, m); ax.set_ylim(-m, m)
    ax.set_aspect("equal")
    fig.tight_layout()
    figs.append(("3_Poincare_return_map", fig))

    lines.append(f"[完成] regime a={a} 用时 {time.time()-t0:.1f}s")
    return figs, lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", type=float, default=None,
                    help="只跑单个 a (默认三种: 0.5 / 0.4 / 0.002)")
    ap.add_argument("--sticky", action="store_true",
                    help="第 2 张散点图按驻留时间染色")
    args = ap.parse_args()

    regimes = [(0.5, (-1.4, 1.4, -1.4, 1.4)),
               (0.4, (-1.5, 1.5, -1.5, 1.5)),
               (0.002, (-1.5, 1.5, -1.5, 1.5))]
    if args.a is not None:
        regimes = [(args.a, (-1.5, 1.5, -1.5, 1.5))]

    for a, bounds in regimes:
        figs, lines = run_regime(a, bounds, sticky=args.sticky)
        for name, fig in figs:
            out = os.path.join(HERE, f"01dufvan_b4shouheng_a{a}_{name}.png")
            fig.savefig(out, dpi=130)
            print(f"[图像已存] {out}")
            plt.close(fig)
        print("\n".join(lines))
        print()


if __name__ == "__main__":
    main()
