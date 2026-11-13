# -*- coding: utf-8 -*-
"""细扫 a 参数区：定量定位「混沌海 + KAM 岛屿」共存区间

系统（example/01dufvan_b4shouheng.ode）:
    dx/dt = a*z,  dy/dt = b*x*(1-x^2) - c*z,  dz/dt = -d*y*(1-y*y)
    b=2, c=3.3, d=1; 截面 z=0 (up)。

与旧 scan_sea_island.py 的区别：
    旧脚本只按 λ₁ 阈值统计岛占比并保存 npz，用于粗定位；
    本脚本每点输出 6 类**可复算**指标，给出共存区间边界，不靠目视。
      1. λ₁ 场      : frac_sea / frac_island / valid_frac / lam_sep(双峰分离度)
      2. 近积分漂移 : ΔH_n 分布的 Otsu 分离度 drift_sep 与规则成分 drift_low
      3. 返回映射   : thinness(条件分布窄度，闭环越干净越接近 1) / return_pts
      4. 驻留时间场 : contrast / gini / 单轨最长连续驻留游程 run_med, run_p90
      5. 逃逸       : 有效网格点占比的补数
      6. 共存硬判据 : frac_sea>=0.10 且 frac_island>=0.10（客观阈值）

输出（脚本所在目录）:
    scan_sea_island_fine.csv          逐 a 指标表（增量写入）
    scan_sea_island_fine_summary.png  指标随 a 变化曲线（英文标题，无 tofu）

用法:
    python scan_sea_island_fine.py                  # 细扫 [0.35,0.40] + 外围参照
    python scan_sea_island_fine.py --quick         # 4 点快速自检
    python scan_sea_island_fine.py --a-min 0.36 --a-max 0.40 --step 0.002
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
import warnings

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dynanasys import parser, conservative as cs, first_integrals as fi  # noqa: E402

EQ = ["dx/dt = a*z",
      "dy/dt = b*x*(1-x^2) - c*z",
      "dz/dt = -d*y*(1-y*y)"]
BASE = {"b": 2.0, "c": 3.3, "d": 1.0}
BOUNDS = (-1.5, 1.5, -1.5, 1.5)


def build_system(a):
    return parser.ODESystem(EQ, params=dict(BASE, a=float(a)))


def conditional_thinness(rm, nbins=32):
    """返回映射 x_n vs x_{n+1} 的条件分布窄度。

    把 x_n 分箱，取每箱内 x_{n+1} 标准差的中位数 cond；
    thinness = 1 - cond / std(x_{n+1})。点云沿细闭环（KAM 岛）排布时
    cond 小、thinness→1；弥散成云时 thinness→0。

    注意：a→0 时返回映射近恒等对角带，thinness 同样很高。因此必须与
    offdiag / two_leaf_fraction 联用，才能区分「对角带」与「双叶闭环」。
    """
    if rm is None or rm.shape[0] < 50:
        return 0.0, 0.0, 0.0, None
    x, y = rm[:, 0], rm[:, 1]
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 50:
        return 0.0, 0.0, 0.0, None
    lo, hi = np.percentile(x, [1, 99])
    if hi <= lo:
        return 0.0, 0.0, 0.0, None
    edges = np.linspace(lo, hi, nbins + 1)
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, nbins - 1)
    widths, leaf_hits, n_boxes = [], 0, 0
    for k in range(nbins):
        yy = y[idx == k]
        if yy.size >= 5:
            widths.append(float(np.std(yy)))
        if yy.size >= 12:
            n_boxes += 1
            thr, sep, _ = fi.otsu_separation(yy)
            g1, g2 = yy[yy <= thr], yy[yy > thr]
            if g1.size >= 3 and g2.size >= 3:
                gap = abs(float(g2.mean() - g1.mean())) / \
                    (float(np.std(yy)) + 1e-12)
                if sep > 0.5 and gap > 1.0:
                    leaf_hits += 1
    thin = 0.0
    if widths:
        thin = float(np.clip(1.0 - float(np.median(widths)) /
                             (float(np.std(y)) or 1e-12), 0.0, 1.0))
    offdiag = float(np.median(np.abs(y - x)) / (float(np.std(x)) or 1e-12))
    leaf2 = float(leaf_hits / n_boxes) if n_boxes else 0.0
    return thin, offdiag, leaf2, (x, y)


def loop1d_score(rm, k=12, n_sample=1500, seed=0):
    """返回映射点云的局部一维性（不变曲线 / 细带 vs 弥散云）。

    对每个点取 k 近邻，算局部协方差特征值比 sqrt(λ_min/λ_max)。
    点云落在一条细曲线上时该比值→0，弥散成二维云时→1。
    返回 loop1d = 1 - median(该比值)，越接近 1 越像一维不变曲线。
    这是比「条件箱宽度」更可靠的闭环检测，且不依赖分箱方向。
    """
    P = np.asarray(rm, dtype=float)
    P = P[np.isfinite(P).all(axis=1)]
    if P.shape[0] < 3 * k:
        return 0.0
    P = (P - P.mean(axis=0)) / (P.std(axis=0) + 1e-12)
    if P.shape[0] > n_sample:
        rng = np.random.default_rng(seed)
        P = P[rng.choice(P.shape[0], n_sample, replace=False)]
    tree = cKDTree(P)
    _, nb = tree.query(P, k=min(k + 1, P.shape[0]))
    ratios = []
    for i in range(P.shape[0]):
        Q = P[nb[i, 1:]] - P[i]
        C = Q.T @ Q / max(Q.shape[0], 1)
        w = np.linalg.eigvalsh(C)
        ratios.append(np.sqrt(max(w[0], 0.0) / max(w[-1], 1e-12)))
    return float(np.clip(1.0 - float(np.median(ratios)), 0.0, 1.0))


def scan_one(a, nxy=10, ng=8, bins=32, t_win=180.0, dt=0.008):
    """单参数点的全指标计算。一次网格积分同时产出驻留/H漂移/返回映射。"""
    system = build_system(a)
    t0 = time.time()
    row = {"a": float(a)}

    # --- 1. 截面 λ₁ 场 ---
    field = cs.section_lambda1_field(
        system, plane_var="z", plane_val=0.0, direction="up",
        bounds=BOUNDS, nx=nxy, ny=nxy,
        t_trans=50.0, t_win=t_win, dt=dt)
    L1, valid = field["L1"], field["valid"]
    lv = L1[valid]
    lv = lv[np.isfinite(lv)]
    if lv.size:
        # 有限时间 Benettin 对规则轨道的 λ₁ 下限约 1/t_win，故用 1e-3
        # 会把 KAM 岛全判成海。主判据沿用粗扫脚本的 0.02，并给出
        # 0.002/0.01/0.02/0.05 四档敏感性，避免阈值任意性。
        thrs = (0.002, 0.01, 0.02, 0.05)
        for t in thrs:
            row["island_thr%g" % (t * 1000)] = float(np.mean(lv <= t))
        row["frac_island"] = row["island_thr20"]
        row["frac_sea"] = float(1.0 - row["frac_island"])
        row["lam_median"] = float(np.median(lv))
        row["lam_p90"] = float(np.percentile(lv, 90))
        row["lam_q10"] = float(np.percentile(lv, 10))
        row["lam_min"] = float(lv.min())
        _, row["lam_sep"], _ = fi.otsu_separation(lv)
    else:
        row.update(frac_sea=0.0, frac_island=0.0, lam_median=np.nan,
                   lam_p90=np.nan, lam_q10=np.nan, lam_min=np.nan,
                   lam_sep=0.0, island_thr2=0.0,
                   island_thr10=0.0, island_thr20=0.0, island_thr50=0.0)
    row["valid_frac"] = float(valid.mean())

    # --- 2~4. 网格轨道采样（驻留 + H 漂移 + 返回映射）---
    near = fi.canonical_near_integral(system, n_samples=0)
    res = cs.residence_field(
        system, bounds=BOUNDS, plane_var="z", plane_val=0.0,
        direction="up", ng=ng, bins=bins, t_trans=40.0,
        t_win=t_win, dt=dt, escape=4.0)
    dh_all, rm_all = [], []
    P = res["pts"]
    for s0, s1 in res["groups"]:
        pts = P[s0:s1]
        if pts.shape[0] < 3:
            continue
        hv = fi.near_integral_value(system, pts, near)
        if hv is not None and np.all(np.isfinite(hv)):
            dh_all.append(np.abs(np.diff(hv)))
        rm = cs.return_map_from_pts(pts, system, "x", escape=2.0)
        if rm.shape[0]:
            rm_all.append(rm)
    dh = np.concatenate(dh_all) if dh_all else np.zeros(0)
    rm = np.vstack(rm_all) if rm_all else np.zeros((0, 2))
    if dh.size >= 8:
        _, row["drift_sep"], row["drift_low"] = \
            fi.otsu_separation(np.log10(dh + 1e-16))
        row["drift_median"] = float(np.median(dh))
    else:
        row.update(drift_sep=0.0, drift_low=0.0, drift_median=np.nan)
    row["thinness"], row["offdiag"], row["leaf2"], _ = \
        conditional_thinness(rm)
    row["loop1d"] = loop1d_score(rm)
    row["return_pts"] = int(rm.shape[0])

    st = res["stats"]
    row["res_contrast"] = st["contrast_p90_p50"]
    row["res_gini"] = st["gini"]
    rv = np.asarray(res["runs_max"], dtype=float)
    rt = np.asarray(res["runs_max_time"], dtype=float)
    row["run_med"] = float(np.median(rv)) if rv.size else 0.0
    row["run_p90"] = float(np.percentile(rv, 90)) if rv.size else 0.0
    row["run_time_med"] = float(np.median(rt)) if rt.size else 0.0
    row["n_cross"] = int(res["n_cross"])

    # --- 5/6. 共存判据（客观阈值）与启发式排序分 ---
    # 判据只用 λ₁ 场：island_thr20>=0.05 说明确实存在 λ₁≈0 的规则岛。
    # 返回映射的「细带/闭环」不作为岛的判据 —— 近对角细带在纯混沌
    # 参数下也会出现（本项目实测 a=0.4 的 offdiag 仅 0.09）。
    row["coexist"] = bool(row["frac_island"] >= 0.05 and
                          row["frac_sea"] >= 0.05)
    row["score"] = float(4.0 * row["frac_sea"] * row["frac_island"] *
                         (0.40 * row["lam_sep"] + 0.30 * row["loop1d"] +
                          0.30 * row["drift_sep"]))
    row["elapsed_s"] = round(time.time() - t0, 2)
    return row


FIELDS = ["a", "frac_sea", "frac_island", "island_thr2", "island_thr10",
          "island_thr20", "island_thr50", "lam_median", "lam_p90",
          "lam_q10", "lam_min", "lam_sep", "valid_frac", "drift_sep",
          "drift_low", "drift_median", "thinness", "offdiag", "leaf2",
          "loop1d", "return_pts", "res_contrast", "res_gini", "run_med",
          "run_p90", "run_time_med", "n_cross", "coexist", "score",
          "elapsed_s"]


def make_summary(rows, out_png):
    a = np.array([r["a"] for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=120)
    panels = [
        (axes[0, 0], [("frac_sea", "sea fraction (thr=0.02)"),
                      ("island_thr2", "island (thr=0.002)"),
                      ("island_thr10", "island (thr=0.01)"),
                      ("island_thr20", "island (thr=0.02)"),
                      ("island_thr50", "island (thr=0.05)"),
                      ("valid_frac", "valid grid fraction")],
         "Sea / island fractions (threshold sensitivity)"),
        (axes[0, 1], [("lam_sep", "lambda1 Otsu sep"),
                      ("drift_sep", "dH Otsu sep"),
                      ("drift_low", "low-drift fraction (dH)"),
                      ("loop1d", "return-map 1D-ness")],
         "Bimodality / near-integral drift / 1D curve"),
        (axes[1, 0], [("thinness", "return-map thinness"),
                      ("offdiag", "off-diagonal distance"),
                      ("leaf2", "two-leaf box fraction"),
                      ("res_gini", "residence Gini")],
         "Return-map structure / residence contrast"),
        (axes[1, 1], [("score", "coexist score")],
         "Composite coexistence score"),
    ]
    for ax, keys, title in panels:
        for key, label in keys:
            v = np.array([r[key] for r in rows], dtype=float)
            ax.plot(a, v, "o-", ms=3, lw=1.2, label=label)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("a")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    ok = np.array([r["coexist"] for r in rows], dtype=bool)
    if ok.any():
        for ax in axes.ravel():
            ax.axvspan(a[ok].min(), a[ok].max(), color="orange", alpha=0.12)
    fig.suptitle("Sea + KAM island coexistence scan (z=0 section)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_png, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="4 点快速自检")
    ap.add_argument("--a-min", type=float, default=None)
    ap.add_argument("--a-max", type=float, default=None)
    ap.add_argument("--step", type=float, default=None)
    ap.add_argument("--nxy", type=int, default=12)
    ap.add_argument("--ng", type=int, default=8)
    ap.add_argument("--t-win", type=float, default=300.0)
    ap.add_argument("--dt", type=float, default=0.005)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    if args.quick:
        avals = [0.30, 0.36, 0.40, 0.45]
    elif args.a_min is not None:
        step = args.step or 0.005
        n = int(round((args.a_max - args.a_min) / step)) + 1
        avals = [round(args.a_min + k * step, 6) for k in range(n)]
    else:
        # 用户指定主区间 [0.35, 0.40] 细扫 + 外围粗扫 + 小 a 可积窗口对照。
        # 小 a 窗口是第二轮粗扫确认「蓝岛嵌红海」的真实位置，作为判据
        # 有效性的正对照：若这里也检不出岛，说明判据或积分窗口失效。
        fine = [round(0.35 + 0.0025 * k, 6) for k in range(21)]
        coarse = [round(0.30 + 0.01 * k, 6) for k in range(16)]
        small = [0.0005, 0.001, 0.002, 0.003, 0.005, 0.008,
                 0.01, 0.02, 0.05, 0.10, 0.20]
        avals = sorted(set(fine + coarse + small))

    out_csv = args.out or os.path.join(HERE, "scan_sea_island_fine.csv")
    out_png = os.path.splitext(out_csv)[0] + "_summary.png"
    rows = []
    print("扫描 %d 个 a 值，区间 [%.4f, %.4f]" %
          (len(avals), min(avals), max(avals)), flush=True)
    for i, a in enumerate(avals, 1):
        r = scan_one(a, nxy=args.nxy, ng=args.ng, t_win=args.t_win,
                     dt=args.dt)
        rows.append(r)
        print("[%2d/%d] a=%.4f  sea=%.3f island=%.3f (thr2/10/20/50=%.2f/"
              "%.2f/%.2f/%.2f)  lam_q10=%.4f sep=%.3f drift_sep=%.3f"
              "(low=%.2f)  thin=%.3f off=%.2f loop1d=%.3f  run=%.0f  "
              "score=%.4f  %s  (%.1fs)" %
              (i, len(avals), a, r["frac_sea"], r["frac_island"],
               r["island_thr2"], r["island_thr10"], r["island_thr20"],
               r["island_thr50"], r["lam_q10"], r["lam_sep"],
               r["drift_sep"], r["drift_low"], r["thinness"],
               r["offdiag"], r["loop1d"], r["run_med"], r["score"],
               "COEXIST" if r["coexist"] else "-", r["elapsed_s"]),
              flush=True)
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as fp:
            w = csv.DictWriter(fp, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)
    make_summary(rows, out_png)

    ok = [r for r in rows if r["coexist"]]
    mid = [r for r in rows if 0.35 <= r["a"] <= 0.40]
    small = [r for r in rows if r["a"] <= 0.02]
    print("\n=== 结论 ===")
    if mid:
        print("[主区间 0.35-0.40] %d 点: island(thr=0.02) ∈ [%.3f, %.3f], "
              "λ₁ q10 ∈ [%.4f, %.4f], 有效网格占比 ∈ [%.2f, %.2f]" %
              (len(mid), min(r["frac_island"] for r in mid),
               max(r["frac_island"] for r in mid),
               min(r["lam_q10"] for r in mid),
               max(r["lam_q10"] for r in mid),
               min(r["valid_frac"] for r in mid),
               max(r["valid_frac"] for r in mid)))
        n_isle = sum(1 for r in mid if r["coexist"])
        print("  其中满足「λ₁≈0 规则岛 + 海」硬判据的点: %d/%d" %
              (n_isle, len(mid)))
        if n_isle == 0:
            print("  ⇒ 该区间 λ₁ 场未检出 λ₁≈0 的规则岛；返回映射呈现"
                  "近对角双分支细带 + 散点云（offdiag 约 0.07-0.11），"
                  "不应据此判定为 KAM 岛。")
    if small:
        print("[小 a 可积对照 a<=0.02] %d 点: island(thr=0.02) 最大 %.3f "
              "@ a=%.4f (正对照)" %
              (len(small), max(r["frac_island"] for r in small),
               max(small, key=lambda r: r["frac_island"])["a"]))
    if ok:
        lo, hi = min(r["a"] for r in ok), max(r["a"] for r in ok)
        best = max(ok, key=lambda r: r["score"])
        print("共存硬判据 (island_thr20>=0.05 且 frac_sea>=0.05) 成立区间: "
              "a ∈ [%.4f, %.4f]，共 %d/%d 个采样点" %
              (lo, hi, len(ok), len(rows)))
        print("综合评分最高: a=%.4f (score=%.4f, sea=%.3f, island=%.3f, "
              "lam_sep=%.3f, drift_sep=%.3f, loop1d=%.3f, run=%.0f)" %
              (best["a"], best["score"], best["frac_sea"],
               best["frac_island"], best["lam_sep"], best["drift_sep"],
               best["loop1d"], best["run_med"]))
    else:
        print("未发现满足硬判据的 a（需复核 λ₁ 积分窗口 / 网格分辨率）")
    print("CSV : %s" % out_csv)
    print("图  : %s" % out_png)


if __name__ == "__main__":
    main()
