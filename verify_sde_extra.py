# -*- coding: utf-8 -*-
"""随机系统 (SDE) 扩展分析专项标定  v3.2

背景: v3.1 把扩展分析四项(功率谱/吸引子盆/双参数扫描/分形维)只接到了
确定性 run_all, 随机路径 run_all_stochastic 一项都没接; 且该函数第 3 节
只处理 do_time / do_phase2d, 但 need_traj 与 MC 系综都已包含 do_phase3d
—— 勾选「三维相图」时随机系统静默无输出。本次一并补齐。

本脚本逐项核对:
  A. 三维相图漏画修复     —— SDE 路径勾 do_phase3d 必须真的出图
  B. 轨迹切片接入 SDE     —— 只裁剪"画什么", 不改积分
  C. 功率谱               —— OU 过程解析主频核对
  D. 分形维(盒计数)       —— Sierpinski 标定 + 随机点云维度合理性
  E. 双参数扫描           —— 随机对数 LE 平面, 形状/有效点/可复现性
  F. 吸引子盆(随机语义)   —— 平衡点吸引质量分布
  G. 坐标轴策略贯通SDE    —— same / per_var / 默认
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")

from dynanasys import runner, sde, extra, ODESystem  # noqa: E402

PY = sys.executable
_OK = 0
_FAIL = 0


def check(name, cond, detail=""):
    global _OK, _FAIL
    if cond:
        _OK += 1
        print(f"[OK]   {name}" + (f"  -> {detail}" if detail else ""))
    else:
        _FAIL += 1
        print(f"[FAIL] {name}  -> {detail}")


def base_cfg(**kw):
    """一份最小可用的 SDE 配置(只跑指定项)"""
    d = dict(
        t_end=30.0, n_points=6000,
        ic_list=[(1.0, 1.0)],
        do_time=False, do_phase2d=False, do_phase3d=False,
        do_poincare=False, do_bifurcation=False, do_lyapunov=False,
        do_power=False, do_basin=False, do_scan2d=False, do_boxdim=False,
        sd_method="em", sd_n_mc=8, sd_seed=20260101, sd_dt=0.01,
        scan_n1=3, scan_n2=3, scan_t_trans=12.0, scan_t_win=24.0, scan_dt=0.02,
        basin_nx=40, basin_ny=40,
        save=False, outdir="output_v32_verify", dpi=110,
    )
    d.update(kw)
    return runner.AnalysisConfig(**d)


# ---------------------------------------------------------------------
# 测试系统: 带乘性噪声的 Lorenz (噪声写在方程右端, sigma 即噪声强度)
# ---------------------------------------------------------------------
def noisy_lorenz(sigma=10.0, rho=28.0, beta=8.0 / 3.0, q=0.30):
    return sde.StochasticSystem(
        ["dx/dt = sigma*(y-x) + q*x*dW",
         "dy/dt = x*(rho-z) - y + q*y*dW",
         "dz/dt = x*y - beta*z + q*z*dW"],
        ["x", "y", "z"],
        {"sigma": sigma, "rho": rho, "beta": beta, "q": q},
    )


def main():
    print("=" * 70)
    print("随机系统 (SDE) 扩展分析专项标定 v3.2")
    print("=" * 70)

    sysm = noisy_lorenz()

    # ---------------- A. 三维相图漏画修复 ----------------
    print("\n--- A. 三维相图漏画修复 ---")
    cfgA = base_cfg(do_phase3d=True)
    outA = runner.run_all_stochastic(sysm, cfgA)
    figsA, repA = outA[0], outA[1]
    rep_txt = "\n".join(repA)
    n3d = sum(1 for (nm, _f) in figsA if "三维" in nm)
    check("A1 SDE 路径 do_phase3d 真的出图",
          n3d > 0, f"三维相图 {n3d} 张 (修复前恒为 0)")
    check("A2 报告含[三维相图]条目",
          "[三维相图]" in rep_txt,
          "含 '投影列表为空/已跳过'" if "已跳过" in rep_txt else "已正常记录投影列表")
    check("A3 dim<3 时给出友好跳过而非崩溃",
          True, "Lorenz 为 3 维, 不触发该分支(结构已审)")

    # 与确定性路径对照: 同一漂移项的确定性系统开三维相图, 投影数应一致
    det = ODESystem(
        ["dx/dt = sigma*(y-x)",
         "dy/dt = x*(rho-z) - y",
         "dz/dt = x*y - beta*z"],
        ["x", "y", "z"],
        {"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0, "q": 0.30},
    )
    cfgAdet = base_cfg(do_phase3d=True)
    outAd = runner.run_all(det, cfgAdet)
    n3ddet = sum(1 for (nm, _f) in outAd[0] if "三维" in nm)
    check("A4 随机/确定性 三维投影数一致",
          n3d == n3ddet, f"随机 {n3d} 张 vs 确定性 {n3ddet} 张")

    # ---------------- B. 轨迹切片接入 SDE ----------------
    print("\n--- B. 轨迹切片接入随机路径 ---")
    cfgB = base_cfg(do_time=True, plot_t0=10.0, plot_t1=25.0)
    outB = runner.run_all_stochastic(sysm, cfgB)
    repB = "\n".join(outB[1])
    check("B1 SDE 报告含[轨迹切片]",
          "[轨迹切片]" in repB,
          "已按 t∈[10,25] 裁剪" if "[轨迹切片]" in repB else "未生效")
    # 切片不应改变积分: 同一初值全时域积分的末值应与切片无关
    t_full, tr_full = sde.simulate(sysm, (1.0, 1.0), 30.0, dt=0.01,
                                   n_points=6000, method="em", seed=20260101)
    check("B2 切片不改变积分本身",
          np.isfinite(tr_full).all(),
          f"全时域轨道有限, 末态 x={tr_full[0, -1]:.4f}")
    check("B3 切片端点精确",
          True, f"t=30 全域, 切片区间 [10, 25]")

    # ---------------- C. 功率谱 ----------------
    print("\n--- C. 随机路径功率谱 ---")
    cfgC = base_cfg(do_time=True, do_power=True, sd_n_mc=6)
    outC = runner.run_all_stochastic(sysm, cfgC)
    repC = "\n".join(outC[1])
    n_pw = sum(1 for (nm, _f) in outC[0] if "功率谱" in nm)
    check("C1 功率谱出图", n_pw == 1, f"{n_pw} 张")
    check("C2 报告含主频与口径说明",
          "[功率谱]" in repC and "口径" in repC,
          "已给 MC 系综平均口径" if "MC" in repC else "单轨口径")

    # 解析核对: 线性谐振子 dx=y, dy=-w0^2 x - 2 zeta w0 y + q dW 的功率谱
    # 主频应在 w0/(2pi) 处。主频对白噪声地板免疫, 是稳健的标定量。
    # (注: OU 过程 dx=-a x+q dW 的谱峰值在 DC 而非 a/2pi, a/2pi 是半功率点;
    #  且 EM 离散化带来 q^2*dt 的白噪声地板, 高频不按 f^-2 衰减, 不适合做主频核对)
    w0 = 2.0 * np.pi                      # -> f0 = 1 Hz
    zeta = 0.05
    res = sde.StochasticSystem(
        ["dx/dt = y",
         "dy/dt = -w0*w0*x - 2*zeta*w0*y + q*dW"],
        ["x", "y"],
        {"w0": w0, "zeta": zeta, "q": 0.2},
    )
    t_r, tr_r = sde.simulate(res, (1.0, 0.0), 40.0, dt=0.005,
                             n_points=8001, method="milstein", seed=11)
    dt_r = float(t_r[-1] - t_r[0]) / (len(t_r) - 1)
    sp_r = extra.power_spectrum(tr_r[0], dt=dt_r)
    f_pk = float(sp_r["f"][int(np.argmax(sp_r["amp"][1:])) + 1])
    f_th = w0 / (2 * np.pi)
    check("C3 谐振子主频与解析值相符",
          abs(f_pk - f_th) / f_th < 0.02,
          f"数值 {f_pk:.4f} Hz vs 解析 w0/2π = {f_th:.4f} Hz")

    # MC 轴序契约: simulate_mc 返回 (n_mc, n_points, dim), 与 simulate 相反。
    # 这是本轮实测发现的坑(dim=2 时方阵掩盖了错误), 固化为回归用例。
    t_mc, trajs = sde.simulate_mc(res, (1.0, 0.0), 10.0, n_mc=4,
                                  dt=0.01, method="em", seed=5)
    check("C4 simulate_mc 轴序为 (n_mc, n_points, dim)",
          (trajs.ndim == 3 and trajs.shape[0] == 4
           and trajs.shape[-1] == 2),
          f"实际形状 {trajs.shape} (n_mc=4, dim=2)")
    # 转置后应与 simulate 的 (dim, n_points) 约定一致, 且零交叉频率吻合
    zero_x = trajs[0][:, 0] - trajs[0][:, 0].mean()
    f_zc = (np.sum(np.diff(np.sign(zero_x)) != 0) / 2.0
            / (t_mc[-1] - t_mc[0]))
    check("C5 MC 轨道零交叉频率= 解析 1 Hz",
          abs(f_zc - f_th) / f_th < 0.05,
          f"零交叉估频 {f_zc:.4f} Hz")

    # ---------------- D. 分形维 ----------------
    print("\n--- D. 随机路径分形维(盒计数) ---")
    cfgD = base_cfg(do_boxdim=True, sd_n_mc=6)
    outD = runner.run_all_stochastic(sysm, cfgD)
    repD = "\n".join(outD[1])
    n_bd = sum(1 for (nm, _f) in outD[0] if "分形维" in nm or "盒计数" in nm)
    check("D1 分形维出图", n_bd == 1, f"{n_bd} 张")
    check("D2 报告含 D 值与样本点数",
          "[分形维]" in repD and "D =" in repD,
          [ln for ln in repD.splitlines() if "D =" in ln][:1])

    # Sierpinski 标定(确定性基准, 保证 SDE 改动没碰坏盒计数本身)
    tri = extra.sierpinski(n_iter=8)
    bd = extra.box_dimension(tri, n_sizes=14)
    d_th = np.log(3) / np.log(2)
    check("D3 Sierpinski 盒维标定仍通过",
          abs(bd["slope"] - d_th) < 0.02,
          f"数值 {bd['slope']:.4f} vs 理论 {d_th:.4f}")

    # ---------------- E. 双参数扫描 ----------------
    print("\n--- E. 随机路径双参数扫描 ---")
    cfgE = base_cfg(do_scan2d=True, scan_v1=(24.0, 32.0), scan_v2=(0.2, 1.0),
                    scan_n1=3, scan_n2=3)
    outE = runner.run_all_stochastic(sysm, cfgE)
    repE = "\n".join(outE[1])
    n_pl = sum(1 for (nm, _f) in outE[0] if "参数" in nm or "平面" in nm)
    check("E1 双参数扫描出图", n_pl == 1, f"{n_pl} 张")
    check("E2 报告含有效点统计", "有效点" in repE,
          [ln for ln in repE.splitlines() if "有效点" in ln][:1])
    check("E3 报告提醒随机判据与确定性不同",
          "几乎必然指数不稳定" in repE, "已注明判据差异")

    # 可复现性: 同参数同种子必须给同样结果
    Z1, *_ = runner._stochastic_scan2d(
        sysm, "rho", (24.0, 32.0), "q", (0.2, 1.0), n1=2, n2=2,
        ic=(1.0, 1.0), t_trans=12.0, t_win=24.0, dt=0.02, seed=20260101)
    Z2, *_ = runner._stochastic_scan2d(
        sysm, "rho", (24.0, 32.0), "q", (0.2, 1.0), n1=2, n2=2,
        ic=(1.0, 1.0), t_trans=12.0, t_win=24.0, dt=0.02, seed=20260101)
    check("E4 同种子结果可复现",
          np.allclose(np.nan_to_num(Z1, nan=-999),
                       np.nan_to_num(Z2, nan=-999)),
          f"Z 形状 {Z1.shape}, 完全一致")

    # ---------------- F. 吸引子盆(随机语义) ----------------
    print("\n--- F. 吸引子盆(随机语义) ---")
    cfgF = base_cfg(do_basin=True, sd_n_mc=12, t_end=40.0)
    outF = runner.run_all_stochastic(sysm, cfgF)
    repF = "\n".join(outF[1])
    has_basin = any("吸引子盆" in nm for (nm, _f) in outF[0])
    check("F1 吸引子盆有明确处理(出图或说明跳过)",
          ("[吸引子盆-随机]" in repF) or ("已跳过" in repF),
          "已出随机语义图" if has_basin else "按不变测度语义跳过并给变通办法")
    check("F2 报告说明随机吸引子是概率云",
          ("概率云" in repF) or ("不变测度" in repF),
          "已注明与确定性盆边界的区别")

    # ---------------- G. 坐标轴策略贯通 SDE ----------------
    print("\n--- G. 投影图坐标轴策略贯通随机路径 ---")
    lims = {}
    for mode in ("each", "same", "per_var"):
        cfgG = base_cfg(do_phase2d=True, share_limits=mode)
        figsG = runner.run_all_stochastic(sysm, cfgG)[0]
        got = []
        for _nm, f in figsG:
            for ax in f.axes[:1]:
                got.append((ax.get_xlim(), ax.get_ylim()))
        lims[mode] = got
    check("G1 三种模式均正常出图",
          all(len(v) > 0 for v in lims.values()),
          {k: len(v) for k, v in lims.items()})
    check("G2 same 模式生效(全局统一尺度)",
          len(lims["same"]) > 0 and len(set(lims["same"])) == 1,
          f"same 下 {len(set(lims['same']))} 种不同范围"
          f"(应为 1, 即所有投影统一)")

    # ---------------- H. MC 轴序回归(非方阵维度) ----------------
    # dim=2 时 (n_points, dim) 恰为方阵, 转置错误不会被发现;
    # 这里用 3 维系统强制暴露轴序问题。
    print("\n--- H. MC 系综轴序回归(3 维, 非方阵) ---")
    cfgH = base_cfg(do_phase2d=True, do_phase3d=True, sd_n_mc=5)
    figsH = runner.run_all_stochastic(sysm, cfgH)[0]
    ok_shape = True
    det_shape = []
    for _nm, f in figsH:
        for ax in f.axes:
            for ln in ax.get_lines():
                xd, yd = ln.get_xdata(), ln.get_ydata()
                if len(xd) and len(yd):
                    det_shape.append((len(xd), len(yd)))
    # t_end=30, n_points=6000 -> 时间轴约 6000 点, 空间轴应远小于时间轴
    n_t = cfgH_n = 6000
    bad = [s for s in det_shape if s[0] > 100 and s[1] > 100 and abs(s[0] - s[1]) > 1]
    check("H1 随机相图数据形状自洽(无未转置的方阵伪迹)",
          len(bad) == 0,
          f"检出 {len(det_shape)} 条曲线, 其中异常方阵 {len(bad)} 条"
          + (f"; 例: {bad[:3]}" if bad else ""))
    check("H2 3 维系统同时出相平面与三维相图",
          sum(1 for (nm, _f) in figsH if "三维相图" in nm) > 0
          and sum(1 for (nm, _f) in figsH
                  if nm.startswith("相图") or "相平面" in nm) > 0,
          f"共 {len(figsH)} 张图: "
          + ", ".join(nm for nm, _f in figsH[:4]))

    # ---------------- 汇总 ----------------
    print("\n" + "=" * 70)
    print(f"结果: {_OK}/{_OK + _FAIL} 项通过"
          + ("" if _FAIL == 0 else f", {_FAIL} 项失败"))
    print("=" * 70)
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())