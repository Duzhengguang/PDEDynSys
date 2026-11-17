# -*- coding: utf-8 -*-
"""任务编排: 把"系统 + 配置"变成一组图窗(GUI 与命令行共用)

用法
----
    from dynanasys.parser import ODESystem
    from dynanasys.runner import AnalysisConfig, run_all
    sysm = ODESystem(eqs, params={...})
    figs, report = run_all(sysm, AnalysisConfig(...), outdir="figs")
    # figs: [(图名, Figure), ...]  可直接嵌入界面或存盘
"""
from __future__ import annotations

import os
import re
import csv

import numpy as np

from . import engine, plotting, fengine, fractional, extra

_POINT_LETTERS = "PQRSTUVWXYZ"
_ALL_WORDS = {"", "all", "*", "全部", "所有"}


def _is_cancel(exc):
    """判断异常是否「用户中止」—— 这类异常必须放行, 不能被各分节的
    `except Exception` 吞成「[XXX] 失败」, 否则点「停止」后日志显示失败、
    整体运行还走完「完成」流程, 用户以为没停掉。

    CancelToken.check() 抛的是 RuntimeError("已由用户中止")。
    """
    return isinstance(exc, RuntimeError) and "中止" in str(exc)


def _point_label(idx, ic, dim, italic=True):
    """第 idx 条轨迹的初值符号标签, 形如 P(0.95,0.95,0)

    用圆括号包裹坐标, 并冠以点的符号 P, Q, R ... (超出字母表则 Pn)。
    italic=True 时点的字母用 $...$ 数学斜体(用于图例显示);
    italic=False 时返回纯文本(用于报告等字符串场景)。
    """
    sym = _POINT_LETTERS[idx] if idx < len(_POINT_LETTERS) else f"P{idx + 1}"
    coords = ",".join(f"{v:g}" for v in ic[:dim])
    if italic:
        return f"${sym}$({coords})"
    return f"{sym}({coords})"


def _apply_ic_windows(results, specs):
    """按「特殊设置」页签的逐初值点设置, 对每条轨迹独立切片(「特殊设置」页签)

    specs : [dict, ...], 与 results 一一对应
        use  : 该行是否启用。**未启用 = 完全保持原先默认行为**(不切片)
        t0/t1: 绝对时间窗两端(留空 = None)
        stop : 停止方式
            "无" / "固定时间终点" -> 用 [t0, t1](停止方式为空时的时间区间)
            "按周期数"     -> 用该轨迹**自身**的周期换算, 画 n 个周期
            "收敛即停"     -> 积分到稳定(进入周期轨)为止, 再画 n 个周期收尾
            "相邻穿越间隔" -> 用相邻同向穿越的间隔作周期, 画 n 个周期
            停止方式**优先于**时间区间: 选了具体停止规则时 t1 被忽略
            (t0 仍生效, 用于跳过前段瞬态)。
        n    : 周期数(后三种方式用; 留空 = 只到收敛点为止)
        eps  : 收敛判据的相对容差(「收敛即停」用)
        level: 相邻穿越的电平(「相邻穿越间隔」用; None = 用轨迹均值)
    返回 : (新 results, 说明列表 [(标签, 窗口元组或 None, 估算周期或 None), ...])
    """
    if not specs:
        return results, []
    windows, notes = [], []
    for k, (t, traj, label) in enumerate(results):
        sp = specs[k] if k < len(specs) else None
        if not sp or not sp.get("use"):
            windows.append(None)
            notes.append((label, None, None))
            continue
        t0 = sp.get("t0")
        t1 = sp.get("t1")
        stop = sp.get("stop") or "无"
        n = sp.get("n")
        eps = sp.get("eps")
        level = sp.get("level")
        period = None
        t_conv = None
        if stop == "按周期数":
            period = engine.estimate_period(t, traj, 0)
        elif stop == "相邻穿越间隔":
            period = engine.crossing_period(t, traj[0], level)
        elif stop == "收敛即停":
            t_conv = engine.detect_convergence(
                t, traj[0], tol=(eps if eps else 0.01))
            period = engine.estimate_period(t, traj, 0)
        base = float(t0) if t0 is not None else float(t[0])
        if stop == "收敛即停" and t_conv is not None:
            end = t_conv + (float(n) * period if (n and period) else 0.0)
            win = (t0, end)
        elif stop in ("按周期数", "相邻穿越间隔") and period and n:
            win = (t0, base + float(n) * period)
        else:
            # 固定时间终点; 或周期估不出来 -> 退回时间窗(不瞎猜)
            win = (t0, t1)
        if win[0] is None and win[1] is None:
            win = None
        windows.append(win)
        notes.append((label, win, period))
    return engine.slice_results_each(results, windows), notes




def kaplan_yorke_dimension(le):
    """由 (降序的) Lyapunov 指数谱算 Kaplan-Yorke (Lyapunov) 维数

    D_L = j + (Σ_{i=1}^{j} λ_i) / |λ_{j+1}|,
    其中 j 是使部分和仍非负的最大下标。
    """
    le = sorted(le, reverse=True)
    s = 0.0
    for j, v in enumerate(le):
        if s + v >= 0:
            s += v
        else:
            return j + s / abs(v)
    return float(len(le))


# Lyapunov 谱的"零指数"容差。
# 极限环/不动点的 L1 在有限采样时长下不会精确为 0(实测通常 ±0.005 量级),
# 纯零比较会把周期运动误判成"收敛到不动点"。取 0.02 覆盖采样噪声, 又不至于
# 把真正的弱混沌(L1=+0.05 之类)误标成周期。
LE_ZERO_TOL = 0.02


def classify_lyapunov(le, tol=LE_ZERO_TOL):
    """由 Lyapunov 谱判定吸引子类型, 返回 (类型标签, 中文说明)

    为什么要单独判: 光看 L1 的正负极易误读。**L1≈0 恰恰是周期运动(极限环)的
    标志** —— 沿轨道方向中性, 既不扩张也不收缩; 而"收敛到不动点"要求 L1 明显
    为负。把 L1≈0 读成"稳定/收敛"是常见误解, 本函数把两种情形分开。

    判据(le 需为降序或任意序, 内部会排序):
        L1 > +tol            -> 混沌(明确为正, 哪怕很小)
        |L1| <= tol 且 L2 < 0 -> 周期运动(极限环); L1≈0 => D_L=0 一维闭合环,
                                L1 略负/恰为0 => D_L=1 拟周期环面
        L1 <= -tol 且全为负  -> 收敛到不动点(吸引子)

    关于容差与弱混沌
    ----------------
    tol 之内一律判周期运动, 这是**有意的取舍**: 有限采样下 L1 的分辨率约 ±0.005,
    tol=0.02 已覆盖噪声。要可靠分辨 |L1|<0.02 的弱混沌与极限环, 需把 t_win
    加长一个量级(单点 t_win=300 -> 3000), 成本约 10 倍。
    实践中若怀疑某点恰在分岔临界, 用 t_win=2000 复核; 面板上仍按本函数给标签。
    """
    le = sorted((float(v) for v in le), reverse=True)
    if not le:
        return "未知", "谱为空"
    l1 = le[0]
    l2 = le[1] if len(le) > 1 else 0.0
    neg_all = all(v < 0.0 for v in le)

    if l1 > tol:
        return "混沌", (f"L1={l1:+.4f}>0, 轨道指数发散, 存在混沌吸引子"
                        f" (若 |L1| 很小, 建议加长采样时长复核是否接近临界)")
    if abs(l1) <= tol:
        if l2 < 0:
            d = kaplan_yorke_dimension(le)
            ring = "极限环(D_L=0, 一维闭合轨道)" if d < 0.5 else \
                   f"周期运动(D_L={d:.3f}, 可能为准周期环面)"
            return "周期运动", (f"L1={l1:+.4f}≈0(沿轨道方向中性), L2={l2:+.4f}<0, "
                                f"其余收缩 -> 稳定{ring}; 注意这**不是**收敛到不动点")
        return "临界", f"L1={l1:+.4f}≈0 且 L2 不为负, 谱呈临界形态, 需看相图确认"
    if neg_all:
        return "不动点吸引", f"全部指数为负(L1={l1:+.4f}), 轨道收敛到平衡点"
    return "其他", f"L1={l1:+.4f}, 谱形非典型, 建议看相图确认"


def parse_var_names(raw, var_names):
    """把「变量」框的输入解析为变量名列表(供功率谱等多变量场景使用)

    支持 "x" / "x,y,z" / "x y z" / "x，y"(中文逗号); 变量名大小写不敏感
    (输 "Y" 与 "y" 等价); 无效名字忽略。
    返回空列表表示"未指定", 由调用方退回自动选择(如幅值最大者)。
    """
    if not raw:
        return []
    txt = str(raw).replace("，", ",").replace("、", ",")
    txt = txt.replace("；", ",").replace(";", ",")
    lower = {str(v).lower(): v for v in var_names}
    out = []
    for tok in txt.split(","):
        for nm in tok.split():
            nm = nm.strip()
            real = lower.get(nm.lower(), None)
            if real is not None and real not in out:
                out.append(real)
    return out


def parse_triple_spec(names, spec):
    """把"三维投影"规格解析为下标三元组列表; 空/全部 -> None(交由绘图取全组合)

    支持写法(分组用 ; | 或换行, 组内变量名用 , 或空格分隔):
        "x,y,z"                单个投影
        "x,y,z; x,y,w"         多个投影
        "xyz; xyw"             变量名均为单字符时的紧凑写法
        "" / "all" / "全部"     全部 C(n,3) 组合
    返回 [(i, j, k), ...]; 规格非法时抛 ValueError(由调用方提示用户)。
    """
    if spec is None:
        return None
    s = str(spec).strip()
    if s.lower() in _ALL_WORDS:
        return None
    names = list(names)
    single_char = all(len(n) == 1 for n in names)
    out = []
    for grp in (g for g in re.split(r"[;；|\n]+", s) if g.strip()):
        parts = [p for p in re.split(r"[,，+\s]+", grp.strip()) if p]
        if len(parts) == 1 and single_char and len(parts[0]) == 3:
            parts = list(parts[0])          # 紧凑写法 xyz -> x, y, z
        if len(parts) != 3:
            raise ValueError(
                f"三维投影 '{grp.strip()}' 需要恰好 3 个变量名(当前 {len(parts)} 个)")
        idx = []
        for p in parts:
            if p not in names:
                raise ValueError(
                    f"三维投影 '{grp.strip()}' 中的变量 '{p}' 不存在; "
                    f"可用变量: {', '.join(names)}")
            if names.index(p) in idx:
                raise ValueError(f"三维投影 '{grp.strip()}' 中变量重复")
            idx.append(names.index(p))
        tri = tuple(idx)
        if tri not in out:
            out.append(tri)
    return out or None


def triple_label(names, tri):
    """把下标三元组格式化为 xyz 形式的标签"""
    return "".join(str(names[i]) for i in tri)


def export_lyapunov_csv(pvals, le, param_name, path, D=None):
    """导出 Lyapunov 指数谱与 Kaplan-Yorke 维数到 CSV(便于论文直接引用)

    列: <参数名>, L1, L2, ..., Ln, sum_L [, D_L]
    - LE 用科学计数法 (+.6e) 保留精度; 参数值用 %.6g;
    - 若提供 D (Kaplan-Yorke 维数, 长度与行数相同) 则追加 D_L 列;
      单个数或 None 亦可: None 时自动按行计算 D_L;
    - 以 utf-8-sig 写入, Excel 打开中文/特殊字符不乱码。
    返回写入的文件路径。
    """
    le = np.atleast_2d(np.asarray(le, dtype=float))
    n = le.shape[1]
    pvals = np.atleast_1d(np.asarray(pvals if pvals is not None
                                     else [0.0] * le.shape[0], dtype=float))
    if len(pvals) != le.shape[0]:
        raise ValueError("参数值个数与 Lyapunov 谱行数不一致")
    if D is None:
        D = [kaplan_yorke_dimension(row) for row in le]
    elif np.isscalar(D):
        D = [D] * le.shape[0]
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        header = [param_name or "param", *(f"L{k+1}" for k in range(n)), "sum_L", "D_L"]
        writer.writerow(header)
        for i in range(le.shape[0]):
            writer.writerow([f"{pvals[i]:.6g}",
                             *(f"{le[i, k]:+.6e}" for k in range(n)),
                             f"{le[i].sum():+.6e}",
                             f"{D[i]:.6f}"])
    return path


def format_equilibria(eqs):
    """把 engine.equilibria 的结果格式化为多行文本 (GUI 与报告共用)"""
    if not eqs:
        return "[平衡点] 未找到实平衡点"
    lines = [f"[平衡点] 共 {len(eqs)} 个:"]
    for e in eqs:
        lines.append("    (" + ", ".join(f"{v:g}" for v in e["point"]) +
                     f")  类型: {e['type']}  特征值: " +
                     ", ".join(f"{z:.3f}" for z in np.atleast_1d(e["eigs"])))
        if e.get("free"):
            lines.append("        [非孤立] 沿 " + ", ".join(e["free"]) +
                         " 方向连续 —— 该方向上的点都是平衡点")
    return "\n".join(lines)


def export_trajectory_csv(trajectories, var_names, path):
    """导出轨迹 CSV: 首列 t, 之后按初值分组列出各变量

    列名形如 t, x_P, y_P, z_P, x_Q, ... (P/Q 取自初值标签字母)。
    以 utf-8-sig 写入, Excel 打开不乱码。返回路径。
    """
    if not trajectories:
        raise ValueError("没有可导出的轨迹(请先运行积分)")
    t = np.asarray(trajectories[0][0], dtype=float)
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        header = ["t"]
        for (_t, _traj, label) in trajectories:
            tag = "".join(ch for ch in str(label) if ch.isalpha()) or "P"
            for v in var_names:
                header.append(f"{v}_{tag}")
        writer.writerow(header)
        for i in range(t.size):
            row = [f"{t[i]:.10g}"]
            for (_t, traj, _lab) in trajectories:
                row.extend(f"{traj[k, i]:.10g}"
                           for k in range(traj.shape[0]))
            writer.writerow(row)
    return path


def export_poincare_csv(pts, var_names, path):
    """导出庞加莱截面交点 CSV: 每行一个交点的全部坐标

    pts : (n_cross, dim) 交点坐标; var_names : 变量名列表。
    返回路径。
    """
    pts = np.asarray(pts, dtype=float)
    if pts.size == 0:
        raise ValueError("没有可导出的庞加莱交点(请先运行庞加莱截面)")
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.writer(fh)
        writer.writerow(list(var_names))
        for row in pts:
            writer.writerow([f"{v:.10g}" for v in row])
    return path


def _axis_label(mode):
    """坐标轴范围策略的中文说明(写进报告, 便于确认出图是否符合预期)"""
    return {"same": "所有投影共享同一尺度, 可直接对比",
            "per_var": "按变量各自定标(同名变量范围一致)",
            None: "各自自适应"}.get(mode, str(mode))


def _as_style(style):
    """把用户给的样式统一成 PlotStyle 对象

    None -> 内置默认样式(不改动任何绘图规范, 保证与移植前一致)
    dict -> PlotStyle(**dict)
    PlotStyle -> 原样
    """
    from .plotting import PlotStyle
    if style is None:
        return PlotStyle()
    if isinstance(style, PlotStyle):
        return style
    if isinstance(style, dict):
        return PlotStyle(**{k: v for k, v in style.items()
                            if k in dict(PlotStyle.FIELDS)
                            or k in ("axis_styles", "series_styles")})
    raise TypeError("style 应为 PlotStyle / dict / None")


class AnalysisConfig:
    """一次运行的全部设置"""

    def __init__(self,
                 ic_list=None,
                 t_end=300.0,
                 n_points=14000,
                 do_time=True, do_phase2d=True, do_phase3d=True,
                 phase3d_triples=None,
                 share_limits=None,
                 # --- 轨迹切片: 只画时间区间 [t0, t1](仅影响时序/相图/三维相图) ---
                 plot_t0=None, plot_t1=None,
                 # --- 逐初值点显示设置(「特殊设置」页签):
                 #     每条轨迹一组 (显示起点, 显示终点, 周期数)。
                 #     终点留空而周期数有值时, 用该轨迹自身的周期把周期数
                 #     换算成时间窗; 三项都留空 = 该条沿用全局时间窗。 ---
                 plot_specs=None,
                 # --- 时序图纵轴上下留白(比例系数 k, 留白=k*(变量振幅); 0=现行) ---
                 ts_ypad=0.0,
                 do_poincare=False, do_bifurcation=False, do_lyapunov=False,
                 # --- 庞加莱截面 ---
                 pc_t_trans=100.0, pc_t_win=300.0, pc_dt=0.005,
                 pc_plane_var=None, pc_plane_val=0.0,
                 pc_direction="up", pc_record_var=None,
                 pc_as_map=True,
                 # 多初值庞加莱: True 且初值列表有 2 组以上时, 每组各算一遍
                 # 截面并叠加成一张图(配色/图例与分岔图同一套)。
                 # False = 只取第一组初值(与旧版逐点一致)。
                 pc_multi_ic=False,
                 # --- 分岔 ---
                 bf_param="", bf_start=0.0, bf_end=6.0, bf_steps=200,
                 bf_method="poincare", bf_mode="fixed",
                 bf_t_trans=100.0, bf_t_win=200.0, bf_dt=0.01,
                 bf_max_steps=12000,
                 bf_view=None, bf_xlim=None, bf_ylim=None,
                 # v1.15.0 分岔点标注: 引擎② 精确定位结果(bifmark.collect_marks)
                 bf_marks=None,
                 # 方案 A: 以平衡点为庞加莱截面(修复收敛段空白)。
                 # False=原 z=0 单截面(默认); True=截面卡在平衡点坐标上。
                 bf_eq_section=False,
                # --- Lyapunov ---
                le_param="", le_start=0.0, le_end=6.0, le_steps=120,
                le_t_trans=80.0, le_t_win=300.0, le_dt=0.005,
                # v4.41.0 分数阶 LE 口径: True=「瞬态不推变分」(Φ 在 t_trans
                # 以 I 局部重起步); False=现口径(Φ 从 t=0 起步, 瞬态不计分)。
                le_phi_delayed=False,
                # --- v1.1 扩展分析 ---
                # 功率谱
                do_power=False, pw_var=None,
                pw_color=None, pw_ls=None, pw_lw=None,
                 pw_xlim=None, pw_ylim=None,
                # 吸引子盆
                do_basin=False, basin_plane=None, basin_nx=150, basin_ny=150,
                basin_xr=None, basin_yr=None, basin_t_trans=15.0,
                basin_t_end=45.0, basin_dt=0.01, basin_ic=None,
                basin_legend_actual=False,
                basin_labels=None,
                basin_eq_styles=None,
                basin_classify=False, basin_window=0, basin_wstride=4,
                # 双参数扫描
                do_scan2d=False, scan_p1=None, scan_p2=None,
                scan_v1=(0.0, 6.0), scan_v2=(0.0, 6.0), scan_metric="le1",
                scan_n1=40, scan_n2=40, scan_t_trans=40.0, scan_t_win=80.0,
                scan_dt=0.01, scan_ic=None, scan_record_var=None,
                scan_plane_var=None, scan_plane_val=0.0, scan_direction="up",
                # 分形维(盒计数)
                do_boxdim=False, boxdim_vars=None, boxdim_n_sizes=14,
                boxdim_sat_frac=0.35,
                # 分数阶 PECE 预测器口径(仅主轨迹; 'trapezoid' 默认 / 'rectangle' 论文)
                predictor="trapezoid",
                # --- 随机系统(SDE, 3.0 新增) ---
                 sd_method="em", sd_n_mc=20, sd_seed=20260101, sd_dt=0.005,
                 # --- 其它 ---
                 # --- 绘图样式(v1.2; None=用内置默认设置) ---
                 style=None,
                 outdir="figs", save=True, dpi=300, fig_size=None):
        self.ic_list = ic_list or [[0.95, 0.95, 0.0]]
        self.t_end = float(t_end)
        self.n_points = int(n_points)
        self.plot_t0 = None if plot_t0 is None else float(plot_t0)
        self.plot_t1 = None if plot_t1 is None else float(plot_t1)
        self.plot_specs = list(plot_specs) if plot_specs else None
        self.ts_ypad = float(ts_ypad)
        self.do_time = do_time
        self.do_phase2d = do_phase2d
        self.do_phase3d = do_phase3d
        # 三维相图投影: None=全部三三组合; 或 [(i,j,k), ...] / 字符串规格
        self.phase3d_triples = phase3d_triples
        # 'same' | 'per_var' | None(各自自适应, 默认 —— 每图按自身数据充满)
        self.share_limits = share_limits
        self.do_poincare = do_poincare
        self.do_bifurcation = do_bifurcation
        self.do_lyapunov = do_lyapunov

        self.pc_t_trans = float(pc_t_trans)
        self.pc_t_win = float(pc_t_win)
        self.pc_dt = float(pc_dt)
        self.pc_plane_var = pc_plane_var
        self.pc_plane_val = float(pc_plane_val)
        self.pc_direction = pc_direction
        self.pc_record_var = pc_record_var
        self.pc_as_map = pc_as_map
        self.pc_multi_ic = bool(pc_multi_ic)

        self.bf_param = bf_param
        self.bf_start = float(bf_start)
        self.bf_end = float(bf_end)
        self.bf_steps = int(bf_steps)
        self.bf_method = bf_method
        self.bf_mode = bf_mode
        self.bf_t_trans = float(bf_t_trans)
        self.bf_t_win = float(bf_t_win)
        self.bf_dt = float(bf_dt)
        # 单条轨道步数上限(超过则自动放大步长, 见 fengine.alpha_bifurcation):
        # 默认 12000 = 历史行为; 想真用小的 dt 时把它调大(如 50000)
        self.bf_max_steps = max(1, int(bf_max_steps))
        self.bf_view = bf_view
        # 显示范围(只裁坐标轴, 不影响扫描与采样)
        self.bf_xlim = bf_xlim
        self.bf_ylim = bf_ylim
        # 分岔点标注(默认 None = 不标注, 行为与旧版完全一致)
        self.bf_marks = bf_marks
        self.bf_eq_section = bf_eq_section

        self.le_param = le_param
        self.le_start = float(le_start)
        self.le_end = float(le_end)
        self.le_steps = int(le_steps)
        self.le_t_trans = float(le_t_trans)
        self.le_t_win = float(le_t_win)
        self.le_dt = float(le_dt)
        self.le_phi_delayed = bool(le_phi_delayed)

        # --- v1.1 扩展分析 ---
        self.do_power = bool(do_power)
        self.pw_var = pw_var
        self.pw_color = pw_color
        self.pw_xlim = pw_xlim
        self.pw_ylim = pw_ylim
        self.pw_ls = pw_ls
        self.pw_lw = pw_lw
        self.do_basin = bool(do_basin)
        self.basin_plane = basin_plane
        self.basin_nx = int(basin_nx)
        self.basin_ny = int(basin_ny)
        self.basin_xr = basin_xr
        self.basin_yr = basin_yr
        self.basin_t_trans = float(basin_t_trans)
        self.basin_t_end = float(basin_t_end)
        self.basin_dt = float(basin_dt)
        self.basin_legend_actual = basin_legend_actual
        self.basin_labels = basin_labels
        self.basin_eq_styles = basin_eq_styles
        self.basin_classify = bool(basin_classify)
        self.basin_window = int(basin_window)
        self.basin_wstride = max(1, int(basin_wstride))
        self.basin_ic = basin_ic
        self.do_scan2d = bool(do_scan2d)
        self.scan_p1 = scan_p1
        self.scan_p2 = scan_p2
        self.scan_v1 = scan_v1
        self.scan_v2 = scan_v2
        self.scan_metric = scan_metric
        self.scan_n1 = int(scan_n1)
        self.scan_n2 = int(scan_n2)
        self.scan_t_trans = float(scan_t_trans)
        self.scan_t_win = float(scan_t_win)
        self.scan_dt = float(scan_dt)
        self.scan_ic = scan_ic
        self.scan_record_var = scan_record_var
        self.scan_plane_var = scan_plane_var
        self.scan_plane_val = float(scan_plane_val)
        self.scan_direction = scan_direction
        self.do_boxdim = bool(do_boxdim)
        self.boxdim_vars = boxdim_vars
        self.boxdim_n_sizes = int(boxdim_n_sizes)
        self.boxdim_sat_frac = float(boxdim_sat_frac)
        self.predictor = str(predictor)

        self.sd_method = str(sd_method)
        self.sd_n_mc = int(sd_n_mc)
        self.sd_seed = int(sd_seed)
        self.sd_dt = float(sd_dt)

        self.outdir = outdir
        self.save = save
        self.dpi = dpi
        self.fig_size = tuple(fig_size) if fig_size else None
        # 绘图样式: 统一在 __init__ 就地转成 PlotStyle
        self.style = _as_style(style)


def run_all(system, cfg: AnalysisConfig, token=None, log=print,
            return_data=False):
    """执行全部勾选的分析, 返回 (figs, report[, data])

    figs   : [(图名, Figure), ...]
    report : 自检报告(字符串列表)
    data   : 仅当 return_data=True 时返回, dict 含原始结果,
             {"trajectories": [...], "poincare": (vals, info),
              "lyapunov": (pvals, le, param_name)} —— 供 CSV 导出。
    绘图样式(v1.2): 取 cfg.style, 整次运行在其上下文中出图,
    结束后自动还原为内置默认, 不污染后续调用。
    """
    with plotting.style_context(getattr(cfg, "style", None)):
        st = plotting.active_style()
        out = _run_all_impl(system, cfg, token, log, return_data)
        if not st.is_default and out[1]:
            out[1].insert(0, "[绘图设置] " + st.describe())
        return out


def _run_all_impl(system, cfg: AnalysisConfig, token=None, log=print,
                  return_data=False):
    """run_all 的实际主体(绘图样式上下文已由调用方建立)"""
    figs = []
    report = []
    data = {"trajectories": None, "poincare": None, "lyapunov": None}
    var_names = system.variables
    logfn = log or (lambda *a, **k: None)

    def rep(frac, msg):
        if token:
            token.report(frac, msg)

    # 散点图(庞加莱截面/映射、分岔图)的点型/颜色/大小: 取自绘图样式。
    # 留空的项不传, 回落各绘图函数的内置默认, 保证未设置时出图与旧版一致。
    st = plotting.active_style()

    def scatter_kw(prefix):
        kw = {}
        mk = getattr(st, prefix + "_marker", "")
        if mk:
            kw["marker"] = mk
        col = getattr(st, prefix + "_color", "")
        if col:
            kw["color"] = col
        sz = getattr(st, prefix + "_size", None)
        if sz:
            kw["ms"] = float(sz)
        if prefix == "bf":
            # v3.6.3: 分岔图初值点2 的点型/颜色/大小(留空不传 -> 沿用初值点1)
            mk2 = getattr(st, "bf_marker2", "")
            if mk2:
                kw["marker2"] = mk2
            col2 = getattr(st, "bf_color2", "")
            if col2:
                kw["color2"] = col2
            sz2 = getattr(st, "bf_size2", None)
            if sz2:
                kw["ms2"] = float(sz2)
        if prefix == "pc":
            # 庞加莱·初值点2 的点型/颜色/大小(留空不传 -> 沿用初值点1)
            mk2 = getattr(st, "pc_marker2", "")
            if mk2:
                kw["marker2"] = mk2
            col2 = getattr(st, "pc_color2", "")
            if col2:
                kw["color2"] = col2
            sz2 = getattr(st, "pc_size2", None)
            if sz2:
                kw["ms2"] = float(sz2)
        return kw

    # ---------------- 0. 系统自检 ----------------
    report.append("[系统] " + system.describe().replace("\n", " | "))
    logfn("系统: " + " ; ".join(
        f"d{v}/dt = {e}" for v, e in zip(var_names, system.exprs)))
    is_frac = bool(getattr(system, "is_fractional", False))
    if is_frac:
        # α<1: 积分器换成 Caputo PECE, 其余(右端/Jacobian/特征根)不变
        report.append(
            "[分数阶] 阶数 α = " + (f"{system.alpha:g}" if system.commensurate
                                  else ", ".join(f"{o:g}" for o in system.orders))
            + "; 积分器 Caputo PECE(预测-校正, 二阶); 平衡点/雅可比/特征根"
              " 与阶数无关, 稳定性改用 Matignon 判据 |arg λ| > απ/2")
        for w in fractional.alpha_warnings(system.alpha):
            report.append("    ! " + w)

    # ---------------- 1. 平衡点 ----------------
    try:
        if is_frac:
            eqs = fengine.fractional_equilibria(system)
        else:
            eqs = engine.equilibria(system)
    except Exception as exc:
        if _is_cancel(exc):
            raise
        eqs = []
        report.append(f"[平衡点] 求解失败: {exc}")
    if eqs and is_frac:
        report.append(fengine.format_fractional_equilibria(eqs))
    elif eqs:
        report.append(format_equilibria(eqs))

    # ---------------- 2. 轨迹积分 ----------------
    results = None
    need_traj = (cfg.do_time or cfg.do_phase2d or cfg.do_phase3d
                 or cfg.do_power or cfg.do_boxdim)
    if need_traj:
        results = []
        for i, ic in enumerate(cfg.ic_list):
            rep(0.05 * (i + 1) / len(cfg.ic_list), f"积分初值 {i+1}")
            t, traj = engine.simulate(system, ic, cfg.t_end, cfg.n_points,
                                      token=token, predictor=cfg.predictor)
            label = _point_label(i, ic, system.dim, italic=True)
            results.append((t, traj, label))
            ok = bool(np.all(np.isfinite(traj)))
            report.append(
                f"[轨迹 {i+1}] 初值 {_point_label(i, ic, system.dim, italic=False)}: 有限={ok}  " +
                "  ".join(f"{v}∈[{traj[k].min():.3f}, {traj[k].max():.3f}]"
                          for k, v in enumerate(var_names)))
            if is_frac and fengine.LAST_INFO:
                li = fengine.LAST_INFO
                report.append(f"    PECE: 步长 h={li['dt']:g}, 步数 {li['n_steps']}"
                              + ("  (已达步数上限, 步长被自动放大)"
                                 if li.get("clamped") else ""))
            if not ok:
                report.append("    !! 轨迹发散, 建议缩短积分时长或调整参数/初值")

    # ---------------- 3. 时序图 / 相图 ----------------
    if results:
        dim = system.dim
        # ---- 轨迹切片: 仅裁剪"画什么", 不改变积分本身 ----
        if cfg.plot_t0 is not None or cfg.plot_t1 is not None:
            n_all = results[0][1].shape[1]
            d_lo = float(results[0][0][0]); d_hi = float(results[0][0][-1])
            results = engine.slice_results(results, cfg.plot_t0, cfg.plot_t1)
            got = results[0][1].shape[1]
            t0 = float(results[0][0][0]); t1 = float(results[0][0][-1])
            # 时序图 x 轴用**用户所选**的时间值(夹到积分区间内), 不用采样点边界:
            # 采样点常落在 100.015 / 199.985 这类位置, 拿它们当轴范围会让 100 与
            # 200 两个刻度都落在线外, 图上只剩 120/140/160/180。
            lo = d_lo if cfg.plot_t0 is None else float(cfg.plot_t0)
            hi = d_hi if cfg.plot_t1 is None else float(cfg.plot_t1)
            if lo > hi:
                lo, hi = hi, lo
            lo = min(max(lo, d_lo), d_hi)
            hi = min(max(hi, d_lo), d_hi)
            report.append(
                f"[轨迹切片] 只画 t ∈ [{t0:g}, {t1:g}]: "
                f"实际 {got}/{n_all} 点(积分仍从初值跑满全程, 瞬态照常演化); "
                f"时序图 x 轴同步收缩到 [{lo:g}, {hi:g}]")
        else:
            t0 = float(results[0][0][0]); t1 = float(results[0][0][-1])
            lo = hi = None
        # ---- 逐初值点独立窗口(「特殊设置」页签) ----
        # 每条轨迹各画各的: 稳态段不再被同一条周期轨反复描画几十遍,
        # 虚线/点划的空白被填实(线型失效)的问题由此消除。
        ic_specs = getattr(cfg, "plot_specs", None)
        if ic_specs:
            results, ic_notes = _apply_ic_windows(results, ic_specs)
            for lab, win, per in ic_notes:
                # 标签形如 "$P$(0,1)"(斜体 LaTeX), 报告里去掉 $ 更好读
                lab = str(lab).replace("$", "")
                if win is None:
                    report.append(f"    [逐初值显示] {lab}: 未设独立窗口(沿用全局)")
                else:
                    a_txt = f"{win[0]:g}" if win[0] is not None else "起始"
                    b_txt = f"{win[1]:g}" if win[1] is not None else "末尾"
                    extra_note = f"; 估算周期≈{per:g}" if per else ""
                    report.append(f"    [逐初值显示] {lab}: 只画 "
                                  f"{a_txt} ~ {b_txt}{extra_note}")
            # x 轴范围改取各条轨迹窗口的并集
            los, his = [], []
            for (tt, _tr, _lb) in results:
                if len(tt):
                    los.append(float(tt[0])); his.append(float(tt[-1]))
            if los:
                lo, hi = min(los), max(his)
        # 区间退化成一点时 lo>=hi(零宽度轴会让坐标变换奇异), 退回旧口径 0..t1
        t_plot_start = lo if (lo is not None and hi > lo) else None
        t_plot_end = hi if t_plot_start is not None else t1
        # 初值点图例字母(「图形设置」页逐初值点): 非空则覆盖默认初值坐标标签;
        # 空串或 cfg.style 缺省时原样, 与历史版本完全一致(默认出图不变)。
        if cfg.style is not None:
            _ss = cfg.style.series_styles
            results = [(t, traj,
                        (_ss[i].legend_label
                         if (i < len(_ss) and _ss[i].legend_label)
                         else lbl))
                       for i, (t, traj, lbl) in enumerate(results)]
        data["trajectories"] = results       # 供"导出数据"使用(已切片)
        if cfg.do_time:
            figs += plotting.plot_time_series(results, var_names,
                                              t_end=t_plot_end,
                                              t_start=t_plot_start,
                                              y_pad=cfg.ts_ypad)
        if cfg.do_phase2d:
            pairs = plotting.all_pairs(dim)
            figs += plotting.plot_phase_2d(results, var_names, pairs=pairs,
                                           share_limits=cfg.share_limits)
            report.append(f"[相平面图] {dim} 维系统, 生成 {len(pairs)} 个投影: " +
                          ", ".join(f"{var_names[i]}-{var_names[j]}"
                                    for i, j in pairs) +
                          f" (坐标轴: {_axis_label(cfg.share_limits)})")
        if cfg.do_phase3d and dim >= 3:
            spec = cfg.phase3d_triples
            if isinstance(spec, str):
                spec = parse_triple_spec(var_names, spec)
            triples = list(spec) if spec else plotting.all_triples(dim)
            # 越界防护: 投影下标必须落在当前维度内
            triples = [t for t in triples
                       if len(t) == 3 and max(t) < dim and min(t) >= 0]
            if triples:
                figs += plotting.plot_phase_3d(results, var_names,
                                               triples=triples,
                                               share_limits=cfg.share_limits)
                report.append(
                    f"[三维相图] {dim} 维系统, 生成 {len(triples)} 个投影: " +
                    ", ".join(f"({triple_label(var_names, t)})" for t in triples))
            else:
                report.append("[三维相图] 投影列表为空, 已跳过")
        rep(0.15, "相图完成")
    if data["trajectories"] is None:
        data["trajectories"] = results

    # ---------------- 4. 庞加莱截面 ----------------
    if cfg.do_poincare:
        try:
            multi_ic = bool(getattr(cfg, "pc_multi_ic", False))
            groups = []
            first = None            # 第一次尝试的组 (vals, info, ic)
            if multi_ic and len(cfg.ic_list) > 1:
                for gi, gic in enumerate(cfg.ic_list):
                    gv, ginfo = engine.poincare_section(
                        system, gic, t_trans=cfg.pc_t_trans,
                        t_win=cfg.pc_t_win, dt=cfg.pc_dt,
                        plane_var=cfg.pc_plane_var,
                        plane_val=cfg.pc_plane_val,
                        direction=cfg.pc_direction,
                        record_var=cfg.pc_record_var,
                        predictor=cfg.predictor)
                    if first is None:
                        first = (gv, ginfo, gic)
                    if gv.size >= 2:
                        groups.append((gv, ginfo, gic))
                    else:
                        report.append(
                            f"[庞加莱截面] 初值组{gi + 1} 交点不足"
                            f"({ginfo.get('n_cross', 0)} 个), 已跳过该组")
            else:
                gv, ginfo = engine.poincare_section(
                    system, cfg.ic_list[0], t_trans=cfg.pc_t_trans,
                    t_win=cfg.pc_t_win, dt=cfg.pc_dt,
                    plane_var=cfg.pc_plane_var, plane_val=cfg.pc_plane_val,
                    direction=cfg.pc_direction, record_var=cfg.pc_record_var,
                    predictor=cfg.predictor)
                first = (gv, ginfo, cfg.ic_list[0])
                if gv.size >= 2:
                    groups.append(first)

            vals, info = first[0], first[1]
            data["poincare"] = (vals, info)
            report.append(f"[庞加莱截面] {info['plane']}, 记录 {info['record']}: "
                          f"交点 {info['n_cross']} 个, "
                          f"范围 [{info['range'][0]:.3f}, {info['range'][1]:.3f}]")
            if len(groups) > 1:
                report.append(
                    f"    [多初值] 共 {len(groups)} 组初值各算一遍截面并叠加成"
                    f"一张图; 点集重合=同一吸引子, 明显分裂=存在多个吸引子")
                for gi, (_gv, _gi, gic) in enumerate(groups, 1):
                    report.append(f"      组{gi}: "
                                  f"({', '.join(f'{v:g}' for v in gic)})")
            if groups:
                # 组标签写进图例, 便于对照(与分岔图同一套标签)
                glabels = ([_point_label(i, g[2], system.dim)
                            for i, g in enumerate(groups)]
                           if len(groups) > 1 else None)
                others = [k for k in range(system.dim)
                          if k != (system.dim - 1)]
                if cfg.pc_as_map:
                    gvals = ([g[0] for g in groups] if len(groups) > 1
                             else vals)
                    figs += plotting.plot_poincare(
                        gvals, var_names, info["plane"],
                        group_labels=glabels, **scatter_kw("pc"))
                else:
                    # x-y 平面散点: 取交点全分量中除截面变量外的两个坐标
                    if len(groups) > 1:
                        gpts = []
                        for (_gv, ginfo, _gic) in groups:
                            p2 = ginfo.get("pts")
                            gpts.append((p2[:, others[0]], p2[:, others[1]]))
                    else:
                        pts = info.get("pts")
                        gpts = (pts[:, others[0]], pts[:, others[1]])
                    figs += plotting.plot_poincare_scatter(
                        gpts, [var_names[others[0]], var_names[others[1]]],
                        info["plane"], group_labels=glabels, **scatter_kw("pc"))
            else:
                tr = info.get("traj")
                if tr is not None:
                    rng = ", ".join(
                        f"{v}∈[{tr[k].min():.2f}, {tr[k].max():.2f}]"
                        for k, v in enumerate(var_names))
                    report.append(f"    !! 截面交点不足({info['n_cross']} 个)。"
                                  f"各变量值域: {rng}")
                    # 自动诊断: 哪些变量的值域真正跨越截面值 → 适合做截面
                    cands = [var_names[k] for k in range(system.dim)
                             if tr[k].min() < cfg.pc_plane_val
                             < tr[k].max()]
                    if cands:
                        report.append(
                            f"    提示: 变量 {', '.join(cands)} 的值域跨越 "
                            f"{cfg.pc_plane_val:g}, 建议把截面变量改为其中之一")
                    else:
                        report.append(
                            "    提示: 没有变量的值域跨越该截面值, "
                            "请降低截面值或更换变量")
                report.append("    请改换截面变量/截面值, 或延长采样时间")
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[庞加莱截面] 失败: {exc}")
        rep(0.35, "庞加莱截面完成")

    # ---------------- 5. 分岔图 ----------------
    if cfg.do_bifurcation:
        if fengine.is_alpha_name(cfg.bf_param):
            # 把阶数 α 本身作为分岔参数(不需要系统里有可调参数)
            try:
                # α 分岔: 走分数阶专用扫描(fengine.alpha_bifurcation,
                # 多α值同步 Caputo PECE); α=1 端点由 PECE 自然退化。
                # 起点 clamp 到 0.05, 避开 α→0 的 Caputo 奇异位。
                a_start = max(float(cfg.bf_start), 0.05)
                a_end = float(cfg.bf_end)
                xs, ys, info = fengine.alpha_bifurcation(
                    system, a_start, a_end, cfg.bf_steps,
                    ic=cfg.ic_list[0], t_trans=cfg.bf_t_trans,
                    t_win=cfg.bf_t_win, dt=cfg.bf_dt,
                    plane_var=cfg.pc_plane_var, plane_val=cfg.pc_plane_val,
                    direction=cfg.pc_direction, record_var=cfg.pc_record_var,
                    token=token,
                    ic_multi=(list(cfg.ic_list)
                              if len(cfg.ic_list) > 1 else None),
                    mem_len=0,   # 分岔默认全历史, 禁用短记忆(见 fengine)
                    max_steps=cfg.bf_max_steps)
                report.append(
                    f"[α 分岔图] 扫描 α ∈ [{a_start:g}, {a_end:g}]"
                    f" × {info['n_steps']} 步, 采样 {info['n_points']} 点"
                    f" (截面 {info['plane']}, 记录 {info['record']}, "
                    f"h={info['dt']:g})")
                if info.get("y_range"):
                    report.append(f"    {info['record']} 范围 "
                                  f"[{info['y_range'][0]:.3f}, {info['y_range'][1]:.3f}]")
                has_data = (any(np.asarray(v).size for v in xs)
                            if isinstance(xs, (list, tuple)) else bool(xs.size))
                if has_data:
                    n_grp = int(info.get("n_groups", 1) or 1)
                    glabels = ([_point_label(i, g, system.dim)
                                for i, g in enumerate(info["ic_groups"])]
                               if n_grp > 1 else None)
                    figs += plotting.plot_bifurcation(
                        xs, ys, r"\alpha", info["record"], view=cfg.bf_view,
                        xlim=cfg.bf_xlim, ylim=cfg.bf_ylim,
                        group_labels=glabels, **scatter_kw("bf"))
                    if n_grp > 1:
                        report.append(
                            f"    [多初值] 共 {n_grp} 组初值各扫一遍全区间, "
                            f"曲线重合=同一吸引子, 明显分裂=存在多个吸引子")
                        if info.get("ic_groups"):
                            for gi, g in enumerate(info["ic_groups"], 1):
                                report.append(f"      组{gi}: "
                                              f"({', '.join(f'{v:g}' for v in g)})")
                    if cfg.bf_xlim or cfg.bf_ylim:
                        _rng = []
                        if cfg.bf_xlim:
                            _rng.append(f"参数轴 "
                                        f"[{cfg.bf_xlim[0]:g}, {cfg.bf_xlim[1]:g}]")
                        if cfg.bf_ylim:
                            _rng.append(f"{info['record']}轴 "
                                        f"[{cfg.bf_ylim[0]:g}, {cfg.bf_ylim[1]:g}]")
                        report.append("    显示范围(仅裁坐标轴, "
                                      f"扫描与采样仍跑满全区间): {'; '.join(_rng)}")
                    if info.get("mem_len"):
                        report.append(f"    警告: 已显式启用短记忆(最近 "
                                      f"{info['mem_len']} 步), α<1 时分岔定性"
                                      f"结果可能失真, 仅供性能对照")
            except Exception as exc:
                if _is_cancel(exc):
                    raise
                report.append(f"[α 分岔图] 失败: {exc}")
            rep(0.75, "α 分岔图完成")
        elif not system.param_names:
            report.append("[分岔图] 系统没有可调参数, 已跳过"
                          " (可在方程中引入参数, 例如把系数写成 k;"
                          " 分数阶系统可把扫描参数填 α)")
        else:
            try:
                xs, ys, info = engine.bifurcation(
                    system, cfg.bf_param or system.param_names[0],
                    cfg.bf_start, cfg.bf_end, cfg.bf_steps,
                    ic=cfg.ic_list[0], t_trans=cfg.bf_t_trans,
                    t_win=cfg.bf_t_win, dt=cfg.bf_dt,
                    plane_var=cfg.pc_plane_var, plane_val=cfg.pc_plane_val,
                    direction=cfg.pc_direction, record_var=cfg.pc_record_var,
                    method=cfg.bf_method, mode=cfg.bf_mode, token=token,
                    use_eq_section=cfg.bf_eq_section,
                    ic_multi=(list(cfg.ic_list)
                              if len(cfg.ic_list) > 1 else None),
                    max_steps=cfg.bf_max_steps)
                report.append(f"[分岔图] 扫描 {info['scan_param']} ∈ "
                              f"[{cfg.bf_start:g}, {cfg.bf_end:g}] × {info['n_steps']} 步, "
                              f"模式 {info['mode']}/{info['method']}: "
                              f"采集 {info['n_points']} 点")
                if info.get("method_fallback"):
                    report.append(
                        "    !! 所选截面无穿越点, 已自动改用局部极大值法"
                        " (如需截面法请更换截面变量/方向)")
                if info.get("y_range"):
                    report.append(f"    {info['record']} 范围 "
                                  f"[{info['y_range'][0]:.3f}, {info['y_range'][1]:.3f}]")
                n_grp = int(info.get("n_groups", 1) or 1)
                if n_grp > 1:
                    report.append(
                        f"    [多初值] 共 {n_grp} 组初值各扫一遍全区间, "
                        f"曲线重合=同一吸引子, 明显分裂=存在多个吸引子")
                    if n_grp > 4:
                        report.append(
                            "    提示: 组数较多时叠加图较密, 建议减少初值组数或"
                            "分次单独绘制")
                    if info.get("ic_groups"):
                        for gi, g in enumerate(info["ic_groups"], 1):
                            report.append(f"      组{gi}: "
                                          f"({', '.join(f'{v:g}' for v in g)})")
                # 图例标签与时序图同样: 初值点址 P(0.95,0.95,0)
                ic_groups = info.get("ic_groups") or []
                glabels = ([_point_label(i, g, system.dim)
                            for i, g in enumerate(ic_groups)]
                           if n_grp > 1 else None)
                has_data = (any(np.asarray(v).size for v in xs)
                            if n_grp > 1 else bool(xs.size))
                if has_data:
                    figs += plotting.plot_bifurcation(

                        xs, ys, info["scan_param"], info["record"],

                        view=cfg.bf_view, group_labels=glabels,

                        xlim=cfg.bf_xlim, ylim=cfg.bf_ylim,
                        marks=getattr(cfg, "bf_marks", None),

                        **scatter_kw("bf"))

                    # 显示范围只裁坐标轴: 报告里说清楚, 免得误以为没扫全区间

                    if cfg.bf_xlim or cfg.bf_ylim:

                        _rng = []

                        if cfg.bf_xlim:

                            _rng.append(f"参数轴 "

                                        f"[{cfg.bf_xlim[0]:g}, {cfg.bf_xlim[1]:g}]")

                        if cfg.bf_ylim:

                            _rng.append(f"{info['record']}轴 "

                                        f"[{cfg.bf_ylim[0]:g}, {cfg.bf_ylim[1]:g}]")

                        report.append("    显示范围(仅裁坐标轴, "

                                      f"扫描与采样仍跑满全区间): {'; '.join(_rng)}")

            except Exception as exc:
                if _is_cancel(exc):
                    raise
                report.append(f"[分岔图] 失败: {exc}")
        rep(0.75, "分岔图完成")

    # ---------------- 6. Lyapunov 谱 ----------------
    if cfg.do_lyapunov:
        le_param = cfg.le_param
        if is_frac:
            report.append(
                "[Lyapunov 谱] 分数阶: 在 Caputo PECE 增广映射上做 Benettin + "
                "连续 QR (变分方程 D^αΦ = JΦ), 可扫描阶数 α 或系统参数")
            try:
                sp = le_param if (le_param and le_param.strip()) else None
                sp_name = sp if sp else "α(单点)"
                pvals, le = engine.lyapunov_spectrum(
                    system, sp, cfg.le_start, cfg.le_end, cfg.le_steps,
                    ic=cfg.ic_list[0], t_trans=cfg.le_t_trans,
                    t_win=cfg.le_t_win, dt=cfg.le_dt, token=token,
                    phi_delayed=cfg.le_phi_delayed)
                # 单点谱 (sp=None) 时内核返回 1D (dim,), 统一规整为 (1, dim),
                # 供报告取值 / CSV 导出 / plot_lyapunov 共用。
                le = np.asarray(le, dtype=float)
                if le.ndim == 1:
                    le = le.reshape(1, -1)
                data["lyapunov"] = (pvals, le, sp_name)
                report.append(f"[Lyapunov 谱] 分数阶扫描量={sp_name} "
                              f"∈ [{cfg.le_start:g}, {cfg.le_end:g}] × "
                              f"{cfg.le_steps} 步, T_win={cfg.le_t_win:g}, "
                              f"dt={cfg.le_dt:g}"
                              + ("；口径=瞬态不推变分(负部含收缩率信息,"
                                 "仍为有限时间量)" if cfg.le_phi_delayed else ""))
                _eng = getattr(fengine, "LAST_LE_INFO", {}) or {}
                report.append("[Lyapunov 谱] 计算引擎: %s%s" % (
                    _eng.get("engine", "?"),
                    (" (%s)" % _eng["reason"]) if _eng.get("reason") else ""))
                if _eng.get("engine") == "numba":
                    report.append("    Numba 整循环加速; 临界点精确复核请设 "
                                  "DYNANASYS_LE_ENGINE=numpy")
                if pvals is None:
                    report.append("    单点谱: " + ", ".join(
                        f"L{k+1}={le[0, k]:+.4f}" for k in range(le.shape[1])))
                else:
                    pick = np.linspace(0, len(pvals) - 1,
                                       min(6, len(pvals))).astype(int)
                    for i in pick:
                        report.append(f"    {sp_name}={pvals[i]:.3f}: "
                                      + ", ".join(f"L{k+1}={le[i, k]:+.4f}"
                                                  for k in range(le.shape[1])))
                    n_chaos = int(np.nansum(le[:, 0] > 1e-3))
                    report.append(f"    其中 λ₁>0 (混沌) 的参数点: {n_chaos}/{len(pvals)}")
                figs += plotting.plot_lyapunov(pvals, le, sp_name)
            except Exception as exc:
                if _is_cancel(exc):
                    raise
                report.append(f"[Lyapunov 谱] 失败: {exc}")
        elif not system.param_names:
            report.append("[Lyapunov 谱] 系统没有可调参数, 已跳过")
        else:
            report.append(
                "[Lyapunov 谱] α=1(整数阶): 使用 Benettin + 连续 QR 的整数阶内核")
            try:
                pvals, le = engine.lyapunov_spectrum(
                    system, cfg.le_param or system.param_names[0],
                    cfg.le_start, cfg.le_end, cfg.le_steps,
                    ic=cfg.ic_list[0], t_trans=cfg.le_t_trans,
                    t_win=cfg.le_t_win, dt=cfg.le_dt, token=token)
                data["lyapunov"] = (pvals, le,
                                    cfg.le_param or system.param_names[0])
                # 自检: LE 之和应等于平均散度(对自治系统可用单点数值散度检验)
                report.append(f"[Lyapunov 谱] 扫描 {cfg.le_param or system.param_names[0]} "
                              f"∈ [{cfg.le_start:g}, {cfg.le_end:g}] × {cfg.le_steps} 步, "
                              f"T_win={cfg.le_t_win:g}, dt={cfg.le_dt:g}")
                pick = np.linspace(0, len(pvals) - 1, min(6, len(pvals))).astype(int)
                for i in pick:
                    report.append(f"    {cfg.le_param or 'p'}={pvals[i]:.3f}: "
                                  + ", ".join(f"L{k+1}={le[i, k]:+.4f}"
                                              for k in range(le.shape[1])))
                n_chaos = int(np.nansum(le[:, 0] > 1e-3))
                report.append(f"    其中 λ₁>0 (混沌) 的参数点: {n_chaos}/{len(pvals)}")
                figs += plotting.plot_lyapunov(
                    pvals, le, cfg.le_param or system.param_names[0])
            except Exception as exc:
                if _is_cancel(exc):
                    raise
                report.append(f"[Lyapunov 谱] 失败: {exc}")
        rep(0.95, "Lyapunov 谱完成")

    # ---------------- 8. v1.1 扩展分析 ----------------
    if cfg.do_power and results is not None:
        try:
            t0_arr = results[0][0]
            traj0 = results[0][1]
            dt_pw = float(t0_arr[-1] - t0_arr[0]) / max(1, len(t0_arr) - 1)
            names = parse_var_names(cfg.pw_var, var_names)
            if not names:
                idx = int(np.argmax([np.ptp(traj0[k])
                                     for k in range(system.dim)]))
                names = [var_names[idx]]
            specs = [(nm, extra.power_spectrum(traj0[var_names.index(nm)],
                                               dt=dt_pw))
                     for nm in names]
            if len(specs) == 1:
                nm, sp = specs[0]
                figs += plotting.plot_power_spectrum(
                    sp["f"], sp["amp"], sp["info"], var_label=nm,
                    color=cfg.pw_color, ls=cfg.pw_ls, lw=cfg.pw_lw,
                    xlim=cfg.pw_xlim, ylim=cfg.pw_ylim)
            else:
                figs += plotting.plot_power_spectrum(
                    [sp["f"] for _, sp in specs],
                    [sp["amp"] for _, sp in specs],
                    [sp["info"] for _, sp in specs],
                    var_label=[nm for nm, _ in specs],
                    color=cfg.pw_color, ls=cfg.pw_ls, lw=cfg.pw_lw,
                    xlim=cfg.pw_xlim, ylim=cfg.pw_ylim)
            for nm, sp in specs:
                fpk = extra.dominant_peaks(sp, n_peaks=3)
                report.append(f"[功率谱] {nm}(t): 主频 "
                              + ", ".join(f"{fp:.4f} Hz" for fp in fpk)
                              + f" (df={sp['info']['df']:.4g} Hz)")
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[功率谱] 失败: {exc}")
        rep(0.80, "功率谱完成")

    if cfg.do_basin:
        try:
            plane = cfg.basin_plane or f"{var_names[0]},{var_names[1]}"
            pv = [v.strip() for v in plane.split(",") if v.strip()]
            if len(pv) < 2:
                pv = [var_names[0], var_names[1]]
            pidx = [var_names.index(v) for v in pv]
            xr = cfg.basin_xr or (-3.0, 3.0)
            yr = cfg.basin_yr or (-3.0, 3.0)
            b = extra.basin_of_attraction(
                system, plane_vars=pidx, x_range=xr, y_range=yr,
                n_x=cfg.basin_nx, n_y=cfg.basin_ny,
                ic=cfg.basin_ic, dt=cfg.basin_dt,
                t_trans=cfg.basin_t_trans, t_end=cfg.basin_t_end, token=token,
                window_len=(cfg.basin_window if cfg.basin_classify else 0),
                classify_non_eq=cfg.basin_classify,
                window_stride=cfg.basin_wstride)
            b["info"]["legend_actual"] = cfg.basin_legend_actual
            # 用户自定义图例字母(逗号分隔 -> list[str]); 空串/None -> 不覆盖系统默认
            _basin_labels = None
            if cfg.basin_labels:
                _raw = [s.strip() for s in
                        str(cfg.basin_labels).replace("，", ",").split(",")
                        if s.strip()]
                _basin_labels = _raw or None
            b["info"]["eq_labels"] = _basin_labels
            b["info"]["eq_styles"] = cfg.basin_eq_styles
            figs += plotting.plot_basin(b["X"], b["Y"], b["basin"], b["info"])
            cnt = b["counts"]
            _bi = b["info"]

            def _cnt(_lab):
                # counts 按标签值索引; 标签未在网格中出现时 K 可能小于该标签值
                return cnt[_lab] if isinstance(_lab, int) and _lab < len(cnt) else 0

            if _bi.get("classify_non_eq"):
                report.append(
                    f"[吸引子盆] 平面 {pv[0]}-{pv[1]}, "
                    f"{cfg.basin_nx}×{cfg.basin_ny} 网格: "
                    f"极限环 {_cnt(_bi.get('lim_label'))}, "
                    f"混沌 {_cnt(_bi.get('chaos_label'))}, "
                    f"标签外 {_cnt(_bi.get('outside_label'))}, "
                    f"失衡/发散 {_bi['n_fail']}")
            else:
                report.append(f"[吸引子盆] 平面 {pv[0]}-{pv[1]}, "
                              f"{cfg.basin_nx}×{cfg.basin_ny} 网格: "
                              f"标签外(非平衡点吸引)像元 {cnt[-1] if cnt else 0}, "
                              f"失衡/发散 {_bi['n_fail']}")
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[吸引子盆] 失败: {exc}")
        rep(0.85, "吸引子盆完成")

    if cfg.do_scan2d:
        try:
            if not system.param_names or len(system.param_names) < 2:
                report.append("[双参数扫描] 系统参数不足 2 个, 已跳过")
            else:
                p1 = cfg.scan_p1 or system.param_names[0]
                p2 = cfg.scan_p2 or system.param_names[1]
                if p1 == p2 and len(system.param_names) > 1:
                    p2 = system.param_names[1]
                sp = extra.scan2d(
                    system, p1, cfg.scan_v1, p2, cfg.scan_v2,
                    metric=cfg.scan_metric, n1=cfg.scan_n1, n2=cfg.scan_n2,
                    t_trans=cfg.scan_t_trans, t_win=cfg.scan_t_win,
                    dt=cfg.scan_dt, ic=cfg.scan_ic or cfg.ic_list[0],
                    record_var=cfg.scan_record_var,
                    plane_var=cfg.scan_plane_var,
                    plane_val=cfg.scan_plane_val,
                    direction=cfg.scan_direction, token=token)
                figs += plotting.plot_parameter_plane(
                    sp["V1"], sp["V2"], sp["Z"], sp["info"])
                report.append(f"[双参数扫描] {p1}×{p2} ({cfg.scan_metric}), "
                              f"{cfg.scan_n1}×{cfg.scan_n2} 网格: 有效点 "
                              f"{sp['info']['n_valid']}/{sp['info']['n_total']}")
                if cfg.scan_metric == "le1" and "n_chaos" in sp["info"]:
                    report.append(f"    λ₁>0(混沌)参数点: {sp['info']['n_chaos']}")
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[双参数扫描] 失败: {exc}")
        rep(0.90, "双参数扫描完成")

    if cfg.do_boxdim and results is not None:
        try:
            traj0 = results[0][1]
            if cfg.boxdim_vars:
                vv = [v.strip() for v in cfg.boxdim_vars.split(",") if v.strip()]
                vidx = [var_names.index(v) for v in vv if v in var_names]
                if not vidx:
                    vidx = list(range(system.dim))
            else:
                vidx = list(range(system.dim))
            pts = traj0[vidx].T
            bd = extra.box_dimension(pts, n_sizes=cfg.boxdim_n_sizes,
                                     sat_frac=cfg.boxdim_sat_frac)
            figs += plotting.plot_box_dimension(
                bd["eps"], bd["N"], bd["slope"], bd["info"])
            report.append(
                f"[分形维] 盒计数法(变量 "
                f"{','.join(var_names[i] for i in vidx)}): D = {bd['slope']:.4f} "
                f"(有效尺度 {bd['info']['n_scales']}/"
                f"{bd['info']['n_scales_total']})")
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[分形维] 失败: {exc}")
        rep(0.92, "分形维完成")

    # ---------------- 7. 存盘 ----------------
    saved = []
    if cfg.save and figs:
        saved = plotting.save_all(figs, cfg.outdir, dpi=cfg.dpi,
                                  size_inch=cfg.fig_size)
        report.append(f"[输出] {len(saved)} 张图已保存到 "
                      f"{os.path.abspath(cfg.outdir)} (PNG {cfg.dpi}dpi + SVG)")

    if return_data:
        return figs, report, saved, data
    return figs, report, saved


# ======================================================================
# 随机系统(SDE)分析编排 —— DynAnaSys 3.0
# ======================================================================
# 与 run_all 并列的独立入口, 复用同一套绘图规范, 因此输出图的风格
# 与整数阶/分数阶完全一致(图幅 500x400、红蓝绿配色、LaTeX 标签、
# PNG+SVG 双输出)。

def _sde_label(i, ic, dim, italic=True):
    """随机轨道标签: MC #k(x0, y0, ...)"""
    if i < 0:
        return "MC 系综"
    return f"轨道 {i+1}(" + ", ".join(f"{v:g}" for v in ic[:dim]) + ")"


def _stochastic_scan2d(system, p1, v1, p2, v2, n1=20, n2=20,
                       ic=(0.0, 0.0, 0.0), t_trans=60.0, t_win=120.0,
                       dt=0.01, method="em", seed=20260101, token=None):
    """随机系统的双参数扫描: 每点算**对数 Lyapunov 指数**

    与确定性 extra.scan2d(metric='le1') 的区别:
      * 指标是随机系统的对数 LE(单条长轨道估计), 不是最大 LE;
      * 判据为 λ>0 即「几乎必然指数不稳定」, 与确定性 λ₁>0 判混沌
        含义不同, 不能混用;
      * 随机积分无法向量化(每点独立随机数流), 故逐点串行推进,
        并按行汇报进度; 网格规模建议比确定性扫描小。

    返回 (Z, xs, ys, n_ok, n_total); Z 形状 (n2, n1), 失败点为 NaN。
    """
    from . import sde

    names = list(system.param_names)
    for pn, tag in ((p1, "范围1"), (p2, "范围2")):
        if pn not in names:
            raise ValueError(f"[{tag}] 参数 '{pn}' 不在系统参数表 {names} 中")
    a1 = np.linspace(float(v1[0]), float(v1[1]), int(n1))
    a2 = np.linspace(float(v2[0]), float(v2[1]), int(n2))
    Z = np.full((int(n2), int(n1)), np.nan)
    base = np.array([system.params[p] for p in names], dtype=float)
    i1, i2 = names.index(p1), names.index(p2)
    ic = tuple(float(x) for x in ic)

    n_ok = 0
    total = int(n2) * int(n1)
    done = 0
    for j, b2 in enumerate(a2):
        for i, a1v in enumerate(a1):
            if token is not None:
                # 用户中止: 由 CancelToken.check() 抛 RuntimeError,
                # 与确定性路径的中止语义保持一致
                token.check()
            P = dict(zip(names, base))
            P[p1] = float(a1v)
            P[p2] = float(b2)
            # 每点用不同但确定的种子, 保证结果可复现
            lam, _lams, _info = sde.lyapunov_exponent(
                system, ic, t_trans=t_trans, t_win=t_win, dt=dt,
                method=method, seed=seed + 1000 * j + i)
            Z[j, i] = float(lam)
            if np.isfinite(lam):
                n_ok += 1
            done += 1
        if token is not None:
            # 进度映射到 0.90~0.95 区间(与编排层其它步骤不冲突)
            token.report(0.90 + 0.05 * (j + 1) / int(n2),
                         f"随机双参数扫描 {j+1}/{int(n2)}")
    return Z, a1, a2, n_ok, total


def run_all_stochastic(system, cfg, token=None, log=print):
    """随机动力系统分析(入口): 在绘图样式上下文中执行实际主体

    样式取 cfg.style(与 run_all 一致)。此前随机模式未建立样式上下文,
    导致「绘图设置」对随机系统不生效 —— 这里补齐; 默认样式下出图不变。
    """
    with plotting.style_context(getattr(cfg, "style", None)):
        return _run_all_stochastic_impl(system, cfg, token=token, log=log)


def _run_all_stochastic_impl(system, cfg, token=None, log=print):
    """随机动力系统分析

    与整数阶 run_all 的差别:
      * 轨迹用 SDE 积分器(Euler-Maruyama / Milstein), 不是 RK4;
      * 相图默认叠加 **MC 多条样本轨道** —— 随机系统的吸引子是
        不变测度而非一条曲线, 单轨不足以体现;
      * Lyapunov 用**对数 Lyapunov 指数**(几乎必然收敛), 判据与
        确定性的 λ>0 判混沌不同;
      * 平衡点仍解f(x*)=0(噪声不改变平衡点位置), 但稳定性改随机判据。

    Returns (figs, report, saved)
    """
    from . import sde

    figs = []
    report = []
    saved = []
    logfn = log or (lambda *a, **k: None)
    var_names = system.variables
    dim = system.dim
    method = getattr(cfg, "sd_method", "em")
    n_mc = int(getattr(cfg, "sd_n_mc", 20))
    seed = int(getattr(cfg, "sd_seed", 20260101))
    dt = float(getattr(cfg, "sd_dt", 0.005))

    def rep(frac, msg):
        if token:
            token.report(frac, msg)

    # 散点图(随机庞加莱/随机分岔)的点型/颜色/大小: 取自绘图样式。
    st = plotting.active_style()

    def scatter_kw(prefix):
        kw = {}
        mk = getattr(st, prefix + "_marker", "")
        if mk:
            kw["marker"] = mk
        col = getattr(st, prefix + "_color", "")
        if col:
            kw["color"] = col
        sz = getattr(st, prefix + "_size", None)
        if sz:
            kw["ms"] = float(sz)
        if prefix == "bf":
            # v3.6.3: 分岔图初值点2 的点型/颜色/大小(留空不传 -> 沿用初值点1)
            mk2 = getattr(st, "bf_marker2", "")
            if mk2:
                kw["marker2"] = mk2
            col2 = getattr(st, "bf_color2", "")
            if col2:
                kw["color2"] = col2
            sz2 = getattr(st, "bf_size2", None)
            if sz2:
                kw["ms2"] = float(sz2)
        if prefix == "pc":
            # 庞加莱·初值点2 的点型/颜色/大小(留空不传 -> 沿用初值点1)
            mk2 = getattr(st, "pc_marker2", "")
            if mk2:
                kw["marker2"] = mk2
            col2 = getattr(st, "pc_color2", "")
            if col2:
                kw["color2"] = col2
            sz2 = getattr(st, "pc_size2", None)
            if sz2:
                kw["ms2"] = float(sz2)
        return kw

    # ---------------- 0. 系统自检 ----------------
    drift_txt = "; ".join(
        f"d{v}/dt = {e}" for v, e in zip(var_names, system.exprs_drift))
    diff_txt = "; ".join(
        f"G[{v}] = " + ", ".join(str(g) for g in row)
        for v, row in zip(var_names, system.exprs_diff))
    report.append("[系统] 随机动力系统(SDE)")
    report.append(f"    漂移: {drift_txt}")
    report.append(f"    扩散: {diff_txt}")
    report.append(f"    噪声通道 {system.n_noise} 个: "
                  f"{', '.join(system.noise_channels)}")
    strat = [var_names[i] for i, m in enumerate(system.strat_mask) if m]
    if strat:
        report.append(f"    解释: {', '.join(strat)} 方程按 Stratonovich, "
                      f"已按 a_strat = a_ito - ½ Σ g·∇g 转成 Itô 积分")
    else:
        report.append("    解释: Itô(默认)")
    name, s_ord, w_ord = sde.STEP_INFO.get(
        method, ("?", float("nan"), float("nan")))
    report.append(f"    积分器: {name} (强阶 {s_ord:g} / 弱阶 {w_ord:g}), "
                  f"dt={dt:g}, MC 轨道数 {n_mc}, 随机种子 {seed} (结果可复现)")
    logfn(f"随机系统: {drift_txt} | {diff_txt}")

    # ---------------- 1. 平衡点 ----------------
    try:
        eqs = sde.equilibria(system)
    except Exception as exc:
        if _is_cancel(exc):
            raise
        eqs = []
        report.append(f"[平衡点] 求解失败: {exc}")
    if eqs:
        report.append(format_equilibria(eqs))
        report.append("    注: 噪声不改变平衡点位置(仍由 f(x*)=0 决定); "
                      "但稳定性判据须用随机版本, 见下。")

    # ---------------- 2. 轨迹积分 ----------------
    results = None
    mc_trajs = None
    need_traj = (cfg.do_time or cfg.do_phase2d or cfg.do_phase3d
                 or cfg.do_power or cfg.do_boxdim)
    if need_traj:
        results = []
        for i, ic in enumerate(cfg.ic_list):
            rep(0.05 * (i + 1) / len(cfg.ic_list), f"随机积分初值 {i+1}")
            t, traj = sde.simulate(system, ic, cfg.t_end, dt=dt,
                                   n_points=cfg.n_points, method=method,
                                   seed=seed + i)
            results.append((t, traj, _sde_label(i, ic, dim)))
            ok = bool(np.all(np.isfinite(traj)))
            report.append(
                f"[随机轨道 {i+1}] 初值 ({', '.join(f'{v:g}' for v in ic[:dim])}): "
                f"有限={ok}  "
                + "  ".join(f"{v}∈[{traj[k].min():.3f}, {traj[k].max():.3f}]"
                            for k, v in enumerate(var_names)))
            if not ok:
                report.append("    !! 轨道发散, 建议缩短积分时长或调小 dt")

        # MC 系综(相图用): 体现随机不变测度
        if cfg.do_phase2d or cfg.do_phase3d:
            try:
                rep(0.10, "MC 系综积分")
                t_mc, tr_mc = sde.simulate_mc(
                    system, cfg.ic_list[0], cfg.t_end, n_mc=n_mc, dt=dt,
                    method=method, seed=seed)
                mc_trajs = (t_mc, tr_mc)
                report.append(
                    f"[MC 系综] {n_mc} 条样本轨道, 用于相图叠加"
                    f"(随机系统的吸引子是不变测度, 单条轨道不足以体现)")
            except Exception as exc:
                if _is_cancel(exc):
                    raise
                report.append(f"[MC 系综] 失败: {exc}")

    # ---------------- 3. 时序图/ 相图 ----------------
    if results:
        # ---- 轨迹切片: 仅裁剪"画什么", 不改变积分本身 ----
        # 与确定性 run_all 同一语义: 随机轨道已按初值积分完毕, 这里只裁剪绘制区间
        if cfg.plot_t0 is not None or cfg.plot_t1 is not None:
            n_all = results[0][1].shape[1]
            d_lo = float(results[0][0][0]); d_hi = float(results[0][0][-1])
            results = engine.slice_results(results, cfg.plot_t0, cfg.plot_t1)
            got = results[0][1].shape[1]
            ts0 = float(results[0][0][0]); ts1 = float(results[0][0][-1])
            # 与确定性路径同一口径: x 轴用用户所选时间值(夹到积分区间内)
            lo = d_lo if cfg.plot_t0 is None else float(cfg.plot_t0)
            hi = d_hi if cfg.plot_t1 is None else float(cfg.plot_t1)
            if lo > hi:
                lo, hi = hi, lo
            lo = min(max(lo, d_lo), d_hi)
            hi = min(max(hi, d_lo), d_hi)
            report.append(
                f"[轨迹切片] 只画 t ∈ [{ts0:g}, {ts1:g}]: "
                f"实际 {got}/{n_all} 点(积分仍从初值跑满全程, 随机演化不受影响); "
                f"时序图 x 轴同步收缩到 [{lo:g}, {hi:g}]")
        else:
            ts0 = float(results[0][0][0]); ts1 = float(results[0][0][-1])
            lo = hi = None
        # ---- 逐初值点独立窗口(「特殊设置」页签) ----
        # 每条轨迹各画各的: 稳态段不再被同一条周期轨反复描画几十遍,
        # 虚线/点划的空白被填实(线型失效)的问题由此消除。
        ic_specs = getattr(cfg, "plot_specs", None)
        if ic_specs:
            results, ic_notes = _apply_ic_windows(results, ic_specs)
            for lab, win, per in ic_notes:
                # 标签形如 "$P$(0,1)"(斜体 LaTeX), 报告里去掉 $ 更好读
                lab = str(lab).replace("$", "")
                if win is None:
                    report.append(f"    [逐初值显示] {lab}: 未设独立窗口(沿用全局)")
                else:
                    a_txt = f"{win[0]:g}" if win[0] is not None else "起始"
                    b_txt = f"{win[1]:g}" if win[1] is not None else "末尾"
                    extra_note = f"; 估算周期≈{per:g}" if per else ""
                    report.append(f"    [逐初值显示] {lab}: 只画 "
                                  f"{a_txt} ~ {b_txt}{extra_note}")
            # x 轴范围改取各条轨迹窗口的并集
            los, his = [], []
            for (tt, _tr, _lb) in results:
                if len(tt):
                    los.append(float(tt[0])); his.append(float(tt[-1]))
            if los:
                lo, hi = min(los), max(his)
        # 区间退化成一点时 lo>=hi(零宽度轴会让坐标变换奇异), 退回旧口径 0..t1
        t_plot_start = lo if (lo is not None and hi > lo) else None
        t_plot_end = hi if t_plot_start is not None else ts1
        if cfg.do_time:
            figs += plotting.plot_time_series(results, var_names,
                                              t_end=t_plot_end,
                                              t_start=t_plot_start,
                                              y_pad=cfg.ts_ypad)
            report.append("[时序图] 单条样本轨道(随机系统每次运行不同, "
                         "由随机种子固定)")
        if cfg.do_phase2d:
            pairs = plotting.all_pairs(dim)
            if mc_trajs is not None:
                t_mc, mc_src = mc_trajs
                # 把 MC 系综当作多条"结果"交给现有绘图函数, 保持图例/配色一致。
                # 注意轴序: simulate_mc 返回 (n_mc, n_points, dim), 而绘图函数
                # 要求 (dim, n_points), 故必须转置。dim=2 时恰好方阵, 曾掩盖此错。
                mc_results = [(t_mc, mc_src[j].T, f"MC {j+1}")
                              for j in range(mc_src.shape[0])]
                figs += plotting.plot_phase_2d(mc_results, var_names,
                                               pairs=pairs,
                                               share_limits=cfg.share_limits)
                report.append(f"[相平面图] {len(pairs)} 个投影, "
                              f"叠加 {mc_src.shape[0]} 条 MC 轨道"
                              f" (坐标轴: {_axis_label(cfg.share_limits)})")
            else:
                figs += plotting.plot_phase_2d(results, var_names,
                                               pairs=pairs,
                                               share_limits=cfg.share_limits)
                report.append(f"[相平面图] {len(pairs)} 个投影 "
                              f"(坐标轴: {_axis_label(cfg.share_limits)})")
        # ---- 三维相图 (v3.2 补: 此前 need_traj 含 do_phase3d 但本节从未出图) ----
        if cfg.do_phase3d and dim >= 3:
            spec = cfg.phase3d_triples
            if isinstance(spec, str):
                spec = parse_triple_spec(var_names, spec)
            triples = list(spec) if spec else plotting.all_triples(dim)
            # 越界防护: 投影下标必须落在当前维度内
            triples = [t for t in triples
                       if len(t) == 3 and max(t) < dim and min(t) >= 0]
            if triples:
                phase3d_src = results
                extra_note = ""
                if mc_trajs is not None:
                    t_mc, mc_src = mc_trajs
                    # 轴序转换同do_phase2d: (n_points, dim) -> (dim, n_points)
                    phase3d_src = [(t_mc, mc_src[j].T, f"MC {j+1}")
                                   for j in range(mc_src.shape[0])]
                    extra_note = f", 叠加 {mc_src.shape[0]} 条 MC 轨道"
                figs += plotting.plot_phase_3d(
                    phase3d_src, var_names, triples=triples,
                    share_limits=cfg.share_limits)
                report.append(
                    f"[三维相图] {dim} 维系统, 生成 {len(triples)} 个投影: "
                    + ", ".join(f"({triple_label(var_names, t)})" for t in triples)
                    + extra_note
                    + f" (坐标轴: {_axis_label(cfg.share_limits)})")
            else:
                report.append("[三维相图] 投影列表为空, 已跳过")
        elif cfg.do_phase3d and dim < 3:
            report.append(f"[三维相图] 系统仅 {dim} 维(<3), 已跳过")

    # ---------------- 4. 庞加莱截面 ----------------
    if cfg.do_poincare:
        try:
            rep(0.5, "随机庞加莱截面")
            xs, ys, info = sde.poincare_section(
                system, cfg.ic_list[0], t_trans=cfg.pc_t_trans,
                t_win=cfg.pc_t_win, dt=dt,
                plane_var=cfg.pc_plane_var, plane_val=cfg.pc_plane_val,
                direction=cfg.pc_direction, record_var=cfg.pc_record_var,
                method=method, seed=seed)
            report.append(f"[随机庞加莱截面] 截面 {info.get('plane')}, "
                          f"记录 {info.get('record')}, "
                          f"穿越点 {info.get('n_points', 0)} 个")
            if xs.size:
                if cfg.pc_as_map:
                    figs += plotting.plot_poincare(xs, var_names,
                                                   plane_label=info.get("plane", ""),
                                                   **scatter_kw("pc"))
                else:
                    figs += plotting.plot_poincare_scatter(
                        (xs, ys), var_names, plane_label=info.get("plane", ""),
                        **scatter_kw("pc"))
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[随机庞加莱截面] 失败: {exc}")

    # ---------------- 5. 分岔图(扫噪声强度) ----------------
    if cfg.do_bifurcation:
        try:
            rep(0.6, "随机分岔扫描")
            sname = cfg.bf_param or None
            xs, ys, info = sde.bifurcation_sigma(
                system, cfg.ic_list[0], sigma_names=sname,
                s_start=cfg.bf_start, s_end=cfg.bf_end,
                n_steps=cfg.bf_steps, t_trans=cfg.bf_t_trans,
                t_win=cfg.bf_t_win, dt=dt, method=method, seed=seed,
                record_var=cfg.pc_record_var if cfg.pc_record_var else 0,
                plane_var=cfg.pc_plane_var,
                plane_val=cfg.pc_plane_val,
                direction=cfg.pc_direction, sample=cfg.bf_method)
            report.append(
                f"[随机分岔图] 扫描 {info['scan_param']} "
                f"{cfg.bf_start:g}→{cfg.bf_end:g} 共 {info['n_steps']+1} 点, "
                f"采样方式 {info['sample']}, 记录 {info['record']}, "
                f"得{info['n_points']} 个采样点"
                + (f", {info['n_failed']} 个参数点失败"
                   if info.get("n_failed") else ""))
            if xs.size:
                figs += plotting.plot_bifurcation(
                    xs, ys, param_name=info["scan_param"],
                    var_name=info["record"], **scatter_kw("bf"))
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[随机分岔图] 失败: {exc}")

    # ---------------- 6. 对数 Lyapunov 指数 ----------------
    if cfg.do_lyapunov:
        try:
            rep(0.8, "对数 Lyapunov 指数")
            lam, lams, info = sde.lyapunov_exponent(
                system, cfg.ic_list[0], t_trans=cfg.le_t_trans,
                t_win=cfg.le_t_win, dt=cfg.le_dt, method=method, seed=seed)
            report.append(
                f"[对数 Lyapunov 指数] λ = {lam:+.5f} "
                f"(T_win={cfg.le_t_win:g}, dt={cfg.le_dt:g}, 种子 {seed})")
            report.append(f"    判据: {info['criterion']}")
            if info.get("n_underflow"):
                report.append(f"    ! 出现 {info['n_underflow']} 次切向量下溢, "
                              f"该结果不可信, 请调小 dt")
            unstable = bool(lam > 1e-3)
            report.append(f"    结论: {'随机不稳定(λ>0)' if unstable else '几乎必然指数稳定(λ<0)'}")
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[对数 Lyapunov 指数] 失败: {exc}")

    # ---------------- 8. 扩展分析 (v3.2 新增: 随机路径接入) ----------------
    # 随机系统的统计量按不变测度解释, 故一律用 MC 系综(若已积分),
    # 没有 MC 时退回单条样本轨道, 并在报告中说明口径。
    if results is not None:
        spec_src = results
        spec_note = "单条样本轨道"
        if mc_trajs is not None:
            t_mc, mc_src = mc_trajs
            # 统一转为绘图/统计函数约定的 (dim, n_points)
            spec_src = [(t_mc, mc_src[j].T, f"MC {j+1}")
                        for j in range(mc_src.shape[0])]
            spec_note = f"{mc_src.shape[0]} 条 MC 轨道平均"

    # ---- 8.1 功率谱 ----
    if cfg.do_power and results is not None:
        try:
            t_arr, traj0 = spec_src[0][0], spec_src[0][1]
            dt_pw = float(t_arr[-1] - t_arr[0]) / max(1, len(t_arr) - 1)
            names = parse_var_names(cfg.pw_var, var_names)
            if not names:
                idx = int(np.argmax([np.ptp(traj0[k])
                                     for k in range(system.dim)]))
                names = [var_names[idx]]
            specs = []
            for nm in names:
                k = var_names.index(nm)
                # 多条 MC 轨道时取平均幅值谱, 抑制单轨的随机抖动
                if len(spec_src) > 1:
                    sp_all = [extra.power_spectrum(rs[1][k], dt=dt_pw)
                              for rs in spec_src]
                    amp = np.mean([sp["amp"] for sp in sp_all], axis=0)
                    sp = {"f": sp_all[0]["f"], "amp": amp,
                          "psd": np.mean([sp["psd"] for sp in sp_all], axis=0),
                          "info": sp_all[0]["info"]}
                else:
                    sp = extra.power_spectrum(traj0[k], dt=dt_pw)
                specs.append((nm, sp))
            if len(specs) == 1:
                nm, sp = specs[0]
                figs += plotting.plot_power_spectrum(
                    sp["f"], sp["amp"], sp["info"], var_label=nm,
                    color=cfg.pw_color, ls=cfg.pw_ls, lw=cfg.pw_lw,
                    xlim=cfg.pw_xlim, ylim=cfg.pw_ylim)
            else:
                figs += plotting.plot_power_spectrum(
                    [sp["f"] for _, sp in specs],
                    [sp["amp"] for _, sp in specs],
                    [sp["info"] for _, sp in specs],
                    var_label=[nm for nm, _ in specs],
                    color=cfg.pw_color, ls=cfg.pw_ls, lw=cfg.pw_lw,
                    xlim=cfg.pw_xlim, ylim=cfg.pw_ylim)
            for nm, sp in specs:
                fpk = extra.dominant_peaks(sp, n_peaks=3)
                report.append(f"[功率谱] {nm}(t): 主频 "
                              + ", ".join(f"{fp:.4f} Hz" for fp in fpk)
                              + f" (df={sp['info']['df']:.4g} Hz)")
            report.append(f"    口径: {spec_note}; 随机系统的谱线本就比确定性系统宽, "
                          f"主峰变宽属正常展宽效应")
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[功率谱] 失败: {exc}")
        rep(0.85, "功率谱完成")

    # ---- 8.2 分形维 (盒计数) ----
    if cfg.do_boxdim and results is not None:
        try:
            # 多轨道时把 MC 系综的点堆在一起估计, 比单轨样本量大
            pts_list = []
            for rs in spec_src:
                tr = rs[1]
                if cfg.boxdim_vars:
                    vv = [v.strip() for v in cfg.boxdim_vars.split(",")
                          if v.strip()]
                    vidx = [var_names.index(v) for v in vv if v in var_names]
                    if not vidx:
                        vidx = list(range(system.dim))
                else:
                    vidx = list(range(system.dim))
                pts_list.append(tr[vidx].T)
            pts = np.vstack(pts_list)
            bd = extra.box_dimension(pts, n_sizes=cfg.boxdim_n_sizes,
                                     sat_frac=cfg.boxdim_sat_frac)
            figs += plotting.plot_box_dimension(
                bd["eps"], bd["N"], bd["slope"], bd["info"])
            report.append(
                f"[分形维] 盒计数法(变量 "
                f"{','.join(var_names[i] for i in vidx)}): D = {bd['slope']:.4f} "
                f"(有效尺度 {bd['info']['n_scales']}/"
                f"{bd['info']['n_scales_total']}, 样本 {len(pts)} 点)")
            report.append(f"    口径: {spec_note}; 随机系统的点云厚度会"
                          f"使 D 略高于确定性吸引子, 属正常")
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[分形维] 失败: {exc}")
        rep(0.90, "分形维完成")

    # ---- 8.3 双参数扫描 (随机对数 LE 平面) ----
    if cfg.do_scan2d:
        try:
            if not system.param_names or len(system.param_names) < 2:
                report.append("[双参数扫描] 系统参数不足 2 个, 已跳过")
            else:
                p1 = cfg.scan_p1 or system.param_names[0]
                p2 = cfg.scan_p2 or system.param_names[1]
                if p1 == p2 and len(system.param_names) > 1:
                    p2 = system.param_names[1]
                Z, xs, ys, n_ok, n_tot = _stochastic_scan2d(
                    system, p1, cfg.scan_v1, p2, cfg.scan_v2,
                    n1=cfg.scan_n1, n2=cfg.scan_n2,
                    ic=cfg.scan_ic or cfg.ic_list[0],
                    t_trans=cfg.scan_t_trans, t_win=cfg.scan_t_win,
                    dt=cfg.scan_dt, method=method, seed=seed,
                    token=token)
                xs_a = np.asarray(xs, dtype=float)
                ys_a = np.asarray(ys, dtype=float)
                Z_a = np.asarray(Z, dtype=float)
                n_chaos = int(np.sum(np.isfinite(Z_a) & (Z_a > 1e-3)))
                sp_info = {
                    "metric": "λ (stochastic log-LE)",
                    "n_valid": int(n_ok), "n_total": int(n_tot),
                    "n_chaos": n_chaos,
                    "v1_label": p1, "v2_label": p2,
                    "note": "随机对数 Lyapunov 指数平面",
                }
                figs += plotting.plot_parameter_plane(xs_a, ys_a, Z_a, sp_info)
                report.append(f"[双参数扫描] {p1}×{p2} (随机对数 LE), "
                              f"{cfg.scan_n1}×{cfg.scan_n2} 网格: 有效点 "
                              f"{n_ok}/{n_tot}")
                report.append(f"    λ>0(随机不稳定)参数点: {n_chaos}")
                report.append("    注: 随机判据为「几乎必然指数不稳定」, "
                          "与确定性 λ₁>0 判混沌含义不同; "
                          "同一参数点建议换几个随机种子复核")
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[双参数扫描] 失败: {exc}")
        rep(0.95, "双参数扫描完成")

    # ---- 8.4 吸引子盆 (随机语义: 按终态在噪声云中的归属) ----
    if cfg.do_basin:
        try:
            if mc_trajs is None:
                report.append("[吸引子盆] 随机系统的「吸引子」是不变测度"
                              "(概率云)而非确定点, 确定性盆图着色不适用, "
                              "已跳过; 可改用「相平面图」叠加 MC 系综观察概率云")
            else:
                t_mc, tr_mc = mc_trajs
                plane = cfg.basin_plane or f"{var_names[0]},{var_names[1]}"
                pv = [v.strip() for v in plane.split(",") if v.strip()]
                if len(pv) < 2:
                    pv = [var_names[0], var_names[1]]
                pidx = [var_names.index(v) for v in pv]
                # 终态对平衡点做软归属: 用 MC 轨道终态的最近邻投票代替单轨终态
                # 轴序 (n_mc, n_points, dim) -> 取末时刻得 (n_mc, dim), 此处无需转置
                finals = tr_mc[:, -1, :]
                eqs = sde.equilibria(system) if eqs else []
                if not eqs:
                    report.append("[吸引子盆] 无平衡点, 已跳过")
                else:
                    pts = np.array([e["point"] for e in eqs], dtype=float)
                    # 高斯核软投票: 距离越近权重越大, 避免硬最近邻的锯齿边界
                    dist2 = ((finals[:, None, :] - pts[None, :, :]) ** 2
                             ).sum(axis=2)
                    sc = float(np.median(dist2)) + 1e-12
                    wgt = np.exp(-dist2 / sc)
                    basin_id = np.argmax(wgt, axis=1)
                    # 以投票归属的平衡点序号着色(离散), 与 plot_basin 的
                    # 离散色阶一致; 未归属任何平衡点的像元留 NaN -> 灰色
                    grid = np.full((cfg.basin_ny, cfg.basin_nx), np.nan)
                    conf = np.full((cfg.basin_ny, cfg.basin_nx), np.nan)
                    xr = cfg.basin_xr or (-3.0, 3.0)
                    yr = cfg.basin_yr or (-3.0, 3.0)
                    x0 = finals[:, pidx[0]]
                    y0 = finals[:, pidx[1]]
                    hx = (xr[1] - xr[0]) / max(1, cfg.basin_nx)
                    hy = (yr[1] - yr[0]) / max(1, cfg.basin_ny)
                    ix = np.clip(((x0 - xr[0]) / hx).astype(int),
                                 0, cfg.basin_nx - 1)
                    iy = np.clip(((y0 - yr[0]) / hy).astype(int),
                                 0, cfg.basin_ny - 1)
                    cnt = np.zeros_like(grid)
                    np.add.at(cnt, (iy, ix), 1.0)
                    np.add.at(grid, (iy, ix), basin_id.astype(float))
                    np.add.at(conf, (iy, ix), frac)
                    with np.errstate(invalid="ignore"):
                        grid = np.where(cnt > 0, grid, np.nan)
                        # 每格取该格票数的众数序号: 先按 (格, 标签) 计数
                        key = (iy * cfg.basin_nx + ix) * (len(eqs) + 1) \
                            + basin_id
                        uk, cnt2 = np.unique(key, return_counts=True)
                        cell = (uk // (len(eqs) + 1)).astype(int)
                        lab = (uk % (len(eqs) + 1)).astype(int)
                        best = {}
                        for c, l, n in zip(cell, lab, cnt2):
                            if c not in best or n > best[c][1]:
                                best[c] = (l, n)
                        for c, (l, n) in best.items():
                            r_, c_ = divmod(c, cfg.basin_nx)
                            grid[r_, c_] = float(l)
                            # 归属纯度 = 众数票数 / 总票数, 写入 info 供报告
                            conf[r_, c_] = n / max(1.0, cnt[r_, c_])
                    labels = [f"{pv[0]}->eq{i}" for i in range(len(eqs))]
                    binfo = {"plane": pv, "labels": labels}
                    figs += plotting.plot_basin(
                        xr[0] + (np.arange(cfg.basin_nx) + 0.5) * hx,
                        yr[0] + (np.arange(cfg.basin_ny) + 0.5) * hy,
                        np.nan_to_num(grid, nan=-1.0), binfo)
                    n_lab = int(np.sum(np.isfinite(grid)))
                    report.append(f"[吸引子盆-随机] {len(eqs)} 个平衡点, "
                                  f"{tr_mc.shape[0]} 条 MC 轨道终态投票, "
                                  f"着色像元 {n_lab}")
                    report.append("    注: 随机系统的吸引子是概率云, 此图"
                              "给的是平衡点吸引质量分布(非确定性盆边界)")
        except Exception as exc:
            if _is_cancel(exc):
                raise
            report.append(f"[吸引子盆] 失败: {exc}")
        rep(0.97, "吸引子盆完成")

    # ---------------- 7. 存盘 ----------------
    if cfg.save and figs:
        saved = plotting.save_all(figs, cfg.outdir, dpi=cfg.dpi,
                                  size_inch=cfg.fig_size)
        report.append(f"[输出] {len(saved)} 张图已保存到 "
                      f"{os.path.abspath(cfg.outdir)} (PNG {cfg.dpi}dpi + SVG)")

    return figs, report, saved
