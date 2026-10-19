# -*- coding: utf-8 -*-
"""倍周期/分岔点图上标注

数据来源
--------
**引擎②**（`bifpoint.analyze_transitions`）的精确定位结果 —— Newton 打靶 +
Floquet 乘子, 而非网格扫描的交点聚类。

为什么不用引擎① 的 `bif_points` 直接标注
---------------------------------------
引擎① 靠庞加莱交点聚类判周期数, 前提是**每个参数点都落在同一条周期轨上**。
但分岔图出图(`engine.bifurcation`)用的是**各参数点独立初值**, 瞬态不足时
不同点会落到不同吸引子, 聚类把噪声当成分支 —— 实测周期数会在5/6/9/13/…之间乱跳,
不是整数倍级联, 此时任何"倍周期标注"都是错的。

引擎② 不依赖周期数聚类: 它对候选区间做 Newton 打靶, 用 Floquet 乘子判类型
(μ=-1 ⟹ 倍周期), 因此位置与类型都可靠。

用法
----
主流程(分岔分析页)跑完引擎② 后, 若用户勾选「标注分岔点」, 则调用
:func:`mark_bifurcation` 在分岔图上叠加竖线与文字标注。
"""
from __future__ import annotations

import numpy as np

__all__ = ["collect_marks", "mark_bifurcation", "feigenbaum_ratio",
           "TYPE_CN", "TYPE_LABEL_EN", "TYPE_MARKER"]

# 分岔类型 -> (中文标签, 标注符号, 颜色)
#   label 仅用于**文本报告**; 图内文字一律英文(见 TYPE_LABEL_EN),
#   否则 Times New Roman 下中文会渲染成豆腐块 —— 这是 v1.6.2 修过的同一个坑。
TYPE_CN = {
    "period-doubling": "倍周期",       # flip
    "saddle-node": "鞍结",            # fold
    "Neimark-Sacker": "Neimark-Sacker",
    "hopf": "Hopf",
    "fold-eq": "平衡点鞍结/叉形",
}
# 图内标注用英文(投稿规范)
TYPE_LABEL_EN = {
    "period-doubling": "PD",
    "saddle-node": "SN",
    "Neimark-Sacker": "NS",
    "hopf": "H",
    "fold-eq": "FE",
}
TYPE_MARKER = {
    #              符号      颜色
    "period-doubling": ("o", "#d62728"),   # 红圆圈 —— 论文里最关心的
    "saddle-node":      ("s", "#ff7f0e"),
    "Neimark-Sacker":   ("^", "#2ca02c"),
    "hopf":             ("D", "#9467bd"),
    "fold-eq":          ("v", "#8c564b"),
}


def collect_marks(items, only_doubling: bool = False) -> list[dict]:
    """从引擎② 的 items 里挑出可标注的分岔点。

    Parameters
    ----------
    items : list[dict]  analyze_transitions 的返回
    only_doubling : 只保留倍周期

    Returns
    -------
    list[dict]  每项 {at, btype, label, marker, color, order}
        order 是该分岔点由周期 n 变到 2n(倍周期)或 None
    """
    out = []
    for r in items or []:
        if not r.get("found"):
            continue
        bt = r.get("btype")
        if bt in (None, "none"):
            continue
        if only_doubling and bt != "period-doubling":
            continue
        at = r.get("at")
        if at is None or not np.isfinite(at):
            continue
        mk, col = TYPE_MARKER.get(bt, ("o", "#333"))
        # order: from_n -> to_n, 仅倍周期有意义
        order = None
        fn, tn = r.get("from_n"), r.get("to_n")
        if bt == "period-doubling" and fn and tn and fn > 0 and tn == 2 * fn:
            order = int(fn)
        out.append({
            "at": float(at),
            "btype": bt,
            "label": TYPE_LABEL_EN.get(bt, bt),   # 图内英文
            "label_cn": TYPE_CN.get(bt, str(bt)),  # 报告中文
            "marker": mk,
            "color": col,
            "order": order,
            "lead": r.get("lead"),        # Floquet 乘子(可含虚部)
        })
    out.sort(key=lambda d: d["at"])
    return out


def feigenbaum_ratio(marks) -> list[dict]:
    """对连续倍周期点估计 Feigenbaum δ。

    δ_i = (a_{i-1} - a_{i-2}) / (a_i - a_{i-1})，理论极限 δ ≈ 4.669201。
    少于 3 个倍周期点时无法估计（需要 (a_{i-2}, a_{i-1}, a_i) 三元组）。
    """
    ds = sorted([m["at"] for m in marks
                 if m.get("btype") == "period-doubling"])
    out = []
    for i in range(2, len(ds)):
        d_prev = ds[i - 1] - ds[i - 2]      # 前一个间距
        d_cur = ds[i] - ds[i - 1]           # 当前间距
        if d_cur == 0:
            continue
        delta = d_prev / d_cur
        out.append({"ratio": float(delta), "a_lo": ds[i - 1],
                    "a_hi": ds[i], "near_theory": abs(delta - 4.669201) < 0.6})
    return out


def mark_bifurcation(ax, marks, pname="a", only_doubling=False,
                     label_fmt=r"$%s_{%d}$", show_text=True,
                     y_text=0.97, fontsize=9):
    """在分岔图 ax 上叠加分岔点标注(原地修改, 返回标注列表)。

    Parameters
    ----------
    ax : matplotlib Axes
    marks : list[dict]  collect_marks 的返回
    pname : str         扫描参数名(标注里显示)
    only_doubling : 只标倍周期
    label_fmt : str     标签格式, %s=参数名 %d=序号
    show_text : 是否写文字标签
    y_text : float      标签纵向位置(0~1, 坐标轴相对)
    """
    marks = [m for m in marks
             if (not only_doubling or m.get("btype") == "period-doubling")]
    if not marks:
        return []

    # ⚠️ **先筛选后绘制**, 不能边画边判断:
    #   axvline 会自动扩展 x 坐标轴, 若边画边用 ax.get_xlim() 判断,
    #   第一根竖线就会把轴撑大, 后面的点全部"看起来仍在范围内"。
    #   故用**绘图前**的 xlim(即用户设定的显示范围)一次性筛完。
    lo, hi = ax.get_xlim()
    marks = [m for m in marks if lo <= m["at"] <= hi]
    if not marks:
        return []

    drawn = []
    # 序号只给倍周期(论文里通常按 1,2,3... 编号倍周期)
    nd = 0
    for m in marks:
        a = m["at"]
        ax.axvline(a, color=m["color"], linewidth=1.1, linestyle="--",
                   alpha=0.85, zorder=1)
        ylo, yhi = ax.get_ylim()
        # 标记放在记录量顶部附近
        ymark = ylo + (yhi - ylo) * 0.965
        ax.plot([a], [ymark], m["marker"], color=m["color"],
                markersize=7, linestyle="none", zorder=5,
                markeredgecolor="white", markeredgewidth=0.8)
        if show_text:
            if m.get("btype") == "period-doubling":
                nd += 1
                txt = label_fmt % (pname, nd)
            else:
                txt = m["label"]
            ax.annotate(txt, xy=(a, ymark), xycoords="data",
                        xytext=(3, -2), textcoords="offset points",
                        fontsize=fontsize, color=m["color"],
                        fontweight="bold", rotation=90,
                        va="top", ha="left", zorder=6)
        drawn.append(m)

    if drawn:
        # 图例: 只放一个代表性条目, 说明竖线含义
        from matplotlib.lines import Line2D
        handles = []
        seen = set()
        for m in drawn:
            if m["btype"] in seen:
                continue
            seen.add(m["btype"])
            handles.append(Line2D([], [], color=m["color"], ls="--",
                                  marker=m["marker"], markersize=6,
                                  linewidth=1.1,
                                  label=m["label"]))
        lg = ax.legend(handles=handles, loc="upper right", fontsize=8,
                       framealpha=0.9, ncol=min(len(handles), 3))
        try:
            lg.set_zorder(8)
        except Exception:
            pass
    return drawn
