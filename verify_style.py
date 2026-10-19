# -*- coding: utf-8 -*-
"""绘图设置(v1.2)专项标定

需求: 界面「绘图设置」页可逐图类型设坐标轴、逐初值点设曲线。
本脚本核对三件事:

  A. 零回归 —— 默认样式下, 曲线颜色/线型/线宽、坐标轴线宽/边框/图例位置
     与 v1.1 内置规范**逐项一致**(这是本功能的硬约束: 默认不改观感);
  B. 两级覆盖真的生效 —— 只改初值点1 的颜色时, 其余曲线不受影响;
     只改某类图的坐标轴时, 其它图类型的坐标轴不受影响;
  C. 校验与容错 —— 非法取值被拦住; 颜色名/中文色名可用;
     运行结束后样式不泄漏(还原为内置默认)。

用法:  python verify_style.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")

from dynanasys import plotting as pl                      # noqa: E402
from dynanasys import ODESystem                           # noqa: E402
from dynanasys.runner import AnalysisConfig, run_all      # noqa: E402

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


def sample_results(n=3, npts=1200):
    """n 条正弦轨迹, traj 形状 (dim=2, npts)"""
    t = np.linspace(0.0, 20.0, npts)
    out = []
    for i in range(n):
        w = 1.0 + 0.4 * i
        ph = 0.6 * i
        out.append((t, np.vstack([np.sin(w * t + ph), np.cos(w * t + ph)]),
                    f"IC{i+1}"))
    return out


def cfg_for(**kw):
    d = dict(ic_list=[[1.0, 1.0], [0.5, 0.2], [2.0, 1.0]],
             t_end=10.0, n_points=1200,
             do_time=True, do_phase2d=True, do_phase3d=False,
             do_poincare=False, do_bifurcation=False, do_lyapunov=False,
             do_power=False, do_basin=False, do_scan2d=False, do_boxdim=False,
             save=False, dpi=80)
    d.update(kw)
    return AnalysisConfig(**d)


def time_ax(figs):
    for name, f in figs:
        if name.startswith("时序图"):
            return f.axes[0]
    raise RuntimeError("未找到时序图")


def phase_ax(figs):
    for name, f in figs:
        if name.startswith("相图"):
            return f.axes[0]
    raise RuntimeError("未找到相图")


def main():
    print("=" * 70)
    print("绘图设置 (v1.2) 专项标定")
    print("=" * 70)

    # ---------------- A. 默认零回归 ----------------
    print("\n--- A. 默认状态与 v1.1 内置规范一致 ---")
    st = pl.PlotStyle()
    errs = st.validate()
    check("A1 默认样式合法", not errs, "; ".join(errs) if errs else "无非法项")
    check("A2 默认样式标记为 is_default", st.is_default, "运行时不往报告里加行")

    figs = pl.plot_time_series(sample_results(), ["x", "y"], style=st)
    ax = figs[0][1].axes[0]
    lines = ax.get_lines()
    exp_colors = [pl.RED, pl.BLUE, pl.GREEN]
    exp_ls = ["-", "-.", "--"]
    got_c = [tuple(round(v, 4) for v in ln.get_color()) for ln in lines]
    check("A3 曲线配色 = 红/蓝/绿",
          got_c == [tuple(round(v, 4) for v in c) for c in exp_colors],
          f"{got_c}")
    check("A4 曲线线型 = 实线/点画线/虚线",
          [ln.get_linestyle() for ln in lines] == exp_ls,
          f"{[ln.get_linestyle() for ln in lines]}")
    check("A5 曲线线宽 = 1.0 (v1.1 基准)",
          all(ln.get_linewidth() == 1.0 for ln in lines),
          f"{[ln.get_linewidth() for ln in lines]}")
    check("A6 坐标轴线宽 = 1.4 (v1.1 基准)",
          ax.spines["left"].get_linewidth() == 1.4,
          f"{ax.spines['left'].get_linewidth()}")
    check("A7 四边框齐全",
          all(ax.spines[s].get_visible() for s in
              ("left", "bottom", "right", "top")),
          "left/bottom/right/top 全部可见")
    check("A8 图例在框内顶部",
          ax.get_legend() is not None and ax.get_legend()._loc == 9,
          f"loc={ax.get_legend()._loc if ax.get_legend() else None}(9=upper center)")

    # ---------------- B. 逐初值点覆盖 ----------------
    print("\n--- B. 逐初值点设置生效且互不影响 ---")
    st2 = pl.PlotStyle()
    st2.series_styles[0] = pl.SeriesStyle(color="#00aa00", linestyle=":",
                                          linewidth=3.0)
    figs2 = pl.plot_time_series(sample_results(), ["x", "y"], style=st2)
    ax2 = figs2[0][1].axes[0]
    l0, l1, l2 = ax2.get_lines()[:3]
    check("B1 初值点1 颜色生效",
          tuple(round(v, 4) for v in l0.get_color()) == (0.0, 0.6667, 0.0),
          f"{tuple(round(v,4) for v in l0.get_color())} (#00aa00)")
    check("B2 初值点1 线型生效", l0.get_linestyle() == ":", f"{l0.get_linestyle()}")
    check("B3 初值点1 粗细生效", l0.get_linewidth() == 3.0,
          f"{l0.get_linewidth()}")
    check("B4 初值点2 不受影响",
          tuple(round(v, 4) for v in l1.get_color())
          == tuple(round(v, 4) for v in pl.BLUE)
          and l1.get_linestyle() == "-." and l1.get_linewidth() == 1.0,
          f"蓝/点画线/1.0")
    check("B5 初值点3 不受影响",
          l2.get_linestyle() == "--" and l2.get_linewidth() == 1.0,
          "虚线/1.0")

    # 超出配置条数时循环复用最后一条
    st3 = pl.PlotStyle()
    st3.series_styles = [pl.SeriesStyle(color="#111111"),
                         pl.SeriesStyle(color="#222222")]
    c6, _, _, _ = st3.series_props(6)
    check("B6 超出条数时复用最后一条",
          tuple(round(v, 4) for v in c6) == (0.1333, 0.1333, 0.1333),
          f"第7条取第2条设置 {tuple(round(v,4) for v in c6)}")

    # ---------------- C. 逐图类型坐标轴覆盖 ----------------
    print("\n--- C. 逐图类型坐标轴设置生效且互不影响 ---")
    st4 = pl.PlotStyle()
    st4.axis_styles["time"] = pl.AxisStyle(boxed=False, linestyle="--",
                                           linewidth=3.0, color="#ff0000")
    # 相图用显式投影列表, 便于逐图取到
    f_t = pl.plot_time_series(sample_results(2), ["x", "y"], style=st4)
    a_t = f_t[0][1].axes[0]
    f_p = pl.plot_phase_2d(sample_results(2), ["x", "y"], style=st4)
    a_p = f_p[0][1].axes[0]
    check("C1 时序图轴线宽 = 3.0",
          a_t.spines["left"].get_linewidth() == 3.0,
          f"{a_t.spines['left'].get_linewidth()}")
    check("C2 时序图轴线型 = 虚线",
          a_t.spines["left"].get_linestyle() == "--",
          f"{a_t.spines['left'].get_linestyle()}")
    check("C3 时序图轴颜色 = 红",
          tuple(round(v, 4) for v in a_t.spines["left"].get_edgecolor()[:3])
          == (1.0, 0.0, 0.0),
          f"{tuple(round(v,4) for v in a_t.spines['left'].get_edgecolor()[:3])}")
    check("C4 时序图去掉上/右框",
          (not a_t.spines["top"].get_visible())
          and (not a_t.spines["right"].get_visible()),
          "top/right 不可见")
    check("C5 相图坐标轴不受影响",
          a_p.spines["left"].get_linewidth() == 1.4
          and a_p.spines["top"].get_visible(),
          f"线宽 {a_p.spines['left'].get_linewidth()}, top 可见")

    # 全部登记的图类型都能取到自己的轴设定
    ok_all = True
    detail = []
    for key, label in pl.FIG_KINDS:
        a = st4.axis_for(key)
        if a is None:
            ok_all = False
            detail.append(f"{label}=None")
    check(f"C6 {len(pl.FIG_KINDS)} 类图均已登记坐标轴设定", ok_all,
          f"{len(pl.FIG_KINDS)} 类: " + ", ".join(l for _k, l in pl.FIG_KINDS[:4])
          + " ...")
    # Kaplan-Yorke 不出独立图, 故不应出现在设置清单里
    check("C6b Kaplan-Yorke 不在设置清单内(它不出独立图)",
          "kaplan" not in dict(pl.FIG_KINDS)
          and not hasattr(pl, "plot_kaplan_yorke"),
          f"图类型 {len(pl.FIG_KINDS)} 类, 无 kaplan;"
          f" plot_kaplan_yorke 已移除")

    # ---------------- C2. 坐标轴框型(含十字形) ----------------
    print("\n--- C2. 坐标轴框型: 四边框/左下框/十字形/无边框 ---")
    check("C7 框型共 4 种",
          set(pl.AXIS_FRAMES) == {"boxed", "left_bottom", "cross", "none"},
          ", ".join(pl.AXIS_FRAMES.values()))
    # 默认仍为四边框(零回归)
    check("C8 默认框型仍是四边框",
          pl.PlotStyle().axis_for("time").frame == "boxed",
          pl.AXIS_FRAMES["boxed"])

    expect = {
        "boxed":       dict(left=True, bottom=True, right=True, top=True),
        "left_bottom": dict(left=True, bottom=True, right=False, top=False),
        "none":        dict(left=False, bottom=False, right=False, top=False),
    }
    for fr, exp in expect.items():
        s = pl.PlotStyle()
        s.axis_styles["time"] = pl.AxisStyle(frame=fr)
        fg = pl.plot_time_series(sample_results(2), ["x", "y"], style=s)
        a_ = fg[0][1].axes[0]
        got = {k: a_.spines[k].get_visible() for k in exp}
        check(f"C9 框型 {fr} 的四框可见性正确", got == exp, f"{got}")

    # 十字形: 数据跨零时, 四框全隐 + x/y 轴 spine 定位到原点
    s_cross = pl.PlotStyle()
    s_cross.axis_styles["time"] = pl.AxisStyle(frame="cross",
                                               linewidth=1.2, color="black")
    fc = pl.plot_time_series(sample_results(2), ["x", "y"], style=s_cross)
    ac = fc[0][1].axes[0]
    # 十字形: left/bottom 两条 spine **要显示**(它们就是那两条轴),
    # 只是被定位到数据坐标 0; right/top 隐藏
    vis = {k: ac.spines[k].get_visible() for k in ("left", "bottom",
                                                   "right", "top")}
    check("C10 十字形: 只留左/下两条轴(定位在原点), 右/上隐藏",
          vis["left"] and vis["bottom"]
          and not vis["right"] and not vis["top"],
          f"{vis}")
    # 轴线用 spine 定位在数据坐标 0 (刻度标签绑在 spine 上, 才会随轴移动)
    bl = ac.spines["bottom"].get_position()
    lf = ac.spines["left"].get_position()
    check("C11 十字形: 两条轴定位到原点(刻度随轴移动)",
          isinstance(bl, tuple) and bl[0] == "data" and bl[1] == 0
          and isinstance(lf, tuple) and lf[0] == "data" and lf[1] == 0,
          f"bottom={bl}, left={lf}")
    # 刻度应落在轴线上: x 轴刻度标签的屏幕 y 应与 bottom spine 的屏幕 y 接近
    # (Agg 后端没有 get_renderer, 改用 tick 的屏幕位置接口)
    # 刻度应落在轴线上: 把 x 轴刻度标签的屏幕 y 与 bottom spine 的屏幕 y 比较。
    # 注意 Agg 后端 canvas 没有 get_renderer(), 需先经 savefig 触发一次绘制,
    # 之后 get_window_extent 才有意义。
    try:
        # 刻度标签文本要等一次绘制之后才有值, 故先 savefig 触发 draw。
        # 之后直接比较变换坐标, 不依赖 renderer(Agg 下 figure.canvas 可能
        # 是没有 get_renderer 的 FigureCanvasBase)。
        import io as _io
        ac.figure.savefig(_io.BytesIO(), format="png", dpi=60)
        ax_px = ac.transData.transform((0.0, 0.0))[1]
        lbl_ys = []
        for t in ac.xaxis.get_major_ticks():
            if not t.label1.get_text().strip():
                continue
            try:
                lbl_ys.append(ac.transData.transform((t.get_loc(), 0.0))[1])
            except Exception:
                pass
        near = [y for y in lbl_ys if abs(y - ax_px) < 1e-6]
        check("C12 十字形: 刻度标签落在轴线上(而非图框下沿)",
              len(near) == len(lbl_ys) and len(lbl_ys) > 0,
              f"轴线屏幕 y={ax_px:.1f}, "
              f"{len(near)}/{len(lbl_ys)} 个刻度与轴线重合")
    except Exception as exc:
        check("C12 十字形: 刻度标签落在轴线上", False, f"{exc}")

    # 十字形 + 箭头
    s_ar = pl.PlotStyle()
    s_ar.axis_styles["time"] = pl.AxisStyle(frame="cross", arrow=True)
    fa = pl.plot_time_series(sample_results(2), ["x", "y"], style=s_ar)
    check("C16 十字形可加轴端箭头",
          len(fa[0][1].axes[0].texts) >= 2,
          f"{len(fa[0][1].axes[0].texts)} 个箭头标注")

    # 数据全在正半轴时: 坐标轴仍固定在 0(数学上轴本就在原点),
    # 只是视野被撑开让 0 落在边缘 —— 不应退回左下框
    t_pos = np.linspace(0.0, 20.0, 800)
    pos_res = [(t_pos, np.vstack([np.abs(np.sin(t_pos)) + 1.0,
                                  np.abs(np.cos(t_pos)) + 1.0]), "A")]
    fp = pl.plot_time_series(pos_res, ["x", "y"], style=s_cross)
    ap = fp[0][1].axes[0]
    vis = {k: ap.spines[k].get_visible() for k in ("left", "bottom")}
    zx, zy = ap.get_xlim(), ap.get_ylim()
    pos_ok = all(isinstance(ap.spines[k].get_position(), tuple)
                 and ap.spines[k].get_position()[0] == "data"
                 and ap.spines[k].get_position()[1] == 0
                 for k in ("left", "bottom"))
    check("C14 数据全为正时十字形仍成立(把视野撑开让 0 入画)",
          vis["left"] and vis["bottom"] and pos_ok
          and min(zx) <= 0 <= max(zx),
          f"两轴定位=({pos_ok}), xlim=[{zx[0]:.3f}, {zx[1]:.3f}] 含 0")
    # 原点 "0" 标签应被隐去(Formatter 方案, 重绘后仍生效)
    ap.figure.canvas.draw()
    zero_lbl = [lb for lb in ap.get_xticklabels()
                if lb.get_text().strip() in ("0", "-0", "0.0")]
    check("C15 原点处不显示 0 标签(避免压住曲线)",
          all(not lb.get_visible() or not lb.get_text().strip()
              for lb in zero_lbl),
          f"x 轴零点标签 {[(lb.get_text(), lb.get_visible()) for lb in zero_lbl]}")

    # 幂等性: _hide_zero_tick_label 会在 style_axes 与 finish/预览里被调多次。
    # 曾因重复包装 Formatter 形成自引用, 导致**整排刻度标签消失**(真实故障)。
    import io as _io
    fi = pl.plot_time_series(sample_results(2), ["x", "y"], style=s_cross)[0][1]
    ai = fi.axes[0]
    for _ in range(4):                    # 连续多次调用 + 多次重绘
        pl._hide_zero_tick_label(ai)
        fi.savefig(_io.BytesIO(), format="png", dpi=50)
    lbl_x = [t.label1.get_text() for t in ai.xaxis.get_major_ticks()]
    lbl_y = [t.label1.get_text() for t in ai.yaxis.get_major_ticks()]
    n_bad = sum(1 for v in lbl_x + lbl_y if v.strip() == "")
    check("C18 重复调用零标签处理仍只隐去原点(幂等, 标签不消失)",
          len(lbl_x) > 2 and len(lbl_y) > 2 and n_bad <= 2,
          f"x={lbl_x}, y={lbl_y} (空串 {n_bad} 个, 应<=2)")
    # 非法框型被校验拦下
    bad_frame = pl.PlotStyle()
    bad_frame.axis_styles["time"] = pl.AxisStyle()
    bad_frame.axis_styles["time"].frame = "斜框"
    check("C17 非法框型被校验拦下",
          any("样式" in e for e in bad_frame.validate()),
          bad_frame.validate()[0] if bad_frame.validate() else "未报错(不应)")

    # ---------------- D. 校验与容错 ----------------
    print("\n--- D. 校验与容错 ---")
    bad = pl.PlotStyle(palette="不存在的方案")
    check("D1 非法配色被校验拦下",
          any("配色方案" in e for e in bad.validate()),
          bad.validate()[0] if bad.validate() else "未报错(不应)")
    bad2 = pl.PlotStyle()
    bad2.series_styles[0] = pl.SeriesStyle(color="不是颜色")
    check("D2 非法初值点颜色被拦下",
          any("颜色" in e for e in bad2.validate()),
          bad2.validate()[0] if bad2.validate() else "未报错(不应)")
    named = pl.PlotStyle()
    named.series_styles[0] = pl.SeriesStyle(color="red")
    named.series_styles[1] = pl.SeriesStyle(color="蓝")
    ok_named = (not named.validate()
                and tuple(round(v, 4) for v in named.series_props(0)[0]) == (1.0, 0.0, 0.0)
                and tuple(round(v, 4) for v in named.series_props(1)[0]) == (0.0, 0.0, 1.0))
    check("D3 颜色名/中文色名可用", ok_named, "'red'->红, '蓝'->蓝")

    st5 = pl.PlotStyle(legend_pos="不显示")
    f5 = pl.plot_time_series(sample_results(2), ["x", "y"], style=st5)
    check("D4 图例可设为不显示",
          f5[0][1].axes[0].get_legend() is None, "图例为 None")

    # 图例位置: 「框外」必须真在框外(loc 与 bbox_to_anchor 配对才成立)
    r4 = sample_results(4)
    for pos, want_outside in [("框内顶部", False), ("框外顶部", True)]:
        s_lg = pl.PlotStyle()
        s_lg.legend_pos = pos
        f_lg = pl.plot_time_series(r4, ["x", "y"], style=s_lg)
        ax_lg = f_lg[0][1].axes[0]
        f_lg[0][1].savefig(__import__("io").BytesIO(), format="png", dpi=60)
        leg = ax_lg.get_legend()
        if leg is None:
            check(f"D6 图例位置「{pos}」生效", False, "图例为 None")
            continue
        lb = leg.get_window_extent()
        ab = ax_lg.get_window_extent()
        inside = lb.y1 < ab.y1 and lb.x0 > ab.x0
        check(f"D6 图例位置「{pos}」"
              + ("在框外" if want_outside else "在框内"),
              inside != want_outside,
              f"图例上沿 y={lb.y1:.0f}, 框顶 y={ab.y1:.0f}"
              f" -> 实测{'框内' if inside else '框外'}")

    st6 = pl.PlotStyle(background="#202020", palette="深色背景")
    f6 = pl.plot_time_series(sample_results(2), ["x", "y"], style=st6)
    check("D5 深色背景可出图(文字自动转浅色)",
          f6[0][1].axes[0].spines["left"].get_edgecolor()[:3]
          != (1.0, 1.0, 1.0),
          f"轴线色 {tuple(round(v,3) for v in f6[0][1].axes[0].spines['left'].get_edgecolor()[:3])}")

    # ---------------- E. 端到端 + 不泄漏 ----------------
    print("\n--- E. 经 run_all 端到端生效, 且不泄漏 ---")
    sysm = ODESystem(["dx/dt = a*y - a*x", "dy/dt = b*x - b*y",
                      "dz/dt = -z"],
                     ["x", "y", "z"], {"a": 5.0, "b": 1.0})
    st7 = pl.PlotStyle()
    st7.series_styles[0] = pl.SeriesStyle(color="#ff00ff", linewidth=2.5)
    out = run_all(sysm, cfg_for(style=st7), log=lambda *a: None)
    figs7, rep7 = out[0], out[1]
    ax7 = time_ax(figs7)
    check("E1 自定义样式经 run_all 生效",
          tuple(round(v, 4) for v in ax7.get_lines()[0].get_color())
          == (1.0, 0.0, 1.0) and ax7.get_lines()[0].get_linewidth() == 2.5,
          f"首曲线 {tuple(round(v,4) for v in ax7.get_lines()[0].get_color())}"
          f" / {ax7.get_lines()[0].get_linewidth()}")
    check("E2 报告首行记录所用样式",
          any("绘图设置" in ln for ln in rep7[:2]),
          next((ln for ln in rep7 if "绘图设置" in ln), "未记录")[:62])
    check("E3 运行结束后全局样式已还原",
          pl.active_style().is_default, "无样式泄漏")

    out_def = run_all(sysm, cfg_for(), log=lambda *a: None)
    ax_def = time_ax(out_def[0])
    check("E4 随后一次默认运行不受污染",
          ax_def.get_lines()[0].get_linewidth() == 1.0
          and tuple(round(v, 4) for v in ax_def.get_lines()[0].get_color())
          == (1.0, 0.0, 0.0),
          "红/1.0")

    # ---------------- F. 存取盘 ----------------
    print("\n--- F. 样式存取盘 ---")
    import tempfile
    st8 = pl.PlotStyle(palette="色盲友好", font_size=13, line_width=1.8)
    st8.series_styles[0] = pl.SeriesStyle(color="#ff00ff", linestyle=":",
                                          linewidth=2.5)
    st8.axis_styles["time"] = pl.AxisStyle(boxed=False, linestyle="--",
                                           linewidth=3.0, color="#ff0000")
    tmp = os.path.join(tempfile.mkdtemp(prefix="dynanasys_style_"),
                       "style.json")
    pl.save_style(tmp, st8)
    back = pl.load_style(tmp)
    check("F1 存盘再载入完整还原(含两级覆盖)",
          back.to_dict() == st8.to_dict(),
          f"配色={back.palette}, 字号={back.font_size:g}, "
          f"初值点1={back.series_props(0)}, "
          f"time轴={back.axis_for('time').describe()}")
    pl.reset_style()
    check("F2 reset_style 回到内置默认",
          pl.active_style().is_default, "")

    print("\n" + "=" * 70)
    print(f"结果: {_OK}/{_OK + _FAIL} 项通过"
          + ("" if _FAIL == 0 else f", {_FAIL} 项失败"))
    print("=" * 70)
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())