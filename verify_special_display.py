# -*- coding: utf-8 -*-
"""「特殊设置」页签功能标定: python verify_special_display.py

覆盖 v2.20.0 新增的"逐初值点独立显示窗 + 初值来源 + 标记形状":

1. engine.slice_results_each: 逐轨迹独立切片, 端点值与原序列**逐点精确相等**;
2. 边界/容错: 越界夹取, t0>t1 自动交换, 单边窗口, None=不切片;
3. engine.estimate_period: 解析正弦的周期误差 < 5%; **带噪声**时仍 < 15%
   (随机系统 SDE 必需); 单调信号返回 None;
4. engine.crossing_period: 相邻同向穿越的间隔 = 周期(事件型估计);
5. engine.detect_convergence: 收敛到极限环的时刻可被检出, 且早于记录末端;
6. runner._apply_ic_windows: 四种停止方式分别给出预期窗口;
7. **复选框门控**: 未勾选(use=False)的行完全不受影响(保持原先默认行为);
8. 端到端: 4 组初值各设各的窗口 -> 报告逐条记录, 相图 4 条线**长度各不相同**
   (这正是"多周期重叠把线型遮住"的根因被消除的证据);
9. 标记形状/大小/间隔真正落到 matplotlib 的 Line2D 上; 选「无」时**确实不画**
   (用的是 matplotlib 显式哨兵 "None", 而非 Python 的 None);
10. 不设窗口时行为与旧版完全一致(回归); 全局窗与逐初值窗可叠加(逐点优先)。

判据都用解析量或逐点比较, 不做"看着像"的目视判断。
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dynanasys import engine, plotting, runner
from dynanasys.parser import ODESystem

FAILS = []


def check(name, fn):
    try:
        detail = fn()
        print(f"[OK]   {name} -> {detail}")
    except Exception as exc:
        FAILS.append(name)
        print(f"[FAIL] {name} -> {type(exc).__name__}: {exc}")


# 用户的 Duffing 型系统(守恒: a1=d1 -> 无阻尼, 闭轨即周期轨, 周期随振幅变)
DUFF = ["dx/dt = y - a*x", "dy/dt = b*x + d*y - c*x^3"]
DUFF_PARS = {"a": 0.5, "b": 1.0, "c": 0.85, "d": 0.5}
# 简谐: 周期解析已知 = 2*pi
OSC = ["dx/dt = y", "dy/dt = -x"]
OSC_PARS = {}

IC4 = [[0.0, 1.0], [0.5, 0.5], [-0.5, -0.5], [0.0, 1.2]]


def _duff():
    return ODESystem(DUFF, ["x", "y"], DUFF_PARS)


def _osc():
    return ODESystem(OSC, ["x", "y"], OSC_PARS)


def _spec(use=True, t0=None, t1=None, stop="无", n=None,
          eps=0.01, level=None):
    """构造一条「特殊设置」行的设置 dict"""
    return {"use": use, "t0": t0, "t1": t1, "stop": stop, "n": n,
            "eps": eps, "level": level}


# ======================================================================
# 1. 逐轨迹独立切片
# ======================================================================
def _slice_each_exact():
    """每条轨迹按自己的窗口切, 端点与原序列对应下标**逐点精确相等**"""
    s = _duff()
    res = []
    for ic in IC4:
        t, tr = engine.simulate(s, ic, 60.0, n_points=6000, dt=0.01)
        res.append((t, tr, "L"))
    windows = [(0.0, 10.0), (20.0, 35.0), (5.0, 5.0), (None, None)]
    out = engine.slice_results_each(res, windows)
    for k, (t, tr, _lab) in enumerate(res):
        t0, t1 = windows[k]
        if t0 is None and t1 is None:
            a, b = 0, len(t) - 1          # None 窗口 = 全程
        else:
            a, b = engine.time_to_index(t, t0, t1)
        t2, tr2 = out[k][0], out[k][1]
        if tr2.shape[1] != b - a + 1:
            raise AssertionError(f"第{k+1}条切片点数 {tr2.shape[1]} != {b-a+1}")
        if not np.array_equal(tr2[:, 0], tr[:, a]):
            raise AssertionError(f"第{k+1}条切片起点与原序列不符")
        if not np.array_equal(tr2[:, -1], tr[:, b]):
            raise AssertionError(f"第{k+1}条切片终点与原序列不符")
        if not np.array_equal(t2, t[a:b + 1]):
            raise AssertionError(f"第{k+1}条时间轴切片不符")
    return (f"4 条各按自己的窗切, 端点逐点精确相等; "
            f"点数分别为 {[out[k][1].shape[1] for k in range(4)]}")


def _slice_each_edges():
    """边界与容错"""
    s = _osc()
    t, tr = engine.simulate(s, [1.0, 0.0], 50.0, n_points=5000, dt=0.01)
    res = [(t, tr, "L")]
    n = tr.shape[1]
    cases = []
    if engine.slice_results_each(res, [None])[0][1].shape[1] != n:
        raise AssertionError("None 元素应原样保留")
    cases.append("None=全程")
    ov = engine.slice_results_each(res, [(-1e6, 1e6)])[0]
    if ov[1].shape[1] != n:
        raise AssertionError(f"越界未夹取, 得 {ov[1].shape[1]}")
    cases.append("越界夹取")
    a = engine.slice_results_each(res, [(30.0, 10.0)])[0]
    b = engine.slice_results_each(res, [(10.0, 30.0)])[0]
    if not np.array_equal(a[1], b[1]):
        raise AssertionError("t0>t1 未自动交换")
    cases.append("t0>t1交换")
    only0 = engine.slice_results_each(res, [(25.0, None)])[0]
    if only0[0][0] < 25.0 - 1e-9:
        raise AssertionError("只给 t0 时起点早于 t0")
    only1 = engine.slice_results_each(res, [(None, 25.0)])[0]
    if only1[0][-1] > 25.0 + 1e-9:
        raise AssertionError("只给 t1 时终点晚于 t1")
    cases.append("单边正常")
    oob = engine.slice_results_each(res, [(1e6, 2e6)])[0]
    if oob[1].shape[1] != 1:
        raise AssertionError(f"界外应退化为 1 点, 得 {oob[1].shape[1]}")
    cases.append("界外退化1点")
    if engine.slice_results_each(res, [])[0][1].shape[1] != n:
        raise AssertionError("空 windows 应原样返回")
    cases.append("空表=全程")
    return f"{n} 点: " + ", ".join(cases)


# ======================================================================
# 2. 周期估计
# ======================================================================
def _period_exact():
    """解析正弦: 周期估计误差 < 5%"""
    s = _osc()
    t, tr = engine.simulate(s, [1.0, 0.0], 120.0, n_points=12000, dt=0.01)
    T = engine.estimate_period(t, tr, 0)
    if T is None:
        raise AssertionError("简谐轨迹应能估出周期")
    true = 2.0 * np.pi
    err = abs(T - true) / true
    if err > 0.05:
        raise AssertionError(f"周期估计误差 {err:.2%} 过大 (估得 {T:.4f}, 真值 {true:.4f})")
    return f"估得 T={T:.4f}, 真值 {true:.4f}, 误差 {err:.2%}"


def _period_noisy():
    """带噪声的轨迹(随机系统 SDE 的情形): 误差仍 < 15%"""
    s = _osc()
    t, tr = engine.simulate(s, [1.0, 0.0], 120.0, n_points=12000, dt=0.01)
    rng = np.random.default_rng(20261027)
    noisy = tr + rng.normal(0.0, 0.15, size=tr.shape)
    T = engine.estimate_period(t, noisy, 0)
    if T is None:
        raise AssertionError("带噪声的简谐轨迹应仍能估出周期")
    true = 2.0 * np.pi
    err = abs(T - true) / true
    if err > 0.15:
        raise AssertionError(f"带噪声时周期误差 {err:.2%} 过大 (估得 {T:.4f})")
    return f"加噪 σ=0.15 后估得 T={T:.4f}, 误差 {err:.2%}"


def _period_fail():
    """单调信号: 没有振荡 -> None (不瞎猜)"""
    t = np.linspace(0.0, 10.0, 1000)
    y = np.linspace(0.0, 5.0, 1000)
    if engine.estimate_period(t, y[None, :], 0) is not None:
        raise AssertionError("单调信号不应估出周期")
    if engine.estimate_period(t[:4], y[None, :4], 0) is not None:
        raise AssertionError("点数过少不应估出周期")
    return "单调信号与点数不足均返回 None"


def _crossing_period():
    """相邻同向穿越的间隔 = 周期(事件型估计)"""
    s = _osc()
    t, tr = engine.simulate(s, [1.0, 0.0], 120.0, n_points=12000, dt=0.01)
    T = engine.crossing_period(t, tr[0])
    if T is None:
        raise AssertionError("简谐轨迹应能用穿越法估出周期")
    true = 2.0 * np.pi
    err = abs(T - true) / true
    if err > 0.05:
        raise AssertionError(f"穿越法周期误差 {err:.2%} 过大 (估得 {T:.4f})")
    # 指定电平也应给出同一周期
    T2 = engine.crossing_period(t, tr[0], level=0.0)
    if T2 is None or abs(T2 - T) / T > 0.05:
        raise AssertionError(f"指定电平结果 {T2} 与默认电平 {T} 不一致")
    return f"估得 T={T:.4f}(真值 {true:.4f}, 误差 {err:.2%}); 指定电平 T={T2:.4f}"


def _detect_convergence():
    """收敛时刻可被检出, 且早于记录末端"""
    # 阻尼振子: 前段振幅衰减, 后段稳定
    sysd = ODESystem(["dx/dt = y", "dy/dt = -x - 0.5*y"],
                      ["x", "y"], {})
    t, tr = engine.simulate(sysd, [1.0, 0.0], 200.0, n_points=20000, dt=0.01)
    tc = engine.detect_convergence(t, tr[0], tol=0.01)
    if tc is None:
        raise AssertionError("阻尼振子应收敛")
    if tc >= float(t[-1]) - 1e-6:
        raise AssertionError(f"收敛时刻 {tc:.2f} 不应等于记录末端 {t[-1]:.2f}")
    if tc < 1.0:
        raise AssertionError(f"收敛时刻 {tc:.2f} 过早(振幅尚未衰减)")
    # 未收敛的简谐系统(振幅恒定)也应被判为"一开始就稳定"
    t2, tr2 = engine.simulate(_osc(), [1.0, 0.0], 60.0, n_points=6000, dt=0.01)
    tc2 = engine.detect_convergence(t2, tr2[0], tol=0.01)
    if tc2 is None or tc2 > 1e-6:
        raise AssertionError(f"等幅简谐应判为起始即稳定, 实得 {tc2}")
    return f"阻尼振子收敛于 t={tc:.2f}(记录 200); 等幅简谐 t={tc2:.3f}"


# ======================================================================
# 3. 停止方式
# ======================================================================
def _stop_modes():
    """四种停止方式各自给出预期窗口"""
    s = _osc()
    res = []
    for ic in IC4:
        t, tr = engine.simulate(s, ic, 120.0, n_points=12000, dt=0.01)
        res.append((t, tr, "L"))
    T = engine.estimate_period(res[0][0], res[0][1], 0)
    true = 2.0 * np.pi
    out = {}

    # (a) 停止方式「无」/「固定时间终点」-> 用时间区间的起止
    for mode in ("无", "固定时间终点"):
        out[mode] = runner._apply_ic_windows(
            res, [_spec(stop=mode, t0=5.0, t1=25.0)])[1][0][1]
        if out[mode] != (5.0, 25.0):
            raise AssertionError(
                f"停止方式「{mode}」的窗口应为 (5,25), 实得 {out[mode]}")

    # (a2) 停止方式优先: 选了具体停止规则时, 时间区间的终点被忽略
    out["优先"] = runner._apply_ic_windows(
        res, [_spec(stop="按周期数", t0=5.0, t1=25.0, n=1.0)])[1][0][1]
    T0 = engine.estimate_period(res[0][0], res[0][1], 0)
    want = 5.0 + 1.0 * T0
    if out["优先"] is None or abs(out["优先"][1] - want) > 0.05 * want:
        raise AssertionError(
            f"停止方式优先: 选了「按周期数」后终点应为 起点+1周期={want:.3f}"
            f"(时间区间给的 25 应被忽略), 实得 {out['优先']}")
    if abs(out["优先"][0] - 5.0) > 1e-9:
        raise AssertionError("起点仍应生效(用于跳过瞬态)")

    # (b) 按周期数
    _r, notes = runner._apply_ic_windows(
        res, [_spec(stop="按周期数", n=3.0)])
    win = notes[0][1]
    if win is None or win[1] is None:
        raise AssertionError("按周期数未给出窗口")
    want = 3.0 * T
    got = win[1] - float(res[0][0][0])
    if abs(got - want) / want > 0.05:
        raise AssertionError(f"按周期数窗口长 {got:.3f} 应≈3×{T:.3f}={want:.3f}")
    out["周期"] = (win, round(want, 3))

    # (c) 相邻穿越间隔
    _r, notes = runner._apply_ic_windows(
        res, [_spec(stop="相邻穿越间隔", n=2.0)])
    win = notes[0][1]
    T2 = engine.crossing_period(res[0][0], res[0][1][0])
    got = win[1] - float(res[0][0][0])
    if abs(got - 2.0 * T2) / (2.0 * T2) > 0.05:
        raise AssertionError(f"穿越间隔窗口长 {got:.3f} 应≈2×{T2:.3f}")
    out["穿越"] = (win, round(2.0 * T2, 3))

    # (d) 收敛即停
    sysd = ODESystem(["dx/dt = y", "dy/dt = -x - 0.5*y"], ["x", "y"], {})
    t, tr = engine.simulate(sysd, [1.0, 0.0], 200.0, n_points=20000, dt=0.01)
    resd = [(t, tr, "L")]
    _r, notes = runner._apply_ic_windows(
        resd, [_spec(stop="收敛即停", n=1.0)])
    win = notes[0][1]
    tc = engine.detect_convergence(t, tr[0], tol=0.01)
    if win is None or win[1] is None:
        raise AssertionError("收敛即停未给出窗口")
    if win[1] < tc - 1e-6:
        raise AssertionError(f"收敛即停窗口末端 {win[1]:.2f} 早于收敛时刻 {tc:.2f}")
    out["收敛"] = (win, round(tc, 2))
    return (f"「无」/「固定时间终点」→{out['无']}, 停止方式优先→终点{out['优先'][1]:.2f}"
            f"(忽略时间区间终点25), 按周期数 3 个→{out['周期'][1]}, "
            f"穿越间隔 2 个→{out['穿越'][1]}, 收敛即停→{out['收敛'][1]}")


def _use_gate():
    """复选框门控: 未勾选(use=False)的行完全不受影响"""
    s = _duff()
    res = []
    for ic in IC4:
        t, tr = engine.simulate(s, ic, 60.0, n_points=6000, dt=0.01)
        res.append((t, tr, "L"))
    specs = [_spec(use=False, t0=0.0, t1=5.0),
             _spec(use=True, t0=0.0, t1=5.0),
             _spec(use=False, stop="按周期数", n=1.0),
             _spec(use=True, stop="按周期数", n=1.0)]
    out, notes = runner._apply_ic_windows(res, specs)
    n_all = res[0][1].shape[1]
    if out[0][1].shape[1] != n_all:
        raise AssertionError(f"未勾选的第1条被改动了({out[0][1].shape[1]} != {n_all})")
    if out[2][1].shape[1] != n_all:
        raise AssertionError(f"未勾选的第3条被改动了({out[2][1].shape[1]} != {n_all})")
    if out[1][1].shape[1] >= n_all:
        raise AssertionError("勾选的第2条未被裁剪")
    if out[3][1].shape[1] >= n_all:
        raise AssertionError("勾选的第4条未被裁剪")
    if notes[0][1] is not None or notes[2][1] is not None:
        raise AssertionError("未勾选的行不应有窗口")
    return (f"未勾选 1/3 保持 {n_all} 点; 勾选 2/4 裁到 "
            f"{out[1][1].shape[1]}/{out[3][1].shape[1]} 点")


# ======================================================================
# 4. 端到端
# ======================================================================
def _end_to_end():
    """4 组初值各设各的窗口: 报告逐条记录, 相图 4 条线长度各不相同"""
    s = _duff()
    t_end = 300.0
    specs = [_spec(t0=0.0, t1=12.0), _spec(t0=0.0, t1=30.0),
             _spec(t0=0.0, t1=45.0), _spec(t0=0.0, t1=18.0)]
    cfg = runner.AnalysisConfig(
        ic_list=IC4, t_end=t_end, n_points=8000,
        do_time=True, do_phase2d=True, do_phase3d=False,
        plot_specs=specs, save=False)
    figs, rep, _ = runner.run_all(s, cfg, log=lambda *a, **k: None)
    marks = [l for l in rep if "逐初值显示" in l]
    if len(marks) != 4:
        raise AssertionError(f"报告应有 4 条逐初值显示记录, 实得 {len(marks)}")
    ph = [(n, f) for n, f in figs if n.startswith("相图")]
    if not ph:
        raise AssertionError("没有生成相图")
    ax = ph[0][1].axes[0]
    if len(ax.lines) != 4:
        raise AssertionError(f"相图应有 4 条曲线, 实得 {len(ax.lines)}")
    lens = [len(l.get_xdata()) for l in ax.lines]
    if len(set(lens)) != 4:
        raise AssertionError(f"4 条曲线的采样点数应各不相同, 实得 {lens}")
    # 时间范围要在**时序图**上核对(相图的 xdata 是状态量, 不是时间)
    tm = [(n, f) for n, f in figs if n.startswith("时序图")]
    if not tm:
        raise AssertionError("没有生成时序图")
    axl = tm[0][1].axes[0]
    for k, l in enumerate(axl.lines):
        xd = l.get_xdata()
        xend = float(xd[-1])
        want = specs[k]["t1"]
        step = float(xd[1] - xd[0]) if len(xd) > 1 else 1.0
        if xend > want + 1e-9:
            raise AssertionError(f"第{k+1}条末端 {xend:.4f} 超出其窗口 {want:g}")
        if want - xend > step * 1.5:
            raise AssertionError(
                f"第{k+1}条末端 {xend:.4f} 距窗口右端 {want:g} 差 {want-xend:.4f}, "
                f"超过一个采样步长 {step:.4f}")
    return (f"4 条曲线点数 {lens} 各不相同(未互相覆盖), 报告 4 条记录; "
            f"积分 {t_end:g} 缩短为各自窗口")


def _marker_applied():
    """标记形状/大小/间隔真正落到 Line2D 上(灰度印刷靠它区分曲线)"""
    s = _duff()
    st = plotting.PlotStyle()
    marks = ["o", "s", "^", "D"]
    for i, m in enumerate(marks):
        st.series_styles[i].marker = m
        st.series_styles[i].markersize = 5.0
        st.series_styles[i].markevery = 17
    plotting.set_style(st)
    try:
        res = []
        for ic in IC4:
            t, tr = engine.simulate(s, ic, 20.0, n_points=2000, dt=0.01)
            res.append((t, tr, "L"))
        figs = plotting.plot_phase_2d(res, ["x", "y"])
        ax = figs[0][1].axes[0]
        got = [l.get_marker() for l in ax.lines]
        if got != marks:
            raise AssertionError(f"标记形状未生效: {got} != {marks}")
        sizes = [l.get_markersize() for l in ax.lines]
        if any(abs(v - 5.0) > 1e-9 for v in sizes):
            raise AssertionError(f"标记大小未生效: {sizes}")
        evs = [l.get_markevery() for l in ax.lines]
        if any(v != 17 for v in evs):
            raise AssertionError(f"标记间隔未生效: {evs}")
    finally:
        plotting.set_style(plotting.PlotStyle())
    return f"4 条曲线标记 {got}, 大小 {sizes[0]:g}, 间隔 17"


def _no_marker_sentinel():
    """标记形状选「无」时**确实不画标记**

    ⚠️ 关键: matplotlib 里 marker=None 表示"用 rcParams 默认值"(全局
    「曲线标记点」开着就仍会画点), 只有字符串 "None" 才是显式关闭 ——
    matplotlib 自己就是这么约定的(axes/_base.py: "if marker is None:
    marker = 'None'")。

    判据用**渲染级证据**: 把图渲染成 SVG, 数 <use> 元素个数 —— 标记每个
    数据点画一个 <use>, 「无」应比实心圆少正好数据点数个。
    """
    import io
    import re
    if plotting.LINE_MARKERS.get("无") != "None":
        raise AssertionError(
            f"「无」必须映射到 matplotlib 哨兵 'None', 实为 "
            f"{plotting.LINE_MARKERS.get('无')!r}")

    def n_markers(fig):
        buf = io.StringIO()
        fig.savefig(buf, format="svg")
        return len(re.findall(r"<use ", buf.getvalue()))

    s = _duff()
    t, tr = engine.simulate(s, [0.0, 1.0], 20.0, n_points=2000, dt=0.01)

    def build(mk):
        st = plotting.PlotStyle()
        st.markers = True                  # 全局标记开关: 开着
        for i in range(4):
            st.series_styles[i].marker = mk
        plotting.set_style(st)
        try:
            figs = plotting.plot_phase_2d([(t, tr, "L")], ["x", "y"])
            return figs[0][1]
        finally:
            plotting.set_style(plotting.PlotStyle())

    fig_none = build(plotting.LINE_MARKERS["无"])
    fig_o = build("o")
    n_none, n_o = n_markers(fig_none), n_markers(fig_o)
    n_pts = tr.shape[1]
    if n_none >= n_o:
        raise AssertionError(
            f"「无」仍画了标记: SVG <use> 数 {n_none} 应小于实心圆 {n_o}")
    if n_o - n_none != n_pts:
        raise AssertionError(
            f"「无」与实心圆的标记数差应为数据点数 {n_pts}, 实得 {n_o - n_none}")
    mk = fig_none.axes[0].lines[0].get_marker()
    if mk != "None":
        raise AssertionError(f"Line2D 的标记应为 'None', 实为 {mk!r}")
    return (f"「无」->'None' 哨兵; 全局标记开关开着时 SVG <use> {n_none} "
            f"< 实心圆 {n_o}(差 {n_o - n_none} = 数据点数), 确实没画标记")


def _no_specs_regression():
    """不设逐初值窗口时行为与旧版完全一致(回归)"""
    s = _duff()
    cfg = runner.AnalysisConfig(
        ic_list=IC4, t_end=60.0, n_points=6000,
        do_time=True, do_phase2d=True, do_phase3d=False, save=False)
    figs, rep, _ = runner.run_all(s, cfg, log=lambda *a, **k: None)
    if any("逐初值显示" in l for l in rep):
        raise AssertionError("未设窗口却出现了逐初值显示报告")
    ph = [(n, f) for n, f in figs if n.startswith("相图")]
    ax = ph[0][1].axes[0]
    if len(ax.lines) != 4:
        raise AssertionError(f"相图应有 4 条曲线, 实得 {len(ax.lines)}")
    lens = set(len(l.get_xdata()) for l in ax.lines)
    if len(lens) != 1:
        raise AssertionError(f"未设窗口时各条长度应相同, 实得 {lens}")
    return f"4 条曲线点数均为 {lens.pop()}, 报告无逐初值显示记录(与旧版一致)"


def _global_plus_each():
    """全局窗与逐初值窗叠加: 逐初值窗优先(更窄的那段生效)"""
    s = _duff()
    cfg = runner.AnalysisConfig(
        ic_list=IC4, t_end=120.0, n_points=6000,
        do_time=True, do_phase2d=True, do_phase3d=False,
        plot_t0=10.0, plot_t1=100.0,
        plot_specs=[_spec(t0=20.0, t1=30.0), None, None, None], save=False)
    figs, rep, _ = runner.run_all(s, cfg, log=lambda *a, **k: None)
    ph = [(n, f) for n, f in figs if n.startswith("相图")]
    ax = ph[0][1].axes[0]
    tm = [(n, f) for n, f in figs if n.startswith("时序图")]
    axl = tm[0][1].axes[0]
    x0 = float(axl.lines[0].get_xdata()[0])
    x1 = float(axl.lines[0].get_xdata()[-1])
    if x0 < 20.0 - 1e-9 or x1 > 30.0 + 1e-9:
        raise AssertionError(f"第1条应按自己的窗口 [20,30], 实得 [{x0:.3f},{x1:.3f}]")
    x0b = float(axl.lines[1].get_xdata()[0])
    if abs(x0b - 10.0) > 1e-6:
        raise AssertionError(f"第2条应沿用全局窗起点 10, 实得 {x0b:.4f}")
    lens = [len(l.get_xdata()) for l in ax.lines]
    if not lens[0] < lens[1]:
        raise AssertionError(f"相图第1条点数 {lens[0]} 应少于第2条 {lens[1]}")
    return (f"第1条用自身窗[{x0:g},{x1:g}], 第2条沿用全局窗(起点{x0b:g}); "
            f"相图点数 {lens}")


if __name__ == "__main__":
    print("=" * 70)
    print("「特殊设置」逐初值点显示窗 + 停止方式 + 标记形状 标定")
    print("=" * 70)
    CHECKS = [
        ("逐轨迹独立切片(端点精确)", _slice_each_exact),
        ("逐轨迹切片边界与容错", _slice_each_edges),
        ("周期估计(解析正弦)", _period_exact),
        ("周期估计(带噪声, 随机系统必需)", _period_noisy),
        ("无振荡时返回 None", _period_fail),
        ("相邻穿越间隔估周期", _crossing_period),
        ("收敛时刻检测", _detect_convergence),
        ("四种停止方式", _stop_modes),
        ("复选框门控(未勾选不受影响)", _use_gate),
        ("端到端: 各初值各画各的", _end_to_end),
        ("标记形状/大小/间隔生效", _marker_applied),
        ("标记「无」= 显式不画", _no_marker_sentinel),
        ("不设窗口时零回归", _no_specs_regression),
        ("全局窗与逐初值窗叠加", _global_plus_each),
    ]
    for _nm, _fn in CHECKS:
        check(_nm, _fn)
    print("-" * 70)
    print(f"结果: {len(CHECKS) - len(FAILS)}/{len(CHECKS)} 通过"
          + (f"; 失败: {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)
