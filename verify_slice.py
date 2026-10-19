# -*- coding: utf-8 -*-
"""轨迹切片(只画时间区间)功能标定: python verify_slice.py

核心判据(必须用解析量, 不能"看着像"):
1. 切片后端点值 == 完整序列对应下标处的值(逐点精确相等);
2. 切片**不改变积分**: 切片首点==原序列同时间处的状态, 且≠初值
   —— 这条最关键, 它证明"只改画什么、不改算什么";
3. 边界/容错: t0>t1 自动交换, 越界夹取, None 不切片;
4. 时序图 x 轴与所选区间**同步**(两端都收缩, 不留空白段);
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


EQS = ["dx/dt = a*y*z", "dy/dt = b*(x-y) + c*x*z", "dz/dt = d*(1-x*y)"]
PARS = {"a": 5.0, "b": 1.0, "c": 3.0, "d": 1.4}


def _sys():
    return ODESystem(EQS, ["x", "y", "z"], PARS)


def _full():
    s = _sys()
    t, traj = engine.simulate(s, [0.95, 0.95, 0.0], 50.0, n_points=5000, dt=0.01)
    return (t, traj), [(t, traj, "L1")]


def _exact_slice():
    """1. 切片端点与原序列对应下标精确相等"""
    (t, traj), res = _full()
    t0, t1 = 12.34, 37.77
    a, b = engine.time_to_index(t, t0, t1)
    out = engine.slice_results(res, t0, t1)[0]
    t2, traj2 = out[0], out[1]
    if traj2.shape[1] != b - a + 1:
        raise AssertionError(f"切片点数 {traj2.shape[1]} != {b-a+1}")
    if not np.array_equal(traj2[:, 0], traj[:, a]):
        raise AssertionError("切片起点与原序列不符")
    if not np.array_equal(traj2[:, -1], traj[:, b]):
        raise AssertionError("切片终点与原序列不符")
    if not np.array_equal(t2, t[a:b + 1]):
        raise AssertionError("时间轴切片不符")
    if t2[0] < t0 - 1e-12 or t2[-1] > t1 + 1e-12:
        raise AssertionError(f"切片时间越界: [{t2[0]}, {t2[-1]}] 不应超出 [{t0},{t1}]")
    return (f"t=[{t0},{t1}] -> 第{a}~{b}项共{traj2.shape[1]}点, "
            f"端点逐点精确相等, 时间范围 [{t2[0]:g},{t2[-1]:g}]")


def _no_side_effect():
    """2. 关键判据: 切片不改变积分本身

    判据A(定步长 RK4 的确定性): 同一初值、同一步长 dt 下, t_end=120 与
    t_end=50 的前 25 单位时间轨迹必须**逐点完全相等**(定步长与 t_end 无关)。
    判据B: 切片后起点仍是初值 —— 若误把切片当作积分起点, 这里会暴露。
    """
    s = _sys()
    ic = [0.95, 0.95, 0.0]
    t_short, tr_short = engine.simulate(s, ic, 50.0, n_points=5000, dt=0.01)
    t_long, tr_long = engine.simulate(s, ic, 120.0, n_points=12000, dt=0.01)
    # 两者步长相同 -> 索引直接可比; 用 min 取公共长度, 避开 searchsorted
    # 在 t=25.0 边界上的 ±1 舍入差异(5000*0.01 与 2500*0.01 的累积浮点误差)
    n_short = int(np.sum(t_short <= 25.0 + 1e-9))
    n_long = int(np.sum(t_long <= 25.0 + 1e-9))
    n_cmp = min(n_short, n_long)
    if n_cmp < 1000:
        raise AssertionError(f"对齐后可比较点数过少: {n_cmp}")
    err = float(np.max(np.abs(tr_short[:, :n_cmp] - tr_long[:, :n_cmp])))
    if err != 0.0:
        raise AssertionError(f"同 dt 不同 t_end 的轨迹应逐点相等, 实得 max diff {err:.2e}")
    # 判据B: 切片后的首点等于**原序列同一索引**处的状态(而非初值)。
    # 初值在第 0 项; 切到第 1000 项时首点应为 t=10 处的轨迹状态。
    # 若实现误把切片当作积分起点(即重新从初值积分), 首点会变成初值 -> 暴露。
    res = [(t_short, tr_short, "L1")]
    ka, _ = engine.time_to_index(t_short, 10.0, 20.0)
    sl = engine.slice_results(res, 10.0, 20.0)[0]
    d_same = float(np.abs(sl[1][:, 0] - tr_short[:, ka]).max())
    if d_same != 0.0:
        raise AssertionError(f"切片首点与原序列第 {ka} 项不符(差 {d_same:.2e})")
    d_ic = float(np.abs(sl[1][:, 0] - np.asarray(ic)).max())
    if d_ic < 1e-6:
        raise AssertionError("切片首点等于初值, 说明被误当作积分起点")
    return (f"t_end=50 与 120 的前 25 单位时间逐点相同(max diff {err:.1e}); "
            f"切片首点==原第{ka}项(差 {d_same:.1e}), "
            f"且确实≠初值(差 {d_ic:.3f}, 证明未重新积分)")


def _edges():
    """3. 边界与容错"""
    (t, traj), res = _full()
    n = traj.shape[1]
    T = float(t[-1])
    cases = []
    # t0>t1 自动交换
    a = engine.slice_results(res, 30.0, 10.0)[0]
    b = engine.slice_results(res, 10.0, 30.0)[0]
    if not np.array_equal(a[1], b[1]):
        raise AssertionError("t0>t1 未自动交换")
    cases.append("t0>t1交换")
    # 越界夹取
    ov = engine.slice_results(res, -10 ** 6, 10 ** 6)[0]
    if ov[1].shape[1] != n:
        raise AssertionError(f"越界未夹取, 得 {ov[1].shape[1]} 应为 {n}")
    cases.append("越界夹取")
    # 区间完全在轨迹之外 -> 取最近单点而非空数组
    oob = engine.slice_results(res, T + 100.0, T + 200.0)[0]
    if oob[1].shape[1] != 1:
        raise AssertionError(f"越界区间应退化为单点, 得 {oob[1].shape[1]} 点")
    cases.append("界外退化为1点")
    # None 不切片
    nn = engine.slice_results(res, None, None)
    if nn[0][1].shape[1] != n:
        raise AssertionError("None 应返回完整序列")
    cases.append("None=全程")
    # 单边: 只给 t0 (跳过瞬态)
    only0 = engine.slice_results(res, 25.0, None)[0]
    if only0[0][0] < 25.0 - 1e-9:
        raise AssertionError("只给 t0 时起点早于 t0")
    cases.append(f"单边t0=25→起点t={only0[0][0]:g}")
    # 单边: 只给 t1
    only1 = engine.slice_results(res, None, 25.0)[0]
    if only1[0][-1] > 25.0 + 1e-9:
        raise AssertionError("只给 t1 时终点晚于 t1")
    cases.append(f"单边t1=25→终点t={only1[0][-1]:g}")
    return f"{n} 点(t_end={T:g}): " + ", ".join(cases)


def _axis_range():
    """4. 时序图 x 轴与所选切片区间**同步**(两端都收缩, 不留空白)

    用户 2026-10-12 实机反馈: 积分 300、只画 [100,200] 时数据确实从 100 起,
    但坐标轴仍从 0 起, [0,100) 留成一段空白。要求坐标轴同步到 [100,200]。
    故下限必须跟随切片起点, 而不只是上限收缩。

    且轴范围取**用户填的时间值**而非采样点边界: 采样点常落在 100.015 /
    199.985 这类位置, 用它定轴会让 100 与 200 两个刻度都落在线外。
    """
    s = _sys()
    t0v, t1v, t_full = 10.0, 20.0, 50.0
    cfg = runner.AnalysisConfig(
        ic_list=[[0.95, 0.95, 0.0]], t_end=t_full, n_points=5000,
        do_time=True, do_phase2d=False, do_phase3d=False,
        plot_t0=t0v, plot_t1=t1v, save=False)
    figs, rep, _ = runner.run_all(s, cfg, log=lambda *a, **k: None)
    ax = figs[0][1].axes[0]
    x0, x1 = ax.get_xlim()
    if x0 <= 1e-9:
        raise AssertionError(f"x 轴下限仍为 {x0:.3f}, 未跟随切片起点")
    if abs(x0 - t0v) > 1e-9 or abs(x1 - t1v) > 1e-9:
        raise AssertionError(
            f"x 轴 [{x0:.6f},{x1:.6f}] 与所选切片 [{t0v:g},{t1v:g}] 不一致")
    # 刻度里应当出现切片两端(100/200 类的整值刻度), 否则读数不便
    ticks = ax.get_xticks()
    if not any(abs(t - t0v) < 1e-9 for t in ticks):
        raise AssertionError(f"x 刻度 {list(ticks)} 缺少切片起点 {t0v:g}")
    if not any(abs(t - t1v) < 1e-9 for t in ticks):
        raise AssertionError(f"x 刻度 {list(ticks)} 缺少切片终点 {t1v:g}")
    msg = [l for l in rep if "轨迹切片" in l]
    if not msg:
        raise AssertionError("报告中缺少轨迹切片说明")
    if "同步收缩" not in "".join(msg):
        raise AssertionError("报告未说明坐标轴同步")
    return (f"x∈[{x0:g},{x1:g}] 与切片 [{t0v:g},{t1v:g}] 逐值一致, "
            f"刻度含两端(全程 0~{t_full:g}, 无空白段)")


def _axis_range_open_left():
    """4b. 只填起点(跳过瞬态)时, x 轴下限同样跟随起点, 上限=积分终点"""
    s = _sys()
    t0v, t_full = 25.0, 50.0
    cfg = runner.AnalysisConfig(
        ic_list=[[0.95, 0.95, 0.0]], t_end=t_full, n_points=5000,
        do_time=True, do_phase2d=False, do_phase3d=False,
        plot_t0=t0v, plot_t1=None, save=False)
    figs, _rep, _ = runner.run_all(s, cfg, log=lambda *a, **k: None)
    x0, x1 = figs[0][1].axes[0].get_xlim()
    if abs(x0 - t0v) > 1e-9:
        raise AssertionError(f"只填起点时 x 轴下限 {x0:.6f} != {t0v:g}")
    if abs(x1 - t_full) > 1e-9:
        raise AssertionError(f"只填起点时 x 轴上限 {x1:.6f} != 积分终点 {t_full:g}")
    return f"只给 t0={t0v:g} -> x∈[{x0:g},{x1:g}] (下限跟随起点)"


def _axis_range_clamped():
    """4c. 所选区间越出积分范围时, 轴范围夹到积分区间内(不画无数据的区域)"""
    s = _sys()
    t_full = 50.0
    cfg = runner.AnalysisConfig(
        ic_list=[[0.95, 0.95, 0.0]], t_end=t_full, n_points=5000,
        do_time=True, do_phase2d=False, do_phase3d=False,
        plot_t0=10.0, plot_t1=500.0, save=False)
    figs, _rep, _ = runner.run_all(s, cfg, log=lambda *a, **k: None)
    x0, x1 = figs[0][1].axes[0].get_xlim()
    if abs(x0 - 10.0) > 1e-9 or abs(x1 - t_full) > 1e-9:
        raise AssertionError(
            f"越界区间未夹取: x∈[{x0:.4f},{x1:.4f}] 应为 [10,{t_full:g}]")
    # 区间完全在轨迹之外 -> 退化为单点, 此时退回旧口径 0..t1(零宽度轴不可用)
    cfg2 = runner.AnalysisConfig(
        ic_list=[[0.95, 0.95, 0.0]], t_end=t_full, n_points=5000,
        do_time=True, do_phase2d=False, do_phase3d=False,
        plot_t0=900.0, plot_t1=910.0, save=False)
    f2, _r2, _ = runner.run_all(s, cfg2, log=lambda *a, **k: None)
    y0, y1 = f2[0][1].axes[0].get_xlim()
    if not (y1 > y0):
        raise AssertionError(f"退化区间不应产生零宽度轴: [{y0},{y1}]")
    return f"t1=500 越界夹到 {x1:g}; 整体越界退化为单点时不产生零宽度轴"


def _no_slice_regression():
    """5. 不切片时行为与旧版完全一致(回归)"""
    s = _sys()
    cfg = runner.AnalysisConfig(
        ic_list=[[0.95, 0.95, 0.0]], t_end=30.0, n_points=3000,
        do_time=True, do_phase2d=True, do_phase3d=True, save=False)
    figs, rep, _ = runner.run_all(s, cfg, log=lambda *a, **k: None)
    if any("轨迹切片" in l for l in rep):
        raise AssertionError("未设切片却出现了切片报告")
    ax = figs[0][1].axes[0]
    x0, x1 = ax.get_xlim()
    if abs(x1 - 30.0) > 1e-9:
        raise AssertionError(f"未切片时 x 轴上限应为 30, 实得 {x1}")
    return f"3 类轨迹图共 {len(figs)} 张, x 轴 0~{x1:g} 与旧版一致"


# ======================================================================
# 坐标轴同步标定
# ======================================================================
def _axes_shared():
    """同批相图/三维投影必须共享坐标范围(否则三个投影无法目视对比)"""
    s = _sys()
    cfg = runner.AnalysisConfig(
        ic_list=[[0.95, 0.95, 0.0]], t_end=30.0, n_points=3000,
        do_time=False, do_phase2d=True, do_phase3d=True,
        share_limits="same", save=False)
    figs, rep, _ = runner.run_all(s, cfg, log=lambda *a, **k: None)
    ph = [(n, f) for n, f in figs if n.startswith("相图")]
    if len(ph) < 3:
        raise AssertionError(f"应有 3 张相图, 实得 {len(ph)}")
    xl = [f.axes[0].get_xlim() for _n, f in ph]
    yl = [f.axes[0].get_ylim() for _n, f in ph]
    # 'same'策略: 全部相同
    for a, b in zip(xl, xl[1:]):
        if not np.allclose(a, b):
            raise AssertionError(f"相图 x 轴范围不一致: {xl}")
    for a, b in zip(yl, yl[1:]):
        if not np.allclose(a, b):
            raise AssertionError(f"相图 y 轴范围不一致: {yl}")
    # 三维投影
    p3 = [(n, f) for n, f in figs if n.startswith("三维相图")]
    zl = [f.axes[0].get_zlim() for _n, f in p3]
    for a, b in zip(zl, zl[1:]):
        if not np.allclose(a, b):
            raise AssertionError(f"三维相图 z 轴范围不一致: {zl}")
    return (f"{len(ph)} 张相图共享 x={xl[0][0]:.3f}~{xl[0][1]:.3f}, "
            f"y={yl[0][0]:.3f}~{yl[0][1]:.3f}; {len(p3)} 张三维投影 z 轴同步")


def _axes_sync_with_slice():
    """关键判据: 切片后相图坐标轴范围应按**切片后的数据**重算

    做法: 同系统跑两次(不切片 vs 切前段), 断言两者范围不同 —— 若范围没跟随
    切片数据, 说明仍在用切片前的极值定标(这正是"坐标轴没跟上"的症状)。
    """
    s = _sys()
    c1 = runner.AnalysisConfig(
        ic_list=[[0.95, 0.95, 0.0]], t_end=60.0, n_points=6000,
        do_time=False, do_phase2d=True, do_phase3d=False,
        share_limits="same", save=False)
    f1, _r1, _ = runner.run_all(s, c1, log=lambda *a, **k: None)
    c2 = runner.AnalysisConfig(
        ic_list=[[0.95, 0.95, 0.0]], t_end=60.0, n_points=6000,
        do_time=False, do_phase2d=True, do_phase3d=False,
        share_limits="same", plot_t0=40.0, plot_t1=60.0, save=False)
    f2, r2, _ = runner.run_all(s, c2, log=lambda *a, **k: None)
    a = [f.axes[0].get_xlim() for n, f in f1 if n.startswith("相图")][0]
    b = [f.axes[0].get_xlim() for n, f in f2 if n.startswith("相图")][0]
    if np.allclose(a, b):
        raise AssertionError(
            f"切片后相图 x 轴范围未变化({a[0]:.3f}~{a[1]:.3f}), "
            "坐标轴没有跟随切片后的数据重算")
    if not any("轨迹切片" in l for l in r2):
        raise AssertionError("报告中缺少切片记录")
    return (f"全程 x={a[0]:.2f}~{a[1]:.2f} -> 切 t∈[40,60] 后 x={b[0]:.2f}~{b[1]:.2f}")


def _axes_default_auto():
    """默认策略必须是"各自自适应"(用户 20:30 明确要求: 同尺度会使图形比例失调)"""
    s = _sys()
    cfg = runner.AnalysisConfig(
        ic_list=[[0.95, 0.95, 0.0]], t_end=30.0, n_points=3000,
        do_time=False, do_phase2d=True, do_phase3d=True, save=False)
    if cfg.share_limits is not None:
        raise AssertionError(f"默认策略应为 None(各自自适应), 实为 {cfg.share_limits!r}")
    figs, _rep, _ = runner.run_all(s, cfg, log=lambda *a, **k: None)
    ph = [(n, f) for n, f in figs if n.startswith("相图")]
    xl = [f.axes[0].get_xlim() for _n, f in ph]
    # 三张相图应当各不相同(各自按数据定标)
    if all(np.allclose(xl[0], b) for b in xl[1:]):
        raise AssertionError(f"三张相图 x 轴范围完全相同, 说明不是各自自适应: {xl}")
    return f"默认=各自自适应, 三张相图 x 范围各异: {[tuple(round(v,2) for v in a) for a in xl]}"


def _axes_per_var():
    """per_var 策略: 以 x 为横轴的图共用 x 范围"""
    s = _sys()
    res = [(t, tr, "L") for t, tr in [engine.simulate(
        s, [0.95, 0.95, 0.0], 30.0, n_points=3000)]]
    figs = plotting.plot_phase_2d(res, ["x", "y", "z"], share_limits="per_var")
    xl = {}
    for (name, f) in figs:
        key = name.split()[-1].split("-")[0]
        xl.setdefault(key, set()).add(
            tuple(np.round(f.axes[0].get_xlim(), 6)))
    for k, v in xl.items():
        if len(v) != 1:
            raise AssertionError(f"横轴为 {k} 的图 x 范围不统一: {v}")
    return f"per_var: {len(figs)} 张相图按变量定标, 各变量横轴范围统一"


if __name__ == "__main__":
    print("=" * 70)
    print("轨迹切片 + 坐标轴同步 标定")
    print("=" * 70)
    CHECKS = [
        ("切片端点精确性", _exact_slice),
        ("不改变积分本身", _no_side_effect),
        ("边界与容错", _edges),
        ("时序图 x 轴与切片同步", _axis_range),
        ("只填起点时 x 轴下限同步", _axis_range_open_left),
        ("越界切片时轴范围夹取", _axis_range_clamped),
        ("不切片时回归一致", _no_slice_regression),
        ("相图/三维投影共享坐标范围", _axes_shared),
        ("坐标轴跟随切片数据重算", _axes_sync_with_slice),
        ("per_var 按变量定标", _axes_per_var),
        ("默认为各自自适应(用户要求)", _axes_default_auto),
    ]
    for _nm, _fn in CHECKS:
        check(_nm, _fn)
    print("-" * 70)
    print(f"结果: {len(CHECKS) - len(FAILS)}/{len(CHECKS)} 通过"
          + (f"; 失败: {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)
