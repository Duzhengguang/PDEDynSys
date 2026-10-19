# -*- coding: utf-8 -*-
"""多初值分岔图的回归守护 (v1.3.7 起)

背景
----
原先 engine.bifurcation 只接受单个初值(run_gui 里 `ic_list[0]`, 其余静默丢弃),
无法回答"不同初始条件下是否落进同一吸引子"这一分岔分析的核心问题。

改造要点(v1.3.7)
-----------------
1. engine.bifurcation 新增 ic_multi: 网格化 —— 每组初值各扫一遍全参数区间,
   一次向量化算完, 结果按组切分返回(list)。单初值时返回一维数组, 与历史**逐点一致**。
2. plotting.plot_bifurcation 支持多序列叠加: 逐组 series_props 配色 + 图例;
   单初值不画图例(保持旧观感)。
3. runner 按组写报告, 组数 >4 提示改分面。

本守护锁定:
  - 单初值行为不变(返回 ndarray, 无图例)
  - 多初值网格化正确: 同吸引子 -> 曲线重合; 不同吸引子 -> 分裂
  - 边界: 1 组 / 空列表 / 退化初值 不崩溃
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")

from dynanasys import engine, plotting
from dynanasys.parser import ODESystem

_OK = 0
_FAIL = 0

# 测试系统: 用户实测的三维系统(注意第三式含 x*y 耦合)
EQS = ["a*y*z", "b*(x-y) + c*x*z", "d*(1-x*y)+p*z"]
PARAMS = {"a": 1.5, "b": 1.75, "c": 3.0, "d": 1.4, "p": 0.7}
# 稳态参量: 短积分够用, 守护跑得快
TT, TW, DT, NSTEP = 40.0, 120.0, 0.005, 10


def check(name, cond, detail=""):
    global _OK, _FAIL
    if cond:
        _OK += 1
        print(f"[OK]   {name}" + (f" -> {detail}" if detail else ""))
    else:
        _FAIL += 1
        print(f"[FAIL] {name}  -> {detail}")


def sys_a():
    return ODESystem(EQS, variables=["x", "y", "z"], params=dict(PARAMS))


def main():
    print("=" * 70)
    print("多初值分岔守护")
    print("=" * 70)

    # ---------- 1. 单初值行为必须不变 ----------
    s = sys_a()
    xs, ys, info = engine.bifurcation(s, "a", 0.5, 1.6, NSTEP,
                                      ic=[0.95, 0.95, 0.0],
                                      t_trans=TT, t_win=TW, dt=DT)
    check("单初值返回 ndarray(非 list)", isinstance(xs, np.ndarray),
          type(xs).__name__)
    check("单初值 ys 同为 ndarray", isinstance(ys, np.ndarray), type(ys).__name__)
    check("单初值 n_groups=1", info.get("n_groups") == 1, info.get("n_groups"))
    check("单初值 ic_groups 为 None", info.get("ic_groups") is None, "-")
    check("单初值有 y_range", "y_range" in info,
          str(tuple(round(v, 3) for v in info.get("y_range", (0, 0)))))
    check("单初值有截面点数", xs.size > 0, f"n_points={info['n_points']}")

    # 单初值 vs 显式传单元素 ic_multi -> 应完全一致
    xs2, ys2, info2 = engine.bifurcation(s, "a", 0.5, 1.6, NSTEP,
                                         ic=[0.95, 0.95, 0.0],
                                         t_trans=TT, t_win=TW, dt=DT,
                                         ic_multi=[[0.95, 0.95, 0.0]])
    check("ic_multi 传 1 组 -> 仍返回 ndarray",
          isinstance(xs2, np.ndarray), type(xs2).__name__)
    check("ic_multi 传 1 组 -> 数值与默认一致",
          xs2.size == xs.size and np.max(np.abs(ys2 - ys)) < 1e-12,
          f"maxdiff={np.max(np.abs(ys2 - ys)) if ys2.size == ys.size else 'size不同'}")

    # ---------- 2. 多初值网格化 ----------
    # 组1/组2 同在 (1,1,0) 吸引域; 组3 在 (-1,-1,0) 吸引域
    ics = [[0.95, 0.95, 0.0], [1.05, 1.05, 0.05], [-0.95, -0.95, 0.0]]
    s = sys_a()
    xs, ys, info = engine.bifurcation(s, "a", 0.5, 1.6, NSTEP, ic=ics[0],
                                      t_trans=TT, t_win=TW, dt=DT,
                                      ic_multi=ics)
    check("多初值返回 list", isinstance(xs, list), type(xs).__name__)
    check("组数=3", len(xs) == 3 and info.get("n_groups") == 3,
          f"len={len(xs)} info={info.get('n_groups')}")
    # 各组点数**不应相同**: 不同吸引子的截面穿越频率天然不同, 这是真实物理。
    # 这里只要求每组都有数据, 且参数覆盖区间一致。
    check("每组都有数据", all(v.size > 0 for v in xs),
          str([int(v.size) for v in xs]))
    spans = [(float(v.min()), float(v.max())) for v in xs if v.size]
    check("各组参数区间一致",
          len(spans) == 3 and all(abs(s[0] - spans[0][0]) < 1e-9
                                  and abs(s[1] - spans[0][1]) < 1e-9
                                  for s in spans),
          str([tuple(round(x, 3) for x in s) for s in spans]))
    check("ic_groups 已回传", info.get("ic_groups") is not None
          and len(info["ic_groups"]) == 3, "-")
    check("有 y_range_per_group", len(info.get("y_range_per_group", [])) == 3, "-")

    # 关键: 同吸引子重合 / 不同吸引子分裂
    # 组间点数不同, 须按参数值配对(共同参数上比较记录量), 不能直接相减
    def paired(Y1, Y2, X1, X2):
        common = np.intersect1d(np.round(X1, 12), np.round(X2, 12))
        if common.size == 0:
            return float("inf")
        m1 = {round(v, 12): y for v, y in zip(X1, Y1)}
        m2 = {round(v, 12): y for v, y in zip(X2, Y2)}
        return float(max(abs(m1[k] - m2[k]) for k in
                         (round(v, 12) for v in common)))

    same_dev = paired(ys[0], ys[1], xs[0], xs[1])
    diff_dev = paired(ys[0], ys[2], xs[0], xs[2])
    check("**核心** 同吸引子两曲线重合", same_dev < 0.02,
          f"配对最大偏差={same_dev:.2e}")
    check("**核心** 不同吸引子曲线分裂", diff_dev > 0.5,
          f"配对最大偏差={diff_dev:.2e}")
    check("分裂幅度显著大于重合", diff_dev > 20 * max(same_dev, 1e-9),
          f"{diff_dev:.3e} vs {same_dev:.3e}")

    # 组均值应落在各自吸引子附近。
    # 注意: a 扫到 1.6 时该系统已进入极限环(周期~2.88), x 在环上摆动,
    # 全区间均值会偏离吸引子值。故这里只取**稳定不动点区** a∈[0.5,0.9] 判定。
    xs_s, ys_s, _ = engine.bifurcation(
        sys_a(), "a", 0.5, 0.9, 6, ic=ics[0], t_trans=TT, t_win=TW, dt=DT,
        ic_multi=ics)
    m1, m3 = float(np.mean(ys_s[0])), float(np.mean(ys_s[2]))
    check("稳定区组1 均值≈+1 (吸引子 (1,1,0))", abs(m1 - 1.0) < 0.1, f"{m1:+.4f}")
    check("稳定区组3 均值≈-1 (吸引子 (-1,-1,0))", abs(m3 + 1.0) < 0.1, f"{m3:+.4f}")
    check("稳定区两组符号相反(确为不同吸引子)",
          m1 > 0.5 and m3 < -0.5, f"{m1:+.3f} / {m3:+.3f}")

    # ---------- 3. 绘图 ----------
    f = plotting.plot_bifurcation(xs, ys, "a", "x",
                                 group_labels=["IC1", "IC2", "IC3"])
    ax = f[0][1].axes[0]
    check("多初值出图: 3 条曲线", len(ax.lines) == 3, f"lines={len(ax.lines)}")
    check("多初值出图: 有图例", ax.get_legend() is not None, "-")
    check("多初值出图: 图例 3 项",
          ax.get_legend() is not None and len(ax.get_legend().get_texts()) == 3,
          str(len(ax.get_legend().get_texts())) if ax.get_legend() else "无")
    check("多初值出图: 标题含组数", "3 组初值" in f[0][0], f[0][0])

    # 单初值不画图例(保持旧观感)
    f1 = plotting.plot_bifurcation(xs2, ys2, "a", "x")
    ax1 = f1[0][1].axes[0]
    check("单初值出图: 1 条曲线", len(ax1.lines) == 1, f"lines={len(ax1.lines)}")
    check("单初值出图: **无图例**(旧行为)", ax1.get_legend() is None, "-")
    check("单初值出图: 标题不含组数", "组初值" not in f1[0][0], f1[0][0])

    # ---------- 4. 边界与退化 ----------
    s = sys_a()
    xe, ye, ie = engine.bifurcation(s, "a", 0.5, 1.2, 3, ic=[0.95, 0.95, 0.0],
                                    t_trans=20.0, t_win=40.0, dt=DT,
                                    ic_multi=[])
    check("ic_multi 空列表 -> 退回单初值", isinstance(xe, np.ndarray),
          f"type={type(xe).__name__}")

    s = sys_a()
    xd, yd, idd = engine.bifurcation(s, "a", 0.5, 1.2, 3, ic=[0.95, 0.95, 0.0],
                                     t_trans=20.0, t_win=40.0, dt=DT,
                                     ic_multi=[[0.95, 0.95]])   # 缺分量
    check("初值缺分量被补齐不崩溃", idd.get("n_groups") == 1,
          f"n_groups={idd.get('n_groups')}")

    # continuation 模式: 多初值应只取第一组并标记
    s = sys_a()
    xc, yc, ic_ = engine.bifurcation(s, "a", 0.5, 1.2, 3, ic=ics[0],
                                     t_trans=20.0, t_win=40.0, dt=DT,
                                     mode="continuation", ic_multi=ics)
    check("continuation 多初值仍返回 ndarray", isinstance(xc, np.ndarray),
          type(xc).__name__)
    check("continuation 标记丢弃组数",
          ic_.get("ic_groups_dropped") == 2,
          f"dropped={ic_.get('ic_groups_dropped')}")

    # ---------- 5. 多初值与"逐组单独跑"应一致 ----------
    s = sys_a()
    xm, ym, _ = engine.bifurcation(s, "a", 0.5, 1.2, 3, ic=ics[2],
                                   t_trans=30.0, t_win=80.0, dt=DT)
    s2 = sys_a()
    xg, yg, _ = engine.bifurcation(s2, "a", 0.5, 1.2, 3, ic=ics[0],
                                   t_trans=30.0, t_win=80.0, dt=DT,
                                   ic_multi=ics)
    single_dev = paired(ym, yg[2], xm, xg[2])
    check("**等价性** 网格化组3 == 单独跑组3", single_dev < 1e-9,
          f"配对最大偏差={single_dev:.2e}")

    print("-" * 70)
    print(f"结果: {_OK}/{_OK + _FAIL} 项通过"
          + ("" if _FAIL == 0 else f", {_FAIL} 项失败"))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())