# -*- coding: utf-8 -*-
"""dynsys11 验证: α 分岔 单初值/多初值分组/短记忆/绘图裁切。
纯 numpy 层测试, 不依赖 GUI; 绘图部分用 Agg 后端。
"""
import sys, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dynanasys import fengine, plotting


class MockFracSys:
    """最小分数阶系统接口(满足 alpha_bifurcation 用到的部分)。"""
    dim = 3
    variables = ["x", "y", "z"]
    params = {}

    def f(self, t, Y, P):
        Y = np.atleast_2d(np.asarray(Y, dtype=float))
        x, y, z = Y[:, 0], Y[:, 1], Y[:, 2]
        # 线性稳定振子: x,y 旋转, z 随 x 振荡 -> 反复穿越 z=0(截平面)
        dx = -y
        dy = x
        dz = -0.1 * z + x
        return np.stack([dx, dy, dz], axis=1)


def test_single():
    sys_ = MockFracSys()
    xs, ys, info = fengine.alpha_bifurcation(
        sys_, 0.6, 1.0, 20, ic=(0.95, 0.95, 0.0),
        t_trans=2.0, t_win=6.0, dt=0.05, token=None, mem_len=0)
    assert isinstance(xs, np.ndarray) and isinstance(ys, np.ndarray), "单初值应返回数组"
    assert xs.size > 0, "单初值应有采样点"
    assert info["n_groups"] == 1 and info["ic_groups"] is None
    assert info["mem_len"] == 0, "短轨道应关闭短记忆"
    print(f"[PASS] 单初值: {xs.size} 点, mem_len={info['mem_len']}")
    return True


def test_multi():
    sys_ = MockFracSys()
    ic_multi = [(0.95, 0.95, 0.0), (1.1, 1.1, 0.1)]
    xs, ys, info = fengine.alpha_bifurcation(
        sys_, 0.6, 1.0, 15, ic=ic_multi[0],
        t_trans=2.0, t_win=6.0, dt=0.05, ic_multi=ic_multi, mem_len=0)
    assert isinstance(xs, (list, tuple)) and len(xs) == 2, "多初值应返回 2 组"
    assert all(isinstance(g, np.ndarray) for g in xs)
    assert all(g.size > 0 for g in xs), "每组都应有采样点"
    assert info["n_groups"] == 2
    assert info["ic_groups"] == [[0.95, 0.95, 0.0], [1.1, 1.1, 0.1]]
    print(f"[PASS] 多初值: 2 组, 点数 {[int(g.size) for g in xs]}, "
          f"ic_groups={info['ic_groups']}")
    return True


def test_memlen_auto():
    sys_ = MockFracSys()
    # n_total=(50+50)/0.02=5000 >2500 -> 自动短记忆 2500
    xs, ys, info = fengine.alpha_bifurcation(
        sys_, 0.7, 1.0, 10, ic=(0.95, 0.95, 0.0),
        t_trans=50.0, t_win=50.0, dt=0.02, token=None, mem_len=None)
    assert info["mem_len"] == 2500, f"长轨道应自动短记忆, 实际 {info['mem_len']}"
    assert xs.size > 0
    print(f"[PASS] 短记忆自动启用: mem_len={info['mem_len']}, {xs.size} 点")
    return True


def test_plot_xlim():
    import matplotlib
    matplotlib.use("Agg")
    sys_ = MockFracSys()
    xs, ys, info = fengine.alpha_bifurcation(
        sys_, 0.7, 1.0, 12, ic=(0.95, 0.95, 0.0),
        t_trans=2.0, t_win=6.0, dt=0.05, mem_len=0)
    res = plotting.plot_bifurcation(
        xs, ys, r"\alpha", info["record"], view=None,
        xlim=(0.7, 0.9), ylim=(-2.0, 2.0))
    fig = res[0][1]
    ax = fig.axes[0]
    xl = ax.get_xlim()
    yl = ax.get_ylim()
    assert abs(xl[0] - 0.7) < 1e-6 and abs(xl[1] - 0.9) < 1e-6, f"xlim 未裁切: {xl}"
    assert abs(yl[0] + 2.0) < 1e-6 and abs(yl[1] - 2.0) < 1e-6, f"ylim 未裁切: {yl}"
    print(f"[PASS] 绘图 xlim/ylim 裁切生效: xlim={xl}, ylim={yl}")
    return True


if __name__ == "__main__":
    fails = []
    for name, fn in [("单初值", test_single), ("多初值", test_multi),
                     ("短记忆自动", test_memlen_auto), ("绘图裁切", test_plot_xlim)]:
        try:
            fn()
        except Exception as e:
            fails.append((name, repr(e)))
            print(f"[FAIL] {name}: {e}")
    print("\n==== 结果 ====")
    if fails:
        print(f"失败 {len(fails)}/{4}")
        sys.exit(1)
    print(f"全部通过 4/4")
