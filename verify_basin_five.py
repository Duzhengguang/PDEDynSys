# -*- coding: utf-8 -*-
"""五版同步后通用验证: PECE 一致性 + 分数阶盆分类 + runner 端到端。"""
import matplotlib
matplotlib.use("Agg")
import numpy as np

from dynanasys.parser import ODESystem
from dynanasys import extra, fengine, runner

# ---- 1) pece_batch_final vs pece_batch 末态一致性 ----
def rhs(t, Y):
    return np.stack([Y[:, 1], 1.0 * (1.0 - Y[:, 0] ** 2) * Y[:, 1] - Y[:, 0]], axis=1)

h, n = 0.02, 400
Y0 = np.array([[0.5, 0.5], [-1.2, 0.0], [1.5, -0.8]])
orders = np.full(2, 0.9)                      # pece_batch_final: 每维阶数 (dim,)
Yfull = fengine.pece_batch(rhs, Y0, np.full(Y0.shape[0], 0.9), h, n)
fins, fails, win = fengine.pece_batch_final(rhs, Y0, orders, h, n,
                                            window_len=40, window_stride=5)
e1 = np.max(np.abs(Yfull[-1] - fins))
assert e1 < 1e-10, f"末态不符: {e1}"
assert fails == 0
start_win = n - 40 * 5
for k in (1, 20, 40):
    e = np.max(np.abs(Yfull[start_win + k * 5] - win[k - 1]))
    assert e < 1e-10, f"窗口 k={k} 不符: {e}"
print(f"[1] PECE 末态/窗口一致 (max|dE|={e1:.2e}) PASS")

# ---- 2) 分数阶 vdp 盆分类(槽位 6/7 产出) ----
vp = ODESystem(["D^0.9 x = y", "D^0.9 y = 1.0*(1.0 - x**2)*y - x"],
               ["x", "y"], params={})
assert vp.is_fractional
b = extra.basin_of_attraction(vp, n_x=16, n_y=16, t_trans=8.0, t_end=8.0,
                              dt=0.02, window_len=250, window_stride=4,
                              parallel=False)
i = b["info"]
assert i["classify_non_eq"] is True
assert b["counts"][6] + b["counts"][7] + b["counts"][i["outside_label"]] == 256
print(f"[2] 分数阶盆分类 counts={b['counts']} (lim=6/chaos=7) PASS")

# ---- 3) alpha=1 盆走整数阶(分支条件核查) ----
vp1 = ODESystem(["D^1 x = y", "D^1 y = 1.0*(1.0 - x**2)*y - x"],
                ["x", "y"], params={})
assert vp1.is_fractional is False
b1 = extra.basin_of_attraction(vp1, n_x=16, n_y=16, t_trans=20.0, t_end=20.0,
                               dt=0.01, window_len=0, parallel=False)
print(f"[3] alpha=1 -> is_fractional=False, 整数阶盆 OK (counts={b1['counts'][:3]}...) PASS")

# ---- 4) runner 端到端: 分类开/关两路 ----
res = runner.run_all(vp, runner.AnalysisConfig(
    do_basin=True, basin_plane="x,y", basin_nx=16, basin_ny=16,
    basin_t_trans=8.0, basin_t_end=8.0, basin_dt=0.02,
    basin_classify=True, basin_window=250, basin_wstride=4))
rep_open = [ln for ln in res[1] if "吸引子盆" in ln]
assert rep_open and "极限环" in rep_open[0], rep_open
res2 = runner.run_all(vp, runner.AnalysisConfig(
    do_basin=True, basin_plane="x,y", basin_nx=16, basin_ny=16,
    basin_t_trans=8.0, basin_t_end=8.0, basin_dt=0.02, basin_classify=False))
rep_off = [ln for ln in res2[1] if "吸引子盆" in ln]
assert rep_off and "标签外(非平衡点吸引)像元" in rep_off[0], rep_off
print(f"[4] runner 开: {rep_open[0][:60]}...")
print(f"    runner 关: {rep_off[0][:60]}...  PASS")

print("FIVE_VERSION_VERIFY_PASS")
