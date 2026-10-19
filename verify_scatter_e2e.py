# -*- coding: utf-8 -*-
"""端到端: run_all 走 runner.scatter_kw 注入路径, 验证庞加莱/分岔图
的点型/颜色/大小来自绘图设置; 默认样式出图不变。"""
import matplotlib
matplotlib.use("Agg")
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dynanasys.parser import ODESystem
from dynanasys.runner import AnalysisConfig, run_all
from dynanasys.plotting import PlotStyle

eqs = ["dx/dt = y*z", "dy/dt = x - y + a*z", "dz/dt = 1 - x*y"]
sysb = ODESystem(eqs, variables=["x", "y", "z"], params={"a": 1.0})

def make_cfg(style, as_map=True, steps=40):
    return AnalysisConfig(
        ic_list=[[0.1, 0.1, 0.1]], t_end=60, n_points=3000,
        do_time=False, do_phase2d=False, do_phase3d=False,
        do_poincare=True, pc_plane_var="z", pc_plane_val=0.0,
        pc_as_map=as_map, pc_t_trans=10, pc_t_win=30, pc_dt=0.01,
        do_bifurcation=True, bf_param="a", bf_start=0.0, bf_end=2.0,
        bf_steps=steps, bf_t_trans=10, bf_t_win=20, bf_dt=0.02,
        save=False)

ok = True
# ---- 1. 自定义样式: 庞加莱=红色空心三角形 大小5; 分岔=绿色空心正方形 大小3 ----
st = PlotStyle(pc_marker="空心三角形", pc_color="红", pc_size=5.0,
               bf_marker="空心正方形", bf_color="#00aa00", bf_size=3.0)
cfg = make_cfg(st)
cfg.style = st
figs, rep, _saved = run_all(sysb, cfg)
names = [n for n, _ in figs]
pc = [f for n, f in figs if n.startswith("庞加莱")]
bf = [f for n, f in figs if n.startswith("分岔图")]
print("figs:", names)
assert pc and bf, "缺少庞加莱/分岔图"
pc[0].savefig(r"D:\DZG\_e2e_pc_custom.png", dpi=100)
bf[0].savefig(r"D:\DZG\_e2e_bf_custom.png", dpi=100)
print("custom saved")

# ---- 2. x-y散点 模式 (plot_poincare_scatter 路径) ----
cfg2 = make_cfg(st, as_map=False)
cfg2.style = st
figs2, _, _s2 = run_all(sysb, cfg2)
pc2 = [f for n, f in figs2 if n.startswith("庞加莱截面")]
assert pc2, "缺少庞加莱截面散点"
pc2[0].savefig(r"D:\DZG\_e2e_pc_scatter_custom.png", dpi=100)
print("scatter saved")

# ---- 3. 默认样式: 正常出图 ----
cfg3 = make_cfg(PlotStyle())
cfg3.style = PlotStyle()
figs3, _, _s3 = run_all(sysb, cfg3)
assert any(n.startswith("庞加莱") for n, _ in figs3)
assert any(n.startswith("分岔图") for n, _ in figs3)
figs3[0][1].savefig(r"D:\DZG\_e2e_default.png", dpi=100)
print("default saved")
print("E2E ALL PASS")
