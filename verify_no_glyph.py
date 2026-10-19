"""图题乱码(缺字形)专项标定

matplotlib 在首选字体缺字时会发 "Glyph N missing from font(s) X" 警告并把
该字渲染成方框(豆腐块)。本脚本把所有绘图函数产出的图逐一渲染一遍, 捕获
所有缺字警告, 断言为空。

用法:  python verify_no_glyph.py <本版本目录>
"""
import os
import sys
import warnings

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, os.path.abspath(ROOT))
os.chdir(os.path.abspath(ROOT))

from matplotlib import use as _muse
_muse("Agg")

import numpy as np
from dynanasys import plotting, extra, engine
from dynanasys.parser import ODESystem
from dynanasys.models import PRESETS

pre = [p for p in PRESETS if p.name == "广义 Sprott-B"][0]
sysm = ODESystem(pre.equations, pre.variables, params=pre.params)

fail = []
DPI = 100


def render(name, fig):
    """渲染并收集缺字警告"""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            fig.canvas.draw()
        except Exception as e:
            fail.append("%s 渲染异常: %s" % (name, e))
            return
    miss = []
    for x in w:
        m = str(x.message)
        if "missing from font" in m:
            miss.append(m.split("missing from font")[0].strip())
    if miss:
        fail.append("%s 缺字 %d 处: %s" % (name, len(miss), sorted(set(miss))))
        print("  [缺字] %-28s %s" % (name, sorted(set(miss))[:6]))
    else:
        print("  [OK]   %-28s 无缺字" % name)


print("字体方案:", plotting.DEFAULT_STYLE.font)
print("serif 链:", list(plotting.DEFAULT_STYLE.font_cfg.get("serif", [])))
print("检测到的中文字体:", plotting._cjk_available())
print()

# ---- 1) 参数平面 (本次要修的主角) ----
V1 = np.linspace(0, 6, 25)
V2 = np.linspace(0, 6, 25)
A, B = np.meshgrid(V1, V2)
Z = np.sin(A) * np.exp(-B / 3.0) + 0.1 * B / 6.0
for metric in ("le1", "record"):
    nm, fig = plotting.plot_parameter_plane(
        V1, V2, Z, {"metric": metric, "p1": "a", "p2": "c"})[0]
    render("参数平面(%s)" % metric, fig)

# ---- 2) 功率谱 (含剔除非有限点的标题分支) ----
f = np.linspace(0, 20, 400)
amp = np.abs(np.exp(-f / 2.0) * np.cos(f))
for info, tag in (({"n": 400}, "常规"),
                  ({"n": 400, "dropped_nonfinite": 12}, "剔除非有限点")):
    nm, fig = plotting.plot_power_spectrum(f, amp, info, var_label="x")[0]
    render("功率谱(%s)" % tag, fig)

# ---- 3) 吸引子盆 (角标 + 中文 label 已改英文) ----
eq = engine.equilibria(sysm)
out = extra.basin_of_attraction(
    sysm, plane_vars=(0, 1), x_range=(-2, 2), y_range=(-2, 2),
    n_x=24, n_y=24, t_trans=3.0, t_end=8.0, dt=0.02, equilibria=eq)
nm, fig = plotting.plot_basin(out["X"], out["Y"], out["basin"], out["info"])[0]
render("吸引子盆", fig)

# ---- 4) 各类基础图, 确认字体兜底没破坏原有出图 ----
t = np.linspace(0, 20, 500)
traj = np.column_stack([np.sin(t), np.cos(t * 1.3), np.sin(t * 0.7) * 2]).T  # (dim, n)
res = [(t, traj, "IC1")]
nm, fig = plotting.plot_time_series(res, ["x", "y", "z"])[0]
render("时间序列", fig)
nm, fig = plotting.plot_phase_2d(res, ["x", "y", "z"])[0]
render("相平面", fig)

# ---- 5) 兜底能力自测: 故意写中文, 现在应该能正常显示而非方框 ----
print()
print("=== 兜底自测: 故意在图题写中文(旧版此处会乱码) ===")
fig, ax = plotting.new_fig(plotting.FIG_INCH1)
ax.set_title("混沌判定 λ1>0 ⇒ 混沌区")
render("兜底-中文图题", fig)

print()
if fail:
    print("FAIL (%d):" % len(fail))
    for f_ in fail:
        print("  -", f_)
    sys.exit(1)
print("ALL PASS  (无缺字形警告)")