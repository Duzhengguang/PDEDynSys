"""功率谱专项标定: 单变量默认不变 + 多变量同图叠加 + 颜色/线型/粗细

用法:  python verify_power_multi.py <本版本目录>
"""
import os
import sys

ROOT = sys.argv[1]
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np
from matplotlib import use as _muse
_muse("Agg")

from dynanasys.parser import ODESystem
from dynanasys.runner import AnalysisConfig, run_all
from dynanasys import plotting

from dynanasys.models import PRESETS

pre = [p for p in PRESETS if p.name == "广义 Sprott-B"][0]
sysm = ODESystem(pre.equations, pre.variables, params=pre.params)
def build_cfg(**kw):
    base = dict(
        t_end=60.0, n_points=8000,
        ic_list=[list(pre.ic)],
        do_time=True, do_phase2d=True, do_phase3d=False,
        do_poincare=False, do_bifurcation=False,
        do_power=True, pw_var=None,
    )
    base.update(kw)
    return AnalysisConfig(**base)


fail = []


def show_figs(figs, tag):
    for nm, fig in figs:
        if "功率谱" in nm:
            ax = fig.axes[0]
            lines = ax.get_lines()
            print("  [%s] %-22s 曲线数=%d  legend=%s ylabel=%r" % (
                tag, nm, len(lines),
                (ax.get_legend() is not None), ax.get_ylabel()))
            return ax, lines
    print("  [%s] 未找到功率谱图" % tag)
    return None, []


print("=== 1) 单变量 x: 默认应为 1 条线, 黑色, 无图例 ===")
cfg = build_cfg(pw_var="x")
figs, rep, _ = run_all(sysm, cfg)
ax, lines = show_figs(figs, "x")
if len(lines) != 1:
    fail.append("单变量线条数=%d" % len(lines))
else:
    c = lines[0].get_color()
    print("  颜色:", c)
    is_black = (isinstance(c, tuple) and max(abs(v) for v in c[:3]) < 1e-9) \
        or str(c).lower() in ("black", "k", "#000000")
    if not is_black:
        fail.append("默认谱线颜色非黑: %s" % (c,))
if ax is not None and ax.get_legend() is not None:
    fail.append("单变量不应有图例")

print("=== 2) 多变量 x,y,z: 应为 3 条线 + 图例 ===")
cfg = build_cfg(pw_var="x,y,z")
figs, rep, _ = run_all(sysm, cfg)
ax, lines = show_figs(figs, "x,y,z")
if len(lines) != 3:
    fail.append("多变量线条数=%d (期望3)" % len(lines))
else:
    for L in lines:
        print("  label=%r color=%s" % (L.get_label(), L.get_color()))
    if ax.get_legend() is None:
        fail.append("多变量缺图例")

print("=== 3) 样式三项: 颜色=蓝 线型=虚线 粗细=2.5 ===")
cfg = build_cfg(pw_var="x", pw_color="蓝", pw_ls="虚线", pw_lw=2.5)
figs, rep, _ = run_all(sysm, cfg)
ax, lines = show_figs(figs, "styled")
if lines:
    L = lines[0]
    print("  color=%s ls=%r lw=%s" % (L.get_color(), L.get_linestyle(), L.get_linewidth()))
    if L.get_linestyle() != "--":
        fail.append("线型未生效: %r" % L.get_linestyle())
    if abs(float(L.get_linewidth()) - 2.5) > 1e-6:
        fail.append("粗细未生效: %s" % L.get_linewidth())

print("=== 4) 中文逗号/空格分隔 ===")
for spec in ("x，y", "x y z", "x,Y , z"):
    cfg = build_cfg(pw_var=spec)
    figs, rep, _ = run_all(sysm, cfg)
    ax, lines = show_figs(figs, spec.replace(" ", "_"))
    exp = len([t for t in spec.replace("，", ",").replace(" ", ",").split(",") if t])
    if len(lines) != exp:
        fail.append("spec=%r 解析为 %d 条 (期望%d)" % (spec, len(lines), exp))

print("=== 5) 报告逐变量主频 ===")
cfg = build_cfg(pw_var="x,y,z")
figs, rep, _ = run_all(sysm, cfg)
for ln in rep:
    if "功率谱" in ln:
        print("  " + ln)
n_rep = len([ln for ln in rep if "功率谱" in ln])
if n_rep != 3:
    fail.append("报告功率谱行数=%d (期望3)" % n_rep)

print("=== 6) 坐标范围: 留空 = 自适应(与旧版一致) ===")
cfg = build_cfg(pw_var="x,y,z")
figs, rep, _ = run_all(sysm, cfg)
ax, _l = show_figs(figs, "auto")
x0, x1 = ax.get_xlim()
print("  xlim=(%.4f, %.4f)  ylim=%s" % (x0, x1, tuple(round(v, 4) for v in ax.get_ylim())))
auto_x1 = x1
if abs(x1 - 1.0) < 1e-9:
    fail.append("自适应 xlim 应为 0~1 实际数据上限, 得 %s" % x1)

print("=== 7) 只设频率范围 0,2 ===")
cfg = build_cfg(pw_var="x,y,z", pw_xlim=(0.0, 2.0))
figs, rep, _ = run_all(sysm, cfg)
ax, lines = show_figs(figs, "xlim0_2")
x0, x1 = ax.get_xlim()
print("  xlim=(%.4f, %.4f)" % (x0, x1))
if abs(x0) > 1e-9 or abs(x1 - 2.0) > 1e-9:
    fail.append("频率范围未生效: %s" % ((x0, x1),))

print("=== 8) 频率+ 幅值 范围同时设 ===")
cfg = build_cfg(pw_var="x", pw_xlim=(0.0, 5.0), pw_ylim=(0.0, 0.5))
figs, rep, _ = run_all(sysm, cfg)
ax, lines = show_figs(figs, "both")
print("  xlim=%s  ylim=%s" % (tuple(round(v, 4) for v in ax.get_xlim()),
                             tuple(round(v, 4) for v in ax.get_ylim())))
if abs(ax.get_ylim()[1] - 0.5) > 1e-9:
    fail.append("幅值范围未生效: %s" % (ax.get_ylim(),))

print("=== 9) 非法范围(fmax<fmin) 应安全回退自适应 ===")
cfg = build_cfg(pw_var="x", pw_xlim=(5.0, 1.0))
figs, rep, _ = run_all(sysm, cfg)
ax, lines = show_figs(figs, "reversed")
x0, x1 = ax.get_xlim()
print("  xlim=(%.4f, %.4f)" % (x0, x1))
if x1 <= x0:
    fail.append("反向范围未回退: %s" % ((x0, x1),))

print()
if fail:
    print("FAIL:")
    for f in fail:
        print("  -", f)
    sys.exit(1)
print("ALL PASS")