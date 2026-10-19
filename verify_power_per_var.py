"""功率谱逐变量样式专项标定: 3x3 网格 -> 逗号串 -> 三条谱线各自生效

用法:  python verify_power_per_var.py <本版本目录>
"""
import os
import sys

ROOT = sys.argv[1] if len(sys.argv) > 1 else "."
sys.path.insert(0, os.path.abspath(ROOT))
os.chdir(os.path.abspath(ROOT))

from matplotlib import use as _muse
_muse("Agg")

from dynanasys.parser import ODESystem
from dynanasys.models import PRESETS
from dynanasys.runner import AnalysisConfig, run_all

pre = [p for p in PRESETS if p.name == "广义 Sprott-B"][0]
sysm = ODESystem(pre.equations, pre.variables, params=pre.params)

fail = []


def cfg(**kw):
    base = dict(ic_list=[list(pre.ic)], t_end=60.0, n_points=8000,
                do_time=True, do_phase2d=True, do_phase3d=False,
                do_poincare=False, do_bifurcation=False, do_power=True)
    base.update(kw)
    return AnalysisConfig(**base)


def power_fig(c):
    figs, rep, _ = run_all(sysm, c)
    for nm, fig in figs:
        if "功率谱" in nm:
            return fig.axes[0]
    return None


print("=== 1) 单变量默认: 1 条黑线, 无图例(默认状态不变) ===")
ax = power_fig(cfg(pw_var="x"))
ls = ax.get_lines()
print("  曲线=%d legend=%s color=%s" % (len(ls), ax.get_legend() is not None,
                                        ls[0].get_color()))
if len(ls) != 1 or ax.get_legend() is not None:
    fail.append("单变量默认状态变了")
if not (isinstance(ls[0].get_color(), tuple)
        and max(abs(v) for v in ls[0].get_color()[:3]) < 1e-9):
    fail.append("单变量默认非黑色")

print("=== 2) 多变量默认: 3 条, 按配色方案, 有图例 ===")
ax = power_fig(cfg(pw_var="x,y,z"))
print("  曲线=%d legend=%s" % (len(ax.get_lines()), ax.get_legend() is not None))
for L in ax.get_lines():
    print("    %s ls=%r lw=%s" % (L.get_label(), L.get_linestyle(),
                                  L.get_linewidth()))
if len(ax.get_lines()) != 3:
    fail.append("多变量曲线数=%d" % len(ax.get_lines()))

print("=== 3) 三套逐变量样式: 颜色/线型/粗细 各不相同 ===")
ax = power_fig(cfg(pw_var="x,y,z", pw_color="红,绿,蓝",
                   pw_ls="实线,虚线,点线", pw_lw="1.0,2.5,4.0"))
got = []
for L in ax.get_lines():
    got.append((L.get_label(), L.get_color(), L.get_linestyle(),
                round(float(L.get_linewidth()), 3)))
    print("  %-10s color=%-18s ls=%-6r lw=%s" % got[-1])
if len(got) != 3:
    fail.append("曲线数=%d" % len(got))
else:
    if len({g[1] for g in got}) != 3:
        fail.append("三条线颜色未各不相同")
    if len({g[2] for g in got}) != 3:
        fail.append("三条线线型未各不相同: %s" % [g[2] for g in got])
    if len({g[3] for g in got}) != 3:
        fail.append("三条线粗细未各不相同: %s" % [g[3] for g in got])

print("=== 4) 只填部分变量(其余留空走默认) ===")
ax = power_fig(cfg(pw_var="x,y,z", pw_color="红"))
for L in ax.get_lines():
    print("  %-10s color=%s" % (L.get_label(), L.get_color()))
if len(ax.get_lines()) != 3:
    fail.append("部分填写时曲线数不对")

print("=== 5) 只填两个变量色 (红, 绿): 第三条走默认(蓝) ===")
ax = power_fig(cfg(pw_var="x,y,z", pw_color="红,绿"))
cols = [L.get_color() for L in ax.get_lines()]
print("  colors=%s" % cols)
if cols[0] == cols[1]:
    fail.append("前两条颜色应不同")
if cols[1] == cols[2]:
    fail.append("第三条应走配色方案默认色, 不应等于第二条")

print("=== 5b) 只填第一和第三条 (红,,蓝): 中间那条走默认 ===")
ax = power_fig(cfg(pw_var="x,y,z", pw_color="红,,蓝"))
cols = [L.get_color() for L in ax.get_lines()]
base = power_fig(cfg(pw_var="x,y,z"))
base_cols = [L.get_color() for L in base.get_lines()]
print("  colors=%s" % cols)
print("  默认  =%s" % base_cols)
if cols[0] == cols[2]:
    fail.append("第一第三条应不同")
# 中间那条必须等于"完全默认时的第 2 条色", 即留空位确实走了默认
if cols[1] != base_cols[1]:
    fail.append("中间留空那条未走默认色")

print("=== 6) 中文逗号也能分隔 ===")
ax = power_fig(cfg(pw_var="x,y,z", pw_lw="1，3，5"))
lws = [round(float(L.get_linewidth()), 2) for L in ax.get_lines()]
print("  lw=%s" % lws)
if lws != [1.0, 3.0, 5.0]:
    fail.append("中文逗号分隔失败: %s" % lws)

print("=== 7) 单变量沿用新写法(向后兼容) ===")
ax = power_fig(cfg(pw_var="x", pw_color="蓝", pw_ls="虚线", pw_lw="2.5"))
L = ax.get_lines()[0]
print("  color=%s ls=%r lw=%s" % (L.get_color(), L.get_linestyle(),
                                   L.get_linewidth()))
if L.get_linestyle() != "--":
    fail.append("单变量线型未生效")

print()
if fail:
    print("FAIL:")
    for f in fail:
        print("  -", f)
    sys.exit(1)
print("ALL PASS")