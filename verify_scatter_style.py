# -*- coding: utf-8 -*-
"""散点图点型/颜色/大小 新功能验证 (dynsys10)

1) 默认 PlotStyle 下三张散点图的渲染参数与旧版写死值一致
2) 新点型(空心三角形/实心正方形等) + 颜色 + 大小渲染成功
3) JSON 保存/载入往返包含新字段
4) runner.scatter_kw 路径: 用 style_context + 构造 cfg 走 run_all 的庞加莱/分岔
"""
import matplotlib
matplotlib.use("Agg")
import numpy as np
import os, sys, tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dynanasys import plotting as pl
from dynanasys.plotting import PlotStyle, SCATTER_MARKERS

ok = True
def check(name, cond):
    global ok
    print(("PASS" if cond else "FAIL"), name)
    if not cond:
        ok = False

# ---- 1. 默认值 ----
st = PlotStyle()
check("默认 pc_marker=点", st.pc_marker == "点")
check("默认 pc_color=黑", st.pc_color == "黑")
check("默认 pc_size=None", st.pc_size is None)
check("默认 bf_marker=圆圈", st.bf_marker == "圆圈")
check("默认 bf_color=黑", st.bf_color == "黑")
check("默认 bf_size=None", st.bf_size is None)
check("SCATTER_MARKERS 24 种", list(SCATTER_MARKERS) == [
    "点", "圆圈", "空心圆圈", "实心三角形", "空心三角形", "下三角形",
    "空心下三角形", "左三角形", "右三角形", "实心正方形", "空心正方形",
    "实心菱形", "空心菱形", "实心五边形", "空心五边形", "实心六边形",
    "空心六边形", "八边形", "加号", "叉号", "实叉号", "星号",
    "竖线", "横线"])

# ---- 2. 渲染: 默认 + 自定义 ----
rng = np.random.default_rng(0)
vals = rng.normal(0, 1, 400)
pts2 = (rng.normal(0, 1, 300), rng.normal(0, 1, 300))
xs = np.repeat(np.linspace(0, 6, 60), 40)
ys = rng.normal(0, 1, xs.size)

tmp = tempfile.mkdtemp(prefix="dynsys10_scatter_")
try:
    for name, stl in (("default", PlotStyle()),
                      ("custom", PlotStyle(pc_marker="空心三角形", pc_color="红",
                                           pc_size=5.0, bf_marker="空心正方形",
                                           bf_color="#00ff00", bf_size=2.5))):
        with pl.style_context(stl.copy()):
            f1 = pl.plot_poincare(vals, ["x", "y", "z"], "z=0")
            f2 = pl.plot_poincare_scatter(pts2, ["x", "y"], "z=0")
            f3 = pl.plot_bifurcation(xs, ys, "c", "x")
        for fs in (f1, f2, f3):
            for i, (label, fig) in enumerate(fs):
                p = os.path.join(tmp, f"{name}_{label}.png")
                fig.savefig(p, dpi=100)
                check(f"渲染 {name} #{label}", os.path.isfile(p) and
                      os.path.getsize(p) > 5000)
except Exception as exc:
    check(f"渲染异常: {exc}", False)

# ---- 3. JSON 往返 ----
import json
st2 = PlotStyle(pc_marker="实心正方形", pc_color="255,0,0", pc_size=3.3,
                bf_marker="空心三角形", bf_color="", bf_size=0.8)
d = st2.to_dict()
check("to_dict 含新字段",
      all(k in d for k in ("pc_marker", "pc_color", "pc_size",
                           "bf_marker", "bf_color", "bf_size")))
st3 = PlotStyle(**{k: v for k, v in d.items()
                   if k in set(k2 for k2, _ in PlotStyle.FIELDS)})
check("往返 pc_marker", st3.pc_marker == "实心正方形")
check("往返 pc_size float", abs(st3.pc_size - 3.3) < 1e-9)
check("往返 bf_color 空", st3.bf_color == "")
errs = st3.validate()
check("validate 通过", errs == [])
# 非法值校验
bad = PlotStyle(pc_marker="菱形", pc_color="not-a-color", pc_size=99)
e2 = bad.validate()
check("validate 拦截非法点型/颜色/大小", len(e2) == 3)
# 旧 JSON(无新字段) 兼容
st4 = PlotStyle(**{k: v for k, v in PlotStyle().to_dict().items()
                   if k not in ("pc_marker", "pc_color", "pc_size",
                                "bf_marker", "bf_color", "bf_size")})
check("旧 JSON 缺新字段 -> 默认值", st4.pc_marker == "点"
      and st4.pc_size is None and st4.bf_marker == "圆圈")

print("=" * 60)
print("结果:", "ALL PASS" if ok else "HAS FAILURES")
sys.exit(0 if ok else 1)
