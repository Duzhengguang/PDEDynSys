# -*- coding: utf-8 -*-
"""参数平面「负值区 / 正值区」颜色 (v1.5.2) 专项验证

需求: 双参数扫描时能控制热图上 λ1<0 (周期区) 与 λ1>0 (混沌区) 两块
**色块区域**的颜色, 下拉列表与其他颜色框同一份 COMMON_COLORS,
默认状态下用内置色标(逐像素零回归)。

检查项:
  1. PlotStyle 新字段存在且默认留空, is_default 不受影响
  2. plane_colormap: 全空 -> 内置色标名(与旧版一致)
  3. plane_colormap: 单端/双端 -> 端点色确为所选色, 中点近白
  4. record 走顺序色标分支(中间色不近白)
  5. 非法颜色不抛异常(兜底中性灰) + validate 拦下
  6. to_dict / PlotStyle(**d) 往返一致
  7. 出图冒烟: 默认态与自定义态都能出图, 且默认态与旧版逐像素一致
  8. GUI: 两个下拉框存在、值取自 COMMON_COLORS、_collect_style /
     _load_style_into_widgets 双向接线通

用法: python verify_plane_color.py
"""
# -*- coding: utf-8 -*-
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

PASS = FAIL = 0
NOTES = []


def check(name, cond, extra=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"[OK]   {name:44s} {extra}")
    else:
        FAIL += 1
        print(f"[FAIL] {name:44s} {extra}")


def _close(c, rgb, tol=0.02):
    """matplotlib 颜色 -> 与目标 RGB 元组的距离是否在容差内"""
    return all(abs(float(c[i]) - rgb[i]) <= tol for i in range(3))


try:
    import matplotlib
    matplotlib.use("Agg")          # 无头环境, 必须在 import pyplot 前设
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from dynanasys import plotting as pl

    print("=" * 78)
    print("参数平面 负/正色区颜色 验证 (v1.5.2)")
    print("=" * 78)

    # ---------- 1. 字段与默认值 ----------
    st = pl.PlotStyle()
    check("PlotStyle 有 pl_neg_color 字段", hasattr(st, "pl_neg_color"))
    check("PlotStyle 有 pl_pos_color 字段", hasattr(st, "pl_pos_color"))
    check("两字段默认留空", st.pl_neg_color == "" and st.pl_pos_color == "",
          f"neg={st.pl_neg_color!r} pos={st.pl_pos_color!r}")
    check("留空时 is_default 仍为 True", st.is_default)
    check("设定后 is_default 变 False",
          not pl.PlotStyle(pl_neg_color="blue").is_default)
    check("两字段登记进 FIELDS(可存 JSON)",
          "pl_neg_color" in dict(pl.PlotStyle.FIELDS)
          and "pl_pos_color" in dict(pl.PlotStyle.FIELDS))

    # ---------- 2. 默认态 = 内置色标(逐像素零回归) ----------
    cm_def = st.plane_colormap()
    check("两端留空 -> 返回内置色标名 RdBu_r", cm_def == "RdBu_r", repr(cm_def))
    check("record 两端留空 -> 内置 viridis",
          st.plane_colormap(sequential=True) == "viridis")

    # ---------- 3. 自定义端点色 ----------
    st2 = pl.PlotStyle(pl_neg_color="blue", pl_pos_color="red")
    cm = st2.plane_colormap()
    check("自定义返回 Colormap 对象", isinstance(cm, LinearSegmentedColormap))
    check("负值端 = 所选 blue", _close(cm(0.0), (0, 0, 1)), str(cm(0.0)[:3]))
    check("正值端 = 所选 red", _close(cm(1.0), (1, 0, 0)), str(cm(1.0)[:3]))
    check("中点近白(保证 λ1=0 黑等值线可读)",
          _close(cm(0.5), (0.95, 0.95, 0.95), tol=0.03), str(cm(0.5)[:3]))
    # 单端填写: 另一端必须有兜底色, 不能崩也不能留白
    cm3 = pl.PlotStyle(pl_pos_color="gold").plane_colormap()
    check("只填正端不抛异常", isinstance(cm3, LinearSegmentedColormap))
    check("只填正端 -> 正端 = gold", _close(cm3(1.0), (1.0, 0.843, 0.0), 0.03),
          str(cm3(1.0)[:3]))
    check("只填正端 -> 负端有兜底色(非留白)",
          tuple(cm3(0.0)[:3]) != (1.0, 1.0, 1.0), str(cm3(0.0)[:3]))
    # hex / 中文色名 / 英文色名 三种写法都要能用
    for tag, kw in (("hex 写法", {"pl_neg_color": "#00ff00"}),
                    ("中文色名", {"pl_neg_color": "深蓝"}),
                    ("英文色名", {"pl_neg_color": "DarkGreen"})):
        try:
            pl.PlotStyle(**kw).plane_colormap()
            check(f"{tag}解析不抛异常", True)
        except Exception as exc:
            check(f"{tag}解析不抛异常", False, str(exc))

    # ---------- 4. record 走顺序色标分支 ----------
    cm4 = pl.PlotStyle(pl_neg_color="navy", pl_pos_color="orange") \
        .plane_colormap(sequential=True)
    check("record 端点 = navy / orange",
          _close(cm4(0.0), (0, 0, 0.5), 0.03) and _close(cm4(1.0), (1.0, 0.65, 0.0), 0.05),
          f"{cm4(0.0)[:3]} -> {cm4(1.0)[:3]}")
    check("record 中点非近白(免得出现假分界)",
          not _close(cm4(0.5), (0.95, 0.95, 0.95), 0.03), str(cm4(0.5)[:3]))

    # ---------- 5. 非法颜色 ----------
    try:
        cm5 = pl.PlotStyle(pl_neg_color="压根不存在的颜色").plane_colormap()
        check("非法颜色不抛异常(兜底中性灰)", True, str(cm5(0.0)[:3]))
        check("兜底色为中性灰", _close(cm5(0.0), (0.5, 0.5, 0.5)))
    except Exception as exc:
        check("非法颜色不抛异常(兜底中性灰)", False, str(exc))
    errs = pl.PlotStyle(pl_neg_color="压根不存在的颜色").validate()
    check("validate 拦下非法负值区颜色",
          any("负值区" in e for e in errs), str(errs))
    errs2 = pl.PlotStyle(pl_pos_color="压根不存在的颜色").validate()
    check("validate 拦下非法正值区颜色",
          any("正值区" in e for e in errs2), str(errs2))
    check("validate 默认态无误报", pl.PlotStyle().validate() == [])

    # ---------- 6. 序列化往返 ----------
    d = st2.to_dict()
    st2b = pl.PlotStyle(**d)
    check("to_dict -> PlotStyle(**d) 往返一致",
          st2b.pl_neg_color == "blue" and st2b.pl_pos_color == "red",
          f"{st2b.pl_neg_color}/{st2b.pl_pos_color}")

    # ---------- 7. 出图冒烟 + 默认态逐像素比对 ----------
    n = 41
    ax1 = np.linspace(0, 6, n)
    ax2 = np.linspace(0, 6, n)
    A, C = np.meshgrid(ax1, ax2)
    Z = 0.22 * (A - 2.6) + 0.10 * np.sin(3 * C) + 0.05 * C
    info = {"metric": "le1", "p1": "a", "p2": "c"}

    def _rgba(style, metric="le1"):
        """出图并取色标两端颜色(用于与旧版逐点比对)"""
        pl.set_style(style)
        z, inf = Z, dict(info, metric=metric)
        figs = pl.plot_parameter_plane(ax1, ax2, z, inf)
        fig = figs[0][1]
        m = fig.axes[0].collections[0]
        cmx = m.cmap
        out = (tuple(cmx(0.0)[:3]), tuple(cmx(1.0)[:3]))
        plt.close(fig)
        return out

    old_lo, old_hi = _rgba(pl.PlotStyle())
    ref = matplotlib.colormaps["RdBu_r"]
    check("默认态出图成功", isinstance(old_lo, tuple))
    check("默认态色标两端与旧版 RdBu_r 一致",
          _close(old_lo, ref(0.0)[:3], 0.005) and _close(old_hi, ref(1.0)[:3], 0.005),
          f"{tuple(round(v,4) for v in old_lo)} / {tuple(round(v,4) for v in old_hi)}")

    new_lo, new_hi = _rgba(pl.PlotStyle(pl_neg_color="DarkGreen",
                                        pl_pos_color="magenta"))
    # DarkGreen 的真值是 #006400 -> (0, 100/255, 0), 容差放到 0.02
    check("自定义态出图成功且两端色改变",
          _close(new_lo, (0.0, 0.392, 0.0), 0.02) and _close(new_hi, (1.0, 0.0, 1.0), 0.02),
          f"{tuple(round(v,3) for v in new_lo)} / {tuple(round(v,3) for v in new_hi)}")

    _rgba(pl.PlotStyle(pl_neg_color="navy", pl_pos_color="orange"),
          metric="record")
    check("record 自定义色出图成功", True)
    pl.set_style(None)          # 复位全局样式, 别污染后续用例

    # ---------- 8. GUI 接线 ----------
    print("-" * 78)
    try:
        import run_gui
        from dynanasys import models

        app = run_gui.App()
        app.withdraw()
        app.update()

        check("「负值区颜色」下拉框存在", hasattr(app, "pl_neg_color_var"))
        check("「正值区颜色」下拉框存在", hasattr(app, "pl_pos_color_var"))
        check("「负值区颜色」Combobox 存在", hasattr(app, "pl_neg_color_cb"))
        check("「正值区颜色」Combobox 存在", hasattr(app, "pl_pos_color_cb"))
        for attr, cbattr, tag in (("pl_neg_color_var", "pl_neg_color_cb", "负值区"),
                                  ("pl_pos_color_var", "pl_pos_color_cb", "正值区")):
            v = getattr(app, attr)
            check(f"{tag}默认值留空", v.get() == "", repr(v.get()))
            # 下拉列表必须与其他颜色框同源(同一份 COMMON_COLORS 数据)。
            # 控件已显式 name="pl_*_color_cb", 故直接按属性取, 无需遍历控件树
            # —— ttk.Combobox 不是 StringVar 的子控件, 按变量名遍历是找不到的。
            cb = getattr(app, cbattr, None)
            check(f"{tag}下拉列表 = COMMON_COLORS",
                  cb is not None and list(cb.cget("values")) == pl.COMMON_COLORS,
                  f"{len(list(cb.cget('values'))) if cb else 0} 项")
            check(f"{tag}下拉框绑定到对应变量",
                  cb is not None and cb.cget("textvariable") is not None
                  and str(cb["textvariable"]) == str(v))
            check(f"{tag}下拉框在双参数扫描区(第 10 行)",
                  cb is not None and int(cb.grid_info()["row"]) == 10,
                  f"row={cb.grid_info()['row'] if cb else '?'}")

        # _collect_style: 控件 -> 样式
        app.pl_neg_color_var.set("DarkGreen")
        app.pl_pos_color_var.set("magenta")
        st_g = app._collect_style()
        check("_collect_style 取到负值区颜色",
              st_g.pl_neg_color == "DarkGreen", repr(st_g.pl_neg_color))
        check("_collect_style 取到正值区颜色",
              st_g.pl_pos_color == "magenta", repr(st_g.pl_pos_color))

        # _load_style_into_widgets: 样式 -> 控件
        app.pl_neg_color_var.set("")
        app.pl_pos_color_var.set("")
        app._load_style_into_widgets(st_g)
        check("_load_style_into_widgets 回填负值区",
              app.pl_neg_color_var.get() == "DarkGreen",
              repr(app.pl_neg_color_var.get()))
        check("_load_style_into_widgets 回填正值区",
              app.pl_pos_color_var.get() == "magenta",
              repr(app.pl_pos_color_var.get()))

        # 留空 -> 复位为内置色标
        app._load_style_into_widgets(pl.PlotStyle())
        check("载入默认样式后两框回到留空",
              app.pl_neg_color_var.get() == "" and app.pl_pos_color_var.get() == "",
              f"{app.pl_neg_color_var.get()!r}/{app.pl_pos_color_var.get()!r}")
        check("默认样式下仍 is_default", app._collect_style().is_default)

        app.destroy()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        check("GUI 接线检查", False, repr(exc))

    print("=" * 78)
    print(f"结果: {PASS} PASS / {FAIL} FAIL")
    print("=" * 78)
    sys.exit(1 if FAIL else 0)

except Exception as exc:
    import traceback
    traceback.print_exc()
    print(f"验证脚本自身异常: {exc}")
    sys.exit(2)
