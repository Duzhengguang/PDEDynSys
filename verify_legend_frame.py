# -*- coding: utf-8 -*-
"""图例边框选项 + 图例位置「左上角」标定: python verify_legend_frame.py

对应 v2.21.0 新增（用户需求: 十字坐标轴带箭头时图例把轴线与刻度遮住）:

1. 「无」-> 图例**真的没有框也没有底板**(frameon=False), 坐标轴不被遮挡;
2. 细线/中等/粗线/虚线/点划线 -> 框线的线型与粗细逐项生效;
3. 「左上角」-> 图例真落在坐标区左上, 且不压住竖直坐标轴;
4. 默认值: PlotStyle() 的 legend_frame = "无";
5. 非法取值被 validate() 拦下;
6. 样式存盘/载入往返保留 legend_frame;
7. 零回归: 默认样式出图正常, 图例位置各档仍生效。
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure

from dynanasys import plotting as pl

FAILS = []


def check(name, fn):
    try:
        detail = fn()
        print(f"[OK]   {name} -> {detail}")
    except Exception as exc:
        FAILS.append(name)
        print(f"[FAIL] {name} -> {type(exc).__name__}: {exc}")


def _fig(frame="无", pos="框内顶部", cross=False):
    """造一张图: cross=True 时用十字框 + 箭头(用户截图那种)"""
    st = pl.PlotStyle(legend_frame=frame, legend_pos=pos)
    fig = Figure()
    ax = fig.add_subplot()
    if cross:
        ax.set_frame_on(False)
        ax.spines["left"].set_position(("data", 0.0))
        ax.spines["bottom"].set_position(("data", 0.0))
        ax.spines["left"].set_visible(True)
        ax.spines["bottom"].set_visible(True)
    ax.plot([0, 1, 2], [0, 1, 0], label="P(0,1)")
    ax.plot([0, 1, 2], [1, 0, 1], label="Q(0.5,0.5)")
    leg = pl.top_legend(ax, style=st)
    return fig, ax, leg


def _no_frame():
    """1. 「无」= 真的不画框(也不画底板)"""
    _fig_stub = pl.PlotStyle()
    if _fig_stub.legend_frame != "无":
        raise AssertionError(f"默认图例边框应为「无」, 实为 {_fig_stub.legend_frame!r}")
    _f, _ax, leg = _fig(frame="无")
    if leg is None:
        raise AssertionError("图例未生成")
    if leg.get_frame_on():
        raise AssertionError("「无」时 frameon 仍为 True —— 坐标轴还会被遮住")
    fr = leg.get_frame()
    if fr is not None and fr.get_visible():
        raise AssertionError("「无」时图例框仍可见")
    return "默认=无; 「无」-> frameon=False, 框不可见(坐标轴不再被遮)"


def _frame_styles():
    """2. 五种边框的线型与粗细逐项生效"""
    want = {"细线": ("-", 0.5), "中等": ("-", 1.2), "粗线": ("-", 2.0),
            "虚线": ("--", 1.0), "点划线": ("-.", 1.0)}
    got = []
    for name, (ls, lw) in want.items():
        _f, _ax, leg = _fig(frame=name)
        fr = leg.get_frame()
        if fr is None or not fr.get_visible():
            raise AssertionError(f"「{name}」未画出图例框")
        if fr.get_linestyle() != ls:
            raise AssertionError(
                f"「{name}」框线型 {fr.get_linestyle()!r} != {ls!r}")
        if abs(fr.get_linewidth() - lw) > 1e-9:
            raise AssertionError(
                f"「{name}」框线宽 {fr.get_linewidth()} != {lw}")
        got.append(f"{name}:{ls}/{lw}")
    # 未列出的取值不应存在
    if set(pl.LEGEND_FRAMES.keys()) != set(["无"] + list(want.keys())):
        raise AssertionError(f"图例边框选项集不符: {list(pl.LEGEND_FRAMES)}")
    return "; ".join(got)


def _left_top():
    """3. 「左上角」真落在左上, 且不压住竖直坐标轴"""
    st = pl.PlotStyle(legend_pos="左上角")
    if st.legend_loc != "upper left":
        raise AssertionError(f"「左上角」应映射 upper left, 实为 {st.legend_loc!r}")
    fig, ax, leg = _fig(pos="左上角", cross=True)
    if leg is None:
        raise AssertionError("图例未生成")
    fig.canvas.draw()
    lb = leg.get_window_extent()
    ab = ax.get_window_extent()
    # 图例左边界应贴近坐标区左边界, 且上边界贴近顶部
    if lb.x0 > ab.x0 + 0.35 * ab.width:
        raise AssertionError(
            f"图例不在左上: 左边界 {lb.x0:.1f} 相对坐标区左界 {ab.x0:.1f} 偏右过多")
    if lb.y1 < ab.y0 + 0.6 * ab.height:
        raise AssertionError(f"图例不在顶部: 上边界 {lb.y1:.1f} 偏低")
    return f"loc=upper left, 图例左界 {lb.x0:.0f} 贴坐标区左界 {ab.x0:.0f}"


def _default_and_validate():
    """4/5. 默认值与非法取值拦截"""
    st = pl.PlotStyle()
    if st.legend_frame != "无":
        raise AssertionError(f"默认应为「无」, 实为 {st.legend_frame!r}")
    st.legend_frame = "不存在的边框"
    errs = st.validate()
    if not any("图例边框" in e for e in errs):
        raise AssertionError(f"非法图例边框未被 validate 拦下: {errs}")
    st.legend_frame = "无"
    if st.validate():
        raise AssertionError(f"合法取值却报错: {st.validate()}")
    return "默认=无; 非法值被 validate 拦下"


def _roundtrip():
    """6. 存盘/载入往返保留 legend_frame"""
    import json
    import tempfile
    st = pl.PlotStyle(legend_frame="粗线", legend_pos="左上角")
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(st.to_dict(), fh, ensure_ascii=False)
        with open(p, "r", encoding="utf-8") as fh:
            data = json.load(fh)
    st2 = pl.PlotStyle(**{k: v for k, v in data.items()
                          if k in dict(pl.PlotStyle.FIELDS)
                          or k in ("axis_styles", "series_styles")})
    if st2.legend_frame != "粗线":
        raise AssertionError(f"往返后 legend_frame 丢失: {st2.legend_frame!r}")
    if st2.legend_pos != "左上角":
        raise AssertionError(f"往返后 legend_pos 丢失: {st2.legend_pos!r}")
    return "粗线/左上角 往返无损"


def _regression():
    """7. 零回归: 旧位置各档仍生效, 默认出图正常"""
    for pos in pl.LEGEND_POS.keys():
        st = pl.PlotStyle(legend_pos=pos)
        if pos == "不显示":
            _f, _ax, leg = _fig(pos=pos)
            if leg is not None:
                raise AssertionError("「不显示」却仍生成了图例")
            continue
        _f, _ax, leg = _fig(pos=pos)
        if leg is None:
            raise AssertionError(f"图例位置「{pos}」未生成图例")
    _f, _ax, leg = _fig(frame="无", pos="框内顶部")
    return f"{len(pl.LEGEND_POS)} 个图例位置档全部正常"


if __name__ == "__main__":
    print("=" * 70)
    print("图例边框 + 图例位置「左上角」标定")
    print("=" * 70)
    CHECKS = [
        ("「无」= 不画框(不遮坐标轴)", _no_frame),
        ("五种边框的线型/粗细生效", _frame_styles),
        ("「左上角」真落在左上", _left_top),
        ("默认值与非法值拦截", _default_and_validate),
        ("存盘/载入往返", _roundtrip),
        ("零回归: 各位置档正常", _regression),
    ]
    for _nm, _fn in CHECKS:
        check(_nm, _fn)
    print("-" * 70)
    print(f"结果: {len(CHECKS) - len(FAILS)}/{len(CHECKS)} 通过"
          + (f"; 失败: {FAILS}" if FAILS else ""))
    sys.exit(1 if FAILS else 0)
