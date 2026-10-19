# -*- coding: utf-8 -*-
"""默认状态基线守护 (v1.2 起)

背景
----
三版已较成熟, 后继改动都是小修小改。约定的硬约束是:

    **默认状态下系统行为必须与v1.1 完全一致 —— 不因新功能而改变。**

今天就踩过一次: 为十字形加的"隐藏原点 0 标签"被顺手放进了 finish() 对**所有图**
的存盘路径, 结果普通四边框图的原点标签也会被抹掉。这属于改默认行为, 本守护会拦下。

用法
----
    python verify_default.py            # 三版都查
    python verify_default.py --save     # 先存基线(仅在确认默认行为正确时用)
    python verify_default.py --show     # 打印当前默认出图的关键参数

判定方式
--------
不比对像素(字体渲染/抗锯齿会引入无关抖动), 而比对**出图的语义参数**:
配色、线型、线宽、坐标轴线宽/边框/位置、图例位置、字号、刻度标签是否完整。
这些才是"观感"的真正来源, 且与渲染环境无关。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import matplotlib
matplotlib.use("Agg")

from dynanasys import plotting as pl  # noqa: E402

BASELINE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "_default_baseline.json")

_OK = 0
_FAIL = 0


def check(name, cond, detail=""):
    global _OK, _FAIL
    if cond:
        _OK += 1
        print(f"[OK]   {name}" + (f"  -> {detail}" if detail else ""))
    else:
        _FAIL += 1
        print(f"[FAIL] {name}  -> {detail}")


def sample(n=3, npts=800):
    t = np.linspace(0.0, 20.0, npts)
    out = []
    for i in range(n):
        w = 1.0 + 0.5 * i
        ph = 0.7 * i
        out.append((t, np.vstack([np.sin(w * t + ph), np.cos(w * t + ph)]),
                    f"IC{i+1}"))
    return out


def snapshot():
    """采集当前默认状态的出图语义参数"""
    st = pl.PlotStyle()
    figs = pl.plot_time_series(sample(), ["x", "y"], style=st)
    ax = figs[0][1].axes[0]
    figs2 = pl.plot_phase_2d(sample(), ["x", "y"], style=st)
    ax2 = figs2[0][1].axes[0]
    snap = {
        "style_is_default": st.is_default,
        "line_colors": [tuple(round(float(v), 4) for v in ln.get_color())
                        for ln in ax.get_lines()],
        "line_styles": [ln.get_linestyle() for ln in ax.get_lines()],
        "line_widths": [round(float(ln.get_linewidth()), 4)
                        for ln in ax.get_lines()],
        "spines_visible": {k: bool(ax.spines[k].get_visible())
                           for k in ("left", "bottom", "right", "top")},
        "spines_lw": round(float(ax.spines["left"].get_linewidth()), 4),
        "spine_positions": {k: str(ax.spines[k].get_position())
                            for k in ("left", "bottom")},
        "legend_loc": (ax2.get_legend()._loc if ax2.get_legend() else None),
        "font_size": float(pl.plt.rcParams["font.size"]),
        "font_family": pl.plt.rcParams["font.family"][0],
        "formatter": type(ax.xaxis.get_major_formatter()).__name__,
        # 默认图原点刻度标签必须保留 —— 这是今天被污染的那一项
        "zero_label_kept": None,   # 下面 fill
    }
    # 默认(四边框)图的零点标签应存在
    try:
        import io
        figs[0][1].savefig(io.BytesIO(), format="png", dpi=60)
        lbls = [lb.get_text().strip() for lb in ax.get_xticklabels()]
        snap["zero_label_kept"] = any(v in ("0", "-0", "0.0")
                                       for v in lbls)
    except Exception:
        snap["zero_label_kept"] = None
    return snap


def diff(a, b):
    """返回差异描述列表"""
    out = []
    for k in a:
        if k not in b:
            out.append(f"{k}: 基线缺失")
        elif a[k] != b[k]:
            out.append(f"{k}: 基线={a[k]!r} 当前={b[k]!r}")
    for k in b:
        if k not in a:
            out.append(f"{k}: 当前新增 {b[k]!r}")
    return out


def main():
    print("=" * 70)
    print("默认状态基线守护 —— 验证未改动默认出图行为")
    print("=" * 70)

    if "--show" in sys.argv:
        cur = snapshot()
        print("\n当前默认出图参数:")
        for k, v in cur.items():
            print(f"  {k} = {v!r}")
        return 0

    cur = snapshot()

    # --- 硬约束: 默认样式必须仍是内置默认 ---
    check("D1 默认样式标记为 is_default",
          cur["style_is_default"], "默认状态未被任何新功能改写")
    check("D2 默认曲线配色 = 红/蓝/绿",
          cur["line_colors"] == [tuple(round(v, 4) for v in c)
                                for c in (pl.RED, pl.BLUE, pl.GREEN)],
          f"{cur['line_colors']}")
    check("D3 默认曲线线型 = 实线/点画线/虚线",
          cur["line_styles"] == ["-", "-.", "--"], f"{cur['line_styles']}")
    check("D4 默认曲线线宽 = 1.0",
          all(abs(w - 1.0) < 1e-9 for w in cur["line_widths"]),
          f"{cur['line_widths']}")
    check("D5 默认四边框齐全",
          all(cur["spines_visible"].values()), f"{cur['spines_visible']}")
    check("D6 默认轴线宽 = 1.4",
          abs(cur["spines_lw"] - 1.4) < 1e-9, f"{cur['spines_lw']}")
    check("D7 默认轴在原位置(非十字形)",
          all("data" not in str(v) for v in cur["spine_positions"].values()),
          f"{cur['spine_positions']}")
    check("D8 默认图例在框内顶部",
          cur["legend_loc"] == 9, f"loc={cur['legend_loc']}")
    check("D9 默认正文字号 = 12",
          abs(cur["font_size"] - 12.0) < 1e-9, f"{cur['font_size']}")
    check("D10 默认刻度用 ScalarFormatter(未被换成 FuncFormatter)",
          cur["formatter"] == "ScalarFormatter", f"{cur['formatter']}")
    # 今天踩过的坑: 默认图的原点 "0" 标签必须保留
    check("D11 默认图保留原点 0 刻度标签",
          cur["zero_label_kept"] is True,
          f"zero_label_kept={cur['zero_label_kept']}")

    # --- 与存档基线逐项比对 ---
    if "--save" in sys.argv:
        import json
        with open(BASELINE_FILE, "w", encoding="utf-8") as fh:
            json.dump(cur, fh, ensure_ascii=False, indent=2)
        print(f"\n已保存基线: {BASELINE_FILE}")
    elif os.path.exists(BASELINE_FILE):
        import json
        with open(BASELINE_FILE, "r", encoding="utf-8") as fh:
            base = json.load(fh)
        # list 里的元组会被 json 转成 list, 比对前归一
        base = dict(base)
        base["line_colors"] = [tuple(c) for c in base.get("line_colors", [])]
        cur2 = dict(cur)
        cur2["line_colors"] = [tuple(c) for c in cur2["line_colors"]]
        d = diff(base, cur2)
        check("D12 与存档基线逐项一致", not d,
              "完全一致" if not d else "; ".join(d[:4]))
    else:
        print("\n[提示] 尚无存档基线。确认默认行为正确后可运行 "
              "`python verify_default.py --save` 建立。")

    print("\n" + "=" * 70)
    print(f"结果: {_OK}/{_OK + _FAIL} 项通过"
          + ("" if _FAIL == 0 else f", {_FAIL} 项失败"))
    print("=" * 70)
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())