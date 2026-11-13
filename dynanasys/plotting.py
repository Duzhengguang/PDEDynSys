# -*- coding: utf-8 -*-
"""统一绘图规范(沿用既有 Maple/Python 图幅口径)

规范要点
--------
* 图幅 500x400 像素: figsize=(5, 4) 英寸 x dpi=100(与 Maple size=[500,400] 一致);
  出版级输出另存 300dpi, 比例不变。
* 配色: 红/蓝/绿三色为主, 按 COLOR_CYCLE 顺序循环; 标记点用填充圆点。
* 线型: 实线 / 点画线 / 虚线。
* 图例: 放在坐标框内部顶部(无边框、横排), 顶部预留窄空白带, 不与曲线重叠。
* 数学标签用 LaTeX, 空格写在 $ 之外(如 r"Parameter $c$")。
* 同时输出 PNG 与 SVG。
"""
from __future__ import annotations

import os
import re
from itertools import combinations

import numpy as np
import matplotlib
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

# 交互显示由 GUI 决定后端; 此处只保证"后端无关"地创建 Figure,
# 使绘图可在后台线程完成, 主线程再挂到 TkAgg 画布上显示。
try:
    matplotlib.use("TkAgg")
except Exception:  # pragma: no cover
    matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402  (供外部 show/交互使用)
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401,E402

# ---------------- 全局字体/风格 ----------------
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman", "SimSun", "DejaVu Serif"]
plt.rcParams["mathtext.fontset"] = "stix"
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.size"] = 12

# ---------------- 配色(取自既有参考图采样值) ----------------
RED = (1.00, 0.00, 0.00)
BLUE = (0.00, 0.0, 1.0)      # 纯蓝 #0000ff, 与 Maple 参考图 7-B.png 的蓝曲线一致
GREEN = (14 / 255, 128 / 255, 3 / 255)
BLACK = (0.0, 0.0, 0.0)
GRAY = (0.45, 0.45, 0.45)
COLOR_CYCLE = [RED, BLUE, GREEN, (0.576, 0.439, 0.859), (0.65, 0.16, 0.16),
               (0.0, 0.5, 0.5), (1.0, 0.0, 1.0), (0.55, 0.55, 0.55)]
LINE_CYCLE = ["-", "-.", "--", ":", (0, (10, 3)), (0, (6, 3, 1, 3))]

FIG_INCH = (5.0, 4.0)        # 500x400 @100dpi
FIG_INCH1 = (5.0, 5.0)        # 500x500 @100dpi
DPI_SCREEN = 100
DPI_EXPORT = 300


# ======================================================================
# 绘图样式 (v1.2 新增): 可由界面「绘图设置」页签在运行时覆盖
# ======================================================================
# 设计要点
# ---------
# 1. 默认样式 **逐项复刻** 上方常量, 因此默认状态下绘图结果与 v1.1
#    完全一致(零回归) —— 这是本节唯一的硬约束。
# 2. 模块级常量保留但不再被绘图函数直接引用; 绘图函数统一走 active_style()。
# 3. 用一个可变的全局 _STYLE, 由 set_style() 替换; 并用 context manager
#    style_context() 保证异常/嵌套时也能还原, 避免样式泄漏到后续计算。
import copy as _copy


# matplotlib 的命名色(基本表 + 常用扩展), 供颜色输入框直接填 "red"/"black"
NAMED_COLORS = {
    "black": "#000000", "white": "#ffffff", "red": "#ff0000",
    "green": "#008000", "blue": "#0000ff", "yellow": "#ffff00",
    "cyan": "#00ffff", "magenta": "#ff00ff", "gray": "#808080",
    "grey": "#808080", "orange": "#ffa500", "purple": "#800080",
    "brown": "#a52a2a", "pink": "#ffc0cb", "darkred": "#8b0000",
    "darkblue": "#00008b", "darkgreen": "#006400", "darkgray": "#a9a9a9",
    "lightgray": "#d3d3d3", "lightblue": "#add8e6", "navy": "#000080",
    "olive": "#808000", "teal": "#008080", "silver": "#c0c0c0",
    "maroon": "#800000", "lime": "#00ff00", "aqua": "#00ffff",
    "fuchsia": "#ff00ff",
}

# 中文色名 -> 十六进制(方便界面直接填中文)
CN_COLORS = {
    "黑": "#000000", "白": "#ffffff", "红": "#ff0000", "绿": "#008000",
    "蓝": "#0000ff", "黄": "#ffff00", "青": "#00ffff", "品红": "#ff00ff",
    "灰": "#808080", "橙": "#ffa500", "紫": "#800080", "棕": "#a52a2a",
    "粉": "#ffc0cb", "深红": "#8b0000", "深蓝": "#00008b", "浅灰": "#d3d3d3",
}

# 界面颜色下拉框的常用色(按用户习惯排序; 其余颜色仍可手动输入,
# 支持 #rrggbb / #rgb / "r,g,b" / 英文色名 / 中文色名, 见 _hex2rgb)
COMMON_COLORS = [
    "red", "blue", "magenta", "green", "OrangeRed", "black",
    "DeepPink", "DarkGreen", "cyan", "orange", "purple", "gold",
    "brown", "pink", "navy", "teal", "crimson", "chocolate",
    "gray", "white",
]


def _hex2rgb(h):
    """颜色输入 -> (r, g, b) 0~1 元组

    支持的写法(大小写不敏感, 前后空格可省):
      1. #rrggbb / #rgb            如 #ff0000 / #f00
      2. "r,g,b" 0~255 十进制      如 255,0,0 (中文逗号亦可)
      3. 英文色名                  内置表 + matplotlib CSS4 全表
                                   (red / OrangeRed / DeepPink / DarkGreen ...)
      4. 中文色名                  黑/红/蓝/品红/深红 ...
      5. (r, g, b) 0~1 元组/列表
    """
    if isinstance(h, (tuple, list)):
        return tuple(float(v) for v in h[:3])
    s = str(h).strip()
    # 中文色名
    if s in CN_COLORS:
        s = CN_COLORS[s]
    low = s.lower()
    if low in NAMED_COLORS:
        s = NAMED_COLORS[low]
    else:
        # 回落到 matplotlib CSS4 全表: 覆盖 OrangeRed / DeepPink / DarkGreen
        # 等全部 CSS 颜色名(matplotlib 本就是本模块依赖, 不引入新负担)
        try:
            from matplotlib.colors import CSS4_COLORS as _css4
            if low in _css4:
                s = _css4[low]
        except Exception:
            pass
    # "r,g,b" 0~255 十进制写法(兼容中文逗号)
    m = re.match(r"^(\d{1,3})\s*[,，]\s*(\d{1,3})\s*[,，]\s*(\d{1,3})$", s)
    if m:
        vals = [int(v) for v in m.groups()]
        if all(0 <= v <= 255 for v in vals):
            return tuple(v / 255.0 for v in vals)
        raise ValueError(f"RGB 分量超出 0~255: {h!r}")
    s = s.lstrip("#")
    if len(s) == 3:
        s = "".join(c * 2 for c in s)
    if len(s) != 6:
        raise ValueError(f"无法解析颜色: {h!r}")
    return tuple(int(s[i:i + 2], 16) / 255.0 for i in (0, 2, 4))


# 配色方案: 每套给出 >=6 个主色 + 黑色/灰色, 保证多曲线循环不重复
PALETTES = {
    "经典红蓝绿": {
        "colors": [RED, BLUE, GREEN, (0.576, 0.439, 0.859),
                   (0.65, 0.16, 0.16), (0.0, 0.5, 0.5)],
        "note": "v1.1 默认, 取自 Maple 参考图采样值",
    },
    "色盲友好": {
        "colors": [(0.0, 0.447, 0.698), (0.835, 0.369, 0.0),
                   (0.0, 0.620, 0.451), (0.796, 0.235, 0.510),
                   (0.337, 0.0, 0.639), (0.941, 0.894, 0.0)],
        "note": "Okabe-Ito, 灰度打印与红绿色盲均可区分",
    },
    "深色背景": {
        "colors": [(1.000, 0.623, 0.098), (0.301, 0.745, 0.933),
                   (0.792, 0.921, 0.710), (1.000, 0.000, 0.000),
                   (0.580, 0.403, 0.741), (0.301, 0.301, 0.000)],
        "note": "深色底浅色线, 需配合背景色设为深色",
    },
    "黑白印刷": {
        "colors": [(0.0, 0.0, 0.0), (0.35, 0.35, 0.35),
                   (0.65, 0.65, 0.65), (0.2, 0.2, 0.2),
                   (0.5, 0.5, 0.5), (0.8, 0.8, 0.8)],
        "note": "靠线型与灰阶区分曲线, 适合黑白复印",
    },
}

# 字体方案
FONTS = {
    "Times/宋体": {"family": "serif",
                  "serif": ["Times New Roman", "SimSun", "DejaVu Serif"],
                  "mathtext": "stix", "note": "v1.1 默认, 衬线, 论文插图风格"},
    "Arial/黑体": {"family": "sans-serif",
                  "sans-serif": ["Arial", "Microsoft YaHei", "DejaVu Sans"],
                  "mathtext": "dejavusans", "note": "无衬线, 屏幕阅读清晰"},
    "DejaVu Sans": {"family": "sans-serif",
                    "sans-serif": ["DejaVu Sans"],
                    "mathtext": "dejavusans", "note": "跨平台最稳妥"},
    "STIX": {"family": "serif", "serif": ["STIXGeneral", "DejaVu Serif"],
             "mathtext": "stix", "note": "与数学公式风格统一"},
}


# ---- 中文字形兜底 ------------------------------------------------------
# Times New Roman / Arial / DejaVu 都没有汉字与 ⇒ 等字形, 标题里一旦出现中文
# 就会渲染成方框(豆腐块)。matplotlib 的 font.serif / font.sans-serif 是
# "按顺序找第一个全命中的字体", 所以只要首选字体命中就不再往后回退。
# 这里把本机实际存在的中文字体**追加到链尾**(不改变首选), 只在首选缺字时
# 才生效 —— 现有图的分数字体观感完全不变, 但以后误加中文也不会再乱码。
_CJK_CANDIDATES = {
    "serif": ["SimSun", "NSimSun", "FangSong", "KaiTi"],
    "sans-serif": ["Microsoft YaHei", "SimHei", "SimSun", "NSimSun"],
}
_CJK_AVAILABLE = None


def _cjk_available():
    """探测本机实际可用的中文字体(只探一次, 结果缓存)"""
    global _CJK_AVAILABLE
    if _CJK_AVAILABLE is None:
        try:
            from matplotlib import font_manager as _fm
            names = {f.name for f in _fm.fontManager.ttflist}
        except Exception:
            names = set()
        _CJK_AVAILABLE = {k: [c for c in v if c in names]
                          for k, v in _CJK_CANDIDATES.items()}
    return _CJK_AVAILABLE


def _append_cjk_fallback(rcparams):
    """把可用中文字体追加到 serif / sans-serif 回退链末尾(幂等)"""
    avail = _cjk_available()
    for key in ("serif", "sans-serif"):
        extra = avail.get(key) or []
        if not extra:
            continue
        cur = list(rcparams.get(f"font.{key}", []) or [])
        merged = cur + [f for f in extra if f not in cur]
        rcparams[f"font.{key}"] = merged

# 图例位置
LEGEND_POS = {
    "框内顶部": "upper center",
    "框外顶部": "upper center bbox",
    "左上角": "upper left",
    "右上角": "upper right",
    "右下角": "lower right",
    "左下角": "lower left",
    "框外右侧": "center left bbox",
    "不显示": None,
}

# 图例边框样式(图例边框选项 新增): 中文标签 -> (框线型, 框线宽)
#   "无" = **不画图例框**(连底板也没有) —— 这是默认, 也是解决"十字坐标轴
#   带箭头时图例把轴遮住"的关键: 没有不透明白底, 轴线与刻度不被盖住。
#   其余各项 = 画框, 并指定框线的线型与粗细。
#   ⚠️ 历史行为: matplotlib 的 legend 默认 frameon=True, 且不透明底板会
#   压住坐标轴 —— 旧版 top_legend 的 frameon=False 参数没有真正写进
#   leg_kw, 所以图例一直带着默认的浅灰框。这里改为由样式显式控制。
LEGEND_FRAMES = {
    "无": None,
    "细线": ("-", 0.5),
    "中等": ("-", 1.2),
    "粗线": ("-", 2.0),
    "虚线": ("--", 1.0),
    "点划线": ("-.", 1.0),
}

# 线型方案
LINE_STYLES = {
    "实线/点画线/虚线": ["-", "-.", "--", ":", (0, (10, 3)), (0, (6, 3, 1, 3))],
    "全实线": ["-"] * 6,
    "实线/虚线": ["-", "--"] * 3,
    "灰阶区分": ["-", "-.", "--", ":", (0, (5, 1)), (0, (3, 1, 1, 1))],
}

# 单条线型的可选值(供「按初值点逐条设置」下拉用; 显示名 -> matplotlib 线型)
SINGLE_LINESTYLES = {
    "实线": "-",
    "虚线": "--",
    "点线": ":",
    "点划线": "-.",
    "长短点线": (0, (3, 1, 1, 1)),
    "长虚线": (0, (10, 3)),
}

# 坐标轴线型(供「坐标轴样式」下拉用)
AXIS_LINESTYLES = {
    "实线": "-",
    "虚线": "--",
    "点线": ":",
    "点划线": "-.",
}

# 坐标轴框型: 内部值 -> 界面显示名
# 'cross' = 十字形(只画过原点的 x/y 轴), 数学论文的标准画法
AXIS_FRAMES = {
    "boxed": "四边框",
    "left_bottom": "左下框",
    "cross": "十字形(过原点)",
    "none": "无边框",
}

# ======================================================================
# 两级配置: 按图类型设坐标轴, 按初值点设曲线
# ======================================================================
# 需求: 界面上「坐标轴设置」逐图类型可配,「图形设置」逐初值点可配。
# 故样式模型 = 全局基准 + 图类型覆盖(坐标轴) + 初值点覆盖(曲线)。
#
# FIG_KINDS 登记全部出图类型, 顺序即界面表格列顺序; key 与各绘图函数的
# fig_kind 参数对应。未在样式里配置的图类型自动回落到全局基准, 因此
# 新增图类型时无需改动样式代码。

FIG_KINDS = [
    ("time", "时序图"),
    ("phase2d", "相平面图"),
    ("phase3d", "三维相图"),
    ("poincare", "庞加莱截面"),
    ("bifurcation", "分岔图"),
    ("lyapunov", "Lyapunov 指数谱"),
    # 注: Kaplan-Yorke 维数**不出独立图** —— D_L 只出现在 Lyapunov 谱的
    # 报告文本与 CSV 里(见 runner.kaplan_yorke_dimension /
    # export_lyapunov_csv), 原先登记的 plot_kaplan_yorke 从未被调用。
    # 既然不出图, 就不该在「绘图设置」里给它一行坐标轴选项, 故不登记。
    ("power", "功率谱"),
    ("basin", "吸引子盆"),
    ("plane", "双参数扫描平面"),
    ("boxdim", "盒计数维"),
]

FIG_KIND_LABELS = {k: lbl for k, lbl in FIG_KINDS}

# 界面「初值点」逐条设置的行数(超出后循环复用最后一条)
N_SERIES_SLOTS = 6


class AxisStyle:
    """某一类图的坐标轴设置(样式/粗细/颜色)

    frame 取值(数学论文里常见的几种):
      'boxed'   四边框(默认, v1.1 旧观感)
      'left_bottom' 仅左、下两框(常用于分岔图/相图)
      'cross'   **十字形**: 只画过原点的 x 轴与 y 轴, 四框全隐。
                数学手绘/教科书的标准画法, 适合相图与分岔图。
      'none'    四框全隐(留刻度, 用于纯散点/参数平面)
    """

    def __init__(self, boxed=True, linestyle="-", linewidth=None,
                 color="black", tick_labelsize=None, enabled=True,
                 frame=None, arrow=False):
        self.enabled = bool(enabled)      # False = 该图类型不应用坐标轴定制
        # frame 优先; 未给时由旧的 boxed 布尔量推导(向后兼容)
        if frame is None:
            frame = "boxed" if boxed else "left_bottom"
        if frame not in AXIS_FRAMES:
            raise ValueError(f"坐标轴样式 '{frame}' 不合法, 可选 "
                             f"{list(AXIS_FRAMES)}")
        self.frame = frame
        self.boxed = (frame == "boxed")    # 保留旧属性, 供既有代码读取
        self.linestyle = str(linestyle)   # 见 AXIS_LINESTYLES
        self.linewidth = linewidth        # None = 跟随全局坐标轴线宽
        self.color = str(color)           # 任意 matplotlib 颜色
        self.tick_labelsize = tick_labelsize   # None = 跟随全局字号
        self.arrow = bool(arrow)          # 十字形时是否在轴端加箭头

    @property
    def is_default(self):
        """是否与内置默认一致(界面据此显示「默认」)"""
        return (self.enabled and self.frame == "boxed"
                and self.linestyle == "-" and self.linewidth is None
                and str(self.color) == "black"
                and self.tick_labelsize is None and not self.arrow)

    def to_dict(self):
        return {"enabled": self.enabled, "boxed": self.boxed,
                "frame": self.frame, "arrow": self.arrow,
                "linestyle": self.linestyle, "linewidth": self.linewidth,
                "color": self.color, "tick_labelsize": self.tick_labelsize}

    def copy(self):
        return AxisStyle(**self.to_dict())

    def describe(self):
        return (f"{'四边框' if self.boxed else '左下框'} / {self.linestyle} / "
                f"{'默认粗细' if self.linewidth is None else format(self.linewidth, 'g')}"
                f" / {self.color}")


class SeriesStyle:
    """某一个初值点对应曲线的设置(颜色/线型/粗细/标记)"""

    def __init__(self, color=None, linestyle=None, linewidth=None,
                 marker=None, markersize=None, markevery=None,
                 legend_label=""):
        self.color = color                 # None = 跟随配色方案
        self.linestyle = linestyle         # None = 跟随线型方案
        self.linewidth = linewidth         # None = 跟随全局线宽
        self.marker = marker               # None/"" = 不画标记
        # 标记大小与间隔(留空 = 跟随全局 marker_size / 每点都画)
        # 灰度印刷时靠标记形状区分曲线, 间隔太大则标记稀疏到看不出形状,
        # 太小则糊成一片, 故单独开放这两个量。
        self.markersize = markersize
        self.markevery = markevery
        # 初值点图例字母(「图形设置」页逐初值点): 空串 = 默认标签; 非空 = 覆盖
        self.legend_label = legend_label

    def to_dict(self):
        return {"color": self.color, "linestyle": self.linestyle,
                "linewidth": self.linewidth, "marker": self.marker,
                "markersize": self.markersize, "markevery": self.markevery,
                "legend_label": self.legend_label}

    def copy(self):
        return SeriesStyle(**self.to_dict())

    @property
    def is_default(self):
        return (self.color is None and self.linestyle is None
                and self.linewidth is None and not self.marker
                and self.markersize is None and self.markevery is None)




# 散点图点型(庞加莱截面/映射、分岔图): 中文标签 -> (matplotlib 标记, 是否实心)
# 空心 = markerfacecolor 置 "none", 只留边框描线
SCATTER_MARKERS = {
    "点": (".", True),
    "圆圈": ("o", True),
    "空心圆圈": ("o", False),
    "实心三角形": ("^", True),
    "空心三角形": ("^", False),
    "下三角形": ("v", True),
    "空心下三角形": ("v", False),
    "左三角形": ("<", True),
    "右三角形": (">", True),
    "实心正方形": ("s", True),
    "空心正方形": ("s", False),
    "实心菱形": ("D", True),
    "空心菱形": ("D", False),
    "实心五边形": ("p", True),
    "空心五边形": ("p", False),
    "实心六边形": ("h", True),
    "空心六边形": ("h", False),
    "八边形": ("8", True),
    "加号": ("+", True),
    "叉号": ("x", True),
    "实叉号": ("X", True),
    "星号": ("*", True),
    "竖线": ("|", True),
    "横线": ("_", True),
}

# 折线上的标记形状(「特殊设置」页): 中文标签 -> matplotlib 标记符号
# 与 SCATTER_MARKERS 的区别: 这里是**折线**上的标记, 只需符号本身,
# 不涉及填充/空心(折线上画空心圈会显得断开, 一律实心)。
# 灰度印刷时靠形状区分曲线, 故提供形状差异明显的这一组。
#
# ⚠️「无」用字符串 "None" 而非 Python 的 None: matplotlib 里 marker=None
# 表示"用 rcParams 默认值"(全局「曲线标记点」开着就仍会画点), 而字符串
# "None" 才是**显式关闭**标记。二者语义不同, 不可混用。
NO_MARKER = "None"

LINE_MARKERS = {
    "无": NO_MARKER,
    "圆圈": "o",
    "方块": "s",
    "上三角": "^",
    "下三角": "v",
    "左三角": "<",
    "右三角": ">",
    "菱形": "D",
    "五边形": "p",
    "六边形": "h",
    "加号": "+",
    "叉号": "x",
    "星号": "*",
    "竖线": "|",
    "横线": "_",
}




def _opt_float(v):
    """空串/None -> None, 其余转 float(转换失败也回 None, 不打断用户)"""
    if v is None or v == "":
        return None
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _scatter_color(color, fallback):
    """散点颜色解析: None -> 配色方案首色; 字符串 -> _hex2rgb(失败保持原样)"""
    if color is None:
        return fallback
    if isinstance(color, str):
        try:
            return _hex2rgb(color)
        except Exception:
            return color
    return color


def _default_axis_styles():
    """所有图类型的坐标轴都用内置默认(与 v1.1 视觉一致)"""
    return {key: AxisStyle() for key, _lbl in FIG_KINDS}


def _default_series_styles():
    """所有初值点都跟随全局(与 v1.1 视觉一致)"""
    return [SeriesStyle() for _ in range(N_SERIES_SLOTS)]


class PlotStyle:
    """绘图样式: 全局基准 + 按图类型(坐标轴) + 按初值点(曲线) 两级覆盖

    优先级(后者覆盖前者):
        全局基准  ->  axis_styles[fig_kind]  ->  series_styles[i]
    """

    FIELDS = (
        ("palette", "配色方案"),
        ("font", "字体方案"),
        ("font_size", "正文字号"),
        ("line_width", "曲线线宽"),
        ("line_styles", "线型方案"),
        ("legend_pos", "图例位置"),
        ("legend_frame", "图例边框"),
        ("legend_size", "图例字号"),
        ("axes_linewidth", "坐标轴线宽"),
        ("show_grid", "显示网格"),
        ("grid_alpha", "网格透明度"),
        ("background", "背景色"),
        ("markers", "曲线标记点"),
        ("marker_size", "标记点大小"),
        ("title_size", "标题字号"),
        ("tick_dir", "刻度方向"),
        ("pc_marker", "庞加莱点型"),
        ("pc_color", "庞加莱颜色"),
        ("pc_size", "庞加莱点大小"),
        ("pc_marker2", "庞加莱点型2(初值点2)"),
        ("pc_color2", "庞加莱颜色2(初值点2)"),
        ("pc_size2", "庞加莱点大小2(初值点2)"),
        ("bf_marker", "分岔点型"),
        ("bf_color", "分岔颜色"),
        ("bf_size", "分岔点大小"),
        ("bf_marker2", "分岔点型2(初值点2)"),
        ("bf_color2", "分岔颜色2(初值点2)"),
        ("bf_size2", "分岔点大小2(初值点2)"),
        ("pl_neg_color", "参数平面·负值区颜色"),
        ("pl_pos_color", "参数平面·正值区颜色"),
    )

    def __init__(self, **kw):
        self.palette = kw.get("palette", "经典红蓝绿")
        self.font = kw.get("font", "Times/宋体")
        self.font_size = float(kw.get("font_size", 12))
        # v1.1 曲线基准线宽是 1.0(各绘图函数里写死的 lw=1.0),
        # 坐标轴线宽是 1.4(style_axes 的默认)。这里分别沿用, 保证默认
        # 状态下出图与 v1.1 完全一致。
        self.line_width = float(kw.get("line_width", 1.0))
        self.line_styles = kw.get("line_styles", "实线/点画线/虚线")
        self.legend_pos = kw.get("legend_pos", "框内顶部")
        # 图例边框样式; 默认"无"= 不画框(也不画底板),
        # 避免十字坐标轴带箭头时图例把轴线与刻度遮住。
        self.legend_frame = kw.get("legend_frame", "无")
        self.legend_size = float(kw.get("legend_size", 11))
        self.axes_linewidth = float(kw.get("axes_linewidth", 1.4))
        self.show_grid = bool(kw.get("show_grid", False))
        self.grid_alpha = float(kw.get("grid_alpha", 0.4))
        self.background = str(kw.get("background", "white"))
        self.markers = bool(kw.get("markers", False))
        self.marker_size = float(kw.get("marker_size", 3.0))
        self.title_size = float(kw.get("title_size", 11))
        self.tick_dir = str(kw.get("tick_dir", "out"))
        # ---- 散点图(庞加莱截面/映射、分岔图)的点型/颜色/大小 ----
        # 默认值与 v1.3.1 的写死值一致, 保证默认出图不变:
        #   庞加莱: 点 "." 黑 大小留空(映射 6.0 / 截面 8.0 各用内置默认)
        #   分岔:   圆圈 "o" 黑 大小留空(1.2)
        # 颜色留空 = 跟随配色方案首色; 大小留空 = 各图内置默认。
        self.pc_marker = str(kw.get("pc_marker", "点"))
        self.pc_color = kw.get("pc_color", "黑")
        self.pc_size = _opt_float(kw.get("pc_size"))
        # ---- 庞加莱·初值点2 的点型/颜色/大小 (v1.6.x 新增) ----
        # 仅多初值(初值框 >=2 行)时作用于第 2 组曲线, 且只覆盖手动填写的项;
        # 三项都留空 = 沿用初值点1 的样式与配色循环, 默认状态出图与旧版逐点一致。
        self.pc_marker2 = str(kw.get("pc_marker2", "") or "")
        self.pc_color2 = str(kw.get("pc_color2", "") or "")
        self.pc_size2 = _opt_float(kw.get("pc_size2"))
        self.bf_marker = str(kw.get("bf_marker", "圆圈"))
        self.bf_color = kw.get("bf_color", "黑")
        self.bf_size = _opt_float(kw.get("bf_size"))
        # ---- 分岔图·初值点2 的点型/颜色/大小 (v3.6.3 新增) ----
        # 仅多初值(初值框 >=2 行)时作用于第 2 组曲线, 且只覆盖手动填写的项;
        # 三项都留空 = 沿用初值点1 的样式与配色循环, 默认状态出图与旧版逐点一致。
        self.bf_marker2 = str(kw.get("bf_marker2", "") or "")
        self.bf_color2 = str(kw.get("bf_color2", "") or "")
        self.bf_size2 = _opt_float(kw.get("bf_size2"))
        # ---- 参数平面(双参数扫描)负/正两块色区的颜色 (v1.5.2 新增) ----
        # 参数平面是 pcolormesh 热图, 画面主体就是指标场本身, 用户最常
        # 定制的就是"混沌区(λ₁>0)显什么色、周期区(λ₁<0)显什么色"。
        # 两端各留一个颜色, 中间过渡色固定近白 —— 保证 λ₁=0 的黑色
        # 等值线在任何配色下都仍然可读。
        # 留空 = 用内置色标(RdBu_r 蓝-白-红 / viridis), 保证默认状态下
        # 出图与旧版**逐像素一致**。
        self.pl_neg_color = str(kw.get("pl_neg_color", "") or "")
        self.pl_pos_color = str(kw.get("pl_pos_color", "") or "")
        # ---- 两级覆盖: 坐标轴按图类型, 曲线按初值点 ----
        # 注意: 允许传入 dict(load_style 从 JSON 读回的就是 dict),
        # 直接传对象也要支持 —— 两者混用时以 dict 为准。
        raw_axis = kw.get("axis_styles") or _default_axis_styles()
        self.axis_styles = {
            key: (v if isinstance(v, AxisStyle) else AxisStyle(**v))
            for key, v in raw_axis.items()
        }
        # 补齐缺失的图类型, 避免取样式时 KeyError
        for key, _lbl in FIG_KINDS:
            self.axis_styles.setdefault(key, AxisStyle())
        raw_series = kw.get("series_styles") or _default_series_styles()
        self.series_styles = [
            (s if isinstance(s, SeriesStyle) else SeriesStyle(**s))
            for s in raw_series
        ]
        while len(self.series_styles) < N_SERIES_SLOTS:
            self.series_styles.append(SeriesStyle())

        # ---- 坐标轴标志线 / 标志点 (v1.22.0 新增, 由「特殊设置」页签驱动) ----
        # 默认全部关闭(ann_*_enable=False): 不影响任何既有出图, 与 v1.21 逐点一致。
        #   横轴标志线 = 在 x 轴给定位置画竖线(x=const);
        #   纵轴标志线 = 在 y 轴给定位置画横线(y=const);
        #   标志点     = 在给定 (x, y) 处画散点。
        # 三者各自带独立的「启用」总开关, 互不干扰。texts 非空时用手写文字(手动),
        # 为空时按坐标值自动标注(自动) —— 自动/手动兼顾。颜色/线型/粗细/点型
        # 可在「特殊设置」页细调; 颜色解析复用 _scatter_color(非法值回落默认红)。
        self.ann_x_enable = bool(kw.get("ann_x_enable", False))
        self.ann_x_lines = list(kw.get("ann_x_lines", []) or [])
        self.ann_x_texts = list(kw.get("ann_x_texts", []) or [])
        self.ann_x_ls = str(kw.get("ann_x_ls", "-") or "-")
        self.ann_x_color = str(kw.get("ann_x_color", "#c0392b") or "#c0392b")
        self.ann_x_lw = _opt_float(kw.get("ann_x_lw")) or 0.8
        self.ann_y_enable = bool(kw.get("ann_y_enable", False))
        self.ann_y_lines = list(kw.get("ann_y_lines", []) or [])
        self.ann_y_texts = list(kw.get("ann_y_texts", []) or [])
        self.ann_y_ls = str(kw.get("ann_y_ls", "-") or "-")
        self.ann_y_color = str(kw.get("ann_y_color", "#c0392b") or "#c0392b")
        self.ann_y_lw = _opt_float(kw.get("ann_y_lw")) or 0.8
        self.ann_p_enable = bool(kw.get("ann_p_enable", False))
        self.ann_p_points = list(kw.get("ann_p_points", []) or [])
        self.ann_p_texts = list(kw.get("ann_p_texts", []) or [])
        self.ann_p_marker = str(kw.get("ann_p_marker", "o") or "o")
        self.ann_p_color = str(kw.get("ann_p_color", "#c0392b") or "#c0392b")
        self.ann_p_ms = _opt_float(kw.get("ann_p_ms")) or 5.0

    # ---- 派生属性 ----
    @property
    def colors(self):
        """主色循环列表(含兜底色)"""
        pal = PALETTES.get(self.palette) or PALETTES["经典红蓝绿"]
        return list(pal["colors"]) + list(COLOR_CYCLE)

    @property
    def linestyles(self):
        return list(LINE_STYLES.get(self.line_styles)
                    or LINE_STYLES["实线/点画线/虚线"])

    @property
    def font_cfg(self):
        return FONTS.get(self.font) or FONTS["Times/宋体"]

    @property
    def legend_loc(self):
        return LEGEND_POS.get(self.legend_pos, "upper center")

    @property
    def is_default(self):
        """是否完全等于内置默认设置(用于决定是否往报告里写一行)"""
        return self.to_dict() == DEFAULT_STYLE.to_dict()

    # ---- 两级覆盖的取值 ----
    def axis_for(self, fig_kind):
        """取某类图的坐标轴设置; 未登记则用内置默认"""
        return self.axis_styles.get(fig_kind) or AxisStyle()

    def series_for(self, index):
        """取第 index 条曲线的设置; 超出配置条数则复用最后一条"""
        if not self.series_styles:
            return SeriesStyle()
        if 0 <= index < len(self.series_styles):
            return self.series_styles[index]
        return self.series_styles[-1]

    def plane_colormap(self, sequential=False):
        """参数平面用的色标 -> matplotlib Colormap

        两端颜色都由用户指定(负值区 / 正值区), 中间过渡色固定近白:
        指标恰为 0 的地方落在近白处, 黑色等值线在其上依然清晰可读。
        任一端留空即退回内置色标 —— 两端都留空时**逐像素等同于旧版**
        (le1 -> RdBu_r, record -> viridis), 默认状态零回归。

        sequential=True 用于 record 指标: 此时指标无极性, 两端理解为
        "低值端 / 高值端", 走同一条 端-中-端 构造, 只是中间色改为
        内置 viridis 的中段色, 免得低值端与高值端之间出现一条假分界。
        """
        from matplotlib.colors import LinearSegmentedColormap
        builtin = "viridis" if sequential else "RdBu_r"
        neg, pos = self.pl_neg_color.strip(), self.pl_pos_color.strip()
        if not neg and not pos:
            return builtin                       # 默认: 内置色标原样
        # 只填一端时, 另一端借 matplotlib 定性色表的成品十六进制值。
        # 这里**不能**写 "tab10:3" 这种限定名 —— LinearSegmentedColormap
        # .from_list 走 to_rgba, 不解析 colormap 限定名, 会抛
        # ValueError: Invalid RGBA argument。
        if not neg:
            neg = "#8c564b"                      # tab10:brown
        if not pos:
            pos = "#1f77b4"                      # tab10:blue
        mid = "#f2f2f2" if not sequential else "#fde725"

        def _safe(c):
            """颜色名/十六进制 -> matplotlib 认得的写法; 认不得就换中性灰,
            绝不因一个颜色写法出错就把整张图弄挂"""
            try:
                return _hex2rgb(c)
            except Exception:
                return (0.5, 0.5, 0.5)

        return LinearSegmentedColormap.from_list(
            "dynana_plane", [_safe(neg), _safe(mid), _safe(pos)], N=256)

    def series_props(self, index, marker_cycle=False):
        """合成第 index 条曲线的绘制参数 -> (color, ls, lw, marker)

        marker_cycle: True 时标记点按"实心/空心/三角"轮换(庞加莱等
        密集散点图用), False 时只用全局的 markers 开关。
        """
        ss = self.series_for(index)
        colors = self.colors
        lstys = self.linestyles
        color = ss.color if ss.color else colors[index % len(colors)]
        # 颜色名/十六进制统一转成 RGB 元组, 避免 matplotlib 对某些名字不认
        if isinstance(color, str):
            try:
                color = _hex2rgb(color)
            except Exception:
                pass
        ls = ss.linestyle if ss.linestyle else lstys[index % len(lstys)]
        lw = ss.linewidth if ss.linewidth is not None else self.line_width
        if ss.marker:
            marker = ss.marker
        elif marker_cycle:
            marker = ("o", "s", "^")[index % 3]
        else:
            marker = "o" if self.markers else None
        return color, ls, float(lw), marker

    def to_dict(self):
        d = {k: getattr(self, k) for k, _ in self.FIELDS}
        d["axis_styles"] = {k: v.to_dict() for k, v in self.axis_styles.items()}
        d["series_styles"] = [s.to_dict() for s in self.series_styles]
        return d

    def copy(self):
        d = {k: getattr(self, k) for k, _ in self.FIELDS}
        d["axis_styles"] = {k: v.copy() for k, v in self.axis_styles.items()}
        d["series_styles"] = [s.copy() for s in self.series_styles]
        return PlotStyle(**d)

    def describe(self):
        """一行摘要, 用于报告与日志"""
        pal = PALETTES.get(self.palette, {})
        n_axis = sum(1 for v in self.axis_styles.values() if not v.is_default)
        n_series = sum(1 for s in self.series_styles if not s.is_default)
        return (f"{self.palette} / {self.font} / 字号{self.font_size:g} / "
                f"线宽{self.line_width:g} / 图例{self.legend_pos}"
                f"{f' / 逐图轴设定 {n_axis} 类' if n_axis else ''}"
                f"{f' / 逐初值点设定 {n_series} 条' if n_series else ''}"
                + (f" ({pal['note']})" if pal.get("note") else ""))

    def validate(self):
        """校验取值合法性, 返回错误信息列表(空 = 合法)"""
        errs = []
        if self.palette not in PALETTES:
            errs.append(f"配色方案 '{self.palette}' 不存在")
        if self.font not in FONTS:
            errs.append(f"字体方案 '{self.font}' 不存在")
        if self.line_styles not in LINE_STYLES:
            errs.append(f"线型方案 '{self.line_styles}' 不存在")
        if self.legend_pos not in LEGEND_POS:
            errs.append(f"图例位置 '{self.legend_pos}' 不存在")
        if self.legend_frame not in LEGEND_FRAMES:
            errs.append(f"图例边框 '{self.legend_frame}' 不存在")
        if not (4 <= self.font_size <= 30):
            errs.append("正文字号应在 4~30 之间")
        if not (0.2 <= self.line_width <= 8):
            errs.append("曲线线宽应在 0.2~8 之间")
        if not (0.2 <= self.axes_linewidth <= 8):
            errs.append("坐标轴线宽应在 0.2~8 之间")
        if not (0.0 <= self.grid_alpha <= 1.0):
            errs.append("网格透明度应在 0~1 之间")
        try:
            _hex2rgb(self.background)
        except Exception:
            errs.append(f"背景色 '{self.background}' 不是合法颜色")
        # --- 散点图(庞加莱/分岔)的点型/颜色/大小 ---
        for tag, mk, col, sz in (
                ("庞加莱", self.pc_marker, self.pc_color, self.pc_size),
                ("分岔", self.bf_marker, self.bf_color, self.bf_size)):
            if mk not in SCATTER_MARKERS:
                errs.append(f"{tag}点型 '{mk}' 不存在")
            if col:
                try:
                    _hex2rgb(col)
                except Exception:
                    errs.append(f"{tag}颜色 '{col}' 不是合法颜色")
            if sz is not None and not (0.2 <= sz <= 20):
                errs.append(f"{tag}点大小应在 0.2~20 之间")
        # --- 分岔图·初值点2 的点型/颜色/大小 (v3.6.3): 留空 = 沿用初值点1 ---
        if self.bf_marker2 and self.bf_marker2 not in SCATTER_MARKERS:
            errs.append(f"分岔2点型 '{self.bf_marker2}' 不存在")
        if self.bf_color2:
            try:
                _hex2rgb(self.bf_color2)
            except Exception:
                errs.append(f"分岔2颜色 '{self.bf_color2}' 不是合法颜色")
        if self.bf_size2 is not None and not (0.2 <= self.bf_size2 <= 20):
            errs.append("分岔2点大小应在 0.2~20 之间")
        # --- 参数平面负/正两块色区的颜色 (v1.5.2) ---
        for tag, col in (("参数平面·负值区", self.pl_neg_color),
                         ("参数平面·正值区", self.pl_pos_color)):
            if col:
                try:
                    _hex2rgb(col)
                except Exception:
                    errs.append(f"{tag}颜色 '{col}' 不是合法颜色")
        # --- 逐初值点的曲线设置 ---
        for i, s in enumerate(self.series_styles, 1):
            if s.color:
                try:
                    _hex2rgb(s.color)
                except Exception:
                    errs.append(f"初值点{i}的颜色 '{s.color}' 不是合法颜色")
            if s.linestyle and s.linestyle not in SINGLE_LINESTYLES.values():
                errs.append(f"初值点{i}的线型 '{s.linestyle}' 不合法")
            if s.linewidth is not None and not (0.2 <= float(s.linewidth) <= 8):
                errs.append(f"初值点{i}的粗细应在 0.2~8 之间")
        # --- 逐图类型的坐标轴设置 ---
        for key, lbl in FIG_KINDS:
            a = self.axis_styles.get(key)
            if a is None:
                continue
            if a.linestyle not in AXIS_LINESTYLES.values():
                errs.append(f"「{lbl}」坐标轴线型 '{a.linestyle}' 不合法")
            if a.linewidth is not None and not (0.2 <= float(a.linewidth) <= 8):
                errs.append(f"「{lbl}」坐标轴粗细应在 0.2~8 之间")
            if a.color:
                try:
                    _hex2rgb(a.color)
                except Exception:
                    errs.append(f"「{lbl}」坐标轴颜色 '{a.color}' 不是合法颜色")
            if getattr(a, "frame", "boxed") not in AXIS_FRAMES:
                errs.append(f"「{lbl}」坐标轴样式 "
                            f"'{getattr(a, 'frame', '?')}' 不合法")
            if a.tick_labelsize is not None and \
                    not (4 <= float(a.tick_labelsize) <= 30):
                errs.append(f"「{lbl}」坐标轴字号应在 4~30 之间")
        return errs

    def apply_rcparams(self):
        """把字体/字号等写入全局 rcParams(每次建图前调用, 保证生效)"""
        fc = self.font_cfg
        plt.rcParams["font.family"] = fc["family"]
        for key in ("serif", "sans-serif"):
            if key in fc:
                plt.rcParams[f"font.{key}"] = list(fc[key])
        _append_cjk_fallback(plt.rcParams)
        plt.rcParams["mathtext.fontset"] = fc["mathtext"]
        plt.rcParams["axes.unicode_minus"] = False
        plt.rcParams["font.size"] = self.font_size
        plt.rcParams["axes.linewidth"] = self.axes_linewidth


# 默认样式 / 当前激活的样式
DEFAULT_STYLE = PlotStyle()
_STYLE = DEFAULT_STYLE


def active_style():
    """返回当前激活的样式对象(可原地修改后调用 set_style)"""
    return _STYLE


def set_style(style):
    """激活一个样式(传 None 恢复默认)"""
    global _STYLE
    if style is None:
        _STYLE = DEFAULT_STYLE
    elif isinstance(style, PlotStyle):
        _STYLE = style
    elif isinstance(style, dict):
        _STYLE = PlotStyle(**style)
    else:
        raise TypeError(f"style 应为 PlotStyle / dict / None, 实际 {type(style)}")
    _STYLE.apply_rcparams()
    return _STYLE


def reset_style():
    return set_style(None)


class style_context:
    """临时样式上下文管理器:

        with style_context(PlotStyle(palette="色盲友好")):
            ... 出图 ...

    退出时(含异常)自动还原, 避免样式泄漏到后续计算。
    """

    def __init__(self, style):
        self.new = style
        self.old = None

    def __enter__(self):
        self.old = active_style()
        return set_style(self.new)

    def __exit__(self, *exc):
        set_style(self.old)
        return False


def save_style(path, style=None):
    """把样式存成 JSON(便于复用/随论文归档)

    style 缺省为当前激活的样式; 也可显式传一个 PlotStyle 存别的样式。
    """
    import json
    st = style_kwarg(style)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(st.to_dict(), fh, ensure_ascii=False, indent=2)
    return path


def load_style(path):
    """从 JSON 载入样式并激活"""
    import json
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    # 注意: 必须放行 axis_styles / series_styles 两级覆盖, 否则往返后
    # 逐图/逐曲线的设置会被静默丢掉。
    allowed = set(k for k, _ in PlotStyle.FIELDS) | {"axis_styles",
                                                     "series_styles"}
    st = PlotStyle(**{k: v for k, v in data.items() if k in allowed})
    errs = st.validate()
    if errs:
        raise ValueError("样式文件含非法取值: " + "; ".join(errs))
    return set_style(st)


def style_kwarg(style=None):
    """给绘图函数的统一入口: 返回该次绘图应使用的样式对象"""
    return style if isinstance(style, PlotStyle) else active_style()


def new_fig(size=FIG_INCH, dpi=DPI_SCREEN, three_d=False, style=None):
    """新建图窗, 默认 500x400 像素

    用 matplotlib.figure.Figure 而不是 pyplot.figure: 前者与后端无关,
    可以在后台线程安全创建, 之后再挂到界面的 TkAgg 画布上。

    style: PlotStyle 或 None(用当前激活的全局样式)。传字典亦可。
    """
    st = style_kwarg(style)
    st.apply_rcparams()                 # 字体/字号每次建图前重申, 防止被外部改动
    fig = Figure(figsize=size, dpi=dpi)
    if st.background and st.background != "white":
        fig.patch.set_facecolor(st.background)
    if three_d:
        ax = fig.add_subplot(111, projection="3d")
    else:
        ax = fig.add_subplot(111)
    if st.background and st.background != "white":
        # 深色背景下把坐标区底色一并改掉, 并把默认黑字改为浅色
        dark = _is_dark(st.background)
        ax.set_facecolor(st.background)
        if dark:
            _apply_dark_axes(ax, three_d)
    if st.show_grid:
        _apply_grid(ax, st, three_d)
    return fig, ax


def _is_dark(color):
    """背景色是否偏暗(用于自动切换文字颜色)"""
    try:
        r, g, b = _hex2rgb(color)
    except Exception:
        return False
    # 感知亮度
    return (0.299 * r + 0.587 * g + 0.114 * b) < 0.5


def _apply_dark_axes(ax, three_d=False):
    """深色背景: 文字/刻度/轴线转浅色"""
    light = "#dddddd"
    ax.tick_params(colors=light)
    for sp in ("left", "bottom", "right", "top"):
        ax.spines[sp].set_color(light)
    ax.xaxis.label.set_color(light)
    ax.yaxis.label.set_color(light)
    if getattr(ax, "title", None) is not None:
        ax.title.set_color(light)
    if three_d:
        try:
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.set_tick_params(colors=light)
                axis.label.set_color(light)
                axis.line.set_color(light)
        except Exception:
            pass


def _apply_grid(ax, st, three_d=False):
    """按样式加网格"""
    try:
        gcolor = "#cccccc" if _is_dark(st.background) else "#b0b0b0"
        ax.grid(True, color=gcolor, alpha=st.grid_alpha, linewidth=0.6,
                linestyle="-")
        ax.set_axisbelow(True)
        if three_d:
            for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
                axis.pane.set_facecolor(st.background)
                axis.pane.set_edgecolor(gcolor)
                axis._axinfo["grid"]["color"] = gcolor
                axis._axinfo["grid"]["alpha"] = st.grid_alpha
    except Exception:
        pass


def _ensure_canvas(fig):
    """确保 Figure 有可用于存盘的 Agg 画布(不影响后续挂到 TkAgg)"""
    if getattr(fig, "canvas", None) is None:
        FigureCanvasAgg(fig)
    return fig.canvas


def _apply_3d_axes(ax, lw, ls, color, boxed, st):
    """三维轴的坐标轴线不走 spine,须经_axisinfo 设置

    Matplotlib 的 3D 轴没有 top/right 的区分, 故 boxed=False 时无法像二维那样
    "去掉上右框"; 这里退化为淡化全部轴线。
    """
    try:
        fade = "#777777" if not boxed else color
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.line.set_linewidth(lw)
            axis.line.set_color(fade)
            try:
                axis.line.set_linestyle(ls)
            except Exception:
                pass
            axis.set_tick_params(colors=color, labelsize=st.font_size)
            axis.label.set_color(color)
    except Exception:
        pass


def _apply_axis_annotations(ax, st):
    """坐标轴标志线 / 标志点 (v1.22.0)

    由 PlotStyle.ann_* 驱动的通用标注层, 在所有 2D 图上自动出现, 与分岔图
    引擎② 的 marks(自动、仅分岔图)相互独立。三类各自带「启用」总开关:
      横轴标志线 -> 在给定 x 处画竖线; 纵轴标志线 -> 在给定 y 处画横线;
      标志点     -> 在给定 (x, y) 处画散点。
    texts 非空时用手写文字(手动), 为空时按坐标值自动标注(自动); 二者兼顾。
    仅当对应 enable 为真且列表非空时绘制; 颜色解析复用 _scatter_color。
    """
    def _col(c, fallback):
        c = c or fallback
        try:
            return _scatter_color(c, fallback)
        except Exception:
            return fallback

    def _limits():
        try:
            return float(ax.get_ylim()[1]), float(ax.get_xlim()[1])
        except Exception:
            return 0.0, 0.0

    ytop, xright = _limits()

    # ---- 横轴标志线 (竖线 x = const) ----
    if getattr(st, "ann_x_enable", False):
        ls = getattr(st, "ann_x_ls", "-") or "-"
        col = _col(getattr(st, "ann_x_color", None), "#c0392b")
        lw = getattr(st, "ann_x_lw", None) or 0.8
        lines = getattr(st, "ann_x_lines", []) or []
        texts = getattr(st, "ann_x_texts", []) or []
        for i, x in enumerate(lines):
            try:
                xv = float(x)
            except (TypeError, ValueError):
                continue
            ax.axvline(xv, color=col, alpha=0.6, lw=lw, ls=ls, zorder=5)
            txt = texts[i] if i < len(texts) else ("x=%.3g" % xv)
            if txt:
                ax.text(xv, ytop, txt, rotation=90, fontsize=7, color=col,
                        va="top", ha="right", alpha=0.9, zorder=6)

    # ---- 纵轴标志线 (横线 y = const) ----
    if getattr(st, "ann_y_enable", False):
        ls = getattr(st, "ann_y_ls", "-") or "-"
        col = _col(getattr(st, "ann_y_color", None), "#c0392b")
        lw = getattr(st, "ann_y_lw", None) or 0.8
        lines = getattr(st, "ann_y_lines", []) or []
        texts = getattr(st, "ann_y_texts", []) or []
        for i, y in enumerate(lines):
            try:
                yv = float(y)
            except (TypeError, ValueError):
                continue
            ax.axhline(yv, color=col, alpha=0.6, lw=lw, ls=ls, zorder=5)
            txt = texts[i] if i < len(texts) else ("y=%.3g" % yv)
            if txt:
                ax.text(xright, yv, txt, fontsize=7, color=col,
                        va="bottom", ha="right", alpha=0.9, zorder=6)

    # ---- 标志点 (x, y) ----
    if getattr(st, "ann_p_enable", False):
        col = _col(getattr(st, "ann_p_color", None), "#c0392b")
        mk = getattr(st, "ann_p_marker", "o") or "o"
        ms = getattr(st, "ann_p_ms", None) or 5.0
        pts = getattr(st, "ann_p_points", []) or []
        texts = getattr(st, "ann_p_texts", []) or []
        for i, p in enumerate(pts):
            try:
                if len(p) >= 2:
                    xp, yp = float(p[0]), float(p[1])
                else:
                    continue
            except (TypeError, ValueError, IndexError):
                continue
            ax.plot([xp], [yp], marker=mk, ms=ms, ls="none", color=col,
                    alpha=0.85, zorder=7)
            txt = texts[i] if i < len(texts) else ("(%.3g, %.3g)" % (xp, yp))
            if txt:
                ax.text(xp, yp, txt, fontsize=7, color=col,
                        va="bottom", ha="left", alpha=0.9, zorder=8)


def style_axes(ax, boxed=None, labelsize=None, lw=None, style=None,
               fig_kind=None):
    """加粗边框 + 刻度朝外(对应 Maple axes=boxed, thickness=2)

    v1.2: 若给出 fig_kind, 则叠加该图类型在「绘图设置」里的坐标轴定制
    (框型/线型/粗细/颜色/刻度字号)。boxed/lw/labelsize 显式传入时优先级更高。

    框型(axis.frame):
      boxed       四边框(默认)
      left_bottom 仅左、下两框
      cross       十字形 —— 只画过原点的 x 轴与 y 轴, 四框全隐
      none        四框全隐
    """
    st = style_kwarg(style)
    a = st.axis_for(fig_kind) if fig_kind else None

    # 框型: 样式里的设置优先; boxed 参数为 True/False 时作向后兼容的覆盖
    frame = a.frame if (a and a.enabled) else "boxed"
    if boxed is not None:
        frame = "boxed" if boxed else "left_bottom"
    use_lw = a.linewidth if (a and a.enabled and a.linewidth is not None) \
        else st.axes_linewidth
    if lw is not None:
        use_lw = lw
    # AxisStyle.linestyle 存的是 matplotlib 线型代码(如 '-'), 不是中文键,
    # 故直接用; 仅当用户填了中文名时才回查映射表。
    use_ls = a.linestyle if (a and a.enabled) else "-"
    if use_ls in AXIS_LINESTYLES:            # 填的是中文名(如"虚线")
        use_ls = AXIS_LINESTYLES[use_ls]
    if not use_ls:
        use_ls = "-"
    use_labelsize = labelsize if labelsize is not None else (
        a.tick_labelsize if (a and a.enabled and a.tick_labelsize is not None)
        else st.font_size)
    use_color = a.color if (a and a.enabled) else "black"
    use_arrow = bool(a.arrow) if (a and a.enabled) else False

    # ---- 按框型设置四条 spine ----
    for sp in ("left", "bottom", "right", "top"):
        s = ax.spines[sp]
        s.set_linewidth(use_lw)
        s.set_color(use_color)
        if frame == "boxed":
            s.set_visible(True)
        elif frame == "left_bottom":
            s.set_visible(sp in ("left", "bottom"))
        else:                       # cross / none: 十字形要先移轴再画, 见下
            s.set_visible(False)
        try:
            s.set_linestyle(use_ls)
        except Exception:
            pass

    if frame == "cross":
        _apply_cross_axes(ax, use_lw, use_ls, use_color, use_labelsize,
                          use_arrow, st)

    # 注意: 不能传 colors=None —— Matplotlib 3.11 起 tick_params 会因
    # colors=None 抛 ValueError。浅色背景下只设方向/线宽/字号即可。
    tick_kw = dict(direction=st.tick_dir, width=use_lw, length=4.5,
                   labelsize=use_labelsize)
    if _is_dark(st.background):
        tick_kw["colors"] = use_color if use_color else "#dddddd"
    if frame == "cross":
        # 十字形: 刻度线朝内画, 才不会伸出轴线
        tick_kw["direction"] = "in"
    ax.tick_params(**tick_kw)
    if ax.name == "3d":
        _apply_3d_axes(ax, use_lw, use_ls, use_color,
                        frame == "boxed", st)

    # v1.22.0: 坐标轴标志线/标志点(由「特殊设置」页签驱动), 仅 2D 轴生效;
    # 3D 相图没有"两个坐标轴"的语义, 跳过, 与分岔图引擎② marks 互不干扰。
    if ax.name != "3d":
        _apply_axis_annotations(ax, st)


def _apply_cross_axes(ax, lw, ls, color, labelsize, arrow, st):
    """十字形坐标轴: 把 x/y 轴固定在数据原点(x=0 / y=0)处, 四框全隐

    实现要点(踩过的坑):
      最初用 axhline/axvline 画两条过 0 的线 —— **刻度标签不会跟着走**,
      仍留在下边/左边, 与轴线脱节。正确做法是让 **spine 定位到数据坐标 0**
      (`spine.set_position(('data', 0))`): 刻度标签本就绑在 spine 上,
      spine 一移动, 标签自动跟到轴线上。
      同时必须关掉上/右的刻度(tick_params(top=False, right=False)),
      否则会在框角多出两排无关的刻度。

    数学上坐标轴本就在原点, 所以数据全在同侧时把视野撑开让 0 入画,
    而不是退回左下框。
    """
    try:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
    except Exception:
        return False

    def _widen_to_zero(lo, hi):
        """把 [lo,hi] 调整到含 0; 同侧时把边界让到 0(留一点点余量,
        免得轴线正好压在图框边上、刻度标签被裁掉一半)"""
        if lo <= 0 <= hi:
            return lo, hi
        if lo > 0:
            return -0.02 * (hi - lo), hi
        return lo, 0.02 * (hi - lo)

    ax.set_xlim(*_widen_to_zero(x0, x1))
    ax.set_ylim(*_widen_to_zero(y0, y1))

    # 把左/下 spine 移到数据坐标 0 -> 刻度标签随之移动
    for name in ("left", "bottom"):
        s = ax.spines[name]
        s.set_visible(True)
        s.set_position(("data", 0))
        s.set_linewidth(lw)
        s.set_color(color)
        try:
            s.set_linestyle(ls)
        except Exception:
            pass
    for name in ("right", "top"):
        ax.spines[name].set_visible(False)

    # 关掉上/右刻度; 刻度朝内(轴在图中间, 朝内才不会伸出到框外)
    ax.tick_params(axis="x", which="both", top=False, labeltop=False)
    ax.tick_params(axis="y", which="both", right=False, labelright=False)

    # 原点处的 "0" 标签落在两轴交点上, 必然压住曲线 -> 用 Formatter 隐去。
    # 必须在坐标范围定好之后调用(容差按范围算), 故放在此处。
    # 打标记: 供 finish() 存盘时二次处理(只认十字形, 不碰普通图的默认出图)。
    try:
        ax._cross_axis = True
    except Exception:
        pass
    _hide_zero_tick_label(ax)

    if arrow:
        _add_axis_arrows(ax, color, lw, ls)
    return True


def _hide_zero_tick_label(ax):
    """隐藏正好位于坐标原点处的那个刻度标签(保留刻度线)

    原点的 "0" 落在两轴交点上, 必然与曲线叠在一起, 且 x/y 两轴各出现一次、
    彼此紧邻, 视觉冗余。

    实现(踩了四个坑才收敛, 最后一个尤其隐蔽):
      1. draw_event 钩子 —— **Agg 无头后端下根本不触发**;
      2. set_visible(False) —— 刻度对象会被 locator 重建, 失效;
      3. tick.set_text("") —— **savefig 时 Formatter 会重新写回文本**, 失效;
      4. ⚠️ **重复安装会自引用**: 本函数会在 style_axes 与 finish/预览里被调多次。
         若每次都拿当前 formatter 再包一层, 第二层闭包捕获的第一层, 形成嵌套;
         一旦内层抛异常被 except 吞掉就返回空串 -> **整排刻度标签消失**
         (用户实际遇到的故障)。故必须**幂等**: 已装过就直接返回, 且装的时候
         把"原始 formatter"固定存到 ax 上, 之后不再动态捕获。
    """
    from matplotlib.ticker import FuncFormatter

    try:
        # 幂等: 已装过就不再包第二层(这正是"整排标签消失"的根因)
        if getattr(ax, "_zero_fmt_installed", False):
            return
        # 原始 formatter 只在首次安装时捕获, 固定存到 ax 上复用
        base_x = ax._zero_fmt_base_x = ax.xaxis.get_major_formatter()
        base_y = ax._zero_fmt_base_y = ax.yaxis.get_major_formatter()

        xl = ax.get_xlim()
        yl = ax.get_ylim()
        xtol = 1e-9 * max(1.0, abs(xl[1] - xl[0]))
        ytol = 1e-9 * max(1.0, abs(yl[1] - yl[0]))

        def _fmt(v, _base):
            """v 正好是 0 -> 空串; 否则交给原始 formatter"""
            try:
                if abs(float(v)) <= 1e-9 * max(1.0, abs(v)):
                    return ""
            except Exception:
                pass
            try:
                return _base(v)
            except Exception:
                # 兜底也绝不能返回空串 —— 否则整排标签消失
                return f"{v:g}"

        ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _b=base_x: _fmt(v, _b)))
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda v, _b=base_y: _fmt(v, _b)))
        ax._zero_fmt_installed = True
        # xtol/ytol 保留属性便于排查(当前实现每次按 v 自比, 不再依赖)
        ax._zero_tol = (xtol, ytol)
    except Exception:
        pass


def _add_axis_arrows(ax, color, lw, ls):
    """在十字形两轴的正向端点加箭头(数学手绘常见画法)

    只画**半条**: 从中点画到端点。若从一端画到另一端, 会把已画好的轴线
    重复描一遍(颜色/线宽叠加, 深色或半透明时更明显)。
    """
    try:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        # x 轴右半段
        ax.annotate("", xy=(x1, 0.0), xytext=(xm, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                    linewidth=lw, linestyle=ls,
                                    shrinkA=0, shrinkB=0))
        # y 轴上半段
        ax.annotate("", xy=(0.0, y1), xytext=(0.0, ym),
                    arrowprops=dict(arrowstyle="-|>", color=color,
                                    linewidth=lw, linestyle=ls,
                                    shrinkA=0, shrinkB=0))
    except Exception:
        pass


def top_legend(ax, ncol=None, fontsize=None, frameon=False, pad=0.10,
               style=None, markerscale=None, min_markersize=None):
    """图例放在坐标框内部顶部: 无边框、横排, 不与曲线重叠

    做法: 把 y 轴上限外扩 pad(默认 10%)留出一条"框内空白带",
    图例横排放在这条带里 —— 仍在方框之内, 但保证压不到曲线。
    三维轴不适用此预留, 退回默认位置。

    v1.2: 图例位置由样式 legend_pos 决定(框内顶部/框外/角落/不显示)。

    markerscale: 图例里**标记(marker)**相对字号的放大倍数(默认 1=不放大)。
    散点图的正文点大小可用 ms/s 调, 但图例里那个点是 legend handle,
    由 handle 尺寸独立决定、**不受正文 ms 影响**, 往往显得很小;
    此时传 markerscale=2~3 即可单独把图例里的点放大。
    对 ax.plot(marker=..) 与 ax.scatter 两种 handle 都有效。

    min_markersize: 图例里 marker 的**绝对下限**(pt, 直径)。
    比例放大解决不了正文 ms 本来就很小的场景(如分岔图, 点极密、ms 取得小,
    乘 2.5 倍仍是个看不清的小点), 此时用本参数把图例点抬到下限;
    已够大的 handle 保持不动。scatter 型 handle 内部是面积(pt^2), 会自动换算。
    """
    st = style_kwarg(style)
    loc = st.legend_loc
    if loc is None:                     # 图例位置设为"不显示"
        return None
    if fontsize is None:
        fontsize = st.legend_size
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return None
    if ncol is None:
        ncol = len(handles) if len(handles) <= 3 else 2
    outside = isinstance(loc, str) and "bbox" in loc
    if not outside and ax.name != "3d" and pad:
        y0, y1 = ax.get_ylim()
        if np.isfinite(y0) and np.isfinite(y1) and y1 > y0:
            ax.set_ylim(y0, y1 + pad * (y1 - y0))
    leg_kw = dict(loc=loc, ncol=ncol, fontsize=fontsize,
                  handletextpad=0.5, handlelength=2.6)
    if markerscale:
        # 只放大图例里的 marker, 不动正文点大小
        leg_kw["markerscale"] = float(markerscale)
    # 图例边框由样式「图例边框」决定:
    #   "无"   -> frameon=False, **连底板都不画** => 坐标轴/刻度不被遮住
    #   其余   -> frameon=True, 再指定框线的线型与粗细
    # ⚠️ 历史坑: 旧版把 frameon=False 留在函数默认值里、没写进 leg_kw,
    #    matplotlib 遂用自身默认 frameon=True, 于是图例一直带着不透明白框,
    #    十字坐标轴带箭头时就把竖轴和刻度盖住了。这里改为显式传参。
    fs = LEGEND_FRAMES.get(getattr(st, "legend_frame", "无"), None)
    leg_kw["frameon"] = bool(fs) or bool(frameon)
    if outside:
        # ⚠ loc 与 bbox_to_anchor 必须配对, 否则图例会掉回框内:
        #   bbox_to_anchor 锚的是图例**由 loc 指定的那个角**, 不是中心。
        #   loc='upper center' + anchor=(0.5, 1.02) -> 图例"上边缘"落在1.02,
        #   整个图例压在坐标框顶部内侧 —— 这正是用户截图里的现象。
        # 正确: 框外顶部用loc='lower center'(下边缘贴框顶), 框外右侧用
        #       loc='center left'(左边缘贴框右), 另给 borderaxespad 让开一点。
        if "顶部" in st.legend_pos:
            leg_kw["loc"] = "lower center"
            leg_kw["bbox_to_anchor"] = (0.5, 1.0)
        elif "右侧" in st.legend_pos:
            leg_kw["loc"] = "center left"
            leg_kw["bbox_to_anchor"] = (1.0, 0.5)
        else:
            leg_kw["bbox_to_anchor"] = (0.5, 1.02)
        leg_kw["borderaxespad"] = 0.0
    try:
        leg = ax.legend(handles, labels, **leg_kw)
    except Exception:
        leg = ax.legend(handles, labels, loc="best", fontsize=fontsize,
                        **({"markerscale": float(markerscale)} if markerscale else {}))
    if fs is not None:
        # 框线样式: 线型 + 粗细; 框线用文字色(浅底=黑, 深底=浅灰),
        # 否则默认的浅灰细框几乎看不见, 选了等于没选
        try:
            frm = leg.get_frame()
            if frm is not None:
                frm.set_linestyle(fs[0])
                frm.set_linewidth(fs[1])
                frm.set_edgecolor("#dddddd" if _is_dark(st.background)
                                  else "black")
        except Exception:
            pass
    if min_markersize:
        # 图例里 marker 的**绝对下限**(pt)。
        # 为什么光靠 markerscale 不够: 分岔图这类点密度极大的图, 正文 ms 本身
        # 就取得很小(如 0.8), 乘 2.5 倍仍是 2pt 的小点, 几乎看不出形状;
        # 而庞加莱映射图正文 ms 大, 同样 2.5 倍已经够大。
        # 所以这里再兜一个绝对下限: 小于下限的抬到下限, 够大的保持不动。
        try:
            _floor = float(min_markersize)
            for _h in getattr(leg, "legend_handles", []):
                if hasattr(_h, "get_markersize") and hasattr(_h, "set_markersize"):
                    # Line2D 型 handle: 尺寸是直径(pt)
                    if _h.get_markersize() < _floor:
                        _h.set_markersize(_floor)
                elif hasattr(_h, "get_sizes") and hasattr(_h, "set_sizes"):
                    # PathCollection 型 handle: 尺寸是面积(pt^2)
                    _sz = _h.get_sizes()
                    if len(_sz) and max(_sz) < _floor ** 2:
                        _h.set_sizes([_floor ** 2] * len(_sz))
        except Exception:
            pass
    fig = ax.figure
    fig.tight_layout()
    # 框外图例: tight_layout 之后**必须重新留空间**, 否则它会把坐标框顶回
    # 原位、图例又落回框内(与 subplots_adjust 放在 tight_layout 前无效)。
    if outside:
        try:
            sp_top = fig.subplotpars.top
            fig.subplots_adjust(top=max(0.30, sp_top - 0.20))
        except Exception:
            pass
    return leg


def finish(fig, path_base, dpi=DPI_EXPORT, size_inch=None):
    """保存 PNG + SVG, 返回 png 路径

    size_inch: (宽, 高) 英寸; 给定时临时改图幅后再存盘,
    存完恢复原尺寸, 不影响 GUI 里的预览显示。
    """
    _ensure_canvas(fig)
    old_size = fig.get_size_inches()
    if size_inch:
        fig.set_size_inches(float(size_inch[0]), float(size_inch[1]))
    try:
        # 有图例的图保持与 top_legend 一致的顶部预留, 避免重复 tight_layout 抵消
        has_leg = any(a.get_legend() is not None for a in fig.axes)
        if has_leg:
            fig.tight_layout()
        else:
            fig.tight_layout()
        # 框外图例: finish 的 tight_layout 会重排坐标框, 必须把刚才的
        # 预留空间补回来, 否则图例掉回框内/压住标题(top_legend 同款坑)。
        # 仅当本图主动打了标记才生效, 对其余图无副作用。
        # ⚠ 按图例**实际像素高度**让出空间(而非写死比例): 写死的 top=0.80
        #   是给旧版"图幅坐标 0.86 锚点"配的, 锚点改为 transAxes 后不再适用,
        #   且两行/三行图例高度不同, 固定值必然顾此失彼。
        _need = getattr(fig, "_outside_legend_space", None)
        if _need:
            try:
                _r = fig._get_renderer()
                _fw, _fh = fig.get_size_inches() * fig.dpi
                _sp = fig.subplotpars
                if "右侧" in _need:
                    _leg_w = 0.0
                    for _a in fig.axes:
                        _lg = _a.get_legend()
                        if _lg is not None:
                            _leg_w = max(_leg_w, _lg.get_window_extent(_r).width)
                    if _leg_w > 0:
                        fig.subplots_adjust(
                            right=min(_sp.right, max(0.30, _sp.right - (_leg_w + 6.0) / _fw)))
                if "顶部" in _need:
                    _leg_h = 0.0
                    for _a in fig.axes:
                        _lg = _a.get_legend()
                        if _lg is not None:
                            _leg_h = max(_leg_h, _lg.get_window_extent(_r).height)
                    if _leg_h > 0:
                        _new_top = _sp.top - (_leg_h + 6.0) / _fh
                        fig.subplots_adjust(top=min(_sp.top, max(0.30, _new_top)))
                        # 标题已改用 suptitle(按图幅定位), 需按新的图例顶边再校一次
                        if fig._suptitle is not None:
                            _lb = None
                            for _a in fig.axes:
                                _lg = _a.get_legend()
                                if _lg is not None:
                                    _lb = _lg.get_window_extent(_r)
                                    break
                            if _lb is not None:
                                _sup_y = min(0.985, (_lb.y1 + 18.0) / _fh)
                                fig.suptitle(fig._suptitle.get_text(), y=_sup_y,
                                             fontsize=fig._suptitle.get_fontsize())
            except Exception:
                pass
        # 十字形: 存盘时把原点 "0" 标签隐去(该标签落在两轴交点上, 必压曲线)。
        # ⚠ 只处理**明确标记为十字形**的轴: 这函数会给该轴装FuncFormatter,
        #   若对普通四边框图也调用, 相当于改了非十字形图的默认出图 —— 违反
        #   "默认状态零改动"的约定。由 _apply_cross_axes 打标记, 此处只认标记。
        for a in fig.axes:
            if getattr(a, "_cross_axis", False):
                _hide_zero_tick_label(a)
        # 背景色跟随样式(深色背景时若仍写 white 会得到浅底深字的反差图)
        bg = active_style().background or "white"
        png = path_base + ".png"
        fig.savefig(png, dpi=dpi, facecolor=bg)
        fig.savefig(path_base + ".svg", facecolor=bg)
    finally:
        if size_inch:
            fig.set_size_inches(*old_size)
    return png


# ======================================================================
# 1. 时序图
# ======================================================================
def plot_time_series(results, var_names, t_end=None, title=None,
                     size=FIG_INCH, ylim=None, style=None, t_start=None,
                     y_pad=0.0):
    """results: [(t, traj(dim,n), label), ...]  每分量一张图

    第 i 条 results 对应「初值点 i+1」, 曲线颜色/线型/粗细取自样式的
    series_styles[i](未定制则跟随配色方案与线型方案)。

    t_start / t_end : 时间轴(x)范围。默认 t_start=None -> 下限取 0,
        与旧版逐点一致; 轨迹切片时由调用方把 t_start 设为切片起点,
        使 x 轴与所选区间**同步收缩** —— 否则被切掉的 [0, t0) 会作为
        一段空白留在图上(数据从 t0 开始、坐标轴却仍从 0 起)。
    """
    st = style_kwarg(style)
    figs = []
    dim = results[0][1].shape[0]
    for k in range(dim):
        fig, ax = new_fig(size, style=st)
        for i, (t, traj, label) in enumerate(results):
            c, ls, lw, mk = st.series_props(i)
            ss = st.series_for(i)
            msize = (ss.markersize if ss.markersize is not None
                     else (st.marker_size if mk else None))
            ax.plot(t, traj[k], color=c, ls=ls, lw=lw,
                    marker=mk, markersize=msize,
                    markevery=ss.markevery if mk else None,
                    label=str(label))
        if t_end:
            lo = 0.0 if t_start is None else float(t_start)
            hi = float(t_end)
            # lo >= hi 只可能出现在"切片区间退化成单点"的极端容错路径上,
            # 此时 set_xlim(lo, hi) 会得到零宽度轴(变换奇异), 回退到旧口径。
            if lo < hi:
                ax.set_xlim(lo, hi)
            else:
                ax.set_xlim(0.0, hi)
        if ylim is not None:
            ax.set_ylim(*ylim)
        elif y_pad:
            # 时序图纵轴上下留白: y_pad 为比例系数, 留白 = y_pad*(该变量振幅)
            #   y_pad=0  -> 走默认自动(现行方案, 不额外加边距)
            #   y_pad>0  -> 上下各外扩 y_pad*振幅
            #   y_pad<0  -> 向内收缩(裁切曲线两端, 用于放大细节)
            # x(t) 图: 上界=x_max+y_pad*(x_max-x_min), 下界=x_min-y_pad*(x_max-x_min)
            # y(t)/z(t) 各图按自身数据范围类推; 多初值轨迹取全局 min/max。
            ys = np.concatenate([traj[k] for (_, traj, _label) in results])
            ymin, ymax = float(ys.min()), float(ys.max())
            span = ymax - ymin
            if span == 0:
                span = abs(ymax) if ymax != 0 else 1.0
            ax.set_ylim(ymin - y_pad * span, ymax + y_pad * span)
        ax.set_xlabel(r"$t$")
        ax.set_ylabel(rf"${var_names[k]}(t)$")
        if len(results) > 1:
            top_legend(ax, style=st)
        style_axes(ax, style=st, fig_kind="time")
        figs.append((f"时序图 {var_names[k]}", fig))
    return figs


# ======================================================================
# 2. 相平面 / 3D 相图
# ======================================================================
def all_pairs(dim):
    """全部两两组合的下标对: n 维共 C(n,2) 个"""
    return list(combinations(range(int(dim)), 2))


def plot_phase_2d(results, var_names, pairs=None, size=FIG_INCH1, limits=None,
                   share_limits=None, pad=0.06, style=None):
    """pairs: [(i, j), ...] 缺省取全部两两组合

    share_limits : None(默认, 各自自适应) | 'same' | 'per_var'
                  | dict{(i,j): ((x0,x1),(y0,y1))}
        同一批投影图的坐标范围策略:
          'same'    —— 全部投影用**同一个**范围(取所有分量与所有轨迹的全局
                       min/max)。三个投影因此可直接目视对比, 同一吸引子的
                       "胖瘦"不会被各自的 autoscale 扭曲。
          'per_var' —— 按**变量名**定标: 所有以 x 为横轴的图共用 x 范围、
                       以 y 为纵轴的图共用 y 范围。各向异性(如广义 Sprott-B
                       的 x∈[-1.2,1.2] 与 z∈[-2,2])下更易读。
          dict      —— 逐图指定, 优先级最高。
          None      —— **各自自适应**(默认): 每张图只按自己那两个分量的数据
                       定标。相图 x 与 y 本就是不同量纲, 强行同尺度会让细长
                       投影退化成一条线, 故默认不共享。
    pad : 范围外扩比例, 避免曲线贴边(仅对 share_limits 生效)。
    style: PlotStyle 或 None(用当前激活的全局样式)。
    """
    st = style_kwarg(style)
    if pairs is None:
        pairs = all_pairs(results[0][1].shape[0])

    # ---- 预先算好范围(只依赖被切片后的 results, 故与切片自动同步) ----
    dim = results[0][1].shape[0]
    all_min = np.full(dim, np.inf)
    all_max = np.full(dim, -np.inf)
    for (_t, traj, _lab) in results:
        for k in range(dim):
            lo, hi = float(traj[k].min()), float(traj[k].max())
            if np.isfinite(lo) and np.isfinite(hi):
                all_min[k] = min(all_min[k], lo)
                all_max[k] = max(all_max[k], hi)
    if not np.all(np.isfinite(all_min)):
        all_min = np.zeros(dim)
        all_max = np.ones(dim)
    span = np.where(all_max - all_min > 0, all_max - all_min, 1.0)
    glob = ((float(all_min.min() - pad * span.min()),
             float(all_max.max() + pad * span.max())))

    def _range_for(i, j):
        """返回 ((x0,x1),(y0,y1)) 或 None(交给 matplotlib 各自 autoscale)"""
        if share_limits is None:
            return None                      # 各自自适应(默认)
        if isinstance(share_limits, dict):
            return share_limits.get((i, j))
        if share_limits == "per_var":
            return ((all_min[i] - pad * span[i], all_max[i] + pad * span[i]),
                    (all_min[j] - pad * span[j], all_max[j] + pad * span[j]))
        return (glob, glob)                        # 'same'

    figs = []
    for (i, j) in pairs:
        fig, ax = new_fig(size, style=st)
        for k, (t, traj, label) in enumerate(results):
            c, ls, lw, mk = st.series_props(k)
            ss = st.series_for(k)
            msize = (ss.markersize if ss.markersize is not None
                     else (st.marker_size if mk else None))
            ax.plot(traj[i], traj[j], color=c, ls=ls, lw=lw,
                    marker=mk, markersize=msize,
                    markevery=ss.markevery if mk else None,
                    label=str(label))
        ax.set_xlabel(rf"${var_names[i]}$")
        ax.set_ylabel(rf"${var_names[j]}$")
        if limits:
            ax.set_xlim(*limits[0]); ax.set_ylim(*limits[1])
        else:
            rng = _range_for(i, j)
            if rng:
                ax.set_xlim(*rng[0]); ax.set_ylim(*rng[1])
        if len(results) > 1:
            top_legend(ax, style=st)
        style_axes(ax, style=st, fig_kind="phase2d")
        figs.append((f"相图 {var_names[i]}-{var_names[j]}", fig))
    return figs


def all_triples(dim):
    """全部三三组合的下标三元组列表

    3 维 -> [(0,1,2)] 共 1 个; 4 维 -> (x,y,z),(x,y,w),(x,z,w),(y,z,w) 共 4 个;
    n 维共 C(n,3) 个。
    """
    return list(combinations(range(int(dim)), 3))


def plot_phase_3d(results, var_names, triples=None, size=FIG_INCH1, elev=26,
                  azim=-60, limits=None, max_points=None, share_limits=None,
                  pad=0.06, style=None):
    """三维相图(可多张): triples 为 [(i,j,k), ...], 缺省取全部三三组合

    * 3 维系统仅生成 (x,y,z) 一张, 与旧行为一致;
    * 4 维系统生成 (x,y,z)/(x,y,w)/(x,z,w)/(y,z,w) 四张;
    * limits: 单个投影时传[[x0,x1],[y0,y1],[z0,z1]]; 多投影时传
      {(i,j,k): [[..],[..],[..]], ...} 字典, 未给出的投影自动定标。
    * share_limits: 多张投影是否共享坐标范围(默认 None = 各自自适应),
      逻辑同 plot_phase_2d 的同名参数。4 维系统的四个投影若需同尺度对比,
      显式传 'same'。
    """
    st = style_kwarg(style)
    dim = results[0][1].shape[0]
    if triples is None:
        triples = all_triples(dim)
    triples = [tuple(int(v) for v in t) for t in triples]

    all_min = np.full(dim, np.inf)
    all_max = np.full(dim, -np.inf)
    for (_t, traj, _lab) in results:
        idx = slice(None) if max_points is None else slice(None, max_points)
        for k in range(dim):
            seg = traj[k][idx]
            lo, hi = float(seg.min()), float(seg.max())
            if np.isfinite(lo) and np.isfinite(hi):
                all_min[k] = min(all_min[k], lo)
                all_max[k] = max(all_max[k], hi)
    if not np.all(np.isfinite(all_min)):
        all_min, all_max = np.zeros(dim), np.ones(dim)
    span = np.where(all_max - all_min > 0, all_max - all_min, 1.0)
    rng_each = [(float(all_min[k] - pad * span[k]),
                 float(all_max[k] + pad * span[k])) for k in range(dim)]
    glob = (float(all_min.min() - pad * span.min()),
            float(all_max.max() + pad * span.max()))

    figs = []
    for (i, j, k) in triples:
        fig, ax = new_fig(size, three_d=True, style=st)
        for m, (t, traj, label) in enumerate(results):
            idx = slice(None) if max_points is None else slice(None, max_points)
            c, ls, lw, mk = st.series_props(m)
            ss = st.series_for(m)
            msize = (ss.markersize if ss.markersize is not None
                     else (st.marker_size if mk else None))
            ax.plot(traj[i][idx], traj[j][idx], traj[k][idx],
                    color=c, ls=ls, lw=lw,
                    marker=mk, markersize=msize,
                    markevery=ss.markevery if mk else None,
                    label=str(label))
        ax.set_xlabel(rf"${var_names[i]}$", labelpad=2)
        ax.set_ylabel(rf"${var_names[j]}$", labelpad=2)
        ax.set_zlabel(rf"${var_names[k]}$", labelpad=2)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color((1.0, 1.0, 1.0, 0.0))
            axis.pane.set_edgecolor("none")
        style_axes(ax, style=st, fig_kind="phase3d")
        if isinstance(limits, dict):
            lim = limits.get((i, j, k))
        elif limits and len(triples) == 1:
            lim = limits
        else:
            lim = None
        if lim:
            ax.set_xlim(*lim[0]); ax.set_ylim(*lim[1]); ax.set_zlim(*lim[2])
        elif share_limits == "same":
            ax.set_xlim(*glob); ax.set_ylim(*glob); ax.set_zlim(*glob)
        else:                       # 'per_var': 按变量各用各的范围
            ax.set_xlim(*rng_each[i]); ax.set_ylim(*rng_each[j])
            ax.set_zlim(*rng_each[k])
        ax.view_init(elev=elev, azim=azim)
        if len(results) > 1:
            top_legend(ax, style=st)
        figs.append((f"三维相图 {var_names[i]}{var_names[j]}{var_names[k]}", fig))
    return figs


# ======================================================================
# 3. 庞加莱截面
# ======================================================================
def _is_multi_series(data, depth):
    """判断传入的是「多组序列」还是「单组序列」

    depth=1 : 元素本身是一维序列        (plot_poincare 的 vals)
    depth=2 : 元素本身是 (x, y) 二元组  (plot_poincare_scatter 的 pts2)

    ⚠️ 绝不能用 isinstance(data, (list, tuple)) 判定 —— 单组散点的入参
    本身就是 (x, y) 元组, 会被误判成"多组", 于是把 x 数组当成一组、
    把 y 数组的第一个元素当成 y, 结果整张图只画出一个点。
    """
    if not isinstance(data, (list, tuple)) or len(data) == 0:
        return False
    first = data[0]
    if depth == 1:
        return np.ndim(first) > 0
    return (isinstance(first, (list, tuple)) and len(first) == 2
            and np.ndim(first[0]) > 0)


def plot_poincare(vals, var_names, plane_label="", size=FIG_INCH1, color=BLACK,
                  ms=6.0, marker="点", style=None, group_labels=None,
                  marker2=None, color2=None, ms2=None):
    """庞加莱返回映射。

    vals 可以是一维(单初值, 历史行为)或等长 list(多初值分组叠加)。
    多初值: 每组用 series_props 的配色循环取色并加图例, 与「分岔图」同一套
    逻辑 —— 点集重合说明落进同一吸引子, 明显分裂说明存在多个吸引子。
    单初值时**不画图例**, 与旧版逐点一致。
    group_labels : list[str] | None  各组图例标签(形如 P(0.95,0.95,0))。
    """
    st = style_kwarg(style)
    fig, ax = new_fig(size, style=st)
    mk, filled = SCATTER_MARKERS.get(marker, (".", True))

    multi = _is_multi_series(vals, 1)
    labels_used = []
    if multi:
        # 初值点2 专属样式是否手动填写(任一项非空即启用)
        _g2 = bool(marker2 or color2 or ms2)
        for k, g in enumerate(vals):
            g = np.asarray(g, dtype=float).ravel()
            if g.size < 2:
                continue
            c_k, _ls_k, _lw_k, _mk_k = st.series_props(k, marker_cycle=True)
            mk_k, filled_k, ms_k = mk, filled, ms
            # 初值点1(下标 0)手动填写的「颜色」生效(留空=配色方案循环色);
            # 点型/大小本就对全组生效, 无需额外处理
            if k == 0 and color is not None:
                c_k = _scatter_color(color, c_k)
            # 第 2 组初值(下标 1)用 点型2/颜色2/大小2 覆盖手动填写的项,
            # 未填的项沿用初值点1 的样式 —— 其余组不受影响
            if _g2 and k == 1:
                if marker2:
                    mk_k, filled_k = SCATTER_MARKERS.get(marker2, (mk, filled))
                if color2 is not None:
                    c_k = _scatter_color(color2, c_k)
                if ms2:
                    ms_k = float(ms2)
            lbl = None
            if group_labels is not None and k < len(group_labels):
                lbl = str(group_labels[k])
            if lbl:
                labels_used.append(lbl)
            # 相邻两次穿越构成返回映射: (v_n, v_{n+1}), 不能用roll(会错配首尾)
            ax.plot(g[:-1], g[1:], marker=mk_k, ms=ms_k, ls="none",
                    markerfacecolor=c_k if filled_k else "none",
                    markeredgecolor=c_k, alpha=0.85, label=lbl)
        if group_labels is not None:
            _ncol, _nrows, _fs = _legend_ncol(labels_used, ax, st)
            # 单行沿用 top_legend 默认预留; 多行才加高, 免得第二行压住曲线
            _pad = 0.10 if _nrows <= 1 else (0.06 + 0.08 * _nrows)
            top_legend(ax, ncol=_ncol, style=st, pad=_pad, fontsize=_fs,
                        markerscale=_LEGEND_MARKERSCALE_SCATTER,
                        min_markersize=_LEGEND_MIN_MARKERSIZE)
        _all = [np.asarray(g, dtype=float).ravel() for g in vals]
        _all = [g for g in _all if g.size]
        lim = (float(np.max(np.abs(np.concatenate(_all)))) * 1.08
               if _all else 1.0)
    else:
        c0, _ls, _lw, _mk = st.series_props(0, marker_cycle=True)
        color = _scatter_color(color, c0)
        # 相邻两次穿越构成返回映射: (v_n, v_{n+1}), 不能用roll(会错配首尾)
        ax.plot(vals[:-1], vals[1:], marker=mk, ms=ms, ls="none",
                markerfacecolor=color if filled else "none",
                markeredgecolor=color, alpha=0.85)
        lim = float(np.max(np.abs(vals))) * 1.08 if vals.size else 1.0
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_xlabel(rf"${var_names[0]}_n$")
    ax.set_ylabel(rf"${var_names[0]}_{{n+1}}$")
    style_axes(ax, style=st, fig_kind="poincare")
    # 图内文字统一用英文/数学符号: Times New Roman 无中文字形,
    # 中文图名放在界面列表与文件名中
    ax.set_title(f"Poincare map ({plane_label})", fontsize=st.title_size)
    fig.tight_layout()
    return [(f"庞加莱映射 {plane_label}", fig)]


def _autoscale_xy(ax, x, y, pad=0.05):
    """两轴按各自实际数据范围自动缩放（不再用统一 ±lim 对称范围）。

    截面 (x, y) 两分量量级常相差很大（例如 x∈[-1,1]、y∈[-17,17]）；
    若令两轴同取 ±max(|x|,|y|)，量级小的一轴会被拉出大片空白，
    有界结构被压成中间一条细线。各轴取 min/max 并留 pad 比例边距即可。
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if x.size == 0 or y.size == 0:
        return

    def _lim(v):
        lo, hi = float(v.min()), float(v.max())
        span = max(hi - lo, abs(hi) * 1e-6, 1e-9)
        return lo - pad * span, hi + pad * span

    ax.set_xlim(*_lim(x))
    ax.set_ylim(*_lim(y))


def plot_poincare_scatter(pts2, var_names, plane_label="", size=FIG_INCH1,
                          color=BLACK, ms=8.0, marker="点", style=None,
                          group_labels=None, marker2=None, color2=None, ms2=None):
    """pts2: (x, y) 两个分量的截面散点(原 poincare_py.py 的散点图形式)

    多初值: pts2 传 list[(x, y), ...] 时按配色循环取色 + 图例, 与
    「分岔图」同一套逻辑; 单组时行为与旧版逐点一致。
    """
    st = style_kwarg(style)
    fig, ax = new_fig(size, style=st)
    mk, filled = SCATTER_MARKERS.get(marker, (".", True))

    multi = _is_multi_series(pts2, 2)
    labels_used = []
    if multi:
        # 初值点2 专属样式是否手动填写(任一项非空即启用)
        _g2 = bool(marker2 or color2 or ms2)
        for k, g in enumerate(pts2):
            gx = np.asarray(g[0], dtype=float).ravel()
            gy = np.asarray(g[1], dtype=float).ravel()
            if gx.size == 0 or gy.size == 0:
                continue
            c_k, _ls_k, _lw_k, _mk_k = st.series_props(k, marker_cycle=True)
            mk_k, filled_k, ms_k = mk, filled, ms
            # 初值点1(下标 0)手动填写的「颜色」生效(留空=配色方案循环色);
            # 点型/大小本就对全组生效, 无需额外处理
            if k == 0 and color is not None:
                c_k = _scatter_color(color, c_k)
            # 第 2 组初值(下标 1)用 点型2/颜色2/大小2 覆盖手动填写的项,
            # 未填的项沿用初值点1 的样式 —— 其余组不受影响
            if _g2 and k == 1:
                if marker2:
                    mk_k, filled_k = SCATTER_MARKERS.get(marker2, (mk, filled))
                if color2 is not None:
                    c_k = _scatter_color(color2, c_k)
                if ms2:
                    ms_k = float(ms2)
            lbl = None
            if group_labels is not None and k < len(group_labels):
                lbl = str(group_labels[k])
            if lbl:
                labels_used.append(lbl)
            ax.scatter(gx, gy, s=ms_k * 4, marker=mk_k,
                       facecolor=c_k if filled_k else "none", edgecolor=c_k,
                       linewidths=0 if filled_k else 0.6, label=lbl)
        if group_labels is not None:
            _ncol, _nrows, _fs = _legend_ncol(labels_used, ax, st)
            # 单行沿用 top_legend 默认预留; 多行才加高, 免得第二行压住曲线
            _pad = 0.10 if _nrows <= 1 else (0.06 + 0.08 * _nrows)
            top_legend(ax, ncol=_ncol, style=st, pad=_pad, fontsize=_fs,
                        markerscale=_LEGEND_MARKERSCALE_SCATTER,
                        min_markersize=_LEGEND_MIN_MARKERSIZE)
        _xs = [np.asarray(g[0], dtype=float).ravel() for g in pts2
               if np.asarray(g[0], dtype=float).size]
        _ys = [np.asarray(g[1], dtype=float).ravel() for g in pts2
               if np.asarray(g[1], dtype=float).size]
        X = np.concatenate(_xs) if _xs else np.array([])
        Y = np.concatenate(_ys) if _ys else np.array([])
    else:
        c0, _ls, _lw, _mk = st.series_props(0, marker_cycle=True)
        color = _scatter_color(color, c0)
        ax.scatter(pts2[0], pts2[1], s=ms * 4, marker=mk,
                   facecolor=color if filled else "none", edgecolor=color,
                   linewidths=0 if filled else 0.6)
        X = np.asarray(pts2[0], dtype=float).ravel()
        Y = np.asarray(pts2[1], dtype=float).ravel()
    _autoscale_xy(ax, X, Y)
    ax.set_xlabel(rf"${var_names[0]}$")
    ax.set_ylabel(rf"${var_names[1]}$")
    style_axes(ax, style=st, fig_kind="poincare")
    ax.set_title(f"Poincare section ({plane_label})", fontsize=st.title_size)
    fig.tight_layout()
    return [(f"庞加莱截面 {plane_label}", fig)]


# ======================================================================
# 4. 分岔图
# ======================================================================
# 图例为单行而自动缩字号的下限(点); 再小就认不出标签了
_FS_MIN = 7.5

# 散点图「图例里那个点」的放大倍数。
# 正文散点大小可由 ms/s 调整, 但图例里的 marker 是 legend handle,
# 尺寸独立于正文, 默认偏小(尤其多组时每组只画一个小点, 几乎看不出形状)。
# 这里统一放大, 只影响图例, 不影响正文数据点。
_LEGEND_MARKERSCALE_SCATTER = 2.5

# 图例里 marker 的绝对下限(直径 pt)。
# 分岔图这类点极密的图, 正文 ms 本身取得很小(如 0.8), 乘 2.5 倍仍只有 2pt,
# 看不出形状; 庞加莱映射图正文 ms 大, 同样 2.5 倍已经够大。
# 所以两者配一个绝对下限: 小于下限的抬到下限, 够大的不动。
_LEGEND_MIN_MARKERSIZE = 7.0


def _text_width_px(text, prop, ismath=False):
    """用独立的临时 Agg 画布实测一段文本的像素宽度。

    为什么不用 fig.canvas.get_renderer(): 新建的 Figure 默认挂的是
    FigureCanvasBase, 没有 renderer(只有显示/存盘时才会换成 Agg 或 TkAgg),
    直接调用会抛 AttributeError。这里另起一个一次性 Figure 量宽度,
    完全不碰正在绘制的那张画布, 也不会把它的 canvas 换掉。
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    fig = Figure(figsize=(1, 1), dpi=100)
    FigureCanvasAgg(fig)
    rend = fig.canvas.get_renderer()
    w, _h, _d = rend.get_text_width_height_descent(text, prop, ismath=ismath)
    return float(w) / 100.0            # 以 100dpi 量, 返回"英寸当量", 与 dpi 无关


def _legend_ncol(labels, ax, style=None):
    """决定图例列数: 能排一行就排一行, 真放不下才折行。

    参照时序图的成熟做法 —— 时序图调 top_legend 时不指定 ncol, 由
    matplotlib 按可用宽度自行排布。但初值坐标标签 P(0.95,0.95,0) 比
    "IC1" 长得多, 一旦单行放不下就会折成两行并压住曲线(用户反馈的现象)。

    这里**实测文字宽度**(见 _text_width_px)而不是按字符数估算 —— 等宽
    估算对数学斜体与小数点明显高估, 常把放得下的一行误判成放不下。
    宽度构成与 matplotlib 图例一致: 文字 + 句柄 + 文字句柄间距 + 列间距
    + 图例内边距。

    返回 (ncol, nrows, fontsize); nrows 供调用方给图例预留顶部空白,
    fontsize 为自动缩小后的字号(单行放得下时等于样式设定的值)。
    任何异常都退回"全部单行", 最坏情况等同不传 ncol。
    """
    from matplotlib.font_manager import FontProperties
    labels = [str(s) for s in (labels or []) if str(s)]
    n = len(labels)
    if n <= 1:
        return 1, 1, None
    try:
        st = style_kwarg(style)
        if st.legend_loc is None:          # 图例位置设为"不显示"
            return 1, 1, None
        font = st.font_cfg
        # FontProperties 只认 family 列表, **没有** serif= / sans= 参数。
        # 误传会抛 TypeError, 恰好被下面的 except 吞掉 -> 静默退化成
        # "永远单行": 表面看着对, 实则图例横向溢出坐标框, 极难发现。
        fam = list(font.get("serif") or font.get("sans-serif")
                   or [font.get("family", "serif")])
        prop = FontProperties(family=fam, size=float(st.legend_size))
        texts = [_text_width_px(l, prop, ismath=("$" in l))
                 for l in labels]           # 英寸
        fs = float(st.legend_size)
        # 与 top_legend 的 handlelength=2.6 / handletextpad=0.5 保持一致
        fig = ax.figure
        # 坐标框宽度(英寸): 位置比例 x 画布宽; tight_layout 之前比例有效
        avail = max(0.5, ax.get_position().width * fig.get_figwidth() - 0.06)
        # ---- 单行优先 ----
        # 放不下时先**缩小图例字号**(降到 _FS_MIN 为止, 信息一个字不丢),
        # 仍放不下才折行。标签格式必须与时序图一致, 不能擅自缩短坐标 ——
        # 那样两图就对不上号了。
        for scale in (1.0, 0.88, 0.78, 0.70):
            fs_try = max(_FS_MIN, fs * scale)
            k = fs_try / fs
            handle = (2.6 + 0.5) * fs_try / 72.0
            colgap = 2.0 * fs_try / 72.0
            border = 2 * 0.4 * fs_try / 72.0
            if sum(w * k for w in texts) + n * handle + border <= avail:
                return n, 1, fs_try
        # ---- 实在放不下: 逐列减少直到放得下 ----
        for ncol in range(n - 1, 0, -1):
            rows = -(-n // ncol)
            cols = []
            for c in range(ncol):
                chunk = [texts[r * ncol + c] for r in range(rows)
                         if r * ncol + c < n]
                cols.append(max(chunk) if chunk else 0.0)
            handle = (2.6 + 0.5) * fs / 72.0
            colgap = 2.0 * fs / 72.0
            border = 2 * 0.4 * fs / 72.0
            need = sum(cols) + ncol * handle + (ncol - 1) * colgap + border
            if need <= avail:
                return ncol, rows, fs
        return 1, n, fs
    except Exception:
        return n, 1, None


def plot_bifurcation(xs, ys, param_name="c", var_name="x", size=FIG_INCH1,
                     view=None, ms=1.2, color=None, marker="圆圈", style=None,
                     group_labels=None, xlim=None, ylim=None,
                     marker2=None, color2=None, ms2=None, marks=None):
    """分岔图。xs/ys 可以是一维(单初值, 历史行为)或等长 list(多初值分组叠加)。

    多初值: 每组用 series_props 的配色循环取色并加图例, 便于比较不同吸引盆的
    分岔形态 —— 曲线重合说明落进同一吸引子, 明显分裂说明存在多个吸引子。
    单初值时**不画图例**, 与旧版逐点一致。

    坐标范围 xlim / ylim (v1.4 新增, 与功率谱的频率/幅值范围同一套做法):
      **只裁"看什么"(坐标轴), 不动"算什么"(采样点)** —— 分岔扫描照旧跑满
      全区间, 所有点一个不少地留在数据里, 只是画布上显示其中一段。
      因此同一份计算结果可以反复出不同段位的图(全局 / 局部放大),
      无需重跑, 也永远不会丢失区间外的结构。
      xlim : (a_min, a_max) 扫描参数范围;  ylim : (v_min, v_max) 记录变量范围。
      留空 = 自适应(与旧版一致); 填了倒序(如 5,1)自动回退自适应, 不报错。
    marks : list[dict] | None   分岔点标注(bifmark.collect_marks 的返回)。
      非空则在分岔图上叠加竖线与标签: 倍周期按 $c_1, c_2, ... 顺序编号,
      其余类型用英文缩写(PD/SN/NS/H/FE —— 图内一律英文, 避免 Times New
      Roman 下中文渲染成豆腐块)。传 None/[] 时行为与旧版完全一致。
    view : 旧接口(x0,x1,y0,y1)四元组, 保留向后兼容; 与 xlim/ylim 同时给出时
      以 xlim/ylim 为准。
    marker2 / color2 / ms2 : 初值点2 专属样式 (v3.6.3 新增), 只作用于多初值
      叠加时的**第 2 组**(下标 1), 且仅手动填写时有效 —— 留空(None)的项
      沿用初值点1 的样式与配色循环; 单初值时完全不生效; 默认状态出图
      与旧版逐点一致。
    """
    st = style_kwarg(style)
    fig, ax = new_fig(size, style=st)
    mk, filled = SCATTER_MARKERS.get(marker, ("o", True))

    multi = isinstance(xs, (list, tuple))
    labels_used = []
    if multi:
        # v3.6.3: 初值点2 专属样式是否手动填写(任一项非空即启用)
        _g2 = bool(marker2 or color2 or ms2)
        for k, (gx, gy) in enumerate(zip(xs, ys)):
            gx = np.asarray(gx, dtype=float).ravel()
            gy = np.asarray(gy, dtype=float).ravel()
            if gx.size == 0:
                continue
            c_k, _ls_k, _lw_k, _mk_k = st.series_props(k, marker_cycle=True)
            mk_k, filled_k, ms_k = mk, filled, ms
            # 初值点1(下标 0)手动填写的「颜色」生效(留空=配色方案循环色);
            # 点型/大小本就对全组生效, 无需额外处理
            if k == 0 and color is not None:
                c_k = _scatter_color(color, c_k)
            # 第 2 组初值(下标 1)用 点型2/颜色2/大小2 覆盖手动填写的项,
            # 未填的项沿用初值点1 的样式 —— 其余组不受影响
            if _g2 and k == 1:
                if marker2:
                    mk_k, filled_k = SCATTER_MARKERS.get(
                        marker2, (mk, filled))
                if color2 is not None:
                    c_k = _scatter_color(color2, c_k)
                if ms2:
                    ms_k = float(ms2)
            lbl = None
            if group_labels is not None and k < len(group_labels):
                lbl = str(group_labels[k])
            if lbl:
                labels_used.append(lbl)
            ax.plot(gx, gy, marker=mk_k, ms=ms_k, ls="none",
                    markerfacecolor=c_k if filled_k else "none",
                    markeredgecolor=c_k, rasterized=True, label=lbl)
        if group_labels is not None:
            _ncol, _nrows, _fs = _legend_ncol(labels_used, ax, st)
            # 单行沿用 top_legend 默认预留; 多行才加高, 免得第二行压住曲线
            _pad = 0.10 if _nrows <= 1 else (0.06 + 0.08 * _nrows)
            top_legend(ax, ncol=_ncol, style=st, pad=_pad, fontsize=_fs,
                        markerscale=_LEGEND_MARKERSCALE_SCATTER,
                        min_markersize=_LEGEND_MIN_MARKERSIZE)
    else:
        c0, _ls, _lw, _mk = st.series_props(0, marker_cycle=True)
        # color 留空(None, 哨兵默认)时单初值仍恒为黑, 与旧版逐点一致
        color = _scatter_color(BLACK if color is None else color, c0)
        ax.plot(xs, ys, marker=mk, ms=ms, ls="none",
                markerfacecolor=color if filled else "none",
                markeredgecolor=color, rasterized=True)

    # 坐标范围: xlim/ylim 优先(新), 其次旧的 view 四元组(向后兼容),
    # 都留空则自适应 —— 默认态逐点不变。
    # 倒序/零宽(hi <= lo)一律回退自适应, 避免零宽度轴(坐标变换奇异)。
    def _apply_x(rng):
        if not rng:
            return
        lo, hi = float(rng[0]), float(rng[1])
        if hi > lo:
            ax.set_xlim(lo, hi)

    def _apply_y(rng):
        if not rng:
            return
        lo, hi = float(rng[0]), float(rng[1])
        if hi > lo:
            ax.set_ylim(lo, hi)

    if view:
        _apply_x((view[0], view[1]))
        _apply_y((view[2], view[3]))
    if xlim:
        _apply_x(xlim)          # 新参数优先于旧 view
    if ylim:
        _apply_y(ylim)
    ax.set_xlabel(rf"Parameter ${param_name}$")
    ax.set_ylabel(rf"${var_name}$")
    style_axes(ax, style=st, fig_kind="bifurcation")
    suffix = f", {len(xs)} 组初值" if multi else ""
    # 分岔点标注(v1.15.0): 数据来自引擎② 的 Newton+Floquet 精确定位结果,
    # 而非引擎① 的交点聚类 —— 后者在瞬态不足时会把噪声当成分支,
    # 标注出来的"倍周期"位置是错的。详见 dynanasys/bifmark.py 模块说明。
    if marks:
        try:
            from .bifmark import mark_bifurcation
            mark_bifurcation(ax, marks, pname=param_name)
        except Exception:            # noqa: BLE001  标注失败不影响出图
            pass
    fig.tight_layout()
    return [(f"分岔图 ({var_name} vs {param_name}{suffix})", fig)]


# ======================================================================
# 5. Lyapunov 指数谱
# ======================================================================
def plot_lyapunov(pvals, le, param_name="c", size=FIG_INCH, view=None,
                  style=None):
    st = style_kwarg(style)
    fig, ax = new_fig(size, style=st)
    le = np.atleast_2d(le)
    n = le.shape[1]
    # 单点谱(pvals=None)时用行序号作横轴, 仍给出可读的散点
    if pvals is None:
        pvals = np.arange(le.shape[0])
    for k in range(n):
        c, ls, lw, _mk = st.series_props(k)
        ax.plot(pvals, le[:, k], lw=lw, color=c, ls=ls, label=rf"$L_{k+1}$")
    ax.axhline(0.0, color=GRAY, lw=0.8, ls="--")
    ax.set_xlabel(rf"Parameter ${param_name}$")
    ax.set_ylabel("Lyapunov exponents")
    if view:
        ax.set_xlim(view[0], view[1]); ax.set_ylim(view[2], view[3])
    top_legend(ax, style=st)
    style_axes(ax, style=st, fig_kind="lyapunov")
    return [(f"Lyapunov 指数谱 (vs {param_name})", fig)]


def plot_lyapunov_convergence(t_wins, le_matrix, avg_divs=None,
                              size=FIG_INCH, style=None):
    """Lyapunov 谱各分量随采样时长 T 的收敛曲线(横轴 log T)。

    t_wins    : (K,) 采样时长序列
    le_matrix : (K, dim) 各 T 下的降序谱(与 t_wins 对齐)
    avg_divs  : (K,) 各 T 下的平均散度(可选, 虚线对照 Σλᵢ)
    """
    st = style_kwarg(style)
    fig, ax = new_fig(size, style=st)
    t_wins = np.asarray(t_wins, dtype=float)
    le_matrix = np.atleast_2d(le_matrix)
    K, n = le_matrix.shape
    for k in range(n):
        c, ls, lw, _mk = st.series_props(k)
        ax.plot(t_wins, le_matrix[:, k], lw=lw, color=c, ls=ls,
                marker="o", ms=4, label=rf"$L_{k + 1}$")
    if avg_divs is not None:
        ax.plot(t_wins, np.asarray(avg_divs, dtype=float), "k--", lw=1.0,
                label=r"$\langle\nabla\!\cdot\!F\rangle$")
    ax.set_xscale("log")
    ax.axhline(0.0, color=GRAY, lw=0.8, ls="--")
    ax.set_xlabel("Sampling window $T$ (log scale)")
    ax.set_ylabel("Lyapunov exponents")
    top_legend(ax, style=st)
    style_axes(ax, style=st, fig_kind="lyapunov")
    return [("Lyapunov 谱收敛性 (vs T)", fig)]


def plot_eigen_spectrum(spec, param_name="a", size=FIG_INCH1, style=None,
                        series_styles=None):
    """平衡点特征值谱: 上幅 Re(λ) (虚轴穿越=失稳), 下幅 Im(λ); 共享横轴。

    spec : engine.equilibrium_eigen_spectrum 的返回值
    颜色按分支区分(与 Lyapunov 谱同一套序列色), 分支内 λ1/λ2/λ3 用
    实线/虚线/点线; 失稳事件处画竖点线并标注 SN / Hopf。
    下幅 Im(λ): 共轭对画成上下对称两条线, 合并成实根时归零 —— 直接给出
    振荡角频率与实/复结构(平衡点的稳定性只看上幅 Re(λ), 与 |λ| 无关)。
    图例逐曲线标注 λi(Ej), 其中 Ej = 第 j 支平衡点分支。
    series_styles : 可选, [(dim,) 每条 λ 的样式覆盖] 长度 3, 元素为
                 {"color": None或matplotlib颜色, "ls": None或"-"/"--"/":"/"-."},
                 None 或 {"color": None} 均表示该 λ 走默认样式。
    """
    st = style_kwarg(style)
    st.apply_rcparams()
    fig = Figure(figsize=size, dpi=DPI_SCREEN)
    if st.background and st.background != "white":
        fig.patch.set_facecolor(st.background)
    ax1 = fig.add_subplot(211)
    ax2 = fig.add_subplot(212, sharex=ax1)
    dark = st.background and st.background != "white" and \
        _is_dark(st.background)
    for ax in (ax1, ax2):
        if st.background and st.background != "white":
            ax.set_facecolor(st.background)
        if dark:
            _apply_dark_axes(ax)
        if st.show_grid:
            _apply_grid(ax, st)

    pvals = np.asarray(spec["pvals"], dtype=float)
    lss = ["-", "--", ":"]
    if series_styles:
        series_styles = list(series_styles) + [None] * 3
    else:
        series_styles = [None] * 3
    for j, br in enumerate(spec["branches"]):
        c, _ls, lw, _mk = st.series_props(j)
        for i in range(br["eig"].shape[1]):
            ov = series_styles[i] or {}
            cc = ov.get("color") or c
            ll = ov.get("ls") or lss[i % 3]
            re = br["eig"][:, i].real
            im = br["eig"][:, i].imag
            # 图例逐曲线标注: λi(Ej), Ej=第 j 支平衡点(平衡点习惯记 E)
            lbl = rf"$\lambda_{{{i + 1}}}(E_{{{j + 1}}})$"
            ax1.plot(pvals, re, color=cc, ls=ll, lw=lw, label=lbl)
            ax2.plot(pvals, im, color=cc, ls=ll, lw=lw)

    seen_p = {}
    for ev in spec["events"]:
        seen_p.setdefault(round(ev["p"], 12), set()).add(ev["kind"])
    for p, kinds in sorted(seen_p.items()):
        for ax in (ax1, ax2):
            ax.axvline(p, color=GRAY, lw=0.8, ls=":")
        tag = "Hopf" if "hopf" in kinds else "SN"
        ax1.annotate(tag, xy=(p, 1.0),
                     xycoords=("data", "axes fraction"),
                     xytext=(0, -1), textcoords="offset points",
                     ha="center", va="top", fontsize=8, color=GRAY)

    ax1.axhline(0.0, color=GRAY, lw=0.8, ls="--")
    ax1.set_ylabel(r"$\mathrm{Re}\,\lambda$")
    ax2.axhline(0.0, color=GRAY, lw=0.8, ls="--")
    ax2.set_ylabel(r"$\mathrm{Im}\,\lambda$")
    ax2.set_xlabel(rf"Parameter ${param_name}$")
    if spec["branches"]:
        n_curve = sum(br["eig"].shape[1] for br in spec["branches"])
        # 图例约定: ≤4 项占一行; ≥5 项分两行, 均衡拆分(每行 ≤4)
        ncol = n_curve if n_curve <= 4 else -(-n_curve // 2)
        top_legend(ax1, style=st, ncol=ncol, fontsize=8)
    for ax in (ax1, ax2):
        style_axes(ax, style=st, fig_kind="lyapunov")
    ax1.tick_params(labelbottom=False)
    return [(f"平衡点特征值谱 (Re λ, Im λ vs {param_name})", fig)]


def plot_floquet_spectrum(spec, param_name="a", size=FIG_INCH1, style=None,
                          series_styles=None):
    """周期轨道 Floquet 乘子谱: 上幅 Re(λ), 下幅 |λ|(对数) + 单位圆参考线。

    spec : engine.floquet_spectrum 的返回值
    与平衡点谱的区别: 这里的判据是 **|λ| = 1**(单位圆), 不是 Re(λ)=0。
      |λ| 上穿 1 且穿点接近 -1 -> 倍周期(flip)
      |λ| 上穿 1 且穿点接近 +1 -> 周期轨道鞍结(cycle fold)
      |λ| 上穿 1 且为复对       -> 环面(Neimark-Sacker)
    下幅用对数刻度, 因为乘子可以跨好几个量级(强收缩方向 ~1e-7)。
    图例逐曲线标注 λi(Γj), Γj = 第 j 条周期轨道。
    series_styles : 可选, 每条 λ 的样式覆盖(同 plot_eigen_spectrum)。
    """
    st = style_kwarg(style)
    st.apply_rcparams()
    fig = Figure(figsize=size, dpi=DPI_SCREEN)
    if st.background and st.background != "white":
        fig.patch.set_facecolor(st.background)
    ax1 = fig.add_subplot(211)
    ax2 = fig.add_subplot(212, sharex=ax1)
    dark = st.background and st.background != "white" and \
        _is_dark(st.background)
    for ax in (ax1, ax2):
        if st.background and st.background != "white":
            ax.set_facecolor(st.background)
        if dark:
            _apply_dark_axes(ax)
        if st.show_grid:
            _apply_grid(ax, st)

    pvals = np.asarray(spec["pvals"], dtype=float)
    n_mul = int(spec.get("n_mul", 1))
    lss = ["-", "--", ":", "-."]
    if series_styles:
        series_styles = list(series_styles) + [None] * 4
    else:
        series_styles = [None] * 4
    # 下幅 |λ| 纵轴用全体正乘子的稳健分位数定界: 个别孤立离群点
    # (如级联末端 ~1e-11 的强收缩乘子)不应把对数轴拉出大片空白。
    _ab_all = np.concatenate([np.abs(br["eig"]).ravel()
                              for br in spec["branches"]]) \
        if spec["branches"] else np.asarray([])
    _pos = _ab_all[np.isfinite(_ab_all) & (_ab_all > 0)]
    if _pos.size:
        lo_lim = max(float(np.percentile(_pos, 0.5)) / 2.0, 1e-12)
        hi_lim = max(float(np.percentile(_pos, 99.9)) * 1.3, 1.05)
        lo_lim = min(lo_lim, 0.5)      # 下界不高于单位圆的一半
    else:
        lo_lim, hi_lim = 1e-12, 10.0
    for j, br in enumerate(spec["branches"]):
        c, _ls, lw, _mk = st.series_props(j)
        for i in range(br["eig"].shape[1]):
            ov = series_styles[i] or {}
            cc = ov.get("color") or c
            ll = ov.get("ls") or lss[i % 4]
            re = br["eig"][:, i].real
            ab = np.abs(br["eig"][:, i])
            lbl = rf"$\lambda_{{{i + 1}}}(\Gamma_{{{j + 1}}})$"
            ax1.plot(pvals, re, color=cc, ls=ll, lw=lw, label=lbl)
            ax2.plot(pvals, np.clip(ab, 1e-14, None), color=cc, ls=ll, lw=lw)

    tag_cn = {"flip": "flip", "cycle-fold": "fold",
              "neimark-sacker": "NS"}
    seen_p = {}
    for ev in spec["events"]:
        seen_p.setdefault(round(ev["p"], 12), set()).add(ev["kind"])
    for p, kinds in sorted(seen_p.items()):
        for ax in (ax1, ax2):
            ax.axvline(p, color=GRAY, lw=0.8, ls=":")
        tag = "/".join(tag_cn.get(k, k) for k in sorted(kinds))
        ax2.annotate(tag, xy=(p, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(0, -1), textcoords="offset points",
                     ha="center", va="top", fontsize=8, color=GRAY)

    ax1.axhline(0.0, color=GRAY, lw=0.8, ls="--")
    ax1.set_ylabel(r"$\mathrm{Re}\,\lambda$")
    ax2.axhline(1.0, color=GRAY, lw=0.9, ls="--")
    ax2.set_yscale("log")
    ax2.set_ylim(lo_lim, hi_lim)
    ax2.set_ylabel(r"$|\lambda|$")
    ax2.set_xlabel(rf"Parameter ${param_name}$")
    if spec["branches"]:
        n_curve = sum(br["eig"].shape[1] for br in spec["branches"])
        # 图例约定: ≤4 项占一行; ≥5 项分两行, 均衡拆分(每行 ≤4)
        ncol = n_curve if n_curve <= 4 else -(-n_curve // 2)
        top_legend(ax1, style=st, ncol=ncol, fontsize=8)
    for ax in (ax1, ax2):
        style_axes(ax, style=st, fig_kind="lyapunov")
    ax1.tick_params(labelbottom=False)
    return [(f"周期轨道乘子谱 (Re λ, |λ| vs {param_name})", fig)]


def plot_l1_spectrum(spec, param_name="p", size=FIG_INCH, style=None):
    """第一 Lyapunov 系数谱 l1(p): 单幅曲线 + 符号底纹 + Hopf 候选标注。

    spec : normalform.l1_spectrum 的返回值
    曲线为沿平衡点分支延拓的 l1(p) (广义 Kuznetsov 公式, 非 Hopf 点亦有值);
    l1>0 区浅红底(亚临界环侧)、l1<0 区浅蓝底(超临界环侧);
    l1 过零且 Re λ 变号处画红点并标注 "Hopf"。
    Im λ → 0(公式奇异)处曲线留空(NaN 断开)。
    """
    st = style_kwarg(style)
    st.apply_rcparams()
    fig = Figure(figsize=size, dpi=DPI_SCREEN)
    if st.background and st.background != "white":
        fig.patch.set_facecolor(st.background)
    ax = fig.add_subplot(111)
    dark = st.background and st.background != "white" and _is_dark(st.background)
    if st.background and st.background != "white":
        ax.set_facecolor(st.background)
    if dark:
        _apply_dark_axes(ax)
    if st.show_grid:
        _apply_grid(ax, st)

    p = np.asarray(spec["pvals"], dtype=float)
    l1 = np.asarray(spec["l1"], dtype=float)
    lam = np.asarray(spec["lam"])

    # 符号底纹(仅在有限段着色)
    fin = np.isfinite(l1)
    pv = np.where(fin, p, np.nan)
    if fin.any():
        ax.fill_between(pv, l1, 0.0, where=(l1 > 0) & fin,
                        color="#f6c8c8" if not dark else "#5a2b2b",
                        alpha=0.55, linewidth=0, zorder=1)
        ax.fill_between(pv, l1, 0.0, where=(l1 < 0) & fin,
                        color="#c8ddf6" if not dark else "#24395a",
                        alpha=0.55, linewidth=0, zorder=1)
    ax.axhline(0.0, color="#888888", lw=0.9, ls="--", zorder=2)
    ax.plot(p, l1, color="#1a4d8f" if not dark else "#7fb2e5",
            lw=1.6, zorder=3, label=r"$\ell_1(p)$")

    # Hopf 候选
    for h in spec.get("hopf", []):
        ax.plot([h["p"]], [0.0], marker="o", ms=7, color="red",
                zorder=5, mec="darkred", mew=0.8)
        ax.annotate("Hopf", (h["p"], 0.0), textcoords="offset points",
                    xytext=(5, -13), fontsize=9, color="red", ha="left")

    ax.set_xlabel(param_name)
    ax.set_ylabel(r"$\ell_1$")
    # 图例置顶(两行两列, 避开曲线区)
    from matplotlib.patches import Patch
    handles = [Patch(fc="#c8ddf6" if not dark else "#24395a",
                     label="supercritical " + r"($\ell_1<0$)"),
               Patch(fc="#f6c8c8" if not dark else "#5a2b2b",
                     label="subcritical " + r"($\ell_1>0$)"),
               plt.Line2D([], [], color="#1a4d8f" if not dark else "#7fb2e5",
                          lw=1.6, label=r"$\ell_1(p)$"),
               plt.Line2D([], [], marker="o", color="red", ls="",
                          label="Hopf")]
    ax.legend(handles=handles, loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=8,
              columnspacing=1.4, handlelength=1.6)
    fig.tight_layout()
    return [(f"第一 Lyapunov 系数谱 (l1 vs {param_name})", fig)]




def plot_basin_stability(spec, param_name="a", size=FIG_INCH1, style=None):
    """盆地测度扫描 S_B(p): 上幅各列盆地占比(堆叠面积), 下幅吸引子个数与盆地熵

    spec : extra.basin_stability_scan 的返回值
    上幅纵轴 0..1, 每一层是一类终态(平衡点 E0../周期轨 LC1../混沌/未定/发散),
    层宽即该吸引子的 basin stability; 出现-消失事件画竖点线并标注。
    下幅左轴吸引子个数 N_att(阶梯线), 右轴盆地测度熵 H = -Σ f ln f(nat):
    单吸引子时 H=0, 多稳态共存时 H>0, 危机(=盆地突变)表现为 N_att 与 H 的跳变。
    配色与吸引子盆一致: 平衡点走序列色, 周期轨用品红系, 混沌灰、未定浅灰。
    """
    st = style_kwarg(style)
    st.apply_rcparams()
    fig = Figure(figsize=size, dpi=DPI_SCREEN)
    if st.background and st.background != "white":
        fig.patch.set_facecolor(st.background)
    ax1 = fig.add_subplot(211)
    ax2 = fig.add_subplot(212, sharex=ax1)
    dark = st.background and st.background != "white" and _is_dark(st.background)
    for ax in (ax1, ax2):
        if st.background and st.background != "white":
            ax.set_facecolor(st.background)
        if dark:
            _apply_dark_axes(ax)
        if st.show_grid:
            _apply_grid(ax, st)

    info = spec["info"]
    ps = np.asarray(spec["values"], dtype=float)
    frac = np.asarray(spec["frac"], dtype=float)
    labels = list(spec["labels"])
    K = frac.shape[1]

    # ---- 配色(与吸引子盆同一套槽位语义) ----
    base = [("#%02x%02x%02x" % tuple(int(round(255 * c)) for c in col))
            for col in st.colors]
    seen, palette = set(), []
    for h in base + ["#d62728", "#1f77b4", "#2ca02c", "#9467bd",
                     "#ff7f0e", "#8c564b", "#17becf", "#bcbd22"]:
        if h not in seen:
            seen.add(h)
            palette.append(h)
    lc_pal = ["#ff00ff", "#e377c2", "#c44e9c", "#a0468a", "#7b3f8f"]
    lc0 = int(info.get("lc_slot0", 0))
    ch = int(info.get("chaos_slot", K - 2))
    und = int(info.get("und_slot", K - 1))
    colors = []
    for k in range(K):
        if k < lc0:
            colors.append(palette[k % len(palette)])
        elif k < ch:
            colors.append(lc_pal[(k - lc0) % len(lc_pal)])
        elif k == ch:
            colors.append("#8c8c8c")
        elif k == und:
            colors.append("#b8b8b8")
        else:
            colors.append("#dcdcdc")

    cols = [k for k in range(K) if frac[:, k].max() > 0]
    if cols:
        ax1.stackplot(ps, *[frac[:, k] for k in cols],
                      colors=[colors[k] for k in cols],
                      labels=[labels[k] for k in cols],
                      alpha=0.92, edgecolor="white", linewidth=0.3)
    ax1.set_ylim(0.0, 1.14)          # 顶部留窄白带给图例(室内图例规范)
    ax1.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax1.set_ylabel(r"Basin fraction $S_B$")
    ax1.set_title(rf"Basin stability vs ${param_name}$", fontsize=11)
    ax1.tick_params(labelbottom=False)
    if cols:
        top_legend(ax1, style=st, ncol=min(len(cols), 5), fontsize=8)

    # ---- 事件: 占比跨过阈值的参数点(图内标注用英文, 避免中文字形缺失) ----
    seen_p = {}
    for p_mid, name, kind in spec.get("events") or []:
        tag = (name + (" birth" if kind == "出现" else " loss"))
        seen_p.setdefault(round(float(p_mid), 12), []).append(tag)
    for p, tags in sorted(seen_p.items()):
        for ax in (ax1, ax2):
            ax.axvline(p, color=GRAY, lw=0.7, ls=":")
        ax2.annotate("/".join(tags), xy=(p, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(0, -1), textcoords="offset points",
                     ha="center", va="top", fontsize=7, color=GRAY,
                     rotation=90)

    # ---- 下幅: 吸引子个数 + 盆地熵 ----
    ax2.step(ps, np.asarray(spec["n_att"], dtype=float), where="mid",
             color=BLACK, lw=1.2)
    ax2.set_ylabel(r"attractor count $N_{\mathrm{att}}$")
    ax2.set_xlabel(rf"Parameter ${param_name}$")
    ymax = max(2.0, float(np.max(spec["n_att"])) + 0.6)
    ax2.set_ylim(0.0, ymax)
    ax2b = ax2.twinx()
    ax2b.plot(ps, np.asarray(spec["entropy"], dtype=float), ls="--", lw=1.0,
              color=palette[1 % len(palette)], marker="o", ms=2.5)
    ax2b.set_ylabel("basin entropy $H$ (nat)", fontsize=9)
    ax2b.set_ylim(bottom=0.0)
    if dark:
        _apply_dark_axes(ax2b)
    for ax in (ax1, ax2):
        style_axes(ax, style=st, fig_kind="lyapunov")
    try:
        fig.tight_layout()               # 双 y 轴标签较宽, 防右缘裁剪
    except Exception:
        pass
    return [(f"盆地测度 S_B vs {param_name}", fig)]


# 注: 原先这里有 plot_kaplan_yorke(), 但 runner 从未调用它 —— Kaplan-Yorke
# 维数 D_L 只出现在 Lyapunov 谱的报告文本与 CSV 里, 不单独出图。既然不出图,
# 函数与「绘图设置」里的对应行一并删除(避免维护一个永不执行的死代码)。


# ======================================================================
# 6. v1.1 扩展分析图: 功率谱 / 吸引子盆 / 参数平面 / 盒维
# ======================================================================
def plot_power_spectrum(f, amp, info, var_label="x", size=FIG_INCH1,
                        color=BLACK, style=None, ls=None, lw=None,
                        xlim=None, ylim=None):
    """单边幅值谱图: 横轴频率(Hz), 纵轴幅值

    多变量同图: amp / f / info / var_label 传 list(逐变量一条)即可在同一张图上
    叠加多条谱线 —— 按配色方案循环取色, 图例置顶(与 Lyapunov 谱图同一套约定)。
    单变量(默认或只填一个变量名)行为与旧版完全一致: 单条曲线、恒为黑色、
    不画图例, 保证默认出图不变。

    谱线样式(color / ls / lw, 来自「扩展分析 → 功率谱」的三项控件, 留空=不覆盖):
      color: 单色(全部谱线同色)或逗号分隔(逐变量指定); 留空 ->
             单变量仍为黑(与旧版一致), 多变量按配色方案循环取色;
      ls   : 中文名(实线/虚线/点线/点划线/长短点线/长虚线)或 matplotlib 线型码;
      lw   : 数值线宽。
    坐标范围(来自「扩展分析 → 功率谱」的两个范围框, 留空=自适应):
      xlim : (fmin, fmax) 横轴频率范围(Hz) —— 默认 0 ~ Nyquist 频率;
      ylim : (amin, amax) 纵轴幅值范围     —— 默认按数据自适应。
    """
    st = style_kwarg(style)
    fig, ax = new_fig(size, style=st)

    def _seq(v):
        return isinstance(v, (list, tuple))

    multi = _seq(amp)
    if multi:
        amps = list(amp)
        fs = list(f) if _seq(f) else [f] * len(amps)
        infos = list(info) if _seq(info) else [info] * len(amps)
        labels = (list(var_label) if _seq(var_label)
                  else [f"{var_label}{i+1}" for i in range(len(amps))])
    else:
        amps, fs, infos, labels = [amp], [f], [info], [str(var_label)]

    # ---- 谱线样式覆盖(留空 -> 沿用配色方案 / 线型方案 / 全局线宽) ----
    # color / ls / lw 均支持"逗号分隔逐变量指定"
    def _split(v):
        """拆逗号分隔的逐变量值列。
        **保留空位**(例如 "红,,蓝" -> ["红","","蓝"])，否则后面的值会错位;
        全空才返回 None(走默认流程)。"""
        if v is None or v == "":
            return None
        if isinstance(v, str):
            items = [s.strip() for s in
                     v.replace("，", ",").replace("；", ",").split(",")]
        elif isinstance(v, (list, tuple)):
            items = ["" if s is None else str(s).strip() for s in v]
        else:
            items = [str(v)]
        return items if any(items) else None

    # 按位解析: 第 i 个值对应第 i 条曲线;
    # 某位留空 -> 该条走默认(单变量黑色 / 多变量配色方案·线型方案)
    # 只填一个值时会只影响第一条曲线, 余下各条保持默认 —— 这比
    # "循环取最后一个"更符合「逐变量设置」的语义
    n = len(amps)
    col_spec = _split(color) or []
    ls_spec = _split(ls) or []
    lw_spec = _split(lw) or []

    def _slot(spec, i):
        """取第 i 位; 越界或该位留空的词条返回 None"""
        if i >= len(spec):
            return None
        v = spec[i]
        return v if v not in (None, "") else None

    for i, (fi, ai, lab) in enumerate(zip(fs, amps, labels)):
        c, ls_i, lw_i, _mk = st.series_props(i)
        # 颜色
        cv = _slot(col_spec, i)
        ci = _scatter_color(cv, None) if cv else (c if multi else BLACK)
        # 线型
        lv = _slot(ls_spec, i)
        lsv = SINGLE_LINESTYLES.get(lv, lv) if lv else None
        # 粗细
        wv = _slot(lw_spec, i)
        try:
            lwv = float(wv) if wv is not None else None
        except (TypeError, ValueError):
            lwv = None
        ax.plot(fi, ai, color=ci,
                ls=lsv if lsv is not None else ls_i,
                lw=lwv if lwv is not None else lw_i,
                label=rf"${lab}(t)$" if multi else None)

    xmax = 1.0
    for fi in fs:
        arr = np.asarray(fi, dtype=float).ravel()
        if arr.size:
            xmax = max(xmax, float(arr[-1]))
    # 横轴: 指定范围优先(留空=0~Nyquist, 与旧版一致)
    if xlim:
        lo, hi = float(xlim[0]), float(xlim[1])
        if hi > lo:
            ax.set_xlim(lo, hi)
        else:
            ax.set_xlim(0.0, xmax)
    else:
        ax.set_xlim(0.0, xmax)
    if ylim:
        lo, hi = float(ylim[0]), float(ylim[1])
        if hi > lo:
            ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Frequency $f$ (Hz)")
    ax.set_ylabel("Amplitude" if multi
                  else rf"Amplitude of ${labels[0]}(t)$")
    ax.set_title("Power spectrum", fontsize=st.title_size)

    def _drop(d):
        return int(d.get("dropped_nonfinite", 0)) if isinstance(d, dict) else 0

    n_bad = max((_drop(d) for d in infos), default=0)
    if n_bad:
        n_pts = int(infos[0].get("n", 0)) if isinstance(infos[0], dict) else 0
        ax.set_title(f"Power spectrum (N={n_pts}, "
                     f"{n_bad} non-finite dropped)",
                     fontsize=max(8, st.title_size - 1))
    if multi:
        top_legend(ax, style=st)
    style_axes(ax, style=st, fig_kind="power")
    name = ("功率谱 " + ",".join(str(s) for s in labels) if multi
            else f"功率谱 {labels[0]}")
    return [(name, fig)]


def plot_basin(X, Y, basin, info, size=FIG_INCH1, style=None):
    """吸引子盆: 初值网格 -> 终态归属平衡点的着色图"""
    from matplotlib.colors import ListedColormap, BoundaryNorm
    from matplotlib.patches import Patch
    st = style_kwarg(style)
    fig, ax = new_fig(size, style=st)
    # 兼容两种输入: run_all 传 1D 坐标轴(xs, ys), demo 传 2D meshgrid
    if getattr(X, "ndim", 0) == 1 and getattr(Y, "ndim", 0) == 1:
        X, Y = np.meshgrid(X, Y)
    K = int(basin.max()) + 1
    # 用「配色方案」的主色作为盆地图的分类色, 使整套图配色统一
    base = [("#%02x%02x%02x" % tuple(int(round(255 * c)) for c in col))
            for col in st.colors]
    # 去重并补足
    seen, palette = set(), []
    for h in base + ["#d62728", "#1f77b4", "#2ca02c", "#9467bd",
                     "#ff7f0e", "#8c564b", "#e377c2", "#17becf", "#bcbd22"]:
        if h not in seen:
            seen.add(h)
            palette.append(h)
    OUTSIDE_GRAY = "#cfcfcf"                       # 标签外(周期/混沌吸引子)固定灰
    # ---- 平衡点自定义样式(颜色/符号/大小) ----
    # info["eq_styles"]: list[dict], 每个 = {"color":, "marker":, "size":};
    #   字段空/缺省 -> 用系统默认(调色板色 / 圆 / 6)。
    #   灰度打印时颜色无法区分, 故允许每平衡点单独指定 marker 形状 + 大小,
    #   图例与盆域叠加的符号一致, 灰度下靠形状区分。
    _eq_styles = info.get("eq_styles") or []
    _n_style = len(_eq_styles) if isinstance(_eq_styles, (list, tuple)) else 0
    # outside 颜色: 用户末行(列表末位)自定义 或 默认浅灰; 同时用于底图灰区与图例
    _ostyle = (_eq_styles[_n_style - 1] if (
        isinstance(_eq_styles, (list, tuple))
        and 0 <= (_n_style - 1) < len(_eq_styles)) else None)
    outside_color = (isinstance(_ostyle, dict) and _ostyle.get("color")) or OUTSIDE_GRAY
    # 标签槽位(方案 A): info 携带 outside_label(灰"标签外/未定")与
    # lim_label/chaos_label(极限环/混沌, 固定槽位 6/7)。
    # 旧版无条件把末位 K-1 涂灰, 分类启用后会误伤混沌槽位, 改为按 info 槽位着色。
    outside_lab = info.get("outside_label", K - 1)
    _classify = bool(info.get("classify_non_eq", False))
    lim_lab = info.get("lim_label")
    chaos_lab = info.get("chaos_label")
    colors = [palette[i % len(palette)] for i in range(K)]
    if isinstance(outside_lab, int) and 0 <= outside_lab < K:
        colors[outside_lab] = outside_color
    def _style_of(k):
        _s = _eq_styles[k] if (isinstance(_eq_styles, (list, tuple)) and 0 <= k < len(_eq_styles)) else None
        if not isinstance(_s, dict):
            _s = {}
        return (
            _s.get("color") or palette[k % len(palette)],
            _s.get("marker") or "o",
            float(_s.get("size")) if _s.get("size") not in (None, "") else 6.0,
        )
    # 把平衡点 k 的自定义颜色同步进 colormap(盆域底色也用自定义色)
    for k in range(K):       # 平衡点自定义色; 灰"标签外"槽位不覆盖
        if k == outside_lab:
            continue
        if (isinstance(_eq_styles, (list, tuple)) and k < len(_eq_styles)
                and isinstance(_eq_styles[k], dict) and _eq_styles[k].get("color")):
            colors[k] = _eq_styles[k]["color"]
    cmap = ListedColormap(colors)
    bounds = np.arange(0, K + 1) - 0.5
    norm = BoundaryNorm(bounds, cmap.N)
    ax.pcolormesh(X, Y, basin, cmap=cmap, norm=norm, shading="auto",
                  rasterized=True)
    pv = info.get("plane", ["x", "y"])
    ax.set_xlabel(rf"${pv[0]}$")
    ax.set_ylabel(rf"${pv[1]}$")
    ax.set_title(f"Basin of attraction ({pv[0]}-{pv[1]})",
                 fontsize=st.title_size)
    style_axes(ax, style=st, fig_kind="basin")
    # 图例: 带颜色块的 Patch 句柄。位置/字号/边框/换行全部跟随「绘图设置」,
    # 与其余图例(top_legend)保持一致; 文字只用 E0/E1/... 不带坐标。
    n_eq = int(info.get("n_equilibria", 0))
    K = int(basin.max()) + 1
    _present = set(int(v) for v in np.unique(basin))
    has_outside = (isinstance(outside_lab, int) and outside_lab in _present)
    def _neq_slot_style(_nl):
        """极限环/混沌槽位的自定义样式 dict。

        槽位 6/7 与「平衡点/类别样式」面板行 6/7(limit cycle/chaos)一一对应
        (n_eq<=6 时); 平衡点超过 6 个时槽位自动顺延, 不再对应面板行, 返回
        空 dict 走系统默认(palette 槽位色 #ff00ff/#8c8c8c)。
        """
        if (n_eq <= 6 and isinstance(_eq_styles, (list, tuple))
                and 0 <= _nl < len(_eq_styles)
                and isinstance(_eq_styles[_nl], dict)):
            return _eq_styles[_nl]
        return {}
    # ---- 盆域符号叠加(灰度可区分) ----
    # 每个平衡点区域按网格步长稀疏撒该平衡点的 marker, 符号/大小/颜色与图例一致。
    _stride = max(1, int(round(min(basin.shape) / 22.0)))
    _mask = basin[::_stride, ::_stride]
    for k in range(n_eq):
        if k >= K:
            break
        if not (basin == k).any():
            continue
        _col, _mk, _sz = _style_of(k)
        _yi, _xi = np.nonzero(_mask == k)
        _ys = _yi * _stride
        _xs = _xi * _stride
        if _ys.size == 0:
            continue
        ax.scatter(X[_ys, _xs], Y[_ys, _xs],
                   marker=_mk, s=float(_sz) * 18.0, c=_col,
                   linewidths=0.4, edgecolors="k", alpha=0.95, zorder=3)
    # outside 区域符号叠加: 用末行(标签外)自定义的 marker/size, 颜色取区域色
    # (与底图/图例同源), 靠黑描边在灰度下也能区分形状。
    if has_outside:
        _ocol, _omk, _osz = _style_of(_n_style - 1)
        _yi, _xi = np.nonzero(_mask == outside_lab)
        _ys = _yi * _stride
        _xs = _xi * _stride
        if _ys.size > 0:
            ax.scatter(X[_ys, _xs], Y[_ys, _xs],
                       marker=_omk, s=float(_osz) * 18.0, c=outside_color,
                       linewidths=0.4, edgecolors="k", alpha=0.95, zorder=3)
    # 极限环/混沌区域符号叠加(与图例同 marker, 灰度打印可区分)。
    # 用户在样式面板行 6/7 自定义的颜色/符号/大小优先; 留空回退
    # palette 槽位色(#ff00ff/#8c8c8c)与默认符号 ^/X。
    for _nl, _nmk in ((lim_lab, "^"), (chaos_lab, "X")):
        if _classify and isinstance(_nl, int) and _nl in _present:
            _sd = _neq_slot_style(_nl)
            _ncol = _sd.get("color") or palette[_nl % len(palette)]
            _mkr = _sd.get("marker") or _nmk
            _ssz = (float(_sd["size"]) * 18.0
                    if _sd.get("size") not in (None, "") else 42.0)
            _yi, _xi = np.nonzero(_mask == _nl)
            _ys = _yi * _stride
            _xs = _xi * _stride
            if _ys.size > 0:
                ax.scatter(X[_ys, _xs], Y[_ys, _xs],
                           marker=_mkr, s=_ssz, c=_ncol,
                           linewidths=0.4, edgecolors="k", alpha=0.95, zorder=3)
    # 图例色块颜色必须与盆图 colormap 一致: 标签 k 的颜色恒为 palette[k]。
    # 不能直接取 colors[k]: colors 长度由 basin.max()+1 决定(只含网格里
    # 实际出现的标签), 当某个平衡点未吸引到任何网格点(如 E3/E4 全空)时
    # colors 会短于 n_eq, 索引越界 -> IndexError: list index out of range。
    def _legend_color(k):
        return palette[k % len(palette)]
    entries = []                       # [(label, color, marker, size), ...]
    _custom = info.get("eq_labels")     # 用户输入图例字母(list[str] 或 None); 空 -> 系统默认
    _actual = bool(info.get("legend_actual", False))
    if n_eq == 0:
        _c0, _m0, _s0 = _style_of(0)
        entries.append(("未收敛", _c0, _m0, _s0))
    else:
        if _actual:
            # 仅列出盆域中实际出现的平衡点标签(空盆域者不进图例)
            _eq_labels = [k for k in range(n_eq) if k in _present]
        else:
            _eq_labels = list(range(n_eq))   # 按平衡点清单全列
        for k in _eq_labels:
            # 顺序套用: 输入第 k 个字母 -> E{k}; 未输入则回退系统默认 E{k}
            _lab = _custom[k] if (_custom and k < len(_custom)) else f"E{k}"
            _col, _mk, _sz = _style_of(k)
            entries.append((_lab, _col, _mk, _sz))
        if has_outside:
            # "标签外"取输入列表末位(若有), 否则系统默认 "outside"; 固定符号
            _olab = (_custom[n_eq] if (_custom and len(_custom) > n_eq)
                     else "outside")
            _ocol, _omk, _osz = _style_of(_n_style - 1)
            _ocol = outside_color                    # 与底图灰区一致(自定义或默认灰)
            entries.append((_olab, _ocol, _omk, _osz))
    # 新增两类图例(方案 A 固定槽位): 极限环(6)/混沌(7)。
    # 默认英文标签(图例体系 E0/outside 亦为英文, 且中文字体缺字会渲染成 tofu);
    # 颜色/符号与叠加层同源(样式面板行 6/7 自定义优先, 留空回退 palette 槽位色);
    # legend_actual 打开时仅列出盆域中实际出现的类别。
    for _nl, _nmk, _ndef in ((lim_lab, "^", "limit cycle"),
                             (chaos_lab, "X", "chaos")):
        if not (_classify and isinstance(_nl, int)):
            continue
        if _actual and _nl not in _present:
            continue
        _sd = _neq_slot_style(_nl)
        _lcol = _sd.get("color") or palette[_nl % len(palette)]
        _lmk = _sd.get("marker") or _nmk
        _lsz = (float(_sd["size"])
                if _sd.get("size") not in (None, "") else 6.0)
        entries.append((_ndef, _lcol, _lmk, _lsz))
    if entries and st.legend_loc is not None:
        ecol = "#000000" if not _is_dark(st.background) else "#ffffff"
        from matplotlib.lines import Line2D
        handles = [Line2D([0], [0], marker=mk, color="none",
                          markerfacecolor=c, markeredgecolor="k",
                          markersize=float(sz) * 2.2, linestyle="None",
                          linewidth=0)
                   for lab, c, mk, sz in entries]
        leg_labels = [lab for lab, *_ in entries]
        loc = st.legend_loc
        outside = isinstance(loc, str) and "bbox" in loc
        _need_top = False          # 框内顶部: 需按图例实际高度上扩 y 轴
        # 框外/框内顶部: 条目<=4 一行横排, >=5 两行横排; 右侧竖排单列
        if outside and "右侧" in st.legend_pos:
            ncol = 1                      # 右侧: 竖排单列
        elif len(entries) <= 4:
            ncol = len(entries)           # 条目<=4: 一行横排
        else:
            ncol = (len(entries) + 1) // 2  # 条目>=5: 两行横排
        leg_kw = dict(loc=loc, ncol=ncol, fontsize=st.legend_size,
                      handlelength=1.2, handleheight=1.0, handletextpad=0.6)
        fs = LEGEND_FRAMES.get(getattr(st, "legend_frame", "无"), None)
        leg_kw["frameon"] = bool(fs)   # 跟随「图例边框」: 无 -> 不画框
        if outside:
            # 框外: 图例钉在坐标框**外侧**(紧贴框顶/框右)。
            # ⚠ 锚点必须用 ax.transAxes(坐标框坐标)而非 fig.transFigure(图幅坐标):
            #   图幅比例是写死的(0.86), 而坐标框顶实际在 0.88 —— 图例会向下
            #   长出一截压进框内, 遮住数据(用户截图即此现象)。
            #   用 transAxes 后, 锚点永远贴着坐标框边缘, tight_layout 重排后也不失效。
            fig._outside_legend_space = st.legend_pos   # 供 finish 预留空间
            leg_kw["bbox_transform"] = ax.transAxes
            leg_kw["borderaxespad"] = 0.0
            if "顶部" in st.legend_pos:
                leg_kw["loc"] = "lower center"
                leg_kw["bbox_to_anchor"] = (0.5, 1.0)
            elif "右侧" in st.legend_pos:
                leg_kw["loc"] = "center left"
                leg_kw["bbox_to_anchor"] = (1.0, 0.5)
            else:
                leg_kw["loc"] = "lower center"
                leg_kw["bbox_to_anchor"] = (0.5, 1.0)
        elif "顶部" in st.legend_pos:
            # 框内顶部: 图例横排压在坐标框顶部内侧的空白带里。
            # 所需空白带高度取决于图例**实际渲染高度**(行数 x 字号),
            # 固定比例(如 0.10) 在两行/三行图例时不够, 第二行会压住数据。
            # 这里先按经验比例占位, 待图例建好、量出真实高度后再精确修正。
            _need_top = True
        try:
            leg = ax.legend(handles, leg_labels, **leg_kw)
        except Exception:
            leg = ax.legend(handles, leg_labels, loc="best",
                           fontsize=st.legend_size, ncol=ncol,
                           handlelength=1.2, handleheight=1.0)
        if _need_top:
            # 按图例实际尺寸**解析求解**需要上扩多少 y 轴, 保证整块图例
            # (含全部行 + borderaxespad 边距) 都落在数据上方的空白带里。
            # 为什么不能用固定比例: 两行图例约占坐标框高 16.4%、三行约 23.9%,
            # 固定 0.10 在两行时不够, 第二行会压住盆域数据(用户截图即此现象)。
            # 为什么不用"占位后再修正": 图例 bbox 只跟坐标框位置有关、与 ylim 无关,
            # 故一次解析求解即可, 无需迭代。
            try:
                _r = fig._get_renderer()
                _lb = leg.get_window_extent(_r)
                _ab = ax.get_window_extent(renderer=_r)
                # 统一换算成 point, 使结果与 dpi/图幅尺寸无关
                _k = 72.0 / fig.dpi
                _A = _ab.height * _k            # 坐标框高(pt)
                _H = _lb.height * _k            # 图例高(pt)
                # borderaxespad(默认 0.5 x 字号) + 2pt 余量, 防图例贴住数据顶边
                _M = 0.5 * float(st.legend_size) + 2.0
                _y0, _y1 = ax.get_ylim()
                _vtop = float(np.max(Y))        # 数据实际顶界
                _den = _A - _H - _M
                if (_den > 0 and np.isfinite(_y0) and np.isfinite(_y1)
                        and _y1 > _y0 and _vtop > _y0):
                    # 条件: 图例底边(像素) >= 数据顶边(像素), 解得所需数据范围
                    _y1_new = _y0 + (_vtop - _y0) * _A / _den
                    ax.set_ylim(_y0, max(_y1_new, _y1))
            except Exception:
                # 量测失败(如无可用 renderer): 退回经验值
                y0, y1 = ax.get_ylim()
                if np.isfinite(y0) and np.isfinite(y1) and y1 > y0:
                    ax.set_ylim(y0, y1 + 0.20 * (y1 - y0))
        if outside:
            # 框外图例: 图例画在坐标框外, 必须在**图幅**上预留出它的空间,
            # 否则会被图幅边缘裁掉。
            # ⚠ 不能只依赖 finish() 里的 subplots_adjust: GUI 的存图路径走
            #   fig.savefig 直存(不调 finish), 那里预留不生效 -> 这里自行预留。
            # ⚠ 顺序要点: 图例锚在 ax.transAxes 的框顶, 坐标框一动它就跟着动;
            #   故必须**先按图例实际高度把坐标框下移留出空间**, 图例才落在留白处。
            try:
                _r = fig._get_renderer()
                _lb = leg.get_window_extent(_r)
                _fw, _fh = fig.get_size_inches() * fig.dpi
                if "顶部" in st.legend_pos:
                    # 图例高度(px) -> 图幅比例, 坐标框顶下移这么多
                    _leg_h = _lb.y1 - _lb.y0
                    _sp = fig.subplotpars
                    _new_top = _sp.top - (_leg_h + 6.0) / _fh
                    fig.subplots_adjust(top=min(_sp.top, max(0.30, _new_top)))
                    # ⚠ 标题默认贴在坐标框顶边上方, 与框外图例**必然重叠**
                    #   (实测: 图例 y 150~178, 标题 y 155~169 完全压住)。
                    #   标题改用 figure 级 suptitle: 其位置按**图幅**定位,
                    #   不受 tight_layout 重排坐标框的影响, 存图/画布两条路径一致。
                    _t = ax.get_title()
                    if _t:
                        ax.set_title("")
                        try:
                            _fig_h_px = _fh
                            _leg_top = _lb.y1 + 6.0
                            _sup_y = min(0.985, (_leg_top + 16.0) / _fig_h_px)
                            fig.suptitle(_t, y=_sup_y, fontsize=st.title_size)
                        except Exception:
                            pass
                elif "右侧" in st.legend_pos:
                    _leg_w = _lb.x1 - _lb.x0
                    _sp = fig.subplotpars
                    _new_right = _sp.right - (_leg_w + 6.0) / _fw
                    fig.subplots_adjust(right=min(_sp.right, max(0.30, _new_right)))
            except Exception:
                pass
        if fs is not None:
            try:
                frm = leg.get_frame()
                if frm is not None:
                    frm.set_linestyle(fs[0]); frm.set_linewidth(fs[1])
                    frm.set_edgecolor("#dddddd" if _is_dark(st.background) else "black")
            except Exception:
                pass
        if leg_kw.get("frameon"):
            try:
                leg.get_frame().set_alpha(0.85)   # 半透明底板, 压住图区也能看清
            except Exception:
                pass
    return [(f"吸引子盆 {pv[0]}-{pv[1]}", fig)]

def plot_parameter_plane(V1, V2, Z, info, size=FIG_INCH1, style=None):
    """参数平面: LE1 用发散色标(0 为黑等值线); record 用顺序色标

    v1.5.2: 负值区 / 正值区(或 record 的低值端/高值端)的颜色可由
    「扩展分析 → 双参数扫描」的两个下拉框指定, 见 PlotStyle.plane_colormap。
    两端都留空时用内置 RdBu_r / viridis, 出图与旧版逐像素一致。
    """
    st = style_kwarg(style)
    fig, ax = new_fig(size, style=st)
    metric = info.get("metric", "le1")
    if metric == "le1":
        zmax = float(np.nanmax(np.abs(Z))) if np.isfinite(np.nanmax(np.abs(Z))) else 1.0
        cmap = st.plane_colormap(sequential=False)
        mesh = ax.pcolormesh(V1, V2, Z, cmap=cmap, shading="auto",
                             vmin=-zmax, vmax=zmax, rasterized=True)
        try:
            ax.contour(V1, V2, Z, levels=[0.0], colors="k", linewidths=1.0)
        except Exception:
            pass
        ax.set_title("LE1 parameter plane ($\\lambda_1>0$: chaotic)",
                     fontsize=st.title_size)
    else:
        mesh = ax.pcolormesh(V1, V2, Z, cmap=st.plane_colormap(sequential=True),
                             shading="auto", rasterized=True)
        ax.set_title("record parameter plane", fontsize=st.title_size)
    cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("λ1" if metric == "le1" else "record",
                 fontsize=st.legend_size)
    p1, p2 = info.get("p1", "p1"), info.get("p2", "p2")
    ax.set_xlabel(rf"Parameter ${p1}$")
    ax.set_ylabel(rf"Parameter ${p2}$")
    style_axes(ax, style=st, fig_kind="plane")
    return [(f"参数平面 {p1}×{p2} ({metric})", fig)]


def plot_box_dimension(eps, N, slope, info, size=FIG_INCH1, style=None):
    """盒计数维: log(1/eps) - log N(eps) 散点 + 拟合直线"""
    st = style_kwarg(style)
    fig, ax = new_fig(size, style=st)
    c0, _ls0, lw0, _mk = st.series_props(0)
    c1, _ls1, lw1, _mk1 = st.series_props(1)
    x = np.log(1.0 / np.asarray(eps, dtype=float))
    y = np.log(np.asarray(N, dtype=float))
    ax.plot(x, y, "o", ms=5.0, color=c0, mfc=c0, mec=c0, label="data")
    x0, x1 = float(x.min()), float(x.max())
    ax.plot([x0, x1], [slope * x0, slope * x1], color=c1, lw=lw1,
            label=rf"fit $D={slope:.3f}$")
    ax.set_xlabel(r"$\log(1/\varepsilon)$")
    ax.set_ylabel(r"$\log N(\varepsilon)$")
    top_legend(ax, ncol=1, style=st)
    style_axes(ax, style=st, fig_kind="boxdim")
    ax.set_title("Box-counting dimension", fontsize=st.title_size)
    return [(f"盒计数维 D={slope:.3f}", fig)]


def save_all(figs, outdir, dpi=DPI_EXPORT, size_inch=None):
    """把 [(name, fig), ...] 全部存盘, 返回路径列表"""
    os.makedirs(outdir, exist_ok=True)
    paths = []
    for name, fig in figs:
        safe = "".join(ch if ch not in r'\/:*?"<>|' else "_" for ch in name)
        paths.append(finish(fig, os.path.join(outdir, safe), dpi=dpi,
                            size_inch=size_inch))
    return paths
