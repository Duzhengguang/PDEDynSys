# -*- coding: utf-8 -*-
"""启动 DynAnaSys 动力系统分析系统 (图形界面, 自包含单文件版)

本文件已内联原 dynanasys/gui.py 的全部界面实现, 直接运行即可, 无需再调用 gui.py。
双击本文件, 或在命令行执行:
    C:////Users////LNSZDZG////AppData////Local////Programs////Python////Python314////python.exe run_gui.py
"""
from __future__ import annotations
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# -*- coding: utf-8 -*-
"""DynAnaSys (Dynamic Analysis System) —— 动力系统分析系统, 桌面界面 (Tkinter)

交互流程
--------
1. 选预设 或 直接输入方程 -> 识别参数 -> 填参数值/初值
2. 勾选需要的分析项(时序/相图/庞加莱/分岔/Lyapunov)
3. 点"运行分析" -> 后台线程计算, 进度条与日志实时刷新
4. 右侧结果列表点选查看, 图已同时存为 PNG(出版级 dpi) + SVG

线程模型
--------
计算与绘图都在后台线程完成(Figure 与后端无关, 安全);
结果通过队列回传主线程, 由 TkAgg 画布显示。
"""

import os
import queue
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox, simpledialog

import numpy as np

from dynanasys.parser import (ODESystem, EquationParseError,
                             scan_parameters, parse_orders_text)
from dynanasys import models
from dynanasys.runner import AnalysisConfig, run_all, format_equilibria, \
    kaplan_yorke_dimension, classify_lyapunov, parse_triple_spec, run_all_stochastic
from dynanasys import engine
from dynanasys import fengine, fractional, sde
from dynanasys import extra, plotting
from dynanasys import bifscan, bifpoint           # 周期性分析 · 引擎①②
from dynanasys import cont                         # 平衡点分支延拓 · 引擎③
from dynanasys import complexity as _cx            # v3.6 复杂性分析
from dynanasys.runner import export_trajectory_csv, export_poincare_csv, \
    export_lyapunov_csv
from dynanasys.engine import CancelToken


# ======================================================================
# v4.22.0「特殊设置」页签用到的常量
# ======================================================================
# 初值来源: 「手动填入」= 用「系统定义」页填的初值(默认, 等同旧行为)
IC_SOURCES = ["手动填入", "随机生成", "预设·正方形四角", "预设·圆周四点",
              "预设·八点组合"]
# 停止方式: 「无」= 不设特殊停止规则, 改用「只画时间区间」的起止;
#           「固定时间终点」与「无」等价(终点固定在时间区间给的值)
STOP_MODES = ["无", "固定时间终点", "按周期数", "收敛即停", "相邻穿越间隔"]
# 预设初值组(2 维; 高维时其余分量补 0)
IC_PRESETS = {
    "预设·正方形四角": [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)],
    "预设·圆周四点": [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)],
    "预设·八点组合": [(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0),
                      (1.0, 1.0), (-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0)],
}


APP_TITLE = "DynAnaSys · PDEDynSys"
APP_NAME = "PDEDynSys"             # 本版产品线名 (DynAnaSys 系列 · 偏微分方程动力系统)
# 版本号单一来源: 直接取包内 __version__, 避免两处各改一次而不同步
from dynanasys import __version__ as APP_VERSION

DEFAULT_OUTDIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "output")


def _example_dir():
    """返回示例目录 example (frozen-aware)。

    源码模式: 与 run_gui.py 同目录下的 example；
    打包模式 (PyInstaller --onedir): example 随 exe 发布于同目录。
    目录不存在时兜底回退到程序基目录, 避免文件对话框定位到不存在路径。
    """
    base = os.path.dirname(os.path.abspath(__file__))
    if getattr(sys, "frozen", False):
        base = os.path.dirname(sys.executable)
    d = os.path.join(base, "example")
    return d if os.path.isdir(d) else base


# B5/B6 面板的预填示例规格(dynsys13 4.0 专属)
DDE_EXAMPLE = """\
# 离散时滞 ODE 规格: ~ 表示时滞量, 全系统共用 tau 行
# 时滞 logistic: r > pi/(2*tau) 时非零平衡点经时滞 Hopf 失稳(这里 r=2 超临界)
dx/dt = r*x*(1 - x~)
tau = 1.0
r = 2.0
x(0) = 0.5
"""

PDE_EXAMPLE = """\
# PDE-lite 规格(线法): 空间有限差分降维为大型 ODE
# Fisher-KPP: r > D*|lambda_1| 时零解失稳, 出现非零稳态
domain: 0, 1
N: 40
bc: dirichlet
param: D = 0.1, r = 1.5
init: u = sin(pi*x)
eq: u_t = D*u_xx + r*u*(1-u)
"""


def _style_sample_figs(style, n_series=4):
    """按给定样式生成一组示例图(供「绘图设置」页实时预览)

    用 4 条正弦曲线覆盖「逐初值点」的各档设置(颜色/线型/粗细),
    同时画一张相平面, 便于一次看清曲线与坐标轴两类设置的效果。
    """
    import numpy as np
    from dynanasys import plotting as _pl

    t = np.linspace(0.0, 40.0, 1600)
    results = []
    for i in range(n_series):
        w = 0.8 + 0.35 * i
        ph = 0.7 * i
        traj = np.vstack([np.sin(w * t + ph), np.cos(w * t + ph)])
        # 标签用 ASCII: 部分内置字体(Arial/黑体等)无中文字形,
        # 预览图若用中文会刷一串缺字警告。真实出图的标签来自系统定义。
        results.append((t, traj, f"IC{i+1}"))
    figs = _pl.plot_time_series(results, ["x", "y"], style=style)
    figs += _pl.plot_phase_2d(results[:3], ["x", "y"], style=style)
    return figs


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title(f"{APP_TITLE}   v{APP_VERSION}")
        self.geometry("1460x920")
        self.minsize(1120, 720)

        self.system = None
        self.figs = []
        self.saved_paths = []
        self.last_data = None         # run_all 返回的原始数据, 供"导出数据"菜单
        self.msgq = queue.Queue()
        self.token = None
        self.worker = None
        self.param_vars = {}          # 参数名 -> StringVar
        self.var_list = ["x", "y", "z"]
        self._canvas_widget = None
        self._toolbar = None
        self._sys_file_path = None    # 当前系统定义文件(文件菜单 用)

        self._build_menubar()
        self._build_layout()
        self.on_sys_kind()          # 初始化 α 输入框的禁用态与随机面板隐藏
        self.after(120, self._poll)
        self._log("就绪。可从左上角选择预设系统, 或直接在方程区输入。")
        self._log("方程写法: dx/dt = a*y*z   (也支持 x' = ... 或直接只写右端表达式)")
        self.load_preset(models.PRESETS[0].name)

    # ==================================================================
    # 界面搭建
    # ==================================================================
    RUN_BG = "#1a7f37"        # 运行按钮: 绿色
    RUN_BG_OFF = "#9aa0a6"    # 计算中的灰(禁用)色
    SAVE_BG = "#1f6feb"       # 「图片 ▾」菜单按钮: 蓝色
    SAVE_BG_OFF = "#9aa0a6"   # 保存按钮禁用态的灰
    SAVE_MODEL_BG = "#bf6a00"  # 「模型 ▾」菜单按钮: 琥珀色(与运行绿/图片蓝区分)
    FILE_ENTRY_MARK = "〔文件〕 "  # 打开系统文件后在预设下拉框中显示的条目前缀

    def _make_save_button(self, parent):
        """保存所有图片按钮: 蓝色, 仅在已有图时可用"""
        return tk.Button(parent, text="保存所有图片", command=self.on_save_all,
                         bg=self.SAVE_BG_OFF, fg="white",
                         font=("Microsoft YaHei", 10, "bold"),
                         padx=12, pady=5, relief=tk.RAISED,
                         cursor="hand2", disabledforeground="white",
                         state=tk.DISABLED)

    def _update_save_btn_state(self):
        """有图则可用, 无图/计算中则置灰(仅结果区「保存所有图片」按钮)"""
        busy = self.worker is not None and self.worker.is_alive()
        enabled = bool(self.figs) and not busy
        st = tk.NORMAL if enabled else tk.DISABLED
        btn = getattr(self, "save_btn", None)
        if btn is not None:
            btn.configure(state=st,
                          bg=self.SAVE_BG if enabled else self.SAVE_BG_OFF)

    def _set_running(self, running):
        """计算中禁用各「开始」按钮、启用各「停止」按钮"""
        state = tk.DISABLED if running else tk.NORMAL
        # 各页签自己的「开始/停止」按钮同步切换(基础性分析 / 扩展分析)
        for run_bn, stop_bn in (("ana_run_btn", "ana_stop_btn"),
                                ("ext_run_btn", "ext_stop_btn")):
            rb = getattr(self, run_bn, None)
            if rb is not None:
                rb.configure(state=state,
                             bg=self.RUN_BG_OFF if running else self.RUN_BG)
            sb = getattr(self, stop_bn, None)
            if sb is not None:
                sb.configure(state=tk.NORMAL if running else tk.DISABLED,
                             bg="#b03030" if running else "#9aa0a6")
        self._update_save_btn_state()

    def _build_layout(self):
        # ---------------- 顶部: 预设与状态 ----------------
        top = ttk.Frame(self, padding=(8, 6))
        top.pack(side=tk.TOP, fill=tk.X)
        ttk.Label(top, text="预设系统:").pack(side=tk.LEFT)
        self.preset_var = tk.StringVar()
        self.preset_cb = ttk.Combobox(top, textvariable=self.preset_var,
                                      values=models.names(), width=30,
                                      state="readonly")
        self.preset_cb.pack(side=tk.LEFT, padx=4)
        ttk.Button(top, text="载入", command=self.load_preset).pack(side=tk.LEFT)
        self.state_lbl = ttk.Label(top, text="未载入", foreground="#a00")
        self.state_lbl.pack(side=tk.LEFT, padx=14)
        # 运行/停止入口已模块化: 各分析页签各自带「开始/停止」按钮
        # (基础性分析/扩展分析/周期性分析/复杂性分析/余维分岔/同宿检测/通用计算),
        # 顶部不再放全局运行按钮; 「作图」菜单保留「全部分析(按勾选项)」。
        # 图片/模型功能已迁入菜单栏: 图片三项见「作图」菜单, 模型四项见「模型」菜单

        # ---------------- 底部: 进度条 + 日志 ----------------
        # 先 pack 底部与顶部, 最后 pack 可伸缩主体: 保证窗口变小时
        # 日志不会被挤出可视区域
        bottom = ttk.Frame(self, padding=(8, 4))
        bottom.pack(side=tk.BOTTOM, fill=tk.X)
        ctrl = ttk.Frame(bottom)
        ctrl.pack(fill=tk.X)
        self.prog = ttk.Progressbar(ctrl, mode="determinate", length=320)
        self.prog.pack(side=tk.LEFT, padx=10)
        self.prog_lbl = ttk.Label(ctrl, text="")
        self.prog_lbl.pack(side=tk.LEFT)

        # ---------------- 主体: 左设置 / 右结果 ----------------
        paned = ttk.PanedWindow(self, orient=tk.HORIZONTAL)
        paned.pack(side=tk.TOP, fill=tk.BOTH, expand=True, padx=8, pady=4)

        left = ttk.Frame(paned, width=560)
        paned.add(left, weight=0)
        nb = ttk.Notebook(left)
        nb.pack(fill=tk.BOTH, expand=True)
        self.nb = nb                    # 供菜单切换页签使用
        self._build_system_tab(nb)
        self._build_analysis_tab(nb)
        self._build_basic_tab(nb)        # 稳定性分析页 (v3.4.2 新增, 位于「基础性分析」之后)
        self._build_bifurcation_tab(nb)  # 周期性分析页 (v3.5.0 新增, 位于「稳定性分析」之后)
        self._build_ext_tab(nb)
        self._build_complexity_tab(nb)   # v3.6: 复杂性分析(置于「绘图设置」之前)
        self._build_lyapcoeff_tab(nb)    # 第一 Lyapunov 系数 (Hopf 超/亚临界判定)
        self._build_codim_tab(nb)        # 余维分岔 (Tier A, 路线图)
        self._build_homoclinic_tab(nb)   # 同宿 / 异宿轨检测 (Tier B, 路线图)
        self._build_conservative_tab(nb)  # 守恒系统 (混沌海 + KAM 岛屿 / 守恒性校验)
        self._build_style_tab(nb)
        self._build_special_tab(nb)    # 特殊设置 (v4.22.0, 置于「绘图设置」之后)
        self._build_pyconsole_tab(nb)    # 通用计算 (Python, 置于「绘图设置」之后)

        right = ttk.Frame(paned)
        paned.add(right, weight=1)
        self._build_result_panel(right)

        from tkinter.scrolledtext import ScrolledText
        self.log = ScrolledText(bottom, height=6, font=("Consolas", 10))
        self.log.pack(fill=tk.BOTH, expand=False, pady=4)
        self.log.configure(state=tk.DISABLED)

        # 初始状态同步: 无图时把"保存所有图片/另存当前图"菜单项与结果区按钮一并置灰
        self._update_save_btn_state()

    # ------------------------------------------------------------------
    def _build_system_tab(self, nb):
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="系统定义")

        ttk.Label(f, text="微分方程 (每行一个):").pack(anchor=tk.W)
        self.eq_text = tk.Text(f, height=6, font=("Consolas", 11), wrap=tk.NONE)
        self.eq_text.pack(fill=tk.X, pady=(0, 6))

        row = ttk.Frame(f)
        row.pack(fill=tk.X, pady=2)
        ttk.Label(row, text="变量:").pack(side=tk.LEFT)
        self.var_var = tk.StringVar(value="x, y, z")
        ttk.Entry(row, textvariable=self.var_var, width=22).pack(side=tk.LEFT, padx=4)
        ttk.Button(row, text="识别参数",
                   command=self.on_identify).pack(side=tk.LEFT, padx=10)
        ttk.Button(row, text="解析并校验",
                   command=self.on_parse).pack(side=tk.LEFT)

        # ---- 系统类型(整数阶 / 分数阶 / 随机系统) ----
        # 三个互斥选项用 Radiobutton 表达; 默认整数阶。
        # 选中"分数阶"才启用阶数 α 输入框; 选中"随机系统"展开随机专属设置。
        trow = ttk.Frame(f)
        trow.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(trow, text="系统类型:").pack(side=tk.LEFT)
        # 初值必须是 Radiobutton 的 value("int"), 否则三个按钮都处于
        # 未选中态(视觉上空白), 虽然走 else 分支行为碰巧正确。
        self.sys_kind = tk.StringVar(value="int")
        kinds = [("整数阶", "int"), ("分数阶", "frac"), ("随机系统", "sde")]
        for text, val in kinds:
            ttk.Radiobutton(trow, text=text, value=val,
                            variable=self.sys_kind,
                            command=self.on_sys_kind).pack(side=tk.LEFT,
                                                           padx=(6, 0))

        arow = ttk.Frame(f)
        arow.pack(fill=tk.X, pady=(2, 0))
        ttk.Label(arow, text="阶数 α:").pack(side=tk.LEFT)
        self.alpha_var = tk.StringVar(value="1")
        self.alpha_entry = ttk.Entry(arow, textvariable=self.alpha_var, width=10)
        self.alpha_entry.pack(side=tk.LEFT, padx=4)
        self.alpha_hint = ttk.Label(
            arow,
            text="(整数阶时忽略。仅分数阶生效: 0<α<1, Caputo 导数。"
                 "也可直接在方程左端写 D^0.9 x = ...)",
            foreground="#666")
        self.alpha_hint.pack(side=tk.LEFT)

        # ---- 随机系统专属设置(默认隐藏) ----
        self.sde_frame = ttk.LabelFrame(f, text="随机系统设置 (SDE)")
        self.sde_frame.pack(fill=tk.X, pady=(8, 0))
        self.sde_frame.pack_forget()          # 初始隐藏

        r1 = ttk.Frame(self.sde_frame)
        r1.pack(fill=tk.X, pady=2)
        ttk.Label(r1, text="积分方法:").pack(side=tk.LEFT)
        self.sd_method_var = tk.StringVar(value="em")
        self.sd_method_cb = ttk.Combobox(
            r1, textvariable=self.sd_method_var, width=16, state="readonly",
            values=("em", "milstein"))
        self.sd_method_cb.pack(side=tk.LEFT, padx=4)
        ttk.Label(r1, text="(em=Euler-Maruyama 强阶0.5; "
                           "milstein=对角乘法噪声 强阶1.0)").pack(side=tk.LEFT)

        r2 = ttk.Frame(self.sde_frame)
        r2.pack(fill=tk.X, pady=2)
        ttk.Label(r2, text="MC 轨道数:").pack(side=tk.LEFT)
        self.sd_nmc_var = tk.StringVar(value="20")
        ttk.Entry(r2, textvariable=self.sd_nmc_var, width=8).pack(
            side=tk.LEFT, padx=4)
        ttk.Label(r2, text="步长 dt:").pack(side=tk.LEFT, padx=(12, 0))
        self.sd_dt_var = tk.StringVar(value="0.005")
        ttk.Entry(r2, textvariable=self.sd_dt_var, width=8).pack(
            side=tk.LEFT, padx=4)
        ttk.Label(r2, text="随机种子:").pack(side=tk.LEFT, padx=(12, 0))
        self.sd_seed_var = tk.StringVar(value="20260101")
        ttk.Entry(r2, textvariable=self.sd_seed_var, width=10).pack(
            side=tk.LEFT, padx=4)

        ttk.Label(
            self.sde_frame,
            text="噪声写在方程右端:  + sigma*dW (加性) / + sigma*x*dW (乘性) / "
                 "+ s1*dW1 + s2*dW2 (多通道); 圆圈记号 o 或 ∘ 表示 "
                 "Stratonovich。参数表里的 sigma 即噪声强度。",
            foreground="#666", wraplength=540, justify=tk.LEFT
        ).pack(anchor=tk.W, pady=(4, 2))

        ttk.Label(f, text="参数取值:").pack(anchor=tk.W, pady=(8, 0))
        self.param_frame = ttk.Frame(f)
        self.param_frame.pack(fill=tk.X)

        icf = ttk.Frame(f)
        icf.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(icf, text="初值 (每行一组, 多组则画在一起):").pack(anchor=tk.W)
        self.ic_text = tk.Text(icf, height=3, font=("Consolas", 11))
        self.ic_text.pack(fill=tk.X)

        tf = ttk.Frame(f)
        tf.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(tf, text="积分时长 T:").pack(side=tk.LEFT)
        self.t_end_var = tk.StringVar(value="300")
        ttk.Entry(tf, textvariable=self.t_end_var, width=8).pack(side=tk.LEFT, padx=4)
        ttk.Label(tf, text="采样点数:").pack(side=tk.LEFT, padx=(12, 0))
        self.npts_var = tk.StringVar(value="14000")
        ttk.Entry(tf, textvariable=self.npts_var, width=8).pack(side=tk.LEFT, padx=4)

 # ---------- 图片尺寸: 长度 / 宽度 / DPI ----------
        sf = ttk.LabelFrame(f, text="图片尺寸")
        sf.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(sf, text="长度:").grid(row=0, column=0, sticky=tk.W, pady=2)
        self.fig_w_var = tk.StringVar(value="500")
        ttk.Entry(sf, textvariable=self.fig_w_var, width=7).grid(
            row=0, column=1, sticky=tk.W, padx=4)
        ttk.Label(sf, text="宽度:").grid(row=0, column=2, sticky=tk.W,
                                         padx=(10, 0))
        self.fig_h_var = tk.StringVar(value="400")
        ttk.Entry(sf, textvariable=self.fig_h_var, width=7).grid(
            row=0, column=3, sticky=tk.W, padx=4)
        ttk.Label(sf, text="DPI:").grid(row=0, column=4, sticky=tk.W,
                                        padx=(10, 0))
        self.dpi_var = tk.StringVar(value="300")
        ttk.Combobox(sf, textvariable=self.dpi_var, width=6,
                     values=["100", "200", "300", "600"]).grid(
            row=0, column=5, sticky=tk.W, padx=4)
        ttk.Label(sf, text="长度/宽度: 版面尺寸(对应 Maple size=[500,400]);\n"
                           "导出像素 = 尺寸×DPI/100, 如 500×400 @300dpi "
                           "= 1500×1200 像素",
                  foreground="#666", justify=tk.LEFT).grid(
            row=1, column=0, columnspan=6, sticky=tk.W, pady=(2, 0))


        nf = ttk.Frame(f)
        nf.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(nf, text="模型简介 (保存到模型列表时一并记录, 可选):").pack(
            anchor=tk.W)
        self.note_text = tk.Text(nf, height=2, font=("Microsoft YaHei", 10),
                                 wrap=tk.WORD)
        self.note_text.pack(fill=tk.X)

        # 底部信息行: 紧跟在「模型简介」下方、高度收窄, 不挤占上方输入区
        info_row = ttk.Frame(f)
        info_row.pack(fill=tk.X, pady=(8, 0))

        info_l = ttk.Frame(info_row)
        info_l.pack(side=tk.LEFT, fill=tk.X)
        ttk.Label(info_l, text="系统信息:", foreground="#555").pack(anchor=tk.W)
        self.sys_info = tk.Text(info_l, height=8, width=40,
                                font=("Consolas", 10),
                                relief=tk.FLAT, bg="#f6f6f6")
        self.sys_info.pack(fill=tk.X)
        self.sys_info.configure(state=tk.DISABLED)

        info_r = ttk.Frame(info_row)
        info_r.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0))
        ttk.Label(info_r, text="分析结果 (解析后自动计算):",
                  foreground="#555").pack(anchor=tk.W)
        self.eq_info = tk.Text(info_r, height=8, width=46, font=("Consolas", 10),
                               relief=tk.FLAT, bg="#f6f6f6", fg="#8a1f1f")
        self.eq_info.pack(anchor=tk.W)   # 宽度随内容自适应, 不再横向撑满
        self.eq_info.configure(state=tk.DISABLED)

       
    # ------------------------------------------------------------------
    def _build_analysis_tab(self, nb):
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="基础性分析")

        # ---------- 本页 运行/停止 按钮: 已下移到「时序图显示」右侧 ----------
        # (原为页首独占一行、右对齐; 现与「时序图显示」同处一行, 见下方主体两栏)

        # ---------- 分析项目: 左列快速项 / 右列慢速项 ----------
        # 外层 brow: 左=分析项目框(内含「时序图显示」), 右=本页 运行/停止 按钮
        brow = ttk.Frame(f)
        brow.pack(fill=tk.X)
        box = ttk.LabelFrame(brow, text="分析项目")
        box.pack(side=tk.LEFT)

        # 本页 运行/停止: 停止在左、开始在右, 位于「分析项目」框右侧
        btncol = ttk.Frame(brow)
        btncol.pack(side=tk.LEFT, anchor=tk.N, padx=(10, 0))
        self.ana_stop_btn = tk.Button(
            btncol, text="停止分析", command=self.on_stop,
            bg="#9aa0a6", fg="white",
            font=("Microsoft YaHei", 11, "bold"),
            padx=10, pady=5, relief=tk.RAISED, cursor="hand2",
            state=tk.DISABLED, disabledforeground="white")
        self.ana_stop_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.ana_run_btn = tk.Button(
            btncol, text="开始分析", command=self.on_analysis_run,
            bg=self.RUN_BG, fg="white",
            font=("Microsoft YaHei", 11, "bold"),
            padx=14, pady=5, relief=tk.RAISED, cursor="hand2",
            disabledforeground="white")
        self.ana_run_btn.pack(side=tk.LEFT)
        self.do_time = tk.BooleanVar(value=True)
        self.do_phase2d = tk.BooleanVar(value=True)
        self.do_phase3d = tk.BooleanVar(value=True)
        self.do_poincare = tk.BooleanVar(value=False)
        self.do_bifurcation = tk.BooleanVar(value=False)
        self.do_lyapunov = tk.BooleanVar(value=False)
        fast = [("时序图 x(t)/y(t)/z(t)", self.do_time),
                ("相平面图 xy/xz/yz", self.do_phase2d),
                ("三维相图", self.do_phase3d)]
        slow = [("庞加莱截面 (快速)", self.do_poincare),
                ("分岔图 (参数扫描, 较慢)", self.do_bifurcation),
                ("Lyapunov 指数谱 (参数扫描, 最慢)", self.do_lyapunov)]
        self.cb_fast = []
        for r in range(3):
            cb = ttk.Checkbutton(box, text=fast[r][0], variable=fast[r][1])
            cb.grid(row=r + 1, column=0, sticky=tk.W, padx=(0, 14))
            self.cb_fast.append(cb)
            ttk.Checkbutton(box, text=slow[r][0],
                            variable=slow[r][1]).grid(row=r + 1, column=1,
                                                      sticky=tk.W)
        # ---------- 时序图显示参数 (内嵌「分析项目」框内右侧, 对齐 dyns50) ----------
        # 只画时间区间 / 上下留白 —— 二者都是时序图专属显示参数,
        # 而时序图开关就在本框, 放一起才符合直觉。
        # 结束时间默认跟随「系统定义」页的积分时长 T; 用户一旦手动改过
        # 右端, 就不再被 T 的后续改动覆盖。
        self.plot_t0_var = tk.StringVar(value="")
        self.plot_t1_var = tk.StringVar(value=self.t_end_var.get())
        self._plot_t1_manual = False
        self._t1_syncing = False          # 程序化回填标记, 防止被当成用户编辑
        self.ts_ypad_var = tk.StringVar(value="0")
        tsb = ttk.LabelFrame(box, text="时序图显示", padding=4)
        tsb.grid(row=0, column=2, rowspan=4, sticky=tk.NW, padx=(18, 0))
        _r = ttk.Frame(tsb)
        _r.pack(fill=tk.X)
        ttk.Label(_r, text="只画时间区间:").pack(side=tk.LEFT)
        ttk.Entry(_r, textvariable=self.plot_t0_var, width=6).pack(
            side=tk.LEFT, padx=(4, 2))
        ttk.Label(_r, text="~").pack(side=tk.LEFT)
        ttk.Entry(_r, textvariable=self.plot_t1_var, width=6).pack(
            side=tk.LEFT, padx=(2, 0))
        _r2 = ttk.Frame(tsb)
        _r2.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(_r2, text="上下留白:").pack(side=tk.LEFT)
        ttk.Entry(_r2, textvariable=self.ts_ypad_var, width=6).pack(
            side=tk.LEFT, padx=(4, 0))
        ttk.Label(_r2, text="(×振幅, 0=现行; 负=裁切)",
                  foreground="#888").pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(tsb, text="右端默认跟随「系统定义」页的积分时长",
                  foreground="#888", wraplength=170,
                  justify=tk.LEFT).pack(anchor=tk.W, pady=(4, 0))

        def _t1_edited(*_a):
            if not self._t1_syncing:
                self._plot_t1_manual = True

        def _t_changed(*_a):
            if not self._plot_t1_manual:
                self._t1_syncing = True
                try:
                    self.plot_t1_var.set(self.t_end_var.get().strip())
                finally:
                    self._t1_syncing = False

        self.plot_t1_var.trace_add("write", _t1_edited)
        self.t_end_var.trace_add("write", _t_changed)

        # ---------- 自动保存图片 (移入分析项目, 默认关闭) ----------
        self.save_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(box, text="运行后自动保存图片（PNG + SVG，存到下方「输出」目录）",
                        variable=self.save_var).grid(
            row=0, column=0, columnspan=2, sticky=tk.W, pady=(0, 4))

        # ---------- 三维相图投影选择 (留空 = 全部三三组合) ----------
        spec_row = ttk.Frame(f)
        spec_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(spec_row,
                  text="三维投影 (留空=全部):").pack(side=tk.LEFT)
        self.phase3d_spec_var = tk.StringVar(value="")
        ttk.Entry(spec_row, textvariable=self.phase3d_spec_var,
                  width=26).pack(side=tk.LEFT, padx=(6, 8))
        ttk.Label(spec_row, foreground="#666",
                  text="例: x,y,z; x,y,w  (4 维可任选组合)").pack(side=tk.LEFT)

        # ---------- 相图/三维相图 坐标轴范围策略 ----------
        # 默认"各自自适应": 每个投影图按自己的数据范围定标, 曲线饱满、
        # 细节清晰。共享同一尺度会使细长投影(退化吸引子)被压成一条线。
        ax_row = ttk.Frame(f)
        ax_row.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(ax_row, text="投影图坐标轴:").pack(side=tk.LEFT)
        self.share_limits_var = tk.StringVar(value="各自自适应")
        cb = ttk.Combobox(ax_row, textvariable=self.share_limits_var, width=12,
                          state="readonly",
                          values=["各自自适应", "same", "per_var"],
                          )
        cb.pack(side=tk.LEFT, padx=(6, 8))
        # 提示独占一行(换行显示), 不与下拉框挤在同一行
        ttk.Label(f, foreground="#666",
                  text="各自自适应=每图按自身数据充满(默认); "
                       "same=所有投影同一尺度(便于对比); "
                       "per_var=按变量定标").pack(anchor=tk.W, pady=(2, 0))

        # ---------- 主体两栏: 左=庞加莱·Lyapunov·输出 / 右=分岔·LE定点 ----------
        body = ttk.Frame(f)
        body.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        leftcol = ttk.Frame(body)
        leftcol.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, anchor=tk.N)
        rightcol = ttk.Frame(body)
        rightcol.pack(side=tk.LEFT, fill=tk.Y, anchor=tk.N, padx=(12, 0))

        # ---------- 时序图显示 + 本页 运行/停止 已迁至上方 brow
        # (时序图显示内嵌「分析项目」框右侧 tsb; 运行/停止按钮在 btncol)

        # ---------- 庞加莱 (左栏, 原位) ----------
        pf = ttk.LabelFrame(leftcol, text="庞加莱截面")
        pf.pack(fill=tk.X)
        self._grid_row(pf, 0, "截面变量:", "pc_plane",
                       ["z", "y", "x", "0", "1", "2"], "z", width=8)
        self._grid_row(pf, 1, "截面值:", "pc_val", None, "0.0", width=8)
        self._grid_row(pf, 2, "穿越方向:", "pc_dir",
                       ["up", "down", "both"], "up", width=8)
        self._grid_row(pf, 3, "记录变量:", "pc_rec",
                       ["x", "y", "z", "0", "1", "2"], "x", width=8)
        self._grid_row(pf, 4, "瞬态/采样时长:", "pc_trans", None, "100", width=8,
                       second_label="", second_key="pc_win", second_default="300")
        self._grid_row(pf, 5, "步长 dt:", "pc_dt", None, "0.005", width=8)
        self._grid_row(pf, 6, "显示方式:", "pc_mode",
                       ["返回映射", "x-y散点"], "返回映射", width=10)
        # 散点样式: 点型/颜色/大小 (默认与内置值一致, 出图不变)
        from dynanasys import plotting as _pl
        self._grid_row(pf, 7, "点型:", "pc_marker",
                       list(_pl.SCATTER_MARKERS), "点", width=10)
        ttk.Label(pf, text="颜色:").grid(row=8, column=0, sticky=tk.W, pady=2)
        self.pc_color_var = tk.StringVar(value="黑")   # 留空 = 跟随配色方案
        ttk.Combobox(pf, textvariable=self.pc_color_var, width=8,
                     values=_pl.COMMON_COLORS).grid(row=8, column=1,
                                                    sticky=tk.W)
        self._grid_row(pf, 9, "大小:", "pc_size", None, "", width=8)
        # 初值点2 的散点样式 (v1.6.x 新增): 只作用于多初值时的第 2 组曲线,
        # 且仅手动填写(非空)时生效; 三项都留空 = 沿用初值点1/内置默认
        ttk.Label(pf, text="点型2:").grid(row=7, column=2, sticky=tk.W,
                                          padx=(10, 0), pady=2)
        self.pc_marker2_var = tk.StringVar(value="")   # 留空 = 同初值点1
        ttk.Combobox(pf, textvariable=self.pc_marker2_var, width=10,
                     values=list(_pl.SCATTER_MARKERS)).grid(
            row=7, column=3, sticky=tk.W)
        ttk.Label(pf, text="颜色2:").grid(row=8, column=2, sticky=tk.W,
                                          padx=(10, 0), pady=2)
        self.pc_color2_var = tk.StringVar(value="")    # 留空 = 跟随配色方案
        ttk.Combobox(pf, textvariable=self.pc_color2_var, width=10,
                     values=_pl.COMMON_COLORS).grid(row=8, column=3,
                                                    sticky=tk.W)
        ttk.Label(pf, text="大小2:").grid(row=9, column=2, sticky=tk.W,
                                          padx=(10, 0), pady=2)
        self.pc_size2_var = tk.StringVar(value="")     # 留空 = 内置默认
        ttk.Entry(pf, textvariable=self.pc_size2_var, width=8).grid(
            row=9, column=3, sticky=tk.W)
        ttk.Label(pf, text="(颜色留空=跟随配色方案, 大小留空=内置默认)",
                  foreground="#666").grid(row=10, column=0, columnspan=2,
                                          sticky=tk.W, pady=(2, 0))
        # 多初值: 默认不勾选 ⇒ 只用第一组初值(与旧版逐点一致);
        # 勾选后「建模」页初值框里每行一组, 各自算一遍庞加莱并叠加成一张图
        # (各组按配色方案循环取色 + 图例, 与分岔图同一套逻辑)。
        self.pc_multi_ic = tk.BooleanVar(value=False)
        ttk.Checkbutton(pf, text="多初值", variable=self.pc_multi_ic).grid(
            row=11, column=0, sticky=tk.W, pady=(2, 0))
        ttk.Label(pf, foreground="#666", wraplength=300,
                  text="勾选后各组初值分别绘制, 配色循环+图例").grid(
            row=11, column=1, sticky=tk.W, pady=(2, 0))

        # ---------- 分岔 (右栏) ----------
        bf = ttk.LabelFrame(rightcol, text="分岔图")
        bf.pack(fill=tk.X)
        self._grid_row(bf, 0, "扫描参数:", "bf_param", [], "", width=10)
        self._grid_row(bf, 1, "范围:", "bf_start", None, "0", width=8,
                       second_label="到", second_key="bf_end", second_default="6")
        self._grid_row(bf, 2, "步数:", "bf_steps", None, "200", width=8)
        self._grid_row(bf, 3, "采样方法:", "bf_method",
                       ["poincare", "max"], "poincare", width=10)
        self._grid_row(bf, 4, "初值模式:", "bf_mode",
                       ["fixed", "continuation"], "fixed", width=14)
        self._grid_row(bf, 5, "瞬态/采样时长:", "bf_trans", None, "100", width=8,
                       second_label="", second_key="bf_win", second_default="200")
        self._grid_row(bf, 6, "步长 dt:", "bf_dt", None, "0.01", width=8,
                       second_label="步数上限", second_key="bf_max_steps",
                       second_default="12000", second_width=10)
        # 散点样式: 点型/颜色/大小 (默认与内置值一致, 出图不变)
        self._grid_row(bf, 7, "点型:", "bf_marker",
                       list(_pl.SCATTER_MARKERS), "圆圈", width=10)
        ttk.Label(bf, text="颜色:").grid(row=8, column=0, sticky=tk.W, pady=2)
        self.bf_color_var = tk.StringVar(value="黑")   # 留空 = 跟随配色方案
        ttk.Combobox(bf, textvariable=self.bf_color_var, width=8,
                     values=_pl.COMMON_COLORS).grid(row=8, column=1,
                                                    sticky=tk.W)
        self._grid_row(bf, 9, "大小:", "bf_size", None, "", width=8)
        # 初值点2 的散点样式 (v3.6.3 新增): 只作用于多初值时的第 2 组曲线,
        # 且仅手动填写(非空)时生效; 三项都留空 = 沿用初值点1/内置默认
        ttk.Label(bf, text="点型2:").grid(row=7, column=2, sticky=tk.W,
                                          padx=(10, 0), pady=2)
        self.bf_marker2_var = tk.StringVar(value="")   # 留空 = 同初值点1
        ttk.Combobox(bf, textvariable=self.bf_marker2_var, width=10,
                     values=list(_pl.SCATTER_MARKERS)).grid(
            row=7, column=3, sticky=tk.W)
        ttk.Label(bf, text="颜色2:").grid(row=8, column=2, sticky=tk.W,
                                          padx=(10, 0), pady=2)
        self.bf_color2_var = tk.StringVar(value="")    # 留空 = 跟随配色方案
        ttk.Combobox(bf, textvariable=self.bf_color2_var, width=10,
                     values=_pl.COMMON_COLORS).grid(row=8, column=3,
                                                    sticky=tk.W)
        ttk.Label(bf, text="大小2:").grid(row=9, column=2, sticky=tk.W,
                                          padx=(10, 0), pady=2)
        self.bf_size2_var = tk.StringVar(value="")     # 留空 = 内置默认
        ttk.Entry(bf, textvariable=self.bf_size2_var, width=8).grid(
            row=9, column=3, sticky=tk.W)
        # 显示范围(与功率谱的频率/幅值范围同一套做法):
        # 只裁坐标轴, 扫描与采样照旧跑满全区间 —— 一次计算可反复出不同段位的图
        self._grid_row(bf, 10, "参数轴显示范围:", "bf_xrange", None, "", width=14)
        self._grid_row(bf, 11, "记录量显示范围:", "bf_yrange", None, "", width=14)
        # 提示标签限定换行宽度: 否则长文本以 columnspan=4 横跨网格,
        # 会把中间/右侧列撑开, 版面松散不紧凑
        ttk.Label(bf, foreground="#666", wraplength=400,
                  text="多初值:「初值」框写多行时各扫一遍叠加成一张图; "
                       "点型2/颜色2/大小2 只作用于第 2 行初值"
                       "(留空=沿用第 1 组样式)").grid(
            row=12, column=0, columnspan=4, sticky=tk.W)
        ttk.Label(bf, foreground="#666", wraplength=400,
                  text="显示范围形如 起,止(如 2,3); 留空=自适应。它只裁坐标轴, "
                       "扫描与采样仍跑满全区间, 不影响任何数据点").grid(
            row=13, column=0, columnspan=4, sticky=tk.W)

        # ---------- Lyapunov (左栏, 庞加莱下方) ----------
        lf = ttk.LabelFrame(leftcol, text="Lyapunov 指数谱")
        lf.pack(fill=tk.X, pady=(8, 0))
        self._grid_row(lf, 0, "扫描参数:", "le_param", [], "", width=10)
        self._grid_row(lf, 1, "范围:", "le_start", None, "0.5", width=8,
                       second_label="到", second_key="le_end", second_default="4")
        self._grid_row(lf, 2, "步数:", "le_steps", None, "60", width=8)
        self._grid_row(lf, 3, "瞬态:", "le_trans", None, "50", width=8,
                       second_label="采样时长", second_key="le_win",
                       second_default="300")
        self._grid_row(lf, 4, "步长 dt:", "le_dt", None, "0.005", width=8)
        # v2.39.0 分数阶 LE 口径开关: 勾选后变分方程在瞬态末端以 Φ=I 重起步
        # (负部保留收缩率信息、不随瞬态漂移); 默认不勾选 = 现口径, 结果不变。
        self.le_phi_delayed = tk.BooleanVar(value=False)
        ttk.Checkbutton(lf, text="瞬态不推变分",
                        variable=self.le_phi_delayed).grid(
            row=4, column=2, columnspan=2, sticky=tk.W, padx=(10, 0))
        ttk.Label(lf, text="提示: 步数×采样时长/dt 决定耗时; 先用小步数试跑。"
                           "「瞬态不推变分」仅对分数阶 LE 谱生效。",
                  foreground="#666").grid(row=5, column=0, columnspan=5,
                                          sticky=tk.W, pady=(2, 0))

        # ---------- 输出 (移入右栏, 接在「分岔图」下方, 即原 Lyapunov 块位置) ----------
        of = ttk.LabelFrame(rightcol, text="输出")
        of.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(of, text="目录:").grid(row=0, column=0, sticky=tk.W)
        self.outdir_var = tk.StringVar(value=DEFAULT_OUTDIR)
        ttk.Entry(of, textvariable=self.outdir_var, width=30).grid(
            row=0, column=1, columnspan=3, sticky=tk.W)
        ttk.Button(of, text="选择…", command=self.on_pick_outdir).grid(
            row=0, column=4, sticky=tk.W)
        ttk.Label(of, text="(导出图片的 长度/宽度/DPI 在「系统定义」页底部设置)",
                  foreground="#666").grid(row=1, column=0, columnspan=5,
                                          sticky=tk.W, pady=4)

    def _grid_row(self, parent, row, label, key, values, default, width=10,
                  second_label=None, second_key=None, second_default=None,
                  second_width=None):
        """一行: 标签 + (下拉或输入框) [+ 第二个标签与输入框]

        second_width 不填则与 width 相同。
        """
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky=tk.W, pady=2)
        if values is None:
            var = tk.StringVar(value=default)
            ttk.Entry(parent, textvariable=var, width=width).grid(
                row=row, column=1, sticky=tk.W)
        else:
            var = tk.StringVar(value=default)
            cb = ttk.Combobox(parent, textvariable=var, values=values,
                              width=width, state="readonly")
            cb.grid(row=row, column=1, sticky=tk.W)
            setattr(self, key + "_cb", cb)
        setattr(self, key + "_var", var)
        if second_key:
            if second_label:
                ttk.Label(parent, text=second_label).grid(
                    row=row, column=2, sticky=tk.W, padx=(10, 0))
            sw = width if second_width is None else second_width
            sv = tk.StringVar(value=second_default)
            ttk.Entry(parent, textvariable=sv, width=sw).grid(
                row=row, column=3, sticky=tk.W)
            setattr(self, second_key + "_var", sv)

    # ------------------------------------------------------------------
    def _build_ext_tab(self, nb):
        """扩展分析页: 功率谱 / 吸引子盆 / 双参数扫描 / 分形维

        布局(左右两列, 避免功率谱组过高把下方内容挤出可视区):
          左列 = 功率谱(含逐变量样式/范围) + 双参数扫描
          右列 = 分形维 + 吸引子盆
        """
        from dynanasys import plotting as _pl
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="扩展分析")
        hrow = ttk.Frame(f)
        hrow.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(hrow,
                  text="扩展诊断: 功率谱 / 吸引子盆 / 双参数扫描 / 分形维。"
                       "勾选后点右上角「开始扫描」只算本页项目, "
                       "也可在作图菜单单独运行某一项。",
                  foreground="#555").pack(side=tk.LEFT, anchor=tk.W)
        self.ext_run_btn = tk.Button(
            hrow, text="开始扫描", command=self.on_ext_run,
            bg=self.RUN_BG, fg="white",
            font=("Microsoft YaHei", 11, "bold"),
            padx=14, pady=5, relief=tk.RAISED, cursor="hand2",
            disabledforeground="white")
        self.ext_run_btn.pack(side=tk.RIGHT)
        self.ext_stop_btn = tk.Button(
            hrow, text="停止扫描", command=self.on_stop,
            bg="#9aa0a6", fg="white",
            font=("Microsoft YaHei", 11, "bold"),
            padx=10, pady=5, relief=tk.RAISED, cursor="hand2",
            state=tk.DISABLED, disabledforeground="white")
        self.ext_stop_btn.pack(side=tk.RIGHT, padx=(0, 8))

        # ---- 左右两列 ----
        col_l = ttk.Frame(f)
        col_l.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 6))
        col_r = ttk.Frame(f)
        col_r.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # ---------- 功率谱 (左列) ----------
        pw = ttk.LabelFrame(col_l, text="功率谱 / FFT 幅值谱")
        pw.pack(fill=tk.X, pady=(0, 6))
        self.do_power = tk.BooleanVar(value=False)
        ttk.Checkbutton(pw, text="功率谱 (FFT)", variable=self.do_power).grid(
            row=0, column=0, sticky=tk.W)
        self._grid_row(pw, 1, "变量(留空=自动; 可填 x,y,z 同图叠加):",
                       "pw_var", None, "", width=22)
        # 谱线样式: 每个变量一套「颜色 / 线型 / 粗细」(留空 = 跟随配色方案与线型方案)
        # 布局: 行 = 颜色 / 线型 / 粗细, 列 = 第 1..3 个变量(列标题随系统变量名更新)
        sty = ttk.LabelFrame(pw, text="谱线样式 (逐变量, 留空=按配色方案)")
        sty.grid(row=2, column=0, columnspan=4, sticky=tk.W, pady=(2, 0))
        self.pw_style_cols = []          # [(StringVar, 第几个变量, 哪个项), ...]
        for j in range(3):
            ttk.Label(sty, text="x" if j == 0 else ("y" if j == 1 else "z"),
                      foreground="#555").grid(row=0, column=1 + j * 3,
                                               padx=(2, 2))
        for i, (lab, key) in enumerate((("颜色:", "color"),
                                        ("线型:", "ls"),
                                        ("粗细:", "lw"))):
            ttk.Label(sty, text=lab).grid(row=i + 1, column=0, sticky=tk.W)
            for j in range(3):
                v = tk.StringVar(value="")
                if key == "lw":
                    w = ttk.Entry(sty, textvariable=v, width=5)
                else:
                    vals = (_pl.COMMON_COLORS if key == "color"
                            else [""] + list(_pl.SINGLE_LINESTYLES))
                    w = ttk.Combobox(sty, textvariable=v, width=8, values=vals)
                w.grid(row=i + 1, column=1 + j * 3, padx=(2, 4))
                self.pw_style_cols.append((v, j, key))
        ttk.Label(sty, foreground="#666",
                  text="按『变量』框的填写顺序对应; 留空的那几项走配色方案/线型方案").grid(
            row=4, column=0, columnspan=10, sticky=tk.W)
        # 坐标范围: 频率 / 幅值 (留空 = 自适应, 与旧版一致)
        self._grid_row(pw, 3, "频率范围 fmin,fmax:", "pw_xrange",
                       None, "", width=14)
        self._grid_row(pw, 4, "幅值范围 amin,amax:", "pw_yrange",
                       None, "", width=14)
        ttk.Label(pw, foreground="#666",
                  text="自动去均值 + Hann 窗, 主频单位 Hz; 多变量同图叠加时"
                       "按配色方案循环取色并加图例").grid(
            row=5, column=0, columnspan=4, sticky=tk.W)

        bx = ttk.LabelFrame(col_r, text="分形维 (盒计数法)")
        bx.pack(fill=tk.X, pady=(0, 6))
        self.do_boxdim = tk.BooleanVar(value=False)
        ttk.Checkbutton(bx, text="分形维 (盒计数)", variable=self.do_boxdim).grid(
            row=0, column=0, sticky=tk.W)
        self._grid_row(bx, 1, "变量(留空=全部):", "boxdim_vars", None, "", width=10)
        self._grid_row(bx, 2, "尺度档数:", "boxdim_nsizes", None, "14", width=6)
        self._grid_row(bx, 3, "饱和剔除阈值:", "boxdim_sat", None, "0.35", width=6)
        ttk.Label(bx, foreground="#666",
                  text="D=log N(ε)/log(1/ε); 自动剔除饱和尺度").grid(
            row=4, column=0, columnspan=4, sticky=tk.W)

        # ---------- 吸引子盆 (右列) ----------
        bn = ttk.LabelFrame(col_r, text="吸引子盆 (basin of attraction)")
        bn.pack(fill=tk.X, pady=(0, 6))
        self.do_basin = tk.BooleanVar(value=False)
        ttk.Checkbutton(bn, text="吸引子盆", variable=self.do_basin).grid(
            row=0, column=0, sticky=tk.W)
        self._grid_row(bn, 1, "平面变量(逗号):", "basin_plane", None, "x,y", width=8)
        self._grid_row(bn, 2, "网格 Nx,Ny:", "basin_nx", None, "150", width=6,
                       second_label=",", second_key="basin_ny",
                       second_default="150")
        self._grid_row(bn, 3, "范围 xmin,xmax,ymin,ymax:", "basin_range",
                       None, "-3,3,-3,3", width=18)
        self._grid_row(bn, 4, "瞬态/采样时长:", "basin_ttrans", None, "20", width=8,
                       second_label="", second_key="basin_tend",
                       second_default="60")
        self._grid_row(bn, 5, "步长 dt:", "basin_dt", None, "0.005", width=8)
        ttk.Label(bn, foreground="#666",
                  text="终态归属最近平衡点; 分类开启时未收敛者按末态窗口细分为极限环/混沌").grid(
            row=6, column=0, columnspan=4, sticky=tk.W)
        self.basin_classify_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(bn, text="非平衡点分类(极限环/混沌)",
                        variable=self.basin_classify_var).grid(
            row=7, column=0, columnspan=4, sticky=tk.W, pady=(2, 0))
        self._grid_row(bn, 8, "末态窗口步数,步距:", "basin_win", None, "1000", width=6,
                       second_label=",", second_key="basin_wstride",
                       second_default="4")
        self.basin_legend_actual_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(bn, text="图例只列实际出现的平衡点",
                        variable=self.basin_legend_actual_var).grid(
            row=9, column=0, columnspan=4, sticky=tk.W, pady=(2, 0))
        self._grid_row(bn, 10, "图例字母(逗号分隔):", "basin_labels", None, "", width=22)

        # ---- 平衡点/类别样式(颜色/符号/大小); 留空 = 系统默认 ----
        # 槽位(方案A 固定): 0-5=平衡点 E0-E5, 6=极限环, 7=混沌, 8=outside;
        # 留空时极限环/混沌回退 palette 槽位色(#ff00ff/#8c8c8c)。
        # 双列布局: E0-E4 左列, E5/极限环/混沌/outside 右列(防面板超高)。
        bf = ttk.LabelFrame(bn, text="平衡点/类别样式（留空=系统默认）")
        bf.grid(row=11, column=0, columnspan=4, sticky="we", pady=(4, 0))
        for _c, _t in ((0, "类别"), (1, "颜色"), (2, "符号"), (3, "大小"),
                       (4, "类别"), (5, "颜色"), (6, "符号"), (7, "大小")):
            ttk.Label(bf, text=_t).grid(row=0, column=_c, sticky=tk.W,
                                        padx=(14, 2) if _c == 4 else 2)
        from dynanasys import plotting as _pl_bf
        _slot_names = ([f"E{k}" for k in range(6)]
                       + ["limit cycle", "chaos", "outside"])
        self.basin_eq_style_vars = []
        for _k, _nm in enumerate(_slot_names):
            _row = 1 + (_k if _k < 5 else _k - 5)
            _c0 = 0 if _k < 5 else 4
            ttk.Label(bf, text=_nm).grid(row=_row, column=_c0, sticky=tk.W, padx=2)
            _cv = tk.StringVar(value="")
            ttk.Combobox(bf, textvariable=_cv, width=7,
                         values=_pl_bf.COMMON_COLORS).grid(row=_row, column=_c0 + 1, sticky=tk.W, pady=1)
            _mv = tk.StringVar(value="")
            ttk.Combobox(bf, textvariable=_mv, width=7,
                         values=list(_pl_bf.SCATTER_MARKERS)).grid(row=_row, column=_c0 + 2, sticky=tk.W, pady=1)
            _sv = tk.StringVar(value="")
            ttk.Entry(bf, textvariable=_sv, width=4).grid(row=_row, column=_c0 + 3, sticky=tk.W, pady=1)
            self.basin_eq_style_vars.append((_cv, _mv, _sv))

        # 标签外(outside): 始终放最后一行
        ttk.Label(bf, text="outside").grid(row=1 + 8, column=0, sticky=tk.W, padx=2)
        _cv = tk.StringVar(value="")
        ttk.Combobox(bf, textvariable=_cv, width=9,
                     values=_pl_bf.COMMON_COLORS).grid(row=1 + 8, column=1, sticky=tk.W, pady=1)
        _mv = tk.StringVar(value="")
        ttk.Combobox(bf, textvariable=_mv, width=9,
                     values=list(_pl_bf.SCATTER_MARKERS)).grid(row=1 + 8, column=2, sticky=tk.W, pady=1)
        _sv = tk.StringVar(value="")
        ttk.Entry(bf, textvariable=_sv, width=5).grid(row=1 + 8, column=3, sticky=tk.W, pady=1)
        self.basin_eq_style_vars.append((_cv, _mv, _sv))

        # ---------- 双参数扫描 (左列, 功率谱下方) ----------
        sc = ttk.LabelFrame(col_l, text="双参数扫描 (参数平面)")
        sc.pack(fill=tk.X, pady=(0, 6))
        self.do_scan2d = tk.BooleanVar(value=False)
        ttk.Checkbutton(sc, text="双参数扫描", variable=self.do_scan2d).grid(
            row=0, column=0, sticky=tk.W)
        self._grid_row(sc, 1, "参数1:", "scan_p1", None, "", width=8,
                       second_label="参数2:", second_key="scan_p2")
        self._grid_row(sc, 2, "范围1 起,止:", "scan_v1", None, "0,6", width=12,
                       second_label="范围2 起,止:", second_key="scan_v2",
                       second_default="0,6")
        self._grid_row(sc, 3, "指标:", "scan_metric",
                       ["le1", "record"], "le1", width=8)
        self._grid_row(sc, 4, "网格 N1,N2:", "scan_n1", None, "40", width=6,
                       second_label=",", second_key="scan_n2",
                       second_default="40")
        self._grid_row(sc, 5, "瞬态/采样时长:", "scan_ttrans", None, "40", width=8,
                       second_label="", second_key="scan_twin",
                       second_default="80")
        self._grid_row(sc, 6, "步长 dt:", "scan_dt", None, "0.01", width=8)
        self._grid_row(sc, 7, "记录变量:", "scan_record", None, "", width=8)
        self._grid_row(sc, 8, "截面变量/值:", "scan_plane", None, "z", width=6,
                       second_label="", second_key="scan_plane_val",
                       second_default="0")
        self._grid_row(sc, 9, "穿越方向:", "scan_dir",
                       ["up", "down", "both"], "up", width=8)
        # v1.5.2: 参数平面负/正两块**色区**的颜色 (不是坐标轴 —— 参数平面
        # 画面主体就是指标热图, 用户要定制的是"混沌区显什么色、周期区显
        # 什么色")。下拉列表复用 plotting.COMMON_COLORS, 与庞加莱/分岔/
        # 功率谱的颜色框同一份数据, 改一处全局同步。
        # 两端都留空 = 用内置色标(RdBu_r 蓝-白-红), 出图与旧版一致。
        from dynanasys import plotting as _pl
        ttk.Label(sc, text="负值区颜色:").grid(row=10, column=0,
                                                sticky=tk.W, pady=2)
        self.pl_neg_color_var = tk.StringVar(value="")
        self.pl_neg_color_cb = ttk.Combobox(
            sc, textvariable=self.pl_neg_color_var, width=8,
            values=_pl.COMMON_COLORS, name="pl_neg_color_cb")
        self.pl_neg_color_cb.grid(row=10, column=1, sticky=tk.W)
        ttk.Label(sc, text="正值区颜色:").grid(row=10, column=2,
                                                sticky=tk.W, pady=2)
        self.pl_pos_color_var = tk.StringVar(value="")
        self.pl_pos_color_cb = ttk.Combobox(
            sc, textvariable=self.pl_pos_color_var, width=8,
            values=_pl.COMMON_COLORS, name="pl_pos_color_cb")
        self.pl_pos_color_cb.grid(row=10, column=3, sticky=tk.W)
        # 指标说明分两行显示
        ttk.Label(sc, foreground="#666",
                  text="le1=最大 Lyapunov 指数平面(红>0 即混沌; "
                       "贴 0 线即周期运动/极限环, 非收敛);").grid(
            row=11, column=0, columnspan=4, sticky=tk.W)
        ttk.Label(sc, foreground="#666",
                  text="record=某变量截面/极值均值(分岔带); "
                       "色区颜色留空=内置色标").grid(
            row=12, column=0, columnspan=4, sticky=tk.W)

    # ==================================================================
    # v1.2: 「绘图设置」页签
    # ==================================================================
    # ==================================================================
    # v3.6: 「复杂性分析」页签
    # ==================================================================
    def _build_complexity_tab(self, nb):
        """复杂性分析页: 信息论复杂度族 + 拓扑熵专线

        数据源: 变量 x(t) 轨迹(去瞬态) 或 庞加莱返回映射; 后者额外给出
        拓扑熵 h_top = ln ρ(T)(符号动力学 → 转移矩阵 → 邻接谱半径)。
        可选参数扫描: 沿某参数扫指标, 画 指标-参数 曲线。
        结果: 指标表(页内) + 共享结果区的 C-H 平面 / 指标-参数曲线。
        """
        from dynanasys import plotting as _pl
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="复杂性分析")
        ttk.Label(f,
                  text="信息论复杂度: Shannon / 排列熵 PE / 样本熵 SampEn / "
                        "近似熵 ApEn / 统计复杂度 C_JS / LZ 复杂度; "
                        "庞加莱源额外给出拓扑熵 h_top。",
                  foreground="#555").pack(anchor=tk.W)
        ttk.Label(f,
                  text="可随『运行分析』一起算, 也可在本页单独运行。",
                  foreground="#555").pack(anchor=tk.W, pady=(0, 6))

        # ---------- 两栏布局 ----------
        # 左栏: 数据源 / 积分采样设置 / 指标勾选
        # 右栏: 嵌入参数 / 参数扫描 / 混沌量化补强(B8)
        # (原先所有窗体竖排在左栏, 控件一多页面就拉得很长, 而右侧一直空着)
        body = ttk.Frame(f)
        body.pack(fill=tk.X)
        body.columnconfigure(0, weight=2)
        body.columnconfigure(1, weight=3)
        leftcol = ttk.Frame(body)
        leftcol.grid(row=0, column=0, sticky="nsew")
        rightcol = ttk.Frame(body)
        rightcol.grid(row=0, column=1, sticky="nsew")

        # ---------- 数据源 ----------
        src = ttk.LabelFrame(leftcol, text="数据源")
        src.pack(fill=tk.X, pady=(0, 6))
        self._grid_row(src, 0, "数据源:", "cx_source",
                       ["变量 x(t)", "庞加莱返回映射"], "变量 x(t)", width=16)
        self._grid_row(src, 1, "变量(数据源=变量):", "cx_var",
                       None, "", width=10)
        ttk.Label(src, foreground="#666",
                  text="变量名或下标(0..n-1); 留空=首个变量").grid(
            row=1, column=2, columnspan=2, sticky=tk.W)
        # 庞加莱设置
        pset = ttk.LabelFrame(src, text="庞加莱设置 (数据源=庞加莱时生效)")
        pset.grid(row=2, column=0, columnspan=4, sticky=tk.W, pady=(2, 0))
        self._grid_row(pset, 0, "截面变量:", "cx_pc_var", None, "z", width=6,
                       second_label="截面值:", second_key="cx_pc_val",
                       second_default="0")
        self._grid_row(pset, 1, "穿越方向:", "cx_pc_dir",
                       ["up", "down", "both"], "up", width=8,
                       second_label="分区数 n_part:",
                       second_key="cx_npart", second_default="2")
        self._grid_row(pset, 2, "符号轴 axis:", "cx_sym_axis", None, "0", width=6)

        # ---------- 积分设置 ----------
        integ = ttk.LabelFrame(leftcol, text="积分 / 采样设置")
        integ.pack(fill=tk.X, pady=(0, 6))
        self._grid_row(integ, 0, "瞬态时长:", "cx_ttrans", None, "50",
                       width=8, second_label="采样时长:",
                       second_key="cx_twin", second_default="300")
        self._grid_row(integ, 1, "步长 dt:", "cx_dt", None, "0.005", width=8)

        # ---------- 嵌入参数 ----------
        emb = ttk.LabelFrame(rightcol, text="嵌入参数 (仅信息论族)")
        emb.pack(fill=tk.X, pady=(0, 6))
        self.cx_auto = tk.BooleanVar(value=False)
        ttk.Checkbutton(emb, text="自动选取 m/τ (互信息+假近邻)",
                        variable=self.cx_auto).grid(
            row=0, column=0, sticky=tk.W)
        self._grid_row(emb, 1, "嵌入维 m:", "cx_m", None, "3", width=6,
                       second_label="时延 τ:", second_key="cx_tau",
                       second_default="1")
        self._grid_row(emb, 2, "SampEn/ApEn 容差 r (空=0.2σ):",
                       "cx_r", None, "", width=10)

        # ---------- 指标 ----------
        met = ttk.LabelFrame(leftcol, text="指标 (勾选要计算的项)")
        met.pack(fill=tk.X, pady=(0, 6))
        self.cx_shannon = tk.BooleanVar(value=True)
        self.cx_pe = tk.BooleanVar(value=True)
        self.cx_sampen = tk.BooleanVar(value=False)
        self.cx_apen = tk.BooleanVar(value=False)
        self.cx_cjs = tk.BooleanVar(value=True)
        self.cx_lz = tk.BooleanVar(value=True)
        self.cx_htop = tk.BooleanVar(value=False)
        for j, (lab, var) in enumerate(
                (("Shannon 熵", self.cx_shannon),
                 ("排列熵 PE", self.cx_pe),
                 ("样本熵 SampEn", self.cx_sampen),
                 ("近似熵 ApEn", self.cx_apen),
                 ("统计复杂度 C_JS", self.cx_cjs),
                 ("LZ 复杂度", self.cx_lz),
                 ("拓扑熵 h_top (庞加莱)", self.cx_htop))):
            ttk.Checkbutton(met, text=lab, variable=var).grid(
                row=j // 4, column=j % 4, sticky=tk.W, padx=(0, 12))

        # ---------- 参数扫描 ----------
        scf = ttk.LabelFrame(rightcol, text="参数扫描 (可选, 画 指标-参数 曲线)")
        scf.pack(fill=tk.X, pady=(0, 6))
        self.cx_scan = tk.BooleanVar(value=False)
        ttk.Checkbutton(scf, text="启用参数扫描",
                        variable=self.cx_scan).grid(
            row=0, column=0, sticky=tk.W)
        self._grid_row(scf, 1, "扫描参数:", "cx_scan_param", None, "", width=8)
        ttk.Label(scf, text="指标:").grid(row=1, column=2, sticky=tk.W,
                                          padx=(10, 0))
        self.cx_scan_metric_var = tk.StringVar(value="pe")
        self.cx_scan_metric_cb = ttk.Combobox(
            scf, textvariable=self.cx_scan_metric_var,
            values=["pe", "shannon", "sampen", "apen", "cjs", "lz"],
            width=8, state="readonly")
        self.cx_scan_metric_cb.grid(row=1, column=3, sticky=tk.W)
        self._grid_row(scf, 2, "范围 起,止:", "cx_scan_range", None, "0,6",
                       width=12, second_label="网格数:",
                       second_key="cx_scan_n", second_default="40")

        # ---------- 混沌量化补强 (B8) ----------
        b8 = ttk.LabelFrame(rightcol,
                            text="混沌量化补强 (B8): 关联维 D₂ / 0-1 混沌检验 / 替代数据")
        b8.pack(fill=tk.X, pady=(0, 6))
        self._grid_row(b8, 0, "关联维 m_max:", "cx_d2_mmax", None, "12", width=6,
                       second_label="替代数据 n_sur:",
                       second_key="cx_sur_n", second_default="19")
        b8bar = ttk.Frame(b8)
        b8bar.grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=(2, 0))
        ttk.Button(b8bar, text="关联维 D₂ (B8)", width=14,
                   command=lambda: self.on_cx_extra_run("d2")).pack(
            side=tk.LEFT, padx=(0, 6))
        ttk.Button(b8bar, text="0-1 混沌检验 (B8)", width=14,
                   command=lambda: self.on_cx_extra_run("test01")).pack(
            side=tk.LEFT, padx=(0, 6))
        ttk.Button(b8bar, text="替代数据检验 (B8)", width=14,
                   command=lambda: self.on_cx_extra_run("surrogate")).pack(
            side=tk.LEFT)

        # ---------- 按钮 ----------
        bar = ttk.Frame(f)
        bar.pack(fill=tk.X, pady=(4, 2))
        self.cx_run_btn = ttk.Button(bar, text="运行复杂性分析", width=16,
                                     command=self.on_complexity_run)
        self.cx_run_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.cx_stop_btn = ttk.Button(bar, text="中止", width=8,
                                      command=self.on_stop,
                                      state=tk.DISABLED)
        self.cx_stop_btn.pack(side=tk.LEFT)

        # ---------- 结果文本 ----------
        from tkinter.scrolledtext import ScrolledText
        self.cx_result = ScrolledText(f, height=14, font=("Consolas", 10))
        self.cx_result.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.cx_result.configure(state=tk.DISABLED)

    # ------------------------------------------------------------------
    def _collect_complexity_config(self):
        """收集复杂性分析页的设置 -> dict; 非法输入返回 None(已弹窗)"""
        def num(key, default):
            try:
                return float(getattr(self, key + "_var").get())
            except Exception:
                return default

        try:
            t_trans = num("cx_ttrans", 50.0)
            t_win = num("cx_twin", 300.0)
            dt = num("cx_dt", 0.005)
            if t_trans < 0 or t_win <= 0 or dt <= 0:
                raise ValueError("瞬态/采样时长与步长必须为正数")
            m = int(round(num("cx_m", 3)))
            tau = int(round(num("cx_tau", 1)))
            if m < 2:
                m = 2
            if tau < 1:
                tau = 1
            npart = int(round(num("cx_npart", 2)))
            if npart < 2:
                npart = 2
            r = num("cx_r", 0.0)
            r = r if r > 0 else None
        except ValueError as exc:
            messagebox.showerror("设置错误", str(exc))
            return None

        source = self.cx_source_var.get()
        var = self.cx_var_var.get().strip()
        if source.startswith("变量") and not var:
            var = self.var_list[0] if self.var_list else "0"
        cfg = {
            "source": "var" if source.startswith("变量") else "poincare",
            "var": var,
            "pc_var": self.cx_pc_var_var.get().strip() or None,
            "pc_val": num("cx_pc_val", 0.0),
            "pc_dir": self.cx_pc_dir_var.get(),
            "sym_axis": int(round(num("cx_sym_axis", 0))),
            "npart": npart,
            "t_trans": t_trans, "t_win": t_win, "dt": dt,
            "m": m, "tau": tau, "auto": self.cx_auto.get(), "r": r,
            "shannon": self.cx_shannon.get(), "pe": self.cx_pe.get(),
            "sampen": self.cx_sampen.get(), "apen": self.cx_apen.get(),
            "cjs": self.cx_cjs.get(), "lz": self.cx_lz.get(),
            "htop": self.cx_htop.get(),
            "scan": self.cx_scan.get(),
        }
        if cfg["scan"]:
            pname = self.cx_scan_param_var.get().strip()
            if not pname:
                messagebox.showerror("设置错误", "请填写扫描参数名")
                return None
            if self.system is None or pname not in self.system.param_names:
                avail = list(self.system.param_names) if self.system else []
                messagebox.showerror(
                    "设置错误",
                    f"扫描参数 {pname!r} 不在系统参数 {avail} 中")
                return None
            try:
                lo, hi = (float(x) for x in
                          self.cx_scan_range_var.get().split(","))
                n = int(round(float(self.cx_scan_n_var.get())))
            except Exception:
                messagebox.showerror("设置错误", "扫描范围/网格数格式错误")
                return None
            if lo >= hi or n < 2:
                messagebox.showerror("设置错误",
                                     "扫描范围需 起<止, 网格数≥2")
                return None
            cfg["scan_param"] = pname
            cfg["scan_range"] = (lo, hi)
            cfg["scan_n"] = n
            cfg["scan_metric"] = self.cx_scan_metric_var.get()
        # 拓扑熵需要庞加莱源
        if cfg["htop"] and cfg["source"] != "poincare":
            messagebox.showwarning("提示",
                "拓扑熵 h_top 需要『庞加莱返回映射』数据源, 已忽略该项")
            cfg["htop"] = False
        return cfg

    # ------------------------------------------------------------------
    def on_complexity_run(self):
        """复杂性分析: 解析系统后启后台线程(复用 self.worker/self.token)"""
        if not self._require_idle():
            return
        system = self.on_parse()
        if system is None:
            return
        cfg = self._collect_complexity_config()
        if cfg is None:
            return
        self.token = CancelToken()
        self.token.set_progress_cb(
            lambda frac, msg: self.msgq.put(("progress", frac, msg)))
        self._set_running(True)
        self.cx_run_btn.configure(state=tk.DISABLED)
        self.cx_stop_btn.configure(state=tk.NORMAL)
        self.prog["value"] = 0
        self.prog_lbl.configure(text="复杂性分析计算中 …")
        self._log("=" * 60)
        self._log("[复杂性分析] 开始计算 …")
        self.worker = threading.Thread(
            target=self._run_complexity, args=(system, cfg), daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------
    def _run_complexity(self, system, cfg):
        """后台线程: 单点指标 或 参数扫描, 结果经 msgq 回传 UI"""
        import math
        dim = system.dim
        ic_list = self._get_ic_list()
        ic = ic_list[0]
        t_trans = cfg["t_trans"]
        t_win = cfg["t_win"]
        dt = cfg["dt"]
        t_end = t_trans + t_win
        src = cfg["source"]
        vname = cfg["var"]
        if vname in system.variables:
            vidx = system.variables.index(vname)
        elif vname.isdigit() and 0 <= int(vname) < dim:
            vidx = int(vname)
        else:
            vidx = 0

        def series_factory(override=None):
            if override is None:
                sys2 = system
            else:
                # system.exprs 中是 sympy 表达式对象, 不能用 ODESystem(...) 重建
                # 系统(会触发 str(e).strip() -> AttributeError)。直接就地覆写参数
                # 即可, 积分器每次都重读 system.params。
                system.params[cfg["scan_param"]] = float(override)
                sys2 = system
            if src == "var":
                t, traj = engine.simulate(sys2, ic, t_end, dt=dt)
                mask = t >= t_trans
                return np.asarray(traj[vidx][mask], float)
            vals, _info = engine.poincare_section(
                sys2, ic, t_trans, t_win, dt,
                plane_var=cfg["pc_var"], plane_val=cfg["pc_val"],
                direction=cfg["pc_dir"], record_var=None)
            return np.asarray(vals, float)

        try:
            metrics = [k for k, on in
                       (("shannon", cfg["shannon"]), ("pe", cfg["pe"]),
                        ("sampen", cfg["sampen"]), ("apen", cfg["apen"]),
                        ("cjs", cfg["cjs"]), ("lz", cfg["lz"])) if on]
            if not metrics:
                metrics = ["pe"]
            m = None if cfg["auto"] else cfg["m"]
            tau = 1 if cfg["auto"] else cfg["tau"]
            r = cfg["r"]

            # ---- 参数扫描分支 ----
            if cfg["scan"]:
                lo, hi = cfg["scan_range"]
                n = cfg["scan_n"]
                pvals = np.linspace(lo, hi, n)
                pv, vals, ns = _cx.scan_complexity(
                    series_factory, pvals, metric=cfg["scan_metric"],
                    m=cfg["m"], tau=cfg["tau"], r=r)
                fig = _cx.plot_metric_scan(
                    pv, vals, cfg["scan_metric"], pname=cfg["scan_param"])
                finite = vals[np.isfinite(vals)]
                lines = [f"参数扫描: {cfg['scan_param']} ∈ [{lo:g}, {hi:g}], "
                         f"网格 N={n}",
                         f"指标: {cfg['scan_metric']}   m={cfg['m']} τ="
                         f"{cfg['tau']}"]
                if finite.size:
                    lines.append(
                        f"范围: [{finite.min():.4g}, {finite.max():.4g}]  "
                        f"均值 {finite.mean():.4g}")
                    d = np.diff(finite)
                    lines.append(f"相邻变化 max|Δ| = {np.nanmax(np.abs(d)):.4g}")
                lines.append("-" * 52)
                lines.append("（在右侧结果区查看 指标-参数 曲线）")
                self.msgq.put(("complexscan", [("指标-参数曲线", fig)],
                               "\n".join(lines)))
                return

            # ---- 单点分析分支 ----
            x = series_factory()
            if x.size < 10:
                self.msgq.put(("complexity", [],
                               "[错误] 序列过短(去瞬态后点数 < 10), "
                               "请增大采样时长或减小瞬态"))
                return
            self.msgq.put(("progress", 0.3, "计算信息论指标 …"))
            res = _cx.complexity_profile(
                x, m, tau, r, metrics=metrics, auto=cfg["auto"])
            # 拓扑熵专线
            if cfg["htop"] and src == "poincare":
                self.msgq.put(("progress", 0.7, "计算拓扑熵 …"))
                _vals, info = engine.poincare_section(
                    system, ic, t_trans, t_win, dt,
                    plane_var=cfg["pc_var"], plane_val=cfg["pc_val"],
                    direction=cfg["pc_dir"], record_var=None)
                pts = np.asarray(info.get("pts"), float)
                if pts.size and pts.ndim == 2:
                    sym = _cx.symbolize_poincare(
                        pts, axis=cfg["sym_axis"], n_part=cfg["npart"])
                    T = _cx.transition_matrix(sym, cfg["npart"])
                    htop = _cx.topological_entropy(T)
                    res["h_top"] = float(htop)
                    res["n_part"] = int(cfg["npart"])
                    res["n_sym"] = int(len(np.unique(sym)))
            report = _cx.format_complexity_report(
                res, cfg={
                    "source": (("变量 " + cfg["var"]) if src == "var"
                               else "庞加莱返回映射"),
                    "auto": cfg["auto"]})
            figs = []
            if "pe" in res and "cjs_C" in res:
                pe = res["pe"]
                pe_v = 0.0 if (isinstance(pe, float) and math.isnan(pe)) else pe
                rec = [{"pe_norm": float(pe_v), "C": float(res["cjs_C"]),
                        "label": "current", "category": self._cx_category(res)}]
                figs.append(("C-H 复杂度-熵平面", _cx.plot_ch_plane(rec)))
            self.msgq.put(("complexity", figs, report))
        except RuntimeError as exc:
            if "中止" in str(exc):
                self.msgq.put(("complexity", [], "[已中止] 复杂性分析"))
            else:
                self.msgq.put(("complexity", [], f"[错误] {exc}"))
        except Exception as exc:
            import traceback
            self.msgq.put(("complexity", [],
                           "[错误] " + traceback.format_exc(limit=3)))

    # ------------------------------------------------------------------
    def on_cx_extra_run(self, kind):
        """混沌量化补强 (B8): 解析系统后启后台线程"""
        if not self._require_idle():
            return
        system = self.on_parse()
        if system is None:
            return
        cfg = self._collect_complexity_config()
        if cfg is None:
            return
        self.token = CancelToken()
        self.token.set_progress_cb(
            lambda frac, msg: self.msgq.put(("progress", frac, msg)))
        self._set_running(True)
        self.cx_run_btn.configure(state=tk.DISABLED)
        self.cx_stop_btn.configure(state=tk.NORMAL)
        self.prog["value"] = 0
        self.prog_lbl.configure(text="混沌量化补强计算中 …")
        self._log("=" * 60)
        self._log("[混沌量化补强] 开始计算 …")
        self.worker = threading.Thread(
            target=self._run_cx_extra, args=(system, cfg, kind), daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------
    def _run_cx_extra(self, system, cfg, kind):
        """后台线程: B8 三指标之一 (关联维 / 0-1 检验 / 替代数据)"""
        dim = system.dim
        ic_list = self._get_ic_list()
        ic = ic_list[0]
        t_trans = cfg["t_trans"]
        t_win = cfg["t_win"]
        dt = cfg["dt"]
        t_end = t_trans + t_win
        src = cfg["source"]
        vname = cfg["var"]
        if vname in system.variables:
            vidx = system.variables.index(vname)
        elif vname.isdigit() and 0 <= int(vname) < dim:
            vidx = int(vname)
        else:
            vidx = 0

        def series_factory():
            if src == "var":
                t, traj = engine.simulate(system, ic, t_end, dt=dt)
                mask = t >= t_trans
                return np.asarray(traj[vidx][mask], float)
            vals, _info = engine.poincare_section(
                system, ic, t_trans, t_win, dt,
                plane_var=cfg["pc_var"], plane_val=cfg["pc_val"],
                direction=cfg["pc_dir"], record_var=None)
            return np.asarray(vals, float)

        try:
            x = series_factory()
            if x.size < 10:
                self.msgq.put(("complexity", [],
                               "[错误] 序列过短(去瞬态后点数 < 10)"))
                return
            if kind == "d2":
                m_max = int(round(float(getattr(self, "cx_d2_mmax_var").get())))
                m_max = max(2, min(20, m_max))
                r = _cx.correlation_dimension(x, m_max=m_max)
                lines = ["=== 关联维 D₂ (Grassberger–Procaccia) ===",
                         f"数据源: {cfg['source']}  点数 N = {r['n']}  m_max = {m_max}",
                         f"D₂ (饱和中值) = {r['D2']:.4f}   m_used = {r['m_used']}",
                         "-" * 52, "各嵌入维 m 的 scaling 斜率:"]
                for m, s in sorted(r["slopes"].items()):
                    lines.append(f"  m={m:2d}: D(m) = {s:.4f}")
                lines.append("-" * 52)
                lines.append("注: D₂ 为分数维下界估计(有限样本/低 m 偏低); 典型值 Lorenz≈2.05,")
                lines.append("Hénon≈1.22, 正弦≈1.0, 白噪声→嵌入维(无饱和)。")
                lines.append("τ/stride 按相关时间自动选取; 映射类取连续前段(stride=1)。")
                self.msgq.put(("complexity", [], "\n".join(lines)))
            elif kind == "test01":
                k = _cx.test_01(x)
                lines = ["=== 0-1 混沌检验 (Gottwald–Melbourne) ===",
                         f"数据源: {cfg['source']}  点数 N = {k['N']}",
                         f"K = {k['K']:.4f}   (c 扫描: {k['c_list']})",
                         f"判定: {k['verdict']}", "-" * 52,
                         "规则 K→0 (周期/准周期); 混沌 K→1。",
                         "⚠ 白噪声同样 K→1(与混沌不可分); 周期信号经",
                         "守卫不降采样以免混叠。区分混沌与噪声请用",
                         "『替代数据检验 (PE)』。"]
                self.msgq.put(("complexity", [], "\n".join(lines)))
            elif kind == "surrogate":
                n_sur = int(round(float(getattr(self, "cx_sur_n_var").get())))
                n_sur = max(1, min(100, n_sur))
                sur = _cx.iaaft_surrogate(x, n_sur=n_sur, n_iter=15, seed=1)
                m = cfg["m"] if not cfg["auto"] else 3
                tau = cfg["tau"] if not cfg["auto"] else 1
                pe0 = _cx.permutation_entropy(x, m, tau)
                pe_s = np.array([_cx.permutation_entropy(sur[i], m, tau)
                                 for i in range(sur.shape[0])], float)
                lines = ["=== 替代数据检验 (IAAFT) ===",
                         f"数据源: {cfg['source']}  点数 N = {x.size}  n_sur = {n_sur}",
                         f"原始序列 PE(m={m},τ={tau}) = {pe0:.4f}",
                         f"替代序列 PE: 均值 {pe_s.mean():.4f}  范围 "
                         f"[{pe_s.min():.4f}, {pe_s.max():.4f}]", "-" * 52,
                         "若原始 PE 落在替代 PE 分布之外 → 显著非线性(混沌)。"]
                self.msgq.put(("complexity", [], "\n".join(lines)))
        except RuntimeError as exc:
            if "中止" in str(exc):
                self.msgq.put(("complexity", [], "[已中止] 混沌量化补强"))
            else:
                self.msgq.put(("complexity", [], f"[错误] {exc}"))
        except Exception as exc:
            import traceback
            self.msgq.put(("complexity", [],
                           "[错误] " + traceback.format_exc(limit=3)))

    # ------------------------------------------------------------------
    def _cx_category(self, res):
        """按 PE / LZ 粗判 C-H 平面着色类别"""
        import math
        pe = res.get("pe")
        lz = res.get("lz")
        if pe is None or (isinstance(pe, float) and math.isnan(pe)):
            return "chaos"
        if pe > 0.85 and (lz is None or lz > 1.2):
            return "random"
        if pe < 0.35:
            return "period"
        return "chaos"

    def _append_cx_figs(self, figs):
        """把复杂性分析产出的图追加进共享结果区(标题列表 + 预览)

        同名图先移除旧条目再追加: 复杂性分析每次产出的图名固定
        (如 "C-H 复杂度-熵平面"), 直接 append 会每次多一条重复项。
        """
        for name, fig in figs:
            self.figs = [(n, f) for n, f in self.figs if n != name]
            self.figs.append((name, fig))
        self.fig_list.delete(0, tk.END)
        for i, (name, _) in enumerate(self.figs):
            self.fig_list.insert(tk.END, f"{i+1}. {name}")
        if figs:
            self.fig_list.selection_set(len(self.figs) - len(figs))
            self.on_select_fig()

    def _set_complexity_result(self, txt):
        self.cx_result.configure(state=tk.NORMAL)
        self.cx_result.delete("1.0", tk.END)
        self.cx_result.insert("1.0", txt)
        self.cx_result.configure(state=tk.DISABLED)

    # ==================================================================
    # 第一 Lyapunov 系数 (Hopf 超临界 / 亚临界判定)
    # ==================================================================
    def _build_lyapcoeff_tab(self, nb):
        """第一 Lyapunov 系数页: 判 Hopf 分岔的超临界(l1<0)/亚临界(l1>0)

        两种模式:
          A. 自动定位 Hopf —— 输入扫描参数名 + 区间 + 平衡点初值, 自动 locate_hopf
                          后再算 l1 (sympy 解析导数, 失败回退有限差分)
          B. 手动给点     —— 直接给 Hopf 点参数值 + 平衡点 x0, 算 l1
        """
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="稳定性与分岔")
        ttk.Label(f,
                  text="稳定性与分岔: ① Hopf 第一 Lyapunov 系数 l1 判定超临界"
                       "(l1<0, 稳定极限环)或亚临界(l1>0); ② 特征值谱扫描——平衡点"
                       "特征值随参数, 判据 Re(λ)=0; ③ 乘子追踪——周期轨道 Floquet "
                       "乘子随参数, 判据 |λ|=1; ④ 盆地测度扫描——参数轴逐点撒随机"
                       "初值统计各吸引子盆地占比 S_B(p), 盆地突变即危机候选。",
                  foreground="#555", wraplength=720,
                  justify=tk.LEFT).pack(anchor=tk.W)

        # ---------- 模式选择 ----------
        self.lyc_mode = tk.StringVar(value="auto")
        modemap = ttk.Frame(f)
        modemap.pack(anchor=tk.W, pady=(4, 6))
        ttk.Radiobutton(modemap, text="自动定位 Hopf", variable=self.lyc_mode,
                        value="auto",
                        command=self._lyc_update_mode).pack(side=tk.LEFT,
                                                            padx=(0, 12))
        ttk.Radiobutton(modemap, text="手动给点", variable=self.lyc_mode,
                        value="manual",
                        command=self._lyc_update_mode).pack(side=tk.LEFT)
        ttk.Radiobutton(modemap, text="特征值谱扫描", variable=self.lyc_mode,
                        value="spectrum",
                        command=self._lyc_update_mode).pack(side=tk.LEFT,
                                                            padx=(12, 0))
        ttk.Radiobutton(modemap, text="乘子追踪 (Floquet)", variable=self.lyc_mode,
                        value="floquet",
                        command=self._lyc_update_mode).pack(side=tk.LEFT,
                                                            padx=(12, 0))
        ttk.Radiobutton(modemap, text="盆地测度扫描 (S_B)",
                        variable=self.lyc_mode, value="basinstab",
                        command=self._lyc_update_mode).pack(side=tk.LEFT,
                                                            padx=(12, 0))

        # ---------- 公共: 求导方式 + 参数名 ----------
        common = ttk.LabelFrame(f, text="公共设置")
        common.pack(fill=tk.X, pady=(0, 6))
        self._grid_row(common, 0, "扫描参数名:", "lyc_pname", None, "a", width=10)
        # 第二组: 导数求法下拉 (手动放在第 2/3 列, 避免与 _grid_row 的 Entry 重叠)
        ttk.Label(common, text="导数求法:").grid(row=0, column=2, sticky=tk.W,
                                             padx=(10, 0))
        self.lyc_method_var = tk.StringVar(value="sympy 解析 (优先)")
        cb = ttk.Combobox(common, textvariable=self.lyc_method_var,
                          values=["sympy 解析 (优先)", "有限差分 (回退)"],
                          width=18, state="readonly")
        cb.grid(row=0, column=3, sticky=tk.W)
        setattr(self, "lyc_method_cb", cb)

        # ---------- 自动定位子区 ----------
        self.lyc_auto_f = ttk.LabelFrame(f, text="自动定位 Hopf (模式A)")
        self.lyc_auto_f.pack(fill=tk.X, pady=(0, 6))
        self._grid_row(self.lyc_auto_f, 0, "区间 起,止:", "lyc_pa_pb",
                       None, "2,3", width=14,
                       second_label="平衡点初值 x0(逗号分隔):",
                       second_key="lyc_xguess", second_default="0,0,0")
        ttk.Label(self.lyc_auto_f,
                  text="如 0.1,0.2,0.3 共 dim 个; 留空则用初始条件积分末端作初值",
                  foreground="#666").grid(row=1, column=0, columnspan=4,
                                         sticky=tk.W)
        ttk.Label(self.lyc_auto_f,
                  text="谱点数:").grid(row=2, column=0, sticky=tk.W)
        self.lyc_l1spec_n_var = tk.StringVar(value="41")
        ttk.Entry(self.lyc_auto_f, textvariable=self.lyc_l1spec_n_var,
                  width=8).grid(row=2, column=1, sticky=tk.W)
        self.lyc_l1spec_btn = ttk.Button(
            self.lyc_auto_f, text="计算 l1 谱", width=12,
            command=self.on_l1spec_run)
        self.lyc_l1spec_btn.grid(row=2, column=2, columnspan=2,
                                 sticky=tk.W, padx=(10, 0))
        ttk.Label(self.lyc_auto_f,
                  text="l1 谱: 沿平衡点分支延拓 l1(p), 过零+Re λ 变号处标 Hopf; "
                       "共用上方区间/初值/求导设置",
                  foreground="#666").grid(row=3, column=0, columnspan=4,
                                         sticky=tk.W)

        # ---------- 手动给点子区 ----------
        self.lyc_manual_f = ttk.LabelFrame(f, text="手动给点 (模式B)")
        self.lyc_manual_f.pack(fill=tk.X, pady=(0, 6))
        self._grid_row(self.lyc_manual_f, 0, "Hopf 点参数值:", "lyc_pval",
                       None, "2.5", width=12,
                       second_label="平衡点 x0(逗号分隔):",
                       second_key="lyc_x0", second_default="0,0,0")
        ttk.Label(self.lyc_manual_f,
                  text="x0 共 dim 个, 如 0.1,0.2,0.3",
                  foreground="#666").grid(row=1, column=0, columnspan=4,
                                         sticky=tk.W)

        # ---------- 特征值谱扫描子区 ----------
        self.lyc_spec_f = ttk.LabelFrame(f, text="平衡点特征值谱扫描 (模式C)")
        self.lyc_spec_f.pack(fill=tk.X, pady=(0, 6))
        self._grid_row(self.lyc_spec_f, 0, "区间 起,止:", "lyc_spec_pa_pb",
                       None, "2,3", width=14,
                       second_label="步数:",
                       second_key="lyc_spec_n", second_default="200")
        ttk.Label(self.lyc_spec_f,
                  text="平衡点初值 x0:").grid(row=1, column=0, sticky=tk.W)
        self.lyc_spec_xg_var = tk.StringVar(value="")
        ttk.Entry(self.lyc_spec_f, textvariable=self.lyc_spec_xg_var,
                  width=26).grid(row=1, column=1, columnspan=3, sticky=tk.W)
        ttk.Label(self.lyc_spec_f,
                  text="如 0,0,0; 2.1,0.3,1 —— 每组分号隔开, 从该初值沿参数 "
                       "Newton 追踪一支, 要几支给几支; 留空=自动求全部",
                  foreground="#666").grid(row=2, column=0, columnspan=4,
                                         sticky=tk.W)

        # ---- λ 曲线样式 (默认=按分支配色 + λ1/2/3 实/虚/点线) ----
        style_f = ttk.LabelFrame(self.lyc_spec_f, text="λ 曲线样式 (默认走默认值)")
        style_f.grid(row=3, column=0, columnspan=4, sticky=tk.W, padx=4,
                     pady=(2, 0))
        self.lyc_spec_colors = []
        self.lyc_spec_lss = []
        _color_opts = ["默认", "红", "蓝", "绿", "黑", "品红", "青",
                       "橙", "灰"]
        _ls_opts = ["默认", "实线", "虚线", "点线", "点划线"]
        self._lyc_spec_cmap = {"红": "red", "蓝": "blue", "绿": "green",
                               "黑": "black", "品红": "magenta",
                               "青": "cyan", "橙": "orange", "灰": "gray"}
        self._lyc_spec_lsmap = {"实线": "-", "虚线": "--", "点线": ":",
                                "点划线": "-."}
        for i, nm in enumerate((r"λ₁", r"λ₂", r"λ₃")):
            ttk.Label(style_f, text=nm + ":").grid(row=i, column=0,
                                                   sticky=tk.W,
                                                   padx=(2, 2))
            cv = tk.StringVar(value="默认")
            self.lyc_spec_colors.append(cv)
            ttk.Combobox(style_f, textvariable=cv, values=_color_opts,
                         width=7, state="readonly").grid(row=i, column=1)
            ttk.Label(style_f, text="线型:").grid(row=i, column=2,
                                                 sticky=tk.W, padx=(8, 2))
            lv = tk.StringVar(value="默认")
            self.lyc_spec_lss.append(lv)
            ttk.Combobox(style_f, textvariable=lv, values=_ls_opts,
                         width=7, state="readonly").grid(row=i, column=3)

        # ---------- 乘子追踪子区 ----------
        self.lyc_floq_f = ttk.LabelFrame(f, text="周期轨道乘子追踪 (模式D)")
        self.lyc_floq_f.pack(fill=tk.X, pady=(0, 6))
        self._grid_row(self.lyc_floq_f, 0, "区间 起,止:", "lyc_floq_pa_pb",
                       None, "14", width=14,
                       second_label="步数:",
                       second_key="lyc_floq_n", second_default="30")
        ttk.Label(self.lyc_floq_f,
                  text="截面轴:").grid(row=1, column=0, sticky=tk.W)
        self.lyc_floq_pv_var = tk.StringVar(value="")
        ttk.Entry(self.lyc_floq_f, textvariable=self.lyc_floq_pv_var,
                  width=8).grid(row=1, column=1, sticky=tk.W)
        ttk.Label(self.lyc_floq_f,
                  text="截面值:").grid(row=1, column=2, sticky=tk.W,
                                       padx=(10, 0))
        self.lyc_floq_lvl_var = tk.StringVar(value="0")
        ttk.Entry(self.lyc_floq_f, textvariable=self.lyc_floq_lvl_var,
                  width=8).grid(row=1, column=3, sticky=tk.W)
        ttk.Label(self.lyc_floq_f,
                  text="方向:").grid(row=1, column=4, sticky=tk.W,
                                     padx=(10, 0))
        self.lyc_floq_dir_var = tk.StringVar(value="上行 (up)")
        ttk.Combobox(self.lyc_floq_f, textvariable=self.lyc_floq_dir_var,
                     values=["上行 (up)", "下行 (down)", "双向 (both)"],
                     width=10, state="readonly").grid(row=1, column=5,
                                                      sticky=tk.W)
        ttk.Label(self.lyc_floq_f,
                  text="轨道初值 x0:").grid(row=2, column=0, sticky=tk.W)
        self.lyc_floq_x0_var = tk.StringVar(value="")
        ttk.Entry(self.lyc_floq_f, textvariable=self.lyc_floq_x0_var,
                  width=26).grid(row=2, column=1, columnspan=3, sticky=tk.W)
        ttk.Label(self.lyc_floq_f,
                  text="步长 dt:").grid(row=2, column=4, sticky=tk.W,
                                        padx=(10, 0))
        self.lyc_floq_dt_var = tk.StringVar(value="0.01")
        ttk.Entry(self.lyc_floq_f, textvariable=self.lyc_floq_dt_var,
                  width=8).grid(row=2, column=5, sticky=tk.W)
        ttk.Label(self.lyc_floq_f,
                  text="初值留空=自动(先积分收敛取截面落点); 多组初值用分号隔开; "
                       "截面轴留空=最后一维。周期上限 t_max 见下一行。",
                  foreground="#666").grid(row=3, column=0, columnspan=6,
                                          sticky=tk.W)
        ttk.Label(self.lyc_floq_f,
                  text="周期上限 t_max:").grid(row=4, column=0, sticky=tk.W)
        self.lyc_floq_tmax_var = tk.StringVar(value="100")
        ttk.Entry(self.lyc_floq_f, textvariable=self.lyc_floq_tmax_var,
                  width=8).grid(row=4, column=1, sticky=tk.W)
        ttk.Label(self.lyc_floq_f,
                  text="单次返回时间超过 t_max 判该点失败; 截面值要落在轨道 "
                       "z 范围内(如 Rossler 用 z=2 而不是 0)",
                  foreground="#666").grid(row=4, column=2, columnspan=4,
                                          sticky=tk.W)

        self.lyc_floq_cascade_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.lyc_floq_f,
                        variable=self.lyc_floq_cascade_var,
                        text="自动追踪倍周期级联 (period-1→2→4→8…)").grid(
            row=5, column=0, columnspan=3, sticky=tk.W)

        # ---------- 盆地测度扫描子区 (模式E) ----------
        self.lyc_bs_f = ttk.LabelFrame(f, text="盆地测度扫描 S_B(p) (模式E)")
        self.lyc_bs_f.pack(fill=tk.X, pady=(0, 6))
        self._grid_row(self.lyc_bs_f, 0, "区间 起,止:", "lyc_bs_pa_pb",
                       None, "2,3.6", width=14,
                       second_label="参数点数:",
                       second_key="lyc_bs_n", second_default="17")
        self._grid_row(self.lyc_bs_f, 1, "每点样本数:", "lyc_bs_ns",
                       None, "300", width=8,
                       second_label="随机种子:",
                       second_key="lyc_bs_seed", second_default="0")
        self._grid_row(self.lyc_bs_f, 2, "采样范围 下,上:", "lyc_bs_box",
                       None, "-2,2", width=10,
                       second_label="各维范围(可选):",
                       second_key="lyc_bs_dims", second_default="")
        self._grid_row(self.lyc_bs_f, 3, "平面变量(逗号):", "lyc_bs_plane",
                       None, "", width=8,
                       second_label="步长 dt:",
                       second_key="lyc_bs_dt", second_default="0.01")
        self._grid_row(self.lyc_bs_f, 4, "瞬态/采样时长:", "lyc_bs_ttrans",
                       None, "20", width=8,
                       second_label="",
                       second_key="lyc_bs_tend", second_default="120")
        self._grid_row(self.lyc_bs_f, 5, "末态窗口步数,步距:", "lyc_bs_win",
                       None, "1000", width=6,
                       second_label=",",
                       second_key="lyc_bs_wstride", second_default="20")
        self.lyc_bs_classify_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(self.lyc_bs_f, text="非平衡点分类(周期/混沌)",
                        variable=self.lyc_bs_classify_var).grid(
            row=6, column=0, columnspan=4, sticky=tk.W, pady=(2, 0))
        ttk.Label(self.lyc_bs_f,
                  text="每个参数点撒同一批随机初值(各维独立均匀), 统计终态归属: "
                       "平衡点 E0..(沿参数接续编号)/周期轨 LC1..(按窗口均值分离)/"
                       "混沌/发散。各维范围留空=统一用采样范围; "
                       "某维上下界相等=固定该维。",
                  foreground="#666", wraplength=680,
                  justify=tk.LEFT).grid(row=7, column=0, columnspan=6,
                                        sticky=tk.W)

        # ---------- 按钮 ----------
        bar = ttk.Frame(f)
        bar.pack(fill=tk.X, pady=(4, 2))
        self.lyc_bar = bar                     # 模式切换时重挂子区用
        self.lyc_run_btn = ttk.Button(bar, text="计算 l1", width=14,
                                      command=self.on_lyapcoeff_run)
        self.lyc_run_btn.pack(side=tk.LEFT, padx=(0, 6))
        self.lyc_stop_btn = ttk.Button(bar, text="中止", width=8,
                                       command=self.on_stop,
                                       state=tk.DISABLED)
        self.lyc_stop_btn.pack(side=tk.LEFT)

        # ---------- 结果文本 ----------
        from tkinter.scrolledtext import ScrolledText
        self.lyc_result = ScrolledText(f, height=14, font=("Consolas", 10))
        self.lyc_result.pack(fill=tk.BOTH, expand=True, pady=(4, 0))
        self.lyc_result.configure(state=tk.DISABLED)

        self._lyc_update_mode()

    # ------------------------------------------------------------------
    def _lyc_update_mode(self):
        """按 radiobutton 切换各模式的可见性; 重挂时插在按钮栏之前"""
        mode = self.lyc_mode.get()
        frames = {"auto": self.lyc_auto_f, "manual": self.lyc_manual_f,
                  "spectrum": self.lyc_spec_f, "floquet": self.lyc_floq_f,
                  "basinstab": self.lyc_bs_f}
        for key, fr in frames.items():
            if key == mode:
                fr.pack(fill=tk.X, pady=(0, 6), before=self.lyc_bar)
            else:
                fr.pack_forget()
        self.lyc_run_btn.configure(
            text={"spectrum": "计算特征值谱",
                  "floquet": "计算乘子谱",
                  "basinstab": "计算盆地测度"}.get(mode, "计算 l1"))

    # ------------------------------------------------------------------
    def _collect_lyapcoeff_config(self, system=None):
        """收集第一 Lyapunov 系数页的设置 -> dict; 非法输入返回 None(已弹窗)"""
        mode = self.lyc_mode.get()
        pname = self.lyc_pname_var.get().strip()
        if not pname:
            messagebox.showerror("设置错误", "请填写扫描参数名")
            return None
        mc = self.lyc_method_var.get()
        method = "sympy" if mc.startswith("sympy") else "finite-diff"
        cfg = {"mode": mode, "pname": pname, "method": method}

        def parse_vec(s):
            return [float(t) for t in s.replace(";", ",").split(",") if t.strip()]

        if mode == "auto":
            try:
                pa, pb = (float(x) for x in
                          self.lyc_pa_pb_var.get().split(","))
            except Exception:
                messagebox.showerror("设置错误", "区间格式错误 (应为 起,止)")
                return None
            if pa == pb:
                messagebox.showerror("设置错误", "区间起止不能相等")
                return None
            cfg["pa"], cfg["pb"] = (pa, pb) if pa < pb else (pb, pa)
            g = self.lyc_xguess_var.get().strip()
            if g:
                try:
                    cfg["x_guess"] = parse_vec(g)
                except Exception:
                    messagebox.showerror(
                        "设置错误", "平衡点初值格式错误 (逗号分隔数字)")
                    return None
            else:
                cfg["x_guess"] = None     # 用积分末端
        elif mode == "spectrum":
            try:
                pa, pb = (float(x) for x in
                          self.lyc_spec_pa_pb_var.get().split(","))
            except Exception:
                messagebox.showerror("设置错误", "区间格式错误 (应为 起,止)")
                return None
            if pa == pb:
                messagebox.showerror("设置错误", "区间起止不能相等")
                return None
            cfg["pa"], cfg["pb"] = (pa, pb) if pa < pb else (pb, pa)
            try:
                n = int(self.lyc_spec_n_var.get().strip())
            except Exception:
                messagebox.showerror("设置错误", "步数格式错误 (应为整数)")
                return None
            if n < 2:
                messagebox.showerror("设置错误", "步数至少为 2")
                return None
            cfg["n"] = n
            g = self.lyc_spec_xg_var.get().strip()
            if g:
                groups = []
                for part in g.replace("；", ";").split(";"):
                    if not part.strip():
                        continue
                    try:
                        groups.append(
                            [float(t) for t in
                             part.replace("，", ",").split(",")
                             if t.strip()])
                    except Exception:
                        messagebox.showerror(
                            "设置错误",
                            "平衡点初值格式错误 (组内逗号分隔, 组间分号)")
                        return None
                cfg["x_guesses"] = groups
            else:
                cfg["x_guesses"] = None
            cfg["series_styles"] = [
                {"color": self._lyc_spec_cmap.get(
                    self.lyc_spec_colors[i].get()),
                 "ls": self._lyc_spec_lsmap.get(
                     self.lyc_spec_lss[i].get())}
                for i in range(3)]
        elif mode == "floquet":
            try:
                pa, pb = (float(x) for x in
                          self.lyc_floq_pa_pb_var.get().split(","))
            except Exception:
                messagebox.showerror("设置错误", "区间格式错误 (应为 起,止)")
                return None
            if pa == pb:
                messagebox.showerror("设置错误", "区间起止不能相等")
                return None
            cfg["pa"], cfg["pb"] = (pa, pb) if pa < pb else (pb, pa)
            try:
                n = int(self.lyc_floq_n_var.get().strip())
            except Exception:
                messagebox.showerror("设置错误", "步数格式错误 (应为整数)")
                return None
            if n < 1:
                messagebox.showerror("设置错误", "步数至少为 1")
                return None
            cfg["n"] = n
            pv = self.lyc_floq_pv_var.get().strip()
            cfg["plane_var"] = pv if pv else None
            try:
                cfg["plane_val"] = float(self.lyc_floq_lvl_var.get().strip())
            except Exception:
                messagebox.showerror("设置错误", "截面值格式错误 (应为数字)")
                return None
            dmap = {"上行 (up)": "up", "下行 (down)": "down",
                    "双向 (both)": "both"}
            cfg["direction"] = dmap.get(self.lyc_floq_dir_var.get(), "up")
            g = self.lyc_floq_x0_var.get().strip()
            if g:
                groups = []
                for part in g.replace("；", ";").split(";"):
                    if not part.strip():
                        continue
                    try:
                        groups.append(
                            [float(t) for t in
                             part.replace("，", ",").split(",")
                             if t.strip()])
                    except Exception:
                        messagebox.showerror(
                            "设置错误",
                            "轨道初值格式错误 (组内逗号分隔, 组间分号)")
                        return None
                cfg["x0"] = groups[0] if len(groups) == 1 else groups
            else:
                cfg["x0"] = None
            try:
                cfg["dt"] = float(self.lyc_floq_dt_var.get().strip())
                cfg["t_max"] = float(self.lyc_floq_tmax_var.get().strip())
            except Exception:
                messagebox.showerror("设置错误", "步长/周期上限格式错误")
                return None
            if cfg["dt"] <= 0 or cfg["t_max"] <= 0:
                messagebox.showerror("设置错误", "步长/周期上限必须为正")
                return None
            cfg["cascade"] = bool(self.lyc_floq_cascade_var.get())
        elif mode == "basinstab":
            try:
                pa, pb = (float(x) for x in
                          self.lyc_bs_pa_pb_var.get().split(","))
            except Exception:
                messagebox.showerror("设置错误", "区间格式错误 (应为 起,止)")
                return None
            if pa == pb:
                messagebox.showerror("设置错误", "区间起止不能相等")
                return None
            cfg["pa"], cfg["pb"] = (pa, pb) if pa < pb else (pb, pa)
            try:
                cfg["n"] = int(self.lyc_bs_n_var.get().strip())
                cfg["n_samples"] = int(self.lyc_bs_ns_var.get().strip())
                cfg["seed"] = int(self.lyc_bs_seed_var.get().strip())
            except Exception:
                messagebox.showerror("设置错误",
                                     "参数点数/样本数/种子格式错误 (应为整数)")
                return None
            if cfg["n"] < 2 or cfg["n_samples"] < 2:
                messagebox.showerror("设置错误", "参数点数与样本数至少为 2")
                return None
            dim = system.dim if system is not None else 3
            try:
                lo, hi = (float(x) for x in
                          self.lyc_bs_box_var.get().split(","))
            except Exception:
                messagebox.showerror("设置错误", "采样范围格式错误 (应为 下,上)")
                return None
            if hi < lo:
                lo, hi = hi, lo
            box = [(lo, hi)] * dim
            g = self.lyc_bs_dims_var.get().strip()
            if g:
                try:
                    v = [float(t) for t in g.replace("，", ",").split(",")
                         if t.strip()]
                except Exception:
                    messagebox.showerror("设置错误",
                                         "各维范围格式错误 (2×dim 个数字, 逗号分隔)")
                    return None
                if len(v) != 2 * dim:
                    messagebox.showerror(
                        "设置错误", f"各维范围需 2×dim={2 * dim} 个数字")
                    return None
                box = [(min(v[2 * i], v[2 * i + 1]),
                        max(v[2 * i], v[2 * i + 1])) for i in range(dim)]
            cfg["box"] = box
            pv = self.lyc_bs_plane_var.get().strip()
            if pv:
                names = [t.strip() for t in pv.replace("，", ",").split(",")
                         if t.strip()]
                if system is None or any(n not in system.variables
                                         for n in names) or len(names) < 2:
                    messagebox.showerror("设置错误",
                                         "平面变量应为两个存在的变量名")
                    return None
                cfg["plane_vars"] = tuple(system.variables.index(n)
                                          for n in names[:2])
            else:
                cfg["plane_vars"] = (0, 1)
            try:
                cfg["dt"] = float(self.lyc_bs_dt_var.get().strip())
                cfg["t_trans"] = float(self.lyc_bs_ttrans_var.get().strip())
                cfg["t_end"] = float(self.lyc_bs_tend_var.get().strip())
            except Exception:
                messagebox.showerror("设置错误", "步长/时长格式错误")
                return None
            if cfg["dt"] <= 0 or cfg["t_end"] <= 0:
                messagebox.showerror("设置错误", "步长/时长必须为正")
                return None
            try:
                cfg["window_len"] = int(self.lyc_bs_win_var.get().strip())
                cfg["window_stride"] = int(self.lyc_bs_wstride_var.get().strip())
            except Exception:
                messagebox.showerror("设置错误", "末态窗口格式错误 (应为整数)")
                return None
            cfg["classify"] = bool(self.lyc_bs_classify_var.get())
        else:
            try:
                cfg["pval"] = float(self.lyc_pval_var.get().strip())
            except Exception:
                messagebox.showerror("设置错误", "Hopf 点参数值格式错误")
                return None
            g = self.lyc_x0_var.get().strip()
            if not g:
                messagebox.showerror("设置错误",
                                     "请填写平衡点 x0 (逗号分隔)")
                return None
            try:
                cfg["x0"] = parse_vec(g)
            except Exception:
                messagebox.showerror("设置错误",
                                     "x0 格式错误 (逗号分隔数字)")
                return None
        return cfg

    # ------------------------------------------------------------------
    def on_lyapcoeff_run(self):
        """第一 Lyapunov 系数: 解析系统后启后台线程"""
        if not self._require_idle():
            return
        system = self.on_parse()
        if system is None:
            return
        cfg = self._collect_lyapcoeff_config(system)
        if cfg is None:
            return
        self.token = CancelToken()
        self.token.set_progress_cb(
            lambda frac, msg: self.msgq.put(("progress", frac, msg)))
        self._set_running(True)
        self.lyc_run_btn.configure(state=tk.DISABLED)
        self.lyc_stop_btn.configure(state=tk.NORMAL)
        self.prog["value"] = 0
        self.prog_lbl.configure(text="计算第一 Lyapunov 系数 …")
        self._log("=" * 60)
        self._log("[第一 Lyapunov 系数] 开始计算 …")
        self.worker = threading.Thread(
            target=self._run_lyapcoeff, args=(system, cfg), daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------
    def on_l1spec_run(self):
        """第一 Lyapunov 系数谱: 解析系统后启后台线程"""
        if not self._require_idle():
            return
        system = self.on_parse()
        if system is None:
            return
        pname = self.lyc_pname_var.get().strip()
        if not pname:
            messagebox.showerror("设置错误", "请填写扫描参数名")
            return
        if pname not in system.param_names:
            messagebox.showerror(
                "设置错误",
                f"{pname!r} 不在系统参数 {system.param_names} 中")
            return
        try:
            pa, pb = (float(x) for x in self.lyc_pa_pb_var.get().split(","))
        except Exception:
            messagebox.showerror("设置错误", "区间格式错误 (应为 起,止)")
            return
        if pa == pb:
            messagebox.showerror("设置错误", "区间起止不能相等")
            return
        pa, pb = (pa, pb) if pa < pb else (pb, pa)
        try:
            n = int(self.lyc_l1spec_n_var.get().strip())
        except Exception:
            messagebox.showerror("设置错误", "谱点数格式错误 (应为整数)")
            return
        if n < 2:
            messagebox.showerror("设置错误", "谱点数至少为 2")
            return
        g = self.lyc_xguess_var.get().strip()
        xg = None
        if g:
            try:
                xg = [float(t) for t in g.replace("，", ",").split(",")]
            except Exception:
                messagebox.showerror("设置错误",
                                     "平衡点初值格式错误 (逗号分隔数字)")
                return
            if len(xg) != system.dim:
                messagebox.showerror("设置错误",
                                     f"初值需 {system.dim} 个分量")
                return
        method = ("sympy" if self.lyc_method_var.get().startswith("sympy")
                  else "auto")
        cfg = {"pname": pname, "pa": pa, "pb": pb, "n": n, "x0": xg,
               "method": method}
        self.token = CancelToken()
        self.token.set_progress_cb(
            lambda frac, msg: self.msgq.put(("progress", frac, msg)))
        self._set_running(True)
        self.lyc_run_btn.configure(state=tk.DISABLED)
        self.lyc_l1spec_btn.configure(state=tk.DISABLED)
        self.lyc_stop_btn.configure(state=tk.NORMAL)
        self.prog["value"] = 0
        self.prog_lbl.configure(text="计算 l1 谱 …")
        self._log("=" * 60)
        self._log("[l1 谱] 开始计算 …")
        self.worker = threading.Thread(
            target=self._run_l1spec, args=(system, cfg), daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------
    def _run_l1spec(self, system, cfg):
        """后台线程: 第一 Lyapunov 系数谱, 结果经 msgq 回传 UI"""
        from dynanasys import normalform as _nf
        try:
            x0 = cfg.get("x0")
            if x0 is None:
                # 用初始条件积分末端作为平衡点初值猜测(与模式 A 一致)
                ic_list = self._get_ic_list()
                ic = ic_list[0]
                t, traj = engine.simulate(system, ic, 2000.0, dt=0.005)
                x0 = np.asarray(traj[:, -1], dtype=float)
            spec = _nf.l1_spectrum(
                system, cfg["pname"], cfg["pa"], cfg["pb"],
                n_points=cfg["n"], x0=np.asarray(x0, dtype=float),
                method=cfg["method"], token=self.token)
            figs = plotting.plot_l1_spectrum(spec, param_name=cfg["pname"])
            txt = _nf.format_l1_spectrum_report(spec, pname=cfg["pname"])
            self.msgq.put(("lyapcoeff", figs, txt))
        except RuntimeError:
            raise                       # 用户中止: 原样往上抛
        except Exception as exc:
            self.msgq.put(("lyapcoeff", [], f"[错误] {exc}"))

    # ------------------------------------------------------------------
    # ------------------------------------------------------------------
    def _run_lyapcoeff(self, system, cfg):
        """后台线程: 自动定位或手动给点, 结果经 msgq 回传 UI"""
        from dynanasys import normalform as _nf
        try:
            pname = cfg["pname"]
            method = "sympy" if cfg["method"] == "sympy" else "auto"
            if cfg["mode"] == "spectrum":
                spec = engine.equilibrium_eigen_spectrum(
                    system, pname, cfg["pa"], cfg["pb"], cfg["n"],
                    token=self.token, x_guesses=cfg.get("x_guesses"))
                figs = plotting.plot_eigen_spectrum(
                    spec, param_name=pname,
                    series_styles=cfg.get("series_styles"))
                txt = engine.format_eigen_spectrum_report(spec, pname)
                self.msgq.put(("lyapcoeff", figs, txt))
                return
            if cfg["mode"] == "basinstab":
                spec = extra.basin_stability_scan(
                    system, pname, cfg["pa"], cfg["pb"], cfg["n"],
                    box=cfg["box"], plane_vars=cfg.get("plane_vars", (0, 1)),
                    n_samples=cfg["n_samples"], dt=cfg["dt"],
                    t_trans=cfg["t_trans"], t_end=cfg["t_end"],
                    window_len=cfg["window_len"],
                    window_stride=cfg["window_stride"],
                    classify_non_eq=cfg["classify"], seed=cfg["seed"],
                    token=self.token)
                figs = plotting.plot_basin_stability(spec, param_name=pname)
                txt = extra.format_basin_stability_report(spec, pname)
                self.msgq.put(("lyapcoeff", figs, txt))
                return
            if cfg["mode"] == "floquet":
                spec = engine.floquet_spectrum(
                    system, pname, cfg["pa"], cfg["pb"], cfg["n"],
                    plane_var=cfg.get("plane_var"),
                    plane_val=cfg.get("plane_val", 0.0),
                    direction=cfg.get("direction", "up"),
                    x0=cfg.get("x0"), dt=cfg.get("dt", 0.01),
                    t_max=cfg.get("t_max", 100.0),
                    track_cascade=cfg.get("cascade", False), token=self.token)
                figs = plotting.plot_floquet_spectrum(spec, param_name=pname)
                txt = engine.format_floquet_report(spec, pname)
                self.msgq.put(("lyapcoeff", figs, txt))
                return
            if cfg["mode"] == "auto":
                xg = cfg.get("x_guess")
                if xg is None:
                    # 用初始条件积分末端作为初值猜测
                    ic_list = self._get_ic_list()
                    ic = ic_list[0]
                    t, traj = engine.simulate(system, ic, 2000.0, dt=0.005)
                    xg = np.asarray(traj[:, -1], dtype=float)
                res = _nf.hopf_analysis(
                    system, pname, cfg["pa"], cfg["pb"],
                    np.asarray(xg, dtype=float), method=method)
            else:
                x0 = np.asarray(cfg["x0"], dtype=float)
                res = _nf.hopf_l1_at(system, x0, pname, cfg["pval"],
                                     method=method)
            txt = _nf.format_hopf_report(res, system=system, pname=pname)
            self.msgq.put(("lyapcoeff", [], txt))
        except RuntimeError:
            raise                       # 用户中止: 原样往上抛
        except Exception as exc:
            self.msgq.put(("lyapcoeff", [], f"[错误] {exc}"))

    # ------------------------------------------------------------------
    def _set_lyapcoeff_result(self, txt):
        self.lyc_result.configure(state=tk.NORMAL)
        self.lyc_result.delete("1.0", tk.END)
        self.lyc_result.insert("1.0", txt)
        self.lyc_result.configure(state=tk.DISABLED)


    # ==================================================================
    # 余维分岔 / 同宿 · 异宿 页签（路线图 · 对应增强计划 Tier A / Tier B）
    # ==================================================================
    def _build_roadmap_tab(self, nb, title, intro, items):
        """通用『规划路线图』页签: 把一组分析项以带状态徽标的卡片列出。
        items: [(label, desc, host, status), ...]
        """
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text=title)
        ttk.Label(f, text=intro, foreground="#555", justify=tk.LEFT,
                  wraplength=620).pack(anchor=tk.W, pady=(0, 8))
        for label, desc, host, status in items:
            card = ttk.LabelFrame(f, text=label)
            card.pack(fill=tk.X, pady=(0, 6))
            ttk.Label(card, text=desc, foreground="#333",
                      justify=tk.LEFT, wraplength=600).pack(
                anchor=tk.W, padx=6, pady=(3, 0))
            row = ttk.Frame(card)
            row.pack(anchor=tk.W, padx=6, pady=(2, 8), fill=tk.X)
            ttk.Label(row, text="宿主: ", foreground="#666").pack(side=tk.LEFT)
            ttk.Label(row, text=host, foreground="#1565c0").pack(side=tk.LEFT)
            ttk.Label(row, text="    状态: ", foreground="#666").pack(side=tk.LEFT)
            ttk.Label(row, text=status, foreground="#b71c1c").pack(side=tk.LEFT)

    def _build_codim_tab(self, nb):
        """余维分岔页签 (Tier A)

        A1 FDE 严格延续（Keller 伪弧长 + 牛顿校正, α 分岔曲线）、
        A2 随机分岔（D/P-bifurcation，见页内可算面板）、
        A3 正规型系数（Hopf 一阶 Lyapunov 系数 l1）与
        A4 余维-2 分岔检测（cusp / Takens–Bogdanov / 广义 Hopf）均为
        **已实现**的可算功能。
        """
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="余维分岔")
        ttk.Label(
            f,
            text="Tier A 增强。A1 沿参数严格延拓平衡点分支并定位折点 / 分支点 / "
                 "Hopf 点 / α 分岔点；A3 计算 Hopf 点的一阶 Lyapunov 系数 l1 并自动判定"
                 "超/亚临界；A4 在双参数平面网格扫描 cusp / Takens–Bogdanov /"
                 "广义 Hopf 余维-2 分岔点。请先在『建模』页解析系统，再回到本页"
                 "选择分岔参数并计算。",
            foreground="#555", justify=tk.LEFT, wraplength=620
        ).pack(anchor=tk.W, pady=(0, 8))

        # ---------------- A1 · FDE 严格延续 ----------------
        a1 = ttk.LabelFrame(f, text="A1 · FDE 严格延续（α 分岔预测–校正延续）"
                                    "（分数阶微分方程 · 已实现）")
        a1.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(
            a1,
            text="Caputo 平衡点条件 f(x*,μ)=0 与 α 无关，故用 Keller 伪弧长延拓"
                 "沿 (μ,x) 严格追踪分支（可越过折点），逐点按 Matignon 判据"
                 "|arg λ| > απ/2 算临界阶数 α*(μ) = min 2|arg λ|/π。"
                 "折点 / 分支点 / Hopf 点(α*=1) / α 分岔点(α*(μ)=α) 均用 Illinois "
                 "假位法在弧长上精确定位，替代几何采样式 α 扫描。",
            foreground="#333", justify=tk.LEFT, wraplength=600
        ).pack(anchor=tk.W, padx=6, pady=(3, 0))
        self.cont_p_var = tk.StringVar()
        self.cont_r_var = tk.StringVar()
        self.cont_guess_var = tk.StringVar()
        self.cont_ds_var = tk.StringVar(value="0.05")
        self.cont_dsmax_var = tk.StringVar(value="0.01")
        self.cont_alpha_var = tk.StringVar()
        r1 = ttk.Frame(a1)
        r1.pack(anchor=tk.W, padx=6, pady=6)
        ttk.Label(r1, text="延续参数:").pack(side=tk.LEFT)
        self.cont_p_cb = ttk.Combobox(r1, textvariable=self.cont_p_var,
                                      width=12, state="readonly")
        self.cont_p_cb.pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(r1, text="范围(起,终):").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self.cont_r_var, width=14).pack(
            side=tk.LEFT, padx=(2, 10))
        ttk.Label(r1, text="弧长步长 ds:").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self.cont_ds_var, width=7).pack(
            side=tk.LEFT, padx=(2, 10))
        ttk.Label(r1, text="最大步长 ds_max(空=不限):").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self.cont_dsmax_var, width=7).pack(
            side=tk.LEFT, padx=(2, 10))
        ttk.Label(r1, text="阶数 α(空=系统):").pack(side=tk.LEFT)
        ttk.Entry(r1, textvariable=self.cont_alpha_var, width=6).pack(
            side=tk.LEFT, padx=(2, 10))
        r2 = ttk.Frame(a1)
        r2.pack(anchor=tk.W, padx=6, pady=(0, 6))
        ttk.Label(r2, text="平衡点初值(可空):").pack(side=tk.LEFT)
        ttk.Entry(r2, textvariable=self.cont_guess_var, width=22).pack(
            side=tk.LEFT, padx=(2, 10))
        self.cont_run_btn = ttk.Button(r2, text="开始延拓", width=11,
                                       command=self.on_ocont_run)
        self.cont_run_btn.pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(a1, text="提示：终点要设在折点的**另一侧**，否则会在到达折点前"
                           "就停下；分支折返后 μ 会重复取值，稳定段按延拓顺序给出。\n"
                           "「最大步长 ds_max」用来限制延拓步长的增长（步长每步放大 "
                           "1.6 倍）：留空则只有十几点、α*(μ) 曲线呈折线；"
                           "填 0.001 可得数百点，曲线光滑。",
                  foreground="#888").pack(anchor=tk.W, padx=6, pady=(0, 6))

        # ---------------- A3 · 正规型系数 ----------------
        a3 = ttk.LabelFrame(f, text="A3 · 正规型系数 + 分支自动分类（全版本 · 已实现）")
        a3.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(
            a3,
            text="在 Hopf 点的参数取值处用牛顿法求平衡点，再由 Kuznetsov 中心流形"
                 "公式算 l1：l1 < 0 为超临界（稳定极限环），l1 > 0 为亚临界。"
                 "『平衡点初值』可留空（默认取原点）。",
            foreground="#333", justify=tk.LEFT, wraplength=600
        ).pack(anchor=tk.W, padx=6, pady=(3, 0))
        self.codim_p_var = tk.StringVar()
        self.codim_val_var = tk.StringVar()
        self.codim_guess_var = tk.StringVar()
        row = ttk.Frame(a3)
        row.pack(anchor=tk.W, padx=6, pady=6)
        ttk.Label(row, text="分岔参数:").pack(side=tk.LEFT)
        self.codim_param_cb = ttk.Combobox(row, textvariable=self.codim_p_var,
                                           width=12, state="readonly")
        self.codim_param_cb.pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(row, text="参数值:").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self.codim_val_var, width=10).pack(
            side=tk.LEFT, padx=(2, 10))
        ttk.Label(row, text="平衡点初值(可空):").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self.codim_guess_var, width=16).pack(
            side=tk.LEFT, padx=(2, 10))
        self.codim_run_btn = ttk.Button(row, text="计算 l1",
                                        command=lambda: self.on_codim_run("l1"))
        self.codim_run_btn.pack(side=tk.LEFT, padx=(4, 0))

        # ---------------- A4 · 余维-2 检测 ----------------
        a4 = ttk.LabelFrame(f, text="A4 · 余维-2 分岔（cusp / BT / 广义 Hopf）（全版本 · 已实现）")
        a4.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(
            a4,
            text="在 (参数1 × 参数2) 平面网格扫描，每个格点求平衡点并按特征值分类："
                 "cusp = 折点且折叠二次系数 a ≈ 0；Takens–Bogdanov = 二重零特征值"
                 "带 Jordan 块；广义 Hopf(Bautin) = Hopf 点且 l1 ≈ 0。"
                 "范围格式『起点, 终点, 点数』。",
            foreground="#333", justify=tk.LEFT, wraplength=600
        ).pack(anchor=tk.W, padx=6, pady=(3, 0))
        self.codim2_p1_var = tk.StringVar()
        self.codim2_r1_var = tk.StringVar()
        self.codim2_p2_var = tk.StringVar()
        self.codim2_r2_var = tk.StringVar()
        self.codim2_guess_var = tk.StringVar()
        g1 = ttk.Frame(a4)
        g1.pack(anchor=tk.W, padx=6, pady=(4, 0))
        ttk.Label(g1, text="参数1:").pack(side=tk.LEFT)
        self.codim2_p1_cb = ttk.Combobox(g1, textvariable=self.codim2_p1_var,
                                          width=12, state="readonly")
        self.codim2_p1_cb.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(g1, text="范围:").pack(side=tk.LEFT)
        ttk.Entry(g1, textvariable=self.codim2_r1_var, width=18).pack(
            side=tk.LEFT, padx=(2, 14))
        ttk.Label(g1, text="参数2:").pack(side=tk.LEFT)
        self.codim2_p2_cb = ttk.Combobox(g1, textvariable=self.codim2_p2_var,
                                          width=12, state="readonly")
        self.codim2_p2_cb.pack(side=tk.LEFT, padx=(2, 6))
        ttk.Label(g1, text="范围:").pack(side=tk.LEFT)
        ttk.Entry(g1, textvariable=self.codim2_r2_var, width=18).pack(side=tk.LEFT, padx=(2, 14))
        g2 = ttk.Frame(a4)
        g2.pack(anchor=tk.W, padx=6, pady=(2, 6))
        ttk.Label(g2, text="平衡点初值(可空):").pack(side=tk.LEFT)
        ttk.Entry(g2, textvariable=self.codim2_guess_var, width=16).pack(
            side=tk.LEFT, padx=(2, 14))
        self.codim_run2_btn = ttk.Button(g2, text="余维-2 扫描",
                                         command=lambda: self.on_codim_run("scan"))
        self.codim_run2_btn.pack(side=tk.LEFT, padx=(4, 0))

        # ---------------- 结果区 ----------------
        ttk.Label(f, text="计算结果:").pack(anchor=tk.W)
        wrap = tk.Frame(f)
        wrap.pack(fill=tk.BOTH, expand=True, pady=(2, 0))
        sb = ttk.Scrollbar(wrap, orient=tk.VERTICAL)
        self.codim_result = tk.Text(wrap, height=16, wrap=tk.NONE,
                                    font=("Consolas", 9), yscrollcommand=sb.set)
        sb.configure(command=self.codim_result.yview)
        self.codim_result.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.codim_result.configure(state=tk.DISABLED)

        # ---------------- A2 · 随机分岔（已实现） ----------------
        a2 = ttk.LabelFrame(
            f, text="A2 · 随机分岔（P / D-bifurcation）（随机主线 · 已实现）")
        a2.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(
            a2,
            text="D-bifurcation：最大 Lyapunov 指数 λ₁ 随参数变号的位置"
                 "（Illinois 假位法精确定位 λ₁(p*)=0）；P-bifurcation：不变测度"
                 "形状突变（Monte Carlo 系综直方图 + 双峰指示）。需在『建模』页"
                 "解析含噪声的随机系统（dynsys12 / 13）。",
            foreground="#333", justify=tk.LEFT, wraplength=600
        ).pack(anchor=tk.W, padx=6, pady=(3, 0))

        # 模式选择
        self.a2_mode_var = tk.StringVar(value="D")
        mfr = ttk.Frame(a2)
        mfr.pack(anchor=tk.W, padx=6, pady=(2, 0))
        ttk.Label(mfr, text="模式:").pack(side=tk.LEFT)
        ttk.Radiobutton(mfr, text="D-bifurcation (λ₁ 变号)",
                        variable=self.a2_mode_var, value="D").pack(
            side=tk.LEFT, padx=(2, 8))
        ttk.Radiobutton(mfr, text="P-bifurcation (测度突变)",
                        variable=self.a2_mode_var, value="P").pack(
            side=tk.LEFT, padx=(2, 8))

        # 第一行: 参数 / 范围 / 初值
        self.a2_param_var = tk.StringVar()
        self.a2_range_var = tk.StringVar(value="0,6")
        self.a2_ic_var = tk.StringVar()
        a2r1 = ttk.Frame(a2)
        a2r1.pack(anchor=tk.W, padx=6, pady=4)
        ttk.Label(a2r1, text="分岔参数:").pack(side=tk.LEFT)
        self.a2_param_cb = ttk.Combobox(a2r1, textvariable=self.a2_param_var,
                                        width=12, state="readonly")
        self.a2_param_cb.pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(a2r1, text="范围(起,终):").pack(side=tk.LEFT)
        ttk.Entry(a2r1, textvariable=self.a2_range_var, width=14).pack(
            side=tk.LEFT, padx=(2, 10))
        ttk.Label(a2r1, text="初值 IC(可空):").pack(side=tk.LEFT)
        ttk.Entry(a2r1, textvariable=self.a2_ic_var, width=16).pack(
            side=tk.LEFT, padx=(2, 10))

        # 第二行: 扫描点数 / t_trans / t_win / dt
        self.a2_n_var = tk.StringVar(value="20")
        self.a2_tt_var = tk.StringVar(value="150")
        self.a2_tw_var = tk.StringVar(value="250")
        self.a2_dt_var = tk.StringVar(value="0.02")
        a2r2 = ttk.Frame(a2)
        a2r2.pack(anchor=tk.W, padx=6, pady=2)
        ttk.Label(a2r2, text="扫描点数 N:").pack(side=tk.LEFT)
        ttk.Entry(a2r2, textvariable=self.a2_n_var, width=6).pack(
            side=tk.LEFT, padx=(2, 8))
        ttk.Label(a2r2, text="t_trans:").pack(side=tk.LEFT)
        ttk.Entry(a2r2, textvariable=self.a2_tt_var, width=6).pack(
            side=tk.LEFT, padx=(2, 8))
        ttk.Label(a2r2, text="t_win:").pack(side=tk.LEFT)
        ttk.Entry(a2r2, textvariable=self.a2_tw_var, width=6).pack(
            side=tk.LEFT, padx=(2, 8))
        ttk.Label(a2r2, text="dt:").pack(side=tk.LEFT)
        ttk.Entry(a2r2, textvariable=self.a2_dt_var, width=6).pack(
            side=tk.LEFT, padx=(2, 8))

        # 第三行: P 专用（统计量 / 记录变量 / MC 数 / 双峰阈值）
        self.a2_stat_var = tk.StringVar(value="bimodal")
        self.a2_rec_var = tk.StringVar(value="0")
        self.a2_nmc_var = tk.StringVar(value="2500")
        self.a2_thr_var = tk.StringVar(value="0.15")
        a2r3 = ttk.Frame(a2)
        a2r3.pack(anchor=tk.W, padx=6, pady=2)
        ttk.Label(a2r3, text="P·统计量:").pack(side=tk.LEFT)
        self.a2_stat_cb = ttk.Combobox(a2r3, textvariable=self.a2_stat_var,
                                       width=9, state="readonly",
                                       values=("bimodal", "var", "mean",
                                               "skew", "kurt"))
        self.a2_stat_cb.pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(a2r3, text="P·记录变量:").pack(side=tk.LEFT)
        ttk.Entry(a2r3, textvariable=self.a2_rec_var, width=8).pack(
            side=tk.LEFT, padx=(2, 8))
        ttk.Label(a2r3, text="P·MC 数:").pack(side=tk.LEFT)
        ttk.Entry(a2r3, textvariable=self.a2_nmc_var, width=7).pack(
            side=tk.LEFT, padx=(2, 8))
        ttk.Label(a2r3, text="P·双峰阈值:").pack(side=tk.LEFT)
        ttk.Entry(a2r3, textvariable=self.a2_thr_var, width=6).pack(
            side=tk.LEFT, padx=(2, 8))

        self.a2_run_btn = ttk.Button(
            a2, text="运行 A2 随机分岔", command=self.on_a2_run)
        self.a2_run_btn.pack(anchor=tk.W, padx=6, pady=(2, 6))
        ttk.Label(
            a2, text="提示：P-bifurcation 为 Monte Carlo 系综，耗时随 MC 数 /"
                     "点数增长；默认已取较保守值，可酌情下调『P·MC 数』与"
                     "『扫描点数 N』以提速。",
            foreground="#888").pack(anchor=tk.W, padx=6, pady=(0, 6))

    # ------------------------------------------------------------------
    # A3 / A4 参数表刷新 + 结果显示
    # ------------------------------------------------------------------
    def _set_codim_result(self, txt):
        self.codim_result.configure(state=tk.NORMAL)
        self.codim_result.delete("1.0", tk.END)
        self.codim_result.insert("1.0", txt)
        self.codim_result.configure(state=tk.DISABLED)

    def _codim_parse_range(self, s, tag):
        """解析『起点,终点,点数』；返回 np.ndarray 或 raise ValueError"""
        parts = [p.strip() for p in str(s).replace(";", ",").split(",")]
        parts = [p for p in parts if p]
        if len(parts) != 3:
            raise ValueError(f"{tag} 范围格式应为『起点,终点,点数』，例如 0,6,25")
        try:
            a, b = float(parts[0]), float(parts[1])
            n = int(round(float(parts[2])))
        except ValueError:
            raise ValueError(f"{tag} 范围含非法数值: '{s}'")
        if n < 2:
            raise ValueError(f"{tag} 点数至少为 2")
        if n > 400:
            raise ValueError(f"{tag} 点数过大(>400)，扫描耗时过长")
        if a == b:
            raise ValueError(f"{tag} 起点与终点不能相同")
        return np.linspace(a, b, n)

    def _codim_parse_guess(self, s, dim):
        """解析平衡点初值；空串 → 原点"""
        s = str(s).strip()
        if not s:
            return [0.0] * dim
        vals = [float(x) for x in s.replace(";", ",").split(",") if x.strip()]
        if len(vals) != dim:
            raise ValueError(f"平衡点初值应有 {dim} 个分量（系统维数），当前 {len(vals)} 个")
        return vals

    # ------------------------------------------------------------------
    def on_codim_run(self, kind):
        """A3 计算 l1 / A4 余维-2 扫描：解析系统后启后台线程"""
        if not self._require_idle():
            return
        system = self.on_parse()
        if system is None:
            return
        try:
            if kind == "l1":
                pname = self.codim_p_var.get().strip()
                if pname not in system.params:
                    raise ValueError("请先在『建模』页解析系统并选择分岔参数")
                pval = float(self.codim_val_var.get().strip() or "0")
                guess = self._codim_parse_guess(self.codim_guess_var.get(), system.dim)
                cfg = {"kind": "l1", "pname": pname, "pval": pval, "guess": guess}
                btn = self.codim_run_btn
            else:
                p1 = self.codim2_p1_var.get().strip()
                p2 = self.codim2_p2_var.get().strip()
                if p1 not in system.params or p2 not in system.params:
                    raise ValueError("请先在『建模』页解析系统并选择两个扫描参数")
                if p1 == p2:
                    raise ValueError("参数1 与参数2 不能相同")
                r1 = self._codim_parse_range(self.codim2_r1_var.get(), "参数1")
                r2 = self._codim_parse_range(self.codim2_r2_var.get(), "参数2")
                guess = self._codim_parse_guess(self.codim2_guess_var.get(), system.dim)
                cfg = {"kind": "scan", "p1": p1, "p2": p2,
                       "r1": r1, "r2": r2, "guess": guess}
                btn = self.codim_run2_btn
        except ValueError as exc:
            messagebox.showwarning("余维分岔", str(exc))
            return

        self._set_running(True)
        btn.configure(state=tk.DISABLED)
        # 线程若起不来, 必须把按钮与运行态复原 ——
        # 否则「计算 l1 / 余维-2 扫描」会永久卡在灰色不可用
        try:
            self._log("=" * 60)
            self._log("[余维分岔] " + ("计算 Hopf l1 …" if kind == "l1"
                                      else f"扫描 {p1}×{p2} …"))
            self.worker = threading.Thread(target=self._run_codim,
                                           args=(system, cfg), daemon=True)
            self.worker.start()
        except Exception:
            btn.configure(state=tk.NORMAL)
            self._set_running(False)
            raise

    # ------------------------------------------------------------------
    def _run_codim(self, system, cfg):
        """后台线程: A3 算 l1 / A4 网格扫描余维-2 分岔"""
        try:
            if cfg["kind"] == "l1":
                self.msgq.put(("codim", [], self._codim_report_l1(system, cfg)))
            else:
                txt, figs = self._codim_run_scan(system, cfg)
                self.msgq.put(("codim", figs, txt))
        except ValueError as exc:
            self.msgq.put(("codim", [], f"[错误] {exc}"))
        except Exception as exc:
            import traceback
            self.msgq.put(("codim", [],
                           "[错误] " + traceback.format_exc(limit=4)))

    def _codim_report_l1(self, system, cfg):
        """A3: 求平衡点 → 算 l1 → 输出报告文本"""
        from dynanasys import normalform as _nf
        from dynanasys import floquet
        pname, pval, guess = cfg["pname"], cfg["pval"], cfg["guess"]
        P = [system.params[p] for p in system.param_names]
        P[system.param_names.index(pname)] = float(pval)
        f, jac = floquet.system_fjac(system, P)
        x0 = _nf.find_equilibrium(f, jac, guess)
        if x0 is None:
            raise ValueError("牛顿法未收敛到平衡点，请调整『平衡点初值』后重试")
        f0 = np.asarray(f(0.0, x0), dtype=float)
        J = np.asarray(jac(0.0, x0), dtype=float)
        ev = np.linalg.eigvals(J)
        l1, crit = _nf.hopf_l1_from_system(system, x0, pname, pval)

        lines = ["=== A3 · Hopf 一阶 Lyapunov 系数 l1 (Kuznetsov 中心流形) ===",
                 f"系统: {system.dim} 维, 变量 {list(system.variables)}",
                 f"分岔参数: {pname} = {pval:g}", "-" * 56,
                 f"平衡点 x* = ({', '.join(f'{v:.8g}' for v in x0)})",
                 f"残差 ||f(x*)||∞ = {np.linalg.norm(f0, np.inf):.3e}",
                 f"Jacobian 特征值: " +
                 ", ".join(f"{v.real:+.6f}{v.imag:+.6f}j" for v in ev),
                 "-" * 56]
        if l1 is None:
            lines += ["l1 = None",
                      "该点不存在纯虚特征值对（或 <p,q> 退化），不是 Hopf 点。"]
        else:
            tag = "超临界（稳定极限环）" if crit == "supercritical" \
                else "亚临界（不稳定极限环）"
            lines += [f"l1 = {l1:+.8f}", f"临界性: {tag}",
                      "-" * 56,
                      "注: l1 依赖右特征向量的归一化, 此处采用 Kuznetsov 约定",
                      "    <q,q>=1; l1 的**符号**与临界性对应, 量值随归一化变化。"]
        return "\n".join(lines)

    def _codim_run_scan(self, system, cfg):
        """A4: 双参数网格扫描 → 报告文本 + 分类图/l1 图"""
        from dynanasys import codim2 as _cd2
        p1, p2 = cfg["p1"], cfg["p2"]
        scan = _cd2.scan_codim2(system, p1, p2, cfg["r1"], cfg["r2"], cfg["guess"])
        txt = _cd2.report(scan)
        figs = self._codim_scan_figs(scan)
        return txt, figs

    def _codim_scan_figs(self, scan):
        """把扫描结果画成两张图: 分类图 + l1 / 折叠系数图

        用 dynanasys.plotting 的 Figure(非 pyplot), 与本项目其余绘图一致,
        可在后台线程安全创建, 之后由 TkAgg 画布挂到界面。
        """
        from matplotlib.colors import ListedColormap, BoundaryNorm
        p1v = np.asarray(scan["p1_vals"], float)
        p2v = np.asarray(scan["p2_vals"], float)
        cls = np.asarray(scan["cls"], dtype=object)
        codes = np.full(cls.shape, np.nan)
        code_map = {"none": 0, "eq": 1, "fold": 2, "bt": 3, "hopf": 4}
        for i in range(cls.shape[0]):
            for j in range(cls.shape[1]):
                codes[i, j] = code_map.get(str(cls[i, j]), 0)
        grid_ok = p1v.size >= 2 and p2v.size >= 2

        def axes_label(ax, title):
            ax.set_xlabel(rf"Parameter ${scan['p1']}$")
            ax.set_ylabel(rf"Parameter ${scan['p2']}$")
            ax.set_title(title, fontsize=11)

        figs = []
        # --- 图1: 余维-1 分类图 ---
        fig, ax = plotting.new_fig()
        cmap = ListedColormap(["#e0e0e0", "#ffffff", "#1f77b4", "#9467bd", "#2ca02c"])
        norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], cmap.N)
        if grid_ok:
            ax.pcolormesh(p1v, p2v, np.ma.masked_invalid(codes),
                          cmap=cmap, norm=norm, shading="nearest")
        axes_label(ax, "Codim-1 classification map")
        ax.plot([], [], "s", color="#e0e0e0", label="no equilibrium")
        ax.plot([], [], "s", color="#ffffff", label="regular (eq)")
        ax.plot([], [], "s", color="#1f77b4", label="fold")
        ax.plot([], [], "s", color="#9467bd", label="Takens-Bogdanov")
        ax.plot([], [], "s", color="#2ca02c", label="Hopf")
        for cand, mk, lb in ((scan["cusp"], "o", "cusp"),
                             (scan["bt"], "s", "BT"),
                             (scan["gh"], "^", "generalized Hopf")):
            if len(cand):
                ax.scatter([c[0] for c in cand], [c[1] for c in cand],
                           s=70, facecolors="none", edgecolors="#d62728",
                           marker=mk, linewidths=1.6, label=lb, zorder=5)
        plotting.top_legend(ax, ncol=3, fontsize=7)
        figs.append(("余维-2 分类图", fig))

        # --- 图2: l1 / 折叠系数 ---
        l1g = np.asarray(scan["l1"], float)
        ag = np.asarray(scan["a"], float)
        Z = np.where(np.isfinite(l1g), l1g, ag)
        fig2, ax2 = plotting.new_fig()
        if grid_ok and np.any(np.isfinite(Z)):
            v = float(np.nanmax(np.abs(Z[np.isfinite(Z)]))) or 1.0
            im = ax2.pcolormesh(p1v, p2v, np.ma.masked_invalid(Z),
                                cmap="RdBu_r", vmin=-v, vmax=v, shading="nearest")
            fig2.colorbar(im, ax=ax2, fraction=0.046, pad=0.04,
                          label=r"$l_1$ (Hopf)  /  fold coeff $a$")
        else:
            ax2.text(0.5, 0.5, "no Hopf / fold point in this grid",
                     ha="center", va="center", transform=ax2.transAxes)
        axes_label(ax2, r"$l_1$ (Hopf)  /  fold coefficient $a$")
        figs.append(("余维-2 l1 / 折叠系数图", fig2))
        return figs


    # ------------------------------------------------------------------
    # A2 · 随机分岔 P / D-bifurcation（GUI 接线）
    # ------------------------------------------------------------------
    def on_a2_run(self):
        """A2 随机分岔：解析系统后启后台线程（D / P 两种模式）。"""
        if not self._require_idle():
            return
        system = self.on_parse()
        if system is None:
            return
        try:
            mode = self.a2_mode_var.get()
            pname = self.a2_param_cb.get().strip()
            if not pname or pname not in system.params:
                raise ValueError("请先在『建模』页解析系统并选择分岔参数")
            lo, hi = self._cont_parse_range(self.a2_range_var.get())
            ic_txt = self.a2_ic_var.get().strip()
            ic = self._codim_parse_guess(ic_txt, system.dim) if ic_txt \
                else [0.0] * system.dim
            n = int(round(float(self.a2_n_var.get())))
            if n < 2:
                raise ValueError("扫描点数 N 至少为 2")
            if n > 200:
                raise ValueError("扫描点数 N 过大(>200)，耗时过长")
            tt = float(self.a2_tt_var.get())
            tw = float(self.a2_tw_var.get())
            dt = float(self.a2_dt_var.get())
            if not (dt > 0):
                raise ValueError("dt 必须为正")
            if mode == "D":
                cfg = {"mode": "D", "param": pname, "lo": lo, "hi": hi,
                       "ic": ic, "n_scan": n, "t_trans": tt,
                       "t_win": tw, "dt": dt}
            else:
                stat = self.a2_stat_var.get()
                rec = self.a2_rec_var.get().strip()
                try:
                    rv = int(rec) if str(rec).lstrip("-").isdigit() \
                        else system.variables.index(rec)
                except ValueError:
                    # ⚠️ 原来这里静默取 rv=0 ⇒ 统计了**另一个**变量,
                    #    结论是错的但界面显示"完成"。上层已有
                    #    `except ValueError → 弹窗`, 抛出来让用户看到。
                    raise ValueError(
                        f"记录变量 {rec!r} 不在系统变量 "
                        f"{list(system.variables)} 中")
                nmc = int(round(float(self.a2_nmc_var.get())))
                if nmc < 100:
                    raise ValueError("P·MC 数至少为 100")
                if nmc > 20000:
                    raise ValueError("P·MC 数过大(>20000)")
                thr = float(self.a2_thr_var.get())
                cfg = {"mode": "P", "param": pname, "lo": lo, "hi": hi,
                       "ic": ic, "stat": stat, "record_var": rv, "n": n,
                       "n_mc": nmc, "t_trans": tt, "t_win": tw, "dt": dt,
                       "bimodal_thresh": thr}
        except ValueError as exc:
            messagebox.showwarning("A2 随机分岔", str(exc))
            return

        self._set_running(True)
        self.a2_run_btn.configure(state=tk.DISABLED)
        self._log("=" * 60)
        self._log(f"[A2 随机分岔] 模式={mode}，扫描 {pname} ∈ "
                  f"[{lo:g},{hi:g}] …")
        self.worker = threading.Thread(target=self._run_a2,
                                       args=(system, cfg), daemon=True)
        self.worker.start()

    def _run_a2(self, system, cfg):
        """后台线程: 调用 sbifur 引擎，结果回传 msgq（复用 codim 显示通道）。"""
        try:
            from dynanasys import sbifur as _sb
            if cfg["mode"] == "D":
                res = _sb.D_bifurcation(
                    system, cfg["param"], cfg["lo"], cfg["hi"], ic=cfg["ic"],
                    n_scan=cfg["n_scan"], t_trans=cfg["t_trans"],
                    t_win=cfg["t_win"], dt=cfg["dt"])
                txt = _sb.format_report(system, d_res=res)
                figs = self._a2_d_figs(res)
            else:
                res = _sb.P_bifurcation(
                    system, cfg["param"], cfg["lo"], cfg["hi"], n=cfg["n"],
                    stat=cfg["stat"], ic=cfg["ic"], n_mc=cfg["n_mc"],
                    t_trans=cfg["t_trans"], t_win=cfg["t_win"],
                    dt=cfg["dt"], record_var=cfg["record_var"],
                    bimodal_thresh=cfg["bimodal_thresh"])
                txt = _sb.format_report(system, p_res=res)
                figs = self._a2_p_figs(res, cfg["bimodal_thresh"])
            self.msgq.put(("codim", figs, txt))
        except ValueError as exc:
            self.msgq.put(("codim", [], f"[错误] {exc}"))
        except Exception as exc:
            import traceback
            self.msgq.put(("codim", [],
                           "[错误] " + traceback.format_exc(limit=4)))

    def _a2_d_figs(self, res):
        """A2 D-bifurcation: λ₁ 扫描曲线 + 变号区间/根标注。"""
        p = np.asarray(res["scan_p"], float)
        lam = np.asarray(res["scan_lam"], float)
        fig, ax = plotting.new_fig()
        ax.axhline(0.0, color="#888888", lw=0.8)
        ax.plot(p, lam, "-o", ms=3, color="#1f77b4",
                label=r"$\lambda_1(p)$")
        if res["found"] and res["bracket"] is not None:
            b = res["bracket"]
            ax.axvspan(b[0], b[1], color="#ffd54f", alpha=0.35,
                       label="变号区间")
            if res["p_star"] is not None:
                ax.axvline(res["p_star"], color="#d62728", ls="--", lw=1.2,
                           label=f"$p^*={res['p_star']:.4g}$")
        ax.set_xlabel(rf"Parameter ${res['param']}$")
        ax.set_ylabel(r"$\lambda_1$")
        ax.set_title(r"A2 · D-bifurcation ($\lambda_1$ vs $p$)", fontsize=11)
        plotting.top_legend(ax, ncol=3, fontsize=8)
        return [("A2 D-bifurcation λ₁", fig)]

    def _a2_p_figs(self, res, thr):
        """A2 P-bifurcation: 不变测度统计量曲线 + 阈值/候选标注。"""
        p = np.asarray(res["p"], float)
        s = np.asarray(res["stat_vals"], float)
        stat = res["stat"]
        fig, ax = plotting.new_fig()
        ax.plot(p, s, "-o", ms=3, color="#2ca02c",
                label=f"{stat}({res['record']})")
        if stat == "bimodal":
            ax.axhline(thr, color="#d62728", ls="--", lw=1.0,
                       label="双峰阈值")
        for c in res.get("candidates", []):
            ax.axvline(float(c), color="#d62728", lw=1.0)
        ax.set_xlabel(rf"Parameter ${res['param']}$")
        ax.set_ylabel(stat)
        ax.set_title("A2 · P-bifurcation (invariant measure statistic)",
                     fontsize=11)
        plotting.top_legend(ax, ncol=3, fontsize=8)
        return [("A2 P-bifurcation", fig)]


    # ------------------------------------------------------------------
    # A1 · FDE 严格延续（伪弧长延拓 + α 分岔定位）
    # ------------------------------------------------------------------
    def _cont_parse_range(self, s, tag="参数范围"):
        """解析『起点,终点』；返回 (float, float) 或 raise ValueError"""
        parts = [p.strip() for p in str(s).replace(";", ",").split(",")]
        parts = [p for p in parts if p]
        if len(parts) != 2:
            raise ValueError(f"{tag} 格式应为『起点,终点』，例如 0,6")
        try:
            a, b = float(parts[0]), float(parts[1])
        except ValueError:
            raise ValueError(f"{tag} 含非法数值: '{s}'")
        if not (np.isfinite(a) and np.isfinite(b)):
            raise ValueError(f"{tag} 必须有限")
        return a, b

    def on_cont_run(self):
        """A1 FDE 严格延续：解析系统后启后台线程"""
        if not self._require_idle():
            return
        system = self.on_parse()
        if system is None:
            return
        try:
            pname = self.cont_p_var.get().strip()
            if pname not in system.params:
                raise ValueError("请先在『建模』页解析系统并选择延续参数")
            mu_start, mu_end = self._cont_parse_range(self.cont_r_var.get())
            guess = self._codim_parse_guess(self.cont_guess_var.get(), system.dim)
            ds_txt = self.cont_ds_var.get().strip() or "0.05"
            try:
                ds0 = float(ds_txt)
            except ValueError:
                raise ValueError(f"弧长步长 ds 含非法数值: '{ds_txt}'")
            if not (ds0 > 0):
                raise ValueError("弧长步长 ds 必须为正")
            if ds0 > 0.5:
                raise ValueError("弧长步长 ds 过大(>0.5)，建议 0.01~0.1")
            # 最大弧长步长 ds_max(留空 = 不限): 延拓时步长每步放大 1.6 倍,
            # 不设上限时点数很少(十几点), α*(μ) 曲线会有明显折线感;
            # 设一个上限(如 0.001)可拿到数百点, 曲线光滑。
            dsmax_txt = self.cont_dsmax_var.get().strip()
            ds_max = None
            if dsmax_txt:
                try:
                    ds_max = float(dsmax_txt)
                except ValueError:
                    raise ValueError(f"最大步长 ds_max 含非法数值: '{dsmax_txt}'")
                if not (ds_max > 0):
                    raise ValueError("最大步长 ds_max 必须为正")
                if ds_max > ds0:
                    raise ValueError(
                        f"最大步长 ds_max({ds_max:g}) 不应大于弧长步长 ds({ds0:g})")
            a_txt = self.cont_alpha_var.get().strip()
            alpha = None
            if a_txt:
                try:
                    alpha = float(a_txt)
                except ValueError:
                    raise ValueError(f"阶数 α 含非法数值: '{a_txt}'")
                if not (0.0 < alpha <= 1.5):
                    raise ValueError("阶数 α 应在 (0, 1.5] 内")
            cfg = {"kind": "cont", "pname": pname,
                   "mu_start": mu_start, "mu_end": mu_end,
                   "guess": guess, "ds0": ds0, "ds_max": ds_max,
                   "alpha": alpha}
        except ValueError as exc:
            messagebox.showwarning("FDE 严格延续", str(exc))
            return

        self.token = CancelToken()          # 供顶部『停止』按钮中止延拓
        cfg["token"] = self.token
        self._set_running(True)
        self.cont_run_btn.configure(state=tk.DISABLED)
        self._log("=" * 60)
        self._log(f"[A1 延拓] {pname} ∈ [{mu_start:g}, {mu_end:g}] …")
        self.worker = threading.Thread(target=self._run_cont,
                                       args=(system, cfg), daemon=True)
        self.worker.start()

    def _run_cont(self, system, cfg):
        """后台线程: A1 伪弧长延拓 + 分岔点定位"""
        try:
            from dynanasys import fdecont as _fc
            token = cfg.get("token")
            res = _fc.continue_branch(
                system, cfg["pname"], cfg["mu_start"], cfg["mu_end"],
                cfg["guess"], alpha=cfg["alpha"], ds0=cfg["ds0"],
                ds_max=cfg.get("ds_max") or 0.5,
                max_points=3000,
                should_stop=(lambda: bool(token.cancelled)) if token else None)
            txt = _fc.report(res, system)
            figs = _fc.branch_figures(res)
            self.msgq.put(("codim", figs, txt))
        except ValueError as exc:
            self.msgq.put(("codim", [], f"[错误] {exc}"))
        except Exception as exc:
            import traceback
            self.msgq.put(("codim", [],
                           "[错误] " + traceback.format_exc(limit=4)))

    def _build_homoclinic_tab(self, nb):
        """同宿 / 异宿轨检测页签 (Tier B)。

        B7（已实现）：沿不稳定流形外推 + 最小距离比判据, 检测同宿/异宿轨。
        B5（已实现, 4.0 专属）：DDE 时滞模块 —— 规格解析 / 特征根计数 /
            方法步积分 / 平衡点延拓 + 时滞 Hopf 定位。
        B6（已实现, 4.0 专属）：PDE-lite 线法 —— 空间有限差分降维,
            复用积分 / 牛顿 / 延拓内核。
        B8（已实现）：见「复杂性分析」页。
        """
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="同宿 / 异宿轨检测")

        ttk.Label(
            f,
            text="B7 同宿 / 异宿轨检测：先求系统全部不动点并分类, 对每个**鞍点**"
                 "沿不稳定流形方向外推多级 eps, 观察轨道是否流回鞍点附近。"
                 "判据 q = 轨道到鞍点的最小距离 / eps；存在 eps 使 q 显著小于 1 "
                 "即判为同宿轨（两端同一鞍点）或异宿轨（两端不同鞍点）。",
            foreground="#555", justify=tk.LEFT, wraplength=620
        ).pack(anchor=tk.W, pady=(0, 8))

        card = ttk.LabelFrame(f, text="B7 · 同宿 / 异宿轨检测（全版本 · 已实现）")
        card.pack(fill=tk.X, pady=(0, 6))
        self.hc_tmax_var = tk.StringVar(value="3000")
        self.hc_eps_var = tk.StringVar(value="1e-3,1e-4,1e-5,1e-6,1e-7,1e-8")
        self.hc_tol_var = tk.StringVar(value="0.2")
        row = ttk.Frame(card)
        row.pack(anchor=tk.W, padx=6, pady=6)
        ttk.Label(row, text="积分时长 T_max:").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self.hc_tmax_var, width=9).pack(
            side=tk.LEFT, padx=(2, 12))
        ttk.Label(row, text="外推 eps 序列:").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self.hc_eps_var, width=26).pack(
            side=tk.LEFT, padx=(2, 12))
        ttk.Label(row, text="判据阈值 q<:").pack(side=tk.LEFT)
        ttk.Entry(row, textvariable=self.hc_tol_var, width=7).pack(
            side=tk.LEFT, padx=(2, 12))
        self.hc_run_btn = ttk.Button(row, text="开始检测", width=11,
                                     command=self.on_homoclinic_run)
        self.hc_run_btn.pack(side=tk.LEFT, padx=(4, 0))
        ttk.Label(card, text="提示：eps 序列用逗号分隔, 从大到小；"
                            "T_max 越大越能看清贴近鞍点的过程。",
                  foreground="#888").pack(anchor=tk.W, padx=6, pady=(0, 6))

        wrap = ttk.Frame(f)
        wrap.pack(fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(wrap, orient=tk.VERTICAL)
        self.hc_result = tk.Text(wrap, height=18, wrap=tk.NONE,
                                 font=("Consolas", 10), yscrollcommand=sb.set)
        sb.configure(command=self.hc_result.yview)
        self.hc_result.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.hc_result.configure(state=tk.DISABLED)

        road_wrap = ttk.Frame(f)
        road_wrap.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        rcanvas = tk.Canvas(road_wrap, highlightthickness=0)
        rsb = ttk.Scrollbar(road_wrap, orient=tk.VERTICAL,
                            command=rcanvas.yview)
        rinner = ttk.Frame(rcanvas)
        riid = rcanvas.create_window((0, 0), window=rinner, anchor=tk.NW)
        rinner.bind("<Configure>",
                    lambda _e: rcanvas.configure(
                        scrollregion=rcanvas.bbox("all")))
        rcanvas.bind("<Configure>",
                     lambda e: rcanvas.itemconfigure(riid, width=e.width))
        rcanvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        rsb.pack(side=tk.RIGHT, fill=tk.Y)
        rinner.bind("<MouseWheel>",
                    lambda e: rcanvas.yview_scroll(-1 * (e.delta // 120),
                                                   "units"))

        # ===== B5 · DDE 时滞模块(dynsys13 4.0 专属) =====
        b5 = ttk.LabelFrame(rinner, text="B5 · DDE 时滞模块"
                                        "（dynsys13 4.0 专属 · 已实现）")
        b5.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(b5, text="规格（~ 表示时滞量, 全系统共用 tau 行）:",
                  foreground="#555").pack(anchor=tk.W, padx=6, pady=(4, 0))
        self.dde_spec = tk.Text(b5, height=6, wrap=tk.NONE,
                                font=("Consolas", 9))
        self.dde_spec.insert("1.0", DDE_EXAMPLE)
        self.dde_spec.pack(fill=tk.X, padx=6, pady=(2, 4))
        row = ttk.Frame(b5)
        row.pack(fill=tk.X, padx=6, pady=2)
        ttk.Label(row, text="延拓参数:").pack(side=tk.LEFT)
        self.dde_pname_var = tk.StringVar(value="r")
        ttk.Entry(row, textvariable=self.dde_pname_var,
                  width=7).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(row, text="μ 起点/终点:").pack(side=tk.LEFT)
        self.dde_mu0_var = tk.StringVar(value="0.5")
        self.dde_mu1_var = tk.StringVar(value="3.0")
        ttk.Entry(row, textvariable=self.dde_mu0_var,
                  width=7).pack(side=tk.LEFT, padx=(2, 2))
        ttk.Entry(row, textvariable=self.dde_mu1_var,
                  width=7).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(row, text="步长 ds0:").pack(side=tk.LEFT)
        self.dde_ds_var = tk.StringVar(value="0.05")
        ttk.Entry(row, textvariable=self.dde_ds_var,
                  width=6).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(row, text="平衡点初值:").pack(side=tk.LEFT)
        self.dde_guess_var = tk.StringVar(value="1.0")
        ttk.Entry(row, textvariable=self.dde_guess_var,
                  width=10).pack(side=tk.LEFT, padx=(2, 0))
        row2 = ttk.Frame(b5)
        row2.pack(fill=tk.X, padx=6, pady=2)
        ttk.Label(row2, text="积分时长 T:").pack(side=tk.LEFT)
        self.dde_tend_var = tk.StringVar(value="50")
        ttk.Entry(row2, textvariable=self.dde_tend_var,
                  width=7).pack(side=tk.LEFT, padx=(2, 12))
        ttk.Label(row2, text="步长 h(≤τ/10 自动限制):").pack(side=tk.LEFT)
        self.dde_h_var = tk.StringVar(value="0.01")
        ttk.Entry(row2, textvariable=self.dde_h_var,
                  width=7).pack(side=tk.LEFT, padx=(2, 12))
        self.dde_cont_btn = ttk.Button(row2, text="平衡点延拓", width=11,
                                       command=self.on_dde_cont)
        self.dde_cont_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.dde_int_btn = ttk.Button(row2, text="时滞积分", width=11,
                                      command=self.on_dde_integrate)
        self.dde_int_btn.pack(side=tk.LEFT, padx=4)
        self.dde_roots_btn = ttk.Button(row2, text="特征根 / 稳定性",
                                        width=14, command=self.on_dde_roots)
        self.dde_roots_btn.pack(side=tk.LEFT, padx=4)
        ttk.Label(b5, text="时滞 Hopf 在 (μ, ω) 上牛顿定位; ω≈0 的穿越是"
                           "稳态分岔(折点/分支点), 不计 Hopf; "
                           "积分初值留空则用规格里的 x(0) 历史值。",
                  foreground="#888").pack(anchor=tk.W, padx=6, pady=(0, 4))
        dwrap = ttk.Frame(b5)
        dwrap.pack(fill=tk.X, padx=6, pady=(0, 6))
        dsb = ttk.Scrollbar(dwrap, orient=tk.VERTICAL)
        self.dde_result = tk.Text(dwrap, height=11, wrap=tk.NONE,
                                  font=("Consolas", 9), yscrollcommand=dsb.set)
        dsb.configure(command=self.dde_result.yview)
        self.dde_result.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        dsb.pack(side=tk.RIGHT, fill=tk.Y)
        self.dde_result.configure(state=tk.DISABLED)

        # ===== B6 · PDE-lite 线法(dynsys13 4.0 专属) =====
        b6 = ttk.LabelFrame(rinner, text="B6 · PDE-lite（线法）"
                                        "（dynsys13 4.0 专属 · 已实现）")
        b6.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(b6, text="规格（空间区间 / 网格 N / 边界条件 / 参数 / "
                           "初值 / 方程）:",
                  foreground="#555").pack(anchor=tk.W, padx=6, pady=(4, 0))
        self.pde_spec = tk.Text(b6, height=8, wrap=tk.NONE,
                                font=("Consolas", 9))
        self.pde_spec.insert("1.0", PDE_EXAMPLE)
        self.pde_spec.pack(fill=tk.X, padx=6, pady=(2, 4))
        prow = ttk.Frame(b6)
        prow.pack(fill=tk.X, padx=6, pady=2)
        ttk.Label(prow, text="延拓参数:").pack(side=tk.LEFT)
        self.pde_pname_var = tk.StringVar(value="r")
        ttk.Entry(prow, textvariable=self.pde_pname_var,
                  width=7).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(prow, text="μ 起点/终点:").pack(side=tk.LEFT)
        self.pde_mu0_var = tk.StringVar(value="0.2")
        self.pde_mu1_var = tk.StringVar(value="2.0")
        ttk.Entry(prow, textvariable=self.pde_mu0_var,
                  width=7).pack(side=tk.LEFT, padx=(2, 2))
        ttk.Entry(prow, textvariable=self.pde_mu1_var,
                  width=7).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(prow, text="步长 ds0:").pack(side=tk.LEFT)
        self.pde_ds_var = tk.StringVar(value="0.05")
        ttk.Entry(prow, textvariable=self.pde_ds_var,
                  width=6).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Label(prow, text="积分时长 T:").pack(side=tk.LEFT)
        self.pde_tend_var = tk.StringVar(value="20")
        ttk.Entry(prow, textvariable=self.pde_tend_var,
                  width=7).pack(side=tk.LEFT, padx=(2, 0))
        prow2 = ttk.Frame(b6)
        prow2.pack(fill=tk.X, padx=6, pady=2)
        self.pde_eq_btn = ttk.Button(prow2, text="平衡点 / 稳定性",
                                     width=15, command=self.on_pde_eq)
        self.pde_eq_btn.pack(side=tk.LEFT, padx=(0, 4))
        self.pde_cont_btn = ttk.Button(prow2, text="分支延拓", width=11,
                                       command=self.on_pde_cont)
        self.pde_cont_btn.pack(side=tk.LEFT, padx=4)
        self.pde_ts_btn = ttk.Button(prow2, text="时间序列", width=11,
                                     command=self.on_pde_ts)
        self.pde_ts_btn.pack(side=tk.LEFT, padx=4)
        ttk.Label(b6, text="时间序列步长按显式稳定界自动取 0.35·h²/D; "
                           "延拓从平凡分支(零剖面)出发, 折点/分支点在离散层"
                           "判定, 随 N 增大收敛到真 PDE 分岔参数。",
                  foreground="#888").pack(anchor=tk.W, padx=6, pady=(0, 4))
        pwrap = ttk.Frame(b6)
        pwrap.pack(fill=tk.X, padx=6, pady=(0, 6))
        psb = ttk.Scrollbar(pwrap, orient=tk.VERTICAL)
        self.pde_result = tk.Text(pwrap, height=11, wrap=tk.NONE,
                                  font=("Consolas", 9), yscrollcommand=psb.set)
        psb.configure(command=self.pde_result.yview)
        self.pde_result.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        psb.pack(side=tk.RIGHT, fill=tk.Y)
        self.pde_result.configure(state=tk.DISABLED)

        # ---- 其余项状态(仅剩 B8, 已实现) ----
        road = ttk.LabelFrame(rinner, text="其余项状态")
        road.pack(fill=tk.X, pady=(0, 6))
        r = ttk.Frame(road)
        r.pack(fill=tk.X, padx=6, pady=2)
        ttk.Label(r, text="B8 · 混沌量化补强 — 0–1 混沌检验、关联维、"
                          "替代数据检验（信息论族与拓扑熵见『复杂性分析』页）。",
                  foreground="#333", justify=tk.LEFT,
                  wraplength=520).pack(anchor=tk.W)
        rr = ttk.Frame(r)
        rr.pack(anchor=tk.W)
        ttk.Label(rr, text="宿主: ", foreground="#666").pack(side=tk.LEFT)
        ttk.Label(rr, text="全版本", foreground="#1565c0").pack(side=tk.LEFT)
        ttk.Label(rr, text="    状态: ", foreground="#666").pack(side=tk.LEFT)
        ttk.Label(rr, text="已实现 · 见『复杂性分析』页",
                  foreground="#1b5e20").pack(side=tk.LEFT)

    # ------------------------------------------------------------------
    # B7 同宿 / 异宿轨检测
    # ------------------------------------------------------------------
    def _set_hc_result(self, txt):
        self.hc_result.configure(state=tk.NORMAL)
        self.hc_result.delete("1.0", tk.END)
        self.hc_result.insert("1.0", txt)
        self.hc_result.configure(state=tk.DISABLED)

    def on_homoclinic_run(self):
        """B7 同宿/异宿轨检测：解析系统后启后台线程"""
        if not self._require_idle():
            return
        system = self.on_parse()
        if system is None:
            return
        try:
            t_max = float(self.hc_tmax_var.get().strip() or "3000")
            tol = float(self.hc_tol_var.get().strip() or "0.2")
            eps_list = [float(s) for s in
                        self.hc_eps_var.get().replace(";", ",").split(",")
                        if s.strip()]
            if not eps_list:
                raise ValueError("eps 序列不能为空")
            if any(e <= 0 for e in eps_list):
                raise ValueError("eps 必须为正数")
            if tol <= 0:
                raise ValueError("判据阈值必须为正")
        except ValueError as exc:
            messagebox.showwarning("同宿 / 异宿轨检测", str(exc))
            return
        cfg = {"t_max": t_max, "tol": tol, "eps": eps_list,
               "n": system.dim}
        self._set_running(True)
        self.hc_run_btn.configure(state=tk.DISABLED)
        self._log("=" * 60)
        self._log("[同宿/异宿轨检测] 开始探测 …")
        self.worker = threading.Thread(target=self._run_homoclinic,
                                       args=(system, cfg), daemon=True)
        self.worker.start()

    def _run_homoclinic(self, system, cfg):
        """后台线程：B7 检测"""
        try:
            from dynanasys import homoclinic as _hc
            from dynanasys import floquet
            f, jac = floquet.system_fjac(system)
            # 不动点初值: 用初值与原点作种子
            seeds = [np.zeros(system.dim)]
            try:
                for ic in self._get_ic_list()[:3]:
                    seeds.append(np.asarray(ic, float))
            except Exception:
                pass
            recs, saddles, eqs = _hc.detect_connections(
                f, jac, seeds, eps_list=cfg["eps"], t_max=cfg["t_max"],
                tol_ratio=cfg["tol"])
            txt = _hc.format_report(recs, saddles, eqs, tol_ratio=cfg["tol"])
            self.msgq.put(("homoclinic", [], txt))
        except Exception as exc:
            import traceback
            self.msgq.put(("homoclinic", [],
                           "[错误] " + traceback.format_exc(limit=4)))

    # ==================================================================
    # B5 · DDE 时滞模块（dynsys13 4.0 专属）
    # ==================================================================
    def _set_dde_result(self, txt):
        self.dde_result.configure(state=tk.NORMAL)
        self.dde_result.delete("1.0", tk.END)
        self.dde_result.insert("1.0", txt)
        self.dde_result.configure(state=tk.DISABLED)

    def _read_dde_sys(self):
        """解析 B5 规格文本框; 失败弹警告并返回 None"""
        from dynanasys import dde as _dde
        try:
            return _dde.DDESystem(text=self.dde_spec.get("1.0", tk.END))
        except EquationParseError as exc:
            messagebox.showwarning("B5 · DDE", f"规格解析失败: {exc}")
            return None

    def _dde_common(self):
        """读取并校验延拓共用输入; 返回 (sys, cfg) 或 None"""
        sys_dde = self._read_dde_sys()
        if sys_dde is None:
            return None
        pname = self.dde_pname_var.get().strip()
        if pname not in sys_dde.eq_system.param_names:
            messagebox.showwarning(
                "B5 · DDE",
                f"参数 '{pname}' 不在参数表 {sys_dde.eq_system.param_names}")
            return None
        try:
            mu0 = float(self.dde_mu0_var.get())
            mu1 = float(self.dde_mu1_var.get())
            ds0 = float(self.dde_ds_var.get() or "0.05")
        except ValueError as exc:
            messagebox.showwarning("B5 · DDE", f"数值格式错: {exc}")
            return None
        if ds0 <= 0:
            messagebox.showwarning("B5 · DDE", "步长 ds0 必须为正")
            return None
        guess = [float(s) for s in
                 self.dde_guess_var.get().replace(";", ",").split(",")
                 if s.strip()]
        if not guess:
            guess = [sys_dde.hist[v] for v in sys_dde.variables]
        if len(guess) != sys_dde.dim:
            messagebox.showwarning(
                "B5 · DDE",
                f"初值个数({len(guess)})与系统维度({sys_dde.dim})不符")
            return None
        return sys_dde, {"pname": pname, "mu0": mu0, "mu1": mu1,
                         "ds0": ds0, "guess": guess}

    def _start_panel_run(self, btns, log_head):
        """B5/B6 面板共用的起跑动作: 建 token, 禁按钮, 进度归零"""
        self.token = CancelToken()
        self._set_running(True)
        for b in btns:
            btn = getattr(self, b, None)
            if btn is not None:
                btn.configure(state=tk.DISABLED)
        self.prog["value"] = 0
        self.prog_lbl.configure(text="计算中…")
        self._log(log_head)

    def on_dde_cont(self):
        """B5 平衡点分支延拓(复用 A1 伪弧长延拓器 + 时滞 Hopf 后处理)"""
        if not self._require_idle():
            return
        got = self._dde_common()
        if got is None:
            return
        sys_dde, cfg = got
        self._start_panel_run(
            ("dde_cont_btn", "dde_int_btn", "dde_roots_btn"),
            f"[B5 DDE] 延拓 {cfg['pname']} ∈ "
            f"[{cfg['mu0']:g}, {cfg['mu1']:g}], τ = {sys_dde.tau:g} …")
        self.worker = threading.Thread(target=self._run_dde_cont,
                                       args=(sys_dde, cfg), daemon=True)
        self.worker.start()

    def _run_dde_cont(self, sys_dde, cfg):
        try:
            from dynanasys import dde as _dde
            res = _dde.continue_dde(
                sys_dde, cfg["pname"], cfg["mu0"], cfg["mu1"],
                cfg["guess"], ds0=cfg["ds0"],
                should_stop=(lambda: bool(self.token.cancelled)))
            self.msgq.put(("dde", [], _dde.report(res, sys_dde)))
        except EquationParseError as exc:
            self.msgq.put(("dde", [], f"[错误] {exc}"))
        except Exception:
            import traceback
            self.msgq.put(("dde", [],
                           "[错误] " + traceback.format_exc(limit=4)))

    def on_dde_integrate(self):
        """B5 方法步积分(RK4 + 时滞项三次 Hermite 插值, 整体四阶)"""
        if not self._require_idle():
            return
        sys_dde = self._read_dde_sys()
        if sys_dde is None:
            return
        try:
            t_end = float(self.dde_tend_var.get() or "50")
            h = float(self.dde_h_var.get() or "0.01")
        except ValueError as exc:
            messagebox.showwarning("B5 · DDE", f"数值格式错: {exc}")
            return
        if t_end <= 0 or h <= 0:
            messagebox.showwarning("B5 · DDE", "T 与 h 必须为正")
            return
        h = min(h, sys_dde.tau / 10.0)      # 时滞采样须落在已算区间
        n_step = int(round(t_end / h))
        if n_step > 400000:
            messagebox.showwarning(
                "B5 · DDE",
                f"步数过多({n_step}): 请减小 T 或增大 h(当前 h = {h:g})")
            return
        guess = [float(s) for s in
                 self.dde_guess_var.get().replace(";", ",").split(",")
                 if s.strip()]
        x0 = guess if guess and len(guess) == sys_dde.dim else None
        cfg = {"t_end": t_end, "h": h, "x0": x0}
        self._start_panel_run(
            ("dde_cont_btn", "dde_int_btn", "dde_roots_btn"),
            f"[B5 DDE] 时滞积分 τ = {sys_dde.tau:g}, h = {h:g}, "
            f"T = {t_end:g} …")
        self.worker = threading.Thread(target=self._run_dde_integrate,
                                       args=(sys_dde, cfg), daemon=True)
        self.worker.start()

    def _run_dde_integrate(self, sys_dde, cfg):
        try:
            from dynanasys import dde as _dde
            ts, X = sys_dde.integrate(cfg["t_end"], x0=cfg["x0"],
                                      h=cfg["h"])
            X = np.atleast_2d(np.asarray(X, dtype=float))
            x0v = (np.asarray(cfg["x0"], float) if cfg["x0"] is not None
                   else np.asarray([sys_dde.hist[v]
                                    for v in sys_dde.variables], float))
            figs = _dde.dde_figures(ts, X, sys_dde.variables)
            head = (f"时滞积分: τ = {sys_dde.tau:g}, h = {cfg['h']:g}, "
                    f"T = {cfg['t_end']:g}, {len(ts)} 个网格点\n"
                    f"x(0) = "
                    + np.array2string(x0v, precision=6, suppress_small=True)
                    + "\nx(T) = "
                    + np.array2string(X[-1], precision=6,
                                      suppress_small=True))
            self.msgq.put(("dde", figs, head))
        except Exception:
            import traceback
            self.msgq.put(("dde", [],
                           "[错误] " + traceback.format_exc(limit=4)))

    def on_dde_roots(self):
        """B5 特征根表 + 稳定判据(闭合围线辐角原理, 计数精确)"""
        if not self._require_idle():
            return
        got = self._dde_common()
        if got is None:
            return
        sys_dde, cfg = got
        self._start_panel_run(
            ("dde_cont_btn", "dde_int_btn", "dde_roots_btn"),
            f"[B5 DDE] 特征根 / 稳定性(@ {cfg['pname']} = 规格值) …")
        self.worker = threading.Thread(target=self._run_dde_roots,
                                       args=(sys_dde, cfg), daemon=True)
        self.worker.start()

    def _run_dde_roots(self, sys_dde, cfg):
        try:
            from dynanasys import dde as _dde
            from dynanasys.normalform import find_equilibrium_at, \
                find_equilibrium
            from dynanasys import floquet
            names = sys_dde.eq_system.param_names
            x = np.asarray(cfg["guess"], float)
            ok = False
            if cfg["pname"] in names:
                xr, ok = find_equilibrium_at(
                    sys_dde.eq_system, cfg["pname"],
                    sys_dde.eq_system.params[cfg["pname"]], x)
                if ok:
                    x = np.asarray(xr, float)
            if not ok:
                P = [sys_dde.eq_system.params[p] for p in names]
                f, jac = floquet.system_fjac(sys_dde.eq_system, P)
                xr = find_equilibrium(f, jac, x)
                if xr is not None:
                    x, ok = np.asarray(xr, float), True
            txt = _dde.stability_report(sys_dde, x)
            head = ("平衡点(规格参数值下牛顿精解): "
                    + np.array2string(x, precision=8, suppress_small=True)
                    + ("  [已收敛]" if ok else "  [未收敛, 按给定初值计算]"))
            self.msgq.put(("dde", [], head + "\n\n" + txt))
        except Exception:
            import traceback
            self.msgq.put(("dde", [],
                           "[错误] " + traceback.format_exc(limit=4)))

    # ==================================================================
    # B6 · PDE-lite 线法（dynsys13 4.0 专属）
    # ==================================================================
    def _set_pde_result(self, txt):
        self.pde_result.configure(state=tk.NORMAL)
        self.pde_result.delete("1.0", tk.END)
        self.pde_result.insert("1.0", txt)
        self.pde_result.configure(state=tk.DISABLED)

    def _read_pde_sys(self):
        """解析 B6 规格文本框; 失败弹警告并返回 None"""
        from dynanasys import pdelite as _pl
        try:
            return _pl.MOLSystem(text=self.pde_spec.get("1.0", tk.END))
        except EquationParseError as exc:
            messagebox.showwarning("B6 · PDE-lite", f"规格解析失败: {exc}")
            return None

    def _pde_common(self):
        """读取并校验延拓共用输入; 返回 (sys, cfg) 或 None"""
        sys_pde = self._read_pde_sys()
        if sys_pde is None:
            return None
        pname = self.pde_pname_var.get().strip()
        if pname not in sys_pde.param_names:
            messagebox.showwarning(
                "B6 · PDE-lite",
                f"参数 '{pname}' 不在参数表 {sys_pde.param_names}")
            return None
        try:
            mu0 = float(self.pde_mu0_var.get())
            mu1 = float(self.pde_mu1_var.get())
            ds0 = float(self.pde_ds_var.get() or "0.05")
        except ValueError as exc:
            messagebox.showwarning("B6 · PDE-lite", f"数值格式错: {exc}")
            return None
        if ds0 <= 0:
            messagebox.showwarning("B6 · PDE-lite", "步长 ds0 必须为正")
            return None
        return sys_pde, {"pname": pname, "mu0": mu0, "mu1": mu1,
                         "ds0": ds0}

    @staticmethod
    def _pde_stable_dt(sys_pde):
        """显式 RK4 稳定步长: dt = 0.35·h²/D(D 取扩散类参数)"""
        names = [p for p in sys_pde.param_names
                 if p.strip().lower() in ("d", "nu", "kappa", "k", "diff",
                                          "diffusivity", "epsilon")]
        vals = [abs(float(sys_pde.params[p])) for p in names
                if p in sys_pde.params]
        if not vals:
            vals = [abs(float(v)) for v in sys_pde.params.values()] or [1.0]
        return 0.35 * sys_pde.h ** 2 / max(max(vals), 1e-12)

    def on_pde_eq(self):
        """B6 平衡点(阻尼牛顿 + PDE 流预热兜底) + 线法 Jacobian 稳定性"""
        if not self._require_idle():
            return
        sys_pde = self._read_pde_sys()
        if sys_pde is None:
            return
        self._start_panel_run(("pde_eq_btn", "pde_cont_btn", "pde_ts_btn"),
                              "[B6 PDE] 平衡点 / 稳定性 …")
        self.worker = threading.Thread(target=self._run_pde_eq,
                                       args=(sys_pde,), daemon=True)
        self.worker.start()

    def _run_pde_eq(self, sys_pde):
        try:
            from dynanasys import pdelite as _pl
            x = _pl.equilibrium_newton(sys_pde)
            if x is None:
                self.msgq.put(("pde", [],
                               "[未收敛] 阻尼牛顿 + PDE 流预热均未达到容差; "
                               "可尝试调整初值或参数"))
                return
            txt, _ev = _pl.equilibrium_report(sys_pde, x)
            prof = sys_pde.profile(x)[0]
            head = (f"平衡点(牛顿收敛, 残差 "
                    f"{float(np.abs(sys_pde.f(0.0, x)).max()):.2e})\n"
                    f"  剖面 min/max = {prof.min():.6g} / {prof.max():.6g}")
            self.msgq.put(("pde", [], head + "\n\n" + txt))
        except Exception:
            import traceback
            self.msgq.put(("pde", [],
                           "[错误] " + traceback.format_exc(limit=4)))

    def on_pde_cont(self):
        """B6 平凡分支延拓(直接用 A1 伪弧长延拓器)"""
        if not self._require_idle():
            return
        got = self._pde_common()
        if got is None:
            return
        sys_pde, cfg = got
        cfg["guess"] = np.zeros(sys_pde.dim)     # 平凡分支(零剖面)
        self._start_panel_run(
            ("pde_eq_btn", "pde_cont_btn", "pde_ts_btn"),
            f"[B6 PDE] 延拓 {cfg['pname']} ∈ "
            f"[{cfg['mu0']:g}, {cfg['mu1']:g}] …")
        self.worker = threading.Thread(target=self._run_pde_cont,
                                       args=(sys_pde, cfg), daemon=True)
        self.worker.start()

    def _run_pde_cont(self, sys_pde, cfg):
        try:
            from dynanasys import pdelite as _pl
            res = _pl.continue_branch(
                sys_pde, cfg["pname"], cfg["mu0"], cfg["mu1"],
                cfg["guess"], ds0=cfg["ds0"],
                should_stop=(lambda: bool(self.token.cancelled)))
            self.msgq.put(("pde", [], _pl.report(res)))
        except EquationParseError as exc:
            self.msgq.put(("pde", [], f"[错误] {exc}"))
        except Exception:
            import traceback
            self.msgq.put(("pde", [],
                           "[错误] " + traceback.format_exc(limit=4)))

    def on_pde_ts(self):
        """B6 时间序列(显式 RK4, 稳定步长自动取) + 剖面图"""
        if not self._require_idle():
            return
        sys_pde = self._read_pde_sys()
        if sys_pde is None:
            return
        try:
            t_end = float(self.pde_tend_var.get() or "20")
        except ValueError as exc:
            messagebox.showwarning("B6 · PDE-lite", f"数值格式错: {exc}")
            return
        if t_end <= 0:
            messagebox.showwarning("B6 · PDE-lite", "T 必须为正")
            return
        dt = self._pde_stable_dt(sys_pde)
        n_step = int(round(t_end / dt))
        if n_step > 300000:
            messagebox.showwarning(
                "B6 · PDE-lite",
                f"步数过多({n_step}, dt = {dt:g}): 请减小 T")
            return
        cfg = {"t_end": t_end, "dt": dt}
        self._start_panel_run(
            ("pde_eq_btn", "pde_cont_btn", "pde_ts_btn"),
            f"[B6 PDE] 时间序列 T = {t_end:g}, dt = {dt:g} …")
        self.worker = threading.Thread(target=self._run_pde_ts,
                                       args=(sys_pde, cfg), daemon=True)
        self.worker.start()

    def _run_pde_ts(self, sys_pde, cfg):
        try:
            from dynanasys import pdelite as _pl
            from dynanasys import engine as _eng
            ic = sys_pde.initial_state()
            ts, tr = _eng.simulate(sys_pde, ic, t_end=cfg["t_end"],
                                   n_points=600, dt=cfg["dt"])
            tr = np.asarray(tr)
            if tr.shape[0] != sys_pde.dim:      # 容错朝向
                tr = tr.T
            figs = _pl.figures(sys_pde, ts, tr, n_show=5)
            p0 = sys_pde.profile(ic)[0]
            p1 = sys_pde.profile(tr[:, -1])[0]
            head = (f"时间序列: T = {cfg['t_end']:g}, dt = {cfg['dt']:g}, "
                    f"{len(ts)} 个输出点\n"
                    f"  初值剖面 min/max = {p0.min():.6g} / {p0.max():.6g}\n"
                    f"  末态剖面 min/max = {p1.min():.6g} / {p1.max():.6g}")
            self.msgq.put(("pde", figs, head))
        except Exception:
            import traceback
            self.msgq.put(("pde", [],
                           "[错误] " + traceback.format_exc(limit=4)))

    # ==================================================================
    # v1.2: 「绘图设置」页签
    # ==================================================================
    # 守恒系统（混沌海 + KAM 岛屿 / 守恒性校验）
    # ==================================================================
    def _build_conservative_tab(self, nb):
        """守恒系统分析页签: 守恒性校验 + 混沌海 / KAM 岛屿渲染

        适用对象: 守恒/近守恒系统（散度 ≡ 0）。耗散系统无混沌海(只有奇怪吸引子)。
        核心: 在庞加莱截面铺 λ₁ 网格场, λ₁>0 → 混沌海, λ₁≈0 → KAM 岛屿;
              并做 ⟨∇·F⟩ ≈ 0 / Liouville Σλᵢ ≈ 0 守恒性校验。
        后端: dynanasys.conservative。
        """
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="守恒系统")

        ttk.Label(
            f,
            text="守恒系统分析: ① 守恒性校验 (⟨∇·F⟩≈0, Liouville Σλᵢ≈0) "
                 "+ 首次积分 H 解析探测; ② 混沌海 + KAM 岛屿 —— 截面 λ₁ 网格场, "
                 "λ₁>0 → 海, λ₁≈0 → 岛屿; ③ 庞加莱截面散点 (可选停留时间染色) "
                 "+ 返回映射。",
            foreground="#555", justify=tk.LEFT, wraplength=620
        ).pack(anchor=tk.W, pady=(0, 8))

        # 预设行：示例参数 regime（纯混沌海 / 海+KAM岛屿）—— 即"双参数预设"
        pre = ttk.LabelFrame(f, text="示例预设（混沌海 regime 切换）")
        pre.pack(fill=tk.X, pady=(0, 6))
        prow = ttk.Frame(pre)
        prow.pack(anchor=tk.W, padx=6, pady=4)
        ttk.Label(prow, text="预设:").pack(side=tk.LEFT)
        self.cons_preset_var = tk.StringVar(value="自定义（当前系统）")
        self.cons_preset_cb = ttk.Combobox(
            prow, textvariable=self.cons_preset_var, width=24,
            values=["自定义（当前系统）", "纯混沌海 a=0.5",
                    "近对角双分支细带 a≈0.4",
                    "海+KAM岛屿(细扫确认) a≈0.002"],
            state="readonly")
        self.cons_preset_cb.pack(side=tk.LEFT, padx=(2, 8))
        self.cons_preset_cb.bind(
            "<<ComboboxSelected>>", lambda e: self._cons_apply_preset())
        ttk.Label(prow, text="a 覆盖(留空=用系统):").pack(side=tk.LEFT)
        self.cons_a_override_var = tk.StringVar(value="")
        ttk.Entry(prow, textvariable=self.cons_a_override_var,
                  width=7).pack(side=tk.LEFT, padx=(2, 4))
        ttk.Label(prow, text="（选预设会自动填 a 与推荐范围/网格）",
                  foreground="#888").pack(side=tk.LEFT)

        card = ttk.LabelFrame(f, text="守恒系统 · 混沌海分析")
        card.pack(fill=tk.X, pady=(0, 6))

        # 行1: 截面平面
        row1 = ttk.Frame(card)
        row1.pack(anchor=tk.W, padx=6, pady=4)
        ttk.Label(row1, text="截面变量:").pack(side=tk.LEFT)
        self.cons_plane_var = tk.StringVar(value="z")
        ttk.Entry(row1, textvariable=self.cons_plane_var, width=6).pack(
            side=tk.LEFT, padx=(2, 10))
        ttk.Label(row1, text="截面位置:").pack(side=tk.LEFT)
        self.cons_plane_val_var = tk.StringVar(value="0.0")
        ttk.Entry(row1, textvariable=self.cons_plane_val_var, width=8).pack(
            side=tk.LEFT, padx=(2, 10))
        ttk.Label(row1, text="方向:").pack(side=tk.LEFT)
        self.cons_dir_var = tk.StringVar(value="up")
        ttk.Combobox(row1, textvariable=self.cons_dir_var,
                     values=["up", "down", "both"], width=6,
                     state="readonly").pack(side=tk.LEFT, padx=(2, 10))

        # 行2: 网格范围与分辨率
        row2 = ttk.Frame(card)
        row2.pack(anchor=tk.W, padx=6, pady=2)
        ttk.Label(row2, text="截面范围 u_min,u_max,v_min,v_max:").pack(side=tk.LEFT)
        self.cons_bounds_var = tk.StringVar(value="-1.4,1.4,-1.4,1.4")
        ttk.Entry(row2, textvariable=self.cons_bounds_var, width=26).pack(
            side=tk.LEFT, padx=(2, 10))
        ttk.Label(row2, text="网格 nx,ny:").pack(side=tk.LEFT)
        self.cons_grid_var = tk.StringVar(value="14,14")
        ttk.Entry(row2, textvariable=self.cons_grid_var, width=8).pack(
            side=tk.LEFT, padx=(2, 10))

        # 行3: 积分参数
        row3 = ttk.Frame(card)
        row3.pack(anchor=tk.W, padx=6, pady=2)
        ttk.Label(row3, text="瞬态 t_trans:").pack(side=tk.LEFT)
        self.cons_ttrans_var = tk.StringVar(value="100")
        ttk.Entry(row3, textvariable=self.cons_ttrans_var, width=7).pack(
            side=tk.LEFT, padx=(2, 8))
        ttk.Label(row3, text="采样 t_win:").pack(side=tk.LEFT)
        self.cons_twin_var = tk.StringVar(value="250")
        ttk.Entry(row3, textvariable=self.cons_twin_var, width=7).pack(
            side=tk.LEFT, padx=(2, 8))
        ttk.Label(row3, text="步长 dt:").pack(side=tk.LEFT)
        self.cons_dt_var = tk.StringVar(value="0.005")
        ttk.Entry(row3, textvariable=self.cons_dt_var, width=7).pack(
            side=tk.LEFT, padx=(2, 8))

        # 行4: 运行按钮
        row4 = ttk.Frame(card)
        row4.pack(anchor=tk.W, padx=6, pady=(4, 6))
        self.cons_run_btn = ttk.Button(row4, text="开始分析", width=11,
                                       command=self.on_cons_run)
        self.cons_run_btn.pack(side=tk.LEFT, padx=(0, 10))
        ttk.Label(row4, text="λ₁ 场需 Benettin 扫描, 建议开启 Numba 加速; "
                            "无 Numba 时会很慢。",
                  foreground="#888").pack(side=tk.LEFT)

        # 行5: 首次积分解析探测 / 停留时间染色（默认关闭染色以保证零回归）
        row5 = ttk.Frame(card)
        row5.pack(anchor=tk.W, padx=6, pady=(0, 6))
        self.cons_probe_var = tk.BooleanVar(value=True)
        ttk.Checkbutton(row5, text="首次积分 H 解析探测 (sympy 精确秩)",
                        variable=self.cons_probe_var).pack(
            side=tk.LEFT, padx=(0, 16))
        self.cons_sticky_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(row5, text="停留时间染色 (作用于第 2 张散点图)",
                        variable=self.cons_sticky_var).pack(side=tk.LEFT)

        # 结果文本框
        wrap = ttk.Frame(f)
        wrap.pack(fill=tk.BOTH, expand=True)
        sb = ttk.Scrollbar(wrap, orient=tk.VERTICAL)
        self.cons_result = tk.Text(wrap, height=16, wrap=tk.NONE,
                                   font=("Consolas", 10), yscrollcommand=sb.set)
        sb.configure(command=self.cons_result.yview)
        self.cons_result.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.cons_result.configure(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # 守恒系统 · 预设切换
    # 依据 scan_sea_island_fine.csv 的 a 细扫：λ₁≈0 的规则岛只出现在
    # a<=0.02；a≈0.4 的返回映射是近对角双分支细带，不是闭合 KAM 环。
    def _cons_apply_preset(self):
        """示例预设：自动填入 a 覆盖值与推荐范围/网格。"""
        sel = self.cons_preset_var.get()
        if sel.startswith("纯混沌海"):
            self.cons_a_override_var.set("0.5")
            self.cons_bounds_var.set("-1.4,1.4,-1.4,1.4")
            self.cons_grid_var.set("16,16")
        elif sel.startswith("近对角双分支"):
            self.cons_a_override_var.set("0.4")
            self.cons_bounds_var.set("-1.5,1.5,-1.5,1.5")
            self.cons_grid_var.set("16,16")
        elif sel.startswith("海+KAM岛屿"):
            self.cons_a_override_var.set("0.002")
            self.cons_bounds_var.set("-1.5,1.5,-1.5,1.5")
            self.cons_grid_var.set("12,12")
        else:
            self.cons_a_override_var.set("")
        self._log("[守恒系统] 已套用预设: %s (a 覆盖=%s)"
                  % (sel, self.cons_a_override_var.get() or "系统"))

    # ------------------------------------------------------------------
    # 守恒系统 · 结果回写 / 运行
    # ------------------------------------------------------------------
    def _set_cons_result(self, txt):
        self.cons_result.configure(state=tk.NORMAL)
        self.cons_result.delete("1.0", tk.END)
        self.cons_result.insert("1.0", txt)
        self.cons_result.configure(state=tk.DISABLED)

    def on_cons_run(self):
        """守恒系统分析：解析系统后启后台线程"""
        if not self._require_idle():
            return
        system = self.on_parse()
        if system is None:
            return
        try:
            plane = self.cons_plane_var.get().strip() or None
            plane_val = float(self.cons_plane_val_var.get().strip() or "0.0")
            direction = (self.cons_dir_var.get() or "up").lower()
            bounds = [float(s) for s in
                      self.cons_bounds_var.get().split(",") if s.strip()]
            if len(bounds) != 4:
                raise ValueError("范围需 4 个数: u_min,u_max,v_min,v_max")
            nx, ny = (int(s) for s in
                      self.cons_grid_var.get().split(",") if s.strip())
            if nx < 2 or ny < 2:
                raise ValueError("网格分辨率至少为 2")
            t_trans = float(self.cons_ttrans_var.get().strip() or "100")
            t_win = float(self.cons_twin_var.get().strip() or "250")
            dt = float(self.cons_dt_var.get().strip() or "0.005")
            a_ov = (self.cons_a_override_var.get() or "").strip()
        except ValueError as exc:
            messagebox.showwarning("守恒系统", str(exc))
            return
        # a 覆盖: 若系统含参数 a 且填入了数值, 后台线程会临时改写 system.params['a']
        a_override = None
        if a_ov and "a" in getattr(system, "param_names", []):
            try:
                a_override = float(a_ov)
            except ValueError:
                messagebox.showwarning("守恒系统", "a 覆盖需为数值")
                return
        cfg = dict(plane_var=plane, plane_val=plane_val, direction=direction,
                   bounds=bounds, nx=nx, ny=ny, t_trans=t_trans,
                   t_win=t_win, dt=dt, a_override=a_override,
                   probe_integral=bool(self.cons_probe_var.get()),
                   sticky=bool(self.cons_sticky_var.get()))
        self._set_running(True)
        self.cons_run_btn.configure(state=tk.DISABLED)
        self._log("=" * 60)
        self._log("[守恒系统] 开始分析 …")
        self.worker = threading.Thread(target=self._run_conservative,
                                       args=(system, cfg), daemon=True)
        self.worker.start()

    def _run_conservative(self, system, cfg):
        """后台线程：守恒系统分析（诊断 + λ₁ 场 + 庞加莱散点）"""
        try:
            import numpy as np
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from dynanasys import conservative as _cons

            have_numba = False
            try:
                import numba  # noqa: F401
                have_numba = True
            except Exception:
                pass

            # 取初值(来自「系统定义」页)
            ics = []
            try:
                ics = [np.asarray(ic, float) for ic in self._get_ic_list()[:6]]
            except Exception:
                pass
            if not ics:
                ics = [np.zeros(system.dim)]

            # 参数覆盖: 临时改写 system.params['a']（poincare_section / λ₁场 /
            # 诊断均读 system.params，统一生效）。结束前还原，避免污染对象。
            a_ov = cfg.get("a_override")
            saved_a = None
            lines = []
            if a_ov is not None and "a" in getattr(system, "param_names", []):
                saved_a = system.params.get("a")
                system.params["a"] = a_ov
                lines.append(f"ⓘ a 覆盖: a = {a_ov} (原 {saved_a})")

            lines.append("=== 守恒性诊断 (Liouville / 体积保持) ===")
            for k, ic in enumerate(ics[:3]):
                try:
                    diag = _cons.conservative_diagnostics(
                        system, tuple(ic), t_trans=cfg["t_trans"],
                        t_win=cfg["t_win"], dt=cfg["dt"])
                    lines.append(_cons.format_conservative_report(
                        diag, label=f"IC{k} {tuple(np.round(ic, 2))}"))
                except Exception as e:
                    lines.append(f"[IC{k}] 诊断失败: {e}")
            lines.append("")

            # 首次积分 H 解析探测（纯符号计算，约 1~2s；含 a=0 正对照）
            if cfg.get("probe_integral", True):
                try:
                    from dynanasys import first_integrals as _fi
                    self.msgq.put(("progress", 0.02, "首次积分解析探测 …"))
                    _pr = _fi.polynomial_first_integral_probe(
                        system, max_degree=6, exact=True, control=True)
                    _nr = _fi.canonical_near_integral(
                        system, n_samples=20000)
                    lines.append(_fi.format_integral_report(
                        _pr, _nr, a_value=system.params.get("a")))
                    lines.append("")
                except Exception as e:
                    lines.append(f"[首次积分探测] 跳过: {e}")
                    lines.append("")

            # λ₁ 场（无 Numba 时自动缩小网格以保速度）
            if not have_numba:
                cfg = dict(cfg)
                cfg["nx"] = min(cfg["nx"], 10)
                cfg["ny"] = min(cfg["ny"], 10)
                lines.append("⚠ 未检测到 Numba: λ₁ 场已自动缩小至 "
                             f"{cfg['nx']}x{cfg['ny']} 以保证可完成。")
            lines.append("=== 截面 λ₁ 场 (%s, 网格 %dx%d) ==="
                         % (cfg["plane_var"] or "最后维", cfg["nx"], cfg["ny"]))
            self.msgq.put(("progress", 0.05, "计算 λ₁ 场 …"))
            field = _cons.section_lambda1_field(
                system, plane_var=cfg["plane_var"],
                plane_val=cfg["plane_val"], direction=cfg["direction"],
                bounds=cfg["bounds"], nx=cfg["nx"], ny=cfg["ny"],
                t_trans=cfg["t_trans"], t_win=cfg["t_win"], dt=cfg["dt"],
                progress_cb=lambda fr, tx: self.msgq.put(
                    ("progress", 0.05 + 0.8 * fr, tx)))
            L1 = field["L1"]
            valid = field["valid"]
            lv = L1[valid]
            if lv.size:
                # 有限时间 Benettin 下限约 1/t_win，1e-3 会把 KAM 岛全判
                # 成海；与细扫脚本统一为主判据 0.02 + 四档敏感性。
                _th = (0.002, 0.01, 0.02, 0.05)
                lines.append(f"  有效网格点: {valid.sum()}/{valid.size}")
                lines.append(f"  λ₁ 范围: [{lv.min():+.4f}, {lv.max():+.4f}]")
                lines.append("  岛屿占比(阈值 0.002/0.01/0.02/0.05): "
                             + "/".join(f"{np.mean(lv <= t) * 100:.1f}%"
                                        for t in _th))
                lines.append(f"  混沌海占比(主判据 λ₁>0.02): "
                             f"{(1 - np.mean(lv <= 0.02)) * 100:.1f}%")
                lines.append("  解读: 岛占比>0 且海占比>0 → 海+岛共存; "
                             "全为海 → 连通混沌海")
            else:
                lines.append("  无有效网格点(轨迹大多发散/逃逸)")

            # 庞加莱散点（来自系统初值, 中面板）+ 返回映射（密集初值网格, 右面板）
            lines.append("")
            lines.append(f"=== 庞加莱截面散点 + 返回映射 ({field['plane']}) ===")
            scatter = {}
            for ic in ics[:5]:
                try:
                    _, info = engine.poincare_section(
                        system, tuple(ic), t_trans=100.0, t_win=300.0,
                        dt=cfg["dt"], plane_var=cfg["plane_var"] or None,
                        plane_val=cfg["plane_val"],
                        direction=cfg["direction"], record_var=None)
                    pts = info.get("pts", np.zeros((0, system.dim)))
                    if pts.shape[0]:
                        xy = pts[:, :2]
                        # 剔除逃逸伪迹点(轨迹发散前越过截面留下的远点)
                        keep = np.all(np.abs(xy) < 4.0, axis=1)
                        xy = xy[keep]
                        if xy.shape[0]:
                            scatter[tuple(np.round(ic, 2))] = xy
                except Exception:
                    pass
            lines.append(f"  成功取截面的初值数: {len(scatter)}")
            # 返回映射用密集初值网格采样, 稳定复现"海+岛"(单轨迹易被混沌海掩盖)
            self.msgq.put(("progress", 0.92, "计算返回映射网格 …"))
            return_pts = _cons.return_map_grid(
                system, plane_var=cfg["plane_var"] or None,
                plane_val=cfg["plane_val"], direction=cfg["direction"],
                bounds=cfg["bounds"], ng=10, t_trans=100.0, t_win=300.0,
                dt=cfg["dt"], track_var="x", escape=2.0, cap=9000)
            if return_pts.shape[0]:
                lines.append(f"  返回映射点 (x_n, x_n+1): {return_pts.shape[0]} 个")
                lines.append("  判据: 点沿闭合不变曲线(KAM岛, 如双叶环)排布 -> "
                             "岛屿; 弥散成云 -> 混沌海")
            else:
                lines.append("  返回映射: 无有效点")

            # 停留时间染色（可开关）：粗网格累计驻留时间场。
            # 用较粗的积分口径保证交互速度；报告里写明口径便于复算。
            residence = None
            if cfg.get("sticky", False):
                try:
                    self.msgq.put(("progress", 0.94, "计算停留时间场 …"))
                    residence = _cons.residence_field(
                        system, bounds=cfg["bounds"],
                        plane_var=cfg["plane_var"] or None,
                        plane_val=cfg["plane_val"],
                        direction=cfg["direction"], ng=8, bins=32,
                        t_trans=min(float(cfg["t_trans"]), 60.0),
                        t_win=min(float(cfg["t_win"]), 240.0),
                        dt=max(float(cfg["dt"]), 0.008), escape=4.0,
                        progress_cb=lambda fr, tx: self.msgq.put(
                            ("progress", 0.94 + 0.04 * fr, tx)))
                    lines.append("")
                    lines.append("  染色采样口径: ng=8, bins=32, "
                                 "t_win<=240, dt>=0.008")
                    lines.append(_cons.format_residence_report(residence))
                except Exception as e:
                    lines.append(f"[停留时间场] 跳过: {e}")
                    residence = None

            # 还原参数覆盖（清理对 system.params 的临时改写）
            if saved_a is not None:
                try:
                    system.params["a"] = saved_a
                except Exception:
                    pass

            # 散点自适应范围：染色开启时数据源为驻留场的网格轨道
            _P = None
            if residence is not None and residence["pts"].shape[0]:
                _uv = residence["uv"]
                _P = residence["pts"][:, _uv]
                lines.append("  染色数据源: %d 条网格轨道, %d 个截面交点"
                             % (len(residence["groups"]),
                                residence["pts"].shape[0]))
            elif scatter:
                _P = np.vstack(list(scatter.values()))
            if _P is not None and _P.shape[0]:
                lines.append(
                    "  散点自适应范围: x∈[%.3g, %.3g], y∈[%.3g, %.3g]"
                    % (_P[:, 0].min(), _P[:, 0].max(),
                       _P[:, 1].min(), _P[:, 1].max()))

            txt = "\n".join(lines)
            # 三张独立结果图: 结果区图件列表按 1./2./3. 编号, 可分别预览/保存
            figs = []
            for _name, _maker in (
                ("Section lambda1 field",
                 lambda: self._cons_fig_lambda1(field)),
                ("Poincare section scatter",
                 lambda: self._cons_fig_scatter(scatter, field["plane"],
                                                residence)),
                ("Poincare return map",
                 lambda: self._cons_fig_return_map(return_pts)),
            ):
                try:
                    _f = _maker()
                    if _f is not None:
                        figs.append((_name, _f))
                except Exception:
                    pass
            self.msgq.put(("conservative", figs, txt))
        except Exception as exc:
            import traceback
            self.msgq.put(("conservative", [],
                           "[错误] " + traceback.format_exc(limit=6)))

    # ------------------------------------------------------------------
    # 守恒系统 · 三张独立结果图（结果区图件列表按 1./2./3. 编号）
    # ------------------------------------------------------------------
    @staticmethod
    def _cons_new_fig():
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt.subplots(1, 1, figsize=(6.0, 4.5), dpi=110)

    def _cons_fig_lambda1(self, field):
        """1. Section lambda1 field —— λ₁ 场热力图（红=海, 蓝=岛, 含 colorbar）"""
        try:
            import numpy as np
            import matplotlib
            fig, ax = self._cons_new_fig()
            L1m = np.ma.masked_invalid(field["L1"])
            vmax = float(np.nanmax(np.abs(L1m))) or 1.0
            im = ax.pcolormesh(field["X"], field["Y"], L1m,
                               cmap=matplotlib.colormaps["jet"],
                               vmin=-vmax, vmax=vmax, shading="auto")
            fig.colorbar(im, ax=ax, label=r"$\lambda_1$")
            if field["valid"].any():
                try:
                    ax.contour(field["X"], field["Y"], L1m, levels=[0.0],
                               colors="white", linewidths=1.2,
                               linestyles="--")
                except Exception:
                    pass
            ax.set_xlabel(field["uv_names"][0])
            ax.set_ylabel(field["uv_names"][1])
            ax.set_title("Section lambda1 field (red=sea, blue=island)")
            fig.tight_layout()
            return fig
        except Exception:
            return None

    def _cons_fig_scatter(self, scatter, plane="z=0", residence=None):
        """2. Poincare section scatter —— 散点图, 两轴按实际数据自动缩放。

        不再套用 λ₁ 场的 bounds, 也不再用 aspect=equal/datalim 反向撑大
        坐标范围; 各轴取数据 min/max 并留 5% 边距, 有界结构自动填满画布。

        residence=None  -> 画系统初值的截面点（默认, 零回归）
        residence 给定  -> 画驻留场网格轨道的全部截面交点, 按
                           log(1+累计驻留时间) 上色并附 colorbar。
                           越界点标为「无数据」不参与染色。
        """
        try:
            import numpy as np
            import matplotlib
            fig, ax = self._cons_new_fig()
            chunks = []
            if residence is not None and residence["pts"].shape[0]:
                from dynanasys import conservative as _cs
                uv = residence["uv"]
                P = residence["pts"]
                u, v = P[:, uv[0]], P[:, uv[1]]
                r = _cs.residence_at(residence, u, v)
                if r is not None:
                    ok = np.isfinite(r) & (r > 0)
                    if ok.any():
                        vals = np.log1p(r[ok])
                        sc = ax.scatter(u[ok], v[ok], s=5, c=vals,
                                        cmap=matplotlib.colormaps["inferno"],
                                        alpha=0.8)
                        fig.colorbar(sc, ax=ax,
                                     label="log(1 + residence time)")
                        chunks.append(np.column_stack([u[ok], v[ok]]))
                        ax.set_title("Poincare section scatter - residence "
                                     "(%s)" % plane)
            if not chunks:
                for ic, pts in scatter.items():
                    ax.scatter(pts[:, 0], pts[:, 1], s=3, alpha=0.5)
                    chunks.append(pts[:, :2])
                ax.set_title("Poincare section scatter (%s)" % plane)
            ax.set_xlabel("x")
            ax.set_ylabel("y")
            if chunks:
                P = np.vstack(chunks)
                for setter, lo, hi in (
                    (ax.set_xlim, float(P[:, 0].min()), float(P[:, 0].max())),
                    (ax.set_ylim, float(P[:, 1].min()), float(P[:, 1].max())),
                ):
                    span = max(hi - lo, 1e-9)
                    setter(lo - 0.05 * span, hi + 0.05 * span)
            fig.tight_layout()
            return fig
        except Exception:
            return None

    def _cons_fig_return_map(self, return_pts):
        """3. Poincare return map —— x_n vs x_{n+1}（沿用 ±1.6 标准视图）"""
        try:
            fig, ax = self._cons_new_fig()
            if return_pts.shape[0]:
                ax.scatter(return_pts[:, 0], return_pts[:, 1], s=2,
                           alpha=0.4, color="#6a0dad")
            m = 1.6
            ax.plot([-m, m], [-m, m], "k--", lw=0.6)
            ax.set_xlabel("x_n")
            ax.set_ylabel("x_{n+1}")
            ax.set_title("Poincare return map (x_n vs x_{n+1})")
            ax.set_xlim(-m, m)
            ax.set_ylim(-m, m)
            ax.set_aspect("equal")
            fig.tight_layout()
            return fig
        except Exception:
            return None

    # ==================================================================
    # v1.2: 「绘图设置」页签
    # ==================================================================
    def _build_style_tab(self, nb):
        """绘图设置页: 全局基准 + 坐标轴(逐图类型) + 曲线(逐初值点)

        布局对照需求表:
          坐标轴设置 —— 每类图一行, 可设 样式/粗细/颜色;
          图形设置   —— 每个初值点一行, 可设 颜色/线型/粗细。
        初值点行数随「系统定义」里的初值组数动态增减。
        """
        from dynanasys import plotting as _pl

        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="绘图设置")
        self._style_nb = nb
        self._style_tab = f

        top = ttk.Frame(f)
        top.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(top, foreground="#555",
                  text="默认状态完全沿用内置设置(红/蓝/绿、实线/点画线/虚线、"
                       "四边框、Times 12pt), 与 v1.1 出图一致; "
                       "只有改动过的项才会覆盖内置值。").pack(
            anchor=tk.W)

        # ---------- 操作按钮 ----------
        bar = ttk.Frame(f)
        bar.pack(fill=tk.X, pady=(0, 6))
        ttk.Button(bar, text="恢复默认", width=11,
                   command=self.on_style_reset).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(bar, text="导入配置…", width=11,
                   command=self.on_style_load).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="导出配置…", width=11,
                   command=self.on_style_save).pack(side=tk.LEFT, padx=4)
        ttk.Button(bar, text="预览效果", width=11,
                   command=self.on_style_preview).pack(side=tk.LEFT, padx=4)
        self.style_status = tk.StringVar(value="当前: 内置默认设置")
        ttk.Label(bar, textvariable=self.style_status,
                  foreground="#666").pack(side=tk.LEFT, padx=(12, 0))

        # ---------- 画布: 左侧设置, 右侧预览(可拖动分隔条) ----------
        # 用 ttk.PanedWindow 而非固定宽度: 之前设置区固定 210px 且不参与
        # expand, 剩余宽度全被预览区吃掉, 造成"设置框很窄、预览区过大"的失衡。
        # 现在: 两侧都有合理初始宽度 + 分隔条可拖, 用户能自己调配比。
        body = ttk.PanedWindow(f, orient=tk.HORIZONTAL)
        body.pack(fill=tk.BOTH, expand=True)

        # ---- 左: 设置区 ----
        left = ttk.Frame(body, padding=(4, 4))
        canvas = tk.Canvas(left, width=300, highlightthickness=0,
                           background="#f0f0f0")
        sbar = ttk.Scrollbar(left, orient=tk.VERTICAL, command=canvas.yview)
        inner = ttk.Frame(canvas, padding=(4, 4))
        iid = canvas.create_window((0, 0), window=inner, anchor=tk.NW)
        inner.bind("<Configure>",
                   lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.bind("<Configure>",
                    lambda e: canvas.itemconfigure(iid, width=e.width))
        canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        sbar.pack(side=tk.RIGHT, fill=tk.Y)
        inner.bind("<MouseWheel>",
                   lambda e: canvas.yview_scroll(-1 * (e.delta // 120), "units"))

        # ---- 右: 预览区 ----
        pv = ttk.LabelFrame(body, text="预览")
        pv.pack_propagate(False)
        preview_hint = ttk.Label(pv, text="点「预览效果」查看当前设置下的样子",
                                 foreground="#888")

        # 两侧初始宽度: 设置区约占 45%, 预览区 55%
        # (权重会自动按 body 实际宽度分配)
        try:
            body.add(left, weight=45)
            body.add(pv, weight=55)
        except Exception:
            body.add(left)
            body.add(pv)
        self._style_paned = body
        self._style_left = left
        self._style_preview = pv

        # ===== 1. 全局基准 =====
        g = ttk.LabelFrame(inner, text="全局基准")
        g.pack(fill=tk.X, pady=(0, 8))

        r = 0
        ttk.Label(g, text="配色方案:").grid(row=r, column=0, sticky=tk.W)
        self.style_palette = tk.StringVar(value="经典红蓝绿")
        cb = ttk.Combobox(g, textvariable=self.style_palette, width=14,
                          state="readonly",
                          values=list(_pl.PALETTES.keys()))
        cb.grid(row=r, column=1, sticky=tk.W, padx=4)
        self.style_palette_note = tk.StringVar(
            value=_pl.PALETTES["经典红蓝绿"]["note"])
        ttk.Label(g, textvariable=self.style_palette_note,
                  foreground="#888").grid(row=r, column=2, sticky=tk.W)
        cb.bind("<<ComboboxSelected>>", self._on_palette_changed)

        r += 1
        ttk.Label(g, text="字体:").grid(row=r, column=0, sticky=tk.W)
        self.style_font = tk.StringVar(value="Times/宋体")
        ttk.Combobox(g, textvariable=self.style_font, width=14, state="readonly",
                     values=list(_pl.FONTS.keys())).grid(
            row=r, column=1, sticky=tk.W, padx=4)

        r += 1
        ttk.Label(g, text="线型方案:").grid(row=r, column=0, sticky=tk.W)
        self.style_linestyles = tk.StringVar(value="实线/点画线/虚线")
        ttk.Combobox(g, textvariable=self.style_linestyles, width=14,
                     state="readonly",
                     values=list(_pl.LINE_STYLES.keys())).grid(
            row=r, column=1, sticky=tk.W, padx=4)

        r += 1
        ttk.Label(g, text="图例位置:").grid(row=r, column=0, sticky=tk.W)
        self.style_legend_pos = tk.StringVar(value="框内顶部")
        ttk.Combobox(g, textvariable=self.style_legend_pos, width=14,
                     state="readonly",
                     values=list(_pl.LEGEND_POS.keys())).grid(
            row=r, column=1, sticky=tk.W, padx=4)

        r += 1
        ttk.Label(g, text="图例边框:").grid(row=r, column=0, sticky=tk.W)
        self.style_legend_frame = tk.StringVar(value="无")
        ttk.Combobox(g, textvariable=self.style_legend_frame, width=14,
                     state="readonly",
                     values=list(_pl.LEGEND_FRAMES.keys())).grid(
            row=r, column=1, sticky=tk.W, padx=4)

        r += 1
        ttk.Label(g, text="背景色:").grid(row=r, column=0, sticky=tk.W)
        self.style_bg = tk.StringVar(value="white")
        ttk.Combobox(g, textvariable=self.style_bg, width=14,
                     values=["white", "#f5f5f5", "#202020", "#000000",
                             "浅灰", "米黄"]).grid(
            row=r, column=1, sticky=tk.W, padx=4)

        # 数值项用 Spinbox, 三只并排 —— 用独立子帧 + pack 紧凑排列。
        # 之前直接挂在 g 的网格上, 会被「配色方案」旁边的长说明列撑开,
        # 导致「轴线宽」漂到很远的右侧; pack 排列则始终紧跟「曲线线宽」。
        r += 1
        numrow = ttk.Frame(g)
        numrow.grid(row=r, column=0, columnspan=6, sticky=tk.W)
        for key, label, default, lo, hi, inc in [
                ("style_font_size", "字号:", 12, 4, 30, 1),
                ("style_line_width", "曲线线宽:", 1.0, 0.2, 8.0, 0.1),
                ("style_axes_lw", "轴线宽:", 1.4, 0.2, 8.0, 0.1)]:
            ttk.Label(numrow, text=label).pack(side=tk.LEFT)
            var = tk.StringVar(value=str(default))
            setattr(self, key + "_var", var)
            ttk.Spinbox(numrow, textvariable=var, width=5, from_=lo, to=hi,
                        increment=inc).pack(side=tk.LEFT, padx=(0, 10))

        r += 1
        self.style_grid = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="显示网格", variable=self.style_grid).grid(
            row=r, column=0, sticky=tk.W)
        self.style_markers = tk.BooleanVar(value=False)
        ttk.Checkbutton(g, text="曲线带标记点",
                        variable=self.style_markers).grid(
            row=r, column=2, sticky=tk.W)

        # ===== 2. 坐标轴设置(逐图类型) =====
        axl = ttk.LabelFrame(inner, text="坐标轴设置 (逐图类型)")
        axl.pack(fill=tk.X, pady=(0, 8))
        # 表头(6 列: 图类型/样式/线型/粗细/颜色/箭头)
        hdr = ("图类型", "样式", "线型", "粗细", "颜色", "箭头")
        for c, h in enumerate(hdr):
            ttk.Label(axl, text=h, foreground="#555",
                      font=("Microsoft YaHei", 9, "bold")).grid(
                row=0, column=c, sticky=tk.W, padx=3)
        self._axis_rows = {}
        for i, (_key, label) in enumerate(_pl.FIG_KINDS, start=1):
            ttk.Label(axl, text=label).grid(row=i, column=0, sticky=tk.W,
                                            padx=3)
            # 框型: 四边框 / 左下框 / 十字形(过原点) / 无边框
            v_box = tk.StringVar(value="四边框")
            v_ls = tk.StringVar(value="实线")
            v_lw = tk.StringVar(value="")      # 空 = 跟随全局
            v_c = tk.StringVar(value="")       # 空 = 黑
            v_ar = tk.BooleanVar(value=False)  # 十字形时轴端加箭头
            cb_box = ttk.Combobox(axl, textvariable=v_box, width=13,
                                  state="readonly",
                                  values=list(_pl.AXIS_FRAMES.values()))
            cb_box.grid(row=i, column=1, sticky=tk.W)
            cb_ls = ttk.Combobox(axl, textvariable=v_ls, width=7,
                                 state="readonly",
                                 values=list(_pl.AXIS_LINESTYLES.keys()))
            cb_ls.grid(row=i, column=2, sticky=tk.W)
            e_lw = ttk.Entry(axl, textvariable=v_lw, width=5)
            e_lw.grid(row=i, column=3, sticky=tk.W, padx=2)
            e_c = ttk.Entry(axl, textvariable=v_c, width=8)
            e_c.grid(row=i, column=4, sticky=tk.W, padx=2)
            # 箭头列: 只对「十字形」有意义, 故用窄复选框
            cb_ar = ttk.Checkbutton(axl, text="箭头", variable=v_ar,
                                    width=4)
            cb_ar.grid(row=i, column=5, sticky=tk.W)
            self._axis_rows[_key] = {"boxed": v_box, "linestyle": v_ls,
                                     "linewidth": v_lw, "color": v_c,
                                     "arrow": v_ar}

        # ===== 3. 图形设置(逐初值点) =====
        sl = ttk.LabelFrame(inner, text="图形设置 (逐初值点)")
        sl.pack(fill=tk.X, pady=(0, 6))
        for c, h in enumerate(("初值点", "颜色", "线型", "粗细", "字母")):
            ttk.Label(sl, text=h, foreground="#555",
                      font=("Microsoft YaHei", 9, "bold")).grid(
                row=0, column=c, sticky=tk.W, padx=3)
        self._series_rows = []
        self._series_parent = sl
        self._rebuild_series_rows(3, parent=sl)

        # 提示
        ttk.Label(inner, foreground="#888",
                  text="颜色下拉可选常用色, 也可手动输入: #rrggbb / #rgb / "
                       "255,0,0 / red / OrangeRed / 红 / 黑 均可; "
                       "留空 = 跟随配色方案。"
                       "\n轴「粗细」与「颜色」留空 = 跟随全局基准。"
                       "初值点行数会随「系统定义」的初值组数自动增减。",
                  justify=tk.LEFT).pack(anchor=tk.W)

        # ---------- 右侧预览区内部(容器 pv 已在上面建好) ----------
        self.style_preview_label = ttk.Label(pv, anchor=tk.CENTER,
                                             background="#ffffff")
        self.style_preview_label.pack(fill=tk.BOTH, expand=True, padx=6,
                                      pady=6)
        preview_hint.pack(pady=(0, 6))

    # ==================================================================
    # v4.22.0: 「特殊设置」页签
    # ==================================================================
    def _build_special_tab(self, nb):
        """特殊设置页: 逐初值点的独立显示窗 + 初值来源 + 标记形状

        为什么需要这一页(v4.22.0)
        ------------------------
        多初值叠绘时若所有轨迹共用一个全局时间窗, 稳态段会被同一条周期轨
        反复描画几十遍 —— 虚线/点划的空白被后续遍次填满, 线型失效, 看上去
        "几条曲线是同样的线型"。本页给每条轨迹一个**独立**的显示窗, 各画
        各的, 线型得以保留, 曲线之间的形态差异也显现出来。

        每行最左的「启用」复选框是**总开关**: 不勾选 = 这一条完全保持先前的
        默认行为(沿用「时序图显示」的全局时间窗、不设标记), 勾选后才按本行
        的设置处理。这样新增功能对既有流程零影响。

        适用范围: 对**所有系统类型**通用(整数阶 / 分数阶 / 随机 SDE / 时滞
        DDE) —— 它只作用于"积分前后的轨迹", 与方程类型无关。
        """
        from dynanasys import plotting as _pl

        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="特殊设置")
        self._special_tab = f

        # ---- 逐初值点设置 ----
        sf = ttk.LabelFrame(f, text="逐初值点设置")
        sf.pack(fill=tk.X, pady=(0, 6))
        for c, h in enumerate(("启用", "初值点", "初值来源", "只画时间区间",
                               "停止方式", "周期数", "标记形状")):
            ttk.Label(sf, text=h, foreground="#555",
                      font=("Microsoft YaHei", 9, "bold")).grid(
                row=0, column=c, sticky=tk.W, padx=3)
        self._special_rows = []
        self._special_parent = sf
        self._rebuild_special_rows(self._current_ic_count())

        # ---- 统一设置 ----
        gf = ttk.LabelFrame(f, text="统一设置")
        gf.pack(fill=tk.X, pady=(0, 6))

        r1 = ttk.Frame(gf)
        r1.pack(fill=tk.X, pady=2)
        ttk.Label(r1, text="标记大小:").pack(side=tk.LEFT)
        self.sp_marksize_var = tk.StringVar(value="")
        ttk.Entry(r1, textvariable=self.sp_marksize_var, width=7).pack(
            side=tk.LEFT, padx=4)
        ttk.Label(r1, text="标记间隔:").pack(side=tk.LEFT, padx=(12, 0))
        self.sp_markevery_var = tk.StringVar(value="")
        ttk.Combobox(r1, textvariable=self.sp_markevery_var, width=7,
                     state="readonly",
                     values=["", "5", "10", "25", "50", "100", "200"]).pack(
            side=tk.LEFT, padx=4)
        ttk.Label(r1, foreground="#888",
                  text="(留空 = 跟随全局; 间隔 = 每隔 N 个采样点画一个标记)").pack(
            side=tk.LEFT)

        r2 = ttk.Frame(gf)
        r2.pack(fill=tk.X, pady=2)
        ttk.Label(r2, text="随机初值范围:").pack(side=tk.LEFT)
        self.sp_rand_range_var = tk.StringVar(value="-1, 1")
        ttk.Entry(r2, textvariable=self.sp_rand_range_var, width=11).pack(
            side=tk.LEFT, padx=4)
        ttk.Label(r2, text="随机种子:").pack(side=tk.LEFT, padx=(12, 0))
        self.sp_seed_var = tk.StringVar(value="")
        ttk.Entry(r2, textvariable=self.sp_seed_var, width=7).pack(side=tk.LEFT,
                                                                   padx=4)
        ttk.Label(r2, foreground="#888", text="(留空 = 每次不同)").pack(side=tk.LEFT)
        ttk.Label(r2, text="穿越电平:").pack(side=tk.LEFT, padx=(12, 0))
        self.sp_level_var = tk.StringVar(value="")
        ttk.Entry(r2, textvariable=self.sp_level_var, width=7).pack(side=tk.LEFT,
                                                                    padx=4)
        ttk.Label(r2, foreground="#888", text="(留空 = 用轨迹均值)").pack(side=tk.LEFT)

        r3 = ttk.Frame(gf)
        r3.pack(fill=tk.X, pady=2)
        ttk.Label(r3, text="收敛判据:").pack(side=tk.LEFT)
        self.sp_eps_var = tk.StringVar(value="0.01")
        ttk.Entry(r3, textvariable=self.sp_eps_var, width=7).pack(side=tk.LEFT,
                                                                  padx=4)
        ttk.Label(r3, foreground="#888",
                  text="(相对容差, 越小判为收敛越晚)").pack(side=tk.LEFT)
        ttk.Label(r3, text="统一周期数:").pack(side=tk.LEFT, padx=(12, 0))
        self.sp_cycles_var = tk.StringVar(value="")
        ttk.Entry(r3, textvariable=self.sp_cycles_var, width=7).pack(side=tk.LEFT,
                                                                     padx=4)
        ttk.Button(r3, text="应用到全部初值点", width=16,
                   command=self._apply_cycles_all).pack(side=tk.LEFT, padx=4)
        ttk.Button(r3, text="恢复默认", width=10,
                   command=self._reset_special).pack(side=tk.LEFT, padx=4)

        # ---- 分数阶 PECE 预测器口径 (v4.60.1) ----
        r4 = ttk.Frame(gf)
        r4.pack(fill=tk.X, pady=2)
        ttk.Label(r4, text="分数阶预测器:").pack(side=tk.LEFT)
        self.sp_predictor_var = tk.StringVar(value="梯形（默认）")
        ttk.Combobox(r4, textvariable=self.sp_predictor_var, width=18,
                     state="readonly",
                     values=["梯形（默认）", "论文矩形（Diethelm）"]).pack(
            side=tk.LEFT, padx=4)
        ttk.Label(r4, foreground="#888",
                  text="(矩形用于严格复现论文数值; 分岔/LE 不受影响)").pack(
            side=tk.LEFT)

        # ---- 坐标轴标志线 / 标志点 (v1.22.0 新增) ----
        af = ttk.LabelFrame(f, text="坐标轴标志线 / 标志点（竖线 x= / 横线 y= / 点）")
        af.pack(fill=tk.X, pady=(6, 6))

        def _ann_line_row(parent, enable_var, lines_var, ls_var,
                          color_var, lw_var, line_label):
            row = ttk.Frame(parent)
            row.pack(fill=tk.X, pady=2)
            ttk.Checkbutton(row, variable=enable_var).pack(side=tk.LEFT)
            ttk.Label(row, text=line_label).pack(side=tk.LEFT, padx=(2, 6))
            ttk.Entry(row, textvariable=lines_var, width=22).pack(side=tk.LEFT)
            ttk.Label(row, text="线型").pack(side=tk.LEFT, padx=(8, 2))
            ttk.Combobox(row, textvariable=ls_var, width=8, state="readonly",
                         values=list(_pl.AXIS_LINESTYLES.keys())).pack(side=tk.LEFT)
            ttk.Label(row, text="颜色").pack(side=tk.LEFT, padx=(6, 2))
            ttk.Combobox(row, textvariable=color_var, width=10,
                         state="readonly",
                         values=_pl.COMMON_COLORS).pack(side=tk.LEFT)
            ttk.Label(row, text="粗细").pack(side=tk.LEFT, padx=(6, 2))
            ttk.Entry(row, textvariable=lw_var, width=5).pack(side=tk.LEFT)
            return row

        def _ann_text_row(parent, text_var, label):
            row = ttk.Frame(parent)
            row.pack(fill=tk.X, pady=1)
            ttk.Label(row, text=label).pack(side=tk.LEFT, padx=(20, 6))
            ttk.Entry(row, textvariable=text_var, width=46).pack(side=tk.LEFT)
            ttk.Label(row, foreground="#888",
                      text="(用逗号分割; 留空=按坐标值自动标注)").pack(side=tk.LEFT)
            return row

        # 横轴标志线 (竖线 x=const)
        self.sp_ann_x_enable = tk.BooleanVar(value=False)
        self.sp_ann_x_lines = tk.StringVar(value="")
        self.sp_ann_x_ls = tk.StringVar(value="实线")
        self.sp_ann_x_color = tk.StringVar(value="red")
        self.sp_ann_x_lw = tk.StringVar(value="0.8")
        self.sp_ann_x_texts = tk.StringVar(value="")
        _ann_line_row(af, self.sp_ann_x_enable, self.sp_ann_x_lines,
                      self.sp_ann_x_ls, self.sp_ann_x_color, self.sp_ann_x_lw,
                      "横轴标志线 (竖线 x=)")
        _ann_text_row(af, self.sp_ann_x_texts, "横轴标志文字")

        # 纵轴标志线 (横线 y=const)
        self.sp_ann_y_enable = tk.BooleanVar(value=False)
        self.sp_ann_y_lines = tk.StringVar(value="")
        self.sp_ann_y_ls = tk.StringVar(value="实线")
        self.sp_ann_y_color = tk.StringVar(value="red")
        self.sp_ann_y_lw = tk.StringVar(value="0.8")
        self.sp_ann_y_texts = tk.StringVar(value="")
        _ann_line_row(af, self.sp_ann_y_enable, self.sp_ann_y_lines,
                      self.sp_ann_y_ls, self.sp_ann_y_color, self.sp_ann_y_lw,
                      "纵轴标志线 (横线 y=)")
        _ann_text_row(af, self.sp_ann_y_texts, "纵轴标志文字")

        # 标志点 (x, y)
        prow = ttk.Frame(af)
        prow.pack(fill=tk.X, pady=2)
        self.sp_ann_p_enable = tk.BooleanVar(value=False)
        self.sp_ann_p_points = tk.StringVar(value="")
        self.sp_ann_p_marker = tk.StringVar(value="圆圈")
        self.sp_ann_p_color = tk.StringVar(value="red")
        self.sp_ann_p_ms = tk.StringVar(value="5.0")
        ttk.Checkbutton(prow, variable=self.sp_ann_p_enable).pack(side=tk.LEFT)
        ttk.Label(prow, text="标志点 (x,y)").pack(side=tk.LEFT, padx=(2, 6))
        ttk.Entry(prow, textvariable=self.sp_ann_p_points, width=30).pack(side=tk.LEFT)
        ttk.Label(prow, text="点型").pack(side=tk.LEFT, padx=(8, 2))
        ttk.Combobox(prow, textvariable=self.sp_ann_p_marker, width=10,
                     state="readonly",
                     values=list(_pl.SCATTER_MARKERS.keys())).pack(side=tk.LEFT)
        ttk.Label(prow, text="颜色").pack(side=tk.LEFT, padx=(6, 2))
        ttk.Combobox(prow, textvariable=self.sp_ann_p_color, width=10,
                     state="readonly",
                     values=_pl.COMMON_COLORS).pack(side=tk.LEFT)
        ttk.Label(prow, text="大小").pack(side=tk.LEFT, padx=(6, 2))
        ttk.Entry(prow, textvariable=self.sp_ann_p_ms, width=5).pack(side=tk.LEFT)
        ttk.Label(prow, foreground="#888",
                  text="(用分号分割, 如 2.05,1.2; 2.39,0.8)").pack(side=tk.LEFT)

        ttk.Label(af, foreground="#888", justify=tk.LEFT,
                  text="默认复选框未选中(关闭); 横线作用于 y 轴、竖线作用于 x 轴; "
                       "文字留空时按坐标值自动标注, 填了则用手写文字(自动/手动兼顾)。"
                       "该标注层作用于所有 2D 图(时序/相平面/庞加莱/分岔/LE/功率谱等), "
                       "与分岔图引擎② 自动标注互不干扰。").pack(anchor=tk.W)

        ttk.Label(f, foreground="#888", justify=tk.LEFT,
                  text="每行最左的「启用」复选框是该行的总开关: 不勾选 = 这一条完全保持"
                       "原先的默认行为(沿用「时序图显示」的全局时间窗、不设标记), "
                       "勾选后才按本行的设置处理。\n"
                       "「停止方式」**优先于**「只画时间区间」: 选「无 / 固定时间终点」时"
                       "用时间区间的起止(终点留空 = 到积分终点); 选「按周期数 / 收敛即停 / "
                       "相邻穿越间隔」时终点由停止方式决定, 时间区间的终点框会置灰"
                       "(起点仍有效, 用于跳过前段瞬态)。\n"
                       "「周期数」只在后三种停止方式下起作用; 周期取该初值点**自身**的"
                       "周期(周期随振幅变化, 不可用统一值)。\n"
                       "「标记形状」作用于时序图 / 相平面图 / 三维相图; 灰度印刷时靠它区分"
                       "曲线; 选「无」= 该条显式不画标记。\n"
                       "「初值来源」可把手工初值换成随机或预设的一组; "
                       "行数随「系统定义」的初值组数自动增减。").pack(anchor=tk.W)

    # ------------------------------------------------------------------
    @staticmethod
    def _sp_float(s):
        """空串 / 非法数字 -> None"""
        s = (s or "").strip()
        if not s:
            return None
        try:
            return float(s)
        except (TypeError, ValueError):
            return None

    # ---- 坐标轴标志线 / 标志点 的输入解析 (v1.22.0) ----
    @staticmethod
    def _parse_ann_floats(s):
        """逗号/空格/分号分隔的数字 -> float 列表; 非法项跳过"""
        out = []
        if not s:
            return out
        for tok in str(s).replace(";", " ").replace(",", " ").split():
            try:
                out.append(float(tok))
            except ValueError:
                continue
        return out

    @staticmethod
    def _parse_ann_texts(s):
        """逗号分隔的文字 -> 去空白字符串列表; 空串返回 []"""
        if not s:
            return []
        return [t.strip() for t in str(s).split(",") if t.strip()]

    @staticmethod
    def _parse_ann_points(s):
        """分号/换行分隔的 (x,y) 对 -> [(x, y), ...]; 非法跳过"""
        out = []
        if not s:
            return out
        for pair in str(s).replace("\n", ";").split(";"):
            pair = pair.strip()
            if not pair:
                continue
            parts = pair.replace(",", " ").split()
            if len(parts) < 2:
                continue
            try:
                out.append((float(parts[0]), float(parts[1])))
            except ValueError:
                continue
        return out

    # ------------------------------------------------------------------
    def _current_ic_count(self):
        """当前初值组数(取不到时按 1 处理)"""
        try:
            n = len(self._get_ic_list())
        except Exception:
            n = 0
        return max(1, int(n))

    # ------------------------------------------------------------------
    def _rebuild_special_rows(self, n):
        """按初值组数重建「逐初值点设置」的行(保留已有取值)"""
        from dynanasys import plotting as _pl
        old = []
        for row in getattr(self, "_special_rows", []):
            old.append({k: v.get() for k, v in row.items() if k != "frame"})
        for row in getattr(self, "_special_rows", []):
            try:
                row["frame"].destroy()
            except Exception:
                pass
        self._special_rows = []
        parent = getattr(self, "_special_parent", None)
        if parent is None:
            return
        mk_choices = list(_pl.LINE_MARKERS.keys())
        for i in range(max(1, int(n))):
            fr = ttk.Frame(parent)
            fr.grid(row=i + 1, column=0, columnspan=7, sticky=tk.W)
            vals = old[i] if i < len(old) else {
                "use": False, "src": "手动填入", "t0": "", "t1": "",
                "stop": "无", "n": "", "marker": "无"}
            # 「启用」复选框: 该行的总开关(不勾选 = 保持原先默认行为)
            v_use = tk.BooleanVar(value=bool(vals.get("use", False)))
            v_src = tk.StringVar(value=vals.get("src", "手动填入"))
            v_t0 = tk.StringVar(value=vals.get("t0", ""))
            v_t1 = tk.StringVar(value=vals.get("t1", ""))
            v_st = tk.StringVar(value=vals.get("stop", "无"))
            v_n = tk.StringVar(value=vals.get("n", ""))
            v_mk = tk.StringVar(value=vals.get("marker", "无"))
            ttk.Checkbutton(fr, variable=v_use).grid(row=0, column=0,
                                                      sticky=tk.W, padx=2)
            ttk.Label(fr, text=f"初值点 {i+1}").grid(row=0, column=1,
                                                       sticky=tk.W, padx=2)
            ttk.Combobox(fr, textvariable=v_src, width=12, state="readonly",
                         values=IC_SOURCES).grid(row=0, column=2,
                                                 sticky=tk.W, padx=2)
            tf = ttk.Frame(fr)
            tf.grid(row=0, column=3, sticky=tk.W, padx=2)
            ttk.Entry(tf, textvariable=v_t0, width=7).pack(side=tk.LEFT)
            ttk.Label(tf, text="到").pack(side=tk.LEFT, padx=2)
            e_t1 = ttk.Entry(tf, textvariable=v_t1, width=7)
            e_t1.pack(side=tk.LEFT)
            ttk.Combobox(fr, textvariable=v_st, width=12, state="readonly",
                         values=STOP_MODES).grid(row=0, column=4,
                                                 sticky=tk.W, padx=2)
            ttk.Entry(fr, textvariable=v_n, width=5).grid(row=0, column=5,
                                                           sticky=tk.W, padx=2)
            ttk.Combobox(fr, textvariable=v_mk, width=8, state="readonly",
                         values=mk_choices).grid(row=0, column=6,
                                                 sticky=tk.W, padx=2)
            # 停止方式**优先**于「只画时间区间」: 选了具体停止规则时,
            # 时间区间的终点框置灰(起点仍有效 —— 用于跳过前段瞬态);
            # 选「无 / 固定时间终点」时终点框恢复可用。
            def _sync_stop(*_a, _v=v_st, _e=e_t1):
                try:
                    mode = _v.get().strip()
                    _e.configure(state="normal"
                                 if mode in ("无", "固定时间终点") else "disabled")
                except Exception:
                    pass
            v_st.trace_add("write", _sync_stop)
            _sync_stop()
            self._special_rows.append({"frame": fr, "use": v_use, "src": v_src,
                                       "t0": v_t0, "t1": v_t1, "stop": v_st,
                                       "n": v_n, "marker": v_mk})

    # ------------------------------------------------------------------
    def _apply_cycles_all(self):
        """把「统一周期数」写到所有初值点行(并勾选启用)"""
        var = getattr(self, "sp_cycles_var", None)
        val = var.get().strip() if var is not None else ""
        for row in getattr(self, "_special_rows", []):
            row["n"].set(val)
            row["use"].set(True)
            if val:
                row["t1"].set("")

    # ------------------------------------------------------------------
    def _reset_special(self):
        """「特殊设置」恢复默认: 全部取消启用、清空设置"""
        for row in getattr(self, "_special_rows", []):
            row["use"].set(False)
            row["src"].set("手动填入")
            row["t0"].set("")
            row["t1"].set("")
            row["stop"].set("无")
            row["n"].set("")
            row["marker"].set("无")
        for name in ("sp_cycles_var", "sp_markevery_var", "sp_marksize_var",
                     "sp_seed_var", "sp_level_var"):
            var = getattr(self, name, None)
            if var is not None:
                var.set("")
        _pred = getattr(self, "sp_predictor_var", None)
        if _pred is not None:
            _pred.set("梯形（默认）")
        # 坐标轴标志线/标志点 (v1.22.0): 复选框复位为未选中, 其余清空为默认
        for name, default in (
                ("sp_ann_x_enable", False), ("sp_ann_x_lines", ""),
                ("sp_ann_x_ls", "实线"), ("sp_ann_x_color", "red"),
                ("sp_ann_x_lw", "0.8"), ("sp_ann_x_texts", ""),
                ("sp_ann_y_enable", False), ("sp_ann_y_lines", ""),
                ("sp_ann_y_ls", "实线"), ("sp_ann_y_color", "red"),
                ("sp_ann_y_lw", "0.8"), ("sp_ann_y_texts", ""),
                ("sp_ann_p_enable", False), ("sp_ann_p_points", ""),
                ("sp_ann_p_marker", "圆圈"), ("sp_ann_p_color", "red"),
                ("sp_ann_p_ms", "5.0")):
            var = getattr(self, name, None)
            if var is not None:
                var.set(default)
        var = getattr(self, "sp_eps_var", None)
        if var is not None:
            var.set("0.01")
        var = getattr(self, "sp_rand_range_var", None)
        if var is not None:
            var.set("-1, 1")

    # ------------------------------------------------------------------
    def _collect_special_specs(self):
        """读「特殊设置」页 -> 逐初值点的设置 dict 列表"""
        n = self._current_ic_count()
        if len(getattr(self, "_special_rows", [])) != n:
            self._rebuild_special_rows(n)
        eps = self._sp_float(self._sp_var_value("sp_eps_var"))
        level = self._sp_float(self._sp_var_value("sp_level_var"))
        specs = []
        for row in self._special_rows[:n]:
            specs.append({
                "use": bool(row["use"].get()),
                "t0": self._sp_float(row["t0"].get()),
                "t1": self._sp_float(row["t1"].get()),
                "stop": row["stop"].get().strip(),
                "n": self._sp_float(row["n"].get()),
                "eps": eps if eps else 0.01,
                "level": level,
            })
        return specs

    # ------------------------------------------------------------------
    def _sp_var_value(self, name):
        """取某个 StringVar 的当前值(不存在则空串)"""
        var = getattr(self, name, None)
        return var.get() if var is not None else ""

    # ------------------------------------------------------------------
    def _apply_special_markers(self, st):
        """把「特殊设置」页的标记设置写进逐初值点的样式

        只对**已勾选启用**的行生效; 未勾选的行保持默认(不设标记 -> 跟随全局
        「曲线标记点」开关), 这样"不勾选 = 原先的默认状态"成立。
        标记形状选「无」时用 matplotlib 的显式哨兵 "None"(真正的"不画标记";
        Python 的 None 会退回全局默认)。
        """
        from dynanasys import plotting as _pl
        me = self._sp_float(self._sp_var_value("sp_markevery_var"))
        msz = self._sp_float(self._sp_var_value("sp_marksize_var"))
        for i, row in enumerate(getattr(self, "_special_rows", [])):
            if i >= len(st.series_styles):
                break
            s = st.series_styles[i]
            if not row["use"].get():
                s.marker = None
                s.markersize = None
                s.markevery = None
                continue
            s.marker = _pl.LINE_MARKERS.get(row["marker"].get().strip())
            s.markersize = msz if msz else None
            s.markevery = int(me) if (me and s.marker) else None

    # ------------------------------------------------------------------
    def _ic_random_range(self):
        """随机初值范围 -> (lo, hi); 解析失败用 (-1, 1)"""
        s = self._sp_var_value("sp_rand_range_var")
        parts = [p.strip() for p in str(s).replace("，", ",").split(",")
                 if p.strip()]
        try:
            if len(parts) >= 2:
                lo, hi = float(parts[0]), float(parts[1])
                if lo > hi:
                    lo, hi = hi, lo
                return lo, hi
        except ValueError:
            pass
        return -1.0, 1.0

    # ------------------------------------------------------------------
    def _effective_ic_list(self):
        """按「特殊设置」页的「初值来源」列改写初值列表

        只对**已勾选启用**且「初值来源」不是「手动填入」的行生效;
        其余行原样保留, 所以默认状态下与旧版完全一致。
        """
        base = [list(v) for v in self._get_ic_list()]
        n = self._current_ic_count()
        if len(getattr(self, "_special_rows", [])) != n:
            self._rebuild_special_rows(n)
        rows = self._special_rows[:n]
        if not any(r["use"].get() and r["src"].get().strip() != "手动填入"
                   for r in rows):
            return base
        lo, hi = self._ic_random_range()
        seed = self._sp_float(self._sp_var_value("sp_seed_var"))
        out = []
        for i, ic in enumerate(base):
            row = rows[i] if i < len(rows) else None
            if row is None or not row["use"].get():
                out.append(ic)
                continue
            src = row["src"].get().strip()
            dim = len(ic)
            if src == "随机生成":
                rng = (np.random.default_rng(int(seed) + i) if seed
                       else np.random.default_rng())
                out.append([float(rng.uniform(lo, hi)) for _ in range(dim)])
            elif src in IC_PRESETS:
                pre = IC_PRESETS[src]
                vals = list(pre[i % len(pre)])
                vals = (vals + [0.0] * dim)[:dim]
                out.append([float(v) for v in vals])
            else:
                out.append(ic)
        return out

    # ------------------------------------------------------------------
    def _rebuild_series_rows(self, n, parent=None):
        """按初值组数重建「图形设置」的行(保留已有取值)

        parent 缺省时从已有行推断; 首次调用(还没有行)必须显式给出父容器。
        """
        old = []
        for row in getattr(self, "_series_rows", []):
            old.append({k: v.get() for k, v in row.items() if k != "frame"})
        for row in getattr(self, "_series_rows", []):
            try:
                row["frame"].destroy()
            except Exception:
                pass
        self._series_rows = []
        if parent is None:
            if old:
                # 已销毁, 无法再取 master —— 用缓存的容器
                parent = getattr(self, "_series_parent", None)
        if parent is None:
            return
        from dynanasys import plotting as _pl
        ls_choices = list(_pl.SINGLE_LINESTYLES.keys()) + [""]
        for i in range(max(1, int(n))):
            fr = ttk.Frame(parent)
            fr.grid(row=i + 1, column=0, columnspan=5, sticky=tk.W)
            vals = old[i] if i < len(old) else {"color": "", "linestyle": "",
                                                 "linewidth": "",
                                                 "legend_label": ""}
            v_c = tk.StringVar(value=vals["color"])
            v_ls = tk.StringVar(value=vals["linestyle"])
            v_lw = tk.StringVar(value=vals["linewidth"])
            v_ll = tk.StringVar(value=vals.get("legend_label", ""))
            ttk.Label(fr, text=f"初值点 {i+1}").pack(side=tk.LEFT, padx=(0, 6))
            # 颜色: 可编辑下拉框 —— 常用色点选, 也接受手动输入
            # (#rrggbb / #rgb / "r,g,b" / 英文色名 / 中文色名, 见 plotting._hex2rgb)
            cb_c = ttk.Combobox(fr, textvariable=v_c, width=9,
                                values=_pl.COMMON_COLORS)
            cb_c.pack(side=tk.LEFT, padx=2)
            cb = ttk.Combobox(fr, textvariable=v_ls, width=6,
                              state="readonly", values=ls_choices)
            cb.pack(side=tk.LEFT, padx=2)
            ttk.Entry(fr, textvariable=v_lw, width=5).pack(side=tk.LEFT,
                                                           padx=2)
            # 初值点字母: 留空 = 系统默认(初值坐标串 / 庞加莱 P(Q)(...));
            # 非空 = 覆盖图例文字(如 A/B/C)。随初值组数自动增减。
            ttk.Entry(fr, textvariable=v_ll, width=6).pack(side=tk.LEFT,
                                                           padx=2)
            self._series_rows.append({"frame": fr, "color": v_c,
                                      "linestyle": v_ls, "linewidth": v_lw,
                                      "legend_label": v_ll})

    # ------------------------------------------------------------------
    def _on_palette_changed(self, _evt=None):
        """切换配色方案时更新旁边那行说明"""
        try:
            from dynanasys import plotting as _pl
            note = _pl.PALETTES.get(self.style_palette.get(), {}).get("note", "")
            self.style_palette_note.set(note)
        except Exception:
            pass

    # ------------------------------------------------------------------
    def on_style_reset(self):
        """恢复内置默认设置"""
        from dynanasys import plotting as _pl
        _pl.reset_style()
        self._load_style_into_widgets(_pl.DEFAULT_STYLE)
        self.style_status.set("当前: 已恢复内置默认设置")
        self.on_style_preview()

    # ------------------------------------------------------------------
    def _collect_style(self):
        """把界面上的绘图设置收集成一个 PlotStyle 对象"""
        from dynanasys import plotting as _pl
        st = _pl.PlotStyle(
            palette=self.style_palette.get(),
            font=self.style_font.get(),
            line_styles=self.style_linestyles.get(),
            legend_pos=self.style_legend_pos.get(),
            legend_frame=self.style_legend_frame.get(),
            background=self.style_bg.get(),
            show_grid=bool(self.style_grid.get()),
            markers=bool(self.style_markers.get()),
        )
        # 数值项: 解析失败则沿用内置默认, 不打断用户
        def num(var_get, default):
            try:
                return float(var_get())
            except Exception:
                return default
        st.font_size = num(self.style_font_size_var.get, st.font_size)
        st.line_width = num(self.style_line_width_var.get, st.line_width)
        st.axes_linewidth = num(self.style_axes_lw_var.get, st.axes_linewidth)

        # 散点图(庞加莱/分岔)的点型/颜色/大小; 大小空/非法 -> None(内置默认)
        st.pc_marker = self.pc_marker_var.get().strip() or "点"
        st.pc_color = self.pc_color_var.get().strip()   # 空=跟随配色方案
        st.pc_size = num(self.pc_size_var.get, None)
        # 庞加莱·初值点2 (v1.6.x): 留空 = 沿用初值点1/内置默认
        st.pc_marker2 = self.pc_marker2_var.get().strip()
        st.pc_color2 = self.pc_color2_var.get().strip()
        st.pc_size2 = num(self.pc_size2_var.get, None)
        st.bf_marker = self.bf_marker_var.get().strip() or "圆圈"
        st.bf_color = self.bf_color_var.get().strip()
        st.bf_size = num(self.bf_size_var.get, None)
        # 分岔图·初值点2 (v3.6.3): 留空 = 沿用初值点1/内置默认
        st.bf_marker2 = self.bf_marker2_var.get().strip()
        st.bf_color2 = self.bf_color2_var.get().strip()
        st.bf_size2 = num(self.bf_size2_var.get, None)
        # 参数平面负/正两块色区的颜色 (v1.5.2): 留空 = 内置色标
        st.pl_neg_color = self.pl_neg_color_var.get().strip()
        st.pl_pos_color = self.pl_pos_color_var.get().strip()

        # 「特殊设置」页: 坐标轴标志线 / 标志点 (v1.22.0)
        # 默认复选框未选中 -> 下列 enable 为 False, 不改变任何既有出图。
        st.ann_x_enable = bool(self.sp_ann_x_enable.get())
        st.ann_x_lines = self._parse_ann_floats(self.sp_ann_x_lines.get())
        st.ann_x_texts = self._parse_ann_texts(self.sp_ann_x_texts.get())
        st.ann_x_ls = _pl.AXIS_LINESTYLES.get(
            self.sp_ann_x_ls.get(), self.sp_ann_x_ls.get() or "-")
        st.ann_x_color = self.sp_ann_x_color.get().strip() or "#c0392b"
        st.ann_x_lw = num(self.sp_ann_x_lw.get, 0.8)
        st.ann_y_enable = bool(self.sp_ann_y_enable.get())
        st.ann_y_lines = self._parse_ann_floats(self.sp_ann_y_lines.get())
        st.ann_y_texts = self._parse_ann_texts(self.sp_ann_y_texts.get())
        st.ann_y_ls = _pl.AXIS_LINESTYLES.get(
            self.sp_ann_y_ls.get(), self.sp_ann_y_ls.get() or "-")
        st.ann_y_color = self.sp_ann_y_color.get().strip() or "#c0392b"
        st.ann_y_lw = num(self.sp_ann_y_lw.get, 0.8)
        st.ann_p_enable = bool(self.sp_ann_p_enable.get())
        st.ann_p_points = self._parse_ann_points(self.sp_ann_p_points.get())
        mk = _pl.SCATTER_MARKERS.get(self.sp_ann_p_marker.get(), ("o", True))[0]
        st.ann_p_marker = mk
        st.ann_p_color = self.sp_ann_p_color.get().strip() or "#c0392b"
        st.ann_p_ms = num(self.sp_ann_p_ms.get, 5.0)

        # 逐图类型的坐标轴
        for key, row in self._axis_rows.items():
            a = _pl.AxisStyle()
            # 框型: 界面存的是中文显示名, 需反查内部值
            fr_label = row["boxed"].get()
            a.frame = next((k for k, v in _pl.AXIS_FRAMES.items()
                            if v == fr_label), "boxed")
            a.boxed = (a.frame == "boxed")       # 保留旧属性兼容
            a.arrow = bool(row["arrow"].get())
            ls = row["linestyle"].get()
            a.linestyle = _pl.AXIS_LINESTYLES.get(ls, ls or "-")
            lw = row["linewidth"].get().strip()
            a.linewidth = float(lw) if lw else None
            c = row["color"].get().strip()
            a.color = c if c else "black"
            # 只有偏离内置默认才算"用户设置", 否则回落内置, 保证默认一致
            st.axis_styles[key] = a
        # 逐初值点的曲线
        # 行数与当前初值组数对齐 (v4.22.0: 原先固定 3 行, 第 4 条曲线拿不到样式)
        n_ic = self._current_ic_count()
        if len(getattr(self, "_series_rows", [])) != n_ic:
            self._rebuild_series_rows(n_ic, parent=self._series_parent)
        for i, row in enumerate(self._series_rows):
            s = _pl.SeriesStyle()
            c = row["color"].get().strip()
            s.color = c if c else None
            ls = row["linestyle"].get().strip()
            s.linestyle = _pl.SINGLE_LINESTYLES.get(ls) if ls else None
            lw = row["linewidth"].get().strip()
            s.linewidth = float(lw) if lw else None
            s.legend_label = row["legend_label"].get().strip()  # 空=默认
            if i < len(st.series_styles):
                st.series_styles[i] = s
        # 「特殊设置」页: 逐初值点的标记形状/大小/间隔 (v4.22.0)
        self._apply_special_markers(st)
        return st

    # ------------------------------------------------------------------
    def _load_style_into_widgets(self, st):
        """把一个 PlotStyle 对象回填到界面控件"""
        from dynanasys import plotting as _pl
        self.style_palette.set(st.palette)
        self.style_font.set(st.font)
        self.style_linestyles.set(st.line_styles)
        self.style_legend_pos.set(st.legend_pos)
        self.style_legend_frame.set(getattr(st, "legend_frame", "无"))
        self.style_bg.set(st.background)
        self.style_grid.set(bool(st.show_grid))
        self.style_markers.set(bool(st.markers))
        self.style_font_size_var.set(str(st.font_size))
        self.style_line_width_var.set(str(st.line_width))
        self.style_axes_lw_var.set(str(st.axes_linewidth))
        # 散点图(庞加莱/分岔)的点型/颜色/大小
        self.pc_marker_var.set(getattr(st, "pc_marker", "点"))
        self.pc_color_var.set(getattr(st, "pc_color", "黑") or "")
        _pc_sz = getattr(st, "pc_size", None)
        self.pc_size_var.set("" if _pc_sz is None else f"{_pc_sz:g}")
        # 庞加莱·初值点2 (v1.6.x)
        self.pc_marker2_var.set(getattr(st, "pc_marker2", ""))
        self.pc_color2_var.set(getattr(st, "pc_color2", "") or "")
        _pc_sz2 = getattr(st, "pc_size2", None)
        self.pc_size2_var.set("" if _pc_sz2 is None else f"{_pc_sz2:g}")
        self.bf_marker_var.set(getattr(st, "bf_marker", "圆圈"))
        self.bf_color_var.set(getattr(st, "bf_color", "黑") or "")
        _bf_sz = getattr(st, "bf_size", None)
        self.bf_size_var.set("" if _bf_sz is None else f"{_bf_sz:g}")
        # 分岔图·初值点2 (v3.6.3)
        self.bf_marker2_var.set(getattr(st, "bf_marker2", "") or "")
        self.bf_color2_var.set(getattr(st, "bf_color2", "") or "")
        _bf2_sz = getattr(st, "bf_size2", None)
        self.bf_size2_var.set("" if _bf2_sz is None else f"{_bf2_sz:g}")
        # 参数平面负/正两块色区的颜色 (v1.5.2)
        self.pl_neg_color_var.set(getattr(st, "pl_neg_color", "") or "")
        self.pl_pos_color_var.set(getattr(st, "pl_pos_color", "") or "")
        # 坐标轴
        rev_ls = {v: k for k, v in _pl.AXIS_LINESTYLES.items()}
        for key, row in self._axis_rows.items():
            a = st.axis_for(key)
            row["boxed"].set(_pl.AXIS_FRAMES.get(
                getattr(a, "frame", "boxed"), "四边框"))
            row["arrow"].set(bool(getattr(a, "arrow", False)))
            row["linestyle"].set(rev_ls.get(a.linestyle, "实线"))
            row["linewidth"].set("" if a.linewidth is None
                                 else str(a.linewidth))
            row["color"].set("" if str(a.color) == "black" else str(a.color))
        # 初值点
        rev_sls = {v: k for k, v in _pl.SINGLE_LINESTYLES.items()}
        for i, row in enumerate(self._series_rows):
            s = st.series_for(i)
            row["color"].set("" if not s.color else str(s.color))
            row["linestyle"].set(rev_sls.get(s.linestyle, ""))
            row["linewidth"].set("" if s.linewidth is None else str(s.linewidth))
            row["legend_label"].set(getattr(s, "legend_label", "") or "")
        # 标记形状/大小/间隔 -> 回填到「特殊设置」页 (v4.22.0)
        rev_mk = {v: k for k, v in _pl.LINE_MARKERS.items() if v}
        me_val = None
        for i, row in enumerate(getattr(self, "_special_rows", [])):
            s = st.series_for(i)
            row["marker"].set(rev_mk.get(getattr(s, "marker", None), ""))
            _ms = getattr(s, "markersize", None)
            row["msize"].set("" if _ms is None else f"{_ms:g}")
            _me = getattr(s, "markevery", None)
            if _me and me_val is None:
                me_val = int(_me)
        if me_val is not None and hasattr(self, "sp_markevery_var"):
            self.sp_markevery_var.set(str(me_val))

    # ------------------------------------------------------------------
    def on_style_preview(self):
        """按当前设置画一张示例图, 贴在右侧预览区"""
        from dynanasys import plotting as _pl
        try:
            st = self._collect_style()
        except Exception as exc:
            messagebox.showerror("设置错误", f"绘图设置有误: {exc}")
            return
        errs = st.validate()
        if errs:
            messagebox.showerror("设置错误", "绘图设置有误:\n" + "\n".join(errs))
            return
        try:
            import io
            from dynanasys import plotting as _pl2
            figs = _style_sample_figs(st)
            buf = io.BytesIO()
            _name, fig = figs[0]
            _pl2._ensure_canvas(fig)
            # 十字形: 存盘前隐去原点 "0" 标签(预览不走 finish, 需自行调用)。
            # 只处理标记为十字形的轴, 不改普通图的默认出图。
            from dynanasys.plotting import _hide_zero_tick_label as _hz
            for _a in fig.axes:
                if getattr(_a, "_cross_axis", False):
                    _hz(_a)
            fig.savefig(buf, format="png", dpi=100,
                        facecolor=st.background or "white")
            buf.seek(0)
            from PIL import Image, ImageTk
            img = Image.open(buf).copy()
            photo = ImageTk.PhotoImage(img)
            self.style_preview_label.configure(image=photo, text="")
            self.style_preview_label.image = photo   # 防回收
            self.style_status.set(f"当前: {st.describe()}")
        except Exception as exc:
            self.style_status.set("预览失败(不影响正常出图)")
            self._log(f"[绘图设置] 预览失败: {exc}")

    # ------------------------------------------------------------------
    def on_style_save(self):
        """导出当前样式为 JSON"""
        from dynanasys import plotting as _pl
        try:
            st = self._collect_style()
            errs = st.validate()
            if errs:
                messagebox.showerror("设置错误", "\n".join(errs))
                return
            path = filedialog.asksaveasfilename(
                defaultextension=".json",
                filetypes=[("绘图设置", "*.json")],
                initialfile="plot_style.json")
            if not path:
                return
            _pl.save_style(path)
            self.style_status.set(f"已导出: {path}")
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))

    def on_style_load(self):
        """从 JSON 导入样式"""
        from dynanasys import plotting as _pl
        try:
            path = filedialog.askopenfilename(
                filetypes=[("绘图设置", "*.json")])
            if not path:
                return
            st = _pl.load_style(path)
            self._load_style_into_widgets(st)
            self.style_status.set(f"已载入: {path}")
            self.on_style_preview()
        except Exception as exc:
            messagebox.showerror("载入失败", str(exc))

    # ------------------------------------------------------------------
    def _build_result_panel(self, parent):
        head = ttk.Frame(parent)
        head.pack(fill=tk.X)
        ttk.Label(head, text="分析结果 (点击查看):").pack(side=tk.LEFT)
        ttk.Button(head, text="另存当前图…",
                   command=self.on_save_current).pack(side=tk.RIGHT)
        # 批量保存: 与顶部按钮状态联动, 仅在有图时可用
        self.save_btn = self._make_save_button(head)
        self.save_btn.pack(side=tk.RIGHT, padx=(0, 6))

        lst_frame = ttk.Frame(parent)
        lst_frame.pack(fill=tk.X, pady=4)
        self.fig_list = tk.Listbox(lst_frame, height=6, font=("Consolas", 10))
        self.fig_list.pack(side=tk.LEFT, fill=tk.X, expand=True)
        sb = ttk.Scrollbar(lst_frame, orient=tk.VERTICAL,
                           command=self.fig_list.yview)
        sb.pack(side=tk.RIGHT, fill=tk.Y)
        self.fig_list.configure(yscrollcommand=sb.set)
        self.fig_list.bind("<<ListboxSelect>>", lambda e: self.on_select_fig())

        self.fig_frame = ttk.Frame(parent)
        self.fig_frame.pack(fill=tk.BOTH, expand=True)
        self.hint_lbl = ttk.Label(self.fig_frame,
                                  text="运行分析后, 图会显示在这里",
                                  foreground="#888")
        self.hint_lbl.pack(expand=True)

    # ==================================================================
    # 预设 / 参数
    # ==================================================================
    def load_preset(self, name=None):
        name = name or self.preset_var.get()
        if name.startswith(self.FILE_ENTRY_MARK):
            # 选中「〔文件〕 xxx.ode」条目 -> 重新载入当前打开的系统文件
            p = getattr(self, "_sys_file_path", None)
            if p and name == self.FILE_ENTRY_MARK + os.path.basename(p):
                self._load_sys_file(p)
            return
        p = models.by_name(name)
        if p is None:
            return
        self.preset_var.set(name)
        # 载入预设后界面内容与先前打开的文件不再对应, 解除关联,
        # 防止 Ctrl+S 把预设内容覆盖写回旧文件
        if getattr(self, "_sys_file_path", None):
            self._sys_file_path = None
            self._sync_preset_entry()
        self.eq_text.delete("1.0", tk.END)
        self.eq_text.insert("1.0", "\n".join(p.equations))
        self.var_var.set(", ".join(p.variables))
        # 依方程内容自动切换系统类型: 右端含 dW -> 随机; 否则维持/回退整数阶。
        # (预设载入前用户可能停在「分数阶」或「随机系统」, 不重置会造成
        #  整数阶预设也弹出随机面板、或分数阶预设 α 被固定为 1。)
        if any("dW" in e for e in p.equations):
            self.sys_kind.set("sde")
        elif getattr(p, "alpha", 1.0) < 1.0:
            self.sys_kind.set("frac")
        else:
            self.sys_kind.set("int")
        self.on_sys_kind()
        self.alpha_var.set(f"{getattr(p, 'alpha', 1.0):g}")
        self.ic_text.delete("1.0", tk.END)
        self.ic_text.insert("1.0", ", ".join(f"{v:g}" for v in p.ic))
        # 换预设即重置绘图区间, 终点重新跟随新的积分时长
        self._plot_t1_manual = False
        self.plot_t0_var.set("")
        self.t_end_var.set(f"{p.t_end:g}")
        if p.scan_param:
            self.bf_param_var.set(p.scan_param)
            self.le_param_var.set(p.scan_param)
            self.bf_start_var.set(f"{p.scan_range[0]:g}")
            self.bf_end_var.set(f"{p.scan_range[1]:g}")
            self.le_start_var.set(f"{p.scan_range[0]:g}")
            self.le_end_var.set(f"{p.scan_range[1]:g}")
        # 预设自带的推荐庞加莱截面
        self.pc_plane_var.set(p.pc_var)
        self.pc_val_var.set(f"{p.pc_val:g}")
        self.pc_rec_var.set(p.pc_rec)
        self.on_identify(keep_values=False)
        # 预设参数值覆盖识别结果
        for k, v in p.params.items():
            if k in self.param_vars:
                self.param_vars[k].set(f"{v:g}")
        if p.params:
            self.on_parse(silent=True)
            self._warmup_kernels_bg()
        if p.note:
            self._log(f"[预设] {p.name}: {p.note}")
        if getattr(self, "note_text", None) is not None:
            self.note_text.delete("1.0", tk.END)
            if p.note:
                self.note_text.insert("1.0", p.note)

    def _warmup_kernels_bg(self):
        """后台预编译当前系统的 numba 核, 消除首次 Lyapunov/积分的 JIT 等待。

        用 self.after 把状态写回主线程, 避免后台线程直接碰 Tk 控件(非线程安全)。
        失败静默(回退 lambdify 路径仍完全可用)。
        """
        system = getattr(self, "system", None)
        if system is None:
            return
        try:
            import threading

            def _w():
                try:
                    self.msgq.put(("log", "[性能] 正在预编译积分 / Lyapunov 核(首次约数秒)…"))
                    engine.warmup_kernels(system)
                    self.msgq.put(("log", "[性能] 核编译完成, 后续 Lyapunov / 时序计算将更快"))
                except Exception:
                    pass

            threading.Thread(target=_w, daemon=True).start()
        except Exception:
            pass

    def _refresh_presets(self):
        """刷新预设下拉框(含用户已保存的自定义模型)"""
        self.preset_cb.configure(values=self._preset_values())

    def _preset_values(self):
        """预设下拉框的完整选项列表: 文件条目(若有)置顶 + 全部预设"""
        vals = [v for v in models.names()
                if not v.startswith(self.FILE_ENTRY_MARK)]
        entry = self._file_entry_name()
        if entry:
            vals.insert(0, entry)
        return vals

    def _file_entry_name(self):
        """当前打开系统文件对应的下拉框条目名; 未打开文件时返回 None"""
        p = getattr(self, "_sys_file_path", None)
        return (self.FILE_ENTRY_MARK + os.path.basename(p)) if p else None

    def _sync_preset_entry(self):
        """让预设下拉框与当前状态一致:
        打开了系统文件 -> 显示「〔文件〕 xxx.ode」条目并选中;
        关闭/新建后     -> 移除文件条目, 回到第一个预设(或空)。"""
        vals = self._preset_values()
        entry = self._file_entry_name()
        if entry:
            self.preset_var.set(entry)
        elif self.preset_var.get().startswith(self.FILE_ENTRY_MARK):
            self.preset_var.set(vals[0] if vals else "")
        self.preset_cb.configure(values=vals)

    def on_save_model(self):
        """把当前界面上的自定义模型(方程/参数/初值/简介等)保存到模型列表

        持久化到本地 user_models.json, 重启后仍可在预设下拉框载入。
        """
        eqs = self._get_equations()
        if not eqs:
            messagebox.showwarning("提示", "请先在方程区输入至少一个方程")
            return
        try:
            varnames = self._get_varnames(len(eqs))
        except ValueError as exc:
            messagebox.showerror("变量错误", str(exc))
            return

        name = simpledialog.askstring(
            "保存模型", "给这个自定义模型起个名字:", initialvalue="我的模型")
        if name is None:
            return
        name = name.strip() or "我的模型"
        # 同名自动加序号, 避免与已有模型冲突
        base_name = name
        i = 2
        while name in models.names():
            name = f"{base_name} ({i})"
            i += 1

        try:
            params = self._get_params()
        except ValueError as exc:
            messagebox.showerror("参数错误", str(exc))
            return
        ic_list = self._get_ic_list()
        ic = list(ic_list[0]) if ic_list else [1.0] * len(varnames)

        bf = self.bf_param_var.get().strip()
        scan_param = bf if (bf and bf in params) else ""
        scan_range = (0.0, 6.0)
        if scan_param:
            try:
                scan_range = (float(self.bf_start_var.get()),
                              float(self.bf_end_var.get()))
            except (ValueError, tk.TclError) as exc:
                # ⚠️ 原来静默回退 (0.0, 6.0) ⇒ 用户以为自定义扫描区间被存下来了,
                #    之后载入该模型会扫错区间。这里显式报错并中止保存。
                messagebox.showerror(
                    "设置错误",
                    f"扫描区间必须是数字(起止值无法解析: {exc})；"
                    f"已中止保存, 请修正后重试")
                return

        pc_var = self.pc_plane_var.get().strip() or "z"
        try:
            pc_val = float(self.pc_val_var.get())
        except Exception:
            pc_val = 0.0
        pc_rec = self.pc_rec_var.get().strip() or varnames[0]
        try:
            t_end = float(self.t_end_var.get())
        except Exception:
            t_end = 300.0
        note = self.note_text.get("1.0", tk.END).strip()

        p = models.Preset(
            name=name, equations=eqs, variables=varnames, params=params,
            ic=ic, t_end=t_end, scan_param=scan_param, scan_range=scan_range,
            pc_var=pc_var, pc_val=pc_val, pc_rec=pc_rec, note=note,
            tags=["用户"],
        )
        ok = models.save_user_model(p)
        self._refresh_presets()
        self.preset_var.set(name)
        self._log(f"[模型] 已保存自定义模型: {name} "
                  f"(方程 {len(eqs)} 条, 参数 {len(params)} 个)")
        if ok:
            messagebox.showinfo(
                "已保存",
                f"模型「{name}」已保存到模型列表,\n"
                f"可在左上角\"预设系统\"下拉框中随时载入。\n"
                f"(同时写入 user_models.json, 重启后仍保留)")
        else:
            messagebox.showwarning(
                "已保存(本次会话)",
                f"模型「{name}」已加入模型列表,\n"
                f"但写入 user_models.json 失败(本次会话内仍可用)。")

    def on_export_models(self):
        """把当前全部自定义模型导出为 .json 文件(换机迁移 / 备份)"""
        if not models.USER_MODELS:
            messagebox.showinfo(
                "导出模型",
                "当前还没有已保存的自定义模型。\n"
                "请先用「保存模型」保存自定义模型, 再导出。")
            return
        path = filedialog.asksaveasfilename(
            title="导出模型为 JSON 文件",
            defaultextension=".json",
            filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")],
            initialfile="dynanasys_models.json")
        if not path:
            return
        try:
            n = models.export_user_models(path)
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        self._log(f"[模型] 已导出 {n} 个自定义模型到: {path}")
        messagebox.showinfo(
            "导出成功",
            f"已导出 {n} 个自定义模型到:\n{path}\n\n"
            f"把该文件复制到另一台机器后, 用「导入模型」即可载入。")

    def on_import_models(self):
        """从 .json 文件导入自定义模型, 合并进现有列表(同名自动改名)"""
        path = filedialog.askopenfilename(
            title="选择模型 JSON 文件",
            filetypes=[("JSON 文件", "*.json"), ("所有文件", "*.*")])
        if not path:
            return
        try:
            added, conflicts = models.import_user_models(path, merge=True)
        except Exception as exc:
            messagebox.showerror("导入失败", f"无法读取该文件:\n{exc}")
            return
        self._refresh_presets()
        msg = f"已从该文件导入 {added} 个模型。"
        if conflicts:
            msg += f"\n其中 {conflicts} 个与现有模型重名, 已自动改名。"
        self._log(f"[模型] {msg}")
        messagebox.showinfo(
            "导入成功",
            msg + "\n\n可在左上角\"预设系统\"下拉框中随时载入。")

    def on_delete_model(self):
        """删除一个自定义模型(从 user_models.json 移除, 内置预设不可删)"""
        if not models.USER_MODELS:
            messagebox.showinfo(
                "删除模型", "当前没有可删除的自定义模型。\n\n"
                "内置预设不受本功能影响。")
            return

        # 弹出选择窗口: 列出全部自定义模型
        dlg = tk.Toplevel(self)
        dlg.title("删除模型")
        dlg.resizable(False, False)
        dlg.transient(self)
        dlg.grab_set()

        ttk.Label(dlg, text="选择要删除的自定义模型:").pack(
            anchor=tk.W, padx=12, pady=(10, 4))
        lb = tk.Listbox(dlg, width=34, height=min(len(models.USER_MODELS), 8),
                        font=("Microsoft YaHei", 10), activestyle="dotbox")
        for p in models.USER_MODELS:
            lb.insert(tk.END, p.name)
        lb.pack(padx=12, pady=4)
        lb.selection_set(0)

        def _do_delete():
            sel = lb.curselection()
            if not sel:
                return
            name = models.USER_MODELS[sel[0]].name
            if not messagebox.askyesno(
                    "确认删除",
                    f"确定要删除模型 \"{name}\" 吗?\n\n此操作不可恢复"
                    f"(如需保留请先「导出模型」备份)。", parent=dlg):
                return
            models.delete_user_model(name)
            self._refresh_presets()
            self._log(f"[模型] 已删除自定义模型: {name}")
            dlg.destroy()

        btn_row = ttk.Frame(dlg)
        btn_row.pack(pady=(4, 10))
        ttk.Button(btn_row, text="删除", command=_do_delete).pack(
            side=tk.LEFT, padx=6)
        ttk.Button(btn_row, text="取消", command=dlg.destroy).pack(
            side=tk.LEFT, padx=6)
        dlg.bind("<Return>", lambda e: _do_delete())
        dlg.bind("<Escape>", lambda e: dlg.destroy())

    def on_identify(self, keep_values=True):
        eqs = self._get_equations()
        if not eqs:
            messagebox.showwarning("提示", "请先在方程区输入至少一个方程")
            return
        try:
            varnames = self._get_varnames(len(eqs))
        except ValueError as exc:
            messagebox.showerror("变量错误", str(exc))
            return
        varnames = self._get_varnames(len(eqs))
        names = scan_parameters(eqs, varnames)
        if self.sys_kind.get() == "sde":
            # 噪声符号 dW / dW1 / dW2 ... 不是待求值的参数, 要从列表剔除,
            # 否则界面会多出一堆 "dW1 = 1.0" 的输入框。
            import re as _re
            names = [n for n in names
                     if not _re.fullmatch(r"dW\d*", n)]
        old = {k: v.get() for k, v in self.param_vars.items()} if keep_values else {}
        self._rebuild_param_entries(names, old)
        if names:
            self._log(f"[识别] 参数: {', '.join(names)}")
        else:
            self._log("[识别] 方程中没有自由参数(可把某个系数改写成参数名)")

    def _rebuild_param_entries(self, names, old):
        for w in self.param_frame.winfo_children():
            w.destroy()
        self.param_vars = {}
        if not names:
            ttk.Label(self.param_frame, text="(无)",
                      foreground="#888").pack(anchor=tk.W)
            return
        for i, nm in enumerate(names):
            r, c = divmod(i, 4)
            cell = ttk.Frame(self.param_frame)
            cell.grid(row=r, column=c, sticky=tk.W, padx=(0, 14), pady=2)
            ttk.Label(cell, text=nm + " =").pack(side=tk.LEFT)
            var = tk.StringVar(value=old.get(nm, "1.0"))
            ttk.Entry(cell, textvariable=var, width=9).pack(side=tk.LEFT)
            self.param_vars[nm] = var

    def on_parse(self, silent=False):
        try:
            system = self._build_system()
        except EquationParseError as exc:
            self.system = None
            self.state_lbl.configure(text="解析失败", foreground="#a00")
            if not silent:
                messagebox.showerror("解析失败", str(exc))
            self._log(f"[错误] {exc}")
            return None
        except Exception as exc:
            self.system = None
            self.state_lbl.configure(text="解析失败", foreground="#a00")
            if getattr(self, "eq_info", None) is not None:
                self._set_eq_info("")
            if not silent:
                messagebox.showerror("错误", str(exc))
            self._log(f"[错误] {exc}")
            return None

        self.system = system
        self.var_list = system.variables
        self.state_lbl.configure(
            text=f"已载入 {system.dim} 维系统 ({'自治' if system.autonomous else '非自治'})",
            foreground="#064")
        self._refresh_choices()
        self._set_info(system.describe())
        if hasattr(system, "n_noise"):
            # 随机系统: sde.equilibria 是模块级函数, 这里不做平衡点展示
            pass
        else:
            self._update_equilibria(system)
        # 随机系统的表达式列表是 exprs_drift(噪声已剥离), 整数阶是 exprs
        exprs = getattr(system, "exprs", None)
        if exprs is None:
            exprs = getattr(system, "exprs_drift", None)
        if exprs is not None:
            self._log(f"[解析] {system.dim} 维系统: " +
                      " ; ".join(f"d{v}/dt={e}" for v, e in
                                 zip(system.variables, exprs)))
        if system.param_names:
            self._log("[解析] 参数: " + ", ".join(
                f"{p}={system.params[p]:g}" for p in system.param_names))
        return system

    def _refresh_choices(self):
        dim = len(self.var_list)
        # 图数随维度变化: 时序 n 张, 相平面 C(n,2) 张, 三维 C(n,3) 张
        if getattr(self, "cb_fast", None):
            n2 = dim * (dim - 1) // 2
            n3 = dim * (dim - 1) * (dim - 2) // 6 if dim >= 3 else 0
            self.cb_fast[0].configure(text=f"时序图 ({dim} 张)")
            self.cb_fast[1].configure(text=f"相平面图 ({n2} 张)")
            self.cb_fast[2].configure(
                text=f"三维相图 ({n3} 张)" if n3 else "三维相图 (需 ≥3 维)")
        opts = list(self.var_list) + [str(i) for i in range(dim)]
        for cb_name in ("pc_plane_cb", "pc_rec_cb",
                        "bif_plane_cb", "bif_rec_cb",
                        "cx_var_cb", "cx_pc_var_cb"):
            cb = getattr(self, cb_name, None)
            if cb is not None:
                cur = cb.get()
                cb.configure(values=opts)
                if cur not in opts:
                    cb.set(opts[0])
        params = list(self.system.param_names) if self.system else []
        for cb_name, var_name in (                                  ("bf_param_cb", "bf_param_var"),
                                  ("le_param_cb", "le_param_var"),
                                  ("basic_lefix_param_cb",
                                   "basic_lefix_param_var"),
                                  ("bif_param_cb", "bif_param_var"),
                                  ("codim_param_cb", "codim_p_var"),
                                  ("a2_param_cb", "a2_param_var"),
                                  ("cont_p_cb", "cont_p_var"),
                                  ("codim2_p1_cb", "codim2_p1_var"),
                                  ("codim2_p2_cb", "codim2_p2_var"),
                                  ("cx_scan_param_cb", "cx_scan_param_var")):
            cb = getattr(self, cb_name, None)
            if cb is not None:
                cur = getattr(self, var_name).get()
                # 分岔扫描 / 分数阶 Lyapunov 谱 额外提供"阶数 α":
                # 分数阶系统的变分方程 D^αΦ=JΦ 依赖阶数, 故 LE 也可按 α 取指定值
                is_frac_sys = bool(
                    getattr(self.system, "is_fractional", False)
                ) if self.system else False
                add_alpha = (cb_name == "bf_param_cb") or \
                            (cb_name in ("le_param_cb",
                                         "basic_lefix_param_cb")
                             and is_frac_sys)
                opts = list(params) + ["α"] if add_alpha else list(params)
                cb.configure(values=opts)
                if params and cur not in opts:
                    cb.set(params[0])

        # 引擎③ 分支延拓: 延续参数下拉 + 解析成功后启用按钮
        _cb = getattr(self, "ocont_param", None)
        if _cb is not None and params:
            if list(_cb.cget("values")) != list(params):
                _cb.configure(values=list(params))
            if _cb.get() not in params:
                _cb.set(params[0])
        _cbtn = getattr(self, "ocont_btn", None)
        if _cbtn is not None and params:
            _cbtn.configure(state=tk.NORMAL)
        # A4 双参数扫描: 默认错开选两个不同参数
        p1cb = getattr(self, "codim2_p1_cb", None)
        p2cb = getattr(self, "codim2_p2_cb", None)
        if p1cb is not None and p2cb is not None and len(params) >= 2:
            if self.codim2_p1_var.get() == self.codim2_p2_var.get():
                p2cb.set(params[1] if self.codim2_p1_var.get() == params[0]
                         else params[0])

    def _set_info(self, text):
        self.sys_info.configure(state=tk.NORMAL)
        self.sys_info.delete("1.0", tk.END)
        self.sys_info.insert("1.0", text)
        self.sys_info.configure(state=tk.DISABLED)

    def _set_eq_info(self, text):
        self.eq_info.configure(state=tk.NORMAL)
        self.eq_info.delete("1.0", tk.END)
        self.eq_info.insert("1.0", text)
        # 宽度随内容自适应: 取最长行的显示宽度 (汉字按 2 计), 限制在 [20, 110]
        lines = text.splitlines() or [""]
        width = max((sum(2 if ord(ch) > 0x2E7F else 1 for ch in l)
                     for l in lines), default=20)
        self.eq_info.configure(width=max(20, min(width + 2, 110)))
        # 「稳定性分析」页的镜像(该页可能尚未构建, 故先判存在)
        mirror = getattr(self, "eq_info_mirror", None)
        if mirror is not None:
            mirror.configure(state=tk.NORMAL)
            mirror.delete("1.0", tk.END)
            mirror.insert("1.0", text)
            mirror.configure(width=max(20, min(width + 2, 110)))
            mirror.configure(state=tk.DISABLED)
        self.eq_info.configure(state=tk.DISABLED)

    def _update_equilibria(self, system):
        """解析成功后计算平衡点并显示在「分析结果」栏

        分数阶(α<1)时改用 Matignon 判据 |arg λ| > απ/2, 并给出临界阶数 α*。
        """
        self._set_eq_info("[平衡点] 正在求解 …")
        self.update_idletasks()
        try:
            frac = bool(getattr(system, "is_fractional", False))
            if frac:
                eqs = fengine.fractional_equilibria(system)
                self._set_eq_info(fengine.format_fractional_equilibria(eqs))
            else:
                eqs = engine.equilibria(system)
                self._set_eq_info(format_equilibria(eqs))
            if eqs:
                self._log(f"[平衡点] 共 {len(eqs)} 个, 已显示在「分析结果」栏"
                          + (" (分数阶判据)" if frac else ""))
        except Exception as exc:
            self._set_eq_info(f"[平衡点] 求解失败: {exc}")
            self._log(f"[平衡点] 求解失败: {exc}")

    # ==================================================================
    # Lyapunov 指数定点计算 (指定参数值列表)
    # ==================================================================
    def _lefix_result_to(self, text, w):
        w.configure(state=tk.NORMAL)
        w.delete("1.0", tk.END)
        w.insert("1.0", text)
        w.configure(state=tk.DISABLED)

    def on_basic_le_fixed(self):
        """稳定性分析页 LE 定点计算入口 (结果写回该页 basic_lefix_result)"""
        self._run_le_fixed(self.basic_lefix_param_var, self.basic_lefix_vals_var,
                           self.basic_lefix_result, self.basic_lefix_btn)

    # ==================================================================
    # Lyapunov 谱收敛检验 (随采样时长 T) —— 评审人要求的可复现证据
    # ==================================================================
    def on_calc_le_convergence(self):
        """收敛检验: 在多个 T_win 下各算一次 Lyapunov 谱, 看是否收敛 + Liouville 校验"""
        if self.worker is not None and self.worker.is_alive():
            messagebox.showwarning("提示", "有分析正在进行, 请先停止或等待完成")
            return
        system = self.on_parse()
        if system is None:
            return
        # 分数阶 (0<α<1) 自本版起已支持 Lyapunov 指数谱: 统一入口
        # engine.lyapunov_spectrum 自动转交 fengine (Caputo PECE +
        # 变分方程 D^αΦ = JΦ + 分段重启 QR), 不再拦截分数阶系统。
        # 注意: 分数阶 LE 是有限时间量, 收缩方向渐近 → 0,
        # ΣL = ⟨∇·F⟩ 的 Liouville 强自检不适用 (结果中另行标注)。
        raw = self.basic_le_conv_wins_var.get().replace("，", ",")
        tws = []
        for tok in [s for s in raw.split(",") if s.strip()]:
            try:
                v = float(tok)
                if v <= 0:
                    raise ValueError
                tws.append(v)
            except ValueError:
                messagebox.showerror("设置错误", f"T_win '{tok}' 须为正数字")
                return
        if not tws:
            messagebox.showwarning("提示", "请至少给一个 T_win, 如 100,200,400,800")
            return
        try:
            t_trans = float(self.le_trans_var.get())
            dt = float(self.le_dt_var.get())
        except ValueError:
            messagebox.showerror("设置错误", "瞬态时长/步长必须为数字")
            return
        ic_list = self._get_ic_list()
        ic = ic_list[0] if ic_list else [0.95, 0.95, 0.0]

        self.token = CancelToken()
        self.token.set_progress_cb(lambda frac, msg: self.msgq.put(
            ("progress", frac, msg)))
        self._lefix_result_to("收敛检验中 …\n" + ", ".join(f"T={v:g}" for v in tws),
                              self.basic_lefix_result)
        self.basic_le_conv_btn.configure(state=tk.DISABLED)
        self._log(f"[LE 收敛] T_win={tws}, T_trans={t_trans:g}, dt={dt:g}")

        def work():
            from dynanasys import engine, plotting
            try:
                data = engine.lyapunov_convergence(
                    system, tws, ic=ic, t_trans=t_trans, dt=dt,
                    token=self.token)
                lines = ["=== Lyapunov 谱收敛性检验 (随采样时长 T) ===",
                         f"T_trans={t_trans:g}, dt={dt:g}, "
                         f"ic=({', '.join(f'{v:g}' for v in ic)})", ""]
                hdr = (f"{'T_win':>8} " +
                       " ".join(f"L{k+1:>10}" for k in range(system.dim)) +
                       f" {'ΣL':>10} {'⟨∇·F⟩':>10} {'|Δ|':>9}  判读")
                lines.append(hdr)
                lines.append("-" * len(hdr))
                le_rows, avg_rows = [], []
                for rec in data:
                    if rec["le"] is None:
                        lines.append(f"{rec['t_win']:>8.0f}  (失败/发散)")
                        continue
                    le = rec["le"]
                    le_rows.append(le)
                    avg_rows.append(rec["avg_div"])
                    row = " ".join(f"{le[k]:>+10.4f}" for k in range(system.dim))
                    ad = rec["avg_div"]
                    ad_s = f"{ad:>+10.4f}" if ad == ad else f"{'nan':>10}"
                    de = rec["liouville_err"]
                    de_s = f"{abs(de):>9.4f}" if de == de else f"{'nan':>9}"
                    kind, _ = classify_lyapunov(le)
                    lines.append(f"{rec['t_win']:>8.0f} {row} "
                                 f"{rec['sum_le']:>+10.4f} {ad_s} {de_s}  {kind}")
                lines.append("")
                ok = [r for r in data if r["le"] is not None]
                if len(ok) >= 2:
                    l1 = [r["le"][0] for r in ok]
                    drift = max(l1) - min(l1)
                    lines.append(
                        f"收敛判读: L1 在所列 T 上漂移 {drift:+.4f}"
                        f"({'已收敛' if drift < 0.01 else '仍漂移, 建议加长 T'}); "
                        f"自治连续流必含一个精确零指数(沿流方向), "
                        f"在排序谱中表现为某个 Lᵢ→0(对 3 维系统常是中间的 L2)。")
                if getattr(system, "is_fractional", False):
                    lines.append("注: 分数阶 (α<1) 收缩方向按 t^(−α) 代数衰减, "
                                 "Σλᵢ = ⟨∇·F⟩ 的 Liouville 强自检不成立; "
                                 "表中 ⟨∇·F⟩ 与 |Δ| 已置为 nan, 请勿据此判错。")
                else:
                    lines.append("Liouville 检验: Σλᵢ 与 ⟨∇·F⟩ 偏差 |Δ| 应 ≪ 1; "
                                 "若偏大, 检查发散/积分步长。")
                figs = []
                if len(le_rows) >= 2:
                    try:
                        figs = plotting.plot_lyapunov_convergence(
                            [r["t_win"] for r in ok],
                            np.vstack(le_rows),
                            avg_divs=np.array(avg_rows))
                    except Exception as exc:
                        lines.append(f"[绘图跳过] {exc}")
                self.msgq.put(("leconv", "\n".join(lines), figs))
            except RuntimeError as exc:
                if "中止" in str(exc):
                    self.msgq.put(("leconv", "[已中止] 收敛检验", []))
                else:
                    self.msgq.put(("leconv", f"[错误] {exc}", []))
            except Exception as exc:
                self.msgq.put(("leconv", f"[错误] {exc}", []))

        threading.Thread(target=work, daemon=True).start()

    def _run_le_fixed(self, pvar, vvar, result_w, btn_w):
        """对给定的一组参数值 (c1, c2, ...) 逐点计算 Lyapunov 谱

        pvar/vvar 为指定的参数名/数值变量; result_w/btn_w 为结果控件与按钮。
        基础性分析页与稳定性分析页共用本核心, 仅目标控件不同。
        """
        if self.worker is not None and self.worker.is_alive():
            messagebox.showwarning("提示", "有分析正在进行, 请先停止或等待完成")
            return
        system = self.on_parse()
        if system is None:
            return
        # 分数阶 (0<α<1) 自本版起已支持 Lyapunov 指数谱: 统一入口
        # engine.lyapunov_spectrum 自动转交 fengine (Caputo PECE +
        # 变分方程 D^αΦ = JΦ + 分段重启 QR), 不再拦截分数阶系统。
        # 注意: 分数阶 LE 是有限时间量, 收缩方向渐近 → 0,
        # ΣL = ⟨∇·F⟩ 的 Liouville 强自检不适用 (结果中另行标注)。
        pname = pvar.get().strip()
        if not pname:
            messagebox.showwarning("提示", "该系统没有参数, 无法计算 Lyapunov 指数")
            return
        # 「指定参数」可以是具体参数名, 也可以是阶数 α(仅分数阶系统):
        # 选 α 时「参数的数值」填若干 0<α≤1 的值, 逐值给出该阶数下的 LE 谱。
        is_alpha = fengine.is_alpha_name(pname)
        if is_alpha:
            if not getattr(system, "is_fractional", False):
                messagebox.showerror(
                    "参数错误",
                    "阶数 α 只对分数阶系统有意义；当前系统的阶数全为 1")
                return
        elif pname not in system.param_names:
            messagebox.showerror(
                "参数错误", f"参数 {pname} 不在系统参数 {system.param_names} 中")
            return
        raw = vvar.get().replace("，", ",")
        vals = []
        for tok in [s for s in raw.split(",") if s.strip()]:
            try:
                v = float(tok)
            except ValueError:
                messagebox.showerror("参数错误", f"参数值 '{tok}' 无法解析为数字")
                return
            if is_alpha and not (0.0 < v <= 1.0):
                messagebox.showerror(
                    "参数错误", f"阶数 α 须落在 (0, 1] 内，收到 {v:g}")
                return
            vals.append(v)
        if not vals:
            messagebox.showwarning("提示", "请至少给出一个参数值, 如 1,2,3,4")
            return
        try:
            t_trans = float(self.le_trans_var.get())
            t_win = float(self.le_win_var.get())
            dt = float(self.le_dt_var.get())
        except ValueError:
            messagebox.showerror("设置错误", "瞬态/采样时长/步长必须为数字")
            return
        ic_list = self._get_ic_list()
        ic = ic_list[0] if ic_list else [0.95, 0.95, 0.0]

        self.token = CancelToken()
        self.token.set_progress_cb(lambda frac, msg: self.msgq.put(
            ("progress", frac, msg)))
        self._lefix_result_to(f"参数 {pname} = {raw}\n正在计算 Lyapunov 指数 …",
                              result_w)
        btn_w.configure(state=tk.DISABLED)
        self._lefix_target = (result_w, btn_w)
        self._log(f"[LE 定点] {pname} = {vals}, "
                  f"T_trans={t_trans:g}, T_win={t_win:g}, dt={dt:g}")

        def work():
            try:
                _, le = engine.lyapunov_spectrum(
                    system, pname, param_values=vals,
                    ic=ic, t_trans=t_trans, t_win=t_win, dt=dt,
                    token=self.token,
                    phi_delayed=self.le_phi_delayed.get())
                lines = ["计算结果:"]
                if is_alpha:
                    lines.append(
                        "注: 指定参数为阶数 α —— 每一行对应一个 α 的 LE 谱; "
                        "分数阶 LE 为有限时间量, 收缩方向随窗口代数衰减。")
                if getattr(system, "is_fractional", False):
                    lines.append("注: 分数阶 (α<1) LE 为有限时间指数 (Caputo PECE + "
                                 "变分方程 D^αΦ = JΦ + 分段重启 QR); 收缩方向渐近 → 0, "
                                 "ΣL = ⟨∇·F⟩ 的 Liouville 强自检不适用。")
                for c, row in zip(vals, le):
                    ls = ", ".join(f"L{k+1}={row[k]:+.4f}"
                                   for k in range(len(row)))
                    kind, desc = classify_lyapunov(row)
                    tag = f"  ({kind})"
                    d = kaplan_yorke_dimension(row)
                    sl = float(sum(row))
                    lines.append(f"参数{pname}={c:g}")
                    lines.append(f"    {ls}{tag}")
                    lines.append(f"    ΣL={sl:+.4f}   维数 D_L={d:.4f}")
                    if desc:
                        lines.append(f"    判读: {desc}")
                self.msgq.put(("lefix", "\n".join(lines)))
            except RuntimeError as exc:
                if "中止" in str(exc):
                    self.msgq.put(("lefix", "[已中止] Lyapunov 指数计算"))
                else:
                    self.msgq.put(("lefix", f"[错误] {exc}"))
            except Exception as exc:
                self.msgq.put(("lefix", f"[错误] {exc}"))

        threading.Thread(target=work, daemon=True).start()

    # ------------------------------------------------------------------
    # 稳定性分析页 (v3.4.2 新增, 位于「绘图设置」之后)
    # 汇集"纯分析"功能; 与「基础性分析」页的 LE/K-Y 控件相互独立、各用各的变量。
    # ------------------------------------------------------------------
    def _build_basic_tab(self, nb):
        """稳定性分析页 (v3.4.2 新增)

        布局(可拖拽分栏 + 上下严格对齐):
          整页 = 纵向 PanedWindow (上下可拖)
            上行 = 两列网格 (列宽 uniform 强制等分)
                   左: 分析结果(镜像) + 平衡点处线性化三按钮
                   右: Lyapunov 输入 + Kaplan-Yorke 按钮
            下行 = 同一套两列网格
                   左: 线性化共用结果框
                   右: 上 = LE 定点谱结果框(grid row0 weight=1, 吃满富余)
                       下 = Kaplan-Yorke 结果框(row1 无 weight, 贴底)
          上下竖向分界由同一套 uniform 列宽决定 -> 永远对齐。

        设计要点:
          * 四个计算类功能共用左下的**常驻结果区**, 不再弹 Toplevel;
            「计算」菜单里的同名项保持原样(仍弹窗), 两条路互不影响。
          * 本页的 LE 控件使用独立变量名 (basic_lefix_*), 与「基础性分析」
            页的 lefix_* 互不干扰、各自可独立计算(满足"原位保留")。
          * 所有结果框 width/height 设成 1 只把需求尺寸压到最小, 实际
            显示靠 grid/expand 撑满, 窗口不必为了页签变得很大。
        """
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="稳定性分析")
        self.basic_tab = f

        # ===== 整页纵向可拖拽分栏 =====
        vsplit = ttk.PanedWindow(f, orient=tk.VERTICAL)
        vsplit.pack(fill=tk.BOTH, expand=True)
        top = ttk.Frame(vsplit)
        bottom = ttk.Frame(vsplit)
        vsplit.add(top, weight=0)          # 初始只占自身需求高度
        vsplit.add(bottom, weight=1)       # 输出区吃掉全部富余高度
        self.basic_vsplit = vsplit
        for _host in (top, bottom):
            _host.columnconfigure(0, weight=1, uniform="basiccol")
            _host.columnconfigure(1, weight=1, uniform="basiccol")
            _host.rowconfigure(0, weight=1)

        leftcol = ttk.Frame(top, padding=(0, 0, 6, 0))
        leftcol.grid(row=0, column=0, sticky="nsew")
        rightcol = ttk.Frame(top, padding=(6, 0, 0, 0))
        rightcol.grid(row=0, column=1, sticky="nsew")

        from tkinter.scrolledtext import ScrolledText

        # ---------- 分析结果 (镜像「系统定义」页) ----------
        ef = ttk.LabelFrame(leftcol, text="分析结果 (与「系统定义」页同步, F9 后自动计算)")
        ef.pack(fill=tk.X)
        self.eq_info_mirror = tk.Text(ef, height=4, width=46,
                                      font=("Consolas", 10),
                                      relief=tk.FLAT, bg="#f6f6f6",
                                      fg="#8a1f1f")
        self.eq_info_mirror.pack(anchor=tk.W)
        self.eq_info_mirror.configure(state=tk.DISABLED)

        # ---------- 平衡点处线性化 ----------
        lf = ttk.LabelFrame(
            leftcol,
            text="平衡点处线性化 (符号雅可比; 特征多项式与特征值在各平衡点处求值)")
        lf.pack(fill=tk.X, pady=(8, 0))

        btns = ttk.Frame(lf)
        btns.pack(fill=tk.X)
        self.jac_btn = tk.Button(btns, text="雅可比矩阵", relief=tk.FLAT,
                                padx=8, cursor="hand2",
                                command=self.on_basic_jacobian)
        self.jac_btn.pack(side=tk.LEFT)
        self.cp_btn = tk.Button(btns, text="特征多项式", relief=tk.FLAT,
                               padx=8, cursor="hand2",
                               command=self.on_basic_charpoly)
        self.cp_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.ev_btn = tk.Button(btns, text="特征值", relief=tk.FLAT,
                                padx=8, cursor="hand2",
                                command=self.on_basic_eigen)
        self.ev_btn.pack(side=tk.LEFT, padx=(6, 0))
        self.bcopy_btn = tk.Button(btns, text="复制结果", relief=tk.FLAT,
                                   padx=8, cursor="hand2",
                                   command=self._basic_copy)
        self.bcopy_btn.pack(side=tk.RIGHT)

        # ---------- Lyapunov 指数计算 (本页独立控件, 不复用分析页) ----------
        lfx = ttk.LabelFrame(rightcol, text="Lyapunov 指数计算")
        lfx.pack(fill=tk.X)
        self._grid_row(lfx, 0, "指定参数:", "basic_lefix_param", [], "",
                       width=10,
                       second_label="参数的数值:", second_key="basic_lefix_vals",
                       second_default="1,2,3,4", second_width=16)
        act = ttk.Frame(lfx)
        act.grid(row=1, column=0, columnspan=4, sticky=tk.W, pady=(4, 0))
        self.basic_lefix_btn = tk.Button(act, text="计算 LE 指数",
                                   bg="#2e7d32", fg="white",
                                   activebackground="#1b5e20",
                                   activeforeground="white",
                                   relief=tk.FLAT, padx=10, cursor="hand2",
                                   command=self.on_basic_le_fixed)
        self.basic_lefix_btn.pack(side=tk.LEFT)
        ttk.Label(act, text=" 瞬态/采样时长/步长 沿用「基础性分析」页谱设置",
                  foreground="#666").pack(side=tk.LEFT)

        # ---------- 收敛检验 (随采样时长 T) ----------
        convf = ttk.Frame(lfx)
        convf.grid(row=2, column=0, columnspan=4, sticky=tk.W, pady=(4, 0))
        ttk.Label(convf, text="收敛 T_win:").pack(side=tk.LEFT)
        self.basic_le_conv_wins_var = tk.StringVar(value="100,200,400,800")
        tk.Entry(convf, textvariable=self.basic_le_conv_wins_var, width=18,
                 relief=tk.GROOVE).pack(side=tk.LEFT, padx=(2, 4))
        self.basic_le_conv_btn = tk.Button(convf, text="收敛检验 (随 T)",
                                     bg="#6a1b9a", fg="white",
                                     activebackground="#4a148c",
                                     activeforeground="white",
                                     relief=tk.FLAT, padx=10, cursor="hand2",
                                     command=self.on_calc_le_convergence)
        self.basic_le_conv_btn.pack(side=tk.LEFT)
        ttk.Label(convf, text=" 自动校验 Liouville (ΣL=⟨∇·F⟩)",
                  foreground="#666").pack(side=tk.LEFT)

        # ---------- Kaplan-Yorke 维数 ----------
        kf = ttk.LabelFrame(rightcol, text="Kaplan-Yorke 维数")
        kf.pack(fill=tk.X, pady=(8, 0))
        kact = ttk.Frame(kf)
        kact.pack(fill=tk.X)
        self.ky_btn = tk.Button(kact, text="计算 D_KY", bg="#1565c0",
                                fg="white", activebackground="#0d47a1",
                                activeforeground="white",
                                relief=tk.FLAT, padx=10, cursor="hand2",
                                command=self.on_basic_ky)
        self.ky_btn.pack(side=tk.LEFT)
        ttk.Label(kact, text=" 用当前参数与初值的单点谱",
                  foreground="#666").pack(side=tk.LEFT)

        # ===== 下半: 输出区 (与上半共用同一套两列网格, 竖向分界严格对齐) =====
        out_lf = ttk.LabelFrame(
            bottom, text="结果 (雅可比矩阵 / 特征多项式 / 特征值)")
        out_lf.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.basic_result = ScrolledText(out_lf, font=("Consolas", 10),
                                          relief=tk.GROOVE,
                                          bg="#f8f8f8", fg="#1a1a1a",
                                          width=1, height=1, wrap=tk.NONE)
        self.basic_result.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.basic_result.configure(state=tk.DISABLED)
        self._basic_result_text = ""

        out_r = ttk.Frame(bottom)
        out_r.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.basic_out_r = out_r

        ky_pane = ttk.LabelFrame(out_r, text="结果 · Kaplan-Yorke 维数")
        ky_pane.pack(side=tk.BOTTOM, fill=tk.X)
        self.ky_result = ScrolledText(ky_pane, font=("Consolas", 10),
                                      relief=tk.GROOVE, bg="#f4f8ff",
                                      fg="#0d3c78", width=1, height=3,
                                      wrap=tk.NONE)
        self.ky_result.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.ky_result.configure(state=tk.DISABLED)

        le_pane = ttk.LabelFrame(out_r, text="结果 · Lyapunov 指数谱 (定点)")
        le_pane.pack(side=tk.TOP, fill=tk.BOTH, expand=True, pady=(0, 6))
        self.basic_lefix_result = ScrolledText(le_pane, font=("Consolas", 10),
                                         relief=tk.GROOVE,
                                         bg="#fdf6f6", fg="#8a1f1f",
                                         width=1, height=1, wrap=tk.NONE)
        self.basic_lefix_result.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.basic_lefix_result.configure(state=tk.DISABLED)

    # ------------------------------------------------------------------
    # 周期性分析页 (v3.5.0 新增, 位于「稳定性分析」之后)
    # ------------------------------------------------------------------
    def _build_bifurcation_tab(self, nb):
        """周期性分析页

        回答用户最关心的两个问题:
          1. 扫描参数在哪些区间上是 稳定不动点 / 周期1 / 周期2 / ... / 混沌?
          2. 参数约等于多少时发生分岔?

        布局(与「稳定性分析」页同一套路: 纵向 PanedWindow + 两列网格)
          上行 = 左「扫描与截面」(控件取名/顺序对齐「基础性分析」页的
                 分岔图组 + 庞加莱组) / 右「判定参数」+「精确定位·引擎②」
                 **并排**两列 + 操作按钮
          下行 = 结果框(周期区间表 + 分岔点)

        算法见 dynanasys/bifscan.py (引擎①, 几何法):
          庞加莱截面交点 -> 单连接聚类 -> 簇数即周期数。
        精确定位见 dynanasys/bifpoint.py (引擎②):
          不动点→周期轨 走平衡点特征值延拓 (Hopf);
          周期 n→周期 m 走 Newton 打靶 + Floquet 乘子 + 沿参数延拓。
        """
        f = ttk.Frame(nb, padding=8)
        nb.add(f, text="周期性分析")
        self.bifurcation_tab = f

        ttk.Label(
            f,
            text="扫描一个参数, 给出「哪些区间是稳定不动点 / 周期1 / 周期2 / … / 混沌」"
                 "并标出分岔点位置。算法: 庞加莱截面交点聚类 —— 周期 n 轨"
                 "恰好与截面交于 n 个不同的点。",
            foreground="#555", justify=tk.LEFT,
            wraplength=520).pack(anchor=tk.W, pady=(0, 6))

        vsplit = ttk.PanedWindow(f, orient=tk.VERTICAL)
        vsplit.pack(fill=tk.BOTH, expand=True)
        top = ttk.Frame(vsplit)
        bottom = ttk.Frame(vsplit)
        vsplit.add(top, weight=0)
        vsplit.add(bottom, weight=1)
        top.columnconfigure(0, weight=1, uniform="bifcol")
        top.columnconfigure(1, weight=1, uniform="bifcol")
        bottom.columnconfigure(0, weight=1)
        # row0 weight=1: 结果 LabelFrame 吃满下行**全部**富余高度,
        # 否则它只按自身需求高度(标题+1 行文本)显示, 下面留一片空白
        # (与「稳定性分析」页修过的同一个坑: 只给 column 权重,
        #  没给 row 权重 -> sticky="nsew" 也无从伸展)。
        bottom.rowconfigure(0, weight=1)
        top.rowconfigure(0, weight=1)

        leftcol = ttk.Frame(top, padding=(0, 0, 6, 0))
        leftcol.grid(row=0, column=0, sticky="nsew")
        rightcol = ttk.Frame(top, padding=(6, 0, 0, 0))
        rightcol.grid(row=0, column=1, sticky="nsew")

        # ---------- 扫描与截面 (控件顺序对齐「基础性分析」页) ----------
        sf = ttk.LabelFrame(leftcol, text="扫描与截面")
        sf.pack(fill=tk.X)
        self._grid_row(sf, 0, "扫描参数:", "bif_param", [], "", width=10)
        self._grid_row(sf, 1, "范围:", "bif_start", None, "0", width=8,
                       second_label="到", second_key="bif_end",
                       second_default="6")
        self._grid_row(sf, 2, "步数:", "bif_steps", None, "50", width=8)
        self._grid_row(sf, 3, "截面变量:", "bif_plane",
                       ["z", "y", "x", "0", "1", "2"], "z", width=8,
                       second_label="截面值:", second_key="bif_val",
                       second_default="0.0")
        self._grid_row(sf, 4, "穿越方向:", "bif_dir",
                       ["up", "down", "both"], "up", width=8)
        self._grid_row(sf, 5, "记录变量:", "bif_rec",
                       ["x", "y", "z", "0", "1", "2"], "x", width=8)
        self._grid_row(sf, 6, "瞬态/采样时长:", "bif_trans", None, "500",
                       width=8, second_label="", second_key="bif_win",
                       second_default="1500")
        self._grid_row(sf, 7, "步长 dt:", "bif_dt", None, "0.005", width=8)
        ttk.Label(sf, foreground="#666",
                  text="步数=区间被分成的段数(实际点数=步数+1); "
                       "瞬态要足够长, 否则未收敛的振荡会被误判为周期轨").grid(
            row=8, column=0, columnspan=4, sticky=tk.W, pady=(2, 0))

        # 方案 A: 以平衡点为截面(修复收敛段空白)。默认不选中=原 z=0 方案;
        # 选中后复用「庞加莱截面组」的截面轴/记录轴设置, 把截面卡在平衡点坐标上。
        self.bif_eq_section_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            sf, text="以平衡点为截面（收敛段）",
            variable=self.bif_eq_section_var).grid(
            row=9, column=0, columnspan=4, sticky=tk.W, pady=(2, 0))

        # 能力边界提示(不改任何判定逻辑): 本页引擎依赖经典 Floquet 理论,
        # 对分数阶系统一律拒绝; α 分岔走「基础性分析」页的分岔扫描。
        ttk.Label(sf, foreground="#666", wraplength=340, justify=tk.LEFT,
                  text="仅整数阶：本页用庞加莱映射 + Floquet 乘子，分数阶"
                       "系统（α<1）没有经典单值性矩阵，会被拒绝。"
                       "要以 α 作分岔参数，请到「基础性分析 → 分岔图」"
                       "把「扫描参数」选成 α"
                  ).grid(row=10, column=0, columnspan=4, sticky=tk.W,
                         pady=(2, 0))

        # ---------- 右栏上排: 「判定参数」与「精确定位」**并排**两列 ----------
        # 两者竖着堆时右栏比左栏高出约 120px —— 那部分高度是纯浪费,
        # 而结果框的高度 = 整页高度 − 上行控件区高度, 于是结果框白白矮 120px。
        # 并排后上行从 ~400px 降到 ~280px, 富余全部回到结果框。
        r2 = ttk.Frame(rightcol)
        r2.pack(fill=tk.X)
        r2.columnconfigure(0, weight=1, uniform="bifr")
        r2.columnconfigure(1, weight=1, uniform="bifr")

        # ---------- 判定参数 ----------
        jf = ttk.LabelFrame(r2, text="判定参数")
        jf.grid(row=0, column=0, sticky="nsew", padx=(0, 4))
        self._grid_row(jf, 0, "聚类容差(相对):", "bif_tol", None, "1e-3",
                       width=10)
        self._grid_row(jf, 1, "混沌阈值(簇数≥):", "bif_pmax", None, "40",
                       width=10)
        self._grid_row(jf, 2, "丢弃前段比例:", "bif_discard", None, "0.4",
                       width=10)
        self._grid_row(jf, 3, "窄段精修轮数:", "bif_passes", None, "2",
                       width=10)
        ttk.Label(jf, foreground="#666", wraplength=280, justify=tk.LEFT,
                  text="容差 = 该值 × 参考尺度; 精修 = 单点段用成倍\n"
                       "时长重算(填 0 关闭)").grid(
            row=4, column=0, columnspan=4, sticky=tk.W, pady=(2, 0))

        # ---------- 精确定位 (引擎②) ----------
        ef2 = ttk.LabelFrame(r2, text="精确定位 · 引擎②")
        ef2.grid(row=0, column=1, sticky="nsew", padx=(4, 0))
        self.bif_only_sharp = tk.BooleanVar(value=True)
        ttk.Checkbutton(ef2, text="只处理可信段 (★)",
                        variable=self.bif_only_sharp).pack(anchor=tk.W)
        # 扫描时顺带把每个区间的稳定性指标算出来, 直接排在区间表里
        # 周期轨 → 非平凡 Floquet 乘子之模 |μ|; 稳定不动点 → 平衡点 max Re λ
        self.bif_mu = tk.BooleanVar(value=False)
        ttk.Checkbutton(ef2, text="区间表附算稳定性指标 |μ| / Re λ",
                        variable=self.bif_mu).pack(anchor=tk.W)
        # 分岔图标注 (v1.15.0): 把引擎② 精确定位的分岔点画到分岔图上。
        # 默认**不勾选** —— 未勾选时行为与旧版完全一致(零风险)。
        # 数据源是 Newton 打靶 + Floquet 乘子, 不是网格扫描的交点聚类,
        # 所以标注位置是精确值, 可直接写进论文。
        self.bif_mark = tk.BooleanVar(value=False)
        ttk.Checkbutton(ef2, text="分岔图标注分岔点 (引擎②结果)",
                        variable=self.bif_mark).pack(anchor=tk.W)
        self.bif_mark_pd_only = tk.BooleanVar(value=False)
        self.bif_mark_pd_cb = ttk.Checkbutton(
            ef2, text="    └ 只标倍周期", variable=self.bif_mark_pd_only)
        self.bif_mark_pd_cb.pack(anchor=tk.W)
        self.bif_refine_btn = tk.Button(
            ef2, text="精确定位分岔点", bg="#1565c0", fg="white",
            activebackground="#0d47a1", activeforeground="white",
            relief=tk.FLAT, padx=10, cursor="hand2", state=tk.DISABLED,
            command=self.on_bif_refine)
        self.bif_refine_btn.pack(anchor=tk.W, pady=(4, 0))
        ttk.Label(ef2, foreground="#666", wraplength=280, justify=tk.LEFT,
                  text="先扫描再点它: Newton 打靶 + Floquet 乘子 →\n"
                       "精确值与分岔类型").pack(anchor=tk.W, pady=(2, 0))

        # ---------- 操作按钮 ----------
        act = ttk.Frame(rightcol)
        act.pack(fill=tk.X, pady=(8, 0))
        self.bif_btn = tk.Button(act, text="开始扫描", bg="#2e7d32",
                                 fg="white", activebackground="#1b5e20",
                                 activeforeground="white", relief=tk.FLAT,
                                 padx=12, cursor="hand2",
                                 command=self.on_bif_scan)
        self.bif_btn.pack(side=tk.LEFT)
        self.bif_stop_btn = tk.Button(act, text="停止", relief=tk.FLAT,
                                      padx=10, cursor="hand2",
                                      state=tk.DISABLED,
                                      command=self.on_bif_stop)
        self.bif_stop_btn.pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(act, text="从「基础性分析」导入",
                   command=self.on_bif_import).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(act, text="复制结果",
                   command=self.on_bif_copy).pack(side=tk.RIGHT)
        ttk.Label(rightcol, foreground="#666",
                  text="初值取「系统定义」页「初值」框的第一行").pack(
            anchor=tk.W, pady=(4, 0))

        # ---------- 结果 ----------
        rf = ttk.LabelFrame(bottom, text="结果 · 周期区间表与分岔点")
        rf.grid(row=0, column=0, sticky="nsew")
        from tkinter.scrolledtext import ScrolledText
        self.bif_result = ScrolledText(rf, font=("Consolas", 10),
                                       relief=tk.GROOVE, bg="#f8f8f8",
                                       fg="#1a1a1a", width=1, height=1,
                                       wrap=tk.NONE)
        self.bif_result.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.bif_result.configure(state=tk.DISABLED)
        self._bif_result_text = ""
        self._bif_scan = None         # 最近一次引擎①的扫描结果(供引擎②用)
        self._bif_scan_text = ""      # 引擎①报告文本(引擎②结果追加在后面)
        self._bif_refine_items = None  # v1.15.0 引擎② 结果(供分岔图标注)

        self._build_ocont_frame(f)

    # ------------------------------------------------------------------
    # 平衡点分支延拓 (引擎③ · dynanasys/cont.py)
    # ------------------------------------------------------------------
    def _build_ocont_frame(self, parent):
        """在「周期性分析」页底部挂一个可折叠的分支延拓控件组。

        与上方两个引擎并列但独立: 扫描/精确定位针对**周期轨**,
        本控件针对**平衡点分支**, 二者对象不同故不共用结果框。
        """
        holder = ttk.Frame(parent)
        holder.pack(fill=tk.X, pady=(8, 0))

        head = tk.Frame(holder, bg="#eceff1", relief=tk.FLAT, bd=1)
        head.pack(fill=tk.X)
        self._ocont_open = tk.BooleanVar(value=False)
        tk.Button(head, text="▼ 平衡点分支延拓 (引擎③ · Keller 伪弧长)",
                  bg="#eceff1", relief=tk.FLAT, bd=0, anchor=tk.W,
                  font=("Microsoft YaHei UI", 9, "bold"), fg="#37474f",
                  command=lambda: self._toggle_ocont(holder)).pack(
                      side=tk.LEFT, padx=4, pady=2)
        ttk.Label(head, text="追踪平衡点分支 Γ = {(μ, x*)}, 越过折点, "
                             "定位 fold / branch point / Hopf / 零特征值点",
                  foreground="#607d8b").pack(side=tk.LEFT, padx=(8, 0))

        self._ocont_body = ttk.Frame(holder)
        # 默认收起: 避免给已经很满的上半部分再加视觉负担

        body = self._ocont_body
        cols = ttk.Frame(body)
        cols.pack(fill=tk.X, pady=(6, 0))

        c1 = ttk.LabelFrame(cols, text="延拓设置", padding=6)
        c1.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(c1, text="延续参数").grid(row=0, column=0, sticky=tk.W)
        self.ocont_param = ttk.Combobox(c1, width=12, state="readonly")
        self.ocont_param.grid(row=0, column=1, sticky=tk.W, padx=(4, 12))
        ttk.Label(c1, text="起点 μ").grid(row=1, column=0, sticky=tk.W)
        self.ocont_mu0 = tk.StringVar(value="0.5")
        ttk.Entry(c1, textvariable=self.ocont_mu0, width=14).grid(
            row=1, column=1, sticky=tk.W, padx=(4, 12))
        ttk.Label(c1, text="终点 μ").grid(row=2, column=0, sticky=tk.W)
        self.ocont_mu1 = tk.StringVar(value="-0.5")
        ttk.Entry(c1, textvariable=self.ocont_mu1, width=14).grid(
            row=2, column=1, sticky=tk.W, padx=(4, 12))

        c2 = ttk.LabelFrame(cols, text="平衡点初值(留空取当前初值)", padding=6)
        c2.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 0))
        ttk.Label(c2, text="x* =").grid(row=0, column=0, sticky=tk.W)
        self.ocont_guess = tk.StringVar(value="")
        ttk.Entry(c2, textvariable=self.ocont_guess, width=16).grid(
            row=0, column=1, sticky=tk.W, padx=(4, 8))
        ttk.Label(c2, text="用逗号或空格分隔各分量",
                  foreground="#888").grid(
            row=1, column=0, columnspan=2, sticky=tk.W)

        c3 = ttk.LabelFrame(cols, text="数值", padding=6)
        c3.pack(side=tk.LEFT, fill=tk.Y, padx=(8, 0))
        ttk.Label(c3, text="弧长步长").grid(row=0, column=0, sticky=tk.W)
        self.ocont_ds = tk.StringVar(value="0.02")
        ttk.Entry(c3, textvariable=self.ocont_ds, width=8).grid(
            row=0, column=1, sticky=tk.W, padx=(4, 10))
        ttk.Label(c3, text="最大驻点").grid(row=1, column=0, sticky=tk.W)
        self.ocont_maxp = tk.StringVar(value="400")
        ttk.Entry(c3, textvariable=self.ocont_maxp, width=8).grid(
            row=1, column=1, sticky=tk.W, padx=(4, 10))

        self.ocont_btn = tk.Button(
            c3, text="▶ 开始延拓", bg="#2e7d32", fg="white",
            relief=tk.FLAT, command=self.on_ocont_run)
        self.ocont_btn.grid(row=2, column=0, columnspan=2, sticky=tk.EW,
                           pady=(6, 0))
        self.ocont_btn.configure(state=tk.DISABLED)

        from tkinter.scrolledtext import ScrolledText
        rf = ttk.LabelFrame(body, text="延拓报告 · 分岔点清单")
        rf.pack(fill=tk.BOTH, expand=True, pady=(6, 0))
        self.ocont_result = ScrolledText(rf, font=("Consolas", 10),
                                        relief=tk.GROOVE, bg="#f8f8f8",
                                        fg="#1a1a1a", width=1, height=10,
                                        wrap=tk.NONE)
        self.ocont_result.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        self.ocont_result.configure(state=tk.DISABLED)
        self._ocont_result_text = ""

    def _toggle_ocont(self, holder):
        """展开/收起延拓控件组"""
        want = not bool(self._ocont_open.get())
        self._ocont_open.set(want)
        if want:
            self._ocont_body.pack(fill=tk.X, pady=(4, 0))
        else:
            self._ocont_body.pack_forget()

    def _set_ocont_result(self, text):
        self._ocont_result_text = text
        self.ocont_result.configure(state=tk.NORMAL)
        self.ocont_result.delete("1.0", tk.END)
        self.ocont_result.insert("1.0", text)
        self.ocont_result.configure(state=tk.DISABLED)

    def _parse_ocont_guess(self, dim):
        """把初值输入框解析为长度 dim 的列表; 留空返回 None"""
        raw = (self.ocont_guess.get() or "").strip()
        if not raw:
            return None
        for sep in (",", "，", ";", " ", "\t"):
            raw = raw.replace(sep, " ")
        parts = [p for p in raw.split() if p]
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            return None
        return vals if len(vals) == dim else None

    def on_ocont_run(self):
        """引擎③: 平衡点分支伪弧长延拓"""
        if self.worker is not None and self.worker.is_alive():
            messagebox.showwarning("提示", "有分析正在进行, 请先停止或等待完成")
            return
        system = self.on_parse()
        if system is None:
            return
        pname = self.ocont_param.get().strip()
        if not pname:
            messagebox.showerror("设置错误", "请选择延拓参数")
            return
        try:
            mu0 = float(self.ocont_mu0.get())
            mu1 = float(self.ocont_mu1.get())
            ds = float(self.ocont_ds.get())
            maxp = int(self.ocont_maxp.get())
        except ValueError:
            messagebox.showerror("设置错误",
                                 "起点/终点/弧长步长必须为数字, 最大驻点为整数")
            return
        if ds <= 0 or maxp < 2:
            messagebox.showerror("设置错误", "弧长步长需 > 0, 最大驻点需 ≥ 2")
            return

        guess = self._parse_ocont_guess(system.dim)
        if guess is None:
            ic_list = self._get_ic_list()
            guess = [float(v) for v in (ic_list[0] if ic_list
                                        else [0.0] * system.dim)]
        self.ocont_btn.configure(state=tk.DISABLED)
        self._set_ocont_result("正在延拓平衡点分支 …\n"
                              f"参数 {pname}: {mu0:g} → {mu1:g}, "
                              f"弧长步长 {ds:g}, 上限 {maxp} 驻点")
        self._log(f"[分支延拓] 开始: {pname} ∈ [{mu0:g}, {mu1:g}]")

        def work():
            try:
                res = cont.continue_branch(
                    system, pname, mu0, mu1, guess, ds0=ds, max_points=maxp,
                    should_stop=lambda: bool(self.token.cancelled))
                text = cont.report(res, system)
                figs = []
                try:
                    figs = cont.branch_figures(res, pname)
                except Exception:            # noqa: BLE001  出图失败不影响数值
                    pass
                self.msgq.put(("ocontrun", text, "ok", figs))
            except ValueError as exc:
                self.msgq.put(("ocontrun", f"\n[错误] {exc}", "err", []))
            except RuntimeError as exc:
                self.msgq.put(("ocontrun", "\n[已中止] " + str(exc), "abort", []))
            except Exception as exc:          # noqa: BLE001
                self.msgq.put(("ocontrun",
                               f"\n[错误] {type(exc).__name__}: {exc}",
                               "err", []))

        self.token = CancelToken()
        self.token.set_progress_cb(lambda frac, msg: self.msgq.put(
            ("progress", frac, msg)))
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()


    def _goto_bifurcation_tab(self):
        """切换到「周期性分析」页签(兼容冻结环境: find 按文字匹配)"""
        for i in range(self.nb.index("end")):
            try:
                label = self.nb.tab(i, "text")
            except tk.TclError:
                continue
            if label == "周期性分析":
                self.nb.select(i)
                return True
        return False

    # ------------------------------------------------------------------
    # 稳定性分析页: 计算按钮 (与「计算」菜单同源, 但结果留在页内)
    # ------------------------------------------------------------------
    def _set_ky_result(self, text):
        """写入「稳定性分析」页的 Kaplan-Yorke 结果框"""
        w = getattr(self, "ky_result", None)
        if w is None:
            return
        w.configure(state=tk.NORMAL)
        w.delete("1.0", tk.END)
        w.insert("1.0", text)
        w.configure(state=tk.DISABLED)

    def _goto_basic_tab(self):
        """切换到「稳定性分析」页签(兼容冻结环境: find 按文字匹配)"""
        for i in range(self.nb.index("end")):
            try:
                label = self.nb.tab(i, "text")
            except tk.TclError:
                continue
            if label == "稳定性分析":
                self.nb.select(i)
                return True
        return False

    def _set_basic_result(self, text):
        """把文本写入稳定性分析页的共用结果区(并留副本供「复制结果」)"""
        self._basic_result_text = text
        self.basic_result.configure(state=tk.NORMAL)
        self.basic_result.delete("1.0", tk.END)
        self.basic_result.insert("1.0", text)
        self.basic_result.configure(state=tk.DISABLED)

    def _basic_copy(self):
        """复制稳定性分析页当前结果区内容到剪贴板"""
        txt = getattr(self, "_basic_result_text", "")
        if not txt.strip():
            messagebox.showinfo("复制", "结果区为空, 请先点上面的按钮计算")
            return
        self.clipboard_clear()
        self.clipboard_append(txt)
        self._log("[稳定性分析] 结果已复制到剪贴板")

    @staticmethod
    def _jacobian_text(system):
        """符号雅可比矩阵文本 (与「计算 → 雅可比矩阵」同源)"""
        jac = getattr(system, "_jac_expr", None)
        if jac is None:
            raise ValueError("系统未提供符号雅可比矩阵")
        lines = [f"符号雅可比矩阵 J (行=方程 f_i, 列=变量 "
                 f"{', '.join(system.variables)}):", ""]
        for i in range(system.dim):
            for j in range(system.dim):
                expr = str(jac[i, j])
                lines.append(f"  ∂({system.exprs[i]})/∂"
                             f"{system.variables[j]} = {expr if expr else '0'}")
            lines.append("")
        if system.param_names:
            lines.append("参数取值: " + ", ".join(
                f"{p}={system.params[p]:g}" for p in system.param_names))
        return "\n".join(lines)

    def on_basic_jacobian(self):
        """稳定性分析页: 雅可比矩阵 (结果写入页内结果区, 不弹窗)"""
        if not self._require_idle():
            return
        try:
            system = self._get_parsed_system()
            self._set_basic_result(self._jacobian_text(system))
            self._log("[稳定性分析] 雅可比矩阵: 已生成 (符号形式)")
        except ValueError as exc:
            messagebox.showwarning("提示", str(exc))

    def on_basic_charpoly(self):
        """稳定性分析页: 各平衡点处特征多项式"""
        if not self._require_idle():
            return
        try:
            system = self._get_parsed_system()
        except ValueError as exc:
            messagebox.showwarning("提示", str(exc))
            return
        eqs = self._equilibria_or_warn(system)
        if not eqs:
            return
        lines = ["各平衡点处 J 的特征多项式p(λ) = det(λI − J):", ""]
        for n, e in enumerate(eqs):
            pt = ", ".join(f"{v:g}" for v in e["point"])
            lines.append(f"平衡点 P{n+1}({pt})  类型: {e['type']}")
            try:
                J = system.jacobian(0.0, np.asarray(e["point"])[None, :])[0]
                coeffs = np.real_if_close(np.poly(J), tol=1000).real
                lines.append(f"  p(λ) = {self._fmt_poly(coeffs)}")
            except Exception as exc:
                lines.append(f"  计算失败: {exc}")
            lines.append("")
        self._set_basic_result("\n".join(lines))
        self._log(f"[稳定性分析] 特征多项式: {len(eqs)} 个平衡点")

    def on_basic_eigen(self):
        """稳定性分析页: 各平衡点处特征值"""
        if not self._require_idle():
            return
        try:
            system = self._get_parsed_system()
        except ValueError as exc:
            messagebox.showwarning("提示", str(exc))
            return
        eqs = self._equilibria_or_warn(system)
        if not eqs:
            return
        lines = ["各平衡点处 J 的特征根 (特征值):", ""]
        for n, e in enumerate(eqs):
            pt = ", ".join(f"{v:g}" for v in e["point"])
            lines.append(f"平衡点 P{n+1}({pt})  类型: {e['type']}")
            for z in np.atleast_1d(e["eigs"]):
                z = complex(z)
                if abs(z.imag) < 1e-12:
                    lines.append(f"    λ = {z.real:+.6f}")
                else:
                    lines.append(f"    λ = {z.real:+.6f} ± "
                                 f"{abs(z.imag):.6f}i")
            lines.append("")
        self._set_basic_result("\n".join(lines))
        self._log(f"[稳定性分析] 特征值: {len(eqs)} 个平衡点")

    def on_basic_ky(self):
        """稳定性分析页: Kaplan-Yorke 维数 (结果写入页内, 不弹窗)"""
        self.on_menu_ky(inline=True)

    # ==================================================================
    # 周期性分析页 (引擎①: 扫描 → 周期区间表; 引擎②: 精确定位)
    # ==================================================================
    def _set_bif_result(self, text):
        self._bif_result_text = text
        self.bif_result.configure(state=tk.NORMAL)
        self.bif_result.delete("1.0", tk.END)
        self.bif_result.insert("1.0", text)
        self.bif_result.configure(state=tk.DISABLED)

    def _bif_running(self, on):
        """扫描中: 禁用「开始扫描」、启用「停止」"""
        self.bif_btn.configure(state=(tk.DISABLED if on else tk.NORMAL))
        self.bif_stop_btn.configure(state=(tk.NORMAL if on else tk.DISABLED))

    def on_bif_import(self):
        """把「基础性分析」页的分岔图组 + 庞加莱组设置搬过来"""
        pairs = [
            ("bif_param_var", "bf_param_var"),
            ("bif_start_var", "bf_start_var"),
            ("bif_end_var", "bf_end_var"),
            ("bif_steps_var", "bf_steps_var"),
            ("bif_plane_var", "pc_plane_var"),
            ("bif_val_var", "pc_val_var"),
            ("bif_dir_var", "pc_dir_var"),
            ("bif_rec_var", "pc_rec_var"),
            ("bif_trans_var", "pc_trans_var"),
            ("bif_win_var", "pc_win_var"),
            ("bif_dt_var", "pc_dt_var"),
        ]
        n = 0
        for dst, src in pairs:
            sv = getattr(self, src, None)
            dv = getattr(self, dst, None)
            if sv is not None and dv is not None:
                dv.set(sv.get())
                n += 1
        # 扫描用的瞬态/采样时长默认比"出图用"的长得多(要等轨道收敛),
        # 若导入的是出图默认值(100/300), 自动放大到扫描推荐值。
        try:
            if float(self.bif_trans_var.get()) < 200:
                self.bif_trans_var.set("500")
            if float(self.bif_win_var.get()) < 800:
                self.bif_win_var.set("1500")
        except ValueError:
            pass
        self._log(f"[周期性分析] 已从「基础性分析」页导入 {n} 项设置")

    def on_bif_stop(self):
        if self.token is not None:
            self.token.cancelled = True
            self._log("[周期性分析] 正在中止扫描 …")

    def on_bif_copy(self):
        txt = getattr(self, "_bif_result_text", "")
        if not txt.strip():
            messagebox.showinfo("复制", "结果区为空, 请先点「开始扫描」")
            return
        self.clipboard_clear()
        self.clipboard_append(txt)
        self._log("[周期性分析] 结果已复制到剪贴板")

    def on_bif_refine(self):
        """引擎②: 对扫描出的每个分岔点做精确定位"""
        if self.worker is not None and self.worker.is_alive():
            messagebox.showwarning("提示", "有分析正在进行, 请先停止或等待完成")
            return
        scan = getattr(self, "_bif_scan", None)
        if scan is None:
            messagebox.showinfo("提示", "请先点「开始扫描」得到周期区间表")
            return
        system = self.on_parse()
        if system is None:
            return
        # 阶数守卫（与 on_bif_scan 同一原则: 宁可拒绝, 不给错数）
        if getattr(system, "is_fractional", False):
            self._set_bif_result("[不支持] " + bifscan.ORDER_ERR.format(
                alpha=getattr(system, "alpha", 1.0),
                orders=", ".join(f"{o:g}" for o in system.orders)))
            messagebox.showwarning(
                "阶数不支持",
                "精确定位依赖 Floquet 乘子 / 不动点特征值，只适用于整数阶系统。\n"
                f"当前阶数 {bifscan.order_note(system)}。\n"
                "请在「系统定义」页把阶数设为 1 后再定位。")
            return
        try:
            t_trans = float(self.bif_trans_var.get())
            t_win = float(self.bif_win_var.get())
            dt = float(self.bif_dt_var.get())
        except ValueError:
            messagebox.showerror("设置错误", "瞬态/采样时长/步长必须为数字")
            return
        ic_list = self._get_ic_list()
        ic = ic_list[0] if ic_list else [0.95, 0.95, 0.0]
        only_sharp = bool(self.bif_only_sharp.get())

        self.token = CancelToken()
        self.token.set_progress_cb(lambda frac, msg: self.msgq.put(
            ("progress", frac, msg)))
        self.bif_refine_btn.configure(state=tk.DISABLED)
        self._set_bif_result(self._bif_scan_text +
                             "\n\n正在精确定位分岔点 …\n"
                             "(Newton 打靶沿参数延拓, 追踪 |μ| 或 Re λ 的过零点)")
        self._log(f"[周期性分析] 引擎② 精确定位: {len(scan['bif_points'])} 个候选"
                  f"{'（仅可信段）' if only_sharp else ''}")

        def work():
            try:
                items = bifpoint.analyze_transitions(
                    scan, system, ic, t_trans=t_trans, t_win=t_win, dt=dt,
                    only_sharp=only_sharp, token=self.token)
                text = bifpoint.format_bifurcation_report(items,
                                                          scan["pname"])
                self.msgq.put(("bifrefine", text, "ok", items))
            except RuntimeError as exc:
                if "中止" in str(exc):
                    self.msgq.put(("bifrefine", "\n[已中止] 精确定位", "abort", None))
                else:
                    self.msgq.put(("bifrefine", f"\n[错误] {exc}", "err", None))
            except Exception as exc:
                import traceback
                tb = traceback.format_exc(limit=3)
                self.msgq.put(("bifrefine", f"\n[错误] {exc}\n\n{tb}", "err", None))

        threading.Thread(target=work, daemon=True).start()

    def on_bif_scan(self):
        """扫描参数区间, 输出周期区间表与分岔点"""
        if self.worker is not None and self.worker.is_alive():
            messagebox.showwarning("提示", "有分析正在进行, 请先停止或等待完成")
            return
        system = self.on_parse()
        if system is None:
            return
        # 阶数守卫: 分数阶系统没有经典单值性矩阵, 直接拒绝而不是给错数
        if getattr(system, "is_fractional", False):
            self._set_bif_result("[不支持] " + bifscan.ORDER_ERR.format(
                alpha=getattr(system, "alpha", 1.0),
                orders=", ".join(f"{o:g}" for o in system.orders)))
            messagebox.showwarning(
                "阶数不支持",
                "周期性分析（庞加莱映射 + Floquet 乘子）只适用于整数阶系统。\n"
                f"当前阶数 {bifscan.order_note(system)}。\n\n"
                "Caputo 分数阶系统有记忆效应、解算子无半群性质，\n"
                "不存在经典单值性矩阵，强行套用会得到错误的分岔点。\n"
                "请在「系统定义」页把阶数设为 1 后再扫描；\n"
                "若要以 α 为分岔参数，请用分数阶引擎的 α 分岔扫描。")
            return
        pname = self.bif_param_var.get().strip()
        if not pname:
            messagebox.showwarning("提示", "该系统没有参数, 无法做分岔扫描")
            return
        if pname not in system.param_names:
            messagebox.showerror(
                "参数错误", f"参数 {pname} 不在系统参数 {system.param_names} 中")
            return
        try:
            p0 = float(self.bif_start_var.get())
            p1 = float(self.bif_end_var.get())
            steps = int(float(self.bif_steps_var.get()))
            plane = self.bif_plane_var.get().strip() or "z"
            pval = float(self.bif_val_var.get())
            direction = self.bif_dir_var.get().strip() or "up"
            rec = self.bif_rec_var.get().strip() or "x"
            t_trans = float(self.bif_trans_var.get())
            t_win = float(self.bif_win_var.get())
            dt = float(self.bif_dt_var.get())
            tol_rel = float(self.bif_tol_var.get())
            pmax = int(float(self.bif_pmax_var.get()))
            discard = float(self.bif_discard_var.get())
            passes = int(float(self.bif_passes_var.get()))
            want_mu = bool(self.bif_mu.get())
        except ValueError as exc:
            messagebox.showerror("设置错误", f"输入无法解析为数字: {exc}")
            return
        if steps < 1:
            messagebox.showerror("设置错误", "步数必须 ≥ 1")
            return
        if dt <= 0 or t_trans < 0 or t_win <= 0:
            messagebox.showerror("设置错误", "步长与时长必须为正数")
            return
        if not (0.0 <= discard < 0.9):
            messagebox.showerror("设置错误", "丢弃前段比例应在 [0, 0.9) 内")
            return

        ic_list = self._get_ic_list()
        ic = ic_list[0] if ic_list else [0.95, 0.95, 0.0]

        self.token = CancelToken()
        self.token.set_progress_cb(lambda frac, msg: self.msgq.put(
            ("progress", frac, msg)))
        self._bif_running(True)
        self._set_bif_result(
            f"正在扫描 {pname} ∈ [{p0:g}, {p1:g}]（{steps + 1} 个点）…\n"
            f"截面 {plane} = {pval:g}, 方向 {direction}, "
            f"瞬态 {t_trans:g} / 采样 {t_win:g}, dt = {dt:g}")
        self._log(f"[周期性分析] 扫描 {pname} ∈ [{p0:g}, {p1:g}]  步数 {steps}, "
                  f"截面 {plane}={pval:g}({direction}), 记录 {rec}, "
                  f"T_trans={t_trans:g}, T_win={t_win:g}, dt={dt:g}")

        def work():
            try:
                scan = bifscan.scan_periods(
                    system, pname, p0, p1, steps,
                    plane_var=plane, plane_val=pval, direction=direction,
                    record_var=rec, ic=ic,
                    base=(t_trans, t_win, dt),
                    refine_passes=passes,
                    tol_rel=tol_rel, pmax_cut=pmax, discard=discard,
                    with_floquet=want_mu, token=self.token)
                text = bifscan.format_scan_report(scan)
                # 留给引擎②: 扫描结果对象 + 报告文本(精修结果追加在后面)
                self._bif_scan = scan
                self._bif_scan_text = text
                self.msgq.put(("bifscan", text, "ok"))
            except RuntimeError as exc:
                if "中止" in str(exc):
                    self.msgq.put(("bifscan", "[已中止] 分岔扫描", "abort"))
                else:
                    self.msgq.put(("bifscan", f"[错误] {exc}", "err"))
            except Exception as exc:
                import traceback
                tb = traceback.format_exc(limit=3)
                self.msgq.put(("bifscan", f"[错误] {exc}\n\n{tb}", "err"))

        threading.Thread(target=work, daemon=True).start()

    # ==================================================================
    # 读取界面输入
    # ==================================================================
    def _get_equations(self):
        txt = self.eq_text.get("1.0", tk.END)
        return [ln.strip() for ln in txt.splitlines() if ln.strip()]

    def _get_varnames(self, n_eq):
        raw = self.var_var.get().strip()
        names = [s.strip() for s in raw.replace(";", ",").split(",") if s.strip()]
        if not names:
            names = ["x", "y", "z", "w"][:n_eq]
        if len(names) != n_eq:
            raise ValueError(f"变量个数({len(names)}) 与方程个数({n_eq}) 不一致")
        return names

    def _get_params(self):
        out = {}
        for k, v in self.param_vars.items():
            s = v.get().strip()
            try:
                out[k] = float(s)
            except ValueError:
                try:
                    out[k] = float(eval(s, {"__builtins__": {}},
                                         {"pi": 3.141592653589793}))
                except Exception:
                    raise ValueError(f"参数 {k} 的取值 '{s}' 不是合法数值")
        return out

    def _get_ic_list(self):
        txt = self.ic_text.get("1.0", tk.END)
        out = []
        for ln in txt.splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                vals = [float(x) for x in ln.replace(";", ",").split(",")]
            except ValueError:
                raise ValueError(f"初值 '{ln}' 无法解析, 请写成 0.95, 0.95, 0")
            out.append(vals)
        if not out:
            out = [[1.0] * len(self.var_list)]
        return out

    def on_sys_kind(self):
        """系统类型切换: 分数阶才启用 α 输入框; 随机系统展开随机设置"""
        kind = self.sys_kind.get()
        if kind == "frac":
            self.alpha_entry.config(state="normal")
            self.alpha_entry.configure(foreground="#000")
            self.alpha_hint.config(
                text="(分数阶: 0<α<1, Caputo+PECE; α 可填多个, 逗号分隔。"
                     "也可直接在方程左端写 D^0.9 x = ...)")
        else:
            # 整数阶/随机系统都把 α 固定为 1 并置灰, 避免误填
            self.alpha_var.set("1")
            self.alpha_entry.config(state="disabled")
            if kind == "int":
                self.alpha_hint.config(
                    text="(整数阶。当前系统类型为整数阶, α 固定为 1。"
                         "要分数阶请选上面的「分数阶」)")
            else:
                self.alpha_hint.config(
                    text="(随机系统: 不确定性来自噪声, 阶数固定为 1。"
                         "要分数阶随机系统请用方程左端 D^0.9 x = ...")
        if kind == "sde":
            self.sde_frame.pack(fill=tk.X, pady=(8, 0),
                                after=self.alpha_hint.master)
        else:
            self.sde_frame.pack_forget()

    def _alpha_kw(self, n_dim=None):
        """读取「阶数 α」输入框 -> ODESystem 的阶数关键字实参

        支持单值(各方程同阶)与逗号分隔的多值(逐方程阶数, 非同阶), 如
        「0.9」「0.9,0.92,0.93」。空或全 1 时不覆盖方程左端写出的阶数。
        """
        if self.sys_kind.get() != "frac":
            return {}
        txt = self.alpha_var.get().strip()
        if not txt:
            return {}
        return parse_orders_text(txt, n_dim)


    def _build_system(self):
        eqs = self._get_equations()
        if not eqs:
            raise EquationParseError("方程为空")
        varnames = self._get_varnames(len(eqs))
        params = self._get_params()
        if self.sys_kind.get() == "sde":
            from dynanasys.sde import StochasticSystem
            return StochasticSystem(eqs, variables=varnames, params=params)
        return ODESystem(eqs, variables=varnames, params=params,
                         **self._alpha_kw(len(eqs)))

    def _fig_size_inch(self):
        """读取图片长度/宽度(版面像素, 100dpi 基准), 换算成英寸元组

        解析失败或数值非法时返回 None (使用各图默认尺寸)。
        """
        try:
            w = float(self.fig_w_var.get())
            h = float(self.fig_h_var.get())
            if w <= 0 or h <= 0:
                return None
            return (w / 100.0, h / 100.0)
        except Exception:
            return None

    def _collect_bif_marks(self):
        """收集分岔点标注数据 (v1.15.0)

        数据来源是**引擎②** 的 Newton 打靶 + Floquet 乘子精确定位结果,
        不是网格扫描的交点聚类 —— 后者在瞬态不足时会把噪声当成分支,
        标出来的"倍周期"位置是错的。

        未勾选「分岔图标注分岔点」-> 返回 None, 出图行为与旧版完全一致。
        勾了但还没跑引擎② -> 同样返回 None(不空标注)。
        """
        try:
            if not bool(self.bif_mark.get()):
                return None
        except Exception:           # noqa: BLE001  控件还没建
            return None
        items = getattr(self, "_bif_refine_items", None)
        if not items:
            return None
        try:
            from dynanasys.bifmark import collect_marks
            return collect_marks(items,
                                 only_doubling=bool(
                                     self.bif_mark_pd_only.get()))
        except Exception as exc:    # noqa: BLE001
            self._log(f"[分岔标注] 收集失败: {exc}")
            return None

    def _collect_config(self):
        def f(var, default):
            try:
                return float(var.get())
            except Exception:
                return default

        def i(var, default):
            try:
                return int(float(var.get()))
            except Exception:
                return default

        def opt_f(var):
            """空串-> None(不设界); 否则取浮点(时间值)"""
            s = var.get().strip()
            if not s:
                return None
            try:
                return float(s)
            except Exception:
                raise ValueError(f"“只画时间区间”填的不是数字: {s!r}")

        def opt_pair(var, name, default=(0.0, 6.0)):
            """解析 '起,止' -> (float, float); 留空则回退默认 (0, 6)"""
            s = var.get().strip()
            if not s:
                return default
            parts = [p.strip() for p in s.split(",")]
            if len(parts) < 2:
                raise ValueError(f"『{name}』需要形如 起,止 (收到 {s!r})")
            return (float(parts[0]), float(parts[1]))

        def _pw_style_csv(key, nmax=3):
            """把「谱线样式」网格里第 j 列的控件按顺序拼成逗号串;
            全空返回 None(走默认)。某个留空时保留空位(下游跳过该项)。"""
            vals = []
            for j in range(nmax):
                v = ""
                for var, jj, k in getattr(self, "pw_style_cols", []):
                    if jj == j and k == key:
                        v = var.get().strip()
                        break
                vals.append(v)
            # 保留全部 nmax 个位(不删空位): 下游按位对应第 i 条曲线,
            # 删掉尾部空位会让“只填前两个”的第三个值错位到第二条
            joined = ",".join(vals)
            return joined if any(vals) else None

        def opt_range(var, name):
            """解析 '起,止' 序列 -> tuple; 留空则返回 None(自适应)"""
            s = var.get().strip()
            if not s:
                return None
            parts = [p.strip() for p in s.replace("，", ",").split(",")]
            if len(parts) < 2:
                raise ValueError(f"『{name}』需要形如 起,止 (收到 {s!r})")
            return (float(parts[0]), float(parts[1]))

        def opt_quad(var, name):
            """解析 'xmin,xmax,ymin,ymax' -> ((x0,x1),(y0,y1))"""
            s = var.get().strip()
            if not s:
                raise ValueError(f"『{name}』未填写")
            parts = [p.strip() for p in s.split(",")]
            if len(parts) != 4:
                raise ValueError(f"『{name}』需要 4 个数 xmin,xmax,ymin,ymax")
            return ((float(parts[0]), float(parts[1])),
                    (float(parts[2]), float(parts[3])))

        return AnalysisConfig(
            ic_list=self._effective_ic_list(),
            t_end=f(self.t_end_var, 300.0),
            n_points=i(self.npts_var, 14000),
            plot_t0=opt_f(self.plot_t0_var),
            plot_t1=opt_f(self.plot_t1_var),
            plot_specs=self._collect_special_specs(),
            ts_ypad=f(self.ts_ypad_var, 0.0),
            do_time=self.do_time.get(),
            do_phase2d=self.do_phase2d.get(),
            do_phase3d=self.do_phase3d.get(),
            phase3d_triples=parse_triple_spec(
                getattr(self, "var_list", []) or [],
                getattr(self, "phase3d_spec_var", tk.StringVar()).get()),
            share_limits=(
                None if getattr(self, "share_limits_var", tk.StringVar()).get()
                == "各自自适应" else
                getattr(self, "share_limits_var", tk.StringVar()).get()),
            do_poincare=self.do_poincare.get(),
            do_bifurcation=self.do_bifurcation.get(),
            do_lyapunov=self.do_lyapunov.get(),
            pc_t_trans=f(self.pc_trans_var, 100.0),
            pc_t_win=f(self.pc_win_var, 300.0),
            pc_dt=f(self.pc_dt_var, 0.005),
            pc_plane_var=self.pc_plane_var.get(),
            pc_plane_val=f(self.pc_val_var, 0.0),
            pc_direction=self.pc_dir_var.get(),
            pc_record_var=self.pc_rec_var.get(),
            pc_as_map=(self.pc_mode_var.get() == "返回映射"),
            pc_multi_ic=self.pc_multi_ic.get(),
            bf_param=self.bf_param_var.get(),
            bf_start=f(self.bf_start_var, 0.0),
            bf_end=f(self.bf_end_var, 6.0),
            bf_steps=i(self.bf_steps_var, 200),
            bf_method=self.bf_method_var.get(),
            bf_mode=self.bf_mode_var.get(),
            bf_t_trans=f(self.bf_trans_var, 100.0),
            bf_t_win=f(self.bf_win_var, 200.0),
            bf_dt=f(self.bf_dt_var, 0.01),
            bf_max_steps=i(self.bf_max_steps_var, 12000),
            # 显示范围: 留空=None(自适应), 只裁坐标轴不影响扫描
            bf_xlim=opt_range(self.bf_xrange_var, "分岔图参数轴显示范围"),
            bf_ylim=opt_range(self.bf_yrange_var, "分岔图记录量显示范围"),
            # v1.15.0 分岔点标注: 引擎② 精确定位结果, 勾选后才传。
            # 未勾选 -> None -> plot_bifurcation 不画任何标注(与旧版一致)。
            bf_marks=self._collect_bif_marks(),
            bf_eq_section=self.bif_eq_section_var.get(),
            le_param=self.le_param_var.get(),
            le_start=f(self.le_start_var, 0.5),
            le_end=f(self.le_end_var, 4.0),
            le_steps=i(self.le_steps_var, 60),
            le_t_trans=f(self.le_trans_var, 50.0),
            le_t_win=f(self.le_win_var, 300.0),
            le_dt=f(self.le_dt_var, 0.005),
            le_phi_delayed=self.le_phi_delayed.get(),
            sd_method=self.sd_method_var.get() or "em",
            sd_n_mc=i(self.sd_nmc_var, 20),
            sd_seed=i(self.sd_seed_var, 20260101),
            sd_dt=f(self.sd_dt_var, 0.005),
            # --- v1.1 扩展分析 ---
            do_power=self.do_power.get(),
            pw_var=(self.pw_var_var.get().strip() or None),
            # 谱线样式: 9 个控件按项拼成逗号分隔串(逐变量)
            pw_color=_pw_style_csv("color"),
            pw_ls=_pw_style_csv("ls"),
            pw_lw=_pw_style_csv("lw"),
            pw_xlim=opt_range(self.pw_xrange_var, "功率谱频率范围"),
            pw_ylim=opt_range(self.pw_yrange_var, "功率谱幅值范围"),
            do_basin=self.do_basin.get(),
            basin_plane=(self.basin_plane_var.get().strip() or None),
            basin_nx=i(self.basin_nx_var, 150),
            basin_ny=i(self.basin_ny_var, 150),
            basin_xr=opt_quad(self.basin_range_var, "吸引子盆范围")[0],
            basin_yr=opt_quad(self.basin_range_var, "吸引子盆范围")[1],
            basin_t_trans=f(self.basin_ttrans_var, 20.0),
            basin_t_end=f(self.basin_tend_var, 60.0),
            basin_dt=f(self.basin_dt_var, 0.005),
            basin_legend_actual=self.basin_legend_actual_var.get(),
            basin_labels=self.basin_labels_var.get().strip(),
            basin_classify=self.basin_classify_var.get(),
            basin_window=i(self.basin_win_var, 1000),
            basin_wstride=i(self.basin_wstride_var, 4),
            do_scan2d=self.do_scan2d.get(),
            scan_p1=(self.scan_p1_var.get().strip() or None),
            scan_p2=(self.scan_p2_var.get().strip() or None),
            scan_v1=opt_pair(self.scan_v1_var, "范围1"),
            scan_v2=opt_pair(self.scan_v2_var, "范围2"),
            scan_metric=self.scan_metric_var.get(),
            scan_n1=i(self.scan_n1_var, 40),
            scan_n2=i(self.scan_n2_var, 40),
            scan_t_trans=f(self.scan_ttrans_var, 40.0),
            scan_t_win=f(self.scan_twin_var, 80.0),
            scan_dt=f(self.scan_dt_var, 0.01),
            scan_record_var=(self.scan_record_var.get().strip() or None),
            scan_plane_var=(self.scan_plane_var.get().strip() or None),
            scan_plane_val=f(self.scan_plane_val_var, 0.0),
            scan_direction=self.scan_dir_var.get(),
            do_boxdim=self.do_boxdim.get(),
            boxdim_vars=(self.boxdim_vars_var.get().strip() or None),
            boxdim_n_sizes=i(self.boxdim_nsizes_var, 14),
            boxdim_sat_frac=f(self.boxdim_sat_var, 0.35),
            predictor=("rectangle" if getattr(self, "sp_predictor_var", None)
                       and "矩形" in self.sp_predictor_var.get()
                       else "trapezoid"),
            outdir=self.outdir_var.get().strip() or DEFAULT_OUTDIR,
            save=self.save_var.get(),
            dpi=i(self.dpi_var, 300),
            fig_size=self._fig_size_inch(),
            style=self._collect_style(),
            basin_eq_styles=self._collect_basin_eq_styles(),
        )

    def _collect_basin_eq_styles(self):
        """收集「平衡点/类别样式」面板的 9 组(E0–E5 + limit cycle/chaos + outside;
        颜色/符号/大小); 留空项不进 dict。槽位索引与盆图标签槽位一一对应
        (6=极限环, 7=混沌, 8=outside)。"""
        from dynanasys import plotting as _pl_bf
        out = []
        for _cv, _mv, _sv in getattr(self, "basin_eq_style_vars", []):
            _c = _cv.get().strip()
            _m = _mv.get().strip()
            _s = _sv.get().strip()
            _d = {}
            if _c:
                _d["color"] = _c
            if _m:
                _d["marker"] = _pl_bf.SCATTER_MARKERS.get(_m, ("o",))[0]
            if _s:
                try:
                    _d["size"] = float(_s)
                except ValueError:
                    pass
            out.append(_d)
        return out

    # ==================================================================
    # 运行
    # ==================================================================
    def _start_worker(self, cfg, logmsg):
        """后台线程启动的公共尾部(令牌/清空/状态/日志/起线程)

        各页签自己的「开始分析/开始扫描」按钮与「作图」菜单的全部分析
        都走这里, 保证进度条、日志、图件列表、停止令牌的行为完全一致。
        """
        # Tk 变量只能在主线程读: 先在线程启动前捕获系统类型,
        # 否则 _worker 在子线程 self.sys_kind.get() 会抛
        # RuntimeError("main thread is not in main loop"), 整个运行直接失败。
        sk = getattr(self, "sys_kind", None)
        self._worker_is_sde = (sk is not None and sk.get() == "sde")
        self.token = CancelToken()
        self.token.set_progress_cb(lambda frac, msg: self.msgq.put(
            ("progress", frac, msg)))
        self.figs = []
        self.saved_paths = []
        self.fig_list.delete(0, tk.END)
        self._set_running(True)
        self.prog["value"] = 0
        self._log("=" * 60)
        self._log(logmsg)

        self.worker = threading.Thread(target=self._worker, args=(cfg,),
                                       daemon=True)
        self.worker.start()

    def on_run(self):
        """全部分析(按各页签勾选项) —— 现由「作图」菜单进入;
        各页签另有自己的开始/停止按钮, 只跑本页勾选项。"""
        if self.worker is not None and self.worker.is_alive():
            return
        system = self.on_parse()
        if system is None:
            return
        try:
            cfg = self._collect_config()
        except ValueError as exc:
            messagebox.showerror("设置错误", str(exc))
            return

        if not (cfg.do_time or cfg.do_phase2d or cfg.do_phase3d or
                cfg.do_poincare or cfg.do_bifurcation or cfg.do_lyapunov or
                cfg.do_power or cfg.do_basin or cfg.do_scan2d or
                cfg.do_boxdim):
            messagebox.showwarning("提示", "请至少勾选一项分析")
            return

        self._start_worker(cfg, "开始分析 …")

    def on_analysis_run(self):
        """「基础性分析」页专属: 只跑本页勾选的项目
        (时序图 / 相平面图 / 三维相图 / 庞加莱截面 / 分岔图 / Lyapunov 指数谱),
        不掺入「扩展分析」页的功率谱 / 吸引子盆 / 双参数扫描 / 分形维。

        只改 cfg 不动界面勾选, 用户在各页签的勾选项不会被清掉。
        """
        if self.worker is not None and self.worker.is_alive():
            return
        system = self.on_parse()
        if system is None:
            return
        try:
            cfg = self._collect_config()
        except ValueError as exc:
            messagebox.showerror("设置错误", str(exc))
            return
        # 收窄到本页: 关掉扩展分析页的项目
        cfg.do_power = False
        cfg.do_basin = False
        cfg.do_scan2d = False
        cfg.do_boxdim = False

        if not (cfg.do_time or cfg.do_phase2d or cfg.do_phase3d or
                cfg.do_poincare or cfg.do_bifurcation or cfg.do_lyapunov):
            messagebox.showwarning("提示", "请至少勾选一项分析项目")
            return

        self._start_worker(cfg, "[基础性分析] 开始分析 …")

    def on_ext_run(self):
        """「扩展分析」页专属: 只跑本页勾选的项目
        (功率谱 / 分形维 / 吸引子盆 / 双参数扫描),
        不掺入「基础性分析」页的时序图/相图/庞加莱/分岔/LE 谱。"""
        if self.worker is not None and self.worker.is_alive():
            return
        system = self.on_parse()
        if system is None:
            return
        try:
            cfg = self._collect_config()
        except ValueError as exc:
            messagebox.showerror("设置错误", str(exc))
            return
        # 收窄到本页: 关掉基础性分析页的项目
        cfg.do_time = False
        cfg.do_phase2d = False
        cfg.do_phase3d = False
        cfg.do_poincare = False
        cfg.do_bifurcation = False
        cfg.do_lyapunov = False

        if not (cfg.do_power or cfg.do_basin or cfg.do_scan2d or
                cfg.do_boxdim):
            messagebox.showwarning("提示", "请至少勾选一项扩展分析")
            return

        self._start_worker(cfg, "[扩展分析] 开始扫描 …")

    def _worker(self, cfg):
        try:
            # 随机系统走 SDE 专用编排; 整数阶/分数阶共用 run_all
            # (系统类型已由 _start_worker 在主线程捕获, 子线程不许读 Tk 变量)
            if getattr(self, "_worker_is_sde", False):
                # run_all_stochastic 不返回原始数据, 故补齐空 data 以便导出菜单
                figs, report, saved = run_all_stochastic(
                    self.system, cfg, token=self.token,
                    log=lambda *a, **k: self.msgq.put(
                        ("log", " ".join(map(str, a)))))
                data = {"trajectories": None, "poincare": None,
                        "lyapunov": None}
            else:
                figs, report, saved, data = run_all(
                    self.system, cfg, token=self.token, return_data=True,
                    log=lambda *a, **k: self.msgq.put(
                        ("log", " ".join(map(str, a)))))
            for line in report:
                self.msgq.put(("log", line))
            self.msgq.put(("done", figs, saved, data))
        except RuntimeError as exc:
            if "中止" in str(exc):
                self.msgq.put(("log", "[中止] 已由用户停止"))
                self.msgq.put(("failed", ""))
            else:
                self.msgq.put(("log", f"[错误] {exc}"))
                self.msgq.put(("failed", str(exc)))
        except Exception as exc:
            import traceback
            self.msgq.put(("log", "[错误] " + traceback.format_exc(limit=3)))
            self.msgq.put(("failed", str(exc)))

    def on_stop(self):
        if self.token:
            self.token.cancelled = True
            self._log("[停止] 正在中止 …")

    def _poll(self):
        try:
            while True:
                msg = self.msgq.get_nowait()
                kind = msg[0]
                if kind == "log":
                    self._log(msg[1])
                elif kind == "progress":
                    _, frac, txt = msg
                    self.prog["value"] = max(0.0, min(100.0, frac * 100))
                    self.prog_lbl.configure(text=txt)
                elif kind == "done":
                    _, figs, saved, data = msg
                    self.figs = figs
                    self.saved_paths = saved
                    self.last_data = data
                    self._update_save_btn_state()
                    self.fig_list.delete(0, tk.END)
                    for i, (name, _) in enumerate(figs):
                        self.fig_list.insert(tk.END, f"{i+1}. {name}")
                    self.prog["value"] = 100
                    self.prog_lbl.configure(text="完成")
                    self._set_running(False)
                    self._log(f"[完成] 共 {len(figs)} 张图")
                    if figs:
                        self.fig_list.selection_set(0)
                        self.on_select_fig()
                elif kind == "lefix":
                    result_w, btn_w = getattr(
                        self, "_lefix_target",
                        (self.basic_lefix_result, self.basic_lefix_btn))
                    self._lefix_result_to(msg[1], result_w)
                    btn_w.configure(state=tk.NORMAL)
                elif kind == "leconv":
                    self._lefix_result_to(msg[1], self.basic_lefix_result)
                    self.basic_le_conv_btn.configure(state=tk.NORMAL)
                    if msg[2]:
                        self._append_cx_figs(msg[2])
                    self.prog["value"] = 100
                    self.prog_lbl.configure(text="完成")
                    self._log("[LE 收敛检验] 完成")
                elif kind == "bifscan":
                    self._set_bif_result(msg[1])
                    self._bif_running(False)
                    self.prog["value"] = 100 if msg[2] == "ok" else 0
                    self.prog_lbl.configure(
                        text="完成" if msg[2] == "ok" else "已中止")
                    self.bif_refine_btn.configure(
                        state=(tk.NORMAL if msg[2] == "ok" else tk.DISABLED))
                    head = msg[1].splitlines()[0] if msg[1] else ""
                    self._log("[周期性分析] " + head)
                elif kind == "bifrefine":
                    # v1.15.0: 第 4 个元素是引擎② 的 items, 存下来给分岔图标注用
                    self._bif_refine_items = msg[3] if len(msg) > 3 else None
                    self.bif_refine_btn.configure(state=tk.NORMAL)
                    self._set_bif_result(self._bif_scan_text + msg[1])
                    self.prog["value"] = 100 if msg[2] == "ok" else 0
                    self.prog_lbl.configure(
                        text="完成" if msg[2] == "ok" else "已中止")
                    self._log("[周期性分析] 引擎② 精确定位"
                              + ("完成" if msg[2] == "ok" else "中止/失败"))
                elif kind == "ocontrun":
                    _, text, status, figs = msg
                    self.ocont_btn.configure(state=tk.NORMAL)
                    self._set_ocont_result(text)
                    # 图件并入「分析结果」列表(同名先移除再追加)
                    if figs:
                        self._append_cx_figs(figs)
                    self.prog["value"] = 100 if status == "ok" else 0
                    self.prog_lbl.configure(
                        text="完成" if status == "ok" else "已中止/失败")
                    self._log("[分支延拓] "
                              + ("完成" if status == "ok" else "中止/失败"))
                elif kind == "ky":
                    self.prog["value"] = 0
                    self.prog_lbl.configure(text="完成")
                    self._log("[K-Y 维数] " + msg[1].replace("\n", "  "))
                    if getattr(self, "_ky_inline", False):
                        # 稳定性分析页内联模式: 写页内控件, 不弹窗
                        self._set_ky_result(msg[1])
                    elif msg[1].startswith("[错误") or msg[1].startswith("[已中止"):
                        messagebox.showwarning("Kaplan-Yorke 维数", msg[1])
                    else:
                        self._show_text_dialog("Kaplan-Yorke 维数", msg[1])
                elif kind == "complexity" or kind == "complexscan":
                    _, figs, txt = msg
                    self._set_complexity_result(txt)
                    self._append_cx_figs(figs)
                    self.prog["value"] = 100
                    self.prog_lbl.configure(text="完成")
                    self._set_running(False)
                    if getattr(self, "cx_run_btn", None) is not None:
                        self.cx_run_btn.configure(state=tk.NORMAL)
                    if getattr(self, "cx_stop_btn", None) is not None:
                        self.cx_stop_btn.configure(state=tk.DISABLED)
                    self._log(("[复杂性分析] " if kind == "complexity"
                               else "[复杂性分析·扫描] ")
                              + (txt.splitlines()[0] if txt else ""))
                elif kind == "lyapcoeff":
                    _, _figs, txt = msg
                    self._set_lyapcoeff_result(txt)
                    if _figs:
                        self._append_cx_figs(_figs)
                    self.prog["value"] = 100
                    self.prog_lbl.configure(text="完成")
                    self._set_running(False)
                    if getattr(self, "lyc_run_btn", None) is not None:
                        self.lyc_run_btn.configure(state=tk.NORMAL)
                    if getattr(self, "lyc_stop_btn", None) is not None:
                        self.lyc_stop_btn.configure(state=tk.DISABLED)
                    if getattr(self, "lyc_l1spec_btn", None) is not None:
                        self.lyc_l1spec_btn.configure(state=tk.NORMAL)
                    self._log("[第一 Lyapunov 系数] "
                              + (txt.splitlines()[0] if txt else ""))

                elif kind == "codim":
                    _, figs, txt = msg
                    self._set_codim_result(txt)
                    # 图件挂载即使出错也必须恢复按钮与运行态,
                    # 否则「计算 l1 / 余维-2 扫描」按钮永久卡在灰色
                    try:
                        if figs:
                            self._append_cx_figs(figs)
                    finally:
                        self._set_running(False)
                        for b in ("codim_run_btn", "codim_run2_btn",
                                  "cont_run_btn", "a2_run_btn"):
                            btn = getattr(self, b, None)
                            if btn is not None:
                                btn.configure(state=tk.NORMAL)
                    self._log("[余维分岔] " + (txt.splitlines()[0] if txt else ""))
                elif kind == "pybtnstate":
                    self._py_btn_probing = False
                    self._py_apply_btn_state(msg[1])
                elif kind == "pyconsole":
                    res = msg[1]
                    out = []
                    if res.get("stdout"):
                        out.append(res["stdout"].rstrip())
                    if res.get("stderr"):
                        out.append("[stderr]\n" + res["stderr"].rstrip())
                    if res.get("error"):
                        out.append("[异常]\n" + res["error"].rstrip())
                    if res.get("interrupted"):
                        out.append("（已中止）")
                    figs = res.get("figs") or []
                    if figs:
                        names = [t for t, _ in figs]
                        out.append(f"[图] 产出 {len(figs)} 张: {', '.join(names)}")
                        self._append_cx_figs(figs)
                    if not out:
                        out.append("（无输出）")
                    self._py_write("\n".join(out) + "\n")
                    self._set_running(False)
                    self.py_run_btn.configure(state=tk.NORMAL)
                    self.py_stop_btn.configure(state=tk.DISABLED)
                    self._log("[通用计算] " + ("成功" if res.get("ok") else "出错"))
                elif kind == "homoclinic":
                    _, figs, txt = msg
                    self._set_hc_result(txt)
                    self._set_running(False)
                    self.hc_run_btn.configure(state=tk.NORMAL)
                    self._log("[同宿/异宿轨检测] " + (txt.splitlines()[0]
                                                     if txt else ""))
                elif kind == "conservative":
                    _, figs, txt = msg
                    self._set_cons_result(txt)
                    if figs:
                        self._append_cx_figs(figs)
                    self._set_running(False)
                    self.cons_run_btn.configure(state=tk.NORMAL)
                    self._log("[守恒系统] " + (txt.splitlines()[0]
                                              if txt else ""))
                elif kind == "dde":
                    _, figs, txt = msg
                    self._set_dde_result(txt)
                    if figs:
                        self._append_cx_figs(figs)
                    self._set_running(False)
                    for b in ("dde_cont_btn", "dde_int_btn",
                              "dde_roots_btn"):
                        btn = getattr(self, b, None)
                        if btn is not None:
                            btn.configure(state=tk.NORMAL)
                    self.prog["value"] = 100
                    self.prog_lbl.configure(text="完成")
                    self._log("[B5 DDE] " + (txt.splitlines()[0]
                                             if txt else ""))
                elif kind == "pde":
                    _, figs, txt = msg
                    self._set_pde_result(txt)
                    if figs:
                        self._append_cx_figs(figs)
                    self._set_running(False)
                    for b in ("pde_eq_btn", "pde_cont_btn",
                              "pde_ts_btn"):
                        btn = getattr(self, b, None)
                        if btn is not None:
                            btn.configure(state=tk.NORMAL)
                    self.prog["value"] = 100
                    self.prog_lbl.configure(text="完成")
                    self._log("[B6 PDE] " + (txt.splitlines()[0]
                                             if txt else ""))
                elif kind == "failed":
                    self.prog_lbl.configure(text="失败")
                    self._set_running(False)
        except queue.Empty:
            pass
        except Exception as exc:
            # ⚠️ 一次异常绝不能杀死结果通道: 任何非 queue.Empty 的异常若穿透,
            #    末尾的 after 就不再调度 ⇒ 此后所有后台结果无人消费
            #    (按钮永久卡灰、进度条永远转圈), 且打包版无控制台时用户
            #    完全看不到任何线索。这里写日志 + 弹窗, 但绝不中断续命。
            import traceback
            self._log("[内部错误] " + traceback.format_exc(limit=4))
            try:
                messagebox.showerror("内部错误", f"结果处理失败:\n{exc}")
            except Exception:
                pass
        finally:
            self.after(120, self._poll)

    def _log(self, msg):
        self.log.configure(state=tk.NORMAL)
        self.log.insert(tk.END, str(msg) + "\n")
        self.log.see(tk.END)
        self.log.configure(state=tk.DISABLED)

    # ==================================================================
    # 结果显示
    # ==================================================================
    def on_select_fig(self):
        sel = self.fig_list.curselection()
        if not sel or not self.figs:
            return
        idx = sel[0]
        if idx >= len(self.figs):
            return
        fig = self.figs[idx][1]
        for w in self.fig_frame.winfo_children():
            w.destroy()
        try:
            from matplotlib.backends.backend_tkagg import (
                FigureCanvasTkAgg, NavigationToolbar2Tk)
            canvas = FigureCanvasTkAgg(fig, master=self.fig_frame)
            canvas.draw()
            toolbar = NavigationToolbar2Tk(canvas, self.fig_frame)
            toolbar.update()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
            self._canvas_widget = canvas
        except Exception as exc:
            ttk.Label(self.fig_frame, text=f"无法显示图形: {exc}").pack()

    def on_save_current(self):
        sel = self.fig_list.curselection()
        if not sel or not self.figs:
            messagebox.showinfo("提示", "请先运行分析并选中一张图")
            return
        name, fig = self.figs[sel[0]]
        # 动态列出 matplotlib + Pillow 支持的全部图片格式, 升级后端后无需改代码
        try:
            _fmt = fig.canvas.get_supported_filetypes()
            filetypes = [(f"{desc} (*.{ext})", f"*.{ext}")
                         for ext, desc in sorted(_fmt.items())]
        except Exception:
            filetypes = [("PNG 图像", "*.png"), ("SVG 矢量", "*.svg"),
                         ("PDF", "*.pdf")]
        filetypes.append(("所有文件", "*.*"))
        path = filedialog.asksaveasfilename(
            defaultextension=".png",
            initialfile="".join(ch if ch not in r'\/:*?"<>|' else "_"
                                for ch in name) + ".png",
            filetypes=filetypes)
        if not path:
            return
        size = self._fig_size_inch()
        old = fig.get_size_inches()
        if size:
            fig.set_size_inches(*size)
        try:
            fig.tight_layout()  # 防 y 轴标签(x(t)/z)刻度位数多时被裁
            fig.savefig(path, dpi=int(self.dpi_var.get()), facecolor="white")
            self._log(f"[另存] {path}")
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
        finally:
            if size:
                fig.set_size_inches(*old)

    def _safe_name(self, name, used):
        """把图名转成合法文件名, 并对重名自动加序号, 避免相互覆盖"""
        base = "".join(ch if ch not in r'\/:*?"<>|' else "_"
                       for ch in str(name)).strip().rstrip(".")
        base = base or "figure"
        if base in used:
            i = 2
            while f"{base}_{i}" in used:
                i += 1
            base = f"{base}_{i}"
        used.add(base)
        return base

    def on_save_all(self):
        """一键把当前所有图保存到用户指定的文件夹 (PNG + SVG)"""
        if not self.figs:
            messagebox.showinfo("提示", "当前还没有图片, 请先运行分析。")
            return
        init = self.outdir_var.get().strip() or DEFAULT_OUTDIR
        d = filedialog.askdirectory(
            title="选择保存所有图片的文件夹",
            initialdir=init if os.path.isdir(init) else None)
        if not d:
            return
        try:
            dpi = int(self.dpi_var.get())
        except Exception:
            dpi = 300
        size = self._fig_size_inch()

        used, saved, failed = set(), [], []
        for name, fig in self.figs:
            base = self._safe_name(name, used)
            try:
                old = fig.get_size_inches()
                if size:
                    fig.set_size_inches(*size)
                try:
                    fig.tight_layout()  # 防 y 轴标签(x(t)/z)刻度位数多时被裁
                    png = os.path.join(d, base + ".png")
                    svg = os.path.join(d, base + ".svg")
                    fig.savefig(png, dpi=dpi, facecolor="white")
                    fig.savefig(svg, facecolor="white")
                finally:
                    if size:
                        fig.set_size_inches(*old)
                saved.append(png)
            except Exception as exc:
                failed.append(f"{name}: {exc}")

        if saved:
            self.saved_paths = saved
            self._log(f"[保存全部] {len(saved)} 张图 (PNG {dpi}dpi + SVG) -> {d}")
        for f in failed:
            self._log("[保存失败] " + f)

        msg = f"已保存 {len(saved)} 张图到:\n{d}"
        if failed:
            msg += ("\n\n失败 %d 张:\n" % len(failed)) + "\n".join(failed[:5])
        if saved and messagebox.askyesno("保存完成", msg + "\n\n是否打开该文件夹?"):
            self._open_folder(d)

    def on_pick_outdir(self):
        d = filedialog.askdirectory(initialdir=self.outdir_var.get())
        if d:
            self.outdir_var.set(d)

    def _open_folder(self, d):
        try:
            os.startfile(d)
        except Exception:
            self._log(f"文件夹: {d}")

    def open_outdir(self):
        d = self.outdir_var.get().strip() or DEFAULT_OUTDIR
        if not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
        self._open_folder(d)

    # ==================================================================
    # v1.1 数据的导入 / 导出 与 扩展分析单运行
    # ==================================================================
    def _read_trajectory_csv(self, path):
        """读取轨迹 CSV, 自动识别时间列与变量, 返回 (t, traj(dim,n), var_names)"""
        import csv
        rows = []
        with open(path, "r", encoding="utf-8-sig", newline="") as fh:
            rdr = csv.reader(fh)
            header = next(rdr, None)
            for row in rdr:
                if not row:
                    continue
                vals = []
                ok = True
                for c in row:
                    try:
                        vals.append(float(c))
                    except Exception:
                        ok = False
                        break
                if ok:
                    rows.append(vals)
        if not rows:
            raise ValueError("CSV 中没有可解析的数值行")
        ncol = max(len(r) for r in rows)
        data = np.array([r + [float("nan")] * (ncol - len(r)) for r in rows],
                        dtype=float)
        cols = data.shape[1]
        if cols < 2:
            raise ValueError("CSV 至少需要 2 列(时间与至少 1 个变量)")
        first = data[:, 0]
        if np.all(np.diff(first) >= -1e-12) and np.ptp(first) > 0:
            t = first
            body = data[:, 1:]
        else:
            t = np.arange(data.shape[0], dtype=float)
            body = data
        dim = body.shape[1]
        var_names = [f"x{k+1}" for k in range(dim)]
        if header:
            hnames = [h.strip() for h in header if h.strip()]
            cand = (hnames[1:1 + dim] if body is not data
                    else hnames[:dim])
            if len(cand) == dim and all(cand):
                var_names = cand
        # 若变量名带初值标签后缀 (_P/_Q...): 单条轨迹(同一标签)去后缀让坐标
        # 轴更干净; 多条轨迹(不同标签)保留以区分 P/Q/...
        import re as _re
        _m = [_re.match(r"^(.+)_([A-Z])$", v) for v in var_names]
        if _m and all(_m):
            _tags = {x.group(2) for x in _m}
            if len(_tags) == 1:
                var_names = [x.group(1) for x in _m]
        return t, body.T, var_names

    def on_export_trajectory(self):
        if not self.last_data or not self.last_data.get("trajectories"):
            messagebox.showinfo(
                "导出轨迹",
                "请先运行一次分析(含积分的任意项目), 再导出轨迹 CSV。")
            return
        path = filedialog.asksaveasfilename(
            title="导出轨迹 CSV", defaultextension=".csv",
            initialfile="trajectory.csv",
            filetypes=[("CSV 文件", "*.csv")])
        if not path:
            return
        try:
            export_trajectory_csv(self.last_data["trajectories"],
                                  self.system.variables, path)
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        self._log(f"[导出] 轨迹 CSV -> {path}")
        messagebox.showinfo("导出成功", f"轨迹已导出到:\n{path}")

    def on_export_poincare(self):
        if not self.last_data or not self.last_data.get("poincare"):
            messagebox.showinfo(
                "导出庞加莱", "请先运行『庞加莱截面』分析, 再导出交点 CSV。")
            return
        vals, info = self.last_data["poincare"]
        pts = info.get("pts")
        if pts is None or pts.size == 0:
            messagebox.showinfo("导出庞加莱", "本次运行没有可用的庞加莱交点。")
            return
        path = filedialog.asksaveasfilename(
            title="导出庞加莱点 CSV", defaultextension=".csv",
            initialfile="poincare.csv",
            filetypes=[("CSV 文件", "*.csv")])
        if not path:
            return
        try:
            export_poincare_csv(pts, self.system.variables, path)
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        self._log(f"[导出] 庞加莱点 CSV -> {path}")
        messagebox.showinfo("导出成功", f"庞加莱交点已导出到:\n{path}")

    def on_export_lyapunov(self):
        if not self.last_data or not self.last_data.get("lyapunov"):
            messagebox.showinfo(
                "导出 LE", "请先运行『Lyapunov 指数谱』分析, 再导出 CSV。")
            return
        pvals, le, pname = self.last_data["lyapunov"]
        path = filedialog.asksaveasfilename(
            title="导出 LE 谱 CSV", defaultextension=".csv",
            initialfile="lyapunov.csv",
            filetypes=[("CSV 文件", "*.csv")])
        if not path:
            return
        try:
            export_lyapunov_csv(pvals, le, pname, path)
        except Exception as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        self._log(f"[导出] LE 谱 CSV -> {path}")
        messagebox.showinfo("导出成功", f"Lyapunov 谱已导出到:\n{path}")

    def on_import_data(self):
        if not self._require_idle():
            return
        path = filedialog.askopenfilename(
            title="选择轨迹 CSV 文件",
            filetypes=[("CSV 文件", "*.csv"), ("所有文件", "*.*")])
        if not path:
            return
        try:
            t, traj, var_names = self._read_trajectory_csv(path)
        except Exception as exc:
            messagebox.showerror("导入失败", str(exc))
            return
        dim = traj.shape[0]
        n = traj.shape[1]
        results = [(t, traj, "导入")]
        figs = []
        try:
            figs += plotting.plot_time_series(results, var_names)
            if dim >= 2:
                figs += plotting.plot_phase_2d(
                    results, var_names, pairs=plotting.all_pairs(dim))
            idx = int(np.argmax([np.ptp(traj[k]) for k in range(dim)]))
            dt = float(t[-1] - t[0]) / max(1, n - 1)
            spec = extra.power_spectrum(traj[idx], dt=dt)
            figs += plotting.plot_power_spectrum(
                spec["f"], spec["amp"], spec["info"], var_label=var_names[idx])
            bd = extra.box_dimension(traj.T, n_sizes=14)
            figs += plotting.plot_box_dimension(
                bd["eps"], bd["N"], bd["slope"], bd["info"])
        except Exception as exc:
            messagebox.showerror("导入分析失败", str(exc))
            return
        self.figs = figs
        self.last_data = {"trajectories": results, "poincare": None,
                          "lyapunov": None}
        self.fig_list.delete(0, tk.END)
        for i, (name, _) in enumerate(figs):
            self.fig_list.insert(tk.END, f"{i+1}. {name}")
        self.prog_lbl.configure(text="导入完成")
        self._log(f"[导入] {path}: {n} 点, {dim} 维 ({', '.join(var_names)})")
        self._log(f"[导入] 已生成 时序图/相图/功率谱/盒维 共 {len(figs)} 张")
        if figs:
            self.fig_list.selection_set(0)
            self.on_select_fig()

    def _run_extended(self, kind):
        """扩展分析(作图菜单)的单运行: 只勾选指定的一项再运行"""
        if not self._require_idle():
            return
        flags = {"time": self.do_time, "phase2d": self.do_phase2d,
                 "phase3d": self.do_phase3d, "poincare": self.do_poincare,
                 "bifurcation": self.do_bifurcation,
                 "lyapunov": self.do_lyapunov,
                 "power": self.do_power, "basin": self.do_basin,
                 "scan2d": self.do_scan2d, "boxdim": self.do_boxdim}
        if kind not in flags:
            return
        for k, v in flags.items():
            v.set(k == kind)
        self._log(f"[扩展分析] 仅运行: {kind}")
        self.on_run()

    # ==================================================================
    # 主界面菜单栏 (文件 / 编辑 / 计算 / 作图 / 帮助)
    # 仅在顶部挂载 tk.Menu, 不改动任何既有按钮与页签
    # ==================================================================
    # ==================================================================
    # 通用计算页签（Python 交互计算台）
    # ==================================================================
    PY_CODE_FONT = ("Consolas", 10)
    PY_OUT_FONT = ("Consolas", 10)

    def _build_pyconsole_tab(self, nb):
        """构建「通用计算」页签: 左侧代码编辑区 + 右侧两列功能按钮。

        布局刻意做成"代码占主、按钮占辅": 代码区权重 3、按钮区权重 1。
        按钮与 pyconsole.button_defs() 一一对应, 点击即把该功能的模板
        插入光标处(Shift+点击 直接运行)。
        """
        from dynanasys import pyconsole as _pc

        f = ttk.Frame(nb, padding=6)
        nb.add(f, text="通用计算")
        self.pyconsole_tab = f
        self._py_session = None      # 懒建: 首次运行脚本时才建, 避免拖慢启动
        self._py_file_path = None

        ttk.Label(
            f,
            text="Python 通用计算窗口：支持标准库与已装的科学计算库"
                 "（numpy / scipy / sympy / matplotlib 等）。"
                 "运行产生的图不另开窗口，会并入右侧「分析结果 (点击查看)」列表。"
                 "  快捷键：Ctrl+Enter 运行选中行，Ctrl+Shift+Enter 运行全部。",
            foreground="#555", justify=tk.LEFT, wraplength=900
        ).pack(anchor=tk.W, pady=(0, 6))

        split = ttk.PanedWindow(f, orient=tk.HORIZONTAL)
        split.pack(fill=tk.BOTH, expand=True)

        # ---------------- 左：代码编辑 ----------------
        left = ttk.Frame(split, padding=(0, 0, 6, 0))
        split.add(left, weight=3)

        bar = ttk.Frame(left)
        bar.pack(fill=tk.X, pady=(0, 4))
        self.py_run_btn = ttk.Button(bar, text="▶ 运行全部 (Ctrl+Shift+Enter)",
                                     width=26, command=self.py_run_all)
        self.py_run_btn.pack(side=tk.LEFT)
        ttk.Button(bar, text="运行选中行", width=12,
                   command=self.py_run_selection).pack(side=tk.LEFT, padx=(4, 0))
        self.py_stop_btn = ttk.Button(bar, text="■ 中止", width=8,
                                      state=tk.DISABLED, command=self.py_stop)
        self.py_stop_btn.pack(side=tk.LEFT, padx=(4, 0))
        ttk.Button(bar, text="清空输出", width=9,
                   command=self.py_clear_output).pack(side=tk.LEFT, padx=(12, 0))
        ttk.Button(bar, text="重置会话", width=9,
                   command=self.py_reset_session).pack(side=tk.LEFT, padx=(4, 0))
        self.py_file_lbl = ttk.Label(bar, text="(未保存的脚本)",
                                     foreground="#1565c0")
        self.py_file_lbl.pack(side=tk.RIGHT)

        code_wrap = ttk.Frame(left)
        code_wrap.pack(fill=tk.BOTH, expand=True)
        csb = ttk.Scrollbar(code_wrap, orient=tk.VERTICAL)
        self.py_code = tk.Text(code_wrap, height=22, font=self.PY_CODE_FONT,
                               wrap=tk.NONE, undo=True, yscrollcommand=csb.set,
                               insertbackground="#000000")
        csb.configure(command=self.py_code.yview)
        self.py_code.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        csb.pack(side=tk.RIGHT, fill=tk.Y)
        self.py_code.bind("<Control-Return>", lambda e: self.py_run_selection())
        self.py_code.bind("<Control-Shift-Return>", lambda e: self.py_run_all())
        self.py_code.edit_modified(False)
        self.py_code.bind("<<Modified>>", self._py_on_modified)

        ttk.Label(left, text="输出 (stdout / stderr / 异常):").pack(
            anchor=tk.W, pady=(6, 2))
        out_wrap = ttk.Frame(left)
        out_wrap.pack(fill=tk.BOTH, expand=False)
        osb = ttk.Scrollbar(out_wrap, orient=tk.VERTICAL)
        self.py_out = tk.Text(out_wrap, height=10, font=self.PY_OUT_FONT,
                              wrap=tk.NONE, state=tk.DISABLED,
                              yscrollcommand=osb.set)
        osb.configure(command=self.py_out.yview)
        self.py_out.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        osb.pack(side=tk.RIGHT, fill=tk.Y)

        # ---------------- 右：功能按钮（两列） ----------------
        right = ttk.Frame(split, padding=(6, 0, 0, 0))
        split.add(right, weight=1)
        ttk.Label(right, text="功能按钮",
                  foreground="#555").pack(anchor=tk.W)
        ttk.Label(right, text="单击插入模板 / Shift+单击 直接运行",
                  foreground="#888").pack(anchor=tk.W, pady=(0, 4))

        btn_wrap = ttk.Frame(right)
        btn_wrap.pack(fill=tk.BOTH, expand=True)
        cols = 2
        for c in range(cols):
            btn_wrap.columnconfigure(c, weight=1, uniform="pybtn")

        # 按钮可用性探测放到「首次切入本页」时再做, 避免把 17 次 import
        # 探测算进主界面启动耗时。
        self._py_btn_state = None
        self._py_btn_probing = False
        self.py_btn_lbl = ttk.Label(btn_wrap, text=f"共 {len(_pc.button_defs())} 项",
                                    foreground="#2e7d32")
        self.py_btn_lbl.grid(row=0, column=0, columnspan=cols,
                             sticky=tk.W, pady=(0, 4))

        self.py_buttons = {}
        for i, (name, _mod, _tpl, tip) in enumerate(_pc.button_defs()):
            r = 1 + i // cols
            c = i % cols
            # 先一律按"可用"外观建出来, 探测完再统一刷新配色
            b = tk.Button(
                btn_wrap, text=name, relief=tk.RAISED, bd=1,
                font=("Consolas", 9, "bold"),
                bg="#cfe3f7", fg="#0d3b66",
                activebackground="#b5d4ee",
                command=lambda n=name, ins=False: self.py_insert_template(n, ins),
                width=15)
            b.grid(row=r, column=c, sticky=tk.EW, padx=(0, 3), pady=1)
            self._py_tip(b, tip)
            b.bind("<Shift-Button-1>",
                   lambda e, n=name: self.py_insert_template(n, True))
            self.py_buttons[name] = b

        # 用户切到本页时才探测(空闲期做, 不阻塞启动)
        nb.bind("<<NotebookTabChanged>>", self._py_on_tab_shown, add="+")

        self.py_code.insert("1.0", self._py_default_snippet())
        self.py_code.edit_modified(False)

    @staticmethod
    def _py_tip(widget, text):
        """极简 tooltip: 悬停 1 秒后弹出, 移开即消失（不引第三方 tooltip 库）。"""
        tip_win = {"w": None, "after": None}

        def show(_e=None):
            hide()
            def _show():
                try:
                    x = widget.winfo_rootx() + 12
                    y = widget.winfo_rooty() + widget.winfo_height() + 2
                    win = tk.Toplevel(widget)
                    win.wm_overrideredirect(True)
                    win.wm_geometry(f"+{x}+{y}")
                    tk.Label(win, text=text, justify=tk.LEFT, wraplength=260,
                             background="#ffffe0", relief=tk.SOLID, bd=1,
                             font=("Microsoft YaHei", 9),
                             padx=6, pady=3).pack()
                    tip_win["w"] = win
                except Exception:
                    pass
            tip_win["after"] = widget.after(900, _show)

        def hide(_e=None):
            if tip_win["after"]:
                try:
                    widget.after_cancel(tip_win["after"])
                except Exception:
                    pass
                tip_win["after"] = None
            if tip_win["w"]:
                try:
                    tip_win["w"].destroy()
                except Exception:
                    pass
                tip_win["w"] = None

        widget.bind("<Enter>", show, add="+")
        widget.bind("<Leave>", hide, add="+")

    @staticmethod
    def _py_default_snippet():
        return (
            "# ===== 通用计算 · DynAnaSys =====\n"
            "# 支持全部 Python 功能；下列名字已预置, 可直接用:\n"
            "#   np / numpy  数值计算        sp / sympy  符号计算\n"
            "#   plt         绘图            integrate / linalg / optimize / signal\n"
            "#   pi  e  inf  nan            console    (console.stopped 可用于中断)\n"
            "#\n"
            "# 画出的图会自动出现在右侧「分析结果 (点击查看)」列表中。\n"
            "\n"
            "import numpy as np\n"
            "import matplotlib.pyplot as plt\n"
            "\n"
            "x = np.linspace(0, 4*np.pi, 400)\n"
            "plt.plot(x, np.sin(x), label='sin x')\n"
            "plt.plot(x, np.cos(x), label='cos x')\n"
            "plt.xlabel('x'); plt.ylabel('y'); plt.legend(); plt.grid(True)\n"
            "plt.suptitle('示例曲线')\n"
            "plt.show()\n"
            "print('hello, 通用计算')\n")

    # ------------------------------------------------------------------
    # 通用计算：模板插入 / 运行 / 输出
    # ------------------------------------------------------------------
    def _py_ensure_session(self):
        """懒建计算会话(首次真正使用时)。启动阶段不建, 免得预载科学库。"""
        if getattr(self, "_py_session", None) is None:
            from dynanasys import pyconsole as _pc
            self._py_session = _pc.PySession()
        return self._py_session

    def _py_on_tab_shown(self, _event=None):
        """切到「通用计算」页时才探测按钮可用性(只做一次)。

        ⚠ 后台线程**绝不能**直接调 self.after()/任何 Tk 方法 —— Tk 不是线程
        安全的, Windows 上会在主线程处理 Tcl 事件时直接闪退。故这里与本项目
        其余计算一致: 线程只往 msgq 投递, 由主线程 _poll 统一消费。
        """
        if getattr(self, "_py_btn_state", None) is not None:
            return
        if getattr(self, "_py_btn_probing", False):
            return                      # 防重入: 探测期间再切页不再起新线程
        try:
            if self.nb.select() != str(self.pyconsole_tab):
                return
        except Exception:
            return
        from dynanasys import pyconsole as _pc

        self._py_btn_probing = True

        def work():
            try:
                state = _pc.button_state()
            except Exception:
                state = {}
            self.msgq.put(("pybtnstate", state))

        threading.Thread(target=work, daemon=True).start()

    def _py_apply_btn_state(self, state):
        """把探测结果刷到按钮配色与说明上(主线程执行)。"""
        self._py_btn_state = state
        avail = sum(1 for v in state.values() if v[0])
        try:
            self.py_btn_lbl.configure(text=f"共 {len(state)} 项 · 本机可用 {avail} 项")
        except Exception:
            pass
        for name, b in (getattr(self, "py_buttons", {}) or {}).items():
            ok, _tip = state.get(name, (True, ""))
            try:
                b.configure(bg="#cfe3f7" if ok else "#e8e8e8",
                            fg="#0d3b66" if ok else "#8a8a8a")
            except Exception:
                pass

    def py_insert_template(self, name, run_now=False):
        """把某按钮对应的模板插入光标处; run_now=True 时插入后立即运行。"""
        from dynanasys import pyconsole as _pc
        tpl = next((t for n, _m, t, _ti in _pc.button_defs() if n == name), None)
        if tpl is None:
            return
        self.py_code.insert(tk.INSERT, tpl.strip("\n") + "\n\n")
        self.py_code.edit_modified(True)
        self.py_code.see(tk.INSERT)
        if run_now:
            self.py_run_all()

    def py_run_all(self, _event=None):
        code = self.py_code.get("1.0", tk.END)
        if not code.strip():
            self._py_write("（脚本为空）")
            return
        self._py_dispatch(code)

    def py_run_selection(self, _event=None):
        """运行当前选中行; 若无选中, 则运行光标所在那一行(自动带缩进)。"""
        try:
            sel = self.py_code.get(tk.SEL_FIRST, tk.SEL_LAST)
        except Exception:
            sel = ""
        if not sel.strip():
            idx = self.py_code.index(tk.INSERT)
            line = int(idx.split(".")[0])
            start = f"{line}.0"
            end = f"{line}.end"
            sel = self.py_code.get(start, end)
            indent = self.py_code.get(start, f"{line}.0")
            sel = indent + sel.lstrip()
        self._py_dispatch(sel)

    def _py_dispatch(self, code):
        """后台线程执行代码, 结果回主线程显示。"""
        if not self._require_idle():
            return
        from dynanasys import pyconsole as _pc
        session = self._py_ensure_session()

        def work():
            try:
                res = _pc.run_code(session, code)
            except Exception:
                import traceback
                res = {"stdout": "", "stderr": "", "ok": False,
                       "error": traceback.format_exc(limit=6),
                       "figs": [], "interrupted": False, "vars": 0}
            self.msgq.put(("pyconsole", res))

        self._set_running(True)
        self.py_run_btn.configure(state=tk.DISABLED)
        self.py_stop_btn.configure(state=tk.NORMAL)
        self._py_write("▶ 运行中 …\n")
        self.worker = threading.Thread(target=work, daemon=True)
        self.worker.start()

    def py_stop(self):
        s = getattr(self, "_py_session", None)
        if s is not None:
            s.request_stop()
        self._py_write("（已请求中止；请在脚本循环里检查 console.stopped）\n")

    def py_clear_output(self):
        self.py_out.configure(state=tk.NORMAL)
        self.py_out.delete("1.0", tk.END)
        self.py_out.configure(state=tk.DISABLED)

    def py_reset_session(self):
        self._py_ensure_session().reset()
        self._py_write("会话已重置（命名空间回到初始预置库）\n")

    def _py_write(self, text):
        self.py_out.configure(state=tk.NORMAL)
        self.py_out.insert(tk.END, text)
        self.py_out.see(tk.END)
        self.py_out.configure(state=tk.DISABLED)

    def _py_on_modified(self, _event=None):
        """内容改动 -> 文件标题标 *; 同时把 Ctrl+S 导向脚本保存。"""
        if not self.py_code.edit_modified():
            return
        if self._py_file_path:
            base = os.path.basename(self._py_file_path)
            self.py_file_lbl.configure(text=("● " if self._py_file_path else "") + base)
        else:
            self.py_file_lbl.configure(text="(未保存的脚本) *")

    # ------------------------------------------------------------------
    # 通用计算：py 文件的 新建 / 打开 / 保存 / 另存为
    # ------------------------------------------------------------------
    def py_file_new(self):
        if not self._require_idle():
            return
        self.py_code.delete("1.0", tk.END)
        self.py_code.insert("1.0", self._py_default_snippet())
        self.py_code.edit_reset()
        self.py_code.edit_modified(False)
        self._py_file_path = None
        self.py_file_lbl.configure(text="(未保存的脚本)")
        self.py_clear_output()
        self._py_write("已新建脚本\n")

    def py_file_open(self):
        if not self._require_idle():
            return
        path = filedialog.askopenfilename(
            title="打开 Python 脚本",
            initialdir=_example_dir(),
            filetypes=[("Python 脚本", "*.py"),
                       ("所有文件", "*.*")])
        if not path:
            return
        try:
            with open(path, "r", encoding="utf-8") as fh:
                text = fh.read()
        except Exception as exc:
            messagebox.showerror("打开失败", f"无法读取文件:\n{exc}")
            return
        self.py_code.delete("1.0", tk.END)
        self.py_code.insert("1.0", text)
        self.py_code.edit_reset()
        self.py_code.edit_modified(False)
        self._py_file_path = path
        self.py_file_lbl.configure(text=os.path.basename(path))
        self._log(f"[通用计算] 已打开: {path}")

    def py_file_save(self):
        if not self._require_idle():
            return
        if not self._py_file_path:
            self.py_file_save_as()
            return
        try:
            with open(self._py_file_path, "w", encoding="utf-8",
                      newline="\n") as fh:
                fh.write(self.py_code.get("1.0", tk.END))
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.py_code.edit_modified(False)
        self.py_file_lbl.configure(text=os.path.basename(self._py_file_path))
        self._log(f"[通用计算] 已保存: {self._py_file_path}")

    def py_file_save_as(self):
        if not self._require_idle():
            return
        path = filedialog.asksaveasfilename(
            title="另存为 Python 脚本",
            initialdir=_example_dir(),
            initialfile="script.py",
            defaultextension=".py",
            filetypes=[("Python 脚本", "*.py"),
                       ("所有文件", "*.*")])
        if not path:
            return
        try:
            with open(path, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(self.py_code.get("1.0", tk.END))
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self.py_code.edit_modified(False)
        self._py_file_path = path
        self.py_file_lbl.configure(text=os.path.basename(path))
        self._log(f"[通用计算] 已保存: {path}")

    # ==================================================================
    # 主界面菜单栏 (文件 / 编辑 / 计算 / 作图 / 帮助)
    # 仅在顶部挂载 tk.Menu, 不改动任何既有按钮与页签
    # ==================================================================
    MENU_FONT = ("Microsoft YaHei", 10)

    def _build_menubar(self):
        mb = tk.Menu(self, tearoff=0)

        # ---------------- 文件 ----------------
        m_file = tk.Menu(mb, tearoff=0, font=self.MENU_FONT)
        m_file.add_command(label="新建系统", accelerator="Ctrl+N",
                           command=self.on_file_new)
        m_file.add_command(label="打开系统文件…", accelerator="Ctrl+O",
                           command=self.on_file_open)
        m_file.add_separator()
        m_file.add_command(label="保存系统文件", accelerator="Ctrl+S",
                           command=self.on_file_save)
        m_file.add_command(label="另存系统文件…", accelerator="Ctrl+Shift+S",
                           command=self.on_file_save_as)
        m_file.add_command(label="保存会话 (.dses)…", command=self.on_save_session)
        m_file.add_command(label="打开会话 (.dses)…", command=self.on_open_session)
        m_file.add_separator()
        m_file.add_command(label="关闭系统", command=self.on_file_close)
        m_file.add_separator()
        m_py = tk.Menu(m_file, tearoff=0, font=self.MENU_FONT)
        m_py.add_command(label="新建 py 文件", accelerator="Ctrl+Alt+N",
                         command=self.py_file_new)
        m_py.add_command(label="打开 py 文件…", accelerator="Ctrl+Alt+O",
                         command=self.py_file_open)
        m_py.add_separator()
        m_py.add_command(label="保存 py 文件", accelerator="Ctrl+Alt+S",
                         command=self.py_file_save)
        m_py.add_command(label="另存为 py 文件…",
                         accelerator="Ctrl+Alt+Shift+S",
                         command=self.py_file_save_as)
        m_file.add_cascade(label="Python 脚本", menu=m_py)
        m_file.add_separator()
        m_file.add_command(label="退出", accelerator="Ctrl+Q",
                           command=self.on_quit)
        mb.add_cascade(label="文件", menu=m_file, underline=0)

        # ---------------- 编辑 ----------------
        m_edit = tk.Menu(mb, tearoff=0, font=self.MENU_FONT)
        for lab, op in (("剪切", "Cut"), ("复制", "Copy"),
                        ("粘贴", "Paste"), ("全选", "select"),
                        ("删除选中", "delete")):
            m_edit.add_command(
                label=lab,
                command=lambda o=op: self._edit_clip(o))
        mb.add_cascade(label="编辑", menu=m_edit, underline=0)

        # ---------------- 计算 ----------------
        m_calc = tk.Menu(mb, tearoff=0, font=self.MENU_FONT)
        m_calc.add_command(label="解析并校验 (F9)", command=self.on_parse)
        m_calc.add_command(label="平衡点", command=self.on_calc_equilibria)
        m_calc.add_separator()
        m_calc.add_command(label="雅可比矩阵", command=self.on_calc_jacobian)
        m_calc.add_command(label="特征多项式", command=self.on_calc_charpoly)
        m_calc.add_command(label="特征根", command=self.on_calc_eigen)
        m_calc.add_separator()
        m_calc.add_command(label="分数阶稳定性 (Matignon / 临界阶数)",
                           command=self.on_calc_frac_stability)
        m_calc.add_separator()
        m_calc.add_command(label="Lyapunov 指数 (当前参数定点)",
                           command=self.on_menu_le_fixed)
        m_calc.add_command(label="Lyapunov 指数谱 (参数扫描)",
                           command=lambda: self._run_single("lyapunov"))
        m_calc.add_command(label="Kaplan-Yorke 维数",
                           command=self.on_menu_ky)
        mb.add_cascade(label="计算", menu=m_calc, underline=0)

        # ---------------- 数据 (v1.1 新增) ----------------
        m_data = tk.Menu(mb, tearoff=0, font=self.MENU_FONT)
        m_export = tk.Menu(m_data, tearoff=0, font=self.MENU_FONT)
        m_export.add_command(label="导出轨迹 CSV",
                             command=self.on_export_trajectory)
        m_export.add_command(label="导出庞加莱点 CSV",
                             command=self.on_export_poincare)
        m_export.add_command(label="导出 LE 谱 CSV",
                             command=self.on_export_lyapunov)
        m_data.add_cascade(label="导出数据", menu=m_export)
        m_data.add_command(label="导入数据 (轨迹 CSV)",
                           command=self.on_import_data)
        mb.add_cascade(label="数据", menu=m_data, underline=0)

        # ---------------- 模型 ----------------
        m_model = tk.Menu(mb, tearoff=0, font=self.MENU_FONT)
        m_model.add_command(label="保存当前系统为模型", command=self.on_save_model)
        m_model.add_command(label="导出模型…", command=self.on_export_models)
        m_model.add_command(label="导入模型…", command=self.on_import_models)
        m_model.add_separator()
        m_model.add_command(label="删除模型…", command=self.on_delete_model)
        mb.add_cascade(label="模型", menu=m_model, underline=0)

        # ---------------- 作图 ----------------
        m_plot = tk.Menu(mb, tearoff=0, font=self.MENU_FONT)
        for lab, kind in (("时序图", "time"),
                          ("相平面图", "phase2d"),
                          ("三维相图", "phase3d"),
                          ("庞加莱截面", "poincare"),
                          ("分岔图", "bifurcation"),
                          ("Lyapunov 指数谱图", "lyapunov")):
            m_plot.add_command(
                label=lab,
                command=lambda k=kind: self._run_single(k))
        m_plot.add_separator()
        m_plot.add_command(label="功率谱 (FFT)",
                           command=lambda: self._run_extended("power"))
        m_plot.add_command(label="吸引子盆",
                           command=lambda: self._run_extended("basin"))
        m_plot.add_command(label="双参数扫描 (LE 平面)",
                           command=lambda: self._run_extended("scan2d"))
        m_plot.add_command(label="分形维 (盒计数)",
                           command=lambda: self._run_extended("boxdim"))
        m_plot.add_separator()
        m_plot.add_command(label="全部分析 (按勾选项)", command=self.on_run)
        m_plot.add_separator()
        m_plot.add_command(label="保存当前图…", command=self.on_save_current)
        m_plot.add_command(label="保存所有图片…", command=self.on_save_all)
        m_plot.add_command(label="打开输出目录", command=self.open_outdir)
        mb.add_cascade(label="作图", menu=m_plot, underline=0)

        # ---------------- 帮助 ----------------
        m_help = tk.Menu(mb, tearoff=0, font=self.MENU_FONT)
        m_help.add_command(label="使用帮助 (F1)", command=self.on_help)
        m_help.add_separator()
        m_help.add_command(label="关于", command=self.on_about)
        mb.add_cascade(label="帮助", menu=m_help, underline=0)

        self.config(menu=mb)

        # 快捷键 (不覆盖文本框自带的 Ctrl+C/V/X)
        self.bind_all("<Control-n>", lambda e: (self.on_file_new(), "break")[1])
        self.bind_all("<Control-N>", lambda e: (self.on_file_new(), "break")[1])
        self.bind_all("<Control-o>", lambda e: (self.on_file_open(), "break")[1])
        self.bind_all("<Control-O>", lambda e: (self.on_file_open(), "break")[1])
        self.bind_all("<Control-s>", lambda e: (self.on_file_save(), "break")[1])
        self.bind_all("<Control-S>", lambda e: (self.on_file_save(), "break")[1])
        self.bind_all("<Control-q>", lambda e: (self.on_quit(), "break")[1])
        self.bind_all("<Control-Q>", lambda e: (self.on_quit(), "break")[1])
        self.bind_all("<F9>", lambda e: (self.on_parse(), "break")[1])
        self.bind_all("<F1>", lambda e: (self.on_help(), "break")[1])

    # ---------------- 编辑: 对当前焦点输入框做剪贴板操作 ----------------
    def _edit_clip(self, op):
        w = self.focus_get()
        if not isinstance(w, (tk.Text, tk.Entry, ttk.Entry)):
            messagebox.showinfo("编辑", "请先把光标放到要编辑的输入框内,\n"
                                       "再使用编辑菜单。")
            return
        try:
            if op == "select":
                if isinstance(w, tk.Text):
                    w.tag_add("sel", "1.0", "end-1c")
                    w.mark_set("insert", "1.0")
                else:
                    w.select_range(0, tk.END)
            elif op == "delete":
                if isinstance(w, tk.Text):
                    try:
                        w.delete("sel.first", "sel.last")
                    except tk.TclError:
                        w.delete("insert", "insert+1c")
                else:
                    try:
                        w.delete(w.index("sel.first"), w.index("sel.last"))
                    except tk.TclError:
                        pass
            else:
                w.event_generate(f"<<{op}>>")
        except tk.TclError:
            pass

    # ---------------- 文件 ----------------
    def _require_idle(self):
        """有后台计算在跑时提示并返回 False"""
        if self.worker is not None and self.worker.is_alive():
            messagebox.showwarning("提示", "有分析正在进行, 请先停止或等待完成")
            return False
        return True

    def on_file_new(self):
        if not self._require_idle():
            return
        if not messagebox.askyesno("新建系统",
                                   "新建将清空当前方程/参数/初值, 是否继续?"):
            return
        self._sys_file_path = None
        self._sync_preset_entry()
        self.eq_text.delete("1.0", tk.END)
        self.var_var.set("x, y, z")
        self.alpha_var.set("1")
        self.ic_text.delete("1.0", tk.END)
        self.ic_text.insert("1.0", "1, 1, 1")
        self.note_text.delete("1.0", tk.END)
        for w in self.param_frame.winfo_children():
            w.destroy()
        self.param_vars = {}
        self.system = None
        self.state_lbl.configure(text="未载入", foreground="#a00")
        self._set_info("")
        self._set_eq_info("")
        self.title(f"{APP_TITLE}   v{APP_VERSION}")
        self._log("[文件] 新建系统: 已清空, 请在方程区输入微分方程")

    def _read_sys_file(self, path):
        """解析系统定义文件: '# 关键字: 值' 行 + 方程行"""
        with open(path, "r", encoding="utf-8") as fh:
            lines = fh.read().splitlines()
        eqs, varnames, params, ics, t_end, alpha = [], "", {}, "", None, ""
        for ln in lines:
            s = ln.strip()
            if not s:
                continue
            if s.startswith("#"):
                body = s.lstrip("#").strip()
                for key, store in (("变量", "var"), ("vars", "var"),
                                   ("参数", "param"), ("params", "param"),
                                   ("初值", "ic"), ("ic", "ic"),
                                   ("积分时长", "tend"), ("t_end", "tend"),
                                   ("阶数", "alpha"), ("alpha", "alpha"),
                                   ("order", "alpha"), ("orders", "alpha")):
                    if body.lower().startswith(key.lower() + ":") or \
                            body.startswith(key + ":"):
                        val = body.split(":", 1)[1].strip()
                        if store == "var":
                            varnames = val
                        elif store == "param":
                            for kv in val.replace("，", ",").split(","):
                                if "=" in kv:
                                    k, v = kv.split("=", 1)
                                    params[k.strip()] = v.strip()
                        elif store == "ic":
                            ics = val
                        elif store == "tend":
                            t_end = val
                        elif store == "alpha":
                            alpha = val
                        break
            else:
                eqs.append(s)
        if not eqs:
            raise ValueError("文件中没有方程行")
        return eqs, varnames, params, ics, t_end, alpha

    def on_file_open(self):
        if not self._require_idle():
            return
        path = filedialog.askopenfilename(
            title="打开系统定义文件",
            initialdir=_example_dir(),
            filetypes=[("系统定义/文本", "*.txt *.ode *.fde *.sde *.dde *.pde *.sys *.dat"),
                       ("所有文件", "*.*")])
        if not path:
            return
        self._load_sys_file(path)

    def _load_sys_file(self, path):
        """读取系统定义文件并填入界面; 成功返回 True"""
        try:
            eqs, varnames, params, ics, t_end, alpha = self._read_sys_file(path)
        except Exception as exc:
            messagebox.showerror("打开失败", f"无法读取文件:\n{exc}")
            return False
        self.eq_text.delete("1.0", tk.END)
        self.eq_text.insert("1.0", "\n".join(eqs))
        if varnames:
            self.var_var.set(varnames)
        if alpha:
            self.alpha_var.set(alpha)
        self.on_identify(keep_values=False)
        for k, v in params.items():
            if k in self.param_vars:
                self.param_vars[k].set(v)
        if ics:
            self.ic_text.delete("1.0", tk.END)
            self.ic_text.insert("1.0", ics)
        if t_end:
            # 换系统即视为重置绘图区间: 终点重新跟随新的积分时长
            self._plot_t1_manual = False
            self.plot_t0_var.set("")
            self.t_end_var.set(t_end)
        self._sys_file_path = path
        # 文件格式兼容: .dde/.pde 在缺少对应内核的版本仅可查看定义
        _ext = os.path.splitext(path)[1].lower()
        if _ext in (".dde", ".pde"):
            import importlib.util as _ilu
            _mod = ("dynanasys.dde" if _ext == ".dde"
                    else "dynanasys.pdelite")
            if _ilu.find_spec(_mod) is None:
                messagebox.showinfo(
                    "文件已打开",
                    f"已载入 {_ext} 系统定义（格式兼容）。\n"
                    f"但本版本未包含 {('DDE' if _ext == '.dde' else 'PDE')} 计算内核，"
                    f"仅可查看定义；计算请使用 dynsys13 (4.0)。")
        self._sync_preset_entry()
        self.title(f"{os.path.basename(path)} - {APP_TITLE}")
        self._log(f"[文件] 已打开: {path}")
        self.on_parse()
        self._warmup_kernels_bg()
        return True

    # ------------------------------------------------------------------
    # C9 · 会话保存 / 恢复（.dses，含建模页 + 分析开关）
    # ------------------------------------------------------------------
    def _session_state(self):
        """收集当前建模页 + 分析开关，返回可 JSON 序列化的 dict。"""
        from dynanasys import __version__ as _appver
        eqs = self._get_equations()
        toggles = {}
        for t in ("do_time", "do_phase2d", "do_phase3d", "do_poincare",
                  "do_bifurcation", "do_lyapunov", "do_power", "do_boxdim",
                  "do_basin", "do_scan2d"):
            v = getattr(self, t, None)
            if v is not None:
                toggles[t] = bool(v.get())
        return {
            # "app" 是 .dses 会话文件的格式标记(勿改: 改了就读不了旧会话文件)
            "app": "DynAnaSys", "format": "dses/1",
            "version": _appver,
            "variables": self.var_var.get().strip(),
            "alpha": self.alpha_var.get().strip(),
            "equations": eqs,
            "params": {k: v.get().strip()
                       for k, v in self.param_vars.items()},
            "ic": [s.strip() for s in
                   self.ic_text.get("1.0", tk.END).split(",") if s.strip()],
            "t_end": self.t_end_var.get().strip(),
            "preset": self.preset_var.get(),
            "toggles": toggles,
        }

    def on_save_session(self):
        """把当前会话（建模页 + 分析开关）保存为 .dses JSON。"""
        if not self._require_idle():
            return
        state = self._session_state()
        if not state["equations"]:
            messagebox.showwarning("保存会话", "方程为空, 无可保存内容")
            return
        path = filedialog.asksaveasfilename(
            title="保存会话 (.dses)",
            initialfile="session.dses", defaultextension=".dses",
            filetypes=[("DynAnaSys 会话", "*.dses"), ("所有文件", "*.*")])
        if not path:
            return
        try:
            import json
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(state, fh, ensure_ascii=False, indent=2)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self._log(f"[会话] 已保存: {path}")

    def on_open_session(self):
        """从 .dses 恢复建模页 + 分析开关（不覆盖已解析结果直到 on_parse）。"""
        if not self._require_idle():
            return
        path = filedialog.askopenfilename(
            title="打开会话 (.dses)",
            filetypes=[("DynAnaSys 会话", "*.dses"), ("所有文件", "*.*")])
        if not path:
            return
        try:
            import json
            state = json.load(open(path, encoding="utf-8"))
            if state.get("app") != "DynAnaSys" or state.get("format") != "dses/1":
                raise ValueError("不是有效的 DynAnaSys 会话文件")
            self.var_var.set(state.get("variables", ""))
            a = state.get("alpha", "1")
            self.alpha_var.set(a if a else "1")
            self.eq_text.delete("1.0", tk.END)
            self.eq_text.insert("1.0", "\n".join(state.get("equations", [])))
            self.preset_var.set(state.get("preset", ""))
            self._rebuild_param_entries(
                list(state.get("params", {}).keys()), state.get("params", {}))
            self.ic_text.delete("1.0", tk.END)
            self.ic_text.insert("1.0", ", ".join(state.get("ic", [])))
            self.t_end_var.set(str(state.get("t_end", "300")))
            for t, val in state.get("toggles", {}).items():
                v = getattr(self, t, None)
                if v is not None:
                    v.set(bool(val))
        except Exception as exc:
            messagebox.showerror("打开失败", str(exc))
            return
        self._log(f"[会话] 已载入: {path}")
        self.on_parse()
        self._warmup_kernels_bg()

    def _write_sys_file(self, path):
        eqs = self._get_equations()
        if not eqs:
            raise ValueError("方程为空, 无可保存内容")
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("# 动力系统定义 (dynanasys)\n")
            fh.write(f"# 变量: {self.var_var.get().strip()}\n")
            a_txt = self.alpha_var.get().strip()
            if a_txt:
                try:
                    # 全 1 或无实义时 parse_orders_text 返回 {}, 不必落盘
                    if parse_orders_text(a_txt, len(eqs)):
                        fh.write(f"# 阶数: {a_txt}\n")
                except EquationParseError:
                    pass
            for e in eqs:
                fh.write(e + "\n")
            if self.param_vars:
                kv = ", ".join(f"{k}={v.get().strip()}"
                               for k, v in self.param_vars.items())
                fh.write(f"# 参数: {kv}\n")
            ic = self.ic_text.get("1.0", tk.END).strip()
            if ic:
                fh.write(f"# 初值: {ic.splitlines()[0].strip()}\n")
            fh.write(f"# 积分时长: {self.t_end_var.get().strip()}\n")

    def on_file_save(self):
        if not self._require_idle():
            return
        if not self._sys_file_path:
            self.on_file_save_as()
            return
        try:
            self._write_sys_file(self._sys_file_path)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self._log(f"[文件] 已保存: {self._sys_file_path}")

    def on_file_save_as(self):
        if not self._require_idle():
            return
        path = filedialog.asksaveasfilename(
            title="另存系统定义文件",
            initialdir=_example_dir(),
            initialfile="my_system.ode",
            defaultextension=".ode",
            filetypes=[("整数阶 ODE", "*.ode"),
                       ("分数阶 FDE", "*.fde"),
                       ("随机系统 SDE", "*.sde"),
                       ("时滞系统 DDE", "*.dde"),
                       ("偏微分 PDE", "*.pde"),
                       ("系统定义/文本", "*.txt *.sys *.dat"),
                       ("所有文件", "*.*")])
        if not path:
            return
        try:
            self._write_sys_file(path)
        except Exception as exc:
            messagebox.showerror("保存失败", str(exc))
            return
        self._sys_file_path = path
        self.title(f"{os.path.basename(path)} - {APP_TITLE}")
        self._log(f"[文件] 已另存: {path}")

    def on_file_close(self):
        if not self._require_idle():
            return
        if not messagebox.askyesno("关闭系统", "关闭当前系统并清空结果?"):
            return
        self._sys_file_path = None
        self._sync_preset_entry()
        self.system = None
        self.figs = []
        self.saved_paths = []
        self.fig_list.delete(0, tk.END)
        self.state_lbl.configure(text="未载入", foreground="#a00")
        self._set_info("")
        self._set_eq_info("")
        self.title(f"{APP_TITLE}   v{APP_VERSION}")
        self._log("[文件] 已关闭当前系统")

    def on_quit(self):
        if self.worker is not None and self.worker.is_alive():
            if not messagebox.askyesno("退出", "分析正在进行, 确定退出?"):
                return
        self.destroy()

    # ---------------- 计算 ----------------
    def on_calc_equilibria(self):
        system = self.on_parse()
        if system is None:
            return
        self.nb.select(0)
        self._update_equilibria(system)   # 结果同时写入「分析结果」栏

    def _get_parsed_system(self):
        """菜单计算项共用: 确保已解析; 失败返回 None"""
        system = self.on_parse()
        if system is None:
            raise ValueError("系统解析失败, 请先检查方程")
        return system

    def on_calc_jacobian(self):
        if not self._require_idle():
            return
        try:
            system = self._get_parsed_system()
        except ValueError as exc:
            messagebox.showwarning("提示", str(exc))
            return
        jac = getattr(system, "_jac_expr", None)
        if jac is None:
            messagebox.showerror("错误", "系统未提供符号雅可比矩阵")
            return
        lines = [f"符号雅可比矩阵 J (行=方程 f_i, 列=变量 {', '.join(system.variables)}):",
                 ""]
        for i in range(system.dim):
            for j in range(system.dim):
                expr = str(jac[i, j])
                lines.append(f"  ∂({system.exprs[i]})/∂{system.variables[j]}"
                             f" = {expr if expr else '0'}")
            lines.append("")
        if system.param_names:
            lines.append("参数取值: " + ", ".join(
                f"{p}={system.params[p]:g}" for p in system.param_names))
        self._show_text_dialog("雅可比矩阵", "\n".join(lines))
        self._log("[计算] 雅可比矩阵: 已生成 (符号形式)")

    def _equilibria_or_warn(self, system):
        try:
            eqs = engine.equilibria(system)
        except Exception as exc:
            messagebox.showerror("计算失败",
                                 f"平衡点求解失败:\n{exc}\n\n"
                                 "提示: 特征值分析只对自治系统有定义")
            return None
        if not eqs:
            messagebox.showinfo("平衡点", "未找到实平衡点, 无法计算特征多项式/特征根")
            return None
        return eqs

    def on_calc_charpoly(self):
        if not self._require_idle():
            return
        try:
            system = self._get_parsed_system()
        except ValueError as exc:
            messagebox.showwarning("提示", str(exc))
            return
        eqs = self._equilibria_or_warn(system)
        if not eqs:
            return
        lines = ["各平衡点处 J 的特征多项式  p(λ) = det(λI − J):", ""]
        for n, e in enumerate(eqs):
            pt = ", ".join(f"{v:g}" for v in e["point"])
            lines.append(f"平衡点 P{n+1}({pt})  类型: {e['type']}")
            try:
                J = system.jacobian(0.0, np.asarray(e["point"])[None, :])[0]
                coeffs = np.real_if_close(np.poly(J), tol=1000).real
                lines.append(f"  p(λ) = {self._fmt_poly(coeffs)}")
            except Exception as exc:
                lines.append(f"  计算失败: {exc}")
            lines.append("")
        self._show_text_dialog("特征多项式", "\n".join(lines))
        self._log(f"[计算] 特征多项式: {len(eqs)} 个平衡点")

    def on_calc_eigen(self):
        if not self._require_idle():
            return
        try:
            system = self._get_parsed_system()
        except ValueError as exc:
            messagebox.showwarning("提示", str(exc))
            return
        eqs = self._equilibria_or_warn(system)
        if not eqs:
            return
        lines = ["各平衡点处 J 的特征根 (特征值):", ""]
        for n, e in enumerate(eqs):
            pt = ", ".join(f"{v:g}" for v in e["point"])
            lines.append(f"平衡点 P{n+1}({pt})  类型: {e['type']}")
            for z in np.atleast_1d(e["eigs"]):
                z = complex(z)
                if abs(z.imag) < 1e-12:
                    lines.append(f"    λ = {z.real:+.6f}")
                else:
                    lines.append(f"    λ = {z.real:+.6f} ± "
                                 f"{abs(z.imag):.6f}i")
            lines.append("")
        self._show_text_dialog("特征根", "\n".join(lines))
        self._log(f"[计算] 特征根: {len(eqs)} 个平衡点")

    def on_calc_frac_stability(self):
        """分数阶平衡点稳定性: Matignon 判据 + 临界阶数 α*"""
        if not self._require_idle():
            return
        try:
            system = self._get_parsed_system()
        except ValueError as exc:
            messagebox.showwarning("提示", str(exc))
            return
        # 阶数取系统实际生效值: α 框可能是逗号列表(非同阶), float() 会失败
        alpha = float(getattr(system, "alpha", 1.0))
        try:
            eqs = fengine.fractional_equilibria(system, alpha)
        except Exception as exc:
            messagebox.showerror("计算失败", str(exc))
            return
        if not eqs:
            messagebox.showinfo("平衡点", "未找到实平衡点")
            return
        incomm = not getattr(system, "commensurate", True)
        if incomm:
            # 非同阶: Matignon 单扇区判据不适用, 用 Deng-Li-Lu / IMFOS
            orders = list(getattr(system, "orders", [alpha] * system.dim))
            lines = ["非同阶分数阶平衡点稳定性 (Caputo 导数)",
                     f"各方程阶数 α = ({', '.join(f'{o:g}' for o in orders)})",
                     "判据 (Deng-Li-Lu / IMFOS, Tavazoei & Haeri 2008):",
                     "  令 M=lcm(各阶分母), θ=π/(2M); 解 det[diag(λ^{Mαᵢ})−J]=0",
                     "  IMFOS = θ − min|arg λ|;  ≥0 平衡点不稳定(可能有混沌, 非充分)",
                     "  <0  平衡点渐近稳定(吸引域内不可能有混沌)",
                     ""]
            for n, e in enumerate(eqs):
                pt = ", ".join(f"{v:g}" for v in e["point"])
                lines.append(f"平衡点 P{n+1}({pt})   结论: {e['ftype']}")
                if e.get("imfos") is not None:
                    lines.append(f"    IMFOS = {e['imfos']:+.6g}   "
                                 f"M = {e.get('M')},  m = {e.get('ms')},  "
                                 f"θ = π/(2M) = {e.get('margin'):.4f} rad "
                                 f"({np.degrees(e.get('margin', 0)):.2f}°)")
                    lines.append(f"    min|arg λ| = {e.get('min_angle'):.6f} rad")
                    lines.append(f"    → {'✓ 混沌必要条件满足 (可能, 非充分)' if e.get('chaos_possible') else '✗ 该平衡点渐近稳定, 吸引域内不可能有混沌'}")
                else:
                    lines.append(f"    {e.get('fdetail', '')}")
                lines.append("")
            lines.append("注: 阶数按分母 ≤ 100 有理化, M=lcm(分母);")
            lines.append("    扫阶时 M 会跳变, IMFOS 临界值为网格近似。")
            lines.append("    IMFOS 仅为必要条件, 非充分 (Chen (1,1,0.6) 是反例)。")
        else:
            thr = np.degrees(alpha * np.pi / 2)
            lines = ["分数阶平衡点稳定性 (Caputo 导数)",
                     f"阶数 α = {alpha:g},  稳定扇区: |arg λ| > απ/2 = {thr:.2f}°",
                     "判据 (Matignon): 全部特征值落入稳定扇区 ⟹ 渐近稳定",
                     ""]
            for n, e in enumerate(eqs):
                pt = ", ".join(f"{v:g}" for v in e["point"])
                lines.append(f"平衡点 P{n+1}({pt})   结论: {e['ftype']}")
                for z in np.atleast_1d(e["eigs"]):
                    z = complex(z)
                    ang = abs(np.degrees(np.angle(z)))
                    imag = "" if abs(z.imag) < 1e-12 else f" ± {abs(z.imag):.6f}i"
                    lines.append(f"    λ = {z.real:+.6f}{imag}"
                                 f"   |arg λ| = {ang:6.2f}°   "
                                 f"{'在稳定扇区内' if ang > thr else '★ 在不稳定扇区内'}")
                if e.get("alpha_star") is not None:
                    lines.append(f"    临界阶数 α* = {e['alpha_star']:.4f}"
                                 f"  →  α < α* 时该平衡点渐近稳定")
                lines.append("")
            if alpha >= 1.0 - 1e-12:
                lines.append("提示: 当前 α=1, 已退化为整数阶判据 Re(λ)<0。")
        self._show_text_dialog("分数阶稳定性", "\n".join(lines))
        self._log(f"[计算] 分数阶稳定性: {'非同阶 IMFOS' if incomm else f'α={alpha:g}'}, {len(eqs)} 个平衡点")

    @staticmethod
    def _fmt_poly(coeffs, var="λ", tol=1e-10):
        """把 (最高次在前) 的系数数组格式化为 λ^2 − 1.2λ + 3.4 形式"""
        n = len(coeffs) - 1
        parts = []
        for i, c in enumerate(coeffs):
            p = n - i
            if abs(c) < tol:
                continue
            mag = abs(c)
            num = "" if abs(mag - 1.0) < tol and p > 0 else f"{mag:.4g}"
            if p == 0:
                term = f"{mag:.4g}"
            elif p == 1:
                term = f"{num}{var}"
            else:
                term = f"{num}{var}^{p}"
            parts.append((c < 0, term))
        if not parts:
            return "0"
        s = ("−" if parts[0][0] else "") + parts[0][1]
        for neg, t in parts[1:]:
            s += (" − " if neg else " + ") + t
        return s

    def on_menu_le_fixed(self):
        self.nb.select(5)             # 切到「稳定性分析」页 (定点 LE 已迁至此)
        self.on_basic_le_fixed()

    def on_menu_ky(self, inline=False):
        """计算菜单: 由当前参数/初值的单点 Lyapunov 谱算 Kaplan-Yorke 维数

        inline=False (菜单调用) -> 结果弹 Toplevel 对话框 (原有行为)
        inline=True  (「稳定性分析」页按钮) -> 结果写入页内 ky_result, 不弹窗
        """
        if not self._require_idle():
            return
        self._ky_inline = bool(inline)
        system = self.on_parse()
        if system is None:
            return
        try:
            t_trans = float(self.le_trans_var.get())
            t_win = float(self.le_win_var.get())
            dt = float(self.le_dt_var.get())
        except ValueError:
            messagebox.showerror("设置错误", "瞬态/采样时长/步长必须为数字")
            return
        ic_list = self._get_ic_list()
        ic = ic_list[0] if ic_list else [0.95, 0.95, 0.0]

        self.token = CancelToken()
        self.token.set_progress_cb(lambda frac, msg: self.msgq.put(
            ("progress", frac, msg)))
        self._log("[K-Y 维数] 正在计算单点 Lyapunov 谱 …")
        if inline:
            self._set_ky_result("正在计算 Lyapunov 谱 …")

        def work():
            try:
                _, le = engine.lyapunov_spectrum(
                    system, ic=ic, t_trans=t_trans, t_win=t_win, dt=dt,
                    token=self.token,
                    phi_delayed=self.le_phi_delayed.get())
                row = [float(v) for v in np.asarray(le, dtype=float).ravel()]
                d = kaplan_yorke_dimension(row)
                ls = ", ".join(f"L{k+1}={v:+.4f}"
                               for k, v in enumerate(row))
                tag = "  (混沌)" if row[0] > 1e-3 else ""
                txt = (f"系统: {', '.join(system.variables)}\n"
                       f"初值: {', '.join(f'{v:g}' for v in ic)}\n\n"
                       f"Lyapunov 谱: {ls}{tag}\n"
                       f"ΣL = {sum(row):+.4f}\n"
                       f"Kaplan-Yorke 维数 D_KY = {d:.4f}")
                self.msgq.put(("ky", txt))
            except RuntimeError as exc:
                if "中止" in str(exc):
                    self.msgq.put(("ky", "[已中止] Kaplan-Yorke 维数计算"))
                else:
                    self.msgq.put(("ky", f"[错误] {exc}"))
            except Exception as exc:
                self.msgq.put(("ky", f"[错误] {exc}"))

        threading.Thread(target=work, daemon=True).start()

    # ---------------- 作图: 单项运行 ----------------
    def _run_single(self, kind):
        if not self._require_idle():
            return
        flags = {"time": self.do_time, "phase2d": self.do_phase2d,
                 "phase3d": self.do_phase3d, "poincare": self.do_poincare,
                 "bifurcation": self.do_bifurcation,
                 "lyapunov": self.do_lyapunov}
        if kind not in flags:
            return
        for k, v in flags.items():
            v.set(k == kind)
        self._log(f"[作图] 仅运行: {kind}")
        self.on_run()

    # ---------------- 帮助 ----------------
    def on_help(self):
        """打开帮助文档 (HTML)。文件或浏览器不可用时回退到内置纯文本帮助。"""
        path = self._find_help_file()
        if path:
            try:
                import webbrowser
                if webbrowser.open(os.path.abspath(path)):
                    self._log(f"[帮助] 已打开帮助文档: {os.path.basename(path)}")
                    return
                self._log("[帮助] 无法打开网页帮助, 改用内置文本帮助。")
            except Exception as exc:
                self._log(f"[帮助] 网页帮助打开失败 ({exc}), 改用内置文本。")
        self._show_builtin_help()

    def _find_help_file(self):
        """定位帮助 HTML: 优先 dynanasys 子目录, 再退到 run_gui.py 同目录。"""
        here = os.path.dirname(os.path.abspath(__file__))
        for c in (os.path.join(here, "dynanasys", "help.html"),
                  os.path.join(here, "help.html"),
                  os.path.join(os.path.dirname(here), "help.html")):
            if os.path.isfile(c):
                return c
        return None

    def _show_builtin_help(self):
        text = (
            f"{APP_NAME} — 偏微分方程动力系统 — 使用帮助\n"
            + "=" * 52 + "\n\n"
            "1. 定义系统\n"
            "  · 「系统定义」页每行输入一个方程, 形如 dx/dt = a*y*z\n"
            "    (也支持 x' = ... 或只写右端表达式)\n"
            "  · 变量名用逗号分隔; 点「识别参数」自动从方程提取参数\n"
            "  · 初值每行一组, 多组将同时积分并叠加显示\n"
            "  · 「阶数 α」填 1 为整数阶; 填 0<α<1 则为分数阶(Caputo)系统,\n"
            "    也可直接在方程左端写 D^0.9 x = ... / dx/dt^0.9 = ...\n\n"
            "2. 选择分析项目\n"
            "  · 「基础性分析」页勾选要计算的项目并设置参数\n"
            "  · 快项: 时序图 / 相平面图 / 三维相图 (积分一次, 秒级)\n"
            "  · 慢项: 庞加莱截面 / 分岔图 / Lyapunov 指数谱 (参数扫描)\n"
            "  · 「三维投影」框可任选投影组合, 如 x,y,z; x,y,w (留空=全部)\n"
            "  · 分岔图的「扫描参数」可选 α —— 把阶数本身当分岔参数\n"
            "    (0<α<1 走 Caputo PECE, 代价随步数平方增长, 先小步数试跑)\n\n"
            "3. 运行与查看\n"
            "  · 点绿色「运行分析」; 途中可「停止」\n"
            "  · 右侧列表点击图名查看大图; 「保存所有图片」一键导出\n"
            "    PNG+SVG 到输出目录\n\n"
            "4. 菜单栏\n"
            "  · 文件: 系统定义文件(*.ode)的 新建/打开/保存/另存\n"
            "    (# 变量: / # 参数: / # 初值: / # 阶数: 行可选)\n"
            "  · 编辑: 对方程/初值等输入框做剪切/复制/粘贴/全选\n"
            "  · 计算: 平衡点 / 雅可比矩阵 / 特征多项式 / 特征根 /\n"
            "    分数阶稳定性 (Matignon 判据与临界阶数 α*) /\n"
            "    Lyapunov 指数谱 (定点与扫描; 整数阶 / 分数阶均可) /\n"
            "    Kaplan-Yorke 维数\n"
            "  · 作图: 单独运行某一类图 (含功率谱/吸引子盆/\n"
            "    双参数扫描/分形维), 不必反复勾选\n\n"
            "5. 常用快捷键\n"
            "  Ctrl+N 新建   Ctrl+O 打开   Ctrl+S 保存\n"
            "  Ctrl+Shift+S 另存   Ctrl+Q 退出   F9 解析   F1 帮助\n")
        self._show_text_dialog("使用帮助", text)

    def on_about(self):
        try:
            from dynanasys._accel import _have_numba
            accel = "Numba JIT 加速: " + ("可用" if _have_numba() else "未启用")
        except Exception:
            accel = "Numba JIT 加速: 未知"
        messagebox.showinfo(
            "关于",
            f"{APP_NAME}  v{APP_VERSION}\n"
            "偏微分方程动力系统 (PDE) — DynAnaSys 系列\n\n"
            "面向动力系统研究的图形化分析工具\n"
            "支持整数阶 2-6 维系统的 时序/相图/庞加莱截面/\n"
            "分岔图/Lyapunov 指数谱分析\n"
            "(Kaplan-Yorke 维数随谱算出, 不单独成图;\n"
            "亦可用『计算 → Kaplan-Yorke 维数』单独计算)\n"
            "支持分数阶 2-6 维系统 (Caputo PECE, 0<α≤1) 的\n"
            "时序/相图/α 分岔/Matignon 稳定性分析\n"
            "支持随机系统 2-6 维 (SDE, Itô/Stratonovich) 的\n"
            "时序/相图(MC 系综)/随机庞加莱/随机分岔/\n"
            "对数 Lyapunov 指数\n\n"
            f"Python {sys.version.split()[0]}   {accel}\n"
"© 2026 陇南师范学院 杜争光\n"
            "人工智能辅助：WorkBuddy")

    def _show_text_dialog(self, title, text, width=92, height=26):
        """只读文本对话框(带复制按钮), 供计算类菜单项展示结果"""
        from tkinter.scrolledtext import ScrolledText
        dlg = tk.Toplevel(self)
        dlg.title(title)
        dlg.transient(self)
        dlg.geometry("760x480")
        frm = ttk.Frame(dlg, padding=8)
        frm.pack(fill=tk.BOTH, expand=True)
        st = ScrolledText(frm, font=("Consolas", 10), wrap=tk.NONE)
        st.pack(fill=tk.BOTH, expand=True)
        st.insert("1.0", text)
        st.configure(state=tk.DISABLED)
        btns = ttk.Frame(frm)
        btns.pack(fill=tk.X, pady=(6, 0))

        def copy_all():
            self.clipboard_clear()
            self.clipboard_append(text)
            self._log(f"[{title}] 结果已复制到剪贴板")

        ttk.Button(btns, text="复制全部", command=copy_all).pack(side=tk.LEFT)
        ttk.Button(btns, text="关闭", command=dlg.destroy).pack(
            side=tk.RIGHT)


def self_test(log_path=None):
    """冻结环境自检——不弹窗, 供 dist/PDEDynSys/PDEDynSys.exe --selftest 调用

    检查项: 解释与依赖版本 / Numba JIT(含 parallel) 能否真正编译运行 /
            各 matplotlib 后端 / 解析+积分+庞加莱+分岔+Lyapunov 全链路 /
            PNG+SVG 出图 / CSV 导出。结果打印到 stdout 并写入 selftest.log。

    Returns 0 全部通过, 否则 1。
    """
    import time
    import traceback

    # 冻结 exe 在 Windows 控制台下 stdout 可能是 GBK:
    # 任何 GBK 无法编码的字符都会让 print 抛 UnicodeEncodeError 而中断整轮自检,
    # 因此统一用 replace 兜底, 并且下面的输出文本一律只用 GBK 可表示的字符。
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")
        except Exception:
            pass

    lines = []

    def emit(msg=""):
        print(msg, flush=True)
        lines.append(str(msg))

    results = []

    def check(name, fn):
        """执行一项检查; 记录 PASS/FAIL 并返回是否成功"""
        t0 = time.perf_counter()
        try:
            detail = fn()
        except Exception as exc:  # 任何异常都算失败, 但不能中断后续检查
            results.append((name, False))
            emit(f"[FAIL] {name}  ({time.perf_counter()-t0:.2f}s)")
            emit(f"       {type(exc).__name__}: {exc}")
            for ln in traceback.format_exc().strip().splitlines()[-4:]:
                emit("       " + ln)
            return False
        dt = time.perf_counter() - t0
        results.append((name, True))
        tail = f" -> {detail}" if detail not in (None, "") else ""
        emit(f"[OK]   {name}  ({dt:.2f}s){tail}")
        return True

    emit("=" * 68)
    emit("PDEDynSys 自检 (selftest)")
    emit("=" * 68)

    # ---------- 1. 运行环境 ----------
    frozen = bool(getattr(sys, "frozen", False))

    def _env():
        if frozen:
            return f"冻结模式 exe = {sys.executable}"
        return f"源码模式 python = {sys.executable}"

    check("运行环境", _env)
    emit(f"       cwd = {os.getcwd()}")

    def _versions():
        mods = ["numpy", "scipy", "sympy", "matplotlib", "numba", "llvmlite"]
        out = []
        for m in mods:
            try:
                mod = __import__(m)
                out.append(f"{m} {getattr(mod, '__version__', '?')}")
            except Exception as exc:
                out.append(f"{m} !! {type(exc).__name__}")
        return ", ".join(out)

    check("核心依赖版本", _versions)

    # ---------- 2. matplotlib 后端 ----------
    def _backends():
        import matplotlib
        # 交互 GUI 后端
        good = []
        for b in ("TkAgg", "Agg", "QtAgg", "WXAgg"):
            try:
                matplotlib.use(b, force=True)
                good.append(b)
            except Exception:
                pass
        matplotlib.use("Agg", force=True)
        if "TkAgg" not in good:
            raise RuntimeError("TkAgg 不可用, 界面无法启动")
        # 矢量/位图导出依赖的后端模块(png 走 agg, 无独立 backend_png)
        bad = []
        for b in ("svg", "pdf", "ps"):
            try:
                __import__("matplotlib.backends.backend_" + b)
            except Exception:
                bad.append(b)
        if bad:
            raise RuntimeError(f"导出后端模块缺失: {', '.join(bad)}")
        return "GUI: " + ", ".join(good) + " | 导出: svg/pdf/ps 模块齐全"

    check("matplotlib 后端", _backends)

    # ---------- 3. Numba JIT ----------
    def _numba():
        from dynanasys._accel import _have_numba
        if not _have_numba():
            return "Numba 不可用 -> 自动降级为纯 Python (功能正常, 速度较慢)"
        import numba
        from numba import njit, prange
        import numpy as np

        @njit(parallel=True, fastmath=False, cache=False)
        def _tiny(n):
            acc = 0.0
            for i in prange(n):
                acc += i * 1.0
            return acc

        val = _tiny(1000)          # 真正触发编译 + parallel 线程层
        assert abs(val - 499500.0) < 1e-6, f"parallel 归约结果异常: {val}"
        return f"numba {numba.__version__}: 编译+parallel prange 归约 OK ({val:.0f})"

    have_numba_jit = check("Numba JIT (parallel)", _numba)

    # ---------- 4. 模型库 / 解析 ----------
    sysmod = {}

    def _models():
        from dynanasys import models
        from dynanasys.parser import ODESystem
        names = [n for n in models.names() if not n.startswith("〔")]
        ps = models.by_name("Lorenz 系统")
        sysmod["lorenz"] = ODESystem(ps.equations, ps.variables, ps.params)
        sysmod["lorez_ps"] = ps
        return (f"模型 {len(names)} 个; Lorenz 解析 dim={sysmod['lorenz'].dim}, "
                f"参数 {list(sysmod['lorenz'].param_names)}")

    def _parse4d_real():
        from dynanasys import models
        from dynanasys.parser import ODESystem
        ps = models.by_name("4D 超混沌系统（两翼蝴蝶）")
        sysmod["d4"] = ODESystem(ps.equations, ps.variables, ps.params)
        return f"四维模型 '{ps.name}' 解析 dim={sysmod['d4'].dim}"

    check("模型库/方程解析", _models)
    check("四维模型解析", _parse4d_real)

    # ---------- 4b. 平衡点完备性(历史上真实出过的漏解 bug, 固化为回归项) ----------
    def _equilibria():
        """平衡点必须找全

        回归用例(用户实测报过来的漏解案例):
            dx/dt = -a*x + b*y - y*z
            dy/dt = -c*x*x*(1-x*x)
            dz/dt = -2*y + y*y          a=2, b=4, c=0.2
        正确答案 4 个: (0,0,0) / (0,2,4) / (1,2,3) / (-1,2,5),
        其中 (0,0,0) 沿 z 轴非孤立。带符号参数直接 sp.solve 时只会得到
        1 个(漏 3 个), 根因与修法见 engine._numeric_exprs。
        """
        from dynanasys import engine
        from dynanasys.parser import ODESystem
        import numpy as np

        s = ODESystem(["dx/dt = -a*x + b*y - y*z",
                       "dy/dt = -c*x*x*(1-x*x)",
                       "dz/dt = -2*y + y*y"],
                      params={"a": 2.0, "b": 4.0, "c": 0.2})
        eqs = engine.equilibria(s)
        want = [(0, 0, 0), (0, 2, 4), (1, 2, 3), (-1, 2, 5)]
        got = [tuple(np.round(e["point"], 6)) for e in eqs]
        miss = [w for w in want
                if not any(np.allclose(np.array(w), np.array(g), atol=1e-6)
                           for g in got)]
        if miss:
            raise RuntimeError(f"漏解 {miss}; 实得 {got}")
        worst = max(engine._residual(s, e["point"]) for e in eqs)
        if worst > 1e-7 * (1.0 + max(np.max(np.abs(e["point"])) for e in eqs)):
            raise RuntimeError(f"残差过大 {worst:.2e}")
        lor = ODESystem(["dx/dt = s*(y-x)", "dy/dt = r*x - y - x*z",
                         "dz/dt = x*y - b*z"],
                        params={"s": 10.0, "r": 28.0, "b": 8.0 / 3})
        if len(engine.equilibria(lor)) != 3:
            raise RuntimeError("Lorenz 平衡点个数异常(应为 3)")
        n_iso = sum(1 for e in eqs if e.get("free"))
        return (f"4 个全中, 最大残差 {worst:.1e}, 非孤立 {n_iso} 个; "
                "Lorenz 3 个")

    check("平衡点求解完备性", _equilibria)

    # ---------- 5. 数值内核 ----------
    def _simulate():
        """engine.simulate -> (t, traj(dim, n))"""
        from dynanasys import engine
        import numpy as np
        t, s = engine.simulate(sysmod["lorenz"], [1.0, 1.0, 1.0], 20.0, 4000)
        arr = np.asarray(s)
        if arr.shape[0] != 3:
            raise RuntimeError(f"轨迹维度异常: {arr.shape}")
        return f"轨迹 {arr.shape[1]} 点 x{arr.shape[0]} 维, 有限值={bool(np.isfinite(arr).all())}"

    check("积分器 simulate", _simulate)

    def _bifurcation():
        """engine.bifurcation -> (xs, ys, info): xs/ys 为每个截面采样点的参数值与记录量"""
        from dynanasys import engine
        import numpy as np
        xs, ys, info = engine.bifurcation(sysmod["lorenz"], "rho",
                                          80.0, 140.0, 30,
                                          ic=[1.0, 1.0, 1.0],
                                          t_trans=20.0, t_win=30.0, dt=0.01,
                                          method="poincare")
        xs = np.asarray(xs, dtype=float)
        ys = np.asarray(ys, dtype=float)
        if info.get("n_steps") != 31:
            raise RuntimeError(f"参数步数异常: {info.get('n_steps')}")
        if xs.size == 0:
            raise RuntimeError("分岔图无采样点(截面可能无穿越)")
        # 采样点应落在扫描区间内
        inside = int(((xs >= 80.0 - 1e-9) & (xs <= 140.0 + 1e-9)).sum())
        return (f"rho 80->140 共 {info['n_steps']} 个参数值, 截面采样 {xs.size} 点"
                f"(落在区间内 {inside}), 方法={info.get('method')}")

    check("分岔扫描 bifurcation", _bifurcation)

    def _bifur_range():
        """分岔图显示范围: 只裁坐标轴, 采样点数必须一个不少"""
        from dynanasys import engine, plotting
        import numpy as np
        xs, ys, info = engine.bifurcation(sysmod["lorenz"], "rho",
                                          80.0, 140.0, 30,
                                          ic=[1.0, 1.0, 1.0],
                                          t_trans=20.0, t_win=30.0, dt=0.01,
                                          method="poincare")
        xs = np.asarray(xs, dtype=float)
        n_all = xs.size

        # 裁一段参数轴后, 采样点数必须不变(只裁"看什么", 不动"算什么")
        figs = plotting.plot_bifurcation(xs, ys, "rho", "x",
                                         xlim=(100.0, 120.0))
        ax = figs[0][1].get_axes()[0]
        xl, xh = ax.get_xlim()
        if abs(xl - 100.0) > 1e-9 or abs(xh - 120.0) > 1e-9:
            raise RuntimeError(f"xlim 未生效: ({xl}, {xh})")
        n_drawn = sum(len(ln.get_xdata()) for ln in ax.lines)
        if n_drawn != n_all:
            raise RuntimeError(
                f"裁剪后点数变了: {n_drawn} != {n_all} (显示范围动了计算!)")
        # 倒序应回退自适应而不是报错
        plotting.plot_bifurcation(xs, ys, "rho", "x", xlim=(140.0, 80.0))
        return (f"裁剪生效 x=[{xl:g}, {xh:g}], 采样点 {n_drawn}/{n_all} 不变; "
                f"倒序自动回退")

    check("分岔图显示范围", _bifur_range)

    def _lyapunov():
        """单点谱: engine.lyapunov_spectrum(scan_param=None) -> (None, LE(dim,))"""
        from dynanasys import engine
        from dynanasys.runner import kaplan_yorke_dimension
        pvals, le = engine.lyapunov_spectrum(sysmod["lorenz"],
                                             ic=[1.0, 1.0, 1.0],
                                             t_trans=20.0, t_win=100.0, dt=0.005)
        if pvals is not None:
            raise RuntimeError(f"单点谱不应返回参数轴: {pvals}")
        le = [float(v) for v in np.asarray(le, dtype=float).ravel()]
        if len(le) != 3:
            raise RuntimeError(f"谱长度应为 3, 实得 {len(le)}")
        s = sum(le)
        div = -(10.0 + 1.0 + 8 / 3)          # Lorenz 散度 = -(sigma+1+beta)
        if abs(s - div) > 1e-2:
            raise RuntimeError(f"sum_L={s:+.4f} 与散度 {div:+.4f} 偏差过大")
        return (f"L = [{', '.join(f'{v:+.4f}' for v in le)}], sum_L={s:+.4f} "
                f"(散度 {div:+.3f}, 一致), D_L={kaplan_yorke_dimension(le):.3f}")

    check("Lyapunov 指数谱", _lyapunov)

    def _le_series():
        """Lyapunov 随参数扫描 -> CSV 导出"""
        from dynanasys import engine
        from dynanasys.runner import export_lyapunov_csv
        import numpy as np
        import tempfile
        pvals = np.linspace(100.0, 160.0, 5)
        _, le = engine.lyapunov_spectrum(sysmod["lorenz"], "rho",
                                         pvals[0], pvals[-1], len(pvals) - 1,
                                         ic=[1.0, 1.0, 1.0],
                                         t_trans=20.0, t_win=60.0, dt=0.005)
        le = np.asarray(le, dtype=float)
        tmp = tempfile.mkdtemp(prefix="dynanasys_selftest_")
        csv_path = os.path.join(tmp, "le.csv")
        export_lyapunov_csv(pvals, le, "rho", csv_path)
        with open(csv_path, "r", encoding="utf-8-sig") as fh:
            lines = fh.read().strip().splitlines()
        if len(lines) != len(pvals) + 1:
            raise RuntimeError(f"CSV 行数异常: {len(lines)}")
        return f"{len(pvals)} 个参数点已导出, 表头: {lines[0]}"

    check("LE 扫描 + CSV 导出", _le_series)

    # ---------- 5b. 分数阶内核 (Caputo PECE / α 分岔 / Matignon) ----------
    def _fractional_kernel():
        """PECE 对 D^αx=-t 的解析解应达机器精度; α=1 必须退化为梯形法"""
        from dynanasys import fengine
        import numpy as np
        errs = [fengine.selftest_pece(a, 0.01, 1.0)[0]
                for a in (1.0, 0.9, 0.75, 0.5)]
        worst = max(errs)
        if worst > 1e-10:
            raise RuntimeError(f"PECE 与解析解偏差过大: {worst:.3e}")
        return ("max|x_num - x_exact| = " +
                ", ".join(f"α={a:g}:{e:.1e}" for a, e in
                          zip((1.0, 0.9, 0.75, 0.5), errs)))

    check("分数阶内核 PECE (解析解标定)", _fractional_kernel)

    def _fractional_system():
        """分数阶系统: 解析 -> 积分 -> α 分岔 -> Matignon 判据"""
        from dynanasys import fengine, engine
        from dynanasys.parser import ODESystem
        import numpy as np
        fs = ODESystem(["dx/dt = 5*y*z", "dy/dt = (x-y)+c*x*z",
                        "dz/dt = 1-x*y"], ["x", "y", "z"], {"c": 3.0},
                       alpha=0.95)
        if not fs.is_fractional:
            raise RuntimeError("阶数未生效")
        t, s = fengine.simulate(fs, [0.95, 0.95, 0.0], 20.0, 2000)
        if s.shape[0] != 3 or not np.isfinite(s).all():
            raise RuntimeError("分数阶轨迹异常")
        xs, ys, info = fengine.alpha_bifurcation(
            fs, 0.85, 1.0, 6, ic=[0.95, 0.95, 0.0],
            t_trans=20.0, t_win=40.0, dt=0.05, plane_var="z", record_var="x")
        if xs.size == 0:
            raise RuntimeError("α 分岔无采样点")
        eqs = fengine.fractional_equilibria(fs, 0.95)
        if not eqs:
            raise RuntimeError("分数阶平衡点求解失败")
        return (f"α=0.95 轨迹 {s.shape[1]} 点; α 分岔 {info['n_points']} 点; "
                f"平衡点 {len(eqs)} 个, 首个结论 '{eqs[0]['ftype']}', "
                f"临界阶数 α*={eqs[0]['alpha_star']:.4f}")

    check("分数阶系统 解析+积分+α分岔", _fractional_system)

    def _le_alpha1():
        """α=1 时的最大 Lyapunov 指数 (整数阶内核)"""
        from dynanasys import fengine
        from dynanasys.parser import ODESystem
        l1 = ODESystem(["dx/dt = 10*(y-x)", "dy/dt = x*(28-z)-y",
                        "dz/dt = x*y-8/3*z"], ["x", "y", "z"], {})
        lam, le = fengine.max_lyapunov_alpha1(l1, ic=[1.0, 1.0, 1.0],
                                              t_trans=10.0, t_win=40.0,
                                              dt=0.005)
        if not (0.5 < lam < 1.5):
            raise RuntimeError(f"Lorenz λ_max 应在 0.9 附近, 实得 {lam:.4f}")
        try:
            fengine.max_lyapunov_alpha1(
                ODESystem(["dx/dt = 10*(y-x)", "dy/dt = x*(28-z)-y",
                           "dz/dt = x*y-8/3*z"], ["x", "y", "z"], {},
                          alpha=0.9))
        except ValueError:
            pass                                  # 预期: α=1 专用封装拒绝 α<1
        else:
            raise RuntimeError("α<1 时应被 α=1 专用封装拒绝 (通用入口见 engine.lyapunov_spectrum)")
        return f"Lorenz λ_max = {lam:+.4f} (α=1, 专用封装); α<1 请用统一入口"

    check("α=1 最大 Lyapunov 指数", _le_alpha1)

    # ---------- 6. 出图 (PNG + SVG) ----------
    outdir = {}
    _STATE = {}

    def _figures():
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from dynanasys import plotting, engine
        import tempfile
        tmp = tempfile.mkdtemp(prefix="dynanasys_selftest_fig_")
        outdir["tmp"] = tmp
        lw = sysmod["lorenz"]
        names = lw.variables
        results = engine.simulate_multi(lw, [[1.0, 1.0, 1.0]], 30.0, 6000)
        figs = (plotting.plot_time_series(results, names)
                + plotting.plot_phase_2d(results, names)
                + plotting.plot_phase_3d(results, names))
        for idx, (fname, fg) in enumerate(figs, 1):
            plotting.finish(fg, os.path.join(tmp, f"selftest_{idx}"), dpi=100)
        plt.close("all")
        made = sorted(os.listdir(tmp))
        if not any(f.endswith(".svg") for f in made):
            raise RuntimeError("SVG 导出失败(应为 backend_svg 缺失)")
        _STATE["figs"] = len(figs)
        return f"{len(figs)} 张图 -> {len(made)} 个文件于 {tmp}"

    check("出图 PNG + SVG", _figures)

    # ---------- 7. 四维: C(4,2) 相平面 + C(4,3) 三维投影 ----------
    def _four_dim_figs():
        import matplotlib
        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
        from dynanasys import plotting, engine
        import os as _os
        d4 = sysmod["d4"]
        tmp = outdir.get("tmp") or os.getcwd()
        results = engine.simulate_multi(d4, [[0.1] * d4.dim], 20.0, 4000)
        figs = plotting.plot_phase_3d(results, d4.variables)
        if len(figs) != 4:
            raise RuntimeError(f"四维应出 4 张三维投影, 实得 {len(figs)}")
        for idx, (fname, fg) in enumerate(figs, 1):
            plotting.finish(fg, _os.path.join(tmp, f"selftest_4d_{idx}"), dpi=80)
        plt.close("all")
        names = ", ".join(f.split(" ", 1)[-1] for f, _ in figs)
        return f"四维 {d4.dim}D -> 三维投影 {len(figs)} 张: {names}"

    check("四维三维投影", _four_dim_figs)

    # ---------- 3.0 新增: 随机动力系统(SDE) ----------
    def _sde_kernel():
        """随机内核 7 项解析标定(OU/几何BM/线性SDE 的矩、Itô-Stratonovich
        转换、多通道稳态方差、对数 Lyapunov、平衡点)

        注意 self_test 的 check() 契约: 返回 detail 字符串, 失败须 raise ——
        check 只按"有没有抛异常"记 PASS/FAIL, 返回 falsy 值不会判失败。
        """
        from dynanasys import sde as _sde
        n_ok, items = _sde.selftest(verbose=False)
        detail = "; ".join(f"{'OK' if ok else 'FAIL'}·{name}"
                           for ok, name, _ in items)
        if n_ok != len(items):
            bad = [(name, det) for ok, name, det in items if not ok]
            raise RuntimeError(
                f"随机内核仅 {n_ok}/{len(items)} 项通过: "
                + "; ".join(f"[{n}] {d}" for n, d in bad))
        return f"{n_ok}/{len(items)} 通过 | {detail}"

    check("随机内核 SDE 解析标定", _sde_kernel)

    def _sde_pipeline():
        """随机系统全链路: 解析 -> 轨道 -> MC系综 -> 庞加莱 -> 对数LE -> 出图"""
        from dynanasys import sde as _sde
        from dynanasys.runner import AnalysisConfig, run_all_stochastic
        import tempfile
        sysm = _sde.StochasticSystem(
            ["dx/dt = -x + sigma*dW",
             "dy/dt = -y + sigma*y*dW"],
            ["x", "y"], {"sigma": 0.4})
        out = tempfile.mkdtemp(prefix="dynanasys_selftest_sde_")
        cfg = AnalysisConfig(
            ic_list=[[0.5, 0.5]], t_end=30.0, n_points=1500,
            do_time=True, do_phase2d=True, do_phase3d=False,
            do_poincare=True, do_bifurcation=False, do_lyapunov=True,
            sd_method="em", sd_n_mc=6, sd_dt=0.01,
            pc_t_trans=10.0, pc_t_win=30.0, pc_plane_var="x",
            le_t_trans=5.0, le_t_win=60.0, le_dt=0.01,
            outdir=out, save=True)
        figs, rep, saved = run_all_stochastic(sysm, cfg, log=lambda *a: None)
        n_files = len(os.listdir(out))
        if len(figs) < 4:
            raise RuntimeError(f"只产出 {len(figs)} 张图, 预期>=4")
        if n_files < 8:
            raise RuntimeError(f"只落盘 {n_files} 个文件, 预期>=8")
        bad = [ln for ln in rep if "失败" in ln or "!!" in ln]
        if bad:
            raise RuntimeError("报告含失败项: " + "; ".join(bad[:3]))
        return (f"{len(figs)} 张图 / {n_files} 个文件; "
                f"2 维 MC系综 + 庞加莱 + 对数LE 全链路")

    check("随机系统全链路 (SDE)", _sde_pipeline)

    # ---------- 汇总 ----------
    ok_n = sum(1 for _, v in results if v)
    emit("-" * 68)
    emit(f"自检结果: {ok_n}/{len(results)} 项通过")
    if not have_numba_jit:
        emit("提示: Numba 不可用, 程序仍可运行(纯 Python 路径), 但分岔/LE 会慢很多。")
    emit("=" * 68)

    # 结果写盘: 冻结 exe 在后台或无控制台时也能回看
    try:
        if log_path is None:
            base = (os.path.dirname(sys.executable) if frozen
                    else os.path.dirname(os.path.abspath(__file__)))
            log_path = os.path.join(base, "selftest.log")
        with open(log_path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(lines) + "\n")
        print(f"(自检日志已写入 {log_path})", flush=True)
    except Exception as exc:
        print(f"(自检日志写入失败: {exc})", flush=True)

    return 0 if ok_n == len(results) else 1


def main():
    if "--selftest" in sys.argv:
        idx = sys.argv.index("--selftest")
        lp = sys.argv[idx + 1] if len(sys.argv) > idx + 1 and not \
            sys.argv[idx + 1].startswith("-") else None
        sys.exit(self_test(lp))
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
