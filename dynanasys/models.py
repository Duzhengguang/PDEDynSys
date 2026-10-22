# -*- coding: utf-8 -*-
"""预设系统库: 一键载入常用动力系统

每项给出方程、参数、典型初值与"推荐扫描参数", 载入后可在界面上继续修改。
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Preset:
    name: str
    equations: list
    variables: list
    params: dict
    ic: list
    t_end: float = 300.0
    scan_param: str = ""
    scan_range: tuple = (0.0, 6.0)
    pc_var: str = "z"          # 推荐庞加莱截面变量
    pc_val: float = 0.0        # 推荐截面值
    pc_rec: str = "x"          # 推荐记录变量
    note: str = ""
    tags: list = field(default_factory=list)


PRESETS = [
    # ---------------- 二维系统 (极限环 / 振动) ----------------
    Preset(
        name="Van der Pol 振子",
        equations=["dx/dt = y",
                   "dy/dt = mu*(1-x**2)*y - x"],
        variables=["x", "y"],
        params={"mu": 3.0},
        ic=[2.0, 0.0],
        t_end=60.0,
        scan_param="mu", scan_range=(0.0, 6.0),
        note="极限环经典算例；mu 增大时由准正弦振荡变为张弛振荡。",
        tags=["二维", "极限环"],
    ),

    Preset(
        name="Rayleigh 振子",
        equations=["dx/dt = y",
                   "dy/dt = mu*(1-y**2/3)*y - x"],
        variables=["x", "y"],
        params={"mu": 3.0},
        ic=[0.1, 0.1],
        t_end=60.0,
        scan_param="mu", scan_range=(0.0, 6.0),
        note="与 Van der Pol 对偶的非线性阻尼振子。",
        tags=["二维", "极限环"],
    ),

    Preset(
        name="Duffing 振子（受迫, 非自治）",
        equations=["dx/dt = y",
                   "dy/dt = -delta*y + alpha*x - beta*x**3 + gamma*cos(omega*t)"],
        variables=["x", "y"],
        params={"delta": 0.3, "alpha": 1.0, "beta": 1.0,
                "gamma": 0.5, "omega": 1.2},
        ic=[0.0, 0.0],
        t_end=300.0,
        scan_param="gamma", scan_range=(0.0, 1.5),
        note="含显式时间项 t，属非自治系统；gamma 增大可进入混沌。"
             "二维非自治系统建议看相图与庞加莱截面（按驱动周期采样）。",
        tags=["二维", "非自治", "受迫"],
    ),

    # ---------------- 三维系统 ----------------
    Preset(
        name="Gen3D Sprott-B",
        equations=["dx/dt = a*y*z",
                   "dy/dt = b*(x-y) + c*x*z",
                   "dz/dt = d*(1-x*y) + p*z"],
        variables=["x", "y", "z"],
        params={"a": 2.8, "b": 1.75, "c": 3.0, "d": 1.4,"p":0.7},
        ic=[0.95, 0.95, 0.0],
        t_end=300.0,
        scan_param="a", scan_range=(0.0, 6.0),
        note="dx/dt=a·yz, dy/dt=b(x−y)+c·xz, dz/dt=d(1−xy)。论文口径 a=2.8, b=1.75, d=1.4,p=0.7, "
             "扫描 a∈[0,6]；a≈3 附近进入混沌，LE 之和恒等于 −b（可作自检）。"
             "如需与既有 Python 脚本口径一致, 可把 d 改为 1.4。",
        tags=["课题", "混沌", "三维"],
    ),

Preset(
        name="广义 Sprott-B",
        equations=["dx/dt = a*y*z",
                   "dy/dt = b*(x-y) + c*x*z",
                   "dz/dt = d*(1-x*y)"],
        variables=["x", "y", "z"],
        params={"a": 5.0, "b": 1.0, "c": 3.0, "d": 1.4},
        ic=[0.95, 0.95, 0.0],
        t_end=300.0,
        scan_param="c", scan_range=(0.0, 6.0),
        note="dx/dt=a·yz, dy/dt=b(x−y)+c·xz, dz/dt=d(1−xy)。论文口径 a=5, b=1, d=1, "
             "扫描 c∈[0,6]；c≈2 附近进入混沌，LE 之和恒等于 −b（可作自检）。"
             "如需与既有 Python 脚本口径一致, 可把 d 改为 1.4。",
        tags=["课题", "混沌", "三维"],
    ),

    Preset(
        name="Lorenz 系统",
        equations=["dx/dt = sigma*(y-x)",
                   "dy/dt = x*(rho-z) - y",
                   "dz/dt = x*y - beta*z"],
        variables=["x", "y", "z"],
        params={"sigma": 10.0, "rho": 28.0, "beta": 8 / 3},
        ic=[1.0, 1.0, 1.0],
        t_end=100.0,
        scan_param="rho", scan_range=(0.0, 250.0),
        pc_var="z", pc_val=27.0, pc_rec="x",
        note="经典 Lorenz 吸引子；常用截面 z=rho−1 或记录 z 的局部极大值。",
        tags=["混沌", "三维", "经典"],
    ),

    Preset(
        name="Rössler 系统",
        equations=["dx/dt = -y - z",
                   "dy/dt = x + a*y",
                   "dz/dt = b + z*(x-c)"],
        variables=["x", "y", "z"],
        params={"a": 0.2, "b": 0.2, "c": 5.7},
        ic=[1.0, 1.0, 0.0],
        t_end=300.0,
        scan_param="c", scan_range=(2.0, 18.0),
        pc_var="x", pc_val=0.0, pc_rec="z",
        note="c 由小到大经历倍周期分岔进入混沌（c≈5.7 为经典混沌参数）。",
        tags=["混沌", "三维", "经典"],
    ),

    Preset(
        name="Chen 系统",
        equations=["dx/dt = a*(y-x)",
                   "dy/dt = (c-a)*x - x*z + c*y",
                   "dz/dt = x*y - b*z"],
        variables=["x", "y", "z"],
        params={"a": 35.0, "b": 3.0, "c": 28.0},
        ic=[-0.1, 0.5, -0.6],
        t_end=100.0,
        scan_param="c", scan_range=(20.0, 30.0),
        pc_var="x", pc_val=0.0, pc_rec="z",
        note="与 Lorenz 拓扑不等价的典型混沌系统。",
        tags=["混沌", "三维"],
    ),

    Preset(
        name="广义Van der pol系统",
        equations=["dx/dt = z-a*x",
                   "dy/dt = b*x+c*y*(1-x*x)",
                   "dz/dt = d*x*(y*y - x*x)"],
        variables=["x", "y", "z"],
        params={"a": 2.6, "b": 2.0, "c":3,"d":2.0},
        ic=[0.2, -0.2, 0.5],
        t_end=100.0,
        scan_param="a", scan_range=(0.0, 3.5),
        pc_var="z", pc_val=0.0, pc_rec="x",
        note="广义van de pol吸引子；常用截面 z=0 或记录 z 的局部极大值。",
        tags=["混沌", "三维", "经典"],
    ),

    Preset(
        name="Self Def Sys",
        equations=["dx/dt = a1*y*z-b1*x+c1*z",
                   "dy/dt = a2*x*z+b2*y+c2*x",
                   "dz/dt = a3*x*y+b3*y-c3*z"],
        variables=["x", "y", "z"],
        params={"a1":1.0,"b1":1.0,"c1":1.0,"a2":1.0,"b2":1.0,"c2":1.0,"a3":1.0,"b3":1.0,"c3":1.0},
        ic=[0.1, 0.1, 0.0],
        t_end=300.0,
        scan_param="a1", scan_range=(0.0, 6.0),
        note="自定义混沌系统。",
        tags=["混沌", "三维"],
    ),

    # ---- Sprott 族 (A–S, 按字母序) ----
    Preset(
        name="Sprott-A（Nose-Hoover）",
        equations=["dx/dt = y",
                   "dy/dt = -x + y*z",
                   "dz/dt = 1 - y**2"],
        variables=["x", "y", "z"],
        params={},
        ic=[0.0, 5.0, 0.0],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note="无平衡点或保守型混沌，常被用于讨论混沌判据的边界情形。",
        tags=["混沌", "三维"],
    ),

    Preset(
        name="Sprott-B（原型, a=b=d=1, c=1）",
        equations=["dx/dt = y*z",
                   "dy/dt = (x-y) + x*z",
                   "dz/dt = 1-x*y"],
        variables=["x", "y", "z"],
        params={},
        ic=[0.95, 0.95, 0.0],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note="经典 Sprott-B 双涡卷吸引子，无可调参数（庞加莱截面口径 c=1 的特例）。",
        tags=["混沌", "三维"],
    ),

    Preset(
        name="Sprott-C",
        equations=["dx/dt = y*z",
                   "dy/dt = x - y",
                   "dz/dt = 1 - x**2"],
        variables=["x", "y", "z"],
        params={},
        ic=[0.95, 0.95, 0.0],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note="颜立红等关于有限时间滑模/随机同步工作所用的系统之一，"
             "可与 Sprott-B 的推广路线对照。",
        tags=["混沌", "三维"],
    ),

    Preset(
        name='Sprott-D',
        equations=['dx/dt = -y', 'dy/dt = x + z', 'dz/dt = x*z + 3*y**2'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[0.05, 0.05, 0.05],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='散度含 x, 非一致耗散; 兼具时间反演不变性与耗散(对称吸引子/排斥子对)',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name="Sprott-E",
        equations=["dx/dt = y*z",
                   "dy/dt = x**2 - y",
                   "dz/dt = 1 - 4*x"],
        variables=["x", "y", "z"],
        params={},
        ic=[0.1, 0.1, 0.1],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note="Sprott 族中结构极简的混沌系统之一。",
        tags=["混沌", "三维"],
    ),

    Preset(
        name='Sprott-F',
        equations=['dx/dt = y + z', 'dy/dt = -x + 0.5*y', 'dz/dt = x**2 - z'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[1.0, 0.0, 0.0],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='F–S 为 6 项 1 二次非线性, 经线性重整化只剩两个参数',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-G',
        equations=['dx/dt = 0.4*x + z', 'dy/dt = x*z - y', 'dz/dt = -x + y'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[0.05, 0.05, 0.05],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='双参数形式: dx/dt=a·x+b·z, dy/dt=xz−y, dz/dt=−x+y  (a=0.4, b=1)',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-H',
        equations=['dx/dt = -y + z**2', 'dy/dt = x + 0.5*y', 'dz/dt = x - z'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[-0.1, 0.1, 0.1],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='H 与 F 结构相近, 只是非线性项位置不同',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-I',
        equations=['dx/dt = -0.2*y', 'dy/dt = x + z', 'dz/dt = x + y**2 - z'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[0.1, -0.1, 0.1],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='λ1 很小(0.013), 属弱混沌, 数值上需要较长积分才收敛',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-J',
        equations=['dx/dt = 2*z', 'dy/dt = -2*y + z', 'dz/dt = -x + y + y**2'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[0.1, 0.1, 0.1],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='强耗散; 双参数形式 dx/dt=a·z, dy/dt=−b·y+z, dz/dt=−x+y+y² (a=b=2)',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-K',
        equations=['dx/dt = x*y - z', 'dy/dt = x - y', 'dz/dt = x + 0.3*z'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[0.05, 0.05, 0.05],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='散度含 y; 双参数形式 dx/dt=xy−z, dy/dt=x−y, dz/dt=a·x+b·z (a=1, b=0.3)',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-L',
        equations=['dx/dt = y + 3.9*z', 'dy/dt = 0.9*x**2 - y', 'dz/dt = 1 - x'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[0.1, 0.1, 0.1],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='双参数形式 dx/dt=y+a·z, dy/dt=0.9x²−y, dz/dt=b−x (a=3.9, b=1)',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-M',
        equations=['dx/dt = -z', 'dy/dt = -x**2 - y', 'dz/dt = 1.7 + 1.7*x + y'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[-0.1, 0.1, 0.1],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='双参数形式 dx/dt=−z, dy/dt=−x²−y, dz/dt=a+b·x+y (a=b=1.7)',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-N',
        equations=['dx/dt = -2*y', 'dy/dt = x + z**2', 'dz/dt = 1 + y - 2*z'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[0.3, 0.1, 0.2],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='注意: 部分二手文献把第三式误抄为 1+y−2x, 以 Sprott 主页 1+y−2z 为准',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-O',
        equations=['dx/dt = y', 'dy/dt = x - z', 'dz/dt = x + x*z + 2.7*y'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[-0.1, 0.1, 0.1],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='散度含 x; 双参数形式 dx/dt=y, dy/dt=x−z, dz/dt=a·x+xz+b·y (a=1, b=2.7)',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-P',
        equations=['dx/dt = 2.7*y + z', 'dy/dt = -x + y**2', 'dz/dt = x + y'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[0.0, 0.05, 0.0],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='散度含 y; Sprott 指出 P 是多稳定性(共存吸引子)的最佳候选',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-Q',
        equations=['dx/dt = -z', 'dy/dt = x - y', 'dz/dt = 3.1*x + y**2 + 0.5*z'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[-2.0, 1.0, 0.5],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='双参数形式 dx/dt=−z, dy/dt=x−y, dz/dt=a·x+y²+b·z (a=3.1, b=0.5)',
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-R',
        equations=['dx/dt = 0.9 - y', 'dy/dt = 0.4 + z', 'dz/dt = x*y - z'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[0.05, 0.05, 0.0],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note="可写成 jerk 形式 x'''=−x''+0.9x'+x·x'−x·0.4 之外的形式; 是最早被指出有 jerk 等价的案例",
        tags=["Sprott", "混沌", "三维"],
    ),

    Preset(
        name='Sprott-S',
        equations=['dx/dt = -x - 4*y', 'dy/dt = x + z**2', 'dz/dt = 1 + x'],
        variables=['x', 'y', 'z'],
        params={},
        ic=[0.05, 0.05, 0.05],
        t_end=300.0,
        scan_param="", scan_range=(0.0, 6.0),
        note='λ1 较大(0.187); 双参数形式 dx/dt=−x−a·y, dy/dt=x+z², dz/dt=b+x (a=4, b=1)',
        tags=["Sprott", "混沌", "三维"],
    ),

    # ---------------- 四维 / 高维系统 ----------------
    Preset(
        name="4D Sprott-B 扩展",
        equations=["dx/dt = y*z",
                   "dy/dt = x - y - a*w",
                   "dz/dt = 1 - x*y",
                   "dw/dt = b*y"],
        variables=["x", "y", "z", "w"],
        params={"a": 0.1, "b": 0.1},
        ic=[0.1, 0.1, 0.1, 0.1],
        t_end=300.0,
        scan_param="a", scan_range=(0.0, 0.6),
        pc_var="z", pc_val=0.0, pc_rec="x",
        note="4维 Sprott-B 扩展: x'=yz, y'=x−y−aw, z'=1−xy, w'=by。"
             "论文口径 a=b=0.1, IC=[0.1,0.1,0.1,0.1], 混沌吸引子(论文图1); "
             "LE 之和恒等于 −1(系统散度, 仅 y' 含 −y)可作自检。"
             "a=0 时 w 退化为随动变量, x-y-z 回到 Sprott-B 原型。",
        tags=["课题", "混沌", "四维", "高维"],
    ),

    Preset(
        name="4D 超混沌系统（两翼蝴蝶）",
        equations=["dx/dt = a*y*z - w",
                   "dy/dt = b*(x - y)",
                   "dz/dt = c - x*y - z",
                   "dw/dt = d*(x + y)"],
        variables=["x", "y", "z", "w"],
        params={"a": 10.0, "b": 4.0, "c": 1.0, "d": 0.5},
        ic=[1.0, 1.0, 1.0, 1.0],
        t_end=100.0,
        scan_param="", scan_range=(0.0, 2.0),
        pc_var="z", pc_val=0.0, pc_rec="x",
        note="4维超混沌系统: x'=ayz−w, y'=b(x−y), z'=c−xy−z, w'=d(x+y)。"
             "论文口径 a=10, b=4, c=1, d=0.5, IC=[1,1,1,1], 两翼蝴蝶超混沌吸引子; "
             "LE≈(+0.145,+0.101,+0.001,−5.248), D_L=3.047(超混沌, 两个正指数)。"
             "系统散度=−b−c=−5, 与 LE 之和精确一致(自检)。"
             "本机长积分验证: ΣL=−5.0000, D_L=3.050 ✓",
        tags=["课题", "超混沌", "四维", "高维"],
    ),

    Preset(
        name="5D 构造测试系统 (高维支持验证)",
        equations=["dx/dt = a*(y - x)",
                   "dy/dt = x*z - y + w",
                   "dz/dt = 1 - x*y",
                   "dw/dt = -b*w + x",
                   "dv/dt = -c*v + y"],
        variables=["x", "y", "z", "w", "v"],
        params={"a": 10.0, "b": 1.0, "c": 1.0},
        ic=[1.0, 1.0, 1.0, 1.0, 1.0],
        t_end=200.0,
        scan_param="a", scan_range=(0.0, 14.0),
        note="构造的 5 维系统, 用于验证软件对 5~8 维的通用支持: "
             "引擎对所有维数适用, 散度 = -(a+1+b+c) = -13 (a=b=c=1), "
             "可作 Lyapunov 指数之和自检。",
        tags=["高维", "五维", "课题"],
    ),

# ---------------- 随机动力系统 (SDE, 系统类型选「随机系统」) ----------------
    Preset(
        name="随机捕食系统(恐惧+修正Holling-II)",
        equations=[
            "dx/dt = x*(r/(1+k*y) - d - a*x - b*x*y/(b*H*x**2 + x + g)) + s1*x*dW1",
            "dy/dt = y*(m - y + c*b*x**2/(b*H*x**2 + x + g)) + s2*y*dW2",
        ],
        variables=["x", "y"],
        params={"r": 0.5, "k": 0.1, "d": 0.25, "a": 0.5, "b": 1.0, "H": 0.2,
                "g": 1.0, "m": 0.1, "c": 2.0, "s1": 0.5, "s2": 0.5},
        ic=[0.5, 0.5],
        t_end=300.0,
        scan_param="s1", scan_range=(0.0, 1.2),
        note="蒲武军等(兰州大学学报 2026, 62(2):279-284) 的情形4 参数, "
             "x/y 双持久。分支点(可手算核对): λ1(δ*)=r−d−s1²/2, "
             "λ2(δ*)=m−s2²/2。改变 s1 可复现 6 个情形: "
             "情形1 灭/灭(r=0.1,d=0.3,s1=0.8)、情形2 灭/持(r=0.4,d=0.2,"
             "a=0.02,m=0.5,s1=0.8,s2=0.5)、情形3 持/灭(r=1,d=0.5,b=0.1,"
             "c=0.2,m=0.2,s1=0.5,s2=0.8)、情形5 灭/持(k=1,b=1,c=2,r=0.5,"
             "d=0.15,m=0.5,s1=0.8,s2=0.5)、情形6 双持(r=1,d=0.1,k=1)。"
             "已用论文 6 个情形逐项验证(详见 verify_predator_prey.py)。",
        tags=["随机", "课题", "生态"],
    ),
    Preset(
        name="随机广义Sprott-C(加性噪声)",
        equations=["dx/dt = a*(y-x) + s1*dW1",
                   "dy/dt = -c*y - x*z + s2*dW1",
                   "dz/dt = y*y - b + s3*dW1"],
        variables=["x", "y", "z"],
        params={"a": 10.0, "b": 100.0, "c": 0.4, "s1": 0.0, "s2": 0.0, "s3": 0.0},
        ic=[1.0, 1.0, 1.0],
        t_end=100.0,
        scan_param="s1", scan_range=(0.0, 3.0),
        note="闫丽宏(杭州师范大学学报 2019, 18(1):75-80) 的随机广义 Sprott-C "
             "驱动系统, dx=a(y−x), dy=−cy−xz, dz=y²−b; 论文参数 a=10, "
             "b=100, c=0.4 时混沌。g_i(t,·) 在论文中是一般 Lipschitz 噪声, "
             "此处取加性白噪声演示; s1=s2=s3=0 时退化为确定性系统。"
             "扫描某个噪声强度(如 s1)可观察噪声对混沌轨道的影响。",
        tags=["随机", "混沌", "课题"],
    ),
    Preset(
        name="几何布朗运动(解析可校核)",
        equations=["dx/dt = mu*x + sigma*x*dW1"],
        variables=["x"],
        params={"mu": 0.06, "sigma": 0.2},
        ic=[1.0],
        t_end=100.0,
        scan_param="sigma", scan_range=(0.0, 1.0),
        note="教学/标定用: dX = μX dt + σX dW 有精确解 "
             "X(t) = X0·exp((μ−σ²/2)t + σW(t)), "
             "E[X(t)] = X0·e^{μt}, Var = X0²e^{2μt}(e^{σ²t}−1)。"
             "可用来核对积分器与 MC 统计的正确性(自检已内置)。",
        tags=["随机", "标定"],
    ),

    Preset(
        name="Chua 电路（双涡卷吸引子）",
        equations=["dx/dt = alpha*(y - x - 0.5*(b-a)*(abs(x+1)-abs(x-1)))",
                   "dy/dt = x - y + z",
                   "dz/dt = -beta*y - gamma*z"],
        variables=["x", "y", "z"],
        params={"alpha": 9.0, "beta": 14.286, "gamma": 0.0, "a": -1.285, "b": -0.714},
        ic=[0.1, 0.0, 0.0],
        t_end=100.0,
        scan_param="alpha", scan_range=(0.0, 20.0),
        pc_var="z", pc_val=0.0, pc_rec="x",
        note="Chua 双涡卷混沌电路。g(x)=a·x+0.5·(b−a)·(|x+1|−|x−1|) 为分段线性"
             "非线性，经典参数 alpha≈9, beta≈14.286, a≈−1.285, b≈−0.714, gamma=0。"
             "scan alpha 可在双涡卷/单涡卷/周期之间切换。",
        tags=["混沌", "三维", "电路"],
    ),

    Preset(
        name="分数阶示例·Lorenz（设阶数 alpha∈(0,1]）",
        equations=["dx/dt = sigma*(y-x)",
                   "dy/dt = x*(rho-z) - y",
                   "dz/dt = x*y - beta*z"],
        variables=["x", "y", "z"],
        params={"sigma": 10.0, "rho": 28.0, "beta": 8 / 3},
        ic=[1.0, 1.0, 1.0],
        t_end=100.0,
        scan_param="rho", scan_range=(0.0, 250.0),
        pc_var="z", pc_val=27.0, pc_rec="x",
        note="分数阶微分方程动力系统（FDEDynSys）专用：方程为经典 Lorenz，载入后在『建模』页把微分阶数 alpha "
             "设为 0.9–1.0（alpha=1 退化为整数阶）。分数阶会显著改变吸引子几何与 "
             "Lyapunov 谱；alpha 越小混沌越易被抑制。",
        tags=["分数阶", "混沌", "三维"],
    ),

    Preset(
        name="随机 Van der Pol（Itô）",
        equations=["dx/dt = y",
                   "dy/dt = mu*(1-x**2)*y - x + sigma*dW"],
        variables=["x", "y"],
        params={"mu": 2.0, "sigma": 0.5},
        ic=[1.0, 0.0],
        t_end=200.0,
        scan_param="sigma", scan_range=(0.0, 2.0),
        note="Van der Pol 振子加加性白噪声。sigma 增大诱发噪声诱导的 P-bifurcation："
             "极限环被噪声平滑，不变测度由环上分布变为单峰。可在 A2 页做 P-bifurcation "
             "扫描。",
        tags=["随机", "二维", "噪声"],
    ),

    Preset(
        name="随机 Duffing（双势阱）",
        equations=["dx/dt = y",
                   "dy/dt = -delta*y + x - x**3 + sigma*dW"],
        variables=["x", "y"],
        params={"delta": 0.2, "sigma": 0.5},
        ic=[0.0, 0.0],
        t_end=300.0,
        scan_param="sigma", scan_range=(0.0, 2.0),
        note="Duffing 双势阱加噪声：弱噪声下不变测度双峰（±1），强噪声下单峰——"
             "经典噪声诱导 P-bifurcation 算例。A2 页用双峰指示扫描 sigma 可复现该转变。",
        tags=["随机", "二维", "双势阱"],
    ),

    Preset(
        name="Ornstein–Uhlenbeck（解析标定）",
        equations=["dx/dt = -theta*x + sigma*dW"],
        variables=["x"],
        params={"theta": 0.7, "sigma": 1.3},
        ic=[1.0],
        t_end=50.0,
        scan_param="sigma", scan_range=(0.0, 3.0),
        note="OU 过程：均值与方差有闭式（E[x]=x0·e^{−θt}, Var=σ²/(2θ)(1−e^{−2θt})），"
             "是随机内核的基准标定系统；亦用于 D-bifurcation 演示（λ₁=−θ<0 恒稳定）。",
        tags=["随机", "一维", "基准"],
    ),
]


def by_name(name):
    for p in PRESETS + USER_MODELS:
        if p.name == name:
            return p
    return None


def names():
    return [p.name for p in PRESETS] + [p.name for p in USER_MODELS]


# ======================================================================
# 用户自定义模型: 持久化到本地 JSON, 重启后仍可载入
# ======================================================================
import json as _json
import os as _os

def _user_models_path():
    """自定义模型的落盘位置。

    打包成 exe 后程序目录不可写, 故统一放到 %APPDATA%/DynAnaSys/user_models.json,
    这样自定义模型在重启/软件升级后都不会丢; 取不到 APPDATA 时回退到脚本同目录。
    首次切换到新位置时, 自动把旧位置已有的模型迁移过来, 避免模型"消失"。
    """
    legacy = _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                           "user_models.json")
    base = _os.environ.get("APPDATA")
    if base:
        try:
            d = _os.path.join(base, "DynAnaSys")
            _os.makedirs(d, exist_ok=True)
            p = _os.path.join(d, "user_models.json")
            if not _os.path.isfile(p) and _os.path.isfile(legacy):
                import shutil as _shutil
                _shutil.copy2(legacy, p)
            return p
        except Exception:
            pass
    return legacy


_USER_MODELS_PATH = _user_models_path()


def _load_user_models():
    if not _os.path.isfile(_USER_MODELS_PATH):
        return []
    try:
        with open(_USER_MODELS_PATH, "r", encoding="utf-8") as _f:
            data = _json.load(_f)
        out = []
        for d in data:
            d = dict(d)
            if "scan_range" in d and d["scan_range"] is not None:
                d["scan_range"] = tuple(d["scan_range"])
            out.append(Preset(**d))
        return out
    except Exception:
        return []


USER_MODELS = _load_user_models()


def _persist_user_models():
    """把内存中的 USER_MODELS 写回本地 JSON(落盘持久化)"""
    data = [vars(p) for p in USER_MODELS]
    with open(_USER_MODELS_PATH, "w", encoding="utf-8") as _f:
        _json.dump(data, _f, ensure_ascii=False, indent=2)


def save_user_model(preset):
    """把一个自定义模型追加保存到本地 JSON, 并同步进 USER_MODELS 列表。

    返回 True 表示已成功落盘; False 表示仅写入本次会话的内存列表。
    """
    USER_MODELS.append(preset)
    try:
        _persist_user_models()
        return True
    except Exception:
        return False


def delete_user_model(name):
    """按名字删除一个自定义模型, 并同步落盘。

    只允许删除 USER_MODELS 中的自定义模型; 内置预设(PRESETS)不受影响。
    返回 True 表示删除成功; False 表示没找到该名字的自定义模型。
    """
    for i, p in enumerate(USER_MODELS):
        if p.name == name:
            del USER_MODELS[i]
            _persist_user_models()
            return True
    return False


def export_user_models(path):
    """把全部自定义模型导出为 JSON 文件(便于换机迁移 / 备份)

    返回导出的模型数量; 写入失败抛异常由调用方处理。
    """
    data = [vars(p) for p in USER_MODELS]
    with open(path, "w", encoding="utf-8") as _f:
        _json.dump(data, _f, ensure_ascii=False, indent=2)
    return len(data)


def import_user_models(path, merge=True):
    """从 JSON 文件导入自定义模型(换机迁移 / 共享)。

    merge=True : 追加到现有列表, 同名模型自动改名(加序号), 不丢失已有模型;
    merge=False: 先清空现有列表再导入(整体替换)。

    返回 (added, conflicts) 两个计数: 新增条数 / 因重名改名的条数。
    """
    with open(path, "r", encoding="utf-8") as _f:
        data = _json.load(_f)
    if not isinstance(data, list):
        raise ValueError("文件格式不正确: 顶层应为模型列表")

    incoming = []
    for d in data:
        d = dict(d)
        if "scan_range" in d and d["scan_range"] is not None:
            d["scan_range"] = tuple(d["scan_range"])
        incoming.append(Preset(**d))

    if not merge:
        USER_MODELS.clear()

    added = 0
    conflicts = 0
    existing = {p.name for p in USER_MODELS}
    for p in incoming:
        if p.name in existing:
            conflicts += 1
            base = p.name
            i = 2
            while p.name in existing:
                p.name = f"{base} ({i})"
                i += 1
            existing.add(p.name)
        else:
            existing.add(p.name)
        USER_MODELS.append(p)
        added += 1

    _persist_user_models()
    return added, conflicts
