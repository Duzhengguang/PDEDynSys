# -*- coding: utf-8 -*-
"""DynAnaSys —— 通用动力系统分析工具包 (Dynamic Analysis System)

六层结构:
    parser     方程字符串 -> 向量化数值右端函数 + 解析 Jacobian
               (左端可写 D^0.9 x 等分数阶记号, 阶数存于 system.orders)
    engine     整数阶内核: 积分 / 庞加莱截面 / 分岔扫描 / Lyapunov 谱 / 平衡点
               (α=1 走整数阶 RK4; α<1 自动转交 fengine 的 PECE)
    fractional 分数阶内核: Caputo PECE 权重 / Mittag-Leffler / Matignon 判据
    fengine    分数阶引擎: PECE 积分 / α 分岔 / 分数阶稳定性 / α=1 的 LE 与截面
    sde        随机内核(3.0 新增): 随机微分方程解析 / Euler-Maruyama 与
               Milstein 积分 / MC 系综 / 随机庞加莱/分岔 / 对数 Lyapunov 指数
    bifscan    分岔分析引擎①(3.5.0 新增): 庞加莱截面交点聚类 -> 周期区间表
    bifpoint   分岔分析引擎②(3.5.0 新增): Newton 打靶 + Floquet 乘子 -> 精确分岔点
    floquet    单值性矩阵 / Floquet 乘子 / 周期轨打靶(引擎② 的数值底座)
    plotting   统一图幅(500x400)与配色规范
    models     预设系统库
    runner     任务编排(GUI 与命令行共用; 随机系统走 run_all_stochastic)
    complexity v3.6.0 复杂性分析: 信息论复杂度族(Shannon/PE/SampEn/ApEn/
               C_JS/LZ) + 拓扑熵专线(庞加莱 -> 符号动力学 -> 转移矩阵 -> ln ρ)
"""
from .parser import ODESystem, EquationParseError
from .sde import StochasticSystem
from . import engine, plotting, models, fractional, fengine, sde
from . import bifscan, bifpoint, floquet
from . import complexity

__version__ = "4.18.1"

__all__ = ["ODESystem", "EquationParseError", "StochasticSystem",
           "engine", "plotting", "models",
           "fractional", "fengine", "sde",
           "bifscan", "bifpoint", "floquet", "complexity", "__version__"]
