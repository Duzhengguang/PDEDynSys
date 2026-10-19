# -*- coding: utf-8 -*-
"""分岔分析的阶数守卫验证 (dynsys11 / dynsys12 通用)

验证两件事:
  1. α<1 (分数阶) 时 bifscan.scan_periods 与 bifpoint.branch_at 都抛错,
     且错误信息清楚说明原因 —— 而不是静默给出错误的 Floquet 乘子;
  2. α=1 (整数阶) 时行为完全不变, 仍能算出正确的分岔点。
"""
import os
import sys

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)

from dynanasys import ODESystem, bifscan, bifpoint, __version__  # noqa: E402

ROWS = []


def ck(name, ok, note=""):
    ROWS.append((name, "PASS" if ok else "FAIL", str(note)[:60]))
    print(f"{name:<38s} {'PASS' if ok else 'FAIL'}  {note}"[:110])


EQ = ["a*y*z", "b*(x-y)+c*x*z", "d*(1-x*y)+p*z"]
PAR = {"a": 2.8, "b": 1.75, "c": 3.0, "d": 1.4, "p": 0.7}
IC = [0.95, 0.95, 0.0]

print(f"dynanasys {__version__}  —— 分岔分析阶数守卫验证")
print("=" * 70)

# ---------------------------------------------------------------- 1. 分数阶
sf = ODESystem(EQ, ["x", "y", "z"], PAR, alpha=0.95)
ck("分数阶系统 is_fractional=True", bool(sf.is_fractional),
   f"alpha={getattr(sf, 'alpha', 1.0):g}")
ck("order_note() 有说明文字", "α" in bifscan.order_note(sf),
   bifscan.order_note(sf))

try:
    bifscan.scan_periods(sf, "a", 0.8, 2.4, 4, ic=IC)
    ck("引擎① 分数阶被拒绝", False, "没有抛错 —— 守卫失效!")
except RuntimeError as e:
    msg = str(e)
    ck("引擎① 分数阶被拒绝", True, msg.splitlines()[0])
    ck("错误信息点明单值性矩阵", "单值性矩阵" in msg, "含关键术语")
    ck("错误信息给出当前阶数", "0.95" in msg, "列出 α=0.95")
    ck("错误信息给出解决办法", "阶数设为 1" in msg and "alpha_bifurcation" in msg,
       "含两条出路")

try:
    bifpoint.branch_at(sf, "a", 2.0, ic=IC)
    ck("引擎② 分数阶被拒绝", False, "没有抛错 —— 守卫失效!")
except RuntimeError as e:
    ck("引擎② 分数阶被拒绝", True, str(e).splitlines()[0])

# ---------------------------------------------------------------- 2. 整数阶
si = ODESystem(EQ, ["x", "y", "z"], PAR, alpha=1.0)
ck("整数阶系统 is_fractional=False", not si.is_fractional, "alpha=1")
ck("order_note() 整数阶为空串", bifscan.order_note(si) == "", "(空)")

try:
    bifscan.check_integer_order(si)
    ck("check_integer_order 整数阶放行", True, "无异常")
except RuntimeError as e:
    ck("check_integer_order 整数阶放行", False, str(e)[:60])

# 与 GUI 冒烟脚本同款设置: 瞬态 100 / 采样 300 / dt 0.01 / 精修 1 轮
BASE = (100.0, 300.0, 0.01)
scan = bifscan.scan_periods(si, "a", 0.8, 2.4, 12, ic=IC,
                            base=BASE, refine_passes=1)
ck("整数阶扫描仍正常", len(scan["segments"]) >= 3,
   f"{len(scan['segments'])} 个区间 / {len(scan['bif_points'])} 个分岔点")

items = bifpoint.analyze_transitions(scan, si, IC, t_trans=BASE[0],
                                     t_win=BASE[1], dt=BASE[2],
                                     only_sharp=False)
located = [i for i in items if i.get("found")]
ck("整数阶精确定位仍正常", len(located) >= 2,
   f"成功定位 {len(located)}/{len(items)} 个")

# 回归: Hopf 点应与既有结果一致 (0.910714)
hopf = [i for i in located if i.get("btype") == "hopf"]
if hopf:
    v = hopf[0].get("at")
    ck("Hopf 点回归值 ≈ 0.910714", abs(v - 0.910714) < 1e-4, f"{v:.6f}")
else:
    ck("Hopf 点回归值 ≈ 0.910714", False, "未定位到 Hopf")

# 回归: 首个倍周期点应为 2.035171
flip = [i for i in located if i.get("btype") == "period-doubling"]
if flip:
    v = flip[0].get("at")
    ck("首个倍周期点回归 ≈ 2.035171", abs(v - 2.035171) < 1e-4, f"{v:.6f}")
else:
    ck("首个倍周期点回归 ≈ 2.035171", False, "未定位到倍周期")

print("=" * 70)
npass = sum(1 for r in ROWS if r[1] == "PASS")
print(f"合计 {len(ROWS)} 项, 通过 {npass}, 失败 {len(ROWS) - npass}")
sys.exit(0 if npass == len(ROWS) else 1)
