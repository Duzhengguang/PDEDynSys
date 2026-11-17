# -*- coding: utf-8 -*-
"""阶数输入守护: 单值 / 逗号列表(逐方程非同阶) / 错误提示 / 端到端

背景
----
v2.41.2 之前「阶数 α」输入框只接受单个数值, 填 "0.9,0.92,0.93" 会抛
「阶数 α 的取值 ... 不是合法数值」。本脚本锁住 parse_orders_text 的行为,
并验证它接进 ODESystem 后确实得到非同阶系统。

用法: python verify_orders_text.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from dynanasys.parser import (ODESystem, EquationParseError,
                              parse_orders_text)
from dynanasys import engine, fengine

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  ({detail})" if detail else ""))


def kw_orders(kw):
    """把 {} / {"alpha"} / {"orders"} 归一成列表, 便于比较"""
    if "orders" in kw:
        return list(kw["orders"])
    if "alpha" in kw:
        return [kw["alpha"]]
    return []


print("=== S1 空输入不覆盖左端 ===")
for txt in ("", "   ", "\t"):
    kw = parse_orders_text(txt, 3)
    check(f"{txt!r} -> {{}}", kw == {}, repr(kw))

print("\n=== S2 全 1 等同于不覆盖 ===")
for txt in ("1", "1,1,1", "1.0, 1, 1.0"):
    kw = parse_orders_text(txt, 3)
    check(f"{txt!r} -> {{}}", kw == {}, repr(kw))

print("\n=== S3 单值 == 统一阶数 ===")
for txt, want in (("0.9", 0.9), ("0.95", 0.95), ("9/10", 0.9), ("1e-1", 0.1)):
    kw = parse_orders_text(txt, 3)
    ok = kw == {"alpha": want}
    check(f"{txt!r} -> alpha={want:g}", ok, repr(kw))

print("\n=== S4 多值 == 逐方程阶数(非同阶) ===")
for txt, want in (
    ("0.9,0.92,0.93", [0.9, 0.92, 0.93]),
    ("0.9，0.92，0.93", [0.9, 0.92, 0.93]),
    ("0.9;0.92;0.93", [0.9, 0.92, 0.93]),
    ("0.9 0.92 0.93", [0.9, 0.92, 0.93]),
    ("0.9、0.92、0.93", [0.9, 0.92, 0.93]),
    ("9/10,23/25,93/100", [0.9, 0.92, 0.93]),
    (" 0.9 , 0.92 , 0.93 ", [0.9, 0.92, 0.93]),
):
    kw = parse_orders_text(txt, 3)
    got = kw_orders(kw)
    ok = len(got) == 3 and np.allclose(got, want)
    check(f"{txt!r} -> {want}", ok, repr(kw))

print("\n=== S5 个数不符要报错(不能静默广播) ===")
for txt, n in (("0.9,0.92", 3), ("0.9,0.92,0.93,0.8", 3), ("0.9,,0.92", 3)):
    try:
        kw = parse_orders_text(txt, n)
        check(f"{txt!r} 应报错", False, f"未报错: {kw}")
    except EquationParseError as exc:
        ok = "不一致" in str(exc) and str(n) in str(exc)
        check(f"{txt!r} 报个数不一致", ok, str(exc))

print("\n=== S6 非法数值要指明第几项 ===")
try:
    parse_orders_text("0.9,abc,0.93", 3)
    check("'0.9,abc,0.93' 应报错", False)
except EquationParseError as exc:
    msg = str(exc)
    check("指明第 2 项", "第 2 项" in msg and "abc" in msg, msg)

print("\n=== S7 阶数越界沿用 check_alpha 的提示 ===")
for txt in ("0", "-0.5", "3.5"):
    try:
        parse_orders_text(txt, 3)
        check(f"{txt!r} 应报错", False)
    except EquationParseError as exc:
        check(f"{txt!r} 报错", True, str(exc)[:40])

print("\n=== S8 端到端: 逗号列表 -> 非同阶系统 ===")
NEQ = ["D^1 x = -0.4*x + y + 10*y*z",
       "D^1 y = -x - 0.4*y + 5*x*z",
       "D^1 z = 0.175*z - 5*x*y"]
s = ODESystem(NEQ, ["x", "y", "z"], {}, **parse_orders_text("0.9,0.92,0.93", 3))
check("orders", np.allclose(s.orders, [0.9, 0.92, 0.93]), str(s.orders))
check("commensurate=False", s.commensurate is False)
check("is_fractional=True", s.is_fractional is True)
check("alpha 取最小阶", abs(s.alpha - 0.9) < 1e-12, f"{s.alpha:g}")

print("\n=== S9 端到端: 优先级语义不变 ===")
MIX = ["D^0.9 x = y", "D^0.5 y = -x"]
s2 = ODESystem(MIX, ["x", "y"], {}, **parse_orders_text("0.8", 2))
check("单值覆盖左端", np.allclose(s2.orders, [0.8, 0.8]), str(s2.orders))
s3 = ODESystem(MIX, ["x", "y"], {}, **parse_orders_text("", 2))
check("空时用左端", np.allclose(s3.orders, [0.9, 0.5]), str(s3.orders))
s4 = ODESystem(MIX, ["x", "y"], {}, **parse_orders_text("1,1", 2))
check("全 1 不覆盖左端", np.allclose(s4.orders, [0.9, 0.5]), str(s4.orders))

print("\n=== S10 非同阶系统能积分 ===")
t, traj = engine.simulate(s, [0.349, 0.0, -0.16], 1.0, n_points=101, dt=0.01)
check("轨迹有限值", bool(np.isfinite(np.asarray(traj)).all()),
      f"shape={np.asarray(traj).shape}")
check("维度正确", np.asarray(traj).shape[0] == 3 or np.asarray(traj).shape[1] == 3,
      f"shape={np.asarray(traj).shape}")

print("\n=== S11 非同阶平衡点走 IMFOS 分支 ===")
eqs = fengine.fractional_equilibria(s, s.alpha)
check("求出平衡点", bool(eqs), f"{len(eqs)} 个")
if eqs:
    e0 = eqs[0]
    check("带 imfos 字段", ("imfos" in e0) and (e0.get("imfos") is not None),
          str(e0.get("ftype")))
    check("带 M / ms", ("M" in e0) and ("ms" in e0),
          f"M={e0.get('M')}, ms={e0.get('ms')}")

print("\n=== S12 同阶系统不受影响(回归) ===")
s5 = ODESystem(["D^0.9 x = y", "D^0.9 y = -x + 0.05*y"], ["x", "y"], {},
               **parse_orders_text("0.9,0.9", 2))
check("orders", np.allclose(s5.orders, [0.9, 0.9]), str(s5.orders))
check("commensurate=True", s5.commensurate is True)
eqs5 = fengine.fractional_equilibria(s5, s5.alpha)
check("同阶仍用 Matignon(无 imfos)", all("imfos" not in e or e.get("imfos") is None
                                          for e in eqs5),
      f"{len(eqs5)} 个平衡点")

print(f"\n合计: {PASS} PASS / {FAIL} FAIL")
sys.exit(0 if FAIL == 0 else 1)
