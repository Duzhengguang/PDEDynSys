# -*- coding: utf-8 -*-
"""engine.imfos_scan 入口回归守护（扫阶 / 扫参数 / 越界守卫）

历史 bug: is_order_scan=True 时 orders_k 一直是 base_orders 的副本，
扫描值 val 从未写回，导致 IMFOS 全程恒定、zero_cross 永远为空。
本守护直接从 engine.imfos_scan 入口验证，不复用 verify_imfos.py 的内部函数。

运行: python verify_imfos_scan.py  (系统 Python 3.14.4)
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dynanasys.parser import ODESystem
from dynanasys import engine

PASS = []
FAIL = []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


print("\n=== S1: 扫阶必须真正改变 IMFOS ===")
nl = ODESystem(
    equations=["dx/dt = -0.4*x + y + 10*y*z",
               "dy/dt = -x - 0.4*y + 5*x*z",
               "dz/dt = 0.175*z - 5*x*y"],
    variables=["x", "y", "z"], params={})
base_orders = [1.0, 0.88, 1.0]
spec = engine.imfos_scan(nl, 1, 0.86, 0.90, 9, orders=base_orders)
vals = spec["imfos"][:, 0]
check("S1 is_order_scan 标记", spec["is_order_scan"] is True)
check("S1 扫描网格 9 点", len(spec["pvals"]) == 9
      and abs(spec["pvals"][0] - 0.86) < 1e-12
      and abs(spec["pvals"][-1] - 0.90) < 1e-12,
      f"pvals={spec['pvals']}")
span = float(np.nanmax(vals) - np.nanmin(vals))
check("S1 IMFOS 随阶数变化(修复前恒为 0)", span > 1e-5,
      f"span={span:.3e} vals={vals}")
crosses = [c for c in spec["zero_cross"] if np.isfinite(c["p"])]
check("S1 定位到 IMFOS 过零点", len(crosses) > 0,
      f"cross={crosses[:1]}")
if crosses:
    p0 = crosses[0]["p"]
    check("S1 临界阶数落在 (0.86,0.90) 且接近 0.8882",
          0.86 < p0 < 0.90 and abs(p0 - 0.8882) < 0.01,
          f"α2*≈{p0:.6f}")
check("S1 原始阶数组未被改写", spec["orders"] == base_orders,
      f"orders={spec['orders']}")

print("\n=== S2: 阶数下标越界守卫 ===")
try:
    engine.imfos_scan(nl, 9, 0.86, 0.90, 3, orders=base_orders)
    check("S2 越界下标 ValueError", False, "未抛异常")
except ValueError as exc:
    check("S2 越界下标 ValueError", True, str(exc))

print("\n=== S3: 扫系统参数仍正常且恢复原值 ===")
osc = ODESystem(
    equations=["dx/dt = y", "dy/dt = z", "dz/dt = -a*(x + y + z) + 1"],
    variables=["x", "y", "z"], params={"a": 0.2})
spec2 = engine.imfos_scan(osc, "a", 0.1, 0.5, 9, orders=[0.5, 1.0, 1.0])
check("S3 is_order_scan=False", spec2["is_order_scan"] is False)
check("S3 扫参数产生有限 IMFOS", bool(np.isfinite(spec2["imfos"]).any()),
      f"imfos={spec2['imfos'][:, 0]}")
check("S3 临时参数 a 已恢复", abs(osc.params["a"] - 0.2) < 1e-12,
      f"a={osc.params['a']}")

print("\n" + "=" * 70)
print(f"合计: {len(PASS)} PASS / {len(FAIL)} FAIL")
if FAIL:
    print("失败项:")
    for x in FAIL:
        print("  -", x)
print("IMFOS_SCAN_" + ("PASS" if not FAIL else "FAIL"))
sys.exit(0 if not FAIL else 1)
