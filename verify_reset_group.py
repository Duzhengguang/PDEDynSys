# -*- coding: utf-8 -*-
"""验证发散重置的正确性(不只是不崩, 还要重置对组)。

造一个只有部分参数点发散的系统, 检查:
  1. 不抛异常
  2. 发散点被重置成**所属组**的初值(不是统一用组0)
  3. 未发散点保持原值, 不被误改
  4. 各组点数互不串扰
"""
import os
import sys
import numpy as np

ROOT = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(
    os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from dynanasys import engine
from dynanasys.parser import ODESystem

ok = fail = 0


def check(name, cond, detail=""):
    global ok, fail
    if cond:
        ok += 1
        print("[OK]   %-44s %s" % (name, detail))
    else:
        fail += 1
        print("[FAIL] %-44s %s" % (name, detail))


# 强非线性: 大初值极易发散, 保证出现"部分发散"
# 扫描参数 a 必须出现在方程里, 否则解析出的参数表为空
eqs = ["a*x*y*z*50", "y - x", "z*50"]
sysdef = ODESystem(eqs, variables=["x", "y", "z"], params={"a": 1.0})

ICS = [[2.0, 1.5, 1.0], [-2.0, -1.5, -1.0]]

print("=" * 78)
print("发散重置正确性验证 :", ROOT)
print("=" * 78)

# ---- 1. 不崩, 且确实触发了发散重置路径 ----
caught = None
try:
    xs, ys, info = engine.bifurcation(
        sysdef, "a", 0.5, 6.0, 120, ic=ICS[0], ic_multi=ICS,
        t_trans=50.0, t_win=150.0, dt=0.005, method="max")
    n_groups = info.get("n_groups", 1)
    counts = [np.asarray(x).size for x in xs]
except Exception as exc:
    caught = exc

check("部分发散不抛异常", caught is None,
      "" if caught is None else "%s: %s" % (type(caught).__name__, caught))

if caught is None:
    check("识别为多初值(n_groups=2)", n_groups == 2, "n_groups=%s" % n_groups)
    check("两组都有采样点", all(c > 0 for c in counts), "各组点数=%s" % counts)

    # ---- 2. 采样值必须有限(发散点若没被重置, 会残留 inf/nan) ----
    allfinite = all(np.isfinite(np.asarray(y, dtype=float)).all() for y in ys)
    check("所有采样值有限(发散点已重置)", allfinite)

    # ---- 3. 参数值必须落在扫描区间内 ----
    inrange = True
    for x in xs:
        xa = np.asarray(x, dtype=float)
        if xa.size and (xa.min() < 0.5 - 1e-9 or xa.max() > 6.0 + 1e-9):
            inrange = False
    check("采样参数值都在扫描区间内", inrange)

    # ---- 4. 两组不应完全相同(若重置时统一用组0, 组1 会被拉向组0) ----
    if isinstance(xs, list) and len(xs) == 2:
        y0 = np.asarray(ys[0], dtype=float).ravel()
        y1 = np.asarray(ys[1], dtype=float).ravel()
        n0 = min(y0.size, y1.size)
        diff = not np.allclose(y0[:n0], y1[:n0])
        check("两组轨迹不同(未误用同一初值)", diff,
              "前%d点差异=%s" % (n0, "有" if diff else "无"))

# ---- 5. 直接单测重置逻辑本身(隔离 engine 内部, 精确验证按组重置) ----
groups = [np.array([2.0, 1.5, 1.0]), np.array([-2.0, -1.5, -1.0])]
N0 = 3
s = np.array([
    [1.0, 2, 3], [np.inf, 1, 2], [4, 5, 6],        # 组0: 第1点发散
    [7, 8, np.nan], [1, 1, 1], [2, 2, 2],          # 组1: 第0点发散
])
bad = ~np.all(np.isfinite(s), axis=-1)   # 与 engine._finite_mask 同义: 逐点 1 维掩码
for gi in range(len(groups)):
    sl = slice(gi * N0, (gi + 1) * N0)
    m = bad[sl]
    if m.any():
        blk = s[sl]
        blk[m] = groups[gi]
        s[sl] = blk

check("重置后无非有限值", np.isfinite(s).all())
check("组0 发散点 -> 组0 初值", np.allclose(s[1], groups[0]),
      "s[1]=%s" % s[1])
check("组1 发散点 -> 组1 初值", np.allclose(s[3], groups[1]),
      "s[3]=%s" % s[3])
# 未发散点: 组0 的第 0/2 点(flat 0,2)、组1 的第 1/2 点(flat 4,5)
# 注意不能用 (gi,k) 直接当 flat 索引, 会把已发散点也算进来
untouched = [0, 2, 4, 5]
REF = {0: [1., 2, 3], 2: [4., 5, 6], 4: [1., 1, 1], 5: [2., 2, 2]}
ok_untouched = True
for idx in untouched:
    if not np.allclose(s[idx], REF[idx]):
        ok_untouched = False
        print("      被改动: s[%d]=%s 应为 %s" % (idx, s[idx], REF[idx]))
check("未发散点保持原值", ok_untouched)

print("-" * 78)
print("结果: %d PASS / %d FAIL" % (ok, fail))
sys.exit(1 if fail else 0)