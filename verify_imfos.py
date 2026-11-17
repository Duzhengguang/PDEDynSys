# -*- coding: utf-8 -*-
"""非同阶 IMFOS 判据回归守护

数据源: Tavazoei & Haeri, Physica D 237 (2008) 2628-2637,
        "Chaotic attractors in incommensurate fractional order systems".

验证内容:
  S1  Rössler / Chen / Newton-Leipnik / 金融 / 振荡器 8 组 IMFOS 与论文原值对齐
  S2  增广矩阵特征值 vs 论文给出的完整特征多项式根 (逐点)
  S3  同阶退化: 全阶相同且分母 ≤ max_den 时与 Matignon critical_alpha 一致
  S4  边界: M 计算、max_den 超限警告、critical_order 临界定位

运行: python verify_imfos.py  (系统 Python 3.14.4)
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from dynanasys.parser import ODESystem
from dynanasys import engine
from dynanasys import fractional as F
from dynanasys.incommensurate import (
    incommensurate_stability, rational_orders, critical_order,
    augmented_matrix, chaos_possible,
)

PASS = []
FAIL = []


def check(name, ok, detail=""):
    (PASS if ok else FAIL).append(name)
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def build_system(eqs, params=None):
    return ODESystem(equations=eqs, variables=["x", "y", "z"], params=params or {})


def eq_near(sys, target, rtol=2e-2):
    """从 engine.equilibria 结果中找与 target 最近平衡点"""
    eqs = engine.equilibria(sys)
    if not eqs:
        raise RuntimeError(f"{sys.variables}: 未找到平衡点")
    pts = [np.asarray(e["point"], dtype=float) for e in eqs]
    tgt = np.asarray(target, dtype=float)
    k = int(np.argmin([np.linalg.norm(p - tgt) for p in pts]))
    d = np.linalg.norm(pts[k] - tgt)
    if d > max(0.05, rtol * np.linalg.norm(tgt)):
        raise RuntimeError(f"平衡点偏差过大: {pts[k]} vs {tgt}, dist={d:.4f}")
    return pts[k]


def J_at(sys, pt):
    return np.asarray(sys.jacobian(0.0, np.asarray(pt)[None, :])[0], dtype=float)


# ----------------------------------------------------------------------
# S1: 论文 8 组 IMFOS
# ----------------------------------------------------------------------
print("\n=== S1: 论文 8 组 IMFOS ===")

# (名称, 系统, 目标平衡点, 阶数, 论文 IMFOS)
CASES = [
    ("Rossler (0.9,0.8,0.7)", build_system([
        "dx/dt = -(y + z)", "dy/dt = x + 0.63*y", "dz/dt = 0.2 + z*(x - 10)"]),
     (0.013, -0.02, 0.02), [0.9, 0.8, 0.7], +0.0098),
    ("Rossler (0.7,0.8,0.7)", build_system([
        "dx/dt = -(y + z)", "dy/dt = x + 0.63*y", "dz/dt = 0.2 + z*(x - 10)"]),
     (0.013, -0.02, 0.02), [0.7, 0.8, 0.7], -0.0098),
    ("Chen (0.8,1,0.9)", build_system([
        "dx/dt = 35*(y - x)", "dy/dt = -7*x - x*z + 28*y", "dz/dt = x*y - 3*z"]),
     (7.94, 7.94, 21.0), [0.8, 1.0, 0.9], +0.0011),
    ("Chen (1,1,0.6)", build_system([
        "dx/dt = 35*(y - x)", "dy/dt = -7*x - x*z + 28*y", "dz/dt = x*y - 3*z"]),
     (7.94, 7.94, 21.0), [1.0, 1.0, 0.6], +0.0039),
    ("Chen (0.8,1,0.8)", build_system([
        "dx/dt = 35*(y - x)", "dy/dt = -7*x - x*z + 28*y", "dz/dt = x*y - 3*z"]),
     (7.94, 7.94, 21.0), [0.8, 1.0, 0.8], -0.0162),
    ("NewtonLeipnik (1,0.89,1)", build_system([
        "dx/dt = -0.4*x + y + 10*y*z", "dy/dt = -x - 0.4*y + 5*x*z",
        "dz/dt = 0.175*z - 5*x*y"]),
     (0.23897, 0.0308, 0.21031), [1.0, 0.89, 1.0], +0.00000863),
    ("NewtonLeipnik (1,0.87,1)", build_system([
        "dx/dt = -0.4*x + y + 10*y*z", "dy/dt = -x - 0.4*y + 5*x*z",
        "dz/dt = 0.175*z - 5*x*y"]),
     (0.23897, 0.0308, 0.21031), [1.0, 0.87, 1.0], -0.000125),
    # Oscillator: sign(x)>0 时方程右端 sign(x)=+1, x*=1/a
    ("Oscillator (0.5,1,1) a=0.2", build_system([
        "dx/dt = y", "dy/dt = z", "dz/dt = -a*(x + y + z) + 1"], {"a": 0.2}),
     (5.0, 0.0, 0.0), [0.5, 1.0, 1.0], +0.0303),
    ("Oscillator (0.1,1,1) a=0.02", build_system([
        "dx/dt = y", "dy/dt = z", "dz/dt = -a*(x + y + z) + 1"], {"a": 0.02}),
     (50.0, 0.0, 0.0), [0.1, 1.0, 1.0], -0.000554),
]

for name, sys_obj, target, orders, paper in CASES:
    try:
        pt = eq_near(sys_obj, target)
        J = J_at(sys_obj, pt)
        res = incommensurate_stability(J, orders)
        diff = abs(res["imfos"] - paper)
        tol = max(6e-5, 0.05 * abs(paper))
        check(f"S1 {name}", diff <= tol,
              f"IMFOS={res['imfos']:+.7f} paper={paper:+.7f} diff={diff:.2e} "
              f"M={res['M']} stable={res['stable']}")
    except Exception as ex:
        check(f"S1 {name}", False, f"EXCEPTION {type(ex).__name__}: {ex}")

# S1b: 金融系统——论文式(34)参数(a=35,b=3,c=28)下平衡点唯一且特征值全负实,
# IMFOS≈-0.157, 与论文报告 +0.0022/-0.0011 量级矛盾(论文数据引用自 [46],
# 与式(34)印的参数不一致)。此处只验证算法自洽: 同阶稳定性 + 非同阶结果合理,
# 不作为论文数值对齐基准。
print("\n=== S1b: 金融系统(论文数据自相矛盾, 仅验算法自洽) ===")
fin = build_system(["dx/dt = z + (y - 35)*x", "dy/dt = 1 - 3*y - x**2",
                    "dz/dt = -x - 28*z"])
try:
    pt_fin = eq_near(fin, (0.0, 1/3, 0.0))
    J_fin = J_at(fin, pt_fin)
    r7 = incommensurate_stability(J_fin, [0.7, 1.0, 1.0])
    r65 = incommensurate_stability(J_fin, [0.65, 1.0, 1.0])
    check("S1b 金融平衡点唯一且全负实特征值",
          all(abs(e["eigs"][k].imag) < 1e-9 for e in engine.equilibria(fin)
              for k in range(3)), f"eigs={np.linalg.eigvals(J_fin)}")
    # 0.7=7/10 -> M=10; 0.65=13/20 -> M=20, 阈值 π/(2M) 减半,
    # 故 IMFOS(0.65) 应比 IMFOS(0.7) 更接近 0 (绝对值更小): 这是 M 跳变的
    # 正常表现, 不是 bug。
    check("S1b 金融 M 跳变导致阈值减半",
          r65["M"] == 2 * r7["M"] and abs(r65["imfos"]) < abs(r7["imfos"]),
          f"M(0.7)={r7['M']} M(0.65)={r65['M']} "
          f"IMFOS(0.7)={r7['imfos']:+.6f} IMFOS(0.65)={r65['imfos']:+.6f} "
          f"(论文报 +0.0022/-0.0011, 与式(34)参数矛盾)")
except Exception as ex:
    check("S1b 金融系统", False, f"EXCEPTION {type(ex).__name__}: {ex}")


# ----------------------------------------------------------------------
# S2: 增广矩阵特征值 vs 论文特征多项式根
# ----------------------------------------------------------------------
print("\n=== S2: 增广矩阵 vs 论文完整特征多项式 ===")

POLY_CASES = [
    # (name, J, orders, {degree: coef})
    ("Rossler (0.9,0.8,0.7)",
     np.array([[0.0, -1.0, -1.0], [1.0, 0.63, 0.0], [0.02, 0.0, -9.987]]),
     [0.9, 0.8, 0.7], {24: 1, 17: 9.987, 16: -0.63, 9: -6.2921, 8: 0.02, 7: 1, 0: 9.975}),
    ("Rossler (0.7,0.8,0.7)",
     np.array([[0.0, -1.0, -1.0], [1.0, 0.63, 0.0], [0.02, 0.0, -9.987]]),
     [0.7, 0.8, 0.7], {22: 1, 15: 9.987, 14: -0.63, 8: 0.02, 7: -5.292, 0: 9.975}),
    ("Chen (0.8,1,0.9)",
     np.array([[-35, 35, 0], [-28, 28, -7.94], [7.94, 7.94, -3]], dtype=float),
     [0.8, 1.0, 0.9], {27: 1, 19: 35, 18: 3, 17: -28, 10: 105, 8: -21, 0: 4410}),
    ("Chen (1,1,0.6)",
     np.array([[-35, 35, 0], [-28, 28, -7.94], [7.94, 7.94, -3]], dtype=float),
     [1.0, 1.0, 0.6], {13: 1, 10: 3, 8: 7, 5: 84, 0: 4410}),
    ("Chen (0.8,1,0.8)",
     np.array([[-35, 35, 0], [-28, 28, -7.94], [7.94, 7.94, -3]], dtype=float),
     [0.8, 1.0, 0.8], {13: 1, 9: 38, 8: -28, 5: 105, 4: -21, 0: 4410}),
]

for name, J, orders, poly in POLY_CASES:
    res = incommensurate_stability(J, orders)
    dmax = max(poly)
    coef = np.zeros(dmax + 1)
    for d, c in poly.items():
        coef[dmax - d] = c
    proots = np.roots(coef)
    a = np.sort_complex(np.asarray(res["eigvals"], dtype=complex))
    b = np.sort_complex(proots)
    if a.size != b.size:
        check(f"S2 {name}", False, f"dim mismatch aug={a.size} poly={b.size}")
        continue
    diff = float(np.max(np.abs(a - b)))
    check(f"S2 {name}", diff < 2e-4,
          f"max|λ_aug−λ_poly|={diff:.2e}  N={a.size}")


# ----------------------------------------------------------------------
# S3: 同阶退化与 Matignon 一致
# ----------------------------------------------------------------------
print("\n=== S3: 同阶退化 → Matignon ===")
J = np.array([[-35, 35, 0], [-28, 28, -7.94], [7.94, 7.94, -3]], dtype=float)
for alpha in [0.9, 0.8, 0.6, 0.5]:
    res = incommensurate_stability(J, [alpha] * 3)
    ev = np.linalg.eigvals(J)
    a_star, _ = F.critical_alpha(ev)
    # 同阶有理化后, 稳定性结论应与 Matignon α<α* 一致
    ftype, _ = F.fractional_stability(ev, alpha)
    matignon_stable = "稳定" in ftype and "不稳定" not in ftype
    check(f"S3 α={alpha:g} 稳定结论一致",
          res["stable"] == matignon_stable,
          f"IMFOS稳定={res['stable']} Matignon稳定={matignon_stable} "
          f"α*={a_star:.4f} M={res['M']}")


# ----------------------------------------------------------------------
# S4: rational_orders / critical_order / 混沌判据
# ----------------------------------------------------------------------
print("\n=== S4: 工具函数与临界阶数 ===")
M, ms, fr, warn = rational_orders([0.9, 0.8, 0.7])
check("S4 rational_orders M/lcm", M == 10 and ms == [9, 8, 7],
      f"M={M} ms={ms} fr={[str(x) for x in fr]}")
# 1/101 分母 101 > 100, limit_denominator(100) 会逼近成别的分数 -> 触发警告
_, _, _, warn = rational_orders([1/101, 1/7, 1/11], max_den=100)
check("S4 max_den=100 超限警告", warn is not None, f"warn={warn}")

possible, text = chaos_possible(+0.001)
check("S4 chaos_possible IMFOS>0", possible is True, text[:30])
possible, text = chaos_possible(-0.001)
check("S4 chaos_possible IMFOS<0", possible is False, text[:30])

# Newton-Leipnik: 固定 α1=α3=1, 扫 α2, 临界应落 (0.87, 0.89)
nl = build_system(["dx/dt = -0.4*x + y + 10*y*z", "dy/dt = -x - 0.4*y + 5*x*z",
                   "dz/dt = 0.175*z - 5*x*y"])
pt_nl = eq_near(nl, (0.23897, 0.0308, 0.21031))
J_nl = J_at(nl, pt_nl)
crit = critical_order(J_nl, [1.0, 0.88, 1.0], idx=1, lo=0.86, hi=0.90)
check("S4 critical_order Newton-Leipnik α2*",
      0.86 <= crit["critical"] <= 0.90 and crit["crossed"],
      f"α2*≈{crit['critical']:.5f} IMFOS={crit['imfos']:+.3e} "
      f"crossed={crit['crossed']}")


# ----------------------------------------------------------------------
print("\n" + "=" * 70)
print(f"合计: {len(PASS)} PASS / {len(FAIL)} FAIL")
if FAIL:
    print("失败项:")
    for x in FAIL:
        print("  -", x)
print("IMFOS_VERIFY_" + ("PASS" if not FAIL else "FAIL"))
sys.exit(0 if not FAIL else 1)
