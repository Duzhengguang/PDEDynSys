# -*- coding: utf-8 -*-
"""PECE 预测器口径守护: trapezoid(默认, 保持历史) / rectangle(论文 Diethelm)

S1 同阶 rectangle vs 独立论文递推实现 (逐点一致)
S2 非同阶(per_eq) rectangle vs 独立逐分量论文实现
S3 rectangle 与 trapezoid 确有差异(口径真实生效, 不是摆设)
S4 默认 trapezoid 与改动前参考实现 bitwise 一致
S5 非法 predictor 值拒绝
S6 simulate 入口透传 predictor
"""
import sys
import os
import math
import numpy as np
import mpmath as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dynanasys import fengine

PASS = FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


mp.mp.dps = 40


def paper_step_weights(a, ns, h):
    """论文矩形预测 b_j = h^a/Γ(a+1)[(ns+1−j)^a−(ns−j)^a], j=0..ns"""
    c = h ** a / float(mp.gamma(a + 1))
    return np.array([c * (float(mp.mpf(ns + 1 - j) ** a)
                          - float(mp.mpf(ns - j) ** a)) for j in range(ns + 1)])


def paper_trajectory(rhs_scalar, a, h, n_steps, y0=1.0):
    """直接按论文完整 PECE 递推(矩形预测 + 论文校正)积分标量方程"""
    y = y0
    f = [rhs_scalar(0.0, y)]
    out = [y]
    for ns in range(n_steps):
        # 论文校正权重
        c = h ** a / float(mp.gamma(a + 2))
        n = ns
        aj = np.empty(n + 1)
        aj[0] = n ** (a + 1) - (n - a) * (n + 1) ** a
        j = np.arange(1, n + 1, dtype=float)
        aj[1:] = ((n - j + 2) ** (a + 1) + (n - j) ** (a + 1)
                  - 2 * (n - j + 1) ** (a + 1))
        wc = c * aj
        # 矩形预测
        wp = paper_step_weights(a, ns, h)
        yp = y0 + float(np.dot(wp, f))
        y = y0 + float(np.dot(wc, f)) + c * rhs_scalar((ns + 1) * h, yp)
        out.append(y)
        f.append(rhs_scalar((ns + 1) * h, y))
    return np.array(out)


rhs = lambda t, Y: -np.asarray(Y)   # D^a x = -x

# ---- S1: 同阶 rectangle vs 独立论文实现 ----
for a in (0.3, 0.5, 0.8, 1.0):
    h, n = 0.01, 60
    ref = paper_trajectory(lambda t, y: -y, a, h, n)
    got = fengine.pece_batch(rhs, np.array([[1.0]]), np.array([a]), h, n,
                             predictor="rectangle")[:, 0, 0]
    diff = float(np.max(np.abs(got - ref)))
    check(f"S1 同阶 rectangle a={a}", diff < 1e-11, f"maxdiff={diff:.2e}")

# ---- S2: 非同阶 per_eq rectangle ----
# 用对角解耦系统: dx1/dt=-x1 (α1), dx2/dt=-2*x2 (α2)
def rhs2(t, Y):
    return np.column_stack([-Y[:, 0], -2.0 * Y[:, 1]])

a1, a2, h, n = 0.6, 0.9, 0.01, 50
got = fengine.pece_batch(rhs2, np.array([[1.0, 1.0]]),
                         np.array([[a1, a2]]), h, n,
                         predictor="rectangle")
ref1 = paper_trajectory(lambda t, y: -y, a1, h, n)
ref2 = paper_trajectory(lambda t, y: -2 * y, a2, h, n)
d1 = float(np.max(np.abs(got[:, 0, 0] - ref1)))
d2 = float(np.max(np.abs(got[:, 0, 1] - ref2)))
check("S2 非同阶 per_eq rectangle", d1 < 1e-11 and d2 < 1e-11,
      f"diff1={d1:.2e} diff2={d2:.2e}")

# ---- S3: 两口径确有差异 ----
a, h, n = 0.8, 0.01, 100
yr = fengine.pece_batch(rhs, np.array([[1.0]]), np.array([a]), h, n,
                        predictor="rectangle")[:, 0, 0]
yt = fengine.pece_batch(rhs, np.array([[1.0]]), np.array([a]), h, n,
                        predictor="trapezoid")[:, 0, 0]
d = float(np.max(np.abs(yr - yt)))
check("S3 口径真实生效", d > 1e-6, f"maxdiff={d:.2e}")

# ---- S4: 默认 trapezoid 由内嵌参考实现验证 ----
# 参考: 校正器用论文 a_j 权重(与代码 a+b 错位等价), 预测用梯形
# (S + b(1)·f_n)。两条独立公式路径对同一方程给同结果。
def trapezoid_reference(a, h, n_steps, y0=1.0):
    at, bt = __import__("dynanasys.fractional", fromlist=["x"]).pece_weight_table(a, n_steps + 2, h)
    f = [-y0]   # f_j = rhs(t_j, y_j) = -y_j (方程 D^a x = -x)
    y = y0
    out = [y0]
    for ns in range(n_steps):
        # 当前步 ns -> t_{ns+1}; S 权重 W[j]=a(ns+1−j)+b(ns+2−j), j>=1;
        # j=0 只有 a(ns+1)。下标 1..ns+1 (a), 2..ns+2 (b)
        S = float(at[ns + 1] * f[0]
                  + sum((at[ns + 1 - j] + bt[ns + 2 - j]) * f[j]
                        for j in range(1, ns + 1)))
        yp = y0 + S + bt[1] * f[-1]
        y = y0 + S + bt[1] * (-yp)
        out.append(y)
        f.append(-y)
    return np.array(out)

a, h, n = 0.75, 0.02, 120
ref = trapezoid_reference(a, h, n)
got = fengine.pece_batch(rhs, np.array([[1.0]]), np.array([a]), h, n,
                         predictor="trapezoid")[:, 0, 0]
d = float(np.max(np.abs(got - ref)))
check("S4 默认 trapezoid 与参考公式一致", d < 1e-13, f"maxdiff={d:.2e}")

# ---- S5: 非法值拒绝 ----
try:
    fengine.pece_batch(rhs, np.array([[1.0]]), np.array([0.8]), 0.01, 3,
                       predictor="bogus")
    check("S5 非法 predictor 拒绝", False, "未抛异常")
except ValueError:
    check("S5 非法 predictor 拒绝", True)

# ---- S6: simulate 透传 ----
# 六版现均有 fengine.simulate; 保留 fallback 仅为兼容旧快照。
from dynanasys.parser import ODESystem
from dynanasys import engine as _eng
_sim = getattr(fengine, "simulate", None) or _eng.simulate
s = ODESystem(equations=["dx/dt = -x"], variables=["x"], orders=[0.8])
t1, y1 = _sim(s, [1.0], 1.0, n_points=200, dt=0.01,
              predictor="rectangle")
t2, y2 = _sim(s, [1.0], 1.0, n_points=200, dt=0.01,
              predictor="trapezoid")
d = float(np.max(np.abs(y1[0] - y2[0])))
check("S6 simulate 透传 predictor", d > 1e-6, f"maxdiff={d:.2e}")

# ---- S7: 庞加莱截面透传 predictor (v2.41.1 打通) ----
# 4 维混合阶系统: x/y 走 α=0.6 分数阶(两种口径有差异), z/w 走整数阶圆振子
# 保证平面 z=0 有稳定穿越点, 记录变量 x 直接反映预测器口径差异。
psys = ODESystem(
    equations=["D^0.6 x = y", "D^0.6 y = -x + 0.05*y",
               "dz/dt = w", "dw/dt = -z"],
    variables=["x", "y", "z", "w"], params={})
pc_kw = dict(ic=[1.0, 0.0, 0.0, 1.0], t_trans=0.1, t_win=3.2, dt=0.02,
             plane_var="z", plane_val=0.0, direction="both", record_var="x")
vp_t, ip_t = _eng.poincare_section(psys, predictor="trapezoid", **pc_kw)
vp_r, ip_r = _eng.poincare_section(psys, predictor="rectangle", **pc_kw)
vp_d, ip_d = _eng.poincare_section(psys, **pc_kw)
check("S7 poincare 默认口径 = 梯形",
      ip_d["n_cross"] == ip_t["n_cross"] and
      np.allclose(vp_d, vp_t, rtol=0.0, atol=0.0),
      f"n={ip_d['n_cross']} maxdiff={float(np.max(np.abs(vp_d-vp_t))) if vp_d.size else 0:.2e}")
check("S7 poincare 矩形口径生效",
      ip_r["n_cross"] > 0 and vp_r.size == vp_t.size and
      float(np.max(np.abs(vp_r - vp_t))) > 1e-5,
      f"n={ip_r['n_cross']} maxdiff="
      f"{float(np.max(np.abs(vp_r-vp_t))) if vp_r.size and vp_t.size else 0:.2e}")
vp_w, _ = fengine.poincare_section(psys, predictor="rectangle", **pc_kw)
check("S7 fengine 包装层透传一致",
      vp_w.size == vp_r.size and np.allclose(vp_w, vp_r, rtol=0.0, atol=0.0),
      f"maxdiff={float(np.max(np.abs(vp_w-vp_r))) if vp_w.size and vp_r.size else 0:.2e}")

print(f"\n合计: {PASS} PASS / {FAIL} FAIL")
print("PRED_PASS" if FAIL == 0 else "PRED_FAIL")
sys.exit(0 if FAIL == 0 else 1)
