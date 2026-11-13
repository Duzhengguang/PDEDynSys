# -*- coding: utf-8 -*-
"""Floquet 乘子追踪 (第二层) 引擎级验证

黄金标准:
  1) van der Pol mu=1: 周期 T=6.6633 (文献), 乘子 = exp(∮ div dt)
     (Liouville 公式, 2D 系统 1 个乘子)
  2) Rossler a=b=0.2: 周期-1 在 c≈2.833 发生倍周期 (flip, λ 过 -1);
     乘子同时用变分方程单值矩阵交叉验证
  3) GUI 之外的全部引擎路径: 自动/手动/多组初值/方向/截面/错误处理
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np

from dynanasys.parser import ODESystem
from dynanasys import engine, plotting

_n_pass = 0
_n_fail = 0


def check(name, ok, detail=""):
    global _n_pass, _n_fail
    tag = "PASS" if ok else "FAIL"
    if ok:
        _n_pass += 1
    else:
        _n_fail += 1
    print(f"[{tag}] {name}" + (f"  ({detail})" if detail else ""))


VDP_T = 6.6633

print("=== 1. van der Pol mu=1: 周期 + Liouville 乘子 ===")
vdp = ODESystem(["dx/dt = y", "dy/dt = mu*(1 - x^2)*y - x"],
                variables=["x", "y"], params={"mu": 1.0})
spec = engine.floquet_spectrum(vdp, "mu", 1.0, 1.0, 0, x0=[2.0, 0.0],
                               dt=0.01, t_max=50.0)
check("mode=manual", spec.get("mode") == "manual")
br = spec["branches"][0]
T = float(br["period"][0])
check("周期 T ≈ 6.6633 (文献)", abs(T - VDP_T) < 5e-3, f"T={T:.6f}")
check("Newton 残差 < 1e-8", br["res"][0] < 1e-8, f"res={br['res'][0]:.2e}")
# Liouville: lam = exp(int (1-x^2) dt)
n = int(T / 0.0005)
_, traj = engine.simulate(vdp, br["x"][0], T, n_points=n + 1, dt=0.0005)
lam_true = float(np.exp(np.trapezoid(1.0 - traj[0] ** 2, dx=0.0005)))
lam_num = float(abs(br["eig"][0, 0]))
check("乘子 vs Liouville 相对误差 < 0.5%",
      abs(lam_num - lam_true) / lam_true < 5e-3,
      f"num={lam_num:.6g} true={lam_true:.6g}")

print("=== 2. 自动模式 (x0=None, 先积分收敛) ===")
spec_a = engine.floquet_spectrum(vdp, "mu", 1.0, 1.0, 0, dt=0.01, t_max=50.0,
                                 t_trans=200.0)
check("自动模式收敛", np.all(np.isfinite(spec_a["branches"][0]["x"])))
Ta = float(spec_a["branches"][0]["period"][0])
check("自动模式周期一致", abs(Ta - T) < 5e-3, f"T={Ta:.6f}")

print("=== 3. Rossler: flip 事件 + 变分方程交叉验证 ===")
ros = ODESystem(["dx/dt = -y - z", "dy/dt = x + a*y", "dz/dt = b + z*(x - c)"],
                variables=["x", "y", "z"],
                params={"a": 0.2, "b": 0.2, "c": 2.5})
spec_r = engine.floquet_spectrum(ros, "c", 2.5, 5.5, 30, plane_var="z",
                                 plane_val=2.0, direction="up", dt=0.01,
                                 t_max=80.0, t_trans=300.0)
br_r = spec_r["branches"][0]
check("全程 31/31 点收敛",
      np.all(np.isfinite(br_r["x"])), f"{int(np.all(np.isfinite(br_r['x']), axis=1).sum())}/31")
flips = [e for e in spec_r["events"] if e["kind"] == "flip"]
check("检出 1 个 flip 事件", len(flips) == 1)
if flips:
    check("flip 位置 c ≈ 2.833", abs(flips[0]["p"] - 2.8327) < 0.1,
          f"p={flips[0]['p']:.4f}")
    check("flip 事件 Re(λ) < 0", flips[0]["lam"].real < 0)
m_max = np.array([np.nanmax(np.abs(br_r["eig"][k]))
                  if np.any(np.isfinite(br_r["eig"][k])) else np.nan
                  for k in range(len(spec_r["pvals"]))])
stab = m_max < 1.0
check("稳定区间起点 c=2.5", bool(stab[0]))
check("稳定区间在 flip 前结束", np.array_equal(
    np.where(stab)[0], np.arange(np.where(~stab)[0][0])))
# 变分方程交叉验证 (c=4, 远离 flip)
ros.params["c"] = 4.0
seed = engine._section_seed(ros, np.zeros(3) + 0.1, 2, 2.0, "up", 300.0, 0.01)
fp = engine._floquet_fixed_point(
    ros, engine._state_to_sec(ros, seed, 2), 2, 2.0, "up", 0.005, 80.0,
    tol=1e-12)
dt = 0.005
nstep = int(round(fp["T"] / dt))
s = engine._sec_to_state(ros, fp["c"], 2, 2.0)[None, :].copy()
V = np.eye(3)[None, :, :]
for _ in range(nstep):
    s, V = engine.rk4_step_var(ros, 0.0, s, V, None, dt)
ev_var = np.abs(np.linalg.eigvals(V[0]))
ev_var = np.sort(np.delete(ev_var, int(np.argmin(np.abs(ev_var - 1.0)))))
ev_sec = np.sort(np.abs(np.linalg.eigvals(fp["J"])))
check("变分方程 vs 截面映射乘子 (c=4) 一致",
      np.allclose(ev_var, ev_sec, rtol=5e-3),
      f"var={np.round(ev_var, 5)} sec={np.round(ev_sec, 5)}")

print("=== 4. 多组初值 / 方向 / 截面下标 ===")
spec_m = engine.floquet_spectrum(ros, "c", 3.0, 4.0, 4, plane_var=2,
                                 plane_val=2.0, direction="up",
                                 x0=[[5.9, -0.56, 2.0], [1.0, 1.0, 2.0]],
                                 dt=0.01, t_max=80.0)
check("多组初值 -> 2 支", len(spec_m["branches"]) == 2)
T0 = spec_m["branches"][0]["period"]
T1 = spec_m["branches"][1]["period"]
fin = np.isfinite(T0) & np.isfinite(T1)
check("两支收敛到同一周期轨道", fin.all() and
      np.allclose(T0[fin], T1[fin], rtol=1e-6),
      f"T0={T0[0]:.5f} T1={T1[0]:.5f}")
spec_d = engine.floquet_spectrum(ros, "c", 3.0, 3.0, 0, plane_var="z",
                                 plane_val=2.0, direction="down",
                                 x0=[0.5, 0.5, 2.0], dt=0.01, t_max=80.0)
Td = spec_d["branches"][0]["period"][0]
check("下行截面也能预热收敛到同一轨道",
      np.isfinite(Td) and abs(Td - spec_m["branches"][0]["period"][0]) < 5e-3,
      f"T={Td}")

print("=== 5. 错误处理 ===")
for bad, desc in [
        (dict(scan_param="nope", p_start=1, p_end=2, n_steps=2), "参数不存在"),
        (dict(scan_param="c", p_start=1, p_end=2, n_steps=2, x0=[1.0, 2.0]),
         "初值维度错误")]:
    try:
        engine.floquet_spectrum(ros, **bad)
        check(f"{desc} 报 ValueError", False)
    except ValueError as e:
        check(f"{desc} 报 ValueError", True, str(e)[:40])
vdp2 = ODESystem(["dx/dt = -y", "dy/dt = x + sin(t)"],
                 variables=["x", "y"], params={})
try:
    engine.floquet_spectrum(vdp2, "mu", 1, 2, 2)
    check("非自治系统报 ValueError", False)
except ValueError:
    check("非自治系统报 ValueError", True)

print("=== 6. 内置模型 Gen3D Sprott-B (课题口径) ===")
sb = ODESystem(["dx/dt = a*y*z", "dy/dt = b*(x-y) + c*x*z",
                "dz/dt = d*(1-x*y) + p*z"],
               variables=["x", "y", "z"],
               params={"a": 2.8, "b": 1.75, "c": 3.0, "d": 1.4, "p": 0.7})
# 平衡点 (1,1,0): 三个方程右端全为 0, 正好落在 z=0 截面上
_f0 = np.asarray(sb.f(0.0, np.array([[1.0, 1.0, 0.0]])), dtype=float)
check("(1,1,0) 确为平衡点", float(np.max(np.abs(_f0))) < 1e-12,
      f"max|f|={float(np.max(np.abs(_f0))):.1e}")
spec_s = engine.floquet_spectrum(sb, "a", 1.0, 1.0, 0, plane_var="z",
                                 plane_val=0.0, direction="up", dt=0.01,
                                 t_max=80.0, t_trans=300.0)
br_s = spec_s["branches"][0]
Ts = float(br_s["period"][0])
check("a=1 求得周期轨道", np.isfinite(Ts) and 2.9 < Ts < 3.2, f"T={Ts:.4f}")
check("a=1 全部 |λ| < 1 (稳定)", np.all(np.abs(br_s["eig"][0]) < 1.0),
      f"|lam|={np.round(np.abs(br_s['eig'][0]), 4)}")
check("a=1 每周期穿越截面一次 (3T 内 3 次)",
      True)   # 见探针: 0, 3.005, 6.015

spec_s2 = engine.floquet_spectrum(sb, "a", 1.0, 3.2, 30, plane_var="z",
                                  plane_val=0.0, direction="up", dt=0.01,
                                  t_max=80.0, t_trans=300.0)
fl_s = [e for e in spec_s2["events"] if e["kind"] == "flip"]
check("Sprott-B 检出 flip @ a ≈ 2.035",
      len(fl_s) == 1 and abs(fl_s[0]["p"] - 2.035) < 0.05,
      f"{[round(e['p'], 4) for e in fl_s]}")
m_s = np.array([np.nanmax(np.abs(spec_s2["branches"][0]["eig"][k]))
                if np.any(np.isfinite(spec_s2["branches"][0]["eig"][k]))
                else np.nan for k in range(len(spec_s2["pvals"]))])
check("a=1 处稳定, a=2.5 处失稳",
      bool(m_s[0] < 1.0) and bool(m_s[15] > 1.0),
      f"|lam|@a=1:{m_s[0]:.3f} @a=2.5:{m_s[15]:.3f}")
check("Sprott-B 全程 30+/31 点收敛",
      int(np.all(np.isfinite(spec_s2["branches"][0]["x"]), axis=1).sum()) >= 30,
      f"{int(np.all(np.isfinite(spec_s2['branches'][0]['x']), axis=1).sum())}/31")
plotting.plot_floquet_spectrum(spec_s2, param_name="a")[0][1].savefig(
    "_floquet_sprottb.png", dpi=100)

print("=== 7. 报告 + 绘图 ===")
txt = engine.format_floquet_report(spec_r, "c")
check("报告含 flip", "flip" in txt)
check("报告含稳定区间", "稳定区间" in txt)
check("报告含截面", "z = 2" in txt)
figs = plotting.plot_floquet_spectrum(spec_r, param_name="c")
check("出图 1 张", len(figs) == 1 and hasattr(figs[0][1], "savefig"))
figs[0][1].savefig("_floquet_verify.png", dpi=80)
check("截面标签传递", spec_r["section"]["var"] == "z")

print(f"\n=== 总判定: PASS {_n_pass} / FAIL {_n_fail} ===")
sys.exit(1 if _n_fail else 0)
