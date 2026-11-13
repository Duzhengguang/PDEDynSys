# -*- coding: utf-8 -*-
"""平衡点特征值谱 equilibrium_eigen_spectrum · 校验 (dynsys10)

真值:
  1. Hopf 标准形(超临界)  ẋ=μx-y-x(x²+y²), ẏ=x+μy-y(x²+y²)
     原点特征值 μ±i -> Hopf 事件在 μ=0, Re(λ)=μ 精确线性
  2. Lorenz (σ=10, β=8/3) 扫 ρ ∈ [0.5, 30]:
     - 原点分支: 实特征值过零 (transcritical, 按鞍结类检出) 在 ρ=1
     - C± 分支: 共轭对过零 (Hopf) 在 ρ_H = σ(σ+β+3)/(σ-β-1) ≈ 24.7368
     - C± 在 1 < ρ < ρ_H 内渐近稳定 (max Re(λ) < 0)
     - ρ=28 时 C+ 特征值与解析 Jacobian 的 eigvals 一致
  3. CancelToken: 已取消的 token 立即抛 RuntimeError
  4. 报告格式化 + 绘图(Agg) 不抛异常且返回 1 张图
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)
os.environ.setdefault("MPLBACKEND", "Agg")

import numpy as np                                   # noqa: E402
from dynanasys.parser import ODESystem               # noqa: E402
from dynanasys import engine, plotting               # noqa: E402
from dynanasys.engine import CancelToken             # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


print("=== 1. Hopf 标准形: Hopf 事件定位 + Re(λ) 线性 ===")
hopf_sys = ODESystem(
    ["dx/dt = mu*x - y - x*(x^2+y^2)",
     "dy/dt = x + mu*y - y*(x^2+y^2)"],
    variables=["x", "y"], params={"mu": -1.0})
spec = engine.equilibrium_eigen_spectrum(hopf_sys, "mu", -1.0, 1.0, 200)
check("分支数=1", len(spec["branches"]) == 1, f"{len(spec['branches'])}")
hops = [e for e in spec["events"] if e["kind"] == "hopf"]
check("检出 1 个 Hopf 事件", len(hops) == 1,
      f"events={[(round(e['p'],4), e['kind']) for e in spec['events']]}")
if hops:
    check("Hopf 位置 μ≈0", abs(hops[0]["p"]) < 0.02,
          f"p={hops[0]['p']:.5f}")
br = spec["branches"][0]
k_mid = int(np.argmin(np.abs(spec["pvals"] - 0.5)))
re_at = np.sort(br["eig"][k_mid].real)
check("Re(λ) 在 μ=0.5 处 ≈ 0.5", np.allclose(re_at, 0.5, atol=1e-6),
      f"Re={re_at}")
im_at = np.sort(br["eig"][k_mid].imag)
check("Im(λ) 在 μ=0.5 处 ≈ ±1", np.allclose(np.abs(im_at), 1.0, atol=1e-6),
      f"Im={im_at}")

print("=== 2. Lorenz: 原点 transcritical + C± 双 Hopf ===")
lor = ODESystem(
    ["dx/dt = sigma*(y - x)",
     "dy/dt = x*(rho - z) - y",
     "dz/dt = x*y - beta*z"],
    variables=["x", "y", "z"],
    params={"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0})
spec2 = engine.equilibrium_eigen_spectrum(lor, "rho", 0.5, 30.0, 300)
check("同时存在平衡点数峰值 = 3", spec2["n_eq_max"] == 3,
      f"n_eq_max={spec2['n_eq_max']}")
check("分支数 = 3", len(spec2["branches"]) == 3,
      f"{len(spec2['branches'])}")

# --- 原点分支: 全程存在 (x=y=z=0), 实 λ 过零在 ρ=1 ---
org = None
for b in spec2["branches"]:
    fin = np.all(np.isfinite(b["x"]), axis=1)
    if fin.all() and np.max(np.abs(b["x"])) < 1e-9:
        org = b
        break
check("找到原点分支(全程存在)", org is not None)
sn = [e for e in spec2["events"] if e["kind"] == "saddle-node"]
check("原点实λ过零事件在 ρ≈1",
      any(abs(e["p"] - 1.0) < 0.1 for e in sn),
      f"SN events p={[round(e['p'], 4) for e in sn]}")

# --- C± 分支: Hopf 在 ρ_H ≈ 24.7368 ---
rho_H = 10.0 * (10.0 + 8.0 / 3.0 + 3.0) / (10.0 - 8.0 / 3.0 - 1.0)
hops2 = [e for e in spec2["events"] if e["kind"] == "hopf"]
check("Hopf 事件数 = 2 (C± 各一)", len(hops2) == 2,
      f"{[round(e['p'], 4) for e in hops2]}")
check(f"Hopf 位置 ≈ ρ_H={rho_H:.4f}",
      all(abs(e["p"] - rho_H) < 0.2 for e in hops2),
      f"{[round(e['p'], 4) for e in hops2]}")

# --- C± 在 (1, ρ_H) 内渐近稳定 ---
if len(spec2["branches"]) == 3:
    c_br = [b for b in spec2["branches"] if b is not org]
    stable_ok = True
    for b in c_br:
        pv = spec2["pvals"]
        m = (pv > 1.5) & (pv < 24.0)
        res = b["eig"][m].real
        fin = res[np.all(np.isfinite(b["x"][m]), axis=1)]
        if fin.size and fin.max() >= 0.0:
            stable_ok = False
    check("C± 在 1.5<ρ<24 内 max Re(λ)<0", stable_ok)

# --- ρ 最近网格点处 C+ 特征值 vs 解析 Jacobian (28 不在均匀网格上) ---
pv2 = spec2["pvals"]
k28 = int(np.argmin(np.abs(pv2 - 28.0)))
rho_k = float(pv2[k28])
sq = np.sqrt(8.0 / 3.0 * (rho_k - 1.0))
Jk = np.array([[-10.0, 10.0, 0.0],
               [1.0, -1.0, -sq],
               [sq, sq, -8.0 / 3.0]])
ev_true = np.sort_complex(np.linalg.eigvals(Jk))
best = None
for b in spec2["branches"]:
    if (np.all(np.isfinite(b["x"][k28]))
            and np.linalg.norm(b["x"][k28] - [sq, sq, rho_k - 1.0]) < 1e-6):
        best = np.sort_complex(b["eig"][k28])
        break
check(f"ρ={rho_k:.4f} C+ 特征值与解析一致", best is not None and
      np.allclose(best, ev_true, atol=1e-8),
      f"num={best} true={np.sort_complex(ev_true)}")

print("=== 3. CancelToken ===")
tok = CancelToken()
tok.cancelled = True
try:
    engine.equilibrium_eigen_spectrum(lor, "rho", 0.5, 1.0, 5, token=tok)
    check("已取消 token 抛 RuntimeError", False)
except RuntimeError:
    check("已取消 token 抛 RuntimeError", True)

print("=== 4. 报告格式化 + 绘图 ===")
txt = engine.format_eigen_spectrum_report(spec2, "rho")
check("报告含 Hopf 行", "Hopf" in txt)
check("报告含分支行", "分支" in txt)
print("  --- 报告预览 ---")
for ln in txt.splitlines():
    print("  | " + ln)
figs = plotting.plot_eigen_spectrum(spec2, param_name="rho")
check("绘图返回 1 张图", len(figs) == 1 and hasattr(figs[0][1], "savefig"))
figs[0][1].savefig(os.path.join(HERE, "_eigen_spec_check.png"), dpi=100)
print("  已存预览图 _eigen_spec_check.png")

print("=== 5. 手动模式: 只追指定分支 ===")
spec3 = engine.equilibrium_eigen_spectrum(
    lor, "rho", 1.5, 30.0, 300,
    x_guesses=[[0.0, 0.0, 0.0], [3.0, 3.0, 10.0]])
check("mode=manual", spec3.get("mode") == "manual")
check("分支数 = 2 (要几支给几支)", len(spec3["branches"]) == 2,
      f"{len(spec3['branches'])}")
check("分支1为原点", spec3["branches"][0]["x"].shape[1] == 3 and
      np.nanmax(np.abs(spec3["branches"][0]["x"])) < 1e-9)
k28m = int(np.argmin(np.abs(spec3["pvals"] - 28.0)))
rho_m = float(spec3["pvals"][k28m])
x2 = spec3["branches"][1]["x"][k28m]
check(f"分支2追踪的是 C+ (ρ={rho_m:.4g} 处)", np.all(np.isfinite(x2)) and
      np.linalg.norm(x2 - [np.sqrt(8.0 / 3.0 * (rho_m - 1.0)),
                           np.sqrt(8.0 / 3.0 * (rho_m - 1.0)),
                           rho_m - 1.0]) < 1e-6,
      f"x={x2}")
hops3 = [e for e in spec3["events"] if e["kind"] == "hopf"]
check("手动模式仍检出 C+ 的 Hopf @24.74",
      len(hops3) == 1 and abs(hops3[0]["p"] - rho_H) < 0.2,
      f"{[round(e['p'], 4) for e in hops3]}")
try:
    engine.equilibrium_eigen_spectrum(
        lor, "rho", 0.5, 1.0, 5, x_guesses=[[0.0, 0.0]])
    check("维度错误报 ValueError", False)
except ValueError as e:
    check("维度错误报 ValueError", "维度" in str(e))

print("=== 6. λ 样式覆盖 ===")
figs2 = plotting.plot_eigen_spectrum(
    spec2, param_name="rho",
    series_styles=[{"color": "red", "ls": "-"},
                   {"color": None, "ls": "-."},
                   {"color": "green", "ls": None}])
check("带样式覆盖绘图正常", len(figs2) == 1)
figs3 = plotting.plot_eigen_spectrum(spec2, param_name="rho")
check("不带样式绘图仍正常", len(figs3) == 1)

print("\n=== 总判定 ===")
print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
sys.exit(0 if not FAIL else 1)
