# -*- coding: utf-8 -*-
"""第一 Lyapunov 系数 · sympy 解析版校验 (dynsys11)

真值:
  超临界标准型   ẋ=μx-y-x(x²+y²), ẏ=x+μy-y(x²+y²)   μ=0 Hopf, l1 = -1
  亚临界标准型   ẋ=μx-y+x(x²+y²), ẏ=x+μy+y(x²+y²)   μ=0 Hopf, l1 = +1
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dynanasys.parser import ODESystem
from dynanasys import normalform as _nf
import numpy as np

def build(kind):
    if kind == "super":
        eqs = [
            "dx/dt = mu*x - y - x*(x^2+y^2)",
            "dy/dt = x + mu*y - y*(x^2+y^2)",
        ]
    else:
        eqs = [
            "dx/dt = mu*x - y + x*(x^2+y^2)",
            "dy/dt = x + mu*y + y*(x^2+y^2)",
        ]
    return ODESystem(eqs, variables=["x", "y"], params={"mu": 0.0})

ok = True
print("=== 1. 手动给点: sympy 解析 l1 ===")
for kind, expect in [("super", -1.0), ("sub", +1.0)]:
    sys_e = build(kind)
    l1 = _nf.hopf_l1_sympy(sys_e, [0.0, 0.0], "mu", 0.0)
    sign_ok = (l1 is not None) and (np.sign(l1) == np.sign(expect)) and abs(l1) > 0.5
    ok = ok and sign_ok
    print(f"  [{kind}] l1(sympy) = {l1:+.4f}   期望符号 {'<0(超)' if expect<0 else '>0(亚)'}  -> {'PASS' if sign_ok else 'FAIL'}")

print("=== 2. hopf_l1_at (含有限差分回退路径) ===")
for kind, expect in [("super", -1.0), ("sub", +1.0)]:
    sys_e = build(kind)
    res = _nf.hopf_l1_at(sys_e, [0.0, 0.0], "mu", 0.0, method="sympy")
    l1 = res.get("l1")
    sign_ok = (l1 is not None) and (np.sign(l1) == np.sign(expect))
    ok = ok and sign_ok
    print(f"  [{kind}] l1={l1:+.4f} crit={res.get('criticality')} algo={res.get('method')} -> {'PASS' if sign_ok else 'FAIL'}")

print("=== 3. 有限差分版 hopf_first_lyapunov_coefficient 仍可用 ===")
for kind, expect in [("super", -1.0), ("sub", +1.0)]:
    sys_e = build(kind)
    from dynanasys import floquet
    P = [sys_e.params[p] for p in sys_e.param_names]
    f, jac = floquet.system_fjac(sys_e, P)
    l1 = _nf.hopf_first_lyapunov_coefficient(f, jac, [0.0, 0.0])
    sign_ok = (l1 is not None) and (np.sign(l1) == np.sign(expect))
    ok = ok and sign_ok
    print(f"  [{kind}] l1(finite-diff)={l1:+.4f} -> {'PASS' if sign_ok else 'FAIL'}")

print("=== 4. hopf_analysis 自动定位 (μ ∈ [-0.2, 0.2] 应定位到 μ=0) ===")
for kind in ["super", "sub"]:
    sys_e = build(kind)
    res = _nf.hopf_analysis(sys_e, "mu", -0.2, 0.2, [0.0, 0.0], method="sympy")
    found = res.get("found") and res.get("is_hopf")
    at = res.get("at")
    l1 = res.get("l1")
    print(f"  [{kind}] found_hopf={found} at_μ={at} l1={l1}")
    ok = ok and bool(found)

print("=== 5. 真实三维系统: Lorenz (rho_H≈24.74 已知为亚临界 Hopf) ===")
_sig, _bet = 10.0, 8.0 / 3.0
_eq = ["dx/dt = sigma*(y-x)",
       "dy/dt = x*(rho-z)-y",
       "dz/dt = x*y - beta*z"]
_lor = ODESystem(_eq, variables=["x", "y", "z"],
                 params={"sigma": _sig, "beta": _bet, "rho": 20.0})
_rho_h = _sig * (_sig + _bet + 3.0) / (_sig - _bet - 1.0)
_r = np.sqrt(_bet * (_rho_h - 1.0))
_x0 = [_r, _r, _rho_h - 1.0]
_res_m = _nf.hopf_l1_at(_lor, _x0, "rho", _rho_h, method="sympy")
_res_a = _nf.hopf_analysis(_lor, "rho", 20.0, 30.0, _x0, method="sympy")
_l1m, _l1a = _res_m.get("l1"), _res_a.get("l1")
_ok_m = (_l1m is not None) and (_l1m > 0)
_ok_a = (_res_a.get("found") and _res_a.get("is_hopf")
         and abs(_res_a.get("at") - _rho_h) < 1e-6 and _l1a is not None
         and _l1a > 0)
ok = ok and _ok_m and _ok_a
print(f"  rho_H(理论) = {_rho_h:.6f}")
print(f"  [手动] l1={_l1m:+.6e} crit={_res_m.get('criticality')} "
      f"-> {'PASS' if _ok_m else 'FAIL'}")
print(f"  [自动] at_rho={_res_a.get('at'):.6f} l1={_l1a:+.6e} "
      f"crit={_res_a.get('criticality')} -> {'PASS' if _ok_a else 'FAIL'}")

print("\n=== 总判定 ===")
print("ALL PASS" if ok else "SOME FAILED")
sys.exit(0 if ok else 1)
