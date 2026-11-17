# -*- coding: utf-8 -*-
"""Mittag-Leffler 函数正确性守护 (修复 α≠1 递推错误后固化)

历史 bug: _ml_series / _ml_highprec 用 t_n = t_{n-1}·z/(αn+β-1),
该式仅 α=1 成立; α≠1 时系统性错误 (E_{0.5,1}(-1) 曾差 0.29)。
正确递推: t_n/t_{n-1} = z·Γ(α(n-1)+β)/Γ(αn+β)。

参考值用 mpmath 60 位直接逐项求和 (不复用被测代码的递推), 覆盖:
  S1 低精度分支 |z|<=0.5 (走 _ml_series)
  S2 高精度分支 |z|>0.5  (走 _ml_highprec)
  S3 α=1 退化为 e^z
  S4 解析特例 E_{1/2,1}(-x) = e^{x²}·erfc(x)
  S5 β≠1 两参数情形 + 收敛稳定性 (大 |z|)
  S6 ml_response 解析响应标定
"""
import sys
import math
import mpmath as mp

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from dynanasys.fractional import mittag_leffler, ml_response

mp.mp.dps = 60
PASS = FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    if ok:
        PASS += 1
    else:
        FAIL += 1
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  {detail}" if detail else ""))


def ref_ml(a, b, z, n_terms=800):
    """mpmath 60 位直接逐项求和, 完全独立于被测递推"""
    am, bm, zm = mp.mpf(a), mp.mpf(b), mp.mpf(z)
    return sum(zm ** n / mp.gamma(am * n + bm) for n in range(n_terms))


# ---- S1: 双精度低 |z| 分支 ----
for a, b, z in [(0.5, 0.5, -0.3), (0.8, 1.0, -0.4), (0.3, 1.0, 0.2),
                (0.9, 0.9, -0.5), (0.75, 1.0, 0.45)]:
    got = mittag_leffler(a, b, z)
    ref = ref_ml(a, b, z)
    err = abs(complex(got) - ref)
    check(f"S1 |z|<=0.5 分支 a={a} b={b} z={z}", err < 1e-13, f"err={float(err):.2e}")

# ---- S2: mpmath 高精度分支 ----
for a, b, z in [(0.5, 1.0, -1.0), (0.75, 0.75, -1.0), (0.9, 0.9, -1.0),
                (0.6, 0.6, -1.5), (0.5, 1.0, -3.0), (0.8, 1.0, -2.0)]:
    got = mittag_leffler(a, b, z)
    ref = ref_ml(a, b, z)
    err = abs(complex(got) - ref)
    check(f"S2 |z|>0.5 分支 a={a} b={b} z={z}", err < 1e-12, f"err={float(err):.2e}")

# ---- S3: α=1 退化为 exp ----
for b, z in [(1.0, -1.0), (1.0, 0.8), (0.5, -2.0), (2.0, 1.5)]:
    got = mittag_leffler(1.0, b, z)
    # E_{1,β}(z) = Σ_{k>=0} z^k/Γ(k+β); β=1 时即 e^z
    ref = complex(mp.nsum(lambda k: mp.mpf(z) ** k / mp.gamma(k + b), [0, mp.inf]))
    err = abs(complex(got) - ref)
    check(f"S3 α=1 退化 b={b} z={z}", err < 1e-12, f"err={float(err):.2e}")

# ---- S4: 解析特例 E_{1/2,1}(-x) = e^{x²} erfc(x) ----
for x in (0.6, 1.0, 2.0, 4.0):
    got = mittag_leffler(0.5, 1.0, -x).real
    ref = float(mp.exp(x * x) * mp.erfc(x))
    err = abs(got - ref)
    check(f"S4 解析特例 E_0.5,1(-{x})", err < 1e-11, f"err={err:.2e}")

# ---- S5: β 多样性 + 大 |z| 稳定性 (无 nan/inf) ----
for a, b, z in [(0.4, 0.7, -5.0), (0.95, 1.3, -8.0), (0.55, 0.2, -6.0)]:
    got = mittag_leffler(a, b, z)
    ok = math.isfinite(got.real) and math.isfinite(got.imag)
    ref = ref_ml(a, b, z, n_terms=1200)
    err = abs(complex(got) - ref)
    check(f"S5 大|z|稳定 a={a} b={b} z={z}", ok and err < 1e-10,
          f"finite={ok} err={float(err):.2e}")

# ---- S6: ml_response (x(t)=E_{α,1}(-t^α)) 标定 ----
for a in (0.5, 0.8, 1.0):
    t = 1.0
    got = ml_response([t], a, -1.0, beta=1.0)[0]
    ref = float(ref_ml(a, 1.0, -(t ** a)))
    err = abs(float(got) - ref)
    check(f"S6 ml_response a={a} t=1", err < 1e-12, f"err={err:.2e}")

print(f"\n合计: {PASS} PASS / {FAIL} FAIL")
print("ML_PASS" if FAIL == 0 else "ML_FAIL")
sys.exit(0 if FAIL == 0 else 1)
