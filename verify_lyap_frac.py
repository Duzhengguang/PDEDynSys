# -*- coding: utf-8 -*-
"""分数阶 Lyapunov 指数谱回归守护 (v2.38.9 起)

覆盖
----
1. 不稳定线性基准 D^αx=diag(1,2,3)x, α=0.95 -> 接近理论渐近 [3.1786,2.0743,1.0]
   (这是**判别力**最强的测试: 旧实现在此给出 +436 伪像, 此项必失败)
2. α=1 退化: 分数阶入口 / 整数阶内核精确一致 -> [3,2,1]
3. 分数阶 α 扫描 [0.85,1.0]: 返回 (N,dim), 端点 α=1 退化到整数阶 [3,2,1]
4. 分数阶参数扫描(ρ): 返回 (N,dim) 且有限
5. 混沌分数阶 Lorenz α=0.95: λ₁>0 但 <5(排除 +436 类伪像), λ₃<0
6. (可选) 用户示例 01dufvan-b3z.dses (α=0.95): LE 有限且无 +436 伪像

运行: python verify_lyap_frac.py
"""
import os
import sys
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dynanasys.parser import ODESystem
from dynanasys import engine, fengine

_OK = 0
_FAIL = 0


def check(name, cond, detail=""):
    global _OK, _FAIL
    if cond:
        _OK += 1
        print(f"[OK]   {name}" + (f" -> {detail}" if detail else ""))
    else:
        _FAIL += 1
        print(f"[FAIL] {name} -> {detail}")


LORENZ = [
    "dx/dt = 10*(y - x)",
    "dy/dt = x*(rho - z) - y",
    "dz/dt = x*y - 8/3*z",
]


def make(sys_alpha):
    return ODESystem(LORENZ, variables=["x", "y", "z"],
                     params={"rho": 28.0}, alpha=sys_alpha)


def _le1d(res):
    pvals, le = res
    le = np.asarray(le, dtype=float)
    if le.ndim == 2:
        return le[0]
    return le


def _set_alpha(s, a):
    s.orders = [a] * s.dim
    s.is_fractional = any(abs(o - 1.0) > 1e-12 for o in s.orders)
    s.commensurate = True
    s.alpha = float(a)


def main():
    print("=" * 70)
    print("分数阶 Lyapunov 指数谱守护")
    print("=" * 70)

    # --- 1. 不稳定线性基准 (判别力最强) ---
    sys_lin = ODESystem(["x", "2*y", "3*z"], variables=["x", "y", "z"],
                        params={}, orders=[0.95] * 3)
    _set_alpha(sys_lin, 0.95)
    check("系统被判为分数阶", sys_lin.is_fractional is True)
    _, le = fengine.lyapunov_spectrum(
        sys_lin, None, None, None, 0, (1.0, 1.0, 1.0),
        t_trans=10.0, t_win=20.0, dt=0.01)
    theo = np.array([3.1786, 2.0743, 1.0])
    le = np.asarray(le, float)
    check("线性 α=0.95 三 LE 有限", bool(np.all(np.isfinite(le))), str(np.round(le, 4)))
    check("线性 α=0.95 三 LE 有序(λ₁>λ₂>λ₃)", le[0] > le[1] > le[2], str(np.round(le, 4)))
    check("线性 α=0.95 接近理论渐近(偏差<0.2)", np.all(np.abs(le - theo) < 0.2),
          f"le={np.round(le,4)} theo={theo}")
    check("线性 α=0.95 无 +436 伪像 (λ₁<10)", le[0] < 10, f"L1={le[0]:.4f}")

    # --- 2. α=1 退化精确一致 ---
    sys_i = make(1.0)
    check("α=1 系统判为整数阶", sys_i.is_fractional is False)
    lei = _le1d(engine.lyapunov_spectrum(
        sys_i, None, None, None, 0, ic=(0.1, 0.1, 0.1),
        t_trans=20.0, t_win=40.0, dt=0.02))
    # 分数阶入口在 α=1 时也必须等价(系统 orders≡1 -> 转交 engine)
    lef = _le1d(fengine.lyapunov_spectrum(
        sys_i, None, None, None, 0, ic=(0.1, 0.1, 0.1),
        t_trans=20.0, t_win=40.0, dt=0.02))
    check("α=1 分数阶入口==整数阶内核(精确)", np.allclose(lei, lef, atol=1e-10),
          f"int={lei} frac={lef}")
    check("整数阶 Lorenz λ₁≈0.9", abs(lei[0] - 0.9) < 0.4, f"L1={lei[0]:.4f}")
    check("整数阶 Lorenz λ₃<0 (吸引)", lei[2] < 0, f"L3={lei[2]:.4f}")

    # --- 3. 分数阶 α 扫描 [0.85,1.0] ---
    sys_f2 = make(0.95)
    pvals, le = engine.lyapunov_spectrum(
        sys_f2, "α", 0.85, 1.0, 3, ic=(0.1, 0.1, 0.1),
        t_trans=20.0, t_win=40.0, dt=0.02)
    check("α 扫描 pvals 长度=4", pvals is not None and len(pvals) == 4,
          str(None if pvals is None else len(pvals)))
    check("α 扫描返回 (4,3)", le.shape == (4, 3), str(le.shape))
    check("α 扫描全部有限", bool(np.all(np.isfinite(le))), "")
    # 端点 α=1.0 应退化到整数阶
    lei_end = _le1d(engine.lyapunov_spectrum(
        make(1.0), None, None, None, 0, ic=(0.1, 0.1, 0.1),
        t_trans=20.0, t_win=40.0, dt=0.02))
    end_idx = int(np.argmin(np.abs(pvals - 1.0)))
    check("α=1 端点退化为整数阶结果",
          np.allclose(le[end_idx], lei_end, atol=1e-6),
          f"扫描端={le[end_idx]} 整数={lei_end}")

    # --- 4. 分数阶参数扫描 (ρ) ---
    sys_f3 = make(0.95)
    pvals, le = engine.lyapunov_spectrum(
        sys_f3, "rho", 26.0, 30.0, 3, ic=(0.1, 0.1, 0.1),
        t_trans=20.0, t_win=40.0, dt=0.02)
    check("参数扫描 pvals 长度=4", pvals is not None and len(pvals) == 4, "")
    check("参数扫描返回 (4,3)", le.shape == (4, 3), str(le.shape))
    check("参数扫描全部有限", bool(np.all(np.isfinite(le))), "")

    # --- 5. 分数阶 Lorenz: 混沌阈值 α≈0.99~0.995 ---
    # v2.38.12 起全历史 Benettin 给出物理正确的 α=0.95 非混沌(λ₁<0);
    # 旧「分段重启」靠伪增长让 α=0.95 出现正指数, 原断言已过时。
    # 实测 α=0.95:-0.0169 / 0.99:-0.0281 / 0.995:+0.3060 / 1.0(RK4):+0.9083
    sys_f = make(0.95)
    le0 = _le1d(engine.lyapunov_spectrum(
        sys_f, None, None, None, 0, ic=(0.1, 0.1, 0.1),
        t_trans=20.0, t_win=40.0, dt=0.02))
    check("分数阶 Lorenz 单点谱 1D (dim=3)", le0.shape == (3,), str(le0.shape))
    check("分数阶 Lorenz α=0.95 非混沌(λ₁<0.05, 排除 +436)",
          le0[0] < 0.05, f"L1={le0[0]:.4f}")
    check("分数阶 Lorenz λ₃<0 (吸引)", le0[2] < 0, f"L3={le0[2]:.4f}")

    p5, le5 = engine.lyapunov_spectrum(
        make(0.95), "α", 0.95, 1.0, 10, ic=(0.1, 0.1, 0.1),
        t_trans=20.0, t_win=40.0, dt=0.02)
    l1_5 = np.asarray(le5)[:, 0]
    idx = [i for i in range(len(p5) - 1) if l1_5[i] < 0 <= l1_5[i + 1]]
    a_star = (p5[idx[-1]] + p5[idx[-1] + 1]) / 2 if idx else float("nan")
    check("分数阶 Lorenz 混沌阈值 α*∈[0.98,1.0]",
          0.98 <= a_star <= 1.0, f"α*≈{a_star:.4f}")
    check("分数阶 Lorenz α=1 端点 λ₁>0.5",
          l1_5[-1] > 0.5, f"L1={l1_5[-1]:.4f}")

    # --- 6. (可选) 用户示例 dses (α=0.95) ---
    dses = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                        "example", "01dufvan-b3z.dses")
    if os.path.exists(dses):
        try:
            st = json.load(open(dses, encoding="utf-8"))
            eqs = [e.split("=", 1)[1].strip() for e in st["equations"]]
            vars_ = [v.strip() for v in st["variables"].split(",")]
            params = {k: float(v) for k, v in st["params"].items()}
            icv = [float(x) for x in st["ic"]]
            sys_u = ODESystem(eqs, variables=vars_, params=params, alpha=0.95)
            _, leu = fengine.lyapunov_spectrum(
                sys_u, None, None, None, 0, tuple(icv),
                t_trans=5.0, t_win=15.0, dt=0.005)
            leu = np.asarray(leu, float)
            check("用户 dufvan-b3z LE 有限", bool(np.all(np.isfinite(leu))),
                  str(np.round(leu, 4)))
            check("用户 dufvan-b3z 无 +436 (max|LE|<5)",
                  np.max(np.abs(leu)) < 5, str(np.round(leu, 4)))
        except Exception as exc:
            check("用户 dufvan-b3z 加载/计算", False, f"{exc!r}")
    else:
        print("[跳过] 示例 01dufvan-b3z.dses 不在本目录, dses 校验跳过")

    print("-" * 70)
    print(f"结果: {_OK}/{_OK + _FAIL} 项通过"
          + ("" if _FAIL == 0 else f", {_FAIL} 项失败"))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
