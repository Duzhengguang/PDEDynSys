# -*- coding: utf-8 -*-
"""分数阶 Lyapunov 指数谱: 全历史 Benettin 口径守护 (v2.38.12 起)

背景
----
v2.38.11 及以前用「分段重启」Benettin: 每 ~0.5 时间单位清空 JΦ 历史、把基
换成 Q。这等于把 Caputo 非局部卷积的时间原点反复重开, 稳定方向的代数衰减
E_α(-c t^α) ~ t^{-α} 被换成每段的短时增长, 实测 LE ≈ λ·t_seg^{α-1} —— 依赖
段长而非系统, 低 α 稳定周期轨道被误报成两个 +0.1 正指数(超混沌)。

v2.38.12 起改为「全历史 Benettin + QR 时把整段 JΦ 历史同步右乘 R^{-1}」:
变分方程 D^αΦ=J(x)Φ 对 Φ 线性齐次, 右乘常数矩阵是合法重标度。同时把预测步
的 jacobian 传参由 (N,dim*dim) 的 yp_phi 改为状态预测值 yp_x。

覆盖
----
S  静态: 无分段重启 / 历史同步重标度 / jacobian 传参 / α=1 RK4 回填 / 引擎标注
A  解析基准: D^αx=diag(0.5,-1,-2)x, α=0.95 -> λ1=0.5^(1/α)=0.4821;
            负指数为有限时间量, 应趋 0 而非 -1/-2 (旧实现给 -1.04/-2.05)
B  qr_every 频率无关 + NumPy / Numba 两路一致
C  物理结构: 用户 01dufvan 系统低 α 稳定 / 高 α 混沌 / L3 随窗口趋 0
D  α=1 端点由公开入口回填整数阶 RK4, ΣL = div = -1.5
E  引擎开关与自动回退
F  可选(FULL=1): 步数口径对 α* 过零判读的稳健性

运行: python verify_le_perf.py [版本根目录]
"""
import os
import sys
import ast
import math
import warnings

import numpy as np

BASE = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)

from dynanasys.parser import ODESystem
from dynanasys import engine, fengine, _accel, fractional as F

_OK = 0
_FAIL = 0


def check(name, cond, detail=""):
    global _OK, _FAIL
    if cond:
        _OK += 1
        print("[OK]   %s%s" % (name, " -> " + detail if detail else ""))
    else:
        _FAIL += 1
        print("[FAIL] %s -> %s" % (name, detail))


def read(p):
    with open(p, "r", encoding="utf-8") as fh:
        return fh.read()


E_USR = ["a*z", "b*(x-y)", "c*y*(1-x*x) + p*z"]
P_USR = dict(a=6.0, b=2.0, c=1.5, p=0.5)
IC = np.array([0.9, 0.9, 0.0])
H = 0.01


def mk_usr(a=0.97):
    s = ODESystem(E_USR, variables=["x", "y", "z"], params=dict(P_USR),
                  orders=[a] * 3)
    s.orders = [a] * 3
    s.is_fractional = True
    s.commensurate = True
    s.alpha = a
    return s


def mk_lin(a, lam=(0.5, -1.0, -2.0)):
    E = ["%.1f*x" % lam[0], "%.1f*y" % lam[1], "%.1f*z" % lam[2]]
    s = ODESystem(E, variables=["x", "y", "z"], params={}, orders=[a] * 3)
    s.orders = [a] * 3
    s.is_fractional = True
    s.commensurate = True
    s.alpha = a
    return s


def le_np(s, alphas, ttr, twin, h=H, ic=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fengine._lyap_batch_frac(
            s, np.asarray(alphas, float), None,
            IC if ic is None else np.asarray(ic, float),
            ttr, twin, h, None, 0)


def kernel_qr(s, alphas, ttr, twin, q, h=H):
    """直接调编译核以自定义 qr_every(仅 numba 环境可用)"""
    N = len(alphas)
    kern = _accel.make_lyap_frac_kernel(s)
    nt, nw = int(round(ttr / h)), int(round(twin / h))
    Lw = nt + nw + 3
    A2, B2 = F.pece_weight_tables(np.asarray(alphas, float), Lw - 1, h)
    C = np.ascontiguousarray(A2[:, :Lw - 1] + B2[:, 1:Lw])
    tail = np.ascontiguousarray(B2[:, 1])
    A2 = np.ascontiguousarray(A2)
    S0 = np.ascontiguousarray(np.tile(IC, (N, 1)))
    Pv = np.ascontiguousarray(np.tile(np.asarray(s.param_vector(), float), (N, 1)))
    su, wt = kern.traj(S0, Pv, A2, C, tail, float(h), nt, nw, q, 0)
    return np.sort(su / np.where(wt <= 0, 1.0, wt)[:, None], axis=1)[:, ::-1]


# ---------------- 1. 静态 ----------------
fen = read(os.path.join(BASE, "dynanasys", "fengine.py"))
acc = read(os.path.join(BASE, "dynanasys", "_accel.py"))
run = read(os.path.join(BASE, "dynanasys", "runner.py"))
fra = read(os.path.join(BASE, "dynanasys", "fractional.py"))

_le_src = ""
for _node in ast.parse(fen).body:
    if isinstance(_node, ast.FunctionDef) and _node.name == "_lyap_batch_frac":
        _le_src = ast.get_source_segment(fen, _node) or ""
        break

check("S1 组合权重表已预计算",
      "C = A2[:, :Lw - 1] + B2[:, 1:Lw]" in fen)
check("S2 分段重启已彻底移除",
      bool(_le_src) and "Phih[:] = 0.0" not in _le_src
      and "seg_len" not in _le_src and "Qstart" not in _le_src)
check("S3 QR 时整段 JΦ 历史同步右乘 R^-1",
      "Gh[:,:nsp1+1,:,:]@M[:,None,:,:]" in "".join(_le_src.split())
      and "def _right_mul_hist" in acc
      and "_right_mul_hist(Gh, M, T, nsp1, dim)" in acc)
check("S4 jacobian 在状态预测值 yp_x 处求值",
      "fj(nsp1 * h, yp_x, Pmat)" in _le_src
      and "_j_vec(yp, Pn, Jm)" in acc)
check("S5 qr_every 仅作数值稳定参数",
      "qr_every" in _le_src and "qr_every" in acc)
check("S6 α=1 端点由 RK4 回填",
      "_lyap_row_integer" in fen and "alphas[i] >= 1.0 - 1e-9" in fen)
check("S7 右端快通道与 numba 路由存在",
      "_make_lyap_rhs" in fen and "le = _lyap_numba(" in fen)
check("S8 精确复核开关与引擎标注",
      'LYAP_ENGINE = os.environ.get("DYNANASYS_LE_ENGINE"' in fen
      and "计算引擎" in run and "LAST_LE_INFO" in run)
check("S9 分岔图路径未被本轮改动",
      "# 分岔默认全历史" in fen or "分岔图默认禁用短记忆" in fen)
check("S10 m=1 权重用解析极限(避开 0^α 的 NaN/复数分支)",
      "解析极限" in fra
      and "np.power(w - 1.0, a_)" not in fra
      and "np.power((w - 1.0)[None, :]" not in fra)
check("S11 权重表数值与解析式一致",
      bool(np.allclose(F.pece_weight_table(0.95, 6, H)[0][1],
                       H ** 0.95 / (math.gamma(0.95) * 1.95),
                       rtol=0, atol=1e-15)))

has_numba = bool(_accel._have_numba())

# ---------------- 2. 解析基准 ----------------
a95 = 0.95
lin = le_np(mk_lin(a95), [a95], 5.0, 20.0, ic=np.ones(3))
truth = 0.5 ** (1.0 / a95)
check("A1 线性系统 λ1 = 0.5^(1/α) = %.4f" % truth,
      abs(lin[0, 0] - truth) < 0.01,
      "L=%s" % np.array2string(lin[0], precision=4))
check("A2 稳定方向为有限时间量(趋 0, 非 -1/-2)",
      abs(lin[0, 1]) < 0.15 and abs(lin[0, 2]) < 0.15,
      "L2=%.4f L3=%.4f" % (lin[0, 1], lin[0, 2]))
allneg = le_np(mk_lin(a95, (-2.0, -1.0, -0.5)), [a95], 5.0, 20.0,
               ic=np.ones(3))
check("A3 全稳定系统 λ1 < 0", allneg[0, 0] < 0,
      "L=%s" % np.array2string(allneg[0], precision=4))

# ---------------- 3. 频率无关 / 两路一致 ----------------
# α 扫描止于 0.98: α→1 时底层 PECE 的 D0 相消会让两路的 ULP 差异被放大;
# 生产入口对 α=1 有 RK4 回填(见 D 段), 无需在底层比较该端点。
CASES = [
    ("单点", np.array([0.95]), 5.0, 15.0),
    ("alpha 扫描", np.linspace(0.90, 0.98, 8), 5.0, 15.0),
]
A_RES = []
for tag, alphas, ttr, twin in CASES:
    A_RES.append(le_np(mk_usr(), alphas, ttr, twin))

if has_numba:
    saved = fengine.LYAP_ENGINE
    fengine.LYAP_ENGINE = "auto"
    for i, (tag, alphas, ttr, twin) in enumerate(CASES):
        b = fengine._lyap_numba(mk_usr(), alphas, None, IC, ttr, twin, H)
        ok = b is not None
        check("B1 核可用 - " + tag, ok, str(fengine.LAST_LE_INFO))
        if ok:
            d = float(np.max(np.abs(A_RES[i] - b)))
            check("B2 NumPy/Numba 偏差 < 1e-6 - " + tag, d < 1e-6,
                  "maxdiff=%.3g" % d)
            check("B3 核结果有限 - " + tag, bool(np.all(np.isfinite(b))))
    # 生产默认 qr_every=max(48,0.5/h), h=0.01 时 =50 步。实测 25/50/100
    # 逐点完全一致; >=200 步后因 QR 间隔过长、切空间条件数增大而漂移,
    # 故只守护生产值及其邻近区间, 不声称全局频率无关。
    qs = [kernel_qr(mk_usr(0.95), np.array([0.92, 0.96]), 5.0, 15.0, q)
          for q in (25, 50, 100)]
    check("B4 生产 qr_every 邻域稳定(25/50/100)",
          np.allclose(qs[0], qs[1], atol=1e-7)
          and np.allclose(qs[1], qs[2], atol=1e-7),
          "maxdiff=%.3g" % max(float(np.max(np.abs(qs[0] - qs[1]))),
                               float(np.max(np.abs(qs[1] - qs[2])))))
    check("B5 实际走 numba 引擎",
          fengine.LAST_LE_INFO.get("engine") == "numba",
          str(fengine.LAST_LE_INFO))
    fengine.LYAP_ENGINE = saved
else:
    b = fengine._lyap_numba(mk_usr(), CASES[1][1], None, IC, 5.0, 15.0, H)
    check("B1 无 numba 时自动回退", b is None)
    check("B2 回退原因已标注",
          fengine.LAST_LE_INFO.get("engine") == "numpy"
          and "numba 不可用" in str(fengine.LAST_LE_INFO.get("reason", "")),
          str(fengine.LAST_LE_INFO))

# ---------------- 4. 物理结构 ----------------
low = le_np(mk_usr(), [0.95], 20.0, 60.0)
check("C1 α=0.95 稳定周期轨道: 全谱 <= 0.05 (无超混沌)",
      bool(np.all(low[0] <= 0.05)),
      "L=%s" % np.array2string(low[0], precision=4))
high = le_np(mk_usr(), [0.999], 20.0, 60.0)
check("C2 α=0.999 混沌: λ1 > 0.1", high[0, 0] > 0.1,
      "L=%s" % np.array2string(high[0], precision=4))
w40 = le_np(mk_usr(), [0.97], 20.0, 40.0)
w120 = le_np(mk_usr(), [0.97], 20.0, 120.0)
check("C3 L3 随窗口增大趋 0 (Caputo 代数衰减)",
      abs(w120[0, 2]) < abs(w40[0, 2]),
      "|L3|: win40=%.4f -> win120=%.4f" %
      (abs(w40[0, 2]), abs(w120[0, 2])))

# ---------------- 5. α=1 端点 ----------------
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    p, le = fengine.lyapunov_spectrum(mk_usr(), "α", 0.99, 1.0, 2, tuple(IC),
                                      t_trans=20.0, t_win=60.0, dt=H)
sint = ODESystem(E_USR, variables=["x", "y", "z"], params=dict(P_USR),
                 orders=[1.0] * 3)
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    _, lr = engine.lyapunov_spectrum(sint, None, None, None, 0, tuple(IC),
                                     20.0, 60.0, H, None, None)
check("D1 α=1 端点 == 整数阶 RK4",
      bool(np.allclose(le[-1], np.asarray(lr), atol=1e-8)),
      "Σ=%.4f" % float(np.sum(le[-1])))
check("D2 α=1 ΣL = div = -b+p = -1.5",
      abs(float(np.sum(le[-1])) + 1.5) < 1e-6,
      "Σ=%.6f" % float(np.sum(le[-1])))

# ---------------- 6. 开关 / 公开入口 ----------------
saved = fengine.LYAP_ENGINE
fengine.LYAP_ENGINE = "numpy"
b = fengine._lyap_numba(mk_usr(), CASES[0][1], None, IC, 5.0, 15.0, H)
check("E1 强制 numpy 时 numba 路径让位", b is None)
check("E2 强制 numpy 原因已标注",
      fengine.LAST_LE_INFO.get("engine") == "numpy",
      str(fengine.LAST_LE_INFO))
fengine.LYAP_ENGINE = saved
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    p, le = engine.lyapunov_spectrum(mk_usr(), "α", 0.90, 1.0, 7, tuple(IC),
                                     t_trans=5.0, t_win=15.0, dt=H)
check("E3 公开入口 LE 有限", bool(np.all(np.isfinite(le))),
      "shape=%s" % (le.shape,))
check("E4 公开入口引擎已标注",
      fengine.LAST_LE_INFO.get("engine") in ("numba", "numpy"),
      str(fengine.LAST_LE_INFO))

# ---------------- 7. 可选: 口径稳健 ----------------
if os.environ.get("DYNANASYS_LE_PERF_FULL") == "1" and has_numba:
    al = np.linspace(0.95, 0.999, 21)

    def star(ttr, twin):
        v = fengine._lyap_numba(mk_usr(), al, None, IC, ttr, twin, 0.01)[:, 0]
        c = [al[i] + (al[i + 1] - al[i]) * (-v[i] / (v[i + 1] - v[i]))
             for i in range(len(al) - 1) if v[i] < 0 <= v[i + 1]]
        return c[-1] if c else float("nan")

    s1, s2 = star(20.0, 60.0), star(20.0, 150.0)
    check("F1 快速/标准口径 α* 一致(<0.01)", abs(s1 - s2) < 0.01,
          "α*=%.4f / %.4f" % (s1, s2))

print("-" * 78)
print("结果: %d OK / %d FAIL" % (_OK, _FAIL))
sys.exit(1 if _FAIL else 0)
