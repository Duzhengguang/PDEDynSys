# -*- coding: utf-8 -*-
"""分数阶 Lyapunov 指数谱 A+B 加速回归.

用法: python verify_le_perf.py <版本根目录>   (每版须在独立子进程运行)

背景
----
* A(NumPy 层): 预计算组合权重 C[k]=A[k]+B[k+1], 每步强制 copy 一次替代
  concatenate+add 的 3 次 O(N*n) 分配; 右端/雅可比绕过 parser 的
  broadcast_to。要求与改动前实现 **bitwise 逐点相同**。
* B(Numba 整循环核): 把 n_total 步编译进一个 njit 核并用 prange 按扫描点
  并行。浮点累加顺序与 BLAS 不同, 小规模偏差 1e-15 量级; 长窗口混沌轨道
  会放大 ULP 差异, 实测 N=61/n=32000 时最大约 0.03~0.04(均值 <0.002)。
  判据: 小规模 <1e-6, 大规模(可选 FULL=1) <0.06。
* numba 不可用时自动回退 A; 设 DYNANASYS_LE_ENGINE=numpy 可强制精确复核。

参考实现是本文件内嵌的「改动前 _lyap_batch_frac 源码快照」, 不依赖备份目录。
"""
import os
import sys
import warnings

import numpy as np

base = (os.path.abspath(sys.argv[1]) if len(sys.argv) > 1
        else os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, base)
os.chdir(base)

from dynanasys.parser import ODESystem
from dynanasys import fengine, engine, fractional as F, _accel

_OK = _FAIL = 0


def check(name, cond, detail=""):
    global _OK, _FAIL
    if cond:
        _OK += 1
        print("[OK]   " + name + (" -> " + detail if detail else ""))
    else:
        _FAIL += 1
        print("[FAIL] " + name + (" -> " + detail if detail else ""))


def read(p):
    return open(p, encoding="utf-8").read() if os.path.exists(p) else ""


# ----------------------------------------------------------------------
# 改动前 _lyap_batch_frac 源码快照(用 ast 从提交前备份精确提取)
# ----------------------------------------------------------------------
REF_SRC = 'def _lyap_batch_frac(system, alphas, Pmat, ic0, t_trans, t_win, h,\n                     token, mem_len):\n    """批量分数阶 Lyapunov 指数谱 (Caputo PECE + Benettin 分段重启 QR), 返回 (N, dim)\n\n    变分方程 ``D^α Φ = J(x)Φ`` 与状态 ``D^α x = f(x)`` 同阶; 二者在增广状态上推进,\n    但分两条独立的历史缓冲处理:\n\n    * **状态 x 用全记忆 PECE**——x 与 Φ 解耦, 必须精确积分(不受重启影响);\n    * **切空间 Φ 用"分段重启"Benettin**——每段从正交基 ``Q`` 出发, 段末对 ``Φ``\n      做 QR, 累加 ``log|diag(R)|`` 得到该段各方向的 LE 增量, 再把 ``Φ`` 重置为正交\n      基 ``Q`` 并清空该段 JΦ 历史, 继续下一段。\n\n    为何必须分段重启而非"每步把 Q 反馈进历史": 分数阶 PECE 是**非局部**卷积, 历史\n    里存的是真实的 ``JΦ``; 若每步把正交化后的 ``Q`` 写回历史, 会把已累积的收缩/增长\n    记忆抹掉, 使切空间伪增长(旧版在此给出 +436 之类的荒谬正值)。分段重启把"度量"\n    (QR 取 log|R|) 与"历史"解耦——段内仍用真实 ``JΦ`` 卷积, 只在段边界重置基线,\n    既保住非局部记忆的正确性, 又靠频繁重启压制混沌放大导致的数值溢出。\n\n    注意分数阶 LE 是**有限时间量**: 收缩方向的基本矩阵按代数律 ``E_α(−c·t^α)∼t^{−α}``\n    衰减, 故其 LE 随 ``T→∞`` 趋于 0 而非常数散度; 只有真正不稳定(``Re(μ^{1/α})>0``)\n    的方向才有正的渐近 LE。因此 h 越小、窗口越长结果越准, 散度约束 ``ΣLE=−div`` 仅在\n    ``T→0`` 成立, 不可直接用于校验。\n\n    参数 ``mem_len`` 在本实现中不再用于截断 x 的历史(分数阶短记忆尾差太大, 详见\n    ``pece_weight_tables`` 说明); 段长由 h 自动决定(段内时间 ≤ ~0.5, 至少 48 步),\n    以保证混沌放大下的数值稳定。\n\n    α=1 端点由 ``lyapunov_spectrum`` 的退化回填走 RK4 内核, 本函数不负责。\n    """\n    N = len(alphas)\n    dim = system.dim\n    a = np.asarray(alphas, dtype=float)\n    for av in np.unique(a):\n        F.check_alpha(av)\n    n_trans = int(round(float(t_trans) / h))\n    n_win = int(round(float(t_win) / h))\n    n_total = n_trans + n_win\n\n    Lw = n_total + 3\n    A2, B2 = F.pece_weight_tables(a, Lw - 1, h)         # (N, Lw)\n    tail = B2[:, 1][:, None]                            # (N, 1) 末项 b(1)\n\n    # 分段长度: 段内时间 <= ~0.5, 且 >=48 步, 保证混沌放大下数值稳定\n    seg_len = int(min(n_total, max(48, int(0.5 / h))))\n    seg_len = max(2, seg_len)\n\n    # ---- 状态 x: 全记忆 ----\n    x0 = np.tile(np.asarray(ic0, float), (N, 1))         # (N, dim)\n    Xh = np.empty((N, n_total + 2, dim), dtype=float)\n    Xh[:, 0, :] = np.asarray(system.f(0.0, x0, Pmat), dtype=float)\n\n    # ---- 切空间 Φ: 分段记忆 ----\n    Phih = np.empty((N, seg_len + 2, dim * dim), dtype=float)\n    Phi0 = np.tile(np.eye(dim).reshape(-1), (N, 1))      # (N, dim*dim) 初值 I\n    Qstart = Phi0.copy()\n    J0 = np.asarray(system.jacobian(0.0, x0, Pmat), dtype=float)   # (N, dim, dim)\n    Phih[:, 0, :] = np.einsum("nij,njk->nik", J0,\n                              Phi0.reshape(N, dim, dim)).reshape(N, dim * dim)\n\n    sums = np.zeros((N, dim))\n    wtime = np.zeros(N)\n    seg_start = 0\n    ovf = 1.0e150                                        # 溢出保护阈值\n\n    for ns in range(int(n_total)):                       # 生成 Z_{ns+1}\n        nsp1 = ns + 1\n        m = ns - seg_start\n\n        # ---- 状态 x 全记忆 PECE ----\n        Wa = A2[:, 1:ns + 2][:, ::-1]                    # (N, ns+1)\n        Wb = np.concatenate((np.zeros((N, 1)),\n                             B2[:, 2:ns + 2][:, ::-1]), axis=1)\n        W = Wa + Wb\n        Sx = np.matmul(W[:, None, :], Xh[:, :nsp1, :])[:, 0, :]\n        fnx = Xh[:, ns, :]\n        yp_x = x0 + Sx + tail * fnx\n        fn1p_x = np.asarray(system.f((nsp1) * h, yp_x, Pmat), dtype=float)\n        xnew = x0 + Sx + tail * fn1p_x\n        xnew = np.where(np.isfinite(xnew), xnew, x0)\n        Xh[:, nsp1, :] = np.asarray(system.f(nsp1 * h, xnew, Pmat), dtype=float)\n\n        # ---- 切空间 Φ 分段 PECE (局部距离权重) ----\n        Wa_l = A2[:, 1:m + 2][:, ::-1]\n        Wb_l = np.concatenate((np.zeros((N, 1)),\n                               B2[:, 2:m + 2][:, ::-1]), axis=1)\n        W_l = Wa_l + Wb_l\n        Sphi = np.matmul(W_l[:, None, :], Phih[:, :m + 1, :])[:, 0, :]\n        fnphi = Phih[:, m, :]\n        yp_phi = Qstart + Sphi + tail * fnphi\n        Jyp = np.asarray(system.jacobian((nsp1) * h, yp_phi, Pmat), dtype=float)\n        fn1p_phi = np.einsum("nij,njk->nik", Jyp,\n                             yp_phi.reshape(N, dim, dim)).reshape(N, dim * dim)\n        Phinew = Qstart + Sphi + tail * fn1p_phi\n        Jxn = np.asarray(system.jacobian(nsp1 * h, xnew, Pmat), dtype=float)\n        Phih[:, m + 1, :] = np.einsum("nij,njk->nik", Jxn,\n                                      Phinew.reshape(N, dim, dim)).reshape(N, dim * dim)\n\n        # ---- 段边界: QR 度量 + 重启(或溢出保护) ----\n        if m + 1 >= seg_len or nsp1 == n_total or np.max(np.abs(Phinew)) > ovf:\n            Phi_mat = Phinew.reshape(N, dim, dim)\n            d = np.empty((N, dim))\n            Q = np.empty_like(Phi_mat)\n            for i in range(N):\n                Qi, Ri = np.linalg.qr(Phi_mat[i])\n                Q[i] = Qi\n                di = np.abs(np.diag(Ri))\n                d[i] = np.where(di < 1e-300, 1e-300, di)\n            # 仅累计落在采样窗内的那一段(按比例扣除瞬态部分)\n            seg_full = (nsp1 - seg_start) * h\n            win_frac = (nsp1 - max(seg_start, n_trans)) / max(1, (nsp1 - seg_start))\n            win_frac = min(1.0, max(0.0, win_frac))\n            if nsp1 > n_trans:\n                sums += win_frac * np.log(d)\n                wtime += win_frac * seg_full\n            Qstart = Q.reshape(N, dim * dim)\n            Phih[:] = 0.0\n            Phih[:, 0, :] = np.einsum("nij,njk->nik", Jxn,\n                                      Qstart.reshape(N, dim, dim)).reshape(N, dim * dim)\n            seg_start = nsp1\n\n    wtime = np.where(wtime <= 0, 1.0, wtime)\n    le = sums / wtime[:, None]                           # (N,dim)/(N,1) 逐行归一\n    le.sort(axis=1)\n    le = le[:, ::-1]                                     # 降序, 与整数阶内核一致\n    return le'

_ns = {"np": np, "F": F, "engine": engine}
exec(REF_SRC, _ns)
ref = _ns["_lyap_batch_frac"]

EQS = ["a*z", "b*(x-y)", "c*y*(1-x*x) + p*z"]
PARAMS = {"a": 6.0, "b": 2.0, "c": 1.5, "p": 0.6}
IC = np.array([0.99, 0.99, 0.0])
H = 0.005


def mk(alpha=0.95):
    s = ODESystem(EQS, variables=["x", "y", "z"], params=dict(PARAMS),
                  orders=[alpha] * 3)
    s.orders = [alpha] * 3
    s.is_fractional = True
    s.commensurate = True
    s.alpha = alpha
    return s


print("=" * 78)
print("分数阶 LE 谱 A+B 加速回归 :", os.path.basename(base))
print("Python %s | numba=%s | LYAP_ENGINE=%s"
      % (sys.version.split()[0], _accel._have_numba(), fengine.LYAP_ENGINE))
print("=" * 78)

# ---------- 1. 静态 ----------
fen = read(os.path.join(base, "dynanasys", "fengine.py"))
acc = read(os.path.join(base, "dynanasys", "_accel.py"))
run = read(os.path.join(base, "dynanasys", "runner.py"))

check("S1 组合权重表已预计算",
      "C = A2[:, :Lw - 1] + B2[:, 1:Lw]" in fen)
check("S2 权重反序强制 copy(防止写回污染 C 表)",
      'np.array(C[:, nsp1:0:-1], order="C", copy=True)' in fen
      and 'np.array(C[:, m + 1:0:-1], order="C", copy=True)' in fen)
import ast as _ast
_le_src = ""
for _node in _ast.parse(fen).body:
    if isinstance(_node, _ast.FunctionDef) and _node.name == "_lyap_batch_frac":
        _le_src = _ast.get_source_segment(fen, _node) or ""
        break
check("S3 LE 内核旧权重构造已清除(分岔路径不动)",
      bool(_le_src)
      and "W = Wa + Wb" not in _le_src
      and "W_l = Wa_l + Wb_l" not in _le_src
      and "np.concatenate" not in _le_src
      and "system.jacobian(" not in _le_src)
check("S4 右端快通道与 numba 路由存在",
      "_make_lyap_rhs" in fen and "_lyap_numba" in fen
      and "le = _lyap_numba(" in fen)
check("S5 精确复核开关存在",
      'LYAP_ENGINE = os.environ.get("DYNANASYS_LE_ENGINE"' in fen
      and 'if LYAP_ENGINE == "numpy":' in fen)
check("S6 Numba 分数阶整循环核存在",
      "_LYAP_FRAC_KERNEL" in acc and "make_lyap_frac_kernel" in acc
      and "def _lyap_frac_traj" in acc and "prange(N)" in acc)
check("S7 运行报告标注计算引擎",
      "计算引擎" in run and "LAST_LE_INFO" in run)
check("S8 分岔图路径未被本轮改动",
      "# 分岔默认全历史" in fen or "分岔图默认禁用短记忆" in fen)

# ---------- 2. A: 与改动前实现 bitwise 逐点相同 ----------
pvals = np.linspace(5.0, 7.0, 5)
Pmat, _ = engine._param_matrix(mk(), "a", pvals)
CASES = [
    ("单点", np.array([0.95]), None, 5.0, 15.0),
    ("alpha 扫描", np.linspace(0.90, 1.0, 8), None, 5.0, 15.0),
    ("参数扫描", np.full(5, 0.95), Pmat, 5.0, 15.0),
]
A_RESULTS = []
for tag, alphas, Pm, ttr, twin in CASES:
    r = ref(mk(), alphas, Pm, IC, ttr, twin, H, None, 0)
    a = fengine._lyap_batch_frac(mk(), alphas, Pm, IC, ttr, twin, H, None, 0)
    A_RESULTS.append(a)
    check("A bitwise 等价 - " + tag, np.array_equal(r, a),
          "maxdiff=%.3g" % float(np.max(np.abs(r - a))))

# ---------- 3. B: Numba 整循环核 ----------
has_numba = bool(_accel._have_numba())
saved_engine = fengine.LYAP_ENGINE
fengine.LYAP_ENGINE = "auto"
if has_numba:
    for i, (tag, alphas, Pm, ttr, twin) in enumerate(CASES):
        b = fengine._lyap_numba(mk(), alphas, Pm, IC, ttr, twin, H)
        ok = b is not None
        check("B 核可用 - " + tag, ok, str(fengine.LAST_LE_INFO))
        if ok:
            d = float(np.max(np.abs(A_RESULTS[i] - b)))
            check("B 与 A 偏差 < 1e-6 - " + tag, d < 1e-6,
                  "maxdiff=%.3g" % d)
            check("B 结果有限 - " + tag, bool(np.all(np.isfinite(b))))
    check("实际走 numba 引擎",
          fengine.LAST_LE_INFO.get("engine") == "numba",
          str(fengine.LAST_LE_INFO))
else:
    b = fengine._lyap_numba(mk(), CASES[1][1], None, IC, 5.0, 15.0, H)
    check("无 numba 时自动回退", b is None)
    check("回退原因已标注",
          fengine.LAST_LE_INFO.get("engine") == "numpy"
          and "numba 不可用" in str(fengine.LAST_LE_INFO.get("reason", "")),
          str(fengine.LAST_LE_INFO))

# ---------- 4. 强制精确复核开关 ----------
fengine.LYAP_ENGINE = "numpy"
b = fengine._lyap_numba(mk(), CASES[0][1], None, IC, 5.0, 15.0, H)
check("强制 numpy 时 numba 路径让位", b is None)
check("强制 numpy 原因已标注",
      fengine.LAST_LE_INFO.get("engine") == "numpy"
      and "numpy" in str(fengine.LAST_LE_INFO.get("reason", "")),
      str(fengine.LAST_LE_INFO))
fengine.LYAP_ENGINE = saved_engine

# ---------- 5. 公开入口 ----------
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    p, le = engine.lyapunov_spectrum(
        mk(), "α", 0.90, 1.0, 7, tuple(IC),
        t_trans=5.0, t_win=15.0, dt=H)
check("公开入口 LE 有限", bool(np.all(np.isfinite(le))),
      "shape=%s" % (le.shape,))
check("公开入口引擎已标注",
      fengine.LAST_LE_INFO.get("engine") in ("numba", "numpy"),
      str(fengine.LAST_LE_INFO))

# ---------- 6. 可选: 大 n 偏差守护 (FULL=1, 约 3 分钟) ----------
if os.environ.get("DYNANASYS_LE_PERF_FULL") == "1" and has_numba:
    al = np.linspace(0.90, 1.0, 61)
    a = fengine._lyap_batch_frac(mk(), al, None, IC, 40.0, 120.0, H, None, 0)
    b = fengine._lyap_numba(mk(), al, None, IC, 40.0, 120.0, H)
    d = float(np.max(np.abs(a - b))) if b is not None else float("inf")
    check("FULL 大 n 偏差 < 0.06", d < 0.06, "maxdiff=%.4g" % d)

print("-" * 78)
print("结果: %d OK / %d FAIL" % (_OK, _FAIL))
sys.exit(1 if _FAIL else 0)
