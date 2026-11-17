# -*- coding: utf-8 -*-
"""回归守护: pece_batch 组合权重(C=A+B移位)优化 bitwise 等价 + 加速实测。

参考实现 ref_pece_batch = 改动前 fengine.pece_batch 的逐字快照(同阶路径用
原 3 次分配构造 W: A2[:,1:ns+2][:,::-1] / concatenate / Wa+Wb)。权重表
pece_weight_tables 本次未改, 参考实现直接复用 dynanasys.fractional.F。

要求:
  * 同阶路径: 新旧逐点 maxdiff == 0 (bitwise 等价), 覆盖 N=1/2/8/21,
    dim=2/3, mem=0 与 mem>0, 有无 on_step 回调, 以及 ns=0/N=1 边界。
  * 非同阶路径(per_eq=True, 本次未改): 新旧一致, 守护未回归。
  * 加速实测: 中口径下报新旧耗时比(仅报告, 不作断言)。

运行(系统 Python 3.14.4):  python verify_pece_bw.py
"""
import sys, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)  # 各版脚本放各自仓库根目录, 自动导入本版 dynanasys
from dynanasys.parser import ODESystem
from dynanasys import fengine as new_fe
from dynanasys import fractional as F


# ---------------- 改动前的参考实现(逐字快照) ----------------
def ref_pece_batch(rhs, y0, alphas, h, n_steps, token=None, on_step=None,
                   progress_label="PECE", mem_len=0):
    Y0 = np.atleast_2d(np.asarray(y0, dtype=float))
    N, dim = Y0.shape
    av = np.asarray(alphas, dtype=float)
    if av.ndim == 1:
        av = np.broadcast_to(av[:, None], (N, dim))
    if av.shape != (N, dim):
        raise ValueError(f"阶数形状 {av.shape} 与 (N,dim)=({N},{dim}) 不符")
    for a in np.unique(av):
        F.check_alpha(a)
    per_eq = bool(np.ptp(av) > 1e-12)

    L = int(n_steps) + 3
    if per_eq:
        A_tab, B_tab = F.pece_weight_tables(av.ravel(), L - 1, h)
        A3 = A_tab.reshape(N, dim, L).transpose(0, 2, 1)
        B3 = B_tab.reshape(N, dim, L).transpose(0, 2, 1)
        tail = B3[:, 1, :]
    else:
        A2, B2 = F.pece_weight_tables(av[:, 0], L - 1, h)
        A3, B3 = A2, B2
        tail = B2[:, 1][:, None]

    Fh = np.empty((N, n_steps + 2, dim), dtype=float)
    Yout = np.empty((n_steps + 1, N, dim), dtype=float)
    Y = Y0.copy()
    Yout[0] = Y0
    Fh[:, 0, :] = np.asarray(rhs(0.0, Y), dtype=float)

    Wb_head = np.zeros((N, 1, dim)) if per_eq else np.zeros((N, 1))
    for ns in range(int(n_steps)):
        nsp1 = ns + 1
        mem = int(mem_len) if (mem_len and mem_len > 0) else 0
        if per_eq:
            Wa = A3[:, 1:ns + 2, :][:, ::-1, :]
            Wb = np.concatenate(
                (Wb_head, B3[:, 2:ns + 2, :][:, ::-1, :]), axis=1)
            W = Wa + Wb
            if mem and nsp1 > mem:
                S = np.einsum("nld,nld->nd", W[:, -mem:, :],
                              Fh[:, nsp1 - mem:nsp1, :])
            else:
                S = np.einsum("nld,nld->nd", W, Fh[:, :nsp1, :])
        else:
            Wa = A2[:, 1:ns + 2][:, ::-1]
            Wb = np.concatenate(
                (np.zeros((N, 1)), B2[:, 2:ns + 2][:, ::-1]), axis=1)
            W = Wa + Wb
            if mem and nsp1 > mem:
                S = np.matmul(W[:, None, -mem:],
                              Fh[:, nsp1 - mem:nsp1, :])[:, 0, :]
            else:
                S = np.matmul(W[:, None, :], Fh[:, :nsp1, :])[:, 0, :]

        fn = Fh[:, ns, :]
        yp = Y0 + S + tail * fn
        fn1p = np.asarray(rhs((ns + 1) * h, yp), dtype=float)
        Ynew = Y0 + S + tail * fn1p
        if not np.all(np.isfinite(Ynew)):
            Ynew = np.where(np.isfinite(Ynew), Ynew, 0.0)
        Yout[ns + 1] = Ynew
        Fh[:, ns + 1, :] = np.asarray(rhs((ns + 1) * h, Ynew), dtype=float)
        Y = Ynew
        if on_step is not None:
            on_step(ns, Yout[ns], Ynew)
        if token is not None and ns % 200 == 0:
            token.check()
            token.report((ns + 1) / max(n_steps, 1), progress_label)
    return Yout


# ---------------- 测试系统 ----------------
vdp = ODESystem(["D^0.9 x = y", "D^0.9 y = 1.0*(1.0 - x**2)*y - x"],
                ["x", "y"], params={})
sys3 = ODESystem(["D^0.95 x = a*z", "D^0.95 y = b*(x-y)",
                  "D^0.95 z = c*y*(1-x*x) + p*z"],
                 ["x", "y", "z"],
                 params={"a": 6.0, "b": 2.0, "c": 1.5, "p": 0.5})


def rhs_factory(system):
    def rhs(t, Y):
        return system.f(t, Y, None)
    return rhs


fails = []


def check(name, cond, detail=""):
    tag = "OK  " if cond else "FAIL"
    print(f"[{tag}] {name}" + (f"  {detail}" if detail else ""))
    if not cond:
        fails.append(name)


def run_pair(impl_new, impl_old, system, N, h, n, mem, with_cb, seed=7):
    rng = np.random.default_rng(seed)
    Y0 = rng.uniform(-1.2, 1.2, size=(N, system.dim))
    av = np.full(N, system.orders[0])
    rhs = rhs_factory(system)
    kw = {"on_step": (lambda ns, p, q: None)} if with_cb else {}
    Yn = impl_new(rhs, Y0.copy(), av.copy(), h, n, mem_len=mem, **kw)
    Yo = impl_old(rhs, Y0.copy(), av.copy(), h, n, mem_len=mem, **kw)
    return Yn, Yo


print("=" * 64)
print("pece_batch 组合权重优化 — bitwise 等价回归")
print("=" * 64)

cases = [
    ("vdp N=1 mem=0",      vdp, 1,  0.02, 120, 0,   False),
    ("vdp N=2 mem=0",      vdp, 2,  0.02, 120, 0,   False),
    ("vdp N=8 mem=0",      vdp, 8,  0.02, 120, 0,   True),
    ("vdp N=21 mem=0",     vdp, 21, 0.015, 160, 0,  False),
    ("vdp N=8 mem=30",     vdp, 8,  0.02, 200, 30,  False),
    ("vdp N=21 mem=50",    vdp, 21, 0.02, 220, 50,  True),
    ("sys3 N=8 mem=0",     sys3, 8,  0.01, 140, 0,   False),
    ("sys3 N=16 mem=40",   sys3, 16, 0.01, 180, 40,  False),
    ("vdp N=1 mem=0 n=1",  vdp, 1,  0.02, 1,   0,   False),
    ("vdp N=1 mem=0 n=2",  vdp, 1,  0.02, 2,   0,   False),
]
for name, system, N, h, n, mem, cb in cases:
    Yn, Yo = run_pair(new_fe.pece_batch, ref_pece_batch,
                      system, N, h, n, mem, cb)
    d = float(np.max(np.abs(Yn - Yo)))
    check(name, np.array_equal(Yn, Yo), f"maxdiff={d:.3e}  shape={Yn.shape}")

# ---- 非同阶路径(本次未改): 新旧一致 ----
print("-" * 64)
rng = np.random.default_rng(11)
N, dim = 6, 2
Y0 = rng.uniform(-1, 1, size=(N, dim))
av2 = np.tile(np.array([0.9, 0.8]), (N, 1))
rhs = rhs_factory(vdp)
Yn = new_fe.pece_batch(rhs, Y0.copy(), av2.copy(), 0.02, 100)
Yo = ref_pece_batch(rhs, Y0.copy(), av2.copy(), 0.02, 100)
d = float(np.max(np.abs(Yn - Yo)))
check("非同阶(per_eq) 守护", np.array_equal(Yn, Yo), f"maxdiff={d:.3e}")

# ---- 加速实测(仅报告) ----
print("-" * 64)
system, N, h, n = sys3, 21, 0.01, 260
rng = np.random.default_rng(3)
Y0 = rng.uniform(-1, 1, size=(N, system.dim))
av = np.full(N, system.orders[0])
rhs = rhs_factory(system)
t0 = time.perf_counter(); new_fe.pece_batch(rhs, Y0.copy(), av, h, n); t_new = time.perf_counter() - t0
t0 = time.perf_counter(); ref_pece_batch(rhs, Y0.copy(), av, h, n); t_old = time.perf_counter() - t0
print(f"[INFO] 加速实测 N={N} dim={system.dim} n={n}: "
      f"旧 {t_old:.2f}s -> 新 {t_new:.2f}s  ({t_old/t_new:.2f}x)")

print("=" * 64)
if fails:
    print("PECE_BW_FAIL:", ", ".join(fails))
    sys.exit(1)
print("PECE_BW_PASS")
