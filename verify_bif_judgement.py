# -*- coding: utf-8 -*-
"""分岔判据修复的回归守护（2026-10-28）

三个已修缺陷，每个都用**可证伪的断言**盯住:

  ① 状态语义冲突: n=-1 同时表示「稳定不动点」与「截面交点不足」
     → 断言: 交点不足必须返回 INSUFFICIENT(-4) 而非 STABLE_FP(-1);
             四个特殊状态必须互不重叠;
             截面不可达时不得报「稳定不动点」(Rössler z=0 实测)。

  ② 聚类 fallback 丢簇: 交点少时退到 P[len//2:], 整簇被劈开,
     真周期 2 被判成 1
     → 断言: 合成 period-2/period-3 点云必须判出 2 / 3;
             真实 VdP(周期1) 必须判 1; Lorenz 必须判混沌(非周期数)。

  ③ 缺告警: 截面选错时无声返回错误结论
     → 断言: Rössler 平面 z=0 不可达必须被预检拦下;
             轨道逃逸(GDuffing a=0.45) 必须判 ESCAPING 而非「混沌」。

运行:  python verify_bif_judgement.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from dynanasys.parser import ODESystem
from dynanasys import bifscan, bifpoint, engine

PASS = 0
FAIL = 0
FAILURES = []


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        FAILURES.append(name)
        print(f"  [FAIL] {name}  ({detail})")


def section(t):
    print("\n" + "=" * 72)
    print(t)
    print("=" * 72)


# ======================================================================
# ① 状态语义
# ======================================================================
section("① 状态语义分离")

check("INSUFFICIENT 是独立常量（≠ STABLE_FP）",
      bifscan.INSUFFICIENT != bifscan.STABLE_FP,
      f"INSUFFICIENT={bifscan.INSUFFICIENT}, STABLE_FP={bifscan.STABLE_FP}")

check("ESCAPING 是独立常量（≠ STABLE_FP / DIVERGED）",
      bifscan.ESCAPING not in (bifscan.STABLE_FP, bifscan.DIVERGED,
                               bifscan.INSUFFICIENT),
      f"ESCAPING={bifscan.ESCAPING}")

labels = {bifscan.STABLE_FP: bifscan.label(bifscan.STABLE_FP),
          bifscan.DIVERGED: bifscan.label(bifscan.DIVERGED),
          bifscan.ESCAPING: bifscan.label(bifscan.ESCAPING),
          bifscan.INSUFFICIENT: bifscan.label(bifscan.INSUFFICIENT),
          bifscan.CHAOTIC: bifscan.label(bifscan.CHAOTIC)}
check("四个特殊状态标签互不相同",
      len(set(labels.values())) == len(labels),
      str(labels))

check("「截面交点不足」标签不再被「稳定不动点」占用",
      labels[bifscan.INSUFFICIENT] != labels[bifscan.STABLE_FP],
      labels[bifscan.INSUFFICIENT])

# 交点数不足 → 必须 INSUFFICIENT
p, m = bifscan.cluster_period(np.zeros((3, 2)), ic=[1.0, 0.0])
check("交点不足(3个) → INSUFFICIENT", p == bifscan.INSUFFICIENT, f"n={p}")
p, m = bifscan.cluster_period(np.zeros((0, 2)), ic=[1.0, 0.0])
check("零交点 → INSUFFICIENT", p == bifscan.INSUFFICIENT, f"n={p}")

# ---- 关键回归: Rössler 平面 z=0 不可达 ----
ro = ODESystem(["dx/dt = -y - z", "dy/dt = x + a*y", "dz/dt = b + z*(x - c)"],
               params={"a": 0.2, "b": 2.0, "c": 5.7})
ok, info = bifscan.check_section_reachable(
    ro, "b", 2.0, "z", 0.0, "up", ic=[1.0, 1.0, 1.0],
    t_trans=200.0, t_win=600.0, dt=0.01)
check("Rössler 平面 z=0 被预检判定为不可达", ok is False,
      f"z∈{info.get('plane_range')}")
check("不可达时给出可操作建议", "suggest" in info and "截面" in info.get("suggest", ""),
      info.get("suggest", "")[:60])

n, mm = bifscan.period_at(ro, "b", 2.0, plane_var="z", plane_val=0.0,
                          direction="up", record_var="x", ic=[1.0, 1.0, 1.0],
                          t_trans=200.0, t_win=600.0, dt=0.01)
check("Rössler z=0 不得报「稳定不动点」",
      n != bifscan.STABLE_FP, f"n={n} ({bifscan.label(n)})")
check("Rössler z=0 报「截面交点不足」",
      n == bifscan.INSUFFICIENT, f"n={n} ({bifscan.label(n)})")

# 可达截面必须通过预检
ok2, info2 = bifscan.check_section_reachable(
    ro, "b", 2.0, "y", 0.0, "up", ic=[1.0, 1.0, 1.0],
    t_trans=200.0, t_win=600.0, dt=0.01)
check("Rössler 平面 y=0 可达（预检不误报）", ok2 is True,
      f"y∈{info2.get('plane_range')}")


# ======================================================================
# ② 周期判定
# ======================================================================
section("② 周期判定（聚类丢簇修复）")


def synth(n_period, per=8, noise=1e-4, seed=0):
    """合成 period-n 庞加莱点云: n 个点, 每个被访问 per 次, 循环排列"""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=(n_period, 2)) * 3.0
    pts = []
    for k in range(per):
        for j in range(n_period):
            pts.append(base[j] + rng.normal(size=2) * noise)
    return np.asarray(pts, dtype=float)


for npd in (1, 2, 3, 4, 5):
    P = synth(npd, per=6)
    n, m = bifscan.cluster_period(P, ic=[0.0, 0.0])
    check(f"合成 period-{npd} 点云 → 判 {npd}",
          n == npd, f"n={n} method={m.get('method')} clusters={m.get('clusters')}")

# 旧实现的两个反例: 2 簇被判 1, 3 簇被判 2
pts2 = np.array([[0, 0, 0], [0.001, 0, 0], [0, 0, 0],
                  [5, 0, 0], [5.001, 0, 0], [5, 0, 0]], dtype=float)
n, m = bifscan.cluster_period(pts2, ic=[1, 0, 0])
check("旧反例·2 簇点云（真值 2）", n == 2, f"n={n} {m}")
pts3 = np.array([[0, 0, 0], [0.001, 0, 0], [3, 0, 0], [3.001, 0, 0],
                  [6, 0, 0], [6.001, 0, 0]], dtype=float)
n, m = bifscan.cluster_period(pts3, ic=[1, 0, 0])
check("旧反例·3 簇点云（真值 3）", n == 3, f"n={n} {m}")

# 真实系统
vd = ODESystem(["dx/dt = y", "dy/dt = mu*(1-x**2)*y - x"], params={"mu": 1.0})
n, m = bifscan.period_at(vd, "mu", 1.0, plane_var="y", plane_val=0.0,
                         direction="up", record_var="x", ic=[2.0, 0.0],
                         t_trans=400.0, t_win=1200.0, dt=0.01)
check("Van der Pol mu=1（真周期1）→ 判 1", n == 1,
      f"n={n} ({bifscan.label(n)}) method={m.get('method')}")

lz = ODESystem(["dx/dt = sigma*(y - x)", "dy/dt = x*(rho - z) - y",
                "dz/dt = x*y - beta*z"],
               params={"sigma": 10.0, "rho": 28.0, "beta": 8.0 / 3.0})
n, m = bifscan.period_at(lz, "rho", 28.0, plane_var="x", plane_val=0.0,
                         direction="up", record_var="y", ic=[1.0, 1.0, 1.0],
                         t_trans=200.0, t_win=600.0, dt=0.01)
check("Lorenz（混沌）→ 判混沌而非某个周期数",
      n == bifscan.CHAOTIC, f"n={n} ({bifscan.label(n)})")

# 弥散点云不得被判成某个具体周期
rng = np.random.default_rng(7)
P = rng.normal(size=(400, 2)) * 5.0
n, m = bifscan.cluster_period(P, ic=[0.0, 0.0])
check("随机弥散点云 → 判混沌", n == bifscan.CHAOTIC,
      f"n={n} ({bifscan.label(n)}) clusters={m.get('clusters')}")

# ---- 真实系统: 受迫 Duffing(自治 3D) 的响应锁定到强迫周期 → period-1 ----
# 这是"相位维污染参考尺度"的守卫:
#   dz/dt = omega 让 z 每周期走完一整圈(跨度 395.8), 若把它算进 L,
#   容差会大 4 个量级, 真 period-1 会被误判成混沌。
duf = ODESystem([
    "dx/dt = y",
    "dy/dt = -delta*y - x**3 + gamma*cos(z)",
    "dz/dt = omega",
], params={"delta": 0.2, "gamma": 0.30, "omega": 1.0})
vals, info = engine.poincare_section(duf, ic=[0.5, 0.0, 0.0], t_trans=100.0,
                                     t_win=400.0, dt=0.005, plane_var="x",
                                     plane_val=0.0, direction="up",
                                     record_var="y")
Pduf = info["pts"]
n, m = bifscan.cluster_period(Pduf, ic=[0.5, 0.0, 0.0], plane_var="x",
                              plane_val=0.0, record_var="y")
check("受迫 Duffing 锁定响应 → 判 period-1", n == 1,
      f"n={n} ({bifscan.label(n)}) method={m.get('method')} dims={m.get('dims')}")
# 解析佐证: 交点间隔应恒等于强迫周期 2*pi/omega
tt2, tr2 = engine.simulate(duf, [0.5, 0.0, 0.0], 500.0, n_points=100001,
                           dt=0.005)
xm = tr2[0]
upm = np.nonzero((xm[:-1] <= 0) & (xm[1:] > 0))[0]
if len(upm) > 5:
    d = np.diff(tt2[upm])
    per = 2 * np.pi / 1.0
    check("交点间隔 ≈ 强迫周期（响应确已锁定）",
          abs(float(np.median(d)) - per) / per < 0.01,
          f"median间隔={np.median(d):.5f} vs 2pi/w={per:.5f}")


# ======================================================================
# ③ 逃逸判据
# ======================================================================
section("③ 轨道逃逸识别")

gd = ODESystem(["dx/dt = y - a*x", "dy/dt = b*x - x**3 + c*y"],
               params={"a": 0.45, "b": 1.0, "c": 0.5})
n, m = bifscan.period_at(gd, "a", 0.45, plane_var="y", plane_val=0.0,
                         direction="up", record_var="x", ic=[1.0, 0.5],
                         t_trans=60.0, t_win=200.0, dt=0.01)
check("GDuffing a=0.45（振幅增长）→ 判轨道逃逸",
      n == bifscan.ESCAPING,
      f"n={n} ({bifscan.label(n)}) decay={m.get('decay')}")

# 有界系统绝不能被误判为逃逸
for nm, sysd, pnm, pv, ic, pl, rc, ttr, tw in (
        ("Van der Pol mu=1", vd, "mu", 1.0, [2.0, 0.0], "y", "x", 400.0, 1200.0),
        ("Lorenz", lz, "rho", 28.0, [1.0, 1.0, 1.0], "x", "y", 200.0, 600.0)):
    n, m = bifscan.period_at(sysd, pnm, pv, plane_var=pl, plane_val=0.0,
                             direction="up", record_var=rc, ic=ic,
                             t_trans=ttr, t_win=tw, dt=0.01)
    check(f"{nm} 有界 → 不得判逃逸", n != bifscan.ESCAPING,
          f"n={n} ({bifscan.label(n)}) decay={m.get('decay')}")


# ======================================================================
# ④ 端到端扫描 + 报告
# ======================================================================
section("④ 端到端扫描与报告")

scan = bifscan.scan_periods(vd, "mu", -1.0, 3.0, nsteps=20,
                             plane_var="y", plane_val=0.0, direction="up",
                             record_var="x", ic=[2.0, 0.0],
                             base=(400.0, 1200.0, 0.01), refine_passes=1)
check("VdP 扫描产出区间表", len(scan["segments"]) >= 2,
      str([(s["lo"], s["hi"], s["n"]) for s in scan["segments"]]))
mu_neg = [s for s in scan["segments"] if s["n"] == bifscan.STABLE_FP]
check("VdP mu<0 区间判为稳定不动点", len(mu_neg) >= 1,
      str([(s["lo"], s["hi"]) for s in mu_neg]))
mu_pos = [s for s in scan["segments"] if s["n"] == 1]
check("VdP mu>0 区间判为周期 1", len(mu_pos) >= 1,
      str([(s["lo"], s["hi"]) for s in mu_pos]))

txt = bifscan.format_scan_report(scan)
check("报告含【周期区间表】", "【周期区间表】" in txt, "")
check("报告含【分岔点】", "【分岔点】" in txt, "")
check("报告含截面可达性检查", "截面可达性检查" in txt, "")

# 不可达截面 → 报告必须报警
scan_bad = bifscan.scan_periods(ro, "b", 1.5, 4.5, nsteps=6,
                                plane_var="z", plane_val=0.0, direction="up",
                                record_var="x", ic=[1.0, 1.0, 1.0],
                                base=(200.0, 600.0, 0.01), refine_passes=0)
txt_bad = bifscan.format_scan_report(scan_bad)
check("不可达截面的报告给出 ⚠ 报警", "⚠ 截面不可达" in txt_bad, "")
check("不可达时所有点判为交点不足（非稳定不动点）",
      all(s["n"] == bifscan.INSUFFICIENT for s in scan_bad["segments"]),
      str([(s["n"], bifscan.label(s["n"])) for s in scan_bad["segments"]]))

# 引擎② 不应因新状态崩溃
try:
    items = bifpoint.analyze_transitions(scan_bad, ro, [1.0, 1.0, 1.0],
                                          t_trans=200.0, t_win=600.0, dt=0.01,
                                          only_sharp=False)
    check("引擎② 面对新状态不崩溃", isinstance(items, list), f"{len(items)} 项")
except Exception as exc:
    check("引擎② 面对新状态不崩溃", False, f"{type(exc).__name__}: {exc}")


# ======================================================================
print("\n" + "=" * 72)
print(f"分岔判据回归: PASS {PASS} / FAIL {FAIL}")
if FAILURES:
    print("失败项:")
    for f in FAILURES:
        print("  -", f)
print("=" * 72)
sys.exit(1 if FAIL else 0)
