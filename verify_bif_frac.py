# -*- coding: utf-8 -*-
"""方案 A 回归: 分数阶分岔全历史化 + pece_batch 同阶短记忆索引修复。

用法: python verify_bif_frac.py <版本根目录>
每个版本须在独立子进程运行, 避免 dynanasys 包缓存。

背景
----
分数阶分岔默认启用"自动短记忆"(n_total>2500 截到 2500 步)时,
Caputo 权重按 t^{-α} 幂律衰减, 截断尾差 O(L^{-α}) 会造出低 α 伪水平线
与 1e27 量级野点; 同时 pece_batch 同阶快速分支的权重索引写错成
W[:, -mem:, None] (应为 W[:, None, -mem:]), 使分数阶参数分岔直接抛
"matmul ... size 2500 is different from 1"。本回归固化这两处修复。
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
from dynanasys import engine, fengine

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


print("=" * 72)
print("方案 A 回归 (分数阶分岔全历史 + 同阶短记忆索引) :", os.path.basename(base))
print("=" * 72)

# ---------- 1. 静态 ----------
fen = read(os.path.join(base, "dynanasys", "fengine.py"))
run = read(os.path.join(base, "dynanasys", "runner.py"))
eng = read(os.path.join(base, "dynanasys", "engine.py"))

check("S1 pece_batch 同阶短记忆索引已修",
      "S = np.matmul(W[:, None, -mem:]," in fen)
check("S2 旧错误索引已清除", "W[:, -mem:, None]" not in fen)
check("S3 分岔不再自动启用短记忆",
      "mem_len = 0 if n_total <= 2500 else 2500" not in fen)
check("S4 两个分岔入口都默认全历史",
      fen.count("分岔默认全历史") >= 1
      and "分岔图默认禁用短记忆" in fen)
check("S5 runner α 分岔显式传 mem_len=0", "mem_len=0)" in run)
check("S6 engine.bifurcation 分数阶仍路由 fengine",
      "return fengine.param_bifurcation(" in eng
      and "if getattr(system, \"is_fractional\", False):" in eng)
check("S7 分岔 docstring 标注默认全历史",
      "分岔图默认全历史(0)" in fen)

# ---------- 2. 动态: 用户模型 01dufvan-b3z.dses 的内嵌等价形式 ----------
EQS = ["a*z", "b*(x-y)", "c*y*(1-x*x) + p*z"]
VARS = ["x", "y", "z"]
PARAMS = {"a": 6.0, "b": 2.0, "c": 1.5, "p": 0.6}
IC = (0.99, 0.99, 0.0)


def mk(alpha, frac):
    s = ODESystem(EQS, variables=VARS, params=dict(PARAMS),
                  orders=[alpha] * 3)
    s.orders = [alpha] * 3
    s.is_fractional = frac
    s.commensurate = True
    s.alpha = alpha
    return s


s = mk(0.95, True)
A0, A1, N = 0.86, 1.00, 14
TTR, TWIN, DT = 8.0, 16.0, 0.03          # n_total = 800, 全历史 O(n^2) 很快


def alpha_scan(**kw):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fengine.alpha_bifurcation(
            s, A0, A1, N, ic=IC, t_trans=TTR, t_win=TWIN, dt=DT,
            plane_var="z", plane_val=0.0, direction="up",
            record_var="x", **kw)


xd, yd, id_ = alpha_scan()                 # 默认: 不传 mem_len
x0, y0, i0 = alpha_scan(mem_len=0)         # 显式全历史
check("D1 默认 info.mem_len == 0", id_.get("mem_len") == 0,
      str(id_.get("mem_len")))
check("D2 默认与显式全历史逐点相同",
      np.array_equal(xd, x0) and np.array_equal(yd, y0))
check("D3 默认扫描有数据", xd.size > 0, "n=%d" % xd.size)
check("D4 无 1e6 量级野点(短记忆伪像)",
      bool(np.all(np.abs(yd) < 1e6)),
      "max|y|=%.3g" % (np.abs(yd).max() if yd.size else 0))

# 显式短记忆: α 分岔走逐分量权重分支, 只验证不抛异常
try:
    xs_, ys_, is_ = alpha_scan(mem_len=200)
    check("D5 α 分岔显式短记忆不抛异常", True,
          "mem_len=%s n=%d" % (is_.get("mem_len"), xs_.size))
except Exception as exc:
    check("D5 α 分岔显式短记忆不抛异常", False, repr(exc))


def param_scan(via, mem=None):
    kw = dict(p_start=5.0, p_end=7.0, n_steps=5, ic=IC,
              t_trans=6.0, t_win=12.0, dt=0.03,
              plane_var="z", plane_val=0.0, direction="up",
              record_var="x")
    if mem is not None:
        kw["mem_len"] = mem
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if via == "engine":
            return engine.bifurcation(s, "a", **kw)
        return fengine.param_bifurcation(s, "a", **kw)


# 这一条是索引 bug 的关键: 同阶快速分支 + mem_len>0 原会抛 matmul 维度错
for via, mem, tag in (("engine", None, "D6 参数分岔默认(经 engine 路由)"),
                      ("fengine", 200, "D7 参数分岔同阶短记忆分支")):
    try:
        pxs, pys, pi = param_scan(via, mem)
        check(tag + " 不抛异常", True,
              "n=%d mode=%s" % (pi["n_points"], pi.get("mode")))
    except Exception as exc:
        check(tag + " 不抛异常", False, repr(exc))

# ---------- 3. 整数阶路由未被破坏 ----------
s1 = mk(1.0, False)
try:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, _, ii = engine.bifurcation(
            s1, "a", 5.0, 6.0, 3, ic=IC, t_trans=2.0, t_win=4.0,
            dt=0.03, plane_var="z", plane_val=0.0, record_var="x")
    check("D8 整数阶分岔未误入 PECE", "PECE" not in str(ii.get("mode", "")),
          str(ii.get("mode")))
except Exception as exc:
    check("D8 整数阶分岔未误入 PECE", False, repr(exc))

print("-" * 72)
print("合计: %d PASS / %d FAIL" % (_OK, _FAIL))
sys.exit(1 if _FAIL else 0)
