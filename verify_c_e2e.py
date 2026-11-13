# -*- coding: utf-8 -*-
"""Task C 端到端回归: 验证 GUI/批量入口确实能走到分数阶 LE 内核。

用法: python tmp_verify_c_e2e.py <版本根目录>
每个版本须在独立子进程运行, 避免 dynanasys 包缓存。
"""
import os
import sys

base = (os.path.abspath(sys.argv[1]) if len(sys.argv) > 1
        else os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, base)
os.chdir(base)

import numpy as np
from dynanasys.parser import ODESystem
from dynanasys import engine, fengine, runner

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
print("Task C 端到端 (GUI/批量入口) :", os.path.basename(base))
print("=" * 72)

# ---------- 1. 静态: 入口无守卫 ----------
GUARD = "Lyapunov 指数按约定只在 α=1 时给出"
gui = read(os.path.join(base, "run_gui.py"))
gb = read(os.path.join(base, "dynanasys", "gui_basic.py"))
run_t = read(os.path.join(base, "dynanasys", "runner.py"))
eng_t = read(os.path.join(base, "dynanasys", "engine.py"))
fen_t = read(os.path.join(base, "dynanasys", "fengine.py"))

check("run_gui.py 无分数阶 LE 拒绝弹窗", GUARD not in gui)
check("gui_basic.py 无分数阶 LE 拒绝弹窗", GUARD not in gb)
check("run_gui.py 定点 LE 仍走统一入口",
      "engine.lyapunov_spectrum(" in gui or "engine.lyapunov_spectrum(" in gb)
check("runner.py 含分数阶 LE 实际分支",
      "[Lyapunov 谱] 分数阶: 在 Caputo PECE" in run_t)
check("runner.py 不再跳过分数阶",
      "当前为分数阶系统(α<1), 已跳过" not in run_t)
check("engine.lyapunov_spectrum 有 fengine 路由",
      "if getattr(system, \"is_fractional\", False):" in eng_t
      and "return fengine.lyapunov_spectrum(" in eng_t)
check("engine.lyapunov_convergence 分数阶禁用 Liouville",
      "is_frac = bool(getattr(system, \"is_fractional\", False))" in eng_t
      and "average_divergence 走整数阶 RK4 轨迹" in eng_t)
check("fengine 含 3 个分数阶 LE 函数",
      all(x in fen_t for x in ("def lyapunov_spectrum(", "def _lyap_row_integer(",
                               "def _lyap_batch_frac(")))

# ---------- 2. 动态: 批量报告路径 (run_all) ----------
s = ODESystem(["x", "2*y", "3*z"], variables=["x", "y", "z"],
              params={}, orders=[0.95] * 3)
s.orders = [0.95] * 3
s.is_fractional = True
s.commensurate = True
s.alpha = 0.95

cfg = runner.AnalysisConfig(
    ic_list=[[1.0, 1.0, 1.0]],
    t_end=2.0, n_points=200,
    do_time=False, do_phase2d=False, do_phase3d=False,
    do_lyapunov=True, le_param="", le_start=0.8, le_end=1.0, le_steps=3,
    le_t_trans=0.5, le_t_win=1.5, le_dt=0.01,
    save=False, outdir="figs")
try:
    out = runner.run_all(
        s, cfg, log=lambda *a, **k: None, return_data=True)
    figs, report, saved = out[0], out[1], out[2]
    data = out[3] if len(out) > 3 else None
    rep = "\n".join(str(x) for x in report)
    check("run_all 报告确实执行分数阶 LE",
          "[Lyapunov 谱] 分数阶:" in rep, rep.split("\n")[0][:60] if rep else "")
    le_lines = [l for l in rep.split("\n") if "Lyapunov" in l]
    check("run_all LE 项未跳过/未失败",
          ("当前为分数阶系统(α<1), 已跳过" not in rep)
          and ("[Lyapunov 谱] 失败" not in rep)
          and ("[Lyapunov 谱] 系统没有可调参数" not in rep),
          str(le_lines[:2])[:120])
    lyap = data.get("lyapunov") if isinstance(data, dict) else None
    check("run_all 返回 lyapunov 数据", lyap is not None)
    if lyap is not None:
        pvals, le, pname = lyap
        le = np.asarray(le, dtype=float)
        check("分数阶 LE 数值有限且无 +436 伪像",
              bool(np.all(np.isfinite(le))) and float(np.max(np.abs(le))) < 20,
              "max|LE|=%.4f shape=%s" % (float(np.max(np.abs(le))), le.shape))
except Exception as exc:
    check("run_all 批量路径无异常", False, repr(exc))

# ---------- 3. 动态: 收敛检验分数阶标注 ----------
try:
    conv = engine.lyapunov_convergence(
        s, [1.0, 1.5], ic=[1.0, 1.0, 1.0], t_trans=0.3, dt=0.01)
    check("收敛检验返回 2 个记录", len(conv) == 2, str(len(conv)))
    oknan = all(rec["avg_div"] != rec["avg_div"]
                and rec["liouville_err"] != rec["liouville_err"]
                for rec in conv)
    check("分数阶收敛检验 Liouville 列已置 nan", oknan)
    okle = all(rec["le"] is not None and np.all(np.isfinite(rec["le"]))
               for rec in conv)
    check("分数阶收敛检验 LE 谱有效", okle)
except Exception as exc:
    check("收敛检验无异常", False, repr(exc))

print("-" * 72)
print("结果: %d OK / %d FAIL" % (_OK, _FAIL))
sys.exit(0 if _FAIL == 0 else 1)
