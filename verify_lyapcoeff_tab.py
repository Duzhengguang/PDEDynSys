# -*- coding: utf-8 -*-
"""「稳定性与分岔」页签 · 页签级端到端校验（八版通用）

真实实例化 App, 检查:
  1. 页签存在且插在「复杂性分析」之后、「余维分岔」之前;
  2. 模式A(自动定位) 的配置收集与计算全链路;
  3. 模式B(手动给点) 同上;
  4. 非法输入拦截;
  5. 结果经 msgq 回传且报告判定正确(超临界/亚临界)。

自适应两种架构:
  * 单文件版 (dynsys10/11/12/13): App._collect_lyapcoeff_config / _run_lyapcoeff
  * 面板版   (dynsys50/60/70/80): App.lyc = LyapcoeffPanel, 用
    collect_config / _run / set_result
需要显示环境, 用系统 Python 3.14 (含 tkinter)。
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import run_gui as G                                   # noqa: E402
from dynanasys.parser import ODESystem                 # noqa: E402

SUPER = ["dx/dt = mu*x - y - x*(x^2+y^2)",
         "dy/dt = x + mu*y - y*(x^2+y^2)"]             # μ=0 Hopf, l1<0
SUB = ["dx/dt = mu*x - y + x*(x^2+y^2)",
       "dy/dt = x + mu*y + y*(x^2+y^2)"]               # μ=0 Hopf, l1>0

FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def drain(app, kind="lyapcoeff", timeout=90.0):
    """从 msgq 里取指定 kind 的消息"""
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            msg = app.msgq.get_nowait()
        except Exception:
            app.update()
            time.sleep(0.05)
            continue
        if msg and msg[0] == kind:
            return msg
        if msg and msg[0] == "progress":
            continue
    return None


def main():
    app = G.App()
    app.update_idletasks()
    app.update()

    # ---- 自适应: 单文件版 / 面板版 ----
    single = hasattr(app, "_run_lyapcoeff")
    panel = None if single else getattr(app, "lyc", None)
    if not single and panel is None:
        print("[FAIL] 既非单文件版, 也找不到 lyc 面板")
        return 1
    print(f"  架构: {'单文件版(App 方法)' if single else '面板版(LyapcoeffPanel)'}")

    collect = (app._collect_lyapcoeff_config if single
               else panel.collect_config)
    run_fn = app._run_lyapcoeff if single else panel._run
    set_res = app._set_lyapcoeff_result if single else panel.set_result
    result_w = app.lyc_result if single else panel.lyc_result
    mode_var = app.lyc_mode if single else panel.lyc_mode
    method_var = app.lyc_method_var if single else panel.lyc_method_var
    upd_mode = app._lyc_update_mode if single else panel._update_mode

    print("=== 1. 页签位置 ===")
    titles = [app.nb.tab(i, "text") for i in range(app.nb.index("end"))]
    print(f"  页签: {titles}")
    check("存在「稳定性与分岔」页签", "稳定性与分岔" in titles)
    if "稳定性与分岔" in titles:
        i_cx = titles.index("复杂性分析")
        i_lc = titles.index("稳定性与分岔")
        check("插在「复杂性分析」之后", i_lc == i_cx + 1,
              f"复杂性分析={i_cx}, 新页={i_lc}")
        if "余维分岔" in titles:
            i_cd = titles.index("余维分岔")
            check("在「余维分岔」之前", i_lc < i_cd, f"余维分岔={i_cd}")
        app.nb.select(i_lc)
        app.update()

    print("=== 2. 模式A 自动定位 (超临界系统) ===")
    mode_var.set("auto")
    upd_mode()
    app.lyc_pname_var.set("mu")
    method_var.set("sympy 解析 (优先)")
    app.lyc_pa_pb_var.set("-0.2,0.2")
    app.lyc_xguess_var.set("0,0")
    cfg = collect()
    check("配置收集成功", cfg is not None, str(cfg))
    if cfg:
        check("mode=auto", cfg.get("mode") == "auto")
        check("method=sympy", cfg.get("method") == "sympy")
        check("区间归一化", (cfg.get("pa"), cfg.get("pb")) == (-0.2, 0.2),
              f"{cfg.get('pa')},{cfg.get('pb')}")
        sys_super = ODESystem(SUPER, variables=["x", "y"], params={"mu": 0.0})
        run_fn(sys_super, cfg)
        msg = drain(app)
        check("msgq 收到 lyapcoeff 结果", msg is not None)
        if msg:
            txt = msg[2]
            print("  --- 报告 ---")
            for ln in txt.splitlines():
                print("  | " + ln)
            check("定位到 Hopf", "Hopf" in txt and "非 Hopf" not in txt)
            verdict = [ln for ln in txt.splitlines() if ln.startswith("判定:")]
            check("判定超临界",
                  bool(verdict) and "超临界" in verdict[0]
                  and "亚临界" not in verdict[0],
                  verdict[0] if verdict else "无判定行")
            check("l1<0", "l1 = -" in txt)
            check("报告含导数算法", "导数算法" in txt)
            set_res(txt)
            got = result_w.get("1.0", "end").strip()
            check("结果框回显一致", got.startswith("=" * 10))

    print("=== 3. 模式B 手动给点 (亚临界系统) ===")
    mode_var.set("manual")
    upd_mode()
    app.lyc_pname_var.set("mu")
    method_var.set("sympy 解析 (优先)")
    app.lyc_pval_var.set("0.0")
    app.lyc_x0_var.set("0,0")
    cfg2 = collect()
    check("配置收集成功", cfg2 is not None, str(cfg2))
    if cfg2:
        check("mode=manual", cfg2.get("mode") == "manual")
        check("pval=0.0", cfg2.get("pval") == 0.0)
        sys_sub = ODESystem(SUB, variables=["x", "y"], params={"mu": 0.0})
        run_fn(sys_sub, cfg2)
        msg = drain(app)
        check("msgq 收到 lyapcoeff 结果", msg is not None)
        if msg:
            txt = msg[2]
            print("  --- 报告 ---")
            for ln in txt.splitlines():
                print("  | " + ln)
            check("判定亚临界",
                  any(ln.startswith("判定:") and "亚临界" in ln
                      for ln in txt.splitlines()))
            check("l1>0", "l1 = +" in txt)

    print("=== 4. 非法输入拦截 ===")
    app.lyc_pname_var.set("")
    check("空参数名被拦截", collect() is None)
    app.lyc_pname_var.set("mu")
    app.lyc_pval_var.set("abc")
    mode_var.set("manual")
    upd_mode()
    check("非法参数值被拦截", collect() is None)

    try:
        app.destroy()
    except Exception:
        pass

    print("\n=== 总判定 ===")
    print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
