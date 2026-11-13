# -*- coding: utf-8 -*-
"""「稳定性与分岔」页签 · 模式D(乘子追踪 Floquet) 端到端校验 (dynsys10)

真实实例化 App, 检查:
  1. 页签已改名「稳定性与分岔」, 四模式 radiobutton 存在, 切换正确;
  2. 模式D 配置收集 (区间归一化, 截面/方向/初值/dt/t_max, 非法输入拦截);
  3. 模式D 全链路: _run_lyapcoeff -> msgq 回传 figs+报告, 图挂载列表;
  4. 报告内容含周期/乘子信息。
需要显示环境, 用系统 Python 3.14 (含 tkinter)。GUI 测试须串行。
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import run_gui as G                                   # noqa: E402
import tkinter as tk                                  # noqa: E402
from dynanasys.parser import ODESystem                 # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def wait_result(app, timeout=180.0):
    got = ""
    t0 = time.time()
    while time.time() - t0 < timeout:
        app.update()
        got = app.lyc_result.get("1.0", "end").strip()
        if got:
            break
        time.sleep(0.05)
    return got


def main():
    G.messagebox.showerror = lambda *a, **k: None
    G.messagebox.showwarning = lambda *a, **k: None

    app = G.App()
    app.update_idletasks()
    app.update()

    titles = [app.nb.tab(i, "text") for i in range(app.nb.index("end"))]
    print("=== 1. 页签与四模式 ===")
    check("页签已改名「稳定性与分岔」", "稳定性与分岔" in titles,
          str([t for t in titles if "稳定" in t or "Lyap" in t]))
    if "稳定性与分岔" in titles:
        app.nb.select(titles.index("稳定性与分岔"))
        app.update()
    check("floquet 子区存在", hasattr(app, "lyc_floq_f"))
    app.lyc_mode.set("floquet")
    app._lyc_update_mode()
    app.update()
    check("按钮文字=计算乘子谱",
          app.lyc_run_btn.cget("text") == "计算乘子谱",
          app.lyc_run_btn.cget("text"))
    check("floquet 子区可见", app.lyc_floq_f.winfo_ismapped())
    check("谱子区隐藏", not app.lyc_spec_f.winfo_ismapped())
    for m, btn_txt in (("spectrum", "计算特征值谱"), ("auto", "计算 l1")):
        app.lyc_mode.set(m)
        app._lyc_update_mode()
        app.update()
        check(f"切回 {m} 按钮={btn_txt} 且 floquet 子区隐藏",
              app.lyc_run_btn.cget("text") == btn_txt
              and not app.lyc_floq_f.winfo_ismapped())
    app.lyc_mode.set("floquet")
    app._lyc_update_mode()
    app.update()

    print("=== 2. 模式D 配置收集 ===")
    app.lyc_pname_var.set("mu")
    app.lyc_floq_pa_pb_var.set("1.2,0.8")
    app.lyc_floq_n_var.set("5")
    app.lyc_floq_pv_var.set("y")
    app.lyc_floq_lvl_var.set("0")
    app.lyc_floq_dir_var.set("上行 (up)")
    app.lyc_floq_x0_var.set("2,0")
    app.lyc_floq_dt_var.set("0.01")
    app.lyc_floq_tmax_var.set("50")
    cfg = app._collect_lyapcoeff_config()
    check("配置收集成功", cfg is not None)
    if cfg:
        check("mode=floquet", cfg.get("mode") == "floquet")
        check("区间归一化 (0.8,1.2)", (cfg.get("pa"), cfg.get("pb"))
              == (0.8, 1.2), f"{cfg.get('pa')},{cfg.get('pb')}")
        check("截面/方向/dt/t_max", cfg.get("plane_var") == "y"
              and cfg.get("plane_val") == 0.0
              and cfg.get("direction") == "up"
              and cfg.get("dt") == 0.01 and cfg.get("t_max") == 50.0)
        check("初值单组解析", cfg.get("x0") == [2.0, 0.0],
              str(cfg.get("x0")))

    print("=== 3. 非法输入拦截 ===")
    app.lyc_floq_pa_pb_var.set("abc")
    check("非法区间被拦截", app._collect_lyapcoeff_config() is None)
    app.lyc_floq_pa_pb_var.set("0.8,1.2")
    app.lyc_floq_dt_var.set("-0.1")
    check("负步长被拦截", app._collect_lyapcoeff_config() is None)
    app.lyc_floq_dt_var.set("0.01")
    app.lyc_floq_x0_var.set("2,abc")
    check("非法初值被拦截", app._collect_lyapcoeff_config() is None)
    app.lyc_floq_x0_var.set("")

    print("=== 4. 模式D 全链路 (vdp mu 扫描 5 点) ===")
    VDP = ["dx/dt = y", "dy/dt = mu*(1 - x^2)*y - x"]
    sys_vdp = ODESystem(VDP, variables=["x", "y"], params={"mu": 1.0})
    cfg["x0"] = [2.0, 0.0]
    app.lyc_result.configure(state=tk.NORMAL)
    app.lyc_result.delete("1.0", tk.END)
    app.lyc_result.configure(state=tk.DISABLED)
    app._run_lyapcoeff(sys_vdp, cfg)
    got = wait_result(app)
    check("报告回显非空", got != "")
    check("报告含周期轨道标题", "周期轨道 Floquet 乘子追踪" in got)
    check("报告含截面 y = 0", "y = 0" in got)
    check("报告含稳定区间", "稳定区间" in got)
    print("  --- 报告 ---")
    for ln in got.splitlines():
        print("  | " + ln)
    n_fl = sum(1 for n, _f in getattr(app, "figs", [])
               if "乘子谱" in n)
    check("图挂载到分析结果列表", n_fl >= 1, f"{n_fl} 张")

    try:
        app.destroy()
    except Exception:
        pass

    print("\n=== 总判定 ===")
    print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
