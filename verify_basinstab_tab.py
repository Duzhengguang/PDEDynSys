# -*- coding: utf-8 -*-
"""「稳定性与分岔」页签 · 模式E(盆地测度扫描 S_B) 端到端校验 (dynsys10)

真实实例化 App, 检查:
  1. 五模式 radiobutton 存在, 切换与按钮文字正确;
  2. 模式E 配置收集 (区间归一化, 采样盒/各维范围/平面变量/时长/窗口, 非法拦截);
  3. 模式E 全链路: _run_lyapcoeff -> msgq 回传 figs+报告, 图挂载列表;
  4. 报告内容含 S_B 表/事件/口径注记。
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


def wait_result(app, timeout=300.0):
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
    print("=== 1. 页签与五模式 ===")
    check("页签「稳定性与分岔」存在", "稳定性与分岔" in titles)
    if "稳定性与分岔" in titles:
        app.nb.select(titles.index("稳定性与分岔"))
        app.update()
    check("盆地测度子区存在", hasattr(app, "lyc_bs_f"))
    app.lyc_mode.set("basinstab")
    app._lyc_update_mode()
    app.update()
    check("按钮文字=计算盆地测度",
          app.lyc_run_btn.cget("text") == "计算盆地测度",
          app.lyc_run_btn.cget("text"))
    check("盆地测度子区可见", app.lyc_bs_f.winfo_ismapped())
    check("floquet 子区隐藏", not app.lyc_floq_f.winfo_ismapped())
    for m, btn_txt in (("floquet", "计算乘子谱"),
                       ("spectrum", "计算特征值谱"), ("auto", "计算 l1")):
        app.lyc_mode.set(m)
        app._lyc_update_mode()
        app.update()
        check(f"切回 {m} 按钮={btn_txt} 且盆地子区隐藏",
              app.lyc_run_btn.cget("text") == btn_txt
              and not app.lyc_bs_f.winfo_ismapped())
    app.lyc_mode.set("basinstab")
    app._lyc_update_mode()
    app.update()

    print("=== 2. 模式E 配置收集 ===")
    app.lyc_pname_var.set("a")
    app.lyc_bs_pa_pb_var.set("3.6,2.0")
    app.lyc_bs_n_var.set("5")
    app.lyc_bs_ns_var.set("40")
    app.lyc_bs_seed_var.set("1")
    app.lyc_bs_box_var.set("2,-2")
    app.lyc_bs_dims_var.set("")
    app.lyc_bs_plane_var.set("")
    app.lyc_bs_dt_var.set("0.01")
    app.lyc_bs_ttrans_var.set("5")
    app.lyc_bs_tend_var.set("20")
    app.lyc_bs_win_var.set("500")
    app.lyc_bs_wstride_var.set("4")
    app.lyc_bs_classify_var.set(True)
    cfg = app._collect_lyapcoeff_config()
    check("配置收集成功", cfg is not None)
    if cfg:
        check("mode=basinstab", cfg.get("mode") == "basinstab")
        check("区间归一化 (2.0,3.6)", (cfg.get("pa"), cfg.get("pb"))
              == (2.0, 3.6), f"{cfg.get('pa')},{cfg.get('pb')}")
        check("样本数/种子/点数", (cfg.get("n"), cfg.get("n_samples"),
                                   cfg.get("seed")) == (5, 40, 1))
        check("采样盒自动上下界排序", cfg.get("box") == [(-2.0, 2.0)] * 3,
              str(cfg.get("box")))
        check("平面变量默认 (0,1)", cfg.get("plane_vars") == (0, 1))
        check("时长/窗口", cfg.get("dt") == 0.01 and cfg.get("t_trans") == 5.0
              and cfg.get("t_end") == 20.0 and cfg.get("window_len") == 500
              and cfg.get("window_stride") == 4)

    print("=== 3. 非法输入拦截 ===")
    app.lyc_bs_pa_pb_var.set("abc")
    check("非法区间被拦截", app._collect_lyapcoeff_config() is None)
    app.lyc_bs_pa_pb_var.set("2,3.6")
    app.lyc_bs_n_var.set("1")
    check("参数点数<2 被拦截", app._collect_lyapcoeff_config() is None)
    app.lyc_bs_n_var.set("5")
    app.lyc_bs_dims_var.set("1,2,3")
    check("各维范围个数不符被拦截", app._collect_lyapcoeff_config() is None)
    app.lyc_bs_dims_var.set("-2,2,-2,2,-2,2")
    cfg = app._collect_lyapcoeff_config()
    check("各维范围 6 个数字通过", cfg is not None
          and cfg.get("box") == [(-2.0, 2.0)] * 3, str(cfg and cfg.get("box")))

    print("=== 4. 模式E 全链路 (Gen3D Sprott-B, 5 点 x 40 样本) ===")
    SB = ["dx/dt = a*y*z", "dy/dt = b*(x-y) + c*x*z", "dz/dt = d*(1-x*y) + p*z"]
    sys_sb = ODESystem(SB, variables=["x", "y", "z"],
                       params={"a": 2.8, "b": 1.75, "c": 3.0, "d": 1.4,
                               "p": 0.7})
    app.lyc_result.configure(state=tk.NORMAL)
    app.lyc_result.delete("1.0", tk.END)
    app.lyc_result.configure(state=tk.DISABLED)
    app._run_lyapcoeff(sys_sb, cfg)
    got = wait_result(app)
    check("报告回显非空", got != "")
    check("报告含盆地测度标题", "[盆地测度扫描]" in got)
    check("报告含 S_B(a)", "S_B(a)" in got)
    check("报告含发散列口径注记", "divergent" in got and "注:" in got)
    check("报告含事件段", "事件" in got)
    print("  --- 报告(前 12 行) ---")
    for ln in got.splitlines()[:12]:
        print("  | " + ln)
    n_bs = sum(1 for n, _f in getattr(app, "figs", []) if "盆地测度" in n)
    check("图挂载到分析结果列表", n_bs >= 1, f"{n_bs} 张")

    try:
        app.destroy()
    except Exception:
        pass

    print("\n=== 总判定 ===")
    print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
