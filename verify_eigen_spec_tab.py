# -*- coding: utf-8 -*-
"""「第一 Lyapunov 系数」页签 · 模式C(特征值谱扫描) 端到端校验 (dynsys10)

真实实例化 App, 检查:
  1. 三个模式 radiobutton 存在, 切换时按钮文字/子区可见性正确;
  2. 模式C 配置收集 (区间归一化, 非法输入拦截);
  3. 模式C 全链路: _run_lyapcoeff -> msgq 回传 figs+报告, 图挂载列表;
  4. 报告内容含 Hopf 事件。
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

SUPER = ["dx/dt = mu*x - y - x*(x^2+y^2)",
         "dy/dt = x + mu*y - y*(x^2+y^2)"]             # μ=0 Hopf

FAIL = []


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}"
          + (f"  {detail}" if detail else ""))
    if not cond:
        FAIL.append(name)


def drain(app, kind="lyapcoeff", timeout=120.0):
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
    # 非法输入用例会触发 messagebox, 替换掉防止阻塞自动化
    G.messagebox.showerror = lambda *a, **k: None
    G.messagebox.showwarning = lambda *a, **k: None

    app = G.App()
    app.update_idletasks()
    app.update()

    # 选中「第一 Lyapunov 系数」页签, 否则子区未映射, winfo_ismapped 恒 False
    titles = [app.nb.tab(i, "text") for i in range(app.nb.index("end"))]
    _tab = "稳定性与分岔" if "稳定性与分岔" in titles else "第一 Lyapunov 系数"
    if _tab in titles:
        app.nb.select(titles.index(_tab))
        app.update()

    print("=== 1. 三模式 radiobutton 与按钮文字 ===")
    check("lyc_mode 存在", hasattr(app, "lyc_mode"))
    check("特征值谱子区存在", hasattr(app, "lyc_spec_f"))
    app.lyc_mode.set("spectrum")
    app._lyc_update_mode()
    app.update()
    check("按钮文字=计算特征值谱",
          app.lyc_run_btn.cget("text") == "计算特征值谱",
          app.lyc_run_btn.cget("text"))
    check("谱子区可见", app.lyc_spec_f.winfo_ismapped())
    check("自动定位子区隐藏", not app.lyc_auto_f.winfo_ismapped())
    app.lyc_mode.set("auto")
    app._lyc_update_mode()
    app.update()
    check("切回 auto 按钮文字=计算 l1",
          app.lyc_run_btn.cget("text") == "计算 l1")
    check("切回 auto 谱子区隐藏", not app.lyc_spec_f.winfo_ismapped())

    print("=== 2. 模式C 配置收集 ===")
    app.lyc_mode.set("spectrum")
    app._lyc_update_mode()
    app.lyc_pname_var.set("mu")
    app.lyc_spec_pa_pb_var.set("1,-1")
    app.lyc_spec_n_var.set("100")
    cfg = app._collect_lyapcoeff_config()
    check("配置收集成功", cfg is not None, str(cfg))
    if cfg:
        check("mode=spectrum", cfg.get("mode") == "spectrum")
        check("区间归一化为升序", (cfg.get("pa"), cfg.get("pb")) == (-1.0, 1.0),
              f"{cfg.get('pa')},{cfg.get('pb')}")
        check("步数=100", cfg.get("n") == 100)

    print("=== 3. 非法输入拦截 ===")
    app.lyc_spec_pa_pb_var.set("abc")
    check("非法区间被拦截", app._collect_lyapcoeff_config() is None)
    app.lyc_spec_pa_pb_var.set("-1,1")
    app.lyc_spec_n_var.set("1")
    check("步数<2 被拦截", app._collect_lyapcoeff_config() is None)
    app.lyc_spec_n_var.set("100")
    app.lyc_spec_xg_var.set("0,0; abc")
    check("非法初值被拦截", app._collect_lyapcoeff_config() is None)
    app.lyc_spec_xg_var.set("")

    print("=== 3b. 初值与样式收集 ===")
    app.lyc_spec_xg_var.set("0,0; 3,3,10")
    app.lyc_spec_colors[0].set("红")
    app.lyc_spec_lss[1].set("点划线")
    cfg2 = app._collect_lyapcoeff_config()
    check("x_guesses 解析为两组", cfg2 and cfg2.get("x_guesses") ==
          [[0.0, 0.0], [3.0, 3.0, 10.0]],
          str(cfg2.get("x_guesses") if cfg2 else None))
    check("样式: λ1=红/λ2=点划线/λ3=默认",
          cfg2 and cfg2["series_styles"][0]["color"] == "red"
          and cfg2["series_styles"][1]["ls"] == "-."
          and cfg2["series_styles"][2]["color"] is None
          and cfg2["series_styles"][2]["ls"] is None,
          str(cfg2.get("series_styles") if cfg2 else None))
    app.lyc_spec_xg_var.set("")
    app.lyc_spec_colors[0].set("默认")
    app.lyc_spec_lss[1].set("默认")

    print("=== 4. 模式C 全链路 (超临界 Hopf 标准形) ===")
    sys_super = ODESystem(SUPER, variables=["x", "y"], params={"mu": -1.0})
    app._run_lyapcoeff(sys_super, cfg)
    # 不从 msgq 偷消息: 泵事件循环, 让 App 自己的队列处理器完成回显+挂图
    got_txt = ""
    t0 = time.time()
    while time.time() - t0 < 120.0:
        app.update()
        got_txt = app.lyc_result.get("1.0", "end").strip()
        if got_txt:
            break
        time.sleep(0.05)
    check("结果框回显非空(App 队列处理)", got_txt != "")
    check("报告含 Hopf 事件", "Hopf" in got_txt)
    check("报告含参数范围", "mu" in got_txt)
    print("  --- 报告 ---")
    for ln in got_txt.splitlines():
        print("  | " + ln)
    n_spec = sum(1 for n, _f in getattr(app, "figs", [])
                 if "特征值谱" in n)
    check("图挂载到分析结果列表", n_spec >= 1, f"{n_spec} 张")

    print("=== 5. 手动初值全链路 (Lorenz, 只追 2 支) ===")
    LOR = ["dx/dt = sigma*(y - x)",
           "dy/dt = x*(rho - z) - y",
           "dz/dt = x*y - beta*z"]
    sys_lor = ODESystem(LOR, variables=["x", "y", "z"],
                        params={"sigma": 10.0, "rho": 28.0,
                                "beta": 8.0 / 3.0})
    cfg3 = dict(cfg)
    cfg3["pname"] = "rho"
    cfg3["pa"], cfg3["pb"], cfg3["n"] = 1.5, 30.0, 100
    cfg3["x_guesses"] = [[0.0, 0.0, 0.0], [3.0, 3.0, 10.0]]
    app.lyc_result.configure(state=tk.NORMAL)
    app.lyc_result.delete("1.0", tk.END)
    app.lyc_result.configure(state=tk.DISABLED)
    app._run_lyapcoeff(sys_lor, cfg3)
    got3 = ""
    t0 = time.time()
    while time.time() - t0 < 120.0:
        app.update()
        got3 = app.lyc_result.get("1.0", "end").strip()
        if got3:
            break
        time.sleep(0.05)
    check("手动模式报告回显", "手动指定 2 支" in got3)
    print("  --- 报告首 4 行 ---")
    for ln in got3.splitlines()[:4]:
        print("  | " + ln)

    try:
        app.destroy()
    except Exception:
        pass

    print("\n=== 总判定 ===")
    print("ALL PASS" if not FAIL else f"FAILED: {FAIL}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
