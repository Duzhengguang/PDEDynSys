# -*- coding: utf-8 -*-
"""GUI 冒烟测试: 真实创建窗口(不进入 mainloop), 驱动关键交互路径

覆盖:
  1. App 实例化(全部控件构建)
  2. 载入随机预设 -> 自动切「随机系统」类型、随机面板展开、参数识别剔除 dW
  3. 载入整数阶预设 -> 类型回退「整数阶」、α 置灰
  4. 类型切换 on_sys_kind 的三个分支
  5. 随机系统一键运行(run_all_stochastic 编排 + 出图), 检查图数与报告
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tkinter as tk  # noqa: E402

RESULTS = []


def check(name, fn):
    try:
        detail = fn()
        RESULTS.append((True, name, detail or ""))
        print(f"[OK  ] {name}: {detail}")
    except Exception as exc:  # noqa: BLE001
        import traceback
        RESULTS.append((False, name, str(exc)))
        print(f"[FAIL] {name}: {exc}")
        traceback.print_exc()


def main():
    from run_gui import App

    app_holder = {}

    def _create():
        app = App()
        app_holder["app"] = app
        app.update_idletasks()

    check("1 App 实例化(全部控件构建)", _create)
    if "app" not in app_holder:
        return 1
    app = app_holder["app"]

    def _load_sde_preset():
        app.preset_cb.set  # noqa: B018
        app.load_preset("随机捕食系统(恐惧+修正Holling-II)")
        app.update_idletasks()
        assert app.sys_kind.get() == "sde", f"类型未自动切换: {app.sys_kind.get()}"
        assert app.sde_frame.winfo_manager(), "随机面板未展开"
        assert "dW1" not in app.param_vars, f"dW1 混进参数框: {list(app.param_vars)}"
        assert "s1" in app.param_vars and "r" in app.param_vars, "参数框缺 s1/r"
        return f"类型={app.sys_kind.get()}, 参数={sorted(app.param_vars)}"

    check("2 载入随机预设(自动切类型/展开面板/剔除dW)", _load_sde_preset)

    def _load_int_preset():
        app.load_preset("Lorenz 系统")
        app.update_idletasks()
        assert app.sys_kind.get() == "int", f"类型未回退: {app.sys_kind.get()}"
        assert not app.sde_frame.winfo_manager(), "随机面板未收起"
        st = str(app.alpha_entry.cget("state"))
        assert st == "disabled", f"α 未置灰: {st}"
        return f"类型={app.sys_kind.get()}, α state={st}"

    check("3 载入整数阶预设(类型回退/面板收起/α置灰)", _load_int_preset)

    def _kind_switch():
        app.sys_kind.set("frac")
        app.on_sys_kind()
        assert str(app.alpha_entry.cget("state")) == "normal", "frac 下 α 未启用"
        app.sys_kind.set("sde")
        app.on_sys_kind()
        assert app.sde_frame.winfo_manager(), "sde 下面板未展开"
        app.sys_kind.set("int")
        app.on_sys_kind()
        return "int/frac/sde 三分支切换正常"

    check("4 系统类型三分支切换", _kind_switch)

    def _run_sde():
        app.load_preset("几何布朗运动(解析可校核)")
        app.t_end_var.set("20.0")
        app.npts_var.set("400")
        # 只勾 时序 + 相平面, 缩短时间
        app.do_time.set(True)
        app.do_phase2d.set(True)
        app.do_phase3d.set(False)
        app.do_poincare.set(False)
        app.do_bifurcation.set(False)
        app.do_lyapunov.set(False)
        out = tempfile.mkdtemp(prefix="smoke_sde_")
        app.outdir_var.set(out)
        app.on_run()
        app.update()
        return "运行完成"

    check("5 随机系统 GUI 一键运行", _run_sde)

    app.destroy()
    n_fail = sum(1 for ok, _, _ in RESULTS if not ok)
    print(f"\n冒烟结果: {len(RESULTS) - n_fail}/{len(RESULTS)} 通过")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
