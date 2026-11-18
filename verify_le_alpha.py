# -*- coding: utf-8 -*-
"""GUI 守护: 「稳定性分析 -> Lyapunov 指数计算」能否把阶数 α 当「指定参数」

背景: 引擎侧 engine.lyapunov_spectrum 早已支持 scan_param="α" + param_values
(转交 fengine, 变分方程 D^αΦ=JΦ), 但 GUI 的 basic_lefix_param_cb 下拉里
没有 α, 且 _run_le_fixed 用 `pname not in system.param_names` 硬拦。
本脚本真实起窗验证这条接线。

用法: python verify_le_alpha.py        (需要 tkinter; 用系统 Python)
"""
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.chdir(HERE)

import numpy as np

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  [PASS] {name}" + (f"  ({detail})" if detail else ""))
    else:
        FAIL += 1
        print(f"  [FAIL] {name}" + (f"  ({detail})" if detail else ""))


class _MB:
    """静音 messagebox"""
    shown = []

    @classmethod
    def _rec(cls, kind, *a, **k):
        cls.shown.append((kind, str(a[0]) if a else ""))

    @classmethod
    def showinfo(cls, *a, **k):
        cls._rec("info", *a)

    @classmethod
    def showwarning(cls, *a, **k):
        cls._rec("warn", *a)

    @classmethod
    def showerror(cls, *a, **k):
        cls._rec("error", *a)

    @classmethod
    def askyesno(cls, *a, **k):
        return True


def pick(app, name):
    """原版在 App 上, 重构版在面板上"""
    if hasattr(app, name):
        return getattr(app, name)
    for pn in ("sys", "basic", "analysis"):
        sp = getattr(app, pn, None)
        if sp is not None and hasattr(sp, name):
            return getattr(sp, name)
    return None


EQ_FRAC = ("D^0.9 x = y\n"
           "D^0.9 y = x - x**3 - 0.2*y + 0.3*cos(1.2*t)")
EQ_INT = ("dx/dt = y\n"
          "dy/dt = x - x**3 - 0.2*y + 0.3*cos(1.2*t)")
VARS2 = "x, y"


def build(app, eq_str, alpha_txt):
    eq_text = pick(app, "eq_text")
    var_var = pick(app, "var_var")
    alpha_var = pick(app, "alpha_var")
    if eq_text is None:
        return None
    eq_text.delete("1.0", "end")
    eq_text.insert("1.0", eq_str)
    if var_var is not None:
        var_var.set(VARS2)
    if alpha_var is not None:
        alpha_var.set(alpha_txt)
    try:
        return app.on_parse(silent=True)
    except TypeError:
        return app.on_parse()


def cb_values(app, cb_name):
    cb = pick(app, cb_name)
    if cb is None:
        return None
    try:
        return list(cb.cget("values"))
    except Exception:
        return None


def _widgets(app):
    return (pick(app, "basic_lefix_param_var"),
            pick(app, "basic_lefix_vals_var"),
            pick(app, "basic_lefix_result"),
            pick(app, "basic_lefix_btn"))


def run_le(app, pname, vals_txt, timeout=180.0):
    """跑一次「计算 LE 指数」, 用 mainloop 驱动消息泵, 返回结果文本"""
    pvar, vvar, res, btn = _widgets(app)
    if None in (pvar, vvar, res, btn):
        return None
    pvar.set(pname)
    vvar.set(vals_txt)
    app._run_le_fixed(pvar, vvar, res, btn)
    deadline = time.time() + timeout
    out = {"txt": ""}

    def tick():
        try:
            txt = res.get("1.0", "end")
        except Exception:
            txt = ""
        if ("计算结果" in txt or "[错误]" in txt or "[已中止]" in txt
                or time.time() > deadline):
            out["txt"] = txt
            app.quit()
            return
        app.after(80, tick)

    app.after(80, tick)
    app.mainloop()
    return out["txt"]


def main():
    import run_gui
    run_gui.messagebox = _MB()
    app = run_gui.App()
    app.withdraw()
    app.update()

    for nm, val in (("le_trans_var", "10"), ("le_win_var", "20"),
                    ("le_dt_var", "0.02")):
        v = pick(app, nm)
        if v is not None:
            v.set(val)

    print("=== L1 分数阶系统: 指定参数下拉含 α ===")
    s = build(app, EQ_FRAC, "0.9")
    check("解析成功", s is not None)
    check("is_fractional", bool(getattr(s, "is_fractional", False)))
    vs = cb_values(app, "basic_lefix_param_cb")
    check("下拉含 α", vs is not None and "α" in vs, str(vs))

    print("\n=== L2 整数阶系统: 下拉不含 α ===")
    s = build(app, EQ_INT, "1")
    check("解析成功", s is not None)
    check("非分数阶", not bool(getattr(s, "is_fractional", True)))
    vs = cb_values(app, "basic_lefix_param_cb")
    check("下拉不含 α", vs is not None and "α" not in vs, str(vs))

    print("\n=== L3 整数阶系统选 α 必须被拒 ===")
    _MB.shown.clear()
    pvar, vvar, res, btn = _widgets(app)
    if None not in (pvar, vvar, res, btn):
        pvar.set("α")
        vvar.set("0.9")
        app._run_le_fixed(pvar, vvar, res, btn)
        app.update()
        time.sleep(0.2)
        kinds = [k for k, _ in _MB.shown]
        check("被拒(error 弹窗)", "error" in kinds, str(kinds))
    else:
        check("控件齐全", False)

    print("\n=== L4 分数阶 + 指定 α 值: 逐值给谱 ===")
    s = build(app, EQ_FRAC, "0.9")
    check("解析成功", s is not None)
    txt = run_le(app, "α", "0.8,0.9,1.0", timeout=240.0)
    ok = txt is not None and "计算结果" in txt
    check("计算完成", ok, (txt or "")[:70].replace("\n", " "))
    if ok:
        check("含 α 口径说明", "指定参数为阶数 α" in txt)
        for a in ("0.8", "0.9", "1"):
            check(f"含 α={a}", f"参数α={a}" in txt)
        nL = txt.count("维数 D_L=")
        check("三行 LE 谱", nL == 3, f"维数行出现 {nL} 次")

    print("\n=== L5 α 越界必须被拒 ===")
    _MB.shown.clear()
    pvar, vvar, res, btn = _widgets(app)
    if None not in (pvar, vvar, res, btn):
        pvar.set("α")
        vvar.set("1.5")
        app._run_le_fixed(pvar, vvar, res, btn)
        app.update()
        time.sleep(0.2)
        kinds = [k for k, _ in _MB.shown]
        check("越界被拒(error 弹窗)", "error" in kinds, str(kinds))
    else:
        check("控件齐全", False)

    try:
        app.destroy()
    except Exception:
        pass
    print(f"\n合计: {PASS} PASS / {FAIL} FAIL")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    sys.exit(main())
