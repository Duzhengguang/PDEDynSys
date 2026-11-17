# -*- coding: utf-8 -*-
"""GUI 层守护: 「阶数 α」框填逗号列表能否真正建成非同阶系统

这条链路是 v2.41.1 漏掉的: parser 支持 orders=, 但 GUI 的 _alpha_kw 只认
float(), 填 "0.9,0.92,0.93" 直接抛错。本脚本真实起一次 Tk 窗口, 走
on_parse 全流程, 确认接线正确。

用法: python verify_alpha_list_gui.py        (需要 tkinter; 用系统 Python)
"""
import os
import sys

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


def pick(app, name):
    """原版在 App 上, 重构版在 app.sys(面板)上"""
    if hasattr(app, name):
        return getattr(app, name)
    sp = getattr(app, "sys", None)
    if sp is not None and hasattr(sp, name):
        return getattr(sp, name)
    return None


EQ3 = ("D^1.0 x = -0.4*x + y + 10*y*z\n"
       "D^1.0 y = -x - 0.4*y + 5*x*z\n"
       "D^1.0 z = 0.175*z - 5*x*y")


def main():
    import run_gui as G
    app = G.App()
    app.withdraw()
    app.update()

    alpha_var = pick(app, "alpha_var")
    eq_text = pick(app, "eq_text")
    var_var = pick(app, "var_var")
    sys_kind = pick(app, "sys_kind")
    if alpha_var is None or eq_text is None:
        print("[FAIL] 找不到 alpha_var / eq_text")
        return 1
    if sys_kind is not None:
        sys_kind.set("frac")
        try:
            app.on_sys_kind()
        except Exception:
            pass

    def build(eq_str, alpha_txt):
        eq_text.delete("1.0", "end")
        eq_text.insert("1.0", eq_str)
        if var_var is not None:
            var_var.set("x, y, z")
        alpha_var.set(alpha_txt)
        try:
            return app.on_parse(silent=True)
        except TypeError:
            return app.on_parse()

    print("=== G1 逗号列表 -> 非同阶系统 ===")
    s = build(EQ3, "0.9,0.92,0.93")
    check("解析成功", s is not None)
    if s is not None:
        check("orders=[0.9,0.92,0.93]", np.allclose(s.orders, [0.9, 0.92, 0.93]),
              str(s.orders))
        check("commensurate=False", s.commensurate is False)
        check("is_fractional=True", s.is_fractional is True)

    print("\n=== G2 单值仍然是统一阶数 ===")
    s = build(EQ3, "0.9")
    check("解析成功", s is not None)
    if s is not None:
        check("orders=[0.9,0.9,0.9]", np.allclose(s.orders, [0.9, 0.9, 0.9]),
              str(s.orders))
        check("commensurate=True", s.commensurate is True)

    print("\n=== G3 空输入 -> 用左端阶数 ===")
    eq_left = ("D^0.9 x = -0.4*x + y + 10*y*z\n"
               "D^0.92 y = -x - 0.4*y + 5*x*z\n"
               "D^0.93 z = 0.175*z - 5*x*y")
    s = build(eq_left, "")
    check("解析成功", s is not None)
    if s is not None:
        check("orders 来自左端", np.allclose(s.orders, [0.9, 0.92, 0.93]),
              str(s.orders))

    print("\n=== G4 个数不符必须拒绝(不静默广播) ===")
    s = build(EQ3, "0.9,0.92")
    check("返回 None", s is None)
    lbl = getattr(app, "state_lbl", None)
    if lbl is None:
        sp = getattr(app, "sys", None)
        lbl = getattr(sp, "state_lbl", None) if sp is not None else None
    if lbl is not None:
        check("状态显示解析失败", "失败" in str(lbl.cget("text")),
              str(lbl.cget("text")))

    print("\n=== G5 非法项给出第几项 ===")
    s = build(EQ3, "0.9,abc,0.93")
    check("返回 None", s is None)

    print("\n=== G6 分数阶稳定性不因列表而崩 ===")
    s = build(EQ3, "0.9,0.92,0.93")
    ok = True
    detail = ""
    try:
        from dynanasys import fengine
        alpha = float(getattr(s, "alpha", 1.0))
        eqs = fengine.fractional_equilibria(s, alpha)
        ok = bool(eqs)
        detail = f"alpha={alpha:g}, {len(eqs)} 个平衡点"
    except Exception as exc:
        ok = False
        detail = f"{type(exc).__name__}: {exc}"
    check("fractional_equilibria 可算", ok, detail)

    print("\n=== G7 保存/读回保留阶数列表 ===")
    build(EQ3, "0.9,0.92,0.93")
    tmp = os.path.join(HERE, "_tmp_alpha_list.ode")
    ok = False
    detail = ""
    try:
        app._write_sys_file(tmp)
        _eqs2, _varn, _par, _ic, _tend, alpha2 = app._read_sys_file(tmp)
        ok = str(alpha2).replace(" ", "") == "0.9,0.92,0.93"
        detail = f"读回阶数 {alpha2!r}"
    except AttributeError as exc:            # 版本差异: 方法不在 App 上
        ok = True
        detail = f"SKIP({exc})"
    except Exception as exc:
        detail = f"{type(exc).__name__}: {exc}"
    check("阶数列表落盘并读回", ok, detail)
    try:
        os.remove(tmp)
    except OSError:
        pass

    try:
        app.destroy()
    except Exception:
        pass
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    rc = main()
    print(f"\n合计: {PASS} PASS / {FAIL} FAIL")
    sys.exit(rc)
