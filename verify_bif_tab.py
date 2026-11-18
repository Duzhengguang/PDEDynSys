# -*- coding: utf-8 -*-
"""「分岔分析」页签 无头冒烟测试

验证:
  1. 页签顺序 —— 「分岔分析」排在「基础分析」之后
  2. 控件随系统参数 / 变量同步 (bif_param_cb, bif_plane_cb, bif_rec_cb)
  3. 「从分析设置导入」把 pc_* / bf_* 搬过来
  4. 真跑一次极短扫描, 结果框与按钮状态正确复位
  5. 复制结果不报错
"""
import sys
import time
import traceback

PROJ = r"D:/DZG/dynanasys3.0/dynsys12"
if PROJ not in sys.path:
    sys.path.insert(0, PROJ)
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import tkinter as tk

RESULTS = []


def check(name, cond, extra=""):
    RESULTS.append((name, "PASS" if cond else "FAIL", str(extra)))


class _MB:
    """静音 messagebox"""
    shown = []

    @classmethod
    def _rec(cls, kind, *a, **k):
        cls.shown.append((kind, a[:1]))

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


def main():
    import run_gui
    run_gui.messagebox = _MB

    from dynanasys import models

    app = run_gui.App()
    app.withdraw()
    app.update()

    # ---- 1. 页签顺序 ----
    tabs = [app.nb.tab(i, "text") for i in range(app.nb.index("end"))]
    check("页签含「周期性分析」", "周期性分析" in tabs, tabs)
    # 各版本页签总数与顺序不同, 只钉死相对位置: 在「基础性分析」之后
    # (中间隔着「稳定性分析」页, 故用 > 而非 +1)
    check("周期性分析在基础性分析之后",
          "基础性分析" in tabs and "周期性分析" in tabs and
          tabs.index("周期性分析") > tabs.index("基础性分析"), tabs)

    # ---- 2. 载入目标系统 ----
    target = None
    for p in models.PRESETS:
        if "Gen3D" in p.name:
            target = p.name
            break
    check("预设 Gen3D Sprott-B 存在", target is not None, target)
    app.load_preset(target)
    app.update()

    check("bif_param_cb 同步参数",
          list(app.bif_param_cb["values"]) == ['a', 'b', 'c', 'd', 'p'],
          list(app.bif_param_cb["values"]))
    check("bif_param 默认值", app.bif_param_var.get() == "a",
          app.bif_param_var.get())

    vopts = ['x', 'y', 'z', '0', '1', '2']
    check("bif_plane_cb 同步变量",
          list(app.bif_plane_cb["values"]) == vopts,
          list(app.bif_plane_cb["values"]))
    check("bif_rec_cb 同步变量",
          list(app.bif_rec_cb["values"]) == vopts,
          list(app.bif_rec_cb["values"]))

    # ---- 3. 从「分析设置」导入 ----
    app.pc_plane_var.set("y")
    app.pc_val_var.set("0.5")
    app.pc_dir_var.set("down")
    app.pc_rec_var.set("z")
    app.bf_param_var.set("b")
    app.bf_start_var.set("1")
    app.bf_end_var.set("5")
    app.bf_steps_var.set("77")
    app.on_bif_import()
    app.update()
    check("导入·扫描参数", app.bif_param_var.get() == "b",
          app.bif_param_var.get())
    check("导入·范围", (app.bif_start_var.get(), app.bif_end_var.get())
          == ("1", "5"), (app.bif_start_var.get(), app.bif_end_var.get()))
    check("导入·步数", app.bif_steps_var.get() == "77",
          app.bif_steps_var.get())
    check("导入·截面", (app.bif_plane_var.get(), app.bif_val_var.get())
          == ("y", "0.5"), (app.bif_plane_var.get(), app.bif_val_var.get()))
    check("导入·方向/记录",
          (app.bif_dir_var.get(), app.bif_rec_var.get()) == ("down", "z"),
          (app.bif_dir_var.get(), app.bif_rec_var.get()))
    check("导入·瞬态放大到扫描推荐值",
          float(app.bif_trans_var.get()) >= 200
          and float(app.bif_win_var.get()) >= 800,
          (app.bif_trans_var.get(), app.bif_win_var.get()))

    # ---- 4. 真跑一次极短扫描 ----
    app.bif_param_var.set("a")
    app.bif_start_var.set("1.0")
    app.bif_end_var.set("2.4")
    app.bif_steps_var.set("3")
    app.bif_plane_var.set("z")
    app.bif_val_var.set("0.0")
    app.bif_dir_var.set("up")
    app.bif_rec_var.set("x")
    app.bif_trans_var.set("80")
    app.bif_win_var.set("220")
    app.bif_dt_var.set("0.01")
    app.bif_passes_var.set("0")
    app.update()

    app.on_bif_scan()
    app.update()
    check("扫描中·开始按钮禁用",
          str(app.bif_btn["state"]) == tk.DISABLED, app.bif_btn["state"])
    check("扫描中·停止按钮启用",
          str(app.bif_stop_btn["state"]) == tk.NORMAL,
          app.bif_stop_btn["state"])

    deadline = time.time() + 240
    got = False
    while time.time() < deadline:
        app.update()
        txt = getattr(app, "_bif_result_text", "")
        if txt and not txt.startswith("正在扫描"):
            got = True
            break
        time.sleep(0.05)
    check("扫描完成·结果框已更新", got,
          getattr(app, "_bif_result_text", "")[:60].replace("\n", " / "))
    check("扫描完成·开始按钮复位",
          str(app.bif_btn["state"]) == tk.NORMAL, app.bif_btn["state"])
    check("扫描完成·停止按钮复位",
          str(app.bif_stop_btn["state"]) == tk.DISABLED,
          app.bif_stop_btn["state"])

    txt = getattr(app, "_bif_result_text", "")
    check("结果含区间表标题", "【周期区间表】" in txt, "")
    check("结果含分岔点标题", "【分岔点】" in txt, "")
    check("结果无异常", not txt.startswith("[错误"), txt[:80])

    print("=" * 70)
    print("结果区内容:")
    print("-" * 70)
    print(txt)
    print("=" * 70)

    # ---- 5. 复制 ----
    try:
        app.on_bif_copy()
        check("复制结果", True, "")
    except Exception as exc:
        check("复制结果", False, f"{exc}")

    # ---- 5b. 引擎② 精确定位 ----
    check("扫描后·精确定位按钮启用",
          str(app.bif_refine_btn["state"]) == tk.NORMAL,
          app.bif_refine_btn["state"])
    # 用更密的网格重扫一次，保证出现 ★ 段
    app.bif_start_var.set("0.8")
    app.bif_end_var.set("2.4")
    app.bif_steps_var.set("12")
    app.bif_trans_var.set("100")
    app.bif_win_var.set("300")
    app.bif_dt_var.set("0.01")
    app.bif_passes_var.set("1")
    app.update()
    app.on_bif_scan()
    t_end = time.time() + 240
    while time.time() < t_end:
        app.update()
        if str(app.bif_btn["state"]) == tk.NORMAL:
            break
        time.sleep(0.05)
    scan_txt = getattr(app, "_bif_result_text", "")
    check("密网格扫描含 ★ 段", "★" in scan_txt, "")

    app.bif_only_sharp.set(False)
    app.on_bif_refine()
    app.update()
    check("精修中·按钮禁用",
          str(app.bif_refine_btn["state"]) == tk.DISABLED,
          app.bif_refine_btn["state"])
    t_end = time.time() + 300
    done2 = False
    while time.time() < t_end:
        app.update()
        if str(app.bif_refine_btn["state"]) == tk.NORMAL:
            done2 = True
            break
        time.sleep(0.05)
    check("精修完成·按钮复位", done2, str(app.bif_refine_btn["state"]))
    full = getattr(app, "_bif_result_text", "")
    check("结果含引擎②报告头", "精确分岔点 · 引擎②" in full, "")
    check("引擎②结果无异常", "[错误" not in full, "")
    print("\n" + "=" * 70)
    print("引擎① + 引擎② 完整结果区:")
    print("-" * 70)
    print(full)
    print("=" * 70)

    # ---- 6. 停止按钮 ----
    app.bif_steps_var.set("200")
    app.bif_trans_var.set("2000")
    app.bif_win_var.set("6000")
    app.update()
    app.on_bif_scan()
    app.update()
    time.sleep(1.0)
    app.update()
    app.on_bif_stop()
    t_end = time.time() + 60
    stopped = False
    while time.time() < t_end:
        app.update()
        if str(app.bif_btn["state"]) == tk.NORMAL:
            stopped = True
            break
        time.sleep(0.05)
    check("中止·按钮复位", stopped, str(app.bif_btn["state"]))
    aborted = "[已中止]" in getattr(app, "_bif_result_text", "")
    check("中止·结果框提示", aborted,
          getattr(app, "_bif_result_text", "")[:40])

    # ---- 7. 结果框吃满下行富余高度 (布局回归) ----
    # 坑: 下行 pane 只设了 columnconfigure 而漏 rowconfigure(0, weight=1),
    #     结果 LabelFrame 就只按"需求高度"(标题 + 1 行文本 ≈ 37px)显示,
    #     下面留一大片空白 —— 用户正是这么发现的。
    #     这里用真实像素几何把这条结论钉死(需要已映射的窗口才量得准)。
    app.deiconify()
    try:
        app.attributes("-alpha", 0.0)          # 透明, 不打扰用户
    except Exception:
        pass
    app.geometry("1460x920")
    app.update()
    app.nb.select(app.bifurcation_tab)
    app.update()
    pane_h = app.bif_result.master.master.winfo_height()   # 下行 pane
    res_h = app.bif_result.winfo_height()
    check("结果框吃满下行高度", res_h >= int(0.8 * pane_h) and res_h >= 120,
          f"结果框 {res_h}px / 下行 {pane_h}px")

    app.geometry("1460x1100")
    app.update()
    res_h2 = app.bif_result.winfo_height()
    check("窗口变大·结果框跟随变高", res_h2 > res_h + 60,
          f"{res_h}px -> {res_h2}px")
    app.withdraw()

    app.destroy()


def report():
    print("\n" + "=" * 70)
    print(f"{'检查项':<34}{'结果':<8}备注")
    print("-" * 70)
    npass = 0
    for name, st, extra in RESULTS:
        print(f"{name:<34}{st:<8}{extra[:40]}")
        npass += (st == "PASS")
    print("-" * 70)
    print(f"合计 {len(RESULTS)} 项, 通过 {npass}, 失败 {len(RESULTS)-npass}")
    return npass == len(RESULTS)


if __name__ == "__main__":
    ok = True
    try:
        main()
    except Exception:
        traceback.print_exc()
        ok = False
    ok = report() and ok
    sys.exit(0 if ok else 1)
