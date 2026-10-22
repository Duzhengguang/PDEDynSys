# -*- coding: utf-8 -*-
"""命令行模式: 不开界面直接出图(适合批量/深夜跑大计算)

示例
----
# 用预设跑时序图 + 相图 + 庞加莱
python run_cli.py --preset "广义 Sprott-B（当前课题）" --tasks time,phase2d,poincare

# 跑分岔图: 扫描 c 从 0 到 6, 200 步
python run_cli.py --preset "广义 Sprott-B（当前课题）" --tasks bifurcation ^
       --scan c:0:6:200 --out figs_bif

# 跑 Lyapunov 谱
python run_cli.py --preset "广义 Sprott-B（当前课题）" --tasks lyapunov ^
       --scan c:0.5:4:60

# 自定义方程(每行一个, 写在文本文件里)
python run_cli.py --eq-file my_sys.txt --params "a=5,b=1,c=3,d=1.4" ^
       --ic "0.95,0.95,0" --tasks time,phase2d

# 分数阶: 阶数 alpha=0.97 (也可在方程左端直接写 D^0.97 x = ...)
python run_cli.py --eq-file spb.txt --params "a=5,b=1,c=3,d=1.4" --alpha 0.97 ^
       --tasks time,phase2d,phase3d

# 把阶数 alpha 本身作为分岔参数: 扫描 0.8 -> 1.0, 40 步
python run_cli.py --eq-file spb.txt --params "a=5,b=1,c=3,d=1.4" ^
       --tasks bifurcation --scan alpha:0.8:1.0:40
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dynanasys.parser import ODESystem, EquationParseError  # noqa: E402
from dynanasys import models  # noqa: E402
from dynanasys.runner import AnalysisConfig, run_all  # noqa: E402

TASK_ALIASES = {
    "time": "do_time", "phase2d": "do_phase2d", "phase3d": "do_phase3d",
    "poincare": "do_poincare", "bifurcation": "do_bifurcation",
    "lyapunov": "do_lyapunov",
}


def parse_params(s):
    out = {}
    for item in s.replace(";", ",").split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"参数写法应为 name=value, 收到: {item}")
        k, v = item.split("=", 1)
        out[k.strip()] = float(eval(v.strip(), {"__builtins__": {}},
                                    {"pi": 3.141592653589793}))
    return out


def main():
    ap = argparse.ArgumentParser(
        description="PDEDynSys 偏微分方程动力系统 — 命令行模式")
    ap.add_argument("--preset", default="", help="预设系统名称")
    ap.add_argument("--eq-file", default="", help="方程文件(每行一个方程)")
    ap.add_argument("--vars", default="x, y, z", help="变量名, 逗号分隔")
    ap.add_argument("--params", default="", help="参数, 如 a=5,b=1,c=3,d=1.4")
    ap.add_argument("--ic", default="", help="初值, 如 0.95,0.95,0")
    ap.add_argument("--t", type=float, default=300.0, help="积分时长")
    ap.add_argument("--tasks", default="time,phase2d,phase3d",
                    help="分析项: " + ", ".join(TASK_ALIASES))
    ap.add_argument("--scan", default="",
                    help="扫描设置, 格式 参数名:起:止:步数, 如 c:0:6:200; "
                         "参数名写 alpha/α 则把阶数本身当分岔参数")
    ap.add_argument("--alpha", default="",
                    help="分数阶阶数 α (0<α≤1), 如 0.97; 会覆盖方程左端的阶数")
    ap.add_argument("--orders", default="",
                    help="各方程的阶数, 逗号分隔, 如 0.9,0.9,0.8 (非同阶系统)")
    ap.add_argument("--out", default="output", help="输出目录")
    ap.add_argument("--dpi", type=int, default=300, help="导出分辨率")
    args = ap.parse_args()

    # ---- 构造系统 ----
    if args.preset:
        p = models.by_name(args.preset)
        if p is None:
            print("可用预设:", ", ".join(models.names()))
            raise SystemExit(f"找不到预设: {args.preset}")
        equations, varnames = p.equations, p.variables
        params = dict(p.params)
        ic = p.ic
        t_end = p.t_end
        scan_param = p.scan_param
    elif args.eq_file:
        with open(args.eq_file, "r", encoding="utf-8") as fh:
            equations = [ln.strip() for ln in fh if ln.strip()]
        varnames = [s.strip() for s in args.vars.split(",") if s.strip()]
        params = parse_params(args.params) if args.params else {}
        ic = [float(x) for x in args.ic.split(",")] if args.ic else [1.0] * len(varnames)
        t_end = args.t
        scan_param = ""
    else:
        raise SystemExit("请指定 --preset 或 --eq-file")

    if args.params and args.preset:      # 命令行参数覆盖预设
        params.update(parse_params(args.params))
    if args.ic:
        ic = [float(x) for x in args.ic.replace(";", ",").split(",")]

    kw = {}
    if args.alpha:
        kw["alpha"] = float(args.alpha)
    if args.orders:
        kw["orders"] = [float(x) for x in args.orders.replace(";", ",").split(",")
                        if x.strip()]
    try:
        system = ODESystem(equations, variables=varnames, params=params, **kw)
    except EquationParseError as exc:
        raise SystemExit(f"方程解析失败: {exc}")
    if getattr(system, "is_fractional", False):
        print(f"[分数阶] α = " + (f"{system.alpha:g}" if system.commensurate
                                 else ", ".join(f"{o:g}" for o in system.orders)))

    # ---- 任务 ----
    kwargs = {v: False for v in TASK_ALIASES.values()}
    for tk_name in args.tasks.replace(";", ",").split(","):
        tk_name = tk_name.strip()
        if tk_name in TASK_ALIASES:
            kwargs[TASK_ALIASES[tk_name]] = True
        elif tk_name:
            print(f"(忽略未知分析项: {tk_name})")

    cfg_kwargs = {}
    if args.scan:
        parts = args.scan.split(":")
        if len(parts) != 4:
            raise SystemExit("--scan 格式应为 参数名:起:止:步数")
        name, a, b, n = parts[0], float(parts[1]), float(parts[2]), int(parts[3])
        cfg_kwargs.update(bf_param=name, bf_start=a, bf_end=b, bf_steps=n,
                          le_param=name, le_start=a, le_end=b,
                          le_steps=min(n, 120))
    elif scan_param:
        cfg_kwargs.update(bf_param=scan_param)

    cfg = AnalysisConfig(ic_list=[ic], t_end=t_end, outdir=args.out,
                         dpi=args.dpi, **cfg_kwargs, **kwargs)

    figs, report, saved = run_all(system, cfg)
    print("\n".join(report))
    print(f"\n完成: {len(figs)} 张图 -> {os.path.abspath(args.out)}")


if __name__ == "__main__":
    main()
