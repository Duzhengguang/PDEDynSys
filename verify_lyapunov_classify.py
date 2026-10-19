# -*- coding: utf-8 -*-
"""LE 判定的回归守护 (v1.3.6 起)

背景
----
用户曾把 a=1.5 的**极限环**读成"收敛稳定", 根因是旧面板只在 L1>1e-3 时标
"(混沌)", L1≈0 时不给任何提示 —— 而 **L1≈0 恰恰是极限环的标志**(沿轨道方向中性),
不是"收敛到不动点"(那要求 L1 明显为负)。

为此新增 runner.classify_lyapunov。本守护锁住它的判定边界, 防止后续改动
把"周期运动"重新误判成"稳定/不动点吸引"。

运行
----
    python verify_lyapunov_classify.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dynanasys.runner import classify_lyapunov, kaplan_yorke_dimension

_OK = 0
_FAIL = 0


def check(name, cond, detail=""):
    global _OK, _FAIL
    if cond:
        _OK += 1
        print(f"[OK]   {name}" + (f" -> {detail}" if detail else ""))
    else:
        _FAIL += 1
        print(f"[FAIL] {name}  -> {detail}")


def main():
    print("=" * 70)
    print("classify_lyapunov 判定守护")
    print("=" * 70)

    # --- 1. 极限环: L1≈0 (真实采样值来自 a=1.5 的实测) ---
    for nm, le in (("a=1.5 实测谱", [-0.0021, -0.5178, -0.5301]),
                   ("用户截图谱", [-0.0001, -0.5178, -0.5301])):
        k, d = classify_lyapunov(le)
        check(f"极限环判定 ({nm})", k == "周期运动", f"{k} | {d}")
        check(f"极限环说明含'不是收敛' ({nm})", "不是" in d and "收敛" in d, d[-30:])
        check(f"极限环 D_L=0 ({nm})", kaplan_yorke_dimension(le) < 0.5,
              f"D_L={kaplan_yorke_dimension(le):.4f}")

    # --- 1b. L1 恰为 0: Kaplan-Yorke 给 D_L=1 (拟周期), 属正确行为 ---
    k, d = classify_lyapunov([0.0, -0.5, -0.6])
    check("L1 恰为 0 仍判周期运动", k == "周期运动", f"{k} | {d}")
    check("L1 恰为 0 时 D_L=1(拟周期)", abs(kaplan_yorke_dimension([0.0, -0.5, -0.6]) - 1.0) < 1e-9,
          f"D_L={kaplan_yorke_dimension([0.0, -0.5, -0.6]):.4f}")
    check("D_L=1 时说明标为拟周期", "准周期" in d, d[-40:])

    # --- 2. 拟周期环面: L1≈0 但 D_L=1 ---
    k, d = classify_lyapunov([-0.02, -0.62, -0.64])
    check("拟周期环面仍归周期运动", k == "周期运动", f"{k} | {d}")

    # --- 3. 混沌: L1>0 (含弱混沌) ---
    for nm, le in (("Lorenz", [0.9040, 0.0069, -14.5775]),
                   ("弱混沌(超容差)", [0.021, -0.4, -0.8]),
                   ("a=2.4 实测", [0.1522, -0.0050, -1.1972])):
        k, _ = classify_lyapunov(le)
        check(f"混沌判定 ({nm})", k == "混沌", k)

    # --- 3b. 容差内的弱混沌: 已知取舍, 锁定现状防意外改动 ---
    k, _ = classify_lyapunov([0.001, -0.4, -0.8])
    check("容差内(0.001)按取舍判周期运动", k == "周期运动", k)

    # --- 4. 不动点吸引: 全部为负且 L1 明显 ---
    for nm, le in (("a=0.5 实测", [-0.1667, -0.1696, -0.7136]),
                   ("强衰减", [-0.85, -1.05, -1.22])):
        k, d = classify_lyapunov(le)
        check(f"不动点吸引 ({nm})", k == "不动点吸引", f"{k} | {d}")

    # --- 5. 关键回归点: 周期运动绝不能被判成"不动点吸引" ---
    k, _ = classify_lyapunov([-0.0001, -0.5178, -0.5301])
    check("**回归点**: 周期运动 != 不动点吸引", k != "不动点吸引", f"实得 {k}")
    k, _ = classify_lyapunov([-0.0021, -0.5178, -0.5301])
    check("**回归点**: 近零 L1 不被误判", k != "不动点吸引", f"实得 {k}")

    # --- 6. 容差边界: tol 两侧必须分开 ---
    k_below, _ = classify_lyapunov([0.019, -0.5, -0.6])
    k_above, _ = classify_lyapunov([0.021, -0.5, -0.6])
    check("容差内(0.019)判周期", k_below == "周期运动", k_below)
    check("容差外(0.021)判混沌", k_above == "混沌", k_above)
    k_neg, _ = classify_lyapunov([-0.021, -0.5, -0.6])
    check("容差外(-0.021)判不动点吸引", k_neg == "不动点吸引", k_neg)

    # --- 7. 退化输入 ---
    k, _ = classify_lyapunov([])
    check("空谱不崩溃", k == "未知", k)
    k, _ = classify_lyapunov([-0.5])
    check("单元素谱可处理", isinstance(k, str), k)

    # --- 8. 输入顺序无关(内部会排序) ---
    a, _ = classify_lyapunov([-0.5178, -0.0021, -0.5301])
    b, _ = classify_lyapunov([-0.0021, -0.5178, -0.5301])
    check("输入顺序不影响判定", a == b, f"{a} vs {b}")

    print("-" * 70)
    print(f"结果: {_OK}/{_OK + _FAIL} 项通过"
          + ("" if _FAIL == 0 else f", {_FAIL} 项失败"))
    return 1 if _FAIL else 0


if __name__ == "__main__":
    sys.exit(main())